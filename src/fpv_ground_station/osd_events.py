"""Find the leading edge of a goggles OSD screen near a log event.

The static glyphs are in fixed positions. Match them against fixed stencils with
high-pass normalized cross-correlation so the background and luma do not dominate.
The transition is only bounded by the last frame without the screen and the first
frame with it. Abstain when the frames or their scores leave that edge in doubt.
"""

import subprocess
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

FRAME_WIDTH_PX = 720
PAL_HEIGHT_PX = 576
NTSC_HEIGHT_PX = 480
# PAL boxes are (left, top, right, bottom) in pixels. The two label blocks omit changing values.
STATS_TITLE = (318, 159, 436, 187)
STATS_UPPER_LABELS = (51, 195, 315, 257)
STATS_LOWER_LABELS = (51, 266, 315, 364)
ARMED_GLYPHS = (317, 304, 437, 331)
STATS_NTSC_Y_OFFSET_PX = -44
ARMED_NTSC_Y_OFFSET_PX = -80
MATCH_MARGIN_PX = 7                 # allow small shifts in the analog image
THUMBNAIL_WIDTH_PX = 64             # keep only a small crop for the sync scope
BLUR_KERNEL_PX = (11, 11)
BLUR_SIGMA_PX = 2.1                 # subtract broad luma changes while keeping glyph outlines
SCENE_ROWS = slice(18, -16, 4)      # sample every 4 px inside the picture, away from border noise
SCENE_COLUMNS = slice(15, -15, 4)

STATS_PRESENT_CORRELATION = 0.24    # median of the three STATS regions
STATS_ABSENT_CORRELATION = 0.16     # largest median allowed before the edge
MAX_ABSENT_REGION_CORRELATION = 0.32  # largest individual region score allowed before the edge
STATS_PARTIAL_CORRELATION = 0.45    # a redraw may first show only the lower block
ARMED_PRESENT_CORRELATION = 0.36
ARMED_ABSENT_CORRELATION = 0.24
DECODE_RADIUS_S = 0.620             # enough context on both sides of the search
SEARCH_RADIUS_S = 0.360             # maximum distance from the prediction to the bracket midpoint
MAX_FRAME_GAP_S = 0.070             # at most one missing tick at the DVR's nominal 30 fps
MIN_LUMA_SD = 10                    # gray levels, exclude flat images
MIN_HORIZONTAL_DETAIL = 2          # mean absolute difference in gray levels at 4 px spacing
MAX_HORIZONTAL_DETAIL = 56         # exclude noisy images
MIN_FRAME_DIFFERENCE = 0.9          # mean absolute difference in gray levels, exclude freezes
FRAMES_BEFORE = 3                   # establish absence before the transition
CONFIRMING_FRAMES = 2               # require a persistent screen after the first hit
DECODE_TIMEOUT_S = 15
STENCIL_PATH = Path(__file__).with_name("assets") / "osd_stencils.npz"
# The bracket midpoint lags the log end on STATS, and leads the log start on ARMED.
STATS_LATENCY_MS = {NTSC_HEIGHT_PX: 35, PAL_HEIGHT_PX: 40}
ARMED_LATENCY_MS = -130


class OsdEdge(NamedTuple):
    last_absent: float    # video seconds
    first_present: float  # video seconds
    height: int           # frame height in pixels
    armed: bool
    thumbnail: np.ndarray | None = None

    @property
    def mid(self) -> float:
        return (self.last_absent + self.first_present) / 2

    @property
    def event(self) -> float:
        """Estimated video time of the log event, in seconds."""
        latency_ms = ARMED_LATENCY_MS if self.armed else STATS_LATENCY_MS[self.height]
        return self.mid - latency_ms / 1000


OsdLookup = Callable[[float, bool], OsdEdge | None]


def lookup(
    ffmpeg: Path, video: Path, pts: np.ndarray, origin: float, *,
    check: Callable[[], None] | None = None, thumbnails: bool = False,
) -> OsdLookup:
    """Bind the video timeline and optional cancellation check for OSD searches."""
    def search(predicted: float, armed: bool) -> OsdEdge | None:
        if check is not None:
            check()
        return find_edge(ffmpeg, video, pts, predicted, armed, first_pts=origin, thumbnail=thumbnails)

    return search


def _decode(
    ffmpeg: Path, video: Path, pts: np.ndarray, predicted: float, first_pts: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return relative timestamps and gray pictures for the same short span."""
    lo = int(pts.searchsorted(predicted - DECODE_RADIUS_S))
    hi = int(pts.searchsorted(predicted + DECODE_RADIUS_S, side="right"))
    if lo == hi:
        return None

    # Seek in absolute stream time. Midpoints keep both cuts away from a real picture, including around missing ticks.
    # Let the demuxer seek to the preceding packet and cut after conversion to microseconds, since cutting
    # in the native time base can round a midpoint onto a picture.
    seek = []
    cuts = []
    if lo:
        start = first_pts + (pts[lo - 1] + pts[lo]) / 2
        seek = ["-seek_timestamp", "1", "-noaccurate_seek", "-ss", f"{start:.6f}"]
        cuts.append(f"start={start:.6f}")
    if hi < len(pts):
        end = first_pts + (pts[hi - 1] + pts[hi]) / 2
        cuts.append(f"end={end:.6f}")
    filters = ["settb=AVTB", "trim=" + ":".join(cuts), "format=gray"] if cuts else ["format=gray"]
    # PGM keeps a size header on every picture, so an unsupported size cannot masquerade as a valid byte count.
    command = [
        str(ffmpeg), "-nostdin", "-v", "error", "-xerror", "-copyts", *seek, "-threads", "1", "-i", str(video),
        "-map", "0:v:0", "-filter_threads", "1", "-vf", ",".join(filters), "-fps_mode", "passthrough",
        "-noautoscale", "-c:v", "pgm", "-f", "image2pipe", "-",
    ]
    result = subprocess.run(command, capture_output=True, check=True, timeout=DECODE_TIMEOUT_S)
    if result.stderr:
        return None
    for height in (NTSC_HEIGHT_PX, PAL_HEIGHT_PX):
        header = f"P5\n{FRAME_WIDTH_PX} {height}\n255\n".encode("ascii")
        if result.stdout.startswith(header):
            break
    else:
        return None
    size = len(header) + FRAME_WIDTH_PX * height
    if len(result.stdout) != (hi - lo) * size:
        return None
    packets = np.frombuffer(result.stdout, np.uint8).reshape(-1, size)
    if not (packets[:, :len(header)] == np.frombuffer(header, np.uint8)).all():
        return None
    return pts[lo:hi], packets[:, len(header):].reshape(-1, height, FRAME_WIDTH_PX)


@cache
def _stencils() -> tuple[np.ndarray, ...]:
    # Keep the original archive order: title, two STATS label groups, then ARMED.
    with np.load(STENCIL_PATH) as data:
        return tuple(data[key] for key in ("arr_0", "arr_1", "arr_2", "arr_3"))


def _regions(armed: bool, height: int) -> tuple[tuple[int, int, int, int], ...]:
    regions = (ARMED_GLYPHS,) if armed else (STATS_TITLE, STATS_UPPER_LABELS, STATS_LOWER_LABELS)
    dy = 0
    if height == NTSC_HEIGHT_PX:
        dy = ARMED_NTSC_Y_OFFSET_PX if armed else STATS_NTSC_Y_OFFSET_PX
    margin = MATCH_MARGIN_PX
    return tuple((left - margin, top + dy - margin, right + margin, bottom + dy + margin)
                 for left, top, right, bottom in regions)


def score(times: np.ndarray, images: np.ndarray, armed: bool) -> np.ndarray:
    """Rows hold time, glyph correlations, luma SD, horizontal detail and difference from the preceding frame."""
    stencils = _stencils()
    regions = tuple(zip(_regions(armed, images.shape[1]), stencils[-1:] if armed else stencils[:-1]))
    rows = []
    previous = None
    for time, image in zip(times, images):
        correlations = []
        for (left, top, right, bottom), stencil in regions:
            patch = image[top:bottom, left:right].astype(np.float32)
            high_pass = patch - cv2.GaussianBlur(patch, BLUR_KERNEL_PX, BLUR_SIGMA_PX)
            correlations.append(cv2.matchTemplate(high_pass, stencil, cv2.TM_CCOEFF_NORMED).max())
        # Full-scene changes distinguish a freeze from a static glyph.
        scene = image[SCENE_ROWS, SCENE_COLUMNS]
        detail = cv2.mean(cv2.absdiff(scene[:, 1:], scene[:, :-1]))[0]
        difference = cv2.mean(cv2.absdiff(scene, previous))[0] if previous is not None else -1
        rows.append((time, *correlations, scene.std(), detail, difference))
        previous = scene
    return np.array(rows)


def locate(rows: np.ndarray, predicted: float, armed: bool, height: int) -> OsdEdge | None:
    """Find a confirmed first hit in the score rows, with a healthy bracket on both sides."""
    if len(rows) < FRAMES_BEFORE + 1 + CONFIRMING_FRAMES:
        return None
    times = rows[:, 0]
    correlations = rows[:, 1:-3]
    luma_sd, detail, difference = rows[:, -3:].T
    confidence = np.median(correlations, axis=1)
    present = confidence > (ARMED_PRESENT_CORRELATION if armed else STATS_PRESENT_CORRELATION)
    hits = np.flatnonzero(present if armed else present | (correlations[:, -1] > STATS_PARTIAL_CORRELATION))
    if not len(hits):
        return None
    # A failed first hit makes the onset ambiguous even if a later hit would pass.
    first = hits[0]
    stop = first + 1 + CONFIRMING_FRAMES
    if first < FRAMES_BEFORE or stop > len(rows) or not present[first + 1:stop].all():
        return None
    absent = ARMED_ABSENT_CORRELATION if armed else STATS_ABSENT_CORRELATION
    if confidence[:first].max() > absent or correlations[:first].max() > MAX_ABSENT_REGION_CORRELATION:
        return None
    context = slice(first - FRAMES_BEFORE, stop)
    if np.diff(times[context]).max() > MAX_FRAME_GAP_S:
        return None
    if (luma_sd[context].min() < MIN_LUMA_SD or detail[context].min() < MIN_HORIZONTAL_DETAIL
            or detail[context].max() > MAX_HORIZONTAL_DETAIL):
        return None
    # The first context frame's difference is against a frame outside this bracket.
    if difference[context.start + 1:stop].min() < MIN_FRAME_DIFFERENCE:
        return None
    edge = OsdEdge(float(times[first - 1]), float(times[first]), height, armed)
    return edge if abs(edge.mid - predicted) <= SEARCH_RADIUS_S else None


def find_edge(
    ffmpeg: Path, video: Path, pts: np.ndarray, predicted: float, armed: bool, *, first_pts: float,
    thumbnail: bool = False,
) -> OsdEdge | None:
    """Search near a relative video time using the absolute origin of the supplied timestamps."""
    try:
        decoded = _decode(ffmpeg, video, pts, predicted, first_pts)
        if decoded is None:
            return None
        times, images = decoded
        edge = locate(score(times, images, armed), predicted, armed, images.shape[1])
    except (ValueError, OSError, subprocess.SubprocessError, cv2.error):
        return None
    if edge is not None and thumbnail:
        frame = images[times.searchsorted(edge.first_present)]
        try:
            return edge._replace(thumbnail=_thumbnail(frame, armed))
        except cv2.error:
            pass  # a display image cannot invalidate a detected edge
    return edge


def _thumbnail(frame: np.ndarray, armed: bool) -> np.ndarray:
    # Crop around the same text regions as the detector, including room for analog shifts.
    left, top, right, bottom = zip(*_regions(armed, len(frame)))
    crop = frame[min(top):max(bottom), min(left):max(right)]
    height, width = crop.shape
    size = THUMBNAIL_WIDTH_PX, round(height * THUMBNAIL_WIDTH_PX / width)
    return cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
