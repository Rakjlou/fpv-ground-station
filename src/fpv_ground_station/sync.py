"""Automatically synchronize video with blackbox logs.

Compare image motion (optical flow between consecutive frames) with readings from the drone's gyroscope.
Yaw corresponds to horizontal translation, pitch to vertical translation, and roll to image rotation.
Find the clock model t_fc = (1 + drift) * t_video + offset that maximizes correlation.

1. Search all possible offsets globally with no initial guess, using FFT-based Pearson correlation.
2. Refine both ends of the clock model together using exact frame intervals.
3. Check the fitted clock against local peaks in sliding 10-second windows within each log.
4. If that check fails, allow the drift rate to change slowly over a long flight, and check again under stricter limits.
5. If both clocks fail verification, fit one curve to the original window shifts and verify it with goggles OSD events.
6. If the motion gives no certain clock, find it from the battery voltage alone. The goggles OSD shows the same voltage
   that the drone logs, so the readings of the video must follow the log. Search, fit and verify with the same steps.
If no clock passes, raise an error to avoid producing a video with unreliable synchronization.
"""
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from itertools import product
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from .console import JobObserver
from .errors import FpvError
from .flightdata import Flight
from .media import ffprobe_command, ffprobe_error, process_stdout
from .osd_events import OsdLookup
from .osd_voltage import FRAME_H, FRAME_W, VOLTAGE_HALF_STEP, VOLTAGE_LATENCY_S, VoltageReader
from .sync_trace import (
    FlowSample, FrameTimes, OsdSearch, OsdTrace, RefineTrace, SearchTrace, VerifyTrace, VoltageSample, VoltageTrace,
)
from .trim import may_keep

FLOW_W, FLOW_H = 360, 288
FRAME_TIMES_INTERVAL_S = .25   # seconds between updates while ffprobe lists decoded frames
MS_PER_SECOND = 1000
TRACKED_BAND = (0.08, 0.72)    # fraction of the frame height between the top strip and the bottom OSD block
MAX_PAIR_GAP = 0.12            # maximum gap between consecutive frames (s)
BIN = 0.02                     # global search step (s)
DRIFTS = np.arange(-0.005, 0.00501, 0.0005)  # tested drift rates (s/s), spanning ±5 ms/s
MIN_OVERLAP_S = 20.0           # minimum overlap between video and logs for correlation (s)
MIN_PEAK_RATIO = 1.3           # best peak divided by the best competing peak more than 1 s away, discounted by overlap
MAX_DRIFT = 0.006              # s/s, allow 1 ms/s beyond the coarse search in either direction
MIN_PAIRS = 40                 # usable frame intervals for an exact correlation
WINDOW = 10.0
WINDOW_STEP = 5.0
WINDOW_SHIFTS = np.arange(-300, 301, 2) / 1000  # s, corrections to the fitted clock
DISTANT_SHIFTS = np.r_[-1000:-300:10, 310:1001:10] / 1000  # s, look for larger time jumps
ALL_SHIFTS = np.r_[WINDOW_SHIFTS, DISTANT_SHIFTS]  # s, near and distant shifts in the order of np.r_[local, distant]
MIN_WINDOW_SCORE = 1.5        # sum of |r| across the three axes within a window
MIN_WINDOW_SHARPNESS = 1.8     # peak score divided by the surrounding median score
MIN_WINDOWS = 3
MIN_VERIFIED_SPAN = 0.5        # limit extrapolation to twice the span of agreeing windows
MAX_RESIDUAL_STD = 0.020       # s
MAX_RESIDUAL = 0.050           # s
MAX_BIAS = 0.015               # s
MIN_AGREEING = 0.8             # minimum fraction of windows within MAX_RESIDUAL of the model
# A drift rate that changes during the flight bends the clock. A long real flight bent by 46 ms and left the windows
# 20.4 ms apart around a straight clock, but 8 ms around a curved one. A curve can also hide a time jump, so it must
# fit better than a straight clock. With the general limits, it accepted many simulated jumps of 50 to 100 ms.
MAX_BOW = 0.050                # s, largest distance between a curved clock and its chord
MIN_CURVE_OVERLAP_S = 120.0    # s, a slow change is not credible in less, and the curve would extrapolate badly
MAX_CURVE_RESIDUAL_STD = 0.010  # s
MIN_CURVE_VERIFIED_SPAN = 0.9  # fraction of the overlap that agreeing windows must span
MIN_OSD_WINDOWS = 6            # original motion windows used for the OSD-verified curve
MIN_OSD_WINDOW_SPAN = 0.90     # fraction of the overlap that those windows must span
MAX_OSD_WINDOW_ERROR_MS = 35   # maximum residual of any original motion window after the fit
MAX_OSD_WINDOW_SD_MS = 16      # population standard deviation of those residuals
MIN_STATS_EDGES = 4            # disarms with a detected STATS onset
MIN_STATS_SPAN = 0.75          # fraction of the overlap between the first and last detected disarm
MAX_OSD_ERROR_MS = 1000 / 15   # two nominal video frames at 30 fps
VOLTAGE_SETTLING_S = 2.0         # s, the filter of the OSD started before the log, so skip four time constants
VOLTAGE_GRID_S = 0.01            # s, step of the resampled log
VOLTAGE_SEARCH_STEP_S = 0.1      # s, a fifth of the filter time constant
VOLTAGE_SEARCH_READINGS = 1500   # readings used at most by the global search
VOLTAGE_TOLERANCE = 0.015        # V, a reading this close to the log counts for the position, a farther one against it
MIN_VOLTAGE_RATIO = 2.0          # best position over the best one more than 1 s away
VOLTAGE_DRIFTS = DRIFTS[::2]     # s/s, the windows correct the 0.25 s that the nearest one can leave after 8 minutes
VOLTAGE_SHIFTS = np.arange(-1000, 1001, 5) / 1000  # s, corrections to the searched clock
MIN_WINDOW_READINGS = 60         # 2 s of readable frames in a 10 s window
MAX_VOLTAGE_ERROR = 0.010        # V, mean error of a matching window
VOLTAGE_PEAK_S = 0.150           # s, half width of the best match of a window
MIN_VOLTAGE_CONTRAST = 1.5       # error outside of that match over the error inside
MIN_VOLTAGE_CURVE_WINDOWS = 6    # placed windows needed to fit a curve
MAX_VOLTAGE_BOW = 0.100          # s, every window finds its own place, so more curvature is credible than for plan B
MAX_VOLTAGE_RESIDUAL_STD = 0.025  # s, a flight with uneven drift reaches 20 ms, and the OSD refreshes every 83 ms
SAMPLE_FRAMES = 30             # one traced frame pair in this many
SAMPLE_SIZE = (120, 96)        # px, width and height of a traced frame
TRACE_COLUMNS = 400            # offset columns of the traced search, more than a terminal can show
VOLTAGE_FIT_PASSES = 10          # reweighted fits, enough to converge
VOLTAGE_FIT_FLOOR_S = 0.015      # s, residuals below this share one weight, or a window on the curve would rule the fit
VOLTAGE_TRACE_SAMPLES = 2000     # samples of the logged voltage over the video
OSD_TRACE_SAMPLES = 256        # samples of the fitted correction over the overlap


class SyncError(FpvError):
    """Synchronization between video and blackbox logs failed or is unreliable."""


@dataclass
class ClockModel:
    drift: float      # s/s
    offset: float     # s
    curve: float = 0.0  # 1/s, half the change of the drift per second of video

    def to_fc(self, v: np.ndarray | float) -> np.ndarray | float:
        return v * (1 + self.drift) + self.offset + self.curve * v * v

    def to_video(self, t: np.ndarray | float) -> np.ndarray | float:
        elapsed, rate = t - self.offset, 1 + self.drift
        if not self.curve:
            return elapsed / rate
        # This form of the quadratic root stays accurate when the curve is close to zero.
        return 2 * elapsed / (rate + np.sqrt(rate * rate + 4 * self.curve * elapsed))

    def drift_at(self, v: float) -> float:
        return self.drift + 2 * self.curve * v


def _usable(t0: np.ndarray, t1: np.ndarray, flow: np.ndarray) -> np.ndarray:
    dt = t1 - t0
    return np.isfinite(flow).all(axis=1) & (dt > 0) & (dt < MAX_PAIR_GAP)


def _axis_rates(dx, dy, ang, dt) -> np.ndarray:
    # Gyro axis k (0 roll, 1 pitch, 2 yaw) and its corresponding image motion
    return np.array([ang, dy, dx]) / dt


# ---------------------------------------------------------------------------------------------- optical flow
def _flow_sample(frame, p0, p1, status, inliers, rows: list) -> FlowSample:
    """Describe the last row of `rows`, the pairs since the previous sample, and the points of that pair."""
    scale = np.array(SAMPLE_SIZE, np.float32) / (FLOW_W, FLOW_H)
    start = end = np.empty((0, 2), np.float32)
    kept = np.empty(0, bool)
    if p1 is not None:
        good = status.ravel() == 1
        start, end = (points.reshape(-1, 2)[good] * scale for points in (p0, p1))
        kept = inliers.ravel() == 1 if inliers is not None else np.zeros(len(start), bool)
    pairs = np.array(rows, dtype=float)
    ok = _usable(pairs[:, 0], pairs[:, 1], pairs)
    t0, t1, dx, dy, ang = pairs[ok].T
    time, _, *motion = rows[-1]
    return FlowSample(
        cv2.resize(frame, SAMPLE_SIZE, interpolation=cv2.INTER_AREA), start, end, kept, TRACKED_BAND, float(time),
        *map(float, motion), (t0 + t1) / 2, _axis_rates(dx, dy, ang, t1 - t0).astype(np.float32))


def video_frame_times(ffprobe: Path, video: Path, observer: JobObserver | None = None, *,
                      duration: float = 0.0) -> tuple[np.ndarray, float]:
    """Return decoded frame timestamps relative to the first frame, and the absolute origin, both in seconds.

    Empty AVI packets account for about 15% missing frames.
    The timestamps of frames that are present are reliable and can be used directly for synchronization.
    Read decoded frames rather than packets: the DVR sometimes writes a packet with corrupt JPEG data,
    which the decoder drops, and compute_flow must pair every frame it decodes with its own timestamp.
    The caller supplies the container duration for the observer's progress and live ribbon.
    """
    observer = observer if observer is not None else JobObserver()
    observer.check()
    if observer.wants_sync:
        observer.sync(FrameTimes(np.empty(0), duration))

    command = ffprobe_command(ffprobe, video, ["-select_streams", "v:0", "-show_entries", "frame=pts_time"], "csv=p=0")
    total = round(duration * MS_PER_SECOND)
    times = []
    sent = 0
    last_update = monotonic()

    def report():
        nonlocal sent
        if len(times) == sent:
            return
        origin = times[0]
        batch = np.array([value - origin for value in times[sent:]])
        sent = len(times)
        if not np.isfinite(batch).all():
            return
        observer.progress(round(batch[-1] * MS_PER_SECOND), total)
        if observer.wants_sync:
            observer.sync(FrameTimes(batch, duration))

    try:
        with process_stdout(command, encoding="utf-8") as stdout:
            for line in stdout:
                value = line.strip().rstrip(",")
                if value not in ("", "N/A"):
                    times.append(float(value))
                now = monotonic()
                if now - last_update >= FRAME_TIMES_INTERVAL_S:
                    observer.check()
                    report()
                    last_update = now
            observer.check()
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ffprobe_error(command, exc) from exc
    pts = np.array(times)
    if len(pts) < 2 or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
        raise SyncError(f"Cannot read frame timestamps for {video}.")
    # The panels, chapter times and reported start offset all use the first frame as time zero.
    origin_s = float(pts[0])
    observer.check()
    report()
    # Empty packets can leave the last decoded timestamp short of the container duration.
    observer.progress(total, total)
    return pts - origin_s, origin_s


def compute_flow(
    ffmpeg: Path, video: Path, pts: np.ndarray, observer: JobObserver = JobObserver(),
    *, voltage: VoltageReader,
) -> np.ndarray:
    """Motion between consecutive frames, with columns t0, t1, dx (px), dy (px), and angle (°).

    The same pass hands every picture to the `voltage` reader at full size.
    """
    observer.check()
    # One pipe carries both pictures: the small one, padded to the same width, above the full-size one.
    # Cropping and padding give a fixed size whatever the video standard, without reading its header first.
    small = f"scale={FLOW_W}:{FLOW_H},format=gray,pad={FRAME_W}:{FLOW_H}"
    full = f"format=gray,crop=min(iw\\,{FRAME_W}):min(ih\\,{FRAME_H}):0:0,pad={FRAME_W}:{FRAME_H}"
    command = [str(ffmpeg), "-nostdin", "-v", "error", "-i", str(video),
               "-filter_complex", f"[0:v:0]split[a][b];[a]{small}[small];[b]{full}[full];[small][full]vstack[out]",
               "-map", "[out]", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    mask = np.full((FLOW_H, FLOW_W), 255, np.uint8)
    top, bottom = (int(FLOW_H * edge) for edge in TRACKED_BAND)
    mask[bottom:, :] = 0
    mask[:top, :] = 0
    centre = np.array([FLOW_W / 2, FLOW_H / 2])
    size = FRAME_W * (FLOW_H + FRAME_H)
    rows = []
    prev = None
    index = 0
    traced = 0  # rows already sent in a flow sample
    try:
        with process_stdout(command) as stdout:
            while True:
                buf = stdout.read(size)
                if len(buf) < size:
                    break
                both = np.frombuffer(buf, np.uint8).reshape(-1, FRAME_W)
                img = both[:FLOW_H, :FLOW_W].copy()  # contiguous, and frees the large buffer
                if index < len(pts):
                    voltage.feed(float(pts[index]), both[FLOW_H:])
                if prev is not None and index < len(pts):
                    dx = dy = ang = np.nan
                    p1 = st = inliers = None
                    p0 = cv2.goodFeaturesToTrack(prev, 200, 0.01, 8, mask=mask)
                    if p0 is not None and len(p0) >= 12:
                        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, img, p0, None, winSize=(21, 21), maxLevel=3)
                        good = st.ravel() == 1
                        if good.sum() >= 12:
                            cv2.setRNGSeed(0x5EED)  # reproducible RANSAC
                            m, inliers = cv2.estimateAffinePartial2D(
                                p0[good], p1[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                            if m is not None and inliers.sum() >= 10:
                                dx, dy = m[:, :2] @ centre + m[:, 2] - centre
                                ang = float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))
                    rows.append((pts[index - 1], pts[index], dx, dy, ang))
                    if observer.wants_sync and (index - 1) % SAMPLE_FRAMES == 0:
                        sample = _flow_sample(prev, p0, p1, st, inliers, rows[traced:])
                        observer.sync(replace(sample, voltage=voltage.sample()))
                        traced = len(rows)
                prev = img
                index += 1
                if index % 30 == 0:
                    observer.check()
                    observer.progress(index, len(pts))
    except subprocess.CalledProcessError as exc:
        raise SyncError(f"ffmpeg failed while reading {video}: {exc.stderr.strip()[-500:]}") from None
    if index != len(pts):
        raise SyncError(f"Decoded {index} frame(s) for {len(pts)} timestamp(s). The video cannot be used.")
    observer.check()
    observer.progress(index, len(pts))
    return np.array(rows, dtype=float).reshape(-1, 5)


# ---------------------------------------------------------------------------------------------- correlations
def _image_rates(flow: np.ndarray):
    t0, t1, dx, dy, ang = flow.T
    ok = _usable(t0, t1, flow)
    if ok.sum() <= 100:
        raise SyncError("Too few usable frames to synchronize the video.")
    img = _axis_rates(dx[ok], dy[ok], ang[ok], (t1 - t0)[ok])
    return t0[ok], t1[ok], img


class _Logs:
    def __init__(self, flights: list[Flight]):
        # Each power cycle has sorted, non-overlapping logs. Restart the integral at each arming.
        self.flights = flights
        self.starts = np.array([f.start for f in flights])
        self.ends = np.array([f.end for f in flights])
        self.t = np.concatenate([f.t for f in flights])
        integrals = []
        for f in flights:
            dt = np.diff(f.t)
            cums = [np.concatenate([[0.0], np.cumsum((g[1:] + g[:-1]) / 2 * dt)]) for g in f.gyro.T]
            integrals.append(cums)
        self.cums = np.concatenate(integrals, axis=1)

    def overlap(self, clock: ClockModel, start: float, end: float) -> tuple[float, float]:
        """Video time from the first to the last log visible in this clip."""
        visible = (self.ends > clock.to_fc(start)) & (self.starts < clock.to_fc(end))
        if not visible.any():
            raise SyncError("The video does not overlap any blackbox logs.")
        return max(start, clock.to_video(self.starts[visible][0])), min(end, clock.to_video(self.ends[visible][-1]))

    def rates(self, a, b):
        """Mean gyro rate of each axis over the frame intervals [a, b] in FC time."""
        for integral in self.cums:
            yield (np.interp(b, self.t, integral) - np.interp(a, self.t, integral)) / (b - a)

    def scores(self, a, b, img, flight: Flight | None = None):
        """Sum |Pearson r| over axes for frame intervals [a, b] in FC time.

        For refinement, score one clock across all logs. For verification, each row is a shift
        of the same window. Recompute the means over just the pairs covered at that shift.
        """
        if flight is None:
            # A pair is inside one log if more logs started before a than ended by b.
            inside = np.searchsorted(self.starts, a) > np.searchsorted(self.ends, b, side="right")
        else:
            inside = (a > flight.start) & (b < flight.end)
        n = inside.sum(axis=-1)

        def centered(x):
            mean = (x * inside).sum(axis=-1, keepdims=True) / np.maximum(n[..., None], 1)
            return (x - mean) * inside

        total = 0.0
        for rate, image in zip(self.rates(a, b), img):
            x, y = centered(rate), centered(image)
            norm = np.sqrt((x * x).sum(axis=-1) * (y * y).sum(axis=-1))
            with np.errstate(invalid="ignore", divide="ignore"):
                total += np.abs((x * y).sum(axis=-1) / norm)
        return np.where((n >= MIN_PAIRS) & np.isfinite(total), total, np.nan)


class _Spectra:
    """Cache Fourier transforms of the fixed gyro series by transform size."""

    def __init__(self, gyro: list[np.ndarray], mask: np.ndarray):
        self.gyro, self.mask = gyro, mask
        self.cache: dict[int, tuple] = {}

    def get(self, size: int):
        if size not in self.cache:
            rf = np.fft.rfft
            self.cache[size] = (rf(self.mask, size), [(rf(y, size), rf(y * y, size)) for y in self.gyro])
        return self.cache[size]


def _pearson_all_lags(xs: list[np.ndarray], mx: np.ndarray, spectra: _Spectra, n_min: float):
    """Use FFT to sum the absolute Pearson correlations across axes for xs[k] (video) and the gyro at each lag.

    The correlation is c[L] = sum_i u[i] * v[i + L] for L from -(nx - 1) to ny - 1.
    Return (score[lag], overlapping bins[lag], lags)."""
    nx, ny = len(mx), len(spectra.mask)
    size = 1 << int(np.ceil(np.log2(nx + ny)))
    f_my, f_gyro = spectra.get(size)

    def xcorr(fu, fv):
        c = np.fft.irfft(np.conj(fu) * fv, size)
        return np.concatenate([c[size - (nx - 1):], c[:ny]]) if nx > 1 else c[:ny]

    f_mx = np.fft.rfft(mx, size)
    n = np.rint(xcorr(f_mx, f_my))
    total = np.zeros(nx + ny - 1)
    for x, (f_y, f_yy) in zip(xs, f_gyro):
        f_x = np.fft.rfft(x, size)
        sx, sy = xcorr(f_x, f_my), xcorr(f_mx, f_y)
        sxx, syy, sxy = xcorr(np.fft.rfft(x * x, size), f_my), xcorr(f_mx, f_yy), xcorr(f_x, f_y)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (sxy - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
        r[(n < n_min) | ~np.isfinite(r)] = 0.0
        total += np.abs(r)
    return total, n, np.arange(-(nx - 1), ny)


def _bin_mean(times, values, start, nbins):
    idx = np.floor((times - start) / BIN).astype(np.int64)
    keep = (idx >= 0) & (idx < nbins)
    s = np.bincount(idx[keep], values[keep], nbins)
    c = np.bincount(idx[keep], None, nbins)
    with np.errstate(invalid="ignore"):
        mean = np.where(c > 0, s / np.maximum(c, 1), 0.0)
    return mean, (c > 0).astype(float)


def _global_search(t0, t1, img, flights: list[Flight], trace=None, cycle=(1, 1)):
    fc_start, fc_end = flights[0].start, flights[-1].end
    ny = int(np.ceil((fc_end - fc_start) / BIN)) + 1
    t = np.concatenate([f.t for f in flights])
    gyro = []
    for k in range(3):
        mean, mask = _bin_mean(t, np.concatenate([f.gyro[:, k] for f in flights]), fc_start, ny)
        gyro.append(mean * mask)
    spectra = _Spectra(gyro, mask)
    n_min = MIN_OVERLAP_S / BIN * 0.5
    results = []  # (score[lag], overlapping bins[lag], offsets, drift)
    for drift in DRIFTS:
        centre = (t0 + t1) / 2 * (1 + drift)
        c0 = centre.min()
        nx = int(np.ceil((centre.max() - c0) / BIN)) + 1
        binned = [_bin_mean(centre, axis, c0, nx) for axis in img]
        mx = binned[0][1]
        score, n, lags = _pearson_all_lags([mean * mx for mean, _ in binned], mx, spectra, n_min)
        results.append((score, n, fc_start + lags * BIN - c0, drift))
    peaks = [(int(np.argmax(s)), s, n, o, d) for s, n, o, d in results]
    score, offset, drift, overlap = max((float(s[i]), float(o[i]), d, float(n[i])) for i, s, n, o, d in peaks)
    if score <= 0:
        raise SyncError("Too little overlapping motion to synchronize the video and blackbox logs.")

    # Compare at the start of the video. A comparison at timestamp zero can mistake a
    # neighbouring drift rate for a rival if the timestamps start far from zero.
    # The correlation of unrelated motion grows as 1/sqrt(n) when the overlap n shrinks, so a few
    # seconds at the edge of the logs can score high by chance. Discount a rival that rests on less
    # overlap than the winner. Never boost one with more: a short winner gets no advantage.
    rival, runner_up = 0.0, None
    for s, n, o, d in results:
        far = np.abs(o - offset + (d - drift) * t0[0]) > 1.0
        if far.any():
            weight = np.sqrt(np.clip(n[far] / overlap, 0, 1))
            weighted = s[far] * weight
            top = float(weighted.max())
            if top > rival:
                rival, runner_up = top, (float(o[far][np.argmax(weighted)]), float(d))
    ratio = score / rival if rival > 0 else float("inf")
    if trace:
        edges = np.linspace(min(o[0] for _, _, o, _ in results), max(o[-1] for _, _, o, _ in results),
                            TRACE_COLUMNS + 1)
        heat = np.zeros((len(results), TRACE_COLUMNS), np.float32)
        for row, (s, _, o, _) in zip(heat, results):
            # The maximum, not the mean: a peak is narrower than a column.
            np.maximum.at(row, np.clip(np.searchsorted(edges, o, side="right") - 1, 0, TRACE_COLUMNS - 1), s)
        trace(SearchTrace(*cycle, heat, edges, DRIFTS.copy(), (offset, float(drift), score), runner_up,
                          ratio, MIN_PEAK_RATIO))
    return ClockModel(drift, offset), ratio


def _clock_score(logs: _Logs, t0, t1, img, clock: ClockModel) -> float:
    """Score over all logs, or -1 without enough correlated frame pairs."""
    score = float(logs.scores(clock.to_fc(t0), clock.to_fc(t1), img))
    return score if np.isfinite(score) else -1.0


def _refine(logs: _Logs, t0, t1, img, seed: ClockModel, history: list | None = None) -> ClockModel:
    """Search jointly for corrections in ms at the two ends of the overlap.

    When most motion is near one end, changing drift alone can spoil the alignment there.
    Moving the opposite endpoint leaves that motion aligned. Both axes have the same resolution
    in time regardless of video length.
    """
    start, end = logs.overlap(seed, t0[0], t1[-1])

    def clock(left, right):
        change = (right - left) / 1000 / (end - start)
        return ClockModel(seed.drift + change, seed.offset + left / 1000 - change * start)

    @cache
    def score(left, right):
        candidate = clock(left, right)
        # A short overlap can give a good offset but a poor coarse drift estimate.
        if abs(candidate.drift) > MAX_DRIFT:
            return -1.0
        return _clock_score(logs, t0, t1, img, candidate)

    def keep():
        if history is not None and best >= 0:
            candidate = clock(left, right)
            history.append((candidate.offset, candidate.drift, best))

    left = right = 0
    best = score(left, right)
    keep()
    for step in (20, 8, 4, 2, 1, 0.5):
        # Re-centre a small grid until stationary. Bound the work even on a noisy slope.
        for _ in range(6):
            x, y = left, right
            for i, j in product(range(-2, 3), repeat=2):
                a, b = x + i * step, y + j * step
                s = score(a, b)
                if s > best:
                    best, left, right = s, a, b
                    keep()
            if (left, right) == (x, y):
                break
    if best < 0:
        raise SyncError("Too few correlated frame pairs to refine synchronization.")
    return clock(left, right)


def _curve_clock(seed: ClockModel, start: float, end: float, left: float, middle: float, right: float) -> ClockModel:
    """Apply corrections in ms at the start, midpoint and end of the overlap."""
    length = end - start
    curve = (left - 2 * middle + right) * 2 / 1000 / length ** 2
    change = (right - left) / 1000 / length - curve * (start + end)
    return ClockModel(seed.drift + change, seed.offset + left / 1000 - change * start - curve * start ** 2, curve)


def _curve_within_bounds(clock: ClockModel, start: float, end: float, bow: float, max_bow: float = MAX_BOW) -> bool:
    return not (abs(bow) > max_bow or max(abs(clock.drift_at(v)) for v in (start, end)) > MAX_DRIFT)


def _refine_curve(logs: _Logs, t0, t1, img, seed: ClockModel) -> ClockModel | None:
    """Search for corrections in ms at the start, middle and end of the overlap, or None without a credible curve."""
    start, end = logs.overlap(seed, t0[0], t1[-1])
    length = end - start
    if length < MIN_CURVE_OVERLAP_S:
        return None

    @cache
    def score(point):
        return _clock_score(logs, t0, t1, img, _curve_clock(seed, start, end, *point))

    best = (0, 0, 0)
    for step in (20, 8, 4, 2, 1):
        for _ in range(6):
            around = (tuple(x + i * step for x, i in zip(best, move)) for move in product((-1, 0, 1), repeat=3))
            top = max(around, key=score)
            if score(top) <= score(best):
                break
            best = top
    curved = _curve_clock(seed, start, end, *best)
    return curved if _curve_within_bounds(curved, start, end, curved.curve * length ** 2 / 4) else None


def _windows(logs: _Logs, t0, t1, clock: ClockModel):
    """Yield each flight with the mask of the frame pairs of one of its sliding windows."""
    for f in logs.flights:
        ws = max(t0[0], clock.to_video(f.start))
        end = min(t1[-1], clock.to_video(f.end))
        while ws + WINDOW * 0.6 <= end:
            # A partial final window must not borrow motion from the next arming.
            win = (t0 >= ws) & (t1 <= min(ws + WINDOW, end))
            ws += WINDOW_STEP
            if win.sum() >= MIN_PAIRS:
                yield f, win


def _trace_window(logs: _Logs, t0, t1, img, clock: ClockModel, history: list, cycle) -> RefineTrace | None:
    """Show the refinement on the 10 s window that the final clock explains best."""
    a, b = clock.to_fc(t0), clock.to_fc(t1)
    best = None
    for f, win in _windows(logs, t0, t1, clock):
        score = float(logs.scores(a[win], b[win], img[:, win], f))
        if np.isfinite(score) and (best is None or score > best[0]):
            best = score, win
    if best is None:
        return None
    win = best[1]
    gyro = np.array(list(logs.rates(a[win], b[win])))
    return RefineTrace(*cycle, np.array(history), float(t0[win][0]), float(t1[win][-1]), (t0[win] + t1[win]) / 2,
                       img[:, win].copy(), gyro)


def _check_residuals(residuals: np.ndarray) -> tuple[float, float, float, int]:
    """Compare windows to the model. Drop outliers, then check thresholds on the remaining windows.

    Return the mean residual, standard deviation, maximum residual, and number of windows dropped.

    A window agrees when it lies within MAX_RESIDUAL of the model itself, not of the median residual: with the
    median as reference, a window 50 ms from a +2 ms median passed the filter, then failed the max check (52 ms)
    and rejected a flight whose 39 other windows agreed within 24 ms. The kept windows therefore always meet
    MAX_RESIDUAL; MIN_AGREEING, MAX_BIAS and MAX_RESIDUAL_STD still reject a sync that does not fit."""
    agreeing = np.abs(residuals) <= MAX_RESIDUAL
    if agreeing.sum() < MIN_WINDOWS or agreeing.mean() < MIN_AGREEING:
        raise SyncError(
            f"Inconsistent synchronization. Only {int(agreeing.sum())} of {len(residuals)} 10-second window(s) "
            "agree. The video and blackbox logs do not appear to match.")
    # The same evidence that confirms a clock can contradict it. Consecutive windows
    # that agree on a different offset can indicate a time jump, even near the end.
    for i in np.flatnonzero(~agreeing):
        run = residuals[i:i + MIN_WINDOWS]
        if len(run) == MIN_WINDOWS and not agreeing[i:i + MIN_WINDOWS].any() and run.std() <= MAX_RESIDUAL_STD:
            raise SyncError("Inconsistent synchronization. Consecutive windows indicate a change in timing.")
    kept = residuals[agreeing]
    bias, std, worst = float(kept.mean()), float(kept.std()), float(np.abs(kept).max())
    if abs(bias) > MAX_BIAS or std > MAX_RESIDUAL_STD:
        raise SyncError(
            f"Inconsistent synchronization (mean residual {bias * 1e3:+.0f} ms, standard deviation {std * 1e3:.0f} ms, max "
            f"{worst * 1e3:.0f} ms). The video and blackbox logs do not appear to match.")
    return bias, std, worst, int((~agreeing).sum())


def _smooth_shift(local: np.ndarray, distant: np.ndarray) -> float | None:
    """Best shift of a window whose motion is too smooth for the local sharpness test, or None.

    Smooth motion gives a broad local peak, so the local median is high and a genuine peak looks flat.
    Compare it instead with the median over a uniform 10 ms grid across ±1 s. The peak is the larger of the
    near and distant peaks, so a distant winner stays in the result as a contradicting residual."""
    grid = np.r_[local[::5], distant]  # WINDOW_SHIFTS has a 2 ms step and DISTANT_SHIFTS a 10 ms step.
    if not np.isfinite(grid).any():
        # Without a finite score on the grid, a peak between grid points would pass the absolute test alone.
        return None
    scores = np.r_[local, distant]
    if np.nanmax(scores) > max(MIN_WINDOW_SCORE, MIN_WINDOW_SHARPNESS * np.nanmedian(grid)):
        return float(ALL_SHIFTS[np.nanargmax(scores)])
    return None


def _smooth_flight_verified(primary: list, windows: list, min_span: float) -> bool:
    """Decide whether the alternate windows may join exactly two sharp windows.

    Two sharp windows must be disjoint, agree with the clock and span at least `min_span` seconds.
    A timing jump between two pristine anchors is only visible in the windows between them, so the extra
    evidence must start and end on an agreeing window and include at least MIN_WINDOWS disjoint agreeing windows.
    Windows are (start, end, shift) triples, and `windows` is sorted."""
    (start, end, first), (start2, end2, second) = primary
    if end > start2 or max(abs(first), abs(second)) > MAX_RESIDUAL:
        return False
    if end2 - start < min_span:
        return False
    if abs(windows[0][2]) > MAX_RESIDUAL or abs(windows[-1][2]) > MAX_RESIDUAL:
        return False
    disjoint, last_end = 0, -np.inf
    for ws, we, shift in windows:
        if abs(shift) <= MAX_RESIDUAL and ws >= last_end:
            disjoint, last_end = disjoint + 1, we
    return disjoint >= MIN_WINDOWS


def _window_residuals(logs: _Logs, t0, t1, img, clock: ClockModel, min_span: float, report: list | None = None):
    """Measure local time errors without using the verification windows to fit the clock.

    `min_span` (s) is the least video time that two sharp windows must span before smooth windows can join them.
    `report` receives (start, end, residual or NaN, local scores) for every scored window, even on failure."""
    primary = []  # (start, end, shift) of windows with a sharp peak, in chronological order
    extra = []  # (start, end, shift) of smooth windows that pass only the wider comparison
    a, b = clock.to_fc(t0), clock.to_fc(t1)
    for f, win in _windows(logs, t0, t1, clock):
        # Keep the fitted drift within each window. Using a constant offset can introduce
        # up to 25 ms of error at the edges of a 10 s window at 5 ms/s.
        def score(shifts):
            return logs.scores(a[win] + shifts[:, None], b[win] + shifts[:, None], img[:, win], f)

        local = score(WINDOW_SHIFTS)
        if not np.isfinite(local).any():
            continue
        span = (t0[win][0], t1[win][-1])
        if report is not None:
            report.append((*span, local))
        threshold = max(MIN_WINDOW_SCORE, MIN_WINDOW_SHARPNESS * np.nanmedian(local))
        if np.nanmax(local) > threshold:
            primary.append((*span, WINDOW_SHIFTS[np.nanargmax(local)]))
            continue
        # A jump beyond 300 ms can make an otherwise clear stretch of motion disappear
        # from the local search. These extra peaks can only count against the clock.
        distant = score(DISTANT_SHIFTS)
        if np.any(distant > threshold):
            primary.append((*span, DISTANT_SHIFTS[np.nanargmax(distant)]))
        elif (shift := _smooth_shift(local, distant)) is not None:
            extra.append((*span, shift))
    # Smooth motion can leave only two sharp windows. Other windows count only when those two are verified.
    windows = primary
    if len(primary) == 2:
        combined = sorted(primary + extra)
        if _smooth_flight_verified(primary, combined, min_span):
            windows = combined
    if report is not None:
        counted = {(start, end): shift for start, end, shift in windows}
        report[:] = [(start, end, counted.get((start, end), np.nan), local) for start, end, local in report]
    if len(windows) < MIN_WINDOWS:
        raise SyncError(
            f"Could not verify synchronization. Found {len(windows)} usable 10-second window(s), with {MIN_WINDOWS} "
            "required. There may be too little movement in the flight.")
    return np.array(windows).T


def _verify(
    logs: _Logs, flow, t0, t1, img, clock: ClockModel,
    trace: Callable[[object], None] | None, cycle: tuple[int, int], plan: str,
    max_std: float = MAX_RESIDUAL_STD, min_coverage: float = MIN_VERIFIED_SPAN,
) -> tuple[SyncError | None, str, np.ndarray | None]:
    """Return the rejection reason, summary, and window evidence before outlier removal."""
    # Frame pairs rejected for poor flow are still part of the video we will render.
    # A cluster of sharp windows at one end cannot verify drift across the whole overlap.
    start, end = logs.overlap(clock, flow[0, 0], flow[-1, 1])
    report = [] if trace else None
    error = sd = agreeing = windows = None
    summary = ""
    try:
        windows = _window_residuals(
            logs, t0, t1, img, clock, MIN_VERIFIED_SPAN * (end - start), report)
        starts, ends, residuals = windows
        bias, std, worst, outliers = _check_residuals(residuals)
        kept = np.abs(residuals) <= MAX_RESIDUAL
        if ends[kept].max() - starts[kept].min() < min_coverage * (end - start):
            raise SyncError("Could not verify clock drift. Matching windows cover too little of the flight.")
        if std > max_std:
            raise SyncError(f"Inconsistent synchronization (standard deviation {std * 1e3:.0f} ms).")
        sd, agreeing = std, len(residuals) - outliers
        summary = (
            f"    {agreeing} matching 10-second window(s)" + (f" ({outliers} outlier(s) dropped)" if outliers else "")
            + f", mean residual {bias * 1e3:+.1f} ms, standard deviation {std * 1e3:.1f} ms, max {worst * 1e3:.1f} ms")
    except SyncError as exc:
        error = exc
    if report is not None:
        trace(VerifyTrace(
            *cycle, plan, np.array([window[:3] for window in report]).reshape(len(report), 3),
            WINDOW_SHIFTS.copy(),
            np.array([window[3] for window in report], np.float32).reshape(len(report), len(WINDOW_SHIFTS)),
            MAX_RESIDUAL, float(t1[-1]), sd, agreeing, str(error) if error else None,
        ))
    return error, summary, windows


def _fit_osd_curve(
    clock: ClockModel, windows: np.ndarray, start: float, end: float,
) -> tuple[ClockModel, float]:
    """Fit one bounded quadratic to the frozen local shifts and return its motion SD in ms."""
    starts, ends, shifts = windows
    length = end - start
    if length < MIN_CURVE_OVERLAP_S:
        raise SyncError(f"the overlap is shorter than {MIN_CURVE_OVERLAP_S:g} s.")
    if len(shifts) < MIN_OSD_WINDOWS:
        raise SyncError(f"fewer than {MIN_OSD_WINDOWS} motion windows were measured.")
    if ends[-1] - starts[0] < MIN_OSD_WINDOW_SPAN * length:
        raise SyncError(f"motion windows span less than {MIN_OSD_WINDOW_SPAN:.0%} of the overlap.")

    middle, half_span = (start + end) / 2, length / 2
    x = ((starts + ends) / 2 - middle) / half_span
    shifts_ms = shifts * 1000
    bow_ms, slope_ms, offset_ms = np.polyfit(x, shifts_ms, 2)
    # In [-1, 1], the quadratic coefficient is the chord's value minus the curve's value at the midpoint.
    # If the constraint binds, refit the linear terms so the rest of the curve can still follow the motion.
    if abs(bow_ms) > MAX_BOW * 1000:
        bow_ms = float(np.clip(bow_ms, -MAX_BOW * 1000, MAX_BOW * 1000))
        slope_ms, offset_ms = np.polyfit(x, shifts_ms - bow_ms * x ** 2, 1)

    coefficients = (bow_ms, slope_ms, offset_ms)
    candidate = _curve_clock(clock, start, end, *np.polyval(coefficients, [-1, 0, 1]))
    # Check the clamped bow directly so rounding during conversion cannot push it over the limit.
    if not _curve_within_bounds(candidate, start, end, bow_ms / 1000):
        raise SyncError("the curve requires too much drift.")
    residuals_ms = shifts_ms - np.polyval(coefficients, x)
    sd_ms = float(residuals_ms.std())
    if np.abs(residuals_ms).max() > MAX_OSD_WINDOW_ERROR_MS or sd_ms > MAX_OSD_WINDOW_SD_MS:
        raise SyncError("the curve does not fit all the motion windows within the limits.")
    return candidate, sd_ms


def _verify_osd(
    flights: list[Flight], clock: ClockModel, candidate: ClockModel, start: float, end: float, osd: OsdLookup,
    report: list[OsdSearch] | None = None,
) -> str:
    """Validate the motion fit at the straight clock's predictions, recording each search if requested."""
    overlapping = [f for f in flights if clock.to_video(f.end) > start and clock.to_video(f.start) < end]
    stats_times = []
    armed_count = 0
    first_armed = last_stats = False
    worst_ms = 0.0
    worst_label = ""
    missing_first_armed = "no ARMED edge on the first overlapping arming."
    for flight in overlapping:
        for armed, time in ((True, flight.start), (False, flight.end)):
            # An incomplete log end can be a power loss or a truncated dump, with no disarm to verify.
            if not armed and not flight.ended_cleanly:
                continue
            predicted = clock.to_video(time)
            edge = osd(predicted, armed)
            kind = "ARMED" if armed else "STATS"
            if edge is None:
                if report is not None:
                    report.append(OsdSearch(predicted, kind, np.nan, None))
                elif armed and flight is overlapping[0]:
                    raise SyncError(missing_first_armed)
                continue
            error_ms = 1000 * (edge.event - candidate.to_video(time))
            if report is not None:
                report.append(OsdSearch(predicted, kind, error_ms, edge.thumbnail))
            error_ms = abs(error_ms)
            if error_ms > worst_ms:
                worst_ms = error_ms
                worst_label = kind
            if armed:
                armed_count += 1
                first_armed |= flight is overlapping[0]
            else:
                stats_times.append(predicted)
                last_stats |= flight is overlapping[-1]

    if not first_armed:
        raise SyncError(missing_first_armed)
    if not last_stats:
        raise SyncError("no STATS edge on the last overlapping arming.")
    if len(stats_times) < MIN_STATS_EDGES:
        raise SyncError(f"fewer than {MIN_STATS_EDGES} STATS edges were found.")
    # Measure coverage at the same straight clock used to define the overlap and search all events.
    if stats_times[-1] - stats_times[0] < MIN_STATS_SPAN * (end - start):
        raise SyncError(f"STATS edges span less than {MIN_STATS_SPAN:.0%} of the overlap.")
    if worst_ms > MAX_OSD_ERROR_MS:
        raise SyncError(f"a detected {worst_label} edge differs from the curve by {worst_ms:.1f} ms.")
    return f"{len(stats_times)} STATS and {armed_count} ARMED edge(s), worst OSD error {worst_ms:.1f} ms"


def _plan_c(
    flow: np.ndarray, logs: _Logs, clock: ClockModel, windows: np.ndarray | None, osd: OsdLookup,
    out: Callable[[str], None], trace: Callable[[object], None] | None, cycle: tuple[int, int],
) -> ClockModel | None:
    if windows is None:
        out("    plan C did not apply: the straight clock has no usable window evidence.")
        return None

    start, end = logs.overlap(clock, flow[0, 0], flow[-1, 1])
    try:
        candidate, sd_ms = _fit_osd_curve(clock, windows, start, end)
    except SyncError as exc:
        out(f"    plan C did not apply: {exc}")
        return None

    searches = [] if trace else None
    reason = None
    try:
        osd_summary = _verify_osd(logs.flights, clock, candidate, start, end, osd, searches)
    except SyncError as exc:
        reason = str(exc)
        out(f"    plan C did not apply: {exc}")
    if searches is not None:
        times = np.linspace(start, end, OSD_TRACE_SAMPLES)
        trace(OsdTrace(
            *cycle, windows.T.copy(), times, (candidate.to_fc(times) - clock.to_fc(times)) * 1000,
            tuple(sorted(searches, key=lambda row: row.predicted)), MAX_OSD_ERROR_MS, float(flow[-1, 1]), reason,
        ))
    if reason is not None:
        return None
    out(f"    plan C: OSD-verified curved clock, offset {candidate.offset:+.3f} s, drift from "
        f"{candidate.drift_at(start) * 1e3:+.2f} to {candidate.drift_at(end) * 1e3:+.2f} ms/s")
    out(f"    {osd_summary}, motion SD {sd_ms:.1f} ms")
    return candidate


# ------------------------------------------------------------------------------------------------ battery voltage
class _VoltageLog:
    """The voltage on the OSD at any time of a power cycle, resampled from its logs on one regular grid."""

    def __init__(self, flights: list[Flight]):
        self.start = flights[0].start
        self.t = np.arange(self.start, flights[-1].end, VOLTAGE_GRID_S)
        self.volts = np.full(len(self.t), np.nan)
        for f in flights:
            inside = (self.t >= f.start + VOLTAGE_SETTLING_S) & (self.t <= f.end)
            self.volts[inside] = np.interp(self.t[inside], f.t, f.osd_volts) - VOLTAGE_HALF_STEP

    def index(self, fc: np.ndarray) -> np.ndarray:
        """Grid point of the value that the OSD shows at a log time."""
        return np.rint((fc - VOLTAGE_LATENCY_S - self.start) / VOLTAGE_GRID_S).astype(int)

    def at(self, fc: np.ndarray) -> np.ndarray:
        """Voltage at the nearest grid point, or NaN outside the logs."""
        index = self.index(fc)
        covered = (index >= 0) & (index < len(self.t))
        return np.where(covered, self.volts[np.clip(index, 0, len(self.t) - 1)], np.nan)


def _voltage_search(log: _VoltageLog, times: np.ndarray, volts: np.ndarray) -> tuple[ClockModel, float]:
    """Try every offset and drift. Return the best clock and its score over that of the runner-up.

    Readings that agree with the log add to the score and the others subtract from it, so a long match beats a short
    one on a flat stretch, and readings outside the logs do not count.
    """
    stride = -(-len(times) // VOLTAGE_SEARCH_READINGS)
    times, volts = times[::stride], volts[::stride]
    middle = float(np.median(times))
    # Offsets at the middle of the readings, so that every drift rate compares the same positions there.
    centers = np.arange(log.t[0] - (times[-1] - middle), log.t[-1] + middle - times[0], VOLTAGE_SEARCH_STEP_S)
    scores = np.zeros((len(VOLTAGE_DRIFTS), len(centers)))
    # One step of the search is a whole number of grid points, so each reading meets a regular slice of the log.
    step = round(VOLTAGE_SEARCH_STEP_S / VOLTAGE_GRID_S)
    for row, drift in zip(scores, VOLTAGE_DRIFTS):
        for first, value in zip(log.index(centers[0] + (times - middle) * (1 + drift)), volts):
            skipped = max(0, -(first // step))  # centers that put this reading before the logs
            logged = log.volts[first + skipped * step::step][:len(centers) - skipped]
            row[skipped:skipped + len(logged)] += np.nan_to_num(
                1 - np.minimum(np.abs(logged - value) / VOLTAGE_TOLERANCE, 2))
    best, column = np.unravel_index(scores.argmax(), scores.shape)
    rival = scores[:, np.abs(centers - centers[column]) > 1].max(initial=0)
    winner, drift = scores[best, column], float(VOLTAGE_DRIFTS[best])
    ratio = float(winner / rival) if rival > 0 else np.inf if winner > 0 else 0.0
    return ClockModel(drift, float(centers[column] - middle * (1 + drift))), ratio


def _voltage_windows(log: _VoltageLog, flights: list[Flight], times, volts, clock: ClockModel) -> np.ndarray:
    """Place each 10-second window on its own. Rows hold its start, end and shift (s).

    The shift is NaN when the voltage is too flat to place the window. It is infinite when no shift fits: the readings
    are certain, so such a window contradicts the clock.
    """
    rows = []
    fc = clock.to_fc(times)
    for f in flights:
        start, end = f.start + VOLTAGE_SETTLING_S, f.end
        while start + WINDOW * 0.6 <= end:
            inside = (fc >= start) & (fc <= min(start + WINDOW, end))
            start += WINDOW_STEP
            if inside.sum() < MIN_WINDOW_READINGS:
                continue
            error = np.abs(log.at(fc[inside] + VOLTAGE_SHIFTS[:, None]) - volts[inside])
            # A shift can move readings out of the log. Compare shifts that keep most of them.
            count = np.isfinite(error).sum(axis=1)
            error = np.nansum(np.minimum(error, 4 * VOLTAGE_TOLERANCE), axis=1) / np.maximum(count, 1)
            error[count < 0.5 * inside.sum()] = np.inf
            best = int(error.argmin())
            elsewhere = error[np.abs(VOLTAGE_SHIFTS - VOLTAGE_SHIFTS[best]) > VOLTAGE_PEAK_S].min()
            shift = VOLTAGE_SHIFTS[best]
            if error[best] > MAX_VOLTAGE_ERROR:
                shift = np.inf
            elif elsewhere < MIN_VOLTAGE_CONTRAST * error[best]:
                shift = np.nan
            rows.append((times[inside][0], times[inside][-1], shift))
    return np.array(rows, dtype=float).reshape(-1, 3)


def _fit_voltage_clock(clock: ClockModel, windows: np.ndarray, start: float, end: float) -> ClockModel:
    """Correct the searched clock with the shifts of the sharp windows. A long overlap can curve."""
    starts, ends, shifts = windows
    middles = (starts + ends) / 2
    degree = 2 if end - start >= MIN_CURVE_OVERLAP_S and len(shifts) >= MIN_VOLTAGE_CURVE_WINDOWS else 1
    weights = np.ones(len(shifts))
    for _ in range(VOLTAGE_FIT_PASSES):
        # Least absolute residuals: one bad window must not bend the clock that then judges it.
        fit = np.polyfit(middles, shifts, degree, w=np.sqrt(weights))
        weights = 1 / np.maximum(np.abs(shifts - np.polyval(fit, middles)), VOLTAGE_FIT_FLOOR_S)
    curve, slope, offset = np.r_[np.zeros(2 - degree), fit]
    fitted = ClockModel(clock.drift + float(slope), clock.offset + float(offset), float(curve))
    if not _curve_within_bounds(fitted, start, end, fitted.curve * ((end - start) / 2) ** 2, MAX_VOLTAGE_BOW):
        raise SyncError("the clock requires too much drift or curvature.")
    return fitted


def _check_voltage_windows(windows: np.ndarray, length: float) -> tuple[float, float, int]:
    """Return the standard deviation and the maximum of the residuals (s), and the number of windows dropped."""
    residuals = np.abs(windows[:, 2])
    agreeing = residuals <= MAX_RESIDUAL
    if agreeing.sum() < MIN_WINDOWS or agreeing.mean() < MIN_AGREEING:
        raise SyncError(f"only {agreeing.sum()} of {len(windows)} 10-second window(s) agree.")
    # A time jump leaves a run of windows that do not fit, even when most of the flight does.
    if np.convolve(~agreeing, np.ones(MIN_WINDOWS), "valid").max() == MIN_WINDOWS:
        raise SyncError("consecutive windows do not follow the logged voltage.")
    # A jump near one end leaves too few windows for a run.
    if not (agreeing[0] and agreeing[-1]):
        raise SyncError("the first or last window does not follow the logged voltage.")
    kept = windows[agreeing]
    if kept[:, 1].max() - kept[:, 0].min() < MIN_VERIFIED_SPAN * length:
        raise SyncError("matching windows cover too little of the flight.")
    sd = float(kept[:, 2].std())
    if sd > MAX_VOLTAGE_RESIDUAL_STD:
        raise SyncError(f"the windows disagree (standard deviation {sd * 1e3:.0f} ms).")
    return sd, float(residuals[agreeing].max()), int((~agreeing).sum())


def _plan_d(
    flow: np.ndarray, flights: list[Flight], view: VoltageSample, out: Callable[[str], None],
    trace: Callable[[object], None] | None, cycle: tuple[int, int],
) -> ClockModel | None:
    """Find and verify the clock with the battery voltage only."""
    if any(f.osd_volts is None for f in flights):
        out("    plan D did not apply: the logs do not contain the battery voltage.")
        return None
    if len(view.times) < MIN_WINDOWS * MIN_WINDOW_READINGS:
        out("    plan D did not apply: the battery voltage is not readable in the video.")
        return None

    log, logs = _VoltageLog(flights), _Logs(flights)
    clock, ratio = _voltage_search(log, view.times, view.volts)
    windows = np.empty((0, 3))
    reason = sd = None
    try:
        if ratio < MIN_VOLTAGE_RATIO:
            raise SyncError(f"ambiguous voltage. The best position scored only {ratio:.2f} times as high as the "
                            f"runner-up (minimum {MIN_VOLTAGE_RATIO:g}).")
        start, end = logs.overlap(clock, flow[0, 0], flow[-1, 1])
        windows = _voltage_windows(log, flights, view.times, view.volts, clock)
        sharp = windows[np.isfinite(windows[:, 2])].T
        if sharp.shape[1] < MIN_WINDOWS:
            raise SyncError(f"found {sharp.shape[1]} usable 10-second window(s), with {MIN_WINDOWS} required.")
        fitted = _fit_voltage_clock(clock, sharp, start, end)
        middles = windows[:, :2].mean(axis=1)
        windows[:, 2] -= fitted.to_fc(middles) - clock.to_fc(middles)
        clock = fitted
        judged = windows[~np.isnan(windows[:, 2])]
        sd, worst, outliers = _check_voltage_windows(judged, end - start)
    except SyncError as exc:
        reason = str(exc)
        out(f"    plan D did not apply: {exc}")
    if trace is not None:
        times = np.linspace(0, float(flow[-1, 1]), VOLTAGE_TRACE_SAMPLES)
        trace(VoltageTrace(*cycle, view, times, log.at(clock.to_fc(times)), windows, ratio, MIN_VOLTAGE_RATIO,
                           MAX_RESIDUAL, float(flow[-1, 1]), sd, reason))
    if reason is not None:
        return None
    out(f"    plan D: battery voltage clock, offset {clock.offset:+.3f} s, drift from "
        f"{clock.drift_at(start) * 1e3:+.2f} to {clock.drift_at(end) * 1e3:+.2f} ms/s")
    out(f"    {len(judged) - outliers} matching 10-second window(s)"
        + (f" ({outliers} outlier(s) dropped)" if outliers else "")
        + f", standard deviation {sd * 1e3:.1f} ms, max {worst * 1e3:.1f} ms")
    return clock


def _motion_clock(
    flow: np.ndarray, flights: list[Flight], out: Callable[[str], None] = print,
    trace: Callable[[object], None] | None = None, cycle: tuple[int, int] = (1, 1), osd: OsdLookup | None = None,
) -> ClockModel:
    """Find a clock from the image motion, with an optional OSD check after both motion plans fail.

    `trace` receives the sync_trace items of power cycle `cycle` (number, count) as they are computed.
    """
    t0, t1, img = _image_rates(flow)
    seed, ratio = _global_search(t0, t1, img, flights, trace, cycle)
    out(f"    Global search: offset {seed.offset:+.2f} s, drift {seed.drift * 1e3:+.1f} ms/s, "
        f"peak score {ratio:.2f}x the runner-up")
    if ratio < MIN_PEAK_RATIO:
        raise SyncError(
            f"Ambiguous synchronization. The best alignment scored only {ratio:.2f} times as high as the runner-up "
            f"(minimum {MIN_PEAK_RATIO}). There may be too little movement in the flight.")

    logs = _Logs(flights)
    history = [] if trace else None
    clock = _refine(logs, t0, t1, img, seed, history)
    if trace and (window := _trace_window(logs, t0, t1, img, clock, history, cycle)):
        trace(window)
    out(f"    Refined offset: {clock.offset:+.3f} s, drift: {clock.drift * 1e3:+.2f} ms/s")

    plan = "A"
    error, summary, windows = _verify(logs, flow, t0, t1, img, clock, trace, cycle, plan)
    if error and (curved := _refine_curve(logs, t0, t1, img, clock)):
        curved_plan = "B"
        curve_error, curve_summary, _ = _verify(
            logs, flow, t0, t1, img, curved, trace, cycle, curved_plan, MAX_CURVE_RESIDUAL_STD, MIN_CURVE_VERIFIED_SPAN)
        if not curve_error:
            out(f"    A constant drift does not fit. Curved clock: {curved.offset:+.3f} s, drift from "
                f"{curved.drift_at(t0[0]) * 1e3:+.2f} to {curved.drift_at(t1[-1]) * 1e3:+.2f} ms/s")
            clock, error, summary, plan = curved, None, curve_summary, curved_plan
    if not error:
        out(f"    plan {plan}: {summary.strip()}")
        return clock

    if osd is not None and (clock := _plan_c(flow, logs, clock, windows, osd, out, trace, cycle)):
        return clock
    raise error


def find_clock(
    flow: np.ndarray, flights: list[Flight], out: Callable[[str], None] = print,
    trace: Callable[[object], None] | None = None, cycle: tuple[int, int] = (1, 1), osd: OsdLookup | None = None,
    voltage: VoltageSample | None = None,
) -> ClockModel:
    """Find a clock for one power cycle from the motion, or from the battery voltage when the motion is not certain."""
    try:
        return _motion_clock(flow, flights, out, trace, cycle, osd)
    except SyncError as exc:
        if voltage is None:
            raise
        out(f"    {exc}")
        if clock := _plan_d(flow, flights, voltage, out, trace, cycle):
            return clock
        raise


def synchronize(
    flow: np.ndarray, cycles: list[list[Flight]], observer: JobObserver = JobObserver(), osd: OsdLookup | None = None,
    voltage: VoltageSample | None = None,
) -> tuple[list[Flight], ClockModel]:
    """Return all armings on one timeline for both the overlay and chapters.

    Search the full recording independently for every power cycle. Restricting the
    next search to the remaining video could hide a rival or a conflict in flash order.
    The logs can start before the recording and continue after it stops. Leave out a cycle only when
    flash order and the verified clock of another cycle prove that none of its armings can be in the video.
    """
    observer.check()
    trace = observer.sync if observer.wants_sync else None
    if len(cycles) == 1:
        flights = cycles[0]
        clock = find_clock(flow, flights, observer.message, trace, osd=osd, voltage=voltage)
        start_note = "after" if clock.offset > 0 else "before"
        observer.message(f"    Video started {abs(clock.to_video(0.0)):.2f} s {start_note} the drone powered on, "
            f"mean clock drift {clock.drift_at((flow[0, 0] + flow[-1, 1]) / 2) * 1e3:+.2f} ms/s")
        return flights, clock

    aligned = []
    skipped = None  # error of the first cycle left out because it holds no flight
    failure = None  # error of the first cycle without a match, until a later cycle proves that it came before the video
    held = []  # trace items after that error. If it stands, the last scene shown must be the one that failed.
    for i, cycle in enumerate(cycles, 1):
        observer.check()
        label = f"Power cycle {i}/{len(cycles)}"
        if aligned:
            # The drone cannot power on before the previous disarm. The fastest allowed clock gives the
            # earliest possible arming. Every later cycle starts after this one, so none can be visible.
            earliest = aligned[-1].end + cycle[0].start / (1 + MAX_DRIFT)
            if earliest >= flow[-1, 1]:
                observer.message(f"    {label}: skipped with any later cycle. It cannot arm before {earliest:.2f} s, "
                                 f"and the video ends at {flow[-1, 1]:.2f} s.")
                break
        observer.message(f"    {label} ({len(cycle)} arming(s))")
        try:
            clock = find_clock(flow, cycle, observer.message, held.append if trace and failure else trace,
                               (i, len(cycles)), osd, voltage)
        except SyncError as exc:
            error = SyncError(f"{label}: {exc}")
            if not may_keep(cycle):
                # Armings on the ground before or after a flight often show too little motion to sync.
                # Trimming would cut all of their footage, so the video does not need their clock.
                observer.message(f"    {error} Skipped: its armings are too short to hold a flight that trim keeps.")
                skipped = skipped or error
                continue
            if aligned:
                raise error from exc
            observer.message(f"    {error}")
            failure = failure or error
            continue

        # Time zero on the new clock must come after the previous disarm,
        # even when the armings themselves do not overlap.
        boot = clock.to_video(0.0)
        if aligned and boot <= aligned[-1].end:
            raise SyncError(f"{label}: power-on at {boot:.2f} s conflicts with the previous cycle "
                            f"ending at {aligned[-1].end:.2f} s.")
        mapped = [replace(f, t=clock.to_video(f.t)) for f in cycle]
        if mapped[0].end <= flow[0, 0] or mapped[-1].start >= flow[-1, 1]:
            raise SyncError(f"{label}: some armings fall outside the recording.")
        if failure:
            # Every earlier cycle ended before this power-on. The fastest allowed clock gives the latest one.
            latest = mapped[0].start - cycle[0].start / (1 + MAX_DRIFT)
            if latest > flow[0, 0]:
                raise failure
            observer.message(f"    Earlier power cycles skipped. They ended before {latest:+.2f} s, "
                             "before the video starts.")
            for item in held:
                trace(item)
            failure = None
        observer.message(f"    Power-on at {boot:+.2f} s, armings from {mapped[0].start:.2f} to {mapped[-1].end:.2f} s")
        aligned.extend(mapped)
    if failure:
        raise failure
    if not aligned:
        raise skipped
    # Only the timestamps were transformed. No samples are generated in the gaps.
    return aligned, ClockModel(0.0, 0.0)
