"""Draw with terminal pixels what the synchronization computed for this flight.

The items of sync_trace.py are the only input. Log decoding, frame timestamps and optical flow play live.
The search, refinement and verification finish within seconds, so they play in slow motion from the time each item
arrived, while the render goes on. A scene's position is a function of those times and the clock: a widget
that the view mounts again continues where the previous one stopped.
"""

from functools import lru_cache
from itertools import groupby, islice
from math import cos, tau
from textwrap import wrap

import numpy as np
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.strip import Strip
from textual.widgets import Static

from ..console import format_clock
from ..overlay import FPS
from ..sync_trace import FrameTimes, OsdTrace, RefineTrace, SearchTrace, VerifyTrace, VoltageTrace
from .model import LogPrelude
from .widgets import AMBER, BLUE, GREEN, MUTED, OSD_WHITE, RED, SURFACE

AXES = ("ROLL", "PITCH", "YAW")
# Keyed like TITLES: optical flow has no item.
SCENE_SECONDS = {type(None): 6, SearchTrace: 2.4, RefineTrace: 3.8, VerifyTrace: 2.8, OsdTrace: 3.5,
                 VoltageTrace: 4.5}
VERDICT_SCENES = (VerifyTrace, OsdTrace, VoltageTrace)
MIN_WIDTH, MIN_HEIGHT = 32, 7  # cells, below which the scope stays empty
LOCK_SECONDS = 1               # hold the verdict at the end of a verification scene
LANDING_HOLD_SECONDS = .24     # two repaint intervals between the last landing and the verdict
OSD_PANEL_MIN_WIDTH = 68       # terminal cells needed for both the crop and a readable plot
OSD_PANEL_MAX_WIDTH = 30       # terminal cells for the crop
AXIS_LABEL_W = 6               # terminal cells, shared by the plots on one time axis
VOLTAGE_ROWS = 3               # terminal rows of the voltage plot under the image motion
VOLTAGE_MIN_HEIGHT = 9         # rows of the optical flow scene that leave room for that plot
VOLTAGE_PANEL_MAX_WIDTH = 48    # terminal cells for the pictures of the voltage, 3 pixels each
VOLTAGE_MARGIN = .02           # V, above and below the plotted voltages
REFINE_HOLD = .20              # fraction of its scene during which the refined clock stays still
SEARCH_SCAN_STEPS = 12         # steps of the scan line across one drift rate
LIVE_FLOW_SECONDS = .25          # s between live repaints: more often slows the optical flow it shows
CURVE_POINTS = 2000            # motion samples drawn at most, more than the plot has dots
LOG_SWEEP_SECONDS = 1          # seconds to draw the newly decoded log
LOG_PULSE_SECONDS = 2          # seconds per pulse of the active log cell
LOG_PULSE_STEPS = 5            # shades between muted and amber, including both endpoints
HEAT_SHADES = 32               # shades across the correlation heatmap
FRAME_RIBBON_ROWS = 3          # terminal rows of frame timestamp pixels
FRAME_GAP_S = 1.5 / FPS       # a longer interval indicates at least one missing frame
FRAME_RATE_LOW = .9            # fraction of FPS below which a stretch of the rate curve turns red
FRAME_RATE_TOP = 1.15          # top of the rate plot, as a fraction of FPS, so a full rate sits below it
TITLES = {
    LogPrelude: ("DECODE LOGS", "Reading blackbox log {} of {}"),
    FrameTimes: ("FRAME TIMES", "Listing every decoded frame"),
    type(None): ("OPTICAL FLOW", "Measuring camera motion between frames"),
    SearchTrace: ("GLOBAL SEARCH", "Trying every offset at {} drift rates"),
    RefineTrace: ("REFINE", "Sliding the video onto the gyro"),
    VerifyTrace: ("VERIFY", "Checking each 10-second window on its own"),
    OsdTrace: ("OSD CHECK · plan C", "Matching STATS and ARMED screens to a curved clock"),
    VoltageTrace: ("VOLTAGE · plan D", "Matching the voltage on screen to the log"),
}
DEEP_AMBER = "#5A3A00"
OUTLIER = "#AC706B"
TOLERANCE_BG = "#22252A"
PRELUDE_DIM = "#393C40"
BRAILLE_BITS = np.array(((1, 8), (2, 16), (4, 32), (64, 128)), np.uint8)
BRAILLE = np.array([chr(0x2800 + dots) if dots else " " for dots in range(256)])
GRAY_PALETTE = tuple(f"#{i:02x}{i:02x}{i:02x}" for i in range(0, 256, 8))
FLOW_PALETTE = (*GRAY_PALETTE, DEEP_AMBER, MUTED, AMBER)


def palette(stops, positions, count):
    """Interpolate hex colors at evenly spaced points along the given stops."""
    colors = [[int(color[i:i + 2], 16) for i in (1, 3, 5)] for color in stops]
    points = np.linspace(0, 1, count)
    channels = np.rint([np.interp(points, positions, channel) for channel in zip(*colors)])
    return tuple("#%02x%02x%02x" % tuple(rgb) for rgb in channels.astype(int).T)


HEAT_PALETTE = palette((SURFACE, DEEP_AMBER, AMBER, OSD_WHITE), (0, .35, .76, 1), HEAT_SHADES)
LOG_PULSE = palette((MUTED, AMBER), (0, 1), LOG_PULSE_STEPS)


def raster(x, y, width, height):
    """Expand only the visible segments before reducing the dots to braille cells."""

    dots = np.zeros((height, width), bool)
    ok = np.isfinite(x) & np.isfinite(y)
    cols = np.rint(np.clip(np.nan_to_num(x), 0, width - 1)).astype(int)
    rows = np.rint(np.clip(np.nan_to_num(y), 0, height - 1)).astype(int)
    dots[rows[ok], cols[ok]] = True
    pairs = np.flatnonzero(ok[1:] & ok[:-1])
    dx, dy = np.diff(cols)[pairs], np.diff(rows)[pairs]
    count = np.maximum(np.abs(dx), np.abs(dy))
    segments = np.repeat(np.arange(len(pairs)), count)
    fraction = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)) / count[segments]
    col = np.rint(cols[pairs[segments]] + dx[segments] * fraction).astype(int)
    row = np.rint(rows[pairs[segments]] + dy[segments] * fraction).astype(int)
    dots[row, col] = True
    return dots


def bits(dots):
    h, w = dots.shape
    return (dots.reshape(h // 4, 4, w // 2, 2) * BRAILLE_BITS[None, :, None, :]).sum(axis=(1, 3))


def styled(cells, colors):
    """Join consecutive runs so Textual gets one span for each uninterrupted color."""

    result = Text(no_wrap=True, end="")
    start = 0
    for i, color in enumerate(colors):
        if color != colors[start]:
            result.append("".join(cells[start:i]), colors[start])
            start = i
    if len(cells):
        result.append("".join(cells[start:]), colors[start])
    return result


def braille(primary, secondary=None, color=AMBER, other=BLUE, overlap=OSD_WHITE):
    primary = bits(primary)
    if secondary is None:
        return [Text("".join(BRAILLE[row]), color, end="") for row in primary]
    secondary = bits(secondary)
    return [styled(BRAILLE[a | b], np.where(b == 0, color, np.where(a == 0, other, overlap)).tolist())
            for a, b in zip(primary, secondary)]


@lru_cache(maxsize=2304)
def half_style(top, bottom):
    return Style(color=top, bgcolor=bottom)


def half_rows(values, palette):
    colored = [[palette[i] for i in row] for row in values]
    rows = []
    for top, bottom in zip(colored[::2], colored[1::2]):
        styles = [half_style(a, b) for a, b in zip(top, bottom)]
        rows.append(styled("▀" * len(top), styles))
    return rows


def gray_pixels(gray, width, height):
    """Scale a gray image to two pixels per terminal row with a shared contrast stretch."""
    source_h, source_w = gray.shape
    y = (np.arange(height * 2) + .5) / (height * 2)
    x = (np.arange(width) + .5) / width
    low, high = np.percentile(gray, (2, 98))
    scaled = gray[(y * source_h).astype(int)[:, None], (x * source_w).astype(int)]
    return np.rint(np.clip((scaled - low) / max(high - low, 1), 0, 1) * (len(GRAY_PALETTE) - 1))


def frame_pixels(sample, width, height):
    """Palette indices of the frame and its tracked points, two pixels per terminal row."""
    source_h, source_w = sample.frame.shape
    image = gray_pixels(sample.frame, width, height)
    y = (np.arange(height * 2) + .5) / (height * 2)
    mask_start, mask_end = sample.mask
    image[(y < mask_start) | (y >= mask_end)] *= .55
    image = image.astype(np.uint8)

    p0, p1, inlier = sample.p0, sample.p1, sample.inlier
    scale = np.array((width / source_w, height * 2 / source_h))
    valid = np.isfinite(p0).all(axis=1) & np.isfinite(p1).all(axis=1)
    valid &= ((p1 >= 0) & (p1 < (source_w, source_h))).all(axis=1)
    order = np.flatnonzero(valid)
    order = order[np.argsort(~inlier[order], kind="stable")]
    end = (p1[order] * scale).astype(int)
    # Keep one current point per 2×2 terminal cells, with inliers first: points thinned for display.
    _, first = np.unique((end[:, 1] // 4) * ((width + 1) // 2) + end[:, 0] // 2, return_index=True)
    end, order = end[first], order[first]
    start = np.clip((p0[order] * scale).astype(int), 0, (width - 1, height * 2 - 1))
    colors = len(GRAY_PALETTE)
    for a, b in zip(start, end):
        length = int(max(abs(a - b)))
        if length > 1:
            cols, rows = np.rint(np.linspace(a, b, length, endpoint=False)).astype(int).T
            image[rows, cols] = colors
    image[end[:, 1], end[:, 0]] = colors + np.where(inlier[order], 2, 1)
    if sample.voltage is not None:
        left, top, right, bottom = sample.voltage.box
        x0, x1 = (np.clip(np.rint(np.array((left, right)) * width), 0, width - 1)).astype(int)
        y0, y1 = (np.clip(np.rint(np.array((top, bottom)) * height * 2), 0, height * 2 - 1)).astype(int)
        image[[y0, y1], x0:x1 + 1] = image[y0:y1 + 1, [x0, x1]] = colors + 2
    return image


def voltage_scale(*series):
    """Lowest and highest voltage of a plot, with room above and below."""
    values = np.concatenate(series)
    values = values[np.isfinite(values)]
    if not len(values):
        return 0.0, 1.0
    return float(values.min()) - VOLTAGE_MARGIN, float(values.max()) + VOLTAGE_MARGIN


def legend(*labels):
    return Text("  ·  ", end="").join(Text(name, color, end="") for name, color in labels)


def lock_banner(width, plan):
    return Text(f"SYNC LOCK · plan {plan}".center(width), f"bold {GREEN} on #19362A", end="")


def moments(values, present):
    """Mean and deviation of each axis over the samples `present`."""
    count = np.maximum(present.sum(axis=1, keepdims=True), 1)
    mean = np.where(present, values, 0).sum(axis=1, keepdims=True) / count
    deviation = np.sqrt(np.where(present, (values - mean) ** 2, 0).sum(axis=1, keepdims=True) / count)
    return mean, np.maximum(deviation, 1e-12)


def normalise(values):
    """Zero mean and unit deviation on each axis. Missing samples stay missing."""
    mean, deviation = moments(values, np.isfinite(values))
    return (values - mean) / deviation


def axis_rows(height):
    return np.diff(np.linspace(0, height, 4, dtype=int))


def axis_plot(height, width, x, primary, *, label_w=AXIS_LABEL_W, other_x=None, secondary=None, correlation=None,
              span=None, color=AMBER, other=BLUE, overlap=OSD_WHITE, baseline=False):
    """Draw the three gyro axes, with an optional secondary curve and zero line."""
    rows = []
    plot_w = width - label_w
    for i, (name, h) in enumerate(zip(AXES, axis_rows(height))):
        if not h:
            continue
        axis_title = name if correlation is None else f"{name}  r {correlation[i]:.2f}"
        axis_span = 3 if span is None else span
        if secondary is not None and span is None:
            values = np.abs((primary[i], secondary[i]))
            axis_span = max(axis_span, values[np.isfinite(values)].max(initial=0))

        def dots(t, values):
            return raster(t * (plot_w * 2 - 1), (.5 - values[i] / (2 * axis_span)) * (h * 4 - 1), plot_w * 2, h * 4)

        main = dots(x, primary)
        secondary_dots = None if secondary is None else dots(other_x, secondary)
        if baseline:
            if secondary_dots is None:
                secondary_dots = np.zeros_like(main)
            secondary_dots[h * 2, :] = True  # zero, rounded to the middle dot row as in raster
        graph = braille(main, secondary_dots, color=color, other=other, overlap=overlap)
        for j, row in enumerate(graph):
            label = Text(f"{axis_title if j == 0 else '':<{label_w}}", "bold", end="")
            if j == 0 and correlation is not None:
                label.stylize(MUTED, len(name), len(axis_title))
            rows.append(label.append_text(row))
    return rows


def playback(later, now):
    """Return the index of the scene on screen at `now` and its progress from 0 to 1.

    A scene starts when the previous one ends, or when its item arrives if that is later.
    """
    end = later[0][0]
    for i, (at, item) in enumerate(later):
        begin = max(end, at)
        if now < begin:
            return i - 1, 1.0
        end = begin + SCENE_SECONDS[type(item)]
        if now < end:
            return i, (now - begin) / (end - begin)
    return len(later) - 1, 1.0


class SyncScope(Static):
    """Change only this widget when a scene advances, keeping the checklist and GO in place."""

    def __init__(self, record, **kwargs):
        super().__init__(markup=False, **kwargs)
        self.trace = record.trace
        self.shown = None  # the arguments of state(), kept for a resize
        self.last = None
        self.heat = {}
        self.landed = 0
        self.live_drawn = float("-inf")
        self.strips = []

    def play(self, now, *, error="", synced=False):
        """Follow the prelude and flow live, then play the remaining scenes in slow motion.

        `synced` says that the render has left the sync stages. After an `error` the last real scene stays.
        """
        later = self.trace.later
        if not later:
            item = None if self.trace.samples else self.trace.prelude
            if item is None and not self.trace.samples:
                return
            # Show the next step as it starts, even between scheduled live repaints.
            new_scene = self.shown is None or type(item) is not type(self.shown[0])
            if new_scene or error or now - self.live_drawn >= LIVE_FLOW_SECONDS:
                self.live_drawn = now
                progress = now - item.arrived if isinstance(item, LogPrelude) else 1.0
                self.state(item, progress, error=error)
            return
        last = len(later) - 1
        if error and not isinstance(later[last][1], VERDICT_SCENES):
            index, progress = last, 1.0
        else:
            index, progress = playback(later, now)
        behind = (index, progress) != (last, 1.0) and (synced or index < last)
        final_error = error if index == last else ""
        self.state(later[index][1], progress, note="Replay in slow motion" if behind else "", error=final_error)

    def state(self, item, progress, *, note="", error=""):
        """Show the scene at a fraction from 0 to 1, or at an age in seconds for a log prelude."""
        if self.shown is None or item is not self.shown[0]:
            self.landed = 0
        if not isinstance(item, LogPrelude):
            progress = min(1.0, max(0.0, progress))
        self.shown = item, progress, note, error
        self.refresh_frame()

    def on_resize(self):
        self.last = None
        self.refresh_frame()

    def refresh_frame(self):
        if self.shown is None:
            return
        item, progress, note, error = self.shown
        width, height = self.content_size
        if width < MIN_WIDTH or height < MIN_HEIGHT:
            self.last, self.strips = None, []
            self.refresh()
            return
        animation = self.app.animation_level != "none"
        p = progress if animation else 1.0
        failure_reason = error
        if item is None:
            samples = self.trace.samples
            position = len(samples), min(len(samples) - 1, int(p * len(samples)))
        elif isinstance(item, LogPrelude):
            reveal = 1.0
            if animation and item.latest.gyro is not None:
                reveal = min(1.0, max(0.0, progress / LOG_SWEEP_SECONDS))
            pulse = MUTED
            if animation and item.latest.index < item.latest.count:
                phase = .5 - .5 * cos(tau * progress / LOG_PULSE_SECONDS)
                pulse = LOG_PULSE[round(phase * (len(LOG_PULSE) - 1))]
            position = reveal, pulse
        elif isinstance(item, FrameTimes):
            position = None
        elif isinstance(item, SearchTrace):
            sweep_steps = len(item.drifts) * SEARCH_SCAN_STEPS
            position = (*divmod(min(sweep_steps, int(p / .85 * sweep_steps)), SEARCH_SCAN_STEPS), p >= .90)
        elif isinstance(item, RefineTrace):
            position = round(min(1 - REFINE_HOLD, p) * 100)
        else:
            seconds = SCENE_SECONDS[type(item)]
            lock_at = seconds - LOCK_SECONDS
            reveal = min(1, p * seconds / (lock_at - LANDING_HOLD_SECONDS))
            count = len(item.searches) if isinstance(item, OsdTrace) else len(item.windows)
            landed = int(reveal * count)
            verdict = p * seconds >= lock_at
            lock = verdict and item.reason is None and not error
            failure_reason = (item.reason or error) if verdict else ""
            flash_from = min(landed, self.landed) if animation and not verdict else landed
            self.landed = landed
            position = landed, flash_from, lock
        key = width, height, id(item), position, note, failure_reason
        if key == self.last:
            return
        self.last = key

        name, caption = TITLES[type(item)]
        if isinstance(item, LogPrelude):
            caption = caption.format(min(item.latest.index + 1, item.latest.count), item.latest.count)
        elif isinstance(item, SearchTrace):
            caption = caption.format(len(item.drifts))
        elif isinstance(item, VerifyTrace):
            name += f" · plan {item.plan}"
            if item.plan == "B":
                name += " · curved clock"
        title = Text(name, "bold", end="")
        if getattr(item, "cycles", 1) > 1:
            title.append(f"  ·  Power cycle {item.cycle}/{item.cycles}", AMBER)
        if note:
            title.append(f"  ·  {note}", MUTED)
        if len(title) + len(caption) + 5 <= width:
            title.append("  ·  " + caption)

        verdict_scene = isinstance(item, VERDICT_SCENES)
        max_lines = min(3, max(1, height - MIN_HEIGHT)) if verdict_scene else 3
        placeholder = "…" if verdict_scene else " [...]"
        failure = [Text(row, RED, end="") for row in wrap(
            failure_reason, width, max_lines=max_lines, placeholder=placeholder)]
        if not verdict_scene and height - len(failure) < MIN_HEIGHT:
            failure = []  # the checklist shows the error in full
        height -= len(failure)
        if item is None:
            body = self.optical(width, height - 2, position[1])
        elif isinstance(item, LogPrelude):
            body = self.logs(item, width, height - 1, *position)
        elif isinstance(item, FrameTimes):
            body = self.frame_times(item, width, height - 1)
        elif isinstance(item, SearchTrace):
            body = self.search(item, width, height - 1, *position)
        elif isinstance(item, RefineTrace):
            body = self.refine(item, width, height - 2, position / 100)
        elif isinstance(item, OsdTrace):
            body = self.osd_check(item, width, height - 1, *position)
        elif isinstance(item, VoltageTrace):
            body = self.voltage(item, width, height - 1, *position)
        else:
            body = self.verify(item, width, height - 1, *position)
        # The plots already use terminal coordinates. Give Textual rows directly to skip text layout.
        style, console = self.rich_style, self.app.console
        self.strips = [
            Strip(Segment.apply_style(row.render(console), style + console.get_style(row.style)))
            if isinstance(row, Text) else Strip(Segment.apply_style(row, style))
            for row in (title, *body, *failure)
        ]
        self.refresh()

    def render(self):
        return Text("\n".join(strip.text for strip in self.strips), no_wrap=True, overflow="crop", end="")

    def render_line(self, y):
        if y < len(self.strips):
            return self.strips[y].adjust_cell_length(self.content_size.width, self.rich_style)
        return Strip.blank(self.content_size.width, self.rich_style)

    def logs(self, prelude, width, height, reveal, pulse):
        """Lay the decoded logs end to end on a shared time axis."""
        item = prelude.latest
        # Keep the active cell in view even when a flash dump has more logs than the terminal has columns.
        first = max(0, min(item.index - width // 2, item.count - width))
        cells = range(first, min(first + width, item.count))
        status = styled("■" * len(cells), [AMBER if i < item.index else pulse if i == item.index else PRELUDE_DIM
                                            for i in cells])
        # A resize can redraw this scene after the trace has appended another log.
        duration = sum(seconds for _, seconds in islice(prelude.logs, item.index))
        x, gyro, newest = [], [], []
        elapsed = 0.0
        for i, (values, seconds) in enumerate(islice(prelude.logs, item.index), 1):
            if values is not None:
                # Share the plot's sample budget in proportion to each log's length.
                count = min(values.shape[1], max(2, round(CURVE_POINTS * seconds / (duration or 1))))
                samples = np.linspace(0, values.shape[1] - 1, count).round().astype(int)
                t = np.linspace(0, 1, count)
                x.extend((elapsed + t * seconds, [np.nan]))
                gyro.extend((values[:, samples], np.full((len(AXES), 1), np.nan)))
                newest.extend((np.full(count, i == item.index), [False]))
            elapsed += seconds
        x = np.concatenate(x) / (duration or 1) if x else np.empty(0)
        values = np.concatenate(gyro, axis=1) if gyro else np.empty((len(AXES), 0))
        # Scale each axis around physical zero, using all of the new log even during its sweep.
        peak = np.where(np.isfinite(values), np.abs(values), 0).max(axis=1, keepdims=True, initial=1)
        values = values / peak
        newest = np.concatenate(newest) if newest else np.empty(0, bool)
        visible = newest & (x <= 1 - (1 - reveal) * item.seconds / (duration or 1))
        return [status, *axis_plot(height - 1, width, x, np.where(visible, values, np.nan),
                                   other_x=x, secondary=np.where(newest, np.nan, values),
                                   span=1, other=MUTED, overlap=AMBER, baseline=True)]

    def frame_rate(self, item, last, width, height):
        """Plot the decoded frames per second over the part of the video read so far."""
        plot_w = width - 6
        edges = np.linspace(0, item.duration or 1, plot_w * 2 + 1)
        rate = np.histogram(item.times, edges)[0] / np.diff(edges)
        rate[edges[1:] > last] = np.nan  # the bin under the cursor is still filling
        x = np.arange(plot_w * 2, dtype=float)
        y = (1 - rate / (FPS * FRAME_RATE_TOP)) * (height * 4 - 1)
        low = np.where(rate < FPS * FRAME_RATE_LOW, y, np.nan)
        graph = braille(raster(x, y, plot_w * 2, height * 4), raster(x, low, plot_w * 2, height * 4),
                        other=RED, overlap=RED)
        labels = [f"{FPS} fps", *[""] * (height - 2), "0"]
        return [Text(f"{label:<6}", MUTED, end="").append_text(row) for label, row in zip(labels, graph)]

    def frame_times(self, item, width, height):
        """Plot the frame rate above a ribbon of read time and timestamp gaps across the video duration."""
        times = item.times
        last = times[-1] if len(times) else 0
        colors = np.zeros(width, dtype=np.uint8)
        missing = 0
        if len(times):
            def column(seconds):
                return np.clip(np.asarray(seconds / (item.duration or 1) * width, dtype=int), 0, width - 1)

            cursor = int(column(last))
            colors[:cursor + 1] = 1
            intervals = np.diff(times)
            gaps = intervals > FRAME_GAP_S
            missing = int(np.rint(intervals[gaps] * FPS).sum()) - int(gaps.sum())
            # Accumulate gap spans in column space even when many gaps land in the same column.
            edges = np.zeros(width + 1, dtype=int)
            np.add.at(edges, column(times[:-1][gaps] + .5 / FPS), 1)
            np.add.at(edges, column(times[1:][gaps] - .5 / FPS) + 1, -1)
            colors[edges[:-1].cumsum() > 0] = 2
            colors[cursor] = 3
        ribbon = half_rows(np.tile(colors, (2 * FRAME_RIBBON_ROWS, 1)), (PRELUDE_DIM, AMBER, RED, OSD_WHITE))
        elapsed, duration = format_clock(round(last)), format_clock(round(item.duration))
        stats = Text(f"{len(times)} frames · {missing} missing · {elapsed} of {duration}", end="")
        plot_h = height - FRAME_RIBBON_ROWS - 2
        plot = self.frame_rate(item, last, width, plot_h) if plot_h >= 3 else []
        return [*plot, Text(), *ribbon, stats]

    def optical(self, width, height, index):
        sample = self.trace.samples[index]
        source_h, source_w = sample.frame.shape
        aspect = 2 * source_w / source_h
        image_w = min(int(width * .55), round(height * aspect))
        image_h = min(height, max(1, round(image_w / aspect)))
        pixels = frame_pixels(sample, image_w, image_h).tolist()
        image = [
            [Segment("▀" * sum(1 for _ in run), half_style(FLOW_PALETTE[a], FLOW_PALETTE[b]))
             for (a, b), run in groupby(zip(top, bottom))]
            for top, bottom in zip(pixels[::2], pixels[1::2])
        ]
        labels = legend(("Video inliers", AMBER), ("Rejected", MUTED))
        motion = (f"dx {sample.dx:+.1f} px  dy {sample.dy:+.1f} px  roll {sample.roll:+.1f}°"
                  if np.isfinite(sample.dx) else "No affine motion")
        detail = f"   Video {sample.time:.2f} s   {motion}"
        if len(labels) + len(detail) <= width:
            labels.append(detail)
        times = self.trace.times
        # Up to the sampled pair, whose motion is missing when it had none.
        end = np.searchsorted(times, sample.times[-1:].max(initial=sample.time), side="right")
        stride = max(1, -(-end // CURVE_POINTS))
        voltage_h = VOLTAGE_ROWS if sample.voltage is not None and height >= VOLTAGE_MIN_HEIGHT else 0
        curves = axis_plot(height - voltage_h, width - image_w - 2, times[:end:stride] / max(sample.time, 1e-9),
                           normalise(self.trace.rates[:, :end:stride]))
        if voltage_h:
            curves += self.voltage_strip(sample, width - image_w - 2, voltage_h)
        top = (height - image_h) // 2
        style = Style.null()
        blank = [Segment(" " * image_w, style)]
        image = [blank] * top + image + [blank] * (height - image_h - top)
        console = self.app.console
        return [labels, *(
            [*row, Segment("  ", style),
             *Segment.apply_style(curve.render(console), console.get_style(curve.style))]
            for row, curve in zip(image, curves)
        )]

    def voltage_strip(self, sample, width, height):
        """Plot the voltages read so far on the OSD, under the motion and on the same time axis."""
        count = np.searchsorted(self.trace.volt_times, sample.time, side="right")
        times, volts = self.trace.volt_times[:count], self.trace.volts[:count]
        low, high = voltage_scale(volts)
        columns, rows = (width - AXIS_LABEL_W) * 2, height * 4
        dots = np.zeros((rows, columns), bool)
        dots[np.rint((high - volts) / (high - low) * (rows - 1)).astype(int),
             np.rint(times / max(sample.time, 1e-9) * (columns - 1)).astype(int)] = True
        labels = ["VOLT", f"{volts[-1]:.2f}v" if count else "—", *[""] * height]
        return [Text(f"{label:<{AXIS_LABEL_W}}", "bold" if i == 0 else MUTED, end="").append_text(row)
                for i, (label, row) in enumerate(zip(labels, braille(dots, color=BLUE)))]

    def search(self, t, width, height, scored, edge, done):
        drifts, edges = t.drifts, t.edges
        n = len(drifts)
        label_w = 7
        columns = width - label_w
        profile_h = 4 if height >= n + 7 else 3 if 2 * (height - 6) >= n else 1
        pixels = 2 * max(1, height - profile_h - 3)
        if (id(t), columns) not in self.heat:
            low, high = float(np.median(t.heat)), float(t.heat.max())
            strength = np.clip((t.heat - low) / max(high - low, 1e-9), 0, 1)
            # Max-pool to the display columns so even the narrowest peak remains visible.
            if columns <= strength.shape[1]:
                starts = (np.arange(columns) * strength.shape[1] + columns - 1) // columns
                strength = np.maximum.reduceat(strength, starts, axis=1)
            else:
                strength = strength[:, np.arange(columns) * strength.shape[1] // columns]
            self.heat[id(t), columns] = strength
        strength = self.heat[id(t), columns]
        heat = np.rint((len(HEAT_PALETTE) - 1) * strength ** 1.65).astype(np.uint8)
        heat[scored:] = 0
        peak = np.max(strength[:scored], axis=0, initial=0)
        if scored < n:
            head = (columns - 1) * edge // (SEARCH_SCAN_STEPS - 1)
            heat[scored, :head] = np.rint((len(HEAT_PALETTE) - 1) * strength[scored, :head] ** 1.65)
            heat[scored, head] = len(HEAT_PALETTE) - 1
            peak[:head] = np.maximum(peak[:head], strength[scored, :head])

        if pixels >= n:
            drift_bins = np.arange(pixels) * n // pixels
            display = heat[drift_bins]

            def drift_y(i):
                return (np.searchsorted(drift_bins, i) + np.searchsorted(drift_bins, i + 1) - 1) // 2
        else:
            starts = (np.arange(pixels) * n + pixels - 1) // pixels
            display = np.maximum.reduceat(heat, starts, axis=0)

            def drift_y(i):
                return i * pixels // n

        def offset_x(offset):
            return min(columns - 1, max(0, int((offset - edges[0]) / (edges[-1] - edges[0]) * columns)))

        heading = Text("ms/s   ", MUTED, end="")
        runner_row, runner_col = -1, -1
        if done:
            offset, _, score = t.winner
            col = offset_x(offset)
            label = f"{offset:+.1f} s  score {score:.2f}"
            if col + 3 + len(label) <= columns:
                heading.append(" " * col + "▼  " + label, f"bold {OSD_WHITE}")
            else:
                heading.append(label.rjust(col - 2) + "  ▼", f"bold {OSD_WHITE}")
            if t.rival:
                rival, drift = t.rival
                runner_row = drift_y(np.argmin(np.abs(drifts - drift))) // 2
                runner_col = offset_x(rival)

        lines = [heading]
        # The ends of the axis win over its middle when only two rows are left.
        drift_labels = {drift_y(n // 2) // 2: "0", 0: f"{drifts[0] * 1000:+.0f}",
                        pixels // 2 - 1: f"{drifts[-1] * 1000:+.0f}"}
        for i, row in enumerate(half_rows(display, HEAT_PALETTE)):
            if i == runner_row:
                background = HEAT_PALETTE[min(display[2 * i:2 * i + 2, runner_col])]
                row = row[:runner_col].append("▾", half_style(MUTED, background)).append_text(row[runner_col + 1:])
            lines.append(Text(f"{drift_labels.get(i, ''):>4}   ", MUTED, end="").append_text(row))

        peak_dots = raster(np.arange(columns) * 2 + .5, (1 - peak) * (profile_h * 4 - 1),
                           columns * 2, profile_h * 4)
        for i, row in enumerate(braille(peak_dots)):
            lines.append(Text(f"{'Best' if i == 0 else '':>4}   ", MUTED, end="").append_text(row))
        first, middle, last = (f"{offset:+.1f} s" for offset in edges[[0, len(edges) // 2, -1]])
        ticks = first.ljust((columns - len(middle)) // 2) + middle
        ticks += last.rjust(columns - len(ticks))
        lines.append(Text(" " * label_w + ticks, MUTED, end=""))
        if done:
            summary = Text(f"Ratio {t.ratio:.2f}, needs {t.min_ratio:.2f}",
                           RED if t.ratio < t.min_ratio else "", end="")
            if runner_col >= 0:
                summary.append("   ▾ Runner-up", MUTED)
        else:
            summary = Text(f"{scored} / {n} drift rates scored", end="")
        return [*lines, summary]

    def shift_scores(self, t):
        """The verification's scores around the clock for the window shown in the refinement, if it got there."""
        for _, item in self.trace.later:
            if isinstance(item, VerifyTrace) and item.plan == "A" and item.cycle == t.cycle and len(item.windows):
                i = int(np.argmin(np.abs(item.windows[:, 0] - t.start)))
                if np.isfinite(item.scores[i]).any():
                    return item.shifts, item.scores[i]
        return None

    def refine(self, t, width, height, progress):
        label_w = 15
        final_offset, final_drift, final_score = t.candidates[-1]
        seconds = (t.end - t.start) * (1 + final_drift)
        gyro_x = (t.times - t.start) / (t.end - t.start)
        seed_offset, seed_drift, _ = t.candidates[0]
        correction = np.abs((final_offset - seed_offset) + (final_drift - seed_drift) * np.array([t.start, t.end]))
        # A correction smaller than two dots cannot be seen: show the scores around the clock first.
        scores = self.shift_scores(t)
        sweep = .45 if scores and max(correction) * (2 * (width - label_w)) / seconds < 2 else 0
        curve = None
        if progress < sweep and height >= 4:
            i = int(progress / sweep * (len(scores[0]) - 1))
            shift, score = scores[0][i], scores[1][i]
            offset, drift = final_offset + shift, final_drift
            status = f"Verification sweep  {shift * 1000:+.0f} ms  ·  Score {score:.3f}"
            curve = self.shift_curve(width, *scores, i)
        else:
            fraction = np.clip((progress - sweep) / (1 - REFINE_HOLD - sweep), 0, 1)
            offset, drift, score = t.candidates[min(len(t.candidates) - 1, int(fraction * len(t.candidates)))]
            status = f"Offset {offset:+.3f} s  Drift {drift * 1000:+.2f} ms/s  Score {score:.3f}"
        x = gyro_x + ((offset - final_offset) + (drift - final_drift) * t.times) / seconds
        video, gyro, correlation = self.refine_values(t, x, gyro_x)
        names = ("Video", AMBER), ("Gyro", BLUE), ("Overlap", OSD_WHITE)
        labels = legend(*names)
        if len(labels) + len(status) + 2 > width:
            labels = legend(*names[:2])  # the numbers matter more than the third color
        labels.append("  " + status)
        window = f"   {format_clock(round(t.start))}–{format_clock(round(t.end))} video time"
        if len(labels) + len(window) <= width:
            labels.append(window, MUTED)
        lines = axis_plot(height - bool(curve), width, x, video, label_w=label_w,
                          other_x=gyro_x, secondary=gyro, correlation=correlation)
        return [labels, *lines, *([] if curve is None else [curve])]

    @staticmethod
    def refine_values(t, x, gyro_x):
        # Compare the drawn curves at common times, using the recorded gyro samples.
        aligned = np.array([np.interp(x, gyro_x, axis, left=np.nan, right=np.nan) for axis in t.gyro])
        covered = np.isfinite(t.image) & np.isfinite(aligned)
        image = normalise(np.where(covered, t.image, np.nan))
        mean, deviation = moments(aligned, covered)
        r = np.nansum(image * np.where(covered, (aligned - mean) / deviation, np.nan), axis=1)
        r /= np.maximum(covered.sum(axis=1), 1)
        video = np.where((x >= 0) & (x <= 1), image * np.where(r < 0, -1, 1)[:, None], np.nan)
        # The gyro curve stays put while the video slides over it.
        return video, (t.gyro - mean) / deviation, np.minimum(1, np.abs(r))

    @staticmethod
    def shift_curve(width, shifts, scores, cursor):
        label = "Shift score  "
        width -= len(label)
        x = (shifts - shifts[0]) / (shifts[-1] - shifts[0]) * (width * 2 - 1)
        dots = raster(x, 3 * (1 - scores / np.nanmax(scores)), width * 2, 4)
        marker = np.zeros_like(dots)
        marker[:, int(round(x[cursor]))] = True
        return Text(label, MUTED, end="").append_text(braille(dots, marker, MUTED, AMBER, AMBER)[0])

    def verify(self, t, width, height, shown, flash_from, lock):
        windows = t.windows  # in chronological order, as the verification went
        end = t.video_end
        limit = t.limit * 1000
        done = shown == len(windows)
        label_w = 20 if width >= len(windows) + 20 else 8
        no_peak = "too smooth to judge"
        header = legend(("● agree", AMBER), ("× outlier", OUTLIER))
        if label_w < len(no_peak):
            header.append("  ·  ╵ " + no_peak, MUTED)
        if lock:
            header = lock_banner(width, t.plan)
        w, h = width - label_w, height - 3

        def residual_y(ms):
            return np.rint(np.clip((60 - ms) / 120, 0, 1) * (h - 1)).astype(int)

        upper, zero, lower = residual_y(np.array([limit, 0, -limit]))
        ws, we, residual = windows.T
        use = np.abs(residual) <= t.limit
        columns = np.clip(np.rint((ws + we) / 2 / end * (w - 1)).astype(int), 0, w - 1)
        if w >= len(windows):
            # Spread colliding windows by the nearest available columns in time order.
            order = np.arange(len(windows))
            columns = np.maximum.accumulate(np.clip(columns - order, 0, w - len(windows))) + order
        y = np.where(np.isfinite(residual), residual_y(np.nan_to_num(residual) * 1000), h)
        plot = np.full((h + 1, w), " ", dtype="<U1")
        plot[[upper, lower]] = "─"
        plot[zero] = "┄"
        marks = np.where(y == h, "╵", np.where(use, "●", "×"))
        plot[y[:shown], columns[:shown]] = marks[:shown]
        backgrounds = [SURFACE if i < upper or i > lower else TOLERANCE_BG for i in range(h + 1)]
        colors = [[f"{'#4A504F' if i == zero else '#42464B'} on {bg}"] * w
                  for i, bg in enumerate(backgrounds)]
        for i in range(shown):
            row = y[i]
            color = MUTED if row == h else OSD_WHITE if i >= flash_from else AMBER if use[i] else OUTLIER
            colors[row][columns[i]] = half_style(color, backgrounds[row])

        rows = [header]
        labels = {upper: f"+{limit:.0f} ms", zero: "0", lower: f"−{limit:.0f} ms"}
        tick_label = no_peak if label_w >= len(no_peak) else "No peak"
        for i, row in enumerate(plot):
            name = tick_label.ljust(label_w) if i == h else labels.get(i, "").rjust(label_w - 2) + "  "
            label = Text(name, MUTED, end="")
            rows.append(label.append_text(styled(row, colors[i])))
        no_peak_count = np.count_nonzero(~np.isfinite(residual))
        if not done:
            summary = f"{shown} / {len(windows)} windows checked"
        else:
            verdict = ("Verification failed" if t.sd is None else
                       f"{t.agreeing} windows agree · sd {t.sd * 1000:.1f} ms")
            summary = f"{verdict} · {no_peak_count} {no_peak}"
        rows.append(Text(summary, end=""))
        return rows

    def osd_check(self, t, width, height, landed, flash_from, lock):
        searches = t.searches
        shown = searches[:landed]
        panel_w = min(OSD_PANEL_MAX_WIDTH, width // 4) if width >= OSD_PANEL_MIN_WIDTH else 0
        gap = 2 if panel_w else 0
        label_w = 8
        w, h = width - panel_w - gap - label_w, height - 4
        header = legend(("◆ STATS", AMBER), ("▲ ARMED", AMBER), ("╵ no screen found", MUTED))
        if lock:
            header = lock_banner(width, "C")
        elif len(header) > width:
            header = Text("◆ STATS ▲ ARMED ", AMBER, end="").append("╵no screen found", MUTED)

        starts, ends, shifts = t.windows.T
        motion_ms = shifts * 1000
        times = np.array([search.predicted for search in searches])
        errors = np.array([search.error_ms for search in searches])
        edges_ms = np.interp(times, t.times, t.correction_ms) + errors
        measured = np.isfinite(errors)
        # Fix the scale for the whole replay so later edges do not move earlier ones.
        span = max(np.abs(t.correction_ms).max() + t.tolerance_ms, np.abs(motion_ms).max(initial=0),
                   np.abs(edges_ms[measured]).max(initial=0))

        def x(times):
            return np.rint(np.clip(times / t.video_end, 0, 1) * (w * 2 - 1)).astype(int)

        def y(ms):
            return np.rint(np.clip((span - ms) / (2 * span), 0, 1) * (h * 4 - 1)).astype(int)

        curve = raster(x(t.times), y(t.correction_ms), w * 2, h * 4)
        motion = np.zeros_like(curve)
        motion[y(motion_ms), x((starts + ends) / 2)] = True
        # Keep motion dots and the fitted line visible when they fall in the same braille cell.
        motion_cells = bits(motion)
        cells = BRAILLE[bits(curve) | motion_cells].tolist() + [[" "] * w]
        column_times = np.linspace(0, t.video_end, w)
        center = np.interp(column_times, t.times, t.correction_ms)
        upper = y(center + t.tolerance_ms) // 4
        lower = y(center - t.tolerance_ms) // 4
        in_overlap = (column_times >= t.times[0]) & (column_times <= t.times[-1])
        row_numbers = np.arange(h + 1)[:, None]
        backgrounds = np.where(in_overlap & (row_numbers >= upper) & (row_numbers <= lower), TOLERANCE_BG, SURFACE)
        foregrounds = np.where(np.pad(motion_cells, ((0, 1), (0, 0))), MUTED, BLUE)
        colors = [[half_style(fg, bg) for fg, bg in zip(foreground, background)]
                  for foreground, background in zip(foregrounds, backgrounds)]
        for i, col in enumerate(x(times[:landed]) // 2):
            search = shown[i]
            row = y(edges_ms[i]) // 4 if measured[i] else h
            mark = ("◆" if search.kind == "STATS" else "▲") if measured[i] else "╵"
            color = MUTED
            if measured[i]:
                color = OSD_WHITE if i >= flash_from else AMBER if abs(errors[i]) <= t.tolerance_ms else RED
            cells[row][col] = mark
            colors[row][col] = half_style(color, backgrounds[row, col])

        thumbs = [Text(" " * panel_w, end="") for _ in range(h + 1)]
        latest = next((search for search in reversed(shown) if np.isfinite(search.error_ms)), None)
        if panel_w and latest is not None and latest.thumbnail is not None:
            source_h, source_w = latest.thumbnail.shape
            aspect = 2 * source_w / source_h
            image_w = min(panel_w, round(h * aspect))
            image_h = min(h, max(1, round(image_w / aspect)))
            pixels = gray_pixels(latest.thumbnail, image_w, image_h).astype(np.uint8)
            top = (h - image_h) // 2
            padding = Text(" " * (panel_w - image_w), end="")
            for i, row in enumerate(half_rows(pixels, GRAY_PALETTE), top):
                thumbs[i] = row.append_text(padding)
            thumbs[h] = Text(latest.kind.ljust(panel_w), MUTED, end="")

        labels = {int(y(0) // 4): "0", 0: f"+{span:.0f} ms"}
        if h > 1:
            labels[h - 1] = f"−{span:.0f} ms"
        rows = [header]
        for i, (row, ink, thumb) in enumerate(zip(cells, colors, thumbs)):
            label = f"{labels.get(i, ''):>{label_w - 1}} "
            rows.append(thumb.append(" " * gap).append(label, MUTED).append_text(styled(row, ink)))
        ticks = "0:00" + format_clock(round(t.video_end)).rjust(w - len("0:00"))
        rows.append(Text(" " * (panel_w + gap + label_w) + ticks, MUTED, end=""))
        if landed < len(searches):
            summary = f"{landed} / {len(searches)} searches"
        else:
            stats = sum(found and search.kind == "STATS" for search, found in zip(searches, measured))
            armed = sum(found and search.kind == "ARMED" for search, found in zip(searches, measured))
            worst = f"{np.abs(errors[measured]).max():.1f} ms" if measured.any() else "—"
            summary = f"{stats} STATS · {armed} ARMED · worst {worst}"
        rows.append(Text(summary, end=""))
        return rows

    def voltage(self, t, width, height, landed, flash_from, lock):
        """Lay the voltages read in the picture over the logged voltage, with the verdict of each window below."""
        view, windows = t.view, t.windows
        done = landed == len(windows)
        # The readings appear with the windows that judge them.
        until = np.inf if done else windows[landed - 1, 1] if landed else -np.inf
        panel_w = min(VOLTAGE_PANEL_MAX_WIDTH, width // 3) if width >= OSD_PANEL_MIN_WIDTH else 0
        gap = 2 if panel_w else 0
        label_w = 8
        w, h = width - panel_w - gap - label_w, height - 4
        if lock:
            header = lock_banner(width, "D")
        else:
            names = ("Read on screen", AMBER), ("Logged", BLUE), ("Overlap", OSD_WHITE), ("× outlier", OUTLIER)
            header = legend(*names)
            if len(header) > width:
                header = legend(*names[:2])

        # Follow the logs. Without a clock there is no logged voltage to show, so draw every reading.
        logged = np.isfinite(t.volts)
        start, end = t.times[logged][[0, -1]] if logged.any() else (0.0, t.video_end)
        low, high = voltage_scale(t.volts if logged.any() else view.volts)

        def x(times):
            return (times - start) / max(end - start, 1e-9) * (w * 2 - 1)

        def y(volts):
            return (high - volts) / (high - low) * (h * 4 - 1)

        shown = ((view.times >= start) & (view.times <= min(end, until)) & (view.volts >= low) & (view.volts <= high))
        readings = np.zeros((h * 4, w * 2), bool)
        readings[np.rint(y(view.volts[shown])).astype(int), np.rint(x(view.times[shown])).astype(int)] = True
        inside = (t.times >= start) & (t.times <= end)
        plot = braille(readings, raster(x(t.times[inside]), y(t.volts[inside]), w * 2, h * 4))

        marks, colors = [" "] * w, [MUTED] * w
        for i, (begin, stop, residual) in enumerate(windows[:landed]):
            column = int(np.clip(x((begin + stop) / 2) // 2, 0, w - 1))
            if np.isnan(residual):
                if marks[column] == " ":
                    marks[column] = "╵"
            elif marks[column] != "×":  # an outlier stays visible under a neighbor that agrees
                agrees = abs(residual) <= t.limit
                marks[column] = "●" if agrees else "×"
                colors[column] = OSD_WHITE if i >= flash_from else AMBER if agrees else OUTLIER

        labels = {0: f"{high:.2f} v", h - 1: f"{low:.2f} v", h: "10 s"}
        thumbs = self.voltage_crops(view, until, panel_w, h + 1)
        rows = [header]
        for i, (row, thumb) in enumerate(zip((*plot, styled(marks, colors)), thumbs)):
            rows.append(thumb.append(" " * gap).append(f"{labels.get(i, ''):>{label_w - 1}} ", MUTED).append_text(row))
        first, last = (format_clock(round(time)) for time in (start, end))
        rows.append(Text(" " * (panel_w + gap + label_w) + first + last.rjust(w - len(first)), MUTED, end=""))
        summary = f"{np.count_nonzero(view.times <= until)} frames read"
        if not done:
            summary += f" · {landed} / {len(windows)} windows checked"
        elif t.sd is not None:
            summary += f" · {np.count_nonzero(np.abs(windows[:, 2]) <= t.limit)} windows agree · sd {t.sd * 1000:.1f} ms"
        rows.append(Text(summary, end=""))
        return rows

    @staticmethod
    def voltage_crops(view, until, width, height):
        """Stack the latest pictures of the voltage that fit, each above the value read in it."""
        rows = []
        for crop in reversed(view.crops if width else ()):
            if crop.time > until:
                continue
            source_h, source_w = crop.image.shape
            image_h = max(1, round(width * source_h / source_w / 2))
            if len(rows) + image_h + 1 > height:
                break
            # Average blocks of 3×3 pixels, or most of the thin strokes would fall between the terminal pixels.
            blocks = crop.image[:source_h // 3 * 3, :source_w // 3 * 3].reshape(source_h // 3, 3, source_w // 3, 3)
            pixels = gray_pixels(blocks.mean(axis=(1, 3)), width, image_h).astype(np.uint8)
            label = f"{crop.volts:.2f}v at {format_clock(round(crop.time))}"
            rows = [*half_rows(pixels, GRAY_PALETTE), Text(f"{label:<{width}}", AMBER, end=""), *rows]
        return rows + [Text(" " * width, end="") for _ in range(height - len(rows))]


class SyncReplay(ModalScreen[None]):
    """Use the same scenes as Render while giving the viewer control over playback."""

    BINDINGS = [
        Binding("left", "previous", show=False), Binding("right", "next", show=False),
        Binding("space", "pause", show=False), Binding("escape", "dismiss", show=False),
    ]

    def __init__(self, record):
        super().__init__()
        self.record = record
        self.trace = record.trace  # a later render of the recording starts a new list
        self.scene, self.elapsed, self.paused = 0, 0.0, False

    def compose(self):
        with Vertical(id="replay-dialog"):
            yield Static(f"SYNC REPLAY · {self.record.display_name}", classes="section", markup=False)
            yield SyncScope(self.record, id="replay-scope")
            yield Static(id="replay-controls")

    def on_mount(self):
        self.clock = self.app.station.clock()
        self.set_interval(.1, self.tick)
        self.controls()
        self.call_after_refresh(self.paint)

    def scenes(self):
        return [None] * bool(self.trace.samples) + [item for _, item in self.trace.later]

    def tick(self):
        now = self.app.station.clock()
        if not self.paused and self.app.animation_level != "none":
            self.elapsed += now - self.clock
            scenes = self.scenes()
            seconds = SCENE_SECONDS[type(scenes[self.scene])]
            if self.elapsed >= seconds and self.scene < len(scenes) - 1:
                self.elapsed -= seconds
                self.scene += 1
        self.clock = now
        self.paint()

    def paint(self):
        scenes = self.scenes()
        item = scenes[self.scene]
        last = self.record.trace is self.trace and self.scene == len(scenes) - 1
        self.query_one(SyncScope).state(
            item, self.elapsed / SCENE_SECONDS[type(item)], note="Replay",
            error=self.record.sync_error if last else "")

    def controls(self):
        status = "Paused" if self.paused else "Playing"
        self.query_one("#replay-controls", Static).update(
            f"←/→  Scene   Space  Pause/resume   Esc  Close   ·   {status}", layout=False)

    def change(self, step):
        self.scene = min(len(self.scenes()) - 1, max(0, self.scene + step))
        self.elapsed = 0
        self.paint()

    def action_previous(self):
        self.change(-1)

    def action_next(self):
        self.change(1)

    def action_pause(self):
        self.paused = not self.paused
        self.controls()
