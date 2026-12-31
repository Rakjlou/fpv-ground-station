"""Show how the shorts and the compilations are chosen, in the style of the sync scenes.

The scene of a flight plays the whole video in half a minute, slower where something happens. The drone flies in the volume
of the portrait view, which lights up in the color of the current figure, beside warning lights like those of a dashboard.
The timeline grows below. At the end of the flight, boxes close around the sequences that become shorts.

The scene of a compilation goes from flight to flight: the shorts on the timeline, the election of their moments, then the
cuts, which join the reel at the bottom.

Everything comes from HighlightTrace and CompilationTrace. A picture depends only on the trace, the size and the progress.
"""

from functools import lru_cache

import numpy as np
from rich.text import Text

from ..console import format_clock
from ..portrait import CORNER_REACH, CORNERS, MARGIN, WIDTH, project, world_points
from ..sync_trace import CompilationTrace
from .model import flight_label
from .plot import BRAILLE, bits, raster, styled
from .widgets import AMBER, BLUE, GREEN, MUTED, OSD_WHITE, RED, SURFACE, count_label

# Glyph, name and color of each type of figure, from the most to the least striking. The first active one lights the volume.
FIGURES = {
    "crash": ("×", "CRASH", RED),
    "dive": ("↓", "DIVE", "#FF8A4C"),
    "trick": ("↻", "TRICK", "#E58CFF"),
    "gap": ("║", "GAP", BLUE),
    "orbit": ("○", "ORBIT", AMBER),
    "slalom": ("≈", "SLALOM", "#7FE0D0"),
    "low_fast": ("»", "LOW & FAST", GREEN),
    "smooth": ("~", "SMOOTH", "#9FB4C7"),
}
FREE_FLIGHT = ("·", "FREE FLIGHT", OSD_WHITE)
DIM = "#393C40"
CURVE = "#6B5A2E"           # interest without a figure
BARS = " ▁▂▃▄▅▆▇█"
DARK = "#121315"            # text on a lit warning light

HIGHLIGHT_SECONDS = 28      # length of the scene of a flight
PLAY_PART = .8              # part of it that plays the flight. The rest draws the shorts
FIGURE_SHARE = .6           # part of the playback spent on the short figures, up to MAX_SLOWDOWN times slower
MAX_SLOWDOWN = 6
SHORT_FIGURES = ("crash", "dive", "trick", "gap")
GLOW = ((0, .34), (.012, .22), (.024, .12))  # age as a part of the scene, and strength of the light of the last figure
TRAIL_SECONDS = 2.5         # of flight
TELLTALE_W = 18             # terminal cells
SIDE_MIN_WIDTH = 56         # below it, the warning lights shrink to one row
VOLUME_MIN_HEIGHT = 6
MAX_CURVE_ROWS = 4
MODEL_SCALE = 1.15          # larger than in the video, to stay readable with terminal dots

STAGE_SECONDS = 4.5         # for each flight of a compilation with a short
REEL_SECONDS = 3            # the finished compilation
MAX_ELECTION_SECONDS = 45
BLOCKS_PART, ELECTION_PART = .2, .55  # ends of the first two parts of a stage: the shorts, then their moments
LANES = 3                   # rows for moments that overlap


def figure(kind):
    return FIGURES.get(kind, FREE_FLIGHT)


def figures_label(events):
    """Name each type of figure once, in its color."""
    kinds = [kind for kind in FIGURES if any(event.type == kind for event in events)]
    if not kinds:
        return Text("Free flight", MUTED)
    return Text(", ").join(Text(figure(kind)[1].capitalize(), figure(kind)[2]) for kind in kinds)


def scene_seconds(trace):
    if isinstance(trace, CompilationTrace):
        return min(MAX_ELECTION_SECONDS, len(_stages(trace)) * STAGE_SECONDS + REEL_SECONDS)
    return HIGHLIGHT_SECONDS


def blend(color, strength, base=SURFACE):
    mixed = (round(int(b, 16) + (int(c, 16) - int(b, 16)) * strength)
             for c, b in ((color[i:i + 2], base[i:i + 2]) for i in (1, 3, 5)))
    return "#%02x%02x%02x" % tuple(mixed)


class Canvas:
    """A grid of characters with one style each."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.cells = np.full((height, width), " ")
        self.styles = np.full((height, width), "", object)

    def put(self, x, y, text, style):
        """Write a text and leave out what does not fit."""
        for i, char in enumerate(text, x):
            if 0 <= i < self.width and 0 <= y < self.height:
                self.cells[y, i], self.styles[y, i] = char, style

    def rows(self):
        return [styled(cells, styles.tolist()) for cells, styles in zip(self.cells, self.styles)]


# ------------------------------------------------------------------------------------------------ timeline
def _column(seconds, total, width):
    return min(width - 1, max(0, int(seconds / total * width)))


@lru_cache(maxsize=64)
def _bars(trace, width):
    """Highest interest in each column, from 0 to 1."""
    values = np.nan_to_num(trace.interest)
    edges = np.linspace(0, len(values), width + 1).astype(int)
    peaks = np.array([values[a:max(b, a + 1)].max(initial=0) for a, b in zip(edges, edges[1:])])
    return peaks / max(peaks.max(initial=0), 1e-9)


def _column_colors(events, total, width):
    colors = [CURVE] * width
    for kind in reversed(FIGURES):
        for event in events:
            if event.type == kind:
                a, b = _column(event.start, total, width), _column(event.end, total, width)
                colors[a:b + 1] = [figure(kind)[2]] * (b + 1 - a)
    return colors


def _draw_curve(canvas, top, rows, bars, colors, until=None):
    """Draw the interest as bars, up to the column `until`, on a dim base line."""
    until = len(bars) if until is None else until
    for x, level in enumerate(bars):
        if x >= until:
            canvas.put(x, top + rows - 1, "·", DIM)
            continue
        eighths = max(1, round(level * rows * 8))
        for row in range(rows):
            filled = min(8, max(0, eighths - 8 * (rows - 1 - row)))
            if filled:
                canvas.put(x, top + row, BARS[filled], colors[x])


def _draw_box(canvas, top, rows, start, end, label, color, reveal=1.0):
    """Close a box around some columns, from left to right as `reveal` goes to 1."""
    end = max(end, start + 2)
    if end >= canvas.width:
        start, end = max(0, start - (end - canvas.width + 1)), canvas.width - 1
    reach = start + round((end - start) * reveal)
    for x in range(start, reach + 1):
        corner = 0 if x == start else 2 if x == end else 1
        canvas.put(x, top, "╭─╮"[corner], color)
        canvas.put(x, top + rows + 1, "╰─╯"[corner], color)
    for y in range(top + 1, top + rows + 1):
        canvas.put(start, y, "│", color)
        if reach == end:
            canvas.put(end, y, "│", color)
    if reveal >= 1:
        inside = end - start - 1
        for text in (f" {label} ", label, label.partition(" ")[0]):
            if len(text) <= inside:
                canvas.put(start + 1 + (inside - len(text)) // 2, top, text, f"bold {color}")
                break


def shorts_strip(plan, width):
    """The shorts of a flight on its timeline, for its sheet."""
    canvas = Canvas(width, 3)
    canvas.put(0, 1, "─" * width, DIM)
    for number, cut in enumerate(plan.shorts, 1):
        for event in cut.events:
            a, b = (_column(at, plan.seconds, width) for at in (event.start, event.end))
            canvas.put(a, 1, "▬" * (b + 1 - a), figure(event.type)[2])
        _draw_box(canvas, 0, 1, *(_column(at, plan.seconds, width) for at in (cut.start, cut.end)), f"{number}", GREEN)
    return Text("\n").join(canvas.rows())


# ------------------------------------------------------------------------------------------------ flight
@lru_cache(maxsize=8)
def _playback(trace):
    """Return the sample shown at each step of the playback, slower during the short figures."""
    n = len(trace.interest)
    busy = np.zeros(n, bool)
    for event in trace.events:
        if event.type in SHORT_FIGURES:
            busy[max(0, int((event.start - .5) * trace.rate)):int((event.end + .5) * trace.rate) + 1] = True
    share = busy.mean() if n else 0
    slowdown = min(MAX_SLOWDOWN, max(1, FIGURE_SHARE / (1 - FIGURE_SHARE) * (1 - share) / share)) if 0 < share < 1 else 1
    return np.r_[0, np.cumsum(np.where(busy, slowdown, 1))] / max(1, np.where(busy, slowdown, 1).sum())


def _sample(trace, progress):
    played = min(1, max(0, progress / PLAY_PART))
    return min(len(trace.interest) - 1, int(np.searchsorted(_playback(trace), played, "right")) - 1)


def _active(trace, seconds):
    """The figures at this time. A short one lasts at least a third of a second, or the playback could skip it."""
    return [kind for kind in FIGURES if any(
        event.type == kind and event.start <= seconds < max(event.end, event.start + .34) for event in trace.events)]


def _polyline(groups):
    """Join lines into one series, with a gap between them."""
    gap = np.full((len(groups), 1, 2), np.nan)
    return np.concatenate((groups, gap), axis=1).reshape(-1, 2)


def _drone_model():
    """Lines of a small quad in the body frame: x forward, y to the left, z up."""
    turn = np.linspace(0, 2 * np.pi, 9)
    lines = []
    for x, y in ((.62, .62), (.62, -.62), (-.62, .62), (-.62, -.62)):
        lines.append(np.linspace((0, 0, 0), (x, y, 0), 9))
        lines.append(np.column_stack((x + .36 * np.cos(turn), y + .36 * np.sin(turn), np.full(9, .08))))
    lines.append(np.linspace((0, 0, .1), (.95, 0, .1), 9))  # the nose
    return np.array(lines) * MODEL_SCALE


DRONE = _drone_model()


def _corner_marks():
    marks = []
    for corner in CORNERS:
        for axis in range(3):
            end = corner.copy()
            end[axis] -= np.sign(end[axis]) * CORNER_REACH * 1.6
            marks.append((corner, end))
    return np.array(marks)


@lru_cache(maxsize=4)
def _room(width, height):
    """Place the volume in the cells: the scale, the shift, the corner marks and the cells inside the volume."""
    scale = min(2 * width / WIDTH, 4 * height / MARGIN)
    shift = np.array((2 * width - WIDTH * scale, 4 * height - MARGIN * scale)) / 2
    marks = raster(*(_polyline(project(_corner_marks())[0]) * scale + shift).T, 2 * width, 4 * height)
    corners = project(CORNERS)[0] * scale + shift
    x, y = np.meshgrid(2 * np.arange(width) + 1, 4 * np.arange(height) + 2)
    inside = np.zeros((height, width), bool)
    for axis in range(3):  # the outline of a box is the union of its six faces
        for side in (-1, 1):
            quad = corners[np.sign(CORNERS[:, axis]) == side][[0, 1, 3, 2]]
            edges = np.roll(quad, -1, axis=0) - quad
            cross = [ex * (y - qy) - ey * (x - qx) for (ex, ey), (qx, qy) in zip(edges, quad)]
            inside |= np.all(np.array(cross) >= 0, axis=0) | np.all(np.array(cross) <= 0, axis=0)
    return scale, shift, marks, inside


def _volume(trace, i, width, height, color, glow):
    """Draw the drone and its trail in the volume. The last layer that has a dot in a cell gives its color."""
    scale, shift, marks, inside = _room(width, height)

    def dots(points):
        return raster(*(points * scale + shift).T, 2 * width, 4 * height)

    layers = [(marks, color if glow else MUTED)]
    if trace.offset is not None and np.isfinite(trace.offset[i]).all() and np.isfinite(trace.rotation[i]).all():
        centre, offset = trace.centre[i].astype(float), trace.offset[i].astype(float)
        spots = project(world_points(centre)[0])[0]
        layers.insert(0, (dots(_polyline(spots[:, None])), DIM))
        trail = trace.centre[max(0, i - round(TRAIL_SECONDS * trace.rate)):i + 1:2].astype(float)
        trail = trail + trace.offset[max(0, i - round(TRAIL_SECONDS * trace.rate)):i + 1:2] - centre
        layers.append((dots(project(trail)[0]), blend(color, .6)))
        layers.append((dots(_polyline(project(DRONE @ trace.rotation[i].T + offset)[0])), OSD_WHITE))
    else:
        layers.insert(0, (dots(_polyline(project(world_points(np.zeros(3))[0])[0][:, None])), DIM))
    cells = np.zeros((height, width), np.uint64)
    colors = np.full((height, width), DIM, object)
    for layer, tint in layers:
        drawn = bits(layer)
        cells |= drawn
        colors[drawn > 0] = tint
    if glow:
        light = f" on {blend(color, glow)}"
        colors[inside] = [tint + light for tint in colors[inside]]
    return [styled(BRAILLE[row], tints.tolist()) for row, tints in zip(cells, colors)]


def _telltales(trace, seconds, active, height):
    """One warning light per figure: dark until it is seen, lit while it lasts, then in its color with a count."""
    rows = []
    for kind, (glyph, name, color) in FIGURES.items():
        count = sum(event.type == kind and event.start <= seconds for event in trace.events)
        text = f" {glyph} {name:<{TELLTALE_W - 7}}{count or '':>2} "
        style = f"bold {DARK} on {color}" if kind in active else f"{color} on {blend(color, .1)}" if count else f"{DIM}"
        rows.append(Text(text, style, end=""))
    if height >= len(rows):
        above = (height - len(rows)) // 2
        blank = Text(" " * TELLTALE_W, end="")
        return [blank] * above + rows + [blank] * (height - len(rows) - above)
    return rows[:height]


def _lights(trace, seconds, active, width):
    """The warning lights in one row, for a narrow panel."""
    row = Text(end="", no_wrap=True)
    for kind, (glyph, _, color) in FIGURES.items():
        seen = any(event.type == kind and event.start <= seconds for event in trace.events)
        row.append(f" {glyph} ", f"bold {DARK} on {color}" if kind in active else color if seen else DIM)
    row.truncate(width)
    return row


def _box_label(number, cut):
    return f"{number} · {cut.score:.1f}"


def highlight_scene(trace, width, height, progress):
    """Return the rows of the scene of a flight."""
    i = _sample(trace, progress)
    seconds = i / trace.rate
    playing = progress < PLAY_PART
    active = _active(trace, seconds) if playing else []
    color, glow = OSD_WHITE, 0
    for age, strength in GLOW:
        if playing and (kinds := _active(trace, _sample(trace, progress - age) / trace.rate)):
            color, glow = figure(kinds[0])[2], strength
            break

    side = width >= SIDE_MIN_WIDTH
    curve = min(MAX_CURVE_ROWS, max(1, (height - 3) // 4))
    room = height - (curve + 3) - (not side)
    if room < VOLUME_MIN_HEIGHT:
        curve = max(1, height - 3 - (height > 4))
        body = [_lights(trace, seconds, active, width)] if height > 4 else []
    else:
        drawn = _volume(trace, i, width - TELLTALE_W if side else width, room, color, glow)
        if side:
            body = [row.append_text(light) for row, light in zip(drawn, _telltales(trace, seconds, active, room))]
        else:
            body = [_lights(trace, seconds, active, width), *drawn]

    canvas = Canvas(width, curve + 2)
    until = _column(seconds, trace.seconds, width) + 1 if playing else width
    _draw_curve(canvas, 1, curve, _bars(trace, width), _column_colors(trace.events, trace.seconds, width), until)
    if playing:
        for y in range(1, curve + 1):
            canvas.put(until - 1, y, "┃", OSD_WHITE)
        status = Text(f"{format_clock(int(seconds))} / {format_clock(round(trace.seconds))}  ", MUTED, end="")
        for kind in active:
            status.append(f"{figure(kind)[1]}  ", f"bold {figure(kind)[2]}")
    else:
        status = _draw_selection(canvas, curve, trace, (progress - PLAY_PART) / (1 - PLAY_PART))
    status.truncate(width)
    return [*body, *canvas.rows(), status]


def _draw_selection(canvas, curve, trace, done):
    """Close a box around each short, one after the other. The other sequences only keep their score."""
    def columns(cut):
        return (_column(at, trace.seconds, canvas.width) for at in (cut.start, cut.end))

    if done > .1:
        for sequence in trace.sequences:
            if sequence.score < trace.min_score:
                start, end = columns(sequence)
                canvas.put((start + end) // 2 - 1, 0, f"{sequence.score:.1f}", MUTED)
    step = .6 / max(1, len(trace.shorts))
    closed = 0
    for number, cut in enumerate(trace.shorts, 1):
        reveal = (done - .15 - step * (number - 1)) / step
        if reveal > 0:
            fresh = reveal < 1.4 and done < .95
            _draw_box(canvas, 0, curve, *columns(cut), _box_label(number, cut), OSD_WHITE if fresh else GREEN, min(1, reveal))
            closed += reveal >= 1
    if trace.shorts:
        total = sum(cut.seconds for cut in trace.shorts[:closed])
        return Text(f"{count_label(closed, 'short')} · {format_clock(round(total))}", f"bold {GREEN}", end="").append(
            f"   score {trace.min_score:.1f} or more", f"not bold {MUTED}")
    best = max((sequence.score for sequence in trace.sequences), default=None)
    return Text("No short", f"bold {AMBER}", end="").append(
        "   no sequence of action" if best is None else f"   the best sequence has {best:.1f}, a short needs {trace.min_score:.1f}",
        f"not bold {MUTED}")


# ------------------------------------------------------------------------------------------------ compilation
@lru_cache(maxsize=8)
def _stages(trace):
    return tuple(flight for flight in trace.flights if flight.moments)


@lru_cache(maxsize=32)
def _lanes(flight):
    """Put moments that overlap on different rows."""
    ends, lanes = [], []
    for moment in flight.moments:
        lane = next((i for i, end in enumerate(ends) if end <= moment.start), len(ends))
        ends[lane:lane + 1] = [moment.end]
        lanes.append(min(lane, LANES - 1))
    return tuple(lanes)


def _draw_moments(canvas, top, flight, scanned):
    """Show the candidates, with the rank of the chosen ones once the scan has passed them."""
    for i, (moment, rank, lane) in enumerate(zip(flight.moments, flight.chosen, _lanes(flight))):
        if i > scanned:
            break
        a, b = (_column(at, flight.seconds, canvas.width) for at in (moment.start, moment.end))
        b = max(b, a + 2)
        color = figure(moment.type)[2]
        if i == int(scanned):
            style, label = f"bold {DARK} on {OSD_WHITE}", f"{moment.score:.1f}"
        elif rank:
            style, label = f"bold {DARK} on {color}", f"{rank}"
        else:
            style, label = f"{blend(color, .5)} on {blend(color, .12)}", f"{moment.score:.1f}"
        canvas.put(a, top + lane, label.center(b + 1 - a)[:b + 1 - a], style)


def _draw_cut(canvas, top, rows, flight, cut, reveal):
    """Zoom on the short that holds a cut, and close the scissors on what the compilation keeps."""
    short = min(flight.shorts, key=lambda s: abs((s.start + s.end) - (cut.start + cut.end)))
    start, end = min(short.start, cut.start), max(short.end, cut.end)
    values = np.nan_to_num(flight.interest)
    rate = len(values) / flight.seconds
    at = start + (np.arange(canvas.width) + .5) / canvas.width * (end - start)
    bars = np.interp(at * rate, np.arange(len(values)), values) / max(values.max(initial=0), 1e-9)
    colors = [next((figure(kind)[2] for kind in FIGURES if any(
        event.type == kind and event.start <= t <= event.end for event in (*short.events, *cut.events))), CURVE) for t in at]
    left = _column((cut.start - start) * reveal, end - start, canvas.width)
    right = _column((end - start) - (end - cut.end) * reveal, end - start, canvas.width)
    colors = [color if left <= x <= right else DIM for x, color in enumerate(colors)]
    _draw_curve(canvas, top, rows, bars, colors)
    for x in (left, right):
        for y in range(top, top + rows):
            canvas.put(x, y, "┃", OSD_WHITE if reveal < 1 else GREEN)


def _draw_reel(canvas, y, trace, cuts):
    """The compilation so far, with one block per cut."""
    canvas.put(0, y, "─" * canvas.width, DIM)
    position = 0.0
    for number, cut in enumerate(cuts, 1):
        a = round(position / trace.seconds * canvas.width)
        position += cut.seconds
        b = max(a + 1, round(position / trace.seconds * canvas.width) - 1)
        canvas.put(a, y, f"{number}".center(b - a)[:b - a], f"bold {DARK} on {figure(cut.type)[2]}")


def compilation_scene(trace, width, height, progress):
    """Return the rows of the scene of a compilation."""
    stages = _stages(trace)
    clock = progress * (len(stages) * STAGE_SECONDS + REEL_SECONDS) / STAGE_SECONDS
    index = min(int(clock), len(stages) - 1)
    part = min(1, clock - index)
    flight = stages[index]
    curve = min(MAX_CURVE_ROWS, max(1, (height - 9) // 3))
    canvas = Canvas(width, max(height, 2 * curve + LANES + 5))
    y = 0
    canvas.put(0, y, f"FLIGHT {index + 1}/{len(stages)}  {flight_label(flight.name).strip()}", f"bold {AMBER}")
    canvas.put(width - 24, y, f"{count_label(len(flight.shorts), 'short')}, {count_label(len(flight.moments), 'moment')}".rjust(24), MUTED)
    y += 1
    events = [event for short in flight.shorts for event in short.events]
    _draw_curve(canvas, y + 1, curve, _bars(flight, width), _column_colors(events, flight.seconds, width))
    for number, short in enumerate(flight.shorts, 1):
        reveal = part / BLOCKS_PART * len(flight.shorts) - (number - 1)
        if reveal > 0:
            _draw_box(canvas, y, curve, *(_column(at, flight.seconds, width) for at in (short.start, short.end)),
                      _box_label(number, short), GREEN if any(short.start < c.end and short.end > c.start for c in flight.cuts)
                      and part > ELECTION_PART else MUTED, min(1, reveal))
    y += curve + 2
    if part > BLOCKS_PART:
        scan = (part - BLOCKS_PART) / (ELECTION_PART - BLOCKS_PART)
        _draw_moments(canvas, y, flight, scan * len(flight.moments))
    y += LANES
    shown = 0
    if part > ELECTION_PART and flight.cuts:
        turn = (part - ELECTION_PART) / (1 - ELECTION_PART) * len(flight.cuts)
        current = min(int(turn), len(flight.cuts) - 1)
        reveal = min(1, (turn - current) * 2)
        shown = current + (reveal >= 1)
        cut = flight.cuts[current]
        label = f"CUT {format_clock(int(cut.start))} to {format_clock(int(cut.end))}  {cut.seconds:.0f} s"
        canvas.put(0, y, label, f"bold {GREEN if reveal >= 1 else OSD_WHITE}")
        _draw_cut(canvas, y + 1, curve, flight, cut, reveal)
    elif part > ELECTION_PART:
        canvas.put(0, y, "Nothing kept: other moments are better or more varied", MUTED)
    kept = [cut for earlier in stages[:index] for cut in earlier.cuts] + list(flight.cuts[:shown])
    y += curve + 1
    canvas.put(0, y, f"REEL  {format_clock(round(sum(cut.seconds for cut in kept)))} / {format_clock(round(trace.seconds))}",
               f"bold {OSD_WHITE}")
    _draw_reel(canvas, y + 1, trace, kept)
    return canvas.rows()[:height] if height > y + 1 else [*canvas.rows()[:max(0, height - 2)], *canvas.rows()[y:y + 2]][:height]
