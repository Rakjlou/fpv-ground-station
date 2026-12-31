"""Find the moments of a flight that are worth a short video. The same flight always gives the same result.

The search has three levels:

1. **Events** are typed moments with a strength: gap, trick, dive, slalom, orbit, low_fast, smooth and crash.
2. **Interest** is one value per frame: airspeed, nearness of the surroundings and events, minus a bad picture.
3. **Sequences** are stretches of continuous flight. A sequence starts when the interest exceeds CALM and lasts until the
   accumulated calm exceeds LULL. Its length comes from the action alone, without a limit. A landing, a crash or a lost
   picture always ends it. Its score is on one scale for all flights, so a flight can have no highlight at all.

A compilation cuts **moments** out of the sequences of several flights: an action with its run-up and its exit.

The thresholds come from tests on 55 flights of one 75 mm whoop, reviewed by its pilot (see docs/shorts.md).
"""
from collections import Counter
from collections.abc import Iterable, Sequence as Items
from dataclasses import dataclass, field, replace

import numpy as np

from .flightdata import true_runs
from .overlay import FPS
from .signals import PICTURE_FPS, Signals
from .trim import join_ranges

# ------------------------------------------------------------------------------------------------ thresholds
MAX_COAST_S = 3.0          # s, a shorter stop of the motors without a shock is a dive, not a landing
BUMP_G = 5.0               # g, frames around such a shock are not used by the other detectors
CRASH_G = 6.0              # g, followed by a stop of the motors
GAP_OPENING = 0.7          # rad/s on both sides of the picture, averaged over 5 frames
FAST_GAP_OPENING = 1.3     # rad/s, on a single frame: a thin gate at speed fills only one to three frames
FAST_GAP_AVERAGE = 0.35    # rad/s, the same average as GAP_OPENING
FAST_GAP_NEAR = 1.5        # rad/s
FAST_GAP_APPROACH = ((6, 0.65), (8, 0.45))  # frames before the gate and rad/s: a real gate grows, a glitch does not
TRICK_ROTATION = 200.0     # ° around one axis while the drone is upside down
DIVE_CAMERA = -0.5         # vertical part of the camera axis, 30° below the horizon
DIVE_EXIT_CAMERA = -0.2
DIVE_DROP_M = 4.0          # about meters
DIVE_SINK = 3.5            # about m/s
DIVE_MAX_SINK = 14.0       # a faster fall means that the attitude in the log is wrong, as after an impact
DIVE_MIN_SPEED = 0.3       # g
DIVE_SKY = (1.3, 1.18)     # median and minimum of Signals.sky: the sky stays in view, so the camera is not pointing down
TURN_RATE = 45.0           # °/s
SLALOM_TURNS = 5
ORBIT_RATE = 20.0          # °/s
ORBIT_SLIP = 0.08          # g, sideways out of the turn
ORBIT_SWEEP = 270.0        # °
LOW_GROUND_RATE = 5.0      # 1/s
LOW_SPEED = 0.38           # g
LOW_HEIGHT = 5.5           # height index, 100 * airspeed / ground rate: 1 to 3 near the grass, 7 and more up high
LOW_MIN_S = 2.0
OUTDOOR_SPEED = 0.46       # g, 95th percentile. Indoor flights stay below it, and furniture then passes for ground
SMOOTH_STICKS = 1.0        # stick travel per second
SMOOTH_SPEED = 0.3         # g
SMOOTH_MIN_S = 8.0
CRUISE_MIN_S = 40.0        # a sequence with only smooth flight must be this long, or turn at TURN_RATE on average

CALM = 1.2                 # interest below it is a lull
LULL = 2.5                 # accumulated interest below CALM that ends a sequence (interest seconds)
MIN_SUM = 2.0              # accumulated interest above CALM that makes a sequence (interest seconds)
PEAK_S = 8.0               # the score looks at the best 8 s of the sequence
LOST_PICTURE_S = 1.2
BREATH_S = 2 / 3           # s kept at both ends of a sequence

EVENT_INTEREST = {"gap": 1.6, "trick": 3.0, "dive": 2.5}                  # short events, over 3 s
STATE_INTEREST = {"slalom": 0.4, "orbit": 0.5, "low_fast": 0.5, "smooth": 0.25}  # long events, on each frame

# Clips. The pilot found shorter exits too aggressive.
SHORT_RUN_UP_S = 1.0       # before a whole sequence
RUN_UP_S = 1.8             # before an action of a compilation
EXIT_S = 2.5
DIVE_EXIT_S = (3.0, 0.25, 5.5)  # s, part of the length of the dive, and maximum: show how the drone gets stable again
JOIN_S = 4.0               # two actions closer than this stay in one cut
MAX_GROUP_S = 24.0         # unless the cut gets longer than this
STATE_CLIP_S = 8.0         # a compilation keeps the best part of an orbit, a slalom or a low pass
MIN_CLIP_S = 2.5
CRASH_MARGIN_S = 0.3       # a clip stops this long before a crash
STOP_MARGIN_S = 0.2        # and this long before the motors stop
# From the most to the least important: the first type of a moment names it.
MOMENT_VALUE = {"dive": 1.3, "trick": 1.2, "orbit": 0.9, "gap": 0.9, "slalom": 0.8, "low_fast": 0.7}
TYPE_REPEAT, FLIGHT_REPEAT = 0.45, 0.25  # score lost by a moment for each one already kept of its type and flight
GOOD_MOMENT = 4.0          # a moment this good comes along if it follows a kept one within JOIN_S


@dataclass(frozen=True)
class Event:
    type: str
    start: float     # seconds in the source video
    end: float
    strength: float  # its unit depends on the type
    detail: str = ""


@dataclass(frozen=True)
class Sequence:
    start: float  # seconds in the source video
    end: float
    type: str     # the event type that takes the most place, or free_flight
    score: float
    events: tuple[Event, ...]


@dataclass
class Moment:
    flight: int   # position of the flight in the compilation
    start: float  # seconds in the source video
    end: float
    type: str
    score: float
    events: list[Event] = field(default_factory=list)


@dataclass
class Analysis:
    signals: Signals
    events: list[Event]
    usable: np.ndarray    # bool, in flight and away from shocks
    airborne: np.ndarray  # bool
    crashes: list[int]    # frames
    speed: np.ndarray     # g, relative airspeed
    interest: np.ndarray


# ------------------------------------------------------------------------------------------------ series
def _box(x: np.ndarray, size: int) -> np.ndarray:
    return np.convolve(np.nan_to_num(x), np.ones(size) / size, "same")


def _median(x: np.ndarray, size: int) -> np.ndarray:
    padded = np.pad(np.nan_to_num(x), size // 2, "edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, size), axis=1)[:len(x)]


def _peaks(x: np.ndarray, threshold: float, gap: int) -> list[tuple[int, float]]:
    """Return the frames and values of the peaks above the threshold, at least `gap` frames apart, in order."""
    rest = x.copy()
    peaks = []
    while len(rest) and rest.max() > threshold:
        i = int(rest.argmax())
        peaks.append((i, float(x[i])))
        rest[max(0, i - gap):i + gap] = 0
    return sorted(peaks)


def _event(kind: str, start: int, end: int, strength: float, detail: str = "") -> Event:
    return Event(kind, round(start / FPS, 2), round(end / FPS, 2), round(float(strength), 2), detail)


def _frames(event: Event) -> tuple[int, int]:
    return max(int(event.start * FPS), 0), int(event.end * FPS)


# ------------------------------------------------------------------------------------------------ detectors
def _airborne(s: Signals) -> np.ndarray:
    airborne = _box(s.flying, 31) > .5
    shock = np.nan_to_num(s.shock)
    for a, b in true_runs(~airborne):
        if a > 0 and b < len(s) and b - a < MAX_COAST_S * FPS and not np.isnan(s.sink[a:b]).any() and shock[a:b].max() < BUMP_G:
            airborne[a:b] = True
    return airborne


def _shocks(s: Signals, airborne: np.ndarray) -> tuple[list[int], list[Event], np.ndarray]:
    """Return the crashes, their events, and the frames on which the other detectors can work."""
    crashes, events = [], []
    bumped = np.zeros(len(s), bool)
    for i, g in _peaks(np.nan_to_num(s.shock), BUMP_G, 45):
        bumped[max(0, i - 8):i + 20] = True
        after = s.flying[i + 15:i + 75]
        if g > CRASH_G and airborne[max(0, i - 60):i].mean() > .8 and (not len(after) or after.mean() < .3):
            crashes.append(i)
            events.append(_event("crash", i, i + FPS, g, f"{g:.0f} g"))
    usable = airborne & ~bumped
    for i in crashes:
        usable[i:i + 3 * FPS] = False
    return crashes, events, usable


def _gaps(s: Signals, usable: np.ndarray, speed: np.ndarray) -> list[Event]:
    """Both sides of the picture move outward at the same time when the drone goes through something."""
    steady = usable & ~(_box(s.picture_roll, 15) > .1)
    bad = np.nan_to_num(s.bad_picture)
    average = np.where(steady, _box(s.opening, 5), 0)
    events = [_event("gap", i - 10, i + 10, value) for i, value in _peaks(average, GAP_OPENING, 20)]

    known = [int((event.start + event.end) * FPS / 2) for event in events]
    near = np.nan_to_num(s.near)

    def approach(i: int, frames: int) -> float:
        values = near[max(0, i - frames):max(0, i - 2)]
        values = values[values > 0]
        return float(np.median(values)) if len(values) > 1 else 0.0

    single = np.where(steady & (bad < .5), np.nan_to_num(s.opening), 0)
    for i, value in _peaks(single, FAST_GAP_OPENING, 20):
        if (all(approach(i, frames) >= rate for frames, rate in FAST_GAP_APPROACH)
                and bad[max(0, i - 15):i + 15].mean() <= .45 and average[i] >= FAST_GAP_AVERAGE
                and near[max(0, i - 2):i + 3].max() > FAST_GAP_NEAR and speed[i] > .35
                and all(abs(i - k) > 20 for k in known)):
            events.append(_event("gap", i - 10, i + 10, value, "fast"))
    return events


def _tricks(s: Signals, usable: np.ndarray) -> list[Event]:
    events = []
    for a, b in true_runs(usable & (np.nan_to_num(s.up, nan=1) < -.2)):
        if 3 <= b - a <= 3 * FPS:
            around = slice(max(0, a - 12), b + 12)
            roll, pitch = (abs(np.nan_to_num(rate)[around].sum()) / FPS for rate in (s.roll, s.pitch))
            if (angle := max(roll, pitch)) > TRICK_ROTATION:
                events.append(_event("trick", a - 10, b + 10, angle / 360, f"{'roll' if roll > pitch else 'flip'} {angle:.0f}°"))
    return events


def _sky_in_view(s: Signals, start: float, end: float) -> bool:
    """Whether the camera sees the sky during a dive, which proves that the attitude in the log is wrong."""
    a, b = (int(seconds * PICTURE_FPS) for seconds in (start, end))
    sky = s.sky[::FPS // PICTURE_FPS][a:b]
    quarter = len(sky) // 4  # the camera can see the sky when it enters and leaves a real dive
    sky = sky[quarter:max(quarter + 1, len(sky) - quarter)]
    return len(sky) > 0 and np.median(sky) > DIVE_SKY[0] and sky.min() > DIVE_SKY[1]


def _dives(s: Signals, usable: np.ndarray, speed: np.ndarray) -> list[Event]:
    """The camera points well below the horizon and the drone loses height. The throttle can stay on."""
    n = len(s)
    camera = _box(.866 * np.nan_to_num(s.nose) + .5 * np.nan_to_num(s.up), 9)
    raw = np.nan_to_num(s.sink)
    sink = raw - _median(raw[::15], 21).repeat(15)[:n]  # remove the slow drift of the accelerometer
    events = []
    for a, b in join_ranges(list(true_runs(usable & (camera < DIVE_CAMERA))), .5 * FPS):
        fall = slice(max(0, a - 15), b + 10)
        drop = np.maximum(sink[fall], 0).sum() / FPS
        if (b - a < .5 * FPS or drop < DIVE_DROP_M or sink[fall].max() < DIVE_SINK
                or raw[fall].max() > DIVE_MAX_SINK or speed[fall].max() < DIVE_MIN_SPEED):
            continue
        start, end = a, b
        while start > max(0, a - 45) and camera[start] < DIVE_EXIT_CAMERA:
            start -= 1
        while end < min(n - 1, b + 15) and camera[end] < DIVE_EXIT_CAMERA:
            end += 1
        if end - start >= .8 * FPS and not _sky_in_view(s, start / FPS, end / FPS):
            events.append(_event("dive", start, end, min(drop, 15), f"{(end - start) / FPS:.1f} s"))
    return events


def _slaloms(s: Signals, usable: np.ndarray, speed: np.ndarray) -> list[Event]:
    """At least SLALOM_TURNS turns in alternating directions, each within 3 s of the previous one."""
    turn = np.where(usable, _box(s.turn, 15), 0)
    turns: list[tuple[int, float]] = []
    for i in range(1, len(turn) - 1):
        value = turn[i]
        if not (abs(value) > TURN_RATE and abs(value) >= abs(turn[i - 1]) and abs(value) > abs(turn[i + 1])):
            continue
        if turns and np.sign(turns[-1][1]) == np.sign(value) and i - turns[-1][0] < 3.5 * FPS:
            if abs(value) > abs(turns[-1][1]):
                turns[-1] = (i, value)
        else:
            turns.append((i, value))
    events = []
    group: list[tuple[int, float]] = []
    for current in [*turns, None]:
        if group and (current is None or current[0] - group[-1][0] > 3 * FPS
                      or np.sign(current[1]) == np.sign(group[-1][1]) or not usable[group[-1][0]:current[0]].all()):
            first, last = group[0][0], group[-1][0]
            if len(group) >= SLALOM_TURNS and speed[first:last].mean() > .25:
                events.append(_event("slalom", first - 15, last + 15, len(group), f"{len(group)} turns"))
            group = []
        if current is not None:
            group.append(current)
    return events


def _orbits(s: Signals, usable: np.ndarray) -> list[Event]:
    """The heading keeps turning one way while the drone slides sideways, out of the turn."""
    turn = _box(np.where(usable, np.nan_to_num(s.turn), 0), 30)
    slip = -np.sign(turn) * _box(s.drag_y, 45)
    events = []
    for a, b in true_runs(usable & (np.abs(turn) > ORBIT_RATE) & (slip > ORBIT_SLIP)):
        sweep = abs(turn[a:b].sum()) / FPS
        if sweep >= ORBIT_SWEEP:
            events.append(_event("orbit", a, b, sweep / 360, f"{sweep:.0f}°"))
    return events


def _low_passes(s: Signals, usable: np.ndarray, speed: np.ndarray) -> list[Event]:
    """The ground rate alone also gets high far above the ground at speed. The airspeed divided by it is a height index."""
    n = len(s)
    average = _box(speed, 31)
    if not s.flying.any() or np.percentile(average[s.flying], 95) < OUTDOOR_SPEED:
        return []
    # Ground that is too blurred to track has no value. Use the known values around it: it is not a slow ground.
    centers = np.arange(0, n, 5)
    known = [window[np.isfinite(window)] for window in (s.ground_rate[max(0, i - 30):i + 31] for i in centers)]
    rate = np.interp(np.arange(n), centers, [np.median(window) if len(window) >= 10 else 0 for window in known])
    height = 100 * average / np.maximum(rate, .1)
    low = _box(usable & (rate > LOW_GROUND_RATE) & (average > LOW_SPEED) & (height < LOW_HEIGHT), 31) > .6
    return [_event("low_fast", a, b, LOW_HEIGHT / max(.5, np.median(height[a:b])))
            for a, b in true_runs(low & usable) if b - a >= LOW_MIN_S * FPS]


def _smooth_flight(s: Signals, usable: np.ndarray, speed: np.ndarray) -> list[Event]:
    quiet = _box(usable & (_box(s.sticks, 45) < SMOOTH_STICKS) & (speed > SMOOTH_SPEED), 45) > .6
    return [_event("smooth", a, b, speed[a:b].mean() / .4)
            for a, b in true_runs(quiet & usable) if b - a >= SMOOTH_MIN_S * FPS]


def _interest(s: Signals, events: Iterable[Event], speed: np.ndarray) -> np.ndarray:
    interest = .9 * np.clip(speed / .45, 0, 1.5) + .7 * np.clip(_median(s.near, 31), 0, 1.5)
    for event in events:
        a, b = _frames(event)
        if event.type in EVENT_INTEREST:
            center, half = (a + b) // 2, int(1.5 * FPS)
            strength = event.strength / (10 if event.type == "dive" else 1)
            interest[max(0, center - half):center + half] += EVENT_INTEREST[event.type] / 3 * min(1.5, max(.7, strength))
        elif event.type in STATE_INTEREST:
            interest[a:b] += STATE_INTEREST[event.type]
    return interest - 1.5 * _box(s.bad_picture > .5, 15) - 1.0 * (_box(s.picture_roll, 30) > .1)


def analyse(signals: Signals) -> Analysis:
    """Detect the events of a flight and rate each frame."""
    airborne = _airborne(signals)
    crashes, events, usable = _shocks(signals, airborne)
    speed = _box(np.hypot(np.nan_to_num(signals.drag_x), np.nan_to_num(signals.drag_y)), 30)
    events += _gaps(signals, usable, speed)
    events += _tricks(signals, usable)
    events += _dives(signals, usable, speed)
    events += _slaloms(signals, usable, speed)
    events += _orbits(signals, usable)
    events += _low_passes(signals, usable, speed)
    events += _smooth_flight(signals, usable, speed)
    events.sort(key=lambda event: event.start)
    return Analysis(signals, events, usable, airborne, crashes, speed, _interest(signals, events, speed))


# ------------------------------------------------------------------------------------------------ sequences
def _segments(gain: list[float]) -> list[tuple[float, int, int]]:
    """Cut a series into stretches that end once their sum falls LULL below its best value. Return sum, start and end."""
    segments = []
    i = 0
    while i < len(gain):
        if gain[i] <= 0:
            i += 1
            continue
        total = best = 0.0
        start = end = i
        while i < len(gain) and total > best - LULL * FPS:
            total += gain[i]
            i += 1
            if total <= 0:
                break
            if total > best:
                best, end = total, i
        segments.append((best, start, end))
        i = max(end, start + 1)
    return segments


def _main_type(events: Iterable[Event], start: float, end: float) -> str:
    share: Counter[str] = Counter()
    for event in events:
        shown = min(event.end, end) - max(event.start, start)
        share[event.type] += 2 * EVENT_INTEREST[event.type] if event.type in EVENT_INTEREST else shown / 2
    return max(share, key=share.get) if share else "free_flight"


def find_sequences(analysis: Analysis, *, crashes: bool = False) -> list[Sequence]:
    """Return every sequence with its score, in the order of the video. With `crashes`, a sequence shows the crash that ends it."""
    s, n = analysis.signals, len(analysis.signals)
    allowed = analysis.usable.copy()
    for a, b in true_runs(~analysis.usable):  # a light bump does not end a sequence
        if analysis.airborne[max(0, a - 1):b + 1].all() and not any(a <= crash < b for crash in analysis.crashes):
            allowed[a:b] = True
    for a, b in true_runs(s.bad_picture > .5):
        if b - a > LOST_PICTURE_S * FPS:
            allowed[a:b] = False
    gain = analysis.interest - CALM
    total = np.r_[0, np.cumsum(np.where(allowed, gain, 0))]
    found = []
    for amount, a, b in _segments(np.where(allowed, gain, -1e3).tolist()):
        if amount < MIN_SUM * FPS:
            continue
        # How strong the best seconds are, and how much there is to see. A flash gets no bonus.
        window = min(int(PEAK_S * FPS), b - a)
        peak = (total[a + window:b + 1] - total[a:b + 1 - window]).max() / window
        score = np.sqrt(max(peak, 0) * amount / FPS) * min(1, (b - a) / (PEAK_S * FPS)) ** .5
        a, b = max(0, a - round(BREATH_S * FPS)), min(n, b + round(BREATH_S * FPS))
        if crashes:
            hit = next((crash for crash in analysis.crashes if b - FPS <= crash <= b + 4 * FPS), None)
            b = b if hit is None else min(n, hit + 2 * FPS)
        start, end = a / FPS, b / FPS
        events = tuple(event for event in analysis.events if event.end > start + .3 and event.start < end - .3
                       and (crashes or event.type != "crash"))
        if ({event.type for event in events} <= {"smooth"} and b - a < CRUISE_MIN_S * FPS
                and np.abs(_box(s.turn, 15)[a:b]).mean() < TURN_RATE):
            continue
        found.append(Sequence(round(start, 2), round(end, 2), _main_type(events, start, end), round(float(score), 1), events))
    return found


# ------------------------------------------------------------------------------------------------ clips
def _exit(event: Event) -> float:
    if event.type != "dive":
        return event.end + EXIT_S
    least, part, most = DIVE_EXIT_S
    return event.end + min(most, least + part * (event.end - event.start))


def _stop(analysis: Analysis, after: float, end: float) -> float:
    """Shorten a clip that would show a crash or a stop of the motors after the given time."""
    end = min([end, *(crash / FPS - CRASH_MARGIN_S for crash in analysis.crashes if crash / FPS > after)])
    first = int(after * FPS) + 1
    # A soft crash is not in the crashes, but its motors stop.
    stopped = np.flatnonzero(~analysis.airborne[first:int(end * FPS)])
    return min(end, after + stopped[0] / FPS - STOP_MARGIN_S) if len(stopped) else end


def sequence_clip(analysis: Analysis, sequence: Sequence) -> tuple[float, float]:
    """Return the start and end of the short of a sequence, with its run-up and its exit."""
    middle = (sequence.start + sequence.end) / 2
    grounded = np.flatnonzero(~analysis.airborne[:int(middle * FPS)])
    start = max(0.0, sequence.start - SHORT_RUN_UP_S, (grounded[-1] + 1) / FPS if len(grounded) else 0)
    if any(event.type == "crash" for event in sequence.events):
        return start, sequence.end
    end = sequence.end
    if sequence.events:
        end = max(end, _exit(max(sequence.events, key=lambda event: event.end)))
    return start, _stop(analysis, middle, min(end, len(analysis.signals) / FPS))


def find_moments(analysis: Analysis, sequence: Sequence, flight: int) -> list[Moment]:
    """Cut the actions out of a sequence for a compilation."""
    moments = []

    def add(start: float, end: float, after: float) -> None:
        start = max(start, sequence.start - 2, 0)
        end = _stop(analysis, after, min(end, sequence.end + 5, len(analysis.signals) / FPS))
        if end - start < MIN_CLIP_S:
            return
        shown = [event for event in analysis.events if event.type in MOMENT_VALUE
                 and min(end, event.end) - max(start, event.start) > min(.4, (event.end - event.start) / 2)]
        types = [kind for kind in MOMENT_VALUE if any(event.type == kind for event in shown)]
        frames = slice(int(start * FPS), int(end * FPS))
        score = (analysis.interest[frames].mean() + sum(MOMENT_VALUE[kind] for kind in types)
                 - 1.5 * np.nan_to_num(analysis.signals.bad_picture[frames]).mean()
                 + .1 * max((event.strength for event in shown if event.type == "dive"), default=0))
        moments.append(Moment(flight, start, end, types[0] if types else "free_flight", float(score), shown))

    groups: list[list[Event]] = []
    for event in sequence.events:
        if event.type not in EVENT_INTEREST:
            continue
        last = max(other.end for other in groups[-1]) if groups else 0
        # Events that overlap always stay together, so that no cut lands in the middle of a dive.
        if groups and (event.start < last or event.start - last < JOIN_S
                       and event.end - groups[-1][0].start < MAX_GROUP_S - RUN_UP_S - EXIT_S):
            groups[-1].append(event)
        else:
            groups.append([event])
    for group in groups:
        add(group[0].start - RUN_UP_S, max(map(_exit, group)), group[0].start)
    for event in sequence.events:
        if event.type not in STATE_INTEREST or event.type not in MOMENT_VALUE:
            continue
        a, b = _frames(event)
        window = int(STATE_CLIP_S * FPS)
        if b - a > window:
            total = np.r_[0, np.cumsum(analysis.interest[a:b])]
            a += int(np.argmax(total[window:] - total[:-window]))
            b = a + window
        add(a / FPS - 1, b / FPS + 1.5, event.start)
    return moments


def elect_moments(moments: Items[Moment], length: float) -> list[Moment]:
    """Choose the best moments with variety, up to about `length` seconds, in the order of the choice."""
    kept: list[Moment] = []
    pool = list(moments)
    types: Counter[str] = Counter()
    flights: Counter[int] = Counter()
    while pool and sum(moment.end - moment.start for moment in kept) < length:
        best = max(pool, key=lambda m: m.score - TYPE_REPEAT * types[m.type] - FLIGHT_REPEAT * flights[m.flight])
        pool.remove(best)
        if any(best.flight == m.flight and best.start < m.end + 1 and best.end > m.start - 1 for m in kept):
            continue
        kept.append(best)
        types[best.type] += 1
        flights[best.flight] += 1

    # A good action that starts just after a kept moment comes along, whatever the length.
    while more := [m for m in moments if m.score >= GOOD_MOMENT and not any(m is k for k in kept) and any(
            m.flight == k.flight and m.start > k.start and m.end > k.end and m.start - k.end < JOIN_S for k in kept)]:
        kept += more
    return kept


def join_moments(kept: Iterable[Moment]) -> list[Moment]:
    """Put the chosen moments in the order of the flights and join those that follow each other closely."""
    joined: list[Moment] = []
    for moment in sorted(kept, key=lambda m: (m.flight, m.start)):
        previous = joined[-1] if joined else None
        if previous is not None and previous.flight == moment.flight and moment.start - previous.end < JOIN_S:
            joined[-1] = replace(previous, end=max(previous.end, moment.end), score=max(previous.score, moment.score),
                                 events=sorted({*previous.events, *moment.events}, key=lambda event: event.start))
        else:
            joined.append(moment)
    return joined
