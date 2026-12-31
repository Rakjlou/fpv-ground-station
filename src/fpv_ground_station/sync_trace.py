"""What the synchronization computed, for live display and replay.

The render hands these to JobObserver.sync as it goes, so the ground station draws the real evidence
instead of computing the sync a second time. Every array belongs to its item: nothing is shared with a
buffer that the algorithm reuses. This module stays free of OpenCV and only describes the data.
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class LogProgress:
    """The start of blackbox decoding, or one more log decoded in flash order."""

    index: int                # logs finished so far, zero at the start
    count: int                # total logs in all files, including those with no main frames
    name: str                 # file being read
    gyro: "np.ndarray | None"  # float32 (3, n), roll/pitch/yaw (°/s) of the finished log, if available
    seconds: float            # duration of that log (s), zero without timestamps


@dataclass(frozen=True)
class FrameTimes:
    """Newly decoded timestamps, starting with an empty batch before reading the video."""

    times: "np.ndarray"       # seconds relative to the first decoded frame
    duration: float           # full video duration (s)


@dataclass(frozen=True)
class VoltageCrop:
    """One frame on which the voltage was read."""

    time: float               # video time (s)
    volts: float
    image: "np.ndarray"       # gray uint8 picture of the text


@dataclass(frozen=True)
class VoltageSample:
    """Where the goggles OSD shows the battery voltage, and what was read there."""

    box: tuple[float, float, float, float]  # left, top, right, bottom of the text, as fractions of the picture
    crops: tuple[VoltageCrop, ...]  # examples spread over the video, in chronological order
    times: "np.ndarray"       # video time (s) of each frame read with certainty
    volts: "np.ndarray"       # the voltages displayed on these frames
    tried: tuple[tuple[float, float], ...] = ()  # left and top of the other best places, the least likely first


@dataclass(frozen=True)
class FlowSample:
    """One frame pair out of every SAMPLE_FRAMES, plus the image motion since the previous sample."""

    frame: "np.ndarray"       # downscaled gray frame, uint8 (height, width)
    p0: "np.ndarray"          # tracked points (n, 2) in `frame` pixels
    p1: "np.ndarray"          # the same points in the next frame
    inlier: "np.ndarray"      # bool (n,), kept by the affine fit
    mask: tuple[float, float]  # fraction of the height in which points are tracked
    time: float               # video time of this frame (s)
    dx: float                 # px, NaN without an affine motion
    dy: float                 # px
    roll: float               # degrees
    times: "np.ndarray"       # video time (s) of each usable pair since the previous sample
    rates: "np.ndarray"       # their image motion per second, one row per gyro axis (roll, pitch, yaw)
    voltage: VoltageSample | None = None  # None until the position of the voltage is certain


@dataclass(frozen=True)
class SearchTrace:
    cycle: int
    cycles: int
    heat: "np.ndarray"        # float32 (drift rates, columns), the highest score in each offset column
    edges: "np.ndarray"       # offset (s) at the edges of the columns, columns + 1 values
    drifts: "np.ndarray"      # s/s
    winner: tuple[float, float, float]        # offset (s), drift (s/s), score
    rival: tuple[float, float] | None         # offset (s), drift (s/s) of the runner-up
    ratio: float
    min_ratio: float


@dataclass(frozen=True)
class RefineTrace:
    cycle: int
    cycles: int
    candidates: "np.ndarray"  # (k, 3): each successive best offset (s), drift (s/s), score; the last is kept
    start: float              # one representative 10 s window, in video time (s)
    end: float
    times: "np.ndarray"       # video time of its frame pairs
    image: "np.ndarray"       # image motion rates (3, n)
    gyro: "np.ndarray"        # gyro rates (3, n) under the refined clock
    verdict: str | None = None  # how this motion settled the clock, or None if it did not


@dataclass(frozen=True)
class VerifyTrace:
    cycle: int
    cycles: int
    windows: "np.ndarray"     # (n, 3): start (s), end (s), residual (s) or NaN when too smooth to judge
    shifts: "np.ndarray"      # s, the corrections tried near the clock
    scores: "np.ndarray"      # (n, len(shifts)): each window's score at each correction
    limit: float              # s, largest residual that agrees
    video_end: float          # s
    sd: float | None          # s, None when verification failed
    agreeing: int | None
    reason: str | None        # None when verification passed


@dataclass(frozen=True)
class VoltageTrace:
    cycle: int
    cycles: int
    view: VoltageSample       # where the voltage is, and every reading of the video
    times: "np.ndarray"       # video times sampled over the video (s)
    volts: "np.ndarray"       # the logged voltage under the clock found, as the OSD filters it, NaN between logs
    windows: "np.ndarray"     # (n, 3): start (s), end (s), residual (s), NaN if too flat to judge, infinite if nothing fits
    ratio: float              # score of the best position over the runner-up
    min_ratio: float
    limit: float              # s, largest residual that agrees
    video_end: float          # s
    sd: float | None          # s, None when verification failed or the flight is too short for it
    reason: str | None        # why this voltage gives no clock, or None


@dataclass(frozen=True, eq=False)  # compared by identity, to keep what the views compute from it
class HighlightTrace:
    """What the search for shorts saw in a flight, at `rate` samples per second."""

    seconds: float            # length of the source video
    rate: float
    interest: "np.ndarray"    # (n,)
    events: tuple             # highlights.Event, of the whole flight
    sequences: tuple          # highlights.Sequence, including the ones that are not good enough
    shorts: tuple             # plans.PlannedCut
    min_score: float
    rotation: "np.ndarray | None" = None  # (n, 3, 3) body to world, NaN without data. None without a clock
    offset: "np.ndarray | None" = None    # (n, 3) position of the drone in the volume of the portrait view
    centre: "np.ndarray | None" = None    # (n, 3) position of this volume


@dataclass(frozen=True, eq=False)
class ElectedFlight:
    """A flight of a compilation and its candidates."""

    name: str
    seconds: float
    interest: "np.ndarray"    # (n,), spread evenly over the video
    shorts: tuple             # plans.PlannedCut
    moments: tuple            # highlights.Moment
    chosen: tuple[int, ...]   # rank of each moment in the election, starting at 1, or 0 if it is left out
    cuts: tuple               # plans.PlannedCut, kept in the compilation


@dataclass(frozen=True, eq=False)  # compared by identity, to keep what the views compute from it
class CompilationTrace:
    flights: tuple[ElectedFlight, ...]
    seconds: float            # length of the compilation
