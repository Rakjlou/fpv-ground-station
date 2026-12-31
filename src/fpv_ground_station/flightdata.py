"""Convert blackbox logs to display-ready flights and group them by power cycle."""
import hashlib
import math
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .blackbox import BlackboxError, FlightLog, decode_log, read_log_chunks
from .console import JobObserver
from .errors import FpvError
from .sync_trace import LogProgress

GYRO_FIELDS = ("gyroADC[0]", "gyroADC[1]", "gyroADC[2]")
REQUIRED_FIELDS = ("time", *GYRO_FIELDS)
# Betaflight logs the raw voltage but shows it through a low-pass filter: vbatDisplayLpfPeriod = 30 (its default) gives
# a cutoff of 1/3 Hz in GET_BATTERY_LPF_FREQUENCY, applied at 50 Hz. The setting is not in the blackbox headers.
OSD_VOLTAGE_TAU_S = 0.497
LOG_GYRO_POINTS = 2000  # gyro samples per log retained for the live scope


@dataclass
class Flight:
    """One log converted to physical quantities. All series use the same indexing as t."""

    t: np.ndarray                     # drone clock, or video time after combining power cycles (s)
    gyro: np.ndarray                  # (n, 3) roll, pitch, and yaw (°/s)
    sticks: np.ndarray | None         # (n, 4) yaw, throttle (0..1), roll, pitch (mode 2), -1..1
    quat: np.ndarray | None           # (n, 3) quaternion x, y, z (body to Earth)
    motor: np.ndarray | None          # (n, 4) motor output (0..1), in Betaflight order
    rpm: np.ndarray | None            # (n, 4) revolutions per minute
    rate: np.ndarray                  # (n,) displayed rotation rate (°/s)
    gforce: np.ndarray | None         # (n,) g
    amps: np.ndarray | None           # (n,) current (A), smoothed
    volts: np.ndarray | None          # (n,) voltage (V), smoothed
    dbm: np.ndarray | None            # (n,) dBm
    ended_cleanly: bool = True
    osd_volts: np.ndarray | None = None  # (n,) voltage (V) with the filter of the goggles OSD
    acc: np.ndarray | None = None     # (n, 3) accelerometer, forward, left and up (g)

    @property
    def start(self) -> float:
        return float(self.t[0])

    @property
    def end(self) -> float:
        return float(self.t[-1])

    @property
    def duration(self) -> float:
        return self.end - self.start

    def samples_at(self, fc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the arming mask and nearest log sample for each covered time."""
        inside = (fc >= self.start) & (fc <= self.end)
        times = fc[inside]
        right = np.searchsorted(self.t, times)
        left = np.maximum(0, right - 1)
        nearest = np.where(self.t[right] - times < times - self.t[left], right, left)
        return inside, nearest


def body_to_earth(quat: np.ndarray) -> np.ndarray:
    """Return the (n, 3, 3) matrices from the body axes (forward, left, up) to the Earth.

    The logs hold the x, y and z of the Betaflight quaternion. Its w is never negative.
    """
    x, y, z = quat.T
    w = np.sqrt(np.maximum(0, 1 - x * x - y * y - z * z))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]).transpose(2, 0, 1)


def true_runs(mask: np.ndarray) -> Iterator[tuple[int, int]]:
    """Return the start and exclusive end of each run of True values."""
    splits = np.flatnonzero(np.diff(mask, prepend=False, append=False)).tolist()
    yield from zip(splits[::2], splits[1::2])


def _bezier(x: float, p0x: float, p1x: float, p2x: float, p0y: float, p1y: float, p2y: float) -> float:
    """Quadratic Bézier throttle curve, as in rc.c (Betaflight 2026.6)."""
    a = p0x - 2 * p1x + p2x
    b = 2 * p1x - 2 * p0x
    c = p0x - x
    t = 0.0
    if abs(a) < 1e-6:
        if abs(b) > 1e-6:
            t = -c / b
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            t1 = (-b + math.sqrt(disc)) / (2 * a)
            t2 = (-b - math.sqrt(disc)) / (2 * a)
            t = t1 if 0 <= t1 <= 1 else t2
    t = min(max(t, 0.0), 1.0)
    return (1 - t) ** 2 * p0y + 2 * (1 - t) * t * p1y + t * t * p2y


def throttle_lookup(headers: dict[str, str]) -> tuple[np.ndarray, np.ndarray] | None:
    """Map rcCommand[3] to stick position (0..1) using the firmware throttle curve, or return None if unknown."""
    try:
        mid = int(headers["thr_mid"]) / 100
        expo = int(headers["thr_expo"]) / 100
        hover = int(headers["thr_hover"]) / 100
    except (KeyError, ValueError):
        return None
    cp1x, cp1y = mid * 0.5, hover * 0.5 * (1 + expo)
    cp2x, cp2y = (1 + mid) * 0.5, 1 + (hover - 1) * 0.5 * (1 + expo)
    xs = np.linspace(0, 1, 12)  # THROTTLE_LOOKUP_LENGTH
    ys = np.array([
        round(1000 + 1000 * (_bezier(x, 0, cp1x, mid, 0, cp1y, hover) if x <= mid
                             else _bezier(x, mid, cp2x, 1, hover, cp2y, 1)))
        for x in xs
    ], dtype=float)
    if np.any(np.diff(ys) <= 0):
        return None
    return ys, xs


def ema(x: np.ndarray, t: np.ndarray, tau: float) -> np.ndarray:
    """Exponential low-pass filter with a variable time step."""
    if not len(x):
        return np.empty(0)
    gains = (1 - np.exp(-np.diff(t) / tau)).tolist()
    values = x.tolist()
    acc = values[0]
    out = [acc]
    for gain, value in zip(gains, values[1:]):
        acc += gain * (value - acc)
        out.append(acc)
    return np.array(out, dtype=float)


def _header_int(headers: dict[str, str], key: str, index: int = 0) -> int | None:
    try:
        return int(headers[key].split(",")[index])
    except (KeyError, ValueError, IndexError):
        return None


def to_flight(log: FlightLog) -> Flight:
    for name in REQUIRED_FIELDS:
        if not log.has(name):
            raise BlackboxError(f"Required blackbox field {name} is missing.")
    h = log.headers
    col = lambda name: log.column(name).astype(float)  # noqa: E731
    has = lambda *names: all(log.has(n) for n in names)  # noqa: E731

    t = col("time") / 1e6
    gyro = np.stack([col(name) for name in GYRO_FIELDS], axis=1)

    sticks = None
    if has(*(f"rcCommand[{k}]" for k in range(4))):
        lut = throttle_lookup(h)
        rc3 = col("rcCommand[3]")
        thr = np.interp(rc3, *lut) if lut is not None else np.clip((rc3 - 1000) / 1000, 0, 1)
        sticks = np.stack([
            np.clip(-col("rcCommand[2]") / 500, -1, 1),   # yaw (the firmware reverses the sign)
            thr,
            np.clip(col("rcCommand[0]") / 500, -1, 1),
            np.clip(col("rcCommand[1]") / 500, -1, 1),
        ], 1)

    quat = np.stack([col(f"imuQuaternion[{k}]") / 0x7FFF for k in range(3)], 1) \
        if has(*(f"imuQuaternion[{k}]" for k in range(3))) else None

    motor = None
    lo, hi = _header_int(h, "motorOutput", 0), _header_int(h, "motorOutput", 1)
    if has(*(f"motor[{k}]" for k in range(4))) and lo is not None and hi is not None and hi > lo:
        motor = np.clip((np.stack([col(f"motor[{k}]") for k in range(4)], 1) - lo) / (hi - lo), 0, 1)

    rpm = None
    poles = _header_int(h, "motor_poles")
    if has(*(f"eRPM[{k}]" for k in range(4))) and poles:
        rpm = np.stack([col(f"eRPM[{k}]") for k in range(4)], 1) * 100 / (poles / 2)

    # Rotation rate is the maximum across the three axes, averaged over the last 50 frames (~60 ms)
    peak_axis = np.abs(gyro).max(1)
    csum = np.concatenate([[0.0], np.cumsum(peak_axis)])
    idx = np.arange(len(peak_axis))
    lo_idx = np.maximum(0, idx - 50)
    rate = (csum[idx + 1] - csum[lo_idx]) / (idx + 1 - lo_idx)

    acc = gforce = None
    acc_1g = _header_int(h, "acc_1G")
    if has("accSmooth[0]", "accSmooth[1]", "accSmooth[2]") and acc_1g:
        acc = np.stack([col(f"accSmooth[{k}]") / acc_1g for k in range(3)], axis=1)
        gforce = np.sqrt(sum(axis ** 2 for axis in acc.T))

    amps = ema(col("amperageLatest") / 100, t, 0.15) if has("amperageLatest") else None
    volts = osd_volts = None
    if has("vbatLatest"):
        raw = col("vbatLatest") / 100
        volts, osd_volts = ema(raw, t, 0.15), ema(raw, t, OSD_VOLTAGE_TAU_S)
    # CRSF RSSI uses rssi = scaleRange(dBm, -130, 0, 0, 1023)
    dbm = col("rssi") * 130 / 1023 - 130 if has("rssi") else None

    return Flight(t=t, gyro=gyro, sticks=sticks, quat=quat, motor=motor, rpm=rpm, rate=rate, gforce=gforce,
                  amps=amps, volts=volts, dbm=dbm, ended_cleanly=log.ended_cleanly, osd_volts=osd_volts, acc=acc)


def _log_key(log: FlightLog) -> str:
    digest = hashlib.sha256()
    digest.update(log.main.tobytes())
    digest.update(log.slow.tobytes())
    return digest.hexdigest()


def group_cycles(flights: Iterable[Flight], *, allow_reset: bool) -> list[list[Flight]]:
    """Group flights in the given order. A clock overlap marks a power cycle."""
    cycles: list[list[Flight]] = [[]]
    for flight in flights:
        if cycles[-1] and flight.start <= cycles[-1][-1].end:
            if not allow_reset:
                raise FpvError("Overlapping blackbox clocks require a complete flash dump with a drone ID.")
            cycles.append([])
        cycles[-1].append(flight)
    return cycles


def _log_progress(done: int, count: int, path: Path, flight: Flight | None) -> LogProgress:
    """Keep only the gyro samples the live scope can display."""
    if flight is None:
        return LogProgress(done, count, path.name, None, 0.0)
    stride = (len(flight.t) + LOG_GYRO_POINTS - 1) // LOG_GYRO_POINTS
    return LogProgress(done, count, path.name, flight.gyro[::stride].astype(np.float32).T, flight.duration)


@contextmanager
def _blackbox_errors(path: Path):
    """Identify the file when reading or decoding its raw logs fails."""
    try:
        yield
    except BlackboxError as exc:
        raise FpvError(f"{path.name}: {exc}") from exc


def load_cycles(paths: list[Path], out: Callable[[str], None] = print, *,
                observer: JobObserver | None = None) -> list[list[Flight]]:
    """Keep flash order across clock resets. Separate exports may repeat part or all of a dump."""
    observer = observer if observer is not None else JobObserver()
    # Count empty and duplicate logs, then reread one file at a time to decode it.
    count = 0
    for path in paths:
        observer.check()
        with _blackbox_errors(path):
            count += len(read_log_chunks(path))
    done = 0
    observer.progress(0, count)
    if paths and observer.wants_sync:
        observer.sync(_log_progress(0, count, paths[0], None))

    unique: dict[str, tuple[int, Flight]] = {}  # first loop iteration, for order without a complete dump
    orders = []
    devices = set()
    for path in paths:
        order = []
        dupes = 0
        usable = corrupt = 0
        observer.check()
        with _blackbox_errors(path):
            chunks = read_log_chunks(path)
        for chunk in chunks:
            observer.check()
            with _blackbox_errors(path):
                log = decode_log(chunk, check_cancelled=observer.check)
            done += 1
            observer.progress(done, count)
            flight = None
            if len(log.main):
                usable += 1
                corrupt += log.corrupt_frames
                devices.add(log.headers.get("DeviceUID"))
                key = _log_key(log)
                order.append(key)
                if key in unique:
                    dupes += 1
                else:
                    with _blackbox_errors(path):
                        unique[key] = int(log.main[0, 1]), to_flight(log)
                _, flight = unique[key]
            if observer.wants_sync:
                observer.sync(_log_progress(done, count, path, flight))
        orders.append(list(dict.fromkeys(order)))
        note = f", {dupes} duplicate log(s) skipped" if dupes else ""
        note += f", {corrupt} corrupt frame(s) skipped" if corrupt else ""
        out(f"    {path.name}: {usable} log(s){note}")

    if not unique:
        raise FpvError("No usable blackbox logs. The files contain no flight data.")
    if len(devices) > 1:
        raise FpvError("The blackbox logs come from multiple drones.")

    # File names cannot establish which clock came first. A complete dump can,
    # even if individual exports were read before it and removed as duplicates.
    complete = next((order for order in orders if len(order) == len(unique)), None)
    keys = complete or sorted(unique, key=lambda key: unique[key][0])
    positions = {key: i for i, key in enumerate(keys)}
    if any(positions[a] > positions[b] for order in orders for a, b in zip(order, order[1:])):
        raise FpvError("Cannot establish blackbox log order. Use the original complete flash dump.")

    return group_cycles((unique[key][1] for key in keys), allow_reset=complete is not None and all(devices))
