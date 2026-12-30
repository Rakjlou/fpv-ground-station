"""Measure what the drone does on each video frame, for the search of highlights.

Three sources share the frame grid of the video:

1. Blackbox. The attitude, the turn rates and the shocks come from the logs. Rotor drag is close to linear in airspeed,
   so the accelerometer in the plane of the rotors gives a relative airspeed (in g, not in km/h). The vertical
   acceleration, integrated over 2 s, gives a sink rate.
2. Tracked points. The gyro tells how much of the image motion is rotation. What is left after its removal is
   translation divided by distance: it is large when the drone is fast or when the surroundings are near.
3. Picture. Analog video loses its colors or its signal. A small copy of the video shows these moments.

The logs must be synchronized with the video. NaN marks a frame without a value.
"""
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from .console import JobObserver
from .errors import FpvError
from .flightdata import Flight, body_to_earth
from .media import ffmpeg_error, process_stdout
from .overlay import FPS
from .sync import FLOW_H, FLOW_W, MAX_PAIR_GAP, TrackedPoints

# Version of the cached signals. Raise it with any change that can move a value.
SIGNALS_VERSION = 1

# Camera model, fitted on real flights so that the gyro explains the motion of the tracked points during rotations.
# It is an equidistant fisheye: the angle from the axis is proportional to the distance from the image center.
FOCAL_PX = 180.0
CAMERA_UPTILT = np.radians(30)
PIXEL_ASPECT = (4 / 3) / (FLOW_W / FLOW_H)  # the video is shown in 4:3

MIN_THROTTLE = 0.12        # stick fraction (0..1) of a drone in flight
MIN_RPM = 8000             # mean of the four motors in flight
MIN_LOG_SAMPLES = 400      # shorter logs hold no flight to measure
MIN_LOG_FRAMES = 30
ACCELERATION_SAMPLES = 240  # log samples of the moving average that removes the vibrations from the accelerometer
GYRO_SAMPLES = 60
STICK_SAMPLES = 5
SINK_MEMORY_S = 2.0        # s, the integrated acceleration forgets its drift with this time constant
GRAVITY = 9.81             # m/s²
MIN_POINTS = 25            # tracked points needed to measure a translation
MAX_RATE = 12.0            # rad/s, a faster point is a tracking error
SIDE = 1 / 5               # fraction of the width from the center, where the left and right sides start
MIN_SIDE_POINTS = 4
JUMP_RATE = 2.0            # rad/s, the whole picture moves up or down: the analog image rolls
GROUND_SINE = 0.15         # sine of the angle below the horizon, points above it can be anything
MIN_GROUND_POINTS = 6

PICTURE_FPS = 10
PICTURE_W, PICTURE_H = 180, 144
PICTURE_ROWS = slice(10, 104)  # above the text of the OSD
FLAT_PICTURE = 4.0         # standard deviation of the luma, the goggles show one plain color without a signal
MAX_COLOR_NOISE = 5.5      # mean color difference between two neighbor pixels
MIN_COLOR_NOISE = 0.05     # a picture without any color difference lost its colors
SKY_ROWS, GROUND_ROWS = slice(10, 50), slice(84, 114)
SKY_COLUMNS = slice(15, 165)


@dataclass(frozen=True)
class Signals:
    """One value for each frame of the video, at overlay.FPS."""

    flying: np.ndarray       # bool, throttle and motors on
    near: np.ndarray         # rad/s, median motion that rotation does not explain
    opening: np.ndarray      # rad/s, both sides of the picture move outward: the drone goes through something
    picture_roll: np.ndarray  # 1 when the analog image rolls
    shock: np.ndarray        # g, strongest acceleration during the frame
    up: np.ndarray           # 1 level, -1 inverted
    nose: np.ndarray         # vertical part of the forward axis, negative when the nose is down
    drag_x: np.ndarray       # g, forward airspeed
    drag_y: np.ndarray       # g, sideways airspeed
    sink: np.ndarray         # about m/s, positive downward
    turn: np.ndarray         # °/s of heading
    roll: np.ndarray         # °/s
    pitch: np.ndarray        # °/s
    sticks: np.ndarray       # stick travel per second, all axes added
    ground_rate: np.ndarray  # 1/s, ground speed divided by height
    bad_picture: np.ndarray  # 0..1
    sky: np.ndarray          # brightness of the top of the picture divided by the brightness of the ground area

    def __len__(self) -> int:
        return len(self.flying)


def save_signals(path: Path, signals: Signals, key: str) -> None:
    """Cache the signals. `key` identifies the inputs that gave them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("wb") as output:
        np.savez_compressed(output, key=np.array(key), **{f.name: getattr(signals, f.name) for f in fields(Signals)})
    part.replace(path)


def load_signals(path: Path, key: str) -> Signals | None:
    """Return the cached signals, or None if they are missing, unreadable or made from other inputs."""
    try:
        with np.load(path) as data:
            if str(data["key"]) != key:
                return None
            return Signals(**{f.name: data[f.name] for f in fields(Signals)})
    except (OSError, ValueError, KeyError, EOFError):
        return None


def _smooth(x: np.ndarray, size: int) -> np.ndarray:
    """Moving average of each column, over fewer samples at both ends."""
    window = np.ones(size) / size
    weight = np.convolve(np.ones(len(x)), window, "same")
    return np.stack([np.convolve(column, window, "same") / weight for column in x.T], axis=1)


def _angle_integral(flight: Flight) -> np.ndarray:
    """Integral of the gyro (rad), one row for each axis."""
    steps = np.diff(flight.t)[:, None] * (flight.gyro[1:] + flight.gyro[:-1]) / 2
    # np.interp copies a column that is not contiguous on every call, which takes minutes on a long flight.
    return np.ascontiguousarray((np.vstack([np.zeros(3), np.cumsum(steps, axis=0)]) * np.pi / 180).T)


def _rays(points: np.ndarray) -> np.ndarray:
    """Unit vectors of image points, in camera axes: right, down, forward."""
    x = (points[:, 0] - FLOW_W / 2) * PIXEL_ASPECT
    y = points[:, 1] - FLOW_H / 2
    radius = np.hypot(x, y) + 1e-9
    angle = radius / FOCAL_PX
    scale = np.sin(angle) / radius
    return np.stack([x * scale, y * scale, np.cos(angle)], axis=1)


def _camera_rotation(angles: np.ndarray) -> np.ndarray:
    """Matrix that turns the rays of a frame as a rotation of the drone (roll, pitch, yaw in rad) does."""
    roll, pitch, yaw = angles * np.array([1, -1, -1])
    cos, sin = np.cos(CAMERA_UPTILT), np.sin(CAMERA_UPTILT)
    vector = -np.array([pitch, yaw * cos + roll * sin, roll * cos - yaw * sin])
    angle = np.linalg.norm(vector)
    if angle < 1e-9:
        return np.eye(3)
    x, y, z = vector / angle
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _add_log(out: dict[str, np.ndarray], flight: Flight, times: np.ndarray) -> None:
    """Fill the frames of one arming with the values of its log."""
    frames = np.flatnonzero((times >= flight.start) & (times <= flight.end))
    index = np.searchsorted(flight.t, times[frames]).clip(0, len(flight.t) - 1)
    following = np.searchsorted(flight.t, times[frames] + 1 / FPS).clip(1, len(flight.t))
    out["shock"][frames] = [flight.gforce[a:max(b, a + 1)].max() for a, b in zip(index, following)]
    earth = body_to_earth(flight.quat[index])
    out["up"][frames] = earth[:, 2, 2]
    flying = flight.sticks[index, 1] > MIN_THROTTLE
    if flight.rpm is not None:
        flying &= flight.rpm[index].mean(axis=1) > MIN_RPM
    out["flying"][frames] = flying
    if len(flight.t) < MIN_LOG_SAMPLES or len(frames) < MIN_LOG_FRAMES:
        return

    acceleration = _smooth(flight.acc, ACCELERATION_SAMPLES)[index]
    out["nose"][frames] = earth[:, 2, 0]
    out["drag_x"][frames], out["drag_y"][frames] = -acceleration[:, 0], -acceleration[:, 1]
    vertical = np.einsum("ij,ij->i", earth[:, 2, :], acceleration)
    # The mean vertical acceleration of a flight is 1 g, whatever the calibration of the accelerometer.
    level = vertical[flying].mean() if flying.sum() > 2 * FPS else 1.0
    climb = 0.0
    for frame, value in zip(frames, ((vertical / level - 1) * GRAVITY).clip(-15, 20)):
        if frame != frames[0]:
            climb = climb * (1 - 1 / FPS / SINK_MEMORY_S) + value / FPS
        out["sink"][frame] = -climb
    rates = _smooth(flight.gyro, GYRO_SAMPLES)[index]
    out["turn"][frames] = np.einsum("ij,ij->i", earth[:, 2, :], rates)
    out["roll"][frames], out["pitch"][frames] = rates[:, 0], rates[:, 1]
    out["sticks"][frames] = np.abs(np.gradient(_smooth(flight.sticks[index], STICK_SAMPLES), axis=0)).sum(axis=1) * FPS


def _add_motion(out: dict[str, np.ndarray], flights: Sequence[Flight], tracks: Sequence[TrackedPoints]) -> None:
    """Measure the motion of the tracked points that the rotation of the drone does not explain."""
    armings = [(flight, _angle_integral(flight)) for flight in flights]
    cos, sin = np.cos(CAMERA_UPTILT), np.sin(CAMERA_UPTILT)
    for t0, t1, points in tracks:
        frame = round(t1 * FPS)
        arming = next(((f, angles) for f, angles in armings if t0 >= f.start and t1 <= f.end), None)
        if len(points) < MIN_POINTS or t1 - t0 > MAX_PAIR_GAP or arming is None or frame >= len(out["near"]):
            continue
        flight, angles = arming
        turned = np.array([np.interp(t1, flight.t, a) - np.interp(t0, flight.t, a) for a in angles])
        rays = _rays(points[:, 2:])
        motion = (rays - _rays(points[:, :2]) @ _camera_rotation(turned).T) / (t1 - t0)
        speed = np.minimum(np.linalg.norm(motion, axis=1), MAX_RATE)
        out["near"][frame] = np.median(speed)

        # An analog image that rolls moves the top and the bottom the same way. Flying forward moves them apart.
        high = points[:, 1] < FLOW_H * 0.4
        if high.sum() > 3 and (~high).sum() > 3:
            top, bottom = np.median(motion[high, 1]), np.median(motion[~high, 1])
            out["picture_roll"][frame] = top * bottom > 0 and min(abs(top), abs(bottom)) > JUMP_RATE
        else:
            out["picture_roll"][frame] = 0
        x = points[:, 0] - FLOW_W / 2
        left, right = -motion[x < -FLOW_W * SIDE, 0], motion[x > FLOW_W * SIDE, 0]
        if min(len(left), len(right)) >= MIN_SIDE_POINTS:
            out["opening"][frame] = max(0, min(np.percentile(left, 60), np.percentile(right, 60)))

        # On flat ground, a point at an angle a below the horizon moves at speed / height * sin(a)².
        sample = min(np.searchsorted(flight.t, t1), len(flight.t) - 1)
        up = body_to_earth(flight.quat[sample:sample + 1])[0, 2]
        body = np.stack([rays[:, 2] * cos + rays[:, 1] * sin, -rays[:, 0], rays[:, 2] * sin - rays[:, 1] * cos], axis=1)
        below = -body @ up
        ground = below > GROUND_SINE
        if ground.sum() >= MIN_GROUND_POINTS:
            out["ground_rate"][frame] = np.median(speed[ground] / below[ground] ** 2)


def _picture(ffmpeg: Path, video: Path, observer: JobObserver) -> tuple[np.ndarray, np.ndarray]:
    """Return whether the picture is bad and the sky ratio, at PICTURE_FPS."""
    # MJPEG decodes at a quarter of its size, which is enough here and much faster.
    command = [ffmpeg, "-nostdin", "-v", "error", "-lowres", "2", "-i", video, "-vf",
               f"fps={PICTURE_FPS},scale={PICTURE_W}:{PICTURE_H}:flags=neighbor,format=yuv444p", "-f", "rawvideo", "-"]
    bad, sky = [], []
    size = 3 * PICTURE_W * PICTURE_H
    try:
        with process_stdout(command) as stdout:
            while len(data := stdout.read(size)) == size:
                observer.check()
                y, u, v = np.frombuffer(data, np.uint8).reshape(3, PICTURE_H, PICTURE_W).astype(np.int16)
                noise = sum(np.abs(np.diff(color[PICTURE_ROWS], axis=1)).mean() for color in (u, v))
                contrast = y[PICTURE_ROWS].std()
                bad.append(contrast < FLAT_PICTURE or not MIN_COLOR_NOISE <= noise <= MAX_COLOR_NOISE)
                # Studio luma starts at 16. The small constant keeps a dark picture from giving a wild ratio.
                top, ground = ((y[rows, SKY_COLUMNS].mean() - 16) * 255 / 219 + 5 for rows in (SKY_ROWS, GROUND_ROWS))
                sky.append(top / max(ground, 1))
    except subprocess.CalledProcessError as exc:
        raise ffmpeg_error(video, exc) from exc
    if not bad:
        raise FpvError(f"Cannot read the pictures of {video}.")
    return np.array(bad, float), np.array(sky)


def require_fields(flights: Iterable[Flight]) -> None:
    for flight in flights:
        if flight.quat is None or flight.acc is None or flight.sticks is None:
            raise FpvError("The blackbox logs need the attitude, accelerometer and stick fields to find highlights.")


def measure(ffmpeg: Path, video: Path, duration: float, flights: Sequence[Flight], tracks: Sequence[TrackedPoints],
            observer: JobObserver = JobObserver()) -> Signals:
    """Compute the signals. The times of `flights` and `tracks` are seconds in the video. See require_fields."""
    times = np.arange(round(duration * FPS)) / FPS
    out = {f.name: np.full(len(times), np.nan) for f in fields(Signals)}
    out["flying"] = np.zeros(len(times), bool)
    for flight in flights:
        _add_log(out, flight, times)
    observer.check()
    _add_motion(out, flights, tracks)
    observer.check()
    bad, sky = _picture(ffmpeg, video, observer)
    grid = np.arange(len(bad)) / PICTURE_FPS
    out["bad_picture"], out["sky"] = np.interp(times, grid, bad), np.interp(times, grid, sky)
    return Signals(**out)
