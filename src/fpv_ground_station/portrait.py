"""Fit the DVR picture and its telemetry on a 9:16 canvas.

The upper volume follows measured attitude and an illustrative path. Estimate velocity from acceleration and use
rotor-plane drag as a speed hint when acceleration is small. Move the fixed-size volume when the drone leaves its
central zone. The points and trail stay in world space, so they scroll through the volume when it moves.
The lower margin uses the same stick positions and trails as the full flight. Both use the source frame grid.
"""
import math
from bisect import bisect_right
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .flightdata import Flight, body_to_earth, true_runs
from .overlay import FPS, TRAIL, OverlayRenderer
from .overlay_osd import SCALE, STICK_STRIP, WIRE_EDGES, OsdLayer, draw_wireframe, render_stick_strip
from .render import AMBIENT_FILTER, FrameCut, cut_pictures
from .signals import ACCELERATION_SAMPLES, GRAVITY, SINK_MEMORY_S, _smooth
from .sync import ClockModel

WIDTH, HEIGHT = 720, 1280
PICTURE_HEIGHT = WIDTH * 3 // 4
MARGIN = (HEIGHT - PICTURE_HEIGHT) // 2
SCANLINE_SPACING, SCANLINE_THICKNESS = 6, 2  # Output pixels.
SCANLINE_OPACITY = 0.40
STICK_Y = 34  # Pixels below the DVR picture.
VOLUME_SIZE = (WIDTH // SCALE, MARGIN // SCALE)
STRIP_W, STRIP_H = STICK_STRIP
PIPE_H = VOLUME_SIZE[1] + STRIP_H

HALF = np.array([4.3, 2.7, 1.8])  # Half the dimensions of the virtual box.
MODEL_SCALE = 0.52
CORNER_REACH = 0.58  # Length of a corner mark in the box's units.
TRAIL_FRAMES = round(2.2 * FPS)
TRAIL_STEP = 3  # Frames between trail samples.
MIN_DOT_SPACING = 6  # Output pixels.
TWINKLE_PERIOD = 0.58  # Seconds. Only some trail squares pulse.
VELOCITY_LEAD_S = 3
MAX_ACCELERATION = 20  # m/s² per axis in the path estimate.
DRAG_FLOOR = 0.10  # g. Ignore small rotor-plane readings near hover.
SPEED_AT_ONE_G = 11.5  # m/s. Visual scale for the drag-based speed hint.
HORIZONTAL_HINT_GAIN = 0.65
TURN_CUTOFF = (140, 370)  # deg/s. Fade the speed hint during fast rotations.
DIVE_NOSE = (0.65, 0.84)  # Downward component of the nose. Reserve the vertical hint for steep dives.
METRES_PER_UNIT = 1.8  # One scale for all three axes and all cuts.
FOLLOW_TIME_S = 0.18  # Time constant for the volume's movement.
DEAD_ZONE = HALF * [0.29, 0.27, 0.22]  # The volume holds still within these fractions of its half dimensions.
FLIGHT_LIMIT = HALF - 0.68  # Leave room for the drone when it reaches an edge at speed.
POINT_SPACING = np.array([1.06, 1.13, 1.05])  # Display units between points fixed in space.
POINT_EDGE_FADE = 0.50  # Fade points and trails as the moving volume passes them.
EYE = np.array([6.1, -13.7, 6.0])
EYE_DEPTH = np.linalg.norm(EYE)
FORWARD = -EYE / EYE_DEPTH
RIGHT = np.cross(FORWARD, [0.0, 0.0, 1.0])
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(RIGHT, FORWARD)
CORNERS = np.array(list(product((-1, 1), repeat=3))) * HALF


def _perspective(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    relative = points - EYE
    depth = relative @ FORWARD
    return np.stack((relative @ RIGHT, -relative @ UP), axis=-1) / depth[..., None], depth


_bounds, _ = _perspective(CORNERS)
_midpoint = (_bounds.min(axis=0) + _bounds.max(axis=0)) / 2
_focal = min(np.array([WIDTH - 84, MARGIN - 44]) / np.ptp(_bounds, axis=0))


def project(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    plane, depth = _perspective(points)
    return (plane - _midpoint) * _focal + (WIDTH / 2, MARGIN / 2), depth


def _guides() -> OsdLayer:
    osd = OsdLayer(VOLUME_SIZE)
    for corner, z in zip(CORNERS, _perspective(CORNERS)[1]):
        color = (191, 191, 191, 220) if z < EYE_DEPTH else (146, 146, 146, 170)
        for axis in range(3):
            end = corner.copy()
            end[axis] -= np.sign(end[axis]) * CORNER_REACH
            points, _ = project(np.stack((corner, end)))
            osd.line(points, color)
    return osd


def _volume_centres(path: np.ndarray) -> np.ndarray:
    """Keep the drone in view, with a dead zone so small manoeuvres use a stationary reference."""
    centres = np.empty_like(path)
    centre = path[0].copy()
    gain = 1 - math.exp(-1 / (FPS * FOLLOW_TIME_S))
    for i, point in enumerate(path):
        offset = point - centre
        centre += gain * (offset - offset.clip(-DEAD_ZONE, DEAD_ZONE))
        centre = centre.clip(point - FLIGHT_LIMIT, point + FLIGHT_LIMIT)
        centres[i] = centre
    return centres


def world_points(centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed world points inside the volume and their opacity at its boundaries."""
    lo = np.ceil((centre - HALF) / POINT_SPACING).astype(int)
    hi = np.floor((centre + HALF) / POINT_SPACING).astype(int)
    world = np.array(list(product(*(range(a, b + 1) for a, b in zip(lo, hi))))) * POINT_SPACING
    local = world - centre
    edge = (HALF - np.abs(local)).min(axis=1)
    return local, (edge / POINT_EDGE_FADE).clip(0, 1)


def _draw_points(osd: OsdLayer, centre: np.ndarray) -> None:
    local, fade = world_points(centre)
    points, depth = project(local)
    for (x, y), z, alpha in zip(points, depth, fade):
        osd.dot(x, y, (172, 172, 172, round(alpha * (118 if z < EYE_DEPTH else 81))))


def _speed_hint(acceleration: np.ndarray, rate: np.ndarray, earth: np.ndarray,
                nearest: np.ndarray, window: int) -> np.ndarray:
    """Use drag as a velocity hint when a glide or fall has little net acceleration."""
    drag = -acceleration[:, :2]
    strength = np.linalg.norm(drag, axis=1)
    speed = SPEED_AT_ONE_G * np.sqrt(np.maximum(0, strength - DRAG_FLOOR))
    body = drag * (speed / np.maximum(strength, DRAG_FLOOR))[:, None]
    world = _smooth(np.einsum("nij,nj->ni", earth[:, :, :2], body), window)[nearest]

    calm = 1 - ((rate[nearest] - TURN_CUTOFF[0]) / (TURN_CUTOFF[1] - TURN_CUTOFF[0])).clip(0, 1)
    steep = ((-earth[nearest, 2, 0] - DIVE_NOSE[0]) / (DIVE_NOSE[1] - DIVE_NOSE[0])).clip(0, 1)
    # A forward-tilted drone can still fly level. Use the drag hint for descent only in steep dives.
    world[:, :2] *= HORIZONTAL_HINT_GAIN
    world[:, 2] = np.minimum(0, world[:, 2]) * steep
    return world * calm[:, None]


def _poses(flight: Flight, clock: ClockModel, start: int, end: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate poses for one continuous part of an arming, with a little velocity pre-roll."""
    if flight.quat is None or flight.acc is None:
        return None
    lead = min(start, max(0, start - VELOCITY_LEAD_S * FPS, math.ceil(clock.to_video(flight.start) * FPS)))
    inside, nearest = flight.samples_at(np.asarray(clock.to_fc(np.arange(lead, end) / FPS)))
    if not inside.all():
        return None
    earth = body_to_earth(flight.quat)
    window = min(len(flight.t), ACCELERATION_SAMPLES)
    # Keep gravity in the Earth frame while smoothing. Averaging in the rotating body frame spills it into motion.
    acceleration = _smooth(np.einsum("nij,nj->ni", earth, flight.acc), window)
    gravity = acceleration[:, 2].mean()
    rotation = earth[nearest]
    if not np.isfinite(rotation).all() or not np.isfinite(gravity) or gravity <= 0:
        return None
    acceleration = ((acceleration[nearest] / gravity - [0, 0, 1]) * GRAVITY).clip(-MAX_ACCELERATION, MAX_ACCELERATION)
    hint = _speed_hint(flight.acc, flight.rate, earth, nearest, window)
    velocity = np.zeros_like(acceleration)
    decay = math.exp(-1 / (FPS * SINK_MEMORY_S))
    for k in range(1, len(velocity)):
        # A constant-speed glide has near-zero net acceleration. Decay towards its drag estimate instead of zero.
        velocity[k] = decay * velocity[k - 1] + acceleration[k] / FPS + (1 - decay) * hint[k]
    skip = start - lead
    path = (np.cumsum(velocity, axis=0) / FPS)[skip:]
    # Keep one orientation for the grid throughout the shot. Use the heading at the start as its reference.
    heading = math.atan2(rotation[skip, 1, 0], rotation[skip, 0, 0])
    c, s = math.cos(heading), math.sin(heading)
    basis = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return basis @ rotation[skip:], (path - path[0]) @ basis.T / METRES_PER_UNIT


def _armed_poses(flights: list[Flight], clock: ClockModel, start: int, end: int):
    """Yield each stretch of the frames with poses: its first and last frame from `start`, the rotations and the path."""
    times = clock.to_fc(np.arange(start, end) / FPS)
    for flight in flights:
        for a, b in true_runs((times >= flight.start) & (times <= flight.end)):
            if (poses := _poses(flight, clock, start + a, start + b)) is not None:
                yield a, b, *poses


def volume_poses(flights: list[Flight], clock: ClockModel, frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the rotation of the drone, its position in the volume and the center of the volume, for a whole video."""
    rotation, offset, centre = (np.full((frames, *shape), np.nan) for shape in ((3, 3), (3,), (3,)))
    for a, b, turned, path in _armed_poses(flights, clock, 0, frames):
        rotation[a:b], centre[a:b] = turned, _volume_centres(path)
        offset[a:b] = path - centre[a:b]
    return rotation, offset, centre


class _Motion:
    """Projected poses and square trails for one uninterrupted stretch."""

    def __init__(self, rotation: np.ndarray, position: np.ndarray):
        self.path = position
        self.centres = _volume_centres(position)
        local = position - self.centres
        self.drone, depth = project(local)
        edges = MODEL_SCALE * (WIRE_EDGES @ np.swapaxes(rotation[:, None], -1, -2)) + local[:, None, None, :]
        self.points, edge_depth = project(edges)
        self.depth = (edge_depth - depth[:, None, None]) / MODEL_SCALE

    def draw(self, osd: OsdLayer, frame: int) -> None:
        centre = self.centres[frame]
        _draw_points(osd, centre)
        last = self.drone[frame]
        start = max(-1, frame - TRAIL_FRAMES)
        trail = []
        for sample in range((frame - 1) // TRAIL_STEP * TRAIL_STEP, start, -TRAIL_STEP):
            local = self.path[sample] - centre
            edge = (HALF - np.abs(local)).min()
            if edge <= 0:
                continue
            point, _ = project(local)
            if np.linalg.norm(point - last) < MIN_DOT_SPACING:
                continue
            trail.append((point, 1 - (frame - sample) / TRAIL_FRAMES, sample, min(1.0, edge / POINT_EDGE_FADE)))
            last = point
        for (x, y), remaining, sample, visibility in reversed(trail):
            width = max(1, round(4 * remaining))  # Pixels on the OSD layer.
            shade = round(82 + 115 * remaining)
            alpha = 80 + 175 * remaining
            if (sample // TRAIL_STEP) % 3 == 0:
                phase = (frame - sample) / (FPS * TWINKLE_PERIOD) + (sample // TRAIL_STEP % 7) / 7
                pulse = (0.5 + 0.5 * math.cos(math.tau * phase)) ** 2
                shade = round(shade + 38 * pulse)
                alpha *= 0.50 + 0.50 * pulse
            offset = (width - 1) * SCALE / 2
            osd.dot(x - offset, y - offset, (shade, shade, shade, round(alpha * visibility)), width=width)
        draw_wireframe(osd, self.points[frame], self.depth[frame])


@dataclass
class Telemetry:
    flights: list[Flight]
    clock: ClockModel
    sticks: OverlayRenderer


@dataclass(frozen=True)
class Cut(FrameCut):
    telemetry: Telemetry | None


class _CutFrames:
    def __init__(self, cut: Cut):
        self.cut = cut
        self.motion: list[tuple[_Motion, int] | None] = [None] * (cut.end - cut.start)
        if cut.telemetry is not None:
            for start, end, *poses in _armed_poses(cut.telemetry.flights, cut.telemetry.clock, cut.start, cut.end):
                motion = _Motion(*poses)
                self.motion[start:end] = [(motion, i) for i in range(end - start)]

    def draw(self, osd: OsdLayer, frame: int, sticks: np.ndarray) -> None:
        if (sample := self.motion[frame]) is not None:
            motion, index = sample
            motion.draw(osd, index)
        else:
            _draw_points(osd, np.zeros(3))
        sticks.fill(0)
        if self.cut.telemetry is not None:
            renderer = self.cut.telemetry.sticks
            source = self.cut.start + frame
            i = source + TRAIL
            if i < len(renderer.covered) and renderer.covered[i] and np.isfinite(renderer.data["sticks"][i]).all():
                sticks[:] = np.frombuffer(render_stick_strip(renderer, source), dtype=np.uint8).reshape(sticks.shape)


class PortraitFrames:
    """One pipe carries the straight-alpha upper layer and premultiplied lower layer."""

    fps = FPS

    def __init__(self, cuts: list[Cut]):
        self.guides = _guides().fills
        self.ends = np.cumsum([cut.end - cut.start for cut in cuts]).tolist()
        self.n_frames = self.ends[-1]
        self.cuts = [_CutFrames(cut) for cut in cuts]
        self.buffer = np.zeros((PIPE_H, STRIP_W, 4), dtype=np.uint8)

    def render(self, frame: int) -> bytes:
        index = bisect_right(self.ends, frame)
        start = self.ends[index - 1] if index else 0
        osd = OsdLayer(VOLUME_SIZE)
        osd.fills.paste(self.guides)
        w, h = VOLUME_SIZE
        self.cuts[index].draw(osd, frame - start, self.buffer[h:])
        self.buffer[:h, :w] = np.asarray(osd.outlined(outline_ghosts=False))
        return self.buffer.tobytes()


def build_command(ffmpeg: Path, cuts: list[Cut], output: Path, crf: int) -> list[str]:
    """Cut the DVR pictures at the same frame indices as the telemetry and composite both margins."""
    command, chains = cut_pictures(ffmpeg, cuts, WIDTH, PICTURE_HEIGHT, FPS)
    command += ["-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{STRIP_W}x{PIPE_H}",
                "-framerate", str(FPS), "-i", "-"]
    # Keep the vertical grid lines off screen. Apply scanlines at output size and preserve the original picture.
    thickness = SCANLINE_THICKNESS
    scanlines = f"drawgrid=x=-{thickness}:w=iw+2*{thickness}:h={SCANLINE_SPACING}:t={thickness}:c=black@{SCANLINE_OPACITY}"
    w, h = VOLUME_SIZE
    chains += [
        "[joined]split[mid][back]",
        f"[back]crop=304:{PICTURE_HEIGHT},scale={WIDTH}:{HEIGHT},setsar=1,{AMBIENT_FILTER},{scanlines},"
        "format=yuv420p,split[t][b]",
        f"[t]crop={WIDTH}:{MARGIN}:0:0[top]",
        f"[b]crop={WIDTH}:{MARGIN}:0:{MARGIN + PICTURE_HEIGHT}[bottom]",
        f"[{len(cuts)}:v]split[upper][lower]",
        f"[upper]crop={w}:{h}:0:0:exact=1,scale={WIDTH}:{MARGIN}:flags=neighbor,setsar=1[volume]",
        f"[lower]crop={STRIP_W}:{STRIP_H}:0:{h}:exact=1,scale={WIDTH}:-1,setsar=1[sticks]",
        "[top][volume]overlay=shortest=1[upper_panel]",
        f"[bottom][sticks]overlay=0:{STICK_Y}:alpha=premultiplied:format=rgb:shortest=1,format=yuv420p[lower_panel]",
        "[upper_panel][mid][lower_panel]vstack=inputs=3:shortest=1[out]",
    ]
    return [*command, "-filter_complex", ";".join(chains), "-map", "[out]", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", str(crf), "-movflags", "+faststart", "-f", "mp4", str(output)]
