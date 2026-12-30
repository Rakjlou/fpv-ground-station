"""Keep one record per flight in flights/, named after the SHA-256 of its video.

The record gathers everything the tool learned or did for a flight: the clock of its sync, its last render and the steps
of its upload. It lives apart from the media: a lone video has no folder of its own, folders get renamed by links and
moved by archiving, and the history must survive the deletion of a published video.

The parts are not equally precious. The sync and the render can be computed again, so an unreadable one is ignored.
Losing an upload would publish the video twice, and only the pilot knows what a crash broke, so any doubt about these is
an error.
"""

import hashlib
import json
import math
import os
import re
import stat
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .damage import MAX_LEVEL, PARTS, Crash
from .errors import FpvError

if TYPE_CHECKING:
    from .config import Config
    from .trim import Timeline

RECORD_VERSION = 1
# Settings that change the rendered file.
_SETTINGS = ("overlay_style", "trim_idle", "audio_mode", "crossfade_seconds", "fade_out_seconds",
             "audio_bitrate", "aspect")
DIGEST = re.compile(r"[0-9a-f]{64}")  # names the record of a video
_CLOCK_KEYS = {"drift", "offset", "curve"}


@dataclass
class SavedSync:
    """The verified clock of each power cycle, in the order of the logs. None marks a cycle left out of the video."""

    version: int  # sync.SYNC_VERSION
    logs: str     # logs_digest of the blackbox files
    clocks: list[dict[str, float] | None]  # fields of sync.ClockModel


@dataclass
class RenderTrack:
    file: str
    title: str
    artist: str


@dataclass
class SavedRender:
    """What publishing needs from the last verified render. It only counts while the MOV has this size."""

    logs: str  # logs_digest of the blackbox files
    tracks: list[RenderTrack]
    chapters: str
    output_duration: float
    timeline: "Timeline | None"
    size: int
    settings: dict[str, str | bool | float]
    crashes: list[Crash] = field(default_factory=list)  # as shown in the video

    def matches_settings(self, cfg: "Config") -> bool:
        return self.settings == render_settings(cfg)


@dataclass
class Upload:
    index: int
    title: str
    youtube_id: str
    playlist_item_id: str | None
    tracks: list[str]
    uploaded_at: str
    thumbnail_set: bool = False
    privacy: str = ""  # YouTube setting at the upload, unknown in older records

    @property
    def url(self) -> str:
        return f"https://youtu.be/{self.youtube_id}"

    @property
    def pending(self) -> str | None:
        if not self.thumbnail_set:
            return "thumbnail"
        return None if self.playlist_item_id else "playlist addition"


@dataclass
class FlightRecord:
    version: int = field(default=RECORD_VERSION, kw_only=True)
    source: str  # 'video' or 'folder/video' when it was last rendered or uploaded
    audio_cursor: int = 0  # soundtrack position after its last render
    sync: SavedSync | None = None
    render: SavedRender | None = None
    upload: Upload | None = None
    crashes: list[Crash] = field(default_factory=list)  # entered by the pilot


@dataclass
class State:
    """All flight records by video SHA-256. Each one is saved alone, so jobs on different flights never collide."""

    directory: Path
    flights: dict[str, FlightRecord] = field(default_factory=dict)

    @property
    def audio_cursor(self) -> int:
        return max((flight.audio_cursor for flight in self.flights.values()), default=0)

    @property
    def uploads(self) -> dict[str, Upload]:
        return {digest: flight.upload for digest, flight in self.flights.items() if flight.upload is not None}

    def update(self, digest: str, **changes: object) -> FlightRecord:
        """Save some parts of a record and return it whole.

        The other parts come from the disk: another process can publish the flight during a long render.
        """
        path = self.directory / f"{digest}.json"
        flight = _load_record(path) if path.exists() else self.flights.get(digest, FlightRecord(""))
        flight = replace(flight, **changes)
        try:
            write_text_atomic(path, json.dumps(asdict(flight), indent=2, ensure_ascii=False) + "\n")
        except OSError as exc:
            raise FpvError(f"Cannot write flight record {path}: {exc}") from exc
        self.flights[digest] = flight
        return flight


def render_settings(cfg: "Config") -> dict[str, str | bool | float]:
    return {key: getattr(cfg, key) for key in _SETTINGS}


def _read_sync(data: object) -> SavedSync | None:
    try:
        sync = SavedSync(**data)
        valid = isinstance(sync.clocks, list) and all(
            clock is None or clock.keys() == _CLOCK_KEYS
            and all(type(value) in (int, float) and math.isfinite(value) for value in clock.values())
            for clock in sync.clocks
        )
    except (TypeError, AttributeError):
        return None
    return sync if valid else None


def _read_crashes(data: object) -> list[Crash]:
    """Raise TypeError or ValueError when a crash is not fully readable."""
    crashes = [Crash(**entry) for entry in data]
    for crash in crashes:
        if (type(crash.time) not in (int, float) or not math.isfinite(crash.time) or not isinstance(crash.message, str)
                or not isinstance(crash.damage, dict)
                or any(part not in PARTS or type(level) is not int or not 1 <= level <= MAX_LEVEL
                       for part, level in crash.damage.items())):
            raise ValueError("Invalid crash")
    return crashes


def _read_timeline(keep: list[list[int]], n_source: int, fps: int) -> "Timeline":
    from .trim import Timeline

    if type(n_source) is not int or type(fps) is not int or not keep or not 0 < n_source / fps < math.inf:
        raise ValueError("Invalid trim timeline")
    ranges = []
    end = 0
    for start, stop in keep:
        if type(start) is not int or type(stop) is not int or not end <= start < stop <= n_source:
            raise ValueError("Invalid trim range")
        ranges.append((start, stop))
        end = stop
    return Timeline(tuple(ranges), n_source, fps)


def read_render(data: object) -> SavedRender | None:
    try:
        render = SavedRender(**data)
        render.tracks = [RenderTrack(**entry) for entry in render.tracks]
        render.crashes = _read_crashes(render.crashes)
        if render.timeline is not None:
            render.timeline = _read_timeline(**render.timeline)
        valid = (
            isinstance(render.logs, str)
            and type(render.size) is int and render.size > 0
            and type(render.output_duration) in (int, float) and 0 < render.output_duration < math.inf
            and isinstance(render.chapters, str) and render.tracks
            and all(value.strip() for track in render.tracks for value in (track.file, track.title, track.artist))
            and render.settings.keys() == set(_SETTINGS)
            and (render.timeline is None or render.timeline.duration == render.output_duration)
        )
    except (ValueError, TypeError, AttributeError, ArithmeticError):
        return None
    return render if valid else None


def read_upload(data: object) -> Upload:
    """Raise ValueError when the upload is not fully readable."""
    try:
        upload = Upload(**data)
    except TypeError as exc:
        raise ValueError("Invalid upload") from exc
    if (
        type(upload.index) is not int
        or type(upload.thumbnail_set) is not bool
        or not all(isinstance(value, str) for value in (
            upload.title, upload.youtube_id, upload.uploaded_at, upload.privacy))
        or not isinstance(upload.playlist_item_id, str | None)
        or not isinstance(upload.tracks, list)
        or not all(isinstance(track, str) for track in upload.tracks)
    ):
        raise ValueError("Invalid upload")
    return upload


def _load_record(path: Path) -> FlightRecord:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise FpvError(f"Cannot read flight record {path}: {exc}") from exc
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != RECORD_VERSION:
        raise FpvError(f"Unknown version of flight record {path}.")
    try:
        flight = FlightRecord(**data)
        if not isinstance(flight.source, str) or type(flight.audio_cursor) is not int:
            raise ValueError("Invalid source or audio_cursor")
        flight.crashes = _read_crashes(flight.crashes)
        if flight.upload is not None:
            flight.upload = read_upload(flight.upload)
    except (TypeError, ValueError) as exc:
        raise FpvError(f"Invalid flight record {path}: {exc}") from exc
    flight.sync = _read_sync(flight.sync)
    flight.render = read_render(flight.render)
    return flight


def load_state(directory: Path) -> State:
    try:
        paths = sorted(path for path in directory.iterdir() if path.suffix == ".json" and DIGEST.fullmatch(path.stem))
    except FileNotFoundError:
        paths = []
    except OSError as exc:
        raise FpvError(f"Cannot read flight records in {directory}: {exc}") from exc
    return State(directory, {path.stem: _load_record(path) for path in paths})


def write_text_atomic(path: Path, text: str, *, preserve_mode: bool = False) -> None:
    """Flush a temporary file beside the destination before replacing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(path.stat().st_mode) if preserve_mode else None
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            output.write(text.encode("utf-8"))
            output.flush()
            os.fsync(output.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def file_sha256(path: Path, *, check_cancelled: Callable[[], None] = lambda: None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        check_cancelled()
        while chunk := source.read(1024 * 1024):
            check_cancelled()
            digest.update(chunk)
    return digest.hexdigest()


def logs_digest(logs: Iterable[Path]) -> str:
    """Identify the contents of the blackbox files in order, or return an empty string without any."""
    try:
        return "-".join(file_sha256(path) for path in logs)
    except OSError as exc:
        raise FpvError(f"Cannot read blackbox logs: {exc}") from exc
