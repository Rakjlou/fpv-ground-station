"""The data read by the views and filled in by the station."""

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from threading import Event

import numpy as np
from PIL.Image import Image

from ..config import validate_metadata
from ..clip_publication import Publication
from ..damage import MAX_LEVEL, SHOCK_GAP_S, Crash, Shock
from ..errors import FpvError
from ..importer import Device as ImportDevice, Phase
from ..pipeline import PublishPreview
from ..plans import COMPILATION_SECONDS, CompilationPlan, PlannedCut
from ..sources import Source
from ..state import SavedRender, Upload
from ..sync_trace import FlowSample, FrameTimes, HighlightTrace, LogProgress

PANELS = {"OSD": "osd", "Classic": "current", "Off": "off"}
VISIBILITIES = ("Public", "Unlisted", "Private")
SYNC_STAGES = ("DECODE LOGS", "FRAME TIMES", "OPTICAL FLOW", "SYNC LOCK")
KEPT_PICTURES = 60  # flow samples that keep their frame once optical flow is over
ALL_CLIPS = -1      # assignment of a log to every clip


def error_text(error):
    return (str(error) or type(error).__name__) if error else ""


def metadata_error(title=None, description=None):
    try:
        validate_metadata(title, description)
    except FpvError as exc:
        return str(exc)
    return ""


@lru_cache(maxsize=4096)  # the views ask for the names of the whole library on every tick
def flight_label(source, full=False):
    """Name a flight after the time of its import, with the year and the seconds in the `full` form."""
    path = Path(source)
    folder = path.parent.name or path.name
    match = re.fullmatch(r"flight_(\d{4}-\d{2}-\d{2}_\d{6})(?:_(\d+))?", folder)
    if not match:
        return str(path)
    stamp, part = match.groups()
    return time_label(datetime.strptime(stamp, "%Y-%m-%d_%H%M%S"), full) + (f"·{part}" if part else "")


def time_label(at, full=False):
    return f"{at.day} {at:%b %Y %H:%M:%S}" if full else f"{at.day:>2} {at:%b %H:%M}"


@dataclass
class Device:
    identity: str = ""
    detail: str = ""
    lamp: str = "absent"
    short_detail: str = ""


@dataclass
class Clip:
    path: Path
    size: int
    seconds: float | None = None
    imported: bool = False
    selected: bool = True
    stamp: tuple[int, int, int, int] | None = None

    @property
    def name(self):
        return self.path.name


@dataclass
class Meter:
    amount: int = 0
    total: int = 0
    rate: float = 0
    started: float | None = None

    @property
    def percent(self):
        return min(100, 100 * self.amount // self.total) if self.total else None

    @property
    def remaining(self):
        """Seconds left at the average rate, or None."""
        return (self.total - self.amount) / self.rate if self.rate and self.amount < self.total else None

    def update(self, amount, total, at, started=None):
        if self.started is None:
            self.started = at if started is None else started
        self.amount, self.total = amount, total
        elapsed = at - self.started
        self.rate = amount / elapsed if elapsed > 0 else 0


@dataclass
class Lane:
    device: ImportDevice
    phase: Phase = Phase.WAITING
    meter: Meter = field(default_factory=Meter)
    stopped: bool = False
    error: str = ""
    cancelled: Event = field(default_factory=Event)
    clip: Path | None = None


@dataclass(frozen=True)
class ImportPlan:
    card: Path | None
    clips: tuple[Clip, ...]
    port: str | None
    erase: bool
    erase_flash: bool
    flash_size: int
    card_epoch: int


@dataclass
class ImportJob:
    plan: ImportPlan
    auto_render: bool
    automatic: bool = False
    started: datetime = field(default_factory=datetime.now)
    cancelled: Event = field(default_factory=Event)
    done: bool = False
    error: str = ""
    result: str = ""
    folders: tuple[Path, ...] = ()


@dataclass
class Step:
    name: str
    meter: Meter = field(default_factory=Meter)
    result: str = ""


@dataclass
class Job:
    steps: list[Step] = field(default_factory=list)
    cancelled: Event = field(default_factory=Event)
    done: bool = False
    error: str = ""

    @property
    def step(self):
        return self.steps[-1] if self.steps else None

    @property
    def active(self):
        return not self.done

    def begin(self, name):
        self.steps.append(Step(name))


class Status(StrEnum):
    READY = "Ready"
    QUEUED = "Queued"
    RENDERING = "Rendering"
    FAILED = "Failed"
    LINK = "Link logs"
    PROBLEM = "Problem"
    RENDERED = "Rendered"
    PUBLISHING = "Publishing"
    RESUME = "Resume"
    PUBLISHED = "Published"


# Statuses whose next step can be done for several ticked flights at once.
RENDERABLE = (Status.READY,)
PUBLISHABLE = (Status.RENDERED, Status.RESUME)
TICKABLE = (*RENDERABLE, *PUBLISHABLE)


@dataclass
class LogPrelude:
    """Keep the decoded gyro curves and the arrival time of the latest log."""

    latest: LogProgress
    arrived: float
    logs: list[tuple[np.ndarray | None, float]] = field(default_factory=list)


@dataclass
class SyncTrace:
    """The sync_trace items of one render, in memory only."""

    samples: list = field(default_factory=list)  # flow samples, for their pictures
    later: list = field(default_factory=list)    # (arrival time, item) of the scenes after optical flow
    times: np.ndarray = field(default_factory=lambda: np.empty(0))       # motion of all flow samples
    rates: np.ndarray = field(default_factory=lambda: np.empty((3, 0)))
    volt_times: np.ndarray = field(default_factory=lambda: np.empty(0))  # readings of the OSD in all flow samples
    volts: np.ndarray = field(default_factory=lambda: np.empty(0))
    prelude: LogPrelude | FrameTimes | None = None  # only the current scene before flow

    def __bool__(self):
        return self.prelude is not None or self.has_replay

    @property
    def has_replay(self):
        return bool(self.samples or self.later)

    @property
    def has_sync(self):
        """The trace shows a sync, and not only the search for shorts that follows it."""
        return bool(self.samples or any(not isinstance(item, HighlightTrace) for _, item in self.later))

    def add(self, item, now):
        if isinstance(item, LogProgress):
            logs = []
            if item.index:
                if isinstance(self.prelude, LogPrelude):
                    logs = self.prelude.logs
                logs.append((item.gyro, item.seconds))
            self.prelude = LogPrelude(item, now, logs)
            return
        if isinstance(item, FrameTimes):
            if len(item.times) and isinstance(self.prelude, FrameTimes):
                # About 70 batches of a few hundred values: copying the whole list each time costs nothing.
                item = FrameTimes(np.concatenate((self.prelude.times, item.times)), item.duration)
            self.prelude = item
            return
        self.prelude = None
        if isinstance(item, FlowSample):
            self.samples.append(item)
            self.times = np.concatenate((self.times, item.times))
            self.rates = np.concatenate((self.rates, item.rates), axis=1)
            if item.voltage is not None:
                self.volt_times = np.concatenate((self.volt_times, item.voltage.times))
                self.volts = np.concatenate((self.volts, item.voltage.volts))
            return
        if not self.later:
            self.thin()
        if isinstance(item, HighlightTrace):  # only the latest search
            self.later = [entry for entry in self.later if not isinstance(entry[1], HighlightTrace)]
        self.later.append((now, item))  # the arrival time paces the replay

    def thin(self):
        """Keep evenly spaced pictures. The motion of the others stays in `times` and `rates`."""
        if len(self.samples) > KEPT_PICTURES:
            kept = np.linspace(0, len(self.samples) - 1, KEPT_PICTURES).round().astype(int)
            self.samples = [self.samples[i] for i in kept]


@dataclass
class Recording:
    name: str
    status: Status
    clip: Clip | None = None
    source: Source | None = None
    digest: str = ""
    saved_render: SavedRender | None = None
    upload: Upload | None = None
    image: Image | None = None
    thumbnail_index: int | None = None
    problem: str = ""
    source_name: str = ""  # when the name carries a flight number to stay unique
    folder: Path | None = None
    selected: bool = True
    panels: str | None = None
    trim: bool | None = None
    visibility: str = "Public"
    title: str | None = None
    description: str | None = None
    preview: PublishPreview | None = None
    review_number: int | None = None
    render: Job | None = None
    publish: Job | None = None
    render_frame: object | None = None
    sync_failed: bool = False
    trace: SyncTrace = field(default_factory=SyncTrace)  # of the last render
    search: Job | None = None  # for shorts, apart from a render
    stored: Source | None = None  # the folder in done/ of a published flight

    @property
    def media(self):
        """The video and its logs, wherever they are, or None without logs."""
        return next((item for item in (self.source, self.stored) if item and item.logs), None)

    @property
    def display_name(self):
        return flight_label(self.source_name or self.name)

    @property
    def full_name(self):
        return flight_label(self.source_name or self.name, full=True)

    @property
    def seconds(self):
        """Length of the source, or of the published video once its source is gone from the library."""
        return self.clip.seconds if self.clip else self.saved_render.output_duration if self.saved_render else None

    def drop_preview(self):
        """Discard the preview, but remember the flight number that edited text was written for."""
        if self.preview and self.review_number is None and (self.title is not None or self.description is not None):
            self.review_number = self.preview.index
        self.preview = None

    @property
    def sync_running(self):
        return bool(self.status == Status.RENDERING and self.render.step
                    and self.render.step.name in SYNC_STAGES)

    @property
    def sync_error(self):
        return self.render.error if self.status == Status.FAILED and self.sync_failed and self.render else ""

    @property
    def number(self):
        return self.upload.index if self.upload else (self.preview.index if self.preview else None)

    @property
    def link(self):
        return self.upload.url if self.upload else ""

    @property
    def pending(self):
        return (self.upload.pending or "archive") if self.status == Status.RESUME else ""


@dataclass
class ClipRecord:
    """A short or the video of a compilation. Its identity is the choice of its cuts."""

    identity: str
    kind: str                # "sequence" or "compilation"
    cuts: tuple[PlannedCut, ...]
    owner: str               # digest of the flight of a short, or name of the compilation
    number: int = 0          # of a short in its flight
    path: Path | None = None
    publication: Publication | None = None
    preview: Publication | None = None  # the title and the number that it should get
    preview_error: str = ""
    title: str | None = None
    visibility: str = "Public"
    render: Job | None = None
    publish: Job | None = None
    waiting: bool = False    # in the queue of publications

    @property
    def key(self):
        return "\0clip " + self.identity

    @property
    def seconds(self):
        return sum(cut.seconds for cut in self.cuts)

    @property
    def rendering(self):
        """Its render runs or waits for its turn."""
        return bool(self.render and self.render.active)

    @property
    def sending(self):
        return self.waiting or bool(self.publish and self.publish.active)

    @property
    def active(self):
        return self.rendering or self.sending

    @property
    def sent(self):
        return bool(self.publication and self.publication.youtube_id)

    @property
    def link(self):
        return self.publication.url or "" if self.publication else ""

    @property
    def heading(self):
        """The title for YouTube, or None while it is not known."""
        known = self.publication or self.preview
        return self.title if self.title is not None and not self.sent else known.title if known else None

    @property
    def status(self):
        if self.publish and self.publish.active:
            return Status.PUBLISHING
        if self.publication:
            return Status.PUBLISHED if self.sent else Status.RESUME
        if self.rendering:
            return Status.QUEUED if self.render.step.name == "QUEUED" else Status.RENDERING
        if self.path:
            return Status.RENDERED
        return Status.FAILED if self.render and self.render.error else Status.READY


@dataclass
class Compilation:
    plan: CompilationPlan
    clip: ClipRecord | None = None  # once its cuts are chosen
    seconds: float = COMPILATION_SECONDS  # length to aim at in the next election
    election: Job | None = None
    trace: SyncTrace = field(default_factory=SyncTrace)  # of the last election
    sync_error = ""  # read by the replay

    @property
    def key(self):
        return "\0compilation " + self.plan.name

    @property
    def display_name(self):
        return self.plan.name

    @property
    def electing(self):
        return bool(self.election and self.election.active)


@dataclass
class Log:
    number: int
    boot: int
    seconds: float
    throttle: str
    clips: set[str] = field(default_factory=set)  # empty while unassigned


@dataclass
class Links:
    folder: Path
    clips: list[Clip]
    logs: list[Log]
    undo: list[list[set[str]]] = field(default_factory=list)

    @property
    def mapping(self):
        return [(clip.name, [log.number for log in self.logs if clip.name in log.clips]) for clip in self.clips]

    def assign(self, key, digit):
        """Assign a log or boot: a clip number, 0 for none, ALL_CLIPS, or None for the next of these."""
        logs = [log for log in self.logs if key in (str(log.number), f"boot-{log.boot}")]
        if not logs:
            return
        every = {clip.name for clip in self.clips}
        choices = [set(), *({clip.name} for clip in self.clips)]
        if every not in choices:
            choices.append(every)
        if digit is None:
            chosen = choices[(choices.index(logs[0].clips) + 1) % len(choices)]
        elif digit == ALL_CLIPS:
            chosen = every
        elif digit <= len(self.clips):
            chosen = choices[digit]
        else:
            return
        self.undo.append([log.clips for log in self.logs])
        for log in logs:
            log.clips = set(chosen)

    def undo_assignment(self):
        if self.undo:
            for log, clips in zip(self.logs, self.undo.pop()):
                log.clips = clips


@dataclass
class CrashDraft:
    """A shock of the flight and what the pilot says about it."""

    time: float
    gforce: float | None = None  # None for a saved crash that the logs no longer show
    message: str = ""
    damage: dict[str, int] = field(default_factory=dict)

    def cycle(self, part):
        """Go from no damage to orange, red and back."""
        level = (self.damage.pop(part, 0) + 1) % (MAX_LEVEL + 1)
        if level:
            self.damage[part] = level


@dataclass
class DamageDraft:
    name: str  # of the recording
    crashes: list[CrashDraft]
    index: int = 0

    @classmethod
    def build(cls, name: str, shocks: list[Shock], saved: list[Crash]):
        crashes = [CrashDraft(shock.time, shock.gforce) for shock in shocks]
        for crash in saved:
            # A new sync can move the shock a little. Keep the saved time, which the render shows.
            draft = min(crashes, key=lambda c: abs(c.time - crash.time), default=None)
            if draft is None or abs(draft.time - crash.time) >= SHOCK_GAP_S:
                crashes.append(draft := CrashDraft(crash.time))
            draft.time, draft.message, draft.damage = crash.time, crash.message, dict(crash.damage)
        crashes.sort(key=lambda crash: crash.time)
        # A crash usually ends the flight, so start from the strongest shock rather than the first.
        strongest = max(range(len(crashes)), key=lambda i: crashes[i].gforce or 0, default=0)
        return cls(name, crashes, strongest)

    @property
    def current(self):
        return self.crashes[self.index] if self.crashes else None

    @property
    def result(self):
        return [Crash(c.time, c.message.strip(), dict(c.damage)) for c in self.crashes if c.damage or c.message.strip()]


@dataclass(frozen=True)
class Templates:
    title: str
    description: str
