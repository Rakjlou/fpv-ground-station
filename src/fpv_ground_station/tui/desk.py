"""Follow the shorts of each flight and the compilations, from their plan to YouTube.

The station owns one desk. The reload of the station scans the saved plans, the finished clips and their uploads, and the
desk joins them by the identity of each clip. The searches, elections and renders wait in one queue and share the "render"
worker with the full flights, which go first. The publications wait in another queue and share the "publish" worker.

A release every few hours needs nothing on this computer: each clip is uploaded now as private, with the time at which
YouTube makes it public.
"""

from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

from .. import clip_publication, plans, shorts, youtube
from ..clip_publication import Publication
from ..console import Checkpoint, JobObserver
from ..errors import FpvError
from ..media import natural_key
from ..plans import CompilationPlan, FlightPlan
from ..sources import flight_source, video_extensions
from . import apart
from .model import ClipRecord, Compilation, Job, Status, SyncTrace, error_text, flight_label

SEARCHABLE = (Status.PUBLISHED, Status.RENDERED, Status.RESUME)  # the render of the other flights runs the search


@dataclass
class Scan:
    """What the disk holds about the clips."""

    plans: dict[str, FlightPlan] = field(default_factory=dict)
    compilations: list[CompilationPlan] = field(default_factory=list)
    publications: dict[str, Publication] = field(default_factory=dict)
    rendered: dict[str, Path] = field(default_factory=dict)  # MP4 of each identity
    notes: list[str] = field(default_factory=list)
    problem: str = ""  # publication is refused then, because it could send a clip twice


@dataclass
class _Task:
    job: Job
    digests: tuple[str, ...]  # flights whose files it reads
    work: Callable  # importable, since it runs in another process
    finished: Callable
    traced: object | None = None  # the recording or compilation that shows its scenes


def flown(record):
    """Sort recordings from the oldest to the latest. Their folders start with the date of the import."""
    return natural_key(record.source_name or record.name)


def stored_source(cfg, name):
    """The folder in done/ of a published flight, if it still has its video and logs."""
    folder = cfg.done_dir / Path(name).parent
    with suppress(FpvError):
        if folder != cfg.done_dir and folder.is_dir():
            return flight_source(folder, video_extensions(cfg))


def scan_clips(cfg):
    scan = Scan(plans.load_flight_plans(cfg))
    try:
        scan.publications = clip_publication.load_publications(plans.publications_dir(cfg))
    except FpvError as exc:
        scan.problem = str(exc)
    try:
        scan.compilations = plans.load_compilations(cfg)
    except FpvError as exc:
        scan.notes.append(str(exc))
    for manifest in sorted(plans.shorts_dir(cfg, vertical=True).glob("*.json")):
        with suppress(FpvError):  # a clip that cannot be read can be rendered again
            clip = clip_publication.read_clip(manifest.with_suffix(".mp4"))
            if clip.tracks:  # a silent clip comes from a test. Render it with its music before publishing
                scan.rendered[clip.identity] = clip.path
    return scan


# The jobs that run in another process, which imports them from here.

def _search_flight(cfg, items, *, observer):
    return shorts.plan_flight(cfg, items[0], observer)


def _render_clip(kind, owner, number, cuts, cfg, items, *, observer):
    return shorts.render_clip(cfg, owner if kind == "compilation" else shorts.short_name(items[0], number), kind, cuts, items, observer)


def _elect(plan, cfg, items, *, observer):
    chosen = replace(plan, cuts=shorts.plan_compilation(cfg, items, length=plan.seconds, observer=observer))
    plans.save_compilation(cfg, chosen)
    return chosen


def _plan_measured(cfg, todo, *, observer):
    count = 0
    for media, digest in todo:
        observer.check()
        count += shorts.plan_measured_flight(cfg, media, digest)
    return count


class ClipDesk:
    def __init__(self, station):
        self.station = station
        self.scan = Scan()
        self.shorts: dict[str, list[ClipRecord]] = {}  # by flight digest
        self.compilations: list[Compilation] = []
        self._clips: dict[str, ClipRecord] = {}        # by identity, to keep the drafts and the jobs over a reload
        self._tasks: deque[_Task] = deque()
        self._running: _Task | None = None
        self._outbox: deque[tuple[ClipRecord, datetime | None]] = deque()
        self._publishing: ClipRecord | None = None
        self._fill = False    # look for measurements of earlier runs, once after each scan
        self._filled = set()  # flights already looked up there

    @property
    def plans(self):
        return self.scan.plans

    # What is on disk

    def apply(self, scan):
        for note in filter(None, (*scan.notes, scan.problem)):
            if note not in (*self.scan.notes, self.scan.problem):
                self.station.add_event(note)
        self._fill = True
        self.scan = scan
        self.shorts = {
            digest: [self._clip("sequence", (cut,), digest, number) for number, cut in enumerate(plan.shorts, 1)]
            for digest, plan in scan.plans.items()}
        known = {compilation.plan.name: compilation for compilation in self.compilations}
        self.compilations = []
        for plan in reversed(scan.compilations):
            compilation = known.get(plan.name) or Compilation(plan, seconds=plan.seconds)
            self._keep_plan(compilation, plan)
            self.compilations.append(compilation)

    def _keep_plan(self, compilation, plan):
        compilation.plan = plan
        compilation.clip = self._clip("compilation", plan.cuts, plan.name) if plan.cuts else None

    def _clip(self, kind, cuts, owner, number=0):
        identity = plans.clip_identity(kind, [cut.frames for cut in cuts])
        clip = self._clips.get(identity)
        if clip is None:
            clip = self._clips[identity] = ClipRecord(identity, kind, cuts, owner)
        clip.cuts, clip.owner, clip.number = cuts, owner, number
        clip.path, clip.publication = self.scan.rendered.get(identity), self.scan.publications.get(identity)
        return clip

    def find(self, key):
        """The short or the compilation of a line of the list."""
        for clips in self.shorts.values():
            for clip in clips:
                if clip.key == key:
                    return clip
        return next((c for c in self.compilations if c.key == key), None)

    @property
    def todo(self):
        """The shorts to render or to publish, in the order of the flights and of their action. They go to YouTube in this order."""
        return [clip for record in sorted(self.station.recordings, key=flown) for clip in self.shorts.get(record.digest, ())
                if not clip.sent]

    def flight(self, digest):
        return next((r for r in self.station.recordings if r.digest == digest), None)

    def busy(self, digest):
        """A clip job reads the files of this flight, so they must not move."""
        return bool(self._running and digest in self._running.digests)

    # Searches, elections and renders

    def advance(self):
        s = self.station
        self._fill_plans()
        if (self._tasks and "render" not in s.working and not s._render_queue
                and not any(r and s.conflict(r) for r in map(self.flight, self._tasks[0].digests))):
            self._start(self._tasks.popleft())
        self._publish_next()

    def _queue(self, job, digests, work, finished, traced=None):
        job.begin("QUEUED")
        self._tasks.append(_Task(job, tuple(digests), work, finished, traced))

    def _start(self, task):
        s, cfg = self.station, self.station.cfg
        observer = s.observe(task.job, task.traced)
        items = {digest: record.media for digest in task.digests if (record := self.flight(digest)) and record.media}
        self._running = task
        task.job.begin("PREPARE")

        def work():
            if missing := len(set(task.digests) - items.keys()):
                raise FpvError(f"The video or the logs of {missing} flight(s) are no longer in the library.")
            return apart.run_apart(task.work, cfg, [items[digest] for digest in task.digests], observer=observer)

        def finished(result, error):
            self._running = None
            task.job.done, task.job.error = True, error_text(error)
            task.finished(result, error)
            s.reload()

        s._submit("render", work, finished)

    def _fill_plans(self):
        """Plan the flights that an earlier version or the command line measured. This takes a moment, once."""
        s = self.station
        if not self._fill or s.working.keys() & {"plans", "render"}:
            return
        self._fill = False
        todo = [(r.media, r.digest) for r in s.recordings
                if r.media and r.status in SEARCHABLE and r.digest not in self._filled and r.digest not in self.scan.plans
                and plans.signals_path(s.cfg, r.digest).is_file()]
        if not todo:
            return
        self._filled.update(digest for _, digest in todo)
        work = partial(apart.run_apart, _plan_measured, s.cfg, todo, observer=Checkpoint(s.check_open))
        s._submit("plans", work, lambda count, error: s.reload() if count else None)

    def can_search(self, record):
        return bool(record and record.media and record.digest and record.status in SEARCHABLE
                    and not self.station.config_error and not (record.search and not record.search.done))

    def search(self, record):
        """Find the shorts of a flight, or show the search again."""
        if not self.can_search(record):
            return
        record.search = Job()

        def finished(plan, error):
            record.trace.prelude = None  # a search that failed can end in the middle of a sync

        self._queue(record.search, [record.digest], _search_flight, finished, record)

    def can_render(self, clip):
        busy = clip.rendering or clip.sending and clip.path  # a clip without a video is rendered before its upload
        return bool(not self.station.config_error and not busy and not clip.sent
                    and all((r := self.flight(cut.flight)) and r.media for cut in clip.cuts))

    def render(self, clips):
        for clip in clips:
            if not self.can_render(clip):
                continue
            clip.render = Job()
            clip.preview = None
            digests = list(dict.fromkeys(cut.flight for cut in clip.cuts))

            def finished(path, error, clip=clip):
                if not error:
                    clip.path = path

            work = partial(_render_clip, clip.kind, clip.owner, clip.number, clip.cuts)
            self._queue(clip.render, digests, work, finished)

    def create_compilation(self, records):
        """Keep a choice of flights, the oldest first. Return the line of the new compilation."""
        cfg = self.station.cfg
        records = sorted(records, key=flown)
        first, last = (Path(r.source_name or r.name).parent.name for r in (records[0], records[-1]))
        base = name = plans.compilation_name(first, last)
        taken = {c.plan.name for c in self.compilations}
        number = 1
        while name in taken:
            number += 1
            name = f"{base}_{number}"
        plan = CompilationPlan(name, tuple(r.digest for r in records))
        try:
            plans.save_compilation(cfg, plan)
        except FpvError as exc:
            self.station.add_event(str(exc))
            return ""
        compilation = Compilation(plan, seconds=plan.seconds)
        self.compilations.insert(0, compilation)
        self.station.reload()
        return compilation.key

    def can_elect(self, compilation):
        return bool(not self.station.config_error and not compilation.electing
                    and not (compilation.clip and (compilation.clip.active or compilation.clip.sent))
                    and all((r := self.flight(digest)) and r.media for digest in compilation.plan.flights))

    def elect(self, compilation):
        """Choose the cuts of a compilation. Flights without measurements are measured first."""
        if not self.can_elect(compilation):
            return
        compilation.election, compilation.trace = Job(), SyncTrace()
        plan = replace(compilation.plan, seconds=compilation.seconds)

        def finished(chosen, error):
            if chosen:
                self._keep_plan(compilation, chosen)

        self._queue(compilation.election, plan.flights, partial(_elect, plan), finished, compilation)

    def can_delete(self, compilation):
        return not (compilation.electing or compilation.clip and compilation.clip.active)

    def delete(self, compilation):
        """Forget a compilation. Its video and the record of its upload stay."""
        if self.can_delete(compilation):
            (plans.compilations_dir(self.station.cfg) / f"{compilation.plan.name}.json").unlink(missing_ok=True)
            self.compilations.remove(compilation)
            self.station.reload()

    def stop(self, job=None):
        """Stop one search, election or render, or all of them."""
        for task in [task for task in self._tasks if job in (None, task.job)]:
            self._tasks.remove(task)
            task.job.done = True
        if self._running and job in (None, self._running.job):
            self._running.job.cancelled.set()

    # Publication

    def obstacle(self, clip):
        """What the pilot must know before a clip can go to YouTube, or nothing."""
        if clip.seconds > clip_publication.MAX_SHORT_SECONDS:
            return f"Too long. A Short has at most {clip_publication.MAX_SHORT_SECONDS // 60} minutes."
        if clip.kind == "sequence" and not self.published_flight(clip):
            return "Publish the full flight first. The title needs its number."
        return self.scan.problem

    def can_publish(self, clip):
        s = self.station
        return bool(s.authorized and not s.config_error and not s.stopping and not self.obstacle(clip)
                    and not clip.sending and not clip.sent and (clip.path or self.can_render(clip) or clip.rendering))

    def published_flight(self, clip):
        """The upload of the full flight of a short. The title of the short needs its number."""
        record = self.flight(clip.cuts[0].flight)
        return record.upload if record else None

    def prepare(self, clip):
        """Work out the title that a clip should get, without YouTube."""
        s, cfg = self.station, self.station.cfg
        if (clip is None or clip.preview is not None or clip.preview_error or clip.status != Status.RENDERED
                or clip.kind == "sequence" and not self.published_flight(clip) or s.config_error
                or s.working.keys() & {"clip-preview", "publish"}):
            return

        def finished(preview, error):
            clip.preview, clip.preview_error = preview, error_text(error)

        s._submit("clip-preview", partial(clip_publication.publish_clip, cfg, clip.path, dry_run=True,
                                          observer=JobObserver()), finished)

    def titles(self, clips):
        """The titles of clips sent in this order. Each one takes the next number of its flight."""
        new = [clip for clip in clips if not clip.publication]
        expected = iter(clip_publication.expected_titles(
            self.station.cfg, [(clip.kind, self.published_flight(clip)) for clip in new], self.scan.publications.values()))
        names = {clip.identity: next(expected) for clip in new}
        return [clip.title or names.get(clip.identity) or clip.publication.title for clip in clips]

    def release_times(self, count, hours):
        """When each clip becomes public: now, or after the releases that YouTube already holds."""
        step = timedelta(hours=hours)
        now = datetime.now(UTC)
        waiting = [at for _, at in self._outbox if at] + [
            at for record in self.scan.publications.values() if (at := record.scheduled)]
        start = max(waiting) + step if waiting else now
        return [None if (at := start + i * step) <= now else at for i in range(count)]

    def publish(self, clips, times=None):
        """Queue publications. The clips without a video are rendered first."""
        clips = [clip for clip in clips if self.can_publish(clip)]
        for clip, at in zip(clips, times or [None] * len(clips)):
            clip.waiting = True
            clip.publish = None
            self._outbox.append((clip, at))
        self.render([clip for clip in clips if not clip.path])

    def _publish_next(self):
        s = self.station
        if not self._outbox or "publish" in s.working or s.batch or not s.authorized or "account" in s.working:
            return
        clip, at = self._outbox[0]
        if clip.rendering:
            return
        self._outbox.popleft()
        clip.waiting = False
        if not clip.path:
            self.stop_publish()
            s.add_event("Publication stopped. A short was not rendered.")
            return
        cfg = s.cfg
        job = clip.publish = Job()
        job.begin("PREPARE")
        observer = s.observe(job)
        self._publishing = clip
        # The pilot confirmed the retry of an interrupted upload. The channel is searched for it first.
        work = partial(clip_publication.publish_clip, cfg, clip.path, title=clip.title, privacy=clip.visibility.lower(),
                       publish_at=at, retry=clip.publication is not None,
                       client_factory=partial(youtube.connect, interactive=False), observer=observer)

        def finished(record, error):
            self._publishing = None
            job.done, job.error = True, error_text(error)
            if error:
                self.stop_publish()
                s._auth_error(error)
            else:
                clip.publication = self.scan.publications[clip.identity] = record
            for other in self._clips.values():
                other.preview, other.preview_error = None, ""  # their numbers may change
            s.reload()

        s._submit("publish", work, finished)

    def stop_publish(self):
        for clip, _ in self._outbox:
            clip.waiting = False
        self._outbox.clear()
        if self._publishing:
            self._publishing.publish.cancelled.set()

    def compilation_label(self, plan):
        """The days of the flights, such as 25 Dec or 25 Dec-27 Dec."""
        names = [flight_label(r.source_name or r.name).strip() if (r := self.flight(digest)) else "?"
                 for digest in (plan.flights[0], plan.flights[-1])]
        first, last = (name.rpartition(" ")[0] or name for name in names)
        return first if first == last else f"{first}-{last}"
