"""Make short videos from archived flights: the highlights of one flight, or a compilation of several flights.

The search needs the blackbox logs, so it only works on flight folders. It reads them from videos/, done/ or archive/ and
never changes them or the flight records. The measurements of a flight take a while, so they are cached next to the clips.

The search and the render are separate. `plan_flight` and `plan_compilation` choose the cuts (see plans.py), and `render_clip`
makes a video of them. The render of a full flight runs the search with `search_beside_render`, because it already has the
decoded logs, the clock and the optical flow.

Each clip has a JSON file beside it. For each part of the clip, it names the flight by the SHA-256 of its video, which is
also the name of its record in flights/, and gives the position in the source video. This is the link to the full flight:
YouTube has no API for the related video of a Short, and links in the description of a Short are not clickable.
"""
import glob
import json
import random
import re
import subprocess
import threading
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from .config import Config, parse_aspect
from .console import JobObserver, format_clock
from .errors import FpvError
from . import highlights, portrait
from .flightdata import Flight, load_cycles
from .highlights import (Analysis, Event, Moment, analyse, elect_moments, find_moments, find_sequences, join_moments,
                         sequence_clip)
from .media import count_video_packets, ffmpeg_error, natural_key, resolve_binaries, run_ffmpeg, video_duration
from .overlay import FPS, OverlayRenderer
from .pipeline import measure_clocks, read_motion, render_tracks, saved_clocks, source_digest
from .plans import MIN_SCORE, FlightPlan, PlannedCut, compilation_name, load_flight_plans, save_flight_plan, shorts_dir, signals_path
from .render import FrameCut, _run_with_frames, add_soundtrack, cut_pictures
from .signals import SIGNALS_VERSION, Signals, load_signals, measure, require_fields, save_signals
from .sources import Source, flight_source, video_extensions
from .soundtrack import pick_excerpt, pick_random
from .state import FlightRecord, SavedSync, _read_sync, load_state, logs_digest, write_text_atomic
from .sync import SYNC_VERSION, ClockModel, SyncError, TrackedPoints, align
from .sync_trace import CompilationTrace, ElectedFlight, HighlightTrace
from .tracks import Track

MANIFEST_VERSION = 1
HEIGHT = 720   # px, the DVR records 576 lines
CRF = 18       # x264 quality, close to the noise of the analog video
TRACE_STEP = 3  # frames between two samples of the search shown in the ground station

type Aligned = tuple[list[Flight], ClockModel, float]  # the armings, their clock and the length of the video


@dataclass
class Part:
    """A stretch of a flight in a clip."""

    flight: str          # SHA-256 of the source video, the name of its record in flights/
    source: str          # 'folder/video'
    youtube_id: str | None  # the full flight on YouTube, if the record had an upload when the clip was made
    start: float         # seconds in the source video
    end: float
    output_start: float  # seconds in the clip
    type: str
    score: float
    events: list[Event]  # their times are seconds in the source video


@dataclass
class _Flight:
    item: Source
    digest: str
    youtube_id: str | None
    logs: str
    sync: SavedSync | None
    analysis: Analysis | None = None  # only for a search
    aligned: Aligned | None = None

    @property
    def key(self) -> str:
        return signals_key(self.logs)

    def cut(self, start: float, end: float, kind: str, score: float, events: Iterable[Event]) -> PlannedCut:
        return PlannedCut.build(self.digest, start, end, kind, score, events)

    def short(self, sequence: highlights.Sequence) -> PlannedCut:
        return self.cut(*sequence_clip(self.analysis, sequence), sequence.type, sequence.score, sequence.events)



def signals_key(logs: str) -> str:
    """Name what the measurements of a flight depend on, besides its video."""
    return f"{SIGNALS_VERSION}-{SYNC_VERSION}-{logs}"


def find_flights(cfg: Config, names: Iterable[str]) -> list[Source]:
    """Resolve flight folders by path, or by name or pattern in videos/, done/ and archive/. Keep the given order."""
    extensions = video_extensions(cfg)
    items: dict[Path, Source] = {}
    for name in names:
        path = Path(name)
        if path.is_dir():
            found = [path.resolve()]
        else:
            entries = [entry for root in (cfg.videos_dir, cfg.done_dir, cfg.archive_dir) if root.is_dir()
                       for entry in root.iterdir() if entry.is_dir()]
            found = [entry for entry in entries if entry.name == name]
            if not found:
                # A pattern can match folders without logs, such as a complete dump kept by a link. Leave them out.
                found = [entry for entry in entries if fnmatchcase(entry.name, name) and flight_source(entry, extensions)]
            found.sort(key=lambda entry: natural_key(entry.name))
        if not found:
            raise FpvError(f"No flight folder matches {name}.")
        for folder in found:
            item = flight_source(folder, extensions)
            if item is None:
                raise FpvError(f"{folder.name} must hold one video and its blackbox logs.")
            items.setdefault(folder, item)
    return list(items.values())


def _align_flight(cfg: Config, item: Source, digest: str, logs: str, sync: SavedSync | None, binaries: tuple[Path, Path],
                  observer: JobObserver, *, tracks: list[TrackedPoints] | None = None) -> Aligned:
    """Reuse validated clocks from the flight record or the shorts cache. A caller measuring signals also needs motion."""
    ffmpeg, ffprobe = binaries
    observer.check()
    duration = video_duration(ffprobe, item.video)
    observer.stage("DECODE LOGS")
    cycles = load_cycles(item.logs, out=observer.message, observer=observer)
    if tracks is not None:
        require_fields(flight for cycle in cycles for flight in cycle)
    clocks = saved_clocks(sync, logs, cycles)
    cache = shorts_dir(cfg) / "cache" / f"{digest}.sync.json"
    if clocks is None:
        try:
            cached = _read_sync(json.loads(cache.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            cached = None
        clocks = saved_clocks(cached, logs, cycles)
    if clocks is None:
        clocks = measure_clocks(ffmpeg, ffprobe, item.video, duration, cycles, observer, tracks=tracks)
        saved = SavedSync(SYNC_VERSION, logs, [asdict(clock) if clock is not None else None for clock in clocks])
        try:
            write_text_atomic(cache, json.dumps(asdict(saved)) + "\n")
        except OSError as exc:
            observer.message(f"Cannot cache the clock for {item.relative}: {exc}")
    elif tracks is not None:
        read_motion(ffmpeg, ffprobe, item.video, duration, observer, voltage=None, tracks=tracks)
    flights, clock = align(cycles, clocks)
    return flights, clock, duration


def _open_flight(item: Source, records: dict[str, FlightRecord], observer: JobObserver) -> _Flight:
    observer.check()
    digest = source_digest(item, observer.check)
    record = records.get(digest)
    youtube_id = record.upload.youtube_id if record is not None and record.upload is not None else None
    return _Flight(item, digest, youtube_id, logs_digest(item.logs), record.sync if record is not None else None)


def _measure(cfg: Config, flight: _Flight, tracks: list[TrackedPoints], ffmpeg: Path, observer: JobObserver) -> Signals:
    """Measure an aligned flight and cache the result."""
    flights, clock, duration = flight.aligned
    timed = [replace(arming, t=np.asarray(clock.to_video(arming.t))) for arming in flights]
    signals = measure(ffmpeg, flight.item.video, duration, timed, tracks, observer)
    cache = signals_path(cfg, flight.digest)
    try:
        save_signals(cache, signals, flight.key)
    except OSError as exc:
        raise FpvError(f"Cannot write {cache}: {exc}") from exc
    return signals


def _analyse_flight(cfg: Config, item: Source, records: dict[str, FlightRecord], binaries: tuple[Path, Path],
                    observer: JobObserver) -> _Flight:
    """Measure and rate a flight, or use the measurements of an earlier run."""
    flight = _open_flight(item, records, observer)
    signals = load_signals(signals_path(cfg, flight.digest), flight.key)
    if signals is None:
        observer.message(f"{item.relative}: measuring the flight, this takes a while the first time")
        tracks: list[TrackedPoints] = []
        flight.aligned = _align_flight(cfg, item, flight.digest, flight.logs, flight.sync, binaries, observer, tracks=tracks)
        observer.stage("HIGHLIGHTS")
        signals = _measure(cfg, flight, tracks, binaries[0], observer)
    flight.analysis = analyse(signals)
    return flight


def _plan(flight: _Flight, *, min_score: float = MIN_SCORE, crashes: bool = False) -> FlightPlan:
    found = find_sequences(flight.analysis, crashes=crashes)
    shorts = tuple(flight.short(sequence) for sequence in found if sequence.score >= min_score)
    return FlightPlan(flight.key, round(len(flight.analysis.signals) / FPS, 3),
                      max((sequence.score for sequence in found), default=None), shorts)


def _show_search(flight: _Flight, plan: FlightPlan, observer: JobObserver) -> None:
    """Send what the search saw, with the pose of the drone if the flight has a clock."""
    if not observer.wants_sync:
        return
    frames = len(flight.analysis.signals)
    poses = {}
    if flight.aligned is not None:
        flights, clock, _ = flight.aligned
        poses = {name: values[::TRACE_STEP].astype(np.float32) for name, values in
                 zip(("rotation", "offset", "centre"), portrait.volume_poses(flights, clock, frames), strict=True)}
    observer.sync(HighlightTrace(
        plan.seconds, FPS / TRACE_STEP, flight.analysis.interest[::TRACE_STEP].astype(np.float32),
        tuple(flight.analysis.events), tuple(find_sequences(flight.analysis)), plan.shorts, MIN_SCORE, **poses))


def _summary(plan: FlightPlan) -> str:
    best = "" if plan.best is None else f", the best sequence has a score of {plan.best:.1f}"
    return f"{len(plan.shorts)} short(s) with a score of {MIN_SCORE:g} or more{best}"


def plan_flight(cfg: Config, item: Source, observer: JobObserver = JobObserver()) -> FlightPlan:
    """Find the shorts of a flight, show the search and save the plan."""
    binaries = resolve_binaries(cfg)
    flight = _analyse_flight(cfg, item, load_state(cfg.flights_dir).flights, binaries, observer)
    if observer.wants_sync and flight.aligned is None:
        try:
            flight.aligned = _align_flight(cfg, item, flight.digest, flight.logs, flight.sync, binaries, observer)
        except SyncError as exc:
            observer.message(f"{item.relative}: the drone cannot be shown ({exc})")
    plan = _plan(flight)
    save_flight_plan(cfg, flight.digest, plan)
    _show_search(flight, plan, observer)
    observer.message(f"{item.relative}: {_summary(plan)}")
    return plan


def plan_measured_flight(cfg: Config, item: Source, digest: str) -> bool:
    """Save the plan of a flight that an earlier run measured. This takes a fraction of a second."""
    flight = _Flight(item, digest, None, logs_digest(item.logs), None)
    signals = load_signals(signals_path(cfg, digest), flight.key)
    if signals is None:
        return False
    flight.analysis = analyse(signals)
    save_flight_plan(cfg, digest, _plan(flight))
    return True


class _BesideObserver(JobObserver):
    """Follow the search during a render without changing the stage and the progress of that render."""

    def __init__(self, observer: JobObserver):
        self.wants_sync = observer.wants_sync
        self.sync, self.parent = observer.sync, observer
        self.stopped = threading.Event()

    def check(self):
        self.parent.check()
        if self.stopped.is_set():
            raise FpvError("the render stopped")


@contextmanager
def search_beside_render(cfg: Config, item: Source, digest: str, aligned: Aligned, tracks: list[TrackedPoints],
                         binaries: tuple[Path, Path], observer: JobObserver) -> Iterator[None]:
    """Find the shorts of a flight in a thread while the caller renders its frames.

    `tracks` holds the points of an optical flow that just ran, or nothing if the render reused a saved clock.
    The shorts are a bonus: a failure is only reported. Leaving the context waits for the search, which stops with the render.
    """
    beside = _BesideObserver(observer)

    def search() -> str:
        flight = _Flight(item, digest, None, logs_digest(item.logs), None, aligned=aligned)
        signals = load_signals(signals_path(cfg, digest), flight.key)
        if signals is None:
            require_fields(aligned[0])
            if not tracks:
                read_motion(*binaries, item.video, aligned[2], beside, voltage=None, tracks=tracks)
            signals = _measure(cfg, flight, tracks, binaries[0], beside)
        tracks.clear()  # the render that follows takes minutes
        flight.analysis = analyse(signals)
        plan = _plan(flight)
        if plan != load_flight_plans(cfg).get(digest):
            save_flight_plan(cfg, digest, plan)
        _show_search(flight, plan, beside)
        return _summary(plan)

    with ThreadPoolExecutor(1, thread_name_prefix="shorts") as pool:
        found = pool.submit(search)
        try:
            yield
        except BaseException:
            beside.stopped.set()
            raise
        try:
            observer.message(f"  {found.result()}")
        except Exception as exc:  # whatever fails here, the full flight must be saved
            observer.check()
            observer.message(f"  No search for shorts: {exc}")


def build_command(ffmpeg: Path, cuts: Sequence[FrameCut], width: int, output: Path) -> list[str]:
    """Join the landscape pictures on the grid used by the soundtrack cuts."""
    command, chains = cut_pictures(ffmpeg, cuts, width, HEIGHT, FPS)
    return [*command, "-filter_complex", ";".join(chains), "-map", "[joined]", "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF),
            "-movflags", "+faststart", "-f", "mp4", str(output)]


def _portrait_telemetry(cfg: Config, flight: _Flight, binaries: tuple[Path, Path],
                        observer: JobObserver) -> portrait.Telemetry | None:
    try:
        if flight.aligned is None:
            flight.aligned = _align_flight(cfg, flight.item, flight.digest, flight.logs, flight.sync, binaries, observer)
    except SyncError as exc:
        # A previous measurement still supplies the cuts. Leave the telemetry blank if its clock cannot be verified.
        observer.message(f"{flight.item.relative}: telemetry unavailable ({exc})")
        return None
    flights, clock, duration = flight.aligned
    sticks = OverlayRenderer(flights, clock, duration, style="osd")
    return portrait.Telemetry(flights, clock, sticks)


def _render_clip(cfg: Config, name: str, kind: str, planned: Sequence[PlannedCut], flights: dict[str, _Flight],
                 binaries: tuple[Path, Path], observer: JobObserver, *, vertical: bool, tracks: list[Track],
                 rng: random.Random) -> Path:
    """Render a clip, verify it, then write its JSON file."""
    telemetry = {digest: _portrait_telemetry(cfg, flights[digest], binaries, observer)
                 for digest in dict.fromkeys(cut.flight for cut in planned)} if vertical else None
    output = shorts_dir(cfg, vertical=vertical) / f"{name}.mp4"
    part_file = output.with_suffix(".mp4.part")
    picture_file = output.with_suffix(".picture.part")
    cuts: list[FrameCut] = []
    parts = []
    frame = 0
    for cut in planned:
        flight = flights[cut.flight]
        _, first, stop = cut.frames
        if not 0 <= first < stop:
            raise FpvError(f"Invalid frame range for {flight.item.video}: {first} to {stop}.")
        cuts.append(FrameCut(flight.item.video, first, stop))
        parts.append(Part(cut.flight, flight.item.relative, flight.youtube_id, cut.start, cut.end, round(frame / FPS, 3),
                          cut.type, cut.score, list(cut.events)))
        frame += stop - first
    duration = frame / FPS
    ffmpeg, ffprobe = binaries
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if telemetry is not None:
            portrait_cuts = [portrait.Cut(cut.video, cut.start, cut.end, telemetry[part.flight])
                             for cut, part in zip(cuts, parts, strict=True)]
            observer.stage("FRAMES")
            layers = portrait.PortraitFrames(portrait_cuts)
            _run_with_frames(portrait.build_command(ffmpeg, portrait_cuts, picture_file, CRF), cuts[0].video, layers, observer)
        else:
            width = round(HEIGHT * parse_aspect(cfg.aspect) / 2) * 2
            observer.stage("CLIP")
            run_ffmpeg(build_command(ffmpeg, cuts, width, picture_file), duration, observer)
        frames = count_video_packets(ffprobe, picture_file)
        if frames != frame:
            raise FpvError(f"Got {frames} frame(s) in {output.name}, expected {frame}.")
        observer.check()
        observer.stage("SOUNDTRACK")
        part_entries = [asdict(part) for part in parts]
        if kind == "compilation":
            pieces = []
            previous = None
            for cut, entry in zip(cuts, part_entries, strict=True):
                length = (cut.end - cut.start) / FPS
                chosen = pick_excerpt(tracks, length, cfg.crossfade_seconds, rng, previous)
                previous = entry["track"] = chosen[0].file
                pieces.append((chosen, length))
            selected = [chosen[0] for chosen, _ in pieces]
        else:
            selected = pick_random(tracks, duration, cfg.crossfade_seconds, rng)
            pieces = [(selected, duration)]
        add_soundtrack(ffmpeg, ffprobe, picture_file, pieces, cfg, part_file, observer)
        if count_video_packets(ffprobe, part_file) != frames:
            raise FpvError(f"The frame count changed while adding the soundtrack to {output.name}.")
        part_file.replace(output)
        manifest = {"version": MANIFEST_VERSION, "kind": kind, "file": output.name, "duration": round(duration, 3),
                    "parts": part_entries, "tracks": [asdict(track) for track in selected]}
        write_text_atomic(output.with_suffix(".json"), json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    except subprocess.CalledProcessError as exc:
        raise ffmpeg_error(cuts[0].video, exc) from exc
    except OSError as exc:
        raise FpvError(f"Cannot write {output}: {exc}") from exc
    finally:
        picture_file.unlink(missing_ok=True)
        part_file.unlink(missing_ok=True)
    return output


def _describe(events: Iterable[Event]) -> str:
    return ", ".join(dict.fromkeys(event.type for event in events)) or "free_flight"


def _remove_old_shorts(directory: Path, name: str, count: int) -> None:
    """Delete the clips that an earlier run made beyond the current count, for example with a lower threshold."""
    for manifest in directory.glob(f"{glob.escape(name)}_*.json"):
        number = re.fullmatch(re.escape(name) + r"_(\d{2,})", manifest.stem)
        if number and int(number[1]) > count:
            manifest.with_suffix(".mp4").unlink(missing_ok=True)
            manifest.unlink()


def short_name(item: Source, number: int) -> str:
    return f"{item.output_name}_{number:02d}"


def render_clip(cfg: Config, name: str, kind: str, cuts: Sequence[PlannedCut], items: Iterable[Source],
                observer: JobObserver = JobObserver()) -> Path:
    """Render the portrait clip of a plan. `items` are the flights that its cuts come from."""
    binaries = resolve_binaries(cfg)
    records = load_state(cfg.flights_dir).flights
    flights = {flight.digest: flight for flight in (_open_flight(item, records, observer) for item in items)}
    if missing := {cut.flight for cut in cuts} - flights.keys():
        raise FpvError(f"{len(missing)} video(s) of this clip changed since its cuts were chosen. Search the flight again.")
    return _render_clip(cfg, name, kind, cuts, flights, binaries, observer, vertical=True,
                        tracks=render_tracks(cfg, observer.message), rng=random.Random())


def make_shorts(cfg: Config, name: str, *, min_score: float, crashes: bool = False, vertical: bool = False,
                observer: JobObserver = JobObserver()) -> list[Path]:
    """Write one clip for each sequence of a flight that reaches the score. A flight can have none."""
    items = find_flights(cfg, [name])
    if len(items) > 1:
        raise FpvError(f"{name} matches {len(items)} flights. Give one flight.")
    binaries = resolve_binaries(cfg)
    flight = _analyse_flight(cfg, items[0], load_state(cfg.flights_dir).flights, binaries, observer)
    plan = _plan(flight, min_score=min_score, crashes=crashes)
    best = f", the best has a score of {plan.best:.1f}" if plan.best is not None else ""
    observer.message(f"{items[0].relative}: {len(plan.shorts)} sequence(s) reach a score of {min_score:g}{best}")
    tracks = render_tracks(cfg, observer.message) if plan.shorts else []
    rng = random.Random()
    outputs = []
    for number, cut in enumerate(plan.shorts, 1):
        output = _render_clip(cfg, short_name(items[0], number), "sequence", [cut], {flight.digest: flight}, binaries,
                              observer, vertical=vertical, tracks=tracks, rng=rng)
        observer.message(f"  {output.name}: {format_clock(round(cut.start))}-{format_clock(round(cut.end))}, "
                         f"score {cut.score:.1f}, {_describe(cut.events)}")
        outputs.append(output)
    _remove_old_shorts(shorts_dir(cfg, vertical=vertical), items[0].output_name, len(outputs))
    return outputs


def _choose_cuts(flights: list[_Flight], *, length: float, min_score: float, observer: JobObserver) -> list[PlannedCut]:
    """Elect the best moments of several flights and show the election."""
    pools: list[list[Moment]] = []
    sequences = []
    for i, flight in enumerate(flights):
        good = [sequence for sequence in find_sequences(flight.analysis) if sequence.score >= min_score]
        observer.message(f"{flight.item.relative}: {len(good)} sequence(s)")
        sequences.append(good)
        pools.append([moment for sequence in good for moment in find_moments(flight.analysis, sequence, i)])
    elected = elect_moments([moment for pool in pools for moment in pool], length)
    if not elected:
        raise FpvError(f"No moment of these flights reaches a score of {min_score:g}.")
    kept = [(moment.flight, flights[moment.flight].cut(moment.start, moment.end, moment.type, moment.score, moment.events))
            for moment in join_moments(elected)]
    if observer.wants_sync:
        rank = {id(moment): i for i, moment in enumerate(elected, 1)}
        observer.sync(CompilationTrace(tuple(
            ElectedFlight(
                flight.item.relative, len(flight.analysis.signals) / FPS,
                flight.analysis.interest[::TRACE_STEP].astype(np.float32),
                tuple(map(flight.short, good)),
                tuple(pool), tuple(rank.get(id(moment), 0) for moment in pool),
                tuple(cut for index, cut in kept if index == i))
            for i, (flight, good, pool) in enumerate(zip(flights, sequences, pools, strict=True))
        ), sum(cut.seconds for _, cut in kept)))
    return [cut for _, cut in kept]


def _analyse_flights(cfg: Config, items: Iterable[Source], binaries: tuple[Path, Path], observer: JobObserver,
                     *, keep_logs: bool) -> list[_Flight]:
    """Rate several flights. Their decoded logs take a lot of memory, so keep them only for the portrait telemetry."""
    records = load_state(cfg.flights_dir).flights
    flights = []
    for item in items:
        flight = _analyse_flight(cfg, item, records, binaries, observer)
        if not keep_logs:
            flight.aligned = None
        flights.append(flight)
    return flights


def plan_compilation(cfg: Config, items: Iterable[Source], *, length: float,
                     observer: JobObserver = JobObserver()) -> tuple[PlannedCut, ...]:
    """Choose the cuts of a compilation, in the order of the flights."""
    flights = _analyse_flights(cfg, items, resolve_binaries(cfg), observer, keep_logs=False)
    return tuple(_choose_cuts(flights, length=length, min_score=MIN_SCORE, observer=observer))


def make_compilation(cfg: Config, names: Iterable[str], *, length: float, min_score: float, name: str | None = None,
                     vertical: bool = False,
                     observer: JobObserver = JobObserver()) -> Path:
    """Write one clip with the best moments of several flights, in the order of the flights."""
    if name is not None and (not name or Path(name).name != name or name in (".", "..")):
        raise FpvError(f"Invalid name {name!r}. Give a file name without a folder.")
    items = find_flights(cfg, names)
    binaries = resolve_binaries(cfg)
    flights = _analyse_flights(cfg, items, binaries, observer, keep_logs=vertical)
    cuts = _choose_cuts(flights, length=length, min_score=min_score, observer=observer)
    if name is None:
        name = compilation_name(items[0].folder.name, items[-1].folder.name)
    by_digest = {flight.digest: flight for flight in flights}
    output = _render_clip(cfg, name, "compilation", cuts, by_digest, binaries, observer, vertical=vertical,
                          tracks=render_tracks(cfg, observer.message), rng=random.Random())
    position = 0.0
    for cut in cuts:
        observer.message(f"  {format_clock(round(position))} {by_digest[cut.flight].item.relative} "
                         f"{format_clock(round(cut.start))}-{format_clock(round(cut.end))}, {_describe(cut.events)}")
        position += cut.seconds
    return output
