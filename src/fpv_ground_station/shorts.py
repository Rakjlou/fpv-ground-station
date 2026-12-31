"""Make short videos from archived flights: the highlights of one flight, or a compilation of several flights.

The search needs the blackbox logs, so it only works on flight folders. It reads them from videos/, done/ or archive/ and
never changes them or the flight records. The measurements of a flight take minutes, so they are cached next to the clips.

Each clip has a JSON file beside it. For each part of the clip, it names the flight by the SHA-256 of its video, which is
also the name of its record in flights/, and gives the position in the source video. This is the link to the full flight:
YouTube has no API for the related video of a Short, and links in the description of a Short are not clickable.
"""
import glob
import json
import random
import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from .config import Config, parse_aspect
from .console import JobObserver, format_clock
from .errors import FpvError
from . import portrait
from .flightdata import Flight, load_cycles
from .highlights import Analysis, Event, Moment, analyse, find_moments, find_sequences, pick_moments, sequence_clip
from .media import count_video_packets, ffmpeg_error, natural_key, resolve_binaries, run_ffmpeg, video_duration
from .overlay import FPS, OverlayRenderer
from .pipeline import measure_clocks, read_motion, render_tracks, saved_clocks, source_digest
from .render import FrameCut, _run_with_frames, add_soundtrack, cut_pictures
from .signals import SIGNALS_VERSION, load_signals, measure, require_fields, save_signals
from .sources import Source, flight_source, video_extensions
from .soundtrack import pick_excerpt, pick_random
from .state import FlightRecord, SavedSync, _read_sync, load_state, logs_digest, write_text_atomic
from .sync import SYNC_VERSION, ClockModel, SyncError, TrackedPoints, align
from .tracks import Track

MANIFEST_VERSION = 1
HEIGHT = 720   # px, the DVR records 576 lines
CRF = 18       # x264 quality, close to the noise of the analog video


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
    analysis: Analysis
    logs: str
    sync: SavedSync | None
    aligned: tuple[list[Flight], ClockModel, float] | None = None

    def part(self, start: float, end: float, kind: str, score: float, events: Iterable[Event], output_start: float) -> Part:
        return Part(self.digest, self.item.relative, self.youtube_id,
                    round(start, 3), round(end, 3), round(output_start, 3), kind, round(score, 1), list(events))


def shorts_dir(cfg: Config, *, vertical: bool = False) -> Path:
    directory = cfg.output_dir / "shorts"
    return directory / "vertical" if vertical else directory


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
                  observer: JobObserver, *, tracks: list[TrackedPoints] | None = None) -> tuple[list[Flight], ClockModel, float]:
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


def _analyse_flight(cfg: Config, item: Source, records: dict[str, FlightRecord], binaries: tuple[Path, Path],
                    observer: JobObserver, *, vertical: bool) -> _Flight:
    """Measure and rate a flight, or use the measurements of an earlier run."""
    observer.check()
    digest = source_digest(item, observer.check)
    record = records.get(digest)
    sync = record.sync if record is not None else None
    logs = logs_digest(item.logs)
    key = f"{SIGNALS_VERSION}-{SYNC_VERSION}-{logs}"
    cache = shorts_dir(cfg) / "cache" / f"{digest}.npz"
    signals = load_signals(cache, key)
    aligned = None
    if signals is None:
        observer.message(f"{item.relative}: measuring the flight, this takes minutes the first time")
        tracks: list[TrackedPoints] = []
        aligned = _align_flight(cfg, item, digest, logs, sync, binaries, observer, tracks=tracks)
        flights, clock, duration = aligned
        flights = [replace(flight, t=np.asarray(clock.to_video(flight.t))) for flight in flights]
        observer.stage("HIGHLIGHTS")
        signals = measure(binaries[0], item.video, duration, flights, tracks, observer)
        try:
            save_signals(cache, signals, key)
        except OSError as exc:
            raise FpvError(f"Cannot write {cache}: {exc}") from exc
    youtube_id = record.upload.youtube_id if record is not None and record.upload is not None else None
    return _Flight(item, digest, youtube_id, analyse(signals), logs, sync, aligned if vertical else None)


def build_command(ffmpeg: Path, cuts: Sequence[FrameCut], width: int, output: Path) -> list[str]:
    """Join the landscape pictures on the grid used by the soundtrack cuts."""
    command, chains = cut_pictures(ffmpeg, cuts, width, HEIGHT, FPS)
    return [*command, "-filter_complex", ";".join(chains), "-map", "[joined]", "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF),
            "-movflags", "+faststart", "-f", "mp4", str(output)]


def _portrait_telemetry(cfg: Config, flight: _Flight, binaries: tuple[Path, Path],
                        observer: JobObserver) -> portrait.Telemetry | None:
    try:
        aligned = flight.aligned
        if aligned is None:
            aligned = _align_flight(cfg, flight.item, flight.digest, flight.logs, flight.sync, binaries, observer)
    except SyncError as exc:
        # A previous measurement still supplies the cuts. Leave the telemetry blank if its clock cannot be verified.
        observer.message(f"{flight.item.relative}: telemetry unavailable ({exc})")
        return None
    flights, clock, duration = aligned
    sticks = OverlayRenderer(flights, clock, duration, style="osd")
    return portrait.Telemetry(flights, clock, sticks)


def _write_clip(cfg: Config, name: str, kind: str, parts: list[Part], videos: dict[str, Path], binaries: tuple[Path, Path],
                observer: JobObserver, *, tracks: list[Track], rng: random.Random,
                telemetry: dict[str, portrait.Telemetry | None] | None = None) -> Path:
    """Render a clip, verify it, then write its JSON file."""
    vertical = telemetry is not None
    output = shorts_dir(cfg, vertical=vertical) / f"{name}.mp4"
    part_file = output.with_suffix(".mp4.part")
    picture_file = output.with_suffix(".picture.part")
    cuts: list[FrameCut] = []
    exact = []
    frame = 0
    for part in parts:
        first, stop = round(part.start * FPS), round(part.end * FPS)
        video = videos[part.flight]
        if not 0 <= first < stop:
            raise FpvError(f"Invalid frame range for {video}: {first} to {stop}.")
        cuts.append(FrameCut(video, first, stop))
        exact.append(replace(part, start=round(first / FPS, 3), end=round(stop / FPS, 3),
                             output_start=round(frame / FPS, 3)))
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
        part_entries = [asdict(part) for part in exact]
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


def make_shorts(cfg: Config, name: str, *, min_score: float, crashes: bool = False, vertical: bool = False,
                observer: JobObserver = JobObserver()) -> list[Path]:
    """Write one clip for each sequence of a flight that reaches the score. A flight can have none."""
    items = find_flights(cfg, [name])
    if len(items) > 1:
        raise FpvError(f"{name} matches {len(items)} flights. Give one flight.")
    binaries = resolve_binaries(cfg)
    flight = _analyse_flight(cfg, items[0], load_state(cfg.flights_dir).flights, binaries, observer, vertical=vertical)
    found = find_sequences(flight.analysis, crashes=crashes)
    kept = [sequence for sequence in found if sequence.score >= min_score]
    best = f", the best has a score of {max(s.score for s in found):.1f}" if found else ""
    observer.message(f"{items[0].relative}: {len(kept)} of {len(found)} sequence(s) reach a score of {min_score:g}{best}")
    tracks = render_tracks(cfg, observer.message) if kept else []
    rng = random.Random()
    telemetry = {flight.digest: _portrait_telemetry(cfg, flight, binaries, observer)} if vertical and kept else None
    outputs = []
    for number, sequence in enumerate(kept, 1):
        start, end = sequence_clip(flight.analysis, sequence)
        part = flight.part(start, end, sequence.type, sequence.score, sequence.events, 0)
        output = _write_clip(cfg, f"{items[0].output_name}_{number:02d}", "sequence", [part],
                             {flight.digest: items[0].video}, binaries, observer, tracks=tracks, rng=rng, telemetry=telemetry)
        observer.message(f"  {output.name}: {format_clock(round(start))}-{format_clock(round(end))}, score {sequence.score:.1f}, "
                         f"{_describe(sequence.events)}")
        outputs.append(output)
    _remove_old_shorts(shorts_dir(cfg, vertical=vertical), items[0].output_name, len(outputs))
    return outputs


def make_compilation(cfg: Config, names: Iterable[str], *, length: float, min_score: float, name: str | None = None,
                     vertical: bool = False,
                     observer: JobObserver = JobObserver()) -> Path:
    """Write one clip with the best moments of several flights, in the order of the flights."""
    if name is not None and (not name or Path(name).name != name or name in (".", "..")):
        raise FpvError(f"Invalid name {name!r}. Give a file name without a folder.")
    items = find_flights(cfg, names)
    binaries = resolve_binaries(cfg)
    records = load_state(cfg.flights_dir).flights
    flights: list[_Flight] = []
    moments: list[Moment] = []
    for item in items:
        flight = _analyse_flight(cfg, item, records, binaries, observer, vertical=vertical)
        sequences = [sequence for sequence in find_sequences(flight.analysis) if sequence.score >= min_score]
        observer.message(f"{item.relative}: {len(sequences)} sequence(s)")
        for sequence in sequences:
            moments += find_moments(flight.analysis, sequence, len(flights))
        flights.append(flight)
    kept = pick_moments(moments, length)
    if not kept:
        raise FpvError(f"No moment of these flights reaches a score of {min_score:g}.")
    tracks = render_tracks(cfg, observer.message)
    parts: list[Part] = []
    position = 0.0
    for moment in kept:
        parts.append(flights[moment.flight].part(moment.start, moment.end, moment.type, moment.score, moment.events, position))
        position += parts[-1].end - parts[-1].start
    if name is None:
        first, last = (item.folder.name for item in (items[0], items[-1]))
        name = f"compilation_{first}" if first == last else f"compilation_{first}_to_{last}"
    by_digest = {f.digest: f for f in flights}
    telemetry = None
    if vertical:
        telemetry = {digest: _portrait_telemetry(cfg, by_digest[digest], binaries, observer)
                     for digest in dict.fromkeys(part.flight for part in parts)}
    output = _write_clip(cfg, name, "compilation", parts, {key: f.item.video for key, f in by_digest.items()},
                         binaries, observer, tracks=tracks, rng=random.Random(), telemetry=telemetry)
    for part in parts:
        observer.message(f"  {format_clock(round(part.output_start))} {part.source} {format_clock(round(part.start))}-"
                         f"{format_clock(round(part.end))}, {_describe(part.events)}")
    return output
