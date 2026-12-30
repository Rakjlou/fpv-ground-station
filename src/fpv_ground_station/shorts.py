"""Make short videos from archived flights: the highlights of one flight, or a compilation of several flights.

The search needs the blackbox logs, so it only works on flight folders. It reads them from videos/, done/ or archive/ and
never changes them or the flight records. The measurements of a flight take minutes, so they are cached next to the clips.

Each clip has a JSON file beside it. For each part of the clip, it names the flight by the SHA-256 of its video, which is
also the name of its record in flights/, and gives the position in the source video. This is the link to the full flight:
YouTube has no API for the related video of a Short, and links in the description of a Short are not clickable.
"""
import glob
import json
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
from .flightdata import load_cycles
from .highlights import Analysis, Event, Moment, analyse, find_moments, find_sequences, pick_moments, sequence_clip
from .media import count_video_packets, ffmpeg_error, natural_key, resolve_binaries, run_ffmpeg, video_duration
from .overlay import FPS
from .pipeline import measure_clocks, read_motion, saved_clocks, source_digest
from .signals import SIGNALS_VERSION, load_signals, measure, require_fields, save_signals
from .sources import Source, flight_source, video_extensions
from .state import FlightRecord, load_state, logs_digest, write_text_atomic
from .sync import SYNC_VERSION, TrackedPoints, align

MANIFEST_VERSION = 1
HEIGHT = 720   # px, the DVR records 576 lines
CRF = 18       # x264 quality, close to the noise of the analog video
MAX_FRAME_ERROR = 2  # frames that rounding can add or remove in each part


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

    def part(self, start: float, end: float, kind: str, score: float, events: Iterable[Event], output_start: float) -> Part:
        return Part(self.digest, self.item.relative, self.youtube_id,
                    round(start, 3), round(end, 3), round(output_start, 3), kind, round(score, 1), list(events))


def shorts_dir(cfg: Config) -> Path:
    return cfg.output_dir / "shorts"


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


def _analyse_flight(cfg: Config, item: Source, records: dict[str, FlightRecord], binaries: tuple[Path, Path],
                    observer: JobObserver) -> _Flight:
    """Measure and rate a flight, or use the measurements of an earlier run."""
    observer.check()
    digest = source_digest(item, observer.check)
    record = records.get(digest)
    logs = logs_digest(item.logs)
    key = f"{SIGNALS_VERSION}-{SYNC_VERSION}-{logs}"
    cache = shorts_dir(cfg) / "cache" / f"{digest}.npz"
    signals = load_signals(cache, key)
    if signals is None:
        ffmpeg, ffprobe = binaries
        observer.message(f"{item.relative}: measuring the flight, this takes minutes the first time")
        duration = video_duration(ffprobe, item.video)
        observer.stage("DECODE LOGS")
        cycles = load_cycles(item.logs, out=observer.message, observer=observer)
        require_fields(flight for cycle in cycles for flight in cycle)
        tracks: list[TrackedPoints] = []
        clocks = saved_clocks(record.sync if record is not None else None, logs, cycles)
        if clocks is None:
            clocks = measure_clocks(ffmpeg, ffprobe, item.video, duration, cycles, observer, tracks=tracks)
        else:
            read_motion(ffmpeg, ffprobe, item.video, duration, observer, voltage=None, tracks=tracks)
        flights, clock = align(cycles, clocks)
        flights = [replace(flight, t=np.asarray(clock.to_video(flight.t))) for flight in flights]
        observer.stage("HIGHLIGHTS")
        signals = measure(ffmpeg, item.video, duration, flights, tracks, observer)
        try:
            save_signals(cache, signals, key)
        except OSError as exc:
            raise FpvError(f"Cannot write {cache}: {exc}") from exc
    youtube_id = record.upload.youtube_id if record is not None and record.upload is not None else None
    return _Flight(item, digest, youtube_id, analyse(signals))


def build_command(ffmpeg: Path, cuts: Sequence[tuple[Path, float, float]], width: int, output: Path) -> list[str]:
    """Join the cuts (video, start, end) into one silent H.264 video."""
    command = [str(ffmpeg), "-nostdin", "-y", "-v", "error"]
    for video, start, end in cuts:
        # MJPEG has only key frames, so a seek before the input is exact and fast.
        command += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video)]
    chains = [f"[{i}:v:0]fps={FPS},scale={width}:{HEIGHT},setsar=1,format=yuv420p[v{i}]" for i in range(len(cuts))]
    joined = "".join(f"[v{i}]" for i in range(len(cuts)))
    graph = ";".join([*chains, f"{joined}concat=n={len(cuts)}:v=1:a=0[out]"])
    return [*command, "-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF),
            "-movflags", "+faststart", "-f", "mp4", str(output)]


def _write_clip(cfg: Config, name: str, kind: str, parts: list[Part], videos: dict[str, Path], binaries: tuple[Path, Path],
                observer: JobObserver) -> Path:
    """Render a clip, verify it, then write its JSON file."""
    output = shorts_dir(cfg) / f"{name}.mp4"
    part_file = output.with_suffix(".mp4.part")
    duration = sum(part.end - part.start for part in parts)
    width = round(HEIGHT * parse_aspect(cfg.aspect) / 2) * 2
    cuts = [(videos[part.flight], part.start, part.end) for part in parts]
    ffmpeg, ffprobe = binaries
    observer.stage("CLIP")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        run_ffmpeg(build_command(ffmpeg, cuts, width, part_file), duration, observer)
        frames = count_video_packets(ffprobe, part_file)
        if abs(frames - duration * FPS) > MAX_FRAME_ERROR * len(parts):
            raise FpvError(f"Got {frames} frame(s) in {output.name}, expected about {duration * FPS:.0f}.")
        part_file.replace(output)
        manifest = {"version": MANIFEST_VERSION, "kind": kind, "file": output.name, "duration": round(duration, 3),
                    "parts": [asdict(part) for part in parts]}
        write_text_atomic(output.with_suffix(".json"), json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    except subprocess.CalledProcessError as exc:
        raise ffmpeg_error(cuts[0][0], exc) from exc
    except OSError as exc:
        raise FpvError(f"Cannot write {output}: {exc}") from exc
    finally:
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


def make_shorts(cfg: Config, name: str, *, min_score: float, crashes: bool = False,
                observer: JobObserver = JobObserver()) -> list[Path]:
    """Write one clip for each sequence of a flight that reaches the score. A flight can have none."""
    items = find_flights(cfg, [name])
    if len(items) > 1:
        raise FpvError(f"{name} matches {len(items)} flights. Give one flight.")
    binaries = resolve_binaries(cfg)
    flight = _analyse_flight(cfg, items[0], load_state(cfg.flights_dir).flights, binaries, observer)
    found = find_sequences(flight.analysis, crashes=crashes)
    kept = [sequence for sequence in found if sequence.score >= min_score]
    best = f", the best has a score of {max(s.score for s in found):.1f}" if found else ""
    observer.message(f"{items[0].relative}: {len(kept)} of {len(found)} sequence(s) reach a score of {min_score:g}{best}")
    outputs = []
    for number, sequence in enumerate(kept, 1):
        start, end = sequence_clip(flight.analysis, sequence)
        part = flight.part(start, end, sequence.type, sequence.score, sequence.events, 0)
        output = _write_clip(cfg, f"{items[0].output_name}_{number:02d}", "sequence", [part],
                             {flight.digest: items[0].video}, binaries, observer)
        observer.message(f"  {output.name}: {format_clock(round(start))}-{format_clock(round(end))}, score {sequence.score:.1f}, "
                         f"{_describe(sequence.events)}")
        outputs.append(output)
    _remove_old_shorts(shorts_dir(cfg), items[0].output_name, len(outputs))
    return outputs


def make_compilation(cfg: Config, names: Iterable[str], *, length: float, min_score: float, name: str | None = None,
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
        flight = _analyse_flight(cfg, item, records, binaries, observer)
        sequences = [sequence for sequence in find_sequences(flight.analysis) if sequence.score >= min_score]
        observer.message(f"{item.relative}: {len(sequences)} sequence(s)")
        for sequence in sequences:
            moments += find_moments(flight.analysis, sequence, len(flights))
        flights.append(flight)
    kept = pick_moments(moments, length)
    if not kept:
        raise FpvError(f"No moment of these flights reaches a score of {min_score:g}.")
    parts: list[Part] = []
    position = 0.0
    for moment in kept:
        parts.append(flights[moment.flight].part(moment.start, moment.end, moment.type, moment.score, moment.events, position))
        position += parts[-1].end - parts[-1].start
    if name is None:
        first, last = (item.folder.name for item in (items[0], items[-1]))
        name = f"compilation_{first}" if first == last else f"compilation_{first}_to_{last}"
    output = _write_clip(cfg, name, "compilation", parts, {f.digest: f.item.video for f in flights}, binaries, observer)
    for part in parts:
        observer.message(f"  {format_clock(round(part.output_start))} {part.source} {format_clock(round(part.start))}-"
                         f"{format_clock(round(part.end))}, {_describe(part.events)}")
    return output
