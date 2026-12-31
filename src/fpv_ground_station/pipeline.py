"""Render flights for reuse and save each YouTube step before moving the original media."""

import random
import shutil
import stat
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from . import youtube
from .config import Config, parse_title_number, render_chapter_title, render_description, render_title, validate_metadata
from .console import ConsoleObserver, JobObserver, format_clock
from .damage import Crash, Shock
from .errors import FpvError
from .media import is_hidden, resolve_binaries, video_duration
from .render import render_path, render_video
from .soundtrack import pick
from .sources import Source, discover, output_name, resolve_entry, scan
from .state import (
    FlightRecord, RenderTrack, SavedRender, SavedSync, State, Upload, file_sha256, load_state, logs_digest, render_settings,
)
from .tracks import Track, load_tracks, validate_tracks


class SourceState(StrEnum):
    NOT_RENDERED = "not rendered"
    RENDERED = "rendered"
    UPLOAD_PENDING = "upload pending"
    ARCHIVE_PENDING = "archive pending"


@dataclass(frozen=True)
class SourceStatus:
    status: SourceState
    upload: Upload | None = None
    render: SavedRender | None = None


def _shown_logs(item: Source, overlay_style: str) -> list[Path]:
    return item.logs if overlay_style != "off" else []


def _shown_crashes(flight: FlightRecord, item: Source, overlay_style: str) -> list[Crash]:
    return flight.crashes if item.logs and overlay_style == "osd" else []


def _reusable_render(cfg: Config, flight: FlightRecord | None, item: Source) -> SavedRender | None:
    """Return the saved render while its MOV is in place and the blackbox logs and crashes that it shows are the same."""
    saved = flight.render if flight is not None else None
    if saved is None:
        return None
    try:
        info = render_path(cfg, item.output_name).stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_size != saved.size:
        return None
    style = saved.settings["overlay_style"]
    if saved.crashes != _shown_crashes(flight, item, style):
        return None
    # A link can give other logs to the same video.
    return saved if saved.logs == logs_digest(_shown_logs(item, style)) else None


def source_status(cfg: Config, state: State, item: Source, digest: str) -> SourceStatus:
    """Report the saved state of a source independently of the current render settings."""
    flight = state.flights.get(digest)
    if flight is not None and flight.upload is not None:
        status = SourceState.ARCHIVE_PENDING if flight.upload.pending is None else SourceState.UPLOAD_PENDING
        return SourceStatus(status, upload=flight.upload, render=flight.render)
    saved = _reusable_render(cfg, flight, item)
    return SourceStatus(SourceState.NOT_RENDERED if saved is None else SourceState.RENDERED, render=saved)


@dataclass
class PublishPreview:
    index: int
    title: str
    description: str
    flight_seconds: float | None = None  # total of the playlist with this flight


class StalePublishPreview(FpvError):
    """The playlist or local state advanced after the preview was made."""


def _free_destination(directory: Path, name: str) -> Path:
    destination = directory / name
    stem, suffix = Path(name).stem, Path(name).suffix
    number = 1
    while destination.exists() or destination.is_symlink():
        destination = directory / f"{stem} ({number}){suffix}"
        number += 1
    return destination


def thumbnail_path(rendered: Path) -> Path:
    return rendered.with_suffix(".jpg")


def _move_into(path: Path, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    shutil.move(path, _free_destination(directory, path.name))


def _finish_video(item: Source, done_dir: Path, rendered: Path | None = None) -> None:
    """Move the processed source into done/, whether it is a single video or an entire flight folder."""
    source, folder = item.video, item.folder
    try:
        done_dir.mkdir(parents=True, exist_ok=True)
        if folder is not None and item.logs:
            _move_into(folder, done_dir)
        elif folder is not None:
            target = done_dir / folder.name
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(source, _free_destination(target, source.name))
            # Finder leaves .DS_Store behind: hidden metadata alone must not keep an emptied folder in videos/.
            leftovers = list(folder.iterdir())
            if all(is_hidden(path) and path.is_file() for path in leftovers):
                for path in leftovers:
                    path.unlink()
                folder.rmdir()
        else:
            shutil.move(source, _free_destination(done_dir, source.name))
    except OSError as exc:
        raise FpvError(f"Cannot move {folder or source} to {done_dir}: {exc}") from exc

    if rendered is not None:
        for path in (rendered, thumbnail_path(rendered)):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                raise FpvError(f"Cannot delete output file {path}: {exc}") from exc


def archive_recording(cfg: Config, item: Source | Path) -> None:
    """Set aside a source or an unusable folder that will never be published.

    It goes to archive/, not done/: done/ holds what was published. A render left in output/ is deleted.
    """
    if isinstance(item, Source):
        _finish_video(item, cfg.archive_dir, render_path(cfg, item.output_name))
        return
    try:
        _move_into(item, cfg.archive_dir)
    except OSError as exc:
        raise FpvError(f"Cannot move {item} to {cfg.archive_dir}: {exc}") from exc


def archive(cfg: Config, names: Iterable[str | Path]) -> list[Path]:
    """Archive videos or folders of videos_dir by name or path. Check them all before moving any."""
    result = scan(cfg)
    state = load_state(cfg.flights_dir)
    folders = [*result.needs_link, *(path for path in result.errors if path != cfg.videos_dir)]
    entries: dict[Path, list[Source | Path]] = {folder.resolve(): [folder] for folder in folders}
    for source in result.sources:
        entries.setdefault(source.video.resolve(), []).append(source)
        if source.folder is not None:
            entries.setdefault(source.folder.resolve(), []).append(source)
    targets: dict[Path, Source | Path] = {}
    for name in names:
        found = entries.get(resolve_entry(cfg, name))
        if not found:
            raise FpvError(f"{name} is not a video or a folder of videos in {cfg.videos_dir}.")
        for item in found:
            # Hashing a DVR video takes seconds: skip it when no upload could match.
            if isinstance(item, Source) and state.uploads and source_digest(item) in state.uploads:
                raise FpvError(f"{item.relative} has an upload. Run publish to finish it instead.")
            targets[item.video if isinstance(item, Source) else item] = item
    for item in targets.values():
        archive_recording(cfg, item)
    return list(targets)


def read_motion(ffmpeg: Path, ffprobe: Path, video: Path, duration: float, observer: JobObserver, *,
                voltage, tracks: list | None = None) -> tuple:
    """Return the frame times and the optical flow of the whole video. See sync.compute_flow for the options."""
    from .overlay import FPS
    from .sync import compute_flow, video_frame_times

    observer.stage("FRAME TIMES")
    pts = video_frame_times(ffprobe, video, observer, duration=duration)
    missing = round(duration * FPS) - len(pts)
    observer.message(f"    {len(pts)} frame(s) present" + (f" ({missing} missing)" if missing > 0 else ""))
    observer.stage("OPTICAL FLOW")
    return pts, compute_flow(ffmpeg, video, pts, observer, voltage=voltage, tracks=tracks)


def measure_clocks(ffmpeg: Path, ffprobe: Path, video: Path, duration: float, cycles: list, observer: JobObserver,
                   *, tracks: list | None = None) -> list:
    """Read the motion and the voltage of the whole video, then synchronize it with the logs."""
    from .osd_voltage import VoltageReader
    from .sync import find_clocks

    observer.message("  Synchronizing video with blackbox logs")
    reader = VoltageReader()
    pts, flow = read_motion(ffmpeg, ffprobe, video, duration, observer, voltage=reader, tracks=tracks)
    voltage = reader.readings()
    observer.message("    Battery voltage not found on the OSD" if voltage is None else
                     f"    Battery voltage read on {len(voltage.times) / len(pts) * 100:.0f}% of the frames")

    observer.stage("SYNC LOCK")
    return find_clocks(flow, cycles, observer, voltage=voltage)


def saved_clocks(sync: SavedSync | None, logs: str, cycles: list) -> list | None:
    """Return the clocks found by an earlier render, unless the logs or the sync have changed since."""
    from .sync import SYNC_VERSION, ClockModel

    if sync is None or (sync.version, sync.logs, len(sync.clocks)) != (SYNC_VERSION, logs, len(cycles)):
        return None
    return [clock and ClockModel(**clock) for clock in sync.clocks]


def flight_shocks(item: Source, duration: float, sync: SavedSync | None) -> list[Shock]:
    """Return the shocks of a synchronized flight, where the pilot may have crashed."""
    from .damage import find_shocks
    from .flightdata import load_cycles
    from .sync import align

    cycles = load_cycles(item.logs, out=lambda _: None)
    clocks = saved_clocks(sync, logs_digest(item.logs), cycles)
    if clocks is None:
        raise FpvError("Render this flight once to synchronize it, then describe its crashes.")
    return find_shocks(*align(cycles, clocks), duration)


def _clocks(
    item: Source, digest: str, duration: float, cycles: list, *,
    state: State, binaries: tuple[Path, Path], resync: bool, observer: JobObserver, tracks: list,
) -> list:
    """Return the clock of each power cycle, saved by an earlier render of the same logs or found now.

    A new sync adds the points of its optical flow to `tracks`, for the search for shorts.
    """
    from .sync import SYNC_VERSION

    logs = logs_digest(item.logs)
    if not resync and (saved := saved_clocks(state.flights[digest].sync, logs, cycles)) is not None:
        observer.message("  Already synchronized, using the saved clock")
        return saved
    clocks = measure_clocks(*binaries, item.video, duration, cycles, observer, tracks=tracks)
    # Save the clock now: a render stopped or failed later must not cost the analysis again.
    state.update(digest, sync=SavedSync(SYNC_VERSION, logs, [clock and asdict(clock) for clock in clocks]))
    return clocks


def _prepare_overlay(
    cfg: Config, item: Source, digest: str, duration: float, *,
    state: State, binaries: tuple[Path, Path], resync: bool, crashes: list[Crash], observer: JobObserver,
):
    """Synchronize the blackbox logs, find idle footage to cut, and prepare panels and chapters.

    Also return the search for shorts, a context in which to render the frames.
    """
    # Defer importing NumPy, OpenCV, and Pillow until processing a flight folder
    from .chapters import build_chapters, format_chapters
    from .flightdata import load_cycles
    from .overlay import FPS, OverlayRenderer, frame_count
    from .shorts import search_beside_render
    from .sync import align
    from .trim import build_timeline

    observer.check()
    observer.stage("DECODE LOGS")
    observer.message(f"  {len(item.logs)} blackbox log file(s)")
    cycles = load_cycles(item.logs, out=observer.message, observer=observer)
    armed = sum(flight.duration for cycle in cycles for flight in cycle)
    observer.message(f"    {sum(map(len, cycles))} flight(s), {armed:.0f} s armed")

    observer.check()
    tracks: list = []
    clocks = _clocks(item, digest, duration, cycles, state=state, binaries=binaries, resync=resync, observer=observer,
                     tracks=tracks)
    flights, clock = align(cycles, clocks)

    timeline = None
    if cfg.trim_idle:
        observer.stage("TRIM")
        plan = build_timeline(flights, clock, frame_count(duration), FPS, crashes)
        if plan is None:
            observer.message("    Warning: no flight detected, keeping the whole video")
        elif plan.has_cuts:
            timeline = plan
            clock_at = lambda frames: format_clock(round(frames / FPS))  # noqa: E731
            ranges = ", ".join(f"{clock_at(a)}-{clock_at(b)}" for a, b in plan.cuts)
            observer.message(f"    Trimmed {clock_at(plan.n_source - plan.n_output)} of {clock_at(plan.n_source)}: {ranges}")
        else:
            observer.message("    No idle phase to trim")

    observer.stage("PANELS")
    renderer = OverlayRenderer(flights, clock, duration, style=cfg.overlay_style, timeline=timeline, crashes=crashes)
    covered = renderer.covered_frames() / max(1, renderer.n_source)
    observer.message(f"    Flight data covers {covered * 100:.0f}% of the video")
    chapters = build_chapters(
        flights, clock, duration, cfg.chapter_intro, lambda k: render_chapter_title(cfg, k), timeline=timeline,
    )
    observer.message(f"  {len(chapters)} chapter(s)" if chapters else
                     "  No chapters (YouTube requires three or more, each at least 10 s long)")
    search = search_beside_render(cfg, item, digest, (flights, clock, duration), tracks, binaries, observer)
    return renderer, format_chapters(chapters), search


def next_index(cfg: Config, state: State, playlist: Iterable[youtube.PlaylistVideo]) -> int:
    """Use the playlist as the shared source of truth for flight numbers across computers.

    Local records count because videos with pending playlist additions are absent from the playlist.
    """
    playlist_numbers = (
        number for video in playlist if (number := parse_title_number(cfg, video.title)) is not None
    )
    taken = (upload.index for upload in state.uploads.values())
    return max([cfg.start_index - 1, *taken, *playlist_numbers]) + 1


def source_digest(item: Source, check_cancelled: Callable[[], None] = lambda: None) -> str:
    try:
        return file_sha256(item.video, check_cancelled=check_cancelled)
    except OSError as exc:
        raise FpvError(f"Cannot read video {item.video}: {exc}") from exc


def render_tracks(cfg: Config, out: Callable[[str], None]) -> list[Track]:
    warnings: list[str] = []
    try:
        return validate_tracks(cfg, load_tracks(cfg), warnings=warnings)
    finally:
        for warning in warnings:
            out(f"Warning: {warning}")


def _sources(cfg: Config, out: Callable[[str], None]) -> list[Source]:
    sources, notes = discover(cfg)
    for note in notes:
        out(f"Note: {note}")
    if not sources:
        out(f"No videos to process in {cfg.videos_dir}.")
    return sources


def _flight_text(
    cfg: Config, index: int, saved: SavedRender, flight_seconds: float | None = None,
) -> tuple[str, str]:
    return render_title(cfg, index), render_description(cfg, index, saved.tracks, saved.chapters, flight_seconds)


def total_flight_seconds(saved: SavedRender, playlist: Iterable[youtube.PlaylistVideo], state: State) -> float:
    """Add the duration of a new flight to those of the videos in the playlist.

    YouTube does not know the duration of a video that it still processes, such as the previous one of a batch.
    The record of its render gives it.
    """
    rendered = {
        flight.upload.youtube_id: flight.render.output_duration
        for flight in state.flights.values() if flight.upload is not None and flight.render is not None
    }
    return saved.output_duration + sum(video.seconds or rendered.get(video.id, 0) for video in playlist)


def preview_publish(
    cfg: Config, saved: SavedRender, playlist: Sequence[youtube.PlaylistVideo], state: State,
) -> PublishPreview:
    """Build the publish metadata using the supplied playlist videos and local state."""
    index = next_index(cfg, state, playlist)
    flight_seconds = total_flight_seconds(saved, playlist, state)
    return PublishPreview(index, *_flight_text(cfg, index, saved, flight_seconds), flight_seconds)


def _report_flight(label: str, title: str, saved: SavedRender, out: Callable[[str], None]) -> None:
    timeline = saved.timeline
    source_duration = timeline.n_source / timeline.fps if timeline is not None else saved.output_duration
    out(f"{label} ({format_clock(round(source_duration))}) → {title}")
    for track in saved.tracks:
        out(f"  - {track.title} — {track.artist}")


def _write_thumbnail(
    cfg: Config, item: Source, rendered: Path, index: int, saved: SavedRender | None,
    binaries: tuple[Path, Path],
) -> None:
    from . import thumbnail

    timeline = saved.timeline if saved is not None else None
    thumbnail.write(*binaries, item.video, index, cfg, thumbnail_path(rendered),
                    duration=saved.output_duration if saved is not None else None,
                    to_source=timeline.to_source if timeline is not None else None)


def render_source(
    cfg: Config, item: Source, digest: str, *,
    state: State, binaries: tuple[Path, Path], tracks: list[Track], rng: random.Random,
    thumbnail_index: int | None = None, label: str | None = None, resync: bool = False,
    observer: JobObserver = JobObserver(),
) -> SavedRender:
    """Save a verified render and, when numbered, its provisional thumbnail. `resync` ignores the saved clock."""
    observer.check()
    audio_cursor = state.audio_cursor
    flight = state.update(digest, source=item.relative, render=None)
    crashes = _shown_crashes(flight, item, cfg.overlay_style)

    label = item.relative if label is None else label
    ffmpeg, ffprobe = binaries
    duration = video_duration(ffprobe, item.video)
    overlay = None
    chapters = ""
    search = nullcontext()
    logs = _shown_logs(item, cfg.overlay_style)
    if logs:
        observer.message(f"{label} ({format_clock(round(duration))}): flight folder")
        overlay, chapters, search = _prepare_overlay(cfg, item, digest, duration, state=state, binaries=binaries,
                                                     resync=resync, crashes=crashes, observer=observer)
    timeline = overlay.timeline if overlay is not None else None
    output_duration = timeline.duration if timeline is not None else duration
    observer.stage("SOUNDTRACK")
    selected, cursor = pick(cfg.audio_mode, tracks, output_duration, cfg.crossfade_seconds, rng, audio_cursor)
    observer.stage("COPY" if overlay is None else "FRAMES")
    if overlay is not None:
        observer.message("  Rendering 1920x1080 video with telemetry (H.264)")
    with search:
        rendered = render_video(
            ffmpeg, ffprobe, item.video, selected, cfg, overlay=overlay, name=item.output_name,
            observer=observer,
        )
    try:
        size = rendered.stat().st_size
    except OSError as exc:
        raise FpvError(f"Cannot read rendered video {rendered}: {exc}") from exc
    saved = SavedRender(
        logs=logs_digest(logs), chapters=chapters,
        tracks=[RenderTrack(track.file, track.title, track.artist) for track in selected],
        output_duration=output_duration, timeline=timeline, size=size, settings=render_settings(cfg), crashes=crashes,
    )
    state.update(digest, render=saved, audio_cursor=cursor)

    if thumbnail_index is not None:
        # Finish the JPEG once the verified MOV and its record are committed.
        observer.stage("THUMBNAIL")
        _write_thumbnail(cfg, item, rendered, thumbnail_index, saved, binaries)
    return saved


def preview_with_thumbnail(
    cfg: Config, item: Source, saved: SavedRender, playlist: Sequence[youtube.PlaylistVideo], state: State,
    *, thumbnail_index: int | None = None, edited: PublishPreview | None = None,
    label: str | None = None, observer: JobObserver = JobObserver(),
) -> PublishPreview:
    """Preview the metadata and number the thumbnail for the same flight."""
    if edited is None:
        preview = preview_publish(cfg, saved, playlist, state)
    else:
        index = next_index(cfg, state, playlist)
        if edited.index != index:
            raise StalePublishPreview(f"Flight number changed from {edited.index} to {index}. Preview the video again.")
        validate_metadata(edited.title, edited.description)
        preview = edited
    _report_flight(label or item.relative, preview.title, saved, observer.message)
    if preview.index != thumbnail_index:
        observer.check()
        observer.stage("PREPARE THUMBNAIL")
        _write_thumbnail(cfg, item, render_path(cfg, item.output_name), preview.index, saved, resolve_binaries(cfg))
    return preview


def _playlist_id(cfg: Config) -> str:
    if not cfg.playlist_id or not cfg.playlist_id.strip():
        raise FpvError("Run `fpv-ground-station playlists` and set playlist_id in config.yaml.")
    return cfg.playlist_id


def publish_source(
    cfg: Config, item: Source, digest: str, *,
    state: State, client: youtube.YouTubeClient, privacy: str,
    label: str | None = None,
    preview: PublishPreview | None = None, observer: JobObserver = JobObserver(),
) -> Upload:
    """Publish the saved render or finish a previous upload."""
    observer.check()
    label = item.relative if label is None else label
    flight = state.flights.get(digest, FlightRecord(item.relative))
    saved, upload = flight.render, flight.upload
    resuming = upload is not None
    if resuming:
        rendered = render_path(cfg, output_name(flight.source))
        pending = upload.pending
        status = "already processed" if pending is None else f"resuming {pending} for {upload.title}"
        observer.message(f"{label} → {status}")
    else:
        if saved is None:
            raise FpvError(f"No finished render of {item.relative}.")
        if privacy not in ("public", "unlisted", "private"):
            raise FpvError(f"Unknown YouTube privacy setting {privacy!r}.")
        rendered = render_path(cfg, item.output_name)
        preview = preview_with_thumbnail(cfg, item, saved, client.playlist_videos(_playlist_id(cfg)), state,
                                         edited=preview, label=label, observer=observer)
        def save_upload(youtube_id: str) -> Upload:
            result = Upload(
                index=preview.index,
                title=preview.title,
                youtube_id=youtube_id,
                playlist_item_id=None,
                tracks=[track.file for track in saved.tracks],
                uploaded_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                privacy=privacy,
            )
            state.update(digest, source=item.relative, upload=result)
            return result

        upload = youtube.upload_and_record(client, cfg, rendered, preview.title, preview.description, privacy, save_upload, observer)

    observer.check()
    if upload.pending == "thumbnail":
        observer.stage("THUMBNAIL")
        if resuming:
            _write_thumbnail(cfg, item, rendered, upload.index, saved, resolve_binaries(cfg))
        client.set_thumbnail(upload.youtube_id, thumbnail_path(rendered))
        upload.thumbnail_set = True
        state.update(digest, upload=upload)
    observer.check()
    if upload.pending == "playlist addition":
        observer.stage("PLAYLIST")
        upload.playlist_item_id = client.add_to_playlist_top(_playlist_id(cfg), upload.youtube_id)
        state.update(digest, upload=upload)
    observer.check()
    observer.stage("ARCHIVE")
    _finish_video(item, cfg.done_dir, rendered)
    return upload


def render(
    cfg: Config, *, force: bool = False, rng: random.Random | None = None,
    observer: JobObserver | None = None,
) -> int:
    observer = ConsoleObserver() if observer is None else observer
    out = observer.message
    binaries = resolve_binaries(cfg)
    tracks = render_tracks(cfg, out)
    state = load_state(cfg.flights_dir)
    out("Render only: flight numbers are provisional and use only local state and start_index.")
    sources = _sources(cfg, out)
    if not sources:
        return 0

    rng = random.Random() if rng is None else rng
    index = next_index(cfg, state, [])
    rendered_count = 0
    for number, item in enumerate(sources, start=1):
        digest = source_digest(item)
        label = f"[{number}/{len(sources)}] {item.relative}"
        current = source_status(cfg, state, item, digest)
        if current.upload is not None:
            pending = current.upload.pending
            status = "already processed" if pending is None else f"{pending} pending"
            out(f"{label} → {status}")
            continue
        rendered = render_path(cfg, item.output_name)
        saved = current.render
        if not force and saved is not None and saved.matches_settings(cfg):
            out(f"{label} → already rendered")
        else:
            saved = render_source(cfg, item, digest, state=state, binaries=binaries, tracks=tracks, rng=rng,
                                  thumbnail_index=index, label=label, resync=force, observer=observer)
            title, description = _flight_text(cfg, index, saved)
            _report_flight(label, title, saved, out)
            out(description)
            out(f"Rendered video: {rendered}")
            out(f"Thumbnail: {thumbnail_path(rendered)}")
            rendered_count += 1
        index += 1
    out(f"Rendered {rendered_count} video(s) to {cfg.output_dir}. Nothing was uploaded.")
    return 0


def _publish_sources(
    cfg: Config, *, render_missing: bool, unlisted: bool,
    client_factory: Callable[[Config], youtube.YouTubeClient] | None,
    rng: random.Random | None, observer: JobObserver | None,
) -> int:
    observer = ConsoleObserver() if observer is None else observer
    out = observer.message
    state = load_state(cfg.flights_dir)
    factory = youtube.connect if client_factory is None else client_factory

    def connect() -> youtube.YouTubeClient:
        _playlist_id(cfg)
        return factory(cfg)

    client = connect() if render_missing else None
    sources = _sources(cfg, out)
    if not sources and render_missing:
        return 0

    rng = random.Random() if rng is None else rng
    tracks = None
    uploaded: list[Upload] = []
    already_done: list[str] = []
    for number, item in enumerate(sources, start=1):
        digest = source_digest(item)
        label = f"[{number}/{len(sources)}] {item.relative}"
        current = source_status(cfg, state, item, digest)
        saved = current.render
        if current.upload is None and (saved is None or not saved.matches_settings(cfg)):
            if not render_missing:
                status = "not rendered" if saved is None else "rendered with other settings, render it again"
                out(f"{label} → {status}")
                continue
            if tracks is None:
                tracks = render_tracks(cfg, out)
            saved = render_source(cfg, item, digest, state=state, binaries=resolve_binaries(cfg), tracks=tracks,
                                  rng=rng, label=label, observer=observer)
        elif current.status == SourceState.ARCHIVE_PENDING:
            already_done.append(item.relative)
        if client is None:
            client = connect()
        published = publish_source(cfg, item, digest, state=state, client=client,
                                   privacy="unlisted" if unlisted else "public",
                                   label=label, observer=observer)
        if current.upload is None:
            uploaded.append(published)

    if client is None:
        out("Nothing is ready to publish. Run `fpv-ground-station render` first.")
        return 0
    out(f"{len(uploaded)} video(s) uploaded")
    for upload in uploaded:
        out(f"  - {upload.title} — {upload.url}")
    out(f"{len(already_done)} video(s) already processed")
    for name in already_done:
        out(f"  - {name}")
    return 0


def publish(
    cfg: Config, *, unlisted: bool = False,
    client_factory: Callable[[Config], youtube.YouTubeClient] | None = None,
    observer: JobObserver | None = None,
) -> int:
    return _publish_sources(cfg, render_missing=False, unlisted=unlisted,
                            client_factory=client_factory, rng=None, observer=observer)


def run(
    cfg: Config, *, unlisted: bool = False,
    client_factory: Callable[[Config], youtube.YouTubeClient] | None = None,
    rng: random.Random | None = None, observer: JobObserver | None = None,
) -> int:
    return _publish_sources(cfg, render_missing=True, unlisted=unlisted,
                            client_factory=client_factory, rng=rng, observer=observer)
