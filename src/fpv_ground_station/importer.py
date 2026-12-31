"""Stage DVR videos and optional blackbox logs so each device can sync independently.

A commit checks the staged copies and the devices it may erase, then publishes the
whole flight with a rename. Keeping staging on the same filesystem makes a failed
commit reversible without reading the devices again.
"""
import hashlib
import os
import shutil
import signal
import string
import subprocess
import sys
from collections.abc import Callable, Collection, Iterable, Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import Enum, auto
from pathlib import Path
from threading import Event, current_thread, main_thread
from uuid import uuid4

from .blackbox import BlackboxError, read_logs
from .config import Config
from .console import Checkpoint, JobObserver, ProgressFn
from .errors import FpvError
from .media import is_hidden, natural_key
from .msp import CHUNK, FlashSummary, Msp, MspError, find_flight_controller
from .sources import BLACKBOX_NAME, require_new, video_extensions
from .state import file_sha256

COPY_CHUNK = 4 * 1024 * 1024
STAGING_NAME = ".incoming"
DRIVE_REMOVABLE = 2
MACOS_VOLUMES = Path("/Volumes")
POLL_SECONDS = 0.1  # A timed wait lets Windows deliver Ctrl+C to the main thread.
EJECT_TIMEOUT = 10  # Seconds to wait for macOS to unmount the card.


@dataclass(frozen=True)
class ImportResult:
    folder: Path
    needs_link: bool


@dataclass(frozen=True)
class StagedFile:
    source: Path | None
    source_stamp: tuple[int, int, int, int] | None
    path: Path
    stamp: tuple[int, int, int, int]
    size: int


class NoCardError(FpvError):
    """No DVR card is mounted."""


class SourceChanged(FpvError):
    """A clip changed while it was copied, for example because another program is still writing it."""


class ImportFailure(FpvError):
    """Report an import failure with the known result of deletion."""

    def __init__(self, message: str, *, erased: bool = False):
        self.erased = erased
        super().__init__(message if erased else f"{message} Nothing was erased.")


@dataclass(frozen=True)
class ClipDeleted:
    path: Path


@dataclass(frozen=True)
class FlashEmpty:
    pass


def import_event_message(event: ClipDeleted | FlashEmpty) -> str:
    if isinstance(event, ClipDeleted):
        return f"    Deleted {event.path.name} from the SD card"
    return "    Blackbox flash is empty"


def may_erase_flash(
    selected: Collection[Path], skipped: Iterable[Path], imported: Callable[[Path], bool],
) -> bool:
    """Every clip left on the card must already have a copy."""
    return bool(selected) and all(map(imported, skipped))


class Device(Enum):
    CARD = "Video"
    DRONE = "Blackbox"


class Phase(Enum):
    WAITING = auto()
    COPYING = auto()
    VERIFYING = auto()
    VERIFIED = auto()
    ERASING = auto()
    SAFE = auto()
    EJECT_REQUIRED = auto()


def probe_drone(port: str | None = None) -> tuple[str, FlashSummary]:
    """Read the identity and flash summary, then release the serial port."""
    msp, identity = find_flight_controller(port)
    with msp:
        return identity, msp.flash_summary()


def _removable_roots() -> list[Path]:
    """Find card candidates for the DVR layout DCIM/100DSCIM/PICTxxxx.AVI.

    macOS mounts every volume under /Volumes. The boot volume also appears there, as a symlink to /, and
    is_mount() is False for symlinks (os.path.ismount checks lstat first), so it skips the system disk.
    """
    if sys.platform == "darwin":
        try:
            return [entry for entry in MACOS_VOLUMES.iterdir() if entry.is_mount()]
        except OSError:
            return []
    if sys.platform != "win32":
        return []
    import ctypes

    roots = []
    for letter in string.ascii_uppercase:
        root = f"{letter}:\\"
        if ctypes.windll.kernel32.GetDriveTypeW(root) == DRIVE_REMOVABLE:
            roots.append(Path(root))
    return roots


def find_dvr_videos(cfg: Config, card: Path | None = None) -> tuple[Path, list[Path]]:
    """Find the DVR's SD card, a removable volume with a DCIM folder containing videos."""
    extensions = video_extensions(cfg)
    roots = [card] if card is not None else _removable_roots()
    found = []
    for root in roots:
        dcim = root / "DCIM"
        try:
            if not dcim.is_dir():
                continue
            videos = sorted((p for p in dcim.rglob("*")
                             if not is_hidden(p) and p.is_file() and p.suffix.casefold() in extensions),
                            key=lambda p: natural_key(str(p.relative_to(root))))
        except OSError:
            continue
        found.append((root, videos))
    if card is not None and not found:
        raise FpvError(f"No DCIM folder on {card}.")
    if not found:
        raise NoCardError("No DVR SD card detected (a removable volume with a DCIM folder).")
    if len(found) > 1:
        raise FpvError("Multiple SD cards detected: " + ", ".join(str(r) for r, _ in found) + ". Specify --sd.")
    return found[0]


def imported_video_index(cfg: Config) -> dict[int, set[str]]:
    """Index visible files by size so a batch of card videos needs only one directory scan."""
    by_size: dict[int, set[str]] = {}
    extensions = video_extensions(cfg)
    for root in dict.fromkeys((cfg.videos_dir, cfg.done_dir, cfg.archive_dir)):
        try:
            folders = [root]
            for folder in folders:
                try:
                    entries = list(folder.iterdir())
                except FileNotFoundError:
                    continue
                for entry in entries:
                    # A staged import or a symlink to the card is not a verified local copy.
                    if is_hidden(entry) or entry.is_symlink():
                        continue
                    if folder == root and entry.is_dir():
                        folders.append(entry)
                    elif entry.suffix.casefold() in extensions and entry.is_file():
                        by_size.setdefault(entry.stat().st_size, set()).add(entry.name.casefold())
        except OSError as exc:
            raise FpvError(f"Cannot check imported videos in {root}: {exc}") from exc
    return by_size


def already_imported(cfg: Config, video: Path, *, index: dict[int, set[str]] | None = None) -> bool:
    """Match a card video by size and name, allowing the importer's collision prefixes."""
    if index is None:
        index = imported_video_index(cfg)
    name = video.name.casefold()
    return any(saved == name or saved.endswith(f"_{name}") for saved in index.get(video.stat().st_size, ()))


def _destination_names(videos: list[Path]) -> list[str]:
    original = [video.name for video in videos]
    reserved = {BLACKBOX_NAME.casefold()}
    if len(reserved.union(name.casefold() for name in original)) == len(videos) + 1:
        return original
    names = []
    for video in videos:
        prefix = f"{video.parent.name}_{video.name}"
        name = prefix
        index = 2
        while name.casefold() in reserved:
            name = f"{index}_{prefix}"
            index += 1
        reserved.add(name.casefold())
        names.append(name)
    keys = list(map(natural_key, names))
    if all(left < right for left, right in zip(keys, keys[1:])):
        return names
    # Nested DCIM paths can put the same parent names in a different order.
    return [f"{index}_{name}" for index, name in enumerate(names, 1)]


def _copy_verified(
    source: Path, destination: Path, total: int, progress: ProgressFn,
    check_cancelled: Callable[[], None], verifying: Callable[[], None],
) -> None:
    """Compute the SHA-256 digest while copying, then read the copy back to compare digests."""
    digest = hashlib.sha256()
    done = 0
    try:
        check_cancelled()
        with source.open("rb") as src, destination.open("xb") as dst:
            while chunk := src.read(COPY_CHUNK):
                dst.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                progress(done, total)
                check_cancelled()
            dst.flush()
            os.fsync(dst.fileno())
        verifying()
        if done != total or file_sha256(destination, check_cancelled=check_cancelled) != digest.hexdigest():
            raise FpvError(f"The copy of {source} does not match the original.")
    except OSError as exc:
        raise FpvError(f"Cannot copy {source}: {exc}") from exc


def _check_flash_ends(
    msp: Msp, used: int, read_chunk: Callable[[int], bytes], check_cancelled: Callable[[], None], message: str,
) -> None:
    for offset in (0, max(0, used - CHUNK)):
        check_cancelled()
        expected = read_chunk(offset)
        if msp.read_flash(offset, len(expected)) != expected:
            raise FpvError(message)


def check_logs(path: Path, *, observer: JobObserver) -> tuple[int, float, int]:
    """Decode a whole dump. Return the number of its usable logs, their seconds and how many a power loss cut."""
    count = corrupt = cut_tails = 0
    duration = 0.0
    try:
        for _, log in read_logs(path, check_cancelled=observer.check):
            corrupt += log.corrupt_frames
            if len(log.main):
                count += 1
                cut_tails += log.cut_tail
                duration += (log.main[-1, 1] - log.main[0, 1]) / 1e6
    except BlackboxError as exc:
        raise FpvError(f"Cannot read the downloaded blackbox logs: {exc}") from exc
    if corrupt:
        raise FpvError(f"{corrupt} corrupt blackbox frame(s).")
    if not count:
        raise FpvError("The blackbox flash contains no usable logs. Use --no-blackbox to import only the videos.")
    return count, duration, cut_tails


def _download_logs(
    msp: Msp, used: int, destination: Path, out: Callable[[str], None], progress: ProgressFn,
    check_cancelled: Callable[[], None], report: Callable[[Device, Phase], None], verify: Callable,
) -> None:
    def update(done: int, total: int) -> None:
        progress(done, total)
        check_cancelled()

    report(Device.DRONE, Phase.COPYING)
    out("Downloading blackbox logs over USB (about 90 KB/s)")
    check_cancelled()
    data = msp.download_flash(used, update)
    check_cancelled()
    report(Device.DRONE, Phase.VERIFYING)
    if len(data) != used or msp.flash_summary().used != used:
        raise FpvError("The blackbox flash changed during the download.")
    _check_flash_ends(msp, used, lambda offset: data[offset:offset + CHUNK], check_cancelled,
                      "The data read back from the blackbox flash differs from the download.")
    try:
        check_cancelled()
        with destination.open("xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if file_sha256(destination, check_cancelled=check_cancelled) != hashlib.sha256(data).hexdigest():
            raise FpvError(f"The data written to {destination} does not match the download.")
    except OSError as exc:
        raise FpvError(f"Cannot save the blackbox dump to {destination}: {exc}") from exc
    count, duration, cut_tails = verify(destination, observer=Checkpoint(check_cancelled))
    if cut_tails:
        out(f"    {cut_tails} log(s) cut by a power loss: last frame dropped")
    out(f"    {count} log(s), {duration:.0f} s of flight, decoding verified")
    check_cancelled()


def release_card(root: Path, out: Callable[[str], None]) -> bool:
    """Eject outside the UI thread so the system can finish unmounting."""
    try:
        if sys.platform == "darwin" and root.is_mount():
            result = subprocess.run(
                ["diskutil", "eject", str(root)], capture_output=True, text=True, errors="replace", timeout=EJECT_TIMEOUT,
            )
            if result.returncode == 0:
                out("SD card: safe to remove")
                return True
            detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
            out(f"Warning: cannot eject the SD card: {detail}")
    except (OSError, subprocess.SubprocessError) as exc:
        out(f"Warning: cannot eject the SD card: {exc}")
    out("SD card: eject it before removing it")
    return False


def _eject_card(
    card: Path, out: Callable[[str], None], status: Callable[[Device, Phase], None] = lambda *_: None,
) -> None:
    status(Device.CARD, Phase.SAFE if release_card(card, out) else Phase.EJECT_REQUIRED)


def file_stamp(path: Path) -> tuple[int, int, int, int]:
    """Identify a file's current content without reading it."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _has_stamp(path: Path, stamp: tuple[int, int, int, int] | None) -> bool:
    try:
        return file_stamp(path) == stamp
    except OSError:
        return False


def reset_staging(cfg: Config) -> Path:
    """Clear the station's cache before starting any sync workers."""
    folder = cfg.videos_dir / STAGING_NAME
    if folder.is_symlink() or not folder.is_dir():
        folder.unlink(missing_ok=True)
    else:
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def _check_space(folder: Path, needed: int) -> None:
    free = shutil.disk_usage(folder).free
    if needed > free:
        raise FpvError(f"Not enough free space in {folder}. Need {needed:,} bytes, have {free:,}.")


@contextmanager
def _staged_path(folder: Path, suffix: str) -> Iterator[Path]:
    # Two card folders can hold the same clip name. mkstemp would make the final files private (0600).
    path = folder / f".copy_{uuid4().hex}{suffix}"
    try:
        yield path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def sync_clip(
    video: Path, folder: Path, *, progress: ProgressFn, check_cancelled: Callable[[], None],
    status: Callable[[Device, Phase], None] = lambda *_: None,
) -> StagedFile:
    """Copy one clip and retain the stamp of the original for the erase check."""
    check_cancelled()
    original = file_stamp(video)
    size = original[2]
    _check_space(folder, size)
    with _staged_path(folder, video.suffix) as path:
        status(Device.CARD, Phase.COPYING)
        try:
            _copy_verified(video, path, size, progress, check_cancelled, lambda: status(Device.CARD, Phase.VERIFYING))
        finally:
            # A growing file also fails the size check. Report the cause, not that symptom.
            if not _has_stamp(video, original):
                check_cancelled()
                raise SourceChanged(f"The original changed during the copy: {video}.")
        clip = StagedFile(video, original, path, file_stamp(path), size)
        check_cancelled()
        status(Device.CARD, Phase.VERIFIED)
        check_cancelled()
        return clip


def _require_ready_flash(summary: FlashSummary) -> None:
    if not summary.supported:
        raise FpvError("This drone has no blackbox flash.")
    if not summary.ready:
        raise FpvError("The blackbox flash is not ready. An erase may be in progress.")


def _close_drone(
    msp: Msp, out: Callable[[str], None], status: Callable[[Device, Phase], None] = lambda *_: None, *,
    erase_pending: bool, erased: bool = False,
) -> None:
    try:
        msp.close()
    except OSError as exc:
        raise ImportFailure(f"Cannot close the drone port: {exc}", erased=erased) from exc
    if not erase_pending:
        out("Drone: safe to unplug")
        status(Device.DRONE, Phase.SAFE)


def sync_flash(
    port: str | None, folder: Path, *, out: Callable[[str], None], progress: ProgressFn,
    check_cancelled: Callable[[], None], status: Callable[[Device, Phase], None] = lambda *_: None,
    verify: Callable = check_logs, _opened: tuple[Msp, int] | None = None,
) -> StagedFile:
    """Verify a flash dump and release the port. The CLI can lend its open connection.

    The station gives a `verify` that runs check_logs in another process.
    """
    check_cancelled()
    owned = _opened is None
    erase_pending = False
    msp = None
    with _staged_path(folder, Path(BLACKBOX_NAME).suffix) as path:
        try:
            if _opened is None:
                msp, _ = find_flight_controller(port)
                summary = msp.flash_summary()
                erase_pending = summary.busy
                _require_ready_flash(summary)
                used = summary.used
            else:
                msp, used = _opened
            if not used:
                raise FpvError("The blackbox flash contains no usable logs. Use --no-blackbox to import only the videos.")
            _check_space(folder, used)
            _download_logs(msp, used, path, out, progress, check_cancelled, status, verify)
            dump = StagedFile(None, None, path, file_stamp(path), used)
            status(Device.DRONE, Phase.VERIFIED)
            check_cancelled()
        finally:
            if owned and msp is not None:
                _close_drone(msp, out, status, erase_pending=erase_pending)
        check_cancelled()
        return dump


def _fill_flight_folder(
    msp: Msp | None, used: int, originals: list[tuple[Path, tuple[int, int, int, int]]], folder: Path,
    out: Callable[[str], None], progress: Callable[[Device], ProgressFn],
    videos_verified: Callable[[], None], cancelled: Event, check_cancelled: Callable[[], None],
) -> tuple[list[StagedFile], StagedFile | None]:
    def copy_videos() -> list[StagedFile]:
        update = progress(Device.CARD)
        total = sum(stamp[2] for _, stamp in originals)
        copied = 0
        clips = []

        def update_total(done: int, _: int) -> None:
            update(copied + done, total)

        for source, stamp in originals:
            check_cancelled()
            size = stamp[2]
            out(f"Copying video {source.name} ({size / 1e6:.0f} MB)")
            clip = sync_clip(source, folder, progress=update_total, check_cancelled=check_cancelled)
            if clip.source_stamp != stamp:
                raise FpvError(f"The card changed during the import: {source}.")
            clips.append(clip)
            copied += size
            out("    Copy verified (SHA-256)")
        check_cancelled()
        videos_verified()
        return clips

    with ThreadPoolExecutor(max_workers=2) as workers:
        try:
            videos = workers.submit(copy_videos)
            pending = {videos}
            flash = None
            if used and msp is not None:
                flash = workers.submit(sync_flash, msp.port, folder, out=out, progress=progress(Device.DRONE),
                                       check_cancelled=check_cancelled, _opened=(msp, used))
                pending.add(flash)
            while pending:
                done, pending = wait(pending, timeout=POLL_SECONDS, return_when=FIRST_EXCEPTION)
                for finished in done:
                    finished.result()
                check_cancelled()
            return videos.result(), flash.result() if flash is not None else None
        except BaseException:
            cancelled.set()
            raise


def _flight_folder(cfg: Config) -> Path:
    return cfg.videos_dir / f"flight_{datetime.now():%Y-%m-%d_%H%M%S}"


def _next_flight_folder(cfg: Config) -> Path:
    """Several already synced imports can commit in the same second."""
    base = folder = _flight_folder(cfg)
    number = 1
    while folder.exists() or folder.is_symlink() or folder.with_name(f".{folder.name}.part").exists():
        number += 1
        folder = base.with_name(f"{base.name}_{number}")
    return folder


def _check_originals(cfg: Config, card: Path, clips: list[StagedFile], videos: list[Path], single_flight: bool) -> None:
    try:
        root = card.resolve()
        unchanged = all(video.resolve().is_relative_to(root) and _has_stamp(video, clip.source_stamp)
                        for video, clip in zip(videos, clips, strict=True))
        if unchanged:
            if not single_flight or set(find_dvr_videos(cfg, card)[1]) == set(videos):
                return
    except (OSError, FpvError) as exc:
        raise FpvError("The card changed during the import.") from exc
    raise FpvError("The card changed during the import.")


def _restore_staging(folder: Path, moved: list[tuple[Path, str]]) -> None:
    restore_error = None
    for path, name in reversed(moved):
        try:
            (folder / name).rename(path)
        except OSError as exc:
            restore_error = exc
    if restore_error is not None:
        raise restore_error
    folder.rmdir()


def _import_failure(cfg: Config, exc: Exception, *, erased: bool = False) -> ImportFailure:
    detail = f"Cannot import into {cfg.videos_dir}: {exc}" if isinstance(exc, OSError) else str(exc)
    return ImportFailure(detail or type(exc).__name__, erased=erased)


def commit_import(
    cfg: Config, clips: Iterable[StagedFile], dump: StagedFile | None, *,
    card: Path | None, port: str | None, erase: bool, erase_flash: bool, single_flight: bool = False,
    out: Callable[[str], None] = print, status: Callable[[Device, Phase], None] = lambda *_: None,
    event: Callable[[ClipDeleted | FlashEmpty], None] | None = None,
    check_cancelled: Callable[[], None] = lambda: None, _folder: Path | None = None, _msp: Msp | None = None,
) -> ImportResult:
    """Publish verified files before erasing. The CLI can hand over its open port and target."""
    report_event = event or (lambda notice: out(import_event_message(notice)))
    folder = _folder if _folder is not None else _next_flight_folder(cfg)
    partial = folder.with_name(f".{folder.name}.part")
    copy_folder = None
    moved = []
    msp = _msp
    deleting = erased = erase_pending = False
    try:
        check_cancelled()
        clips = list(clips)
        if not clips:
            raise FpvError("No videos selected.")
        files = [*clips, dump] if dump is not None else clips
        for staged in files:
            if not _has_stamp(staged.path, staged.stamp):
                raise FpvError(f"The staged copy changed or is missing: {staged.path}.")
        videos = [clip.source for clip in clips if clip.source is not None]
        if len(set(videos)) != len(clips) or len({staged.path for staged in files}) != len(files):
            raise FpvError("Each staged file must represent a separate original.")
        if single_flight and (not card or not port or dump is None or not dump.size or len(videos) != 1
                              or already_imported(cfg, videos[0])):
            raise FpvError("Auto requires one new clip and a non-empty blackbox.")
        if erase and card is not None:
            _check_originals(cfg, card, clips, videos, single_flight)
        if erase_flash:
            if not port or dump is None:
                raise FpvError("Connect the drone and provide a verified dump to erase the flash.")
            check_cancelled()
            if msp is None:
                msp, _ = find_flight_controller(port)
            summary = msp.flash_summary()
            erase_pending = summary.busy
            _require_ready_flash(summary)
            if summary.used != dump.size:
                raise FpvError("The blackbox flash size changed since the download.")
            with dump.path.open("rb") as saved:
                def read_chunk(offset: int) -> bytes:
                    saved.seek(offset)
                    return saved.read(CHUNK)

                _check_flash_ends(msp, dump.size, read_chunk, check_cancelled,
                                  "The data read back from the blackbox flash differs from the dump.")

        names = _destination_names(videos) + ([BLACKBOX_NAME] if dump is not None else [])
        check_cancelled()
        require_new(folder)
        partial.mkdir()
        copy_folder = partial
        for staged, name in zip(files, names, strict=True):
            check_cancelled()
            target = partial / name
            staged.path.rename(target)
            moved.append((staged.path, name))
            if not _has_stamp(target, staged.stamp):
                raise FpvError(f"The staged copy changed: {staged.path}.")
        check_cancelled()
        require_new(folder)
        partial.rename(folder)
        copy_folder = folder
        check_cancelled()

        if card is not None:
            if erase_flash:
                # A clip can appear after the station's last scan. Check before deleting any original.
                skipped = set(find_dvr_videos(cfg, card)[1]).difference(videos)
                if skipped:
                    index = imported_video_index(cfg)
                    if not may_erase_flash(videos, skipped, lambda video: already_imported(cfg, video, index=index)):
                        raise FpvError("New clips on the SD card may need the blackbox logs. Review the import again.")
            if erase:
                status(Device.CARD, Phase.ERASING)
                # The originals can change while the drone is checked or the folder is published.
                _check_originals(cfg, card, clips, videos, single_flight)
                check_cancelled()
                deleting = True
                for video in videos:
                    try:
                        video.unlink()
                    except OSError as exc:
                        raise FpvError(f"Cannot delete {video} from the SD card: {exc}. Verified copies are in {folder}.") from exc
                    erased = True
                    report_event(ClipDeleted(video))
            _eject_card(card, out, status)
        if msp is not None and erase_flash:
            status(Device.DRONE, Phase.ERASING)
            out("    Erasing blackbox flash (the drone stops responding for a few seconds)")
            if not deleting:
                check_cancelled()
            deleting = erase_pending = True
            try:
                msp.erase_flash(tick=lambda s: out(f"    ... {s:.0f} s") if int(s) % 5 == 0 else None)
            except MspError as exc:
                raise FpvError(f"{exc} Verified copies are in {folder}.") from exc
            erase_pending = False
            erased = True
            report_event(FlashEmpty())
        if not deleting:
            check_cancelled()
    except BaseException as exc:
        if copy_folder is not None and not deleting:
            try:
                _restore_staging(copy_folder, moved)
            except OSError as cleanup_error:
                raise ImportFailure(f"{exc} Cannot restore staged files from {copy_folder}: {cleanup_error}") from exc
        if isinstance(exc, ImportFailure) or not isinstance(exc, Exception):
            raise
        raise _import_failure(cfg, exc, erased=erased) from exc
    finally:
        if msp is not None:
            _close_drone(msp, out, status, erase_pending=erase_pending, erased=erased)
    out(f"Import complete: {folder}")
    return ImportResult(folder, needs_link=dump is not None and len(clips) > 1)


def run_import(
    cfg: Config,
    *,
    keep: bool = False,
    no_blackbox: bool = False,
    port: str | None = None,
    card: Path | None = None,
    out: Callable[[str], None] = print,
    progress: Callable[[Device], ProgressFn] = lambda _: lambda *_: None,
) -> ImportResult:
    """Verify all copies before erasing. Honor Ctrl+C until the first deletion starts."""
    cancelled = Event()
    interrupted = False

    def interrupt(*_) -> None:
        # Defer Ctrl+C so it cannot interrupt thread startup or joining.
        nonlocal interrupted
        interrupted = True

    def check_cancelled() -> None:
        if interrupted:
            cancelled.set()
        if cancelled.is_set():
            raise ImportFailure("Import cancelled.")

    handle_sigint = current_thread() is main_thread() and signal.getsignal(signal.SIGINT) is signal.default_int_handler
    msp = None
    erase_pending = False
    try:
        check_cancelled()
        out("Looking for the SD card" if no_blackbox else "Looking for the drone and SD card")
        root, card_videos = find_dvr_videos(cfg, card)
        out(f"    SD card: {root} ({len(card_videos)} video(s))")
        check_cancelled()
        if not card_videos:
            raise FpvError("No video on the SD card.")
        used = 0
        if not no_blackbox:
            try:
                msp, identity = find_flight_controller(port)
            except MspError as exc:
                raise FpvError(f"{exc} Use --no-blackbox to import without the drone.") from exc
            out(f"    Drone: {identity} on {msp.port}")
            check_cancelled()
            summary = msp.flash_summary()
            erase_pending = summary.busy
            _require_ready_flash(summary)
            used = summary.used
            out(f"    Blackbox flash used: {used / 1e6:.2f} MB of {summary.total / 1e6:.0f} MB")

        originals = [(video, file_stamp(video)) for video in card_videos]
        folder = _flight_folder(cfg)
        # The station owns .incoming. Discovery skips the CLI's private work folder too.
        staging = folder.with_name(f".{folder.name}.sync")
        cfg.videos_dir.mkdir(parents=True, exist_ok=True)
        _check_space(cfg.videos_dir, sum(stamp[2] for _, stamp in originals) + used)
        if handle_sigint:
            signal.signal(signal.SIGINT, interrupt)
        check_cancelled()
        require_new(folder)
        staging.mkdir()

        try:
            out(f"Flight folder: {folder}")
            clips, dump = _fill_flight_folder(msp, used, originals, staging, out, progress,
                                              lambda: _eject_card(root, out) if keep else None,
                                              cancelled, check_cancelled)
            out("Kept the originals (--keep)." if keep else "Preparing for the next flight")
            opened, msp = msp, None
            return commit_import(cfg, clips, dump, card=None if keep else root,
                                 port=opened.port if opened is not None else None, erase=not keep,
                                 erase_flash=bool(used and not keep), out=out,
                                 check_cancelled=check_cancelled, _folder=folder, _msp=opened)
        finally:
            # The executor joined the workers, so none can still write into this folder.
            try:
                shutil.rmtree(staging)
            except OSError as cleanup_error:
                out(f"Import interrupted. Cannot remove the temporary folder {staging}: {cleanup_error}")
    except KeyboardInterrupt:
        cancelled.set()
        raise
    except ImportFailure:
        raise
    except Exception as exc:
        raise _import_failure(cfg, exc) from exc
    finally:
        try:
            if msp is not None:
                _close_drone(msp, out, erase_pending=erase_pending)
        finally:
            if handle_sigint:
                signal.signal(signal.SIGINT, signal.default_int_handler)
