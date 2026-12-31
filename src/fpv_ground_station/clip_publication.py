"""Publish finished clips with their own numbering and recover uploads by their YouTube tags.

The clip identity comes from the ordered source cuts. A rename or a new soundtrack leaves it the same.
Reserve a number locally before sending media, so an interrupted upload can be checked before sending again.
"""
import json
import math
import re
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from . import youtube
from .config import Config, render_title, render_tracklist, validate_metadata
from .console import JobObserver
from .errors import FpvError
from .media import media_duration, probe, resolve_ffprobe
from .overlay import FPS
from .plans import clip_identity, publications_dir
from .shorts import MANIFEST_VERSION
from .state import DIGEST, RenderTrack, Upload, load_state, write_text_atomic

MAX_SHORT_SECONDS = 180  # https://support.google.com/youtube/answer/15424877
MANIFEST_DURATION_TOLERANCE = 0.1  # Seconds. Allow for frame and container rounding.
PRIVACIES = ("unlisted", "private", "public")
RECORD_VERSION = 1
ID_TAG = "fpv-clip-"
NUMBER_TAG = "fpv-number-"
# The most common ones on public tiny whoop videos, except #shorts: YouTube finds a Short by its shape and length.
# It shows up to three near the title: https://support.google.com/youtube/answer/6390658
HASHTAGS = "#fpv #fpvdrone #tinywhoop #fpvfreestyle #drone"
SCOPE = re.compile(r"compilation|highlight-[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Clip:
    path: Path
    identity: str
    kind: str
    flight: str
    duration: float
    tracks: list[RenderTrack]


@dataclass(frozen=True)
class Publication:
    scope: str
    number: int
    title: str
    privacy: str
    youtube_id: str | None = None
    version: int = RECORD_VERSION
    publish_at: str | None = None  # UTC, when YouTube makes the clip public. It is private until then

    @property
    def scheduled(self) -> datetime | None:
        """The time at which the clip becomes public, or None once it has passed."""
        at = datetime.fromisoformat(self.publish_at) if self.publish_at else None
        return at if at is not None and at > datetime.now(UTC) else None

    @property
    def number_tag(self) -> str:
        return f"{NUMBER_TAG}{self.scope}:{self.number}"

    @property
    def url(self) -> str | None:
        # This address opens the Shorts player. The usual one shows a Short as a normal video.
        return f"https://www.youtube.com/shorts/{self.youtube_id}" if self.youtube_id else None


def read_clip(path: Path) -> Clip:
    manifest = path.with_suffix(".json")
    if path.suffix.casefold() != ".mp4" or not path.is_file():
        raise FpvError(f"Give the path to a finished clip MP4: {path}.")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if type(data["version"]) is not int or data["version"] != MANIFEST_VERSION or data["file"] != path.name:
            raise ValueError("the manifest does not describe this file")
        kind, duration = data["kind"], data["duration"]
        if kind not in ("sequence", "compilation") or not 0 < duration < math.inf:
            raise ValueError("invalid clip kind or duration")
        cuts = []
        for part in data["parts"]:
            digest = part["flight"]
            if not DIGEST.fullmatch(digest):
                raise ValueError("invalid source flight")
            start, end = round(part["start"] * FPS), round(part["end"] * FPS)
            if not 0 <= start < end:
                raise ValueError("invalid source cut")
            cuts.append((digest, start, end))
        if not cuts or (kind == "sequence" and len(cuts) != 1):
            raise ValueError("invalid clip parts")
        tracks: dict[str, RenderTrack] = {}
        for entry in data.get("tracks", ()):
            file, title, artist = (entry[key] for key in ("file", "title", "artist"))
            if not all(isinstance(value, str) and value.strip() for value in (file, title, artist)):
                raise ValueError("invalid track credit")
            tracks.setdefault(file, RenderTrack(file, title, artist))
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise FpvError(f"Cannot read clip manifest {manifest}: {exc}.") from exc
    return Clip(path, clip_identity(kind, cuts), kind, cuts[0][0], duration, list(tracks.values()))


def _verify_short(cfg: Config, clip: Clip) -> None:
    info = probe(resolve_ffprobe(cfg), clip.path)
    videos = [stream for stream in info.get("streams", []) if stream.get("codec_type") == "video"]
    if len(videos) != 1:
        raise FpvError("A Short must contain exactly one video stream.")
    video = videos[0]
    try:
        dar = video.get("display_aspect_ratio")
        aspect = Fraction(dar.replace(":", "/")) if dar and dar != "N/A" else Fraction(video["width"], video["height"])
        if any(int(item.get("rotation", 0)) % 180 == 90 for item in video.get("side_data_list", ())):
            aspect = 1 / aspect
        duration = media_duration(info)
    except (ValueError, TypeError, KeyError, ZeroDivisionError, OverflowError) as exc:
        raise FpvError(f"Cannot verify the aspect ratio and duration of {clip.path}.") from exc
    if not 0 < aspect <= 1:
        raise FpvError("A Short must be square or vertical. Render this clip again with --vertical.")
    if not 0 < duration <= MAX_SHORT_SECONDS:
        raise FpvError(f"A Short must be at most {MAX_SHORT_SECONDS} s long. This clip is {duration:.3f} s.")
    if abs(duration - clip.duration) > MANIFEST_DURATION_TOLERANCE:
        raise FpvError("The clip duration differs from its manifest. Render the clip again.")
    if not clip.tracks and any(stream.get("codec_type") == "audio" for stream in info.get("streams", [])):
        raise FpvError("The clip has audio but its manifest lists no music credits. Render the clip again.")


def _numbering(cfg: Config, kind: str, flight: Upload | None) -> tuple[str, str]:
    """The group that shares a series of numbers, and the title before the number. `flight` is the upload of the full flight."""
    if kind == "compilation":
        return "compilation", "Air75II - Compilation #"
    if not flight or not flight.youtube_id:
        raise FpvError("Publish the full flight first or copy its flight record here to recover its number.")
    scope = f"highlight-{flight.youtube_id}"
    if not SCOPE.fullmatch(scope):
        raise FpvError("The full flight record has an invalid YouTube video ID.")
    return scope, render_title(cfg, flight.index) + " - Highlight #"


def expected_titles(cfg: Config, clips: Iterable[tuple[str, Upload | None]], records: Iterable[Publication]) -> list[str]:
    """The default titles of new clips sent in this order, from their kind and full flight. The channel is not read."""
    records, titles = list(records), []
    for kind, flight in clips:
        scope, prefix = _numbering(cfg, kind, flight)
        number = _number(scope, prefix, records)
        titles.append(f"{prefix}{number:02d}")
        records.append(Publication(scope, number, titles[-1], "private"))
    return titles


def load_publications(directory: Path) -> dict[str, Publication]:
    try:
        paths = sorted(directory.iterdir())
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise FpvError(f"Cannot read clip publications in {directory}: {exc}.") from exc
    records = {}
    for path in paths:
        if path.suffix != ".json" or not DIGEST.fullmatch(path.stem):
            continue
        try:
            record = Publication(**json.loads(path.read_text(encoding="utf-8")))
            if (type(record.version) is not int or record.version != RECORD_VERSION
                    or not SCOPE.fullmatch(record.scope) or type(record.number) is not int or record.number < 1
                    or not isinstance(record.title, str) or not record.title.strip() or record.privacy not in PRIVACIES
                    or (record.youtube_id is not None and (not isinstance(record.youtube_id, str) or not record.youtube_id))
                    or (record.publish_at is not None and datetime.fromisoformat(record.publish_at).tzinfo is None)):
                raise ValueError("invalid publication record")
        except (OSError, TypeError, ValueError, RecursionError) as exc:
            raise FpvError(f"Cannot read clip publication {path}: {exc}.") from exc
        records[path.stem] = record
    return records


@contextmanager
def _publication_lock(directory: Path) -> Iterator[None]:
    """Keep local CLI invocations from reserving the same number or sending the same clip at once."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        handle = (directory / ".publish.lock").open("a+b")
    except OSError as exc:
        raise FpvError(f"Cannot open the clip publication lock in {directory}: {exc}.") from exc
    with handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise FpvError(f"Cannot lock clip publications in {directory}. Another publication may be running.") from exc
        # Closing the descriptor releases the lock, including if this process stops.
        yield


def _remote_number(video: youtube.UploadedVideo, scope: str, prefix: str) -> int:
    tag_prefix = f"{NUMBER_TAG}{scope}:"
    numbers = [int(tag[len(tag_prefix):]) for tag in video.tags
               if tag.startswith(tag_prefix) and re.fullmatch(r"[0-9]{1,12}", tag[len(tag_prefix):])]
    # Also count clips that the owner previously published by hand with the naming convention.
    if not numbers and (match := re.match(re.escape(prefix) + r"([0-9]{1,12})(?![0-9])", video.title, re.IGNORECASE)):
        numbers.append(int(match[1]))
    return max(numbers, default=0)


def _number(
    scope: str, prefix: str, local: Iterable[Publication], remote: Iterable[youtube.UploadedVideo] = (),
) -> int:
    return 1 + max(
        max((record.number for record in local if record.scope == scope), default=0),
        max((_remote_number(video, scope, prefix) for video in remote), default=0),
    )


def publish_clip(
    cfg: Config, path: Path, *, title: str | None = None, theme: str | None = None,
    privacy: str = "unlisted", publish_at: datetime | None = None, dry_run: bool = False, retry: bool = False,
    client_factory: Callable[[Config], youtube.YouTubeClient] = youtube.connect, observer: JobObserver = JobObserver(),
) -> Publication:
    """Preview or upload exactly one clip without updating the full flight's records or playlist.

    With `publish_at`, YouTube makes the clip public at that time, whatever the `privacy`, even with this computer off.
    """
    observer.check()
    release = publish_at.astimezone(UTC).isoformat(timespec="seconds") if publish_at is not None else None
    if release is not None:
        privacy = "private"
    if privacy not in PRIVACIES:
        raise FpvError(f"Unknown YouTube privacy setting {privacy!r}.")
    clip = read_clip(path)
    if theme is not None and (clip.kind != "compilation" or title is not None or not theme.strip()):
        raise FpvError("Use a nonempty theme only for a compilation with the default title.")
    validate_metadata(title=title)
    directory = publications_dir(cfg)
    records = load_publications(directory)
    old = records.get(clip.identity)
    if old is not None and old.youtube_id:
        observer.message(f"Already uploaded: {old.title}")
        return old
    _verify_short(cfg, clip)
    flight = load_state(cfg.flights_dir).flights.get(clip.flight)
    scope, prefix = _numbering(cfg, clip.kind, flight.upload if flight else None)
    credits = render_tracklist(cfg, clip.tracks)
    description = f"Music\n{credits}\n\n{HASHTAGS}" if credits else HASHTAGS
    validate_metadata(description=description)
    destination = directory / f"{clip.identity}.json"

    def proposal(number: int) -> Publication:
        heading = title if title is not None else f"{prefix}{number:02d}"
        if theme is not None:
            heading += f" - {theme.strip()}"
        validate_metadata(title=heading)
        return Publication(scope, number, heading, privacy, publish_at=release)

    def show(record: Publication) -> None:
        observer.message(record.title)
        observer.message(f"Visibility: {record.privacy}" + (f", public on {release}" if release else ""))
        observer.message(description)

    if dry_run:
        record = proposal(old.number if old is not None else _number(scope, prefix, records.values()))
        observer.message("Preview. The final number is checked against the channel before upload.")
        show(record)
        return record

    def save(record: Publication) -> Publication:
        try:
            write_text_atomic(destination, json.dumps(asdict(record), indent=2, ensure_ascii=False) + "\n")
        except OSError as exc:
            note = f" YouTube accepted {record.url}." if record.url else ""
            raise FpvError(f"Cannot save clip publication {destination}: {exc}.{note}") from exc
        return record

    with _publication_lock(directory):
        records = load_publications(directory)
        old = records.get(clip.identity)
        if old is not None and old.youtube_id:
            observer.message(f"Already uploaded: {old.title}")
            return old
        client = client_factory(cfg)
        seen = list(client.uploaded_videos())
        key = ID_TAG + clip.identity
        matches = [video for video in seen if key in video.tags]
        if len(matches) > 1:
            raise FpvError("This clip matches more than one upload. Check YouTube Studio before trying again.")
        if matches:
            video = matches[0]
            number = _remote_number(video, scope, prefix) or (old.number if old is not None else 0)
            if not number:
                raise FpvError(f"This clip is already uploaded at https://youtu.be/{video.id}, but its number tag is missing.")
            observer.message(f"Found the previous upload: {video.title}")
            # An earlier time is kept: YouTube already has it and publishes the clip by itself.
            return save(Publication(scope, number, video.title, video.privacy, video.id, publish_at=old and old.publish_at))
        if old is not None and not retry:
            raise FpvError("A previous upload did not finish locally. Check YouTube Studio. "
                           "If the clip did not upload, rerun with --retry.")
        taken = old is not None and (
            any(entry.scope == scope and entry.number == old.number for key, entry in records.items() if key != clip.identity)
            or any(_remote_number(video, scope, prefix) == old.number for video in seen)
        )
        number = old.number if old is not None and not taken else _number(scope, prefix, records.values(), seen)
        record = proposal(number)
        show(record)
        observer.check()
        save(record)
        try:
            return youtube.upload_and_record(
                client, cfg, clip.path, record.title, description, privacy,
                lambda video_id: save(replace(record, youtube_id=video_id)), observer, tags=(key, record.number_tag),
                publish_at=release,
            )
        except youtube.UploadRejected:
            if old is None:
                try:
                    destination.unlink(missing_ok=True)
                except OSError as exc:
                    observer.message(f"Cannot clear the rejected upload record: {exc}")
            else:
                save(old)
            raise
