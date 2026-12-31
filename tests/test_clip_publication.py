import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from fpv_ground_station import clip_publication as publication
from fpv_ground_station.config import Config
from fpv_ground_station.console import JobObserver
from fpv_ground_station.errors import FpvError
from fpv_ground_station.state import State, Upload
from fpv_ground_station.youtube import UploadedVideo, UploadError, UploadRejected


class Channel:
    def __init__(self):
        self.videos = []
        self.calls = []
        self.releases = []
        self.failure = None

    def uploaded_videos(self):
        return iter(self.videos)

    def upload(self, path, title, description, privacy, cfg, progress, *, tags, publish_at=None):
        self.calls.append((path, title, description, privacy, tags))
        self.releases.append(publish_at)
        progress(0, 100)
        if self.failure:
            raise self.failure
        video = UploadedVideo(f"id-{len(self.calls)}", title, privacy, tags)
        self.videos.append(video)
        progress(100, 100)
        return video.id


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch) -> Config:
    monkeypatch.setattr(publication, "resolve_ffprobe", lambda _: Path("ffprobe"))
    monkeypatch.setattr(publication, "probe", lambda *_: {
        "format": {"duration": "20.000"},
        "streams": [{"codec_type": "video", "width": 720, "height": 1280}, {"codec_type": "audio"}],
    })
    return Config(flights_dir=tmp_path / "flights")


def finished(tmp_path: Path, name: str, kind: str = "sequence", *, start: int = 0, flight: str = "a") -> Path:
    path = tmp_path / f"{name}.mp4"
    path.write_bytes(b"clip")
    track = {"file": "tone.mp3", "title": "Tone", "artist": "Artist"}
    parts = [{"flight": flight * 64, "start": start, "end": start + 20}]
    if kind == "compilation":
        parts.append({"flight": "c" * 64, "start": 10, "end": 15})
        parts[0]["end"] -= 5
    data = {"version": 1, "file": path.name, "kind": kind, "duration": 20, "parts": parts, "tracks": [track, track]}
    path.with_suffix(".json").write_text(json.dumps(data), encoding="utf-8")
    return path


def remember_flight(cfg: Config, digest: str, index: int, video_id: str) -> None:
    State(cfg.flights_dir).update(digest * 64, upload=Upload(index, f"Flight #{index}", video_id, "item", [], ""))


def test_dry_run_uses_the_parent_flight_number_without_connecting_or_writing(cfg, tmp_path) -> None:
    path = finished(tmp_path, "highlight")
    remember_flight(cfg, "a", 97, "parent")
    messages = []
    observer = JobObserver()
    observer.message = messages.append

    result = publication.publish_clip(cfg, path, dry_run=True, client_factory=lambda _: pytest.fail("Connected"),
                                      observer=observer)
    assert result.title == "Air75II - Flight #97 - Highlight #01" and result.youtube_id is None
    assert "- Tone — Artist" in "\n".join(messages)
    assert not (cfg.flights_dir / "shorts").exists()


def test_numbering_uses_channel_tags_and_keeps_flight_and_compilation_counters_separate(cfg, tmp_path) -> None:
    remember_flight(cfg, "a", 97, "parent_a")
    remember_flight(cfg, "b", 128, "parent_b")
    original = {p.name: p.read_bytes() for p in cfg.flights_dir.glob("*.json")}
    channel = Channel()
    channel.videos = [
        UploadedVideo("older", "Edited title", "private", ("fpv-number-highlight-parent_a:4",)),
        UploadedVideo("manual", "Air75II - Compilation #07 - Park", "public", ()),
    ]

    def publish(path, **options):
        return publication.publish_clip(cfg, path, client_factory=lambda _: channel, **options)

    first = publish(finished(tmp_path, "flight-a"))
    second = publish(finished(tmp_path, "flight-a-second", start=20), title="My edited highlight", privacy="private")
    third = publish(finished(tmp_path, "flight-b", flight="b"))
    compilation = publish(finished(tmp_path, "compilation", "compilation"), theme="City Session")

    assert first.title == "Air75II - Flight #97 - Highlight #05"
    assert second.title == "My edited highlight" and second.number == 6 and second.privacy == "private"
    assert third.title == "Air75II - Flight #128 - Highlight #01"
    assert compilation.title == "Air75II - Compilation #08 - City Session"
    assert channel.calls[0][2] == "Music\n- Tone — Artist\n\n#fpv #fpvdrone #tinywhoop #fpvfreestyle #drone"
    assert channel.calls[0][3] == "unlisted"
    assert channel.calls[1][4][1] == "fpv-number-highlight-parent_a:6"
    assert original == {p.name: p.read_bytes() for p in cfg.flights_dir.glob("*.json")}

    copied = finished(tmp_path, "renamed-copy", "compilation")
    assert publish(copied) == compilation
    other_computer = Config(flights_dir=tmp_path / "other-computer")
    recovered = publication.publish_clip(other_computer, copied, client_factory=lambda _: channel)
    assert recovered == compilation and len(channel.calls) == 4
    assert copied.is_file() and copied.with_suffix(".json").is_file()


def test_interrupted_upload_is_recovered_before_a_second_send(cfg, tmp_path) -> None:
    path = finished(tmp_path, "compilation", "compilation")
    channel = Channel()
    channel.failure = UploadError("Lost upload response")
    factory = lambda _: channel
    with pytest.raises(UploadError, match="Lost upload response"):
        publication.publish_clip(cfg, path, client_factory=factory)
    with pytest.raises(FpvError, match="Check YouTube Studio"):
        publication.publish_clip(cfg, path, client_factory=factory)
    _, title, _, privacy, tags = channel.calls[0]
    channel.videos.append(UploadedVideo("found", title, privacy, tags))
    result = publication.publish_clip(cfg, path, client_factory=factory)
    assert result.youtube_id == "found" and result.number == 1
    assert publication.publish_clip(cfg, path, client_factory=lambda _: pytest.fail("Connected")) == result
    assert len(channel.calls) == 1


def test_definitive_rejection_can_be_retried_without_consuming_a_number(cfg, tmp_path) -> None:
    path = finished(tmp_path, "compilation", "compilation")
    channel = Channel()
    channel.failure = UploadRejected("Invalid title")
    with pytest.raises(UploadRejected):
        publication.publish_clip(cfg, path, client_factory=lambda _: channel)
    channel.failure = None
    result = publication.publish_clip(cfg, path, client_factory=lambda _: channel)
    assert result.number == 1 and result.title == "Air75II - Compilation #01"


def test_retry_moves_to_the_next_number_if_the_old_one_was_taken(cfg, tmp_path) -> None:
    path = finished(tmp_path, "compilation", "compilation")
    channel = Channel()
    channel.failure = UploadError("Lost upload response")
    with pytest.raises(UploadError):
        publication.publish_clip(cfg, path, client_factory=lambda _: channel)
    channel.failure = None
    channel.videos = [UploadedVideo("unrelated", "Air75II - Compilation #01", "unlisted", ())]
    result = publication.publish_clip(cfg, path, retry=True, client_factory=lambda _: channel)
    assert result.title == "Air75II - Compilation #02"


@pytest.mark.parametrize(("width", "duration", "message"), [(960, 20, "square or vertical"), (720, 180.033, "at most 180")])
def test_ineligible_video_is_rejected_before_connection(cfg, tmp_path, monkeypatch, width, duration, message) -> None:
    path = finished(tmp_path, "compilation", "compilation")
    monkeypatch.setattr(publication, "probe", lambda *_: {
        "format": {"duration": str(duration)}, "streams": [{"codec_type": "video", "width": width, "height": 720}],
    })
    with pytest.raises(FpvError, match=message):
        publication.publish_clip(cfg, path, client_factory=lambda _: pytest.fail("Connected"))


def test_highlight_without_local_parent_number_is_rejected_before_connection(cfg, tmp_path) -> None:
    with pytest.raises(FpvError, match="Publish the full flight first"):
        publication.publish_clip(cfg, finished(tmp_path, "highlight"), client_factory=lambda _: pytest.fail("Connected"))


def test_scheduled_clip_is_private_until_youtube_publishes_it(cfg, tmp_path) -> None:
    path = finished(tmp_path, "compilation", "compilation")
    channel = Channel()
    at = datetime.now(timezone(timedelta(hours=2))).replace(microsecond=0) + timedelta(hours=6)
    result = publication.publish_clip(cfg, path, privacy="public", publish_at=at, client_factory=lambda _: channel)
    assert channel.calls[0][3] == result.privacy == "private"
    assert channel.releases == [result.publish_at] and result.publish_at.endswith("+00:00")
    assert result.scheduled == at
    assert publication.load_publications(cfg.flights_dir / "shorts") == {publication.read_clip(path).identity: result}

    # The same clip found on the channel by another attempt keeps the time that YouTube already has.
    record, = (cfg.flights_dir / "shorts").glob("*.json")
    data = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps(data | {"youtube_id": None}), encoding="utf-8")
    assert publication.publish_clip(cfg, path, client_factory=lambda _: channel) == result
    assert len(channel.calls) == 1

    record.write_text(json.dumps(data | {"publish_at": "2020-01-01T00:00:00+00:00"}), encoding="utf-8")
    past, = publication.load_publications(cfg.flights_dir / "shorts").values()
    assert past.scheduled is None
    record.write_text(json.dumps(data | {"publish_at": "2020-01-01T00:00:00"}), encoding="utf-8")
    with pytest.raises(FpvError, match="Cannot read clip publication"):
        publication.load_publications(cfg.flights_dir / "shorts")


def test_expected_titles_continue_the_series_of_each_flight(cfg):
    first, second = (Upload(n, "", f"flight{n:05d}", "", [], "", True, "public") for n in (91, 97))
    known = [publication.Publication("highlight-flight00091", 1, "x", "public", "id")]
    titles = publication.expected_titles(
        cfg, [("sequence", first), ("sequence", second), ("sequence", first), ("compilation", None)], known)
    assert titles == ["Air75II - Flight #91 - Highlight #02", "Air75II - Flight #97 - Highlight #01",
                      "Air75II - Flight #91 - Highlight #03", "Air75II - Compilation #01"]
