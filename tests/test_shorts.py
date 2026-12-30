import json
from pathlib import Path

import numpy as np
import pytest

from fpv_ground_station import cli, shorts
from fpv_ground_station.config import Config
from fpv_ground_station.errors import FpvError
from fpv_ground_station.flightdata import Flight
from fpv_ground_station.highlights import Analysis, Event, Moment, Sequence, analyse
from fpv_ground_station.media import count_video_packets, probe
from fpv_ground_station.osd_voltage import VoltageReader
from fpv_ground_station.overlay import FPS
from fpv_ground_station.shorts import find_flights, make_compilation, make_shorts
from fpv_ground_station.signals import _camera_rotation, _rays, load_signals, measure, save_signals
from fpv_ground_station.state import State, Upload, file_sha256
from fpv_ground_station.sync import compute_flow

from test_highlights import flight as make_signals


@pytest.fixture
def library(cfg: Config, tmp_path: Path) -> Config:
    cfg.videos_dir, cfg.done_dir, cfg.archive_dir = (tmp_path / name for name in ("videos", "done", "archive"))
    cfg.flights_dir = tmp_path / "flights"
    return cfg


def add_flight(directory: Path, name: str, video: Path | None = None) -> Path:
    folder = directory / name
    folder.mkdir(parents=True)
    (folder / "PICT0001.AVI").write_bytes(video.read_bytes() if video else name.encode())
    (folder / "blackbox.bbl").write_bytes(b"log")
    return folder


def test_finds_flights_by_name_path_and_pattern(library: Config) -> None:
    second, first = add_flight(library.done_dir, "flight_10"), add_flight(library.archive_dir, "flight_2")
    dump = library.done_dir / "flight_dump"
    dump.mkdir()
    (dump / "blackbox.bbl").write_bytes(b"log")

    assert [item.folder for item in find_flights(library, ["flight_*"])] == [first, second]
    assert [item.folder for item in find_flights(library, ["flight_10", "flight_*"])] == [second, first]
    assert find_flights(library, [str(first)])[0].folder == first.resolve()
    with pytest.raises(FpvError, match="No flight folder matches"):
        find_flights(library, ["missing"])
    with pytest.raises(FpvError, match="one video and its blackbox logs"):
        find_flights(library, ["flight_dump"])


@pytest.fixture
def analysed(library: Config, sample_video: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Two flights whose measurements are already in the cache, one of them on YouTube."""
    for name in ("flight_1", "flight_2"):
        folder = add_flight(library.done_dir, name, sample_video)
        with (folder / "PICT0001.AVI").open("ab") as video:
            video.write(name.encode())  # a different SHA-256 for each flight
    digest = file_sha256(library.done_dir / "flight_1" / "PICT0001.AVI")
    State(library.flights_dir).update(digest, source="flight_1/PICT0001.AVI", upload=Upload(
        index=7, title="Flight #7", youtube_id="abc", playlist_item_id="item", tracks=[], uploaded_at="", thumbnail_set=True))
    monkeypatch.setattr(shorts, "load_signals", lambda path, key: make_signals())
    return library


def two_sequences(analysis: Analysis, *, crashes: bool = False) -> list[Sequence]:
    return [Sequence(5, 9, "gap", 4.0, (Event("gap", 6, 6.5, 1),)), Sequence(20, 24, "dive", 3.2, ())]


def test_shorts_are_silent_videos_that_name_their_full_flight(
    analysed: Config, ffmpeg_binaries, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shorts, "find_sequences", two_sequences)
    records = {path: path.read_bytes() for path in analysed.flights_dir.iterdir()}
    outputs = make_shorts(analysed, "flight_1", min_score=3)
    assert [path.name for path in outputs] == ["flight_1_PICT0001_01.mp4", "flight_1_PICT0001_02.mp4"]

    manifest = json.loads(outputs[0].with_suffix(".json").read_text(encoding="utf-8"))
    part, = manifest["parts"]
    assert part["flight"] == file_sha256(analysed.done_dir / "flight_1" / "PICT0001.AVI")
    assert (part["source"], part["youtube_id"]) == ("flight_1/PICT0001.AVI", "abc")
    assert (part["start"], part["end"]) == (4, 9)
    assert part["events"][0]["type"] == "gap"
    stream, = probe(ffmpeg_binaries[1], outputs[0])["streams"]
    assert (stream["codec_name"], stream["width"], stream["height"]) == ("h264", 960, 720)
    assert count_video_packets(ffmpeg_binaries[1], outputs[0]) == pytest.approx(5 * FPS, abs=2)
    assert records == {path: path.read_bytes() for path in analysed.flights_dir.iterdir()}

    # A higher threshold removes the clip that no longer qualifies.
    assert make_shorts(analysed, "flight_1", min_score=3.5) == outputs[:1]
    assert not outputs[1].exists() and not outputs[1].with_suffix(".json").exists()


def test_flight_without_highlights_writes_nothing(analysed: Config, ffmpeg_binaries) -> None:
    assert make_shorts(analysed, "flight_2", min_score=3) == []


def test_compilation_joins_the_moments_of_several_flights(
    analysed: Config, ffmpeg_binaries, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shorts, "find_sequences", two_sequences)
    monkeypatch.setattr(shorts, "find_moments", lambda analysis, sequence, flight: [
        Moment(flight, sequence.start, sequence.end, sequence.type, sequence.score)])
    output = make_compilation(analysed, ["flight_*"], length=100, min_score=3.5, name="day")
    parts = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))["parts"]
    assert [(part["source"], part["output_start"], part["youtube_id"]) for part in parts] == [
        ("flight_1/PICT0001.AVI", 0, "abc"), ("flight_2/PICT0001.AVI", 4, None)]
    assert count_video_packets(ffmpeg_binaries[1], output) == pytest.approx(8 * FPS, abs=4)

    with pytest.raises(FpvError, match="Invalid name"):
        make_compilation(analysed, ["flight_1"], length=60, min_score=3, name="../day")
    with pytest.raises(FpvError, match="No moment"):
        make_compilation(analysed, ["flight_1"], length=60, min_score=9)


def test_cache_depends_on_its_inputs(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "flight.npz"
    signals = make_signals()
    save_signals(path, signals, "logs")
    np.testing.assert_array_equal(load_signals(path, "logs").near, signals.near)
    assert load_signals(path, "other logs") is None
    path.write_bytes(b"broken")
    assert load_signals(path, "logs") is None


def test_measure_separates_rotation_from_motion(sample_video: Path, ffmpeg_binaries) -> None:
    t = np.arange(0, 20, .002)
    n = len(t)
    acc = np.tile([-.5, 0, 1], (n, 1))
    turning = Flight(
        t=t, gyro=np.tile([0, 0, 90.0], (n, 1)), sticks=np.tile([0, .5, 0, 0], (n, 1)), quat=np.zeros((n, 3)), motor=None,
        rpm=np.full((n, 4), 12000.0), rate=np.zeros(n), gforce=np.linalg.norm(acc, axis=1), amps=None, volts=None, dbm=None,
        acc=acc)
    grid = np.stack(np.meshgrid(np.linspace(60, 300, 8), np.linspace(60, 200, 6)), axis=-1).reshape(-1, 2)
    # Move the points exactly as a turn of 3° does, then add an opening of the picture in another frame.
    rays = _rays(grid) @ _camera_rotation(np.radians([0, 0, 90 / 30])).T
    angle = np.arctan2(np.hypot(rays[:, 0], rays[:, 1]), rays[:, 2])
    scale = angle * 180 / np.hypot(rays[:, 0], rays[:, 1])
    turned = np.stack([rays[:, 0] * scale / (16 / 15) + 180, rays[:, 1] * scale + 144], axis=1)
    opened = turned + (grid - [180, 144]) * .1
    tracks = [(5.0, 5 + 1 / 30, np.hstack([grid, turned])), (6.0, 6 + 1 / 30, np.hstack([grid, opened]))]
    signals = measure(ffmpeg_binaries[0], sample_video, 40, [turning], tracks)

    assert len(signals) == 40 * FPS
    assert signals.near[151] < .01 and signals.near[181] > .5
    assert signals.opening[181] > .5
    assert signals.drag_x[300] == pytest.approx(.5)
    assert signals.turn[300] == pytest.approx(90)
    assert signals.flying[300] and not signals.flying[30 * FPS]
    assert analyse(signals).airborne[300]


def test_flow_returns_tracked_points_without_reading_the_voltage(sample_video: Path, ffmpeg_binaries) -> None:
    pts = np.arange(40 * 30) / 30
    tracks: list = []
    flow = compute_flow(ffmpeg_binaries[0], sample_video, pts, voltage=None, tracks=tracks)
    assert tracks and all(points.shape[1] == 4 for _, _, points in tracks)
    assert {t0 for t0, _, _ in tracks} <= set(flow[:, 0])
    np.testing.assert_array_equal(flow, compute_flow(ffmpeg_binaries[0], sample_video, pts, voltage=VoltageReader()))


def test_cli_passes_the_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("output_dir: output\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(shorts, "make_shorts", lambda cfg, name, **options: calls.append((name, options)) or [])
    monkeypatch.setattr(shorts, "make_compilation", lambda cfg, names, **options: calls.append((names, options)) or "out.mp4")
    assert cli.main(["shorts", "a", "--min-score", "4", "--crashes", "--config", str(config)]) == 0
    assert cli.main(["compilation", "a", "b", "--length", "60", "--name", "x", "--config", str(config)]) == 0
    for _, options in calls:
        options.pop("observer")
    assert calls == [("a", {"min_score": 4, "crashes": True}),
                     (["a", "b"], {"length": 60, "min_score": 3, "name": "x"})]
    assert cli.main(["shorts", "a", "--min-score", "0", "--config", str(config)]) == 1
    capsys.readouterr()
