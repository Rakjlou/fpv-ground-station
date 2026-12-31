import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from fpv_ground_station import cli, shorts
from fpv_ground_station.config import Config
from fpv_ground_station.console import JobObserver
from fpv_ground_station.errors import FpvError
from fpv_ground_station.flightdata import Flight, body_to_earth
from fpv_ground_station.highlights import Analysis, Event, Moment, Sequence, analyse
from fpv_ground_station.media import count_video_packets, probe
from fpv_ground_station.osd_voltage import VoltageReader
from fpv_ground_station.overlay import FPS, OverlayRenderer
from fpv_ground_station.portrait import FLIGHT_LIMIT, PIPE_H, STRIP_W, VOLUME_SIZE, Cut, PortraitFrames, Telemetry
from fpv_ground_station.portrait import _poses, _volume_centres, world_points
from fpv_ground_station.plans import CompilationPlan, load_compilations, load_flight_plans, save_compilation
from fpv_ground_station.shorts import find_flights, make_compilation, make_shorts, plan_measured_flight, render_clip, search_beside_render
from fpv_ground_station.signals import _camera_rotation, _rays, load_signals, measure, save_signals
from fpv_ground_station.state import State, Upload, file_sha256
from fpv_ground_station.sync import ClockModel, SyncError, compute_flow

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
def analysed(library: Config, sample_video: Path, sample_tracks, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    """Two flights whose measurements are already in the cache, one of them on YouTube."""
    library.tracks_file = tmp_path / "tracks.yaml"
    library.tracks_file.write_text(yaml.safe_dump({"tracks": [asdict(track) for track in sample_tracks[1]]}), encoding="utf-8")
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


def test_shorts_have_music_and_name_their_full_flight(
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
    stream, audio = probe(ffmpeg_binaries[1], outputs[0])["streams"]
    assert (stream["codec_name"], stream["width"], stream["height"]) == ("h264", 960, 720)
    assert audio["codec_name"] == "aac" and float(audio["duration"]) == pytest.approx(5, abs=.05)
    assert count_video_packets(ffmpeg_binaries[1], outputs[0]) == 5 * FPS
    track, = manifest["tracks"]
    assert track["artist"] == "Test"
    assert records == {path: path.read_bytes() for path in analysed.flights_dir.iterdir()}

    # A higher threshold removes the clip that no longer qualifies.
    assert make_shorts(analysed, "flight_1", min_score=3.5) == outputs[:1]
    assert not outputs[1].exists() and not outputs[1].with_suffix(".json").exists()


def test_flight_without_highlights_writes_nothing(analysed: Config, ffmpeg_binaries) -> None:
    analysed.tracks_file.unlink()
    assert make_shorts(analysed, "flight_2", min_score=3) == []


def test_compilation_switches_music_at_the_picture_cut(
    analysed: Config, ffmpeg_binaries, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shorts, "find_sequences", two_sequences)
    monkeypatch.setattr(shorts, "find_moments", lambda analysis, sequence, flight: [
        Moment(flight, sequence.start, sequence.end, sequence.type, sequence.score)])
    output = make_compilation(analysed, ["flight_*"], length=100, min_score=3.5, name="day")
    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    parts = manifest["parts"]
    assert [(part["source"], part["output_start"], part["youtube_id"]) for part in parts] == [
        ("flight_1/PICT0001.AVI", 0, "abc"), ("flight_2/PICT0001.AVI", 4, None)]
    assert count_video_packets(ffmpeg_binaries[1], output) == 8 * FPS
    assert [part["track"] for part in parts] == [track["file"] for track in manifest["tracks"]]
    assert parts[0]["track"] != parts[1]["track"]

    rate = 48000
    pcm = subprocess.check_output([ffmpeg_binaries[0], "-v", "error", "-i", output, "-map", "0:a:0",
                                   "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"])
    samples = np.frombuffer(pcm, dtype="<f4")
    for (start, end), part in zip([(3.7, 3.9), (4.1, 4.3)], parts, strict=True):
        sound = samples[round(start * rate):round(end * rate)]
        peak = np.argmax(abs(np.fft.rfft(sound))) * rate / len(sound)
        assert peak == pytest.approx(int(part["track"].split()[1]), abs=5)
    assert np.std(samples[round(7.85 * rate):round(7.95 * rate)]) < np.std(samples[4 * rate:5 * rate]) / 5

    with pytest.raises(FpvError, match="Invalid name"):
        make_compilation(analysed, ["flight_1"], length=60, min_score=3, name="../day")
    with pytest.raises(FpvError, match="No moment"):
        make_compilation(analysed, ["flight_1"], length=60, min_score=9)


def test_portrait_compilation_uses_exact_frames_and_handles_a_missing_clock(
    analysed: Config, ffmpeg_binaries, monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = np.arange(0, 40, .01)
    n = len(t)
    flight = Flight(
        t=t, gyro=np.zeros((n, 3)), sticks=np.tile([0.3, .5, -.8, 0], (n, 1)), quat=np.zeros((n, 3)),
        motor=None, rpm=None, rate=np.zeros(n), gforce=np.ones(n), amps=None, volts=None, dbm=None,
        acc=np.column_stack((np.sin(t), np.zeros(n), np.ones(n))),
    )

    def align_flight(cfg, item, *args):
        if item.folder.name == "flight_2":
            raise SyncError("No matching clock.")
        return [flight], ClockModel(0, 0), 40.0

    monkeypatch.setattr(shorts, "_align_flight", align_flight)
    monkeypatch.setattr(shorts, "find_sequences", two_sequences)
    monkeypatch.setattr(shorts, "find_moments", lambda analysis, sequence, flight: [
        Moment(flight, 5.017, 5.401, sequence.type, sequence.score)])
    output = make_compilation(analysed, ["flight_*"], length=60, min_score=3.5, vertical=True, name="day")
    assert output == analysed.output_dir / "shorts" / "vertical" / "day.mp4"
    _, ffprobe = ffmpeg_binaries
    stream, audio = probe(ffprobe, output)["streams"]
    assert (stream["width"], stream["height"], stream["r_frame_rate"]) == (720, 1280, f"{FPS}/1")
    assert audio["codec_name"] == "aac" and float(audio["duration"]) == pytest.approx(22 / FPS, abs=.05)
    assert count_video_packets(ffprobe, output) == 22
    manifest = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["duration"] == .733
    assert [(p["start"], p["end"], p["output_start"]) for p in manifest["parts"]] == [
        (5.033, 5.4, 0), (5.033, 5.4, .367)]

    clock = ClockModel(0, 0)
    telemetry = Telemetry([flight], clock, OverlayRenderer([flight], clock, 40, style="osd"))
    frames = PortraitFrames([Cut(Path("a.avi"), 151, 162, telemetry), Cut(Path("b.avi"), 151, 162, None)])

    def layers(index):
        return np.frombuffer(frames.render(index), dtype=np.uint8).reshape(PIPE_H, STRIP_W, 4)

    assert layers(10)[VOLUME_SIZE[1]:, :, 3].any()
    assert not layers(11)[VOLUME_SIZE[1]:].any()
    assert layers(11)[:VOLUME_SIZE[1], :, 3].any()  # The volume guides are still visible.
    assert not np.array_equal(layers(0)[:VOLUME_SIZE[1]], layers(11)[:VOLUME_SIZE[1]])


def test_portrait_volume_follows_a_long_dive_with_world_fixed_points() -> None:
    path = np.linspace([0., 0., 0.], [-12., 0., -9.], 90)
    centres = _volume_centres(path)
    np.testing.assert_array_equal(centres[:4], np.zeros((4, 3)))
    assert centres[-1, 0] < -9 and centres[-1, 2] < -7
    assert np.all(np.abs(path - centres) <= FLIGHT_LIMIT + 1e-12)
    local0, _ = world_points(centres[0])
    local1, _ = world_points(centres[12])
    origin = np.flatnonzero(np.isclose(local1 + centres[12], 0).all(axis=1)).item()
    assert np.isclose(local0, 0).all(axis=1).any() and local1[origin, 2] > 0


def test_portrait_volume_follows_a_small_descent_without_centring_the_drone() -> None:
    path = np.linspace([0., 0., 0.], [0., 0., -.65], 60)
    centres = _volume_centres(path)
    assert centres[10, 2] == 0
    assert centres[-1, 2] < -.15
    assert path[-1, 2] - centres[-1, 2] < -.35


@pytest.mark.parametrize("pitch", [28, 67])
def test_portrait_uses_drag_to_keep_a_steady_glide_moving(pitch: int) -> None:
    t = np.arange(0, 11, .01)
    n = len(t)
    quat = np.tile([0., np.sin(np.deg2rad(pitch) / 2), 0.], (n, 1))
    # At steady speed the accelerometer reads 1 g upwards in Earth coordinates.
    acceleration = body_to_earth(quat)[:, 2, :]
    flight = Flight(t, np.zeros((n, 3)), None, quat, None, None, np.zeros(n), np.ones(n), None, None, None,
                    acc=acceleration)
    _, points = _poses(flight, ClockModel(0., 0.), 0, FPS * 10)
    travel = points[-1] - points[-FPS]
    if pitch == 67:
        assert travel[2] < -4
    else:
        assert travel[0] > 2
        assert travel[2] == pytest.approx(0, abs=1e-8)


def test_shorts_reuse_a_cached_clock_only_for_the_same_logs(library: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = add_flight(library.done_dir, "flight")
    item, = find_flights(library, [str(folder)])
    calls = []
    clock = ClockModel(0, 1)
    monkeypatch.setattr(shorts, "video_duration", lambda *args: 40.)
    monkeypatch.setattr(shorts, "load_cycles", lambda *args, **kwargs: [[]])
    monkeypatch.setattr(shorts, "measure_clocks", lambda *args, **kwargs: calls.append(item.video) or [clock])
    binaries = Path("ffmpeg"), Path("ffprobe")
    for logs in ("old", "old", "new"):
        assert shorts._align_flight(library, item, "digest", logs, None, binaries, shorts.JobObserver()) == ([], clock, 40.)
    assert calls == [item.video, item.video]
    assert not library.flights_dir.exists()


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
    assert cli.main(["shorts", "a", "--min-score", "4", "--crashes", "--vertical", "--config", str(config)]) == 0
    assert cli.main(["compilation", "a", "b", "--length", "60", "--name", "x", "--config", str(config)]) == 0
    for _, options in calls:
        options.pop("observer")
    assert calls == [("a", {"min_score": 4, "crashes": True, "vertical": True}),
                     (["a", "b"], {"length": 60, "min_score": 3, "name": "x", "vertical": False})]
    assert cli.main(["shorts", "a", "--min-score", "0", "--config", str(config)]) == 1
    capsys.readouterr()


def test_plan_of_a_measured_flight_and_its_render(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shorts, "find_sequences", two_sequences)
    item, = find_flights(analysed, ["flight_1"])
    digest = file_sha256(item.video)
    assert plan_measured_flight(analysed, item, digest)
    plan = load_flight_plans(analysed)[digest]
    assert plan.best == 4 and [(cut.type, cut.start, cut.end) for cut in plan.shorts][0] == ("gap", 4, 9)
    # The command line names the same clip, so its video and its upload belong to this short.
    monkeypatch.setattr(shorts, "_render_clip", lambda cfg, name, kind, planned, *a, **k: [cut.frames for cut in planned])
    assert render_clip(analysed, "x", "sequence", plan.shorts[:1], [item]) == [plan.shorts[0].frames]
    (analysed.flights_dir / "shorts" / "plans" / f"{digest}.json").write_text("{", encoding="utf-8")
    assert load_flight_plans(analysed) == {}

    monkeypatch.setattr(shorts, "load_signals", lambda path, key: None)
    assert not plan_measured_flight(analysed, item, digest)


def test_compilation_plan_round_trip(tmp_path: Path) -> None:
    cfg = Config(flights_dir=tmp_path)
    assert load_compilations(cfg) == []
    plan = CompilationPlan("day", ("a" * 64, "b" * 64), 60)
    save_compilation(cfg, plan)
    assert load_compilations(cfg) == [plan]
    (tmp_path / "compilations" / "day.json").write_text("[]", encoding="utf-8")
    with pytest.raises(FpvError):
        load_compilations(cfg)


def test_search_beside_a_render_never_stops_it(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    item, = find_flights(analysed, ["flight_1"])
    digest = file_sha256(item.video)
    messages: list[str] = []
    observer = JobObserver()
    observer.message = messages.append
    context = analysed, item, digest, ([], None, 0), [], (Path("ffmpeg"), Path("ffprobe")), observer
    monkeypatch.setattr(shorts, "find_sequences", two_sequences)
    with search_beside_render(*context):
        pass
    assert len(load_flight_plans(analysed)[digest].shorts) == 2 and "2 short(s)" in messages[-1]

    def broken(signals):
        raise ValueError("no motion")

    monkeypatch.setattr(shorts, "analyse", broken)
    with search_beside_render(*context):
        pass
    assert "No search for shorts: no motion" in messages[-1]
    with pytest.raises(RuntimeError, match="render failed"), search_beside_render(*context):
        raise RuntimeError("render failed")
