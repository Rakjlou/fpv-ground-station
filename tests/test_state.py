import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

from fpv_ground_station import state as state_module
from fpv_ground_station.errors import FpvError
from fpv_ground_station.state import (
    FlightRecord, RenderTrack, SavedRender, SavedSync, State, Upload, file_sha256, load_state, logs_digest,
)
from fpv_ground_station.sync import ClockModel
from fpv_ground_station.trim import Timeline

SETTINGS = {"overlay_style": "osd", "trim_idle": True, "audio_mode": "random", "crossfade_seconds": 5,
            "fade_out_seconds": 3, "audio_bitrate": "192k", "aspect": "4:3"}
FULL, UPLOADED = "a" * 64, "b" * 64


@pytest.fixture
def state(tmp_path: Path) -> State:
    timeline = Timeline(((0, 100), (200, 300)), 400, 25)
    return State(tmp_path / "flights", {
        FULL: FlightRecord(
            "flight/PICT0048.AVI", 7,
            SavedSync(1, "logs", [None, {"drift": 0.1 + 0.2, "offset": -1 / 3, "curve": 1e-9}]),
            SavedRender("logs", [RenderTrack("Echo ©.mp3", "Echo ©", "Waves")], "0:00 Intro", 8.0, timeline, 12, SETTINGS),
            Upload(25, "Flight #25", "abc123", None, ["Echo ©.mp3"], "2026-11-28T17:00:00+01:00"),
        ),
        UPLOADED: FlightRecord("PICT0049.AVI", upload=Upload(26, "Flight #26", "def456", "PLI123", [], "")),
    })


def _save(state: State) -> None:
    for digest, flight in state.flights.items():
        State(state.directory).update(digest, **vars(flight))


def _edit(state: State, digest: str, part: str, **changes) -> None:
    path = state.directory / f"{digest}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data[part].update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_records_round_trip_with_exact_clocks(state: State) -> None:
    assert load_state(state.directory) == State(state.directory)
    _save(state)
    assert load_state(state.directory) == state
    assert state.audio_cursor == 7 and list(state.uploads) == [FULL, UPLOADED]
    assert "Echo ©.mp3" in (state.directory / f"{FULL}.json").read_text(encoding="utf-8")
    assert sorted(path.stem for path in state.directory.iterdir()) == [FULL, UPLOADED]


@pytest.mark.parametrize(("part", "change"), [
    ("sync", {"clocks": [{"drift": 0.0, "offset": "1", "curve": 0.0}]}), ("sync", {"clocks": [{"offset": 1.0}]}),
    ("sync", {"clocks": 3}), ("sync", {"unknown": 1}),
    ("render", {"size": 0}), ("render", {"settings": {}}), ("render", {"tracks": []}), ("render", {"output_duration": 9}),
])
def test_unreadable_parts_that_can_be_computed_again_are_ignored(state: State, part: str, change: dict) -> None:
    _save(state)
    _edit(state, FULL, part, **change)
    setattr(state.flights[FULL], part, None)
    assert load_state(state.directory) == state


@pytest.mark.parametrize("change", [{"thumbnail_set": "true"}, {"index": "25"}, {"unknown": 1}, {"tracks": None}])
def test_an_unreadable_upload_is_an_error(state: State, change: dict) -> None:
    _save(state)
    _edit(state, FULL, "upload", **change)
    with pytest.raises(FpvError, match="Invalid flight record"):
        load_state(state.directory)


@pytest.mark.parametrize(("content", "message"), [
    ('{"version":', "Cannot read"), ('{"version": 2}', "Unknown version"), ('{"version": true}', "Unknown version"),
    ("[]", "Unknown version"), ('{"version": 1}', "Invalid flight record"),
])
def test_an_unreadable_record_is_an_error(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / f"{FULL}.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(FpvError, match=message):
        load_state(tmp_path)
    assert path.read_text(encoding="utf-8") == content


def test_saving_never_erases_an_upload_made_by_another_process(state: State) -> None:
    _save(state)
    stale = State(state.directory, {FULL: FlightRecord("flight/PICT0048.AVI")})
    stale.update(FULL, audio_cursor=9)
    saved = load_state(state.directory).flights[FULL]
    assert saved.upload == state.flights[FULL].upload and saved.audio_cursor == 9


def test_replace_failure_preserves_the_record(state: State, monkeypatch: pytest.MonkeyPatch) -> None:
    _save(state)
    path = state.directory / f"{FULL}.json"
    original = path.read_bytes()
    updated = replace(state.flights[FULL], audio_cursor=8)

    def fail_replace(source: Path, destination: Path) -> None:
        assert source.parent == path.parent and destination == path
        assert json.loads(source.read_text(encoding="utf-8")) == json.loads(json.dumps(asdict(updated)))
        raise OSError("Simulated replacement failure")

    monkeypatch.setattr(state_module.os, "replace", fail_replace)
    with pytest.raises(FpvError, match="Simulated replacement failure"):
        state.update(FULL, audio_cursor=8)
    assert state.audio_cursor == 7
    assert path.read_bytes() == original
    assert len(list(state.directory.iterdir())) == 2


def test_digests(tmp_path: Path) -> None:
    path = tmp_path / "sample.avi"
    path.write_bytes(b"abc")
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert file_sha256(path) == logs_digest([path]) == digest
    assert logs_digest([]) == ""
    assert logs_digest([path, path]) == f"{digest}-{digest}"


def test_clock_fields_match_the_model() -> None:
    # The set is written out in state.py because importing the sync loads OpenCV.
    assert {field.name for field in fields(ClockModel)} == state_module._CLOCK_KEYS
