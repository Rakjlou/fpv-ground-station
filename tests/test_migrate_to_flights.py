"""The migration runs on the only copies of real flights: check what it leaves alone as much as what it writes."""
import json
from dataclasses import asdict
from pathlib import Path
from runpy import run_path

import pytest

from fpv_ground_station.config import MIGRATION_NEEDED, Config, load_config
from fpv_ground_station.errors import FpvError
from fpv_ground_station.state import State, file_sha256, load_state, logs_digest, render_settings

migrate = run_path(str(Path(__file__).parents[1] / "scripts" / "migrate_to_flights.py"))["migrate"]


@pytest.fixture
def old(tmp_path: Path) -> Path:
    """An installation of the previous version, with CRLF line endings as on Windows."""
    config = tmp_path / "config.yaml"
    config.write_bytes('# mine\r\nstate_file: state.json           # note\r\nstart_index: 30\r\n'.encode())
    for name, content in (("videos/flight/PICT1.AVI", b"new"), ("videos/flight/blackbox.bbl", b"logs"),
                          ("videos/PICT2.AVI", b"pending"), ("done/old/PICT1.AVI", b"published"),
                          ("output/flight_PICT1.mov", b"render"), ("output/PICT2.mov", b"render")):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def sidecar(name, source, cursor):
        (tmp_path / "output" / f"{name}.json").write_text(json.dumps({
            "version": 1, "source_sha256": file_sha256(tmp_path / "videos" / source), "audio_cursor": cursor,
            "tracks": [{"file": "A.mp3", "title": "A ©", "artist": "Test"}], "chapters": "", "output_duration": 4.0,
            "timeline": {"keep": [[0, 100]], "n_source": 200, "fps": 25}, "size": 6, "settings": render_settings(Config()),
        }), encoding="utf-8")

    sidecar("flight_PICT1", "flight/PICT1.AVI", 9)
    sidecar("PICT2", "PICT2.AVI", 5)
    sidecar("gone", "PICT2.AVI", 5)
    entry = {"title": "Flight", "youtube_id": "id", "tracks": [], "uploaded_at": "2026-12-01T10:00:00+01:00"}
    (tmp_path / "state.json").write_text(json.dumps({"version": 1, "audio_cursor": 7, "videos": {
        # The oldest records have no thumbnail_set.
        file_sha256(tmp_path / "done/old/PICT1.AVI"): {**entry, "source": "old/PICT1.AVI", "index": 30,
                                                       "playlist_item_id": "entry"},
        file_sha256(tmp_path / "videos/PICT2.AVI"): {**entry, "source": "PICT2.AVI", "index": 31,
                                                     "playlist_item_id": None, "thumbnail_set": True},
    }}), encoding="utf-8")
    return config


def _files(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root).as_posix()): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_migration_moves_uploads_and_renders_and_touches_no_media(old: Path, capsys) -> None:
    root = old.parent
    before = _files(root)
    with pytest.raises(FpvError, match="migrate_to_flights"):
        load_config(old)

    migrate(old)

    cfg = load_config(old)
    state = load_state(cfg.flights_dir)
    published, pending, new = (state.flights[file_sha256(root / name)]
                               for name in ("done/old/PICT1.AVI", "videos/PICT2.AVI", "videos/flight/PICT1.AVI"))
    assert len(state.flights) == 3 and state.audio_cursor == 9
    assert published.upload.index == 30 and not published.upload.thumbnail_set and published.render is None
    assert published.source == "old/PICT1.AVI" and published.upload.playlist_item_id == "entry"
    assert pending.upload.pending == "playlist addition" and pending.audio_cursor == 7
    assert pending.render.timeline.n_output == 100
    assert new.upload is None and new.render.matches_settings(cfg) and new.source == "flight/PICT1.AVI"
    assert new.render.logs == logs_digest([root / "videos/flight/blackbox.bbl"])
    assert asdict(new.render.tracks[0]) == {"file": "A.mp3", "title": "A ©", "artist": "Test"}

    text = old.read_bytes().decode()
    assert text.startswith("# mine\r\nflights_dir: flights ") and text.endswith("\r\nstart_index: 30\r\n")
    replaced = {"config.yaml", "state.json", "output/flight_PICT1.json", "output/PICT2.json"}
    after = _files(root)
    assert {name: data for name, data in before.items() if name not in replaced} == {
        name: data for name, data in after.items()
        if name != "config.yaml" and not name.startswith(("flights/", "migration-backup/"))
    }
    for name in replaced:
        assert after[f"migration-backup/{Path(name).name}"] == before[name]
    assert "gone.json" in capsys.readouterr().out

    migrate(old)
    assert _files(root) == after
    assert "Nothing to migrate" in capsys.readouterr().out


@pytest.mark.parametrize("failure", ["records", "moves", "config"])
def test_interrupted_migration_can_start_again(old: Path, monkeypatch, failure: str) -> None:
    names = migrate.__globals__
    calls = []

    def fail_at(count, function):
        def wrapped(*args, **kwargs):
            calls.append(args)
            if len(calls) == count:
                raise OSError("Interrupted")
            return function(*args, **kwargs)
        return wrapped

    with monkeypatch.context() as patch:
        if failure == "records":
            patch.setattr(State, "update", fail_at(2, State.update))
        elif failure == "moves":
            patch.setattr(names["shutil"], "move", fail_at(2, names["shutil"].move))
        else:
            patch.setitem(names, "write_text_atomic", fail_at(1, names["write_text_atomic"]))
        with pytest.raises(OSError, match="Interrupted"):
            migrate(old)
    with pytest.raises(FpvError, match="migrate_to_flights"):
        load_config(old)

    migrate(old)
    state = load_state(load_config(old).flights_dir)
    assert len(state.uploads) == 2 and state.audio_cursor == 9
    assert sum(flight.render is not None for flight in state.flights.values()) == 2


@pytest.mark.parametrize("damage", ["{", '{"version": 2}', '{"version": 1, "audio_cursor": 0, "videos": {"abc": {}}}'])
def test_unreadable_state_changes_nothing(old: Path, damage: str) -> None:
    (old.parent / "state.json").write_text(damage, encoding="utf-8")
    before = _files(old.parent)
    with pytest.raises(FpvError):
        migrate(old)
    assert _files(old.parent) == before


def test_default_state_file_also_requires_the_migration(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("{}", encoding="utf-8")
    assert load_config(config).flights_dir == tmp_path / "flights"
    (tmp_path / "state.json").write_text('{"version": 1, "audio_cursor": 0, "videos": {}}', encoding="utf-8")
    with pytest.raises(FpvError) as exc:
        load_config(config)
    assert str(exc.value) == MIGRATION_NEEDED
    migrate(config)
    assert load_config(config)
