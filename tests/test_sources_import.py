import signal
import struct
from dataclasses import replace
from functools import partial
from pathlib import Path
from subprocess import CompletedProcess
from threading import Barrier, Event, get_ident

import pytest
import serial

from fpv_ground_station import importer, msp as msp_module
from fpv_ground_station.config import Config, render_description
from fpv_ground_station.errors import FpvError
from fpv_ground_station.media import natural_key
from fpv_ground_station.msp import _crc8_dvb_s2, Msp, MspDisconnected, MspError
from fpv_ground_station.sources import discover, output_name, scan

from test_blackbox import build_log


def make_cfg(tmp_path: Path) -> Config:
    cfg = Config(videos_dir=tmp_path / "videos", done_dir=tmp_path / "done")
    cfg.videos_dir.mkdir()
    return cfg


def touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_discover_files_and_flight_folders(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    touch(cfg.videos_dir / "PICT2.AVI")
    touch(cfg.videos_dir / "notes.txt")
    touch(cfg.videos_dir / "flight_b" / "PICT0001.AVI")
    touch(cfg.videos_dir / "flight_b" / "btfl_001.bbl")
    touch(cfg.videos_dir / "flight_b" / "padding.txt")
    touch(cfg.videos_dir / "flight_a" / "PICT0001.AVI")
    touch(cfg.videos_dir / "flight_a" / "PICT0002.AVI")
    (cfg.videos_dir / "empty").mkdir()

    sources, notes = discover(cfg)
    assert [(s.relative, len(s.logs)) for s in sources] == [
        ("flight_a/PICT0001.AVI", 0), ("flight_a/PICT0002.AVI", 0), ("flight_b/PICT0001.AVI", 1), ("PICT2.AVI", 0)]
    assert [s.output_name for s in sources] == ["flight_a_PICT0001", "flight_a_PICT0002", "flight_b_PICT0001", "PICT2"]
    assert notes == ["empty: skipped folder with no video files"]
    assert output_name("flight_b/PICT0001.AVI") == "flight_b_PICT0001"


def test_discover_ignores_hidden_entries(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    touch(cfg.videos_dir / "._PICT0001.AVI")
    touch(cfg.videos_dir / ".DS_Store")
    touch(cfg.videos_dir / ".flight" / "blackbox.bbl")
    folder = cfg.videos_dir / "flight"
    video = touch(folder / "PICT0001.AVI")
    log = touch(folder / "blackbox.bbl")
    touch(folder / "._PICT0001.AVI")
    touch(folder / "._blackbox.bbl")
    touch(folder / ".DS_Store")
    (folder / ".metadata").mkdir()

    sources, notes = discover(cfg)

    assert [(s.video, s.folder, s.logs) for s in sources] == [(video, folder, [log])]
    assert notes == []


@pytest.mark.parametrize("videos", [0, 2])
def test_discover_rejects_inconsistent_flight_folder(tmp_path: Path, videos: int) -> None:
    cfg = make_cfg(tmp_path)
    touch(cfg.videos_dir / "PICT1.AVI")
    for k in range(videos):
        touch(cfg.videos_dir / "flight" / f"PICT000{k}.AVI")
    touch(cfg.videos_dir / "flight" / "btfl_001.bbl")
    with pytest.raises(FpvError, match="Nothing was processed") as exc:
        discover(cfg)
    if videos:
        assert "fpv-ground-station link flight" in str(exc.value)


def test_scan_returns_usable_sources_alongside_link_folders_and_errors(tmp_path, monkeypatch) -> None:
    cfg = make_cfg(tmp_path)
    ready = touch(cfg.videos_dir / "PICT1.AVI")
    linkable = cfg.videos_dir / "linkable"
    touch(linkable / "PICT1.AVI")
    touch(linkable / "PICT2.AVI")
    touch(linkable / "blackbox.bbl")
    invalid = cfg.videos_dir / "no-video"
    touch(invalid / "blackbox.bbl")
    blocked = cfg.videos_dir / "blocked"
    blocked.mkdir()
    (cfg.videos_dir / "empty").mkdir()
    iterdir = Path.iterdir

    def read(path):
        if path == blocked:
            raise PermissionError("test folder is unreadable")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", read)
    result = scan(cfg)
    assert [item.video for item in result.sources] == [ready]
    assert result.needs_link == [linkable]
    assert result.notes == ["empty: skipped folder with no video files"]
    assert list(result.errors) == [blocked, invalid]
    assert "unreadable" in str(result.errors[blocked])
    assert "no video" in str(result.errors[invalid])
    with pytest.raises(FpvError, match="unreadable"):
        discover(cfg)


def test_scan_reports_an_unavailable_videos_directory(tmp_path: Path) -> None:
    cfg = Config(videos_dir=tmp_path / "missing")
    result = scan(cfg)
    assert not result.sources and not result.notes and not result.needs_link
    assert "Cannot read videos folder" in str(result.errors[cfg.videos_dir])
    with pytest.raises(FpvError, match="Cannot read videos folder"):
        discover(cfg)


def test_description_places_chapters() -> None:
    cfg = Config()
    description = render_description(cfg, 25, [], "0:00 Intro\n0:12 Flight 1")
    assert description.endswith("\n\nChapters:\n0:00 Intro\n0:12 Flight 1\n")
    cfg.description_template = "{chapters}\n---\n{tracklist}"
    assert render_description(cfg, 25, [], "0:00 Intro").startswith("Chapters:\n0:00 Intro\n---")
    assert render_description(cfg, 25, []) == "\n---\n"


def test_description_places_flight_time() -> None:
    cfg = Config()
    seconds = 5 * 3600 + 42 * 60 + 59
    assert render_description(cfg, 25, [], "0:00 Intro", seconds).endswith(
        "\n\nTotal flight time: 5 h 42 min\n\nChapters:\n0:00 Intro\n")
    cfg.description_template = "{flight_time}\n{tracklist}"
    assert render_description(cfg, 25, [], flight_seconds=150) == "Total flight time: 2 min\n"
    assert render_description(cfg, 25, []) == "\n"
    cfg.description_template, cfg.flight_time_line = "{tracklist}", ""
    assert render_description(cfg, 25, [], flight_seconds=seconds) == ""


def test_macos_removable_roots_excludes_system_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    volumes = tmp_path / "Volumes"
    card = volumes / "DVR"
    card.mkdir(parents=True)
    (volumes / "folder").mkdir()
    try:
        (volumes / "Macintosh HD").symlink_to("/", target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks is not permitted on this system.")
    # Temporary folders are not mount points: simulate the card's mount, keep the real check for the rest.
    is_mount = Path.is_mount
    monkeypatch.setattr(Path, "is_mount", lambda path: path == card or is_mount(path))
    monkeypatch.setattr(importer.sys, "platform", "darwin")
    monkeypatch.setattr(importer, "MACOS_VOLUMES", volumes)

    assert importer._removable_roots() == [card]


def test_macos_removable_roots_missing_volumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(importer.sys, "platform", "darwin")
    monkeypatch.setattr(importer, "MACOS_VOLUMES", tmp_path / "missing")

    assert importer._removable_roots() == []


def test_find_dvr_videos_ignores_hidden_files(tmp_path: Path) -> None:
    card = tmp_path / "card"
    video = touch(card / "DCIM" / "100DSCIM" / "PICT0001.AVI")
    touch(video.with_name("._PICT0001.AVI"))
    touch(video.parent / ".DS_Store")

    assert importer.find_dvr_videos(Config(), card) == (card, [video])


# ------------------------------------------------------------------------------------------- MSP and import
class FakeSerial:
    """Simulate a Betaflight controller that replies to MSP v2 frames."""

    def __init__(self, flash: bytes):
        self.flash = bytearray(flash)
        self.pending = bytearray()
        self.timeout = 2.0
        self.erased = False
        self.closed = False

    def reset_input_buffer(self) -> None:
        self.pending.clear()

    def close(self) -> None:
        self.closed = True

    def write(self, frame: bytes) -> None:
        assert not self.closed
        assert frame[:3] == b"$X<"
        _, cmd, size = struct.unpack("<BHH", frame[3:8])
        payload = frame[8:8 + size]
        assert frame[8 + size] == _crc8_dvb_s2(frame[3:8 + size])
        if cmd == 2:
            reply = b"BTFL"
        elif cmd == 3:
            reply = bytes([26, 6, 0])
        elif cmd == 70:
            reply = struct.pack("<BIII", 3, 256, 16 << 20, len(self.flash))
        elif cmd == 71:
            address, length, _ = struct.unpack("<IHB", payload)
            data = bytes(self.flash[address:address + length])
            reply = struct.pack("<IHB", address, len(data), 0) + data
        elif cmd == 72:
            self.flash.clear()
            self.erased = True
            return  # no response during erase
        else:
            raise AssertionError(cmd)
        header = struct.pack("<BHH", 0, cmd, len(reply))
        self.pending += b"$X>" + header + reply + bytes([_crc8_dvb_s2(header + reply)])

    def read(self, n: int) -> bytes:
        data = bytes(self.pending[:n])
        del self.pending[:n]
        return data


def fake_msp(flash: bytes) -> Msp:
    msp = Msp.__new__(Msp)
    msp.serial = FakeSerial(flash)
    msp.port = "COM9"
    return msp


def test_msp_download_and_erase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fpv_ground_station.msp.time.sleep", lambda _: None)
    flash = bytes(range(256)) * 50
    msp = fake_msp(flash)
    assert msp.identify() == "BTFL 26.6.0"
    assert msp.flash_summary().used == len(flash)
    seen = []
    assert msp.download_flash(len(flash), lambda done, total: seen.append(done)) == flash
    assert seen[-1] == len(flash) and len(seen) == 4
    msp.erase_flash()
    assert msp.serial.erased and msp.flash_summary().used == 0


def test_unplugged_drone_stops_download_and_erase(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fpv_ground_station.msp.time.sleep", lambda _: None)
    msp = fake_msp(b"x" * 10_000)

    def gone(_: int) -> bytes:
        raise serial.SerialException("device disconnected")

    monkeypatch.setattr(msp.serial, "read", gone)
    with pytest.raises(MspDisconnected, match="Lost the connection"):
        msp.download_flash(10_000)
    with pytest.raises(MspDisconnected, match="Lost the connection"):
        msp.erase_flash()


@pytest.fixture
def import_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = make_cfg(tmp_path)
    card = tmp_path / "card"
    video = touch(card / "DCIM" / "100DSCIM" / "PICT0001.AVI", b"video" * 1000)
    log, _ = build_log()
    msp = fake_msp(log)
    monkeypatch.setattr(importer, "find_flight_controller", lambda port: (msp, "BTFL 26.6.0"))
    monkeypatch.setattr("fpv_ground_station.msp.time.sleep", lambda _: None)
    monkeypatch.setattr(Path, "is_mount", lambda _: False)
    monkeypatch.setattr(importer.subprocess, "run", lambda *args, **kwargs: pytest.fail("Unexpected diskutil call"))
    return cfg, card, video, msp, log


def test_opening_a_busy_port_raises_port_busy(monkeypatch) -> None:
    from errno import EBUSY

    def busy(*args, **kwargs):
        raise serial.SerialException(EBUSY, "Cannot open the fixture port")

    monkeypatch.setattr(serial, "Serial", busy)
    with pytest.raises(msp_module.PortBusy):
        Msp("fixture-port")


def test_import_copies_verifies_then_wipes(import_setup) -> None:
    cfg, card, video, msp, log = import_setup
    messages: list[str] = []
    result = importer.run_import(cfg, card=card, out=messages.append)
    folder = result.folder
    assert not result.needs_link
    assert folder.name.startswith("flight_")
    assert (folder / "PICT0001.AVI").read_bytes() == b"video" * 1000
    assert (folder / "blackbox.bbl").read_bytes() == log
    assert not video.exists()
    assert msp.serial.erased and msp.serial.closed
    assert "Drone: safe to unplug" in messages
    assert messages[-1] == f"Import complete: {folder}"


@pytest.mark.parametrize(("saved", "keep_flash"), [(False, False), (True, False), (True, True)])
def test_selected_import_deletes_only_selected_and_guards_flash(staged_flight, saved, keep_flash) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    skipped = touch(video.with_name("PICT0002.AVI"), b"new clip")
    if saved:
        touch(cfg.done_dir / "previous" / "2_101DSCIM_pict0002.avi", b"new clip")
    events = []
    log = dump.path.read_bytes()
    erased_flash = saved and not keep_flash
    result = importer.commit_import(cfg, [clip], dump, card=card, port=msp.port, erase=True,
                                    erase_flash=erased_flash, event=events.append, out=ignore)
    assert sorted(path.name for path in result.folder.iterdir()) == [video.name, "blackbox.bbl"]
    assert (result.folder / "blackbox.bbl").read_bytes() == log
    assert not result.needs_link
    assert not video.exists() and skipped.exists()
    assert msp.serial.erased is erased_flash
    assert events == [importer.ClipDeleted(video)] + ([importer.FlashEmpty()] if erased_flash else [])


def test_commit_rejects_an_off_card_original(staged_flight, tmp_path) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    other = touch(tmp_path / "outside.AVI", video.read_bytes())
    wrong = replace(clip, source=other, source_stamp=importer.file_stamp(other))
    with pytest.raises(FpvError, match="The card changed"):
        importer.commit_import(cfg, [wrong], dump, card=card, port=msp.port, erase=True, erase_flash=True)
    assert video.exists() and other.exists() and not msp.serial.erased and not msp.serial.closed
    assert list(cfg.videos_dir.iterdir()) == [clip.path.parent]


def test_already_imported_matches_visible_files_by_name_and_size_at_one_level(import_setup, monkeypatch) -> None:
    cfg, _, video, _, _ = import_setup
    other = touch(video.with_name("PICT0002.AVI"), b"b")
    touch(cfg.videos_dir / video.name, b"wrong size")
    touch(cfg.videos_dir / ".staging.part" / video.name, video.read_bytes())
    touch(cfg.done_dir / "outer" / "inner" / video.name, video.read_bytes())
    touch(cfg.done_dir / f"no-underscore{video.name}", video.read_bytes())
    touch(cfg.videos_dir / other.name, b"b")
    assert not importer.already_imported(cfg, video)
    assert importer.already_imported(cfg, other)
    folder = cfg.done_dir / "archive"
    touch(folder / f"100DSCIM_{video.name.lower()}", video.read_bytes())
    index = importer.imported_video_index(cfg)

    def unexpected_scan(_):
        pytest.fail("Re-read a directory for the same batch")

    monkeypatch.setattr(Path, "iterdir", unexpected_scan)
    assert importer.already_imported(cfg, video, index=index)
    assert importer.already_imported(cfg, other, index=index)


@pytest.mark.parametrize("fail", [False, True])
def test_reports_device_phases_at_safe_boundaries(staged_flight, monkeypatch, fail) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    monkeypatch.setattr(importer.sys, "platform", "darwin")
    monkeypatch.setattr(Path, "is_mount", lambda path: path == card)
    ejected = Event()
    phases = {device: [] for device in importer.Device}
    phase = importer.Phase

    def eject(args, **kwargs):
        ejected.set()
        return CompletedProcess(args, 0)

    def status(device, current):
        phases[device].append(current)
        if current == phase.SAFE:
            if device == importer.Device.CARD:
                assert ejected.is_set()
            else:
                assert msp.serial.closed and msp.serial.erased
        if current == phase.ERASING:
            flight, = cfg.videos_dir.glob("flight_*")
            assert importer.file_stamp(flight / video.name) == clip.stamp
            assert importer.file_stamp(flight / importer.BLACKBOX_NAME) == dump.stamp

    def fail_erase(**kwargs):
        raise MspError("Flash erase timed out")

    monkeypatch.setattr(importer.subprocess, "run", eject)
    commit = partial(importer.commit_import, cfg, [clip], dump, card=card, port=msp.port, erase=True,
                     erase_flash=True, status=status, out=ignore)
    if fail:
        monkeypatch.setattr(msp, "erase_flash", fail_erase)
        with pytest.raises(FpvError, match="Flash erase timed out"):
            commit()
    else:
        commit()
    assert not video.exists() and msp.serial.closed
    assert phases[importer.Device.CARD] == [phase.ERASING, phase.SAFE]
    assert phases[importer.Device.DRONE] == ([phase.ERASING] if fail else [phase.ERASING, phase.SAFE])


@pytest.mark.parametrize("fail", [False, True])
def test_probe_drone_reads_summary_and_always_closes(import_setup, monkeypatch, fail) -> None:
    _, _, _, msp, log = import_setup

    def find(port):
        assert port == msp.port
        return msp, "BTFL 26.6.0"

    def fail_summary():
        raise MspError("Cannot read flash")

    monkeypatch.setattr(importer, "find_flight_controller", find)
    if fail:
        monkeypatch.setattr(msp, "flash_summary", fail_summary)
        with pytest.raises(MspError, match="Cannot read flash"):
            importer.probe_drone(msp.port)
    else:
        identity, summary = importer.probe_drone(msp.port)
        assert identity == "BTFL 26.6.0" and summary.used == len(log)
    assert msp.serial.closed and not msp.serial.erased


def test_import_keep_leaves_sources(import_setup) -> None:
    cfg, card, video, msp, _ = import_setup
    importer.run_import(cfg, card=card, keep=True, out=lambda _: None)
    assert video.exists()
    assert not msp.serial.erased


def test_import_several_videos_and_preserves_case_insensitive_collisions(import_setup) -> None:
    cfg, card, video, msp, log = import_setup
    other = touch(card / "DCIM" / "101DSCIM" / "pict0001.avi", b"second")
    unique = touch(video.with_name("PICT0002.AVI"), b"third")
    ignore = touch(video.with_name("notes.txt"))
    result = importer.run_import(cfg, card=card, out=lambda _: None)
    paths = sorted(result.folder.iterdir(), key=lambda path: natural_key(path.name))

    assert [(path.name, path.read_bytes()) for path in paths] == [
        ("100DSCIM_PICT0001.AVI", b"video" * 1000),
        ("100DSCIM_PICT0002.AVI", b"third"),
        ("101DSCIM_pict0001.avi", b"second"),
        ("blackbox.bbl", log),
    ]
    assert all(not path.exists() for path in (video, other, unique))
    assert ignore.exists() and msp.serial.erased
    assert result.needs_link


def test_colliding_names_keep_nested_card_order_and_reserve_the_dump_name() -> None:
    videos = list(map(Path, [
        "DCIM/100DSCIM/BLACKBOX.BBL", "DCIM/100DSCIM/PICT1.AVI", "DCIM/101DSCIM/PICT2.AVI",
        "DCIM/nested/100DSCIM/pict1.avi",
    ]))
    names = importer._destination_names(videos)
    assert names == sorted(names, key=natural_key)
    assert len({name.casefold() for name in [*names, "blackbox.bbl"]}) == len(videos) + 1
    assert importer._destination_names(videos[:2]) == ["100DSCIM_BLACKBOX.BBL", "100DSCIM_PICT1.AVI"]


def test_import_keeps_everything_when_copy_check_fails(import_setup, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, card, video, msp, _ = import_setup
    monkeypatch.setattr(importer, "file_sha256", lambda path, **kwargs: "bad")
    with pytest.raises(FpvError, match="does not match"):
        importer.run_import(cfg, card=card, out=lambda _: None)
    assert video.exists() and not msp.serial.erased


def test_import_leaves_an_existing_empty_target_in_place(import_setup) -> None:
    cfg, card, video, msp, _ = import_setup

    def out(message):
        if message.startswith("Flight folder: "):
            Path(message.removeprefix("Flight folder: ")).mkdir()

    with pytest.raises(FpvError, match="Target already exists"):
        importer.run_import(cfg, card=card, out=out)

    folder, = cfg.videos_dir.iterdir()
    assert folder.name.startswith("flight_") and list(folder.iterdir()) == []
    assert video.exists() and not msp.serial.erased


def test_import_workers_overlap_and_verify_before_erasing(import_setup, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, card, video, msp, _ = import_setup
    synchronize = Barrier(2)
    copied = Event()
    flash_verified = Event()
    worker_ids = set()
    read_logs = importer.read_logs
    erase_flash = msp.erase_flash
    unlink = Path.unlink

    def progress(device):
        def update(done, total):
            worker_ids.add(get_ident())
            synchronize.wait(timeout=5)

        return update

    def out(message):
        if "Copy verified" in message:
            copied.set()
        if "decoding verified" in message:
            flash_verified.set()

    def verify(path, **kwargs):
        assert copied.wait(5)
        assert video.exists() and msp.serial.flash and not msp.serial.erased
        assert discover(cfg) == ([], [])
        return read_logs(path, **kwargs)

    def delete(path, *args, **kwargs):
        assert flash_verified.is_set()
        return unlink(path, *args, **kwargs)

    def erase(**kwargs):
        assert flash_verified.is_set() and not video.exists()
        erase_flash(**kwargs)

    monkeypatch.setattr(importer, "read_logs", verify)
    monkeypatch.setattr(Path, "unlink", delete)
    monkeypatch.setattr(msp, "erase_flash", erase)
    importer.run_import(cfg, card=card, out=out, progress=progress)
    assert len(worker_ids) == 2 and get_ident() not in worker_ids
    assert not video.exists() and msp.serial.erased


@pytest.mark.parametrize("failure", ["Video", "Blackbox", "Ctrl+C", "cancellation event"])
def test_interrupt_cancels_active_workers_and_joins_before_cleanup(
    import_setup, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    cfg, card, video, msp, log = import_setup
    msp.serial.flash.extend(b"\xff" * msp_module.CHUNK)
    monkeypatch.setattr(importer, "COPY_CHUNK", 1024)
    synchronize = Barrier(3 if failure in {"Ctrl+C", "cancellation event"} else 2)
    cancelled = Event()
    stopped = set()
    error = KeyboardInterrupt() if failure == "Ctrl+C" else FpvError(f"{failure} failed")

    def progress(device):
        def update(done, total):
            assert done < total  # Cancellation must stop the worker before its next chunk.
            synchronize.wait(timeout=5)
            if device.value == failure:
                raise error
            assert cancelled.wait(5)
            assert not msp.serial.closed
            assert list(cfg.videos_dir.iterdir())
        return update

    def watch(operation, name):
        def wrapped(*args, **kwargs):
            try:
                return operation(*args, **kwargs)
            except FpvError as exc:
                if str(exc) == "Import cancelled. Nothing was erased.":
                    stopped.add(name)
                raise
        return wrapped

    if failure in {"Ctrl+C", "cancellation event"}:
        wait = importer.wait

        def interrupt(futures, *, timeout, return_when=None):
            assert 0 < timeout <= 0.1
            if return_when is None:
                return wait(futures, timeout=timeout)
            synchronize.wait(timeout=5)
            if failure == "Ctrl+C":
                raise error
            cancelled.set()
            return wait(futures, timeout=timeout, return_when=return_when)
        monkeypatch.setattr(importer, "wait", interrupt)
    monkeypatch.setattr(importer, "_copy_verified", watch(importer._copy_verified, "Video"))
    monkeypatch.setattr(importer, "_download_logs", watch(importer._download_logs, "Blackbox"))

    monkeypatch.setattr(importer, "Event", lambda: cancelled)
    expected = KeyboardInterrupt if failure == "Ctrl+C" else importer.ImportFailure
    with pytest.raises(expected) as exc:
        importer.run_import(cfg, card=card, out=ignore, progress=progress)
    if failure == "cancellation event":
        assert str(exc.value) == "Import cancelled. Nothing was erased." and not exc.value.erased
    elif failure == "Ctrl+C":
        assert exc.value is error
    else:
        assert exc.value.__cause__ is error and not exc.value.erased
    assert stopped == {"Video", "Blackbox"} - {failure}
    assert list(cfg.videos_dir.iterdir()) == []
    assert video.exists() and msp.serial.flash.startswith(log) and not msp.serial.erased and msp.serial.closed


@pytest.mark.parametrize("when", ["before deletion", "after first deletion"])
def test_import_honors_ctrl_c_until_first_deletion(import_setup, when, request) -> None:
    cfg, card, video, msp, _ = import_setup
    # A shell can start background jobs with SIGINT ignored. Use the handler of a terminal run.
    request.addfinalizer(partial(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler)))
    second = touch(video.with_name("PICT0002.AVI"))
    interrupted = Event()

    def out(message):
        if (when == "before deletion" and message == "Preparing for the next flight"
                or when == "after first deletion" and message.startswith("    Deleted")):
            signal.raise_signal(signal.SIGINT)
            interrupted.set()

    if when == "after first deletion":
        assert importer.run_import(cfg, card=card, out=out).needs_link
        assert not video.exists() and not second.exists() and msp.serial.erased
    else:
        with pytest.raises(FpvError, match=r"^Import cancelled\. Nothing was erased\.$"):
            importer.run_import(cfg, card=card, out=out)
        assert video.exists() and second.exists() and not msp.serial.erased
        assert list(cfg.videos_dir.iterdir()) == []
    assert interrupted.is_set()


@pytest.mark.parametrize("when", ["before commit", "before deletion"])
def test_commit_honors_cancellation_until_first_deletion(staged_flight, when) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    cancelled = Event()
    if when == "before commit":
        cancelled.set()

    def status(_, phase):
        if phase == importer.Phase.ERASING:
            cancelled.set()

    with pytest.raises(importer.ImportFailure, match=r"^Import cancelled\. Nothing was erased\.$"):
        importer.commit_import(cfg, [clip], dump, card=card, port=msp.port, erase=True, erase_flash=True,
                               status=status, check_cancelled=stop_when(cancelled), out=ignore)
    assert cancelled.is_set() and video.exists() and not msp.serial.erased
    assert clip.path.exists() and dump.path.exists()
    assert list(cfg.videos_dir.iterdir()) == [clip.path.parent]


def test_import_without_video_keeps_nothing(import_setup) -> None:
    cfg, card, video, msp, _ = import_setup
    video.unlink()
    with pytest.raises(FpvError, match="No video on the SD card"):
        importer.run_import(cfg, card=card, out=lambda _: None)
    assert list(cfg.videos_dir.iterdir()) == []
    assert not msp.serial.erased


def test_failed_card_deletion_keeps_verified_copies_and_flash(import_setup, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, card, video, msp, log = import_setup
    second = touch(video.with_name("PICT0002.AVI"), b"second")
    unlink = Path.unlink

    def fail_one(path, *args, **kwargs):
        if path == second:
            raise PermissionError("test card is read-only")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_one)
    with pytest.raises(importer.ImportFailure, match="Cannot delete .*PICT0002.AVI") as exc:
        importer.run_import(cfg, card=card, out=lambda _: None)
    folder, = cfg.videos_dir.iterdir()
    assert exc.value.erased and f"Verified copies are in {folder}" in str(exc.value)
    assert not video.exists() and second.exists() and not msp.serial.erased
    assert (folder / video.name).read_bytes() == b"video" * 1000
    assert (folder / second.name).read_bytes() == b"second"
    assert (folder / "blackbox.bbl").read_bytes() == log


def test_import_without_blackbox_never_opens_drone(import_setup, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, card, video, _, _ = import_setup
    monkeypatch.setattr(importer, "find_flight_controller", lambda _: pytest.fail("Unexpected drone access"))
    messages = []
    folder = importer.run_import(cfg, card=card, no_blackbox=True, out=messages.append).folder
    assert [path.name for path in folder.iterdir()] == [video.name]
    assert not video.exists()
    assert not any("Drone:" in message for message in messages)


def test_import_empty_flash_has_no_dump_or_erase(import_setup) -> None:
    cfg, card, video, msp, _ = import_setup
    msp.serial.flash.clear()
    folder = importer.run_import(cfg, card=card).folder
    assert [path.name for path in folder.iterdir()] == [video.name]
    assert not video.exists() and not msp.serial.erased and msp.serial.closed


def test_import_invalid_blackbox_data_keeps_sources(import_setup) -> None:
    cfg, card, video, msp, log = import_setup
    msp.serial.flash[:] = log.replace(b"Data version:2", b"Data version:1")
    with pytest.raises(FpvError, match="Cannot read the downloaded blackbox logs"):
        importer.run_import(cfg, card=card)
    assert list(cfg.videos_dir.iterdir()) == []
    assert video.exists() and not msp.serial.erased and msp.serial.closed


def test_import_missing_drone_mentions_no_blackbox(import_setup, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, card, video, _, _ = import_setup

    def missing(port):
        raise MspError("No drone detected.")

    monkeypatch.setattr(importer, "find_flight_controller", missing)
    with pytest.raises(FpvError, match="No drone detected.*--no-blackbox"):
        importer.run_import(cfg, card=card)
    assert video.exists() and list(cfg.videos_dir.iterdir()) == []


def test_import_checks_combined_disk_space(import_setup, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, card, video, msp, log = import_setup
    second = touch(video.with_name("PICT0002.AVI"), b"second")
    needed = video.stat().st_size + second.stat().st_size + len(log)

    def disk_usage(path):
        assert path == cfg.videos_dir
        return type("DiskUsage", (), {"free": needed - 1})()

    monkeypatch.setattr(importer.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(importer, "_fill_flight_folder", lambda *args: pytest.fail("Unexpected device transfer"))
    with pytest.raises(FpvError, match=f"Not enough free space.*Need {needed:,} bytes"):
        importer.run_import(cfg, card=card)
    assert video.exists() and second.exists() and not msp.serial.erased and msp.serial.closed
    assert list(cfg.videos_dir.iterdir()) == []


@pytest.mark.parametrize("outcome", ["success", "failure", "unavailable", "not a mount", "Windows"])
def test_import_card_eject_messages(staged_flight, monkeypatch: pytest.MonkeyPatch, outcome: str) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    monkeypatch.setattr(importer.sys, "platform", "win32" if outcome == "Windows" else "darwin")
    monkeypatch.setattr(Path, "is_mount", lambda root: root == card and outcome != "not a mount")
    calls = []

    def eject(args, **kwargs):
        assert args == ["diskutil", "eject", str(card)]
        assert not video.exists() and not msp.serial.erased
        calls.append(args)
        if outcome == "unavailable":
            raise FileNotFoundError("diskutil")
        return CompletedProcess(args, int(outcome == "failure"), stdout="", stderr="card is busy")

    monkeypatch.setattr(importer.subprocess, "run", eject)
    messages = []
    phases = []
    importer.commit_import(cfg, [clip], dump, card=card, port=msp.port, erase=True, erase_flash=True,
                           out=messages.append, status=lambda device, phase: phases.append((device, phase)))
    assert bool(calls) == (outcome not in {"not a mount", "Windows"})
    assert ("SD card: safe to remove" in messages) == (outcome == "success")
    assert ((importer.Device.CARD, importer.Phase.SAFE) in phases) == (outcome == "success")
    assert ((importer.Device.CARD, importer.Phase.EJECT_REQUIRED) in phases) == (outcome != "success")
    assert ("SD card: eject it before removing it" in messages) == (outcome != "success")
    assert any("Warning: cannot eject" in message for message in messages) == (outcome in {"failure", "unavailable"})
    assert msp.serial.erased


def test_keep_ejects_verified_videos_while_blackbox_is_still_verifying(
    import_setup, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, card, video, msp, _ = import_setup
    monkeypatch.setattr(importer.sys, "platform", "darwin")
    monkeypatch.setattr(Path, "is_mount", lambda root: root == card)
    ejected = Event()
    read_logs = importer.read_logs

    def eject(args, **kwargs):
        folder, = cfg.videos_dir.iterdir()
        staged, = folder.glob("*.AVI")
        assert staged.read_bytes() == video.read_bytes()
        assert not msp.serial.closed
        ejected.set()
        return CompletedProcess(args, 0)

    def verify(path, **kwargs):
        assert ejected.wait(5)
        return read_logs(path, **kwargs)

    monkeypatch.setattr(importer.subprocess, "run", eject)
    monkeypatch.setattr(importer, "read_logs", verify)
    importer.run_import(cfg, card=card, keep=True)
    assert ejected.is_set() and video.exists() and not msp.serial.erased and msp.serial.closed


@pytest.mark.parametrize("change", ["extra", "empty", "previous", "changed"])
def test_single_flight_rechecks_before_erasing(staged_flight, change):
    cfg, card, video, msp, clip, dump = staged_flight
    if change == "empty":
        msp.serial.flash.clear()
    elif change == "extra":
        touch(video.with_name("PICT0002.AVI"), b"new")
    elif change == "previous":
        touch(cfg.done_dir / video.name, video.read_bytes())

    def status(device, phase):
        if change == "changed" and device == importer.Device.CARD and phase == importer.Phase.ERASING:
            video.write_bytes(b"replacement clip")

    with pytest.raises(FpvError):
        importer.commit_import(cfg, [clip], dump, card=card, port=msp.port, erase=True, erase_flash=True,
                               single_flight=True, status=status, out=ignore)
    assert video.exists() and not msp.serial.erased
    assert list(cfg.videos_dir.iterdir()) == [clip.path.parent]


@pytest.mark.parametrize("change", ["replaced", "removed"])
def test_import_keeps_card_and_flash_when_the_card_changes(import_setup, monkeypatch, change):
    cfg, card, video, msp, _ = import_setup
    second = touch(video.with_name("PICT0002.AVI"), b"second")

    commit = importer.commit_import

    def changed_card(*args, **kwargs):
        if change == "replaced":
            second.write_bytes(b"another card's clip")
        else:
            second.unlink()
        return commit(*args, **kwargs)

    monkeypatch.setattr(importer, "commit_import", changed_card)
    with pytest.raises(importer.ImportFailure, match="card changed during the import") as exc:
        importer.run_import(cfg, card=card)
    assert not exc.value.erased and video.exists() and not msp.serial.erased
    assert list(cfg.videos_dir.iterdir()) == []


def ignore(*_) -> None:
    pass


def stop_when(cancelled):
    def check():
        if cancelled.is_set():
            raise FpvError("Import cancelled.")
    return check


def stage_clip(video, folder):
    return importer.sync_clip(video, folder, progress=ignore, check_cancelled=ignore, status=ignore)


@pytest.fixture
def staged_flight(import_setup, monkeypatch):
    cfg, card, video, msp, log = import_setup
    folder = importer.reset_staging(cfg)
    clip = stage_clip(video, folder)
    flash = log + b"\xff" * (2 * msp_module.CHUNK)
    msp.serial.flash[:] = flash
    dump = importer.sync_flash(msp.port, folder, out=ignore, progress=ignore, check_cancelled=ignore, status=ignore)
    assert msp.serial.closed and not msp.serial.erased
    assert dump.source is None and dump.source_stamp is None
    assert dump.path.read_bytes() == flash
    assert dump.stamp == importer.file_stamp(dump.path) and dump.size == len(flash)
    reconnected = fake_msp(flash)
    monkeypatch.setattr(importer, "find_flight_controller", lambda port: (reconnected, "BTFL 26.6.0"))
    return cfg, card, video, reconnected, clip, dump


def test_reset_staging_clears_only_the_station_cache(import_setup) -> None:
    cfg, card, video, _, _ = import_setup
    stage = cfg.videos_dir / ".incoming"
    touch(stage / "old" / "partial.AVI")
    saved = touch(cfg.videos_dir / "flight_saved" / video.name)
    assert importer.reset_staging(cfg) == stage
    assert list(stage.iterdir()) == []
    waiting = touch(stage / "station_copy.AVI", b"waiting")

    importer.run_import(cfg, card=card, keep=True, no_blackbox=True, out=ignore)

    assert saved.exists() and waiting.read_bytes() == b"waiting"


@pytest.mark.parametrize("failure", ["cancelled", "hash", "changed", "space"])
def test_sync_clip_failure_cleans_up_only_its_own_file(import_setup, monkeypatch, failure) -> None:
    cfg, _, video, _, _ = import_setup
    folder = importer.reset_staging(cfg)
    staged = stage_clip(video, folder)
    assert staged.source == video and staged.source_stamp == importer.file_stamp(video)
    assert staged.stamp == importer.file_stamp(staged.path) and staged.size == video.stat().st_size
    original = video.read_bytes()
    cancelled = Event()

    def progress(done, total):
        if failure == "cancelled":
            cancelled.set()
        elif failure == "changed":
            video.write_bytes(b"new original")

    def check_cancelled():
        if cancelled.is_set():
            raise FpvError("Cancelled")

    message = {"cancelled": "Cancelled", "hash": "does not match", "changed": "original changed",
               "space": r"Not enough free space.*Need 5,000 bytes, have 0"}[failure]
    if failure == "hash":
        monkeypatch.setattr(importer, "file_sha256", lambda *args, **kwargs: "bad")
    elif failure == "space":
        monkeypatch.setattr(importer.shutil, "disk_usage", lambda _: type("DiskUsage", (), {"free": 0})())

    with pytest.raises(FpvError, match=message):
        importer.sync_clip(video, folder, progress=progress, check_cancelled=check_cancelled, status=ignore)

    assert list(folder.iterdir()) == [staged.path]
    assert staged.path.read_bytes() == original and video.exists()


@pytest.mark.parametrize("failure", ["invalid", "cancelled", "not ready", "space"])
def test_sync_flash_failure_cleans_up_and_closes(import_setup, monkeypatch, failure) -> None:
    cfg, _, _, msp, log = import_setup
    folder = importer.reset_staging(cfg)
    phases = []

    def progress(done, total):
        if failure == "cancelled":
            raise FpvError("Cancelled")

    if failure == "invalid":
        msp.serial.flash[:] = log.replace(b"Data version:2", b"Data version:1")
    elif failure == "not ready":
        summary = replace(msp.flash_summary(), ready=False)
        monkeypatch.setattr(msp, "flash_summary", lambda: summary)
    elif failure == "space":
        monkeypatch.setattr(importer.shutil, "disk_usage", lambda _: type("DiskUsage", (), {"free": 0})())
    message = {"invalid": "Cannot read the downloaded blackbox logs", "cancelled": "Cancelled",
               "not ready": "flash is not ready", "space": "Not enough free space"}[failure]

    with pytest.raises(FpvError, match=message):
        importer.sync_flash(msp.port, folder, out=ignore, progress=progress, check_cancelled=ignore,
                            status=lambda device, phase: phases.append(phase))

    assert list(folder.iterdir()) == []
    assert msp.serial.closed and not msp.serial.erased
    assert importer.Phase.VERIFIED not in phases
    assert (importer.Phase.SAFE in phases) == (failure != "not ready")


def test_commit_publishes_all_copies_before_erasing(staged_flight, monkeypatch) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    other = touch(card / "DCIM" / "101DSCIM" / video.name, b"second")
    second = stage_clip(other, clip.path.parent)
    assert clip.path != second.path and clip.path.exists()
    expected = {"100DSCIM_PICT0001.AVI": video.read_bytes(), "101DSCIM_PICT0001.AVI": b"second",
                "blackbox.bbl": dump.path.read_bytes()}
    unlink = Path.unlink
    erase = msp.erase_flash
    events = []
    cancelled = Event()

    def check_published():
        flight, = cfg.videos_dir.glob("flight_*")
        assert {path.name: path.read_bytes() for path in flight.iterdir()} == expected

    def delete(path, *args, **kwargs):
        check_published()
        assert not msp.serial.erased
        unlink(path, *args, **kwargs)
        cancelled.set()

    def erase_flash(**kwargs):
        check_published()
        assert not video.exists() and not other.exists() and not msp.serial.closed
        erase(**kwargs)

    monkeypatch.setattr(Path, "unlink", delete)
    monkeypatch.setattr(msp, "erase_flash", erase_flash)
    result = importer.commit_import(cfg, [clip, second], dump, card=card, port=msp.port, erase=True, erase_flash=True,
                                    out=ignore, event=events.append, check_cancelled=stop_when(cancelled))

    assert result.needs_link and msp.serial.erased and msp.serial.closed
    assert events == [importer.ClipDeleted(video), importer.ClipDeleted(other), importer.FlashEmpty()]
    assert list(clip.path.parent.iterdir()) == []


@pytest.mark.parametrize(("change", "message"), [
    ("no clips", "No videos selected"),
    ("clip changed", "staged copy changed or is missing"),
    ("dump missing", "staged copy changed or is missing"),
    ("original changed", "card changed"),
    ("extra clip", "card changed"),
    ("no port", "Connect the drone"),
    ("no dump", "verified dump"),
    ("not ready", "flash is not ready"),
    ("size", "flash size changed"),
    ("first chunk", "differs from the dump"),
    ("last chunk", "differs from the dump"),
])
def test_commit_rejects_bad_inputs_before_moving_or_erasing(staged_flight, monkeypatch, change, message) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    clips = [clip]
    port = msp.port
    if change == "no clips":
        clips = []
    elif change == "clip changed":
        clip.path.write_bytes(b"damaged")
    elif change == "dump missing":
        dump.path.unlink()
    elif change == "original changed":
        video.write_bytes(b"new original")
    elif change == "extra clip":
        touch(video.with_name("PICT0002.AVI"))
    elif change == "no port":
        port = None
    elif change == "no dump":
        dump = None
    elif change == "not ready":
        summary = replace(msp.flash_summary(), ready=False)
        monkeypatch.setattr(msp, "flash_summary", lambda: summary)
    elif change == "size":
        msp.serial.flash.append(0xFF)
    elif change == "first chunk":
        msp.serial.flash[0] ^= 1
    elif change == "last chunk":
        msp.serial.flash[-1] ^= 1
    stage = clip.path.parent
    copies = {path: importer.file_stamp(path) for path in stage.iterdir()}
    monkeypatch.setattr(Path, "rename", lambda *args: pytest.fail("Unexpected rename"))

    with pytest.raises(importer.ImportFailure, match=message) as exc:
        importer.commit_import(cfg, clips, dump, card=card, port=port, erase=True, erase_flash=True, out=ignore,
                               single_flight=change == "extra clip")

    assert not exc.value.erased and video.exists() and not msp.serial.erased
    assert msp.serial.closed == (change in {"not ready", "size", "first chunk", "last chunk"})
    assert list(cfg.videos_dir.iterdir()) == [stage]
    assert {path: importer.file_stamp(path) for path in stage.iterdir()} == copies


@pytest.mark.parametrize("failure", ["file rename", "folder rename", "cancelled after publish"])
def test_commit_restores_staging_on_failure_and_can_retry(staged_flight, monkeypatch, failure) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    cancelled = Event()
    stage = clip.path.parent
    rename = Path.rename

    def fail_rename(path, target):
        if (failure == "file rename" and path == dump.path
                or failure == "folder rename" and path.name.endswith(".part")):
            raise OSError("Rename failed")
        result = rename(path, target)
        if failure == "cancelled after publish" and path.name.endswith(".part"):
            cancelled.set()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_rename)
        with pytest.raises(importer.ImportFailure, match="Rename failed|Import cancelled") as exc:
            importer.commit_import(cfg, [clip], dump, card=card, port=msp.port, erase=True, erase_flash=False,
                                   out=ignore, check_cancelled=stop_when(cancelled))
    assert not exc.value.erased and video.exists() and not msp.serial.erased
    assert list(cfg.videos_dir.iterdir()) == [stage]
    assert importer.file_stamp(clip.path) == clip.stamp and importer.file_stamp(dump.path) == dump.stamp

    result = importer.commit_import(cfg, [clip], dump, card=card, port=msp.port, erase=True, erase_flash=False, out=ignore)
    assert (result.folder / video.name).exists() and (result.folder / "blackbox.bbl").exists()
    assert not video.exists() and list(stage.iterdir()) == []
    assert not msp.serial.closed and not msp.serial.erased


@pytest.mark.parametrize("card_present", [True, False])
def test_commit_keeps_or_imports_without_the_card(staged_flight, monkeypatch, card_present) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    ejected = []
    monkeypatch.setattr(importer.sys, "platform", "darwin")
    monkeypatch.setattr(Path, "is_mount", lambda path: path == card)
    monkeypatch.setattr(importer, "find_flight_controller", lambda _: pytest.fail("Unexpected drone access"))
    if not card_present:
        video.unlink()

    def eject(args, **kwargs):
        assert video.exists()
        ejected.append(args[-1])
        return CompletedProcess(args, 0)

    monkeypatch.setattr(importer.subprocess, "run", eject)
    result = importer.commit_import(cfg, [clip], dump, card=card if card_present else None, port=msp.port,
                                    erase=not card_present, erase_flash=False, out=ignore)

    assert (result.folder / video.name).read_bytes() == b"video" * 1000
    assert not msp.serial.erased
    assert ejected == ([str(card)] if card_present else [])


def test_commit_keeps_flash_if_a_new_clip_appears_after_confirmation(staged_flight) -> None:
    cfg, card, video, msp, clip, dump = staged_flight
    new = touch(video.with_name("PICT0002.AVI"), b"new clip")
    with pytest.raises(importer.ImportFailure, match="New clips on the SD card may need the blackbox logs"):
        importer.commit_import(cfg, [clip], dump, card=card, port=msp.port, erase=True, erase_flash=True, out=ignore)
    assert video.exists() and new.exists() and not msp.serial.erased
    assert clip.path.exists() and dump.path.exists()
    assert list(cfg.videos_dir.iterdir()) == [clip.path.parent]
