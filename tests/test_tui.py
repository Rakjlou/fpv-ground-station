"""Exercise the station against a temporary library and replace device and YouTube boundaries."""

import asyncio
from dataclasses import fields, replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from PIL import Image

from fpv_ground_station import cli, importer, link, msp, pipeline, youtube
from fpv_ground_station.config import load_config
from fpv_ground_station.errors import FpvError
from fpv_ground_station.state import RenderTrack, SavedRender, State, Upload, logs_digest, render_settings
from fpv_ground_station.sync import SyncError
from fpv_ground_station.tui.app import import_caption, import_outcome
from fpv_ground_station.tui.station import Station

TIMEOUT = 4
REAL_IMPORTER = {name: getattr(importer, name) for name in ("sync_clip", "commit_import")}


def run_here(function, *args, observer=None):
    return function(*args, **({} if observer is None else {"observer": observer}))


class Rig:
    def __init__(self, path, monkeypatch):
        self.config = path / "settings.yaml"
        self.config.write_text("playlist_id: flights\n", encoding="utf-8")
        self.cfg = load_config(self.config)
        self.cfg.videos_dir.mkdir()
        self.card = path / "card"
        self.card.mkdir()
        self.paths = [self.clip("PICT1.AVI")]
        self.card_scans = 0
        self.ports, self.probes = ["COM5"], []
        self.saved = set()
        self.flash_used = 10_000_000
        self.clip_syncs, self.flash_syncs = [], []
        self.imports, self.renders, self.uploads, self.resumes = [], [], [], []
        self.titles = []
        self.time = 10.0
        self.busy = False
        self.auth = True
        # The stubs of the jobs exist only in this process.
        monkeypatch.setattr("fpv_ground_station.tui.apart.run_apart", run_here)
        self.station = Station(self.config, clock=lambda: self.time)

        def probe(port):
            self.probes.append(port)
            if self.busy:
                raise msp.PortBusy("Device busy")
            return "BTFL", msp.FlashSummary(True, True, 16_000_000, self.flash_used)

        monkeypatch.setattr(msp, "stm32_ports", lambda: self.ports[:])
        monkeypatch.setattr(importer, "probe_drone", probe)
        monkeypatch.setattr(importer, "find_dvr_videos", self.list_card)
        monkeypatch.setattr(importer, "already_imported", lambda cfg, p, **kw: p in self.saved)
        monkeypatch.setattr(importer, "sync_clip", self.sync_clip)
        monkeypatch.setattr(importer, "sync_flash", self.sync_flash)
        monkeypatch.setattr(importer, "commit_import", self.commit)
        monkeypatch.setattr(importer, "release_card", lambda *_: False)
        monkeypatch.setattr(pipeline, "render_tracks", lambda cfg, out: [])
        monkeypatch.setattr(pipeline, "render_source", self.render)
        monkeypatch.setattr(pipeline, "_write_thumbnail", self.thumbnail)
        monkeypatch.setattr(pipeline, "publish_source", self.publish)
        monkeypatch.setattr("fpv_ground_station.media.resolve_ffprobe", lambda _: Path("stub-ffprobe"))
        monkeypatch.setattr("fpv_ground_station.media.resolve_binaries", lambda _: (Path("stub-ffmpeg"), Path("stub-ffprobe")))
        monkeypatch.setattr("fpv_ground_station.media.video_duration", lambda *_: 75.0)
        monkeypatch.setattr(youtube, "authorization", lambda _: "ready" if self.auth else "authorization needed")
        monkeypatch.setattr(youtube, "connect", self.connect)

    def clip(self, name):
        path = self.card / name
        path.write_text(name, encoding="utf-8")
        return path

    def list_card(self, cfg, card=None):
        self.card_scans += 1
        if not self.card:
            raise importer.NoCardError("No DVR SD card detected.")
        return self.card, [p for p in self.paths if p.exists()]

    def sync_clip(self, video, folder, *, status, progress, check_cancelled):
        self.clip_syncs.append(video)
        data = video.read_bytes()
        stamp = importer.file_stamp(video)
        path = folder / f"{len(self.clip_syncs)}-{video.name}"
        return self._sync(importer.Device.CARD, video, stamp, path, data, len(data),
                          status, progress, check_cancelled)

    def sync_flash(self, port, folder, *, status, progress, check_cancelled, out, verify):
        self.flash_syncs.append(port)
        return self._sync(importer.Device.DRONE, None, None, folder / f"flash-{len(self.flash_syncs)}.bbl",
                          b"verified blackbox", self.flash_used, status, progress, check_cancelled)

    @staticmethod
    def _sync(device, source, stamp, path, data, size, status, progress, check_cancelled):
        status(device, importer.Phase.COPYING)
        path.write_bytes(data)
        try:
            progress(size, size)
            status(device, importer.Phase.VERIFYING)
            check_cancelled()
            status(device, importer.Phase.VERIFIED)
            return importer.StagedFile(source, stamp, path, importer.file_stamp(path), size)
        except Exception:
            path.unlink()
            raise

    def commit(self, cfg, clips, dump, *, status, event, check_cancelled, **options):
        videos = [c.source for c in clips]
        self.imports.append(options | {"videos": videos, "dump": dump})
        check_cancelled()
        folder = cfg.videos_dir / ("flight" if len(self.imports) == 1 else f"flight_{len(self.imports)}")
        folder.mkdir()
        for clip in clips:
            clip.path.rename(folder / clip.source.name)
            self.saved.add(clip.source)
        if dump:
            dump.path.rename(folder / "blackbox.bbl")
        if options["erase"]:
            status(importer.Device.CARD, importer.Phase.ERASING)
            for video in videos:
                video.unlink()
                event(importer.ClipDeleted(video))
            status(importer.Device.CARD, importer.Phase.SAFE)
        if options["erase_flash"]:
            status(importer.Device.DRONE, importer.Phase.ERASING)
            self.flash_used = 0
            event(importer.FlashEmpty())
            status(importer.Device.DRONE, importer.Phase.SAFE)
        return importer.ImportResult(folder, dump is not None and len(clips) > 1)

    def render(self, cfg, item, digest, *, state, observer, thumbnail_index=None, **options):
        self.renders.append((cfg, item))
        observer.stage("FRAMES" if item.logs else "COPY")
        if item.logs:
            observer.progress(10, 10)
        observer.stage("VERIFY")
        output = pipeline.render_path(cfg, item.output_name)
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(b"verified MOV")
        saved = SavedRender(logs_digest(item.logs), [RenderTrack("stub", "Test Track", "Test Artist")], "", 75, None,
                            output.stat().st_size, render_settings(cfg))
        state.update(digest, source=item.relative, render=saved)
        if thumbnail_index is not None:
            observer.stage("THUMBNAIL")
            self.thumbnail(cfg, item, output, thumbnail_index, saved, None)
        return saved

    @staticmethod
    def thumbnail(cfg, source, rendered, index, saved, binaries):
        Image.new("RGB", (16, 9), "#608858").save(pipeline.thumbnail_path(rendered))

    def connect(self, cfg, *, interactive=False):
        if interactive:
            self.auth = True
        assert self.auth
        return self

    def channel_title(self):
        return "Test Pilot"

    def list_my_playlists(self):
        return [{"id": "flights", "title": "Test Flights"}]

    def playlist_videos(self, playlist):
        assert playlist == "flights"
        return [youtube.PlaylistVideo(title, title, 3600) for title in self.titles]

    def publish(self, cfg, item, digest, *, state, privacy, preview, observer, **kw):
        if record := state.uploads.get(digest):
            self.resumes.append(record.pending)
        else:
            index = pipeline.preview_publish(cfg, state.flights[digest].render, self.playlist_videos("flights"), state).index
            if index != preview.index:
                raise pipeline.StalePublishPreview(f"Flight number changed from {preview.index} to {index}.")
            observer.stage("UPLOAD")
            self.uploads.append((privacy, preview))
            observer.progress(12, 12)
            record = Upload(index, preview.title, "uploaded", None, [], "", privacy=privacy)
            state.update(digest, upload=record)
        observer.stage("THUMBNAIL")
        record.thumbnail_set = True
        observer.stage("PLAYLIST")
        record.playlist_item_id = "entry"
        state.update(digest, upload=record)
        item.video.unlink()
        if item.folder and item.logs:
            for log in item.logs:
                log.unlink()
            item.folder.rmdir()
        for suffix in (".mov", ".jpg"):
            pipeline.render_path(cfg, item.output_name).with_suffix(suffix).unlink(missing_ok=True)
        return record

    def pump(self):
        """Join only work that was submitted, then drain its events. No wall-clock polling."""
        for _ in range(30):
            self.station.tick()
            futures = tuple(self.station.working.values())
            if not futures:
                return
            for future in futures:
                future.result(TIMEOUT)
        pytest.fail("Station did not settle")

    def poll(self):
        self.time += 1
        self.pump()

    def ready(self):
        self.station.start()
        self.pump()
        return self.station

    def rendered(self):
        s = self.ready()
        s.start_import()
        self.pump()
        r = s.recordings[0]
        s.prepare_publish(r)
        self.pump()
        return s.get(r.name)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    instance = Rig(tmp_path, monkeypatch)
    yield instance
    instance.station.close()


def described(s):
    return import_caption(s, s.plan), import_outcome(s.plan)


def test_polling_port_busy_and_unplug(rig):
    rig.busy = True
    s = rig.ready()
    assert s.drone.detail == "Port in use. Close Betaflight Configurator."
    rig.busy = False
    for _ in range(3):
        rig.poll()
    assert rig.probes == ["COM5"]
    rig.poll()
    assert rig.probes == ["COM5", "COM5"]
    assert s.drone.identity == "BTFL" and s.flash_total == 16_000_000
    for _ in range(3):
        rig.poll()
    assert len(rig.probes) == 2
    rig.ports.clear()
    rig.card = None
    rig.poll()
    assert s.drone.lamp == s.card.lamp == "absent"
    assert s.can_import and described(s) == ("Import 1 clip + blackbox", "Keeps the originals.")


def test_selection_and_exact_erase_plan(rig):
    rig.paths += [rig.clip("PICT2.AVI"), rig.clip("PICT3.AVI")]
    rig.saved.add(rig.paths[-1])
    s = rig.ready()
    assert [c.selected for c in s.clips] == [True, True, False]
    assert described(s) == ("Import 2 clips + blackbox", "Then erases the copied clips and the flash.")
    s.clips[1].selected = False
    shown = s.plan
    assert described(s) == ("Import 1 clip + blackbox", "Then erases the copied clips. Keeps the flash.")
    rig.saved.add(rig.paths[1])
    s._card_revision += 1
    rig.poll()
    assert s.plan.erase_flash and not s.start_import(shown)
    assert not rig.imports
    s.erase = False
    assert import_outcome(s.plan) == "Keeps the originals."
    rig.ports.clear()
    rig.poll()
    assert described(s) == ("Import 1 clip + blackbox", "Keeps the originals.")
    s.start_import()
    rig.pump()
    options = rig.imports[0]
    assert options["dump"] and not options["erase"] and not options["erase_flash"]
    assert options["videos"] == rig.paths[:1]


def test_import_handoff_and_real_jpeg(rig):
    s = rig.ready()
    s.start_import()
    rig.pump()
    assert s.import_job.done and s.card.lamp == s.drone.lamp == "safe"
    r = s.recordings[0]
    assert r.status == "Rendered" and r.image.size == (16, 9)
    assert s.import_job.folders == (r.source.folder,)
    assert [step.name for step in r.render.steps] == ["PREPARE", "FRAMES", "VERIFY", "THUMBNAIL"]


def test_import_failure_retry_with_no_probe_during_import(rig, monkeypatch):
    s = rig.ready()
    entered, release = Event(), Event()

    def fail(cfg, clips, dump, **options):
        entered.set()
        assert release.wait(TIMEOUT)
        raise importer.ImportFailure("Card copy disconnected.")

    monkeypatch.setattr(importer, "commit_import", fail)
    scans = rig.card_scans
    s.start_import()
    try:
        assert entered.wait(TIMEOUT)
        s.tick()
        assert s.committing
        rig.ports[:] = ["COM6"]
        rig.time += 1
        s.tick()
        s.working["poll"].result(TIMEOUT)
        s.tick()
        assert rig.probes == ["COM5"] and rig.card_scans == scans
    finally:
        release.set()
    rig.pump()
    assert s.import_job.error == "Card copy disconnected. Nothing was erased."
    monkeypatch.setattr(importer, "commit_import", rig.commit)
    assert s.start_import()
    rig.pump()
    assert s.import_job.done and not s.import_job.error


def test_import_erase_refuses_cancel_before_worker_message_is_drained(rig, monkeypatch):
    s = rig.ready()
    entered, release = Event(), Event()

    def erase(cfg, clips, dump, **options):
        options["status"](importer.Device.CARD, importer.Phase.ERASING)
        entered.set()
        assert release.wait(TIMEOUT)
        return rig.commit(cfg, clips, dump, **options)

    monkeypatch.setattr(importer, "commit_import", erase)
    s.start_import()
    try:
        assert entered.wait(TIMEOUT)
        assert not s.request_shutdown()
        assert not s.stop_import()
        assert not s.import_job.cancelled.is_set()
    finally:
        release.set()
    rig.pump()


def test_render_sync_failure_and_stop(rig, monkeypatch):
    s = rig.ready()
    s.auto_render = False
    s.start_import()
    rig.pump()
    r = s.recordings[0]
    monkeypatch.setattr(pipeline, "render_source", lambda *a, **k: (_ for _ in ()).throw(SyncError("Sync failed.")))
    s.start_render([r])
    rig.pump()
    r = s.get(r.name)
    assert r.status == "Failed" and r.sync_failed and s.can_link(r)
    entered, release = Event(), Event()

    def stoppable(cfg, item, digest, *, observer, **opts):
        assert cfg.overlay_style == "off" and not item.logs
        entered.set()
        assert release.wait(TIMEOUT)
        observer.check()
        pytest.fail("Render continued after Stop")

    monkeypatch.setattr(pipeline, "render_source", stoppable)
    r.panels = "Off"
    s.start_render([r])
    s.tick()
    try:
        assert entered.wait(TIMEOUT)
        s.stop_render()
    finally:
        release.set()
    rig.pump()
    assert s.get(r.name).render.error == "Stopped."


def test_link_and_undo(rig, monkeypatch):
    rig.paths += [rig.clip("PICT2.AVI")]
    s = rig.ready()
    s.start_import()
    rig.pump()
    row = s.recordings[0]
    assert s.import_job.folders == (row.folder,) and row.status == "Link logs"
    monkeypatch.setattr(link, "inspect_folder", lambda cfg, folder: (
        [link.VideoInfo(folder / p.name, 75.0) for p in rig.paths],
        [link.LogInfo(1, 1, 12, .5), link.LogInfo(2, 1, 20, .7), link.LogInfo(3, 2, 21, None)],
    ))
    applied = []
    def apply(cfg, folder, mapping):
        applied.append(mapping)
        folders = []
        for name, _ in mapping:
            target = folder.with_name(name.removesuffix(".AVI"))
            target.mkdir()
            (folder / name).rename(target / name)
            folders.append(target)
        (folder / "blackbox.bbl").unlink()
        folder.rmdir()
        return link.LinkResult(folders, cfg.done_dir, [3])

    monkeypatch.setattr(link, "apply_links", apply)
    s.inspect_links(row)
    rig.pump()
    assert s.links.mapping == [("PICT1.AVI", []), ("PICT2.AVI", [])]
    s.links.assign("boot-1", 1)
    s.links.assign("1", 0)
    s.links.undo_assignment()
    s.links.assign("3", 2)
    s.accept_links()
    rig.pump()
    assert applied == [[("PICT1.AVI", [1, 2]), ("PICT2.AVI", [3])]]
    assert s.import_job.folders == tuple(r.source.folder for r in s.recordings)
    assert all(r.status == "Rendered" for r in s.recordings)


def test_archive_sets_aside_unlinked_folder(rig, monkeypatch):
    rig.paths += [rig.clip("PICT2.AVI")]
    s = rig.ready()
    s.start_import()
    rig.pump()
    pair = s.recordings[0]
    assert pair.status == "Link logs" and s.can_archive(pair)
    assert s.archive(pair) and not s.can_archive(pair)  # one move at a time, and no render or link meanwhile
    rig.pump()
    assert not s.recordings and (rig.cfg.archive_dir / pair.folder.name / "blackbox.bbl").exists()


def test_archive_failed_render_keeps_card_video_known(rig, monkeypatch):
    s = rig.ready()
    s.auto_render = False
    s.start_import()
    rig.pump()
    r = s.recordings[0]
    monkeypatch.setattr(pipeline, "render_source", lambda *a, **k: (_ for _ in ()).throw(SyncError("Sync failed.")))
    s.start_render([r])
    rig.pump()
    r = s.get(r.name)
    assert r.status == "Failed" and s.archive(r)
    rig.pump()
    assert not s.recordings and not rig.cfg.done_dir.exists()
    assert (rig.cfg.archive_dir / r.source.folder.name / "PICT1.AVI").exists()
    assert "pict1.avi" in set().union(*importer.imported_video_index(rig.cfg).values())  # the card can be erased


def test_archive_refuses_saved_uploads(rig):
    r = rig.rendered()
    s = rig.station
    r.upload = Upload(25, "Flight #25", "abc", None, [], "2026-12-28T10:00:00")
    assert not s.can_archive(r)


def test_resume_after_restart_without_second_upload(rig, monkeypatch):
    r = rig.rendered()
    s = rig.station

    def fail(cfg, item, digest, *, state, preview, **kwargs):
        rig.uploads.append(("public", preview))
        state.update(digest, upload=Upload(preview.index, preview.title, "uploaded", None, [], ""))
        raise FpvError("Thumbnail rejected.")

    monkeypatch.setattr(pipeline, "publish_source", fail)
    s.start_publish(r)
    rig.pump()
    assert s.get(r.name).pending == "thumbnail"
    s.close()
    rig.station = Station(rig.config, clock=lambda: rig.time)
    s = rig.ready()
    assert s.get(r.name).status == "Resume"
    monkeypatch.setattr(pipeline, "publish_source", rig.publish)
    s.start_publish(s.get(r.name))
    rig.pump()
    assert len(rig.uploads) == 1 and rig.resumes == ["thumbnail"]
    assert s.get(r.name).link == "https://youtu.be/uploaded"


def test_changed_number_keeps_edits_without_sending(rig):
    r = rig.rendered()
    s = rig.station
    r.title, r.description = "My title #25", "My description"
    rig.titles = ["Air75II - Flight #27"]
    s.start_publish(r)
    rig.pump()
    r = s.get(r.name)
    assert not rig.uploads and r.number == 28 and r.review_number == 25
    assert (s.text(r, True), s.text(r, False)) == ("My title #25", "My description")
    assert any("Flight number changed from 25 to 28" in event for event in s.events)


def test_workers_can_run_together_on_different_recordings(rig, monkeypatch):
    publishing = rig.rendered()
    s = rig.station
    (rig.cfg.videos_dir / "PICT9.AVI").write_bytes(b"second recording")
    s.reload()
    rig.pump()
    rendering = s.get("PICT9.AVI")
    s.auto_render = False
    rig.paths.append(rig.clip("PICT2.AVI"))
    rig.poll()
    entered = {name: Event() for name in ("import", "render", "publish")}
    release = Event()

    def held(name, operation):
        def work(*args, **kwargs):
            entered[name].set()
            assert release.wait(TIMEOUT)
            return operation(*args, **kwargs)
        return work

    monkeypatch.setattr(importer, "commit_import", held("import", rig.commit))
    monkeypatch.setattr(pipeline, "render_source", held("render", rig.render))
    monkeypatch.setattr(pipeline, "publish_source", held("publish", rig.publish))
    try:
        s.start_publish(publishing)
        s.start_render([publishing, rendering])
        s.start_import()
        s.tick()
        assert all(gate.wait(TIMEOUT) for gate in entered.values())
        assert publishing.status == "Publishing" and rendering.status == "Rendering"
        assert not s.can_import and not s.can_publish(rendering)
    finally:
        release.set()
    rig.pump()
    assert s.get(rendering.name).status == "Rendered"
    assert s.get(publishing.name).status == "Published"


def test_reload_caches_digest_and_reports_bad_folder(rig, monkeypatch):
    from fpv_ground_station.state import file_sha256

    video = rig.cfg.videos_dir / "PICT9.AVI"
    video.write_bytes(b"first edit")
    bad = rig.cfg.videos_dir / "broken"
    bad.mkdir()
    (bad / "blackbox.bbl").touch()
    digests = []
    hashing, release = Event(), Event()

    def hash_video(path):
        hashing.set()
        assert release.wait(TIMEOUT)
        digests.append(path)
        return file_sha256(path)

    monkeypatch.setattr("fpv_ground_station.tui.station.file_sha256", hash_video)
    s = rig.station
    s.start()
    s.tick()
    try:
        assert hashing.wait(TIMEOUT)
        s.tick()
        for name in ("account", "poll"):
            if future := s.working.get(name):
                future.result(TIMEOUT)
        s.tick()
        assert s.cfg == rig.cfg and s.state.audio_cursor == 0
        assert s.authorized and s.card_root == rig.card and not s.recordings
    finally:
        release.set()
    rig.pump()
    assert s.get(video.name).status == "Ready"
    assert "no video" in s.get(bad.name).problem

    renamed = video.with_name("PICT8.AVI")
    video.rename(renamed)
    revision = s._card_revision
    s.change_config(trim_idle=False)
    rig.poll()
    assert s._card_revision == revision and s.get(renamed.name).status == "Ready"
    assert digests == [video]
    renamed.write_bytes(b"longer second edit")
    s.reload()
    rig.pump()
    assert digests == [video, renamed]


def test_sign_in_enables_preview_and_loads_account_playlists(rig):
    rig.auth = False
    r = rig.rendered()
    s = rig.station
    assert not s.authorized and r.preview is None
    s.account(sign_in=True)
    rig.pump()
    s.prepare_publish(r)
    rig.pump()
    assert s.youtube.identity == "Test Pilot"
    assert s.playlists == {"flights": "Test Flights"}
    assert r.number == 25


def test_config_import_default_applies_to_cli_and_station(rig, monkeypatch):
    keep = []
    monkeypatch.setattr(importer, "run_import", lambda cfg, **options: (
        keep.append(options["keep"]) or importer.ImportResult(cfg.videos_dir, False)))
    s = rig.ready()
    assert s.erase
    s.change_config(import_erase=False, overlay_style="off")
    rig.pump()
    assert not s.erase and s.panels_for() == "Off"
    args = ["import", "--config", str(rig.config)]
    assert cli.main(args) == 0
    s.change_config(import_erase=True)
    rig.pump()
    assert cli.main(args + ["--keep"]) == 0
    assert cli.main(args) == 0
    assert keep == [True, True, False]


def test_cli_opens_the_station(rig, monkeypatch):
    from fpv_ground_station.tui import GroundStationApp

    launched = []
    monkeypatch.setattr(GroundStationApp, "run", lambda app: launched.append(app.config_path))
    assert cli.main(["tui", "--config", str(rig.config)]) == 0
    assert launched == [rig.config]


async def until(pilot, condition):
    async with asyncio.timeout(TIMEOUT):
        while not condition():
            await pilot.pause()


async def until_importable(pilot, app, s):
    """The panel of the import opened by itself, with the focus on its button."""
    await until(pilot, lambda: s.can_import and s.plan.flash_size and app.mode == "import"
                and app.focused is app.query_one("#go"))
    app.go_guard = 0


async def show_flight(pilot, app, record):
    """Leave the import, which opens for the devices of the rig."""
    await until(pilot, lambda: app.mode == "import" and app.connected)
    app.focus_name = record.name
    app.focus_list()
    await until(pilot, lambda: app.record is record and app.body_key and app.body_key[0] == "flight")
    await pilot.press("right")


def listed(app):
    """The text of the list of flights."""
    return "\n".join(" ".join(map(str, cells)) for _, cells in app.flight_rows())


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_pilot_happy_path_and_one_action_publish(rig, monkeypatch, size):
    from textual.widgets import RichLog

    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.app import Confirm

    monkeypatch.setattr("fpv_ground_station.tui.app.monotonic", lambda: rig.time)

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=size) as pilot:
            await until_importable(pilot, app, s)
            app.go_guard = rig.time + .1
            await pilot.press("i")  # too soon to be meant as an import
            assert app.mode == "import" and not s.importing
            app.go_guard = 0
            await pilot.press("enter")
            await until(pilot, lambda: app.query_one_optional("#title") is not None)
            assert app.record.image.size == (16, 9) and app.record.status == "Rendered"
            rig.time += 1
            await pilot.press("g")
            await until(pilot, lambda: app.painted.get("review-0"))
            assert "PUBLISH 1 VIDEO TO TEST FLIGHTS" in app.painted["review-title"].upper()
            assert "Public" in app.painted["review-0"].plain and "Flight #25" in app.painted["review-0"].plain
            await pilot.press("g")  # too soon after the recap opened
            assert not s.batch and not isinstance(app.screen, Confirm)
            rig.time += 1
            await pilot.press("g")
            await until(pilot, lambda: s.last_upload is not None)
            assert rig.uploads[0][0] == "public"
            assert s.last_upload.link == "https://youtu.be/uploaded"
            await until(pilot, lambda: "Public" in listed(app) and "PUBLISHED" in listed(app))
            assert not app.todo and app.record.link == s.last_upload.link
            app.action_log()
            log = app.query_one(RichLog)
            await until(pilot, lambda: log.lines)  # the log writes its lines once it has a size
            before = len(log.lines)
            s.add_event("A new job event.")
            await app.redraw()
            assert len(log.lines) == before + 1

    asyncio.run(drive())


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_pilot_link_power_cycle_and_confirm_unlinked_clip(rig, monkeypatch, size):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.app import Confirm

    rig.paths += [rig.clip("PICT2.AVI")]
    monkeypatch.setattr("fpv_ground_station.tui.app.monotonic", lambda: rig.time)
    monkeypatch.setattr(link, "inspect_folder", lambda cfg, folder: (
        [link.VideoInfo(folder / p.name, 75) for p in rig.paths], [link.LogInfo(1, 1, 20, .7)]))
    applied = []
    monkeypatch.setattr(link, "apply_links", lambda cfg, folder, mapping: (
        applied.append(mapping) or link.LinkResult([], cfg.done_dir, [])))

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=size) as pilot:
            await until_importable(pilot, app, s)
            await pilot.click("#go")
            await until(pilot, lambda: app.linking and (table := app.query_one_optional("#logs")) and table.region)
            await pilot.click("#logs", offset=(3, 1))
            await pilot.press("x", "u")
            assert s.links.logs[0].clips == {"PICT1.AVI"}
            await pilot.press("2", "1")
            rig.time += 1
            await pilot.press("g")
            assert isinstance(app.screen, Confirm) and "PICT2.AVI" in app.screen.copy
            await pilot.press("escape")
            assert not applied
            await pilot.press("g")
            await pilot.press("tab", "enter")
            await until(pilot, lambda: bool(applied) and not app.linking)
            assert applied == [[("PICT1.AVI", [1]), ("PICT2.AVI", [])]]

    asyncio.run(drive())


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_pilot_describe_a_crash_and_render_again(rig, monkeypatch, size):
    from fpv_ground_station.damage import Crash, Shock
    from fpv_ground_station.state import SavedSync, file_sha256, load_state
    from fpv_ground_station.tui import GroundStationApp

    monkeypatch.setattr("fpv_ground_station.tui.app.monotonic", lambda: rig.time)
    monkeypatch.setattr(pipeline, "flight_shocks", lambda *_: [Shock(12.5, 6.0), Shock(40.25, 14.0)])
    rig.ports, rig.card = [], None  # nothing opens the import
    folder = rig.cfg.videos_dir / "flight"
    folder.mkdir()
    (folder / "PICT1.AVI").write_bytes(b"video")
    (folder / "blackbox.bbl").write_bytes(b"log")
    digest = file_sha256(folder / "PICT1.AVI")
    State(rig.cfg.flights_dir).update(digest, source="flight/PICT1.AVI", sync=SavedSync(1, "", []))

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=size) as pilot:
            await until(pilot, lambda: "damage" in app.offered)
            app.query_one("#flights").focus()
            await pilot.press("c")
            await until(pilot, lambda: (part := app.query_one_optional("#part-FL")) and part.region)
            assert s.damage.current.time == 40.25
            await pilot.click("#part-FL")
            await pilot.click("#part-FL")
            await pilot.click("#part-camera")
            await pilot.click("#message")
            await pilot.press("m", "&")
            assert app.go_state() == ("SAVE DAMAGE", None)
            await pilot.press("backspace", "escape", "g")
            await until(pilot, lambda: s.recordings and not s.damage and s.crashes(s.recordings[0]))
            assert load_state(rig.cfg.flights_dir).flights[digest].crashes == [Crash(40.25, "m", {"FL": 2, "camera": 1})]
            assert app.mode == "flight" and not rig.renders

    asyncio.run(drive())


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_pilot_quit_during_import_waits_for_worker(rig, monkeypatch, size):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.app import Confirm

    entered, release, finished = Event(), Event(), Event()

    def cancellable(cfg, clips, dump, **options):
        entered.set()
        assert rig.station.import_job.cancelled.wait(TIMEOUT)
        assert release.wait(TIMEOUT)
        finished.set()
        raise FpvError("Import cancelled.")

    monkeypatch.setattr(importer, "commit_import", cancellable)

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=size) as pilot:
            await until_importable(pilot, app, s)
            await pilot.press("i")
            assert await asyncio.to_thread(entered.wait, TIMEOUT)
            try:
                await pilot.press("ctrl+q")
                assert isinstance(app.screen, Confirm) and app.screen.focused.id == "cancel"
                await pilot.click("#confirm")
                await until(pilot, lambda: s.import_job.cancelled.is_set())
                assert not app._exit and not finished.is_set()
            finally:
                release.set()
            assert await asyncio.to_thread(finished.wait, TIMEOUT)
            await until(pilot, lambda: app._exit)

    asyncio.run(drive())


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_pilot_scope_follows_the_render_and_replays(rig, monkeypatch, size):
    from test_sync_trace import Collect, one_flight

    from fpv_ground_station.sync import synchronize
    from fpv_ground_station.sync_trace import FlowSample, RefineTrace, SearchTrace, VerifyTrace
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.scope import SyncReplay, SyncScope

    flight, flow = one_flight()
    traced = Collect()
    synchronize(flow, [[flight]], traced)
    points = np.full((20, 2), 40, np.float32)
    sample = FlowSample(np.tile(np.arange(120, dtype=np.uint8), (96, 1)), points, points + 3, np.ones(20, bool),
                        (0.08, 0.72), 1.0, 1.0, 2.0, 0.5, np.linspace(0, 1, 30), np.ones((3, 30)))
    entered, release = Event(), Event()

    def render(cfg, item, digest, *, observer, **options):
        observer.stage("OPTICAL FLOW")
        observer.sync(sample)
        observer.stage("SYNC LOCK")
        for trace_item in traced.items:
            observer.sync(trace_item)
        observer.stage("FRAMES")
        entered.set()
        assert release.wait(TIMEOUT)
        return rig.render(cfg, item, digest, observer=observer, **options)

    monkeypatch.setattr(pipeline, "render_source", render)

    async def drive():
        s = rig.ready()
        s.auto_render = False
        s.start_import()
        rig.pump()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=size) as pilot:
            await show_flight(pilot, app, s.recordings[0])
            app.begin_render([s.recordings[0]])
            await until(pilot, lambda: entered.is_set() and len(app.query(SyncScope)) == 1
                        and len(s.recordings[0].trace.later) == 3)
            scope = app.query_one(SyncScope)
            for kind, seconds in ((SearchTrace, 2.4), (RefineTrace, 3.8), (VerifyTrace, 2.8)):
                await until(pilot, lambda: isinstance(scope.shown[0], kind))
                assert scope.shown[2] == "Replay in slow motion"
                rig.time += seconds
            await until(pilot, lambda: scope.shown[1:3] == (1.0, ""))
            assert s.recordings[0].status == "Rendering" and s.recordings[0].render.step.name == "FRAMES"
            assert "SYNC LOCK · motion alone" in scope.render().plain
            assert [app.escape_job(), app.wide] == ["render", False]
            if app.one_panel:
                assert "watch" not in app.offered
            else:
                narrow = scope.size.width
                await pilot.press("v")
                await until(pilot, lambda: app.query_one(SyncScope).size.width > narrow)
                assert not app.query_one("#flights").display
                await pilot.press("escape")
                assert app.query_one("#flights").display and not isinstance(app.screen, SyncReplay)
            release.set()
            await until(pilot, lambda: s.recordings[0].status == "Rendered" and app.check_action("context", ("watch",)))
            await until(pilot, lambda: not app.query(SyncScope))
            assert app.record is s.recordings[0]
            await pilot.press("v")
            assert isinstance(app.screen, SyncReplay)
            replay = app.screen.query_one(SyncScope)
            await until(pilot, lambda: replay.strips and replay.shown[0] is None)
            await pilot.press("right")
            assert isinstance(replay.shown[0], SearchTrace)
            await pilot.press("escape")
            assert not isinstance(app.screen, SyncReplay)

    asyncio.run(drive())


@pytest.mark.parametrize(("size", "accepted"), [((42, 14), True), ((80, 24), False), ((120, 36), True)])
def test_pilot_shows_where_and_what_the_voltage_reads(rig, size, accepted):
    from fpv_ground_station.sync_trace import FlowSample, VoltageCrop, VoltageSample, VoltageTrace
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.model import Recording, Status
    from fpv_ground_station.tui.scope import PANEL_MIN_WIDTH, SCENE_SECONDS, SyncReplay, SyncScope

    record = Recording("PICT1.AVI", Status.RENDERED)
    seconds = np.linspace(0, 60, 600)
    volts = np.round(4 - seconds / 100, 2)
    crop = np.tile(np.arange(156, dtype=np.uint8), (52, 1))
    view = VoltageSample((.03, .89, .23, .96), tuple(VoltageCrop(t, 4 - t / 100, crop) for t in (10., 50.)),
                         seconds, volts)
    points = np.full((20, 2), 40, np.float32)
    for i in range(2):
        half = replace(view, times=seconds[i * 300:(i + 1) * 300], volts=volts[i * 300:(i + 1) * 300])
        record.trace.add(FlowSample(np.zeros((96, 120), np.uint8), points, points, np.ones(20, bool), (.08, .72),
                                    30. * (i + 1), 1., 2., .5, np.linspace(30 * i, 30 * (i + 1), 30), np.ones((3, 30)),
                                    half), rig.time)
    windows = np.array([[5., 15., .010], [15., 25., np.nan], [30., 40., -.020], [45., 55., .010 if accepted else np.inf]])
    logged = np.where((seconds > 5) & (seconds < 55), volts, np.nan)
    reason = None if accepted else "the first or last window does not follow the logged voltage."
    record.trace.add(VoltageTrace(1, 1, view, seconds, logged, windows, 9., 2., .05, 60.,
                                  .012 if accepted else None, reason), rig.time)

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=size) as pilot:
            replay = SyncReplay(record)
            await app.push_screen(replay)
            scope = replay.query_one(SyncScope)
            await until(pilot, lambda: bool(scope.strips))
            replay.elapsed = SCENE_SECONDS[type(None)]
            replay.paint()
            flow = scope.render().plain
            assert len(scope.strips) == scope.content_size.height
            assert ("VOLT" in flow and "3.40v" in flow) == (scope.content_size.height >= 11)
            await pilot.press("right")

            def at(progress):
                replay.elapsed = SCENE_SECONDS[VoltageTrace] * progress
                replay.paint()
                assert len(scope.strips) == scope.content_size.height
                return scope.render().plain

            start = at(0)
            assert "VOLTAGE  ·  Replay" in start and "51 frames read · 0 / 4 windows checked" in start
            wide = scope.content_size.width >= PANEL_MIN_WIDTH
            search = at(.15)
            assert ("Searching" in search) == wide and "v at 0:" not in search
            mid = at(.45)
            assert "windows checked" in mid and ("3.90v at 0:10" in mid) == wide and "3.50v" not in mid
            final = at(1)
            assert "600 frames read" in final and ("3.50v at 0:50" in final) == wide
            assert ("VOLTAGE LOCK" in final) == accepted
            assert ("3 windows agree · sd 12.0 ms" in final) == accepted
            if not accepted:
                assert reason in final and "×" in final

    asyncio.run(drive())


def test_replay_puts_optical_flow_between_the_voltage_and_the_motion_search():
    from fpv_ground_station.sync_trace import SearchTrace, VoltageTrace
    from fpv_ground_station.tui.model import Recording, Status
    from fpv_ground_station.tui.scope import SyncReplay

    voltage = VoltageTrace(1, 1, None, None, None, None, 9., 2., .05, 60., .012, None)
    search = SearchTrace(1, 1, *[None] * (len(fields(SearchTrace)) - 2))

    def order(*later):
        record = Recording("PICT1.AVI", Status.RENDERED)
        record.trace.samples = [object()]
        record.trace.later = [(0, item) for item in later]
        return SyncReplay(record).scenes()

    assert order(voltage, search, voltage) == [voltage, None, search, voltage]
    assert order(search) == [None, search]
    assert order(voltage) == [None, voltage]  # the verdict stays last


def test_only_the_latest_traces_stay_in_memory(rig):
    from fpv_ground_station.tui.model import Recording, Status

    records = [Recording(str(i), Status.READY) for i in range(7)]
    for record in records:
        rig.station._sync_item(record, object())
    assert [bool(record.trace) for record in records] == [False, False, True, True, True, True, True]


@pytest.mark.parametrize(("size", "animation"), [((80, 24), "full"), ((120, 36), "none")])
def test_pilot_shows_both_live_preludes_before_optical_flow(rig, size, animation):
    from fpv_ground_station.overlay import FPS
    from fpv_ground_station.sync_trace import FrameTimes, LogProgress
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.model import Job, Recording, Status
    from fpv_ground_station.tui.scope import LOG_SWEEP_SECONDS, SyncReplay, SyncScope
    from fpv_ground_station.tui.widgets import AMBER, OSD_WHITE, RED

    async def drive():
        s = rig.ready()
        record = Recording("PICT1.AVI", Status.RENDERING, render=Job())
        record.render.begin("DECODE LOGS")
        s.recordings = [record]
        app = GroundStationApp(rig.config, station=s)
        app.animation_level = animation
        async with app.run_test(size=size) as pilot:
            assert not app.query(SyncScope) and not record.trace
            await show_flight(pilot, app, record)
            start = LogProgress(0, 3, "blackbox.bbl", None, 0)
            s._sync_item(record, start)
            assert record.trace and not record.trace.has_replay
            assert SyncReplay(record).scenes() == []
            await until(pilot, lambda: (scope := app.query_one_optional(SyncScope)) and scope.strips)
            scope = app.query_one(SyncScope)
            assert "Reading blackbox log 1 of 3" in scope.render().plain
            assert all(axis in scope.render().plain for axis in ("ROLL", "PITCH", "YAW"))
            assert scope.strips[1].text == "■■■"

            gyro = np.tile(np.sin(np.arange(60) / 5), (3, 1)).astype(np.float32)
            s._sync_item(record, LogProgress(1, 3, start.name, gyro, 60))
            rig.time += LOG_SWEEP_SECONDS
            await until(pilot, lambda: "Reading blackbox log 2 of 3" in scope.render().plain)
            assert any(segment.style.color.name.lower() == AMBER.lower() and segment.text.strip()
                       for row in scope.strips[2:] for segment in row
                       if segment.style and segment.style.color)

            record.render.begin("FRAME TIMES")
            s._sync_item(record, FrameTimes(np.empty(0), 2))
            await until(pilot, lambda: "0 frames · 0 missing · 0:00 of 0:02" in scope.render().plain)
            for frame_numbers in ([0, 1, 2], [15, 16, 17]):
                s._sync_item(record, FrameTimes(np.array(frame_numbers) / FPS, 2))
                rig.time += .25
                await pilot.pause()
            await until(pilot, lambda: "6 frames · 12 missing · 0:01 of 0:02" in scope.render().plain)
            assert "Listing every decoded frame" in scope.render().plain
            ribbon = [row for row in scope.strips if "▀" in row.text]  # under the frame rate plot
            assert len(ribbon) == 3
            colors = {segment.style.color.name.lower() for row in ribbon for segment in row}
            assert {AMBER.lower(), RED.lower(), OSD_WHITE.lower()} <= colors
            assert record.trace.samples == record.trace.later == SyncReplay(record).scenes() == []

    asyncio.run(drive())


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_pilot_one_log_for_two_clips(rig, monkeypatch, size):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.widgets import Rows

    rig.paths += [rig.clip("PICT2.AVI")]
    monkeypatch.setattr("fpv_ground_station.tui.app.monotonic", lambda: rig.time)
    monkeypatch.setattr(link, "inspect_folder", lambda cfg, folder: (
        [link.VideoInfo(folder / p.name, 75) for p in rig.paths], [link.LogInfo(1, 1, 20, .7)]))
    applied = []
    monkeypatch.setattr(link, "apply_links", lambda cfg, folder, mapping: (
        applied.append(mapping) or link.LinkResult([], cfg.done_dir, [])))

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=size) as pilot:
            await until_importable(pilot, app, s)
            await pilot.press("i")
            await until(pilot, lambda: app.linking and app.query_one_optional("#logs") is not None)
            assert s.links.logs[0].clips == set()  # one log and two clips: the user decides
            await pilot.press("down", "b")
            assert s.links.logs[0].clips == {"PICT1.AVI", "PICT2.AVI"}
            assert str(app.query_one("#logs", Rows).get_row_at(1)[3]) == "1+2"
            rig.time += 1
            await pilot.press("g")
            await until(pilot, lambda: bool(applied) and not app.linking)
            assert applied == [[("PICT1.AVI", [1]), ("PICT2.AVI", [1])]]

    asyncio.run(drive())


def test_link_assignments_cycle_through_every_choice():
    from fpv_ground_station.tui.model import ALL_CLIPS, Clip, Links, Log

    links = Links(Path("flight"), [Clip(Path("A.AVI"), 0), Clip(Path("B.AVI"), 0)], [Log(1, 1, 20, "70%")])
    seen = []
    for _ in range(4):
        links.assign("1", None)
        seen.append(set(links.logs[0].clips))
    assert seen == [{"A.AVI"}, {"B.AVI"}, {"A.AVI", "B.AVI"}, set()]
    links.assign("boot-1", ALL_CLIPS)
    assert links.mapping == [("A.AVI", [1]), ("B.AVI", [1])]
    links.assign("1", 2)  # a digit means that clip only
    assert links.mapping == [("A.AVI", []), ("B.AVI", [1])]
    links.undo_assignment()
    assert links.mapping == [("A.AVI", [1]), ("B.AVI", [1])]
    links.assign("1", 0)
    assert links.mapping == [("A.AVI", []), ("B.AVI", [])]


def test_trace_thins_pictures_and_keeps_all_motion():
    from fpv_ground_station.sync_trace import FlowSample
    from fpv_ground_station.tui.model import KEPT_PICTURES, SyncTrace

    trace = SyncTrace()
    for i in range(180):
        trace.add(FlowSample(*[None] * 5, float(i), 0.0, 0.0, 0.0, np.array([i]), np.zeros((3, 1))), 0.0)
    trace.add(object(), 1.0)
    assert len(trace.samples) == KEPT_PICTURES and [trace.samples[0].time, trace.samples[-1].time] == [0, 179]
    assert len(trace.times) == 180 and trace.rates.shape == (3, 180) and len(trace.later) == 1


def test_old_uploads_without_a_thumbnail_are_published(rig):
    state = State(rig.cfg.flights_dir)
    state.update("a" * 64, source="old/PICT1.AVI", upload=Upload(25, "Flight #25", "a", "entry", [], ""))
    state.update("b" * 64, source="cut/PICT1.AVI", upload=Upload(26, "Flight #26", "b", None, [], ""))
    rig.station.start()
    rig.pump()
    assert {r.name: r.status for r in rig.station.recordings} == {
        "old/PICT1.AVI": "Published", "cut/PICT1.AVI": "Problem"}


def test_auto_single_flight_and_rearm_without_publishing_backlog(rig):
    other = rig.cfg.videos_dir / "previous.avi"
    other.write_bytes(b"old flight")
    s = rig.ready()
    s.start_render(s.recordings)
    rig.pump()
    s.erase = s.auto_render = False
    s.set_auto(True)
    rig.pump()
    assert len(rig.imports) == len(rig.uploads) == 1
    assert all(rig.imports[0][key] for key in ("erase", "erase_flash", "dump", "single_flight"))
    assert rig.renders[-1][1].logs and s.get(other.name).status == "Rendered"
    assert s.auto and s.import_job.done and not s.batch
    rig.poll()
    assert len(rig.imports) == 1
    rig.paths = [rig.clip("PICT3.AVI")]
    rig.flash_used = 10_000_000
    rig.poll()
    assert len(rig.imports) == len(rig.uploads) == 2


def test_auto_waits_for_exactly_one_new_clip_flash_and_youtube(rig):
    rig.paths.append(rig.clip("PICT2.AVI"))
    s = rig.ready()
    s.clips[-1].selected = False
    s.set_auto(True)
    rig.pump()
    assert not rig.imports
    rig.paths.pop()
    rig.flash_used = 0
    s._probe_after = 0
    rig.poll()
    assert not rig.imports
    rig.flash_used = 10
    s._probe_after = 0
    s.youtube.lamp = "attention"
    rig.poll()
    assert not rig.imports
    s.set_auto(False)
    s.youtube.lamp = "ready"
    rig.poll()
    assert not rig.imports


def test_auto_disarms_after_sync_error(rig, monkeypatch):
    def fail(*args, **kwargs):
        raise SyncError("Failed to sync")

    monkeypatch.setattr(pipeline, "render_source", fail)
    s = rig.ready()
    s.set_auto(True)
    rig.pump()
    rig.poll()
    assert not s.auto and s.flow_error == "Failed to sync"
    assert len(rig.imports) == 1 and not rig.uploads


def test_publish_batch_refreshes_number_and_stops_on_failure(rig, monkeypatch):
    for i in range(3):
        (rig.cfg.videos_dir / f"clip{i}.avi").write_bytes(bytes([i]))
    s = rig.ready()
    s.start_render(s.recordings)
    rig.pump()
    for r in s.recordings:
        s.prepare_publish(r)
        rig.pump()
    s.recordings[1].visibility = "Private"

    def publish(*args, **kwargs):
        if len(rig.uploads) == 2:
            raise FpvError("offline")
        return rig.publish(*args, **kwargs)

    monkeypatch.setattr(pipeline, "publish_source", publish)
    s.start_batch(s.recordings)
    rig.pump()
    assert [(privacy, preview.index) for privacy, preview in rig.uploads] == [("public", 25), ("private", 26)]
    assert not s.batch and "offline" in s.flow_error
    assert s.get("clip2.avi").status == "Rendered"


def test_auto_button_publishes_one_flight(rig):
    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        s = rig.ready()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.press("a")
            assert not s.auto and "ERASES" in app.screen.copy
            await pilot.click("#confirm")
            await until(pilot, lambda: s.last_upload is not None and "Public" in listed(app))
            assert s.auto and s.import_job.done
            await pilot.press("a")
            assert not s.auto

    asyncio.run(drive())


def test_pilot_recap_before_three_uploads(rig, monkeypatch):
    from fpv_ground_station.tui import GroundStationApp

    monkeypatch.setattr("fpv_ground_station.tui.app.monotonic", lambda: rig.time)

    async def drive():
        for i in range(3):
            (rig.cfg.videos_dir / f"clip{i}.avi").write_bytes(bytes([i]))
        s = rig.ready()
        s.start_render(s.recordings)
        rig.pump()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(80, 24)) as pilot:
            await show_flight(pilot, app, s.recordings[0])
            await until(pilot, lambda: "PUBLISH 3 VIDEOS" in app.query_one("#go").label.plain)
            rig.time += 1
            await pilot.click("#go")
            await until(pilot, lambda: "3 PUBLIC" in app.query_one("#go").label.plain)
            assert [f"#{n}" in app.painted[f"review-{i}"].plain for i, n in enumerate((25, 26, 27))] == [True] * 3
            await pilot.press("space")  # leave out the selected flight, then take it back
            await until(pilot, lambda: "2 PUBLIC" in app.query_one("#go").label.plain)
            await pilot.press("space")
            await until(pilot, lambda: "3 PUBLIC" in app.query_one("#go").label.plain)
            assert not rig.uploads
            rig.time += 1
            await pilot.click("#go")
            await until(pilot, lambda: not s.batch and len(rig.uploads) == 3)
            assert [r.index for _, r in rig.uploads] == [25, 26, 27]
            assert not app.todo

    asyncio.run(drive())


def test_settings_are_saved(rig):
    from textual.widgets import Select

    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        s = rig.ready()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(80, 24)) as pilot:
            await until(pilot, lambda: app.query_one_optional("#default-erase") is not None and app.connected)
            await pilot.click("#default-erase")
            await until(pilot, lambda: not s.cfg.import_erase)
            await pilot.press("s")
            await until(pilot, lambda: app.query_one_optional("#default-trim") is not None)
            app.query_one("#default-trim").focus()
            await pilot.press("space")
            await until(pilot, lambda: not s.cfg.trim_idle)
            app.query_one("#default-panels", Select).value = "Classic"
            await until(pilot, lambda: s.cfg.overlay_style == "current")
            app.query_one("#default-playlist", Select).value = ""
            await until(pilot, lambda: not s.cfg.playlist_id)
            app.query_one("#default-playlist", Select).value = "flights"
            await until(pilot, lambda: s.cfg.playlist_id == "flights")
            assert not s.erase

    asyncio.run(drive())


def test_same_filename_distinguishes_import_times_and_linked_clips(rig):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.model import Recording, Status

    folders = ["flight_2026-12-24_164312_1", "flight_2026-12-24_164312_2", "flight_2026-12-24_170000",
               "flight_2026-12-24_170030"]
    rig.station.recordings = [Recording(folder + "/PICT0001.AVI", Status.READY) for folder in folders]
    app = GroundStationApp(rig.config, station=rig.station)
    names = [app.flight_name(r) for r in rig.station.recordings]
    assert names == ["24 Dec 16:43·1", "24 Dec 16:43·2", "24 Dec 17:00·1", "24 Dec 17:00·2"]


def test_auto_shows_live_render_and_disarming_keeps_it_local(rig, monkeypatch):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.preview import PreviewFrame, RenderPreview, Telemetry

    entered, release = Event(), Event()

    def render(cfg, item, digest, *, observer, **options):
        observer.stage("FRAMES")
        observer.progress(10, 100)
        frame = PreviewFrame(Image.new("RGB", (320, 240), "#287881"), 12, 10, Telemetry(amps=7))
        observer.station._events.put((observer._show_preview, (frame,)))
        entered.set()
        assert release.wait(TIMEOUT)
        return rig.render(cfg, item, digest, observer=observer, **options)

    monkeypatch.setattr(pipeline, "render_source", render)

    async def drive():
        s = rig.ready()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.press("a", "tab", "enter")
            try:
                await until(pilot, lambda: entered.is_set() and app.query_one_optional(RenderPreview) is not None)
                await until(pilot, lambda: "7.0 A" in app.query_one(RenderPreview).shown.plain)
                assert app.record.status == "Rendering" and app.query_one(RenderPreview).size.height >= 9
                await pilot.press("a")
                assert not s.auto
            finally:
                release.set()
            await until(pilot, lambda: s.recordings[0].status == "Rendered")
            assert not s.batch and not rig.uploads

    asyncio.run(drive())


def test_arrows_unfold_enter_and_leave(rig):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.clip_views import FLIGHTS_ROW

    rig.ports, rig.card = [], None
    (rig.cfg.videos_dir / "PICT9.AVI").write_bytes(b"a flight in the list")

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=(80, 24)) as pilot:
            await until(pilot, lambda: app.record)
            flights, right = app.query_one("#flights"), app.query_one("#right")
            await pilot.press("left")
            assert app.focus_name == FLIGHTS_ROW and "PICT" not in listed(app).splitlines()[0]
            await pilot.press("left")
            assert app.folds is False and len(listed(app).splitlines()) == 3
            await pilot.press("right")
            assert app.focused is flights and len(listed(app).splitlines()) == 4
            await pilot.press("down", "right")
            assert app.focused.id == "go" and right.display and not flights.display
            await pilot.press("left")
            assert app.focused is flights and flights.display and not right.display
            await pilot.press("end", "enter")
            assert app.mode == "settings" and app.focused.id == "authorize"
            await pilot.press("down")
            assert app.focused.id == "default-playlist"  # an arrow does not open the list of a Select

    asyncio.run(drive())


def test_an_arrow_counts_before_its_message(rig):
    """A paint or a key can come between an arrow and the message of the table."""
    from textual.widgets import DataTable

    from fpv_ground_station.tui import GroundStationApp

    rig.ports, rig.card = [], None
    for name in ("PICT8.AVI", "PICT9.AVI"):
        (rig.cfg.videos_dir / name).write_bytes(name.encode())

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=(120, 36)) as pilot:
            await until(pilot, lambda: len(rig.station.recordings) == 2 and app.record)
            table, first = app.query_one("#flights"), app.record
            with table.prevent(DataTable.RowHighlighted):
                table.action_cursor_down()
                await app.redraw()
                assert app.record is not first
                table.action_cursor_up()
                assert app.check_action("move", ("up",)) is False and app.record is first  # any key asks this first
                app.focus_list()
                await app.action_move("left")
            assert app.section
            await pilot.press("s")
            await until(pilot, lambda: app.query_one_optional("#default-panels") is not None)
            app.query_one("#default-panels").focus()
            await pilot.press("enter", "escape")
            await pilot.pause()
            assert app.mode == "settings" and app.focused.id == "default-panels"  # Escape only closed the choices

    asyncio.run(drive())


def test_a_small_window_shows_a_message_and_comes_back(rig):
    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        s = rig.ready()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(60, 15)) as pilot:
            await until(pilot, lambda: "60×15" in str(app.query_one("#too-small").render()))
            await pilot.press("i", "g", "a", "enter")
            assert not s.importing and not s.auto and len(app.screen_stack) == 1
            assert not app.query_one("#body").region.area
            await pilot.resize_terminal(120, 36)
            await until(pilot, lambda: app.query_one("#flights").region.area and app.focused is not None)
            assert not app.query_one("#too-small").region.area
            for size, body, both in (((90, 30), True, False), ((160, 45), True, True), ((60, 15), False, True),
                                     ((80, 24), True, False)):
                await pilot.resize_terminal(*size)
                await pilot.pause(.05)
                assert bool(app.query_one("#body").region.area) == body, size
                if body:
                    assert (app.query_one("#right").display and app.query_one("#flights").display) == both, size

    asyncio.run(drive())


def test_a_resize_paints_the_whole_screen_even_at_the_same_size(rig, monkeypatch):
    from textual._compositor import LayoutUpdate
    from textual.events import Resize
    from textual.geometry import Size

    from fpv_ground_station.tui import GroundStationApp

    rig.ports, rig.card = [], None
    painted, display = [], GroundStationApp._display

    def record(app, screen, update):
        if isinstance(update, LayoutUpdate):
            painted.append(update.region.size)
        display(app, screen, update)

    monkeypatch.setattr(GroundStationApp, "_display", record)

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=(150, 25)) as pilot:
            await until(pilot, lambda: app.query_one("#flights").region.area)
            for dialog in (False, True):
                if dialog:
                    await pilot.press("question_mark")
                await pilot.pause(.5)
                painted.clear()
                for size in (Size(120, 30), Size(150, 25)):  # too fast for Textual to see the first one
                    app.post_message(Resize(size, size))
                await until(pilot, lambda: painted)
                assert painted[-1] == Size(150, 25)

    asyncio.run(drive())


def test_a_device_does_not_move_the_user_who_types(rig):
    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        r, s = rig.rendered(), rig.station
        rig.ports.clear()
        rig.pump()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(120, 36)) as pilot:
            await show_flight(pilot, app, r)
            await until(pilot, lambda: app.query_one_optional("#title") is not None)
            app.query_one("#title").focus()
            await until(pilot, lambda: app.focused.id == "title")
            app.connected = set()  # as if the devices arrived now
            await pilot.press("x", "i")
            await pilot.pause(.2)
            assert app.connected and app.record is r and r.title.endswith("xi")

    asyncio.run(drive())


def test_a_new_panel_keeps_the_focus_and_the_text(rig):
    """A search that ends in the background builds the panel again while the pilot types."""
    from fpv_ground_station.plans import FlightPlan
    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        r, s = rig.rendered(), rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(120, 36)) as pilot:
            await show_flight(pilot, app, r)
            await until(pilot, lambda: app.query_one_optional("#title") is not None)
            field = app.query_one("#title")
            field.focus()
            await pilot.press("home", "N", "e")
            s.desk.scan.plans[r.digest] = FlightPlan("", 100, 1.0, ())
            await until(pilot, lambda: app.query_one("#title") is not field)
            await pilot.press("a", "r")
            assert app.focused is app.query_one("#title") and not s.auto
            assert app.focused.value.startswith("Near") and r.title == app.focused.value

    asyncio.run(drive())


def test_a_setting_keeps_the_focus(rig):
    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        s = rig.ready()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(120, 40)) as pilot:
            await until(pilot, lambda: app.mode == "import" and app.connected)
            await pilot.press("s")
            await until(pilot, lambda: app.focused is not None and app.focused.id == "authorize")
            box = app.query_one("#default-trim")
            box.focus()
            await pilot.press("space")
            await until(pilot, lambda: app.query_one("#default-trim") is not box and app.query_one("#default-trim").is_mounted)
            assert app.focused.id == "default-trim"

    asyncio.run(drive())


def test_auto_does_not_publish_a_render_without_telemetry(rig):
    s = rig.ready()
    s.set_auto(True)
    s.tick()
    assert s.auto_job
    s.change_config(overlay_style="off")
    rig.pump()
    assert not s.auto and "without telemetry" in s.flow_error
    assert len(rig.renders) == 1 and not rig.uploads


def test_template_change_keeps_the_number_of_edited_text(rig):
    r = rig.rendered()
    s = rig.station
    r.title = "Dive #25"
    s.change_config(title_template="Dive #{n}")
    rig.pump()
    assert r.preview is None and r.review_number == 25
    rig.titles = ["Dive #27"]
    s.start_batch([r])
    rig.pump()
    assert not rig.uploads and r.number == 28 and "Flight number changed" in s.flow_error
    rig.titles = []
    r.drop_preview()
    s.prepare_publish(r)
    rig.pump()
    assert r.number == 25 and r.review_number is None


def test_stop_dialog_also_stops_the_next_auto_step(rig, monkeypatch):
    from fpv_ground_station.tui import GroundStationApp

    rendering, finish_render = Event(), Event()

    def render(*args, **kwargs):
        rendering.set()
        assert finish_render.wait(TIMEOUT)
        return rig.render(*args, **kwargs)

    monkeypatch.setattr(pipeline, "render_source", render)

    async def drive():
        s = rig.ready()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(120, 36)) as pilot:
            try:
                await until(pilot, lambda: app.mode == "import" and app.connected)
                await pilot.press("a", "tab", "enter")
                await until(pilot, lambda: rendering.is_set() and app.query_one_optional("#stop-render") is not None)
                app.focus_list()
                await pilot.press("escape")
                assert app.screen.heading == "STOP RENDER"
                finish_render.set()
                await until(pilot, lambda: s.recordings[0].status == "Rendered")
                assert not s.batch and not rig.uploads
                await pilot.click("#confirm")
                await until(pilot, lambda: not s.auto)
            finally:
                finish_render.set()
            await until(pilot, lambda: s.active("Publishing") is None)
            assert s.last_upload is None and not s.batch

    asyncio.run(drive())


def test_failed_import_leaves_auto_available(rig, monkeypatch):
    from fpv_ground_station.tui import GroundStationApp

    def fail(cfg, clips, dump, **options):
        raise importer.ImportFailure("Card copy disconnected.")

    monkeypatch.setattr(importer, "commit_import", fail)

    async def drive():
        s = rig.ready()
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(80, 24)) as pilot:
            app.begin_import(s.plan)
            await until(pilot, lambda: s.import_job.done and not app.follow_import)
            assert app.can_toggle_auto()

    asyncio.run(drive())


def hold_clip(rig, monkeypatch, video):
    """Leave a partial file in the cache until the test releases the worker."""
    entered, release = Event(), Event()

    def sync(path, folder, *, progress, check_cancelled, status):
        if path == video:
            partial = folder / ".partial.avi"
            partial.write_bytes(b"partial")
            try:
                progress(1, path.stat().st_size)
                entered.set()
                assert release.wait(TIMEOUT)
                check_cancelled()
            finally:
                partial.unlink(missing_ok=True)
        return rig.sync_clip(path, folder, progress=progress, check_cancelled=check_cancelled, status=status)

    monkeypatch.setattr(importer, "sync_clip", sync)
    return entered, release


def reach_card_worker(rig, entered):
    """Drive discovery and any earlier copies without waiting for the held clip."""
    s = rig.station
    s.start()
    for _ in range(20):
        s.tick()
        if entered.is_set():
            return
        if s.lanes[importer.Device.CARD].clip == rig.paths[-1]:
            assert entered.wait(TIMEOUT)
            return
        for future in tuple(s.working.values()):
            future.result(TIMEOUT)
    pytest.fail("SD card copy did not start")


def test_background_sync_only_writes_verified_cache(rig):
    s = rig.ready()
    assert s.staged_flash.path.is_file() and s.staged_clips[rig.paths[0]].path.is_file()
    assert {path.name for path in rig.cfg.videos_dir.iterdir()} == {importer.STAGING_NAME}
    assert rig.paths[0].is_file() and rig.flash_used and not rig.imports and not s.running


def test_confirm_early_freezes_plan_and_commits_once(rig, monkeypatch):
    first, = rig.paths
    rig.paths.append(rig.clip("PICT2.AVI"))
    entered, release = hold_clip(rig, monkeypatch, rig.paths[-1])
    try:
        reach_card_worker(rig, entered)
        s = rig.station
        if drone := s.working.get("sync-drone"):
            drone.result(TIMEOUT)
        s.tick()
        shown = s.plan
        assert s.start_import(shown) and s.armed
        s.clips[-1].selected = False
        s.erase = False
        assert not rig.imports
    finally:
        release.set()
    rig.pump()
    assert len(rig.imports) == 1 and rig.imports[0]["videos"] == [first, rig.paths[-1]]
    assert rig.imports[0]["erase"] and rig.imports[0]["erase_flash"]


def test_pause_imports_verified_clips_and_keeps_flash(rig, monkeypatch):
    rig.paths.append(rig.clip("PICT2.AVI"))
    entered, release = hold_clip(rig, monkeypatch, rig.paths[-1])
    card = importer.Device.CARD
    try:
        reach_card_worker(rig, entered)
        s = rig.station
        assert s.start_import()
        s.stop_sync(card)
        assert s.import_job.done and "paused" in s.import_job.error
        assert s.syncing(card) and not s.sync_action(card)
        assert (s.staging / ".partial.avi").exists()
    finally:
        release.set()
    rig.pump()
    assert not (s.staging / ".partial.avi").exists()
    assert s.sync_action(card) == "resume"
    assert s.start_import()
    rig.pump()
    assert rig.imports[0]["videos"] == rig.paths[:1]
    assert rig.imports[0]["erase"] and not rig.imports[0]["erase_flash"]
    rig.poll()
    assert len(rig.flash_syncs) == 1 and rig.flash_used
    assert rig.paths[1].exists() and not rig.paths[0].exists()


def test_removed_card_keeps_verified_clips_without_card_erase(rig):
    s = rig.ready()
    original = rig.paths[0]
    saved = s.staged_clips[original]
    rig.card = None
    rig.poll()
    assert s.clip_status(s.clips[0]) == "COPIED" and s.staged_clips[original] == saved
    assert s.start_import(s.plan)
    rig.pump()
    assert original.exists() and not rig.imports[0]["erase"] and rig.imports[0]["card"] is None


def test_card_swap_discards_staged_clips_even_at_same_path(rig):
    s = rig.ready()
    root = rig.card
    old = s.staged_clips[rig.paths[0]]
    root.rename(root.with_name("old-card"))
    rig.card = None
    rig.poll()
    assert old.path.exists()
    rig.card = root
    root.mkdir()
    rig.paths = [rig.clip("PICT1.AVI")]
    rig.paths[0].write_bytes(b"content from another card")
    rig.poll()
    assert not old.path.exists()
    assert s.staged_clips[rig.paths[0]].path.read_bytes() == b"content from another card"
    assert len(rig.clip_syncs) == 2
    assert sum("mounted again" in event for event in s.events) == 1


def test_drone_replug_keeps_same_dump_and_resyncs_changed_used_size(rig):
    s = rig.ready()
    old = s.staged_flash
    rig.ports.clear()
    rig.poll()
    assert not s.plan.erase_flash and s.plan.flash_size == old.size
    rig.ports.append("COM6")
    rig.poll()
    assert s.staged_flash is old and rig.flash_syncs == ["COM5"]
    rig.ports.clear()
    rig.poll()
    rig.flash_used += 10
    rig.ports.append("COM6")
    rig.poll()
    assert not old.path.exists() and s.staged_flash.size == rig.flash_used
    assert rig.flash_syncs == ["COM5", "COM6"]


def test_sync_error_stays_on_its_device_and_can_retry(rig, monkeypatch):
    def fail(*args, **kwargs):
        raise FpvError("Corrupt blackbox log.")

    monkeypatch.setattr(importer, "sync_flash", fail)
    s = rig.ready()
    drone = importer.Device.DRONE
    assert s.lanes[drone].error == "Corrupt blackbox log."
    assert s.sync_action(drone) == "retry"
    assert s.can_import and s.plan.flash_size == 0
    assert s.staged_clips[rig.paths[0]].path.is_file()
    monkeypatch.setattr(importer, "sync_flash", rig.sync_flash)
    s.resume_sync(drone)
    rig.pump()
    assert s.staged_flash.path.is_file() and not s.lanes[drone].error and not rig.imports


@pytest.mark.parametrize("cancel", ["escape", "button"])
def test_cancel_armed_import_keeps_syncing(rig, monkeypatch, cancel):
    from fpv_ground_station.tui import GroundStationApp

    entered, release = hold_clip(rig, monkeypatch, rig.paths[0])

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(80, 24)) as pilot:
            try:
                await until(pilot, lambda: entered.is_set() and app.focused is not None and app.focused.id == "go")
                app.go_guard = 0
                await pilot.press("i")
                assert s.armed and "Copying" in listed(app)
                assert "Do not" in app.painted["warning"].plain
                await until(pilot, lambda: app.query_one_optional("#stop-import") is not None)
                if cancel == "escape":
                    await pilot.press("escape", "escape")  # back to the list, then stop
                else:
                    await pilot.click("#stop-import")
                assert s.import_job.done and s.syncing(importer.Device.CARD)
            finally:
                release.set()
            await until(pilot, lambda: not s.syncing(importer.Device.CARD))
            assert s.staged_clips[rig.paths[0]].path.exists() and not rig.imports

    asyncio.run(drive())


def test_quit_joins_background_sync_and_removes_cache(rig, monkeypatch):
    entered, release = hold_clip(rig, monkeypatch, rig.paths[0])
    try:
        reach_card_worker(rig, entered)
        s = rig.station
        folder = s.staging
        assert not s.running and (folder / ".partial.avi").exists()
        assert s.request_shutdown()
        assert s.lanes[importer.Device.CARD].cancelled.is_set()
    finally:
        release.set()
    s.close()
    assert not folder.exists() and rig.paths[0].exists() and not rig.imports


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
@pytest.mark.parametrize("count", [1, 3])
def test_import_controls_fit_and_arrows_leave_them(rig, monkeypatch, size, count):
    from fpv_ground_station.tui import GroundStationApp

    (rig.cfg.videos_dir / "PICT9.AVI").write_bytes(b"a flight in the list")
    rig.paths.extend(rig.clip(f"PICT{n}.AVI") for n in range(2, count + 1))
    entered, release = hold_clip(rig, monkeypatch, rig.paths[-1])

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=size) as pilot:
            try:
                await until(pilot, lambda: entered.is_set() and app.query_one("#card-line").available)
                await until(pilot, lambda: app.query_one_optional("#clips") is not None)
                panel = app.query_one("#right").region
                for selector in ("#card-line", "#drone-line", "#default-erase", "#go", "#import-result"):
                    region = app.query_one(selector).region
                    assert region.area and panel.contains_region(region)
                assert app.query_one("#clips").region.height == count + 1
                assert app.query_one("#go").region.width >= len(app.query_one("#go").label)
                app.query_one("#card-line").focus()
                await until(pilot, lambda: "Press to pause" in app.painted["card-line"].plain)
                assert app.painted["warning"].plain.startswith("! Do not")
                assert app.query_one("#flights").display == (not app.one_panel)
                await pilot.press("left")
                assert app.focused.id == "flights" and "IMPORT" in listed(app).splitlines()[0]
                assert app.query_one("#right").display == (not app.one_panel)
                await pilot.press("down", "down")
                await until(pilot, lambda: app.mode == "flight" and app.record.name == "PICT9.AVI")
            finally:
                release.set()

    asyncio.run(drive())


@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
def test_device_click_enter_and_space_share_one_control(rig, monkeypatch, size):
    from fpv_ground_station.tui import GroundStationApp

    rig.paths.append(rig.clip("PICT2.AVI"))
    entered, release = hold_clip(rig, monkeypatch, rig.paths[-1])

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        card = importer.Device.CARD
        async with app.run_test(size=size) as pilot:
            try:
                await until(pilot, lambda: entered.is_set() and app.query_one("#card-line").available)
                control = app.query_one("#card-line")
                selection = [c.selected for c in s.clips]
                await pilot.click("#card-line")
                assert s.lanes[card].stopped and s.syncing(card)
                await until(pilot, lambda: app.device_state(card)[2] == "Pausing…")
                await pilot.click("#card-line")
                assert s.lanes[card].stopped  # no action until the worker has ended
                release.set()
                await until(pilot, lambda: s.sync_action(card) == "resume" and control.available)
                control.focus()
                release.clear()
                await pilot.press("enter")
                await until(pilot, lambda: s.sync_action(card) == "pause" and control.available)
                await pilot.press("space")
                assert s.lanes[card].stopped and [c.selected for c in s.clips] == selection
                assert app.query_one("#card-line") is control
                await until(pilot, lambda: s.staged_flash is not None)
                drone = app.query_one("#drone-line")
                assert not drone.focusable
                await pilot.click("#drone-line")
                assert s.staged_flash is not None and not s.lanes[importer.Device.DRONE].stopped
            finally:
                release.set()

    asyncio.run(drive())


def test_removed_card_during_armed_import_drops_only_partial_copy(rig, monkeypatch):
    rig.paths.append(rig.clip("PICT2.AVI"))
    entered, release = hold_clip(rig, monkeypatch, rig.paths[-1])
    try:
        reach_card_worker(rig, entered)
        s = rig.station
        assert s.start_import()
        verified = s.staged_clips[rig.paths[0]]
        rig.card.rename(rig.card.with_name("removed-card"))
        rig.card = None
        rig.time += 1
        s.tick()
        s.working["poll"].result(TIMEOUT)
        s.tick()
        assert s.import_job.done and "disconnected" in s.import_job.error
        assert not s.lanes[importer.Device.CARD].error
    finally:
        release.set()
    rig.pump()
    assert verified.path.exists() and not (s.staging / ".partial.avi").exists()
    assert not rig.imports and s.clip_status(s.clips[0]) == "COPIED"


def test_eject_keeps_staged_copy_and_updates_erase_caption(rig, monkeypatch):
    s = rig.ready()
    monkeypatch.setattr("fpv_ground_station.tui.station.sys.platform", "darwin")
    calls = []

    def eject(root, out):
        calls.append(root)
        rig.card = None
        return True

    monkeypatch.setattr(importer, "release_card", eject)
    root = s.card_root
    assert s.can_eject
    s.eject_card()
    rig.pump()
    assert calls == [root] and s.card_root is None and s.can_import
    assert s.clip_status(s.clips[0]) == "COPIED"
    assert import_outcome(s.plan) == "Then erases the flash. Keeps the clips."
    assert rig.paths[0].exists() and not rig.imports


def test_videos_folder_change_restarts_sync_in_new_cache(rig):
    s = rig.ready()
    old = s.staging
    rig.config.write_text("playlist_id: flights\nvideos_dir: new-library\n", encoding="utf-8")
    s.reload()
    rig.pump()
    assert not old.exists()
    assert s.staging == rig.cfg.videos_dir.parent / "new-library" / importer.STAGING_NAME
    assert s.staged_clips[rig.paths[0]].path.parent == s.staged_flash.path.parent == s.staging
    assert len(rig.clip_syncs) == len(rig.flash_syncs) == 2


def test_new_clip_resyncs_flash_after_keeping_originals(rig):
    s = rig.ready()
    s.erase = False
    assert s.start_import()
    rig.pump()
    rig.poll()
    assert len(rig.flash_syncs) == 1 and s.staged_flash is None
    rig.paths.append(rig.clip("PICT2.AVI"))
    rig.poll()
    assert len(rig.flash_syncs) == 2 and s.staged_flash.path.exists()


def test_real_importer_moves_and_erases_only_on_confirmation(rig, monkeypatch):
    for name, function in REAL_IMPORTER.items():
        monkeypatch.setattr(importer, name, function)
    rig.ports.clear()
    rig.paths.append(rig.clip("PICT2.AVI"))
    s = rig.ready()
    rig.poll()
    assert len(s.staged_clips) == 2 and all(p.exists() for p in rig.paths)
    assert [p.name for p in rig.cfg.videos_dir.iterdir()] == [importer.STAGING_NAME] and not s.recordings
    s.auto_render = False
    s.clips[1].selected = False
    assert s.start_import(s.plan)
    rig.pump()
    folder, = s.import_job.folders
    assert [p.name for p in folder.iterdir()] == ["PICT1.AVI"]
    assert (folder / "PICT1.AVI").read_text(encoding="utf-8") == "PICT1.AVI"
    assert not rig.paths[0].exists() and rig.paths[1].exists()
    assert (rig.cfg.videos_dir / importer.STAGING_NAME).exists()
    s.close()
    assert [p.name for p in rig.cfg.videos_dir.iterdir()] == [folder.name]


def test_paused_card_can_be_ejected_and_keeps_its_copies(rig, monkeypatch):
    monkeypatch.setattr("fpv_ground_station.tui.station.sys.platform", "darwin")
    ejected = []
    monkeypatch.setattr(importer, "release_card", lambda root, out: ejected.append(root) or True)
    entered, release = hold_clip(rig, monkeypatch, rig.paths[0])
    reach_card_worker(rig, entered)
    s = rig.station
    assert not s.can_eject
    s.stop_sync(importer.Device.CARD)
    release.set()
    rig.pump()
    assert s.can_eject and s.sync_action(importer.Device.CARD) == "resume"
    s.eject_card()
    root, rig.card = rig.card, None
    rig.pump()
    assert ejected == [root] and s.card.lamp == "safe" and rig.paths[0].exists()


def test_failed_commit_reads_the_drone_again(rig, monkeypatch):
    s = rig.ready()

    def changed(*args, **kwargs):
        rig.flash_used += 10
        raise importer.ImportFailure("The blackbox flash size changed since the download.")

    monkeypatch.setattr(importer, "commit_import", changed)
    assert s.start_import()
    rig.pump()
    monkeypatch.setattr(importer, "commit_import", rig.commit)
    rig.poll()
    assert s.staged_flash.size == rig.flash_used and rig.paths[0].exists()
    assert s.start_import()
    rig.pump()
    assert not s.import_job.error and rig.imports[0]["erase_flash"]


def test_an_imported_clip_can_be_selected_again(rig):
    rig.saved.add(rig.paths[0])
    s = rig.ready()
    assert not rig.clip_syncs and not s.can_import
    s.clips[0].selected = True
    rig.pump()
    assert rig.clip_syncs == rig.paths and s.can_import


def test_clip_still_being_written_syncs_once_it_settles(rig, monkeypatch):
    attempts = []

    def growing(video, folder, **options):
        attempts.append(video)
        if len(attempts) == 1:
            video.write_text("the complete recording", encoding="utf-8")
            raise importer.SourceChanged("The original changed during the copy.")
        return rig.sync_clip(video, folder, **options)

    monkeypatch.setattr(importer, "sync_clip", growing)
    s = rig.ready()
    card = importer.Device.CARD
    assert len(attempts) == 1 and not s.lanes[card].error and not s.staged_clips
    for _ in range(3):
        rig.poll()
    assert len(attempts) == 2 and not s.lanes[card].error
    assert s.staged_clips[rig.paths[0]].path.read_text(encoding="utf-8") == "the complete recording"
    assert "PICT1.AVI verified" in s.events[-1]


def test_failed_flash_erase_never_says_safe_to_unplug(rig, monkeypatch):
    s = rig.ready()

    def fail(cfg, clips, dump, *, status, **options):
        status(importer.Device.DRONE, importer.Phase.ERASING)
        rig.busy = True  # the drone does not answer during an erase
        raise importer.ImportFailure("The blackbox flash erase did not finish in time.", erased=True)

    monkeypatch.setattr(importer, "commit_import", fail)
    s.start_import()
    rig.pump()
    assert s.import_job.error and s.drone.lamp == "attention" and not s.plan.erase_flash
    rig.busy = False
    for _ in range(5):
        rig.poll()
    assert s.drone.lamp == "ready"


@pytest.mark.parametrize("phase, detail", [
    (importer.Phase.SAFE, "Safe to unplug"), (importer.Phase.EJECT_REQUIRED, "Eject it")])
def test_finished_card_shows_imported_while_the_flash_is_erased(rig, monkeypatch, phase, detail):
    from fpv_ground_station.tui import GroundStationApp

    release = Event()

    def commit(cfg, clips, dump, *, status, **options):
        for device, step in ((importer.Device.CARD, importer.Phase.ERASING), (importer.Device.CARD, phase),
                             (importer.Device.DRONE, importer.Phase.ERASING)):
            status(device, step)
        assert release.wait(TIMEOUT)
        return rig.commit(cfg, clips, dump, status=status, **options)

    monkeypatch.setattr(importer, "commit_import", commit)

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(120, 36)) as pilot:
            await until_importable(pilot, app, s)
            await pilot.press("i")
            try:
                await until(pilot, lambda: "Erasing drone" in listed(app))
                assert app.device_state(importer.Device.CARD)[2] == detail
                await until(pilot, lambda: "Do not unplug the drone." in app.painted["warning"].plain)
                if phase == importer.Phase.SAFE:  # the ejected card leaves the system during the erase
                    monkeypatch.setattr("fpv_ground_station.tui.station._mount_stamp", lambda root: None)
                    rig.card = None
                    rig.time += 1
                    await until(pilot, lambda: s.card_root is None)
                    await pilot.pause()
                    assert app.device_state(importer.Device.CARD)[2] == detail
            finally:
                release.set()

    asyncio.run(drive())


def test_pilot_archive_key_asks_before_moving(rig, monkeypatch):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.app import Confirm

    rig.paths += [rig.clip("PICT2.AVI")]
    monkeypatch.setattr("fpv_ground_station.tui.app.monotonic", lambda: rig.time)
    monkeypatch.setattr(link, "inspect_folder", lambda cfg, folder: (
        [link.VideoInfo(folder / p.name, 75) for p in rig.paths], [link.LogInfo(1, 1, 20, .7)]))

    async def drive():
        s = rig.station
        app = GroundStationApp(rig.config, station=s)
        async with app.run_test(size=(120, 36)) as pilot:
            await until_importable(pilot, app, s)
            await pilot.click("#go")
            await until(pilot, lambda: app.linking)
            await pilot.press("escape")
            await until(pilot, lambda: not app.linking and app.archive_target is not None)
            folder = app.archive_target.folder
            await pilot.press("d")
            assert isinstance(app.screen, Confirm) and "archive/" in app.screen.copy
            await pilot.press("escape")
            assert folder.exists()
            await pilot.press("d", "tab", "enter")
            await until(pilot, lambda: not s.recordings)
            assert not folder.exists() and (rig.cfg.archive_dir / folder.name).is_dir()

    asyncio.run(drive())


@pytest.mark.parametrize("synced", [False, True])
def test_render_with_the_saved_clock_keeps_the_sync_replay(rig, monkeypatch, synced):
    from fpv_ground_station.sync_trace import LogProgress

    r = rig.rendered()
    r.trace.add(object(), 0)
    replay, render = r.trace, rig.render

    def render_source(*args, observer, **options):
        observer.sync(LogProgress(1, 1, "blackbox.bbl", None, 60))
        if synced:
            observer.sync(object())
        return render(*args, observer=observer, **options)

    monkeypatch.setattr(pipeline, "render_source", render_source)
    rig.station.start_render([r])
    rig.pump()
    assert r.status == "Rendered" and r.trace.has_replay
    assert (r.trace is replay) is not synced
