"""Run device and disk operations in workers and apply their results on the UI thread.

Workers have separate caches for the card and the library. They send progress
and completion through one queue. Only tick and actions called by the UI change
the station. Verified files stay in a cache until a confirmed plan can commit.
The commit's erase boundary shares a lock with Stop and Quit.
"""

import random
import shutil
import sys
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Lock, Thread
from time import monotonic

from PIL import Image

from .. import importer, link, media, msp, pipeline, sources, tracks, youtube
from ..config import Config, load_config, render_description, render_title, update_config
from ..console import JobObserver
from ..errors import FpvError
from ..importer import Device as ImportDevice, Phase
from ..state import State, file_sha256, load_state
from ..sync import SyncError
from .desk import ClipDesk, scan_clips, stored_source
from .model import (PANELS, TICKABLE, Clip, DamageDraft, Device, ImportJob, ImportPlan, Job, Lane, Links, Log, Meter, Recording,
                    Status, SyncTrace, Templates, error_text, metadata_error)

POLL_SECONDS = 1
PORT_RETRY_SECONDS = 4
SETTLE_SECONDS = 3  # wait before copying a clip again after another program changed it
PROGRESS_INTERVAL = 0.1
EVENT_LIMIT = 2000
TRACE_LIMIT = 5  # recordings that keep their sync trace in memory
PICTURES_KEPT = 30
CRASH_LEAD = .7  # seconds from the picture of a crash to its shock, to recognize the place
PICTURE_AT = .4  # part of a video before its picture: past the takeoff, before the landing
SYNC_WORKERS = {ImportDevice.CARD: "sync-card", ImportDevice.DRONE: "sync-drone"}
SYNC_NAMES = {ImportDevice.CARD: "SD card", ImportDevice.DRONE: "Drone"}


class Stopped(FpvError):
    """A worker reached a cancellation checkpoint."""


def _mount_stamp(root):
    """Compare the mounted volume even when another card takes the same path."""
    try:
        return importer.file_stamp(root)[:2]
    except OSError:
        return None


def _ffprobe(cfg):
    with suppress(FpvError):
        return media.resolve_ffprobe(cfg)


def _duration(ffprobe, path):
    if ffprobe is not None:
        with suppress(FpvError):
            return media.video_duration(ffprobe, path)


def _thumbnail(path, previous, current):
    try:
        stamp = path, importer.file_stamp(path)
        image = previous.get(stamp)
        if image is None:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((240, 160))
        current[stamp] = image
        return image
    except (OSError, ValueError):
        return None


class Station:
    def __init__(self, config_path: Path, *, clock=monotonic):
        self.config_path, self.clock = config_path, clock
        self.cfg: Config | None = None
        self.state = State(Path())
        self.config_error = ""
        self.drone = Device(detail="Plug in USB")
        self.card = Device(detail="Insert the DVR card")
        self.youtube = Device(detail="Checking sign-in")
        self.flash = self.flash_total = 0
        self.port = None
        self.card_root = None
        self.erase, self.auto_render = True, True
        self.clips: list[Clip] = []
        self.recordings: list[Recording] = []
        self.import_job: ImportJob | None = None
        self.lanes = {device: Lane(device) for device in ImportDevice}
        self.staged_clips: dict[Path, importer.StagedFile] = {}
        self.staged_flash: importer.StagedFile | None = None
        self.staging: Path | None = None
        self._card_mount = None
        self._card_epoch = 0
        self._known_stamps = {}
        self._probe_used = self._consumed_flash = None
        self.links: Links | None = None
        self.link_error = ""
        self.damage: DamageDraft | None = None
        self.damage_error = ""
        self.playlists: dict[str, str] = {}
        self.events = deque(["Watching USB and card reader."], maxlen=EVENT_LIMIT)
        self.event_count = len(self.events)
        self.working = {}
        self._threads = ThreadPoolExecutor(thread_name_prefix="station")
        self._events = SimpleQueue()
        self._port_lock = Lock()
        self._erase_lock = Lock()
        self._erase_started = False
        self.stopping = False
        self._started = False
        self._next_poll = 0
        self._probe_after = 0
        self._card_after = 0
        self._revision = 0
        self._loaded = -1
        self._card_revision = 0
        self._media_cache = {}
        self._card_cache = {}
        self._card_scan = None
        self._image_cache = {}
        self._pictures = {}
        self._render_queue = deque()
        self._traced = []
        self.desk = ClipDesk(self)
        self._linking = self._previewing = None
        self._auto_folders = set()
        self._archiving = None  # the recording being moved to archive/
        self.auto = False
        self.auto_job: ImportJob | None = None
        self.batch: deque[Recording] = deque()
        self.batch_total = 0
        self.last_upload: Recording | None = None
        self.flow_error = ""
        self._settings = {}
        self._preview_error = None

    def add_event(self, message):
        self.events.append(str(message))
        self.event_count += 1

    def _submit(self, name, work, finished):
        if self.stopping or name in self.working:
            return False

        def run():
            result = error = None
            try:
                result = work()
            except Exception as exc:
                error = exc
            self._events.put((self._finish, (name, finished, result, error)))

        self.working[name] = self._threads.submit(run)
        return True

    def _finish(self, name, finished, result, error):
        self.working.pop(name)
        if error:
            self.add_event(error_text(error))
        finished(result, error)

    def start(self):
        self._started = True

    def tick(self, *, allow_flow=True):
        while True:
            try:
                handle, args = self._events.get_nowait()
            except Empty:
                break
            handle(*args)
        if not self._started or self.stopping:
            return
        if self._loaded != self._revision and "reload" not in self.working:
            self._reload()
        if self.cfg is not None and self.clock() >= self._next_poll and "poll" not in self.working:
            self._next_poll = self.clock() + POLL_SECONDS
            self._poll()
        self._start_next_render()
        if self.cfg is not None and not self.config_error and self._loaded == self._revision:
            self.desk.advance()
        self._save_settings()
        if allow_flow:
            self.advance_flow()
        self._advance_import()
        self._advance_sync()

    @property
    def auto_wait(self):
        if not self.authorized or not self.cfg or not self.cfg.playlist_id:
            return "Set up YouTube in Publish"
        if self.cfg.overlay_style == "off":
            return "Enable telemetry in Render"
        if not self.card_root or not self.card_loaded or len(self.clips) != 1 or self.clips[0].imported or not self.clips[0].size:
            return "Waiting for exactly one new clip"
        if not self.clips[0].seconds:
            return "Cannot read the clip duration"
        if not self.port or not self.flash or not self.drone_ready:
            return "Waiting for blackbox data"
        for device, verified, name in (
            (ImportDevice.CARD, self._clip_staged(self.clips[0]), "SD card"),
            (ImportDevice.DRONE, self.staged_flash is not None, "drone"),
        ):
            if not verified:
                lane = self.lanes[device]
                if lane.stopped:
                    return f"Resume {name} sync"
                if lane.error:
                    return f"Retry {name} sync"
        return ""

    def stop_flow(self, error=""):
        self.auto = False
        self.auto_job = None
        self.batch.clear()
        if error:
            self.flow_error = error
            if error != self.events[-1]:  # _finish has already logged a worker's error
                self.add_event(error)

    def set_auto(self, enabled):
        if not enabled:
            self.stop_flow()
            if self.active(Status.PUBLISHING):
                self.add_event("Auto off. Current upload continues. Press Esc to stop it.")
        elif not self.running and not self.batch and self.cfg and not self.config_error:
            self.flow_error = ""
            self.auto = True

    def advance_flow(self):
        """Continue only after the previous worker's state has landed on disk and been rescanned."""
        if not (self.auto or self.batch) or self.stopping:
            return
        if self.config_error:
            self.stop_flow(self.config_error)
            return
        if self._loaded != self._revision or self.working.keys() & {"settings", "account", "publish"}:
            return
        if self.batch:
            self._publish_next()
            return
        if self.auto_job is None:
            if not self.running and not self.auto_wait:
                if self.start_import(automatic=True):
                    self.auto_job = self.import_job
            return
        job = self.auto_job
        if not job.done:
            return
        if job.error:
            self.stop_flow(job.error)
            return
        record = self.imported_record(job)
        if not record or not record.source.logs or record.status not in (Status.QUEUED, Status.RENDERING, Status.RENDERED):
            self.stop_flow((record and record.render and record.render.error) or "Auto stopped. Check Render.")
        elif record.status == Status.RENDERED:
            # The panels setting can change between the import and the render.
            if not record.saved_render or record.saved_render.settings["overlay_style"] == "off":
                self.stop_flow("Auto stopped. The video was rendered without telemetry.")
            else:
                self.start_batch([record])

    def start_batch(self, records):
        """Freeze membership and order. Each upload needs a fresh playlist number."""
        if self.batch or not records or self.stopping:
            return
        self.flow_error = ""
        self._preview_error = None  # an explicit publish also retries a failed preview
        self.batch_total = len(records)
        self.batch.extend(records)
        self._publish_next()

    def _publish_next(self):
        record = self.batch[0]
        if (self.get(record.name) is not record or not self.authorized or not self.cfg.playlist_id
                or record.status not in (Status.RENDERED, Status.RESUME)):
            self.stop_flow("Publication paused. Check the queue and YouTube account.")
            return
        if not self.can_publish(record):
            return
        if record.status == Status.RENDERED:
            if self.preview_failed(record):
                self.stop_flow("Preview failed. Retry in Publish.")
                return
            if record.preview is None:
                self.prepare_publish(record)
                return
            error = metadata_error(self.text(record, True), self.text(record, False))
            if error or record.review_number is not None:
                self.stop_flow(error or "Flight number changed. Review the edited text.")
                return
        self.start_publish(record)

    def reload(self, *, card_changed=False):
        self._revision += 1
        if card_changed:
            self._card_revision += 1
            self._next_poll = 0

    def _reload(self):
        revision = self._revision

        def work():
            cfg = load_config(self.config_path)
            state = load_state(cfg.flights_dir)
            self._events.put((apply_config, (cfg, state)))
            result = sources.scan(cfg)
            records = []
            cache, images = {}, {}
            ffprobe = _ffprobe(cfg)
            seen = set()
            for item in result.sources:
                try:
                    stamp = importer.file_stamp(item.video)
                    cached = self._media_cache.get(stamp)
                    if cached is None:
                        cached = file_sha256(item.video), _duration(ffprobe, item.video)
                    digest, seconds = cache[stamp] = cached
                    current = pipeline.source_status(cfg, state, item, digest)
                    if current.upload:
                        seen.add(digest)
                    status = {
                        pipeline.SourceState.NOT_RENDERED: Status.READY,
                        pipeline.SourceState.RENDERED: Status.RENDERED,
                        pipeline.SourceState.UPLOAD_PENDING: Status.RESUME,
                        pipeline.SourceState.ARCHIVE_PENDING: Status.RESUME,
                    }[current.status]
                    image = None
                    if current.render:
                        name = sources.output_name(state.flights[digest].source) if current.upload else item.output_name
                        path = pipeline.thumbnail_path(pipeline.render_path(cfg, name))
                        image = _thumbnail(path, self._image_cache, images)
                    clip = Clip(item.video, stamp[2], seconds)
                    records.append(Recording(item.relative, status, clip, item, digest, current.render,
                                             current.upload, image, selected=status in TICKABLE))
                except Exception as exc:
                    records.append(Recording(item.relative, Status.PROBLEM, problem=error_text(exc)))
            records.extend(Recording(path.name, Status.LINK, folder=path) for path in result.needs_link)
            records.extend(Recording(path.name, Status.PROBLEM, problem=str(exc), folder=path)
                           for path, exc in result.errors.items())
            names = {r.name for r in records}
            for digest, upload in sorted(state.uploads.items(), key=lambda entry: entry[1].index, reverse=True):
                if digest in seen:
                    continue
                # The playlist is the last upload step. Uploads from before custom thumbnails have an entry
                # there without a thumbnail, and nothing is left to do for them.
                source = state.flights[digest].source
                name = f"{source} · #{upload.index}" if source in names else source
                names.add(name)
                records.append(Recording(name, Status.PUBLISHED if upload.playlist_item_id else Status.PROBLEM,
                                         digest=digest, upload=upload, source_name=source, selected=False,
                                         stored=stored_source(cfg, source),
                                         saved_render=state.flights[digest].render,
                                         problem="Source missing. Restore it to resume."))
            self._media_cache, self._image_cache = cache, images
            return records, result.notes, scan_clips(cfg)

        def apply_config(cfg, state):
            if revision != self._revision:
                return
            old = self.cfg
            if old:
                if any(getattr(cfg, name) != getattr(old, name) for name in (
                    "playlist_id", "title_template", "description_template", "tracklist_line", "chapters_heading",
                )):
                    self._preview_error = None
                    for record in self.recordings:
                        record.drop_preview()
                if (cfg.videos_dir, cfg.done_dir, cfg.archive_dir) != (old.videos_dir, old.done_dir, old.archive_dir):
                    self._card_revision += 1
                    self._next_poll = 0
                if cfg.videos_dir != old.videos_dir and self.armed:
                    self._fail_armed("The videos folder changed.")
            if old is None or self.erase == old.import_erase:
                self.erase = cfg.import_erase
            self.cfg, self.state, self.config_error = cfg, state, ""
            if old is None:
                self.account()

        def finished(result, error):
            if revision != self._revision:
                return
            self._loaded = revision
            if error:
                self.config_error = error_text(error)
                return
            records, notes, clips = result
            previous = {r.name: r for r in self.recordings}
            for i, record in enumerate(records):
                old = previous.get(record.name)
                if old and old.status in (Status.RENDERING, Status.PUBLISHING):
                    records[i] = old
                elif old and old.digest and old.digest == record.digest:
                    # Preserve the selected recording and draft when the disk
                    # reload lands while a confirmation dialog is open.
                    if old.saved_render != record.saved_render:
                        old.drop_preview()
                        old.thumbnail_index = None
                    old.source, old.stored, old.clip = record.source, record.stored, record.clip
                    old.saved_render, old.upload = record.saved_render, record.upload
                    # The preview worker may have a newer JPEG than the scan.
                    if self._previewing is not old and not old.preview:
                        old.image = record.image
                    if not (old.status == Status.QUEUED and record.status in (Status.READY, Status.RENDERED)
                            or old.status == Status.FAILED and record.status == Status.READY):
                        old.status = record.status
                    records[i] = old
            records.extend(r for r in self.active_recordings if not any(current.name == r.name for current in records))
            self.recordings = records
            self.desk.apply(clips)
            for note in notes:
                self.add_event(note)
            waiting = [r for r in records if r.status == Status.READY and r.source.folder in self._auto_folders]
            self._auto_folders.difference_update(r.source.folder for r in waiting)
            self.start_render(waiting)

        self._submit("reload", work, finished)

    @property
    def running(self):
        return self.importing or bool(self.working.keys() - {
            "poll", "card", "probe", "reload", "preview", "account", "picture", "plans", "clip-preview",
            *SYNC_WORKERS.values(),
        })

    @property
    def settled(self):
        return not self.working

    @property
    def erasing(self):
        with self._erase_lock:
            return self._erase_started

    def stop_import(self):
        job, armed = self.import_job, self.armed
        with self._erase_lock:
            if self._erase_started:
                return False
            if job and not job.done:
                job.cancelled.set()
        if armed:
            job.done, job.result = True, "Import cancelled."
            if job.automatic:
                self.stop_flow()
        return True

    def stop_render(self, *, clear_queue=False):
        if record := self.active(Status.RENDERING):
            record.render.cancelled.set()
        if clear_queue:
            self._render_queue.clear()
            for r in self.recordings:
                if r.status == Status.QUEUED:
                    r.status, r.selected = Status.READY, True

    def request_shutdown(self):
        if not self.stop_import():
            return False
        self.stopping = True
        for lane in self.lanes.values():
            lane.cancelled.set()
        self.stop_render(clear_queue=True)
        self.stop_publish()
        self.desk.stop()
        self.desk.stop_publish()
        return True

    def close(self):
        self.request_shutdown()
        self.stopping = True
        self._threads.shutdown(cancel_futures=True)
        if self.staging is not None:
            try:
                shutil.rmtree(self.staging)
            except FileNotFoundError:
                pass
            except OSError as exc:
                self.add_event(f"Cannot remove the staging folder: {exc}")
            self.staging = None

    @property
    def importing(self):
        return self.import_job is not None and not self.import_job.done

    @property
    def armed(self):
        """The import is confirmed and waits for its copies."""
        return self.importing and not self.committing

    @property
    def drone_ready(self):
        """The flash summary is current and no erase is pending."""
        return self.drone.lamp in ("ready", "safe")

    def connected(self, device):
        return bool(self.card_root if device == ImportDevice.CARD else self.port)

    @property
    def committing(self):
        return "import" in self.working

    def _poll(self):
        cfg, mounted, mount = self.cfg, self.card_root, self._card_mount
        mount_only = self.committing or bool(self.working.keys() & {"sync-card", "eject"})

        def work():
            ports = msp.stm32_ports()
            if mount_only:
                present = mounted is not None and _mount_stamp(mounted) == mount
                return ports, mounted if present else None, mount if present else None, None, ""
            try:
                root, paths = importer.find_dvr_videos(cfg)
                return ports, root, _mount_stamp(root), [(path, importer.file_stamp(path)) for path in paths], ""
            except importer.NoCardError:
                return ports, None, None, [], ""
            except FpvError as exc:
                return ports, None, None, [], str(exc)
            except OSError:
                return ports, None, None, [], "The DVR card was disconnected."

        def finished(result, error):
            if error or self.stopping:
                return
            ports, root, stamp, stamps, detail = result
            port = self.port if self.port in ports else next(iter(ports), None)
            if port != self.port:
                lane = self.lanes[ImportDevice.DRONE]
                self._lost_device(ImportDevice.DRONE)
                lane.stopped = False
                self.port, self.flash, self.flash_total = port, 0, 0
                self._probe_after = 0
                self.drone = Device(detail="Checking blackbox" if port else "Plug in USB",
                                    lamp="attention" if port else "absent")
            if port and self.clock() >= self._probe_after and not self.committing and "sync-drone" not in self.working:
                self._probe(port)
            if self._card_mount != mount:  # an eject or worker detected removal while polling
                return
            if (root, stamp) != (self.card_root, self._card_mount):
                if self.card_root is not None:
                    self._remove_card(ejected=root is None and self.card.lamp == "safe")
                if root is not None and stamp is not None and not self.committing and "eject" not in self.working:
                    if self._card_epoch:
                        self.add_event("SD card mounted again. Syncing its clips again.")
                    self._card_epoch += 1
                    self._drop_clips()
                    self.clips = []
                    self.lanes[ImportDevice.CARD].stopped = False
                    self.lanes[ImportDevice.CARD].phase = Phase.WAITING
                    self.card_root, self._card_mount = root, stamp
                    self.card = Device("DVR", "Reading clips", "ready")
            if self.card_root is None and self.card.lamp != "safe":
                self.card.detail = detail or "Insert the DVR card"
            if self.card_root is not None and stamps is not None and not self.committing:
                self._read_card(root, stamps)

        self._submit("poll", work, finished)

    def _remove_card(self, *, ejected=False):
        self._lost_device(ImportDevice.CARD)
        self.card_root = self._card_mount = self._card_scan = None
        self.card = Device(detail="Ejected" if ejected else "Insert the DVR card", lamp="safe" if ejected else "absent")

    def _lost_device(self, device):
        lane = self.lanes[device]
        lane.cancelled.set()
        lane.error = ""
        self._fail_waiting(device, "disconnected before its data was verified.")

    def _read_card(self, root, stamps):
        cfg, revision = self.cfg, self._card_revision
        epoch = self._card_epoch
        scan = root, revision, stamps
        if scan == self._card_scan:
            return
        self._card_scan = None  # never import against stale clip metadata if the new scan fails

        def work():
            index = importer.imported_video_index(cfg) if stamps else {}
            ffprobe = _ffprobe(cfg)
            cache, clips = {}, []
            for path, stamp in stamps:
                size = stamp[2]
                seconds = self._card_cache[stamp] if stamp in self._card_cache else _duration(ffprobe, path)
                cache[stamp] = seconds
                saved = importer.already_imported(cfg, path, index=index)
                clips.append(Clip(path, size, seconds, saved, not saved, stamp))
            self._card_cache = cache
            return clips

        def finished(clips, error):
            if (error or self.committing or root != self.card_root or epoch != self._card_epoch
                    or revision != self._card_revision):
                return
            selected = {(c.path, c.size, c.imported): c.selected for c in self.clips}
            for c in clips:
                c.selected = selected.get((c.path, c.size, c.imported), c.selected)
            current = dict(stamps)
            if any(not c.imported and self._known_stamps.get(c.path) != current[c.path] for c in clips):
                if self.drone_ready and (self._consumed_flash is not None or not self.flash):
                    self._probe_after = self._next_poll = 0
                self._consumed_flash = None
            self._known_stamps = current
            for path, staged in tuple(self.staged_clips.items()):
                if current.get(path) != staged.source_stamp:
                    self._drop_clips((path,))
            self.clips = clips
            self._card_scan = scan

        self._submit("card", work, finished)

    def _probe(self, port):
        def work():
            # The same lock covers opening the serial port for the whole import.
            with self._port_lock:
                return importer.probe_drone(port)

        def finished(result, error):
            if self.port != port:
                return
            if error:
                self.drone.lamp = "attention"
                busy = isinstance(error, msp.PortBusy)
                self.drone.short_detail = "Port in use" if busy else ""
                self.drone.detail = "Port in use. Close Betaflight Configurator." if busy else str(error)
                self._probe_after = self.clock() + PORT_RETRY_SECONDS
            else:
                self.drone.short_detail = ""
                self.drone.identity, flash = result
                self.flash, self.flash_total = flash.used if flash.supported else 0, flash.total
                ready = not flash.busy
                self.drone.lamp, self.drone.detail = ("ready", "") if ready else ("attention", "Blackbox flash is busy.")
                # Leave the port alone once it is read, so that Betaflight Configurator can use it.
                self._probe_after = float("inf") if ready else self.clock() + PORT_RETRY_SECONDS
                if ready and self.flash != self._probe_used:
                    if self.staged_flash is not None and self.staged_flash.size != self.flash:
                        self._drop_flash()
                    self._probe_used = self.flash
                    self._consumed_flash = None
                    self.lanes[ImportDevice.DRONE].error = ""

        self._submit("probe", work, finished)

    def _drop_clips(self, paths=None):
        for path in tuple(self.staged_clips) if paths is None else paths:
            self.staged_clips.pop(path).path.unlink(missing_ok=True)

    def _drop_flash(self):
        if self.staged_flash is not None:
            self.staged_flash.path.unlink(missing_ok=True)
            self.staged_flash = None

    def _staging_ready(self, devices):
        """Use the cache in the current videos folder. Report a failure on the devices that need it."""
        target = self.cfg.videos_dir / importer.STAGING_NAME
        if self.staging == target:
            return True
        try:
            if self.staging is not None:
                for lane in self.lanes.values():
                    lane.cancelled.set()
                if any(map(self.syncing, ImportDevice)):
                    return False  # a worker may still write to the old cache, so try again on the next tick
                shutil.rmtree(self.staging)
                self.staging = None
                self.staged_clips.clear()
                self.staged_flash = None
                self.lanes = {device: Lane(device) for device in ImportDevice}
            self.staging = importer.reset_staging(self.cfg)
        except (OSError, FpvError) as exc:
            for device in devices:
                if not self.lanes[device].error:
                    self._sync_error(device, f"Cannot prepare the staging folder: {exc}")
            return False
        return True

    @property
    def card_loaded(self):
        return bool(self._card_scan and self._card_scan[:2] == (self.card_root, self._card_revision))

    @property
    def card_wanted(self):
        if self.armed:
            return self.import_job.plan.clips
        return tuple(c for c in self.clips if c.selected or (self.auto and not c.imported))

    def syncing(self, device):
        return SYNC_WORKERS[device] in self.working

    def _sync_available(self, device):
        lane = self.lanes[device]
        return self.connected(device) and not lane.stopped and not lane.error and not self.stopping

    def sync_action(self, device):
        lane = self.lanes[device]
        if not self.connected(device) or self.stopping or (device == ImportDevice.CARD and "eject" in self.working):
            return ""
        if self.syncing(device):
            return "" if lane.cancelled.is_set() else "pause"
        if lane.stopped:
            return "resume"
        if lane.error:
            return "retry"
        return ""

    def stop_sync(self, device):
        if self.sync_action(device) != "pause":
            return
        lane = self.lanes[device]
        lane.stopped = True
        lane.cancelled.set()
        self._fail_waiting(device, "sync was paused.")

    def resume_sync(self, device):
        if self.sync_action(device) in ("resume", "retry"):
            lane = self.lanes[device]
            lane.stopped, lane.error = False, ""
            lane.phase, lane.clip = Phase.WAITING, None

    def _advance_sync(self):
        if not self.cfg or self.config_error:
            return
        if self.staging is not None and self.staging.parent != self.cfg.videos_dir:
            if self.committing or not self._staging_ready(ImportDevice):
                return
        pending = []
        if (self._sync_available(ImportDevice.CARD) and self.card_loaded and not self.committing
                and self.clock() >= self._card_after
                and not self.working.keys() & {"poll", "card", "eject", "sync-card"}):
            if clip := next((c for c in self.card_wanted if not self._clip_staged(c)), None):
                pending.append((ImportDevice.CARD, clip))
        if (self._sync_available(ImportDevice.DRONE) and self.drone_ready
                and self.flash and self.flash != self._consumed_flash and self.staged_flash is None
                and not self.working.keys() & {"sync-drone", "probe"}
                and not (self.committing and self.import_job.plan.erase_flash)):
            pending.append((ImportDevice.DRONE, None))
        if pending and self._staging_ready([device for device, _ in pending]):
            for device, clip in pending:
                self._sync(device, clip)

    def _sync(self, device, clip):
        lane = self.lanes[device]
        lane.phase, lane.meter, lane.cancelled = Phase.COPYING, Meter(total=clip.size if clip else self.flash), Event()
        cancelled = lane.cancelled
        lane.clip = clip.path if clip else None
        folder, root, mount, port = self.staging, self.card_root, self._card_mount, self.port
        epoch = self._card_epoch
        progress = self._progress(lane.meter.update)

        def check():
            if cancelled.is_set():
                raise Stopped("Sync paused.")

        def status(_, phase):
            if phase in (Phase.COPYING, Phase.VERIFYING):
                self._events.put((setattr, (lane, "phase", phase)))

        def work():
            try:
                if clip:
                    staged = importer.sync_clip(clip.path, folder, progress=progress, check_cancelled=check, status=status)
                else:
                    with self._port_lock:
                        staged = importer.sync_flash(port, folder, out=self._out, progress=progress,
                                                     check_cancelled=check, status=status)
                return staged, "", False
            except importer.SourceChanged:
                return None, "", _mount_stamp(root) != mount
            except Exception as exc:
                if cancelled.is_set():
                    return None, "", False
                try:
                    removed = _mount_stamp(root) != mount if clip else port not in msp.stm32_ports()
                except OSError:
                    removed = False
                return None, "" if removed else error_text(exc), removed

        def finished(result, error):
            staged, failure, removed = result if result is not None else (None, error_text(error), False)
            if self.lanes[device] is not lane or self.stopping or (clip and epoch != self._card_epoch):
                if staged and folder == self.staging:
                    staged.path.unlink(missing_ok=True)
                return
            if removed:
                if clip and root == self.card_root:
                    self._remove_card()
                elif not clip and port == self.port:
                    self._lost_device(device)
                    self.port, self.flash, self.flash_total = None, 0, 0
                    self.drone = Device(detail="Plug in USB")
                self._next_poll = 0
            if staged and clip and clip.stamp != staged.source_stamp:
                staged.path.unlink(missing_ok=True)
                staged = None
            if clip and not (staged or failure or removed or cancelled.is_set()):
                # Read the card again before the next attempt. The new stamp also fails an armed import.
                self.add_event(f"{clip.name} is still being written. Waiting to sync it again.")
                self._card_after = self.clock() + SETTLE_SECONDS
                self._card_scan = None
            if staged is not None:
                lane.clip = None
                self.add_event(f"{SYNC_NAMES[device]} sync: {clip.name if clip else 'blackbox logs'} verified.")
                if clip:
                    self.staged_clips[clip.path] = staged
                else:
                    self.staged_flash = staged
                    if staged.size != self._probe_used:
                        self.flash = self._probe_used = staged.size
                lane.phase = Phase.VERIFIED
            elif failure and not cancelled.is_set():
                self._sync_error(device, failure)
            elif not lane.stopped:
                lane.phase, lane.clip = Phase.WAITING, None

        self._submit(SYNC_WORKERS[device], work, finished)

    def _sync_error(self, device, message):
        self.lanes[device].error = message
        name = SYNC_NAMES[device]
        self.add_event(f"{name} sync: {message}")
        if not self._fail_waiting(device, f"sync failed: {message}") and self.auto and self.auto_job is None:
            self.stop_flow(f"{name} sync failed: {message}")

    def _out(self, message):
        self._events.put((self.add_event, (message,)))

    def _clip_staged(self, clip):
        staged = self.staged_clips.get(clip.path)
        return staged is not None and staged.source_stamp == clip.stamp

    def clip_status(self, clip):
        if self._clip_staged(clip):
            return "COPIED"
        if self.syncing(ImportDevice.CARD) and self.lanes[ImportDevice.CARD].clip == clip.path:
            return "COPYING"
        return "IMPORTED" if clip.imported else "NEW"

    @property
    def card_meter(self):
        lane = self.lanes[ImportDevice.CARD]
        wanted = self.card_wanted
        copies = [c for c in wanted if self._clip_staged(c)]
        partial = lane.meter.amount if any(c.path == lane.clip for c in wanted) else 0
        return Meter(sum(c.size for c in copies) + partial, sum(c.size for c in wanted), lane.meter.rate), len(copies), len(wanted)

    def _plan(self, *, automatic=False):
        """Snapshot clip metadata so later edits cannot change a shown or armed plan."""
        wanted = tuple(c for c in self.clips if c.selected or (automatic and not c.imported))
        card_sync = self.card_loaded and self._sync_available(ImportDevice.CARD) and "eject" not in self.working
        clips = tuple(replace(c) for c in wanted if self._clip_staged(c) or card_sync)
        waiting = self.flash and self._sync_available(ImportDevice.DRONE) and self.drone_ready
        size = self.staged_flash.size if self.staged_flash else self.flash if waiting else 0
        port = self.port if size and size == self.flash and self.drone_ready else None
        erase = automatic or self.erase
        selected = {c.path for c in clips}
        skipped = [c.path for c in self.clips if c.path not in selected]
        imported = {c.path for c in self.clips if c.imported}
        erase_flash = bool(erase and port and importer.may_erase_flash(selected, skipped, imported.__contains__))
        return ImportPlan(self.card_root, clips, port, bool(erase and self.card_root), erase_flash, size,
                          self._card_epoch)

    @property
    def plan(self):
        return self._plan()

    @property
    def can_import(self):
        return bool(self.cfg and not self.config_error and self.plan.clips and not self.importing
                    and not self.stopping and "eject" not in self.working
                    and (self.staging is None or self.staging.parent == self.cfg.videos_dir))

    def start_import(self, shown: ImportPlan | None = None, *, automatic=False):
        plan = self._plan(automatic=automatic)
        if automatic:
            if (self.auto_wait or self.importing or not self.auto or len(plan.clips) != 1
                    or not plan.erase or not plan.erase_flash or not plan.flash_size):
                return False
        elif not self.can_import or (shown is not None and shown != plan):
            return False
        self.import_job = ImportJob(plan, automatic or self.auto_render, automatic)
        if plan.flash_size:
            self._consumed_flash = None
        self.flow_error = ""
        self.add_event("Import confirmed.")
        self._advance_import()
        return True

    def _awaiting(self, plan, device):
        if device == ImportDevice.CARD:
            return any(not self._clip_staged(c) for c in plan.clips)
        return bool(plan.flash_size and (self.staged_flash is None or self.staged_flash.size != plan.flash_size))

    def _fail_waiting(self, device, reason):
        """Fail an armed import that still needs data from this device."""
        waiting = self.armed and self._awaiting(self.import_job.plan, device)
        if waiting:
            self._fail_armed(f"{SYNC_NAMES[device]} {reason}")
        return waiting

    def _fail_armed(self, message):
        job = self.import_job
        job.done, job.error = True, f"Import cancelled. {message} Nothing was imported or erased."
        self.add_event(job.error)

    def _advance_import(self):
        """Wait for the frozen selection, reducing erase authority if a device leaves."""
        if not self.armed:
            return
        job, plan = self.import_job, self.import_job.plan
        if plan.card_epoch != self._card_epoch:
            self._fail_armed("The SD card changed.")
            return
        if plan.flash_size and plan.flash_size != self._probe_used:
            self._fail_armed("The blackbox flash changed.")
            return
        if job.automatic and (self.card_root != plan.card or self.port != plan.port):
            self._fail_armed("Auto requires both devices to stay connected.")
            return
        for device in ImportDevice:
            if self._awaiting(plan, device):
                if not self._sync_available(device):
                    self._fail_armed(f"{SYNC_NAMES[device]} sync is unavailable.")
                elif device == ImportDevice.CARD and self.card_loaded and any(
                        self._known_stamps.get(c.path) != c.stamp for c in plan.clips):
                    self._fail_armed("A selected SD card clip changed.")
                return
        if "picture" in self.working:
            return  # Windows cannot move a copy that ffmpeg is reading
        erase_card = plan.erase and plan.card == self.card_root
        erase_flash = plan.erase_flash and plan.port == self.port
        if ((erase_card or erase_flash) and "poll" in self.working
                or erase_card and self.working.keys() & {"sync-card", "card"}
                or erase_flash and self.working.keys() & {"sync-drone", "probe"}):
            return
        self._commit(job, plan.card if erase_card else None, plan.port if erase_flash else None)

    def _commit(self, job, card, port):
        cfg, plan = self.cfg, job.plan
        clips = [self.staged_clips[c.path] for c in plan.clips]
        dump = self.staged_flash if plan.flash_size else None
        deleted = set()
        flash_empty = False

        def check():
            if job.cancelled.is_set():
                raise Stopped("Import cancelled.")

        def status(device, phase):
            if phase == Phase.ERASING:
                with self._erase_lock:
                    check()
                    self._erase_started = True
            self._events.put((self._import_status, (job, device, phase)))

        def event(update):
            nonlocal flash_empty
            if isinstance(update, importer.ClipDeleted):
                deleted.add(update.path)
            else:
                flash_empty = True
            self._events.put((self._import_event, (job, update)))

        def work():
            with self._port_lock if port else nullcontext():
                return importer.commit_import(
                    cfg, clips, dump, card=card, port=port, erase=bool(card), erase_flash=bool(port),
                    single_flight=job.automatic, out=self._out, status=status, event=event, check_cancelled=check,
                )

        def finished(result, error):
            with self._erase_lock:
                self._erase_started = False
            job.done, job.error = True, error_text(error)
            if error:
                self._probe_after = 0  # the commit may have failed because the flash changed
            for device, lamp in ((ImportDevice.CARD, self.card), (ImportDevice.DRONE, self.drone)):
                erasing = self.lanes[device].phase == Phase.ERASING
                if lamp.lamp == "busy":
                    # After a failed flash erase, only a new probe can tell that the drone is safe to unplug.
                    lamp.lamp = "attention" if erasing and device == ImportDevice.DRONE else "ready"
                if erasing:
                    self.lanes[device].phase = Phase.WAITING
            committed = {copy.source for copy in clips if result or not copy.path.exists()}
            for source in committed:
                self.staged_clips.pop(source, None)
            for clip in self.clips:
                if clip.path in committed:
                    clip.imported, clip.selected = True, False
            if dump and (result or not dump.path.exists()):
                self.staged_flash = None
                self._consumed_flash = None if flash_empty else dump.size
            if result:
                job.folders = (result.folder,)
                if job.auto_render:
                    self._auto_folders.add(result.folder)
                count = len(clips)
                originals = ("Originals erased" if deleted and (not dump or flash_empty) else
                             "Copied clips erased · Flash kept" if deleted else
                             "Flash erased · Clips kept" if flash_empty else "Originals kept")
                job.result = f"{count} {'clip' if count == 1 else 'clips'} imported · {originals}"
            self.reload(card_changed=True)

        self._submit("import", work, finished)

    def _import_status(self, job, device, phase):
        if device == ImportDevice.CARD:
            lamp, current, expected = self.card, self.card_root, job.plan.card
        else:
            lamp, current, expected = self.drone, self.port, job.plan.port
        if current == expected:
            self.lanes[device].phase = phase
            lamp.lamp = {Phase.SAFE: "safe", Phase.EJECT_REQUIRED: "attention"}.get(phase, "busy")

    def _import_event(self, job, event):
        self.add_event(importer.import_event_message(event))
        if isinstance(event, importer.FlashEmpty) and self.port == job.plan.port:
            self.flash = self._probe_used = 0

    @property
    def devices_in_use(self):
        """The devices that must stay connected: they are being copied, or the confirmed import will erase them."""
        plan = self.import_job.plan if self.importing else None
        released = (Phase.SAFE, Phase.EJECT_REQUIRED)
        erased = {
            ImportDevice.CARD: plan and plan.erase and plan.card == self.card_root,
            ImportDevice.DRONE: plan and plan.erase_flash and plan.port == self.port,
        }
        return [device for device in ImportDevice if self.connected(device) and (
            self.syncing(device) or erased[device]
            and not (self.committing and self.lanes[device].phase in released))]

    def picture(self, path, at):
        """Return a small picture of a video at that second, or None while it is being read and if it cannot be."""
        key = path, at
        if key not in self._pictures and self.cfg and not self.importing and "picture" not in self.working:
            cfg = self.cfg

            def work():
                from .preview import read_picture

                with suppress(FpvError):
                    return read_picture(media.resolve_binaries(cfg)[0], path, at)

            def finished(image, _):
                self._pictures[key] = image
                if len(self._pictures) > PICTURES_KEPT:
                    del self._pictures[next(iter(self._pictures))]  # the oldest

            self._submit("picture", work, finished)
        return self._pictures.get(key)

    def flight_picture(self, record):
        """The thumbnail of a rendered flight, or a picture of its video, even after it moved to done/."""
        if record.image is not None:
            return record.image
        path = record.clip.path if record.clip else self.cfg.done_dir / record.source_name if record.source_name else None
        return self.picture(path, PICTURE_AT * (record.seconds or 0)) if path else None

    def clip_picture(self, clip):
        """A picture of a clip on the card, read from its verified copy to leave the card alone."""
        return self.picture(self.staged_clips[clip.path].path, PICTURE_AT * (clip.seconds or 0)) if self._clip_staged(clip) else None

    @property
    def can_eject(self):
        return (sys.platform == "darwin" and self.card_root is not None and not self.stopping
                and not self.syncing(ImportDevice.CARD) and not self.working.keys() & {"card", "eject"}
                and not (self.importing and self.import_job.plan.card == self.card_root))

    def eject_card(self):
        if not self.can_eject:
            return
        root = self.card_root

        def finished(released, error):
            if released and root == self.card_root:
                self._remove_card(ejected=True)
            elif self.card_root == root:
                self.card.lamp = "attention"
            self._next_poll = 0

        self._submit("eject", partial(importer.release_card, root, self._out), finished)

    def _progress(self, apply):
        last = float("-inf")
        started = self.clock()

        def update(amount, total):
            nonlocal last
            at = self.clock()
            if at - last >= PROGRESS_INTERVAL or amount >= total:
                self._events.put((apply, (amount, total, at, started)))
                last = at

        return update

    def get(self, name):
        return next((r for r in self.recordings if r.name == name), None)

    def imported_record(self, job):
        """Return the first recording of an import."""
        return next((r for r in self.recordings if r.source and r.source.folder in job.folders), None)

    @property
    def active_recordings(self):
        return [r for r in self.recordings if r.status in (Status.RENDERING, Status.PUBLISHING)]

    def active(self, status):
        return next((r for r in self.recordings if r.status == status), None)

    def conflict(self, record):
        return any(other is not None and (
            record.name == other.name or (record.source and other.source
                and (record.digest == other.digest or record.source.output_name == other.source.output_name))
        ) for other in (*self.active_recordings, self._previewing, self._archiving)) or bool(
            self._linking is not None and record.source and record.source.folder == self._linking
        ) or self.desk.busy(record.digest)

    def start_render(self, records):
        for r in records:
            if (self.cfg and not self.config_error and r.source and not self.conflict(r)
                    and r.status in (Status.READY, Status.FAILED, Status.RENDERED)):
                self.flow_error = ""
                r.status, r.selected = Status.QUEUED, False
                self._render_queue.append(r.name)

    def _start_next_render(self):
        if "render" in self.working or not self._render_queue or self._loaded != self._revision:
            return
        record = self.get(self._render_queue.popleft())
        if record is None or record.status != Status.QUEUED:
            return
        if self.conflict(record):
            self._render_queue.append(record.name)
            return
        cfg = replace(self.cfg, overlay_style=PANELS[self.panels_for(record)], trim_idle=self.trim_for(record))
        source = record.source if cfg.overlay_style != "off" else replace(record.source, logs=[])
        job = record.render = Job()
        record.render_frame = None
        replay, record.trace = record.trace, SyncTrace()
        record.status = Status.RENDERING
        job.begin("PREPARE")
        observer = self.observe(job, record)

        def work():
            binaries = media.resolve_binaries(cfg)
            catalog = pipeline.render_tracks(cfg, observer.message)
            state = load_state(cfg.flights_dir)
            if record.digest in state.uploads:
                raise FpvError("An upload already exists for this recording.")
            index = pipeline.next_index(cfg, state, ())
            saved = pipeline.render_source(
                cfg, source, record.digest, state=state, binaries=binaries, tracks=catalog, rng=random.Random(),
                thumbnail_index=index, observer=observer,
            )
            observer.message(f"Rendered video: {pipeline.render_path(cfg, source.output_name)}")
            return saved, index

        def finished(result, error):
            job.done, job.error = True, error_text(error)
            record.render_frame = None
            record.sync_failed = isinstance(error, SyncError)
            if not record.sync_failed and not record.trace.has_sync and replay.has_replay:
                # This render reused the clock of the sync that the earlier trace shows.
                for at, item in record.trace.later:
                    replay.add(item, at)
                record.trace = replay
            record.trace.thin()  # a render that failed during optical flow ends the stage too
            record.status = Status.FAILED if error else Status.RENDERED
            if not error:
                record.saved_render, record.thumbnail_index = result
                record.selected = True
                record.drop_preview()
            self.reload()

        self._submit("render", work, finished)

    def _job_message(self, job, message):
        self.add_event(message)
        if job.step and (result := message.strip()):
            job.step.result = result

    def _sync_item(self, record, item):
        if not record.trace:
            traced = [r for r in self._traced if r is not record and r.trace]
            traced.append(record)
            for old in traced[:-TRACE_LIMIT]:
                old.trace = SyncTrace()
            self._traced = traced[-TRACE_LIMIT:]
        record.trace.add(item, self.clock())

    def can_link(self, record):
        return bool(record and not self.conflict(record) and not self.config_error and "link" not in self.working
                    and (record.status == Status.LINK
                         or (record.sync_failed and record.source and len(record.source.logs) == 1)))

    def crashes(self, record):
        flight = self.state.flights.get(record.digest)
        return flight.crashes if flight else []

    def can_damage(self, record):
        """The crashes need the clock of the flight, so it was synchronized once. Only the osd style shows them."""
        flight = self.state.flights.get(record.digest) if record else None
        return bool(flight and flight.sync and record.source and record.source.logs and not record.upload
                    and record.status in (Status.READY, Status.FAILED, Status.RENDERED)
                    and PANELS[self.panels_for(record)] == "osd"
                    and not self.config_error and not self.conflict(record) and "damage" not in self.working)

    def inspect_damage(self, record):
        """Look for the shocks of a flight, unless its draft is still open."""
        if not self.can_damage(record) or (self.damage and self.damage.name == record.name):
            return
        self.damage, self.damage_error = None, ""
        flight = self.state.flights[record.digest]

        def finished(shocks, error):
            self.damage_error = error_text(error)
            if not error:
                self.damage = DamageDraft.build(record.name, shocks, flight.crashes)

        self._submit("damage", partial(pipeline.flight_shocks, record.source, record.seconds, flight.sync), finished)

    def crash_picture(self, record):
        crash = self.damage and self.damage.current
        return self.picture(record.clip.path, max(0, crash.time - CRASH_LEAD)) if crash else None

    def save_damage(self, record):
        """Save the crashes. The reload then finds that a render without them is out of date."""
        if not self.damage or self.damage.name != record.name or not self.can_damage(record):
            return
        cfg, crashes = self.cfg, self.damage.result

        def finished(_, error):
            self.damage_error = error_text(error)
            if not error:
                self.damage = None
            self.reload()

        self._submit("damage", lambda: load_state(cfg.flights_dir).update(record.digest, crashes=crashes), finished)

    def can_archive(self, record):
        """Unpublished sources and unusable folders can leave the queues. Saved uploads cannot."""
        return bool(record and (record.source or record.folder) and not record.upload and not self.config_error
                    and record.status in (Status.READY, Status.FAILED, Status.RENDERED, Status.LINK, Status.PROBLEM)
                    and not self.conflict(record) and self._archiving is None
                    and (record.folder is None or record.folder != self._linking))

    def archive(self, record):
        if not self.can_archive(record):
            return False
        cfg, item = self.cfg, record.source or record.folder
        self._archiving = record
        if self.links and self.links.folder == record.folder:
            self.links = None  # the link room would point to a moved folder

        def finished(_, error):
            self._archiving = None
            if not error:
                self.add_event(f"{record.name} archived in {cfg.archive_dir}.")
            self.reload(card_changed=error is None)

        return self._submit("archive", partial(pipeline.archive_recording, cfg, item), finished)

    def inspect_links(self, record):
        if not self.can_link(record):
            return
        cfg = self.cfg
        folder = record.source.folder if record.source else record.folder
        if self.links and self.links.folder == folder:
            return
        self.links, self.link_error = None, ""
        self._linking = folder

        def work():
            videos, logs = link.inspect_folder(cfg, folder)
            return Links(folder, [Clip(video.path, 0, video.duration) for video in videos],
                         [Log(log.number, log.power_cycle, log.duration,
                              "—" if log.max_throttle is None else f"{log.max_throttle:.0%}") for log in logs])

        def finished(result, error):
            self._linking = None
            self.links, self.link_error = result, error_text(error)

        self._submit("link", work, finished)

    def accept_links(self):
        if not self.links or "link" in self.working:
            return False
        room, cfg = self.links, self.cfg
        if any(r.source.folder == room.folder for r in self.active_recordings):
            return False
        self._linking = room.folder
        mapping = room.mapping

        def finished(result, error):
            self._linking = None
            self.link_error = error_text(error)
            if not error:
                self.links = None
                if room.folder in self._auto_folders:
                    self._auto_folders.remove(room.folder)
                    self._auto_folders.update(result.folders)
                if self.import_job and room.folder in self.import_job.folders:
                    self.import_job.folders = tuple(result.folders)
                self.add_event(f"Links saved. Complete blackbox dump archived in {result.archive}.")
            self.reload(card_changed=error is None)

        return self._submit("link", partial(link.apply_links, cfg, room.folder, mapping), finished)

    def account(self, *, sign_in=False):
        cfg = self.cfg
        if cfg is None or "account" in self.working or self.active(Status.PUBLISHING) is not None:
            return
        self.youtube.detail = "Signing in in your browser…" if sign_in else "Checking sign-in"

        def work():
            status = "ready" if sign_in else youtube.authorization(cfg)
            if status != "ready":
                return status, "", {}
            client = youtube.connect(cfg, interactive=sign_in)
            return status, client.channel_title(), {
                str(row["id"]): str(row["title"]) for row in client.list_my_playlists()
            }

        def finished(result, error):
            if error:
                self.youtube.lamp, self.youtube.detail = "attention", error_text(error)
            else:
                status, channel, self.playlists = result
                detail = "Signed in" if status == "ready" else status.capitalize()
                self.youtube = Device(channel, detail, "ready" if channel else "attention")
                if sign_in:
                    self._preview_error = None
            if sign_in:
                self.reload()

        self._submit("account", work, finished)

    @property
    def authorized(self):
        return self.youtube.lamp == "ready"

    @property
    def playlist_label(self):
        playlist = self.cfg.playlist_id if self.cfg else None
        return self.playlists.get(playlist, playlist) if playlist else "Choose a playlist"

    def retry_preview(self, record):
        self._preview_error = None
        self.flow_error = ""
        self.prepare_publish(record)

    def prepare_publish(self, record):
        cfg = self.cfg
        if not (cfg and record and record.status == Status.RENDERED and record.saved_render and self.authorized
                and cfg.playlist_id and record.preview is None) or self.config_error or "settings" in self.working:
            return
        key = (record.name, record.digest, cfg.playlist_id)
        if key == self._preview_error:
            return
        if self.conflict(record) or "preview" in self.working:
            return
        saved, source = record.saved_render, record.source
        image, thumbnail_index = record.image, record.thumbnail_index
        self._previewing = record

        def work():
            state = load_state(cfg.flights_dir)
            client = youtube.connect(cfg, interactive=False)
            preview = pipeline.preview_with_thumbnail(
                cfg, source, saved, client.playlist_videos(cfg.playlist_id), state,
                thumbnail_index=thumbnail_index if image is not None else None,
            )
            path = pipeline.thumbnail_path(pipeline.render_path(cfg, source.output_name))
            return preview, image if preview.index == thumbnail_index and image is not None else _thumbnail(path, {}, {})

        def finished(result, error):
            self._previewing = None
            current = self.get(record.name)
            if not current or current.digest != record.digest or self.cfg != cfg:
                return
            if error:
                self._preview_error = key
                self._auth_error(error)
            else:
                self._preview_error = None
                current.preview, current.image = result
                current.thumbnail_index = current.preview.index
                if current.review_number == current.preview.index:
                    current.review_number = None
                if current.review_number is not None:
                    self.add_event(f"Flight number changed from {current.review_number} to {current.preview.index}. "
                                   "Review the new preview. Your edits are kept.")

        self._submit("preview", work, finished)

    def preview_failed(self, record):
        return self.cfg and self._preview_error == (record.name, record.digest, self.cfg.playlist_id)

    def _auth_error(self, error):
        if isinstance(error, youtube.AuthorizationNeeded):
            self.youtube.lamp, self.youtube.detail = "attention", str(error)

    def can_publish(self, record):
        return (not self.config_error and "publish" not in self.working and not self.conflict(record)
                and record.status in (Status.RENDERED, Status.RESUME) and self.cfg and self.cfg.playlist_id
                and self.get(record.name) is record and self._loaded == self._revision
                and "settings" not in self.working and "account" not in self.working)

    def start_publish(self, record):
        if not (self.authorized and self.can_publish(record)):
            return
        cfg, source = self.cfg, record.source
        resuming = record.status == Status.RESUME
        preview = record.preview
        if record.status == Status.RENDERED:
            if preview is None:
                return
            preview = replace(preview, title=self.text(record, True), description=self.text(record, False))
        visibility = record.visibility.lower()
        job = record.publish = Job()
        job.begin("PREPARE")
        record.status = Status.PUBLISHING
        observer = self.observe(job)

        def work():
            state = load_state(cfg.flights_dir)
            if resuming and record.digest not in state.uploads:
                raise FpvError("The saved upload is missing from the flight records. Restore it to resume.")
            client = youtube.connect(cfg, interactive=False)
            return pipeline.publish_source(
                cfg, source, record.digest, state=state, client=client,
                privacy=visibility, preview=preview, observer=observer,
            )

        def finished(result, error):
            job.done, job.error = True, error_text(error)
            record.status = Status.RENDERED if error else Status.PUBLISHED
            if error:
                self.stop_flow(job.error)
                self._auth_error(error)
                if isinstance(error, pipeline.StalePublishPreview):
                    record.review_number, record.preview = preview.index, None
                    self.retry_preview(record)
            else:
                record.upload, record.selected = result, False
                self.last_upload = record
                if self.batch and self.batch[0] is record:
                    self.batch.popleft()
                    if self.batch:
                        self.batch[0].drop_preview()
                    elif self.auto_job:
                        self.auto_job = None
                        self._probe_after = 0
            self.reload(card_changed=True)

        self._submit("publish", work, finished)

    def stop_publish(self):
        self.stop_flow()
        if record := self.active(Status.PUBLISHING):
            record.publish.cancelled.set()

    @property
    def templates(self):
        return Templates(self.cfg.title_template, self.cfg.description_template)

    def text(self, record, title, templates=None):
        if templates is None:
            if record.upload:
                return record.upload.title if title else ""
            field = "title" if title else "description"
            edited = getattr(record, field)
            return edited if edited is not None else getattr(record.preview, field, "")
        cfg = replace(self.cfg, title_template=templates.title, description_template=templates.description)
        number = record.number or pipeline.next_index(cfg, self.state, [])
        saved = record.saved_render
        if title:
            return render_title(cfg, number)
        return render_description(cfg, number, saved.tracks if saved else [], saved.chapters if saved else "",
                                  record.preview.flight_seconds if record.preview else None)

    def panels_for(self, record=None):
        default = record.saved_render.settings["overlay_style"] if record and record.saved_render else self.cfg.overlay_style
        return (record and record.panels) or next((label for label, style in PANELS.items() if style == default), "OSD")

    def trim_for(self, record=None):
        if record and record.trim is not None:
            return record.trim
        return record.saved_render.settings["trim_idle"] if record and record.saved_render else self.cfg.trim_idle

    def change_config(self, **changes):
        if self.cfg and not self.config_error:
            self._settings.update({k: v for k, v in changes.items() if getattr(self.cfg, k) != v})
            self._save_settings()

    def _save_settings(self):
        if not self._settings or "settings" in self.working or self.stopping:
            return
        changes, self._settings = self._settings, {}

        def finished(_, error):
            if not error:
                self.add_event("Settings saved.")
            self.reload()

        self._submit("settings", partial(update_config, self.config_path, changes), finished)

    def add_music(self):
        cfg = self.cfg
        if not cfg or self.config_error:
            return

        def work():
            return tracks.sync_tracks(cfg, media.resolve_ffprobe(cfg))

        def finished(added, error):
            if not error:
                self.add_event(f"Added {len(added)} music track(s)." if added else "Music library is up to date.")
            self.reload()

        self._submit("music", work, finished)

    def observe(self, job, traced=None):
        """Follow a job. `traced` shows its scenes."""
        return StationObserver(self, job, traced)

    def open(self, target):
        def work():
            if not webbrowser.open(target):
                raise FpvError(f"Cannot open {target}.")

        self._submit("open", work, lambda *_: None)


class StationObserver(JobObserver):
    """Send updates in stage order, leaving all job state on the UI thread."""

    PREVIEW_INTERVAL = 0.5  # seconds between live preview samples

    def __init__(self, station, job, record=None):
        self.station, self.job, self.record = station, job, record
        self.wants_sync = record is not None
        self._preview_at = float("-inf")
        self._sampler = None

    def preview(self, ffmpeg, source, seconds, frames=None):
        """Sample on a side thread, at most one at a time, so that the render never waits for the picture."""
        if self.record is None:
            return
        now = self.station.clock()
        if now < self._preview_at or (self._sampler and self._sampler.is_alive()):
            return
        self._preview_at = now + self.PREVIEW_INTERVAL
        with suppress(Exception):  # The preview is optional. It must not fail the render.
            from . import preview as live

            seconds, output, telemetry = live.snapshot(frames, seconds)

            def sample():
                frame = live.PreviewFrame(live.read_picture(ffmpeg, source, seconds), seconds, output, telemetry)
                self.station._events.put((self._show_preview, (frame,)))

            self._sampler = Thread(target=sample, name="render-preview", daemon=True)
            self._sampler.start()

    def _show_preview(self, frame):
        # A sample can arrive after its render ended or after another one started.
        if self.record.render is self.job and not self.job.done and not self.job.cancelled.is_set():
            self.record.render_frame = frame

    def sync(self, item):
        self.station._events.put((self.station._sync_item, (self.record, item)))

    def stage(self, name):
        self.station._events.put((self.job.begin, (name,)))
        self.progress = self.station._progress(self._update)

    def _update(self, *args):
        self.job.step.meter.update(*args)

    def message(self, text):
        self.station._events.put((self.station._job_message, (self.job, text)))

    def check(self):
        if self.job.cancelled.is_set():
            raise Stopped("Stopped.")
