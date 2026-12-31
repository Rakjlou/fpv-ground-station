"""Capture the review screens from an in-memory station."""

import argparse
import asyncio
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from fpv_ground_station.config import Config
from fpv_ground_station.console import JobObserver
from fpv_ground_station.flightdata import OSD_VOLTAGE_TAU_S, Flight, ema
from fpv_ground_station.highlights import Event, Moment
from fpv_ground_station.importer import Device as ImportDevice, Phase, StagedFile
from fpv_ground_station.osd_voltage import VOLTAGE_LATENCY_S, draw_text
from fpv_ground_station.pipeline import PublishPreview
from fpv_ground_station.plans import CompilationPlan, FlightPlan, PlannedCut
from fpv_ground_station.sources import Source
from fpv_ground_station.state import RenderTrack, SavedRender, Upload
from fpv_ground_station.sync import MS_PER_SECOND, SAMPLE_SIZE, TRACKED_BAND, ClockModel, synchronize
from fpv_ground_station.sync_trace import (CompilationTrace, ElectedFlight, FlowSample, FrameTimes, HighlightTrace, LogProgress,
                                            VoltageCrop, VoltageSample, VoltageTrace)
from fpv_ground_station.trim import Timeline
from fpv_ground_station.tui import GroundStationApp
from fpv_ground_station.tui.desk import Scan
from fpv_ground_station.tui.figures import scene_seconds
from fpv_ground_station.tui.model import Clip, Device, Job, Links, Log, Recording, Status
from fpv_ground_station.tui.preview import PreviewFrame, Telemetry
from fpv_ground_station.tui.station import Station

DOCS = Path(__file__).resolve().parents[1] / "docs"
EXAMPLE = Path("FPV library")
DEMO_FPS = 30


def demo_flight(start, duration, clock, rng):
    t = clock.to_fc(start) + np.arange(0, duration * (1 + clock.drift), 1 / 800)
    kernel = np.hanning(161)
    gyro = np.stack([np.convolve(rng.normal(size=len(t)), kernel / kernel.sum(), "same")
                     for _ in range(3)], 1) * 2000
    return Flight(t, gyro, *[None] * 9)


class Collect(JobObserver):
    wants_sync = True

    def __init__(self):
        self.items = []
        self.sync = self.items.append

    def message(self, text):
        pass


def synthetic_trace():
    """Run the real sync on an invented arming whose image motion follows its gyro."""
    rng = np.random.default_rng(7)
    clock = ClockModel(0, 22.4)
    flight = demo_flight(-2.4, 90, clock, rng)
    observer = Collect()
    synchronize(demo_flow(flight, clock, 80, rng), [[flight]], observer)
    return observer.items


def demo_flow(flight, clock, video_end, rng):
    times = np.arange(0, video_end, 1 / DEMO_FPS)
    sampled = clock.to_fc((times[:-1] + times[1:]) / 2)
    mean = np.stack([np.interp(sampled, flight.t, axis, left=0, right=0) for axis in flight.gyro.T], 1)
    motion = -mean[:, ::-1] * np.diff(times)[:, None] * 0.7
    motion += rng.normal(0, 0.15 * np.abs(motion) + 0.3)
    return np.column_stack((times[:-1], times[1:], motion))


def demo_text(volts, rng):
    """Draw a voltage on a gray noise background."""
    image = rng.normal(90, 8, (52, 156)).astype(np.uint8)
    draw_text(image, f"{volts:.2f}", 6, 6)
    image[15:42, 12:18] = image[15:42, 26:32] = 240  # the sides are thicker than the stencil
    return image


def voltage_trace():
    """Run the real sync on an invented flight with a voltage on its pictures."""
    rng = np.random.default_rng(7)
    duration, clock = 150, ClockModel(.0015, 22.4)
    flight = demo_flight(4, duration, clock, rng)
    steps = np.repeat(rng.uniform(-.25, .1, duration), 800)[:len(flight.t)]
    volts = np.linspace(4.0, 3.55, len(flight.t)) + np.pad(steps, (0, len(flight.t) - len(steps)))
    flight = replace(flight, osd_volts=ema(volts, flight.t, OSD_VOLTAGE_TAU_S))
    times = np.arange(0, duration + 10, 1 / DEMO_FPS)
    fc = clock.to_fc(times) - VOLTAGE_LATENCY_S
    readable = (fc > flight.start) & (fc < flight.end) & (rng.random(len(times)) < .6)
    read = np.floor(np.interp(fc[readable], flight.t, flight.osd_volts) * 100) / 100
    examples = np.linspace(0, len(read) - 1, 60).astype(int)
    crops = tuple(VoltageCrop(times[readable][i], read[i], demo_text(read[i], rng)) for i in examples)
    box = (.03, .89, .23, .96)
    view = VoltageSample(box, crops, times[readable], read, ((.6, .2), (.1, .5), (.7, .8)))
    observer = Collect()
    with Image.open(DOCS / "overlay.jpg") as source:
        picture = np.asarray(source.crop((160, 0, 1120, 720)).convert("L").resize(SAMPLE_SIZE))
    none = np.empty((0, 2), np.float32)
    observer.sync(FlowSample(picture, none, none, np.empty(0, bool), TRACKED_BAND, 0., 0., 0., 0.,
                             np.empty(0), np.empty((3, 0)), view))
    synchronize(demo_flow(flight, clock, duration + 10, rng), [[flight]], observer, voltage=view)
    return observer.items


def demo_search():
    """An invented flight along a rising and falling loop, and its two shorts."""
    rate, seconds = 10, 180
    t = np.arange(0, seconds, 1 / rate)
    events = tuple(Event(kind, start, end, 1.0) for kind, start, end in (
        ("low_fast", 8, 15), ("orbit", 20, 27), ("dive", 38, 44), ("trick", 47, 49), ("gap", 52, 53), ("slalom", 80, 90),
        ("dive", 104, 111), ("trick", 114, 117), ("low_fast", 120, 130), ("gap", 133, 134)))
    interest = 1 + np.sin(t / 5) ** 2 + 4 * sum(np.exp(-((t - (e.start + e.end) / 2) / 4) ** 2) for e in events)
    shorts = tuple(PlannedCut.build("0" * 64, start, end, "dive", score, [e for e in events if start <= e.start < end])
                   for start, end, score in ((35, 58, 3.6), (100, 138, 5.2)))
    yaw = t / 4
    rotation = np.zeros((len(t), 3, 3))
    rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(yaw)
    rotation[:, 0, 1], rotation[:, 1, 0] = -np.sin(yaw), np.sin(yaw)
    rotation[:, 2, 2] = 1
    offset = np.stack((np.cos(yaw), np.sin(yaw), np.sin(t / 3)), 1) * .5
    centre = np.stack((t / 3, np.sin(t / 9), np.zeros(len(t))), 1)
    return HighlightTrace(seconds, rate, interest, events, (), shorts, 3.0, rotation, offset, centre)


class ScreenshotStation(Station):
    """Fill the same view data as a live station without starting any workers."""

    def __init__(self):
        super().__init__(EXAMPLE / "settings.yaml")
        self.cfg = Config(videos_dir=EXAMPLE / "Clips", output_dir=EXAMPLE / "Renders",
                          done_dir=EXAMPLE / "Archive", tracks_dir=EXAMPLE / "Music", playlist_id="flights")
        self._loaded = self._revision
        self.drone = Device("BTFL 4.5.2", lamp="ready")
        self.card = Device("DVR", lamp="ready")
        self.youtube = Device("Air75 Pilot", "Signed in", "ready")
        self.port, self.card_root = "COM4", Path("DVR")
        self._card_scan = self.card_root, self._card_revision, []
        self.flash, self.flash_total = 12_200_000, 16_000_000
        self.playlists = {"flights": "FPV flights", "practice": "Practice packs"}
        self.clips = [Clip(self.card_root / name, size, seconds, imported, not imported)
                      for name, size, seconds, imported in (
                          ("PICT0007.AVI", 568_000_000, 412, False),
                          ("PICT0008.AVI", 356_000_000, 244, False),
                          ("PICT0006.AVI", 976_000_000, 720, True),
                      )]

        self.recordings = self.demo_flights()

    def demo_flights(self):
        """Flights at the other steps, to fill the list around the one under review."""
        def flight(stamp, status, seconds, **values):
            folder = self.cfg.videos_dir / f"flight_{stamp}"
            item = None if status == Status.PUBLISHED else Source(folder / "PICT0001.AVI", folder, [folder / "blackbox.bbl"])
            return Recording(f"{folder.name}/PICT0001.AVI", status, Clip(folder / "PICT0001.AVI", 356_000_000, seconds),
                             item, **values)

        def uploaded(number, day, privacy="public"):
            return Upload(number, f"Air75II - Flight #{number}", f"demo{number}", "entry", [], f"2026-12-{day}T18:00:00",
                          privacy=privacy)

        failed = Job()
        for phase, result in (("DECODE LOGS", "4 flight(s), 120 s armed"), ("FRAME TIMES", "11,130 frames"),
                              ("OPTICAL FLOW", ""), ("SYNC LOCK", "")):
            failed.begin(phase)
            failed.step.result = result
        failed.done, failed.error = True, "The video and the blackbox logs do not match."
        return [
            flight("2026-12-23_110512", Status.FAILED, 371, render=failed, sync_failed=True),
            flight("2026-12-24_113320", Status.READY, 190),
            flight("2026-12-22_151204", Status.PUBLISHED, 244, upload=uploaded(89, 22)),
            flight("2026-12-22_143951", Status.PUBLISHED, 412, upload=uploaded(88, 22)),
            flight("2026-12-16_130619", Status.PUBLISHED, 290, upload=uploaded(87, 16, "unlisted")),
        ]

    def start(self):
        pass

    def picture(self, path, seconds):
        with Image.open(DOCS / "overlay.jpg") as source:
            return source.crop((160, 0, 1120, 720)).convert("RGB")

    def prepare_publish(self, *args, **kwargs):
        pass

    def show_synced_import(self):
        self.staged_clips = {
            c.path: StagedFile(c.path, c.stamp, EXAMPLE / c.name, (0, 0, c.size, 0), c.size)
            for c in self.clips if not c.imported
        }
        self.staged_flash = StagedFile(None, None, EXAMPLE / "blackbox.bbl", (0, 0, self.flash, 0), self.flash)

    def syncing(self, device):
        return self.lanes[device].phase == Phase.COPYING

    def show_import_progress(self):
        card, drone = self.lanes[ImportDevice.CARD], self.lanes[ImportDevice.DRONE]
        card.phase = drone.phase = Phase.COPYING
        card.clip = self.clips[0].path
        card.meter.update(520_000_000, self.clips[0].size, 25, 0)
        drone.meter.update(4_270_000, self.flash, 48, 0)
        self.add_event("Downloading blackbox logs over USB (about 90 KB/s)")

    def show_links(self):
        folder = self.cfg.videos_dir / "flight_2026-12-24_143959"
        clips = self.clips[:2]
        self.recordings = [*self.demo_flights(), Recording(folder.name, Status.LINK, folder=folder)]
        self.links = Links(folder, clips, [
            Log(1, 1, 32, "68%", {"PICT0007.AVI"}), Log(2, 1, 44, "90%", {"PICT0007.AVI", "PICT0008.AVI"}),
            Log(3, 2, 28, "81%"), Log(4, 2, 55, "100%"),
        ])
        self.add_event("Link the blackbox logs to the videos.")

    def show_scope(self, items, scene=None):
        """Play the scenes, up to the end of the `scene` of that type if given."""
        self.show_render()
        self.recordings[0].render_frame = None
        for item in items:
            self._sync_item(self.recordings[0], item)
        if scene:
            end = self.clock() + scene_seconds(items[-1]) - .01
            self.clock = lambda: end

    def show_prelude(self, name):
        record = self.render_record(Status.RENDERING)
        record.render = Job()
        log_name = record.source.logs[0].name
        record.render.begin("DECODE LOGS")
        count = 10
        self._sync_item(record, LogProgress(0, count, log_name, None, 0))
        rng = np.random.default_rng(7)
        durations = (32, 44, 28, 55) if name == "scope-logs" else ()
        for i, seconds in enumerate(durations, 1):
            flight = demo_flight(0, seconds, ClockModel(0, 0), rng)
            self._sync_item(record, LogProgress(i, count, log_name, flight.gyro[::40].T.astype(np.float32), seconds))
        record.render.step.meter.update(len(durations), count, 1)
        self.add_event(f"  {len(record.source.logs)} blackbox log file(s)")
        if name == "scope-frames":
            record.render.step.result = "10 flight(s), 360 s armed"
            record.render.begin("FRAME TIMES")
            duration = record.clip.seconds
            times = np.arange(0, 278, 1 / DEMO_FPS)
            times = times[~(((74 <= times) & (times < 77)) | ((182 <= times) & (times < 187)))]
            self._sync_item(record, FrameTimes(np.empty(0), duration))
            for batch in np.array_split(times, 4):
                self._sync_item(record, FrameTimes(batch, duration))
            record.render.step.meter.update(round(times[-1] * MS_PER_SECOND), round(duration * MS_PER_SECOND), 1)

    def show_clips(self, compilation=False):
        """A published flight with its shorts, or the compilation of three flights."""
        search = demo_search()
        published = [r for r in self.recordings if r.status == Status.PUBLISHED]
        if compilation:
            published.reverse()  # the oldest first
        cuts = []
        for number, record in enumerate(published):
            record.digest, record.selected = str(number) * 64, False
            folder = self.cfg.done_dir / Path(record.name).parent
            record.stored = Source(folder / "PICT0001.AVI", folder, [folder / "blackbox.bbl"])
            cuts.append(tuple(replace(cut, flight=record.digest) for cut in search.shorts))
        scan = Scan({r.digest: FlightPlan("", search.seconds, 5.2, own) for r, own in zip(published, cuts)})
        if not compilation:
            self.desk.apply(scan)
            published[0].search = Job(done=True)
            self._sync_item(published[0], search)
            shown, progress = published[0], .47
        else:
            chosen = tuple(replace(own[1], start=101., end=120.) for own in cuts)
            scan.compilations = [CompilationPlan("compilation", tuple(r.digest for r in published), 60, chosen)]
            self.desk.apply(scan)
            shown, progress = self.desk.compilations[0], .5
            flights = []
            for rank, (record, own, cut) in enumerate(zip(published, cuts, chosen), 1):
                moments = [Moment(0, 38, 50, "dive", 3.1), Moment(0, 103, 118, "dive", 5.2), Moment(0, 120, 134, "low_fast", 2.8)]
                flights.append(ElectedFlight(record.display_name.strip(), search.seconds, search.interest, own, tuple(moments),
                                             (0, rank, 0), (cut,)))
            self._sync_item(shown, CompilationTrace(tuple(flights), sum(cut.seconds for cut in chosen)))
        at = self.clock() + scene_seconds(shown.trace.later[-1][1]) * progress
        self.clock = lambda: at
        self.add_event("Watching USB and card reader.")
        return shown.key if compilation else shown.name

    def render_record(self, status):
        folder = self.cfg.videos_dir / "flight_2026-12-24_143959"
        item = Source(folder / self.clips[0].name, folder, [folder / "blackbox.bbl"])
        record = Recording(item.relative, status, self.clips[0], item)
        self.recordings = [*self.demo_flights(), record]
        self.clips = []
        return record

    def show_render(self, finished=False):
        record = self.render_record(Status.RENDERED if finished else Status.RENDERING)
        if finished:
            timeline = Timeline(((200, 3200), (3850, 9800)), 10_300, 25)
            chapters = "0:00 Takeoff\n1:12 Ridge line\n2:36 Final pack"
            record.saved_render = SavedRender("", [
                RenderTrack("north.mp3", "North Loop", "FPV music library"),
                RenderTrack("rain.mp3", "After the Rain", "FPV music library"),
            ], chapters, timeline.duration, timeline, 200_000_000,
                {"overlay_style": "osd", "trim_idle": True})
            record.preview = PublishPreview(90, "Air75II - Flight #90",
                                            "Music\n- North Loop\n- After the Rain\n\n" + chapters)
            with Image.open(DOCS / "overlay.jpg") as source:
                record.image = source.convert("RGB")
                record.image.thumbnail((240, 160))
        else:
            with Image.open(DOCS / "overlay.jpg") as source:
                image = source.crop((160, 0, 1120, 720)).convert("RGB")
                image.thumbnail((320, 240))
            record.render_frame = PreviewFrame(image, 162, 146, Telemetry(
                .56, .12, -.18, .24, 4.7, 3.8, -82, -14, 23, 326, 1.6, 781, 3.1,
                (29000, 33000, 31000, 35000)))
            record.render = Job()
            for phase, result in (("DECODE LOGS", "10 flight(s), 360 s armed"),
                                  ("FRAME TIMES", "10,306 frames"), ("OPTICAL FLOW", ""),
                                  ("SYNC LOCK", "21 matching windows"),
                                  ("TRIM", "Trimmed 0:54 of 6:52"), ("FRAMES", "")):
                record.render.begin(phase)
                record.render.step.result = result
            record.render.step.meter.update(3670, 8950, 1)
        self.add_event("Rendered video: flight_2026-12-24_143959_PICT0007.mov" if finished else
                       "  Rendering 1920x1080 video with telemetry (H.264)")


async def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("import", "import-running", "link", "render", "scope-logs", "scope-frames", "scope", "scope-voltage",
                 "flight", "publish", "failed", "auto", "shorts", "compilation"):
        station = ScreenshotStation()
        app = GroundStationApp(station.config_path, station=station)
        app.animation_level = "none"
        focus = ""
        if name == "import":
            station.show_synced_import()
        elif name == "auto":
            station.clips = []
            station.flash = 0
            station.set_auto(True)
        elif name == "import-running":
            station.show_import_progress()
        elif name == "link":
            station.show_links()
            app.panel = "link"
        elif name == "scope":
            station.show_scope(synthetic_trace())
        elif name == "scope-voltage":
            station.show_scope(voltage_trace(), scene=VoltageTrace)
        elif name in ("scope-logs", "scope-frames"):
            station.show_prelude(name)
        elif name in ("render", "flight", "publish"):
            station.show_render(finished=name != "render")
        elif name in ("shorts", "compilation"):
            focus = app.unfolded = station.show_clips(compilation=name == "compilation")
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause(.2)
            if name in ("import", "import-running"):
                app.open_import()
            else:
                app.focus_name = focus or app.todo[-1 if name == "failed" else 0].name
            if name == "publish":
                app.open_review()
            for _ in range(3):
                await app.redraw()
                await pilot.pause()
            app.save_screenshot(f"tui-{name}.svg", str(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOCS)
    asyncio.run(main(parser.parse_args().output))
