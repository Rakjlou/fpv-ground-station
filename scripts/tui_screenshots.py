"""Capture eleven review screens from an in-memory station."""

import argparse
import asyncio
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fpv_ground_station.config import Config
from fpv_ground_station.console import JobObserver
from fpv_ground_station.flightdata import OSD_VOLTAGE_TAU_S, Flight, ema
from fpv_ground_station.importer import Device as ImportDevice, Phase, StagedFile
from fpv_ground_station.osd_events import ARMED_LATENCY_MS, PAL_HEIGHT_PX, STATS_LATENCY_MS, THUMBNAIL_WIDTH_PX, OsdEdge
from fpv_ground_station.osd_voltage import VOLTAGE_LATENCY_S, draw_text
from fpv_ground_station.overlay import FONT_PATH
from fpv_ground_station.pipeline import PublishPreview
from fpv_ground_station.render_sidecar import RenderSidecar, RenderTrack
from fpv_ground_station.sources import Source
from fpv_ground_station.sync import MS_PER_SECOND, ClockModel, synchronize
from fpv_ground_station.sync_trace import FrameTimes, LogProgress, OsdTrace, VoltageCrop, VoltageSample, VoltageTrace
from fpv_ground_station.trim import Timeline
from fpv_ground_station.tui import GroundStationApp
from fpv_ground_station.tui.model import Clip, Device, Job, Links, Log, Recording, Status
from fpv_ground_station.tui.preview import PreviewFrame, Telemetry
from fpv_ground_station.tui.scope import SCENE_SECONDS
from fpv_ground_station.tui.station import Station

DOCS = Path(__file__).resolve().parents[1] / "docs"
EXAMPLE = Path("FPV library")
DEMO_FPS = 30
DEMO_BOW_S = .075


def demo_flight(start, duration, clock, rng):
    t = clock.to_fc(start) + np.arange(0, duration * (1 + clock.drift), 1 / 800)
    kernel = np.hanning(161)
    gyro = np.stack([np.convolve(rng.normal(size=len(t)), kernel / kernel.sum(), "same")
                     for _ in range(3)], 1) * 2000
    return Flight(t, gyro, *[None] * 9)


def demo_osd(flights, clock):
    """Make plausible timestamp brackets and grayscale crops for the synthetic screen edges."""
    events = {armed: np.array([clock.to_video(f.start if armed else f.end) for f in flights])
              for armed in (True, False)}
    font = ImageFont.truetype(str(FONT_PATH), 10)
    thumbnails = {}
    for armed, labels in ((True, ("ARMED",)), (False, ("STATS", "FLIGHT  0:28", "MAX G  5.2"))):
        line_height = 11
        image = Image.new("L", (THUMBNAIL_WIDTH_PX, line_height * len(labels) + 4), 35)
        draw = ImageDraw.Draw(image)
        for i, label in enumerate(labels):
            draw.text((3, 2 + i * line_height), label, font=font, fill=235)
        thumbnails[armed] = np.array(image)

    def lookup(predicted, armed):
        index = int(np.argmin(np.abs(events[armed] - predicted)))
        if armed and index == 2:
            return None  # one missed search, while both ends still have anchors
        latency_ms = ARMED_LATENCY_MS if armed else STATS_LATENCY_MS[PAL_HEIGHT_PX]
        mid = events[armed][index] + latency_ms / 1000
        half_frame = .5 / DEMO_FPS
        return OsdEdge(mid - half_frame, mid + half_frame, PAL_HEIGHT_PX, armed, thumbnails[armed])

    return lookup


class Collect(JobObserver):
    wants_sync = True

    def __init__(self):
        self.items = []
        self.sync = self.items.append

    def message(self, text):
        pass


def synthetic_trace(plan_c=False):
    """Run the real sync on invented armings whose image motion follows their gyro."""
    rng = np.random.default_rng(7)
    clock = ClockModel(.00129 if plan_c else 0, 22.4)
    starts, duration, video_end = ((5, 36, 67, 98, 129), 28, 162) if plan_c else ((-2.4,), 90, 80)
    flights = [demo_flight(start, duration, clock, rng) for start in starts]
    times = np.arange(0, video_end, 1 / DEMO_FPS)
    sampled = clock.to_fc((times[:-1] + times[1:]) / 2 if plan_c else times[:-1])
    mean = np.zeros((len(sampled), 3))
    for flight in flights:
        mean += np.stack([np.interp(sampled, flight.t, axis, left=0, right=0) for axis in flight.gyro.T], 1)
    motion = -mean[:, ::-1] * np.diff(times)[:, None] * 0.7
    motion += rng.normal(0, 0.15 * np.abs(motion) + 0.3)
    flow = np.column_stack((times[:-1], times[1:], motion))

    osd = None
    if plan_c:
        osd = demo_osd(flights, clock)
        span = starts[-1] + duration - starts[0]
        bent = []
        for flight in flights:
            x = (clock.to_video(flight.t) - starts[0]) / span
            # A and B cannot account for this bow. The bounded plan C fit is close enough for the OSD.
            bent.append(replace(flight, t=flight.t + 4 * DEMO_BOW_S * x * (1 - x)))
        flights = bent

    observer = Collect()
    synchronize(flow, [flights], observer, osd=osd)
    if plan_c:
        assert isinstance(observer.items[-1], OsdTrace) and observer.items[-1].reason is None
    return observer.items


def demo_text(volts, rng):
    """Draw a voltage on a gray noise background."""
    image = rng.normal(90, 8, (52, 156)).astype(np.uint8)
    draw_text(image, f"{volts:.2f}", 6, 6)
    image[15:42, 12:18] = image[15:42, 26:32] = 240  # the sides are thicker than the stencil
    return image


def voltage_trace():
    """Run the real voltage sync on an invented flight whose motion does not match its gyro."""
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
    examples = np.linspace(0, len(read) - 1, 6).astype(int)
    crops = tuple(VoltageCrop(times[readable][i], read[i], demo_text(read[i], rng)) for i in examples)
    flow = np.column_stack((times[:-1], times[1:], rng.normal(0, 1, (len(times) - 1, 3))))

    observer = Collect()
    synchronize(flow, [[flight]], observer,
                voltage=VoltageSample((.03, .89, .23, .96), crops, times[readable], read))
    assert isinstance(observer.items[-1], VoltageTrace) and observer.items[-1].reason is None
    return observer.items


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

    def start(self):
        pass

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
        self.links = Links(folder, self.clips[:2], [
            Log(1, 1, 32, "68%", {"PICT0007.AVI"}), Log(2, 1, 44, "90%", {"PICT0007.AVI", "PICT0008.AVI"}),
            Log(3, 2, 28, "81%"), Log(4, 2, 55, "100%"),
        ])
        self.add_event("Link the blackbox logs to the videos.")

    def show_scope(self, items, finished=False):
        self.show_render()
        self.recordings[0].render_frame = None
        for item in items:
            self._sync_item(self.recordings[0], item)
        if finished:
            end = self.clock() + sum(SCENE_SECONDS[type(item)] for item in items)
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

    def render_record(self, status):
        folder = self.cfg.videos_dir / "flight_2026-12-24_143959"
        item = Source(folder / self.clips[0].name, folder, [folder / "blackbox.bbl"])
        record = Recording(item.relative, status, self.clips[0], item)
        self.recordings = [record]
        return record

    def show_render(self, finished=False):
        record = self.render_record(Status.RENDERED if finished else Status.RENDERING)
        if finished:
            timeline = Timeline(((200, 3200), (3850, 9800)), 10_300, 25)
            chapters = "0:00 Takeoff\n1:12 Ridge line\n2:36 Final pack"
            record.sidecar = RenderSidecar(1, "example", [
                RenderTrack("north.mp3", "North Loop", "FPV music library"),
                RenderTrack("rain.mp3", "After the Rain", "FPV music library"),
            ], 2, chapters, timeline.duration, timeline, 200_000_000,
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
    for name, stage in (("import", 1), ("import-running", 1), ("link", 2),
                        ("render", 2), ("scope-logs", 2), ("scope-frames", 2),
                        ("scope", 2), ("scope-osd", 2), ("scope-voltage", 2), ("publish", 3), ("auto", 1)):
        station = ScreenshotStation()
        app = GroundStationApp(station.config_path, station=station)
        app.animation_level = "none"
        app.stage = stage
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
            app.linking = True
        elif name in ("scope", "scope-osd"):
            station.show_scope(synthetic_trace(plan_c=name == "scope-osd"), finished=name == "scope-osd")
        elif name == "scope-voltage":
            station.show_scope(voltage_trace(), finished=True)
        elif name in ("scope-logs", "scope-frames"):
            station.show_prelude(name)
        elif name in ("render", "publish"):
            station.show_render(finished=name == "publish")
        async with app.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            app.save_screenshot(f"tui-{name}.svg", str(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOCS)
    asyncio.run(main(parser.parse_args().output))
