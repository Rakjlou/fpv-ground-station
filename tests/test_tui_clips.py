"""Exercise the shorts and the compilations of the station with stub renders and a stub channel."""

import asyncio
import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from fpv_ground_station import clip_publication, plans, shorts, youtube
from fpv_ground_station.clip_publication import Publication
from fpv_ground_station.errors import FpvError
from fpv_ground_station.highlights import Event
from fpv_ground_station.plans import FlightPlan, PlannedCut
from fpv_ground_station.state import State, Upload
from fpv_ground_station.sync_trace import CompilationTrace, ElectedFlight, HighlightTrace
from fpv_ground_station.tui.figures import FIGURES, compilation_scene, highlight_scene, scene_seconds, shorts_strip
from fpv_ground_station.tui.model import Status

from test_tui import Rig, listed, until

FLIGHTS = "a" * 64, "b" * 64


def cut(flight, start, end, kind="dive", score=4.0):
    return PlannedCut.build(flight, start, end, kind, score, [Event(kind, start + 1, start + 2, 1.0)])


class ClipRig(Rig):
    """Two published flights with their files in done/, the first with two shorts and the other with none."""

    def __init__(self, path, monkeypatch):
        super().__init__(path, monkeypatch)
        self.ports, self.card = [], None
        self.sent, self.made, self.failure = [], [], None
        state = State(self.cfg.flights_dir)
        for number, digest in enumerate(FLIGHTS, 1):
            folder = self.cfg.done_dir / f"flight_2026-12-25_12000{number}"
            folder.mkdir(parents=True)
            (folder / "PICT0001.AVI").write_bytes(b"video")
            (folder / "blackbox.bbl").write_bytes(b"logs")
            state.update(digest, source=f"{folder.name}/PICT0001.AVI",
                         upload=Upload(number, f"Flight #{number}", f"id{number}", "item", [], "", True, "public"))
        self.plan = FlightPlan("key", 100, 4.0, (cut(FLIGHTS[0], 10, 20), cut(FLIGHTS[0], 40, 70, "orbit", 3.2)))
        plans.save_flight_plan(self.cfg, FLIGHTS[0], self.plan)
        plans.save_flight_plan(self.cfg, FLIGHTS[1], FlightPlan("key", 100, 1.2, ()))
        monkeypatch.setattr(shorts, "render_clip", self.render_clip)
        monkeypatch.setattr(shorts, "plan_compilation", self.elect)
        monkeypatch.setattr(clip_publication, "publish_clip", self.publish_clip)

    def render_clip(self, cfg, name, kind, cuts, items, observer):
        observer.stage("FRAMES")
        observer.check()
        if self.failure:
            raise FpvError(self.failure)
        self.made.append(name)
        path = plans.shorts_dir(cfg, vertical=True) / f"{name}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"clip")
        parts = [{"flight": c.flight, "start": c.start, "end": c.end} for c in cuts]
        path.with_suffix(".json").write_text(json.dumps({
            "version": 1, "file": path.name, "kind": kind, "duration": sum(c.seconds for c in cuts), "parts": parts,
            "tracks": [{"file": "tone.mp3", "title": "Tone", "artist": "Artist"}]}), encoding="utf-8")
        return path

    def elect(self, cfg, items, *, length, observer):
        observer.stage("HIGHLIGHTS")
        return tuple(cut(digest, 5, 5 + length / 2) for digest in FLIGHTS)

    def publish_clip(self, cfg, path, *, title=None, privacy="unlisted", publish_at=None, dry_run=False, retry=False,
                     client_factory=youtube.connect, observer):
        clip = clip_publication.read_clip(path)
        scope = "compilation" if clip.kind == "compilation" else "highlight-id1"
        at = publish_at.isoformat() if publish_at else None
        record = Publication(scope, len(self.sent) + 1, title or f"Clip #{len(self.sent) + 1}",
                             "private" if at else privacy, publish_at=at)
        if dry_run:
            return record
        if self.failure:
            raise FpvError(self.failure)
        record = Publication(record.scope, record.number, record.title, record.privacy, f"clip{record.number}", publish_at=at)
        self.sent.append(record)
        folder = cfg.flights_dir / "shorts"
        (folder / f"{clip.identity}.json").write_text(json.dumps(record.__dict__), encoding="utf-8")
        return record

    @property
    def desk(self):
        return self.station.desk

    @property
    def clips(self):
        return self.desk.shorts[FLIGHTS[0]]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    instance = ClipRig(tmp_path, monkeypatch)
    yield instance
    instance.station.close()


def test_one_short_from_its_plan_to_youtube_and_after_a_restart(rig):
    rig.ready()
    first, second = rig.clips
    assert [clip.status for clip in rig.clips] == [Status.READY] * 2 and rig.desk.shorts[FLIGHTS[1]] == []
    rig.desk.render([first])
    assert first.status == Status.QUEUED
    rig.pump()
    assert first.status == Status.RENDERED and second.status == Status.READY
    assert rig.made == ["flight_2026-12-25_120001_PICT0001_01"]
    rig.desk.prepare(first)
    rig.pump()
    assert first.heading == "Clip #1"
    first.title, first.visibility = "Village dive", "Unlisted"
    rig.desk.publish([first])
    rig.pump()
    assert first.status == Status.PUBLISHED and first.link == "https://www.youtube.com/shorts/clip1"
    assert [(r.title, r.privacy) for r in rig.sent] == [("Village dive", "unlisted")]
    assert not rig.desk.can_render(first) and not rig.desk.can_publish(first)

    from fpv_ground_station.tui.station import Station

    again = rig.station = Station(rig.config, clock=lambda: rig.time)
    again.start()
    rig.pump()
    assert [clip.status for clip in rig.clips] == [Status.PUBLISHED, Status.READY]


def test_publish_every_few_hours_continues_after_the_scheduled_clips(rig):
    rig.ready()
    now = datetime.now(UTC)
    times = rig.desk.release_times(2, 24)
    assert times[0] is None and abs(times[1] - now - timedelta(hours=24)) < timedelta(minutes=1)
    for clip in rig.clips:
        clip.visibility = "Public"
    rig.desk.publish(rig.clips, times)  # both are rendered first
    rig.pump()
    assert len(rig.made) == 2 and [r.privacy for r in rig.sent] == ["public", "private"]
    assert rig.clips[1].publication.scheduled == times[1]
    assert rig.desk.release_times(1, 6) == [times[1] + timedelta(hours=6)]


def test_failures_stop_the_queue_and_keep_the_clips(rig):
    rig.ready()
    rig.failure = "No space left"
    rig.desk.publish(rig.clips)
    rig.pump()
    assert not rig.sent and [clip.status for clip in rig.clips] == [Status.FAILED] * 2
    assert not any(clip.waiting for clip in rig.clips)
    rig.failure = None
    rig.desk.render(rig.clips)
    rig.pump()
    rig.failure = "Quota exceeded"
    rig.desk.publish(rig.clips)
    rig.pump()
    first, second = rig.clips
    assert first.publish.error == "Quota exceeded" and second.publish is None and not second.waiting
    assert first.status == Status.RENDERED


def test_short_needs_its_flight_and_its_files(rig):
    rig.ready()
    clip = rig.clips[0]
    record = rig.desk.flight(FLIGHTS[0])
    upload, record.upload = record.upload, None
    assert not rig.desk.can_publish(clip)
    record.upload, record.stored = upload, None
    assert not rig.desk.can_render(clip) and not rig.desk.can_publish(clip)
    rig.desk.render([clip])
    assert clip.render is None


def test_stopped_queue_forgets_its_jobs(rig):
    rig.ready()
    rig.desk.render(rig.clips)
    rig.desk.stop(rig.clips[1].render)
    rig.pump()
    assert len(rig.made) == 1 and rig.clips[1].status == Status.READY


def test_compilation_from_the_choice_of_flights_to_its_video(rig):
    s = rig.ready()
    key = rig.desk.create_compilation(s.recordings)
    rig.pump()
    item = rig.desk.find(key)
    assert item.plan.flights == FLIGHTS and item.plan.cuts is None and item.clip is None
    item.seconds = 40
    rig.desk.elect(item)
    assert item.electing
    rig.pump()
    assert item.plan.length == 40 and item.plan.seconds == 40
    clip = item.clip
    rig.desk.render([clip])
    rig.pump()
    assert clip.status == Status.RENDERED and rig.made == [item.plan.name]
    rig.desk.publish([clip])
    rig.pump()
    assert clip.status == Status.PUBLISHED and rig.sent[0].scope == "compilation" and not rig.desk.can_elect(item)

    other = rig.desk.create_compilation(s.recordings)
    assert other != key and rig.desk.find(other).plan.name.endswith("_2")
    rig.desk.delete(rig.desk.find(other))
    rig.pump()
    assert [c.plan.name for c in rig.desk.compilations] == [item.plan.name]
    assert clip.path.is_file()


def test_unreadable_publications_refuse_every_upload(rig):
    folder = rig.cfg.flights_dir / "shorts"
    (folder / f"{'c' * 64}.json").write_text("{", encoding="utf-8")
    s = rig.ready()
    assert any("Cannot read clip publication" in str(event) for event in s.events)
    assert not rig.desk.can_publish(rig.clips[0]) and rig.desk.can_render(rig.clips[0])


@pytest.mark.parametrize("size", [(80, 24), (130, 40)])
def test_pilot_unfolds_renders_and_publishes(rig, monkeypatch, size):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.clip_views import TODO_ROW

    opened = []

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=size) as pilot:
            await until(pilot, lambda: rig.desk.shorts and rig.station.settled and rig.station.authorized)
            app.focus_name = rig.desk.flight(FLIGHTS[0]).name
            await pilot.pause()
            assert "└ 1 Dive" in listed(app)  # in the shorts to do
            app.folded.add(TODO_ROW)
            assert "└ 1 Dive" not in listed(app)
            await pilot.press("h")
            assert "▾ 25 Dec" in listed(app) and "└ 1 Dive" in listed(app) and "└ 2 Orbit" in listed(app)
            await pilot.press("down")
            assert app.go_state()[0] == "RENDER SHORT 1"
            await pilot.press("g")
            await until(pilot, lambda: rig.clips[0].path and rig.clips[0].heading and rig.station.settled)
            await until(pilot, lambda: app.go_state()[0] == "PUBLISH SHORT 1…" and app.query("#clip-title"))
            monkeypatch.setattr(rig.station, "open", opened.append)
            await pilot.press("v")
            assert opened == [rig.clips[0].path.resolve().as_uri()]
            app.query_one("#clip-title").value = "Edited"
            await pilot.pause()
            await pilot.press("g")
            assert not rig.sent
            await pilot.press("tab", "enter")
            await until(pilot, lambda: rig.clips[0].sent and rig.station.settled)
            assert rig.sent[0].title == "Edited" and rig.sent[0].privacy == "public"
            await pilot.press("o")
            assert opened[1:] == ["https://www.youtube.com/shorts/clip1"]
            await pilot.press("h")  # from a short, it folds its flight
            assert app.focus_name == rig.desk.flight(FLIGHTS[0]).name and "└" not in listed(app)

    asyncio.run(drive())


def test_pilot_handles_all_the_shorts_to_do(rig, monkeypatch):
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.clip_views import TODO_CLIP, TODO_ROW

    second = FlightPlan("key", 100, 3.5, (cut(FLIGHTS[1], 30, 45, "trick", 3.5),))
    plans.save_flight_plan(rig.cfg, FLIGHTS[1], second)

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=(130, 50)) as pilot:
            await until(pilot, lambda: rig.desk.shorts and rig.station.settled and rig.station.authorized)
            text = listed(app)
            assert text.index("SHORTS TO DO") < text.index("#1 Ready to render") < text.index("PUBLISHED")
            assert "3 3 to render" in text and "└ 1 Trick" in text
            app.focus_name = TODO_ROW
            await until(pilot, lambda: app.query("#todo-info"))
            assert app.record is None and app.go_state()[0] == "RENDER 3 SHORTS"
            await pilot.press("h")
            assert "└" not in listed(app) and app.focus_name == TODO_ROW
            await pilot.press("h", "g")
            await until(pilot, lambda: len(rig.made) == 3 and rig.station.settled)
            assert app.go_state()[0] == "PUBLISH 3 SHORTS…"
            clips = rig.desk.todo
            assert [(clip.owner, clip.cuts[0].start) for clip in clips] == [(FLIGHTS[0], 10), (FLIGHTS[0], 40), (FLIGHTS[1], 30)]
            rig.station.recordings.reverse()  # the order of the list of flights does not count
            assert rig.desk.todo == clips
            app.query_one("#clip-visibility").value = "Unlisted"
            await until(pilot, lambda: all(clip.visibility == "Unlisted" for clip in clips))

            app.focus_name = TODO_CLIP + clips[0].key  # one of them alone leaves the list and stays on screen
            await until(pilot, lambda: app.go_state()[0] == "PUBLISH SHORT 1…" and app.query("#clip-title"))
            await pilot.press("g")
            await pilot.press("tab", "enter")
            await until(pilot, lambda: clips[0].sent and rig.station.settled and app.focus_name == clips[0].key)
            assert rig.desk.todo == clips[1:] and rig.sent[0].privacy == "unlisted"

            app.focus_name = TODO_ROW
            await until(pilot, lambda: app.query("#publish-every") and not app.query_one("#publish-every").disabled)
            app.query_one("#hours").value = "6"
            await pilot.pause()
            app.query_one("#publish-every").press()
            await until(pilot, lambda: len(app.screen_stack) > 1)
            assert "Highlight #" in app.screen.copy and "Short" not in app.screen.copy
            await pilot.press("tab", "enter")
            await until(pilot, lambda: len(rig.sent) == 3 and rig.station.settled)
            assert [r.privacy for r in rig.sent[1:]] == ["public", "private"]
            assert clips[1].publication.number == 2 and clips[2].publication.publish_at  # in the order of the flights
            await until(pilot, lambda: "SHORTS TO DO" not in listed(app) and app.mode == "flight")

    asyncio.run(drive())


def test_pilot_publishes_every_few_hours_from_the_flight(rig):
    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=(130, 50)) as pilot:
            await until(pilot, lambda: rig.desk.shorts and rig.station.settled and rig.station.authorized)
            app.focus_name = rig.desk.flight(FLIGHTS[0]).name
            await until(pilot, lambda: app.query("#publish-every"))
            app.query_one("#hours").value = "0"
            await until(pilot, lambda: app.query_one("#publish-every").disabled)
            app.query_one("#hours").value = "12"
            await until(pilot, lambda: not app.query_one("#publish-every").disabled)
            app.query_one("#publish-every").press()
            await until(pilot, lambda: len(app.screen_stack) > 1)
            await pilot.press("tab", "enter")
            await until(pilot, lambda: len(rig.sent) == 2 and rig.station.settled)
            wait = datetime.fromisoformat(rig.sent[1].publish_at) - datetime.now(UTC)
            assert timedelta(hours=11.9) < wait < timedelta(hours=12)

    asyncio.run(drive())


def test_pilot_makes_a_compilation(rig):
    from fpv_ground_station.tui import GroundStationApp

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=(130, 40)) as pilot:
            await until(pilot, lambda: rig.desk.shorts and rig.station.settled)
            for record in rig.station.recordings:
                app.focus_name = record.name
                await pilot.pause()
                await pilot.press("space")
            await pilot.press("m")
            item = app.clip_item
            assert item.plan.flights == FLIGHTS and "COMPILATIONS" in listed(app)
            assert not any(r.selected for r in rig.station.recordings)
            assert app.go_state()[0] == "CHOOSE THE MOMENTS"
            await pilot.press("g")
            await until(pilot, lambda: item.clip and rig.station.settled)
            assert app.go_state()[0] == "RENDER COMPILATION" and listed(app).count("1 cut") == 2
            await pilot.press("down")
            assert app.record is rig.desk.flight(FLIGHTS[0])
            await pilot.press("h", "d")
            await until(pilot, lambda: len(app.screen_stack) > 1)
            await pilot.press("tab", "enter")
            await until(pilot, lambda: not rig.desk.compilations)
            await pilot.pause()
            assert "COMPILATIONS" not in listed(app)

    asyncio.run(drive())


def traces():
    count = 300
    events = tuple(Event(kind, 3 * i, 3 * i + 2, 1.0) for i, kind in enumerate(FIGURES))
    a, b = cut(FLIGHTS[0], 2, 12), cut(FLIGHTS[0], 15, 25, "orbit")
    interest = np.linspace(0, 6, count)
    yield highlight_scene, HighlightTrace(30, 10, interest, events, (), (a, b), 3.0,
                                          np.tile(np.eye(3), (count, 1, 1)), np.zeros((count, 3)), np.zeros((count, 3)))
    yield highlight_scene, HighlightTrace(30, 10, interest, (), (), (), 3.0, None, None, None)
    yield compilation_scene, CompilationTrace((ElectedFlight("x", 30, interest, (a, b), (a, b), ((0, 1),), (a,)),
                                               ElectedFlight("y", 30, interest, (), (), (), ())), 40)


@pytest.mark.parametrize("size", [(30, 8), (38, 16), (66, 23), (120, 40)])
def test_scenes_fill_exactly_their_panel(size):
    for scene, trace in traces():
        assert scene_seconds(trace) > 0
        for progress in (0, .3, .7, 1):
            rows = scene(trace, *size, progress)
            assert len(rows) <= size[1] and all(row.cell_len <= size[0] for row in rows)
    plan = FlightPlan("key", 30, 4.0, (cut(FLIGHTS[0], 2, 12), cut(FLIGHTS[0], 28, 30)))
    assert all(len(row) <= size[0] for row in shorts_strip(plan, size[0]).plain.split("\n"))


def test_unreadable_compilation_hides_nothing_else(rig):
    folder = plans.compilations_dir(rig.cfg)
    folder.mkdir()
    (folder / "day.json").write_text("{", encoding="utf-8")
    s = rig.ready()
    assert any("Cannot read compilation" in str(event) for event in s.events)
    assert rig.desk.can_publish(rig.clips[0])


def test_error_without_a_message_is_still_a_failure(rig, monkeypatch):
    def broken(*args):
        raise MemoryError

    rig.ready()
    monkeypatch.setattr(shorts, "render_clip", broken)
    rig.desk.render(rig.clips[:1])
    rig.pump()
    assert rig.clips[0].status == Status.FAILED and rig.clips[0].render.error == "MemoryError"


def test_fields_of_a_panel_never_change_the_next_line(rig):
    """The message of a field can arrive after the cursor moved. A Short once got the title of another one this way."""
    from fpv_ground_station.tui import GroundStationApp
    from fpv_ground_station.tui.clip_views import TODO_ROW

    async def drive():
        app = GroundStationApp(rig.config, station=rig.station)
        async with app.run_test(size=(130, 50)) as pilot:
            await until(pilot, lambda: rig.desk.shorts and rig.station.settled and rig.station.authorized)
            rig.desk.render(rig.clips)
            await until(pilot, lambda: all(clip.path for clip in rig.clips) and rig.station.settled)
            first, second = rig.clips
            app.focus_name = first.key
            await until(pilot, lambda: app.query("#clip-title"))
            app.query_one("#clip-title").value = "Edited"
            app.focus_name = second.key
            await until(pilot, lambda: second.heading and [w.owner for w in app.query("#clip-title")] == [second.key])
            assert (first.title, second.title) == ("Edited", None)

            app.query_one("#clip-visibility").value = "Private"
            app.focus_name = TODO_ROW
            await until(pilot, lambda: app.query("#todo-info"))
            await pilot.pause()
            assert (first.visibility, second.visibility) == ("Public", "Private")

    asyncio.run(drive())


def test_a_silent_clip_must_be_rendered_again(tmp_path):
    from fpv_ground_station.config import Config
    from fpv_ground_station.plans import shorts_dir
    from fpv_ground_station.tui.desk import scan_clips

    cfg = Config(flights_dir=tmp_path / "flights", output_dir=tmp_path / "output")
    folder = shorts_dir(cfg, vertical=True)
    folder.mkdir(parents=True)
    track = {"file": "tone.mp3", "title": "Tone", "artist": "Artist"}
    for name, digest, tracks in (("silent", "a", []), ("music", "b", [track])):
        (folder / f"{name}.mp4").write_bytes(b"clip")
        (folder / f"{name}.json").write_text(json.dumps({
            "version": 1, "file": f"{name}.mp4", "kind": "sequence", "duration": 20, "tracks": tracks,
            "parts": [{"flight": digest * 64, "start": 0, "end": 20}]}), encoding="utf-8")
    assert [path.stem for path in scan_clips(cfg).rendered.values()] == ["music"]
