import numpy as np
import pytest

from fpv_ground_station.config import Config
from fpv_ground_station.damage import BLINK_S, Crash, Shock, find_shocks, levels_at, message_at
from fpv_ground_station.errors import FpvError
from fpv_ground_station.flightdata import Flight
from fpv_ground_station.overlay_osd import MESSAGE_COLUMNS, _message, message_lines
from fpv_ground_station.pipeline import source_status
from fpv_ground_station.render import render_path
from fpv_ground_station.sources import Source
from fpv_ground_station.state import RenderTrack, SavedRender, State, load_state, logs_digest, render_settings
from fpv_ground_station.sync import ClockModel
from fpv_ground_station.trim import build_timeline
from fpv_ground_station.tui.model import DamageDraft

FIRST = Crash(10, "Hélice cassée", {"FL": 1, "antenna": 1})
SECOND = Crash(30, "Moteur à changer", {"FL": 1, "body": 2})


def test_damage_adds_up_until_the_end_of_the_video():
    crashes = (SECOND, FIRST)
    assert levels_at(crashes, 9.9) == {}
    assert levels_at(crashes, 10 + BLINK_S) == {"FL": 1, "antenna": 1}
    assert levels_at(crashes, 30 + BLINK_S) == {"FL": 2, "antenna": 1, "body": 2}


def test_parts_blink_after_a_crash_and_keep_the_earlier_damage():
    assert levels_at((FIRST, SECOND), 30.1)["FL"] == 2
    assert levels_at((FIRST, SECOND), 30.3) == {"FL": 1, "antenna": 1}


def test_message_is_typed_then_leaves():
    assert message_at((FIRST,), 9.9) is None
    assert message_at((FIRST,), 10) == ("Hélice cassée", 1)
    assert message_at((FIRST,), FIRST.message_end) is None


def test_message_lines_are_balanced():
    lines = message_lines("Hélice avant gauche cassée, antenne pliée")
    assert lines == ["Hélice avant gauche", "cassée, antenne pliée"]
    assert all(len(line) <= MESSAGE_COLUMNS for line in message_lines("mot " * 60))


def test_message_is_clear_around_the_text_and_draws_accents():
    plain, accented = _message("e", 1, 0), _message("é", 1, 0)
    assert accented[..., 3].sum() > plain[..., 3].sum()
    assert not accented[:, 0].any()


def test_trim_keeps_the_time_to_read_a_message():
    t = np.linspace(0, 20, 2001)
    sticks = np.zeros((len(t), 4))
    sticks[:, 1] = 0.5
    zeros = np.zeros(len(t))
    flight = Flight(t=t, gyro=np.zeros((len(t), 3)), sticks=sticks, quat=None, motor=None, rpm=None, rate=zeros,
                    gforce=None, amps=None, volts=None, dbm=None)
    crash = Crash(20, "x" * 60)
    clock = ClockModel(drift=0.0, offset=0.0)
    assert build_timeline([flight], clock, 1800, 30).keep[-1][1] == 22 * 30 + 1
    assert build_timeline([flight], clock, 1800, 30, (crash,)).keep[-1][1] == 26 * 30


def shock_flight(peaks, end=60):
    t = np.arange(0, end, 0.01)
    gforce = np.ones(len(t))
    for seconds, g in peaks:
        gforce[round(seconds * 100)] = g
    return Flight(t=t, gyro=np.zeros((len(t), 3)), sticks=None, quat=None, motor=None, rpm=None, rate=np.zeros(len(t)),
                  gforce=gforce, amps=None, volts=None, dbm=None)


def test_shocks_ignore_rebounds_normal_flight_and_logs_outside_the_video():
    flight = shock_flight([(5, 9), (20, 4.9), (30, 6), (30.5, 14), (31, 7), (59, 8)])
    shocks = find_shocks([flight], ClockModel(drift=0.0, offset=10.0), 45)
    assert [(pytest.approx(20.5), 14)] == [(shock.time, shock.gforce) for shock in shocks]


def test_record_keeps_crashes_and_rejects_damaged_ones(tmp_path):
    digest = "a" * 64
    State(tmp_path).update(digest, source="flight/PICT1.AVI", crashes=[FIRST, SECOND])
    assert load_state(tmp_path).flights[digest].crashes == [FIRST, SECOND]
    path = tmp_path / f"{digest}.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"antenna"', '"wing"'), encoding="utf-8")
    with pytest.raises(FpvError):
        load_state(tmp_path)


@pytest.mark.parametrize("style, reusable", [("osd", False), ("current", True)])
def test_new_damage_only_outdates_a_render_that_shows_it(tmp_path, style, reusable):
    cfg = Config(videos_dir=tmp_path, output_dir=tmp_path / "output", overlay_style=style)
    log = tmp_path / "flight" / "blackbox.bbl"
    log.parent.mkdir()
    log.write_bytes(b"log")
    item = Source(log.parent / "PICT1.AVI", log.parent, [log])
    output = render_path(cfg, item.output_name)
    output.parent.mkdir()
    output.write_bytes(b"mov")
    saved = SavedRender(logs_digest([log]), [RenderTrack("a", "a", "a")], "", 10, None, 3, render_settings(cfg))
    state = State(tmp_path / "flights")
    state.update("a" * 64, source=item.relative, render=saved)
    assert source_status(cfg, state, item, "a" * 64).render == saved
    state.update("a" * 64, crashes=[FIRST])
    assert (source_status(cfg, state, item, "a" * 64).render is not None) == reusable


def test_draft_starts_on_the_strongest_shock_and_keeps_saved_crashes():
    draft = DamageDraft.build("flight", [Shock(10.1, 6.0), Shock(30, 14.0)], [FIRST, Crash(50, "Vis perdue")])
    assert draft.current.time == 30
    assert draft.result == [FIRST, Crash(50, "Vis perdue")]
    for expected in ({"FL": 1}, {"FL": 2}, {}):
        draft.current.cycle("FL")
        assert draft.current.damage == expected
