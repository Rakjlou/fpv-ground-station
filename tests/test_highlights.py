from dataclasses import replace

import numpy as np
import pytest

from fpv_ground_station.highlights import (
    Event, Moment, analyse, find_moments, elect_moments, find_sequences, join_moments, sequence_clip,
)
from fpv_ground_station.overlay import FPS
from fpv_ground_station.signals import Signals

SECONDS = 60


def frames(start: float, end: float) -> slice:
    return slice(round(start * FPS), round(end * FPS))


def flight(**changes) -> Signals:
    """A minute of slow and level flight, high above the ground. Each change is (start, end, value) in seconds."""
    n = SECONDS * FPS
    values = dict(
        flying=np.ones(n, bool), near=np.full(n, .2), opening=np.zeros(n), picture_roll=np.zeros(n), shock=np.ones(n),
        up=np.ones(n), nose=np.zeros(n), drag_x=np.full(n, .1), drag_y=np.zeros(n), sink=np.zeros(n), turn=np.zeros(n),
        roll=np.zeros(n), pitch=np.zeros(n), sticks=np.full(n, 3.0), ground_rate=np.full(n, .5), bad_picture=np.zeros(n),
        sky=np.ones(n),
    )
    for name, spans in changes.items():
        for start, end, value in spans:
            values[name][frames(start, end)] = value
    return Signals(**values)


DIVE = dict(nose=[(20, 23, -.9)], up=[(20, 23, .3)], sink=[(20, 23, 8)], drag_x=[(10, 40, .5)])
LOW = dict(drag_x=[(10, 40, .5)], ground_rate=[(20, 30, 20)])


def types(signals: Signals) -> list[str]:
    return [event.type for event in analyse(signals).events]


def test_calm_flight_has_no_highlight() -> None:
    analysis = analyse(flight())
    assert analysis.events == []
    assert find_sequences(analysis) == []


def test_detects_a_dive_with_the_throttle_on() -> None:
    dive, = (event for event in analyse(flight(**DIVE)).events if event.type == "dive")
    assert dive.start == pytest.approx(20, abs=.3)
    assert dive.end == pytest.approx(23, abs=.3)


def test_rejects_a_dive_when_the_sky_stays_in_view() -> None:
    assert "dive" not in types(flight(**DIVE, sky=[(19, 24, 1.6)]))


def test_low_and_fast_needs_a_low_flight() -> None:
    assert "low_fast" in types(flight(**LOW))
    # The same ground rate at twice the speed means twice the height.
    assert "low_fast" not in types(flight(drag_x=[(10, 40, 1.2)], ground_rate=[(20, 30, 20)]))


def test_blurred_ground_does_not_end_a_low_pass() -> None:
    low, = (event for event in analyse(flight(drag_x=LOW["drag_x"], ground_rate=[(20, 30, 20), (24, 24.8, np.nan)])).events
            if event.type == "low_fast")
    assert low.end - low.start > 9


def test_indoor_furniture_is_not_a_low_pass() -> None:
    assert "low_fast" not in types(flight(drag_x=[(10, 40, .42)], ground_rate=[(20, 30, 20)]))


@pytest.mark.parametrize(("side", "found"), [(-.2, True), (.2, False)])
def test_orbit_slides_out_of_the_turn(side: float, found: bool) -> None:
    signals = flight(turn=[(20, 26, 90)], drag_y=[(18, 28, side)])
    assert ("orbit" in types(signals)) is found


def test_detects_tricks_gaps_and_slaloms() -> None:
    signals = flight(
        up=[(20, 20.5, -.9)], roll=[(19.8, 20.7, 400)], opening=[(30, 30.4, 2)], drag_x=[(38, 52, .5)],
        turn=[(40 + k, 40.8 + k, 120 * (-1) ** k) for k in range(6)],
    )
    # A turn has one highest frame in real data. A flat one has none.
    ramp = 1 + 1e-3 * np.sin(np.arange(len(signals)) / 7)
    assert types(replace(signals, turn=signals.turn * ramp)) == ["trick", "gap", "slalom"]


def test_a_thin_gate_must_grow_during_the_approach() -> None:
    gate = dict(opening=[(30, 30.07, 1.5)], drag_x=[(25, 35, .5)])
    assert "gap" not in types(flight(**gate, near=[(30, 30.1, 4)]))
    assert "gap" in types(flight(**gate, near=[(29.5, 30, 1), (30, 30.1, 4)]))


def crash_at(seconds: float) -> dict:
    return dict(shock=[(seconds, seconds + .05, 12)], flying=[(seconds + .1, SECONDS, False)],
                drag_x=[(10, seconds, .7)], near=[(10, seconds, 1.0)])


def test_crash_is_left_out_unless_asked() -> None:
    analysis = analyse(flight(**crash_at(40), opening=[(30, 30.4, 2)]))
    assert analysis.crashes == [40 * FPS]

    sequence, = find_sequences(analysis)
    assert "crash" not in {event.type for event in sequence.events}
    assert sequence_clip(analysis, sequence)[1] <= 39.7

    shown, = find_sequences(analysis, crashes=True)
    assert "crash" in {event.type for event in shown.events}
    assert sequence_clip(analysis, shown)[1] == pytest.approx(42)


def test_clip_ends_before_the_motors_stop_after_a_soft_crash() -> None:
    changes = crash_at(40) | dict(shock=[(40, 40.05, 4)])
    analysis = analyse(flight(**changes, opening=[(39, 39.4, 2)]))
    assert analysis.crashes == []
    sequence, = find_sequences(analysis)
    assert sequence_clip(analysis, sequence)[1] < 40.1
    assert all(moment.end < 40.1 for moment in find_moments(analysis, sequence, 0))


def test_short_shows_the_exit_of_a_dive() -> None:
    analysis = analyse(flight(**DIVE))
    dive = next(event for event in analysis.events if event.type == "dive")
    sequence, = find_sequences(analysis)
    moment, = (m for m in find_moments(analysis, sequence, 0) if m.type == "dive")
    assert moment.end - dive.end > 3


def moment(start: float, end: float, score: float, kind: str = "gap", number: int = 0) -> Moment:
    return Moment(number, start, end, kind, score, [Event(kind, start, end, 1)])


def test_moments_a_few_seconds_apart_stay_in_one_cut() -> None:
    kept = join_moments(elect_moments([moment(10, 15, 6), moment(18, 22, 4.5), moment(40, 44, 4.5)], 4))
    assert [(m.start, m.end, len(m.events)) for m in kept] == [(10, 22, 2)]


def test_compilation_prefers_variety_and_follows_the_flights() -> None:
    moments = [moment(10, 15, 3.0, "gap", 1), moment(30, 35, 2.9, "gap", 1), moment(50, 55, 2.6, "dive", 0)]
    assert [(m.flight, m.start) for m in join_moments(elect_moments(moments, 10))] == [(0, 50), (1, 10)]


def test_nothing_to_pick() -> None:
    assert elect_moments([], 60) == []
