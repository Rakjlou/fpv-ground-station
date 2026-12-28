import hashlib
import math
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fpv_ground_station import overlay_osd
from fpv_ground_station.chapters import build_chapters, format_chapters
from fpv_ground_station.console import JobObserver, format_clock
from fpv_ground_station.flightdata import OSD_VOLTAGE_TAU_S, Flight, ema, throttle_lookup
from fpv_ground_station.osd_events import OsdEdge
from fpv_ground_station.osd_voltage import VOLTAGE_LATENCY_S
from fpv_ground_station.overlay import FPS, H, PANEL, TRAIL, OverlayRenderer
from fpv_ground_station.overlay_osd import roll_pitch
from fpv_ground_station.sync import (
    DISTANT_SHIFTS, MAX_OSD_ERROR_MS, WINDOW_SHIFTS, ClockModel, SyncError, find_clock, synchronize,
)
from fpv_ground_station.sync_trace import OsdTrace, RefineTrace, SearchTrace, VerifyTrace, VoltageSample, VoltageTrace

RATE = 800.0


class Collect(JobObserver):
    wants_sync = True

    def __init__(self):
        self.items, self.messages = [], []
        self.sync, self.message = self.items.append, self.messages.append


def make_flight(t0: float, duration: float, rng: np.random.Generator) -> Flight:
    t = t0 + np.arange(0, duration, 1 / RATE)
    # Smooth gyro readings from filtered white noise, on the order of a few hundred degrees per second
    raw = rng.normal(size=(len(t), 3))
    kernel = np.hanning(161)
    gyro = np.stack([np.convolve(raw[:, k], kernel / kernel.sum(), "same") for k in range(3)], 1) * 2000
    n = len(t)
    return Flight(
        t=t, gyro=gyro, sticks=np.tile([0.1, 0.5, -0.2, 0.3], (n, 1)), quat=np.zeros((n, 3)),
        motor=np.full((n, 4), 0.4), rpm=np.full((n, 4), 20000.0), rate=np.abs(gyro).max(1),
        gforce=np.ones(n), amps=np.full(n, 3.0), volts=np.linspace(4.1, 3.6, n), dbm=np.full(n, -50.0),
    )


def make_flow(flights: list[Flight], drift: float, offset: float, duration: float, rng: np.random.Generator):
    times = np.arange(0, duration, 1 / 30)
    times = times[rng.random(len(times)) > 0.15]  # missing frames, as with the DVR
    rows = []
    for t0, t1 in zip(times[:-1], times[1:]):
        a, b = t0 * (1 + drift) + offset, t1 * (1 + drift) + offset
        motion = [np.nan] * 3
        for f in flights:
            if f.t[0] < a and b < f.t[-1]:
                sel = (f.t >= a) & (f.t <= b)
                mean = f.gyro[sel].mean(0)
                dt = t1 - t0
                motion = [-0.8 * mean[2] * dt, -0.6 * mean[1] * dt, -0.9 * mean[0] * dt]
                motion = [m + rng.normal(0, 0.15 * abs(m) + 0.3) for m in motion]
                break
        else:
            motion = list(rng.normal(0, 0.5, 3))
        rows.append((t0, t1, motion[0], motion[1], motion[2]))
    return np.array(rows)


@pytest.fixture(scope="module")
def scenario():
    rng = np.random.default_rng(7)
    flights = [make_flight(20, 40, rng), make_flight(75, 30, rng), make_flight(120, 35, rng)]
    return flights, rng


def test_frame_times_preserve_gaps_relative_to_first_frame(monkeypatch) -> None:
    from fpv_ground_station import sync

    frames = StringIO("N/A\n3600.000000,\n3600.066667\n")
    process = SimpleNamespace(stdout=frames, stderr=StringIO(), wait=lambda: 0)
    monkeypatch.setattr("fpv_ground_station.media.subprocess.Popen", lambda *args, **kwargs: process)
    pts, origin = sync.video_frame_times(Path("ffprobe"), Path("test.avi"))
    assert pts == pytest.approx([0.0, 0.066667])
    assert origin == 3600.0


@pytest.mark.parametrize(("offset", "origin"), [(12.3, 0), (-15.0, 0), (12.3, 3600)])
def test_find_clock_recovers_offset_and_drift(scenario, offset: float, origin: float) -> None:
    flights, _ = scenario
    drift = 0.0019
    flow = make_flow(flights, drift, offset, 160, np.random.default_rng(7))
    flow[:, :2] += origin
    messages = []
    model = find_clock(flow, flights, out=messages.append, osd=unexpected_osd)
    assert any("plan A" in message for message in messages)
    for v in (30.0, 80.0, 130.0):
        assert abs(model.to_fc(v + origin) - (v * (1 + drift) + offset)) < 0.012


def test_find_clock_recovers_drift_with_uneven_motion() -> None:
    rng = np.random.default_rng(42)
    duration = 160.0
    flight = make_flight(20, duration, rng)
    # Strong early motion can hide accumulated clock error during the quieter flying that follows.
    amplitude = np.interp(flight.t - flight.start, (0, 20, 25), (2.5, 2.5, 0.25))
    flight.gyro *= amplitude[:, None]
    drift, offset = 0.00129, 12.3
    flow = make_flow([flight], drift, offset, duration + 12, rng)

    model = find_clock(flow, [flight], out=lambda _: None)

    for v in (15.0, duration):
        assert model.to_fc(v) == pytest.approx(v * (1 + drift) + offset, abs=0.012)


def test_synchronize_across_reboots_and_disarmed_gaps() -> None:
    rng = np.random.default_rng(42)
    cycles = [[make_flight(10, 30, rng), make_flight(75, 12, rng)],
              [make_flight(10, 30, rng)], [make_flight(10, 30, rng)]]
    cycles[0][-1].ended_cleanly = False
    boots = [-5.5, 85.5, 130.5]
    drifts = [0.002, -0.003, 0.001]
    rows = []
    for cycle, boot, drift in zip(cycles, boots, drifts):
        flow = make_flow(cycle, drift, 0, 90 if boot < 0 else 44, rng)
        flow[:, :2] += boot
        rows.append(flow[flow[:, 0] >= 0])
    flow = np.vstack(rows)
    flights, clock = synchronize(flow, cycles)

    assert [f.start for cycle in cycles for f in cycle] == [10, 75, 10, 10]
    for cycle, boot, drift in zip(cycles, boots, drifts):
        for original in cycle:
            mapped = next(f for f in flights if f.gyro is original.gyro)
            assert clock.to_video(mapped.t) == pytest.approx(boot + original.t / (1 + drift), abs=0.012)
            assert mapped.ended_cleanly is original.ended_cleanly
    chapters = build_chapters(flights, clock, 175, "Intro", str)
    assert [s for s, _ in chapters] == [0, 69, 95, 140]
    renderer = OverlayRenderer(flights, clock, 175, style="osd")
    for second in (15, 75, 100, 150):
        assert renderer.covered[TRAIL + second * FPS]
    for second in (50, 88, 132, 172):
        assert not renderer.covered[TRAIL + second * FPS]
        assert np.isnan(renderer.data["volts"][TRAIL + second * FPS])

    with pytest.raises(SyncError, match="conflicts"):
        synchronize(flow, [cycles[1], cycles[0]])
    with pytest.raises(SyncError, match="Power cycle 2/2"):
        synchronize(flow, [cycles[0], [make_flight(10, 30, rng)]])


def test_reboot_must_follow_previous_disarm_even_if_armings_do_not_overlap(monkeypatch, scenario) -> None:
    flights, _ = scenario
    # First arming ends at video second 60. Second starts at 75, but boot would be at 55.
    clocks = iter([ClockModel(0, 0), ClockModel(0, -55)])
    monkeypatch.setattr("fpv_ground_station.sync.find_clock", lambda *args: next(clocks))
    with pytest.raises(SyncError, match="conflicts"):
        synchronize(np.array([[0, 150]]), [flights[:1], flights[:1]])


def test_synchronize_rejects_armings_outside_recording(monkeypatch, scenario) -> None:
    flights, _ = scenario
    clocks = iter([ClockModel(0, 0), ClockModel(0, -70)])
    monkeypatch.setattr("fpv_ground_station.sync.find_clock", lambda *args: next(clocks))
    with pytest.raises(SyncError, match="outside the recording"):
        synchronize(np.array([[0, 140]]), [flights[:1], flights[:2]])


@pytest.mark.parametrize(("video_end", "searched"), [(79, 1), (81, 2)])
def test_synchronize_skips_only_cycles_that_must_start_after_the_video(monkeypatch, scenario, video_end, searched) -> None:
    flights, _ = scenario
    # The first arming ends at video second 60. The next cycle arms 20 s after power-on, so at second 79.9 at best.
    calls = []

    def find(flow, cycle, *args):
        calls.append(cycle)
        if len(calls) == 2:
            raise SyncError("Ambiguous")
        return ClockModel(0, 0)

    monkeypatch.setattr("fpv_ground_station.sync.find_clock", find)
    cycles = [flights[:1], flights[:1], flights[:1]]
    if searched == 1:
        aligned, _ = synchronize(np.array([[0, video_end]]), cycles)
        assert [f.gyro is flights[0].gyro for f in aligned] == [True]
    else:
        with pytest.raises(SyncError, match="Power cycle 2/3"):
            synchronize(np.array([[0, video_end]]), cycles)
    assert len(calls) == searched


def test_synchronize_skips_unmatched_cycles_that_ended_before_the_video() -> None:
    rng = np.random.default_rng(42)
    earlier = [[make_flight(10, 30, rng)], [make_flight(15, 5, rng)]]
    recorded = make_flight(10, 50, rng)
    flow = make_flow([recorded], 0.001, 8, 50, rng)  # power-on 8 s before the first frame
    flights, clock = synchronize(flow, [*earlier, [recorded]])
    assert [f.gyro is recorded.gyro for f in flights] == [True]
    assert clock.to_video(flights[0].start) == pytest.approx(2 / 1.001, abs=0.012)


@pytest.mark.parametrize(("ground", "skipped"), [
    ([(26, 27), (52, 55.5)], True),   # arms on the ground after a flight, too short and still to sync
    ([(26, 40)], False),              # a flight long enough for trim to keep must sync
])
def test_synchronize_skips_unsyncable_cycles_without_a_flight(monkeypatch, scenario, ground, skipped) -> None:
    flights, rng = scenario
    cycle = [make_flight(a, b - a, rng) for a, b in ground]
    results = iter([ClockModel(0, 0), SyncError("Too little")])

    def find(*args):
        result = next(results)
        if isinstance(result, SyncError):
            raise result
        return result

    monkeypatch.setattr("fpv_ground_station.sync.find_clock", find)
    if skipped:
        aligned, _ = synchronize(np.array([[0, 300]]), [flights[:1], cycle])
        assert [f.gyro is flights[0].gyro for f in aligned] == [True]
    else:
        with pytest.raises(SyncError, match="Power cycle 2/2: Too little"):
            synchronize(np.array([[0, 300]]), [flights[:1], cycle])


def test_synchronize_fails_when_every_cycle_is_skipped(monkeypatch, scenario) -> None:
    _, rng = scenario
    monkeypatch.setattr("fpv_ground_station.sync.find_clock", lambda *args: (_ for _ in ()).throw(SyncError("Too little")))
    with pytest.raises(SyncError, match="Power cycle 1/2: Too little"):
        synchronize(np.array([[0, 300]]), [[make_flight(5, 3, rng)], [make_flight(5, 4, rng)]])


@pytest.mark.parametrize("offset", [
    -5,    # power-on during the video: the unmatched cycle can be in it
    0.03,  # power-on 30 ms before the video: within the clock uncertainty
])
def test_synchronize_reports_an_unmatched_cycle_that_can_be_in_the_video(monkeypatch, scenario, offset) -> None:
    flights, _ = scenario
    results = iter([SyncError("Ambiguous"), SyncError("Too little"), ClockModel(0, offset)])

    def find(*args):
        result = next(results)
        if isinstance(result, SyncError):
            raise result
        return result

    monkeypatch.setattr("fpv_ground_station.sync.find_clock", find)
    with pytest.raises(SyncError, match="Power cycle 1/3: Ambiguous"):
        synchronize(np.array([[0, 150]]), [flights[:1]] * 3)


def test_short_clip_can_recover_from_poor_coarse_drift() -> None:
    rng = np.random.default_rng(0)
    flight = make_flight(12.3, 26, rng)
    # Most motion is in the first five seconds. The coarse search is off by over 2 ms/s.
    flight.gyro *= 0.2
    flight.gyro[flight.t < flight.start + 5] *= 15
    flow = make_flow([flight], 0.00129, 12.3, 22, rng)
    model = find_clock(flow, [flight], out=lambda _: None)
    assert model.to_fc(22) == pytest.approx(12.3 + 22 * 1.00129, abs=0.012)


@pytest.mark.parametrize("jump_at", [90, 135])
def test_find_clock_rejects_jumps_beyond_local_search(jump_at: float) -> None:
    rng = np.random.default_rng(42)
    flight = make_flight(12.3, 164, rng)
    flow = make_flow([flight], 0.00129, 12.3, 160, rng)
    # Earlier windows already cover over half the flight. The remainder contains clear
    # motion at a different offset that the local 300 ms search alone cannot see.
    flow[:, :2] += 0.6 * (flow[:, :2] > jump_at)
    with pytest.raises(SyncError, match="Inconsistent synchronization"):
        find_clock(flow, [flight], out=lambda _: None)


def test_clock_with_a_curve_inverts() -> None:
    clock = ClockModel(0.002, 12.3, -8e-7)
    v = np.linspace(-20, 500, 50)
    assert clock.to_video(clock.to_fc(v)) == pytest.approx(v, abs=1e-9)


def bent_scenario(bend):
    """A long flight whose log leaves a constant drift by `bend(video time)` seconds."""
    rng = np.random.default_rng(42)
    flight = make_flight(12.3, 244, rng)
    # The strong motion in the second half pulls a straight clock there, away from the start of the flight.
    flight.gyro[flight.t > 12.3 + 120] *= 8
    flow = make_flow([flight], 0.00129, 12.3, 240, rng)
    flight.t = flight.t + bend((flight.t - 12.3) / 1.00129)
    return flight, flow


def parabola(bow: float):
    return lambda v: 4 * bow * v * (240 - v) / 240 ** 2


def test_find_clock_follows_a_slow_change_of_drift() -> None:
    bend = parabola(0.045)
    flight, flow = bent_scenario(bend)
    messages = []
    trace = []
    model = find_clock(flow, [flight], out=messages.append, trace=trace.append, osd=unexpected_osd)
    assert any("plan B" in message for message in messages)
    assert model.curve != 0
    v = np.linspace(5, 235, 50)
    assert model.to_fc(v) == pytest.approx(12.3 + v * 1.00129 + bend(v), abs=0.012)
    a, b = [item for item in trace if isinstance(item, VerifyTrace)]
    assert a.plan == "A" and a.sd is None and a.reason
    assert b.plan == "B" and b.sd is not None and b.reason is None


@pytest.mark.parametrize("bend", [parabola(0.090), lambda v: 0.1 * (v > 80)], ids=["large bow", "jump"])
def test_find_clock_rejects_a_curve_that_hides_a_fault(bend) -> None:
    flight, flow = bent_scenario(bend)
    with pytest.raises(SyncError):
        find_clock(flow, [flight], out=lambda _: None)


def unexpected_osd(predicted, armed):
    pytest.fail("Plan C searched for OSD edges before plans A and B failed.")


@pytest.fixture(scope="module")
def osd_scenario():
    return make_osd_scenario()


def make_osd_scenario(bow=0.075, ripple=0.0):
    rng = np.random.default_rng(42)
    base = ClockModel(0.00129, 12.3)
    starts = (5, 36, 67, 98, 129)
    duration = 28
    flights = [make_flight(base.to_fc(start), duration * (1 + base.drift), rng) for start in starts]
    flow = make_flow(flights, base.drift, base.offset, 162, rng)
    # The larger bow exceeds B's cap. A smaller bow with a ripple gives B a curve that fails verification.
    start, end = starts[0], starts[-1] + duration
    curve = -4 * bow / (end - start) ** 2
    truth = ClockModel(base.drift - curve * (start + end), base.offset + curve * start * end, curve)
    bent = []
    for flight in flights:
        video = base.to_video(flight.t)
        t = truth.to_fc(video) + ripple * np.sin(6 * np.pi * (video - start) / (end - start))
        bent.append(replace(flight, t=t))
    return bent, flow, truth, (start, end)


def fake_osd(flights, truth, searches, missing=(), late_stats=None, height=576, thumbnails=None):
    def lookup(predicted, armed):
        events = [truth.to_video(f.start if armed else f.end) for f in flights]
        index = min(range(len(events)), key=lambda i: abs(events[i] - predicted))
        assert predicted == pytest.approx(events[index], abs=0.1)
        searches.append((armed, index))
        if (armed, index) in missing:
            return None
        latency = -0.130 if armed else {480: 0.035, 576: 0.040}[height]
        mid = events[index] + latency
        if not armed and index == late_stats:
            mid += 3 / 30
        thumbnail = None
        if thumbnails is not None:
            thumbnail = np.full((16, 40), 200, dtype=np.uint8)
            thumbnails.append(thumbnail)
        return OsdEdge(mid - 1 / 60, mid + 1 / 60, height, armed, thumbnail)

    return lookup


@pytest.fixture(scope="module")
def straight_error(osd_scenario):
    flights, flow, _, _ = osd_scenario
    messages = []
    with pytest.raises(SyncError, match="Inconsistent synchronization") as exc:
        find_clock(flow, flights, out=messages.append, osd=None)
    assert all("plan C" not in message for message in messages)
    return str(exc.value)


@pytest.mark.parametrize("plan_b", [False, True])
def test_synchronize_accepts_osd_verified_curve(plan_b) -> None:
    flights, flow, truth, (start, end) = make_osd_scenario(.048, .024) if plan_b else make_osd_scenario()
    searches, messages, trace, thumbnails = [], [], [], []

    class Observer(JobObserver):
        wants_sync = True
        message = staticmethod(messages.append)
        sync = staticmethod(trace.append)

    aligned, model = synchronize(flow, [flights], Observer(),
                                 osd=fake_osd(flights, truth, searches, height=480, thumbnails=thumbnails))
    assert aligned is flights and model.curve != 0
    actual = np.linspace(start, end, 100)
    assert model.to_video(truth.to_fc(actual)) == pytest.approx(actual, abs=1 / 30)
    assert searches == [(armed, i) for i in range(len(flights)) for armed in (True, False)]
    assert any("plan C: OSD-verified curved clock" in message for message in messages)
    assert any("5 STATS and 5 ARMED" in message and "motion SD" in message for message in messages)
    assert [type(item) for item in trace] == [SearchTrace, RefineTrace, VerifyTrace] + (
        [VerifyTrace] if plan_b else []) + [OsdTrace]
    assert [(item.plan, item.sd) for item in trace[2:-1]] == [("A", None)] + ([("B", None)] if plan_b else [])
    assert all(item.reason for item in trace[2:-1])
    a, osd = trace[2], trace[-1]
    assert (osd.cycle, osd.cycles, osd.reason) == (1, 1, None)
    np.testing.assert_array_equal(osd.windows, a.windows[np.isfinite(a.windows[:, 2])])
    assert osd.windows.base is None and osd.correction_ms.base is None
    offset, drift, _ = trace[1].candidates[-1]
    straight = ClockModel(drift, offset)
    assert osd.times[[0, -1]] == pytest.approx([straight.to_video(flights[0].start),
                                              straight.to_video(flights[-1].end)])
    assert np.all(np.diff(osd.times) > 0) and osd.video_end == flow[-1, 1]
    np.testing.assert_allclose(osd.correction_ms, (model.to_fc(osd.times) - straight.to_fc(osd.times)) * 1000)
    assert osd.tolerance_ms == MAX_OSD_ERROR_MS
    events = [time for flight in flights for time in (flight.start, flight.end)]
    assert [row.kind for row in osd.searches] == ["ARMED", "STATS"] * len(flights)
    assert [row.predicted for row in osd.searches] == pytest.approx(straight.to_video(np.array(events)))
    assert [row.error_ms for row in osd.searches] == pytest.approx(
        (truth.to_video(np.array(events)) - model.to_video(np.array(events))) * 1000)
    assert all(row.thumbnail is thumbnail and row.thumbnail.dtype == np.uint8 and np.all(row.thumbnail == 200)
               for row, thumbnail in zip(osd.searches, thumbnails, strict=True))
    assert len({id(row.thumbnail) for row in osd.searches}) == len(events)


@pytest.mark.parametrize(("missing", "late_stats", "reason"), [
    ([(True, 0)], None, "no ARMED edge on the first"),
    ([(False, 4)], None, "no STATS edge on the last"),
    ([(False, 1), (False, 2)], None, "fewer than 4 STATS"),
    ([(False, 0)], None, "STATS edges span less"),
    ([], 2, "STATS edge differs"),
])
def test_find_clock_rejects_insufficient_or_conflicting_osd(osd_scenario, straight_error, missing, late_stats, reason):
    flights, flow, truth, _ = osd_scenario
    messages, trace = [], []
    osd = fake_osd(flights, truth, [], missing, late_stats)
    with pytest.raises(SyncError) as exc:
        find_clock(flow, flights, out=messages.append, trace=trace.append, osd=osd)
    assert str(exc.value) == straight_error
    assert sum("plan C did not apply" in message and reason in message for message in messages) == 1
    evidence = trace[-1]
    assert isinstance(evidence, OsdTrace) and reason in evidence.reason
    assert len(evidence.searches) == 2 * len(flights)
    for armed, index in missing:
        row = evidence.searches[2 * index + (not armed)]
        assert np.isnan(row.error_ms) and row.thumbnail is None
    if late_stats is not None:
        row = evidence.searches[2 * late_stats + 1]
        assert row.kind == "STATS" and row.error_ms > evidence.tolerance_ms


def test_verify_osd_stops_at_missing_first_armed_without_trace(osd_scenario) -> None:
    from fpv_ground_station.sync import _verify_osd

    flights, _, truth, (start, end) = osd_scenario
    searches = []
    osd = fake_osd(flights, truth, searches, missing=[(True, 0)])
    with pytest.raises(SyncError, match="no ARMED edge on the first overlapping arming."):
        _verify_osd(flights, truth, truth, start - 1, end + 1, osd)
    assert searches == [(True, 0)]


def test_find_clock_rejects_unrelated_video(scenario) -> None:
    flights, rng = scenario
    other = [make_flight(f.start, f.duration, np.random.default_rng(99)) for f in flights]
    flow = make_flow(other, 0.0, 5.0, 160, rng)
    with pytest.raises(SyncError):
        find_clock(flow, flights, out=lambda _: None)


def test_find_clock_rejects_repeated_motion(scenario) -> None:
    flights, _ = scenario
    flow = make_flow(flights[:1], 0, 20, 40, np.random.default_rng(3))
    repeat = flow.copy()
    repeat[:, :2] += 60
    with pytest.raises(SyncError, match="Ambiguous"):
        find_clock(np.vstack([flow, repeat]), flights[:1], out=lambda _: None)


def test_find_clock_discounts_rival_with_little_overlap() -> None:
    rng = np.random.default_rng(5)
    flight = make_flight(12.3, 164, rng)
    # The last 25 s resemble the first 25 s. Aligning the start of the video with the end of the log
    # scores over 1/1.3 of the true clock, but on a fraction of the overlap.
    n = int(25 * RATE)
    flight.gyro[-n:] = flight.gyro[:n] + 0.5 * flight.gyro[-n:]
    flow = make_flow([flight], 0.0019, 12.3, 160, rng)
    model = find_clock(flow, [flight], out=lambda _: None)
    for v in (0.0, 160.0):
        assert model.to_fc(v) == pytest.approx(v * 1.0019 + 12.3, abs=0.012)


def test_find_clock_requires_evidence_across_the_overlap(scenario) -> None:
    flights, _ = scenario
    flow = make_flow(flights, 0.0019, 12.3, 160, np.random.default_rng(3))
    # Several good windows confirm the first arming but the rest of the video is unreadable.
    flow[flow[:, 0] > 50, 2:] = np.nan
    with pytest.raises(SyncError, match="verify clock drift"):
        find_clock(flow, flights, out=lambda _: None)


def test_find_clock_counts_only_usable_pairs(scenario) -> None:
    flights, _ = scenario
    t = np.arange(240) * 0.2
    flow = np.column_stack([t, t + 0.2, np.ones((len(t), 3))])
    flow[:120, 1] = t[:120] + 0.03
    flow[:120, 4] = np.nan
    with pytest.raises(SyncError, match="Too few usable frames"):
        find_clock(flow, flights, out=lambda _: None)


def test_exact_score_excludes_gaps_and_other_armings(scenario) -> None:
    from fpv_ground_station.sync import _Logs

    flights, _ = scenario
    logs = _Logs(flights[:2])
    # A shift can put the same frame interval inside a log, across its edge or in the gap.
    a = np.arange(58, 78, 0.03)
    b = a + 0.03
    img = np.random.default_rng(4).normal(size=(3, len(a)))
    inside = (b < flights[0].end) | (a > flights[1].start)
    assert logs.scores(a, b, img) == pytest.approx(logs.scores(a[inside], b[inside], img[:, inside]))
    shifts = np.array([0.0, 0.2, 1.5])[:, None]
    scores = logs.scores(a + shifts, b + shifts, img, flights[0])
    first = _Logs(flights[:1])
    for i, shift in enumerate(shifts[:, 0]):
        only_first = first.scores(a + shift, b + shift, img)
        assert scores[i] == pytest.approx(only_first, nan_ok=True)
    assert np.isfinite(scores[0]) and np.isnan(scores[-1])


def test_overlap_ignores_armings_outside_a_clip(scenario) -> None:
    from fpv_ground_station.sync import _Logs

    flights, _ = scenario
    clock = ClockModel(drift=0.002, offset=10.0)
    # The clip starts during a disarmed gap and ends before the third arming.
    start, end = _Logs(flights).overlap(clock, 55.0, 100.0)
    assert clock.to_fc(start) == pytest.approx(flights[1].start)
    assert clock.to_fc(end) == pytest.approx(flights[1].end)


def test_chapters_follow_youtube_rules(scenario) -> None:
    flights, _ = scenario
    clock = ClockModel(drift=0.0, offset=10.0)
    chapters = build_chapters(flights, clock, 160, "Intro", lambda k: f"Flight {k}")
    assert chapters == [(0, "Intro"), (10, "Flight 1"), (65, "Flight 2"), (110, "Flight 3")]
    assert format_chapters(chapters).splitlines()[1] == "0:10 Flight 1"
    # The first flight starts immediately and takes the intro's place
    early = ClockModel(drift=0.0, offset=15.0)
    assert build_chapters(flights, early, 160, "Intro", lambda k: f"Flight {k}")[0] == (0, "Flight 1")
    # Omit chapters when fewer than three are possible
    assert build_chapters(flights[:1], clock, 160, "Intro", lambda k: f"Flight {k}") == []
    assert format_clock(3725) == "1:02:05"


def test_overlay_is_deterministic_and_sized(scenario) -> None:
    flights, _ = scenario
    clock = ClockModel(drift=0.0, offset=10.0)
    renderer = OverlayRenderer(flights, clock, duration=60.0, style="current")
    assert renderer.n_frames == 1800
    frame = renderer.render(900)
    assert len(frame) == 1920 * 1080 * 3
    assert renderer.render(900) == frame
    assert renderer.render(0) != frame  # panels are empty before the first flight


def _osd_panels(renderer: OverlayRenderer, k: int) -> np.ndarray:
    return np.frombuffer(renderer.render(k), dtype=np.uint8).reshape(H, 2 * PANEL, 4)


def test_osd_overlay_is_deterministic_and_sized(scenario) -> None:
    flights, _ = scenario
    renderer = OverlayRenderer(flights, ClockModel(drift=0.0, offset=10.0), duration=60.0, style="osd")
    frame = renderer.render(900)
    assert len(frame) == H * 2 * PANEL * 4
    assert renderer.render(0) != frame
    assert renderer.render(900) == frame
    # ffmpeg's premultiplied overlay skips alpha 0, which would drop the additive light and noise.
    assert np.all(_osd_panels(renderer, 900)[..., 3] >= 1)


def test_osd_rec_light_is_red_on_the_attitude_views_only(scenario, monkeypatch: pytest.MonkeyPatch) -> None:
    flights, _ = scenario
    renderer = OverlayRenderer(flights, ClockModel(drift=0.0, offset=10.0), duration=60.0, style="osd")
    k = overlay_osd.REC_PERIOD_FRAMES * 15 + overlay_osd.REC_PERIOD_FRAMES // 2  # Pulse peak.
    lit = _osd_panels(renderer, k).astype(np.int16)
    monkeypatch.setattr(overlay_osd, "REC_SPRITE", np.zeros_like(overlay_osd.REC_SPRITE))
    added = lit - _osd_panels(renderer, k)

    assert not added[:, :PANEL].any()  # Nothing on the left panel.
    assert added[..., 0].sum() > 3 * added[..., 1].sum()
    rows = np.nonzero(added[..., 0] > 100)[0]
    between_views = (overlay_osd.REAR_Y + overlay_osd.SIDE_Y) / 2
    assert (rows < between_views).any() and (rows > between_views).any()  # Rear and side views.
    assert rows.max() < overlay_osd.ANGLE_Y  # Not on the motors top view.


def test_osd_rec_pulse_and_row_gain() -> None:
    assert overlay_osd._rec_level(0) == pytest.approx(overlay_osd.REC_MIN)
    assert overlay_osd._rec_level(overlay_osd.REC_PERIOD_FRAMES // 2) == pytest.approx(overlay_osd.REC_MAX)
    # Halfway through a pass, the band's center is on the middle (even) row.
    gain = overlay_osd._row_gain(overlay_osd.BAND_PERIOD_FRAMES // 2)
    assert gain.dtype == np.float32
    assert gain[0] == 1 and gain[1] == pytest.approx(overlay_osd.SCANLINE_GAIN)
    assert gain[H // 2] == pytest.approx(1 - overlay_osd.BAND_DEPTH)


@pytest.mark.parametrize(
    ("frame", "digest"),
    [
        (0, "e899b11fd6bc63d6619734fc6836bd38485ca6d3a24ff12167c0389e4dab5746"),
        (310, "c31a322617d92c6e2fefd9bf45b737b134cb3a561601296313c67ec87d6b0acd"),
        (900, "e7560738e5fd6e2264117169ad9056fa95f197ae9f2369b5d5af58f00705d91f"),
    ],
)
def test_osd_panel_frame_matches_reference(scenario, frame: int, digest: str) -> None:
    flights, _ = scenario
    clock = ClockModel(drift=0.0, offset=10.0)
    renderer = OverlayRenderer(flights, clock, duration=60.0, style="osd")

    assert hashlib.sha256(renderer.render(frame)).hexdigest() == digest


def test_osd_roll_and_pitch_signs() -> None:
    angle = math.radians(30)
    half_sine = math.sin(angle / 2)
    assert roll_pitch((half_sine, 0, 0)) == pytest.approx((angle, 0))
    assert roll_pitch((0, half_sine, 0)) == pytest.approx((0, -angle))


def test_throttle_lookup_matches_firmware_endpoints() -> None:
    ys, xs = throttle_lookup({"thr_mid": "28", "thr_expo": "25", "thr_hover": "17"})
    assert ys[0] == 1000 and ys[-1] == 2000 and len(ys) == 12
    assert np.all(np.diff(ys) > 0)
    assert throttle_lookup({"thr_mid": "50"}) is None


class _ScriptedLogs:
    """Stand-in for _Logs that returns a scripted score profile per window start (s), as a function of shift."""

    def __init__(self, profiles):
        self.flights = [SimpleNamespace(start=0.0, end=100.0)]
        self.profiles = profiles

    def scores(self, a, b, img, flight=None):
        shifts = WINDOW_SHIFTS if a.shape[0] == len(WINDOW_SHIFTS) else DISTANT_SHIFTS
        return self.profiles.get(int(round(a[0, 0] - shifts[0])), _flat)(shifts)


def _flat(shifts):
    return np.full(len(shifts), 0.5)


def _sharp(centre: float):
    return lambda s: 0.5 + 2.5 * np.exp(-(((s - centre) / 0.01) ** 2))


def _smooth(centre: float):
    # Peak 2.0, but the local median is high enough that the local sharpness test cannot pass.
    return lambda s: 0.4 + 1.6 * np.exp(-(((s - centre) / 0.35) ** 2))


def _plateau_with_distant_peak(s):
    return np.where(np.abs(s) <= 0.3, 1.4, 0.4) + 2.0 * np.isclose(s, 0.6)


def _scripted_windows(profiles):
    from fpv_ground_station.sync import _window_residuals

    # 60 s of frame pairs every 0.1 s give windows starting at 0, 5, ..., 50 s.
    t = np.arange(601) / 10
    return _window_residuals(_ScriptedLogs(profiles), t[:-1], t[1:], np.zeros((3, 600)), ClockModel(0.0, 0.0), 30.0)


def test_smooth_flight_with_two_sharp_windows_is_verified_by_the_wider_comparison() -> None:
    from fpv_ground_station.sync import _check_residuals

    profiles = {0: _sharp(0.006), 50: _sharp(-0.002)} | {ws: _smooth(0.002) for ws in range(5, 50, 5)}
    starts, ends, residuals = _scripted_windows(profiles)
    # Every window is kept, in chronological order, and the sharp ones are unchanged.
    assert starts == pytest.approx(np.arange(0, 51, 5))
    assert ends - starts == pytest.approx(10.0)
    assert residuals == pytest.approx([0.006] + [0.002] * 9 + [-0.002])
    assert _check_residuals(residuals)[3] == 0


@pytest.mark.parametrize(
    "profiles",
    [
        # A single sharp window cannot establish the drift.
        {0: _sharp(0.0)} | {ws: _smooth(0.0) for ws in range(5, 51, 5)},
        # Two sharp windows that overlap.
        {0: _sharp(0.0), 5: _sharp(0.0)} | {ws: _smooth(0.0) for ws in range(10, 51, 5)},
        # Two sharp windows that cover only a third of the overlap.
        {0: _sharp(0.0), 10: _sharp(0.0)} | {ws: _smooth(0.0) for ws in range(20, 51, 5)},
        # An anchor outside MAX_RESIDUAL.
        {0: _sharp(0.06), 50: _sharp(0.0)} | {ws: _smooth(0.0) for ws in range(5, 50, 5)},
        # The last qualifying window is not an inlier.
        {0: _sharp(0.0), 45: _sharp(0.0), 50: _smooth(0.15)} | {ws: _smooth(0.0) for ws in range(5, 45, 5)},
        # Only two disjoint inliers: windows 0, 5, 45 and 50 overlap in pairs.
        {0: _sharp(0.0), 50: _sharp(0.0), 5: _smooth(0.0), 45: _smooth(0.0)},
    ],
    ids=["one-anchor", "overlapping-anchors", "short-span", "outlier-anchor", "outlier-last", "two-disjoint"],
)
def test_smooth_windows_are_ignored_unless_every_guard_passes(profiles) -> None:
    with pytest.raises(SyncError, match="Could not verify synchronization"):
        _scripted_windows(profiles)


def test_three_sharp_windows_leave_smooth_windows_out() -> None:
    profiles = {0: _sharp(0.0), 25: _sharp(0.0), 50: _sharp(0.0)} | {ws: _smooth(0.0) for ws in (10, 15, 20, 35, 40)}
    starts, _, residuals = _scripted_windows(profiles)
    assert list(starts) == [0, 25, 50] and residuals == pytest.approx(0.0, abs=1e-9)


def test_smooth_windows_cannot_hide_a_timing_jump_between_pristine_anchors() -> None:
    from fpv_ground_station.sync import _check_residuals

    # Both sharp anchors agree with the clock, but the smooth windows between them are 150 ms off.
    profiles = {0: _sharp(0.006), 50: _sharp(-0.002)}
    profiles |= {ws: _smooth(0.002) for ws in range(5, 25, 5)} | {ws: _smooth(0.15) for ws in range(25, 50, 5)}
    _, _, residuals = _scripted_windows(profiles)
    assert residuals[-6:-1] == pytest.approx(0.15)
    with pytest.raises(SyncError, match="Inconsistent synchronization"):
        _check_residuals(residuals)


def test_smooth_windows_keep_distant_winners_as_contradicting_residuals() -> None:
    from fpv_ground_station.sync import _check_residuals

    profiles = {0: _sharp(0.006), 50: _sharp(-0.002), 10: _smooth(0.002), 20: _smooth(0.002)}
    profiles |= {ws: _plateau_with_distant_peak for ws in (30, 35, 40)}
    starts, _, residuals = _scripted_windows(profiles)
    assert list(starts) == [0, 10, 20, 30, 35, 40, 50]
    assert residuals == pytest.approx([0.006, 0.002, 0.002, 0.6, 0.6, 0.6, -0.002])
    with pytest.raises(SyncError, match="Inconsistent synchronization"):
        _check_residuals(residuals)


@pytest.mark.filterwarnings("error")
def test_smooth_shift_ignores_a_peak_when_the_uniform_grid_has_no_finite_score() -> None:
    from fpv_ground_station.sync import _smooth_shift

    local = np.full(len(WINDOW_SHIFTS), np.nan)
    local[1] = 3.0  # Finite and high, but between the points of the 10 ms grid.
    assert _smooth_shift(local, np.full(len(DISTANT_SHIFTS), np.nan)) is None


def test_find_clock_recovers_smooth_motion_with_two_sharp_bursts() -> None:
    from fpv_ground_station.sync import _Logs

    rng = np.random.default_rng(7)
    t = np.arange(98, 314, 0.0025)

    def motion(n: int) -> np.ndarray:
        kernel = np.hanning(n)
        kernel /= np.linalg.norm(kernel)
        return np.column_stack([np.convolve(rng.normal(size=len(t)), kernel, "same") for _ in range(3)])

    # Smooth motion with sharp bursts at both ends of the flight.
    gyro = motion(401) * 80
    fast = motion(55) * 160
    burst = (t < 104) | (t > 307)
    gyro[burst] = fast[burst]
    flight = SimpleNamespace(t=t, gyro=gyro, start=t[0], end=t[-1])

    times = np.arange(0, 216, 1 / 30)
    times = times[rng.random(len(times)) > 0.15]
    actual = times * 1.001977 + 98.02
    cums = _Logs([flight]).cums[::-1]  # Yaw, pitch, roll for the image dx, dy and rotation.
    rates = np.column_stack([np.diff(np.interp(actual, t, c)) for c in cums]) * [0.8, -0.6, 0.9]
    rates += rng.normal(0, 0.15 * abs(rates) + 0.3)
    flow = np.column_stack([times[:-1], times[1:], rates])

    model = find_clock(flow, [flight], out=lambda _: None)
    for v in (0, 216):
        assert model.to_fc(v) == pytest.approx(v * 1.001977 + 98.02, abs=0.005)

    flow[:, :2] += 0.15 * (flow[:, :2] > 108)
    with pytest.raises(SyncError, match="Inconsistent synchronization"):
        find_clock(flow, [flight], out=lambda _: None)


def test_window_check_drops_isolated_outlier() -> None:
    from fpv_ground_station.sync import _check_residuals

    good = np.array([-0.018, -0.030, -0.008, -0.008, 0.0, -0.002, -0.004, 0.008, -0.012, -0.002, -0.010, 0.020])
    bias, std, worst, outliers = _check_residuals(np.append(good, 0.152))
    assert outliers == 1 and worst <= 0.030 and std < 0.020
    # The windows disagree because the video does not match the logs
    with pytest.raises(SyncError, match=r"10-second window\(s\) agree"):
        _check_residuals(np.array([-0.3, -0.1, 0.0, 0.12, 0.25, -0.2, 0.3, 0.06]))


def test_window_check_measures_outliers_from_the_model() -> None:
    from fpv_ground_station.sync import _check_residuals

    # Real residuals (ms) from a flight: the +52 ms window is exactly 50 ms from the +2 ms median. It must be
    # dropped as an outlier, not kept and then fail the max check.
    ms = [-4, 12, 2, 8, -2, 10, -2, 20, 4, -10, -20, 2, -8, -24, -16, 0, -12, -12, -8, 8,
          -2, 2, 8, 2, 8, 52, 2, 0, 20, 0, 20, 12, 6, 6, 6, 16, 4, -4, 8, 16]
    bias, std, worst, outliers = _check_residuals(np.array(ms) / 1000)
    assert outliers == 1 and worst <= 0.024


def test_window_check_rejects_sustained_time_jump() -> None:
    from fpv_ground_station.sync import _check_residuals

    # Over 80% of windows agree, but a second consistent offset appears at the end.
    with pytest.raises(SyncError, match="change in timing"):
        _check_residuals(np.array([0.0] * 20 + [-0.156, -0.144, -0.136]))
    scattered = np.array(([0.0] * 6 + [-0.144]) * 3)
    assert _check_residuals(scattered)[-1] == 3


@pytest.fixture(scope="module")
def voltage_scenario():
    """Two armings whose motion says nothing, with the voltage that the OSD would show under a known curved clock."""
    rng = np.random.default_rng(11)
    truth = ClockModel(0.0008, 30.0, 4e-6)
    flights = []
    for start, end in ((40, 125), (140, 215)):
        flight = make_flight(start, end - start, rng)
        load = np.repeat(rng.uniform(-0.25, 0.1, end - start + 1), int(RATE))[:len(flight.t)]
        volts = np.linspace(4.0, 3.6, len(flight.t)) + load
        flights.append(replace(flight, osd_volts=ema(volts, flight.t, OSD_VOLTAGE_TAU_S)))
    times = np.arange(0, 200, 1 / 30)
    flow = np.column_stack((times[:-1], times[1:], rng.normal(0, 1, (len(times) - 1, 3))))
    return flights, flow, truth


def displayed(flights, truth, *, jump=0.0, after=math.inf) -> VoltageSample:
    """Read two frames out of three, with a time jump in the recording if requested."""
    times = np.array([i / 30 for i in range(6000) if i % 3])
    fc = truth.to_fc(times) - VOLTAGE_LATENCY_S
    volts = np.full(len(times), 3.7)  # the voltage at rest, which no log covers
    for flight in flights:
        inside = (fc >= flight.start) & (fc <= flight.end)
        volts[inside] = np.interp(fc[inside], flight.t, flight.osd_volts)
    return VoltageSample((0, 0.9, 0.2, 1), (), times + jump * (times > after), np.floor(volts * 100 + 1e-6) / 100)


def test_the_voltage_replaces_an_uncertain_motion(voltage_scenario) -> None:
    flights, flow, truth = voltage_scenario
    observer, view = Collect(), displayed(flights, truth)
    aligned, clock = synchronize(flow, [flights], observer, voltage=view)
    assert aligned is flights
    armed = np.linspace(truth.to_video(flights[0].start), truth.to_video(flights[-1].end), 100)
    assert clock.to_fc(armed) == pytest.approx(truth.to_fc(armed), abs=0.02)
    assert any("Ambiguous synchronization" in message for message in observer.messages)  # why the motion was not used
    assert any("plan D: battery voltage clock" in message for message in observer.messages)
    evidence = observer.items[-1]
    assert isinstance(evidence, VoltageTrace) and evidence.reason is None and evidence.view is view
    logged = np.isfinite(evidence.volts)
    shown = np.interp(evidence.times[logged], view.times, view.volts)
    assert np.median(np.abs(evidence.volts[logged] - shown)) < 0.01
    assert np.nanmax(np.abs(evidence.windows[:, 2])) <= evidence.limit

    with pytest.raises(SyncError, match="Ambiguous synchronization"):
        synchronize(flow, [flights])


@pytest.mark.parametrize(("case", "reason"), [
    ("other flight", "plan D did not apply"),
    ("jump", "plan D did not apply"),
    ("late jump", "first or last window"),
    ("flat", "plan D did not apply"),
    ("few readings", "not readable"),
    ("no voltage in the log", "do not contain the battery voltage"),
])
def test_a_doubtful_voltage_keeps_the_motion_error(voltage_scenario, case, reason) -> None:
    flights, flow, truth = voltage_scenario
    view = displayed(flights, truth)
    if case == "other flight":
        rng = np.random.default_rng(5)
        flights = [replace(f, osd_volts=ema(3.75 + np.repeat(rng.uniform(-0.25, 0.25, 90), int(RATE))[:len(f.t)],
                                            f.t, OSD_VOLTAGE_TAU_S)) for f in flights]
    elif case == "jump":
        view = displayed(flights, truth, jump=1.5, after=60)
    elif case == "late jump":
        view = displayed(flights, truth, jump=1.5, after=truth.to_video(flights[-1].end) - 5)
    elif case == "flat":
        flights = [replace(f, osd_volts=np.full(len(f.t), 3.705)) for f in flights]
        view = displayed(flights, truth)
    elif case == "few readings":
        view = replace(view, times=view.times[:100], volts=view.volts[:100])
    else:
        flights = [replace(f, osd_volts=None) for f in flights]
    messages = []
    with pytest.raises(SyncError, match="Ambiguous synchronization"):
        find_clock(flow, flights, out=messages.append, voltage=view)
    assert sum(reason in message for message in messages) == 1


def test_the_voltage_is_not_used_when_the_motion_is_certain(scenario) -> None:
    flights, rng = scenario
    messages = []
    view = VoltageSample((0, 0, 1, 1), (), np.empty(0), np.empty(0))
    find_clock(make_flow(flights, 0.0019, 12.3, 145, rng), flights, out=messages.append, voltage=view)
    assert not any("plan D" in message for message in messages)
