"""Describe what each crash broke, for the telemetry panels and the message over the video.

The pilot enters the damage: no sensor can tell a broken propeller from a bent motor shaft. Damage adds up during the
video and stays until its end, so two hits on the same part turn it from orange to red. The accelerometer only helps to
find the moment of each crash.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .flightdata import Flight
    from .sync import ClockModel

# Parts that the drone views can color. A corner is its propeller, motor, duct and arm.
CORNERS = ("FL", "FR", "RL", "RR")
PARTS = (*CORNERS, "body", "camera", "antenna")
LEVEL_COLORS = {1: "#FF8C00", 2: "#FF2319"}  # orange, then red
MAX_LEVEL = max(LEVEL_COLORS)

MESSAGE_HOLD_S = 4.0  # Seconds on screen once the whole message is typed.
MESSAGE_CHARS_PER_S = 30
BLINK_S = 2.5  # The parts hit by a crash blink for this long, then keep their color.
BLINK_HALF_PERIOD_S = 0.25
MESSAGE_LIMIT = 90  # Characters, about three lines on the video.

SHOCK_G = 5.0      # Flying stays below it on real flights. Crashes read 5.6 to 15.6 g, hard landings and gate hits too.
SHOCK_GAP_S = 2.0  # The rebounds of a crash count as one shock.


@dataclass(frozen=True)
class Shock:
    time: float  # seconds in the source video
    gforce: float


def find_shocks(flights: "Iterable[Flight]", clock: "ClockModel", duration: float) -> list[Shock]:
    """Return the strongest moment of each shock in the video, in order."""
    peaks = []
    for flight in flights:
        if flight.gforce is None:
            continue
        times = clock.to_video(flight.t)
        hits = (flight.gforce >= SHOCK_G) & (times >= 0) & (times < duration)
        peaks += [Shock(float(t), float(g)) for t, g in zip(times[hits], flight.gforce[hits])]
    shocks: list[Shock] = []
    for peak in sorted(peaks, key=lambda peak: -peak.gforce):
        if all(abs(peak.time - shock.time) >= SHOCK_GAP_S for shock in shocks):
            shocks.append(peak)
    return sorted(shocks, key=lambda shock: shock.time)


@dataclass(frozen=True)
class Crash:
    time: float  # seconds in the source video
    message: str
    damage: Mapping[str, int] = field(default_factory=dict)  # part: number of damages

    @property
    def message_end(self) -> float:
        return self.time + len(self.message) / MESSAGE_CHARS_PER_S + MESSAGE_HOLD_S


def levels_at(crashes: Iterable[Crash], seconds: float) -> dict[str, int]:
    """Return the level of each damaged part, without the parts in the dark half of their blink."""
    levels: dict[str, int] = {}
    for crash in sorted(crashes, key=lambda crash: crash.time):
        age = seconds - crash.time
        if age < 0:
            break
        if age < BLINK_S and int(age / BLINK_HALF_PERIOD_S) % 2:
            continue  # Show the state before this crash.
        for part, count in crash.damage.items():
            levels[part] = min(MAX_LEVEL, levels.get(part, 0) + count)
    return levels


def message_at(crashes: Iterable[Crash], seconds: float) -> tuple[str, int] | None:
    """Return the message on screen and how many of its characters are typed."""
    for crash in sorted(crashes, key=lambda crash: -crash.time):
        if crash.message and crash.time <= seconds < crash.message_end:
            return crash.message, int((seconds - crash.time) * MESSAGE_CHARS_PER_S) + 1
    return None
