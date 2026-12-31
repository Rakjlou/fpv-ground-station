"""Keep the cuts that were chosen for the shorts and the compilations, before and after any clip is rendered.

A plan is the list of cuts of a clip. The search of a flight writes one plan per short in flights/shorts/plans/, in a file
named after the SHA-256 of the video. A compilation is a choice of flights by the pilot in flights/compilations/, and gets
its cuts later. The cuts name their clip: its identity finds its MP4 and its upload again, even after a rename or with
other music. So a plan stays as it is until the flight is searched again, or a published clip would lose its line.

The plans of the flights can be computed again, so an unreadable one is ignored. A compilation cannot, and gives an error.
They stay out of the flight records, which other computers may read with an older version.
"""
import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from .config import Config
from .errors import FpvError
from .highlights import Event
from .overlay import FPS
from .state import DIGEST, write_text_atomic

PLAN_VERSION = 1
MIN_SCORE = 3.0             # approved by the pilot: a flight without a better sequence has no short
COMPILATION_SECONDS = 75.0  # about, the last moment is never cut


def clip_identity(kind: str, cuts: Iterable[tuple[str, int, int]]) -> str:
    """Identify a clip by its kind ("sequence" or "compilation") and its cuts: flight, first frame and end frame."""
    return sha256(json.dumps([kind, [list(cut) for cut in cuts]], separators=(",", ":")).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class PlannedCut:
    """A stretch of a flight, on the grid of the source frames."""

    flight: str   # SHA-256 of the source video
    start: float  # seconds in the source video
    end: float
    type: str
    score: float
    events: tuple[Event, ...]

    @classmethod
    def build(cls, flight: str, start: float, end: float, kind: str, score: float, events: Iterable[Event]) -> "PlannedCut":
        first, last = (round(round(seconds * FPS) / FPS, 3) for seconds in (start, end))
        return cls(flight, first, last, kind, round(score, 1), tuple(events))

    @property
    def seconds(self) -> float:
        return self.end - self.start

    @property
    def frames(self) -> tuple[str, int, int]:
        return self.flight, round(self.start * FPS), round(self.end * FPS)


@dataclass(frozen=True)
class FlightPlan:
    """The shorts of a flight. An empty list means that no sequence is good enough."""

    key: str            # versions of the search and digest of the logs, see shorts.signals_key
    seconds: float      # length of the source video
    best: float | None  # highest score of the flight, even below MIN_SCORE
    shorts: tuple[PlannedCut, ...]
    version: int = PLAN_VERSION


@dataclass(frozen=True)
class CompilationPlan:
    name: str                 # of its file and of its MP4
    flights: tuple[str, ...]  # SHA-256 of the videos, in the order of the compilation
    seconds: float = COMPILATION_SECONDS
    cuts: tuple[PlannedCut, ...] | None = None  # None until they are chosen
    version: int = PLAN_VERSION

    @property
    def length(self) -> float | None:
        return sum(cut.seconds for cut in self.cuts) if self.cuts else None


def shorts_dir(cfg: Config, *, vertical: bool = False) -> Path:
    directory = cfg.output_dir / "shorts"
    return directory / "vertical" if vertical else directory


def signals_path(cfg: Config, digest: str) -> Path:
    """Measurements of a flight, made by signals.py."""
    return shorts_dir(cfg) / "cache" / f"{digest}.npz"


def _number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _read_cuts(data: object) -> tuple[PlannedCut, ...]:
    cuts = []
    for entry in data:
        cut = PlannedCut(**entry | {"events": tuple(Event(**event) for event in entry["events"])})
        if (not isinstance(cut.flight, str) or not DIGEST.fullmatch(cut.flight) or not isinstance(cut.type, str)
                or not all(map(_number, (cut.start, cut.end, cut.score))) or not 0 <= cut.start < cut.end
                or not all(isinstance(e.type, str) and _number(e.start) and _number(e.end) for e in cut.events)):
            raise ValueError("invalid cut")
        cuts.append(cut)
    return tuple(cuts)


def _write(path: Path, plan: object) -> None:
    try:
        write_text_atomic(path, json.dumps(asdict(plan), indent=1) + "\n")
    except OSError as exc:
        raise FpvError(f"Cannot write {path}: {exc}") from exc


def _plan_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.json")) if directory.is_dir() else []


def _flight_plans_dir(cfg: Config) -> Path:
    return publications_dir(cfg) / "plans"


def save_flight_plan(cfg: Config, digest: str, plan: FlightPlan) -> None:
    _write(_flight_plans_dir(cfg) / f"{digest}.json", plan)


def load_flight_plans(cfg: Config) -> dict[str, FlightPlan]:
    plans = {}
    for path in _plan_files(_flight_plans_dir(cfg)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            plan = FlightPlan(**data | {"shorts": _read_cuts(data["shorts"])})
            if plan.version == PLAN_VERSION and _number(plan.seconds) and (plan.best is None or _number(plan.best)):
                plans[path.stem] = plan
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            continue
    return plans


def publications_dir(cfg: Config) -> Path:
    """Upload records of the clips, see clip_publication.py."""
    return cfg.flights_dir / "shorts"


def compilation_name(first: str, last: str) -> str:
    """Name a compilation after the folders of its first and last flights."""
    return f"compilation_{first}" + (f"_to_{last}" if last != first else "")


def compilations_dir(cfg: Config) -> Path:
    return cfg.flights_dir / "compilations"


def save_compilation(cfg: Config, plan: CompilationPlan) -> None:
    _write(compilations_dir(cfg) / f"{plan.name}.json", plan)


def load_compilations(cfg: Config) -> list[CompilationPlan]:
    """Return the compilations, the oldest first."""
    plans = []
    for path in _plan_files(compilations_dir(cfg)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cuts = data["cuts"]
            plan = CompilationPlan(**data | {"flights": tuple(data["flights"]),
                                             "cuts": None if cuts is None else _read_cuts(cuts)})
            if (plan.version != PLAN_VERSION or plan.name != path.stem or not _number(plan.seconds) or not plan.flights
                    or not all(isinstance(digest, str) and DIGEST.fullmatch(digest) for digest in plan.flights)):
                raise ValueError("invalid compilation")
        except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
            raise FpvError(f"Cannot read compilation {path}: {exc}.") from exc
        plans.append(plan)
    return plans
