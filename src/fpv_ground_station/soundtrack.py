import random

from .errors import FpvError
from .tracks import Track


def useful_duration(tracks: list[Track], crossfade: float) -> float:
    if not tracks:
        return 0.0
    return sum(track.duration for track in tracks) - (len(tracks) - 1) * crossfade


def pick_random(
    tracks: list[Track], duration: float, crossfade: float, rng: random.Random
) -> list[Track]:
    if not tracks:
        raise FpvError("No usable tracks.")

    selected: list[Track] = []
    while useful_duration(selected, crossfade) < duration + 1:
        candidates = tracks
        if selected and len(tracks) > 1:
            candidates = [track for track in tracks if track.file != selected[-1].file]
            if not candidates:
                raise FpvError("tracks.yaml has no track that differs from the previous one.")
        selected.append(rng.choice(candidates))
    return selected


def pick_excerpt(
    tracks: list[Track], duration: float, crossfade: float, rng: random.Random, previous: str | None,
) -> list[Track]:
    """Choose one song for an excerpt, preferring a different song and looping only that song if needed."""
    # Keep the same one-second safety margin as pick_random before relying on a catalog duration.
    if not tracks:
        raise FpvError("No usable tracks.")
    candidates = [track for track in tracks if track.file != previous] or tracks
    long_enough = [track for track in candidates if track.duration >= duration + 1]
    return pick_random([rng.choice(long_enough or candidates)], duration, crossfade, rng)


def pick_loop(
    tracks: list[Track], duration: float, crossfade: float, cursor: int
) -> tuple[list[Track], int]:
    if not tracks:
        raise FpvError("No usable tracks.")

    # Keep a running position so pending renders can compare cursors across wraps.
    selected: list[Track] = []
    while useful_duration(selected, crossfade) < duration + 1:
        selected.append(tracks[cursor % len(tracks)])
        cursor += 1
    return selected, cursor


def pick(
    mode: str,
    tracks: list[Track],
    duration: float,
    crossfade: float,
    rng: random.Random,
    cursor: int = 0,
) -> tuple[list[Track], int]:
    if mode == "random":
        return pick_random(tracks, duration, crossfade, rng), cursor
    if mode == "loop":
        return pick_loop(tracks, duration, crossfade, cursor)
    raise FpvError(f"Unknown audio mode {mode!r}.")
