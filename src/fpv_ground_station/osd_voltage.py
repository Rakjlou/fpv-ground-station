"""Find the battery voltage of the goggles OSD in the picture, and read it on every frame.

The drone draws "[battery] 3.61v" with a fixed font on a fixed grid, but the pilot chooses where it goes. The battery
outline, the decimal point and the unit never change, so one stencil of these three finds the text anywhere in the
picture. Several sightings at the same place fix the position. From there only three digit cells are left to read.

Every glyph is white with a black outline, over an unknown background. Compare only the pixels of the glyph and of its
outline. The rest of the cell shows the scene and says nothing.

The optical flow already decodes every frame. It passes the full-size pictures here, so the video is read once.
Only voltages below 10 V are supported: Betaflight shows two decimals there, and a single one above.
"""

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .sync_trace import VoltageCrop, VoltageSample

# px, size of the pictures passed to the reader. NTSC pictures end with empty lines.
FRAME_W, FRAME_H = 720, 576
NTSC_H = 480
STENCIL_PATH = Path(__file__).with_name("assets") / "osd_voltage.npz"
BATCH_FRAMES = 30                   # frames read together, and distance between two searches for the position
MIN_TEXT_CORRELATION = 0.6          # at the text. The rest of the picture stays below 0.46 on the reference flights
SAME_PLACE_PX = 3                   # the analog picture moves sideways by a few pixels
SIGHTINGS = 4                       # searches that must agree on the position
CELL_TOP = 7                        # px, top of the digit cells below the top of the stencil
CELL_LEFTS = (29, 77, 101)          # px, units, tenths and hundredths from the left of the stencil
SHIFTS_PX = (-1, 0, 1)              # tried in both directions for each digit
MIN_DIGIT_CORRELATION = 0.6
MIN_DIGIT_MARGIN = 0.04             # over the second best digit
FLAT_VARIANCE = 50                  # gray levels squared, keeps the noise of a flat cell from correlating
UNITS = (2, 3, 4)                   # V, a charged or drained single cell
CENTIVOLTS = np.array([100, 10, 1])
VOLTAGE_LATENCY_S = 0.022           # the picture shows a voltage this much older than the log, on five real flights
VOLTAGE_HALF_STEP = 0.005           # V, the OSD cuts the voltage to 0.01 V instead of rounding it
CROP_MARGIN_PX = 6                  # around the text in the crops kept for display
EXAMPLES = 60                       # crops kept in the final readings, one for each step of the replay
TRIED_PLACES = 8                    # other places kept to show the search


class _Stencils(NamedTuple):
    text: np.ndarray                # uint8, white pixels of the fixed glyphs
    mask: np.ndarray                # uint8, these pixels and their outline
    white: np.ndarray               # float32 (pixels, 10 digits * shifts), 1 on the glyph
    black: np.ndarray               # float32, 1 on its outline
    cell: tuple[int, int]           # px, height and width of a digit cell


@cache
def _stencils() -> _Stencils:
    with np.load(STENCIL_PATH) as data:
        text, outline = data["frame_white"], data["frame_black"]
        digits = data["digits_white"], data["digits_black"]
    white, black = (
        np.concatenate([np.roll(glyphs, (dy, dx), (1, 2)).reshape(len(glyphs), -1)
                        for dy in SHIFTS_PX for dx in SHIFTS_PX]).T.astype(np.float32)
        for glyphs in digits)
    return _Stencils(text.astype(np.uint8) * 255, (text | outline).astype(np.uint8), white, black, digits[0].shape[1:])


def draw_text(image: np.ndarray, volts: str, left: int, top: int) -> None:
    """Write a voltage as the drone does. Tests and demo views use this in place of real pictures."""
    with np.load(STENCIL_PATH) as data:
        frame, outline, digits, edges = (data[key] for key in ("frame_white", "frame_black", "digits_white", "digits_black"))
    text = image[top:top + frame.shape[0], left:left + frame.shape[1]]
    text[outline], text[frame] = 10, 240
    for x, digit in zip(CELL_LEFTS, volts.replace(".", ""), strict=True):
        cell = text[CELL_TOP:CELL_TOP + digits.shape[1], x:x + digits.shape[2]]
        cell[edges[int(digit)]], cell[digits[int(digit)]] = 10, 240


def _text_scores(image: np.ndarray) -> np.ndarray:
    """Correlation of the voltage text with a gray picture, by top and left of the text."""
    stencils = _stencils()
    scores = cv2.matchTemplate(image, stencils.text, cv2.TM_CCOEFF_NORMED, mask=stencils.mask)
    scores[~np.isfinite(scores)] = 0  # a flat area has no correlation
    return scores


def find_text(image: np.ndarray) -> tuple[int, int] | None:
    """Left and top of the voltage text in a gray picture, or None when it is not clearly there."""
    _, best, _, place = cv2.minMaxLoc(_text_scores(image))
    return place if best >= MIN_TEXT_CORRELATION else None


def _other_places(image: np.ndarray, place: tuple[int, int]) -> list[tuple[int, int]]:
    """The places that look most like the text after `place`, without overlap, the least likely first."""
    scores = _text_scores(image)
    height, width = _stencils().text.shape
    places = []
    for _ in range(TRIED_PLACES):
        left, top = place
        scores[max(0, top - height):top + height, max(0, left - width):left + width] = -1
        _, best, _, place = cv2.minMaxLoc(scores)
        if best <= 0:
            break
        places.append(place)
    return places[::-1]


def read_digits(texts: np.ndarray) -> np.ndarray:
    """Read the voltages (centivolts) of a stack of text crops, or -1 where a digit is in doubt."""
    stencils = _stencils()
    height, width = stencils.cell
    cells = np.stack([texts[:, CELL_TOP:CELL_TOP + height, left:left + width] for left in CELL_LEFTS], 1)
    cells = cells.reshape(-1, height * width).astype(np.float32)
    # The correlation of each cell with a white glyph on its black outline, over these pixels only.
    n_white, n_black = stencils.white.sum(0), stencils.black.sum(0)
    n = n_white + n_black
    white, black = cells @ stencils.white, cells @ stencils.black
    variance = cells ** 2 @ (stencils.white + stencils.black) / n - ((white + black) / n) ** 2
    scores = (white / n_white - black / n_black) * np.sqrt(n_white * n_black) / n / np.sqrt(variance + FLAT_VARIANCE)
    scores = scores.reshape(len(texts), len(CELL_LEFTS), len(SHIFTS_PX) ** 2, 10).max(axis=2)
    second, best = np.sort(scores, axis=2)[..., -2:].transpose(2, 0, 1)
    digits = scores.argmax(axis=2)
    sure = ((best >= MIN_DIGIT_CORRELATION) & (best - second >= MIN_DIGIT_MARGIN)).all(axis=1)
    return np.where(sure & np.isin(digits[:, 0], UNITS), digits @ CENTIVOLTS, -1)


def _cut(image: np.ndarray, left: int, top: int, width: int, height: int, margin: int = 0) -> np.ndarray:
    """Copy the text with a margin, repeating the border pixels where the margin leaves the picture."""
    rows = np.clip(np.arange(top - margin, top + height + margin), 0, image.shape[0] - 1)
    columns = np.clip(np.arange(left - margin, left + width + margin), 0, image.shape[1] - 1)
    return image[rows[:, None], columns]


class VoltageReader:
    """Read the voltage from successive gray pictures of FRAME_H x FRAME_W pixels."""

    def __init__(self):
        self.position = None        # left and top of the text (px), once it is certain
        self._picture_h = FRAME_H   # px, without the empty lines
        self._tried = []            # places that looked like the text in the picture that settled the position
        self._sightings = []
        self._pending = []          # (time, text with its margin) of the frames of the current batch
        self._frames = 0
        self._sent = 0              # readings already in a sample
        self._times, self._volts = [], []
        self._crops = []            # one example per batch

    def feed(self, time: float, image: np.ndarray) -> None:
        """Take the next picture. Its buffer is not kept."""
        if self.position is None:
            if self._frames % BATCH_FRAMES == 0:
                self._search(image)
        else:
            left, top = self.position
            height, width = _stencils().text.shape
            self._pending.append((time, _cut(image, left, top, width, height, CROP_MARGIN_PX)))
            if len(self._pending) == BATCH_FRAMES:
                self._read()
        self._frames += 1

    def _search(self, image: np.ndarray) -> None:
        place = find_text(image)
        if place is None:
            return
        height, width = _stencils().text.shape
        # The digits must be readable too, so a look-alike of the fixed glyphs cannot vote.
        if read_digits(_cut(image, *place, width, height)[None])[0] < 0:
            return
        self._sightings.append(place)
        places = np.array(self._sightings)
        near = places[(np.abs(places - place) <= SAME_PLACE_PX).all(axis=1)]
        if len(near) >= SIGHTINGS:
            self.position = tuple(int(value) for value in np.median(near, axis=0))
            self._picture_h = FRAME_H if np.ptp(image[NTSC_H:]) else NTSC_H
            self._tried = _other_places(image, self.position)

    def _read(self) -> None:
        if not self._pending:
            return
        times, crops = zip(*self._pending)
        self._pending = []
        margin = CROP_MARGIN_PX
        values = read_digits(np.stack(crops)[:, margin:-margin, margin:-margin])
        read = np.flatnonzero(values >= 0)
        if len(read):
            self._times.extend(times[i] for i in read)
            self._volts.extend((values[read] / 100).tolist())
            self._crops.append(VoltageCrop(times[read[-1]], self._volts[-1], crops[read[-1]]))

    def sample(self) -> VoltageSample | None:
        """The position and the readings since the previous sample, or None before the position is certain."""
        self._read()
        sample = self._describe(self._sent)
        self._sent = len(self._times)
        return sample

    def readings(self) -> VoltageSample | None:
        """The position and all readings, or None if the voltage was not found."""
        self._read()
        kept = np.unique(np.linspace(0, len(self._crops) - 1, EXAMPLES).round().astype(int)) if self._crops else ()
        return self._describe(0, [self._crops[i] for i in kept])

    def _describe(self, first: int, crops: Sequence[VoltageCrop] = ()) -> VoltageSample | None:
        if self.position is None:
            return None
        left, top = self.position
        height, width = _stencils().text.shape
        box = left / FRAME_W, top / self._picture_h, (left + width) / FRAME_W, (top + height) / self._picture_h
        return VoltageSample(box, tuple(crops), np.array(self._times[first:], dtype=float),
                             np.array(self._volts[first:], dtype=float),
                             tuple((x / FRAME_W, y / self._picture_h) for x, y in self._tried))
