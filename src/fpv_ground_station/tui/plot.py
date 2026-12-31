"""Draw curves and colors with the characters of a terminal. A braille cell holds 2×4 dots."""

import numpy as np
from rich.text import Text

from .widgets import AMBER, BLUE, OSD_WHITE

BRAILLE_BITS = np.array(((1, 8), (2, 16), (4, 32), (64, 128)), np.uint8)
BRAILLE = np.array([chr(0x2800 + dots) if dots else " " for dots in range(256)])


def palette(stops, positions, count):
    """Interpolate hex colors at evenly spaced points along the given stops."""
    colors = [[int(color[i:i + 2], 16) for i in (1, 3, 5)] for color in stops]
    points = np.linspace(0, 1, count)
    channels = np.rint([np.interp(points, positions, channel) for channel in zip(*colors)])
    return tuple("#%02x%02x%02x" % tuple(rgb) for rgb in channels.astype(int).T)


def raster(x, y, width, height):
    """Expand only the visible segments before reducing the dots to braille cells."""

    dots = np.zeros((height, width), bool)
    ok = np.isfinite(x) & np.isfinite(y)
    cols = np.rint(np.clip(np.nan_to_num(x), 0, width - 1)).astype(int)
    rows = np.rint(np.clip(np.nan_to_num(y), 0, height - 1)).astype(int)
    dots[rows[ok], cols[ok]] = True
    pairs = np.flatnonzero(ok[1:] & ok[:-1])
    dx, dy = np.diff(cols)[pairs], np.diff(rows)[pairs]
    count = np.maximum(np.abs(dx), np.abs(dy))
    segments = np.repeat(np.arange(len(pairs)), count)
    fraction = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)) / count[segments]
    col = np.rint(cols[pairs[segments]] + dx[segments] * fraction).astype(int)
    row = np.rint(rows[pairs[segments]] + dy[segments] * fraction).astype(int)
    dots[row, col] = True
    return dots


def bits(dots):
    h, w = dots.shape
    return (dots.reshape(h // 4, 4, w // 2, 2) * BRAILLE_BITS[None, :, None, :]).sum(axis=(1, 3))


def styled(cells, colors):
    """Join consecutive runs so Textual gets one span for each uninterrupted color."""

    result = Text(no_wrap=True, end="")
    start = 0
    for i, color in enumerate(colors):
        if color != colors[start]:
            result.append("".join(cells[start:i]), colors[start])
            start = i
    if len(cells):
        result.append("".join(cells[start:]), colors[start])
    return result


def braille(primary, secondary=None, color=AMBER, other=BLUE, overlap=OSD_WHITE):
    primary = bits(primary)
    if secondary is None:
        return [Text("".join(BRAILLE[row]), color, end="") for row in primary]
    secondary = bits(secondary)
    return [styled(BRAILLE[a | b], np.where(b == 0, color, np.where(a == 0, other, overlap)).tolist())
            for a, b in zip(primary, secondary)]
