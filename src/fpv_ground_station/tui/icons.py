"""Draw device sprites and clockwise arcs with square pixels in terminal cells."""

import math
from functools import lru_cache

from rich.text import Text

from .widgets import AMBER, GREEN

# Two square pixels per terminal cell. Dots preserve the silhouette's margins.
DRONE = """..gggg..........gggg..
.g....g........g....g.
g......g......g......g
g..gg..g......g..gg..g
g..ggg.g......g.ggg..g
g...ggg........ggg...g
.g...ggg.gggg.ggg...g.
..gggg.gggggggg.gggg..
........ggWWgg........
........gggggg........
..gggg.gggggggg.gggg..
.g...ggg.gggg.ggg...g.
g...ggg........ggg...g
g..ggg.g......g.ggg..g
g..gg..g......g..gg..g
g......g......g......g
.g....g........g....g.
..gggg..........gggg.."""
CARD = """....ggggggggg.
...gYYgYYgYYgg
..ggYYgYYgYYgg
.gggYYgYYgYYgg
gggggggggggggg
gggggggggggggg
.ggssssssssssg
.ggssssssssssg
gggsWWWsWWsssg
gggsWsssWsWssg
gggsWWWsWsWssg
gggsssWsWsWssg
gggsWWWsWWsssg
gggssssssssssg
gggssssssssssg
gggggggggggggg
.ssssssssssss."""

PAUSE = """AAA....AAA
AAA....AAA
AAA....AAA
AAA....AAA
AAA....AAA
AAA....AAA
AAA....AAA
AAA....AAA
AAA....AAA
AAA....AAA"""
PLAY = """AA........
AAAA......
AAAAAA....
AAAAAAAA..
AAAAAAAAAA
AAAAAAAAAA
AAAAAAAA..
AAAAAA....
AAAA......
AA........"""
RETRY = """...AAAA....
..AAAAAA..A
.AA....AA.A
AA......AAA
AA....AAAAA
AA.........
AA.......AA
.AA.....AA.
..AAAAAAA..
...AAAAA..."""

INK = {"g": GREEN, "s": "#20634c", "W": "#f0f5ff", "Y": "#ffda80", "A": AMBER}
DIM = {"g": "#67737c", "s": "#39434b", "W": "#939da5", "Y": "#929da7"}
TRACK = "#3A3F45"
RING_COLUMNS, RING_ROWS = 34, 17
THICKNESS = 1.15  # square pixels


@lru_cache(maxsize=7)
def sprite(pattern, connected):
    colors = INK if connected else DIM
    rows = pattern.splitlines()
    if len(rows) % 2:
        rows.append("." * len(rows[0]))
    result = Text(no_wrap=True)
    for y in range(0, len(rows), 2):
        if y:
            result.append("\n")
        for top, bottom in zip(rows[y], rows[y + 1], strict=True):
            if top == ".":
                result.append(" " if bottom == "." else "▄", colors.get(bottom, ""))
            elif bottom == ".":
                result.append("▀", colors[top])
            else:
                result.append("▀", f"{colors[top]} on {colors[bottom]}")
    return result


@lru_cache(maxsize=1)
def ring_cells():
    """Keep the geometry separate so animation only changes the cell colors."""
    cells = {}
    center = (RING_COLUMNS - 1) / 2
    outer = center + .5

    def lit(x, y):
        return outer - THICKNESS <= math.hypot(x - center, y - center) <= outer

    for row in range(RING_ROWS):
        for col in range(RING_COLUMNS):
            top, bottom = lit(col, 2 * row), lit(col, 2 * row + 1)
            if top or bottom:
                angle = math.atan2(col - center, center - 2 * row - .5)
                cells[row, col] = " ▄▀█"[2 * top + bottom], angle / math.tau % 1
    return cells


@lru_cache(maxsize=256)
def ring(icon, live, color, start, end):
    """Embed the sprite inside an arc measured in clockwise turns from the top."""
    lines = sprite(icon, live).split("\n")
    width = lines[0].cell_len
    top, left = (RING_ROWS - len(lines)) // 2, (RING_COLUMNS - width) // 2
    cells = ring_cells()
    result = Text(no_wrap=True)
    for row in range(RING_ROWS):
        col = 0
        while col < RING_COLUMNS:
            if col == left and 0 <= row - top < len(lines):
                result.append_text(lines[row - top])
                col += width
                continue
            glyph, at = cells.get((row, col), (" ", 0))
            result.append(glyph, color if (at - start) % 1 < end - start else TRACK)
            col += 1
        if row < RING_ROWS - 1:
            result.append("\n")
    return result
