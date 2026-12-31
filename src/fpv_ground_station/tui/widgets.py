"""Small terminal widgets for the OSD treatment and fast row selection."""

import numpy as np
from PIL import Image
from rich.text import Text
from textual.binding import Binding
from textual.coordinate import Coordinate
from textual.widgets import Checkbox as TextualCheckbox
from textual.widgets import Button, DataTable, Select, Static

from ..console import format_clock, parse_clock

AMBER, GREEN, RED, MUTED = "#FFBB00", "#5FD38D", "#FF4B3E", "#8B8D8A"
OSD_WHITE, SURFACE = "#ECEAE2", "#1A1C1F"
BLUE = "#6CB6FF"
SIDE_BY_SIDE_ASPECT = 4  # cells of width per row, so a view twice as wide as it is high on screen
# The points of a cell drawn in the front color: top left, top right, bottom left. The bottom right one keeps the
# back color, since swapping the two colors gives the other half of the patterns.
QUADRANTS = " ▘▝▀▖▌▞▛"
QUADRANT_SPLITS = [np.array([i & 1, i & 2, i & 4, 0], bool) for i in range(len(QUADRANTS))]
SECTION = "\0#"  # starts the key of a row that only separates others. No file name can hold it
CLIP_COLORS = (BLUE, "#E58CFF", "#FFB37A", "#7FE0D0")


def gauge(fraction, width, color=AMBER, detail=""):
    done = min(width, round(fraction * width))
    return Text("█" * done, color).append("░" * (width - done) + detail, MUTED)


def checked(value):
    return "■" if value else "□"


def line(text="", id=None, classes=None):
    return Static(text, id=id, classes=classes, markup=False)


def select(id, choices, value):
    options = choices if isinstance(choices, dict) else {name: name for name in choices}
    return Select([(label, key) for key, label in options.items()], value=value, allow_blank=False,
                  type_to_search=False, id=id, compact=True)


def button(text, id, **kwargs):
    return Button(text, id=id, flat=True, compact=True, **kwargs)


def secondary(text, id):
    return button(text, id, classes="secondary")


def table(rows):
    """Lines with a name and a value."""
    return Text("\n").join(Text(f"{name:<11}", MUTED).append_text(
        value if isinstance(value, Text) else Text(value, OSD_WHITE)) for name, value in rows)


def count_label(count, noun):
    return f"{count} {noun}" + ("" if count == 1 else "S" if noun.isupper() else "s")


class Checkbox(TextualCheckbox):
    def render(self):
        return Text(checked(self.value), GREEN if self.value else MUTED).append(" " + self.label.plain)


class Rows(DataTable):
    """Make a single click select a row, even when the cursor started elsewhere."""

    def __init__(self, columns, rows, widths=None, **kwargs):
        super().__init__(show_row_labels=False, cursor_type="row", show_header=any(columns), **kwargs)
        self.headings, self.cells = columns, rows
        self.widths = widths or (None,) * len(columns)
        self.clicked_column = None

    def on_mount(self):
        self.replace(self.cells, columns=True)

    def replace(self, rows, *, columns=False):
        """Show other rows, and also other `columns` if set. Keep the cursor near its place."""
        cursor, self.cells = self.cursor_row, rows
        self.clear(columns=columns)
        if columns:
            for heading, width in zip(self.headings, self.widths):
                self.add_column(heading, width=width)
        for key, cells in rows:
            self.add_row(*cells, key=key)
        if rows:
            self.move_cursor(row=min(cursor, len(rows) - 1), scroll=False)
        self.refresh(layout=True)

    def change(self, rows, *, columns=False):
        """Show these rows. While their keys stay the same, write only the cells that differ."""
        if columns or self.names != [key for key, _ in rows]:
            self.replace(rows, columns=columns)
            return
        for row, ((_, before), (_, after)) in enumerate(zip(self.cells, rows)):
            for column, (old, new) in enumerate(zip(before, after)):
                if old != new:
                    self.update_cell_at(Coordinate(row, column), new, update_width=self.widths[column] is None)
        self.cells = rows

    def get_content_height(self, container, viewport, width):
        # DataTable knows its height only once it is idle, and a layout before that can leave the table hidden.
        return len(self.cells) + self.show_header

    @property
    def names(self):
        return [key for key, _ in self.cells]

    def step(self, delta):
        """Move the cursor to the next row that is not a section, if there is one."""
        row = self.cursor_row + delta
        while 0 <= row < len(self.cells) and self.cells[row][0].startswith(SECTION):
            row += delta
        if 0 <= row < len(self.cells):
            self.move_cursor(row=row)

    def action_cursor_up(self):
        self.step(-1)

    def action_cursor_down(self):
        self.step(1)

    def on_click(self, event):
        row, column = event.style.meta.get("row", -1), event.style.meta.get("column", -1)
        if 0 <= row < self.row_count and column >= 0:
            self.clicked_column = column
            self.move_cursor(row=row, scroll=False)
            self.post_message(self.RowSelected(self, row, self.ordered_rows[row].key))
            event.prevent_default()
            event.stop()


class SyncControl(Static, can_focus=True):
    """Let the same icon or gauge receive mouse and keyboard actions."""

    BINDINGS = [Binding("enter,space", "activate", show=False)]

    def __init__(self, activate, paint, **kwargs):
        super().__init__(**kwargs)
        self.activate, self.paint = activate, paint
        self.available = False

    def allow_focus(self):
        return self.available

    def action_activate(self):
        if self.available:
            self.activate()
            self.paint()

    def on_click(self, event):
        if self.available:
            self.action_activate()
            event.stop()

    def on_enter(self):
        self.paint()

    def on_leave(self):
        self.paint()

    def on_focus(self):
        self.paint()

    def on_blur(self):
        self.paint()


def stacked(width, height):
    """Tell if a picture shows larger above its plot or data than beside them."""
    return width < SIDE_BY_SIDE_ASPECT * height


def thumbnail(source, width, height):
    """Draw a picture with 2×2 points per cell.

    A cell has only two colors, so each one takes the split of its four points that loses the least.
    """
    # A terminal cell is about twice as tall as it is wide.
    width = max(1, min(width, round(height * 2 * source.width / source.height)))
    height = max(1, min(height, round(width * source.height / (2 * source.width))))
    image = np.asarray(source.convert("RGB").resize((2 * width, 2 * height), Image.Resampling.LANCZOS), np.float32)
    points = image.reshape(height, 2, width, 2, 3).transpose(0, 2, 1, 3, 4).reshape(height, width, 4, 3)
    colors, errors = [], []
    for split in QUADRANT_SPLITS:
        front = points[:, :, split].mean(axis=2) if split.any() else np.zeros((height, width, 3), np.float32)
        back = points[:, :, ~split].mean(axis=2)
        drawn = np.where(split[:, None], front[:, :, None], back[:, :, None])
        colors.append(np.concatenate((front, back), axis=2))
        errors.append(((points - drawn) ** 2).sum(axis=(2, 3)))
    best = np.argmin(errors, axis=0)
    colors = np.take_along_axis(np.stack(colors), best[None, :, :, None], axis=0)[0].round().astype(int).tolist()
    result = Text(no_wrap=True)
    for y, row in enumerate(best.tolist()):
        if y:
            result.append("\n")
        for x, split in enumerate(row):
            result.append(QUADRANTS[split], "#%02x%02x%02x on #%02x%02x%02x" % tuple(colors[y][x]))
    return result


class Thumbnail(Static):
    def __init__(self, source=None, **kwargs):
        super().__init__(**kwargs)
        self.source = source
        self.drawn, self.pixels = None, ""

    def show(self, source):
        if source is not self.source:
            self.source = source
            self.refresh()

    def on_resize(self):
        self.refresh()

    def render(self):
        if self.source is None:
            return ""
        if self.size.width and self.size.height and (self.source, self.size) != self.drawn:
            self.drawn = self.source, self.size
            self.pixels = thumbnail(self.source, *self.size)
        return self.pixels


def timeline(saved, width):
    """Show the real source frame ranges saved with the render."""
    plan = saved.timeline
    cuts = plan.cuts
    chapters = {}
    for i, line in enumerate(saved.chapters.splitlines(), 1):
        seconds = parse_clock(line.partition(" ")[0])
        if seconds is None:
            continue
        column = min(width - 1, round(plan.to_source(seconds) * plan.fps * width / plan.n_source))
        chapters[column] = str(i % 10)
    trimmed = (plan.n_source - plan.n_output) / plan.fps
    line = Text("FLIGHT TIMELINE", "bold").append(
        f"  kept {format_clock(round(plan.duration))} · trimmed {format_clock(round(trimmed))}\n")
    for i in range(width):
        frame = i * plan.n_source / width
        if i in chapters:
            line.append(chapters[i], AMBER)
        elif any(start <= frame < end for start, end in cuts):
            line.append("·", MUTED)
        else:
            line.append("█", GREEN)
    line.append("\n").append("█", GREEN).append(" kept  ").append("·", MUTED).append(" trimmed")
    if chapters:
        line.append(f"  {len(chapters)} chapters", AMBER)
    return line
