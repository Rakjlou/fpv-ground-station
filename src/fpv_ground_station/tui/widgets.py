"""Small terminal widgets for the OSD treatment and fast row selection."""

from PIL import Image
from rich.text import Text
from textual.binding import Binding
from textual.widgets import Checkbox as TextualCheckbox
from textual.widgets import DataTable, Static

from ..console import format_clock, parse_clock

AMBER, GREEN, RED, MUTED = "#FFBB00", "#5FD38D", "#FF4B3E", "#8B8D8A"
OSD_WHITE, SURFACE = "#ECEAE2", "#1A1C1F"
BLUE = "#6CB6FF"
CLIP_COLORS = (BLUE, "#E58CFF", "#FFB37A", "#7FE0D0")


def gauge(fraction, width, color=AMBER, detail=""):
    done = min(width, round(fraction * width))
    return Text("█" * done, color).append("░" * (width - done) + detail, MUTED)


def checked(value):
    return "■" if value else "□"


class Checkbox(TextualCheckbox):
    def render(self):
        return Text(checked(self.value), GREEN if self.value else MUTED).append(" " + self.label.plain)


class Rows(DataTable):
    """Make a single click select a row, even when the cursor started elsewhere."""

    def __init__(self, columns, rows, widths=None, **kwargs):
        super().__init__(show_row_labels=False, cursor_type="row", **kwargs)
        self.headings, self.cells = columns, rows
        self.widths = widths or (None,) * len(columns)
        self.clicked_column = None

    def on_mount(self):
        for heading, width in zip(self.headings, self.widths):
            self.add_column(heading, width=width)
        self.replace(self.cells)

    def replace(self, rows):
        """Show other rows and keep the cursor near its place."""
        cursor, self.cells = self.cursor_row, rows
        self.clear()
        for key, cells in rows:
            self.add_row(*cells, key=key)
        if rows:
            self.move_cursor(row=min(cursor, len(rows) - 1), scroll=False)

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


def thumbnail(source, width, height):
    # A terminal cell is about twice as tall as it is wide.
    width = max(1, min(width, round(height * 2 * source.width / source.height)))
    height = max(1, min(height, round(width * source.height / (2 * source.width))))
    image = source.resize((width, 2 * height), Image.Resampling.LANCZOS)
    result = Text(no_wrap=True)
    for y in range(0, image.height, 2):
        for x in range(image.width):
            top, bottom = (image.getpixel((x, row)) for row in (y, y + 1))
            result.append("▀", "#%02x%02x%02x on #%02x%02x%02x" % (*top, *bottom))
        if y + 2 < image.height:
            result.append("\n")
    return result


class Thumbnail(Static):
    def __init__(self, source, **kwargs):
        super().__init__(**kwargs)
        self.source = source
        self.last_size, self.pixels = None, ""

    def on_resize(self):
        self.refresh()

    def render(self):
        if self.source is None:
            return ""
        if self.size.width and self.size.height and self.size != self.last_size:
            self.last_size = self.size
            self.pixels = thumbnail(self.source, *self.size)
        return self.pixels


def timeline(sidecar, width):
    """Show the real source frame ranges saved in the render sidecar."""
    plan = sidecar.timeline
    cuts = plan.cuts
    chapters = {}
    for i, line in enumerate(sidecar.chapters.splitlines(), 1):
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
