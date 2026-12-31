"""Present the station as one list of flights and keep job state out of the views.

Each flight keeps its line from the import to YouTube. The import and the settings are lines too, and the cursor goes to
the import when a device arrives. The panel shows the line under the cursor. It is built again only when `layout_key`
changes, and painted on every tick. Its first button, also G, does the next step.

The arrows do everything. In the list, Right unfolds a line, then enters its panel. In the panel, Up and Down go through
its controls and Left goes back. A narrow terminal shows only the side that has the focus (`zone`).
The shorts and the compilations are in clip_views.py.
"""

from asyncio import Lock, to_thread
from collections import defaultdict
from functools import partial
from inspect import isawaitable
from itertools import groupby, islice
from pathlib import Path
from time import monotonic

from rich.text import Text
from textual import events, on
from textual.app import App
from textual.binding import Binding
from textual.command import DiscoveryHit, Hit, Provider
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.compose import compose
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import Button, DataTable, Input, RichLog, Select, Static, TextArea

from ..config import DESCRIPTION_LIMIT, TITLE_LIMIT, render_title
from ..console import format_clock
from ..damage import LEVEL_COLORS, MESSAGE_LIMIT, PARTS
from ..errors import FpvError
from ..importer import Device as ImportDevice, Phase
from .clip_views import COMPILATIONS_ROW, FLIGHTS_ROW, FOLDED, PUBLISHED_ROW, SECTION_ROWS, TODO_ROW, UNFOLDED, ClipViews
from .model import (ALL_CLIPS, PANELS, PUBLISHABLE, RENDERABLE, TICKABLE, VISIBILITIES, ClipRecord, Status, Templates,
                    metadata_error, time_label)
from .scope import SyncReplay, SyncScope, played
from .preview import RenderPreview
from .station import EVENT_LIMIT, SYNC_NAMES, Station
from .widgets import (AMBER, CLIP_COLORS, GREEN, MUTED, OSD_WHITE, RED, SURFACE,
                      Checkbox, Rows, SyncControl, Thumbnail, button, checked, count_label, gauge, line, secondary,
                      select, table, timeline)

DEVICE_WARNINGS = {
    (): "",
    (ImportDevice.CARD,): "Do not remove the SD card.",
    (ImportDevice.DRONE,): "Do not unplug the drone.",
    (ImportDevice.CARD, ImportDevice.DRONE): "Do not unplug the drone or remove the SD card.",
}
SYNC_SYMBOLS = {"pause": "‖", "resume": "▶", "retry": "↻"}
STEP_NAMES = {"FRAMES": "Rendering", "COPY": "Rendering", "UPLOAD": "Uploading", "DECODE LOGS": "Reading logs",
              "CLIP": "Rendering", "HIGHLIGHTS": "Finding shorts", "SOUNDTRACK": "Adding music"}
IMPORT_ROW, SETTINGS_ROW = "\0import", "\0settings"  # keys of these two lines. No file name can hold this character
MIN_COLUMNS, MIN_ROWS = 72, 20  # below, the station shows only a message
TWO_PANELS = 100                # terminal width from which the list and the panel stand side by side
ROOMY = 120
LIST_WIDTHS = {TWO_PANELS: 55, ROOMY: 64}  # columns of the list beside the panel
LIST_COLUMNS = (1, 16, 6, 4)    # tick, name, time and number. The state takes the rest
LIST_EDGES = 12                 # columns of the list for the space around the cells, the cursor bar and the scroll bar
GO_FIRST = ("import", "importing", "review")  # panels where Enter must do the main action or nothing
PANEL_TABLES = {"link": "#logs", "damage": "#crashes"}  # what gets the cursor when these panels open
STATIC_LINES = ("too-small", "warning", "youtube", "go", "event-last", "keys")
FIELDS = (Input, TextArea)
GO_GUARD_SECONDS = .6
REPAINT_SECONDS = .25  # without a new size, the user has stopped resizing the window
AUTO_WARNING = """When the drone and an SD card with one new video are connected, Auto works alone:

1. It copies and verifies the video and the logs.
2. It ERASES the SD card video and the flash of the drone.
3. It renders the flight and publishes it as PUBLIC / {}.

It goes on with each next flight, until you turn it off or quit."""
HELP = """Up / Down  Move in the list or in the panel
Right / Enter  Unfold a line (Right), then open its panel
Left / Esc  Go back to the list, fold, or go up to the title
Enter  Do the action under the cursor
Tab / Shift+Tab  Go through all the controls

Letters are shortcuts, never needed:
G  Do the main action of the panel, also for all ticked flights
I  Go to the import, then import   S  Settings
Space  Tick a flight or a clip   Ctrl+A  Tick all clips
H  Show or hide the lines under a title, a flight or a compilation
M  Make a compilation of the ticked published flights
V  Watch the render in full width, replay its sync, or play a short
K  Link logs   N  Render without telemetry   C  Crash damage
E  Edit the title   R  Render again   D  Archive
O  Open on YouTube   L  Job log
A  Auto: verify, erase clips + flash, render and publish publicly
Esc in the list  Stop the job on screen
Ctrl+Q / Ctrl+C  Quit   Ctrl+P  Command palette"""


def part_button(part):
    widget = button(part, f"part-{part}", classes="part")
    widget.active_effect_duration = 0  # Textual ignores clicks during the effect, so a double click would count once
    return widget


def split(left, right, id=None):
    return Horizontal(Vertical(*left, classes="left"), Vertical(*right, classes="right"),
                      id=id, classes="split")


def import_caption(station, plan):
    if not plan.clips:
        return "Import"
    return f"Import {count_label(len(plan.clips), 'clip')}" + (" + blackbox" if plan.flash_size else "")


def import_outcome(plan):
    """Say what happens to the originals after a verified import."""
    if plan.erase:
        flash = " and the flash" if plan.erase_flash else ". Keeps the flash" if plan.flash_size else ""
        return f"Then erases the copied clips{flash}."
    return "Then erases the flash. Keeps the clips." if plan.erase_flash else "Keeps the originals."


def typed(field):
    return field.value if isinstance(field, Input) else field.text


class Confirm(ModalScreen[bool]):
    BINDINGS = [Binding("escape", "dismiss(False)", show=False)]

    def __init__(self, title, copy, accept="Close", cancel=True):
        super().__init__()
        self.heading, self.copy, self.accept, self.cancel = title, copy, accept, cancel

    def compose(self):
        with Vertical(id="confirm-dialog" if self.cancel else "help-dialog"):
            yield line(self.heading, classes="section")
            yield VerticalScroll(line(self.copy), id="confirm-copy", classes="gap")
            with Horizontal(classes="dialog-buttons"):
                if self.cancel:
                    yield secondary("Cancel", "cancel")
                yield button(self.accept, "confirm")

    def on_mount(self):
        self.query_one("#cancel" if self.cancel else "#confirm").focus()

    def on_button_pressed(self, event):
        self.dismiss(event.button.id == "confirm")


class TemplateDialog(ModalScreen[Templates | None]):
    BINDINGS = [Binding("escape", "leave", priority=True, show=False)]

    def __init__(self, station, recording):
        super().__init__()
        self.station, self.recording = station, recording
        self.target = "template-title"

    def compose(self):
        templates = self.station.templates
        with Vertical(id="templates-dialog"):
            yield split([
                line("TITLE TEMPLATE", classes="section"),
                Input(templates.title, id="template-title", compact=True),
            ], [line("DESCRIPTION TEMPLATE", classes="section"),
                TextArea(templates.description, id="template-description", compact=True)])
            yield line(f"PREVIEW · {self.recording.name}", classes="section gap")
            yield VerticalScroll(line(id="template-preview"), id="template-sample")
            with Horizontal(classes="chips"):
                for name in ("n", "tracklist", "flight_time", "chapters"):
                    yield secondary("{" + name + "}", "chip-" + name)
            yield line(id="template-error")
            with Horizontal(classes="dialog-buttons"):
                yield secondary("Cancel", "cancel")
                yield button("Save templates", "save")

    def on_mount(self):
        self.refresh_preview()

    def on_descendant_focus(self, event: events.DescendantFocus):
        if isinstance(event.widget, FIELDS):
            self.target = event.widget.id

    @on(Input.Changed)
    @on(TextArea.Changed)
    def refresh_preview(self):
        self.draft = Templates(self.query_one(Input).value, self.query_one(TextArea).text)
        try:
            title, description = (self.station.text(self.recording, field, self.draft)
                                  for field in (True, False))
            self.query_one("#template-preview", Static).update(f"{title}\n\n{description}")
            error = metadata_error(title, description)
        except FpvError as exc:
            error = str(exc)
        self.query_one("#template-error", Static).update(Text(error, RED))
        self.query_one("#save", Button).disabled = bool(error)

    def action_leave(self):
        if isinstance(self.focused, FIELDS):
            self.query_one("#cancel").focus()
        else:
            self.dismiss(None)

    def on_button_pressed(self, event):
        name = event.button.id
        if name.startswith("chip-"):
            target = self.query_one(f"#{self.target}")
            value = "{" + name[5:] + "}"
            if isinstance(target, Input):
                target.insert_text_at_cursor(value)
            else:
                target.insert(value, target.cursor_location)
            target.focus()
        else:
            self.dismiss(self.draft if name == "save" else None)


def duration(seconds):
    return "—" if seconds is None else format_clock(round(seconds))


def time_left(meter):
    return "" if meter.remaining is None else f" · {duration(meter.remaining)} left"


def step_name(step):
    return STEP_NAMES.get(step.name, step.name.capitalize())


def transfer(meter):
    if not meter.rate:
        return ""
    rate = meter.rate
    speed = f"{rate / 1000:.0f} KB/s" if rate < 1e6 else f"{rate / 1e6:.1f} MB/s"
    if meter.amount >= meter.total:
        return f"  AVG {speed}"
    return f"  {speed}  ETA {duration(meter.remaining)}"


class StationCommands(Provider):
    def commands(self):
        app = self.app
        yield "Import", app.action_import
        yield "GO", app.action_go
        for label, action in app.context_actions().values():
            yield label, partial(app.action_context, action)

    async def discover(self):
        for label, callback in self.commands():
            yield DiscoveryHit(label, callback)

    async def search(self, query):
        matcher = self.matcher(query)
        for label, callback in self.commands():
            if score := matcher.match(label):
                yield Hit(score, matcher.highlight(label), callback)


class GroundStationApp(ClipViews, App[None]):
    TITLE = "FPV Ground Station"
    CSS_PATH = "app.tcss"
    AUTO_FOCUS = None
    HORIZONTAL_BREAKPOINTS = [(0, "-one"), (TWO_PANELS, "-two"), (ROOMY, "-roomy")]
    COMMANDS = {StationCommands}
    BINDINGS = [
        *(Binding(str(i), f"assign({i})", show=False) for i in range(10)),
        # Before the controls, which use some of these keys. check_action leaves them what they need.
        *(Binding(key, f"move('{key}')", show=False, priority=True) for key in ("up", "down", "left", "right")),
        # `context_actions` has the names that the user sees.
        *(Binding(key, action, show=False) for key, action in (
            ("i", "import"), ("g", "go"), ("a", "auto"), ("l", "log"), ("question_mark", "help"))),
        *(Binding(key, f"context('{action}')", show=False) for key, action in (
            ("space", "toggle"), ("ctrl+a", "all"), ("k", "link"), ("x", "unassign"), ("u", "undo"), ("b", "every"),
            ("n", "plain"), ("c", "damage"), ("e", "edit"), ("r", "reroll"), ("o", "open"), ("v", "watch"),
            ("s", "settings"), ("d", "archive"), ("h", "fold"), ("m", "compile"),
            # The same keys on a short or a compilation. Only the actions on offer are active.
            ("r", "rerender"), ("o", "open-clip"), ("v", "play"), ("d", "delete-compilation"),
        )),
        Binding("ctrl+q,ctrl+c", "quit", show=False, priority=True),
        Binding("escape", "leave", show=False, priority=True),
    ]

    def __init__(self, config_path: Path, *, station: Station | None = None):
        super().__init__()
        self.config_path = config_path
        self.station = station if station is not None else Station(config_path)
        self.register_theme(Theme("osd", AMBER, warning=AMBER, error=RED, success=GREEN,
                                  accent=AMBER, foreground=OSD_WHITE, background="#121315",
                                  surface=SURFACE, panel="#24272B", variables={
                                      "text-muted": MUTED, **{f"damage-{n}": c for n, c in LEVEL_COLORS.items()}}))
        self.theme = "osd"
        self.log_open = False
        self.draw_lock = Lock()
        self.painted = {}
        self.log_count = 0
        self.focus_name = ""       # key of the line on screen. An unknown one stands for the first flight
        self.folded = set()        # titles that hide their lines
        self.zone = "list"         # or "panel": the side that has the focus
        self.settings_from = ""    # the line to go back to
        self.repaint = None        # timer of the paint that follows a resize
        self.placed = None         # the line of the last paint, and its row
        self.connected = set()     # devices seen on the last tick, to notice a new one
        self.panel = ""            # "link", "damage" or "review" while one of them covers the flight
        self.wide = False          # the live view of a render covers the list
        self.saving_links = False
        self.follow_import = False
        self.followed_auto = self.followed_batch = self.followed_render = None
        self.go_guard = 0.0
        self.named, self.suffixes = [], {}  # the flights that flight_name knows, and what tells them apart
        self.body_key = None
        self.body_place = None, ""  # mode and subject of the panel

    def compose(self):
        yield line(id="too-small")
        with Horizontal(id="header"):
            yield line("FPV GROUND STATION", id="app-title")
            yield line(id="warning")
            yield line(id="youtube")
        with Horizontal(id="body"):
            yield Rows(("",) * (len(LIST_COLUMNS) + 1), [], widths=self.list_columns, id="flights")
            with Vertical(id="right"):
                yield button("", "go")
                yield VerticalScroll(id="detail", can_focus=False)
        yield line(id="event-last")
        yield RichLog(id="event-log", max_lines=EVENT_LIMIT, min_width=1, wrap=True, auto_scroll=False)
        yield line(id="keys")

    async def on_mount(self):
        self.query_one("#event-log").display = False
        self.focus_list()
        self.station.start()
        self.station.tick()
        await self.redraw()
        self.set_interval(.08, self.tick)

    async def on_unmount(self):
        await to_thread(self.station.close)

    async def tick(self):
        if not self.is_running:
            return
        s = self.station
        s.tick(allow_flow=not isinstance(self.screen, ModalScreen))
        if s.stopping and s.settled:
            self.exit()
            return
        if isinstance(self.screen, ModalScreen):
            return
        typing = isinstance(self.focused, FIELDS)  # the panel stays on what the user edits
        connected = {device for device in ImportDevice if s.connected(device)}
        if connected - self.connected and not (self.panel or self.wide or s.importing or typing
                                               or self.mode == "settings" and self.zone == "panel"):
            self.open_import()
        self.connected = connected
        if self.saving_links and "link" not in s.working:
            self.saving_links = False
            if s.links is None:
                self.close_panel()
        if not typing:
            self.follow_jobs()
        if self.wide and not self.live_record:
            self.show_zone("list")
        if not s.batch:
            if self.panel == "review":
                s.prepare_publish(next((r for r in self.publish_batch if r.status == Status.RENDERED), None))
            else:
                s.prepare_publish(self.record)
                s.desk.prepare(self.shown_clip)
        self.follow_sent()
        await self.redraw()

    def follow_jobs(self):
        """Move to what the station does next, unless the user looks at something else."""
        s = self.station
        if s.auto_job is not self.followed_auto:
            self.followed_auto = s.auto_job
            if s.auto_job:
                self.show_import_row()
        if self.follow_import and not self.linking:
            self.follow()
        rendering = s.active(Status.RENDERING)
        if rendering is not self.followed_render:
            if rendering and self.followed_render and self.focus_name == self.followed_render.name:
                self.focus_name = rendering.name
            if rendering:
                self.followed_render = rendering
        current = s.batch[0] if s.batch else None
        if current is not self.followed_batch:
            self.followed_batch = current
            if current:  # if the batch stops here, the user must see why
                self.focus_name = current.name

    def follow(self):
        """Stay on an import until its flight is in the list, then on its logs if they need links."""
        s, job = self.station, self.station.import_job
        if not job.done:
            return
        if job.error or not job.folders:
            self.follow_import = False
            self.open_import()
        elif records := self.imported_records:
            self.focus_name = records[0].name
            if records[0].status == Status.LINK and s.can_link(records[0]):
                self.panel = "link"
                self.guard_go()
                s.inspect_links(records[0])
            else:
                self.follow_import = False

    @property
    def imported_records(self):
        folders = self.station.import_job.folders
        return [r for r in self.station.recordings if (r.source.folder if r.source else r.folder) in folders]

    def open_import(self):
        """Go to the import. The focus reaches its button once it can import, so Enter is enough."""
        self.panel, self.focus_name = "", IMPORT_ROW
        self.wide = False
        self.guard_go()
        self.show_zone("panel")

    def show_import_row(self):
        self.panel, self.follow_import, self.focus_name = "", True, IMPORT_ROW

    def guard_go(self):
        """The main action changes by itself. A key that the user is pressing now must not import, erase or publish."""
        self.go_guard = monotonic() + GO_GUARD_SECONDS

    # The two sides and the cursor

    @property
    def one_panel(self):
        return self.size.width < TWO_PANELS

    @property
    def too_small(self):
        return self.size.width < MIN_COLUMNS or self.size.height < MIN_ROWS

    @property
    def list_width(self):
        return next((LIST_WIDTHS[limit] for limit in (ROOMY, TWO_PANELS) if self.size.width >= limit), self.size.width)

    @property
    def list_columns(self):
        """Widths of the columns. The state gets what the others leave."""
        return (*LIST_COLUMNS, max(0, self.list_width - sum(LIST_COLUMNS) - LIST_EDGES))

    def on_resize(self):
        # Textual runs this before its own handler, thus self.size is still the size before
        self.call_next(self.follow_size)
        if self.repaint:
            self.repaint.stop()
        self.repaint = self.set_timer(REPAINT_SECONDS, self.paint_all)

    def paint_all(self):
        """Write the whole screen again.

        A terminal moves or erases what it shows when its window changes. Textual writes only what changed in its layout,
        thus nothing after a fast return to the same size, and the screen stays broken.
        """
        self.screen.refresh()

    def follow_size(self):
        if self.query("#right"):  # the first size can come before the widgets
            self.show_zone(self.zone)

    def show_zone(self, zone):
        """Show the side that gets the focus. Without a focus, `draw` then puts it there."""
        table, right = self.query_one("#flights"), self.query_one("#right")
        moves = zone != self.zone
        self.zone = zone
        self.wide = self.wide and zone == "panel"  # the list takes its place back
        self.screen_stack[0].set_class(self.too_small, "-tiny")
        table.styles.width = self.list_width
        table.display = not self.wide and (zone == "list" or not self.one_panel)
        right.display = zone == "panel" or not self.one_panel
        if moves and not isinstance(self.screen, ModalScreen):
            self.screen.set_focus(None)

    def focus_list(self):
        self.show_zone("list")
        self.cursor_to(self.query_one("#flights"))

    @property
    def controls(self):
        """What the cursor can reach in the panel, from top to bottom."""
        detail = self.query_one("#detail")
        return [w for w in self.query_one("#right").query("*") if w.focusable and w.display and w is not detail
                and not isinstance(w.parent, Select)]

    def focus_panel(self):
        """Go to the main action, or else to the first control. A panel without any keeps the focus itself."""
        self.show_zone("panel")
        go, detail = self.query_one("#go"), self.query_one("#detail")
        if go.focusable:
            target = go
        elif self.mode in GO_FIRST or not self.controls:
            detail.can_focus = True
            target = detail
        else:
            target = self.controls[0]
        self.cursor_to(target)

    def cursor_to(self, widget, scroll=False):
        # Not widget.focus(), which acts later: `draw` must know at once that something has the focus.
        self.screen.set_focus(widget, scroll_visible=scroll)

    def on_descendant_focus(self, event: events.DescendantFocus):
        widget, detail = event.widget, self.query_one("#detail")
        if widget is not detail:
            detail.can_focus = False
        if widget.id == "flights":
            self.zone = "list"
        elif self.query_one("#right") in widget.ancestors:
            self.zone = "panel"
        if isinstance(widget, FIELDS) or isinstance(widget.parent, Select):
            self.follow_import = False

    def can_move(self, key):
        """An arrow moves the cursor, unless the control under it needs this arrow."""
        widget = self.focused
        if widget is None or self.query_one("#right") not in widget.ancestors:
            return widget is not None and widget.id == "flights" and key in ("left", "right")
        if isinstance(widget.parent, Select):  # its open list
            return False
        if isinstance(widget, Input):
            return key in ("up", "down") or key == "left" and widget.cursor_position == 0
        if isinstance(widget, TextArea):
            return {"up": widget.cursor_at_first_line, "down": widget.cursor_at_last_line,
                    "left": widget.cursor_location == (0, 0)}.get(key, False)
        if isinstance(widget, DataTable):
            return {"up": widget.cursor_row <= 0, "down": widget.cursor_row >= widget.row_count - 1}.get(key, True)
        if widget.id == "detail":  # it scrolls
            return key == "left" or key == "down" and bool(self.controls)
        return True

    async def action_move(self, key):
        if self.focused.id == "flights":
            if key == "right" and self.unfolds or key == "left" and self.folds:
                self.fold()
            elif key == "right":
                self.focus_panel()
            elif parent := self.parent_line:
                self.focus_name = parent
        elif target := self.neighbour(key):
            self.cursor_to(target, scroll=True)
            if isinstance(target, DataTable) and target.id != "crashes":  # a crash that is selected stays selected
                target.move_cursor(row=0 if key == "down" else target.row_count - 1)
        elif key == "left":
            self.focus_list()
        await self.redraw()

    def neighbour(self, key):
        """The nearest control in this direction."""
        here = self.focused.region
        others = [(w, w.region) for w in self.controls if w is not self.focused]
        if key in ("left", "right"):
            side = -1 if key == "left" else 1
            row = [(abs(r.x - here.x), i) for i, (_, r) in enumerate(others) if r.y == here.y and (r.x - here.x) * side > 0]
        else:
            side = -1 if key == "up" else 1
            row = [(abs(r.y - here.y), abs(r.x - here.x), i) for i, (_, r) in enumerate(others) if (r.y - here.y) * side > 0]
        return others[min(row)[-1]][0] if row else None

    def key_hints(self, can_go):
        """The keys that work now, the most useful first."""
        focused = self.focused
        if isinstance(focused, FIELDS):
            hints = [("↑↓", "Move"), ("Esc", "Done")]
        elif self.zone == "panel":
            enter = "Open" if isinstance(focused, Select) else "Tick" if isinstance(focused, Checkbox) else "Do it"
            hints = [("↑↓", "Move"), ("Enter", enter), ("Esc", "Close") if self.panel else ("←", "Back to the list")]
        else:
            hints = [("↑↓", "Move"), ("→", "Unfold" if self.unfolds else "Open")]
            if self.folds or self.parent_line:
                hints.append(("←", "Fold" if self.folds else "Up"))
        if not isinstance(focused, FIELDS):
            names = {"space": "Space", "all": "Ctrl+A"}
            if can_go:
                hints.append(("g", "Go"))
            hints += [(names.get(key, key), label) for key, (label, _) in self.context_actions().items()]
        text, last = Text(), Text(" ?", f"bold {AMBER}").append(" Keys", MUTED)
        for key, label in hints:
            hint = Text(f" {key}", f"bold {AMBER}").append(f" {label} ", MUTED)
            if text.cell_len + hint.cell_len + last.cell_len > self.size.width - 2:
                break
            text.append_text(hint)
        return text.append_text(last)

    @property
    def todo(self):
        """Unpublished flights, the most recent first."""
        return [r for r in reversed(self.station.recordings) if r.status != Status.PUBLISHED]

    @property
    def published(self):
        """Published flights, the highest number first."""
        return sorted((r for r in self.station.recordings if r.status == Status.PUBLISHED), key=lambda r: -r.number)

    @property
    def sections(self):
        """The titles in the list, with their name and what they hold."""
        sections = {FLIGHTS_ROW: ("TO DO", self.todo), TODO_ROW: ("SHORTS TO DO", self.desk.todo),
                    COMPILATIONS_ROW: ("COMPILATIONS", self.desk.compilations), PUBLISHED_ROW: ("PUBLISHED", self.published)}
        return {key: value for key, value in sections.items() if value[1] or key == FLIGHTS_ROW}

    fixed_rows = IMPORT_ROW, SETTINGS_ROW

    @property
    def section(self):
        """The title under the cursor."""
        name = self.focus_name
        return name if name in SECTION_ROWS and name in self.sections else ""

    @property
    def landing(self):
        """An import runs, or its flight is not in the library yet."""
        s = self.station
        return s.importing or bool(self.follow_import and s.import_job and s.import_job.done and s.import_job.folders
                                   and not self.imported_records)

    @property
    def record(self):
        """The flight on screen."""
        if self.focus_name in self.fixed_rows or self.section or self.clip_item:
            return None
        if self.member:
            return self.member
        s = self.station
        return s.get(self.focus_name) or s.active(Status.RENDERING) or next(iter(self.todo or self.published), None)

    @property
    def subject(self):
        """Key of the line whose panel is on screen."""
        if item := self.clip_item:
            return item.key
        if self.section or self.focus_name == SETTINGS_ROW:
            return self.focus_name
        return self.record.name if self.record else IMPORT_ROW

    @property
    def shown_line(self):
        """Key of the line under the cursor. A short can have two lines, and so can a flight with a compilation."""
        return self.focus_name if self.clip_item or self.member else self.subject

    @property
    def live_record(self):
        r = self.record
        return r if r and r.status == Status.RENDERING else None

    def batch(self, statuses):
        """The ticked flights in these statuses, the oldest first, or else the flight on screen."""
        ticked = [r for r in self.station.recordings if r.selected and r.status in statuses]
        r = self.record
        return ticked or ([r] if r and r.status in statuses else [])

    @property
    def publish_batch(self):
        if self.panel == "review":  # only the ticked ones, so that Space can leave out the last one too
            return [r for r in self.station.recordings if r.selected and r.status in PUBLISHABLE]
        return self.batch(PUBLISHABLE)

    def show_preview(self, record):
        if not record or record.render_frame is None:
            return False
        return played(record.trace.later, self.station.clock())

    @property
    def mode(self):
        """What the panel on the right shows."""
        s = self.station
        if not s.cfg or s.config_error:
            return "config"
        if self.panel:
            return self.panel
        if self.focus_name == SETTINGS_ROW:
            return "settings"
        if item := self.clip_item:
            return "short" if isinstance(item, ClipRecord) else "compilation"
        if self.section:
            return "todo" if self.on_todo else "section"
        if self.record:
            return "flight"
        return "importing" if self.landing else "import"

    def layout_key(self):
        s, mode = self.station, self.mode
        if mode == "config":
            return mode, s.config_error
        if mode == "link":
            return mode, id(s.links), s.link_error, "link" in s.working
        if mode == "damage":
            return mode, s.damage and (s.damage.name, len(s.damage.crashes)), s.damage_error, "damage" in s.working
        if mode == "settings":
            return (mode, s.authorized, s.youtube.detail, s.playlist_label, tuple(s.playlists.items()),
                    s.cfg.overlay_style, s.cfg.trim_idle, s.auto_render, s.auto, "account" in s.working)
        if mode == "import":
            return mode, bool(s.clips)
        if mode == "section":
            return mode, self.section
        if mode == "review":
            return mode, tuple((r.name, r.status, r.visibility) for r in self.publish_batch)
        if mode == "flight":
            r = self.record
            return (mode, r.name, r.status, self.one_panel, r.sync_failed, bool(r.trace), r.trace.has_replay, self.show_preview(r),
                    id(r.preview), r.pending, bool(s.batch), s.auto, s.can_link(r), self.archive_target is r,
                    s.can_damage(r), len(s.crashes(r)), r.publish.error if r.publish else "", *self.shorts_key(r))
        if mode in ("short", "compilation"):
            return mode, *self.clip_layout(self.clip_item)
        if mode == "todo":
            return mode, bool(self.unsent)
        return mode,

    def set_text(self, id, value, *, layout=False):
        before = self.painted.get(id)
        if before != value:
            layout = layout or before is None or str(before).count("\n") != str(value).count("\n")
            self.painted[id] = value
            self.query_one("#" + id, Static).update(value, layout=layout)

    def set_label(self, id, value):
        if self.painted.get(id) != value:
            self.painted[id] = value
            button = self.query_one("#" + id, Button)
            button.label = value
            button.refresh(layout=True)  # a new label alone keeps the old width

    async def redraw(self):
        # The timer and an input handler can both try to mount a view.
        async with self.draw_lock:
            if not self.is_running or isinstance(self.screen, ModalScreen):
                return
            await self.draw()

    async def draw(self):
        self.follow_cursor()
        key = self.layout_key()
        if key != self.body_key:
            detail, place = self.query_one("#detail"), (key[0], self.subject)
            entering, same = key[0] != self.body_place[0], place == self.body_place
            inside = self.focused is not None and detail in self.focused.ancestors
            held = self.hold_focus() if inside and same else None
            scroll = detail.scroll_y if same else 0
            self.body_key, self.body_place = key, place
            if inside:
                self.screen.set_focus(None)  # leave the widgets that go away. No key can arrive before the end of this method
            await detail.remove_children()
            if not self.is_running:
                return
            await detail.mount_all(compose(detail, getattr(self, f"{key[0]}_view")()))
            if not self.is_running or isinstance(self.screen, ModalScreen):
                return
            for field in detail.query("Input, TextArea, Select"):
                # Its messages can arrive after the cursor moved to another line. They must still change this one.
                field.owner = self.subject
                if isinstance(field, FIELDS):
                    field.saved = typed(field)
            self.call_after_refresh(detail.scroll_to, y=scroll, animate=False)
            for id in [id for id in self.painted if id not in STATIC_LINES]:
                del self.painted[id]
            table = self.query_one_optional(PANEL_TABLES[self.panel]) if self.panel in PANEL_TABLES else None
            if table:
                if self.panel == "damage":
                    table.move_cursor(row=self.station.damage.index)
                self.show_zone("panel")
                self.cursor_to(table)
            elif held:
                held()
            elif entering and self.panel:
                self.show_zone("panel")
            self.follow_cursor()
            if key != self.layout_key():
                self.body_key = None
                return
        self.paint_header()
        self.paint_flights()
        caption, action = self.go_state()
        go = self.query_one("#go")
        go.display = bool(caption)
        self.set_label("go", f"▶ {caption}" if action else caption)
        go.disabled = action is None or self.station.stopping
        s = self.station
        message = s.flow_error or s.events[-1]
        if s.auto and not s.auto_job:
            message = f"Auto · verified erase → sync → render → PUBLIC / {s.playlist_label}"
        self.set_text("event-last", message)
        if self.log_open and self.log_count != s.event_count:
            self.paint_events()
        self.paint_detail()
        self.paint_focus()
        self.set_text("keys", self.key_hints(action is not None))

    def paint_focus(self):
        """Never leave the user without a cursor."""
        if self.too_small:
            self.set_text("too-small", Text("The window is too small.\n", f"bold {AMBER}").append(
                f"Now {self.size.width}×{self.size.height}. It needs {MIN_COLUMNS}×{MIN_ROWS}. The jobs go on.", MUTED), layout=True)
        elif self.focused is None:
            self.focus_panel() if self.zone == "panel" else self.focus_list()
        elif self.focused.id == "detail" and (self.query_one("#go").focusable or self.controls and self.mode not in GO_FIRST):
            self.guard_go()
            self.focus_panel()

    def hold_focus(self):
        """Remember the widget that has the focus, before its panel is built again. Return what gives the focus back.

        Without this the focus goes to the list, and the next letters of a title are commands.
        """
        before = next((w for w in (self.focused, self.focused.parent) if w.id), None)  # an open Select focuses its list
        if before is None:
            return None
        if isinstance(before, FIELDS) and typed(before) != before.saved:
            self.save_edit(before)  # the message of the last letter is still on its way

        def give_back():
            after = self.query_one_optional(f"#detail #{before.id}")
            if after is not None and after.focusable:
                self.cursor_to(after)
                if isinstance(after, FIELDS):
                    after.selection = before.selection

        return give_back

    def paint_header(self):
        s = self.station
        used, erasing = s.devices_in_use, any(lane.phase == Phase.ERASING for lane in s.lanes.values())
        warning = DEVICE_WARNINGS[tuple(used)]
        if not used and s.card_root and s.card.lamp == "attention":
            warning = "Eject the SD card before you remove it."
        self.set_text("warning", Text(f"! {warning}" if warning else "", f"bold {RED if erasing else AMBER}"), layout=True)
        working = bool(s.working.keys() & {"account", "publish", "preview"})
        symbol, color = ("◆", AMBER) if working else ("●", GREEN) if s.authorized else ("○", MUTED)
        self.set_text("youtube", Text("AUTO ON   " if s.auto else "", f"bold {GREEN}").append(
            f"{symbol} YouTube", f"bold {color}"), layout=True)

    def can_toggle_auto(self):
        s = self.station
        return s.auto or bool(s.cfg and not s.config_error and not s.running and not s.batch
                              and not self.linking and not self.follow_import)

    async def action_auto(self):
        if self.can_toggle_auto():
            if self.station.auto:
                await self.set_auto(False)
            else:  # one letter must not be enough to erase and to publish
                self.push_screen(Confirm("AUTO", AUTO_WARNING.format(self.station.playlist_label), "Turn on"),
                                 lambda yes: self.set_auto(True) if yes else None)

    async def set_auto(self, enabled):
        if self.can_toggle_auto():  # a job can start while the dialog is open
            self.station.set_auto(enabled)
            self.follow_import, self.panel = False, ""
        await self.redraw()

    # The import section

    def activate_sync(self, device):
        s = self.station
        action = s.sync_action(device)
        if action == "pause":
            s.stop_sync(device)
        elif action:
            s.resume_sync(device)

    def device_state(self, device):
        """What is on a device, how far its copy is (or None), then its state and color."""
        s, card = self.station, device == ImportDevice.CARD
        lane, lamp = s.lanes[device], s.card if card else s.drone
        live, active = s.connected(device), s.syncing(device)
        job = s.import_job
        committing = bool(s.committing and (job.plan.clips if card else job.plan.flash_size) and not active)
        if card:
            meter, verified, wanted = s.card_meter
            synced = bool(wanted and verified == wanted) or bool(s.staged_clips and not wanted)
            count = wanted or len(s.clips)
            detail = f"{count} {'new ' if wanted else ''}{'clip' if count == 1 else 'clips'}" if (
                live or s.staged_clips) else "No card"
        else:
            meter, synced = lane.meter, s.staged_flash is not None
            size = s.staged_flash.size if synced else s.flash
            detail = f"{size / 1e6:.1f} MB blackbox" if size else "Empty" if live else "Not connected"
        fraction = (meter.percent or 0) / 100
        if lane.phase == Phase.ERASING:
            return detail, 1, "Erasing", RED
        if committing and lane.phase in (Phase.SAFE, Phase.EJECT_REQUIRED):
            # This device is done, even if the import still works on the other one.
            return detail, 1, "Eject it" if lane.phase == Phase.EJECT_REQUIRED else "Safe to unplug", GREEN
        if card and "eject" in s.working:
            return detail, None, "Ejecting…", AMBER
        if committing:
            return detail, 1, "Importing…", AMBER
        if active and lane.cancelled.is_set() and live:
            return detail, fraction, "Pausing…", MUTED
        if lane.error and live:
            return detail, fraction, "Failed", RED
        if live and lane.stopped:
            return detail, fraction, "Paused", MUTED
        if active:
            if lane.phase == Phase.VERIFYING:
                return detail, fraction, "Verifying", AMBER
            return detail, fraction, f"{meter.percent or 0}%{time_left(meter)}", AMBER
        if synced:
            return detail, 1, "✓ Copied", GREEN
        if not live:
            return detail, None, "", MUTED
        if not card and lamp.lamp == "attention":
            return lamp.short_detail or "Checking", None, "", AMBER
        if card and not s.card_loaded:
            return "Checking", None, "", AMBER
        return detail, None, "Eject it" if card and lamp.lamp == "attention" else "Safe to unplug", MUTED

    def paint_device(self, device):
        s, id = self.station, f"{device.name.lower()}-line"
        control = self.query_one_optional("#" + id, SyncControl)
        if control is None or not control.is_mounted:
            return
        action = s.sync_action(device)
        control.available = bool(action)
        control.tooltip = s.lanes[device].error or None
        detail, fraction, state, color = self.device_state(device)
        live = s.connected(device)
        symbol = "○" if not live else "●" if color in (GREEN, MUTED) else "◆"
        text = Text(f" {symbol}", GREEN if live and symbol == "●" else color).append(f" {SYNC_NAMES[device]:<8}", "bold")
        text.append(f"{detail:<17}", MUTED)
        if action and (control.is_mouse_over or control.has_focus):
            state, color = f"{SYNC_SYMBOLS[action]} Press to {action}", OSD_WHITE
        if fraction is not None:
            text.append_text(gauge(fraction, 7, color)).append(" ")
        self.set_text(id, text.append(state, color))

    def import_result(self):
        """One line on the import: its error, what it did, or what the button will do."""
        s, job = self.station, self.station.import_job
        errors = [lane.error for device, lane in s.lanes.items() if lane.error and s.connected(device)]
        if errors:
            return Text(errors[0], RED)
        if s.armed:
            return Text("Waiting for the verified copies.", AMBER)
        plan = s.plan
        if plan.clips:
            return Text(import_outcome(plan), MUTED)
        if job and job.done and (job.error or job.result):
            return Text(job.error or job.result, RED if job.error else GREEN)
        if s.drone.lamp == "attention" and s.port:
            return Text(s.drone.detail, AMBER)
        return Text("Tick a clip to import it." if s.clips else "Plug in the drone or the SD card.", MUTED)

    def paint_import(self):
        s = self.station
        for device in ImportDevice:
            self.paint_device(device)
        self.set_text("import-result", self.import_result(), layout=True)
        option = self.query_one("#default-erase", Checkbox)
        with option.prevent(Checkbox.Changed):
            option.value = s.auto or s.erase
        option.disabled = s.auto or not s.cfg
        self.query_one("#eject", Button).display = s.can_eject  # also while paused: the way to take the card out early
        if clips := self.query_one_optional("#clips", Rows):
            clips.change(self.clip_rows())
            self.query_one("#picture", Thumbnail).show(s.clip_picture(s.clips[min(clips.cursor_row, len(s.clips) - 1)]))

    # The list of flights

    def flight_name(self, record, full=False):
        """Add a suffix where several flights share one minute, or several clips without logs share one folder."""
        recordings = self.station.recordings
        if self.named != [r.name for r in recordings]:
            self.named, self.suffixes = [r.name for r in recordings], {}
            siblings = defaultdict(list)
            for r in recordings:
                siblings[r.display_name].append(r.name)
            for names in siblings.values():
                if len(names) > 1:
                    self.suffixes |= {name: f"·{i}" for i, name in enumerate(names, 1)}
        return (record.full_name if full else record.display_name) + self.suffixes.get(record.name, "")

    @staticmethod
    def job_state(job):
        step, name = job.step, step_name(job.step)
        if step.meter.percent is None:
            return Text(name, AMBER)
        # The other steps last seconds.
        left = time_left(step.meter) if step.name in ("FRAMES", "COPY", "UPLOAD") else ""
        return Text(f"{name} {step.meter.percent}%{left}", AMBER)

    def flight_state(self, record):
        status = record.status
        if status in (Status.RENDERING, Status.PUBLISHING):
            return self.job_state(record.render if status == Status.RENDERING else record.publish)
        if status == Status.FAILED:
            return Text("Sync failed" if record.sync_failed else "Render failed", RED)
        if status == Status.RENDERED and record.publish and record.publish.error:
            return Text("Publish failed", RED)
        if status == Status.PUBLISHED:
            return Text((record.upload.privacy or "published").capitalize(), MUTED)
        name, color = {
            Status.READY: ("Ready to render", OSD_WHITE), Status.QUEUED: ("Queued", OSD_WHITE),
            Status.LINK: ("Link logs", AMBER), Status.PROBLEM: ("Problem", RED),
            Status.RENDERED: ("Ready to publish", GREEN), Status.RESUME: ("Finish publishing", AMBER),
        }[status]
        return Text(name, color)

    def import_state(self):
        """What the line of the import says: its progress, or the copies of the devices."""
        s = self.station
        if not self.landing:
            states = {device: self.device_state(device) for device in ImportDevice if s.connected(device)}
            if not states:
                return Text("No device", MUTED)
            return Text(" ").join(
                Text(device.name.title() + ("" if fraction is None else " ✓" if fraction >= 1 else f" {fraction:.0%}"),
                     color if color != MUTED or not s.can_import else GREEN)
                for device, (_, fraction, _, color) in states.items())
        for device in ImportDevice:
            if s.lanes[device].phase == Phase.ERASING:
                return Text(f"Erasing {device.name.lower()}", RED)
        if not s.armed:
            return Text("Importing", AMBER)
        copies = [100 * done for device in ImportDevice if (done := self.device_state(device)[1]) is not None]
        return Text(f"Copying {min(copies, default=0):.0f}%", AMBER)

    def settings_state(self):
        s = self.station
        if s.auto:
            return Text("AUTO ON", GREEN)
        return Text(s.playlist_label, MUTED) if s.authorized else Text("Sign in", AMBER)

    def flight_rows(self):
        def row(key, tick, name, seconds, number, state, color=""):
            return key, (tick, Text(name, color), Text(f"{duration(seconds):>6}", color), Text(number, color), state)

        def title(key, name, state="", count=""):
            return key, ("", Text(name, "bold"), "", Text(count, MUTED), state)

        def name(r):
            return (self.fold_mark(r.name) if self.shorts_of(r) else "  ") + self.flight_name(r)

        def flights(records):
            for r in records:
                done = r.status == Status.PUBLISHED
                tick = checked(r.selected) if self.tickable(r) else "!" if r.status in (
                    Status.FAILED, Status.PROBLEM, Status.LINK) else ""
                yield row(r.name, tick, name(r), r.seconds, f"#{r.number}" if r.number else "", self.flight_state(r),
                          MUTED if done else "")
                yield from self.short_rows(r, row)

        lines = {FLIGHTS_ROW: flights, TODO_ROW: lambda _: self.todo_rows(row),
                 COMPILATIONS_ROW: lambda _: self.compilation_rows(row), PUBLISHED_ROW: flights}
        rows = [title(IMPORT_ROW, "  IMPORT", self.import_state())]
        for key, (label, items) in self.sections.items():
            folded = key in self.folded
            state = "" if items else "Nothing to do"
            if key == TODO_ROW:
                missing = sum(not clip.path for clip in items)
                state = f"{missing} to render" if missing else "All rendered"
            rows.append(title(key, ((FOLDED if folded else UNFOLDED) if items else "  ") + label,
                              Text(state, MUTED), f"{len(items):>4}" if items else ""))
            if not folded:
                rows += lines[key](items)
        rows.append(title(SETTINGS_ROW, "  SETTINGS", self.settings_state()))
        return rows

    def follow_cursor(self):
        """Go to the line where the user moved the cursor since the last paint.

        The message of the table can come after the next paint or the next key. Without this the paint puts the cursor back,
        thus the arrow is lost, and the key acts on the line before.
        """
        table = self.query_one("#flights", Rows)
        if table.has_focus and self.placed and self.placed[0] == self.shown_line and self.placed[1] != table.cursor_row:
            self.focus_name, self.follow_import = table.names[table.cursor_row], False
            if self.panel == "damage":  # the crashes of the other flight
                self.close_panel()

    def paint_flights(self):
        table = self.query_one("#flights", Rows)
        widths = self.list_columns
        resized = table.widths != widths
        if resized:
            table.widths = widths
        table.change(self.flight_rows(), columns=resized)
        name = self.shown_line
        if name in table.names:
            if table.names.index(name) != table.cursor_row:
                table.move_cursor(row=table.names.index(name))
        else:  # the station moved to a line that its title hides
            self.folded.discard(self.parent_line)
        self.placed = name, table.cursor_row

    # The panel on the right: one *_view method for each mode

    def config_view(self):
        s = self.station
        yield line(Text(s.config_error, RED) if s.config_error else "Loading configuration…")
        if s.config_error:
            yield button("Reload", "reload", classes="gap")

    def import_view(self):
        yield line(id="import-result")
        for device in ImportDevice:
            yield SyncControl(partial(self.activate_sync, device), partial(self.paint_device, device),
                              id=f"{device.name.lower()}-line", classes="device", markup=False)
        yield Checkbox("Erase originals", self.station.erase, id="default-erase", compact=True, classes="gap")
        yield button("Eject the SD card", "eject")
        if self.station.clips:
            yield line("ON THE SD CARD", classes="section gap")
            yield Rows(("", "Clip", "Time", "Size", "Status"), self.clip_rows(), widths=(1, 12, 5, 7, 8), id="clips")
            yield Thumbnail(id="picture", classes="gap")

    def section_view(self):
        yield line(self.sections[self.section][0], classes="section")
        yield line({FLIGHTS_ROW: "Space ticks a flight. The main action then handles only the ticked ones.",
                    COMPILATIONS_ROW: "Tick published flights and press M to make another one.",
                    PUBLISHED_ROW: "Space ticks a flight for a compilation."}[self.section], classes="muted gap")

    def clip_rows(self):
        return [(str(c.path), (checked(c.selected), c.name, duration(c.seconds), f"{c.size / 1e6:.0f} MB",
                               self.station.clip_status(c))) for c in self.station.clips]

    def importing_view(self):
        yield line(id="flight-title")
        yield line(id="flight-info", classes="gap")
        yield Horizontal(button("Cancel import", "stop-import"), classes="buttons")

    def settings_view(self):
        s = self.station
        yield line("YOUTUBE", classes="section")
        yield button(s.youtube.identity or "Sign in to YouTube", "authorize", disabled="account" in s.working)
        yield line(s.youtube.detail, classes="muted")
        playlists = {"": "Choose a playlist", **s.playlists}
        if s.cfg.playlist_id:
            playlists.setdefault(s.cfg.playlist_id, s.playlist_label)
        yield line("PLAYLIST", classes="section gap")
        yield select("default-playlist", playlists, s.cfg.playlist_id or "")
        yield button("Title and description templates", "templates", classes="gap")
        yield line("RENDER", classes="section gap")
        yield select("default-panels", PANELS.keys(), s.panels_for())
        yield Checkbox("Trim idle", s.trim_for(), id="default-trim", compact=True)
        yield Checkbox("Render on import", s.auto_render, id="auto-render", compact=True)
        yield button("Add tracks", "add-music", classes="gap", disabled="music" in s.working)
        yield line("AUTO", classes="section gap")
        yield button("Turn Auto off" if s.auto else "Turn Auto on…", "auto", disabled=not self.can_toggle_auto())
        yield line("Imports, ERASES the card and the flash, renders and publishes each flight.", classes="muted")

    def review_view(self):
        """Show what the next G uploads, with the number that each video should get."""
        yield line(id="review-title", classes="section")
        for i, r in enumerate(self.publish_batch):
            keep = Checkbox("Publish", True, compact=True, classes="keep")
            keep.owner = r.name
            yield Horizontal(Thumbnail(id=f"review-image-{i}"), Vertical(line(id=f"review-{i}"), keep), classes="review")

    def flight_view(self):
        s, r = self.station, self.record
        yield line(id="flight-title")
        if r.status == Status.RENDERING:
            yield line(id="pipeline", classes="live")
            if self.show_preview(r):
                yield RenderPreview(r, id="render-preview")
            elif r.trace:
                yield SyncScope(r, id="sync-scope")
            with Horizontal(classes="buttons"):
                yield secondary("Stop render", "stop-render")
                if not self.one_panel:
                    yield button("v  Full width", "watch")
            return
        if r.status == Status.PUBLISHING:
            yield line(id="pipeline", classes="gap")
            yield button("Stop publication", "stop-publish", classes="gap")
            return
        if r.status in (Status.FAILED, Status.PROBLEM, Status.LINK):
            yield line(self.trouble(r), classes="gap")
            if r.status == Status.FAILED:
                yield line(id="pipeline", classes="gap")
            yield from self.remedies(r)
            if r.sync_error and r.trace:
                yield SyncScope(r, id="sync-scope", classes="gap")
            return
        if r.publish and r.publish.error:
            yield line(Text(r.publish.error, RED))
        if r.status == Status.RENDERED and r.preview:
            if r.review_number is not None:
                yield line(Text(f"Flight number changed from {r.review_number} to {r.number}. Review your edits.", AMBER))
            yield from self.publish_form(r)
        if not self.searching(r):
            yield Thumbnail(id="picture")
        if r.saved_render and r.saved_render.timeline and r.status != Status.PUBLISHED:
            yield line(id="timeline")
        if not (r.status == Status.RENDERED and r.preview):
            yield line(id="flight-info", classes="gap")
        with Horizontal(classes="buttons"):
            if r.status == Status.PUBLISHED:
                yield secondary("Copy link", "copy")
            elif "reroll" in self.offered:
                yield secondary("r  Render again", "reroll")
            if s.can_damage(r):
                count = len(s.crashes(r))
                yield secondary("c  Crash damage" + (f" ({count})" if count else ""), "damage")
            if r.trace.has_replay:
                yield button("v  Watch sync" if r.trace.has_sync else "v  Replay the search", "watch")
        if self.has_shorts_section(r):
            yield from self.shorts_section(r)

    def publish_form(self, r):
        s = self.station
        with Horizontal(classes="field"):
            yield line(id="title-label")
            yield button("Reset", "reset-title")
        yield Input(s.text(r, True), id="title", compact=True, select_on_focus=False)
        with Horizontal(classes="field"):
            yield line("VISIBILITY", classes="section")
            yield select("visibility", VISIBILITIES, r.visibility)
        with Horizontal(classes="field"):
            yield line(id="description-label")
            yield button("Reset", "reset-description")
        yield TextArea(s.text(r, False), id="description", compact=True)

    @staticmethod
    def trouble(r):
        if r.status == Status.LINK:
            return "This folder has several clips and one blackbox dump. Link the logs to the clips."
        return Text(r.problem if r.status == Status.PROBLEM else r.render.error, RED)

    def remedies(self, r):
        """The useful actions for a flight that cannot go on, after the main one."""
        s = self.station
        actions = [("v  Watch where the sync fails", "watch", r.trace.has_replay),
                   ("n  Render without telemetry", "plain", r.sync_failed and s.can_link(r)),
                   ("d  Archive", "archive", self.archive_target is r)]
        if any(shown for _, _, shown in actions):
            yield line("OR", classes="section gap")
            for label, name, shown in actions:
                if shown:
                    yield button(label, name)

    def link_rows(self):
        links = self.station.links
        if not links:
            return []
        names = [c.name for c in links.clips]
        rows = []
        for boot, logs in groupby(links.logs, key=lambda log: log.boot):
            rows.append((f"boot-{boot}", (Text(f"BOOT {boot}", "bold"), "", "", "")))
            for log in logs:
                linked = [(i, name) for i, name in enumerate(names) if name in log.clips]
                tag = Text("Unassigned", MUTED)
                if len(linked) == 1:
                    i, name = linked[0]
                    tag = Text(f"{i + 1}  {name}", CLIP_COLORS[i % len(CLIP_COLORS)])
                elif linked:
                    # Numbers only: the names are listed above the table.
                    tag = Text("+").join(Text(str(i + 1), CLIP_COLORS[i % len(CLIP_COLORS)]) for i, _ in linked)
                rows.append((str(log.number), (str(log.number), duration(log.seconds), log.throttle, tag)))
        return rows

    def link_view(self):
        s = self.station
        yield line("LINK LOGS", classes="section")
        if s.links:
            for i, clip in enumerate(s.links.clips):
                yield line(Text(f"{i + 1}  {clip.name}  {duration(clip.seconds)}", CLIP_COLORS[i % len(CLIP_COLORS)]))
            hint = "Press a clip number on a log or a boot. Space cycles, B gives it to all clips, X unassigns, U undoes."
            if len(s.links.clips) > 9:
                hint += " Use Space to reach clips after 9."
            yield line(hint, classes="muted gap")
        if s.link_error:
            yield line(Text(s.link_error, RED), classes="gap")
        elif "link" in s.working:
            yield line("Working on the logs…")
        if rows := self.link_rows():
            yield Rows(("Log", "Time", "Thr", "Clip"), rows, id="logs", widths=(6, 5, 4, 13), classes="gap")
        yield button("Back", "close-link", classes="gap")

    def crash_rows(self):
        def summary(crash):
            text = Text("+").join(Text(part, LEVEL_COLORS[crash.damage[part]]) for part in PARTS if part in crash.damage)
            return text.append("  " if text and crash.message else "").append(crash.message)

        damage = self.station.damage
        return [(str(i), (duration(c.time), f"{c.gforce:.1f} g" if c.gforce else "—", summary(c)))
                for i, c in enumerate(damage.crashes if damage else [])]

    def damage_view(self):
        s = self.station
        yield line("CRASH DAMAGE", classes="section")
        if s.damage_error:
            yield line(Text(s.damage_error, RED), classes="gap")
        elif "damage" in s.working:
            yield line("Looking for shocks in the logs…", classes="gap")
        elif s.damage and not s.damage.crashes:
            yield line("The logs show no shock in this video.", classes="gap")
        if s.damage and s.damage.crashes:
            yield Rows(("Time", "Shock", "Damage"), self.crash_rows(), id="crashes", widths=(5, 7, 60))
            with Horizontal(id="crash", classes="gap"):
                yield Thumbnail(id="picture")
                with Vertical(id="drone"):
                    # The drone from above, as in the video.
                    for row in (("FL", "camera", "FR"), ("", "body", ""), ("RL", "antenna", "RR")):
                        with Horizontal():
                            for part in row:
                                yield part_button(part) if part else line(classes="part")
                    yield line("Select a part: once for orange, twice for red.", classes="muted gap")
            yield line(id="message-label", classes="section gap")
            yield Input(s.damage.current.message, id="message", compact=True, select_on_focus=False,
                        max_length=MESSAGE_LIMIT, placeholder="What broke, as shown in the video")
        yield button("Back", "close-panel", classes="gap")

    def message_error(self):
        from ..overlay_osd import unsupported

        for crash in self.station.damage.crashes:
            if missing := unsupported(crash.message):
                return f"The OSD font cannot draw {missing}"
        return ""

    def paint_damage(self):
        damage = self.station.damage
        if not self.query_one_optional("#crashes"):
            return
        self.query_one("#crashes", Rows).change(self.crash_rows())
        self.query_one("#picture", Thumbnail).show(self.station.crash_picture(self.record))
        for part in PARTS:
            level = damage.current.damage.get(part, 0)
            for n in LEVEL_COLORS:
                self.query_one(f"#part-{part}").set_class(level == n, f"level-{n}")
        error = self.message_error()
        self.set_text("message-label", Text(f"MESSAGE  {error or f'{len(damage.current.message)} / {MESSAGE_LIMIT}'}",
                                            RED if error else MUTED))

    def paint_detail(self):
        s, mode = self.station, self.mode
        if mode == "import":
            self.paint_import()
        elif mode == "importing":
            job = s.import_job
            self.set_text("flight-title", Text(time_label(job.started, True), "bold").append("  ").append_text(self.import_state()))
            self.set_text("flight-info", "\n".join(
                [clip.name for clip in job.plan.clips] + ([f"{job.plan.flash_size / 1e6:.1f} MB blackbox"] if job.plan.flash_size else [])))
            self.query_one("#stop-import").display = s.importing and not s.erasing and not s.stopping
        elif mode == "link":
            if logs := self.query_one_optional("#logs", Rows):
                logs.change(self.link_rows())
        elif mode == "damage":
            self.paint_damage()
        elif mode == "review":
            self.paint_review()
        elif mode == "flight":
            self.paint_flight(self.record)
        elif mode in ("short", "compilation"):
            self.paint_clip()
        elif mode == "todo":
            self.paint_todo()

    def paint_review(self):
        s, records = self.station, self.publish_batch
        self.set_text("review-title", f"PUBLISH {count_label(len(records), 'VIDEO')} TO {s.playlist_label}")
        numbered = [r for r in records if r.status == Status.RENDERED]
        first = numbered[0].number if numbered else None
        for i, r in enumerate(records):
            info = [duration(r.saved_render.output_duration)] if r.saved_render else []
            if r.status == Status.RESUME:
                title, visibility = s.text(r, True), Text(f"Resume · {r.pending} pending", AMBER)
            else:
                title = r.title
                if title is None:
                    title = render_title(s.cfg, first + numbered.index(r)) if first else "Loading flight number…"
                visibility = Text(f"● {r.visibility}", GREEN if r.visibility == "Public" else AMBER)
                chapters = len(r.saved_render.chapters.splitlines())
                info += [count_label(chapters, "chapter")] if chapters else []
            self.set_text(f"review-{i}", Text(title, "bold").append(
                "\n" + " · ".join([self.flight_name(r), *info]), f"not bold {MUTED}").append("\n").append_text(visibility))
            self.query_one(f"#review-image-{i}", Thumbnail).show(s.flight_picture(r))

    def paint_flight(self, r):
        s = self.station
        title = Text(self.flight_name(r, True), "bold")
        if r.status != Status.RENDERING:  # its gauge says it
            title.append("  ").append_text(self.flight_state(r))
        self.set_text("flight-title", title)
        if picture := self.query_one_optional("#picture", Thumbnail):
            picture.show(s.flight_picture(r))
        if self.query_one_optional("#pipeline"):
            self.paint_pipeline(r.render if r.status in (Status.RENDERING, Status.FAILED) else r.publish)
        if scope := self.query_one_optional(SyncScope):
            scope.play(s.clock(), error=r.sync_error, synced=not r.sync_running)
        if preview := self.query_one_optional(RenderPreview):
            preview.paint()
        if (ruler := self.query_one_optional("#timeline")) and ruler.size.width:
            self.set_text("timeline", timeline(r.saved_render, ruler.size.width))
        if self.query_one_optional("#flight-info"):
            self.set_text("flight-info", self.flight_info(r))
        if self.query_one_optional("#title-label"):
            title, desc = s.text(r, True), s.text(r, False)
            for name, length, limit, edited, unit, error in (
                ("title", len(title), TITLE_LIMIT, r.title is not None, "", metadata_error(title)),
                ("description", len(desc.encode()), DESCRIPTION_LIMIT, r.description is not None, " bytes",
                 metadata_error(description=desc)),
            ):
                label = Text(f"{name.upper()}  {length} / {limit}{unit}", RED if error else MUTED)
                if edited:
                    label.append("  edited", AMBER)
                self.set_text(name + "-label", label)
                self.query_one("#reset-" + name).display = edited
        self.paint_shorts(r)

    def flight_info(self, r):
        s = self.station
        rows = []
        if r.source:
            logs = len(r.source.logs)
            rows.append(("Telemetry", f"Blackbox, {count_label(logs, 'file')}" if logs else "None, video only"))
        if r.clip:
            rows.append(("Video", f"{duration(r.clip.seconds)}, {r.clip.size / 1e6:.0f} MB"))
        if r.status in (Status.READY, Status.QUEUED):
            rows.append(("Render", f"{s.panels_for(r)}{', trim idle' if s.trim_for(r) else ''}"))
        if r.upload:
            rows += [("Title", r.upload.title), ("Uploaded", r.upload.uploaded_at[:10] or "Unknown"), ("Link", r.link)]
        if r.status == Status.RESUME:
            rows.append(("Pending", r.pending))
        if r.status == Status.RENDERED:
            rows.append(("Publish", "Sign in to YouTube in Settings." if not s.authorized else
                         "Choose a playlist in Settings." if not s.cfg.playlist_id else
                         "Preview failed. Press G to retry." if s.preview_failed(r) else "Loading flight number…"))
        return table(rows)

    def gauge_line(self, id, job):
        step = job.step
        percent = step.meter.percent
        label = Text(step_name(step) + "  ", AMBER)
        if percent is not None:
            width = self.query_one("#" + id).size.width - len(label) - 22
            label.append_text(gauge(percent / 100, max(4, width), detail=f" {percent}%{time_left(step.meter)}"))
        else:
            label.append(step.result)
        self.set_text(id, label)

    def paint_pipeline(self, job):
        # Step results fit on one line each. An error is above them, in full.
        if job and not job.done and self.record.status == Status.RENDERING:
            self.gauge_line("pipeline", job)
        else:
            self.set_text("pipeline", self.pipeline(job))

    @staticmethod
    def pipeline(job):
        if not job:
            return ""
        lines = []
        for step in job.steps:
            active = step is job.step
            if active and job.error:
                row = Text(f"× {step.name}", RED)
            elif active and not job.done:
                row = Text("› ", AMBER).append(f"{step.name:<13}")
                if step.meter.percent is not None:
                    row.append(f" {step.meter.percent:>3}%")
                    if step.name == "UPLOAD":
                        row.append(transfer(step.meter), MUTED)
                elif step.result:
                    row.append(f" {step.result}", MUTED)
            else:
                row = Text("✓ ", GREEN).append(f"{step.name:<13} {step.result}")
            lines.append(row)
        return Text("\n", no_wrap=True, overflow="ellipsis").join(lines)

    # Actions

    def go_state(self):
        """The next step of the flight on screen, or of all ticked flights at the same step."""
        s, r, mode = self.station, self.record, self.mode
        if s.stopping:
            return "WAITING FOR JOBS TO STOP", None
        if mode == "config":
            return "CHECK CONFIGURATION" if s.config_error else "LOADING", None
        if s.batch:
            return f"PUBLISHING  {s.batch_total - len(s.batch) + 1} / {s.batch_total}", None
        if mode == "settings":
            return "", None
        if s.auto:
            return (s.auto_wait or "AUTO READY") if not s.auto_job else "AUTO IN PROGRESS", None
        if self.linking:
            ready = s.links and "link" not in s.working
            return f"LINK {len(s.links.clips)} CLIPS" if s.links else "LINK LOGS", self.accept_links if ready else None
        if mode == "damage":
            ready = s.damage and s.damage.crashes and "damage" not in s.working and not self.message_error()
            return "SAVE DAMAGE", self.save_damage if ready else None
        if mode == "review":
            return self.review_state()
        if self.clip_item:
            return self.clip_go()
        if self.on_todo:
            return self.todo_go()
        if mode == "section":
            ready = (self.batch(RENDERABLE) or [r for r in s.recordings if r.status in RENDERABLE]
                     if self.section == FLIGHTS_ROW else [])
            return (f"RENDER {self.batch_label(ready, 'FLIGHT')}", partial(self.begin_render, ready)) if ready else ("", None)
        if mode == "import":
            return import_caption(s, s.plan), partial(self.begin_import, s.plan) if s.can_import else None
        if r is None:
            return "IMPORTING", None
        if r.status == Status.LINK:
            return f"LINK LOGS {self.batch_label([r])}", self.open_links if s.can_link(r) else None
        if r.status == Status.FAILED and r.sync_failed:
            # The same sync would fail again.
            return ((f"LINK OTHER LOGS {self.batch_label([r])}", self.open_links) if s.can_link(r)
                    else (f"RENDER WITHOUT TELEMETRY {self.batch_label([r])}", self.render_plain))
        if r.status == Status.FAILED:
            return f"RETRY RENDER {self.batch_label([r])}", partial(self.begin_render, [r])
        if r.status in RENDERABLE:
            records = self.batch(RENDERABLE)
            return f"RENDER {self.batch_label(records, 'FLIGHT')}", partial(self.begin_render, records)
        if r.status in PUBLISHABLE:
            if not s.authorized:
                return "SIGN IN TO YOUTUBE", self.open_settings
            if not s.cfg.playlist_id:
                return "CHOOSE A PLAYLIST", self.open_settings
            if s.preview_failed(r):
                return "RETRY PREVIEW", partial(s.retry_preview, r)
            return f"PUBLISH {self.batch_label(self.publish_batch, 'VIDEO')}…", self.open_review
        if r.status == Status.PUBLISHED:
            return "OPEN ON YOUTUBE", partial(s.open, r.link)
        return {Status.PROBLEM: "CHECK THE FLIGHT"}.get(r.status, r.status.upper()), None

    def batch_label(self, records, noun=""):
        if len(records) == 1:
            return f"· {self.flight_name(records[0]).strip().upper()}"
        return count_label(len(records), noun)

    def review_state(self):
        s, records = self.station, self.publish_batch
        if not records:
            return "TICK A FLIGHT TO PUBLISH", None
        first = next((r for r in records if r.status == Status.RENDERED), None)
        if not s.can_publish(records[0]):
            return "PUBLISH UNAVAILABLE", None
        if first and first.preview is None:
            return ("RETRY PREVIEW", partial(s.retry_preview, first)) if s.preview_failed(first) else (
                "LOADING FLIGHT NUMBER", None)
        if any(r.preview and metadata_error(s.text(r, True), s.text(r, False)) for r in records):
            return "CHECK VIDEO METADATA", None
        counts = [(name, sum(r.visibility == name and r.status == Status.RENDERED for r in records)) for name in VISIBILITIES]
        detail = " · ".join(f"{count} {name.upper()}" for name, count in counts if count)
        return (f"PUBLISH {count_label(len(records), 'VIDEO')}" + (f" · {detail}" if detail else ""),
                partial(self.publish_videos, records))

    def context_actions(self):
        s, r, mode = self.station, self.record, self.mode
        actions = {}
        if mode == "link":
            if s.links and "link" not in s.working:
                actions.update(space=("Cycle assignment", "toggle"), b=("All clips", "every"),
                               x=("Unassign", "unassign"), u=("Undo", "undo"))
            return actions
        if mode == "damage":
            return actions
        if mode == "import":
            if s.clips and not s.auto:
                actions.update(space=("Toggle", "toggle"), all=("Select all", "all"))
        elif mode in ("flight", "review") and r and self.tickable(r) and not s.batch:
            actions["space"] = ("Select", "toggle")
        if mode in ("short", "compilation"):
            actions.update(self.clip_actions())
        if self.section:
            actions["h"] = ("Unfold" if self.section in self.folded else "Fold", "fold")
        if mode in ("flight", "short", "compilation") and self.compilation_flights():
            actions["m"] = ("Make a compilation", "compile")
        if mode == "flight":
            if self.fold_target():
                actions["h"] = ("Shorts", "fold")
            if s.can_link(r):
                actions["k"] = ("Link logs", "link")
            if s.can_damage(r) and not s.auto and not s.batch:
                actions["c"] = ("Crash damage", "damage")
            if r.status == Status.FAILED and r.sync_failed:
                actions["n"] = ("Render without telemetry", "plain")
            if r.status == Status.RENDERED and not s.auto and not s.batch:
                if r.preview:
                    actions["e"] = ("Edit title", "edit")
                if not s.conflict(r):
                    actions["r"] = ("Render again", "reroll")
            if r.link:
                actions["o"] = ("Open on YouTube", "open")
            if not self.one_panel if self.live_record else r.trace.has_replay:  # one panel is already as wide as it gets
                actions["v"] = ("Watch", "watch")
            if self.archive_target is not None:
                actions["d"] = ("Archive", "archive")
        if s.cfg and not s.config_error and not s.batch:
            actions["s"] = ("Settings", "settings")
        return actions

    @staticmethod
    def tickable(record):
        """A ticked published flight can go in a compilation. It needs its video and logs."""
        return record.status in TICKABLE or record.status == Status.PUBLISHED and record.media is not None

    @property
    def archive_target(self):
        """The flight on screen, if it can leave the list for archive/."""
        s = self.station
        return self.record if not (s.auto or s.batch or self.linking) and s.can_archive(self.record) else None

    def archive(self):
        record = self.archive_target
        if record is None:
            return
        self.follow_import = False

        def accept(yes):
            if yes:
                self.station.archive(record)

        self.push_screen(Confirm("ARCHIVE", f"Move {self.flight_name(record).strip()} to {self.station.cfg.archive_dir.name}/?\n\n"
                                 "It leaves the list and is never published. Move it back to the videos folder "
                                 "to process it again.", "Archive"), accept)

    def check_action(self, action, parameters):
        if isinstance(self.screen, ModalScreen):
            # Tab is an app action too. Dialogs need it to reach their buttons.
            return action in ("focus_next", "focus_previous")
        if self.too_small:
            return action == "quit"
        self.follow_cursor()
        if self.station.stopping:
            return action == "log"
        if isinstance(self.focused, FIELDS) and action in ("import", "assign", "go", "log", "help", "context", "auto"):
            return False
        if action == "import":
            return not self.linking
        if action == "leave":
            return self.zone == "panel" or bool(self.panel or self.wide) or self.escape_job() is not None
        if action == "move":
            return self.can_move(parameters[0])
        if action == "assign":
            return self.linking
        if action == "context":
            if parameters[0] == "toggle" and isinstance(self.focused, (SyncControl, Checkbox, Select)):
                return False
            return parameters[0] in self.offered
        return True

    async def action_assign(self, digit):
        await self.assign_logs(digit)

    async def action_import(self):
        """Import, but only once the panel has shown what the import takes and erases."""
        if self.mode == "import":
            await self.action_go()
            return
        self.open_import()
        await self.redraw()

    async def action_go(self):
        if monotonic() < self.go_guard:
            return
        action = self.go_state()[1]
        if action is None:
            return
        result = action()
        if isawaitable(result):
            await result
        await self.redraw()

    def begin_import(self, plan):
        if self.station.start_import(plan):
            self.show_import_row()

    def begin_render(self, records):
        self.station.start_render(records)
        if not self.station.active(Status.RENDERING):
            self.focus_name = records[0].name  # the first in the queue, to show it live

    def render_plain(self):
        self.record.panels = "Off"
        self.begin_render([self.record])

    def open_review(self):
        for r in self.publish_batch:
            r.selected = True
        self.panel = "review"
        self.guard_go()

    def open_settings(self):
        """Go to the settings, or back to the line that was on screen."""
        if self.mode == "settings":
            self.focus_name = self.settings_from
            self.focus_list()
        else:
            self.panel, self.settings_from, self.focus_name = "", self.focus_name, SETTINGS_ROW
            self.show_zone("panel")

    @property
    def linking(self):
        return self.panel == "link"

    def close_panel(self):
        self.panel = ""

    def accept_links(self):
        links = self.station.links
        if not links:
            return
        without_logs = [name for name, numbers in links.mapping if not numbers]

        def accept(yes):
            if yes:
                self.saving_links = self.station.accept_links()

        if without_logs:
            self.push_screen(Confirm("LINK LOGS", "Continue without logs for these clips?\n\n" + "\n".join(without_logs),
                                     "Save links"), accept)
        else:
            accept(True)

    def publish_videos(self, records):
        s = self.station
        current = next((r for r in records if r.status == Status.RENDERED and r.review_number is not None), None)
        self.panel = ""
        if current is None:
            s.start_batch(records)
            return
        self.focus_name = current.name
        if current.preview is None:  # tick loads the new number for the focused recording
            return
        copy = f"{s.text(current, True)}\nFlight #{current.number} · {current.visibility}\nCheck the new number."

        def reviewed(yes):
            if yes:
                current.review_number = None
                s.start_batch(records)
        self.push_screen(Confirm("REVIEW FLIGHT NUMBER", copy, "Publish queue"), reviewed)

    @property
    def offered(self):
        return {action for _, action in self.context_actions().values()}

    async def action_context(self, action):
        """Do an action of a key, a button or the palette, if context_actions offers it."""
        s, r = self.station, self.record
        if action not in self.offered:
            return
        if self.clip_action(action):
            await self.redraw()
            return
        if action == "toggle":
            if self.linking:
                await self.assign_logs()
            elif self.mode == "import":
                self.toggle_clip(self.query_one("#clips", Rows).cursor_row)
            else:
                r.selected = not r.selected
        elif action == "all":
            selected = not all(c.selected for c in s.clips)
            for clip in s.clips:
                clip.selected = selected
        elif action == "link":
            await self.open_links()
        elif action == "damage":
            self.panel, self.focus_name, self.follow_import = "damage", r.name, False
            s.inspect_damage(r)
        elif action == "plain":
            self.render_plain()
        elif action == "edit":
            self.show_zone("panel")
            self.cursor_to(self.query_one("#title"), scroll=True)
        elif action == "watch":
            if self.live_record:
                self.wide = not self.wide
                self.show_zone("panel" if self.wide else "list")
            else:
                self.push_screen(SyncReplay(r))
        elif action == "archive":
            self.archive()
        elif action == "reroll":
            r.panels, r.trim = s.panels_for(), s.trim_for()
            self.begin_render([r])
        elif action == "every":
            await self.assign_logs(ALL_CLIPS)
        elif action == "unassign":
            await self.assign_logs(0)
        elif action == "undo":
            s.links.undo_assignment()
        elif action == "open":
            s.open(r.link)
        elif action == "settings":
            self.open_settings()
        await self.redraw()

    def open_templates(self):
        s = self.station
        record = self.record or next((r for r in s.recordings if r.source), None)
        if record:
            self.push_screen(TemplateDialog(s, record), self.save_templates)
        else:
            self.notify("Import a flight to preview the templates.")

    def save_templates(self, draft):
        if draft:
            self.station.change_config(title_template=draft.title, description_template=draft.description)

    async def open_links(self):
        if self.station.can_link(self.record):
            self.panel = "link"
            self.guard_go()
            self.station.inspect_links(self.record)
            await self.redraw()

    def close_links(self):
        self.close_panel()
        self.follow_import = False

    def save_damage(self):
        self.station.save_damage(self.record)
        self.close_panel()

    async def assign_logs(self, digit=None):
        s = self.station
        if s.links and "link" not in s.working:
            table = self.query_one_optional("#logs", Rows)
            if table and table.row_count:
                s.links.assign(table.names[table.cursor_row], digit)
                await self.redraw()

    def toggle_clip(self, row):
        s = self.station
        if row < len(s.clips) and not s.auto and not s.importing:
            s.clips[row].selected = not s.clips[row].selected

    def action_log(self):
        self.log_open = not self.log_open
        self.query_one("#event-last").display = not self.log_open
        self.query_one("#event-log").display = self.log_open
        if self.log_open:
            self.paint_events(force=True)

    def paint_events(self, *, force=False):
        log = self.query_one("#event-log", RichLog)
        events, count = self.station.events, self.station.event_count
        first = max(0, len(events) - (count - self.log_count))
        follow = force or log.is_vertical_scroll_end
        for message in islice(events, first, None):
            log.write(message)
        if follow:
            self.call_after_refresh(log.scroll_end, animate=False)
        self.log_count = count

    def action_help(self):
        self.push_screen(Confirm("GROUND STATION KEYS", HELP, cancel=False))

    def action_quit(self):
        s = self.station
        if s.erasing:
            self.notify("Wait for the erase to finish before quitting.", severity="warning")
        elif s.running:
            copy = ("Cancel the import and quit after the workers stop?" if s.importing
                    else "Stop the running jobs and quit after the workers finish?")
            self.push_screen(Confirm("QUIT GROUND STATION", copy, "Stop and quit"),
                             self.confirm_quit)
        else:
            self.confirm_quit(True)

    def confirm_quit(self, accepted):
        if accepted and not self.station.request_shutdown():
            self.notify("Wait for the erase to finish before quitting.", severity="warning")

    def confirm_stop(self, what):
        s = self.station
        cancel = {"import": s.stop_import, "render": s.stop_render, "publication": s.stop_publish,
                  "clip": self.stop_clip, "search": lambda: s.desk.stop(self.record.search)}[what]
        auto = s.auto

        def stop(yes):
            if not yes:
                return
            if auto:
                s.stop_flow()
            if cancel() is False:
                self.notify("Wait for the erase to finish.", severity="warning")
            elif auto:
                # Auto may have reached its next step while this dialog was open.
                s.stop_render()
                s.stop_publish()

        self.push_screen(Confirm(f"STOP {what.upper()}", f"Stop the {'job of this clip' if what == 'clip' else 'running ' + what}?", "Stop"), stop)

    def escape_job(self):
        """The job of the flight on screen."""
        s, r = self.station, self.record
        if self.clip_item:
            clip = self.shown_clip
            return "clip" if clip and clip.active or getattr(self.clip_item, "electing", False) else None
        if r is None:
            return "import" if s.importing and not s.erasing else None
        if r.status == Status.RENDERING:
            return "render"
        if r.search and r.search.active:
            return "search"
        return "publication" if s.batch or r.status == Status.PUBLISHING else None

    async def action_leave(self):
        if self.wide:
            self.show_zone("list")
        elif self.focused and isinstance(self.focused.parent, Select):
            self.focused.action_dismiss()  # its open list
        elif self.panel and isinstance(self.focused, FIELDS):
            self.focus_panel()  # one more press closes the panel
        elif self.linking:
            self.close_links()
        elif self.panel:
            self.close_panel()
        elif self.zone == "panel" or self.focused and self.focused.id == "event-log":
            self.focus_list()
        elif what := self.escape_job():
            self.stop_job(what)
        await self.redraw()

    def stop_job(self, what):
        if what == "import" and self.station.armed:
            self.station.stop_import()
        else:
            self.confirm_stop(what)

    @on(DataTable.RowHighlighted, "#flights")
    async def row_highlighted(self, event):
        await self.redraw()

    @on(DataTable.RowHighlighted, "#crashes")
    async def crash_highlighted(self, event):
        damage = self.station.damage
        if damage and event.cursor_row == event.data_table.cursor_row != damage.index:
            damage.index = event.cursor_row
            self.query_one("#message", Input).value = damage.current.message
            await self.redraw()

    @on(DataTable.RowSelected)
    async def row_selected(self, event):
        """A click selects a row, and so does Enter, which leaves no column."""
        table, row = event.data_table, event.cursor_row
        column, table.clicked_column = table.clicked_column, None
        if table.id == "clips":
            self.toggle_clip(row)
        elif table.id == "logs":
            await self.assign_logs()
        elif table.id == "flights":
            key = event.row_key.value
            if column == 0 and (r := self.station.get(key)) and self.tickable(r):
                r.selected = not r.selected
            elif column is not None and (key in SECTION_ROWS or column == 1 and (self.unfolds or self.folds)):
                self.fold()
            elif column is None or self.one_panel:
                self.focus_panel()
        await self.redraw()

    @on(Button.Pressed)
    async def pressed(self, event):
        name, s = event.button.id, self.station
        if s.stopping:
            return
        actions = {
            "go": self.action_go, "auto": self.action_auto,
            "templates": self.open_templates, "authorize": partial(s.account, sign_in=True), "add-music": s.add_music,
            "eject": s.eject_card, "close-link": self.close_links, "close-panel": self.close_panel,
            "reload": s.reload, "stop-import": partial(self.stop_job, "import"),
            "stop-render": partial(self.stop_job, "render"), "stop-publish": partial(self.stop_job, "publication"),
        }
        if name and self.clip_action(name):
            pass
        elif name in ("damage", "plain", "watch", "reroll", "archive"):
            await self.action_context(name)
        elif name.startswith("part-"):
            s.damage.current.cycle(name.removeprefix("part-"))
        elif name in ("reset-title", "reset-description"):
            setattr(self.record, name.removeprefix("reset-"), None)
            self.body_key = None
        elif name == "copy":
            self.copy_to_clipboard(self.record.link)
            self.notify("Link copied.")
        elif name in actions:  # the presses in a dialog come here too
            if isawaitable(result := actions[name]()):
                await result
        await self.redraw()

    @on(Checkbox.Changed)
    def checkbox(self, event):
        if not event.control.is_mounted:
            return
        s, name = self.station, event.checkbox.id
        if event.checkbox.has_class("keep") and (r := s.get(event.checkbox.owner)):
            r.selected = event.value
        if name == "default-trim":
            s.change_config(trim_idle=event.value)
        elif name == "default-erase" and not s.auto:
            s.erase = event.value
            s.change_config(import_erase=event.value)
        elif name == "auto-render":
            s.auto_render = event.value

    @on(Select.Changed)
    def selected(self, event):
        name, s, value = event.select.id, self.station, event.value
        if not event.control.is_mounted or not isinstance(value, str):
            return
        owner = getattr(event.control, "owner", "")
        if name == "default-playlist":
            s.change_config(playlist_id=value or None)
        elif name == "default-panels":
            s.change_config(overlay_style=PANELS[value])
        elif name == "clip-visibility":
            self.choose_visibility(value, owner)
        elif name == "visibility" and (r := s.get(owner)):
            r.visibility = value

    @on(Input.Changed)
    @on(TextArea.Changed)
    def edited(self, event):
        widget = event.control
        if not isinstance(self.screen, ModalScreen) and widget.is_mounted:
            self.save_edit(widget)

    def save_edit(self, widget):
        owner, value = getattr(widget, "owner", ""), typed(widget)
        widget.saved = value
        if widget.id == "message" and self.station.damage:
            self.station.damage.current.message = value
        elif widget.id in ("clip-title", "hours", "length"):
            self.edit_clip(widget.id, value, owner)
        elif widget.id in ("title", "description") and (r := self.station.get(owner)):
            if value != self.station.text(r, widget.id == "title"):
                setattr(r, widget.id, value)
