"""The lines and the panels of the shorts and the compilations.

A flight with shorts unfolds in the list, and a compilation unfolds to its flights. Only one of them is open at a time.
A line of a short has its own panel, like a flight. The panel of the flight handles all its shorts together.

The shorts that wait for a render or an upload also have a line in SHORTS TO DO. The panel of this title handles them all.
"""

from functools import partial

from rich.text import Text
from textual.containers import Horizontal
from textual.widgets import Button, Input, Static

from ..config import TITLE_LIMIT
from ..console import format_clock
from ..plans import MIN_SCORE
from .figures import figure, figures_label, shorts_strip
from .model import VISIBILITIES, Compilation, Status, metadata_error, time_label
from .scope import SyncReplay, SyncScope, played
from .widgets import AMBER, GREEN, MUTED, OSD_WHITE, RED, Rows, Thumbnail, button, count_label, line, secondary, select, table

DEFAULT_HOURS = "24"
MAX_HOURS = 24 * 30
FOLDED, UNFOLDED, CHILD = "▸ ", "▾ ", "  └ "
MEMBER = "\0member "  # starts the key of a flight under its compilation
# Keys of the titles in the list, which fold their lines
FLIGHTS_ROW, TODO_ROW, COMPILATIONS_ROW, PUBLISHED_ROW = "\0flights", "\0todo", "\0compilations", "\0published"
SECTION_ROWS = FLIGHTS_ROW, TODO_ROW, COMPILATIONS_ROW, PUBLISHED_ROW
TODO_CLIP = "\0todo "  # starts the key of a short under this title. The same short can also be under its flight


def release_label(at):
    return time_label(at.astimezone()).strip()


class ClipViews:
    """Part of the app. It reads `station.desk`."""

    unfolded = ""          # key of the flight or compilation that shows its lines
    hours = DEFAULT_HOURS  # between two publications

    @property
    def desk(self):
        return self.station.desk

    @property
    def clip_item(self):
        """The short or the compilation on screen."""
        return self.desk.find(self.focus_name.removeprefix(TODO_CLIP)) if self.focus_name.startswith("\0") else None

    @property
    def shown_clip(self):
        item = self.clip_item
        return item.clip if isinstance(item, Compilation) else item

    @property
    def member(self):
        """The flight of a line under a compilation."""
        if self.focus_name.startswith(MEMBER):
            return self.desk.flight(self.focus_name.rpartition(" ")[2])

    def shorts_of(self, record):
        return self.desk.shorts.get(record.digest, []) if record and record.digest else []

    @property
    def on_todo(self):
        """The cursor is on the title of the shorts to do."""
        return self.section == TODO_ROW

    @property
    def clip_group(self):
        """The shorts that the buttons of the panel handle together."""
        return self.desk.todo if self.on_todo else self.shorts_of(self.record)

    def follow_sent(self):
        """A short that is now on YouTube leaves the shorts to do. Stay on it, under its flight."""
        if self.focus_name.startswith(TODO_CLIP) and (clip := self.clip_item) and clip.sent and (
                record := self.desk.flight(clip.owner)):
            self.unfolded, self.focus_name = record.name, clip.key

    # The list

    def fold_mark(self, key):
        return UNFOLDED if self.unfolded == key else FOLDED

    def fold_target(self):
        """The line that the fold key opens or closes: the one under the cursor, or the one that holds it."""
        if self.section:
            return self.section
        if self.focus_name.startswith(TODO_CLIP):
            return TODO_ROW
        item = self.clip_item
        if isinstance(item, Compilation):
            return item.key
        if item or self.member:
            return self.unfolded
        record = self.record
        return record.name if self.shorts_of(record) else ""

    def fold(self):
        if not (key := self.fold_target()):
            return
        if key in SECTION_ROWS:
            self.folded ^= {key}
            self.focus_name = key
        elif not self.is_folded(key):
            self.unfolded, self.focus_name = "", key  # the lines under it are gone
        else:
            self.unfolded = key
            self.call_after_refresh(self.show_unfolded, key)

    def is_folded(self, key):
        return key in self.folded if key in SECTION_ROWS else key != self.unfolded

    @property
    def unfolds(self):
        """The line under the cursor has lines to show."""
        return self.fold_target() == self.subject and self.is_folded(self.subject)

    @property
    def folds(self):
        """The line under the cursor shows its lines."""
        return self.fold_target() == self.subject and not self.is_folded(self.subject)

    @property
    def parent_line(self):
        """The line that holds the one under the cursor."""
        if self.section or self.focus_name in self.fixed_rows:
            return ""
        if (key := self.fold_target()) and key != self.subject:
            return key
        if isinstance(self.clip_item, Compilation):
            return COMPILATIONS_ROW
        if self.record:
            return PUBLISHED_ROW if self.record.status == Status.PUBLISHED else FLIGHTS_ROW
        return ""

    def show_unfolded(self, key):
        """Scroll the list down to the lines that just appeared, but keep their parent in view."""
        table = self.query_one("#flights", Rows)
        if key not in table.names or key != self.unfolded:
            return
        parent = table.names.index(key)
        item = self.desk.find(key)
        count = len(item.plan.flights) if item else len(self.shorts_of(self.station.get(key)))
        hidden = parent + count + 1 - round(table.scroll_y) - table.scrollable_content_region.height
        if hidden > 0:
            table.scroll_to(y=min(parent, table.scroll_y + hidden), animate=False)

    def short_rows(self, record, row):
        for clip in self.shorts_of(record) if self.unfolded == record.name else ():
            cut = clip.cuts[0]
            yield row(clip.key, "", f"{CHILD}{clip.number} {figure(cut.type)[1].capitalize()}", clip.seconds,
                      f"{cut.score:.1f}", self.clip_state(clip), figure(cut.type)[2])

    def todo_rows(self, row):
        for clip in self.desk.todo:
            cut = clip.cuts[0]
            record = self.desk.flight(clip.owner)
            yield row(TODO_CLIP + clip.key, "", f"{CHILD}{clip.number} {figure(cut.type)[1].capitalize()}", clip.seconds,
                      f"#{record.number}" if record.number else "", self.clip_state(clip), figure(cut.type)[2])

    def compilation_rows(self, row):
        for item in self.desk.compilations:
            yield row(item.key, "", self.fold_mark(item.key) + self.desk.compilation_label(item.plan), item.plan.length,
                      f"×{len(item.plan.flights)}", self.compilation_state(item))
            if self.unfolded != item.key:
                continue
            for digest in item.plan.flights:
                record = self.desk.flight(digest)
                cuts = [cut for cut in item.plan.cuts or () if cut.flight == digest]
                state = "" if item.plan.cuts is None else count_label(len(cuts), "cut") if cuts else "Nothing kept"
                yield row(f"{MEMBER}{item.plan.name} {digest}", "", CHILD + (self.flight_name(record).strip() if record else "Missing"),
                          sum(cut.seconds for cut in cuts) if cuts else None,
                          f"#{record.number}" if record and record.number else "", Text(state, MUTED), MUTED)

    def clip_state(self, clip):
        status = clip.status
        if status in (Status.RENDERING, Status.PUBLISHING):
            return self.job_state(clip.render if status == Status.RENDERING else clip.publish)
        if clip.waiting:
            return Text("Queued to publish", OSD_WHITE)
        if status == Status.PUBLISHED:
            if at := clip.publication.scheduled:
                return Text(f"Public {release_label(at)}", GREEN)
            return Text("Public" if clip.publication.publish_at else clip.publication.privacy.capitalize(), MUTED)
        if clip.publish and clip.publish.error:
            return Text("Publish failed", RED)
        name, color = {
            Status.READY: ("Ready to render", OSD_WHITE), Status.QUEUED: ("Queued", OSD_WHITE),
            Status.FAILED: ("Render failed", RED), Status.RENDERED: ("Ready to publish", GREEN),
            Status.RESUME: ("Upload interrupted", AMBER),
        }[status]
        return Text(name, color)

    def compilation_state(self, item):
        if item.electing:
            return self.job_state(item.election)
        if item.clip:
            return self.clip_state(item.clip)
        return Text("Election failed", RED) if item.election and item.election.error else Text("Choose moments", OSD_WHITE)

    # The part of a flight panel about its shorts

    def searching(self, record):
        """The search runs, or its scene still plays."""
        job = record.search
        if not job or job.done and (job.error or not record.trace.later):
            return False
        return job.active or not played(record.trace.later, self.station.clock())

    def has_shorts_section(self, record):
        return record.status in (Status.RENDERED, Status.RESUME, Status.PUBLISHED) and bool(
            record.digest in self.desk.plans or self.desk.can_search(record) or record.search and record.search.active)

    def shorts_key(self, record):
        """What changes the widgets of this part."""
        return (record.digest in self.desk.plans, self.searching(record), bool(record.trace), self.desk.can_search(record),
                bool(record.search and record.search.active), self.unsent != [])

    @property
    def unsent(self):
        """The shorts of the panel to publish together. The pilot retries an interrupted upload on its own."""
        return [clip for clip in self.clip_group if not clip.sent and clip.status != Status.RESUME]

    def shorts_section(self, record):
        if self.searching(record):  # the scene has its own title and timeline, and it needs the room
            if record.search.active:
                yield line(id="search-line", classes="gap")
            if record.trace:
                yield SyncScope(record, id="sync-scope", classes="gap")
            if record.search.active:
                yield Horizontal(secondary("Stop search", "stop-search"), classes="buttons")
            return
        yield line("SHORTS", id="shorts-title", classes="section gap")
        if self.shorts_of(record):
            yield line(id="shorts-strip")
        with Horizontal(classes="buttons"):
            if self.shorts_of(record):
                yield secondary("Render all", "render-all")
            if self.desk.can_search(record) and not record.trace.has_replay:  # V shows it again
                yield secondary("Watch the search" if record.digest in self.desk.plans else "Find shorts", "search")
        if record.status == Status.PUBLISHED and self.unsent:
            yield from self.publication_controls()

    def publication_controls(self):
        yield line("PUBLICATION OF THE SHORTS", classes="section gap")
        with Horizontal(classes="field"):
            yield select("clip-visibility", VISIBILITIES, self.unsent[0].visibility)
            yield button("Publish all", "publish-all")
        with Horizontal(classes="field gap"):
            yield button("Publish every", "publish-every")
            yield Input(self.hours, id="hours", compact=True, type="integer", max_length=3, select_on_focus=False)
            yield line("hours, public")

    def todo_view(self):
        yield line("SHORTS TO DO", classes="section")
        yield line(id="todo-info", classes="gap")
        if self.unsent:
            yield from self.publication_controls()

    def paint_todo(self):
        clips = self.desk.todo
        count = {status: sum(clip.status == status for clip in clips) for status in Status}
        rows = [("Shorts", f"{len(clips)} · {format_clock(round(sum(clip.seconds for clip in clips)))}"),
                ("To render", str(sum(not clip.path for clip in clips))),
                ("To publish", str(count[Status.RENDERED]))]
        rows += [(name, Text(str(count[status]), color)) for name, status, color in (
            ("Failed", Status.FAILED, RED), ("Interrupted", Status.RESUME, AMBER)) if count[status]]
        if blocked := sum(bool(self.desk.obstacle(clip)) for clip in clips):
            rows.append(("Blocked", Text(f"{blocked} cannot be published yet. Their panels tell why.", AMBER)))
        self.set_text("todo-info", table(rows))
        self.paint_group_buttons()

    def paint_shorts(self, record):
        if self.query_one_optional("#search-line"):
            self.gauge_line("search-line", record.search)
        if not self.query_one_optional("#shorts-title"):
            return
        clips, plan = self.shorts_of(record), self.desk.plans.get(record.digest)
        title = Text("SHORTS  ", f"bold {MUTED}")
        if record.search and record.search.error:
            title.append(record.search.error, f"not bold {RED}")
        elif clips:
            title.append(f"{len(clips)} · {format_clock(round(sum(clip.seconds for clip in clips)))}", f"not bold {OSD_WHITE}")
            for name, count in (("rendered", sum(clip.path is not None for clip in clips)),
                                ("published", sum(clip.sent for clip in clips))):
                if count:
                    title.append(f" · {count} {name}", f"not bold {MUTED}")
        elif plan:
            best = "no sequence of action" if plan.best is None else f"the best sequence has a score of {plan.best:.1f}"
            title.append(f"None, {best}. A short needs {MIN_SCORE:.1f}.", f"not bold {MUTED}")
        self.set_text("shorts-title", title)
        if (strip := self.query_one_optional("#shorts-strip", Static)) and strip.size.width:
            self.set_text("shorts-strip", shorts_strip(plan, strip.size.width))
        self.paint_group_buttons()

    def paint_group_buttons(self):
        publishable = bool(self.publishable)
        for name, enabled in (("render-all", bool(self.renderable)), ("publish-all", publishable),
                              ("publish-every", publishable and self.release_hours is not None)):
            if widget := self.query_one_optional("#" + name, Button):
                widget.disabled = not enabled

    @property
    def renderable(self):
        """The shorts of the panel that have no video."""
        return [clip for clip in self.clip_group if not clip.path and self.desk.can_render(clip)]

    @property
    def publishable(self):
        return [clip for clip in self.unsent if self.desk.can_publish(clip)]

    @property
    def release_hours(self):
        return int(self.hours) if self.hours.isdecimal() and 0 < int(self.hours) <= MAX_HOURS else None

    # The panels of a short and of a compilation

    def clip_layout(self, item):
        clip = self.shown_clip
        key = (item.key, item.electing, bool(item.trace), self.showing_election(item),
               self.desk.can_delete(item)) if isinstance(item, Compilation) else (item.key,)
        return key + ((clip.identity, clip.status, clip.waiting, id(clip.preview), clip.publish and clip.publish.error,
                       self.desk.can_render(clip)) if clip else ())

    def showing_election(self, item):
        return item.electing or not played(item.trace.later, self.station.clock())

    def short_view(self):
        yield line(id="clip-title-line")
        yield from self.clip_body(self.clip_item)

    def compilation_view(self):
        item = self.clip_item
        yield line(id="clip-title-line")
        if self.showing_election(item):
            if item.electing:
                yield line(id="clip-pipeline", classes="live")
            if item.trace:
                yield SyncScope(item, id="sync-scope")
            if item.electing:
                yield Horizontal(secondary("Stop", "stop-clip"), classes="buttons")
                return
        elif item.election and item.election.error:
            yield line(Text(item.election.error, RED), classes="gap")
        if not (item.clip and (item.clip.active or item.clip.sent)):
            with Horizontal(classes="field"):
                yield line("LENGTH", classes="section")
                yield Input(str(round(item.seconds)), id="length", compact=True, type="integer", max_length=3,
                            select_on_focus=False)
                yield line("seconds, about")
        if item.clip:
            yield from self.clip_body(item.clip, picture=not self.showing_election(item))
        else:
            yield line(id="clip-info", classes="gap")
            with Horizontal(classes="buttons"):
                yield from self.compilation_buttons(item)

    def compilation_buttons(self, item):
        if item.clip and self.desk.can_elect(item):
            yield secondary("Choose the moments again", "elect")
        if item.trace.has_replay and not self.showing_election(item):
            yield secondary("Watch the election", "watch-election")
        if self.desk.can_delete(item):
            yield secondary("d  Delete", "delete-compilation")

    def clip_body(self, clip, picture=True):
        """The common part of the two panels."""
        item = self.clip_item
        if clip.rendering or clip.publish and clip.publish.active:
            yield line(id="clip-pipeline", classes="gap")
        for error in (clip.render and clip.render.error, clip.publish and clip.publish.error, clip.preview_error):
            if error:
                yield line(Text(error, RED), classes="gap")
        if clip.status == Status.RESUME and not clip.active:
            yield line(Text("The upload stopped before its end. A retry first looks for the video on the channel.", AMBER),
                       classes="gap")
        if clip.status == Status.RENDERED and not clip.waiting and clip.heading is not None:
            with Horizontal(classes="field"):
                yield line(id="clip-title-label")
                yield button("Reset", "reset-clip-title")
            yield Input(clip.heading, id="clip-title", compact=True, select_on_focus=False)
            with Horizontal(classes="field"):
                yield line("VISIBILITY", classes="section")
                yield select("clip-visibility", VISIBILITIES, clip.visibility)
        if picture:
            yield Thumbnail(id="picture")
        yield line(id="clip-info", classes="gap")
        with Horizontal(classes="buttons"):
            if clip.active:
                yield secondary("Stop", "stop-clip")
            if clip.path:
                yield button("v  Play the video", "play")
            if clip.path and self.desk.can_render(clip):
                yield secondary("r  Render again", "rerender")
            if clip.link:
                yield secondary("Copy link", "copy-clip")
            if isinstance(item, Compilation):
                yield from self.compilation_buttons(item)

    def paint_clip(self):
        item, clip, s = self.clip_item, self.shown_clip, self.station
        compilation = isinstance(item, Compilation)
        if compilation:
            name, state = f"Compilation  {self.desk.compilation_label(item.plan)}", self.compilation_state(item)
        else:
            record = self.desk.flight(clip.owner)
            name, state = f"{record.full_name.strip() if record else 'Missing flight'}  Short {clip.number}", self.clip_state(clip)
        self.set_text("clip-title-line", Text(name, "bold").append("  ").append_text(state))
        if self.query_one_optional("#clip-pipeline"):
            self.gauge_line("clip-pipeline", item.election if compilation and item.electing else
                            clip.publish if clip.status == Status.PUBLISHING else clip.render)
        if scope := self.query_one_optional(SyncScope):
            scope.play(s.clock(), synced=True)
        if picture := self.query_one_optional("#picture", Thumbnail):
            picture.show(self.clip_frame(clip))
        if self.query_one_optional("#clip-info"):
            self.set_text("clip-info", self.compilation_info(item) if compilation else self.short_info(clip))
        if self.query_one_optional("#clip-title-label"):
            error = metadata_error(clip.heading)
            label = Text(f"TITLE  {len(clip.heading)} / {TITLE_LIMIT}", RED if error else MUTED)
            if clip.title is not None:
                label.append("  edited", AMBER)
            self.set_text("clip-title-label", label)
            self.query_one("#reset-clip-title").display = clip.title is not None

    def clip_frame(self, clip):
        """A picture of the best cut, at its strongest figure."""
        cut = max(clip.cuts, key=lambda cut: cut.score)
        event = max(cut.events, key=lambda event: event.strength, default=None)
        record = self.desk.flight(cut.flight)
        at = (event.start + event.end) / 2 if event else (cut.start + cut.end) / 2
        return self.station.picture(record.media.video, at) if record and record.media else None

    def publication_rows(self, clip):
        if clip.sent:
            rows = [("Title", clip.publication.title), ("Link", clip.link)]
            if at := clip.publication.scheduled:
                rows.append(("Public on", release_label(at)))
            return rows
        obstacle = self.desk.obstacle(clip)
        return [("Publish", Text(obstacle, AMBER))] if obstacle else []

    def short_info(self, clip):
        cut, = clip.cuts
        return table([
            ("Figures", figures_label(cut.events)), ("Score", f"{cut.score:.1f}"),
            ("In flight", f"{format_clock(round(cut.start))} to {format_clock(round(cut.end))}, {cut.seconds:.0f} s"),
            *self.publication_rows(clip)])

    def compilation_info(self, item):
        plan = item.plan
        rows = [("Flights", str(len(plan.flights)))]
        if plan.cuts is None:
            return table([*rows, ("Next", "Choose the best moments of these flights.")])
        rows.append(("Length", f"{format_clock(round(plan.length))}, {count_label(len(plan.cuts), 'cut')}"))
        rows += self.publication_rows(item.clip)
        position = 0.0
        for cut in plan.cuts:
            record = self.desk.flight(cut.flight)
            number = f"#{record.number}  " if record and record.number else ""
            rows.append((format_clock(round(position)), Text(f"{number}{cut.seconds:.0f} s  ", OSD_WHITE).append_text(
                figures_label(cut.events))))
            position += cut.seconds
        return table(rows)

    # Actions

    def todo_go(self):
        """The next step of all the shorts to do."""
        if clips := self.renderable:
            return f"RENDER {count_label(len(clips), 'SHORT')}", partial(self.desk.render, clips)
        if not self.station.authorized:
            return "SIGN IN TO YOUTUBE", self.open_settings
        if clips := self.publishable:
            return f"PUBLISH {count_label(len(clips), 'SHORT')}…", partial(self.confirm_publish, clips)
        return "SHORTS IN PROGRESS" if any(clip.active for clip in self.desk.todo) else "CHECK THE SHORTS", None

    def clip_go(self):
        """The next step of the short or the compilation on screen."""
        item, clip = self.clip_item, self.shown_clip
        if isinstance(item, Compilation):
            if item.electing:
                return "CHOOSING THE MOMENTS", None
            if clip is None:
                return "CHOOSE THE MOMENTS", partial(self.desk.elect, item) if self.desk.can_elect(item) else None
            noun = "COMPILATION"
        else:
            noun = f"SHORT {clip.number}"
        status = clip.status
        if clip.waiting:
            return "QUEUED TO PUBLISH", None
        if status in (Status.READY, Status.FAILED):
            return (f"RENDER {noun}", partial(self.desk.render, [clip])) if self.desk.can_render(clip) else ("VIDEO MISSING", None)
        if status == Status.PUBLISHED:
            return "OPEN ON YOUTUBE", partial(self.station.open, clip.link)
        if status in (Status.RENDERED, Status.RESUME):
            if self.desk.obstacle(clip):  # the panel tells it
                return "CANNOT PUBLISH YET", None
            if not self.station.authorized:
                return "SIGN IN TO YOUTUBE", self.open_settings
            if clip.title is not None and metadata_error(clip.title):
                return "CHECK THE TITLE", None
            if status == Status.RESUME:
                return f"RETRY {noun}…", partial(self.confirm_publish, [clip])
            return f"PUBLISH {noun}…", partial(self.confirm_publish, [clip]) if self.desk.can_publish(clip) else None
        return status.upper(), None

    def confirm_publish(self, clips, hours=None):
        """Show what goes to YouTube and when. Nothing is sent before this."""
        from .app import Confirm

        if not clips:
            return
        times = self.desk.release_times(len(clips), hours) if hours else [None] * len(clips)
        rows = []
        for clip, name, at in zip(clips, self.desk.titles(clips), times):
            if hours:
                clip.visibility = "Public"
                when = f"Public {release_label(at)}" if at else "Public now"
            else:
                when = clip.visibility
            rows.append(f"{when:<20} {name}")
        copy = "\n".join(rows)
        if missing := sum(not clip.path for clip in clips):
            copy += f"\n\nThe station first renders {count_label(missing, 'missing video')}."
        if hours:
            copy += ("\n\nAll are uploaded now. YouTube keeps them private and publishes each one at its time, "
                     "even with this computer off.")
        if clips[0].status == Status.RESUME:
            copy += "\n\nCheck YouTube Studio first: this clip must not be there already."

        def accept(yes):
            if yes:
                self.desk.publish(clips, times)

        self.push_screen(Confirm(f"PUBLISH {count_label(len(clips), 'CLIP')}", copy, "Publish"), accept)

    def compilation_flights(self):
        """The ticked published flights, whose files are in their final place."""
        return [r for r in self.station.recordings if r.selected and r.status == Status.PUBLISHED and r.media]

    def clip_actions(self):
        """The keys of the short or the compilation on screen."""
        item, clip, actions = self.clip_item, self.shown_clip, {}
        if self.fold_target():
            actions["h"] = ("Fold", "fold")
        if clip and clip.path:
            actions["v"] = ("Play", "play")
            if self.desk.can_render(clip):
                actions["r"] = ("Render again", "rerender")
        if clip and clip.link:
            actions["o"] = ("Open on YouTube", "open-clip")
        if isinstance(item, Compilation) and self.desk.can_delete(item):
            actions["d"] = ("Delete", "delete-compilation")
        return actions

    def clip_action(self, name):
        """Do an action of this module. Return False for another one."""
        from .app import Confirm

        desk, item, clip, record = self.desk, self.clip_item, self.shown_clip, self.record
        if name == "fold":
            self.fold()
        elif name == "compile":
            flights = self.compilation_flights()
            if key := desk.create_compilation(flights):
                for r in flights:
                    r.selected = False
                self.unfolded = self.focus_name = key
        elif name == "search":
            desk.search(record)
        elif name == "stop-search":
            desk.stop(record.search)
        elif name == "render-all":
            desk.render(self.renderable)
        elif name == "publish-all":
            self.confirm_publish(self.publishable)
        elif name == "publish-every":
            if self.release_hours is not None:
                self.confirm_publish(self.publishable, self.release_hours)
        elif name == "elect":
            desk.elect(item)
        elif name == "watch-election":
            self.push_screen(SyncReplay(item))
        elif name == "delete-compilation":
            self.push_screen(Confirm("DELETE COMPILATION", "Remove it from the list?\n\nThe flights, its video and its upload stay.",
                                     "Delete"), lambda yes: self.delete_compilation(item) if yes else None)
        elif name == "stop-clip":
            self.stop_clip()
        elif name == "play":
            self.station.open(clip.path.resolve().as_uri())
        elif name == "rerender":
            desk.render([clip])
        elif name == "open-clip":
            self.station.open(clip.link)
        elif name == "copy-clip":
            self.copy_to_clipboard(clip.link)
            self.notify("Link copied.")
        elif name == "reset-clip-title":
            clip.title = None
            self.body_key = None
        else:
            return False
        return True

    def delete_compilation(self, item):
        self.desk.delete(item)
        self.focus_name = ""

    def stop_clip(self):
        """Stop the job on screen: an election, a publication or a render."""
        item, clip = self.clip_item, self.shown_clip
        if isinstance(item, Compilation) and item.electing:
            self.desk.stop(item.election)
        elif clip and clip.sending:
            self.desk.stop_publish()
        elif clip and clip.rendering:
            self.desk.stop(clip.render)

    def edit_clip(self, id, value, owner):
        item = self.desk.find(owner)
        clip = item.clip if isinstance(item, Compilation) else item
        if id == "clip-title":
            if clip and value != clip.heading:
                clip.title = value
        elif id == "hours":
            self.hours = value
        elif id == "length" and isinstance(item, Compilation) and value.isdecimal() and int(value):
            item.seconds = float(value)

    def choose_visibility(self, value, owner):
        item = self.desk.find(owner)
        if item:
            clips = [item.clip if isinstance(item, Compilation) else item]
        else:  # the panel of several shorts
            clips = self.unsent if owner == self.subject else []
        if clips and clips[0] and clips[0].visibility != value:  # a panel that opens also sends the value that it shows
            for clip in clips:
                clip.visibility = value
