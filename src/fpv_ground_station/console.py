"""Show render progress or coordinated progress for the two import devices."""
import sys
import time
from collections.abc import Callable
from pathlib import Path
from threading import Lock

ProgressFn = Callable[[int, int], None]
BAR = 24
IMPORT_BAR = 12
REFRESH_SECONDS = 0.2


def format_clock(seconds: int) -> str:
    """Format as m:ss, or h:mm:ss from one hour onward, for YouTube chapters."""
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


def format_hours(seconds: float) -> str:
    """Format a long total as 5 h 42 min, or 42 min below one hour."""
    hours, minutes = divmod(int(seconds) // 60, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"


def parse_clock(stamp: str) -> int | None:
    units = stamp.split(":")
    if 2 <= len(units) <= 3 and all(unit.isdecimal() and len(unit) <= 3 for unit in units):
        return sum(int(unit) * 60 ** k for k, unit in enumerate(reversed(units)))
    return None


class JobObserver:
    """Observe the current stage and provide a cancellation checkpoint."""

    # The sync builds its trace items only for an observer that shows them.
    wants_sync = False

    def sync(self, item: object) -> None:
        """Receive one item of sync_trace.py."""

    def stage(self, name: str) -> None:
        pass

    def progress(self, done: int, total: int) -> None:
        pass

    def message(self, text: str) -> None:
        pass

    def preview(self, ffmpeg: Path, source: Path, seconds: float, frames: object | None = None) -> None:
        """Offer the current output time and optional overlay for a live preview."""

    def check(self) -> None:
        pass


class Checkpoint(JobObserver):
    """Only stop a job: `check` raises to do it."""

    def __init__(self, check: Callable[[], None]) -> None:
        self.check = check


class ConsoleObserver(JobObserver):
    BARS = {"DECODE LOGS": ("Decoding logs", "logs"), "FRAME TIMES": ("Frame times", ""),
            "OPTICAL FLOW": ("Optical flow", "frames"), "FRAMES": ("Rendering", "frames"),
            "UPLOAD": ("YouTube upload", "B"), "CLIP": ("Rendering clip", "")}

    def __init__(self, message: Callable[[str], None] = print) -> None:
        self._message = message
        self._bar: _ProgressBar | None = None

    def stage(self, name: str) -> None:
        bar = self.BARS.get(name)
        if self._bar is not None:
            self._bar.clear()
        self._bar = progress(*bar) if bar else None
        self.progress = self._bar if self._bar is not None else super().progress

    def message(self, text: str) -> None:
        """Clear any unfinished bar before printing a per-file summary or other message."""
        if self._bar is not None:
            self._bar.clear()
        self._message(text)


def _bar(frac: float, width: int) -> str:
    filled = round(frac * width)
    return "█" * filled + "░" * (width - filled) + f" {frac * 100:3.0f}%"


def _clear_line(stream, width: int) -> None:
    stream.write("\r" + " " * width + "\r")


class _ProgressBar:
    """Track the open terminal line so job messages can print between updates."""

    def __init__(self, label, unit, stream):
        self.label, self.unit, self.stream = label, unit, stream
        self.interactive = stream.isatty()
        self.start = time.monotonic()
        self.last = 0.0
        self.decile = -1
        self.done = False
        self.width = 0

    def clear(self) -> None:
        if self.width:
            _clear_line(self.stream, self.width)
            self.stream.flush()
            self.width = 0

    def __call__(self, done: int, total: int) -> None:
        if self.done:
            return
        now = time.monotonic()
        finished = total > 0 and done >= total
        frac = min(1.0, done / total) if total > 0 else 0.0
        elapsed = now - self.start
        rate = done / elapsed if elapsed > 0 else 0.0
        if self.interactive:
            if not finished and now - self.last < REFRESH_SECONDS:
                return
            self.last = now
            unit = self.unit
            detail = f"{done}/{total} {unit}".rstrip() if unit else ""
            speed = f"{rate:.0f} {unit}/s" if unit and rate else ""
            eta = f"{format_clock(round((total - done) / rate))} remaining" if rate and not finished else format_clock(round(elapsed))
            line = f"    {self.label:<14} {_bar(frac, BAR)}  {detail}  {speed}  {eta}".rstrip() + " " * 4
            line = line.ljust(self.width)
            self.stream.write("\r" + line + ("\n" if finished else ""))
            self.stream.flush()
            self.width = 0 if finished else len(line)
        else:
            decile = int(frac * 10)
            if decile != self.decile or finished:
                self.decile = decile
                self.stream.write(f"    {self.label}: {frac * 100:3.0f}%\n")
                self.stream.flush()
        self.done = finished


def progress(label: str, unit: str = "", stream=None) -> _ProgressBar:
    """Draw a progress bar in a terminal, or print a line every 10% elsewhere."""
    return _ProgressBar(label, unit, stream or sys.stdout)


class ImportConsole:
    """Keep both devices on one terminal line and serialize messages and progress."""

    def __init__(self, stream=None) -> None:
        self.stream = stream or sys.stdout
        self.interactive = self.stream.isatty()
        self.lock = Lock()
        self.bars: dict[str, str] = {}
        self.width = 0

    def message(self, message: str) -> None:
        with self.lock:
            if self.width:
                _clear_line(self.stream, self.width)
                self.width = 0
            print(message, file=self.stream, flush=True)

    def progress(self, label: str, unit: str = "") -> ProgressFn:
        if not self.interactive:
            update = progress(label, unit, self.stream)

            def update_lines(done: int, total: int) -> None:
                with self.lock:
                    update(done, total)

            return update_lines

        start = time.monotonic()
        last = float("-inf")

        def update_bar(done: int, total: int) -> None:
            nonlocal last
            with self.lock:
                now = time.monotonic()
                finished = done >= total
                if not finished and now - last < REFRESH_SECONDS:
                    return
                last = now
                frac = min(1.0, done / total) if total else 1.0
                elapsed = now - start
                eta = f"{format_clock(round((total - done) * elapsed / done))} remaining" if done and not finished else format_clock(round(elapsed))
                self.bars[label] = f"{label} {_bar(frac, IMPORT_BAR)}  {eta}"
                line = "    " + "  |  ".join(self.bars.values())
                self.stream.write("\r" + line.ljust(self.width))
                self.width = len(line)
                if finished:
                    del self.bars[label]
                    if not self.bars:
                        self.stream.write("\n")
                        self.width = 0
                self.stream.flush()

        return update_bar
