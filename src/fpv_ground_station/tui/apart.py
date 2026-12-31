"""Run the long computations in a process of their own.

Python runs one thread at a time. Decoding a log or drawing the telemetry in a thread of the station therefore delays
each key press, for up to a second. A child process has its own interpreter, so the station stays quick.

The child gets a function and its arguments on stdin and answers on stdout, both as pickles. The calls that the function
makes on its observer come back here and reach the real observer. Closing stdin asks a job with an observer
to stop, so it also stops if the station goes away. The jobs without one take seconds.

This is a plain subprocess, not `multiprocessing`, which would import the program that started the station once more.
"""

import os
import pickle
import subprocess
import sys
import threading
from contextlib import suppress
from tempfile import TemporaryFile
from time import monotonic

from ..console import JobObserver
from ..errors import FpvError

CHECK_SECONDS = .1     # between two looks at a cancellation
PROGRESS_SECONDS = .05  # between two progress reports. A render reports each frame


class Stopped(FpvError):
    """A worker reached a cancellation checkpoint."""


class LivePreview(JobObserver):
    """Sample the live preview next to the render, since it needs the telemetry of the frames, and hand it to show_frame."""

    PREVIEW_INTERVAL = .5  # seconds between two samples
    clock = staticmethod(monotonic)
    _preview_at = float("-inf")
    _sampler = None

    def preview(self, ffmpeg, source, seconds, frames=None):
        """Sample on a side thread, at most one at a time, so that the render never waits for the picture."""
        if not self.wants_sync:
            return
        now = self.clock()
        if now < self._preview_at or (self._sampler and self._sampler.is_alive()):
            return
        self._preview_at = now + self.PREVIEW_INTERVAL
        with suppress(Exception):  # The preview is optional. It must not fail the render.
            from . import preview as live

            seconds, output, telemetry = live.snapshot(frames, seconds)

            def sample():
                with suppress(OSError):  # nobody looks any more
                    self.show_frame(live.PreviewFrame(live.read_picture(ffmpeg, source, seconds), seconds, output, telemetry))

            self._sampler = threading.Thread(target=sample, name="render-preview", daemon=True)
            self._sampler.start()

    def show_frame(self, frame):
        pass


def run_apart(function, *args, observer=None):
    """Call `function` in a child process and return its result, or raise its error.

    The function must be importable. It gets `observer` only if there is one.
    """
    with TemporaryFile() as errors:
        child = subprocess.Popen([sys.executable, "-m", __spec__.name], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=errors)
        done = threading.Event()

        def hang_up():
            with suppress(OSError):  # the child can be gone, with a part of the request still in the buffer
                child.stdin.close()

        def watch():
            while not done.wait(CHECK_SECONDS):
                try:
                    observer.check()
                except FpvError:
                    hang_up()
                    return

        watcher = threading.Thread(target=watch, name="apart-watch", daemon=True)
        try:
            with suppress(OSError):  # The child is gone. The end of its answers tells it below.
                pickle.dump((function, args, None if observer is None else observer.wants_sync), child.stdin)
                child.stdin.flush()
            if observer is not None:
                watcher.start()
            while True:
                try:
                    kind, content = pickle.load(child.stdout)
                except (EOFError, pickle.UnpicklingError):
                    errors.seek(0)
                    lines = errors.read().decode("utf-8", "replace").strip().splitlines()
                    raise FpvError("The job ended without a result." + (f" {lines[-1]}" if lines else "")) from None
                if kind == "result":
                    return content
                if kind == "error":
                    raise content
                getattr(observer, kind)(*content)
        finally:
            done.set()
            if watcher.is_alive():
                watcher.join()
            child.stdout.close()  # a child that still writes stops there
            hang_up()
            child.wait()


class _Relay(LivePreview):
    """The observer inside the child. It sends each call to the station."""

    def __init__(self, send, wants_sync):
        self.wants_sync, self.send = wants_sync, send
        self.stopped = threading.Event()
        self.reported = float("-inf")

    def check(self):
        if self.stopped.is_set():
            raise Stopped("Stopped.")

    def stage(self, name):
        self.reported = float("-inf")
        self.send("stage", (name,))

    def progress(self, done, total):
        now = monotonic()
        if done >= total or now - self.reported >= PROGRESS_SECONDS:
            self.reported = now
            self.send("progress", (done, total))

    def message(self, text):
        self.send("message", (text,))

    def sync(self, item):
        self.send("sync", (item,))

    def show_frame(self, frame):
        self.send("show_frame", (frame,))


def _private_streams():
    """Take the two pipes away from the usual streams.

    A stray print must not end up between the answers. ffmpeg must not inherit the pipe that a thread is reading either,
    since on Windows the start of a program that inherits it waits for the end of that read.
    """
    requests, answers = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    os.close(null)
    return requests, answers


def main():
    requests, answers = _private_streams()
    lock = threading.Lock()  # the preview and the search for shorts have their own threads

    def send(kind, content):
        data = pickle.dumps((kind, content))
        with lock:
            answers.write(data)
            answers.flush()

    function, args, wants_sync = pickle.load(requests)
    options = {}
    if wants_sync is not None:
        options["observer"] = relay = _Relay(send, wants_sync)

        def wait_for_stop():
            requests.read()
            relay.stopped.set()

        threading.Thread(target=wait_for_stop, daemon=True).start()
    try:
        answer = "result", function(*args, **options)
    except Exception as exc:
        try:
            pickle.loads(pickle.dumps(exc))
        except Exception:  # it holds something that cannot travel
            exc = FpvError(str(exc))
        answer = "error", exc
    with suppress(OSError):  # the station is gone
        send(*answer)


if __name__ == "__main__":
    # Under its real name, so that the classes of this module are the same on both sides.
    from fpv_ground_station.tui import apart

    apart.main()
    # Skip the wait for the threads that still read a pipe.
    os._exit(0)
