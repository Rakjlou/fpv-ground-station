"""Run small jobs in a real child process."""

import os
import sys
import threading
import time

import pytest

from fpv_ground_station.console import JobObserver
from fpv_ground_station.errors import FpvError
from fpv_ground_station.sync import SyncError
from fpv_ground_station.tui.apart import Stopped, run_apart


class Recorder(JobObserver):
    wants_sync = True

    def __init__(self):
        self.calls, self.cancelled = [], threading.Event()

    def check(self):
        if self.cancelled.is_set():
            raise Stopped("Stopped.")

    def stage(self, name):
        self.calls.append(("stage", name))

    def progress(self, done, total):
        self.calls.append(("progress", done, total))

    def message(self, text):
        self.calls.append(("message", text))
        if text == "waiting":
            self.cancelled.set()

    def sync(self, item):
        self.calls.append(("sync", item))


# The jobs. The child imports this module to find them.

def report(value, *, observer):
    print("A stray print must not reach the station.")
    assert observer.wants_sync
    observer.stage("FRAMES")
    for i in range(1, 101):
        observer.progress(i, 100)
    observer.sync({"item": 1})
    observer.message("done")
    return value * 2, os.getpid()


def refuse():
    raise SyncError("No match.")


def wait(marker, *, observer):
    observer.message("waiting")
    try:
        while True:
            observer.check()
            time.sleep(.01)
    finally:
        marker.write_text("cleaned", encoding="utf-8")


def die():
    print("Out of memory", file=sys.stderr, flush=True)
    os._exit(3)


class Closed(Exception):
    def __init__(self, name, handle):
        super().__init__(f"{name} is closed")


def fail_oddly():
    raise Closed("The port", threading.Lock())


@pytest.fixture(autouse=True)
def importable(monkeypatch, request):
    monkeypatch.setenv("PYTHONPATH", str(request.path.parent))


def test_job_reports_and_returns():
    observer = Recorder()
    value, pid = run_apart(report, 21, observer=observer)
    assert value == 42 and pid != os.getpid()
    progress = [call for call in observer.calls if call[0] == "progress"]
    assert progress[-1] == ("progress", 100, 100) and len(progress) < 100
    assert [call for call in observer.calls if call[0] != "progress"] == [
        ("stage", "FRAMES"), ("sync", {"item": 1}), ("message", "done")]


def test_error_keeps_its_type():
    with pytest.raises(SyncError, match="No match."):
        run_apart(refuse)


def test_error_that_cannot_travel_keeps_its_text():
    with pytest.raises(FpvError, match="The port is closed"):
        run_apart(fail_oddly)


def test_cancelled_job_cleans_up(tmp_path):
    observer = Recorder()
    with pytest.raises(Stopped):
        run_apart(wait, tmp_path / "marker", observer=observer)
    assert (tmp_path / "marker").read_text(encoding="utf-8") == "cleaned"


def test_dead_child_is_an_error():
    with pytest.raises(FpvError, match="without a result. Out of memory"):
        run_apart(die)
