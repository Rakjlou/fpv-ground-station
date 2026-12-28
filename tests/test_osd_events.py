"""Check OSD edge guards and the alignment of short decoded spans to the full frame timeline."""

import subprocess

import numpy as np
import pytest

from fpv_ground_station import osd_events
from fpv_ground_station.osd_events import DECODE_RADIUS_S, OsdEdge, _decode, locate, lookup
from fpv_ground_station.sync import video_frame_times


@pytest.mark.parametrize("armed", [False, True], ids=["STATS", "ARMED"])
@pytest.mark.parametrize("case", ["clean", "already present", "gap", "freeze", "outside search"])
def test_locate_edge(armed, case) -> None:
    times = np.arange(10) / 30
    predicted = (times[4] + times[5]) / 2
    scores = np.full((len(times), 1 if armed else 3), 0.05)
    scores[5:] = 0.5
    if not armed:
        # A partial redraw can show only the bottom of the stats before the next two full frames.
        scores[5, :2] = 0.05
    difference = np.full(len(times), 4.0)
    if case == "already present":
        scores[:] = 0.5
    elif case == "gap":
        times[5:] += 2 / 30
    elif case == "freeze":
        difference[5] = 0
    elif case == "outside search":
        predicted += 0.361
    rows = np.column_stack((times, scores, np.full(len(times), 20), np.full(len(times), 8), difference))
    expected = OsdEdge(times[4], times[5], 576, armed) if case == "clean" else None
    assert locate(rows, predicted, armed, 576) == expected


@pytest.mark.parametrize(("armed", "height"), [(True, 480), (False, 576)])
def test_lookup_crops_the_first_present_frame_and_checks_before_search(monkeypatch, armed, height) -> None:
    times = np.arange(10) / 30
    predicted = (times[4] + times[5]) / 2
    frames = np.zeros((len(times), height, osd_events.FRAME_WIDTH_PX), np.uint8)
    if armed:
        left, top, right, bottom = osd_events.ARMED_GLYPHS
        top += osd_events.ARMED_NTSC_Y_OFFSET_PX
        bottom += osd_events.ARMED_NTSC_Y_OFFSET_PX
    else:
        left, top, right, bottom = osd_events.STATS_TITLE
    frames[5, top:bottom, left:right] = 180
    frames[6:] = 255
    scores = np.full((len(times), 1 if armed else 3), 0.05)
    scores[5:] = 0.5
    rows = np.column_stack((times, scores, np.full(len(times), 20), np.full(len(times), 8), np.full(len(times), 4)))
    calls = []

    def decode(ffmpeg, video, pts, time, origin):
        assert pts is times and time == predicted and origin == 3
        calls.append("decode")
        return times, frames

    monkeypatch.setattr(osd_events, "_decode", decode)
    monkeypatch.setattr(osd_events, "score", lambda *_: rows)

    plain = lookup(None, None, times, 3)(predicted, armed)
    traced = lookup(None, None, times, 3, check=lambda: calls.append("check"), thumbnails=True)(predicted, armed)
    assert calls == ["decode", "check", "decode"]
    assert plain == traced._replace(thumbnail=None) == OsdEdge(times[4], times[5], height, armed)
    assert traced.thumbnail.dtype == np.uint8 and traced.thumbnail.shape[1] == osd_events.THUMBNAIL_WIDTH_PX
    assert traced.thumbnail.min() == 0 and traced.thumbnail.max() == 180


@pytest.mark.parametrize(("container", "origin"), [("avi", 0), ("mkv", 3)])
def test_decode_pairs_pictures_with_pts(tmp_path, ffmpeg_binaries, container, origin) -> None:
    ffmpeg, ffprobe = ffmpeg_binaries
    video = tmp_path / f"seek test.{container}"
    # Missing pictures around the seek verify that pairing is based on PTS, while testsrc makes each picture distinct.
    subprocess.run([
        str(ffmpeg), "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=720x576:rate=30:duration=3",
        "-vf", f"select='not(eq(n,33))*not(eq(n,41))',setpts=PTS+{origin}/TB",
        "-fps_mode", "passthrough", "-c:v", "mjpeg", str(video),
    ], check=True)
    pts, first_pts = video_frame_times(ffprobe, video)
    assert first_pts == origin
    assert np.diff(pts).max() > 0.06
    complete = subprocess.run([
        str(ffmpeg), "-nostdin", "-v", "error", "-i", str(video), "-map", "0:v:0",
        "-vf", "format=gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-",
    ], capture_output=True, check=True).stdout
    full_images = np.frombuffer(complete, np.uint8).reshape(len(pts), 576, 720)

    for predicted in (0.25, 1.65, 2.8):
        in_span = np.abs(pts - predicted) <= DECODE_RADIUS_S
        times, images = _decode(ffmpeg, video, pts, predicted, first_pts)
        assert np.array_equal(times, pts[in_span])
        assert np.array_equal(images, full_images[in_span])

    # A missing timestamp inside the span must make the whole seek unusable.
    assert _decode(ffmpeg, video, np.delete(pts, len(pts) // 2), 1.65, first_pts) is None
