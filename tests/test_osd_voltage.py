"""Find and read the OSD voltage on drawn pictures, and check the pictures that the optical flow hands over."""
import subprocess

import numpy as np
import pytest
from test_flight_sync import Collect

from fpv_ground_station.osd_voltage import (
    BATCH_FRAMES, CELL_LEFTS, CELL_TOP, FRAME_H, FRAME_W, NTSC_H, SIGHTINGS, VoltageReader, draw_text, find_text,
)
from fpv_ground_station.sync import compute_flow, video_frame_times


def pictures(rng, count, height=FRAME_H):
    """Repeat a few scenes, which are slow to draw."""
    scenes = [picture(rng, height) for _ in range(7)]
    return (scenes[i % len(scenes)].copy() for i in range(count))


def picture(rng, height=FRAME_H) -> np.ndarray:
    """A scene with broad shapes and noise. NTSC pictures leave the bottom of the buffer empty."""
    image = np.zeros((FRAME_H, FRAME_W), np.uint8)
    y, x = np.mgrid[:height, :FRAME_W]
    scene = 110 + 60 * np.sin(x / rng.uniform(30, 90) + rng.uniform(0, 6)) * np.cos(y / rng.uniform(30, 90))
    image[:height] = np.clip(scene + rng.normal(0, 8, scene.shape), 0, 255)
    return image


@pytest.mark.parametrize(("height", "left", "top"), [
    (FRAME_H, 24, 512), (NTSC_H, 504, 432), (FRAME_H, 300, 0),
])
def test_reader_finds_the_text_anywhere_and_reads_every_digit(height, left, top) -> None:
    rng = np.random.default_rng(3)
    reader = VoltageReader()
    searched = BATCH_FRAMES * (SIGHTINGS - 1) + 1
    shown = {}
    for i, image in enumerate(pictures(rng, searched + 60, height)):
        volts = f"{rng.integers(200, 500) / 100:.2f}"
        draw_text(image, volts, left, top)
        reader.feed(i / 30, image)
        shown[i / 30] = float(volts)
        if i < searched - 1:
            assert reader.sample() is None
    assert reader.position == (left, top)
    result = reader.readings()
    assert result.box == pytest.approx((left / 720, top / height, (left + 144) / 720, (top + 40) / height))
    assert len(result.times) == 60 and result.tried
    assert all(abs(x * 720 - left) >= 144 or abs(y * height - top) >= 40 for x, y in result.tried)
    assert [shown[time] for time in result.times] == result.volts.tolist()
    assert all(crop.volts == shown[crop.time] and crop.image.shape == (52, 156) for crop in result.crops)

    first = reader.sample()
    assert len(first.times) == 60
    assert not len(reader.sample().times)


def test_a_picture_without_the_voltage_is_not_read() -> None:
    rng = np.random.default_rng(3)
    reader = VoltageReader()
    for i, image in enumerate(pictures(rng, BATCH_FRAMES * (SIGHTINGS + 2))):
        reader.feed(i / 30, image)
    assert reader.position is None and reader.readings() is None
    assert find_text(np.zeros((FRAME_H, FRAME_W), np.uint8)) is None


def test_a_hidden_digit_leaves_the_frame_out() -> None:
    rng = np.random.default_rng(3)
    reader = VoltageReader()
    hidden = BATCH_FRAMES * SIGHTINGS
    for i, image in enumerate(pictures(rng, hidden + 10)):
        draw_text(image, "3.61", 24, 512)
        if i == hidden:
            image[512 + CELL_TOP:512 + CELL_TOP + 28, 24 + CELL_LEFTS[2]:24 + CELL_LEFTS[2] + 20] = 120
        reader.feed(i, image)
    times = reader.readings().times
    assert hidden not in times and {hidden - 1, hidden + 1} <= set(times)


@pytest.mark.parametrize("size", ["720x576", "720x480", "320x240"])
def test_the_flow_pass_hands_over_full_pictures(tmp_path, ffmpeg_binaries, size) -> None:
    ffmpeg, ffprobe = ffmpeg_binaries
    video = tmp_path / "test.avi"
    subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=30:duration=2",
                    "-c:v", "mjpeg", str(video)], check=True)
    gray = subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-i", str(video), "-vf", "format=gray",
                           "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    width, height = map(int, size.split("x"))
    expected = np.frombuffer(gray, np.uint8).reshape(-1, height, width)
    pts = video_frame_times(ffprobe, video)
    fed = []

    class Reader(VoltageReader):
        def feed(self, time, image):
            fed.append((time, image[:height, :width].copy()))
            super().feed(time, image)

    observer = Collect()
    compute_flow(ffmpeg, video, pts, observer, voltage=Reader())
    assert [time for time, _ in fed] == pts.tolist()
    np.testing.assert_array_equal([image for _, image in fed], expected)
    assert all(sample.voltage is None for sample in observer.items)
