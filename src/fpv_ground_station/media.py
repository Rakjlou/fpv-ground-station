"""Locate FFmpeg tools and read media metadata for rendering and frame selection."""

import json
import math
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Thread
from typing import Any

from .config import Config
from .console import JobObserver
from .errors import FpvError


def is_hidden(path: Path) -> bool:
    # macOS metadata such as AppleDouble files and .DS_Store is not media.
    return path.name.startswith(".")


@lru_cache(maxsize=None)  # the station sorts the same names on each tick
def natural_key(name: str) -> tuple[str | int, ...]:
    return tuple(int(part) if part.isdecimal() else part.casefold() for part in re.split(r"(\d+)", name))


def _resolve_binary(name: str, configured_path: Path | None) -> Path:
    found = shutil.which(name)
    if found is not None:
        return Path(found)
    if configured_path is not None and configured_path.is_file():
        return configured_path
    install = "brew install ffmpeg" if sys.platform == "darwin" else "winget install --id Gyan.FFmpeg -e"
    raise FpvError(f"{name} not found. To install FFmpeg, run {install}")


def resolve_binaries(cfg: Config) -> tuple[Path, Path]:
    return _resolve_binary("ffmpeg", cfg.ffmpeg_path), resolve_ffprobe(cfg)


def resolve_ffprobe(cfg: Config) -> Path:
    return _resolve_binary("ffprobe", cfg.ffprobe_path)


def probe(ffprobe: Path, path: Path, *, show_entries: str | None = None) -> dict[str, Any]:
    entries = ["-show_format", "-show_streams"] if show_entries is None else ["-show_entries", show_entries]
    return _probe_json(ffprobe, path, entries)


def count_video_packets(ffprobe: Path, path: Path) -> int:
    info = _probe_json(
        ffprobe, path, ["-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets"]
    )
    try:
        return int(info["streams"][0]["nb_read_packets"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise FpvError(f"ffprobe did not report a video packet count for {path}.") from exc


def ffprobe_command(ffprobe: Path, path: Path, options: list[str], output_format: str) -> list[Path | str]:
    return [ffprobe, "-v", "error", *options, "-of", output_format, path]


def ffprobe_error(command: list[Path | str], exc: OSError | subprocess.CalledProcessError) -> FpvError:
    if isinstance(exc, subprocess.CalledProcessError):
        return FpvError(f"ffprobe failed for {command[-1]} (exit code {exc.returncode}): {exc.stderr.strip()}")
    return FpvError(f"Cannot run ffprobe ({command[0]}): {exc}")


@contextmanager
def process_stdout(command: list[Path | str], *, encoding: str | None = None):
    """Stream stdout while draining stderr so a decoder cannot block on a full error pipe."""
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding=encoding, errors="replace" if encoding else None)
    errors = []
    reader = Thread(target=lambda: errors.append(proc.stderr.read()), daemon=True)
    reader.start()
    try:
        yield proc.stdout
    except BaseException:
        proc.kill()
        raise
    finally:
        proc.stdout.close()
        code = proc.wait()
        reader.join()
        proc.stderr.close()
    if code != 0:
        stderr = "".join(errors) if encoding else b"".join(errors).decode("utf-8", "replace")
        raise subprocess.CalledProcessError(code, command, stderr=stderr)


def ffmpeg_error(source: Path, exc: subprocess.CalledProcessError) -> FpvError:
    stderr = "\n".join((exc.stderr or "").splitlines()[-20:])
    return FpvError(f"ffmpeg failed for {source} (exit code {exc.returncode}).\n{stderr}")


def run_ffmpeg(command: list[str], duration: float, observer: JobObserver,
               on_position: Callable[[float], None] = lambda seconds: None) -> None:
    """Run ffmpeg and report its position in the output, in seconds."""
    # Follow the report that ffmpeg writes every 0.5 s, because it has no frame callback.
    # Read the pipe as it fills: on Windows, Popen.communicate gives no partial output on a timeout.
    command = [command[0], "-progress", "pipe:1", "-nostats", *command[1:]]
    on_position(0)
    last = 0
    with process_stdout(command, encoding="utf-8") as report:
        for line in report:
            observer.check()
            key, _, value = line.strip().partition("=")
            # The time is N/A until ffmpeg writes the first packet.
            if key == "out_time_us" and value.isdigit() and (position := int(value)) > last:
                last = position
                observer.progress(position, round(duration * 1_000_000))
                on_position(position / 1_000_000)


def run_ffprobe(ffprobe: Path, path: Path, options: list[str], output_format: str) -> str:
    command = ffprobe_command(ffprobe, path, options, output_format)
    try:
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", check=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise ffprobe_error(command, exc) from exc
    return result.stdout


def _probe_json(ffprobe: Path, path: Path, options: list[str]) -> dict[str, Any]:
    stdout = run_ffprobe(ffprobe, path, options, "json")
    try:
        info = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise FpvError(f"Invalid ffprobe JSON response for {path}: {exc}") from exc
    if not isinstance(info, dict):
        raise FpvError(f"Expected a JSON object in the ffprobe response for {path}.")
    return info


def media_duration(info: dict[str, Any]) -> float:
    return float(info["format"]["duration"])


def video_duration(ffprobe: Path, source: Path) -> float:
    info = probe(ffprobe, source, show_entries="format=duration")
    try:
        duration = media_duration(info)
    except (KeyError, TypeError, ValueError) as exc:
        raise FpvError(f"Source duration is unavailable for {source}.") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise FpvError(f"Invalid source duration for {source}.")
    return duration
