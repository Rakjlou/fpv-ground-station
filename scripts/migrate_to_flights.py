"""Move the uploads of state.json and the finished renders of output/ to one record per flight, once per computer.

No video, blackbox log or rendered file is moved, changed or deleted. The files that the records replace go to
migration-backup/ next to the configuration, with a copy of the configuration before its edit.
The configuration is edited last and existing records are kept, so an interrupted run can simply start again.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import yaml

from fpv_ground_station.config import _load_yaml, _read_config
from fpv_ground_station.errors import FpvError
from fpv_ground_station.sources import Source, output_name, require_new, scan
from fpv_ground_station.state import (
    DIGEST, FlightRecord, load_state, logs_digest, read_render, read_upload, write_text_atomic,
)

OLD_KEY = re.compile(r"(?m)^state_file[ \t]*:[^\r\n]*")
NEW_LINE = "flights_dir: flights             # one record per flight: sync, render and upload. Overridden by --flights"


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise FpvError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise FpvError(f"{path} must contain a JSON object.")
    return data


def _old_uploads(path: Path) -> dict[str, FlightRecord]:
    if not path.exists():
        return {}
    data = _read_json(path)
    entries, cursor = data.get("videos"), data.get("audio_cursor")
    if data.get("version") != 1 or not isinstance(entries, dict) or type(cursor) is not int:
        raise FpvError(f"{path} is not a state file of the previous version.")
    flights = {}
    for digest, entry in entries.items():
        try:
            fields = dict(entry)
            source = fields.pop("source")
            if not isinstance(source, str) or not DIGEST.fullmatch(digest):
                raise ValueError("Invalid source or digest")
            flights[digest] = FlightRecord(source, upload=read_upload(fields))
        except (KeyError, TypeError, ValueError) as exc:
            raise FpvError(f"Invalid video record {digest!r} in {path}.") from exc
    if flights:
        # The old file held one soundtrack position for all flights. Its last upload carries it from now on.
        last = max(flights.values(), key=lambda flight: flight.upload.index)
        last.audio_cursor = cursor
    return flights


def _add_render(flights: dict[str, FlightRecord], path: Path, items: dict[str, Source]) -> bool:
    """Add the render described by an old JSON file of output/. Return whether it was usable."""
    try:
        data = _read_json(path)
        digest, cursor = data.pop("source_sha256"), data.pop("audio_cursor")
        if data.pop("version") != 1 or not DIGEST.fullmatch(digest) or type(cursor) is not int:
            return False
    except (FpvError, KeyError, TypeError):
        return False
    item = items.get(path.stem)
    uploaded = flights.get(digest)
    if item is None or (uploaded is not None and output_name(uploaded.source) != path.stem):
        return False
    render = read_render({**data, "logs": logs_digest(item.logs)})
    if render is None:
        return False
    flight = flights.setdefault(digest, FlightRecord(item.relative))
    flight.render, flight.audio_cursor = render, max(flight.audio_cursor, cursor)
    return True


def migrate(config: Path) -> None:
    config = config.resolve()
    text = _read_config(config)
    try:
        old = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise FpvError(f"Cannot read configuration file {config}: {exc}") from exc
    state_file = config.parent / (old.get("state_file") or "state.json")
    # Keep every other byte of the file, then let the program judge the result before anything changes.
    edited = OLD_KEY.sub(lambda _: NEW_LINE, text)
    cfg = _load_yaml(config, edited)
    if edited == text and not state_file.exists():
        print("Nothing to migrate.")
        return

    flights = _old_uploads(state_file)
    items = {item.output_name: item for item in scan(cfg).sources}
    renders, ignored = [], []
    for path in sorted(cfg.output_dir.glob("*.json")) if cfg.output_dir.is_dir() else []:
        (renders if _add_render(flights, path, items) else ignored).append(path)

    replaced = [*renders, *([state_file] if state_file.exists() else [])]
    backup = config.parent / "migration-backup"
    for path in replaced:
        require_new(backup / path.name)

    state = load_state(cfg.flights_dir)
    for digest, flight in flights.items():
        if digest not in state.flights:
            state.update(digest, **vars(flight))
    if load_state(cfg.flights_dir) != state:
        raise FpvError(f"The records in {cfg.flights_dir} differ from what was written. Nothing else was changed.")

    backup.mkdir(exist_ok=True)
    if not (backup / config.name).exists():
        shutil.copy2(config, backup / config.name)
    for path in replaced:
        shutil.move(path, backup / path.name)
    if edited != text:
        write_text_atomic(config, edited, preserve_mode=True)

    print(f"{len(state.uploads)} upload(s) and {len(renders)} finished render(s) are now in {cfg.flights_dir}")
    for path in ignored:
        print(f"Left in place, no recording uses it: {path}")
    print(f"The replaced files are in {backup}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), metavar="FILE")
    migrate(parser.parse_args().config)
    return 0


if __name__ == "__main__":
    # Redirected output on Windows uses the ANSI code page by default.
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        raise SystemExit(main())
    except FpvError as exc:
        raise SystemExit(str(exc)) from exc
