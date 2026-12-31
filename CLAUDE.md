# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

FPV Ground Station (`fpv-ground-station`) is a Python CLI that takes FPV drone DVR videos (`.AVI`, MJPEG). It replaces their audio with music from `tracks/`, numbers each flight, uploads the video to YouTube and puts it at the top of a playlist. When a video comes with Betaflight blackbox logs, the tool syncs the video to the gyro and renders telemetry panels around it. It runs on Windows and macOS. The README is the user documentation, written in Simplified Technical English. It follows [standard-readme](https://github.com/RichardLitt/standard-readme/blob/main/spec.md): keep the order of its sections, its table of contents, and the same short description in `pyproject.toml` and on GitHub.

## Commands

```sh
uv sync                                         # install deps (Python ≥ 3.12, uv-managed)
uv run pytest -q                                # full suite (ffmpeg/ffprobe on PATH, otherwise media tests skip)
uv run pytest tests/test_pipeline.py::test_name   # single test
uv run fpv-ground-station render --flights /tmp/flights-test  # render to output/ without YouTube/state/moves
uv run fpv-ground-station publish               # publish finished renders and resume pending steps
uv run fpv-ground-station run                   # render as needed and publish
uv run fpv-ground-station import --keep         # import a flight without erasing SD card or drone flash
uv run fpv-ground-station import --no-blackbox  # import DVR videos without opening the drone
uv run fpv-ground-station link FOLDER           # list videos and number the usable blackbox logs
uv run fpv-ground-station link FOLDER PICT1=1-3 PICT2=4,6 PICT3=none  # link every video
uv run fpv-ground-station archive flight_x      # move a recording that will never be published to archive/
uv run fpv-ground-station shorts flight_x --vertical  # render highlights with portrait telemetry
uv run fpv-ground-station compilation "flight_2026-12-25*" --vertical  # join selected moments in portrait
uv run fpv-ground-station publish-clip CLIP.mp4 --dry-run  # review a Short without contacting YouTube
uv run fpv-ground-station tracks sync           # add new files in tracks/ to tracks.yaml
uv run fpv-ground-station auth                  # authorize YouTube access
uv run fpv-ground-station playlists             # list YouTube playlists
uv run fpv-ground-station tui                   # open the ground station
uv run fpv-ground-station --debug <cmd>         # full traceback instead of the one-line FpvError message
.venv/bin/python scripts/tui_screenshots.py     # capture the ground station views in docs/
```

Every subcommand takes `--config` (default `config.yaml`, created from `config.example.yaml`). Relative paths in the config resolve against the config file's directory. A relative `--flights` path resolves against the current directory. There is no linter configured.

The launchers at the root (`fpv-ground-station.cmd`/`.ps1` for Windows, `fpv-ground-station.command` for macOS) open the TUI. `.gitattributes` forces CRLF on `.cmd`/`.ps1`; every other file uses LF.

## Architecture

`cli.py` dispatches to modules. Any user-facing failure is raised as `FpvError` (in `errors.py`; some modules subclass it, such as `RenderError`, `SyncError`, `MspError` and `BlackboxError`). The CLI prints the error message and exits with code 1.

**Ground station (`tui/`).** `station.py` runs the CLI backend in workers and applies queued updates in
`Station.tick`. The views only display station state. `apart.py` runs the jobs that compute for long (renders, searches,
log decoding) in a child process, because a thread that decodes a log blocks the keys. These jobs are module-level functions
and their arguments and results are pickled. `app.py` has one screen. The list (`#flights`) is a tree that holds
everything: IMPORT, the sections, their flights and clips, and SETTINGS. The panel (`#right`) shows the line under the cursor. `app.mode` picks one `*_view` method for that panel,
`layout_key` says when to build it again, and the `paint_*` methods update it on each tick. A panel that is built again keeps the focus and the text being typed.
**Every control must be reachable with the arrows alone.** `can_move` says when an arrow moves the cursor, `neighbour` finds the nearest control in the panel, `zone` is the side with the focus,
and `paint_focus` never leaves the user without a cursor. Letters are only shortcuts. From `TWO_PANELS` columns both sides are visible, below that only the one with the focus (`show_zone`).
A device that arrives moves the cursor to the import, except while the user types or works in a panel. `go_state` gives the next step
of the flight, and publishing always goes through the recap (`review_view`). Config and saved state arrive before the library
scan so device detection and sign-in can start while sources are hashed. Source digests and durations
are cached by device, inode, size and modification time, including across link renames. The card has
a separate revision for changes to the imported-video index. The card and drone have independent sync
workers that keep verified files in a hidden cache. Polling checks only the mount while the card worker
is reading it. Confirmation freezes the import membership and erase permissions. The station waits for
any copies still needed by that plan before committing. Quitting cancels and joins the sync workers
before removing the cache. Import, render and publish can run together, with exclusive render, link and
publish access to each recording. The cursor follows the imported folders through linking.
Use the stub station in
`scripts/tui_screenshots.py` to capture the review views. `desk.py` holds the shorts and the compilations: it joins the plans,
the MP4s and the uploads by clip identity at each reload, and its queues share the "render" and "publish" workers with the
flights. `clip_views.py` has their lines and panels. A flight or a compilation unfolds in the list, one at a time. `ClipDesk.todo` fills SHORTS TO DO.

**Sync scope.** `sync.py` sends what it computed through `JobObserver.sync` (dataclasses in
`sync_trace.py`), only to an observer with `wants_sync`, and without changing any result.
`tui/scope.py` draws log decoding, frame timestamps and optical flow live, then the other scenes in slow motion, paced by
their arrival times. `figures.py` draws the search for shorts and
the election of a compilation, and gives each type of figure its color and glyph. `plot.py` has the braille drawing that both use. `widgets.stacked` puts the pictures above the plots in a tall panel and beside them in a wide one. The replay (**V**) puts optical flow after the voltage. The last five traces stay on their recordings, in memory only.

**`render`, `publish`, and `run` (`pipeline.py`)**
- `sources.scan` lists `videos_dir` in natural-sort order (`PICT2` before `PICT10`). It returns usable sources, notes, folders ready for linking, and errors by path. The CLI uses `sources.discover` to require all folders to be usable before processing.
- A lone video is a plain source.
- A folder holding exactly one video plus `.bbl`/`.bfl` logs is a **flight folder**, which gets the telemetry overlay.
- A folder of videos without logs is processed as plain videos.
- Ambiguous folders (several videos with logs, or logs without a video) abort the run before any processing. For several videos with logs, use `link` to make separate sources.

The CLI and station share `render_source`, `preview_with_thumbnail` and `publish_source`. A job
observer receives stages, progress and messages and checks for cancellation. A stopped render kills
ffmpeg and removes partial output. A verified render is saved in the flight record and can get a provisional
thumbnail. `source_status` uses that record to identify a reusable render, unfinished upload steps or a
published source still pending archive. Reuse also requires the same logs and matching settings. The
soundtrack cursor of a new render is the highest one in the records.

**Flight records (`state.py`).** `flights/<SHA-256 of the video>.json` is the only saved state of a flight: `sync`
(the clock of each power cycle), `render`, `upload` and `crashes`. It stays apart from the media, so links, moves and
deleting a published video cannot lose it. `State.update` writes the given parts and reads the others from
disk. An unreadable `sync` or `render` is ignored, an unreadable `upload` or `crashes` is an error. The clock is saved as soon as it is
found and reused while the logs and `sync.SYNC_VERSION` are the same. **Raise `SYNC_VERSION` with any change that can
move a clock or reject one.** `scripts/migrate_to_flights.py` converts the older `state.json`.

**State/resume semantics matter.** An index is consumed only after an upload succeeds. The record is written atomically after the upload, after setting the thumbnail, and after inserting the video at playlist position 0. Both `run` and `publish` resume pending steps. On completion, the source moves to `done/` and the MOV and JPEG are removed. `archive_recording` moves an unpublished source or an unusable folder to `archive/` (the station's Archive action, **D**; `archive` on the CLI checks every name and refuses uploads before moving any); the importer counts `archive/` as imported, so the card can still be erased.

**Flight numbering is shared across computers.** Before each upload, `pipeline.next_index` takes the highest `{n}` parsed (prefix, case-insensitive) from the target playlist and local records, plus 1, with `start_index` as the floor. `preview_publish` builds an editable title and description from the current templates, playlist videos and local state. `publish_source` accepts a privacy string and an optional preview. It checks the number again, validates the text, and generates a new thumbnail with the final number and saved trim timeline. `render` uses provisional numbers from local state and `start_index`.

**Total flight time.** `pipeline.total_flight_seconds` adds the new render to the durations of all the playlist videos, read together with their titles by `playlist_videos`. The line goes at `{flight_time}` in the description template, or at the end. Older descriptions are not rewritten.

**Two render paths in `render.py`**:
- Plain videos: ffmpeg copies the video stream (MJPEG) into a MOV with a new AAC soundtrack built by a crossfade/fade-out filtergraph.
- Flight folders: `OverlayRenderer` (`overlay.py`, Pillow + numpy, Barlow font in `assets/`) generates raw frames and Python pipes them to ffmpeg's stdin. With the `current` style, the frames are opaque RGB 1920×1080 and ffmpeg overlays the scaled 4:3 video on them. With the `osd` style, the frames are only the two side panels in premultiplied RGBA. ffmpeg composites them over a blurred black-and-white mirror of the video edges (`overlay=alpha=premultiplied:format=rgb`, which skips pixels with alpha 0, so the panels never use alpha 0) and stacks the video in the middle. libx264 encodes the result. The output is meant to be deterministic on a given machine.

**Telemetry chain for flight folders**:
- `damage.py` holds what the pilot says about each crash (`FlightRecord.crashes`, times in source video seconds) and finds the shocks that the station proposes. `render_panels` colors the parts. The message box travels below the panels in the same ffmpeg pipe. Only the `osd` style shows crashes, and a render is out of date once they change (`_reusable_render`).
- `overlay_osd.py` draws the analog OSD panels from the telemetry prepared by `overlay.py`: pixel glyphs, a pulsing red REC light on the camera of the two attitude views, analog damage and a rolling dark band, all seeded by the frame index.
- `blackbox.py` is a pure-Python Betaflight blackbox decoder. `split_logs` splits a file into logs, and `decode_file` decodes them.
- `flightdata.py` turns the decoded logs into `Flight` arrays. It removes duplicates and uses flash order to group armings by power cycle. Each cycle must independently match the full video in chronological order.
- `sync.py` finds a clock model `t_fc = (1+drift)·t_video + offset` with two independent signals. The battery voltage read on the goggles OSD gives the clock: a search over offsets and drifts, then a fit on 10 s windows that can curve (`ClockModel.curve`), then a check. The OpenCV optical flow correlated with the gyro (global FFT search, then refinement) confirms it. A short flight needs both. A clear disagreement rejects the sync. Without a usable voltage, the motion clock must pass its own check on 10 s windows. The thresholds are module constants. Any doubtful sync raises `SyncError` and prevents the render.
- `osd_voltage.py` finds the voltage text of the goggles OSD anywhere in the picture and reads it on each frame. `compute_flow` hands it the full-size pictures of its own ffmpeg pass. The OSD shows a filtered voltage and the log holds the raw one, so `flightdata.py` applies the same filter (`Flight.osd_volts`).
- `trim.py` uses synced throttle and motor RPM to cut idle footage by default. Its timeline maps source frames to the output for video, panels, chapters, and thumbnails.
- `chapters.py` builds the YouTube chapters (one per flight of at least 10 s, and at least 3 chapters in total). They are inserted at `{chapters}` in the description template, or appended at the end.

**`import` (`importer.py` + `msp.py`)**:
1. Finds the DVR SD card (`DCIM/…/PICTxxxx.AVI`) and opens the flight controller over USB serial (MSP v2, VID 0483/PID 5740). `_removable_roots()` checks Windows drive letters or macOS `/Volumes`. Use `--sd` to specify the card or `--no-blackbox` to skip the drone.
2. Checks free space for the selected videos and the used flash, then makes a hidden temporary folder in `videos/`. The CLI selects every video. If any name collides without regard to case, every selected video gets its SD card subfolder name as a prefix and numbers are added where needed to preserve order and uniqueness.
3. Runs a worker for the card and, if the flash has logs, one for the drone. The card worker copies one video at a time and reads each copy back to check its SHA-256. The drone worker checks the flash size, re-reads both ends, and decodes the logs. The CLI keeps both bars on one terminal line. The station displays progress in a lane for each device.
4. After every copy is verified, renames the temporary folder to `flight_<timestamp>/` and deletes only the videos copied in this import. The station and importer use the same flash rule. Every card video must be selected or already have a name and size match in `videos/` or `done/`. The button limits what the importer may erase. With `--keep`, it leaves the originals in place. On macOS, it ejects a mounted card after verification with `--keep` or after deletion otherwise. The drone port closes after all work on it ends.
5. Before the first deletion, a transfer error or Ctrl+C cancels the workers. The importer joins them before removing any incomplete folder. If deletion fails, the verified copies stay in place and the flash keeps its logs.

`run_import` coordinates the full CLI import. The station calls `reset_staging` for its cache and
`sync_clip` and `sync_flash` to verify files as devices arrive. Those functions never erase originals.
`commit_import` publishes a selected group of staged files before any allowed erasure. It checks the
staged file stamps, the card originals before deletion, and both ends of the live flash before flash
erasure. An import failure carries the erase result. A card becomes safe after ejection, and a drone
becomes safe once its port closes and no erase is pending. `probe_drone` reads the identity and flash
summary in a temporary connection. Opening an occupied port raises `PortBusy`.

**`link` (`link.py`)**:
- `inspect_folder` returns the videos with durations and the usable logs numbered in flash order. It shares the clock reset rule with `flightdata.load_cycles`.
- `apply_links` validates the complete mapping and checks the target folders. It writes the selected raw log bytes in flash order, renames the videos into numbered folders, then archives the full dump in `done/<folder>/`. If a step fails, it reverses the moves. It removes the original folder only when it has no visible entries left.

**Shorts (`signals.py` → `highlights.py` → `shorts.py`)** render and publish through the CLI and the station. Read the [project status](docs/shorts.md#project-status) before changing them.
- `signals.py` measures one value per frame from the logs, the points tracked by `compute_flow(tracks=...)` and the picture. `shorts.py` caches it in `output/shorts/cache/`. **Raise `SIGNALS_VERSION` with any change that can move a value.**
- `highlights.py` is pure computation on these signals: events, interest, sequences with a score, clips and moments. It has no cache, so a change of threshold is quick to try. Its results must not depend on hash order.
- `plans.py` saves the shorts of each flight (`flights/shorts/plans/`) and the compilations (`flights/compilations/`). `render_source` fills the first during the render, with `search_beside_render`.
- `shorts.py` finds the flight folders, renders the clips and writes a JSON file beside each one. It reads the flight records and never writes them. `Part.flight` is the SHA-256 of the video, so it names the flight record.
- `portrait.py` shares the full-flight OSD drawing code and follows the estimated path with a fixed-size volume. Both clip formats use the same cuts and audio filters from `render.py`. Compilations change songs at the picture cut.
- `clip_publication.py` publishes single clips explicitly. It stores their numbers and upload IDs in `flights/shorts/`. With `publish_at`, YouTube makes the clip public later. It leaves the full-flight records and playlist in place.

**YouTube (`youtube.py`)** uses the OAuth desktop flow with `client_secret.json` and `token.json`. The app is in "Testing" mode, so the refresh token expires every 7 days. `authorization` checks saved credentials and can refresh them without opening the browser. The explicit OAuth flow runs through `get_credentials`. Upload progress reports bytes sent and total bytes. The pipeline saves the returned video ID before forwarding the completion update. Tests mock the API.

**Configuration (`config.py`)** uses the same validation for loading a file and editing it with `update_config`. Edits use YAML marks to replace top-level scalar values, including block scalars, and preserve comments and surrounding text. Config and flight records share the atomic write helper.

## Working method

**Claude writes all the code, and the owner reviews it in pull requests.** Work on a branch, run the tests, read your own diff, then open a pull request that says what changed and how it was checked.

**Verify before using.** Check every external API, ffmpeg option or library call against its official docs (or `ffmpeg -h`, or by introspecting the installed package) before using it. Record the non-obvious reason in a comment next to the code, as in `render.py` and `youtube.py`.

**Principles, in priority order:**
- **DRY:** one source of truth for each rule. Before adding a helper, look for an existing one in `media.py`, `config.py`, `console.py` or another module.
- **KISS:** the smallest design that works. No plugins, no abstractions "for later", no new dependency unless it pays for itself.
- **Literate programming:** the code explains *why*. Each module opens with a docstring that tells its approach, as `sync.py` does. Thresholds are named constants with their unit and meaning.

**`/simplify` is mandatory before committing** after any session that changed a substantial amount of code. It is not needed for doc-only changes or small tweaks. `/simplify` applies its fixes on its own. Review them before committing.

## Conventions

- **Everything in the program is in English, with no exception:** code, identifiers, comments, docstrings, console output, error messages, CLI help, tests, README, config comments, launchers and YouTube texts. The conversation with the owner can happen in another language; whatever is written into the repo is English.
- Tests generate their media with ffmpeg `lavfi` in `tmp_path` (see `tests/conftest.py`). The video has the same shape as the DVR output (720×576 MJPEG + ADPCM AVI), and the tracks are sine-wave MP3s.
- Never commit `config.yaml`, `state.json`, `flights/`, `client_secret*.json`, `token.json`, `videos/`, `tracks/`, `output/`, `done/`, `archive/`, or any flight data (videos, `.bbl` logs).

## Safety rules (from the owner)

- Never erase the drone's flash or anything on an SD card without explicit approval, and only after a verified copy. `import --keep` erases nothing.
- Run a real upload only when the owner asks for one. Use `render` for full-flight tests and `publish-clip --dry-run` for an offline clip review. Use a throwaway `--flights` directory for tests that write records.
- Commit and push only with the owner's approval.
- Betaflight Configurator must be closed, or the serial port is busy. During a flash erase the drone stops responding for 5–10 s, which is normal.
