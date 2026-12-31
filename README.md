# FPV Ground Station _(fpv-ground-station)_

![A flight video with the telemetry panels in the Classic style](docs/overlay.jpg)

[![standard-readme compliant](https://img.shields.io/badge/readme%20style-standard-brightgreen.svg?style=flat-square)](https://github.com/RichardLitt/standard-readme)

FPV DVR to YouTube: drone import, Betaflight blackbox telemetry overlay, music and playlist upload.

FPV Ground Station runs on Windows and macOS. It takes a flight from the drone to YouTube in three steps:

1. **Import.** Copy the videos from the DVR SD card and the blackbox logs from the drone at the same time. Verify all copies. Then erase the originals.
2. **Render.** Replace the DVR audio with music. If the flight has blackbox logs, add telemetry panels around the video.
3. **Publish.** Upload the video to YouTube, give it the next flight number and put it at the top of a playlist.

You can do all three steps from the ground station, a program in the terminal. You can also do each step alone.
For example, import and render to get the telemetry video without YouTube.

## Table of Contents

- [Security](#security)
- [Background](#background)
- [Install](#install)
  - [Dependencies](#dependencies)
  - [Project](#project)
  - [YouTube API setup](#youtube-api-setup)
  - [Updating](#updating)
- [Usage](#usage)
  - [Ground station](#ground-station)
  - [CLI](#cli)
- [Sources](#sources)
- [Import from the SD card](#import-from-the-sd-card)
- [Link blackbox logs to videos](#link-blackbox-logs-to-videos)
- [Telemetry overlay](#telemetry-overlay)
  - [Synchronization](#synchronization)
  - [Idle phases](#idle-phases)
- [Flight numbers and playlist](#flight-numbers-and-playlist)
- [Total flight time](#total-flight-time)
- [Shorts](#shorts)
- [Thumbnails](#thumbnails)
- [Resume after an interruption](#resume-after-an-interruption)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Maintainer](#maintainer)
- [Contributing](#contributing)
- [License](#license)

## Security

- **The import erases the originals by default**, on the SD card and in the drone. It does this only after it verified all copies. To keep the originals, see [Import from the SD card](#import-from-the-sd-card).
- **The default visibility of an upload is public.** See [Publish](#publish) and [CLI](#cli).
- `client_secret.json` and `token.json` give access to your YouTube account. Do not share them.
- Git ignores `config.yaml`, `flights/`, the credentials and the media folders. Do not add them to the repository.

## Background

A goggles DVR records a video with no useful sound and no flight data. The drone records the flight data in its blackbox, with a different clock.
This tool puts the two together and does the repetitive work between the landing and the YouTube playlist.

This is a personal project. It was tested only with blackbox logs from a BetaFPV Air75 II and videos from an Eachine EV800D DVR.
Other flight controllers, DVRs and video formats can need changes.

See also:

- [Synchronization review](docs/synchronization.md): how the tool matches a video with its logs, and the test results.
- [Betaflight](https://betaflight.com): the firmware that writes the blackbox logs.

## Install

### Dependencies

Install [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org) first. uv installs Python 3.12 or later if necessary.

Windows:

```powershell
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e
```

macOS:

```sh
brew install uv ffmpeg
```

Open a new terminal and run `ffmpeg -version` to check FFmpeg.
If `ffmpeg` or `ffprobe` is not on `PATH`, set `ffmpeg_path` and `ffprobe_path` in `config.yaml`.

### Project

```sh
git clone https://github.com/Rakjlou/fpv-ground-station.git
cd fpv-ground-station
uv sync
cp config.example.yaml config.yaml
```

In the Windows Command Prompt, use `copy` in place of `cp`.

Before the first video, do these steps one time:

1. Put music files in `tracks/`, for example from the YouTube Audio Library.
2. Run `uv run fpv-ground-station tracks sync` to add them to `tracks.yaml`.
3. To publish, do the [YouTube API setup](#youtube-api-setup).

### YouTube API setup

Do these steps one time, in the [Google Cloud Console](https://console.cloud.google.com).

1. **Create a project.** Go to <https://console.cloud.google.com/projectcreate>. With a personal Gmail account, select **No organization**.
2. **Enable the API.** In the [API Library](https://console.cloud.google.com/apis/library), enable **YouTube Data API v3**.
3. **Configure the consent screen.** Open **Google Auth platform › Branding** and click **Get Started**. Enter the app name and your email. Select the **External** audience.
4. **Add a test user.** In **Audience › Test users**, add the Gmail account of the channel. Keep the status **Testing**.
5. **Create the OAuth client.** In **Clients › Create Client**, select **Desktop app**. Download the JSON file immediately: Google shows the secret only one time. Save it as `client_secret.json` in the repository folder.
6. **Authorize.** In the ground station, press **S** and select **Sign in to YouTube**. In the browser, select the channel account. On the **Google hasn't verified this app** screen, continue.
7. **Select the playlist.** In the same settings, select a playlist. The station saves it as `playlist_id` in `config.yaml`.

On the command line, use `auth` for step 6. For step 7, use `playlists` and copy the ID into `config.yaml`.

In **Testing** status, the authorization expires after 7 days. In the ground station, sign in again in the settings.
On the command line, the tool opens the browser again. Authorize again and the task continues.

### Updating

Close the ground station. Then run these commands in the repository folder:

```sh
git pull
uv sync
```

Older versions used `state.json` and a JSON file for each render. The tool does not start while it finds them in use.
If you update from one of these versions, also run this command one time on each computer:

```sh
uv run python scripts/migrate_to_flights.py
```

The script does not move, change or delete videos, logs or rendered files. It puts the replaced files in `migration-backup/`.

## Usage

Open the ground station:

```sh
uv run fpv-ground-station tui
```

You can also double-click `fpv-ground-station.cmd` on Windows or `fpv-ground-station.command` on macOS.

### Ground station

![The ground station, with a flight that is ready to publish](docs/tui-flight.svg)

The ground station has one screen. The list on the left has these lines, from top to bottom:

- **IMPORT**: the SD card and the drone.
- **TO DO**: the flights that are not published, the most recent first. Each flight keeps its line from the import to YouTube.
- **SHORTS TO DO**: the shorts that need a render or an upload. This part appears when there are some.
- **COMPILATIONS**: the videos that join moments of several flights. This part appears when you make one.
- **PUBLISHED**: the flights on YouTube.
- **SETTINGS**: the account, the playlist, the options and Auto.

The panel on the right shows the selected line. The button at its top is the next step.

You can do everything with these keys, or with the mouse:

| Key | Action |
| --- | --- |
| **Up**, **Down** | Move in the list or in the panel. |
| **Right** | Unfold the line. If it is unfolded, go into its panel. |
| **Left** | Go back to the list. In the list, fold the line or go to its title. |
| **Enter** | Do the action under the cursor. In the list, go into the panel. |
| **Escape** | Close the panel or go back to the list. In the list, stop the job on the screen. |
| **Space** | Tick a flight or a clip. |

The amber bar shows where the cursor is. The last line of the screen shows the keys that work at that moment.
The letters are shortcuts. For example, **G** does the next step from the list. If you ticked other flights at the same step, **G** includes them.
Press **L** to see all job messages, **?** for all the keys and **Ctrl+Q** to quit.

The list and the panel are side by side when the terminal has 100 columns or more. In a smaller terminal, the station shows one of them
at a time, and the same keys go from one to the other. The station needs 72 columns and 20 rows. In a smaller window it shows a message, and the jobs continue.

#### Import

Connect the drone by USB and insert the DVR card. Close Betaflight Configurator if the port is in use.
The station goes to **IMPORT** automatically, with the cursor on the import button. It does not move if you are typing or if you work in a panel.

The station immediately copies each device and verifies the copy. This does not erase anything.
Click the line of a device, or select it and press **Enter**, to pause, resume or retry the copy.
The top of the screen shows a warning when you must not unplug the drone or remove the SD card.
On macOS, click **Eject** to release the card. You can import a verified copy after you unplug the device.

The station selects the new clips. The panel shows them. Press **Space** or click a clip to change the selection.
Press **Ctrl+A** to select or clear all clips.

1. Read the line above **Erase originals**. It shows what the import erases.
2. Clear **Erase originals** to keep the originals. The station saves this setting.
3. Press **Enter** on **Import**. From another line, press **I** two times.

You can start the import before the end of the copies. A new line in **TO DO** shows the progress.
The station erases originals only after it verified all copies, and only on connected devices.
The drone keeps its flash if you leave new clips out. Before the erasure starts, press **Escape** to cancel the import.
The render starts automatically. To prevent this, clear **Render on import** in the settings. The station does not save this setting.

#### Auto

**Auto is off when the station opens. If you turn it on, you authorize the station to erase the originals after verification
and to upload public videos to YouTube, until you turn it off or quit.** First, choose the account and the playlist and enable telemetry in the settings.
Then select **Turn Auto on** in the settings, or press **A**, and confirm. When both devices are connected, the card holds exactly one video, this video is new,
and the drone has blackbox data, Auto confirms the import. It waits for verification and erases the originals,
even if **Erase originals** is clear. Then it synchronizes, renders and publishes that flight, and waits for the next flight.
The other flights stay untouched.

Turning Auto off prevents the next upload. An upload in progress continues until you stop it with **Escape**.
An error turns Auto off so you can inspect the log and retry manually.

#### Link and render

If a folder contains several clips and a blackbox dump, press **K** to link the logs. Select a log or a
power-cycle row and press the number of the clip. Click or press **Space** to cycle through clips.
If one flight is split into two clips, press **B** to give its log to all clips.
Use **X** to unassign logs and **U** to undo. Confirm the names of clips that will have no logs.

The settings contain the telemetry style (OSD, Classic or Off) and the idle trimming.
When several flights have the same date and time in the list, a suffix identifies each one.

During a render, the panel shows each step of the synchronization, then the video with its live
telemetry. The picture comes from the source at the corresponding time after cuts. A video without logs
shows the picture only. Press **V** to use the full width of the screen. After the render, press **V** to replay the synchronization. To stop a render, select **Stop render**, or press **Escape** in the list.

If the synchronization fails, the panel shows the step that failed and what you can do: link other logs, replay the
synchronization, render without telemetry (**N**) or archive the flight.

#### Describe a crash

You can show in the video what a crash broke. Do this after the first render, because the station needs the synchronization.
The flight must use the OSD style.

1. Select the flight and press **C**. The station lists the shocks that the accelerometer measured. The strongest shock is selected.
2. Select the shock of the crash. The picture shows the video just before it.
3. Select the damaged parts. One damage makes a part orange. Two or more make it red.
4. Write a message of 90 characters or less. The message is optional.
5. Press **G** to save, then **G** to render the flight again.

The message appears at the moment of the crash. The damaged parts change color in the ATTITUDE and MOTORS views until the end of the video.
Damage from several crashes adds up. If the idle trimming would cut the message, the tool keeps more of the video.

#### Publish

Press **S** to sign in and to select a playlist in the settings. Select a rendered flight to check its thumbnail, title, description
and visibility. Press **R** to render it again.

1. Press **G**. The panel shows each video that the station will send, with its title and visibility. Nothing is sent yet.
2. Clear the box of a flight to leave it out, or press **Escape** to go back.
3. Press **Enter** on the button, or **G**, to send the videos. The default visibility is public.

The station refreshes the flight number for each upload. If an edited flight number changes,
review the edits before continuing. A failure stops the queue. Retry to finish pending steps,
including thumbnails and playlist additions. Press **O** to open the video of a published flight.

#### Make shorts

![A flight with its shorts, during the search](docs/tui-shorts.svg)

The station finds the best moments of a flight while it renders the full flight. This does not render the shorts.
The panel shows the search: the drone in its volume, one light for each type of figure, and a timeline.
At the end, a box appears around each short. A flight can have no short.
If a published flight has no search, select it and click **Find shorts**. The video and its logs must be in `done/`.

A `▸` in the list shows that a flight has shorts. Press **Right**, or click the `▸`, to show them. Only one line can be open.
Each short has its own panel. Press **G** to render it, and **V** to play it. Then check its title and its visibility and press **G** to publish it.
The full flight must be on YouTube before its shorts, because their titles contain its number.

The panel of the flight handles all its shorts:

- **Render all** renders the shorts that have no video.
- **Publish all** sends them now, the oldest first.
- **Publish every** makes the first one public now, and the others at the interval that you set. The station uploads all of them now.
  YouTube keeps them private and makes each one public at its time. You can turn off the computer after the uploads.
  If clips are already scheduled, the new ones come after them.

**SHORTS TO DO** in the list holds the shorts of all the flights that still need a render or an upload, the oldest flight first.
A short leaves it when it is on YouTube. Select the title to publish all of them with the same buttons. **Left** folds it.

The station always shows the list of clips and their dates before it sends them. It renders the missing videos first.

#### Make a compilation

![The election of the moments of a compilation](docs/tui-compilation.svg)

1. Press **Space** on each published flight that you want.
2. Press **M**. A line appears in **COMPILATIONS**. Press **Right** to show its flights.
3. Set the length and press **G**. The station chooses the best moments. The panel shows this election, flight by flight.
4. Press **G** to render the video, and **G** again to publish it.

To change the length after that, click **Choose the moments again**. **D** removes the compilation from the list. Its video stays in `output/shorts/vertical/`.

#### Archive a recording

If you cannot render or do not want to publish a flight, select it and press **D**. Confirm to move
its source (or the full folder) to `archive/`. The rendered files of the flight are deleted from
`output/`. The flight leaves the list. The tool cannot archive a flight that
has an upload. On the command line, use `archive` with a video or folder name.
To process an archived flight again, move it back to `videos/`.

### CLI

Each step is also a command. This example imports a flight, keeps the originals, renders the video and publishes it as unlisted:

```sh
uv run fpv-ground-station import --keep
uv run fpv-ground-station render
uv run fpv-ground-station publish --unlisted
```

| Command | Action |
| --- | --- |
| `import --keep` | Import and keep the originals. |
| `import` | Import using the erase setting in the configuration. |
| `import --no-blackbox` | Import the videos without the drone. |
| `link FOLDER [VIDEO=LOGS ...]` | List or link the logs for a folder. |
| `archive NAME ...` | Move videos or folders that you will not publish to `archive/`. |
| `render` | Render the videos that have no render. Nothing is uploaded. |
| `publish` | Publish finished renders and resume pending steps. |
| `run --unlisted` | Render as needed and publish as unlisted. |
| `run` | Render as needed and publish as public. |
| `shorts FLIGHT` | Cut the highlights of a flight into short videos. |
| `compilation FLIGHT ...` | Join the best moments of several flights into one short video. |
| `publish-clip MP4` | Upload one finished vertical or square clip. |
| `tracks sync` | Add the new files in `tracks/` to `tracks.yaml`. |
| `auth` | Authorize the access to YouTube. |
| `playlists` | List the YouTube playlists and their IDs. |
| `tui` | Open the ground station. |

Options:

- `--config FILE` selects a configuration file. The default is `config.yaml`.
- `--flights DIR` (on `render`, `publish`, `run`, `archive`, `shorts`, `compilation` and `publish-clip`) selects a different folder for the flight records. Use it for tests.
- `--force` (on `render`) synchronizes and renders the sources again and selects the soundtrack again.
- `--unlisted` (on `publish` and `run`) uploads videos as unlisted. The default is public.
- `--no-trim` keeps idle phases in flight folders. Use it on `publish` if you used it on `render`.
- `--port` and `--sd` (on `import`) set the drone serial port and the SD card folder. Examples: `--port COM4 --sd F:\` on Windows, `--port /dev/cu.usbmodem1 --sd /Volumes/DVR` on macOS.
- `--debug` shows the full error traceback.

## Sources

The tool processes the content of `videos/` in natural order: `PICT2.AVI` comes before `PICT10.AVI`.

| Content of `videos/` | Result |
| --- | --- |
| A video file | Music only. |
| A folder with one video and `.bbl` or `.bfl` logs (a *flight folder*) | Music and telemetry overlay. |
| A folder with videos and no logs | Each video gets music only. |
| A folder with logs and several videos | The tool stops. Link the logs to the videos first. |
| A folder with logs and no video | The tool stops before it processes anything. |

After the upload, the tool moves each source (or the full flight folder) to `done/`.

## Import from the SD card

The tool checks that there is enough free space for all the videos and the used blackbox flash before copying. It puts the videos in one flight folder. If file names collide, the tool adds the SD card subfolder name to every video name and adds numeric prefixes when needed to preserve the card's order and keep the names unique.

Set `import_erase: false` to keep originals by default. Use `fpv-ground-station import --keep` to keep them for one import. On macOS, the tool ejects a mounted card when it no longer needs it. With `--keep`, this can happen while the drone is still connected and the log download is in progress.

Use `fpv-ground-station import --no-blackbox` to import videos without the drone. Add `--keep` to keep the videos on the card.

## Link blackbox logs to videos

If a flight folder has several videos and one blackbox dump, specify which logs go with each video.

1. Run `fpv-ground-station link FOLDER`. Use a folder name from `videos/` or a path to the folder. The command lists video durations and numbers the usable logs in flash order. It shows each log's power cycle, duration, and maximum throttle when available.
2. Run `fpv-ground-station link FOLDER PICT0001=1-3 PICT0002=4,6 PICT0003=none` with your own video names and log numbers. Include every video. Use the full file name or omit the extension. Letter case does not matter. Use `none` for a video without logs. If the DVR splits a recording, you can use the same log number for more than one video.
3. Check the result. The tool moves the videos to `videos/<folder>_1/`, `videos/<folder>_2/`, and so on, in video order. It writes the selected logs in flash order, moves the complete dump to `done/<folder>/`, and lists any logs that you did not assign.

## Telemetry overlay

The output is 1920×1080 H.264. The 4:3 video is in the center.
The left side shows STICKS, POWER (current and voltage) and SIGNAL (RSSI in dBm).
The right side shows ATTITUDE (the drone from behind and from the side), ROLL, PITCH, ROTATION (°/s), G-FORCE and MOTORS (RPM).
ROTATION and G-FORCE also show their peak value in small grey digits.

By default (`overlay_style: osd`), the panels look like an analog Betaflight on-screen display.
The panel background is a dark, blurred, black-and-white mirror of the video edges. A slow dark band moves down the panels, as on an old screen.
A red light pulses on the camera of the drone in the two ATTITUDE views to show that the camera records.
Set `overlay_style: current` for flat panels with a 3D drone, as in the picture at the top of this page. The settings of the station call this style **Classic**.
Set `overlay_style: off` to render without telemetry.

### Synchronization

The tool synchronizes the video with the blackbox logs automatically. It uses two signals:

1. **Battery voltage.** The tool finds the voltage on the goggles' on-screen display, reads it and compares it with the log.
2. **Image motion.** The tool compares the motion of the image with the gyro data.

The voltage gives the clock and the motion confirms it. If the tool cannot read the voltage, it uses the motion alone, with stricter checks.
If the two signals clearly disagree, the tool stops before the render.

You can put the voltage anywhere on the screen. To read it, the tool needs these conditions:

- The display uses the default Betaflight font and shows the battery symbol, the voltage and the unit, for example `3.61v`.
- The battery has one cell. The tool reads only voltages from 2.00 V to 4.99 V.
- The voltage display filter in Betaflight has its default value (`vbat_display_lpf_period = 30`).

The sync view shows the position of the voltage and the values that the tool reads.
The sync messages show which signals gave the clock for each power cycle.

If the drone restarts during a recording, keep the complete blackbox flash dump in the flight folder.
The tool uses the order of the logs to detect clock resets. It checks each power cycle against the full video.
All cycles must match in order. The tool skips a power cycle only if the clock of another cycle proves that it is not in the video:

- Its first arming must be after the end of the video.
- It does not match, and the drone restarted after it but before the start of the video.

A short cycle with too little movement can prevent the render.
If the synchronization is not certain, the tool stops with an error and makes no video. It never guesses.
See the [synchronization review](docs/synchronization.md) for test results and how to check past flights.

### Idle phases

By default, the tool uses the blackbox data to cut idle phases from flight folders. It cuts time on the ground, crash flips and short failed takeoffs.
It keeps long dives with the throttle at zero. Between two powered phases of an arming, it cuts only if the gyro shows that the drone is still.
It keeps 2 seconds after each flying phase to show the landing or crash. The next part starts 1.5 seconds before takeoff.
The cuts are immediate. The music continues across each cut.
If a log ends early, the tool keeps the video from that arming to the next arming or the end of the video.
If the tool finds no flight, it keeps the full video.

Set `trim_idle: false` in `config.yaml` to always keep idle phases. Use `--no-trim` on `run` or `render` to keep them for one run.

For a flight folder, the YouTube description gets one chapter for each flight that lasts at least 10 seconds in the output.
YouTube requires 3 chapters or more. With fewer, the tool adds no chapters.

## Flight numbers and playlist

The video title comes from `title_template`, for example `Air75II - Flight #{n}`.
Before each upload, the tool reads the titles in the playlist and in the flight records. It uses the highest number plus 1.
Thus two computers that publish to the same playlist share the same numbers.
The `render` command does not read the playlist, so its numbers are provisional.

The new video goes to position 0 of the playlist. Set the playlist sort order to **Manual** in YouTube Studio.

## Total flight time

The description of each new video gives your total flight time, for example `Total flight time: 5 h 42 min`.
It is the sum of the durations of all the videos in the playlist and of the new video.
The tool calculates it before each upload. It does not change the descriptions of older videos.

The line goes at the end of the description, before the chapters. To put it in a different position, add `{flight_time}` to `description_template`. To change the text, set `flight_time_line`. Set it to `""` to remove the line.
The `render` command does not read the playlist, so it does not show this line.

## Shorts

The tool can find the best moments of a flight and cut them into short videos. The flight must be a flight folder with blackbox logs.
The [ground station](#make-shorts) does all of this. This section is about the command line.
Give the name of the folder. The tool looks in `videos/`, `done/` and `archive/`. Rendering clips leaves the original flights in place.

```sh
uv run fpv-ground-station shorts flight_2026-12-25_162038_1
uv run fpv-ground-station compilation "flight_2026-12-25*"
uv run fpv-ground-station compilation "flight_2026-12-25*" --vertical
```

- `shorts` makes one video for each *sequence*: a part of the flight without cuts, from the start of the action to its end. A flight can have no sequence that is good enough.
- `compilation` makes one video with the best moments of several flights, in the order of the flights.
  Supply a list of flight folders in any order to group them by date, location or another theme.

The videos use random music from `tracks.yaml`. Each moment in a compilation gets its own song. The music changes at the picture cut. By default the videos keep the 4:3 picture and go to `output/shorts/`. The first run on a flight takes some minutes. The tool keeps measurements and verified clocks in `output/shorts/cache/`.

| Option | Action |
| --- | --- |
| `--min-score SCORE` | Set the score that a sequence needs. The default is 3. A higher score gives fewer videos. |
| `--vertical` | Render a 9:16 video with the complete 4:3 picture, a 3D flight view above it, and the sticks below it. The files go to `output/shorts/vertical/`. |
| `--crashes` (on `shorts`) | Show the crash that ends a sequence. By default, the video stops before the crash. |
| `--length SECONDS` (on `compilation`) | Set the target length. The default is 75. The result is often a little longer, because the tool does not cut an action. |
| `--name NAME` (on `compilation`) | Set the name of the video. |

Each video has a JSON file with the same name. It lists the songs and gives the source flight, the position in the source video, and the events that the tool found. `flight` is the name of the record in `flights/`. `youtube_id` is the full flight on YouTube, if this computer has the record of its upload.

Use `publish-clip` with the MP4 and leave its JSON file next to it. Review the title and music credits with `--dry-run` before uploading.

```sh
uv run fpv-ground-station publish-clip output/shorts/vertical/city.mp4 --theme "City Session" --dry-run
uv run fpv-ground-station publish-clip output/shorts/vertical/city.mp4 --theme "City Session"
```

By default, the clip is unlisted. Use `--privacy private` or `--privacy public` to change this. Use `--title` for a custom title.
The default titles are `Air75II - Flight #97 - Highlight #01` for one flight and `Air75II - Compilation #01` for a compilation.
The first needs the published flight's local record. Clips do not enter the full-flight playlist or change its numbering or total flight time.

See [how the tool finds highlights](docs/shorts.md) for the method and its limits.

## Thumbnails

Each new upload gets a 1280×720 JPEG thumbnail. The tool uses motion and sharpness to select a frame, then adds the playlist name, the flight number, and a wireframe drone in the analog OSD style.
`render` writes the JPEG next to the rendered video and prints its path.

Set `thumbnail_title` in `config.yaml` to change the playlist name shown on the thumbnail. The default is `Tiny Whoop Sessions`.
The tool uses uppercase and fits whole words into up to 2 lines of 10 characters each. The OSD font supports letters A–Z, digits, spaces, and `. - + / ° % :`.

Setting the thumbnail costs 50 YouTube Data API quota units per upload. The default quota is 10,000 units per day.
YouTube can require a [verified channel](https://www.youtube.com/verify) for custom thumbnails.

## Resume after an interruption

The tool keeps one record for each flight in `flights/`: the result of the sync, the last render, and the upload steps.
The name of the record is the SHA-256 hash of the video, so you can rename or move the folder of a flight.
Keep `flights/`: without it, the tool can upload a video again.

The tool saves the sync before it draws the panels. If you change the panel style or the idle trimming, the new render does not analyze the video again. It analyzes the video again if the blackbox logs change, or with `render --force`.

After a render passes its checks, the tool adds it to the record. Keep the MOV in `output/` to reuse the render. `publish` uploads ready renders. `run` reuses ready renders and renders the other sources. If the source or render settings change, run `render` again or use `run`.

The terminal shows an upload progress bar with bytes sent, transfer speed, and estimated time remaining. Redirected output shows percentage updates.

The tool makes a new thumbnail from the source with the final flight number before each upload.
If an upload fails before the tool saves it in the record, use `publish` or `run` to retry with the same render. If YouTube received the file before the interruption, the retry can upload a duplicate.
After the tool saves the upload, `publish` and `run` finish any pending thumbnail upload, playlist addition, or move to `done/`. The tool then deletes the MOV and JPEG files from `output/`.

## Configuration

Each key in `config.example.yaml` has a comment that tells its purpose.
Relative paths in `config.yaml` start from the folder of that file.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| The browser opens during a command, or the station asks you to sign in again. | The 7-day authorization expired. Authorize again. If the error occurs during an upload, start the task again. |
| The tool cannot add the video at the top of the playlist. | Set the playlist sort order to **Manual**. Start the task again. |
| A track has no entry in `tracks.yaml`. | In the ground station, press **S** and select **Add tracks**. On the command line, use `tracks sync`. |
| The YouTube quota is exceeded. | Wait for the daily reset. The default upload limit is 100 uploads per day for each API project. See [YouTube API quotas](https://developers.google.com/youtube/v3/determine_quota_cost). |
| The synchronization fails. | Make sure that the video and the logs come from the same flight session. |
| The drone or the SD card is not detected. | Close Betaflight Configurator and check the connection. The station checks again automatically. If it still fails, use `--port` or `--sd` on the command line. |

## Maintainer

[Noe Sierra Velasquez (@Rakjlou)](https://github.com/Rakjlou)

## Contributing

To ask a question or report a problem, open an [issue](https://github.com/Rakjlou/fpv-ground-station/issues).
Pull requests are welcome. Before you open one:

- Run the tests with `uv run pytest -q`. The media tests need FFmpeg.
- Write the code, the comments and the documentation in English.
- Do not add flight videos, blackbox logs or credentials.

## License

[MIT](LICENSE) © 2026 Noe Sierra Velasquez

The Barlow font in `src/fpv_ground_station/assets/` has its own license, the [SIL Open Font License 1.1](src/fpv_ground_station/assets/Barlow-OFL.txt) (`OFL-1.1`).
