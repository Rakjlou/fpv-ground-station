# How the tool finds highlights

This page explains the method behind `shorts` and `compilation`, the decisions of the pilot, and what is left to do.
The same flight and settings always give the same highlight selection. Each render draws a new soundtrack.

## Project status

| Area | Status |
| --- | --- |
| Highlight selection | `shorts` renders sequences from one flight. `compilation` joins moments from any ordered list of flight folders. |
| Portrait rendering | The pilot approved the grayscale margins with fixed scanlines, the sticks, and the small OSD drone with a trail of fading, pulsing squares. The fixed-size 3D volume follows the drone when it leaves a smaller central zone. World-fixed dots show the movement, including during long dives. |
| Music | Reuse the full-flight catalog, random selection and audio filters. A compilation uses one song per moment, with a short fade at each picture cut. |
| Clip publication | The station and `publish-clip` share the same code. It validates the file, prepares the title and credits, and keeps separate numbering and upload records. The offline preview and simulated uploads are verified. A live Shorts upload is still pending. |
| Ground Station | The search runs during the render of the full flight. The station shows it, unfolds each flight to its shorts, makes compilations, and renders and publishes the clips. |

The local reference render is `output/shorts/vertical/compilation_2026-12-25_musique.mp4`. It lasts 1 min 35 s and has the
eight approved cuts, the refined dive and glide motion, and the soundtrack. The MP4 and its JSON file are local test artifacts.

```sh
uv run fpv-ground-station publish-clip output/shorts/vertical/compilation_2026-12-25_musique.mp4 --dry-run
```

With an empty clip publication history, the offline preview proposes `Air75II - Compilation #01` and lists the music credits.
A theme appears only when supplied with `--theme`. The real upload checks the number against the channel.

## Method

| Step | Module | Result |
| --- | --- | --- |
| Measure | `signals.py` | One value per frame at 30 fps, cached |
| Detect | `highlights.py`, `analyse` | Events with a type, a start, an end and a strength |
| Rate | `highlights.py`, `_interest` | One interest value per frame |
| Group | `highlights.py`, `find_sequences` | Sequences with a score |
| Cut | `sequence_clip`, `find_moments`, `elect_moments`, `join_moments` | Start and end of each cut |
| Render | `shorts.py` | An MP4 and a JSON file |

### Signals

- **Airspeed.** Rotor drag grows with airspeed, so the accelerometer in the plane of the rotors reads it. It is relative (in g), not in km/h.
- **Nearness.** The gyro gives the image motion that comes from rotation. The rest is speed divided by distance.
- **Ground rate.** The same motion for the points below the horizon gives the ground speed divided by the height.
- **Picture.** Color noise, a flat picture and a rolling picture show a bad video signal.

The camera model is fitted for one drone: an equidistant fisheye with a focal length of 180 px on a 360×288 picture, and an uptilt of 30°. To use another camera or uptilt, fit `FOCAL_PX` and `CAMERA_UPTILT` again: search the values for which the gyro explains the motion of the tracked points during rotations.

### Events

| Type | Rule |
| --- | --- |
| `gap` | Both sides of the picture move outward at the same time. A thin gate at speed fills only one to three frames, so it has its own rule: the motion must grow during the approach, or it is a glitch. |
| `trick` | The drone is upside down and rotates by more than 200° around one axis. |
| `dive` | The camera points well below the horizon and the drone loses height. The throttle can be on. If the sky stays in the picture, the attitude in the log is wrong and the dive is rejected. |
| `slalom` | At least 5 turns in alternating directions. |
| `orbit` | The heading turns one way by at least 270° while the drone slides out of the turn. |
| `low_fast` | High ground rate, high airspeed, and a low height index (airspeed divided by ground rate). Never in a flight that stays at indoor speed. |
| `smooth` | Quiet sticks at speed for at least 8 s. |
| `crash` | A shock above 6 g, then the motors stop. |

### Sequences and score

The interest adds airspeed, nearness and events, and subtracts a bad picture. A sequence lasts while the interest is high, and a real lull ends it.
The score combines the best 8 seconds with the amount of action. It uses one scale for all flights, so a flight can have no highlight.

### Compilation

A moment is an action with its run-up and its exit. `elect_moments` takes the best ones, and `join_moments` joins the close ones. Each type or flight that is already in the video lowers the score of the next moment of the same type or flight.

## Plans

The search saves what a render needs, without rendering anything (`plans.py`):

| File | Content |
| --- | --- |
| `flights/shorts/plans/<flight>.json` | The shorts of a flight: cuts, types, scores and events. An empty list means that nothing is good enough. |
| `flights/compilations/<name>.json` | The flights of a compilation, its target length and the chosen cuts. |

The render of a full flight runs the search in a thread beside the encoder. It reuses the image motion of the synchronization,
or measures it again if the clock was saved. A failure of the search never stops the render.
The plans stay apart from the flight records, so an older version of the tool can still read the records.
A clip is identified by its cuts. The station uses this to connect a plan, its MP4 and its upload. Thus, a clip that you rendered
with `shorts --vertical` appears in the station as rendered.

## Soundtrack

The shorts use the validated track catalog and audio filters from the full flights. Each short gets a random soundtrack.
Each moment in a compilation gets one random song. If a song is too short, it can loop within that moment. Two moments
in a row use different songs whenever the catalog permits it. The audio changes at the picture cut, with short fades to
avoid clicks. The final fade uses `fade_out_seconds`. Each JSON file lists the tracks and each compilation part names its song.

## Decisions of the pilot

These come from reviews of real clips. Do not change them without a new review.

- The cuts keep the whole action. Rendering has no maximum duration. Publication applies the YouTube Shorts duration limit.
- Extract only the best. A flight without a highlight is a correct result. The default score is 3.
- Leave crashes out by default, but keep the option to show them.
- Let the cuts breathe. After a dive, show how the drone gets stable again. If a good action follows within 4 s, do not cut.
- `low_fast` must not start high above the ground. Flying close over a roof is low. Furniture in a room is not ground.
- The `low_fast` label can last a little too long. A stricter height limit also removes good passes.
- Smooth flight alone counts only if it is long or has many turns.
- Detect only a few more narrow gaps, not many.
- Keep both formats: whole sequences and compilations.
- In portrait, keep the full 4:3 picture on a blurred background. Put the two sticks side by side below it. Above it, draw the OSD drone inside a fixed-size volume that follows long moves. Dots fixed in space show the movement of the volume. The drone leaves a trail of small squares.

## Portrait rendering

Add `--vertical` to `shorts` or `compilation`. The output is 720 × 1280 at 30 fps and has its own video and JSON file in
`output/shorts/vertical/`. Both margins use the dark, blurred grayscale backdrop from the full flights, with fixed scanlines.
Both clip formats use the same source frame grid for the pictures, telemetry and music changes.

The upper view draws the logged attitude on an estimated path. Velocity comes from acceleration and a speed hint from rotor-plane
drag, which helps the view follow glides and sustained dives. The view uses one scale on all three axes and starts a new
reference at each cut. The volume follows when the drone leaves its central zone. The points and trail keep their positions
in space as the volume moves. The path has no GPS reference and can drift.
With a missing clock or an interval without samples, the view leaves the missing telemetry blank.
Verified clocks come from the flight record or the shorts cache. New clocks are stored in the shorts cache.

## Link to the full flight

The wish was to link each Short to its full flight when that video is public. This is dropped for now:

- YouTube does not make the links in the description of a Short clickable ([help page](https://support.google.com/youtube/answer/13748639)).
- The clickable link is the **Related video** field in YouTube Studio. The YouTube Data API v3 has no such field. This was checked in the API discovery document of revision 20261222.

The data keeps the link. In the JSON file of a clip, each part has:

- `flight`: the SHA-256 of the source video. The record is `flights/<flight>.json`, and its `upload.youtube_id` is the full flight.
- `youtube_id`: the same ID, if the record had an upload when the clip was made. It can be `null`.
- `start` and `end`: seconds in the source video. If the record has a render with a `timeline`, `timeline.to_output(start)` gives the position in the published video.

A flight that another computer published has no record here. Copy its file from the `flights/` folder of that computer to find the ID.
Read the visibility from YouTube when you need it: `upload.privacy` is empty in older records and does not follow later changes.

## Publishing

`publish-clip MP4` checks the picture's display aspect ratio and the file's actual duration. It requires a square or vertical
video at most three minutes long under the [YouTube Shorts format rules](https://support.google.com/youtube/answer/15424877).
It takes the music credits from the clip manifest. Add `--dry-run` to review the title and credits offline. The number in
that preview can change when the command checks the channel.

Highlights use `Air75II - Flight #97 - Highlight #01` and count separately for each published full flight. A highlight needs
the full flight's local record. Compilations use `Air75II - Compilation #01`, with an optional `--theme`. A compilation can use
any list of flight folders. Use `--title` to edit either title and `--privacy` to override unlisted visibility.

**Publish every x hours** uses the scheduler of YouTube: each clip is uploaded at once as private, with a
[`status.publishAt`](https://developers.google.com/youtube/v3/docs/videos#status.publishAt) time. A job on this computer would need it to stay on.
The clip record keeps this time in `publish_at`.

The description has the music credits and the same hashtags for every clip. They do not describe the flight: the upload is automatic.

Clip publication records go in `flights/shorts/`. The command also tags each YouTube upload with its number and cut identity
so another computer can find it. Rendering the same cuts with a new name or soundtrack keeps the same identity. The command
keeps the MP4 and JSON and leaves the full-flight playlist alone. If an upload was interrupted and has yet to appear on the channel,
check YouTube Studio before allowing another send with `--retry`.

## How it was checked

- The modules give the same signals, events and sequences as the reviewed study scripts on all 55 flights with logs.
- Three flights measured from the start, with a new synchronization, gave the same signals as the cache.
- `compilation "flight_2026-12-25*"` gives the 8 cuts that the pilot approved.
- With a score of 3, 31 sequences in 19 of the 55 flights qualify.
- The portrait reference render preserves the eight cuts. The H.264 picture stream matched the approved silent render after adding the soundtrack.
- Offline publication previews used that compilation and a highlight from Flight #99. Simulated YouTube tests cover independent counters, title edits, rejected uploads, and recovery after a lost upload response. No real clip was sent.

To compare a change, keep the JSON files of a run, change the code, run again and compare the `parts`. Then look at the clips: numbers alone hid most errors.

The study scripts are in `output/shorts/study/` on the computer of the owner. They are not in Git, and they need data that is gone. Use them only to read how a rule started.

`tests/test_tui.py::test_settings_are_saved` fails from time to time. It also fails on the code before this work.

## Known limits

- Flights of one drone set all the thresholds.
- Indoor flights rarely reach a score of 3, because the score rewards airspeed. A separate indoor scale is an idea. The pilot did not decide yet.
- A loss of control before a crash can look like a slalom, a trick or a dive.
- A dark picture does not lower the score.
- A soft crash below 6 g is not a `crash` event. The clip still stops when the motors stop.
- About half of the weakest `gap` events are doubtful.
- The crashes that the pilot describes in the ground station (`FlightRecord.crashes`) are not used.

## Next steps

1. **Live verification.** When approved by the owner, upload one clip as unlisted and check its title, music credits, Shorts classification and saved upload record. Then schedule one clip and check that YouTube makes it public at its time. Keep the offline preview and API simulations as the routine tests.
