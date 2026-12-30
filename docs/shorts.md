# How the tool finds highlights

This page explains the method behind `shorts` and `compilation`, the decisions of the pilot, and what is left to do.
The method is deterministic: the same flight and the same settings always give the same result.

## Method

| Step | Module | Result |
| --- | --- | --- |
| Measure | `signals.py` | One value per frame at 30 fps, cached |
| Detect | `highlights.py`, `analyse` | Events with a type, a start, an end and a strength |
| Rate | `highlights.py`, `_interest` | One interest value per frame |
| Group | `highlights.py`, `find_sequences` | Sequences with a score |
| Cut | `sequence_clip`, `find_moments`, `pick_moments` | Start and end of each cut |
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

A moment is an action with its run-up and its exit. `pick_moments` takes the best ones. Each type or flight that is already in the video lowers the score of the next moment of the same type or flight.

## Decisions of the pilot

These come from reviews of real clips. Do not change them without a new review.

- The aim is short videos, not isolated flashes. The length comes from the action. There is no limit.
- Extract only the best. A flight without a highlight is a correct result. The default score is 3.
- Leave crashes out by default, but keep the option to show them.
- Let the cuts breathe. After a dive, show how the drone gets stable again. If a good action follows within 4 s, do not cut.
- `low_fast` must not start high above the ground. Flying close over a roof is low. Furniture in a room is not ground.
- The `low_fast` label can last a little too long. A stricter height limit also removes good passes.
- Smooth flight alone counts only if it is long or has many turns.
- Detect only a few more narrow gaps, not many.
- Keep both formats: whole sequences and compilations.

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

## How it was checked

- The modules give the same signals, events and sequences as the reviewed study scripts on all 55 flights with logs.
- Three flights measured from the start, with a new synchronization, gave the same signals as the cache.
- `compilation "flight_2026-12-25*"` gives the 8 cuts that the pilot approved.
- With a score of 3, 31 sequences in 19 of the 55 flights qualify.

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

1. **Vertical format.** YouTube makes a Short only from a square or vertical video of 3 minutes or less ([help page](https://support.google.com/youtube/answer/15424877)). The clips are 4:3. The pilot must choose between a crop and the full picture with a frame around it. Show both on the same clip.
2. **Music.** The clips are silent. `soundtrack.py` and `tracks.yaml` already select the music of the full videos.
3. **Upload.** Nothing uploads a clip. An upload must not use a flight number or count in the total flight time.
4. **Ground station.** The commands accept a `JobObserver`, like the other jobs.
