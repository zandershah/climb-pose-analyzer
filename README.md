# climb-pose-analyzer

Ghost replay: a phone page for tracking bouldering problems. Each problem keeps its attempts,
filmed or added from Photos, and written notes. A new attempt is played side by side, in step,
with the best one so far, from where the two split. It finds the climber's pose with MediaPipe and
does not detect holds or routes.

## Setup

```
uv sync
mkdir -p models
curl -sL -o models/pose_landmarker_heavy.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
```

Run the tests, which need neither the model nor a video, with `uv run pytest`.

### Import errors

If `cv2` fails on `libxcb.so.1` or `libgthread`, MediaPipe's `opencv-contrib-python` has
overwritten the headless build. Restore it with:

```
uv run --reinstall-package opencv-python-headless python -c "import cv2"
```

## Ghost replay analysis

`climb_pose_analyzer.replay` compares attempts at one problem filmed from different places. It
places every frame on one picture of the wall, follows the climber from a tapped point, and finds
where hands and feet rest, where an attempt ends, and where two attempts split. It works with a
moving camera and with other people in the picture.

`uv run python scripts/check_samples.py` runs it on the sample clips in `samples/` and checks the
results confirmed by eye in `tests/samples.toml`. The clips are personal footage, so this runs on
devbox and not in CI. Analyses are cached in `output/replay/`; `--fresh` redoes them.

## Ghost replay server

`climb-replay-server` serves the phone page: a list of the problems being tried, and for each
one its attempts. Film an attempt or add a clip from Photos, and see where it split from the
best attempt so far.

```
uv run climb-replay-server --no-login        # on your own machine, at http://127.0.0.1:8000
```

- **Light copies for playback.** With `ffmpeg` on PATH (with an HEVC and H.264 decoder and the
  libx264 encoder), the server makes an H.264 copy of each clip, at most 1280 pixels on its long
  side and without sound, and the phone plays that: a 20 s clip went from 25 MB to 2.6 MB. Copies
  are made one at a time on one CPU at the lowest priority, only while no clip is being analysed,
  newest first, including clips added before this existed. Until a copy is ready, and without
  ffmpeg, the phone plays the clip as filmed. The analysis always uses the original.
- **One clip is analysed at a time,** in the background, with the heavy model (see above). An
  analysis interrupted by a restart runs again when the server starts.
- **Long clips can be trimmed.** For a clip over 25 s the page asks where the climb starts
  and ends, and only that part is analysed; the whole clip is kept. On a 63 s clip, analysing
  the 40 s around the climb took 131 s instead of 250 s and found the same drop.
- **"Which one is you?"** When someone else is in the picture, the page asks the climber to tap
  themselves on one frame. Alone in the picture, the climber is followed without asking.
- **The wall picture** of a problem is the first frame of its first clip. A 192-pixel copy of
  it is the problem's photo in the list, so the list loads no clips.
- **A problem** has a name, grade, gym, wall and status (project or sent). The list shows
  projects first. Marking an attempt as a send also marks its problem sent.
- **Notes** are written on a problem's page, or on an attempt's page to tie them to that
  attempt. The problem's page shows attempts and notes in one list by date, newest first; tap a
  note to change or delete it. Notes are kept in the database only.
- **A "next time" note** is shown first on its problem's page, above the timeline. A problem
  has at most one: marking a note "next time" unmarks the previous one.
- **How high each attempt got:** with two or more finished attempts, a problem's page shows a
  dot per attempt at the height of its highest hand hold, from the bottom to the top of the wall
  picture, grouped by day. It measures height only: on a roof or a traverse, higher may not mean
  further.
- **The result** plays both attempts side by side in step: they are pinned together where
  both hands arrive on a shared hold and where the split foot goes on, and the faster one waits
  at each of these. It opens paused where the first of the two feet leaves. "Before each drop"
  shows the last two seconds before each attempt's drop, one row per attempt.
- **The best attempt** is a send, if one is marked, or else the attempt whose hands got highest
  on the wall. Any other finished attempt can be chosen instead.
- **Data** goes in `data/` (git-ignored; change it with `--data-dir`): a SQLite file and, per
  attempt, the clip as uploaded and its analysis.

**Login** is left to a proxy in front. Every request must carry the proxy's user header
(`Remote-User` by default, `--user-header` to change it), or it gets 401. The server listens on
127.0.0.1 unless `--host` says otherwise, so only the proxy can reach it. `--no-login` turns the
check off.
