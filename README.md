# climb-pose-analyzer

Pose-based video analysis for climbing session footage: MediaPipe Pose keypoint
extraction, a skeleton overlay rendered back onto the video, and a handful of
pose-derived detection signals (attempt segmentation, stall detection, movement
efficiency, limb usage asymmetry). No hold/route detection, no live analysis,
single climber only -- see the project doc on the Outline wiki ("Climbing
video pose analyzer -- project idea") for full scope and rationale.

## Setup

```
uv sync
direnv allow   # picks up .envrc (see below)
```

Two NixOS/nix-ld gotchas on this box, both already handled but worth knowing about:

1. **`libEGL.so.1` missing.** MediaPipe's tasks API (`PoseLandmarker`) dlopens
   this even for CPU-only inference. `.envrc` points `LD_LIBRARY_PATH` at an
   already-realized `libglvnd` store path as a stopgap -- that path isn't
   GC-rooted, so it can vanish after `nix-collect-garbage`. The durable fix is
   adding `libglvnd` (or `mesa`) to `nix-ld.libraries` in the homelab devbox
   config (outside this repo's control).

2. **`cv2` import needs a GTK/X11 chain we don't want.** `mediapipe`'s actual
   transitive dependency is `opencv-contrib-python` (GUI-linked: libxcb,
   libgthread, and more beyond that we never chased down). We never call any
   GUI function, so instead of growing `.envrc` to cover that whole chain, we
   deliberately also install `opencv-python-headless`, which has no such
   deps. Both packages drop files at the same `cv2/` paths in site-packages,
   so whichever installs last wins on disk -- which is NOT tracked by pip/uv
   metadata and is NOT guaranteed by plain `uv sync` after a lockfile change.
   If `cv2.VideoCapture` ever starts throwing `libxcb.so.1` / `libgthread`
   import errors again, re-run:

   ```
   uv run --reinstall-package opencv-python-headless python -c "import cv2; print(cv2.__file__)"
   ```

   to force headless's files back on top.

Run the unit tests (pure-numpy helpers only, no video/model needed):

```
uv run pytest
```

## Model

Needs MediaPipe's pose landmarker model bundle (not committed, see `.gitignore`):

```
mkdir -p models
curl -sL -o models/pose_landmarker_lite.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
```

## Usage

```
uv run climb-pose-analyzer path/to/video.mov
```

Writes to `output/`: `<stem>_keypoints.npz` (cached raw pose keypoints, so
re-runs skip the slow extraction step -- pass `--no-cache` to force
re-extraction), `<stem>_overlay.mp4` (annotated video), and
`<stem>_summary.json` (per-attempt stats).

Pass `--ghost` for an additional `<stem>_ghost.mp4`: a side-by-side view,
original footage on the left, the same skeleton/markers on the right drawn
over a dimmed copy of the frame instead of the full-brightness original --
easier to read the pose against when the full overlay feels cluttered.
Doubles render time, so it's opt-in rather than always-on.

### What the overlay shows

- Green skeleton + orange joint dots: the raw pose.
- Magenta horizontal line from hips to a marker above the feet: hip-vs-base-of-support
  offset (the "keep your hips in" coaching cue, made visible frame-by-frame).
- Fading cyan trail: hip-center path over the last ~1.5s, so wasted/looping
  movement is visually obvious vs. a clean upward line.
- Top-left dot + label: on-wall/off-wall state and attempt number; a red
  "STALL" label appears during detected stalls.
- A fall banner (1.5s after the triggering transition, so it's easy to spot
  while scrubbing): solid red "FALL (Nx)" for a measured fall, yellow
  "FALL? (tracking lost)" for the lower-confidence tracking-dropout case.

### What's in the JSON summary

Top-level `falls`: each entry is an on-wall -> off-wall transition that looks
like a fall rather than a controlled down-climb or lower-off. `confidence` is
`"measured"` when a real downward-velocity spike exceeded the threshold
(`peak_drop_speed`, in multiples of torso scale per second -- three real
falls across different clips measured 8.9x-13.2x, well above the 4x default
threshold), or `"tracking_lost"` when pose tracking dropped out right at the
transition for long enough to be consistent with a fast fall, but no spike
could actually be measured (a genuinely fast fall can cause enough motion
blur, or carry the climber out of frame, that tracking fails exactly when a
speed reading is most needed). The `tracking_lost` path is corrected for a
real false-positive mode found on test footage: a big dynamic move can cause
the same kind of tracking dropout as a fall, without the climber leaving the
wall. It's suppressed by checking real (not interpolated/fabricated) hip
position just before and after the gap -- if the climber ended up level or
higher on the wall, it's treated as a dynamic move, not a fall.

Per attempt: start/end/duration, the time its highest point was reached,
`movement_efficiency` (net vertical gain from start to highest point, divided
by the hip-path length traveled getting there -- closer to 1 is a cleaner
climb, lower means more wasted sideways movement), and any detected stalls
(sustained near-zero hip speed, read: stuck at a crux / reading the route).

Note: efficiency and path length are measured over the **ascent to the
highest point reached**, not the whole attempt -- most attempts end with the
climber back down near the ground (topped out and down-climbed, fell, got
lowered), so start-to-end displacement would wash out to ~0 for nearly every
real attempt regardless of how clean the climbing itself was.

Also per attempt: `limb_usage` -- for each of the four limbs (wrist for
hands, ankle for feet -- see `limb_usage.py` for why ankle rather than toe),
total path length traveled, number of placements (sustained near-zero-speed
dwells), and total dwell time; plus `hand_asymmetry`/`foot_asymmetry`
((right - left) / (right + left) path length -- positive favors the right
limb, negative the left). The asymmetry ratio only counts frames where both
limbs in the pair are confidently tracked (MediaPipe visibility >= 0.5) --
an occluded limb's position doesn't go missing, it goes jittery, and
ungated that jitter reads as extra "movement" for whichever limb the camera
angle happens to occlude more, which would bias exactly the left/right
comparison this exists to produce. Per-limb path_length/dwells themselves
stay ungated.

Known limitation: dwell/placement counts over-fragment one real hold into
several when a hand or foot briefly reads as "moving" for a frame or two
mid-grip (measurement noise, not a real release) -- see `limb_usage.py`'s
module docstring for why bridging short gaps doesn't fix this without
creating a worse problem (confirmed: it chains through nearby noise and
merges unrelated placements into implausible multi-second blobs). Treat
`num_placements`/`total_dwell_time` as directionally useful, not exact.

All position-based math (speed, path length, torso-scale reference) corrects
for the frame's aspect ratio before combining x/y via Euclidean distance --
portrait video means a unit of normalized x and a unit of normalized y are
different physical distances, and naively combining them overweights
whichever axis the frame is narrower on.

## Validated against real footage

Run end-to-end against a real 46.6s bouldering-gym clip (steep/overhung wall,
one climber, one continuous attempt). See the Outline doc
("Climbing video pose analyzer -- project idea") for what was learned from
that run -- detection rates, threshold tuning, and known rough edges.
