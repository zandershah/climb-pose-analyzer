# climb-pose-analyzer

Finds the climber's pose in a recorded bouldering video, draws a skeleton over it,
and measures attempts, stalls, drops, movement efficiency and limb use. It handles
one climber per video and does not detect holds or routes.

## Setup

```
uv sync
direnv allow
mkdir -p models
curl -sL -o models/pose_landmarker_lite.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
```

Run the tests, which need neither the model nor a video, with `uv run pytest`.

### Import errors

- **`libEGL.so.1` not found (NixOS):** MediaPipe needs it even on the CPU. `.envrc`
  points at a `libglvnd` store path, which garbage collection can remove. The lasting
  fix is adding `libglvnd` to `nix-ld.libraries`.
- **`libxcb.so.1` or `libgthread` not found:** MediaPipe installs
  `opencv-contrib-python`, which can overwrite the headless `cv2`. Restore it with:

  ```
  uv run --reinstall-package opencv-python-headless python -c "import cv2"
  ```

## Usage

```
uv run climb-pose-analyzer path/to/video.mov [--ghost] [--no-cache] [--output-dir DIR]
```

| File in `output/` | Contents |
|---|---|
| `<stem>_overlay.mp4` | Annotated video |
| `<stem>_ghost.mp4` | With `--ghost`: the original beside the annotations on a dimmed copy. Doubles render time |
| `<stem>_summary.json` | Measurements |
| `<stem>_keypoints.npz` | Cached pose data. `--no-cache` ignores this file and does not update it |

### Overlay

- Green skeleton with orange joints.
- Magenta line: horizontal distance from the hips to the feet.
- Cyan trail: hip path over the last 1.5 s.
- Top left: on or off the wall, attempt number, and "STALL" during a stall.
- "DROP (Nx)" in red for a measured drop, or "DROP? (tracking lost)" in yellow.

### Summary

Speeds are in torso lengths per second. Distances are in frame heights.

- **`drops`**: fast descents off the wall. A drop can be a fall or a jump down after
  topping; the tool cannot tell which. `confidence` is `measured` when the speed was
  above 4, or `tracking_lost` when the climber disappeared while on the wall and was not
  next seen on it.
- **`attempts`**: periods on the wall. A tracking loss of up to 3 s between two on-wall
  positions stays within one attempt.
  - `movement_efficiency`: height gained divided by hip path length, from the start of
    the attempt to its highest point. 1 is a straight line up.
  - `stalls`: at least 1 s with almost no hip movement.
  - `limb_usage`: distance, placements and still time for each hand and foot. Placement
    counts are approximate. `hand_asymmetry` and `foot_asymmetry` are
    (right - left) / (right + left) distance over frames where both limbs are visible,
    so negative means the left moved more.
