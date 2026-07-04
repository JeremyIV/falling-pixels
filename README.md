# falling-pixels

The magnetic-pendulum basin fractal, falling: every pixel of the fractal is released as a
physical particle and simulated until the whole image collapses into three points of light —
then time reverses and the fractal reassembles.

![preview — whole video at ~5x speed](assets/preview.gif)

*Preview sped up ~5x. Full-quality video: [latest release](https://github.com/JeremyIV/falling-pixels/releases/latest).*

## What this is

A 76.6-second, 1080x1440 @ 60 fps palindromic loop. Frame one is the classic magnetic-pendulum
basin fractal: each pixel is an initial condition of a damped pendulum over three magnets,
colored red/green/blue by which magnet eventually captures the bob. Then all ~10 million pixels
fall at once, each following its own chaotic trajectory, rendered as additive glowing light. The
swarm collapses through caustic veils into three points, then the video reverses and the fractal
reassembles. First and last frames match, so it loops seamlessly.

There is an [interactive demo of the same fractal](https://jeremyiv.github.io/chaos-gallery/pendulum/)
with identical physics constants.

![stills: fractal, mid-collapse veil, basin clouds, settled dots](assets/montage.png)

## How it works

**Physics.** Unit-mass bob, spring toward the origin (k = 0.5), three magnets on the unit circle
120° apart, velocity drag 0.15. Each magnet pulls with (m − p) / (d² + h²)^(3/2) where
h² = 0.1225 — the magnets sit below the pendulum plane, so the force stays finite directly over
a magnet. Integration is symplectic (semi-implicit) Euler at dt = 0.04/3.

**Falling pixels.** Two passes over the same deterministic simulation:

1. *Basin pre-pass* — run every initial condition to convergence (captured = slow and near the
   same magnet for 25+ consecutive steps) and record which magnet wins. That assigns each
   particle its pure R/G/B color.
2. *Fall render* — reset and replay the identical trajectories, splatting each particle
   bilinearly into the frame as additive linear light, one frame per sim step. Determinism
   guarantees every particle traces exactly the path that earned it its color.

Particles seed a circle circumscribing the view rather than the view rectangle, so no straight
seed edge ever swirls into frame during the collapse. 2x supersampling puts 4 particles under
each output pixel at seed time, and energy is normalized so full coverage by one basin color
accumulates to exactly 1.0 linear light.

## Pipeline

Simulation is expensive; look decisions are cheap. So `render_fall.py` writes a raw float16
linear-light **HDR master** (~22 GB at full resolution, with a .json sidecar), and everything
downstream — grading, cut assembly, auto-exposure, trims, retimes — operates on that master in
minutes without re-simulating.

| Stage | Script | What it does |
|---|---|---|
| Simulate | `render_fall.py` | Basin pre-pass + fall render of ~10M particles on torch (MPS if available). Writes the HDR master and a default-graded looping preview mp4. ~40 min for 2521 frames on an M3 Max. |
| Grade | `grading.py` | Shared library (no CLI): HDR → display. Energy-conserving channel crosstalk (sensor filter tails), two-scale gaussian bloom of only the over-threshold excess (lens glare, image body stays sharp), soft exposure curve t = 1 − exp(−exposure · L^γ). |
| Cut | `grade_cut.py` | Grades the master and assembles the final mp4 from SPEC tokens (`fwd`, `rev`, `hold0:S`, `holdN:S`). `--trim-end` drops the near-converged tail; `--auto` enables auto-exposure. |
| Retime | `retime.py` | Variable-speed retime of a finished mp4: 1x outside a window around `--center`, a flat peak multiplier inside, C1 smoothstep ramps between. Realized purely by dropping/repeating whole frames — no blending. |

**Auto-exposure.** `--auto` meters each frame by approximating the grade (crosstalk + bloom) on
a 4x-downsampled copy, taking the 99th percentile of lit-pixel brightness, and setting
k = clip(4.2 / p99^γ, 0.15, `--exposure`) so that percentile lands just under white. k is
smoothed over ~0.75 s in log space to kill flicker. Exposure is a pure function of frame
content, so a palindromic cut (`fwd rev`) gets identical exposure on its first and last frames —
no seam at the loop point.

## Usage

```bash
pip install -r requirements.txt      # numpy, scipy, torch; ffmpeg must be on PATH

# 1. Sanity check: 270x360 @ 30 fps, ~1 min end to end
python3 render_fall.py out.mp4 --test

# 2. Full render: 1080x1440 @ 60 fps, ~10M particles, 2521 frames.
#    ~40 min on an M3 Max; writes out_hdr_master.raw (~22 GB) + a preview mp4.
python3 render_fall.py out.mp4

# 3. Final cut: fractal hold -> collapse -> reversal -> hold, auto-exposed,
#    last 4 near-static seconds trimmed. Minutes; no re-simulation.
python3 grade_cut.py out_hdr_master.raw final.mp4 hold0:1 fwd rev hold0:2 --auto --trim-end 4

# 4. Speed through the slow, near-settled middle of the palindrome (2x peak).
python3 retime.py final.mp4 final_midfast.mp4 --center 43 --flat 2 --inner 7.5 --ramp 5
```

Look tweaks only re-run step 3: `--exposure`, `--gamma`, `--crosstalk`, `--bloom-thresh` pass
through to `grading.grade()`. SPEC tokens concatenate in playback order: `fwd` = master frames
0..N−1, `rev` = the same reversed, `hold0:SECONDS` freezes the full fractal, `holdN:SECONDS`
freezes the settled points.

## Requirements

- Python 3.9+ with numpy, scipy, torch (Apple-Silicon MPS when available, otherwise CPU)
- ffmpeg on PATH
- ~25 GB free disk for the full-resolution HDR master

## Related

- [Interactive magnetic-pendulum fractal](https://jeremyiv.github.io/chaos-gallery/pendulum/) —
  same physics, explorable in the browser (part of the chaos gallery).

MIT licensed.
