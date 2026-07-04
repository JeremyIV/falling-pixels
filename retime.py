#!/usr/bin/env python3
"""Variable-speed retime of a finished video, with smooth speed ramps.

Purpose: speed through the slow middle of the final render while leaving the
rest untouched — speed is exactly 1x everywhere outside the window.

Speed profile (all times in seconds of source time, symmetric about `center`):
  speed(t) = 1        outside the window,     |t - center| >= inner + ramp
           = flat     in the inner region,    |t - center| <= inner
           = 1<->flat smoothstep blend across the `ramp`-second shoulders
Affected window = center +- (inner + ramp) seconds.

Frame map: source frame i (midpoint time src_t[i]) occupies
1/(FPS*speed(src_t[i])) seconds of output time; the cumulative sum out_time
gives each frame's output interval, and searchsorted maps every output-frame
midpoint to the source frame whose interval contains it — monotonic by
construction. Output stays at the source fps: speeding up drops source frames
(each used at most once for speeds >= 1); no resampling or frame blending.

Usage:
  retime.py IN.mp4 OUT.mp4 --center 43 --flat 2.0 --inner 7.5 --ramp 5
    --center  s, midpoint of the affected window
    --flat    peak speed multiplier, held throughout the inner region
              (>1 drops frames to speed up; <1 repeats frames to slow down)
    --inner   s, half-width of the flat peak-speed inner region
    --ramp    s, length of each smoothstep ramp
All flags are optional; the values shown above are the defaults.
"""
import subprocess
import sys

import numpy as np

# Minimal flag parser: consume each `--key value` pair; the two leftover
# positionals are IN and OUT. Values are seconds except `flat` (multiplier).
args = sys.argv[1:]
opt = {"center": 43.0, "flat": 2.0, "inner": 7.5, "ramp": 5.0}
for k in list(opt):
    f = "--" + k
    if f in args:
        i = args.index(f)
        opt[k] = float(args[i + 1])
        del args[i:i + 2]
SRC, OUT = args[0], args[1]

# Probe geometry, fps, and the exact frame count (-count_frames decodes the
# whole stream, so N matches what the rawvideo decode below will actually emit).
probe = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
     "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
     "-of", "csv=p=0", SRC], capture_output=True, text=True, check=True
).stdout.strip().split(",")
W, H = int(probe[0]), int(probe[1])
num, den = probe[2].split("/")
FPS = int(round(int(num) / int(den)))
N = int(probe[3])
# Bytes per rgb24 frame — the unit of the raw pipes below.
FB = W * H * 3


# Speed multiplier at source time t (s). w is the smoothstep blend weight:
# 1 in the inner region, 0 outside the window, u*u*(3-2u) across the ramps
# (C1-continuous, so the speed change never jerks). Blends 1x <-> flat x.
def speed(t):
    d = abs(t - opt["center"])
    if d <= opt["inner"]:
        w = 1.0
    elif d >= opt["inner"] + opt["ramp"]:
        w = 0.0
    else:
        u = 1.0 - (d - opt["inner"]) / opt["ramp"]
        w = u * u * (3 - 2 * u)
    return 1.0 + (opt["flat"] - 1.0) * w


# Frame map. Source frame i (midpoint src_t[i]) occupies 1/(FPS*speed) seconds
# of output time; out_time is the cumulative output clock, so frame i owns the
# output interval [out_time[i], out_time[i+1]). n_out = the retimed duration
# floored to whole frames at the source FPS. For each output-frame midpoint,
# searchsorted(side="right") - 1 picks the owning source frame; out_time is
# strictly increasing, so need[] is monotonic non-decreasing by construction.
# clip is a float-edge-case safety net only.
src_t = (np.arange(N) + 0.5) / FPS
out_dt = (1.0 / FPS) / np.array([speed(t) for t in src_t])
out_time = np.concatenate([[0.0], np.cumsum(out_dt)])
n_out = int(np.floor(out_time[-1] * FPS))
need = np.searchsorted(out_time, (np.arange(n_out) + 0.5) / FPS, side="right") - 1
need = np.clip(need, 0, N - 1)
print(f"{N} src frames ({N/FPS:.1f}s) -> {n_out} out frames ({n_out/FPS:.1f}s), "
      f"window {opt['center']-opt['inner']-opt['ramp']:.1f}..{opt['center']+opt['inner']+opt['ramp']:.1f}s "
      f"at up to {opt['flat']:.1f}x", flush=True)

# Decode -> raw rgb24 -> re-encode at the SAME fps (crf 18 ~ visually lossless).
# The retime happens purely through which frames get written: dropped where
# speed > 1, repeated where < 1. No resampling or blending.
dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", SRC, "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-preset", "medium", "-movflags", "+faststart", OUT],
                       stdin=subprocess.PIPE)
# Stream through: write source frame i once per output slot that maps to it
# (need[] is monotonic, so a single forward pass with cursor j suffices).
j = 0
for i in range(N):
    buf = dec.stdout.read(FB)
    if len(buf) < FB:
        break
    while j < n_out and need[j] == i:
        enc.stdin.write(buf)
        j += 1
dec.wait()
enc.stdin.close()
enc.wait()
print(f"wrote {OUT} ({j} frames, {j/FPS:.1f}s)", flush=True)
