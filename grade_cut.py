#!/usr/bin/env python3
"""Grade and cut an HDR forward master into an mp4 — no re-simulation.

The HDR master (written by render_fall.py) is raw float16 linear light,
frame 0 = full fractal, last frame = settled points, with a .json sidecar
(same basename: m.raw -> m.json) giving width/height/fps/frames. Grading
(exposure/crosstalk/bloom) and cut assembly happen here, so look tweaks
take minutes instead of a re-render.

Usage:
  grade_cut.py MASTER.raw OUT.mp4 SPEC... [--exposure X] [--gamma G]
               [--crosstalk C] [--bloom-thresh T] [--trim-end SECONDS]
               [--auto] [--lit-thresh L]

Flags may appear anywhere; every other argument after the two paths is a
SPEC token. Tokens concatenate in playback order:
  fwd            forward master, frames 0..N-1
  rev            same frames reversed, N-1..0
  hold0:SECONDS  freeze frame 0 (full fractal) for SECONDS
  holdN:SECONDS  freeze frame N-1 (settled points) for SECONDS

--gamma/--crosstalk/--bloom-thresh pass straight to grade() (grading.py;
defaults 0.65 / 0.05 / 2.5). Without --auto, --exposure does too (grade()
defaults to 0.9).

--trim-end S drops the last S seconds of the forward master (the
near-converged tail where almost nothing moves), shortening fwd, rev, and
the frame holdN refers to.

--auto enables auto-exposure. Per frame: approximate the grade (crosstalk +
bloom on a 4x-downsampled copy), meter the 99th percentile of lit-pixel
brightness (max channel, linear light), then k = clip(4.2 / p99^gamma,
0.15, k_max) so p99 lands just below white (top ~1% of the light may
clip). k_max is --exposure (default 1.9 under --auto, the wide-open
aperture). k is smoothed over ~0.75 s in log space to kill flicker.
Exposure is a pure function of frame content, so a palindrome cut
(fwd rev) gets identical exposure on its first and last frames
automatically — no seam.

--lit-thresh L (default 0.02, linear light; --auto only) is the metering
floor: pixels whose max channel is <= L don't count as lit. Raise it when
dim static background light would otherwise dominate the percentile and
pin the exposure.

Example (fractal-first cut, softer highlights):
  grade_cut.py m_hdr_master.raw out.mp4 hold0:1 fwd holdN:0.5 rev hold0:2 --exposure 1.6
"""
import json
import subprocess
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from grading import grade

# Hand-rolled flag parsing: each flag (+ value) is plucked out wherever it
# sits, so what remains is exactly MASTER OUT SPEC...
args = sys.argv[1:]
opts = {}
trim_end = 0.0
auto = "--auto" in args
if auto:
    args.remove("--auto")
if "--trim-end" in args:
    i = args.index("--trim-end")
    trim_end = float(args[i + 1])
    del args[i:i + 2]
# Metering floor for --auto (linear light): pixels at/below this are not "lit".
lit_thresh = 0.02
if "--lit-thresh" in args:
    i = args.index("--lit-thresh")
    lit_thresh = float(args[i + 1])
    del args[i:i + 2]
for flag, key in (("--exposure", "exposure"), ("--gamma", "gamma"),
                  ("--crosstalk", "crosstalk"), ("--bloom-thresh", "bloom_thresh")):
    if flag in args:
        i = args.index(flag)
        opts[key] = float(args[i + 1])
        del args[i:i + 2]
MASTER, OUT = args[0], args[1]
SPEC = args[2:]
if not SPEC:
    sys.exit("no SPEC tokens given — nothing to assemble (try: hold0:1 fwd rev hold0:2)")

with open(MASTER.rsplit(".", 1)[0] + ".json") as jf:
    meta = json.load(jf)
W, H, FPS, N_ALL = meta["width"], meta["height"], meta["fps"], meta["frames"]
# memmap, not read(): the master can be many GB; frames page in on demand.
hdr = np.memmap(MASTER, dtype=np.float16, mode="r", shape=(N_ALL, H, W, 3))
# Drop the near-converged tail; floor of 2 keeps fwd/rev well-defined.
N = max(2, N_ALL - round(trim_end * FPS))
print(f"master: {N_ALL} frames {W}x{H}@{FPS}, using first {N} "
      f"(trim-end {trim_end}s); grade opts: {opts or 'defaults'}", flush=True)

expo = None
if auto:
    # Under --auto, --exposure becomes the aperture ceiling; grade() gets a
    # per-frame k instead of a fixed one (pop so it isn't passed twice).
    k_max = opts.pop("exposure", 1.9)
    # These .get defaults mirror grade()'s signature so the metering
    # approximation tracks what the real grade will do.
    g = opts.get("gamma", 0.65)
    ct = opts.get("crosstalk", 0.05)
    bt = opts.get("bloom_thresh", 2.5)
    t0 = time.time()
    # 1.0 is the fallback p99 for frames with nothing lit.
    p99 = np.ones(N)
    for i in range(N):
        # 4x downsample: metering needs coarse stats, not pixels.
        a = np.asarray(hdr[i][::4, ::4], dtype=np.float32)
        tot = a.sum(axis=-1, keepdims=True)
        # Crosstalk: each channel leaks ct/2 into the other two (as in grade()).
        L = (1 - ct) * a + (ct / 2) * (tot - a)
        # Bloom approximation: blurred excess above bloom_thresh, two radii.
        # Sigmas 1.5/5 are grade()'s 6/20 px scaled to the 4x downsample;
        # weights 0.4/0.18 match its bloom_near/bloom_wide.
        ex = np.maximum(L - bt, 0.0)
        L = L + 0.4 * gaussian_filter(ex, (1.5, 1.5, 0)) + 0.18 * gaussian_filter(ex, (5, 5, 0))
        mx = L.max(axis=-1)
        # Lit population: max-channel above the metering floor. The 1e-3
        # floor keeps k finite on almost-black frames.
        lit = mx[mx > lit_thresh]
        if lit.size:
            p99[i] = max(np.percentile(lit, 99), 1e-3)
    # 4.2 lands p99 just under white through the tone curve
    # (t = 1 - exp(-k*L^g) gives t(p99) = 1 - exp(-4.2) ~ 0.985). Clip
    # ceiling k_max is the aperture: dim frames never brighten past it.
    # Clip floor 0.15 keeps blown-out frames from being crushed dark.
    k_raw = np.clip(4.2 / np.power(p99, g), 0.15, k_max)
    # Smooth in log space (sigma ~0.75 s): multiplicative changes average
    # correctly, so ramps stay symmetric and flicker dies.
    expo = np.exp(gaussian_filter1d(np.log(k_raw), FPS * 0.75, mode="nearest"))
    print(f"auto-exposure: metered {N} frames in {time.time()-t0:.0f}s; "
          f"k range {expo.min():.2f}..{expo.max():.2f} "
          f"(raw {k_raw.min():.2f}..{k_raw.max():.2f})", flush=True)

# Grade each master frame once; the cut below only reorders indices.
# graded holds all N frames as uint8 rgb24 (N*H*W*3 bytes in RAM).
t0 = time.time()
graded = []
for i in range(N):
    o = dict(opts, exposure=float(expo[i])) if auto else opts
    graded.append(grade(np.asarray(hdr[i], dtype=np.float32), **o))
    if i % 200 == 199:
        el = time.time() - t0
        print(f"  graded {i+1}/{N}  {el:.0f}s, ETA {el/(i+1)*(N-i-1):.0f}s", flush=True)

# Expand SPEC tokens into one flat frame-index sequence.
seq = []
for tok in SPEC:
    if tok == "fwd":
        seq.extend(range(N))
    elif tok == "rev":
        seq.extend(range(N - 1, -1, -1))
    elif tok.startswith("hold0:"):
        seq.extend([0] * round(float(tok.split(":")[1]) * FPS))
    elif tok.startswith("holdN:"):
        seq.extend([N - 1] * round(float(tok.split(":")[1]) * FPS))
    else:
        sys.exit(f"unknown spec token: {tok}")

# Stream rgb24 frames straight into x264; crf 18 is near-transparent.
enc = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
     "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
     "-movflags", "+faststart", OUT],
    stdin=subprocess.PIPE)
for i in seq:
    enc.stdin.write(graded[i].tobytes())
enc.stdin.close()
if enc.wait() != 0:
    sys.exit("ffmpeg failed — output is incomplete")
print(f"wrote {OUT} ({len(seq)} frames, {len(seq)/FPS:.1f}s)", flush=True)
