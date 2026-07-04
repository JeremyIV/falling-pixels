#!/usr/bin/env python3
"""Render the "falling pixels" magnetic-pendulum video.

Every output pixel is one initial condition of the damped magnetic pendulum,
colored pure R/G/B by which of the three magnets captures it. A basin
pre-pass runs the same deterministic sim to convergence to assign those
colors, so the fall render replays each trajectory exactly. Particles seed a
circle circumscribing the view rather than the view rectangle, so no
rectangular seed boundary swirls into frame during the collapse.

Simulation runs on torch (MPS if available) over a 2x-supersampled grid
(~10M particles at full res). Each frame is splatted bilinearly as additive
linear light in coverage units — 1.0 = one particle's full coverage of an
output pixel — and appended as float16 to an HDR forward master (+ .json
sidecar: width/height/fps/frames/dtype). grade_cut.py regrades and recuts
that master without re-simulating. This script also assembles a
default-graded preview mp4: settled dots -> unfurl (fall played backward) ->
fractal hold -> forward collapse; first and last frames match, so it loops.
Physics, palette, and view match the interactive pendulum demo this was
derived from.

Usage:
  python3 render_fall.py out.mp4          # full render: 1080x1440, 60 fps, ~88 s loop
  python3 render_fall.py out.mp4 --test   # quick 270x360, 30 fps, ~6 s sanity run
"""
import json
import math
import subprocess
import sys
import time

import numpy as np
import torch

from grading import grade

TEST = "--test" in sys.argv
OUT = next((a for a in sys.argv[1:] if not a.startswith("-")), "pendulum_fall.mp4")

# TEST scales everything down for a seconds-long sanity run: tiny frames, short
# segments, and 12 sim steps per frame so the preview still spans the full
# collapse dynamics (900 sim steps vs 2520 in the full render).
W_OUT, H_OUT = (270, 360) if TEST else (1080, 1440)
FPS = 30 if TEST else 60
FWD_S = 2.5 if TEST else 42.0
ZOOM_S = 2.5 if TEST else 54.0
HOLD_END_S = 0.3 if TEST else 0.5
HOLD_FRACTAL_S = 0.4 if TEST else 3.0
SS = 2.0                            # supersample: SS^2 sim particles per output pixel at seed
STEPS_PER_FRAME = 12 if TEST else 1

HWX = 4.8                           # view half-width, world units (widest framing)
HWY = HWX * H_OUT / W_OUT           # half-height follows output aspect
HW_MID, HW_END = 2.0, 1.4           # zoom targets: half-width at phase split / schedule end
ZOOM_SPLIT = 0.6                    # fraction of ZOOM_S spent on phase 1 (HWX -> HW_MID)
# DT: sim timestep. SPRING: linear pull toward origin. HH: magnet softening
# = bob height^2 above the magnet plane (0.35^2). FRIC: velocity drag.
DT, SPRING, HH, FRIC = 0.04 / 3, 0.5, 0.1225, 0.15
MAGS = [(0.0, 1.0), (-0.866, -0.5), (0.866, -0.5)]  # unit circle, 90/210/330 deg
COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
GRAY, BG = (40, 40, 44), (16, 16, 20)               # GRAY = basin unresolved
BASIN_MAX_STEPS = 6750              # pre-pass cap (90 sim-seconds); exits early >99.95% settled
GRADE = dict(exposure=0.9, gamma=0.65, crosstalk=0.05, bloom_thresh=2.5)  # preview grade only;
                                    # the HDR master keeps full range for grade_cut.py regrades

PW, PH = int(W_OUT * SS), int(H_OUT * SS)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"device={DEV} out={W_OUT}x{H_OUT}@{FPS} forward={FWD_S}s "
      f"(dots {HOLD_END_S}s / unfurl / fractal {HOLD_FRACTAL_S}s / collapse)", flush=True)


R_SEED = math.hypot(HWX, HWY)  # circumscribing-circle radius = distance to view corner


def grid():
    # Square lattice at supersample pitch, clipped to the circumscribing circle:
    # the off-screen ring means no straight seed edge ever swirls into view.
    dx = 2 * HWX / PW
    n = int(round(2 * R_SEED / dx))
    c = ((torch.arange(n, dtype=torch.float32, device=DEV) + 0.5) / n - 0.5) * 2 * R_SEED
    wy, wx = torch.meshgrid(-c, c, indexing="ij")
    wx, wy = wx.flatten(), wy.flatten()
    keep = wx * wx + wy * wy <= R_SEED * R_SEED
    return wx[keep].clone(), wy[keep].clone()


def step(x, y, vx, vy):
    # One physics step: spring toward origin + drag, plus each magnet's
    # inverse-square pull softened by HH (bob swings above the magnet plane,
    # so horizontal force ~ d_vec / (|d|^2 + HH)^(3/2) — finite at d = 0).
    # Symplectic (semi-implicit) Euler: v += a*dt, then x += v_new*dt.
    ax = -SPRING * x - FRIC * vx
    ay = -SPRING * y - FRIC * vy
    for mx, my in MAGS:
        dx, dy = mx - x, my - y
        d2 = dx * dx + dy * dy + HH
        w = 1.0 / (d2 * torch.sqrt(d2))
        ax = ax + dx * w
        ay = ay + dy * w
    vx = vx + ax * DT
    vy = vy + ay * DT
    return x + vx * DT, y + vy * DT, vx, vy


def basin_colors():
    x, y = grid()
    vx = torch.zeros_like(x)
    vy = torch.zeros_like(y)
    near = torch.full_like(x, -1, dtype=torch.int32)
    cnt = torch.zeros_like(near)
    result = torch.full_like(near, -1)
    t0 = time.time()
    for s in range(BASIN_MAX_STEPS):
        x, y, vx, vy = step(x, y, vx, vy)
        # Captured = slow (|v|^2 < 0.05) AND within sqrt(0.1) of the same
        # magnet for >25 consecutive steps; ties go to the lowest magnet index.
        slow = (vx * vx + vy * vy) < 0.05
        hit = torch.full_like(near, -1)
        for m, (mx, my) in enumerate(MAGS):
            dx, dy = mx - x, my - y
            hit = torch.where(slow & ((dx * dx + dy * dy) < 0.1) & (hit < 0),
                              torch.full_like(near, m), hit)
        cnt = torch.where((hit >= 0) & (hit == near), cnt + 1, torch.zeros_like(cnt))
        near = hit
        result = torch.where((cnt > 25) & (result < 0), hit, result)
        if s % 250 == 249:
            done = (result >= 0).float().mean().item()
            print(f"  basin pass: step {s+1}/{BASIN_MAX_STEPS}, settled {done*100:.1f}%, "
                  f"{time.time()-t0:.0f}s", flush=True)
            if done > 0.9995:
                break
    res = result.cpu().numpy()
    col = np.empty((res.size, 3), dtype=np.float32)
    col[:] = GRAY
    for m, c in enumerate(COLORS):
        col[res == m] = c
    print(f"basin pass done in {time.time()-t0:.0f}s; gray {np.mean(res < 0)*100:.2f}%",
          flush=True)
    return col


def accumulate(xn, yn, col, hw):
    # Bilinear splat, additive: each particle's color is split over its 4
    # nearest output pixels by coverage weight and summed per channel via
    # bincount. Result is the linear-light HDR frame for the current view hw.
    hh = hw * H_OUT / W_OUT
    sx = (xn / (2 * hw) + 0.5) * W_OUT - 0.5
    sy = (0.5 - yn / (2 * hh)) * H_OUT - 0.5
    ix0 = np.floor(sx).astype(np.int64)
    iy0 = np.floor(sy).astype(np.int64)
    fx = (sx - ix0).astype(np.float32)
    fy = (sy - iy0).astype(np.float32)
    accc = [np.zeros(H_OUT * W_OUT, dtype=np.float64) for _ in range(3)]
    for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                      (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        gx, gy = ix0 + ox, iy0 + oy
        ok = (gx >= 0) & (gx < W_OUT) & (gy >= 0) & (gy < H_OUT)
        idx = (gy[ok] * W_OUT + gx[ok])
        wo = w[ok].astype(np.float64)
        for c in range(3):
            accc[c] += np.bincount(idx, weights=wo * col[ok, c], minlength=H_OUT * W_OUT)
    # Energy normalization: at seed density an output pixel sits under SS^2
    # particles carrying 0-255 channel values, so dividing by SS^2 * 255 makes
    # full coverage by one basin color accumulate to exactly 1.0 linear light.
    energy = 1.0 / (SS * SS * 255.0)
    return np.stack([a.reshape(H_OUT, W_OUT) for a in accc], axis=-1).astype(np.float32) * energy


def main():
    col = basin_colors()
    x, y = grid()
    print(f"particles in circle: {x.numel()/1e6:.1f}M (seed radius {R_SEED:.2f})", flush=True)
    vx = torch.zeros_like(x)
    vy = torch.zeros_like(y)
    fwd_frames = round(FWD_S * FPS)
    hdr_path = OUT.rsplit(".", 1)[0] + "_hdr_master.raw"
    hdr_f = open(hdr_path, "wb")

    def emit(hw):
        # Append the raw float16 frame to the HDR master, return the
        # preview-graded uint8 frame for the mp4 assembly.
        acc = accumulate(x.cpu().numpy(), y.cpu().numpy(), col, hw)
        hdr_f.write(acc.astype(np.float16).tobytes())
        return grade(acc, **GRADE)

    frames = [emit(HWX)]
    t0 = time.time()
    for f in range(fwd_frames):
        for _ in range(STEPS_PER_FRAME):
            x, y, vx, vy = step(x, y, vx, vy)
        # Two-phase zoom schedule, geometric in half-width (linear in log hw)
        # so the zoom rate reads as constant on screen; each phase is
        # smoothstep-eased. Phase 1: HWX -> HW_MID over the first ZOOM_SPLIT of
        # ZOOM_S; phase 2: HW_MID -> HW_END over the rest. In the full render
        # ZOOM_S > FWD_S, so the collapse ends partway through phase 2 and
        # HW_END is the schedule's asymptote, not the final framing.
        u = min(1.0, (f + 1) / round(ZOOM_S * FPS))
        if u < ZOOM_SPLIT:
            s = u / ZOOM_SPLIT
            s = s * s * (3 - 2 * s)
            hw = HWX * (HW_MID / HWX) ** s
        else:
            s = (u - ZOOM_SPLIT) / (1 - ZOOM_SPLIT)
            s = s * s * (3 - 2 * s)
            hw = HW_MID * (HW_END / HW_MID) ** s
        frames.append(emit(hw))
        if f % 60 == 59:
            el = time.time() - t0
            print(f"  frame {f+1}/{fwd_frames}  {el:.0f}s elapsed, "
                  f"ETA {el/(f+1)*(fwd_frames-f-1):.0f}s", flush=True)
    hdr_f.close()
    with open(hdr_path.rsplit(".", 1)[0] + ".json", "w") as jf:
        json.dump({"width": W_OUT, "height": H_OUT, "fps": FPS,
                   "frames": len(frames), "dtype": "float16"}, jf)
    print(f"wrote HDR forward master {hdr_path} ({len(frames)} frames)", flush=True)
    last = len(frames) - 1
    rev = list(range(last, -1, -1))
    seq = ([last] * round(HOLD_END_S * FPS) + rev
           + [0] * round(HOLD_FRACTAL_S * FPS) + list(range(len(frames))))
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W_OUT}x{H_OUT}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
         "-movflags", "+faststart", OUT],
        stdin=subprocess.PIPE)
    for i in seq:
        ff.stdin.write(frames[i].tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed — preview mp4 is incomplete (HDR master is intact)")
    print(f"wrote {OUT} ({len(seq)} frames, {len(seq)/FPS:.1f}s: "
          f"dots {HOLD_END_S}s -> unfurl {len(rev)/FPS:.1f}s -> "
          f"fractal {HOLD_FRACTAL_S}s -> collapse {len(frames)/FPS:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
