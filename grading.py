"""Shared HDR-to-display camera grade for the falling-pixels videos.

Input `acc` is linear HDR light per pixel, float (H, W, 3), in particle-coverage
units: 1.0 = one full particle's worth of that channel. Three stages, mimicking
a camera:
  1. channel crosstalk — sensor filter tails; total light conserved,
  2. two-scale gaussian bloom of the over-threshold excess — lens glare;
     sub-threshold light is untouched, so the image body stays sharp,
  3. soft exposure curve t = 1 - exp(-exposure * L^gamma), saturating each
     channel smoothly (or the rational-knee variant; see `grade`).
Output is uint8 RGB, lerped from `bg` toward white by t. Lower `exposure` /
higher `bloom_thresh` preserve more highlight structure; `gamma` < 1 widens
the shoulder. Library module only — no CLI; import and call `grade`.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def grade(acc, exposure=0.9, gamma=0.65, knee=None, crosstalk=0.05,
          bloom_thresh=2.5, bloom_near=0.4, bloom_wide=0.18, bg=(16, 16, 20)):
    """Grade linear `acc` (particle-coverage units) to a uint8 RGB frame.

    knee=None (default) uses the t = 1 - exp(-exposure * L^gamma) curve.
    knee=M switches to t = 1 - exp(-exposure * f(L)/f(1)) with
    f(L) = L/(1+L/M): near-linear for L << M, rational compression above, and
    normalized so t(1) = 1-exp(-exposure) exactly — single-coverage pixels and
    the base fractal keep their brightness. Smaller M = stronger highlight
    squeeze; `gamma` is ignored in knee mode."""
    acc = acc.astype(np.float32, copy=False)
    # Crosstalk: each channel leaks `crosstalk` of its light, split evenly to
    # the other two, so hot single-channel pixels whiten without gaining energy.
    tot = acc.sum(axis=-1, keepdims=True)
    L = (1.0 - crosstalk) * acc + (crosstalk / 2.0) * (tot - acc)
    # Bloom only the light above bloom_thresh so the body of the image stays sharp.
    excess = np.maximum(L - bloom_thresh, 0.0)
    # Near glare: sigma 6 px at full res (sigma 0 on the channel axis: no color mixing).
    L = L + bloom_near * gaussian_filter(excess, sigma=(6, 6, 0))
    # Wide glare: blur at quarter res (sigma 5 there ~ 20 px full-res), bilinear upsample.
    wide = gaussian_filter(np.ascontiguousarray(excess[::4, ::4]), sigma=(5, 5, 0))
    H, W = L.shape[:2]
    L = L + bloom_wide * zoom(wide, (H / wide.shape[0], W / wide.shape[1], 1), order=1)
    L = np.maximum(L, 0.0)
    if knee is not None:
        f = L / (1.0 + L / knee)
        t = 1.0 - np.exp(-exposure * f * (1.0 + 1.0 / knee))
    else:
        t = 1.0 - np.exp(-exposure * np.power(L, gamma))
    # t in [0,1) maps bg -> white, so unlit pixels sit on the dark background tint.
    bgv = np.asarray(bg, dtype=np.float32)
    return np.clip(bgv + (255.0 - bgv) * t, 0, 255).astype(np.uint8)
