#!/usr/bin/env python3
"""Anisotropic ridge terrain with a controllable direction.

Protocol v3, Day 1. The generator exists to define the task, not to imitate the reference map: it
produces ridges whose crest lines run along a single azimuth theta, at a fixed physical scale, so that
a model can be asked to complete a held-out orientation.

Construction: ridged noise in a rotated frame. With u along the crests and v across them,

    h = sum_o a_o * (1 - |noise(u / lam_along_o, v / lam_cross_o)|)

lam_along >> lam_cross makes the crests elongated along theta. `--levels` quantises the output to block
heights, which is what the reference map is (its slope histogram is spiky because of it); descriptive
comparisons against the reference are made on the quantised grid.

Usage:
  python gen_ridge.py --theta 30 --size 512 --out preview/gen/theta30.npy
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fit_heightfield import noise2  # noqa: E402


def ridge_field(size: int, theta_deg: float, seed: int = 0,
                lam_along: float = 220.0, lam_cross: float = 55.0, octaves: int = 4,
                relief: float = 240.0, levels: int = 0, base: float = 40.0,
                mix: float = 0.15) -> np.ndarray:
    """Height field with crest lines along theta_deg (degrees, measured from +x towards +z)."""
    th = math.radians(theta_deg)
    x = np.arange(size, dtype=np.float64)
    X, Z = np.meshgrid(x, x)
    u = X * math.cos(th) + Z * math.sin(th)          # along the crests
    v = -X * math.sin(th) + Z * math.cos(th)         # across them

    h = np.zeros_like(X)
    amp, f = 1.0, 1.0
    norm = 0.0
    for o in range(octaves):
        n = noise2(u / (lam_along * f), v / (lam_cross * f), 1.0, seed + o * 7919, 2)
        h += amp * (1.0 - np.abs(n))
        norm += amp
        amp *= 0.5
        f *= 2.0

    h = h / max(norm, 1e-9)
    # a little isotropic relief so the surface is not a set of carved plateaus: the ridges stay
    # anisotropic, but the intervening ground has a graded slope instead of a flat floor
    if mix > 0:
        g = noise2(X / 300.0, Z / 300.0, 1.0, seed + 4241, 3)
        g = (g - g.min()) / max(g.max() - g.min(), 1e-9)
        h = (1.0 - mix) * h + mix * g
    lo, hi = h.min(), h.max()
    h = (h - lo) / max(hi - lo, 1e-9) * relief + base
    if levels:
        step = relief / float(levels - 1)
        h = np.round((h - base) / step) * step + base
    return h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, required=True, help="crest azimuth in degrees")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam-along", type=float, default=220.0)
    ap.add_argument("--lam-cross", type=float, default=55.0)
    ap.add_argument("--octaves", type=int, default=4)
    ap.add_argument("--relief", type=float, default=240.0)
    ap.add_argument("--levels", type=int, default=0, help="0 = continuous, N = quantise to N block heights")
    ap.add_argument("--mix", type=float, default=0.15, help="share of isotropic relief mixed in")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    h = ridge_field(args.size, args.theta, args.seed, args.lam_along, args.lam_cross,
                    args.octaves, args.relief, args.levels, mix=args.mix)
    print(f"theta {args.theta:5.1f}  size {args.size}  relief {np.ptp(h):.1f}  "
          f"range {h.min():.1f}..{h.max():.1f}  levels {args.levels or 'continuous'}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, h.astype(np.float32))
        print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
