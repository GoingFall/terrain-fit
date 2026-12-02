#!/usr/bin/env python3
"""Quick look at a generated field: hillshade plus a gradient-orientation rose.

The rose is the visual counterpart of check_theta's number: for a field with crests along theta the
gradient directions cluster around theta + 90, so the rose should show two opposite lobes there.

Usage:
  python gen_view.py --angles 0 45 90 135 --out preview/gen/day1_grid.png
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gen_ridge import ridge_field  # noqa: E402


def shade(h: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(h.astype(np.float64))
    s = np.hypot(gx, gy)
    light = np.clip((-gx - gy) / (s + 0.9) * 0.8 + 0.5, 0, 1)
    return (0.25 + 0.75 * light).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--angles", type=float, nargs="+", default=[0, 45, 90, 135])
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="preview/gen/day1_grid.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(args.angles)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6.6), gridspec_kw={"height_ratios": [2.2, 1]})
    if n == 1:
        axes = axes.reshape(2, 1)
    for i, th in enumerate(args.angles):
        h = ridge_field(args.size, th, args.seed)
        ax = axes[0, i]
        ax.imshow(shade(h), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"theta = {th:.0f} deg", fontsize=10)
        ax.axis("off")

        gy, gx = np.gradient(h.astype(np.float64))
        ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
        mag = np.hypot(gx, gy)
        keep = mag > np.percentile(mag, 60)          # only where there is a real slope
        hist, edges = np.histogram(ang[keep], bins=np.arange(0, 181, 5), weights=mag[keep])
        centres = np.radians((edges[:-1] + edges[1:]) / 2)
        axp = axes[1, i]
        axp.remove()
        axp = fig.add_subplot(2, n, n + 1 + i, projection="polar")
        axp.set_theta_zero_location("E")
        axp.set_theta_direction(1)
        axp.bar(centres, hist / max(hist.sum(), 1e-9), width=math.radians(5), color="#4a6fa5")
        axp.set_yticklabels([])
        axp.set_xticks(np.radians([0, 45, 90, 135, 180]))
        axp.tick_params(labelsize=7)
        axp.set_title("gradient orientation", fontsize=8, pad=-8)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, facecolor="#101014")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
