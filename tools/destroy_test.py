#!/usr/bin/env python3
"""Does the metric suite actually see structure? Destroy it, one way at a time.

A metric is only useful if it fails where the task fails. This script takes one real height field,
applies degradations that each remove a *different* kind of information, and prints what every layer
reports. The expected contrasts:

  permute      the height histogram is preserved exactly, all spatial structure gone
               -> KS stays 0, SSIM / grad-hist / geomorphon collapse
  blur         crests rounded off, histogram barely moves
               -> grad-hist drops first, geomorphon changes, KS nearly unchanged
  truncate     everything above p90 flattened: ridges and peaks lose their tops
               -> ridge share and skeleton connectivity collapse
  fill_valley  valleys and hollows closed up
               -> hollow / valley share collapse, ridge share barely moves
  noise        histogram same, texture destroyed, slopes inflated
               -> SSIM / grad-hist drop, geomorphon partly survives

Usage:
  python destroy_test.py --world "<save>" --region r.0.0 --out preview/images/destroy_grid.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mask_metrics import evaluate  # noqa: E402
from world_layers import collect_layers  # noqa: E402


def load_or_collect(world: Path, region: str, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    if cache.exists():
        arr = np.load(cache)
        return arr[0].astype(np.float32), arr[1].astype(bool)
    g, _w, _c, _f, _sid, _x0, _z0 = collect_layers(world, region, workers=1, fill_missing=False)
    valid = g > -63
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, np.stack([g, valid.astype(np.float32)]))
    return g.astype(np.float32), valid


def degradations(h: np.ndarray, valid: np.ndarray) -> dict:
    from scipy.ndimage import gaussian_filter, grey_closing

    rng = np.random.default_rng(7)
    x = h.copy()
    p85 = float(np.percentile(x[valid], 85))
    perm = x.copy()
    perm[valid] = rng.permutation(x[valid])
    return {
        "identity": x,
        "permute": perm.astype(np.float32),
        "blur": gaussian_filter(x, 2.0).astype(np.float32),
        "truncate": np.minimum(x, p85).astype(np.float32),
        "fill_valley": grey_closing(x, size=(21, 21)).astype(np.float32),
        "noise": (x + rng.normal(0, 2.0, x.shape)).astype(np.float32),
    }


def shade(h: np.ndarray, valid: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(gaussian_blur(h))
    s = np.hypot(gx, gy)
    light = np.clip((-gx - gy) / (s + 1.2) * 1.2, -1, 1) * 0.5 + 0.5
    img = 0.22 + 0.78 * light
    img = np.where(valid, img, 0.06)
    return img.astype(np.float32)


def gaussian_blur(h: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(h, 0.8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="G:/HMCL/.minecraft/versions/1.20.1-Liminalism/saves/静谧山谷-拉斐丽")
    ap.add_argument("--region", default="r.0.0")
    ap.add_argument("--cache", default="preview/fits/ref_r00_h.npz")
    ap.add_argument("--out", default="preview/images/destroy_grid.png")
    ap.add_argument("--json", default="preview/fits/day2_destroy.json")
    args = ap.parse_args()

    h, valid = load_or_collect(Path(args.world), args.region, Path(args.cache))
    print(f"field {h.shape}  valid {valid.mean():.0%}  relief {h[valid].min():.0f}..{h[valid].max():.0f}")

    cases = degradations(h, valid)
    rows = {}
    print(f"\n{'case':<12} {'RMSE':>7} {'KS':>6} | {'SSIM8':>6} {'gradTV':>7} | "
          f"{'geoTV':>6} {'ridge%':>7} {'peak%':>6} {'skelDom':>8} {'hollow%':>8}")
    for name, field in cases.items():
        m = evaluate(field, h, valid)
        rows[name] = m
        l1, l2, l3 = m["L1"], m["L2"], m["L3"]
        print(f"{name:<12} {l1['rmse']:7.2f} {l1['ks']:6.3f} | {l2['ssim8']:6.3f} {l2['grad_hist_tv']:7.3f} | "
              f"{l3['geomorph_tv']:6.3f} {l3['ridge_share_pred']:7.2f} {l3['peak_share_pred']:6.2f} "
              f"{l3['skel_dominant_share_pred']:8.2f} {l3['hollow_share_pred']:8.2f}")

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # picture strip: the eye should agree with the numbers
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(cases)
    fig, axes = plt.subplots(1, len(names), figsize=(2.5 * len(names), 2.9))
    for ax, name in zip(axes, names):
        ax.imshow(shade(cases[name], valid), cmap="gray", vmin=0, vmax=1)
        m = rows[name]
        ax.set_title(f"{name}\ngeoTV {m['L3']['geomorph_tv']:.2f}  KS {m['L1']['ks']:.2f}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, facecolor="#101014")
    print(f"\n-> {args.json}\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
