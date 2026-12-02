#!/usr/bin/env python3
"""Three-layer metrics for the masked height-completion task.

Layer 1 -- value agreement: RMSE, MAE, bias, and the Kolmogorov-Smirnov distance between the two
height histograms. L1 answers "are the heights right", and its KS companion separates a pure
distribution mismatch from a pixel-wise one.

Layer 2 -- mid-scale structure: SSIM on an 8x block-mean pyramid, plus the total-variation distance
between gradient-orientation histograms (36 bins, magnitude weighted). Gradients are taken on a
lightly smoothed field so block quantisation does not dominate the histogram.

Layer 3 -- landforms: total-variation distance between geomorphon distributions, and ridge-skeleton
connectivity. Connectivity is what geomorphon percentages cannot see: a field can have the right
number of ridge cells while every ridge is a three-pixel stub.

Every function takes an optional boolean `mask`; only those pixels are scored. For the completion task
pass the hole mask to score the filled region, or its complement to score what was observed.

Usage:
  python mask_metrics.py --pred a.npy --truth b.npy
  python mask_metrics.py --self-check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from geomorphons import FORMS, geomorphons  # noqa: E402

# ---------------------------------------------------------------- layer 1: values


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between two samples (0 = identical distributions)."""
    a = np.sort(a[np.isfinite(a)])
    b = np.sort(b[np.isfinite(b)])
    if a.size == 0 or b.size == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    ca = np.searchsorted(a, grid, side="right") / a.size
    cb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.abs(ca - cb).max())


def l1_scores(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, mask: np.ndarray | None = None) -> dict:
    sel = valid & (mask if mask is not None else True)
    p = pred[sel].astype(np.float64)
    t = truth[sel].astype(np.float64)
    d = p - t
    denom = float(np.std(t)) or 1.0
    return {
        "rmse": float(np.sqrt(np.mean(d ** 2))),
        "rmse_rel": float(np.sqrt(np.mean(d ** 2)) / denom),
        "mae": float(np.mean(np.abs(d))),
        "bias": float(np.mean(d)),
        "ks": ks_distance(p, t),
        "n": int(p.size),
    }


# ------------------------------------------------------------ layer 2: mid-scale


def block_mean(a: np.ndarray, k: int) -> np.ndarray:
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def _ssim(a: np.ndarray, b: np.ndarray, win: int = 7) -> np.ndarray:
    """SSIM map with a uniform window (no scikit-image dependency)."""
    from scipy.ndimage import uniform_filter

    mu_a = uniform_filter(a, win)
    mu_b = uniform_filter(b, win)
    va = uniform_filter(a * a, win) - mu_a ** 2
    vb = uniform_filter(b * b, win) - mu_b ** 2
    cov = uniform_filter(a * b, win) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))


def ssim8(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, mask=None, k: int = 8) -> float:

    sel = valid & (mask if mask is not None else True)
    lo, hi = float(truth[sel].min()), float(truth[sel].max())
    rng = (hi - lo) or 1.0
    p = np.clip((pred - lo) / rng, 0, 1)
    t = np.clip((truth - lo) / rng, 0, 1)
    # block mean downsample; validity becomes "any valid pixel in the block"
    pb, tb = block_mean(p, k), block_mean(t, k)
    vb = block_mean(sel.astype(np.float64), k) > 0.5
    if vb.sum() < 49:
        return float("nan")
    return float(np.mean(_ssim(tb, pb)[vb]))


def grad_hist(field: np.ndarray, valid: np.ndarray, bins: int = 36, sigma: float = 1.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    f = np.where(valid, field, np.nan)
    # fill holes with the nearest valid value so the gradient does not see a cliff at the mask border
    if (~valid).any() and valid.any():
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        f = f[tuple(idx)]
    gy, gx = np.gradient(gaussian_filter(f.astype(np.float64), sigma))
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    mag = np.hypot(gx, gy)
    sel = valid & np.isfinite(ang) & (mag > 0)
    hist, _ = np.histogram(ang[sel], bins=bins, range=(0, 180), weights=mag[sel])
    total = hist.sum()
    return hist / total if total > 0 else hist


def l2_scores(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, mask=None) -> dict:
    hp = grad_hist(pred, valid)
    ht = grad_hist(truth, valid)
    tv = 0.5 * float(np.abs(hp - ht).sum())
    return {
        "ssim8": ssim8(pred, truth, valid, mask),
        "grad_hist_tv": tv,
        # concentration of the truth histogram: tells whether an agreement is easy or meaningful
        "truth_aniso": float(ht.max()),
    }


# --------------------------------------------------------------- layer 3: landforms


def ridge_skeleton(forms: np.ndarray, valid: np.ndarray) -> dict:
    """Connectivity of the ridge class: how long the ridges actually are, not just how many cells."""
    from scipy.ndimage import label

    ridge = (forms == FORMS.index("ridge")) & valid
    if not ridge.any():
        return {"skel_px": 0, "skel_per_km2": 0.0, "components": 0, "components_per_km2": 0.0,
                "dominant_share": 0.0, "mean_len": 0.0, "thinned": False}
    try:
        from skimage.morphology import skeletonize
        sk = skeletonize(ridge)
        thinned = True
    except Exception:                      # scikit-image is absent in the GPU env
        sk = ridge
        thinned = False
    lab, n = label(sk, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    area_km2 = float(valid.sum()) / 1e6          # one block is one metre
    total = float(sizes.sum())
    return {
        "skel_px": int(total),
        "skel_per_km2": float(total / area_km2) if area_km2 else 0.0,
        "components": int(n),
        "components_per_km2": float(n / area_km2) if area_km2 else 0.0,
        "dominant_share": float(sizes.max() / total) if total else 0.0,
        "mean_len": float(total / n) if n else 0.0,
        "thinned": thinned,
    }


def l3_scores(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray, mask=None,
              radius: int = 30, flat_tol: float = 2.0) -> dict:
    fp = geomorphons(pred, valid, radius, flat_tol)
    ft = geomorphons(truth, valid, radius, flat_tol)
    ok = (fp >= 0) & (ft >= 0)
    if mask is not None:
        ok &= mask
    cp = np.bincount(fp[ok], minlength=len(FORMS)).astype(float)
    ct = np.bincount(ft[ok], minlength=len(FORMS)).astype(float)
    pp = cp / max(cp.sum(), 1.0)
    pt = ct / max(ct.sum(), 1.0)
    tv = 0.5 * float(np.abs(pp - pt).sum())
    sp = ridge_skeleton(fp, valid)
    st = ridge_skeleton(ft, valid)
    return {
        "geomorph_tv": tv,
        "ridge_share_pred": float(pp[FORMS.index("ridge")] * 100),
        "ridge_share_truth": float(pt[FORMS.index("ridge")] * 100),
        "peak_share_pred": float(pp[FORMS.index("peak")] * 100),
        "peak_share_truth": float(pt[FORMS.index("peak")] * 100),
        "hollow_share_pred": float(pp[FORMS.index("hollow")] * 100),
        "hollow_share_truth": float(pt[FORMS.index("hollow")] * 100),
        "skel_per_km2_pred": sp["skel_per_km2"],
        "skel_per_km2_truth": st["skel_per_km2"],
        "skel_dominant_share_pred": sp["dominant_share"],
        "skel_dominant_share_truth": st["dominant_share"],
        "skel_components_pred": sp["components"],
        "skel_components_truth": st["components"],
        "skel_thinned": bool(sp["thinned"]),
    }


def evaluate(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray | None = None,
             mask: np.ndarray | None = None) -> dict:
    if valid is None:
        valid = np.ones(truth.shape, dtype=bool)
    return {
        "L1": l1_scores(pred, truth, valid, mask),
        "L2": l2_scores(pred, truth, valid, mask),
        "L3": l3_scores(pred, truth, valid, mask),
    }


def summary_row(metrics: dict) -> str:
    l1, l2, l3 = metrics["L1"], metrics["L2"], metrics["L3"]
    return (f"RMSE {l1['rmse']:6.2f}  KS {l1['ks']:.3f} | SSIM8 {l2['ssim8']:.3f}  "
            f"gradTV {l2['grad_hist_tv']:.3f} | geoTV {l3['geomorph_tv']:.3f}  "
            f"ridge {l3['ridge_share_pred']:5.1f}/{l3['ridge_share_truth']:5.1f}  "
            f"skel {l3['skel_dominant_share_pred']:.2f}/{l3['skel_dominant_share_truth']:.2f}")


def self_check() -> int:
    """Identity must be perfect and a permutation must keep KS while destroying structure."""
    rng = np.random.default_rng(0)
    h = np.cumsum(rng.normal(size=(256, 256)), axis=0)
    h = np.cumsum(h, axis=1)
    valid = np.ones(h.shape, dtype=bool)
    same = evaluate(h, h, valid)
    print("identity:", summary_row(same))
    perm = rng.permutation(h.ravel()).reshape(h.shape)
    diff = evaluate(perm, h, valid)
    print("permute :", summary_row(diff))
    ok = (abs(same["L1"]["rmse"]) < 1e-9 and same["L1"]["ks"] < 1e-9
          and same["L2"]["grad_hist_tv"] < 1e-9 and diff["L1"]["ks"] < 1e-9
          and diff["L3"]["geomorph_tv"] > 0.1)
    print("self-check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--truth")
    ap.add_argument("--valid", help="optional npy of a validity mask")
    ap.add_argument("--mask", help="optional npy of a region mask to score")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()

    if args.self_check:
        return self_check()
    if not args.pred or not args.truth:
        ap.error("--pred and --truth are required unless --self-check")

    pred = np.load(args.pred)
    truth = np.load(args.truth)
    valid = np.load(args.valid) if args.valid else np.ones(truth.shape, dtype=bool)
    mask = np.load(args.mask) if args.mask else None
    metrics = evaluate(pred, truth, valid, mask)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
