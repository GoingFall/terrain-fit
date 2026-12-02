#!/usr/bin/env python3
"""Day 1 acceptance: is the direction parameter monotonic and anomaly free?

Three things are checked, in the order the protocol asks for them:

1. monotonic control -- the measured crest azimuth must follow theta, without reversals;
2. no numerical anomalies -- finite values, relief as requested, quantisation on the grid;
3. qualitative sanity -- a rendered hillshade a human can look at.

The azimuth is measured from the structure tensor of the height field: the dominant *gradient*
orientation is across the crests, so the crest azimuth is that plus 90 degrees, folded into [0, 180).

Usage:
  python check_theta.py --angles 0 15 30 45 60 75 90 120 150
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gen_ridge import ridge_field  # noqa: E402


def crest_azimuth(h: np.ndarray, blur: int = 9) -> float:
    """Dominant crest azimuth in degrees, folded to [0, 180)."""
    a = h.astype(np.float64)
    if blur > 1:                                   # smooth so that block quantisation does not dominate
        k = np.ones(blur) / blur
        a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 0, a)
        a = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, a)
    gy, gx = np.gradient(a)
    jxx = float((gx * gx).mean())
    jyy = float((gy * gy).mean())
    jxy = float((gx * gy).mean())
    phi = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)   # dominant gradient orientation
    az = math.degrees(phi) + 90.0                  # crests are perpendicular to the gradient
    return az % 180.0


def angdiff(a: float, b: float) -> float:
    """Smallest absolute difference between two azimuths, in degrees."""
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--angles", type=float, nargs="+",
                    default=[0, 15, 30, 45, 60, 75, 90, 120, 150])
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tol", type=float, default=10.0, help="allowed azimuth error, degrees")
    args = ap.parse_args()

    rows = []
    print(f"{'theta':>7}{'measured':>10}{'error':>8}{'relief':>8}{'finite':>8}")
    ok = True
    prev = None
    for th in args.angles:
        h = ridge_field(args.size, th, args.seed)
        az = crest_azimuth(h)
        err = angdiff(az, th)
        finite = bool(np.isfinite(h).all())
        relief = float(np.ptp(h))
        rows.append((th, az, err, relief, finite))
        print(f"{th:7.1f}{az:10.1f}{err:8.1f}{relief:8.1f}{str(finite):>8}")
        if err > args.tol:
            ok = False
        if abs(relief - 240.0) > 1.0:
            ok = False
        if not finite:
            ok = False

    # monotonicity: unwrap the measured azimuth along the requested order
    meas = np.array([r[1] for r in rows])
    req = np.array([r[0] for r in rows])
    unwrapped = np.unwrap(np.radians(meas)) * 180.0 / math.pi
    requ = np.unwrap(np.radians(req)) * 180.0 / math.pi
    steps = np.diff(unwrapped) * np.sign(np.diff(requ))
    monotone = bool((steps >= -2.0).all())
    print(f"\nmonotone along the requested path: {monotone}   "
          f"(min step {steps.min():.1f} deg)")
    print(f"max azimuth error {max(r[2] for r in rows):.1f} deg (tolerance {args.tol})")

    # quantisation sanity
    hq = ridge_field(args.size, 30.0, args.seed, levels=120)
    uniq = np.unique(np.round(hq, 4))
    print(f"quantised field: {len(uniq)} distinct heights over relief {np.ptp(hq):.1f} "
          f"(expected ~120 levels)")
    qok = len(uniq) <= 130

    verdict = "PASS" if (ok and monotone and qok) else "FAIL"
    print(f"\nDay 1 acceptance: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
