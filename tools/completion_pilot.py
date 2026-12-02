#!/usr/bin/env python3
"""go/no-go pilot: can this setting even produce a meaningful answer?

One training run per model, on maps of a single direction (theta=0), then evaluated on theta =
0/30/45/60 *without* retraining. The point is not to win the main table; it is to find out whether
the pipeline is sound and whether the metrics separate "heights look right" from "structure is right"
before spending the seed matrix on it.

Decision rules, printed at the end:
  * train fit    -- RMSE on the training direction must beat the predict-the-mean baseline by a clear
                    margin, otherwise the model cannot even memorise the data and the setup is wrong
  * leakage      -- train and test maps come from disjoint seed pools (checked, not assumed)
  * observation  -- every model sees the same observable pixels on a given map
  * scoring      -- L1 is computed on missing pixels only
  * separation   -- the metric suite must rank the four models differently at theta=0, and degrade
                    monotonically as the test direction moves away from the training direction

Usage:
  python completion_pilot.py --steps 10000 --out preview/fits/pilot.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from completion_data import (RELIEF, WIN, Map, checks, coords_norm, eval_centres,  # noqa: E402
                             fill_from_centres, make_split, patch_stack, sample_centres)
from mask_metrics import evaluate  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NB = WIN // 2


# --------------------------------------------------------------------- models


class CoordMLP(nn.Module):
    def __init__(self, in_dim=2, width=384, layers=3):
        super().__init__()
        seq = [nn.Linear(in_dim, width), nn.GELU()]
        for _ in range(layers - 1):
            seq += [nn.Linear(width, width), nn.GELU()]
        seq += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*seq)

    def forward(self, c):
        return self.net(c).squeeze(-1)


class FourierMLP(CoordMLP):
    def __init__(self, n_freq=64, width=384, layers=3):
        super().__init__(in_dim=2 * n_freq, width=width, layers=layers)
        self.register_buffer("freqs", 2.0 ** torch.linspace(0, 6, n_freq))

    def forward(self, c):
        a = c[:, :1] * self.freqs                      # (n, F)
        b = c[:, 1:2] * self.freqs
        feats = torch.cat([torch.sin(a), torch.cos(a), torch.sin(b), torch.cos(b)], dim=1)
        feats = feats[:, : self.net[0].in_features]
        if feats.shape[1] < self.net[0].in_features:   # pad if the feature budget is short
            pad = torch.zeros(feats.shape[0], self.net[0].in_features - feats.shape[1], device=c.device)
            feats = torch.cat([feats, pad], dim=1)
        return self.net(feats).squeeze(-1)


class WindowCNN(nn.Module):
    """2-channel window -> centre height. The conv stack sees the whole window; only the centre is read."""

    def __init__(self, ch=64, stem=1):
        super().__init__()
        layers, c = [], 2
        if stem > 1:
            layers += [nn.Conv2d(2, ch, 3, stride=stem, padding=1), nn.GELU()]
            c, n_after = ch, 3
        else:
            n_after = 4
        for oc in [ch] * n_after + [ch * 2] * 2:
            layers += [nn.Conv2d(c, oc, 3, padding=1), nn.GELU()]
            c = oc
        layers += [nn.Conv2d(c, 1, 1)]
        self.net = nn.Sequential(*layers)
        self.stem = stem

    def forward(self, wing):
        y = self.net(wing)
        if self.stem > 1:
            y = F.interpolate(y, size=(WIN, WIN), mode="bilinear", align_corners=False)
        return y[:, 0, NB, NB]


def bilinear_fill(m: Map, stride: int = 8) -> np.ndarray:
    """Model-free baseline: nearest observed value propagated into the holes, then smoothed."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    idx = distance_transform_edt(m.holes, return_distances=False, return_indices=True)
    filled = m.height[tuple(idx)].astype(np.float32)
    filled = gaussian_filter(filled, 6.0)
    return np.where(m.observed, m.height, filled).astype(np.float32)


# ------------------------------------------------------------------- training


def batch_tensors(m: Map, centres: np.ndarray):
    coords = coords_norm(centres, m.height.shape[0])
    content, mk = patch_stack(m, centres)
    tgt = m.height[centres[:, 0], centres[:, 1]] / RELIEF
    return (torch.from_numpy(content).unsqueeze(1).to(DEV),
            torch.from_numpy(mk).unsqueeze(1).to(DEV),
            torch.from_numpy(coords).to(DEV),
            torch.from_numpy(tgt).to(DEV))


def train_model(kind: str, train: list[Map], steps: int, seed: int = 0, stem: int = 1,
                ckpt_every: int = 2000, log_every: int = 500) -> tuple[nn.Module, list]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if kind == "mlp":
        model = CoordMLP().to(DEV)
    elif kind == "fourier":
        model = FourierMLP().to(DEV)
    elif kind == "cnn":
        model = WindowCNN(64, stem=stem).to(DEV)
    else:
        raise ValueError(kind)
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    rng = np.random.default_rng(seed)
    curve, t0 = [], time.time()
    amp = kind == "cnn"
    for step in range(1, steps + 1):
        m = train[rng.integers(0, len(train))]
        centres = sample_centres(m, rng, 32)
        content, mk, coords, tgt = batch_tensors(m, centres)
        opt.zero_grad(set_to_none=True)
        if amp:
            # bfloat16, not float16: same speed on sm_120 but fp32 range, so no loss-scaling dance
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(torch.cat([content, mk], dim=1))
                loss = F.mse_loss(pred.float(), tgt)
        else:
            pred = model(coords)
            loss = F.mse_loss(pred, tgt)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            print(f"  {kind} step {step}: non-finite loss, step skipped", flush=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0:
            curve.append({"step": step, "loss": float(loss), "rmse_blocks": float(loss ** 0.5 * RELIEF),
                          "sec": round(time.time() - t0, 1)})
            if step % ckpt_every == 0 or step == steps:
                c = curve[-1]
                print(f"  {kind:<8} step {step:5d}  loss {c['loss']:.5f}  "
                      f"rmse {c['rmse_blocks']:6.2f} blocks  {c['sec']:6.1f}s", flush=True)
    model.eval()
    torch.save(model.state_dict(), f"preview/fits/pilot_{kind}.pt")
    return model, curve


@torch.no_grad()
def predict_map(model, kind: str, m: Map, stride: int = 8) -> np.ndarray:
    centres = eval_centres(m, stride)
    out = np.zeros(len(centres), dtype=np.float32)
    for i in range(0, len(centres), 64):
        c = centres[i:i + 64]
        content, mk, coords, _ = batch_tensors(m, c)
        if kind == "cnn":
            pred = model(torch.cat([content, mk], dim=1))
        else:
            pred = model(coords)
        out[i:i + 64] = pred.float().cpu().numpy()
    return fill_from_centres(m, centres, out * RELIEF, stride)


def score(m: Map, pred_full: np.ndarray) -> dict:
    valid = np.ones(m.height.shape, dtype=bool)
    metrics = evaluate(pred_full, m.height, valid, m.holes)
    return {
        "rmse_holes": metrics["L1"]["rmse"],
        "ks_holes": metrics["L1"]["ks"],
        "ssim8_holes": metrics["L2"]["ssim8"],
        "grad_tv": metrics["L2"]["grad_hist_tv"],
        "geo_tv": metrics["L3"]["geomorph_tv"],
        "ridge_pred": metrics["L3"]["ridge_share_pred"],
        "skel_dom": metrics["L3"]["skel_dominant_share_pred"],
    }


def predict_map_load(kind: str, m: Map, stride: int = 8) -> np.ndarray:
    model = WindowCNN(64).to(DEV)
    model.load_state_dict(torch.load(f"preview/fits/pilot_{kind}.pt", map_location=DEV))
    model.eval()
    return predict_map(model, kind, m, stride)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--out", default="preview/fits/pilot.json")
    ap.add_argument("--only", default="", help="comma list of models, e.g. cnn")
    ap.add_argument("--occl", type=int, default=16, help="occlusion block size in blocks")
    ap.add_argument("--stem", type=int, default=1, help="CNN stride-2 stem factor")
    args = ap.parse_args()

    print(f"device {DEV}  win {WIN}  steps {args.steps}")
    train, test = make_split(occl=args.occl)
    print("pre-flight:")
    if not checks(train, test):
        return 1

    mean_pred = float(np.mean([m.height.mean() for m in train]))
    base_rmse = float(np.sqrt(np.mean([((m.height[m.holes] - mean_pred) ** 2).mean()
                                       for m in train])))
    print(f"  baseline predict-the-mean: RMSE {base_rmse:.1f} blocks on training maps")

    results, curves = {}, {}
    wanted = [k.strip() for k in args.only.split(",")] if args.only else ["mlp", "fourier", "cnn"]
    for kind in wanted:
        print(f"\ntraining {kind} ...", flush=True)
        model, curve = train_model(kind, train, args.steps, stem=args.stem)
        curves[kind] = curve
        results[kind] = {}
        for theta, maps in test.items():
            rows = [score(m, predict_map(model, kind, m)) for m in maps]
            results[kind][str(theta)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        r0 = results[kind]["0.0"]
        print(f"  theta=0  RMSE {r0['rmse_holes']:6.2f}  geoTV {r0['geo_tv']:.3f}  "
              f"gradTV {r0['grad_tv']:.3f}", flush=True)

    if len(wanted) == 1:                      # partial rerun: keep the other models' rows
        prev = Path(args.out)
        if prev.exists():
            old = json.loads(prev.read_text(encoding="utf-8")).get("results", {})
            for k, v in old.items():
                results.setdefault(k, v)
    results["bilinear"] = {}
    for theta, maps in test.items():
        rows = [score(m, bilinear_fill(m)) for m in maps]
        results["bilinear"][str(theta)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    print("\n" + "=" * 78)
    print(f"{'model':<10} {'theta':>6} {'RMSE':>8} {'KS':>6} {'SSIM8':>7} {'gradTV':>7} {'geoTV':>7}")
    for kind, per_theta in results.items():
        for theta, r in per_theta.items():
            print(f"{kind:<10} {theta:>6} {r['rmse_holes']:8.2f} {r['ks_holes']:6.3f} "
                  f"{r['ssim8_holes']:7.3f} {r['grad_tv']:7.3f} {r['geo_tv']:7.3f}")

    # ---- go/no-go verdict
    print("\n" + "=" * 78)
    verdict = {}
    for kind in [k for k in results if k != "bilinear"]:
        fit = results[kind]["0.0"]["rmse_holes"]
        verdict[kind] = {
            "fits_training": bool(fit < 0.6 * base_rmse),
            "rmse_theta0": fit,
            "baseline_rmse": base_rmse,
        }
    deg = {k: [results[k].get(t, {}).get("rmse_holes", float("nan"))
               for t in ("0.0", "30.0", "45.0", "60.0")] for k in results}
    monotone = {k: bool(np.all(np.isnan(v)) or all(b >= a * 0.98 for a, b in zip(v, v[1:])))
                for k, v in deg.items()}
    sep = len({round(results[k]["0.0"]["geo_tv"], 3) for k in results}) == len(results)

    blind = {"mlp", "fourier"}
    for k, v in verdict.items():
        note = "  [observation-blind by design: cannot see the mask]" if k in blind else ""
        print(f"{k:<10} fits training: {v['fits_training']}  "
              f"(RMSE {v['rmse_theta0']:.2f} vs mean-baseline {v['baseline_rmse']:.2f}){note}")
    print("bilinear  reference interpolator (no learning): "
          f"RMSE {results['bilinear']['0.0']['rmse_holes']:.2f} at theta=0")
    print(f"metric separation at theta=0 (distinct geoTV per model): {sep}")
    if "bilinear" in results:
        b0 = results["bilinear"]["0.0"]["rmse_holes"]
        print("gap to the interpolator (RMSE model - bilinear, blocks):")
        for k in deg:
            if k == "bilinear":
                continue
            g = [results[k].get(t, {}).get("rmse_holes", float("nan")) - b0
                 for t in ("0.0", "30.0", "45.0", "60.0")]
            print(f"  {k:<9} " + "  ".join(f"{v:+6.1f}" for v in g))
    print(f"degradation with direction, per model: {monotone}")
    print("train-loss curves: " + ", ".join(
        f"{k}->{curves[k][-1]['rmse_blocks']:.1f}b" for k in curves if curves[k]))

    # qualitative panel: one test map, truth vs a baseline vs the learned model
    try:
        from PIL import Image, ImageDraw
        m = test[30.0][0]
        panels = [("observed", np.where(m.observed, m.height, np.nan)), ("truth", m.height)]
        panels.append(("bilinear", bilinear_fill(m)))
        if Path("preview/fits/pilot_cnn.pt").exists():
            panels.append(("cnn", predict_map_load("cnn", m)))
        tiles = []
        for name, field in panels:
            f = np.asarray(field, dtype=np.float32)
            lo, hi = 0.0, RELIEF
            gy, gx = np.gradient(np.nan_to_num(f, nan=lo))
            s_ = np.hypot(gx, gy)
            sh = 0.45 + 0.55 * np.clip((-gx - gy) / (s_ + 1.0) * 0.8 + 0.5, 0, 1)
            t = np.clip((f - lo) / (hi - lo), 0, 1)
            img = (t * sh * 255).astype(np.uint8)
            img[~np.isfinite(f)] = 40
            tiles.append((name, Image.fromarray(img).resize((256, 256), Image.LANCZOS)))
        out = Image.new("RGB", (256 * len(tiles), 276), (16, 16, 20))
        d = ImageDraw.Draw(out)
        for i, (name, im) in enumerate(tiles):
            out.paste(im, (256 * i, 20))
            d.text((256 * i + 6, 6), name, fill=(235, 235, 235))
        out.save("preview/images/pilot_panels.png")
        print("-> preview/images/pilot_panels.png")
    except Exception as exc:                      # the panel is a nicety, never a gate
        print(f"(panel skipped: {exc})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"results": results, "curves": curves, "verdict": verdict, "monotone": monotone,
         "separation": sep}, indent=2), encoding="utf-8")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
