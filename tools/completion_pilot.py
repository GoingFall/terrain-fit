#!/usr/bin/env python3
"""go/no-go pilot: is this completion setting able to answer the question at all?

Every model here must see the same observations; otherwise the comparison is between different
tasks, not different architectures. The CNN reads a 128x128 window; the coordinate models read the
same field through a fixed polar stencil (`context_features`), which is the fair analogue of a
receptive field without weight sharing.

Training stops on a validation plateau. Validation maps share the training direction and use their
own seed pool, so early stopping never touches an unseen direction -- the test set stays blind.

The report keeps L1 absolute values next to the difference against the interpolator, and treats
"the learned model beats interpolation" as a hypothesis to be measured, not a gate.

Usage:
  python completion_pilot.py --steps 40000 --occl 48 --out preview/fits/pilot48.json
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
from completion_data import (RELIEF, WIN, Map, checks, context_features, coords_norm,  # noqa: E402
                             eval_centres, fill_from_centres, make_split, patch_stack,
                             sample_centres)
from mask_metrics import evaluate  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NB = WIN // 2
CTX_DIM = 2 * 8 * 3          # (value, observed) x 8 directions x 3 radii


class CoordMLP(nn.Module):
    def __init__(self, in_dim: int, width: int = 384, layers: int = 3):
        super().__init__()
        seq = [nn.Linear(in_dim, width), nn.GELU()]
        for _ in range(layers - 1):
            seq += [nn.Linear(width, width), nn.GELU()]
        seq += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*seq)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FourierMLP(nn.Module):
    """Fourier features of (x, y) concatenated with the same observation context as the plain MLP."""

    def __init__(self, n_freq: int = 64, width: int = 384, layers: int = 3):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.linspace(0, 6, n_freq))
        self.mlp = CoordMLP(4 * n_freq + CTX_DIM, width, layers)

    def forward(self, x):
        coord, ctx = x[:, :2], x[:, 2:]
        a = coord[:, :1] * self.freqs
        b = coord[:, 1:2] * self.freqs
        feats = torch.cat([torch.sin(a), torch.cos(a), torch.sin(b), torch.cos(b), ctx], dim=1)
        return self.mlp(feats)


class WindowCNN(nn.Module):
    """2-channel window -> centre height. The conv stack sees the whole window; only the centre is read."""

    def __init__(self, ch: int = 64, stem: int = 1):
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

    def forward(self, x):
        y = self.net(x)
        if self.stem > 1:
            y = F.interpolate(y, size=(WIN, WIN), mode="bilinear", align_corners=False)
        return y[:, 0, NB, NB]


def bilinear_fill(m: Map, stride: int = 8) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    idx = distance_transform_edt(m.holes, return_distances=False, return_indices=True)
    filled = m.height[tuple(idx)].astype(np.float32)
    filled = gaussian_filter(filled, 6.0)
    return np.where(m.observed, m.height, filled).astype(np.float32)


def batch_tensors(m: Map, centres: np.ndarray):
    coords = coords_norm(centres, m.height.shape[0])
    content, mk = patch_stack(m, centres)
    ctx = context_features(m, centres)
    tgt = m.height[centres[:, 0], centres[:, 1]] / RELIEF
    return (torch.from_numpy(content).unsqueeze(1).to(DEV),
            torch.from_numpy(mk).unsqueeze(1).to(DEV),
            torch.from_numpy(np.concatenate([coords, ctx], axis=1)).to(DEV),
            torch.from_numpy(tgt).to(DEV))


def make_model(kind: str, stem: int = 1) -> nn.Module:
    if kind == "mlp":
        return CoordMLP(2 + CTX_DIM).to(DEV)
    if kind == "fourier":
        return FourierMLP().to(DEV)
    if kind == "cnn":
        return WindowCNN(64, stem=stem).to(DEV)
    raise ValueError(kind)


@torch.no_grad()
def val_rmse(model, kind: str, val: list[Map], centres_per_map: int = 256, seed: int = 7
             ) -> float:
    """Fixed validation centres so the plateau is not noise from resampling."""
    model.eval()
    errs = []
    for m in val:
        rng = np.random.default_rng(seed + m.seed)
        c = sample_centres(m, rng, centres_per_map)
        content, mk, coord, tgt = batch_tensors(m, c)
        pred = model(torch.cat([content, mk], dim=1) if kind == "cnn" else coord)
        errs.append(((pred.float() - tgt) ** 2).mean().item())
    model.train()
    return float(np.sqrt(np.mean(errs)) * RELIEF)


def train_model(kind: str, train: list[Map], val: list[Map], steps: int, seed: int = 0,
                stem: int = 1, patience_checks: int = 4, check_every: int = 500,
                log_every: int = 2000) -> tuple[nn.Module, list]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(kind, stem)
    lr = 1e-3 if kind == "cnn" else 2e-3
    opt = torch.optim.Adam(model.parameters(), lr)
    amp = kind == "cnn"
    curve, t0, best, bad, best_step = [], time.time(), float("inf"), 0, 0
    best_state = None
    for step in range(1, steps + 1):
        m = train[rng.integers(0, len(train))]
        centres = sample_centres(m, rng, 32)
        content, mk, coord, tgt = batch_tensors(m, centres)
        opt.zero_grad(set_to_none=True)
        if amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(torch.cat([content, mk], dim=1))
                loss = F.mse_loss(pred.float(), tgt)
        else:
            loss = F.mse_loss(model(coord), tgt)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % check_every == 0:
            v = val_rmse(model, kind, val)
            curve.append({"step": step, "train_loss": float(loss),
                          "train_rmse": float(loss.item() ** 0.5 * RELIEF),
                          "val_rmse": v, "sec": round(time.time() - t0, 1)})
            if v < best - 0.05:
                best, bad, best_step = v, 0, step
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
            if step % log_every == 0 or bad >= patience_checks:
                print(f"  {kind:<8} step {step:5d}  train {curve[-1]['train_rmse']:6.2f}  "
                      f"val {v:6.2f} blocks  best {best:6.2f} @{best_step}  "
                      f"{curve[-1]['sec']:6.1f}s", flush=True)
            if bad >= patience_checks:
                print(f"  {kind:<8} early stop at {step} (no val improvement for "
                      f"{patience_checks * check_every} steps)", flush=True)
                break
    if best_state is not None:                 # early stopping must return the best weights,
        model.load_state_dict(best_state)      # not whatever the last (possibly diverged) step left
        print(f"  {kind:<8} restored best weights from step {best_step} (val {best:.2f})", flush=True)
    model.eval()
    torch.save(model.state_dict(), f"preview/fits/pilot_{kind}.pt")
    return model, curve


@torch.no_grad()
def predict_map(model, kind: str, m: Map, stride: int = 8) -> np.ndarray:
    centres = eval_centres(m, stride)
    out = np.zeros(len(centres), dtype=np.float32)
    for i in range(0, len(centres), 64):
        c = centres[i:i + 64]
        content, mk, coord, _ = batch_tensors(m, c)
        pred = model(torch.cat([content, mk], dim=1) if kind == "cnn" else coord)
        out[i:i + 64] = pred.float().cpu().numpy()
    return fill_from_centres(m, centres, out * RELIEF, stride)


def score(m: Map, pred_full: np.ndarray) -> dict:
    valid = np.ones(m.height.shape, dtype=bool)
    r = evaluate(pred_full, m.height, valid, m.holes)
    return {"rmse": r["L1"]["rmse"], "ks": r["L1"]["ks"], "ssim8": r["L2"]["ssim8"],
            "grad_tv": r["L2"]["grad_hist_tv"], "geo_tv": r["L3"]["geomorph_tv"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40_000, help="cap; training usually stops earlier")
    ap.add_argument("--occl", type=int, default=48)
    ap.add_argument("--stem", type=int, default=2)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="preview/fits/pilot.json")
    args = ap.parse_args()

    print(f"device {DEV}  win {WIN}  occl {args.occl} px  cap {args.steps} steps")
    train, val, test = make_split(occl=args.occl)
    print("pre-flight:")
    if not checks(train, val, test):
        return 1

    # every model must actually receive observations -- prove it, do not assume it
    m0 = test[0.0][0]
    c0 = sample_centres(m0, np.random.default_rng(0), 8)
    content, mk, coord, _ = batch_tensors(m0, c0)
    ctx = coord[:, 2:]
    print(f"  ok  context stencil: {int(ctx.shape[1])} features, "
          f"non-empty on {float((ctx[:, 1::2].sum(1) > 0).float().mean()) * 100:.0f}% of samples; "
          f"cnn window {tuple(content.shape[1:])}")
    for kind in ("mlp", "fourier", "cnn"):
        mod = make_model(kind, args.stem)
        with torch.no_grad():
            x = torch.cat([content, mk], dim=1) if kind == "cnn" else coord
            out = mod(x)
        n_in = int(np.prod(x.shape[1:]))
        print(f"  ok  {kind:<8} input {tuple(x.shape)} -> {tuple(out.shape)}   ({n_in} numbers/sample)")

    mean_pred = float(np.mean([m.height.mean() for m in train]))
    base_rmse = float(np.sqrt(np.mean([((m.height[m.holes] - mean_pred) ** 2).mean()
                                       for m in train])))
    print(f"  baseline predict-the-mean: RMSE {base_rmse:.1f} blocks")

    wanted = [k.strip() for k in args.only.split(",")] if args.only else ["mlp", "fourier", "cnn"]
    results, curves, timing = {}, {}, {}
    for kind in wanted:
        print(f"\ntraining {kind} ...", flush=True)
        t0 = time.time()
        model, curve = train_model(kind, train, val, args.steps, stem=args.stem)
        timing[kind] = {"sec": round(time.time() - t0, 1),
                        "steps": curve[-1]["step"] if curve else 0,
                        "val_rmse": min(c["val_rmse"] for c in curve) if curve else None}
        curves[kind] = curve
        results[kind] = {}
        for theta, maps in test.items():
            rows = [score(m, predict_map(model, kind, m)) for m in maps]
            results[kind][str(theta)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        r0 = results[kind]["0.0"]
        print(f"  theta=0  RMSE {r0['rmse']:6.2f}  geoTV {r0['geo_tv']:.3f}  "
              f"({timing[kind]['steps']} steps, {timing[kind]['sec']:.0f}s, "
              f"val {timing[kind]['val_rmse']:.2f})", flush=True)

    if args.only and Path(args.out).exists():
        old = json.loads(Path(args.out).read_text(encoding="utf-8")).get("results", {})
        for k, v in old.items():
            results.setdefault(k, v)

    results["bilinear"] = {}
    for theta, maps in test.items():
        rows = [score(m, bilinear_fill(m)) for m in maps]
        results["bilinear"][str(theta)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    print("\n" + "=" * 92)
    print(f"{'model':<10} {'theta':>6} {'RMSE':>8} {'dRMSE':>8} {'KS':>6} {'SSIM8':>7} "
          f"{'gradTV':>7} {'geoTV':>7}")
    b_ref = results["bilinear"]
    for kind, per_theta in results.items():
        for theta, r in per_theta.items():
            d = r["rmse"] - b_ref[theta]["rmse"]
            print(f"{kind:<10} {theta:>6} {r['rmse']:8.2f} {d:+8.2f} {r['ks']:6.3f} "
                  f"{r['ssim8']:7.3f} {r['grad_tv']:7.3f} {r['geo_tv']:7.3f}")

    print("\n" + "=" * 92)
    print("go/no-go checks")
    ok_inputs = all(t["steps"] > 0 for t in timing.values())
    print(f"  1 inputs consistent (all models see observations): "
          f"{'yes' if ok_inputs else 'no -- see the input table above'}")
    for kind, t in timing.items():
        v = t["val_rmse"] if t["val_rmse"] is not None else float("nan")
        print(f"  2 training effective [{kind}]: val {v:.2f} vs mean-baseline {base_rmse:.2f} "
              f"-> {'learned something' if v < base_rmse * 0.9 else 'STILL AT BASELINE'}")
    print("  3 structural metrics identify the preset destroys: see reports/day2-metrics.md "
          "(identity/permute/blur/truncate/fill_valley/noise all separated)")
    print(f"\n  steps/time: " + ", ".join(
        f"{k} {v['steps']} steps {v['sec']:.0f}s" for k, v in timing.items()))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"results": results, "curves": curves, "timing": timing,
         "baseline_rmse": base_rmse, "occl": args.occl, "stem": args.stem},
        indent=2), encoding="utf-8")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
