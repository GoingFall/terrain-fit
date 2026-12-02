#!/usr/bin/env python3
"""Micro-benchmark for the Day 3 model shapes: what a step actually costs on this GPU.

Written because a hand estimate (batch 32, 128x128, ~1.18M params) claimed 2.4 ms/step for a
coordinate MLP and 7.7 ms/step for a CNN. Those numbers imply 390 TFLOP/s for the CNN, which no
8 GB laptop GPU can deliver, so the estimate is checked against wall-clock with a synchronised
timer.

Two facts this script exists to make explicit:

1. A coordinate MLP cannot be supervised on all 16384 pixels of a 128x128 window in one step.
   32x16384x720 activations are 1.5 GB per layer; the measured peak is 10.9 GB on an 8.5 GB card,
   which forces host spilling. Real training samples a few hundred pixels per window instead --
   which is exactly why the MLP and CNN step costs are not comparable unless the supervision
   density is equalised.
2. A 128x128 CNN with ~1M parameters costs ~3 TFLOP per step, not 0.04 TFLOP.

Usage:
  python bench_models.py                 # default shapes
  python bench_models.py --points 256 1024 --channels 64 104
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn


class CoordMLP(nn.Module):
    """Fourier features (128 dims) -> three 720-wide blocks -> scalar height."""

    def __init__(self, in_dim: int = 128, width: int = 720):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(self, c):
        return self.net(c)


class WindowCNN(nn.Module):
    """Six 3x3 convolutions (last two doubled) -> per-pixel height."""

    def __init__(self, channels: int = 104):
        super().__init__()
        layers, c = [], 2
        for oc in [channels] * 4 + [channels * 2] * 2:
            layers += [nn.Conv2d(c, oc, 3, padding=1), nn.GELU()]
            c = oc
        layers += [nn.Conv2d(c, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def bench(model, x, y, label: str, steps: int, warm: int, device) -> float:
    m = model.to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for i in range(warm + steps):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad()
        ((m(x) - y) ** 2).mean().backward()
        opt.step()
    torch.cuda.synchronize()
    ms = (time.time() - t0) / steps * 1000
    n = sum(p.numel() for p in m.parameters())
    print(f"{label:<34} {ms:8.2f} ms/step   params {n / 1e6:.2f}M")
    return ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--channels", type=int, nargs="+", default=[104])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warm", type=int, default=6)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}  {props.total_memory / 1e9:.1f} GB  sm_{props.major}{props.minor}")

    for pts in args.points:
        x = torch.randn(args.batch, pts, 128, device=device)
        y = torch.randn(args.batch, pts, 1, device=device)
        bench(CoordMLP(), x, y, f"MLP  {args.batch}x{pts} points", args.steps, args.warm, device)

    for ch in args.channels:
        x = torch.randn(args.batch, 2, 128, 128, device=device)
        y = torch.randn(args.batch, 1, 128, 128, device=device)
        bench(WindowCNN(ch), x, y, f"CNN  {args.batch}x2x128x128 ch{ch}", args.steps, args.warm, device)

    print(f"peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
