#!/usr/bin/env python3
"""Measure what one training step costs, so the per-run budget is a measurement, not an estimate.

Two things this settles:

* Parameter count does not drive the cost at 128x128. A 188k-parameter CNN costs 95 ms/step and a
  334k one costs 111 ms/step -- 15% for 44% more parameters, because the convolutions are
  bandwidth-bound at that resolution. Cutting parameters therefore does not buy runtime; cutting
  the spatial work (a stride-2 stem) or the precision (AMP) does.
* The coordinate MLP cannot be supervised on all 16384 pixels of a window: 32x16384x720
  activations are 1.5 GB per layer and the measured peak is ~10.9 GB on an 8.5 GB card, which
  spills to host memory. Real training samples a few hundred pixels per window, which is also what
  makes its step cheap.

All timings synchronise the device before and after; an unsynchronised timer measures kernel queueing
and under-reports by one to two orders of magnitude.

Usage:
  python bench_models.py                          # sweep below, 20 steps each
  python bench_models.py --width 384 --points 256 # single config
  python bench_models.py --steps 50 --amp
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordMLP(nn.Module):
    """Fourier features (128 dims) -> `layers` wide blocks -> scalar height."""

    def __init__(self, in_dim: int = 128, width: int = 384, layers: int = 3):
        super().__init__()
        seq = [nn.Linear(in_dim, width), nn.GELU()]
        for _ in range(layers - 1):
            seq += [nn.Linear(width, width), nn.GELU()]
        seq += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*seq)

    def forward(self, c):
        return self.net(c)


class WindowCNN(nn.Module):
    """Six 3x3 convolutions, last two doubled. A stem stride > 1 downsamples then upsamples back."""

    def __init__(self, channels: int = 64, stem: int = 1):
        super().__init__()
        layers, c = [], 2
        if stem > 1:
            layers += [nn.Conv2d(2, channels, 3, stride=stem, padding=1), nn.GELU()]
            c, n_after = channels, 3
        else:
            n_after = 4
        for oc in [channels] * n_after + [channels * 2] * 2:
            layers += [nn.Conv2d(c, oc, 3, padding=1), nn.GELU()]
            c = oc
        layers += [nn.Conv2d(c, 1, 1)]
        self.net, self.stem = nn.Sequential(*layers), stem

    def forward(self, x):
        y = self.net(x)
        if self.stem > 1:
            y = F.interpolate(y, size=(128, 128), mode="bilinear", align_corners=False)
        return y


def bench(model, x, y, label: str, steps: int, warm: int, amp: bool, device) -> tuple[float, int]:
    m = model.to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)

    def step():
        opt.zero_grad(set_to_none=True)
        if amp:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = ((m(x) - y) ** 2).mean()
        else:
            loss = ((m(x) - y) ** 2).mean()
        loss.backward()
        opt.step()

    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    ms = (time.time() - t0) / steps * 1000
    n = sum(p.numel() for p in m.parameters())
    print(f"{label:<40} {ms:7.2f} ms  {n / 1e3:6.1f}k   "
          f"10k={ms * 1e4 / 60000:4.1f} min  40k={ms * 4e4 / 60000:5.1f} min", flush=True)
    return ms, n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=0, help="MLP width; 0 = sweep")
    ap.add_argument("--points", type=int, nargs="+", default=[256, 512])
    ap.add_argument("--channels", type=int, nargs="+", default=[0], help="0 = sweep")
    ap.add_argument("--stems", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--amp", action="store_true", help="also time half precision")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    device = torch.device("cuda")
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}  {p.total_memory / 1e9:.1f} GB  sm_{p.major}{p.minor}  {p.multi_processor_count} SMs")
    print(f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} "
          f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}\n")

    widths = [args.width] if args.width else [384, 512]
    for w in widths:
        for pts in args.points:
            x = torch.randn(args.batch, pts, 128, device=device)
            y = torch.randn(args.batch, pts, 1, device=device)
            bench(CoordMLP(width=w), x, y, f"MLP w{w} {pts} pts/win",
                  args.steps, args.warm, False, device)

    print()
    channels = args.channels if args.channels != [0] else [48, 64]
    for ch in channels:
        for stem in args.stems:
            x = torch.randn(args.batch, 2, 128, 128, device=device)
            y = torch.randn(args.batch, 1, 128, 128, device=device)
            tag = f"CNN ch{ch}" + (f" stem{stem}" if stem > 1 else "") + " 128^2"
            bench(WindowCNN(ch, stem), x, y, tag + " fp32", args.steps, args.warm, False, device)
            if args.amp:
                bench(WindowCNN(ch, stem), x, y, tag + " AMP", args.steps, args.warm, True, device)

    print(f"\npeak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
