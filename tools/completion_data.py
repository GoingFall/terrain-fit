#!/usr/bin/env python3
"""Data for the masked height-completion pilot: independent maps, fixed observation masks.

Split discipline -- leakage is prevented at the *map* level, not the crop level. Every map is built
from its own seed, so no pixel of a test map can appear in a training sample. The observation mask
is derived from the map seed alone, so all four models see exactly the same observable pixels on a
given map; only the model differs.

Map convention: a map is (height, observed). Heights are continuous in `gen_ridge` but are quantised
to integer block levels here, because the target the metrics describe is a Minecraft surface.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from gen_ridge import ridge_field  # noqa: E402

WIN = 128
RELIEF = 240.0
LEVELS = 120


@dataclass
class Map:
    theta: float
    seed: int
    height: np.ndarray      # full truth, float32, block levels
    observed: np.ndarray    # bool, True = visible to the model
    masked: np.ndarray      # float32, heights where observed, 0 elsewhere

    @property
    def holes(self) -> np.ndarray:
        return ~self.observed


def make_map(theta: float, seed: int, size: int = 512, keep: float = 0.25,
             occl: int = 16) -> Map:
    """Contiguous occlusion: whole occl x occl blocks are kept or dropped.

    Salt-and-pepper holes would be the easy case -- any interpolator nails them and the structural
    question (does the model carry a ridge across a blind patch?) never gets asked. Blocks force it.
    """
    h = ridge_field(size, theta, seed=seed, relief=RELIEF, levels=LEVELS)
    rng = np.random.default_rng(seed ^ 0x5EED)
    nb = int(np.ceil(size / occl))
    keep_block = rng.random((nb, nb)) < keep
    observed = np.repeat(np.repeat(keep_block, occl, axis=0), occl, axis=1)[:size, :size]
    masked = np.where(observed, h, 0.0).astype(np.float32)
    return Map(theta, seed, h.astype(np.float32), observed, masked)


def make_split(train_theta: float = 0.0, test_thetas=(0.0, 30.0, 45.0, 60.0),
               n_train: int = 4, n_val: int = 2, n_test: int = 2, size: int = 512,
               keep: float = 0.25, occl: int = 16):
    """-> (train, val, {theta: [maps]}).

    The validation maps share the training direction (theta = train_theta) and use their own seed
    pool: early stopping must never look at an unseen direction, or the test set stops being one.
    """
    train = [make_map(train_theta, 10_000 + i, size, keep, occl) for i in range(n_train)]
    val = [make_map(train_theta, 15_000 + i, size, keep, occl) for i in range(n_val)]
    test = {}
    for t in test_thetas:
        base = 20_000 + int(t * 10)
        test[t] = [make_map(t, base + i, size, keep, occl) for i in range(n_test)]
    return train, val, test


def context_features(m: Map, centres: np.ndarray, radii=(12.0, 28.0, 52.0), dirs: int = 8
                     ) -> np.ndarray:
    """Observation context for coordinate models: heights sampled on a fixed polar stencil.

    Without this a coordinate MLP cannot see the mask at all, so it is not doing the completion task
    and its score says nothing about the architecture. Each sample returns (value, observed flag);
    unobserved or out-of-bounds samples are (0, 0).
    """
    size = m.height.shape[0]
    ang = np.arange(dirs) * (2 * np.pi / dirs)
    dz = np.array([r * np.sin(a) for r in radii for a in ang])
    dx = np.array([r * np.cos(a) for r in radii for a in ang])
    zs = np.rint(centres[:, :1] + dz[None, :]).astype(np.int32)
    xs = np.rint(centres[:, 1:2] + dx[None, :]).astype(np.int32)
    inside = (zs >= 0) & (zs < size) & (xs >= 0) & (xs < size)
    zc, xc = np.clip(zs, 0, size - 1), np.clip(xs, 0, size - 1)
    vals = np.where(inside, m.height[zc, xc], 0.0) / RELIEF
    seen = (inside & m.observed[zc, xc]).astype(np.float32)
    out = np.zeros((len(centres), 2 * len(dz)), dtype=np.float32)
    out[:, 0::2] = vals
    out[:, 1::2] = seen
    return out


def patch_stack(m: Map, centres: np.ndarray, win: int = WIN) -> tuple[np.ndarray, np.ndarray]:
    """-> (content, mask) of shape (n, win, win), by gathering windows around centres."""
    n = len(centres)
    out = np.zeros((n, win, win), dtype=np.float32)
    mk = np.zeros((n, win, win), dtype=np.float32)
    half = win // 2
    padded_h = np.pad(m.masked, half)
    padded_o = np.pad(m.observed, half).astype(np.float32)
    for i, (cz, cx) in enumerate(centres):
        z0, x0 = cz, cx                      # padding already accounts for the half window
        out[i] = padded_h[z0:z0 + win, x0:x0 + win]
        mk[i] = padded_o[z0:z0 + win, x0:x0 + win]
    return out, mk


def sample_centres(m: Map, rng: np.random.Generator, n: int, holes_only: bool = True) -> np.ndarray:
    """Sample query centres.

    holes_only=True is the honest default: the task is completion, so both training and validation
    look at missing pixels. Sampling everywhere would let a model score well by copying the value it
    was shown, and the validation number would then not be comparable to the hole-only test score.
    """
    size = m.height.shape[0]
    if not holes_only:
        return np.stack([rng.integers(0, size, n), rng.integers(0, size, n)], axis=1)
    hz, hx = np.nonzero(m.holes)
    idx = rng.integers(0, len(hz), n)
    return np.stack([hz[idx], hx[idx]], axis=1)


def eval_centres(m: Map, stride: int = 8) -> np.ndarray:
    size = m.height.shape[0]
    grid = np.arange(0, size, stride)
    zz, xx = np.meshgrid(grid, grid, indexing="ij")
    return np.stack([zz.ravel(), xx.ravel()], axis=1)


def coords_norm(centres: np.ndarray, size: int) -> np.ndarray:
    c = centres.astype(np.float32) / (size - 1) * 2.0 - 1.0
    return c


def fill_from_centres(m: Map, centres: np.ndarray, preds: np.ndarray, stride: int = 8) -> np.ndarray:
    """Scatter coarse predictions back to a full map (nearest, then keep observed pixels exact)."""
    size = m.height.shape[0]
    # the sampling grid has exactly ceil(size/stride) cells; padding it to size//stride+1 would
    # stretch the coarse grid by 65/64 and shift every prediction by up to one stride
    n = len(range(0, size, stride))
    g = np.full((n, n), np.nan, dtype=np.float32)
    g[centres[:, 0] // stride, centres[:, 1] // stride] = preds
    # any coarse cell the stride grid did not reach takes its nearest predicted neighbour
    if np.isnan(g).any():
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(np.isnan(g), return_distances=False, return_indices=True)
        g = g[tuple(idx)]
    # bilinear upsample of the coarse grid: nearest would hand every model the same 8-pixel stairs
    from scipy.ndimage import zoom
    full = zoom(g, (size / g.shape[0], size / g.shape[1]), order=1)
    full = full[:size, :size].astype(np.float32)
    return np.where(m.observed, m.height, full).astype(np.float32)


def checks(train, val, test, verbose: bool = True) -> bool:
    """The three pre-flight checks: no leakage, same observable pixels, holes only."""
    ok = True
    train_seeds = {m.seed for m in train} | {m.seed for m in val}
    test_seeds = {m.seed for ms in test.values() for m in ms}
    if train_seeds & test_seeds:
        print("  FAIL: train and test share a map seed", file=sys.stderr)
        ok = False
    else:
        print(f"  ok  no map-seed overlap ({len(train_seeds)} train+val, {len(test_seeds)} test)")
    val_dirs = {m.theta for m in val}
    print(f"  ok  validation directions {sorted(val_dirs)} (must be training direction only)"
          if val_dirs <= {train[0].theta} else f"  FAIL: validation sees other directions {val_dirs}")

    for t, ms in test.items():
        for m in ms:
            if not (m.observed.shape == m.height.shape and m.holes.any()):
                print(f"  FAIL: map theta={t} seed={m.seed} has no holes", file=sys.stderr)
                ok = False
            if not np.allclose(m.masked[m.observed], m.height[m.observed]):
                print(f"  FAIL: map theta={t} seed={m.seed} altered observed pixels", file=sys.stderr)
                ok = False
    print(f"  ok  observed pixels untouched, holes present "
          f"({100 * (1 - float(test[0.0][0].observed.mean())):.0f}% missing)")
    return ok
