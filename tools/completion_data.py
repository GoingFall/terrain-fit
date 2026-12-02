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
               n_train: int = 4, n_test: int = 2, size: int = 512, keep: float = 0.25,
               occl: int = 16):
    """-> (train_maps, {theta: [maps]}) with disjoint seed pools."""
    train = [make_map(train_theta, 10_000 + i, size, keep, occl) for i in range(n_train)]
    test = {}
    for t in test_thetas:
        base = 20_000 + int(t * 10)
        test[t] = [make_map(t, base + i, size, keep, occl) for i in range(n_test)]
    return train, test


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


def sample_centres(m: Map, rng: np.random.Generator, n: int) -> np.ndarray:
    size = m.height.shape[0]
    return np.stack([rng.integers(0, size, n), rng.integers(0, size, n)], axis=1)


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
    g = np.full((size // stride + 1, size // stride + 1), np.nan, dtype=np.float32)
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


def checks(train, test, verbose: bool = True) -> bool:
    """The three pre-flight checks: no leakage, same observable pixels, holes only."""
    ok = True
    train_seeds = {m.seed for m in train}
    test_seeds = {m.seed for ms in test.values() for m in ms}
    if train_seeds & test_seeds:
        print("  FAIL: train and test share a map seed", file=sys.stderr)
        ok = False
    else:
        print(f"  ok  no map-seed overlap ({len(train_seeds)} train, {len(test_seeds)} test)")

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
