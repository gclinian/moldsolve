"""Numbering of the cells of a voxel part.

Only cells of the part and a thin layer next to it get a number, in the order of the box (z runs fastest). Number 0 stands for "outside";
every field is zero there. A cell owns its faces and edges on the low side, so every field is one array over the numbered cells:

    u[c], v[c], w[c]        velocity on the low x, y, z face of c
    edge xy, xz, yz of c    the edge of c parallel to z, y, x at its low corner

The extra layer (`kind` WALL or SYMMETRY) holds those edges on the mould wall that no cell of the part owns.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

CAVITY, WALL, SYMMETRY = 1, 2, 3


class Numbering(NamedTuple):
    shape: tuple            # of the box
    n: int                  # numbers in use, with 0
    cell: np.ndarray        # (n, 3) int32, position in the box; the extra layer may lie at -1 or just past the end
    kind: np.ndarray        # (n,) uint8
    factor: np.ndarray      # (n, 3) float32, for the edges xy, xz, yz: (true gradient / raw difference)^2, see edge_factors
    near: np.ndarray        # (6, n) int32, neighbours xm, xp, ym, yp, zm, zp
    walls: np.ndarray       # (n,) uint8: bit 2 ax + side is set if that face of a cell of the part is on the mould
    index: np.ndarray       # number of every cell of the box, 0 if it is not in the part

    def pack(self, a, fill=0.0):
        """Values of the cells of the part, from an array over the box."""
        out = np.full((self.n, *np.shape(a)[3:]), fill, np.asarray(a).dtype)
        m = self.index > 0
        out[self.index[m]] = np.asarray(a)[m]
        return out

    def unpack(self, a, fill=0.0):
        """Array over the box from values per number."""
        a = np.asarray(a)
        out = np.full((*self.shape, *a.shape[1:]), fill, a.dtype)
        m = self.index > 0
        out[m] = a[self.index[m]]
        return out


def _shift(a, d):
    """a at the cell one step away along each axis, False or 0 outside. d: -1, 0, 1 per axis (the value comes from there)."""
    out = np.zeros_like(a)
    to, src = [], []
    for s in d:
        to.append(slice(1, None) if s < 0 else slice(None, -1) if s > 0 else slice(None))
        src.append(slice(None, -1) if s < 0 else slice(1, None) if s > 0 else slice(None))
    out[tuple(to)] = a[tuple(src)]
    return out


def edge_factors(p, sym):
    """On a wall the velocity vanishes half a cell away: factor 2^2. At an inner corner 2. On a symmetry plane there is no shear: 0. p: the padded part."""
    out = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        da, db = [tuple(-1 if i == x else 0 for i in range(3)) for x in (a, b)]
        q = p.astype(np.int8)
        q = q + _shift(q, da)
        q = q + _shift(q, db)
        w = np.where(q == 4, 1, np.where(q == 3, 2, 4)).astype(np.float32)
        for ax in (a, b):
            for side, end in ((2 * ax, 1), (2 * ax + 1, -1)):
                if sym[side]:
                    w[(slice(None),) * ax + (end,)] = 0.0
        out.append(w)
    return out


def number(part, sym=(False,) * 6) -> Numbering:
    part = np.asarray(part, bool)
    p = np.pad(part, 1)
    near = np.zeros_like(p)
    for d in ((-1, 0, 0), (0, -1, 0), (0, 0, -1), (-1, -1, 0), (-1, 0, -1), (0, -1, -1)):
        near |= _shift(p, d)
    used = p | near
    idx = np.zeros(p.shape, np.int32)
    n = int(used.sum()) + 1
    idx[used] = np.arange(1, n, dtype=np.int32)
    at = np.argwhere(used).astype(np.int32)
    flat = np.flatnonzero(used.ravel())
    stride = (p.shape[1] * p.shape[2], p.shape[2], 1)
    nb = np.zeros((6, n), np.int32)
    flat_idx, size = idx.ravel(), idx.size
    for ax in range(3):
        for side, s in enumerate((-stride[ax], stride[ax])):
            ok = at[:, ax] > 0 if side == 0 else at[:, ax] < p.shape[ax] - 1
            nb[2 * ax + side, 1:] = np.where(ok, flat_idx[np.clip(flat + s, 0, size - 1)], 0)
    bits = np.zeros(p.shape, np.uint8)
    for ax in range(3):
        for side in range(2):
            d = tuple((-1, 1)[side] if i == ax else 0 for i in range(3))
            w = p & ~_shift(p, d)
            if sym[2 * ax + side]:
                w[(slice(None),) * ax + ((1, -2)[side],)] = False
            bits |= (w << (2 * ax + side)).astype(np.uint8)
    walls = np.zeros(n, np.uint8)
    walls[1:] = bits[used]
    kind = np.zeros(n, np.uint8)
    inside = p[used]
    beyond = np.zeros(len(at), bool)
    for ax in range(3):
        beyond |= (sym[2 * ax] & (at[:, ax] == 0)) | (sym[2 * ax + 1] & (at[:, ax] == p.shape[ax] - 1))
    kind[1:] = np.where(inside, CAVITY, np.where(beyond, SYMMETRY, WALL))
    factor = np.zeros((n, 3), np.float32)
    for i, w in enumerate(edge_factors(p, sym)):
        factor[1:, i] = w[used]
    cell = np.vstack([np.full((1, 3), -9, np.int32), at - 1])
    index = np.where(part, idx[1:-1, 1:-1, 1:-1], 0)
    return Numbering(part.shape, n, cell, kind, factor, nb, walls, index)


class Coarse(NamedTuple):
    """One step of coarsening: cells of the next level, each made of up to 8 cells of this one."""

    n: int
    child: np.ndarray       # (8, n) int32, 0 where there is none. Bit 0, 1, 2 of the position: upper half along x, y, z
    parent: np.ndarray      # (n_fine,) int32
    near: np.ndarray        # (6, n)
    axes: tuple             # which axes were halved
    at: np.ndarray          # (n, 3)


def coarsen(at, inside, axes) -> Coarse:
    """at: positions of the cells (n, 3) with at[0] unused; inside: which of them take part; axes: directions to halve."""
    half = np.array([2 if a in axes else 1 for a in range(3)])
    use = np.flatnonzero(inside)
    c = at[use] // half
    dims = c.max(0) + 1
    key = (c[:, 0].astype(np.int64) * dims[1] + c[:, 1]) * dims[2] + c[:, 2]
    if dims.astype(np.int64).prod() < 4e8:                  # a table is much faster than sorting
        seen = np.zeros(int(dims.astype(np.int64).prod()), bool)
        seen[key] = True
        keys = np.flatnonzero(seen)
        table = np.zeros(len(seen), np.int32)
        table[keys] = np.arange(1, len(keys) + 1, dtype=np.int32)
        find = lambda k: table[k]
    else:
        keys = np.unique(key)
        find = lambda k: np.where((i := np.minimum(np.searchsorted(keys, k), len(keys) - 1)) * 0 + keys[i] == k, i + 1, 0).astype(np.int32)
    n = len(keys) + 1
    parent = np.zeros(len(at), np.int32)
    parent[use] = find(key)
    low = at[use] - c * half
    slot = low[:, 0] + 2 * low[:, 1] + 4 * low[:, 2]
    child = np.zeros((8, n), np.int32)
    child[slot, parent[use]] = use
    pos = np.stack([keys // (dims[1] * dims[2]), keys // dims[2] % dims[1], keys % dims[2]], 1)
    near = np.zeros((6, n), np.int32)
    for ax in range(3):
        step = int(np.prod(dims[ax + 1:], dtype=np.int64))
        for side, s in enumerate((-1, 1)):
            ok = (pos[:, ax] + s >= 0) & (pos[:, ax] + s < dims[ax])
            near[2 * ax + side, 1:][ok] = find(keys[ok] + s * step)
    return Coarse(n, child, parent, near, tuple(axes), np.vstack([np.full((1, 3), -9), pos]).astype(np.int32))


def levels(num: Numbering, h, smallest=200) -> list[Coarse]:
    """Coarse levels down to about `smallest` cells. Directions with the finest spacing are halved first."""
    at, inside, h, out = num.cell, num.kind == CAVITY, list(h), []
    while int(inside.sum()) > smallest:
        ext = np.ptp(at[inside], axis=0) + 1
        can = [a for a in range(3) if ext[a] > 1]
        if not can:
            break
        hmin = min(h[a] for a in can)
        axes = tuple(a for a in can if h[a] < 1.6 * hmin)
        c = coarsen(at - np.minimum(at[inside].min(0), 0), inside, axes)
        out.append(c)
        for a in axes:
            h[a] *= 2
        at, inside = c.at, np.arange(c.n) > 0
    return out
