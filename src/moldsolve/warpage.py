"""Ejection: from the state of a packed part to its warped shape. The elastic step itself is moldsolve.core.elastic."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .fibre import matrix
from .grid import Spacing


class Warpage(NamedTuple):
    nodes: np.ndarray           # (N, 3), m
    cells: np.ndarray           # (M, 8), node numbers of each filled voxel (HEX8 order)
    displacement: np.ndarray    # (N, 3), m; rigid motion removed
    stress: np.ndarray          # (M, 3, 3), Pa, cell mean
    iterations: int
    residual: float


def voxel_mesh(part, g: Spacing):
    """HEX8 mesh of the True voxels: nodes, connectivity, and the (i, j, k) index of each cell."""
    n = np.array(part.shape) + 1
    ijk = np.argwhere(part)
    corner = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    c = ijk[:, None] + corner
    used, cells = np.unique((c[..., 0] * n[1] + c[..., 1]) * n[2] + c[..., 2], return_inverse=True)
    nodes = np.stack([used // (n[1] * n[2]), used // n[2] % n[1], used % n[2]], 1) * np.array(g[:3])
    return nodes, cells.reshape(-1, 8), ijk


def slopes(part, a, ijk, sym):
    """Change of `a` across each voxel along x, y and z, (3, M, ...), from the neighbours that belong to the part. The neighbour across a
    symmetry plane has the same value."""
    out = []
    for ax in range(3):
        cut = lambda v, lo, hi: v[tuple(slice(lo, hi) if i == ax else slice(None) for i in range(3))]
        both = cut(part, 1, None) & cut(part, None, -1)
        d = np.where(both.reshape(both.shape + (1,) * (a.ndim - 3)), np.diff(a, axis=ax), 0.0)
        pad = lambda v, lo, hi: np.pad(v, [(lo, hi) if i == ax else (0, 0) for i in range(v.ndim)])[tuple(ijk.T)]
        count = pad(both.astype(int), 1, 0) + pad(both.astype(int), 0, 1)
        count = count + (sym[2 * ax] & (ijk[:, ax] == 0)) + (sym[2 * ax + 1] & (ijk[:, ax] == part.shape[ax] - 1))
        out.append((pad(d, 1, 0) + pad(d, 0, 1)) / np.maximum(count, 1).reshape((-1,) + (1,) * (a.ndim - 3)))
    return np.stack(out)


def release(part, g: Spacing, packed, eos, glass, T_room, *, give=0.0, how="warp", **kw) -> Warpage:
    """Ejection and cooling to T_room of a part packed with a glass (pack3d.pack): one elastic step from the stress and the mass of every voxel.
    The part must be cold at ejection, because nothing relaxes any more here. Voxels keep their deviatoric stress; how much they shrink follows
    from the volume that their mass has without pressure at T_room, with the crystals they have at ejection. Displacements count from the cavity, so what the part had already come off the wall is included.
    how: "warp" solves with moldsolve.core.elastic, "jax-fem" with the same elements in JAX-FEM."""
    K, G = 1.0 / float(eos.compressibility(0.0, T_room)), sum(glass.G)
    slack = np.zeros((*part.shape, 3, 3)) if packed.slack is None else packed.slack
    gone = np.trace(slack, axis1=-2, axis2=-1)
    v = float(eos.v(0.0, T_room)) if packed.crystallised is None else np.asarray(eos.v_partly(0.0, T_room, packed.crystallised), float)
    solid_volume = packed.mass / g.vol * v / ((1.0 - packed.void) * (1.0 + give * np.maximum(packed.p, 0.0)) * (1.0 - gone))
    shrink = np.where(part, np.cbrt(np.where(part, solid_volume, 1.0)) - 1.0, 0.0)
    stress = packed.stress + (K - 2 * G / 3) * gone[..., None, None] * np.eye(3) + 2 * G * slack
    if how == "warp":
        from .core.elastic import warp as solver
    else:
        from .reference.jaxfem import warp as solver
    return solver(part, g, shrink, E=9 * K * G / (3 * K + G), nu=(3 * K - 2 * G) / (2 * (3 * K + G)), stress0=stress, **kw)


def few(a, most=4096):
    """Orientations (n, 6) put into at most `most` groups of nearly equal ones: one orientation per group, and the group of every row."""
    step = 1 / 64
    while True:
        q = np.round(a / step) * step
        q[:, 2] = 1 - q[:, 0] - q[:, 1]
        kinds, number = np.unique(q, axis=0, return_inverse=True)
        if len(kinds) <= most:
            break
        step *= 1.25
    number = number.ravel()
    mean = np.stack([np.bincount(number, a[:, i]) for i in range(6)], 1) / np.bincount(number)[:, None]
    return mean, number


def release_with_fibres(part, g: Spacing, packed, eos, mix, a, T_room, *, give=0.0, **kw) -> Warpage:
    """The same for a plastic with fibres: one elastic step with the stiffness of every voxel, from the contraction that it would have if it were free. mix: composite.Composite; a: orientation (*grid, 6).
    The solid is taken as elastic from the moment it sets, so what the mould does to it until ejection has no effect on its shape in the end. The change of volume follows from the mass of the voxel,
    as without fibres; how it divides into directions follows from stiffness and orientation."""
    from .core.elastic import warp as solver
    part = np.asarray(part, bool)
    v = float(eos.v(0.0, T_room)) if packed.crystallised is None else np.asarray(eos.v_partly(0.0, T_room, packed.crystallised), float)
    volume = packed.mass / g.vol * v / ((1.0 - packed.void) * (1.0 + give * np.maximum(packed.p, 0.0)))
    volume = 3 * (np.cbrt(np.where(part, volume, 1.0)) - 1)                 # sum of the three strains, for the same strain in each
    p = np.nan_to_num(packed.p_freeze)
    fibre = mix.alpha_fibre * (T_room - np.asarray(eos.T_solid(p), float)) + p * (1 - 2 * mix.nu_fibre) / mix.E_fibre
    kinds, number = few(np.asarray(a, float)[part])
    held, kind = np.zeros((*part.shape, 3, 3)), np.zeros(part.shape, np.int32)
    held[part], kind[part] = matrix(mix.held(kinds, volume[part], fibre[part], number)), number
    return solver(part, g, 0.0, stiffness=(mix.stiffness(kinds), kind), stress0=held, **kw)


def form_error(w, g):
    """Displacement left after the best rigid motion and uniform scaling: what a mould cut larger by one factor cannot correct.
    Nodes on a symmetry plane count for half. Returns the factor, the rest, and the weights."""
    n, free = np.ones(len(w.nodes)), []
    for ax in range(3):
        if g.sym[2 * ax]:
            n = n * np.where(w.nodes[:, ax] < 1e-3 * g[ax], 0.5, 1.0)
        else:
            free.append(ax)
    x = w.nodes - np.array([(n * w.nodes[:, i]).sum() / n.sum() if i in free else 0.0 for i in range(3)])
    modes = [x / np.abs(x).max()] + [np.eye(3)[i] * np.ones((len(x), 1)) for i in free]
    for i in free:
        for j in free:
            if i < j:                                       # rotation in the plane of two directions without symmetry
                r = np.zeros_like(x)
                r[:, i], r[:, j] = -x[:, j], x[:, i]
                modes.append(r / np.abs(x).max())
    A, sq = np.stack([m.ravel() for m in modes], 1), np.repeat(np.sqrt(n), 3)
    c = np.linalg.lstsq(A * sq[:, None], w.displacement.ravel() * sq, rcond=None)[0]
    return c[0] / np.abs(x).max(), w.displacement - (A @ c).reshape(-1, 3), n
