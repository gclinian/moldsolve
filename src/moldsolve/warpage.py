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


def release(part, g: Spacing, packed, eos, glass, T_room, *, give=0.0, how="warp", metal=None, **kw) -> Warpage:
    """Ejection and cooling to T_room of a part packed with a glass (pack3d.pack): one elastic step from the stress and the mass of every voxel.
    The part must be cold at ejection: with packed.modulus (Packing.run with store) stress relaxes afterwards as well, otherwise nothing does. Voxels keep their deviatoric stress; how much they shrink follows
    from the volume that their mass has without pressure at T_room, with the crystals they have at ejection. Displacements count from the cavity, so what the part had already come off the wall is included.
    how: "warp" solves with moldsolve.core.elastic, "jax-fem" with the same elements in JAX-FEM. metal: insert.Metal, inserts that stay in the part and hold on to it; the answer is for the plastic only."""
    K, G = 1.0 / float(eos.compressibility(0.0, T_room)), sum(glass.G)
    if getattr(packed, "modulus", None) is not None:            # the strain comes at ejection, and its stress relaxes during storage like that from the mould. In steps of 1 %: one stiffness for many cells
        G = np.where(part, np.exp(np.round(np.log(np.maximum(packed.modulus, 1e-3 * G) / G) / 0.01) * 0.01), 1.0) * G
    slack = np.zeros((*part.shape, 3, 3)) if packed.slack is None else packed.slack
    gone = np.trace(slack, axis1=-2, axis2=-1)
    v = float(eos.v(0.0, T_room)) if packed.crystallised is None else np.asarray(eos.v_partly(0.0, T_room, packed.crystallised), float)
    solid_volume = packed.mass / g.vol * v / ((1.0 - packed.void) * (1.0 + give * np.maximum(packed.p, 0.0)) * (1.0 - gone))
    shrink = np.where(part, np.cbrt(np.where(part, solid_volume, 1.0)) - 1.0, 0.0)
    each = np.asarray(G)[..., None, None]
    stress = packed.stress + (K - 2 * each / 3) * gone[..., None, None] * np.eye(3) + 2 * each * slack
    if how == "warp":
        from .core.elastic import warp as solver
    else:
        from .reference.jaxfem import warp as solver
    E, nu = 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G))
    if metal is None:
        return solver(part, g, shrink, E=E, nu=nu, stress0=stress, **kw)
    m = metal.at
    return _plastic_of(solver(part | m, g, np.where(m, metal.strain, shrink), E=np.where(m, metal.E, E), nu=np.where(m, metal.nu, nu), stress0=np.where(m[..., None, None], 0.0, stress), **kw), part | m, part, g)


def _plastic_of(w: Warpage, whole, part, g) -> Warpage:
    """The nodes and cells of `part`, in the order of voxel_mesh(part), of a result for `whole`."""
    nodes, cells, _ = voxel_mesh(part, g)
    n = np.array(part.shape) + 1
    number = lambda x: np.ravel_multi_index(np.round(x / np.array(g[:3])).astype(int).T, n)
    of = np.full(n.prod(), -1)
    of[number(w.nodes)] = np.arange(len(w.nodes))
    return w._replace(nodes=nodes, cells=cells, displacement=w.displacement[of[number(nodes)]], stress=w.stress[part[whole]])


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


def release_with_fibres(part, g: Spacing, packed, eos, mix, a, T_room, *, give=0.0, metal=None, **kw) -> Warpage:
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
    C = mix.stiffness(kinds)
    if metal is None:
        return solver(part, g, 0.0, stiffness=(C, kind), stress0=held, **kw)
    from .core.elastic import isotropic
    m = metal.at
    kinds, number = np.unique(np.stack([metal.E[m], metal.nu[m]], 1), axis=0, return_inverse=True)
    kind[m] = len(C) + number.ravel()
    held[m] = (-metal.strain[m] * metal.E[m] / (1 - 2 * metal.nu[m]))[:, None, None] * np.eye(3)
    return _plastic_of(solver(part | m, g, 0.0, stiffness=(np.concatenate([C, isotropic(*kinds.T)]), kind), stress0=held, **kw), part | m, part, g)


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


def each_body(part, g, free, metal=None, expected=1):
    """Separate cavities of one mould give separate parts, each of which shrinks and moves by itself. free(part, metal) -> Warpage of one of them. Returns the result for all together, in the order
    of voxel_mesh(part), and as form_error the factor (mean over the volume), what is left of the displacement, and the weights. expected: how many there should be at most."""
    from scipy import ndimage
    whole = part if metal is None else part | metal.at
    label, n = ndimage.label(whole)
    if n > expected:
        raise ValueError(f"the part has {n} separate pieces after cut_off; a region of it may leave crumbs at its edge")
    if n == 1:
        w = free(part, metal)
        return w, *form_error(w, g)
    nodes, cells, _ = voxel_mesh(part, g)
    number = lambda x: np.ravel_multi_index(np.round(x / np.array(g[:3])).astype(int).T, np.array(part.shape) + 1)
    of = np.full((np.array(part.shape) + 1).prod(), -1)
    of[number(nodes)] = np.arange(len(nodes))
    u, left, weight, stress, scale, most = np.zeros((len(nodes), 3)), np.zeros((len(nodes), 3)), np.ones(len(nodes)), np.zeros((len(cells), 3, 3)), 0.0, (0, 0.0)
    for i in range(1, n + 1):
        one = part & (label == i)
        if not one.any():
            continue
        w = free(one, None if metal is None or not (metal.at & (label == i)).any() else metal._replace(at=metal.at & (label == i)))
        s, rest, k = form_error(w, g)
        at = of[number(w.nodes)]
        u[at], left[at], weight[at], stress[one[part]] = w.displacement, rest, k, w.stress
        scale, most = scale + s * one.sum() / part.sum(), (max(most[0], w.iterations), max(most[1], w.residual))
    return Warpage(nodes, cells, u, stress, *most), scale, left, weight
