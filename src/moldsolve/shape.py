"""Geometry from STL files: closed triangle surfaces to voxels. Lengths in metres.

A cell belongs to the part if its centre lies inside the surface. The test counts the crossings of the vertical line through the centre with
their direction (winding number), so a part may consist of several closed shells that overlap.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np

from .grid import Spacing

RECORD = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])


def read_stl(path, unit: float = 1e-3) -> np.ndarray:
    """Triangles (n, 3, 3) from a binary or text STL file. unit: metres per unit of the file (STL files do not say; millimetres are usual)."""
    data = Path(path).read_bytes()
    n = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
    if len(data) == 84 + 50 * n:
        t = np.frombuffer(data, RECORD, n, 84)["corners"].astype(float)
    else:
        rows = [line.split()[1:4] for line in data.decode("ascii", "replace").splitlines() if line.strip().lower().startswith("vertex")]
        if not rows or len(rows) % 3:
            raise ValueError(f"{path}: neither a binary nor a text STL file")
        t = np.array(rows, float).reshape(-1, 3, 3)
    if not len(t) or not np.isfinite(t).all():
        raise ValueError(f"{path}: no triangles, or coordinates that are not numbers")
    return t * unit


def read_surface(path, unit: float = 1e-3) -> np.ndarray:
    """Triangles of an STL file, or of the solids in a CAD file (STEP, IGES, BREP), which has a unit of its own."""
    from .cad import SUFFIXES, read_cad
    if Path(path).suffix.lower() not in SUFFIXES:
        return read_stl(path, unit)
    if abs(unit / 1e-3 - 1) > 1e-9:
        raise ValueError(f"{path}: a CAD file knows its own unit, so leave out the unit (stl_unit_mm, --unit)")
    return read_cad(path)


def write_stl(path, triangles, unit: float = 1e-3) -> None:
    out = np.zeros(len(triangles), RECORD)
    out["corners"] = np.asarray(triangles) / unit
    Path(path).write_bytes(b"\0" * 80 + len(out).to_bytes(4, "little") + out.tobytes())


def box(lo, hi) -> np.ndarray:
    """Closed surface of a box, triangles facing outwards."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    quads = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    p = np.array([[(lo, hi)[(i >> a) & 1][a] for a in range(3)] for i in range(8)])
    return np.array([p[list(c)] for a, b, c_, d in quads for c in ((a, b, c_), (a, c_, d))])


def revolve(profile, segments: int = 96) -> np.ndarray:
    """Closed surface from a profile of (r, z) points around the z axis. It starts and ends on the axis (r = 0) and runs from bottom to top."""
    r, z = np.asarray(profile, float).T
    a = np.arange(segments + 1) % segments * 2 * np.pi / segments
    p = np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.repeat(z[:, None], segments + 1, 1)], -1)
    q = [p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]]
    t = np.concatenate([np.stack([q[0], q[1], q[2]], -2).reshape(-1, 3, 3), np.stack([q[0], q[2], q[3]], -2).reshape(-1, 3, 3)])
    return t[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 0]


def volume(triangles) -> float:
    """Enclosed volume. Overlaps of several shells count twice."""
    return float(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6)


def _side(a, b, px, py):
    """On which side of the line a-b a point lies. Both triangles at an edge get exactly the same answer, also for a point on the edge:
    the ends are put in a fixed order first, so that rounding errors agree. That keeps closed surfaces closed."""
    swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    p, q = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    return ((q[:, 0] - p[:, 0]) * (py - p[:, 1]) - (q[:, 1] - p[:, 1]) * (px - p[:, 0]) >= 0) != swap


def _crossings(t, x, y, z, chunk=2_000_000):
    """For centres x, y, z in rising order: number of surface crossings below every centre, +1 where the line enters the solid and -1 where it leaves."""
    lo, hi = t.min(1), t.max(1)
    i0, j0 = np.searchsorted(x, lo[:, 0]), np.searchsorted(y, lo[:, 1])
    i1, j1 = np.searchsorted(x, hi[:, 0], "right") - 1, np.searchsorted(y, hi[:, 1], "right") - 1
    # one cell more on every side: the exact test comes later
    i0, i1, j0, j1 = np.maximum(i0 - 1, 0), np.minimum(i1 + 1, len(x) - 1), np.maximum(j0 - 1, 0), np.minimum(j1 + 1, len(y) - 1)
    ni, nj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
    ni[(lo[:, :2] == hi[:, :2]).all(1)] = 0                     # seen from above it is a point, so no line crosses it; `_side` cannot tell
    count = np.zeros((len(x), len(y), len(z) + 1), np.int32)
    ends, start = np.cumsum(ni * nj), 0
    while start < len(t):
        stop = max(start + 1, int(np.searchsorted(ends, (ends[start - 1] if start else 0) + chunk, "right")))
        n = (ni * nj)[start:stop]
        k = np.repeat(np.arange(start, stop), n)
        local = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
        i, j = i0[k] + local // np.maximum(nj[k], 1), j0[k] + local % np.maximum(nj[k], 1)
        px, py, (a, b, c) = x[i], y[j], t[k].swapaxes(0, 1)
        s = np.stack([_side(a, b, px, py), _side(b, c, px, py), _side(c, a, px, py)])
        up, down = s.all(0), ~s.any(0)
        hit = up | down
        i, j, k, sign = i[hit], j[hit], k[hit], np.where(up[hit], -1, 1)          # outer normal upwards: the line leaves the solid
        a, u, v = t[k, 0], t[k, 1] - t[k, 0], t[k, 2] - t[k, 0]
        nz = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        nx, ny = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1], u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
        height = a[:, 2] - (nx * (x[i] - a[:, 0]) + ny * (y[j] - a[:, 1])) / np.where(nz == 0, 1.0, nz)
        height = np.clip(height, t[k, :, 2].min(1), t[k, :, 2].max(1))
        np.add.at(count, (i, j, np.searchsorted(z, height)), sign)
        start = stop
    return count


def winding(triangles, x, y, z) -> np.ndarray:
    """How many shells enclose each point of the grid x, y, z: 0 is outside, 2 or more where shells overlap."""
    step = min((float(np.diff(v).min()) for v in (x, y) if len(v) > 1), default=np.ptp(triangles[..., :2]))
    for shift in (0.0, 1e-6, -1.7e-6):                          # a line that runs along a vertical wall can be lost to rounding: move it a little
        n = _crossings(triangles, x + shift * step, y + 0.7 * shift * step, z)
        if not n.sum(-1).any():
            return np.abs(np.cumsum(n, -1)[..., :-1])
    raise ValueError(f"the surface is not closed, or its triangles do not all face outwards: {(n.sum(-1) != 0).mean():.1%} of the vertical lines enter the part without leaving it")


def shells(t) -> np.ndarray:
    """For every triangle the number of the closed surface it belongs to: triangles that share corners."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    step = 1e-6 * np.ptp(t, (0, 1)).max()
    _, i = np.unique(np.round(t.reshape(-1, 3) / step).astype(np.int64), axis=0, return_inverse=True)
    i = i.reshape(-1, 3)
    n = int(i.max()) + 1
    return connected_components(coo_matrix((np.ones(2 * len(i)), (np.concatenate([i[:, 0], i[:, 1]]), np.concatenate([i[:, 1], i[:, 2]]))), (n, n)), directed=False)[1][i[:, 0]]


def bodies(t) -> int:
    """How many separate bodies a surface describes: shells whose boxes do not touch."""
    from scipy.sparse.csgraph import connected_components
    of = np.unique(shells(t), return_inverse=True)[1].ravel()
    n = int(of.max()) + 1
    low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(low, of, t.min(1)), np.maximum.at(high, of, t.max(1))
    touch = ((low[:, None] <= high[None]) & (high[:, None] >= low[None])).all(-1)
    return int(connected_components(touch, directed=False)[0])


class Voxels(NamedTuple):
    part: np.ndarray        # bool
    g: Spacing
    origin: np.ndarray      # m, low corner of cell (0, 0, 0)
    fit: float              # volume of the voxels / volume of the surface, both for the modelled fraction; nan if shells overlap
    inserts: np.ndarray | None = None       # 0 outside of the metal inserts, i in the i-th one; none of these cells is in `part`

    def centres(self):
        return [self.origin[a] + (np.arange(n) + 0.5) * self.g[a] for a, n in enumerate(self.part.shape)]

    def select(self, *, box=None, sphere=None, cylinder=None):
        """Cells of the grid whose centre lies in a box ((x, y, z) low, (x, y, z) high), a sphere (centre, radius) or a cylinder (end, end, radius, radius of a hole along its axis)."""
        X = np.meshgrid(*self.centres(), indexing="ij", sparse=True)
        if box is not None:
            return np.logical_and.reduce(np.broadcast_arrays(*[(c >= lo) & (c <= hi) for c, lo, hi in zip(X, *box)]))
        if cylinder is not None:
            a, b = np.asarray(cylinder[0], float), np.asarray(cylinder[1], float)
            length = float(np.linalg.norm(b - a))
            along = sum((c - m) * d for c, m, d in zip(X, a, (b - a) / length))
            off = sum((c - m) ** 2 for c, m in zip(X, a)) - along**2
            return (along >= 0) & (along <= length) & (off <= cylinder[2] ** 2) & (off >= cylinder[3] ** 2)
        return sum((c - m) ** 2 for c, m in zip(X, sphere[0])) <= sphere[1] ** 2


def voxelise(triangles, cell, symmetry: dict | None = None, reach=()) -> Voxels:
    """cell: largest cell size, one value or one per axis. The cells are adjusted so that they end exactly on the bounding box.
    symmetry: {axis: position}, e.g. {1: 0.0}: only the part above y = 0 is modelled, and the plane is a symmetry plane. reach: corners (low, high) of other things for which the grid must have room."""
    t, symmetry = np.asarray(triangles, float), symmetry or {}
    lo, hi = np.min([t.min((0, 1)), *(a for a, _ in reach)], 0), np.max([t.max((0, 1)), *(b for _, b in reach)], 0)
    for ax, at in symmetry.items():
        if not lo[ax] < at < hi[ax]:
            raise ValueError(f"the symmetry plane {'xyz'[ax]} = {at:g} m does not cut the part ({lo[ax]:g} to {hi[ax]:g} m)")
        lo[ax] = at
    n = np.maximum(np.ceil((hi - lo) / np.broadcast_to(cell, 3) - 1e-6).astype(int), 1)
    h = (hi - lo) / n
    x = [lo[a] + (np.arange(n[a]) + 0.5) * h[a] for a in range(3)]
    count = winding(t, *x)
    part = count > 0
    for ax, at in symmetry.items():
        m = [2 * at - v[::-1] if a == ax else v for a, v in enumerate(x)]
        differ = (np.flip(winding(t, *m) > 0, ax) != part).sum() / max(part.sum(), 1)
        if differ > 0.02:
            raise ValueError(f"the part is not symmetric about {'xyz'[ax]} = {at:g} m: {differ:.0%} of the cells differ")
    if not part.any():
        raise ValueError("no cell centre lies inside the part: the cells are too large, or the unit of the STL file is wrong")
    g = Spacing(*(float(v) for v in h), tuple(side == 0 and ax in symmetry for ax in range(3) for side in range(2)))
    whole = abs(volume(t)) / 2 ** len(symmetry)
    return Voxels(part, g, lo, float("nan") if count.max() > 1 else float(part.sum() * g.vol / whole))


def _runs(part, g: Spacing):
    """For every cell and each axis: number of cells in the straight run through it, and the index of the middle of that run. Mirrored across symmetry planes."""
    out = []
    for ax in range(3):
        p = np.moveaxis(part, ax, 0).astype(np.int32)
        up, down = p.copy(), p.copy()
        for i in range(1, len(p)):
            up[i] = (up[i - 1] + 1) * p[i]
        for i in range(len(p) - 2, -1, -1):
            down[i] = (down[i + 1] + 1) * p[i]
        run = up + down - 1
        k = np.arange(len(p)).reshape(-1, *(1,) * (p.ndim - 1))
        mid = k + 0.5 * (down - up)
        for touches, side, plane in ((up == k + 1, 2 * ax, -0.5), (down == len(p) - k, 2 * ax + 1, len(p) - 0.5)):
            if g.sym[side]:
                run, mid = np.where(touches, 2 * run, run), np.where(touches, plane, mid)
        out.append((np.moveaxis(run, 0, ax), np.moveaxis(mid, 0, ax)))
    return out


def cells_across(part, g: Spacing) -> np.ndarray:
    """Number of cells through the wall at every cell of the part: the shortest of its three straight runs. Mirrored across symmetry planes."""
    return np.where(part, np.minimum.reduce([run for run, _ in _runs(part, g)]), 0)


def across_wall(part, g: Spacing) -> np.ndarray:
    """In which directions the part is thin, (3, 3, *grid): a symmetric tensor A with trace 1, so that A : stress is the stress with which the walls hold the part there.
    n n in a wall with the normal n, (I - e e) / 2 in a rod along the axis e of the grid, I / 3 in a block and in any other rod. Where walls meet, the values around run into each other."""
    part = np.asarray(part, bool)
    n, length, meet = _walls(part, g)
    A = n[:, None] * n[None]
    order = np.argsort(length, 0)
    short, second, long_ = (np.take_along_axis(length, order[i:i + 1], 0)[0] for i in range(3))
    rod = part & ~meet & ~n.any(0) & (second < 1.5 * short) & (long_ >= 1.5 * second)
    for a in range(3):
        A[a, a][rod & (order[2] != a)] = 0.5
    block = part & ~meet & ~n.any(0) & ~rod
    for a in range(3):
        A[a, a][block] = 1.0 / 3.0
    known = part & ~meet
    while True:                                                         # inwards from the walls, one layer of cells at a time
        total, count = np.zeros_like(A), np.zeros(part.shape)
        for ax in range(3):
            for to, of in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
                to, of = (tuple(s if i == ax else slice(None) for i in range(3)) for s in (to, of))
                total[(..., *to)] += A[(..., *of)] * known[of]
                count[to] += known[of]
        new = meet & ~known & (count > 0)
        if not new.any():
            for a in range(3):
                A[a, a][part & ~known] = 1.0 / 3.0                      # no wall next to it to go by
            return A
        A[..., new] = total[..., new] / count[new]
        known |= new


def inscribed(part, g: Spacing) -> np.ndarray:
    """m, from the centre of every cell to the centre of the nearest one that is not in the part."""
    from scipy.ndimage import distance_transform_edt
    room = [(0 if g.sym[2 * i] else 1, 0 if g.sym[2 * i + 1] else 1) for i in range(3)]
    padded = np.pad(np.asarray(part, bool), room)
    if padded.all():
        return np.full(part.shape, np.inf)
    return distance_transform_edt(padded, sampling=g[:3])[tuple(slice(a, a + n) for (a, _), n in zip(room, part.shape))]


def slow_to_cool(part, g: Spacing, warm=None) -> np.ndarray:
    """m: thickness of the plate whose middle would take about as long to cool as this place, from the temperature that a part with an even source of heat and cold walls has there. Half a wall away from the
    surface of a wide wall it is the thickness of that wall; in a rib root, a corner or a boss it is what that place behaves like. warm: cells that lose no heat to walls, where melt comes in."""
    from scipy import sparse
    part = np.asarray(part, bool)
    index = np.full(part.shape, -1)
    index[part] = np.arange(part.sum())
    n, rows, cols, off = int(part.sum()), [], [], []
    diagonal = np.zeros(n)
    for ax, h in enumerate(g[:3]):
        lo, hi = (tuple(s if i == ax else slice(None) for i in range(3)) for s in (slice(None, -1), slice(1, None)))
        both = part[lo] & part[hi]
        a, b = index[lo][both], index[hi][both]
        rows += [a, b]
        cols += [b, a]
        off.append(np.full(2 * len(a), -1 / h**2))
        near = np.bincount(np.concatenate([a, b]), minlength=n)                            # neighbours along this axis
        mirror = sum(g.sym[2 * ax + side] * np.bincount(index[tuple(end if i == ax else slice(None) for i in range(3))][part[tuple(end if i == ax else slice(None) for i in range(3))]], minlength=n) for side, end in enumerate((0, -1)))
        walls = np.where(warm[part], 0, 2 - near - mirror) if warm is not None else 2 - near - mirror
        diagonal += (near + 2.0 * walls) / h**2                                            # a wall is half a cell away
    A = sparse.csr_matrix((np.concatenate([*off, np.maximum(diagonal, 1e-30)]), (np.concatenate([*rows, np.arange(n)]), np.concatenate([*cols, np.arange(n)]))), (n, n))
    x, _ = sparse.linalg.cg(A, np.ones(n), rtol=1e-4, maxiter=2000, M=sparse.diags(1 / np.maximum(diagonal, 1e-30)))
    out = np.full(part.shape, np.nan)
    out[part] = np.sqrt(8 * np.maximum(x, 0))
    return out


def _walls(part, g: Spacing, window=9):
    """The direction across the wall (unit vectors of either sign, zero in rods and blocks), the lengths of the three straight runs through every cell, and the cells where walls meet.

    Along the axis of the shortest run, the middle of the wall is a height over the other two axes; its slope gives the inclination. On the staircase of an inclined
    wall that height moves in steps of half a cell, so the slope is averaged over `window` cells. Where walls meet, all runs may lead along one of them. The largest ball that fits
    into the part around such a run is much smaller than the run; so it is at the free edge of a wall, which then also takes its direction from the wall next to it."""
    from scipy.ndimage import uniform_filter
    h = np.array(g[:3])
    depth = inscribed(part, g)
    runs = _runs(part, g)
    length = np.stack([np.where(part, run * d, np.inf) for (run, _), d in zip(runs, h)])
    for ax in range(3):
        if g.sym[2 * ax] and g.sym[2 * ax + 1]:                     # endless
            length[ax] = np.where(part & (runs[ax][0] >= part.shape[ax]), np.inf, length[ax])
    thin, normal, meet = np.argmin(length, 0), np.zeros((3, *part.shape)), np.zeros(part.shape, bool)
    for a in range(3):
        here = part & (thin == a)
        if not here.any():
            continue
        n = np.zeros((3, *part.shape))
        n[a] = 1.0
        for b in (i for i in range(3) if i != a):
            cut = lambda v, lo, hi: v[tuple(slice(lo, hi) if i == b else slice(None) for i in range(3))]
            run, mid = runs[a]
            lo, hi = cut(run, None, -1), cut(run, 1, None)
            same = cut(part, None, -1) & cut(part, 1, None) & (2 * np.maximum(lo, hi) < 3 * np.minimum(lo, hi))        # not where a rib or a step begins
            step = np.where(same, np.diff(mid, axis=b), 0.0)
            pad = lambda v, w: np.pad(v.astype(float), [w if i == b else (0, 0) for i in range(3)])
            total = lambda v: uniform_filter(pad(v, (1, 0)) + pad(v, (0, 1)), window, mode="constant")
            count = total(same)
            n[b] = -np.where(count > 1e-9, total(step) / np.maximum(count, 1e-9), 0.0) * h[a] / h[b]
        n /= np.sqrt((n**2).sum(0))
        across = length[a] * n[a]
        leads_along = here & (across > 3.0 * _largest_in_run(part, depth, a))
        meet |= leads_along
        here &= ~leads_along
        for b in (i for i in range(3) if i != a):                    # an endless inclined wall has a run of across / |n[b]| along the other axes
            here &= length[b] >= across * np.minimum(1.5, 0.7 / np.maximum(np.abs(n[b]), 1e-9))
        normal[:, here] = n[:, here]
    return normal, length, meet


def walls(part, g: Spacing):
    """Thickness in m of the wall at every cell, and the axis to which it is normal (3: inclined, -1: no wall). nan where walls meet."""
    normal, length, meet = _walls(part, g)
    t = np.full(part.shape, np.nan)
    axis = np.full(part.shape, -1)
    wall = normal.any(0)
    along = np.abs(normal).argmax(0)
    size = np.take_along_axis(np.abs(normal), along[None], 0)[0]
    t[wall] = (np.take_along_axis(length, along[None], 0)[0][wall]) * size[wall]
    rod = part & ~wall & ~meet
    t[rod] = length.min(0)[rod]
    axis[wall] = np.where(size < 0.995, 3, along)[wall]
    return t, axis


class Columns(NamedTuple):
    """Straight lines of cells through walls whose normal is an axis of the grid, from surface to surface, and rows of such lines side by side."""
    start: np.ndarray       # (n + 1), where each line begins in `cells`
    cells: np.ndarray       # numbers in the raveled grid
    normal: np.ndarray      # (n), axis
    free: np.ndarray        # (n), sum of 1, 2, 4 for the axes x, y, z in the plane of the wall along which no steel holds it
    faces: np.ndarray       # (n), 2, or 1 if it ends at a plane of symmetry
    row_start: np.ndarray   # (rows + 1), where each row begins in `row`
    row: np.ndarray         # numbers of the lines, in order along the axis of the row
    row_axis: np.ndarray    # (rows)
    row_ends: np.ndarray    # (rows), sum of 1 if the low end is free to move and 2 if the high one is: not at a plane of symmetry, nor where another wall stands on it
    anchor: np.ndarray      # (n), true where a gate holds it


def holds(part, g: Spacing) -> np.ndarray:
    """(bodies, 3): whether the mould keeps a separate body from contracting along an axis, because steel lies between two places of it on a line along that axis: a core in a box, a pin in a hole."""
    from scipy.ndimage import find_objects, label
    number, n = label(part)
    out = np.zeros((n, 3), bool)
    for i, box in enumerate(find_objects(number)):
        for a in range(3):
            lo, hi = g.sym[2 * a], g.sym[2 * a + 1]                  # behind such a plane lies the other half
            q = np.moveaxis(number[tuple(slice(0 if lo else s.start, None if hi else s.stop) if b == a else s for b, s in enumerate(box))] == i + 1, a, 0)
            before, after = np.logical_or.accumulate(q, 0), np.logical_or.accumulate(q[::-1], 0)[::-1]
            out[i, a] = (~q & (q.any(0) if lo else before) & (q.any(0) if hi else after)).any()
    return out


def _lines(part, g: Spacing):
    """start, cells, normal and free of Columns."""
    from scipy.ndimage import label
    axis, number, held = walls(part, g)[1], label(part)[0], holds(part, g)
    index, size, cells, normal, free = np.arange(part.size).reshape(part.shape), [], [], [], []
    for a in range(3):
        p, mine, body, at = (np.moveaxis(v, a, -1) for v in (part, axis == a, number, index))
        begins = p & ~np.concatenate([np.zeros_like(p[..., :1]), p[..., :-1]], -1)
        run = np.cumsum(begins)[p.ravel()] - 1                       # every straight run through the part along this axis
        loose = sum((1 << b) * ~held[body[begins] - 1, b] for b in range(3) if b != a)
        good = (np.bincount(run, mine[p]) == np.bincount(run)) & (loose > 0)
        size.append(np.bincount(run)[good])
        cells.append(at[p][good[run]])
        normal.append(np.full(good.sum(), a))
        free.append(loose[good])
    return np.r_[0, np.cumsum(np.concatenate(size))], *map(np.concatenate, (cells, normal, free))


def columns(part, g: Spacing, gate=None) -> Columns:
    """The walls that can contract in their plane inside the mould, as far as friction lets them. Left out, and so held: inclined walls, places where walls meet, and directions in which steel holds the part (`holds`). gate: cells that stay where they are."""
    part = np.asarray(part, bool)
    if gate is not None and np.shape(gate) != part.shape:
        raise ValueError(f"the gate is a mask over the box of the part, {part.shape}, not {np.shape(gate)}")
    start, cells, normal, free = _lines(part, g)
    n, shape = len(normal), np.array(part.shape)
    low, high = (np.stack(np.unravel_index(cells[i], part.shape), -1) for i in (start[:-1], start[1:] - 1))
    sym, each = np.reshape(g.sym, (3, 2)), np.arange(n)
    faces = 2 - (sym[normal, 0] & (low[each, normal] == 0)) - (sym[normal, 1] & (high[each, normal] == shape[normal] - 1))
    line_of = np.repeat(each, np.diff(start))
    anchor = np.zeros(n, bool) if gate is None else np.bincount(line_of, np.asarray(gate, bool).ravel()[cells], n) > 0
    owner = np.full(part.shape, -1)
    owner.ravel()[cells] = line_of
    owner, run = np.pad(owner, 1, constant_values=-1), np.stack([np.pad(np.where(part, r, 0), 1) for r, _ in _runs(part, g)])
    middle, size = (low + high) // 2 + 1, np.diff(start)              # in the padded box
    row_start, row, row_axis, row_ends = [0], [], [], []

    def leads_out(line, b, side):
        """Whether the wall ends beyond a line, within its own thickness. If it does not, something stands on it there that holds it, or it goes on in another direction."""
        at, out, on = middle[line], np.zeros(len(line), bool), np.ones(len(line), bool)
        reach = np.ceil(size[line] * np.array(g[:3])[normal[line]] / g[b])
        for k in range(1, 2 + int(reach.max(initial=0))):
            at[:, b] += side * on
            across = run[(normal[line], *at.T)]
            out |= on & (across == 0)
            on &= (across > 0) & (across <= 1.5 * size[line]) & (k <= reach)
        return out & ~(sym[b, max(side, 0)] & (at[:, b] == (0 if side < 0 else shape[b] + 1)))

    for b in range(3):
        mine = free & (1 << b) > 0
        after = np.where(mine, owner[tuple((middle + np.eye(3, dtype=int)[b]).T)], -1)                 # the line next to it, in the same wall
        after[(after >= 0) & ((normal[after] != normal) | ~mine[after])] = -1
        after[np.setdiff1d(each, np.unique(after, return_index=True)[1])] = -1                       # where the wall gets thinner or thicker, one line may be next to two
        heads = np.setdiff1d(each[mine], after)
        chain = [heads]
        while (chain[-1] >= 0).any():
            chain.append(np.where(chain[-1] >= 0, after[chain[-1]], -1))
        chain = np.stack(chain, 1)
        long = (chain >= 0).sum(1)
        last = chain[np.arange(len(heads)), long - 1]
        row.append(chain[chain >= 0])
        row_start.extend(row_start[-1] + np.cumsum(long))
        row_axis.append(np.full(len(heads), b))
        row_ends.append(1 * leads_out(heads, b, -1) + 2 * leads_out(last, b, 1))
    return Columns(start, cells, normal, free, faces, np.array(row_start), *map(np.concatenate, (row, row_axis, row_ends)), anchor)


def _largest_in_run(part, a, ax):
    """The largest value of `a` in the straight run through every cell along one axis."""
    p, a = np.moveaxis(part, ax, 0), np.moveaxis(a, ax, 0)
    up, down = np.where(p, a, 0.0), np.where(p, a, 0.0)
    for i in range(1, len(p)):
        up[i] = np.where(p[i], np.maximum(up[i], up[i - 1]), 0.0)
        down[-1 - i] = np.where(p[-1 - i], np.maximum(down[-1 - i], down[-i]), 0.0)
    return np.moveaxis(np.maximum(up, down), 0, ax)
