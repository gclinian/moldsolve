"""A mould around a part: grid, cooling channels, and what conducts heat between its cells. The solver for its temperature is moldsolve.core.mould.

One rectilinear grid covers mould and cavity: the cells of the cavity grid in the middle, growing cells towards the outside.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .grid import Spacing

STEEL, PART, OUTSIDE = 0, 1, -1     # cell kinds; 2, 3, ... are the coolant circuits


class Channel(NamedTuple):
    """Cooling channel. Either straight and round along `axis` through the whole mould, with centre: the two other coordinates, in axis order; or round along the line through the points of `path`, with round corners;
    or whatever the closed surface `surface` (triangles) encloses. What lies outside of the block does not count."""

    axis: int | None
    centre: tuple | None
    diameter: float | None
    h: float            # W/m^2/K, film coefficient
    T: float            # K
    path: np.ndarray | None = None          # (n, 3), m
    surface: np.ndarray | None = None       # (n, 3, 3), m


@dataclass
class Mould:
    edges: tuple        # cell edges along x, y, z, in the coordinates of the part
    kind: np.ndarray    # STEEL, PART or 2 + index of the channel
    core: tuple         # slices that cut the cavity grid out of the mould grid
    channels: tuple
    film: np.ndarray    # film coefficient per channel, corrected for the area of the staircase wall
    k: float
    rhocp: float
    h_air: tuple        # x-, x+, y-, y+, z-, z+
    T_air: float
    sym: tuple

    @property
    def volume(self):
        d = [np.diff(e) for e in self.edges]
        return d[0][:, None, None] * d[1][None, :, None] * d[2][None, None, :]


def pipe_film(flow_rate, diameter, *, k, nu, Pr):
    """Film coefficient of turbulent flow in a smooth pipe (Gnielinski, with Petukhov's friction factor; 3000 < Re < 5e6)."""
    Re = 4 * flow_rate / (math.pi * diameter * nu)
    if not 3000 < Re < 5e6:
        raise ValueError(f"Re = {Re:.0f} is outside the range of the correlation: laminar or transitional channels need another film coefficient")
    f = (0.79 * math.log(Re) - 1.64) ** -2
    return (f / 8) * (Re - 1000) * Pr / (1 + 12.7 * math.sqrt(f / 8) * (Pr ** (2 / 3) - 1)) * k / diameter


def graded(edges, lo, hi, ratio=1.25, largest=np.inf):
    """Extend uniform cell edges to `lo` and `hi` with cells that grow by at most `ratio`."""
    def outward(length, h):
        if length < 1e-9 * h:
            return np.zeros(0)
        d = []
        while sum(d) < length:
            d.append(min((d[-1] if d else h) * ratio, largest))
        return np.cumsum(np.array(d) * (length / sum(d)))

    edges = np.asarray(edges, float)
    a, b = outward(edges[0] - lo, edges[1] - edges[0]), outward(hi - edges[-1], edges[-1] - edges[-2])
    return np.concatenate([edges[0] - a[::-1], edges, edges[-1] + b])


def _round_path(path, radius, x):
    """Which points x (..., 3) lie less than `radius` from a line through the points of a path."""
    near = np.zeros(x.shape[:-1], bool)
    for a, b in zip(path[:-1], path[1:]):
        d = b - a
        s = np.clip(((x - a) @ d) / (d @ d), 0, 1)
        near |= ((x - a - s[..., None] * d) ** 2).sum(-1) < radius**2
    return near


def _free_channel(c: Channel, edges, mid):
    """Cells of a bent channel, and the area of its true wall inside the block. The wall is covered with points that stand for equal pieces of it; those outside of the block, in its faces or inside the channel do not count."""
    lo, hi = (np.array([e[i] for e in edges]) for i in (0, -1))
    tip = 1e-6 * float((hi - lo).max())
    inner = lambda x: ((x > lo + tip) & (x < hi - tip)).all(-1)
    if c.path is not None:
        path, r = np.asarray(c.path, float), 0.5 * c.diameter
        box = [(mid[a] > path[:, a].min() - r) & (mid[a] < path[:, a].max() + r) for a in range(3)]
        cells = np.zeros([len(m) for m in mid], bool)
        if all(b.any() for b in box):
            cells[np.ix_(*box)] = _round_path(path, r, np.stack(np.meshgrid(*(m[b] for m, b in zip(mid, box)), indexing="ij"), -1))
        area = 0.0
        t = (np.arange(72) + 0.5) * 2 * np.pi / 72
        for a, b in zip(path[:-1], path[1:]):
            length = float(np.linalg.norm(b - a))
            d = (b - a) / length
            u = np.cross(d, np.eye(3)[np.abs(d).argmin()])
            u /= np.linalg.norm(u)
            n = max(8, int(40 * length / c.diameter))
            s = (np.arange(n) + 0.5) / n
            x = a + s[:, None, None] * (b - a) + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * np.cross(d, u))
            area += np.pi * c.diameter * length * (inner(x) & ~_round_path(path, r * (1 - 1e-9), x)).mean()
        return cells, area                                          # the small round pieces outside of a corner are left out
    t = np.asarray(c.surface, float)
    low, high = t.min((0, 1)), t.max((0, 1))
    pick = [np.flatnonzero((m > low[a]) & (m < high[a])) for a, m in enumerate(mid)]
    cells = np.zeros([len(m) for m in mid], bool)
    if all(len(p) for p in pick):
        from .shape import winding
        cells[np.ix_(*pick)] = winding(t, *(mid[a][p] for a, p in enumerate(pick))) > 0
    size = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    whole = inner(t).all(1)
    area = float(size[whole].sum())
    for x in t[~whole & (t.max(1) > lo + tip).all(1) & (t.min(1) < hi - tip).all(1)]:             # these reach out of the block
        for a in range(3):
            for sign, end in ((1, lo[a] + tip), (-1, tip - hi[a])):
                d = sign * x[:, a] - end                                                    # cut off what has d < 0
                out = []
                for p, q, dp, dq in zip(x, np.roll(x, -1, 0), d, np.roll(d, -1)):
                    out += [p] if dp >= 0 else []
                    out += [p + (q - p) * dp / (dp - dq)] if dp * dq < 0 else []
                x = np.array(out).reshape(-1, 3)
                if len(x) < 3:
                    break
            if len(x) < 3:
                break
        else:
            area += 0.5 * float(np.linalg.norm(np.cross(x[1:-1] - x[0], x[2:] - x[0]).sum(0)))
    return cells, area


def _stairs(cells, edges):
    """Area between the cells and others of the block."""
    d, total = [np.diff(e) for e in edges], 0.0
    for ax in range(3):
        a, b = (i for i in range(3) if i != ax)
        face = np.moveaxis(np.diff(cells.astype(np.int8), axis=ax) != 0, ax, 0).sum(0)
        total += float((face * d[a][:, None] * d[b][None, :]).sum())
    return total


def build(part, g: Spacing, origin, box, channels=(), *, k, rhocp, h_air=0.0, T_air=300.0, ratio=1.25, largest=np.inf) -> Mould:
    """part: bool cavity (with runner) on the grid g, whose first corner lies at `origin`. box: (x0, x1, y0, y1, z0, z1) of the mould block.
    On a symmetry plane of g the block must end at the plane. h_air: one value, or one per outer face."""
    part = np.asarray(part, bool)
    edges = []
    for ax in range(3):
        e = origin[ax] + g[ax] * np.arange(part.shape[ax] + 1)
        lo, hi = box[2 * ax], box[2 * ax + 1]
        for side, end, wall in ((2 * ax, lo, e[0]), (2 * ax + 1, hi, e[-1])):
            if g.sym[side] and abs(end - wall) > 1e-9 * g[ax]:
                raise ValueError("the mould block must end at the symmetry plane")
        edges.append(graded(e, lo, hi, ratio, largest))
    start = [int(np.argmin(np.abs(e - o))) for e, o in zip(edges, origin)]
    core = tuple(slice(s, s + n) for s, n in zip(start, part.shape))
    kind = np.full([len(e) - 1 for e in edges], STEEL)
    kind[core][part] = PART
    mid = [0.5 * (e[1:] + e[:-1]) for e in edges]
    film = []
    for i, c in enumerate(channels):
        if c.axis is None:
            where, area = _free_channel(c, edges, mid)
            if not where.any():
                raise ValueError(f"channel {i} contains no cell centre: it lies outside of the mould, or needs smaller cells (`largest`)")
            if (kind[where] != STEEL).any():
                raise ValueError(f"channel {i} runs into the cavity or another channel")
            kind[where] = 2 + i
            film.append(c.h * area / _stairs(where, edges))
            continue
        a, b = [ax for ax in range(3) if ax != c.axis]
        A, B = np.meshgrid(mid[a], mid[b], indexing="ij")
        inside = np.hypot(A - c.centre[0], B - c.centre[1]) < 0.5 * c.diameter
        if not inside.any():
            raise ValueError(f"channel {i} contains no cell centre: use smaller cells (`largest`)")
        where = np.broadcast_to(np.expand_dims(inside, c.axis), kind.shape)
        if (kind[where] != STEEL).any():
            raise ValueError(f"channel {i} runs into the cavity or another channel")
        kind[where] = 2 + i
        # A staircase circle has more wall than a round one. Compare both perimeters inside the block.
        p = np.pad(inside, 1)
        da, db = np.diff(edges[a]), np.diff(edges[b])
        stairs = ((p[1:, 1:-1] ^ p[:-1, 1:-1])[1:-1] * db).sum() + ((p[1:-1, 1:] ^ p[1:-1, :-1])[:, 1:-1] * da[:, None]).sum()
        t = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
        x, y = c.centre[0] + 0.5 * c.diameter * np.cos(t), c.centre[1] + 0.5 * c.diameter * np.sin(t)
        arc = np.pi * c.diameter * ((x > edges[a][0]) & (x < edges[a][-1]) & (y > edges[b][0]) & (y < edges[b][-1])).mean()
        film.append(c.h * arc / stairs)
    h_air = tuple(np.broadcast_to(np.asarray(h_air, float), 6) * ~np.array(g.sym))
    return Mould(tuple(edges), kind, core, tuple(channels), np.array(film), k, rhocp, h_air, T_air, tuple(g.sym))


def faces(m: Mould, *, k_part=None, rhocp_part=None, h_contact=None):
    """With part properties: mould closed on the part. Without: the cavity is empty and passes no heat."""
    d = [np.diff(e) for e in m.edges]
    closed = k_part is not None
    kind = np.pad(m.kind, 1, constant_values=OUTSIDE)
    active = (m.kind == STEEL) | (closed & (m.kind == PART))
    kcell = np.where(kind == PART, k_part or 1.0, m.k)
    T_fix = np.full(kind.shape, m.T_air)
    for i, ch in enumerate(m.channels):
        T_fix[kind == 2 + i] = ch.T
    act = np.pad(active, 1)
    pull, c = np.zeros(m.kind.shape), []
    for ax in range(3):
        cut = lambda a, lo, hi: a[tuple(slice(lo, hi) if i == ax else slice(1, -1) for i in range(3))]
        w = np.pad(d[ax], 1).reshape([-1 if i == ax else 1 for i in range(3)])
        half = np.where(act, 0.5 * w / kcell, 0.0)
        a, b = (cut(kind, None, -1), cut(kind, 1, None))
        R = cut(half, None, -1) + cut(half, 1, None)
        film = np.full(R.shape, np.inf)                         # W/m^2/K of the interface itself
        for i in range(len(m.channels)):
            film = np.where((a == 2 + i) | (b == 2 + i), m.film[i], film)
        film = np.where((a == PART) ^ (b == PART), h_contact if closed else 0.0, film)
        for side, end in ((2 * ax, 0), (2 * ax + 1, -1)):
            film[tuple(end if i == ax else slice(None) for i in range(3))] = m.h_air[side]
        area = np.ones(1)
        for o in (i for i in range(3) if i != ax):
            area = area * d[o].reshape([-1 if i == o else 1 for i in range(3)])
        live = cut(act, None, -1) | cut(act, 1, None)
        with np.errstate(divide="ignore"):
            C = np.where(live & (film > 0), area / (R + 1.0 / film), 0.0)
        c.append(C)
        lo, hi = cut(act, None, -1), cut(act, 1, None)
        q = C * np.where(lo & ~hi, cut(T_fix, 1, None), np.where(hi & ~lo, cut(T_fix, None, -1), 0.0))
        n = q.shape[ax]
        pull += np.where(active, np.take(q * (hi & ~lo), range(n - 1), ax) + np.take(q * (lo & ~hi), range(1, n), ax), 0.0)
    cap = np.where(active, m.volume * np.where(m.kind == PART, rhocp_part or 0.0, m.rhocp), 0.0)
    return c, active, cap, pull


def conductances(m: Mould, **part):
    """Per cell: conductance to the low neighbours in x, y and z, conductance to fixed temperatures, their pull (W), heat capacity (J/K). For core/mould.py."""
    c, active, cap, pull = faces(m, **part)
    low, film = [], np.zeros(m.kind.shape)
    for ax, C in enumerate(c):
        act = np.pad(active, [(1, 1) if i == ax else (0, 0) for i in range(3)])
        n = C.shape[ax]
        a, b = (np.take(act, range(s, s + n), ax) for s in (0, 1))
        low.append(np.take(np.where(a & b, C, 0.0), range(n - 1), ax))
        edge = np.where(a ^ b, C, 0.0)
        film += np.where(active, np.take(edge, range(n - 1), ax) + np.take(edge, range(1, n), ax), 0.0)
    return *low, film, pull, cap


def time_steps(length, dt0, growth, dt_max):
    out = []
    while sum(out) < length * (1 - 1e-12):
        out.append(min(dt0 * growth ** len(out), dt_max, length - sum(out)))
    return out
