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
NEAR_PART = NEAR_CHANNEL = 2    # see merge. With 2 the surface of the cavity is less than 0.2 K off in the examples, with 3 less than 0.1 K, and a quarter of the cells more
BIOT = 0.2                      # largest film coefficient x cell size / conductivity at an outer face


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


# ---------------------------------------------------------------- which cells become one


class Lines(NamedTuple):
    """How the cells along the three axes are put together for blocks of one size. Every block is a product of three such groups."""

    of: list                # per axis: group of every cell of the grid
    first: list             # first cell of the grid in every group
    parts: list             # first group of the size before in every group
    width: list             # m


def lines(edges) -> list[Lines]:
    """From the single cells to one block, each time about twice as large: neighbours are paired where both together are not much longer than that. Long cells stay single until the others have caught up."""
    n = [len(e) - 1 for e in edges]
    out = [Lines([np.arange(k) for k in n], [np.arange(k) for k in n], [np.arange(k) for k in n], [np.diff(e) for e in edges])]
    size = min(w.min() for w in out[0].width)
    while max(len(w) for w in out[-1].width) > 1:
        size *= 2
        old, now = out[-1], ([], [], [], [])
        for ax in range(3):
            w, parts, i = old.width[ax], [], 0
            while i < len(w):
                parts.append(i)
                i += 2 if i + 1 < len(w) and w[i] + w[i + 1] <= 1.5 * size else 1
            first = old.first[ax][parts]
            for a, x in zip(now, (np.repeat(np.arange(len(first)), np.diff(np.append(first, n[ax]))), first, np.array(parts), np.add.reduceat(w, parts))):
                a.append(x)
        if any(len(a) < len(b) for a, b in zip(now[1], old.first)):
            out.append(Lines(*now))
    return out


def _any(a, parts):
    """Whether any cell of each block is set."""
    for ax, p in enumerate(parts):
        if len(p) < a.shape[ax]:
            a = np.logical_or.reduceat(a, p, axis=ax)
    return a


def _grown(a, layers):
    for _ in range(layers):
        for ax in range(3):
            b, lo, hi = a.copy(), (slice(None),) * ax + (slice(None, -1),), (slice(None),) * ax + (slice(1, None),)
            b[hi] |= a[lo]
            b[lo] |= a[hi]
            a = b
    return a


class Cells(NamedTuple):
    """The cells after merging."""

    n: int
    of: np.ndarray          # number of the cell that a cell of the grid went into; -1 in channels
    at: np.ndarray          # (n, 3) int32, first cell of the grid in it
    level: np.ndarray       # (n,) uint8: size of it, by number in `lines`
    lines: list

    def total(self, a):
        """Sums over what went into each cell."""
        on = self.of >= 0
        return np.bincount(self.of[on], np.broadcast_to(a, self.of.shape)[on], self.n)

    def spread(self, a, fill=np.nan):
        """Array over the grid."""
        return np.where(self.of >= 0, np.asarray(a)[self.of], fill)

    def smooth(self, a, edges):
        """`spread` for looking at: linear between the middles of the large cells, where that has steps. Along each axis the mean over a distance as long as the large cell itself."""
        out, level = self.spread(a), self.spread(self.level, 0)
        for ax, e in enumerate(edges):
            f, v, e = np.moveaxis(out, ax, 0), np.moveaxis(level, ax, 0), np.asarray(e)
            w, n = np.stack([x.width[ax][x.of[ax]] for x in self.lines]), len(e) - 1
            sums = np.zeros((n + 1, *f.shape[1:]))                      # integral from the first edge; the large cells never reach as far as cavity or channels, which count as 0
            np.cumsum(np.nan_to_num(f) * np.diff(e)[:, None, None], axis=0, out=sums[1:])

            def upto(y):
                i = min(max(int(np.searchsorted(e, y)) - 1, 0), n - 1)  # beyond the outer face the last value goes on
                return sums[i] + before[i] * (y - e[i])
            before, new = f.copy(), f
            for i in range(n):
                for l in np.unique(v[i]):
                    if w[l, i] > 1.001 * (e[i + 1] - e[i]):
                        x, on = 0.5 * (e[i] + e[i + 1]), v[i] == l
                        new[i][on] = ((upto(x + 0.5 * w[l, i]) - upto(x - 0.5 * w[l, i])) / w[l, i])[on]
        return out

    def first(self, a):
        return np.asarray(a)[tuple(self.at.T)]

    def width(self, ax):
        """m, per cell of the grid: size of the cell that it went into."""
        return self.spread(_widths(self, self.at, self.level, ax), 0.0)


def _well_cooled(m, size):
    """Blocks at the outer faces that are so large that the surface would be much colder than their middle."""
    out = np.zeros([len(s) for s in size], bool)
    for side, h in enumerate(m.h_air):
        ax, end = side // 2, -(side % 2)
        if h * size[ax][end] > BIOT * m.k:
            out[(slice(None),) * ax + (end,)] = True
    return out


def merge(m: Mould, near_part=NEAR_PART, near_channel=NEAR_CHANNEL, levels=99) -> Cells:
    """near_part, near_channel: how many blocks of the next size must lie between a block that becomes one cell and the cavity or a channel. levels=0: nothing is merged."""
    L, shape = lines(m.edges), m.kind.shape
    level = np.zeros(shape, np.uint8)
    hard, ok = (m.kind == PART, m.kind > PART), np.ones(shape, bool)
    for l in range(1, min(len(L), levels + 1)):
        hard = [_any(a, L[l].parts) for a in hard]
        ok = ~_any(~ok, L[l].parts) & ~_grown(hard[0], near_part) & ~_grown(hard[1] | _well_cooled(m, L[l].width), near_channel)
        if not ok.any():
            break
        level[ok[np.ix_(*L[l].of)]] = l
    used, head = (m.kind == PART) | (m.kind == STEEL), np.ones(shape, bool)
    for ax in range(3):
        begins = np.stack([np.isin(np.arange(shape[ax]), x.first[ax]) for x in L])
        head &= begins[level, np.arange(shape[ax]).reshape([-1 if a == ax else 1 for a in range(3)])]
    head &= used
    n = int(head.sum())
    of = np.full(shape, -1, np.int32)
    of[head] = np.arange(n, dtype=np.int32)
    for l in np.unique(level[level > 0]):
        i = np.nonzero((level == l) & used)
        of[i] = of[tuple(L[l].first[ax][L[l].of[ax][x]] for ax, x in enumerate(i))]
    return Cells(n, of, np.argwhere(head).astype(np.int32), level[head], L)


def _widths(cells, at, level, ax):
    out = np.zeros(len(at))
    for l in np.unique(level):
        i = level == l
        out[i] = cells.lines[l].width[ax][cells.lines[l].of[ax][at[i, ax]]]
    return out


def faces(m: Mould, *, k_part=None, rhocp_part=None, h_contact=None, width=None):
    """With part properties: mould closed on the part. Without: the cavity is empty and passes no heat. width(ax): size of every cell in that direction, if it is not that of the grid
    because cells were put together."""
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
        w = np.pad(d[ax], 1).reshape([-1 if i == ax else 1 for i in range(3)]) if width is None else np.pad(width(ax), 1)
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


def time_steps(length, dt0, growth, dt_max):
    out = []
    while sum(out) < length * (1 - 1e-12):
        out.append(min(dt0 * growth ** len(out), dt_max, length - sum(out)))
    return out
