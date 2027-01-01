"""Heat conduction between cells of different sizes, and multigrid on them. mould.merge says which cells become one.

The grid of a mould is as fine as that of the part over the whole height, width and depth of the part, which the steel needs only near the cavity. Away from cavity and channels, blocks of
2 x 2 x 2 cells become one cell, blocks of such blocks again one, and so on; in directions in which the cells are long already they wait until the others have caught up. A cell then has up
to four neighbours on a face, so the couplings are kept as lists: those of cell i are start[i] .. start[i + 1]. The blocks for multigrid are made in the same way, over the cavity too.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import warp as wp
from scipy.sparse import coo_matrix

from ..mould import PART, STEEL, Cells, Mould, _widths, faces

F, D = wp.float32, wp.float64
AF, AD, AI = wp.array(dtype=F), wp.array(dtype=D), wp.array(dtype=wp.int32)
W1, W2 = 1.39, 0.56             # steps of the smoother for eigenvalues between 0.5 and 2, as in multigrid.py
LAST = 12                       # Gauss-Seidel sweeps on the coarsest level


# ---------------------------------------------------------------- couplings, and blocks of cells for multigrid


class Level(NamedTuple):
    start: np.ndarray       # (n + 1,) int32
    to: np.ndarray          # neighbours
    k: np.ndarray           # (2, couplings): W/K in the closed and in the empty mould
    film: np.ndarray        # (2, n): W/K to coolant and air
    cap: np.ndarray         # (2, n): J/K
    parent: np.ndarray | None
    child_start: np.ndarray | None      # the cells of the level above in each block
    child: np.ndarray | None


def _csr(i, j, k, n):
    """Couplings by row, those between the same cells added. k: complex, for two matrices with the same entries at once."""
    a = coo_matrix((k, (i, j)), (n, n)).tocsr()
    return a.indptr.astype(np.int32), a.indices.astype(np.int32), a.data


def _even(cells, a, b, k):
    """Where a cell touches several smaller ones, all of them pass the same heat per area, which follows from their mean temperature (Losasso, Fedkiw & Osher 2006). Otherwise a gradient along the
    face, which makes them warmer and colder than the middle of the large cell, would drive a flow through it and the block would conduct too well. Heat k_i (T_i - T) per small cell becomes
    k_i (sum of k_j T_j / K - T), which is a coupling of -k_i k_j / K between the small ones. Returns these. a, b: cells below and above every face of the grid."""
    la, lb = cells.level[a], cells.level[b]
    on = la != lb
    low = la[on] > lb[on]
    large, small = np.where(low, a[on], b[on]), np.where(low, b[on], a[on])
    W = coo_matrix((k[on], (2 * large.astype(np.int64) + low, small)), (2 * cells.n, cells.n)).tocsr()
    K = np.asarray(W.sum(1)).ravel()
    W.data /= np.sqrt(np.repeat(K, np.diff(W.indptr)))
    S = (W.T @ W).tocoo()
    off = S.row != S.col
    return S.row[off], S.col[off], -S.data[off]


def couplings(m: Mould, cells: Cells, part):
    """Per direction: cell, neighbour, W/K in the closed and (imaginary part) in the empty mould; every pair in both orders, and once per face of the grid. Then, for both moulds: film, pull, heat capacity per cell;
    and the faces between steel and plastic: cells of both, W/K, K/W of half the cell of steel."""
    kinds = [faces(m, **part, width=cells.width) if part else None, faces(m, width=cells.width)]
    pairs, film, wall = [], np.zeros((2, cells.n)), []
    d = [np.diff(e).reshape([-1 if i == ax else 1 for i in range(3)]) for ax, e in enumerate(m.edges)]
    for ax in range(3):
        n = m.kind.shape[ax]
        lo, hi = ((slice(None),) * ax + (s,) for s in (slice(None, -1), slice(1, None)))
        between = cells.of[lo] != cells.of[hi]
        k = np.zeros(between.shape, complex)
        for j, x in enumerate(kinds):
            if x is None:
                continue
            (c, active, _, _), at = x, lambda s: (slice(None),) * ax + (s,)
            inner = active[lo] & active[hi]
            C = c[ax][at(slice(1, n))]
            k += np.where(inner & between, C, 0.0) * (1 if j == 0 else 1j)
            edge = np.zeros(m.kind.shape)
            edge[at(0)] += np.where(active[at(0)], c[ax][at(0)], 0.0)
            edge[at(-1)] += np.where(active[at(-1)], c[ax][at(n)], 0.0)
            edge[lo] += np.where(active[lo] & ~active[hi], C, 0.0)
            edge[hi] += np.where(active[hi] & ~active[lo], C, 0.0)
            film[j] += cells.total(edge)
        on = between & (cells.of[lo] >= 0) & (cells.of[hi] >= 0) & (k != 0)
        a, b, k = cells.of[lo][on], cells.of[hi][on], k[on]
        i, j, more = _even(cells, a, b, k.imag)
        pairs.append((np.concatenate([a, b, i]), np.concatenate([b, a, j]), np.concatenate([k, k, more * (1 + 1j if part else 1j)])))
        if part:
            o = [i for i in range(3) if i != ax]
            half = np.broadcast_to(0.5 * d[ax] / m.k / (d[o[0]] * d[o[1]]), m.kind.shape)
            C = k.real
            for steel, plastic, h in ((a, b, half[lo][on]), (b, a, half[hi][on])):
                kind = cells.first(m.kind)
                i = (kind[steel] == STEEL) & (kind[plastic] == PART)
                wall.append((steel[i], plastic[i], C[i], h[i]))
    pull, cap = (np.stack([np.zeros(cells.n) if x is None else cells.total(x[q]) for x in kinds]) for q in (3, 2))
    return pairs, film, pull, cap, [np.concatenate(a) for a in zip(*wall)] if part else None


def hierarchy(cells: Cells, pairs, film, cap, smallest=200):
    """The cells and blocks of them, down to about `smallest`."""
    at, level, n, out = cells.at, cells.level.astype(int), cells.n, []
    parent = child_start = child = None
    for l in range(len(cells.lines)):
        rows = [_csr(*p, n) for p in pairs]
        i, j, k = (np.concatenate(x) for x in zip(*((np.repeat(np.arange(n, dtype=np.int32), np.diff(s)), t, v) for s, t, v in rows)))
        start, to, k = _csr(i, j, k, n)
        now = dict(start=start, to=to, k=np.stack([k.real, k.imag]).astype(np.float32), film=film, cap=cap, child_start=child_start, child=child)
        if n <= smallest or l == len(cells.lines) - 1:
            return [*out, Level(**now, parent=None)]
        # blocks of the next size; cells that are larger already stay as they are
        grid, up = cells.lines[l + 1], np.maximum(level, l + 1)
        shape = [len(a) for a in grid.first]
        b = [grid.of[ax][at[:, ax]] for ax in range(3)]
        key = (b[0].astype(np.int64) * shape[1] + b[1]) * shape[2] + b[2]
        seen = np.zeros(int(np.prod(shape, dtype=np.int64)), np.int32)
        seen[key] = 1
        number = np.cumsum(seen, dtype=np.int32) - 1
        parent, N = number[key], int(seen.sum())
        order = np.argsort(parent, kind="stable").astype(np.int32)
        child_start, child = np.concatenate([[0], np.cumsum(np.bincount(parent, minlength=N))]).astype(np.int32), order
        out.append(Level(**now, parent=parent))
        head = order[child_start[:-1]]
        at2, level2 = at[head].copy(), up[head]
        small = level[head] <= l
        at2[small] = np.stack([grid.first[ax][b[ax][head[small]]] for ax in range(3)], 1)
        new = []
        for ax, (s, t, v) in enumerate(rows):
            i = np.repeat(np.arange(n, dtype=np.int32), np.diff(s))
            I, J = parent[i], parent[t]
            on = I != J
            w, W = _widths(cells, at, level, ax), _widths(cells, at2, level2, ax)
            i, t, v, I, J = i[on], t[on], v[on], I[on], J[on]
            new.append((I, J, v * (w[i] + w[t]) / (W[I] + W[J])))            # the centres are further apart
        film, cap = (np.stack([np.bincount(parent, a, N) for a in x]) for x in (film, cap))
        pairs, at, level, n = new, at2, level2, N


@wp.func
def around(i: int, start: AI, to: AI, k: AF, x: AF) -> F:
    """Sum of k x over the neighbours."""
    s = F(0.0)
    for e in range(start[i], start[i + 1]):
        s += k[e] * x[to[e]]
    return s


@wp.func
def over(b: F, d: F) -> F:
    return wp.where(d > F(0.0), b / d, F(0.0))


@wp.kernel(enable_backward=False)
def diagonal(o: int, film: AF, cap: AF, own: AF, rate: AD, s: AF, d: AF):
    """own: sum of the couplings. rate: 1 / time step, or 0."""
    i = o + wp.tid()
    s[i] = film[i] + cap[i] * F(rate[0])
    d[i] = own[i] + s[i]


@wp.kernel(enable_backward=False)
def first(o: int, start: AI, to: AI, k: AF, d: AF, b: AF, x: AF):
    """Two smoothing steps from zero."""
    i = o + wp.tid()
    s = F(0.0)
    for e in range(start[i], start[i + 1]):
        s += k[e] * over(b[to[e]], d[to[e]])
    x[i] = F(W1 - W2 * W1) * over(b[i], d[i]) + F(W2) * over(b[i] + F(W1) * s, d[i])


@wp.kernel(enable_backward=False)
def restrict(o: int, child_start: AI, child: AI, start: AI, to: AI, k: AF, d: AF, b: AF, x: AF, out: AF):
    """What is left over, summed over the cells of each block."""
    j = o + wp.tid()
    s = F(0.0)
    for q in range(child_start[j], child_start[j + 1]):
        i = child[q]
        s += b[i] - d[i] * x[i] + around(i, start, to, k, x)
    out[j] = s


@wp.kernel(enable_backward=False)
def add(o: int, start: AI, to: AI, k: AF, d: AF, b: AF, x: AF, parent: AI, e: AF, y: AF):
    """Correction from the blocks, then one smoothing step."""
    i = o + wp.tid()
    y[i] = F(0.0)
    if d[i] > F(0.0):
        s = F(0.0)
        for q in range(start[i], start[i + 1]):
            j = to[q]
            s += k[q] * (x[j] + e[parent[j]])
        z = x[i] + e[parent[i]]
        y[i] = z + F(W2) * (b[i] - d[i] * z + s) / d[i]


@wp.kernel(enable_backward=False)
def smooth(o: int, start: AI, to: AI, k: AF, d: AF, b: AF, x: AF, y: AF):
    i = o + wp.tid()
    y[i] = x[i] + F(W1) * over(b[i] - d[i] * x[i] + around(i, start, to, k, x), d[i])


@wp.kernel(enable_backward=False)
def last(o: int, n: int, start: AI, to: AI, k: AF, d: AF, s: AF, b: AF, x: AF):
    """The coarsest level, by one thread. Each sweep also sets the mean from the sum of the equations, which the sweeps alone would find only slowly."""
    total = F(0.0)
    for i in range(n):
        x[i] = F(0.0)
        total += s[i]
    for r in range(LAST):
        left = F(0.0)
        for i in range(n):
            left += b[i] - s[i] * x[i]
        left = over(left, total)
        for i in range(n):
            if d[i] > F(0.0):
                x[i] = x[i] + left
        for i in range(n):
            x[i] = over(b[i] + around(i, start, to, k, x), d[i])
        for q in range(n):
            i = n - 1 - q
            x[i] = over(b[i] + around(i, start, to, k, x), d[i])


class Blocks:
    """Multigrid for one of the two matrices of `hierarchy`. setup() after a change of rate[0], then cycle(b, x). Both are recorded with Device.program by the caller."""

    def __init__(self, dev, levels: list[Level], which, rate, share: "Blocks | None" = None):
        self.dev, self.rate, self.levels = dev, rate, []
        for i, L in enumerate(levels):
            n, a = len(L.start) - 1, {}
            old = share.levels[i] if share else None
            for name in ("start", "to", "parent", "child_start", "child"):
                v = getattr(L, name)
                a[name] = old[name] if share else None if v is None else dev.array(v, wp.int32)
            k = L.k[which]
            own = np.bincount(np.repeat(np.arange(n), np.diff(L.start)), k, n)
            if not i:
                on = L.cap[which] > 0
                self.stiff = float((own[on] / L.cap[which][on]).max())             # 1/s: the condition number of a step is about 1 + 2 dt times this
            a |= {"n": n, "k": dev.array(k, F), "film": dev.array(L.film[which].astype(np.float32), F), "cap": dev.array(L.cap[which].astype(np.float32), F), "own": dev.array(own.astype(np.float32), F)}
            a |= {name: old[name] if share else dev.zeros(n, F) for name in ("s", "d", "y", "x", "b")}
            self.levels.append(a)
        self.fine = self.levels[0]

    def setup(self, fine_only=False):
        for L in self.levels[:1] if fine_only else self.levels:
            self.dev.run(diagonal, L["n"], [L["film"], L["cap"], L["own"], self.rate], [L["s"], L["d"]])

    def cycle(self, b, x, i=0):
        """x = one V-cycle for b, from zero."""
        run, L = self.dev.run, self.levels[i]
        A = [L[q] for q in ("start", "to", "k", "d")]
        if i == len(self.levels) - 1:
            run(last, 1, [L["n"], *A, L["s"], b], [x])
            return
        N = self.levels[i + 1]
        run(first, L["n"], [*A, b], [x])
        run(restrict, N["n"], [N["child_start"], N["child"], *A, b, x], [N["b"]])
        self.cycle(N["b"], N["x"], i + 1)
        run(add, L["n"], [*A, b, x, L["parent"], N["x"]], [L["y"]])
        run(smooth, L["n"], [*A, b, L["y"]], [x])
