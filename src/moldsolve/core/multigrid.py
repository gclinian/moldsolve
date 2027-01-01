"""Multigrid for scalar equations on the cells of a part, several right-hand sides with their own coefficients at once (e.g. the three velocity components).

    (d_c x_c) - sum over the six neighbours ( k x_neighbour ) = b_c ,     d_c = sum of the k + s_c

Coarse cells are blocks of 2 cells per direction with constant values; the couplings across a halved direction get the factor 1/2 that corrects the too stiff
steps. Smoothing is by Jacobi steps with Chebyshev weights. To save memory traffic, each kernel does as much as possible in one pass over the cells.
"""
import numpy as np
import warp as wp

from .device import Device
from .grid import Coarse

F = wp.float32
I = wp.array(dtype=wp.int32)
W1, W2 = 1.39, 0.56             # steps of the smoother for eigenvalues between 0.5 and 2
LAST = 12                       # Gauss-Seidel sweeps on the coarsest level


def _kernels(m):
    """Kernels for m equations. Coefficients of a cell in one vector: k towards xm, ym, zm (m each), then d (m)."""
    V = F if m == 1 else wp.types.vector(length=m, dtype=F)
    C = wp.types.vector(length=4 * m, dtype=F)
    AV, AC = wp.array(dtype=V), wp.array(dtype=C)
    tag = f"_{m}"

    if m == 1:
        @wp.func
        def zero() -> V:
            return F(0.0)

        @wp.func
        def k_(c: C, ax: int) -> V:
            return c[ax]

        @wp.func
        def inv(c: C) -> V:
            return wp.where(c[3] > F(0.0), F(1.0) / c[3], F(0.0))

        @wp.func
        def mul(a: V, b: V) -> V:
            return a * b

        @wp.func
        def ratio(a: V, b: V) -> V:
            return wp.where(b > F(0.0), a / b, F(0.0))

        @wp.func
        def where_on(c: C, x: V, a: V) -> V:
            return wp.where(c[3] > F(0.0), x + a, x)
    else:
        @wp.func
        def zero() -> V:
            return V()

        @wp.func
        def k_(c: C, ax: int) -> V:
            r = V()
            for a in range(m):
                r[a] = c[ax * m + a]
            return r

        @wp.func
        def ratio(a: V, b: V) -> V:
            r = V()
            for i in range(m):
                r[i] = wp.where(b[i] > F(0.0), a[i] / b[i], F(0.0))
            return r

        @wp.func
        def where_on(c: C, x: V, a: V) -> V:
            r = V()
            for i in range(m):
                r[i] = wp.where(c[3 * m + i] > F(0.0), x[i] + a[i], x[i])
            return r

        @wp.func
        def inv(c: C) -> V:
            r = V()
            for a in range(m):
                d = c[3 * m + a]
                r[a] = wp.where(d > F(0.0), F(1.0) / d, F(0.0))
            return r

        @wp.func
        def mul(a: V, b: V) -> V:
            return wp.cw_mul(a, b)

    @wp.func
    def around(i: int, c: AC, x: AV, nb: I, n: int) -> V:
        """Sum of k x over the neighbours."""
        ci = c[i]
        a, b, e = nb[i + n], nb[i + 3 * n], nb[i + 5 * n]
        return (mul(k_(ci, 0), x[nb[i]]) + mul(k_(c[a], 0), x[a]) + mul(k_(ci, 1), x[nb[i + 2 * n]]) + mul(k_(c[b], 1), x[b])
                + mul(k_(ci, 2), x[nb[i + 4 * n]]) + mul(k_(c[e], 2), x[e]))

    @wp.func
    def diag(c: C) -> V:
        return k_(c, 3)

    @wp.func
    def start_pair(i: int, ax: int, n: int, c: AC, b: AV, nb: I) -> V:
        lo, hi = nb[i + 2 * ax * n], nb[i + (2 * ax + 1) * n]
        return mul(k_(c[i], ax), mul(inv(c[lo]), b[lo])) + mul(k_(c[hi], ax), mul(inv(c[hi]), b[hi]))

    @wp.func
    def moved_pair(i: int, ax: int, n: int, c: AC, x: AV, parent: I, e: AV, nb: I) -> V:
        lo, hi = nb[i + 2 * ax * n], nb[i + (2 * ax + 1) * n]
        return mul(k_(c[i], ax), x[lo] + e[parent[lo]]) + mul(k_(c[hi], ax), x[hi] + e[parent[hi]])

    def first(o: int, n: int, c: AC, b: AV, nb: I, x: AV):
        """Two smoothing steps from zero."""
        i = o + wp.tid()
        ci = c[i]
        d = inv(ci)
        x1 = F(W1) * mul(d, b[i])
        s = start_pair(i, 0, n, c, b, nb) + start_pair(i, 1, n, c, b, nb) + start_pair(i, 2, n, c, b, nb)
        x[i] = x1 + F(W2) * mul(d, b[i] + F(W1) * s) - F(W2) * x1

    def restrict(o: int, n: int, nc: int, c: AC, b: AV, x: AV, nb: I, child: I, bc: AV):
        """Residual of the fine level, summed over the cells of each block."""
        j = o + wp.tid()
        s = zero()
        for q in range(8):
            i = child[j + q * nc]
            if i > 0:
                ci = c[i]
                s += b[i] - mul(diag(ci), x[i]) + around(i, c, x, nb, n)
        bc[j] = s

    def add(o: int, n: int, c: AC, b: AV, x: AV, nb: I, parent: I, e: AV, y: AV):
        """Correction from the coarse level, then one smoothing step."""
        i = o + wp.tid()
        ci = c[i]
        s = moved_pair(i, 0, n, c, x, parent, e, nb) + moved_pair(i, 1, n, c, x, parent, e, nb) + moved_pair(i, 2, n, c, x, parent, e, nb)
        z = x[i] + mul(mul(diag(ci), inv(ci)), e[parent[i]])           # cells that do not take part stay zero
        y[i] = z + F(W2) * mul(inv(ci), b[i] - mul(diag(ci), z) + s)

    def smooth(o: int, n: int, w: float, c: AC, b: AV, x: AV, nb: I, y: AV):
        i = o + wp.tid()
        y[i] = x[i] + w * mul(inv(c[i]), b[i] - mul(diag(c[i]), x[i]) + around(i, c, x, nb, n))

    def last(o: int, n: int, c: AC, s: AV, b: AV, nb: I, x: AV):
        """The coarsest level, by one thread. Each sweep also sets the mean from the sum of the equations: in a closed cavity only the compressibility fixes it, and
        the sweeps alone would never find it."""
        total = zero()
        for i in range(n):
            x[i] = zero()
            total += s[i]
        for k in range(LAST):
            left = zero()
            for i in range(1, n):
                left += b[i] - mul(s[i], x[i])
            left = ratio(left, total)
            for i in range(1, n):
                x[i] = where_on(c[i], x[i], left)
            for i in range(1, n):
                x[i] = mul(inv(c[i]), b[i] + around(i, c, x, nb, n))
            for r in range(1, n):
                i = n - r
                x[i] = mul(inv(c[i]), b[i] + around(i, c, x, nb, n))

    def coarse(o: int, nc: int, hx: float, hy: float, hz: float, c: AC, s: AV, child: I, cc: AC, sc: AV):
        """Couplings of the blocks. hx: 1/2 if x was halved, else 1."""
        j = o + wp.tid()
        half = wp.vec3f(hx, hy, hz)
        k = C()
        t = zero()
        for q in range(8):
            i = child[j + q * nc]
            if i > 0:
                t += s[i]
                ci = c[i]
                for ax in range(3):
                    if (q >> ax) & 1 == 0:          # cells on the low side carry the coupling to the block below
                        for a in range(m):
                            k[ax * m + a] += half[ax] * ci[ax * m + a]
        sc[j] = t
        cc[j] = k

    def sum_up(o: int, n: int, c: AC, s: AV, nb: I, out: AC):
        """d = sum of the couplings + s. Reads k only, so `out` may be the same array."""
        i = o + wp.tid()
        ci = c[i]
        d = s[i] + k_(ci, 0) + k_(ci, 1) + k_(ci, 2) + k_(c[nb[i + n]], 0) + k_(c[nb[i + 3 * n]], 1) + k_(c[nb[i + 5 * n]], 2)
        put(out, i, d)

    if m == 1:
        @wp.func
        def put(out: AC, i: int, d: V):
            out[i][3] = d
    else:
        @wp.func
        def put(out: AC, i: int, d: V):
            for a in range(m):
                out[i][3 * m + a] = d[a]

    names = dict(first=first, restrict=restrict, add=add, smooth=smooth, last=last, coarse=coarse, sum_up=sum_up)
    return V, C, {k: wp.Kernel(f, key=f"mg_{k}{tag}", module=wp.get_module(f"moldsolve.multigrid{tag}"), options={"enable_backward": False}) for k, f in names.items()}


class _Level:
    pass


class Multigrid:
    """Set the couplings of the finest level (`fine.c`, `fine.s`), call setup(), then cycle(b, x). Everything is recorded with Device.program by the caller."""

    def __init__(self, dev: Device, near, coarse: list[Coarse], m: int, share: "Multigrid | None" = None):
        self.dev, self.m = dev, m
        self.V, self.C, self.k = KERNELS[m]
        self.levels = []
        n = near.shape[1]
        for i in range(len(coarse) + 1):
            L = _Level()
            L.n = n if i == 0 else coarse[i - 1].n
            if share:
                S = share.levels[i]
                L.nb, L.parent, L.child = S.nb, S.parent, S.child
            else:
                L.nb = dev.array((near if i == 0 else coarse[i - 1].near).ravel(), wp.int32)
                L.parent = dev.array(coarse[i].parent, wp.int32) if i < len(coarse) else None
                L.child = dev.array(coarse[i - 1].child.ravel(), wp.int32) if i else None
            L.half = tuple(0.5 if a in coarse[i - 1].axes else 1.0 for a in range(3)) if i else None
            L.c, L.s = dev.zeros(L.n, self.C), dev.zeros(L.n, self.V)
            L.y = dev.zeros(L.n, self.V)
            L.x, L.b = (dev.zeros(L.n, self.V), dev.zeros(L.n, self.V)) if i else (None, None)
            self.levels.append(L)
        self.fine = self.levels[0]

    def setup(self):
        run = self.dev.run
        for i, L in enumerate(self.levels):
            if i:
                P = self.levels[i - 1]
                run(self.k["coarse"], L.n, [L.n, *L.half, P.c, P.s, L.child], [L.c, L.s])
            run(self.k["sum_up"], L.n, [L.n, L.c, L.s, L.nb], [L.c])

    def cycle(self, b, x, i=0):
        """x = one V-cycle for b, from zero."""
        run, L, k = self.dev.run, self.levels[i], self.k
        if i == len(self.levels) - 1:
            run(k["last"], 1, [L.n, L.c, L.s, b, L.nb], [x])
            return
        N = self.levels[i + 1]
        run(k["first"], L.n, [L.n, L.c, b, L.nb], [x])
        run(k["restrict"], N.n, [L.n, N.n, L.c, b, x, L.nb, N.child], [N.b])
        self.cycle(N.b, N.x, i + 1)
        run(k["add"], L.n, [L.n, L.c, b, x, L.nb, L.parent, N.x], [L.y])
        run(k["smooth"], L.n, [L.n, W1, L.c, b, L.y, L.nb], [x])


KERNELS = {m: _kernels(m) for m in (1, 3)}
