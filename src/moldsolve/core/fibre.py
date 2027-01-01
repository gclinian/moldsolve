"""Orientation of short fibres in Warp: it moves with the melt and turns with the flow in every cell. Equations and closure: moldsolve.fibre."""
import warp as wp

from ..fibre import Fibres, closure_table
from .feed import PORT
from .stokes import HELD, Grid, has, nbr

F, D, M3, V3 = wp.float32, wp.float64, wp.mat33f, wp.vec3f
V6 = wp.types.vector(length=6, dtype=F)
AB, AF, AD, AV, A6 = wp.array(dtype=wp.uint8), wp.array(dtype=F), wp.array(dtype=D), wp.array(dtype=wp.vec4d), wp.array(dtype=V6)
STEP = 0.25                 # change per substep: strain, and what interaction undoes
MOST = 400                  # substeps per step


@wp.struct
class Law:
    shape: F
    interaction: F
    slow: F
    table: AF
    n: int                  # intervals of the table


def make(dev, f: Fibres) -> Law:
    t, l = closure_table(), Law()
    l.shape, l.interaction, l.slow = f.shape, f.interaction, f.slow
    l.table, l.n = dev.array(t.ravel(), F), len(t) - 1
    return l


@wp.func
def full(a: V6) -> M3:
    return M3(a[0], a[3], a[4], a[3], a[1], a[5], a[4], a[5], a[2])


@wp.func
def six(m: M3) -> V6:
    return V6(m[0, 0], m[1, 1], m[2, 2], F(0.5) * (m[0, 1] + m[1, 0]), F(0.5) * (m[0, 2] + m[2, 0]), F(0.5) * (m[1, 2] + m[2, 1]))


@wp.func
def mixed(l: Law, a: F, b: F) -> F:
    """<p1^2 p2^2> from the two eigenvalues."""
    s = a + b
    if s < F(1e-7):
        return F(0.0)
    x, y = wp.min(s, F(1.0)) * F(l.n), a / s * F(l.n)
    i, j = wp.min(int(x), l.n - 1), wp.min(int(y), l.n - 1)
    x, y = x - F(i), y - F(j)
    k = i * (l.n + 1) + j
    t = (F(1.0) - x) * ((F(1.0) - y) * l.table[k] + y * l.table[k + 1]) + x * ((F(1.0) - y) * l.table[k + l.n + 1] + y * l.table[k + l.n + 2])
    return t * a * b / s


@wp.func
def across(l: Law, r: F, along: F, apart: F, h: F) -> F:
    """With slowed orientation the principal axes still turn at full speed (r), only the change along them (along) is slowed. Where two eigenvalues are equal, or closer than what
    the step h changes, the axes turn into the direction of the change within no time, and then all of it is slowed."""
    size = h * wp.sqrt(r * r + F(0.25) * along * along)
    return r * (l.slow + (F(1.0) - l.slow) * wp.min(F(1.0), F(0.5) * wp.abs(apart) / wp.max(size, F(1e-20))))


@wp.func
def turning(l: Law, A: M3, L: M3, h: F) -> M3:
    """dA/dt in a flow with the velocity gradient L[i, j] = dv_i / dx_j, for a step of the length h."""
    Q, d = wp.eig3(A)
    G = wp.transpose(Q) * L * Q                             # everything along the principal axes of A
    a0, a1, a2 = wp.max(d[0], F(0.0)), wp.max(d[1], F(0.0)), wp.max(d[2], F(0.0))
    m01, m02, m12 = mixed(l, a0, a1), mixed(l, a0, a2), mixed(l, a1, a2)
    e01, e02, e12 = F(0.5) * (G[0, 1] + G[1, 0]), F(0.5) * (G[0, 2] + G[2, 0]), F(0.5) * (G[1, 2] + G[2, 1])
    w01, w02, w12 = F(0.5) * (G[0, 1] - G[1, 0]), F(0.5) * (G[0, 2] - G[2, 0]), F(0.5) * (G[1, 2] - G[2, 1])
    e0, e1, e2 = G[0, 0], G[1, 1], G[2, 2]
    x, c = l.shape, F(2.0) * l.interaction * wp.sqrt(F(2.0) * (e0 * e0 + e1 * e1 + e2 * e2) + F(4.0) * (e01 * e01 + e02 * e02 + e12 * e12))
    r0 = F(2.0) * x * (e0 * a0 - (a0 - m01 - m02) * e0 - m01 * e1 - m02 * e2) + c * (F(1.0) - F(3.0) * a0)
    r1 = F(2.0) * x * (e1 * a1 - m01 * e0 - (a1 - m01 - m12) * e1 - m12 * e2) + c * (F(1.0) - F(3.0) * a1)
    r2 = F(2.0) * x * (e2 * a2 - m02 * e0 - m12 * e1 - (a2 - m02 - m12) * e2) + c * (F(1.0) - F(3.0) * a2)
    r01 = w01 * (a1 - a0) + x * e01 * (a0 + a1 - F(4.0) * m01)
    r02 = w02 * (a2 - a0) + x * e02 * (a0 + a2 - F(4.0) * m02)
    r12 = w12 * (a2 - a1) + x * e12 * (a1 + a2 - F(4.0) * m12)
    if l.slow < F(1.0):
        r01, r02, r12 = across(l, r01, r0 - r1, a0 - a1, h), across(l, r02, r0 - r2, a0 - a2, h), across(l, r12, r1 - r2, a1 - a2, h)
    k = l.slow
    return Q * M3(k * r0, r01, r02, r01, k * r1, r12, r02, r12, k * r2) * wp.transpose(Q)


@wp.func
def turned(l: Law, a: V6, L: M3, dt: F) -> V6:
    """Orientation after the time dt: midpoint rule, the trace kept at 1."""
    size = wp.sqrt(wp.ddot(L, L)) * (F(1.0) + F(9.0) * l.interaction)      # interaction brings A back to random at 6 C_I times the shear rate, which is at most sqrt(2) |L|
    if size * dt < F(1e-7):
        return a
    n = wp.min(int(size * dt / F(STEP)) + 1, MOST)
    h, A = dt / F(n), full(a)
    for _ in range(n):
        half = A + F(0.5) * h * turning(l, A, L, h)
        A = A + h * turning(l, half, L, h)
        A = A / wp.trace(A)
    return six(A)


@wp.func
def middle(g: Grid, x: AV, c: int, ax: int) -> D:
    """Velocity along ax in the middle of a cell."""
    return D(0.5) * (x[c][ax] + x[nbr(g, c, 2 * ax + 1)][ax])


@wp.func
def slope(g: Grid, st: AB, walls: AB, x: AV, c: int, a: int, b: int, r: D) -> F:
    """dv_a / dx_b in the middle of a cell. r: 1 / cell size along b. The melt sticks to the wall; across the front nothing is known, so the other side counts alone."""
    if a == b:
        return F((x[nbr(g, c, 2 * a + 1)][a] - x[c][a]) * r)
    v, s, n = middle(g, x, c, a), D(0.0), D(0.0)
    for side in range(2):
        q = nbr(g, c, 2 * b + side)
        way = D(2 * side - 1)
        if (int(walls[c]) >> (2 * b + side)) & 1:
            s -= way * D(2.0) * v * r
            n += D(1.0)
        elif q == 0:                                        # plane of symmetry
            n += D(1.0)
        elif has(st[q], 2) or has(st[q], 4):
            s += way * (middle(g, x, q, a) - v) * r
            n += D(1.0)
    return F(s / wp.max(n, D(1.0)))


@wp.kernel(enable_backward=False)
def turn(o: int, g: Grid, st: AB, walls: AB, l: Law, x: AV, dt: AD, A: A6):
    c = o + wp.tid()
    if has(st[c], 2) and A[c][0] + A[c][1] + A[c][2] > F(0.5):
        L = M3(slope(g, st, walls, x, c, 0, 0, g.rx), slope(g, st, walls, x, c, 0, 1, g.ry), slope(g, st, walls, x, c, 0, 2, g.rz),
               slope(g, st, walls, x, c, 1, 0, g.rx), slope(g, st, walls, x, c, 1, 1, g.ry), slope(g, st, walls, x, c, 1, 2, g.rz),
               slope(g, st, walls, x, c, 2, 0, g.rx), slope(g, st, walls, x, c, 2, 1, g.ry), slope(g, st, walls, x, c, 2, 2, g.rz))
        A[c] = turned(l, A[c], L, F(dt[0]))


@wp.func
def through(g: Grid, x: AV, c: int, ax: int) -> D:
    """Share of a cell that flows through its lower face per second."""
    if ax == 0:
        return x[c][0] * g.rx
    if ax == 1:
        return x[c][1] * g.ry
    return x[c][2] * g.rz


@wp.kernel(enable_backward=False)
def carry(o: int, g: Grid, st: AB, x: AV, f: AD, share: AD, par: AD, inlet: A6, A: A6, An: A6):
    """Upwind step with the same flows as the melt (fill.transport). A cell that no melt has reached has the orientation 0."""
    c = o + wp.tid()
    a = A[c]
    if has(st[c], HELD | PORT):
        a = inlet[c]
    elif has(st[c], 1):
        s, out, got = V6(), D(0.0), F(0.0)
        for ax in range(3):
            for side in range(2):
                q = nbr(g, c, 2 * ax + side)
                fl = D(0.0)
                if side == 0:
                    fl = through(g, x, c, ax) * par[1]
                else:
                    fl = -through(g, x, q, ax) * par[1]
                if fl < D(0.0):
                    out -= fl * share[c]
                elif fl > D(0.0) and A[q][0] + A[q][1] + A[q][2] > F(0.5):
                    w = F(fl * share[q])
                    s += w * A[q]
                    got += w
        if got > F(0.0):
            w = F(0.0)
            if a[0] + a[1] + a[2] > F(0.5):
                w = F(wp.max(f[c] - out, D(0.0)))
            a = (w * a + s) / (w + got)
    An[c] = a


@wp.kernel(enable_backward=False)
def inherit(o: int, g: Grid, st: AB, f: AD, A: A6, An: A6):
    """Cells that got their first melt when full neighbours passed on what they could not hold."""
    c = o + wp.tid()
    a = A[c]
    if has(st[c], 1) and f[c] > D(0.0) and a[0] + a[1] + a[2] < F(0.5):
        s, n = V6(), F(0.0)
        for side in range(6):
            q = nbr(g, c, side)
            if A[q][0] + A[q][1] + A[q][2] > F(0.5):
                s += A[q]
                n += F(1.0)
        if n > F(0.0):
            a = s / n
    An[c] = a
