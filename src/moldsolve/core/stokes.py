"""Creeping flow on the numbered cells of a part: velocities on faces, pressure in cells, one vector (u, v, w, p) per cell.

    A v + vol grad p = f ,      vol div v + S p = b        in cells that are full of melt

The same equations as moldsolve.reference.flow3d, with a new solver:
- outer iteration: generalised conjugate residuals, which keeps the last few directions only (two do as well as twenty here)
- preconditioner: one multigrid cycle for the three velocity components; a pressure equation whose mobility is the velocity that a unit force would cause,
  also found by multigrid, so walls may lie in any direction; and a local viscous term for pressures that vary from cell to cell.
The preconditioner and the stored directions are in single precision, the solution and the residual in double.
"""
import math

import numpy as np
import warp as wp

from .device import Device
from .grid import CAVITY, Numbering
from .multigrid import KERNELS, Multigrid

F, D = wp.float32, wp.float64
V4, V3, VF4 = wp.vec4d, wp.vec3f, wp.vec4f
AI, AF, AD = wp.array(dtype=wp.int32), wp.array(dtype=F), wp.array(dtype=D)
AV, AV3, AVF, AB = wp.array(dtype=V4), wp.array(dtype=V3), wp.array(dtype=VF4), wp.array(dtype=wp.uint8)
CV, CP = KERNELS[3][1], KERNELS[1][1]
ACV, ACP = wp.array(dtype=CV), wp.array(dtype=CP)
PART, FULL, HELD = 1, 2, 4              # bits of `state`: in the cavity; pressure unknown; pressure given
GROWTH = 1e3              # square of how much larger the terms of the equations may get within one solution before that counts as an error
KEEP, MANY = 2, 12                      # directions kept by the outer iteration, usually and after it got stuck
PATIENCE = 24                           # iterations with few directions before it takes many
STUCK = 0.02                            # a step that lowers the residual by less than 1 % counts as stuck
SUMS = {KEEP: 8, MANY: 16}              # length of the vectors that collect sums


@wp.struct
class Grid:
    n: int
    nb: AI                  # neighbours xm, xp, ym, yp, zm, zp, one after the other
    rx: D                   # 1 / cell size
    ry: D
    rz: D
    vol: D


@wp.func
def nbr(g: Grid, c: int, side: int) -> int:
    return g.nb[c + side * g.n]


@wp.func
def has(s: wp.uint8, bit: int) -> bool:
    return (int(s) & bit) != 0


@wp.func
def moves(a: wp.uint8, b: wp.uint8) -> bool:
    """A face moves if both its cells belong to the cavity and at least one is full."""
    return has(a, 1) and has(b, 1) and (has(a, 2) or has(b, 2))


@wp.func
def face(g: Grid, st: AB, c: int, ax: int) -> bool:
    return moves(st[c], st[nbr(g, c, 2 * ax)])


# ---------------------------------------------------------------- operator


@wp.kernel(enable_backward=False)
def edge_viscosity(o: int, g: Grid, st: AB, eta: AF, factor: AV3, W: AV3):
    """Viscosity times volume on the edges xy, xz, yz, with the wall factor."""
    c = o + wp.tid()
    x, y, z = nbr(g, c, 0), nbr(g, c, 2), nbr(g, c, 4)
    e0 = F(0.0)
    if has(st[c], 2):
        e0 = eta[c]
    ex, ey, ez, exy, exz, eyz = full_eta(st, eta, x), full_eta(st, eta, y), full_eta(st, eta, z), full_eta(st, eta, nbr(g, x, 2)), full_eta(st, eta, nbr(g, x, 4)), full_eta(st, eta, nbr(g, y, 4))
    # a diagonal neighbour may only be reachable the other way round
    if nbr(g, x, 2) == 0:
        exy = full_eta(st, eta, nbr(g, y, 0))
    if nbr(g, x, 4) == 0:
        exz = full_eta(st, eta, nbr(g, z, 0))
    if nbr(g, y, 4) == 0:
        eyz = full_eta(st, eta, nbr(g, z, 2))
    s = F(0.25) * F(g.vol)
    W[c] = V3(s * factor[c][0] * (e0 + ex + ey + exy), s * factor[c][1] * (e0 + ex + ez + exz), s * factor[c][2] * (e0 + ey + ez + eyz))


@wp.kernel(enable_backward=False)
def edge_weights(o: int, g: Grid, st: AB, H: AV3, factor: AV3, W: AV3):
    """The same from viscosities that are known on the edges. An edge at the melt front counts for the full cells only."""
    c = o + wp.tid()
    a, b, e = nbr(g, c, 0), nbr(g, c, 2), nbr(g, c, 4)
    s = F(0.25) * F(g.vol)
    n0, na, nb_, ne = F(has(st[c], 2)), F(has(st[a], 2)), F(has(st[b], 2)), F(has(st[e], 2))
    dab, dae, dbe = nbr(g, a, 2), nbr(g, a, 4), nbr(g, b, 4)
    if dab == 0:
        dab = nbr(g, b, 0)
    if dae == 0:
        dae = nbr(g, e, 0)
    if dbe == 0:
        dbe = nbr(g, e, 2)
    W[c] = V3(s * factor[c][0] * H[c][0] * (n0 + na + nb_ + F(has(st[dab], 2))), s * factor[c][1] * H[c][1] * (n0 + na + ne + F(has(st[dae], 2))),
              s * factor[c][2] * H[c][2] * (n0 + nb_ + ne + F(has(st[dbe], 2))))


@wp.func
def full_eta(st: AB, eta: AF, c: int) -> F:
    if has(st[c], 2):
        return eta[c]
    return F(0.0)


@wp.func
def div_at(g: Grid, x: AV, c: int) -> D:
    return (x[nbr(g, c, 1)][0] - x[c][0]) * g.rx + (x[nbr(g, c, 3)][1] - x[c][1]) * g.ry + (x[nbr(g, c, 5)][2] - x[c][2]) * g.rz


@wp.func
def t_xy(g: Grid, x: AV, W: AV3, c: int) -> D:
    return D(W[c][0]) * ((x[c][0] - x[nbr(g, c, 2)][0]) * g.ry + (x[c][1] - x[nbr(g, c, 0)][1]) * g.rx)


@wp.func
def t_xz(g: Grid, x: AV, W: AV3, c: int) -> D:
    return D(W[c][1]) * ((x[c][0] - x[nbr(g, c, 4)][0]) * g.rz + (x[c][2] - x[nbr(g, c, 0)][2]) * g.rx)


@wp.func
def t_yz(g: Grid, x: AV, W: AV3, c: int) -> D:
    return D(W[c][2]) * ((x[c][1] - x[nbr(g, c, 4)][1]) * g.rz + (x[c][2] - x[nbr(g, c, 2)][2]) * g.ry)


@wp.func
def normal(g: Grid, st: AB, eta: AF, x: AV, dv: AD, third: D, c: int, ax: int, r: D) -> D:
    """Normal stress times volume minus pressure times volume."""
    if has(st[c], 2):
        return g.vol * (D(2.0) * D(eta[c]) * ((x[nbr(g, c, 2 * ax + 1)][ax] - x[c][ax]) * r - third * dv[c]) - x[c][3])
    return D(0.0)


@wp.kernel(enable_backward=False)
def divergence(o: int, g: Grid, st: AB, x: AV, dv: AD):
    c = o + wp.tid()
    d = D(0.0)
    if has(st[c], 2):
        d = div_at(g, x, c)
    dv[c] = d


@wp.func
def apply_at(g: Grid, st: AB, eta: AF, W: AV3, S: AF, third: D, x: AV, dv: AD, c: int) -> V4:
    """K x in cell c."""
    a, b, e = nbr(g, c, 0), nbr(g, c, 2), nbr(g, c, 4)
    me = st[c]
    ma, mb, me_ = moves(me, st[a]), moves(me, st[b]), moves(me, st[e])
    fu, fv, fw, fp = D(0.0), D(0.0), D(0.0), D(0.0)
    if ma or mb:
        t = t_xy(g, x, W, c)
        if ma:
            fu += (t - t_xy(g, x, W, nbr(g, c, 3))) * g.ry
        if mb:
            fv += (t - t_xy(g, x, W, nbr(g, c, 1))) * g.rx
    if ma or me_:
        t2 = t_xz(g, x, W, c)
        if ma:
            fu += (t2 - t_xz(g, x, W, nbr(g, c, 5))) * g.rz
        if me_:
            fw += (t2 - t_xz(g, x, W, nbr(g, c, 1))) * g.rx
    if mb or me_:
        t3 = t_yz(g, x, W, c)
        if mb:
            fv += (t3 - t_yz(g, x, W, nbr(g, c, 5))) * g.rz
        if me_:
            fw += (t3 - t_yz(g, x, W, nbr(g, c, 3))) * g.ry
    if ma:
        fu += (normal(g, st, eta, x, dv, third, a, 0, g.rx) - normal(g, st, eta, x, dv, third, c, 0, g.rx)) * g.rx
    if mb:
        fv += (normal(g, st, eta, x, dv, third, b, 1, g.ry) - normal(g, st, eta, x, dv, third, c, 1, g.ry)) * g.ry
    if me_:
        fw += (normal(g, st, eta, x, dv, third, e, 2, g.rz) - normal(g, st, eta, x, dv, third, c, 2, g.rz)) * g.rz
    if has(me, 2):
        fp = g.vol * (dv[c] + D(S[c]) * x[c][3])
    return V4(fu, fv, fw, fp)


@wp.kernel(enable_backward=False)
def residual(o: int, g: Grid, st: AB, eta: AF, W: AV3, S: AF, third: D, b: AV, x: AV, dv: AD, r: AV):
    """r = b - K x"""
    c = o + wp.tid()
    r[c] = b[c] - apply_at(g, st, eta, W, S, third, x, dv, c)


@wp.kernel(enable_backward=False)
def apply(o: int, g: Grid, st: AB, eta: AF, W: AV3, S: AF, third: D, x: AV, dv: AD, y: AV):
    c = o + wp.tid()
    y[c] = apply_at(g, st, eta, W, S, third, x, dv, c)


# ---------------------------------------------------------------- preconditioner


@wp.func
def moving(g: Grid, st: AB, c: int) -> V3:
    """1 for every low face of c that moves, else 0."""
    r = V3()
    for ax in range(3):
        if face(g, st, c, ax):
            r[ax] = F(1.0)
    return r


@wp.func
def couplings(g: Grid, st: AB, eta: AF, W: AV3, c: int, ax: int) -> V3:
    """Between the velocities of cell c and of its low neighbour along ax, for u, v, w. c may be any numbered cell."""
    r = wp.vec3d(g.rx, g.ry, g.rz)[ax]
    w = W[c]
    n = F(2.0) * full_eta(st, eta, nbr(g, c, 2 * ax)) * F(g.vol)
    q = F(r * r)
    if ax == 0:
        return q * V3(n, w[0], w[1])
    if ax == 1:
        return q * V3(w[0], n, w[2])
    return q * V3(w[1], w[2], n)


@wp.kernel(enable_backward=False)
def velocity_matrix(o: int, g: Grid, st: AB, eta: AF, W: AV3, C: ACV, s: AV3):
    """Couplings of each velocity component with itself. What leads to a face at rest goes to the diagonal."""
    c = o + wp.tid()
    here = moving(g, st, c)
    out, d = CV(), V3()
    if here[0] + here[1] + here[2] > F(0.0):
        for ax in range(3):
            k = couplings(g, st, eta, W, c, ax)
            kp = couplings(g, st, eta, W, nbr(g, c, 2 * ax + 1), ax)
            lo, hi = moving(g, st, nbr(g, c, 2 * ax)), moving(g, st, nbr(g, c, 2 * ax + 1))
            for a in range(3):
                out[ax * 3 + a] = k[a] * here[a] * lo[a]
                d[a] += here[a] * (k[a] * (F(1.0) - lo[a]) + kp[a] * (F(1.0) - hi[a]))
    C[c] = out
    s[c] = d


@wp.kernel(enable_backward=False)
def local_viscosity(o: int, g: Grid, st: AB, C: ACV, out: AF):
    """The viscosity that answers a pressure in one cell alone: from the resistance of its moving faces, which also feel the edges around. In a uniform melt it is
    the viscosity itself."""
    c = o + wp.tid()
    s = F(0.0)
    if has(st[c], 2):
        r = V3(F(g.rx), F(g.ry), F(g.rz))
        for ax in range(3):
            a, b = C[c][9 + ax], C[nbr(g, c, 2 * ax + 1)][9 + ax]
            if a > F(0.0):
                s += r[ax] * r[ax] / a
            if b > F(0.0):
                s += r[ax] * r[ax] / b
    e = F(0.0)
    if s > F(0.0):
        e = F(0.75) / (s * F(g.vol))
    out[c] = e


@wp.kernel(enable_backward=False)
def unit_force(o: int, g: Grid, st: AB, scale: F, b: AV3):
    c = o + wp.tid()
    b[c] = scale * moving(g, st, c)


@wp.kernel(enable_backward=False)
def improve_start(o: int, n: int, C: ACV, b: AV3, x: AV3, nb: AI, r: AV3):
    """r = b - A x for the velocity blocks."""
    i = o + wp.tid()
    c = C[i]
    a, e, h = nb[i + n], nb[i + 3 * n], nb[i + 5 * n]
    ca, ce, ch = C[a], C[e], C[h]
    q = V3()
    for k in range(3):
        q[k] = (b[i][k] - c[9 + k] * x[i][k] + c[k] * x[nb[i]][k] + ca[k] * x[a][k] + c[3 + k] * x[nb[i + 2 * n]][k] + ce[3 + k] * x[e][k]
                + c[6 + k] * x[nb[i + 4 * n]][k] + ch[6 + k] * x[h][k])
    r[i] = q


@wp.kernel(enable_backward=False)
def add3(o: int, a: AV3, b: AV3):
    i = o + wp.tid()
    b[i] = b[i] + a[i]


@wp.kernel(enable_backward=False)
def add_mobility(o: int, C: ACV, force: AV3, a: AV3, b: AV3):
    """Never less than with all neighbours at rest. Where a layer has just turned solid, a cycle that starts from the old mobility can go below zero, and with that the pressure equation
    would no longer be definite."""
    i = o + wp.tid()
    m = b[i] + a[i]
    for k in range(3):
        if force[i][k] > F(0.0) and C[i][9 + k] > F(0.0):
            m[k] = wp.max(m[k], force[i][k] / C[i][9 + k])
    b[i] = m


@wp.kernel(enable_backward=False)
def pressure_matrix(o: int, g: Grid, st: AB, eta: AF, S: AF, mob: AV3, share: F, C: ACP, s: AF):
    """-div( mobility grad ) + storage, per cell. Faces towards a cell of given pressure (melt front, held gate) go to the diagonal."""
    c = o + wp.tid()
    out, d = CP(), F(0.0)
    if has(st[c], 2):
        r = V3(F(g.vol * g.rx), F(g.vol * g.ry), F(g.vol * g.rz))
        for ax in range(3):
            lo, hi = nbr(g, c, 2 * ax), nbr(g, c, 2 * ax + 1)
            k, kp = mob[c][ax] * r[ax] * r[ax], mob[hi][ax] * r[ax] * r[ax]
            if has(st[lo], 2):
                out[ax] = k
            else:
                d += k
            if not has(st[hi], 2):
                d += kp
        sv = S[c] * F(g.vol)
        d += sv / (F(1.0) + sv * share * eta[c] / F(g.vol))
    C[c] = out
    s[c] = d


@wp.kernel(enable_backward=False)
def take_velocity(o: int, r: AV, q: AVF, par: AD, rv: AV3):
    """Right-hand side for the velocity cycle: the residual, or the last direction if the iteration is stuck."""
    c = o + wp.tid()
    if par[1] > D(0.0):
        rv[c] = V3(q[c][0], q[c][1], q[c][2])
    else:
        rv[c] = V3(F(r[c][0]), F(r[c][1]), F(r[c][2]))


@wp.kernel(enable_backward=False)
def take_pressure(o: int, g: Grid, st: AB, eta: AF, S: AF, share: F, r: AV, q: AVF, par: AD, v1: AV3, rest: AF, b: AF):
    """What is left of the mass balance after the velocity cycle."""
    c = o + wp.tid()
    a, d = F(0.0), F(0.0)
    if has(st[c], 2):
        rp = F(r[c][3])
        if par[1] > D(0.0):
            rp = q[c][3]
        a = rp - F(g.vol) * ((v1[nbr(g, c, 1)][0] - v1[c][0]) * F(g.rx) + (v1[nbr(g, c, 3)][1] - v1[c][1]) * F(g.ry) + (v1[nbr(g, c, 5)][2] - v1[c][2]) * F(g.rz))
        d = a / (F(1.0) + S[c] * share * eta[c])
    rest[c] = a
    b[c] = d


@wp.kernel(enable_backward=False)
def combine(o: int, g: Grid, st: AB, eta: AF, S: AF, share: F, v1: AV3, mob: AV3, phi: AF, rest: AF, z: AV):
    """v = v1 - mobility * vol * grad phi ,  p = phi + local viscous part"""
    c = o + wp.tid()
    m, v = mob[c], v1[c]
    me = F(0.0)
    if has(st[c], 2):
        me = phi[c]
    out = V4()
    for ax in range(3):
        if m[ax] != F(0.0):
            lo = nbr(g, c, 2 * ax)
            pl = F(0.0)
            if has(st[lo], 2):
                pl = phi[lo]
            out[ax] = D(v[ax]) - D(m[ax]) * D(me - pl) * wp.vec3d(g.rx, g.ry, g.rz)[ax] * g.vol
    if has(st[c], 2):
        loc = share * eta[c] / F(g.vol)
        sv = S[c] * F(g.vol)
        out[3] = D(me + loc / (F(1.0) + sv * loc) * (rest[c] - sv * me))
    z[c] = out


# ---------------------------------------------------------------- pressure: conjugate gradients with multigrid


@wp.kernel(enable_backward=False)
def cg_apply(o: int, n: int, C: ACP, x: AF, nb: AI, y: AF):
    i = o + wp.tid()
    c = C[i]
    a, b, e = nb[i + n], nb[i + 3 * n], nb[i + 5 * n]
    y[i] = c[3] * x[i] - (c[0] * x[nb[i]] + C[a][0] * x[a] + c[1] * x[nb[i + 2 * n]] + C[b][1] * x[b] + c[2] * x[nb[i + 4 * n]] + C[e][2] * x[e])


@wp.kernel(enable_backward=False)
def dots2(o: int, n: int, size: int, a: AF, b: AF, c: AF, d: AF, out: wp.array(dtype=wp.vec2d)):
    """Sums of a b and c d over block j."""
    j = o + wp.tid()
    s, t = D(0.0), D(0.0)
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s += D(a[i] * b[i])
        t += D(c[i] * d[i])
    out[j] = wp.vec2d(s, t)


@wp.kernel(enable_backward=False)
def total2(o: int, n: int, size: int, a: wp.array(dtype=wp.vec2d), out: wp.array(dtype=wp.vec2d)):
    j = o + wp.tid()
    s = wp.vec2d()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s += a[i]
    out[j] = s


@wp.kernel(enable_backward=False)
def cg_start(o: int, z: AF, p: AF, x: AF):
    i = o + wp.tid()
    p[i] = z[i]
    x[i] = F(0.0)


@wp.kernel(enable_backward=False)
def cg_step(o: int, s: wp.array(dtype=wp.vec2d), p: AF, Ap: AF, x: AF, r: AF):
    """s = (r z, p A p)"""
    i = o + wp.tid()
    a = F(0.0)
    if s[0][1] > D(0.0):
        a = F(s[0][0] / s[0][1])
    x[i] = x[i] + a * p[i]
    r[i] = r[i] - a * Ap[i]


@wp.kernel(enable_backward=False)
def cg_turn(o: int, s0: wp.array(dtype=wp.vec2d), s1: wp.array(dtype=wp.vec2d), z: AF, p: AF):
    """p = z + (new r z) / (old r z) p. s1[0][0] is the new one."""
    i = o + wp.tid()
    b = F(0.0)
    if s0[0][0] > D(0.0):
        b = F(s1[0][0] / s0[0][0])
    p[i] = z[i] + b * p[i]


# ---------------------------------------------------------------- outer iteration
# par: 0 = iterations so far, 1 = stuck, 2 = squared norm of the residual, 3 = weight of the momentum rows, 4 = weight of the mass rows, 5.. = last sums


@wp.func
def weigh(a: V4, b: V4, wv: D, wp_: D) -> D:
    return wv * (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) + wp_ * a[3] * b[3]


def _outer(keep: int):
    """Vector type and kernels of the outer iteration with `keep` directions."""
    V = wp.types.vector(length=SUMS[keep], dtype=D)
    AV_ = wp.array(dtype=V)

    def sums(o: int, n: int, size: int, par: AD, q: AV, r: AV, Q: AVF, out: AV_):
        """Products of the new direction q with the kept ones, with itself and with the residual; squared residual."""
        j = o + wp.tid()
        wv, wm = par[3], par[4]
        s = V()
        for i in range(j * size, wp.min((j + 1) * size, n)):
            a = q[i]
            for k in range(keep):
                s[k] += weigh(a, V4(Q[i + k * n]), wv, wm)
            s[keep] += weigh(a, a, wv, wm)
            s[keep + 1] += weigh(a, r[i], wv, wm)
            s[keep + 2] += weigh(r[i], r[i], wv, wm)
        out[j] = s

    def total(o: int, n: int, size: int, a: AV_, out: AV_):
        j = o + wp.tid()
        s = V()
        for i in range(j * size, wp.min((j + 1) * size, n)):
            s += a[i]
        out[j] = s

    def decide(o: int, s: AV_, par: AD):
        """Length of the new direction after making it orthogonal to the kept ones, and the step."""
        t = s[0]
        nn = t[keep]
        for k in range(keep):
            nn -= t[k] * t[k]
        nn = wp.max(nn, D(1e-12) * t[keep])
        step = D(0.0)
        if nn > D(0.0):
            step = t[keep + 1] / nn
        gain = step * t[keep + 1]                       # by how much the squared residual falls
        par[1] = D(0.0)
        if gain < D(STUCK) * t[keep + 2]:
            par[1] = D(1.0)
        par[2] = wp.max(t[keep + 2] - gain, D(0.0))
        par[0] = par[0] + D(1.0)
        par[5] = step
        par[6] = D(0.0)
        if nn > D(0.0):
            par[6] = D(1.0) / wp.sqrt(nn)
        for k in range(keep):
            par[7 + k] = t[k]

    def advance(o: int, n: int, par: AD, z: AV, q: AV, Z: AVF, Q: AVF, x: AV, r: AV, last: AVF):
        i = o + wp.tid()
        a, b = V4(z[i]), V4(q[i])
        for k in range(keep):
            a = a - par[7 + k] * V4(Z[i + k * n])
            b = b - par[7 + k] * V4(Q[i + k * n])
        x[i] = x[i] + par[5] * a
        r[i] = r[i] - par[5] * b
        slot = (int(par[0]) - 1) % keep
        unit = VF4(par[6] * b)
        Z[i + slot * n] = VF4(par[6] * a)
        Q[i + slot * n] = unit
        last[i] = unit

    module = wp.get_module(f"moldsolve.outer_{keep}")
    return V, {f.__name__: wp.Kernel(f, key=f"{f.__name__}_{keep}", module=module, options={"enable_backward": False}) for f in (sums, total, decide, advance)}


OUTER = {k: _outer(k) for k in SUMS}
V8 = VS = OUTER[KEEP][0]
AVS = wp.array(dtype=VS)
total = OUTER[KEEP][1]["total"]


@wp.kernel(enable_backward=False)
def norms(o: int, n: int, size: int, a: AV, b: AV, c: AV, out: AVS):
    """Squared sizes of block j: momentum and mass rows of a and of b, then the three parts of c that `driven` writes."""
    j = o + wp.tid()
    s = VS()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s[0] += a[i][0] * a[i][0] + a[i][1] * a[i][1] + a[i][2] * a[i][2]
        s[1] += a[i][3] * a[i][3]
        s[2] += b[i][0] * b[i][0] + b[i][1] * b[i][1] + b[i][2] * b[i][2]
        s[3] += b[i][3] * b[i][3]
        s[4] += c[i][0] * c[i][0]
        s[5] += c[i][1] * c[i][1]
        s[6] += c[i][2] * c[i][2]
    out[j] = s


@wp.kernel(enable_backward=False)
def pressure_force(o: int, g: Grid, st: AB, x: AV, b: AV, f: AV):
    """Forces of the pressure in x plus the outer forces b: what the momentum residual is measured by."""
    c = o + wp.tid()
    f[c] = forces_at(g, st, x, b, c)


@wp.func
def forces_at(g: Grid, st: AB, x: AV, b: AV, c: int) -> V4:
    out = V4()
    me = D(0.0)
    if has(st[c], 2):
        me = x[c][3]
    for ax in range(3):
        if face(g, st, c, ax):
            lo = nbr(g, c, 2 * ax)
            pl = D(0.0)
            if has(st[lo], 2):
                pl = x[lo][3]
            out[ax] = b[c][ax] - (me - pl) * wp.vec3d(g.rx, g.ry, g.rz)[ax] * g.vol
    return out


@wp.kernel(enable_backward=False)
def driven(o: int, g: Grid, st: AB, mob: AV3, q: AD, S: AF, p0: AD, f: AV, y: AV):
    """What can set the size of the mass balance: the source, the flow that the forces f would drive (divergence of mobility * force), and the stored volume."""
    c = o + wp.tid()
    d, a, b = D(0.0), D(0.0), D(0.0)
    if has(st[c], 2):
        for ax in range(3):
            hi = nbr(g, c, 2 * ax + 1)
            d += (D(mob[hi][ax]) * f[hi][ax] - D(mob[c][ax]) * f[c][ax]) * wp.vec3d(g.rx, g.ry, g.rz)[ax]
        a = q[c] * g.vol
        b = D(S[c]) * p0[c] * g.vol
    y[c] = V4(a, d * g.vol, b, D(0.0))


@wp.kernel(enable_backward=False)
def right_side(o: int, g: Grid, st: AB, q: AD, S: AF, p0: AD, held: AD, force: wp.array(dtype=wp.vec3d), x: AV, b: AV):
    """b from the volume source q (1/s), the storage and the pressure it is counted from, the pressure of held cells and outer forces. Masks x."""
    c = o + wp.tid()
    out, y = V4(), x[c]
    keep = V4()
    for ax in range(3):
        if face(g, st, c, ax):
            lo = nbr(g, c, 2 * ax)
            out[ax] = force[c][ax] - (held[c] - held[lo]) * wp.vec3d(g.rx, g.ry, g.rz)[ax] * g.vol
            keep[ax] = y[ax]
    if has(st[c], 2):
        out[3] = g.vol * (q[c] + D(S[c]) * p0[c])
        keep[3] = y[3]
    b[c] = out
    x[c] = keep


class Flow:
    """Solver for one part. Fill `state` (PART | FULL | HELD), `eta` and the source arrays, then call solve(). The solution stays in `x` and is the next start.
    H: array with the viscosities on the edges; without it they are means of `eta`."""

    def __init__(self, dev: Device, num: Numbering, levels, h, compressible=False, v_cycles=1, p_steps=1, H=None):
        self.dev, self.num, n = dev, num, num.n
        self.n, self.h, self.compressible = n, tuple(float(a) for a in h), compressible
        self.H, g = H, Grid()
        self.A = Multigrid(dev, num.near, levels, 3)
        self.P = Multigrid(dev, num.near, levels, 1, share=self.A)
        g.n, g.nb, g.vol = n, self.A.fine.nb, math.prod(self.h)
        g.rx, g.ry, g.rz = (1 / a for a in self.h)
        self.g, self.vol = g, math.prod(self.h)
        z = dev.zeros
        self.factor = dev.array(num.factor, V3)
        self.state = dev.array((num.kind == CAVITY).astype(np.uint8), wp.uint8)
        self.eta, self.S, self.local = z(n, F), z(n, F), z(n, F)
        self.q, self.p0, self.held, self.force = z(n), z(n), z(n), z(n, wp.vec3d)
        self.W, self.mob, self.rv, self.v1, self.v2, self.v3, self.dv = *(z(n, V3) for _ in range(6)), z(n)
        self.x, self.b, self.r, self.z, self.qk = (z(n, V4) for _ in range(5))
        self.last, self.kept = z(n, VF4), {}
        self.rest, self.pb, self.pz, self.pp, self.pAp, self.phi = (z(n, F) for _ in range(6))
        self.par = z(7 + MANY)
        self.block = dev.block
        sizes, m = [], n
        while True:
            m = (m + self.block - 1) // self.block
            sizes.append(m)
            if m == 1:
                break
        self.sizes = sizes
        self.part, self.part2 = [z(m, VS) for m in sizes], [[z(m, wp.vec2d) for m in sizes] for _ in range(2)]
        self.third = 1 / 3 if compressible else 0.0
        self.share = (4 / 3) if compressible else 2.0
        self.v_cycles, self.p_steps = v_cycles, p_steps
        self._programs()

    def _sum(self, kernel, args):
        blocks = self.dev.blocks
        blocks(kernel, self.n, self.block, args, [self.part[0]])
        for a, b, m in zip(self.part, self.part[1:], self.sizes):
            blocks(total, m, self.block, [a], [b])
        return self.part[-1]

    def _sum2(self, a, b, c, d, slot):
        blocks, part = self.dev.blocks, self.part2[slot]
        blocks(dots2, self.n, self.block, [a, b, c, d], [part[0]])
        for x, y, m in zip(part, part[1:], self.sizes):
            blocks(total2, m, self.block, [x], [y])
        return part[-1]

    def _precondition(self):
        run, n, g = self.dev.run, self.n, self.g
        run(take_velocity, n, [self.r, self.last, self.par], [self.rv])
        self.A.cycle(self.rv, self.v1)
        for _ in range(self.v_cycles - 1):
            run(improve_start, n, [n, self.A.fine.c, self.rv, self.v1, g.nb], [self.v2])
            self.A.cycle(self.v2, self.v3)
            run(add3, n, [self.v3], [self.v1])
        run(take_pressure, n, [g, self.state, self.local, self.S, self.share, self.r, self.last, self.par, self.v1], [self.rest, self.pb])
        self._pressure()
        run(combine, n, [g, self.state, self.local, self.S, self.share, self.v1, self.mob, self.phi, self.rest], [self.z])

    def _pressure(self):
        run, n, P = self.dev.run, self.n, self.P
        if self.p_steps == 1:
            P.cycle(self.pb, self.phi)
            return
        P.cycle(self.pb, self.pz)
        run(cg_start, n, [self.pz], [self.pp, self.phi])
        for k in range(self.p_steps):
            run(cg_apply, n, [n, P.fine.c, self.pp, P.fine.nb], [self.pAp])
            s = self._sum2(self.pb, self.pz, self.pp, self.pAp, k % 2)
            if k:
                pass
            run(cg_step, n, [s, self.pp, self.pAp], [self.phi, self.pb])
            if k < self.p_steps - 1:
                P.cycle(self.pb, self.pz)
                s1 = self._sum2(self.pb, self.pz, self.pz, self.pz, 1 - k % 2)
                run(cg_turn, n, [s, s1, self.pz], [self.pp])

    def _programs(self):
        dev, run, n, g = self.dev, self.dev.run, self.n, self.g

        def setup():
            if self.H is None:
                run(edge_viscosity, n, [g, self.state, self.eta, self.factor], [self.W])
            else:
                run(edge_weights, n, [g, self.state, self.H, self.factor], [self.W])
            run(velocity_matrix, n, [g, self.state, self.eta, self.W], [self.A.fine.c, self.A.fine.s])
            self.A.setup()
            run(local_viscosity, n, [g, self.state, self.A.fine.c], [self.local])

        def mobility():
            """One more cycle for the velocity under a unit force."""
            run(unit_force, n, [g, self.state, 1.0], [self.rv])
            run(improve_start, n, [n, self.A.fine.c, self.rv, self.mob, g.nb], [self.v1])
            self.A.cycle(self.v1, self.rv)
            run(unit_force, n, [g, self.state, 1.0], [self.v1])
            run(add_mobility, n, [self.A.fine.c, self.v1, self.rv], [self.mob])

        def pressure():
            run(pressure_matrix, n, [g, self.state, self.local, self.S, self.mob, self.share], [self.P.fine.c, self.P.fine.s])
            self.P.setup()
            run(right_side, n, [g, self.state, self.q, self.S, self.p0, self.held, self.force], [self.x, self.b])

        def first():
            run(divergence, n, [g, self.state, self.x], [self.dv])
            run(residual, n, [g, self.state, self.eta, self.W, self.S, self.third, self.b, self.x, self.dv], [self.r])
            self._sum(norms, [self.r, self.r, self.r])

        def sizes():
            """Forces of the present pressure and the flow they would drive."""
            run(pressure_force, n, [g, self.state, self.x, self.b], [self.z])
            run(driven, n, [g, self.state, self.mob, self.q, self.S, self.p0, self.z], [self.qk])
            self._sum(norms, [self.z, self.b, self.qk])

        self.do = {k: dev.program(f) for k, f in dict(setup=setup, mobility=mobility, pressure=pressure, first=first, sizes=sizes).items()}

    def _steps(self, keep):
        """The iteration that keeps `keep` directions, with its memory (made when it is first needed)."""
        if keep not in self.kept:
            dev, run, n, g = self.dev, self.dev.run, self.n, self.g
            V, k = OUTER[keep]
            Z, Q = (dev.zeros(keep * n, VF4) for _ in range(2))
            part = self.part if keep == KEEP else [dev.zeros(m, V) for m in self.sizes]

            def step():
                self._precondition()
                run(divergence, n, [g, self.state, self.z], [self.dv])
                run(apply, n, [g, self.state, self.eta, self.W, self.S, self.third, self.z, self.dv], [self.qk])
                dev.blocks(k["sums"], n, self.block, [self.par, self.qk, self.r, Q], [part[0]])
                for a, b, m in zip(part, part[1:], self.sizes):
                    dev.blocks(k["total"], m, self.block, [a], [b])
                run(k["decide"], 1, [part[-1]], [self.par])
                run(k["advance"], n, [n, self.par, self.z, self.qk, Z, Q], [self.x, self.r, self.last])
            self.kept[keep] = Z, Q, dev.program(step)
        return self.kept[keep]

    def solve(self, tol=1e-4, maxiter=60, fresh=False, mobility_cycles=2, drop=0.0, most=math.inf):
        """Returns (iterations, relative residual). `tol` refers to the residual of momentum and mass together, each relative to what drives it.
        With `drop` it is enough to lower the first residual by that factor, if it is then below `most`. `ok` says afterwards whether it came below `most` or, without that, `tol`."""
        do, par, keep = self.do, np.zeros(7 + MANY), KEEP
        do["setup"]()
        if fresh:
            self.mob.zero_()
            self.x.zero_()
        for _ in range(mobility_cycles + 2 * fresh):
            do["mobility"]()
        do["pressure"]()
        it, self.log, first, last, again = 0, [], None, math.inf, False
        for round_ in range(6):
            if round_ == 0 and fresh:           # first guess: the preconditioner alone, which also sets the scale of the momentum rows
                wp.copy(self.r, self.b)
                par[:] = 0
                self.par.assign(par)
                self._guess()
            do["sizes"]()
            a = self.part[-1].numpy()[0]
            size_v, size_p = max(a[0], 1e-10 * a[2]), a[4]
            if self.compressible or a[2] > 0 or a[4] == 0:
                size_p = max((math.sqrt(a[4]) + math.sqrt(a[5])) ** 2, 1e-10 * a[6])
            first = first or (size_v, size_p)   # a solution that runs away would make its own residual look small
            size_v, size_p = min(size_v, GROWTH * first[0]), min(size_p, GROWTH * first[1])
            par[:] = 0
            par[3], par[4] = 1 / max(size_v, 1e-300), 1 / max(size_p, 1e-300)
            self.par.assign(par)
            Z, Q, step = self._steps(keep)
            Z.zero_(), Q.zero_()
            do["first"]()
            s = self.part[-1].numpy()[0]
            rr = par[3] * s[0] + par[4] * s[1]
            if round_ == 0:
                tol = max(tol, min(drop * math.sqrt(rr), most)) if math.isfinite(rr) else tol
            self.ok = not rr > (1.02 * (max(tol, most) if math.isfinite(most) else tol)) ** 2
            if not again and not fresh and not rr <= 4 * last:
                # A few cells at the front that hardly hang on to the rest can be driven off by rounding errors. From zero, with more directions, they are not.
                again, keep, last, first = True, MANY, math.inf, None
                self.x.zero_()
                wp.copy(self.r, self.b)
                par[:] = 0
                self.par.assign(par)
                self._guess()
                maxiter += it
                continue
            last = rr
            if not rr > tol**2 or it >= maxiter:
                break
            goal = (0.9 * tol) ** 2
            self.log.append((it, math.sqrt(rr)))
            stuck = 0
            while rr > goal and it < maxiter:
                step()
                _, now, rr = self.par.numpy()[:3]
                it, stuck = it + 1, stuck + 1 if now else 0
                if not math.isfinite(rr):
                    self.ok = False
                    return it, math.nan
                if keep == KEEP and (stuck == 3 or it == PATIENCE):     # two directions are the fastest, but not always enough
                    keep = MANY
                    break
        return it, math.sqrt(rr)

    def _guess(self):
        if "guess" not in self.do:
            self.do["guess"] = self.dev.program(self._precondition)
        self.do["guess"]()
        wp.copy(self.x, self.z)
