"""Packing and cooling in the mould on the numbered cells: compressible creeping flow with a held gate pressure, until ejection.

The mass in each cell is the conserved quantity. Every step solves momentum together with

    rho(p, T) V = m - dt * (net mass outflow)

for the new pressure, then moves mass and heat with the resulting velocity, so mass is conserved to rounding error and any mismatch with the equation of state is
corrected by the next step. Cells that shrink away from a full mould cannot hold tension: below zero pressure they become very soft, which stands for a void or a
sink mark.

With a glass (viscoelastic.Glass) the deviatoric stress has a memory: the melt viscosity plus Maxwell modes that relax fast above the glass transition and not at all
well below it. The solid is then elastic by itself and the stress in the mould comes out as well. Without a glass, solid cells get a constant viscosity.

A solid comes off the wall as soon as the wall would have to pull at it: across the wall the stress is never tensile. That contraction is kept as a strain of the cell
(`slack`) and closes again before any pressure builds up (see moldsolve.reference.pack3d, the same model on a full grid).

In the plane of the wall a solid keeps its place until ejection, except in the walls of `loose` (shape.columns): they contract there when the tension in them gets larger than
what friction on the mould can hold, which adds up from the nearest free end (`plane`). There is friction as long as the plastic is pressed on the steel, by its own pressure
and by the atmosphere. The reference does not have this.

An edge between two layers of cells carries one shear stress. So the stiffness of the two layers acts in series there, and melt between solid layers can still flow
when it is only one or two cells thick.
"""
import math
from typing import Any, Callable

import numpy as np
import warp as wp

from ..viscoelastic import YOUNG
from . import grid as gridmod
from . import pvt
from .crystal import Kinetics, capacity, on_edges, thicker
from .heat import Conduction
from .law import viscosity_at
from .pvt import Eos, heat_capacity, transition, volume_of, warming_by_pressure
from .rheo import Wall, heating, layers, rates, step2, viscosities
from .feed import CLOSE, PASSES, PORT
from .stokes import AB, AD, AF, AV, AV3, AVF, FULL, HELD, PART, V8, Flow, Grid, div_at, face, has, nbr, total

F, D = wp.float32, wp.float64
V3, V4 = wp.vec3f, wp.vec4d
A8 = wp.array(dtype=V8)
SOLID = 8
SOFT = 1e-6             # 1/Pa, compressibility below zero pressure: 1 % of missing volume shows as -0.01 MPa
PULL = 1e5              # Pa, tension across the wall at which a solid comes off it: one atmosphere (see moldsolve.reference.pack3d)
FIRM = 3.0              # times `cap`: largest viscosity on an edge next to melt. 3e8 Pa s under 1 MPa is a shear of 0.003 per second. More than that only spoils the single precision of the preconditioner
MAX_JUMP = 1e7          # Pa, largest change of the gate pressure in one step, unless the step is already dt0
AIR = 10.0              # W/m2K, from a part to still air around it, by convection and radiation
LN10 = math.log(10.0)


@wp.struct
class Solid:
    """Maxwell modes and their shift, and when a cell counts as solid."""
    on: int                 # 0: no relaxation data, solid cells have the viscosity `thick`
    modes: int
    G: wp.array(dtype=F)
    tau: wp.array(dtype=F)
    Tr: F
    C1: F
    C2: F
    C3: F
    s: F
    ages: int               # 1: the glass relaxes below its transition as well, more slowly the older it is (viscoelastic.Ageing)
    T_one: F
    decade: F
    least: F
    beat: F
    T_set: D                # K, at zero pressure; stress lasts below it
    thick: F                # Pa s
    cap: F                  # Pa s, largest viscosity of the melt law in parallel to the modes
    give: D                 # 1/Pa, how much the mould opens in z
    rigid: int              # 1: one mode that does not relax at all as long as the cell is solid, and is not there while it is melt
    crystals: Kinetics
    melt: AF                # share of the plastic that has not crystallised


@wp.func
def solid_below(e: Eos, m: Solid, p: D) -> D:
    t = transition(e, p) - e.later
    if m.on != 0:
        t = wp.max(t, m.T_set + D(m.s) * p)
    return t


@wp.func
def molten(m: Solid, c: int) -> D:
    """For pvt.volume_of."""
    if m.crystals.on != 0:
        return D(m.melt[c])
    return D(-1.0)


@wp.func
def is_solid(e: Eos, m: Solid, c: int, p: D, T: F) -> bool:
    if m.crystals.on != 0:
        return m.melt[c] <= F(1.0) - m.crystals.solid_at
    return D(T) < solid_below(e, m, p)


@wp.func
def density(e: Eos, m: Solid, solid: bool, empty: D, slack: D, p: D, T: D, melt: D) -> wp.vec2d:
    """Mass per volume of the undeformed cavity and its compressibility. An elastic solid can hold tension, melt cannot."""
    pos, neg = wp.max(p, D(0.0)), wp.min(p, D(0.0))
    firm = m.on != 0 and solid
    q = pos
    if firm:
        q = wp.max(p, D(-1e8))
    v = volume_of(e, q, T, melt)
    r, k = (D(1.0) + m.give * pos) / v[0], D(v[1])
    if p > D(0.0):
        k += m.give / (D(1.0) + m.give * pos)
    if p <= D(0.0) and not firm:
        r *= D(1.0) + D(SOFT) * neg
        k = D(SOFT) / (D(1.0) + D(SOFT) * neg)
    else:
        r *= D(1.0) - empty
    return wp.vec2d(r * (D(1.0) - slack), k)


@wp.func
def low(g: Grid, x: AV, c: int, ax: int) -> D:
    """Volume per time through the low face, per volume of a cell."""
    return x[c][ax] * wp.vec3d(g.rx, g.ry, g.rz)[ax]


@wp.func
def outflow(g: Grid, x: AV, m: AD, c: int) -> D:
    """Net outflow of mass per volume and time, upwind."""
    s = D(0.0)
    for ax in range(3):
        a, b = low(g, x, c, ax), low(g, x, nbr(g, c, 2 * ax + 1), ax)
        s += wp.max(b, D(0.0)) * m[c] + wp.min(b, D(0.0)) * m[nbr(g, c, 2 * ax + 1)]
        s -= wp.max(a, D(0.0)) * m[nbr(g, c, 2 * ax)] + wp.min(a, D(0.0)) * m[c]
    return s


@wp.func
def warming(e: Eos, s: Solid, c: int, T: F) -> F:
    """Heat capacity without the heat of crystallisation, if that is accounted for by itself."""
    if s.crystals.on != 0:
        return capacity(s.crystals, T, F(1.0) - s.melt[c])
    return heat_capacity(e, T)


@wp.kernel(enable_backward=False)
def begin(o: int, e: Eos, s: Solid, st: AB, T: AF, x: AV, m: AD, rc: AF, pn: AD, p: AD):
    c = o + wp.tid()
    rc[c] = F(m[c]) * warming(e, s, c, T[c])
    pn[c] = x[c][3]
    p[c] = x[c][3]


@wp.func
def phi(x: F) -> F:
    """(1 - exp(-x)) / x"""
    if x < F(1e-3):
        return F(1.0) - x * (F(0.5) - x / F(6.0))
    return (F(1.0) - wp.exp(-x)) / x


@wp.func
def clock(s: Solid, T: F, p: F, dt: F, age: F) -> F:
    """s at Tr that count for a time step, as Glass.clock. age: s, negative where the plastic has not set."""
    d = T - s.Tr - s.s * p
    la = wp.min(-s.C3 * d, F(LN10 * 80.0))
    if d > F(0.0):
        la = -F(LN10) * s.C1 * d / (s.C2 + d)
    r = wp.exp(wp.log(dt) - la)
    if s.ages != 0 and age >= F(0.0):
        Z = wp.max(s.least, wp.exp(F(LN10) * wp.min((T - s.T_one) / s.decade, F(2.0))))
        r = wp.max(r, s.beat * Z * wp.log(F(1.0) + dt / (age + F(YOUNG))))
    return r


@wp.kernel(enable_backward=False)
def relax(o: int, n: int, st: AB, s: Solid, T: AF, x: AV, par: AD, tf: AF, left: AF, eg: AF, N: AV3, es: AF, Ns: AV3):
    """For every mode the part of the stress that a step leaves, and the viscosity with which new strain adds to it. tf: when the cell has set."""
    c = o + wp.tid()
    on = has(st[c], FULL)
    dt = F(par[0])
    tot, ns = F(0.0), V3()
    if s.on == 0:
        if on and has(st[c], SOLID):
            tot = s.thick
        left[c] = F(0.0)
        eg[c] = tot
        N[c] = V3()
    else:
        age = F(-1.0)
        if has(st[c], SOLID):
            age = F(wp.max(par[2] - par[0] - D(tf[c]), D(0.0)))
        r = clock(s, T[c], F(wp.max(x[c][3], D(0.0))), dt, age)
        if s.rigid != 0:
            r = F(0.0)
            on = on and has(st[c], SOLID)
        for i in range(s.modes):
            k = c + i * n
            if on:
                y = r / s.tau[i]
                left[k] = wp.exp(-y)
                eg[k] = s.G[i] * dt * phi(y)
                N[k] = left[k] * N[k]
                tot += eg[k]
                ns += N[k]
            else:
                left[k] = F(0.0)
                eg[k] = F(0.0)
                N[k] = V3()
    es[c] = tot
    Ns[c] = ns


@wp.func
def four(g: Grid, c: int, a: int, b: int) -> wp.vec4i:
    """The cells around an edge: c, towards low a, towards low b, both."""
    return wp.vec4i(c, nbr(g, c, 2 * a), nbr(g, c, 2 * b), step2(g, c, 2 * a, 2 * b))


@wp.func
def pair(st: AB, v: AF, i: int, j: int, k: int) -> wp.vec2f:
    """Sum over the full ones of two cells, and their number. k: offset of the mode."""
    s = wp.vec2f()
    if has(st[i], FULL):
        s += wp.vec2f(v[i + k], F(1.0))
    if has(st[j], FULL):
        s += wp.vec2f(v[j + k], F(1.0))
    return s


@wp.func
def series(a: F, b: F) -> F:
    return F(2.0) * a * b / wp.max(a + b, F(1e-30))


@wp.func
def contrast(a: wp.vec2f, b: wp.vec2f) -> F:
    if a[1] == F(0.0) or b[1] == F(0.0):
        return F(0.0)
    return wp.abs(a[0] / a[1] - b[0] / b[1]) / wp.max(a[0] / a[1] + b[0] / b[1], F(1e-30))


@wp.kernel(enable_backward=False)
def relax_edges(o: int, n: int, modes: int, g: Grid, st: AB, left: AF, eg: AF, es: AF, S: AV3, K: AV3, Ks: AV3, Ss: AV3):
    """The same on the edges. Layers that lie behind each other carry one shear stress: stiffness in series, and the softer one relaxes it."""
    c = o + wp.tid()
    ks, ss = V3(), V3()
    for t in range(3):
        a = wp.max(t - 1, 0)
        b = wp.min(t + 1, 2)
        q = four(g, c, a, b)
        # halves of the edge on both sides of a plane normal to a (or b)
        al, ah, bl, bh = pair(st, es, q[1], q[3], 0), pair(st, es, q[0], q[2], 0), pair(st, es, q[2], q[3], 0), pair(st, es, q[0], q[1], 0)
        i0, i1, j0, j1 = q[1], q[3], q[0], q[2]
        if contrast(bl, bh) > contrast(al, ah):
            i0, i1, j0, j1 = q[2], q[3], q[0], q[1]
        for i in range(modes):
            k = i * n
            u, v = pair(st, eg, i0, i1, k), pair(st, eg, j0, j1, k)
            kk, part = F(0.0), F(0.0)
            if u[1] > F(0.0) and v[1] > F(0.0):
                ku, kv = u[0] / u[1], v[0] / v[1]
                kk = series(ku, kv)
                cu, cv = F(1.0) / wp.max(ku, F(1e-30)), F(1.0) / wp.max(kv, F(1e-30))
                part = (half_left(st, left, eg, i0, i1, k) * cu + half_left(st, left, eg, j0, j1, k) * cv) / (cu + cv)
            elif u[1] + v[1] > F(0.0):
                kk = (u[0] + v[0]) / (u[1] + v[1])
                if u[1] > F(0.0):
                    part = half_left(st, left, eg, i0, i1, k)
                else:
                    part = half_left(st, left, eg, j0, j1, k)
            set3(K, c + k, t, kk)
            set3(S, c + k, t, part * S[c + k][t])
            ks[t] += kk
            ss[t] += S[c + k][t]
    Ks[c] = ks
    Ss[c] = ss


@wp.func
def half_left(st: AB, left: AF, eg: AF, i: int, j: int, k: int) -> F:
    """Part of the stress that stays in two cells side by side. The stiffer one carries more of it."""
    a, b = F(0.0), F(0.0)
    if has(st[i], FULL):
        a += left[i + k] * eg[i + k]
        b += eg[i + k]
    if has(st[j], FULL):
        a += left[j + k] * eg[j + k]
        b += eg[j + k]
    return a / wp.max(b, F(1e-30))


@wp.func
def set3(a: AV3, i: int, k: int, x: F):
    v = V3(a[i])
    v[k] = x
    a[i] = v


@wp.func
def opening(s: Solid, p: D, pn: D, dt: D) -> F:
    """Strain rate in z that the yielding mould adds to what the velocities show."""
    return F(s.give * (wp.max(p, D(0.0)) - wp.max(pn, D(0.0))) / dt)


@wp.func
def deviator(g: Grid, x: AV, c: int, open_: F) -> V3:
    d = V3(F((x[nbr(g, c, 1)][0] - x[c][0]) * g.rx), F((x[nbr(g, c, 3)][1] - x[c][1]) * g.ry), F((x[nbr(g, c, 5)][2] - x[c][2]) * g.rz) + open_)
    m = (d[0] + d[1] + d[2]) / F(3.0)
    return d - V3(m, m, m)


@wp.func
def edge_stress(S: AV3, K: AV3, E: AVF, c: int, t: int) -> F:
    return S[c][t] + K[c][t] * E[c][t]


@wp.func
def in_cell(g: Grid, S: AV3, K: AV3, E: AVF, c: int, t: int) -> F:
    """Mean of the four edges of one kind around a cell."""
    a, b = wp.max(t - 1, 0), wp.min(t + 1, 2)
    return F(0.25) * (edge_stress(S, K, E, c, t) + edge_stress(S, K, E, nbr(g, c, 2 * a + 1), t) + edge_stress(S, K, E, nbr(g, c, 2 * b + 1), t)
                      + edge_stress(S, K, E, step2(g, c, 2 * a + 1, 2 * b + 1), t))


@wp.func
def resistance(Ad: V3, Ao: V3, e: F) -> F:
    """By how much the stress across the wall falls per rate of contraction: 4/3 of the stiffness in a wall, 1/3 in a rod. Nothing in a block, where a small number has to
    stand in; it leaves about 0.01 MPa."""
    return F(2.0) * wp.max(wp.dot(Ad, Ad) + F(2.0) * wp.dot(Ao, Ao) - F(1.0 / 3.0), F(0.05)) * e


@wp.kernel(enable_backward=False)
def let_go(o: int, g: Grid, st: AB, e: Eos, s: Solid, x: AV, E: AVF, T: AF, m: AD, empty: AF, slack: AD, drawn: AD, Ad: AV3, Ao: AV3, Ns: AV3, Ss: AV3, Ks: AV3, es: AF, pn: AD, par: AD,
           p: AD, rate: AD, across: AD):
    """Pressure and thickness of the solid cells that come off the wall, from their mass alone. Left to the flow solver, neighbouring layers would pass on to each other
    what each of them can do by itself, and drift."""
    c = o + wp.tid()
    r = D(0.0)
    sn = D(0.0)
    if has(st[c], FULL) and has(st[c], SOLID) and s.on != 0:
        dt = par[0]
        q = D(p[c])
        n = Ns[c] + F(2.0) * es[c] * deviator(g, x, c, opening(s, q, pn[c], dt))
        sn = D(wp.dot(Ad[c], n) + F(2.0) * (Ao[c][0] * in_cell(g, Ss, Ks, E, c, 0) + Ao[c][1] * in_cell(g, Ss, Ks, E, c, 1) + Ao[c][2] * in_cell(g, Ss, Ks, E, c, 2)))
        res = D(resistance(Ad[c], Ao[c], es[c]))
        want = m[c] - dt * outflow(g, x, m, c)
        y = D(q)
        for _ in range(5):
            v = (sn - y - D(PULL)) / res
            f = density(e, s, True, D(empty[c]), drawn[c] + slack[c] + v * dt, y, D(T[c]), molten(s, c))
            y = y - (f[0] - want) / (f[0] * (f[1] + dt / res / (D(1.0) - drawn[c] - slack[c] - v * dt)))
        if (sn - y - D(PULL)) / res > -slack[c] / dt:
            q = y
        r = wp.max((sn - q - D(PULL)) / res, -slack[c] / dt)
        p[c] = q
    rate[c] = r
    across[c] = sn


@wp.kernel(enable_backward=False)
def source(o: int, g: Grid, st: AB, e: Eos, s: Solid, x: AV, T: AF, m: AD, empty: AF, slack: AD, drawn: AD, Ad: AV3, Ao: AV3, es: AF, par: AD, p: AD, rate: AD, q: AD, S: AF, p0: AD):
    """Right-hand side and storage of the mass balance, linear around the pressure p."""
    c = o + wp.tid()
    a, b = D(0.0), F(0.0)
    if has(st[c], FULL):
        dt = par[0]
        solid = has(st[c], SOLID)
        f = density(e, s, solid, D(empty[c]), drawn[c] + slack[c] + rate[c] * dt, p[c], D(T[c]), molten(s, c))
        k = f[1]
        if solid and s.on != 0 and rate[c] > -slack[c] / dt:
            k += dt / D(resistance(Ad[c], Ao[c], es[c])) / (D(1.0) - drawn[c] - slack[c] - rate[c] * dt)
        extra = outflow(g, x, m, c) / m[c] - div_at(g, x, c)        # outflow is denser or lighter than the cell itself
        a = (D(1.0) - f[0] / m[c]) / dt - extra
        b = F(f[0] * k / (dt * m[c]))
    q[c] = a
    S[c] = b
    p0[c] = p[c]


@wp.func
def off_edge(g: Grid, st: AB, rate: AD, v: AF, Ao: AV3, c: int, t: int, k: int) -> F:
    """Shear stress from cells that come off an inclined wall."""
    a, b = wp.max(t - 1, 0), wp.min(t + 1, 2)
    q = four(g, c, a, b)
    s, n = F(0.0), F(0.0)
    for i in range(4):
        j = q[i]
        if has(st[j], PART):
            n += F(1.0)
            s -= F(2.0) * v[j + k] * F(rate[j]) * Ao[j][t]
    return s / wp.max(n, F(1.0))


@wp.kernel(enable_backward=False)
def old_stress(o: int, g: Grid, st: AB, s: Solid, factor: AV3, x: AV, pn: AD, p: AD, par: AD, rate: AD, Ad: AV3, Ao: AV3, es: AF, Ns: AV3, Ss: AV3, No: AV3, So: AV3):
    """What is left of the stress, with the contraction off the wall and the opening of the mould, but before this step's flow."""
    c = o + wp.tid()
    n, t = V3(), V3()
    if has(st[c], FULL):
        u = opening(s, p[c], pn[c], par[0])
        n = Ns[c] + F(2.0) * es[c] * (V3(-u / F(3.0), -u / F(3.0), F(2.0) * u / F(3.0)) - F(rate[c]) * (Ad[c] - V3(F(1.0 / 3.0), F(1.0 / 3.0), F(1.0 / 3.0))))
    for k in range(3):
        if factor[c][k] > F(0.0):
            t[k] = Ss[c][k] + off_edge(g, st, rate, es, Ao, c, k, 0)
    No[c] = n
    So[c] = t


@wp.func
def pull(g: Grid, st: AB, factor: AV3, So: AV3, c: int, t: int) -> D:
    """Shear stress of an edge times volume, as the operator of the flow weighs it."""
    a, b = wp.max(t - 1, 0), wp.min(t + 1, 2)
    q = four(g, c, a, b)
    n = F(0.0)
    for i in range(4):
        if has(st[q[i]], FULL):
            n += F(0.25)
    return D(So[c][t] * wp.sqrt(factor[c][t]) * n) * g.vol


@wp.kernel(enable_backward=False)
def stress_force(o: int, g: Grid, st: AB, factor: AV3, No: AV3, So: AV3, force: wp.array(dtype=wp.vec3d)):
    c = o + wp.tid()
    f = wp.vec3d()
    r = wp.vec3d(g.rx, g.ry, g.rz)
    for ax in range(3):
        if face(g, st, c, ax):
            f[ax] = -D(No[nbr(g, c, 2 * ax)][ax] - No[c][ax]) * r[ax] * g.vol
            for other in range(3):
                if other != ax:
                    t = ax + other - 1
                    f[ax] = f[ax] - (pull(g, st, factor, So, c, t) - pull(g, st, factor, So, nbr(g, c, 2 * other + 1), t)) * r[other]
    force[c] = f


@wp.kernel(enable_backward=False)
def join(o: int, g: Grid, st: AB, s: Solid, eta: AF, H: AV3, es: AF, Ks: AV3, p: AD, et: AF, Ht: AV3, x: AV):
    """Melt and solid together. Where all cells around an edge are solid the modes describe it, and the melt law only has to stay out of the way. The same goes for the thickening by
    crystals: once the plastic is an elastic solid, that carries the stress alone."""
    c = o + wp.tid()
    et[c] = eta[c]
    h = V3(H[c])
    thick = V3(F(1.0), F(1.0), F(1.0))
    if s.crystals.on != 0:
        if s.on == 0 or not has(st[c], SOLID):
            et[c] = et[c] * thicker(s.crystals, s.melt[c])
        thick = on_edges(s.crystals, g, st, s.melt, c)
    et[c] = wp.min(et[c], s.cap) + es[c]
    for t in range(3):
        a, b = wp.max(t - 1, 0), wp.min(t + 1, 2)
        q = four(g, c, a, b)
        melt = False
        for i in range(4):
            if has(st[q[i]], FULL) and not has(st[q[i]], SOLID):
                melt = True
        if melt or s.on == 0:
            h[t] = wp.min(h[t] * thick[t], FIRM * s.cap)
        if not melt:
            h[t] = wp.min(h[t], s.cap)
    Ht[c] = h + Ks[c]
    y = V4(x[c])
    y[3] = p[c]
    x[c] = y


@wp.kernel(enable_backward=False)
def stop_solid(o: int, g: Grid, st: AB, x: AV):
    """Start with the solid at rest. Otherwise the layers go on moving as in the last step, towards one cell in the middle that opens for all of them."""
    c = o + wp.tid()
    y = V4(x[c])
    for ax in range(3):
        if (has(st[c], SOLID) and has(st[c], FULL)) or (has(st[nbr(g, c, 2 * ax)], SOLID) and has(st[nbr(g, c, 2 * ax)], FULL)):
            y[ax] = D(0.0)
    x[c] = y


@wp.kernel(enable_backward=False)
def finish(o: int, n: int, modes: int, g: Grid, st: AB, e: Eos, s: Solid, factor: AV3, x: AV, E: AVF, H: AV3, eta: AF, eg: AF, K: AV3, rate: AD, Ad: AV3, Ao: AV3, pn: AD, par: AD,
           m: AD, et: AF, es: AF, slack: AD, N: AV3, S: AV3, T: AF, zz: AF):
    """Stress of the modes, heat of the flow and of compression, thickness."""
    c = o + wp.tid()
    dt = F(par[0])
    sz = F(0.0)
    if has(st[c], FULL):
        sz = F(2.0) * et[c] * deviator(g, x, c, F(0.0))[2]
    if s.on != 0:
        full = has(st[c], FULL)
        d = V3()
        if full:
            d = F(2.0) * (deviator(g, x, c, opening(s, x[c][3], pn[c], par[0])) - F(rate[c]) * (Ad[c] - V3(F(1.0 / 3.0), F(1.0 / 3.0), F(1.0 / 3.0))))
        for i in range(modes):
            k = i * n
            if full:
                N[c + k] = N[c + k] + eg[c + k] * d
                sz += N[c + k][2]
            t = V3(S[c + k])
            for j in range(3):
                if factor[c][j] > F(0.0):
                    t[j] = t[j] + K[c + k][j] * E[c][j] + off_edge(g, st, rate, eg, Ao, c, j, k)
            S[c + k] = t
        slack[c] = slack[c] + rate[c] * par[0]
        sz -= F(2.0) * es[c] * deviator(g, x, c, F(0.0))[2]
    zz[c] = sz
    if has(st[c], PART):
        cp = warming(e, s, c, T[c])
        h = F(0.0)
        if has(st[c], FULL):
            h = dt * heating(g, E, H, eta, c) / (F(m[c]) * cp)
        p = wp.max(x[c][3], D(0.0))
        t2 = D(T[c]) + D(h)
        T[c] = F(t2 + warming_by_pressure(volume_of(e, p, t2, molten(s, c)), D(cp), t2) * (p - wp.max(pn[c], D(0.0))))


@wp.struct
class Loose:
    """shape.Columns, with the cells by their number."""
    start: wp.array(dtype=int)
    cells: wp.array(dtype=int)
    normal: wp.array(dtype=int)
    free: wp.array(dtype=int)
    faces: wp.array(dtype=int)
    row_start: wp.array(dtype=int)
    row: wp.array(dtype=int)
    row_axis: wp.array(dtype=int)
    row_ends: wp.array(dtype=int)
    anchor: wp.array(dtype=int)
    friction: D             # coefficient


@wp.kernel(enable_backward=False)
def press(o: int, n: int, modes: int, w: Loose, st: AB, x: AV, N: AV3, push: AD):
    """Pressure between mould and wall, for every line of cells across the wall. The plastic lies on the steel without air between them, so the atmosphere presses it on until it comes off."""
    j = o + wp.tid()
    a = w.normal[j]
    s, count = D(0.0), D(0.0)
    for i in range(w.start[j], w.start[j + 1]):
        c = w.cells[i]
        t = F(0.0)
        for k in range(modes):
            t += N[c + k * n][a]
        s += x[c][3] - D(t)
        count += D(1.0)
    push[j] = wp.max(s / count + D(PULL), D(0.0))


@wp.kernel(enable_backward=False)
def grip(o: int, lines: int, g: Grid, w: Loose, push: AD, most: AD):
    """The force that friction can hold in a wall: what adds up from its free end, or from the nearer one of two. Nothing moves at the gate. In the unit of a sum of stresses over the cells of a line across."""
    j = o + wp.tid()
    b = w.row_axis[j]
    h = wp.vec3d(D(1.0) / g.rx, D(1.0) / g.ry, D(1.0) / g.rz)
    stuck = D(1e30)
    s = stuck
    if w.row_ends[j] & 1:
        s = D(0.0)
    for i in range(w.row_start[j], w.row_start[j + 1]):
        k = w.row[i]
        add = D(0.5) * w.friction * D(w.faces[k]) * push[k] * h[b] / h[w.normal[k]]
        if w.anchor[k] != 0:
            s = stuck
        s += add
        most[b * lines + k] = s
        s += add
    s = stuck
    if w.row_ends[j] & 2:
        s = D(0.0)
    for r in range(w.row_start[j + 1] - w.row_start[j]):
        k = w.row[w.row_start[j + 1] - 1 - r]
        add = D(0.5) * w.friction * D(w.faces[k]) * push[k] * h[b] / h[w.normal[k]]
        if w.anchor[k] != 0:
            s = stuck
        s += add
        most[b * lines + k] = wp.min(most[b * lines + k], s)
        s += add


@wp.func
def slide(f: D, most: D, c: D) -> D:
    """Strain that brings the force f down to what friction holds."""
    if f > most:
        return (most - f) / c
    if f < -most:
        return (-most - f) / c
    return D(0.0)


@wp.kernel(enable_backward=False)
def draw_in(o: int, n: int, lines: int, w: Loose, e: Eos, s: Solid, st: AB, T: AF, empty: AF, eg: AF, es: AF, par: AD, most: AD, x: AV, N: AV3, slack: AD, drawn: AD, plane: AV3):
    """A wall contracts in its plane inside the mould as far as friction lets it. One line of cells across the wall at a time; `plane` adds up the contraction along x, y and z, `drawn` its share of the volume."""
    j = o + wp.tid()
    a = w.normal[j]
    b, d = (a + 1) % 3, (a + 2) % 3
    dt = par[0]
    fb, fd, c1, c2, solid = D(0.0), D(0.0), D(0.0), D(0.0), D(0.0)
    for i in range(w.start[j], w.start[j + 1]):
        c = w.cells[i]
        if not has(st[c], FULL):
            return
        t = V3()
        for k in range(s.modes):
            t += N[c + k * n]
        p = x[c][3]
        fb += D(t[b]) - p
        fd += D(t[d]) - p
        if has(st[c], SOLID):
            solid += D(1.0)
        K = D(1.0) / density(e, s, has(st[c], SOLID), D(empty[c]), drawn[c] + slack[c], p, D(T[c]), molten(s, c))[1]
        G = D(es[c]) / dt
        q = K + D(4.0 / 3.0) * G
        c1 += D(4.0) * G * (K + G / D(3.0)) / q                 # stiffness in the plane while the thickness is free
        c2 += D(2.0) * G * (K - D(2.0 / 3.0) * G) / q
    if solid == D(0.0) or c1 < D(1e5):
        return
    mb, md = D(1e30), D(1e30)
    if w.free[j] & (1 << b):
        mb = most[b * lines + j]
    if w.free[j] & (1 << d):
        md = most[d * lines + j]
    z0 = plane[w.cells[w.start[j]]]
    eb, ed = D(0.0), D(0.0)
    for _ in range(12):                                         # both directions at once, each with the other one as it is
        eb = wp.min(slide(fb + c2 * ed, mb, c1), D(z0[b]))      # it cannot become longer than the cavity
        ed = wp.min(slide(fd + c2 * eb, md, c1), D(z0[d]))
    if eb == D(0.0) and ed == D(0.0):
        return
    for i in range(w.start[j], w.start[j + 1]):
        c = w.cells[i]
        y = V4(x[c])
        K = D(1.0) / density(e, s, has(st[c], SOLID), D(empty[c]), drawn[c] + slack[c], y[3], D(T[c]), molten(s, c))[1]
        G = D(es[c]) / dt
        ea = D(0.0)
        if has(st[c], SOLID):
            ea = -(K - D(2.0 / 3.0) * G) / (K + D(4.0 / 3.0) * G) * (eb + ed)
            y[3] = y[3] - K * (ea + eb + ed)
            x[c] = y
            slack[c] = slack[c] - ea
        m = (ea + eb + ed) / D(3.0)
        v, z = V3(), V3(plane[c])
        v[a] = F(ea - m)
        v[b] = F(eb - m)
        v[d] = F(ed - m)
        for k in range(s.modes):
            N[c + k * n] = N[c + k * n] + F(2.0) * eg[c + k * n] / F(dt) * v
        z[b] = z[b] - F(eb)
        z[d] = z[d] - F(ed)
        plane[c] = z
        drawn[c] = drawn[c] - eb - ed


@wp.kernel(enable_backward=False)
def fill_up(o: int, st: AB, e: Eos, s: Solid, x: AV, T: AF, empty: AF, slack: AD, drawn: AD, m: AD, par: AD, feed: AD):
    """Mass that the held cells must get per substep, apart from what flows through them. par[1]: number of substeps."""
    c = o + wp.tid()
    a = D(0.0)
    if has(st[c], HELD):
        a = (density(e, s, has(st[c], SOLID), D(empty[c]), drawn[c] + slack[c], x[c][3], D(T[c]), molten(s, c))[0] - m[c]) / par[1]
    feed[c] = a


@wp.kernel(enable_backward=False)
def move(o: int, g: Grid, st: AB, x: AV, m: AD, T: AF, shift: AV3, feed: AD, par: AD, T_in: AF, mn: AD, Tn: AF, got: AD):
    """Upwind step for mass and heat. feed: see fill_up; from a runner (core/feed.py) it is all that comes in."""
    c = o + wp.tid()
    if not has(st[c], PART):
        mn[c] = D(0.0)
        Tn[c] = T[c]
        return
    dt = par[0] / par[1]
    dm, e = D(0.0), D(0.0)                          # heat relative to T[c]
    for ax in range(3):
        for side in range(2):
            q = nbr(g, c, 2 * ax + side)
            fl = D(0.0)
            if side == 0:
                fl = low(g, x, c, ax) * dt
            else:
                fl = -low(g, x, q, ax) * dt
            if fl > D(0.0):
                fl *= m[q]
                e += fl * D(T[q] + shift[q][ax] - T[c])
            else:
                fl *= m[c]
                e += fl * D(shift[c][ax])
            dm += fl
    gain = D(0.0)
    if has(st[c], HELD):
        gain = feed[c] - dm
    elif has(st[c], PORT):
        gain = feed[c]
    if gain > D(0.0):
        e += gain * D(T_in[c] - T[c])
    v = m[c] + dm + gain
    mn[c] = v
    Tn[c] = T[c] + F(e / wp.max(v, D(1e-30)))
    got[c] = got[c] + gain


@wp.kernel(enable_backward=False)
def set_zero(o: int, a: AD):
    a[o + wp.tid()] = D(0.0)


@wp.kernel(enable_backward=False)
def freeze(o: int, st: AB, e: Eos, s: Solid, T: AF, x: AV, par: AD, empty: AF, pf: AF, tf: AF, stn: AB):
    """par[2]: time"""
    c = o + wp.tid()
    b = int(st[c])
    if (b & PART) != 0:
        p = wp.max(x[c][3], D(0.0))
        was, now = (b & SOLID) != 0, is_solid(e, s, c, p, T[c])
        if now and not was:
            empty[c] = F(wp.where(s.on != 0, D(SOFT) * wp.max(-x[c][3], D(0.0)), D(0.0)))
            pf[c] = F(p)
            tf[c] = F(par[2])
            b = b | SOLID
        if was and not now:
            empty[c] = F(0.0)
            pf[c] = F(wp.nan)
            tf[c] = F(wp.nan)
            b = b & ~SOLID
    stn[c] = wp.uint8(b)


@wp.kernel(enable_backward=False)
def drain(o: int, n: int, size: int, g: Grid, st: AB, x: AV, out: A8):
    """Largest outflow of a cell."""
    j = o + wp.tid()
    a = D(0.0)
    for c in range(j * size, wp.min((j + 1) * size, n)):
        if has(st[c], PART):
            b = D(0.0)
            for ax in range(3):
                b += wp.max(-low(g, x, c, ax), D(0.0)) + wp.max(low(g, x, nbr(g, c, 2 * ax + 1), ax), D(0.0))
            a = wp.max(a, b)
    out[j] = V8(a, D(0.0), D(0.0), D(0.0), D(0.0), D(0.0), D(0.0), D(0.0))


@wp.kernel(enable_backward=False)
def hold_gate(o: int, fed: AB, par: AD, st: AB, held: AD):
    """Gate cells that are not solid yet are held at the pressure par[3]; below zero the gate is shut."""
    c = o + wp.tid()
    b = int(st[c]) & SOLID
    p = D(0.0)
    if (int(st[c]) & PART) != 0:
        if fed[c] != wp.uint8(0) and b == 0 and par[3] >= D(0.0):
            b = b | HELD
            p = par[3]
        else:
            b = b | FULL
        b = b | PART
    st[c] = wp.uint8(b)
    held[c] = p


@wp.kernel(enable_backward=False)
def pin(o: int, st: AB, held: AD, x: AV):
    """The pressure of the held cells belongs to their face; from here on it is that of the cell."""
    c = o + wp.tid()
    if has(st[c], HELD):
        y = V4(x[c])
        y[3] = held[c]
        x[c] = y


@wp.kernel(enable_backward=False)
def pressures(o: int, at: wp.array(dtype=int), x: AV, out: AD):
    i = o + wp.tid()
    out[i] = x[at[i]][3]


@wp.func
def felt(p: D, zz: F) -> D:
    """What a sensor in a wall normal to z feels: the pressure less the stress of the melt or the solid. A wall cannot pull."""
    return wp.max(p - D(zz), D(0.0))


@wp.kernel(enable_backward=False)
def sensors(o: int, x: AV, zz: AF, out: AD):
    c = o + wp.tid()
    out[c] = felt(x[c][3], zz[c])


@wp.kernel(enable_backward=False)
def survey(o: int, n: int, size: int, g: Grid, st: AB, e: Eos, s: Solid, x: AV, zz: AF, T: AF, m: AD, empty: AF, slack: AD, drawn: AD, got: AD, top: AB, out: A8):
    """Sums: mass, solid cells, mass that came in, normal stress on the topmost cells of all columns along z. Largest: pressure, temperature, mismatch with the equation of state, outflow."""
    j = o + wp.tid()
    r = V8()
    for c in range(j * size, wp.min((j + 1) * size, n)):
        if has(st[c], PART):
            r[0] += m[c]
            r[2] += got[c]
            r[4] = wp.max(r[4], x[c][3])
            r[5] = wp.max(r[5], D(T[c]))
            if has(st[c], SOLID):
                r[1] += D(1.0)
            if top[c] != wp.uint8(0):
                r[3] += felt(x[c][3], zz[c])
            if has(st[c], FULL):
                f = density(e, s, has(st[c], SOLID), D(empty[c]), drawn[c] + slack[c], x[c][3], D(T[c]), molten(s, c))
                r[6] = wp.max(r[6], wp.abs(m[c] / f[0] - D(1.0)))
    out[j] = r


@wp.kernel(enable_backward=False)
def total_mixed(o: int, n: int, size: int, a: A8, out: A8):
    j = o + wp.tid()
    s = V8()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        for k in range(4):
            s[k] += a[i][k]
        for k in range(4, 8):
            s[k] = wp.max(s[k], a[i][k])
    out[j] = s


@wp.kernel(enable_backward=False)
def total_first_max(o: int, n: int, size: int, a: A8, out: A8):
    j = o + wp.tid()
    s = V8()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s[0] = wp.max(s[0], a[i][0])
    out[j] = s


@wp.kernel(enable_backward=False)
def start_mass(o: int, st: AB, e: Eos, s: Solid, x: AV, T: AF, empty: AF, slack: AD, m: AD):
    c = o + wp.tid()
    v = D(0.0)
    if has(st[c], PART):
        v = density(e, s, False, D(0.0), D(0.0), x[c][3], D(T[c]), molten(s, c))[0]
    m[c] = v


@wp.kernel(enable_backward=False)
def cell_stress(o: int, n: int, modes: int, g: Grid, N: AV3, S: AV3, K0: AV3, E0: AVF, out_n: AV3, out_s: AV3):
    """Deviatoric stress in cells, summed over the modes: xx, yy, zz and xy, xz, yz."""
    c = o + wp.tid()
    a, b = V3(), V3()
    for i in range(modes):
        a += N[c + i * n]
        for t in range(3):
            p, q = wp.max(t - 1, 0), wp.min(t + 1, 2)
            b[t] += F(0.25) * (S[c + i * n][t] + S[nbr(g, c, 2 * p + 1) + i * n][t] + S[nbr(g, c, 2 * q + 1) + i * n][t] + S[step2(g, c, 2 * p + 1, 2 * q + 1) + i * n][t])
    out_n[c] = a
    out_s[c] = b


@wp.kernel(enable_backward=False)
def rest(o: int, n: int, s: Solid, T: AF, tf: AF, end: F, seconds: F, room: F, mean: F, even: F, cool: F, steps: int, spent: AF):
    """s at Tr that count for what the free part goes through after ejection at the time `end`: its temperature evens out within `even` seconds, and falls to that of the room within `cool` seconds."""
    c = o + wp.tid()
    young, r, t = wp.max(end - tf[c], F(0.0)), F(0.0), F(0.0)
    if not (tf[c] >= F(0.0)):                                   # it sets outside the mould
        young = F(0.0)
    grow = wp.exp(wp.log(seconds / F(0.1) + F(1.0)) / F(steps))
    for _ in range(steps):
        t2 = (t + F(0.1)) * grow - F(0.1)
        m = F(0.5) * (t + t2)
        r += clock(s, room + (T[c] - mean) * wp.exp(-m / even) + (mean - room) * wp.exp(-m / cool), F(0.0), t2 - t, young + t)
        t = t2
    spent[c] = r


@wp.kernel(enable_backward=False)
def rested(o: int, n: int, g: Grid, st: AB, s: Solid, spent: AF, N: AV3, S: AV3, modulus: AF):
    """What is left of the stress after that, and of the shear modulus for a strain that came at ejection."""
    c = o + wp.tid()
    G = F(0.0)
    for i in range(s.modes):
        k = i * n
        G += s.G[i] * wp.exp(-spent[c] / s.tau[i])
        N[c + k] = N[c + k] * wp.exp(-spent[c] / s.tau[i])
        t = V3(S[c + k])
        for j in range(3):
            q = four(g, c, wp.max(j - 1, 0), wp.min(j + 1, 2))
            a, b = F(0.0), F(0.0)
            for l in range(4):
                if has(st[q[l]], FULL):
                    a += wp.exp(-spent[q[l]] / s.tau[i])
                    b += F(1.0)
            t[j] = t[j] * a / wp.max(b, F(1.0))
        S[c + k] = t
    modulus[c] = G


def check_modes(glass, fill):
    """The modes of the glass must not contain the melt: what belongs there is already in the viscosity law."""
    T = fill.T_melt
    if T > glass.Tr:                                # at the transition and below, the modes are the solid
        extra = math.exp(float(glass.log_a(T, 0.0))) * sum(G * tau for G, tau in zip(glass.G, glass.tau))
        own = viscosity_at(fill.law, 1.0, T)
        if extra > 0.05 * own:
            raise ValueError(f"the relaxation modes of the glass add {extra:.3g} Pa*s at the melt temperature, where the viscosity law gives {own:.3g}: the spectrum contains modes of the melt, "
                             "which would count twice. Leave the slowest modes with a small modulus out")


def check_volume(eos, crystals):
    """A volume that jumps at the transition cannot be packed: the pressure of a cell there has no answer."""
    if crystals or not hasattr(eos, "b5"):
        return
    b = float(eos.v_solid(0.0, eos.b5))
    a = 2 * float(eos.v(0.0, eos.b5)) - b               # eos.v is half way between the two there
    if abs(a / b - 1) > 0.02:
        raise ValueError(f"the specific volume jumps by {a / b - 1:.1%} at the transition ({eos.b5 - 273.15:.0f} C). A semi-crystalline plastic needs b7, b8 and b9, which spread this over a range of "
                         "temperatures (at b5 the volume is continuous if b7 = b1m - b1s), or data for its crystallisation")


class Packing:
    """Goes on from a Filling, with its crystals if it has any. gate: index of its gate that feeds. `glass`: viscoelastic.Glass, viscoelastic.Elastic or None. cp: value or function of T.
    thin: shape.across_wall of the part, needed with a glass. loose: shape.columns of the part, the walls that can contract inside the mould against `friction` (coefficient, between plastic and steel); without it all are held until ejection."""

    def __init__(self, fill, eos, cp, *, glass=None, thin=None, loose=None, friction=0.0, give=0.0, eta_solid=1e9, cap_solid=1e8):
        from .stokes import V8 as Vec
        self.fill, self.num = fill, fill.num
        dev = self.dev = fill.dev
        num, n, z, run = self.num, self.num.n, dev.zeros, dev.run
        self.eos_np, self.glass = eos, glass
        check_volume(eos, fill.crystals)
        cp = fill.cp if fill.crystals else cp
        e = self.eos = pvt.make(dev, eos, cp)
        self.cp = cp
        self.low = float(np.min(cp(np.arange(200.0, 802.0))) / cp(np.array([fill.T_melt]))[0]) if callable(cp) else 1.0
        s = self.solid = Solid()
        s.on, s.modes, s.thick, s.cap, s.give = int(glass is not None), 1, eta_solid, cap_solid, give
        s.G, s.tau = dev.array([0.0], F), dev.array([1.0], F)
        s.melt = z(1, F)
        if fill.crystals:
            s.crystals, s.melt = fill.crystals.law, fill.crystals.melt
        if glass is not None and getattr(glass, "rigid", False):
            s.rigid, s.G = 1, dev.array(np.asarray(glass.G, np.float32), F)
            s.T_set = -1e30
        elif glass is not None:
            check_modes(glass, fill)
            s.modes, s.G, s.tau = len(glass.G), dev.array(np.asarray(glass.G, np.float32), F), dev.array(np.asarray(glass.tau, np.float32), F)
            s.Tr, s.C1, s.C2, s.C3, s.s, s.T_set = glass.Tr, glass.C1, glass.C2, glass.C3, glass.s, float(glass.T_set(0.0))
            if glass.ageing:
                s.ages, (s.T_one, s.decade, s.least, s.beat) = 1, glass.ageing
        modes = s.modes
        self.H, self.Ht, self.E = fill.H, z(n, V3), fill.E
        fl = self.flow = Flow(dev, num, fill.levels, fill.flow.h, compressible=True, H=self.Ht)
        g, st, w, law = fl.g, fl.state, fill.wall, fill.law
        self.eta, self.H2 = z(n, F), fill.H2
        self.T, self.T2, self.src = fill.T, fill.T2, fill.src
        self.gain, self.Tp, self.shift, self.rc = fill.gain, fill.Tp, fill.shift, fill.rc
        self.m, self.m2, self.p, self.pn, self.rate, self.across, self.slack, self.drawn, self.feed, self.got = (z(n) for _ in range(10))
        self.void, self.pf, self.tf, self.es, self.zz = (z(n, F) for _ in range(5))
        self.Ns, self.Ss, self.Ks, self.No, self.So, self.Ad, self.Ao, self.plane = (z(n, V3) for _ in range(8))
        self.left, self.eg = z(modes * n, F), z(modes * n, F)
        self.N, self.S, self.K = (z(modes * n if glass is not None or i == 2 else modes * n, V3) for i in range(3))
        self.st2, self.par = z(n, wp.uint8), z(4)
        self.pf.fill_(math.nan), self.tf.fill_(math.nan)
        if glass is not None:
            A = np.asarray(thin, np.float32)
            self.Ad.assign(num.pack(np.stack([A[0, 0], A[1, 1], A[2, 2]], -1))), self.Ao.assign(num.pack(np.stack([A[0, 1], A[0, 2], A[1, 2]], -1)))
        self.loose = None
        if loose is not None and len(loose.normal) and glass is not None and not s.rigid:          # an elastic solid forgets what held it
            self.loose = Loose()
            for k, a in (loose._asdict() | {"cells": num.index.ravel()[loose.cells]}).items():
                setattr(self.loose, k, dev.array(np.asarray(a, np.int32), int))
            self.loose.friction = float(friction)
            self.push, self.most = z(len(loose.normal)), z(3 * len(loose.normal))
        hv = V3(*fl.h)
        parts = self.parts = [[z(k, Vec) for k in fl.sizes] for _ in range(2)]

        def reduce(p, kernel, args, both):
            dev.blocks(kernel, n, fl.block, args, [p[0]])
            for a, b, k in zip(p, p[1:], fl.sizes):
                dev.blocks(both, k, fl.block, [a], [b])

        def viscosity():
            run(layers, n, [g, st, PART, w, self.T, hv], [self.gain, self.Tp, self.shift])
            run(rates, n, [g, st, fl.factor, fl.x], [self.E])
            run(viscosities, n, [g, st, law, w, self.T, self.Tp, fl.x, self.E, self.H, hv, 0.0], [self.eta, self.H2])
            dev.copy(self.H, self.H2)

        def start():
            run(begin, n, [e, s, st, self.T, fl.x, self.m], [self.rc, self.pn, self.p])
            fill.refresh(fl.x)
            run(layers, n, [g, st, PART, w, self.T, hv], [self.gain, self.Tp, self.shift])

        def old():
            """After conduction: relaxation, and the solid at rest."""
            run(relax, n, [n, st, s, self.T, fl.x, self.par, self.tf], [self.left, self.eg, self.N, self.es, self.Ns])
            run(relax_edges, n, [n, modes, g, st, self.left, self.eg, self.es], [self.S, self.K, self.Ks, self.Ss])
            if glass is not None:
                run(stop_solid, n, [g, st], [fl.x])
                run(rates, n, [g, st, fl.factor, fl.x], [self.E])

        def balance():
            run(let_go, n, [g, st, e, s, fl.x, self.E, self.T, self.m, self.void, self.slack, self.drawn, self.Ad, self.Ao, self.Ns, self.Ss, self.Ks, self.es, self.pn, self.par], [self.p, self.rate, self.across])
            run(source, n, [g, st, e, s, fl.x, self.T, self.m, self.void, self.slack, self.drawn, self.Ad, self.Ao, self.es, self.par, self.p, self.rate], [fl.q, fl.S, fl.p0])
            if glass is not None:
                run(old_stress, n, [g, st, s, fl.factor, fl.x, self.pn, self.p, self.par, self.rate, self.Ad, self.Ao, self.es, self.Ns, self.Ss], [self.No, self.So])
                run(stress_force, n, [g, st, fl.factor, self.No, self.So], [fl.force])
            run(join, n, [g, st, s, self.eta, self.H, self.es, self.Ks, self.p], [fl.eta, self.Ht, fl.x])

        def after():
            """Pressure and rates of the flow just computed."""
            run(take_p, n, [st, e, s, self.T, fl.p0], [fl.x, self.p])
            run(rates, n, [g, st, fl.factor, fl.x], [self.E])

        def end():
            if glass is not None:
                run(let_go_rate, n, [g, st, s, fl.x, self.E, self.slack, self.Ad, self.Ao, self.Ns, self.Ss, self.Ks, self.es, self.pn, self.par], [self.rate])
            run(finish, n, [n, modes, g, st, e, s, fl.factor, fl.x, self.E, self.H, self.eta, self.eg, self.K, self.rate, self.Ad, self.Ao, self.pn, self.par, self.m, fl.eta, self.es], [self.slack, self.N, self.S, self.T, self.zz])
            if self.loose:
                lo, lines, rows_ = self.loose, len(loose.normal), len(loose.row_axis)
                deep, long_ = max(1, len(loose.cells) // lines), max(1, len(loose.row) // max(rows_, 1))
                dev.run(press, lines, [n, modes, lo, st, fl.x, self.N], [self.push], each=deep)
                dev.run(grip, rows_, [lines, g, lo, self.push], [self.most], each=long_)
                dev.run(draw_in, lines, [n, lines, lo, e, s, st, self.T, self.void, self.eg, self.es, self.par, self.most], [fl.x, self.N, self.slack, self.drawn, self.plane], each=deep)
            run(set_zero, n, [], [self.got])
            reduce(parts[0], drain, [g, st, fl.x], total_first_max)

        def carry():
            run(move, n, [g, st, fl.x, self.m, self.T, self.shift, self.feed, self.par, fill.inlet_T], [self.m2, self.T2, self.got])
            dev.copy(self.m, self.m2), dev.copy(self.T, self.T2)

        def mark():
            run(freeze, n, [st, e, s, self.T, fl.x, self.par], [self.void, self.pf, self.tf, self.st2])
            dev.copy(st, self.st2)
            reduce(parts[1], survey, [g, st, e, s, fl.x, self.zz, self.T, self.m, self.void, self.slack, self.drawn, self.got, fill.top], total_mixed)

        P = dev.program
        self.felt, self.fed = z(n), z(n, wp.uint8)
        self.do = {k: P(f) for k, f in dict(hold=lambda: run(hold_gate, n, [self.fed, self.par], [st, fl.held]), pin=lambda: run(pin, n, [st, fl.held], [fl.x]), felt=lambda: run(sensors, n, [fl.x, self.zz], [self.felt]), viscosity=viscosity, start=start, old=old, balance=balance, after=after, end=end, carry=carry, mark=mark,
                                            feed_up=lambda: run(fill_up, n, [st, e, s, fl.x, self.T, self.void, self.slack, self.drawn, self.m, self.par], [self.feed])).items()}
        self.zero = z(n, F)
        self.conduction = Conduction(fl, w, self.gain, self.rc, self.T, self.zero, PART, cp, fill.crystals)

    def run(self, hold: Callable, *, t_end, T_wall: Any = None, gate=None, dt0=1e-3, dt_max=0.1, growth=1.15, late=3.0, newton=3, tol=1e-4, drop=0.01, most=0.03, maxiter=200, progress=None, stop_when_solid=None, probes=(), valves=None, store=None):
        """hold(t): pressure at the gate in Pa, t seconds after switch-over, or None once it is shut. gate: the cells it acts on (by number), or a function of t for valves. T_wall: as in Filling, but a function of this t.
        With runners (fill.feed) hold is the pressure at the nozzle, and valves(t) says for every gate whether it is open; gate does not count.
        drop, most: a flow solve lowers its first residual by the factor `drop`, and below `most`. late: once everything is solid, steps may be this many times longer than dt_max. Ends at t_end, or without a glass when everything is solid. probes: masks over the box; what a pressure sensor in a wall normal to z would show there is recorded at every step.
        store: (seconds, room temperature in K) between ejection and the use of the part. A glass that ages relaxes meanwhile; the result has the stress that is left and the modulus for the strain at ejection."""
        fill, fl, num, dev, do, glass = self.fill, self.flow, self.num, self.dev, self.do, self.glass
        cav = num.kind == gridmod.CAVITY
        n_cav, vol = int(cav.sum()), fl.vol
        gates = gate if callable(gate) else lambda t: np.any(fill.gates, 0) if gate is None else gate
        if T_wall is not None:
            fill.T_wall = T_wall
        f = fill.f.numpy()
        missing = 1.0 - float(np.minimum(f[cav], 1.0).sum()) / n_cav
        if missing > 0.01:
            raise ValueError(f"{missing:.1%} of the cavity is still empty: finish filling first")
        x = fill.flow.x.numpy().copy()
        x[fill.flow.state.numpy() & HELD > 0, 3] = fill.p_gate
        x[:, 3] = np.where(cav, np.maximum(x[:, 3], 0.0), 0.0)
        fl.x.assign(x)                                          # the first viscosity is that of the flow at the end of filling
        state = np.where(cav, PART | FULL, 0).astype(np.uint8)
        fl.state.assign(state)
        dev.run(start_mass, num.n, [fl.state, self.eos, self.solid, fl.x, self.T, self.void, self.slack], [self.m])
        t, step, dt, total_in, status, fed = 0.0, 0, dt0, 0.0, "ok", None
        self.par.assign([dt0, 1.0, 0.0, 0.0])
        do["mark"](), do["viscosity"]()
        x[:, :3] = 0.0
        fl.x.assign(x)
        m0, feed = float(self.parts[1][-1].numpy()[0][0]), fill.feed
        if feed:
            feed.start_packing(self, float(fill.time.numpy()[0]), valves or (lambda t: [True] * feed.n))
        keys = ("t", "p_gate", "p_max", "mass", "mass_error", "solid", "krylov", "residual", "substeps", "eos_mismatch", "T_max", "opening_force", "failed")
        rows, probes, seen = {k: [] for k in keys}, [num.pack(np.asarray(a, bool)) for a in probes], []
        stop_when_solid = glass is None if stop_when_solid is None else stop_when_solid
        while t < t_end * (1 - 1e-12):
            d = min(dt, t_end - t)
            before = hold(t)
            jump = lambda h: (before is None) != (hold(t + h) is None) or abs((hold(t + h) or 0.0) - (before or 0.0)) > MAX_JUMP
            while d > dt0 and jump(d):                      # walk up to a sudden change of the gate pressure, then go on with small steps
                d = dt = max(0.5 * d, dt0)
            target = hold(t + d)
            gate = gates(t + d)
            if fed is None or (gate != fed).any():
                fed = gate
                self.fed.assign(fed.astype(np.uint8))
                at = np.flatnonzero(fed).astype(np.int32)
                at, p_at = (dev.array(at, int), dev.zeros(len(at))) if len(at) else (None, None)
            self.par.assign([d, 1.0, t + d, -1.0 if target is None else float(target)])
            if feed:
                feed.begin(t + d, d, target)
            else:
                do["hold"]()
            fill.set_wall(t + d)
            do["start"]()
            self.conduction.step(d, 0.8 * fill.rhocp * min(1.0, self.low))
            fill.warm_inserts(d)
            do["old"]()
            krylov, failed = 0, 0
            last, miss = newton if step else 10, 0.0
            for i in range(last + (PASSES if feed else 0)):
                do["balance"]()
                if feed:
                    feed.aim_pack()
                its, res = fl.solve(tol=tol, maxiter=maxiter, fresh=step == 0 and i == 0, drop=drop, most=most)
                krylov, failed = krylov + its, failed + (not fl.ok)
                if not math.isfinite(res):
                    break
                if feed:
                    miss = feed.match_pack()
                do["after"]()
                if i >= last - 1 and miss < CLOSE:
                    break
                do["viscosity"]()
            if not math.isfinite(res):
                status = "diverged"
                break
            do["pin"]()
            do["end"]()
            n_sub = max(1, min(1000, math.ceil(d * float(self.parts[0][-1].numpy()[0][0]) / 0.9)))
            self.par.assign([d, n_sub, t + d, 0.0])
            do["feed_up"]()
            if feed:
                feed.add()
            for _ in range(n_sub):
                do["carry"]()
            if feed:
                feed.end(t + d)
            do["mark"](), do["viscosity"]()
            t, step = t + d, step + 1
            mass, solid, got, push, p_max, T_max, miss = self.parts[1][-1].numpy()[0][:7]
            total_in += got
            p_gate = feed.net.P if feed else math.nan
            if at is not None and not feed:
                dev.run(pressures, len(at), [at, fl.x], [p_at])
                p_gate = float(p_at.numpy().mean()) if target is None else float(target)            # the machine holds it, also where the gate has frozen
            solid = float(solid) / n_cav
            dt = min(dt * growth, dt_max * (late if solid == 1.0 else 1.0))
            for k, v in zip(keys, (t, p_gate, p_max, mass * vol, mass / (m0 + total_in) - 1.0, solid, krylov, res, n_sub, miss, T_max, push * fl.h[0] * fl.h[1], failed)):
                rows[k].append(float(v))
            if probes:
                do["felt"]()
                p = self.felt.numpy()
                seen.append([float(p[a].mean()) for a in probes])
            if not math.isfinite(mass) or not math.isfinite(p_max):
                status = "diverged"
                break
            if progress and step % 20 == 0:
                progress(step, {k: v[-1] for k, v in rows.items()})
            if stop_when_solid and solid == 1.0:
                break
        return self._result({k: np.asarray(v) for k, v in rows.items()}, status, np.array(seen) if seen else None, store)

    def _store(self, seconds, room, end):
        """After ejection: cooling in still air, as one body, and storage. Returns the modulus that is left."""
        num, n, dev = self.num, self.num.n, self.dev
        inside = num.kind == gridmod.CAVITY
        T, m, walls = self.T.numpy()[inside].astype(float), self.m.numpy()[inside], num.walls[inside]
        mean = float((T * m).sum() / m.sum())
        half = inside.sum() / sum(((walls >> i) & 1).sum() / self.flow.h[i // 2] for i in range(6))             # volume by surface: half the thickness of a wall
        store = float(m.mean()) * float(self.cp(np.array([mean]))[0] if callable(self.cp) else self.cp)         # J/m3K
        spent, modulus = dev.zeros(n, F), dev.zeros(n, F)
        dev.run(rest, n, [n, self.solid, self.T, self.tf, float(end), float(seconds), float(room), mean, store * half**2 / (math.pi**2 * self.fill.wall.k), store * half / AIR, 200], [spent])
        dev.run(rested, n, [n, self.flow.g, self.flow.state, self.solid, spent], [self.N, self.S, modulus])
        return num.unpack(modulus.numpy()).astype(float)

    def _result(self, history, status, probes=None, store=None):
        from ..results import PackResult
        num, n, dev = self.num, self.num.n, self.dev
        up = num.unpack
        void = stress = slack = drawn = modulus = None
        if store and status == "ok" and getattr(self.glass, "ageing", None):
            modulus = self._store(*store, history["t"][-1])
        if self.glass is not None:
            dev.run(cell_stress, n, [n, self.solid.modes, self.flow.g, self.N, self.S, self.Ks, self.E], [self.No, self.So])
            a, b = up(self.No.numpy()), up(self.So.numpy())
            stress = np.stack([np.stack([a[..., 0], b[..., 0], b[..., 1]], -1), np.stack([b[..., 0], a[..., 1], b[..., 2]], -1), np.stack([b[..., 1], b[..., 2], a[..., 2]], -1)], -1).astype(float)
            d, o, s = up(self.Ad.numpy()), up(self.Ao.numpy()), up(self.slack.numpy())
            A = np.stack([np.stack([d[..., 0], o[..., 0], o[..., 1]], -1), np.stack([o[..., 0], d[..., 1], o[..., 2]], -1), np.stack([o[..., 1], o[..., 2], d[..., 2]], -1)], -1)
            void, slack = up(self.void.numpy()).astype(float), s[..., None, None] * A
            if self.loose:
                drawn = up(self.plane.numpy()).astype(float)
                slack = slack + drawn[..., None] * np.eye(3)
        cav = num.index > 0
        nan = lambda a: np.where(cav, up(a), np.nan)
        return PackResult(up(self.T.numpy()).astype(float), up(self.flow.x.numpy()[:, 3]), up(self.m.numpy()) * self.flow.vol, nan(self.pf.numpy()), nan(self.tf.numpy()), history, status, void, stress, probes, slack, drawn,
                          1.0 - up(self.solid.melt.numpy()).astype(float) if self.fill.crystals else None, modulus)


@wp.kernel(enable_backward=False)
def take_p(o: int, st: AB, e: Eos, s: Solid, T: AF, p0: AD, x: AV, p: AD):
    """The new pressure. Where it fell below zero, the soft branch of the melt holds: the value there that stands for the same mass."""
    c = o + wp.tid()
    y = V4(x[c])
    if has(st[c], FULL) and not (s.on != 0 and has(st[c], SOLID)) and p0[c] > D(0.0) and y[3] < D(0.0):
        y[3] = y[3] * (volume_of(e, D(0.0), D(T[c]), molten(s, c))[1] + s.give) / D(SOFT)
        x[c] = y
    p[c] = y[3]


@wp.kernel(enable_backward=False)
def let_go_rate(o: int, g: Grid, st: AB, s: Solid, x: AV, E: AVF, slack: AD, Ad: AV3, Ao: AV3, Ns: AV3, Ss: AV3, Ks: AV3, es: AF, pn: AD, par: AD, rate: AD):
    """The rate at which a cell gets thinner so that the wall need not pull, with the pressure as it is."""
    c = o + wp.tid()
    r = D(0.0)
    if has(st[c], FULL) and has(st[c], SOLID):
        n = Ns[c] + F(2.0) * es[c] * deviator(g, x, c, opening(s, x[c][3], pn[c], par[0]))
        sn = D(wp.dot(Ad[c], n) + F(2.0) * (Ao[c][0] * in_cell(g, Ss, Ks, E, c, 0) + Ao[c][1] * in_cell(g, Ss, Ks, E, c, 1) + Ao[c][2] * in_cell(g, Ss, Ks, E, c, 2)))
        r = wp.max((sn - x[c][3] - D(PULL)) / D(resistance(Ad[c], Ao[c], es[c])), -slack[c] / par[0])
    rate[c] = r


def pack(cavity, gate, f, T, p, g, viscosity, eos, hold, *, T_melt, T_wall, k, cp, glass=None, give=0.0, h_wall=1e4, eta_solid=1e9, device=None, t_end=60.0, friction=None, **how):
    """Packing from given fields on the box, with the arguments of moldsolve.reference.pack3d.pack. friction: with a number, the walls contract in the mould against it."""
    from ..shape import across_wall, columns
    from . import law
    from .device import Device
    from .fill import Filling
    dev = device or Device()
    cavity, gate, T = np.asarray(cavity, bool), np.asarray(gate, bool), np.asarray(T, float)
    wall = T_wall if callable(T_wall) else lambda t: T_wall
    F_ = Filling(cavity, [gate], g.sym, g[:3], lambda d: law.from_function(d, viscosity, T_melt), T_melt=T_melt, T_wall=wall, k=k, rhocp=float(np.min(cp(np.array([T_melt])) if callable(cp) else cp)) / float(eos.v(0.0, T_melt)),
                 h_wall=h_wall, device=dev)
    num = F_.num
    x = np.zeros((num.n, 4))
    x[:, 3] = num.pack(np.maximum(np.asarray(p, float), 0.0))
    F_.flow.x.assign(x), F_.T.assign(num.pack(T).astype(np.float32)), F_.f.assign(num.pack(np.asarray(f, float)))
    F_.p_gate = float(x[F_.gates[0], 3].mean()) if gate.any() else 0.0
    P = Packing(F_, eos, cp, glass=glass, thin=across_wall(cavity, g) if glass is not None else None, loose=None if friction is None else columns(cavity, g, gate), friction=friction or 0.0, give=give, eta_solid=eta_solid)
    return P.run(hold, t_end=t_end, **how)
