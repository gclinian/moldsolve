"""Implicit heat conduction in the part on the numbered cells, all three directions in one step, by conjugate gradients with diagonal scaling.

    rho cp vol (T_new - T) = dt ( sum of k A / h (T_neighbour - T_new) + wall faces U A (T_wall - T_new) )

The conductivity (Wall.kc) is that at the beginning of the step; a face has the harmonic mean of its two cells. Where the heat capacity depends on the temperature, as in a plastic that
crystallises, a step takes the mean heat capacity between the old and the new temperature, and the new temperature follows from the enthalpy: no heat of crystallisation is lost,
however long the step.
"""
import math

import numpy as np
import warp as wp

from . import crystal
from .rheo import Wall, per_kelvin
from .stokes import AB, AD, AF, AI, Grid, nbr

F, D = wp.float32, wp.float64
V2 = wp.vec2d
PASSES = 2              # with a heat capacity that depends on the temperature. More do not help; the length of the time step decides


@wp.struct
class Content:
    """Heat capacity and enthalpy of the plastic at 200, 201, ... K."""
    on: int
    cp: AF                  # J/kg/K
    h: AF                   # J/kg


@wp.func
def warmth(t: Content, T: F) -> F:
    return per_kelvin(t.h, T)


@wp.func
def at_warmth(t: Content, h: F) -> F:
    """Temperature that belongs to an enthalpy."""
    lo, hi = int(0), int(601)
    for _ in range(10):
        m = (lo + hi) // 2
        if t.h[m] <= h:
            lo = m
        else:
            hi = m
    return F(200.0) + F(lo) + (h - t.h[lo]) / (t.h[lo + 1] - t.h[lo])


def content(dev, cp) -> Content:
    """cp: a value (then the heat capacity stays what the owner puts into rc), or a function of the temperature in kelvin."""
    c = Content()
    T = np.arange(200.0, 802.0)
    values = np.asarray(cp(T), float) if callable(cp) else np.ones(len(T))
    c.on = int(callable(cp) and np.ptp(values) > 0)
    c.cp = dev.array(values.astype(np.float32), F)
    c.h = dev.array(np.concatenate([[0.0], np.cumsum(0.5 * (values[1:] + values[:-1]))]).astype(np.float32), F)
    return c


@wp.func
def reach(g: Grid) -> wp.vec3f:
    """Per volume, temperature difference and conductivity, between neighbours along x, y, z."""
    return wp.vec3f(F(g.rx * g.rx), F(g.ry * g.ry), F(g.rz * g.rz))


@wp.func
def between(k: AF, c: int, q: int) -> F:
    return F(2.0) * k[c] * k[q] / (k[c] + k[q])


@wp.func
def leave(g: Grid, st: AB, on: int, gain: AF, k: AF, x: AF, c: int) -> F:
    """Heat that leaves cell c per volume, for zero wall temperature."""
    s = gain[c] * x[c]
    a = reach(g)
    for ax in range(3):
        for side in range(2):
            q = nbr(g, c, 2 * ax + side)
            if (int(st[q]) & on) != 0:
                s += a[ax] * between(k, c, q) * (x[c] - x[q])
    return s


@wp.func
def diagonal(g: Grid, st: AB, on: int, gain: AF, k: AF, c: int) -> F:
    s = gain[c]
    a = reach(g)
    for ax in range(3):
        for side in range(2):
            q = nbr(g, c, 2 * ax + side)
            if (int(st[q]) & on) != 0:
                s += a[ax] * between(k, c, q)
    return s


@wp.kernel(enable_backward=False)
def begin(o: int, g: Grid, st: AB, on: int, w: Wall, gain: AF, k: AF, rc: AF, par: AD, T: AF, src: AF, r: AF, p: AF, dT: AF, di: AF):
    """Solve for the change dT. rc: rho cp per cell. src: heat per volume and time. par[0] = dt."""
    c = o + wp.tid()
    dT[c] = F(0.0)
    if (int(st[c]) & on) == 0:
        r[c] = F(0.0)
        p[c] = F(0.0)
        di[c] = F(0.0)
        return
    dt = F(par[0])
    q = -leave(g, st, on, gain, k, T, c) + gain[c] * w.T[c] + src[c]
    d = F(1.0) / (rc[c] + dt * diagonal(g, st, on, gain, k, c))
    r[c] = dt * q
    di[c] = d
    p[c] = d * dt * q


@wp.kernel(enable_backward=False)
def multiply(o: int, g: Grid, st: AB, on: int, gain: AF, k: AF, rc: AF, par: AD, p: AF, Ap: AF):
    c = o + wp.tid()
    a = F(0.0)
    if (int(st[c]) & on) != 0:
        a = rc[c] * p[c] + F(par[0]) * leave(g, st, on, gain, k, p, c)
    Ap[c] = a


@wp.kernel(enable_backward=False)
def products(o: int, n: int, size: int, r: AF, di: AF, p: AF, Ap: AF, out: wp.array(dtype=V2)):
    j = o + wp.tid()
    s = V2()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s += V2(D(r[i] * r[i] * di[i]), D(p[i] * Ap[i]))
    out[j] = s


@wp.kernel(enable_backward=False)
def products_r(o: int, n: int, size: int, r: AF, di: AF, out: wp.array(dtype=V2)):
    j = o + wp.tid()
    s = V2()
    for i in range(j * size, wp.min((j + 1) * size, n)):
        s += V2(D(r[i] * r[i] * di[i]), D(0.0))
    out[j] = s


@wp.kernel(enable_backward=False)
def move(o: int, s: wp.array(dtype=V2), p: AF, Ap: AF, dT: AF, r: AF):
    i = o + wp.tid()
    a = F(0.0)
    if s[0][1] > D(0.0):
        a = F(s[0][0] / s[0][1])
    dT[i] = dT[i] + a * p[i]
    r[i] = r[i] - a * Ap[i]


@wp.kernel(enable_backward=False)
def turn(o: int, s0: wp.array(dtype=V2), s1: wp.array(dtype=V2), r: AF, di: AF, p: AF):
    i = o + wp.tid()
    b = F(0.0)
    if s0[0][0] > D(0.0):
        b = F(s1[0][0] / s0[0][0])
    p[i] = di[i] * r[i] + b * p[i]


@wp.kernel(enable_backward=False)
def finish(o: int, t: Content, rc0: AF, rc: AF, dT: AF, T: AF):
    """rc0 belongs to the old temperature, rc is what the step was made with."""
    i = o + wp.tid()
    if t.on != 0 and rc0[i] > F(0.0) and wp.abs(dT[i]) > F(1e-3):
        T[i] = at_warmth(t, warmth(t, T[i]) + rc[i] / rc0[i] * per_kelvin(t.cp, T[i]) * dT[i])
    else:
        T[i] = T[i] + dT[i]


@wp.kernel(enable_backward=False)
def on_the_way(o: int, t: Content, rc0: AF, T: AF, dT: AF, rc: AF):
    """Mean heat capacity between the old temperature and the one that the last pass has found."""
    c = o + wp.tid()
    if rc0[c] > F(0.0) and wp.abs(dT[c]) > F(0.01):
        rc[c] = rc0[c] / per_kelvin(t.cp, T[c]) * (warmth(t, T[c] + dT[c]) - warmth(t, T[c])) / dT[c]


class Conduction:
    """T, the source and the heat transfer to the walls (`gain`, see rheo.layers) are arrays of the owner; only cells with one of the bits `on` of `state` take part.
    rc: density times heat capacity at the temperature T. cp: as in `content`. crystals: crystal.Crystals, grow during the step and give off their heat."""

    def __init__(self, flow, wall: Wall, gain, rc, T, src, on, cp=None, crystals=None):
        self.f, dev, n, g = flow, flow.dev, flow.n, flow.g
        self.r, self.p, self.Ap, self.dT, self.di = (dev.zeros(n, F) for _ in range(5))
        self.par, self.wall, self.content = dev.zeros(2), wall, content(dev, None if crystals else cp)
        self.k, self.rc = wall.kc if wall.kc.shape[0] > 1 else dev.zeros(n, F), dev.zeros(n, F) if self.content.on else crystals.rc if crystals else rc
        self.passes = crystal.PASSES if crystals else PASSES if self.content.on else 1
        heat = crystals.heat if crystals else src
        if wall.kc.shape[0] == 1:
            self.k.fill_(wall.k)
        run, st = dev.run, flow.state
        P0, P1 = [[dev.zeros(m, V2) for m in flow.sizes] for _ in range(2)]

        def total(parts):
            from .stokes import total2
            for x, y, m in zip(parts, parts[1:], flow.sizes):
                dev.blocks(total2, m, flow.block, [x], [y])
            return parts[-1]

        def iteration():
            run(multiply, n, [g, st, on, gain, self.k, self.rc, self.par, self.p], [self.Ap])
            dev.blocks(products, n, flow.block, [self.r, self.di, self.p, self.Ap], [P0[0]])
            s = total(P0)
            run(move, n, [s, self.p, self.Ap], [self.dT, self.r])
            dev.blocks(products_r, n, flow.block, [self.r, self.di], [P1[0]])
            s1 = total(P1)
            run(turn, n, [s, s1, self.r, self.di], [self.p])

        grown = crystals and [crystals.law, st, on, rc, crystals.y, T]

        def start():
            if self.content.on:
                dev.copy(self.rc, rc)
            if crystals:                                            # the first guess is the change of the last step
                run(crystal.plan, n, [*grown, self.dT, flow.x, self.par, src, crystals.owed], [self.rc, heat, crystals.used, crystals.slope])
            run(begin, n, [g, st, on, wall, gain, self.k, self.rc, self.par, T, heat], [self.r, self.p, self.dT, self.di])

        def again():
            if crystals:
                run(crystal.plan, n, [*grown, self.dT, flow.x, self.par, src, crystals.owed], [self.rc, heat, crystals.used, crystals.slope])
            else:
                run(on_the_way, n, [self.content, rc, T, self.dT], [self.rc])
            run(begin, n, [g, st, on, wall, gain, self.k, self.rc, self.par, T, heat], [self.r, self.p, self.dT, self.di])

        def end():
            if crystals:
                run(crystal.settle, n, [crystals.law, st, on, rc, T, self.dT, flow.x, self.par, crystals.used, crystals.slope], [crystals.y, crystals.owed, crystals.melt])
            run(finish, n, [self.content, rc, self.rc, self.dT], [T])

        self.begin, self.again = dev.program(start), dev.program(again)
        self.iteration = dev.program(iteration)
        self.finish = dev.program(end)
        self.P1 = P1[-1]
        self.stiff = wall.k * sum(4 / h**2 for h in flow.h) + sum(2 * wall.h / h for h in flow.h)

    def step(self, dt, rc_min, tol=1e-5):
        """The number of iterations follows from the condition number of the scaled matrix."""
        self.par.assign([dt, 0.0])
        self.begin()
        x = 0.5 * dt * self.stiff / rc_min
        kappa = (1 + 2 * x) / 1.0
        rate = (math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)
        its = max(1, math.ceil(math.log(2 / tol) / -math.log(max(rate, 1e-12)))) if rate > 0 else 1
        for pass_ in range(self.passes):
            if pass_:
                self.again()
            for _ in range(min(its, 400)):
                self.iteration()
        self.finish()
        return its
