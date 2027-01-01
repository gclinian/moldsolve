"""Crystallisation of the plastic in the kernels: how far it has got in every cell, and the heat it gives off.

The fictive volume of the spherulites follows from the number of nuclei N(T) and their growth G(T) by Schneider's rate equations,

    y0' = 8 pi N G ,   y1' = G y0 ,   y2' = G y1 ,      crystallised share  1 - exp(-y2)

or from one rate K(T) by Nakamura's rule, y2 = (integral of K)^n. Both are integrated exactly for a temperature that stays the same within a part of the step.

The heat depends so strongly on the temperature that a step has to find both together. Newton's method does that; what it leaves over goes into the next step, so the
energy is kept in any case.
"""
import math

import numpy as np
import warp as wp

from .rheo import per_kelvin, step2
from .stokes import AB, AF, AV, AV3, FULL, Grid, has, nbr

F, D = wp.float32, wp.float64
V3 = wp.vec3f
PARTS = 8               # parts of a step, with the temperature in between on a line
PASSES = 4


@wp.struct
class Kinetics:
    on: int
    order: F                # of Nakamura's rule; 0 for Schneider's equations
    lnN: AF                 # ln(1/m^3) at 200, 201, ... K
    lnG: AF                 # ln(m/s), or ln(1/s) of Nakamura's K
    slow: F                 # growth goes with exp(-slow * crystallised share)
    shift: F                # K/Pa, pressure acts like undercooling
    T_end: F                # K, above it crystals melt
    latent: AF              # J/kg, if everything that can crystallise does
    cp_melt: AF             # J/kg/K
    cp_solid: AF
    solid_at: F             # crystallised share at which the plastic no longer flows
    f: F                    # viscosity grows by 1 + f exp(-h / (most * share)^m)
    h: F
    m: F
    most: F


@wp.func
def crystallised(y: V3) -> F:
    return F(1.0) - wp.exp(-wp.min(y[2], F(50.0)))


@wp.func
def grow(k: Kinetics, y: V3, T0: F, T1: F, p: F, dt: F) -> V3:
    """State after a step in which the temperature goes from T0 to T1."""
    a = V3(y)
    if T1 > k.T_end + k.shift * p:
        return V3()
    s = dt / F(PARTS)
    for i in range(PARTS):
        T = T0 + (T1 - T0) * (F(i) + F(0.5)) / F(PARTS) - k.shift * p
        if T < k.T_end:
            g = s * wp.exp(per_kelvin(k.lnG, T) - k.slow * crystallised(a))
            if k.order > F(0.0):
                a[0] = a[0] + g
                a[2] = wp.pow(a[0], k.order)
            else:
                n = F(8.0 * math.pi) * wp.exp(per_kelvin(k.lnN, T)) * g
                a[2] = a[2] + g * (a[1] + g * (F(0.5) * a[0] + n / F(6.0)))
                a[1] = a[1] + g * (a[0] + F(0.5) * n)
                a[0] = a[0] + n
    return a


@wp.func
def capacity(k: Kinetics, T: F, share: F) -> F:
    return (F(1.0) - share) * per_kelvin(k.cp_melt, T) + share * per_kelvin(k.cp_solid, T)


@wp.func
def thicker(k: Kinetics, melt: F) -> F:
    """By how much the crystals raise the viscosity."""
    w = k.most * (F(1.0) - melt)
    if k.on == 0 or w < F(1e-3):
        return F(1.0)
    return F(1.0) + k.f * wp.exp(-k.h / wp.pow(w, k.m))


@wp.kernel(enable_backward=False)
def plan(o: int, k: Kinetics, st: AB, on: int, rc0: AF, y: AV3, T: AF, dT: AF, x: AV, par: wp.array(dtype=D), src: AF, owed: AF, rc: AF, heat: AF, used: AF, slope: AF):
    """Heat of crystallisation for the temperature that the last pass has found, linear around it."""
    c = o + wp.tid()
    rc[c] = rc0[c]
    heat[c] = src[c]
    used[c] = F(0.0)
    slope[c] = F(0.0)
    if (int(st[c]) & on) != 0:
        dt, p = F(par[0]), F(wp.max(x[c][3], D(0.0)))
        was = crystallised(y[c])
        per = rc0[c] / capacity(k, T[c], was) * per_kelvin(k.latent, T[c])
        a = per * (crystallised(grow(k, y[c], T[c], T[c] + dT[c], p, dt)) - was)
        b = per * (crystallised(grow(k, y[c], T[c], T[c] + dT[c] + F(0.2), p, dt)) - was)
        s = wp.min((b - a) / F(0.2), F(0.0))
        used[c] = a - s * dT[c]
        slope[c] = s
        rc[c] = rc0[c] - s
        heat[c] = src[c] + (used[c] + owed[c]) / dt


@wp.kernel(enable_backward=False)
def settle(o: int, k: Kinetics, st: AB, on: int, rc0: AF, T: AF, dT: AF, x: AV, par: wp.array(dtype=D), used: AF, slope: AF, y: AV3, owed: AF, melt: AF):
    c = o + wp.tid()
    if (int(st[c]) & on) != 0:
        was = crystallised(y[c])
        per = rc0[c] / capacity(k, T[c], was) * per_kelvin(k.latent, T[c])
        y[c] = grow(k, y[c], T[c], T[c] + dT[c], F(wp.max(x[c][3], D(0.0))), F(par[0]))
        now = crystallised(y[c])
        owed[c] = per * (now - was) - used[c] - slope[c] * dT[c]
        melt[c] = F(1.0) - now


@wp.func
def on_edges(k: Kinetics, g: Grid, st: AB, melt: AF, c: int) -> V3:
    """The same for the three edges of a cell: geometric mean of the full cells around each."""
    r = V3(F(1.0), F(1.0), F(1.0))
    if k.on == 0:
        return r
    for t in range(3):
        a, b = wp.max(t - 1, 0), wp.min(t + 1, 2)
        s, n = F(0.0), F(0.0)
        for i in range(4):
            q = c
            if i == 1:
                q = nbr(g, c, 2 * a)
            elif i == 2:
                q = nbr(g, c, 2 * b)
            elif i == 3:
                q = step2(g, c, 2 * a, 2 * b)
            if has(st[q], FULL):
                s += wp.log(thicker(k, melt[q]))
                n += F(1.0)
        r[t] = wp.exp(s / wp.max(n, F(1.0)))
    return r


@wp.kernel(enable_backward=False)
def thicken(o: int, k: Kinetics, g: Grid, st: AB, melt: AF, H: AV3, eta: AF, Ht: AV3):
    """Viscosities of the cells and on the edges with the crystals in them."""
    c = o + wp.tid()
    eta[c] = eta[c] * thicker(k, melt[c])
    Ht[c] = wp.cw_mul(H[c], on_edges(k, g, st, melt, c))


class Crystals:
    """Kinetics (moldsolve.crystal.Crystallisation) and the state of every cell."""

    def __init__(self, dev, n, model, cp_melt, cp_solid):
        T = np.arange(200.0, 802.0)
        table = lambda f: dev.array(np.asarray(np.broadcast_to(np.asarray(f(T) if callable(f) else f, float), T.shape), np.float32), F)
        k = self.law = Kinetics()
        k.on, k.order, k.slow, k.shift, k.T_end, k.solid_at = 1, float(model.order), float(model.slow), float(model.shift), float(model.T_end), float(model.solid_at)
        k.f, k.h, k.m, k.most = (float(a) for a in model.thickening)
        k.lnN, k.lnG, k.latent, k.cp_melt, k.cp_solid = (table(f) for f in (model.ln_nuclei, model.ln_growth, model.latent, cp_melt, cp_solid))
        self.y = dev.zeros(n, V3)
        self.owed, self.rc, self.heat, self.used, self.slope, self.melt = (dev.zeros(n, F) for _ in range(6))
        self.melt.fill_(1.0)
