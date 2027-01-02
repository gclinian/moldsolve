"""Solidified plastic: viscoelastic with the relaxation data of the material file, or elastic."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .numeric import numpy_for

LN10 = float(np.log(10.0))
LOG10_AT_MAX = 80.0  # beyond this the material is frozen on any timescale; avoids overflow


def phi(x):
    """(1 - exp(-x)) / x, accurate for x -> 0 and safe to differentiate."""
    xp, small = numpy_for(x), x < 1e-5
    xs = xp.where(small, 1.0, x)
    return xp.where(small, 1.0 - x / 2 + x * x / 6, -xp.expm1(-xs) / xs)


class Ageing(NamedTuple):
    """Relaxation of a glass far below its transition, where it gets slower in proportion to the age of the glass (Struik, Physical Aging in Amorphous Polymers and Other Materials, 1977).
    Z, the age divided by the relaxation time, depends on the temperature only. The shape of the relaxation is that of the spectrum, which Struik finds to be exp(-u^(1/3)) for all glasses."""

    T_one: float        # K, where Z = 1
    decade: float       # K, over which Z falls to a tenth
    least: float        # of Z, at low temperature
    beat: float         # s at Tr, time in which the spectrum relaxes as much as exp(-u^(1/3)) does by u = 1

    def Z(self, T):
        xp = numpy_for(T)
        return xp.maximum(self.least, 10.0 ** ((T - self.T_one) / self.decade))


YOUNG = 0.1     # s, age of the glass when it sets: what holds its stress for this long counts as solid (Glass.T_set)


class Glass(NamedTuple):
    """Relaxation of the deviatoric stress near and below the glass transition: Maxwell modes and one time-temperature shift.
    WLF above Tr, ln a = -C3 (T - Tr) below. Pressure moves the whole curve by s kelvin per pascal, like the glass transition."""

    G: tuple            # Pa
    tau: tuple          # s, at Tr and zero pressure
    Tr: float
    C1: float           # base 10
    C2: float
    C3: float           # 1/K, natural exponent
    s: float = 0.0
    ageing: Ageing | None = None

    def log_a(self, T, p=0.0):
        """Natural logarithm of the shift factor."""
        xp = numpy_for(T, p)
        d = T - self.Tr - self.s * xp.maximum(p, 0.0)
        up = xp.maximum(d, 0.0)
        return xp.where(d > 0, -LN10 * self.C1 * up / (self.C2 + up), xp.minimum(-self.C3 * d, LN10 * LOG10_AT_MAX))

    def T_set(self, p=0.0, lasting=0.1):
        """Temperature below which stress takes more than `lasting` seconds to relax (mean over the modes, by modulus): the material holds a shape instead of flowing."""
        xp = numpy_for(p)
        need = np.log10(np.dot(self.G, self.tau) / sum(self.G) / lasting)         # decades by which it must be faster than at Tr
        if need >= self.C1:
            return xp.full(xp.shape(p), xp.inf)
        d = need * self.C2 / (self.C1 - need) if need > 0 else (need * LN10 / self.C3 if self.C3 > 0 else -xp.inf)
        return self.Tr + d + self.s * xp.maximum(p, 0.0)

    def clock(self, T, p, dt, age=None):
        """s at Tr that count for a time step dt: by the shift with temperature, or by ageing if that is faster. age: s since the glass has set, inf where it has not."""
        xp = numpy_for(T, p, dt)
        t = xp.exp(xp.log(dt) - self.log_a(T, p))
        return t if self.ageing is None or age is None else xp.maximum(t, self.ageing.beat * self.ageing.Z(xp.minimum(T, self.ageing.T_one + 2 * self.ageing.decade)) * xp.log1p(dt / (age + YOUNG)))

    def step(self, T, p, dt, age=None):
        """For one time step, per mode: the part of the stress that is left, and the effective viscosity (stress = left * old + 2 eta * rate).
        Exact for a constant rate: eta is G tau for a mode that relaxes within the step, and G dt for one that does not relax at all."""
        xp, shape = numpy_for(T, p, dt), (-1,) + (1,) * np.ndim(T)
        x = self.clock(T, p, dt, age) / xp.reshape(xp.asarray(self.tau), shape)
        return xp.exp(-x), xp.reshape(xp.asarray(self.G), shape) * dt * phi(x)


class Elastic(NamedTuple):
    """A solid that is elastic from the moment it sets until ejection, for materials without relaxation data. Stress that really relaxes just below the transition stays in."""

    G: tuple            # Pa, one value: the shear modulus
    rigid: bool = True


def sets_at(eos, solid, p=0.0) -> float:
    """K: below this temperature the packing stage takes the plastic as solid: where stress lasts, or the transition in the p-v-T data if that is higher. Crystallisation with its own kinetics is not in it."""
    T = float(eos.T_solid(p))
    return T if solid is None or getattr(solid, "rigid", False) else max(T, float(solid.T_set(p)))


def solid_from_yaml(doc: dict):
    """The relaxation data of the material file if it has any, else an elastic solid from Young's modulus and Poisson's ratio (E_glass, nu_glass, or E and nu) or the shear modulus G_solid, else None.
    With fibres always elastic, with the shear modulus that the whole has when they point everywhere."""
    from .materials import has, value
    if doc.get("fibres"):
        from . import composite
        mix = composite.from_yaml(doc)
        if mix is None:
            return None
        E, nu = mix.average()
        return Elastic((E / (2 * (1 + nu)),))
    if "glass" in doc:
        return glass_from_yaml(doc)
    if has(doc, "G_solid"):
        return Elastic((value(doc, "G_solid"),))
    for E, nu in (("E_glass", "nu_glass"), ("E", "nu")):
        if has(doc, E) and has(doc, nu):
            return Elastic((value(doc, E) / (2 * (1 + value(doc, nu))),))
    return None


def glass_from_yaml(doc: dict) -> Glass:
    v = lambda k: float(doc["params"][k]["value"])
    G, tau = (tuple(float(x) for x in doc["glass"][k]) for k in ("G_Pa", "tau_s"))
    return Glass(G, tau, v("WLF_Tr"), v("WLF_C1"), v("WLF_C2"), v("WLF_C3"), v("b6"), ageing_from_yaml(doc, G, tau))


def ageing_from_yaml(doc: dict, G, tau) -> Ageing | None:
    """From the temperatures at which the relaxation time of the glass is as long as its age and ten times as long (ageing_T1, ageing_T10), if the material file has them."""
    from .materials import has, value
    if not (has(doc, "ageing_T1") and has(doc, "ageing_T10")):
        return None
    one, ten = value(doc, "ageing_T1"), value(doc, "ageing_T10")
    if not one > ten:
        raise ValueError(f"{doc['name']}: ageing_T1 must be above ageing_T10, the glass relaxes faster when it is warmer")
    return Ageing(one, one - ten, value(doc, "ageing_least") if has(doc, "ageing_least") else 0.01, beat(G, tau))


def beat(G, tau) -> float:
    """s: the time by which the spectrum has to be shifted to look most like exp(-u^(1/3))."""
    from scipy.optimize import minimize_scalar
    G, tau, u = np.asarray(G, float), np.asarray(tau, float), np.logspace(-3, 0.5, 60)
    miss = lambda q: np.sum((np.exp(-np.exp(q) * u[:, None] / tau) @ G / G.sum() - np.exp(-np.cbrt(u))) ** 2)
    start = np.linspace(np.log(tau.min()), np.log(tau.max()) + 5, 60)
    i = int(np.argmin([miss(q) for q in start]))
    return float(np.exp(minimize_scalar(miss, bounds=(start[max(i - 1, 0)], start[min(i + 1, 59)]), method="bounded").x))


def kww_prony(beta: float, n: int = 24, lo: float = -7.0, hi: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Non-negative Prony weights for exp(-(t/tau)^beta): returns (weights, tau_i/tau)."""
    from scipy.optimize import nnls

    if beta == 1.0:
        return np.ones(1), np.ones(1)
    ratio = np.logspace(lo, hi, n)
    t = np.logspace(lo - 1, 2.0, 400)
    A = np.exp(-t[:, None] / ratio[None, :])
    y = np.exp(-(t**beta))
    big = 1e3  # row that pins the sum of weights to one, so Tf = T at t = 0
    w, _ = nnls(np.vstack([A, big * np.ones(n)]), np.append(y, big))
    keep = w > 0
    return w[keep] / w[keep].sum(), ratio[keep]
