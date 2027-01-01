"""Crystallisation kinetics of a plastic, as functions of the temperature (K). The kernels that use them are in core/crystal.py."""
from __future__ import annotations

from typing import Any, Callable, NamedTuple

import numpy as np

from .materials import has, value

R_GAS = 8.314462618


class Crystallisation(NamedTuple):
    """order 0: Schneider's equations with nuclei N(T), 1/m^3, and growth G(T), m/s. order n > 0: Nakamura's rule with the rate K(T) = exp(ln_growth), 1/s."""

    ln_growth: Callable
    ln_nuclei: Callable = lambda T: np.zeros(np.shape(T))
    order: float = 0.0
    slow: float = 0.0               # growth goes with exp(-slow * crystallised share)
    shift: float = 0.0              # K/Pa, pressure acts like this much undercooling
    T_end: float = 600.0            # K, no crystals above
    latent: Any = 0.0               # J/kg, for a crystallised share of 1; value or function of the temperature
    solid_at: float = 0.5           # crystallised share at which the plastic no longer flows
    thickening: tuple = (0.0, 1.0, 1.0, 1.0)        # viscosity grows by 1 + f exp(-h / (most * share)^m): f, h, m, most

    def share(self, t, T, p=0.0, parts=20):
        """Crystallised share along a temperature history T(t) at constant pressure, for plots and tests."""
        y, out = np.zeros(3), [0.0]
        for a, b, Ta, Tb in zip(t[:-1], t[1:], T[:-1], T[1:]):
            for i in range(parts):
                x = Ta + (Tb - Ta) * (i + 0.5) / parts - self.shift * p
                if x >= self.T_end:
                    continue
                g = (b - a) / parts * np.exp(self.ln_growth(x) - self.slow * -np.expm1(-y[2]))
                if self.order:
                    y[0] += g
                    y[2] = y[0] ** self.order
                else:
                    n = 8 * np.pi * np.exp(self.ln_nuclei(x)) * g
                    y = np.array([y[0] + n, y[1] + g * (y[0] + n / 2), y[2] + g * (y[1] + g * (y[0] / 2 + n / 6))])
            out.append(float(-np.expm1(-y[2])))
        return np.array(out)


def hoffman_lauritzen(G0, U, Kg, Tm0, Tg):
    """ln of the growth rate G0 exp(-U / (R (T - Tg + 30))) exp(-Kg (T + Tm0) / (2 T^2 (Tm0 - T)))."""
    def f(T):
        T = np.asarray(T, float)
        d, e = np.maximum(T - Tg + 30.0, 1e-3), np.maximum(Tm0 - T, 1e-3)
        return np.maximum(np.log(G0) - U / (R_GAS * d) - Kg * (T + Tm0) / (2 * T**2 * e), -200.0)
    return f


def mandelkern(G0, ED, C3, Tm0):
    """ln of the growth rate G0 exp(-ED / (R T) - C3 Tm0 / (T (Tm0 - T)))."""
    def f(T):
        T = np.asarray(T, float)
        return np.maximum(np.log(G0) - ED / (R_GAS * T) - C3 * Tm0 / (T * np.maximum(Tm0 - T, 1e-3)), -200.0)
    return f


def from_yaml(doc: dict) -> Crystallisation | None:
    """The block `crystallisation` of a material file, or None. Growth: `growth: mandelkern` (G0, ED, C3, Tm0) or `hoffman-lauritzen` (G0, U, Kg, Tm0, Tg), or `rate` with the bell curve
    K = Kmax exp(-4 ln2 (T - Tmax)^2 / width^2) for Nakamura's rule (Kmax, Tmax, width, order). Nuclei: N0 exp((Tm0 - T) / dT0)."""
    c = doc.get("crystallisation")
    if not c:
        return None
    d = {"name": doc["name"] + ", crystallisation", "params": c}
    v = lambda *names: [value(d, k) for k in names]
    kind, more = c["growth"], {}
    if kind == "rate":
        K, T0, width, order = v("Kmax", "Tmax", "width", "order")
        grow, more = (lambda T: np.maximum(np.log(K) - 4 * np.log(2) * (np.asarray(T, float) - T0) ** 2 / width**2, -200.0)), {"order": order}
        top = T0 + 4 * width
    elif kind in ("mandelkern", "hoffman-lauritzen"):
        names, law = {"mandelkern": (("G0", "ED", "C3", "Tm0"), mandelkern), "hoffman-lauritzen": (("G0", "U", "Kg", "Tm0", "Tg"), hoffman_lauritzen)}[kind]
        grow, (N0, dT0, top) = law(*v(*names)), v("N0", "dT0", "Tm0")
        more = {"ln_nuclei": lambda T: np.log(N0) + (top - np.asarray(T, float)) / dT0}
    else:
        raise ValueError(f"{doc['name']}: crystallisation: growth is one of mandelkern, hoffman-lauritzen, rate")
    row = (doc.get("table") or {}).get("latent")
    if row:
        x, y = np.array([(a + 273.15, b) for a, b in zip(doc["table"]["T_C"], row["values"]) if b is not None], float).T
        more["latent"] = lambda T: np.interp(T, x, y)
    else:
        more["latent"] = v("latent")[0]
    for k in ("slow", "solid_at"):
        if has(d, k):
            more[k] = v(k)[0]
    if has(d, "thick_f"):
        more["thickening"] = tuple(v("thick_f", "thick_h", "thick_m", "thick_most"))
    return Crystallisation(grow, T_end=top, shift=value(doc, "b6"), **more)
