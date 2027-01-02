"""Generalised-Newtonian viscosity models, called as eta(rate, T, p). SI units; rate is the shear rate sqrt(2 D:D) in 1/s."""
from __future__ import annotations

from .materials import value
from .numeric import numpy_for


def newtonian(mu):
    return lambda rate, T, p=0.0: numpy_for(rate).full_like(rate, mu)


def power_law(m, n, rate_min=1e-6):
    """eta = m * rate^(n-1)"""
    return lambda rate, T, p=0.0: m * numpy_for(rate).maximum(rate, rate_min) ** (n - 1.0)


def cross_exp(n, tau_star, B, T_b, eta_max=1e8):
    """Cross model with eta0 = B exp(T_b / T)."""

    def eta(rate, T, p=0.0):
        xp = numpy_for(rate, T, p)
        eta0 = xp.minimum(B * xp.exp(T_b / T), eta_max)
        return eta0 / (1.0 + (eta0 * rate / tau_star) ** (1.0 - n))

    return eta


def cross_wlf(n, tau_star, D1, D2, A1, A2, eta_max=1e8):
    """Cross-WLF at zero pressure: eta0 = D1 exp(-A1 (T - D2) / (A2 + T - D2)). Below D2 the melt is taken as solid."""

    def eta(rate, T, p=0.0):
        xp = numpy_for(rate, T, p)
        d = xp.maximum(T - D2, 0.0)
        eta0 = xp.minimum(D1 * xp.exp(-A1 * d / (A2 + d)), eta_max)
        eta0 = xp.where(T > D2, eta0, eta_max)
        return eta0 / (1.0 + (eta0 * rate / tau_star) ** (1.0 - n))

    return eta


def cross_7(n, tau_star, H, T0, c1, c2, s, eta_max=1e8):
    """Cross model with eta0 = H exp(-c1 (T - T0 - s p) / (c2 + T - T0)): pressure shifts the glass transition by s kelvin per pascal."""

    def eta(rate, T, p=0.0):
        xp = numpy_for(rate, T, p)
        d = T - T0
        x = -c1 * (d - s * xp.maximum(p, 0.0)) / xp.maximum(c2 + d, 1.0)
        eta0 = xp.minimum(H * xp.exp(xp.minimum(x, 50.0)), eta_max)
        return eta0 / (1.0 + (eta0 * rate / tau_star) ** (1.0 - n))

    return eta


def viscosity_from_yaml(doc: dict, eta_max: float = 1e8):
    """The viscosity law that the material file has data for: cross_7 (cross_H ... or cross_D1 ...) or cross_exp (cross_B ...)."""
    v = lambda *names: [value(doc, "cross_" + n) for n in names]
    if "cross_H" in doc["params"]:
        return cross_7(*v("n", "tau", "H", "T0", "c1", "c2", "s"), eta_max=eta_max)
    if "cross_D1" in doc["params"]:                                                     # the same law in the form of data sheets
        return cross_7(*v("n", "tau", "D1", "D2", "A1", "A2"), value(doc, "cross_D3") if "cross_D3" in doc["params"] else 0.0, eta_max=eta_max)
    if "cross_B" in doc["params"]:
        return cross_exp(*v("n", "tau", "B", "Tb"), eta_max=eta_max)
    raise KeyError(f"{doc['name']}: no viscosity data (cross_...) in the material file")
