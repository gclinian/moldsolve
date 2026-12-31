"""Recursive updates for linear viscoelastic memory integrals."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

R_GAS = 8.314462618
LN10 = float(np.log(10.0))
LOG10_AT_MAX = 80.0  # beyond this the material is frozen on any timescale; avoids overflow


def phi(x):
    """(1 - exp(-x)) / x, accurate for x -> 0 and safe to differentiate."""
    small = x < 1e-5
    xs = jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 - x / 2 + x * x / 6, -jnp.expm1(-xs) / xs)


def decay(memory, amplitude, x, increment):
    """One step of  M_i <- exp(-x_i) M_i + A_i phi(x_i) * increment."""
    return jnp.exp(-x) * memory + amplitude * phi(x) * increment


def log10_shift_two_branch(T, *, Tg, C1, C2, slope_g, dT_cap):
    """Level 0: WLF above Tg, straight line (capped) below."""
    d = T - Tg
    above = d > 0
    wlf = -C1 * d / (C2 + jnp.where(above, d, 0.0))
    return jnp.where(above, wlf, slope_g * jnp.minimum(-d, dT_cap))


def log10_shift_wlf_tf(Tf, *, Tr, C1, C2):
    """WLF evaluated at the fictive ("effective") temperature: Shyu 2003 eq 8, base 10.

    The paper prints `exp`, but its worked numbers (10^24.5, 10^2.65) need base 10.
    """
    d = Tf - Tr
    den = C2 + d
    ok = den > 1e-3
    val = -C1 * d / jnp.where(ok, den, 1.0)
    return jnp.where(ok, jnp.minimum(val, LOG10_AT_MAX), LOG10_AT_MAX)


def log10_shift_tnm(T, Tf, *, dH, x, Tr):
    """Tool-Narayanaswamy-Moynihan shift."""
    val = dH / R_GAS * (x / T + (1.0 - x) / Tf - 1.0 / Tr) / LN10
    return jnp.minimum(val, LOG10_AT_MAX)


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

    def log_a(self, T, p=0.0):
        """Natural logarithm of the shift factor."""
        d = T - self.Tr - self.s * jnp.maximum(p, 0.0)
        up = jnp.maximum(d, 0.0)
        return jnp.where(d > 0, -LN10 * self.C1 * up / (self.C2 + up), jnp.minimum(-self.C3 * d, LN10 * LOG10_AT_MAX))

    def T_set(self, p=0.0, lasting=0.1):
        """Temperature below which stress takes more than `lasting` seconds to relax (mean over the modes, by modulus): the material holds a shape instead of flowing."""
        need = np.log10(np.dot(self.G, self.tau) / sum(self.G) / lasting)         # decades by which it must be faster than at Tr
        if need >= self.C1:
            return jnp.full(jnp.shape(p), jnp.inf)
        d = need * self.C2 / (self.C1 - need) if need > 0 else (need * LN10 / self.C3 if self.C3 > 0 else -jnp.inf)
        return self.Tr + d + self.s * jnp.maximum(p, 0.0)

    def step(self, T, p, dt):
        """For one time step, per mode: the part of the stress that is left, and the effective viscosity (stress = left * old + 2 eta * rate).
        Exact for a constant rate: eta is G tau for a mode that relaxes within the step, and G dt for one that does not relax at all."""
        shape = (-1,) + (1,) * jnp.ndim(T)
        x = jnp.exp(jnp.log(dt) - self.log_a(T, p)) / jnp.reshape(jnp.asarray(self.tau), shape)
        return jnp.exp(-x), jnp.reshape(jnp.asarray(self.G), shape) * dt * phi(x)


def glass_from_yaml(doc: dict) -> Glass:
    v = lambda k: float(doc["params"][k]["value"])
    return Glass(tuple(float(x) for x in doc["glass"]["G_Pa"]), tuple(float(x) for x in doc["glass"]["tau_s"]), v("WLF_Tr"), v("WLF_C1"), v("WLF_C2"), v("WLF_C3"), v("b6"))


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
