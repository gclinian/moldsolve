"""Equations of state for packing. SI units: Pa, K, m^3/kg. Each has v(p, T), T_t(p) and compressibility(p, T)."""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .materials import value


class Tait(NamedTuple):
    """Two-domain Tait equation. The two branches are blended over `width` kelvin, because published fits do not meet exactly."""

    b1L: float
    b2L: float
    b3L: float
    b4L: float
    b1S: float
    b2S: float
    b3S: float
    b4S: float
    b5: float
    b6: float
    C: float = 0.0894
    width: float = 1.0

    def T_t(self, p):
        return self.b5 + self.b6 * p

    def _branches(self, p, T):
        d = T - self.b5
        out = []
        for b1, b2, b3, b4 in ((self.b1L, self.b2L, self.b3L, self.b4L), (self.b1S, self.b2S, self.b3S, self.b4S)):
            v0, B = b1 + b2 * d, b3 * jnp.exp(-b4 * d)
            out.append((v0 * (1 - self.C * jnp.log1p(p / B)), v0 * self.C / (B + p)))
        return out

    def v(self, p, T):
        (vl, _), (vs, _) = self._branches(p, T)
        w = jax.nn.sigmoid((T - self.T_t(p)) / self.width)
        return w * vl + (1 - w) * vs

    def v_solid(self, p, T):
        return self._branches(p, T)[1][0]

    def compressibility(self, p, T):
        """-(dv/dp)/v along the branches, always positive (the small jump between them is left out)."""
        (vl, cl), (vs, cs) = self._branches(p, T)
        w = jax.nn.sigmoid((T - self.T_t(p)) / self.width)
        return (w * cl + (1 - w) * cs) / (w * vl + (1 - w) * vs)


class Linear(NamedTuple):
    """v = v0 (1 - kappa p + alpha (T - T0)), for tests with exact solutions."""

    v0: float
    kappa: float
    alpha: float
    T0: float
    T_freeze: float = 0.0

    def T_t(self, p):
        return self.T_freeze + 0.0 * p

    def v(self, p, T):
        return self.v0 * (1 - self.kappa * p + self.alpha * (T - self.T0))

    v_solid = v

    def compressibility(self, p, T):
        return self.kappa * self.v0 / self.v(p, T)


def tait_from_yaml(doc: dict) -> Tait:
    if "B0L" in doc["params"]:                          # B = B0 exp(-B1 T) with T in Celsius
        b = {k: value(doc, k) for k in ("b1L", "b2L", "B0L", "B1L", "b1S", "b2S", "B0S", "B1S", "b5", "b6")}
        at = lambda ph: b["B0" + ph] * math.exp(-b["B1" + ph] * (b["b5"] - 273.15))
        return Tait(b["b1L"], b["b2L"], at("L"), b["B1L"], b["b1S"], b["b2S"], at("S"), b["B1S"], b["b5"], b["b6"], C=value(doc, "C_tait"))
    return Tait(*(value(doc, k) for k in ("b1L", "b2L", "b3L", "b4L", "b1S", "b2S", "b3S", "b4S", "b5", "b6")), C=value(doc, "C_tait"))


def frozen_strain(eos, p_freeze, T_room):
    """Linear stress-free strain, relative to the cavity, of material that solidified under p_freeze and ends at T_room without pressure."""
    return (eos.v_solid(0.0, T_room) / eos.v_solid(p_freeze, eos.T_t(p_freeze))) ** (1 / 3) - 1
