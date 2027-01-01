"""Equations of state for packing. SI units: Pa, K, m^3/kg. Each has v(p, T), T_t(p) and compressibility(p, T)."""
from __future__ import annotations

import math
from typing import NamedTuple

from .materials import has, value
from .numeric import numpy_for, sigmoid


class Tait(NamedTuple):
    """Two-domain Tait equation. The two branches are blended over `width` kelvin, because published fits do not meet exactly. b7 to b9 add b7 exp(b8 (T - b5) - b9 p)
    to the volume of the solid: the part that has not yet crystallised just below the transition of a semi-crystalline plastic."""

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
    b7: float = 0.0
    b8: float = 0.0
    b9: float = 0.0

    def T_t(self, p):
        return self.b5 + self.b6 * p

    @property
    def later(self):
        """K. A semi-crystalline plastic is not solid as soon as the first crystals appear, but about when half of what b7 stands for has crystallised."""
        return math.log(2.0) / self.b8 if self.b7 and self.b8 else 0.0

    def T_solid(self, p):
        return self.T_t(p) - self.later

    def _branches(self, p, T):
        xp, d = numpy_for(p, T), T - self.b5
        out = []
        for b1, b2, b3, b4, b7 in ((self.b1L, self.b2L, self.b3L, self.b4L, 0.0), (self.b1S, self.b2S, self.b3S, self.b4S, self.b7)):
            v0, B = b1 + b2 * d, b3 * xp.exp(-b4 * d)
            x = b7 * xp.exp(xp.minimum(self.b8 * d, 50.0) - self.b9 * p) if b7 else 0.0
            out.append((v0 * (1 - self.C * xp.log1p(p / B)) + x, v0 * self.C / (B + p) + self.b9 * x))
        return out

    def v(self, p, T):
        (vl, _), (vs, _) = self._branches(p, T)
        w = sigmoid((T - self.T_t(p)) / self.width)
        return w * vl + (1 - w) * vs

    def v_solid(self, p, T):
        return self._branches(p, T)[1][0]

    def v_partly(self, p, T, solid):
        """With a known share `solid` that has crystallised; b7 to b9 then do not count."""
        (vl, _), (vs, _) = self._replace(b7=0.0)._branches(p, T)
        return solid * vs + (1 - solid) * vl

    def compressibility(self, p, T):
        """-(dv/dp)/v along the branches, always positive (the small jump between them is left out)."""
        (vl, cl), (vs, cs) = self._branches(p, T)
        w = sigmoid((T - self.T_t(p)) / self.width)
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

    T_solid = T_t

    def v(self, p, T):
        return self.v0 * (1 - self.kappa * p + self.alpha * (T - self.T0))

    v_solid = v

    def compressibility(self, p, T):
        return self.kappa * self.v0 / self.v(p, T)


def tait_from_yaml(doc: dict) -> Tait:
    """b1m, b1s and so on, as data sheets write them, are the same as b1L, b1S."""
    P = doc["params"]
    if "b1m" in P:
        doc = {**doc, "params": {(k[:2] + {"m": "L", "s": "S"}[k[2]] if k in {f"b{i}{x}" for i in range(1, 5) for x in "ms"} else k): v for k, v in P.items()}}
    if "B0L" in doc["params"]:                          # B = B0 exp(-B1 T) with T in Celsius
        b = {k: value(doc, k) for k in ("b1L", "b2L", "B0L", "B1L", "b1S", "b2S", "B0S", "B1S", "b5", "b6")}
        at = lambda ph: b["B0" + ph] * math.exp(-b["B1" + ph] * (b["b5"] - 273.15))
        return Tait(b["b1L"], b["b2L"], at("L"), b["B1L"], b["b1S"], b["b2S"], at("S"), b["B1S"], b["b5"], b["b6"], C=value(doc, "C_tait"))
    return Tait(*(value(doc, k) for k in ("b1L", "b2L", "b3L", "b4L", "b1S", "b2S", "b3S", "b4S", "b5", "b6")), C=value(doc, "C_tait") if has(doc, "C_tait") else 0.0894, **{k: value(doc, k) for k in ("b7", "b8", "b9") if has(doc, k)})


def frozen_strain(eos, p_freeze, T_room):
    """Linear stress-free strain, relative to the cavity, of material that solidified under p_freeze and ends at T_room without pressure."""
    return (eos.v_solid(0.0, T_room) / eos.v_solid(p_freeze, eos.T_solid(p_freeze))) ** (1 / 3) - 1
