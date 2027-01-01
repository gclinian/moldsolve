"""Stiffness and free contraction of a plastic with short fibres, from those of its two parts and the orientation of the fibres.

Fibres that all point one way: Mori and Tanaka's average with Eshelby's tensor of a long spheroid (Tandon and Weng 1984; the most accurate of the simple estimates according to Tucker and Liang 1999).
The free contraction of such a piece follows from its stiffness without another assumption (Levin 1967). Other orientations: the average over all directions, with the second- and fourth-order orientation
tensors (Advani and Tucker 1987), of the stiffness and of the stress that would hold the contraction back. Strains in the order xx, yy, zz, xy, xz, yz.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .fibre import RANDOM, fourth, matrix
from .materials import has, value

ORDER = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
SCALE = np.array([1.0, 1.0, 1.0, 2**0.5, 2**0.5, 2**0.5])           # makes products of 6 x 6 matrices those of the tensors
ONE = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])


def _six(T):
    """(3, 3, 3, 3) -> (6, 6), scaled."""
    return np.array([[T[i, j, k, l] for k, l in ORDER] for i, j in ORDER]) * SCALE[:, None] * SCALE


def _isotropic(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return lam * np.outer(ONE, ONE) + 2 * mu * np.eye(6)


def eshelby(t: float, nu: float) -> np.ndarray:
    """Strain of a spheroid that wants to change its shape inside a body that holds it, per strain of the free spheroid; (6, 6), scaled. Axis x, length / diameter t > 1."""
    q, a = t * t - 1, 1 - 2 * nu
    g = t / q**1.5 * (t * q**0.5 - np.arccosh(t))
    S = np.zeros((3, 3, 3, 3))
    S[0, 0, 0, 0] = (a + (3 * t * t - 1) / q - (a + 3 * t * t / q) * g) / (2 * (1 - nu))
    S[1, 1, 1, 1] = S[2, 2, 2, 2] = 3 * t * t / (8 * (1 - nu) * q) + (a - 9 / (4 * q)) * g / (4 * (1 - nu))
    S[1, 1, 2, 2] = S[2, 2, 1, 1] = (t * t / (2 * q) - (a + 3 / (4 * q)) * g) / (4 * (1 - nu))
    S[1, 1, 0, 0] = S[2, 2, 0, 0] = -t * t / (2 * (1 - nu) * q) + (3 * t * t / q - a) * g / (4 * (1 - nu))
    S[0, 0, 1, 1] = S[0, 0, 2, 2] = (-(a + 1 / q) + (a + 3 / (2 * q)) * g) / (2 * (1 - nu))
    S[1, 2, 1, 2] = (t * t / (2 * q) + (a - 3 / (4 * q)) * g) / (4 * (1 - nu))
    S[0, 1, 0, 1] = S[0, 2, 0, 2] = (a - (t * t + 1) / q - (a - 3 * (t * t + 1) / q) * g / 2) / (4 * (1 - nu))
    return _six(S)


@dataclass(frozen=True)
class Composite:
    """Plastic (matrix) and fibres, both isotropic. share: of the volume that is fibre."""
    E: float                    # Pa, plastic
    nu: float
    E_fibre: float
    nu_fibre: float
    alpha_fibre: float          # 1/K, linear
    share: float
    aspect: float               # length / diameter of the fibres

    @cached_property
    def aligned(self) -> np.ndarray:
        """Stiffness if all fibres point along x, (6, 6), scaled."""
        m, f, I = _isotropic(self.E, self.nu), _isotropic(self.E_fibre, self.nu_fibre), np.eye(6)
        alone = np.linalg.inv(I + eshelby(self.aspect, self.nu) @ np.linalg.solve(m, f - m))
        return m + self.share * (f - m) @ alone @ np.linalg.inv((1 - self.share) * I + self.share * alone)

    @cached_property
    def _mix(self):
        """Free strain along and across aligned fibres, (2, 2), per free strain of plastic and fibre."""
        m, f = (np.linalg.inv(_isotropic(*x)) for x in ((self.E, self.nu), (self.E_fibre, self.nu_fibre)))
        fibre = ((np.linalg.inv(self.aligned) - m) @ np.linalg.solve(f - m, ONE))[:2]
        return np.stack([1 - fibre, fibre], 1)

    def stiffness(self, a) -> np.ndarray:
        """(..., 6, 6) for strains with the shear angles, as moldsolve.core.elastic takes it. a: orientation (..., 6)."""
        C = self.aligned / (SCALE[:, None] * SCALE)
        x1111, x2222, x1122, x2233, x1212 = C[0, 0], C[1, 1], C[0, 1], C[1, 2], C[3, 3]
        b = (x1111 + x2222 - 2 * x1122 - 4 * x1212, x1122 - x2233, x1212 + (x2233 - x2222) / 2, x2233, (x2222 - x2233) / 2)
        A, A4, d = matrix(a), fourth(a), np.eye(3)
        out = np.empty((*A.shape[:-2], 6, 6))
        for p, (i, j) in enumerate(ORDER):
            for q, (k, l) in enumerate(ORDER):
                out[..., p, q] = (b[0] * A4[..., i, j, k, l] + b[1] * (A[..., i, j] * d[k, l] + A[..., k, l] * d[i, j]) + b[2] * (A[..., i, k] * d[j, l] + A[..., i, l] * d[j, k] + A[..., j, l] * d[i, k] + A[..., j, k] * d[i, l])
                                  + b[3] * d[i, j] * d[k, l] + b[4] * (d[i, k] * d[j, l] + d[i, l] * d[j, k]))
        return out

    def _holding(self, a):
        """Stress (..., 6) that holds back a free strain of 1 of the plastic, the same for the fibres, and the change of volume (...,) that each would give."""
        a, C, out = np.asarray(a, float), self.aligned, []
        bulk = np.linalg.solve(self.stiffness(a), np.broadcast_to(ONE, a.shape)[..., None])[..., 0]          # C^-1 : 1
        for along, across in self._mix.T:
            s1, s2 = C[0, 0] * along + 2 * C[0, 1] * across, C[0, 1] * along + (C[1, 1] + C[1, 2]) * across
            s = -((s1 - s2) * a + s2 * ONE)
            out.append((s, -(s * bulk).sum(-1)))
        return out

    def held(self, a, volume, fibre, which=None) -> np.ndarray:
        """Stress (..., 6) that would keep a piece from changing, if free it would change its volume by the fraction `volume`, and its fibres alone would have the linear strain `fibre`.
        a: orientation (..., 6). which: number of the orientation of every piece, if there are only a few."""
        (sp, vp), (sf, vf) = self._holding(a)
        if which is not None:
            sp, vp, sf, vf = sp[which], vp[which], sf[which], vf[which]
        volume, fibre = np.asarray(volume, float), np.asarray(fibre, float)
        plastic = (volume - vf * fibre) / vp                        # what the plastic alone would do, so that the whole gives this change of volume
        return plastic[..., None] * sp + fibre[..., None] * sf

    def average(self, a=RANDOM):
        """Young's modulus and Poisson's ratio of the isotropic material that is closest to this orientation in compression and shear."""
        C = self.stiffness(np.asarray(a, float))
        K = C[:3, :3].sum() / 9
        G = (np.trace(C[:3, :3]) - C[:3, :3].sum() / 3) / 10 + np.trace(C[3:, 3:]) / 5
        return 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G))


def from_yaml(doc: dict) -> Composite | None:
    """The block `fibres` of a material file; None if there is none, or if it lacks what this needs (materials.lacking names it)."""
    if not doc.get("fibres") or lacking(doc):
        return None
    v = lambda k: value({"name": doc["name"] + ", fibres", "params": doc["fibres"]}, k)
    if has({"params": doc["fibres"]}, "share_by_volume"):
        share = v("share_by_volume")
    else:                                                           # the density of the whole is that of the p-v-T data
        from .pvt import tait_from_yaml
        share = v("share_by_weight") / float(tait_from_yaml(doc).v(0.0, 296.15)) / v("density")
    return Composite(v("E_plastic"), v("nu_plastic"), v("E"), v("nu"), v("alpha"), share, v("aspect"))


def lacking(doc: dict) -> list[str]:
    """Entries of the block `fibres` that are missing for stiffness and contraction."""
    d = {"params": doc["fibres"]}
    share = [] if has(d, "share_by_volume") else [k for k in ("share_by_weight", "density") if not has(d, k)]
    return [f"fibres.{k}" for k in share + [k for k in ("E_plastic", "nu_plastic", "E", "nu", "alpha", "aspect") if not has(d, k)]]
