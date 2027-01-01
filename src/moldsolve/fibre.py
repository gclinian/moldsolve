"""Short fibres in a melt: how they turn, and what they do to the properties of the plastic.

Orientation is the second-order tensor A = <p p> of the fibre directions p (Advani and Tucker 1987), six numbers per cell: xx, yy, zz, xy, xz, yz. It follows the equation of
Folgar and Tucker with the reduced strain closure of Wang, O'Gara and Tucker 2008 (`slow` = their kappa). The fourth-order tensor it needs is that of the angular central Gaussian
distribution with the same A. That is the exact distribution of fibres that start at random and turn without touching each other (Montgomery-Smith et al. 2011); here it comes
from elliptic integrals, not from a fit.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import elliprd

PAIRS = ((0, 1), (0, 2), (1, 2))
RANDOM = (1 / 3, 1 / 3, 1 / 3, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Fibres:
    aspect: float                       # length / diameter
    interaction: float                  # C_I: how much fibres disturb each other
    slow: float = 1.0                   # kappa: 1 = Folgar and Tucker, smaller = orientation develops more slowly
    inlet: object = RANDOM              # orientation at the gate: six numbers, or an array over the box (..., 6), of which the cells of the gates count

    @property
    def shape(self):
        """Factor of the rate of strain in Jeffery's equation."""
        return (self.aspect**2 - 1) / (self.aspect**2 + 1)


def from_yaml(doc: dict) -> Fibres | None:
    """How the fibres of a material file turn (block `fibres`: aspect, interaction, slow), or None if it has no fibres."""
    from .materials import has, value
    if not doc.get("fibres"):
        return None
    d = {"name": doc["name"] + ", fibres", "params": doc["fibres"]}
    return Fibres(value(d, "aspect"), value(d, "interaction"), value(d, "slow") if has(d, "slow") else 1.0)


def matrix(a):
    """(..., 6) -> (..., 3, 3)"""
    a = np.asarray(a)
    return np.stack([a[..., 0], a[..., 3], a[..., 4], a[..., 3], a[..., 1], a[..., 5], a[..., 4], a[..., 5], a[..., 2]], -1).reshape(*a.shape[:-1], 3, 3)


def _second(b):
    """Eigenvalues of A from those of the Gaussian, (..., 3) with the product 1."""
    return np.stack([elliprd(b[..., (k + 1) % 3], b[..., (k + 2) % 3], b[..., k]) / 3 for k in range(3)], -1)


def _gaussian(a):
    """The other way round, by Newton's method for two logarithms."""
    L = -1.5 * np.log(a)
    L -= L.mean(-1, keepdims=True)
    for _ in range(100):
        now = np.log(_second(np.exp(L)))
        e = now - np.log(a)
        if np.abs(e).max() < 1e-9:
            return np.exp(L)
        J = np.zeros((*a.shape[:-1], 2, 2))
        for m in range(2):
            P = L.copy()
            P[..., m] += 1e-5
            P[..., 2] -= 1e-5
            J[..., m] = ((np.log(_second(np.exp(P))) - now) / 1e-5)[..., :2]
        d = np.linalg.solve(J, -e[..., :2, None])[..., 0]
        L[..., :2] += d * np.minimum(1, 1.5 / np.maximum(np.abs(d).max(-1, keepdims=True), 1e-30))
        L[..., 2] = -L[..., 0] - L[..., 1]
    raise RuntimeError("the closure table did not converge")


def _mixed(b):
    """<p1^2 p2^2> of the Gaussian with eigenvalues b."""
    a = _second(b)
    return (b[..., 0] * a[..., 0] - b[..., 1] * a[..., 1]) / (2 * (b[..., 0] - b[..., 1]))


@lru_cache
def closure_table(n=33):
    """<p1^2 p2^2> (a1 + a2) / (a1 a2) for eigenvalues a1, a2 of A, over a1 + a2 and a1 / (a1 + a2), both from 0 to 1. It lies between 1/4 and 1/2; linear interpolation is good
    to 2e-4 in <p1^2 p2^2>."""
    s, q = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    a = np.clip(np.stack([s * q, s * (1 - q), 1 - s], -1), 1e-6, None)
    a /= a.sum(-1, keepdims=True)
    b = _gaussian(a)
    near = np.abs(b[..., 0] - b[..., 1]) < 1e-4 * (b[..., 0] + b[..., 1])       # 0 / 0: the mean of two points next to it
    up, down = b * [1.01, 1 / 1.01, 1], b * [1 / 1.01, 1.01, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(near, (_mixed(up) + _mixed(down)) / 2, _mixed(b))
    return r * (a[..., 0] + a[..., 1]) / (a[..., 0] * a[..., 1])


def fourth(a):
    """<p p p p> for orientations a (..., 6), as (..., 3, 3, 3, 3)."""
    d, Q = np.linalg.eigh(matrix(a))
    d = np.clip(d, 1e-9, None)
    t, out = closure_table(), np.zeros((*d.shape[:-1], 3, 3, 3, 3))
    n, own = len(t) - 1, d.copy()
    for i, j in PAIRS:
        s = d[..., i] + d[..., j]
        x, y = np.clip(s, 0, 1) * n, d[..., i] / s * n
        k, m = np.minimum(x.astype(int), n - 1), np.minimum(y.astype(int), n - 1)
        x, y = x - k, y - m
        v = ((1 - x) * ((1 - y) * t[k, m] + y * t[k, m + 1]) + x * ((1 - y) * t[k + 1, m] + y * t[k + 1, m + 1])) * d[..., i] * d[..., j] / s
        for p in ((i, i, j, j), (j, j, i, i), (i, j, i, j), (i, j, j, i), (j, i, i, j), (j, i, j, i)):
            out[(..., *p)] = v
        own[..., i] -= v
        own[..., j] -= v
    for i in range(3):
        out[..., i, i, i, i] = own[..., i]
    return np.einsum("...ia,...jb,...kc,...ld,...abcd->...ijkl", Q, Q, Q, Q, out, optimize=True)
