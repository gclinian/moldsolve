"""Prony fits and the E(t) -> G(t) conversion at constant bulk modulus K."""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def series(t, c, tau):
    return np.exp(-np.asarray(t)[..., None] / tau) @ c


def fit_positive(t, y, tau, basis=lambda t, tau: np.exp(-t[:, None] / tau)):
    """Non-negative Prony weights, least squares in RELATIVE error."""
    return nnls(basis(t, tau) / y[:, None], np.ones_like(y), maxiter=50 * len(tau))[0]


def fit_signed(t, y, tau, floor, ridge=1e-3):
    """Weights of either sign, for kernels that change sign (PS strain-optical coefficient).

    Residuals are scaled by |y| + floor; the small ridge term stops neighbouring branches
    from cancelling each other with huge opposite weights.
    """
    s = 1.0 / (np.abs(y) + floor)
    A = np.exp(-t[:, None] / tau)
    scale = np.sqrt(len(t)) * ridge / np.abs(y).max()
    M = np.vstack([A * s[:, None], scale * np.eye(len(tau))])
    return np.linalg.lstsq(M, np.append(y * s, np.zeros(len(tau))), rcond=None)[0]


def shear_quasi_elastic(E, K):
    """G = 3KE / (9K - E), applied to the relaxation functions at equal time."""
    return 3 * K * E / (9 * K - E)


def shear_exact(E_i, tau_i, K, tau, p=None):
    """Exact interconversion for constant K, done on Carson transforms: G* = 3K E* / (9K - E*).

    G* is matched on the positive real p axis by a non-negative Prony series.
    """
    p = np.logspace(-np.log10(tau.max()) - 2, -np.log10(tau.min()) + 2, 600) if p is None else p
    carson = lambda p, tau: p[:, None] * tau / (1 + p[:, None] * tau)
    Ec = carson(p, tau_i) @ E_i
    return fit_positive(p, 3 * K * Ec / (9 * K - Ec), tau, basis=carson)
