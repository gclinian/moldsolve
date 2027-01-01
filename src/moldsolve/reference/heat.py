"""1-D heat conduction through half a plate.

Node-centred finite volumes on z in [0, b] (z=0 centre, symmetric; z=b surface,
convective). Time integration is two-stage SDIRK2: second order and L-stable, so
the sudden start of a quench does not cause oscillations as Crank-Nicolson would.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import lax

GAMMA = 1.0 - 1.0 / np.sqrt(2.0)


def z_nodes(nz: int, stretch: float = 0.0) -> np.ndarray:
    """nz nodes on [0, 1]; stretch > 0 clusters them near the surface (z=1)."""
    s = np.linspace(0.0, 1.0, nz)
    return s if stretch == 0.0 else np.tanh(stretch * s) / np.tanh(stretch)


def cell_weights(zeta: np.ndarray) -> np.ndarray:
    """Control-volume widths; they sum to 1 and are also the quadrature weights."""
    d = np.diff(zeta)
    w = np.zeros_like(zeta)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def _solve(coef, rhs, k_face, h, dz, vol_rhocp, T_inf):
    """Solve (T - rhs) = coef * F(T), with F the semi-discrete heat operator."""
    c = coef / vol_rhocp
    g = k_face / dz
    dl = jnp.concatenate([jnp.zeros(1), -c[1:] * g])
    du = jnp.concatenate([-c[:-1] * g, jnp.zeros(1)])
    d = 1.0 - dl - du
    d = d.at[-1].add(c[-1] * h)
    b = rhs.at[-1].add(c[-1] * h * T_inf)
    return lax.linalg.tridiagonal_solve(dl, d, du, b[:, None])[:, 0]


def heat_step(T, dt, *, k_fn, rhocp_fn, h, T_inf, dz, vol, picard: int):
    """Advance T by dt. `picard` extra iterations are needed only if k or cp vary with T."""

    def stage(rhs, guess):
        X = guess
        for _ in range(picard + 1):
            k = k_fn(X)
            X = _solve(GAMMA * dt, rhs, 0.5 * (k[1:] + k[:-1]), h, dz, vol * rhocp_fn(X), T_inf)
        return X

    T1 = stage(T, T)
    rate_dt = (T1 - T) / GAMMA
    return stage(T + (1.0 - GAMMA) * rate_dt, T1)
