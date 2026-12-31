"""What the staircase costs: pressure drop in channels whose walls do not follow the grid. No accuracy is claimed beyond the numbers printed here."""
import jax.numpy as jnp
import numpy as np
import pytest

from moldsolve.flow3d import Spacing, solve_stokes

MU = 1000.0


def pipe(n):
    """Round pipe with n cells per diameter, quarter model. Relative error of the pressure gradient (Hagen-Poiseuille)."""
    D, Q, nx = 2e-3, 1e-6, 24
    h = D / n
    y = (np.arange(n // 2) + 0.5) * h
    cav = np.broadcast_to(np.hypot(*np.meshgrid(y, y, indexing="ij")) < D / 2, (nx, n // 2, n // 2))
    g = Spacing(h, h, h, (False, False, True, False, True, False))
    q = np.zeros(cav.shape)
    q[0][cav[0]] = Q / 4 / (cav[0].sum() * g.vol)
    full = cav.copy()
    full[-1] = False
    p = np.asarray(solve_stokes(jnp.asarray(cav), jnp.asarray(full), jnp.full(cav.shape, MU), jnp.asarray(q), g, tol=1e-7).p)
    p = np.where(cav, p, 0).sum((1, 2)) / cav.sum((1, 2))
    return (p[10] - p[14]) / (4 * h) / (128 * MU * Q / (np.pi * D**4)) - 1


def tilted_slit(n, degrees, length=12):
    """Plane slit of thickness n cells, turned against the grid. Relative error of the pressure gradient."""
    H, W, Q, t = 1e-3, 1e-3, 1e-7, np.radians(degrees)
    h, s, c = H / n, np.sin(t), np.cos(t)
    size = (length * H * c + H * s, length * H * s + H * c)
    x, z = np.meshgrid(*((np.arange(int(np.ceil(X / h)) + 2) + o - 0.5) * h - (H * s if i == 0 else 0) for i, (X, o) in enumerate(zip(size, (0.137, 0.291)))), indexing="ij")
    along, across = x * c + z * s, -x * s + z * c
    cav = (across > 0) & (across < H) & (along > 0) & (along < length * H)
    gate, full = cav & (along < H), cav & (along < (length - 1) * H)
    g = Spacing(h, W, h, (False, False, True, True, False, False))
    three = lambda a: jnp.asarray(a[:, None, :])
    f = solve_stokes(three(cav), three(full), jnp.full((len(x), 1, x.shape[1]), MU), three(np.where(gate, Q / (gate.sum() * g.vol), 0.0)), g, tol=1e-7, maxiter=400)
    assert float(f.residual) < 1e-6
    m = cav & (along > 3 * H) & (along < (length - 3) * H)
    return -np.polyfit(along[m], np.asarray(f.p)[:, 0][m], 1)[0] / (12 * MU * Q / (W * H**3)) - 1


def test_round_pipe():
    e = {n: pipe(n) for n in (8, 16, 32)}
    print("pipe, cells per diameter:", {n: f"{v:+.1%}" for n, v in e.items()})
    assert abs(e[8]) < 0.12 and abs(e[16]) < 0.08 and abs(e[32]) < 0.06


@pytest.mark.parametrize("degrees", [0, 5, 20, 45])
def test_tilted_slit(degrees):
    e = {n: tilted_slit(n, degrees) for n in (8, 16, 32)}
    print(f"slit turned by {degrees} degrees, cells per thickness:", {n: f"{v:+.1%}" for n, v in e.items()})
    assert abs(e[8]) < 0.18 and abs(e[16]) < 0.08 and abs(e[32]) < 0.06
