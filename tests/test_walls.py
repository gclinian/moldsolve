"""What the staircase costs: pressure drop in channels whose walls do not follow the grid. No accuracy is claimed beyond the numbers printed here."""
import jax.numpy as jnp
import numpy as np
import pytest

from moldsolve.core import law
from moldsolve.core.fill import Filling
from moldsolve.core.stokes import FULL, HELD, PART
from moldsolve.grid import Spacing
from moldsolve.reference.flow3d import solve_stokes

MU = 1000.0


def push(part, gate, end, sym, h, device):
    """Pressure and velocity (on the low faces) with 1 MPa at the gate and none at the end, from the solver in Warp."""
    F = Filling(part, [gate], sym, h, lambda d: law.make(d, law.newtonian(), lambda T, p: np.full(np.shape(T), np.log(MU)), 1.0), T_melt=500.0, T_wall=500.0, k=0.2, rhocp=2e6, h_wall=1e-9, device=device)
    F.set_wall(0.0)
    state = np.where(F.num.kind == 1, PART | FULL, 0).astype(np.uint8)
    state[F.gates[0]], state[F.num.pack(end)] = PART | HELD, PART
    F.flow.state.assign(state), F.flow.held.assign(np.where(F.gates[0], 1e6, 0.0))
    for i in range(8):
        F.update()
        F.flow.solve(tol=1e-7, fresh=i == 0, maxiter=300)
    x = F.num.unpack(F.flow.x.numpy())
    return x[..., 3], x[..., :3]


def pipe(n, device=None):
    """Round pipe with n cells per diameter, quarter model. Relative error of the pressure gradient (Hagen-Poiseuille)."""
    D, Q, nx = 2e-3, 1e-6, 24
    h = D / n
    y = (np.arange(n // 2) + 0.5) * h
    cav = np.broadcast_to(np.hypot(*np.meshgrid(y, y, indexing="ij")) < D / 2, (nx, n // 2, n // 2))
    sym = (False, False, True, False, True, False)
    if device:
        gate, end = np.zeros(cav.shape, bool), np.zeros(cav.shape, bool)
        gate[0], end[-1] = cav[0], cav[-1]
        p, u = push(cav.copy(), gate, end, sym, (h, h, h), device)
        p = np.where(cav, p, 0).sum((1, 2)) / cav.sum((1, 2))
        return (p[10] - p[14]) / (4 * h) / (128 * MU * 4 * u[12, ..., 0].sum() * h**2 / (np.pi * D**4)) - 1
    g = Spacing(h, h, h, sym)
    q = np.zeros(cav.shape)
    q[0][cav[0]] = Q / 4 / (cav[0].sum() * g.vol)
    full = cav.copy()
    full[-1] = False
    p = np.asarray(solve_stokes(jnp.asarray(cav), jnp.asarray(full), jnp.full(cav.shape, MU), jnp.asarray(q), g, tol=1e-7).p)
    p = np.where(cav, p, 0).sum((1, 2)) / cav.sum((1, 2))
    return (p[10] - p[14]) / (4 * h) / (128 * MU * Q / (np.pi * D**4)) - 1


def tilted_slit(n, degrees, length=12, device=None):
    """Plane slit of thickness n cells, turned against the grid. Relative error of the pressure gradient."""
    H, W, Q, t = 1e-3, 1e-3, 1e-7, np.radians(degrees)
    h, s, c = H / n, np.sin(t), np.cos(t)
    size = (length * H * c + H * s, length * H * s + H * c)
    x, z = np.meshgrid(*((np.arange(int(np.ceil(X / h)) + 2) + o - 0.5) * h - (H * s if i == 0 else 0) for i, (X, o) in enumerate(zip(size, (0.137, 0.291)))), indexing="ij")
    along, across = x * c + z * s, -x * s + z * c
    cav = (across > 0) & (across < H) & (along > 0) & (along < length * H)
    gate, full = cav & (along < H), cav & (along < (length - 1) * H)
    sym = (False, False, True, True, False, False)
    m = cav & (along > 3 * H) & (along < (length - 3) * H)
    if device:
        p, u = push(cav[:, None], (cav & (along < H))[:, None], (cav & ~full)[:, None], sym, (h, W, h), device)
        return -np.polyfit(along[m], p[:, 0][m], 1)[0] / (12 * MU * u[len(x) // 2, 0, :, 0].sum() * W * h / (W * H**3)) - 1
    g = Spacing(h, W, h, sym)
    three = lambda a: jnp.asarray(a[:, None, :])
    f = solve_stokes(three(cav), three(full), jnp.full((len(x), 1, x.shape[1]), MU), three(np.where(gate, Q / (gate.sum() * g.vol), 0.0)), g, tol=1e-7, maxiter=400)
    assert float(f.residual) < 1e-6
    return -np.polyfit(along[m], np.asarray(f.p)[:, 0][m], 1)[0] / (12 * MU * Q / (W * H**3)) - 1


@pytest.fixture(params=["warp", "jax"])
def on(request, device):
    return device if request.param == "warp" else None


def test_round_pipe(on):
    e = {n: pipe(n, on) for n in (8, 16, 32)}
    print("pipe, cells per diameter:", {n: f"{v:+.1%}" for n, v in e.items()})
    assert abs(e[8]) < 0.12 and abs(e[16]) < 0.08 and abs(e[32]) < 0.06


@pytest.mark.parametrize("degrees", [0, 5, 20, 45])
def test_tilted_slit(degrees, on):
    e = {n: tilted_slit(n, degrees, device=on) for n in (8, 16, 32)}
    print(f"slit turned by {degrees} degrees, cells per thickness:", {n: f"{v:+.1%}" for n, v in e.items()})
    assert abs(e[8]) < 0.18 and abs(e[16]) < 0.08 and abs(e[32]) < 0.06
