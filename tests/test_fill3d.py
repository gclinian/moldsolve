"""3-D filling. Exact solutions first, then conservation and trends."""
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from moldsolve.reference.fill3d import _advance, fill, front_blocks
from moldsolve.grid import Spacing
from moldsolve.reference.flow3d import Vel, solve_flow, solve_stokes
from moldsolve.rheology import cross_exp, newtonian, power_law

H = 0.002


def slit(n, nz, tol=1e-8):
    """Plane channel flow of a power-law fluid: returns errors of the pressure gradient and of the velocity profile."""
    L, W, m, Q, nx = 0.02, 0.001, 5e4, 2e-7, 2 * nz
    g = Spacing(L / nx, W, H / nz, (False, False, True, True, False, False))
    cav = jnp.ones((nx, 1, nz), bool)
    q = jnp.zeros(cav.shape).at[0].set(Q / (nz * g.vol))
    f, _, _ = solve_flow(cav, cav.at[-1].set(False), q, None, power_law(m, n), g, tol=tol)
    p, i = np.asarray(f.p)[:, 0].mean(-1), nx // 2
    G = (p[i - 4] - p[i + 4]) / (8 * g.dx)
    exact = m / (H / 2) * (Q * (2 * n + 1) / (2 * n * W * (H / 2) ** 2)) ** n
    z = (np.arange(nz) + 0.5) * g.dz - H / 2
    u = Q / (W * H) * (2 * n + 1) / (n + 1) * (1 - (2 * np.abs(z) / H) ** ((n + 1) / n))
    return G / exact - 1, np.abs(np.asarray(f.vel.u[i, 0]) - u).max() / u.max()


def test_newtonian_slit_is_second_order():
    e8, e16 = slit(1.0, 8)[0], slit(1.0, 16)[0]
    print(f"slit dp/dx error: nz=8 {e8:+.2%}, nz=16 {e16:+.2%}")
    assert abs(e16) < 0.01 and 3.5 < e8 / e16 < 4.5


def test_power_law_slit():
    dp, prof = slit(0.3, 16)
    print(f"power law n=0.3, nz=16: dp/dx {dp:+.2%}, profile {prof:.2%}")
    assert abs(dp) < 0.02 and prof < 0.035      # 0.5 % and 1.3 % at nz = 32


def test_v23_radial_flow():
    """Centre-gated disc, quarter model: dp = 6 mu Q / (pi H^3) ln(r / r0)."""
    N, nz, R, Q, mu = 32, 16, 0.02, 4e-6, 1000.0
    g = Spacing(R / N, R / N, H / nz, (True, False, True, False, False, False))
    x = (np.arange(N) + 0.5) * R / N
    r = np.hypot(*np.meshgrid(x, x, indexing="ij"))[:, :, None] * np.ones(nz)
    gate = r < 0.1 * R
    f = solve_stokes(jnp.asarray(r < R), jnp.asarray(r < 0.9 * R), jnp.full(r.shape, mu), jnp.where(gate, Q / 4 / (gate.sum() * g.vol), 0.0), g, tol=1e-7)
    s = (r[..., 0] > 0.3 * R) & (r[..., 0] < 0.75 * R)
    slope = np.polyfit(np.log(r[..., 0][s]), np.asarray(f.p).mean(-1)[s], 1)[0]
    err = slope / (-6 * mu * Q / (np.pi * H**3)) - 1
    print(f"V23 disc: {err:+.2%}, Krylov {int(f.iterations)}")
    assert abs(err) < 0.01


def test_square_duct():
    """All four walls matter here, so this checks the genuinely three-dimensional part."""
    n, a, mu, Q = 16, 0.01, 1000.0, 1e-6
    g = Spacing(0.02 / 24, a / n, a / n)
    cav = jnp.ones((24, n, n), bool)
    f = solve_stokes(cav, cav.at[-1].set(False), jnp.full(cav.shape, mu), jnp.zeros(cav.shape).at[0].set(Q / (n * n * g.vol)), g, tol=1e-7)
    p = np.asarray(f.p).mean((1, 2))
    k = np.arange(1, 200, 2)
    exact = 12 * mu * Q / (a**4 * (1 - 192 / np.pi**5 * (np.tanh(k * np.pi / 2) / k**5).sum()))
    err = (p[10] - p[14]) / (4 * g.dx) / exact - 1
    print(f"square duct: {err:+.2%}")
    assert abs(err) < 0.02


def test_conduction_series():
    """A still, full plate cooled from both faces, against the series solution used for V1."""
    nz, k, rhocp, h = 32, 0.2, 2e6, 2000.0
    g = Spacing(1e-3, 1e-3, H / nz, (True,) * 4 + (False, False))
    cav = jnp.ones((1, 1, nz), bool)
    T, zero = jnp.full(cav.shape, 500.0), jnp.zeros(cav.shape)
    vel = Vel(jnp.zeros((2, 1, nz)), jnp.zeros((1, 2, nz)), jnp.zeros((1, 1, nz + 1)))
    dt, steps, f = 0.002, 1000, jnp.ones(cav.shape)
    for _ in range(steps):
        f, T = _advance(cav, cav, f, T, vel, zero, zero, zero, dt, 500.0, 300.0, h, k, rhocp, None, g)
    b, Bi, Fo = H / 2, h * H / 2 / k, k / rhocp * dt * steps / (H / 2) ** 2
    z, th = np.abs((np.arange(nz) + 0.5) * g.dz - b) / b, 0.0
    for i in range(30):
        r = brentq(lambda s: s * np.sin(s) - Bi * np.cos(s), i * np.pi, i * np.pi + np.pi / 2)
        th = th + 4 * np.sin(r) / (2 * r + np.sin(2 * r)) * np.exp(-(r**2) * Fo) * np.cos(r * z)
    err = np.abs((np.asarray(T)[0, 0] - 300) / 200 - th).max()
    print(f"conduction: max dimensionless error {err:.1e}")
    assert err < 2e-3


def plate(viscosity, *, T_melt=523.0, Q=2e-6, **kw):
    n = (16, 8, 8)
    g = Spacing(0.016 / 16, 0.008 / 8, H / 8, (False, False, True, False, False, False))
    gate = np.zeros(n, bool)
    gate[0, :3] = True
    return fill(np.ones(n, bool), gate, Q, g, viscosity, T_melt=T_melt, T_wall=353.0, k=0.1625, rhocp=1.823e6, **kw)


def test_v24_volume_and_uniform_temperature():
    r = plate(newtonian(500.0), h_wall=1e-9)
    print(f"V24: volume error {np.abs(r.history['volume_error']).max():.1e}, steps {len(r.history['t'])}")
    assert r.status == "ok" and np.abs(r.history["volume_error"]).max() < 1e-10 and r.f.min() >= 0
    assert np.isfinite(r.fill_time[r.f > 0.999999]).all()
    print(f"T range {r.history['T_min'].min():.3f} - {r.history['T_max'].max():.3f} K")
    assert r.history["T_min"].min() > 523.0 - 1e-6      # nothing cools with insulated walls


@pytest.mark.parametrize("nz", [8, 24])
def test_thin_cells(nz):
    """Many layers across a thin wall, cells up to 100 times longer than thick: every solve converges, the melt stays within its bounds, and
    the pressure at the end is that of a full slit, 12 eta U L / H^2. (Layer by layer the front used to break up, and the solver stalled.)"""
    dx, half, n, U, eta = 4e-3, 1e-3, 15, 0.1, 1e3
    g = Spacing(dx, dx, half / nz, (False, False, True, True, True, False))
    cav = np.ones((n, 1, nz), bool)
    gate = cav & (np.arange(n)[:, None, None] == 0)
    r = fill(cav, gate, U * dx * half, g, newtonian(eta), T_melt=500.0, T_wall=350.0, k=0.2, rhocp=2e6, stop_fraction=0.9999)
    h = r.history
    assert r.status == "ok" and h["residual"].max() <= 1e-4 and h["krylov"].max() < 25
    assert 0 <= r.f.min() and r.f.max() < 1 + 1e-4 and np.abs(h["volume_error"]).max() < 1e-12
    assert 350.0 < h["T_min"].min() and h["T_max"].max() < 502.0
    # One column of cells per step, each adding the pressure of a slit of its length. The last solve has two columns less than the plate:
    # the source, which has little viscosity, and the front.
    exact = 12 * eta * U * (n - 2) * dx / (2 * half) ** 2
    assert len(h["t"]) == n - 1 and abs(h["p_gate"][-1] / exact - 1) < {8: 0.01, 24: 0.002}[nz]


def test_front_blocks():
    """Blocks are as long as the coarsest cell side, do not reach through a wall, and are not used for cubic cells."""
    cav = np.ones((3, 1, 12), bool)
    cav[1, 0, 5] = False
    assert front_blocks(cav, Spacing(1.0, 1.0, 0.8)) is None
    b = np.asarray(front_blocks(cav, Spacing(1.2, 1.2, 0.1)))
    assert len(np.unique(b[0])) == 1 and len(np.unique(b[1][:, :5])) == 1 and b[1, 0, 4] != b[1, 0, 6]
    assert len(np.unique(np.asarray(front_blocks(cav, Spacing(0.4, 0.4, 0.1)))[0])) == 3


def test_v26_trends():
    """Hotter melt fills at lower pressure; slower injection leaves the melt colder."""
    eta = cross_exp(0.21, 1.48e5, 1e-17, 24294.0, eta_max=1e6)      # PMMA V825, moldsolve/data/pmma.yaml
    base, hot, slow = plate(eta), plate(eta, T_melt=543.0), plate(eta, Q=2e-7)
    pk = lambda r: float(np.interp(0.95, r.history["fraction"], r.history["p_gate"])) / 1e6     # the very last step is too grid dependent
    print(f"V26: gate pressure at 95 % filled {pk(base):.2f} MPa, +20 K melt {pk(hot):.2f} MPa; mean T {base.T.mean():.1f} K, slow {slow.T.mean():.1f} K")
    for r in (base, hot, slow):
        print(f"  status {r.status}, T {r.history['T_min'].min():.1f}-{r.history['T_max'].max():.1f} K, max substeps {r.history['substeps'].max():.0f}, max Krylov {r.history['krylov'].max():.0f}, worst residual {r.history['residual'].max():.1e}")
        assert r.status == "ok" and r.history["T_min"].min() >= 353.0 - 1e-6 and r.history["T_max"].max() < 620.0
    assert pk(hot) < pk(base) and slow.T.mean() < base.T.mean() - 5
