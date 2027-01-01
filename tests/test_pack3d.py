"""Packing against exact solutions."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from moldsolve.grid import Spacing
from moldsolve.reference.flow3d import solve_stokes
from moldsolve.materials import load_yaml
from moldsolve.pvt import Linear, frozen_strain, tait_from_yaml
from moldsolve.rheology import newtonian

PMMA = tait_from_yaml(load_yaml("pmma"))
H = 0.002


def test_tait_derivative_and_transition():
    p, T = np.meshgrid([1e5, 4e7, 1e8], [300.0, 350.0, 450.0, 520.0])      # away from the transition
    num = -(PMMA.v(p + 1e3, T) - PMMA.v(p - 1e3, T)) / 2e3 / PMMA.v(p, T)
    assert np.allclose(num, PMMA.compressibility(p, T), rtol=1e-6)
    assert float(PMMA.v(0.0, 450.0)) == pytest.approx(0.85982e-3 + 5.697e-7 * (450 - 383), rel=1e-9)
    e0, e80 = float(frozen_strain(PMMA, 0.0, 296.15)), float(frozen_strain(PMMA, 8e7, 296.15))
    print(f"linear shrinkage: no packing {e0:.3%}, solidified at 80 MPa {e80:.3%}")
    assert e0 < e80                             # V13: more packing, less shrinkage


@pytest.mark.parametrize("nz", [2, 4, 8, 16])
def test_gate_pressure_acts_on_its_face(nz):
    """Steady flow from held gate cells: the straight pressure line must meet p_held at the face of the gate, on every grid."""
    L, nx = 0.02, 5 * nz
    g = Spacing(L / nx, 1e-3, H / nz, (False, False, True, True, False, False))
    cav = jnp.ones((nx, 1, nz), bool)
    f = solve_stokes(cav, cav.at[-1].set(False), jnp.full(cav.shape, 1e3), jnp.zeros(cav.shape), g, held=jnp.zeros_like(cav).at[0].set(True), p_held=1e6, tol=1e-7)
    p, x = np.asarray(f.p)[:, 0].mean(-1), (np.arange(nx) - 0.5) * g.dx         # x = 0 at the face
    s = (x > 1.5 * H) & (x < L - 2 * H)
    a, b = np.polyfit(x[s], p[s], 1)
    print(f"nz={nz}: extra length at the gate {(b - 1e6) / a / H:+.4f} H")
    assert abs((b - 1e6) / a / H) < 0.02


@pytest.mark.parametrize("nz,dt", [(8, 5e-5), (16, 1.25e-5)])
def test_pressure_wave_in_a_slit(pack, nz, dt):
    """Constant viscosity and temperature: dp/dt = H^2 / (12 mu kappa) d2p/dx2 with p = p0 at the gate and a closed far end."""
    L, mu, kappa, p0, nx = 0.04, 1000.0, 1e-9, 1e6, 4 * nz
    g = Spacing(L / nx, 1e-3, H / nz, (False, False, True, True, False, False))
    cav = np.ones((nx, 1, nz), bool)
    gate = np.zeros_like(cav)
    gate[0] = True
    r = pack(cav, gate, cav * 1.0, np.full(cav.shape, 500.0), np.zeros(cav.shape), g, newtonian(mu), Linear(1e-3, kappa, 0.0, 500.0), lambda t: p0,
             T_melt=500.0, T_wall=500.0, k=0.2, cp=2000.0, dt0=dt, dt_max=dt, t_end=2.4e-3, tol=1e-6)
    x, l = np.maximum(np.arange(nx) - 0.5, 0) * g.dx, L - g.dx              # measured from the face of the gate cell
    n = np.arange(60)
    lam = (2 * n + 1) * np.pi / 2
    D = H**2 / (12 * mu * kappa)
    exact = p0 * (1 - 2 * (np.sin(lam * x[:, None] / l) / lam * np.exp(-lam**2 * D * 2.4e-3 / l**2)).sum(1))
    err = np.abs(r.p[:, 0].mean(-1) - exact).max() / p0
    print(f"nz={nz}: far-end pressure {r.p[-1].mean() / p0:.3f} (exact {exact[-1] / p0:.3f}), largest error {err:.2%}, mass error {np.abs(r.history['mass_error']).max():.0e}")
    assert err < (0.01 if nz == 8 else 0.003) and np.abs(r.history["mass_error"]).max() < 1e-12


def test_closed_plate_keeps_its_mass_while_cooling(pack):
    """Gate shut, melt fluid enough for one common pressure: sum rho(p, T) must stay what it was."""
    nz, p0 = 12, 6e7
    g = Spacing(1e-3, 1e-3, H / nz, (True,) * 4 + (False, False))
    cav = np.ones((2, 1, nz), bool)
    gate = np.zeros_like(cav)
    gate[0] = True
    r = pack(cav, gate, cav * 1.0, np.full(cav.shape, 500.0), np.full(cav.shape, p0), g, newtonian(1e3), PMMA, lambda t: None,
             T_melt=500.0, T_wall=440.0, k=0.1625, cp=1555.0, dt0=5e-3, dt_max=0.05, t_end=1.5, h_wall=2000.0, tol=1e-6)
    rho0 = 1 / float(PMMA.v(p0, 500.0))
    exact = brentq(lambda p: float((1 / PMMA.v(p, r.T)).mean()) - rho0, 0.0, 1e8)
    spread = np.ptp(r.p) / p0
    print(f"pressure after cooling {r.p.mean() / 1e6:.3f} MPa, from the equation of state {exact / 1e6:.3f}; spread {spread:.1e}; T {r.T.min():.0f}-{r.T.max():.0f} K")
    assert abs(r.p.mean() - exact) < 0.005 * p0 and spread < 1e-3 and exact < 0.8 * p0
    assert np.abs(r.history["mass_error"]).max() < 1e-12


def test_solid_plug_holds_the_pressure(pack):
    """Molten gate, solid plug, molten pool, no heat flow: with a shear-thinning law in the plug it would be extruded and the pool would fill up."""
    from moldsolve.rheology import cross_exp
    nx, nz = 16, 6
    g = Spacing(0.02 / nx, 1e-3, 0.5 * H / nz, (False, False, True, True, True, False))
    cav = np.ones((nx, 1, nz), bool)
    gate = np.zeros_like(cav)
    gate[0] = True
    T = np.full(cav.shape, 510.0)
    T[4:8] = 360.0
    r = pack(cav, gate, cav * 1.0, T, np.zeros(cav.shape), g, cross_exp(0.21, 1.48e5, 1e-17, 24294.0, eta_max=1e8), PMMA, lambda t: 6e7,
             T_melt=510.0, T_wall=510.0, k=1e-9, cp=1555.0, h_wall=1e-9, dt_max=0.05, t_end=1.0)
    print(f"after 1 s: gate side {r.p[2].mean() / 1e6:.1f} MPa, behind the plug {r.p[10:].mean() / 1e6:.2f} MPa, worst residual {r.history['residual'].max():.0e}")
    assert r.p[2].mean() > 5.9e7 and r.p[10:].mean() < 3e6


def test_scattered_solid_does_not_stop_the_solver():
    """Solid blocks at random places, a million times stiffer than the melt around them. The outer iteration used to break down here: its step
    became zero and the residual stayed at 1e-2 to 1e-4 for good, as it did in some steps of real parts while the gate was closing."""
    n, g, its = (12, 6, 6), Spacing(1e-3, 1e-3, 5e-4), []
    held = np.zeros(n, bool)
    held[0, 2:4, 2:4] = True
    for seed in (0, 11, 17, 18):
        r = np.random.default_rng(seed)
        eta = 10 ** np.where(np.kron(r.random((6, 3, 3)), np.ones((2, 2, 2))) < 0.6, 9.0, r.uniform(3, 5, n))
        eta[0] = 1e4
        f = solve_stokes(jnp.ones(n, bool), jnp.ones(n, bool), jnp.asarray(eta), jnp.zeros(n), g, None, jnp.asarray(np.where(held, 0, r.uniform(0, 6e7))), storage=jnp.full(n, 1e-8),
                         held=jnp.asarray(held), p_held=6e7, tol=1e-4, maxiter=250)
        its.append((int(f.iterations), f"{float(f.residual):.1e}"))
        assert float(f.residual) < 1.1e-4, its
    print("iterations and residuals:", its)


def test_v13_more_packing_less_shrinkage(pack):
    """Small plate, gate at one end, held until solid. Also: with the gate shut early, less material gets in and the part shrinks more."""
    from moldsolve.rheology import cross_exp
    nx, nz = 10, 6
    g = Spacing(0.02 / nx, 1e-3, 0.5 * H / nz, (False, False, True, True, True, False))
    cav = np.ones((nx, 1, nz), bool)
    gate = np.zeros_like(cav)
    gate[0] = True
    out = {}
    for name, hold in {"30 MPa": lambda t: 3e7, "60 MPa": lambda t: 6e7, "60 MPa for 1 s": lambda t: 6e7 if t < 1 else None, "released after 1 s": lambda t: 6e7 if t < 1 else 0.0}.items():
        r = pack(cav, gate, cav * 1.0, np.full(cav.shape, 510.0), np.full(cav.shape, 1e7), g, cross_exp(0.21, 1.48e5, 1e-17, 24294.0, eta_max=1e8), PMMA, hold,
                 T_melt=510.0, T_wall=343.0, k=0.1625, cp=1555.0, dt_max=0.2)
        assert r.status == "ok" and np.isfinite(r.p_freeze).all() and np.abs(r.history["mass_error"]).max() < 1e-12
        assert 343.0 - 1e-6 <= r.T.min() and r.history["T_max"].max() < 510.0 + 25.0, "heating beyond what 60 MPa can do"
        out[name] = float(frozen_strain(PMMA, r.p_freeze, 296.15).mean())
        print(f"{name}: solid after {r.history['t'][-1]:.1f} s, mean linear shrinkage {out[name]:.3%}, steps {len(r.history['t'])}, worst residual {r.history['residual'].max():.0e}")
    assert out["released after 1 s"] < out["60 MPa for 1 s"] < out["30 MPa"] < out["60 MPa"] < 0


@pytest.mark.parametrize("skin", [380.0, 385.0])
def test_cold_skin_at_the_start_of_packing(skin, device):
    """Skin a little above the temperature at which it sets, where the viscosity at rest is 1e9 to 1e12 Pa s, next to melt of 30 Pa s. Packing took the viscosity at rest in its first step,
    the single precision of the preconditioner was not enough for that, and the fan rotor with a million cells diverged. At 380 K this plate did so too."""
    from moldsolve.core.pack import pack
    from moldsolve.materials import thermal
    from moldsolve.rheology import viscosity_from_yaml
    from moldsolve.viscoelastic import solid_from_yaml
    doc = load_yaml("abs_novodur_p2x")
    eos, (k, cp) = tait_from_yaml(doc), thermal(doc, tait_from_yaml(doc).b5)
    cav, n = np.ones((60, 30, 15), bool), 15
    gate = np.zeros_like(cav)
    gate[:2, 10:20] = True
    T = np.broadcast_to(513.0 - (513.0 - skin) * np.exp(-np.minimum(np.arange(n), n - 1 - np.arange(n)) / 0.7), cav.shape)
    r = pack(cav, gate, cav.astype(float), T, 2e7 * (1 - np.arange(60)[:, None, None] / 60) * np.ones(cav.shape), Spacing(0.33e-3, 0.33e-3, 0.33e-3, (False,) * 6), viscosity_from_yaml(doc, 1e12), eos,
             lambda t: 4.5e7, T_melt=513.0, T_wall=345.0, k=k, cp=cp, glass=solid_from_yaml(doc), h_wall=3000.0, device=device, t_end=0.02)
    h = r.history
    print(f"skin {skin} K: {int(h['krylov'].sum())} iterations in {len(h['t'])} steps, mismatch with the equation of state at most {h['eos_mismatch'].max():.2%}")
    assert r.status == "ok" and h["failed"].sum() == 0 and h["eos_mismatch"].max() < 0.01 and h["p_max"].max() < 1.1 * 4.5e7
