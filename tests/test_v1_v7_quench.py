"""V1-V7: the free quench against exact solutions. The thresholds were set beforehand and must not be relaxed."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from moldsolve.reference.quench1d import Grid, Material, quench1d, synthetic_material, synthetic_process

V5 = {0.05: (-0.411, 0.203), 0.2: (-1.675, 0.800), 1.0: (-7.43, 3.19), 5.0: (-21.21, 7.12)}
FINE = Grid(nz=81, nt=4000)


def series_theta(zeta, Fo, Bi, n=200):
    out = np.zeros_like(zeta)
    for i in range(n):
        r = brentq(lambda s: s * np.sin(s) - Bi * np.cos(s), i * np.pi, i * np.pi + np.pi / 2)
        out += 4 * np.sin(r) / (2 * r + np.sin(2 * r)) * np.exp(-(r**2) * Fo) * np.cos(r * zeta)
    return out


@pytest.mark.parametrize("Bi", [0.05, 1.0, 5.0, 50.0])
def test_v1_heat_series(Bi):
    p = dict(synthetic_process(Bi))
    a = 0.2 / 1.8e6
    p["t_end"] = 3.0 * p["b"] ** 2 / a
    g = Grid(nz=81, nt=2000, history=True)
    r = quench1d(p, synthetic_material(), g, level=0)
    zeta, t = np.asarray(r.z) / p["b"], np.asarray(r.diagnostics["t"])
    theta = (np.asarray(r.T) - p["T_inf"]) / (p["T0"] - p["T_inf"])
    idx = np.searchsorted(t * a / p["b"] ** 2, np.geomspace(0.01, 2.9, 12))
    err = max(np.abs(theta[i] - series_theta(zeta, t[i] * a / p["b"] ** 2, Bi)).max() for i in idx)
    print(f"V1 Bi={Bi}: max dimensionless temperature error {err:.2e}")
    assert err < 1e-3


def test_v2_elastic():
    m = synthetic_material()
    m = m.replace(tau=jnp.full(13, 1e300))
    p = synthetic_process(5.0)
    r = quench1d(p, m, Grid(nz=81, nt=1000, history=True), level=0)
    K, G, w = 3e9, 1.1e9, np.asarray(r.diagnostics["weights"])
    T = np.asarray(r.T)
    exact = 18 * K * G / (3 * K + 4 * G) * 7e-5 * ((T @ w)[:, None] - T)
    scale = np.abs(exact).max()
    err = np.abs(np.asarray(r.sigma) - exact).max() / scale
    print(f"V2: relative error {err:.2e}")
    assert err < 1e-10


@pytest.mark.parametrize("Bi", list(V5))
def test_v3_v5_benchmark(Bi):
    r = quench1d(synthetic_process(Bi), synthetic_material(), FINE, level=0)
    s, c = float(r.sigma_res[-1]) / 1e6, float(r.sigma_res[0]) / 1e6
    fb = float(r.diagnostics["force_balance"])
    es, ec = s / V5[Bi][0] - 1, c / V5[Bi][1] - 1
    print(f"V5 Bi={Bi}: surface {s:.4f} ({es:+.2%}) centre {c:.4f} ({ec:+.2%}) ratio {s / c:.3f}; V3 {fb:.1e}")
    assert fb < 1e-10
    assert abs(es) < 0.01 and abs(ec) < 0.01


def test_v4_low_biot():
    r = quench1d(synthetic_process(0.05), synthetic_material(), FINE, level=0)
    ratio = float(r.sigma_res[-1] / r.sigma_res[0])
    zeta = np.asarray(r.z) / 1.5e-3
    par = np.asarray(r.sigma_res[0]) * (1 - 3 * zeta**2)
    dev = np.abs(np.asarray(r.sigma_res) - par).max() / abs(float(r.sigma_res[-1]))
    print(f"V4: ratio {ratio:.4f}, max deviation from parabola {dev:.2%}")
    assert abs(ratio + 2.0) <= 0.05


@pytest.mark.parametrize("Bi", [0.05, 1.0, 5.0])
def test_v6_refinement(Bi):
    vals = [np.asarray(quench1d(synthetic_process(Bi), synthetic_material(), Grid(nz=n, nt=t), level=0).sigma_res)[[0, -1]]
            for n, t in ((81, 4000), (161, 8000))]
    ch = np.abs(vals[1] / vals[0] - 1)
    print(f"V6 Bi={Bi}: centre change {ch[0]:.2e}, surface change {ch[1]:.2e}")
    assert ch.max() < 0.005


def test_v7_gradients():
    g = Grid(nz=41, nt=1000)
    m0, p0 = synthetic_material(), {k: jnp.asarray(v) for k, v in synthetic_process(1.0).items()}

    def f(theta):
        p = dict(p0, T0=theta["T0"], T_inf=theta["T_inf"], h=theta["h"], b=theta["b"])
        m = m0.replace(alpha_l=theta["alpha"], alpha_g=theta["alpha"], K_g=theta["K"], G=m0.G * theta["Gscale"])
        r = quench1d(p, m, g, level=0)
        return r.sigma_res[-1] / 1e6

    th = dict(T0=p0["T0"], T_inf=p0["T_inf"], h=p0["h"], b=p0["b"], alpha=jnp.asarray(7e-5), K=jnp.asarray(3e9), Gscale=jnp.asarray(1.0))
    rev, fwd = jax.grad(f)(th), jax.jacfwd(f)(th)
    fj, worst = jax.jit(f), 0.0
    for k, v in th.items():
        e = 1e-5 * v
        fd = (fj({**th, k: v + e}) - fj({**th, k: v - e})) / (2 * e)
        rel = abs(float(rev[k] / fd) - 1)
        worst = max(worst, rel)
        print(f"V7 {k}: reverse {float(rev[k]):.6e} central diff {float(fd):.6e} rel {rel:.1e}; fwd/rev-1 {float(fwd[k] / rev[k]) - 1:.1e}")
    assert worst < 1e-4


def tnm_material(x=0.4, beta=1.0) -> Material:
    """SYNTHETIC level-1 material used only to test limiting behaviour."""
    m = synthetic_material()
    from moldsolve.viscoelastic import kww_prony
    vw, vr = kww_prony(beta)
    return m.replace(alpha_l=2e-4, shift="tnm", shift_params=dict(dH=6e5, x=x, Tr=378.0),
                     vol_w=jnp.asarray(vw), vol_tau=jnp.asarray(vr) * 10.0)


@pytest.mark.parametrize("beta", [1.0, 0.6])
def test_level1_fictive_temperature_limits(beta):
    """Tf follows T in hot equilibrium and freezes in a fast quench."""
    m = tnm_material(beta=beta)
    g = Grid(nz=21, nt=2000, history=False)
    hot = quench1d(dict(T0=430.0, T_inf=420.0, h=2000.0, b=1.5e-3, t_end=500.0), m, g, level=1)
    assert np.abs(np.asarray(hot.Tf_res - hot.T)).max() < 1e-3
    fast = quench1d(dict(T0=430.0, T_inf=296.0, h=2000.0, b=1.5e-3, t_end=500.0), m, g, level=1)
    slow = quench1d(dict(T0=430.0, T_inf=296.0, h=5.0, b=1.5e-3, t_end=2e5), m, g, level=1)
    Tf_fast, Tf_slow = float(fast.Tf_res.mean()), float(slow.Tf_res.mean())
    print(f"level 1 beta={beta}: Tf fast {Tf_fast:.2f} K, slow {Tf_slow:.2f} K")
    assert Tf_fast > Tf_slow > 340.0


def test_level1_reduces_to_level0_expansion_when_alphas_equal():
    m = tnm_material(x=1.0).replace(alpha_l=7e-5)
    r = quench1d(synthetic_process(1.0), m, Grid(nz=41, nt=1000), level=1)
    assert float(r.diagnostics["force_balance"]) < 1e-10
    assert float(r.sigma_res[-1]) < 0 < float(r.sigma_res[0])


def test_birefringence_matches_stress_when_kernels_are_proportional():
    """If K_eps(t) = 2 G(t) C, then dn must equal C * sigma exactly."""
    C = 5e-12
    m = tnm_material()
    m = m.replace(K_eps=2 * m.G * C, tau_eps=m.tau)
    r = quench1d(synthetic_process(1.0), m, Grid(nz=41, nt=1000), level=1)
    np.testing.assert_allclose(r.dn_res, C * r.sigma_res, rtol=1e-9, atol=1e-16)
