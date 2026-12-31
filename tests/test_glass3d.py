"""Packing with a viscoelastic solid, against an independent one-dimensional calculation."""
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from moldsolve.flow3d import Spacing
from moldsolve.materials import load_yaml, value
from moldsolve.pack3d import pack
from moldsolve.pvt import Linear, tait_from_yaml
from moldsolve.rheology import newtonian
from moldsolve.viscoelastic import Glass, glass_from_yaml

DOC = load_yaml(Path(__file__).resolve().parents[1] / "data/materials/ps_678e.yaml")
PS, GLASS = tait_from_yaml(DOC), glass_from_yaml(DOC)
H = 0.002                                               # m, plate thickness


def plate(nz, eos, glass, t_end, dt_max, *, T0=473.0, T_wall=328.0, p0=8e7, h=3000.0, k=0.16, cp=1900.0, give=0.0, eta=newtonian(1e3), dt0=1e-3):
    """Half the thickness of an endless closed plate: nothing moves in the plane, so only the strain in z changes."""
    g = Spacing(1e-3, 1e-3, H / 2 / nz, (True, True, True, True, True, False))
    cav = jnp.ones((1, 1, nz), bool)
    return pack(cav, jnp.zeros_like(cav).at[0, 0, 0].set(True), cav * 1.0, np.full(cav.shape, T0), np.full(cav.shape, p0), g, eta, eos, lambda t: None, T_melt=T0, T_wall=T_wall,
                k=k, cp=cp, glass=glass, give=give, h_wall=h, t_end=t_end, dt0=dt0, dt_max=dt_max, growth=1.1, tol=1e-5)


def reference(nz, eos, glass, times, *, T0=473.0, T_wall=328.0, p0=8e7, h=3000.0, k=0.16, cp=1900.0, give=0.0, eta=1e3):
    """The same plate, written separately: material points with one strain (z). Unknown: the stress sigma_zz, equal at all z. The strains
    must add up to the opening of the mould, and every point keeps its mass."""
    dz = H / 2 / nz
    v = lambda p, T: np.asarray(eos.v(p, T))
    T, rho = np.full(nz, T0), 1 / v(p0, np.full(nz, T0)) * (1 + give * p0)
    G, tau = np.array(glass.G)[:, None], np.array(glass.tau)[:, None]
    e, s, p, sig = np.full(nz, give * p0), np.zeros((len(glass.G), nz)), np.full(nz, p0), -p0      # e: strain in z since the cavity was undeformed
    K = np.zeros((nz, nz))
    for i in range(nz - 1):
        K[i:i + 2, i:i + 2] += k / dz * np.array([[1, -1], [-1, 1]])
    K[-1, -1] += 1 / (dz / 2 / k + 1 / h)
    out = []
    for a, b in zip(times[:-1], times[1:]):
        dt = b - a
        T = np.linalg.solve(np.diag(rho * cp * dz / dt) + K, rho * cp * dz / dt * T + np.eye(nz)[-1] * T_wall / (dz / 2 / k + 1 / h))
        x = dt / (tau * np.exp(np.asarray(glass.log_a(T, p))))
        left, eff = np.exp(-x), G * dt * -np.expm1(-x) / x
        stiff = eff.sum(0) + eta

        def local(sig):                                 # strain, pressure and stress of every point for a given sigma_zz, by Newton on the strain
            y = e.copy()
            for _ in range(50):
                szz = (left * s).sum(0) + 2 * stiff * (2 / 3) * (y - e) / dt
                q = szz - sig                           # pressure = -(mean stress)
                f = (1 + y) / v(q, T) - rho
                df = 1 / v(q, T) + (1 + y) / v(q, T) * np.asarray(eos.compressibility(q, T)) * stiff * 4 / 3 / dt
                y = y - f / df
                if np.abs(f / df).max() < 1e-13:
                    break
            return y, q

        lo, hi = -2e8, 0.0                              # the closed plate: total strain equals the opening under -sigma_zz
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if local(mid)[0].mean() - give * max(-mid, 0.0) > 0:
                hi = mid
            else:
                lo = mid
        sig, before = 0.5 * (lo + hi), p
        y, p = local(sig)
        dvdT = (v(p, T + 0.01) - v(p, T - 0.01)) / 0.02
        T = T + T * dvdT / cp * (np.maximum(p, 0) - np.maximum(before, 0))      # falling pressure cools the melt
        s, e = left * s + 2 * eff * (2 / 3) * (y - e) / dt, y
        out.append(sig)
    return T, p, -s.sum(0) / 2, np.array(out)           # deviatoric xx = -zz / 2


@pytest.mark.parametrize("give", [0.0, 1.15e-10])
def test_closed_plate_against_one_dimensional_solution(give):
    """Polystyrene from 80 MPa: pressure decay, and the stress profile that is frozen in."""
    r = plate(20, PS, GLASS, 3.0, 0.05, give=give)
    T, p, sxx, sig = reference(20, PS, GLASS, np.concatenate([[0], r.history["t"]]), give=give)
    got_p, got_s = r.p[0, 0], r.stress[0, 0, :, 0, 0]
    print(f"give {give}: pressure (MPa)", (got_p[::3] / 1e6).round(2), "1-D", (p[::3] / 1e6).round(2), "| deviator xx", (got_s[::3] / 1e6).round(3), "1-D", (sxx[::3] / 1e6).round(3))
    assert np.abs(r.T[0, 0] - T).max() < 0.5
    # The 1-D code follows material points, pack a fixed grid. Volume changes of up to 2 % set how well they can agree.
    assert np.allclose(got_p, p, rtol=0.03) and np.abs(got_s - sxx).max() < 0.05 * np.abs(sxx).max()


def test_tension_in_the_solid_after_the_pressure_is_gone():
    """The melt core cannot pull, the solid skin can: once the pressure is lost, the skin that still cools is in tension in its plane."""
    r = plate(20, PS, GLASS, 4.0, 0.05, p0=4e7)
    T, p, sxx, sig = reference(20, PS, GLASS, np.concatenate([[0], r.history["t"]]), p0=4e7)
    total, want = r.stress[0, 0, :, 0, 0] - r.p[0, 0], sxx - p
    print("in-plane stress from centre to wall (MPa)", (total[::3] / 1e6).round(2), "1-D", (want[::3] / 1e6).round(2))
    assert abs(total[:8]).max() < 1e5 and total[-3:].max() > 1e6 and np.abs(total - want).max() < 0.1 * np.ptp(want)


def test_elastic_limit():
    """Without relaxation, a column pressed at one end has the stress of uniaxial strain: ezz = -q / (K + 4G/3), deviator sxx = -(2/3) G ezz, p = -K ezz."""
    K, G = 3e9, 1e9
    eos, glass = Linear(1e-3, 1 / K, 0.0, 300.0), Glass((G,), (1e30,), 300.0, 10.0, 50.0, 0.0)
    g = Spacing(1e-3, 1e-3, 1e-4, (True, True, True, True, False, False))
    cav = jnp.ones((1, 1, 10), bool)
    r = pack(cav, jnp.zeros_like(cav).at[0, 0, 0].set(True), cav * 1.0, np.full(cav.shape, 300.0), np.zeros(cav.shape), g, newtonian(1.0), eos, lambda t: 1e7, T_melt=300.0, T_wall=300.0,
             k=0.1, cp=1e3, glass=glass, t_end=1.0, dt_max=0.2, tol=1e-9)
    s, p = r.stress[0, 0, :, 0, 0], r.p[0, 0]
    e = -1e7 / (K + 4 * G / 3)
    print("sxx deviator", s[1:4], "exact", -2 / 3 * G * e, "| p", p[1:4], "exact", -K * e)
    assert np.allclose(s[1:], -2 / 3 * G * e, rtol=0.02) and np.allclose(p[1:], -K * e, rtol=0.02)


def test_shift_and_spectrum():
    assert sum(GLASS.G) == pytest.approx(906e6, rel=1e-3)                       # Zoetelief et al. quote 906 MPa
    assert float(GLASS.log_a(363.0)) == 0.0
    assert float(GLASS.log_a(373.0)) == pytest.approx(-math.log(10) * 13.37 * 10 / 61.06)
    assert float(GLASS.log_a(353.0)) == pytest.approx(6.242)
    assert float(GLASS.log_a(363.0 + 5.1e-7 * 4e7, 4e7)) == pytest.approx(0.0, abs=1e-9)
    p = np.array([0.0, 4e7, 8e7])
    t = np.asarray(PS.T_t(p))
    b = PS._branches(p, t)
    assert np.allclose(b[0][0], b[1][0], rtol=1e-3) and value(DOC, "k") == 0.16


def test_melt_modes_in_the_glass_are_refused():
    """A soft but very slow mode is the rubber plateau of the melt. Its viscosity would come on top of the viscosity law, and the pressure would not get through the cavity."""
    slow = GLASS._replace(G=(*GLASS.G, 1.2e5), tau=(*GLASS.tau, 1e9))
    with pytest.raises(ValueError, match="count twice"):
        plate(4, PS, slow, 0.1, 0.1)
