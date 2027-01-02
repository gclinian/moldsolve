"""Packing with a viscoelastic solid, against an independent one-dimensional calculation."""
import math

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from moldsolve.grid import Spacing
from moldsolve.materials import load_yaml, value
from moldsolve.reference.pack3d import PULL
from moldsolve.pvt import Linear, tait_from_yaml
from moldsolve.rheology import newtonian
from moldsolve.viscoelastic import Glass, glass_from_yaml

DOC, DOC_ABS = load_yaml("ps_678e"), load_yaml("abs_novodur_p2x")
PS, GLASS = tait_from_yaml(DOC), glass_from_yaml(DOC)
ABS, GLASS_ABS = tait_from_yaml(DOC_ABS), glass_from_yaml(DOC_ABS)
H = 0.002                                               # m, plate thickness


def plate(pack, nz, eos, glass, t_end, dt_max, *, T0=473.0, T_wall=328.0, p0=8e7, h=3000.0, k=0.16, cp=1900.0, give=0.0, eta=newtonian(1e3), dt0=1e-3):
    """Half the thickness of an endless closed plate: nothing moves in the plane, so only the strain in z changes."""
    g = Spacing(1e-3, 1e-3, H / 2 / nz, (True, True, True, True, True, False))
    cav = jnp.ones((1, 1, nz), bool)
    return pack(cav, jnp.zeros_like(cav).at[0, 0, 0].set(True), cav * 1.0, np.full(cav.shape, T0), np.full(cav.shape, p0), g, eta, eos, lambda t: None, T_melt=T0, T_wall=T_wall,
                k=k, cp=cp, glass=glass, give=give, h_wall=h, t_end=t_end, dt0=dt0, dt_max=dt_max, growth=1.1, tol=1e-5)


def reference(nz, eos, glass, times, *, T0=473.0, T_wall=328.0, p0=8e7, h=3000.0, k=0.16, cp=1900.0, give=0.0, eta=1e3, slides=False):
    """The same plate, written separately: material points with one strain (z). Unknown: the stress sigma_zz, equal at all z. The strains
    must add up to the opening of the mould, and every point keeps its mass. slides: no friction in the plane, so the plate gets shorter there as soon as it would pull; it cannot get longer than the cavity."""
    dz = H / 2 / nz
    v = lambda p, T: np.asarray(eos.v(p, T))
    T, rho = np.full(nz, T0), 1 / v(p0, np.full(nz, T0)) * (1 + give * p0)
    G, tau = np.array(glass.G)[:, None], np.array(glass.tau)[:, None]
    e, s, p, sig = np.full(nz, give * p0), np.zeros((len(glass.G), nz)), np.full(nz, p0), -p0      # e: strain in z since the cavity was undeformed
    born = np.full(nz, np.inf)                              # when each point has set
    out, short = [], 0.0                                    # short: strain in the plane, the same along x and y
    for a, b in zip(times[:-1], times[1:]):
        dt, d, K = b - a, dz * (1 + e), np.zeros((nz, nz))      # d: how thick the points are now
        for i in range(nz - 1):
            K[i:i + 2, i:i + 2] += 2 * k / (d[i] + d[i + 1]) * np.array([[1, -1], [-1, 1]])
        wall = 1 / (d[-1] / 2 / k + 1 / h)
        K[-1, -1] += wall
        T = np.linalg.solve(np.diag(rho * cp * dz / dt) + K, rho * cp * dz / dt * T + np.eye(nz)[-1] * (T_wall(b) if callable(T_wall) else T_wall) * wall)
        u = dt / np.exp(np.asarray(glass.log_a(T, p)))
        if glass.ageing:                                    # Struik: relaxation time = age / Z, and the age is counted from when a stress lasts for 0.1 s
            one, decade, least, beat = glass.ageing
            old = np.isfinite(born)
            z, age = np.maximum(least, 10 ** ((T - one) / decade)), np.where(old, a - np.where(old, born, 0.0), 0.0) + 0.1
            u = np.where(old, np.maximum(u, beat * z * np.log((age + dt) / age)), u)
        x = u / tau
        left, eff = np.exp(-x), G * dt * -np.expm1(-x) / x
        stiff = eff.sum(0) + eta

        def local(sig, now):                            # strain, pressure and stress of every point for a given sigma_zz and strain in the plane, by Newton on the strain in z
            y = e.copy()
            for _ in range(50):
                szz = (left * s).sum(0) + 2 * stiff * (2 / 3) * (np.log((1 + y) / (1 + e)) - now + short) / dt
                q = szz - sig                           # pressure = -(mean stress)
                f = (1 + y) * (1 + 2 * now) / v(q, T) - rho
                df = 1 / v(q, T) + (1 + y) / v(q, T) * np.asarray(eos.compressibility(q, T)) * stiff * 4 / 3 / dt / (1 + y)
                y = y - f / df
                if np.abs(f / df).max() < 1e-13:
                    break
            return y, q

        def closed(now):                                # the closed plate: total strain equals the opening under -sigma_zz. Also the pull in the plane, mean over the thickness
            gap = lambda q: local(q, now)[0].mean() - give * max(-q, 0.0)
            sig = brentq(gap, -2e8, 0.0, xtol=1e-2) if gap(0.0) > 0 else 0.0
            y, q = local(sig, now)
            return sig, y, q, (-(sig + q) / 2 - q).mean()

        before, now = p, short
        sig, y, p, pull = closed(now)
        if slides and (pull > 0 or now < 0):
            for _ in range(4):
                slope = (closed(now + 1e-6)[3] - pull) / 1e-6
                now = min(now - pull / slope, 0.0)
                sig, y, p, pull = closed(now)
        dvdT = (v(p, T + 0.01) - v(p, T - 0.01)) / 0.02
        T = T + T * dvdT / cp * (np.maximum(p, 0) - np.maximum(before, 0))      # falling pressure cools the melt
        born = np.where(T < np.maximum(np.asarray(eos.T_solid(np.maximum(p, 0))), np.asarray(glass.T_set(p))), np.minimum(born, b), np.inf)
        s, e, short = left * s + 2 * eff * (2 / 3) * (np.log((1 + y) / (1 + e)) - now + short) / dt, y, now
        out.append(sig)
    at, cell = np.cumsum(dz * (1 + e)) - dz * (1 + e) / 2, (np.arange(nz) + 0.5) * dz * (1 + e.mean())     # where the points are now, and the cells of a fixed grid
    return *(np.interp(cell, at, a) for a in (T, p, -s.sum(0) / 2)), np.array(out), *([short] if slides else [])      # deviatoric xx = -zz / 2


@pytest.mark.parametrize("give", [0.0, 1.15e-10])
def test_closed_plate_against_one_dimensional_solution(pack, give):
    """Polystyrene from 80 MPa: pressure decay, and the stress profile that is frozen in."""
    r = plate(pack, 20, PS, GLASS, 3.0, 0.05, give=give)
    T, p, sxx, sig = reference(20, PS, GLASS, np.concatenate([[0], r.history["t"]]), give=give)
    got_p, got_s = r.p[0, 0], r.stress[0, 0, :, 0, 0]
    print(f"give {give}: pressure (MPa)", (got_p[::3] / 1e6).round(2), "1-D", (p[::3] / 1e6).round(2), "| deviator xx", (got_s[::3] / 1e6).round(3), "1-D", (sxx[::3] / 1e6).round(3))
    assert np.abs(r.T[0, 0] - T).max() < 0.5
    assert np.allclose(got_p, p, rtol=0.03) and np.abs(got_s - sxx).max() < 0.05 * np.abs(sxx).max()


def test_tension_in_the_solid_after_the_pressure_is_gone(pack):
    """The melt core cannot pull, the solid skin can: once the pressure is lost, the skin that still cools is in tension in its plane."""
    r = plate(pack, 20, PS, GLASS, 4.0, 0.05, p0=4e7)
    T, p, sxx, sig = reference(20, PS, GLASS, np.concatenate([[0], r.history["t"]]), p0=4e7)
    total, want = r.stress[0, 0, :, 0, 0] - r.p[0, 0], sxx - p
    print("in-plane stress from centre to wall (MPa)", (total[::3] / 1e6).round(2), "1-D", (want[::3] / 1e6).round(2))
    assert abs(total[:8]).max() < 1e5 and total[-3:].max() > 1e6 and np.abs(total - want).max() < 0.1 * np.ptp(want)


def test_solid_comes_off_the_wall(pack):
    """Once the last melt is solid, the plate gets thinner than the cavity. A wall cannot pull at it. (When it did, the stress in the plane was three times too large.)"""
    r = plate(pack, 12, PS, GLASS, 20.0, 0.1, p0=4e7)
    T, p, sxx, sig = reference(12, PS, GLASS, np.concatenate([[0], r.history["t"]]), p0=4e7)
    plane, across, want, slack = r.stress[0, 0, :, 0, 0] - r.p[0, 0], r.stress[0, 0, :, 2, 2] - r.p[0, 0], sxx - p, np.trace(r.slack[0, 0], axis1=1, axis2=2)
    print("in-plane stress from centre to wall (MPa)", (plane[::3] / 1e6).round(2), "1-D", (want[::3] / 1e6).round(2), "| across", (across[::3] / 1e6).round(3), "| thinner by (1e-3)", (1e3 * slack[::3]).round(2))
    assert np.abs(across).max() < 1.05 * PULL and sig[-1] > -1e4 and np.abs(plane - want).max() < 0.08 * want.max()
    assert (slack > 5e-4).all() and np.allclose(r.slack[0, 0, :, 0, 0], 0)          # every layer takes part, and only across the wall


def strip(device, friction, nx=3, gate=False, p0=4e7, nz=12, dx=5e-3, t_end=20.0, dt=0.1):
    """A corner of a plate with planes of symmetry through its middle, which can contract in the mould."""
    from moldsolve.core.pack import pack
    g = Spacing(dx, dx, H / 2 / nz, (not gate, False, True, False, True, False))
    cav, at = np.ones((nx, 3, nz), bool), np.zeros((nx, 3, nz), bool)
    at[0] = gate
    return g, pack(cav, at, cav * 1.0, np.full(cav.shape, 473.0), np.full(cav.shape, p0), g, newtonian(1e3), PS, lambda t: None, T_melt=473.0, T_wall=328.0, k=0.16, cp=1900.0, glass=GLASS, h_wall=3000.0, t_end=t_end, dt0=1e-3, dt_max=dt,
                   growth=1.1, tol=1e-5, friction=friction, device=device)


def test_plate_slides_in_the_mould(device):
    """Without friction a plate gets shorter as soon as its skin would pull at its ends: against the one-dimensional calculation."""
    g, r = strip(device, 0.0, dx=50e-3, dt=0.05)                                                       # wide cells: little melt flows to the cold edge
    T, p, sxx, sig, short = reference(12, PS, GLASS, np.concatenate([[0], r.history["t"]]), p0=4e7, slides=True)
    plane, want, drawn = r.stress[0, 0, :, 0, 0] - r.p[0, 0], sxx - p, r.drawn[0, 0, 0]
    print(f"shorter by {100 * drawn[0]:.4f} and {100 * drawn[1]:.4f} %, 1-D {-100 * short:.4f} % | in-plane stress from centre to wall (MPa)", (plane[::3] / 1e6).round(2), "1-D", (want[::3] / 1e6).round(2))
    assert short < -5e-4 and drawn[:2] == pytest.approx(-short, rel=0.05) and drawn[2] == 0 and abs(plane.mean()) < 0.02e6
    assert np.abs(plane - want).max() < 0.1 * np.ptp(want)


def test_friction_holds_the_plate(device):
    """What a wall pulls with is never more than friction can hold on the way to its free end. Enough friction is the same as being held, until the plate comes off the wall."""
    held, much, some = (strip(device, mu, nx=12, gate=True, t_end=3.0)[1] for mu in (None, 1e9, 0.3))
    pull = lambda r: (r.stress[:, 0, :, 0, 0] - r.p[:, 0]).mean(-1)
    way, most = (11.5 - np.arange(12)) * 5e-3, 0.3 * PULL / (H / 2)                                   # only the atmosphere presses it on when the melt has no pressure any more
    print("shorter by (%)", (100 * some.drawn[:, 0, 0, 0]).round(3), "pull (MPa)", (pull(some) / 1e6).round(3), "held", (pull(held) / 1e6).round(3))
    assert held.drawn is None and not much.drawn.any() and np.allclose(much.stress, held.stress, rtol=0, atol=10.0)
    assert some.drawn[0].max() == 0 and (pull(some)[1:] < 1.05 * most * way[1:] + 1e3).all() and pull(held)[-1] > 2 * pull(some)[-1]
    later = strip(device, 0.3, nx=12, gate=True)[1].drawn[:, 0, 0, 0]
    assert later[0] == 0 and (np.diff(later[2:]) > 0).all() and later[-1] > 2e-3                          # the gate holds one end, the other one moves most. (Next to the gate the end of the cavity cools it, too.)


def test_solid_that_is_stiff_above_the_transition_of_its_volume(pack):
    """ABS: stress lasts from 375 K down, the volume changes its slope at 363 K. What it contracts in between must not go into voids. (When it did, the core had 6.7 MPa instead of 10.5.)"""
    r = plate(pack, 12, ABS, GLASS_ABS, 20.0, 0.1, p0=4e7)
    T, p, sxx, sig = reference(12, ABS, GLASS_ABS, np.concatenate([[0], r.history["t"]]), p0=4e7)
    plane, across, want = r.stress[0, 0, :, 0, 0] - r.p[0, 0], r.stress[0, 0, :, 2, 2] - r.p[0, 0], sxx - p
    print("in-plane stress from centre to wall (MPa)", (plane[::3] / 1e6).round(2), "1-D", (want[::3] / 1e6).round(2), "| across", (across[::3] / 1e6).round(3), "| void", r.void[0, 0, ::3].round(5))
    assert np.abs(across).max() < 1.05 * PULL and sig[-1] > -1e4 and np.abs(plane - want).max() < 0.08 * want.max()


def test_gap_closes_when_the_solid_expands(pack):
    """The wall warms up again after 12 s: the outer layers fill their place once more, the inner ones not yet."""
    wall = lambda t: 328.0 + 32.0 * min(max((t - 12.0) / 2.0, 0.0), 1.0)
    r = plate(pack, 12, PS, GLASS, 20.0, 0.1, p0=4e7, T_wall=wall)
    T, p, sxx, sig = reference(12, PS, GLASS, np.concatenate([[0], r.history["t"]]), p0=4e7, T_wall=wall)
    plane, want, slack = r.stress[0, 0, :, 0, 0] - r.p[0, 0], sxx - p, np.trace(r.slack[0, 0], axis1=1, axis2=2)
    print("in-plane stress (MPa)", (plane[::3] / 1e6).round(2), "1-D", (want[::3] / 1e6).round(2), "| thinner by (1e-3)", (1e3 * slack[::3]).round(2))
    assert np.abs(plane - want).max() < 3e5 and slack.min() > -1e-15 and slack[0] > 1e-3      # never thicker than its place, up to round-off


def test_solid_comes_off_an_inclined_wall(pack):
    """The same in a plate turned by 20 degrees against the grid: no tension across it, and in both directions of its plane what a plate along the grid has."""
    nt, a = 8, np.radians(20)
    h, L = H / nt, 7 * H
    x, z = np.meshgrid(*((np.arange(n) + 0.5 - n / 2) * h for n in (int((L * np.cos(a) + H * np.sin(a)) / h) + 3, int((L * np.sin(a) + H * np.cos(a)) / h) + 3)), indexing="ij")
    across, along = -x * np.sin(a) + z * np.cos(a), x * np.cos(a) + z * np.sin(a)
    cav = ((abs(across) < H / 2) & (abs(along) < L / 2))[:, None]
    r = pack(cav, cav & (np.cumsum(cav).reshape(cav.shape) == 1), cav * 1.0, np.full(cav.shape, 473.0), np.full(cav.shape, 4e7), Spacing(h, 1e-3, h, (False, False, True, True, False, False)), newtonian(1e3), PS,
             lambda t: None, T_melt=473.0, T_wall=328.0, k=0.16, cp=1900.0, glass=GLASS, h_wall=3000.0, t_end=12.0, dt_max=0.1, growth=1.1)
    flat = plate(pack, nt // 2, PS, GLASS, 12.0, 0.1, p0=4e7)
    mid = cav[:, 0] & (abs(along) < 1.5 * H)
    s = (r.stress - r.p[..., None, None] * np.eye(3))[:, 0][mid]
    n, e = np.array([-np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, np.sin(a)])
    got = [np.einsum("cab,a,b->c", s, v, v).mean() for v in (n, e, np.array([0, 1.0, 0]))]
    want = (flat.stress[0, 0, :, 0, 0] - flat.p[0, 0]).mean()
    print("mean stress across, along, sideways (MPa)", (np.array(got) / 1e6).round(2), "| plate along the grid, in its plane", (want / 1e6).round(2))
    assert abs(got[0]) < 2 * PULL and got[1] == pytest.approx(want, rel=0.15) and got[2] == pytest.approx(want, rel=0.15)


def test_rod_and_block_come_off_the_wall(pack):
    """A thin endless rod that cools slowly, so that its temperature is even: no tension towards the wall on any side, and along the rod the stress of a point that keeps its length but
    is free sideways, written separately. A block is free on all sides."""
    w, h_wall, T0, T_wall, t_end = 5e-4, 20.0, 380.0, 300.0, 30.0
    go = lambda n, g: pack(np.ones(n, bool), np.zeros(n, bool), np.ones(n), np.full(n, T0), np.zeros(n), g, newtonian(1e3), PS, lambda t: None, T_melt=473.0, T_wall=T_wall, k=0.16, cp=1900.0, glass=GLASS,
                           h_wall=h_wall, t_end=t_end, dt_max=0.2, growth=1.2)
    rod = go((3, 1, 3), Spacing(w / 3, 1e-3, w / 3, (True, False, True, True, True, False)))
    total = (rod.stress - rod.p[..., None, None] * np.eye(3))[:, 0]
    G, tau, rho, n = np.array(GLASS.G), np.array(GLASS.tau), 1 / float(PS.v(0.0, T0)), 600
    v, dt, T, e, s, age = lambda p, T: float(PS.v(p, T)), t_end / n, T0, 0.0, np.zeros(len(GLASS.G)), None         # e: strain on both sides, s: deviator along the rod, by mode, age: s since it has set
    for _ in range(n):
        T += dt * 2 * (T_wall - T) / (w * rho * 1900.0 * (1 / h_wall + w / 3 / 0.16))
        u = dt / math.exp(float(GLASS.log_a(T)))
        if age is not None:
            u, age = max(u, GLASS.ageing.beat * 10 ** ((T - 340.15) / 25.0) * math.log((age + dt + 0.1) / (age + 0.1))), age + dt
        elif T < float(PS.T_solid(0.0)):
            age = 0.0
        x = u / tau
        left, eff = np.exp(-x), G * -np.expm1(-x) / x
        f = lambda new: (1 + new) ** 2 / v(-0.5 * ((left * s).sum() - 4 / 3 * eff.sum() * (new - e)), T) - rho
        a, b = e - 1e-3, e - 1.1e-3
        for _ in range(6):                                                                              # secant
            a, b = b, b - f(b) * (b - a) / (f(b) - f(a)) if f(b) != f(a) else b
        e, s = b, left * s - 4 / 3 * eff * (b - e)
    print("rod: sideways (MPa)", (total[..., 0, 0] / 1e6).round(2).tolist(), "along", (total[..., 1, 1] / 1e6).round(2).tolist(), "| one point", round(1.5 * s.sum() / 1e6, 2), "| temperature", rod.T.mean().round(1), round(T, 1))
    assert rod.T.mean() == pytest.approx(T, abs=1.0) and np.abs(total[..., [0, 2], [0, 2]]).max() < 3 * PULL and np.abs(total[..., 1, 1] / (1.5 * s.sum()) - 1).max() < 0.1
    block = go((3, 3, 3), Spacing(w / 3, w / 3, w / 3, (True, False, True, False, True, False)))
    total = block.stress - block.p[..., None, None] * np.eye(3)
    print("block: largest stress (MPa)", np.abs(total).max().round(-3) / 1e6, "| thinner by", np.trace(block.slack, axis1=-2, axis2=-1).mean().round(4))
    assert np.abs(total).max() < 5 * PULL and np.trace(block.slack, axis1=-2, axis2=-1).min() > 5e-3


def test_elastic_limit(pack):
    """Without relaxation, a column pressed at one end has the stress of uniaxial strain: ezz = -q / (K + 4G/3), deviator sxx = -(2/3) G ezz, p = -K ezz."""
    K, G = 3e9, 1e9
    eos, glass = Linear(1e-3, 1 / K, 0.0, 300.0), Glass((G,), (1e30,), 300.0, 40.0, 50.0, 0.0)
    g = Spacing(1e-3, 1e-3, 1e-4, (True, True, True, True, False, False))
    cav = jnp.ones((1, 1, 10), bool)
    T = np.where(np.arange(10) == 0, 600.0, 300.0)[None, None]                    # only the gate cell is hot enough to stay open
    r = pack(cav, jnp.zeros_like(cav).at[0, 0, 0].set(True), cav * 1.0, T, np.zeros(cav.shape), g, newtonian(1.0), eos, lambda t: 1e7, T_melt=300.0, T_wall=300.0,
             k=1e-9, cp=1e3, glass=glass, t_end=1.0, dt_max=0.2, tol=1e-9)
    s, p = r.stress[0, 0, :, 0, 0], r.p[0, 0]
    e = -1e7 / (K + 4 * G / 3)
    print("sxx deviator", s[1:4], "exact", -2 / 3 * G * e, "| p", p[1:4], "exact", -K * e)
    assert np.allclose(s[1:], -2 / 3 * G * e, rtol=0.02) and np.allclose(p[1:], -K * e, rtol=0.02)


def test_sensor_in_the_wall_feels_the_solid_too(pack):
    """The column of test_elastic_limit: the wall carries the full load, more than the pressure in the solid."""
    K, G = 3e9, 1e9
    g, cav = Spacing(1e-3, 1e-3, 1e-4, (True, True, True, True, False, False)), np.ones((1, 1, 10), bool)
    T, z = np.where(np.arange(10) == 0, 600.0, 300.0)[None, None], np.arange(10)[None, None]
    r = pack(cav, z == 0, cav * 1.0, T, np.zeros(cav.shape), g, newtonian(1.0), Linear(1e-3, 1 / K, 0.0, 300.0), lambda t: 1e7, T_melt=300.0, T_wall=300.0, k=1e-9, cp=1e3,
             glass=Glass((G,), (1e30,), 300.0, 40.0, 50.0, 0.0), t_end=1.0, dt_max=0.2, tol=1e-9, probes=[z == 9])
    assert r.probes[-1, 0] == pytest.approx(1e7, rel=0.02) and r.p[0, 0, 9] == pytest.approx(1e7 * K / (K + 4 * G / 3), rel=0.02)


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


def test_temperature_where_stress_lasts():
    for glass, near in ((GLASS, 366.0), (GLASS_ABS, 374.6)):
        G, tau = np.array(glass.G), np.array(glass.tau)
        for p in (0.0, 5e7):
            for lasting in (0.1, 100.0):
                T = float(glass.T_set(p, lasting))
                assert (G * tau).sum() / G.sum() * math.exp(float(glass.log_a(T, p))) == pytest.approx(lasting)
        assert float(glass.T_set()) == pytest.approx(near, abs=0.1)
    p = np.array([0.0, 4e7, 8e7])
    assert (PS.T_t(p) > GLASS.T_set(p)).all() and (ABS.T_t(p) < GLASS_ABS.T_set(p)).all()          # which of the two comes first depends on the data
    assert float(Glass((1e9,), (1e30,), 300.0, 10.0, 50.0, 0.0).T_set()) == math.inf               # it never flows


def test_glass_relaxes_more_slowly_with_age():
    """Struik's law for a glass that ages while its stress relaxes, sigma = sigma_0 exp(-(Z ln(1 + t / age))^(1/3)) (eq. 185 of the thesis), from the spectra of the material files and his table of temperatures."""
    for glass, name, one, ten in ((GLASS, "polystyrene", 67.0, 42.0), (GLASS_ABS, "SAN", 82.0, 59.0)):
        G, tau = np.array(glass.G), np.array(glass.tau)
        assert np.allclose(glass.ageing.Z(np.array([one, ten, -50.0]) + 273.15), [1.0, 0.1, 0.01])
        worst = []
        for C, age in ((23.0, 1.0), (23.0, 3600.0), (ten, 10.0)):             # a glass much older than that relaxes faster near its transition, by its shift with temperature
            Z, left, t = float(glass.ageing.Z(C + 273.15)), np.ones(len(G)), np.concatenate([[0.0], np.logspace(-2, 3, 60) * age])
            seen = []
            for a, b in zip(t[:-1], t[1:]):
                left = left * np.asarray(glass.step(C + 273.15, 0.0, b - a, age - 0.1 + a)[0])
                seen.append((G * left).sum() / G.sum())
            worst.append(np.abs(np.array(seen) - np.exp(-np.cbrt(Z * np.log1p(t[1:] / age)))).max())
            assert np.all(np.diff(seen) < 0)
        print(name, "largest difference from Struik's curve, as a share of the first stress:", np.round(worst, 3), "| left after 1000 times its age at 23 C:", round(seen[-1], 3))
        assert max(worst) < 0.1                                 # the spectrum has one mode per one or two decades
        assert np.asarray(glass.step(296.0, 0.0, 1e6)[0])[-1] > 0.9999 and np.asarray(glass.step(296.0, 0.0, 1e6, np.inf)[0])[-1] > 0.9999        # without an age nothing relaxes there


def test_storage(device):
    """A block that is as cold as the room at ejection: what is left of its stress and stiffness follows from its age and the time of storage alone; and a warm one relaxes more."""
    from moldsolve.core.pack import pack
    g, cav = Spacing(1e-3, 1e-3, 2e-4, (True, True, True, True, True, False)), np.ones((1, 1, 6), bool)
    go = lambda T, **k: pack(cav, np.zeros_like(cav), cav * 1.0, np.full(cav.shape, T), np.full(cav.shape, 2e7), g, newtonian(1e3), PS, lambda t: None, T_melt=T, T_wall=T, k=0.16, cp=1800.0, glass=GLASS, t_end=10.0, dt_max=0.5, device=device, **k)
    room, day = 296.0, 86400.0
    now, later, warm = go(room), go(room, store=(day, room)), go(333.0, store=(day, room))
    G, tau = np.array(GLASS.G), np.array(GLASS.tau)
    exact = (G * np.exp(-GLASS.ageing.beat * float(GLASS.ageing.Z(room)) * math.log((10.1 + day) / 10.1) / tau)).sum()
    print("modulus left after a day (MPa)", later.modulus.ravel()[:2] / 1e6, "exact", exact / 1e6, "of", G.sum() / 1e6, "| ejected at 60 C", warm.modulus.ravel()[:2] / 1e6)
    assert now.modulus is None and np.allclose(later.modulus, exact, rtol=2e-3) and np.allclose(later.T, now.T)
    assert np.abs(later.stress).max() < np.abs(now.stress).max() and warm.modulus.max() < 0.8 * exact
    assert go(room, store=(day, room)).stress == pytest.approx(later.stress)


def test_release_with_less_stiffness_left(device):
    """The strain at ejection meets the modulus that storage has left: the same as a glass with that modulus."""
    from moldsolve.results import PackResult
    from moldsolve.warpage import release
    part, g, z = np.ones((8, 6, 6), bool), Spacing(1e-3, 1e-3, 4e-4, (False,) * 6), np.arange(6)
    zero, one = np.zeros(part.shape), Glass((1e9,), (1.0,), 300.0, 10.0, 50.0, 0.0)
    eos = Linear(1e-3, 1 / 3e9, 0.0, 300.0)
    packed = PackResult(zero + 300.0, zero, g.vol / 1e-3 * (1 + 0.003 * (z - 2.5) ** 2 * np.ones(part.shape)), zero, zero, void=zero, stress=np.zeros((*part.shape, 3, 3)), slack=0.002 * np.ones((*part.shape, 1, 1)) * np.diag([0.0, 0.0, 1.0]))
    a = release(part, g, packed, eos, one._replace(G=(4e8,)), 300.0, device=device)
    packed.modulus = zero + 4e8
    b = release(part, g, packed, eos, one, 300.0, device=device)
    packed.modulus = None
    c = release(part, g, packed, eos, one, 300.0, device=device)
    print("largest stress (MPa)", np.abs(a.stress).max() / 1e6, np.abs(b.stress).max() / 1e6, "| at full stiffness", np.abs(c.stress).max() / 1e6)
    assert np.allclose(a.stress, b.stress, atol=0.01 * np.abs(a.stress).max()) and np.abs(c.stress).max() > 1.5 * np.abs(a.stress).max()


def test_melt_modes_in_the_glass_are_refused(pack):
    """A soft but very slow mode is the rubber plateau of the melt. Its viscosity would come on top of the viscosity law, and the pressure would not get through the cavity."""
    slow = GLASS._replace(G=(*GLASS.G, 1.2e5), tau=(*GLASS.tau, 1e9))
    with pytest.raises(ValueError, match="count twice"):
        plate(pack, 4, PS, slow, 0.1, 0.1)
