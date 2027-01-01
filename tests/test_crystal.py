"""Crystallisation: the kinetics against an ordinary integrator, its heat against the balance of energy and a separate solution of a cooled plate, and the solid that it makes."""
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from moldsolve import crystal
from moldsolve.core import law
from moldsolve.core.crystal import Kinetics, crystallised, grow
from moldsolve.core.fill import Filling
from moldsolve.core.stokes import FULL, PART
from moldsolve.materials import load_yaml, thermal
from moldsolve.pvt import tait_from_yaml
from moldsolve.viscoelastic import Elastic, solid_from_yaml

DOC = load_yaml(Path(__file__).resolve().parents[1] / "data/materials/hdpe_m80064.yaml")
HDPE, EOS = crystal.from_yaml(DOC), tait_from_yaml(DOC)
NAKAMURA = crystal.Crystallisation(lambda T: np.log(0.8) - ((np.asarray(T, float) - 370.0) / 14.0) ** 2, order=2.5, T_end=420.0, latent=1.5e5)
V3 = wp.vec3f


@wp.kernel(enable_backward=False)
def ramp(o: int, k: Kinetics, p: float, dt: float, T: wp.array(dtype=float), out: wp.array(dtype=float)):
    y = V3()
    for i in range(1, T.shape[0]):
        y = grow(k, y, T[i - 1], T[i], p, dt)
        out[i] = crystallised(y)


def rates(model, T, y):
    """The rate equations as they are in the books. Nakamura: y2 = (integral of K)^n."""
    G = np.where(T < model.T_end, np.exp(model.ln_growth(T) + model.slow * np.expm1(-np.minimum(y[2], 50.0))), 0.0)
    if model.order:
        return np.array([G, 0 * G, model.order * np.maximum(y[0], 0.0) ** (model.order - 1) * G])
    return np.array([8 * np.pi * np.exp(model.ln_nuclei(T)) * G, G * y[0], G * y[1]])


def plate(device, model, nz, half, hot, cold, film, cp=2400.0, k=0.25, rho=900.0):
    """Half a plate at rest."""
    part = np.ones((1, 1, nz), bool)
    F = Filling(part, [part], (True,) * 5 + (False,), (1e-3, 1e-3, half / nz), lambda d: law.make(d, law.newtonian(), lambda T, p: np.log(100.0) + 0 * T, 1.0), T_melt=hot, T_wall=cold,
                k=(k, k), cp=(cp, cp), rhocp=rho * cp, h_wall=film, crystals=model, device=device)
    F.flow.state.assign(np.where(F.num.kind == 1, PART | FULL, 0).astype(np.uint8))
    F.rc.fill_(rho * cp)
    F.set_wall(0.0)

    def step(dt):
        F.update()
        F.refresh(F.flow.x)
        F.conduction.step(dt, rho * cp)
        return F.num.unpack(F.T.numpy())[0, 0].astype(float), 1 - F.num.unpack(F.crystals.melt.numpy())[0, 0].astype(float)
    return step


@pytest.mark.parametrize("model", [HDPE, NAKAMURA], ids=["Schneider", "Nakamura"])
@pytest.mark.parametrize("cooling", [0.5, 20.0, 300.0])
def test_kinetics(device, model, cooling):
    """Cooling at a constant rate, in steps of 1 K, at 50 MPa."""
    from moldsolve.core.crystal import Crystals
    p, T = 5e7, np.arange(440.0, 330.0, -1.0)
    t = (T[0] - T) / cooling
    want = solve_ivp(lambda s, y: rates(model, T[0] - cooling * s - model.shift * p, y), (0, t[-1]), np.zeros(3), t_eval=t, method="LSODA", rtol=1e-9, atol=1e-14, max_step=t[1]).y[2]
    want = -np.expm1(-want)
    out = device.zeros(len(T), float)
    device.run(ramp, 1, [Crystals(device, 2, model, 2400.0, 2000.0).law, p, 1.0 / cooling, device.array(T, float)], [out])
    half = np.interp(0.5, want, T) if want[-1] > 0.5 else np.nan
    print(f"{cooling} K/s: half crystallised at {half - 273.15:.1f} C, largest difference {np.abs(out.numpy() - want).max():.4f}")
    assert np.abs(out.numpy() - want).max() < 0.01 and np.abs(model.share(t, T, p) - want).max() < 0.01


def test_heat_of_crystallisation_stays_in(device):
    """No heat leaves: the temperature rises by what the crystals give off, and the crystals slow down by themselves."""
    model, cp, L = HDPE._replace(latent=1.2e5), 2400.0, 1.2e5
    step = plate(device, model, 4, 1e-3, 384.0, 384.0, 1e-9, cp)
    for _ in range(80):
        T, share = step(0.05)
    want = solve_ivp(lambda s, y: rates(model, 384.0 - L / cp * np.expm1(-y[2]), y), (0, 4.0), np.zeros(3), method="LSODA", rtol=1e-9, atol=1e-14).y[2, -1]
    print(f"from 384 K to {T[0]:.2f} K, crystallised {share[0]:.3f}, integrated separately {-np.expm1(-want):.3f}")
    assert np.allclose(T - 384.0, L / cp * share, atol=0.05) and share[0] == pytest.approx(-np.expm1(-want), abs=0.01) and 0.05 < share[0] < 0.9


@pytest.mark.parametrize("nz,dt,limit", [(8, 0.05, 5.0), (16, 0.02, 1.5)])
def test_plate_that_crystallises_while_it_cools(device, nz, dt, limit):
    """Against the method of lines on a fine grid."""
    half, hot, cold, film, cp, k, rho, L, n = 1e-3, 480.0, 320.0, 3000.0, 2400.0, 0.25, 900.0, 1.6e5, 128
    model, times, d = HDPE._replace(latent=L), np.array([1.0, 2.0, 4.0]), half / n

    def flow(_, y):
        T, y = y[3::4], np.array([y[0::4], y[1::4], y[2::4]])
        q = np.zeros(n + 1)
        q[1:-1] = k * (T[:-1] - T[1:]) / d
        q[-1] = (T[-1] - cold) / (1 / film + d / 2 / k)
        r = rates(model, T, y)
        return np.column_stack([*r, (q[:-1] - q[1:]) / d / (rho * cp) + L / cp * np.exp(-y[2]) * r[2]]).ravel()
    y0 = np.zeros(4 * n)
    y0[3::4] = hot
    s = solve_ivp(flow, (0, times[-1]), y0, t_eval=times, method="LSODA", lband=7, uband=7, rtol=1e-6, atol=np.tile([1e-3, 1e-3, 1e-6, 1e-3], n)).y
    want_T, want_x = s[3::4].reshape(nz, -1, 3).mean(1), -np.expm1(-s[2::4]).reshape(nz, -1, 3).mean(1)
    step, t = plate(device, model, nz, half, hot, cold, film, cp, k, rho), 0.0
    for j, until in enumerate(times):
        while t < until - 1e-9:
            T, share = step(dt)
            t += dt
        print(f"{until} s: largest error {np.abs(T - want_T[:, j]).max():.2f} K, of the mean crystallised share {share.mean() - want_x[:, j].mean():+.3f} (of {want_x[:, j].mean():.3f})")
        assert np.abs(T - want_T[:, j]).max() < limit and abs(share.mean() - want_x[:, j].mean()) < 0.03


def test_contact_that_depends_on_the_pressure(device):
    part = np.ones((6, 1, 1), bool)
    F = Filling(part, [part], (False,) * 6, (1e-3,) * 3, lambda d: law.make(d, law.newtonian(), lambda T, p: np.log(100.0) + 0 * T, 1.0), T_melt=480.0, T_wall=320.0, k=0.2, rhocp=2e6,
                h_wall=[[0.0, 1000.0], [4e7, 3000.0], [1e8, 4000.0]], device=device)
    x = np.zeros((F.num.n, 4))
    x[:, 3] = F.num.pack(np.array([-1e5, 0.0, 1e7, 4e7, 7e7, 2e8]).reshape(6, 1, 1))
    F.flow.x.assign(x)
    F.refresh(F.flow.x)
    assert np.allclose(F.num.unpack(F.wall.film.numpy())[:, 0, 0], [1000, 1000, 1500, 3000, 3500, 4000])


def test_elastic_solid(device):
    """A plate that is elastic as soon as it sets. In the end it is off the wall, and every layer has the stress that follows from the volume at which it set: its thickness is free, its
    length is not."""
    from moldsolve.core.pack import pack
    from moldsolve.grid import Spacing
    eos, G, nz = tait_from_yaml(load_yaml(Path(__file__).resolve().parents[1] / "data/materials/ps_678e.yaml")), 1.1e9, 12
    part, h = np.ones((1, 1, nz), bool), 1e-3 / nz
    r = pack(part, part & (np.arange(nz) == 0), part * 1.0, np.full(part.shape, 473.0), np.full(part.shape, 4e7), Spacing(1e-3, 1e-3, h, (True,) * 5 + (False,)), lambda rate, T, p: np.full(np.shape(rate), 1e3), eos,
             lambda t: None, T_melt=473.0, T_wall=328.0, k=0.16, cp=1900.0, glass=Elastic((G,)), h_wall=3000.0, t_end=25.0, dt_max=0.02, growth=1.1, device=device)
    assert r.history["solid"][-1] == 1.0
    T, p0 = r.T[0, 0], r.p_freeze[0, 0]
    set_at = eos.v(p0, eos.b5 + eos.b6 * p0)
    want = [-1.5 * brentq(lambda s: s - 4 / 3 * G * np.log(float(eos.v(s, a)) / b), -9e7, 1e8) for a, b in zip(T, set_at)]
    plane, across = r.stress[0, 0, :, 0, 0] - r.p[0, 0], r.stress[0, 0, :, 2, 2] - r.p[0, 0]
    print("stress in the plane from centre to wall (MPa)", (plane[::3] / 1e6).round(1), "from the volume at setting", (np.array(want)[::3] / 1e6).round(1), "| across", (across[::3] / 1e6).round(3))
    assert np.abs(across).max() < 2e5 and np.abs(plane - want).max() < 0.05 * np.max(want)


def test_strip_of_polyethylene(device):
    """Packed at 50 MPa: without crystals the pressure at the end is lost long before it is with them, because their heat keeps the middle warm."""
    from moldsolve.core.pack import Packing
    from moldsolve.grid import Spacing
    from moldsolve.shape import across_wall
    nz, sym = 8, (False, False, True, True, True, False)
    h, part = (1e-3, 1e-3, 0.6e-3 / nz), np.ones((40, 1, nz), bool)
    gate, lost = part & (np.arange(40) == 0)[:, None, None], {}
    for name, model in (("crystals", HDPE), ("none", None)):
        k, cp = thermal(DOC, EOS.b5)
        if model is None:
            k, cp = (lambda T, f=f: np.where(np.asarray(T) > EOS.b5, f[0](T), f[1](T)) for f in (k, cp))
        F = Filling(part, [gate], sym, h, lambda d: law.from_yaml(d, DOC), T_melt=493.0, T_wall=323.0, k=k, cp=cp, rhocp=2.1e6, h_wall=3000.0, crystals=model, device=device)
        assert F.run(part.sum() * np.prod(h) / 0.2, stop_fraction=0.999).status == "ok"
        if model is None:
            with pytest.raises(ValueError, match="jumps by"):
                Packing(F, EOS._replace(b7=0.0), cp)
        r = Packing(F, EOS, cp, glass=solid_from_yaml(DOC), thin=across_wall(part, Spacing(*h, sym))).run(lambda t: 5e7, t_end=8.0, probes=[part & (np.arange(40) > 35)[:, None, None] & (np.arange(nz) == nz - 1)])
        end = r.probes[:, 0]
        assert r.status == "ok" and np.abs(r.history["mass_error"]).max() < 1e-12 and r.history["failed"].sum() == 0
        lost[name] = float(r.history["t"][np.flatnonzero(end > 0.5 * end.max())[-1]])
    print("half of the pressure at the end is lost after (s)", lost)
    assert lost["crystals"] > 1.5 * lost["none"]
