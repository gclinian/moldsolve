"""The solver in Warp: flow and filling. Exact solutions first, then the older solver in JAX, then conservation and what the machine settings do."""
import numpy as np
import pytest
import warp as wp
from scipy.optimize import brentq

from moldsolve.core import law, rheo
from moldsolve.core.fill import Filling
from moldsolve.core.heat import Conduction
from moldsolve.core.pvt import Eos, volume
from moldsolve.core.stokes import FULL, HELD, PART

H, K, RC, FILM, MELT, WALL = 2e-3, 0.16, 2.2e6, 3000.0, 493.0, 318.0       # m, W/m/K, J/m^3/K, W/m^2/K, K, K
N, TAU, D1, D2, A1, A2 = 0.25, 3e4, 1e12, 373.0, 30.0, 51.6                 # a melt of the Cross-WLF kind, made up
SLIT = (False, False, True, True, True, False)


def eta0(T):
    return np.where(T > D2, D1 * np.exp(-A1 * (T - D2) / (A2 + T - D2)), 1e30)


def melt(dev):
    return law.make(dev, law.cross(N), law.wlf(D1, D2, A1, A2), TAU)


def newtonian(eta):
    return lambda dev: law.make(dev, law.newtonian(), lambda T, p: np.full(np.shape(T), np.log(eta)), 1.0)


def rate(stress, T):
    """Shear rate of that melt under a stress, by bisection of its logarithm; no code shared with the solver."""
    lo, hi = np.full(np.shape(stress), -80.0), np.full(np.shape(stress), 40.0)
    for _ in range(60):
        m = 0.5 * (lo + hi)
        big = eta0(T) * np.exp(m) / (1 + (eta0(T) * np.exp(m) / TAU) ** (1 - N)) > stress
        lo, hi = np.where(big, lo, m), np.where(big, m, hi)
    return np.exp(0.5 * (lo + hi))


def filling(part, gates, sym, h, device, viscosity=melt, **k):
    return Filling(part, gates, sym, h if np.ndim(h) else (h,) * 3, viscosity, device=device, **dict(T_melt=MELT, T_wall=WALL, k=K, rhocp=RC, h_wall=FILM) | k)


def layer(t, n=400, steps=400):
    """Temperature across half the thickness, from the wall, t seconds after the melt came."""
    d, dt = H / 2 / n, t / steps
    A, i = np.zeros((n, n)), np.arange(n - 1)
    A[i, i] += K / d
    A[i + 1, i + 1] += K / d
    A[i, i + 1] = A[i + 1, i] = -K / d
    wall = 1 / (d / 2 / K + 1 / FILM)
    A[0, 0] += wall
    B, T = np.linalg.inv(np.eye(n) * RC * d / dt + A), np.full(n, MELT)
    for _ in range(steps):
        T = B @ (RC * d / dt * T + np.eye(n)[0] * wall * WALL)
    return T


@wp.kernel(enable_backward=False)
def layers_of_known_thickness(o: int, a: wp.array(dtype=wp.vec2f), out: wp.array(dtype=wp.float32)):
    i = o + wp.tid()
    out[i] = rheo.layer(wp.float32(100.0), wp.float32(100.0) + wp.float32(100.0) * a[i][0], wp.float32(0.0), wp.float32(1.0), a[i][1])[3]


def test_thickness_of_the_cold_layer(device):
    """From the mean temperatures of two cells to the thickness of the layer, and above all at exactly one and two cells, where the formula changes."""
    rng, n = np.random.default_rng(0), 200000
    near = lambda x: x + rng.normal(0, 1, n) * 10.0 ** rng.uniform(-9, -2, n)
    s, rh = np.concatenate([near(1.0), np.minimum(near(2.0), 2.0), rng.uniform(1e-3, 2, n)]), 10.0 ** rng.uniform(-4, 1.5, 3 * n)
    beyond = np.where(s > 1, (1 - 1 / np.maximum(s, 1)) ** 3 * s / 3, 0.0)      # what the second cell lacks
    g = s / (s + 2 * rh)
    rho = g * (s / 3 - 2 * beyond) / (1 - g * (s / 3 - beyond))                 # (T2 - T1) / (T1 - T wall)
    got = device.zeros(3 * n, wp.float32)
    device.run(layers_of_known_thickness, 3 * n, [device.array(np.stack([rho, rh], 1).astype(np.float32), wp.vec2f)], [got])
    got = got.numpy()
    error = np.abs(np.where(got > 1e29, 2.0, got) - s)
    print("largest error of the thickness, in cells:", error.max())
    assert np.isfinite(got).all() and error.max() < 5e-3


def test_sums_share_the_cores():
    """A kernel that goes through its cells in blocks has few items, but each of them is a lot of work."""
    from moldsolve.core.device import Device
    dev = Device("cpu", threads=2)
    assert len(dev._pieces(100, dev.block)) == dev.threads and len(dev._pieces(100)) == 1 and len(dev._pieces(1, dev.block)) == 1


@pytest.mark.parametrize("nz,limit", [(4, 0.04), (8, 0.03), (16, 0.03)])
def test_slit_with_a_cold_layer(device, nz, limit):
    """Flow between two plates when the melt next to them is cold or already solid. The layer can be thinner than a cell; the pressure gradient must be right all the same."""
    L, h = max(12, 3 * nz), H / nz                                          # cells, long enough for a straight pressure line
    part = np.ones((L, 2, nz // 2), bool)
    gate, end = np.zeros_like(part), np.zeros_like(part)
    gate[0] = end[-1] = True
    F = filling(part, [gate], SLIT[:4] + (False, True), h, device)
    cav, y, error = F.num.kind == 1, (np.arange(400) + 0.5) * H / 800, {}
    for t in (0.01, 0.1, 1.0):
        T = layer(t)
        F.set_wall(0.0)
        state = np.where(cav, PART | FULL, 0).astype(np.uint8)
        state[F.gates[0]], state[F.num.pack(end)] = PART | HELD, PART
        F.flow.state.assign(state)
        F.T.assign(F.num.pack(np.broadcast_to(T.reshape(nz // 2, -1).mean(1), part.shape).copy()).astype(np.float32))
        F.flow.held.assign(np.where(F.gates[0], 1.5e8 * (L - 1) * h, 0.0))
        for i in range(16):
            F.update()
            F.flow.solve(tol=1e-5, fresh=i == 0, maxiter=100)
        F.measure()
        q = 2 * F.parts[0][-1].numpy()[0][0] / (2 * h)                     # per width, both halves
        a, b = max(3, nz), L - max(3, nz)
        p = F.num.unpack(F.flow.x.numpy())[a:b, :, :, 3].mean((1, 2))
        got = -np.polyfit(np.arange(b - a) * h, p, 1)[0]
        flow = lambda G: 2 * (rate(G * (H / 2 - y), T) * (H / 2 - y)).sum() * H / 800
        error[t] = got / brentq(lambda G: flow(G) - q, got / 5, got * 5) - 1
    print(f"{nz} cells across, error of the pressure gradient after", {t: f"{e:+.1%}" for t, e in error.items()})
    assert max(map(abs, error.values())) < limit


def through(part, h, device, *, jax=False):
    """Flow (m^3/s) of a melt of one viscosity from the first to the last column of cells at 1 MPa, and the same divided by the pressure gradient before the middle. Symmetric at y = 0 and z = 0."""
    n, eta, sym = part.shape, 700.0, (False, False, True, False, True, False)
    gate, end = np.zeros(n, bool), np.zeros(n, bool)
    gate[0], end[-1] = part[0], part[-1]
    if jax:
        import jax.numpy as jnp
        from moldsolve.grid import Spacing
        from moldsolve.reference.flow3d import solve_stokes
        r = solve_stokes(jnp.asarray(part), jnp.asarray(part & ~end), jnp.full(n, eta), jnp.zeros(n), Spacing(h, h, h, sym), held=jnp.asarray(gate), p_held=1e6, tol=1e-7, maxiter=400)
        p, u = np.asarray(r.p), np.asarray(r.vel.u)
    else:
        F = filling(part, [gate], sym, h, device, newtonian(eta), T_wall=MELT, h_wall=1e-9)
        cav = F.num.kind == 1
        F.set_wall(0.0)
        state = np.where(cav, PART | FULL, 0).astype(np.uint8)
        state[F.gates[0]], state[F.num.pack(end)] = PART | HELD, PART
        F.flow.state.assign(state)
        F.flow.held.assign(np.where(F.gates[0], 1e6, 0.0))
        for i in range(8):
            F.update()
            F.flow.solve(tol=1e-7, fresh=i == 0, maxiter=300)
        x = F.num.unpack(F.flow.x.numpy())
        p, u = x[..., 3], x[..., 0]
    i, j = n[0] // 4, n[0] // 2
    Q = float(u[j].sum()) * h**2
    return Q, Q * (j - i) * h / float(p[i][part[i]].mean() - p[j][part[j]].mean())


def test_square_duct(device):
    """Walls on all sides, exact solution. On coarse grids the error is a fraction of what the JAX solver has."""
    a, k, error = 0.01, np.arange(1, 200, 2), {}
    exact = a**4 / (12 * 700.0) * (1 - 192 / np.pi**5 * (np.tanh(k * np.pi / 2) / k**5).sum()) / 4
    for m in (2, 4, 8):
        error[2 * m] = tuple(through(np.ones((8 * m, m, m), bool), a / 2 / m, device, jax=j)[1] / exact - 1 for j in (False, True))
    print("square duct, flow, cells per side: (Warp, JAX)", {n: tuple(f"{e:+.1%}" for e in v) for n, v in error.items()})
    assert abs(error[4][0]) < 0.09 and abs(error[8][0]) < 0.02 and abs(error[16][0]) < 0.004
    assert all(abs(a) < abs(b) / 2 for a, b in error.values())


def test_flow_around_a_corner(device):
    """A duct that gets narrow in the middle. Both solvers go to the same flow as the grid is refined; the one in Warp is closer on every grid."""
    def part(m):
        p = np.ones((16 * m, 8 * m, 6 * m), bool)
        p[5 * m:9 * m, :5 * m] = False
        return p
    new, old = ([through(part(m), 1e-3 / m, device, jax=j)[0] for m in (1, 2)] for j in (False, True))
    fine = through(part(4), 2.5e-4, device)[0]
    print("flow against the finest grid:", [(f"{a / fine - 1:+.1%}", f"{b / fine - 1:+.1%}") for a, b in zip(new, old)])
    assert all(abs(a - fine) < abs(b - fine) for a, b in zip(new, old)) and new[1] == pytest.approx(fine, rel=0.05) and old[1] == pytest.approx(new[1], rel=0.05)


@pytest.mark.parametrize("nz", [4, 8, 16])
def test_conduction(device, nz):
    """A plate of still melt between two cold walls against the series solution. `rheo.layers` sets the heat transfer of the cells at the walls."""
    part = np.ones((2, 2, nz), bool)
    F = filling(part, [part & False], (True,) * 4 + (False, False), H / nz, device)
    F.flow.state.assign(np.where(F.num.kind == 1, PART | FULL, 0).astype(np.uint8))
    F.set_wall(0.0)
    c, b, Bi = Conduction(F.flow, F.wall, F.gain, F.rc, F.T, F.src, PART), H / 2, FILM * H / 2 / K
    z, t, error = (np.arange(nz) + 0.5) * H / nz, 0.0, {}
    roots = [brentq(lambda s: s * np.sin(s) - Bi * np.cos(s), i * np.pi, i * np.pi + np.pi / 2) for i in range(60)]
    for until in (0.1, 0.5, 3.0):
        dt = (until - t) / 100
        for _ in range(100):
            F.update()
            c.step(dt, RC)
        t, mean = until, 0.0
        for r in roots:                                                     # mean over every cell
            a = np.abs(z - b) / b
            d = 0.5 * (H / nz) / b
            mean = mean + 4 * np.sin(r) / (2 * r + np.sin(2 * r)) * np.exp(-r**2 * K / RC * t / b**2) * (np.sin(r * (a + d)) - np.sin(r * (a - d))) / (2 * d * r)
        error[t] = float(np.abs((F.num.unpack(F.T.numpy())[0, 0] - WALL) / (MELT - WALL) - mean).max())
    print(f"{nz} cells across, largest error of the mean temperature of a cell, of the whole range:", {t: f"{e:.1%}" for t, e in error.items()})
    assert max(error.values()) < {4: 0.06, 8: 0.03, 16: 0.02}[nz]


@wp.kernel(enable_backward=False)
def volumes(o: int, e: Eos, p: wp.array(dtype=wp.float64), T: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.vec3d)):
    i = o + wp.tid()
    out[i] = volume(e, p[i], T[i])


def strip(nz, device, length=60e-3, seconds=1.0, **run):
    """A strip of 2 mm that fills from one end; half its thickness."""
    h = H / nz
    part = np.ones((round(length / h), 2, nz // 2), bool)
    gate = np.zeros_like(part)
    gate[0] = True
    F = filling(part, [gate], SLIT, h, device)
    return F, F.run(part.sum() * h**3 / seconds, **run)


def test_pressure_hardly_depends_on_the_grid(device):
    """Two cells across are enough for a first look, four for the pressure within some percent."""
    p = {}
    for nz in (2, 4, 6, 8):
        r = strip(nz, device, stop_fraction=0.995)[1]
        assert r.status == "ok" and np.abs(r.history["volume_error"]).max() < 1e-9 and WALL < r.history["T_min"].min()
        p[nz] = float(np.interp(0.95, r.history["fraction"], r.history["p_gate"])) / 1e6
    print("pressure at 95 % filled (MPa) for 2, 4, 6, 8 cells across:", {n: round(x, 2) for n, x in p.items()})
    assert abs(p[2] / p[8] - 1) < 0.2 and abs(p[4] / p[8] - 1) < 0.08 and abs(p[6] / p[8] - 1) < 0.04


def test_hotter_melt_needs_less_pressure_and_slow_filling_cools_more(device):
    at = lambda r: float(np.interp(0.95, r.history["fraction"], r.history["p_gate"]))
    part = np.ones((40, 2, 2), bool)
    gate = np.zeros_like(part)
    gate[0] = True
    go = lambda T, s: filling(part, [gate], SLIT, H / 4, device, T_melt=T).run(part.sum() * (H / 4) ** 3 / s, stop_fraction=0.995)
    base, hot, slow = go(493.0, 0.5), go(513.0, 0.5), go(493.0, 3.0)
    assert at(hot) < 0.9 * at(base)
    assert np.nanmin(slow.T_front) < np.nanmin(base.T_front) <= 493.0 + 20


def test_second_gate_opens_later(device):
    """Two gates at the ends of a strip, a melt of one viscosity. Both open from the start: the fronts meet in the middle. The second opens when the first front has gone a cells: from then on
    both have the same pressure, so the flows are as 1 / length, and with x + y = n the fronts meet where x^2 - a^2 = y^2."""
    from moldsolve.grid import Spacing
    from moldsolve.results import weld_lines
    n, h = 80, 5e-4
    part = np.ones((n, 20, 2), bool)
    a, b = np.zeros_like(part), np.zeros_like(part)
    a[0] = b[-1] = True
    sym, where = (False, False, True, False, True, False), {}
    for name, late in (("together", 0.0), ("after 0.5 s", 0.5)):
        F = filling(part, [a, b], sym, h, device, newtonian(700.0), T_wall=MELT, h_wall=1e-9)
        r = F.run(part.sum() * h**3 / 1.0, open_gates=lambda t, filled: [True, t >= late])
        angle = weld_lines(part, F.num.unpack(r.speed), Spacing(h, h, h, sym))
        where[name] = float(np.unique(np.argwhere(np.isfinite(angle))[:, 0]).mean() + 0.5)
        assert r.status == "ok" and np.nanmax(angle) < 45 and np.isfinite(angle).sum() >= 20
    print("weld line, cells from the first gate:", where)
    assert where["together"] == pytest.approx(n / 2, abs=1) and where["after 0.5 s"] == pytest.approx(n / 2 + (0.5 * n) ** 2 / (2 * n), abs=2)


def test_pressure_limit_and_switch_over(device):
    """A machine that cannot give more than 2.5 MPa slows down and ends in a short shot. The same with a low holding pressure after switch-over; with a high one the strip fills."""
    free = strip(4, device)[1]
    limited = strip(4, device, p_limit=2.5e6)[1]
    print(f"free: {free.history['p_gate'].max() / 1e6:.1f} MPa; limit 2.5 MPa: {limited.status} at {limited.history['fraction'][-1]:.1%}")
    assert free.status == "ok" and free.history["p_gate"].max() > 5e6
    assert limited.status == "short shot" and limited.history["p_gate"].max() < 2.51e6 and 0.5 < limited.history["fraction"][-1] < 0.99
    for hold, status in ((2e7, "ok"), (2e6, "short shot")):
        F, r = strip(4, device, switch=lambda t, filled, p: filled > 0.8, hold=lambda t: hold)
        after = r.history["t"] > F.t_switch * 1.0001
        print(f"held at {hold / 1e6:.0f} MPa from {F.t_switch:.2f} s: {r.status}")
        assert r.status == status and after.any() and np.allclose(r.history["p_gate"][after], hold, rtol=1e-3)


def test_speed_profile(device):
    """Slow for the first third, then fast: the volume that came in follows the profile."""
    part = np.ones((120, 2, 2), bool)
    V = part.sum() * (H / 4) ** 3
    Q = lambda t, filled: V * (0.5 if filled < 0.33 else 2.0)
    gate = np.zeros_like(part)
    gate[0] = True
    r = filling(part, [gate], SLIT, H / 4, device).run(Q)
    t = np.interp([0.33, 0.95], r.history["fraction"], r.history["t"])
    assert t[0] == pytest.approx((0.33 - 2 / 120) / 0.5, rel=0.01) and t[1] - t[0] == pytest.approx(0.31, abs=0.015)       # two columns are full at the start; the speed changes at the end of a step


@pytest.mark.parametrize("nz", [4, 16])
def test_thin_cells(device, nz):
    """Cells much longer than thick, for flat parts. The layers fill together: one step per column, not one per cell. The pressure is that of a slit, 12 eta U L / H^2."""
    dx, n, U, eta = 4e-3, 15, 0.1, 1e3
    h = (dx, dx, H / 2 / nz)
    part = np.ones((n, 1, nz), bool)
    gate = np.zeros_like(part)
    gate[0] = True
    F = filling(part, [gate], SLIT, h, device, newtonian(eta), T_wall=MELT, h_wall=1e-9)
    r = F.run(U * dx * H / 2, stop_fraction=0.9999)
    assert r.status == "ok" and len(r.history["t"]) < 1.5 * n and np.abs(r.history["volume_error"]).max() < 1e-12
    x, p = np.array([2, 9]), F.num.unpack(r.p)[:, 0].mean(-1)
    assert (p[x[0]] - p[x[1]]) / (7 * dx) == pytest.approx(12 * eta * U / H**2, rel=0.01)


@pytest.mark.parametrize("h", [(1e-3, 1e-3, 1e-4), (5e-4, 1e-3, 1e-4)])
def test_rib_of_thin_cells(device, h):
    """A rib on a plate: there the melt runs in the direction in which the cells are thin, ten and more to a group. They must not take more melt than they hold. (They held six times as
    much, because a group passed its surplus on only through the cells on its rim.)"""
    part = np.zeros((24, 6, 140), bool)
    part[:, :, :20] = part[10:14] = True
    gate = np.zeros_like(part)
    gate[0, :, :20] = True
    F = filling(part, [gate], (False,) * 6, h, device, newtonian(1e3))
    r = F.run(part.sum() * np.prod(h) / 0.5, stop_fraction=0.9999)
    f = F.num.unpack(F.f.numpy())
    print(f"largest filling {f.max():.4f} after {len(r.history['t'])} steps")
    assert r.status == "ok" and f.max() < 1.01 and np.abs(r.history["volume_error"]).max() < 1e-12


def test_loose_cells_at_the_front(device, monkeypatch):
    """Long thin cells that fill one by one make the front ragged, and some cells there hardly hang on to the rest. Rounding errors used to drive them off to 1e8 times the speed of the
    melt, while the residual, relative to that speed, looked fine."""
    from moldsolve.core import fill
    monkeypatch.setattr(fill, "front_blocks", lambda num, h, sym: None)
    part = np.ones((31, 6, 8), bool)
    part[0, :, 4:] = False
    gate = part & (np.arange(31)[:, None, None] == 0)
    F = filling(part, [gate], (False, False, True, False, True, False), (1e-2, 1e-2, 1.5e-4), device, T_melt=513.0)
    r = F.run(4.9e-5)
    assert r.status == "ok" and F.peak.numpy()[:, 0].max() < 1e5


def test_gate_is_open_to_the_melt(device):
    """A strip fed through its first column. There is no wall where the melt comes in, so that column does not freeze before the middle of the strip, whether its cells are long or short;
    somewhat later, because fresh melt goes through it. (Cooled through that face, the short cells closed after half the time.)"""
    from moldsolve.core.pack import Packing
    from moldsolve.materials import load_yaml
    from moldsolve.pvt import tait_from_yaml
    eos = tait_from_yaml(load_yaml("ps_678e"))
    for dx in (4e-3, 1e-3):
        part = np.ones((round(0.024 / dx), 1, 4), bool)
        gate = np.zeros_like(part)
        gate[0] = True
        F = filling(part, [gate], SLIT, (dx, 1e-3, H / 8), device)
        F.run(part.sum() * dx * 1e-3 * H / 8 / 0.3, stop_fraction=0.9999)
        r = Packing(F, eos, 2000.0).run(lambda t: 2e7, t_end=20.0)
        open_for = r.t_freeze[:, 0, 0]
        print(f"cells {1e3 * dx:.0f} mm long: gate closed after {open_for[0]:.2f} s, the middle after {open_for[len(part) // 2]:.2f} s")
        assert 0.98 < open_for[0] / open_for[len(part) // 2] < 1.25


def test_force_on_the_mould(device):
    """Still melt at one pressure: pressure times the area seen along z, with a step in the part and a plane of symmetry in y."""
    from moldsolve.core.pack import pack
    from moldsolve.grid import Spacing
    from moldsolve.pvt import Linear
    h = 1e-3
    part = np.ones((6, 4, 4), bool)
    part[3:, :, 2:] = False
    gate = np.zeros_like(part)
    gate[0] = True
    r = pack(part, gate, part * 1.0, np.full(part.shape, MELT), np.full(part.shape, 3e7), Spacing(h, h, h, (False, False, True, False, False, False)), lambda rate, T, p: np.full(np.shape(rate), 1e3),
             Linear(1e-3, 1e-9, 0.0, MELT), lambda t: 3e7, T_melt=MELT, T_wall=MELT, k=K, cp=2000.0, h_wall=1.0, t_end=0.5, device=device)
    assert r.history["opening_force"][-1] == pytest.approx(3e7 * 24 * h**2, rel=1e-3)


def test_wall_that_gets_warmer_again(device):
    """A still plate whose walls warm up and cool down again, in many columns with slightly different walls: in some of them the plastic at the wall has just about the temperature of
    the wall, while it is warmer inside. The heat transfer per kelvin has no meaning there; it used to become negative, and the temperature jumped by a hundred kelvin."""
    from scipy.integrate import solve_ivp
    nz, n, dt, end, columns = 12, 240, 0.1, 30.0, 1000
    wall = lambda t: WALL + 12.0 * np.sin(2 * np.pi * t / 9.0)
    U = 1 / (1 / FILM + H / n / 2 / K)
    flow = lambda t, T: np.diff(np.concatenate([[U * (T[0] - wall(t))], K * np.diff(T) * n / H, [U * (wall(t) - T[-1])]])) * n / H / RC
    times = np.arange(1, round(end / dt) + 1) * dt
    want = solve_ivp(flow, (0, end), np.full(n, float(MELT)), t_eval=times, method="LSODA", lband=1, uband=1, rtol=1e-7, atol=1e-4).y.reshape(nz, -1, len(times)).mean(1)
    part, more = np.ones((columns, 1, nz), bool), np.linspace(0, 1, columns)[:, None, None]
    F = Filling(part, [part & False], (True,) * 4 + (False, False), (1.0, 1.0, H / nz), lambda d: law.make(d, law.newtonian(), lambda T, p: np.log(100.0) + 0 * T, 1.0), T_melt=MELT, T_wall=lambda t: wall(t) + more * np.ones(part.shape), k=K, rhocp=RC, h_wall=FILM, device=device)
    F.flow.state.assign(np.where(F.num.kind == 1, PART | FULL, 0).astype(np.uint8))
    F.rc.fill_(RC)
    error, least = np.zeros(len(times)), np.inf
    for i, t in enumerate(times):
        F.set_wall(t)
        F.update()
        least = min(least, F.gain.numpy().min())
        F.conduction.step(dt, RC)
        error[i] = np.abs(F.num.unpack(F.T.numpy())[:, 0] - want[:, i] - more[:, :, 0] * 0.5).max()
    print(f"largest error of the mean temperature of a cell after 3, 10 and 20 s: {error[30:].max():.2f}, {error[100:].max():.2f}, {error[200:].max():.2f} K of {MELT - WALL:.0f} K; least heat transfer {least:.3g} W/m^3/K")
    assert least >= 0
    assert error[100:].max() < 1.5


def test_conduction_with_crystallisation(device):
    """A plate whose heat capacity has the peak of crystallisation, 190 kJ/kg within some kelvin, and whose conductivity depends on the temperature, against a fine solution in
    enthalpy, written separately. With a heat capacity taken at the old temperature the peak would be stepped over."""
    from scipy.integrate import solve_ivp
    from moldsolve.core import law, rheo
    from moldsolve.core.fill import Filling, capacities
    half, rho, hot, cold, nz, dt = H / 2, 900.0, 500.0, 313.0, 20, 0.05
    cp = lambda T: 2000.0 + 600.0 * (np.asarray(T) > 390) + 25000.0 * np.exp(-0.5 * ((np.asarray(T) - 385.0) / 3.0) ** 2)
    k = lambda T: 0.25 - 3e-4 * (np.asarray(T) - 313.0)
    fine = np.arange(200, 802, 0.05)
    warm = np.concatenate([[0], np.cumsum(0.5 * (cp(fine[1:]) + cp(fine[:-1])) * 0.05)])
    n, times = 400, (2.0, 6.0, 12.0)

    def flow(_, y):
        T = np.interp(y, warm, fine)
        K_, q = k(T), np.zeros(n + 1)
        q[1:-1] = 2 * K_[1:] * K_[:-1] / (K_[1:] + K_[:-1]) * (T[:-1] - T[1:]) * n / half
        q[0] = -(T[0] - cold) / (1 / FILM + half / n / 2 / K_[0])
        return (q[:-1] - q[1:]) * n / half / rho
    want = np.interp(solve_ivp(flow, (0, times[-1]), np.full(n, np.interp(hot, fine, warm)), t_eval=times, method="LSODA", lband=1, uband=1, rtol=1e-6, atol=1).y, warm, fine)
    part = np.ones((1, 1, nz), bool)
    F = Filling(part, [part], (True,) * 4 + (False, False), (1e-3, 1e-3, H / nz), lambda d: law.make(d, law.newtonian(), lambda T, p: np.log(100.0) + 0 * T, 1.0), T_melt=hot, T_wall=cold, k=k, rhocp=rho * float(cp(hot)), h_wall=FILM, cp=cp, device=device)
    F.flow.state.assign(np.where(F.num.kind == 1, PART | FULL, 0).astype(np.uint8))
    F.set_wall(0.0)
    t, error = 0.0, []
    for j, until in enumerate(times):
        while t < until - 1e-9:
            F.update()
            F.refresh(F.flow.x)
            device.run(capacities, F.num.n, [F.conduction.content, F.T, rho], [F.rc])
            F.conduction.step(dt, rho * 2000.0)
            t += dt
        r = want[:, j].reshape(nz // 2, -1).mean(1)
        error.append(np.abs(F.num.unpack(F.T.numpy())[0, 0] - np.concatenate([r, r[::-1]])).max())
    print("largest error of the mean temperature of a cell (K):", np.round(error, 2))
    assert max(error) < 2.5                                                 # of 187 K


def test_semi_crystalline_volume(device):
    """The equation of state of the kernels is that of pvt.Tait, with the terms b7 to b9 of a semi-crystalline plastic."""
    from moldsolve.core import pvt as kernel_pvt
    from moldsolve.pvt import tait_from_yaml
    sheet = dict(b1m=1.274e-3, b2m=1.0e-6, b3m=9.0e7, b4m=4.7e-3, b1s=1.16e-3, b2s=6.0e-7, b3s=1.5e8, b4s=4.0e-3, b5=402.0, b6=1.5e-7, b7=1.1e-4, b8=7.0e-2, b9=1.4e-8)        # shaped like a polypropylene
    eos = tait_from_yaml({"name": "x", "params": sheet})
    e = kernel_pvt.make(device, eos, 2000.0)
    p, T = (a.ravel() for a in np.meshgrid([0.0, 2e7, 1e8], np.linspace(290, 500, 40)))
    out = device.zeros(len(p), wp.vec3d)
    device.run(volumes, len(p), [e, device.array(p, wp.float64), device.array(T, wp.float64)], [out])
    v, kappa, beta = out.numpy().T
    assert np.allclose(v, eos.v(p, T), rtol=1e-5) and np.allclose(kappa, eos.compressibility(p, T), rtol=1e-4)
    assert float(eos.v(0.0, 402.5)) - float(eos.v(0.0, 300.0)) > 1.0e-4 and np.isclose(float(eos.v_solid(0.0, 402.0)), 1.27e-3)
