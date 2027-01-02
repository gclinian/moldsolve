"""Runner networks: channels and networks with exact solutions, the same runner as a channel and as part of the grid, the same mould described in two ways, and what a case file may say."""
import json
import math

import meshio
import numpy as np
import pytest
import yaml
from scipy.special import jn_zeros
from test_core import filling

from moldsolve import crystal, query, runner, schema, shape
from moldsolve.case import finish, load_case, mesh, network, run
from moldsolve.cli import main
from moldsolve.core import law
from moldsolve.core.feed import CLOSE, Feed
from moldsolve.core.pack import Packing
from moldsolve.grid import Spacing
from moldsolve.materials import load_yaml, thermal
from moldsolve.pvt import tait_from_yaml
from moldsolve.rheology import power_law
from moldsolve.survey import check
from moldsolve.viscoelastic import solid_from_yaml

MU, N, CONS, Q = 100.0, 0.3, 2e4, 2e-5                      # Pa s; exponent and Pa s^n of a power law; m^3/s
ROUND, mm = runner.round_(5e-3), 1e-3
quiet = lambda *a: None


def newtonian(dev):
    return law.make(dev, law.newtonian(), lambda T, p: np.full(np.shape(T), np.log(MU)), 1.0)


def power(dev):
    return law.from_function(dev, lambda r, T, p: power_law(CONS, N)(r, T, p), 500.0)


def stuff(l, k=0.15, cp=2000.0, solid=300.0):
    return runner.Plastic(l, lambda p, T, x: np.full(np.broadcast_shapes(np.shape(p), np.shape(T)), 1e-3), lambda p: np.full(np.shape(p), solid), k, cp)


def path(*points):
    return np.array(points, float) * mm


def with_gates(lines, nozzle=(0, 0, 0)):
    channels = runner.tree(lines, np.array(nozzle) * mm)
    ends = runner.ends(channels)
    return [c._replace(gate=ends.index(i)) if i in ends else c for i, c in enumerate(channels)]


def network_of(lines, l, full=True, **k):
    """A network whose gates are at no pressure."""
    net = runner.Network(with_gates(lines), stuff(l), **dict(T_melt=500.0, T_wall=500.0, film=1e4, rho=1000.0) | k)
    if full:
        net.f[:], net.open = 1.0, set(net.end_of)
        net.at = {g: (0.0, 0.0, 1e12) for g in net.end_of}
        net._warm()
    return net


def slit(n, k, w, h, L):
    return 2 * k * L / h * ((2 * n + 1) / n * 2 * Q / (w * h**2)) ** n


def duct(a, b, L):
    """Newtonian flow through a rectangle a wide and b high, from its series."""
    return 12 * MU * L * Q / (a * b**3 * (1 - 192 * b / a / math.pi**5 * sum(math.tanh(j * math.pi * a / 2 / b) / j**5 for j in range(1, 60, 2))))


# ---------------------------------------------------------------- channels and networks by themselves

def test_pressure_of_single_channels(device):
    L, r, line = 0.1, 2.5e-3, [path((0, 0, 0), (100, 0, 0))]
    for l, section, want in ((newtonian, ROUND, 8 * MU * L * Q / (math.pi * r**4)), (power, ROUND, 2 * CONS * L / r * ((3 * N + 1) / N * Q / (math.pi * r**3)) ** N),
                             (power, runner.Section(0, 1e-3, 4e-5), slit(N, CONS, 0.02, 2e-3, L)), *((newtonian, runner.trapezoid(1e-2, a * 1e-2), duct(1e-2, a * 1e-2, L)) for a in (1.0, 0.5, 0.41, 0.39, 0.1))):
        net = network_of([(*line, (section, section), 1, None)], l(device))
        net.solve(Q=Q)
        print(section, net.P / want)
        assert net.P == pytest.approx(want, rel=2e-3)
        P = net.P
        net.solve(P=P)
        assert net.q == pytest.approx(Q, rel=1e-4)
    slow, steep = network_of([(*line, (ROUND, ROUND), 1, None)], power(device)), network_of([(*line, (runner.round_(3e-3), runner.round_(7e-3)), 1, None)], power(device))
    slow.solve(Q=Q), steep.solve(Q=Q)
    a, b, e = 1.5e-3, 3.5e-3, 3 * N                         # a cone: the integral of r^-(3n+1) along it
    assert steep.P == pytest.approx(2 * CONS * L * ((3 * N + 1) / N * Q / math.pi) ** N * (a**-e - b**-e) / (e * (b - a)), rel=5e-3)
    assert slow.rate_max.max() == pytest.approx((3 * N + 1) / N * Q / (math.pi * r**3), rel=0.1)          # in the outermost layer, a little less than at the wall


def test_flow_divides_by_the_law_of_the_melt(device):
    """Two branches of 40 and 80 mm: with a power law the flows are as 2^(1/n). Given in the wrong order and direction."""
    lines = [(path((80, 0, 50), (-40, 0, 50)), (ROUND, ROUND), 1, None), (path((0, 0, 0), (0, 0, 50)), (ROUND, ROUND), 1, None)]
    net = network_of(lines, power(device))
    for given in (dict(Q=Q), dict(P=2e7)):
        net.solve(**given)
        a, b = sorted(net.q[net.end_of[g]] for g in (0, 1))
        assert b / a == pytest.approx(2 ** (1 / N), rel=1e-4) and a + b == pytest.approx(net.q[0], rel=1e-9)
    assert sorted({c.given for c in net.channels}) == [0, 1] and len(net.channels) == 3


def test_empty_network_fills(device):
    lines = [(path((0, 0, 0), (0, 0, 50)), (ROUND, ROUND), 1, None), (path((-40, 0, 50), (80, 0, 50)), (ROUND, ROUND), 1, None)]
    net, t = network_of(lines, power(device), full=False), 0.0
    for _ in range(200):
        net.solve(Q=Q)
        if not net.front.any():
            break
        dt = net.limit()
        net.heat(dt), net.move(dt)
        t += dt
    assert t == pytest.approx(net.V.sum() / Q, rel=1e-9) and (net.f == 1).all()
    near, far = sorted(net.when[net.end_of[g]] for g in (0, 1))
    assert near < 0.8 * far and far == pytest.approx(t)


@pytest.mark.parametrize("bar", [True, False])
def test_cooling(device, bar):
    """Mean temperature of a round bar and of a wall whose surface is suddenly cold, against the series."""
    section = ROUND if bar else runner.Section(0, 1e-3, 1e-5)
    net = runner.Network([runner.Channel(path((0, 0, 0), (100, 0, 0)), (section, section), gate=0)], stuff(newtonian(device)), T_melt=500.0, T_wall=300.0, film=1e9, rho=1000.0)
    net.f[:], F = 1.0, 0.3
    for _ in range(200):
        net.heat(F * section.half**2 / 7.5e-8 / 200)
    x = jn_zeros(0, 20) if bar else (np.arange(20) + 0.5) * np.pi
    want = ((4 if bar else 2) / x**2 * np.exp(-(x**2) * F)).sum()
    assert ((net.w * net.T).sum(1) - 300) / 200 == pytest.approx(want, rel=0.015)


def test_melt_cools_on_its_way(device):
    """A Newtonian melt without heat of shearing in a round tube with a cold wall: the mean temperature at its end, from the first terms of the series of Graetz."""
    L, D, flow = 0.1, 5e-3, 2e-6
    net = runner.Network([runner.Channel(path((0, 0, 0), (1e3 * L, 0, 0)), (ROUND, ROUND), gate=0)], stuff(newtonian(device), k=3.0, solid=100.0), T_melt=500.0, T_wall=490.0, film=1e9, rho=1000.0, piece=0.6)
    net.f[:], net.open, net.at = 1.0, {0}, {0: (0.0, 0.0, 1e9)}
    net.law.a[:] = -10
    net._warm()
    for _ in range(300):
        net.solve(Q=flow), net.heat(0.02), net.move(0.02)
    x = 2 * L / D / (flow / (math.pi * D**2 / 4) * D / (3.0 / 2e6))
    lam, G = np.array([2.7043644, 6.679032, 10.67338, 14.67108, 18.66987]), np.array([0.74877, 0.54383, 0.46286, 0.41542, 0.38292])
    want = float((8 * G / lam**2 * np.exp(-(lam**2) * x)).sum())
    print(f"x+ {x:.3g}: {(net.outlet(0) - 490) / 10:.4f}, series {want:.4f}")
    assert (net.outlet(0) - 490) / 10 == pytest.approx(want, abs=0.03)


@pytest.mark.parametrize("lines, channel, word", [
    ([((0, 0, 0), (9, 0, 0), 1, None), ((0, 0, 0), (0, 9, 0), 1, None), ((9, 0, 0), (0, 9, 0), 1, None)], 2, "two ways"), ([((1, 0, 0), (9, 0, 0), 1, None)], None, "1 mm"), ([((0, 0, 0), (9, 0, 0), 1, None), ((9, 1, 0), (9, 9, 0), 1, None)], 1, "not connected"),
    ([((0, 0, 0), (9, 0, 0), 1, None), ((9, 0, 0), (9, 9, 0), 1, 500.0)], 1, "after a cold one"), ([((0, 0, 0), (9, 0, 0), 2, None), ((9, 0, 0), (9, 9, 0), 3, None)], 1, "same number")])
def test_networks_that_cannot_be(lines, channel, word):
    with pytest.raises(runner.Problem, match=word) as e:
        runner.tree([(path(a, b), (ROUND, ROUND), n, hot) for a, b, n, hot in lines], np.zeros(3))
    assert e.value.channel == channel


# ---------------------------------------------------------------- with a cavity

def plate(nx=40, ny=12, nz=4, land=2):
    part = np.ones((nx, ny, nz), bool)
    gate = np.zeros_like(part)
    gate[:land] = True
    return part, gate


def fill(device, l, lines=None, gates=None, part=None, flow=4e-6, **k):
    one, gate = plate()
    F = filling(one if part is None else part, gates or [gate], (False,) * 6, 5e-4, device, l, T_melt=500.0, T_wall=500.0)
    if lines:
        F.feed = Feed(F, runner.Network(with_gates(lines), stuff(F.law), T_melt=500.0, T_wall=500.0, film=1e4, rho=1000.0, **k))
    return F, F.run(flow)


@pytest.mark.parametrize("l", [newtonian, power])
def test_pressures_add_up(device, l):
    """Plastic of one temperature: pressure at the nozzle = that of the cavity + that of the runner, and the runner only delays."""
    line = [(path((0, 0, 0), (0, 0, 40)), (runner.round_(4e-3),) * 2, 1, None)]
    wide = [(path((0, 0, 0), (0, 0, 5)), (runner.round_(16e-3),) * 2, 1, None)]              # its own pressure drop hardly counts
    _, a = fill(device, l, wide)
    F, b = fill(device, l, line)
    alone, little = network_of(line, F.law), network_of(wide, F.law)
    alone.solve(Q=4e-6), little.solve(Q=4e-6)
    share = np.linspace(0.3, 0.95, 8)
    at = lambda r: np.interp(share, r.history["fraction"], r.history["p_gate"])
    assert little.P < 0.02 * alone.P and b.status == "ok" and at(b) - alone.P == pytest.approx(at(a) - little.P, abs=CLOSE * alone.P)
    held = fill(device, l)[1]                                       # without any runner; the melt then has its pressure already at the end of the gate
    assert (at(a) - little.P - at(held) > 0).all() and at(a) - little.P == pytest.approx(at(held), abs=1.5e-3 * np.polyfit(20e-3 * share, at(held), 1)[0])
    assert b.history["t"][-1] - F.feed.net.V.sum() / 4e-6 == pytest.approx(0.95 * 0.24e-6 / 4e-6, rel=5e-3) and np.abs(b.history["volume_error"]).max() < 1e-4


def test_branches_and_cavities(device):
    """Two cavities in one grid: on equal branches they fill alike, and of unequal branches the short one takes more, while both pressures at every gate agree."""
    part, gate = plate(20)
    both = np.concatenate([part, np.zeros((1, *part.shape[1:]), bool), part])
    a, b = np.zeros_like(both), np.zeros_like(both)
    a[:20], b[21:] = gate, gate
    thin = (runner.round_(3e-3),) * 2
    for left, right in ((30, 30), (30, 60)):
        F, r = fill(device, power, [(path((0, 0, 0), (0, 0, 20)), (ROUND, ROUND), 1, None), (path((0, 0, 20), (-left, 0, 20)), thin, 1, None), (path((0, 0, 20), (right, 0, 20)), thin, 1, None)], [a, b], both)
        net, when = F.feed.net, F.num.unpack(r.fill_time)
        assert r.status == "ok" and np.abs(r.history["volume_error"]).max() < 1e-4
        for g, (p, q, _) in net.at.items():
            assert abs(net.p[net.end_of[g]] - p) < 5 * CLOSE * net.P
        if left == right:
            assert np.nanmax(when[:20]) == pytest.approx(np.nanmax(when[21:]), rel=1e-3) and F.feed.volume[0] == pytest.approx(F.feed.volume[1], rel=1e-3)
        else:
            near = int(np.argmin([net.L[net.way(g)].sum() for g in (0, 1)]))
            ends = [np.nanmax(when[:20]), np.nanmax(when[21:])]
            assert ends[near] < 0.9 * ends[1 - near]


@pytest.mark.parametrize("material, melt, wall", [("ps_678e", 493.0, 318.0), ("hdpe_m80064", 473.0, 313.0)])
def test_packing_through_a_runner(device, material, melt, wall):
    """What enters at the nozzle is in the runner or in the cavity; a runner too wide to matter gives the cavity without one."""
    doc = load_yaml(material)
    eos, crystals, glass, (k, cp) = tait_from_yaml(doc), crystal.from_yaml(doc), solid_from_yaml(doc), thermal(doc, tait_from_yaml(doc).b5)
    rho, (part, gate), masses = 1 / float(eos.v(2e7, melt)), plate(24, 8, 4), []
    for wide in (None, runner.round_(12e-3), runner.round_(4e-3)):
        F = filling(part, [gate], (False,) * 6, 5e-4, device, lambda d: law.from_yaml(d, doc), T_melt=melt, T_wall=wall, k=k, rhocp=rho * float((cp[0] if crystals else cp)(melt)), cp=cp, h_wall=3000.0, crystals=crystals)
        if wide:
            F.feed = Feed(F, runner.Network(with_gates([(path((0, 0, 0), (0, 0, 15)), (wide, wide), 1, None)]), runner.plastic(F.law, eos, k, cp, crystals), T_melt=melt, T_wall=wall, film=3000.0, rho=rho))
        F.run(3e-6, stop_fraction=0.999)
        if wide:
            feed, net, entered, taken = F.feed, F.feed.net, [], []
            begin, end = net.start_packing, feed.end
            net.start_packing = lambda: (begin(), entered.append(net.mass.sum()))
            feed.end = lambda t: (end(t), entered.append(net.M[0] * feed.dt), taken.append(feed.rows[-1][4][0] * net.rho * feed.dt))
        P = Packing(F, eos, cp, glass=glass, thin=shape.across_wall(part, Spacing(5e-4, 5e-4, 5e-4)) if glass else None)
        r = P.run(lambda t: F.p_gate + (4e7 - F.p_gate) * min(1.0, t / 0.05), t_end=6.0, dt_max=0.2)
        assert r.status == "ok" and np.abs(r.history["mass_error"]).max() < 1e-6 and r.history["failed"].sum() == 0
        masses.append(r.history["mass"][-1])
        if wide:
            assert net.mass.sum() == pytest.approx(sum(entered) - sum(taken), rel=1e-9)
            assert 0.95 * rho < net.mass.sum() / net.V.sum() < 1.25 * rho                     # cold plastic is denser, and crystals more so
    print(material, masses)
    assert masses[1] == pytest.approx(masses[0], rel=2e-3) and masses[2] == pytest.approx(masses[0], rel=0.01)


def test_runner_as_channel_and_in_the_grid(device):
    """A cold runner of 5 mm with a narrow end, as a network and as cells: pressure at the nozzle and time."""
    doc, R = load_yaml("ps_678e"), 2.5
    eos, (k, cp) = tait_from_yaml(doc), thermal(doc, tait_from_yaml(doc).b5)
    rod = shape.revolve(np.array([(0, -22), (R, -22), (R, -2), (1, -2 + 1e-6), (1, 0.5), (0, 0.5)]) * mm)[:, :, [2, 0, 1]]
    block, seen = shape.box((0, -6 * mm, -1 * mm), (20 * mm, 6 * mm, 1 * mm)), {}
    for in_grid in (True, False):
        v = shape.voxelise(np.concatenate([rod, block]) if in_grid else block, 5e-4, {1: 0.0, 2: 0.0})
        gate = v.select(box=np.array([[-22, -3, -3], [-21, 3, 3]] if in_grid else [[0, -1, -1], [1, 1, 1]]) * mm) & v.part
        F = filling(v.part, [gate], v.g.sym, v.g[:3], device, lambda d: law.from_yaml(d, doc), T_melt=493.0, T_wall=318.0, k=k, rhocp=float(cp(493.0)) / float(eos.v(2e7, 493.0)), cp=cp, h_wall=3000.0)
        if not in_grid:
            c = [x._replace(count=1) for x in with_gates([(path((-22, 0, 0), (-2, 0, 0)), (ROUND, ROUND), 1, None), (path((-2, 0, 0), (0, 0, 0)), (runner.round_(2e-3),) * 2, 1, None)], (-22, 0, 0))]
            F.feed = Feed(F, runner.Network(c, runner.plastic(F.law, eos, k, cp), T_melt=493.0, T_wall=318.0, film=3000.0, rho=1 / float(eos.v(2e7, 493.0)), per=4), 4)
        h = F.run(2e-6).history
        empty = F.feed.net.V.sum() / 4 if F.feed else 0.0
        cells = (v.part.sum() - gate.sum()) * v.g.vol if in_grid else v.part.sum() * v.g.vol
        share = np.interp(0.95, h["fraction"], h["p_gate"])
        seen[in_grid] = share, h["t"][-1] * 2e-6 / (cells + empty)
    print("pressure with 95 %% filled, MPa: grid %.3f, network %.3f" % (seen[True][0] / 1e6, seen[False][0] / 1e6))
    assert seen[False][0] == pytest.approx(seen[True][0], rel=0.08) and seen[False][1] == pytest.approx(1, abs=0.01)


# ---------------------------------------------------------------- from a case file

@pytest.fixture(scope="module")
def mould(tmp_path_factory):
    """Plates of 24 x 8 x 2 mm: one, two next to each other, and one with a longer neighbour."""
    d = tmp_path_factory.mktemp("mould")
    a, b = shape.box((4 * mm, -4 * mm, 0), (28 * mm, 4 * mm, 2 * mm)), shape.box((-28 * mm, -4 * mm, 0), (-4 * mm, 4 * mm, 2 * mm))
    shape.write_stl(d / "one.stl", a), shape.write_stl(d / "two.stl", np.concatenate([a, b]))
    case = dict(stl="one.stl", cell_mm=[1.0, 1.0, 0.5], symmetry_mm={"y": 0.0}, gate={"box": [[4, -2, 0], [5, 2, 2]]}, material="ps_678e", melt_C=220, wall_C=45, h_wall=3000, fill_time_s=0.4, pack_MPa=[[0, 30], [6, 30], [6.1, 0]], eject_s=12,
                mould_compliance_um_per_MPa=0, numerics={"dt_max": 0.3}, output="results",
                runners={"nozzle_mm": [0, 0, 21], "cavities": 2, "channels": [{"path_mm": [[0, 0, 21], [0, 0, 1]], "diameter_mm": [3, 4]}, {"path_mm": [[0, 0, 1], [4, 0, 1]], "width_mm": 4, "height_mm": 1.5, "count": 2}]})

    def write(name, **change):
        (d / f"{name}.yaml").write_text(yaml.safe_dump(case | {"name": name} | change))
        return d / f"{name}.yaml"
    return d, case, write


@pytest.fixture(scope="module")
def one(mould):
    out = run(mould[2]("one"), threads=2, log=quiet)
    return mould[0] / "results/one.json", out


def test_one_cavity_for_two(mould, one):
    """Two equal cavities, one of them modelled, or both of them in the STL with a gate each; also the parts are freed one by one."""
    _, case, write = mould
    channels = case["runners"]["channels"]
    a, b = one[1], run(write("two", stl="two.stl", gate=None, gates=[{"box": [[4, -2, 0], [5, 2, 2]]}, {"box": [[-5, -2, 0], [-4, 2, 2]]}],
                             runners={"nozzle_mm": [0, 0, 21], "channels": [channels[0], channels[1] | {"count": 1}, channels[1] | {"count": 1, "path_mm": [[0, 0, 1], [-4, 0, 1]]}]}), threads=2, log=quiet)
    for k in ("fill_time_s", "injection_pressure_max_MPa", "gate_frozen_s", "mean_linear_shrinkage_percent"):
        assert b[k] == pytest.approx(a[k], rel=0.01), k
    assert b["residual_stress_mises_mean_MPa"] == pytest.approx(a["residual_stress_mises_mean_MPa"], rel=0.005)         # the highest one sits in the cells next to the gate that set last, and changes by up to 10 % with the smallest differences
    assert b["part_mass_g"] == pytest.approx(2 * a["part_mass_g"], rel=1e-3) and b["warpage_max_um"] == pytest.approx(a["warpage_max_um"], rel=0.05)
    assert b["runners"]["mass_g"] == pytest.approx(a["runners"]["mass_g"], rel=1e-3) and b["runners"]["share_of_the_shot"] == pytest.approx(a["runners"]["share_of_the_shot"], rel=1e-3)
    (x, y), (g, h) = b["cavities"], b["gates"]
    assert x["full_s"] == pytest.approx(y["full_s"], rel=1e-3) and x["mass_g"] == pytest.approx(y["mass_g"], rel=1e-3) and "cavities" not in a
    assert b["cavities_full_apart_s"] <= 1e-3 * b["fill_time_s"] and "cavities_full_apart_s" not in a
    for k in ("runners", "gates", "channels", "cavities"):                         # every number in them can be a goal, and has a unit
        (x, *_) = [b[k]] if k == "runners" else b[k]
        assert set(schema.INSIDE[k]) == {n for n, v in x.items() if isinstance(v, (int, float)) or v is None} - {"channel", "cavities"}, k
    assert g["share_of_the_plastic"] == pytest.approx(0.5, abs=1e-3) and h["pressure_MPa"] == pytest.approx(g["pressure_MPa"], rel=0.02)


def test_balance(mould, capfd):
    """Two equal cavities, each at a channel of its own: they are full at the same time when both channels are equally wide, and the search must find that."""
    _, case, write = mould
    sprue, arm = case["runners"]["channels"][0], lambda s, w: {"path_mm": [[0, 0, 1], [4 * s, 0, 1]], "width_mm": w, "height_mm": 1.5}
    path = write("pair", stl="two.stl", gate=None, gates=[{"box": [[4, -2, 0], [5, 2, 2]]}, {"box": [[-5, -2, 0], [-4, 2, 2]]}], runners={"nozzle_mm": [0, 0, 21], "channels": [sprue, arm(1, 5), arm(-1, 3)]})
    small = ["--jobs", "2", "--threads", "2", "--device", "cpu", "--json"]
    assert main(["optimise", str(path), "--between", "runners.channels[1].width_mm=[2, 5]", "--goal", "cavities_full_apart_s", "--require", "channels[1].pressure_drop_MPa<=50", "--runs", "9", *small]) == 0
    said = json.loads(capfd.readouterr().out)
    best = said["best"]
    # between 2.8 and 3.2 mm the cavities are full within the same time step
    widths = {r["change"]["runners.channels[1].width_mm"]: r["cavities_full_apart_s"] for r in said["rows"]}
    assert best["change"]["runners.channels[1].width_mm"] == pytest.approx(3, abs=0.25) and best["cavities_full_apart_s"] < 0.1 * max(widths.values())
    assert said["units"]["runners.mass_g"] == "g" and said["units"]["channels[1].pressure_drop_MPa"] == "MPa" and best["runners.mass_g"] > 0
    far = max(said["rows"], key=lambda r: r["cavities_full_apart_s"])
    assert any("optimise" in x for x in far["remarks"]) and not any("optimise" in x for x in best["remarks"] + said["remarks_on_all"])
    assert main(["compare", best["result"], far["result"], "--json"]) == 0
    got = json.loads(capfd.readouterr().out)["results"]
    (a, b), drop = (r["change"]["runners.channels[1].width_mm"] for r in (best, far)), got["channels[1].pressure_drop_MPa"]
    assert got["cavities_full_apart_s"]["change"] == pytest.approx(far["cavities_full_apart_s"] - best["cavities_full_apart_s"], rel=0.01) and drop["unit"] == "MPa"
    assert (drop["change"] > 0) == (b < a) and abs(drop["change_percent"]) > 20 and "cavities[0].full_s" in got                       # the narrower one takes more pressure
    for goal, word in (("gates[2].frozen_s", "has 2 gates"), ("channels.solid_after_s", "no result"), ("runners.mass", "no result")):                 # before anything runs
        assert main(["study", str(path), "--vary", "melt_C=[230]", "--best", goal, *small]) == 2 and word in capfd.readouterr().out


def test_what_a_plane_of_symmetry_hides(mould):
    """Two gates at the sides of a plate, both modelled or one of them behind the plane of symmetry."""
    _, _, write = mould
    trunk, away = {"path_mm": [[-10, 0, 1], [-4, 0, 1]], "diameter_mm": 4}, lambda s: {"path_mm": [[-4, 0, 1], [4, 3 * s, 1]], "diameter_mm": 2.5}
    gate, got = lambda s: {"box": [[4, min(2 * s, 4 * s), 0], [5, max(2 * s, 4 * s), 2]]}, []
    for name, sides in (("half", (1,)), ("whole", (1, -1))):
        change = dict(symmetry_mm={"y": 0.0} if name == "half" else {}, gate=None, gates=[gate(s) for s in sides], runners={"nozzle_mm": [-10, 0, 1], "channels": [trunk, *map(away, sides)]})
        got.append(run(write(name, **change), threads=2, warp=False, log=quiet))
    a, b = got
    assert a["part_mass_g"] == pytest.approx(b["part_mass_g"], rel=1e-3) and a["runners"]["volume_cm3"] == pytest.approx(b["runners"]["volume_cm3"], rel=1e-3)
    for k in ("fill_time_s", "injection_pressure_max_MPa", "gate_frozen_s"):
        assert a[k] == pytest.approx(b[k], rel=0.01), k
    assert a["gates"][0]["share_of_the_plastic"] == 1 and b["gates"][0]["share_of_the_plastic"] == pytest.approx(0.5, abs=5e-3)


def test_what_a_run_says_of_its_runners(mould, one, capfd):
    path, out = one
    r, (g,), (sprue, last) = out["runners"], out["gates"], out["channels"]
    assert r["cavities"] == 2 and 0 < r["share_of_the_shot"] < 1 and r["share_of_the_shot"] == pytest.approx(r["mass_g"] / (r["mass_g"] + 2 * out["shot_mass_g"]), rel=0.01)
    assert r["nozzle_MPa"] == pytest.approx(g["pressure_MPa"] + sprue["pressure_drop_MPa"] + last["pressure_drop_MPa"], rel=0.02)
    assert out["fill_time_s"] == pytest.approx(0.4 * (1 + r["volume_cm3"] / (2 * 0.384)), rel=0.02) and g["reached_s"] == pytest.approx(0.4 * r["volume_cm3"] / (2 * 0.384), rel=0.02)
    assert out["gate_frozen_s"] == g["frozen_s"] and last["solid_after_s"] >= g["frozen_s"] * 0.99
    assert not set(json.loads(path.read_text())) - set(schema.RESULTS)
    h = json.loads(path.read_text())["history"]
    assert len(h["runner_pieces"]["channel"]) == len(h["runner_pieces"]["from_mm"]) and h["runner_pieces"]["from_mm"][0] == [0, 0, 21] and h["runner_pieces"]["to_mm"][-1] == [4, 0, 1]
    lines = meshio.read(path.with_name("one_runners.vtu"))
    assert lines.cells[0].type == "line" and len(lines.cells[0].data) == len(h["runner_pieces"]["channel"]) and "pressure_MPa" in lines.cell_data
    R = query.Result(path)
    have = R.history()["histories"]
    assert {"nozzle_pressure_MPa", "gate_pressure_MPa", "gate_flow_cm3_s", "gate_melt_C", "flow_cm3_s"} <= set(have)
    assert R.history("nozzle_pressure_MPa")["max"] > R.history("gate_pressure_MPa")["max"] and R.history("flow_cm3_s")["max"] == pytest.approx(2 * 0.384 / 0.4, rel=0.01)
    page = path.with_suffix(".html").read_text()
    data = json.loads(page.split('id="data">')[1].split("</script>")[0])
    assert [t[0] for t in data["tables"]] == ["Gates", "Channels of the runners"] and len(data["runners"]["from"]) == len(data["runners"]["filled"]) and "Pressure at the nozzle" in [c["title"] for c in data["curves"]["charts"]]
    assert main(["query", str(path), "--history", "gate_pressure_MPa", "--json"]) == 0 and json.loads(capfd.readouterr().out)["ok"]


def test_estimates_before_a_run(mould, one):
    """Volumes are exact; the pressure is that without a cold layer; and the time until a bar is solid agrees with the network that only cools."""
    path, case, write = mould
    s, out = check(write("one")), one[1]
    r = s["runners"]
    assert r["volume_cm3"] == pytest.approx(out["runners"]["volume_cm3"], rel=1e-3) and s["fills_in_about_s"] == pytest.approx(out["fill_time_s"], rel=0.02) and s["flow_cm3_s"] == pytest.approx(2 * 0.384 / 0.4, rel=1e-3)
    assert 0.5 < r["pressure_without_cold_layer_MPa"] / (out["runners"]["nozzle_MPa"] - out["gates"][0]["pressure_MPa"]) < 1.1
    doc = load_yaml("ps_678e")
    c = load_case(write("one"))
    channels, eos, (k, cp) = network(c, mesh(c)[0]), tait_from_yaml(doc), thermal(doc, tait_from_yaml(doc).b5)
    from moldsolve.core.device import Device
    net = runner.Network(channels, runner.plastic(law.from_yaml(Device("cpu", 1), doc), eos, k, cp), T_melt=493.15, T_wall=318.15, film=3000.0, rho=1000.0)
    net.f[:], t = 1.0, 0.0
    while not net.solid[net.of == 0].all():
        net.heat(0.05), net._warm()
        t += 0.05
    print("bar of 4 mm: estimate", r["channels"][0]["solid_after_about_s"], "network", t)
    assert r["channels"][0]["solid_after_about_s"] == pytest.approx(t, rel=0.15)


def test_valves_hot_runners_and_two_steps(mould):
    """A hot runner is full from the start and no waste; a valve that opens later lets the melt in later; the elastic step afterwards gives what the whole run gives."""
    _, case, write = mould
    channels = [dict(x) for x in case["runners"]["channels"]]
    channels[0]["heated_C"] = 225
    both = [channels[0], channels[1] | {"count": 1}, channels[1] | {"count": 1, "path_mm": [[0, 0, 1], [-4, 0, 1]]}]
    p = write("hot", stl="two.stl", gate=None, gates=[{"box": [[4, -2, 0], [5, 2, 2]]}, {"box": [[-5, -2, 0], [-4, 2, 2]], "opens_s": 0.19}], runners={"nozzle_mm": [0, 0, 21], "channels": both})
    a = run(p, threads=2, warp=False, log=quiet)
    assert a["runners"]["volume_cm3"] == pytest.approx(2 * 4 * 1.5 * 4e-3, rel=1e-3) and a["channels"][0]["solid_after_s"] is None and a["runners"]["solid_after_s"] is not None
    assert a["gates"][0]["reached_s"] < 0.05 and 0.19 <= a["gates"][1]["reached_s"] < 0.24 and a["cavities"][0]["full_s"] > a["cavities"][1]["full_s"] + 0.02 and a["cavities"][0]["from_mm"][0] == -28
    b = finish(p, threads=2, log=quiet)
    assert b["warpage_max_um"] > 0 and b["gates"] == json.loads(json.dumps(a["gates"])) and any(f.endswith("_runners.vtu") for f in b["files"])


@pytest.mark.parametrize("limit, arrives", [(0.5, False), (3.0, True)])
def test_short_shot(mould, limit, arrives):
    """The pressure of the machine does not suffice: the melt stops in the runner, or in the cavity."""
    out = run(mould[2]("short", pressure_limit_MPa=limit, fill_time_s=2.0, wall_C=30), threads=2, log=quiet)
    print(limit, out["status"], out["filled"], out["gates"], out["remarks"])
    assert out["status"] == "short shot" and (out["filled"] > 0.02) == arrives and (out["gates"][0]["reached_s"] is not None) == arrives and out["injection_pressure_max_MPa"] == pytest.approx(limit, rel=0.01)
    assert any("short shot" in x for x in out["remarks"])


@pytest.mark.parametrize("change, at, word", [
    ({"cavities": 3}, "runners.channels[1].count", "3 equal cavities"), ({"channels": []}, "runners.channels", ""), ({"nozzle_mm": [0, 0, 30]}, "runners", "no channel begins at the nozzle"),
    ({"channels": [{"path_mm": [[0, 0, 21], [0, 0, 1]], "diameter_mm": 3, "width_mm": 3}]}, "runners.channels[0]", "either diameter_mm"), ({"channels": [{"path_mm": [[0, 0, 21], [4, 0, 1]], "diameter_mm": 3, "heated_C": 60, "count": 2}]}, "runners.channels[0].heated_C", "100 C"),
    ({"cavities": 1, "channels": [{"path_mm": [[0, 0, 21], [0, 0, 1]], "diameter_mm": 3}, {"path_mm": [[0, 0, 1], [4, 0, 1]], "diameter_mm": 3}, {"path_mm": [[0, 0, 1], [0, 5, 1]], "diameter_mm": 3}]}, "runners.channels", "2 places"),
    ({"cavities": 1, "channels": [{"path_mm": [[0, 0, 21], [0, 0, 1]], "diameter_mm": 3}]}, "runners.channels[0]", "away from the nearest gate"),
    ({"cavities": 1, "channels": [{"path_mm": [[0, 0, 21], [0, -3, 1], [4, 0, 1]], "diameter_mm": 3}]}, "runners.channels[0]", "behind the plane of symmetry")])
def test_what_is_wrong_with_runners(mould, change, at, word):
    with pytest.raises(schema.CaseError) as e:
        check(mould[2]("wrong", runners=mould[1]["runners"] | change))
    assert [p["at"] for p in e.value.problems][:1] == [at] and word in e.value.problems[0]["problem"], e.value.problems


def test_runner_in_a_cooled_mould(mould):
    """Without a wall temperature of its own the runner meets the steel that the cooling channels leave there."""
    _, case, write = mould
    cooling = dict(block_mm=[[-20, 0, -20], [44, 24, 32]], steel="steel_stavax", open_s=5, largest_cell_mm=4, channels=[dict(along="y", at_mm=[[10, -10], [26, -10], [10, 14], [26, 14]], diameter_mm=8, coolant_C=45, h_film=1e4)])
    p = write("cooled", wall_C=None, cooling=cooling)
    said = []
    out = run(p, threads=2, warp=False, log=lambda *a: said.append(" ".join(map(str, a))))
    assert any("runners: the mould around them" in x for x in out["remarks"]) and out["status"] == "ok"
    from moldsolve.case import _runner_wall, mould as steel
    from moldsolve.core.device import Device
    c = load_case(p)
    v = mesh(c)[0]
    m, cycle, *_ = steel(c, v, load_yaml(c["material"]), tait_from_yaml(load_yaml(c["material"])), quiet, Device("cpu", 2))
    T = _runner_wall(c, network(c, v), m, cycle)[0] - 273.15
    print("steel around the channels", T)
    assert (T > 45).all() and (T < 70).all()
