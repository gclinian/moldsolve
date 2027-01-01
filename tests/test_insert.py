"""Metal inserts: heat against a fine one-dimensional calculation, and the balance of heat."""
import numpy as np
import pytest
from scipy.linalg import solve_banded
from test_core import FILM, H, K, MELT, RC, WALL, filling

from moldsolve.core.heat import Conduction
from moldsolve.core.stokes import FULL, PART
from moldsolve.insert import Inserts


def two_layers(cells, sizes, k, rc, T0, h, T_wall, times, n_steps):
    """Cold wall | plastic | metal | cold wall, with a contact h between each of them. Temperatures of both layers on a fine grid, at the given times."""
    d = np.concatenate([np.full(c, s / c) for c, s in zip(cells, sizes)])
    k, C = np.repeat(k, cells), np.repeat(rc, cells) * d
    T = np.repeat(np.array(T0, float), cells)
    R = 0.5 * (d[1:] / k[1:] + d[:-1] / k[:-1])
    R[cells[0] - 1] += 1 / h
    G, ends = 1 / R, np.array([1 / (1 / h + 0.5 * d[0] / k[0]), 1 / (1 / h + 0.5 * d[-1] / k[-1])])
    out, t = [], 0.0
    for until in times:
        dt = (until - t) / n_steps
        full = C / dt + np.r_[ends[0], G] + np.r_[G, ends[1]]
        M = np.stack([np.r_[0, -G], full, np.r_[-G, 0]])
        for _ in range(n_steps):
            b = C / dt * T
            b[0] += ends[0] * T_wall
            b[-1] += ends[1] * T_wall
            T = solve_banded((1, 1), M, b)
        t = until
        out.append(T.copy())
    return out


def test_plastic_between_steel_and_a_brass_insert(device):
    nz, ni = 16, 6
    k, rc, cold = 120.0, 8500 * 380.0, 296.0
    part = np.zeros((2, 2, nz + ni), bool)
    part[..., :nz] = True
    h, sym = (H / nz,) * 3, (True,) * 4 + (False, False)
    F = filling(part, [part & False], sym, h, device)
    F.inserts = Inserts(~part, F.num, h, sym, k=[k], rhocp=[rc], T0=[cold], h_mould=FILM)
    F.flow.state.assign(np.where(F.num.kind == 1, PART | FULL, 0).astype(np.uint8))
    c = Conduction(F.flow, F.wall, F.gain, F.rc, F.T, F.src, PART)
    times, t = (0.2, 1.0, 5.0), 0.0
    fine = two_layers((400, 200), (H, ni * h[2]), (K, k), (RC, rc), (MELT, cold), FILM, WALL, times, 2000)
    for until, want in zip(times, fine):
        dt = (until - t) / 100
        for _ in range(100):
            F.set_wall(t)
            F.update()
            c.step(dt, RC)
            F.warm_inserts(dt)
        t = until
        T = F.num.unpack(F.T.numpy())[0, 0, :nz]
        mine, theirs = want[:400].reshape(nz, -1).mean(1), want[400:].mean()
        print(f"{t} s: plastic {np.abs(T - mine).max() / (MELT - WALL):.1%} off, insert {F.inserts.T.mean():.2f} K, fine {theirs:.2f} K")
        assert np.abs(T - mine).max() < 0.02 * (MELT - WALL) and abs(F.inserts.T.mean() - theirs) < 0.02 * (want.max() - cold)
    I = F.inserts
    assert I.content(cold) == pytest.approx(I.heat_in - I.heat_out, rel=1e-4)
    lost = RC * F.flow.vol * float((MELT - F.T.numpy()[F.num.kind == 1]).sum())
    steel = lost - I.heat_in
    assert 0 < I.heat_in < steel                                            # the insert gets warm, the steel does not


def two_plates(t1, t2, E1, nu1, E2, nu2, e1, e2):
    """Curvature of two plates bonded to each other, with free strains e1 (below) and e2 (above); positive when the edges go up, towards the one that shrinks more. Timoshenko, both directions alike."""
    m, n = t1 / t2, (E1 / (1 - nu1)) / (E2 / (1 - nu2))
    return 6 * (e1 - e2) * (1 + m) ** 2 / ((t1 + t2) * (3 * (1 + m) ** 2 + (1 + m * n) * (m**2 + 1 / (m * n))))


@pytest.mark.parametrize("fibres", (False, True))
def test_plastic_on_a_metal_plate_bends_as_theory_says(device, fibres):
    """A quarter of a plate, 24 x 24 mm: 2 mm of metal below 2 mm of plastic that shrinks more. In the second case the plastic has fibres that are like the plastic itself."""
    from moldsolve.composite import Composite
    from moldsolve.insert import Metal
    from moldsolve.materials import find, load_yaml
    from moldsolve.pvt import tait_from_yaml
    from moldsolve.grid import Spacing
    from moldsolve.results import PackResult
    from moldsolve.viscoelastic import solid_from_yaml
    from moldsolve.warpage import release, release_with_fibres, voxel_mesh
    doc = load_yaml(find("ps_678e"))
    eos, glass, room, mm = tait_from_yaml(doc), solid_from_yaml(doc), 296.0, 1e-3
    g = Spacing(1 * mm, 1 * mm, 0.25 * mm, (True, False, True, False, False, False))
    part = np.zeros((12, 12, 16), bool)
    part[:, :, 8:] = True
    K, G = 1 / float(eos.compressibility(0.0, room)), sum(glass.G)
    E, nu = 9 * K * G / (3 * K + G), (3 * K - 2 * G) / (2 * (3 * K + G))
    shrink, e_metal = -0.005, -0.0008
    packed = PackResult(np.full(part.shape, 320.0), np.zeros(part.shape), np.where(part, g.vol / float(eos.v(0.0, room)) * (1 + shrink) ** 3, 0.0), np.where(part, 0.0, np.nan), None,
                        void=np.zeros(part.shape), stress=np.zeros((*part.shape, 3, 3)))
    metal = Metal(~part, np.where(part, 0, 20e9), np.where(part, 0, 0.3), np.where(part, 0, e_metal))
    if fibres:                                                      # as stiff as the plastic, and shrinking as much
        mix = Composite(E=E, nu=nu, E_fibre=1.001 * E, nu_fibre=nu, alpha_fibre=shrink / (room - float(eos.T_solid(0.0))), share=0.2, aspect=20.0)
        ways = np.broadcast_to([0.6, 0.3, 0.1, 0.0, 0.0, 0.0], (*part.shape, 6))
        go = lambda **k: release_with_fibres(part, g, packed, eos, mix, ways, room, device=device, **k)
    else:
        go = lambda **k: release(part, g, packed, eos, glass, room, device=device, **k)
    w = go(metal=metal)
    nodes, cells, _ = voxel_mesh(part, g)
    assert np.allclose(w.nodes, nodes) and (w.cells == cells).all() and len(w.stress) == part.sum()
    top = np.isclose(nodes[:, 2], 4 * mm)
    r2, z = (nodes[top, :2] ** 2).sum(1), w.displacement[top, 2]
    inner = r2 < (9 * mm) ** 2                                      # the edge bends a little differently
    bend = 2 * np.polyfit(r2[inner], z[inner], 1)[0]
    want = two_plates(2 * mm, 2 * mm, 20e9, 0.3, E, nu, e_metal, shrink)
    print(f"curvature {bend:.4f} 1/m, theory {want:.4f}")
    assert bend == pytest.approx(want, rel=0.03)
    alone = go()
    assert np.abs(alone.stress).max() < 1e-3 * np.abs(w.stress).max()
