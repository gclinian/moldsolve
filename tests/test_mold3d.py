"""Mould cooling against exact solutions, with the Warp core and with the JAX reference."""
import math
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from moldsolve.reference import mold3d
from moldsolve.core import mould as warp_mould
from moldsolve.reference.fill3d import fill
from moldsolve.grid import Spacing
from moldsolve.mould import PART, Channel, build, graded, merge, pipe_film
from moldsolve.reference.pack3d import pack
from moldsolve.pvt import Linear
from moldsolve.rheology import newtonian

STEEL = dict(k=20.0, rhocp=7750.0 * 460.0)
MELT = dict(k_part=0.1625, rhocp_part=1.823e6)


@pytest.fixture(params=["warp", "jax"])
def solver(request, device):
    if request.param == "jax":
        return SimpleNamespace(steady=mold3d.steady, run_cycles=mold3d.run_cycles)
    return SimpleNamespace(steady=lambda *a, **k: warp_mould.steady(*a, device=device, **k), run_cycles=lambda *a, **k: warp_mould.run_cycles(*a, device=device, **k))


def slab(n=8, half=0.001, depth=0.03, h=5000.0, **kw):
    """Half a plate (symmetry plane on top) on a steel block that is cooled from below."""
    g = Spacing(1e-3, 1e-3, half / n, (True, True, True, True, False, True))
    part = np.ones((1, 1, n), bool)
    return build(part, g, (0.0, 0.0, 0.0), (0, 1e-3, 0, 1e-3, -depth, half), h_air=(0, 0, 0, 0, h, 0), T_air=350.0, **STEEL, **kw)


def channel_flow(solver, D, depth, h, d, n, nz, width, bottom, sym):
    """Heat flow (W/m) from channels at 400 K to an isothermal surface at 300 K, `depth` above them."""
    m = build(np.zeros((n, 1, nz), bool), Spacing(d, 1e-3, d, (True, sym, True, True, False, False)), (0, 0, -nz * d), (0, width, 0, 1e-3, -bottom, 0),
              [Channel(1, (0.0, -depth), D, h, 400.0)], h_air=(0, 0, 0, 0, 0, 1e9), T_air=300.0, ratio=1.15, **STEEL)
    T, it = solver.steady(m)
    return 2 * (STEEL["k"] * (T[:, 0, -1] - 300.0) / (d / 2) * np.diff(m.edges[0])).sum(), it


def test_single_channel(solver):
    """One channel in a half-space: S = 2 pi / arccosh(2z / D) is exact, also for a thick channel close to the surface. Tests the stretched grid too."""
    D, z = 0.006, 0.005
    exact = 100 * STEEL["k"] * 2 * math.pi / math.acosh(2 * z / D)
    q, its = zip(*(channel_flow(solver, D, z, 1e9, 0.009 / n, n, n, 0.3, 0.3, False) for n in (45, 90)))
    err = [a / exact - 1 for a in q]
    print("error with 30 and 60 cells per diameter:", *(f"{e:+.2%}" for e in err), "iterations", its)
    assert abs(err[1]) < 0.01 and its[1] < 60


@pytest.mark.parametrize("h", [1e9, 2e4])
def test_row_of_channels(solver, h):
    """A row, with a film: S = 2 pi / ln[(2w / pi D) sinh(2 pi z / w)]. The formula takes the channel for a line source. Its own error is
    6.8 % at D/w = 1/3 and 1.6 % at 1/6, so a thin channel is used here."""
    w, D, depth, d = 0.018, 0.0015, 0.012, 7.5e-5
    S = 2 * math.pi / math.log(2 * w / (math.pi * D) * math.sinh(2 * math.pi * depth / w))
    exact = 100.0 / (1 / (STEEL["k"] * S) + 1 / (h * math.pi * D))
    q, it = channel_flow(solver, D, depth, h, d, 120, 400, w / 2, 0.036, True)
    print(f"h={h:g}: {q:.1f} W/m, formula {exact:.1f}, difference {q / exact - 1:+.2%}, {it} iterations")
    assert abs(q / exact - 1) < 0.01


def test_contact_temperature(solver):
    """Two half-spaces brought together: the interface goes at once to the mean weighted with the effusivities, and stays there."""
    m = slab(n=100, half=0.002, depth=0.05, h=0.0, ratio=1.1)
    m.k, m.rhocp = STEEL["k"], STEEL["rhocp"]
    c = solver.run_cycles(m, T_part=520.0, h_contact=1e9, t_closed=0.5, t_open=0.01, dt0=1e-4, growth=1.05, dt_max=5e-3, max_cycles=1, tol=1e9,
                   T_start=np.full(m.kind.shape, 350.0), **MELT)
    e1, e2 = math.sqrt(MELT["k_part"] * MELT["rhocp_part"]), math.sqrt(STEEL["k"] * STEEL["rhocp"])
    exact = (e1 * 520 + e2 * 350) / (e1 + e2)
    got = np.array([float(c.wall_at(t)[0, 0, 0]) for t in (0.1, 0.2, 0.4)])
    print("steel surface", got, "exact", exact)
    assert np.allclose(got - 350, exact - 350, rtol=0.02)


def test_periodic_slab(solver):
    """In the periodic state the heat of the part leaves through the cooled face, and the mean temperature profile is the steady one."""
    m = slab()
    c = solver.run_cycles(m, T_part=520.0, h_contact=1e4, t_closed=10.0, t_open=5.0, tol=0.01, **MELT)
    lost = MELT["rhocp_part"] * m.volume[m.kind == PART].sum() * (520.0 - c.T_part.mean())
    flux = c.heat_in / 15.0 / 1e-6
    dz = np.diff(m.edges[2])[m.core[2].start - 1]
    exact = 350.0 + flux * (0.03 / STEEL["k"] + 1 / 5000.0)
    top = c.T_mean[0, 0, m.core[2].start - 1] + flux * dz / 2 / STEEL["k"]
    print(f"heat in {c.heat_in:.5f} J, out {c.heat_out:.5f}, lost by the part {lost:.5f}; mean surface {top:.3f} K, exact {exact:.3f}; {len(c.drift)} cycles")
    assert c.heat_in == pytest.approx(lost, rel=1e-3) and c.heat_out == pytest.approx(c.heat_in, rel=2e-3)
    assert top - 350 == pytest.approx(exact - 350, rel=2e-3)
    assert len(c.drift) <= 6


def test_acceleration_gives_the_same_state(solver):
    kw = dict(T_part=520.0, h_contact=1e4, t_closed=10.0, t_open=5.0, dt_max=1.0, **MELT)
    a = solver.run_cycles(slab(), tol=0.005, **kw)
    b = solver.run_cycles(slab(), tol=0.005, accelerate=False, max_cycles=300, **kw)
    diff = np.nanmax(np.abs(a.T_start - b.T_start))
    print(f"accelerated {len(a.drift)} cycles, plain {len(b.drift)} cycles, largest difference {diff:.3f} K")
    assert diff < 0.1 and len(a.drift) < len(b.drift) / 3


def test_wall_temperature_field_in_fill_and_pack():
    """A constant field and a constant function of time must reproduce the plain value; a hotter half of the wall must show up in the part."""
    g = Spacing(1e-3, 1e-3, 2.5e-4, (False, False, True, True, False, True))
    cav = jnp.ones((12, 1, 4), bool)
    gate = jnp.zeros_like(cav).at[0].set(True)
    kw = dict(T_melt=520.0, k=0.1625)
    half = np.where(np.arange(12)[:, None, None] < 6, 350.0, 370.0) * np.ones(cav.shape)
    eta, eos, hold, runs = newtonian(1e3), Linear(1e-3, 1e-9, 5e-4, 500.0), lambda t: 1e6, []
    for wall in (350.0, np.full(cav.shape, 350.0), lambda t: np.full(cav.shape, 350.0), half):
        f = fill(cav, gate, 1e-8, g, eta, T_wall=wall, rhocp=1.823e6, stop_fraction=0.999, **kw)
        r = pack(cav, gate, f.f, f.T, f.p, g, eta, eos, hold, T_wall=wall, cp=1555.0, t_end=3.0, dt_max=0.2, **kw)
        runs.append((f.T, r.T))
    for f, r in runs[1:3]:
        assert np.allclose(f, runs[0][0], atol=1e-9) and np.allclose(r, runs[0][1], atol=1e-9)
    in_fill, in_pack = runs[3][0] - runs[0][0], runs[3][1] - runs[0][1]
    print("change by a wall 20 K hotter on the right: filling", in_fill[:, 0, 0].round(1), "packing", in_pack[:, 0, 0].round(1))
    assert abs(in_fill[:4]).max() < 0.1 and in_fill[6:10, 0, 0].min() > 1.0     # the melt flows to the right, so the left cannot know
    assert in_pack[8:].min() > 5.0                                              # in packing it can: a hotter right side shrinks less and draws less melt


def test_pipe_film_and_grid():
    h = pipe_film(5e-3 / 60, 0.006, k=0.670, nu=0.355e-3 / 971.8, Pr=2.22)
    Re = 4 * 5e-3 / 60 / (math.pi * 0.006 * 0.355e-3 / 971.8)
    colburn = 0.023 * Re**0.8 * 2.22**0.4 * 0.670 / 0.006                          # an independent, cruder correlation
    print(f"Re {Re:.0f}, h {h:.0f} W/m2K, Dittus-Boelter {colburn:.0f}")
    assert h == pytest.approx(colburn, rel=0.15)
    with pytest.raises(ValueError):
        pipe_film(1e-7, 0.006, k=0.670, nu=3.65e-7, Pr=2.22)
    e = graded(np.arange(5) * 0.1, -2.0, 3.0, ratio=1.2)
    d = np.diff(e)
    assert e[0] == pytest.approx(-2.0) and e[-1] == pytest.approx(3.0) and (d > 0).all() and max(d[1:] / d[:-1]) < 1.21


def block_with(channel, d=0.5e-3):
    """A cavity 12 x 12 x 2 mm in a block 24 x 24 x 20 mm of cells of at most d."""
    return build(np.ones((24, 24, 4), bool), Spacing(0.5e-3, 0.5e-3, 0.5e-3, (False,) * 6), (6e-3, 6e-3, 14e-3), (0, 24e-3, 0, 24e-3, 0, 20e-3), [channel], largest=d, h_air=10.0, **STEEL)


def test_the_same_channel_in_three_ways():
    """Straight through the block along x, along a path, and as a closed surface that stands out of the block: the same cells, and the same wall after the correction for the staircase."""
    from moldsolve.shape import revolve
    D, y, z = 6e-3, 12e-3, 6e-3
    tube = revolve([(0, -5e-3), (D / 2, -5e-3), (D / 2, 30e-3), (0, 30e-3)], 180)[..., [2, 0, 1]] + [0, y, z]
    straight = block_with(Channel(0, (y, z), D, 1e4, 300.0))
    path = block_with(Channel(None, None, D, 1e4, 300.0, path=np.array([[-5e-3, y, z], [10e-3, y, z], [30e-3, y, z]])))
    surface = block_with(Channel(None, None, None, 1e4, 300.0, surface=tube))
    assert (path.kind == straight.kind).all() and ((surface.kind == 2) != (straight.kind == 2)).sum() <= 0.03 * (straight.kind == 2).sum()
    assert path.film[0] == pytest.approx(straight.film[0], rel=2e-3) and surface.film[0] == pytest.approx(straight.film[0], rel=0.02)


def test_channel_with_bends(device):
    """A U below the cavity. Its wall has the area of its three pieces (less where they run into each other), and it takes up what a hot part gives off."""
    D, path = 4e-3, 1e-3 * np.array([[-1, 6, 7], [18, 6, 7], [18, 18, 7], [-1, 18, 7]])
    m = block_with(Channel(None, None, D, 2e4, 300.0, path=path))
    from moldsolve.mould import _free_channel, _stairs
    cells = m.kind == 2
    _, area = _free_channel(m.channels[0], m.edges, [0.5 * (e[1:] + e[:-1]) for e in m.edges])
    length = 18 + 12 + 18                                           # mm in the block; each corner takes away D/2 from both pieces on its inner side and nothing on the outer one
    assert 0.85 * math.pi * D * length * 1e-3 < area < math.pi * D * length * 1e-3 and m.film[0] == pytest.approx(2e4 * area / _stairs(cells, m.edges))
    size = cells.sum() * 0.125e-9 if np.allclose(np.diff(m.edges[0]), 0.5e-3) else (cells * m.volume).sum()
    assert size == pytest.approx(math.pi / 4 * D**2 * length * 1e-3, rel=0.06)
    y = warp_mould.run_cycles(m, T_part=500.0, k_part=0.2, rhocp_part=2e6, h_contact=3000.0, t_closed=10.0, t_open=3.0, device=device)
    assert y.heat_out == pytest.approx(y.heat_in, rel=0.02)
    for wrong, word in ((np.array([[0, 12, 15], [24, 12, 15]]), "runs into the cavity"), (np.array([[0, 50, 5], [24, 50, 5]]), "no cell centre")):
        with pytest.raises(ValueError, match=word):
            block_with(Channel(None, None, D, 1e4, 300.0, path=1e-3 * wrong))


def test_merged_cells(device):
    """Away from cavity and channel the cells of the steel are larger than those of the grid: each cell of the grid belongs to one of them, no volume is lost, heat goes both ways alike,
    and the wall of the cavity has the same temperature as without merging."""
    from moldsolve.core import tree
    D = 4e-3
    m = block_with(Channel(None, None, D, 2e4, 300.0, path=1e-3 * np.array([[-1, 6, 7], [18, 6, 7], [18, 18, 7], [-1, 18, 7]])))
    cells, all_ = merge(m), merge(m, levels=0)
    steel = m.kind < 2
    assert all_.n == steel.sum() and cells.n < 0.5 * all_.n and (cells.of[steel] >= 0).all() and (cells.of[~steel] == -1).all()
    assert cells.total(m.volume) == pytest.approx(np.prod([cells.first(cells.width(a)) for a in range(3)], axis=0))                  # every one is a whole box
    near = np.argwhere(m.kind == PART)[[0, -1]] + [[-1] * 3, [2] * 3]
    assert (cells.level[cells.of[tuple(slice(a, b) for a, b in near.T)]] == 0).all()
    pairs, film, pull, cap, wall = tree.couplings(m, cells, dict(k_part=0.2, rhocp_part=2e6, h_contact=3000.0))
    levels = tree.hierarchy(cells, pairs, film, cap)
    for L in levels:
        from scipy.sparse import csr_matrix
        A = csr_matrix((L.k[0].astype(float), L.to, L.start))
        assert abs(A - A.T).max() < 1e-6 * abs(A).max() and L.cap[0].sum() == pytest.approx(cap[0].sum()) and L.film[0].sum() == pytest.approx(film[0].sum())
    how = dict(T_part=500.0, k_part=0.2, rhocp_part=2e6, h_contact=3000.0, t_closed=10.0, t_open=3.0, device=device)
    a, b = (warp_mould.run_cycles(m, merging=x, **how) for x in (None, dict(levels=0)))
    off = a.at_skin - b.at_skin
    print(f"{all_.n} cells, {cells.n} after merging; wall {b.at_skin.min():.1f} to {b.at_skin.max():.1f} K, difference {off.mean():+.3f} K, at most {abs(off).max():.3f} K; heat {a.heat_in / b.heat_in - 1:+.3%}")
    assert abs(off).max() < 0.01 * (b.at_skin.max() - 300.0) and a.heat_in == pytest.approx(b.heat_in, rel=2e-3)


def test_fields_of_the_mould_have_no_steps():
    """Written to the grid, a temperature that changes linearly stays nearly so in the cells that were put together, and the others keep their value."""
    part = np.zeros((24, 24, 24), bool)
    part[11:13, 11:13, 11:13] = True
    m = build(part, Spacing(1e-3, 1e-3, 1e-3, (False,) * 6), (0, 0, 0), (-20e-3, 44e-3, -20e-3, 44e-3, -20e-3, 44e-3), **STEEL)
    cells = merge(m)
    x = [0.5 * (e[1:] + e[:-1]) for e in m.edges]
    want = 1e3 * (x[0][:, None, None] + 2 * x[1][:, None] - x[2])
    steel, large = m.kind == 0, cells.spread(cells.level, 0) > 0
    means = cells.total(np.where(steel, want, 0) * m.volume) / cells.total(m.volume)
    steps, smooth = (np.abs(a - want) for a in (cells.spread(means), cells.smooth(means, m.edges)))
    inside = large.copy()
    for ax in range(3):                                         # the outermost cells have nothing beyond them
        at = np.moveaxis(inside, ax, 0)
        at[:6] = at[-6:] = False
    print(f"{large.mean():.0%} of the grid in large cells; largest step {steps[large].max():.1f} K, after smoothing {smooth[inside].max():.2f} K")
    assert large.mean() > 0.5 and np.array_equal(cells.smooth(means, m.edges)[steel & ~large], means[cells.of[steel & ~large]])
    assert smooth[inside].max() < 0.25 * steps[inside].max()


def test_no_heat_is_left_over_where_the_temperature_is_linear():
    """In steel whose temperature changes linearly in any direction, as much heat enters every cell as leaves it, also where large and small cells meet and where cells are long."""
    from moldsolve.core import tree
    part = np.zeros((24, 24, 24), bool)
    part[11:13, 11:13, 11:13] = True
    m = build(part, Spacing(1e-3, 1e-3, 0.7e-3, (False,) * 6), (0, 0, 0), (-20e-3, 24e-3, 0, 40e-3, -30e-3, 16.8e-3), **STEEL)
    cells = merge(m)
    mid = np.stack([np.asarray(e)[cells.at[:, a]] + 0.5 * cells.first(cells.width(a)) for a, e in enumerate(m.edges)], 1)
    outside = np.zeros(cells.n, bool)
    for a in range(3):
        outside |= (cells.at[:, a] == 0) | (mid[:, a] + 0.51 * cells.first(cells.width(a)) > m.edges[a][-1])
    kind, ok = cells.first(m.kind), ~outside
    pairs = tree.couplings(m, cells, None)[0]
    i, j, k = (np.concatenate(x) for x in zip(*pairs))
    ok &= np.bincount(i, kind[j] == PART, cells.n) == 0
    for ax in range(3):                                             # the steel next to the empty cavity has a wall there
        for d in (-1, 1):
            at = np.argwhere(m.kind == PART)
            at[:, ax] += d
            ok[cells.of[tuple(at.T)]] = False
    assert len(np.unique(cells.level[ok])) >= 3
    for g in np.eye(3):
        T = mid @ g
        left = np.bincount(i, k.imag * (T[j] - T[i]), cells.n)
        size = np.bincount(i, np.abs(k.imag * (T[j] - T[i])), cells.n)
        assert np.abs(left[ok]).max() < 1e-9 * size.max()
