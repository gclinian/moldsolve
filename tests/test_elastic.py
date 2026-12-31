"""Warpage step against closed-form thermoelastic solutions."""
import numpy as np
import pytest

pytest.importorskip("jax_fem")
from moldsolve.elastic_backend import warp  # noqa: E402
from moldsolve.flow3d import Spacing  # noqa: E402

E, NU = 3.0e9, 0.35


def plate(n, size):
    g = Spacing(*(s / k for s, k in zip(size, n)))
    z = (np.arange(n[2]) + 0.5) * g.dz - size[2] / 2
    return np.ones(n, bool), g, z


def test_v12_uniform_shrinkage_has_no_stress():
    part, g, _ = plate((12, 8, 4), (0.012, 0.008, 0.002))
    part[4:7, 3:6] = False                                  # a hole: still stress-free for any shape
    r = warp(part, g, np.full(part.shape, -0.005), E=E, nu=NU)
    x = r.nodes - r.nodes.mean(0)
    print(f"V12: max |stress| / (E eps) {np.abs(r.stress).max() / (E * 0.005):.1e}, displacement error {np.abs(r.displacement + 0.005 * x).max() / 6e-5:.1e}")
    assert np.abs(r.stress).max() < 1e-5 * E * 0.005 and np.abs(r.displacement + 0.005 * x).max() < 1e-5 * 6e-5


def test_linear_gradient_bends_without_stress():
    """eps0 = k z bends a free plate to the curvature k: w = -k (x^2 + y^2) / 2."""
    k = 0.5
    for nz, how in ((4, "strain"), (8, "strain"), (4, "stress")):
        part, g, z = plate((20, 20, nz), (0.02, 0.02, 0.002))
        if how == "strain":
            r = warp(part, g, np.broadcast_to(k * z, part.shape), E=E, nu=NU)
        else:                                               # the same bending from the biaxial stress held in the mould
            s0 = np.zeros(part.shape + (3, 3))
            s0[..., 0, 0] = s0[..., 1, 1] = -E / (1 - NU) * k * z
            r = warp(part, g, 0.0, E=E, nu=NU, stress0=s0)
        x = r.nodes - r.nodes.mean(0)
        mid = np.abs(x[:, 2]) < 1e-9
        w, exact = r.displacement[mid, 2], -0.5 * k * (x[mid, 0] ** 2 + x[mid, 1] ** 2)
        a = np.polyfit(exact, w, 1)[0]
        left = np.abs(r.stress).max() / (E * k * 0.001)
        print(f"bending nz={nz} from {how}: curvature error {a - 1:+.1e}, left-over stress {left:.1e}, iterations {r.iterations}")
        assert abs(a - 1) < 1e-4 and left < 1e-4            # the element holds this field exactly


def test_symmetry_planes_give_the_same_answer():
    """An eighth and a quarter of an uneven part against the whole part."""
    from moldsolve.flow3d import unfold
    rng = np.random.default_rng(0)
    n, h = (8, 5, 4), (1e-3, 1e-3, 5e-4)
    part = np.ones(n, bool)
    part[5:, 3:, 2:] = False
    e0 = np.where(part, -0.004 + 0.002 * rng.random(n), 0.0)
    for sym in ((False, False, True, False, True, False), (False, True, True, False, True, False)):
        g = Spacing(*h, sym)
        q = warp(part, g, e0, E=E, nu=NU)
        w = warp(unfold(part, g)[0], unfold(part, g)[1], unfold(e0, g)[0], E=E, nu=NU)
        full = {tuple(np.round(x / np.array(h)).astype(int)): u for x, u in zip(w.nodes, w.displacement)}
        shift = np.array([0 if sym[1] or not sym[0] else n[0], n[1], n[2]])
        d = np.array([full[tuple(np.round(x / np.array(h)).astype(int) + shift)] for x in q.nodes]) - q.displacement
        d -= d.mean(0) * np.array([not (sym[0] or sym[1]), 0, 0])               # free to slide along x in the first case
        err = np.abs(d).max() / np.abs(w.displacement).max()
        print(f"symmetry {sym}: largest difference {err:.1e}, iterations {q.iterations} and {w.iterations}")
        assert err < 1e-6


def test_symmetric_profile_gives_quench_stress():
    """Away from the edges sigma = E/(1-nu) (mean(eps0) - eps0(z)), the frozen-in stress of a quenched plate."""
    part, g, z = plate((24, 24, 8), (0.02, 0.02, 0.002))
    e0 = -0.004 + 0.003 * (z / 0.001) ** 2
    r = warp(part, g, np.broadcast_to(e0, part.shape), E=E, nu=NU)
    s = r.stress.reshape(24, 24, 8, 3, 3)[11:13, 11:13].mean((0, 1))
    exact = E / (1 - NU) * (e0.mean() - e0)
    err = np.abs(s[:, 0, 0] - exact).max() / np.abs(exact).max()
    print(f"through-thickness stress: max error {err:.2%}, sigma_zz/sigma_xx {np.abs(s[:, 2, 2]).max() / np.abs(exact).max():.1e}")
    assert err < 0.02


@pytest.mark.parametrize("flat", [0, 2])
def test_very_flat_cells(flat):
    """A free plate whose cells are 100 times as wide as thick, warmer on one side: it must bend to the curvature of the strain gradient. Smoothing node by node takes 2000 iterations."""
    axes = [(flat + 1) % 3, (flat + 2) % 3, flat]                       # the thickness along x or z
    n, h = np.array([12, 4, 20])[np.argsort(axes)], np.array([5e-3, 5e-3, 5e-5])[np.argsort(axes)]
    g = Spacing(*h)
    t = (np.arange(20) + 0.5) * 5e-5 - 5e-4
    strain = np.moveaxis(np.broadcast_to(1.0 * t, (12, 4, 20)), (0, 1, 2), axes)      # curvature 1 per m
    w = warp(np.ones(n, bool), g, strain, E=2.3e9, nu=0.38)
    assert w.residual < 1e-6 and w.iterations < 500
    x, u = w.nodes[:, axes[0]], w.displacement[:, flat]
    middle = np.abs(w.nodes[:, flat] - 5e-4) < 1e-9
    assert abs(-2 * np.polyfit(x[middle], u[middle], 2)[0] - 1.0) < 1e-3
    assert np.abs(w.stress).max() < 2.3e9 * 5e-4 * 1e-3                 # a linear strain needs no stress


def test_release_counts_the_gap_to_the_wall():
    """A cold part without stress that is already thinner than the cavity: at release nothing else moves, in the plane it keeps its size."""
    from moldsolve.elastic_backend import release
    from moldsolve.pack3d import PackResult
    from moldsolve.pvt import Linear
    from moldsolve.viscoelastic import Glass
    part, g, z = plate((10, 8, 6), (0.01, 0.008, 0.002))
    gone = np.broadcast_to(0.004 - 1500.0 * z**2, part.shape)
    slack = gone[..., None, None] * np.diag([0.0, 0.0, 1.0])
    eos, zero = Linear(1e-3, 1 / 3e9, 0.0, 300.0), np.zeros(part.shape)
    packed = PackResult(zero + 300.0, zero, g.vol / 1e-3 * (1 - gone), zero, zero, void=zero, stress=np.zeros((*part.shape, 3, 3)), slack=slack)
    r = release(part, g, packed, eos, Glass((1e9,), (1.0,), 300.0, 10.0, 50.0, 0.0), 300.0)
    x, u = r.nodes - r.nodes.mean(0), r.displacement
    top = np.abs(x[:, 2]) > 0.00099
    thinner = np.abs(u[top, 2]) * 2
    print(f"thinner by {thinner.min() * 1e6:.3f} to {thinner.max() * 1e6:.3f} um, layers add up to {gone[0, 0].sum() * g.dz * 1e6:.3f}; in the plane {np.abs(u[:, :2]).max() * 1e6:.1e} um; stress {np.abs(r.stress).max():.1e} Pa")
    assert np.allclose(thinner, gone[0, 0].sum() * g.dz, rtol=1e-4) and np.abs(u[:, :2]).max() < 1e-10 and np.abs(r.stress).max() < 1e3
