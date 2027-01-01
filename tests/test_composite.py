"""Stiffness and contraction of a plastic with fibres: against integrals, bounds and limits that need no closure and no formula of the module."""
from dataclasses import replace

import numpy as np
import pytest
import yaml

from moldsolve import case, materials, schema, warpage
from moldsolve.composite import ONE, ORDER, SCALE, Composite, _isotropic, eshelby
from moldsolve.fibre import RANDOM, matrix
from moldsolve.grid import Spacing
from moldsolve.pvt import tait_from_yaml
from moldsolve.results import PackResult
from moldsolve.materials import load_yaml
from moldsolve.shape import box, write_stl
from moldsolve.viscoelastic import Elastic

PBT = Composite(E=2.5e9, nu=0.4, E_fibre=72e9, nu_fibre=0.22, alpha_fibre=5e-6, share=0.18, aspect=25.0)        # round numbers


@pytest.mark.parametrize("t", (1.5, 5.0, 30.0))
def test_eshelby_against_its_integral(t):
    """Mura's integral over the unit sphere with the Green function of the matrix (Mura, Micromechanics of defects in solids, eq 17.19)."""
    nu = 0.35
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    d = np.eye(3)
    C = lam * np.einsum("ij,kl->ijkl", d, d) + mu * (np.einsum("ik,jl->ijkl", d, d) + np.einsum("il,jk->ijkl", d, d))
    x, w = np.polynomial.legendre.leggauss(400)
    phi = (np.arange(64) + 0.5) * 2 * np.pi / 64
    Z = np.stack([np.repeat(x[:, None], 64, 1), np.sqrt(1 - x[:, None] ** 2) * np.cos(phi), np.sqrt(1 - x[:, None] ** 2) * np.sin(phi)], -1)
    xi = Z / np.array([t, 1.0, 1.0])
    N = np.linalg.inv(np.einsum("ijkl,...j,...l->...ik", C, xi, xi))
    G = np.einsum("...k,...l,...ij->...ijkl", xi, xi, N)
    G = np.einsum("ab...,a->...", G, w) * 2 * np.pi / 64
    S = np.einsum("pqmn,ijpq->ijmn", C, np.einsum("ipjq->ijpq", G) + np.einsum("jpiq->ijpq", G)) / (8 * np.pi)
    got = np.array([[S[i, j, k, l] for k, l in ORDER] for i, j in ORDER]) * SCALE[:, None] * SCALE
    assert np.abs(got - eshelby(t, nu)).max() < 2e-3


def moduli(C):
    """Young's moduli from a stiffness."""
    return 1 / np.diag(np.linalg.inv(C))[:3]


def rod_in_a_tube(c, f):
    """An endless fibre in a tube of plastic around it, nothing pulling from outside: strain along and across per free strain of plastic and fibre, from the equilibrium of both."""
    lame = lambda E, nu: (E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu)))
    (lm, mm), (lf, mf) = lame(c.E, c.nu), lame(c.E_fibre, c.nu_fibre)
    a2, b2, out = f, 1.0, []
    for em, ef in ((1.0, 0.0), (0.0, 1.0)):
        # unknown: A (fibre: u = A r), B, C (plastic: u = B r + C / r), e (along)
        M = np.array([[1, -1, -1 / a2, 0],                                                                             # the same place at the surface of the fibre
                      [2 * (lf + mf), -2 * (lm + mm), 2 * mm / a2, lf - lm],                                           # and the same pressure
                      [0, 2 * (lm + mm), -2 * mm / b2, lm],                                                            # none at the outside
                      [2 * lf * a2, 2 * lm * (b2 - a2), 0, (lf + 2 * mf) * a2 + (lm + 2 * mm) * (b2 - a2)]])           # no force along
        free_m, free_f = (3 * lm + 2 * mm) * em, (3 * lf + 2 * mf) * ef
        A, B, C, e = np.linalg.solve(M, [0, free_f - free_m, free_m, free_f * a2 + free_m * (b2 - a2)])
        out.append((e, B + C / b2))
    return np.array(out).T


def test_limits():
    plain = replace(PBT, share=0.0)
    same = replace(PBT, E_fibre=PBT.E, nu_fibre=PBT.nu)
    for c in (plain, same):
        assert np.allclose(c.aligned, _isotropic(PBT.E, PBT.nu), rtol=1e-9, atol=1e-3)
    # endless fibres: along them both parts stretch alike
    long_ = replace(PBT, aspect=3000.0)
    f, E = PBT.share, (PBT.E, PBT.E_fibre)
    assert moduli(long_.aligned)[0] == pytest.approx((1 - f) * E[0] + f * E[1], rel=3e-3)
    assert long_._mix == pytest.approx(rod_in_a_tube(PBT, f), rel=2e-3)
    # balls: the lower bound of Hashin and Shtrikman for the bulk modulus
    ball = replace(PBT, aspect=1.001)
    K = lambda E, nu: E / (3 * (1 - 2 * nu))
    Km, Kf, Gm = K(PBT.E, PBT.nu), K(PBT.E_fibre, PBT.nu_fibre), PBT.E / (2 * (1 + PBT.nu))
    assert ONE @ ball.aligned @ ONE / 9 == pytest.approx(Km + f * (Kf - Km) / (1 + (1 - f) * (Kf - Km) / (Km + 4 * Gm / 3)), rel=1e-3)
    # every orientation lies between the two parts put in a row and side by side
    for a in ([1.0, 0, 0, 0, 0, 0], RANDOM, [0.7, 0.25, 0.05, 0.1, 0, 0]):
        C = PBT.stiffness(np.array(a, float)) * SCALE[:, None] * SCALE
        side = (1 - f) * _isotropic(PBT.E, PBT.nu) + f * _isotropic(PBT.E_fibre, PBT.nu_fibre)
        row = np.linalg.inv((1 - f) * np.linalg.inv(_isotropic(PBT.E, PBT.nu)) + f * np.linalg.inv(_isotropic(PBT.E_fibre, PBT.nu_fibre)))
        assert np.linalg.eigvalsh(side - C).min() > 0 and np.linalg.eigvalsh(C - row).min() > 0


def test_average_over_many_fibres():
    """Fibres drawn from a known distribution, each with its own stiffness and contraction turned into its direction, against the formulas with the orientation tensors."""
    rng = np.random.default_rng(1)
    p = rng.standard_normal((400_000, 3)) * [3.0, 1.5, 0.6]                  # directions of a Gaussian: the distribution of the closure
    p[:, :2] = p[:, :2] @ np.array([[0.8, 0.6], [-0.6, 0.8]])
    p /= np.linalg.norm(p, axis=1)[:, None]
    a = np.array([(p[:, i] * p[:, j]).mean() for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))])
    C = PBT.aligned / (SCALE[:, None] * SCALE)
    lam, mu, x = C[1, 2], (C[1, 1] - C[1, 2]) / 2, C[0, 1]
    # transversely isotropic about p: sigma = lam tr(e) 1 + 2 mu e + (x - lam)(p.e.p 1 + tr(e) pp) + 2 (m - mu)(pp e + e pp) + rest p.e.p pp
    m, rest = C[3, 3], C[0, 0] + C[1, 1] - 2 * C[0, 1] - 4 * C[3, 3]
    got, d = np.zeros((6, 6)), np.eye(3)
    unit = np.zeros((6, 3, 3))
    for q, (i, j) in enumerate(ORDER):
        unit[q, i, j] = unit[q, j, i] = 1.0 if i == j else 0.5
    for q, e in enumerate(unit):
        pe, tr = p @ e, np.trace(e)
        pep = (pe * p).sum(1)
        pp = np.einsum("ni,nj->nij", p, p)
        s = (lam * tr + (x - lam) * pep)[:, None, None] * d + 2 * mu * e + ((x - lam) * tr + rest * pep)[:, None, None] * pp + 2 * (m - mu) * (np.einsum("ni,nj->nij", p, pe) + np.einsum("ni,nj->nij", pe, p))
        got[:, q] = [s[:, i, j].mean() for i, j in ORDER]
    assert np.abs(got - PBT.stiffness(a)).max() < 3e-3 * got.max()


def test_free_contraction():
    a = np.array([0.7, 0.25, 0.05, 0.1, 0.0, 0.0])
    volume, fibre = -0.03, -0.001
    for o in (a, np.array(RANDOM), np.array([1.0, 0, 0, 0, 0, 0])):
        e = -np.linalg.solve(PBT.stiffness(o), PBT.held(o, volume, fibre))
        print(np.round(100 * e, 3))
        assert e[:3].sum() == pytest.approx(volume, rel=1e-9)
        assert e[0] > e[1] - 1e-12 and e[1] >= e[2] - 1e-12                            # least along most of the fibres
    assert e[1] == pytest.approx(e[2]) and abs(e[0]) < 0.3 * abs(e[1])
    e = -np.linalg.solve(PBT.stiffness(np.array(RANDOM)), PBT.held(np.array(RANDOM), volume, fibre))
    assert np.allclose(e[:3], e[0]) and np.allclose(e[3:], 0, atol=1e-12)
    # fibres and plastic that shrink alike: no stress between them, so the same in all directions
    e = -np.linalg.solve(PBT.stiffness(a), PBT.held(a, -0.03, -0.01))
    assert np.allclose(e[:3], -0.01) and np.allclose(e[3:], 0, atol=1e-12)


def test_closest_isotropic_material():
    C = _isotropic(3e9, 0.37) / (SCALE[:, None] * SCALE)
    c = replace(PBT, share=0.0, E=3e9, nu=0.37)
    assert np.allclose(c.stiffness(np.array(RANDOM)), C, rtol=1e-6, atol=1.0) and c.average() == pytest.approx((3e9, 0.37))


EOS = tait_from_yaml(load_yaml("ps_678e"))


def packed(shape, g, pressure):
    """A part that is full, cold and without stress, and that solidified under this pressure."""
    p = np.broadcast_to(np.asarray(pressure, float), shape)
    zero = np.zeros((*shape, 3, 3))
    return PackResult(np.full(shape, 320.0), np.zeros(shape), g.vol / EOS.v_solid(p, EOS.T_solid(p)), p, None, void=np.zeros(shape), stress=zero, slack=zero)


def test_without_fibres_it_is_the_old_step():
    shape, g = (12, 6, 8), Spacing(1e-3, 1e-3, 2.5e-4, (False,) * 6)
    r = packed(shape, g, np.linspace(0, 6e7, 8))
    G = 1.0e9
    K = 1 / float(EOS.compressibility(0.0, 296.0))
    a = warpage.release(np.ones(shape, bool), g, r, EOS, Elastic((G,)), 296.0, device=None)
    mix = replace(PBT, share=0.0, E=9 * K * G / (3 * K + G), nu=(3 * K - 2 * G) / (2 * (3 * K + G)))
    b = warpage.release_with_fibres(np.ones(shape, bool), g, r, EOS, mix, np.broadcast_to(RANDOM, (*shape, 6)), 296.0)
    assert np.abs(a.displacement - b.displacement).max() < 0.01 * np.abs(a.displacement).max() and np.abs(a.stress - b.stress).max() < 0.01 * np.abs(a.stress).max()


def test_a_block_with_one_orientation_contracts_without_stress():
    shape, g = (10, 5, 4), Spacing(1e-3, 1e-3, 5e-4, (False,) * 6)
    a = np.array([0.6, 0.3, 0.1, 0.2, 0.0, 0.05])
    r = packed(shape, g, 3e7)
    w = warpage.release_with_fibres(np.ones(shape, bool), g, r, EOS, PBT, np.broadcast_to(a, (*shape, 6)), 296.0)
    volume = 3 * (np.cbrt(float(EOS.v(0.0, 296.0) / EOS.v_solid(3e7, EOS.T_solid(3e7)))) - 1)
    fibre = 5e-6 * (296.0 - float(EOS.T_solid(3e7))) + 3e7 * (1 - 2 * 0.22) / 72e9
    e = -np.linalg.solve(PBT.stiffness(a), PBT.held(a, volume, fibre)) * [1, 1, 1, 0.5, 0.5, 0.5]
    x = w.nodes - w.nodes.mean(0)
    grad = np.linalg.lstsq(x, w.displacement - w.displacement.mean(0), rcond=None)[0]
    print(np.round(1e3 * grad, 3), np.abs(w.stress).max())
    assert np.allclose((grad + grad.T) / 2, matrix(e), atol=1e-7) and np.abs(w.stress).max() < 1e-3 * 1e6


def test_two_layers_bend_like_a_laminate():
    """Fibres along x below and along y above: a plate that curves up one way and down the other. Against the theory of thin laminates."""
    n, t, L = 16, 1.0e-3, 30e-3
    shape = (20, 20, n)
    g = Spacing(L / 20, L / 20, t / n, (True, False, True, False, False, False))
    a = np.zeros((*shape, 6))
    a[:, :, : n // 2, 0] = a[:, :, n // 2:, 1] = 1.0
    w = warpage.release_with_fibres(np.ones(shape, bool), g, packed(shape, g, 2e7), EOS, PBT, a, 296.0)
    volume = 3 * (np.cbrt(float(EOS.v(0.0, 296.0) / EOS.v_solid(2e7, EOS.T_solid(2e7)))) - 1)
    fibre = 5e-6 * (296.0 - float(EOS.T_solid(2e7))) + 2e7 * (1 - 2 * 0.22) / 72e9
    A = B = D = np.zeros((2, 2))
    N = M = np.zeros(2)
    for o, lo, hi in (([1.0, 0, 0, 0, 0, 0], -t / 2, 0.0), ([0, 1.0, 0, 0, 0, 0], 0.0, t / 2)):
        S = np.linalg.inv(PBT.stiffness(np.array(o)))
        Q = np.linalg.inv(S[:2, :2])                                    # no stress across the plate
        e = (-S @ PBT.held(np.array(o), volume, fibre))[:2]
        A, B, D = A + Q * (hi - lo), B + Q * (hi**2 - lo**2) / 2, D + Q * (hi**3 - lo**3) / 3
        N, M = N + Q @ e * (hi - lo), M + Q @ e * (hi**2 - lo**2) / 2
    k = np.linalg.solve(np.block([[A, B], [B, D]]), np.r_[N, M])[2:]
    mid = np.abs(w.nodes[:, 2] - t / 2) < 1e-9
    x, y, u = w.nodes[mid, 0], w.nodes[mid, 1], w.displacement[mid, 2]
    near = (x < 0.7 * L) & (y < 0.7 * L)
    c = np.linalg.lstsq(np.stack([x**2, y**2, np.ones_like(x)], 1)[near], u[near], rcond=None)[0]
    got = -2 * c[:2]
    print("curvature (1/m): plate", got, "laminate", k, "iterations", w.iterations)
    assert got == pytest.approx(k, rel=0.03) and k[0] * k[1] < 0


def test_orientations_in_groups():
    rng = np.random.default_rng(0)
    q = rng.dirichlet([2, 1, 0.5], 30000)
    a = np.concatenate([q, 0.1 * rng.standard_normal((30000, 3)) * q.min(1, keepdims=True)], 1)
    kinds, number = warpage.few(a, 2000)
    assert len(kinds) <= 2000 and np.allclose(kinds[:, :3].sum(1), 1) and np.abs(kinds[number] - a).max() < 0.06


def test_a_case_with_fibres(tmp_path):
    """A plate filled from a film gate, from files: fibres line up with the flow, and the plate shrinks less along them than across."""
    plastic = yaml.safe_load(materials.find("ps_678e").read_text())
    for k in ("glass", "processed", "caution"):
        plastic.pop(k, None)
    plastic["fibres"] = {"share_by_weight": 0.3, "density": {"value": 2540, "unit": "kg/m3"}, "aspect": 20, "interaction": 0.01, "E_plastic": 2.6e9, "nu_plastic": 0.39, "E": 72e9, "nu": 0.22, "alpha": 5e-6}
    (tmp_path / "filled.yaml").write_text(yaml.safe_dump(plastic))
    write_stl(tmp_path / "plate.stl", box((0, -20e-3, 0), (40e-3, 20e-3, 2e-3)))
    entries = dict(stl="plate.stl", cell_mm=[1.0, 1.0, 0.25], symmetry_mm={"y": 0.0}, gate={"box": [[0, -20, 0], [1, 20, 2]]}, material="filled.yaml", melt_C=220, wall_C=50, h_wall=3000, fill_time_s=0.5, pack_MPa=[[0, 40], [10, 40]], eject_s=15,
                   numerics={"dt_max": 0.3})
    (tmp_path / "plate.yaml").write_text(yaml.safe_dump(entries))
    quiet = dict(log=lambda *a: None, device="cpu", threads=2)
    out = case.run(tmp_path / "plate.yaml", **quiet)
    share = 0.3 / float(EOS.v(0.0, 296.15)) / 2540
    assert out["fibres"]["share_of_volume"] == pytest.approx(share, rel=1e-3) and out["fibres"]["x"] > 0.5 > 3 * out["fibres"]["z"] and sum(out["fibres"][a] for a in "xyz") == pytest.approx(1, abs=1e-3)
    with np.load(tmp_path / "results/plate_fields.npz") as f:
        part, u = f["part"], f["node_displacement_um"]
        assert {"cell_fibre_alignment", "cell_fibres_along_x", "cell_fibres_along_y", "cell_fibres_along_z"} <= set(f) and (f["cell_fibre_alignment"] >= f["cell_fibres_along_x"] - 1e-5).all()
    x = warpage.voxel_mesh(part, Spacing(1.0, 1.0, 0.25, (False,) * 6))[0]
    along, across = (-np.polyfit(x[:, i], u[:, i], 1)[0] / 1e3 for i in (0, 1))
    print("shrinkage along", along, "across", across, out["fibres"], out["warpage_max_um"], out["wall_time_s"])
    assert 0 < along < 0.7 * across
    # in two steps, with the orientation from the file in between
    case.run(tmp_path / "plate.yaml", output=tmp_path / "two", warp=False, **quiet)
    again = case.finish(tmp_path / "plate.yaml", output=tmp_path / "two", **quiet)
    for k in ("mean_linear_shrinkage_percent", "warpage_max_um", "residual_stress_mises_max_MPa"):
        assert again[k] == pytest.approx(out[k], rel=1e-3)
    with pytest.raises(schema.CaseError, match="only warp"):
        case.load_case(tmp_path / "plate.yaml", change={"numerics.elastic": "jax-fem"})
    # what is missing is named, and the filling still runs
    del plastic["fibres"]["alpha"]
    (tmp_path / "filled.yaml").write_text(yaml.safe_dump(plastic))
    assert materials.lacking(plastic) == {"run": [], "warpage": ["fibres.alpha"]}
    less = case.run(tmp_path / "plate.yaml", output=tmp_path / "less", **quiet)
    assert "warpage_max_um" not in less and less["fibres"]["x"] == pytest.approx(out["fibres"]["x"], rel=1e-3) and any("fibres.alpha" in r for r in less["remarks"])
    del plastic["fibres"]["interaction"]
    (tmp_path / "filled.yaml").write_text(yaml.safe_dump(plastic))
    with pytest.raises(schema.CaseError, match="fibres.interaction"):
        case.load_case(tmp_path / "plate.yaml")
