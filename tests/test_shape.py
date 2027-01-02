"""STL files to voxels, and one complete run from a case file."""
import json

import numpy as np
import pytest
import yaml

from moldsolve.grid import Spacing
from moldsolve.shape import across_wall, box, cells_across, columns, holds, read_stl, revolve, volume, voxelise, winding, write_stl


def turn(t, degrees, axis=2):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    R = np.eye(3)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return t @ R.T


def test_files(tmp_path):
    t = box((0, 0, 0), (3e-3, 2e-3, 1e-3))
    assert volume(t) == pytest.approx(6e-9)
    write_stl(tmp_path / "a.stl", t)
    assert np.allclose(read_stl(tmp_path / "a.stl"), t, atol=1e-10)
    text = "solid x\n" + "".join("facet normal 0 0 0\n outer loop\n" + "".join(f"  vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}\n" for p in f * 1e3) + " endloop\nendfacet\n" for f in t) + "endsolid x\n"
    (tmp_path / "b.stl").write_text(text)
    assert np.allclose(read_stl(tmp_path / "b.stl"), t, atol=1e-9)
    (tmp_path / "c.stl").write_text("hello")
    with pytest.raises(ValueError, match="neither"):
        read_stl(tmp_path / "c.stl")


@pytest.mark.parametrize("n", [1, 2, 7, 16])
def test_lines_on_edges_and_diagonals(n):
    """The centres of a square grid lie exactly on the diagonals of the triangles; nothing may be lost or counted twice."""
    v = voxelise(box((0, 0, 0), (1, 1, 1)), 1 / n)
    assert v.part.all() and v.part.shape == (n, n, n) and v.fit == pytest.approx(1.0)


def test_turned_box_and_sphere():
    for axis, angle in ((2, 45.0), (2, 31.7), (0, 45.0), (1, 12.3)):
        v = voxelise(turn(box((-1, -1, -0.5), (1, 1, 0.5)), angle, axis), 0.05)
        assert abs(v.fit - 1) < 0.01
    a = np.linspace(-np.pi / 2, np.pi / 2, 181)
    profile = np.stack([np.cos(a), np.sin(a)], 1)
    profile[[0, -1], 0] = 0.0
    ball = revolve(profile, 360)
    assert volume(ball) == pytest.approx(4 / 3 * np.pi, rel=2e-4)
    v = voxelise(ball, 0.04)
    r = np.sqrt(sum(c**2 for c in np.meshgrid(*v.centres(), indexing="ij")))
    away = np.abs(r - 1) > 1e-3
    assert (v.part == (r < 1))[away].all() and abs(v.fit - 1) < 0.01


def test_lens_with_gate():
    """A biconvex lens with a gate, overlapping shells, quarter model: the same cells as from the formula of its surface."""
    R, edge, centre = 10.0, 1.5, 4.0
    r = np.linspace(0, R, 201)
    z = 0.5 * (edge + (centre - edge) * (1 - (r / R) ** 2))
    lens = revolve(np.concatenate([np.stack([r, -z], 1), np.stack([r, z], 1)[::-1]]), 720)
    v = voxelise(np.concatenate([lens, box((-R - 2, -1.5, -0.6), (-0.9 * R, 1.5, 0.6))]), (0.25, 0.25, 0.1), {1: 0.0, 2: 0.0})
    x, y, z = np.meshgrid(*v.centres(), indexing="ij")
    r = np.hypot(x, y)
    want = ((r < R) & (z < 0.5 * (edge + (centre - edge) * (1 - (r / R) ** 2)))) | ((x < -0.9 * R) & (y < 1.5) & (z < 0.6))
    assert v.part.shape == (88, 40, 20) and (v.part != want).sum() <= 1e-4 * want.sum()


def test_overlapping_shells_and_bad_surfaces():
    a, b = box((0, 0, 0), (2, 1, 1)), box((1, 0, 0), (3, 1, 1))
    v = voxelise(np.concatenate([a, b]), 0.25)
    assert v.part.all() and v.part.shape == (12, 4, 4) and np.isnan(v.fit)
    x = [np.array([0.5, 1.5, 2.5])] + [np.array([0.3, 0.6])] * 2
    assert (winding(np.concatenate([a, b]), *x)[:, 0, 0] == [1, 2, 1]).all()
    assert voxelise(a[:, ::-1], 0.25).part.all()                            # inside out everywhere: harmless
    with pytest.raises(ValueError, match="not closed"):
        voxelise(a[np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])[:, 2] <= 0], 0.25)           # without its top
    with pytest.raises(ValueError, match="too large"):
        voxelise(np.concatenate([box((0, 0, 0), (1, 1, 0.01)), box((0, 0, 1), (1, 1, 1.01))]), 1.0)


def test_triangle_without_area_on_a_vertical_edge():
    """Mesh programs leave them where three points of a vertical edge lie on one line; from above it is a point."""
    a, b = np.zeros(3), np.array([10.0, 8.0, 6.0]) * 1e-3
    t = box(a, b)
    low, high, middle = np.array([b[0], b[1], 0]), b, np.array([b[0], b[1], b[2] / 2])
    ends = [(t == p).all(-1).any(1) for p in (low, high)]
    split = np.flatnonzero(ends[0] & ends[1])[:1]              # one of the two faces at the edge gets the point in the middle
    corners = t[split[0]]
    halves = [np.where((corners == p).all(-1)[:, None], middle, corners) for p in (low, high)]
    filler = np.array([low, middle, high]) if np.allclose(np.roll(corners, -int((corners == low).all(-1).argmax()), 0)[1], high) else np.array([high, middle, low])
    t = np.concatenate([np.delete(t, split, 0), halves, [filler]])
    x = [np.arange(-0.5, n + 1.5) * 1e-3 for n in (10, 8, 6)]
    for shift in (0.0, 0.5e-3):                                 # also with a line exactly through the edge
        inside = winding(t, x[0] + shift, x[1] + shift, x[2])
        assert set(np.unique(inside)) == {0, 1} and abs(inside.sum() * 1e-9 / volume(t) - 1) < 0.35
    assert winding(t, *x).sum() == 480


def test_symmetry_and_wall_thickness():
    plate = box((-3, -2, 0), (3, 2, 0.5))
    v = voxelise(plate, (0.5, 0.5, 0.125), {0: 0.0, 1: 0.0})
    assert v.part.shape == (6, 4, 4) and v.g.sym == (True, False, True, False, False, False) and v.fit == pytest.approx(1.0)
    assert (cells_across(v.part, v.g) == 4).all()
    half = voxelise(plate, (0.5, 0.5, 0.125), {2: 0.25})
    assert half.part.shape[2] == 2 and (cells_across(half.part, half.g) == 4).all()
    with pytest.raises(ValueError, match="not symmetric"):
        voxelise(np.concatenate([plate, box((1, 1, 0), (3, 2, 2))]), 0.25, {1: 0.0})
    with pytest.raises(ValueError, match="does not cut"):
        voxelise(plate, 0.5, {2: 7.0})
    post = np.zeros((9, 9, 9), bool)
    post[:, :, :3] = post[3:5, 3:7, :] = True
    n = cells_across(post, Spacing(1, 1, 1))
    assert n[0, 0, 0] == 3 and n[3, 4, 8] == 2 and n[0, 0, 8] == 0


@pytest.fixture
def case(tmp_path):
    mm = 1e-3
    write_stl(tmp_path / "bar.stl", box((0, -4 * mm, 0), (24 * mm, 4 * mm, 2 * mm)))
    c = dict(name="bar", stl="bar.stl", cell_mm=[2.0, 2.0, 0.25], symmetry_mm={"y": 0.0, "z": 1.0}, gate={"box": [[0, -4, 0], [2, 4, 2]]}, cut_off={"box": [[0, -4, 0], [2, 4, 2]]},
             material="ps_678e", melt_C=220, wall_C=50, h_wall=3000, fill_time_s=0.5, pack_MPa=[[0, 40], [30, 40]], eject_s=25, numerics={"dt_max": 0.3})
    return tmp_path / "bar.yaml", c


def cooling(**channel):
    return dict(block_mm=[[-16, 0, 1], [40, 24, 25]], steel="steel_stavax", open_s=5,
                channels=[dict(along="y", at_mm=[[2, 13], [22, 13]], diameter_mm=8, coolant_C=50, h_film=1e4) | channel])


def test_case_file_is_checked(case):
    from moldsolve.case import load_case, mesh
    path, c = case
    for change, message in ((dict(melt_c=3), "unknown"), (dict(flow_cm3_s=3.0), "either"), (dict(pack_MPa=[[1, 3]]), "starting at 0"), (dict(cooling=cooling()), "either wall_C"),
                            (dict(wall_C=None, cooling=cooling(h_film=None)), "channels\\[0\\]: give either"), (dict(wall_C=None, cooling=cooling(diameter=8)), "unknown")):
        path.write_text(yaml.safe_dump(c | change))
        with pytest.raises(ValueError, match=message):
            load_case(path)
    path.write_text(yaml.safe_dump(c | dict(gate={"box": [[90, 0, 0], [95, 1, 1]]})))
    with pytest.raises(ValueError, match="no cell"):
        mesh(load_case(path))


def test_complete_run(case):
    """A polystyrene bar: the results agree with each other, and the files can be read by another program."""
    import meshio
    from moldsolve.case import finish, run
    path, c = case
    path.write_text(yaml.safe_dump(c))
    out = run(path, log=lambda *a: None)
    assert json.loads((path.parent / "results/bar.json").read_text())["cells"] == out["cells"] == 12 * 2 * 4
    assert out["modelled_fraction"] == 0.25 and out["solid_at_ejection"] == 1.0 and out["voxel_volume_ratio"] == pytest.approx(1.0)
    m, p = (meshio.read(path.parent / f"results/bar_{n}.vtu") for n in ("mould", "part"))
    assert len(m.cells[0].data) == out["cells"] and len(p.cells[0].data) == out["cells"] - 8
    assert p.points[:, 0].min() == pytest.approx(2.0) and p.points[:, 2].min() == pytest.approx(1.0) and p.points[:, 2].max() == pytest.approx(2.0)
    # Shrinkage: what the nodes do, the factor in the summary, and a third of the volumetric shrinkage are three ways to the same number.
    x, u = p.points, p.point_data["displacement_mm"]
    length = -100 * np.polyfit(x[:, 0], u[:, 0], 1)[0]
    volumetric = np.concatenate(m.cell_data["volumetric_shrinkage_percent"])[8:].mean()
    print(f"length {length:.3f} %, summary {out['mean_linear_shrinkage_percent']:.3f} %, volume {volumetric:.3f} %, thickness {-100 * np.polyfit(x[:, 2], u[:, 2], 1)[0]:.3f} %")
    assert abs(length - out["mean_linear_shrinkage_percent"]) < 0.05 and 0.1 < length < 0.8
    assert out["part_mass_g"] == pytest.approx(22 * 8 * 2e-3 / 0.955, rel=0.02)
    inside = out["contraction_in_mould_percent"]
    assert 0 < inside["x"] < length and 0 < inside["y"] and inside["z"] == 0
    run(path, warp=False, log=lambda *a: None)                              # in two parts: the same numbers
    again = finish(path, log=lambda *a: None)
    assert all(again[n] == pytest.approx(out[n], rel=1e-6) for n in ("mean_linear_shrinkage_percent", "warpage_max_um", "residual_stress_mises_max_MPa"))


def test_run_with_cooling(case):
    """The bar in a mould with two channels per half. The heat the mould takes up must be the heat the plastic has lost; both come from different solvers."""
    import meshio
    from moldsolve.case import run
    path, c = case
    path.write_text(yaml.safe_dump(c | dict(wall_C=None, cooling=cooling())))
    out = run(path, warp=False, log=lambda *a: None)
    m = out["mould"]
    assert m["heat_out_J"] == pytest.approx(m["heat_per_cycle_J"], rel=0.02) and 50 < m["surface_at_ejection_C"]["mean"] < m["surface_peak_C"]["mean"] < 80
    v = meshio.read(path.parent / "results/bar_mould.vtu")
    T, shrunk = (np.concatenate(v.cell_data[n]) for n in ("temperature_at_ejection_C", "volumetric_shrinkage_percent"))
    rho, Tg = 1 / 0.955e-3, 100.0                                           # kg/m^3 at room temperature; C
    lost = 24e-3 * 8e-3 * 2e-3 * rho * np.mean((1 - shrunk / 100) * (2289 * (220 - np.maximum(T, Tg)) + 1785 * (Tg - np.minimum(T, Tg))))
    print(f"mould {m['heat_per_cycle_J']:.2f} J, plastic {lost:.2f} J, surface {m['surface_peak_C']}")
    assert m["heat_per_cycle_J"] == pytest.approx(lost, rel=0.05)
    assert "NumberOfComponents" in (path.parent / "results/bar_tool.vtr").read_text()


def test_polyethylene_from_the_case_file(case):
    """Crystals, contact by pressure and an elastic solid, all from the files. The mould takes up the heat of crystallisation too, and the part shrinks by per cent, not by tenths."""
    import meshio
    from moldsolve.case import finish, load_case, run
    from moldsolve.materials import load_yaml, thermal
    from moldsolve.pvt import tait_from_yaml
    path, c = case
    material = "hdpe_m80064"
    c |= dict(material=str(material), wall_C=None, cooling=cooling(), h_wall=[[0, 1020], [100, 5384]])
    path.write_text(yaml.safe_dump(c))
    out = run(path, warp=False, log=lambda *a: None)
    v = meshio.read(path.parent / "results/bar_mould.vtu")
    T, shrunk, share = (np.concatenate(v.cell_data[n]).ravel() for n in ("temperature_at_ejection_C", "volumetric_shrinkage_percent", "crystallised_share"))
    doc = load_yaml(material)
    eos = tait_from_yaml(doc)
    _, (melt, solid) = thermal(doc, eos.b5)
    x = np.linspace(0, 1, 401)[:, None]
    warm = lambda f, a, b: (b - a) * f(a + (b - a) * x).mean(0)            # J/kg from a to b
    T = T + 273.15
    lost = 24e-3 * 8e-3 * 2e-3 / float(eos.v(0.0, 296.15)) * np.mean((1 - shrunk / 100) * (warm(melt, 414.0, 493.15) + 192e3 * share + warm(solid, T, 414.0)))
    print(f"mould {out['mould']['heat_per_cycle_J']:.1f} J, plastic {lost:.1f} J, crystallised {out['crystallised_share']}")
    # The mould is calculated first, without knowing how well the part gets packed: between all and nothing its density differs by 14 %.
    assert out["mould"]["heat_per_cycle_J"] == pytest.approx(lost, rel=0.08) and share.min() > 0.9
    again = finish(path, log=lambda *a: None)
    assert 1.0 < again["mean_linear_shrinkage_percent"] < 4.0 and any("no relaxation data" in r for r in again["remarks"])
    path.write_text(yaml.safe_dump(c | dict(h_wall=[[10, 1000], [0, 2000]])))
    with pytest.raises(ValueError, match="h_wall is either"):
        load_case(path)


def test_machine_settings_from_the_case_file(case):
    """Two gates of which one waits for the melt, a runner from a file of its own with hot walls, a speed profile and a switch-over: the numbers fit together."""
    from moldsolve.case import load_case, run
    path, c = case
    mm = 1e-3
    write_stl(path.parent / "runner.stl", box((-4 * mm, -4 * mm, 0), (0, 4 * mm, 2 * mm)))
    c |= dict(stl=["bar.stl", "runner.stl"], cell_mm=[1.0, 1.0, 0.5], gate=None, gates=[{"box": [[-4, -4, 0], [-3, 4, 2]]}, {"box": [[10, -4, 0], [11, 4, 2]], "opens_when_reached": True}], cut_off={"stl": "runner.stl"},
              wall_regions=[{"stl": "runner.stl", "wall_C": 220}], fill_time_s=None, flow_cm3_s=[[0, 0.5], [0.5, 1.0]], switch_over={"filled": 0.9})
    path.write_text(yaml.safe_dump(c))
    out = run(path, warp=False, log=lambda *a: None)
    h = out["history"]
    fraction, flow = (np.array(h["fill"][n]) for n in ("fraction", "flow"))
    assert out["status"] == "ok" and out["filled"] > 0.999 and 0.9 <= np.interp(out["switch_over_s"], h["fill"]["t"], fraction) < 0.97
    before = np.array(h["fill"]["t"]) <= out["switch_over_s"]
    assert flow[before].max() * 4 == pytest.approx(1e-6, rel=1e-3) and 0.5e-6 < flow[0] * 4 < 0.6e-6           # a quarter is modelled
    assert 5 < out["gate_frozen_s"] < 20                            # the runner stays hot, the part next to it does not
    assert out["part_mass_g"] == pytest.approx(24 * 8 * 2e-3 / 0.955, rel=0.02) and out["shot_mass_g"] > 1.1 * out["part_mass_g"]
    area = 28e-3 * 8e-3
    assert 0.3 * 4e7 * area < 1e3 * out["clamp_force_max_kN"] < 1.02 * 4e7 * area                                                # at most the holding pressure on the whole area
    for change, message in ((dict(gates=None), "either gate or gates"), (dict(gates=[{"box": [[0, 0, 0], [1, 1, 1]], "opens_s": 1}]), "open from the start"), (dict(switch_over={}), "at least one of"),
                            (dict(flow_cm3_s=[[0.5, 1], [0, 1]]), "in order")):
        path.write_text(yaml.safe_dump(c | change))
        with pytest.raises(ValueError, match=message):
            load_case(path)


def test_short_shot_is_reported(case):
    from moldsolve.case import run
    path, c = case
    path.write_text(yaml.safe_dump(c | dict(pressure_limit_MPa=0.5)))
    out = run(path, log=lambda *a: None)
    assert out["status"] == "short shot" and out["filled"] < 0.99 and any("short shot" in r for r in out["remarks"]) and "part_mass_g" not in out


def test_vtr_order(tmp_path):
    """x runs fastest in the file."""
    import base64
    import xml.etree.ElementTree as ET
    from moldsolve.vtk import write_vtr
    a = np.arange(24).reshape(2, 3, 4)
    write_vtr(tmp_path / "a.vtr", [np.arange(n + 1.0) for n in a.shape], {"a": a})
    root = ET.parse(tmp_path / "a.vtr").getroot()
    raw = base64.b64decode(root.find(".//CellData/DataArray").text)
    assert root.find(".//Piece").get("Extent") == "0 2 0 3 0 4" and (np.frombuffer(raw[8:], "<i8") == [a[i, j, k] for k in range(4) for j in range(3) for i in range(2)]).all()


@pytest.mark.parametrize("degrees", [0, 5, 20, 45, 70])
def test_direction_across_a_slab(degrees):
    a, nt, size = np.radians(degrees), 8, 64
    x, _, z = np.meshgrid(*(np.arange(n) + 0.5 for n in (size, 3, size)), indexing="ij")
    across, along = -(x - 32.1) * np.sin(a) + (z - 32.1) * np.cos(a), (x - 32.1) * np.cos(a) + (z - 32.1) * np.sin(a)
    part = (abs(across) < nt / 2) & (abs(along) < 27)
    A = across_wall(part, Spacing(1.0, 1.0, 1.0, (False, False, True, True, False, False)))[..., part & (abs(along) < 15)]
    n = np.array([-np.sin(a), 0.0, np.cos(a)])
    off = np.degrees(np.arccos(np.sqrt(np.clip(np.einsum("abc,a,b->c", A, n, n), 0, 1))))
    print(f"slab at {degrees} degrees: wall direction off by {off.mean():.1f} on average, {off.max():.1f} at most")
    assert off.max() < 6 and np.allclose((A**2).sum((0, 1)), 1)


def test_direction_across_ribs_and_flat_cells():
    """Ribs and floors have their own directions; flat cells and symmetry planes do not matter."""
    tray = np.zeros((40, 30, 14), bool)
    tray[:, :, :4] = tray[:4] = tray[20:23, :, :10] = True
    A = across_wall(tray, Spacing(1.0, 1.0, 1.0))
    assert (A[2, 2, 6:18, :, :4] == 1).all() and (A[0, 0, :4, :, 5:] == 1).all() and (A[0, 0, 20:23, :, 5:10] == 1).all()
    A = across_wall(np.ones((60, 12, 24), bool), Spacing(5e-3, 5e-3, 5e-5, (False, False, True, False, True, False)))
    assert (A[2, 2] == 1).all() and np.count_nonzero(A) == A[2, 2].size


def test_directions_where_walls_meet():
    """A box without a lid, half of it modelled. In an upright edge all straight runs lead along a wall, and the shortest is the height of the box, not a thickness."""
    p = np.ones((60, 30, 24), bool)
    p[4:-4, :-4, 4:] = False
    A = across_wall(p, Spacing(1.0, 1.0, 1.0, (False, False, True, False, False, False)))
    assert np.allclose(A[0, 0] + A[1, 1] + A[2, 2], p) and not A[~np.eye(3, dtype=bool)].any()
    assert (A[0, 0, :4, :24, 6:] == 1).all() and (A[1, 1, 8:-8, -4:, 6:] == 1).all() and (A[2, 2, 8:-8, :24, :4] == 1).all()
    edge = A[..., -4:, -4:, 8:-2]
    assert not edge[2, 2].any() and np.allclose(edge[0, 0], (np.tri(4) - 0.5 * np.eye(4))[..., None])          # one wall goes over into the other along the diagonal


def test_directions_in_rods_and_blocks():
    g = Spacing(1.0, 1.0, 1.0)
    rod, block = across_wall(np.ones((5, 30, 6), bool), g), across_wall(np.ones((6, 6, 7), bool), g)
    assert (rod[0, 0] == 0.5).all() and (rod[2, 2] == 0.5).all() and not rod[1].any() and np.allclose(block, np.eye(3)[..., None, None, None] / 3)
    rod = across_wall(np.ones((3, 1, 4), bool), Spacing(1.0, 1.0, 1.0, (True, False, True, True, True, False)))          # endless along y, a quarter of the section
    assert (rod[0, 0] == 0.5).all() and (rod[2, 2] == 0.5).all()


def test_walls_that_can_contract_in_the_mould():
    """Where steel, a gate or another wall holds a wall, and where its ends are free."""
    def look(part, h=(1e-3, 1e-3, 1e-3), sym=(False,) * 6, gate=None):
        g = Spacing(*h, sym)
        c = columns(part, g, gate)
        assert len(c.start) == len(c.normal) + 1 and c.start[-1] == len(c.cells) == len(set(c.cells)) and len(c.row) == c.row_start[-1] == sum(((c.free >> a) & 1).sum() for a in range(3))
        return holds(part, g), c
    empty = lambda *n: np.zeros(n, bool)
    plate = empty(30, 14, 6)
    plate[2:28, :12, 1:5] = True
    gate = empty(*plate.shape)
    gate[2, :4] = True
    held, c = look(plate, (1e-3, 1e-3, 2.5e-4), (False, False, True, False, False, False), gate & plate)
    assert not held.any() and len(c.normal) == 26 * 12 and (c.free == 3).all() and (c.faces == 2).all() and c.anchor.sum() == 4
    assert sorted(c.row_ends[c.row_axis == 0]) == [3] * 12 and sorted(c.row_ends[c.row_axis == 1]) == [2] * 26         # the plane of symmetry does not move
    assert (np.diff(c.row[c.row_start[0]:c.row_start[1]]) > 0).all()
    tub = empty(32, 32, 24)
    tub[2:30, 2:30, 2:22] = True
    tub[5:27, 5:27, 5:] = False
    held, c = look(tub)
    assert held.tolist() == [[True, True, False]] and (c.free == 4).all() and (c.row_ends == 2).all()                       # round its core only the height is free, from the floor to the rim
    angle = empty(32, 12, 24)
    angle[2:30, 2:10, 2:5] = angle[2:5, 2:10, 2:22] = True
    held, c = look(angle)
    assert not held.any() and set(c.row_ends[c.row_axis == 0]) == set(c.row_ends[c.row_axis == 2]) == {2} and set(c.row_ends[c.row_axis == 1]) == {3}                      # each leg is a hook for the other
    with_hole = plate.copy()
    with_hole[12:18, 4:8] = False
    assert look(with_hole)[0].tolist() == [[True, True, False]]
    block = empty(20, 20, 20)
    block[4:16, 4:16, 4:16] = True
    assert len(look(block)[1].normal) == 0 and len(look(empty(5, 5, 5))[1].cells) == 0
