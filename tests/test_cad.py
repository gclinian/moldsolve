"""Parts from STEP files, made here with Gmsh's own CAD kernel: volume, orientation and unit."""
import numpy as np
import pytest

from moldsolve import shape, survey
from moldsolve.cad import read_cad

gmsh = pytest.importorskip("gmsh")


@pytest.fixture(scope="module")
def cup(tmp_path_factory):
    """A cup: a cylinder of 20 mm and 12 mm height with a bore of 17 mm down to 2 mm above the floor, a slot, a rounded outer edge, and a separate block that overlaps it."""
    f = tmp_path_factory.mktemp("cad") / "cup.step"
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    k = gmsh.model.occ
    gmsh.model.add("cup")
    body = k.addCylinder(0, 0, 0, 0, 0, 12, 10)
    k.cut([(3, body)], [(3, k.addCylinder(0, 0, 2, 0, 0, 12, 8.5)), (3, k.addBox(5, -1, 5, 10, 2, 10))])
    k.synchronize()
    edge = next(e for _, e in gmsh.model.getEntities(1) if gmsh.model.getType(1, e) == "Circle" and abs(k.getMass(1, e) - 20 * np.pi) < 1e-3 and abs(gmsh.model.getBoundingBox(1, e)[2]) < 1e-3)
    k.fillet([gmsh.model.getEntities(3)[0][1]], [edge], [1.0])
    k.addBox(8, 4, 4, 10, 3, 4)
    k.synchronize()
    volume = [k.getMass(3, t) for _, t in gmsh.model.getEntities(3)]
    gmsh.write(str(f))
    gmsh.finalize()
    return f, volume


def test_solids_become_closed_surfaces(cup):
    f, volume = cup
    t = read_cad(f)
    assert shape.volume(t) == pytest.approx(1e-9 * sum(volume), rel=1e-3) and survey._open_edges(t) == 0
    assert np.allclose([t.min((0, 1)), t.max((0, 1))], [[-0.01, -0.01, 0], [0.018, 0.01, 0.012]], atol=1e-5)
    x = (np.linspace(-9.97, 9.93, 41) * 1e-3,) * 2 + (np.linspace(0.05, 11.95, 25) * 1e-3,)
    X, Y, Z = np.meshgrid(*x, indexing="ij")
    R = np.hypot(X, Y)
    inside = shape.winding(t, *x) > 0
    sure = (np.abs(R - 8.5e-3) > 1e-4) & (np.abs(R - 1e-2) > 1e-4) & ((R < 8.9e-3) | (Z > 1.1e-3)) & ~((X > 4.9e-3) & (np.abs(Y) < 1.1e-3)) & ~((X > 7.9e-3) & (Y > 3.9e-3) & (Y < 7.1e-3))
    assert np.array_equal(inside[sure], ((R < 1e-2) & ((R > 8.5e-3) | (Z < 2e-3)))[sure]) and sure.mean() > 0.7


def test_the_unit_is_that_of_the_file(cup, tmp_path):
    f, volume = cup
    text = f.read_text()
    assert "SI_UNIT(.MILLI.,.METRE.)" in text
    (tmp_path / "cup.stp").write_text(text.replace("SI_UNIT(.MILLI.,.METRE.)", "SI_UNIT(.CENTI.,.METRE.)"))
    assert np.ptp(read_cad(tmp_path / "cup.stp")[..., 2]) == pytest.approx(0.12, rel=1e-4)
    with pytest.raises(ValueError, match="its own unit"):
        shape.read_surface(f, 25.4e-3)
    (tmp_path / "bad.step").write_text("not a STEP file")
    with pytest.raises(ValueError, match="bad.step"):
        read_cad(tmp_path / "bad.step")


def test_a_draft_from_a_step_file(cup):
    text, seen = survey.draft(cup[0], where=cup[0].parent)
    assert text.splitlines()[2].startswith("stl: cup.step") and "stl_unit_mm" not in text and seen["size_mm"] == [28, 20, 12]
