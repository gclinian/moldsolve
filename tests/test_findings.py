"""Places that are named in words: where a part cools slowest, how walls are bent, what is missing where walls meet or where the part is still melt at ejection. On shapes and fields with a known answer."""
import numpy as np
import pytest

from moldsolve import findings, results, shape
from moldsolve.case import _ended_early
from moldsolve.grid import Spacing
from moldsolve.materials import find, load_yaml
from moldsolve.pvt import tait_from_yaml
from moldsolve.viscoelastic import sets_at, solid_from_yaml
from moldsolve.warpage import release, voxel_mesh

mm, OPEN = 1e-3, (False,) * 6
ROD = (8 * 0.0736713) ** 0.5            # the middle of a square rod with an even source of heat: 0.0736713 q a2 / k


def test_slow_places_of_plates_and_rods():
    plate = shape.slow_to_cool(np.ones((60, 60, 8), bool), Spacing(1 * mm, 1 * mm, 0.25 * mm, OPEN))
    assert np.nanmax(plate) == pytest.approx(2 * mm, rel=2e-3)
    quarter = shape.slow_to_cool(np.ones((60, 12, 12), bool), Spacing(1 * mm, 0.25 * mm, 0.25 * mm, (False, False, True, False, False, True)))
    assert np.nanmax(quarter) == pytest.approx(6 * mm * ROD, rel=2e-3) and np.unravel_index(np.nanargmax(quarter), quarter.shape)[1:] == (0, 11)
    half = np.zeros((40, 12, 12), bool)
    half[:1] = True
    warm = shape.slow_to_cool(np.ones((40, 12, 12), bool), Spacing(1 * mm, 0.25 * mm, 0.25 * mm, OPEN), half)
    assert warm[20].max() == pytest.approx(3 * mm * ROD, rel=5e-3) and warm[0].max() > warm[20].max()              # the inlet does not count as a cold end


def test_a_boss_is_found_before_the_run(monkeypatch):
    surface = np.concatenate([shape.box((0, 0, 0), (60 * mm, 40 * mm, 2 * mm)), shape.box((20 * mm, 10 * mm, 1 * mm), (26 * mm, 16 * mm, 14 * mm))])
    v = shape.voxelise(surface, 0.5 * mm)
    first, *rest = findings.thick_places(v.part, v.g, v.origin)
    assert np.abs(np.array(first["at_mm"][:2]) - [23, 13]).max() < 0.5 and 3 < first["at_mm"][2] < 11 and first["cools_like_a_wall_of_mm"] == pytest.approx(6 * ROD, rel=0.03)
    assert all(x["cools_like_a_wall_of_mm"] < first["cools_like_a_wall_of_mm"] for x in rest)
    monkeypatch.setattr(findings, "MOST", v.part.sum() / 4)                             # on a coarser grid it is the same place
    again = findings.thick_places(v.part, v.g, v.origin)[0]
    assert np.abs(np.array(again["at_mm"][:2]) - [23, 13]).max() <= 1 and again["cools_like_a_wall_of_mm"] == pytest.approx(first["cools_like_a_wall_of_mm"], rel=0.05)


def test_missing_depth_where_walls_meet():
    """An upright corner of 2 mm walls, 16 mm high, in which 5 % of the plastic is missing everywhere: along the corner that adds up to 0.8 mm, but there is no more missing than in a wall of its thickness."""
    g, part = Spacing(0.5 * mm, 0.5 * mm, 0.5 * mm, OPEN), np.zeros((40, 40, 32), bool)
    part[:4] = part[:, :4] = True
    d = results.missing_depth(part, np.where(part, 0.05, np.nan), g)
    assert d[20, :4].max() == pytest.approx(0.05 * 2 * mm, rel=1e-6)
    assert 0.9 * 0.05 * 2 * mm < d[:4, :4].min() and d[:4, :4].max() < 1.3 * 0.05 * 2 * mm
    assert results.thickness(part, g)[:4, :4].max() < 1.3 * 2 * mm


@pytest.mark.parametrize("half", (False, True))
def test_a_wall_with_a_known_bend(half):
    """40 x 20 x 2 mm, bent by 50 um along x and -20 um along y, and tilted by 30 um along y; with and without a plane of symmetry at its low end in x."""
    g = Spacing(0.5 * mm, 0.5 * mm, 0.5 * mm, (half, False, False, False, False, False))
    part, origin = np.ones((80, 40, 4), bool), np.array([0.0 if half else -20 * mm, 5 * mm, 0.0])
    nodes, _, _ = voxel_mesh(part, g)
    x, y = (nodes[:, 0] / (40 * mm) if half else nodes[:, 0] / (20 * mm) - 1), nodes[:, 1] / (10 * mm) - 1
    left = np.zeros_like(nodes)
    left[:, 2] = 1e-6 * (7 - 50 * x**2 + 20 * y**2 + 15 * y)
    left[:, 0] = 1e-4                                                                   # along the wall: of no interest
    (w,) = [w for w in findings.bent_walls(part, g, origin, left) if w["normal_to"] == "z"]
    low, high = np.array(w["from_mm"]), np.array(w["to_mm"])                             # without the cells at a free edge; the numbers are for this piece
    assert np.abs(low - [0 if half else -20, 5, 0]).max() <= 0.5 and np.abs(high - [40 if half else 20, 25, 2]).max() <= 0.5
    a, b = (high - low)[0] / 40, (high - low)[1] / 20
    assert w["bow_um"] == pytest.approx({"x": 50 * a**2, "y": -20 * b**2}, abs=0.3) and w["tilt_um"] == pytest.approx({"y": 30 * b} if half else {"x": 0, "y": 30 * b}, abs=0.3)


def test_weld_lines_and_air_traps_as_places():
    g, angle = Spacing(0.5 * mm, 0.5 * mm, 0.5 * mm, OPEN), np.full((40, 40, 4), np.nan)
    angle[10, 5:25], angle[30, 30:34] = 20.0, 90.0
    a, b = findings.weld_lines(angle, np.where(np.isfinite(angle), 210.0, 250.0), g, (0, 0, 0))
    assert (a["from_mm"], a["to_mm"]) == ([5, 2.5, 0], [5.5, 12.5, 2]) and a["length_mm"] == pytest.approx((0.5**2 + 10**2 + 2**2) ** 0.5, rel=0.01) and (a["meeting_angle_deg"], a["front_temperature_C"], b["meeting_angle_deg"]) == (20, 210, 90)
    traps = [results.Trap((0, 0, 0.001 * i), 1 + 0.1 * i, 1) for i in range(4)] + [results.Trap((0.05, 0, 0), 1.2, 1)]
    places, count = findings.air_traps(traps, size=0.1)
    assert count == 2 and [p["at_mm"][0] for p in places] == [0, 50] and places[0]["closes_s"] == 1.3


def test_melt_at_ejection_does_not_pull_the_part_together():
    """A plate whose middle is still melt without pressure. When it sets outside the mould it fills only part of its place: that is a void, and the solid around it must not be pulled in."""
    doc = load_yaml(find("ps_678e"))
    eos, glass = tait_from_yaml(doc), solid_from_yaml(doc)
    g, part = Spacing(1 * mm, 1 * mm, 0.5 * mm, OPEN), np.ones((12, 12, 8), bool)
    T, set_at, room = np.full(part.shape, 330.0), sets_at(eos, glass), 296.0
    T[:, :, 2:6] = set_at + 50.0
    hot = T > set_at
    p_freeze = np.where(hot, np.nan, 0.0)
    packed = results.PackResult(T, np.zeros(part.shape), g.vol / np.where(hot, eos.v(0.0, T), eos.v(0.0, set_at)), p_freeze, None, void=np.zeros(part.shape), stress=np.zeros((*part.shape, 3, 3)))
    void = results.lacking(packed, g, float(eos.v(0.0, set_at)))
    assert (void[~hot] == 0).all() and np.allclose(void[hot], 1 - float(eos.v(0.0, set_at)) / eos.v(0.0, T[hot])) and 0.01 < void[hot].min() < 0.05
    before = release(part, g, packed, eos, glass, room)
    packed.void = void
    after = release(part, g, packed, eos, glass, room)
    assert np.abs(after.stress).max() < 0.02 * np.abs(before.stress).max()                # every cell now shrinks by the same
    pressed = results.PackResult(T, np.where(hot, 5e7, 0.0), np.where(hot, 1.05, 1.0) * g.vol / float(eos.v(0.0, set_at)), p_freeze, None, void=np.zeros(part.shape))
    assert (results.lacking(pressed, g, float(eos.v(0.0, set_at))) == 0).all()           # enough plastic under pressure: nothing is missing


def test_packing_that_ends_too_early():
    t, p = np.arange(0.0, 20.0, 0.5), np.where(np.arange(0.0, 20.0, 0.5) < 8, 50e6, 0.0)
    mass = np.where(t < 8, 1.0, 0.98)
    said = _ended_early(t, mass, p, 11.0, 1.0)
    assert "ends 8.5 s" in said and "at 12 s" in said and "2.00%" in said
    assert "not at ejection" in _ended_early(t, mass, p, None, 1.0)
    assert _ended_early(t, mass, p, 7.0, 1.0) is None and _ended_early(t, mass, np.full(len(t), 50e6), None, 1.0) is None
