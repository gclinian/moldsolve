"""Weld lines, air traps, wall thickness and missing volume, on fields for which the answer is known."""
import numpy as np
import pytest

from moldsolve.grid import Spacing
from moldsolve.results import air_traps, missing_depth, sealed, thickness, weld_lines

G = Spacing(1e-3, 1e-3, 1e-3, (False,) * 6)


def fronts(meeting, n=(40, 40, 4)):
    """Two flat fronts that meet at x = n/2, each turned away from the x axis by half the meeting angle."""
    half = np.radians(meeting) / 2
    v = np.zeros((*n, 3))
    left = np.arange(n[0])[:, None, None] < n[0] // 2
    v[..., 0], v[..., 1] = np.where(left, np.cos(half), -np.cos(half)), np.sin(half)
    return v


@pytest.mark.parametrize("meeting", [0, 30, 60, 90, 120, 150])
def test_angle_of_a_weld_line(meeting):
    angle = weld_lines(np.ones((40, 40, 4), bool), fronts(meeting), G)
    inner = angle[:, 8:-8]
    found = np.unique(np.argwhere(np.isfinite(inner))[:, 0])
    print(meeting, found, np.nanmean(inner) if len(found) else None)
    if meeting > 135:
        assert not len(found)                                       # a meld line
    else:
        assert set(found) == {19, 20} and np.nanmax(np.abs(inner - meeting)) < 1


def test_no_weld_line_in_plain_flow():
    """Flow side by side, flow that spreads out, and the fountain from the middle to the walls."""
    part = np.ones((40, 40, 4), bool)
    x, y = np.meshgrid(np.arange(40) + 0.5, np.arange(40) - 19.5, indexing="ij")
    spread = np.stack([x, y, 0 * x], -1)[:, :, None] * np.ones((1, 1, 4, 1))
    fountain = np.zeros((40, 40, 4, 3))
    fountain[..., 0], fountain[..., 2] = 1.0, np.array([-0.5, -0.2, 0.2, 0.5])
    shear = np.zeros((40, 40, 4, 3))
    shear[..., 0] = np.where(np.arange(40) < 20, 1.0, 3.0)[None, :, None]
    for v in (spread, fountain, shear):
        assert not np.isfinite(weld_lines(part, v, G)).any()


def test_weld_line_on_a_plane_of_symmetry():
    """The melt runs into its own mirror image."""
    v = np.zeros((20, 20, 4, 3))
    v[..., 0] = 1.0
    assert not np.isfinite(weld_lines(np.ones(v.shape[:3], bool), v, G)).any()
    angle = weld_lines(np.ones(v.shape[:3], bool), v, G._replace(sym=(False, True, False, False, False, False)))
    assert set(np.argwhere(np.isfinite(angle))[:, 0]) == {19} and np.nanmax(angle) < 1e-3


def test_air_traps():
    """Fill times with two places that fill last: in the middle of a region, and at the far end."""
    part = np.ones((40, 20, 4), bool)
    x, y = np.meshgrid(np.arange(40.0), np.arange(20.0), indexing="ij")
    t = x / 40 + 0.5 * np.exp(-((x - 15) ** 2 + (y - 10) ** 2) / 8)
    traps = air_traps(part, np.repeat(t[:, :, None], 4, 2), G, origin=(0.1, 0.0, 0.0))
    at = {tuple(np.round(1e3 * np.array(a.at[:2]), 0)) for a in traps}
    assert traps[0].time == pytest.approx(t.max()) and len(traps) == 2
    assert any(abs(a[0] - 140) <= 1 for a in at) and any(abs(a[0] - 115.5) <= 1 and abs(a[1] - 10.5) <= 1 for a in at)


def test_thickness_and_missing_depth():
    part = np.zeros((20, 20, 12), bool)
    part[:, :, :3] = part[8:10, :, :] = True                         # a plate of 3 mm with a rib of 2 mm
    d = thickness(part, G)
    assert (d[:6, :, :3] == 3e-3).all() and (d[8:10, :, 5:] == 2e-3).all() and (d[~part] == 0).all()
    half = thickness(part, G._replace(sym=(False, False, False, False, True, False)))
    assert (half[:6, :, :3] == 6e-3).all()
    void = np.where(part, 0.0, np.nan)
    void[3, 3, 1] = 0.06                                            # 6 % of one cell of the three in that line
    m = missing_depth(part, void, G)
    assert np.allclose(m[3, 3, :3], 0.06e-3) and m.sum() == pytest.approx(3 * 0.06e-3)


def test_when_the_gate_is_sealed():
    """A gate cell that stays hot, a land that closes at 3 s in its last open cell, a part that solidifies later."""
    part, gate, t, all_ = np.zeros((6, 3, 1), bool), np.zeros((6, 3, 1), bool), np.full((6, 3, 1), 8.0), np.ones((6, 3, 1), bool)
    part[3:], gate[0], t[0] = True, True, 20.0
    t[1, :, 0] = [1.0, 3.0, 2.0]
    assert sealed(all_, part, gate, t) == 3.0
    t[1, 1, 0] = np.nan                                             # never closes, but the part itself is solid at 8 s
    assert sealed(all_, part, gate, t) == 8.0
    t[:] = np.nan
    assert sealed(all_, part, gate, t) is None
