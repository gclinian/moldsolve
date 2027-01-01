"""The search for the best settings: on functions whose optimum is known, and with real runs."""
import json

import numpy as np
import pytest

from moldsolve.optimise import Surface, propose


def search(f, g, d, runs, batch, seed):
    """Lowest f with g <= 0 on the unit cube; f is nan where a run fails."""
    rng = np.random.default_rng(seed)
    from scipy.stats import qmc
    x = qmc.Sobol(d, seed=seed).random(2 * d + 2)
    while len(x) < runs:
        x = np.vstack([x, propose(x, [f(q) for q in x], [(np.array([g(q) if np.isfinite(f(q)) else np.nan for q in x]), 0.0)], min(batch, runs - len(x)), rng)])
    ok = [f(q) for q in x if g(q) <= 0 and np.isfinite(f(q))]
    return min(ok)


def test_surface_goes_through_what_is_known():
    rng = np.random.default_rng(0)
    f = lambda x: 3 + np.sin(4 * x[:, 0]) + 0.3 * x[:, 1]
    x, q = rng.random((25, 2)), rng.random((200, 2))
    s = Surface(x, f(x))
    m, sd = s(q)
    assert np.abs(s(x)[0] - f(x)).max() < 0.02 and np.sqrt(((m - f(q)) ** 2).mean()) < 0.05 and s.length[0] < s.length[1]
    assert (np.abs(m - f(q)) < 4 * sd + 0.01).mean() > 0.95


@pytest.mark.parametrize("batch", (1, 4))
def test_finds_the_best_allowed_point(batch):
    """A bowl whose lowest point is not allowed, beside a corner in which runs fail. The best allowed value is 0.2^2 / 2 = 0.02; 22 points at random come to about 0.05."""
    f = lambda q: np.nan if q[0] > 0.9 and q[1] > 0.9 else (q[0] - 0.3) ** 2 + (q[1] - 0.4) ** 2 + 0.05 * np.sin(1.0)
    g = lambda q: 0.9 - q[0] - q[1]                                                        # 0.3 + 0.4 is 0.2 short of it
    exact = 0.02 + 0.05 * np.sin(1.0)
    found = [search(f, g, 2, 22, batch, seed) - exact for seed in range(3)]
    print("above the best allowed value:", np.round(found, 5))
    assert min(found) > -1e-9 and max(found) < 2e-3


def test_requirement_without_a_value():
    """Where it is not met, a run may have no value at all for a requirement, e.g. no time of freezing. That counts as not met, and the search goes on."""
    f, g = lambda q: (q[0] - 0.3) ** 2, lambda q: 0.5 - q[0] if q[0] > 0.4 else np.nan
    assert search(f, g, 1, 12, 2, 0) - 0.04 < 2e-3
    x = np.linspace(0, 1, 4)[:, None]
    assert propose(x, [f(q) for q in x], [(np.full(4, np.nan), 1.0)], 2, np.random.default_rng(0)).shape == (2, 1)              # never met


def test_optimise_a_case(tmp_path, capfd):
    """Packing pressure for a shrinkage of at least 0.3 %, as high as possible without less: the answer must lie where the shrinkage is 0.3 %, and a second call calculates nothing again."""
    import os

    import yaml

    from moldsolve.cli import main
    from moldsolve.shape import box, write_stl
    write_stl(tmp_path / "plate.stl", box((0, 0, 0), (12e-3, 4e-3, 2e-3)))
    (tmp_path / "plate.yaml").write_text(yaml.safe_dump(dict(stl="plate.stl", cell_mm=[1.0, 1.0, 0.25], gate={"box": [[0, 0, 0], [1, 4, 2]]}, material="ps_678e", melt_C=220, wall_C=50, h_wall=3000, fill_time_s=0.5, pack_pressure_MPa=30, pack_time_s=8, eject_s=12,
                                                                 numerics={"dt_max": 0.3})))
    args = ["optimise", str(tmp_path / "plate.yaml"), "--between", "pack_pressure_MPa=[10, 90]", "--goal=-part_mass_g", "--require", "mean_linear_shrinkage_percent>=0.3", "--runs", "10", "--jobs", "2", "--threads", "2", "--device", "cpu", "--json"]
    assert main(args) == 0
    said = json.loads(capfd.readouterr().out)
    best = said["best"]
    assert said["runs"] <= 10 and 0.3 <= best["mean_linear_shrinkage_percent"] < 0.315 and 15 < best["change"]["pack_pressure_MPa"] < 85 and set(said["around_the_best"]) == {"pack_pressure_MPa"}
    stamps = [os.stat(r["result"]).st_mtime_ns for r in said["rows"]]
    assert main(args) == 0 and json.loads(capfd.readouterr().out)["best"] == best and stamps == [os.stat(r["result"]).st_mtime_ns for r in said["rows"]]
    for change, word in ((["--between", "melt_C=[240, 210]"], "[low, high]"), (["--between", "melt_C=[20, 210]"], "above the solidification"), (["--goal", "warp"], "no result")):
        assert main(args + change) == 2 and word in capfd.readouterr().out
