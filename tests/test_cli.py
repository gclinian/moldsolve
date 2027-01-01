"""The command line, the survey of a part, questions to a result, and the tools for AI agents. The questions are asked about a run whose answers are known from its own files."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from moldsolve import materials, report, schema
from moldsolve.cli import main
from moldsolve.shape import box, write_stl

mm = 1e-3


def ask(capfd, *args):
    """Exit code and the JSON answer, which must be all there is on standard output."""
    code = main([*map(str, args), "--json"])
    return code, json.loads(capfd.readouterr().out)


@pytest.fixture(scope="module")
def part(tmp_path_factory):
    """A plate 24 x 8 x 2 mm with a tab 4 x 4 x 1 mm as gate, in two shells that overlap."""
    d = tmp_path_factory.mktemp("part")
    write_stl(d / "plate.stl", np.concatenate([box((0, -4 * mm, 0), (24 * mm, 4 * mm, 2 * mm)), box((-4 * mm, -2 * mm, 0), (1 * mm, 2 * mm, 1 * mm))]))
    return d


@pytest.fixture(scope="module")
def result(part):
    """Two runs, made by the command itself: as in the file, and with a hotter melt."""
    entries = dict(stl="plate.stl", cell_mm=[1.0, 1.0, 0.25], symmetry_mm={"y": 0.0}, gate={"box": [[-4, -2, 0], [-3, 2, 1]]}, cut_off={"box": [[-4, -2, 0], [0, 2, 1]]}, material="ps_678e", melt_C=220, wall_C=50, h_wall=3000,
                   fill_time_s=0.5, pack_MPa=[[0, 40], [10, 40]], eject_s=15, numerics={"dt_max": 0.3})
    (part / "plate.yaml").write_text(yaml.safe_dump(entries))
    assert main(["run", str(part / "plate.yaml"), "--quiet"]) == 0
    assert main([str(part / "plate.yaml"), "--quiet", "--set", "melt_C=235"]) == 0              # without the word run, as before
    return part / "results/plate.json"


def test_answers_are_json_and_nothing_else(part, result):
    """In a process of its own, with everything that Warp and compiled code may print."""
    env = os.environ | {"OMP_NUM_THREADS": "2"}
    go = lambda *a: subprocess.run([sys.executable, "-m", "moldsolve", *a], capture_output=True, text=True, env=env, cwd=part)
    r = go("run", "plate.yaml", "--json", "--name", "again")
    said = json.loads(r.stdout)
    assert r.returncode == 0 and said["ok"] and said["name"] == "again" and "filling" in r.stderr and "history" not in said and len(r.stdout) < 5000
    first = json.loads(result.read_text())
    assert said["part_mass_g"] == pytest.approx(first["part_mass_g"], rel=1e-3)
    assert all((part / f).is_file() for f in said["files"])
    assert "CUDA driver" not in r.stderr
    r = go("run", "missing.yaml", "--json")
    assert r.returncode == 2 and json.loads(r.stdout) == {"ok": False, "error": "input", "problems": [{"at": "", "problem": "there is no file missing.yaml"}]}
    r = go("run", "missing.yaml")
    assert r.returncode == 2 and r.stdout == "" and "missing.yaml" in r.stderr
    r = go("run", "plate.yaml", "--json", "--set", "numerics.dt_max=0.3", "--warp-only", "--name", "never")
    assert r.returncode == 2 and "--no-warp" in json.loads(r.stdout)["problems"][0]["problem"]


def test_all_problems_at_once(part, capfd):
    path = part / "wrong.yaml"
    path.write_text("stl: plate.stl\ncell_mm: 0\ngate: {box: [[0, 0, 0], [1, 1]]}\nmateriel: ps_678e\nmelt_C: 1e2x\nwall_C: 50\nh_wall: 3e3\nfill_time_s: 1\neject_s: null\npack_MPa: [[0, 1, 2]]\n")
    code, said = ask(capfd, "check", path)
    at = {p["at"]: p["problem"] for p in said["problems"]}
    assert code == 2 and not said["ok"]
    assert set(at) == {"cell_mm", "gate.box[1]", "materiel", "melt_C", "h_wall", "eject_s", "pack_MPa[0]", "material"}
    assert "did you mean material?" in at["materiel"] and "3.0e+3" not in at["melt_C"] and "YAML reads" in at["h_wall"] and at["eject_s"].startswith("missing")
    path.write_text("stl: [1, 2\n")
    assert "not valid YAML" in ask(capfd, "check", path)[1]["problems"][0]["problem"]
    path.write_text("just text\n")
    assert "not a case file" in ask(capfd, "check", path)[1]["problems"][0]["problem"]


@pytest.mark.parametrize("change, at, word", [
    (["material=abs"], "material", "abs_novodur_p2x"), (["material=pc"], "material", "viscosity"), (["material=water"], "material", "coolant"), (["melt_C=80"], "melt_C", "100 C"), (["wall_C=120"], "wall_C", "100 C"), (["pack_pressure_MPa=40"], "", "both are given"), (["pack_MPa=null", "pack_pressure_MPa=40"], "pack_time_s", "go together"),
    (["stl=no.stl"], "stl", "no.stl"), (["gate.box=[[1,0,0],[0,1,1]]"], "gate.box", "lower"), (["gate.box=[[50,0,0],[60,1,1]]"], "gate", "from [-4, 0, 0] to [24, 4, 2] mm"), (["eject_s=0.2"], "eject_s", "later"),
    (["fill_time_s=null"], "", "neither"), (["flow_cm3_s=3"], "", "both"), (["gate.radius=3"], "gate", "either"), (["gates[0].box=1"], "gates[0].box", "cannot be set")])
def test_what_is_wrong_and_where(part, result, capfd, change, at, word):
    code, said = ask(capfd, "check", part / "plate.yaml", *(x for c in change for x in ("--set", c)))
    assert code == 2 and [p["at"] for p in said["problems"]] == [at] and word in said["problems"][0]["problem"], said


def test_inspect_finds_what_was_built(part, capfd):
    code, s = ask(capfd, "inspect", part / "plate.stl")
    assert code == 0 and s["size_mm"] == [28, 8, 2] and s["low_corner_mm"] == [-4, -4, 0] and s["volume_cm3"] == pytest.approx(0.4, rel=0.01) and s["pieces"] == 1
    assert s["wall_thickness_mm"]["median"] == pytest.approx(2, rel=0.03) and s["wall_thickness_mm"]["thinnest_1pct"] == pytest.approx(1, rel=0.03) and s["walls_normal_to"]["z"] > 0.9
    assert s["symmetric_about_mm"] == {"y": 0}
    f = s["outer_faces"][0]
    assert f["side"] == "x_min" and f["area_mm2"] == pytest.approx(4, rel=0.03) and f["from_mm"] == [-4, -2, 0] and f["to_mm"] == [-4, 2, 1] and f["same_section_up_to_mm"] == 0
    assert ask(capfd, "inspect", part / "plate.stl", "--unit", 25.4)[1]["size_mm"] == pytest.approx([711.2, 203.2, 50.8])
    assert any("inches" in n for n in ask(capfd, "inspect", part / "plate.stl", "--unit", 0.1)[1]["notes"])
    assert not any("edges" in n for n in s["notes"])
    cube = box((0, 0, 0), (9 * mm, 9 * mm, 9 * mm))
    write_stl(part / "open.stl", cube[1:])                                  # without half of its lower face
    code, s = ask(capfd, "inspect", part / "open.stl")
    assert code == 2 and "not closed" in s["problems"][0]["problem"]
    write_stl(part / "open.stl", cube[:-1])                                 # of a vertical one: the grid does not see it
    code, s = ask(capfd, "inspect", part / "open.stl")
    assert code == 0 and s["volume_cm3"] == pytest.approx(0.729, rel=1e-3) and any("3 edges" in n for n in s["notes"])


def test_thickness_of_an_inclined_wall():
    """A plate of 2 mm turned by 30 degrees: 2 mm, not the longer way along an axis of the grid."""
    from moldsolve.survey import inspect
    import tempfile
    t, a = box((-20 * mm, -10 * mm, -1 * mm), (20 * mm, 10 * mm, 1 * mm)), np.radians(30)
    t = t @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    with tempfile.TemporaryDirectory() as d:
        write_stl(f"{d}/a.stl", t)
        s = inspect(f"{d}/a.stl")
    assert s["wall_thickness_mm"]["median"] == pytest.approx(2, rel=0.1) and s["walls_normal_to"]["inclined"] > 0.9


def test_draft_can_be_filled_in_and_checked(part, capfd):
    """What `new` suggests in its comments is a working case once the values that only a person knows are there."""
    import re
    path = part / "draft.yaml"
    code, s = ask(capfd, "new", part / "plate.stl", "-o", path, "--set", "material=ps_678e")
    assert code == 0 and s["to_fill_in"] == ["gate", "melt_C", "wall_C", "h_wall", "fill_time_s", "pack_MPa", "eject_s"]
    assert ask(capfd, "new", part / "plate.stl", "-o", path)[0] == 2                            # does not overwrite
    code, said = ask(capfd, "check", path)
    assert code == 2 and {p["at"] for p in said["problems"]} == {"", "melt_C", "h_wall", "eject_s"} and any("give either pack_MPa or pack_pressure_MPa" in p["problem"] for p in said["problems"])
    text = path.read_text()
    region = re.search(r"#   x_min.*?(\{box.*\})", text).group(1)
    text = re.sub(r"(?m)^gate: null", f"gate: {region}", text)
    text = re.sub(r"(?m)^# (symmetry_mm|cut_off)", r"\1", text)
    for k, v in dict(melt_C=220, wall_C=50, h_wall=3000, fill_time_s=0.5, pack_MPa=[[0, 40], [10, 40]], eject_s=15).items():
        text = text.replace(f"{k}: null", f"{k}: {v}")
    path.write_text(text)
    code, said = ask(capfd, "check", path)
    assert code == 0 and said["ready"] and said["modelled_fraction"] == 0.5 and said["cells_across"] == {"thinnest_5pct_of_the_part": 4, "gate": 2} and said["cut_off_share"] == pytest.approx(16 / 400, rel=0.1) and said["volume_cm3"] == pytest.approx(0.4, rel=0.01)


def test_questions_about_a_result(result, capfd):
    """Against the files of the run itself."""
    summary = json.loads(result.read_text())
    with np.load(str(result).replace(".json", "_fields.npz")) as z:
        d = dict(z)
    x = d["origin_mm"] + (np.argwhere(d["cavity"]) + 0.5) * d["spacing_mm"]
    solid = d["cell_solid_after_s"]
    _, s = ask(capfd, "query", result)
    assert {"fill_time_s", "von_mises_MPa", "warpage_um", "displacement_y_um"} <= {f["field"] for f in s["fields"]} and all(f["meaning"] for f in s["fields"])
    _, s = ask(capfd, "query", result, "solid_after_s")
    i = int(np.nanargmax(solid))
    assert s["max"] == pytest.approx(solid[i], rel=1e-4) and np.abs(s["max_at_mm"] - x[i]).max() < 1e-3 and s["percentiles"]["50"] == pytest.approx(np.nanpercentile(solid, 50), rel=1e-4)
    _, s = ask(capfd, "query", result, "warpage_um")
    assert s["max"] == pytest.approx(summary["warpage_max_um"], rel=1e-4)
    # a place, the same place behind the plane of symmetry, and one outside
    _, s = ask(capfd, "query", result, "solid_after_s", "--at=10.2,1.3,0.9", "--at=10.2,-1.3,0.9", "--at", "10,0,5")
    here = solid[np.abs(x - [10.5, 1.5, 0.875]).sum(1).argmin()]
    assert s["places"][0]["value"] == s["places"][1]["value"] == pytest.approx(here, rel=1e-4) and s["places"][2]["value"] is None and s["places"][2]["nearest_is_mm_away"] > 3
    _, s = ask(capfd, "query", result, "displacement_y_um", "--at=10,4,0", "--at=10,-4,0")
    assert s["places"][0]["value"] == -s["places"][1]["value"] != 0
    _, s = ask(capfd, "query", result, "displacement_x_um", "--line", "0,2,1", "24,2,1", "--points", 7)
    v = np.array(s["values"])
    assert s["distance_mm"] == [0, 4, 8, 12, 16, 20, 24] and (np.diff(v) < 0).all() and (v[0] - v[-1]) / 24e3 * 100 == pytest.approx(summary["mean_linear_shrinkage_percent"], abs=0.1)
    _, s = ask(capfd, "query", result, "solid_after_s", "--top", 3, "--box", "5,0,0", "20,4,2")
    top = np.array([q["at_mm"] for q in s["highest"]])
    inside = (x >= [5, 0, 0]).all(1) & (x <= [20, 4, 2]).all(1)
    assert s["highest"][0]["value"] == pytest.approx(solid[inside].max(), rel=1e-4) and np.linalg.norm(top[0] - top[1]) >= s["at_least_mm_apart"]
    _, s = ask(capfd, "query", result, "displacement_y_um", "--at", "-3.5,-1,0.5", "--line", "-4,-1,0.5", "-1,-1,0.5", "--points", 4)            # argparse would take them for options
    assert s["places"][0]["nearest_is_mm_away"] > 0 if "nearest_is_mm_away" in s["places"][0] else s["places"][0]["value"]
    _, s = ask(capfd, "query", result, "solid_after_s", "--line", "-3.5,-1,0.5", "-.5,-1,0.5", "--points", 4)
    assert s["distance_mm"] == [0, 1, 2, 3] and all(s["values"])
    limit = float(np.nanpercentile(solid, 80))
    _, s = ask(capfd, "query", result, "solid_after_s", "--above", limit)
    assert s["share_of_the_cells_with_a_value"] == pytest.approx((solid > limit).sum() / np.isfinite(solid).sum(), rel=1e-4) and sum(r["cells"] for r in s["largest"]) >= (solid > limit).sum() - 7 * s.get("left_out_with_less_than_8_cells", 0)
    assert np.prod(np.array(s["largest"][0]["high_corner_mm"]) - s["largest"][0]["low_corner_mm"]) >= s["largest"][0]["volume_mm3"] - 1e-6
    _, s = ask(capfd, "query", result, "--history")
    assert "gate_pressure_MPa" in s["histories"] and all(s["histories"].values())
    _, s = ask(capfd, "query", result, "--history", "gate_pressure_MPa", "--points", 12)
    assert len(s["time_s"]) <= 14 and s["max"] == pytest.approx(40, rel=0.01) and s["time_s"][-1] == pytest.approx(15, rel=0.01)
    code, s = ask(capfd, "query", result, "warpage")
    assert code == 2 and "did you mean warpage_um?" in s["problems"][0]["problem"]


def test_comparison(result, capfd):
    other = result.with_name("plate_melt235.json")
    _, s = ask(capfd, "compare", result, other)
    a, b = (json.loads(f.read_text()) for f in (result, other))
    assert s["different_input"] == {"melt_C": [220, 235]} and "cells" in s["same"]
    q = s["results"]["injection_pressure_max_MPa"]
    assert q["change"] == pytest.approx(b["injection_pressure_max_MPa"] - a["injection_pressure_max_MPa"], rel=0.01) and q["change"] < 0 and q["unit"] == "MPa" and "change_percent" not in s["results"]["hottest_C"]
    assert any("rigid" in x for x in s["remarks_on_all"]) and s["remarks_on_each"] == [[], []]
    _, s = ask(capfd, "compare", result, other, result)
    assert s["results"]["injection_pressure_max_MPa"]["change"] == [q["change"], 0] and s["results"]["injection_pressure_max_MPa"]["change_percent"][1] == 0


def test_what_the_summary_says_about_places(result, capfd):
    """Against the fields of the run."""
    s = json.loads(result.read_text())
    _, top = ask(capfd, "query", result, "solid_after_s", "--top", 1, "--box", "0,0,0", "24,4,2")
    assert s["last_to_solidify"][0]["solid_after_s"] == pytest.approx(top["highest"][0]["value"], rel=1e-3)
    _, top = ask(capfd, "query", result, "missing_depth_um", "--top", 1, "--box", "0,0,0", "24,4,2")
    assert s["deepest_sinks"][0]["missing_depth_um"] == pytest.approx(top["highest"][0]["value"], rel=1e-2) and s["missing_depth_max_um"] == pytest.approx(top["highest"][0]["value"], rel=1e-3)
    (w,) = [w for w in s["walls"] if w["normal_to"] == "z"]
    _, line = ask(capfd, "query", result, "warpage_z_um", "--line", "0,0.5,1", "24,0.5,1", "--points", 25)
    z = np.array(line["values"])
    assert w["bow_um"]["x"] == pytest.approx(z[12] - (z[0] + z[-1]) / 2, abs=0.35 * np.ptp(z)) and s["air_trap_count"] >= len(s["air_traps"]) >= 1


def test_too_early_and_too_short(part, result, capfd):
    """Ejection while the middle is melt, and packing that ends at once: check says so before, the run says so after, and the stress does not jump."""
    hasty = ("--set", "eject_s=5", "--set", "pack_MPa=[[0,40],[0.5,40],[0.6,0]]", "--set", "mould_compliance_um_per_MPa=0")
    _, c = ask(capfd, "check", part / "plate.yaml", *hasty)
    assert any("until it is solid" in r and "ejected after 5 s" in r for r in c["remarks"]) and any("will flow back" in r for r in c["remarks"]) and not any("rigid" in r for r in c["remarks"])
    first = json.loads(result.read_text())
    assert c["slowest_places"][0]["solid_after_about_s"] == pytest.approx(first["last_to_solidify"][0]["solid_after_s"], rel=0.3)
    assert c["gate_solid_after_at_least_s"] < 1.2 * first["gate_frozen_s"]
    _, r = ask(capfd, "run", part / "plate.yaml", "--quiet", "--name", "hasty", *hasty)
    assert r["solid_at_ejection"] < 1 and r["last_to_solidify"][0]["solid_after_s"] is None and r["last_to_solidify"][0]["temperature_at_ejection_C"] > 100
    assert any("still melt at ejection, hottest at" in x for x in r["remarks"]) and any("flows back out" in x for x in r["remarks"]) and not any("rigid" in x for x in r["remarks"])
    assert r["missing_depth_max_um"] > first["missing_depth_max_um"] and r["residual_stress_mises_max_MPa"] < 2 * first["residual_stress_mises_max_MPa"]


def test_everything_is_explained(result):
    """Every number of a run has a unit and a meaning, and every field."""
    summary = json.loads(result.read_text())
    assert not set(summary) - set(schema.RESULTS)
    with np.load(str(result).replace(".json", "_fields.npz")) as z:
        assert not {n[5:] for n in z if n.startswith(("cell_", "node_"))} - {*report.FIELDS, *report.NODAL}


def test_schema_describes_every_entry(capfd):
    def walk(x, at=""):
        for k, v in x.get("properties", {}).items():
            assert v.get("description") or k in "xyz" or at.endswith("switch_over"), f"{at}.{k} has no description"
            walk(v, f"{at}.{k}")
            walk(v.get("items", {}), f"{at}.{k}")
    s = ask(capfd, "schema")[1]
    walk(s)
    assert s["required"] == ["stl", "cell_mm", "material", "melt_C", "h_wall", "eject_s"] and {"oneOf": [{"required": ["pack_MPa"]}, {"required": ["pack_pressure_MPa"]}]} in s["allOf"] and s["properties"]["room_C"]["default"] == 23.0


def test_wrong_words_are_answered_in_json_too(capfd):
    for args, hint in ((("frobnicate",), "query"), (("run",), "case"), (("query", "a.json", "b", "--at", "1,2"), "x,y,z"), (("picture", "a.json", "b", "--section", "q=1"), "axis=mm")):
        code, said = ask(capfd, *args)
        assert code == 2 and not said["ok"] and hint in said["problems"][0]["problem"], said


def test_study(part, result, capfd, tmp_path):
    """Two values of two entries: the runs are those of the same changes made by hand, and a second call repeats none of them."""
    args = ("study", part / "plate.yaml", "--vary", "melt_C=[220.0, 235]", "--vary", "pack_MPa=[[[0, 20], [10, 20]]]", "--jobs", 2, "--threads", 2, "--device", "cpu", "--best", "mean_linear_shrinkage_percent", "--require", "part_mass_g>0.1")
    code, said = ask(capfd, *args)
    assert code == 0 and [r["change"] for r in said["rows"]] == [{}, {"melt_C": 235}, {"pack_MPa": [[0, 20], [10, 20]]}]                  # 220 is the value of the case
    base, hot, low = said["rows"]
    for r, f in ((base, result), (hot, result.with_name("plate_melt235.json"))):
        assert r["result"] == str(f) and r["warpage_max_um"] == pytest.approx(json.loads(f.read_text())["warpage_max_um"], rel=1e-3)
    assert low["mean_linear_shrinkage_percent"] > base["mean_linear_shrinkage_percent"]
    assert said["best"] == min(said["rows"], key=lambda r: r["mean_linear_shrinkage_percent"])
    moved = said["effect"]["pack_MPa"]["results"]["mean_linear_shrinkage_percent"]
    hotter = said["effect"]["melt_C"]
    assert (hotter["first"], hotter["last"]) == (220, 235) and hotter["results"]["hottest_C"]["from"] == base["hottest_C"] < hotter["results"]["hottest_C"]["to"]
    assert (moved["from"], moved["to"]) == (base["mean_linear_shrinkage_percent"], low["mean_linear_shrinkage_percent"]) and json.loads((part / "results/plate_study_melt_C_pack_MPa.json").read_text())["rows"] == said["rows"]
    stamps = [os.stat(r["result"]).st_mtime_ns for r in said["rows"]]
    assert ask(capfd, *args)[1]["rows"] == said["rows"] and stamps == [os.stat(r["result"]).st_mtime_ns for r in said["rows"]]
    # all that is wrong comes before the first run
    code, said = ask(capfd, "study", part / "plate.yaml", "--vary", "melt_C=[220, 20]", "--vary", "wall=[1]")
    assert code == 2 and len(said["problems"]) == 2 and "melt_C" in said["problems"][0]["problem"] and said["problems"][1]["at"] == "wall"
    for more, hint in (("--best warpage", "no result"), ("--require warpage_max_um=3", "<=80")):
        code, said = ask(capfd, "study", part / "plate.yaml", "--vary", "melt_C=[221]", *more.split())
        assert code == 2 and hint in said["problems"][0]["problem"]


def test_effects_go_from_the_lowest_to_the_highest_value():
    """Also when the case has a value in the middle, when a result falls, and when it turns around in between."""
    from moldsolve.study import _effects, _entry, shared_remarks
    row = lambda change, frozen, warp: {"change": change, "status": "ok", "gate_frozen_s": frozen, "warpage_max_um": warp, "remarks": ["a"] + ["b"] * (frozen > 12)}
    rows = [row({}, 11.3, 50.0), row({"h_wall": 1500}, 12.9, 60.0), row({"h_wall": 5000}, 10.6, 70.0)]
    e = _effects(rows, {"h_wall": 3000})["h_wall"]
    assert (e["first"], e["last"]) == (1500, 5000) and (e["results"]["gate_frozen_s"]["from"], e["results"]["gate_frozen_s"]["to"]) == (12.9, 10.6) and "lowest" not in e["results"]["gate_frozen_s"]
    assert e["results"]["warpage_max_um"] == {"from": 60.0, "to": 70.0, "lowest": 50.0, "highest": 70.0, "percent": 29.0}
    common, shown = shared_remarks(rows)
    assert common == ["a"] and [r["remarks"] for r in shown] == [[], ["b"], []] and rows[1]["remarks"] == ["a", "b"]
    assert _entry({"gates": [{}, {"opens_s": 0.4}], "wall_C": 45}, "gates[1].opens_s") == 0.4 and _entry({"wall_C": 45}, "cooling.open_s") is None


def test_names_of_changed_runs(part):
    """The same entry of two gates gives two names, so that one run does not overwrite the other."""
    from moldsolve.case import named
    assert named(part / "plate.yaml", {"melt_C": 235})["name"] == "plate_melt235"
    a, b = (named(part / "plate.yaml", {f"gates[{i}].opens_s": 0.4})["name"] for i in (0, 1))
    assert (a, b) == ("plate_gates0-opens0.4", "plate_gates1-opens0.4")


def test_every_study_keeps_its_own_file(tmp_path):
    from moldsolve.study import _free
    first, second = {"vary": {"h_wall": [1, 2]}, "change": {}}, {"vary": {"h_wall": [1, 3]}, "change": {}}
    f = _free(tmp_path, "part_study_h_wall", first)
    f.write_text(json.dumps(first | {"rows": []}))
    assert _free(tmp_path, "part_study_h_wall", first) == f and _free(tmp_path, "part_study_h_wall", second) == tmp_path / "part_study_h_wall_2.json"


def test_threads_of_a_study_do_not_exceed_the_cores(part, monkeypatch):
    from moldsolve import study
    monkeypatch.setattr(study.os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    said = []
    R = lambda **k: study.Runs(part / "plate.yaml", device="cpu", log=said.append, **k)
    assert (R(threads=6).jobs, R().jobs, R(total=2).threads, R(total=3, threads=6).jobs) == (2, 4, 8, 2) and not said
    assert R(jobs=3, threads=6).jobs == 3 and "slow each other down" in said[0]


def test_combinations_of_a_study():
    from moldsolve.study import variants
    v = {"a": [1, 2], "b": [3, 4, 5]}
    assert variants(v) == [{}, {"a": 1}, {"a": 2}, {"b": 3}, {"b": 4}, {"b": 5}] and len(variants(v, full=True)) == 6 and {"a": 2, "b": 4} in variants(v, full=True)


def test_what_a_picture_shows():
    """Values on the outside of a part with a step, from several sides, against the cells that one sees there."""
    from moldsolve.picture import VIEWS, _seen
    part = np.ones((5, 4, 3), bool)
    part[3:, :, 2] = False
    cell = np.where(part, np.arange(part.size).reshape(part.shape), np.nan)
    h = np.array([2.0, 1.0, 1.5])
    place = np.stack(np.meshgrid(*[np.arange(n + 1) for n in part.shape], indexing="ij"), -1) * h
    from_z = np.where(part[:, :, 2], cell[:, :, 2], cell[:, :, 1])
    for view, want, size in (("z", from_z.T, h[:2]), ("-z", cell[::-1, :, 0].T, h[:2]), ("x", np.where(part[2:3, :, 2:] & (np.arange(3) == 2), cell[2:3, :, :], cell[4:5, :, :])[0].T, h[1:]), ("-y", cell[:, 0].T, h[[0, 2]])):
        v, bright, line, frame, axes = _seen(part, cell, None, place, VIEWS[view], 400)
        n = want.shape[::-1]
        assert frame[1] - frame[0] == pytest.approx(n[0] * size[0], rel=0.01) and frame[3] - frame[2] == pytest.approx(n[1] * size[1], rel=0.01)
        px = (frame[1] - frame[0]) / v.shape[1]
        i, j = (((np.arange(m) + 0.5) * s / px).astype(int) for m, s in zip(n, size))
        assert np.array_equal(v[np.ix_(j, i)], want, equal_nan=True), view
    v, bright, line, frame, _ = _seen(part, cell, None, place, VIEWS["above"], 400)
    shown = set(np.unique(v[np.isfinite(v)]).astype(int))
    outside = {int(cell[tuple(c)]) for c in np.argwhere(part) if c[0] == 0 or c[1] == 0 or c[2] == 2 or (c[0] >= 3 and c[2] == 1)}
    assert shown <= outside and len(outside - shown) <= 4 and 0.3 < np.isfinite(bright).mean() < 0.9            # a few lie behind the step
    # values and places at the corners: a linear field on a part that is bent
    f = place @ [1.0, 2.0, 3.0]
    bent = place + np.stack([0 * f, 0 * f, 0.05 * place[..., 0] ** 2], -1)
    v, *_, frame, axes = _seen(part, None, f, bent, VIEWS["-y"], 400)
    y, x = np.nonzero(np.isfinite(v))
    px = (frame[1] - frame[0]) / v.shape[1]
    X, Z = frame[0] + (x + 0.5) * px, frame[2] + (y + 0.5) * px
    assert np.abs(v[y, x] - (X + 3 * (Z - 0.05 * X**2))).max() < 0.25                # the patches between corners are straight


def test_pictures_of_a_run(part, result, capfd, tmp_path):
    from matplotlib.image import imread
    from moldsolve.picture import _whole
    from moldsolve.query import Result
    code, said = ask(capfd, "picture", result, "warpage_z_um")
    shot = imread(said["picture"])
    assert code == 0 and list(shot.shape[1::-1]) == said["pixels"] and said["picture"].endswith("plate_warpage_z_um.png") and said["colours_from"] == -said["colours_to"] and "times larger" in said["notes"][0]
    assert 0.1 < (np.ptp(shot[..., :3], axis=-1) > 0.05).mean() < 0.9
    low, high = (ask(capfd, "picture", result, "fill_time_s", "-o", tmp_path / f"{n}.png", "--section", f"z={z}", "--limits", 0, 1)[1] for n, z in (("a", 0.1), ("b", 1.9)))
    assert high["colours_to"] == 1 and low["pixels"] != high["pixels"] and "z = 0.125 mm" in low["notes"][0]             # the tab is only in the lower one
    for more, hint in (("--view top", "above, below"), ("--section z=9", "reaches from 0 to 2 mm")):
        code, said = ask(capfd, "picture", result, "fill_time_s", *more.split())
        assert code == 2 and hint in said["problems"][0]["problem"]
    # the half behind the plane of symmetry
    r = Result(result)
    for field, sign in (("warpage_z_um", 1), ("warpage_y_um", -1)):
        p, _, corner, move, o, h = _whole(r, field)
        assert p.shape[1] == 8 and o[1] == -4 and np.allclose(corner, sign * corner[:, ::-1], equal_nan=True) and np.allclose(move[:, ::-1, :, 1], -move[..., 1])
        assert np.nanmax(corner) == pytest.approx(1e3 * np.nanmax(move[..., "xyz".index(field[8])]))


def test_materials_are_what_they_are_said_to_be(capfd):
    """`complete` must mean that all the laws can be built, and only then."""
    from moldsolve import crystal, pvt, viscoelastic
    from moldsolve.core import law
    from moldsolve.core.device import Device
    dev = Device("cpu", 1)
    for m in ask(capfd, "materials")[1]["materials"]:
        if m["use"] != "plastic":
            continue
        doc = materials.load_yaml(m["material"])
        try:
            eos = pvt.tait_from_yaml(doc)
            law.from_yaml(dev, doc), materials.thermal(doc, eos.b5), crystal.from_yaml(doc)
            works = viscoelastic.solid_from_yaml(doc) is not None
        except KeyError:
            works = False
        assert works == m["complete"], m
    assert ask(capfd, "materials", "nylon")[0] == 2


def test_guide_names_only_what_exists(capfd):
    """The commands, options and results in the guide are those of the program."""
    import re
    from moldsolve.cli import COMMANDS, _parser
    text = ask(capfd, "guide")[1]["text"]
    used = set(re.findall(r"`?moldsolve (\w+)", text)) - {"query", "case"}
    assert used <= set(COMMANDS)
    options = {o for p in _parser()._subparsers._group_actions[0].choices.values() for a in p._actions for o in a.option_strings}
    assert set(re.findall(r"(?<![\w-])--[a-z]+(?:-[a-z]+)*", text)) <= options
    known = {*schema.RESULTS, *report.FIELDS, *report.NODAL, *schema.CASE["properties"], *schema.RUNNER["properties"], "warpage_z_um", "cells_across", "about_s", "outer_faces", "thickest_places", "slowest_places", "around_the_best", "gate_solid_after_at_least_s", "processed", "ps_678e"}
    for word in re.findall(r"`([a-z]+(?:_\w+)+)`", text):
        assert word in known, word


def test_tools_for_agents(part, result):
    """A client starts the server, as an agent's program does, and goes through a whole piece of work."""
    pytest.importorskip("mcp")
    import asyncio
    from mcp import Client, StdioServerParameters

    async def work():
        async with Client(StdioServerParameters(command=sys.executable, args=["-m", "moldsolve", "mcp"], env=dict(os.environ))) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            assert {"guide", "inspect_part", "new_case", "check_case", "start_run", "start_study", "start_optimisation", "run_status", "query_result", "show_result", "compare_results"} <= set(tools) and all(t.description for t in tools.values())

            async def call(tool, **k):
                return json.loads((await c.call_tool(tool, k)).content[0].text)
            assert "must not make up" in (await c.call_tool("guide", {})).content[0].text
            assert (await call("inspect_part", stl=str(part / "plate.stl")))["size_mm"] == [28, 8, 2]
            case = str(part / "plate.yaml")
            assert (await call("check_case", case=case, change={"melt_C": None}))["problems"][0]["at"] == "melt_C"
            assert not (await call("start_run", case=case, change={"melt_C": 20}))["ok"]
            r = await call("start_run", case=case, change={"pack_MPa": [[0, 20], [10, 20]]}, name="low", threads=2)
            for _ in range(20):
                s = await call("run_status", run=r["run"], wait_s=10)
                if s["state"] != "running":
                    break
            assert s["state"] == "done" and s["name"] == "low"
            mine = next(f for f in s["files"] if f.endswith(".json"))
            r = await call("start_study", case=case, vary={"melt_C": [235]}, best="warpage_max_um")
            s = await call("run_status", run=r["run"], wait_s=50)
            assert r["runs"] == 2 and s["state"] == "done" and len(s["rows"]) == 2 and s["best"]
            q = await call("query_result", result=mine, field="pressure_at_solidification_MPa", line=[[-1, 0, 1], [24, 0, 1]], points=6)
            assert len(q["values"]) == 6
            said, image = (await c.call_tool("show_result", {"result": mine, "field": "fill_time_s", "section": {"y": 0}})).content
            assert json.loads(said.text)["unit"] == "s" and image.type == "image" and image.mime_type == "image/png"
            q = await call("compare_results", results=[str(result), mine])
            assert q["different_input"] == {"pack_MPa": [[[0, 40], [10, 40]], [[0, 20], [10, 20]]]} and q["results"]["mean_linear_shrinkage_percent"]["change"] > 0
    asyncio.run(work())


def test_metal_insert(part, result, capfd, tmp_path):
    """The plate with a brass bush around a pin of the mould: what check and the run say about it, that the elastic step can be made later, and what is refused."""
    bush = {"cylinder": [[12, 0, 0], [12, 0, 3]], "radius": 2.5, "hole_radius": 1.2, "material": "brass_cw614n", "start_C": 30}
    path = part / "bush.yaml"
    path.write_text(yaml.safe_dump(yaml.safe_load((part / "plate.yaml").read_text()) | {"inserts": [bush], "cell_mm": [0.5, 0.5, 0.5]}))
    _, c = ask(capfd, "check", path)
    (said,) = c["inserts"]
    size = np.pi * (2.5**2 - 1.2**2) * 3e-3                                     # cm3; it stands out of the plate by 1 mm, so the grid is higher than the part
    assert said["volume_cm3"] == pytest.approx(size, rel=0.1) and said["mass_g"] == pytest.approx(8.47 * size, rel=0.1) and c["grid"][2] == 6
    assert c["volume_cm3"] == pytest.approx(0.4 - np.pi * 2.5**2 * 2e-3, rel=0.03) and any("hold on to them" in r for r in c["remarks"])
    _, whole = ask(capfd, "run", path, "--quiet")
    warm = whole["inserts"][0]
    assert 50 < warm["at_ejection_C"] < 75 and warm["at_ejection_C"] < warm["surface_max_C"] < 200 and whole["weld_lines"] and whole["solid_at_ejection"] == 1
    _, free = ask(capfd, "run", path, "--quiet", "--name", "hole", "--set", 'inserts=null', "--set", 'cell_mm=[0.5,0.5,0.5]')
    assert whole["residual_stress_mises_max_MPa"] > 1.2 * free["residual_stress_mises_max_MPa"] and whole["part_mass_g"] < free["part_mass_g"]
    ask(capfd, "run", path, "--quiet", "--name", "later", "--no-warp")
    _, later = ask(capfd, "run", path, "--quiet", "--name", "later", "--warp-only")
    assert later["warpage_max_um"] == pytest.approx(whole["warpage_max_um"], rel=1e-3) and later["inserts"] == whole["inserts"]
    for change, word in (({"material": "ps_678e"}, "not of a metal"), ({"cylinder": [[12, 1, 0], [12, 1, 3]]}, "not symmetric"), ({"cylinder": [[12, 0, 9], [12, 0, 12]]}, "does not touch"), ({"hole_radius": 3}, "smaller than the cylinder"), ({"material": "water"}, "not of a metal")):
        code, no = ask(capfd, "check", path, "--set", "inserts=" + json.dumps([bush | change]))
        assert code == 2 and word in no["problems"][0]["problem"] and no["problems"][0]["at"].startswith("inserts[0]"), no


def test_cooling_channels_with_bends(part, result, capfd):
    """The plate in a mould with a U-shaped channel below it and another one from an STL file above; a channel is refused if it is not given in one of the three ways."""
    from moldsolve.shape import revolve
    write_stl(part / "above.stl", (revolve([(0, -20 * mm), (2 * mm, -20 * mm), (2 * mm, 20 * mm), (0, 20 * mm)], 48)[..., [0, 2, 1]] * [1, -1, 1])[:, ::-1] * [1, -1, 1] + [12 * mm, 0, 10 * mm])
    u = {"path_mm": [[-20, 3, -8], [20, 3, -8], [20, 9, -8], [-20, 9, -8]], "diameter_mm": 4, "coolant_C": 40, "h_film": 1e4}
    cooling = {"block_mm": [[-12, 0, -16], [32, 14, 18]], "steel": "steel_stavax", "open_s": 4, "largest_cell_mm": 1, "channels": [u, {"stl": "above.stl", "coolant_C": 40, "h_film": 1e4}]}
    path = part / "bends.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in yaml.safe_load((part / "plate.yaml").read_text()).items() if k != "wall_C"} | {"cooling": cooling}))
    _, s = ask(capfd, "run", path, "--quiet")
    assert s["mould"]["heat_out_J"] == pytest.approx(s["mould"]["heat_per_cycle_J"], rel=0.03) and 40 < s["mould"]["surface_at_ejection_C"]["mean"] < 55 and s["status"] == "ok"
    for change, word in (({"along": "x"}, "give either `along`"), ({"diameter_mm": None}, "missing"), ({"path_mm": [[0, 3, 1], [20, 3, 1]]}, "runs into the cavity")):
        path.write_text(yaml.safe_dump(yaml.safe_load(path.read_text()) | {"cooling": cooling | {"channels": [u | change]}}))
        code, no = ask(capfd, "check", path)
        assert code == 2 and word in no["problems"][0]["problem"], no
