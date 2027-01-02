"""One injection-moulding run from a YAML file: STL geometry, mould temperature, filling, packing, ejection and warpage; results as JSON, VTK and a web page.

What a file may contain is in schema.py, and examples/ has commented ones. Lengths in the file are millimetres, temperatures degrees Celsius, pressures MPa.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from . import composite, crystal, fibre, findings, query, report, results, runner, shape, vtk
from .grid import Spacing
from .materials import has as material_has
from .materials import find, load_yaml, overview, table_value, thermal, value
from .mould import Channel, build, pipe_film
from .pvt import tait_from_yaml
from .results import PackResult
from .schema import CASE, CHANNEL, GATE, INSERT, REGION, RUNNER, CaseError, completed, problems
from .viscoelastic import Glass, sets_at, solid_from_yaml


def changed(doc: dict, change: dict) -> dict:
    """A copy of a case with other values, e.g. {"melt_C": 230, "switch_over.filled": 0.98, "gates[1].opens_s": 0.4}. None takes an entry out."""
    doc = copy.deepcopy(doc)
    for where, v in change.items():
        *way, last = [int(x) if x.isdigit() else x for x in where.replace("[", ".").replace("]", "").split(".")]
        at = doc
        try:
            for k in way:
                if isinstance(k, int) != isinstance(at, list):
                    raise TypeError
                if isinstance(at, dict) and at.get(k) is None:
                    at[k] = {}
                at = at[k]
            at[last] = v
        except (KeyError, IndexError, TypeError):
            raise CaseError([{"at": where, "problem": "cannot be set: there is no such place in the case"}]) from None
    return doc


def named(path, change: dict) -> dict:
    """The changes with a name for the results, if they have none: it says what was changed, so that they do not overwrite those of the case as it is."""
    if not change or "name" in change:
        return change
    try:
        own = yaml.safe_load(Path(path).read_text()).get("name")
    except (OSError, AttributeError, yaml.YAMLError):
        own = None                                                  # load_case says what is wrong
    which = lambda k: "".join(f"{a}{i}-" for a, i in re.findall(r"(\w+)\[(\d+)\]\.", k))                # gates[1].opens_s and gates[0].opens_s are two things
    tag = "_".join(which(k) + re.sub(r"_(C|MPa|s|mm|cm3_s)$", "", k.split(".")[-1]) + re.sub(r"[^\w.+-]+", "-", json.dumps(v)).strip("-") for k, v in change.items())
    return change | {"name": f"{own or Path(path).stem}_{tag}"[:100]}


def fingerprint(c: dict) -> str:
    """Of all that decides the result of a loaded case: its entries, the contents of its files, and the version of the program."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        v = version("moldsolve")
    except PackageNotFoundError:
        v = "?"
    plain = lambda x: {k: plain(y) for k, y in x.items()} if isinstance(x, dict) else [plain(y) for y in x] if isinstance(x, (list, tuple)) else int(x) if isinstance(x, float) and x.is_integer() else x      # 220.0 is 220
    h = hashlib.sha256(json.dumps([v, {k: plain(x) for k, x in c["given"].items() if k not in ("name", "output") and x is not None}], sort_keys=True, default=str).encode())
    for f in [*c["stl"], *(r["stl"] for k in ("gates", "cut_off", "wall_regions", "inserts") for r in c[k] if r.get("stl")), *(r["material"] for r in c["inserts"]), c["material"], *((c["cooling"] or {}).get(k) for k in ("steel", "coolant")), *(x["stl"] for x in (c["cooling"] or {}).get("channels", ()) if x["stl"])]:
        if f:
            h.update(hashlib.sha256(Path(f).read_bytes()).digest())
    return h.hexdigest()[:16]


def load_case(path, output=None, change: dict | None = None) -> dict:
    """Read and check a case; all problems are reported together, as a CaseError. output: directory for the results instead of the one in the file. change: see `changed`."""
    path = Path(path)
    text = path.read_text()
    try:
        given = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise CaseError([{"at": "", "problem": f"{path} is not valid YAML: {e}"}]) from None
    if not isinstance(given, dict):
        raise CaseError([{"at": "", "problem": f"{path} is not a case file: it must consist of entries like `melt_C: 220`"}])
    if change:
        given = changed(given, change)
        text += "".join(["\n# Changed for this run:\n", *(f"#   {k}: {json.dumps(v)}\n" for k, v in change.items())])
    found = problems(given, CASE)
    wrong = {x["at"].split(".")[0].split("[")[0] for x in found}
    sound = lambda *names: not wrong & set(names)
    say = lambda at, text: found.append({"at": at, "problem": text})
    has = lambda k: given.get(k) is not None
    c = completed(given, CASE)
    for a, b, more in (("gate", "gates", ""), ("wall_C", "cooling", ": a wall at a fixed temperature, or a mould with channels"), ("flow_cm3_s", "fill_time_s", ""), ("pack_MPa", "pack_pressure_MPa", " with pack_time_s")):
        if sound(a, b) and has(a) == has(b):
            say("", f"give either {a} or {b}{more}; {'both are' if has(a) else 'neither is'} given")
    each = lambda k: c[k] if isinstance(c[k], list) else [c[k]] if c[k] else []
    regions = []                                                    # every region with its place in the file
    if sound("gate", "gates"):
        names = ["gate"] if has("gate") else [f"gates[{i}]" for i in range(len(each("gates")))]
        c["gates"] = [completed(x, GATE) | {"at": n} for x, n in zip([c["gate"]] if has("gate") else each("gates"), names)]
        regions += c["gates"]
        if c["gates"] and not any(x["opens_s"] == 0 and not x["opens_when_reached"] for x in c["gates"]):
            say("gates", "at least one gate must be open from the start")
    if has("runners") and sound("runners"):
        q = c["runners"] = completed(c["runners"], CASE["properties"]["runners"])
        q["channels"] = [completed(x, RUNNER) for x in q["channels"]]
        for at, text in _wrong_runners(q, len(c["gates"]) if sound("gate", "gates") else None):
            say(at, text)
    if sound("cut_off"):
        c["cut_off"] = [x | {"at": "cut_off" if isinstance(c["cut_off"], dict) else f"cut_off[{i}]"} for i, x in enumerate(each("cut_off"))]
        regions += c["cut_off"]
    if sound("wall_regions"):
        c["wall_regions"] = [x | {"at": f"wall_regions[{i}]"} for i, x in enumerate(each("wall_regions"))]
        regions += c["wall_regions"]
    if sound("inserts"):
        c["inserts"] = [completed(x, INSERT) | {"at": f"inserts[{i}]"} for i, x in enumerate(each("inserts"))]
        regions += c["inserts"]
    for r in regions:
        kind = {k for k in REGION if r.get(k) is not None}
        if kind not in ({"box"}, {"centre", "radius"}, {"stl"}, {"cylinder", "radius"}, {"cylinder", "radius", "hole_radius"}):
            say(r["at"], "give either `box: [[x, y, z], [x, y, z]]`, or `centre` and `radius`, or `cylinder: [[x, y, z], [x, y, z]]` and `radius`, in mm, or `stl`")
        elif "cylinder" in kind and (r["cylinder"][0] == r["cylinder"][1] or (r.get("hole_radius") or 0) >= r["radius"]):
            say(r["at"], "the ends of a cylinder must lie apart, and its hole must be smaller than the cylinder")
        elif kind == {"box"} and any(a > b for a, b in zip(*r["box"])):
            say(f"{r['at']}.box", "the first corner must be the lower one in x, y and z")
    if sound("numerics"):
        c["numerics"] = completed(c["numerics"], CASE["properties"]["numerics"])
    if has("switch_over") and sound("switch_over"):
        c["switch_over"] = completed(c["switch_over"], CASE["properties"]["switch_over"])
        if all(x is None for x in c["switch_over"].values()):
            say("switch_over", f"needs at least one of {sorted(c['switch_over'])}")
    rows = lambda k: np.array(c[k], float) if isinstance(c[k], list) and sound(k) else None
    x = rows("flow_cm3_s")
    if x is not None and ((np.diff(x[:, 0]) < 0).any() or (x[:, 1] <= 0).any()):
        say("flow_cm3_s", "is either one value or rows [filled fraction, cm3/s] in order of the fraction, with flow rates above 0")
    x = rows("h_wall")
    if x is not None and ((np.diff(x[:, 0]) <= 0).any() or (x[:, 1] <= 0).any()):
        say("h_wall", "h_wall is either one value in W/m2K or rows [MPa, W/m2K] in order of the pressure")
    if has("pack_pressure_MPa") != has("pack_time_s") and not has("pack_MPa"):
        say("pack_time_s" if has("pack_pressure_MPa") else "pack_pressure_MPa", "missing: pack_pressure_MPa and pack_time_s go together")
    elif has("pack_time_s") and has("pack_MPa"):
        say("pack_time_s", "is only for pack_pressure_MPa; pack_MPa has its own times") if not has("pack_pressure_MPa") else None
    elif has("pack_time_s") and sound("pack_pressure_MPa", "pack_time_s"):
        P, t = c["pack_pressure_MPa"], c["pack_time_s"]
        c["pack_MPa"] = [[0.0, P], [t, P], [t + 0.1, 0.0]]
    x = rows("pack_MPa")
    if x is not None and ((np.diff(x[:, 0]) < 0).any() or x[0, 0] != 0):
        say("pack_MPa", "needs rows [seconds after filling, MPa] in order of time, starting at 0")
    if has("fill_time_s") and sound("fill_time_s", "eject_s") and c["eject_s"] <= c["fill_time_s"]:
        say("eject_s", f"counts from the start of injection, so it must be later than the end of filling at {c['fill_time_s']:g} s")

    def file(where, name, kind=None):
        """The path of a file named in the case. kind: what a material file is for."""
        try:
            f = find(name, path.parent) if kind else path.parent / name
            if not f.is_file():
                raise FileNotFoundError(f"there is no file {f}")
            if kind and (is_ := overview(f))["use"] != kind:
                say(where, f"{name} is the file of a {is_['use']}, not of a {kind}")
            elif kind == "plastic" and "missing_for_a_run" in is_:
                say(where, f"{name} has no data for a run; missing: {', '.join(is_['missing_for_a_run'])}")
            return f
        except (OSError, KeyError, TypeError, AttributeError, yaml.YAMLError) as e:
            say(where, e.args[0] if isinstance(e, FileNotFoundError) and len(e.args) == 1 else f"{name} cannot be read: {type(e).__name__} {e}")

    if has("cooling") and sound("cooling"):
        q = c["cooling"] = completed(c["cooling"], CASE["properties"]["cooling"])
        q["channels"] = [completed(x, CHANNEL) for x in q["channels"]]
        for i, x in enumerate(q["channels"]):
            kind = {k for k in ("along", "at_mm", "path_mm", "stl") if x[k] is not None}
            if kind not in ({"along", "at_mm"}, {"path_mm"}, {"stl"}):
                say(f"cooling.channels[{i}]", "give either `along` and `at_mm` (straight), or `path_mm` (with bends), or `stl`")
            elif x["diameter_mm"] is None and (kind != {"stl"} or x["flow_l_min"]):
                say(f"cooling.channels[{i}].diameter_mm", "missing: mm")
            if x["stl"]:
                x["stl"] = file(f"cooling.channels[{i}].stl", x["stl"])
            if (x["flow_l_min"] is None) == (x["h_film"] is None) or (x["flow_l_min"] and not q["coolant"]):
                say(f"cooling.channels[{i}]", "give either flow_l_min (and `coolant`, its material file) or h_film")
        for k, use in (("steel", "metal"), ("coolant", "coolant")):
            q[k] = q[k] and file(f"cooling.{k}", q[k], use)
    if sound("inserts"):
        for x in c["inserts"]:
            x["material"] = f = file(f"{x['at']}.material", x["material"], "metal")
            if f and overview(f)["use"] == "metal" and (gone := [k for k in ("E", "nu", "alpha") if not material_has(load_yaml(f), k)] + [k for k in ("k", "cp") if k not in load_yaml(f)["table"]]):
                say(f"{x['at']}.material", f"{Path(f).name} lacks {', '.join(gone)}")
        if c["inserts"] and sound("numerics") and c["numerics"]["elastic"] != "warp":
            say("numerics.elastic", "only warp can take inserts into account")
    if has("material") and sound("material"):
        c["material"] = file("material", c["material"], "plastic")
        about = overview(c["material"]) if c["material"] else {}
        T = about.get("solid_below_C")
        if about.get("fibres") and sound("numerics") and c["numerics"]["elastic"] != "warp":
            say("numerics.elastic", "only warp can take fibres into account")
        if T is not None and sound("material", "melt_C", "wall_C") and has("melt_C"):
            if not c["melt_C"] > T:
                say("melt_C", f"the melt must be above the solidification temperature, {T:.0f} C")
            if has("wall_C") and not c["wall_C"] < T:
                say("wall_C", f"the wall must be below the solidification temperature, {T:.0f} C")
            for i, x in enumerate(c["runners"]["channels"] if has("runners") and sound("runners") else ()):
                if x["heated_C"] is not None and not x["heated_C"] > T:
                    say(f"runners.channels[{i}].heated_C", f"a hot runner must be above the solidification temperature, {T:.0f} C")
    if has("stl") and sound("stl"):
        c["stl"] = [file("stl", x) for x in ([c["stl"]] if isinstance(c["stl"], str) else c["stl"])]
    for r in regions:
        if isinstance(r.get("stl"), str):
            r["stl"] = file(f"{r['at']}.stl", r["stl"])
    if found:
        raise CaseError(found)
    c["name"], c["text"], c["given"] = c["name"] or path.stem, text, given
    c["output"] = path.parent / c["output"] if output is None else Path(output)
    return c


def _lines(q: dict) -> list[tuple]:
    """The channels of the runners as runner.tree wants them."""
    out = []
    for x in q["channels"]:
        if x["diameter_mm"] is not None:
            d = np.broadcast_to(np.array(x["diameter_mm"], float), 2) * 1e-3
            ends = tuple(runner.round_(float(a)) for a in d)
        else:
            ends = (runner.trapezoid(*(None if x[k] is None else x[k] * 1e-3 for k in ("width_mm", "height_mm", "bottom_width_mm"))),) * 2
        out.append((np.array(x["path_mm"], float) * 1e-3, ends, x["count"], None if x["heated_C"] is None else x["heated_C"] + 273.15))
    return out


def _wrong_runners(q: dict, gates: int | None) -> list[tuple]:
    """What is wrong with the runners by themselves, as (entry, problem)."""
    out = []
    for i, x in enumerate(q["channels"]):
        at = f"runners.channels[{i}]"
        if (x["diameter_mm"] is None) == (x["width_mm"] is None and x["height_mm"] is None and x["bottom_width_mm"] is None) or (x["diameter_mm"] is None and None in (x["width_mm"], x["height_mm"])):
            out.append((at, "give either diameter_mm, or width_mm and height_mm (and bottom_width_mm for a trapezoid)"))
        if (np.linalg.norm(np.diff(np.array(x["path_mm"], float), axis=0), axis=1) < 1e-3).any():
            out.append((f"{at}.path_mm", "two points that follow each other are the same"))
        if x["count"] != int(x["count"]):
            out.append((f"{at}.count", "must be a whole number"))
    if q["cavities"] != int(q["cavities"]):
        out.append(("runners.cavities", "must be a whole number"))
    if out:
        return out
    try:
        channels = runner.tree(_lines(q), np.array(q["nozzle_mm"], float) * 1e-3)
    except runner.Problem as e:
        return [("runners" if e.channel is None else f"runners.channels[{e.channel}]", str(e))]
    ends = runner.ends(channels)
    for i in ends:
        if channels[i].count != q["cavities"]:
            out.append((f"runners.channels[{channels[i].given}].count", f"{channels[i].count:g} of this channel lead to {q['cavities']:g} equal cavities: the last channel before a gate is there once for every cavity"))
    if gates is not None and len(ends) != gates:
        places = ", ".join(f"{_place(1e3 * channels[i].path[-1])}" for i in ends)
        out.append(("runners.channels", f"the runners end at {len(ends)} places, {places}, and the case has {gates} gate{'s' * (gates != 1)}: every end needs a gate, and every gate an end"))
    return out


def network(c: dict, v: shape.Voxels) -> list:
    """The channels of the runners, each end with its gate, and with the ones that the planes of symmetry add."""
    q, unit, h = c["runners"], c["stl_unit_mm"] * 1e-3, np.array(v.g[:3])
    channels = runner.tree(_lines(q), np.array(q["nozzle_mm"], float) * 1e-3)
    cells = [v.origin + (np.argwhere(_region(v, x, unit)) + 0.5) * h for x in c["gates"]]
    ends, taken = runner.ends(channels), {}
    for i in ends:
        end = channels[i].path[-1]
        far = [float(np.linalg.norm(np.maximum(np.abs(x - end) - h / 2, 0), axis=1).min()) for x in cells]
        g, at = int(np.argmin(far)), f"runners.channels[{channels[i].given}]"
        if far[g] > max(channels[i].section[1].half, float(np.linalg.norm(h))):
            raise CaseError([{"at": at, "problem": f"its end at {_place(1e3 * end)} is {1e3 * far[g]:.3g} mm away from the nearest gate, {c['gates'][g]['at']}"}])
        if g in taken:
            raise CaseError([{"at": at, "problem": f"its end at {_place(1e3 * end)} lies at {c['gates'][g]['at']}, where channel {channels[taken[g]].given} ends already"}])
        taken[g] = i
        channels[i] = channels[i]._replace(gate=g)
    for ax in range(3):
        if v.g.sym[2 * ax]:
            for i, x in enumerate(channels):
                d = x.path[:, ax] - v.origin[ax]
                if (d < -runner.NEAR).any():
                    raise CaseError([{"at": f"runners.channels[{x.given}]", "problem": f"it goes behind the plane of symmetry {'xyz'[ax]} = {1e3 * v.origin[ax]:g} mm. Give only the channels on the side that is modelled, and those in the plane"}])
                if (d > runner.NEAR).any():
                    channels[i] = x._replace(count=2 * x.count)
    return channels


def _region(v: shape.Voxels, r: dict, unit=1e-3):
    """Cells of the part in a region of the case file."""
    m = _inside(v, r, unit) & v.part
    if not m.any():
        lo, hi = 1e3 * v.origin, 1e3 * (v.origin + np.array(v.part.shape) * v.g[:3])
        mm = lambda a: "[" + ", ".join(f"{x:.4g}" for x in a) + "]"
        raise CaseError([{"at": r["at"], "problem": f"no cell of the part has its centre there. The modelled part reaches from {mm(lo)} to {mm(hi)} mm, in cells of {mm(1e3 * np.array(v.g[:3]))} mm"}])
    return m


def cells_across_gate(across, gate) -> int:
    """Cells through the middle of the thinnest gate. At the edge of a round one the chords are shorter."""
    from scipy import ndimage
    label, n = ndimage.label(gate)
    return int(min(ndimage.maximum(across, label, range(1, n + 1))))


def _inside(v: shape.Voxels, r: dict, unit):
    """Cells of the grid in a region of the case file."""
    if r.get("box") is not None:
        return v.select(box=np.array(r["box"], float) * 1e-3)
    if r.get("stl") is not None:
        return shape.winding(shape.read_surface(r["stl"], unit), *v.centres()) > 0
    if r.get("cylinder") is not None:
        return v.select(cylinder=(*np.array(r["cylinder"], float) * 1e-3, float(r["radius"]) * 1e-3, float(r.get("hole_radius") or 0) * 1e-3))
    return v.select(sphere=(np.array(r["centre"], float) * 1e-3, float(r["radius"]) * 1e-3))


def _corners(r: dict, unit):
    """Low and high corner of the box around a region, m."""
    if r.get("box") is not None:
        return np.array(r["box"], float) * 1e-3
    if r.get("stl") is not None:
        t = shape.read_surface(r["stl"], unit)
        return t.min((0, 1)), t.max((0, 1))
    R = float(r["radius"]) * 1e-3
    a, b = np.array(r["cylinder"] if r.get("cylinder") is not None else [r["centre"]] * 2, float) * 1e-3
    wide = R * np.sqrt(np.maximum(1 - ((b - a) / np.linalg.norm(b - a)) ** 2, 0)) if r.get("cylinder") is not None else R
    return np.minimum(a, b) - wide, np.maximum(a, b) + wide


def _with_inserts(c: dict, v: shape.Voxels, unit) -> shape.Voxels:
    """Takes the cells of the metal inserts out of the part, and those of the holes in them, which a pin of the mould fills."""
    pins = [r | {"radius": r["hole_radius"], "hole_radius": None} for r in c["inserts"] if r.get("hole_radius")]
    kind = np.zeros(v.part.shape, np.int8)
    for i, r in enumerate(c["inserts"]):
        m, wrong = _inside(v, r, unit), lambda text: CaseError([{"at": r["at"], "problem": text}])
        if not (m & (kind == 0)).any():
            raise wrong("no cell has its centre there: it is thinner than a cell, lies behind a plane of symmetry, or is covered by the inserts before it")
        for ax in range(3):
            if v.g.sym[2 * ax]:                                     # the plane is the low side of the grid
                there = v.origin.copy()
                there[ax] -= v.part.shape[ax] * v.g[ax]
                if (np.flip(_inside(v._replace(origin=there), r, unit), ax) != m).sum() > 0.02 * m.sum():
                    raise wrong(f"it is not symmetric about the plane {'xyz'[ax]} = {1e3 * v.origin[ax]:g} mm")
        kind[m & (kind == 0)] = i + 1
    part = v.part & (kind == 0) & ~np.logical_or.reduce([np.zeros(kind.shape, bool), *(_inside(v, r, unit) for r in pins)])
    around = np.pad(part, 1)
    near = np.logical_or.reduce([np.roll(around, s, ax) for ax in range(3) for s in (1, -1)])[1:-1, 1:-1, 1:-1]
    for i, r in enumerate(c["inserts"]):
        if not (near & (kind == i + 1)).any():
            raise CaseError([{"at": r["at"], "problem": "it does not touch the plastic"}])
    return v._replace(part=part, inserts=kind)


def _heat_of_inserts(c, v, num):
    """insert.Inserts for a run."""
    from .insert import Inserts
    docs, T0 = [load_yaml(r["material"]) for r in c["inserts"]], [r["start_C"] + 273.15 for r in c["inserts"]]
    contact = float(np.median(np.array(c["h_wall"], float)[:, 1])) if np.ndim(c["h_wall"]) else c["h_wall"]
    of = lambda k: np.array([table_value(d, k, T) for d, T in zip(docs, T0)])
    return Inserts(v.inserts, num, v.g[:3], v.g.sym, k=of("k"), rhocp=of("density") * of("cp"), T0=T0, h_mould=[r["h_mould"] or contact for r in c["inserts"]])


def _about_inserts(c, v, warm=None) -> list[dict]:
    share, out = 2 ** sum(v.g.sym), []
    for i, r in enumerate(c["inserts"]):
        size = share * float((v.inserts == i + 1).sum() * v.g.vol)
        out.append({"material": Path(r["material"]).stem, "volume_cm3": float(f"{1e6 * size:.4g}"), "mass_g": float(f"{1e3 * size * table_value(load_yaml(r['material']), 'density', r['start_C'] + 273.15):.4g}")})
        if warm:
            out[-1] |= {"at_ejection_C": round(float(warm.mean()[i]) - 273.15, 1), "surface_max_C": round(float(warm.peak[i]) - 273.15, 1)}
    return out


def assumed(c: dict) -> list[str]:
    """Defaults that change the result and that nobody has chosen."""
    if c["given"].get("mould_compliance_um_per_MPa") is None:
        return ["the mould is taken as rigid. A real one gives way under pressure and presses on the part when it springs back, so more plastic stays in and the part shrinks less; `mould_compliance_um_per_MPa` takes this in, 0 says that it is meant to be rigid"]
    return []


def _place(x) -> str:
    return "(" + ", ".join(f"{a:.3g}" for a in x) + ") mm"


def _ended_early(t, mass, pressure, closed, t_fill):
    """A remark if the packing pressure ends while melt can still flow back through the gate. t, mass, pressure at the gate: over the packing stage; closed: when the gate froze, None: never."""
    on = np.flatnonzero(pressure >= 0.5 * pressure.max())
    if not len(on) or on[-1] == len(t) - 1 or (closed is not None and closed <= t[on[-1]]):
        return None
    back = 1 - mass[-1] / mass[on[-1]]
    return (f"the packing pressure ends {t_fill + t[on[-1]]:.3g} s after the start of injection, before the gate has frozen ({'which it has not at ejection' if closed is None else f'at {t_fill + closed:.3g} s'}): "
            f"{f'{back:.2%} of the plastic flows back out, and ' if back > 1e-4 else ''}no more comes in to make up for the contraction. How long the gate takes to freeze depends on the flow through it, so to find the packing time it needs, run once with a packing time that is certainly too long and read gate_frozen_s")


def mesh(c: dict):
    """Voxels of a case, its gate cells, the cells that remain after the gate is cut off, and remarks on the resolution."""
    from scipy import ndimage
    unit = c["stl_unit_mm"] * 1e-3
    v = shape.voxelise(np.concatenate([shape.read_surface(f, unit) for f in c["stl"]]), np.array(c["cell_mm"], float) * 1e-3, {"xyz".index(k): float(x) * 1e-3 for k, x in c["symmetry_mm"].items()}, [_corners(r, unit) for r in c["inserts"]])
    if c["inserts"]:
        v = _with_inserts(c, v, unit)
    remarks, (label, n) = [], ndimage.label(v.part)
    gate = np.logical_or.reduce([_region(v, x, unit) for x in c["gates"]])
    if n > 1:                                                       # cells that touch only along an edge do not exchange melt
        size, home = np.bincount(label.ravel())[1:], np.unique(label[gate])
        lost = 1 - size[home - 1].sum() / size.sum()
        if len(home) > (1 if len(home) == 1 else shape.bodies(np.concatenate([shape.read_surface(f, unit) for f in c["stl"]]))) or lost > 0.01:
            raise ValueError(f"on this grid the part falls into {n} separate pieces ({lost:.1%} of it cannot be reached from the gate): use smaller cells" + (", or take plastic that an insert encloses out of the part" if c["inserts"] else ""))
        v, remarks = v._replace(part=np.isin(label, home)), [f"{lost:.2%} of the volume was cut off by the grid and left out"] if lost else []
    part = v.part.copy()
    for r in c["cut_off"]:
        part &= ~_region(v, r, unit)
    across = shape.cells_across(v.part, v.g)
    thin, at_gate = int(np.percentile(across[v.part], 5)), cells_across_gate(across, gate)
    if thin < 4:
        remarks.append(f"only {thin} cells across the thinnest 5 % of the part: pressures there can be 10 to 20 % off; 4 cells bring that to about 5 %")
    if at_gate < 4:
        remarks.append(f"only {at_gate} cells across the gate: its pressure drop can come out far too high (nearly twice, in one example with a pin gate), and the time at which it freezes is uncertain, and with it packing and shrinkage")
    if abs(v.fit - 1) > 0.02:
        remarks.append(f"the voxels have {v.fit - 1:+.1%} more volume than the STL surface")
    if c["inserts"]:
        remarks.append("inserts: the plastic is taken to hold on to them everywhere. Real plastic can come off where it shrinks away from the metal" + ("; the mould temperature is calculated as if they were steel of the mould" if c["cooling"] else ""))
    return v, gate, part, remarks


def tool(c: dict, v: shape.Voxels, eos):
    """The mould of a case with its channels, the mean temperature of the coolant, and remarks."""
    q, C0, remarks, small = c["cooling"], 273.15, [], set()
    steel, water = load_yaml(q["steel"]), load_yaml(q["coolant"]) if q["coolant"] else None
    channels = []
    for x in q["channels"]:
        T, d = x["coolant_C"] + C0, x["diameter_mm"] and x["diameter_mm"] * 1e-3
        h = x["h_film"] or pipe_film(x["flow_l_min"] / 6e4, d, k=table_value(water, "k", T), nu=table_value(water, "viscosity", T) / table_value(water, "density", T), Pr=table_value(water, "Pr", T))
        if x["path_mm"]:
            path = np.array(x["path_mm"], float) * 1e-3
            if (np.linalg.norm(np.diff(path, axis=0), axis=1) == 0).any():
                raise CaseError([{"at": "cooling.channels", "problem": "two points of `path_mm` that follow each other are the same"}])
            channels.append(Channel(None, None, d, float(h), T, path=path))
        elif x["stl"]:
            channels.append(Channel(None, None, d, float(h), T, surface=shape.read_surface(x["stl"], c["stl_unit_mm"] * 1e-3)))
        for at in np.atleast_2d(np.array(x["at_mm"], float)) * 1e-3 if x["along"] else ():
            channels.append(Channel("xyz".index(x["along"]), tuple(float(a) for a in at), d, float(h), T))
        if d and q["largest_cell_mm"] > x["diameter_mm"] / 4:
            small.add(x["diameter_mm"])
    if small:
        remarks.append(f"the mould cells may be as large as {q['largest_cell_mm']:g} mm, more than a quarter of the channel diameter of {' and '.join(f'{x:g}' for x in sorted(small))} mm: the wall temperature is less certain")
    T_cool = float(np.mean([x.T for x in channels]))
    if not max(x.T for x in channels) < eos.b5:
        raise CaseError([{"at": "cooling.channels", "problem": f"the coolant must be below the solidification temperature, {eos.b5 - C0:.0f} C"}])
    m = build(v.part, v.g, v.origin, np.array(q["block_mm"], float).T.ravel() * 1e-3, channels, k=table_value(steel, "k", T_cool), rhocp=table_value(steel, "density", T_cool) * table_value(steel, "cp", T_cool),
              h_air=q["h_air"], T_air=q["air_C"] + C0, largest=q["largest_cell_mm"] * 1e-3)
    return m, T_cool, remarks


def mould(c: dict, v: shape.Voxels, doc, eos, log=print, device=None):
    """Periodic temperature of the mould of a case: the mould, its cycle, a summary and remarks."""
    from .core.mould import run_cycles
    (m, T_cool, remarks), q, C0, T_melt = tool(c, v, eos), c["cooling"], 273.15, c["melt_C"] + 273.15
    # The mould sees a part with constant heat capacity, chosen so that the heat from melt to coolant temperature is right, crystallisation included.
    (k, cp), T, model = thermal(doc, eos.b5), np.linspace(T_cool, T_melt, 2001), crystal.from_yaml(doc)
    if model:
        k, cp = (lambda T, f=f: np.where(T > eos.b5, f[0](T), f[1](T)) for f in (k, cp))
        latent = float(model.latent(eos.b5)) if callable(model.latent) else model.latent
    cp = float(np.mean(cp(T))) + (latent / (T_melt - T_cool) if model else 0.0)
    contact = c["h_wall"]
    if np.ndim(contact):                                            # at the mean of the packing pressure
        ts, ps = np.array(c["pack_MPa"], float).T
        contact = float(np.interp(np.mean(np.interp(np.linspace(0, c["eject_s"], 1001), ts, ps)), *np.array(contact, float).T))
    rho = float(np.mean([1 / eos.v_partly(1e6 * max(row[1] for row in c["pack_MPa"]), eos.b5, x) for x in (0.0, 1.0)]))      # melt still comes in while it sets
    y = run_cycles(m, T_part=T_melt, k_part=float(np.mean(k(T))), rhocp_part=rho * cp, h_contact=contact, t_closed=c["eject_s"], t_open=q["open_s"], progress=lambda i, d: log(f"  cycle {i + 1}: change {d:.3g} K"), device=device)
    share, seen = 2 ** sum(v.g.sym), y.at_skin - C0
    if abs(y.heat_out / y.heat_in - 1) > 0.03:
        remarks.append(f"the mould gives off {y.heat_out / y.heat_in:.3f} times the heat it takes up per cycle: not quite periodic")
    peak = int(seen.mean(1).argmax())
    at = lambda i: {"min": float(seen[i].min()), "mean": float(seen[i].mean()), "max": float(seen[i].max())}
    info = {"grid": list(m.kind.shape), "cells": y.cells, "film_W_m2K": sorted({x.h for x in m.channels}), "cycles": len(y.drift), "drift_K": y.drift[-1], "heat_per_cycle_J": share * y.heat_in, "heat_out_J": share * y.heat_out,
            "surface_peak_C": at(peak), "surface_at_ejection_C": at(-1), "steel_at_start_C": [float(np.nanmin(y.T_start) - C0), float(np.nanmax(y.T_start) - C0)]}
    log(f"  {info['heat_per_cycle_J']:.4g} J per cycle; surface: mean {info['surface_peak_C']['mean']:.1f} C and hottest spot {info['surface_peak_C']['max']:.1f} C at its peak, "
        f"{info['surface_at_ejection_C']['mean']:.1f} C and {info['surface_at_ejection_C']['max']:.1f} C at ejection")
    return m, y, info, remarks


def _wall_temperature(c, v, cycle, num):
    """Temperature of the mould next to every cell, in K: a number, or a function of the time that gives it per numbered cell. Regions with a temperature of their own (hot runners)
    come on top of the calculated or given one."""
    C0, unit, own = 273.15, c["stl_unit_mm"] * 1e-3, []
    for r in c["wall_regions"]:
        own.append((num.index[_region(v, r, unit)], float(r["wall_C"]) + C0))
    if not cycle and not own:
        return c["wall_C"] + C0
    at = num.index[cycle.skin] if cycle else None

    def wall(t):
        a = cycle.skin_at(t) if cycle else np.float32(c["wall_C"] + C0)
        T = np.full(num.n, a.mean(), np.float32)
        if cycle:
            T[at] = a
        for cells, x in own:
            T[cells] = x
        return T
    return wall


def _runner_wall(c, channels, mould=None, cycle=None) -> tuple[np.ndarray, list[str]]:
    """Temperature of the mould around every channel, K, and remarks. With cooling it is that of the steel there, mean over the cycle."""
    q, C0 = c["runners"], 273.15
    if q["wall_C"] is not None or not c["cooling"]:
        return np.full(len(channels), (c["wall_C"] if q["wall_C"] is None else q["wall_C"]) + C0), []
    cool = float(np.mean([x["coolant_C"] for x in c["cooling"]["channels"]])) + C0
    if cycle is None:
        return np.full(len(channels), cool), []
    mid, T = [(e[1:] + e[:-1]) / 2 for e in mould.edges], cycle.T_mean
    from scipy.ndimage import distance_transform_edt
    T = T[tuple(distance_transform_edt(np.isnan(T), return_distances=False, return_indices=True))]          # in a cavity or a channel, that of the steel next to it
    out = []
    for x in channels:
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(x.path, axis=0), axis=1))]
        at = np.stack([np.interp(np.linspace(0, s[-1], 21), s, x.path[:, i]) for i in range(3)], 1)
        out.append(float(np.mean(T[tuple(np.abs(m[:, None] - at[:, i]).argmin(0) for i, m in enumerate(mid))])))
    return np.array(out), [] if all(x.heated for x in channels) else ["runners: the mould around them has the temperature that the heat of the part alone gives there; `runners: {wall_C: ...}` sets another one"]


def _feed(c, v, F, eos, k, cp, crystals, wall):
    """The runners of a case, tied to the gates of a filling."""
    from .core.feed import Feed
    q, share, film = c["runners"], 2 ** sum(v.g.sym), c["h_wall"]
    film = q["h_wall"] or ([[1e6 * p, h] for p, h in film] if np.ndim(film) else film)
    net = runner.Network(network(c, v), runner.plastic(F.law, eos, k, cp, crystals), T_melt=F.T_melt, T_wall=wall, film=film, rho=1 / float(eos.v(2e7, F.T_melt)), per=share * q["cavities"])
    return Feed(F, net, share)


def _about_runners(c, v, feed, part, pr, t_fill, part_mass, shot_mass):
    """What the summary says of the runners, of every gate and every channel, and remarks. pr: results of packing, or None after a short shot. Masses in kg, of one cavity as a whole."""
    net, q, at, C0 = feed.net, c["runners"], feed.seen, 273.15
    rows, per = feed.rows, q["cavities"]
    num = lambda x, n=4: None if x is None or not np.isfinite(x) else float(f"{x:.{n}g}")
    cold = ~net.hot
    gates, said, T_end = [], [], at["T"]
    came = feed.volume / max(feed.volume.sum(), 1e-300)
    cavity = v.part
    for g, x in enumerate(c["gates"]):
        i = net.end_of[g]
        began = next((t for t, *_, p, _, _ in rows if p[g] is not None), np.nan) if x["opens_s"] or x["opens_when_reached"] else net.when[i]           # behind a valve the melt waits
        way, frozen = net.sealed(g), None
        if pr is not None:
            here = feed.fill.num.unpack(feed.fill.gates[g]) & cavity
            closed = results.sealed(cavity, part, here & ~part if (here & ~part).any() else here, pr.t_freeze)
            both = [t for t in (way, None if closed is None else t_fill + closed) if t is not None]
            frozen = min(both) if both else None
            if way is not None and (closed is None or way < 0.9 * (t_fill + closed)):
                n = net.of[net.way(g)][np.nanargmin(net.frozen[net.way(g)])]
                said.append(f"{x['at']}: the runner freezes before the gate, in channel {net.channels[n].given}, {way:.3g} s after the start of injection")
        gates.append({"gate": x["at"], "reached_s": num(began), "share_of_the_plastic": num(came[g], 3), "pressure_MPa": num(at["p"][i] / 1e6) if at["which"][g] else None, "temperature_C": num(at["T"][i] - C0) if at["which"][g] else None, "frozen_s": num(frozen)})
    channels = []
    for n in range(len(q["channels"])):
        mine = np.flatnonzero(np.array([x.given for x in net.channels])[net.of] == n)
        a = net.up[mine[0]]
        above, T0 = (at["P"], net.T_melt) if a < 0 else (at["p"][a], T_end[a])
        full = mine[at["f"][mine] >= runner.FULL]
        drop = above - at["p"][full].min() if len(full) else None
        channels.append({"channel": n, "pressure_drop_MPa": None if drop is None else 0.0 if abs(drop) < 1e-3 * at["P"] else num(drop / 1e6), "shear_rate_max_1_s": num(feed.rate_max[mine].max(), 3),
                         "melt_gets_hotter_by_C": num(T_end[full[-1]] - T0, 3) if len(full) else None, "solid_after_s": num(net.frozen[mine].max()) if cold[mine[0]] and np.isfinite(net.frozen[mine]).all() else None})
    out = {"volume_cm3": num(1e6 * net.V[cold].sum()), "cavities": int(per), "nozzle_MPa": num(at["P"] / 1e6), "gates_MPa": [x["pressure_MPa"] for x in gates]}
    if pr is not None:
        mass = float(net.mass[cold].sum())
        melt = cold & ~np.isfinite(net.frozen)
        out |= {"mass_g": num(1e3 * mass), "share_of_the_shot": num(mass / (mass + per * shot_mass), 3) if cold.any() else 0.0, "solid_after_s": None if melt.any() or not cold.any() else num(net.frozen[cold].max()),
                "melt_left_at_ejection": num(float((net.w[melt] * ~net.solid[melt] * net.V[melt, None]).sum() / max(net.V[cold].sum(), 1e-300)), 3) if cold.any() else 0.0}
        if melt.any():
            n = net.channels[net.of[melt][np.argmax(net.H[melt])]].given
            said.append(f"the runners are still melt in the middle at ejection, the thickest of these places is in channel {n}: they may stretch or break off, and they can decide the cycle time. A later eject_s shows when they are solid (runners.solid_after_s)")
    lag = [x["reached_s"] for x in gates]
    if None in lag:
        said.append(f"the melt never came to {', '.join(x['gate'] for x in gates if x['reached_s'] is None)}: " + ("it stops on the way" if pr is None else "the cavity was full before it got there"))
    where, t0 = net.pieces() * 1e3, net.when
    drawn = {"from_mm": where[:, 0].round(4), "to_mm": where[:, 1].round(4), "size_mm": (2e3 * np.where(net.m == 1, net.H, np.sqrt(net.A / np.array([x.count for x in net.channels])[net.of] / np.pi))).round(4), "channel": [net.channels[n].given for n in net.of], "hot": net.hot,
             "filled_after_s": t0, "pressure_MPa": at["p"] / 1e6, "temperature_C": T_end - C0, "shear_rate_max_1_s": feed.rate_max, "solid_after_s": np.where(cold, net.frozen, np.nan)}
    clean = lambda a: a if isinstance(a, list) else [None if x is None or not np.isfinite(x) else float(f"{x:.5g}") for x in np.asarray(a, float)] if np.ndim(a) == 1 else np.asarray(a).tolist()
    keep = np.unique(np.linspace(0, len(rows) - 1, min(len(rows), 400)).round().astype(int))
    history = {"runners": {"t": [rows[i][0] for i in keep], "nozzle_MPa": [rows[i][1] / 1e6 for i in keep], "nozzle_cm3_s": [1e6 * rows[i][2] for i in keep], "gates_MPa": [[None if x is None else num(x / 1e6) for x in rows[i][3]] for i in keep],
                           "gates_cm3_s": [[num(1e6 * x / per) for x in rows[i][4]] for i in keep], "gates_C": [[None if x is None else num(x - C0) for x in rows[i][5]] for i in keep]}, "runner_pieces": {k: clean(a) for k, a in drawn.items()}}
    return {"runners": out, "gates": gates, "channels": channels}, history, said


def _write_runners(path, pieces):
    """The runners as lines; ParaView makes tubes of them with its filter of that name, with size_mm as the diameter."""
    ends = np.stack([pieces["from_mm"], pieces["to_mm"]], 1).astype(float)
    vtk.write_vtu(path, ends.reshape(-1, 3), np.arange(2 * len(ends)).reshape(-1, 2), cell_data={k: np.array([np.nan if x is None else x for x in v], float) for k, v in pieces.items() if k not in ("from_mm", "to_mm")})


def _about_cavities(part, g, origin, t_full, mass=None) -> list[dict]:
    """Separate cavities of the model: [{from_mm, to_mm, full_s, mass_g}], or nothing if there is only one. mass: kg per cell."""
    from scipy import ndimage
    label, n = ndimage.label(part)
    if n < 2:
        return []
    h, share, out = np.array(g[:3]), 2 ** sum(g.sym), []
    for i, where in enumerate(ndimage.find_objects(label)):
        m = label[where] == i + 1
        lo = np.array([s.start for s in where])
        t = t_full[where][m]
        out.append({"from_mm": findings.mm(origin + lo * h), "to_mm": findings.mm(origin + np.array([s.stop for s in where]) * h), "full_s": None if np.isfinite(t).mean() < 0.95 else float(f"{np.nanmax(t):.4g}"), **({} if mass is None else {"mass_g": float(f"{1e3 * share * mass[where][m].sum():.4g}")})})
    return out


def _valves(c, v, F, t_fill=None):
    """Which gates are open, as a function of (time, filled fraction) for the filling."""
    masks = F.gates
    reached = [False] * len(masks)

    def which(t, fraction):
        out = []
        for i, x in enumerate(c["gates"]):
            if x["opens_when_reached"] and not reached[i]:
                reached[i] = bool((F.flow.state.numpy()[masks[i]] & 6).any())       # melt from another gate has filled one of its cells
            on = reached[i] if x["opens_when_reached"] else t >= x["opens_s"]
            out.append(bool(on and (x["closes_s"] is None or t < x["closes_s"])))
        return out
    return which


def run(path, *, cell=None, change=None, warp=True, output=None, device=None, threads=None, log=partial(print, flush=True)) -> dict:
    """One run; returns its summary, which is also in <name>.json. cell: mm, instead of cell_mm in the file. change: other entries, see `changed`. warp=False: stop before the elastic step."""
    from .core import law
    from .core.device import Device
    from .core.fill import Filling
    from .core.pack import Packing
    c = load_case(path, output, (change or {}) | ({} if cell is None else {"cell_mm": cell}))
    v, gate, part, remarks = mesh(c)
    cavity, g, num, C0 = v.part, v.g, c["numerics"], 273.15
    share = 2 ** sum(g.sym)                                         # the model is one part in `share`
    log(f"{c['name']}: {cavity.sum()} cells in a grid of {' x '.join(map(str, cavity.shape))}, {g.dx * 1e3:.3g} x {g.dy * 1e3:.3g} x {g.dz * 1e3:.3g} mm, volume {share * cavity.sum() * g.vol * 1e6:.4g} cm3")
    doc = load_yaml(c["material"])
    if doc.get("caution"):
        remarks.append(f"material file: {doc['caution']}")
    remarks += assumed(c)
    for r in remarks:
        log("  note:", r)
    eos, glass, crystals, fibres = tait_from_yaml(doc), solid_from_yaml(doc), crystal.from_yaml(doc), fibre.from_yaml(doc)
    if fibres:
        remarks.append("fibres: taken to point everywhere where the melt enters, which a real gate does not guarantee, and not to change the flow. The plastic is elastic from the moment it sets")
        log("  note:", remarks[-1])
    if glass is None and fibres:
        remarks.append(f"the material file lacks {', '.join(composite.lacking(doc))}: warpage is not calculated")
    elif glass is None:
        remarks.append("the material file has neither relaxation data nor E and nu: solidified plastic is a very viscous fluid in the mould, and warpage is not calculated")
    elif "glass" not in doc and not fibres:
        remarks.append("the material file has no relaxation data: the plastic is elastic from the moment it sets, so stress that would relax just below that temperature stays in")
    elif not fibres and not glass.ageing:
        remarks.append("the material file has no data for relaxation below the transition (ageing_T1, ageing_T10): residual stress is calculated without it, which gives up to twice as much")
    if glass is None or not fibres and not getattr(glass, "ageing", None):
        log("  note:", remarks[-1])
    k, cp = thermal(doc, eos.b5)
    T_melt, T_room = c["melt_C"] + C0, c["room_C"] + C0
    dev, tool, cycle = Device(device, threads), None, None
    t0 = time.time()
    c["output"].mkdir(parents=True, exist_ok=True)
    base = c["output"] / c["name"]
    if c["cooling"]:
        log(f"mould temperature over repeated cycles on {dev.name}")
        m, cycle, tool, more = mould(c, v, doc, eos, log, dev)
        for r in more:
            log("  note:", r)
        remarks += more
        coolant = np.array([np.nan, np.nan] + [x.T for x in m.channels])
        fields = {"start_C": cycle.T_start, "mean_C": cycle.T_mean}
        vtk.write_vtr(f"{base}_tool.vtr", [1e3 * e for e in m.edges], {n: np.where(np.isnan(a), coolant[m.kind], a) - C0 for n, a in fields.items()} | {"kind": m.kind})
    t_mould = time.time()
    F = Filling(cavity, [_region(v, x, c["stl_unit_mm"] * 1e-3) for x in c["gates"]], g.sym, g[:3], lambda d: law.from_yaml(d, doc), T_melt=T_melt, T_wall=0.0, k=k,
                rhocp=float((cp[0] if crystals else cp)(T_melt)) / float(eos.v(2e7, T_melt)), cp=cp, h_wall=[[1e6 * p, h] for p, h in c["h_wall"]] if np.ndim(c["h_wall"]) else c["h_wall"], crystals=crystals, fibres=fibres, device=dev)
    wall = F.T_wall = _wall_temperature(c, v, cycle, F.num)
    if c["inserts"]:
        F.inserts = _heat_of_inserts(c, v, F.num)
    feed, cavities = None, 1
    if c["runners"]:
        T_runner, more = _runner_wall(c, network(c, v), m if cycle else None, cycle)
        feed = F.feed = _feed(c, v, F, eos, k, cp, crystals, T_runner)
        cavities, net = c["runners"]["cavities"], feed.net
        log(f"runners: {len(net.channels)} channels in {net.N} pieces, {1e6 * net.V[~net.hot].sum():.4g} cm3 cold and {1e6 * net.V[net.hot].sum():.4g} cm3 hot")
        for r in more:
            log("  note:", r)
        remarks += more
    now = lambda s, t, d: f"  {s:5d}  {t:.4g} s  {'nozzle' if feed else 'gate'} {d['p_gate'] / 1e6:.3g} MPa  "
    log(f"filling on {dev.name}")
    if np.ndim(c["flow_cm3_s"]):
        x, y = np.array(c["flow_cm3_s"], float).T
        flow = lambda t, frac: float(np.interp(frac, x, y)) * 1e-6 / share
    else:
        flow = c["flow_cm3_s"] * 1e-6 / share if c["flow_cm3_s"] else float(cavities * cavity.sum() * g.vol / c["fill_time_s"])
    ts, ps = np.array(c["pack_MPa"], float).T
    begin = {}

    def hold(t):                                                    # t: since switch-over. The pressure goes from the last one to the profile within ramp_s
        return float(begin["p"] + (np.interp(t, ts, ps) * 1e6 - begin["p"]) * min(1.0, t / num["ramp_s"]))

    def switch(t, frac, p):
        q = c["switch_over"]
        now = (q["filled"] is not None and frac >= q["filled"]) or (q["pressure_MPa"] is not None and p >= q["pressure_MPa"] * 1e6) or (q["time_s"] is not None and t >= q["time_s"])
        if now:
            begin.update(p=p, t=t)
        return now

    open_at = _valves(c, v, F)
    fr = F.run(flow, open_gates=open_at, p_limit=np.inf if c["pressure_limit_MPa"] is None else c["pressure_limit_MPa"] * 1e6, stop_fraction=0.999, switch=switch if c["switch_over"] else None, hold=hold,
               progress=lambda s, d: log(now(s, d["t"], d) + f"filled {d['fraction']:.1%}"))
    box, hf = F.num.unpack, fr.history
    t1, t_fill = time.time(), float(hf["t"][-1])
    if fr.status not in ("ok", "short shot"):
        raise RuntimeError(f"filling ended with status {fr.status!r}")
    nan = lambda a: np.where(cavity, box(a), np.nan)
    velocity = np.where(cavity[..., None], box(fr.speed), 0.0)
    traps, places = findings.air_traps(results.air_traps(cavity, nan(fr.fill_time), g, v.origin), float(np.linalg.norm(np.array(cavity.shape) * g[:3])))
    clamp = share // (2 if g.sym[4] or g.sym[5] else 1)             # a plane of symmetry normal to z does not add area
    out = {"name": c["name"], "case": c["given"], "fingerprint": fingerprint(c), "device": dev.name, "grid": list(cavity.shape), "cell_mm": [1e3 * float(a) for a in g[:3]], "cells": int(cavity.sum()), "modelled_fraction": 1 / share, "voxel_volume_ratio": None if np.isnan(v.fit) else v.fit,
           "status": fr.status, "filled": float(hf["fraction"][-1]), "fill_time_s": t_fill, "switch_over_s": F.t_switch, "pressure_at_95pct_filled_MPa": float(np.interp(0.95, hf["fraction"], hf["p_gate"]) / 1e6),
           "injection_pressure_max_MPa": float(hf["p_gate"].max() / 1e6), "coldest_during_filling_C": float(hf["T_min"].min() - C0), "shear_rate_max_1_s": float(hf["rate_max"].max()),
           "shear_stress_99_9pct_MPa": float(np.nanpercentile(nan(fr.peak_stress), 99.9) / 1e6), "air_traps": traps, "air_trap_count": places}
    angle = results.weld_lines(cavity, velocity, g)
    cells = {"fill_time_s": nan(fr.fill_time), "front_temperature_C": nan(fr.T_front) - C0, "shear_rate_max_1_s": nan(fr.peak_rate), "shear_stress_max_MPa": nan(fr.peak_stress) / 1e6, "weld_line_meeting_angle_deg": angle,
             "wall_thickness_mm": np.where(cavity, results.thickness(cavity, g), np.nan) * 1e3}
    if several := _about_cavities(part, g, v.origin, nan(fr.fill_time)):
        out["cavities"], full = several, [x["full_s"] for x in several]
        out["cavities_full_apart_s"] = apart = None if None in full else float(f"{max(full) - min(full):.4g}")
        if feed and apart and apart > 0.05 * t_fill:
            remarks.append(f"the first cavity is full {apart:.3g} s before the last, which then gets all the melt: other diameters of the runners can balance them (`moldsolve optimise` with the goal cavities_full_apart_s)")
    out |= {"weld_lines": findings.weld_lines(angle, cells["front_temperature_C"], g, v.origin), "weld_line_cells": int(np.isfinite(angle).sum())}
    if fibres:
        turned = np.asarray(box(F.A.numpy()), float)
        ways = np.full(cavity.shape, np.nan)
        ways[cavity] = np.linalg.eigvalsh(fibre.matrix(turned[cavity]))[:, -1]
        cells |= {"fibre_alignment": ways} | {f"fibres_along_{a}": nan(F.A.numpy()[:, i]) for i, a in enumerate("xyz")}
        mix = composite.from_yaml(doc)
        out["fibres"] = {"share_of_volume": mix and mix.share} | {a: float(turned[part][:, i].mean()) for i, a in enumerate("xyz")}
    history = {"fill": {q: hf[q] for q in ("t", "fraction", "p_gate", "flow")} | {"clamp_force_kN": clamp * hf["opening_force"] / 1e3, "T_max_C": hf["T_max"] - C0}}
    failed, steps = [int(hf["failed"].sum())], len(hf["t"])
    from .warpage import voxel_mesh

    view = dict(cavity=cavity, spacing=g[:3], sym=g.sym, origin=v.origin, fields=cells)

    def write():
        if feed:
            _write_runners(f"{base}_runners.vtu", history["runner_pieces"])
        nodes, hexes, ijk = voxel_mesh(cavity, g)
        vtk.write_vtu(f"{base}_mould.vtu", 1e3 * (nodes + v.origin), hexes, cell_data={n: a[tuple(ijk.T)] for n, a in cells.items()})
        out.update(history=history, remarks=remarks)
        if tool:
            out["mould"] = tool

    if fr.status == "short shot":
        remarks.append(f"short shot: the melt stops with {hf['fraction'][-1]:.1%} of the cavity filled. Packing and warpage were not calculated")
        out["clamp_force_max_kN"] = float(history["fill"]["clamp_force_kN"].max())
        if feed:
            more, extra, said = _about_runners(c, v, feed, part, None, t_fill, None, None)
            out |= more
            history |= extra
            remarks += said
        out["wall_time_s"] = {"mould": t_mould - t0, "fill": t1 - t_mould}
        write()
        return _report(c, out, log, view)
    log("packing and cooling")
    if not begin:
        begin.update(p=F.p_gate, t=t_fill)
    late = t_fill - begin["t"]                                      # packing pressure has acted since then
    # The mould opens in z by a length per pascal; relative to the wall thickness, which is taken as the thickness at the thin places.
    give = c["mould_compliance_um_per_MPa"] * 1e-12 / (np.percentile(shape.cells_across(cavity, g)[cavity], 5) * g.dz)
    loose, friction = None, c["friction"] if c["friction"] is not None else value(doc, "friction_steel") if material_has(doc, "friction_steel") else 0.3
    if isinstance(glass, Glass):                                    # an elastic solid forgets where it was held
        loose = shape.columns(cavity, g, F.num.unpack(np.logical_or.reduce(F.gates)))
    P = Packing(F, eos, cp, glass=glass, thin=shape.across_wall(cavity, g) if glass else None, loose=loose, friction=friction, give=float(give), eta_solid=num["eta_solid"], cap_solid=num["eta_max"])
    valve = lambda t: np.logical_or.reduce([a & o for a, o in zip(F.gates, open_at(t_fill + t, 1.0))])
    pr = P.run(lambda t: hold(late + t), gate=valve, valves=lambda t: open_at(t_fill + t, 1.0), t_end=c["eject_s"] - t_fill, T_wall=(lambda t: wall(t_fill + t)) if callable(wall) else wall, dt_max=num["dt_max"], store=(3600 * c["stored_h"], T_room) if c["stored_h"] else None,
               progress=lambda s, d: log(now(s, t_fill + d["t"], d) + f"highest {d['p_max'] / 1e6:.3g} MPa  solid {d['solid']:.1%}"))
    t2, h = time.time(), pr.history
    if pr.status != "ok":
        raise RuntimeError(f"packing ended with status {pr.status!r}")
    soft = float((part & ~np.isfinite(pr.p_freeze)).sum() / part.sum())
    last = findings.last_to_solidify(part, pr.t_freeze, pr.T, t_fill, g, v.origin)
    if soft:
        remarks.append(f"{soft:.2%} of the part is still melt at ejection, hottest at {_place(last[0]['at_mm'])} with {last[0]['temperature_at_ejection_C']:g} C. It sets outside the mould, where nothing holds the shape; what it will lack counts as void or sink mark. "
                       "Eject later: a run with a long eject_s says in last_to_solidify how long it takes")
    if pr.void is not None:
        T_set = sets_at(eos, glass)
        pr.void = results.lacking(pr, g, float(eos.v(0.0, T_set)) if crystals is None else np.asarray(eos.v_partly(0.0, T_set, pr.crystallised)), float(give))
    failed.append(int(h["failed"].sum()))
    if max(failed):
        remarks.append(f"{failed[0]} solves in {steps} filling steps and {failed[1]} in {len(h['t'])} packing steps did not reach the tolerance")
    history["pack"] = {q: h[q] for q in ("t", "p_gate", "p_max", "mass", "solid")} | {"clamp_force_kN": clamp * h["opening_force"] / 1e3, "T_max_C": h["T_max"] - C0}
    closed = results.sealed(cavity, part, gate & ~part if (gate & ~part).any() else gate, pr.t_freeze)
    if feed:
        more, extra, said = _about_runners(c, v, feed, part, pr, t_fill, share * float(pr.mass[part].sum()), share * float(pr.mass[cavity].sum()))
        out |= more
        history |= extra
        remarks += said
        closed = None if any(x["frozen_s"] is None for x in out["gates"]) else max(x["frozen_s"] for x in out["gates"]) - t_fill
    if several:
        out["cavities"] = _about_cavities(part, g, v.origin, nan(fr.fill_time), pr.mass)
    if early := _ended_early(h["t"], h["mass"], np.array([hold(late + t) for t in h["t"]]), closed, t_fill):
        remarks.append(early)
    out |= {"clamp_force_max_kN": float(max(history["fill"]["clamp_force_kN"].max(), history["pack"]["clamp_force_kN"].max())), "hottest_C": float(max(hf["T_max"].max(), h["T_max"].max()) - C0),
            "gate_frozen_s": None if closed is None else t_fill + closed, "solid_at_ejection": 1 - soft, "all_solid_s": last[0]["solid_after_s"] if last else None, "last_to_solidify": last,
            "part_mass_g": 1e3 * share * float(pr.mass[part].sum()), "shot_mass_g": 1e3 * share * float(pr.mass[cavity].sum())}
    if feed and last and last[0]["solid_after_s"] and (out["runners"]["solid_after_s"] or 0) > 1.1 * last[0]["solid_after_s"]:
        slow = max((x for x in out["channels"] if x["solid_after_s"]), key=lambda x: x["solid_after_s"])
        remarks.append(f"channel {slow['channel']} of the runners is solid only after {slow['solid_after_s']:.3g} s, the part after {last[0]['solid_after_s']:.3g} s: if it were thinner, the cycle could be shorter, at the price of more pressure")
    cells |= {"solid_after_s": t_fill + pr.t_freeze, "pressure_at_solidification_MPa": pr.p_freeze / 1e6, "temperature_at_ejection_C": np.where(cavity, pr.T, np.nan) - C0,
              "volumetric_shrinkage_percent": np.where(cavity, 100 * (1 - np.where(cavity, pr.mass, 1) * (float(eos.v(0.0, T_room)) if crystals is None else np.asarray(eos.v_partly(0.0, T_room, pr.crystallised))) / g.vol), np.nan)}
    if crystals:
        cells["crystallised_share"] = np.where(cavity, pr.crystallised, np.nan)
        out["crystallised_share"] = {"min": float(pr.crystallised[part].min()), "mean": float(pr.crystallised[part].mean())}
    if pr.void is not None:
        cells["missing_depth_um"] = np.where(cavity, 1e6 * results.missing_depth(cavity, pr.void, g), np.nan)
        out |= {"missing_depth_max_um": float(np.nanmax(cells["missing_depth_um"][part])), "deepest_sinks": findings.deepest(part, cells["missing_depth_um"], g, v.origin)}
    if pr.drawn is not None:
        out["contraction_in_mould_percent"] = {a: 100 * float(x) for a, x in zip("xyz", pr.drawn[part].mean(0))}
    if c["inserts"]:
        out["inserts"] = _about_inserts(c, v, F.inserts)
    if tool:
        cells["mould_surface_C"] = np.full(cavity.shape, np.nan)
        cells["mould_surface_C"][cycle.skin] = cycle.at_skin.mean(0) - C0
    write()
    out["wall_time_s"] = {"mould": t_mould - t0, "fill": t1 - t_mould, "pack": t2 - t1}
    state = dict(part=part, origin=v.origin, spacing=g[:3], sym=g.sym, T=pr.T, p=pr.p, mass=pr.mass, p_freeze=pr.p_freeze, give=float(give)) | ({} if glass is None else dict(void=pr.void, stress=pr.stress, slack=pr.slack)) | ({} if pr.modulus is None else dict(modulus=pr.modulus, stored_h=c["stored_h"])) | (dict(crystallised=pr.crystallised) if crystals else {}) | (dict(fibres=turned) if fibres else {}) | (dict(inserts=v.inserts, insert_T=F.inserts.box()) if c["inserts"] else {})
    if warp and glass is not None:
        view |= {"part": part, "warped": _eject(c, doc, state, out, log, dev)}
    elif glass is not None:
        np.savez_compressed(f"{base}_state.npz", **state, cavity=cavity, **{f"field_{n}": a[cavity] for n, a in cells.items()})
    return _report(c, out, log, view)


def finish(path, *, change=None, output=None, device=None, threads=None, log=partial(print, flush=True)) -> dict:
    """The elastic step for a run that was made with warp=False."""
    from .core.device import Device
    c = load_case(path, output, change)
    base = c["output"] / c["name"]
    if not Path(f"{base}_state.npz").is_file():
        raise FileNotFoundError(f"{base}_state.npz is missing: run the case with --no-warp first")
    out = json.loads(Path(f"{base}.json").read_text())
    with np.load(f"{base}_state.npz") as f:
        s = dict(f)
    fields = {n[6:]: np.full(s["cavity"].shape, np.nan) for n in s if n.startswith("field_")}
    for n, a in fields.items():
        a[s["cavity"]] = s[f"field_{n}"]
    warped = _eject(c, load_yaml(c["material"]), s, out, log, Device(device, threads))
    return _report(c, out, log, dict(cavity=s["cavity"], spacing=s["spacing"], sym=s["sym"], origin=s["origin"], fields=fields, part=s["part"], warped=warped))


def _eject(c, doc, state, out, log, dev):
    """Free shrinkage and warpage after ejection; adds its numbers to `out`, writes the part, and returns what the web page shows of it."""
    from scipy import ndimage

    from .warpage import each_body, release, release_with_fibres
    how = c["numerics"]["elastic"]
    log("ejection and warpage")
    t0, g, part, T_room, eos = time.time(), Spacing(*(float(h) for h in state["spacing"]), tuple(bool(b) for b in state["sym"])), state["part"], c["room_C"] + 273.15, tait_from_yaml(doc)
    packed = PackResult(state["T"], state["p"], state["mass"], state["p_freeze"], None, void=state["void"], stress=state["stress"], slack=state.get("slack"), crystallised=state.get("crystallised"), modulus=state.get("modulus"))
    if "stored_h" in state and float(state["stored_h"]) != c["stored_h"]:
        raise ValueError(f"stored_h counts in the packing step: this run was made with {float(state['stored_h']):g}. Calculate it again with the new value")
    held = None
    if "inserts" in state:
        from .insert import metal
        held = metal(state["inserts"], [load_yaml(r["material"]) for r in c["inserts"]], state["insert_T"], T_room)
    if "fibres" in state:
        free = lambda one, metal: release_with_fibres(one, g, packed, eos, composite.from_yaml(doc), state["fibres"], T_room, give=float(state["give"]), device=dev, metal=metal)
    else:
        free = lambda one, metal: release(one, g, packed, eos, solid_from_yaml(doc), T_room, give=float(state["give"]), how=how, metal=metal, **({"device": dev} if how == "warp" else {}))
    cavity = np.isfinite(packed.T) & (packed.mass > 0)
    w, s, left, weight = each_body(part, g, free, held, ndimage.label(cavity if held is None else cavity | held.at)[1])
    size = np.linalg.norm(left, axis=1)
    dev = w.stress - np.trace(w.stress, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
    mises = np.sqrt(1.5 * (dev**2).sum((1, 2)))
    out |= {"mean_linear_shrinkage_percent": -100 * float(s), "warpage_max_um": float(1e6 * size.max()), "warpage_rms_um": float(1e6 * np.sqrt((weight * size**2).sum() / weight.sum())), "residual_stress_mises_max_MPa": float(mises.max() / 1e6), "residual_stress_mises_mean_MPa": float(mises.mean() / 1e6),
            "walls": findings.bent_walls(part, g, state["origin"], left)}
    vtk.write_vtu(f"{c['output'] / c['name']}_part.vtu", 1e3 * (w.nodes + state["origin"]), w.cells, point_data={"displacement_mm": 1e3 * w.displacement, "warpage_mm": 1e3 * left},
                  cell_data={"stress_MPa": w.stress / 1e6, "von_mises_MPa": mises / 1e6})
    out["wall_time_s"]["warp"] = time.time() - t0
    return {"displacement": w.displacement, "warpage": left, "von_mises": mises}


def _report(c, out, log, view):
    base = c["output"] / c["name"]
    report.write(f"{base}.html", out, **view, case_text=c["text"])
    query.save(f"{base}_fields.npz", **view)
    done = [".html", ".json", "_fields.npz", "_mould.vtu"] + (["_part.vtu"] if "warp" in out["wall_time_s"] else ["_state.npz"] if Path(f"{base}_state.npz").exists() else []) + ["_tool.vtr"] * ("mould" in out) + ["_runners.vtu"] * ("runners" in out)
    out["files"] = [f"{base}{e}" for e in done]
    Path(f"{base}.json").write_text(json.dumps(out, indent=1, default=lambda o: np.round(np.asarray(o, float), 9).tolist()))
    for n, x in out.items():
        if n not in ("history", "remarks", "name", "case", "mould", "files", *findings.LISTS):
            log(f"  {n}: {x if not isinstance(x, float) else format(x, '.5g')}")
    for line in findings.lines(out):
        log("  " + line)
    for r in out["remarks"]:
        log("  note:", r)
    log("  written:", ", ".join(out["files"]))
    return out
