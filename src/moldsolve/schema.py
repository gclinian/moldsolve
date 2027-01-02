"""What a case file may contain, in one place: the checks, the defaults and the JSON Schema all come from here. Also the meaning of every number in a summary."""
from __future__ import annotations

import difflib
import re

REQUIRED = object()


class CaseError(ValueError):
    """A case that cannot run as it is. problems: all of them, each with the entry it is about."""

    def __init__(self, problems: list[dict]):
        self.problems = problems
        super().__init__("; ".join(f"{p['at']}: {p['problem']}" if p["at"] else p["problem"] for p in problems))


def _number(text, default=None, **k):
    return {"type": "number", "description": text, "default": default, **k}


def _rows(a, b, **k):
    return {"type": "array", "minItems": 1, "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "description": f"rows [{a}, {b}]", **k}


def _object(text, entries, default=None, **k):
    return {"type": "object", "description": text, "properties": entries, "additionalProperties": False, "required": [n for n, e in entries.items() if e.get("default") is REQUIRED], "default": default, **k}


def _listed(text, item, default=None):
    return {"type": "array", "minItems": 1, "items": item, "description": text, "default": default}


POINT = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
REGION = {
    "box": {"type": "array", "items": POINT, "minItems": 2, "maxItems": 2, "description": "[[x, y, z], [x, y, z]], low and high corner, mm. A cell belongs to it if its centre lies inside", "default": None},
    "centre": {**POINT, "description": "of a sphere, mm; with radius", "default": None},
    "cylinder": {"type": "array", "items": POINT, "minItems": 2, "maxItems": 2, "description": "the two ends of its axis, mm; with radius", "default": None},
    "radius": _number("of the sphere or the cylinder, mm", exclusiveMinimum=0),
    "hole_radius": _number("of a hole along the axis of the cylinder, mm; in an insert, a pin of the mould fills it", exclusiveMinimum=0),
    "stl": {"type": "string", "description": "closed surface of the region", "default": None},
}
GATE = _object("where the melt enters: box, centre with radius, cylinder with radius, or stl. Put it at the far end of the gate land, not at the part itself", REGION | {
    "opens_s": _number("when its valve opens, s", 0.0, minimum=0),
    "opens_when_reached": {"type": "boolean", "description": "the valve opens as soon as melt from another gate arrives", "default": False},
    "closes_s": _number("when its valve shuts, s"),
})
INSERT = _object("metal part that lies in the mould and is moulded in: box, cylinder with radius (and hole_radius), centre with radius, or stl. It may be a hollow in the surface of the part or overlap it; there it takes the place of the plastic", REGION | {
    "material": {"type": "string", "description": "material file of a metal, e.g. brass_cw614n or steel_stavax", "default": REQUIRED},
    "start_C": _number("its temperature when the injection starts: near wall_C if it lies in the closed mould for long, near room_C if it is put in just before", REQUIRED),
    "h_mould": _number("heat transfer between it and the mould, W/m2K; by default that of the plastic, h_wall", exclusiveMinimum=0),
})
CUT = _object("region removed before the part warps, usually the gate", REGION)
CHANNEL = _object("cooling channel(s): straight through the whole mould (along, at_mm), along a line with bends (path_mm), or any closed surface (stl); give flow_l_min or h_film", {
    "along": {"enum": ["x", "y", "z"], "description": "axis of straight channels", "default": None},
    "at_mm": {"type": "array", "minItems": 1, "description": "the two other coordinates of the centre of a straight channel, one pair or a list of pairs", "default": None},
    "path_mm": {"type": "array", "items": POINT, "minItems": 2, "description": "points [x, y, z] that the middle of a channel with bends goes through. Let it end in or beyond the faces of the mould", "default": None},
    "stl": {"type": "string", "description": "closed surface of a channel, STL or STEP, in the unit of the part (stl_unit_mm)", "default": None},
    "diameter_mm": _number("mm; with stl only needed for flow_l_min", exclusiveMinimum=0),
    "coolant_C": _number("temperature of the coolant", REQUIRED),
    "flow_l_min": _number("flow per channel, litres per minute; needs the coolant's material file", exclusiveMinimum=0),
    "h_film": _number("heat transfer to the coolant, W/m2K, instead of flow_l_min", exclusiveMinimum=0),
})
SIZE = {"type": ["number", "array"], "items": {"type": "number", "exclusiveMinimum": 0}, "minItems": 2, "maxItems": 2, "exclusiveMinimum": 0, "default": None}
RUNNER = _object("one channel of the runners, in any direction: round with diameter_mm, or a rectangle or trapezoid with width_mm and height_mm", {
    "path_mm": {"type": "array", "items": POINT, "minItems": 2, "description": "points [x, y, z] that its middle goes through. An end that lies on another channel branches off there", "default": REQUIRED},
    "diameter_mm": {**SIZE, "description": "one value, or [at the first point, at the last point] if it is tapered"},
    "width_mm": _number("of a channel that is not round; for a trapezoid at its wide side", exclusiveMinimum=0),
    "height_mm": _number("of a channel that is not round", exclusiveMinimum=0),
    "bottom_width_mm": _number("of a trapezoid; without it, a rectangle", exclusiveMinimum=0),
    "heated_C": _number("hot runner: temperature of its wall. It is full of melt from the start, and its plastic does not belong to the shot"),
    "count": {"type": "number", "description": "how many of it the mould has, with `cavities` more than 1: 1 for the sprue, 2 after it has branched into two equal ones, and so on, until one leads to every cavity", "default": 1, "minimum": 1},
})
CASE = _object("One injection-moulding run. Lengths in mm, temperatures in C, pressures in MPa. Paths are relative to the case file.", {
    "name": {"type": "string", "description": "of the result files; by default the name of the case file", "default": None},
    "stl": {"type": ["string", "array"], "items": {"type": "string"}, "description": "closed surface of the part with its gate, STL or STEP (with Gmsh), one file or a list; closed shells may overlap", "default": REQUIRED},
    "stl_unit_mm": _number("length of one unit of the STL file in mm (25.4 for inches); not for STEP files", 1.0, exclusiveMinimum=0),
    "cell_mm": {"type": ["number", "array"], "items": {"type": "number", "exclusiveMinimum": 0}, "minItems": 3, "maxItems": 3, "exclusiveMinimum": 0, "default": REQUIRED,
                "description": "cell size, one number or [x, y, z]. 4 cells across the thinnest wall for a usable result, 8 for a good one"},
    "symmetry_mm": {"type": "object", "properties": {a: {"type": "number"} for a in "xyz"}, "additionalProperties": False, "required": [], "default": {}, "description": "planes of symmetry, e.g. {y: 0.0}: only the part above the plane is modelled, results are for the whole part"},
    "gate": {**GATE, "default": None},
    "gates": _listed("several gates, instead of gate", GATE),
    "runners": _object("network of sprue, runners and gates, calculated in one dimension. Then the melt starts at the nozzle, every gate has its own pressure, flow and temperature, and flow rate, pressure limit, switch-over pressure and packing pressure are those at the nozzle", {
        "nozzle_mm": {**POINT, "description": "where the melt comes from the machine: an end of one of the channels", "default": REQUIRED},
        "channels": _listed("sprue, runners and gates, in any order. Every end that leads nowhere must lie at a gate of the part. No loops", RUNNER, REQUIRED),
        "cavities": {"type": "number", "description": "how many equal cavities the mould has, if the STL shows one of them. Different ones belong into the STL, with a gate each", "default": 1, "minimum": 1},
        "wall_C": _number("temperature of the mould around cold runners; by default wall_C, or what cooling gives there without the heat of the runners"),
        "h_wall": _number("heat transfer between runner and mould, W/m2K; by default that of the part", exclusiveMinimum=0),
    }),
    "cut_off": {"type": ["object", "array"], **{k: CUT[k] for k in ("properties", "additionalProperties", "required")}, "items": CUT, "description": "region, or list of regions, removed before the part warps (the gate)", "default": None},
    "material": {"type": "string", "description": "material file, or the name of one that comes with the program (see `moldsolve materials`)", "default": REQUIRED},
    "melt_C": _number("temperature of the melt at the gate, or with runners at the nozzle", REQUIRED),
    "wall_C": _number("fixed temperature of the mould wall; or give cooling"),
    "cooling": _object("mould with cooling channels, whose temperature is calculated; instead of wall_C", {
        "block_mm": {"type": "array", "items": POINT, "minItems": 2, "maxItems": 2, "description": "low and high corner of the mould", "default": REQUIRED},
        "steel": {"type": "string", "description": "material file, e.g. steel_stavax", "default": REQUIRED},
        "coolant": {"type": "string", "description": "material file, e.g. water; needed with flow_l_min", "default": None},
        "channels": _listed("cooling channels", CHANNEL, REQUIRED),
        "open_s": _number("from ejection to the next injection, s", REQUIRED, minimum=0),
        "h_air": _number("outside of the mould, W/m2K", 10.0, minimum=0),
        "air_C": _number("air around the mould", 23.0),
        "largest_cell_mm": _number("largest cell in the steel; a quarter of the channel diameter is fine", 2.0, exclusiveMinimum=0),
    }),
    "h_wall": {"type": ["number", "array"], "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "minItems": 2, "exclusiveMinimum": 0, "default": REQUIRED,
               "description": "heat transfer between plastic and mould, W/m2K: one value, or rows [MPa, W/m2K]"},
    "room_C": _number("room temperature, at which shrinkage and warpage are given", 23.0),
    "stored_h": _number("hours between ejection and the moment for which shape and residual stress are given. The part cools in still air and its stress relaxes meanwhile, quickly at first and ever more slowly; "
                        "counts only for plastics with data for it (ageing_T1 and ageing_T10 in the material file)", 24.0, minimum=0),
    "wall_regions": _listed("parts of the wall with a temperature of their own, e.g. a hot runner", _object("region with its temperature", REGION | {"wall_C": _number("temperature there", REQUIRED)}), []),
    "inserts": _listed("metal parts that are moulded in", INSERT, []),
    "flow_cm3_s": {"type": ["number", "array"], "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "exclusiveMinimum": 0, "default": None,
                   "description": "flow rate into the whole part, or with runners out of the nozzle, for all cavities together: one value, or rows [filled fraction, cm3/s]; or give fill_time_s"},
    "fill_time_s": _number("time in which the cavity fills at a constant flow rate; runners take their time on top. Or give flow_cm3_s", exclusiveMinimum=0),
    "pressure_limit_MPa": _number("limit of the machine; above it the flow falls, which can end in a short shot", exclusiveMinimum=0),
    "switch_over": _object("from filling to packing at the first of these; without it, when the cavity is full", {
        "filled": _number("filled fraction", exclusiveMinimum=0, maximum=1), "pressure_MPa": _number("pressure at the gate, or with runners at the nozzle", exclusiveMinimum=0), "time_s": _number("s", exclusiveMinimum=0)}),
    "pack_MPa": _rows("seconds after switch-over", "pressure at the gate, or with runners at the nozzle, MPa", default=None),
    "pack_pressure_MPa": _number("instead of pack_MPa: constant packing pressure at the gate, or with runners at the nozzle", minimum=0),
    "pack_time_s": _number("with pack_pressure_MPa: how long it lasts after switch-over; then the pressure is released", exclusiveMinimum=0),
    "eject_s": _number("ejection, seconds after the start of injection. To find the cooling time, set it long and read last_to_solidify in the results", REQUIRED, exclusiveMinimum=0),
    "mould_compliance_um_per_MPa": _number("how far the mould opens under pressure; 0 = rigid, which is also taken if nothing is given", 0.0, minimum=0),
    "friction": _number("coefficient of friction between plastic and mould: how much of its shrinkage a wall can do before ejection. By default that of the material, or 0.3; measured on steel 0.24 to 0.65 for PS, PP and PC (10.3390/jmmp10020045)", minimum=0),
    "numerics": _object("leave it out unless you know why", {
        "elastic": {"enum": ["warp", "jax-fem"], "description": "solver of the elastic step", "default": "warp"},
        "dt_max": _number("longest time step in packing, s", 0.1, exclusiveMinimum=0),
        "eta_max": _number("highest viscosity of solid plastic in the mould, Pa s", 1e8, exclusiveMinimum=0),
        "eta_solid": _number("viscosity of solid plastic without any data, Pa s", 1e9, exclusiveMinimum=0),
        "ramp_s": _number("time to reach the packing pressure, s", 0.05, exclusiveMinimum=0)}, {}),
    "output": {"type": "string", "description": "directory for the results", "default": "results"},
})

RESULTS = {             # name in the summary: (unit, meaning)
    "name": ("", "of the case"),
    "case": ("", "the entries of the case file, with the changes made for this run"),
    "fingerprint": ("", "the same for two runs only if case, files and version of the program are the same"),
    "device": ("", "what it was calculated on"),
    "grid": ("cells", "size of the box of cells around the modelled part"),
    "cell_mm": ("mm", "size of a cell after fitting the grid to the part"),
    "cells": ("", "cells in the modelled part"),
    "modelled_fraction": ("", "share of the whole part that was modelled, 0.5 with one plane of symmetry. Masses, volumes and forces are for the whole part"),
    "voxel_volume_ratio": ("", "volume of the cells / volume of the STL surface; null if shells overlap"),
    "status": ("", "ok, or short shot: then the part is not full, and packing and warpage were not calculated"),
    "filled": ("", "filled fraction at the end of filling; 0.999 counts as full"),
    "fill_time_s": ("s", "until the cavity was full, counted from the start of injection, runners included"),
    "runners": ("", "with runners: volume and mass of the cold ones in the whole mould and their share of the shot (waste unless ground up), when they are solid (null: not at ejection), and how the pressure at the nozzle is used up with 95 % of the cavity filled"),
    "gates": ("", "with runners, for every gate in the order of the case: when the melt arrived, its share of the plastic that entered during filling, pressure and temperature there with 95 % of the cavity filled, and when the way from the nozzle to the part froze (null: it had not at ejection)"),
    "channels": ("", "with runners, for every channel in the order of the case: pressure drop with 95 % of the cavity filled, highest shear rate, how much the melt in it got hotter (+) or colder on its way, and when it was solid (null: not at ejection, or it is heated)"),
    "cavities": ("", "if the STL shows several separate cavities: for each, where it lies, when it was full, and its mass. They should be full at the same time and weigh the same, if they are equal"),
    "cavities_full_apart_s": ("s", "if the STL shows several separate cavities: time between the first and the last that was full, 0 in a balanced mould; null if one of them stays short"),
    "switch_over_s": ("s", "when filling passed to packing; null: when the cavity was full"),
    "pressure_at_95pct_filled_MPa": ("MPa", "at the gate, or with runners at the nozzle"),
    "injection_pressure_max_MPa": ("MPa", "highest pressure during filling, at the gate or, with `runners`, at the nozzle. Without `runners`, those of nozzle, sprue and runner come on top, unless they are part of the STL"),
    "coldest_during_filling_C": ("C", "lowest temperature anywhere in the plastic during filling: the skin at the mould, not the melt that flows. Field front_temperature_C has that of the front"),
    "hottest_C": ("C", "highest temperature, with the heat of shearing"),
    "shear_rate_max_1_s": ("1/s", "highest in any cell"),
    "shear_stress_99_9pct_MPa": ("MPa", "exceeded in 0.1 % of the cells only"),
    "air_traps": ("", "places that the melt reaches last from all sides, the last ones first: at_mm, and when they close. Air has no pressure in this calculation"),
    "air_trap_count": ("", "how many such places there are; air_traps lists at most 8"),
    "weld_lines": ("", "places where two fronts met, the longest first, at most 6: corners of the box around each, its diagonal as length_mm (longer than the line itself where the wall is thick), the angle at which the fronts met (0: head-on), and their temperature. The hotter and the less head-on, the stronger"),
    "weld_line_cells": ("", "cells in which two fronts met; field weld_line_meeting_angle_deg shows them"),
    "clamp_force_max_kN": ("kN", "force that opens the mould in z, whole part"),
    "gate_frozen_s": ("s", "when the last way for melt between gate and part had frozen, after the start of injection; null: it had not at ejection. Melt that flows keeps it open, so it depends on the packing"),
    "solid_at_ejection": ("", "share of the part that was solid: cold enough for stress to last in it, some degrees above the `solid_below_C` of `moldsolve materials`, which is the transition in the p-v-T data; or crystallised"),
    "all_solid_s": ("s", "after the start of injection: when the last place is solid, the earliest time to eject. null: still melt somewhere at ejection"),
    "last_to_solidify": ("", "the places that solidify last, and when, after the start of injection. null: still melt at ejection, then the hottest places with their temperature. The first one decides how long the part must cool"),
    "part_mass_g": ("g", "whole part without what cut_off removes"),
    "shot_mass_g": ("g", "with it"),
    "crystallised_share": ("", "of what can crystallise: lowest and mean"),
    "fibres": ("", "share of the volume that is fibre, and how much of them lies along x, y and z, mean over the part (1/3 each: they point everywhere)"),
    "missing_depth_max_um": ("um", "largest sink mark or void, as a depth: the volume missing in the wall there, which shows as a sink mark of at most this depth, as a void inside, or as some of both"),
    "deepest_sinks": ("", "where sink marks or voids are largest, apart from each other, at most 5"),
    "mean_linear_shrinkage_percent": ("%", "factor by which the mould should be larger, from a fit to the whole part"),
    "contraction_in_mould_percent": ("%", "how much of the shrinkage along x, y and z took place inside the mould, mean over the part; the rest comes at ejection. 0 along an axis if steel holds the part there (a core, a pin, a rib at either end) or friction does. Only for plastics with data of their glass"),
    "warpage_max_um": ("um", "largest distance from the uniformly shrunk shape, after the best rigid motion"),
    "warpage_rms_um": ("um", "the same, root mean square"),
    "residual_stress_mises_max_MPa": ("MPa", "highest in any cell. At sharp corners and at inserts it grows with finer cells and has no limit: compare runs with the same cells, or a mean over a region. The largest compression was 0.9 to 1.6 times the measured one in three moulded plates"),
    "residual_stress_mises_mean_MPa": ("MPa", "mean over the part. Much less sensitive than the highest value, which sits in a few cells that set last or at a corner: better for comparing runs"),
    "inserts": ("", "for each insert its volume and mass (whole part), its mean temperature at ejection, and the highest temperature that its surface reached"),
    "walls": ("", "how flat walls normal to an axis are bent after shrinkage is taken out, the most bent first, at most 8. bow_um: how far the middle stands out against the ends, along each other axis; tilt_um: from its low to its high end. Plus is towards the positive direction of normal_to"),
    "mould": ("", "with cooling: cycles calculated, heat per cycle (J), temperature of the cavity surface (C)"),
    "wall_time_s": ("s", "computing time of the steps"),
    "remarks": ("", "what makes these results less certain, or looks wrong in the process. Read them"),
    "history": ("", "over time; better ask with `moldsolve query RESULT.json --history`"),
    "files": ("", "what the run wrote"),
}

INSIDE = {              # numbers inside of these results, with their units. They can be goals and requirements like the others: runners.mass_g, and for the lists gates[1].frozen_s
    "runners": {"volume_cm3": "cm3", "mass_g": "g", "share_of_the_shot": "", "solid_after_s": "s", "nozzle_MPa": "MPa", "melt_left_at_ejection": ""},
    "gates": {"reached_s": "s", "share_of_the_plastic": "", "pressure_MPa": "MPa", "temperature_C": "C", "frozen_s": "s"},
    "channels": {"pressure_drop_MPa": "MPa", "shear_rate_max_1_s": "1/s", "melt_gets_hotter_by_C": "C", "solid_after_s": "s"},
    "cavities": {"full_s": "s", "mass_g": "g"},
}


def unit_of(name: str) -> str | None:
    """Unit of a result, also of one inside of another; None if there is no such result."""
    if name in RESULTS:
        return RESULTS[name][0]
    m = re.fullmatch(r"(\w+)(\[\d+\])?\.(\w+)", name)
    return INSIDE.get(m[1], {}).get(m[3]) if m and (m[2] is None) == (m[1] == "runners") else None


def json_schema() -> dict:
    """CASE as a JSON Schema (draft 2020-12)."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if v is not REQUIRED and not (k == "default" and v is None)}
        return [clean(v) for v in x] if isinstance(x, list) else x
    either = lambda a, b: {"oneOf": [{"required": [a]}, {"required": [b]}]}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "MoldSolve case", **clean(CASE), "allOf": [either("gate", "gates"), either("wall_C", "cooling"), either("flow_cm3_s", "fill_time_s"), either("pack_MPa", "pack_pressure_MPa")], "dependentRequired": {"pack_pressure_MPa": ["pack_time_s"], "pack_time_s": ["pack_pressure_MPa"]}}


KIND = {"number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool), "string": lambda x: isinstance(x, str), "array": lambda x: isinstance(x, (list, tuple)), "object": lambda x: isinstance(x, dict),
        "boolean": lambda x: isinstance(x, bool)}


def problems(x, spec, at="") -> list[dict]:
    """Everything in x that does not fit, as [{at, problem}]. An entry that is null counts as not given."""
    here = lambda text: [{"at": at, "problem": text}]
    kinds = spec.get("type", [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    if kinds and not any(KIND[k](x) for k in kinds):
        hint = " (YAML reads 1e5 as text; write 1.0e+5)" if "number" in kinds and isinstance(x, str) and _reads(x) else ""
        return here(f"must be {' or '.join(kinds)}, not {x!r}{hint}")
    if "enum" in spec and x not in spec["enum"]:
        return here(f"must be one of {spec['enum']}, not {x!r}")
    out = []
    if KIND["number"](x):
        for key, bad, word in (("exclusiveMinimum", lambda v: x <= v, "more than"), ("minimum", lambda v: x < v, "at least"), ("maximum", lambda v: x > v, "at most")):
            if key in spec and bad(spec[key]):
                out += here(f"must be {word} {spec[key]}, not {x}")
    elif KIND["array"](x):
        lo, hi = spec.get("minItems", 0), spec.get("maxItems")
        if len(x) < lo or (hi is not None and len(x) > hi):
            return here(f"needs {lo if lo == hi else f'at least {lo}'} entries, not {len(x)}: {spec.get('description', '')}".rstrip(": "))
        for i, v in enumerate(x):
            out += problems(v, spec.get("items", {}), f"{at}[{i}]")
    elif KIND["object"](x):
        known, dot = spec["properties"], f"{at}." if at else ""
        for k, v in x.items():
            if k not in known:
                near = difflib.get_close_matches(str(k).lower(), known, 1, 0.5)
                out.append({"at": f"{dot}{k}", "problem": f"unknown entry{f'; did you mean {near[0]}?' if near else ''}", "known": sorted(known)})
            elif v is not None:
                out += problems(v, known[k], f"{dot}{k}")
        out += [{"at": f"{dot}{k}", "problem": f"missing: {known[k].get('description', '')}"} for k in spec["required"] if x.get(k) is None]
    return out


def _reads(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def completed(x: dict, spec: dict) -> dict:
    """x with the defaults of spec for what is not given."""
    return {k: e["default"] if x.get(k) is None else x[k] for k, e in spec["properties"].items()}
