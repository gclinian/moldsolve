"""One web page per run: the part in 3-D with every result, filling as an animation, sections, the warped shape, curves over time and all numbers. The page is a single file without links to the network."""
from __future__ import annotations

import base64
import html
import json
import zlib
from pathlib import Path

import numpy as np

# key: (label, unit, what it says). Values per cell; those of NODAL are at the nodes of the free part
FIELDS = {
    "fill_time_s": ("Fill time", "s", "When the melt front passes. Lines close together: slow front."),
    "front_temperature_C": ("Melt front temperature", "°C", "Temperature of the melt when it arrives. Cold fronts make weak weld lines and flow marks."),
    "shear_rate_max_1_s": ("Highest shear rate while filling", "1/s", "Compare with the limit in the data sheet of the plastic."),
    "shear_stress_max_MPa": ("Highest shear stress while filling", "MPa", "Compare with the limit in the data sheet of the plastic."),
    "weld_line_meeting_angle_deg": ("Weld lines, meeting angle", "°", "Where two fronts meet. 0° is head-on and weakest; above 135° no line is reported."),
    "wall_thickness_mm": ("Wall thickness", "mm", "Shortest straight run through the wall along x, y or z."),
    "solid_after_s": ("Solid after", "s", "Time from the start of injection until the plastic is solid. No value (grey): still molten when the mould opens."),
    "pressure_at_solidification_MPa": ("Pressure at solidification", "MPa", "Decides the local shrinkage: the lower, the more the plastic shrinks."),
    "crystallised_share": ("Crystallised share", "", "How much of what can crystallise has done so at ejection. Where it is low the part will go on shrinking; where it is uneven it warps."),
    "volumetric_shrinkage_percent": ("Volumetric shrinkage", "%", "Volume the plastic lacks at room temperature, compared with the cavity. Should be even."),
    "temperature_at_ejection_C": ("Temperature at ejection", "°C", "When the mould opens."),
    "missing_depth_um": ("Sink mark or void, depth", "µm", "Missing plastic through the wall as a depth: a sink mark of at most this depth, or a void inside."),
    "mould_surface_C": ("Mould surface, mean over the cycle", "°C", "Temperature of the steel next to the plastic."),
    "fibre_alignment": ("Fibre alignment", "", "Largest share of the fibres along one direction: 0.33 they point everywhere, 1 all point the same way. The part is stiffest, and shrinks least, along them."),
    "fibres_along_x": ("Fibres along x", "", "Share of the fibres along x, as the mean square of the cosine: 0.33 if they point everywhere, 1 if all point along x."),
    "fibres_along_y": ("Fibres along y", "", "The same for y."),
    "fibres_along_z": ("Fibres along z", "", "The same for z."),
    "von_mises_MPa": ("Residual stress (von Mises)", "MPa", "What stays in the free part after ejection and cooling."),
}
NODAL = {
    "warpage_um": ("Warpage", "µm", "Change of shape that a mould cut larger by one factor cannot correct."),
    "displacement_um": ("Displacement", "µm", "From the shape of the cavity to the free part at room temperature, shrinkage included."),
}
NUMBERS = {
    "status": ("Filling", "", None), "filled": ("Filled share of the cavity", "%", 100), "fill_time_s": ("Fill time", "s", 1), "switch_over_s": ("Switch-over to packing", "s", 1),
    "injection_pressure_max_MPa": ("Highest injection pressure", "MPa", 1), "pressure_at_95pct_filled_MPa": ("Pressure with 95 % filled", "MPa", 1), "clamp_force_max_kN": ("Highest clamp force", "kN", 1),
    "shear_rate_max_1_s": ("Highest shear rate", "1/s", 1), "shear_stress_99_9pct_MPa": ("Shear stress, 99.9th percentile", "MPa", 1), "coldest_during_filling_C": ("Coldest plastic while filling", "°C", 1),
    "hottest_C": ("Hottest plastic", "°C", 1), "gate_frozen_s": ("Part sealed from the gate after", "s", 1), "solid_at_ejection": ("Solid at ejection", "%", 100), "shot_mass_g": ("Shot mass", "g", 1),
    "part_mass_g": ("Part mass", "g", 1), "missing_depth_max_um": ("Deepest sink mark or void", "µm", 1), "mean_linear_shrinkage_percent": ("Mean linear shrinkage", "%", 1),
    "warpage_max_um": ("Largest warpage", "µm", 1), "warpage_rms_um": ("Warpage, root mean square", "µm", 1), "residual_stress_mises_max_MPa": ("Largest residual stress (von Mises)", "MPa", 1), "residual_stress_mises_mean_MPa": ("Residual stress, mean (von Mises)", "MPa", 1),
}
ALONG = {"fill_time_s": "filled_after_s", "solid_after_s": "solid_after_s", "shear_rate_max_1_s": "shear_rate_max_1_s"}          # fields that the runners have too, and their name there
MANY = 8            # gates with a line of their own in a chart
TILES = ("fill_time_s", "injection_pressure_max_MPa", "clamp_force_max_kN", "gate_frozen_s", "part_mass_g", "mean_linear_shrinkage_percent", "warpage_max_um", "residual_stress_mises_max_MPa")


def _packed(a) -> str:
    return base64.b64encode(zlib.compress(a.tobytes(), 6)).decode()


def _quantised(a):
    """Two bytes per value, 65535 for nan; stored as differences, low bytes first and then high bytes, which compresses well."""
    a = np.asarray(a, float).ravel()
    ok = np.isfinite(a)
    lo, hi = (float(a[ok].min()), float(a[ok].max())) if ok.any() else (0.0, 0.0)
    q = np.full(a.shape, 65535, np.uint16)
    q[ok] = np.round((a[ok] - lo) / ((hi - lo) or 1.0) * 65534).astype(np.uint16)
    d = np.diff(q, prepend=np.uint16(0)).astype("<u2")
    usual = [float(x) for x in np.percentile(a[ok], (0.5, 99.5))] if ok.any() else [lo, hi]
    return {"lo": lo, "hi": hi, "usual": usual, "data": _packed(d.view(np.uint8).reshape(-1, 2).T)}


def _number(x, unit, factor):
    if x is None:
        return "–"
    if isinstance(x, str):
        return {"ok": "complete"}.get(x, x)
    x = x * (factor or 1)
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.3g}" if unit != "%" or abs(x) < 99 else f"{x:.1f}"


def _thinned(h, n=500):
    """At most about n rows of a history, always with the first and the last."""
    m = len(h["t"])
    i = np.unique(np.linspace(0, m - 1, min(m, n)).round().astype(int))
    return {k: [None if not np.isfinite(x) else float(f"{x:.5g}") for x in np.asarray(v, float)[i]] for k, v in h.items()}


def _curves(out):
    """Charts over time. Every chart has one unit; the part before the end of filling can be looked at by itself."""
    f, p = out["history"]["fill"], out["history"].get("pack")
    end = float(np.asarray(f["t"])[-1])
    share, runners = out["modelled_fraction"], out["history"].get("runners")
    fill = {"t": f["t"], "pressure": np.asarray(f["p_gate"]) / 1e6, "clamp": f["clamp_force_kN"], "filled": 100 * np.asarray(f["fraction"]), "flow": np.asarray(f["flow"]) * 1e6 / share}
    fill["hottest"] = f["T_max_C"]
    parts = [fill]
    if p:
        pack = {"hottest": p["T_max_C"], "t": end + np.asarray(p["t"]), "pressure": np.asarray(p["p_gate"]) / 1e6, "clamp": p["clamp_force_kN"], "solid": 100 * np.asarray(p["solid"]), "mass": 1e3 * np.asarray(p["mass"]) / share}
        parts.append(pack)
    gates = []
    if runners:                                                     # a value per gate: two lines with the highest and the lowest one if there are many
        gates, t = [x["gate"] for x in out["gates"]], np.asarray(runners["t"])
        for key in ("gates_MPa", "gates_cm3_s", "gates_C"):
            a = np.array(runners[key], float).reshape(len(t), -1)
            if len(gates) > MANY:
                some = np.isfinite(a).any(1)
                a = np.stack([np.where(some, f(np.where(np.isfinite(a), a, bad), 1), np.nan) for f, bad in ((np.max, -np.inf), (np.min, np.inf))], 1)
            for q in parts:
                q |= {f"{key}{i}": np.interp(q["t"], t, x) for i, x in enumerate(a.T)}
        gates = ["highest of all gates", "lowest of all gates"] if len(gates) > MANY else gates
    parts = [_thinned(q) for q in parts]
    at_gates = lambda key: [[f"{key}{i}", x] for i, x in enumerate(gates)]
    first = [{"title": "Pressure at the gate", "unit": "MPa", "lines": [["pressure", "Pressure"]]}] if not gates else \
        [{"title": "Pressure at the nozzle", "unit": "MPa", "lines": [["pressure", "Nozzle"]]}, {"title": "Pressure at the gates" if len(gates) > 1 else "Pressure at the gate", "unit": "MPa", "lines": at_gates("gates_MPa")}]
    if len(gates) > 1:
        first += [{"title": "Flow rate through the gates into one cavity" if out["runners"]["cavities"] > 1 else "Flow rate through the gates", "unit": "cm³/s", "lines": at_gates("gates_cm3_s")}]
    first += [{"title": "Melt temperature at the gates" if len(gates) > 1 else "Melt temperature at the gate", "unit": "°C", "free": True, "lines": at_gates("gates_C")}] if gates else []
    charts = [*first, {"title": "Clamp force", "unit": "kN", "lines": [["clamp", "Clamp force"]]},
              {"title": "Filled and solid share of the cavity", "unit": "%", "lines": [["filled", "Filled"], ["solid", "Solid"]]}, {"title": "Flow rate out of the nozzle" if gates else "Flow rate into the cavity", "unit": "cm³/s", "lines": [["flow", "Flow rate"]]},
              {"title": "Plastic in the cavity", "unit": "g", "free": True, "lines": [["mass", "Mass"]]}, {"title": "Hottest plastic", "unit": "°C", "lines": [["hottest", "Temperature"]]}]
    have = {k for q in parts for k in q}
    return {"parts": parts, "fill_end": end, "switch_over": out.get("switch_over_s"), "charts": [c for c in charts if any(k in have for k, _ in c["lines"])]}


def _tables(out):
    """Gates, channels and cavities: [title, explanation, heads with their units, rows]."""
    cell, tables = lambda x: "–" if x is None else _number(x, "", 1) if isinstance(x, (int, float)) else x, []
    for key, title, text, columns in (
            ("gates", "Gates", "Pressure and temperature with 95 % of the cavity filled. Even filling: all shares as the parts that the gates feed, and the same pressure.",
             {"gate": "Gate", "reached_s": "Melt arrives after, s", "share_of_the_plastic": "Share of the plastic", "pressure_MPa": "Pressure, MPa", "temperature_C": "Melt, °C", "frozen_s": "Frozen after, s"}),
            ("channels", "Channels of the runners", "Pressure drop and change of the melt temperature with 95 % of the cavity filled; channels numbered as in the case file.",
             {"channel": "Channel", "pressure_drop_MPa": "Pressure drop, MPa", "shear_rate_max_1_s": "Highest shear rate, 1/s", "melt_gets_hotter_by_C": "Melt gets hotter by, °C", "solid_after_s": "Solid after, s"}),
            ("cavities", "Cavities", "Equal cavities should be full at the same time and weigh the same.", {"from_mm": "From, mm", "to_mm": "To, mm", "full_s": "Full after, s", "mass_g": "Mass, g"})):
        if out.get(key):
            use = [k for k in columns if any(k in x for x in out[key])]
            tables.append([title, text, [columns[k] for k in use], [[", ".join(f"{a:.4g}" for a in x[k]) if isinstance(x.get(k), list) else cell(x.get(k)) for k in use] for x in out[key]]])
    return tables


def _runners(out, origin):
    """What the page draws of the runners."""
    q = out["history"].get("runner_pieces")
    if not q:
        return None
    at = 1e3 * np.asarray(origin)
    return {"from": (np.array(q["from_mm"]) - at).round(4).tolist(), "to": (np.array(q["to_mm"]) - at).round(4).tolist(), "size": q["size_mm"], "channel": q["channel"], "values": {k: q[a] for k, a in ALONG.items() if any(x is not None for x in q[a])}, "filled": q["filled_after_s"]}


def write(path, out, *, cavity, spacing, sym, origin, fields, part=None, warped=None, case_text="") -> None:
    """path: of the web page. out: numbers and histories of the run. cavity, part: bool arrays. fields: arrays over the box, nan where there is no value.
    warped: dict with the displacement and the warpage (m) at the nodes of the part and von Mises stress (Pa) of its cells, both in the order of elastic_backend.voxel_mesh."""
    cavity = np.asarray(cavity, bool)
    shown = []
    for k, a in fields.items():
        if k in FIELDS and np.isfinite(a[cavity]).any():
            shown.append({"key": k, "kind": "cell", "flat": k == "weld_line_meeting_angle_deg", **dict(zip(("label", "unit", "help"), FIELDS[k])), **_quantised(a[cavity])})
    if warped:
        mises = np.full(cavity.shape, np.nan)
        mises[part] = np.asarray(warped["von_mises"]) / 1e6
        for k, (label, unit, text) in NODAL.items():
            k = k.removesuffix("_um")
            shown.append({"key": k, "kind": "node", "label": label, "unit": unit, "help": text, **_quantised(1e6 * np.asarray(warped[k]).T)})
        shown.append({"key": "von_mises_MPa", "kind": "cell", "part": True, **dict(zip(("label", "unit", "help"), FIELDS["von_mises_MPa"])), **_quantised(mises[cavity])})
    if "runners" in out:
        r = out["runners"]
        extra = [["Volume of the cold runners", "cm³", _number(r["volume_cm3"], "", 1)]] + ([["Mass of the cold runners", "g", _number(r["mass_g"], "", 1)], ["Their share of the shot", "%", _number(r["share_of_the_shot"], "%", 100)], ["Runners solid after", "s", _number(r["solid_after_s"], "", 1)]] if "mass_g" in r else [])
    else:
        extra = []
    numbers = [[*NUMBERS[k][:2], _number(out[k], *NUMBERS[k][1:])] for k in NUMBERS if k in out] + extra
    data = {"name": out["name"], "line": f"{out['cells']:,} cells of {' × '.join(format(x, '.3g') for x in out['cell_mm'])} mm" + (f", 1/{round(1 / out['modelled_fraction'])} of the part modelled" if out["modelled_fraction"] < 1 else "") + f" · {out['device']} · {sum(out['wall_time_s'].values()):.3g} s",
            "tiles": [[*NUMBERS[k][:2], _number(out[k], *NUMBERS[k][1:])] for k in TILES if k in out], "numbers": numbers, "remarks": out.get("remarks", []), "traps": out.get("air_traps", []), "case": case_text,
            "grid": {"n": list(cavity.shape), "h": [1e3 * float(h) for h in spacing[:3]], "origin": [1e3 * float(x) for x in origin], "sym": [bool(b) for b in sym], "cavity": _packed(np.packbits(cavity)),
                     "part": None if part is None else _packed(np.packbits(np.asarray(part, bool)))},
            "fields": shown, "curves": _curves(out), "tables": _tables(out), "runners": _runners(out, origin)}
    page = (Path(__file__).parent / "report.html").read_text()
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    Path(path).write_text(page.replace("@@TITLE@@", html.escape(out["name"])).replace("@@DATA@@", text))
