"""Questions to a finished run, answered with a few numbers instead of files for a viewer: where is a value highest, what is it at a place, along a line, over time; and what differs between runs."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .grid import Spacing
from .report import FIELDS, MANY, NODAL, _curves
from .schema import INSIDE, RESULTS, unit_of

HISTORY = {"pressure": ("gate_pressure_MPa", "pressure at the gate; in packing the one that the machine holds there"), "clamp": ("clamp_force_kN", "force that opens the mould, whole part"), "filled": ("filled_percent", "share of the cavity that the melt has reached"), "solid": ("solid_percent", "share of the plastic in the cavity"),
           "flow": ("flow_cm3_s", "into the whole part"), "mass": ("mass_g", "plastic in the cavity, whole part"), "hottest": ("hottest_C", "hottest plastic in the cavity")}


SPECK = 8           # cells: smaller regions are only counted


def save(path, *, cavity, spacing, sym, origin, fields, part=None, warped=None) -> None:
    """Every field of a run in one file, in the units of the tables in `report`."""
    out = {"cavity": cavity, "part": cavity if part is None else part, "origin_mm": 1e3 * np.asarray(origin), "spacing_mm": 1e3 * np.array(spacing[:3]), "sym": np.array(sym, bool)}
    out |= {f"cell_{n}": a[cavity].astype(np.float32) for n, a in fields.items()}
    if warped:
        mises = np.full(cavity.shape, np.nan, np.float32)
        mises[part] = np.asarray(warped["von_mises"]) / 1e6
        out |= {"cell_von_mises_MPa": mises[cavity], "node_warpage_um": 1e6 * warped["warpage"].astype(np.float32), "node_displacement_um": 1e6 * warped["displacement"].astype(np.float32)}
    np.savez_compressed(path, **out)


def _round(x, digits=5):
    if isinstance(x, dict):
        return {k: _round(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_round(v, digits) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.{digits}g}") + 0.0 if np.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


class Result:
    """A finished run: its summary, its histories and its fields. path: of the <name>.json that the run wrote."""

    def __init__(self, path):
        self.path = Path(path)
        self.summary = json.loads(self.path.read_text())
        if "cells" not in self.summary or "history" not in self.summary:
            raise ValueError(f"{path} is not the summary of a run")

    @cached_property
    def _data(self):
        f = self.path.with_name(self.path.name.removesuffix(".json") + "_fields.npz")
        if not f.is_file():
            raise FileNotFoundError(f"{f} is missing: the fields of this run were not kept. Run the case again")
        with np.load(f) as z:
            return dict(z)

    @cached_property
    def names(self) -> dict[str, tuple[str, str]]:
        """Every field: unit and meaning. Vectors of the free part are there as a length and as x, y and z."""
        out = {n[5:]: FIELDS[n[5:]][1:] for n in self._data if n.startswith("cell_")}
        for n, (_, unit, text) in NODAL.items():
            if f"node_{n}" in self._data:
                out[n] = (unit, text)
                out |= {n.replace("_um", f"_{a}_um"): (unit, f"its {a} component") for a in "xyz"}
        return out

    def _field(self, name):
        """Places (n, 3) in mm, values (n,), and the sign of the value behind each plane of symmetry."""
        if name not in self.names:
            import difflib
            near = difflib.get_close_matches(name, self.names, 1, 0.4)
            raise ValueError(f"no field {name!r} in this run{f'; did you mean {near[0]}?' if near else ''} There are: {', '.join(self.names)}")
        d, sign = self._data, np.ones(3)
        h, o = d["spacing_mm"], d["origin_mm"]
        if f"cell_{name}" in d:
            return o + (np.argwhere(d["cavity"]) + 0.5) * h, d[f"cell_{name}"].astype(float), sign
        from .warpage import voxel_mesh
        nodes = o + voxel_mesh(d["part"], Spacing(*h))[0]
        base, axis = (name, None) if f"node_{name}" in d else (name[:-5] + "_um", "xyz".index(name[-4]))
        a = d[f"node_{base}"].astype(float)
        if axis is None:
            return nodes, np.linalg.norm(a, axis=1), sign
        sign[axis] = -1
        return nodes, a[:, axis], sign

    def _inside(self, x, box):
        return np.ones(len(x), bool) if box is None else ((x >= np.array(box[0])) & (x <= np.array(box[1]))).all(1)

    def _about(self, name):
        unit, meaning = self.names[name]
        return {"field": name, "unit": unit, "meaning": meaning}

    def fields(self) -> list[dict]:
        """Every field with its range."""
        out = []
        for n in self.names:
            a = self._field(n)[1]
            a = a[np.isfinite(a)]
            out.append(self._about(n) | _round({"min": a.min(), "mean": a.mean(), "max": a.max()} if len(a) else {"min": None, "mean": None, "max": None}))
        return out

    def statistics(self, name, box=None) -> dict:
        """Range, mean and percentiles of a field, and where its extremes lie. box: only there, [[x, y, z], [x, y, z]] in mm."""
        x, a, _ = self._field(name)
        here = self._inside(x, box)
        ok = here & np.isfinite(a)
        if not ok.any():
            return self._about(name) | {"points": 0, "without_value": int(here.sum()), "note": "no values" if here.any() else "no part of the model lies in this box"}
        x, v = x[ok], a[ok]
        return self._about(name) | _round({"min": v.min(), "min_at_mm": x[v.argmin()], "max": v.max(), "max_at_mm": x[v.argmax()], "mean": v.mean(), "percentiles": dict(zip(("5", "25", "50", "75", "95", "99"), np.percentile(v, (5, 25, 50, 75, 95, 99)))),
                                           "points": len(v), "without_value": int(here.sum() - len(v))})

    def at(self, name, places) -> list[dict]:
        """Values at places (x, y, z) in mm; null outside of the part. Behind a plane of symmetry the value of the mirrored place."""
        x, a, sign = self._field(name)
        d, out, tree = self._data, [], cKDTree(x)
        for p in np.atleast_2d(np.array(places, float)):
            q, s = p.copy(), 1.0
            for ax in range(3):
                if d["sym"][2 * ax] and q[ax] < d["origin_mm"][ax]:
                    q[ax], s = 2 * d["origin_mm"][ax] - q[ax], s * sign[ax]
            far, i = tree.query(q)
            reach = (np.abs(q - x[i]) <= 0.5001 * d["spacing_mm"] + 1e-9).all()
            out.append({"at_mm": p.tolist(), "value": s * a[i] if reach else None} | ({} if reach else {"nearest_value": s * a[i], "nearest_is_mm_away": far}))
        return _round(out)

    def line(self, name, a, b, points: int = 21) -> dict:
        """Values at equal distances from a to b (mm)."""
        a, b = np.array(a, float), np.array(b, float)
        r = self.at(name, [a + (b - a) * s for s in np.linspace(0, 1, points)])
        return self._about(name) | _round({"from_mm": a, "to_mm": b, "distance_mm": np.linspace(0, np.linalg.norm(b - a), points), "values": [x["value"] for x in r]})

    def extremes(self, name, n: int = 5, lowest=False, box=None) -> dict:
        """The n highest (or lowest) values at places that are apart from each other."""
        x, a, _ = self._field(name)
        ok = np.isfinite(a) & self._inside(x, box)
        x, v = x[ok], a[ok]
        apart = max(3 * float(self._data["spacing_mm"].max()), 0.05 * float(np.linalg.norm(np.ptp(x, 0)))) if len(x) else 0.0
        order, out = np.argsort(v if lowest else -v, kind="stable"), []
        x, v = x[order], v[order]
        while len(v) and len(out) < n:
            out.append({"value": v[0], "at_mm": x[0]})
            rest = ((x - x[0]) ** 2).sum(1) > apart**2
            x, v = x[rest], v[rest]
        return self._about(name) | _round({"lowest" if lowest else "highest": out, "at_least_mm_apart": apart})

    def regions(self, name, above=None, below=None, n: int = 10) -> dict:
        """Connected regions where the field is above or below a value: size, extent, and the extreme value in each. Largest first."""
        d = self._data
        _, a, _ = self._field(name)
        box = np.full(d["cavity"].shape, np.nan)
        if f"cell_{name}" in d:
            box[d["cavity"]] = a
        else:
            from .warpage import voxel_mesh
            _, cells, _ = voxel_mesh(d["part"], Spacing(*d["spacing_mm"]))
            box[d["part"]] = a[cells].mean(1)
        with np.errstate(invalid="ignore"):
            hit = np.isfinite(box) & (box > above if above is not None else True) & (box < below if below is not None else True)
        label, count = ndimage.label(hit, np.ones((3, 3, 3)))
        size = np.bincount(label.ravel())[1:]
        small = int((size < SPECK).sum()) if (size >= SPECK).any() else 0                       # single cells at an edge say little
        h, o, whole = d["spacing_mm"], d["origin_mm"], int(np.isfinite(box).sum())
        found, slices = [], ndimage.find_objects(label)
        for i in np.argsort(-size, kind="stable")[:min(n, count - small)]:
            s = slices[i]
            v = np.where(label[s] == i + 1, box[s], np.nan)
            worst = np.nanargmin(v) if above is None else np.nanargmax(v)
            k = np.unravel_index(worst, v.shape)
            lo = np.array([q.start for q in s])
            found.append({"cells": int(size[i]), "volume_mm3": size[i] * h.prod(), "low_corner_mm": o + lo * h, "high_corner_mm": o + np.array([q.stop for q in s]) * h, "extreme": v[k], "extreme_at_mm": o + (lo + np.array(k) + 0.5) * h})
        return self._about(name) | _round({"above": above, "below": below, "share_of_the_cells_with_a_value": float(hit.sum() / max(whole, 1)), "regions": count - small, "largest": found} | ({f"left_out_with_less_than_{SPECK}_cells": small} if small else {}))

    def history(self, name=None, points: int = 40) -> dict:
        """A quantity over time from the start of injection; without a name, the list of them."""
        parts, have = _curves(self.summary)["parts"], dict(HISTORY)
        if "runners" in self.summary:
            have["pressure"] = ("nozzle_pressure_MPa", "pressure at the nozzle; in packing the one that the machine holds there")
            have["flow"] = ("flow_cm3_s", "out of the nozzle, for all cavities")
            several = len(self.summary["gates"]) > 1
            for i, x in enumerate(self.summary["gates"] if len(self.summary["gates"]) <= MANY else [{"gate": "the gate where it is highest"}, {"gate": "the gate where it is lowest"}]):
                here = f"gate_{i}" if several else "gate"
                have |= {f"gates_MPa{i}": (f"{here}_pressure_MPa", f"pressure at {x['gate']}"), f"gates_cm3_s{i}": (f"{here}_flow_cm3_s", f"through {x['gate']} into one cavity, those behind planes of symmetry included"), f"gates_C{i}": (f"{here}_melt_C", f"melt that comes in at {x['gate']}")}
        have = {new: (old, text) for old, (new, text) in have.items() if any(old in p for p in parts)}
        if name is None:
            return {"histories": {k: text for k, (_, text) in have.items()}}
        if name not in have:
            raise ValueError(f"no history {name!r}; there are {', '.join(have)}")
        rows = [(t, v) for p in parts if have[name][0] in p for t, v in zip(p["t"], p[have[name][0]])]
        t, v = np.array([(a, np.nan if b is None else b) for a, b in rows], float).T
        keep = {*np.linspace(0, len(t) - 1, min(points, len(t))).round().astype(int).tolist(), int(np.nanargmax(v)), int(np.nanargmin(v))}
        i = sorted(keep)
        return {"history": name, "meaning": have[name][1], "filling_ends_s": _round(self.summary["fill_time_s"])} | _round({"time_s": t[i], "values": v[i], "max": np.nanmax(v), "max_at_s": t[int(np.nanargmax(v))]})


def _flat(x, at=""):
    if isinstance(x, dict):
        return {k: v for n, y in x.items() for k, v in _flat(y, f"{at}.{n}" if at else n).items()}
    return {at: x}


def compare(*paths) -> dict:
    """What differs between runs: the entries of their case files, their results with the change from the first run, and their remarks."""
    runs = [Result(p).summary for p in paths]
    cases = [_flat(r.get("case", {})) for r in runs]
    row = lambda rows, k: [r.get(k) for r in rows]
    inputs = {k: row(cases, k) for k in dict.fromkeys(k for c in cases for k in c) if k != "name" and any(c.get(k) != cases[0].get(k) for c in cases)}
    numbers = [_flat({k: v for k, v in r.items() if k not in ("case", "history", "remarks", "name", "fingerprint", "device", "wall_time_s", "air_traps", "grid", "modelled_fraction", "voxel_volume_ratio")} | {"air_trap_count": r.get("air_trap_count", len(r["air_traps"]))}) for r in runs]
    numbers = [{k: v for k, v in r.items() if not isinstance(v, list)} | {f"{k}[{i}].{n}": x.get(n) for k, inside in INSIDE.items() if isinstance(r.get(k), list) for i, x in enumerate(r[k]) for n in inside} for r in numbers]
    out, same = {}, []
    for k in dict.fromkeys(k for r in numbers for k in r):
        v = row(numbers, k)
        if all(x == v[0] for x in v):
            same.append(k)
            continue
        out[k] = {"values": _round(v)}
        unit = unit_of(k) or RESULTS.get(k.split(".")[0], ("",))[0]
        if unit:
            out[k]["unit"] = unit
        if isinstance(v[0], (int, float)):                          # one number with two runs, else one per run after the first
            each = lambda f: (lambda d: d[0] if len(d) == 1 else d)([_round(f(x), 3) if isinstance(x, (int, float)) else None for x in v[1:]])
            out[k]["change"] = each(lambda x: x - v[0])
            if v[0] and unit != "C":
                out[k]["change_percent"] = each(lambda x: 100 * (x / v[0] - 1))
    said = [r.get("remarks", []) for r in runs]
    shared = [x for x in said[0] if all(x in y for y in said)]
    return {"runs": [str(p) for p in paths], "different_input": inputs, "results": out, "same": same, "remarks_on_all": shared, "remarks_on_each": [[x for x in y if x not in shared] for y in said]} | ({} if inputs else {"note": "the case files are the same"})
