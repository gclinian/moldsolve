"""Packs a finished run of examples/fan: data/fan.json with the numbers for the web page, and build/fan.bin.gz with the shape and its colours, from which make_media.mjs draws the films.

    python examples/fan/make_stl.py && moldsolve run examples/fan/case.yaml && moldsolve run examples/fan/case.yaml --cell 0.3333
    cp examples/fan/results/fan.html site/demo/ && python site/make_data.py examples/fan/results/fan_cell0.3333.json

Every colour on the page comes from here: the values of the run, interpolated from the cells to the points of a surface mesh of the part."""
import argparse
import base64
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from moldsolve.materials import load_yaml
from moldsolve.query import Result

HERE = Path(__file__).parent
EXAMPLE = next(p for p in (HERE / "../examples/fan", HERE / "../../examples/fan") if p.is_dir())
sys.path.insert(0, str(EXAMPLE))
from make_stl import TOP, fan, surface  # noqa: E402

CELLS = {"fill": "fill_time_s", "solid": "solid_after_s", "sink": "missing_depth_um", "stress": "von_mises_MPa", "weld": "weld_line_meeting_angle_deg", "eject": "temperature_at_ejection_C"}


def near(points, places, values, reach, k=40):
    """Values at the points from a plane laid through those around each, weighted with the distance; never beyond them. A mean alone would show the steps of the cells where the values
    change fast towards the wall. Only places with a value count."""
    ok = np.isfinite(values)
    tree, places, values, out = cKDTree(places[ok]), places[ok], values[ok], np.empty(len(points))
    for a in range(0, len(points), 50000):
        here = points[a:a + 50000]
        d, i = tree.query(here, k=k, workers=8)
        w, v = np.exp(-((d / reach) ** 2)) + 1e-12, values[i]
        x = np.concatenate([np.ones((*d.shape, 1)), (places[i] - here[:, None]) / reach], 2)
        A = np.einsum("nki,nk,nkj->nij", x, w, x) + 1e-3 * w.sum(1)[:, None, None] * np.diag([0.0, 1.0, 1.0, 1.0])
        out[a:a + 50000] = np.clip(np.linalg.solve(A, np.einsum("nki,nk,nk->ni", x, w, v)[..., None])[:, 0, 0], v.min(1), v.max(1))
    return out


def neighbours(n, triangles):
    """Matrix that gives every point of the surface the mean of its neighbours."""
    e = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    links = coo_matrix((np.ones(len(e)), e.T), (n, n)).tocsr()
    links = ((links + links.T) > 0).astype(float)
    return diags(1 / np.asarray(links.sum(1)).ravel()) @ links


def even(points, mean, rounds=6):
    """Spread the points evenly over the surface, so that its outline has no teeth."""
    d = 1e-3
    for _ in range(rounds):
        points = points + 0.6 * (mean @ points - points)
        for _ in range(2):                                       # back onto the surface
            g = np.stack([fan(*(points + d * k).T) - fan(*(points - d * k).T) for k in np.eye(3)], axis=1) / (2 * d)
            points = points - np.clip(fan(*points.T)[:, None] * g / np.maximum((g**2).sum(1), 0.25)[:, None], -0.3, 0.3)
    return points


def rectilinear(path):
    """Edges and cell data of a .vtr file of vtk.write_vtr."""
    text = Path(path).read_text()
    a = {name: np.frombuffer(base64.b64decode(raw)[8:], {"Int64": "<i8", "Float32": "<f4"}[kind]) for kind, name, raw in re.findall(r'<DataArray type="(\w+)" Name="(\w+)"[^>]*>([^<]*)<', text)}
    edges = [a.pop(n) for n in "xyz"]
    return edges, {n: x.reshape([len(e) - 1 for e in edges], order="F") for n, x in a.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result")
    ap.add_argument("--h", type=float, default=0.4, help="size of the squares of the surface mesh, mm")
    a = ap.parse_args()
    run = Result(a.result)
    s, cell = run.summary, float(np.mean(run._data["spacing_mm"]))
    points, triangles = surface(fan, (-62, -62, -2), (62, 62, 27), a.h)
    mean = neighbours(len(points), triangles)
    points = even(points, mean)
    face = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]])
    normal = np.stack([np.bincount(triangles.ravel(), np.repeat(face[:, a], 3), len(points)) for a in range(3)], axis=1)      # of the triangles: the distance function has creases
    normal += mean @ normal
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    below = points - 0.5 * normal                                # inside the wall, under the surface
    out, about = {}, {}
    for key, name in CELLS.items():
        x, v, _ = run._field(name)
        if key == "weld":                                        # 1 where fronts met head-on, 0 where none met
            v = np.where(np.isfinite(v), np.clip((180 - v) / 180, 0, 1), 0)
        elif key == "solid":
            v = np.where(np.isfinite(v), v, s["ejection_s"] if "ejection_s" in s else np.nanmax(v))
        out[key] = near(below, x, v, (2.0 if key in ("sink", "solid") else 1.5) * cell)
        if key == "solid":                                       # some tenths of a millimetre along the surface: the outer wall is made of steps, which lie at different depths
            for _ in range(8):
                out[key] = 0.5 * (out[key] + mean @ out[key])
        about[key] = {"lo": float(out[key].min()), "hi": float(out[key].max())}
    d3 = run._data
    from moldsolve.grid import Spacing
    from moldsolve.warpage import voxel_mesh
    nodes = d3["origin_mm"] + voxel_mesh(d3["part"], Spacing(*d3["spacing_mm"]))[0]
    warp = np.stack([near(points, nodes, d3["node_warpage_um"][:, i].astype(float), 1.2 * cell) for i in range(3)], axis=1)
    print({k: (round(v["lo"], 3), round(v["hi"], 3)) for k, v in about.items()}, "warpage", np.linalg.norm(warp, axis=1).max())

    def coded(x, bits):
        lo, hi = float(x.min()), float(x.max())
        return np.round((x - lo) / (hi - lo or 1) * (2**bits - 1)).astype(f"<u{bits // 8}"), lo, hi

    blocks, layout = [], []

    def put(name, x, **more):
        x = np.ascontiguousarray(x)
        layout.append({"name": name, "type": x.dtype.str[1:], "n": int(x.size)} | more)
        raw = x.tobytes()
        if x.dtype.itemsize > 1:                                 # bytes of equal weight together: compresses better
            raw = np.frombuffer(raw, np.uint8).reshape(-1, x.dtype.itemsize).T.tobytes()
        blocks.append(raw)

    step = lambda x: np.diff(x, prepend=x.dtype.type(0), axis=0)        # differences, modulo the range of the type
    q = np.round(points / 70 * 32767).astype("<i2")
    for i, n in enumerate("xyz"):
        put(n, step(q[:, i]), delta=True)
        put("n" + n, np.round(normal[:, i] * 32767).astype("<i2"))
    for key, x in out.items():
        c, lo, hi = coded(x, 16 if key == "fill" else 8)
        put(key, step(c) if key == "fill" else c, lo=lo, hi=hi, **({"delta": True} if key == "fill" else {}))
    shade = np.zeros(len(points))                               # how much of the surroundings is open: the distance function tells without rays
    for far, share in ((1.5, 0.3), (4, 0.3), (9, 0.25), (16, 0.15)):
        shade += share * np.clip(fan(*(points + far * normal).T) / far, 0, 1)
    put("ao", np.round(np.clip(shade, 0, 1) * 255).astype("u1"))
    most = float(np.abs(warp).max())
    for i, n in enumerate("xyz"):
        put("w" + n, step(np.round(warp[:, i] / most * 32767).astype("<i2")), delta=True, scale=most)
    t = triangles[np.lexsort(triangles.T[::-1])].astype("<i4")
    put("i0", step(t[:, 0]), delta=True)
    put("i1", t[:, 1] - t[:, 0])
    put("i2", t[:, 2] - t[:, 0])

    ranges = {k: [about[k]["lo"], about[k]["hi"]] for k in ("sink", "stress")} | {"warp": [0.0, float(np.linalg.norm(warp, axis=1).max())]}
    meta = {"points": len(points),"ranges": ranges,  "triangles": len(t), "top": TOP, "unit_mm": 70, "layout": layout}
    tool = Path(a.result).with_name(Path(a.result).name.removesuffix(".json") + "_tool.vtr")
    if tool.is_file():                                           # the temperature of the mould in the plane y = 0
        (ex, ey, ez), f = rectilinear(tool)
        j = int(np.searchsorted(ey, 0.01)) - 1
        mid = [0.5 * (e[1:] + e[:-1]) for e in (ex, ez)]
        px, pz = np.linspace(ex[0], ex[-1], 512, endpoint=False) + (ex[-1] - ex[0]) / 1024, np.linspace(ez[0], ez[-1], 320, endpoint=False) + (ez[-1] - ez[0]) / 640
        at = np.stack(np.meshgrid(px, pz, indexing="ij"), -1)
        T = f["mean_C"][:, j].astype(float)
        T = T[tuple(distance_transform_edt(np.isnan(T), return_distances=False, return_indices=True))]      # the cavity gets the temperature of its wall, so that the steel beside it stays right
        T = RegularGridInterpolator(mid, T, bounds_error=False, fill_value=None)(at)
        kind = f["kind"][:, j][np.clip(np.searchsorted(ex, px) - 1, 0, len(mid[0]) - 1)][:, np.clip(np.searchsorted(ez, pz) - 1, 0, len(mid[1]) - 1)]
        case, here = load_yaml(EXAMPLE / "case.yaml"), np.stack(np.broadcast_arrays(px[:, None], 0.0, pz), -1)
        channel = np.zeros(kind.shape, bool)                     # round, where the cells of the mould are steps
        for c in case["cooling"]["channels"]:
            path = np.array(c["path_mm"], float)
            for p, q in zip(path[:-1], path[1:]):
                along = np.clip(((here - p) @ (q - p)) / ((q - p) @ (q - p)), 0, 1)
                channel |= np.linalg.norm(here - p - along[..., None] * (q - p), axis=-1) < c["diameter_mm"] / 2
        kind = np.where(channel, 2, np.where(kind == 1, 1, 0))
        steel = kind == 0
        lo, hi = float(T[steel].min()), float(T[steel].max())
        put("mould", np.round(np.clip((T - lo) / (hi - lo), 0, 1) * 255).astype("u1").T)
        put("kind", np.clip(kind, 0, 2).astype("u1").T)
        meta["mould"] = {"n": [512, 320], "x": [float(ex[0]), float(ex[-1])], "z": [float(ez[0]), float(ez[-1])], "lo": lo, "hi": hi}
    case = load_yaml(EXAMPLE / "case.yaml")
    meta["channels"] = [{"path": c["path_mm"], "diameter": c["diameter_mm"]} for c in case["cooling"]["channels"]]
    meta["bush"] = {"z": [6, 22], "radius": 4.4, "hole": 2.5}
    meta["case"] = {k: case[k] for k in ("material", "melt_C", "fill_time_s", "pack_MPa", "eject_s")}
    meta["run"] = {k: v for k, v in s.items() if k not in ("case", "files", "history")}
    h = s["history"]
    few = lambda x, i, f=1.0: [float(f"{f * x[k]:.4g}") for k in i]
    i, j = (np.unique(np.linspace(0, len(h[n]["t"]) - 1, m).round().astype(int)) for n, m in (("fill", 120), ("pack", 160)))
    meta["history"] = {"fill": {"t": few(h["fill"]["t"], i), "filled": few(h["fill"]["fraction"], i), "gate_MPa": few(h["fill"]["p_gate"], i, 1e-6)},
                       "pack": {"t": few(h["pack"]["t"], j), "solid": few(h["pack"]["solid"], j), "gate_MPa": few(h["pack"]["p_gate"], j, 1e-6), "max_MPa": few(h["pack"]["p_max"], j, 1e-6)}}
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/fan.json").write_text(json.dumps(meta, separators=(",", ":")))
    (HERE / "build").mkdir(exist_ok=True)
    (HERE / "build/fan.bin.gz").write_bytes(gzip.compress(b"".join(blocks), 6, mtime=0))
    print(f"{len(points)} points, {len(t)} triangles, {(HERE / 'build/fan.bin.gz').stat().st_size / 1e6:.2f} MB")
    figures(s)


def figures(s, seconds=lambda t, en=True: f"{t:.0f} {'s' if en else '秒'}" if t < 100 else f"{t / 60:.1f} {'minutes' if en else '分鐘'}"):
    """The numbers in the text of index.html: every <i data-v="name"> gets its value of this run."""
    w, m = s["wall_time_s"], s["mould"]
    page = HERE / "demo/fan.html"
    v = {"cells": f"{s['cells']:,}", "pressure": f"{s['injection_pressure_max_MPa']:.0f}", "clamp": f"{s['clamp_force_max_kN']:.0f}", "frozen": f"{s['gate_frozen_s']:.1f}", "solid": f"{s['last_to_solidify'][0]['solid_after_s']:.1f}",
         "steel": "{:.0f} to {:.0f}".format(*m["steel_at_start_C"]), "mouldcells": f"{m['cells'] / 1e6:.1f}", "warp": f"{s['warpage_max_um'] / 1e3:.2f}", "shrink": f"{s['mean_linear_shrinkage_percent']:.2f}",
         "fantime": seconds(w["fill"] + w["pack"] + w["warp"]), "fantimezh": seconds(w["fill"] + w["pack"] + w["warp"], False), "mouldtime": seconds(w["mould"]), "mouldtimezh": seconds(w["mould"], False),
         "pagemb": f"{page.stat().st_size / 1e6:.1f}" if page.is_file() else "–"}
    text = (HERE / "index.html").read_text()
    (HERE / "index.html").write_text(re.sub(r'(<i data-v="(\w+)">)[^<]*', lambda x: x[1] + v[x[2]], text))
    for name in ("README.md", "README.zh-TW.md"):                # there the number of cells stands between comments
        f = HERE.parent / name
        f.write_text(re.sub(r"(<!--cells-->)[^<]*", lambda x: x[1] + v["cells"], f.read_text()))
    print(v)


if __name__ == "__main__":
    main()
