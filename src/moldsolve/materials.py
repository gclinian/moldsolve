"""Reads material files (moldsolve/data/*.yaml)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

DATA = Path(__file__).with_name("data")


def find(name: str | Path, base: Path | None = None) -> Path:
    """A material file: a path (relative to base), or the name of a file that comes with the program, with or without .yaml."""
    given = Path(name)
    own = (base or Path()) / given
    if own.is_file():
        return own
    built_in = DATA / f"{given.name.removesuffix('.yaml')}.yaml"
    if len(given.parts) == 1 and built_in.is_file():
        return built_in
    raise FileNotFoundError(f"material {str(name)!r}: there is no such file, and the materials that come with the program are {', '.join(sorted(f.stem for f in DATA.glob('*.yaml')))}")


def load_yaml(path: str | Path) -> dict:
    """A material file, by its path or by the name of one that comes with the program."""
    path = find(path)
    doc = yaml.safe_load(path.read_text())
    if "prony" in doc and isinstance(doc["prony"], str):
        doc["prony"] = yaml.safe_load((path.parent / doc["prony"]).read_text())
    return doc


def value(doc: dict, key: str) -> float:
    """A parameter in SI units, written either as a number or as {value: ..., unit: ..., source: ...}."""
    v = doc["params"].get(key, {})
    v = v.get("value") if isinstance(v, dict) else v
    if v is None:
        raise KeyError(f"{doc['name']}: parameter {key!r} is missing (null)")
    return float(v)


def table_value(doc: dict, key: str, T: float) -> float:
    """Linear interpolation in the `table` of a material file, T in kelvin. A property with a single entry is constant."""
    t = [(x + 273.15, v) for x, v in zip(doc["table"]["T_C"], doc["table"][key]["values"]) if v is not None]
    if len(t) > 1 and not t[0][0] <= T <= t[-1][0]:
        raise ValueError(f"{doc['name']}: {key} is tabulated from {t[0][0]:.0f} to {t[-1][0]:.0f} K, not at {T:.0f} K")
    x, v = zip(*t)
    return float(np.interp(T, np.array(x, float), np.array(v, float)))


def has(doc: dict, key: str) -> bool:
    v = doc["params"].get(key)
    return (v.get("value") if isinstance(v, dict) else v) is not None


def curve(doc: dict, key: str, melt: str, solid: str, T_solid: float):
    """A thermal property (`cp`, `k`) as a function of the temperature in kelvin: from the table of the material file (constant beyond its ends), from one value for the
    melt and one for the solid (`melt`, `solid`), or from a single value. numpy arrays."""
    row = (doc.get("table") or {}).get(key)
    if row:
        t = [(x + 273.15, v) for x, v in zip(doc["table"]["T_C"], row["values"]) if v is not None]
        if [x for x, _ in t] != sorted({x for x, _ in t}):
            raise ValueError(f"{doc['name']}: the temperatures of the table must rise")
        x, v = np.array(t, float).T
        return lambda T: np.interp(T, x, v)
    a, b = (value(doc, n if has(doc, n) else key) for n in (melt, solid))
    return lambda T: np.where(np.asarray(T) > T_solid, a, b)


def thermal(doc: dict, T_solid: float):
    """Conductivity and heat capacity as functions of the temperature in kelvin; for a plastic with crystallisation kinetics, pairs: of the melt and of what has crystallised."""
    if doc.get("crystallisation"):
        rows = doc.get("table") or {}
        one = lambda *names: curve(doc, *(next(n for n in names if n in rows or has(doc, n)),) * 3, T_solid)
        return tuple((one(f"{n}_melt", n), one(f"{n}_{solid}", f"{n}_solid", n)) for n, solid in (("k", "solid"), ("cp", "glass")))
    return curve(doc, "k", "k_melt", "k_solid", T_solid), curve(doc, "cp", "cp_melt", "cp_glass", T_solid)


def lacking(doc: dict) -> dict[str, list[str]]:
    """What a plastic's file does not have: {"run": for a run at all, "warpage": for warpage and residual stress}. Empty lists: complete."""
    P, rows, crystals = doc.get("params") or {}, doc.get("table") or {}, doc.get("crystallisation")
    gone = lambda *names: [n for n in names if not has(doc, n)]
    law = next((x for x in ("D1", "H", "B") if f"cross_{x}" in P), None)
    run = gone(*(f"cross_{x}" for x in {"D1": ("n", "tau", "D1", "D2", "A1", "A2"), "H": ("n", "tau", "H", "T0", "c1", "c2", "s"), "B": ("n", "tau", "B", "Tb")}[law])) if law else ["viscosity (cross_...)"]
    if "B0L" in P:
        run += gone("b1L", "b2L", "B0L", "B1L", "b1S", "b2S", "B0S", "B1S", "b5", "b6", "C_tait")
    else:
        run += gone(*(f"b{i}{x}" for x in ("ms" if "b1m" in P else "LS") for i in range(1, 5)), "b5", "b6")
    for n in ("k", "cp"):
        for names in ((f"{n}_melt",), (f"{n}_solid", f"{n}_glass")):
            if not any(x in rows or has(doc, x) for x in (n, *names)):
                run.append(names[0])
    if crystals:
        run += [f"crystallisation.{k}" for k, v in crystals.items() if v is None or (isinstance(v, dict) and "value" in v and v["value"] is None)]
    if doc.get("fibres"):
        from .composite import lacking as in_fibres
        run += [f"fibres.{k}" for k in ("aspect", "interaction") if not has({"params": doc["fibres"]}, k)]
        return {"run": run, "warpage": list(dict.fromkeys(run + in_fibres(doc)))}
    solid = gone("WLF_Tr", "WLF_C1", "WLF_C2", "WLF_C3") if "glass" in doc else [] if has(doc, "G_solid") or not gone("E", "nu") or not gone("E_glass", "nu_glass") else ["glass (relaxation data), or E and nu"]
    return {"run": run, "warpage": run + solid}


def overview(path) -> dict:
    """One material file in short: what it is, whether it is complete, and with which settings it was processed in published experiments."""
    path = find(path)
    doc = load_yaml(path)
    built_in = path.parent == DATA
    out = {"material": path.stem if built_in else str(path), "name": doc["name"]}
    table = doc.get("table") or {}
    if "density" in table:                                          # a plastic has p-v-T data instead
        return out | {"use": "coolant" if "viscosity" in table else "metal"}
    gone = lacking(doc)
    out |= {"use": "plastic", "complete": not gone["warpage"]}
    if gone["warpage"]:
        out["missing_for_a_run" if gone["run"] else "missing_for_warpage"] = gone["run"] or gone["warpage"]
    if has(doc, "b5"):
        out["solid_below_C"] = round(value(doc, "b5") - 273.15, 1)
    return out | {"crystallises": bool(doc.get("crystallisation")), "relaxation_data": "glass" in doc, "fibres": bool(doc.get("fibres"))} | {k: doc[k] for k in ("caution", "processed") if doc.get(k)}
