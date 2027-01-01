"""Reads material files (data/materials/*.yaml)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml


def load_yaml(path: str | Path) -> dict:
    doc = yaml.safe_load(Path(path).read_text())
    if "prony" in doc and isinstance(doc["prony"], str):
        doc["prony"] = yaml.safe_load((Path(path).parent / doc["prony"]).read_text())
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
