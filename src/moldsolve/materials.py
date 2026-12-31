"""Load data/materials/*.yaml into a level-1 Material with a WLF(fictive temperature) shift."""
from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import yaml

from .quench1d import Material


def load_yaml(path: str | Path) -> dict:
    doc = yaml.safe_load(Path(path).read_text())
    if "prony" in doc and isinstance(doc["prony"], str):
        doc["prony"] = yaml.safe_load((Path(path).parent / doc["prony"]).read_text())
    return doc


def value(doc: dict, key: str) -> float:
    v = doc["params"].get(key, {}).get("value")
    if v is None:
        raise KeyError(f"{doc['name']}: parameter {key!r} is missing (null)")
    return float(v)


def table_value(doc: dict, key: str, T: float) -> float:
    """Linear interpolation in the `table` of a material file, T in kelvin. A property with a single entry is constant."""
    t = [(x + 273.15, v) for x, v in zip(doc["table"]["T_C"], doc["table"][key]["values"]) if v is not None]
    if len(t) > 1 and not t[0][0] <= T <= t[-1][0]:
        raise ValueError(f"{doc['name']}: {key} is tabulated from {t[0][0]:.0f} to {t[-1][0]:.0f} K, not at {T:.0f} K")
    x, v = zip(*t)
    return float(jnp.interp(T, jnp.array(x, float), jnp.array(v, float)))


def material_wlf_tf(doc: dict, *, shear: str = "G_exact", **override) -> Material:
    """`override` replaces named scalars (e.g. tau_v=0.02) for sensitivity runs."""
    g = lambda k: override[k] if k in override else value(doc, k)
    pr, K = doc["prony"], g("K")
    k = g("k")
    rhocp = k / g("diffusivity")
    K_l = g("K_l") if "K_l" in doc["params"] else K
    return Material(k_l=k, k_g=k, rhocp_l=rhocp, rhocp_g=rhocp, K_l=K_l, K_g=K,
                    G=jnp.asarray(pr["shear"][shear]) * override.get("G_scale", 1.0), tau=jnp.asarray(pr["shear"]["tau_s"]),
                    alpha_l=g("alpha_l"), alpha_g=g("alpha_g"), Tg=g("Tg"),
                    shift="wlf_tf", shift_params=dict(Tr=g("WLF_Tr"), C1=g("WLF_C1"), C2=g("WLF_C2")),
                    K_eps=jnp.asarray(pr["strain_optical"]["C_eps"]), tau_eps=jnp.asarray(pr["strain_optical"]["tau_s"]),
                    vol_w=jnp.ones(1), vol_tau=jnp.atleast_1d(jnp.asarray(g("tau_v"), float)), T2=g("T2"),
                    variable_props=K_l != K)
