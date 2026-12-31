"""One moulding cycle of a plate with a polymer that has a viscoelastic glass: filling, packing, release. Shared by the comparisons with measured plates (m6, m7)."""
from __future__ import annotations

import time

import jax.numpy as jnp
import numpy as np

from moldsolve.fill3d import fill
from moldsolve.materials import load_yaml, value
from moldsolve.pack3d import PackResult, pack
from moldsolve.pvt import tait_from_yaml
from moldsolve.rheology import cross_7
from moldsolve.viscoelastic import glass_from_yaml


class Polymer:
    """A material file with the data of ps_678e.yaml. beta: 1/GPa at T_melt, replaces the pressure coefficient of the viscosity."""

    def __init__(self, path, *, beta=None, T_melt=None):
        doc = load_yaml(path)
        v = [value(doc, "cross_" + k) for k in ("n", "tau", "H", "T0", "c1", "c2", "s")]
        if beta is not None:
            v[6] = beta * 1e-9 * (v[5] + T_melt - v[3]) / v[4]              # d ln(eta0)/dp = c1 s / (c2 + T - T0)
        self.eos, self.glass = tait_from_yaml(doc), glass_from_yaml(doc)
        self.law = lambda cap: cross_7(*v, eta_max=cap)
        self.k, self.cp_melt, self.cp_glass = (value(doc, n) for n in ("k", "cp_melt", "cp_glass"))

    def cp(self, T):
        return jnp.where(T > self.eos.b5, self.cp_melt, self.cp_glass)


def cycle(m: Polymer, cavity, gate, g, *, flow, T_melt, T_wall, h_wall, hold, t_eject, give=0.0, probes=None, dt_max=0.1, eta_max=1e8, log=None):
    """flow: m^3/s into the modelled part. hold(t): gate pressure t seconds after the end of filling. Returns the state at ejection, the time that filling took, and a summary."""
    show = lambda *names: None if log is None else (lambda step, d: log(step, *(f"{q} {d[q]:.4g}" for q in names)))
    t0 = time.time()
    fr = fill(cavity, gate, flow, g, m.law(1e6), T_melt=T_melt, T_wall=T_wall, h_wall=h_wall, k=m.k, rhocp=m.cp_melt / float(m.eos.v(2e7, T_melt)), stop_fraction=0.999, progress=show("fraction", "p_gate", "krylov"))
    t1, t_fill, p_end = time.time(), float(fr.history["t"][-1]), float(np.asarray(fr.p)[gate].mean())
    r = pack(cavity, gate, fr.f, fr.T, fr.p, g, m.law(eta_max), m.eos, hold(t_fill, p_end), T_melt=T_melt, T_wall=T_wall, h_wall=h_wall, k=m.k, cp=m.cp, glass=m.glass, give=give, probes=probes, t_end=t_eject - t_fill,
             dt_max=dt_max, progress=show("t", "p_gate", "p_max", "solid", "krylov", "residual", "T_max"))
    h = r.history
    info = {"status": [fr.status, r.status], "grid": list(cavity.shape), "cells": int(cavity.sum()), "wall_s": {"fill": t1 - t0, "pack": time.time() - t1}, "fill_time_s": t_fill, "fill_pressure_end_MPa": p_end / 1e6,
            "gate_solid_after_s": float(t_fill + np.nanmax(r.t_freeze[gate])), "all_solid_after_s": float(t_fill + np.nanmax(np.where(cavity, r.t_freeze, 0))), "worst_residual": float(h["residual"].max()),
            "unconverged_steps": int((h["residual"] > 1e-4).sum()), "steps": len(h["t"]), "mass_error": float(np.abs(h["mass_error"]).max()), "hottest_at_ejection_K": float(np.where(cavity, r.T, 0).max())}
    return r, t_fill, info


def free(m: Polymer, r: PackResult, cavity, g, T_room, give=0.0):
    """Release and cooling to T_room."""
    from moldsolve.elastic_backend import release
    return release(cavity, g, r, m.eos, m.glass, T_room, give=give)
