"""One moulding cycle of a plate with a polymer that has a viscoelastic glass: filling, packing, release. Shared by the comparisons with measured plates, for both solvers."""
from __future__ import annotations

import time

import numpy as np

from moldsolve.materials import has, load_yaml, thermal, value
from moldsolve.results import PackResult
from moldsolve.pvt import tait_from_yaml
from moldsolve.shape import across_wall, columns
from moldsolve.viscoelastic import glass_from_yaml


class Polymer:
    """A material file with the data of ps_678e.yaml. beta: 1/GPa at T_melt, replaces the pressure coefficient of the viscosity."""

    def __init__(self, path, *, beta=None, T_melt=None, ageing=True):
        doc = load_yaml(path)
        v = [value(doc, "cross_" + k) for k in (("n", "tau", "H", "T0", "c1", "c2", "s") if has(doc, "cross_H") else ("n", "tau", "D1", "D2", "A1", "A2", "D3"))]      # two ways to write the same law
        if beta is not None:
            v[6] = beta * 1e-9 * (v[5] + T_melt - v[3]) / v[4]              # d ln(eta0)/dp = c1 s / (c2 + T - T0)
        self.eos, self.glass = tait_from_yaml(doc), glass_from_yaml(doc)
        self.friction = value(doc, "friction_steel")
        if not ageing:
            self.glass = self.glass._replace(ageing=None)
        self.cross, self.k = v, value(doc, "k")
        self.cp = thermal(doc, self.eos.b5)[1]
        self.cp_melt, self.cp_glass = (float(self.cp(T)) for T in (T_melt or self.eos.b5 + 100.0, self.eos.b5 - 50.0))          # of the melt as it comes in, and of the glass


def cycle(m: Polymer, cavity, gate, g, *, flow, T_melt, T_wall, h_wall, hold, t_eject, give=0.0, probes=(), dt_max=0.1, eta_max=1e8, solver="warp", device=None, log=None, held=False, friction=None, store=(86400.0, 296.0)):
    """flow: m^3/s into the modelled part. hold(t_fill, p_end)(t): gate pressure t seconds after the end of filling. friction: coefficient between plate and mould, by default that of the material file. held: the mould holds the plate in its plane until ejection, as in all versions up to 0.2.0. store: s and K between ejection and the measurement.
    Returns the state at ejection, the time that filling took, and a summary."""
    show = lambda *names: None if log is None else (lambda step, d: log(step, *(f"{q} {d[q]:.4g}" for q in names)))
    rhocp, t0, more = m.cp_melt / float(m.eos.v(2e7, T_melt)), time.time(), {}
    if solver == "warp":
        from moldsolve.core import law
        from moldsolve.core.device import Device
        from moldsolve.core.fill import Filling
        from moldsolve.core.pack import Packing
        n, tau, *shift = m.cross
        wall = np.broadcast_to(T_wall, cavity.shape) if np.ndim(T_wall) else T_wall
        F = Filling(cavity, [gate], g.sym, g[:3], lambda d: law.make(d, law.cross(n), law.wlf_shift(*shift), tau), T_melt=T_melt, T_wall=lambda t: wall, k=m.k, rhocp=rhocp, h_wall=h_wall, device=Device(device))
        name = F.dev.name
        fr = F.run(flow, stop_fraction=0.999, progress=show("fraction", "p_gate", "krylov"))
        t1, t_fill, p_end = time.time(), float(fr.history["t"][-1]), F.p_gate
        P = Packing(F, m.eos, m.cp, glass=m.glass, thin=across_wall(cavity, g), loose=None if held else columns(cavity, g, gate), friction=m.friction if friction is None else friction, give=give, cap_solid=eta_max)
        r = P.run(hold(t_fill, p_end), t_end=t_eject - t_fill, dt_max=dt_max, probes=probes, store=store, progress=show("t", "p_gate", "p_max", "solid", "krylov", "T_max"))
        more = {"failed_solves": [int(x.history["failed"].sum()) for x in (fr, r)], "krylov_per_step": [float(x.history["krylov"].mean()) for x in (fr, r)]}
    else:
        import jax
        import jax.numpy as jnp
        from moldsolve.reference.fill3d import fill
        from moldsolve.reference.pack3d import pack
        from moldsolve.rheology import cross_7
        name = jax.devices()[0].device_kind
        fr = fill(cavity, gate, flow, g, cross_7(*m.cross, eta_max=1e6), T_melt=T_melt, T_wall=T_wall, h_wall=h_wall, k=m.k, rhocp=rhocp, stop_fraction=0.999, progress=show("fraction", "p_gate", "krylov"))
        t1, t_fill, p_end = time.time(), float(fr.history["t"][-1]), float(np.asarray(fr.p)[gate].mean())
        r = pack(cavity, gate, fr.f, fr.T, fr.p, g, cross_7(*m.cross, eta_max=eta_max), m.eos, hold(t_fill, p_end), T_melt=T_melt, T_wall=T_wall, h_wall=h_wall, k=m.k, cp=lambda T: jnp.where(T > m.eos.b5, m.cp_melt, m.cp_glass),
                 glass=m.glass, give=give, probes=probes or None, t_end=t_eject - t_fill, dt_max=dt_max, progress=show("t", "p_gate", "p_max", "solid", "krylov", "residual", "T_max"))
    h = r.history
    info = {"solver": solver, "platform": name, "status": [fr.status, r.status], "grid": list(cavity.shape), "cells": int(cavity.sum()), "wall_s": {"fill": t1 - t0, "pack": time.time() - t1}, "fill_time_s": t_fill,
            "fill_pressure_end_MPa": p_end / 1e6, "gate_solid_after_s": float(t_fill + np.nanmax(r.t_freeze[gate])), "all_solid_after_s": float(t_fill + np.nanmax(np.where(cavity, r.t_freeze, 0))),
            "steps": [len(fr.history["t"]), len(h["t"])], "worst_residual": float(h["residual"].max()), "mass_error": float(np.abs(h["mass_error"]).max()), "hottest_at_ejection_K": float(np.where(cavity, r.T, 0).max())} | more
    return r, t_fill, info


def free(m: Polymer, r: PackResult, cavity, g, T_room, give=0.0):
    """Release and cooling to T_room."""
    from moldsolve.warpage import release
    return release(cavity, g, r, m.eos, m.glass, T_room, give=give)
