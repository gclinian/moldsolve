"""Free quench of a flat plate: temperature, residual stress and birefringence.

Conventions
-----------
z = 0 is the mid-plane and z = b the surface. sigma = sigma_xx = sigma_yy, tension
positive. dn = n_xx - n_zz. alpha_* are LINEAR expansion coefficients.
K_eps multiplies (eps_xx - eps_zz), the definition of Shyu 2001 eq 6 and 8.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..materials import value
from ..viscoelastic import LN10, LOG10_AT_MAX, phi
from .heat import cell_weights, heat_step, z_nodes

R_GAS = 8.314462618

SHIFTS = ("two_branch", "wlf_tf", "tnm")


def decay(memory, amplitude, x, increment):
    """One step of  M_i <- exp(-x_i) M_i + A_i phi(x_i) * increment."""
    return jnp.exp(-x) * memory + amplitude * phi(x) * increment


def log10_shift_two_branch(T, *, Tg, C1, C2, slope_g, dT_cap):
    """Level 0: WLF above Tg, straight line (capped) below."""
    d = T - Tg
    above = d > 0
    wlf = -C1 * d / (C2 + jnp.where(above, d, 0.0))
    return jnp.where(above, wlf, slope_g * jnp.minimum(-d, dT_cap))


def log10_shift_wlf_tf(Tf, *, Tr, C1, C2):
    """WLF evaluated at the fictive ("effective") temperature: Shyu 2003 eq 8, base 10.

    The paper prints `exp`, but its worked numbers (10^24.5, 10^2.65) need base 10.
    """
    d = Tf - Tr
    den = C2 + d
    ok = den > 1e-3
    val = -C1 * d / jnp.where(ok, den, 1.0)
    return jnp.where(ok, jnp.minimum(val, LOG10_AT_MAX), LOG10_AT_MAX)


def log10_shift_tnm(T, Tf, *, dH, x, Tr):
    """Tool-Narayanaswamy-Moynihan shift."""
    val = dH / R_GAS * (x / T + (1.0 - x) / Tf - 1.0 / Tr) / LN10
    return jnp.minimum(val, LOG10_AT_MAX)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Material:
    """All numeric fields are differentiable leaves; `shift` and `variable_props` are static."""

    k_l: Any
    k_g: Any
    rhocp_l: Any
    rhocp_g: Any
    K_l: Any
    K_g: Any
    G: Any                  # (n,) Prony shear moduli, Pa
    tau: Any                # (n,) s, at the shift reference temperature
    alpha_l: Any
    alpha_g: Any
    Tg: Any
    shift_params: dict      # arguments of the chosen shift function
    C_g: Any = 0.0          # level-0 stress-optical coefficient, 1/Pa
    K_eps: Any = field(default_factory=lambda: jnp.zeros(1))
    tau_eps: Any = field(default_factory=lambda: jnp.ones(1))
    vol_w: Any = field(default_factory=lambda: jnp.ones(1))      # Prony weights of M_v (sum = 1)
    vol_tau: Any = field(default_factory=lambda: jnp.ones(1))    # s, at the reference temperature
    T2: Any = 0.0           # equilibrium floor of the fictive temperature, K (0 = none)
    prop_width: Any = 2.0   # K, smoothing of property changes at Tg
    shift: str = field(default="two_branch", metadata={"static": True})
    variable_props: bool = field(default=False, metadata={"static": True})

    def replace(self, **kw) -> "Material":
        return replace(self, **kw)


@dataclass(frozen=True)
class Grid:
    """Static numerical settings. Time steps grow as sinh, from very small to t_end * t_stretch / nt."""

    nz: int = 81
    nt: int = 4000
    z_stretch: float = 1.5
    t_stretch: float = 6.0
    picard: int = 2
    history: bool = False
    segments: int = 1       # > 1 enables gradient checkpointing over that many blocks

    def times(self) -> np.ndarray:
        s = np.linspace(0.0, 1.0, self.nt + 1)
        return s if self.t_stretch == 0 else np.sinh(self.t_stretch * s) / np.sinh(self.t_stretch)


class QuenchResult(NamedTuple):
    z: Any
    T: Any                  # (nt+1, nz) if history else final (nz,)
    sigma: Any              # same layout as T
    sigma_res: Any
    dn_res: Any
    Tf_res: Any
    eps_xx: Any             # in-plane strain, final (scalar)
    diagnostics: dict


def _log10_shift(mat: Material, T, Tf):
    p = mat.shift_params
    if mat.shift == "two_branch":
        return log10_shift_two_branch(T, **p)
    if mat.shift == "wlf_tf":
        return log10_shift_wlf_tf(Tf, **p)
    if mat.shift == "tnm":
        return log10_shift_tnm(T, Tf, **p)
    raise ValueError(f"shift must be one of {SHIFTS}")


@partial(jax.jit, static_argnames=("grid", "level"))
def quench1d(process: dict, material: Material, grid: Grid = Grid(), *, level: int = 1) -> QuenchResult:
    """process: T0, T_inf, h, b, t_end (SI). Safe under jax.vmap, jax.grad and jax.jacfwd.

    level 0: a_T(T), bilinear expansion, dn = C_g * sigma.
    level 1: fictive temperature, photoviscoelastic dn.
    """
    if (level == 0) != (material.shift == "two_branch"):
        raise ValueError("level 0 uses shift='two_branch'; level 1 uses 'wlf_tf' or 'tnm'")
    m, n_ax = material, (slice(None), None)
    T0, T_inf, h, b = (process[k] for k in ("T0", "T_inf", "h", "b"))
    zeta = z_nodes(grid.nz, grid.z_stretch)
    w = jnp.asarray(cell_weights(zeta))
    dz = jnp.asarray(np.diff(zeta)) * b
    times = jnp.asarray(grid.times())
    dts = jnp.diff(times) * process["t_end"]

    if m.variable_props:
        def blend(lo, hi):
            return lambda T: lo + (hi - lo) * jax.nn.sigmoid((T - m.Tg) / m.prop_width)
        k_fn, rc_fn, K_fn = blend(m.k_g, m.k_l), blend(m.rhocp_g, m.rhocp_l), blend(m.K_g, m.K_l)
        picard = grid.picard
    else:
        k_fn, rc_fn, K_fn = (lambda T, v=v: v * jnp.ones_like(T) for v in (m.k_g, m.rhocp_g, m.K_g))
        picard = 0

    G2 = 2.0 * m.G[n_ax]
    tau, tau_e = m.tau[n_ax], m.tau_eps[n_ax]
    vw, vtau = m.vol_w[n_ax], m.vol_tau[n_ax]
    Keps = m.K_eps[n_ax]

    def eps_th(T, Tf):
        if level == 0:
            d = T - m.Tg
            return jnp.where(d > 0, m.alpha_l, m.alpha_g) * d
        return m.alpha_g * T + (m.alpha_l - m.alpha_g) * Tf

    def step(carry, dt):
        T, Tf, R, S, N, sig, eps = carry
        Tn = heat_step(T, dt, k_fn=k_fn, rhocp_fn=rc_fn, h=h, T_inf=T_inf, dz=dz, vol=w * b, picard=picard)
        Tm = 0.5 * (T + Tn)

        if level == 0:
            Tfn, Rn = Tn, R
            dxi = dt * 10.0 ** (-_log10_shift(m, Tm, Tm))
        else:
            Te, Ten = jnp.maximum(T, m.T2), jnp.maximum(Tn, m.T2)
            Tfm = Tf
            for _ in range(3):  # predictor plus two correctors for the Tf-dependent shift
                dxi = dt * 10.0 ** (-_log10_shift(m, Tm, Tfm))
                Rn = decay(R, vw, dxi / vtau, Ten - Te)
                Tfn = Ten - Rn.sum(0)
                Tfm = 0.5 * (Tf + Tfn)

        x = dxi / tau
        E = jnp.exp(-x)
        H = (E * S).sum(0)
        B = (G2 * phi(x)).sum(0)
        K = K_fn(Tm)
        q = -9.0 * K * (eps_th(Tn, Tfn) - eps_th(T, Tf)) - 2.0 * (H - sig)
        den = 2.0 * B + 3.0 * K
        deps = -jnp.sum(w * (H + B * q / den)) / jnp.sum(w * 9.0 * K * B / den)
        D = (9.0 * K * deps + q) / den
        Sn = E * S + G2 * phi(x) * D
        sign = H + B * D
        Nn = N if level == 0 else decay(N, Keps, dxi / tau_e, D)
        out = (Tn, sign) if grid.history else None
        return (Tn, Tfn, Rn, Sn, Nn, sign, eps + deps), out

    nz = grid.nz
    T_init = jnp.full(nz, T0, dtype=float)
    carry = (T_init, jnp.maximum(T_init, m.T2) if level else T_init, jnp.zeros((m.vol_w.shape[0], nz)),
             jnp.zeros((m.G.shape[0], nz)), jnp.zeros((m.K_eps.shape[0], nz)), jnp.zeros(nz), jnp.zeros(()))
    if grid.segments > 1:
        blocks = dts.reshape(grid.segments, -1)
        carry, hist = lax.scan(jax.checkpoint(lambda c, d: lax.scan(step, c, d)), carry, blocks)
        if grid.history:
            hist = jax.tree.map(lambda a: a.reshape(-1, nz), hist)
    else:
        carry, hist = lax.scan(step, carry, dts)
    T, Tf, _, _, N, sig, eps = carry
    dn = m.C_g * sig if level == 0 else N.sum(0)
    if grid.history:
        Th = jnp.concatenate([T_init[None], hist[0]])
        Sh = jnp.concatenate([jnp.zeros((1, nz)), hist[1]])
    else:
        Th, Sh = T, sig
    diag = {"force_balance": jnp.abs(jnp.sum(w * sig)) / jnp.maximum(jnp.sum(w * jnp.abs(sig)), 1e-300),
            "t": times * process["t_end"], "weights": w, "T_surface_minus_Tinf": T[-1] - T_inf}
    return QuenchResult(jnp.asarray(zeta) * b, Th, Sh, sig, dn, Tf, eps, diag)


def synthetic_material() -> Material:
    """Synthetic material for the tests. It does not represent any real plastic."""
    tau = 10.0 ** np.arange(-3.0, 3.01, 0.5)
    return Material(k_l=0.2, k_g=0.2, rhocp_l=1.8e6, rhocp_g=1.8e6, K_l=3e9, K_g=3e9,
                    G=jnp.full(13, 1.1e9 / 13), tau=jnp.asarray(tau), alpha_l=7e-5, alpha_g=7e-5, Tg=378.0,
                    shift_params=dict(Tg=378.0, C1=13.7, C2=50.0, slope_g=0.274, dT_cap=40.0))


def synthetic_process(Bi: float) -> dict:
    b, k, a = 1.5e-3, 0.2, 0.2 / 1.8e6
    t_end = 12 * b * b / a if Bi > 0.5 else 12 * b * b / (a * Bi)
    return dict(T0=430.0, T_inf=296.0, h=Bi * k / b, b=b, t_end=t_end)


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
