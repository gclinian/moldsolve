"""Equation of state and heat capacity for the kernels. SI units.

Tait with two domains, as in commercial data sheets, with the extra term b7 exp(b8 (T - b5) - b9 p) of semi-crystalline plastics:

    v(p, T) = v0 (1 - C ln(1 + p / B)) + vt ,   v0 = b1 + b2 (T - b5) ,   B = b3 exp(-b4 (T - b5)) ,   solid below b5 + b6 p

or a linear law, for tests with exact solutions.
"""
import numpy as np
import warp as wp

D = wp.float64
F = wp.float32


@wp.struct
class Eos:
    linear: int
    liquid: wp.vec4d        # b1, b2, b3, b4. Linear law: v0, kappa, alpha, T0
    solid: wp.vec4d
    b5: D
    b6: D
    b7: D
    b8: D
    b9: D
    C: D
    later: D                # K, how far below the transition the plastic counts as solid (see pvt.Tait.later)
    width: D                # K, the two branches are blended, because published fits do not meet exactly
    cp: wp.array(dtype=F)   # J/kg/K at 200, 201, ... K


@wp.func
def transition(e: Eos, p: D) -> D:
    return e.b5 + e.b6 * p


@wp.func
def branch(e: Eos, b: wp.vec4d, extra: D, p: D, T: D) -> wp.vec3d:
    """v, -dv/dp, dv/dT"""
    d = T - e.b5
    v0, B = b[0] + b[1] * d, b[2] * wp.exp(-b[3] * d)
    ln = wp.log(D(1.0) + p / B)
    x = D(0.0)
    if extra > D(0.0):
        x = extra * wp.exp(wp.min(e.b8 * d, D(50.0)) - e.b9 * p)
    return wp.vec3d(v0 * (D(1.0) - e.C * ln) + x, v0 * e.C / (B + p) + e.b9 * x, b[1] * (D(1.0) - e.C * ln) - v0 * e.C * p * b[3] / (B + p) + e.b8 * x)


@wp.func
def volume(e: Eos, p: D, T: D) -> wp.vec3d:
    return volume_of(e, p, T, D(-1.0))


@wp.func
def volume_of(e: Eos, p: D, T: D, melt: D) -> wp.vec3d:
    """Specific volume, its compressibility -(dv/dp)/v and its expansion dv/dT. Both along the branches: the small jump between them is left out of the
    compressibility, but not of dv/dT. melt: share of the plastic that is not solid, where that is known; below zero it follows from the temperature."""
    if e.linear != 0:
        b = e.liquid
        v = b[0] * (D(1.0) - b[1] * p + b[2] * (T - b[3]))
        return wp.vec3d(v, b[1] * b[0] / v, b[0] * b[2])
    if melt >= D(0.0):
        l, s = branch(e, e.liquid, D(0.0), p, T), branch(e, e.solid, D(0.0), p, T)
        v = melt * l[0] + (D(1.0) - melt) * s[0]
        return wp.vec3d(v, (melt * l[1] + (D(1.0) - melt) * s[1]) / v, melt * l[2] + (D(1.0) - melt) * s[2])
    l, s = branch(e, e.liquid, D(0.0), p, T), branch(e, e.solid, e.b7, p, T)
    w = D(1.0) / (D(1.0) + wp.exp(wp.clamp(-(T - transition(e, p)) / e.width, D(-500.0), D(500.0))))
    v = w * l[0] + (D(1.0) - w) * s[0]
    return wp.vec3d(v, (w * l[1] + (D(1.0) - w) * s[1]) / v, w * l[2] + (D(1.0) - w) * s[2] + w * (D(1.0) - w) / e.width * (l[0] - s[0]))


@wp.func
def warming_by_pressure(v: wp.vec3d, cp: D, T: D) -> D:
    """dT/dp without exchange of heat, T (dv/dT) / cp. No substance can have cp below T (dv/dT)^2 / (-dv/dp). Material data often miss this where a plastic crystallises: the volume has its
    steep part there, but the heat capacity no peak. Pressure and temperature would then drive each other on, so the expansion counts only as far as the heat capacity allows."""
    return T * wp.min(v[2], wp.sqrt(D(0.5) * cp * v[0] * v[1] / T)) / cp


@wp.func
def heat_capacity(e: Eos, T: F) -> F:
    y = wp.clamp(T - F(200.0), F(0.0), F(599.0))
    i = int(y)
    a = y - F(i)
    return e.cp[i] * (F(1.0) - a) + e.cp[i + 1] * a


def make(dev, eos, cp) -> Eos:
    """eos: pvt.Tait or pvt.Linear. cp: a value or a function of the temperature in kelvin."""
    from ..pvt import Linear
    e = Eos()
    if isinstance(eos, Linear):
        e.linear, e.liquid, e.b5 = 1, wp.vec4d(eos.v0, eos.kappa, eos.alpha, eos.T0), eos.T_freeze
    else:
        e.liquid, e.solid = wp.vec4d(eos.b1L, eos.b2L, eos.b3L, eos.b4L), wp.vec4d(eos.b1S, eos.b2S, eos.b3S, eos.b4S)
        e.b5, e.b6, e.C, e.width, e.later = eos.b5, eos.b6, eos.C, eos.width, getattr(eos, "later", 0.0)
        e.b7, e.b8, e.b9 = (float(getattr(eos, k, 0.0)) for k in ("b7", "b8", "b9"))
    T = np.arange(200.0, 802.0)
    e.cp = dev.array(np.asarray(np.broadcast_to(np.asarray(cp(T) if callable(cp) else cp, float), T.shape), np.float32), F)
    return e
