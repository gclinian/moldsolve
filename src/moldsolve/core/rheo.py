"""Shear rates and viscosities on the grid, with the profile inside a cell taken into account.

Between two neighbouring velocities across a wall the stress is nearly linear, but the rate follows it with a power of 3 to 5 and with the temperature:
most of the shear happens in a small part of the distance. Taking the viscosity at the middle, or the mean of two cells, gives a flow rate that is
15 to 30 % off with 8 cells across the wall. Here the rate is averaged over the distance, with linear stress and temperature in between:

    effective viscosity on an edge = stress at the edge / mean rate

With 4 cells across the wall the flow rate is then right within about 3 %. A wall edge stands for the half cell next to the wall.

The cold layer on the wall is at first much thinner than a cell. A parabola that matches the mean temperatures of the first two cells and the heat flow through the
contact (`layer`) gives the heat flow into the wall and the temperatures in between.
"""
import warp as wp

from .law import Law, ln_driven, ln_eta0, viscosity, viscosity_from
from .stokes import AB, AF, AV, AV3, AVF, Grid, div_at, has, nbr

F, D = wp.float32, wp.float64
V3, VF4 = wp.vec3f, wp.vec4f


@wp.struct
class Wall:
    """What the wall does to the temperature of its surface."""
    bits: AB                # per cell: bit 2 ax + side is set if that face is on the mould
    T: AF                   # K, temperature of the mould next to the cell
    h: F                    # W/m^2/K, contact; the largest value if it depends on the pressure
    film: AF                # the same per cell, or a single entry: the same everywhere
    k: F                    # W/m/K, plastic; the largest value if it depends on the temperature
    kc: AF                  # the same per cell, or a single entry: the same everywhere
    core: F                 # K, temperature of the melt that comes in: the middle of the part is at most that hot, unless it is heated on the way


@wp.func
def per_kelvin(t: AF, T: F) -> F:
    """Table with one value per kelvin from 200 K on."""
    y = wp.clamp(T - F(200.0), F(0.0), F(600.99))
    i = int(y)
    a = y - F(i)
    return t[i] * (F(1.0) - a) + t[i + 1] * a


@wp.func
def contact(w: Wall, c: int) -> F:
    if w.film.shape[0] == 1:
        return w.h
    return w.film[c]


@wp.kernel(enable_backward=False)
def touch(o: int, p_at: AF, h_at: AF, x: AV, film: AF):
    """Contact as it follows from the pressure of the cell: a straight line between the entries of a table."""
    c = o + wp.tid()
    p, n = F(x[c][3]), p_at.shape[0]
    h = h_at[0]
    for i in range(1, n):
        if p > p_at[i - 1]:
            h = h_at[i - 1] + (h_at[i] - h_at[i - 1]) * wp.min((p - p_at[i - 1]) / (p_at[i] - p_at[i - 1]), F(1.0))
    film[c] = h


@wp.func
def conductivity(w: Wall, c: int) -> F:
    if w.kc.shape[0] == 1:
        return w.k
    return w.kc[c]


@wp.kernel(enable_backward=False)
def conduct(o: int, k_melt: AF, k_solid: AF, melt: AF, T: AF, kc: AF):
    """Conductivity of every cell from its temperature, and from the share that has crystallised if that is known."""
    c = o + wp.tid()
    k = per_kelvin(k_melt, T[c])
    if melt.shape[0] > 1:
        k += (F(1.0) - melt[c]) * (per_kelvin(k_solid, T[c]) - k)
    kc[c] = k


@wp.func
def true_rate(raw: D, factor: F) -> F:
    """A wall is half a cell away: twice the raw difference. factor is the square of that."""
    return F(raw) * wp.sqrt(factor)


@wp.kernel(enable_backward=False)
def rates(o: int, g: Grid, st: AB, factor: AV3, x: AV, E: AVF):
    """Shear rates on the edges xy, xz, yz of every cell, and 2 (Dxx^2 + Dyy^2 + Dzz^2) in the cell."""
    c = o + wp.tid()
    a, b, e = nbr(g, c, 0), nbr(g, c, 2), nbr(g, c, 4)
    xy = (x[c][0] - x[b][0]) * g.ry + (x[c][1] - x[a][1]) * g.rx
    xz = (x[c][0] - x[e][0]) * g.rz + (x[c][2] - x[a][2]) * g.rx
    yz = (x[c][1] - x[e][1]) * g.rz + (x[c][2] - x[b][2]) * g.ry
    n = D(0.0)
    if has(st[c], 2):
        dx, dy, dz = (x[nbr(g, c, 1)][0] - x[c][0]) * g.rx, (x[nbr(g, c, 3)][1] - x[c][1]) * g.ry, (x[nbr(g, c, 5)][2] - x[c][2]) * g.rz
        m = (dx + dy + dz) / D(3.0)
        n = D(2.0) * ((dx - m) * (dx - m) + (dy - m) * (dy - m) + (dz - m) * (dz - m))
    E[c] = VF4(true_rate(xy, factor[c][0]), true_rate(xz, factor[c][1]), true_rate(yz, factor[c][2]), F(n))


@wp.func
def step2(g: Grid, c: int, s1: int, s2: int) -> int:
    """The cell one step along side s1 and one along s2, by whichever way is numbered."""
    a = nbr(g, c, s1)
    r = 0
    if a > 0:
        r = nbr(g, a, s2)
    if r == 0:
        b = nbr(g, c, s2)
        if b > 0:
            r = nbr(g, b, s1)
    return r


@wp.func
def edge_type(a: int, b: int) -> int:
    """xy 0, xz 1, yz 2"""
    return a + b - 1


@wp.func
def shear_stress(E: AVF, H: AV3, c: int, k: int) -> F:
    return E[c][k] * H[c][k]


@wp.func
def companion(g: Grid, E: AVF, H: AV3, c: int, k: int, lo_u: int, hi_w: int) -> F:
    """Mean stress on the four edges of type k around an edge that runs the other way, at the same distance from the wall."""
    d = nbr(g, c, lo_u)
    e = nbr(g, c, hi_w)
    f = step2(g, c, lo_u, hi_w)
    return F(0.25) * (shear_stress(E, H, c, k) + shear_stress(E, H, d, k) + shear_stress(E, H, e, k) + shear_stress(E, H, f, k))


@wp.func
def companion_rate(g: Grid, E: AVF, c: int, k: int, lo_u: int, hi_w: int) -> F:
    return F(0.25) * (E[c][k] + E[nbr(g, c, lo_u)][k] + E[nbr(g, c, hi_w)][k] + E[step2(g, c, lo_u, hi_w)][k])


@wp.func
def deficits(s: F) -> wp.vec2f:
    """What a parabolic layer of thickness s h lacks in the first and in the second cell, per temperature difference."""
    if s <= F(1.0):
        return wp.vec2f(s / F(3.0), F(0.0))
    q = F(1.0) - F(1.0) / s
    q = q * q * q * s / F(3.0)
    return wp.vec2f(s / F(3.0) - q, q)


@wp.func
def ratio(s: F, rh: F) -> F:
    """(T2 - T1) / (T1 - Tw) for a layer of thickness s h. rh = k / (contact h)"""
    m = deficits(s)
    g = s / (s + F(2.0) * rh)
    return g * (m[0] - m[1]) / (F(1.0) - g * m[0])


@wp.func
def layer(T1: F, T2: F, Tw: F, h: F, r: F) -> VF4:
    """Temperature a + b y + c y^2 over the distance y < X from the wall, constant beyond: (a, b, c, X).

    It has the means T1 and T2 in the first two cells, and its slope at the wall is the heat flow through the contact, b r = a - Tw with r = k / contact."""
    dT = T1 - Tw
    if wp.abs(dT) < F(1e-3):
        return VF4(T1, F(0.0), F(0.0), F(1e30))
    rho = (T2 - T1) / dT
    rh = r / h
    if rho >= ratio(F(2.0), rh):                        # the layer reaches through both cells
        b = (T1 - (T2 - T1) / F(6.0) - Tw) / (r + h / F(3.0))
        return VF4(Tw + r * b, b, (T2 - T1 - b * h) / (F(2.0) * h * h), F(1e30))
    s = F(1e-4)
    if rho > F(0.0):                                    # ratio(s) = rho
        c = (F(1.0) + rho) / F(3.0)
        s = wp.max((rho + wp.sqrt(rho * rho + F(8.0) * c * rho * rh)) / (F(2.0) * c), F(1e-4))
        if s > F(1.0):                                  # the layer reaches into the second cell: regula falsi between 1 and 2, right within 3e-5
            lo, hi = F(1.0), F(2.0)
            f_lo, f_hi, last = ratio(lo, rh) - rho, ratio(hi, rh) - rho, F(0.0)
            for _ in range(4):
                if f_hi - f_lo > F(1e-7):               # else s is right already, and this would be 0 / 0
                    s = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
                f = ratio(s, rh) - rho
                if f < F(0.0):
                    lo = s
                    f_lo = f
                    if last < F(0.0):
                        f_hi *= F(0.5)
                    last = F(-1.0)
                else:
                    hi = s
                    f_hi = f
                    if last > F(0.0):
                        f_lo *= F(0.5)
                    last = F(1.0)
    return parabola(T1, Tw, s, h, r)


@wp.func
def parabola(T1: F, Tw: F, s: F, h: F, r: F) -> VF4:
    """The layer of thickness s h with mean temperature T1 in the first cell."""
    x = s * h
    g = x / (x + F(2.0) * r)
    m = deficits(s)
    top = (T1 - Tw) / (F(1.0) - g * m[0])               # To - Tw
    return VF4(Tw + top * (F(1.0) - g), F(2.0) * top * g / x, -top * g / (x * x), x)


@wp.func
def lone(T1: F, Tw: F, core: F, h: F, r: F, most: F, sides: F) -> VF4:
    """The layer if only the mean temperature is known: as thick as it must be for a core at the temperature `core`, at most `most` h; then the core cools."""
    lack = F(1.0) - (T1 - Tw) / wp.where(wp.abs(core - Tw) > F(1e-3), core - Tw, F(1e-3))
    s = most
    if lack <= F(0.0):
        s = F(1e-4)
    elif lack < sides * most * most * h / (most * h + F(2.0) * r) / F(3.0):
        x = lack * F(1.5) / sides                       # s^2 h / (s h + 2 r) sides / 3 = lack
        s = wp.max(x + wp.sqrt(x * x + F(6.0) * lack * r / (h * sides)), F(1e-4))
    g = s * h / (s * h + F(2.0) * r)
    top = (T1 - Tw) / (F(1.0) - sides * g * s / F(3.0))
    return VF4(Tw + top * (F(1.0) - g), F(2.0) * top * g / (s * h), -top * g / (s * h * s * h), s * h)


@wp.func
def along(a: VF4, y: F) -> F:
    z = wp.min(y, a[3])
    return a[0] + z * (a[1] + z * a[2])


@wp.func
def layer_at(g: Grid, st: AB, on: int, w: Wall, T: AF, c: int, ax: int, side: int, h: F) -> VF4:
    """The profile from the wall on that side of cell c. Where the cell has no neighbour away from the wall, or that one is at the opposite wall, the temperature of the
    incoming melt has to tell how thick the layer is."""
    q = nbr(g, c, 2 * ax + 1 - side)
    r = conductivity(w, c) / contact(w, c)
    if ((int(w.bits[c]) >> (2 * ax + 1 - side)) & 1) == 1:      # both walls: two layers, each up to the middle of the cell
        return lone(T[c], w.T[c], w.core, h, r, F(0.5), F(2.0))
    if has(st[q], on) and ((int(w.bits[q]) >> (2 * ax + 1 - side)) & 1) == 0:
        return layer(T[c], T[q], w.T[c], h, r)
    return lone(T[c], w.T[c], w.core, h, r, F(1.0), F(1.0))


@wp.func
def axis(ax: int) -> V3:
    return V3(F(wp.where(ax == 0, 1.0, 0.0)), F(wp.where(ax == 1, 1.0, 0.0)), F(wp.where(ax == 2, 1.0, 0.0)))


@wp.kernel(enable_backward=False)
def layers(o: int, g: Grid, st: AB, on: int, w: Wall, T: AF, h: V3, gain: AF, Tp: AF, shift: AV3):
    """Heat transfer to the walls per volume and kelvin, and the temperature in the middle of each cell (not its mean).

    shift: what flows along the wall is warmer than the mean of the cell, because the cold layer is in the slow part. Here the velocity rises linearly."""
    c = o + wp.tid()
    s, t, n = F(0.0), F(0.0), F(0.0)
    sh = V3()
    b = int(w.bits[c])
    if b != 0 and has(st[c], on):
        for ax in range(3):
            for side in range(2):
                if ((b >> (2 * ax + side)) & 1) == 1:
                    a = layer_at(g, st, on, w, T, c, ax, side, h[ax])
                    d = T[c] - w.T[c]
                    if wp.abs(d) > F(1e-3):             # no heat flows from the wall into warmer plastic, also where the parabola through a warm neighbour says so
                        s += wp.max(contact(w, c) * (a[0] - w.T[c]) / d, F(0.0)) / h[ax]
                    else:
                        k = conductivity(w, c)
                        s += k / (F(0.5) * h[ax] + k / contact(w, c)) / h[ax]
                    flow = F(0.0)                       # mean temperature weighted with the distance from the wall
                    if a[3] < h[ax]:
                        y = a[3] / h[ax]
                        flow = along(a, h[ax]) + a[2] * a[3] * a[3] * y * y / F(6.0)
                    else:
                        flow = a[0] + h[ax] * (a[1] * F(2.0) / F(3.0) + a[2] * h[ax] * F(0.5))
                    sh += (flow - T[c]) * (V3(F(1.0), F(1.0), F(1.0)) - axis(ax))
                    t += along(a, F(0.5) * h[ax])
                    n += F(1.0)
    gain[c] = s
    shift[c] = sh / wp.max(n, F(1.0))
    if n > F(0.0):
        Tp[c] = t / n
    else:
        Tp[c] = T[c]


@wp.func
def curvature(g: Grid, st: AB, T: AF, lo: int, hi: int, ax: int) -> F:
    """Mean second difference of the cells lo and hi, which are neighbours along ax."""
    a, b = nbr(g, lo, 2 * ax), nbr(g, hi, 2 * ax + 1)
    s, n = F(0.0), F(0.0)
    if has(st[lo], 2) and has(st[hi], 2):
        d = T[hi] - T[lo]
        if has(st[a], 2):
            s += T[a] - T[lo] + d
            n += F(1.0)
        if has(st[b], 2):
            s += T[b] - T[hi] - d
            n += F(1.0)
    return s / wp.max(n, F(1.0))


@wp.func
def edge_law(g: Grid, st: AB, l: Law, w: Wall, Tm: AF, T: AF, x: AV, E: AVF, H: AV3, h: V3, c: int, a: int, b: int) -> F:
    """Effective viscosity on the edge of c between the directions a and b (a < b). Tm: mean temperature of the cells, T: in their middle."""
    k = edge_type(a, b)
    ca, cb = nbr(g, c, 2 * a), nbr(g, c, 2 * b)
    cab = step2(g, c, 2 * a, 2 * b)
    f0, fa, fb, fab = has(st[c], 2), has(st[ca], 2), has(st[cb], 2), has(st[cab], 2)
    n = int(f0) + int(fa) + int(fb) + int(fab)
    if n == 0:
        return F(0.0)
    # which way the velocity varies: across b (velocity along a) or across a (velocity along b)
    da = wp.abs(F((x[c][a] - x[cb][a])) / h[b])
    db = wp.abs(F((x[c][b] - x[ca][b])) / h[a])
    ax, other, lo = b, a, cb
    if db > da:
        ax, other, lo = a, b, ca
    third = 3 - a - b
    # temperature and pressure on the two sides
    Tl, Th, nl, nh, p = F(0.0), F(0.0), F(0.0), F(0.0), F(0.0)
    if f0:
        Th += T[c]
        nh += F(1.0)
        p += F(x[c][3])
    if fab:
        Tl += T[cab]
        nl += F(1.0)
        p += F(x[cab][3])
    lowb = ax == b
    if fa:
        p += F(x[ca][3])
        if lowb:
            Th += T[ca]
            nh += F(1.0)
        else:
            Tl += T[ca]
            nl += F(1.0)
    if fb:
        p += F(x[cb][3])
        if lowb:
            Tl += T[cb]
            nl += F(1.0)
        else:
            Th += T[cb]
            nh += F(1.0)
    p = p / F(n)
    half = F(0.5) * h[ax]
    y0, y1 = -half, half                        # the distance that the edge stands for
    wall_lo, wall_hi = False, False
    prof, from_wall, away = VF4(), F(-1.0), F(1.0)      # temperature profile from the nearest wall, distance of the edge from it, direction away from it
    if nl > F(0.0):
        Tl = Tl / nl
    if nh > F(0.0):
        Th = Th / nh
    if nl == F(0.0):
        y0 = F(0.0)
        Tl = Th
        q = c
        if not has(st[c], 2):
            q = nbr(g, c, 2 * other)
        if (int(w.bits[q]) >> (2 * ax)) & 1 == 1:
            wall_lo = True
            prof = layer_at(g, st, 2, w, Tm, q, ax, 0, h[ax])
            from_wall = F(0.0)
            Tl = prof[0]
    elif nh == F(0.0):
        y1 = F(0.0)
        Th = Tl
        q = lo
        if not has(st[lo], 2):
            q = cab
        if (int(w.bits[q]) >> (2 * ax + 1)) & 1 == 1:
            wall_hi = True
            prof = layer_at(g, st, 2, w, Tm, q, ax, 1, h[ax])
            from_wall = F(0.0)
            away = F(-1.0)
            Th = prof[0]
    else:                                       # both sides filled: is one of them at a wall?
        q0, q1 = lo, c
        if not has(st[q0], 2):
            q0 = cab
        if not has(st[q1], 2):
            q1 = nbr(g, c, 2 * other)
        b0, b1 = (int(w.bits[q0]) >> (2 * ax)) & 1, (int(w.bits[q1]) >> (2 * ax + 1)) & 1
        if b0 == 1 and b1 == 0:
            prof = layer_at(g, st, 2, w, Tm, q0, ax, 0, h[ax])
            from_wall = h[ax]
        if b1 == 1 and b0 == 0:
            prof = layer_at(g, st, 2, w, Tm, q1, ax, 1, h[ax])
            from_wall = h[ax]
            away = F(-1.0)
    bend = F(0.0)                               # second difference of the temperature across the edge
    if from_wall < F(0.0):
        bend = curvature(g, st, Tm, lo, c, ax)
    Te = F(0.5) * (Tl + Th) - bend * F(1.0 / 6.0)
    hot = wp.max(wp.max(Tl, Th), Te)            # reference for the law: where it is hottest most of the shear happens
    if from_wall > F(0.0):
        Te = along(prof, from_wall)
        hot = wp.max(along(prof, from_wall - half), along(prof, from_wall + half))
    if from_wall == F(0.0):
        hot = wp.max(along(prof, half), Te)
    if wall_lo:
        Te = Tl
    if wall_hi:
        Te = Th
    # rates of the other kinds, taken as constant over the distance
    kc, kt = edge_type(wp.min(ax, third), wp.max(ax, third)), edge_type(wp.min(other, third), wp.max(other, third))
    own = E[c][k]
    sc0 = companion(g, E, H, c, kc, 2 * other, 2 * third + 1)
    hc = wp.max(H[c][k], F(1e-30))
    rest = F(0.25) * (E[c][3] + E[ca][3] + E[cb][3] + E[cab][3]) * F(4.0) / F(n)
    e1, e2 = nbr(g, c, 2 * third + 1), lo
    e3 = nbr(g, e1, 2 * ax)
    rest += F(0.25) * (E[c][kt] * E[c][kt] + E[e1][kt] * E[e1][kt] + E[e2][kt] * E[e2][kt] + E[e3][kt] * E[e3][kt])
    comp = companion_rate(g, E, c, kc, 2 * other, 2 * third + 1)
    gt = wp.sqrt(own * own + comp * comp + rest)
    if H[c][k] <= F(0.0):                       # first time: no stress yet to take the slope from
        return viscosity(l, gt, hot, p)
    # stress along the line, as the part in the direction of the stress at the edge
    up, dn = nbr(g, c, 2 * ax + 1), nbr(g, c, 2 * ax)
    s0 = wp.vec2f(own * hc, sc0)
    su, sd = s0, s0
    du, dd = F(0.0), F(0.0)
    if nh > F(0.0) and not wall_hi:
        su = wp.vec2f(shear_stress(E, H, up, k), companion(g, E, H, up, kc, 2 * other, 2 * third + 1))
        du = h[ax]
    if nl > F(0.0) and not wall_lo:
        sd = wp.vec2f(shear_stress(E, H, dn, k), companion(g, E, H, dn, kc, 2 * other, 2 * third + 1))
        dd = h[ax]
    slope = (su - sd) / wp.max(du + dd, F(1e-30))
    size = wp.length(slope) * h[ax]
    if size == F(0.0) and wp.length(s0) == F(0.0):
        return viscosity(l, gt, hot, p)
    dirn = slope
    if wp.length(s0) > F(1e-3) * size:
        dirn = s0
    dirn = wp.normalize(dirn)
    sm = wp.max(wp.dot(s0, dirn), F(1e-3) * size)
    sl = wp.dot(slope, dirn)
    r2 = rest * hc * hc
    tot = wp.sqrt(sm * sm + r2)
    mean, plain, most, e_hot = F(0.0), F(0.0), F(0.0), ln_eta0(l, hot, p)
    for i in range(5):                          # Gauss points
        xi, wt = F(0.5), F(0.2844444444)
        if i == 0 or i == 4:
            xi, wt = F(0.5) + F(0.4530899230) * F(i - 2) * F(0.5), F(0.1184634425)
        if i == 1 or i == 3:
            xi, wt = F(0.5) + F(0.2692346551) * F(i - 2), F(0.2393143352)
        y = y0 + (y1 - y0) * xi
        s = sm + sl * y
        t = wp.sqrt(s * s + r2)
        most = wp.max(most, t)
        Ty = Te
        if from_wall >= F(0.0):
            Ty = along(prof, from_wall + away * y)
        else:
            Ty = Te + (Th - Tl) * y / h[ax] + F(0.5) * bend * (y / h[ax]) * (y / h[ax])
        rate = wt * wp.exp(ln_driven(l, t) - e_hot) * s / wp.max(t, F(1e-20))
        plain += rate
        mean += rate * wp.exp(e_hot - ln_eta0(l, Ty, p))
    here = wp.exp(ln_driven(l, tot) - e_hot) * sm / tot
    # Nowhere is the material more fluid than at the hottest place. Where the stress changes sign, a temperature difference alone can turn the mean rate around or
    # make it large without stress; no viscosity can express that.
    mean = wp.clamp(mean, F(1e-3) * plain, plain)
    phi = F(1.0)
    if mean > F(0.0):
        phi = wp.clamp(here / mean, F(1e-3), F(1e3))
    # not below the slope of the flow curve at the largest stress around
    return wp.max(viscosity_from(l, phi * gt, e_hot) * phi, F(0.2) * most / wp.max(wp.exp(ln_driven(l, most) - e_hot), F(1e-20)))


@wp.func
def mixed(new: F, old: F, keep: F) -> F:
    if keep > F(0.0) and old > F(0.0) and new > F(0.0):
        return wp.exp(wp.log(new) * (F(1.0) - keep) + wp.log(old) * keep)
    return new


@wp.kernel(enable_backward=False)
def viscosities(o: int, g: Grid, st: AB, l: Law, w: Wall, Tm: AF, T: AF, x: AV, E: AVF, H: AV3, h: V3, keep: F, eta: AF, Hn: AV3):
    """Viscosity in the cells (for the normal stresses) and effective viscosity on the edges. keep: share of the old one that stays, in the logarithm."""
    c = o + wp.tid()
    Hn[c] = V3(mixed(edge_law(g, st, l, w, Tm, T, x, E, H, h, c, 0, 1), H[c][0], keep), mixed(edge_law(g, st, l, w, Tm, T, x, E, H, h, c, 0, 2), H[c][1], keep),
               mixed(edge_law(g, st, l, w, Tm, T, x, E, H, h, c, 1, 2), H[c][2], keep))
    e = F(0.0)
    if has(st[c], 2):
        e = viscosity(l, cell_rate(g, E, c), T[c], F(x[c][3]))
    eta[c] = e


@wp.func
def around(g: Grid, E: AVF, c: int, k: int, a: int, b: int) -> F:
    """Mean square on the four edges of one kind around a cell."""
    p, q = nbr(g, c, 2 * a + 1), nbr(g, c, 2 * b + 1)
    r = step2(g, c, 2 * a + 1, 2 * b + 1)
    return F(0.25) * (E[c][k] * E[c][k] + E[p][k] * E[p][k] + E[q][k] * E[q][k] + E[r][k] * E[r][k])


@wp.func
def cell_rate(g: Grid, E: AVF, c: int) -> F:
    return wp.sqrt(E[c][3] + around(g, E, c, 0, 0, 1) + around(g, E, c, 1, 0, 2) + around(g, E, c, 2, 1, 2))


@wp.func
def heat_around(g: Grid, E: AVF, H: AV3, c: int, k: int, a: int, b: int) -> F:
    p, q = nbr(g, c, 2 * a + 1), nbr(g, c, 2 * b + 1)
    r = step2(g, c, 2 * a + 1, 2 * b + 1)
    return F(0.25) * (H[c][k] * E[c][k] * E[c][k] + H[p][k] * E[p][k] * E[p][k] + H[q][k] * E[q][k] * E[q][k] + H[r][k] * E[r][k] * E[r][k])


@wp.func
def heating(g: Grid, E: AVF, H: AV3, eta: AF, c: int) -> F:
    """Work of the viscous stress per volume and time. Summed over the part it is the work that the pressure does."""
    return eta[c] * E[c][3] + heat_around(g, E, H, c, 0, 0, 1) + heat_around(g, E, H, c, 1, 0, 2) + heat_around(g, E, H, c, 2, 1, 2)
