"""Fibre orientation: the closure against its integral, turning against fibres that are followed one by one, and its transport in a slit."""
import numpy as np
import pytest
import warp as wp
from test_core import newtonian

from moldsolve import fibre
from moldsolve.core import fibre as kernels
from moldsolve.core.fill import Filling
from moldsolve.fibre import Fibres

SHEAR = np.array([[0, 0, 1.0], [0, 0, 0], [0, 0, 0]])                       # v_x = z
FLOWS = {"shear": SHEAR, "stretching": np.diag([1.0, -0.5, -0.5]), "flat stretching": np.diag([0.5, 0.5, -1.0]), "mixed": np.array([[0.2, 0.3, 1.0], [-0.1, 0.1, 0.4], [0.0, 0.2, -0.3]])}


def sphere(n):
    """n directions, evenly spread."""
    k = np.arange(n) + 0.5
    z, t = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    return np.stack([np.sqrt(1 - z * z) * np.cos(t), np.sqrt(1 - z * z) * np.sin(t), z], 1)


@wp.kernel(enable_backward=False)
def turn_all(o: int, l: kernels.Law, L: wp.array(dtype=wp.mat33f), dt: wp.array(dtype=wp.float32), A: kernels.A6):
    i = o + wp.tid()
    A[i] = kernels.turned(l, A[i], L[i], dt[i])


def turned(dev, f, flow, times):
    """Orientation after each of these times, from the inlet."""
    n = len(times)
    A = dev.array(np.tile(np.array(f.inlet, np.float32), (n, 1)), kernels.V6)
    dev.run(turn_all, n, [kernels.make(dev, f), dev.array(np.tile(flow.astype(np.float32), (n, 1, 1)), wp.mat33f), dev.array(np.array(times, np.float32), wp.float32)], [A])
    return A.numpy()


@pytest.mark.parametrize("flow", FLOWS)
def test_fibres_that_do_not_touch(device, flow):
    """From random to aligned without interaction. Every direction p turns as F p, F the deformation with the shape factor; the mean of 40,000 of them is exact to 1e-4."""
    from scipy.linalg import expm
    f, L, times = Fibres(20.0, 0.0), FLOWS[flow], [0.5, 1, 2, 4]
    p0 = sphere(40000)
    got = turned(device, f, L, times)
    for t, a in zip(times, got):
        q = p0 @ expm(t * ((L - L.T) / 2 + f.shape * (L + L.T) / 2)).T
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        print(flow, t, "largest difference", np.abs(fibre.matrix(a) - q.T @ q / len(q)).max())
        assert np.abs(fibre.matrix(a) - q.T @ q / len(q)).max() < 3e-3
        four = np.einsum("ni,nj,nk,nl->ijkl", *[q[::4]] * 4, optimize=True) / len(q[::4])
        assert np.abs(fibre.fourth(a) - four).max() < 4e-3


def exact(flow, xi, ci, times, degree):
    """Mean orientation of interacting fibres from their whole distribution over the sphere, in spherical harmonics. No closure."""
    from scipy.linalg import expm
    from scipy.special import sph_harm_y
    x, w = np.polynomial.legendre.leggauss(degree + 4)
    m = 2 * degree + 8
    th, ph = [a.ravel() for a in np.meshgrid(np.arccos(x), 2 * np.pi * np.arange(m) / m, indexing="ij")]
    w, zero = np.repeat(w, m) * 2 * np.pi / m, np.zeros(len(th))
    p = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    south, east = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], 1), np.stack([-np.sin(ph), np.cos(ph), zero], 1)
    Y, G, rest = [], [], []
    for n in range(0, degree + 1, 2):
        for k in range(n + 1):
            y, d = sph_harm_y(n, k, th, ph, diff_n=1)
            slope = d[:, :1] * south + (d[:, 1] / np.sin(th))[:, None] * east
            for part in (np.real, np.imag)[: 1 + (k > 0)]:
                Y.append((1 if k == 0 else 2**0.5) * part(y))
                G.append((1 if k == 0 else 2**0.5) * part(slope))
                rest.append(n * (n + 1.0))
    Y, G = np.array(Y), np.array(G)
    D = (flow + flow.T) / 2
    move = np.einsum("anj,nj->an", G, p @ ((flow - flow.T) / 2 + xi * D).T) * w @ Y.T - np.diag(ci * np.sqrt(2 * np.sum(D * D)) * np.array(rest))
    start = np.zeros(len(Y))
    start[0] = (4 * np.pi) ** -0.5
    return [np.einsum("n,ni,nj->ij", expm(move * t) @ start @ Y * w, p, p) for t in times]


def test_weak_orientation(device):
    """With so much interaction that the fibres stay nearly random, the closure hardly matters, and the rest of the equation has to be right."""
    for name, L in FLOWS.items():
        f, times = Fibres(20.0, 1.0), [0.1, 0.5, 3.0]
        for t, a, b in zip(times, turned(device, f, L, times), exact(L, f.shape, 1.0, times, 12)):
            print(name, t, "away from random by", np.abs(b - np.eye(3) / 3).max(), "error", np.abs(fibre.matrix(a) - b).max())
            assert np.abs(fibre.matrix(a) - b).max() < 2e-3


@pytest.mark.parametrize("ci,limit", [(0.003, 0.08), (0.01, 0.05), (0.03, 0.03)])
def test_error_of_the_closure(device, ci, limit):
    """Simple shear with the usual interaction. The equation for A alone is an approximation; the limits are what was found, not a goal. A table fitted to exact distributions instead of
    the Gaussian ones brings 0.048 to 0.044 at C_I = 0.01, so none is used."""
    f, times = Fibres(20.0, ci), [1, 2, 5, 10, 20, 50]
    for t, a, b in zip(times, turned(device, f, SHEAR, times), exact(SHEAR, f.shape, ci, times, 30)):
        a = fibre.matrix(a)
        print(f"C_I {ci} strain {t}: xx {a[0, 0]:.3f} / {b[0, 0]:.3f}  zz {a[2, 2]:.3f} / {b[2, 2]:.3f}  xz {a[0, 2]:.3f} / {b[0, 2]:.3f}")
        assert np.abs(a - b).max() < limit


def test_slower_orientation(device):
    """kappa = 0.1: along fixed axes it takes ten times the strain; the steady state is the same."""
    L = FLOWS["stretching"]
    a, b = turned(device, Fibres(20.0, 0.01, slow=0.1), L, [5.0])[0], turned(device, Fibres(20.0, 0.01), L, [0.5])[0]
    assert np.abs(a - b).max() < 1e-3
    a, b = turned(device, Fibres(20.0, 0.01, slow=0.1), SHEAR, [800.0])[0], turned(device, Fibres(20.0, 0.01), SHEAR, [200.0])[0]
    print("steady", a, b)
    assert np.abs(a - b).max() < 2e-3


def test_slit(device):
    """Fibres enter a slit at random. Where the flow has settled, a fibre at the height z has been sheared by (shear rate) x (time since the gate); far behind the front that is the
    whole story."""
    H, nx, nz = 2e-3, 48, 12                                                # half the thickness is modelled, z = 0 in the middle
    h, f = (H / 24,) * 3, Fibres(20.0, 0.01)
    part = np.ones((nx, 1, nz), bool)
    gate = np.zeros_like(part)
    gate[0] = True
    F = Filling(part, [gate], (False, False, True, True, True, False), h, newtonian(100.0), T_melt=500.0, T_wall=500.0, k=0.16, rhocp=2.2e6, h_wall=3000.0, fibres=f, device=device)
    U = 0.1
    r = F.run(U * h[1] * H / 2, stop_fraction=0.97)
    A = F.num.unpack(F.A.numpy())
    filled = F.num.unpack(r.f) > 0.5
    trace = A[..., :3].sum(-1)
    assert r.status == "ok" and np.abs(trace[filled] - 1).max() < 1e-4
    d = np.linalg.eigvalsh(fibre.matrix(A[filled]))
    assert d.min() > -1e-3 and d.max() < 1.001
    z = (np.arange(nz) + 0.5) * h[2]
    i, worst = nx // 2, 0.0
    u, rate = 1.5 * U * (1 - (2 * z / H) ** 2), -12 * U * z / H**2
    for k in range(nz):
        strain = abs(rate[k]) * (i - 0.5) * h[0] / u[k]
        if u[k] * r.history["t"][-1] < 1.5 * i * h[0]:
            continue                                                        # still the melt that came with the front
        a = turned(device, f, np.sign(rate[k]) * SHEAR, [strain])[0]
        print(f"z/H {2 * z[k] / H:.2f} strain {strain:5.1f}: xx {A[i, 0, k, 0]:.3f} / {a[0]:.3f}  zz {A[i, 0, k, 2]:.3f} / {a[2]:.3f}  xz {A[i, 0, k, 4]:.3f} / {a[4]:.3f}")
        worst = max(worst, np.abs(A[i, 0, k] - a).max())
    print("largest difference", worst)
    assert worst < 0.015
