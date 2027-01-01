"""Prony fits, E -> G conversion and the material files."""
from pathlib import Path

import numpy as np
import pytest

from moldsolve.materials import load_yaml, value
from moldsolve.reference.quench1d import material_wlf_tf
from moldsolve.prony import fit_positive, fit_signed, series, shear_exact, shear_quasi_elastic

DATA = Path(__file__).resolve().parents[1] / "data/materials"
TAU = 10.0 ** np.arange(-4.0, 5.0)


def test_exact_conversion_round_trip():
    """Start from a known G(t) and constant K, build E(t) by E* = 9KG*/(3K+G*), and recover G(t)."""
    K, G_i = 3e9, np.array([2e8, 1e8, 3e8, 2e8, 1e8, 5e7, 1e7, 5e6, 1e6])
    p = np.logspace(-8, 7, 900)
    carson = lambda tau: p[:, None] * tau / (1 + p[:, None] * tau)
    Gc = carson(TAU) @ G_i
    dense = 10.0 ** np.arange(-5.0, 6.01, 0.25)
    E_i = fit_positive(p, 9 * K * Gc / (3 * K + Gc), dense, basis=lambda p_, tau: carson(tau))
    G_back = shear_exact(E_i, dense, K, dense)
    t = np.logspace(-4, 4, 60)
    assert np.abs(series(t, G_back, dense) / series(t, G_i, TAU) - 1).max() < 0.01


def test_quasi_elastic_is_exact_for_an_elastic_solid():
    K, G = 3e9, 1e9
    assert shear_quasi_elastic(9 * K * G / (3 * K + G), K) == pytest.approx(G)


def test_signed_fit_recovers_a_sign_change():
    t = np.logspace(-4, 4, 200)
    y = 0.01 * np.exp(-t / 0.1) - 0.002 * np.exp(-t / 100)
    assert np.abs(series(t, fit_signed(t, y, TAU, floor=1e-4), TAU) - y).max() < 3e-4


@pytest.mark.parametrize("name", ["ps", "pc", "pc_oq1030", "pc_oq3820"])
def test_material_files_build(name):
    doc = load_yaml(DATA / f"{name}.yaml")
    m = material_wlf_tf(doc)
    assert (np.asarray(m.G) >= 0).all() and 3e8 < float(np.sum(m.G)) < 2e9
    assert float(m.alpha_l) > float(m.alpha_g) > 0


def test_every_number_has_a_source_and_null_raises():
    for f in DATA.glob("*.yaml"):
        for k, v in load_yaml(f)["params"].items():
            assert (v["value"] is None) == (v["source"] is None), f"{f.name}:{k}"
    with pytest.raises(KeyError):
        value(load_yaml(DATA / "pmma.yaml"), "WLF_C1")
