"""The web page of a run: one file, nothing from the network, and the fields in it are those that went in."""
import base64
import json
import re
import zlib

import numpy as np
import pytest

from moldsolve import report


def read(page):
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))


def unpack(f):
    """As the page does it."""
    b = np.frombuffer(zlib.decompress(base64.b64decode(f["data"])), np.uint8).astype(int)
    n = len(b) // 2
    q = np.cumsum(b[:n] + 256 * b[n:]) % 65536
    return np.where(q == 65535, np.nan, f["lo"] + (f["hi"] - f["lo"]) / 65534 * q)


@pytest.fixture
def made(tmp_path):
    rng, cavity = np.random.default_rng(1), np.ones((5, 4, 3), bool)
    cavity[3:, 2:] = False
    part = cavity.copy()
    part[0] = False
    fill = np.where(cavity, rng.uniform(0, 2, cavity.shape), np.nan)
    weld = np.full(cavity.shape, np.nan)
    weld[1, 1] = 30.0
    from moldsolve.warpage import voxel_mesh
    from moldsolve.grid import Spacing
    nodes, cells, _ = voxel_mesh(part, Spacing(1e-3, 1e-3, 1e-3, (False,) * 6))
    t = np.linspace(0, 1, 2000)
    history = {"fill": {"t": t, "fraction": t, "p_gate": 1e7 * t, "flow": 1e-6 + 0 * t, "clamp_force_kN": t, "T_max_C": 200 + t}, "pack": {"t": t, "p_gate": 1e7 * t, "mass": 1e-3 * t, "solid": t, "clamp_force_kN": t, "T_max_C": 200 - t}}
    out = {"name": "a <b> & </script>", "device": "cpu", "cells": int(cavity.sum()), "cell_mm": [1.0, 1.0, 1.0], "modelled_fraction": 0.5, "wall_time_s": {"fill": 1.0}, "status": "ok", "filled": 1.0, "fill_time_s": 1.0, "switch_over_s": None, "warpage_max_um": 3.0,
           "remarks": ["<i>look</i>"], "air_traps": [], "history": history}
    move = rng.normal(0, 1e-5, nodes.shape)
    report.write(tmp_path / "a.html", out, cavity=cavity, spacing=(1e-3,) * 3, sym=(False, False, True, False, False, False), origin=(0, 0, 0), fields={"fill_time_s": fill, "weld_line_meeting_angle_deg": weld, "shear_rate_max_1_s": np.full(cavity.shape, np.nan)},
                 part=part, warped={"displacement": move, "warpage": move / 2, "von_mises": np.linspace(0, 1e7, part.sum())}, case_text="name: a")
    return (tmp_path / "a.html").read_text(), cavity, part, fill, weld, move


def test_fields_arrive(made):
    page, cavity, part, fill, weld, move = made
    d = read(page)
    f = {x["key"]: x for x in d["fields"]}
    assert set(f) == {"fill_time_s", "weld_line_meeting_angle_deg", "warpage", "displacement", "von_mises_MPa"}       # what has no values is left out
    assert np.allclose(unpack(f["fill_time_s"]), fill[cavity], atol=2e-5)
    assert np.allclose(unpack(f["weld_line_meeting_angle_deg"]), weld[cavity], equal_nan=True)
    assert np.allclose(unpack(f["displacement"]).reshape(3, -1).T, 1e6 * move, atol=1e-3)
    mises = np.full(cavity.shape, np.nan)
    mises[part] = np.linspace(0, 10, part.sum())
    assert np.allclose(unpack(f["von_mises_MPa"]), mises[cavity], atol=2e-4, equal_nan=True)
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(d["grid"]["cavity"])), np.uint8))[: cavity.size]
    assert (bits.reshape(cavity.shape) == cavity).all()
    assert all(len(p["t"]) <= 500 and p["t"][0] >= 0 for p in d["curves"]["parts"]) and d["curves"]["parts"][1]["mass"][-1] == pytest.approx(2.0)       # whole part: twice the model


def test_one_safe_file(made):
    page = made[0]
    assert set(re.findall(r"https?://[^\"' ]+", page)) == {"http://www.w3.org/2000/svg"} and "@@" not in page
    assert page.count("</script>") == 2 and "a <b>" not in page and "<i>look" not in page       # names cannot end the data or become markup
    assert read(page)["name"] == "a <b> & </script>"


def test_jax_is_not_needed():
    """JAX is an extra for the reference solvers. Everything that a case needs must load without it."""
    import subprocess
    import sys
    code = "import sys; sys.modules['jax'] = None; import moldsolve.case, moldsolve.warpage, moldsolve.rheology; from moldsolve.core import elastic, fill, law, mould, pack"
    subprocess.run([sys.executable, "-c", code], check=True)
