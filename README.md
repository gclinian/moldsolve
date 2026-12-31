# MoldSolve

Open-source, GPU-accelerated 3-D simulation of injection moulding: **filling → packing and cooling → warpage and residual stress**, with the temperature of the mould and its cooling channels. Written in Python with JAX; the same code runs on CPU and GPU.

[中文說明](README.zh-TW.md) · [Method](docs/method.md) · [Case file](docs/case_file.md) · [Comparison with experiments](docs/validation.md) · [Speed](docs/performance.md)

![Tray example: time of filling, temperature of the mould, warpage](docs/figures/tray.png)

## Status: early version, for research

It does **not** replace commercial mould-flow software. What is known about its accuracy:

| | Result |
|---|---|
| Exact solutions and independent calculations | flow, filling, packing, heat, relaxation, bending: see `tests/` |
| Cavity pressure, polystyrene plate and ABS strip | 1 to 2 MPa rms at peaks of 44 to 47 MPa. Two inputs (plate) and three (strip) are not used as the paper prints them |
| Shrinkage, polystyrene plate, 11 conditions | error 0.11 (along the flow) and 0.16 (across) percentage points rms, measured 0.27 to 0.68 %. It falls with the packing pressure as it should, but only 50 to 60 % as much as measured |
| Residual stress | right shape, but too large: the peak is 1.4 to 1.5 times (ABS) and 2.6 times (polystyrene) the measured one, the tension in the core about 3 times. An independent one-dimensional model gives the same. Part of this may be relaxation during the measurement, which is not proven |
| Warpage of a real part, birefringence | not compared with any measurement |
| Commercial software | not compared, neither accuracy nor speed |

Nothing was fitted to these measurements, but they were not blind predictions either; [the comparison](docs/validation.md) lists what was chosen after seeing the data.

Not modelled: runners, inserts, fibres, crystallisation, venting, jetting. Curved and inclined walls are staircases. The full list is in [Method](docs/method.md#what-is-not-modelled).

## Install

Python 3.12 or later. The elastic step (warpage, residual stress) needs JAX-FEM, which is optional.

```bash
git clone https://github.com/gclinian/moldsolve && cd moldsolve
python -m venv .venv && . .venv/bin/activate
pip install -e ".[warp]"          # CPU
pip install -e ".[warp,gpu]"      # NVIDIA GPU, Linux
```

Gmsh, which JAX-FEM imports, needs a few system libraries on a bare Linux machine (`libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1` on Debian/Ubuntu).

## First run

```bash
python examples/tray/make_stl.py                 # writes tray.stl
python -m moldsolve examples/tray/case.yaml      # a few minutes on a desktop CPU
```

The results are a JSON summary and files for ParaView (`.vtu`) in `examples/tray/results/`. The grid of the example is coarse, to show the workflow; use `--cell 0.25` for results that mean something, better on a GPU. `cooled.yaml` is the same part with cooling channels instead of a fixed wall temperature.

For your own part: an STL file of the part with its gate, a material file (see `data/materials/`), and a [case file](docs/case_file.md).

From Python:

```python
from moldsolve.case import run
summary = run("case.yaml", cell=0.25)
```

## Materials

| File | Material | Source |
|---|---|---|
| `ps_678e.yaml` | polystyrene Styron 678E, complete | Zoetelief et al. 1996 |
| `abs_novodur_p2x.yaml` | ABS Novodur P2X, complete (p-v-T of a sister grade) | Zoetelief et al. 1996 |
| `pc.yaml`, `pc_oq1030.yaml`, `pc_oq3820.yaml`, `ps.yaml`, `pmma.yaml` | polycarbonate, polystyrene, PMMA, **incomplete**: no full set for a filling and packing run | several |
| `steel_stavax.yaml`, `water.yaml` | mould steel, coolant | supplier, textbook |

Every value has its source in the file; what was not found is `null`.

## Tests

```bash
pip install -e ".[warp,dev]"
python -m pytest
```

One after another they take a while on a laptop. They compare each step with exact solutions or independent calculations: flow between plates and in ducts, filling, heat conduction with solidification, compressible packing, viscoelastic relaxation, bending of a cooled plate, the mould.

## Licence

GPL-3.0-or-later. The packages it uses are listed in [THIRD_PARTY.md](THIRD_PARTY.md). MoldSolve is an independent project and is not connected with Moldex3D, Moldflow or their owners.
