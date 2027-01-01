# MoldSolve

Open-source, GPU-accelerated 3-D simulation of injection moulding: **filling → packing and cooling, with crystallisation → warpage and residual stress**, with the temperature of the mould and its cooling channels. From an STL file to a results page in the browser. Runs on a laptop or on an NVIDIA GPU.

[中文說明](README.zh-TW.md) · [Method](docs/method.md) · [Case file](docs/case_file.md) · [Comparison with experiments](docs/validation.md) · [Speed](docs/performance.md) · [Changes](CHANGELOG.md)

![Tray example: time of filling, temperature of the mould, warpage](docs/figures/tray.png)

## What it does

- **Filling**: front, pressure, shear heating, air traps, weld lines, clamp force. Several gates, each with its own opening time; switch-over by volume, time or pressure; machine limit.
- **Packing and cooling**: pressure-dependent volume, gate freeze-off, sink marks and voids, shrinkage.
- **Semi-crystalline plastics**: crystallisation kinetics (Schneider, Nakamura) with their heat, volume and effect on the viscosity.
- **Mould**: steady cycle with cooling channels, film coefficient from the flow rate.
- **Warpage and residual stress**: viscoelastic solidification, or elastic where no relaxation data exist.
- **Results**: one HTML page with the part in 3-D, the filling as an animation, curves and numbers; files for ParaView; a JSON summary.

**Fast**: a whole cycle with 300,000 cells takes 22 s on an RTX 4090 and 2.8 minutes on eight CPU cores ([Speed](docs/performance.md)).

## Can it replace commercial software?

Not yet. It covers the steps above for parts of unfilled plastic. What is known about the accuracy:

| | Result |
|---|---|
| Exact solutions and independent calculations | flow, filling, packing, heat, crystallisation, relaxation, bending: see `tests/` |
| Cavity pressure, polystyrene plate and ABS strip | 1 to 3 MPa rms at peaks of 43 to 47 MPa. Two inputs (plate) and three (strip) are not used as the paper prints them |
| Cavity pressure, polyethylene plate with crystallisation | 4 to 5 MPa rms at peaks of 57 and 59 MPa |
| Shrinkage, polystyrene plate, 11 conditions | error 0.12 (along the flow) and 0.16 (across) percentage points rms, measured 0.27 to 0.68 %. It falls with the packing pressure as it should, but only 50 to 60 % as much as measured |
| Residual stress | right shape, but too large: the peak is 1.4 to 1.5 times (ABS) and 2.4 times (polystyrene) the measured one, the tension in the core about 3 times. An independent one-dimensional model gives the same. Part of this may be relaxation during the measurement, which is not proven |
| Warpage of a real part | not compared with any measurement |
| Commercial software | not compared, neither accuracy nor speed |

Nothing was fitted to these measurements, but they were not blind predictions either; [the comparison](docs/validation.md) lists what was chosen after seeing the data.

**Missing**: fibres, inserts and two-component parts, runner networks, venting, curved cooling channels, jetting, birefringence. There is no large material database: three plastics are complete, others need data from you. Curved and inclined walls are staircases. The full list is in [Method](docs/method.md#what-is-not-modelled).

## Install

Python 3.12 or later. Tested on Linux only. An NVIDIA GPU is used if there is one (Turing or newer, driver 580 or newer); nothing else has to be installed for it.

```bash
git clone https://github.com/gclinian/moldsolve && cd moldsolve
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

## First run

```bash
python examples/tray/make_stl.py                 # writes tray.stl
python -m moldsolve examples/tray/case.yaml      # some seconds; the first time about 20, to compile
```

Open `examples/tray/results/tray.html`. The grid of the example is coarse, to show the workflow; `--cell 0.25` gives 8 cells across the walls. `cooled.yaml` is the same part with cooling channels instead of a fixed wall temperature, `hdpe.yaml` the same in polyethylene.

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
| `hdpe_m80064.yaml` | polyethylene Sabic M80064, complete, with crystallisation; the solid is elastic | Krebelj et al. 2021 |
| `abs_novodur_p2x.yaml` | ABS Novodur P2X, complete (p-v-T of a sister grade) | Zoetelief et al. 1996 |
| `pc.yaml`, `pc_oq1030.yaml`, `pc_oq3820.yaml`, `ps.yaml`, `pmma.yaml` | polycarbonate, polystyrene, PMMA, **incomplete**: no full set for a filling and packing run | several |
| `steel_stavax.yaml`, `water.yaml` | mould steel, coolant | supplier, textbook |

Every value has its source in the file; what was not found is `null`. Cross-WLF and Tait coefficients from a data sheet can be entered directly.

## Tests

```bash
pip install -e ".[reference,dev]"
python -m pytest
```

They compare each step with exact solutions, with independent calculations, and with an older solver for the same equations (`moldsolve.reference`, in JAX, with JAX-FEM for the elastic step). Gmsh, which JAX-FEM imports, needs a few system libraries on a bare Linux machine (`libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1` on Debian/Ubuntu).

## Licence

GPL-3.0-or-later. The packages it uses are listed in [THIRD_PARTY.md](THIRD_PARTY.md). MoldSolve is an independent project and is not connected with Moldex3D, Moldflow or their owners.
