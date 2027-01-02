# MoldSolve

Open-source, GPU-accelerated 3-D simulation of injection moulding: **filling → packing and cooling, with crystallisation → warpage and residual stress**, with the temperature of the mould and its cooling channels. From an STL or STEP file to a results page in the browser. Runs on a laptop or on an NVIDIA GPU.

### [**See it run in your browser → gclinian.github.io/moldsolve**](https://gclinian.github.io/moldsolve/)

[![A fan rotor is filled, packed and cooled; then the temperature of its mould and the warped part](site/media/fan.webp)](https://gclinian.github.io/moldsolve/)

*A run of MoldSolve, drawn beforehand from its results: a made-up fan rotor of ABS, 120 mm across, with three pin gates, a brass bush and cooling channels that follow the part; <!--cells-->1,017,662<!----> cells. [`examples/fan`](examples/fan/case.yaml) calculates it again.*

[中文說明](README.zh-TW.md) · [Method](docs/method.md) · [Case file](docs/case_file.md) · [Comparison with experiments](docs/validation.md) · [Speed](docs/performance.md) · [Changes](CHANGELOG.md)

![Weld lines, sink marks, mould temperature and warpage of the rotor](site/media/fields.webp)

## What it does

- **Filling**: front, pressure, shear heating, air traps, weld lines, clamp force. Several gates, each with its own opening time; switch-over by volume, time or pressure; machine limit.
- **Runners**: sprue, cold and hot runners and gates as a fast network tied to the 3-D cavity: pressure from the nozzle on, waste, and flow, temperature and freezing at every gate. Several cavities, equal or different; `optimise` balances them.
- **Packing and cooling**: pressure-dependent volume, gate freeze-off, sink marks and voids, shrinkage.
- **Semi-crystalline plastics**: crystallisation kinetics (Schneider, Nakamura) with their heat, volume and effect on the viscosity.
- **Short fibres**: orientation during filling, and with it stiffness, shrinkage and warpage in each direction.
- **Metal inserts**: their temperature during the cycle, the flow around them, and the stress and warpage because they do not shrink with the plastic.
- **Mould**: steady cycle with cooling channels, straight, bent or of any shape (conformal), film coefficient from the flow rate.
- **Warpage and residual stress**: viscoelastic solidification, or elastic where no relaxation data exist.
- **Results**: one HTML page with the part in 3-D, the filling as an animation, curves and numbers; files for ParaView; a JSON summary.
- **Studies and optimisation**: many variants at once, which setting changes what, and the settings for which a result is best under given limits, found with few runs.
- **For scripts and AI agents**: every command answers in JSON, checks its input before it calculates, and answers questions about a result; also as an [MCP server](#for-ai-agents).

**Fast**: a whole cycle with 300,000 cells takes 22 s on an RTX 4090 and 2.8 minutes on eight CPU cores ([Speed](docs/performance.md)).

## Can it replace commercial software?

Not yet. It covers the steps above for parts of plastic, also with short fibres and metal inserts. What is known about the accuracy:

| | Result |
|---|---|
| Exact solutions and independent calculations | flow, filling, packing, heat, crystallisation, relaxation, bending: see `tests/` |
| Cavity pressure, polystyrene plate and ABS strip | 1 to 3 MPa rms at peaks of 43 to 47 MPa. Two inputs (plate) and three (strip) are not used as the paper prints them |
| Cavity pressure, polyethylene plate with crystallisation | 4 to 5 MPa rms at peaks of 57 and 59 MPa |
| Cavity pressure, polycarbonate plate | 6 MPa rms at a peak above 40 MPa: the pressure falls half a second too early |
| Shrinkage, polystyrene plate, 11 conditions | error 0.07 percentage points rms, measured 0.27 to 0.68 % with an error of up to 0.05. It falls with the packing pressure as much as measured |
| Orientation of glass fibres, disk | 0.09 to 0.15 rms along the flow, where two measured disks differ by 0.05 to 0.11. Parameters from a rheometer |
| Residual stress, three plates | largest compression 0.9 (ABS), 1.1 (polycarbonate) and 1.6 times (polystyrene) the measured one; tension in the middle of the wall 2.1 to 2.5 times. The papers' own calculations: 1.6 to 3.8 times and 2.1 to 3.2 times |
| Residual stress, polycarbonate disc dipped in water | error as large as the difference between two ways of measuring |
| Warpage of a real part, shrinkage with fibres, metal inserts | not compared with any measurement |
| Commercial software | not compared, neither accuracy nor speed |

Nothing was fitted to these measurements, but they were not blind predictions either; [the comparison](docs/validation.md) lists what was chosen after seeing the data.

**Missing**: two-component parts, the uneven filling of moulds with many cavities through shear heating in the runners, venting, jetting, birefringence. There is no large material database: four plastics are complete, others need data from you. Curved and inclined walls are staircases. The full list is in [Method](docs/method.md#what-is-not-modelled).

## Install

Python 3.12 or later. Tested on Linux only. An NVIDIA GPU is used if there is one (Turing or newer, driver 580 or newer); nothing else has to be installed for it.

```bash
git clone https://github.com/gclinian/moldsolve && cd moldsolve
python -m venv .venv && . .venv/bin/activate
pip install -e .               # with STEP files: pip install -e ".[step]"
```

## First run

```bash
python examples/tray/make_stl.py                 # writes tray.stl
moldsolve run examples/tray/case.yaml            # some seconds; the first time about 20, to compile
```

Open `examples/tray/results/tray.html`. The grid of the example is coarse, to show the workflow; `--cell 0.25` gives 8 cells across the walls. `runners.yaml` is a mould with two of these parts, sprue and runners; `cooled.yaml` is the same part with cooling channels instead of a fixed wall temperature, `hdpe.yaml` the same in polyethylene. `examples/fan` is the rotor above; `--cell 0.75` makes it quick, its default needs a GPU or ten minutes.

For your own part, an STL or STEP file of the part with its gate:

```bash
moldsolve inspect part.stl             # size, walls, symmetry, where a gate may be, useful cell sizes
moldsolve new part.stl                 # writes part.yaml, with null where you have to decide
moldsolve check part.yaml              # what is wrong, or what will be calculated and how long it takes
moldsolve run part.yaml
moldsolve query results/part.json warpage_um --top 5
moldsolve picture results/part.json warpage_um
moldsolve run part.yaml --set melt_C=230
moldsolve compare results/part.json results/part_melt230.json
moldsolve study part.yaml --vary melt_C=[220,240] --vary wall_C=[35,55] --best warpage_max_um
moldsolve optimise part.yaml --between melt_C=[215,240] --between pack_pressure_MPa=[20,80] --goal warpage_max_um
```

`moldsolve guide` explains the steps in one page, [Case file](docs/case_file.md) every entry.

From Python:

```python
from moldsolve.case import run
summary = run("case.yaml", cell=0.25)
```

## For AI agents

An agent that can run commands needs only this repository: [`AGENTS.md`](AGENTS.md) and `moldsolve guide` tell it how to proceed, and what it must ask instead of inventing. Claude Code finds the skill in `.claude/skills/`. For other clients the same commands are tools over the Model Context Protocol:

```bash
pip install -e ".[mcp]"
claude mcp add moldsolve -- "$PWD/.venv/bin/moldsolve" mcp
```

or, in the settings of another client, `{"mcpServers": {"moldsolve": {"command": "/path/to/moldsolve/.venv/bin/moldsolve", "args": ["mcp"]}}}`. Runs go on in the background, so that a client does not have to wait for them. The server reads and writes files with your rights and is meant for your own machine.

## Materials

They come with the program: `material: ps_678e` is enough. `moldsolve materials` lists them with what is missing.

| Name | Material | Source |
|---|---|---|
| `ps_678e` | polystyrene Styron 678E, complete | Zoetelief et al. 1996 |
| `hdpe_m80064` | polyethylene Sabic M80064, complete, with crystallisation; the solid is elastic | Krebelj et al. 2021 |
| `abs_novodur_p2x` | ABS Novodur P2X, complete (p-v-T of a sister grade) | Zoetelief et al. 1996 |
| `pmma` | PMMA, values of **two grades**, partly second-hand; the solid is elastic | several |
| `pc`, `pc_oq1030`, `pc_oq3820`, `ps` | polycarbonate, polystyrene, **incomplete**: no run possible | several |
| `steel_stavax`, `brass_cw614n`, `water` | mould steel or inserts, threaded inserts, coolant | suppliers, data collections, textbook |

Every value has its source in the file; what was not found is `null`. Cross-WLF and Tait coefficients from a data sheet can be entered directly.

## Tests

```bash
pip install -e ".[reference,dev]"
python -m pytest
```

They compare each step with exact solutions, with independent calculations, and with an older solver for the same equations (`moldsolve.reference`, in JAX, with JAX-FEM for the elastic step). Gmsh, which JAX-FEM imports, needs a few system libraries on a bare Linux machine (`libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1` on Debian/Ubuntu).

## Licence

GPL-3.0-or-later. The packages it uses are listed in [THIRD_PARTY.md](THIRD_PARTY.md). MoldSolve is an independent project and is not connected with Moldex3D, Moldflow or their owners.
