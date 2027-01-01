# Changelog

## Not released yet

- **Web page** with films of the simulated filling, cooling, mould, defects and warpage of a fan rotor: https://gclinian.github.io/moldsolve/ (`site/`). They are drawn beforehand, so the page needs no graphics card. The rotor is the new example `examples/fan`, its surface made with NumPy alone.
- **Studies** say in `remarks` what is special about each run, and how each result goes from the lowest to the highest value of an entry (before: only its smallest and largest value, which hid the direction). Each study has its own file, `<name>_study_<entries>.json`. With `--threads`, fewer runs go on at the same time, so that they do not use more threads than there are cores.
- New result `all_solid_s`: when the last place is solid, the earliest time to eject.
- `check` counts the cells of the mould and their computing time, which can be most of the total.
- **Mould temperature three to five times as fast.** Steel cells far from cavity and channels are put together to larger ones: 2 million instead of 8 for the fan rotor with 0.5 mm cells. The surface of the cavity changes by less than 0.2 K.
- **Corrected**: temperatures could jump in single cells, by hundreds of kelvin for a few steps. Where the plastic at the wall has cooled to just above the temperature of the wall and is warmer inside, the heat transfer could become negative. It needs a wall whose temperature changes, so runs with a calculated mould were affected, mostly late in cooling and on fine grids; `all_solid_s` of the fan rotor with a million cells was 31 s instead of 23 s. It could also make the program leave out the heat conduction of a whole time step. With a fixed wall temperature nothing changes.
- **Corrected**: packing could diverge at its start on fine grids with a cold skin (the fan rotor with a million cells). Its first viscosity was that of plastic at rest, up to 10¹² Pa s next to flowing melt; now it is that at the end of filling. In packing, the viscosity of a cold cell next to melt is at most 3·10⁸ Pa s, and a flow solve has to end below a fixed residual. The comparisons with experiments do not change, apart from single pressures during fast changes, by about 1 %.
- **Corrected**: an STL file with triangles that are a single point when seen from above (three points of a vertical edge on one line) was refused as not closed.
- **Corrected**: the cells across a round gate were counted at its edge instead of its middle.
- **Commands for scripts and AI agents**: `moldsolve inspect` (size, walls, possible gates, symmetry, cell sizes of an STL file), `new` (draft of a case file), `check` (all problems at once, or what will be calculated and how long it takes), `query` (values at places, along lines, extremes, regions, curves over time), `picture`, `compare`, `materials`, `schema`, `guide`; `run` with `--set` for variants, `study`. All with `--json` and fixed exit codes. The same as tools over the Model Context Protocol: `moldsolve mcp`, extra `[mcp]`. `python -m moldsolve case.yaml` still works.
- **Studies**: `moldsolve study` runs a case with several values of some entries, several at a time on a CPU, one entry at a time or every combination; it says which entry changes what, and which run is best under given limits. Runs that are there already are not repeated. A summary has a `fingerprint` of its input for this.
- **STEP files** (also IGES and BREP) can take the place of STL files, with the extra `[step]` (Gmsh). Their unit is read from the file.
- **Optimisation**: `moldsolve optimise` searches the settings for which a result is lowest or highest, under limits for other results, with few runs (Gaussian process, expected improvement). Entries `pack_pressure_MPa` and `pack_time_s` for a constant packing pressure.
- **Cooling channels with bends** (`path_mm`) or of any shape from an STL or STEP file (`stl`), next to straight ones.
- **Metal inserts**: threaded bushes, pins or plates that are moulded in. Their temperature during the cycle, the flow around them, and the stress and warpage that they cause because they do not shrink with the plastic. Entry `inserts`, material file `brass_cw614n`. A region can now also be a cylinder.
- **Places in words**: the summary of a run lists what solidifies last, the deepest sink marks, the weld lines with the temperature of their fronts, the air traps (neighbours as one), and how each flat wall is bent and tilted. `check` and `inspect` name the places that cool slowest before anything is calculated, and estimate how long they and the gate take.
- New remarks: the packing pressure ends before the gate has frozen, and how much flows back; where the part is still melt at ejection; the mould is taken as rigid because nobody gave its compliance.
- **Corrected**: the missing depth of sink marks was summed along the corner where two walls meet, which gave several times too much there; so was `wall_thickness_mm`.
- **Corrected**: plastic that is still melt at ejection pulled the solid around it together as if it had been solid, which gave peaks of residual stress and hid the void. What it lacks when it sets now counts as void or sink mark. Results change only for parts with melt at ejection.
- The gate pressure over time in packing is the one that the machine holds, no longer a mean with frozen cells in it.
- **Pictures**: `moldsolve picture` draws a field as a PNG file, from outside, in the warped shape or as a cut. Over MCP the agent gets the image itself. Needs Matplotlib, which is installed with the package.
- Material files are part of the package (`src/moldsolve/data/`, before `data/materials/`), and a case file names them without a path: `material: ps_678e`.
- A run with `--cell` no longer overwrites the results of the case as it is: they are named `..._cell0.25`.
- `null` in a case file is the same as leaving the entry out; a required entry that is `null` is now an error.
- **Short fibres**: with the block `fibres` in the material file, their orientation during filling (Folgar-Tucker with reduced strain closure, and a closure that is exact for fibres that do not touch), the stiffness and contraction of every cell in each direction (Mori-Tanaka, orientation averaging), and with them shrinkage and warpage. New fields `fibre_alignment`, `fibres_along_x`, `_y`, `_z`. No material file with fibres comes with the program yet, because no open source has all the data. The orientation was compared with the orientation measured in a centre-gated disk, with parameters from a rheometer: 0.09 to 0.15 rms, where two disks differ by 0.05 to 0.11 (`docs/validation.md`). With the usual interaction the closure is up to 0.05 to 0.08 off in simple shear (`tests/test_fibre.py`).

## 0.2.0

- **New solvers in NVIDIA Warp** for flow, filling, packing, mould temperature and the elastic step. One program for CPU and GPU, no JAX needed. Examples on eight CPU cores: the ABS strip of the validation takes half a minute instead of 9 minutes, one condition of the shrinkage plate 15 seconds instead of 6 minutes.
- **Semi-crystalline plastics**: crystallisation after Schneider or Nakamura, with its heat, volume and effect on the viscosity. Material file for a polyethylene, compared with measured cavity pressures; example `hdpe.yaml`.
- Several gates with their own opening times, switch-over by volume, time or pressure, pressure limit of the machine, wall temperature by region, contact between plastic and mould that depends on the pressure.
- Air traps, weld lines, clamp force, sink marks and voids, wall thickness.
- **Results page**: one HTML file with the part in 3-D, the filling as an animation, curves and numbers.
- Elastic solid for plastics without relaxation data.
- The older JAX solvers are in `moldsolve.reference` (`pip install -e ".[reference]"`); the tests compare the new ones with them. The extras `[warp]` and `[gpu]` are gone. Modules have moved: `moldsolve.fill3d` is now `moldsolve.reference.fill3d`, and so on.
- All comparisons with experiments were calculated again. Cavity pressure, rms: polystyrene plate 2.1 and 0.8 MPa (before 1.8 and 1.3), ABS strip 1.5 and 1.1 MPa after 1.5 s (before 1.1 and 1.2). Shrinkage and residual stress hardly change.

## 0.1.1

- The solidified part comes off the mould wall when the pressure is gone. Before, the wall held it across its thickness until ejection, with about 20 MPa. Results change where the pressure is lost early: less shrinkage (about 7 % less in the polystyrene plate at low packing pressure), lower residual stress. The comparison with the shrinkage experiment gets **worse** by this, the agreement with the independent one-dimensional model better.
- A cell counts as solid as soon as stress lasts in it. Before, only the transition in the p-v-T data counted, 12 K lower for the ABS file, and voids took up the contraction in between. This raises the calculated residual stress of the ABS strip.
- `shape.across_wall`: the directions in which a part is thin, for walls, inclined walls, corners, ribs, rods and blocks.
- Tray example: the shrinkage is 2 to 3 % smaller than with 0.1.0 at a fixed wall temperature, 5 to 6 % with cooling channels.
- The state file of a run contains `slack`, the contraction away from the wall. State files of 0.1.0 can still be read.

## 0.1.0

First public version: filling, packing and cooling, viscoelastic solidification, mould temperature with cooling channels, warpage and residual stress; STL input, case files, ParaView output; comparison with three published experiments.
