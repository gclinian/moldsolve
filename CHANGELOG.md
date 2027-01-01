# Changelog

## Not released yet

- Orientation of short fibres during filling (`moldsolve.fibre`): Folgar-Tucker with reduced strain closure, and a closure that is exact for fibres that do not touch. From Python only (`Filling(..., fibres=Fibres(aspect=20, interaction=0.01))`). It has no effect on shrinkage and warpage yet, and has not been compared with measured orientations. With the usual interaction the closure is up to 0.05 to 0.08 off in simple shear (`tests/test_fibre.py`).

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
