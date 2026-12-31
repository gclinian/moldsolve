# Changelog

## 0.1.1

- The solidified part comes off the mould wall when the pressure is gone. Before, the wall held it across its thickness until ejection, with about 20 MPa. Results change where the pressure is lost early: less shrinkage (about 7 % less in the polystyrene plate at low packing pressure), lower residual stress. The comparison with the shrinkage experiment gets **worse** by this, the agreement with the independent one-dimensional model better.
- A cell counts as solid as soon as stress lasts in it. Before, only the transition in the p-v-T data counted, 12 K lower for the ABS file, and voids took up the contraction in between. This raises the calculated residual stress of the ABS strip.
- `shape.across_wall`: the directions in which a part is thin, for walls, inclined walls, corners, ribs, rods and blocks.
- Tray example: the shrinkage is 2 to 3 % smaller than with 0.1.0 at a fixed wall temperature, 5 to 6 % with cooling channels.
- The state file of a run contains `slack`, the contraction away from the wall. State files of 0.1.0 can still be read.

## 0.1.0

First public version: filling, packing and cooling, viscoelastic solidification, mould temperature with cooling channels, warpage and residual stress; STL input, case files, ParaView output; comparison with three published experiments.
