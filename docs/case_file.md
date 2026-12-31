# Case file

`python -m moldsolve case.yaml` runs a case. Lengths are in mm, temperatures in °C, pressures in MPa. Paths are relative to the case file. Unknown entries are an error. See [`examples/tray`](../examples/tray) for two commented files.

| Entry | Meaning |
|---|---|
| `stl`, `stl_unit_mm` | closed surface of the part, including its gate; several overlapping closed shells are allowed |
| `cell_mm` | cell size, one number or `[x, y, z]` |
| `symmetry_mm` | e.g. `{y: 0.0}`: model only the part above this plane |
| `gate` | where the melt enters: `{box: [[x, y, z], [x, y, z]]}` or `{centre: [x, y, z], radius: r}`. Put it at the far end of the gate land, not at the part itself |
| `cut_off` | region that is removed before the part warps (the gate) |
| `material` | material file, see `data/materials` |
| `melt_C`, `room_C` | temperatures of the melt and of the room |
| `wall_C` **or** `cooling` | fixed wall temperature, or a mould with cooling channels |
| `h_wall` | heat transfer between plastic and mould, W/m²/K |
| `flow_cm3_s` **or** `fill_time_s` | flow rate |
| `pack_MPa` | rows `[seconds after filling, pressure at the gate]` |
| `eject_s` | ejection, seconds after the start of injection |
| `mould_compliance_um_per_MPa` | how much the mould opens (0 = rigid) |
| `numerics` | `dt_max`, `eta_max`, `eta_solid`, `ramp_s` |
| `output` | directory for the results |

`cooling`: `block_mm` (corners of the mould), `steel`, `coolant`, `channels` (each `along`, `at_mm`, `diameter_mm`, `coolant_C`, and `flow_l_min` or `h_film`), `open_s`, `h_air`, `air_C`, `largest_cell_mm`.

## Options

- `--cell 0.25`: another cell size than in the file.
- `--output DIR`
- `--no-warp`: stop before the elastic step and save the state. `--warp-only`: do only that step. Useful when the GPU machine has no JAX-FEM.

## Results

- `<name>.json`: summary with the volume of the grid relative to the STL (`null` if several shells overlap), filling time, pressures, gate freeze-off, mass, shrinkage, warpage, stress, residuals and remarks on the resolution.
- `<name>_mould.vtu`: per cell, in the mould: time of filling and of solidification, pressure at solidification, temperature, volumetric shrinkage.
- `<name>_part.vtu`: the free part: displacement, warpage, residual stress.
- `<name>_tool.vtr`: temperature of the mould (only with `cooling`).

The `.vtu` and `.vtr` files open in ParaView.

## Resolution

At least 8 cells across the thinnest wall and 16 across the gate. With 2 or 3 cells the calculated warpage of the example is almost twice as large as with 8. A wall that is not parallel to the grid is a staircase; with 16 cells across it the pressure drop is 3 to 6 % off.
