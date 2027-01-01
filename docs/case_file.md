# Case file

`python -m moldsolve case.yaml` runs a case. Lengths are in mm, temperatures in °C, pressures in MPa. Paths are relative to the case file. Unknown entries are an error. See [`examples/tray`](../examples/tray) for two commented files.

## Entries

| Entry | Meaning |
|---|---|
| `stl`, `stl_unit_mm` | closed surface of the part, including its gate (and its runner, if it is to be modelled); one file or a list; several overlapping closed shells are allowed |
| `cell_mm` | cell size, one number or `[x, y, z]` |
| `symmetry_mm` | e.g. `{y: 0.0}`: model only the part above this plane |
| `gate` **or** `gates` | where the melt enters, one [region](#regions) or a list of them. Put it at the far end of the gate land, not at the part itself |
| `cut_off` | region(s) removed before the part warps (the gate) |
| `material` | [material file](#material-files) |
| `melt_C`, `room_C` | temperatures of the melt and of the room |
| `wall_C` **or** `cooling` | fixed wall temperature, or a mould with [cooling channels](#cooling) |
| `wall_regions` | parts of the wall with a temperature of their own, e.g. around a hot runner: a list of regions, each with `wall_C` |
| `h_wall` | heat transfer between plastic and mould, W/m²/K: one value, or rows `[pressure in MPa, W/m²/K]` |
| `flow_cm3_s` **or** `fill_time_s` | flow rate: one value, or rows `[filled fraction, cm³/s]`; or the time in which the cavity fills |
| `pressure_limit_MPa` | above it the machine holds the pressure and the flow falls; the result can be a short shot |
| `switch_over` | when filling passes to packing: at the first of `filled` (fraction), `pressure_MPa`, `time_s`. Without it, when the cavity is full |
| `pack_MPa` | rows `[seconds after switch-over, pressure at the gate]` |
| `eject_s` | ejection, seconds after the start of injection |
| `mould_compliance_um_per_MPa` | how much the mould opens (0 = rigid) |
| `numerics` | `dt_max` (s), `ramp_s` (time to reach the packing pressure), `eta_max`, `eta_solid` (only for materials without any data for the solid), `elastic` (`warp`, or `jax-fem` for comparison) |
| `output` | directory for the results |

## Regions

`{box: [[x, y, z], [x, y, z]]}`, `{centre: [x, y, z], radius: r}` or `{stl: file.stl}`. A gate may also have

- `opens_s`: when its valve opens,
- `opens_when_reached: true`: the valve opens as soon as melt from another gate arrives (sequential filling without a weld line),
- `closes_s`: when it shuts.

## Cooling

`block_mm` (corners of the mould), `steel` and `coolant` (material files), `channels` (each `along`, `at_mm`, `diameter_mm`, `coolant_C`, and `flow_l_min` or `h_film`), `open_s` (from ejection to the next injection), `h_air`, `air_C`, `largest_cell_mm`. The temperature of the mould is calculated over repeated cycles until it repeats itself.

## Options

- `--cell 0.25`: another cell size than in the file.
- `--output DIR`
- `--device cpu` or `cuda:0`: by default the GPU if there is one. `--threads N` on a CPU.
- `--no-warp`: stop before the elastic step and save the state. `--warp-only`: do only that step.

## Results

- `<name>.html`: one page that opens in any browser, without a network: the part in 3-D with sections, the filling as an animation, the warped shape, curves over time, all numbers.
- `<name>.json`: summary with the volume of the grid relative to the STL (`null` if several shells overlap), filling time, pressures, clamp force, air traps, weld lines, gate freeze-off, mass, shrinkage, warpage, stress, and remarks on the resolution.
- `<name>_mould.vtu`: per cell, in the mould: time of filling and of solidification, temperature of the front, shear rate and stress, weld lines, wall thickness, pressure at solidification, crystallised share, volumetric shrinkage, missing depth (sink marks and voids).
- `<name>_part.vtu`: the free part: displacement, warpage, residual stress.
- `<name>_tool.vtr`: temperature of the mould (only with `cooling`).

The `.vtu` and `.vtr` files open in ParaView.

## Material files

Every value is a number in SI units, or `{value: ..., unit: ..., source: ..., locator: ...}`. `null` means that nobody has found it, and a run that needs it stops and says so.

| Data | Entries |
|---|---|
| Viscosity, one of | Cross-WLF as in data sheets: `cross_n`, `cross_tau`, `cross_D1`, `cross_D2`, `cross_D3`, `cross_A1`, `cross_A2` · the same law in another form: `cross_H`, `cross_T0`, `cross_c1`, `cross_c2`, `cross_s` · with an exponential in 1/T: `cross_B`, `cross_Tb`, `cross_beta` |
| p-v-T, two-domain Tait | `b1m` … `b4m`, `b1s` … `b4s`, `b5`, `b6`, and `b7` … `b9` for a semi-crystalline plastic |
| Heat | `k` and `cp`, as one value, as `k_melt` and `k_solid`, or over the temperature in `table` |
| Solid, one of | relaxation: the block `glass` with `G_Pa` and `tau_s`, and `WLF_Tr`, `WLF_C1`, `WLF_C2`, `WLF_C3` · elastic: `E` and `nu`, or `G_solid`. Without either, warpage is not calculated |
| Crystallisation (optional) | the block `crystallisation`: `growth: mandelkern`, `hoffman-lauritzen` (Schneider's equations with nuclei) or `rate` (Nakamura's rule), latent heat, and how crystals thicken the melt. See `hdpe_m80064.yaml` |

`ps_678e.yaml` (amorphous, with relaxation) and `hdpe_m80064.yaml` (semi-crystalline) are complete examples.

## Resolution

Eight cells across the thinnest wall and 16 across the gate are a good choice; four across the wall bring the filling pressure to about 5 %. The run notes where the grid is coarser than that. A wall that is not parallel to the grid is a staircase: with 8, 16 and 32 cells across an inclined slit the pressure drop is 6 to 10 %, 3 to 5 % and less than 2 % off (`tests/test_walls.py`).
