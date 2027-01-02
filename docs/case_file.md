# Case file

`moldsolve run case.yaml` runs a case, `moldsolve check case.yaml` only says what is wrong with it or what would be calculated. `moldsolve new part.stl` writes a draft, and `moldsolve schema` prints all entries as JSON Schema. Lengths are in mm, temperatures in °C, pressures in MPa. Paths are relative to the case file. Unknown entries are an error, and `null` is the same as leaving the entry out. See [`examples/tray`](../examples/tray) for two commented files.

## Entries

| Entry | Meaning |
|---|---|
| `stl`, `stl_unit_mm` | closed surface of the part, including its gate; its runner can be in it too, or be given as `runners`. Several separate cavities are allowed, each with a gate. One file or a list; several overlapping closed shells are allowed. STL, or STEP, IGES and BREP with `pip install -e ".[step]"` (Gmsh); those have their unit in the file, and round faces are divided until the volume is right within 0.1 % |
| `cell_mm` | cell size, one number or `[x, y, z]` |
| `symmetry_mm` | e.g. `{y: 0.0}`: model only the part above this plane |
| `gate` **or** `gates` | where the melt enters, one [region](#regions) or a list of them. Put it at the far end of the gate land, not at the part itself |
| `runners` | sprue, runners and gates as a network of channels, see [below](#runners). Flow rate and pressures are then those at the nozzle |
| `cut_off` | region(s) removed before the part warps (the gate) |
| `material` | name of a material that comes with the program (`moldsolve materials`), or your own [material file](#material-files) |
| `melt_C`, `room_C` | temperatures of the melt and of the room |
| `wall_C` **or** `cooling` | fixed wall temperature, or a mould with [cooling channels](#cooling) |
| `wall_regions` | parts of the wall with a temperature of their own, e.g. around a hot runner: a list of regions, each with `wall_C` |
| `h_wall` | heat transfer between plastic and mould, W/m²/K: one value, or rows `[pressure in MPa, W/m²/K]` |
| `inserts` | metal parts that are moulded in, see [below](#metal-inserts) |
| `flow_cm3_s` **or** `fill_time_s` | flow rate: one value, or rows `[filled fraction, cm³/s]`; or the time in which the cavity fills. With symmetry it is the flow into the whole part, with `runners` the flow out of the nozzle for all cavities |
| `pressure_limit_MPa` | above it the machine holds the pressure and the flow falls; the result can be a short shot |
| `switch_over` | when filling passes to packing: at the first of `filled` (fraction), `pressure_MPa`, `time_s`. Without it, when the cavity is full |
| `pack_MPa` | rows `[seconds after switch-over, pressure at the gate]`, with `runners` at the nozzle |
| `pack_pressure_MPa` and `pack_time_s` | instead of `pack_MPa`: a constant pressure for that time after switch-over, then none |
| `eject_s` | ejection, seconds after the start of injection. Not known: set it long, `last_to_solidify` in the results then gives the cooling time |
| `stored_h` | hours between ejection and the moment for which shape and residual stress are given, 24 if not given. The part cools in still air and its stress relaxes meanwhile, quickly at first and ever more slowly. Counts only for materials with ageing data |
| `friction` | coefficient of friction between plastic and mould, which decides how much a wall can contract before ejection. Without it, that of the material file, or 0.3. Measured on steel: 0.24 to 0.50 for polystyrene, 0.25 to 0.34 for polypropylene, 0.41 to 0.65 for polycarbonate ([source](https://doi.org/10.3390/jmmp10020045)) |
| `mould_compliance_um_per_MPa` | how much the mould opens under pressure (0 = rigid). Without it the mould is rigid too, and a remark says so |
| `numerics` | `dt_max` (s), `ramp_s` (time to reach the packing pressure), `eta_max`, `eta_solid` (only for materials without any data for the solid), `elastic` (`warp`, or `jax-fem` for comparison) |
| `output` | directory for the results |

## Regions

`{box: [[x, y, z], [x, y, z]]}`, `{centre: [x, y, z], radius: r}`, `{cylinder: [[x, y, z], [x, y, z]], radius: r}` (the two ends of its axis) or `{stl: file.stl}`. A gate may also have

- `opens_s`: when its valve opens,
- `opens_when_reached: true`: the valve opens as soon as melt from another gate arrives (sequential filling without a weld line),
- `closes_s`: when it shuts.

## Runners

Without this entry the melt enters at the gate with `melt_C` and the pressure of the machine. With it, it starts at the nozzle, loses pressure, gets hotter by shearing and colder at the wall, and every gate has a pressure, a flow and a temperature of its own.

```yaml
runners:
  nozzle_mm: [-36, 0, 61]                       # where the melt comes from the machine
  cavities: 2                                   # equal cavities of which the STL shows one
  channels:
    - {path_mm: [[-36, 0, 61], [-36, 0, 1]], diameter_mm: [3.5, 6]}                  # sprue, a cone
    - {path_mm: [[-36, 0, 1], [-8, 0, 1]], diameter_mm: 5, count: 2}                 # runner, one to each cavity
    - {path_mm: [[-8, 0, 1], [-6, 0, 1]], width_mm: 6, height_mm: 2, count: 2}       # gate
```

- `path_mm`: points along the middle of the channel. The order of the channels and their directions do not matter; where the end of one touches another, that one branches. No loops.
- `diameter_mm`: one value, or the values at the first and the last point. Or `width_mm` and `height_mm`, and `bottom_width_mm` for a trapezoid.
- Every free end must lie at a `gate`, and every gate needs an end. If the gate land is already in the STL, end the network there; do not model it twice.
- `cavities` and `count`: the STL shows one cavity and the mould has several equal ones. `count` says how many of a channel the mould has: 1 for the sprue, more after each branch. Cavities that differ, or are fed differently, belong into the STL as separate bodies, each with a gate; then `cavities` stays 1.
- `symmetry_mm`: give only the channels on the side that is modelled, and those in the plane. What lies behind the plane is counted by itself.
- `heated_C`: hot runner, full of melt from the start; its plastic is not waste. Valve gates: `opens_s` and `closes_s` at the gates.
- `wall_C`, `h_wall`: of the cold runners, if they differ from the part.

To balance the cavities of a family mould, let the program search the size of a channel; requirements can be any number inside of `runners`, `gates`, `channels` and `cavities`:

```bash
moldsolve optimise family.yaml --between "runners.channels[3].diameter_mm=[2,4]" --goal cavities_full_apart_s --require "runners.solid_after_s<=40"
```

Time counts from when the melt leaves the nozzle, so `fill_time_s` in the results includes the filling of the runners. `fill_time_s` in the case file is for the cavity alone. In the results: `runners`, `gates`, `channels`, and `cavities` if the STL shows several. `NAME_runners.vtu` has the network as lines; in ParaView the filter *Tube* gives them their thickness (`size_mm`). What the network leaves out: [Method](method.md#runners).

## Cooling

`block_mm` (corners of the mould), `steel` and `coolant` (material files, e.g. `steel_stavax` and `water`), `channels` (see below), `open_s` (from ejection to the next injection), `h_air`, `air_C`, `largest_cell_mm`. The temperature of the mould is calculated over repeated cycles until it repeats itself.

A channel has `coolant_C`, `flow_l_min` or `h_film`, and one of

- `along: y`, `at_mm: [[6, -14], [30, -14]]`, `diameter_mm`: straight through the whole mould, one or several;
- `path_mm: [[-40, 10, -12], [60, 10, -12], [60, 30, -12], [-40, 30, -12]]`, `diameter_mm`: round, along a line with bends. Let it end in or beyond the faces of the mould;
- `stl: channel.stl`: any closed surface, STL or STEP, for channels that follow the shape of the part. `diameter_mm` is then only needed for `flow_l_min`.

The film coefficient is that of a straight pipe, and the coolant has the same temperature all along the channel.

## Options

- `--set melt_C=230`: another value than in the file; can be repeated, and reaches inside: `--set switch_over.filled=0.98`, `--set gates[1].opens_s=0.4`. `null` takes an entry out.
- `--cell 0.25`: another cell size.
- The results of a run with `--set` or `--cell` are named after the change (`part_melt230.json`), so that they do not overwrite the others. `--name` chooses the name.
- `--json`: the answer as one JSON object, progress on standard error.
- `--output DIR`
- `--device cpu` or `cuda:0`: by default the GPU if there is one. `--threads N` on a CPU.
- `--no-warp`: stop before the elastic step and save the state. `--warp-only`: do only that step.

## Results

- `<name>.html`: one page that opens in any browser, without a network: the part in 3-D with sections, the filling as an animation, the warped shape, curves over time, all numbers.
- `<name>.json`: summary with the volume of the grid relative to the STL (`null` if several shells overlap), filling time, pressures, clamp force, air traps, weld lines, gate freeze-off, mass, shrinkage, warpage, stress, and remarks on the resolution.
- `<name>_fields.npz`: all fields, for `moldsolve query`.
- `<name>_mould.vtu`: per cell, in the mould: time of filling and of solidification, temperature of the front, shear rate and stress, weld lines, wall thickness, pressure at solidification, crystallised share, volumetric shrinkage, missing depth (sink marks and voids).
- `<name>_part.vtu`: the free part: displacement, warpage, residual stress.
- `<name>_tool.vtr`: temperature of the mould (only with `cooling`).

The `.vtu` and `.vtr` files open in ParaView.

`moldsolve study` runs many variants:

```bash
moldsolve study part.yaml --vary melt_C=[220,240] --vary "pack_MPa=[[[0,40],[8,40]],[[0,60],[8,60]]]"        # one entry at a time
moldsolve study part.yaml --vary melt_C=[220,240] --vary wall_C=[35,55] --full --best warpage_max_um --require "injection_pressure_max_MPa<=80"
```

It writes `<name>_study_<entries>.json` with a table of all runs and what is special about each in `remarks`, how each result goes from the lowest to the highest value of an entry, and the best run. On a CPU several runs go on at the same time. A run that is there already with the same input is not repeated.

Without a viewer, `moldsolve query` answers questions about a result, and `moldsolve schema --results` says what each number means:

```bash
moldsolve query results/part.json                                   # the fields and their ranges
moldsolve query results/part.json solid_after_s --above 20          # where it is solid only after 20 s
moldsolve query results/part.json warpage_z_um --line 0,0,0 60,0,0 --points 13
moldsolve query results/part.json fill_time_s --at 30,0,2
moldsolve query results/part.json --history gate_pressure_MPa
```

`moldsolve picture` draws a field as a PNG file, for reports: the part from above and below, warpage and displacement in the changed shape, or a cut.

```bash
moldsolve picture results/part.json fill_time_s
moldsolve picture results/part.json warpage_z_um --view above --exaggerate 50
moldsolve picture results/part.json solid_after_s --section y=0 --limits 0 20 -o cut.png
```

## Metal inserts

```yaml
inserts:
  - cylinder: [[12, 0, 0], [12, 0, 6]]      # the two ends of its axis; or box, or stl
    radius: 2.5
    hole_radius: 1.2                        # filled by a pin of the mould; leave it out for a solid insert
    material: brass_cw614n
    start_C: 30                             # when the injection starts
```

An insert takes the place of the plastic where the two overlap, so the STL file of the part may have a hollow for it or not. It may stand out of the part; there it touches the mould. `h_mould` is the heat transfer between insert and mould, by default that of the plastic (`h_wall`); nobody has measured it for your insert, so try two values. The material file needs density, `k`, `cp`, `E`, `nu` and `alpha`.

Its temperature is calculated during the whole cycle. After ejection it stays in the part and holds on to the plastic, which causes stress around it. That stress is calculated without the cracks or the creep that relieve it in time. The field `von_mises_MPa` has its peaks at the edges of the insert, and they grow with finer cells: compare variants with the same cells.

## Material files

Every value is a number in SI units, or `{value: ..., unit: ..., source: ..., locator: ...}`. `null` means that nobody has found it, and a run that needs it stops and says so.

| Data | Entries |
|---|---|
| Viscosity, one of | Cross-WLF as in data sheets: `cross_n`, `cross_tau`, `cross_D1`, `cross_D2`, `cross_D3`, `cross_A1`, `cross_A2` · the same law in another form: `cross_H`, `cross_T0`, `cross_c1`, `cross_c2`, `cross_s` · with an exponential in 1/T: `cross_B`, `cross_Tb`, `cross_beta` |
| p-v-T, two-domain Tait | `b1m` … `b4m`, `b1s` … `b4s`, `b5`, `b6`, and `b7` … `b9` for a semi-crystalline plastic |
| Heat | `k` and `cp`, as one value, as `k_melt` and `k_solid`, or over the temperature in `table` |
| Solid, one of | relaxation: the block `glass` with `G_Pa` and `tau_s`, and `WLF_Tr`, `WLF_C1`, `WLF_C2`, `WLF_C3`; with `ageing_T1` and `ageing_T10` also how the cold glass relaxes with its age (the temperatures at which its relaxation time is its age, and ten times its age; `ageing_least`, 0.01 if not given, is the smallest ratio of age to relaxation time). Without these two, residual stress comes out too high · elastic: `E` and `nu`, or `G_solid`. Without either, warpage is not calculated |
| Crystallisation (optional) | the block `crystallisation`: `growth: mandelkern`, `hoffman-lauritzen` (Schneider's equations with nuclei) or `rate` (Nakamura's rule), latent heat, and how crystals thicken the melt. See `hdpe_m80064.yaml` |
| Fibres (optional) | the block `fibres`: `aspect` (length / diameter), `interaction` (C_I) and `slow` (κ, 1 if not given) for their orientation; `share_by_volume`, or `share_by_weight` and the `density` of the fibre; `E`, `nu`, `alpha` of the fibre and `E_plastic`, `nu_plastic` of the plastic without fibres, for shrinkage and warpage. All other data of the file must be those of the filled plastic |

`ps_678e.yaml` and `pc_cd2000.yaml` (amorphous, with relaxation) and `hdpe_m80064.yaml` (semi-crystalline) in `src/moldsolve/data/` are complete examples. Optional entries: `caution` (a text that every run repeats in its remarks) and `processed` (settings of published experiments, each with its source).

## Resolution

Eight cells across the thinnest wall and 16 across the gate are a good choice; four across the wall bring the filling pressure to about 5 %. The run notes where the grid is coarser than that. A wall that is not parallel to the grid is a staircase: with 8, 16 and 32 cells across an inclined slit the pressure drop is 6 to 10 %, 3 to 5 % and less than 2 % off (`tests/test_walls.py`).
