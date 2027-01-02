# Working with MoldSolve

MoldSolve calculates one injection-moulding cycle in 3-D: filling, packing and cooling, mould temperature, and the warped part with its residual stress. Input: a STEP file, or a closed STL surface, and a YAML case file. Lengths in mm, temperatures in °C, pressures in MPa; units are in the names (`fill_time_s`, `warpage_max_um`).

Every command takes `--json`: then standard output holds one JSON object with `"ok": true` or `false`, and nothing else. Exit codes: 0 done, 2 wrong input (all problems are listed, each with its place `at`), 3 the calculation failed.

## The steps

```bash
moldsolve inspect part.stl --json             # size, wall thickness, outer faces, symmetry, cell sizes with their computing time
moldsolve materials --json                    # which materials are complete
moldsolve new part.stl -o part.yaml --set material=ps_678e      # draft; null where something is missing
moldsolve check part.yaml --json              # everything that is wrong, or what will be calculated and how long it takes
moldsolve run part.yaml --json                # results in results/part.json, .html and more
moldsolve query results/part.json             # which fields there are, with their ranges
moldsolve query results/part.json warpage_um --top 5
moldsolve picture results/part.json warpage_um       # a PNG file of it; --section y=0 for a cut
moldsolve run part.yaml --set melt_C=230 --json                 # a variant: results/part_melt230.json
moldsolve compare results/part.json results/part_melt230.json --json
moldsolve study part.yaml --vary melt_C=[220,240] --vary wall_C=[35,55] --json        # many variants, and which entry changes what
moldsolve optimise part.yaml --between pack_pressure_MPa=[20,80] --between melt_C=[215,240] --goal warpage_max_um --require 'missing_depth_max_um<=30' --json
```

1. **inspect.** Is the size right? A STEP file says its unit (reading it needs `pip install "gmsh>=4.15,<5"`). STL files have none: if the part is 2.4 "mm" long it was probably drawn in inches (`--unit 25.4`). Look at `outer_faces`: the gate usually ends on one of the smallest. `thickest_places` decide how long the part must cool, not its walls.
2. **new**, then fill in every `null`. The comments in the draft say what the STL file suggests for gate, cut-off and symmetry.
3. **check** until it reports no problem. Read `remarks`, `cells_across`, `slowest_places` and `about_s`.
4. **run** with few cells first (2 to 4 across the wall, seconds to a minute). See whether the filling, the pressure and the gate make sense. Then run the same case with 8 cells across the wall: `--cell` with the value that `inspect` gives for it in `grids`, 0.25 for walls of 2 mm.
5. Trust a number only if it hardly changes from the coarse to the fine grid: `compare` shows it.
6. **query** instead of reading the big files. If you can look at images, `picture` shows at a glance where something is. The `.html` page is for people: give them its path.

A run of some minutes is normal with many cells. Start it in the background and look at its standard error for progress. Runs at the same time must share the cores of a CPU: `--threads`. `study` does that by itself (its `--threads` are for each run, `--jobs` is the number of runs at the same time), says in `effect` how each result goes from the lowest to the highest value of an entry and in `remarks` what is special about a run, does not repeat runs that are there already, and with `--best warpage_max_um --require 'injection_pressure_max_MPa<=80'` names the best one. `optimise` chooses the values itself within the ranges that you give: take ranges from the data sheet of the plastic and the limits of the machine, look at `around_the_best` (how far each entry may move) and at `notes`. Do both with few cells, then run the best settings with more. With runners, goals and requirements can also be numbers inside of `runners`, `gates`, `channels` and `cavities`: `runners.mass_g`, `channels[0].solid_after_s`, `gates[1].share_of_the_plastic` (count from 0). To balance the runners of different cavities, search the diameter of one channel with `--between 'runners.channels[3].diameter_mm=[2,4]' --goal cavities_full_apart_s`.

### If nobody knows the packing time or the cooling time

Calculate them. Run once with few cells, a packing time that is certainly too long (three times `gate_solid_after_at_least_s` of `check`) and an `eject_s` well after the slowest place of `slowest_places`. Then:

- `gate_frozen_s` is how long the packing must last. It depends on the packing itself, because melt that flows keeps the gate open: do not read it from a run whose packing ended earlier.
- `last_to_solidify` says how long the part must cool, and which place decides it. A thick boss can need four times as long as the walls; then the part, not the process, should change.

**Two clocks:** `pack_MPa` and `pack_time_s` count from the switch-over, which is at the end of filling. `gate_frozen_s`, `all_solid_s`, `last_to_solidify` and `eject_s` count from the start of injection. So packing time = `gate_frozen_s` − `fill_time_s`.

Set both and run again. A part that is ejected while a place is still melt can *look* better (a smaller `missing_depth_max_um` or cycle time): see `remarks` and `solid_at_ejection` first.

## What you must not make up

These values decide the result. Take them from the user, a data sheet or a publication, and say which. If nobody knows them, ask; if you assume something, tell the user that you did.

- **Material.** `moldsolve materials` says which files are complete. Another grade or another plastic is another material: do not use `ps_678e` for "some ABS" without saying so. Your own file: copy a complete one and replace **every** value.
- **Melt and mould temperature, flow rate or filling time, packing pressure and time, time of ejection.** For some materials `processed` has the settings of published experiments; they belong to those parts, not to yours.
- **`h_wall`**, heat transfer between plastic and mould, W/m²K. Published experiments used 3000 (PS, ABS), and 1020 without pressure to 5384 at 100 MPa (HDPE): `[[0, 1020], [100, 5384]]`.
- **Runners.** Diameters, lengths and number of cavities decide the pressure at the machine and the share of waste. Without them, say that the pressures are those at the gate.
- **Where the gate is.** If the STL file has no gate, ask where the melt enters; a region of the part itself can serve as gate, but then its freezing, and with it packing and shrinkage, is not that of a real gate.

## Case file

`moldsolve schema` prints every entry with its meaning. The smallest complete case:

```yaml
stl: part.stl
cell_mm: 0.5
gate: {box: [[-6, -8, 0], [-5, 8, 2]]}      # cells whose centre lies in this box; at the far end of the gate land
cut_off: {box: [[-6, -8, 0], [0, 8, 2]]}    # the whole gate, removed before the part warps
material: ps_678e
melt_C: 220
wall_C: 45                                  # or `cooling` with channels
h_wall: 3000
fill_time_s: 1.0                            # or flow_cm3_s, for the whole part even with symmetry
pack_MPa: [[0, 40], [8, 40], [8.1, 0]]      # [seconds after switch-over, pressure at the gate]
eject_s: 25                                 # from the start of injection
```

- `symmetry_mm: {y: 0}` halves the cells. Part, gate and cooling must all be symmetric about that plane.
- `pack_pressure_MPa: 40` and `pack_time_s: 8` can take the place of `pack_MPa`; they are easier to vary.
- Sprue and runners: `runners: {nozzle_mm: [-36, 0, 61], cavities: 2, channels: [{path_mm: [[-36, 0, 61], [-36, 0, 1]], diameter_mm: [3.5, 6]}, {path_mm: [[-36, 0, 1], [-6, 0, 1]], diameter_mm: 5, count: 2}]}`. Flow rate and all pressures of the case are then those at the nozzle. The last channel ends at the gate; `count` is how many of a channel the mould has. Equal cavities: `cavities`, and one of them in the STL. Different ones (family mould): all in the STL as separate bodies, `gates` with one for each. Hot runner: `heated_C`. `check` says how much pressure they need without a cold layer, and when they are solid.
- Metal parts that are moulded in: `inserts: [{cylinder: [[12, 0, 0], [12, 0, 6]], radius: 2.5, hole_radius: 1.2, material: brass_cw614n, start_C: 30}]`. Ask for their material and temperature too.
- `--set` changes any entry: `--set pack_MPa="[[0, 60], [8, 60], [8.1, 0]]"`, `--set switch_over.filled=0.98`, `--set gates[1].opens_s=0.4`. `null` takes an entry out: `--set fill_time_s=null --set flow_cm3_s=12`.
- The results of a variant get their own name, so they do not overwrite the first ones. `--name` chooses it.

## Reading the results

`moldsolve schema --results` explains every number and field.

| Question | Look at |
|---|---|
| Does it fill? | `status`, `filled`. A short shot stops there: no packing, no warpage |
| Pressure and clamp force of the machine | `injection_pressure_max_MPa` (at the nozzle with `runners`, else at the gate: then those of nozzle, sprue and runner come on top), `clamp_force_max_kN` |
| Runners | `runners` (waste, when they are solid), `channels` (which one takes the pressure), `gates` and `cavities`: do all fill at the same time (`cavities_full_apart_s`), with the same mass? |
| Is packing effective? | `gate_frozen_s` must be earlier than the end of the packing pressure; otherwise melt flows back, and `remarks` says how much. Field `pressure_at_solidification_MPa` |
| Cooling time | `all_solid_s`, and where in `last_to_solidify`; `solid_at_ejection` should be 1. Field `solid_after_s` |
| Sink marks and voids | `deepest_sinks`, field `missing_depth_um` |
| Weld lines, trapped air | `weld_lines`, `air_traps` |
| Fibres | `fibres`, fields `fibre_alignment` and `fibres_along_x`, `_y`, `_z`: the part shrinks less along them |
| How large to make the mould | `mean_linear_shrinkage_percent` |
| Warpage | `warpage_max_um`; `walls` says which wall is bent which way; `warpage_z_um --line` along an edge |

**`remarks` are part of the result.** Pass them on.

## What the results are worth

Compared with five published experiments on plates: cavity pressure within 1 to 6 MPa rms at peaks of 40 to 60 MPa; shrinkage within 0.07 percentage points rms; residual stress has the right shape, its largest compression is 0.9 to 1.6 times the measured one and the tension in the middle 2.1 to 2.5 times. **Warpage of a real part has never been compared with a measurement**: use it to rank variants, not as a tolerance. Say this when you report such numbers.

With fibres, shrinkage and warpage were not compared with any measurement. The same is true of metal inserts. Not modelled: back pressure of trapped air, jetting, deformation of cores.

Runner networks agree with the same runner on a fine grid within a few per cent, and were not compared with a measurement. **Moulds with 8 or more cavities on a branched runner fill unevenly in reality although all ways are equally long; here they come out even.** Say this if somebody asks about the balance of such a mould.

## When something goes wrong

| Message | What to do |
|---|---|
| the surface is not closed | repair the mesh in the CAD program. Several closed shells that overlap are fine |
| no cell of the part has its centre there | the region misses the part, lies behind the plane of symmetry, or is thinner than a cell |
| the part falls into separate pieces | the grid is too coarse for a thin place: smaller `cell_mm` |
| it is not connected to the nozzle; no channel begins at the nozzle | ends that meet must have the same coordinates |
| the runners end at ... places | give a gate for every free end, or take the channel out |
| the runner freezes before the gate | a thicker runner or gate land, or a shorter packing time: after that time the packing pressure no longer reaches the part |
| short shot | higher `melt_C`, shorter `fill_time_s`, higher `pressure_limit_MPa`, a thicker gate |
| still melt at ejection | later `eject_s`, or less plastic at the place that `last_to_solidify` names |
| the mould is taken as rigid | give `mould_compliance_um_per_MPa` if it is known; else tell the user that shrinkage may come out too large |
| a calculation failed | try a smaller `numerics.dt_max`, or other cells; then report it as a bug with the case file |

The first run compiles for about 15 s. From Python: `from moldsolve.case import run; summary = run("part.yaml", change={"melt_C": 230})`, and `moldsolve.query.Result("results/part.json")`.
