# Speed

The same kernels run on a CPU and on an NVIDIA GPU. **Neither speed nor accuracy has been compared with commercial software.**

CPU: Ryzen 7 8700G, 8 cores. GPU: RTX 4090, shared with another program during the measurement. Outer iteration in double precision, preconditioner in single precision. Results in `validation/benchmark/`.

## Whole cycles

The tray of `examples/tray/`, half of it: 60 × 20 × 12 mm with 2 mm walls, from the first melt to the warped part. Seconds, kernels already compiled.

| Cell (mm) | Cells in the part | Fill, CPU / GPU | Pack and cool | Warp | **Total, CPU / GPU** |
|---|---|---|---|---|---|
| 1.0 | 4,740 | 0.9 / 1.1 | 3.4 / 3.7 | 0.1 / 0.2 | **4.5 / 5.0** |
| 0.5 | 37,920 | 4.5 / 1.9 | 12 / 4.7 | 0.4 / 0.5 | **16 / 7.0** |
| 0.333 | 133,414 | 24 / 4.1 | 40 / 7.9 | 1.1 / 1.8 | **66 / 14** |
| 0.25 | 303,360 | 72 / 6.3 | 93 / 13 | 2.0 / 3.0 | **167 / 22** |
| 0.2 | 595,200 | not measured / 12 | not measured / 23 | not measured / 6.5 | **not measured / 41** |

With the mould and its cooling channels calculated over 6 cycles first (`cooled.yaml`):

| Cell (mm) | Cells in the mould: grid, after far ones were put together | Mould, CPU / GPU | **Total, CPU / GPU** |
|---|---|---|---|
| 1.0 | 159,936 → 60,155 | 1.0 / 2.4 | **5.5 / 7.4** |
| 0.5 | 591,360 → 190,383 | 4.7 / 3.6 | **21 / 11** |
| 0.333 | 1,417,416 → 437,164 | 12 / 4.8 | **78 / 19** |
| 0.25 | 2,740,864 → 807,590 | 26 / 9.7 | **193 / 32** |

With sprue, runners and gates as a network (`runners.yaml`), on the CPU: 5.8 s instead of 4.4 s with 1 mm cells, 18.8 s instead of 16.4 s with 0.5 mm. The network adds 1.4 s and 2.4 s: its cost grows much more slowly than the number of cells, so its share falls.

The fan rotor of `examples/fan/`, 120 mm across, with the mould, three channels and a brass insert, on the GPU:

| Cell (mm) | Cells in the part | Cells in the mould | Mould | Fill | Pack and cool | Warp | **Total** |
|---|---|---|---|---|---|---|---|
| 0.75 | 90,842 | 3,492,810 → 879,082 | 9.7 | 5.0 | 13 | 3.0 | **31** |
| 0.5 | 300,946 | 8,406,828 → 1,969,807 | 28 | 9.5 | 27 | 10 | **75** |
| 0.333 | 1,017,662 | 21,708,135 → 4,476,815 | 81 | 34 | 104 | 42 | **260** |

What the finer grid changes in the result:

| Cell (mm) | Pressure at 95 % filled | Highest injection pressure | Gate frozen | All solid | Linear shrinkage | Largest warpage |
|---|---|---|---|---|---|---|
| 0.75 | 22.4 MPa | 50.3 MPa | 17.6 s | 23.1 s | 0.475 % | 0.150 mm |
| 0.5 | 20.9 MPa | 28.2 MPa | 18.6 s | 22.7 s | 0.466 % | 0.145 mm |
| 0.333 | 20.0 MPa | 31.4 MPa | 18.5 s | 23.3 s | 0.459 % | 0.139 mm |

The highest pressure comes up in the last moments of filling, when the last corners close, and depends most on the grid.

With a few thousand cells the CPU is as fast. The GPU is 2.3 times faster with 38,000 cells and 7.6 times with 300,000.

Warp compiles the kernels when they are first needed and keeps them in `~/.cache/warp`. The first run of the tray with 1 mm cells takes 17 s on the CPU, the second 5 s, including the start of Python and the results page.

## One flow solve

`validation/benchmark/run.py`: a quarter of a lens, cold skin and hot core (viscosities differ by a factor of 10⁴), tolerance 1e-4, from zero.

| Cells in the cavity | Iterations | CPU (ms) | GPU (ms) |
|---|---|---|---|
| 7,466 | 11 | 8 | 10 |
| 59,700 | 12 | 34 | 12 |
| 201,624 | 13 | 120 | 15 |
| 477,860 | 15 | 445 | 32 |
| 1,132,382 | 16 | not measured | 66 |

## Comparisons with experiments

On the CPU: polystyrene plate 6 s, ABS strip 28 s, one condition of the shrinkage plate 15 s, polyethylene plate 4 s. With version 0.1.1 the strip took 9 minutes and the shrinkage plate 6.

## Hints

- Several runs at once should share the cores: set `--threads` or `OMP_NUM_THREADS`. With more threads than free cores, each one waits for the slowest.
- Time grows a little faster than the number of cells, because finer cells also need more time steps during filling.
