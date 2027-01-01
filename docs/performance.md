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

With the mould and its cooling channels calculated over 6 to 7 cycles first (`cooled.yaml`):

| Cell (mm) | Mould, CPU / GPU | **Total, CPU / GPU** |
|---|---|---|
| 1.0 | 2.7 / 4.6 | **7.2 / 9.8** |
| 0.5 | 12 / 4.1 | **29 / 12** |
| 0.333 | 46 / 9.5 | **113 / 24** |
| 0.25 | not measured / 17 | **not measured / 39** |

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
