# Speed

Same program on CPU and GPU. **It has not been compared with commercial software.** The factors below are against this program's own CPU version, which does not use all cores fully; a CPU program tuned for 16 threads would narrow the gap to roughly 10 to 17 times for a single flow solve.

CPU: Ryzen 7 8700G (8 cores). GPU: RTX 4090. Double precision outside, single precision in the preconditioner.

## Flow solver

`validation/benchmark/run.py`: a quarter of a lens, cold skin and hot core (viscosity ratio about 10⁴), tolerance 1e-4, cold start, without compilation.

| Grid | Cells in the cavity | Solve, CPU (s) | Solve, GPU (s) | Factor | Filling step, CPU (s) | Filling step, GPU (s) | Factor |
|---|---|---|---|---|---|---|---|
| 48 × 24 × 12 | 7,466 | 0.13 | 0.0074 | 17 | 0.38 | 0.027 | 14 |
| 96 × 48 × 24 | 59,700 | 1.45 | 0.039 | 37 | 3.17 | 0.084 | 38 |
| 144 × 72 × 36 | 201,624 | 7.73 | 0.118 | 65 | 17.14 | 0.248 | 69 |
| 192 × 96 × 48 | 477,860 | not measured | 0.319 | | not measured | 0.696 | |

Both columns are from the same version of the program. A later version is 6 to 18 % faster on the GPU in most of these cases; the CPU was not measured again.

## Whole runs

Filling, packing and cooling until everything is solid, with compilation:

| Case | Cells in the cavity | CPU | GPU |
|---|---|---|---|
| Lens, quarter | 14,711 | 329 s | 43 s |
| Lens, quarter | 60,220 | not measured | 61 s |
| Lens, quarter | 203,400 | not measured | 184 s |

The mould temperature of the lens tool to the periodic state (5 cycles) takes 12 s for 0.49 million cells and 47 s for 2.43 million on the GPU. The elastic step runs on the CPU only.

Small cases gain little from a GPU: compilation takes a large part of the time.

## Memory on the GPU

Seen with `nvidia-smi` for the tray example with a glass (double precision, `XLA_PYTHON_CLIENT_PREALLOCATE=false`); JAX takes memory in large pieces, so the need itself can be lower.

| Grid | Cells in the cavity | Filling | Packing |
|---|---|---|---|
| 199 × 61 × 37 | 133,414 | 2.5 GiB | 4.5 GiB |
| 264 × 80 × 48 | 303,360 | 4.0 GiB | 8.1 GiB |
