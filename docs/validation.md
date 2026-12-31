# Comparison with published experiments

Three moulding experiments from the literature. The material data come from the papers, the measured points were read from their figures (`data/literature/`, with reading errors). **No parameter was fitted to these measurements, but none of the comparisons was blind**: the measured values were known, and some inputs are not used as printed. Each section says which. The result files are next to the scripts in `validation/`; the `git_commit` in them belongs to the development repository, which is not public.

| Experiment | Compared | Result |
|---|---|---|
| [Polystyrene plate](#1-polystyrene-plate) | cavity pressure, residual stress | pressure 1.8 and 1.3 MPa rms; stress of the right shape, peak 2.6 times too large |
| [ABS strip](#2-abs-strip) | cavity pressure, residual stress, milled curvature | pressure 1.1 and 1.2 MPa rms; peak stress 1.2 to 1.3 times too large |
| [Shrinkage of a polystyrene plate](#3-shrinkage-of-a-polystyrene-plate) | shrinkage in 11 conditions | 0.09 and 0.13 percentage points rms (measured 0.27 to 0.68 %); the effect of the packing pressure is 60 to 70 % of the measured one |

## 1. Polystyrene plate

Zoetelief, Douven, Ingen Housz, *Polym. Eng. Sci.* **36**, 1886 (1996), [10.1002/pen.10585](https://doi.org/10.1002/pen.10585), specimen A: 80 × 35 × 2 mm with a 35 mm fan gate, Styron 678E, melt 473 K, walls 328 K. Input: the pressure measured at the entrance (P1). `python validation/ps_plate/run.py --nz 24 --beta 43.45 --mould 2`, about a minute.

![Polystyrene plate](figures/ps_plate.png)

**Two inputs are not used as printed.** Both choices were made after a first comparison:

- *Pressure coefficient of the viscosity*: 43.45 ± 12.1 GPa⁻¹ from an independent measurement on polystyrene (Sedlacek et al., quoted in [Reynolds et al. 2018](https://eprints.whiterose.ac.uk/172392/)) instead of 81 GPa⁻¹. The printed value does not reproduce the authors' own curves either.
- *Opening of the mould*: divided by half the thickness instead of the whole, twice the printed compliance. This reproduces the authors' own curve for this specimen.

| Run | P3, rms (MPa) | P4, rms (MPa) | Smallest stress (MPa) |
|---|---|---|---|
| measured | | | −2.5 |
| calculated by the authors | | | −9.5 |
| **both changes** | **1.8** | **1.3** | **−6.5** |
| viscosity coefficient at its limits | 2.8 / 4.0 | 1.6 / 2.4 | −6.0 / −6.9 |
| mould as printed | 8.7 | 2.6 | −8.5 |
| viscosity as printed | 8.8 | 5.0 | −7.9 |
| both as printed | 11.0 | 5.9 | −8.8 |

After the gate has frozen, the remaining pressure depends on the elasticity of the mould: a rigid mould gives 0 instead of 8 MPa at 26 s. Between 24 and 32 cells over the half thickness the errors change by 0.1 MPa.

## 2. ABS strip

Same paper, specimen B: 300 × 75 × 2.5 mm, Novodur P2X, melt 513 K, walls at 325 and 321 K. `python validation/abs_strip/run.py --nz 50 --mould 2`, about 9 minutes.

![ABS strip](figures/abs_strip.png)

- *Flow rate*: four times the printed value. The printed one would fill the strip in 4.7 s, the figures show 1.2 s.
- *Opening of the mould*: the reading of specimen A, taken over unchanged.
- *Relaxation spectrum*: four of the six printed modes. The other two are the rubber plateau of the melt, whose viscosity the Cross law already contains. This was noticed because P3 came out 12 MPa too low; the program now refuses such input.

| Run | P2, rms (MPa) | P3, rms (MPa) | Smallest stress on either side (MPa) | Core (MPa) |
|---|---|---|---|---|
| measured | | | −8.2 / −7.2 | 1.7 |
| calculated by the authors | 4.0 | 4.5 | −13.4 / −13.7 | 3.6 |
| **50 cells** | **1.1** | **1.2** | **−10.1 / −9.6** | **2.0** |
| 30 cells | 1.0 | 1.3 | −9.5 / −9.4 | 1.9 |
| mould as printed | 5.5 | 4.8 | −10.4 / −10.0 | 1.8 |

Pressures are compared after 1.5 s. With the point at 1.2 s, where the pressure rises by 10 MPa in a few hundredths of a second, the errors are 1.5 and 3.0 MPa. The measurements again favour the softer mould, but here the authors' own curve lies closer to the printed compliance, so the reading remains open.

The curvature of the milled bars, which is the raw measurement behind the stress, is 1.2 to 2.4 times too large. The bow of the whole strip is 0.08 1/m, measured 0.12 to 0.19 1/m: a small difference of large numbers.

## Why is the residual stress too large?

**Most likely part of the stress had relaxed before or during the milling. This is what is left after excluding other causes; it has not been shown directly.**

A separate one-dimensional model with the *measured* cavity pressure as input (`validation/ps_plate/stress_cause.py`, 10 s) gives:

- the same stress as the 3-D solver (−6.2 against −6.5 MPa), and the authors' curve (−9.8 against −9.5) under their assumption that pressure does not shift the relaxation. So neither the solver nor the pressure is the cause;
- a curvature that is also too large, so the polynomial fit used to get from curvature to stress is not the cause;
- no better agreement for a relaxation temperature 10 K lower or higher, storage for 12 days, less heat transfer to the mould, or a finer grid. Halving the pressure would do it, but the pressure was measured.

The strain frozen in by pressure can be checked without any milling: it also makes the shrinkage fall with the packing pressure, and there the measured effect is not smaller than the calculated one (section 3). Later, Jansen et al. ([1999](https://doi.org/10.1002/pen.11596)) removed the material with an excimer laser to avoid relaxation during the measurement and report agreement with the same kind of theory. Both specimens here were milled. (Only the abstract of that paper and a [review](https://repository.tudelft.nl/file/File_509f406f-2bd6-44fe-b558-fa513e748e15) were available.)

## 3. Shrinkage of a polystyrene plate

Jansen, van Dijk, Husselman, *Polym. Eng. Sci.* **38**, 838 (1998), [10.1002/pen.10249](https://doi.org/10.1002/pen.10249) ([open copy](https://ris.utwente.nl/ws/files/6399822/Jansen98effect.pdf)): 300 × 120 × 2.4 mm, film gate, PS 678E, measured two days after moulding. The material file is that of section 1, from another laboratory, unchanged. `python validation/ps_shrinkage/run.py --vary packing_MPa --value 70 --dx 5 --nz 24`, about 6 minutes.

![Shrinkage](figures/ps_shrinkage.png)

**Not given in the paper**, so the result is a range: the thickness of the gate (1.2 mm assumed), the elasticity of the mould (1.2e-12 m/Pa, that of the ABS mould), the pressure lost before the cavity (none assumed). The elasticity of the mould matters most: between the lowest and the highest packing pressure the shrinkage falls by 0.37 to 0.41 percentage points in the measurement, by 0.24 in the calculation, and by only 0.07 with a rigid mould.

| Packing (MPa) | Measured, along / across (%) | Calculated, 5 mm × 24 cells (%) | Calculated, 10 mm × 16 cells (%) |
|---|---|---|---|
| 5.8 | 0.65 / 0.68 | 0.508 / 0.509 | 0.511 / 0.511 |
| 35 | 0.57 / 0.65 | 0.481 / 0.485 | 0.485 / 0.486 |
| 58.3 | 0.31 / 0.31 | 0.345 / 0.348 | 0.360 / 0.361 |
| 70 | 0.28 / 0.27 | 0.264 / 0.268 | 0.279 / 0.281 |

- The calculation hardly reacts to injection speed, melt temperature and mould temperature (0.47 to 0.50 %). The measured values change by 0.05 to 0.17; the authors give up to 0.05 as the error of the measurement.
- At low pressure the calculated shrinkage is too small. The free contraction from the glass transition to room temperature is 0.59 %; relaxation just below the transition reduces it to about 0.5 % in the model. Ageing after moulding, which adds about 0.05 and 0.035 between 20 minutes and two days, is not modelled.
- The solver keeps the part stuck to the wall across its thickness until ejection, also after the pressure is gone. With the same pressure, the one-dimensional model that lets it come off gives 0.475 instead of 0.511 % at 5.8 MPa, and nearly the same at 58 and 70 MPa. This is a known weakness; removing it would increase the deviation at low pressure.
