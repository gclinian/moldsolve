# Comparison with published experiments

Five moulding experiments from the literature. The material data come from the papers, the measured points were read from their figures (`data/literature/`, with reading errors) or, for polyethylene, come with the authors' files. **No parameter was fitted to these measurements, but none of the comparisons was blind**: the measured values were known, and some inputs are not used as printed. Each section says which. All numbers here are from version 0.2.0. The result files are next to the scripts in `validation/`; the `git_commit` in them belongs to the development repository, which is not public. Computing times are for 8 cores of a Ryzen 7 8700G.

| Experiment | Compared | Result |
|---|---|---|
| [Polystyrene plate](#1-polystyrene-plate) | cavity pressure, residual stress | pressure 2.1 and 0.8 MPa rms at peaks of 47 and 43 MPa; stress of the right shape, peak 2.4 times too large |
| [ABS strip](#2-abs-strip) | cavity pressure, residual stress, milled curvature | pressure 1.7 and 2.8 MPa rms at peaks of 44 to 47 MPa; peak stress 1.4 to 1.5 times too large, core 2.8 times |
| [Shrinkage of a polystyrene plate](#3-shrinkage-of-a-polystyrene-plate) | shrinkage in 11 conditions | 0.12 and 0.16 percentage points rms (measured 0.27 to 0.68 %); the effect of the packing pressure is 50 to 60 % of the measured one |
| [Polyethylene plate](#4-polyethylene-plate) | cavity pressure, with crystallisation | 4 to 5 MPa rms at peaks of 57 and 59 MPa; the pressure falls to half within 0.3 s of the measured time |
| [Glass fibres in a disk](#5-orientation-of-glass-fibres-in-a-disk) | fibre orientation | 0.09 to 0.15 rms along the flow, where two measured disks differ by 0.05 to 0.11 |

## 1. Polystyrene plate

Zoetelief, Douven, Ingen Housz, *Polym. Eng. Sci.* **36**, 1886 (1996), [10.1002/pen.10585](https://doi.org/10.1002/pen.10585), specimen A: 80 × 35 × 2 mm with a 35 mm fan gate, Styron 678E, melt 473 K, walls 328 K. Input: the pressure measured at the entrance (P1). `python validation/ps_plate/run.py --nz 24 --beta 43.45 --mould 2`, about 6 seconds.

![Polystyrene plate](figures/ps_plate.png)

**Two inputs are not used as printed.** Both choices were made after a first comparison:

- *Pressure coefficient of the viscosity*: 43.45 ± 12.1 GPa⁻¹ from an independent measurement on polystyrene (Sedlacek et al., quoted in [Reynolds et al. 2018](https://eprints.whiterose.ac.uk/172392/)) instead of 81 GPa⁻¹. The printed value does not reproduce the authors' own curves either.
- *Opening of the mould*: divided by half the thickness instead of the whole, twice the printed compliance. This reproduces the authors' own curve for this specimen.

| Run | P3, rms (MPa) | P4, rms (MPa) | Smallest stress (MPa) |
|---|---|---|---|
| measured | | | −2.5 |
| calculated by the authors | | | −9.5 |
| **both changes** | **2.1** | **0.8** | **−5.9** |
| viscosity coefficient at its limits | 4.8 / 2.0 | 2.4 / 1.9 | −5.6 / −6.5 |
| mould as printed | 7.0 | 2.3 | −7.6 |
| viscosity as printed | 8.2 | 4.8 | −7.4 |
| both as printed | 11.0 | 5.7 | −7.6 |

After the gate has frozen, the remaining pressure depends on the elasticity of the mould: a rigid mould gives 0 instead of 10.6 MPa at 26 s (measured 10.8). With 16, 24 or 32 cells over the half thickness the errors are the same within 0.1 MPa.

## 2. ABS strip

Same paper, specimen B: 300 × 75 × 2.5 mm, Novodur P2X, melt 513 K, walls at 325 and 321 K. `python validation/abs_strip/run.py --nz 50 --mould 2`, about 30 seconds.

![ABS strip](figures/abs_strip.png)

- *Flow rate*: four times the printed value. The printed one would fill the strip in 4.7 s, the figures show 1.2 s.
- *Opening of the mould*: the reading of specimen A, taken over unchanged.
- *Relaxation spectrum*: four of the six printed modes. The other two are the rubber plateau of the melt, whose viscosity the Cross law already contains. This was noticed because P3 came out 12 MPa too low; the program now refuses such input.

| Run | P2, rms (MPa) | P3, rms (MPa) | Smallest stress on either side (MPa) | Core (MPa) |
|---|---|---|---|---|
| measured | | | −8.2 / −7.2 | 1.7 |
| calculated by the authors | 3.9 | 3.0 | −13.4 / −13.7 | 3.6 |
| **50 cells** | **1.7** | **2.8** | **−11.5 / −10.9** | **4.8** |
| 30 cells | 1.7 | 2.8 | −11.1 / −10.7 | 4.6 |
| mould as printed | 5.0 | 4.7 | −12.6 / −12.1 | 3.6 |
| one-dimensional model, pressure of the 50-cell run | | | −11.2 / −10.8 | 4.6 |
| one-dimensional model, measured pressure | | | −10.9 / −10.7 | 3.6 |

Most of the error at P3 comes from a single point at 1.2 s, where the pressure rises by 10 MPa in a few hundredths of a second; without it the errors are 1.5 and 1.1 MPa. (The errors of the authors' curves are given without that point.) The measurements again favour the softer mould, but here the authors' own curve lies closer to the printed compliance, so the reading remains open.

The curvature of the milled bars, which is the raw measurement behind the stress, is 1.3 to 3.4 times too large (where it exceeds 0.3 1/m). The bow of the whole strip is 0.086 1/m, measured 0.12 to 0.19 1/m: a small difference of large numbers.

## Why is the residual stress too large?

**Most likely part of the stress had relaxed before or during the milling. This is what is left after excluding other causes; it has not been shown directly.**

A separate one-dimensional model with the *measured* cavity pressure as input (`validation/ps_plate/stress_cause.py`, 10 s) gives:

- the same stress as the 3-D solver (−6.2 against −5.9 MPa), and the authors' curve (−9.8 against −9.5) under their assumption that pressure does not shift the relaxation. So neither the solver nor the pressure is the cause;
- a curvature that is also too large, so the polynomial fit used to get from curvature to stress is not the cause;
- no better agreement for a relaxation temperature 10 K lower or higher, storage for 12 days, less heat transfer to the mould, or a finer grid. Halving the pressure would do it, but the pressure was measured.

The strain frozen in by pressure can be checked without any milling: it also makes the shrinkage fall with the packing pressure, and there the measured effect is not smaller than the calculated one (section 3). Later, Jansen et al. ([1999](https://doi.org/10.1002/pen.11596)) removed the material with an excimer laser to avoid relaxation during the measurement and report agreement with the same kind of theory. Both specimens here were milled. (Only the abstract of that paper and a [review](https://repository.tudelft.nl/file/File_509f406f-2bd6-44fe-b558-fa513e748e15) were available.)

## 3. Shrinkage of a polystyrene plate

Jansen, van Dijk, Husselman, *Polym. Eng. Sci.* **38**, 838 (1998), [10.1002/pen.10249](https://doi.org/10.1002/pen.10249) ([open copy](https://ris.utwente.nl/ws/files/6399822/Jansen98effect.pdf)): 300 × 120 × 2.4 mm, film gate, PS 678E, measured two days after moulding. The material file is that of section 1, from another laboratory, unchanged. `python validation/ps_shrinkage/run.py --vary packing_MPa --value 70`, about 20 seconds.

![Shrinkage](figures/ps_shrinkage.png)

**Not given in the paper**, so the result is a range: the thickness of the gate (1.2 mm assumed), the elasticity of the mould (1.2e-12 m/Pa, that of the ABS mould), the pressure lost before the cavity (none assumed). The elasticity of the mould matters most: between the lowest and the highest packing pressure the shrinkage falls by 0.37 to 0.41 percentage points in the measurement, by 0.22 in the calculation, and by only 0.08 with a rigid mould.

| Packing (MPa) | Measured, along / across (%) | Calculated, along / across (%) | Calculated, rigid mould (%) |
|---|---|---|---|
| 5.8 | 0.65 / 0.68 | 0.476 / 0.476 | 0.476 / 0.477 |
| 35 | 0.57 / 0.65 | 0.446 / 0.450 | 0.454 / 0.456 |
| 58.3 | 0.31 / 0.31 | 0.337 / 0.344 | 0.421 / 0.425 |
| 70 | 0.28 / 0.27 | 0.256 / 0.263 | 0.398 / 0.405 |

- The calculation hardly reacts to injection speed, melt temperature and mould temperature (0.44 to 0.45 %). The measured values change by 0.05 to 0.17; the authors give up to 0.05 as the error of the measurement.
- At low pressure the calculated shrinkage is too small. The free contraction from the glass transition to room temperature is 0.59 %; relaxation just below the transition reduces it to 0.475 % in the one-dimensional model. Ageing after moulding, which adds about 0.05 and 0.035 between 20 minutes and two days, is not modelled.
- With the same pressure, the one-dimensional model gives 0.475, 0.450, 0.354 and 0.268 %. So the deviation at low pressure comes from the assumptions or the material data, not from the 3-D solution.
- In the plane the part is taken to stick to the mould until ejection. This is the usual assumption; it was not checked.

## 4. Polyethylene plate

Krebelj, Krebelj, Halilovič, Mole, *Polymers* **13**, 138 (2021), [10.3390/polym13010138](https://doi.org/10.3390/polym13010138) (open access): 75.75 × 35.43 × 1.21 mm, high-density polyethylene Sabic M80064, melt 493 K, mould 323 K. Input: the pressure measured near the gate (P1). Compared: the pressures further along the flow. `python validation/hdpe_plate/run.py --nz 24`, about 4 seconds.

![Polyethylene plate](figures/hdpe_plate.png)

The crystallisation kinetics (Schneider's equations), the contact between plastic and mould as a function of pressure, and the elasticity of the mould are those of the paper. The authors took contact, elasticity and part of the kinetics from the literature and fitted the other kinetic parameters to calorimetry, not to the cavity pressure. One coefficient of the p-v-T data is a misprint and was corrected (b7, see the material file).

| Run | P2, rms (MPa) | P3, rms (MPa) | P2 down to half (s) | P3 down to half (s) |
|---|---|---|---|---|
| measured | | | 2.98 | 2.65 |
| 12 cells across the thickness | 5.0 | 4.3 | 3.05 | 2.70 |
| **24 cells** | **4.0** | **4.0** | **3.15** | **2.80** |
| 48 cells | 4.1 | 4.6 | 3.25 | 2.90 |
| 24 cells, without kinetics and heat of crystallisation | 27.8 | 26.4 | 1.65 | 1.50 |

The peak pressure is 3 MPa too low, and the pressure falls more evenly than measured. The paper gives calculated curves only in figures; they were not read off. Shrinkage and warpage of this plate were not measured.

## 5. Orientation of glass fibres in a disk

Vélez-García, [PhD thesis, Virginia Tech 2012](https://vtechworks.lib.vt.edu/handle/10919/27335), appendix B.1: polybutylene terephthalate with 30 wt% glass fibres, centre-gated disk 1.38 mm thick, filled in about a second until the front stood at 51.5 mm. The orientation was measured on sections of two disks, at four radii and 13 heights. `python validation/fibre_disk/run.py`, about 20 seconds.

![Fibres in a disk](figures/fibre_disk.png)

Circles and squares are the two disks. Blue: share of the orientation along the flow; orange: around the gate.

The two parameters of the model, C_I = 0.0112 and κ = 0.40, were determined in a rheometer, in simple shear ([Mazahir, PhD thesis, Virginia Tech 2013](https://vtechworks.lib.vt.edu/handle/10919/50654)), not in the disk. The orientation measured at the gate is the input, so only the other three radii are predictions. As in the thesis, the melt is Newtonian (350 Pa s) and isothermal, and the fibres do not act on the flow. In a disk of this thickness the walls do cool the melt within a second; the data for that are not in the thesis.

Error, rms over the 13 heights, against the mean of the two disks. In brackets: difference between the two disks.

| Distance from the centre | along the flow | around the gate | across the thickness |
|---|---|---|---|
| 7.6 mm | 0.12 (0.11) | 0.11 (0.11) | 0.05 (0.02) |
| 22.1 mm | 0.15 (0.09) | 0.13 (0.09) | 0.06 (0.01) |
| 46.9 mm | 0.09 (0.05) | 0.13 (0.05) | 0.05 (0.01) |

- The core with its fibres across the flow and the shell with fibres along it are there, with about the right width and values.
- Too many fibres point across the thickness (0.07, measured 0.02). That comes with an interaction coefficient that is the same in all directions.
- With random fibres at the gate instead of the measured ones the error is 0.10 to 0.13 along the flow and 0.05 to 0.15 across the thickness: the disk does not forget its gate. Without the slowing (κ = 1) it is 0.11 to 0.15 along the flow.
- The component between flow and thickness is 0.09 in the calculation and mostly below 0.05 in the measurement, with a sign that changes; it was not compared further.
- Cells of 1.5 mm in the plane instead of 0.75 mm change these errors by about 0.01.

## A runner as a network and in the grid

Not an experiment: the same runner calculated in two ways. A plate of 40 x 20 x 2 mm, fed from its side by a round runner, 5 mm in diameter and 40 mm long, whose last 2 mm are only 2 mm wide. Polystyrene 678E, melt 220 °C, mould 45 °C, 8 cm³/s, packing with 40 MPa. Once the runner is made of cells, once it is a [network](method.md#runners) tied to a grid of the plate alone.

| | 0.5 mm cells: grid / network | 0.25 mm cells: grid / network |
|---|---|---|
| Pressure at the nozzle, MPa, melt halfway through the runner (0.05 s) | 1.39 / 1.43 | 1.41 / 1.43 |
| just before the narrow end (0.09 s) | 2.62 / 2.67 | 2.66 / 2.67 |
| plate filling (0.15 s) | 5.94 / 5.48 | 5.92 / 5.66 |
| plate nearly full (0.29 s) | 9.87 / 9.23 | 9.90 / 9.60 |
| Plate full after, s | 0.297 / 0.298 | 0.297 / 0.299 |
| Way to the plate frozen after, s | 7.99 / 7.70 | 8.39 / 7.80 |
| Mass of the plate, g | 1.6518 / 1.6518 | 1.6495 / 1.6495 |

In the runner the two agree within 2 %. Behind its narrow end the network is 0.3 MPa lower: the melt needs that to squeeze into the narrow end and to spread in the plate, and the network leaves such places out. With several sharp changes of the section the difference adds up.

There is **no comparison with a measured runner** yet, and the uneven filling of moulds with 8 or more cavities on a branched runner is not modelled.
