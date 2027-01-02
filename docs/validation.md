# Comparison with published experiments

Seven experiments from the literature. The material data come from the papers, the measured points were read from their figures (`data/literature/`, with reading errors) or, for polyethylene, come with the authors' files. **No parameter was fitted to these measurements, but none of the comparisons was blind**: the measured values were known, and some inputs are not used as printed. Each section says which. All numbers here are from the version after 0.2.0. The result files are next to the scripts in `validation/`; the `git_commit` in them belongs to the development repository, which is not public. Computing times are for 8 cores of a Ryzen 7 8700G.

| Experiment | Compared | Result |
|---|---|---|
| [Polystyrene plate](#1-polystyrene-plate) | cavity pressure, residual stress | pressure 2.1 and 0.7 MPa rms at peaks of 47 and 43 MPa; largest compression 1.6 times the measured one |
| [ABS strip](#2-abs-strip) | cavity pressure, residual stress, milled curvature | pressure 1.7 and 2.8 MPa rms at peaks of 44 to 47 MPa; largest compression 0.9 times the measured one, tension in the middle 2.1 times |
| [Shrinkage of a polystyrene plate](#3-shrinkage-of-a-polystyrene-plate) | shrinkage in 11 conditions | 0.065 and 0.07 percentage points rms (measured 0.27 to 0.68 %, error of the measurement up to 0.05); from the lowest to the highest packing pressure it falls by 0.37 along and 0.45 across the flow, measured 0.37 and 0.41 |
| [Polyethylene plate](#4-polyethylene-plate) | cavity pressure, with crystallisation | 4 to 5 MPa rms at peaks of 57 and 59 MPa; the pressure falls to half within 0.3 s of the measured time |
| [Glass fibres in a disk](#5-orientation-of-glass-fibres-in-a-disk) | fibre orientation | 0.09 to 0.15 rms along the flow, where two measured disks differ by 0.05 to 0.11 |
| [Polycarbonate plate](#6-polycarbonate-plate) | cavity pressure, residual stress | pressure 6 MPa rms at a peak above 40 MPa: it falls half a second too early; largest compression 1.1 times the measured one, tension in the middle 2.2 times |
| [Polycarbonate disc without a mould](#7-polycarbonate-disc-without-a-mould) | residual stress | 1.5 and 2.0 MPa rms from two ways of measuring that differ by 1.5 MPa |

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
| **both changes** | **2.1** | **0.7** | **−4.1** |
| without relaxation below the transition | 2.1 | 0.8 | −5.9 |
| viscosity coefficient at its limits | 4.3 / 2.7 | 2.5 / 1.9 | −3.9 / −4.2 |
| mould as printed | 7.0 | 2.3 | −4.8 |
| viscosity as printed | 8.3 | 4.8 | −4.5 |
| both as printed | 11.0 | 5.7 | −5.0 |

After the gate has frozen, the remaining pressure depends on the elasticity of the mould: a rigid mould gives 0 instead of 9.4 MPa at 26 s (measured 10.8). With 16, 24 or 32 cells over the half thickness the errors are the same within 0.1 MPa.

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
| **50 cells** | **1.7** | **2.8** | **−7.1 / −6.7** | **3.6** |
| 30 cells | 1.8 | 2.8 | −7.2 / −6.8 | 3.5 |
| without relaxation below the transition | 1.7 | 2.8 | −11.0 / −10.3 | 5.4 |
| mould as printed | 4.9 | 4.7 | −8.5 / −8.1 | 3.5 |
| one-dimensional model (strip held until ejection), pressure of the 50-cell run | | | −7.8 / −7.5 | 3.8 |
| one-dimensional model (strip held until ejection), measured pressure | | | −7.7 / −7.5 | 2.9 |

Most of the error at P3 comes from a single point at 1.2 s, where the pressure rises by 10 MPa in a few hundredths of a second; without it the errors are 1.5 and 1.1 MPa. (The errors of the authors' curves are given without that point.) The measurements again favour the softer mould, but here the authors' own curve lies closer to the printed compliance, so the reading remains open.

The curvature of the milled bars, which is the raw measurement behind the stress, is 0.9 to 2.3 times the measured one (where that exceeds 0.3 1/m), 1.7 times in the median; without relaxation below the transition 1.4 to 3.4 times. The bow of the whole strip is 0.09 1/m, measured 0.12 to 0.19 1/m: a small difference of large numbers.

## 3. Shrinkage of a polystyrene plate

Jansen, van Dijk, Husselman, *Polym. Eng. Sci.* **38**, 838 (1998), [10.1002/pen.10249](https://doi.org/10.1002/pen.10249) ([open copy](https://ris.utwente.nl/ws/files/6399822/Jansen98effect.pdf)): 300 × 120 × 2.4 mm, film gate, PS 678E, measured two days after moulding. The material file is that of section 1, from another laboratory, unchanged. `python validation/ps_shrinkage/run.py --vary packing_MPa --value 70`, about 20 seconds.

![Shrinkage](figures/ps_shrinkage.png)

**Not given in the paper**: the thickness of the gate (1.2 mm assumed), the elasticity of the mould (1.2e-12 m/Pa, that of the ABS mould), the pressure lost before the cavity (none assumed), the friction between plate and mould.

Once the pressure is gone, the plate contracts in the mould, as far as friction lets it. The coefficient is that of another polystyrene on mould steel, measured by Rodrigues, Correia and Pontes ([10.3390/jmmp10020045](https://doi.org/10.3390/jmmp10020045)): 0.24 to 0.50 in eight tests, mean 0.33. It was taken from there, not adjusted to this experiment. The mechanism itself was added after the comparison of version 0.2.0 had shown too little shrinkage at low packing pressure; that version held the plate in place until ejection, which is the usual assumption.

| Packing (MPa) | Measured, along / across (%) | Calculated, along / across (%) | If the mould held the plate (%) | Calculated, rigid mould (%) |
|---|---|---|---|---|
| 5.8 | 0.65 / 0.68 | 0.593 / 0.684 | 0.486 / 0.487 | 0.568 / 0.659 |
| 35 | 0.57 / 0.65 | 0.505 / 0.542 | 0.449 / 0.454 | 0.501 / 0.541 |
| 58.3 | 0.31 / 0.31 | 0.323 / 0.332 | 0.323 / 0.332 | 0.436 / 0.451 |
| 70 | 0.28 / 0.27 | 0.224 / 0.233 | 0.224 / 0.233 | 0.401 / 0.412 |

- **All eleven conditions**: 0.065 percentage points rms along the flow and 0.070 across it. The authors give up to 0.05 as the error of the measurement. The largest differences are −0.14 (20 mm/s, along) and −0.10 (mould at 35 °C, across).
- The plate shrinks more across the flow than along it, as measured: the way to the free edge is shorter, so friction holds less, and the gate holds one end. Molecular orientation, the usual explanation, is not in the model.
- With a hotter mould and a hotter melt the shrinkage falls, as measured, but less. With the plate held in the mould it did not react at all.
- A coefficient of 0.24 or 0.5 changes the result by up to 0.02 at 5.8 MPa and by 0.01 or less above. A film gate of 2.4 mm changes it by 0.01 or less. The elasticity of the mould matters most, at high pressure.
- On average the calculated values are 0.045 (along) and 0.05 (across) too low. The same paper measured how much the plates go on shrinking between 20 minutes and two days: 0.05 along and 0.035 across. The program gives less than 0.001 for it, because it has the relaxation of stress but not the slow change of volume of a young glass ([Method](method.md#solidification)). Without relaxation below the transition the error is 0.052 and 0.057, because the tension in the held plate does not fade and the plate contracts more when it is let go; that is no reason to leave the relaxation out.
- An independent one-dimensional calculation of a plate that slides without friction agrees within 5 % with the three-dimensional one (`tests/test_glass3d.py`).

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

## 6. Polycarbonate plate

Douven, [PhD thesis, TU Eindhoven 1991](https://doi.org/10.6100/IR355198), case 2 of chapter 6: the mould of section 1 with polycarbonate, Makrolon CD 2000, melt 573 K, walls 323 K. Viscosity and relaxation were measured on this grade; the p-v-T data are those of another one, as in the thesis. Input: the pressure measured at the entrance. Opening of the mould: that of section 1, unchanged. `python validation/ps_plate/run.py --material pc --nz 24 --mould 2`, about 5 seconds. The figure shows this plate and the disc of section 7.

![Polycarbonate](figures/pc_quench.png)

| Run | P3, rms (MPa) | P4, rms (MPa) | Smallest stress (MPa) | Core (MPa) |
|---|---|---|---|---|
| measured | | | −6.0 | 2.1 |
| calculated by the author | | | −14.4 | 6.7 |
| **24 cells** | **6.2** | **6.0** | **−6.9** | **4.6** |
| 32 cells | 6.2 | 6.0 | −6.9 | 4.6 |
| without relaxation below the transition | 6.2 | 6.0 | −8.2 | 7.3 |
| rigid mould | 7.7 | 8.5 | −8.9 | 5.1 |

The pressure falls about half a second too early. The p-v-T data are the likely reason: their plastic becomes solid at 150 °C, and the relaxation measured on this grade belongs to one that does so at 139 °C. This was not corrected.

## 7. Polycarbonate disc without a mould

Wimberger-Friedl, [PhD thesis, TU Eindhoven 1991](https://doi.org/10.6100/IR364279), chapter 3.2: the same grade, a disc 2 mm thick, from 160 °C into water of 23 °C. No pressure, no flow, no mould and no friction: only the conduction of heat and the glass decide. The stress was measured in two ways on samples of the same age: by milling layers off, and on sections by birefringence. `python validation/pc_quench/run.py`, 10 seconds; calculated with the one-dimensional program, because the 3-D solver always has a mould.

| | Middle (MPa) | Surface (MPa) | rms from the sections (MPa) | rms from the milling (MPa) |
|---|---|---|---|---|
| measured on sections | 5.0 | −8.0 | | |
| measured by milling | 2.6 | −12.4 | | |
| calculated by the author, elastic | 7.7 | −13.9 | | |
| **heat transfer to the water 20 000 W/m²K** | **4.5** | **−12.2** | **2.0** | **1.5** |
| 5 000 W/m²K | 4.2 | −10.3 | 1.3 | 1.3 |
| 2 000 W/m²K | 3.7 | −8.1 | 0.9 | 1.7 |
| without relaxation below the transition | 6.8 | −18.3 | 5.2 | 4.7 |

The heat transfer was not measured; the author found that the temperature inside follows a wall that is as cold as the water. The result lies between the two methods in the middle, and its error is as large as their difference.

## Residual stress: what is right and what is not

Four experiments with three plastics, one law for the cold glass. Nothing was fitted to the stress.

| | Largest compression, calculated / measured | Middle, calculated / measured |
|---|---|---|
| ABS strip (milled) | 0.9 | 2.1 |
| Polycarbonate plate (milled) | 1.1 | 2.2 |
| Polystyrene plate (milled) | 1.6 | 2.5 |
| Polycarbonate disc (sections / milled) | 1.4 / 1.0 | 0.9 / 1.7 |

**What made the difference.** Up to version 0.2.0 the glass was elastic once it was cold, and the compression came out 1.3 to 2.4 times too large. Real glass relaxes while it is young. Struik measured at which temperatures how fast, decades before and for other purposes (`docs/method.md`).

**What remains.** In all three moulded plates the tension in the middle is 2.1 to 2.5 times what milling shows. On the disc, where both methods were used, milling showed half of what the sections showed, so part of this may be the method; that has not been shown for the plates. In the polystyrene plate the compression is too large as well.

**What it is not.** A separate one-dimensional model (`validation/ps_plate/stress_cause.py`, `validation/abs_strip/check_1d.py`) gives the same stress as the 3-D solver, also with the *measured* cavity pressure as its input, and follows the curve of the authors under their assumptions. So neither the solver nor the pressure is the cause. Compared with the curvature of the milled bars instead of the stress the picture is the same, so it is not the polynomial between them either. Storage for an hour or twelve days instead of one day changes the stress by 2 %.

Jansen et al. ([1999](https://doi.org/10.1002/pen.11596)) removed the material with an excimer laser to avoid relaxation during the measurement and report agreement with the same kind of theory. (Only the abstract of that paper and a [review](https://repository.tudelft.nl/file/File_509f406f-2bd6-44fe-b558-fa513e748e15) were available.)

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
