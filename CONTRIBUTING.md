# Contributing

Bug reports with a small case file (STL and YAML) are the most useful contribution, together with measured data: a part, its process, its material data and what was measured on it.

- **Run the tests** with `python -m pytest`. On several cores, two or three processes (one per group of test files, with `OMP_NUM_THREADS` set so that they share the cores) save a lot of time. `MOLDSOLVE_TEST_DEVICE=cuda:0` runs the core tests on a GPU.
- **Every material value needs a source** (paper or data sheet, table, page). Write `null` for what cannot be found; do not fill in typical values.
- **Do not tune parameters to a measurement** and then call it a prediction. If something was chosen after looking at the measurement, the validation page has to say so.
- **Do not loosen a test threshold** to make a change pass. Report the number instead.
- A new numerical method comes with a test against an exact solution or an independent calculation.
- Do not add papers (PDF) or files with licence restrictions. Values read from a published figure are fine, with the reading error.
- Code copied or adapted from elsewhere is listed in `THIRD_PARTY.md`, with its licence and copyright notice. It must be compatible with GPL-3.0-or-later.
