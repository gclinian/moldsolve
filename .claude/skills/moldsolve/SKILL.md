---
name: moldsolve
description: Simulate injection moulding of a plastic part from an STL or STEP file with MoldSolve - filling, short shots, weld lines, injection pressure, clamp force, packing, cooling time, sink marks, shrinkage, warpage, residual stress, mould temperature with cooling channels. Use when the user asks about moulding a part, wants to compare gate positions or process settings, or has a MoldSolve case file or result.
---

Work with the command `moldsolve` (in this repository: `.venv/bin/moldsolve`; if it is missing, `python -m venv .venv && .venv/bin/pip install -e .`).

1. Read the output of `moldsolve guide`. It has the steps, the case file, how to read the results, and their limits.
2. Follow its order: `inspect`, `new`, `check`, `run` with few cells, `query` and `picture`, then a finer grid and `compare`. Use `--json`.
3. Ask the user for what an STL file cannot tell: material, temperatures, filling time, packing, time of ejection, place of the gate. Do not invent them. If the user wants a first guess, use the settings in `moldsolve materials` and say that they are assumed.
4. Report with the numbers also the `remarks` of the run, what you assumed, and that warpage has not been validated against measurements. Give the path of the `.html` page.
