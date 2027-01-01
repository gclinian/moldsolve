# For AI agents

MoldSolve simulates injection moulding in 3-D: filling, packing and cooling, mould temperature, warpage, residual stress.

## Using it

```bash
python -m venv .venv && .venv/bin/pip install -e .      # Python 3.12 or later; once
.venv/bin/moldsolve guide                               # read this first: the steps, what to ask the user, what the results are worth
```

Every command (`inspect`, `new`, `check`, `run`, `study`, `optimise`, `query`, `picture`, `compare`, `materials`, `schema`) takes `--json`; then standard output is one JSON object. Exit codes: 0 done, 2 wrong input, 3 the calculation failed. The same commands are tools over MCP: `pip install -e ".[mcp]"`, then `moldsolve mcp`.

Three rules:

1. **Never invent an input** (material data, temperatures, pressures, heat transfer, place of the gate). Ask the user, or cite a source. Say what you assumed.
2. **Pass on `remarks`**, and check a result on a finer grid before you rely on it.
3. **Do not claim more accuracy than `docs/validation.md` shows.** Warpage has never been compared with a measurement.

## Changing it

- `src/moldsolve/core/`: the solvers, kernels in NVIDIA Warp. `case.py`: one run from a case file. `schema.py`: what a case file may contain, in one place; new entries and new results go there, and the tests check that they are explained. `cli.py`, `survey.py`, `query.py`, `picture.py`, `study.py`, `server.py`: the commands. `reference/`: older solvers in JAX, only for the tests.
- `site/`: the web page (GitHub Pages). Its films, pictures and numbers come from a run of `examples/fan` and are made beforehand: `site/make_data.py` packs the run, `make_media.mjs` and `make_media.py` draw it (`scenes.js` is the script of the films, `viewer.js` the drawing). The page only plays them. Do not type numbers into it by hand.
- `docs/method.md` has the equations and what is not modelled.
- Tests: `pip install -e ".[reference,dev]"`, then `python -m pytest`. All of them take some minutes; `tests/test_cli.py` and `tests/test_shape.py` take seconds. Do not loosen a limit to make a test pass.
- A kernel is a closure over its data types. Do not write `from __future__ import annotations` in a module with such kernels: Warp reads the annotations.
- Read `CONTRIBUTING.md` before you add material values or a comparison with measurements: every value needs a source.
