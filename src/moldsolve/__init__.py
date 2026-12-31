"""MoldSolve: injection moulding in three dimensions. Filling, packing and cooling, mould temperature, warpage and residual stress.

SI units, temperatures in K, float64 everywhere. `moldsolve.case.run` runs a whole case from a YAML file.
"""
import jax

jax.config.update("jax_enable_x64", True)
