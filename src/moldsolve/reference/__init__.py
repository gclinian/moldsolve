"""The older solvers in JAX. They share the equations but hardly any code with moldsolve.core, and the tests hold the two against each other.
Nothing that `python -m moldsolve` runs needs them. Requires `pip install moldsolve[reference]`.
"""
import jax

jax.config.update("jax_enable_x64", True)
