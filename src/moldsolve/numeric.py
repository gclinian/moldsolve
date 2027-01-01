"""Formulas that both the solvers (numpy) and the reference solvers (JAX) use."""
import sys

import numpy as np


def numpy_for(*a):
    """jax.numpy if one of the arguments is a JAX array, else numpy."""
    jax = sys.modules.get("jax")
    return jax.numpy if jax and any(isinstance(x, jax.Array) for x in a) else np


def sigmoid(x):
    xp = numpy_for(x)
    return xp.exp(-xp.logaddexp(0.0, -x))
