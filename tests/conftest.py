"""The packing tests run with both solvers: the one in Warp that `moldsolve` uses, and the older one in JAX that serves as a reference."""
import os
from functools import partial

import pytest


@pytest.fixture(scope="session")
def device():
    """MOLDSOLVE_TEST_DEVICE=cuda:0 runs the same tests on a GPU."""
    from moldsolve.core.device import Device
    return Device(os.environ.get("MOLDSOLVE_TEST_DEVICE", "cpu"), threads=2)


@pytest.fixture(params=["warp", "jax"])
def solver(request):
    return request.param


@pytest.fixture
def pack(solver, request):
    if solver == "jax":
        from moldsolve.reference.pack3d import pack
        return pack
    from moldsolve.core.pack import pack
    return partial(pack, device=request.getfixturevalue("device"))
