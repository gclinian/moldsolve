"""Runs Warp kernels on a GPU or on all cores of a CPU, and replays recorded sequences of them cheaply.

Warp runs a CPU kernel on one core. Here long loops are cut into pieces for several threads, so every kernel takes the number of its first item as
its first argument `o` and starts with i = o + wp.tid(). Kernels only write to item i (or to block i), never to shared places.
A recorded sequence is a list of entry points of compiled kernels with their arguments; a small Numba function calls them, without Python in between.
"""
from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from typing import Any

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING         # no list of devices and modules on standard output
CHUNK = 1500            # fewest items worth a thread of their own


@wp.kernel(enable_backward=False)
def _copy(o: int, a: wp.array(dtype=Any), b: wp.array(dtype=Any)):
    i = o + wp.tid()
    b[i] = a[i]


def _pack(params):
    """The arguments of a kernel as one C structure, the way Warp's own launch hands them over."""
    kind = type("Arguments", (ctypes.Structure,), {"_fields_": [(f"a{i}", type(p)) for i, p in enumerate(params)]})
    a = kind()
    for i, p in enumerate(params):
        setattr(a, f"a{i}", p)
    return a


_player = None


def _make_player():
    """play(first, f, a, b): for every step k, call f(a, b) for the pieces first[k] .. first[k + 1], in parallel. None without Numba."""
    global _player
    if _player is None:
        try:
            import numba as nb
            from llvmlite import ir
            from numba.extending import intrinsic
        except ImportError:
            _player = False
            return None

        @intrinsic
        def call(typingctx, f, a, b):
            def codegen(context, builder, sig, args):
                ptr = ir.IntType(8).as_pointer()
                fn = builder.inttoptr(args[0], ir.FunctionType(ir.VoidType(), [ptr, ptr]).as_pointer())
                builder.call(fn, [builder.inttoptr(x, ptr) for x in args[1:]])
                return context.get_dummy_value()
            return nb.types.void(nb.types.int64, nb.types.int64, nb.types.int64), codegen

        @nb.njit(parallel=True, nogil=True, cache=False)
        def play(first, f, a, b):
            for k in range(len(first) - 1):
                lo, hi = first[k], first[k + 1]
                if hi - lo == 1:
                    call(f[lo], a[lo], b[lo])
                else:
                    for i in nb.prange(lo, hi):
                        call(f[i], a[i], b[i])
        _player = play
    return _player or None


def _init():
    """wp.init(). Its compiled part writes to standard error that there is no CUDA driver; on a computer without a GPU that is no news. All else that it says is passed on."""
    try:
        keep = os.dup(2)
    except OSError:                                 # no standard error
        return wp.init()
    with tempfile.TemporaryFile() as f:
        os.dup2(f.fileno(), 2)
        try:
            wp.init()
        finally:
            os.dup2(keep, 2)
            os.close(keep)
            f.seek(0)
            for line in f.read().decode(errors="replace").splitlines():
                if "Could not find or load the NVIDIA CUDA driver" not in line:
                    print(line, file=sys.stderr)


class Device:
    """Where the kernels run. threads: on a CPU; by default what OMP_NUM_THREADS says, or one per physical core. Several runs at once must share the cores among them: with more threads
    than cores they wait for each other and take many times as long."""

    def __init__(self, name: str | None = None, threads: int | None = None):
        _init()
        self.device = wp.get_device(name) if name else wp.get_preferred_device()
        self.cuda = self.device.is_cuda
        self.tape = None
        self.threads = 1
        if not self.cuda:
            cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
            self.play = _make_player()
            if self.play:
                import numba as nb
                threads = threads or int(os.environ.get("OMP_NUM_THREADS", "0").split(",")[0] or 0)
                self.threads = max(1, min(threads or min(cores, max(1, (os.cpu_count() or 2) // 2)), nb.config.NUMBA_NUM_THREADS))       # one per physical core
                nb.set_num_threads(self.threads)

    @property
    def name(self) -> str:
        """For people: the GPU, or the processor with the number of threads."""
        if self.cuda:
            return self.device.name
        try:
            with open("/proc/cpuinfo") as f:
                model = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
        except (OSError, StopIteration):
            import platform
            model = platform.processor() or platform.machine()
        return f"{model}, {self.threads} threads"

    def zeros(self, n, dtype=wp.float64):
        return wp.zeros(n, dtype=dtype, device=self.device)

    def array(self, a, dtype):
        return wp.array(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def _pieces(self, n, each=1):
        k = min(self.threads, n, max(1, n * each // CHUNK))
        return [(n * i // k, n * (i + 1) // k) for i in range(k)]

    def run(self, kernel, n, args, outputs=(), each=1):
        """Launch `kernel` for items 0..n-1. The first argument, the offset, is added here. each: number of cells that one item goes through."""
        if self.cuda:
            wp.launch(kernel, n, [0, *args], list(outputs), device=self.device)
            return
        commands = [wp.launch(kernel, b - a, [a, *args], list(outputs), device=self.device, record_cmd=True) for a, b in self._pieces(n, each) if b > a]
        if self.tape is not None:
            self.tape.append(commands)
        else:
            for c in commands:
                c.launch()

    def blocks(self, kernel, n, size, args, outputs=()):
        """Launch a kernel that goes through the cells 0..n-1 in blocks of `size`; n and `size` are its second and third argument."""
        self.run(kernel, -(-n // size), [n, size, *args], outputs, each=size)

    @property
    def block(self):
        """Cells per block for sums: a few for a GPU, on a CPU enough to make the additions of their results negligible."""
        return 64 if self.cuda else 512

    def program(self, f):
        """Record the kernels that f() launches; returns a function that runs them again. Arguments that change must live in arrays."""
        if self.cuda:
            with wp.ScopedCapture(device=self.device) as c:
                f()

            def replay(_keep=f):                # a graph knows addresses only: f holds on to the arrays behind them
                wp.capture_launch(c.graph)
            return replay
        if self.tape is not None:
            raise RuntimeError("programs cannot be nested")
        self.tape = tape = []
        try:
            f()
        finally:
            self.tape = None
        tape = [c for c in tape if c]
        if not self.play or not tape:
            def slow():
                for commands in tape:
                    for c in commands:
                        c.launch()
            return slow
        first = np.cumsum([0] + [len(c) for c in tape])
        flat = [c for commands in tape for c in commands]
        packed = [_pack(c.params[1:]) for c in flat]
        entry = np.array([ctypes.cast(c.hooks.forward, ctypes.c_void_p).value for c in flat], np.int64)
        bounds = np.array([ctypes.addressof(c.params[0]) for c in flat], np.int64)
        params = np.array([ctypes.addressof(a) for a in packed], np.int64)
        play = self.play

        def fast(_keep=(flat, packed)):         # they own the memory that the addresses point to
            play(first, entry, bounds, params)
        return fast

    def copy(self, to, source):
        """Copy an array, also inside a program."""
        if self.cuda:
            wp.copy(to, source)
        else:
            self.run(_copy, len(source), [source], [to])

    def sync(self):
        if self.cuda:
            wp.synchronize_device(self.device)
