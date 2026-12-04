"""Forward observation at the start of a solver time step."""

import ctypes as ct
import operator

import numpy as np


class CallbackState:
    """Logical padded wavefields for one forward step.

    Arrays are borrowed for the duration of the callback. Use ``.copy()`` to
    retain a snapshot. Callbacks observe fields; modifying solver state is not
    a supported differentiation operation.
    """

    def __init__(self, step, nt, dt, wavefields, fd_pad, pml_width):
        self.step, self.nt, self.dt = int(step), int(nt), float(dt)
        self._wavefields = wavefields
        self._fd_pad, self._pml_width = tuple(fd_pad), tuple(pml_width)

    @property
    def wavefield_names(self):
        return tuple(self._wavefields)

    def get_wavefield(self, name, view="inner"):
        if name not in self._wavefields:
            raise KeyError(
                f"unknown wavefield {name!r}; available: {list(self._wavefields)}"
            )
        a = self._wavefields[name]
        if view == "full":
            return a
        if view not in ("inner", "pml"):
            raise ValueError("view must be 'inner', 'pml' or 'full'")
        pad = self._fd_pad
        if view == "inner":
            pad = tuple(f + w for f, w in zip(pad, self._pml_width, strict=True))
        pairs = tuple(zip(pad[::2], pad[1::2], strict=True))
        slices = tuple(
            slice(lo, n - hi)
            for (lo, hi), n in zip(pairs, a.shape[-len(pairs) :], strict=True)
        )
        return a[(..., *slices)]


def validate_callback(fn, frequency):
    if isinstance(frequency, (bool, np.bool_)):
        raise ValueError("callback_frequency must be a positive integer")
    try:
        frequency = operator.index(frequency)
    except TypeError as exc:
        raise ValueError("callback_frequency must be a positive integer") from exc
    if not 1 <= frequency < 2**31:
        raise ValueError("callback_frequency must be a positive int32 integer")
    if fn is not None and not callable(fn):
        raise TypeError("forward_callback must be callable")
    return int(frequency)


class ForwardCallback:
    def __init__(self, fn, frequency, nt, dt, names, indices, logical, radius, widths):
        self.fn, self.frequency, self.nt, self.dt = fn, frequency, nt, dt
        self.names, self.indices = tuple(names), tuple(indices)
        self.logical = tuple(logical)
        self.fd_pad, self.widths = (radius,) * (2 * len(logical)), tuple(widths)

    def __call__(self, step, fields):
        if step % self.frequency:
            return
        self.emit(step, [fields[i] for i in self.indices])

    def emit(self, step, fields):
        region = (slice(None), *(slice(0, n) for n in self.logical))
        wavefields = {
            name: a[region] for name, a in zip(self.names, fields, strict=True)
        }
        self.fn(
            CallbackState(step, self.nt, self.dt, wavefields, self.fd_pad, self.widths)
        )


class NativeCallback:
    """Keep the C trampoline and host fields alive; rethrow after C++ cleanup."""

    def __init__(self, callback, shape):
        self.error = None
        self.fields = self.buffer = None
        self.trampoline = None
        self.args = (None, 1, None, None)
        if callback is None:
            return
        self.buffer = np.empty((len(callback.names), *shape), np.float32)
        self.fields = list(self.buffer)

        def invoke(step):
            try:
                callback.emit(step, self.fields)
                return 0
            except BaseException as error:
                self.error = error
                return 1

        self.trampoline = ct.CFUNCTYPE(ct.c_int, ct.c_int)(invoke)
        self.args = (
            self.trampoline,
            callback.frequency,
            *(a.ctypes.data for a in self.fields),
        )

    def raise_if_failed(self):
        error, self.error = self.error, None
        # Break the CFUNCTYPE closure cycle after the synchronous C call returns.
        self.args = (None, 1, None, None)
        self.trampoline = self.fields = self.buffer = None
        if error is not None:
            raise error
