"""2D scalar C ABI. Hardware validation is explicitly opt-in."""

import ctypes as ct
import sys
import threading
from time import perf_counter

import numpy as np

from ..common.callback import NativeCallback
from ..common.grid2d import profile_layout
from ..common.runtime import _library


class Config(ct.Structure):
    _fields_ = [
        (k, ct.c_int32)
        for k in (
            "ny",
            "pitch",
            "ly",
            "lx",
            "shots",
            "nt",
            "ns",
            "nr",
            "device",
            "save",
            "checkpoint",
            "receiver_stride",
            "radius",
            "sample_steps",
            "fwd_lo_y",
            "fwd_hi_y",
            "fwd_lo_x",
            "fwd_hi_x",
            "off_ax",
            "profiles_len",
        )
    ]
    _fields_ += [(k, ct.c_float) for k in ("dy", "dx")]


class Stats(ct.Structure):
    _fields_ = [("compute", ct.c_double), ("bytes", ct.c_uint64)]


_LOCK = threading.Lock()


def functions():
    with _LOCK:
        lib = _library()
        if not getattr(lib, "_s2_configured", False):
            version = getattr(lib, "aw_s2_checkpoint_abi", None)
            if version is None:
                raise RuntimeError("Rebuild Ascend C: 2D checkpoint ABI is missing")
            version.argtypes, version.restype = [], ct.c_int
            if version() != 1:
                raise RuntimeError("Rebuild Ascend C: incompatible 2D checkpoint ABI")
            lib.aw_s2_forward.argtypes = (
                [ct.c_void_p] * 11
                + [ct.c_size_t]
                + [ct.c_void_p] * 2
                + [ct.c_void_p, ct.c_int32, ct.c_void_p, ct.c_void_p]
            )
            lib.aw_s2_forward.restype = ct.c_int
            lib.aw_s2_backward.argtypes = [ct.c_void_p] * 6 + [ct.c_size_t]
            lib.aw_s2_backward.restype = ct.c_int
            lib.aw_s2_free.argtypes = [ct.c_void_p]
            lib.aw_s2_free.restype = None
            lib._s2_configured = True
        return lib


class Context:
    def __init__(self, pointer, p):
        self.pointer, self.p = pointer, p

    def close(self):
        if getattr(self, "pointer", None):
            functions().aw_s2_free(self.pointer)
            self.pointer = None

    def __del__(self):
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass

    def backward(self, gradient):
        if not self.pointer:
            raise RuntimeError("closed scalar2d context")
        p = self.p
        v = np.empty((p.waves.shape[0], *p.grid.padded), np.float32)
        q = np.empty_like(p.waves)
        g = np.ascontiguousarray(gradient, dtype=np.float32)
        stats, error = Stats(), ct.create_string_buffer(2048)
        started = perf_counter()
        status = functions().aw_s2_backward(
            self.pointer,
            g.ctypes.data,
            v.ctypes.data,
            q.ctypes.data,
            ct.byref(stats),
            error,
            len(error),
        )
        native_seconds = perf_counter() - started
        if status:
            raise RuntimeError(error.value.decode(errors="replace"))
        folded_at = perf_counter()
        folded = p.grid.fold(v.sum(axis=0))
        self.last_backward_compute_seconds = stats.compute
        self.last_backward_timings = {
            "native_call_seconds": native_seconds,
            "host_gradient_fold_seconds": perf_counter() - folded_at,
            "native_device_peak_bytes": stats.bytes,
        }
        return folded, q


def _bounds(grid, radius):
    bounds = []
    for axis, length in enumerate(grid.logical):
        lo = min(grid.widths[2 * axis] + 2 * radius, length - radius)
        hi = max(lo, length - grid.widths[2 * axis + 1] - 2 * radius)
        bounds.append((lo, hi))
    return bounds


def _pack_profiles(p):
    """Pack y profiles and the x section. x values sit 8 floats in from the pad."""
    radius = p.accuracy // 2
    ny, pitch = p.grid.padded
    ly, lx = p.grid.logical
    off_ax, total = profile_layout(ny, pitch)
    buf = np.zeros(total, dtype=np.float32)
    py, px = p.profiles_1d
    for channel in range(3):
        buf[channel * ny : channel * ny + ly] = py[channel]
    pad_x = pitch + 16
    for channel in range(3):
        start = off_ax + channel * pad_x + 8
        buf[start : start + lx] = px[channel]
    x_idx = np.arange(pitch)
    phys = ((x_idx >= radius) & (x_idx < lx - radius)).astype(np.float32)
    off_phys = off_ax + 3 * pad_x + 8
    buf[off_phys : off_phys + pitch] = phys
    return buf, _bounds(p.grid, radius), off_ax


def forward(p, requires_grad):
    shots, ns, nt = p.waves.shape
    ny, pitch = p.grid.padded
    ly, lx = p.grid.logical
    nr = p.receivers.shape[1]
    if max(ny, pitch, shots, ns, nr, nt) >= 2**31:
        raise ValueError("native dimensions exceed int32")
    nout = (nt - 1) // p.receiver_stride + 1
    profiles, bounds, off_ax = _pack_profiles(p)
    cfg = Config(
        ny,
        pitch,
        ly,
        lx,
        shots,
        nt,
        ns,
        nr,
        p.device,
        int(requires_grad),
        p.checkpoint_interval,
        p.receiver_stride,
        p.accuracy // 2,
        p.sample_steps,
        bounds[0][0],
        bounds[0][1],
        bounds[1][0],
        bounds[1][1],
        off_ax,
        len(profiles),
        *p.spacing,
    )
    out = np.empty((shots, ((nout * nr + 15) // 16) * 16), np.float32)
    u = np.empty((shots, ny, pitch), np.float32)
    stats, error, pointer = Stats(), ct.create_string_buffer(2048), ct.c_void_p()
    callback = NativeCallback(p.callback, (shots, *p.grid.padded))
    coefficients = np.ascontiguousarray(p.coefficients, dtype=np.float32)
    lib = functions()
    started = perf_counter()
    status = lib.aw_s2_forward(
        ct.byref(cfg),
        coefficients.ctypes.data,
        profiles.ctypes.data,
        p.waves.ctypes.data,
        p.sources.ctypes.data,
        p.receivers.ctypes.data,
        out.ctypes.data,
        u.ctypes.data,
        ct.byref(stats),
        ct.byref(pointer),
        error,
        len(error),
        p.initial_state.ctypes.data if p.initial_state is not None else None,
        p.final_state.ctypes.data if p.final_state is not None else None,
        *callback.args,
    )
    p.timings["native_call_seconds"] = perf_counter() - started
    callback.raise_if_failed()
    if status:
        raise RuntimeError(error.value.decode(errors="replace"))
    return (
        out[:, : nout * nr].reshape(shots, nout, nr).copy(),
        u,
        stats.compute,
        stats.bytes,
        0,
        (Context(pointer, p) if pointer.value else None),
    )
