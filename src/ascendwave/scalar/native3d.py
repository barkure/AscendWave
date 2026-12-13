"""3D scalar C ABI. Hardware validation is explicitly opt-in."""

import ctypes as ct
import sys
import threading
from time import perf_counter

import numpy as np

from ..common.callback import NativeCallback
from ..common.runtime import _library


class Config(ct.Structure):
    _fields_ = [
        (k, ct.c_int32)
        for k in (
            "nz",
            "ny",
            "pitch",
            "lz",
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
            "fwd_lo_z",
            "fwd_hi_z",
            "fwd_lo_y",
            "fwd_hi_y",
            "fwd_lo_x",
            "fwd_hi_x",
            "bwd_lo_z",
            "bwd_hi_z",
            "bwd_lo_y",
            "bwd_hi_y",
            "bwd_lo_x",
            "bwd_hi_x",
            "off_ay",
            "off_ax",
            "profiles_len",
        )
    ]
    _fields_ += [(k, ct.c_float) for k in ("dz", "dy", "dx")]


class Stats(ct.Structure):
    _fields_ = [("compute", ct.c_double), ("bytes", ct.c_uint64)]


_LOCK = threading.Lock()


def functions():
    with _LOCK:
        lib = _library()
        if not getattr(lib, "_s3_configured", False):
            version = getattr(lib, "aw_s3_checkpoint_abi", None)
            if version is None:
                raise RuntimeError("Rebuild Ascend C: 3D checkpoint ABI is missing")
            version.argtypes, version.restype = [], ct.c_int
            if version() != 9:
                raise RuntimeError("Rebuild Ascend C: incompatible 3D checkpoint ABI")
            lib.aw_s3_forward.argtypes = (
                [ct.c_void_p] * 11
                + [ct.c_size_t]
                + [ct.c_void_p] * 2
                + [ct.c_void_p, ct.c_int32, ct.c_void_p, ct.c_void_p]
            )
            lib.aw_s3_forward.restype = ct.c_int
            lib.aw_s3_backward.argtypes = [ct.c_void_p] * 6 + [ct.c_size_t]
            lib.aw_s3_backward.restype = ct.c_int
            lib.aw_s3_free.argtypes = [ct.c_void_p]
            lib.aw_s3_free.restype = None
            lib._s3_configured = True
        return lib


class Context:
    def __init__(self, pointer, p):
        self.pointer, self.p = pointer, p

    def close(self):
        if getattr(self, "pointer", None):
            functions().aw_s3_free(self.pointer)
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
            raise RuntimeError("closed scalar3d context")
        p = self.p
        v = np.empty((p.waves.shape[0], *p.grid.padded), np.float32)
        q = np.empty_like(p.waves)
        g = np.ascontiguousarray(gradient, dtype=np.float32)
        stats, error = Stats(), ct.create_string_buffer(2048)
        started = perf_counter()
        status = functions().aw_s3_backward(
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


def _pack_profiles(p):
    """Pack 1D PML profiles and x-axis masks into a compact 32B-aligned buffer."""
    r = p.accuracy // 2
    nz, ny, pitch = p.grid.padded
    lz, ly, lx = p.grid.logical
    bounds = []
    for axis, length in enumerate(p.grid.logical):
        lo = min(p.grid.widths[2 * axis] + 2 * r, length - r)
        hi = max(lo, length - p.grid.widths[2 * axis + 1] - 2 * r)
        bwd_lo = min(lo + r, length - r)
        bwd_hi = max(bwd_lo, hi - r)
        bounds.append((lo, hi, bwd_lo, bwd_hi))

    off_ay = ((3 * nz + 7) // 8) * 8
    off_ax = off_ay + ((3 * ny + 7) // 8) * 8
    # x section: ax_pad, bx_pad, dbx_pad (each pitch + 16), physX, fwdPmlX, bwdPmlX (each pitch)
    pad_x = pitch + 16
    total = off_ax + 3 * pad_x + 3 * pitch
    buf = np.zeros(total, dtype=np.float32)

    pz, py, px = p.profiles_1d
    for c in range(3):
        buf[c * nz : c * nz + lz] = pz[c]
        buf[off_ay + c * ny : off_ay + c * ny + ly] = py[c]

    for c in range(3):
        buf[off_ax + c * pad_x + 8 : off_ax + c * pad_x + 8 + lx] = px[c]

    x_idx = np.arange(pitch)
    phys_x = ((x_idx >= r) & (x_idx < lx - r)).astype(np.float32)
    fwd_lo_x, fwd_hi_x, bwd_lo_x, bwd_hi_x = bounds[2]
    fwd_x = phys_x * ((x_idx < fwd_lo_x) | (x_idx >= fwd_hi_x))
    bwd_x = phys_x * ((x_idx < bwd_lo_x) | (x_idx >= bwd_hi_x))
    off_phys = off_ax + 3 * pad_x
    buf[off_phys : off_phys + pitch] = phys_x
    buf[off_phys + pitch : off_phys + 2 * pitch] = fwd_x
    buf[off_phys + 2 * pitch : off_phys + 3 * pitch] = bwd_x
    return buf, bounds, off_ay, off_ax


def forward(p, requires_grad):
    shots, ns, nt = p.waves.shape
    nz, ny, pitch = p.grid.padded
    lz, ly, lx = p.grid.logical
    nr = p.receivers.shape[1]
    if max(nz * ny, pitch, shots, ns, nr, nt) >= 2**31:
        raise ValueError("native dimensions exceed int32")
    nout = (nt - 1) // p.receiver_stride + 1
    profiles, bounds, off_ay, off_ax = _pack_profiles(p)
    cfg = Config(
        nz,
        ny,
        pitch,
        lz,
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
        bounds[2][0],
        bounds[2][1],
        bounds[0][2],
        bounds[0][3],
        bounds[1][2],
        bounds[1][3],
        bounds[2][2],
        bounds[2][3],
        off_ay,
        off_ax,
        len(profiles),
        *p.spacing,
    )
    out = np.empty((shots, ((nout * nr + 15) // 16) * 16), np.float32)
    u = np.empty((shots, nz, ny, pitch), np.float32)
    stats, error, pointer = Stats(), ct.create_string_buffer(2048), ct.c_void_p()
    callback = NativeCallback(p.callback, (shots, *p.grid.padded))
    coefficients = np.ascontiguousarray(p.coefficients, dtype=np.float32)
    lib = functions()
    started = perf_counter()
    status = lib.aw_s3_forward(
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
