"""3D Yee Maxwell C ABI."""

import ctypes as ct
import sys
import threading
from time import perf_counter

import numpy as np

from ..common.runtime import _library


class Config3D(ct.Structure):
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
            "sample_steps",
        )
    ] + [(k, ct.c_float) for k in ("dz", "dy", "dx", "db")]


class Stats3D(ct.Structure):
    _fields_ = [("compute", ct.c_double), ("bytes", ct.c_uint64)]


_LOCK = threading.Lock()


def functions():
    with _LOCK:
        lib = _library()
        if not getattr(lib, "_m3_configured", False):
            version = getattr(lib, "aw_m3_checkpoint_abi", None)
            if version is None:
                raise RuntimeError("Rebuild Ascend C: 3D Maxwell checkpoint ABI is missing")
            version.argtypes, version.restype = [], ct.c_int
            if version() != 1:
                raise RuntimeError("Rebuild Ascend C: incompatible 3D Maxwell checkpoint ABI")
            lib.aw_m3_forward.argtypes = [ct.c_void_p] * 8 + [ct.c_size_t] + [ct.c_void_p] * 2
            lib.aw_m3_forward.restype = ct.c_int
            lib.aw_m3_backward.argtypes = [ct.c_void_p] * 9 + [ct.c_size_t]
            lib.aw_m3_backward.restype = ct.c_int
            lib.aw_m3_free.argtypes = [ct.c_void_p]
            lib.aw_m3_free.restype = None
            lib._m3_configured = True
        return lib


class Context3D:
    def __init__(self, pointer, p):
        self.pointer, self.p = pointer, p

    def close(self):
        if getattr(self, "pointer", None):
            functions().aw_m3_free(self.pointer)
            self.pointer = None

    def __del__(self):
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass

    def backward(self, gradient, result_cls):
        if self.pointer is None:
            raise RuntimeError("Maxwell3DContext is already closed")
        p = self.p
        grid = p["grid"]
        grad = np.ascontiguousarray(gradient.transpose(0, 2, 1), dtype=np.float32)
        geps = np.empty(p["ca"].shape, dtype=np.float32)
        gsig = np.empty(p["ca"].shape, dtype=np.float32)
        gq = np.empty(p["q"].shape, dtype=np.float32)
        dca_deps = np.ascontiguousarray(p["dca_deps"], dtype=np.float32)
        dca_dsig = np.ascontiguousarray(p["dca_dsig"], dtype=np.float32)
        dcb_deps = np.ascontiguousarray(p["dcb_deps"], dtype=np.float32)
        dcb_dsig = np.ascontiguousarray(p["dcb_dsig"], dtype=np.float32)
        rc = functions().aw_m3_backward(
            self.pointer,
            grad.ctypes.data,
            dca_deps.ctypes.data,
            dca_dsig.ctypes.data,
            dcb_deps.ctypes.data,
            dcb_dsig.ctypes.data,
            geps.ctypes.data,
            gsig.ctypes.data,
            gq.ctypes.data,
            ct.c_size_t(grad.size),
        )
        if rc != 0:
            raise RuntimeError(f"aw_m3_backward failed with code {rc}")
        return result_cls(grid.fold(geps), grid.fold(gsig), gq)


def forward(p, device, checkpoint_interval, save_history, plan):
    grid = p["grid"]
    nz, ny, pitch = grid.padded
    lz, ly, lx = p["lz"], p["ly"], p["lx"]
    shots, ns, nt = p["q"].shape
    nr = p["rec"].shape[1]
    receiver_stride = p["receiver_stride"]
    sample_steps = (nt - 1) // receiver_stride + 1

    cfg = Config3D(
        nz=nz,
        ny=ny,
        pitch=pitch,
        lz=lz,
        ly=ly,
        lx=lx,
        shots=shots,
        nt=nt,
        ns=ns,
        nr=nr,
        device=device,
        save=1 if save_history else 0,
        checkpoint=checkpoint_interval,
        receiver_stride=receiver_stride,
        sample_steps=sample_steps,
        dz=float(p["dz"]),
        dy=float(p["dy"]),
        dx=float(p["dx"]),
        db=float(p["db"]),
    )
    ca = np.ascontiguousarray(p["ca"], dtype=np.float32)
    cb = np.ascontiguousarray(p["cb"], dtype=np.float32)
    q = np.ascontiguousarray(p["q"], dtype=np.float32)
    src = np.ascontiguousarray(p["src"], dtype=np.int32)
    rec = np.ascontiguousarray(p["rec"], dtype=np.int32)
    out = np.empty((shots, sample_steps, nr), dtype=np.float32)
    ez_final = np.empty((shots, nz, ny, pitch), dtype=np.float32)
    ctx_ptr = ct.c_void_p()
    stats = Stats3D()

    t0 = perf_counter()
    rc = functions().aw_m3_forward(
        ct.byref(cfg),
        ca.ctypes.data,
        cb.ctypes.data,
        src.ctypes.data,
        rec.ctypes.data,
        q.ctypes.data,
        out.ctypes.data,
        ez_final.ctypes.data,
        ct.c_size_t(out.size),
        ct.byref(ctx_ptr),
        ct.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"aw_m3_forward failed with code {rc}")
    wall = perf_counter() - t0
    ctx = Context3D(ctx_ptr.value, p) if save_history and ctx_ptr.value else None
    return (
        out.transpose(0, 2, 1).copy(),
        grid.crop(ez_final),
        np.arange(0, nt, receiver_stride) * float(p["dt"]),
        "ascendc",
        save_history,
        stats.compute if stats.compute > 0 else wall,
        int(stats.bytes),
        0,
        ctx,
        plan,
    )
