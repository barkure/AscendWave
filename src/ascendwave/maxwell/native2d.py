"""2D TMz Maxwell C ABI."""

import ctypes as ct
import sys
import threading
from time import perf_counter

import numpy as np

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
            "sample_steps",
            "profiles_len",
        )
    ] + [(k, ct.c_float) for k in ("dy", "dx", "db")]


class Stats(ct.Structure):
    _fields_ = [("compute", ct.c_double), ("bytes", ct.c_uint64)]


_LOCK = threading.Lock()


def functions():
    with _LOCK:
        lib = _library()
        if not getattr(lib, "_m2_configured", False):
            version = getattr(lib, "aw_m2_checkpoint_abi", None)
            if version is None:
                raise RuntimeError("Rebuild Ascend C: 2D Maxwell checkpoint ABI is missing")
            version.argtypes, version.restype = [], ct.c_int
            if version() != 1:
                raise RuntimeError("Rebuild Ascend C: incompatible 2D Maxwell checkpoint ABI")
            lib.aw_m2_forward.argtypes = (
                [ct.c_void_p] * 9
                + [ct.c_size_t]
                + [ct.c_void_p] * 2
            )
            lib.aw_m2_forward.restype = ct.c_int
            lib.aw_m2_backward.argtypes = [ct.c_void_p] * 9 + [ct.c_size_t]
            lib.aw_m2_backward.restype = ct.c_int
            lib.aw_m2_free.argtypes = [ct.c_void_p]
            lib.aw_m2_free.restype = None
            lib._m2_configured = True
        return lib


class Context:
    def __init__(self, pointer, p):
        self.pointer, self.p = pointer, p

    def close(self):
        if getattr(self, "pointer", None):
            functions().aw_m2_free(self.pointer)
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
            raise RuntimeError("Maxwell2DContext is already closed")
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
        rc = functions().aw_m2_backward(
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
            raise RuntimeError(f"aw_m2_backward failed with code {rc}")
        return result_cls(grid.fold(geps), grid.fold(gsig), gq)


def forward(p, device, checkpoint_interval, save_history, plan):
    grid = p["grid"]
    ny, pitch = grid.padded
    ly = len(p["bey"])
    lx = grid.shape[1] + grid.widths[2] + grid.widths[3] + 2 * grid.halo
    shots, ns, nt = p["q"].shape
    nr = p["rec"].shape[1]
    receiver_stride = p["receiver_stride"]
    sample_steps = (nt - 1) // receiver_stride + 1

    # Pack 8 CPML 1D profiles into one contiguous float32 buffer:
    # [bey(ly), aey(ly), bhy(ly), ahy(ly), bex(pitch), aex(pitch), bhx(pitch), ahx(pitch)]
    profiles = np.concatenate([
        p["bey"].astype(np.float32),
        p["aey"].astype(np.float32),
        p["bhy"].astype(np.float32),
        p["ahy"].astype(np.float32),
        p["bex"].astype(np.float32),
        p["aex"].astype(np.float32),
        p["bhx"].astype(np.float32),
        p["ahx"].astype(np.float32),
    ])
    profiles = np.ascontiguousarray(profiles, dtype=np.float32)

    cfg = Config(
        ny=ny,
        pitch=pitch,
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
        profiles_len=profiles.size,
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
    ez_final = np.empty((shots, ny, pitch), dtype=np.float32)
    ctx_ptr = ct.c_void_p()
    stats = Stats()

    t0 = perf_counter()
    rc = functions().aw_m2_forward(
        ct.byref(cfg),
        ca.ctypes.data,
        cb.ctypes.data,
        profiles.ctypes.data,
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
        raise RuntimeError(f"aw_m2_forward failed with code {rc}")
    wall = perf_counter() - t0
    ctx = Context(ctx_ptr.value, p) if save_history and ctx_ptr.value else None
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
