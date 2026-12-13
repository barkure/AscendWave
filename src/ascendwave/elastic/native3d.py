"""ctypes binding for 3D elastic Ascend C kernels."""

import ctypes
import sys
import threading

import numpy as np

from ..common.runtime import _library

_FP = ctypes.POINTER(ctypes.c_float)
_IP = ctypes.POINTER(ctypes.c_int32)


class _E3Config(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("nz", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("nx", ctypes.c_int32),
        ("pitch", ctypes.c_int32),
        ("lz", ctypes.c_int32),
        ("ly", ctypes.c_int32),
        ("lx", ctypes.c_int32),
        ("pml_z0", ctypes.c_int32),
        ("pml_z1", ctypes.c_int32),
        ("pml_y0", ctypes.c_int32),
        ("pml_y1", ctypes.c_int32),
        ("pml_x0", ctypes.c_int32),
        ("pml_x1", ctypes.c_int32),
        ("shots", ctypes.c_int32),
        ("ns", ctypes.c_int32),
        ("nr", ctypes.c_int32),
        ("nt", ctypes.c_int32),
        ("receiver_stride", ctypes.c_int32),
        ("sample_steps", ctypes.c_int32),
        ("save", ctypes.c_int32),
        ("checkpoint", ctypes.c_int32),
        ("dz", ctypes.c_float),
        ("dy", ctypes.c_float),
        ("dx", ctypes.c_float),
        ("dt", ctypes.c_float),
    ]


class _E3Stats(ctypes.Structure):
    _fields_ = [("compute", ctypes.c_double), ("bytes", ctypes.c_size_t)]


_LOCK = threading.Lock()


def _lib():
    with _LOCK:
        lib = _library()
        if not getattr(lib, "_e3_configured", False):
            lib.aw_e3_forward.argtypes = [
                ctypes.POINTER(_E3Config),
                _FP, _FP, _FP, _FP, _FP, _FP, _FP, _FP, _FP,
                _IP, _IP, _FP,
                _FP, _FP,
                ctypes.POINTER(_E3Stats),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.aw_e3_forward.restype = ctypes.c_int
            lib.aw_e3_backward.argtypes = [
                ctypes.c_void_p,
                _FP, _FP, _FP, _FP, _FP, _FP, _FP, _FP, _FP, _FP,
                ctypes.c_size_t,
            ]
            lib.aw_e3_backward.restype = ctypes.c_int
            lib.aw_e3_free.argtypes = [ctypes.c_void_p]
            lib.aw_e3_free.restype = None
            lib._e3_configured = True
        return lib


class Elastic3DContext:
    def __init__(self, handle, p):
        self._handle = handle
        self._p = p

    def backward(self, grad_rec, grad_cls):
        if not self._handle:
            raise RuntimeError("Elastic3DContext already closed")
        p = self._p
        nz, ny, pitch = p["grid"].padded
        lz, ly, lx = p["grid"].logical
        grad_t = np.ascontiguousarray(np.transpose(grad_rec, (0, 2, 1)), dtype=np.float32)
        glamb = np.zeros((nz, ny, pitch), dtype=np.float32)
        gmu = np.zeros((nz, ny, pitch), dtype=np.float32)
        gmuzy = np.zeros((nz, ny, pitch), dtype=np.float32)
        gmuzx = np.zeros((nz, ny, pitch), dtype=np.float32)
        gmuyx = np.zeros((nz, ny, pitch), dtype=np.float32)
        gbz = np.zeros((nz, ny, pitch), dtype=np.float32)
        gby = np.zeros((nz, ny, pitch), dtype=np.float32)
        gbx = np.zeros((nz, ny, pitch), dtype=np.float32)
        gq = np.zeros_like(p["q"], dtype=np.float32)

        rc = _lib().aw_e3_backward(
            self._handle,
            grad_t.ctypes.data_as(_FP),
            glamb.ctypes.data_as(_FP),
            gmu.ctypes.data_as(_FP),
            gmuzy.ctypes.data_as(_FP),
            gmuzx.ctypes.data_as(_FP),
            gmuyx.ctypes.data_as(_FP),
            gbz.ctypes.data_as(_FP),
            gby.ctypes.data_as(_FP),
            gbx.ctypes.data_as(_FP),
            gq.ctypes.data_as(_FP),
            grad_t.size,
        )
        if rc != 0:
            raise RuntimeError(f"aw_e3_backward failed with rc={rc}")

        from .elastic3d import _fold_staggered_elastic3d_gradients

        gl = glamb[:lz, :ly, :lx]
        gm, gb = _fold_staggered_elastic3d_gradients(
            gmu, gmuzy, gmuzx, gmuyx, gbz, gby, gbx, logical_shape=(lz, ly, lx)
        )

        return grad_cls(
            lamb=p["grid"].fold(gl),
            mu=p["grid"].fold(gm),
            buoyancy=p["grid"].fold(gb),
            source_amplitudes=gq,
        )

    def close(self):
        if getattr(self, "_handle", None):
            _lib().aw_e3_free(self._handle)
            self._handle = None

    def __del__(self):
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass


def run_forward(p, device, requires_grad, checkpoint):
    nz, ny, pitch = p["grid"].padded
    lz, ly, lx = p["grid"].logical
    w0, w1, w2, w3, w4, w5 = p["widths"]
    cfg = _E3Config(
        device=int(device),
        nz=nz, ny=ny, nx=pitch, pitch=pitch, lz=lz, ly=ly, lx=lx,
        pml_z0=int(w0), pml_z1=int(w1),
        pml_y0=int(w2), pml_y1=int(w3),
        pml_x0=int(w4), pml_x1=int(w5),
        shots=p["shots"], ns=p["ns"], nr=p["nr"], nt=p["nt"],
        receiver_stride=p["receiver_stride"], sample_steps=p["sample_steps"],
        save=1 if requires_grad else 0,
        checkpoint=int(checkpoint),
        dz=float(p["dz"]), dy=float(p["dy"]), dx=float(p["dx"]), dt=float(p["dt"]),
    )
    lamb = np.ascontiguousarray(p["lamb"], dtype=np.float32)
    mu = np.ascontiguousarray(p["mu"], dtype=np.float32)
    muzy = np.ascontiguousarray(p["muzy"], dtype=np.float32)
    muzx = np.ascontiguousarray(p["muzx"], dtype=np.float32)
    muyx = np.ascontiguousarray(p["muyx"], dtype=np.float32)
    bz = np.ascontiguousarray(p["bz"], dtype=np.float32)
    by = np.ascontiguousarray(p["by"], dtype=np.float32)
    bx = np.ascontiguousarray(p["bx"], dtype=np.float32)
    profiles = np.ascontiguousarray(p["profiles"], dtype=np.float32)
    src = np.ascontiguousarray(p["src"], dtype=np.int32)
    rec = np.ascontiguousarray(p["rec"], dtype=np.int32)
    q = np.ascontiguousarray(p["q"], dtype=np.float32)
    out_buf = np.zeros((p["shots"], p["sample_steps"], p["nr"]), dtype=np.float32)
    vz_final = np.zeros((p["shots"], nz, ny, pitch), dtype=np.float32)
    stats = _E3Stats()
    handle = ctypes.c_void_p()

    rc = _lib().aw_e3_forward(
        ctypes.byref(cfg),
        lamb.ctypes.data_as(_FP),
        mu.ctypes.data_as(_FP),
        muzy.ctypes.data_as(_FP),
        muzx.ctypes.data_as(_FP),
        muyx.ctypes.data_as(_FP),
        bz.ctypes.data_as(_FP),
        by.ctypes.data_as(_FP),
        bx.ctypes.data_as(_FP),
        profiles.ctypes.data_as(_FP),
        src.ctypes.data_as(_IP),
        rec.ctypes.data_as(_IP),
        q.ctypes.data_as(_FP),
        out_buf.ctypes.data_as(_FP),
        vz_final.ctypes.data_as(_FP),
        ctypes.byref(stats),
        ctypes.byref(handle),
    )
    if rc != 0:
        raise RuntimeError(f"aw_e3_forward failed with rc={rc}")

    receivers = np.ascontiguousarray(np.transpose(out_buf, (0, 2, 1)))
    vz_crop = p["grid"].crop(vz_final)
    ctx = Elastic3DContext(handle, p) if requires_grad else None
    return receivers, vz_crop, float(stats.compute), int(stats.bytes), ctx
