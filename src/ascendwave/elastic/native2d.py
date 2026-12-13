"""ctypes binding for 2D elastic Ascend C kernels."""

import ctypes
import sys
import threading

import numpy as np

from ..common.runtime import _library

_FP = ctypes.POINTER(ctypes.c_float)
_IP = ctypes.POINTER(ctypes.c_int32)


class _E2Config(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("nx", ctypes.c_int32),
        ("pitch", ctypes.c_int32),
        ("ly", ctypes.c_int32),
        ("lx", ctypes.c_int32),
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
        ("dy", ctypes.c_float),
        ("dx", ctypes.c_float),
        ("dt", ctypes.c_float),
    ]


class _E2Stats(ctypes.Structure):
    _fields_ = [("compute", ctypes.c_double), ("bytes", ctypes.c_size_t)]


_LOCK = threading.Lock()


def _lib():
    with _LOCK:
        lib = _library()
        if not getattr(lib, "_e2_configured", False):
            lib.aw_e2_forward.argtypes = [
                ctypes.POINTER(_E2Config),
                _FP, _FP, _FP, _FP, _FP, _FP,
                _IP, _IP, _FP,
                _FP, _FP,
                ctypes.POINTER(_E2Stats),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.aw_e2_forward.restype = ctypes.c_int
            lib.aw_e2_backward.argtypes = [
                ctypes.c_void_p,
                _FP, _FP, _FP, _FP, _FP, _FP, _FP,
                ctypes.c_size_t,
            ]
            lib.aw_e2_backward.restype = ctypes.c_int
            lib.aw_e2_free.argtypes = [ctypes.c_void_p]
            lib.aw_e2_free.restype = None
            lib._e2_configured = True
        return lib


class Elastic2DContext:
    def __init__(self, handle, p):
        self._handle = handle
        self._p = p

    def backward(self, grad_rec, grad_cls):
        if not self._handle:
            raise RuntimeError("Elastic2DContext already closed")
        p = self._p
        ny, pitch = p["grid"].padded
        ly, lx = p["grid"].logical
        grad_t = np.ascontiguousarray(np.transpose(grad_rec, (0, 2, 1)), dtype=np.float32)
        glamb = np.zeros((ny, pitch), dtype=np.float32)
        gmu = np.zeros((ny, pitch), dtype=np.float32)
        gmuxy = np.zeros((ny, pitch), dtype=np.float32)
        gby = np.zeros((ny, pitch), dtype=np.float32)
        gbx = np.zeros((ny, pitch), dtype=np.float32)
        gq = np.zeros_like(p["q"], dtype=np.float32)

        rc = _lib().aw_e2_backward(
            self._handle,
            grad_t.ctypes.data_as(_FP),
            glamb.ctypes.data_as(_FP),
            gmu.ctypes.data_as(_FP),
            gmuxy.ctypes.data_as(_FP),
            gby.ctypes.data_as(_FP),
            gbx.ctypes.data_as(_FP),
            gq.ctypes.data_as(_FP),
            grad_t.size,
        )
        if rc != 0:
            raise RuntimeError(f"aw_e2_backward failed with rc={rc}")

        # Propagate staggered averages back to cell-centered mu and buoyancy on logical grid
        gl = glamb[:ly, :lx]
        gm = gmu[:ly, :lx].copy()
        gmxy = gmuxy[:ly, :lx]
        gm[:-1, :-1] += 0.25 * gmxy[:-1, :-1]
        gm[1:, :-1] += 0.25 * gmxy[:-1, :-1]
        gm[:-1, 1:] += 0.25 * gmxy[:-1, :-1]
        gm[1:, 1:] += 0.25 * gmxy[:-1, :-1]
        gm[-1, :] += gmxy[-1, :]
        gm[:, -1] += gmxy[:, -1]

        gb = np.zeros((ly, lx), dtype=np.float32)
        gby_l = gby[:ly, :lx]
        gbx_l = gbx[:ly, :lx]
        gb[:-1, :] += 0.5 * gby_l[:-1, :]
        gb[1:, :] += 0.5 * gby_l[:-1, :]
        gb[-1, :] += gby_l[-1, :]
        gb[:, :-1] += 0.5 * gbx_l[:, :-1]
        gb[:, 1:] += 0.5 * gbx_l[:, :-1]
        gb[:, -1] += gbx_l[:, -1]

        return grad_cls(
            lamb=p["grid"].fold(gl),
            mu=p["grid"].fold(gm),
            buoyancy=p["grid"].fold(gb),
            source_amplitudes=gq,
        )

    def close(self):
        if getattr(self, "_handle", None):
            _lib().aw_e2_free(self._handle)
            self._handle = None

    def __del__(self):
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass


def run_forward(p, device, requires_grad, checkpoint):
    ny, pitch = p["grid"].padded
    ly, lx = p["grid"].logical
    w0, w1, w2, w3 = p["widths"]
    cfg = _E2Config(
        device=int(device),
        ny=ny, nx=pitch, pitch=pitch, ly=ly, lx=lx,
        pml_y0=int(w0), pml_y1=int(w1), pml_x0=int(w2), pml_x1=int(w3),
        shots=p["shots"], ns=p["ns"], nr=p["nr"], nt=p["nt"],
        receiver_stride=p["receiver_stride"], sample_steps=p["sample_steps"],
        save=1 if requires_grad else 0,
        checkpoint=int(checkpoint),
        dy=float(p["dy"]), dx=float(p["dx"]), dt=float(p["dt"]),
    )
    lamb = np.ascontiguousarray(p["lamb"], dtype=np.float32)
    l2m = np.ascontiguousarray(p["l2m"], dtype=np.float32)
    muxy = np.ascontiguousarray(p["muxy"], dtype=np.float32)
    by = np.ascontiguousarray(p["by"], dtype=np.float32)
    bx = np.ascontiguousarray(p["bx"], dtype=np.float32)
    profiles = np.ascontiguousarray(p["profiles"], dtype=np.float32)
    src = np.ascontiguousarray(p["src"], dtype=np.int32)
    rec = np.ascontiguousarray(p["rec"], dtype=np.int32)
    q = np.ascontiguousarray(p["q"], dtype=np.float32)
    out_buf = np.zeros((p["shots"], p["sample_steps"], p["nr"]), dtype=np.float32)
    vy_final = np.zeros((p["shots"], ny, pitch), dtype=np.float32)
    stats = _E2Stats()
    handle = ctypes.c_void_p()

    rc = _lib().aw_e2_forward(
        ctypes.byref(cfg),
        lamb.ctypes.data_as(_FP),
        l2m.ctypes.data_as(_FP),
        muxy.ctypes.data_as(_FP),
        by.ctypes.data_as(_FP),
        bx.ctypes.data_as(_FP),
        profiles.ctypes.data_as(_FP),
        src.ctypes.data_as(_IP),
        rec.ctypes.data_as(_IP),
        q.ctypes.data_as(_FP),
        out_buf.ctypes.data_as(_FP),
        vy_final.ctypes.data_as(_FP),
        ctypes.byref(stats),
        ctypes.byref(handle),
    )
    if rc != 0:
        raise RuntimeError(f"aw_e2_forward failed with rc={rc}")

    receivers = np.ascontiguousarray(np.transpose(out_buf, (0, 2, 1)))
    vy_crop = p["grid"].crop(vy_final)
    ctx = Elastic2DContext(handle, p) if requires_grad else None
    return receivers, vy_crop, float(stats.compute), int(stats.bytes), ctx
