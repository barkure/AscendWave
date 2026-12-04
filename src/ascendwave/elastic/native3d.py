"""ctypes binding for 3D elastic Ascend C kernels."""

import ctypes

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


_bound = False


def _lib():
    global _bound
    lib = _library()
    if not _bound:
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
        _bound = True
    return lib


def _fp(a):
    return np.ascontiguousarray(a, dtype=np.float32).ctypes.data_as(_FP)


def _ip(a):
    return np.ascontiguousarray(a, dtype=np.int32).ctypes.data_as(_IP)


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
            _fp(grad_t),
            _fp(glamb), _fp(gmu), _fp(gmuzy), _fp(gmuzx), _fp(gmuyx),
            _fp(gbz), _fp(gby), _fp(gbx), _fp(gq),
            grad_t.size,
        )
        if rc != 0:
            raise RuntimeError(f"aw_e3_backward failed with rc={rc}")

        gl = glamb[:lz, :ly, :lx]
        gm = gmu[:lz, :ly, :lx].copy()
        gmzy = gmuzy[:lz, :ly, :lx]
        gmzx = gmuzx[:lz, :ly, :lx]
        gmyx = gmuyx[:lz, :ly, :lx]

        gm[:-1, :-1, :] += 0.25 * gmzy[:-1, :-1, :]
        gm[1:, :-1, :] += 0.25 * gmzy[:-1, :-1, :]
        gm[:-1, 1:, :] += 0.25 * gmzy[:-1, :-1, :]
        gm[1:, 1:, :] += 0.25 * gmzy[:-1, :-1, :]
        gm[-1, :, :] += gmzy[-1, :, :]
        gm[:, -1, :] += gmzy[:, -1, :]

        gm[:-1, :, :-1] += 0.25 * gmzx[:-1, :, :-1]
        gm[1:, :, :-1] += 0.25 * gmzx[:-1, :, :-1]
        gm[:-1, :, 1:] += 0.25 * gmzx[:-1, :, :-1]
        gm[1:, :, 1:] += 0.25 * gmzx[:-1, :, :-1]
        gm[-1, :, :] += gmzx[-1, :, :]
        gm[:, :, -1] += gmzx[:, :, -1]

        gm[:, :-1, :-1] += 0.25 * gmyx[:, :-1, :-1]
        gm[:, 1:, :-1] += 0.25 * gmyx[:, :-1, :-1]
        gm[:, :-1, 1:] += 0.25 * gmyx[:, :-1, :-1]
        gm[:, 1:, 1:] += 0.25 * gmyx[:, :-1, :-1]
        gm[:, -1, :] += gmyx[:, -1, :]
        gm[:, :, -1] += gmyx[:, :, -1]

        gb = np.zeros((lz, ly, lx), dtype=np.float32)
        gbz_l = gbz[:lz, :ly, :lx]
        gby_l = gby[:lz, :ly, :lx]
        gbx_l = gbx[:lz, :ly, :lx]

        gb[:-1, :, :] += 0.5 * gbz_l[:-1, :, :]
        gb[1:, :, :] += 0.5 * gbz_l[:-1, :, :]
        gb[-1, :, :] += gbz_l[-1, :, :]

        gb[:, :-1, :] += 0.5 * gby_l[:, :-1, :]
        gb[:, 1:, :] += 0.5 * gby_l[:, :-1, :]
        gb[:, -1, :] += gby_l[:, -1, :]

        gb[:, :, :-1] += 0.5 * gbx_l[:, :, :-1]
        gb[:, :, 1:] += 0.5 * gbx_l[:, :, :-1]
        gb[:, :, -1] += gbx_l[:, :, -1]

        return grad_cls(
            lamb=p["grid"].fold(gl),
            mu=p["grid"].fold(gm),
            buoyancy=p["grid"].fold(gb),
            source_amplitudes=gq,
        )

    def close(self):
        if self._handle:
            _lib().aw_e3_free(self._handle)
            self._handle = None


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
    out_buf = np.zeros((p["shots"], p["sample_steps"], p["nr"]), dtype=np.float32)
    vz_final = np.zeros((p["shots"], nz, ny, pitch), dtype=np.float32)
    stats = _E3Stats()
    handle = ctypes.c_void_p()

    rc = _lib().aw_e3_forward(
        ctypes.byref(cfg),
        _fp(p["lamb"]), _fp(p["mu"]),
        _fp(p["muzy"]), _fp(p["muzx"]), _fp(p["muyx"]),
        _fp(p["bz"]), _fp(p["by"]), _fp(p["bx"]),
        _fp(p["profiles"]),
        _ip(p["src"]), _ip(p["rec"]), _fp(p["q"]),
        _fp(out_buf), _fp(vz_final),
        ctypes.byref(stats),
        ctypes.byref(handle),
    )
    if rc != 0:
        raise RuntimeError(f"aw_e3_forward failed with rc={rc}")

    receivers = np.ascontiguousarray(np.transpose(out_buf, (0, 2, 1)))
    vz_crop = np.stack([p["grid"].crop(vz_final[s]) for s in range(p["shots"])], axis=0)
    ctx = Elastic3DContext(handle, p) if requires_grad else None
    return receivers, vz_crop, float(stats.compute), int(stats.bytes), ctx
