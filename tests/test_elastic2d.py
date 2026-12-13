"""Tests for 2D 4th-order staggered-grid elastic wave modelling and adjoint gradients."""

import numpy as np
import pytest

from tests.reference.elastic_cpu.elastic2d import elastic2d_cpu


def _case_2d(shape=(24, 28), widths=6, shots=2, nt=16, dtype=np.float64):
    ny, nx = shape
    rng = np.random.default_rng(7)
    vp = (2200.0 + 300.0 * rng.random(shape)).astype(dtype)
    vs = (1200.0 + 200.0 * rng.random(shape)).astype(dtype)
    rho = (2000.0 + 200.0 * rng.random(shape)).astype(dtype)
    mu = (rho * vs * vs).astype(dtype)
    lamb = (rho * (vp * vp - 2.0 * vs * vs)).astype(dtype)
    buoyancy = (1.0 / rho).astype(dtype)

    dx = 10.0
    dt = 0.001
    t = np.arange(nt, dtype=dtype) * dt
    f0 = 15.0
    arg = (np.pi * f0 * (t - 0.006)) ** 2
    wav = ((1.0 - 2.0 * arg) * np.exp(-arg)).astype(dtype)
    src_amp = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    sx = np.linspace(4, nx - 5, shots, dtype=np.int64)
    src_loc = np.stack([np.full(shots, 4), sx], axis=1)[:, None, :]
    rx = np.linspace(3, nx - 4, 6, dtype=np.int64)
    rec_loc = np.broadcast_to(np.stack([np.full(6, 5), rx], axis=1)[None, :, :], (shots, 6, 2)).copy()
    return lamb, mu, buoyancy, dict(
        grid_spacing=(dx, dx),
        dt=dt,
        source_amplitudes=src_amp,
        source_locations=src_loc,
        receiver_locations=rec_loc,
        pml_width=widths,
        pml_freq=15.0,
    )


def test_elastic2d_cpu_adjoint_matches_finite_difference():
    lamb, mu, buoyancy, kw = _case_2d(shape=(18, 22), widths=5, shots=2, nt=12, dtype=np.float64)
    with elastic2d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=0, dtype=np.float64, **kw) as res:
        rng = np.random.default_rng(13)
        w = rng.normal(size=res.receivers.shape)
        grad = res.backward(w)

    # Check directional derivatives for lamb, mu, buoyancy, source_amplitudes
    dl = rng.normal(size=lamb.shape) * 1e7
    dm = rng.normal(size=mu.shape) * 1e7
    db = rng.normal(size=buoyancy.shape) * 1e-6
    dq = rng.normal(size=kw["source_amplitudes"].shape) * 1e-1

    eps = 1e-5
    kw_p = dict(kw, source_amplitudes=kw["source_amplitudes"] + eps * dq)
    kw_m = dict(kw, source_amplitudes=kw["source_amplitudes"] - eps * dq)
    lp = float(np.sum(elastic2d_cpu(lamb + eps * dl, mu + eps * dm, buoyancy + eps * db, dtype=np.float64, **kw_p).receivers * w))
    lm = float(np.sum(elastic2d_cpu(lamb - eps * dl, mu - eps * dm, buoyancy - eps * db, dtype=np.float64, **kw_m).receivers * w))
    fd = (lp - lm) / (2.0 * eps)
    adj = float(
        np.sum(grad.lamb * dl)
        + np.sum(grad.mu * dm)
        + np.sum(grad.buoyancy * db)
        + np.sum(grad.source_amplitudes * dq)
    )
    assert np.isclose(adj, fd, rtol=1e-6, atol=1e-10), f"adj={adj} vs fd={fd}"


def test_elastic2d_cpu_checkpoint_matches_full():
    lamb, mu, buoyancy, kw = _case_2d(shape=(18, 22), widths=(5, 6, 4, 5), shots=2, nt=15, dtype=np.float32)
    w = np.random.default_rng(29).normal(size=(2, 6, 15)).astype(np.float32)
    with elastic2d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=0, dtype=np.float32, **kw) as r0:
        g0 = r0.backward(w)
    with elastic2d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=4, dtype=np.float32, **kw) as r1:
        g1 = r1.backward(w)
    np.testing.assert_allclose(g1.lamb, g0.lamb, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g1.mu, g0.mu, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g1.buoyancy, g0.buoyancy, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g1.source_amplitudes, g0.source_amplitudes, rtol=1e-5, atol=1e-6)


def test_elastic_native_loader_per_lib_flag_and_context_del(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    from ascendwave import (
        ElasticResult,
        MaxwellResult,
        ScalarResult,
        elastic2d,
        elastic3d,
        maxwell2d,
        maxwell3d,
        scalar2d,
        scalar3d,
    )
    from ascendwave.elastic import native2d, native3d

    class _StubFn:
        def __init__(self, cb=None):
            self.bind_count = 0
            self._argtypes = None
            self.restype = None
            self._cb = cb

        @property
        def argtypes(self):
            return self._argtypes

        @argtypes.setter
        def argtypes(self, value):
            self.bind_count += 1
            self._argtypes = value

        def __call__(self, *args):
            if self._cb is not None:
                return self._cb(*args)
            return 0

    for mod, ctx_cls, prefix, flag in (
        (native2d, native2d.Elastic2DContext, "aw_e2", "_e2_configured"),
        (native3d, native3d.Elastic3DContext, "aw_e3", "_e3_configured"),
    ):
        freed = []
        lib1 = SimpleNamespace(
            **{
                f"{prefix}_forward": _StubFn(),
                f"{prefix}_backward": _StubFn(),
                f"{prefix}_free": _StubFn(lambda h: freed.append(h)),
            }
        )
        lib2 = SimpleNamespace(
            **{
                f"{prefix}_forward": _StubFn(),
                f"{prefix}_backward": _StubFn(),
                f"{prefix}_free": _StubFn(lambda h: freed.append(h)),
            }
        )
        monkeypatch.setattr(mod, "_library", lambda: lib1)
        assert mod._lib() is lib1
        assert getattr(lib1, flag, False) is True
        assert getattr(lib1, f"{prefix}_forward").bind_count == 1
        assert mod._lib() is lib1
        assert getattr(lib1, f"{prefix}_forward").bind_count == 1

        # Fresh library object must be configured rather than skipped by a module flag.
        monkeypatch.setattr(mod, "_library", lambda: lib2)
        assert mod._lib() is lib2
        assert getattr(lib2, flag, False) is True
        assert getattr(lib2, f"{prefix}_forward").bind_count == 1

        handle = ctypes.c_void_p(0x1234)
        ctx = ctx_cls(handle, {})
        ctx.__del__()
        assert freed == [handle]
        ctx.__del__()
        assert freed == [handle]

    # Result _context omitted from repr() and shared backward() messages mention 2D/3D.
    e_res = ElasticResult(
        receivers=np.zeros((1, 1, 2), dtype=np.float32),
        vy_final=np.zeros((1, 2, 2), dtype=np.float32),
        time=np.zeros(2, dtype=np.float32),
        backend="ascendc",
        requires_grad=False,
        compute_seconds=0.0,
        device_bytes=0,
        _context=object(),
    )
    assert "_context" not in repr(e_res)
    with pytest.raises(RuntimeError, match="elastic2d/elastic3d"):
        e_res.backward(np.zeros_like(e_res.receivers))

    m_res = MaxwellResult(
        receivers=np.zeros((1, 1, 2), dtype=np.float32),
        ez_final=np.zeros((1, 2, 2), dtype=np.float32),
        time=np.zeros(2, dtype=np.float32),
        backend="ascendc",
        requires_grad=False,
        compute_seconds=0.0,
        device_bytes=0,
        callback_steps=0,
        _context=object(),
    )
    assert "_context" not in repr(m_res)
    with pytest.raises(RuntimeError, match="maxwell2d/maxwell3d"):
        m_res.backward(np.zeros_like(m_res.receivers))

    s_res = ScalarResult(
        receivers=np.zeros((1, 1, 2), dtype=np.float32),
        wavefield=None,
        times=np.zeros(2, dtype=np.float32),
        backend="npu",
        elapsed_seconds=0.0,
        compute_seconds=0.0,
        device_bytes=0,
        host_history_bytes=0,
        _context=None,
    )
    with pytest.raises(RuntimeError, match="scalar2d/scalar3d"):
        s_res.backward(np.zeros_like(s_res.receivers))

    # Reject bool/np.bool_ and out-of-range device IDs across all 6 solvers.
    arr2 = np.ones((6, 6), dtype=np.float32) * 1500.0
    arr3 = np.ones((6, 6, 6), dtype=np.float32) * 1500.0
    sa = np.zeros((1, 1, 4), dtype=np.float32)
    loc2 = np.zeros((1, 1, 2), dtype=np.int64)
    loc3 = np.zeros((1, 1, 3), dtype=np.int64)
    for bad_dev in (True, False, np.bool_(True), -1, 2**31):
        with pytest.raises(ValueError):
            scalar2d(arr2, 10.0, 1e-3, source_amplitudes=sa, source_locations=loc2, receiver_locations=loc2, device=bad_dev)
        with pytest.raises(ValueError):
            scalar3d(arr3, 10.0, 1e-3, source_amplitudes=sa, source_locations=loc3, receiver_locations=loc3, device=bad_dev)
        with pytest.raises(ValueError):
            maxwell2d(arr2, arr2, 0.05, 1e-11, source_amplitudes=sa, source_locations=loc2, receiver_locations=loc2, device=bad_dev)
        with pytest.raises(ValueError):
            maxwell3d(arr3, arr3, 0.05, 1e-11, source_amplitudes=sa, source_locations=loc3, receiver_locations=loc3, device=bad_dev)
        with pytest.raises(ValueError):
            elastic2d(arr2, arr2, arr2, 10.0, 1e-3, source_amplitudes=sa, source_locations=loc2, receiver_locations=loc2, device=bad_dev)
        with pytest.raises(ValueError):
            elastic3d(arr3, arr3, arr3, 10.0, 1e-3, source_amplitudes=sa, source_locations=loc3, receiver_locations=loc3, device=bad_dev)


@pytest.mark.npu
@pytest.mark.parametrize(
    "shape,pml",
    [
        ((24, 30), 6),
        ((23, 29), (5, 7, 4, 6)),
        ((16, 820), 6),
    ],
)
def test_elastic2d_npu_parity_and_checkpoint(shape, pml):
    from ascendwave import elastic2d

    lamb, mu, buoyancy, kw = _case_2d(shape=shape, widths=pml, shots=2, nt=24, dtype=np.float32)
    with elastic2d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=0, dtype=np.float32, **kw) as ref:
        w = np.random.default_rng(31).normal(size=ref.receivers.shape).astype(np.float32)
        ref_grad = ref.backward(w)

    with elastic2d(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=0, **kw) as npu_full:
        np.testing.assert_allclose(npu_full.receivers, ref.receivers, rtol=1e-4, atol=1e-6)
        g_full = npu_full.backward(w)
        np.testing.assert_allclose(g_full.source_amplitudes, ref_grad.source_amplitudes, rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(g_full.lamb, ref_grad.lamb, rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(g_full.mu, ref_grad.mu, rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(g_full.buoyancy, ref_grad.buoyancy, rtol=1e-3, atol=2e-4)

    with elastic2d(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=7, **kw) as npu_ckpt:
        np.testing.assert_allclose(npu_ckpt.receivers, ref.receivers, rtol=1e-4, atol=1e-6)
        g_ckpt = npu_ckpt.backward(w)
        np.testing.assert_allclose(g_ckpt.source_amplitudes, g_full.source_amplitudes, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(g_ckpt.lamb, g_full.lamb, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(g_ckpt.mu, g_full.mu, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(g_ckpt.buoyancy, g_full.buoyancy, rtol=1e-4, atol=1e-5)

