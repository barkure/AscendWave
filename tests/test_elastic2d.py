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

