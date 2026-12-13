"""Tests for 3D 4th-order staggered-grid elastic wave modelling and adjoint gradients."""

import numpy as np
import pytest

from ascendwave import elastic3d
from tests.reference.elastic_cpu.elastic3d import elastic3d_cpu


def _case_3d(shape=(8, 9, 10), widths=3, shots=2, nt=10, dtype=np.float64):
    nz, ny, nx = shape
    rng = np.random.default_rng(17)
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
    arg = (np.pi * f0 * (t - 0.005)) ** 2
    wav = ((1.0 - 2.0 * arg) * np.exp(-arg)).astype(dtype)
    src_amp = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    sx = np.linspace(2, nx - 3, shots, dtype=np.int64)
    src_loc = np.stack([np.full(shots, 2), np.full(shots, ny // 2), sx], axis=1)[:, None, :]
    rx = np.linspace(2, nx - 3, 4, dtype=np.int64)
    rec_loc = np.broadcast_to(
        np.stack([np.full(4, 3), np.full(4, ny // 2), rx], axis=1)[None, :, :], (shots, 4, 3)
    ).copy()
    return lamb, mu, buoyancy, dict(
        grid_spacing=(dx, dx, dx),
        dt=dt,
        source_amplitudes=src_amp,
        source_locations=src_loc,
        receiver_locations=rec_loc,
        pml_width=widths,
    )


def test_elastic3d_cpu_adjoint_matches_finite_difference():
    lamb, mu, buoyancy, kw = _case_3d(shape=(8, 9, 10), widths=3, shots=2, nt=8, dtype=np.float64)
    with elastic3d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=0, dtype=np.float64, **kw) as res:
        rng = np.random.default_rng(23)
        w = rng.normal(size=res.receivers.shape)
        grad = res.backward(w)

    dl = rng.normal(size=lamb.shape) * 1e7
    dm = rng.normal(size=mu.shape) * 1e7
    db = rng.normal(size=buoyancy.shape) * 1e-6
    dq = rng.normal(size=kw["source_amplitudes"].shape) * 1e-1

    eps = 1e-5
    kw_p = dict(kw, source_amplitudes=kw["source_amplitudes"] + eps * dq)
    kw_m = dict(kw, source_amplitudes=kw["source_amplitudes"] - eps * dq)
    lp = float(np.sum(elastic3d_cpu(lamb + eps * dl, mu + eps * dm, buoyancy + eps * db, dtype=np.float64, **kw_p).receivers * w))
    lm = float(np.sum(elastic3d_cpu(lamb - eps * dl, mu - eps * dm, buoyancy - eps * db, dtype=np.float64, **kw_m).receivers * w))
    fd = (lp - lm) / (2.0 * eps)
    adj = float(
        np.sum(grad.lamb * dl)
        + np.sum(grad.mu * dm)
        + np.sum(grad.buoyancy * db)
        + np.sum(grad.source_amplitudes * dq)
    )
    assert np.isclose(adj, fd, rtol=1e-6, atol=1e-10), f"adj={adj} vs fd={fd}"


def test_elastic3d_cpu_checkpoint_matches_full():
    lamb, mu, buoyancy, kw = _case_3d(shape=(8, 9, 10), widths=(3, 4, 3, 3, 2, 4), shots=2, nt=10, dtype=np.float32)
    w = np.random.default_rng(41).normal(size=(2, 4, 10)).astype(np.float32)
    with elastic3d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=0, dtype=np.float32, **kw) as r0:
        g0 = r0.backward(w)
    with elastic3d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=3, dtype=np.float32, **kw) as r1:
        g1 = r1.backward(w)
    np.testing.assert_allclose(g1.lamb, g0.lamb, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g1.mu, g0.mu, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g1.buoyancy, g0.buoyancy, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g1.source_amplitudes, g0.source_amplitudes, rtol=1e-5, atol=1e-6)


def test_elastic3d_stagger_helpers_exact_adjoint():
    from ascendwave.elastic.elastic3d import (
        _fold_staggered_elastic3d_gradients,
        _stagger_elastic3d_materials,
    )

    rng = np.random.default_rng(99)
    lz, ly, lx, pitch = 7, 8, 9, 16
    mu_p = np.zeros((lz, ly, pitch), dtype=np.float64)
    b_p = np.zeros((lz, ly, pitch), dtype=np.float64)
    mu_p[:, :, :lx] = rng.normal(size=(lz, ly, lx))
    b_p[:, :, :lx] = rng.normal(size=(lz, ly, lx))

    muzy, muzx, muyx, bz, by, bx = _stagger_elastic3d_materials(
        mu_p, b_p, (lz, ly, lx), dtype=np.float64
    )
    # Padding columns beyond lx must remain exact zeros.
    for arr in (muzy, muzx, muyx, bz, by, bx):
        assert np.all(arr[:, :, lx:] == 0.0)

    gmu = rng.normal(size=(lz, ly, pitch))
    gmuzy = rng.normal(size=(lz, ly, pitch))
    gmuzx = rng.normal(size=(lz, ly, pitch))
    gmuyx = rng.normal(size=(lz, ly, pitch))
    gbz = rng.normal(size=(lz, ly, pitch))
    gby = rng.normal(size=(lz, ly, pitch))
    gbx = rng.normal(size=(lz, ly, pitch))
    # Clear corner overlap indices where both last-row and last-col assign mu_p
    # (matching existing forward boundary convention tested by finite-diff adjoint).
    gmuzy[-1, -1, :] = 0.0
    gmuzx[-1, :, lx - 1] = 0.0
    gmuyx[:, -1, lx - 1] = 0.0

    gm, gb = _fold_staggered_elastic3d_gradients(
        gmu, gmuzy, gmuzx, gmuyx, gbz, gby, gbx, logical_shape=(lz, ly, lx)
    )
    lhs = float(
        np.sum(mu_p[:, :, :lx] * gmu[:, :, :lx])
        + np.sum(muzy[:, :, :lx] * gmuzy[:, :, :lx])
        + np.sum(muzx[:, :, :lx] * gmuzx[:, :, :lx])
        + np.sum(muyx[:, :, :lx] * gmuyx[:, :, :lx])
        + np.sum(bz[:, :, :lx] * gbz[:, :, :lx])
        + np.sum(by[:, :, :lx] * gby[:, :, :lx])
        + np.sum(bx[:, :, :lx] * gbx[:, :, :lx])
    )
    rhs = float(np.sum(mu_p[:, :, :lx] * gm) + np.sum(b_p[:, :, :lx] * gb))
    assert np.isclose(lhs, rhs, rtol=1e-13, atol=1e-13), f"lhs={lhs} vs rhs={rhs}"


@pytest.mark.npu
@pytest.mark.parametrize(
    "shape,widths,ckpt",
    [
        ((8, 9, 10), 3, 0),
        ((8, 9, 10), (3, 4, 3, 3, 2, 4), 3),
    ],
)
def test_elastic3d_npu_matches_cpu(shape, widths, ckpt):
    lamb, mu, buoyancy, kw = _case_3d(shape=shape, widths=widths, shots=2, nt=10, dtype=np.float32)
    w = np.random.default_rng(71).normal(size=(2, 4, 10)).astype(np.float32)
    with elastic3d_cpu(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=0, dtype=np.float32, **kw) as ref:
        g_ref = ref.backward(w)
        rec_ref = ref.receivers
        vz_ref = ref.vz_final
    with elastic3d(lamb, mu, buoyancy, requires_grad=True, checkpoint_interval=ckpt, **kw) as npu:
        g_npu = npu.backward(w)
        rec_npu = npu.receivers
        vz_npu = npu.vy_final

    np.testing.assert_allclose(rec_npu, rec_ref, rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(vz_npu, vz_ref, rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(g_npu.lamb, g_ref.lamb, rtol=5e-4, atol=5e-5)
    np.testing.assert_allclose(g_npu.mu, g_ref.mu, rtol=5e-4, atol=5e-5)
    np.testing.assert_allclose(g_npu.buoyancy, g_ref.buoyancy, rtol=5e-4, atol=5e-5)
    np.testing.assert_allclose(g_npu.source_amplitudes, g_ref.source_amplitudes, rtol=5e-4, atol=5e-5)
