import numpy as np
import pytest
from reference.maxwell_cpu.maxwell2d import maxwell2d_cpu

from ascendwave import ricker


def _case_2d(shape=(11, 13), widths=(3, 4, 2, 5), nt=12, shots=2, dtype=np.float64):
    rng = np.random.default_rng(101)
    eps = rng.uniform(2.0, 6.0, size=shape).astype(dtype)
    sig = rng.uniform(0.001, 0.02, size=shape).astype(dtype)
    dt = 1.0e-10
    q = np.stack([ricker(1e8, nt, dt) * (1.0 + 0.2 * s) for s in range(shots)])[:, None, :].astype(dtype)
    src = np.array([[[3, 4]], [[5, 7]]], dtype=np.int64)[:shots]
    rec = np.array([[[2, 3], [6, 8]], [[4, 5], [7, 9]]], dtype=np.int64)[:shots]
    return eps, sig, dict(
        grid_spacing=(0.05, 0.06),
        dt=dt,
        source_amplitudes=q,
        source_locations=src,
        receiver_locations=rec,
        pml_width=widths,
        pml_freq=1e8,
    )


@pytest.mark.parametrize("param,eps_fd", [("epsilon_r", 1e-5), ("sigma", 1e-6), ("source_amplitudes", 1e-5)])
def test_maxwell2d_cpu_adjoint_and_fd(param, eps_fd):
    eps, sig, kw = _case_2d(dtype=np.float64)
    rng = np.random.default_rng(7)
    with maxwell2d_cpu(eps, sig, requires_grad=True, checkpoint_interval=0, **kw) as res:
        w = rng.normal(size=res.receivers.shape)
        grad = res.backward(w)
    g = getattr(grad, param)
    d = rng.normal(size=g.shape)
    d /= np.linalg.norm(d)
    if param == "epsilon_r":
        rp = maxwell2d_cpu(eps + eps_fd * d, sig, **kw).receivers
        rm = maxwell2d_cpu(eps - eps_fd * d, sig, **kw).receivers
    elif param == "sigma":
        rp = maxwell2d_cpu(eps, sig + eps_fd * d, **kw).receivers
        rm = maxwell2d_cpu(eps, sig - eps_fd * d, **kw).receivers
    else:
        kp = dict(kw, source_amplitudes=kw["source_amplitudes"] + eps_fd * d)
        km = dict(kw, source_amplitudes=kw["source_amplitudes"] - eps_fd * d)
        rp = maxwell2d_cpu(eps, sig, **kp).receivers
        rm = maxwell2d_cpu(eps, sig, **km).receivers
    fd = np.sum((rp - rm) * w) / (2 * eps_fd)
    actual = np.sum(g * d)
    np.testing.assert_allclose(actual, fd, rtol=1e-5, atol=1e-10)


@pytest.mark.npu
@pytest.mark.parametrize(
    "shape,pml",
    [
        ((24, 30), 6),
        ((23, 29), (5, 7, 4, 6)),
        ((16, 820), 6),
    ],
)
def test_maxwell2d_npu_parity_and_checkpoint(shape, pml):
    from ascendwave import maxwell2d

    eps, sig, kw = _case_2d(shape=shape, widths=pml, shots=2, nt=30, dtype=np.float32)
    with maxwell2d_cpu(eps, sig, requires_grad=True, checkpoint_interval=0, **kw) as ref:
        w = np.random.default_rng(11).normal(size=ref.receivers.shape).astype(np.float32)
        ref_grad = ref.backward(w)

    npu_kw = dict(kw)
    dy, dx = npu_kw.pop("grid_spacing")
    npu_kw.pop("pml_freq", None)
    with maxwell2d(eps, sig, dx, npu_kw.pop("dt"), dy=dy, requires_grad=True, checkpoint_interval=0, **npu_kw) as npu_full:
        np.testing.assert_allclose(npu_full.receivers, ref.receivers, rtol=1e-4, atol=1e-6)
        g_full = npu_full.backward(w)
        np.testing.assert_allclose(g_full.source_amplitudes, ref_grad.source_amplitudes, rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(g_full.epsilon_r, ref_grad.epsilon_r, rtol=1e-3, atol=2e-4)
        np.testing.assert_allclose(g_full.sigma, ref_grad.sigma, rtol=1e-3, atol=2e-4)

    with maxwell2d(eps, sig, dx, kw["dt"], dy=dy, requires_grad=True, checkpoint_interval=7, **npu_kw) as npu_ckpt:
        g_ckpt = npu_ckpt.backward(w)
        np.testing.assert_allclose(g_ckpt.source_amplitudes, g_full.source_amplitudes, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(g_ckpt.epsilon_r, g_full.epsilon_r, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(g_ckpt.sigma, g_full.sigma, rtol=1e-5, atol=1e-7)
