"""Unit tests for the optional ascendwave.pytorch autograd interface."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ascendwave.pytorch as aw_torch  # noqa: E402
from ascendwave.elastic.elastic2d import ElasticGradient  # noqa: E402
from ascendwave.maxwell.maxwell2d import MaxwellGradient  # noqa: E402
from ascendwave.scalar.common import ScalarGradient  # noqa: E402


class _FakeScalarResult:
    def __init__(self, velocity: np.ndarray, src: np.ndarray, requires_grad: bool):
        self.velocity = np.array(velocity, dtype=np.float32, copy=True)
        self.src = np.array(src, dtype=np.float32, copy=True)
        self.requires_grad = requires_grad
        self.closed = False
        # Differentiable bilinear surrogate: rec = mean(v^2) * src
        self._scale = float(np.mean(self.velocity**2))
        self.receivers = (self._scale * self.src).astype(np.float32)

    def backward(self, receiver_gradient: np.ndarray) -> ScalarGradient:
        assert self.requires_grad and not self.closed
        g = np.asarray(receiver_gradient, dtype=np.float32)
        inner = float(np.sum(g * self.src))
        g_vel = (2.0 * inner / self.velocity.size) * self.velocity
        g_src = (self._scale * g).astype(np.float32)
        return ScalarGradient(
            velocity=g_vel.astype(np.float32),
            source_amplitudes=g_src,
            elapsed_seconds=0.0,
        )

    def close(self) -> None:
        self.closed = True


class _FakeMaxwellResult:
    def __init__(
        self,
        eps: np.ndarray,
        sig: np.ndarray,
        src: np.ndarray,
        requires_grad: bool,
    ):
        self.eps = np.array(eps, dtype=np.float32, copy=True)
        self.sig = np.array(sig, dtype=np.float32, copy=True)
        self.src = np.array(src, dtype=np.float32, copy=True)
        self.requires_grad = requires_grad
        self.closed = False
        # Differentiable surrogate: rec = (mean(eps) - 0.5 * mean(sig)) * src
        self._gain = float(np.mean(self.eps) - 0.5 * np.mean(self.sig))
        self.receivers = (self._gain * self.src).astype(np.float32)

    def backward(self, receiver_gradient: np.ndarray) -> MaxwellGradient:
        assert self.requires_grad and not self.closed
        g = np.asarray(receiver_gradient, dtype=np.float32)
        inner = float(np.sum(g * self.src))
        g_eps = np.full_like(self.eps, inner / self.eps.size, dtype=np.float32)
        g_sig = np.full_like(self.sig, -0.5 * inner / self.sig.size, dtype=np.float32)
        g_src = (self._gain * g).astype(np.float32)
        return MaxwellGradient(epsilon_r=g_eps, sigma=g_sig, source_amplitudes=g_src)

    def close(self) -> None:
        self.closed = True


class _FakeElasticResult:
    def __init__(
        self,
        lamb: np.ndarray,
        mu: np.ndarray,
        buoyancy: np.ndarray,
        src: np.ndarray,
        requires_grad: bool,
    ):
        self.lamb = np.array(lamb, dtype=np.float32, copy=True)
        self.mu = np.array(mu, dtype=np.float32, copy=True)
        self.buoyancy = np.array(buoyancy, dtype=np.float32, copy=True)
        self.src = np.array(src, dtype=np.float32, copy=True)
        self.requires_grad = requires_grad
        self.closed = False
        self._gain = float(
            0.2 * np.mean(self.lamb)
            + 0.3 * np.mean(self.mu)
            + 0.5 * np.mean(self.buoyancy)
        )
        self.receivers = (self._gain * self.src).astype(np.float32)

    def backward(self, receiver_gradient: np.ndarray) -> ElasticGradient:
        assert self.requires_grad and not self.closed
        g = np.asarray(receiver_gradient, dtype=np.float32)
        inner = float(np.sum(g * self.src))
        g_lamb = np.full_like(self.lamb, 0.2 * inner / self.lamb.size, dtype=np.float32)
        g_mu = np.full_like(self.mu, 0.3 * inner / self.mu.size, dtype=np.float32)
        g_b = np.full_like(
            self.buoyancy, 0.5 * inner / self.buoyancy.size, dtype=np.float32
        )
        g_src = (self._gain * g).astype(np.float32)
        return ElasticGradient(
            lamb=g_lamb, mu=g_mu, buoyancy=g_b, source_amplitudes=g_src
        )

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("name,shape", [("scalar2d", (6, 7)), ("scalar3d", (5, 6, 7))])
def test_scalar_autograd_and_cleanup(monkeypatch, name, shape):
    created: list[_FakeScalarResult] = []

    def fake_solver(vel, spacing, dt, **kwargs):
        res = _FakeScalarResult(
            vel, kwargs["source_amplitudes"], kwargs["requires_grad"]
        )
        created.append(res)
        return res

    monkeypatch.setattr(aw_torch, f"_aw_{name}", fake_solver)
    fn = getattr(aw_torch, name)

    vel = torch.linspace(1.5, 2.5, int(np.prod(shape)), dtype=torch.float32).reshape(
        shape
    )
    vel.requires_grad_(True)
    src = torch.randn(1, 1, 8, dtype=torch.float32, requires_grad=True)
    loc = torch.zeros(1, 1, len(shape), dtype=torch.int32)

    rec = fn(
        vel,
        10.0,
        0.001,
        source_amplitudes=src,
        source_locations=loc,
        receiver_locations=loc,
    )
    assert created[-1].requires_grad is True
    assert created[-1].closed is False

    loss = 0.5 * (rec**2).sum()
    loss.backward()
    assert created[-1].closed is True

    # Exact parity against direct PyTorch reference of the surrogate forward map
    vel_ref = vel.detach().clone().requires_grad_(True)
    src_ref = src.detach().clone().requires_grad_(True)
    loss_ref = 0.5 * ((vel_ref.pow(2).mean() * src_ref) ** 2).sum()
    loss_ref.backward()

    torch.testing.assert_close(vel.grad, vel_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(src.grad, src_ref.grad, rtol=1e-5, atol=1e-6)

    # Under torch.no_grad(), requires_grad=False and handle closes immediately
    with torch.no_grad():
        rec_ng = fn(
            vel,
            10.0,
            0.001,
            source_amplitudes=src,
            source_locations=loc,
            receiver_locations=loc,
        )
    assert rec_ng.requires_grad is False
    assert created[-1].requires_grad is False
    assert created[-1].closed is True


@pytest.mark.parametrize(
    "name,shape", [("maxwell2d", (6, 7)), ("maxwell3d", (5, 6, 7))]
)
def test_maxwell_autograd_dual_parameter(monkeypatch, name, shape):
    created: list[_FakeMaxwellResult] = []

    def fake_solver(eps, sig, spacing, dt, **kwargs):
        res = _FakeMaxwellResult(
            eps, sig, kwargs["source_amplitudes"], kwargs["requires_grad"]
        )
        created.append(res)
        return res

    monkeypatch.setattr(aw_torch, f"_aw_{name}", fake_solver)
    fn = getattr(aw_torch, name)

    eps = torch.full(shape, 4.0, dtype=torch.float32, requires_grad=True)
    sig = torch.full(shape, 0.02, dtype=torch.float32, requires_grad=True)
    src_np = np.linspace(-1.0, 1.0, 10, dtype=np.float32).reshape(1, 1, 10)

    rec = fn(eps, sig, 0.02, 3e-11, source_amplitudes=src_np)
    loss = (rec**2).sum()
    loss.backward()
    assert created[-1].closed is True

    eps_ref = eps.detach().clone().requires_grad_(True)
    sig_ref = sig.detach().clone().requires_grad_(True)
    src_t = torch.from_numpy(src_np)
    loss_ref = (((eps_ref.mean() - 0.5 * sig_ref.mean()) * src_t) ** 2).sum()
    loss_ref.backward()

    torch.testing.assert_close(eps.grad, eps_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sig.grad, sig_ref.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "name,shape", [("elastic2d", (6, 7)), ("elastic3d", (5, 6, 7))]
)
def test_elastic_autograd_with_vp_vs_chain_rule(monkeypatch, name, shape):
    created: list[_FakeElasticResult] = []

    def fake_solver(lamb, mu, b, spacing, dt, **kwargs):
        res = _FakeElasticResult(
            lamb, mu, b, kwargs["source_amplitudes"], kwargs["requires_grad"]
        )
        created.append(res)
        return res

    monkeypatch.setattr(aw_torch, f"_aw_{name}", fake_solver)
    fn = getattr(aw_torch, name)

    vp = torch.full(shape, 3.0, dtype=torch.float32, requires_grad=True)
    vs = torch.full(shape, 1.7, dtype=torch.float32, requires_grad=True)
    rho = torch.full(shape, 2.2, dtype=torch.float32)
    src = torch.linspace(0.1, 1.0, 8, dtype=torch.float32).reshape(1, 1, 8)

    lamb, mu, b = aw_torch.vp_vs_rho_to_lame(vp, vs, rho)
    rec = fn(lamb, mu, b, 10.0, 0.001, source_amplitudes=src)
    loss = 0.5 * (rec**2).sum()
    loss.backward()
    assert created[-1].closed is True

    # Verify exact analytical chain rule through (vp, vs) -> (lamb, mu, b)
    vp_ref = vp.detach().clone().requires_grad_(True)
    vs_ref = vs.detach().clone().requires_grad_(True)
    mu_r = rho * vs_ref**2
    lamb_r = rho * (vp_ref**2 - 2.0 * vs_ref**2)
    b_r = 1.0 / rho
    rec_r = (0.2 * lamb_r.mean() + 0.3 * mu_r.mean() + 0.5 * b_r.mean()) * src
    (0.5 * (rec_r**2).sum()).backward()

    torch.testing.assert_close(vp.grad, vp_ref.grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(vs.grad, vs_ref.grad, rtol=1e-5, atol=1e-6)


def test_neural_network_prior_integration(monkeypatch):
    def fake_scalar2d(vel, spacing, dt, **kwargs):
        return _FakeScalarResult(
            vel, kwargs["source_amplitudes"], kwargs["requires_grad"]
        )

    monkeypatch.setattr(aw_torch, "_aw_scalar2d", fake_scalar2d)

    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(4, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 30),
        torch.nn.Softplus(),
    )
    opt = torch.optim.Adam(net.parameters(), lr=5e-2)
    latent = torch.ones(4)
    src = torch.ones(1, 1, 6)
    target = torch.full((1, 1, 6), 4.0)

    losses = []
    for _ in range(10):
        opt.zero_grad()
        vel = (1.0 + net(latent)).reshape(5, 6)
        pred = aw_torch.scalar2d(vel, 10.0, 0.001, source_amplitudes=src)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]


@pytest.mark.npu
def test_pytorch_npu_scalar2d_smoke():
    """End-to-end Ascend NPU verification of ascendwave.pytorch.scalar2d."""
    from ascendwave import ricker

    vel = torch.full((32, 32), 2000.0, dtype=torch.float32, requires_grad=True)
    dt = 0.001
    wav = torch.from_numpy(ricker(20.0, 40, dt)).reshape(1, 1, 40)
    src = np.array([[[16, 16]]], dtype=np.int32)
    rec = np.array([[[16, 20]]], dtype=np.int32)

    out = aw_torch.scalar2d(
        vel,
        10.0,
        dt,
        source_amplitudes=wav,
        source_locations=src,
        receiver_locations=rec,
        pml_width=6,
    )
    loss = 0.5 * (out**2).sum()
    loss.backward()
    assert vel.grad is not None
    assert torch.isfinite(vel.grad).all()
    assert float(vel.grad.abs().sum()) > 0.0
