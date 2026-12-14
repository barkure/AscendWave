"""Optional PyTorch autograd wrappers for AscendWave's six FDTD solvers.

Exposes :func:`scalar2d`, :func:`scalar3d`, :func:`maxwell2d`,
:func:`maxwell3d`, :func:`elastic2d`, and :func:`elastic3d` as differentiable
``torch.autograd.Function`` operators backed by AscendWave's native Ascend C
forward and discrete-adjoint kernels.

PyTorch is an optional dependency; importing ``ascendwave`` without PyTorch
installed continues to work with NumPy only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "PyTorch is required for ascendwave.pytorch. "
        "Install it via `pip install torch` (or `pip install ascendwave[torch]`)."
    ) from exc

from .elastic import elastic2d as _aw_elastic2d
from .elastic import elastic3d as _aw_elastic3d
from .maxwell import maxwell2d as _aw_maxwell2d
from .maxwell import maxwell3d as _aw_maxwell3d
from .scalar import scalar2d as _aw_scalar2d
from .scalar import scalar3d as _aw_scalar3d

__all__ = [
    "elastic2d",
    "elastic3d",
    "maxwell2d",
    "maxwell3d",
    "scalar2d",
    "scalar3d",
    "vp_vs_rho_to_lame",
]


def _to_numpy(value: Any, *, dtype: np.dtype | type | None = None) -> Any:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if dtype is not None:
        return np.asarray(arr, dtype=dtype)
    return arr


def _infer_device(tensor: torch.Tensor, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Propagate NPU device index from torch_npu tensors unless explicitly set."""
    out = dict(kwargs)
    if "device" not in out and tensor.device.type == "npu":
        out["device"] = 0 if tensor.device.index is None else int(tensor.device.index)
    return out


def _as_like(
    array: np.ndarray,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    return torch.as_tensor(np.array(array, copy=True), dtype=dtype, device=device)


def _tensor_or_none(value: Any) -> torch.Tensor | None:
    return value if isinstance(value, torch.Tensor) else None


def _close_result(result: Any) -> None:
    close = getattr(result, "close", None)
    if callable(close):
        close()


class _ScalarFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        velocity: torch.Tensor,
        source_amplitudes: torch.Tensor | None,
        solver_fn: Any,
        grid_spacing: Any,
        dt: float,
        fixed_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        grad_enabled = bool(fixed_kwargs.pop("_aw_grad_enabled", True))
        need_grad = bool(
            grad_enabled
            and (
                ctx.needs_input_grad[0]
                or (source_amplitudes is not None and ctx.needs_input_grad[1])
            )
        )
        call_kwargs = _infer_device(velocity, fixed_kwargs)
        if source_amplitudes is not None:
            call_kwargs["source_amplitudes"] = _to_numpy(
                source_amplitudes, dtype=np.float32
            )
        call_kwargs["requires_grad"] = need_grad
        result = solver_fn(
            _to_numpy(velocity, dtype=np.float32),
            grid_spacing,
            dt,
            **call_kwargs,
        )
        out = _as_like(result.receivers, dtype=velocity.dtype, device=velocity.device)
        if need_grad:
            ctx._aw_result = result
            ctx._vel_meta = (velocity.dtype, velocity.device)
            ctx._src_meta = (
                (source_amplitudes.dtype, source_amplitudes.device)
                if source_amplitudes is not None
                else None
            )
        else:
            _close_result(result)
            ctx._aw_result = None
        return out

    @staticmethod
    def backward(ctx: Any, grad_receivers: torch.Tensor) -> tuple[Any, ...]:
        result = ctx._aw_result
        if result is None:
            return (None, None, None, None, None, None)
        try:
            grad = result.backward(_to_numpy(grad_receivers, dtype=np.float32))
        finally:
            _close_result(result)
            ctx._aw_result = None

        g_vel = (
            _as_like(grad.velocity, dtype=ctx._vel_meta[0], device=ctx._vel_meta[1])
            if ctx.needs_input_grad[0]
            else None
        )
        g_src = (
            _as_like(
                grad.source_amplitudes,
                dtype=ctx._src_meta[0],
                device=ctx._src_meta[1],
            )
            if ctx._src_meta is not None and ctx.needs_input_grad[1]
            else None
        )
        return (g_vel, g_src, None, None, None, None)


class _MaxwellFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        epsilon_r: torch.Tensor,
        sigma: torch.Tensor,
        source_amplitudes: torch.Tensor | None,
        solver_fn: Any,
        spacing: Any,
        dt: float,
        fixed_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        grad_enabled = bool(fixed_kwargs.pop("_aw_grad_enabled", True))
        need_grad = bool(
            grad_enabled
            and (
                ctx.needs_input_grad[0]
                or ctx.needs_input_grad[1]
                or (source_amplitudes is not None and ctx.needs_input_grad[2])
            )
        )
        call_kwargs = _infer_device(epsilon_r, fixed_kwargs)
        if source_amplitudes is not None:
            call_kwargs["source_amplitudes"] = _to_numpy(
                source_amplitudes, dtype=np.float32
            )
        call_kwargs["requires_grad"] = need_grad
        result = solver_fn(
            _to_numpy(epsilon_r, dtype=np.float32),
            _to_numpy(sigma, dtype=np.float32),
            spacing,
            dt,
            **call_kwargs,
        )
        out = _as_like(
            result.receivers, dtype=epsilon_r.dtype, device=epsilon_r.device
        )
        if need_grad:
            ctx._aw_result = result
            ctx._eps_meta = (epsilon_r.dtype, epsilon_r.device)
            ctx._sig_meta = (sigma.dtype, sigma.device)
            ctx._src_meta = (
                (source_amplitudes.dtype, source_amplitudes.device)
                if source_amplitudes is not None
                else None
            )
        else:
            _close_result(result)
            ctx._aw_result = None
        return out

    @staticmethod
    def backward(ctx: Any, grad_receivers: torch.Tensor) -> tuple[Any, ...]:
        result = ctx._aw_result
        if result is None:
            return (None, None, None, None, None, None, None)
        try:
            grad = result.backward(_to_numpy(grad_receivers, dtype=np.float32))
        finally:
            _close_result(result)
            ctx._aw_result = None

        g_eps = (
            _as_like(grad.epsilon_r, dtype=ctx._eps_meta[0], device=ctx._eps_meta[1])
            if ctx.needs_input_grad[0]
            else None
        )
        g_sig = (
            _as_like(grad.sigma, dtype=ctx._sig_meta[0], device=ctx._sig_meta[1])
            if ctx.needs_input_grad[1]
            else None
        )
        g_src = (
            _as_like(
                grad.source_amplitudes,
                dtype=ctx._src_meta[0],
                device=ctx._src_meta[1],
            )
            if ctx._src_meta is not None and ctx.needs_input_grad[2]
            else None
        )
        return (g_eps, g_sig, g_src, None, None, None, None)


class _ElasticFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        lamb: torch.Tensor,
        mu: torch.Tensor,
        buoyancy: torch.Tensor,
        source_amplitudes: torch.Tensor | None,
        solver_fn: Any,
        grid_spacing: Any,
        dt: float,
        fixed_kwargs: dict[str, Any],
    ) -> torch.Tensor:
        grad_enabled = bool(fixed_kwargs.pop("_aw_grad_enabled", True))
        need_grad = bool(
            grad_enabled
            and (
                ctx.needs_input_grad[0]
                or ctx.needs_input_grad[1]
                or ctx.needs_input_grad[2]
                or (source_amplitudes is not None and ctx.needs_input_grad[3])
            )
        )
        call_kwargs = _infer_device(lamb, fixed_kwargs)
        if source_amplitudes is not None:
            call_kwargs["source_amplitudes"] = _to_numpy(
                source_amplitudes, dtype=np.float32
            )
        call_kwargs["requires_grad"] = need_grad
        result = solver_fn(
            _to_numpy(lamb, dtype=np.float32),
            _to_numpy(mu, dtype=np.float32),
            _to_numpy(buoyancy, dtype=np.float32),
            grid_spacing,
            dt,
            **call_kwargs,
        )
        out = _as_like(result.receivers, dtype=lamb.dtype, device=lamb.device)
        if need_grad:
            ctx._aw_result = result
            ctx._lamb_meta = (lamb.dtype, lamb.device)
            ctx._mu_meta = (mu.dtype, mu.device)
            ctx._b_meta = (buoyancy.dtype, buoyancy.device)
            ctx._src_meta = (
                (source_amplitudes.dtype, source_amplitudes.device)
                if source_amplitudes is not None
                else None
            )
        else:
            _close_result(result)
            ctx._aw_result = None
        return out

    @staticmethod
    def backward(ctx: Any, grad_receivers: torch.Tensor) -> tuple[Any, ...]:
        result = ctx._aw_result
        if result is None:
            return (None, None, None, None, None, None, None, None)
        try:
            grad = result.backward(_to_numpy(grad_receivers, dtype=np.float32))
        finally:
            _close_result(result)
            ctx._aw_result = None

        g_lamb = (
            _as_like(grad.lamb, dtype=ctx._lamb_meta[0], device=ctx._lamb_meta[1])
            if ctx.needs_input_grad[0]
            else None
        )
        g_mu = (
            _as_like(grad.mu, dtype=ctx._mu_meta[0], device=ctx._mu_meta[1])
            if ctx.needs_input_grad[1]
            else None
        )
        g_b = (
            _as_like(grad.buoyancy, dtype=ctx._b_meta[0], device=ctx._b_meta[1])
            if ctx.needs_input_grad[2]
            else None
        )
        g_src = (
            _as_like(
                grad.source_amplitudes,
                dtype=ctx._src_meta[0],
                device=ctx._src_meta[1],
            )
            if ctx._src_meta is not None and ctx.needs_input_grad[3]
            else None
        )
        return (g_lamb, g_mu, g_b, g_src, None, None, None, None)


def _normalize_acquisition_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = dict(kwargs)
    out["_aw_grad_enabled"] = torch.is_grad_enabled()
    for key in ("source_locations", "receiver_locations"):
        if key in out and isinstance(out[key], torch.Tensor):
            out[key] = _to_numpy(out[key])
    if "source_amplitudes" in out and isinstance(out["source_amplitudes"], np.ndarray):
        out["source_amplitudes"] = np.asarray(out["source_amplitudes"], dtype=np.float32)
    return out


def scalar2d(
    velocity: torch.Tensor,
    grid_spacing: float | tuple[float, float],
    dt: float,
    *,
    source_amplitudes: torch.Tensor | np.ndarray | None = None,
    source_locations: torch.Tensor | np.ndarray | None = None,
    receiver_locations: torch.Tensor | np.ndarray | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Differentiable 2D scalar acoustic wave propagator for PyTorch autograd."""
    if not isinstance(velocity, torch.Tensor):
        velocity = torch.as_tensor(velocity, dtype=torch.float32)
    fixed = _normalize_acquisition_kwargs(
        {
            "source_locations": source_locations,
            "receiver_locations": receiver_locations,
            **kwargs,
        }
    )
    src_tensor = _tensor_or_none(source_amplitudes)
    if src_tensor is None and source_amplitudes is not None:
        fixed["source_amplitudes"] = _to_numpy(source_amplitudes, dtype=np.float32)
    return _ScalarFn.apply(
        velocity, src_tensor, _aw_scalar2d, grid_spacing, float(dt), fixed
    )


def scalar3d(
    velocity: torch.Tensor,
    grid_spacing: float | tuple[float, float, float],
    dt: float,
    *,
    source_amplitudes: torch.Tensor | np.ndarray | None = None,
    source_locations: torch.Tensor | np.ndarray | None = None,
    receiver_locations: torch.Tensor | np.ndarray | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Differentiable 3D scalar acoustic wave propagator for PyTorch autograd."""
    if not isinstance(velocity, torch.Tensor):
        velocity = torch.as_tensor(velocity, dtype=torch.float32)
    fixed = _normalize_acquisition_kwargs(
        {
            "source_locations": source_locations,
            "receiver_locations": receiver_locations,
            **kwargs,
        }
    )
    src_tensor = _tensor_or_none(source_amplitudes)
    if src_tensor is None and source_amplitudes is not None:
        fixed["source_amplitudes"] = _to_numpy(source_amplitudes, dtype=np.float32)
    return _ScalarFn.apply(
        velocity, src_tensor, _aw_scalar3d, grid_spacing, float(dt), fixed
    )


def maxwell2d(
    epsilon_r: torch.Tensor,
    sigma: torch.Tensor,
    dx: float,
    dt: float,
    *,
    dy: float | None = None,
    source_locations: torch.Tensor | np.ndarray | None = None,
    receiver_locations: torch.Tensor | np.ndarray | None = None,
    source_amplitudes: torch.Tensor | np.ndarray | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Differentiable 2D TMz Maxwell wave propagator for PyTorch autograd."""
    if not isinstance(epsilon_r, torch.Tensor):
        epsilon_r = torch.as_tensor(epsilon_r, dtype=torch.float32)
    if not isinstance(sigma, torch.Tensor):
        sigma = torch.as_tensor(sigma, dtype=epsilon_r.dtype, device=epsilon_r.device)
    fixed = _normalize_acquisition_kwargs(
        {
            "dy": dy,
            "source_locations": source_locations,
            "receiver_locations": receiver_locations,
            **kwargs,
        }
    )
    src_tensor = _tensor_or_none(source_amplitudes)
    if src_tensor is None and source_amplitudes is not None:
        fixed["source_amplitudes"] = _to_numpy(source_amplitudes, dtype=np.float32)
    return _MaxwellFn.apply(
        epsilon_r, sigma, src_tensor, _aw_maxwell2d, float(dx), float(dt), fixed
    )


def maxwell3d(
    epsilon_r: torch.Tensor,
    sigma: torch.Tensor,
    grid_spacing: float | tuple[float, float, float],
    dt: float,
    *,
    source_locations: torch.Tensor | np.ndarray | None = None,
    receiver_locations: torch.Tensor | np.ndarray | None = None,
    source_amplitudes: torch.Tensor | np.ndarray | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Differentiable 3D Yee Maxwell wave propagator for PyTorch autograd."""
    if not isinstance(epsilon_r, torch.Tensor):
        epsilon_r = torch.as_tensor(epsilon_r, dtype=torch.float32)
    if not isinstance(sigma, torch.Tensor):
        sigma = torch.as_tensor(sigma, dtype=epsilon_r.dtype, device=epsilon_r.device)
    fixed = _normalize_acquisition_kwargs(
        {
            "source_locations": source_locations,
            "receiver_locations": receiver_locations,
            **kwargs,
        }
    )
    src_tensor = _tensor_or_none(source_amplitudes)
    if src_tensor is None and source_amplitudes is not None:
        fixed["source_amplitudes"] = _to_numpy(source_amplitudes, dtype=np.float32)
    return _MaxwellFn.apply(
        epsilon_r, sigma, src_tensor, _aw_maxwell3d, grid_spacing, float(dt), fixed
    )


def elastic2d(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    grid_spacing: float | tuple[float, float],
    dt: float,
    *,
    source_amplitudes: torch.Tensor | np.ndarray | None = None,
    source_locations: torch.Tensor | np.ndarray | None = None,
    receiver_locations: torch.Tensor | np.ndarray | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Differentiable 2D staggered-grid elastic wave propagator for PyTorch autograd."""
    if not isinstance(lamb, torch.Tensor):
        lamb = torch.as_tensor(lamb, dtype=torch.float32)
    if not isinstance(mu, torch.Tensor):
        mu = torch.as_tensor(mu, dtype=lamb.dtype, device=lamb.device)
    if not isinstance(buoyancy, torch.Tensor):
        buoyancy = torch.as_tensor(buoyancy, dtype=lamb.dtype, device=lamb.device)
    fixed = _normalize_acquisition_kwargs(
        {
            "source_locations": source_locations,
            "receiver_locations": receiver_locations,
            **kwargs,
        }
    )
    src_tensor = _tensor_or_none(source_amplitudes)
    if src_tensor is None and source_amplitudes is not None:
        fixed["source_amplitudes"] = _to_numpy(source_amplitudes, dtype=np.float32)
    return _ElasticFn.apply(
        lamb, mu, buoyancy, src_tensor, _aw_elastic2d, grid_spacing, float(dt), fixed
    )


def elastic3d(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    grid_spacing: float | tuple[float, float, float],
    dt: float,
    *,
    source_amplitudes: torch.Tensor | np.ndarray | None = None,
    source_locations: torch.Tensor | np.ndarray | None = None,
    receiver_locations: torch.Tensor | np.ndarray | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Differentiable 3D staggered-grid elastic wave propagator for PyTorch autograd."""
    if not isinstance(lamb, torch.Tensor):
        lamb = torch.as_tensor(lamb, dtype=torch.float32)
    if not isinstance(mu, torch.Tensor):
        mu = torch.as_tensor(mu, dtype=lamb.dtype, device=lamb.device)
    if not isinstance(buoyancy, torch.Tensor):
        buoyancy = torch.as_tensor(buoyancy, dtype=lamb.dtype, device=lamb.device)
    fixed = _normalize_acquisition_kwargs(
        {
            "source_locations": source_locations,
            "receiver_locations": receiver_locations,
            **kwargs,
        }
    )
    src_tensor = _tensor_or_none(source_amplitudes)
    if src_tensor is None and source_amplitudes is not None:
        fixed["source_amplitudes"] = _to_numpy(source_amplitudes, dtype=np.float32)
    return _ElasticFn.apply(
        lamb, mu, buoyancy, src_tensor, _aw_elastic3d, grid_spacing, float(dt), fixed
    )


def vp_vs_rho_to_lame(
    vp: torch.Tensor,
    vs: torch.Tensor,
    rho: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch conversion from ``(vp, vs, rho)`` to ``(lamb, mu, buoyancy)``."""
    mu = rho * vs * vs
    lamb = rho * (vp * vp - 2.0 * vs * vs)
    buoyancy = 1.0 / rho
    return lamb, mu, buoyancy
