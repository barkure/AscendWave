"""2D 4th-order staggered-grid elastic wave modelling on Ascend NPUs."""

from dataclasses import dataclass, field

import numpy as np

from ..common.checkpoint import plan_checkpoint
from ..common.grid2d import Grid2D, survey
from . import native2d


@dataclass
class ElasticGradient:
    """Gradients of loss with respect to lambda, mu, buoyancy, and source wavelet."""

    lamb: np.ndarray
    mu: np.ndarray
    buoyancy: np.ndarray
    source_amplitudes: np.ndarray


@dataclass
class ElasticResult:
    """Forward modelling output and optional adjoint handle."""

    receivers: np.ndarray
    vy_final: np.ndarray
    time: np.ndarray
    backend: str
    requires_grad: bool
    compute_seconds: float
    device_bytes: int
    _context: object = field(default=None, repr=False)
    checkpoint_plan: object = None

    def backward(self, receiver_gradient):
        if not self.requires_grad or self._context is None:
            raise RuntimeError(
                "backward() requires elastic2d/elastic3d(..., requires_grad=True)"
            )
        grad = np.asarray(receiver_gradient, dtype=np.float32)
        if grad.shape != self.receivers.shape:
            raise ValueError(
                f"receiver_gradient shape {grad.shape} != receivers {self.receivers.shape}"
            )
        return self._context.backward(grad, ElasticGradient)

    def close(self):
        if self._context is not None:
            self._context.close()
            self._context = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def vp_vs_rho_to_lame(vp, vs, rho, dtype=np.float32):
    """Convert (vp, vs, rho) to (lamb, mu, buoyancy)."""
    vp = np.asarray(vp, dtype=dtype)
    vs = np.asarray(vs, dtype=dtype)
    rho = np.asarray(rho, dtype=dtype)
    mu = (rho * vs * vs).astype(dtype)
    lamb = (rho * (vp * vp - 2.0 * vs * vs)).astype(dtype)
    buoyancy = (1.0 / rho).astype(dtype)
    return lamb, mu, buoyancy


def _cpml_1d(n, lo, hi, d, dt, vp_max, f0, dtype):
    b = np.ones(n, dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)
    if lo <= 0 and hi <= 0:
        return b.astype(dtype), a.astype(dtype)
    m = 3.0
    r_coeff = 1e-6
    d_max = -(m + 1.0) * vp_max * np.log(r_coeff) / (2.0 * max(lo, hi, 1) * d)
    alpha_max = np.pi * f0
    if lo > 0:
        dist = np.arange(lo, 0, -1, dtype=np.float64) / lo
        sigma = d_max * (dist ** m)
        alpha = alpha_max * (1.0 - dist)
        b[:lo] = np.exp(-(sigma + alpha) * dt)
        denom = sigma + alpha
        a[:lo] = np.where(denom > 0, sigma / denom * (b[:lo] - 1.0), 0.0)
    if hi > 0:
        dist = np.arange(1, hi + 1, dtype=np.float64) / hi
        sigma = d_max * (dist ** m)
        alpha = alpha_max * (1.0 - dist)
        b[n - hi :] = np.exp(-(sigma + alpha) * dt)
        denom = sigma + alpha
        a[n - hi :] = np.where(denom > 0, sigma / denom * (b[n - hi :] - 1.0), 0.0)
    return b.astype(dtype), a.astype(dtype)


def prepare_elastic2d(
    lamb,
    mu,
    buoyancy,
    dx,
    dt,
    dy=None,
    source_locations=None,
    receiver_locations=None,
    source_amplitudes=None,
    pml_width=10,
    pml_freq=15.0,
    receiver_stride=1,
    dtype=np.float32,
):
    lamb = np.asarray(lamb, dtype=dtype)
    mu = np.asarray(mu, dtype=dtype)
    buoyancy = np.asarray(buoyancy, dtype=dtype)
    if lamb.ndim != 2 or mu.shape != lamb.shape or buoyancy.shape != lamb.shape:
        raise ValueError("lamb, mu, buoyancy must be 2D arrays with the same shape")
    dy = float(dx if dy is None else dy)
    dx = float(dx)
    dt = float(dt)
    widths = (int(pml_width),) * 4 if isinstance(pml_width, (int, np.integer)) else tuple(int(x) for x in pml_width)
    grid = Grid2D(lamb.shape, widths, 2, alignment=8)
    ny, pitch = grid.padded
    ly, lx = grid.logical

    lamb_p = grid.extend(lamb).astype(dtype)
    mu_p = grid.extend(mu).astype(dtype)
    b_p = grid.extend(buoyancy).astype(dtype)
    l2m_p = (lamb_p + 2.0 * mu_p).astype(dtype)

    # Staggered material averages on logical region [:ly, :lx]
    by_p = np.zeros((ny, pitch), dtype=dtype)
    by_p[: ly - 1, :lx] = 0.5 * (b_p[: ly - 1, :lx] + b_p[1:ly, :lx])
    by_p[ly - 1, :lx] = b_p[ly - 1, :lx]

    bx_p = np.zeros((ny, pitch), dtype=dtype)
    bx_p[:ly, : lx - 1] = 0.5 * (b_p[:ly, : lx - 1] + b_p[:ly, 1:lx])
    bx_p[:ly, lx - 1] = b_p[:ly, lx - 1]

    muxy_p = np.zeros((ny, pitch), dtype=dtype)
    muxy_p[: ly - 1, : lx - 1] = 0.25 * (
        mu_p[: ly - 1, : lx - 1]
        + mu_p[1:ly, : lx - 1]
        + mu_p[: ly - 1, 1:lx]
        + mu_p[1:ly, 1:lx]
    )
    muxy_p[ly - 1, :lx] = mu_p[ly - 1, :lx]
    muxy_p[:ly, lx - 1] = mu_p[:ly, lx - 1]

    vp_max = float(np.sqrt(np.max((lamb + 2.0 * mu) * buoyancy)))
    by_c, ay_c = _cpml_1d(ly, widths[0], widths[1], dy, dt, vp_max, pml_freq, dtype)
    bx_l, ax_l = _cpml_1d(lx, widths[2], widths[3], dx, dt, vp_max, pml_freq, dtype)
    bx_c = np.ones(pitch, dtype=dtype)
    ax_c = np.zeros(pitch, dtype=dtype)
    bx_c[:lx] = bx_l
    ax_c[:lx] = ax_l
    profiles = np.concatenate([by_c, ay_c, bx_c, ax_c]).astype(dtype)

    src_flat, rec_flat, q = survey(grid, source_locations, receiver_locations, source_amplitudes, dtype)
    shots, ns, nt = q.shape
    nr = rec_flat.shape[1]
    sample_steps = (nt + receiver_stride - 1) // receiver_stride

    return {
        "grid": grid,
        "widths": widths,
        "lamb": lamb_p,
        "l2m": l2m_p,
        "muxy": muxy_p,
        "by": by_p,
        "bx": bx_p,
        "profiles": profiles,
        "src": src_flat.astype(np.int32),
        "rec": rec_flat.astype(np.int32),
        "q": q.astype(dtype),
        "shots": shots,
        "ns": ns,
        "nr": nr,
        "nt": nt,
        "dy": dy,
        "dx": dx,
        "dt": dt,
        "receiver_stride": receiver_stride,
        "sample_steps": sample_steps,
    }


def elastic2d(
    lamb,
    mu,
    buoyancy,
    grid_spacing,
    dt,
    source_amplitudes=None,
    source_locations=None,
    receiver_locations=None,
    pml_width=10,
    pml_freq=15.0,
    receiver_stride=1,
    requires_grad=False,
    checkpoint_interval=None,
    device=0,
    backend="auto",
):
    """Run 2D 4th-order staggered-grid elastic wave propagation on Ascend NPU."""
    if backend not in ("auto", "ascendc"):
        raise ValueError(f"Unsupported backend {backend!r} for elastic2d; use 'auto' or 'ascendc'")
    if (
        isinstance(device, (bool, np.bool_))
        or not isinstance(device, (int, np.integer))
        or not 0 <= device < 2**31
    ):
        raise ValueError(
            f"device must be a non-negative int32 integer, got {device!r}"
        )
    device = int(device)
    dy, dx = (grid_spacing, grid_spacing) if np.ndim(grid_spacing) == 0 else tuple(float(x) for x in grid_spacing)
    p = prepare_elastic2d(
        lamb, mu, buoyancy, dx, dt, dy=dy,
        source_locations=source_locations,
        receiver_locations=receiver_locations,
        source_amplitudes=source_amplitudes,
        pml_width=pml_width,
        pml_freq=pml_freq,
        receiver_stride=receiver_stride,
        dtype=np.float32,
    )
    ckpt_plan = None
    ckpt = 0
    if requires_grad:
        ny, pitch = p["grid"].padded
        state_bytes = p["shots"] * ny * pitch * 4
        ckpt_plan = plan_checkpoint(
            steps=p["nt"],
            state_bytes=state_bytes,
            checkpoint_fields=13,
            history_fields=5,
            replay_fields=13,
            interval=checkpoint_interval,
        )
        ckpt = ckpt_plan.interval

    receivers, vy_final, compute_s, dev_bytes, ctx = native2d.run_forward(
        p, device=device, requires_grad=requires_grad, checkpoint=ckpt,
    )
    time_axis = np.arange(p["sample_steps"], dtype=np.float32) * np.float32(dt * receiver_stride)
    return ElasticResult(
        receivers=receivers,
        vy_final=vy_final,
        time=time_axis,
        backend="ascendc",
        requires_grad=requires_grad,
        compute_seconds=compute_s,
        device_bytes=dev_bytes,
        _context=ctx,
        checkpoint_plan=ckpt_plan,
    )
