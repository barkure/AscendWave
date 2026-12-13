"""2D TMz Maxwell wave modelling on Ascend NPUs."""

from dataclasses import dataclass, field

import numpy as np

from ..common.checkpoint import plan_checkpoint
from ..common.grid2d import Grid2D, survey
from . import native2d

EPS0 = 8.854187817e-12
MU0 = 4.0e-7 * np.pi


@dataclass
class MaxwellGradient:
    """Gradients of loss with respect to permittivity, conductivity, and source wavelet."""

    epsilon_r: np.ndarray
    sigma: np.ndarray
    source_amplitudes: np.ndarray


@dataclass
class MaxwellResult:
    """Forward modelling output and optional adjoint handle."""

    receivers: np.ndarray
    ez_final: np.ndarray
    time: np.ndarray
    backend: str
    requires_grad: bool
    compute_seconds: float
    device_bytes: int
    callback_steps: int
    _context: object = field(default=None, repr=False)
    checkpoint_plan: object = None

    def backward(self, receiver_gradient):
        if not self.requires_grad or self._context is None:
            raise RuntimeError(
                "backward() requires maxwell2d/maxwell3d(..., requires_grad=True)"
            )
        grad = np.asarray(receiver_gradient, dtype=np.float32)
        if grad.shape != self.receivers.shape:
            raise ValueError(
                f"receiver_gradient shape {grad.shape} != receivers {self.receivers.shape}"
            )
        return self._context.backward(grad, MaxwellGradient)

    def close(self):
        if self._context is not None:
            self._context.close()
            self._context = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _cpml_1d(n, lo, hi, d, dt, f0, dtype):
    b = np.ones(n, dtype=dtype)
    a = np.zeros(n, dtype=dtype)
    if lo <= 0 and hi <= 0:
        return b, a
    m = 3.0
    sigma_max = (m + 1.0) / (150.0 * np.pi * d)
    alpha_max = 2.0 * np.pi * f0 * 0.1
    if lo > 0:
        dist = np.arange(lo, 0, -1, dtype=np.float64) / lo
        sig = sigma_max * (dist ** m)
        alp = alpha_max * (1.0 - dist)
        b[:lo] = np.exp(-(sig + alp) * dt / EPS0)
        denom = sig + alp
        a[:lo] = np.where(denom > 0, sig / denom * (b[:lo] - 1.0), 0.0)
    if hi > 0:
        dist = np.arange(1, hi + 1, dtype=np.float64) / hi
        sig = sigma_max * (dist ** m)
        alp = alpha_max * (1.0 - dist)
        b[n - hi :] = np.exp(-(sig + alp) * dt / EPS0)
        denom = sig + alp
        a[n - hi :] = np.where(denom > 0, sig / denom * (b[n - hi :] - 1.0), 0.0)
    return b.astype(dtype), a.astype(dtype)


def prepare_maxwell2d(
    epsilon_r,
    sigma,
    dx,
    dt,
    dy=None,
    source_locations=None,
    receiver_locations=None,
    source_amplitudes=None,
    pml_width=10,
    receiver_stride=1,
    f0=1e8,
    dtype=np.float32,
):
    eps = np.asarray(epsilon_r, dtype=dtype)
    sig = np.asarray(sigma, dtype=dtype)
    if eps.ndim != 2 or sig.shape != eps.shape:
        raise ValueError("epsilon_r and sigma must be 2D arrays with the same shape")
    dy = float(dx if dy is None else dy)
    dx = float(dx)
    dt = float(dt)
    widths = (int(pml_width),) * 4 if isinstance(pml_width, (int, np.integer)) else tuple(int(x) for x in pml_width)
    grid = Grid2D(eps.shape, widths, 1, alignment=8)
    eps_p = grid.extend(eps).astype(dtype)
    sig_p = grid.extend(sig).astype(dtype)

    denom = eps_p * EPS0 + 0.5 * sig_p * dt
    numer = eps_p * EPS0 - 0.5 * sig_p * dt
    valid = denom > 0
    safe_d = np.where(valid, denom, dtype(1.0))
    ca = np.where(valid, numer / safe_d, dtype(0.0)).astype(dtype)
    cb = np.where(valid, dt / safe_d, dtype(0.0)).astype(dtype)
    db = dtype(dt / MU0)

    inv_d2 = np.where(valid, 1.0 / (safe_d * safe_d), dtype(0.0))
    dca_deps = (EPS0 * sig_p * dt * inv_d2).astype(dtype)
    dca_dsig = (-eps_p * EPS0 * dt * inv_d2).astype(dtype)
    dcb_deps = (-dt * EPS0 * inv_d2).astype(dtype)
    dcb_dsig = (-0.5 * dt * dt * inv_d2).astype(dtype)

    top, bot, left, right = widths
    ly = eps.shape[0] + top + bot + 2
    lx = eps.shape[1] + left + right + 2
    ny, pitch = grid.padded
    bey, aey = _cpml_1d(ly, top, bot, dy, dt, f0, dtype)
    bhy, ahy = _cpml_1d(ly, top, bot, dy, dt, f0, dtype)
    bex, aex = _cpml_1d(lx, left, right, dx, dt, f0, dtype)
    bhx, ahx = _cpml_1d(lx, left, right, dx, dt, f0, dtype)
    if pitch > lx:
        bex = np.pad(bex, (0, pitch - lx), constant_values=1.0).astype(dtype)
        aex = np.pad(aex, (0, pitch - lx), constant_values=0.0).astype(dtype)
        bhx = np.pad(bhx, (0, pitch - lx), constant_values=1.0).astype(dtype)
        ahx = np.pad(ahx, (0, pitch - lx), constant_values=0.0).astype(dtype)

    src, rec, q = survey(grid, source_locations, receiver_locations, source_amplitudes, dtype)
    return {
        "grid": grid,
        "ca": ca,
        "cb": cb,
        "db": db,
        "dca_deps": dca_deps,
        "dca_dsig": dca_dsig,
        "dcb_deps": dcb_deps,
        "dcb_dsig": dcb_dsig,
        "bey": bey,
        "aey": aey,
        "bhy": bhy,
        "ahy": ahy,
        "bex": bex,
        "aex": aex,
        "bhx": bhx,
        "ahx": ahx,
        "src": src,
        "rec": rec,
        "q": q,
        "dy": dy,
        "dx": dx,
        "dt": dt,
        "receiver_stride": int(receiver_stride),
    }


def maxwell2d(
    epsilon_r,
    sigma,
    dx,
    dt,
    *,
    dy=None,
    source_locations=None,
    receiver_locations=None,
    source_amplitudes=None,
    pml_width=10,
    receiver_stride=1,
    requires_grad=False,
    backend="auto",
    device=0,
    checkpoint_interval=None,
):
    """Run 2D TMz Maxwell forward (and optional adjoint) simulation on Ascend NPU."""
    if backend not in ("auto", "ascendc"):
        raise ValueError(f"Unsupported backend {backend!r} for maxwell2d; use 'auto' or 'ascendc'")
    if (
        isinstance(device, (bool, np.bool_))
        or not isinstance(device, (int, np.integer))
        or not 0 <= device < 2**31
    ):
        raise ValueError(
            f"device must be a non-negative int32 integer, got {device!r}"
        )
    device = int(device)
    p = prepare_maxwell2d(
        epsilon_r,
        sigma,
        dx,
        dt,
        dy=dy,
        source_locations=source_locations,
        receiver_locations=receiver_locations,
        source_amplitudes=source_amplitudes,
        pml_width=pml_width,
        receiver_stride=receiver_stride,
        dtype=np.float32,
    )
    shots, _, nt = p["q"].shape
    state_bytes = shots * int(np.prod(p["grid"].padded)) * 4
    plan = plan_checkpoint(
        steps=nt,
        state_bytes=state_bytes,
        checkpoint_fields=7,
        history_fields=2,
        replay_fields=7,
        interval=checkpoint_interval,
    )
    interval = plan.interval if requires_grad else 0
    return MaxwellResult(*native2d.forward(p, device, interval, requires_grad, plan))
