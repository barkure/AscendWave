"""3D Yee Maxwell wave modelling on Ascend NPUs."""

import numpy as np

from ..common.checkpoint import plan_checkpoint
from ..common.grid3d import Grid3D, survey
from . import native3d
from .maxwell2d import EPS0, MU0, MaxwellResult


def prepare_maxwell3d(
    epsilon_r,
    sigma,
    grid_spacing,
    dt,
    *,
    source_locations=None,
    receiver_locations=None,
    source_amplitudes=None,
    pml_width=6,
    receiver_stride=1,
    dtype=np.float32,
):
    eps = np.asarray(epsilon_r, dtype=dtype)
    sig = np.asarray(sigma, dtype=dtype)
    if eps.ndim != 3 or sig.shape != eps.shape:
        raise ValueError("epsilon_r and sigma must be 3D arrays with the same shape")
    dz, dy, dx = (
        (float(grid_spacing),) * 3
        if isinstance(grid_spacing, (int, float))
        else tuple(float(v) for v in grid_spacing)
    )
    dt = float(dt)
    widths = (
        (int(pml_width),) * 6
        if isinstance(pml_width, (int, np.integer))
        else tuple(int(v) for v in pml_width)
    )
    grid = Grid3D(eps.shape, widths, 1, alignment=8)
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

    lz = eps.shape[0] + widths[0] + widths[1] + 2
    ly = eps.shape[1] + widths[2] + widths[3] + 2
    lx = eps.shape[2] + widths[4] + widths[5] + 2

    src, rec, q = survey(grid, source_locations, receiver_locations, source_amplitudes, dtype)
    return {
        "grid": grid,
        "lz": lz,
        "ly": ly,
        "lx": lx,
        "ca": ca,
        "cb": cb,
        "db": db,
        "dca_deps": dca_deps,
        "dca_dsig": dca_dsig,
        "dcb_deps": dcb_deps,
        "dcb_dsig": dcb_dsig,
        "src": src,
        "rec": rec,
        "q": q,
        "dz": dz,
        "dy": dy,
        "dx": dx,
        "dt": dt,
        "receiver_stride": int(receiver_stride),
    }


def maxwell3d(
    epsilon_r,
    sigma,
    grid_spacing,
    dt,
    *,
    source_locations=None,
    receiver_locations=None,
    source_amplitudes=None,
    pml_width=6,
    receiver_stride=1,
    requires_grad=False,
    backend="auto",
    device=0,
    checkpoint_interval=None,
):
    """Run 3D Yee Maxwell forward (and optional adjoint) simulation on Ascend NPU."""
    if backend not in ("auto", "ascendc"):
        raise ValueError(f"Unsupported backend {backend!r} for maxwell3d; use 'auto' or 'ascendc'")
    if (
        isinstance(device, (bool, np.bool_))
        or not isinstance(device, (int, np.integer))
        or not 0 <= device < 2**31
    ):
        raise ValueError(
            f"device must be a non-negative int32 integer, got {device!r}"
        )
    device = int(device)
    p = prepare_maxwell3d(
        epsilon_r,
        sigma,
        grid_spacing,
        dt,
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
        checkpoint_fields=6,
        history_fields=6,
        replay_fields=6,
        interval=checkpoint_interval,
    )
    interval = plan.interval if requires_grad else 0
    return MaxwellResult(*native3d.forward(p, device, interval, requires_grad, plan))
