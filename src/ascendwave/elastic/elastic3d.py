"""3D 4th-order staggered-grid elastic wave modelling on Ascend NPUs."""

import numpy as np

from ..common.checkpoint import plan_checkpoint
from ..common.grid3d import Grid3D, survey
from . import native3d
from .elastic2d import ElasticResult


def _sponge_1d(n, lo, hi, dtype):
    d = np.ones(n, dtype=np.float64)
    if lo > 0:
        dist = np.arange(lo, 0, -1, dtype=np.float64) / lo
        d[:lo] = np.exp(-0.015 * (dist ** 2))
    if hi > 0:
        dist = np.arange(1, hi + 1, dtype=np.float64) / hi
        d[n - hi :] = np.exp(-0.015 * (dist ** 2))
    return d.astype(dtype)


def prepare_elastic3d(
    lamb,
    mu,
    buoyancy,
    dz,
    dy,
    dx,
    dt,
    source_locations=None,
    receiver_locations=None,
    source_amplitudes=None,
    pml_width=6,
    receiver_stride=1,
    dtype=np.float32,
):
    lamb = np.asarray(lamb, dtype=dtype)
    mu = np.asarray(mu, dtype=dtype)
    buoyancy = np.asarray(buoyancy, dtype=dtype)
    if lamb.ndim != 3 or mu.shape != lamb.shape or buoyancy.shape != lamb.shape:
        raise ValueError("lamb, mu, buoyancy must be 3D arrays with the same shape")
    dz = float(dz)
    dy = float(dy)
    dx = float(dx)
    dt = float(dt)
    widths = (int(pml_width),) * 6 if isinstance(pml_width, (int, np.integer)) else tuple(int(x) for x in pml_width)
    grid = Grid3D(lamb.shape, widths, 2, alignment=8)
    nz, ny, pitch = grid.padded
    lz, ly, lx = grid.logical

    lamb_p = grid.extend(lamb).astype(dtype)
    mu_p = grid.extend(mu).astype(dtype)
    b_p = grid.extend(buoyancy).astype(dtype)

    bz_p = np.zeros((nz, ny, pitch), dtype=dtype)
    bz_p[: lz - 1, :ly, :lx] = 0.5 * (b_p[: lz - 1, :ly, :lx] + b_p[1:lz, :ly, :lx])
    bz_p[lz - 1, :ly, :lx] = b_p[lz - 1, :ly, :lx]

    by_p = np.zeros((nz, ny, pitch), dtype=dtype)
    by_p[:lz, : ly - 1, :lx] = 0.5 * (b_p[:lz, : ly - 1, :lx] + b_p[:lz, 1:ly, :lx])
    by_p[:lz, ly - 1, :lx] = b_p[:lz, ly - 1, :lx]

    bx_p = np.zeros((nz, ny, pitch), dtype=dtype)
    bx_p[:lz, :ly, : lx - 1] = 0.5 * (b_p[:lz, :ly, : lx - 1] + b_p[:lz, :ly, 1:lx])
    bx_p[:lz, :ly, lx - 1] = b_p[:lz, :ly, lx - 1]

    muzy_p = np.zeros((nz, ny, pitch), dtype=dtype)
    muzy_p[: lz - 1, : ly - 1, :lx] = 0.25 * (
        mu_p[: lz - 1, : ly - 1, :lx]
        + mu_p[1:lz, : ly - 1, :lx]
        + mu_p[: lz - 1, 1:ly, :lx]
        + mu_p[1:lz, 1:ly, :lx]
    )
    muzy_p[lz - 1, :ly, :lx] = mu_p[lz - 1, :ly, :lx]
    muzy_p[:lz, ly - 1, :lx] = mu_p[:lz, ly - 1, :lx]

    muzx_p = np.zeros((nz, ny, pitch), dtype=dtype)
    muzx_p[: lz - 1, :ly, : lx - 1] = 0.25 * (
        mu_p[: lz - 1, :ly, : lx - 1]
        + mu_p[1:lz, :ly, : lx - 1]
        + mu_p[: lz - 1, :ly, 1:lx]
        + mu_p[1:lz, :ly, 1:lx]
    )
    muzx_p[lz - 1, :ly, :lx] = mu_p[lz - 1, :ly, :lx]
    muzx_p[:lz, :ly, lx - 1] = mu_p[:lz, :ly, lx - 1]

    muyx_p = np.zeros((nz, ny, pitch), dtype=dtype)
    muyx_p[:lz, : ly - 1, : lx - 1] = 0.25 * (
        mu_p[:lz, : ly - 1, : lx - 1]
        + mu_p[:lz, 1:ly, : lx - 1]
        + mu_p[:lz, : ly - 1, 1:lx]
        + mu_p[:lz, 1:ly, 1:lx]
    )
    muyx_p[:lz, ly - 1, :lx] = mu_p[:lz, ly - 1, :lx]
    muyx_p[:lz, :ly, lx - 1] = mu_p[:lz, :ly, lx - 1]

    damp_z = _sponge_1d(lz, widths[0], widths[1], dtype)
    damp_y = _sponge_1d(ly, widths[2], widths[3], dtype)
    damp_x_l = _sponge_1d(lx, widths[4], widths[5], dtype)
    damp_x = np.ones(pitch, dtype=dtype)
    damp_x[:lx] = damp_x_l
    profiles = np.concatenate([damp_z, damp_y, damp_x]).astype(dtype)

    src_flat, rec_flat, q = survey(grid, source_locations, receiver_locations, source_amplitudes, dtype)
    shots, ns, nt = q.shape
    nr = rec_flat.shape[1]
    sample_steps = (nt + receiver_stride - 1) // receiver_stride

    return {
        "grid": grid,
        "widths": widths,
        "lamb": lamb_p,
        "mu": mu_p,
        "muzy": muzy_p,
        "muzx": muzx_p,
        "muyx": muyx_p,
        "bz": bz_p,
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
        "dz": dz,
        "dy": dy,
        "dx": dx,
        "dt": dt,
        "receiver_stride": receiver_stride,
        "sample_steps": sample_steps,
    }


def elastic3d(
    lamb,
    mu,
    buoyancy,
    grid_spacing,
    dt,
    source_amplitudes=None,
    source_locations=None,
    receiver_locations=None,
    pml_width=6,
    receiver_stride=1,
    requires_grad=False,
    checkpoint_interval=None,
    device=0,
    backend="auto",
):
    """Run 3D 4th-order staggered-grid elastic wave propagation on Ascend NPU."""
    if backend not in ("auto", "ascendc"):
        raise ValueError(f"Unsupported backend {backend!r} for elastic3d; use 'auto' or 'ascendc'")
    dz, dy, dx = (
        (float(grid_spacing),) * 3
        if np.ndim(grid_spacing) == 0
        else tuple(float(x) for x in grid_spacing)
    )
    p = prepare_elastic3d(
        lamb, mu, buoyancy, dz, dy, dx, dt,
        source_locations=source_locations,
        receiver_locations=receiver_locations,
        source_amplitudes=source_amplitudes,
        pml_width=pml_width,
        receiver_stride=receiver_stride,
        dtype=np.float32,
    )
    ckpt_plan = None
    ckpt = 0
    if requires_grad:
        nz, ny, pitch = p["grid"].padded
        state_bytes = p["shots"] * nz * ny * pitch * 4
        ckpt_plan = plan_checkpoint(
            steps=p["nt"],
            state_bytes=state_bytes,
            checkpoint_fields=9,
            history_fields=9,
            replay_fields=9,
            interval=checkpoint_interval,
        )
        ckpt = ckpt_plan.interval

    receivers, vz_final, compute_s, dev_bytes, ctx = native3d.run_forward(
        p, device=device, requires_grad=requires_grad, checkpoint=ckpt,
    )
    time_axis = np.arange(p["sample_steps"], dtype=np.float32) * np.float32(dt * receiver_stride)
    return ElasticResult(
        receivers=receivers,
        vy_final=vz_final,
        time=time_axis,
        backend="ascendc",
        requires_grad=requires_grad,
        compute_seconds=compute_s,
        device_bytes=dev_bytes,
        _context=ctx,
        checkpoint_plan=ckpt_plan,
    )
