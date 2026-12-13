"""Order-2/4/6/8 3D scalar wave equation, six-face PML and discrete adjoint."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ..common.callback import ForwardCallback, validate_callback
from ..common.checkpoint import plan_3d, validate_sampling
from ..common.fd import validate_accuracy
from ..common.grid3d import Grid3D, spacing3d, survey, widths3d
from ..common.state import (
    export_state,
    prepare_state,
    scalar_state_names,
    validate_return_state,
)
from ..common.survey import prepare_acquisition
from .common import ScalarResult, _profiles


@dataclass
class Problem:
    grid: Grid3D
    coefficients: np.ndarray
    waves: np.ndarray
    sources: np.ndarray
    receivers: np.ndarray
    spacing: tuple
    device: int
    accuracy: int = 2
    sample_steps: int = 1
    callback: object = None
    checkpoint_interval: int = 0
    receiver_stride: int = 1
    initial_state: np.ndarray | None = field(default=None, repr=False)
    final_state: np.ndarray | None = field(default=None, repr=False)
    profiles_1d: tuple | None = field(default=None, repr=False)
    timings: dict = field(default_factory=dict, repr=False)


def prepare(
    velocity,
    spacing,
    dt,
    sources,
    receivers,
    waves,
    widths,
    frequency,
    vmax,
    backend,
    device,
    receiver_stride=1,
    accuracy=2,
    need_grad=True,
):
    if (
        isinstance(receiver_stride, (bool, np.bool_))
        or not isinstance(receiver_stride, (int, np.integer))
        or not 1 <= receiver_stride < 2**31
    ):
        raise ValueError(
            "receiver_stride must be a positive int32 number of solver steps"
        )
    radius = validate_accuracy(accuracy)
    dtype = (
        np.float64
        if backend == "cpu" and np.asarray(velocity).dtype == np.float64
        else np.float32
    )
    v = np.asarray(velocity, dtype=dtype)
    if v.ndim != 3 or min(v.shape) < 5:
        raise ValueError("velocity must be positive finite [nz,ny,nx], each side >=5")
    vmin = float(v.min())
    vmax_v = float(v.max())
    if not (np.isfinite(vmin) and np.isfinite(vmax_v) and vmin > 0.0):
        raise ValueError("velocity must be positive finite [nz,ny,nx], each side >=5")
    h = spacing3d(spacing)
    limit = 0.6 / (vmax_v * np.linalg.norm(1 / np.array(h)))
    if not np.isfinite(dt) or not 0 < dt <= limit:
        raise ValueError(f"dt exceeds 3D CFL limit {limit:.8g}")
    vmax = vmax_v if vmax is None else float(vmax)
    if (
        not np.isfinite(vmax)
        or vmax < vmax_v
        or not np.isfinite(frequency)
        or frequency <= 0
    ):
        raise ValueError("invalid max_velocity or pml_freq")
    grid = Grid3D(v.shape, widths3d(widths), radius, 8 if backend == "npu" else 1)
    src, rec, q = survey(grid, sources, receivers, waves, dtype)
    ve = grid.extend(v)
    max_width = max(w * h[i // 2] for i, w in enumerate(grid.widths))
    profiles_1d = tuple(
        _profiles(
            grid.logical[axis],
            *grid.widths[2 * axis : 2 * axis + 2],
            h[axis],
            dt,
            vmax,
            frequency,
            max_width,
            dtype,
            accuracy,
        )
        for axis in range(3)
    )
    if backend == "npu":
        coeff = np.zeros((2, *grid.padded), dtype=dtype)
        active = tuple(slice(radius, n - radius) for n in grid.logical)
        va = ve[active]
        c0 = coeff[(0, *active)]
        np.multiply(va, va, out=c0)
        c0 *= dtype(dt * dt)
        if need_grad:
            c1 = coeff[(1, *active)]
            np.multiply(va, dtype(2.0 * dt * dt), out=c1)
    else:
        coeff = np.zeros((12, *grid.padded), dtype=dtype)
        mask = coeff[11]
        mask[:] = grid.mask
        coeff[0] = (ve * dt) ** 2 * mask
        coeff[1] = 2 * ve * dt**2 * mask
        for axis, a in enumerate(profiles_1d):
            shape = [3, 1, 1, 1]
            shape[axis + 1] = grid.logical[axis]
            coeff[
                (
                    slice(2 + 3 * axis, 5 + 3 * axis),
                    *(slice(0, n) for n in grid.logical),
                )
            ] = a.reshape(shape)
    problem = Problem(
        grid,
        coeff,
        q,
        src,
        rec,
        h,
        device,
        accuracy=accuracy,
        receiver_stride=int(receiver_stride),
        profiles_1d=profiles_1d,
    )
    return problem


def scalar3d(
    velocity,
    grid_spacing,
    dt,
    *,
    source_amplitudes=None,
    source_locations=None,
    receiver_locations=None,
    accuracy=2,
    pml_width=10,
    pml_freq=25.0,
    max_velocity=None,
    backend="npu",
    device=0,
    requires_grad=False,
    checkpoint_interval=None,
    memory_budget_bytes=None,
    memory_reserve_bytes=0,
    receiver_stride=1,
    initial_state=None,
    return_state=False,
    nt=None,
    sample_steps=1,
    forward_callback=None,
    callback_frequency=1,
):
    """3D scalar: SI units, model/locations (z,y,x), records [shot,receiver,time].

    NPU-only FP32 solver. Exact adjoint: checkpoint_interval=None auto,
    0 full, positive segment length.
    PML profiles are fixed during differentiation. No implicit backend fallback.
    receiver_stride records u before every k-th solver update, starting at t=0.
    It does not change dt or source samples. Backward applies this sampler's exact
    transpose (zero residual at unsampled steps); no implicit antialias filter.
    initial_state/return_state continue all eight padded fields; returned arrays
    omit native row alignment. Each call treats its initial state as fixed.
    Optional acquisition and explicit nt follow scalar(); no amplitudes require nt.
    sample_steps approximates material gradients only. Compact sampled history
    and replay use the same global time grid; source gradients stay exact.
    """
    start = perf_counter()
    validate_return_state(return_state)
    callback_frequency = validate_callback(forward_callback, callback_frequency)
    sample_steps = validate_sampling(sample_steps)
    source_nt = (
        np.shape(source_amplitudes)[-1] if np.ndim(source_amplitudes) == 3 else None
    )
    source_amplitudes, source_locations, receiver_locations = prepare_acquisition(
        3, source_amplitudes, source_locations, receiver_locations, nt
    )

    if (
        backend != "npu"
        or isinstance(device, (bool, np.bool_))
        or not isinstance(device, (int, np.integer))
        or not 0 <= device < 2**31
    ):
        raise ValueError("invalid backend/device")
    p = prepare(
        velocity,
        grid_spacing,
        dt,
        source_locations,
        receiver_locations,
        source_amplitudes,
        pml_width,
        pml_freq,
        max_velocity,
        backend,
        device,
        receiver_stride,
        accuracy,
        need_grad=bool(requires_grad),
    )
    p.sample_steps = sample_steps
    names = scalar_state_names(3)
    p.callback = (
        ForwardCallback(
            forward_callback,
            callback_frequency,
            p.waves.shape[-1],
            dt,
            ("u", "u_prev"),
            (0, 1),
            p.grid.logical,
            accuracy // 2,
            p.grid.widths,
        )
        if forward_callback is not None
        else None
    )
    p.initial_state = prepare_state(
        initial_state,
        names,
        p.waves.shape[0],
        p.grid.logical,
        p.grid.padded,
        p.coefficients.dtype,
    )
    if return_state:
        p.final_state = np.empty(
            (8, p.waves.shape[0], *p.grid.padded), p.coefficients.dtype
        )
    p.timings["validation_prepare_seconds"] = perf_counter() - start
    plan = plan_3d(
        p,
        "scalar",
        requires_grad,
        checkpoint_interval,
        memory_budget_bytes,
        memory_reserve_bytes,
    )
    if (
        plan is not None
        and plan.interval != 0
        and checkpoint_interval is None
        and memory_budget_bytes is None
    ):
        from ..common.runtime import device_free_memory

        free_bytes = device_free_memory(p.device)
        if free_bytes is not None and (
            plan.full_peak_bytes + memory_reserve_bytes <= int(free_bytes * 0.8)
        ):
            plan = plan_3d(
                p,
                "scalar",
                requires_grad,
                0,
                memory_budget_bytes,
                memory_reserve_bytes,
            )
    p.checkpoint_interval = 0 if plan is None else plan.interval
    from .native3d import forward

    data = forward(p, requires_grad)
    out, u, compute, device_bytes, host_bytes, context = data
    output_start = perf_counter()
    result = ScalarResult(
        out.transpose(0, 2, 1).copy(),
        p.grid.crop(u),
        np.arange(0, p.waves.shape[-1], p.receiver_stride) * dt,
        backend,
        perf_counter() - start,
        compute,
        device_bytes,
        host_bytes,
        context,
        timings=p.timings,
    )
    result.timings["return_array_prepare_seconds"] = perf_counter() - output_start
    result._source_nt = source_nt
    result.storage_plan = plan
    if return_state:
        result.final_state = export_state(p.final_state, names, p.grid.logical)
    p.initial_state = p.final_state = p.callback = None
    return result
