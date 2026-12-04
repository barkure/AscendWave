"""Test-only NumPy reference for the 2D constant-density scalar wave equation.

Not a product backend. The step and its discrete adjoint use the same PML
profiles and finite-difference coefficients as the 3D reference, on y and x
only. A checkpoint stores six fields (u, u_prev, psi_y, psi_x, zeta_y,
zeta_x). The memory plan counts eleven live fields, including the rotated
copies a device step keeps beside those six.
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ascendwave.common.callback import ForwardCallback, validate_callback
from ascendwave.common.checkpoint import plan_2d, validate_sampling
from ascendwave.common.fd import diff as _diff
from ascendwave.common.fd import validate_accuracy
from ascendwave.common.grid2d import Grid2D, spacing2d, survey, widths2d
from ascendwave.common.state import (
    export_state,
    prepare_state,
    scalar_state_names,
    validate_return_state,
)
from ascendwave.common.survey import prepare_acquisition
from ascendwave.common.survey import scatter_add as _scatter
from ascendwave.scalar.common import ScalarResult, _profiles
from reference.checkpoint import SegmentHistory

_STATE_FIELDS = 6
_MASK = 8


@dataclass
class Problem:
    grid: Grid2D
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
    if v.ndim != 2 or min(v.shape) < 5:
        raise ValueError("velocity must be positive finite [ny,nx], each side >=5")
    vmin = float(v.min())
    vmax_v = float(v.max())
    if not (np.isfinite(vmin) and np.isfinite(vmax_v) and vmin > 0.0):
        raise ValueError("velocity must be positive finite [ny,nx], each side >=5")
    h = spacing2d(spacing)
    limit = 0.6 / (vmax_v * np.linalg.norm(1 / np.array(h)))
    if not np.isfinite(dt) or not 0 < dt <= limit:
        raise ValueError(f"dt exceeds 2D CFL limit {limit:.8g}")
    vmax = vmax_v if vmax is None else float(vmax)
    if (
        not np.isfinite(vmax)
        or vmax < vmax_v
        or not np.isfinite(frequency)
        or frequency <= 0
    ):
        raise ValueError("invalid max_velocity or pml_freq")
    grid = Grid2D(v.shape, widths2d(widths), radius, 1)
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
        for axis in range(2)
    )
    coeff = np.zeros((9, *grid.padded), dtype=dtype)
    mask = coeff[_MASK]
    mask[:] = grid.mask
    coeff[0] = (ve * dt) ** 2 * mask
    coeff[1] = 2 * ve * dt**2 * mask
    for axis, profile in enumerate(profiles_1d):
        shape = [3, 1, 1]
        shape[axis + 1] = grid.logical[axis]
        coeff[
            (
                slice(2 + 3 * axis, 5 + 3 * axis),
                *(slice(0, n) for n in grid.logical),
            )
        ] = profile.reshape(shape)
    return Problem(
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


class Context:
    def __init__(self, p, history):
        self.p, self.history = (p, history)

    def close(self):
        if self.history is not None:
            self.history.close()
            self.history = None

    def backward(self, gradient):
        p = self.p
        if self.history is None:
            raise RuntimeError("closed scalar2d context")
        c, dv, mask = (p.coefficients[0], p.coefficients[1], p.coefficients[_MASK])
        shape = (p.waves.shape[0], *c.shape)
        u, prev, gv = (np.zeros(shape, c.dtype) for _ in range(3))
        psi = [np.zeros(shape, c.dtype) for _ in range(2)]
        zeta = [np.zeros(shape, c.dtype) for _ in range(2)]
        gq = np.zeros_like(p.waves)
        for t, saved in self.history.reverse():
            if saved is not None:
                gv += u * saved * p.sample_steps
            bar = np.take_along_axis(u.reshape(shape[0], -1), p.sources, axis=1)
            gq[..., t] = -c.ravel()[p.sources] * bar
            _scatter(gv, p.sources, -dv.ravel()[p.sources] * p.waves[..., t] * bar)
            summed = np.zeros_like(u)
            for axis, h in enumerate(p.spacing):
                a, b, db = p.coefficients[2 + 3 * axis : 5 + 3 * axis]
                hb = ((1 + b) * c * u + b * zeta[axis]) * mask
                summed += _diff(
                    (1 + b) * hb * mask, axis + 1, h, 2, p.accuracy
                ) - _diff((db * hb + b * psi[axis]) * mask, axis + 1, h, 1, p.accuracy)
                psi[axis] = (
                    a * (psi[axis] - _diff(hb, axis + 1, h, 1, p.accuracy)) * mask
                )
                zeta[axis] = a * (c * u + zeta[axis]) * mask
            nxt = (2 * u - prev + summed) * mask
            if t % p.receiver_stride == 0:
                _scatter(nxt, p.receivers, gradient[:, t // p.receiver_stride])
            prev, u = (u, nxt)
        return (p.grid.fold(gv.sum(axis=0)), gq)


def _step(p, state, t, capture):
    c, dv, mask = (p.coefficients[0], p.coefficients[1], p.coefficients[_MASK])
    u, prev, *memories = state
    psi, zeta = (memories[:2], memories[2:])
    summed = np.zeros_like(u)
    for axis, h in enumerate(p.spacing):
        a, b, db = p.coefficients[2 + 3 * axis : 5 + 3 * axis]
        d1, d2 = (
            _diff(u, axis + 1, h, 1, p.accuracy),
            _diff(u, axis + 1, h, 2, p.accuracy),
        )
        temp = (1 + b) * d2 + db * d1 + _diff(a * psi[axis], axis + 1, h, 1, p.accuracy)
        summed += (1 + b) * temp + a * zeta[axis]
        psi[axis] = (b * d1 + a * psi[axis]) * mask
        zeta[axis] = (b * temp + a * zeta[axis]) * mask
    saved = dv * summed if capture else None
    nxt = (c * summed + 2 * u - prev) * mask
    _scatter(nxt, p.sources, -c.ravel()[p.sources] * p.waves[..., t])
    return ([nxt, u, *psi, *zeta], saved)


def cpu(p, requires_grad, plan):
    shape = (p.waves.shape[0], *p.grid.padded)
    state = (
        [np.zeros(shape, p.coefficients.dtype) for _ in range(_STATE_FIELDS)]
        if p.initial_state is None
        else [a.copy() for a in p.initial_state]
    )
    nt = p.waves.shape[-1]
    out = np.empty(
        (shape[0], (nt - 1) // p.receiver_stride + 1, p.receivers.shape[1]),
        p.coefficients.dtype,
    )
    history = (
        SegmentHistory(
            plan, shape, state, lambda state, t, capture: _step(p, state, t, capture)
        )
        if requires_grad
        else None
    )
    start = perf_counter()
    for t in range(nt):
        if p.callback is not None:
            p.callback(t, state)
        if t % p.receiver_stride == 0:
            out[:, t // p.receiver_stride] = np.take_along_axis(
                state[0].reshape(shape[0], -1), p.receivers, axis=1
            )
        if history is not None:
            history.before_step(t, state)
        state, saved = _step(
            p,
            state,
            t,
            requires_grad and (not plan.interval) and (t % p.sample_steps == 0),
        )
        if history is not None:
            history.save(t, saved)
    if p.final_state is not None:
        p.final_state[:] = state
    return (
        out,
        state[0],
        perf_counter() - start,
        0,
        0 if history is None else history.nbytes,
        Context(p, history) if history is not None else None,
    )


def scalar2d(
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
    backend="cpu",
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
    """2D scalar reference: SI units, model/locations (y,x), records [shot,receiver,time]."""
    start = perf_counter()
    validate_return_state(return_state)
    callback_frequency = validate_callback(forward_callback, callback_frequency)
    sample_steps = validate_sampling(sample_steps)
    source_nt = (
        np.shape(source_amplitudes)[-1] if np.ndim(source_amplitudes) == 3 else None
    )
    source_amplitudes, source_locations, receiver_locations = prepare_acquisition(
        2, source_amplitudes, source_locations, receiver_locations, nt
    )
    if (
        backend != "cpu"
        or not isinstance(device, (int, np.integer))
        or (not 0 <= device < 2**31)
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
    )
    p.sample_steps = sample_steps
    names = scalar_state_names(2)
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
            (_STATE_FIELDS, p.waves.shape[0], *p.grid.padded), p.coefficients.dtype
        )
    p.timings["validation_prepare_seconds"] = perf_counter() - start
    plan = plan_2d(
        p,
        requires_grad,
        checkpoint_interval,
        memory_budget_bytes,
        memory_reserve_bytes,
    )
    p.checkpoint_interval = 0 if plan is None else plan.interval
    data = cpu(p, requires_grad, plan)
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
