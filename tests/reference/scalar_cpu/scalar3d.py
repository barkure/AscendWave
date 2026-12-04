"""Test-only NumPy reference, extracted from the previously verified scalar implementation."""

from time import perf_counter

import numpy as np

from ascendwave.common.callback import ForwardCallback, validate_callback
from ascendwave.common.checkpoint import plan_3d, validate_sampling
from ascendwave.common.fd import diff as _diff
from ascendwave.common.state import (
    export_state,
    prepare_state,
    scalar_state_names,
    validate_return_state,
)
from ascendwave.common.survey import prepare_acquisition
from ascendwave.common.survey import scatter_add as _scatter
from ascendwave.scalar.common import ScalarResult
from ascendwave.scalar.scalar3d import prepare
from reference.checkpoint import SegmentHistory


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
            raise RuntimeError("closed scalar3d context")
        c, dv, mask = (p.coefficients[0], p.coefficients[1], p.coefficients[11])
        shape = (p.waves.shape[0], *c.shape)
        u, prev, gv = (np.zeros(shape, c.dtype) for _ in range(3))
        psi = [np.zeros(shape, c.dtype) for _ in range(3)]
        zeta = [np.zeros(shape, c.dtype) for _ in range(3)]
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
    c, dv, mask = (p.coefficients[0], p.coefficients[1], p.coefficients[11])
    u, prev, *memories = state
    psi, zeta = (memories[:3], memories[3:])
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
        [np.zeros(shape, p.coefficients.dtype) for _ in range(8)]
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
    """3D scalar: SI units, model/locations (z,y,x), records [shot,receiver,time].

    NPU uses FP32; CPU also supports FP64. Exact adjoint: checkpoint_interval=None auto, 0 full, positive segment length.
    PML profiles are fixed during differentiation. No implicit backend fallback.
    receiver_stride records u before every k-th solver update, starting at t=0.
    It does not change dt or source samples. Backward applies this sampler's exact
    transpose (zero residual at unsampled steps); no implicit antialias filter.
    initial_state/return_state continue all eight padded fields; returned arrays
    omit native row alignment. Each call treats its initial state as fixed.
    Optional acquisition and explicit nt follow scalar(); no amplitudes require nt.
    sample_steps approximates material gradients only. CPU/NPU compact sampled
    history and replay on the same global time grid; source gradients stay exact.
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
