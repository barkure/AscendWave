"""Exact segment replay and device-free memory planning."""

from dataclasses import dataclass
from math import prod

import numpy as np

from .grid2d import profile_layout


@dataclass(frozen=True)
class CheckpointPlan:
    interval: int  # 0 = full history
    steps: int
    state_bytes: int  # one field, all shots, including padding
    checkpoint_fields: int
    history_fields: int
    checkpoint_bytes: int
    segment_history_bytes: int
    replay_workspace_bytes: int
    estimated_peak_bytes: int  # native solver allocations, forward/backward maximum
    full_peak_bytes: int
    sample_steps: int = 1

    @property
    def mode(self):
        return "checkpoint" if self.interval else "full"

    @property
    def retained_history_bytes(self):
        return self.checkpoint_bytes + self.segment_history_bytes


def _positive_int(name, value, zero=False):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or value < (0 if zero else 1)
    ):
        raise ValueError(
            f"{name} must be a {'nonnegative' if zero else 'positive'} integer"
        )
    return int(value)


def plan_checkpoint(
    *,
    steps,
    state_bytes,
    checkpoint_fields,
    history_fields,
    replay_fields,
    fixed_bytes=0,
    forward_bytes=0,
    backward_bytes=0,
    interval=None,
    budget_bytes=None,
    reserve_bytes=0,
    sample_steps=1,
    checkpoint_initial=True,
):
    """Choose the smallest native allocation peak without querying any device.

    fixed_bytes is live across both passes; forward/backward_bytes are extra
    pass-specific allocations. Replay fields are extra to backward's workspace.
    None selects auto (including full-storage fallback); 0 forces full; positive
    values force exact replay segments. The final segment may be shorter.
    sample_steps compacts material history; replay always uses global time phase.
    checkpoint_initial=False omits the t=0 snapshot for a known zero initial state.
    """
    if not isinstance(checkpoint_initial, bool):
        raise ValueError("checkpoint_initial must be bool")
    steps = _positive_int("steps", steps)
    sample_steps = _positive_int("sample_steps", sample_steps)
    state_bytes = _positive_int("state_bytes", state_bytes)
    checkpoint_fields = _positive_int("checkpoint_fields", checkpoint_fields)
    history_fields = _positive_int("history_fields", history_fields)
    replay_fields = _positive_int("replay_fields", replay_fields, True)
    for name, value in (
        ("fixed_bytes", fixed_bytes),
        ("forward_bytes", forward_bytes),
        ("backward_bytes", backward_bytes),
        ("reserve_bytes", reserve_bytes),
    ):
        _positive_int(name, value, True)
    if budget_bytes is not None:
        budget_bytes = _positive_int("budget_bytes", budget_bytes)
    full = (
        fixed_bytes
        + ((steps + sample_steps - 1) // sample_steps) * history_fields * state_bytes
        + max(forward_bytes, backward_bytes)
    )

    def make(k):
        ckpt = (
            ((steps - 1) // k + int(checkpoint_initial))
            * checkpoint_fields
            * state_bytes
            if k
            else 0
        )
        hist = (
            ((min(k, steps) if k else steps) + sample_steps - 1)
            // sample_steps
            * history_fields
            * state_bytes
        )
        replay = replay_fields * state_bytes if k else 0
        peak = fixed_bytes + ckpt + hist + max(forward_bytes, backward_bytes + replay)
        return CheckpointPlan(
            k,
            steps,
            state_bytes,
            checkpoint_fields,
            history_fields,
            ckpt,
            hist,
            replay,
            peak,
            full,
            sample_steps,
        )

    if interval is not None:
        interval = min(_positive_int("checkpoint_interval", interval, True), steps)
        result = make(interval)
    elif budget_bytes is not None and full + reserve_bytes <= budget_bytes:
        # Full history fits inside the explicit memory budget: avoid unnecessary replay.
        result = make(0)
    else:
        result = make(0)
        # ceil(steps/k) is constant on intervals. Only each interval's first k
        # can minimise storage; enumerate O(sqrt(steps)) candidates exactly.
        k = 1
        while k <= steps:
            candidate = make(k)
            if candidate.estimated_peak_bytes < result.estimated_peak_bytes:
                result = candidate
            quotient = (steps - 1) // k
            k = (steps - 1) // quotient + 1 if quotient else steps + 1
    if (
        budget_bytes is not None
        and result.estimated_peak_bytes + reserve_bytes > budget_bytes
    ):
        raise MemoryError(
            f"{result.mode} needs {result.estimated_peak_bytes} solver bytes plus "
            f"{reserve_bytes} reserved bytes, budget is {budget_bytes}; "
            "reduce shots or explicitly change storage/budget (resolution is unchanged)"
        )
    return result


def plan_3d(p, physics, requires_grad, interval, budget, reserve):
    """Match the native allocation lifetimes, including receiver/source buffers."""
    shots, ns, nt = p.waves.shape
    nr = p.receivers.shape[1]
    # CPU uses its own dtype/layout for history; this is not a Python RSS limit.
    itemsize = p.coefficients.dtype.itemsize
    state = shots * prod(p.grid.padded) * itemsize
    source = shots * ns * nt * itemsize
    nout = (nt - 1) // getattr(p, "receiver_stride", 1) + 1
    records = shots * nr * nout * itemsize
    aligned_records = shots * ((nout * nr + 15) // 16) * 16 * itemsize
    aligned_source = shots * ((nt * ns + 15) // 16) * 16 * itemsize
    live = 15 if physics == "scalar" else 21
    coefficient_bytes = (
        18 * prod(p.grid.padded) * itemsize
        if physics == "scalar"
        else p.coefficients.nbytes
    )
    fixed = (
        coefficient_bytes
        + source
        + p.sources.nbytes
        + p.receivers.nbytes
        + live * state
    )
    backward = (
        state + records + aligned_source
        if physics == "scalar"
        else 3 * state + records + aligned_source
    )
    if not requires_grad:
        # Still validate requested options so misspelled/invalid values are not ignored.
        if interval is not None:
            _positive_int("checkpoint_interval", interval, True)
        _positive_int("reserve_bytes", reserve, True)
        if budget is not None:
            _positive_int("budget_bytes", budget)
            if fixed + aligned_records + reserve > budget:
                raise MemoryError(
                    "forward buffers exceed memory budget; reduce shots explicitly"
                )
        return None
    return plan_checkpoint(
        steps=nt,
        state_bytes=state,
        checkpoint_fields=8 if physics == "scalar" else 18,
        history_fields=1 if physics == "scalar" else 6,
        replay_fields=live,
        fixed_bytes=fixed,
        forward_bytes=aligned_records,
        backward_bytes=backward,
        interval=interval,
        budget_bytes=budget,
        reserve_bytes=reserve,
        sample_steps=getattr(p, "sample_steps", 1),
        checkpoint_initial=(
            p.initial_state is not None if physics == "scalar" else True
        ),
    )


# Saved at a checkpoint: u, u_prev, psi_y, psi_x, zeta_y, zeta_x.
# Live during a step: those six, plus u_next and the rotated psi/zeta pair on each axis.
SCALAR2D_CHECKPOINT_FIELDS = 6
SCALAR2D_LIVE_FIELDS = 11


def plan_2d(p, requires_grad, interval, budget, reserve):
    """Match the 2D scalar lifetimes: six saved fields and eleven live fields."""
    shots, ns, nt = p.waves.shape
    nr = p.receivers.shape[1]
    itemsize = p.coefficients.dtype.itemsize
    state = shots * prod(p.grid.padded) * itemsize
    source = shots * ns * nt * itemsize
    nout = (nt - 1) // getattr(p, "receiver_stride", 1) + 1
    records = shots * nr * nout * itemsize
    aligned_records = shots * ((nout * nr + 15) // 16) * 16 * itemsize
    aligned_source = shots * ((nt * ns + 15) // 16) * 16 * itemsize
    # Two material volumes plus the packed one-dimensional PML profiles.
    ny, pitch = p.grid.padded
    _, profile_floats = profile_layout(ny, pitch)
    coefficient_bytes = (2 * prod(p.grid.padded) + profile_floats) * itemsize
    fixed = (
        coefficient_bytes
        + source
        + p.sources.nbytes
        + p.receivers.nbytes
        + SCALAR2D_LIVE_FIELDS * state
    )
    backward = state + records + aligned_source
    if not requires_grad:
        if interval is not None:
            _positive_int("checkpoint_interval", interval, True)
        _positive_int("reserve_bytes", reserve, True)
        if budget is not None:
            _positive_int("budget_bytes", budget)
            if fixed + aligned_records + reserve > budget:
                raise MemoryError(
                    "forward buffers exceed memory budget; reduce shots explicitly"
                )
        return None
    return plan_checkpoint(
        steps=nt,
        state_bytes=state,
        checkpoint_fields=SCALAR2D_CHECKPOINT_FIELDS,
        history_fields=1,
        replay_fields=SCALAR2D_LIVE_FIELDS,
        fixed_bytes=fixed,
        forward_bytes=aligned_records,
        backward_bytes=backward,
        interval=interval,
        budget_bytes=budget,
        reserve_bytes=reserve,
        sample_steps=getattr(p, "sample_steps", 1),
        checkpoint_initial=p.initial_state is not None,
    )


def validate_sampling(sample_steps):
    sample_steps = _positive_int("sample_steps", sample_steps)
    if sample_steps >= 2**31:
        raise ValueError("sample_steps must fit int32")
    return sample_steps
