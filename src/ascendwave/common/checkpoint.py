"""Exact segment replay and device-free memory planning."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import floor, fsum, isfinite, prod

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


def _as_sequence(name, value):
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence")
    try:
        return tuple(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a sequence") from exc


@dataclass(frozen=True)
class ShotShardPlan:
    rank: int
    device: int
    shot_start: int
    shot_stop: int
    num_shots: int
    plan: CheckpointPlan | None

    @property
    def shot_slice(self) -> slice:
        return slice(self.shot_start, self.shot_stop)

    @property
    def active(self) -> bool:
        return self.num_shots > 0


@dataclass(frozen=True)
class DistributedCheckpointPlan:
    total_shots: int
    active_ranks: int
    world_size: int
    shards: tuple[ShotShardPlan, ...]
    max_peak_bytes: int
    aggregate_peak_bytes: int


def partition_shots(
    total_shots: int,
    world_size: int,
    *,
    weights: Sequence[float] | None = None,
) -> tuple[slice, ...]:
    """Split ``total_shots`` into ``world_size`` contiguous slices.

    Unweighted partitions differ by at most one shot, placing larger shards on
    lower ranks. Weighted partitions use the largest-remainder method with
    strictly positive finite weights. When ``total_shots < world_size``,
    trailing inactive ranks receive empty ``slice(end, end)`` entries.
    """
    total = _positive_int("total_shots", total_shots)
    size = _positive_int("world_size", world_size)
    if weights is None:
        base, rem = divmod(total, size)
        counts = [base + (1 if rank < rem else 0) for rank in range(size)]
    else:
        raw = _as_sequence("weights", weights)
        if len(raw) != size:
            raise ValueError("weights length must match world_size")
        parsed = []
        for idx, item in enumerate(raw):
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"weights[{idx}] must be a positive finite number")
            val = float(item)
            if not isfinite(val) or val <= 0.0:
                raise ValueError(f"weights[{idx}] must be a positive finite number")
            parsed.append(val)
        max_weight = max(parsed)
        scaled = [val / max_weight for val in parsed]
        weight_sum = fsum(scaled)
        exact = [total * (val / weight_sum) for val in scaled]
        counts = [int(floor(val)) for val in exact]
        remainder = total - sum(counts)
        if remainder > 0:
            order = sorted(
                range(size),
                key=lambda i: (-(exact[i] - counts[i]), -scaled[i], i),
            )
            for idx in order[:remainder]:
                counts[idx] += 1
        elif remainder < 0:
            order = sorted(
                (i for i in range(size) if counts[i] > 0),
                key=lambda i: (exact[i] - counts[i], scaled[i], -i),
            )
            for idx in order[:-remainder]:
                counts[idx] -= 1

    slices = []
    offset = 0
    for count in counts:
        stop = offset + count
        slices.append(slice(offset, stop))
        offset = stop
    return tuple(slices)


def plan_distributed_checkpoint(
    total_shots: int,
    plan_for_shots: Callable[[int, int | None, int | None], CheckpointPlan | None],
    *,
    devices: Sequence[int] | None = None,
    world_size: int | None = None,
    budgets: Sequence[int | None] | None = None,
    weights: Sequence[float] | None = None,
    interval: int | None = None,
) -> DistributedCheckpointPlan:
    """Jointly partition shots across devices and run per-shard planning.

    Calls ``plan_for_shots(num_shots, budget_bytes, interval)`` for each active
    rank where ``num_shots > 0``. Inactive ranks receive ``plan=None``.
    """
    total = _positive_int("total_shots", total_shots)
    if not callable(plan_for_shots):
        raise TypeError("plan_for_shots must be callable")
    if devices is None and world_size is None:
        raise ValueError("either devices or world_size must be provided")
    if devices is not None:
        raw_devices = _as_sequence("devices", devices)
        if not raw_devices:
            raise ValueError("devices must not be empty")
        device_tuple = tuple(
            _positive_int(f"devices[{idx}]", dev, zero=True)
            for idx, dev in enumerate(raw_devices)
        )
        if len(set(device_tuple)) != len(device_tuple):
            raise ValueError("devices must not contain duplicates")
        if world_size is not None:
            size = _positive_int("world_size", world_size)
            if len(device_tuple) != size:
                raise ValueError("devices length must match world_size")
        else:
            size = len(device_tuple)
    else:
        size = _positive_int("world_size", world_size)
        device_tuple = tuple(range(size))

    if budgets is None:
        budget_tuple = (None,) * size
    else:
        raw_budgets = _as_sequence("budgets", budgets)
        if len(raw_budgets) != size:
            raise ValueError("budgets length must match world_size")
        budget_tuple = tuple(
            None if item is None else _positive_int(f"budgets[{idx}]", item)
            for idx, item in enumerate(raw_budgets)
        )

    if interval is not None:
        interval = _positive_int("checkpoint_interval", interval, zero=True)

    slices = partition_shots(total, size, weights=weights)
    shards = []
    for rank, (dev, sl, budget) in enumerate(
        zip(device_tuple, slices, budget_tuple, strict=True)
    ):
        num_shots = sl.stop - sl.start
        plan = None if num_shots == 0 else plan_for_shots(num_shots, budget, interval)
        shards.append(
            ShotShardPlan(
                rank=rank,
                device=dev,
                shot_start=sl.start,
                shot_stop=sl.stop,
                num_shots=num_shots,
                plan=plan,
            )
        )

    shard_tuple = tuple(shards)
    active_ranks = sum(1 for shard in shard_tuple if shard.num_shots > 0)
    peaks = [
        shard.plan.estimated_peak_bytes for shard in shard_tuple if shard.plan is not None
    ]
    return DistributedCheckpointPlan(
        total_shots=total,
        active_ranks=active_ranks,
        world_size=size,
        shards=shard_tuple,
        max_peak_bytes=max(peaks, default=0),
        aggregate_peak_bytes=sum(peaks),
    )
