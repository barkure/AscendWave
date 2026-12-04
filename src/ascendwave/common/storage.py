"""Explicit memory estimates: never downsample a model to fit a budget."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BatchPlan:
    shots: int
    batch_size: int
    shared_bytes: int
    bytes_per_shot: int

    @property
    def batches(self):
        return tuple(
            slice(i, min(i + self.batch_size, self.shots))
            for i in range(0, self.shots, self.batch_size)
        )

    @property
    def peak_bytes(self):
        return self.shared_bytes + self.batch_size * self.bytes_per_shot


def plan_batches(shots, *, budget_bytes, shared_bytes, bytes_per_shot, reserve_bytes=0):
    """Budget must include caller-defined history/output/workspace requirements.

    Reserve explicitly accounts for runtime overhead or unrelated allocations.
    This function does not query a device, allocate buffers or change resolution.
    """
    values = (shots, budget_bytes, shared_bytes, bytes_per_shot, reserve_bytes)
    if any(not isinstance(v, int) or isinstance(v, bool) for v in values):
        raise ValueError("counts and byte budgets must be integers")
    if (
        shots < 1
        or budget_bytes < 1
        or bytes_per_shot < 1
        or min(shared_bytes, reserve_bytes) < 0
    ):
        raise ValueError("invalid memory budget")
    available = budget_bytes - reserve_bytes - shared_bytes
    batch = min(shots, available // bytes_per_shot)
    if batch < 1:
        raise MemoryError(
            "one shot does not fit; reduce storage or increase budget explicitly"
        )
    return BatchPlan(shots, batch, shared_bytes, bytes_per_shot)
