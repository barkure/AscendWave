"""Test-only NumPy checkpoint replay reference."""

import numpy as np


class SegmentHistory:
    """CPU oracle of exact checkpoint replay; never changes global source times."""

    def __init__(self, plan, history_shape, state, step):
        self.plan, self.step = plan, step
        capacity = (
            (plan.interval or plan.steps) + plan.sample_steps - 1
        ) // plan.sample_steps
        self.history = np.empty((capacity, *history_shape), state[0].dtype)
        self.state_shape, self.dtype = state[0].shape, state[0].dtype
        self.checkpoints = None
        self.has_initial = False
        if plan.interval:
            snapshot_bytes = len(state) * state[0].nbytes
            slots, remainder = divmod(plan.checkpoint_bytes, snapshot_bytes)
            if remainder or slots not in (
                (plan.steps - 1) // plan.interval,
                (plan.steps - 1) // plan.interval + 1,
            ):
                raise ValueError(
                    "checkpoint plan does not match reference state layout"
                )
            self.has_initial = slots == (plan.steps - 1) // plan.interval + 1
            if not self.has_initial and any(np.any(a) for a in state):
                raise ValueError("nonzero initial state requires a retained checkpoint")
            self.checkpoints = np.empty(
                (slots, len(state), *self.state_shape), self.dtype
            )

    @property
    def nbytes(self):
        return self.history.nbytes + (
            0 if self.checkpoints is None else self.checkpoints.nbytes
        )

    def before_step(self, t, state):
        k = self.plan.interval
        if k and t % k == 0 and (t > 0 or self.has_initial):
            slot = t // k - int(not self.has_initial)
            for i, a in enumerate(state):
                self.checkpoints[slot, i] = a

    def save(self, t, values):
        if not self.plan.interval and t % self.plan.sample_steps == 0:
            self.history[t // self.plan.sample_steps] = values

    def reverse(self):
        if self.history is None:
            raise RuntimeError("closed checkpoint history")
        k, stride = self.plan.interval, self.plan.sample_steps
        if not k:
            for t in range(self.plan.steps - 1, -1, -1):
                yield t, self.history[t // stride] if t % stride == 0 else None
            return
        for begin in range(((self.plan.steps - 1) // k) * k, -1, -k):
            if begin == 0 and not self.has_initial:
                state = [
                    np.zeros(self.state_shape, self.dtype)
                    for _ in range(self.plan.checkpoint_fields)
                ]
            else:
                state = [
                    a.copy()
                    for a in self.checkpoints[begin // k - int(not self.has_initial)]
                ]
            end = min(begin + k, self.plan.steps)
            first = (begin + stride - 1) // stride
            for t in range(begin, end):
                sampled = t % stride == 0
                state, values = self.step(state, t, sampled)
                if sampled:
                    self.history[t // stride - first] = values
            # Release replay fields before consuming this segment's adjoint.
            del state, values
            for t in range(end - 1, begin - 1, -1):
                yield t, self.history[t // stride - first] if t % stride == 0 else None

    def close(self):
        self.history = self.checkpoints = self.step = None
