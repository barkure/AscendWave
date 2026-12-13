"""Shared acoustic result types and one-dimensional PML profiles."""

import sys
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ..common.checkpoint import CheckpointPlan
from ..common.fd import diff as _diff
from ..common.fd import validate_accuracy
from ..common.survey import restore_source_gradient


@dataclass
class ScalarGradient:
    velocity: np.ndarray
    source_amplitudes: np.ndarray
    elapsed_seconds: float
    compute_seconds: float | None = None
    timings: dict = field(default_factory=dict)


@dataclass
class ScalarResult:
    receivers: np.ndarray
    wavefield: np.ndarray | None
    times: np.ndarray
    backend: str
    elapsed_seconds: float
    compute_seconds: float
    device_bytes: int
    host_history_bytes: int
    _context: object = field(default=None, repr=False)
    storage_plan: CheckpointPlan | None = None
    timings: dict = field(default_factory=dict)

    final_state: dict | None = None
    _source_nt: int | None = None

    def backward(self, receiver_gradient):
        """Apply the receiver Jacobian transpose to a supplied cotangent.

        PML profiles/max_velocity are held fixed. Returns velocity and source
        gradients. No gradient of the final wavefield or higher derivatives yet.
        The result can be reused until close(); this is explicit NumPy autograd.
        """
        if self._context is None:
            raise RuntimeError(
                "Call scalar2d/scalar3d(..., requires_grad=True) before backward; context may be closed"
            )
        g = np.asarray(receiver_gradient, dtype=self.receivers.dtype)
        if g.shape != self.receivers.shape or not np.isfinite(g).all():
            raise ValueError(
                "receiver_gradient must be finite and match receivers.shape"
            )
        start = perf_counter()
        velocity, sources = self._context.backward(
            np.ascontiguousarray(g.transpose(0, 2, 1))
        )
        sources = restore_source_gradient(sources, self._source_nt)
        return ScalarGradient(
            velocity,
            sources,
            perf_counter() - start,
            getattr(self._context, "last_backward_compute_seconds", None),
            dict(getattr(self._context, "last_backward_timings", {})),
        )

    def close(self):
        if self._context is not None:
            start = perf_counter()
            self._context.close()
            self._context = None
            self.timings["context_close_seconds"] = perf_counter() - start

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass


def _profiles(
    length, low, high, spacing, dt, vmax, frequency, max_width, dtype, accuracy=4
):
    radius = validate_accuracy(accuracy)
    if max_width == 0:
        return np.zeros((3, length), dtype=dtype)
    x = np.arange(length, dtype=dtype)
    f0 = (radius + low - x) / low if low else np.zeros_like(x)
    f1 = (x - (length - radius - 1 - high)) / high if high else np.zeros_like(x)
    fraction = np.clip(np.maximum(f0, f1), 0, 1)
    sigma = (-3 * vmax * np.log(0.001) / (2 * max_width)) * fraction**2
    alpha = np.pi * frequency * (1 - fraction)
    a = np.exp(-(sigma + alpha) * dt)
    b = sigma / (sigma + alpha) * (a - 1)
    a[fraction == 0] = 0
    return np.stack((a, b, _diff(b, 0, spacing, 1, accuracy)))
