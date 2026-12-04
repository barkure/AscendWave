"""SI grid spacing and integer acquisition coordinates in (z, y, x) order."""

import numpy as np


def prepare_acquisition(nd, amplitudes, sources, receivers, nt):
    """nami shot inference and explicit time window; preserve empty acquisitions."""
    q = None if amplitudes is None else np.asarray(amplitudes)
    if q is not None:
        if q.ndim != 3 or q.shape[0] < 1 or q.shape[-1] < 1:
            raise ValueError(
                "source_amplitudes must be [shot,source,time] with positive shots/time"
            )
        shots = q.shape[0]
    elif sources is not None:
        s = np.asarray(sources)
        if s.ndim != 3 or s.shape[0] < 1:
            raise ValueError("source_locations must be [shot,source,dimension]")
        shots = s.shape[0]
    else:
        shots = 1
    if nt is None:
        if q is None:
            raise ValueError("nt is required when source_amplitudes is None")
        nt = q.shape[-1]
    if (
        isinstance(nt, (bool, np.bool_))
        or not isinstance(nt, (int, np.integer))
        or not 0 < nt < 2**31
    ):
        raise ValueError("nt must be a positive int32 integer")

    def coordinates(a, name):
        if a is None:
            return np.empty((shots, 0, nd), np.int64)
        a = np.asarray(a)
        if a.ndim != 3 or a.shape[0] != shots or a.shape[2] != nd:
            raise ValueError(
                f"{name} must have shape [shot,count,{nd}] with {shots} shots"
            )
        return a

    s, r = (
        coordinates(sources, "source_locations"),
        coordinates(receivers, "receiver_locations"),
    )
    if q is None:
        q = np.zeros((shots, s.shape[1], nt))
    elif q.shape[1] != s.shape[1] or q.shape[-1] < nt:
        raise ValueError(
            "source_amplitudes must match source count and contain at least nt steps"
        )
    return np.array(q[..., :nt], copy=True, order="C"), s, r


def restore_source_gradient(gradient, nt):
    """Transpose explicit source-window truncation back to the caller's shape."""
    if nt is None or nt == gradient.shape[-1]:
        return gradient
    return np.pad(
        gradient, [(0, 0)] * (gradient.ndim - 1) + [(0, nt - gradient.shape[-1])]
    )


def scatter_add(a, locations, values):
    """Accumulate repeated per-shot flat indices into a host array."""
    flat = a.reshape(a.shape[0], -1)
    np.add.at(flat, (np.arange(a.shape[0])[:, None], locations), values)
