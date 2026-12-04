"""Detached, logical padded-grid snapshots for forward continuation."""

from collections.abc import Mapping

import numpy as np


def scalar_state_names(nd):
    if nd == 2:
        axes = ("y", "x")
    elif nd == 3:
        axes = ("z", "y", "x")
    else:
        raise ValueError("Only two- and three-dimensional states are supported")
    return ("u", "u_prev", *(f"psi_{a}" for a in axes), *(f"zeta_{a}" for a in axes))


def prepare_state(initial, names, shots, logical_shape, storage_shape, dtype):
    if initial is None:
        return None
    if not isinstance(initial, Mapping):
        raise TypeError("initial_state must be a mapping of field names to arrays")
    unknown = set(initial) - set(names)
    if unknown:
        raise ValueError(f"unknown initial_state fields: {sorted(unknown, key=repr)}")
    if not initial:
        return None
    logical_shape, storage_shape = tuple(logical_shape), tuple(storage_shape)
    allowed = (logical_shape, (1, *logical_shape), (shots, *logical_shape))
    packed = np.zeros((len(names), shots, *storage_shape), dtype=dtype)
    region = (slice(None), *[slice(0, n) for n in logical_shape])
    for i, name in enumerate(names):
        if name not in initial:
            continue
        value = np.asarray(initial[name], dtype=dtype)
        if value.shape not in allowed or not np.isfinite(value).all():
            raise ValueError(
                f"initial_state[{name!r}] must be finite with shape in {allowed}"
            )
        packed[i][region] = value
    return packed


def export_state(packed, names, logical_shape):
    region = (slice(None), *[slice(0, n) for n in logical_shape])
    return {name: packed[i][region].copy() for i, name in enumerate(names)}


def validate_return_state(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError("return_state must be boolean")
