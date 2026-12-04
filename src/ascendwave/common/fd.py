"""Centred finite differences with nami's 2/4/6/8-order coefficients."""

import numpy as np

DIFF1 = {
    2: (1 / 2,),
    4: (2 / 3, -1 / 12),
    6: (3 / 4, -3 / 20, 1 / 60),
    8: (4 / 5, -1 / 5, 4 / 105, -1 / 280),
}
DIFF2 = {
    2: (-2, 1),
    4: (-5 / 2, 4 / 3, -1 / 12),
    6: (-49 / 18, 3 / 2, -3 / 20, 1 / 90),
    8: (-205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560),
}


def validate_accuracy(accuracy):
    if (
        isinstance(accuracy, (bool, np.bool_))
        or not isinstance(accuracy, (int, np.integer))
        or accuracy not in DIFF1
    ):
        raise ValueError("accuracy must be one of 2, 4, 6, 8")
    return int(accuracy) // 2


def diff(a, axis, spacing, order, accuracy=4):
    """Differentiate the active interval; leave radius ghost cells zero."""
    radius = validate_accuracy(accuracy)
    if order not in (1, 2):
        raise ValueError("derivative order must be 1 or 2")
    x = np.moveaxis(a, axis, -1)
    y = np.zeros_like(x)
    n = x.shape[-1]
    if n <= 2 * radius:
        return np.moveaxis(y, -1, axis)
    dst = y[..., radius : n - radius]
    if order == 2:
        dst[:] = DIFF2[accuracy][0] * x[..., radius : n - radius]
    weights = DIFF1[accuracy] if order == 1 else DIFF2[accuracy][1:]
    for k, weight in enumerate(weights, 1):
        plus, minus = (
            x[..., radius + k : n - radius + k],
            x[..., radius - k : n - radius - k],
        )
        dst += weight * (plus - minus if order == 1 else plus + minus)
    dst /= spacing**order
    return np.moveaxis(y, -1, axis)
