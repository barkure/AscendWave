"""Select the independent CPU oracle or the Ascend product implementation."""

import ascendwave

from .scalar_cpu.scalar2d import scalar2d as cpu_scalar2d
from .scalar_cpu.scalar3d import scalar3d as cpu_scalar3d


def scalar3d(*args, **kwargs):
    if kwargs.get("backend", "cpu") == "cpu":
        return cpu_scalar3d(*args, **kwargs)
    return ascendwave.scalar3d(*args, **kwargs)


def scalar2d(*args, **kwargs):
    if kwargs.get("backend", "cpu") == "cpu":
        return cpu_scalar2d(*args, **kwargs)
    return ascendwave.scalar2d(*args, **kwargs)
