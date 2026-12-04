"""Electromagnetic (Maxwell) wave modelling on Ascend NPUs."""

from .maxwell2d import MaxwellGradient, MaxwellResult, maxwell2d
from .maxwell3d import maxwell3d

__all__ = [
    "MaxwellGradient",
    "MaxwellResult",
    "maxwell2d",
    "maxwell3d",
]
