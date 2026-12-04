"""Multi-physics wave modelling and adjoint FWI on Ascend NPUs."""

from .common.callback import CallbackState
from .elastic import (
    ElasticGradient,
    ElasticResult,
    elastic2d,
    elastic3d,
    vp_vs_rho_to_lame,
)
from .maxwell import MaxwellGradient, MaxwellResult, maxwell2d, maxwell3d
from .scalar import ScalarGradient, ScalarResult, scalar2d, scalar3d
from .wavelets import ricker

__all__ = [
    "CallbackState",
    "ElasticGradient",
    "ElasticResult",
    "MaxwellGradient",
    "MaxwellResult",
    "ScalarGradient",
    "ScalarResult",
    "elastic2d",
    "elastic3d",
    "maxwell2d",
    "maxwell3d",
    "ricker",
    "scalar2d",
    "scalar3d",
    "vp_vs_rho_to_lame",
]
