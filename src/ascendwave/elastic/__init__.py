"""Elastic wave propagation and adjoint inversion on Ascend NPUs."""

from .elastic2d import ElasticGradient, ElasticResult, elastic2d, vp_vs_rho_to_lame
from .elastic3d import elastic3d

__all__ = ["ElasticGradient", "ElasticResult", "elastic2d", "elastic3d", "vp_vs_rho_to_lame"]
