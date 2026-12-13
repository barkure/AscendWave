"""3D Z-slab domain decomposition and exact halo-exchange adjoints."""

from .elastic3d_dd import ElasticDDGradient, ElasticDDResult, elastic3d_domain_decomp
from .native_dd import (
    Elastic3DDDFwiNpuResult,
    Elastic3DDDNpuResult,
    Maxwell3DDDNpuResult,
    Scalar3DDDNpuResult,
    clear_hbm_cache,
    elastic3d_dd_fwi_npu,
    elastic3d_dd_npu,
    maxwell3d_dd_npu,
    scalar3d_dd_npu,
)
from .partition import (
    ZSlabLayout,
    exchange_z_halo_adjoint,
    exchange_z_halo_forward,
    partition_z_slabs,
)

__all__ = [
    "Elastic3DDDFwiNpuResult",
    "Elastic3DDDNpuResult",
    "ElasticDDGradient",
    "ElasticDDResult",
    "Maxwell3DDDNpuResult",
    "Scalar3DDDNpuResult",
    "ZSlabLayout",
    "clear_hbm_cache",
    "elastic3d_dd_fwi_npu",
    "elastic3d_dd_npu",
    "elastic3d_domain_decomp",
    "exchange_z_halo_adjoint",
    "exchange_z_halo_forward",
    "maxwell3d_dd_npu",
    "partition_z_slabs",
    "scalar3d_dd_npu",
]
