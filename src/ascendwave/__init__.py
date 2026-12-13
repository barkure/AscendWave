"""Multi-physics wave modelling and adjoint FWI on Ascend NPUs."""

from .common.callback import CallbackState
from .common.checkpoint import (
    DistributedCheckpointPlan,
    ShotShardPlan,
    partition_shots,
    plan_distributed_checkpoint,
)
from .common.runtime import (
    DeviceInfo,
    HcclCommunicator,
    clear_hccl_group_cache,
    device_count,
    device_free_memory,
    device_info,
    get_hccl_group,
)
from .distributed import (
    Communicator,
    DistributedResult,
    reduce_gradient_tree,
    run_multi_device,
)
from .domain_decomp import (
    Elastic3DDDFwiNpuResult,
    Elastic3DDDNpuResult,
    ElasticDDGradient,
    ElasticDDResult,
    Maxwell3DDDNpuResult,
    Scalar3DDDNpuResult,
    ZSlabLayout,
    clear_hbm_cache,
    elastic3d_dd_fwi_npu,
    elastic3d_dd_npu,
    elastic3d_domain_decomp,
    maxwell3d_dd_npu,
    partition_z_slabs,
    scalar3d_dd_npu,
)
from .elastic import (
    ElasticGradient,
    ElasticResult,
    elastic2d,
    elastic3d,
    vp_vs_rho_to_lame,
)
from .hybrid import HybridParallelPool, HybridParallelResult, partition_hybrid_groups
from .local_comm import LocalCommGroup, LocalCommunicator
from .maxwell import MaxwellGradient, MaxwellResult, maxwell2d, maxwell3d
from .scalar import ScalarGradient, ScalarResult, scalar2d, scalar3d
from .shot_pool import MultiNPUShotPool, ShotParallelResult, detect_npu_numa_cpus
from .wavelets import ricker

__all__ = [
    "CallbackState",
    "Communicator",
    "DeviceInfo",
    "DistributedCheckpointPlan",
    "DistributedResult",
    "Elastic3DDDFwiNpuResult",
    "Elastic3DDDNpuResult",
    "ElasticDDGradient",
    "ElasticDDResult",
    "ElasticGradient",
    "ElasticResult",
    "HcclCommunicator",
    "HybridParallelPool",
    "HybridParallelResult",
    "LocalCommGroup",
    "LocalCommunicator",
    "Maxwell3DDDNpuResult",
    "MaxwellGradient",
    "MaxwellResult",
    "MultiNPUShotPool",
    "Scalar3DDDNpuResult",
    "ScalarGradient",
    "ScalarResult",
    "ShotParallelResult",
    "ShotShardPlan",
    "ZSlabLayout",
    "clear_hbm_cache",
    "clear_hccl_group_cache",
    "detect_npu_numa_cpus",
    "device_count",
    "device_free_memory",
    "device_info",
    "elastic2d",
    "elastic3d",
    "elastic3d_dd_fwi_npu",
    "elastic3d_dd_npu",
    "elastic3d_domain_decomp",
    "get_hccl_group",
    "maxwell2d",
    "maxwell3d",
    "maxwell3d_dd_npu",
    "partition_hybrid_groups",
    "partition_shots",
    "partition_z_slabs",
    "plan_distributed_checkpoint",
    "reduce_gradient_tree",
    "ricker",
    "run_multi_device",
    "scalar2d",
    "scalar3d",
    "scalar3d_dd_npu",
    "vp_vs_rho_to_lame",
]
