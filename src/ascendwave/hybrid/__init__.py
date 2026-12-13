"""2D hybrid parallelism (shot-parallel groups x domain decomposition)."""

from .pool import HybridParallelPool, HybridParallelResult, partition_hybrid_groups

__all__ = ["HybridParallelPool", "HybridParallelResult", "partition_hybrid_groups"]
