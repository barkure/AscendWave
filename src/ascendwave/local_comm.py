"""Thread-safe in-memory multi-rank communicator for local CPU verification."""

from threading import Barrier
from typing import Protocol, runtime_checkable

import numpy as np

from .distributed import Communicator as DistCommunicator


@runtime_checkable
class HaloCommunicator(DistCommunicator, Protocol):
    """Multi-rank collective and 1D Z-halo exchange interface.

    Extends ``ascendwave.distributed.Communicator`` with rank metadata,
    neighbor halo exchange, and barrier synchronization.
    """

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    def exchange_halo(
        self,
        send_lo: np.ndarray | None,
        send_hi: np.ndarray | None,
        peer_lo: int,
        peer_hi: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Exchange halos with lower (``peer_lo``) and upper (``peer_hi``) peers."""
        ...

    def barrier(self) -> None:
        """Synchronize all participating ranks."""
        ...


Communicator = HaloCommunicator


class LocalCommGroup:
    """Shared synchronization state for a group of ``world_size`` worker threads."""

    def __init__(self, world_size: int) -> None:
        if (
            isinstance(world_size, (bool, np.bool_))
            or not isinstance(world_size, (int, np.integer))
            or world_size < 1
        ):
            raise ValueError(f"world_size must be an int >= 1, got {world_size!r}")
        self.world_size = int(world_size)
        self._barrier = Barrier(self.world_size)
        self._allreduce_slots: list[np.ndarray | None] = [None] * self.world_size
        self._halo_up: list[np.ndarray | None] = [None] * self.world_size
        self._halo_dn: list[np.ndarray | None] = [None] * self.world_size

    def make_communicators(self) -> list["LocalCommunicator"]:
        """Construct one ``LocalCommunicator`` instance per rank."""
        return [LocalCommunicator(self, r) for r in range(self.world_size)]


class LocalCommunicator:
    """In-memory multi-rank communicator for deterministic CPU verification."""

    def __init__(self, group: LocalCommGroup, rank: int) -> None:
        if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)):
            raise ValueError(f"rank must be an int, got {rank!r}")
        rank_i = int(rank)
        if rank_i < 0 or rank_i >= group.world_size:
            raise ValueError(
                f"rank must satisfy 0 <= rank < {group.world_size}, got {rank_i}"
            )
        self._group = group
        self._rank = rank_i

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._group.world_size

    def barrier(self) -> None:
        self._group._barrier.wait()

    def all_reduce_sum(self, array: np.ndarray) -> np.ndarray:
        """Sum-reduce ``array`` in rank order across all threads in the group."""
        group = self._group
        arr = np.asarray(array)
        if group.world_size == 1:
            return arr.copy()
        try:
            group._allreduce_slots[self._rank] = arr.copy()
            group._barrier.wait()
            total = np.zeros_like(arr)
            for r in range(group.world_size):
                slot = group._allreduce_slots[r]
                if slot is None or slot.shape != arr.shape:
                    raise ValueError(
                        f"rank {r} shape mismatch in all_reduce_sum: expected {arr.shape}"
                    )
                total += slot
            group._barrier.wait()
            group._allreduce_slots[self._rank] = None
            return total
        except BaseException:
            group._barrier.abort()
            raise

    def exchange_halo(
        self,
        send_lo: np.ndarray | None,
        send_hi: np.ndarray | None,
        peer_lo: int,
        peer_hi: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Perform bidirectional neighbor halo exchange across group threads."""
        group = self._group
        try:
            if peer_lo >= group.world_size or peer_hi >= group.world_size:
                raise ValueError(
                    f"peer index out of range for world_size={group.world_size}: "
                    f"peer_lo={peer_lo}, peer_hi={peer_hi}"
                )
            group._halo_dn[self._rank] = None if send_lo is None else send_lo.copy()
            group._halo_up[self._rank] = None if send_hi is None else send_hi.copy()
            group._barrier.wait()
            if peer_lo >= 0 and group._halo_up[peer_lo] is not None:
                recv_lo = group._halo_up[peer_lo].copy()
            else:
                recv_lo = None
            if peer_hi >= 0 and group._halo_dn[peer_hi] is not None:
                recv_hi = group._halo_dn[peer_hi].copy()
            else:
                recv_hi = None
            group._barrier.wait()
            group._halo_dn[self._rank] = None
            group._halo_up[self._rank] = None
            return recv_lo, recv_hi
        except BaseException:
            group._barrier.abort()
            raise


__all__ = ["Communicator", "HaloCommunicator", "LocalCommGroup", "LocalCommunicator"]
