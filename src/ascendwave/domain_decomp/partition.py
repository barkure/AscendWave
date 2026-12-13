"""3D Z-slab domain decomposition layout and exact forward/adjoint halo exchange."""

from dataclasses import dataclass

import numpy as np

from ..local_comm import Communicator


def _require_positive_int(name: str, value: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class ZSlabLayout:
    """Partition of a global logical Z axis [0, lz) with stencil half-width ``halo``.

    Active global Z indices are [halo, lz - halo). Rank ``r`` owns global active
    indices [z_start, z_end) and stores a local array of Z length
    ``local_nz = (z_end - z_start) + 2 * halo``, where local index ``i`` maps to
    global index ``z_start - halo + i``.
    """

    rank: int
    world_size: int
    lz: int
    halo: int
    z_start: int
    z_end: int

    @property
    def local_active(self) -> int:
        return self.z_end - self.z_start

    @property
    def local_nz(self) -> int:
        return self.local_active + 2 * self.halo

    @property
    def global_offset(self) -> int:
        return self.z_start - self.halo

    @property
    def peer_lo(self) -> int:
        return self.rank - 1 if self.rank > 0 else -1

    @property
    def peer_hi(self) -> int:
        return self.rank + 1 if self.rank + 1 < self.world_size else -1


def partition_z_slabs(lz: int, halo: int, world_size: int) -> list[ZSlabLayout]:
    """Partition active Z indices [halo, lz - halo) evenly across ``world_size`` ranks."""
    lz_i = _require_positive_int("lz", lz)
    halo_i = _require_positive_int("halo", halo)
    size_i = _require_positive_int("world_size", world_size)
    active = lz_i - 2 * halo_i
    if active < size_i * halo_i:
        raise ValueError(
            f"Active Z={active} too small for world_size={size_i} with halo={halo_i} "
            f"(need at least {size_i * halo_i})"
        )
    base, rem = divmod(active, size_i)
    layouts: list[ZSlabLayout] = []
    cur = halo_i
    for r in range(size_i):
        cnt = base + (1 if r < rem else 0)
        layouts.append(ZSlabLayout(r, size_i, lz_i, halo_i, cur, cur + cnt))
        cur += cnt
    return layouts


def exchange_z_halo_forward(
    field: np.ndarray, layout: ZSlabLayout, comm: Communicator
) -> None:
    """Fill ghost layers [0:h] and [-h:] of ``field`` ([shots, local_nz, ly, lx]) in-place."""
    if layout.world_size <= 1:
        return
    h = layout.halo
    send_lo = field[:, h : 2 * h, :, :] if layout.peer_lo >= 0 else None
    send_hi = field[:, -2 * h : -h, :, :] if layout.peer_hi >= 0 else None
    recv_lo, recv_hi = comm.exchange_halo(send_lo, send_hi, layout.peer_lo, layout.peer_hi)
    if recv_lo is not None:
        field[:, :h, :, :] = recv_lo
    if recv_hi is not None:
        field[:, -h:, :, :] = recv_hi


def exchange_z_halo_adjoint(
    adj_field: np.ndarray, layout: ZSlabLayout, comm: Communicator
) -> None:
    """Apply the exact discrete transpose of ``exchange_z_halo_forward``.

    Sends ghost adjoints to their owning neighbor, accumulates (+=) received slices
    into owned boundary planes, and clears ghost planes to prevent double-counting.
    """
    if layout.world_size <= 1:
        return
    h = layout.halo
    send_lo = adj_field[:, :h, :, :] if layout.peer_lo >= 0 else None
    send_hi = adj_field[:, -h:, :, :] if layout.peer_hi >= 0 else None
    recv_lo, recv_hi = comm.exchange_halo(send_lo, send_hi, layout.peer_lo, layout.peer_hi)
    if layout.peer_lo >= 0:
        adj_field[:, :h, :, :] = 0
    if layout.peer_hi >= 0:
        adj_field[:, -h:, :, :] = 0
    if recv_lo is not None:
        adj_field[:, h : 2 * h, :, :] += recv_lo
    if recv_hi is not None:
        adj_field[:, -2 * h : -h, :, :] += recv_hi
