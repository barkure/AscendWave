"""Example 04: Multi-NPU planning and live CPU 3D elastic Z-slab domain decomposition.

Runs completely offline on CPU (no NPU required):
  1. Shot sharding & distributed checkpoint planning across 4 devices;
  2. Contiguous Z-slab and 2D hybrid (shot x domain) partitioning across 8 devices;
  3. Live 2-rank CPU 3D elastic Z-slab domain-decomposition forward + exact discrete
     adjoint dot-product verification via ``elastic3d_domain_decomp``.
"""

from __future__ import annotations

import numpy as np

import ascendwave as aw
from ascendwave.common.checkpoint import plan_checkpoint


def main() -> None:
    print("=== 1. Shot Partitioning & Distributed Checkpoint Planning (4 NPUs, 64 shots) ===")
    slices = aw.partition_shots(total_shots=64, world_size=4)
    print("  Shot slices:", [(s.start, s.stop) for s in slices])

    def _plan_3d_elastic(n_shots: int, interval: int | None, budget: int | None):
        return plan_checkpoint(
            steps=100,
            state_bytes=n_shots * 120 * 120 * 128 * 4,
            checkpoint_fields=9,
            history_fields=9,
            replay_fields=9,
            interval=interval,
            budget_bytes=budget,
        )

    dplan = aw.plan_distributed_checkpoint(
        total_shots=64,
        plan_for_shots=_plan_3d_elastic,
        devices=(0, 1, 2, 3),
    )
    print(
        f"  Active ranks={dplan.active_ranks}/{dplan.world_size}, "
        f"per-NPU k={dplan.shards[0].plan.interval}, "
        f"max peak/NPU={dplan.max_peak_bytes / 1e9:.2f} GB"
    )

    print("\n=== 2. 3D Z-Slab & 2D Hybrid Partitioning (8 NPUs, domain_size=2) ===")
    slabs = aw.partition_z_slabs(lz=200, halo=2, world_size=4)
    for lay in slabs:
        print(
            f"  Rank {lay.rank}: z=[{lay.z_start}, {lay.z_end}), "
            f"local_nz={lay.local_nz}, peers=({lay.peer_lo}, {lay.peer_hi})"
        )
    groups = aw.partition_hybrid_groups(devices=range(8), domain_size=2)
    print(f"  Hybrid 4x2 groups: {groups}")

    print("\n=== 3. Live 2-Rank CPU 3D Elastic Z-Slab Forward + Exact Adjoint Check ===")
    nz, ny, nx, nt = 16, 12, 12, 24
    dx, dt = 10.0, 1.0e-3
    vp = np.full((nz, ny, nx), 2400.0, dtype=np.float32)
    vs = np.full((nz, ny, nx), 1350.0, dtype=np.float32)
    rho = np.full((nz, ny, nx), 2200.0, dtype=np.float32)
    vp[8:, :, :] = 2700.0
    lamb, mu, buoyancy = aw.vp_vs_rho_to_lame(vp, vs, rho)

    wavelet = aw.ricker(40.0, nt, dt, peak_time=0.006).astype(np.float32)[None, None, :]
    src_loc = np.array([[[4, 6, 6]]], dtype=np.int64)
    rec_loc = np.array([[[4, 6, 3], [4, 6, 9], [11, 6, 6]]], dtype=np.int64)
    cotangent = np.random.default_rng(7).normal(size=(1, 3, nt)).astype(np.float32)

    dd = aw.elastic3d_domain_decomp(
        lamb, mu, buoyancy, dx, dt,
        source_amplitudes=wavelet, source_locations=src_loc, receiver_locations=rec_loc,
        pml_width=2, world_size=2, receiver_gradient=cotangent,
    )
    lhs = float(np.vdot(dd.receivers.astype(np.float64), cotangent))
    rhs = float(np.vdot(wavelet.astype(np.float64), dd.gradients.source_amplitudes))
    rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    print(
        f"  receivers shape={dd.receivers.shape}, "
        f"||dL/dlambda||={np.linalg.norm(dd.gradients.lamb):.3e}, "
        f"source dot-product rel_err={rel_err:.3e}"
    )
    assert np.isfinite(dd.receivers).all() and rel_err < 1e-5, f"Adjoint check failed: {rel_err}"
    print("  PASSED: 2-rank Z-slab forward & exact discrete adjoint verified.")


if __name__ == "__main__":
    main()
