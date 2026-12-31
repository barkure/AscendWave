"""Example 01: 2D acoustic forward modeling, adjoint verification, and FWI.

Runs native Ascend C ``scalar2d`` forward/adjoint kernels on an Ascend NPU host.
On a CPU-only machine without ``libascendwave.so`` (or with ``--dry-run``), validates
grid geometry, CFL stability, and segmented checkpoint memory planning.
"""

from __future__ import annotations

import argparse

import numpy as np

import ascendwave as aw
from ascendwave.common.checkpoint import plan_checkpoint
from ascendwave.common.runtime import device_count, library_path


def _has_npu_runtime() -> bool:
    return library_path().is_file() and device_count() > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="2D acoustic FDTD + discrete adjoint example.")
    parser.add_argument("--dry-run", action="store_true", help="Run offline planning/checks only.")
    parser.add_argument("--device", type=int, default=0, help="Target Ascend NPU device index.")
    args = parser.parse_args()

    # 1. Model geometry: (ny, nx) in SI units (m, m/s)
    ny, nx = 80, 120
    dx, dt, nt = 10.0, 1.0e-3, 200
    f0 = 15.0

    v_init = np.full((ny, nx), 2000.0, dtype=np.float32)
    v_true = v_init.copy()
    v_true[45:, :] = 2600.0
    v_true[28:40, 52:68] = 2400.0

    cfl_max = dx / (float(v_true.max()) * np.sqrt(2.0 * (4.0 / 3.0 + 1.0 / 12.0)))
    assert dt < cfl_max, f"dt={dt} exceeds 4th-order 2D CFL bound {cfl_max:.4e}"

    # 2. Multi-shot surface acquisition: (n_shot, n_pts, 2) indexed as (y, x)
    n_shots, n_rec = 4, 24
    wavelet = aw.ricker(f0, nt, dt).astype(np.float32)
    src_amp = np.broadcast_to(wavelet[None, None, :], (n_shots, 1, nt)).copy()
    src_x = np.linspace(24, nx - 25, n_shots, dtype=np.int64)
    src_loc = np.stack([np.full(n_shots, 6, dtype=np.int64), src_x], axis=-1)[:, None, :]
    rec_x = np.linspace(12, nx - 13, n_rec, dtype=np.int64)
    rec_base = np.stack([np.full(n_rec, 6, dtype=np.int64), rec_x], axis=-1)
    rec_loc = np.broadcast_to(rec_base[None, :, :], (n_shots, n_rec, 2)).copy()

    # 3. Offline checkpoint memory plan
    pml = 10
    pad_ny = ny + 2 * pml
    pad_nx = ((nx + 2 * pml + 7) // 8) * 8
    plan = plan_checkpoint(
        steps=nt,
        state_bytes=n_shots * pad_ny * pad_nx * 4,
        checkpoint_fields=6,
        history_fields=6,
        replay_fields=6,
        interval=None,
    )
    print(
        f"[01_acoustic_fwi] grid=({ny}, {nx}), shots={n_shots}, nt={nt}, "
        f"dt={dt * 1e3:.2f} ms (< CFL {cfl_max * 1e3:.2f} ms)"
    )
    print(
        f"  Auto checkpoint plan: k={plan.interval}, "
        f"peak={plan.estimated_peak_bytes / 1e6:.2f} MB "
        f"(full={plan.full_peak_bytes / 1e6:.2f} MB)"
    )

    if args.dry_run or not _has_npu_runtime():
        print(
            "  NPU runtime not active (CPU-only host or --dry-run); "
            "build via `bash scripts/build_ascendc.sh` on an Ascend NPU host to execute kernels."
        )
        return

    # 4. Generate observed data on NPU
    obs = aw.scalar2d(
        v_true, dx, dt,
        source_amplitudes=src_amp, source_locations=src_loc, receiver_locations=rec_loc,
        accuracy=4, pml_width=pml, pml_freq=f0, device=args.device,
    )

    # 5. Forward + exact discrete adjoint dot-product test
    rng = np.random.default_rng(0)
    cotangent = rng.normal(size=obs.receivers.shape).astype(np.float32)
    with aw.scalar2d(
        v_init, dx, dt,
        source_amplitudes=src_amp, source_locations=src_loc, receiver_locations=rec_loc,
        accuracy=4, pml_width=pml, pml_freq=f0,
        requires_grad=True, checkpoint_interval=plan.interval, device=args.device,
    ) as res:
        grad = res.backward(cotangent)
        lhs = float(np.vdot(res.receivers.astype(np.float64), cotangent))
        rhs = float(np.vdot(src_amp.astype(np.float64), grad.source_amplitudes))
        rel_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
        print(f"  Source dot-product rel_err={rel_err:.3e}, compute={res.compute_seconds:.4f} s")

    # 6. Three gradient-descent FWI iterations
    v_est = v_init.copy()
    for it in range(1, 4):
        with aw.scalar2d(
            v_est, dx, dt,
            source_amplitudes=src_amp, source_locations=src_loc, receiver_locations=rec_loc,
            accuracy=4, pml_width=pml, pml_freq=f0,
            requires_grad=True, checkpoint_interval=plan.interval, device=args.device,
        ) as res:
            residual = res.receivers - obs.receivers
            loss = 0.5 * float(np.sum(residual.astype(np.float64) ** 2))
            grad = res.backward(residual)
        step = 15.0 / (float(np.max(np.abs(grad.velocity))) + 1e-12)
        v_est = np.clip(v_est - step * grad.velocity, 1500.0, 3500.0).astype(np.float32)
        print(f"  FWI iter {it}: loss={loss:.4e}, ||grad_v||={np.linalg.norm(grad.velocity):.3e}")


if __name__ == "__main__":
    main()
