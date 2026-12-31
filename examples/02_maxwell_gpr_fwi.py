"""Example 02: 2D dual-parameter electromagnetic (Maxwell / GPR) modeling and adjoint.

Demonstrates ``maxwell2d`` forward propagation and exact discrete adjoints with respect to
relative permittivity (``epsilon_r``), electrical conductivity (``sigma``), and
``source_amplitudes``. Runs offline CFL & checkpoint planning on CPU-only hosts.
"""

from __future__ import annotations

import argparse

import numpy as np

import ascendwave as aw
from ascendwave.common.checkpoint import plan_checkpoint
from ascendwave.common.runtime import device_count, library_path

C0 = 299_792_458.0


def _has_npu_runtime() -> bool:
    return library_path().is_file() and device_count() > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Maxwell / GPR dual-parameter FWI example.")
    parser.add_argument("--dry-run", action="store_true", help="Run offline planning/checks only.")
    parser.add_argument("--device", type=int, default=0, help="Target Ascend NPU device index.")
    args = parser.parse_args()

    # 1. Near-surface GPR model: (ny, nx), dx in meters, sigma in S/m
    ny, nx = 80, 128
    dx = 0.025
    eps_min = 4.0
    c_max = C0 / np.sqrt(eps_min)
    cfl_max = dx / (c_max * np.sqrt(2.0))
    dt = float(0.8 * cfl_max)
    nt = 240
    f0 = 400.0e6

    eps_init = np.full((ny, nx), 6.0, dtype=np.float32)
    sig_init = np.full((ny, nx), 2.0e-3, dtype=np.float32)

    eps_true = eps_init.copy()
    sig_true = sig_init.copy()
    eps_true[30:42, 42:58] = 4.0      # low-permittivity dry anomaly
    sig_true[30:42, 42:58] = 0.2e-3
    eps_true[44:58, 76:96] = 12.0     # water-bearing conductive anomaly
    sig_true[44:58, 76:96] = 15.0e-3

    # 2. Surface radar array: (n_shot, n_pts, 2) indexed as (y, x)
    n_shots, n_rec = 4, 24
    wavelet = aw.ricker(f0, nt, dt).astype(np.float32)
    src_amp = np.broadcast_to(wavelet[None, None, :], (n_shots, 1, nt)).copy()
    src_x = np.linspace(20, nx - 21, n_shots, dtype=np.int64)
    src_loc = np.stack([np.full(n_shots, 4, dtype=np.int64), src_x], axis=-1)[:, None, :]
    rec_x = np.linspace(12, nx - 13, n_rec, dtype=np.int64)
    rec_base = np.stack([np.full(n_rec, 4, dtype=np.int64), rec_x], axis=-1)
    rec_loc = np.broadcast_to(rec_base[None, :, :], (n_shots, n_rec, 2)).copy()

    # 3. Offline checkpoint plan (2D TMz Maxwell stores 3 wavefields: Ez, Hx, Hy)
    pml = 10
    pad_ny = ny + 2 * pml
    pad_nx = ((nx + 2 * pml + 7) // 8) * 8
    plan = plan_checkpoint(
        steps=nt,
        state_bytes=n_shots * pad_ny * pad_nx * 4,
        checkpoint_fields=3,
        history_fields=3,
        replay_fields=3,
        interval=None,
    )
    print(
        f"[02_maxwell_gpr_fwi] grid=({ny}, {nx}), dx={dx * 100:.1f} cm, "
        f"f0={f0 / 1e6:.0f} MHz, dt={dt * 1e9:.4f} ns (< CFL {cfl_max * 1e9:.4f} ns)"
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

    # 4. Forward + dual-parameter discrete adjoint on NPU
    obs = aw.maxwell2d(
        eps_true, sig_true, dx, dt,
        source_amplitudes=src_amp, source_locations=src_loc, receiver_locations=rec_loc,
        pml_width=pml, device=args.device,
    )

    with aw.maxwell2d(
        eps_init, sig_init, dx, dt,
        source_amplitudes=src_amp, source_locations=src_loc, receiver_locations=rec_loc,
        pml_width=pml, requires_grad=True, checkpoint_interval=plan.interval, device=args.device,
    ) as res:
        residual = res.receivers - obs.receivers
        grad = res.backward(residual)
        print(
            f"  Forward+Backward complete in {res.compute_seconds:.4f} s: "
            f"||dL/deps_r||={np.linalg.norm(grad.epsilon_r):.3e}, "
            f"||dL/dsigma||={np.linalg.norm(grad.sigma):.3e}"
        )


if __name__ == "__main__":
    main()
