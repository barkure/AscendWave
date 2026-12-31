"""Example 03: Differentiable 2D elastic FWI via ``ascendwave.pytorch``.

Shows how to compose ``ascendwave.pytorch.vp_vs_rho_to_lame`` and
``ascendwave.pytorch.elastic2d`` with PyTorch autograd and Adam optimization.
Runs offline parameter-conversion & CFL checks on CPU-only hosts.
"""

from __future__ import annotations

import argparse

import numpy as np

import ascendwave as aw
from ascendwave.common.runtime import device_count, library_path


def _has_npu_runtime() -> bool:
    return library_path().is_file() and device_count() > 0


def main() -> None:
    parser = argparse.ArgumentParser(description="2D elastic PyTorch autograd FWI example.")
    parser.add_argument("--dry-run", action="store_true", help="Run offline checks only.")
    parser.add_argument("--device", type=int, default=0, help="Target Ascend NPU device index.")
    args = parser.parse_args()

    try:
        import torch

        import ascendwave.pytorch as awt
    except ImportError:
        print(
            "[03_elastic_pytorch_fwi] Optional PyTorch extra not installed; "
            "install via `pip install -e \".[torch]\"` to run PyTorch autograd examples."
        )
        return

    ny, nx = 64, 96
    dx, dt, nt = 10.0, 1.0e-3, 160
    f0 = 12.0

    vp_init = np.full((ny, nx), 2400.0, dtype=np.float32)
    vs_init = np.full((ny, nx), 1350.0, dtype=np.float32)
    rho = np.full((ny, nx), 2200.0, dtype=np.float32)

    vp_true = vp_init.copy()
    vs_true = vs_init.copy()
    vp_true[26:38, 40:56] = 2900.0
    vs_true[26:38, 40:56] = 1650.0

    cfl_max = (6.0 / 7.0) * dx / (float(vp_true.max()) * np.sqrt(2.0))
    assert dt < cfl_max, f"dt={dt} exceeds 4th-order 2D elastic CFL bound {cfl_max:.4e}"

    # Verify differentiable Lamé conversion on CPU via PyTorch autograd
    vp_t = torch.tensor(vp_init, dtype=torch.float32, requires_grad=True)
    vs_t = torch.tensor(vs_init, dtype=torch.float32, requires_grad=True)
    rho_t = torch.tensor(rho, dtype=torch.float32)
    lamb_t, mu_t, b_t = awt.vp_vs_rho_to_lame(vp_t, vs_t, rho_t)
    print(
        f"[03_elastic_pytorch_fwi] grid=({ny}, {nx}), dt={dt * 1e3:.2f} ms "
        f"(< CFL {cfl_max * 1e3:.2f} ms), "
        f"lambda={lamb_t[0, 0].item() / 1e9:.2f} GPa, mu={mu_t[0, 0].item() / 1e9:.2f} GPa"
    )

    if args.dry_run or not _has_npu_runtime():
        print(
            "  NPU runtime not active (CPU-only host or --dry-run); "
            "build via `bash scripts/build_ascendc.sh` on an Ascend NPU host to execute kernels."
        )
        return

    n_shots, n_rec = 2, 20
    wavelet = aw.ricker(f0, nt, dt).astype(np.float32)
    src_amp = np.broadcast_to(wavelet[None, None, :], (n_shots, 1, nt)).copy()
    src_loc = np.array([[[6, 32]], [[6, 64]]], dtype=np.int64)
    rec_x = np.linspace(10, nx - 11, n_rec, dtype=np.int64)
    rec_base = np.stack([np.full(n_rec, 6, dtype=np.int64), rec_x], axis=-1)
    rec_loc = np.broadcast_to(rec_base[None, :, :], (n_shots, n_rec, 2)).copy()

    lamb_true, mu_true, b_np = aw.vp_vs_rho_to_lame(vp_true, vs_true, rho)
    obs = aw.elastic2d(
        lamb_true, mu_true, b_np, dx, dt,
        source_amplitudes=src_amp, source_locations=src_loc, receiver_locations=rec_loc,
        pml_width=10, pml_freq=f0, device=args.device,
    )
    d_obs = torch.from_numpy(obs.receivers)

    optimizer = torch.optim.Adam([vp_t, vs_t], lr=20.0)
    for it in range(1, 4):
        optimizer.zero_grad()
        lamb_t, mu_t, b_t = awt.vp_vs_rho_to_lame(vp_t, vs_t, rho_t)
        pred = awt.elastic2d(
            lamb_t, mu_t, b_t, dx, dt,
            source_amplitudes=src_amp, source_locations=src_loc, receiver_locations=rec_loc,
            pml_width=10, pml_freq=f0, checkpoint_interval=10, device=args.device,
        )
        loss = 0.5 * torch.sum((pred - d_obs) ** 2)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            vp_t.clamp_(1500.0, 4500.0)
            vs_t.clamp_(800.0, 2600.0)
        print(
            f"  PyTorch elastic FWI iter {it}: loss={loss.item():.4e}, "
            f"||dL/dvp||={vp_t.grad.norm().item():.3e}, ||dL/dvs||={vs_t.grad.norm().item():.3e}"
        )


if __name__ == "__main__":
    main()
