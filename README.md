# AscendWave

Open-source, differentiable multi-physics wave modeling and full-waveform inversion (FWI)
library (**Acoustic**, **Maxwell / GPR**, **Elastic**) built natively for Huawei Ascend
NPUs (Atlas A2 / A3 / A5).

Built around fused Ascend C finite-difference time-domain (FDTD) kernels with exact
discrete adjoints, AscendWave exposes concise Python/NumPy and PyTorch interfaces while
scaling from single-NPU workstations to 8-NPU HCCS meshes via Unified Buffer double
buffering, $O(\sqrt{n_t})$ segmented checkpointing, HCCL shot parallelism, and
boundary-first dual-stream 3D Z-slab domain decomposition (see
[Architecture](docs/architecture.md) and [Performance](docs/performance.md)).

## Capability Matrix

| Physics | Solvers | Spatial Stencil & Boundary | Exact Adjoint Gradients | Multi-NPU Execution |
| --- | --- | --- | --- | --- |
| **Acoustic** | `scalar2d`, `scalar3d` | 2nd–8th central FD + unsplit CPML | `velocity`, `source_amplitudes` | Shot (`HCCL`), 3D Z-slab P2P, Hybrid |
| **Electromagnetic** | `maxwell2d`, `maxwell3d` | 2nd-order Yee staggered + 2D CPML / 3D pad | `epsilon_r`, `sigma`, `source_amplitudes` | Shot (`HCCL`), 3D Z-slab P2P, Hybrid |
| **Elastic** | `elastic2d`, `elastic3d` | 4th-order velocity–stress + 2D CPML / 3D sponge | `lamb`, `mu`, `buoyancy`, `source_amplitudes` | Shot (`HCCL`), 3D Z-slab P2P (Fwd & FWI), Hybrid |

All six solvers run in FP32 with second-order leapfrog time stepping, optional
`ascendwave.pytorch` autograd wrappers, and runtime hardware discovery across `dav-2201`
(Atlas A2/A3) and `dav-3510` (Atlas A5).

## Installation

Requires **Python 3.11+** (`numpy>=2.2`; optional `torch>=2.1` for `ascendwave.pytorch`).

**Development / host tools (offline planning, CPU verification suite):**

```bash
git clone https://github.com/barkure/AscendWave.git
cd AscendWave
uv sync --all-groups          # includes pytest and ruff
# or: pip install -e ".[torch]"   (omit [torch] for pure NumPy)
```

**Huawei Ascend NPU host (Atlas A2 / A3 / A5 with CANN + HCCL):**

```bash
source /usr/local/Ascend/cann/set_env.sh
bash scripts/build_ascendc.sh                       # default: dav-2201 (Atlas A2/A3)
# ASCENDWAVE_ARCH=dav-3510 bash scripts/build_ascendc.sh  # Atlas A5 (Ascend 950PR/DT)

uv run ascendwave doctor                            # verify library and visible NPUs
uv run ascendwave scalar-smoke                      # 3D acoustic forward + adjoint check
```

## Quickstart

### Single-NPU FWI (NumPy API)

```python
import numpy as np
import ascendwave as aw

nx, ny, nz, nt = 64, 64, 64, 100
dx, dt = 10.0, 1e-3
vp = np.full((nz, ny, nx), 2500.0, dtype=np.float32)
vs = np.full((nz, ny, nx), 1400.0, dtype=np.float32)
rho = np.full((nz, ny, nx), 2200.0, dtype=np.float32)
lamb, mu, buoyancy = aw.vp_vs_rho_to_lame(vp, vs, rho)

wavelet = aw.ricker(15.0, nt, dt)[None, None, :]
src = np.array([[[8, 32, 32]]], dtype=np.int64)
rec = np.column_stack((np.full(16, 8), np.full(16, 32), np.linspace(12, 52, 16, dtype=np.int64)))[None]

with aw.elastic3d(
    lamb, mu, buoyancy, grid_spacing=(dx, dx, dx), dt=dt,
    source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
    pml_width=10, requires_grad=True, checkpoint_interval=10,
) as res:
    grad = res.backward(res.receivers)  # replace with (res.receivers - d_obs) for FWI
print(f"||dL/dlambda||={np.linalg.norm(grad.lamb):.3e}, compute={res.compute_seconds:.3f}s")
```

### PyTorch Autograd Integration

```python
import torch
import ascendwave.pytorch as awt

vp_t = torch.tensor(vp, dtype=torch.float32, requires_grad=True)
vs_t = torch.tensor(vs, dtype=torch.float32, requires_grad=True)
rho_t = torch.tensor(rho, dtype=torch.float32)
lamb_t, mu_t, b_t = awt.vp_vs_rho_to_lame(vp_t, vs_t, rho_t)

rec_pred = awt.elastic3d(
    lamb_t, mu_t, b_t, grid_spacing=(dx, dx, dx), dt=dt,
    source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
    pml_width=10, checkpoint_interval=10,
)
# d_obs: observed receiver tensor of shape (n_shot, n_rec, nt)
loss = 0.5 * torch.nn.functional.mse_loss(rec_pred, d_obs)
loss.backward()
```

## Key Conventions

- 2D arrays are ordered **`(ny, nx)`** and 3D arrays are ordered **`(nz, ny, nx)`** (`float32`, C-contiguous).
- Receiver records and source wavelets use **`(n_shot, n_rec_or_src, nt)`**; source/receiver coordinates use integer grid indices **`(n_shot, n_pts, ndim)`** matching axis order (`(y, x)` or `(z, y, x)`).
- All physical quantities are in **SI units** (`m`, `s`, `Hz`, `m/s`, `kg/m³`, `Pa`, `S/m`); see [docs/conventions.md](docs/conventions.md) for the complete specification.

## Documentation & Examples

| Resource | Description |
| --- | --- |
| [Documentation Index](docs/index.md) | Diátaxis hub linking all tutorials, guides, reference, and design docs |
| [Quickstart](docs/quickstart.md) | Installation, CANN/BiSheng builds (`dav-2201` / `dav-3510`), CLI checks, and troubleshooting |
| [Conventions](docs/conventions.md) | Grid axis ordering, SI units, CFL stability, PDE discretizations, and adjoint conventions |
| [Solvers & Checkpointing](docs/guides/solvers_and_checkpointing.md) | Choosing solvers, boundary conditions, $O(\sqrt{n_t})$ checkpoint planning, and callbacks |
| [PyTorch & FWI](docs/guides/pytorch_and_fwi.md) | Composing `ascendwave.pytorch` with `torch.autograd`, L-BFGS/Adam, and custom loss functions |
| [Multi-NPU Scaling](docs/guides/multi_npu_scaling.md) | `MultiNPUShotPool`, 3D Z-slab P2P domain decomposition, `HybridParallelPool`, and env vars |
| [API Reference](docs/api.md) | Complete reference for all exported functions, result dataclasses, PyTorch wrappers, and CLI |
| [Architecture](docs/architecture.md) | Three-tier stack, Da Vinci AIV/UB double buffering, conflict-free adjoints, and layout |
| [Performance](docs/performance.md) | Verified Ascend 910B2, Ascend 950PR, and NVIDIA RTX 4090 benchmarks and scaling tables |
| [`examples/`](examples/) | Runnable scripts: `01_acoustic_fwi.py`, `02_maxwell_gpr_fwi.py`, `03_elastic_pytorch_fwi.py`, `04_multi_npu_planning_and_dd.py` |

## Citation

If AscendWave supports your research, please cite the software repository (a companion paper
citation will be added upon publication):

```bibtex
@software{ascendwave,
  title   = {AscendWave: Differentiable Multi-Physics Wave Modeling and Full-Waveform Inversion on Ascend NPUs},
  author  = {barkure},
  url     = {https://github.com/barkure/AscendWave},
  year    = {2026},
  license = {MIT}
}
```

## License

[MIT](LICENSE)

## Trademark Notice

Ascend is a trademark of Huawei Technologies Co., Ltd. AscendWave is an independent academic
open-source project and is not affiliated with, endorsed by, or sponsored by Huawei.
