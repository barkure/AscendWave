# AscendWave

Open-source, differentiable multi-physics wave modeling and full-waveform inversion (FWI) library built natively for Huawei Ascend NPUs (Atlas A2/A3 `DAV_2201` and Atlas A5 `DAV_3510` / Ascend 950PR) via CANN, Ascend C, SDMA, and HCCL.

All six solvers execute in FP32 with second-order leapfrog time integration, conflict-free discrete adjoints, device-free $O(\sqrt{n_t})$ segmented checkpointing, and composable single- and multi-NPU execution.

## Solvers

| Physics | Functions | Spatial Discretization | Gradient Fields |
| --- | --- | --- | --- |
| Acoustic | `scalar2d`, `scalar3d` | 2nd/4th/6th/8th-order central + CPML | `velocity`, `source_amplitudes` |
| Electromagnetic | `maxwell2d`, `maxwell3d` | 2nd-order Yee staggered grid + CPML | `epsilon_r`, `sigma`, `source_amplitudes` |
| Elastic | `elastic2d`, `elastic3d` | 4th-order velocity-stress staggered grid + CPML / sponge | `lamb`, `mu`, `buoyancy`, `source_amplitudes` |

Utilities: `ricker`, `vp_vs_rho_to_lame`, `CallbackState`, `plan_checkpoint`, `MultiNPUShotPool`, `HybridParallelPool`.

## Usage

### Single-card FWI

```python
import ascendwave as aw

with aw.elastic3d(
    lamb, mu, b, grid_spacing=(dx, dx, dx), dt=dt,
    source_amplitudes=wavelet, source_locations=src,
    receiver_locations=rec, pml_width=10,
    requires_grad=True, checkpoint_interval=10,
) as res:
    grad = res.backward(res.receivers - d_obs)
```

### PyTorch Autograd Integration (Optional)

Install the optional PyTorch extra (`pip install -e ".[torch]"`) to compose any of the six native Ascend C solvers directly with `torch.autograd`, PyTorch optimizers, or neural-network priors:

```python
import torch
import ascendwave.pytorch as awt

vp = torch.tensor(vp_init, dtype=torch.float32, requires_grad=True)
vs = torch.tensor(vs_init, dtype=torch.float32, requires_grad=True)
lamb, mu, b = awt.vp_vs_rho_to_lame(vp, vs, rho)

rec = awt.elastic3d(
    lamb, mu, b, grid_spacing=(dx, dx, dx), dt=dt,
    source_amplitudes=wavelet, source_locations=src,
    receiver_locations=rec_loc, pml_width=10, checkpoint_interval=10,
)
loss = 0.5 * torch.nn.functional.mse_loss(rec, d_obs)
loss.backward()
```

### Multi-NPU Shot-Domain Hybrid Parallelism (Shot × Z-Slab Domain Decomposition)

```python
from ascendwave import HybridParallelPool

with HybridParallelPool(
    devices=range(8), domain_size=2, pin_numa=True, backend="hccl",
) as pool:
    res = pool.run(
        "elastic3d", (lamb, mu, b),
        dict(grid_spacing=(dx, dx, dx), dt=dt,
             source_amplitudes=wavelet, source_locations=src,
             receiver_locations=rec, pml_width=10,
             checkpoint_interval=10),
        receiver_gradient=residual, overlap=True,
    )
    grad_lamb, grad_mu, grad_b = res.gradients
```

## Quick Start

```bash
# Host unit tests and linter (210 CPU tests)
uv sync --all-groups --locked
uv run pytest -q
uv run ruff check src tests

# Build native Ascend C kernels (CANN 9.0+ with HCCL)
source /usr/local/Ascend/cann/set_env.sh
bash scripts/build_ascendc.sh                       # Atlas A2/A3 (dav-2201, 192 KB UB)
ASCENDWAVE_ARCH=dav-3510 bash scripts/build_ascendc.sh  # Atlas A5 / 950PR (dav-3510, 221 KB UB)

# Verify device runtime, NPU parity (34 tests), and discrete adjoints (18 checks)
uv run ascendwave doctor
uv run pytest -m npu -q
uv run python scripts/check_adjoint_dot_product.py --backend npu --eps 2e-2 --tol 1e-2
```

## Documentation

- [Architecture](docs/architecture.md): Cross-generation Da Vinci AIV runtime, UB sliding-window double buffering, conflict-free gather adjoints, checkpointing, and multi-NPU Z-slab / HCCL orchestration
- [Performance](docs/performance.md): Single-card Ascend 910B2 & Ascend 950PR vs RTX 4090 (DeepGPR / Deepwave) benchmarks and 8-NPU scaling up to 8.00B cells

## License

MIT License (see [LICENSE](LICENSE)).

## Trademark Notice

Ascend is a trademark of Huawei Technologies Co., Ltd. AscendWave is an independent academic open-source project and is not affiliated with, endorsed by, or sponsored by Huawei.
