# AscendWave

Native Ascend C finite-difference wave modelling and full-waveform inversion (FWI) library for Huawei Ascend NPUs (Ascend 910B). All solvers execute in FP32 with 2nd-order leapfrog time integration, exact discrete adjoints (verified against FP64 central finite differences to `rtol < 1e-6`), and memory-aware checkpointing.

## Solvers

| Physics | Functions | Spatial Discretization | Gradient Fields |
| --- | --- | --- | --- |
| Acoustic | `scalar2d`, `scalar3d` | 2nd/4th/6th/8th-order central + CPML | `velocity`, `source_amplitudes` |
| Electromagnetic | `maxwell2d`, `maxwell3d` | 2nd-order Yee staggered grid + CPML | `epsilon_r`, `sigma`, `source_amplitudes` |
| Elastic | `elastic2d`, `elastic3d` | 4th-order velocity-stress staggered grid + CPML / sponge | `lamb`, `mu`, `buoyancy`, `source_amplitudes` |

Utilities: `ricker`, `vp_vs_rho_to_lame`, `CallbackState`. All solvers accept `requires_grad=True` and `checkpoint_interval`, and support context-manager cleanup:

```python
from ascendwave import elastic3d

with elastic3d(..., requires_grad=True, checkpoint_interval=10) as res:
    grad = res.backward(receiver_cotangent)
```

## Quick Start

```bash
# Host unit tests and linter (83 CPU tests)
uv sync --all-groups --locked
uv run pytest -q
uv run ruff check src tests

# Ascend NPU build and parity suite (CANN 9.0+, 34 NPU tests)
source /usr/local/Ascend/cann/set_env.sh
bash scripts/build_ascendc.sh
uv run ascendwave doctor
uv run pytest -m npu -q
```

## Documentation

- [Architecture](docs/architecture.md): Ascend C kernel organization, UB sliding window, double buffering, and conflict-free adjoints
- [Performance](docs/performance.md): Ascend 910B2 vs RTX 4090 (Deepwave / PyTorch CUDA) benchmarks
