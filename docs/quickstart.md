# Quickstart

Get AscendWave installed and verified on a development machine (offline host tests and
planning) or a Huawei Ascend NPU server (Atlas A2 / A3 / A5).

---

## 1. Install Python Environment

AscendWave requires **Python 3.11+** and `numpy>=2.2`. PyTorch (`torch>=2.1`) is optional
and only required when importing `ascendwave.pytorch`.

With [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/barkure/AscendWave.git
cd AscendWave
uv sync --all-groups            # installs numpy, pytest, ruff
```

Or with `pip`:

```bash
git clone https://github.com/barkure/AscendWave.git
cd AscendWave
pip install -e ".[torch]"       # omit [torch] for pure NumPy usage
```

Run the host verification suite and linter (no NPU required):

```bash
uv run pytest -q
uv run ruff check src tests
```

---

## 2. Build & Verify on a Huawei Ascend NPU Host

On an Atlas A2 (`910B1–B4`, `910B2C`), Atlas A3 (`910_93`), or Atlas A5 (`950PR`, `950DT`)
host with Huawei CANN (including `bisheng`, `libascendcl.so`, and `libhccl.so`) installed:

```bash
source /usr/local/Ascend/cann/set_env.sh

# Atlas A2 / A3 (DAV_2201, default):
bash scripts/build_ascendc.sh

# Atlas A5 (DAV_3510, e.g. Ascend 950PR / 950DT):
ASCENDWAVE_ARCH=dav-3510 bash scripts/build_ascendc.sh
```

Verify the compiled shared library (`build/libascendwave.so`), visible devices, and a full
3D acoustic forward + discrete-adjoint smoke check:

```bash
uv run ascendwave doctor        # prints Python, native library path, and visible NPU count
uv run ascendwave scalar-smoke  # runs 3D scalar3d forward + backward dot-product check on NPU
uv run pytest -m npu -q         # runs hardware-gated NPU test suite
```

### Supported Build Targets

| Device Family | Ascend Models | `ASCENDWAVE_ARCH` | Usable UB Budget |
| --- | --- | --- | --- |
| Atlas A2 | 910B1, 910B2, 910B2C, 910B3, 910B4 | `dav-2201` (default) | 192 KB |
| Atlas A3 | 910_93 series | `dav-2201` | 192 KB |
| Atlas A5 | 950PR, 950DT | `dav-3510` (or `dav-c310` depending on CANN SDK) | 221 KB |

---

## 3. Run the Examples

```bash
uv run python examples/01_acoustic_fwi.py
uv run python examples/02_maxwell_gpr_fwi.py
uv run python examples/03_elastic_pytorch_fwi.py
uv run python examples/04_multi_npu_planning_and_dd.py
```

On an Ascend NPU host (with `build/libascendwave.so` built), all four scripts execute
native Ascend C forward and adjoint kernels. On a CPU-only machine without an NPU,
`01`–`03` automatically validate geometry, CFL stability, and checkpoint memory plans,
while `04` runs a live 2-rank CPU 3D elastic Z-slab domain-decomposition forward and
exact-adjoint dot-product test.

---

## 4. Quick Glossary

| Term | Meaning in AscendWave |
| --- | --- |
| `Unified Buffer (UB)` | Explicitly managed per-AIV-core on-chip SRAM (`192 KB` on A2/A3, `221 KB` usable on A5) fed by `MTE2`/`MTE3` DMA engines. |
| `checkpoint_interval` (`k`) | Number of forward steps between stored HBM checkpoints (`0` = store full history; `None` = auto-plan via `plan_checkpoint`; `k > 0` = replay segments of length `k`). |
| `CPML` / `sponge` | Absorbing boundaries surrounding the logical domain (`pml_width` cells per face): unsplit CPML for `scalar2d/3d`, `maxwell2d`, `elastic2d`; conductive pad for `maxwell3d`; 1D sponge for `elastic3d`. |
| `MultiNPUShotPool` | Persistent multi-process SPMD pool (1 OS process per NPU, NUMA-pinned) for shot-level parallelism with on-device HCCL `AllReduce`. |
| `Z-slab DD` | Contiguous Z-axis domain decomposition across `2–8` NPUs using direct peer-to-peer (P2P) SDMA halo exchange overlapped behind interior AIV kernels. |
| `HybridParallelPool` | 2D parallelism (`P = P_s × P_d`) combining `P_s` shot groups with `P_d`-NPU Z-slab domain decomposition per shot group. |

---

## 5. Common Setup Pitfalls

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Missing required CANN HCCL files` during build | CANN environment not sourced or `ASCEND_HOME_PATH` unset | Run `source /usr/local/Ascend/cann/set_env.sh` or set `ASCEND_HOME_PATH` before `bash scripts/build_ascendc.sh`. |
| `libascendwave.so` not found at runtime | Native library not yet compiled or located in a custom directory | Run `bash scripts/build_ascendc.sh` or set `ASCENDWAVE_LIBRARY=/path/to/libascendwave.so`. |
| Wavefield diverges (`NaN` / `Inf`) | Time step `dt` exceeds the FDTD CFL stability bound | Reduce `dt` below the solver CFL limit (see [Conventions](conventions.md#4-cfl-stability-conditions)). |
| Out-of-memory during `requires_grad=True` | Full wavefield history (`k=0`) or large shot batch exceeds device HBM | Set `checkpoint_interval` (e.g. `k=10`–`40`) or pass `memory_budget_bytes` to auto-select $k \approx \sqrt{n_t}$; for volumes >64 GB use 3D Z-slab DD. |
| `result.backward()` called without freeing device buffers | Handle not closed when not using `with ... as res:` | Always wrap forward calls with `requires_grad=True` in a `with` context manager (or explicitly call `res.close()`). |
| `PyTorch is required for ascendwave.pytorch` | Base install omits optional `torch` | Install with `pip install -e ".[torch]"` or add `torch` to your environment. |

Next steps: read [Physical & Array Conventions](conventions.md) or browse the [Documentation Index](index.md).
