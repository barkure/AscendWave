# API Reference

Complete reference for all symbols exported by `ascendwave`, `ascendwave.pytorch`, and the
`ascendwave` CLI.

---

## 1. Acoustic Solvers (`ascendwave.scalar`)

### `scalar2d` / `scalar3d`

```python
scalar2d(
    velocity, grid_spacing, dt, *,
    source_amplitudes=None, source_locations=None, receiver_locations=None,
    accuracy=2, pml_width=10, pml_freq=25.0, max_velocity=None,
    backend="npu", device=0, requires_grad=False,
    checkpoint_interval=None, memory_budget_bytes=None, memory_reserve_bytes=0,
    receiver_stride=1, initial_state=None, return_state=False,
    nt=None, sample_steps=1, forward_callback=None, callback_frequency=1,
) -> ScalarResult
```

`scalar3d` has the identical signature for 3D `(nz, ny, nx)` velocity volumes and `(dz, dy, dx)` spacing.

- **`accuracy`**: Spatial finite-difference order (`2`, `4`, `6`, or `8`).
- **`requires_grad`**: When `True`, retains an adjoint context on device. Always use inside a `with` block (`with aw.scalar3d(..., requires_grad=True) as res:`).
- **`checkpoint_interval`**: `None` (auto-plan), `0` (store full history), or `k >= 1` (segmented checkpointing every `k` steps).
- **`forward_callback`**: Callable receiving a `CallbackState` every `callback_frequency` steps.

### `ScalarResult` & `ScalarGradient`

- **`ScalarResult`** fields: `receivers`, `wavefield`, `times`, `backend`, `elapsed_seconds`, `compute_seconds`, `device_bytes`, `host_history_bytes`, `storage_plan`, `timings`, `final_state`. Methods: `.backward(receiver_gradient) -> ScalarGradient`, `.close()`.
- **`ScalarGradient`** fields: `velocity`, `source_amplitudes`, `elapsed_seconds`, `compute_seconds`, `timings`.

---

## 2. Electromagnetic Solvers (`ascendwave.maxwell`)

### `maxwell2d`

```python
maxwell2d(
    epsilon_r, sigma, dx, dt, *,
    dy=None, source_locations=None, receiver_locations=None,
    source_amplitudes=None, pml_width=10, receiver_stride=1,
    requires_grad=False, backend="auto", device=0, checkpoint_interval=None,
) -> MaxwellResult
```

### `maxwell3d`

```python
maxwell3d(
    epsilon_r, sigma, grid_spacing, dt, *,
    source_locations=None, receiver_locations=None, source_amplitudes=None,
    pml_width=6, receiver_stride=1, requires_grad=False,
    backend="auto", device=0, checkpoint_interval=None,
) -> MaxwellResult
```

### `MaxwellResult` & `MaxwellGradient`

- **`MaxwellResult`** fields: `receivers`, `ez_final`, `time`, `backend`, `requires_grad`, `compute_seconds`, `device_bytes`, `callback_steps`, `checkpoint_plan`. Methods: `.backward(receiver_gradient) -> MaxwellGradient`, `.close()`.
- **`MaxwellGradient`** fields: `epsilon_r`, `sigma`, `source_amplitudes`.

---

## 3. Elastic Solvers (`ascendwave.elastic`)

### `elastic2d` / `elastic3d`

```python
elastic2d(
    lamb, mu, buoyancy, grid_spacing, dt,
    source_amplitudes=None, source_locations=None, receiver_locations=None,
    pml_width=10, pml_freq=15.0, receiver_stride=1,
    requires_grad=False, checkpoint_interval=None, device=0, backend="auto",
) -> ElasticResult

elastic3d(
    lamb, mu, buoyancy, grid_spacing, dt,
    source_amplitudes=None, source_locations=None, receiver_locations=None,
    pml_width=6, receiver_stride=1,
    requires_grad=False, checkpoint_interval=None, device=0, backend="auto",
) -> ElasticResult
```

### `vp_vs_rho_to_lame`

```python
vp_vs_rho_to_lame(vp, vs, rho, dtype=np.float32) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

Converts `(vp, vs, rho)` arrays into `(lamb, mu, buoyancy)`.

### `ElasticResult` & `ElasticGradient`

- **`ElasticResult`** fields: `receivers`, `vy_final` (2D) / `vz_final` (3D), `time`, `backend`, `requires_grad`, `compute_seconds`, `device_bytes`, `checkpoint_plan`. Methods: `.backward(receiver_gradient) -> ElasticGradient`, `.close()`.
- **`ElasticGradient`** fields: `lamb`, `mu`, `buoyancy`, `source_amplitudes`.

---

## 4. PyTorch Autograd Module (`ascendwave.pytorch`)

Optional dependency (`pip install -e ".[torch]"`). All six propagators wrap native Ascend C
forward and discrete-adjoint kernels inside `torch.autograd.Function`:

- `ascendwave.pytorch.scalar2d(velocity, grid_spacing, dt, *, source_amplitudes=None, source_locations=None, receiver_locations=None, **kwargs) -> torch.Tensor`
- `ascendwave.pytorch.scalar3d(...) -> torch.Tensor`
- `ascendwave.pytorch.maxwell2d(epsilon_r, sigma, dx, dt, *, dy=None, ...) -> torch.Tensor`
- `ascendwave.pytorch.maxwell3d(epsilon_r, sigma, grid_spacing, dt, *, ...) -> torch.Tensor`
- `ascendwave.pytorch.elastic2d(lamb, mu, buoyancy, grid_spacing, dt, *, ...) -> torch.Tensor`
- `ascendwave.pytorch.elastic3d(...) -> torch.Tensor`
- `ascendwave.pytorch.vp_vs_rho_to_lame(vp, vs, rho) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]` (differentiable PyTorch conversion)

When inputs are `torch_npu` tensors and `device` is not explicitly specified in `kwargs`,
the NPU device index is inferred automatically from the tensor device.

---

## 5. Multi-NPU Execution & Domain Decomposition

### Shot-Level Parallelism

- **`MultiNPUShotPool(devices, pin_numa=True, backend="hccl")`**: Persistent SPMD pool (1 OS process per NPU, optional NUMA pinning via `detect_npu_numa_cpus()`). Call `.run(solver_name, model_args, kwargs, receiver_gradient=None) -> ShotParallelResult` and close via context manager or `.close()`.
- **`run_multi_device(solver, *args, devices=None, backend="threads", reduce="hccl", ...) -> DistributedResult`**: Thread- or communicator-backed shot-parallel runner.
- **`reduce_gradient_tree(local_grad, communicator)`**: All-reduces model gradients across a `Communicator` while leaving shot-local source gradients intact.

### 3D Z-Slab P2P Domain Decomposition (`ascendwave.domain_decomp`)

- **`scalar3d_dd_npu(velocity, grid_spacing, dt, source_amplitudes, source_locations, receiver_locations, pml_width=10, pml_freq=25.0, max_velocity=None, devices=(0, 1), receiver_stride=1, use_cache=True, overlap=True, return_u_final=True, shape=None) -> Scalar3DDDNpuResult`**
- **`maxwell3d_dd_npu(epsilon_r, sigma, grid_spacing, dt, source_amplitudes, source_locations, receiver_locations, pml_width=6, devices=(0, 1), receiver_stride=1, use_cache=True, overlap=True, return_ez_final=True, shape=None) -> Maxwell3DDDNpuResult`**
- **`elastic3d_dd_npu(lamb, mu, buoyancy, grid_spacing, dt, source_amplitudes, source_locations, receiver_locations, pml_width=10, devices=(0, 1), receiver_stride=1, use_cache=True, overlap=True, return_vz_final=True, shape=None) -> Elastic3DDDNpuResult`**
- **`elastic3d_dd_fwi_npu(lamb, mu, buoyancy, grid_spacing, dt, source_amplitudes, source_locations, receiver_locations, receiver_gradient, pml_width=10, checkpoint_interval=10, devices=(0, 1), receiver_stride=1, use_cache=False, overlap=True, return_grads=True, shape=None) -> Elastic3DDDFwiNpuResult`**
- **`clear_hbm_cache()`**: Frees persistent native DD HBM workspace caches on all devices.
- **`elastic3d_domain_decomp(..., world_size=2, receiver_gradient=None) -> ElasticDDResult`**: Pure-CPU 3D elastic Z-slab forward + exact adjoint reference for deterministic offline verification.
- **`partition_z_slabs(lz, halo, world_size) -> list[ZSlabLayout]`**: Computes contiguous Z-slab layouts with ghost halos.

### 2D Hybrid Parallelism (`ascendwave.hybrid`)

- **`HybridParallelPool(devices, domain_size=2, pin_numa=True, backend="hccl")`**: Combines `len(devices) // domain_size` shot groups with `domain_size`-NPU Z-slab DD per group. Call `.run(solver_name, model_args, kwargs, receiver_gradient=None, overlap=True, use_cache=True) -> HybridParallelResult`.
- **`partition_hybrid_groups(devices, domain_size) -> list[list[int]]`**: Splits unique device IDs into contiguous DD groups.

---

## 6. Utilities, Planning & Runtime

- **`ricker(frequency, nt, dt, *, peak_time=None) -> np.ndarray`**: Zero-phase Ricker wavelet sampled at $t = 0, \Delta t, \dots, (n_t - 1)\Delta t$.
- **`CallbackState`**: Forward step snapshot passed to `forward_callback` with `.wavefield_names()` and `.get_wavefield(name, view="inner")`.
- **`partition_shots(total_shots, world_size, *, weights=None) -> tuple[slice, ...]`**: Splits shots into contiguous rank slices.
- **`plan_distributed_checkpoint(...) -> DistributedCheckpointPlan`** and `ascendwave.common.checkpoint.plan_checkpoint(...)`: Device-free $O(\sqrt{n_t})$ segmented checkpoint memory planners.
- **`DeviceInfo`**, **`device_count()`**, **`device_info(device=0)`**, **`device_free_memory(device=0)`**: Runtime SoC, AIV/AIC core count, UB size, and HBM queries.
- **`HcclCommunicator`**, **`get_hccl_group(devices)`**, **`clear_hccl_group_cache()`**: Managed Ascend HCCL collective handles.
- **`LocalCommGroup`**, **`LocalCommunicator`**, **`Communicator`**: In-memory CPU collective interfaces for deterministic multi-rank tests.

---

## 7. Command-Line Interface

```bash
uv run ascendwave doctor        # JSON report of Python, native library path, and visible NPUs
uv run ascendwave scalar-smoke  # 3D acoustic NPU forward + adjoint dot-product smoke test
```
