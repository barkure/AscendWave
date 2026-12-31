# Multi-NPU Scaling & Cross-Generation Builds

How to build AscendWave across Da Vinci hardware generations (`dav-2201` and `dav-3510`),
scale shots with `MultiNPUShotPool`, partition ultra-large 3D volumes across 2–8 NPUs via
Z-slab P2P domain decomposition, combine both via `HybridParallelPool`, and tune runtime
environment variables.

---

## 1. Cross-Generation Native Builds

`scripts/build_ascendc.sh` compiles all single-NPU and 3D Z-slab domain-decomposition
kernels into a single shared library (`build/libascendwave.so`):

```bash
source /usr/local/Ascend/cann/set_env.sh

# Atlas A2 (910B1–B4, 910B2C) & Atlas A3 (910_93):
ASCENDWAVE_ARCH=dav-2201 bash scripts/build_ascendc.sh

# Atlas A5 (Ascend 950PR, 950DT):
ASCENDWAVE_ARCH=dav-3510 bash scripts/build_ascendc.sh
```

At runtime, AscendWave queries device capabilities via ACL (`device_info(device)` returns
`DeviceInfo(device, soc_name, aiv_cores, aic_cores, ub_bytes)`) rather than hardcoding
core counts.

---

## 2. Shot-Level Parallelism (`MultiNPUShotPool`)

Use `MultiNPUShotPool` when the 3D volume fits on a single NPU (with checkpointing) and
you want to distribute many independent shots across `2–8` NPUs with on-device HCCL
`AllReduce` gradient reduction:

```python
import ascendwave as aw

with aw.MultiNPUShotPool(devices=range(4), pin_numa=True, backend="hccl") as pool:
    res = pool.run(
        "maxwell3d",
        (eps_r, sigma),
        dict(
            grid_spacing=dx, dt=dt,
            source_amplitudes=wavelets,          # e.g. 64 shots split 16/NPU
            source_locations=src_loc,
            receiver_locations=rec_loc,
            pml_width=12, checkpoint_interval=31,
        ),
        receiver_gradient=residual,              # pass None for forward-only
    )
    grad_eps, grad_sig = res.gradients.epsilon_r, res.gradients.sigma
```

- Spawns one persistent OS process per NPU and optionally pins each worker to its local
  CPU NUMA node detected via `detect_npu_numa_cpus()` (`npu-smi info -t topo`).
- Amortizes HCCL communicator setup and worker startup across all FWI iterations.

---

## 3. 3D Z-Slab P2P Domain Decomposition (`domain_decomp`)

Use Z-slab domain decomposition when a single 3D volume exceeds single-NPU HBM (e.g.
`>64 GB` on Ascend 910B2) or when strong scaling a single shot across `2–8` NPUs:

```python
import ascendwave as aw

# Forward modeling up to multi-billion-cell volumes (e.g. 1600^3 or 2000^3 on 8 NPUs)
res = aw.elastic3d_dd_npu(
    lamb, mu, buoyancy, grid_spacing=dx, dt=dt,
    source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
    pml_width=10, devices=range(8),
    overlap=True,     # boundary-first dual-stream P2P SDMA overlap
    use_cache=True,   # reuse allocated HBM slabs across calls
)

# Checkpointed 3D elastic FWI across 8 NPUs (up to 760^3)
fwi_res = aw.elastic3d_dd_fwi_npu(
    lamb, mu, buoyancy, grid_spacing=dx, dt=dt,
    source_amplitudes=wavelet, source_locations=src, receiver_locations=rec,
    receiver_gradient=residual,
    pml_width=10, checkpoint_interval=10, devices=range(8), overlap=True,
)

# Release cached HBM slabs before changing grid shapes
aw.clear_hbm_cache()
```

Analogous forward entry points exist for acoustic (`scalar3d_dd_npu`) and electromagnetic
(`maxwell3d_dd_npu`) 3D Z-slab domain decomposition. Passing `shape=(nz, ny, nx)` with
material arrays set to `None` enables memory-bounded homogeneous benchmark runs without
allocating massive host arrays.

---

## 4. 2D Hybrid Parallelism (`HybridParallelPool`)

Combine shot groups (`P_s`) and Z-slab domain decomposition (`P_d`) across `P = P_s × P_d`
NPUs—for example, 4 shot groups × 2-NPU Z-slabs on an 8-NPU node:

```python
from ascendwave import HybridParallelPool

with HybridParallelPool(
    devices=range(8), domain_size=2, pin_numa=True, backend="hccl",
) as pool:
    res = pool.run(
        "elastic3d",
        (lamb, mu, buoyancy),
        dict(
            grid_spacing=(dx, dx, dx), dt=dt,
            source_amplitudes=wavelets, source_locations=src,
            receiver_locations=rec, pml_width=10, checkpoint_interval=10,
        ),
        receiver_gradient=residual,
        overlap=True,
    )
```

---

## 5. Environment Variables Reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `ASCEND_HOME_PATH` | `/usr/local/Ascend/cann` | Path to Huawei CANN toolkit used by `scripts/build_ascendc.sh`. |
| `ASCENDWAVE_ARCH` | `dav-2201` | BiSheng `--npu-arch` target (`dav-2201` for A2/A3; `dav-3510` / `dav-c310` for A5). |
| `ASCENDWAVE_PREFETCH_NEXT` | `0` | Set to `1` at build time to enable experimental scalar next-tile prefetching. |
| `ASCENDWAVE_LIBRARY` | `build/libascendwave.so` | Override path to the compiled shared library loaded at runtime. |
| `ASCENDWAVE_DD_LIBRARY` | *(uses `ASCENDWAVE_LIBRARY`)* | Optional separate shared library path for standalone 3D Z-slab DD builds. |
| `ASCENDWAVE_NUM_AIV` | *(auto-queried via ACL)* | Override active AIV core count per NPU (for ablation / profiling). |
| `ASCENDWAVE_UB_BYTES` | *(auto-queried via ACL)* | Override per-core UB byte budget (for tiling ablations). |
| `ASCENDWAVE_POOL_MAX_GB` | *(runtime default)* | Cap per-device pooled HBM cache size in GB inside `DevicePool`. |

---

## 6. Benchmark & Scaling Scripts

All multi-NPU and cross-generation benchmarks live under `scripts/`:

```bash
uv run python scripts/bench_single_card_crossgen.py --help
uv run python scripts/bench_multi_npu_scaling.py --help
uv run python scripts/bench_dd_npu.py --help
uv run python scripts/bench_dd_fwi_npu.py --help
uv run python scripts/bench_dd_em_scalar_npu.py --help
uv run python scripts/bench_hybrid_npu.py --help
```
