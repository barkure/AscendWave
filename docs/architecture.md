# Architecture

AscendWave organizes all six 2D/3D wave solvers into a unified three-tier stack tailored to Huawei Ascend Da Vinci AI Vector (AIV) cores across hardware generations (Atlas A2/A3 `DAV_2201` and Atlas A5 `DAV_3510`):

1. **Python/NumPy Front-End (`src/ascendwave/{scalar,maxwell,elastic}/`)**: validates inputs, prepares padded grids and absorbing boundary profiles, exposes explicit forward and VJP (`backward`) calls, and manages deterministic device-memory release via context managers.
2. **Host Runtime & Multi-NPU Orchestration (`src/ascendwave/`)**:
   - `common/grid2d.py`, `common/grid3d.py`: 8-float (32-byte) aligned grid extension, cropping, and boundary gradient folding
   - `common/checkpoint.py`: device-free $O(\sqrt{n_t})$ segmented checkpoint interval planner (`plan_checkpoint`)
   - `common/runtime.py`: dynamic device capability discovery (`aclrtGetDeviceInfo`) and shared-library loader
   - `shot_pool.py` & `distributed.py`: NUMA-pinned multi-process shot parallelism (`MultiNPUShotPool`) and HCCL AllReduce gradient synchronization
   - `domain_decomp/`: native 3D Z-slab peer-to-peer (P2P) SDMA domain decomposition with boundary-first dual-stream compute/communication overlap
   - `hybrid/`: 2D hybrid parallelism (`HybridParallelPool`, $P = P_s \times P_d$) combining shot groups with Z-slab P2P domain decomposition
3. **Native Ascend C Kernels & C++ Host Drivers (`src/ascendwave/csrc/`)**:
   - Runtime & collectives: `runtime.h/.cpp` (per-device locked `DevicePool` and dynamic core/UB queries), `hccl_comm.h/.cpp`, `checkpoint.h`, `callback.h`, `dd_common.h`, `ub_tile_copy.h`, `ub_tile_buffer.h`
   - Acoustic: `scalar2d.cpp`, `scalar3d.cpp`, `scalar3d_dd_npu.cpp` + `scalar*kernels.h`
   - Electromagnetic: `maxwell2d.cpp`, `maxwell3d.cpp`, `maxwell3d_dd_npu.cpp` + `maxwell*kernels.h`
   - Elastic: `elastic2d.cpp`, `elastic3d.cpp`, `elastic3d_dd_npu.cpp` + `elastic*kernels.h`

## Key Design Principles

- **Cross-generation UB tiling & double buffering**: `scripts/build_ascendc.sh` automatically selects architecture-matched UB tile budgets (`192 KB` on `dav-2201`, `221 KB` usable on `dav-3510`), overlapping `MTE2` loads, `Vector` stencil execution, and `MTE3` write-backs across alternating UB buffer sets.
- **Conflict-free gather adjoints**: two-stage local-staging and halo-gather adjoint stencils plus spatially partitioned cross-shot gradient accumulation eliminate cross-core atomic contention.
- **Two-level latency hiding**: intra-core UB double buffering hides off-chip memory latency, while inter-NPU boundary-first dual-stream P2P Z-slab overlap hides SDMA halo transfers behind interior AIV computation.

CPU reference implementations under `tests/reference/` serve strictly as verification oracles and are never invoked during NPU execution.
