# Architecture

All six solvers share a unified layered architecture tailored to the Ascend 910B Da Vinci AIV (AI Vector Core) design:

1. **Python Front-End (`src/ascendwave/{scalar,maxwell,elastic}/`)**: validates runtime inputs, prepares extended grids and absorbing boundary profiles, and invokes `build/libascendwave.so` via `ctypes`.
2. **Common Runtime (`src/ascendwave/common/`)**:
   - `grid2d.py` / `grid3d.py`: 8-float (32-byte) aligned grid extension, cropping, and boundary gradient folding
   - `checkpoint.py`: memory-aware checkpoint interval planner (`plan_checkpoint`)
   - `runtime.py`: device discovery and shared-library loader
3. **Native Ascend C Kernels & Host Drivers (`src/ascendwave/csrc/`)**:
   - Shared headers: `runtime.h/.cpp`, `checkpoint.h`, `callback.h`, `ub_tile_copy.h` (multi-row UB sliding window and 32B-aligned transfers), `ub_tile_buffer.h`, `scalar_coeff_io.h`
   - Acoustic: `scalar2d.cpp` + `scalar2d_{kernels,dispatch,4th_order_kernels}.h`; `scalar3d.cpp` + `scalar3d_{interior,zy_pml,general,source_receiver}_kernels.h`
   - Electromagnetic: `maxwell2d.cpp` + `maxwell2d_kernels.h`; `maxwell3d.cpp` + `maxwell3d_kernels.h`
   - Elastic: `elastic2d.cpp` + `elastic2d_kernels.h`; `elastic3d.cpp` + `elastic3d_kernels.h`

Key design principles:
- **Runtime generality**: task partitioning, boundary strips, and x-tail masks are computed from runtime grid dimensions with no model-specific assumptions.
- **On-chip UB sliding window & double buffering**: 48 AIV cores reuse multi-row windows in 192 KB per-core UB and overlap `MTE2`, `Vector`, and `MTE3` pipelines.
- **Conflict-free adjoints**: gather-based adjoint stencils and spatially partitioned cross-shot gradient reduction eliminate cross-core atomic contention.

CPU reference implementations under `tests/reference/` serve strictly as slow verification oracles and are never used in production execution.
