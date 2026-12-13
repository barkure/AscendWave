# Performance

All solvers are evaluated in IEEE-754 single precision (FP32) on:
- **8× Ascend 910B2** (`DAV_2201`, 48 AIV / 24 AIC per card, 64 GB HBM2e/card, 512 GB aggregate, 8×8 HCCS mesh, CANN 9.0.0)
- **1× Ascend 950PR** (`DAV_3510`, 56 AIV / 28 AIC, 128 GB HiBL 1.0, 248 KB physical / 221 KB usable UB, CANN 9.2.2)
- **1× NVIDIA RTX 4090** (48 GB GDDR6X, CUDA 12.4, PyTorch 2.6, DeepGPR / Deepwave)

## 1. Single-Card Cross-Generation & GPU Comparison (`pml=10`)

| Solver & Mode | Grid | Shots × Rec. | `nt` | `k` | Ascend 910B2 | Ascend 950PR | RTX 4090 |
| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: |
| `maxwell3d` Fwd (vs DeepGPR) | `100³` | `50 × 400` | 200 | -- | 1.6785 s (2.32 GB) | **1.0753 s** (2.32 GB) | 2.6693 s (2.76 GB) |
| `maxwell3d` Fwd (vs DeepGPR) | `100×200²` | `32 × 400` | 200 | -- | 3.5044 s (4.72 GB) | **2.3564 s** (4.72 GB) | 5.4272 s (5.54 GB) |
| `maxwell3d` Fwd (vs DeepGPR) | `187×201²` | `32 × 400` | 100 | -- | 3.6963 s (8.11 GB) | **2.1964 s** (8.11 GB) | 4.3612 s (9.23 GB) |
| `maxwell3d` Fwd+Bwd (vs DeepGPR) | `100³` | `50 × 400` | 100 | 20 | 5.0962 s (59.46 GB) | **2.8059 s** (59.46 GB) | OOM |
| `elastic3d` Fwd (vs Deepwave) | `100³` | `32 × 400` | 100 | -- | 0.9009 s (2.34 GB) | **0.6503 s** (2.34 GB) | 1.3832 s (7.20 GB) |
| `elastic3d` Fwd (vs Deepwave) | `100×200²` | `16 × 400` | 100 | -- | 1.3847 s (3.79 GB) | **1.1306 s** (3.79 GB) | 2.2566 s (11.50 GB) |
| `elastic3d` Fwd (vs Deepwave) | `187×201²` | `16 × 400` | 100 | -- | 2.5679 s (6.70 GB) | **2.1218 s** (6.70 GB) | 3.5157 s (19.29 GB) |
| `elastic3d` Fwd+Bwd (vs Deepwave) | `100³` | `16 × 400` | 50 | 10 | 2.0550 s (18.20 GB) | **0.7908 s** (18.20 GB) | 1.7632 s (38.84 GB) |

- On Ascend 910B2, fused 3D acoustic kernels run **28.9×** faster than eager PyTorch-NPU (`1235` vs `42.7` GFLOP/s).
- On Ascend 950PR with architecture-matched 221 KB UB tiling, AscendWave outperforms RTX 4090 by **1.66×–2.48×** across all eight workloads and executes single-card `1000³` (1.00B cells, 72.73 GB) `scalar3d` forward modeling in `3.3124 s`.

## 2. Checkpoint Interval Sweep (`elastic3d`, `100³`, 16 shots, `nt=60`)

| Metric / Device | `k=0` (Full) | `k=5` | `k=10` | `k=20` | `k=30` |
| --- | :---: | ---: | ---: | ---: | ---: |
| 910B2 Peak memory (GB) | OOM (>64) | 21.27 | **20.20** | 27.70 | 37.35 |
| 910B2 Fwd+Bwd time (s) | -- | 3.01 | 2.91 | **2.83** | 2.89 |
| 950PR Peak memory (GB) | 69.22 | 20.47 | **19.34** | 27.27 | 37.47 |
| 950PR Fwd+Bwd time (s) | **0.74** | 0.96 | 0.94 | 0.93 | 0.92 |

## 3. Multi-NPU 3D Z-Slab P2P Domain Decomposition (8× Ascend 910B2)

| Solver & Grid (`nt`) | NPUs | HBM (GB) | Wall (s) | Speedup / Scale | Overlap Gain | Rate |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| `elastic3d` `600³` (30) | 2/4/8 | 16.6–17.3 | 0.805 / 0.386 / 0.212 | **7.75×** (8N) | +12.7% | 30.5 Gcells/s |
| `maxwell3d` `600³` (30) | 2/4/8 | 7.5–7.6 | 0.255 / 0.137 / 0.075 | **6.72×** (8N) | +13.9% | 85.9 Gcells/s |
| `scalar3d` `600³` (30) | 2/4/8 | 16.6–17.3 | 0.166 / 0.092 / 0.053 | **6.20×** (8N) | +11.6% | 121.4 Gcells/s |
| `elastic3d` FWI `300³` (30) | 2/4/8 | 21.9–23.5 | 0.433 / 0.263 / 0.219 | **3.88×** (8N) | +8.9% (4N) | 3.7 Gcells/s |
| `elastic3d` `1000³` (20) | 2/4/8 | 73.3–75.0 | 1.725 / 0.862 / 0.439 | OOM (1N) | +16.2% | 45.6 Gcells/s |
| `elastic3d` FWI `460³` (30) | 2/4/8 | 72.4–75.9 | 1.661 / 0.882 / 0.527 | OOM (1N) | +7.0% | 5.5 Gcells/s |
| `maxwell3d` `1260³` (15) | 2/4/8 | 66.6–67.2 | 1.319 / 0.635 / 0.322 | OOM (1N) | +7.6% | 93.2 Gcells/s |
| `scalar3d` `1000³` (20) | 2/4/8 | 73.3–75.0 | 0.398 / 0.221 / 0.136 | OOM (1N) | +9.7% | 147.5 Gcells/s |
| `scalar3d` `1600³` (10) | 8 | 296.3 | 0.263 | 4.10B cells | -- | **155.6 Gcells/s** |
| `elastic3d` `1600³` (10) | 8 | 296.3 | 1.069 | 4.10B cells | -- | 38.3 Gcells/s |
| `maxwell3d` `2000³` (5) | 8 | 263.5 | 0.396 | **8.00B cells** | -- | 101.1 Gcells/s |
| `elastic3d` FWI `760³` (20) | 8 | 295.5 | 1.270 | 0.44B cells | -- | Fwd+Bwd |

Shot-level parallelism on 64-shot `scalar3d` Fwd+Bwd (`100³`, `nt=100`) achieves **5.90×** speedup on 8 NPUs with on-device HCCL AllReduce (`5.172 s` → `0.877 s`).
