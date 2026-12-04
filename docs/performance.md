# Performance

All NPU measurements were collected on a single **Ascend 910B2** (`dav-2201`, 64 GB HBM, CANN 9.0.0, FP32) and compared against an **NVIDIA RTX 4090** (24 GB, PyTorch 2.6 CUDA / Deepwave 0.1.0, FP32).

## 1. Acoustic (`scalar2d` / `scalar3d`)

- **3D Acoustic (`128 × 128 × 128`, `16 × 16` survey, `nt=100`, 4th-order + CPML)**:
  - Forward: `0.029 s` (end-to-end wall `0.11 s`)
  - Forward + Backward (`requires_grad=True`): `0.088 s`

## 2. Electromagnetic (`maxwell2d` / `maxwell3d`, 2nd-order Yee + CPML)

| Solver & Grid (`pml=10`) | Shots × Receivers | `nt` | Ascend 910B2 | RTX 4090 (PyTorch CUDA) |
| --- | --- | ---: | ---: | --- |
| `maxwell2d` Fwd+Bwd `(220, 120)` | `50 × 200` | 200 (`ckpt=20`) | **0.3056 s** | 0.4546 s (2.85 GB) |
| `maxwell2d` Fwd+Bwd `(351, 1001)` | `50 × 200` | 200 (`ckpt=20`) | **4.1792 s** | OOM (>24 GB) |
| `maxwell3d` Fwd `(100, 100, 100)` | `50 × 400` | 200 | **1.6785 s** | 5.9921 s (2.91 GB) |
| `maxwell3d` Fwd `(100, 200, 200)` | `32 × 400` | 200 | **3.5044 s** | 15.8452 s |
| `maxwell3d` Fwd Overthrust `(187, 201, 201)` | `32 × 400` | 100 | **3.6963 s** | 12.9260 s (11.83 GB) |
| `maxwell3d` Fwd `(256, 256, 256)` | `16 × 400` | 100 | **4.2926 s** | 14.6951 s |
| `maxwell3d` Fwd+Bwd `(100, 100, 100)` | `50 × 400` | 100 (`ckpt=20`) | **5.0962 s** | OOM (>24 GB) |

## 3. Elastic (`elastic2d` / `elastic3d`, 4th-order Staggered Grid)

### 2D Elastic vs Deepwave CUDA (Marmousi `351 × 1001`, `nt=500`, `pml=10`)

| Mode | Shots × Receivers | Ascend 910B2 (Compute / Mem) | Deepwave RTX 4090 CUDA |
| --- | --- | ---: | --- |
| Forward | `1 × 200` | **0.0479 s** (0.03 GB) | 0.1991 s (0.06 GB) |
| Forward | `32 × 200` | **0.6568 s** (0.66 GB) | 0.5095 s (1.39 GB) |
| Forward | `100 × 500` | **2.1349 s** (2.12 GB) | 1.5536 s (4.37 GB) |
| Fwd + Bwd | `32 × 200` (`ckpt=25`) | **5.30 s** | OOM (>24 GB) |

### 3D Elastic vs PyTorch CUDA (`pml=10`)

| Mode & Grid | Shots × Receivers | `nt` | Ascend 910B2 (Compute / Mem) | RTX 4090 (PyTorch CUDA) |
| --- | --- | ---: | ---: | --- |
| Fwd `(100, 100, 100)` | `32 × 400` | 100 | **0.9009 s** (2.34 GB) | 8.8284 s (4.00 GB) |
| Fwd `(100, 200, 200)` | `16 × 400` | 100 | **1.3847 s** (3.79 GB) | 15.4658 s (6.68 GB) |
| Fwd Overthrust `(187, 201, 201)` | `16 × 400` | 100 | **2.5679 s** (6.70 GB) | 27.0547 s (11.54 GB) |
| Fwd + Bwd `(100, 100, 100)` | `16 × 400` (`ckpt=10`) | 50 | **2.0550 s** (18.20 GB) | OOM (>24 GB) |
