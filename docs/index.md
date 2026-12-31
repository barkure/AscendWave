# AscendWave Documentation

**AscendWave** is an open-source, differentiable multi-physics wave modeling and
full-waveform inversion (FWI) library supporting 2D and 3D **acoustic**, **electromagnetic
(Maxwell / GPR)**, and **elastic** finite-difference time-domain (FDTD) solvers natively
on Huawei Ascend NPUs (Atlas A2 / A3 / A5).

Start with the [Quickstart Guide](quickstart.md) if you are setting up AscendWave for the
first time, or jump directly to the section matching your task.

---

## Tutorials & Examples

Self-contained scripts (all run natively on an Ascend NPU host; on a CPU-only machine they
run offline checkpoint/CFL planning and CPU Z-slab domain-decomposition verification):

- [Quickstart Guide](quickstart.md) — install AscendWave, build `libascendwave.so` for `dav-2201` or `dav-3510`, and run CLI verification.
- [`examples/01_acoustic_fwi.py`](../examples/01_acoustic_fwi.py) — 2D/3D acoustic forward modeling (`scalar2d` / `scalar3d`), exact discrete `.backward()`, dot-product verification, and a compact FWI update.
- [`examples/02_maxwell_gpr_fwi.py`](../examples/02_maxwell_gpr_fwi.py) — 2D/3D electromagnetic (Maxwell / GPR) dual-parameter $(\varepsilon_r, \sigma)$ forward and adjoint modeling (`maxwell2d` / `maxwell3d`).
- [`examples/03_elastic_pytorch_fwi.py`](../examples/03_elastic_pytorch_fwi.py) — 2D/3D elastic velocity–stress modeling (`elastic2d` / `elastic3d`) and `ascendwave.pytorch` autograd integration via `vp_vs_rho_to_lame`.
- [`examples/04_multi_npu_planning_and_dd.py`](../examples/04_multi_npu_planning_and_dd.py) — offline shot/Z-slab/hybrid partitioning, distributed checkpoint planning, and live CPU 3D elastic Z-slab domain-decomposition forward + adjoint dot-product verification.

## How-to Guides

Task-oriented guides for real modeling and inversion workflows:

- [Solvers & Checkpointing](guides/solvers_and_checkpointing.md) — selecting solvers, boundary padding, $O(\sqrt{n_t})$ checkpoint intervals, forward callbacks, and adjoint verification.
- [PyTorch & FWI](guides/pytorch_and_fwi.md) — integrating `ascendwave.pytorch` with custom losses, regularization, neural priors, and multi-scale FWI loops.
- [Multi-NPU Scaling](guides/multi_npu_scaling.md) — cross-generation `dav-2201` / `dav-3510` builds, `MultiNPUShotPool`, 3D Z-slab P2P domain decomposition, `HybridParallelPool`, and runtime environment variables.

## Reference

Exact specifications and public API signatures:

- [Physical & Array Conventions](conventions.md) — coordinate axes, SI units, CFL stability bounds, PDE discretizations, array shapes, and adjoint sign conventions.
- [API Reference](api.md) — complete reference for every symbol exported by `ascendwave`, `ascendwave.pytorch`, and the `ascendwave` CLI.

## Explanation

Design rationale and measured hardware performance:

- [Architecture](architecture.md) — three-tier stack, Da Vinci AIV / Unified Buffer double buffering, conflict-free gather adjoints, and multi-NPU latency hiding.
- [Performance](performance.md) — verified Ascend 910B2, Ascend 950PR, and NVIDIA RTX 4090 single-NPU benchmarks, checkpoint sweeps, and 8-NPU scaling tables.
