#!/usr/bin/env python3
"""Verify AscendWave discrete adjoints via dot-product and central FD checks.

For each selected solver this script performs:
  1. Linear source-wavelet dot-product test (zero initial state):
       lhs = <F(m, dq), dd>
       rhs = <dq, (dF/dq)^T dd>
  2. Nonlinear medium-parameter central finite-difference directional test on
     J(m) = <F(m, q), dd_scaled> for every physical parameter:
       fd  = (J(m + eps * dm) - J(m - eps * dm)) / (2 * eps)
       adj = <grad_m J(m), dm>

Relative error is |a - b| / max(|a|, |b|, 1e-30). Exit status is non-zero if
any check is non-finite, identically zero, or exceeds --tol.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import (  # noqa: E402
    ALL_SOLVERS,
    SOLVER_MATERIAL_PARAMS,
    build_two_layer_fixture,
    close_result,
    environment_metadata,
    format_ascii_table,
    parse_solvers,
    run_solver_forward,
    write_json,
)


def _rel_error(lhs: float, rhs: float) -> tuple[float, float]:
    abs_err = abs(lhs - rhs)
    rel_err = abs_err / max(abs(lhs), abs(rhs), 1e-30)
    return float(abs_err), float(rel_err)


def _smooth_array(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    out = arr.astype(np.float64, copy=True)
    for _ in range(passes):
        for axis in range(out.ndim):
            if out.shape[axis] < 3:
                continue
            left = np.take(out, range(0, out.shape[axis] - 2), axis=axis)
            mid = np.take(out, range(1, out.shape[axis] - 1), axis=axis)
            right = np.take(out, range(2, out.shape[axis]), axis=axis)
            updated = out.copy()
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(1, out.shape[axis] - 1)
            updated[tuple(sl)] = 0.25 * left + 0.5 * mid + 0.25 * right
            out = updated
    return out


def _interior_direction(
    solver: str,
    param_name: str,
    params: dict[str, np.ndarray],
    rng: np.random.Generator,
    dtype,
) -> tuple[np.ndarray, float]:
    """Generate a smooth scaled interior perturbation keeping CPML bounds fixed."""
    base = params[param_name].astype(np.float64)
    mask = np.zeros(base.shape, dtype=bool)
    mask[(slice(1, -1),) * base.ndim] = True

    if solver == "maxwell2d" and param_name == "epsilon_r":
        # maxwell2d derives CPML vmax from min(epsilon_r); hold that extremum fixed.
        eps_min = float(np.min(base))
        mask &= base > 1.01 * eps_min
    elif solver == "elastic2d":
        # elastic2d derives CPML damping from max(vp); hold that extremum fixed.
        vp2 = (
            params["lamb"].astype(np.float64) + 2.0 * params["mu"].astype(np.float64)
        ) * params["buoyancy"].astype(np.float64)
        mask &= vp2 < (0.99 ** 2) * float(np.max(vp2))

    if not np.any(mask):
        raise ValueError(
            f"no valid interior perturbation cells for {solver}.{param_name}"
        )

    raw = _smooth_array(rng.standard_normal(base.shape), passes=2)
    raw = np.where(mask, raw, 0.0)
    peak = float(np.max(np.abs(raw)))
    if peak == 0.0:
        raw = np.where(mask, 1.0, 0.0)
        peak = 1.0
    scale = max(float(np.median(np.abs(base[mask]))), 1e-12)
    direction = (raw / peak * scale).astype(dtype)
    return direction, scale


def _validate_perturbed(solver: str, param_name: str, values: np.ndarray, eps: float) -> None:
    lo = float(np.min(values))
    if not np.isfinite(values).all():
        raise ValueError(f"{solver}.{param_name} became non-finite for eps={eps}")
    if param_name == "epsilon_r" and lo < 1.0:
        raise ValueError(f"{solver}.epsilon_r dropped below 1.0 ({lo}); reduce --eps")
    if param_name == "sigma" and lo < 0.0:
        raise ValueError(f"{solver}.sigma dropped below 0.0 ({lo}); reduce --eps")
    if param_name in ("velocity", "lamb", "mu", "buoyancy") and lo <= 0.0:
        raise ValueError(f"{solver}.{param_name} became non-positive ({lo}); reduce --eps")


def verify_solver(
    solver: str,
    *,
    backend: str,
    device: int,
    checkpoint_interval: int | None,
    nt: int,
    seed: int,
    eps: float,
    tol: float,
) -> list[dict]:
    """Run source dot-product and material central-FD checks for one solver."""
    dtype = np.float64 if backend == "cpu" else np.float32
    rng = np.random.default_rng(seed + ALL_SOLVERS.index(solver) * 1009)
    fixture = build_two_layer_fixture(
        solver,
        shots=2,
        n_receivers=4,
        nt=nt,
        dtype=dtype,
        compact_geometry=True,
    )

    records: list[dict] = []

    # 1. Linear source-wavelet dot-product test with zero initial state.
    dq = rng.standard_normal(fixture["source_amplitudes"].shape).astype(dtype)
    res_lin = run_solver_forward(
        solver,
        fixture,
        backend=backend,
        device=device,
        requires_grad=True,
        checkpoint_interval=checkpoint_interval,
        source_amplitudes_override=dq,
    )
    try:
        rec_dq = np.asarray(res_lin.receivers, dtype=np.float64)
        dd_raw = rng.standard_normal(rec_dq.shape)
        rms_lin = float(np.sqrt(np.mean(rec_dq * rec_dq)))
        dd_lin = (dd_raw / max(rms_lin, 1e-30)).astype(dtype)
        grad_lin = res_lin.backward(dd_lin)
        adj_q = np.asarray(grad_lin.source_amplitudes, dtype=np.float64)
    finally:
        close_result(res_lin)

    lhs = float(np.sum(rec_dq * dd_lin.astype(np.float64)))
    rhs = float(np.sum(dq.astype(np.float64) * adj_q))
    abs_err, rel_err = _rel_error(lhs, rhs)
    nontrivial = max(abs(lhs), abs(rhs)) > 0.0
    passed = bool(np.isfinite(rel_err) and nontrivial and rel_err <= tol)
    records.append(
        {
            "solver": solver,
            "check": "dot_product",
            "parameter": "source_amplitudes",
            "lhs": lhs,
            "rhs": rhs,
            "abs_err": abs_err,
            "rel_err": rel_err,
            "nontrivial": nontrivial,
            "passed": passed,
        }
    )

    # 2. Nonlinear medium-parameter central finite-difference gradient check.
    q0 = rng.standard_normal(fixture["source_amplitudes"].shape).astype(dtype)
    res_base = run_solver_forward(
        solver,
        fixture,
        backend=backend,
        device=device,
        requires_grad=True,
        checkpoint_interval=checkpoint_interval,
        source_amplitudes_override=q0,
    )
    try:
        rec_base = np.asarray(res_base.receivers, dtype=np.float64)
        rms_base = float(np.sqrt(np.mean(rec_base * rec_base)))
        dd_fd = (rng.standard_normal(rec_base.shape) / max(rms_base, 1e-30)).astype(dtype)
        dd_fd64 = dd_fd.astype(np.float64)
        grad_base = res_base.backward(dd_fd)
        grads = {
            name: np.asarray(getattr(grad_base, name), dtype=np.float64)
            for name in SOLVER_MATERIAL_PARAMS[solver]
        }
    finally:
        close_result(res_base)

    def eval_objective(params_mod: dict[str, np.ndarray]) -> float:
        res_mod = run_solver_forward(
            solver,
            fixture,
            backend=backend,
            device=device,
            requires_grad=False,
            params_override=params_mod,
            source_amplitudes_override=q0,
        )
        try:
            rec_mod = np.asarray(res_mod.receivers, dtype=np.float64)
        finally:
            close_result(res_mod)
        return float(np.sum(rec_mod * dd_fd64))

    for param_name in SOLVER_MATERIAL_PARAMS[solver]:
        dm, scale = _interior_direction(solver, param_name, fixture["params"], rng, dtype)
        base_arr = fixture["params"][param_name]
        plus_arr = (base_arr + dtype(eps) * dm).astype(dtype)
        minus_arr = (base_arr - dtype(eps) * dm).astype(dtype)
        _validate_perturbed(solver, param_name, plus_arr, eps)
        _validate_perturbed(solver, param_name, minus_arr, eps)

        params_plus = dict(fixture["params"])
        params_plus[param_name] = plus_arr
        params_minus = dict(fixture["params"])
        params_minus[param_name] = minus_arr

        j_plus = eval_objective(params_plus)
        j_minus = eval_objective(params_minus)
        fd = float((j_plus - j_minus) / (2.0 * eps))
        adj = float(np.sum(grads[param_name] * dm.astype(np.float64)))
        abs_err, rel_err = _rel_error(fd, adj)
        nontrivial = max(abs(fd), abs(adj)) > 0.0
        passed = bool(np.isfinite(rel_err) and nontrivial and rel_err <= tol)
        records.append(
            {
                "solver": solver,
                "check": "central_fd",
                "parameter": param_name,
                "fd": fd,
                "adj": adj,
                "abs_err": abs_err,
                "rel_err": rel_err,
                "eps": float(eps),
                "param_scale": float(scale),
                "nontrivial": nontrivial,
                "passed": passed,
            }
        )

    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify AscendWave discrete adjoints via dot-product and central FD tests."
    )
    parser.add_argument(
        "--solvers",
        default="all",
        help=f"Comma-separated solvers ({','.join(ALL_SOLVERS)}) or 'all'.",
    )
    parser.add_argument(
        "--backend",
        choices=("cpu", "npu"),
        default="cpu",
        help="Execution backend: 'cpu' uses tests/reference FP64 oracles; 'npu' runs Ascend C FP32.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="NPU device index when --backend npu is selected.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Optional checkpoint segment length (0 forces full history; omitted selects auto).",
    )
    parser.add_argument(
        "--nt",
        type=int,
        default=12,
        help="Number of FDTD time steps (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic NumPy RNG seed (default: 42).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=None,
        help="Relative central FD step size (default: 1e-6 for cpu FP64, 5e-3 for npu FP32).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Maximum allowed relative error (default: 1e-6 for cpu FP64, 1e-2 for npu FP32).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for deterministic JSON verification report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    solvers = parse_solvers(args.solvers, allowed=ALL_SOLVERS)
    if args.nt < 3:
        parser.error("--nt must be >= 3 so wave energy propagates to offset receivers")
    if args.checkpoint_interval is not None and args.checkpoint_interval < 0:
        parser.error("--checkpoint-interval must be nonnegative")

    eps = (1e-6 if args.backend == "cpu" else 5e-3) if args.eps is None else float(args.eps)
    tol = (1e-6 if args.backend == "cpu" else 1e-2) if args.tol is None else float(args.tol)
    if not np.isfinite(eps) or eps <= 0.0:
        parser.error("--eps must be finite and positive")
    if not np.isfinite(tol) or tol < 0.0:
        parser.error("--tol must be finite and nonnegative")

    all_records: list[dict] = []
    for solver in solvers:
        all_records.extend(
            verify_solver(
                solver,
                backend=args.backend,
                device=args.device,
                checkpoint_interval=args.checkpoint_interval,
                nt=args.nt,
                seed=args.seed,
                eps=eps,
                tol=tol,
            )
        )

    all_passed = all(row["passed"] for row in all_records)
    rows = []
    for rec in all_records:
        v1 = rec["lhs"] if rec["check"] == "dot_product" else rec["fd"]
        v2 = rec["rhs"] if rec["check"] == "dot_product" else rec["adj"]
        rows.append(
            [
                rec["solver"],
                rec["check"],
                rec["parameter"],
                f"{v1:+.8e}",
                f"{v2:+.8e}",
                f"{rec['abs_err']:.3e}",
                f"{rec['rel_err']:.3e}",
                "PASS" if rec["passed"] else "FAIL",
            ]
        )

    print(
        f"Adjoint verification | backend={args.backend} device={args.device} "
        f"nt={args.nt} eps={eps:.2e} tol={tol:.2e} "
        f"checkpoint_interval={args.checkpoint_interval}"
    )
    print(
        format_ascii_table(
            ["solver", "check", "parameter", "lhs_or_fd", "rhs_or_adj", "abs_err", "rel_err", "status"],
            rows,
        )
    )

    if args.json_out:
        payload = {
            "benchmark": "adjoint_dot_product",
            "metadata": environment_metadata(
                device=args.device, query_device=(args.backend == "npu")
            ),
            "config": {
                "solvers": solvers,
                "backend": args.backend,
                "device": int(args.device),
                "checkpoint_interval": args.checkpoint_interval,
                "nt": int(args.nt),
                "seed": int(args.seed),
                "eps": float(eps),
                "tol": float(tol),
            },
            "results": all_records,
            "all_passed": all_passed,
        }
        write_json(args.json_out, payload)

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
