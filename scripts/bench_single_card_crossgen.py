#!/usr/bin/env python3
"""Single-card cross-generation benchmark for AscendWave.

Targets portable timing runs across Ascend 910B2 (Atlas A2, DAV_2201),
Ascend 910_93 / 910C (Atlas A3, DAV_2201), and Ascend 950PR / 950DT
(Atlas A5, DAV_3510). Supports --dry-run offline planning without invoking
the native Ascend C library.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import (  # noqa: E402
    ALGORITHMIC_STENCIL_FIELDS,
    ALL_SOLVERS,
    GIB,
    SOLVER_NDIM,
    build_two_layer_fixture,
    close_result,
    environment_metadata,
    estimate_solver_plan,
    format_ascii_table,
    parse_int_tuple,
    parse_solvers,
    run_solver_forward,
    summarize_timings,
    write_json,
)

TRAFFIC_NOTE = (
    "Algorithmic estimate only: ideal-cache minimum FP32 streaming traffic over "
    "padded cells (excludes halo amplification, cache misses, and host transfers). "
    "When checkpointing is active (interval > 0), forward steps are counted twice "
    "to reflect one segment replay pass."
)


def _algorithmic_traffic(
    solver: str,
    *,
    pass_mode: str,
    padded_cells: int,
    shots: int,
    nt: int,
    checkpoint_interval: int,
    itemsize: int = 4,
) -> dict:
    spec = ALGORITHMIC_STENCIL_FIELDS[solver]
    fwd_b = spec["fwd_fields"] * itemsize
    bwd_b = spec["bwd_fields"] * itemsize
    if pass_mode == "fwd":
        effective_fwd_steps = nt
        bwd_steps = 0
    else:
        effective_fwd_steps = 2 * nt if checkpoint_interval > 0 else nt
        bwd_steps = nt
    total_bytes = int(shots) * int(padded_cells) * (
        effective_fwd_steps * fwd_b + bwd_steps * bwd_b
    )
    return {
        "fwd_fields_per_cell_step": int(spec["fwd_fields"]),
        "bwd_fields_per_cell_step": int(spec["bwd_fields"]),
        "effective_fwd_steps": int(effective_fwd_steps),
        "bwd_steps": int(bwd_steps),
        "algorithmic_total_bytes": int(total_bytes),
        "algorithmic_traffic_model": spec["description"],
        "algorithmic_traffic_note": TRAFFIC_NOTE,
    }


def _benchmark_case(
    solver: str,
    *,
    pass_mode: str,
    shape: tuple[int, ...],
    shots: int,
    receivers: int,
    nt: int,
    pml_width: int,
    checkpoint_interval: int | None,
    budget_bytes: int | None,
    warmup: int,
    repeats: int,
    device: int,
    peak_bw_tbs: float | None,
    dry_run: bool,
) -> dict:
    requires_grad = pass_mode == "fwdbwd"
    plan_info = estimate_solver_plan(
        solver,
        shape,
        shots,
        receivers,
        nt,
        pml_width,
        requires_grad=requires_grad,
        checkpoint_interval=checkpoint_interval,
        budget_bytes=budget_bytes,
    )
    ckpt_plan = plan_info["checkpoint_plan"]
    planned_interval = 0 if ckpt_plan is None else int(ckpt_plan["interval"])

    traffic = _algorithmic_traffic(
        solver,
        pass_mode=pass_mode,
        padded_cells=plan_info["padded_cells"],
        shots=shots,
        nt=nt,
        checkpoint_interval=planned_interval,
    )

    entry = {
        "solver": solver,
        "mode": pass_mode,
        "dry_run": bool(dry_run),
        "shots": int(shots),
        "receivers": int(receivers),
        "nt": int(nt),
        "pml_width": int(pml_width),
        "model_shape": plan_info["model_shape"],
        "logical_shape": plan_info["logical_shape"],
        "padded_shape": plan_info["padded_shape"],
        "model_cells": plan_info["model_cells"],
        "padded_cells": plan_info["padded_cells"],
        "forward_estimated_bytes": plan_info["forward_estimated_bytes"],
        "checkpoint_plan": ckpt_plan,
        "wall_time": None,
        "forward_time": None,
        "backward_time": None,
        "solver_compute_time": None,
        "gcells_per_s": None,
        "padded_gcells_per_s": None,
        "peak_device_bytes": None,
    }

    if peak_bw_tbs is not None:
        bw_info = dict(traffic)
        bw_info["peak_bw_tbs"] = float(peak_bw_tbs)
        bw_info["algorithmic_roofline_min_s"] = float(
            traffic["algorithmic_total_bytes"] / (peak_bw_tbs * 1e12)
        )
        bw_info["algorithmic_achieved_bw_tbs"] = None
        bw_info["algorithmic_bw_fraction"] = None
        entry["algorithmic_bandwidth_estimate"] = bw_info

    if dry_run:
        return entry

    fixture = build_two_layer_fixture(
        solver,
        shape,
        shots=shots,
        n_receivers=receivers,
        nt=nt,
        pml_width=pml_width,
        dtype=np.float32,
        compact_geometry=False,
    )
    call_interval = checkpoint_interval
    if (
        requires_grad
        and call_interval is None
        and budget_bytes is not None
        and solver not in ("scalar2d", "scalar3d")
    ):
        call_interval = planned_interval

    rng = np.random.default_rng(0)
    grad_rec = (
        rng.standard_normal((shots, receivers, nt)).astype(np.float32)
        if requires_grad
        else None
    )

    wall_samples: list[float] = []
    fwd_samples: list[float] = []
    bwd_samples: list[float] = []
    compute_samples: list[float] = []
    device_bytes_seen: list[int] = []

    total_iters = warmup + repeats
    for idx in range(total_iters):
        t0 = perf_counter()
        res = run_solver_forward(
            solver,
            fixture,
            backend="npu",
            device=device,
            requires_grad=requires_grad,
            checkpoint_interval=call_interval,
            memory_budget_bytes=budget_bytes,
        )
        t1 = perf_counter()
        grad = None
        try:
            if requires_grad:
                grad = res.backward(grad_rec)
            t2 = perf_counter()
            dev_b = getattr(res, "device_bytes", None)
            fwd_comp = getattr(res, "compute_seconds", None)
            bwd_comp = getattr(grad, "compute_seconds", None) if grad is not None else 0.0
            runtime_plan = getattr(res, "storage_plan", None) or getattr(
                res, "checkpoint_plan", None
            )
            if runtime_plan is not None and idx == warmup:
                entry["checkpoint_plan"] = {
                    "mode": runtime_plan.mode,
                    "interval": int(runtime_plan.interval),
                    "steps": int(runtime_plan.steps),
                    "estimated_peak_bytes": int(runtime_plan.estimated_peak_bytes),
                    "full_peak_bytes": int(runtime_plan.full_peak_bytes),
                }
        finally:
            close_result(res)

        if idx >= warmup:
            fwd_samples.append(t1 - t0)
            if requires_grad:
                bwd_samples.append(t2 - t1)
                wall_samples.append(t2 - t0)
            else:
                wall_samples.append(t1 - t0)
            if dev_b is not None:
                device_bytes_seen.append(int(dev_b))
            if fwd_comp is not None:
                if requires_grad and bwd_comp is not None:
                    compute_samples.append(float(fwd_comp) + float(bwd_comp))
                elif not requires_grad:
                    compute_samples.append(float(fwd_comp))

    wall_stats = summarize_timings(wall_samples)
    median_s = wall_stats["median_s"]
    entry["wall_time"] = wall_stats
    entry["forward_time"] = summarize_timings(fwd_samples)
    if bwd_samples:
        entry["backward_time"] = summarize_timings(bwd_samples)
    if compute_samples:
        entry["solver_compute_time"] = summarize_timings(compute_samples)
    if median_s > 0.0:
        entry["gcells_per_s"] = float(
            (shots * plan_info["model_cells"] * nt) / (median_s * 1e9)
        )
        entry["padded_gcells_per_s"] = float(
            (shots * plan_info["padded_cells"] * nt) / (median_s * 1e9)
        )
    if device_bytes_seen:
        entry["peak_device_bytes"] = int(max(device_bytes_seen))

    if peak_bw_tbs is not None and median_s > 0.0:
        actual_interval = (
            0 if entry["checkpoint_plan"] is None else int(entry["checkpoint_plan"]["interval"])
        )
        actual_traffic = _algorithmic_traffic(
            solver,
            pass_mode=pass_mode,
            padded_cells=plan_info["padded_cells"],
            shots=shots,
            nt=nt,
            checkpoint_interval=actual_interval,
        )
        achieved = float((actual_traffic["algorithmic_total_bytes"] / median_s) / 1e12)
        actual_traffic["peak_bw_tbs"] = float(peak_bw_tbs)
        actual_traffic["algorithmic_roofline_min_s"] = float(
            actual_traffic["algorithmic_total_bytes"] / (peak_bw_tbs * 1e12)
        )
        actual_traffic["algorithmic_achieved_bw_tbs"] = achieved
        actual_traffic["algorithmic_bw_fraction"] = float(achieved / peak_bw_tbs)
        entry["algorithmic_bandwidth_estimate"] = actual_traffic

    return entry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-card cross-generation AscendWave benchmark (910B2 / 910C / 950PR / 950DT)."
    )
    parser.add_argument(
        "--label",
        default="unknown",
        help="Hardware label recorded in report metadata (e.g. 910B2, 910C, 950PR, 950DT).",
    )
    parser.add_argument(
        "--solvers",
        default="scalar3d,maxwell3d,elastic3d",
        help="Comma-separated solvers to benchmark (default: scalar3d,maxwell3d,elastic3d).",
    )
    parser.add_argument(
        "--mode",
        choices=("fwd", "fwdbwd", "both"),
        default="both",
        help="Benchmark pass mode (default: both).",
    )
    parser.add_argument(
        "--fwd-shape",
        default="100,200,200",
        help="Model grid shape for forward-only pass (default: 100,200,200).",
    )
    parser.add_argument(
        "--bwd-shape",
        default="100,100,100",
        help="Model grid shape for forward+backward pass (default: 100,100,100).",
    )
    parser.add_argument("--shots", type=int, default=16, help="Number of shots (default: 16).")
    parser.add_argument(
        "--receivers", type=int, default=400, help="Receivers per shot (default: 400)."
    )
    parser.add_argument(
        "--nt-fwd", type=int, default=100, help="Time steps for forward pass (default: 100)."
    )
    parser.add_argument(
        "--nt-bwd",
        type=int,
        default=50,
        help="Time steps for forward+backward pass (default: 50).",
    )
    parser.add_argument(
        "--pml-width", type=int, default=10, help="Absorbing boundary width in cells (default: 10)."
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Optional checkpoint interval (0 forces full history; omitted selects auto).",
    )
    parser.add_argument(
        "--budget-gb",
        type=float,
        default=None,
        help="Optional memory budget in GiB for checkpoint planning.",
    )
    parser.add_argument(
        "--warmup", type=int, default=3, help="Number of unmeasured warmup runs (default: 3)."
    )
    parser.add_argument(
        "--repeats", type=int, default=10, help="Number of timed repetitions (default: 10)."
    )
    parser.add_argument("--device", type=int, default=0, help="NPU device ID (default: 0).")
    parser.add_argument(
        "--peak-bw-tbs",
        type=float,
        default=None,
        help="Optional nominal HBM peak bandwidth in TB/s for algorithmic traffic estimates.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print grid/checkpoint plans without invoking the NPU library.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path for deterministic JSON benchmark output.",
    )
    return parser


def _fmt_shape(dims: list[int]) -> str:
    return "x".join(str(d) for d in dims)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    solvers = parse_solvers(args.solvers, allowed=ALL_SOLVERS)
    fwd_shape = parse_int_tuple(args.fwd_shape, min_value=5)
    bwd_shape = parse_int_tuple(args.bwd_shape, min_value=5)
    modes = ["fwd", "fwdbwd"] if args.mode == "both" else [args.mode]

    if args.shots < 1 or args.receivers < 1 or args.nt_fwd < 1 or args.nt_bwd < 1:
        parser.error("--shots, --receivers, --nt-fwd, and --nt-bwd must be positive")
    if args.pml_width < 0:
        parser.error("--pml-width must be nonnegative")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats must be >= 1")
    if args.checkpoint_interval is not None and args.checkpoint_interval < 0:
        parser.error("--checkpoint-interval must be nonnegative")
    if args.budget_gb is not None and (not np.isfinite(args.budget_gb) or args.budget_gb <= 0.0):
        parser.error("--budget-gb must be finite and positive")
    if args.peak_bw_tbs is not None and (
        not np.isfinite(args.peak_bw_tbs) or args.peak_bw_tbs <= 0.0
    ):
        parser.error("--peak-bw-tbs must be finite and positive")

    for solver in solvers:
        nd = SOLVER_NDIM[solver]
        if "fwd" in modes and len(fwd_shape) != nd:
            parser.error(f"--fwd-shape {fwd_shape} does not match {solver} ({nd}D)")
        if "fwdbwd" in modes and len(bwd_shape) != nd:
            parser.error(f"--bwd-shape {bwd_shape} does not match {solver} ({nd}D)")

    budget_bytes = None if args.budget_gb is None else int(round(args.budget_gb * GIB))

    results = []
    for solver in solvers:
        for pass_mode in modes:
            shape = fwd_shape if pass_mode == "fwd" else bwd_shape
            nt = args.nt_fwd if pass_mode == "fwd" else args.nt_bwd
            results.append(
                _benchmark_case(
                    solver,
                    pass_mode=pass_mode,
                    shape=shape,
                    shots=args.shots,
                    receivers=args.receivers,
                    nt=nt,
                    pml_width=args.pml_width,
                    checkpoint_interval=args.checkpoint_interval,
                    budget_bytes=budget_bytes,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    device=args.device,
                    peak_bw_tbs=args.peak_bw_tbs,
                    dry_run=args.dry_run,
                )
            )

    headers = ["solver", "mode", "model", "padded", "nt", "ckpt_k", "est_peak_GiB"]
    if not args.dry_run:
        headers.extend(["median_s", "min_s", "gcells/s", "dev_GiB"])
    if args.peak_bw_tbs is not None:
        headers.append("alg_bw_frac" if not args.dry_run else "alg_min_s")

    rows = []
    for item in results:
        plan = item["checkpoint_plan"]
        ckpt_str = "-" if plan is None else f"{plan['mode']}({plan['interval']})"
        est_bytes = (
            item["forward_estimated_bytes"]
            if plan is None
            else plan["estimated_peak_bytes"]
        )
        row = [
            item["solver"],
            item["mode"],
            _fmt_shape(item["model_shape"]),
            _fmt_shape(item["padded_shape"]),
            str(item["nt"]),
            ckpt_str,
            f"{est_bytes / GIB:.3f}",
        ]
        if not args.dry_run:
            wt = item["wall_time"]
            gc = item["gcells_per_s"]
            dev_b = item["peak_device_bytes"]
            row.extend(
                [
                    f"{wt['median_s']:.4f}",
                    f"{wt['min_s']:.4f}",
                    "-" if gc is None else f"{gc:.3f}",
                    "-" if dev_b is None else f"{dev_b / GIB:.3f}",
                ]
            )
        if args.peak_bw_tbs is not None:
            bw = item["algorithmic_bandwidth_estimate"]
            if args.dry_run:
                row.append(f"{bw['algorithmic_roofline_min_s']:.4f}")
            else:
                frac = bw["algorithmic_bw_fraction"]
                row.append("-" if frac is None else f"{100.0 * frac:.1f}%")
        rows.append(row)

    print(
        f"Single-card cross-generation benchmark | label={args.label} "
        f"shots={args.shots} receivers={args.receivers} pml={args.pml_width} "
        f"device={args.device} dry_run={args.dry_run}"
    )
    print(format_ascii_table(headers, rows))

    if args.json_out:
        payload = {
            "benchmark": "single_card_crossgen",
            "label": args.label,
            "metadata": environment_metadata(
                device=args.device, query_device=(not args.dry_run)
            ),
            "config": {
                "label": args.label,
                "solvers": solvers,
                "mode": args.mode,
                "fwd_shape": list(fwd_shape),
                "bwd_shape": list(bwd_shape),
                "shots": int(args.shots),
                "receivers": int(args.receivers),
                "nt_fwd": int(args.nt_fwd),
                "nt_bwd": int(args.nt_bwd),
                "pml_width": int(args.pml_width),
                "checkpoint_interval": args.checkpoint_interval,
                "budget_gb": args.budget_gb,
                "budget_bytes": budget_bytes,
                "warmup": int(args.warmup),
                "repeats": int(args.repeats),
                "device": int(args.device),
                "peak_bw_tbs": args.peak_bw_tbs,
                "dry_run": bool(args.dry_run),
            },
            "results": results,
        }
        write_json(args.json_out, payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
