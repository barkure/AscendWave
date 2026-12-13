#!/usr/bin/env python3
"""Strong and weak multi-NPU scaling benchmark for AscendWave.

Portable across Ascend NPU generations including Atlas A2 (Ascend 910B,
DAV_2201), Atlas A3 (Ascend 910_93 / 910C, DAV_2201), and Atlas A5 (Ascend
950PR / 950DT, DAV_3510), using shot-level parallelism via
ascendwave.distributed.run_multi_device and joint sharded planning via
ascendwave.common.checkpoint.plan_distributed_checkpoint. Supports --dry-run
offline validation with zero native NPU library calls.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from math import prod
from pathlib import Path
from time import monotonic, perf_counter, sleep

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import (  # noqa: E402
    ALL_SOLVERS,
    GIB,
    SOLVER_NDIM,
    build_two_layer_fixture,
    ensure_repo_paths,
    environment_metadata,
    format_ascii_table,
    make_checkpoint_plan,
    parse_int_tuple,
    parse_solvers,
    summarize_timings,
    write_json,
)

ensure_repo_paths()
from ascendwave.common.checkpoint import plan_distributed_checkpoint  # noqa: E402
from ascendwave.distributed import run_multi_device  # noqa: E402
from ascendwave.shot_pool import MultiNPUShotPool  # noqa: E402


def _solver_callable_and_args(
    solver: str,
    fixture: dict,
    *,
    requires_grad: bool,
    checkpoint_interval: int | None,
):
    import ascendwave

    params = fixture["params"]
    spacing = fixture["grid_spacing"]
    dt = fixture["dt"]
    waves = fixture["source_amplitudes"]
    src = fixture["source_locations"]
    rec = fixture["receiver_locations"]
    pml = fixture["pml_width"]
    extra = fixture["extra"]

    if solver in ("scalar2d", "scalar3d"):
        fn = ascendwave.scalar2d if solver == "scalar2d" else ascendwave.scalar3d
        args = (params["velocity"], spacing, dt)
        kwargs = {
            "source_amplitudes": waves,
            "source_locations": src,
            "receiver_locations": rec,
            "accuracy": extra["accuracy"],
            "pml_width": pml,
            "pml_freq": extra["pml_freq"],
            "max_velocity": extra["max_velocity"],
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return fn, args, kwargs, True
    if solver == "maxwell2d":
        dy, dx = spacing
        args = (params["epsilon_r"], params["sigma"], dx, dt)
        kwargs = {
            "dy": dy,
            "source_locations": src,
            "receiver_locations": rec,
            "source_amplitudes": waves,
            "pml_width": pml,
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return ascendwave.maxwell2d, args, kwargs, False
    if solver == "maxwell3d":
        args = (params["epsilon_r"], params["sigma"], spacing, dt)
        kwargs = {
            "source_locations": src,
            "receiver_locations": rec,
            "source_amplitudes": waves,
            "pml_width": pml,
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return ascendwave.maxwell3d, args, kwargs, False
    if solver == "elastic2d":
        args = (params["lamb"], params["mu"], params["buoyancy"], spacing, dt)
        kwargs = {
            "source_amplitudes": waves,
            "source_locations": src,
            "receiver_locations": rec,
            "pml_width": pml,
            "pml_freq": extra["pml_freq"],
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return ascendwave.elastic2d, args, kwargs, False
    args = (params["lamb"], params["mu"], params["buoyancy"], spacing, dt)
    kwargs = {
        "source_amplitudes": waves,
        "source_locations": src,
        "receiver_locations": rec,
        "pml_width": pml,
        "requires_grad": requires_grad,
        "checkpoint_interval": checkpoint_interval,
    }
    return ascendwave.elastic3d, args, kwargs, False


def _pool_model_args_and_kwargs(
    solver: str,
    fixture: dict,
    *,
    requires_grad: bool,
    checkpoint_interval: int | None,
) -> tuple[tuple[np.ndarray, ...], dict, bool]:
    params = fixture["params"]
    spacing = fixture["grid_spacing"]
    dt = fixture["dt"]
    waves = fixture["source_amplitudes"]
    src = fixture["source_locations"]
    rec = fixture["receiver_locations"]
    pml = fixture["pml_width"]
    extra = fixture["extra"]

    if solver in ("scalar2d", "scalar3d"):
        model_args = (params["velocity"],)
        kwargs = {
            "grid_spacing": spacing,
            "dt": dt,
            "source_amplitudes": waves,
            "source_locations": src,
            "receiver_locations": rec,
            "accuracy": extra["accuracy"],
            "pml_width": pml,
            "pml_freq": extra["pml_freq"],
            "max_velocity": extra["max_velocity"],
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return model_args, kwargs, True
    if solver == "maxwell2d":
        dy, dx = spacing
        model_args = (params["epsilon_r"], params["sigma"])
        kwargs = {
            "dx": dx,
            "dy": dy,
            "dt": dt,
            "source_locations": src,
            "receiver_locations": rec,
            "source_amplitudes": waves,
            "pml_width": pml,
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return model_args, kwargs, False
    if solver == "maxwell3d":
        model_args = (params["epsilon_r"], params["sigma"])
        kwargs = {
            "grid_spacing": spacing,
            "dt": dt,
            "source_locations": src,
            "receiver_locations": rec,
            "source_amplitudes": waves,
            "pml_width": pml,
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return model_args, kwargs, False
    if solver == "elastic2d":
        model_args = (params["lamb"], params["mu"], params["buoyancy"])
        kwargs = {
            "grid_spacing": spacing,
            "dt": dt,
            "source_amplitudes": waves,
            "source_locations": src,
            "receiver_locations": rec,
            "pml_width": pml,
            "pml_freq": extra["pml_freq"],
            "requires_grad": requires_grad,
            "checkpoint_interval": checkpoint_interval,
        }
        return model_args, kwargs, False
    model_args = (params["lamb"], params["mu"], params["buoyancy"])
    kwargs = {
        "grid_spacing": spacing,
        "dt": dt,
        "source_amplitudes": waves,
        "source_locations": src,
        "receiver_locations": rec,
        "pml_width": pml,
        "requires_grad": requires_grad,
        "checkpoint_interval": checkpoint_interval,
    }
    return model_args, kwargs, False


def _plan_for_rank_count(
    solver: str,
    *,
    shape: tuple[int, ...],
    total_shots: int,
    receivers: int,
    nt: int,
    pml_width: int,
    requires_grad: bool,
    rank_devices: tuple[int, ...],
    budget_bytes: int,
    requested_interval: int | None,
) -> tuple[object, dict[int, int], bool, str | None, list[int]]:
    fwd_estimates: dict[int, int] = {}
    padded_holder: list[list[int]] = []

    def build_shard_plan(num_shots: int, budget: int | None, interval: int | None):
        grid, _, _, fwd_est, plan = make_checkpoint_plan(
            solver,
            shape,
            num_shots,
            receivers,
            nt,
            pml_width,
            requires_grad=requires_grad,
            checkpoint_interval=interval,
            budget_bytes=budget,
        )
        fwd_estimates[num_shots] = fwd_est
        if not padded_holder:
            padded_holder.append(list(grid.padded))
        return plan

    budgets = (budget_bytes,) * len(rank_devices)
    fits_budget = True
    budget_error = None
    try:
        dist_plan = plan_distributed_checkpoint(
            total_shots,
            build_shard_plan,
            devices=rank_devices,
            budgets=budgets,
            interval=requested_interval,
        )
    except MemoryError as exc:
        fits_budget = False
        budget_error = str(exc)
        dist_plan = plan_distributed_checkpoint(
            total_shots,
            build_shard_plan,
            devices=rank_devices,
            budgets=None,
            interval=requested_interval,
        )
    return dist_plan, fwd_estimates, fits_budget, budget_error, padded_holder[0]


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_bytes_with_timeout(path: Path, *, rank: int, timeout_s: float) -> bytes:
    deadline = monotonic() + timeout_s
    while True:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            data = b""
        if data:
            return data
        if monotonic() >= deadline:
            raise TimeoutError(
                f"rank {rank} timed out after {timeout_s:.1f}s waiting for "
                f"HCCL root info file {path}"
            )
        sleep(0.01)


def _build_rank_communicator(
    rank: int,
    world_size: int,
    local_device: int,
    *,
    root_info_file: str | Path | None = None,
    timeout_s: float = 60.0,
    comm_cls=None,
):
    if world_size < 1:
        raise ValueError(f"world_size must be at least 1, got {world_size}")
    if rank < 0 or rank >= world_size:
        raise ValueError(
            f"rank must satisfy 0 <= rank < world_size, got {rank} for {world_size}"
        )
    if local_device < 0:
        raise ValueError(f"local_device must be non-negative, got {local_device}")
    if not np.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be finite and positive, got {timeout_s}")
    if world_size == 1:
        return None
    if comm_cls is None:
        from ascendwave.common import runtime

        comm_cls = runtime.HcclCommunicator
    raw_path = (
        os.environ.get("ASCENDWAVE_HCCL_ROOT_INFO_FILE")
        if root_info_file is None
        else str(root_info_file)
    )
    if not raw_path:
        raise ValueError(
            "backend='rank' with world_size > 1 requires --root-info-file or "
            "ASCENDWAVE_HCCL_ROOT_INFO_FILE for atomic HcclRootInfo exchange"
        )
    path = Path(raw_path)
    if rank == 0:
        root_info = bytes(comm_cls.get_root_info())
        if not root_info:
            raise RuntimeError("HcclCommunicator.get_root_info() returned empty bytes")
        _write_bytes_atomic(path, root_info)
    else:
        root_info = _read_bytes_with_timeout(path, rank=rank, timeout_s=float(timeout_s))
    return comm_cls.from_root_info(int(local_device), int(world_size), int(rank), root_info)


def _run_entry(
    *,
    scaling_mode: str,
    solver: str,
    pass_mode: str,
    world_size: int,
    rank_devices: tuple[int, ...],
    backend: str,
    reduce: str = "hccl",
    shape: tuple[int, ...],
    total_shots: int,
    receivers: int,
    nt: int,
    pml_width: int,
    checkpoint_policy: str,
    requested_interval: int | None,
    budget_gb: float,
    budget_bytes: int,
    warmup: int,
    repeats: int,
    dry_run: bool,
    spmd_rank: int | None = None,
    spmd_device: int | None = None,
    communicator=None,
) -> dict:
    requires_grad = pass_mode == "fwdbwd"
    dist_plan, fwd_estimates, fits_budget, budget_error, padded_shape = _plan_for_rank_count(
        solver,
        shape=shape,
        total_shots=total_shots,
        receivers=receivers,
        nt=nt,
        pml_width=pml_width,
        requires_grad=requires_grad,
        rank_devices=rank_devices,
        budget_bytes=budget_bytes,
        requested_interval=requested_interval,
    )

    shard_rows = []
    shard_shot_counts = []
    checkpoint_intervals: list[int | None] = []
    active_fwd_peaks = []
    for shard in dist_plan.shards:
        shard_shot_counts.append(int(shard.num_shots))
        fwd_est = fwd_estimates.get(shard.num_shots, 0) if shard.active else 0
        if shard.active:
            active_fwd_peaks.append(int(fwd_est))
        if shard.plan is not None:
            checkpoint_intervals.append(int(shard.plan.interval))
            shard_rows.append(
                {
                    "rank": int(shard.rank),
                    "device": int(shard.device),
                    "shot_start": int(shard.shot_start),
                    "shot_stop": int(shard.shot_stop),
                    "num_shots": int(shard.num_shots),
                    "active": bool(shard.active),
                    "checkpoint_mode": shard.plan.mode,
                    "checkpoint_interval": int(shard.plan.interval),
                    "estimated_peak_bytes": int(shard.plan.estimated_peak_bytes),
                    "full_peak_bytes": int(shard.plan.full_peak_bytes),
                    "forward_estimated_bytes": int(fwd_est),
                }
            )
        else:
            checkpoint_intervals.append(None)
            shard_rows.append(
                {
                    "rank": int(shard.rank),
                    "device": int(shard.device),
                    "shot_start": int(shard.shot_start),
                    "shot_stop": int(shard.shot_stop),
                    "num_shots": int(shard.num_shots),
                    "active": bool(shard.active),
                    "checkpoint_mode": None,
                    "checkpoint_interval": None,
                    "estimated_peak_bytes": int(fwd_est),
                    "full_peak_bytes": int(fwd_est),
                    "forward_estimated_bytes": int(fwd_est),
                }
            )

    max_est_peak = (
        int(dist_plan.max_peak_bytes)
        if requires_grad
        else max(active_fwd_peaks, default=0)
    )
    agg_est_peak = (
        int(dist_plan.aggregate_peak_bytes)
        if requires_grad
        else sum(active_fwd_peaks)
    )

    if world_size <= 1 if backend == "rank" else dist_plan.active_ranks <= 1:
        effective_reduce_mode = "none"
    elif backend == "pool":
        effective_reduce_mode = "hccl" if reduce == "hccl" else "shm"
    else:
        effective_reduce_mode = reduce
    entry = {
        "scaling_mode": scaling_mode,
        "solver": solver,
        "pass_mode": pass_mode,
        "ranks": int(world_size),
        "active_ranks": int(dist_plan.active_ranks),
        "devices": [int(d) for d in rank_devices],
        "backend": backend,
        "reduce": reduce,
        "reduce_mode": effective_reduce_mode,
        "dry_run": bool(dry_run),
        "model_shape": list(shape),
        "padded_shape": padded_shape,
        "model_cells": int(prod(shape)),
        "padded_cells": int(prod(padded_shape)),
        "total_shots": int(total_shots),
        "receivers": int(receivers),
        "nt": int(nt),
        "pml_width": int(pml_width),
        "checkpoint_policy": checkpoint_policy,
        "requested_interval": requested_interval,
        "checkpoint_intervals": checkpoint_intervals,
        "shard_shot_counts": shard_shot_counts,
        "budget_gb": float(budget_gb),
        "budget_bytes": int(budget_bytes),
        "fits_budget": bool(fits_budget),
        "status": "exceeds_budget" if not fits_budget else ("planned" if dry_run else "pending"),
        "budget_error": budget_error,
        "max_estimated_peak_bytes": max_est_peak,
        "aggregate_estimated_peak_bytes": agg_est_peak,
        "max_device_peak_bytes": None,
        "shard_peak_bytes": None,
        "shards": shard_rows,
        "pool_init_s": None,
        "wall_time": None,
        "forward_s": None,
        "backward_s": None,
        "reduce_s": None,
        "compute_s": None,
        "comm_s": None,
        "device_compute_s": None,
        "baseline_ranks": None,
        "speedup": None,
        "efficiency": None,
        "shots_per_s": None,
        "gcells_per_s": None,
    }

    if dry_run or not fits_budget:
        return entry

    fixture = build_two_layer_fixture(
        solver,
        shape,
        shots=total_shots,
        n_receivers=receivers,
        nt=nt,
        pml_width=pml_width,
        dtype=np.float32,
        compact_geometry=False,
    )

    active_intervals = [k for k in checkpoint_intervals if k is not None]
    call_interval = requested_interval
    rng = np.random.default_rng(0)
    wall_samples: list[float] = []

    if backend == "pool":
        model_args, pool_kwargs, supports_budget = _pool_model_args_and_kwargs(
            solver,
            fixture,
            requires_grad=requires_grad,
            checkpoint_interval=call_interval,
        )
        if supports_budget:
            pool_kwargs["memory_budget_bytes"] = budget_bytes
        elif requires_grad and call_interval is None and active_intervals:
            # Rank 0 carries the largest shard under partition_shots; reuse its safe k*.
            pool_kwargs["checkpoint_interval"] = active_intervals[0]

        pool_backend = "hccl" if reduce == "hccl" else "shm"
        grad_rec = (
            rng.standard_normal((total_shots, receivers, nt)).astype(np.float32)
            if requires_grad
            else None
        )
        comp_samples: list[float] = []
        comm_samples: list[float] = []
        dev_samples: list[float] = []

        t_init0 = perf_counter()
        with MultiNPUShotPool(
            devices=rank_devices,
            backend=pool_backend,
            pin_numa=True,
        ) as pool:
            pool_init_s = perf_counter() - t_init0
            for idx in range(warmup + repeats):
                t0 = perf_counter()
                sp_res = pool.run(
                    solver,
                    model_args,
                    pool_kwargs,
                    receiver_gradient=grad_rec,
                )
                wall = perf_counter() - t0
                if idx == warmup:
                    entry["reduce_mode"] = sp_res.reduce_mode
                    if requires_grad:
                        if supports_budget:
                            entry["runtime_checkpoint_intervals"] = list(checkpoint_intervals)
                        else:
                            used_k = pool_kwargs.get("checkpoint_interval")
                            entry["runtime_checkpoint_intervals"] = [
                                None if k is None else int(used_k)
                                for k in checkpoint_intervals
                            ]
                if idx >= warmup:
                    wall_samples.append(wall)
                    comp_samples.append(max(sp_res.rank_compute_seconds, default=0.0))
                    comm_samples.append(max(sp_res.rank_comm_seconds, default=0.0))
                    dev_samples.append(
                        max(sp_res.rank_device_compute_seconds or [], default=0.0)
                    )

        wall_stats = summarize_timings(wall_samples)
        comp_stats = summarize_timings(comp_samples)
        comm_stats = summarize_timings(comm_samples)
        dev_stats = summarize_timings(dev_samples)
        median_s = wall_stats["median_s"]
        entry["status"] = "ok"
        entry["pool_init_s"] = float(pool_init_s)
        entry["wall_time"] = wall_stats
        entry["compute_s"] = comp_stats
        entry["comm_s"] = comm_stats
        entry["device_compute_s"] = dev_stats
        entry["reduce_s"] = comm_stats
        if not requires_grad:
            entry["forward_s"] = comp_stats
            entry["backward_s"] = summarize_timings([0.0] * len(wall_samples))
        if median_s > 0.0:
            entry["shots_per_s"] = float(total_shots / median_s)
            entry["gcells_per_s"] = float(
                (total_shots * entry["model_cells"] * nt) / (median_s * 1e9)
            )
        return entry

    solver_fn, solver_args, solver_kwargs, supports_budget = _solver_callable_and_args(
        solver,
        fixture,
        requires_grad=requires_grad,
        checkpoint_interval=call_interval,
    )
    if requires_grad and call_interval is None and not supports_budget and active_intervals:
        # Rank 0 carries the largest shard under partition_shots; reuse its safe k*.
        solver_kwargs["checkpoint_interval"] = active_intervals[0]

    dist_kwargs: dict = {"backend": backend, "reduce": reduce}
    if supports_budget:
        dist_kwargs["per_device_budget_bytes"] = budget_bytes
    if backend == "threads":
        dist_kwargs["devices"] = rank_devices
    else:
        dist_kwargs["devices"] = (int(spmd_device),)
        dist_kwargs["rank"] = int(spmd_rank)
        dist_kwargs["world_size"] = int(world_size)
        dist_kwargs["communicator"] = communicator

    grad_rec = None
    fwd_samples: list[float] = []
    bwd_samples: list[float] = []
    red_samples: list[float] = []
    observed_shard_peaks: list[int] | None = None

    for idx in range(warmup + repeats):
        t0 = perf_counter()
        with run_multi_device(solver_fn, *solver_args, **dist_kwargs, **solver_kwargs) as res:
            if requires_grad:
                if res.receivers is not None and (
                    grad_rec is None or grad_rec.shape != res.receivers.shape
                ):
                    grad_rec = rng.standard_normal(res.receivers.shape).astype(np.float32)
                res.backward(None if res.receivers is None else grad_rec)
            wall = perf_counter() - t0
            timings = res.timings
            peaks = [int(x) for x in res.shard_peak_bytes]
            if idx == warmup:
                entry["reduce_mode"] = res.reduce_mode
            if idx == warmup and requires_grad:
                runtime_intervals = []
                for sr in res.shard_results:
                    if sr is None:
                        runtime_intervals.append(None)
                        continue
                    sp = getattr(sr, "storage_plan", None) or getattr(
                        sr, "checkpoint_plan", None
                    )
                    runtime_intervals.append(None if sp is None else int(sp.interval))
                entry["runtime_checkpoint_intervals"] = runtime_intervals

        if idx >= warmup:
            wall_samples.append(wall)
            fwd_samples.append(float(timings.get("forward_s", 0.0)))
            bwd_samples.append(float(timings.get("backward_s", 0.0)))
            red_samples.append(float(timings.get("reduce_s", 0.0)))
            if observed_shard_peaks is None:
                observed_shard_peaks = peaks
            else:
                observed_shard_peaks = [
                    max(a, b) for a, b in zip(observed_shard_peaks, peaks, strict=True)
                ]

    wall_stats = summarize_timings(wall_samples)
    median_s = wall_stats["median_s"]
    entry["status"] = "ok"
    entry["wall_time"] = wall_stats
    entry["forward_s"] = summarize_timings(fwd_samples)
    entry["backward_s"] = summarize_timings(bwd_samples)
    entry["reduce_s"] = summarize_timings(red_samples)
    if observed_shard_peaks is not None:
        entry["shard_peak_bytes"] = observed_shard_peaks
        entry["max_device_peak_bytes"] = int(max(observed_shard_peaks, default=0))
    if median_s > 0.0:
        entry["shots_per_s"] = float(total_shots / median_s)
        entry["gcells_per_s"] = float((total_shots * entry["model_cells"] * nt) / (median_s * 1e9))
    return entry


def _attach_scaling_metrics(entries: list[dict]) -> None:
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for item in entries:
        key = (item["scaling_mode"], item["solver"], item["pass_mode"])
        grouped.setdefault(key, []).append(item)

    for items in grouped.values():
        items.sort(key=lambda x: x["ranks"])
        measured = [x for x in items if x["wall_time"] is not None]
        if not measured:
            feasible = [x for x in items if x["fits_budget"]]
            if feasible:
                base_r = feasible[0]["ranks"]
                for x in feasible:
                    x["baseline_ranks"] = int(base_r)
            continue
        base = measured[0]
        base_r = float(base["ranks"])
        base_t = float(base["wall_time"]["median_s"])
        for x in measured:
            r = float(x["ranks"])
            t = float(x["wall_time"]["median_s"])
            x["baseline_ranks"] = int(base["ranks"])
            if t <= 0.0:
                continue
            ratio = r / base_r
            if x["scaling_mode"] == "strong":
                speedup = base_t / t
                efficiency = speedup / ratio
            else:
                efficiency = base_t / t
                speedup = efficiency * ratio
            x["speedup"] = float(speedup)
            x["efficiency"] = float(efficiency)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-NPU strong/weak scaling benchmark for AscendWave (default 1,2,4,8 cards)."
    )
    parser.add_argument(
        "--label",
        default="unknown",
        help="Hardware label recorded in report metadata (e.g. 910B2, 910_93, 910C, 950PR, 950DT).",
    )
    parser.add_argument(
        "--mode",
        choices=("strong", "weak", "both"),
        default="both",
        help="Scaling mode (default: both).",
    )
    parser.add_argument(
        "--solvers",
        default="scalar3d,maxwell3d,elastic3d",
        help="Comma-separated solvers (default: scalar3d,maxwell3d,elastic3d).",
    )
    parser.add_argument(
        "--pass-mode",
        choices=("fwd", "fwdbwd", "both"),
        default="fwdbwd",
        help="Forward-only or forward+backward benchmark pass (default: fwdbwd).",
    )
    parser.add_argument(
        "--ranks",
        default="1,2,4,8",
        help="Comma-separated NPU counts to sweep (default: 1,2,4,8).",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="Optional comma-separated explicit device IDs (e.g. 0,1,2,3,4,5,6,7).",
    )
    parser.add_argument(
        "--backend",
        choices=("threads", "rank", "pool"),
        default="threads",
        help=(
            "Multi-device dispatch backend: threads (single-process run_multi_device), "
            "rank (SPMD run_multi_device), or pool (process-per-NPU NUMA-pinned "
            "MultiNPUShotPool) (default: threads)."
        ),
    )
    parser.add_argument(
        "--reduce",
        choices=("hccl", "host"),
        default="hccl",
        help=(
            "Multi-card gradient reduction mode passed to run_multi_device "
            "(default: hccl; bypassed automatically when <= 1 active card executes)."
        ),
    )
    parser.add_argument(
        "--shape",
        default="100,100,100",
        help="Model grid shape (default: 100,100,100).",
    )
    parser.add_argument(
        "--total-shots",
        type=int,
        default=64,
        help="Total shots held fixed during strong scaling (default: 64).",
    )
    parser.add_argument(
        "--shots-per-npu",
        type=int,
        default=8,
        help="Shots per rank held fixed during weak scaling (default: 8).",
    )
    parser.add_argument(
        "--receivers", type=int, default=400, help="Receivers per shot (default: 400)."
    )
    parser.add_argument("--nt", type=int, default=100, help="Time steps (default: 100).")
    parser.add_argument(
        "--pml-width", type=int, default=10, help="Absorbing boundary width in cells (default: 10)."
    )
    parser.add_argument(
        "--checkpoint",
        choices=("auto", "fixed", "full"),
        default="auto",
        help="Checkpoint policy: auto (min-peak/budget), fixed (--interval), or full (0).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Checkpoint segment length used when --checkpoint fixed.",
    )
    parser.add_argument(
        "--budget-gb",
        type=float,
        default=60.0,
        help=(
            "Per-NPU HBM budget in GiB for checkpoint planning "
            "(default: 60.0; override to match target A2/A3/A5 card capacity)."
        ),
    )
    parser.add_argument(
        "--warmup", type=int, default=2, help="Unmeasured warmup iterations (default: 2)."
    )
    parser.add_argument(
        "--repeats", type=int, default=5, help="Measured repetitions (default: 5)."
    )
    parser.add_argument(
        "--root-info-file",
        default=None,
        help=(
            "Shared file path for atomic HcclRootInfo exchange in backend='rank' mode "
            "with world_size > 1 (use a fresh path per launch; defaults to "
            "ASCENDWAVE_HCCL_ROOT_INFO_FILE)."
        ),
    )
    parser.add_argument(
        "--root-info-timeout",
        type=float,
        default=60.0,
        help="Seconds non-zero ranks wait for --root-info-file (default: 60.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Emit shard partitions and distributed checkpoint plans without touching NPUs.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for deterministic JSON benchmark report.",
    )
    return parser


def _fmt_list(values: list[int | None]) -> str:
    return ",".join("-" if v is None else str(v) for v in values)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    solvers = parse_solvers(args.solvers, allowed=ALL_SOLVERS)
    ranks = sorted(set(parse_int_tuple(args.ranks, min_value=1)))
    shape = parse_int_tuple(args.shape, min_value=5)
    scaling_modes = ["strong", "weak"] if args.mode == "both" else [args.mode]
    pass_modes = ["fwd", "fwdbwd"] if args.pass_mode == "both" else [args.pass_mode]

    for solver in solvers:
        nd = SOLVER_NDIM[solver]
        if len(shape) != nd:
            parser.error(f"--shape {shape} does not match {solver} ({nd}D)")

    if args.total_shots < 1 or args.shots_per_npu < 1 or args.receivers < 1 or args.nt < 1:
        parser.error("--total-shots, --shots-per-npu, --receivers, and --nt must be positive")
    if args.pml_width < 0:
        parser.error("--pml-width must be nonnegative")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats must be >= 1")
    if not np.isfinite(args.budget_gb) or args.budget_gb <= 0.0:
        parser.error("--budget-gb must be finite and positive")
    if not np.isfinite(args.root_info_timeout) or args.root_info_timeout <= 0.0:
        parser.error("--root-info-timeout must be finite and positive")

    if args.checkpoint == "auto":
        if args.interval is not None:
            parser.error("--interval is only valid when --checkpoint fixed")
        requested_interval = None
    elif args.checkpoint == "full":
        if args.interval is not None:
            parser.error("--interval is only valid when --checkpoint fixed")
        requested_interval = 0
    else:
        if args.interval is None or args.interval < 1:
            parser.error("--interval must be a positive integer when --checkpoint fixed")
        requested_interval = int(args.interval)

    explicit_devices: tuple[int, ...] | None = None
    if args.devices is not None:
        explicit_devices = parse_int_tuple(args.devices, min_value=0)
        if len(set(explicit_devices)) != len(explicit_devices):
            parser.error("--devices must not contain duplicate IDs")
        if (args.backend in ("threads", "pool") or args.dry_run) and len(explicit_devices) < max(ranks):
            parser.error(
                f"--devices lists {len(explicit_devices)} card(s), fewer than max rank count {max(ranks)}"
            )

    spmd_rank = None
    spmd_device = None
    communicator = None
    if args.backend == "rank" and not args.dry_run:
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            parser.error("backend='rank' live execution requires RANK and WORLD_SIZE env vars")
        spmd_rank = int(os.environ["RANK"])
        env_world_size = int(os.environ["WORLD_SIZE"])
        if env_world_size < 1:
            parser.error(f"WORLD_SIZE must be >= 1, got {env_world_size}")
        if not 0 <= spmd_rank < env_world_size:
            parser.error(
                f"RANK must satisfy 0 <= RANK < WORLD_SIZE, got {spmd_rank} for {env_world_size}"
            )
        if env_world_size not in ranks:
            parser.error(
                f"WORLD_SIZE={env_world_size} is not included in --ranks {ranks}"
            )
        ranks = [env_world_size]
        if explicit_devices is None:
            spmd_device = int(os.environ.get("LOCAL_RANK", spmd_rank))
        elif len(explicit_devices) == 1:
            spmd_device = explicit_devices[0]
        elif spmd_rank < len(explicit_devices):
            spmd_device = explicit_devices[spmd_rank]
        else:
            parser.error(f"--devices does not cover RANK={spmd_rank}")
        if spmd_device < 0:
            parser.error(f"resolved local device must be >= 0, got {spmd_device}")
        if env_world_size > 1 and args.reduce == "hccl":
            if not (args.root_info_file or os.environ.get("ASCENDWAVE_HCCL_ROOT_INFO_FILE")):
                parser.error(
                    "backend='rank' with WORLD_SIZE > 1 and reduce='hccl' requires "
                    "--root-info-file or ASCENDWAVE_HCCL_ROOT_INFO_FILE"
                )
            communicator = _build_rank_communicator(
                spmd_rank,
                env_world_size,
                spmd_device,
                root_info_file=args.root_info_file,
                timeout_s=args.root_info_timeout,
            )

    try:
        budget_bytes = int(round(args.budget_gb * GIB))
        results: list[dict] = []
        for scaling_mode in scaling_modes:
            for solver in solvers:
                for pass_mode in pass_modes:
                    for world_size in ranks:
                        rank_devices = (
                            explicit_devices[:world_size]
                            if explicit_devices is not None
                            and len(explicit_devices) >= world_size
                            else tuple(range(world_size))
                        )
                        total_shots = (
                            int(args.total_shots)
                            if scaling_mode == "strong"
                            else int(args.shots_per_npu) * int(world_size)
                        )
                        results.append(
                            _run_entry(
                                scaling_mode=scaling_mode,
                                solver=solver,
                                pass_mode=pass_mode,
                                world_size=world_size,
                                rank_devices=rank_devices,
                                backend=args.backend,
                                reduce=args.reduce,
                                shape=shape,
                                total_shots=total_shots,
                                receivers=args.receivers,
                                nt=args.nt,
                                pml_width=args.pml_width,
                                checkpoint_policy=args.checkpoint,
                                requested_interval=requested_interval,
                                budget_gb=args.budget_gb,
                                budget_bytes=budget_bytes,
                                warmup=args.warmup,
                                repeats=args.repeats,
                                dry_run=args.dry_run,
                                spmd_rank=spmd_rank,
                                spmd_device=spmd_device,
                                communicator=communicator,
                            )
                        )

        _attach_scaling_metrics(results)

        headers = [
            "mode",
            "solver",
            "pass",
            "ranks",
            "shots",
            "per_rank",
            "k*",
            "est_max_GiB",
            "status",
        ]
        if not args.dry_run:
            if args.backend == "pool":
                headers.extend(["med_s", "comp_s", "comm_s", "init_s", "speedup", "eff"])
            else:
                headers.extend(["med_s", "fwd_s", "bwd_s", "red_s", "speedup", "eff"])

        rows = []
        for item in results:
            row = [
                item["scaling_mode"],
                item["solver"],
                item["pass_mode"],
                str(item["ranks"]),
                str(item["total_shots"]),
                _fmt_list(item["shard_shot_counts"]),
                _fmt_list(item["checkpoint_intervals"]),
                f"{item['max_estimated_peak_bytes'] / GIB:.3f}",
                item["status"],
            ]
            if not args.dry_run:
                wt = item["wall_time"]
                if wt is None:
                    row.extend(["-", "-", "-", "-", "-", "-"])
                else:
                    sp = item["speedup"]
                    ef = item["efficiency"]
                    if args.backend == "pool":
                        comp = item["compute_s"]
                        comm = item["comm_s"]
                        init_s = item["pool_init_s"]
                        row.extend(
                            [
                                f"{wt['median_s']:.4f}",
                                "-" if comp is None else f"{comp['median_s']:.4f}",
                                "-" if comm is None else f"{comm['median_s']:.4f}",
                                "-" if init_s is None else f"{init_s:.4f}",
                                "-" if sp is None else f"{sp:.2f}x",
                                "-" if ef is None else f"{100.0 * ef:.1f}%",
                            ]
                        )
                    else:
                        fwd = item["forward_s"]
                        bwd = item["backward_s"]
                        red = item["reduce_s"]
                        row.extend(
                            [
                                f"{wt['median_s']:.4f}",
                                "-" if fwd is None else f"{fwd['median_s']:.4f}",
                                "-" if bwd is None else f"{bwd['median_s']:.4f}",
                                "-" if red is None else f"{red['median_s']:.4f}",
                                "-" if sp is None else f"{sp:.2f}x",
                                "-" if ef is None else f"{100.0 * ef:.1f}%",
                            ]
                        )
            rows.append(row)

        if spmd_rank in (None, 0):
            print(
                f"Multi-NPU scaling benchmark | label={args.label} backend={args.backend} "
                f"reduce={args.reduce} shape={'x'.join(str(d) for d in shape)} nt={args.nt} "
                f"receivers={args.receivers} pml={args.pml_width} "
                f"checkpoint={args.checkpoint} budget_gb={args.budget_gb:.1f} "
                f"dry_run={args.dry_run}"
            )
            print(format_ascii_table(headers, rows))

        if args.json_out and spmd_rank in (None, 0):
            primary_device = 0 if spmd_device is None else spmd_device
            if explicit_devices is not None and spmd_device is None:
                primary_device = explicit_devices[0]
            payload = {
                "benchmark": "multi_npu_scaling",
                "label": args.label,
                "metadata": environment_metadata(
                    device=primary_device, query_device=(not args.dry_run)
                ),
                "config": {
                    "label": args.label,
                    "mode": args.mode,
                    "solvers": solvers,
                    "pass_mode": args.pass_mode,
                    "ranks": ranks,
                    "devices": None if explicit_devices is None else list(explicit_devices),
                    "backend": args.backend,
                    "reduce": args.reduce,
                    "shape": list(shape),
                    "total_shots": int(args.total_shots),
                    "shots_per_npu": int(args.shots_per_npu),
                    "receivers": int(args.receivers),
                    "nt": int(args.nt),
                    "pml_width": int(args.pml_width),
                    "checkpoint": args.checkpoint,
                    "interval": args.interval,
                    "budget_gb": float(args.budget_gb),
                    "budget_bytes": int(budget_bytes),
                    "warmup": int(args.warmup),
                    "repeats": int(args.repeats),
                    "root_info_file": args.root_info_file,
                    "root_info_timeout": float(args.root_info_timeout),
                    "dry_run": bool(args.dry_run),
                },
                "results": results,
            }
            write_json(args.json_out, payload)

        return 0
    finally:
        if communicator is not None:
            communicator.close()


if __name__ == "__main__":
    raise SystemExit(main())
