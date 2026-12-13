"""Persistent multi-process SPMD shot pool with NUMA pinning and lazy HCCL reduction.

Designed for unified single-card and multi-card execution across Atlas A2
(Ascend 910B, DAV_2201), Atlas A3 (Ascend 910_93 / 910C, DAV_2201), and
Atlas A5 (Ascend 950PR / 950DT, DAV_3510). When only one rank is active,
collective communication is bypassed completely. For multi-rank backward runs,
``backend="hccl"`` (the default) reduces model gradients lazily via
``ascendwave.common.runtime.HcclCommunicator`` with no silent fallback to host
reduction. Explicit ``backend="shm"`` or ``backend="host"`` selects deterministic
rank-ordered float64 reduction over POSIX shared memory.
"""

import multiprocessing as mp
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields
from multiprocessing import shared_memory
from typing import Any

import numpy as np

from .common.checkpoint import partition_shots

_VALID_BACKENDS = ("hccl", "shm", "host")
_SOLVER_NAMES = (
    "scalar2d",
    "scalar3d",
    "maxwell2d",
    "maxwell3d",
    "elastic2d",
    "elastic3d",
)
_NPU_ROW_RE = re.compile(r"^NPU\s*(\d+)\b")
_COL_SPLIT_RE = re.compile(r"(?:\t|\s{2,})")
_CPU_LIST_RE = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")
_HEADER_CORNER_LABELS = frozenset({"device", "npu", "chip", "id"})
_MAX_CPU_RANGE_SPAN = 65536


def _parse_cpu_list(token: str) -> set[int]:
    text = token.strip()
    if not text or not _CPU_LIST_RE.match(text):
        return set()
    cores: set[int] = set()
    for part in text.split(","):
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo or (hi - lo) > _MAX_CPU_RANGE_SPAN:
                return set()
            cores.update(range(lo, hi + 1))
        else:
            cores.add(int(part))
    return cores


def _parse_npu_numa_topo(text: str) -> list[set[int]]:
    """Parse ``npu-smi info -t topo`` output into per-device CPU core sets.

    Returns a list indexed by logical NPU ID (empty sets fill gaps or rows where
    affinity is reported as unavailable), or ``[]`` if no affinity entries exist.
    """
    affinity_col: int | None = None
    header_has_corner = False
    by_id: dict[int, set[int]] = {}

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if affinity_col is None and "cpu affinity" in stripped.lower():
            cols = [c.strip() for c in _COL_SPLIT_RE.split(stripped) if c.strip()]
            for idx, col in enumerate(cols):
                if col.lower() == "cpu affinity":
                    affinity_col = idx
                    header_has_corner = cols[0].lower() in _HEADER_CORNER_LABELS
                    break
            continue

        match = _NPU_ROW_RE.match(stripped)
        if match is None:
            continue
        npu_id = int(match.group(1))
        if affinity_col is not None:
            cols = [c.strip() for c in _COL_SPLIT_RE.split(stripped) if c.strip()]
            target_idx = affinity_col if header_has_corner else affinity_col + 1
            if target_idx >= len(cols):
                continue
            token = cols[target_idx]
        else:
            parts = stripped.split()
            if len(parts) < 2:
                continue
            token = parts[-1]
        cores = _parse_cpu_list(token)
        if cores:
            by_id[npu_id] = cores

    if not by_id:
        return []
    return [by_id.get(dev_id, set()) for dev_id in range(max(by_id) + 1)]


def detect_npu_numa_cpus() -> list[set[int]]:
    """Query ``npu-smi info -t topo`` to map logical NPU index to local CPU cores.

    Degrades gracefully to ``[]`` when ``npu-smi`` is unavailable, times out, or
    omits the CPU affinity column on the host platform.
    """
    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "topo"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return _parse_npu_numa_topo(out)


def _apply_numa_affinity(numa_cpus: set[int] | None) -> None:
    if (
        numa_cpus
        and hasattr(os, "sched_setaffinity")
        and hasattr(os, "sched_getaffinity")
    ):
        try:
            allowed = os.sched_getaffinity(0)
            target = numa_cpus & allowed
            if target:
                os.sched_setaffinity(0, target)
        except OSError:
            pass


def _validate_unique_devices(devices: Sequence[int]) -> list[int]:
    if isinstance(devices, (str, bytes, bytearray)):
        raise ValueError("devices must be a sequence of non-negative integers")
    devs: list[int] = []
    for dev in devices:
        if (
            isinstance(dev, (bool, np.bool_))
            or not isinstance(dev, (int, np.integer))
            or not 0 <= dev < 2**31
        ):
            raise ValueError(
                f"device IDs must be non-negative int32 integers, got {dev!r}"
            )
        devs.append(int(dev))
    if not devs:
        raise ValueError("devices must not be empty")
    if len(set(devs)) != len(devs):
        raise ValueError(f"devices must not contain duplicates, got {devs}")
    return devs


def _validate_backend(backend: str) -> str:
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"backend must be one of {_VALID_BACKENDS}, got {backend!r}"
        )
    return backend


def _slice_shot_kwargs(kwargs: dict, sl: slice) -> dict:
    out = dict(kwargs)
    for key in ("source_amplitudes", "source_locations", "receiver_locations"):
        if key in out and out[key] is not None:
            out[key] = np.ascontiguousarray(out[key][sl])
    return out


def _solver_grad_schema(solver: str | Callable[..., Any], mshape: tuple[int, ...]):
    import ascendwave

    if isinstance(solver, str):
        key = solver
    else:
        key = getattr(solver, "__name__", "").lower()
    if key in ("scalar2d", "scalar3d") or key.startswith("scalar"):
        return ascendwave.ScalarGradient, {"velocity": mshape}
    if key in ("maxwell2d", "maxwell3d") or key.startswith("maxwell"):
        return ascendwave.MaxwellGradient, {"epsilon_r": mshape, "sigma": mshape}
    if key in ("elastic2d", "elastic3d") or key.startswith("elastic"):
        return ascendwave.ElasticGradient, {
            "lamb": mshape,
            "mu": mshape,
            "buoyancy": mshape,
        }
    raise ValueError(f"Unsupported solver {solver!r}; expected one of {_SOLVER_NAMES}")


def _resolve_output_dtype(solver: str | Callable[..., Any], kwargs: dict, src_amp: np.ndarray) -> np.dtype:
    explicit = kwargs.get("dtype")
    if explicit is not None:
        return np.dtype(explicit)
    if isinstance(solver, str):
        return np.dtype(np.float32)
    if np.issubdtype(src_amp.dtype, np.floating):
        return np.dtype(src_amp.dtype)
    return np.dtype(np.float32)


def _sum_rank_arrays(arrays: Sequence[np.ndarray], out_dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(out_dtype, np.floating):
        acc = np.zeros(arrays[0].shape, dtype=np.float64)
        for arr in arrays:
            acc += np.asarray(arr, dtype=np.float64)
        return acc.astype(out_dtype, copy=False)
    acc = np.zeros(arrays[0].shape, dtype=out_dtype)
    for arr in arrays:
        acc += arr
    return acc


def _handle_hccl_control_cmd(
    cmd: tuple,
    rank: int,
    lead_device: int,
    hccl_comms: dict[int, Any],
    res_q: Any,
) -> bool:
    tag = cmd[0]
    if tag == "get_root_info":
        try:
            from .common import runtime as _runtime

            root_info = bytes(_runtime.HcclCommunicator.get_root_info())
            if not root_info:
                raise RuntimeError("HcclCommunicator.get_root_info() returned empty bytes")
            res_q.put(("root_info", rank, root_info, None))
        except Exception as exc:
            res_q.put(("root_info", rank, None, repr(exc)))
        return True
    if tag == "init_hccl":
        _, active_count, root_info = cmd
        try:
            from .common import runtime as _runtime

            comm = _runtime.HcclCommunicator.from_root_info(
                lead_device, int(active_count), int(rank), root_info
            )
            hccl_comms[int(active_count)] = comm
            res_q.put(("hccl_ready", rank, None))
        except Exception as exc:
            res_q.put(("hccl_ready", rank, repr(exc)))
        return True
    if tag == "close_hccl":
        _, active_count = cmd
        comm = hccl_comms.pop(int(active_count), None)
        if comm is not None:
            try:
                comm.close()
            except Exception:
                pass
        res_q.put(("hccl_closed", rank))
        return True
    return False


def _close_hccl_comms(hccl_comms: dict[int, Any]) -> None:
    for active_count in list(hccl_comms):
        comm = hccl_comms.pop(active_count, None)
        if comm is not None:
            try:
                comm.close()
            except Exception:
                pass


def _ensure_hccl_group(
    cmd_qs: Sequence[Any],
    res_q: Any,
    initialized_counts: set[int],
    active_count: int,
) -> None:
    if active_count <= 1 or active_count in initialized_counts:
        return
    cmd_qs[0].put(("get_root_info",))
    tag, rank, root_info, err = res_q.get()
    if tag != "root_info" or err is not None:
        raise RuntimeError(
            f"HCCL get_root_info failed on rank {rank}: {err}"
        )
    for r in range(active_count):
        cmd_qs[r].put(("init_hccl", active_count, root_info))
    errors: list[tuple[int, str]] = []
    for _ in range(active_count):
        tag_i, r_i, err_i = res_q.get()
        if tag_i != "hccl_ready":
            errors.append((r_i, f"unexpected worker reply {tag_i!r}"))
        elif err_i is not None:
            errors.append((r_i, err_i))
    if errors:
        for r in range(active_count):
            cmd_qs[r].put(("close_hccl", active_count))
        for _ in range(active_count):
            res_q.get()
        errors.sort()
        detail = "; ".join(f"rank {r}: {msg}" for r, msg in errors)
        raise RuntimeError(
            f"HCCL communicator init failed for {active_count} ranks: {detail}"
        )
    initialized_counts.add(active_count)


def _close_workers(cmd_qs: list[Any], procs: list[Any]) -> None:
    for q in cmd_qs:
        try:
            q.put(None)
        except Exception:
            pass
    for p in procs:
        p.join(timeout=5)
        if hasattr(p, "is_alive") and p.is_alive():
            if hasattr(p, "terminate"):
                p.terminate()
                p.join(timeout=2)
    cmd_qs.clear()
    procs.clear()


@dataclass
class _ShmSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


def _to_shm(arr: np.ndarray) -> tuple[shared_memory.SharedMemory, _ShmSpec]:
    a = np.ascontiguousarray(arr)
    shm = shared_memory.SharedMemory(create=True, size=max(a.nbytes, 1))
    if a.nbytes > 0:
        view = np.ndarray(a.shape, dtype=a.dtype, buffer=shm.buf)
        view[:] = a
    return shm, _ShmSpec(shm.name, a.shape, str(a.dtype))


def _alloc_shm(
    shape: tuple[int, ...], dtype: np.dtype
) -> tuple[shared_memory.SharedMemory, _ShmSpec]:
    dt = np.dtype(dtype)
    nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    shm = shared_memory.SharedMemory(create=True, size=max(nbytes, 1))
    return shm, _ShmSpec(shm.name, tuple(int(d) for d in shape), str(dt))


def _from_shm(spec: _ShmSpec) -> tuple[shared_memory.SharedMemory, np.ndarray]:
    shm = shared_memory.SharedMemory(name=spec.name)
    arr = np.ndarray(spec.shape, dtype=np.dtype(spec.dtype), buffer=shm.buf)
    return shm, arr


def _cleanup_shms(shms: Sequence[shared_memory.SharedMemory]) -> None:
    for shm in shms:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass


def _unpack_worker_inputs(
    model_specs: Sequence[_ShmSpec],
    kw: dict[str, Any],
    grad_in_spec: _ShmSpec | None,
    opened: list[shared_memory.SharedMemory],
) -> tuple[list[np.ndarray], dict[str, Any], np.ndarray | None]:
    model_args: list[np.ndarray] = []
    for sp in model_specs:
        shm, arr = _from_shm(sp)
        opened.append(shm)
        model_args.append(arr)

    local_kw = dict(kw)
    for key in ("source_amplitudes", "source_locations", "receiver_locations"):
        if isinstance(local_kw.get(key), _ShmSpec):
            shm, arr = _from_shm(local_kw[key])
            opened.append(shm)
            local_kw[key] = arr

    grad_in = None
    if grad_in_spec is not None:
        shm, grad_in = _from_shm(grad_in_spec)
        opened.append(shm)
    return model_args, local_kw, grad_in


def _alloc_shared_model_grad_shms(
    *,
    use_hccl_grad: bool,
    model_grad_fields: tuple[str, ...],
    grad_field_shapes: dict[str, tuple[int, ...]],
    out_dtype: np.dtype,
    shms: list[shared_memory.SharedMemory],
) -> dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]]:
    shared_map: dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]] = {}
    if use_hccl_grad:
        for fname in model_grad_fields:
            gshm, gsp = _alloc_shm(grad_field_shapes[fname], out_dtype)
            shms.append(gshm)
            shared_map[fname] = (gshm, gsp)
    return shared_map


def _alloc_rank_grad_shms(
    *,
    rank: int,
    shot_slice: slice,
    shot_count: int,
    ns: int,
    nt: int,
    out_dtype: np.dtype,
    receiver_gradient: np.ndarray | None,
    use_hccl_grad: bool,
    model_grad_fields: tuple[str, ...],
    grad_field_shapes: dict[str, tuple[int, ...]],
    shared_model_grad_map: dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]],
    shms: list[shared_memory.SharedMemory],
) -> tuple[
    _ShmSpec | None,
    dict[str, _ShmSpec],
    dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]],
]:
    g_in_spec: _ShmSpec | None = None
    g_out_specs: dict[str, _ShmSpec] = {}
    g_out_map: dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]] = {}
    if receiver_gradient is None:
        return g_in_spec, g_out_specs, g_out_map

    shm_gi, g_in_spec = _to_shm(
        np.asarray(receiver_gradient[shot_slice], dtype=out_dtype)
    )
    shms.append(shm_gi)
    if use_hccl_grad:
        if rank == 0:
            for fname in model_grad_fields:
                g_out_specs[fname] = shared_model_grad_map[fname][1]
                g_out_map[fname] = shared_model_grad_map[fname]
    else:
        for fname in model_grad_fields:
            gshm, gsp = _alloc_shm(grad_field_shapes[fname], out_dtype)
            shms.append(gshm)
            g_out_specs[fname] = gsp
            g_out_map[fname] = (gshm, gsp)
    qshm, qsp = _alloc_shm((shot_count, ns, nt), out_dtype)
    shms.append(qshm)
    g_out_specs["source_amplitudes"] = qsp
    g_out_map["source_amplitudes"] = (qshm, qsp)
    return g_in_spec, g_out_specs, g_out_map


def _assemble_pool_outputs(
    *,
    rec_out_shms: Sequence[tuple[shared_memory.SharedMemory, _ShmSpec]],
    grad_out_all: Sequence[dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]]],
    grad_cls: type | None,
    model_grad_fields: tuple[str, ...],
    out_dtype: np.dtype,
    use_hccl_grad: bool,
    active_count: int,
    comp_times: Sequence[float],
) -> tuple[np.ndarray, Any]:
    receivers = np.concatenate(
        [
            np.ndarray(sp.shape, dtype=out_dtype, buffer=shm.buf).copy()
            for shm, sp in rec_out_shms
        ],
        axis=0,
    )
    grad_obj = None
    if grad_cls is not None:
        reduced: dict[str, Any] = {}
        if use_hccl_grad or active_count == 1:
            for fname in model_grad_fields:
                gshm, gsp = grad_out_all[0][fname]
                reduced[fname] = np.ndarray(
                    gsp.shape, dtype=out_dtype, buffer=gshm.buf
                ).copy()
        else:
            for fname in model_grad_fields:
                parts = [
                    np.ndarray(
                        grad_out_all[r][fname][1].shape,
                        dtype=out_dtype,
                        buffer=grad_out_all[r][fname][0].buf,
                    )
                    for r in range(active_count)
                ]
                reduced[fname] = _sum_rank_arrays(parts, out_dtype)
        reduced["source_amplitudes"] = np.concatenate(
            [
                np.ndarray(
                    grad_out_all[r]["source_amplitudes"][1].shape,
                    dtype=out_dtype,
                    buffer=grad_out_all[r]["source_amplitudes"][0].buf,
                ).copy()
                for r in range(active_count)
            ],
            axis=0,
        )
        valid = {f.name for f in fields(grad_cls)}
        if "elapsed_seconds" in valid:
            reduced["elapsed_seconds"] = max(comp_times, default=0.0)
        grad_obj = grad_cls(**{k: v for k, v in reduced.items() if k in valid})
    return receivers, grad_obj


def _finalize_worker_gradients(
    *,
    rank: int,
    grad: Any,
    model_grad_fields: tuple[str, ...],
    grad_out_specs: dict[str, _ShmSpec],
    use_hccl: bool,
    active_count: int,
    hccl_comms: dict[int, Any],
    opened: list[shared_memory.SharedMemory],
    comp_s: float,
    dev_comp: float,
    cmd_q: Any,
    res_q: Any,
) -> float | None:
    """Coordinate gradient reduction or shm copy for one active worker."""
    if use_hccl and grad is not None:
        res_q.put(("ready", rank, comp_s, dev_comp, None))
        proceed = cmd_q.get()
        if not proceed:
            res_q.put(("done", rank, 0.0, None))
            return None
        t_c0 = time.perf_counter()
        comm = hccl_comms[active_count]
        for fname in model_grad_fields:
            local_val = np.asarray(getattr(grad, fname))
            reduced = np.asarray(comm.all_reduce_sum(local_val))
            if reduced.shape != local_val.shape:
                raise RuntimeError(
                    f"HcclCommunicator.all_reduce_sum returned shape {reduced.shape}, "
                    f"expected {local_val.shape} for gradient field {fname!r}"
                )
            if rank == 0 and fname in grad_out_specs:
                shm_g, gview = _from_shm(grad_out_specs[fname])
                opened.append(shm_g)
                gview[:] = reduced
        if "source_amplitudes" in grad_out_specs:
            shm_q, qview = _from_shm(grad_out_specs["source_amplitudes"])
            opened.append(shm_q)
            qview[:] = getattr(grad, "source_amplitudes")
        comm_s = time.perf_counter() - t_c0
        res_q.put(("done", rank, comm_s, None))
        return None

    t_c0 = time.perf_counter()
    if grad is not None:
        for fname, gspec in grad_out_specs.items():
            shm_g, gview = _from_shm(gspec)
            opened.append(shm_g)
            gview[:] = getattr(grad, fname)
    return time.perf_counter() - t_c0


def _collect_worker_phase(
    *,
    cmd_qs: Sequence[Any],
    res_q: Any,
    active_count: int,
    use_hccl_grad: bool,
    worker_label: str,
) -> tuple[list[float], list[float], list[float]]:
    comp_times = [0.0] * active_count
    comm_times = [0.0] * active_count
    dev_times = [0.0] * active_count

    if not use_hccl_grad:
        errors: list[tuple[int, str]] = []
        for _ in range(active_count):
            _, r, cs, ms, dc, err = res_q.get()
            if err is not None:
                errors.append((r, err))
            else:
                comp_times[r] = cs
                comm_times[r] = ms
                dev_times[r] = dc
        if errors:
            errors.sort()
            r, err = errors[0]
            raise RuntimeError(f"{worker_label} {r} failed: {err}")
        return comp_times, comm_times, dev_times

    ready_ranks: list[int] = []
    errors = []
    for _ in range(active_count):
        _, r, cs, dc, err = res_q.get()
        if err is not None:
            errors.append((r, err))
        else:
            ready_ranks.append(r)
            comp_times[r] = cs
            dev_times[r] = dc

    if errors:
        for r in ready_ranks:
            cmd_qs[r].put(False)
        for _ in range(len(ready_ranks)):
            res_q.get()
        errors.sort()
        r, err = errors[0]
        raise RuntimeError(f"{worker_label} {r} failed: {err}")

    for r in range(active_count):
        cmd_qs[r].put(True)
    done_errors: list[tuple[int, str]] = []
    for _ in range(active_count):
        _, r, ms, err = res_q.get()
        if err is not None:
            done_errors.append((r, err))
        else:
            comm_times[r] = ms
    if done_errors:
        done_errors.sort()
        r, err = done_errors[0]
        raise RuntimeError(f"{worker_label} {r} failed during HCCL reduction: {err}")
    return comp_times, comm_times, dev_times


@dataclass
class ShotParallelResult:
    """Aggregated multi-NPU shot-parallel forward and optional backward result."""

    receivers: np.ndarray
    gradients: object | None
    rank_compute_seconds: list[float]
    rank_comm_seconds: list[float]
    wall_seconds: float
    rank_device_compute_seconds: list[float] | None = None
    reduce_mode: str = "none"


def _worker_main(
    rank: int,
    world_size: int,
    device: int,
    numa_cpus: set[int] | None,
    cmd_q: Any,
    res_q: Any,
) -> None:
    del world_size
    _apply_numa_affinity(numa_cpus)

    import ascendwave

    solver_map = {name: getattr(ascendwave, name) for name in _SOLVER_NAMES}
    hccl_comms: dict[int, Any] = {}

    try:
        while True:
            cmd = cmd_q.get()
            if cmd is None:
                break
            if _handle_hccl_control_cmd(cmd, rank, device, hccl_comms, res_q):
                continue

            (
                _,
                solver_spec,
                model_specs,
                kw,
                rec_out_spec,
                grad_in_spec,
                model_grad_fields,
                grad_out_specs,
                use_hccl,
                active_count,
            ) = cmd
            opened: list[shared_memory.SharedMemory] = []
            in_hccl_phase = False
            try:
                solver = solver_map[solver_spec] if isinstance(solver_spec, str) else solver_spec
                model_args, local_kw, grad_in = _unpack_worker_inputs(
                    model_specs, kw, grad_in_spec, opened
                )

                t0 = time.perf_counter()
                with solver(*model_args, device=device, **local_kw) as res:
                    rec = np.asarray(res.receivers)
                    dev_comp = float(getattr(res, "compute_seconds", None) or 0.0)
                    grad = res.backward(grad_in) if grad_in is not None else None
                comp_s = time.perf_counter() - t0
                if grad_in_spec is not None and grad is None:
                    raise RuntimeError(
                        "solver backward() returned None when receiver_gradient was provided"
                    )

                shm_r, rec_out = _from_shm(rec_out_spec)
                opened.append(shm_r)
                if rec_out.nbytes > 0:
                    rec_out[:] = rec

                if use_hccl and grad is not None:
                    in_hccl_phase = True
                comm_s = _finalize_worker_gradients(
                    rank=rank,
                    grad=grad,
                    model_grad_fields=model_grad_fields,
                    grad_out_specs=grad_out_specs,
                    use_hccl=use_hccl,
                    active_count=active_count,
                    hccl_comms=hccl_comms,
                    opened=opened,
                    comp_s=comp_s,
                    dev_comp=dev_comp,
                    cmd_q=cmd_q,
                    res_q=res_q,
                )
                if comm_s is not None:
                    res_q.put(("result", rank, comp_s, comm_s, dev_comp, None))
            except Exception as exc:
                if use_hccl and grad_in_spec is not None:
                    if in_hccl_phase:
                        res_q.put(("done", rank, 0.0, repr(exc)))
                    else:
                        res_q.put(("ready", rank, 0.0, 0.0, repr(exc)))
                else:
                    res_q.put(("result", rank, 0.0, 0.0, 0.0, repr(exc)))
            finally:
                for shm in opened:
                    shm.close()
    finally:
        _close_hccl_comms(hccl_comms)


class MultiNPUShotPool:
    """Persistent multi-process SPMD pool: one OS process per Ascend NPU.

    Args:
        devices: Unique non-negative Ascend NPU device indices.
        pin_numa: Pin each worker process to local NUMA CPUs discovered via
            ``detect_npu_numa_cpus()`` when available.
        backend: Model-gradient collective reduction backend for multi-NPU
            backward calls: ``"hccl"`` (default, lazy ``HcclCommunicator``) or
            explicit ``"shm"`` / ``"host"`` (deterministic host-side float64
            summation over POSIX shared memory). Bypassed whenever at most one
            rank executes shots.
    """

    def __init__(
        self,
        devices: Sequence[int],
        pin_numa: bool = True,
        backend: str = "hccl",
    ) -> None:
        self.devices = _validate_unique_devices(devices)
        self.world_size = len(self.devices)
        self.backend = _validate_backend(backend)
        self._ctx = mp.get_context("spawn")
        numa = detect_npu_numa_cpus() if pin_numa else []
        self._cmd_qs: list[Any] = []
        self._res_q: Any = self._ctx.Queue()
        self._procs: list[Any] = []
        self._hccl_initialized: set[int] = set()
        self._closed = False
        try:
            for rank, dev in enumerate(self.devices):
                q = self._ctx.Queue()
                cpus = numa[dev] if dev < len(numa) and numa[dev] else None
                proc = self._ctx.Process(
                    target=_worker_main,
                    args=(rank, self.world_size, dev, cpus, q, self._res_q),
                    daemon=True,
                )
                proc.start()
                self._cmd_qs.append(q)
                self._procs.append(proc)
        except BaseException:
            self.close()
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    def run(
        self,
        solver_name: str | Callable[..., Any],
        model_args: tuple[np.ndarray, ...],
        kwargs: dict,
        receiver_gradient: np.ndarray | None = None,
    ) -> ShotParallelResult:
        """Dispatch a shot batch across pool workers and assemble outputs."""
        if self._closed:
            raise RuntimeError("MultiNPUShotPool is closed")
        if isinstance(solver_name, str) and solver_name not in _SOLVER_NAMES:
            raise ValueError(
                f"Unsupported solver {solver_name!r}; expected one of {_SOLVER_NAMES}"
            )

        src_amp = np.asarray(kwargs["source_amplitudes"])
        rec_loc = np.asarray(kwargs["receiver_locations"])
        total_shots, ns, nt = src_amp.shape
        nr = rec_loc.shape[1]
        stride = int(kwargs.get("receiver_stride", 1))
        sample_steps = (nt + stride - 1) // stride
        out_dtype = _resolve_output_dtype(solver_name, kwargs, src_amp)

        slices = partition_shots(total_shots, self.world_size)
        active_slices = [sl for sl in slices if sl.stop > sl.start]
        active_count = len(active_slices)
        use_hccl_grad = (
            receiver_gradient is not None
            and active_count > 1
            and self.backend == "hccl"
        )
        if receiver_gradient is None or active_count <= 1:
            reduce_mode = "none"
        else:
            reduce_mode = self.backend

        grad_cls = None
        grad_field_shapes: dict[str, tuple[int, ...]] = {}
        model_grad_fields: tuple[str, ...] = ()
        if receiver_gradient is not None:
            grad_cls, grad_field_shapes = _solver_grad_schema(
                solver_name, tuple(int(d) for d in np.asarray(model_args[0]).shape)
            )
            model_grad_fields = tuple(sorted(grad_field_shapes))

        if use_hccl_grad:
            _ensure_hccl_group(
                self._cmd_qs, self._res_q, self._hccl_initialized, active_count
            )

        shms: list[shared_memory.SharedMemory] = []
        try:
            model_specs: list[_ShmSpec] = []
            for arr in model_args:
                shm, sp = _to_shm(np.asarray(arr))
                shms.append(shm)
                model_specs.append(sp)

            rec_out_shms: list[tuple[shared_memory.SharedMemory, _ShmSpec]] = []
            shared_model_grad_map = _alloc_shared_model_grad_shms(
                use_hccl_grad=use_hccl_grad,
                model_grad_fields=model_grad_fields,
                grad_field_shapes=grad_field_shapes,
                out_dtype=out_dtype,
                shms=shms,
            )

            grad_out_all: list[dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]]] = []
            t0 = time.perf_counter()
            for r, sl in enumerate(active_slices):
                cnt = sl.stop - sl.start
                lkw = _slice_shot_kwargs(kwargs, sl)
                for key in ("source_amplitudes", "source_locations", "receiver_locations"):
                    if key in lkw and lkw[key] is not None:
                        shm, sp = _to_shm(lkw[key])
                        shms.append(shm)
                        lkw[key] = sp

                r_shm, r_spec = _alloc_shm((cnt, nr, sample_steps), out_dtype)
                shms.append(r_shm)
                rec_out_shms.append((r_shm, r_spec))

                g_in_spec, g_out_specs, g_out_map = _alloc_rank_grad_shms(
                    rank=r,
                    shot_slice=sl,
                    shot_count=cnt,
                    ns=ns,
                    nt=nt,
                    out_dtype=out_dtype,
                    receiver_gradient=receiver_gradient,
                    use_hccl_grad=use_hccl_grad,
                    model_grad_fields=model_grad_fields,
                    grad_field_shapes=grad_field_shapes,
                    shared_model_grad_map=shared_model_grad_map,
                    shms=shms,
                )
                grad_out_all.append(g_out_map)

                self._cmd_qs[r].put(
                    (
                        "run",
                        solver_name,
                        model_specs,
                        lkw,
                        r_spec,
                        g_in_spec,
                        model_grad_fields,
                        g_out_specs,
                        use_hccl_grad,
                        active_count,
                    )
                )

            act_comp, act_comm, act_dev = _collect_worker_phase(
                cmd_qs=self._cmd_qs,
                res_q=self._res_q,
                active_count=active_count,
                use_hccl_grad=use_hccl_grad,
                worker_label="Worker rank",
            )

            t_red0 = time.perf_counter()
            recs, final_grad = _assemble_pool_outputs(
                rec_out_shms=rec_out_shms,
                grad_out_all=grad_out_all,
                grad_cls=grad_cls,
                model_grad_fields=model_grad_fields,
                out_dtype=out_dtype,
                use_hccl_grad=use_hccl_grad,
                active_count=active_count,
                comp_times=act_comp,
            )
            red_s = time.perf_counter() - t_red0
            wall = time.perf_counter() - t0

            comp_times = act_comp + [0.0] * (self.world_size - active_count)
            comm_times = [c + red_s for c in act_comm] + [0.0] * (
                self.world_size - active_count
            )
            dev_times = act_dev + [0.0] * (self.world_size - active_count)
            return ShotParallelResult(
                receivers=recs,
                gradients=final_grad,
                rank_compute_seconds=comp_times,
                rank_comm_seconds=comm_times,
                wall_seconds=wall,
                rank_device_compute_seconds=dev_times,
                reduce_mode=reduce_mode,
            )
        finally:
            _cleanup_shms(shms)

    def close(self) -> None:
        """Close worker HCCL communicators and terminate worker processes idempotently."""
        if self._closed:
            return
        self._closed = True
        self._hccl_initialized.clear()
        _close_workers(self._cmd_qs, self._procs)

    def __enter__(self) -> "MultiNPUShotPool":
        if self._closed:
            raise RuntimeError("MultiNPUShotPool is closed")
        return self

    def __exit__(self, *_) -> None:
        self.close()


__all__ = [
    "MultiNPUShotPool",
    "ShotParallelResult",
    "detect_npu_numa_cpus",
    "partition_shots",
]
