"""2D hybrid parallelism: shot-parallel groups x multi-NPU P2P domain decomposition.

Supports arbitrary ``shot_groups x domain_size`` topologies (such as 1x1, 2x1,
1x2, 4x1, 2x2, 1x4, 8x1, 4x2, 2x4, and 1x8) across Atlas A2 (Ascend 910B,
DAV_2201), Atlas A3 (Ascend 910_93 / 910C, DAV_2201), and Atlas A5 (Ascend
950PR / 950DT, DAV_3510). Multi-shot-group backward reduction defaults to lazy
HCCL across each group's lead device and is bypassed whenever at most one shot
group is active.
"""

import multiprocessing as mp
import time
from collections.abc import Sequence
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

import numpy as np

from ..common.checkpoint import partition_shots
from ..domain_decomp.native_dd import (
    elastic3d_dd_fwi_npu,
    elastic3d_dd_npu,
    maxwell3d_dd_npu,
    scalar3d_dd_npu,
)
from ..shot_pool import (
    _alloc_rank_grad_shms,
    _alloc_shared_model_grad_shms,
    _alloc_shm,
    _apply_numa_affinity,
    _assemble_pool_outputs,
    _cleanup_shms,
    _close_hccl_comms,
    _close_workers,
    _collect_worker_phase,
    _ensure_hccl_group,
    _finalize_worker_gradients,
    _from_shm,
    _handle_hccl_control_cmd,
    _ShmSpec,
    _slice_shot_kwargs,
    _solver_grad_schema,
    _to_shm,
    _unpack_worker_inputs,
    _validate_backend,
    _validate_unique_devices,
    detect_npu_numa_cpus,
)

_HYBRID_SOLVERS = ("scalar3d", "maxwell3d", "elastic3d")


@dataclass
class HybridParallelResult:
    """Aggregated forward receivers, optional gradients, and timing summary."""

    receivers: np.ndarray
    gradients: object | None
    wall_seconds: float
    compute_seconds: float
    comm_seconds: float
    shot_groups: int
    domain_size: int
    reduce_mode: str = "none"


def _hybrid_worker_main(
    group_id: int,
    group_devices: list[int],
    numa_cpus: set[int] | None,
    cmd_q: Any,
    res_q: Any,
) -> None:
    _apply_numa_affinity(numa_cpus)

    import ascendwave

    single_map = {
        "scalar3d": ascendwave.scalar3d,
        "maxwell3d": ascendwave.maxwell3d,
        "elastic3d": ascendwave.elastic3d,
    }
    lead_device = group_devices[0]
    hccl_comms: dict[int, Any] = {}

    try:
        while True:
            cmd = cmd_q.get()
            if cmd is None:
                break
            if _handle_hccl_control_cmd(cmd, group_id, lead_device, hccl_comms, res_q):
                continue

            (
                _,
                solver_name,
                model_specs,
                kw,
                rec_out_spec,
                grad_in_spec,
                model_grad_fields,
                grad_out_specs,
                use_hccl,
                active_groups,
            ) = cmd
            opened: list[shared_memory.SharedMemory] = []
            in_hccl_phase = False
            try:
                model_args, local_kw, grad_in = _unpack_worker_inputs(
                    model_specs, kw, grad_in_spec, opened
                )

                use_cache = bool(local_kw.pop("use_cache", True))
                overlap = bool(local_kw.pop("overlap", True))

                t0 = time.perf_counter()
                grad = None
                if len(group_devices) == 1:
                    solver = single_map[solver_name]
                    with solver(*model_args, device=lead_device, **local_kw) as res:
                        rec = np.asarray(res.receivers)
                        grad = res.backward(grad_in) if grad_in is not None else None
                else:
                    local_kw.pop("requires_grad", None)
                    ckpt = local_kw.pop("checkpoint_interval", 10)
                    if solver_name == "elastic3d":
                        if grad_in is not None:
                            dd = elastic3d_dd_fwi_npu(
                                *model_args,
                                grid_spacing=local_kw["grid_spacing"],
                                dt=local_kw["dt"],
                                source_amplitudes=local_kw["source_amplitudes"],
                                source_locations=local_kw["source_locations"],
                                receiver_locations=local_kw["receiver_locations"],
                                receiver_gradient=grad_in,
                                pml_width=local_kw.get("pml_width", 10),
                                checkpoint_interval=ckpt if ckpt is not None else 10,
                                devices=group_devices,
                                receiver_stride=local_kw.get("receiver_stride", 1),
                                use_cache=use_cache,
                                overlap=overlap,
                                return_grads=True,
                            )
                            rec = dd.receivers
                            grad = dd.gradients
                        else:
                            dd = elastic3d_dd_npu(
                                *model_args,
                                grid_spacing=local_kw["grid_spacing"],
                                dt=local_kw["dt"],
                                source_amplitudes=local_kw["source_amplitudes"],
                                source_locations=local_kw["source_locations"],
                                receiver_locations=local_kw["receiver_locations"],
                                pml_width=local_kw.get("pml_width", 10),
                                devices=group_devices,
                                receiver_stride=local_kw.get("receiver_stride", 1),
                                use_cache=use_cache,
                                overlap=overlap,
                                return_vz_final=False,
                            )
                            rec = dd.receivers
                    elif solver_name == "maxwell3d":
                        if grad_in is not None:
                            raise NotImplementedError(
                                "maxwell3d multi-NPU DD FWI backward is not implemented yet"
                            )
                        dd = maxwell3d_dd_npu(
                            *model_args,
                            grid_spacing=local_kw["grid_spacing"],
                            dt=local_kw["dt"],
                            source_amplitudes=local_kw["source_amplitudes"],
                            source_locations=local_kw["source_locations"],
                            receiver_locations=local_kw["receiver_locations"],
                            pml_width=local_kw.get("pml_width", 6),
                            devices=group_devices,
                            receiver_stride=local_kw.get("receiver_stride", 1),
                            use_cache=use_cache,
                            overlap=overlap,
                            return_ez_final=False,
                        )
                        rec = dd.receivers
                    elif solver_name == "scalar3d":
                        if grad_in is not None:
                            raise NotImplementedError(
                                "scalar3d multi-NPU DD FWI backward is not implemented yet"
                            )
                        dd = scalar3d_dd_npu(
                            *model_args,
                            grid_spacing=local_kw["grid_spacing"],
                            dt=local_kw["dt"],
                            source_amplitudes=local_kw["source_amplitudes"],
                            source_locations=local_kw["source_locations"],
                            receiver_locations=local_kw["receiver_locations"],
                            pml_width=local_kw.get("pml_width", 10),
                            pml_freq=local_kw.get("pml_freq", 25.0),
                            max_velocity=local_kw.get("max_velocity", None),
                            devices=group_devices,
                            receiver_stride=local_kw.get("receiver_stride", 1),
                            use_cache=use_cache,
                            overlap=overlap,
                            return_u_final=False,
                        )
                        rec = dd.receivers
                    else:
                        raise ValueError(f"Unsupported hybrid solver {solver_name!r}")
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
                    rank=group_id,
                    grad=grad,
                    model_grad_fields=model_grad_fields,
                    grad_out_specs=grad_out_specs,
                    use_hccl=use_hccl,
                    active_count=active_groups,
                    hccl_comms=hccl_comms,
                    opened=opened,
                    comp_s=comp_s,
                    dev_comp=0.0,
                    cmd_q=cmd_q,
                    res_q=res_q,
                )
                if comm_s is not None:
                    res_q.put(("result", group_id, comp_s, comm_s, 0.0, None))
            except Exception as exc:
                if use_hccl and grad_in_spec is not None:
                    if in_hccl_phase:
                        res_q.put(("done", group_id, 0.0, repr(exc)))
                    else:
                        res_q.put(("ready", group_id, 0.0, 0.0, repr(exc)))
                else:
                    res_q.put(("result", group_id, 0.0, 0.0, 0.0, repr(exc)))
            finally:
                for shm in opened:
                    shm.close()
    finally:
        _close_hccl_comms(hccl_comms)


def partition_hybrid_groups(devices: Sequence[int], domain_size: int) -> list[list[int]]:
    """Partition unique ``devices`` into contiguous domain-decomposition groups.

    Supports any positive factorization ``len(devices) == shot_groups * domain_size``
    (e.g., 1x1, 2x1, 1x2, 4x1, 2x2, 1x4, 8x1, 4x2, 2x4, and 1x8).
    """
    if (
        isinstance(domain_size, (bool, np.bool_))
        or not isinstance(domain_size, (int, np.integer))
        or domain_size < 1
    ):
        raise ValueError(f"domain_size must be a positive integer, got {domain_size!r}")
    devs = _validate_unique_devices(devices)
    dsize = int(domain_size)
    if len(devs) % dsize != 0:
        raise ValueError(
            f"len(devices)={len(devs)} must be a positive multiple of domain_size={dsize}"
        )
    return [devs[g * dsize : (g + 1) * dsize] for g in range(len(devs) // dsize)]


class HybridParallelPool:
    """2D hybrid pool: ``shot_groups`` worker processes x ``domain_size`` NPUs each.

    Args:
        devices: Unique non-negative Ascend NPU device indices.
        domain_size: Number of NPUs per Z-slab domain-decomposition group.
        pin_numa: Pin each worker process to the union of local NUMA CPU sets
            for the devices assigned to its group when available.
        backend: Inter-shot-group gradient reduction backend for backward calls
            when more than one shot group is active: ``"hccl"`` (default, lazy
            ``HcclCommunicator`` across each group's lead device) or explicit
            ``"shm"`` / ``"host"`` (deterministic host-side float64 summation
            over POSIX shared memory). Bypassed when ``shot_groups == 1`` or
            only one group receives shots.
    """

    def __init__(
        self,
        devices: Sequence[int],
        domain_size: int = 2,
        pin_numa: bool = True,
        backend: str = "hccl",
    ) -> None:
        self.groups = partition_hybrid_groups(devices, domain_size)
        self.devices = [dev for grp in self.groups for dev in grp]
        self.domain_size = int(domain_size)
        self.shot_groups = len(self.groups)
        self.backend = _validate_backend(backend)
        self._ctx = mp.get_context("spawn")
        numa = detect_npu_numa_cpus() if pin_numa else []
        self._cmd_qs: list[Any] = []
        self._res_q: Any = self._ctx.Queue()
        self._procs: list[Any] = []
        self._hccl_initialized: set[int] = set()
        self._closed = False
        try:
            for gid, gdevs in enumerate(self.groups):
                q = self._ctx.Queue()
                cpus: set[int] = set()
                for dev in gdevs:
                    if dev < len(numa):
                        cpus.update(numa[dev])
                proc = self._ctx.Process(
                    target=_hybrid_worker_main,
                    args=(gid, gdevs, cpus or None, q, self._res_q),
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
        solver_name: str,
        model_args: tuple[np.ndarray, ...],
        kwargs: dict,
        receiver_gradient: np.ndarray | None = None,
        overlap: bool = True,
        use_cache: bool = True,
    ) -> HybridParallelResult:
        """Execute a 3D solver across the configured ``shot_groups x domain_size`` grid."""
        if self._closed:
            raise RuntimeError("HybridParallelPool is closed")
        if solver_name not in _HYBRID_SOLVERS:
            raise ValueError(
                f"Unsupported hybrid solver {solver_name!r}; expected one of {_HYBRID_SOLVERS}"
            )
        if receiver_gradient is not None and self.domain_size > 1 and solver_name != "elastic3d":
            raise NotImplementedError(
                f"{solver_name} multi-NPU DD FWI backward is not implemented yet"
            )

        out_dtype = np.dtype(np.float32)
        src_amp = np.asarray(kwargs["source_amplitudes"], dtype=out_dtype)
        rec_loc = np.asarray(kwargs["receiver_locations"])
        shots, ns, nt = src_amp.shape
        nr = rec_loc.shape[1]
        stride = int(kwargs.get("receiver_stride", 1))
        sample_steps = (nt + stride - 1) // stride

        slices = partition_shots(shots, self.shot_groups)
        active_slices = [sl for sl in slices if sl.stop > sl.start]
        active_groups = len(active_slices)
        use_hccl_grad = (
            receiver_gradient is not None
            and active_groups > 1
            and self.backend == "hccl"
        )
        if receiver_gradient is None or active_groups <= 1:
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
                self._cmd_qs, self._res_q, self._hccl_initialized, active_groups
            )

        shms: list[shared_memory.SharedMemory] = []
        t0 = time.perf_counter()
        try:
            model_specs: list[_ShmSpec] = []
            for model_arr in model_args:
                shm, sp = _to_shm(np.asarray(model_arr, dtype=out_dtype))
                shms.append(shm)
                model_specs.append(sp)

            shared_model_grad_map = _alloc_shared_model_grad_shms(
                use_hccl_grad=use_hccl_grad,
                model_grad_fields=model_grad_fields,
                grad_field_shapes=grad_field_shapes,
                out_dtype=out_dtype,
                shms=shms,
            )

            rec_out_shms: list[tuple[shared_memory.SharedMemory, _ShmSpec]] = []
            grad_out_all: list[dict[str, tuple[shared_memory.SharedMemory, _ShmSpec]]] = []

            for gid, sl in enumerate(active_slices):
                s_cnt = sl.stop - sl.start
                sub_kw = _slice_shot_kwargs(kwargs, sl)
                sub_kw["use_cache"] = use_cache
                sub_kw["overlap"] = overlap
                if receiver_gradient is not None and self.domain_size == 1:
                    sub_kw["requires_grad"] = True
                for key in ("source_amplitudes", "source_locations", "receiver_locations"):
                    if key in sub_kw and sub_kw[key] is not None:
                        shm, sp = _to_shm(np.asarray(sub_kw[key]))
                        shms.append(shm)
                        sub_kw[key] = sp

                sr, sp_r = _alloc_shm((s_cnt, nr, sample_steps), out_dtype)
                shms.append(sr)
                rec_out_shms.append((sr, sp_r))

                g_in_spec, g_specs, g_map = _alloc_rank_grad_shms(
                    rank=gid,
                    shot_slice=sl,
                    shot_count=s_cnt,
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
                grad_out_all.append(g_map)

                self._cmd_qs[gid].put(
                    (
                        "run",
                        solver_name,
                        model_specs,
                        sub_kw,
                        sp_r,
                        g_in_spec,
                        model_grad_fields,
                        g_specs,
                        use_hccl_grad,
                        active_groups,
                    )
                )

            comp_times, comm_times, _ = _collect_worker_phase(
                cmd_qs=self._cmd_qs,
                res_q=self._res_q,
                active_count=active_groups,
                use_hccl_grad=use_hccl_grad,
                worker_label="Hybrid group",
            )

            t_red0 = time.perf_counter()
            receivers, grad_obj = _assemble_pool_outputs(
                rec_out_shms=rec_out_shms,
                grad_out_all=grad_out_all,
                grad_cls=grad_cls,
                model_grad_fields=model_grad_fields,
                out_dtype=out_dtype,
                use_hccl_grad=use_hccl_grad,
                active_count=active_groups,
                comp_times=comp_times,
            )
            red_s = time.perf_counter() - t_red0
            wall_s = time.perf_counter() - t0
            return HybridParallelResult(
                receivers=receivers,
                gradients=grad_obj,
                wall_seconds=wall_s,
                compute_seconds=max(comp_times, default=0.0),
                comm_seconds=max(comm_times, default=0.0) + red_s,
                shot_groups=self.shot_groups,
                domain_size=self.domain_size,
                reduce_mode=reduce_mode,
            )
        finally:
            _cleanup_shms(shms)

    def close(self) -> None:
        """Close worker HCCL communicators and shut down worker processes idempotently."""
        if self._closed:
            return
        self._closed = True
        self._hccl_initialized.clear()
        _close_workers(self._cmd_qs, self._procs)

    def __enter__(self) -> "HybridParallelPool":
        if self._closed:
            raise RuntimeError("HybridParallelPool is closed")
        return self

    def __exit__(self, *_) -> None:
        self.close()
