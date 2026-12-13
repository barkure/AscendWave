"""CPU-only unit tests for shot partitioning, checkpoint planning, and multi-NPU API."""

import functools
import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pytest

import ascendwave
from ascendwave import (
    DistributedCheckpointPlan,
    DistributedResult,
    ElasticGradient,
    MaxwellGradient,
    ScalarGradient,
    ShotShardPlan,
    elastic2d,
    elastic3d,
    maxwell2d,
    maxwell3d,
    partition_shots,
    plan_distributed_checkpoint,
    reduce_gradient_tree,
    run_multi_device,
    scalar2d,
    scalar3d,
)
from ascendwave.common import runtime as runtime_mod
from ascendwave.common.checkpoint import plan_checkpoint
from ascendwave.distributed import Communicator


def _copy_signature(target):
    """Wrap a fake solver so inspect.signature matches the real AscendWave entrypoint."""

    def decorator(fn):
        @functools.wraps(target)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        wrapper.__signature__ = inspect.signature(target)
        return wrapper

    return decorator


class _FakeResult:
    """Minimal shard result supporting deterministic linear adjoint verification."""

    def __init__(
        self,
        receivers,
        backward_fn,
        *,
        device,
        device_bytes,
        requires_grad,
        close_log=None,
        close_error=None,
    ):
        self.receivers = receivers
        self._backward_fn = backward_fn
        self.device = device
        self.device_bytes = device_bytes
        self.requires_grad = requires_grad
        self._close_log = close_log
        self._close_error = close_error
        self.closed = False

    def backward(self, receiver_gradient):
        if self.closed:
            raise RuntimeError("shard context already closed")
        if not self.requires_grad:
            raise RuntimeError("shard requires_grad is False")
        return self._backward_fn(receiver_gradient)

    def close(self):
        if not self.closed:
            self.closed = True
            if self._close_log is not None:
                self._close_log.append(self.device)
            if self._close_error is not None:
                raise self._close_error


class _BarrierCommunicator:
    """Thread-synchronized in-process Communicator simulating SPMD HCCL all-reduce."""

    def __init__(self, world_size: int, timeout: float = 5.0):
        self.world_size = world_size
        self._timeout = timeout
        self._barrier = threading.Barrier(world_size)
        self._lock = threading.Lock()
        self._round = 0
        self._slots: dict[int, list[np.ndarray]] = {}
        self._reduced: dict[int, np.ndarray] = {}
        self.call_count = 0

    def all_reduce_sum(self, array: np.ndarray) -> np.ndarray:
        arr = np.asarray(array)
        with self._lock:
            step = self._round
            bucket = self._slots.setdefault(step, [])
            bucket.append(arr.copy())
            self.call_count += 1
        leader = self._barrier.wait(timeout=self._timeout)
        if leader == 0:
            items = self._slots.pop(step)
            for other in items[1:]:
                assert other.shape == items[0].shape
                assert other.dtype == items[0].dtype
            acc = np.zeros(items[0].shape, dtype=np.float64)
            for item in items:
                acc += item.astype(np.float64)
            self._reduced[step] = acc.astype(items[0].dtype)
            self._round = step + 1
        self._barrier.wait(timeout=self._timeout)
        return self._reduced[step].copy()


class _RankBarrierCommunicator:
    """Per-device wrapper around _BarrierCommunicator verifying distinct rank calls."""

    def __init__(self, shared: _BarrierCommunicator, *, rank: int, device: int):
        self.shared = shared
        self.rank = rank
        self.device = device
        self.world_size = shared.world_size
        self.calls: list[tuple[tuple[int, ...], np.dtype, int]] = []

    def all_reduce_sum(self, array: np.ndarray) -> np.ndarray:
        arr = np.asarray(array)
        self.calls.append((arr.shape, arr.dtype, threading.get_ident()))
        return self.shared.all_reduce_sum(arr)


def _make_barrier_group(devices):
    dev_tuple = tuple(devices)
    shared = _BarrierCommunicator(len(dev_tuple))
    return tuple(
        _RankBarrierCommunicator(shared, rank=rank, device=dev)
        for rank, dev in enumerate(dev_tuple)
    )


def _model_and_receiver_kernel(models, q, src_loc, rec_loc, *, initial_u=None):
    """Deterministic differentiable synthetic map (models, q) -> receivers [S, R, T]."""
    dtype = models[0].dtype
    shots, _ns, _nt = q.shape
    nd = rec_loc.shape[2]
    q64 = q.astype(np.float64)
    model_weights = np.stack([m.astype(np.float64).mean() for m in models], axis=0)
    # Per-shot/source/receiver deterministic geometric factor so shot ordering matters.
    src_tag = (src_loc.astype(np.float64) * np.arange(1, nd + 1)).sum(axis=-1) + 1.0
    rec_tag = (rec_loc.astype(np.float64) * np.arange(2, nd + 2)).sum(axis=-1) + 1.0
    weighted_q = (q64 * src_tag[:, :, None]).sum(axis=1)  # [S, T]
    scale = float(model_weights.sum())
    receivers = scale * rec_tag[:, :, None] * weighted_q[:, None, :]
    if initial_u is not None:
        u64 = np.asarray(initial_u, dtype=np.float64)
        if u64.ndim == nd:
            bias = np.full((shots,), u64.mean(), dtype=np.float64)
        elif u64.shape[0] == 1:
            bias = np.full((shots,), u64[0].mean(), dtype=np.float64)
        else:
            bias = u64.reshape(shots, -1).mean(axis=1)
        receivers = receivers + bias[:, None, None]

    def grad_fn(grad_rec):
        g64 = np.asarray(grad_rec, dtype=np.float64)
        per_shot_scalar = (g64 * rec_tag[:, :, None] * weighted_q[:, None, :]).sum(
            axis=(1, 2)
        )
        # Position-dependent spatial pattern per model parameter and shot.
        model_grads = []
        for idx, m in enumerate(models):
            basis = np.linspace(0.5 + idx, 1.5 + idx, m.size, dtype=np.float64).reshape(
                m.shape
            )
            acc = np.zeros(m.shape, dtype=np.float64)
            for s in range(shots):
                acc += per_shot_scalar[s] * basis * (1.0 + 0.05 * src_tag[s, 0])
            model_grads.append(acc.astype(dtype))
        g_wq = scale * (g64 * rec_tag[:, :, None]).sum(axis=1)  # [S, T]
        gq = (g_wq[:, None, :] * src_tag[:, :, None]).astype(dtype)
        return model_grads, gq

    return receivers.astype(dtype), grad_fn


def _make_fake_solver(name, *, delay_by_device=None, fail_on_device=None, close_log=None, close_error_device=None, recorded_calls=None):
    def _run(models, q, src, rec, *, device, requires_grad, grad_cls, initial_state=None, memory_budget_bytes=None):
        if recorded_calls is not None:
            recorded_calls.append(
                {
                    "device": device,
                    "shots": q.shape[0],
                    "memory_budget_bytes": memory_budget_bytes,
                    "initial_state": initial_state,
                }
            )
        if delay_by_device and device in delay_by_device:
            time.sleep(delay_by_device[device])
        if fail_on_device is not None and device == fail_on_device:
            raise RuntimeError(f"synthetic forward failure on device {device}")
        initial_u = None if not initial_state else initial_state.get("u")
        receivers, grad_fn = _model_and_receiver_kernel(
            models, q, src, rec, initial_u=initial_u
        )

        def backward(grad_rec):
            if delay_by_device and device in delay_by_device:
                time.sleep(delay_by_device[device])
            m_grads, gq = grad_fn(grad_rec)
            if grad_cls is ScalarGradient:
                return ScalarGradient(
                    velocity=m_grads[0],
                    source_amplitudes=gq,
                    elapsed_seconds=0.01 * (device + 1),
                    compute_seconds=0.005 * (device + 1),
                    timings={"device": device, "native_device_peak_bytes": 4096 * q.shape[0]},
                )
            if grad_cls is MaxwellGradient:
                return MaxwellGradient(
                    epsilon_r=m_grads[0],
                    sigma=m_grads[1],
                    source_amplitudes=gq,
                )
            return ElasticGradient(
                lamb=m_grads[0],
                mu=m_grads[1],
                buoyancy=m_grads[2],
                source_amplitudes=gq,
            )

        err = (
            RuntimeError(f"close boom on device {device}")
            if close_error_device == device
            else None
        )
        return _FakeResult(
            receivers,
            backward,
            device=device,
            device_bytes=2048 * q.shape[0],
            requires_grad=requires_grad,
            close_log=close_log,
            close_error=err,
        )

    if name == "scalar2d":

        @_copy_signature(scalar2d)
        def fake_s2(
            velocity,
            grid_spacing,
            dt,
            *,
            source_amplitudes=None,
            source_locations=None,
            receiver_locations=None,
            accuracy=2,
            pml_width=10,
            pml_freq=25.0,
            max_velocity=None,
            backend="npu",
            device=0,
            requires_grad=False,
            checkpoint_interval=None,
            memory_budget_bytes=None,
            memory_reserve_bytes=0,
            receiver_stride=1,
            initial_state=None,
            return_state=False,
            nt=None,
            sample_steps=1,
            forward_callback=None,
            callback_frequency=1,
        ):
            return _run(
                (velocity,),
                source_amplitudes,
                source_locations,
                receiver_locations,
                device=device,
                requires_grad=requires_grad,
                grad_cls=ScalarGradient,
                initial_state=initial_state,
                memory_budget_bytes=memory_budget_bytes,
            )

        return fake_s2

    if name == "scalar3d":

        @_copy_signature(scalar3d)
        def fake_s3(
            velocity,
            grid_spacing,
            dt,
            *,
            source_amplitudes=None,
            source_locations=None,
            receiver_locations=None,
            accuracy=2,
            pml_width=10,
            pml_freq=25.0,
            max_velocity=None,
            backend="npu",
            device=0,
            requires_grad=False,
            checkpoint_interval=None,
            memory_budget_bytes=None,
            memory_reserve_bytes=0,
            receiver_stride=1,
            initial_state=None,
            return_state=False,
            nt=None,
            sample_steps=1,
            forward_callback=None,
            callback_frequency=1,
        ):
            return _run(
                (velocity,),
                source_amplitudes,
                source_locations,
                receiver_locations,
                device=device,
                requires_grad=requires_grad,
                grad_cls=ScalarGradient,
                initial_state=initial_state,
                memory_budget_bytes=memory_budget_bytes,
            )

        return fake_s3

    if name == "maxwell2d":

        @_copy_signature(maxwell2d)
        def fake_m2(
            epsilon_r,
            sigma,
            dx,
            dt,
            *,
            dy=None,
            source_locations=None,
            receiver_locations=None,
            source_amplitudes=None,
            pml_width=10,
            receiver_stride=1,
            requires_grad=False,
            backend="auto",
            device=0,
            checkpoint_interval=None,
        ):
            return _run(
                (epsilon_r, sigma),
                source_amplitudes,
                source_locations,
                receiver_locations,
                device=device,
                requires_grad=requires_grad,
                grad_cls=MaxwellGradient,
            )

        return fake_m2

    if name == "maxwell3d":

        @_copy_signature(maxwell3d)
        def fake_m3(
            epsilon_r,
            sigma,
            grid_spacing,
            dt,
            *,
            source_locations=None,
            receiver_locations=None,
            source_amplitudes=None,
            pml_width=6,
            receiver_stride=1,
            requires_grad=False,
            backend="auto",
            device=0,
            checkpoint_interval=None,
        ):
            return _run(
                (epsilon_r, sigma),
                source_amplitudes,
                source_locations,
                receiver_locations,
                device=device,
                requires_grad=requires_grad,
                grad_cls=MaxwellGradient,
            )

        return fake_m3

    if name == "elastic2d":

        @_copy_signature(elastic2d)
        def fake_e2(
            lamb,
            mu,
            buoyancy,
            grid_spacing,
            dt,
            source_amplitudes=None,
            source_locations=None,
            receiver_locations=None,
            pml_width=10,
            pml_freq=15.0,
            receiver_stride=1,
            requires_grad=False,
            checkpoint_interval=None,
            device=0,
            backend="auto",
        ):
            return _run(
                (lamb, mu, buoyancy),
                source_amplitudes,
                source_locations,
                receiver_locations,
                device=device,
                requires_grad=requires_grad,
                grad_cls=ElasticGradient,
            )

        return fake_e2

    if name == "elastic3d":

        @_copy_signature(elastic3d)
        def fake_e3(
            lamb,
            mu,
            buoyancy,
            grid_spacing,
            dt,
            source_amplitudes=None,
            source_locations=None,
            receiver_locations=None,
            pml_width=6,
            receiver_stride=1,
            requires_grad=False,
            checkpoint_interval=None,
            device=0,
            backend="auto",
        ):
            return _run(
                (lamb, mu, buoyancy),
                source_amplitudes,
                source_locations,
                receiver_locations,
                device=device,
                requires_grad=requires_grad,
                grad_cls=ElasticGradient,
            )

        return fake_e3

    raise ValueError(f"unknown solver {name}")


def _make_solver_inputs(name, shots=8, ns=2, nr=3, nt=5, dtype=np.float32, seed=7):
    rng = np.random.default_rng(seed)
    nd = 2 if name.endswith("2d") else 3
    shape = (6, 7) if nd == 2 else (4, 5, 6)
    q = rng.normal(size=(shots, ns, nt)).astype(dtype)
    src = rng.integers(1, 3, size=(shots, ns, nd), dtype=np.int64)
    rec = rng.integers(1, 3, size=(shots, nr, nd), dtype=np.int64)
    if name.startswith("scalar"):
        v = rng.uniform(1500.0, 2500.0, size=shape).astype(dtype)
        args = (v, 10.0, 0.001)
        kw = {
            "source_amplitudes": q,
            "source_locations": src,
            "receiver_locations": rec,
            "requires_grad": True,
        }
        return args, kw, ScalarGradient, ("velocity",)
    if name == "maxwell2d":
        eps = rng.uniform(1.0, 4.0, size=shape).astype(dtype)
        sig = rng.uniform(0.01, 0.1, size=shape).astype(dtype)
        args = (eps, sig, 0.05, 1e-11)
        kw = {
            "source_amplitudes": q,
            "source_locations": src,
            "receiver_locations": rec,
            "requires_grad": True,
        }
        return args, kw, MaxwellGradient, ("epsilon_r", "sigma")
    if name == "maxwell3d":
        eps = rng.uniform(1.0, 4.0, size=shape).astype(dtype)
        sig = rng.uniform(0.01, 0.1, size=shape).astype(dtype)
        args = (eps, sig, (0.05, 0.05, 0.05), 1e-11)
        kw = {
            "source_amplitudes": q,
            "source_locations": src,
            "receiver_locations": rec,
            "requires_grad": True,
        }
        return args, kw, MaxwellGradient, ("epsilon_r", "sigma")
    lamb = rng.uniform(2.0, 5.0, size=shape).astype(dtype)
    mu = rng.uniform(1.0, 3.0, size=shape).astype(dtype)
    buoy = rng.uniform(0.3, 0.6, size=shape).astype(dtype)
    args = (lamb, mu, buoy, 10.0, 0.001)
    kw = {
        "source_amplitudes": q,
        "source_locations": src,
        "receiver_locations": rec,
        "requires_grad": True,
    }
    return args, kw, ElasticGradient, ("lamb", "mu", "buoyancy")


def test_public_exports_sorted():
    assert ascendwave.__all__ == sorted(ascendwave.__all__)
    expected = {
        "DistributedCheckpointPlan",
        "DistributedResult",
        "ShotShardPlan",
        "partition_shots",
        "plan_distributed_checkpoint",
        "reduce_gradient_tree",
        "run_multi_device",
    }
    assert expected.issubset(set(ascendwave.__all__))
    assert issubclass(_BarrierCommunicator, Communicator)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_partition_shots_balanced_64(world_size):
    slices = partition_shots(64, world_size)
    assert len(slices) == world_size
    expected_len = 64 // world_size
    offset = 0
    for sl in slices:
        assert sl == slice(offset, offset + expected_len)
        offset += expected_len
    assert offset == 64


def test_partition_shots_indivisible_and_underfilled():
    indiv = partition_shots(10, 4)
    assert indiv == (slice(0, 3), slice(3, 6), slice(6, 8), slice(8, 10))
    lengths = [sl.stop - sl.start for sl in indiv]
    assert max(lengths) - min(lengths) <= 1

    sparse = partition_shots(2, 8)
    assert sparse == (
        slice(0, 1),
        slice(1, 2),
        slice(2, 2),
        slice(2, 2),
        slice(2, 2),
        slice(2, 2),
        slice(2, 2),
        slice(2, 2),
    )


def test_partition_shots_weighted():
    slices = partition_shots(12, 3, weights=[1.0, 2.0, 3.0])
    assert slices == (slice(0, 2), slice(2, 6), slice(6, 12))

    # Equal weights match unweighted split.
    assert partition_shots(10, 4, weights=[5, 5, 5, 5]) == partition_shots(10, 4)

    # Large finite weights whose unscaled sum exceeds float64 max do not overflow.
    huge = partition_shots(6, 2, weights=[6e307, 1.2e308])
    assert huge == (slice(0, 2), slice(2, 6))


@pytest.mark.parametrize(
    ("total_shots", "world_size", "weights"),
    [
        (0, 4, None),
        (-3, 4, None),
        (4, 0, None),
        (4, -1, None),
        (True, 2, None),
        (4, False, None),
        (np.bool_(True), 2, None),
        (4, 2, [1.0]),
        (4, 2, [1.0, 2.0, 3.0]),
        (4, 2, [0.0, 0.0]),
        (4, 2, [0.0, 1.0]),
        (4, 2, [-1.0, 2.0]),
        (4, 2, [float("nan"), 1.0]),
        (4, 2, [float("inf"), 1.0]),
        (4, 2, [True, 1.0]),
        (4, 2, "ab"),
    ],
)
def test_partition_shots_invalid(total_shots, world_size, weights):
    with pytest.raises(ValueError):
        partition_shots(total_shots, world_size, weights=weights)


def test_plan_distributed_checkpoint_elastic3d_scaling():
    gib = 1024**3
    budget = 64 * gib
    # Elastic3D-scale padded grid: 116 x 116 x 120 in FP32 (~6.16 MiB per field/shot).
    shot_state_bytes = 116 * 116 * 120 * 4
    model_bytes = 9 * shot_state_bytes

    def plan_for_shots(num_shots, budget_bytes, interval):
        state = num_shots * shot_state_bytes
        return plan_checkpoint(
            steps=100,
            state_bytes=state,
            checkpoint_fields=9,
            history_fields=9,
            replay_fields=9,
            fixed_bytes=model_bytes + 12 * state,
            interval=interval,
            budget_bytes=budget_bytes,
        )

    auto_plans = {
        p: plan_distributed_checkpoint(
            32,
            plan_for_shots,
            world_size=p,
            budgets=[budget] * p,
        )
        for p in (1, 2, 4, 8)
    }
    assert isinstance(auto_plans[1], DistributedCheckpointPlan)
    assert isinstance(auto_plans[1].shards[0], ShotShardPlan)

    # Full-history memory drops below 64 GiB at P=4, promoting interval from >0 to 0.
    assert auto_plans[1].shards[0].plan.interval > 0
    assert auto_plans[2].shards[0].plan.interval > 0
    assert auto_plans[2].max_peak_bytes < auto_plans[1].max_peak_bytes
    assert auto_plans[4].shards[0].plan.interval == 0
    assert auto_plans[4].shards[0].plan.mode == "full"
    assert auto_plans[4].max_peak_bytes <= budget
    assert auto_plans[8].shards[0].plan.interval == 0
    assert auto_plans[8].max_peak_bytes < auto_plans[4].max_peak_bytes

    # Without a budget trigger, min-peak checkpoint max_peak_bytes shrinks monotonically.
    min_peaks = [
        plan_distributed_checkpoint(32, plan_for_shots, world_size=p).max_peak_bytes
        for p in (1, 2, 4, 8)
    ]
    assert min_peaks[0] > min_peaks[1] > min_peaks[2] > min_peaks[3]

    # Single-card tight budget raises MemoryError.
    with pytest.raises(MemoryError):
        plan_distributed_checkpoint(
            32,
            plan_for_shots,
            world_size=1,
            budgets=[16 * gib],
        )


def test_plan_distributed_checkpoint_indivisible_sparse_and_validation():
    seen = []

    def planner(num_shots, budget_bytes, interval):
        seen.append((num_shots, budget_bytes, interval))
        return plan_checkpoint(
            steps=20,
            state_bytes=num_shots * 1024,
            checkpoint_fields=6,
            history_fields=1,
            replay_fields=11,
            budget_bytes=budget_bytes,
            interval=interval,
        )

    indiv = plan_distributed_checkpoint(10, planner, devices=[3, 1, 2, 0])
    assert indiv.active_ranks == 4
    assert [s.device for s in indiv.shards] == [3, 1, 2, 0]
    assert [s.num_shots for s in indiv.shards] == [3, 3, 2, 2]
    assert indiv.max_peak_bytes == max(s.plan.estimated_peak_bytes for s in indiv.shards)
    assert indiv.aggregate_peak_bytes == sum(
        s.plan.estimated_peak_bytes for s in indiv.shards
    )

    seen.clear()
    sparse = plan_distributed_checkpoint(2, planner, world_size=5, interval=0)
    assert sparse.active_ranks == 2
    assert sparse.world_size == 5
    assert len(seen) == 2
    assert [s.active for s in sparse.shards] == [True, True, False, False, False]
    assert [s.shot_slice for s in sparse.shards[2:]] == [
        slice(2, 2),
        slice(2, 2),
        slice(2, 2),
    ]
    assert all(s.plan is None for s in sparse.shards[2:])

    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner)
    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner, devices=[])
    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner, devices=[0, 0])
    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner, devices=[0, 1], world_size=3)
    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner, world_size=2, budgets=[1024])
    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner, world_size=2, budgets=1024)
    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner, world_size=2, budgets=[True, None])
    with pytest.raises(ValueError):
        plan_distributed_checkpoint(4, planner, world_size=2, interval=True)
    with pytest.raises(TypeError):
        plan_distributed_checkpoint(4, "not_callable", world_size=2)


@pytest.mark.parametrize(
    "solver_name",
    ["scalar2d", "scalar3d", "maxwell2d", "maxwell3d", "elastic2d", "elastic3d"],
)
@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_run_multi_device_threads_all_solvers(solver_name, world_size):
    fake = _make_fake_solver(solver_name)
    args, kw, grad_cls, model_fields = _make_solver_inputs(
        solver_name, shots=8, seed=11
    )
    ref_res = fake(*args, **kw)
    grad_rec = (
        np.random.default_rng(29)
        .normal(size=ref_res.receivers.shape)
        .astype(np.float32)
    )
    ref_grad = ref_res.backward(grad_rec)

    devices = list(range(world_size))
    with run_multi_device(fake, *args, devices=devices, reduce="host", **kw) as dist_res:
        assert isinstance(dist_res, DistributedResult)
        assert dist_res.backend == "threads"
        assert dist_res.reduce_mode == ("none" if world_size == 1 else "host")
        assert dist_res.rank == 0
        assert dist_res.world_size == world_size
        assert dist_res.devices == tuple(devices)
        assert dist_res.active_ranks == world_size
        assert dist_res.requires_grad is True
        np.testing.assert_allclose(dist_res.receivers, ref_res.receivers, rtol=1e-6)
        assert set(dist_res.timings) == {
            "forward_s",
            "backward_s",
            "reduce_s",
            "shard_forward_s",
            "shard_backward_s",
        }
        assert len(dist_res.timings["shard_forward_s"]) == world_size
        assert len(dist_res.shard_results) == world_size
        assert all(b > 0 for b in dist_res.shard_peak_bytes)

        dist_grad = dist_res.backward(grad_rec)
        assert isinstance(dist_grad, grad_cls)
        for field_name in model_fields:
            actual = getattr(dist_grad, field_name)
            expected = getattr(ref_grad, field_name)
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(
            dist_grad.source_amplitudes, ref_grad.source_amplitudes, rtol=1e-6
        )
        assert len(dist_res.timings["shard_backward_s"]) == world_size


def test_run_multi_device_positional_elastic_and_initial_state():
    recorded = []
    fake_e2 = _make_fake_solver("elastic2d", recorded_calls=recorded)
    args, kw, grad_cls, _ = _make_solver_inputs("elastic2d", shots=5, seed=3)
    pos_args = (
        *args,
        kw["source_amplitudes"],
        kw["source_locations"],
        kw["receiver_locations"],
    )
    with run_multi_device(
        fake_e2, *pos_args, devices=[0, 2], reduce="host", requires_grad=True
    ) as res:
        assert [c["shots"] for c in sorted(recorded, key=lambda x: x["device"])] == [
            3,
            2,
        ]
        grad = res.backward(np.ones_like(res.receivers))
        assert isinstance(grad, grad_cls)

    # Scalar initial_state handles unbatched, broadcast (1, ...), and per-shot arrays.
    s_calls = []
    fake_s2 = _make_fake_solver("scalar2d", recorded_calls=s_calls)
    s_args, s_kw, _, _ = _make_solver_inputs("scalar2d", shots=5, seed=4)
    rng = np.random.default_rng(100)
    u_per_shot = rng.normal(size=(5, 10, 11)).astype(np.float32)
    u_shared = rng.normal(size=(10, 11)).astype(np.float32)
    u_broadcast = rng.normal(size=(1, 10, 11)).astype(np.float32)
    s_kw["initial_state"] = {
        "u": u_per_shot,
        "u_prev": u_shared,
        "psi_y": u_broadcast,
    }
    ref = fake_s2(*s_args, **s_kw)
    with run_multi_device(
        fake_s2, *s_args, devices=[0, 1, 2], reduce="host", **s_kw
    ) as res:
        np.testing.assert_allclose(res.receivers, ref.receivers, rtol=1e-6)
        by_dev = {c["device"]: c["initial_state"] for c in s_calls}
        assert by_dev[0]["u"].shape == (2, 10, 11)
        assert by_dev[1]["u"].shape == (2, 10, 11)
        assert by_dev[2]["u"].shape == (1, 10, 11)
        assert by_dev[0]["u_prev"].shape == (10, 11)
        assert by_dev[2]["psi_y"].shape == (1, 10, 11)


def test_threads_deterministic_reduction_under_jitter():
    args, kw, _, _ = _make_solver_inputs("scalar2d", shots=7, seed=42)
    grad_rec = np.random.default_rng(77).normal(size=(7, 3, 5)).astype(np.float32)

    fast_low = _make_fake_solver(
        "scalar2d", delay_by_device={0: 0.0, 1: 0.01, 2: 0.02, 3: 0.03}
    )
    fast_high = _make_fake_solver(
        "scalar2d", delay_by_device={0: 0.03, 1: 0.02, 2: 0.01, 3: 0.0}
    )
    with run_multi_device(
        fast_low, *args, devices=[0, 1, 2, 3], reduce="host", **kw
    ) as r1:
        g1 = r1.backward(grad_rec)
    with run_multi_device(
        fast_high, *args, devices=[0, 1, 2, 3], reduce="host", **kw
    ) as r2:
        g2 = r2.backward(grad_rec)
    np.testing.assert_array_equal(g1.velocity, g2.velocity)
    np.testing.assert_array_equal(g1.source_amplitudes, g2.source_amplitudes)


def test_threads_sparse_shots_less_than_devices():
    recorded = []
    fake = _make_fake_solver("maxwell3d", recorded_calls=recorded)
    args, kw, grad_cls, _ = _make_solver_inputs("maxwell3d", shots=2, seed=8)
    ref = fake(*args, **kw)
    recorded.clear()
    grad_rec = np.ones_like(ref.receivers)
    ref_grad = ref.backward(grad_rec)

    with run_multi_device(
        fake, *args, devices=[0, 1, 2, 3, 4], reduce="host", **kw
    ) as res:
        assert res.active_ranks == 2
        assert res.world_size == 5
        assert len(recorded) == 2
        assert res.shard_results[2:] == (None, None, None)
        assert res.shard_peak_bytes[2:] == (0, 0, 0)
        np.testing.assert_allclose(res.receivers, ref.receivers, rtol=1e-6)
        grad = res.backward(grad_rec)
        assert isinstance(grad, grad_cls)
        np.testing.assert_allclose(grad.epsilon_r, ref_grad.epsilon_r, rtol=1e-5)
        np.testing.assert_allclose(grad.sigma, ref_grad.sigma, rtol=1e-5)
        np.testing.assert_allclose(
            grad.source_amplitudes, ref_grad.source_amplitudes, rtol=1e-6
        )


def test_threads_cleanup_on_partial_failure_and_close_guards():
    closed = []
    fake = _make_fake_solver(
        "scalar3d",
        delay_by_device={0: 0.0, 1: 0.02, 2: 0.0},
        fail_on_device=1,
        close_log=closed,
    )
    args, kw, _, _ = _make_solver_inputs("scalar3d", shots=6, seed=9)
    with pytest.raises(RuntimeError, match="synthetic forward failure on device 1"):
        run_multi_device(fake, *args, devices=[0, 1, 2], reduce="host", **kw)
    assert sorted(closed) == [0, 2]

    # close() is idempotent and closes all siblings even if one close() raises.
    closed_all = []
    fake_close_err = _make_fake_solver(
        "scalar2d", close_log=closed_all, close_error_device=0
    )
    args2, kw2, _, _ = _make_solver_inputs("scalar2d", shots=4, seed=10)
    res = run_multi_device(fake_close_err, *args2, devices=[0, 1], reduce="host", **kw2)
    with pytest.raises(RuntimeError, match="close boom on device 0"):
        res.close()
    assert sorted(closed_all) == [0, 1]
    # Second close is a no-op.
    res.close()
    assert len(closed_all) == 2
    with pytest.raises(RuntimeError, match="closed"):
        res.backward(np.zeros_like(res.receivers))

    # backward() rejected when requires_grad=False.
    kw2_nograd = dict(kw2, requires_grad=False)
    fake_ok = _make_fake_solver("scalar2d")
    with run_multi_device(fake_ok, *args2, devices=[0, 1], **kw2_nograd) as res_ng:
        with pytest.raises(RuntimeError, match="requires_grad"):
            res_ng.backward(np.zeros_like(res_ng.receivers))


def test_validation_duplicates_callbacks_and_budgets(monkeypatch):
    recorded = []
    fake_s2 = _make_fake_solver("scalar2d", recorded_calls=recorded)
    args, kw, _, _ = _make_solver_inputs("scalar2d", shots=4, seed=12)

    with pytest.raises(ValueError, match="duplicate"):
        run_multi_device(fake_s2, *args, devices=[0, 1, 0], **kw)
    with pytest.raises(ValueError, match="empty"):
        run_multi_device(fake_s2, *args, devices=[], **kw)
    with pytest.raises(ValueError, match="forward_callback"):
        run_multi_device(
            fake_s2, *args, devices=[0, 1], forward_callback=lambda st: None, **kw
        )
    with pytest.raises(ValueError, match="backend"):
        run_multi_device(fake_s2, *args, devices=[0, 1], backend="invalid", **kw)
    with pytest.raises(ValueError, match="reduce"):
        run_multi_device(fake_s2, *args, devices=[0, 1], reduce="invalid", **kw)

    # Scalar and per-rank budget forwarding + default runtime.device_count().
    monkeypatch.setattr(runtime_mod, "device_count", lambda: 2)
    with run_multi_device(
        fake_s2, *args, reduce="host", per_device_budget_bytes=10_000, **kw
    ):
        pass
    assert sorted(c["memory_budget_bytes"] for c in recorded) == [10_000, 10_000]

    recorded.clear()
    monkeypatch.setattr(runtime_mod, "device_free_memory", lambda dev: 1000 * (dev + 1))
    with run_multi_device(
        fake_s2, *args, devices=[0, 1], reduce="host", auto_device_budget=True, **kw
    ):
        pass
    by_dev = {c["device"]: c["memory_budget_bytes"] for c in recorded}
    assert by_dev == {0: 800, 1: 1600}

    # Maxwell solver does not declare memory_budget_bytes.
    fake_m2 = _make_fake_solver("maxwell2d")
    m_args, m_kw, _, _ = _make_solver_inputs("maxwell2d", shots=4, seed=13)
    with pytest.raises(ValueError, match="memory_budget_bytes"):
        run_multi_device(
            fake_m2, *m_args, devices=[0, 1], per_device_budget_bytes=10_000, **m_kw
        )


@pytest.mark.parametrize("solver_name", ["scalar3d", "maxwell3d", "elastic3d"])
@pytest.mark.parametrize("total_shots", [6, 2])
def test_run_multi_device_rank_mode_spmd(solver_name, total_shots):
    world_size = 4
    fake = _make_fake_solver(solver_name)
    args, kw, grad_cls, model_fields = _make_solver_inputs(
        solver_name, shots=total_shots, seed=21
    )
    ref_res = fake(*args, **kw)
    full_grad_rec = (
        np.random.default_rng(33)
        .normal(size=ref_res.receivers.shape)
        .astype(np.float32)
    )
    ref_grad = ref_res.backward(full_grad_rec)
    comm = _BarrierCommunicator(world_size)
    slices = partition_shots(total_shots, world_size)

    def run_rank(rank):
        with run_multi_device(
            fake,
            *args,
            backend="rank",
            communicator=comm,
            rank=rank,
            world_size=world_size,
            **kw,
        ) as res:
            assert res.backend == "rank"
            assert res.rank == rank
            assert res.world_size == world_size
            assert res.devices == (rank,)
            assert res.active_ranks == min(total_shots, world_size)
            local_slice = slices[rank]
            local_rec_grad = full_grad_rec[local_slice]
            assert res.receivers.shape == local_rec_grad.shape
            grad = res.backward(local_rec_grad)
            return res.receivers.copy(), grad

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        outcomes = list(pool.map(run_rank, range(world_size)))

    full_receivers = np.concatenate([rec for rec, _ in outcomes], axis=0)
    np.testing.assert_allclose(full_receivers, ref_res.receivers, rtol=1e-6)

    for rank, (_, grad) in enumerate(outcomes):
        assert isinstance(grad, grad_cls)
        for field_name in model_fields:
            actual = getattr(grad, field_name)
            expected = getattr(ref_grad, field_name)
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
            # Every rank receives the exact same reduced array.
            np.testing.assert_array_equal(actual, getattr(outcomes[0][1], field_name))
        np.testing.assert_allclose(
            grad.source_amplitudes,
            ref_grad.source_amplitudes[slices[rank]],
            rtol=1e-6,
        )

    assert comm.call_count == world_size * len(model_fields)


def test_rank_mode_device_override_and_none_gradient_fields():
    recorded = []
    fake = _make_fake_solver("scalar2d", recorded_calls=recorded)
    args, kw, _, _ = _make_solver_inputs("scalar2d", shots=4, seed=5)
    class _NoopComm:
        def all_reduce_sum(self, array):
            return array

    with run_multi_device(
        fake,
        *args,
        backend="rank",
        rank=2,
        world_size=4,
        devices=[7],
        communicator=_NoopComm(),
        **kw,
    ) as res:
        assert res.devices == (7,)
        assert res.reduce_mode == "hccl"
    with run_multi_device(
        fake,
        *args,
        backend="rank",
        rank=3,
        world_size=4,
        device=5,
        communicator=_NoopComm(),
        **kw,
    ) as res:
        assert res.devices == (5,)
    assert [c["device"] for c in recorded] == [7, 5]

    @dataclass
    class _OptionalGrad:
        weight: np.ndarray | None
        bias: np.ndarray | None
        source_amplitudes: np.ndarray | None

    class _ScaleComm:
        def all_reduce_sum(self, array):
            return array * 3.0

    sample = _OptionalGrad(
        weight=np.array([1.0, 2.0], dtype=np.float32),
        bias=None,
        source_amplitudes=np.array([[[4.0]]], dtype=np.float32),
    )
    reduced = reduce_gradient_tree(sample, _ScaleComm())
    np.testing.assert_array_equal(reduced.weight, np.array([3.0, 6.0], dtype=np.float32))
    assert reduced.bias is None
    np.testing.assert_array_equal(reduced.source_amplitudes, sample.source_amplitudes)
    assert reduce_gradient_tree(None, _ScaleComm()) is None

    # Threads mode handles None gradient fields cleanly.
    def fake_opt(velocity, *, source_amplitudes, device=0, requires_grad=False):
        q = np.asarray(source_amplitudes)
        rec = np.zeros((q.shape[0], 1, q.shape[-1]), dtype=np.float32)

        def bwd(g):
            return _OptionalGrad(
                weight=np.full_like(velocity, float(q.shape[0])),
                bias=None,
                source_amplitudes=None,
            )

        return _FakeResult(rec, bwd, device=device, device_bytes=64, requires_grad=requires_grad)

    vel = np.ones((2, 2), dtype=np.float32)
    q_arr = np.ones((4, 1, 3), dtype=np.float32)
    with run_multi_device(
        fake_opt,
        vel,
        source_amplitudes=q_arr,
        devices=[0, 1],
        reduce="host",
        requires_grad=True,
    ) as res_opt:
        g_opt = res_opt.backward(np.zeros_like(res_opt.receivers))
        np.testing.assert_array_equal(g_opt.weight, np.full_like(vel, 4.0))
        assert g_opt.bias is None
        assert g_opt.source_amplitudes is None

    # Rank-mode validation errors.
    with pytest.raises(ValueError, match="rank and world_size"):
        run_multi_device(fake, *args, backend="rank", rank=0, **kw)
    with pytest.raises(ValueError, match="0 <= rank < world_size"):
        run_multi_device(fake, *args, backend="rank", rank=4, world_size=4, **kw)
    with pytest.raises(ValueError, match="exactly one device"):
        run_multi_device(
            fake, *args, backend="rank", rank=0, world_size=2, devices=[0, 1], **kw
        )
    with pytest.raises(ValueError, match="communicator"):
        run_multi_device(fake, *args, devices=[0, 1], communicator=_ScaleComm(), **kw)
    with pytest.raises(ValueError, match="requires a communicator"):
        run_multi_device(fake, *args, backend="rank", rank=0, world_size=2, **kw)
    with pytest.raises(ValueError, match="communicators"):
        run_multi_device(
            fake, *args, backend="rank", rank=0, world_size=2, communicators=[_ScaleComm()], **kw
        )
    with pytest.raises(ValueError, match="communicator is only supported when reduce='hccl'"):
        run_multi_device(
            fake,
            *args,
            backend="rank",
            rank=0,
            world_size=2,
            reduce="host",
            communicator=_ScaleComm(),
            **kw,
        )
    # Single-rank SPMD bypasses collective reduction completely.
    with run_multi_device(fake, *args, backend="rank", rank=0, world_size=1, **kw) as single_rank:
        assert single_rank.reduce_mode == "none"
        single_rank.backward(np.zeros_like(single_rank.receivers))


def test_run_multi_device_single_active_bypasses_hccl(monkeypatch):
    def forbid_hccl(devices):
        raise AssertionError(f"get_hccl_group must not be called, got {devices}")

    monkeypatch.setattr(runtime_mod, "get_hccl_group", forbid_hccl)
    fake = _make_fake_solver("scalar2d")

    args4, kw4, _, _ = _make_solver_inputs("scalar2d", shots=4, seed=15)
    with run_multi_device(fake, *args4, devices=[0], **kw4) as res:
        assert res.active_ranks == 1
        assert res.reduce_mode == "none"
        grad = res.backward(np.ones_like(res.receivers))
        assert grad.source_amplitudes.shape[0] == 4

    args1, kw1, _, _ = _make_solver_inputs("scalar2d", shots=1, seed=16)
    with run_multi_device(fake, *args1, devices=(0, 1, 2, 3), **kw1) as res_sparse:
        assert res_sparse.world_size == 4
        assert res_sparse.active_ranks == 1
        assert res_sparse.reduce_mode == "none"
        grad_sparse = res_sparse.backward(np.ones_like(res_sparse.receivers))
        assert grad_sparse.source_amplitudes.shape[0] == 1


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("via_cache", [False, True])
def test_run_multi_device_threads_hccl_default(monkeypatch, world_size, via_cache):
    fake = _make_fake_solver("elastic2d")
    args, kw, grad_cls, model_fields = _make_solver_inputs("elastic2d", shots=8, seed=19)
    ref_res = fake(*args, **kw)
    grad_rec = (
        np.random.default_rng(41)
        .normal(size=ref_res.receivers.shape)
        .astype(np.float32)
    )
    ref_grad = ref_res.backward(grad_rec)
    devices = tuple(range(world_size))
    group = _make_barrier_group(devices)
    requested = []

    if via_cache:
        def fake_get_group(devs):
            requested.append(tuple(devs))
            return group

        monkeypatch.setattr(runtime_mod, "get_hccl_group", fake_get_group)
        extra = {}
    else:
        monkeypatch.setattr(
            runtime_mod,
            "get_hccl_group",
            lambda devs: (_ for _ in ()).throw(AssertionError(f"unexpected call: {devs}")),
        )
        extra = {"communicators": group}

    with run_multi_device(fake, *args, devices=devices, **extra, **kw) as dist_res:
        assert dist_res.reduce_mode == "hccl"
        dist_grad = dist_res.backward(grad_rec)
        assert isinstance(dist_grad, grad_cls)
        for field_name in model_fields:
            np.testing.assert_allclose(
                getattr(dist_grad, field_name),
                getattr(ref_grad, field_name),
                rtol=1e-5,
                atol=1e-6,
            )
        np.testing.assert_allclose(
            dist_grad.source_amplitudes, ref_grad.source_amplitudes, rtol=1e-6
        )
        assert dist_res.timings["reduce_s"] >= 0.0
        assert len(dist_res.timings["shard_backward_s"]) == world_size

    assert requested == ([devices] if via_cache else [])
    for comm in group:
        assert len(comm.calls) == len(model_fields)
    thread_ids = {comm.calls[0][2] for comm in group}
    assert len(thread_ids) == world_size


def test_run_multi_device_threads_hccl_no_silent_fallback(monkeypatch):
    fake = _make_fake_solver("scalar2d")
    args, kw, _, _ = _make_solver_inputs("scalar2d", shots=4, seed=23)

    def fail_group(devices):
        raise RuntimeError(f"HCCL init failed for {devices}")

    monkeypatch.setattr(runtime_mod, "get_hccl_group", fail_group)
    with pytest.raises(RuntimeError, match="HCCL init failed"):
        run_multi_device(fake, *args, devices=(0, 1), **kw)

    class _FailingComm:
        def all_reduce_sum(self, array):
            raise RuntimeError("HCCL collective failure")

    with run_multi_device(
        fake,
        *args,
        devices=(0, 1),
        communicators=(_FailingComm(), _FailingComm()),
        **kw,
    ) as res:
        with pytest.raises(RuntimeError, match="HCCL collective failure"):
            res.backward(np.ones_like(res.receivers))

    with pytest.raises(ValueError, match="does not match active device count"):
        run_multi_device(
            fake, *args, devices=(0, 1), communicators=(_FailingComm(),), **kw
        )
    with pytest.raises(ValueError, match="communicators is only supported when reduce='hccl'"):
        run_multi_device(
            fake,
            *args,
            devices=(0, 1),
            reduce="host",
            communicators=(_FailingComm(), _FailingComm()),
            **kw,
        )


def test_run_multi_device_sparse_hccl_active_devices_only(monkeypatch):
    fake = _make_fake_solver("maxwell2d")
    args, kw, grad_cls, model_fields = _make_solver_inputs("maxwell2d", shots=2, seed=27)
    ref_res = fake(*args, **kw)
    grad_rec = np.ones_like(ref_res.receivers)
    ref_grad = ref_res.backward(grad_rec)
    requested = []
    groups = []

    def fake_get_group(devices):
        requested.append(tuple(devices))
        grp = _make_barrier_group(devices)
        groups.append(grp)
        return grp

    monkeypatch.setattr(runtime_mod, "get_hccl_group", fake_get_group)
    with run_multi_device(fake, *args, devices=(0, 1, 2, 3), **kw) as res:
        assert res.active_ranks == 2
        assert res.reduce_mode == "hccl"
        grad = res.backward(grad_rec)
        assert isinstance(grad, grad_cls)
        for field_name in model_fields:
            np.testing.assert_allclose(
                getattr(grad, field_name), getattr(ref_grad, field_name), rtol=1e-5
            )
        np.testing.assert_allclose(
            grad.source_amplitudes, ref_grad.source_amplitudes, rtol=1e-6
        )

    assert requested == [(0, 1)]
    assert len(groups[0]) == 2
    assert all(len(comm.calls) == len(model_fields) for comm in groups[0])


def test_threads_hccl_backward_error_mismatch_and_mapping_order():
    @dataclass
    class _NestedGrad:
        terms: dict[str, np.ndarray] | None
        unused: np.ndarray | None
        source_amplitudes: np.ndarray | None

    def make_solver(*, fail_dev=None, bad_shape_dev=None):
        def solver(velocity, *, source_amplitudes, device=0, requires_grad=False):
            q = np.asarray(source_amplitudes)
            rec = np.zeros((q.shape[0], 1, q.shape[-1]), dtype=np.float32)

            def bwd(_g):
                if fail_dev is not None and device == fail_dev:
                    raise RuntimeError(f"backward boom on {device}")
                shape = (3, 3) if bad_shape_dev == device else velocity.shape
                a = np.full(shape, float(device + 1), dtype=np.float32)
                b = np.full(velocity.shape, float(10 * (device + 1)), dtype=np.float32)
                terms = {"b": b, "a": a} if device % 2 == 0 else {"a": a, "b": b}
                return _NestedGrad(terms=terms, unused=None, source_amplitudes=None)

            return _FakeResult(
                rec, bwd, device=device, device_bytes=64, requires_grad=requires_grad
            )

        return solver

    vel = np.ones((2, 2), dtype=np.float32)
    q_arr = np.ones((6, 1, 2), dtype=np.float32)

    group_ok = _make_barrier_group((0, 1))
    with run_multi_device(
        make_solver(),
        vel,
        source_amplitudes=q_arr[:4],
        devices=(0, 1),
        communicators=group_ok,
        requires_grad=True,
    ) as res_ok:
        grad = res_ok.backward(np.zeros_like(res_ok.receivers))
        np.testing.assert_array_equal(grad.terms["a"], np.full((2, 2), 3.0, dtype=np.float32))
        np.testing.assert_array_equal(grad.terms["b"], np.full((2, 2), 30.0, dtype=np.float32))
        assert grad.unused is None

    group_fail = _make_barrier_group((0, 1, 2))
    with run_multi_device(
        make_solver(fail_dev=1),
        vel,
        source_amplitudes=q_arr,
        devices=(0, 1, 2),
        communicators=group_fail,
        requires_grad=True,
    ) as res_fail:
        with pytest.raises(RuntimeError, match="backward boom on 1"):
            res_fail.backward(np.zeros_like(res_fail.receivers))
    assert group_fail[0].shared.call_count == 0

    group_mismatch = _make_barrier_group((0, 1, 2))
    with run_multi_device(
        make_solver(bad_shape_dev=2),
        vel,
        source_amplitudes=q_arr,
        devices=(0, 1, 2),
        communicators=group_mismatch,
        requires_grad=True,
    ) as res_mismatch:
        with pytest.raises(ValueError, match="shape"):
            res_mismatch.backward(np.zeros_like(res_mismatch.receivers))
    assert group_mismatch[0].shared.call_count == 0


def test_runtime_hccl_group_cache_and_stale_so(monkeypatch):
    import types

    assert not hasattr(runtime_mod, "hccl_available")

    init_calls = []
    destroyed = []
    next_handle = [100]
    lock = threading.Lock()

    def aw_device_count(count_ptr, _err, _cap):
        count_ptr._obj.value = 4
        return 0

    def aw_hccl_comm_init_all(dev_arr, n_ranks, comm_arr, _err, _cap):
        devs = tuple(int(dev_arr[i]) for i in range(n_ranks))
        with lock:
            init_calls.append(devs)
            for i in range(n_ranks):
                next_handle[0] += 1
                comm_arr[i] = next_handle[0]
        return 0

    def aw_hccl_comm_destroy(handle, device, _err, _cap):
        raw = handle.value if hasattr(handle, "value") else handle
        with lock:
            destroyed.append((int(raw), int(device)))
        return 0

    fake_lib = types.SimpleNamespace(
        aw_device_count=aw_device_count,
        aw_hccl_comm_init_all=aw_hccl_comm_init_all,
        aw_hccl_comm_destroy=aw_hccl_comm_destroy,
    )

    runtime_mod.clear_hccl_group_cache()
    monkeypatch.setattr(runtime_mod, "_library", lambda: fake_lib)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: runtime_mod.get_hccl_group((2, 0)), range(4)))
        assert len(init_calls) == 1
        assert init_calls[0] == (2, 0)
        assert all(grp is results[0] for grp in results[1:])
        assert tuple(c.device for c in results[0]) == (2, 0)
        assert tuple(c.rank for c in results[0]) == (0, 1)
        assert all(c._close_on_del is False for c in results[0])

        # Distinct ordering forms a distinct rank group.
        rev = runtime_mod.get_hccl_group((0, 2))
        assert rev is not results[0]
        assert len(init_calls) == 2

        with pytest.raises(TypeError, match="real floating dtype"):
            results[0][0].all_reduce_sum(np.array([1, 2], dtype=np.int32))
        with pytest.raises(TypeError, match="real floating dtype"):
            results[0][0].all_reduce_sum(np.array([1 + 2j], dtype=np.complex64))
    finally:
        runtime_mod.clear_hccl_group_cache()

    assert len(destroyed) == 4

    stale = types.SimpleNamespace(aw_device_count=aw_device_count)
    monkeypatch.setattr(runtime_mod, "_library", lambda: stale)
    assert runtime_mod.device_count() == 4
    with pytest.raises(RuntimeError, match="build_ascendc.sh"):
        runtime_mod.HcclCommunicator.init_all((0, 1))


def test_runtime_get_hccl_group_stale_race_recheck_loop(monkeypatch):
    """Stale cache entries replaced mid-close are closed and never leaked."""
    import types

    created_handles = []
    destroyed_handles = []
    next_handle = [500]
    injected_second_stale = [False]

    def aw_hccl_comm_init_all(_dev_arr, n_ranks, comm_arr, _err, _cap):
        for i in range(n_ranks):
            next_handle[0] += 1
            comm_arr[i] = next_handle[0]
            created_handles.append(next_handle[0])
        return 0

    def aw_hccl_comm_destroy(handle, _device, _err, _cap):
        raw = int(handle.value if hasattr(handle, "value") else handle)
        destroyed_handles.append(raw)
        return 0

    fake_lib = types.SimpleNamespace(
        aw_hccl_comm_init_all=aw_hccl_comm_init_all,
        aw_hccl_comm_destroy=aw_hccl_comm_destroy,
    )

    real_close = runtime_mod._close_communicators

    def racing_close(comms):
        res = real_close(comms)
        if not injected_second_stale[0]:
            injected_second_stale[0] = True
            # Simulate another thread inserting a group that becomes closed
            # before the current caller reacquires _HCCL_GROUP_LOCK.
            raced = runtime_mod.HcclCommunicator.init_all((0, 1))
            raced[0].close()
            with runtime_mod._HCCL_GROUP_LOCK:
                runtime_mod._HCCL_GROUP_CACHE[(0, 1)] = raced
        return res

    runtime_mod.clear_hccl_group_cache()
    monkeypatch.setattr(runtime_mod, "_library", lambda: fake_lib)
    monkeypatch.setattr(runtime_mod, "_close_communicators", racing_close)
    try:
        grp1 = runtime_mod.get_hccl_group((0, 1))
        grp1[0].close()
        grp3 = runtime_mod.get_hccl_group((0, 1))
        assert grp3 is not grp1
        assert not any(c.closed for c in grp3)
        # grp1 (2 handles) + raced grp2 (2 handles) must all be destroyed.
        assert len(destroyed_handles) == 4
    finally:
        runtime_mod.clear_hccl_group_cache()

    assert set(destroyed_handles) == set(created_handles)
    assert len(destroyed_handles) == 6
