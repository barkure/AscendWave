"""CPU tests for MultiNPUShotPool, NUMA topology parsing, and LocalCommGroup."""

from __future__ import annotations

import queue
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import ascendwave
from ascendwave import shot_pool as shot_pool_mod
from ascendwave.common import runtime as _runtime
from ascendwave.common.checkpoint import partition_shots
from ascendwave.distributed import Communicator as DistCommunicator
from ascendwave.local_comm import Communicator as LocalCommunicatorProtocol
from ascendwave.local_comm import HaloCommunicator, LocalCommGroup, LocalCommunicator
from ascendwave.shot_pool import (
    MultiNPUShotPool,
    ShotParallelResult,
    _parse_npu_numa_topo,
    detect_npu_numa_cpus,
)
from tests.reference.elastic_cpu.elastic3d import elastic3d_cpu
from tests.reference.maxwell_cpu.maxwell2d import maxwell2d_cpu


def elastic3d_cpu_worker(*args, device: int = 0, **kwargs):
    """Top-level picklable adapter for spawned MultiNPUShotPool CPU tests."""
    del device
    return elastic3d_cpu(*args, **kwargs)


def _elastic3d_fixture(shots: int = 4, nt: int = 8):
    shape = (8, 9, 10)
    rng = np.random.default_rng(101)
    vp = (2200.0 + 300.0 * rng.random(shape)).astype(np.float64)
    vs = (1200.0 + 200.0 * rng.random(shape)).astype(np.float64)
    rho = (2000.0 + 200.0 * rng.random(shape)).astype(np.float64)
    mu = rho * vs * vs
    lamb = rho * (vp * vp - 2.0 * vs * vs)
    b = 1.0 / rho
    dt = 0.001
    t = np.arange(nt, dtype=np.float64) * dt
    arg = (np.pi * 15.0 * (t - 0.004)) ** 2
    wav = (1.0 - 2.0 * arg) * np.exp(-arg)
    src_amp = np.stack([wav * (1.0 + 0.1 * s) for s in range(shots)], axis=0)[:, None, :]
    sx = np.linspace(2, shape[2] - 3, shots, dtype=np.int64)
    src_loc = np.stack([np.full(shots, 2), np.full(shots, 4), sx], axis=1)[:, None, :]
    rx = np.linspace(2, shape[2] - 3, 4, dtype=np.int64)
    rec_loc = np.broadcast_to(
        np.stack([np.full(4, 3), np.full(4, 4), rx], axis=1)[None, :, :], (shots, 4, 3)
    ).copy()
    w = rng.normal(size=(shots, 4, nt))
    kw = {
        "grid_spacing": (10.0, 10.0, 10.0),
        "dt": dt,
        "source_amplitudes": src_amp,
        "source_locations": src_loc,
        "receiver_locations": rec_loc,
        "pml_width": 3,
        "requires_grad": True,
        "dtype": np.float64,
    }
    return (lamb, mu, b), kw, w


def _make_threaded_shot_pool(devices: list[int], backend: str) -> MultiNPUShotPool:
    pool = MultiNPUShotPool.__new__(MultiNPUShotPool)
    pool.devices = list(devices)
    pool.world_size = len(devices)
    pool.backend = backend
    pool._cmd_qs = []
    pool._res_q = queue.Queue()
    pool._procs = []
    pool._hccl_initialized = set()
    pool._closed = False
    for rank, dev in enumerate(pool.devices):
        cmd_q: queue.Queue = queue.Queue()
        thread = threading.Thread(
            target=shot_pool_mod._worker_main,
            args=(rank, pool.world_size, dev, None, cmd_q, pool._res_q),
            daemon=True,
        )
        thread.start()
        pool._cmd_qs.append(cmd_q)
        pool._procs.append(thread)
    return pool


def test_partition_shots_reuses_checkpoint_single_source_of_truth() -> None:
    assert shot_pool_mod.partition_shots is partition_shots
    assert [s.stop - s.start for s in partition_shots(10, 4)] == [3, 3, 2, 2]
    assert [s.stop - s.start for s in partition_shots(8, 2)] == [4, 4]
    assert [s.stop - s.start for s in partition_shots(3, 4)] == [1, 1, 1, 0]


def test_local_comm_group_all_reduce_sum_and_protocol() -> None:
    assert LocalCommunicatorProtocol is HaloCommunicator
    assert ascendwave.Communicator is DistCommunicator
    group = LocalCommGroup(3)
    comms = group.make_communicators()
    assert isinstance(comms[0], DistCommunicator)
    assert isinstance(comms[0], HaloCommunicator)
    inputs = [np.array([1.0, 2.0]) * (r + 1) for r in range(3)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        outs = [
            fut.result()
            for fut in [pool.submit(comms[r].all_reduce_sum, inputs[r]) for r in range(3)]
        ]
    for out in outs:
        np.testing.assert_allclose(out, np.array([6.0, 12.0]))

    with pytest.raises(ValueError):
        LocalCommGroup(0)
    with pytest.raises(ValueError):
        LocalCommGroup(True)
    with pytest.raises(ValueError):
        LocalCommGroup(np.bool_(True))
    with pytest.raises(ValueError):
        LocalCommunicator(group, np.bool_(False))


def test_parse_npu_numa_topo_variants() -> None:
    a2_topo = """
            NPU0    NPU1    NPU2    NPU3    CPU Affinity
    NPU0    X       HCCS    HCCS    HCCS    0-3
    NPU1    HCCS    X       HCCS    HCCS    0-3
    NPU2    HCCS    HCCS    X       HCCS    4-7
    NPU3    HCCS    HCCS    HCCS    X       4-7

    Legend:
      X    = Self
    """
    assert _parse_npu_numa_topo(a2_topo) == [
        {0, 1, 2, 3},
        {0, 1, 2, 3},
        {4, 5, 6, 7},
        {4, 5, 6, 7},
    ]

    a3_a5_mixed = """
    Device  NPU0    NPU2    CPU Affinity    NUMA Node
    NPU 0   X       HCCS    N/A             0
    NPU 2   HCCS    X       0-1,8-9         1
    """
    assert _parse_npu_numa_topo(a3_a5_mixed) == [set(), set(), {0, 1, 8, 9}]

    no_affinity_col = """
            NPU0    NPU1
    NPU0    X       SYS
    NPU1    SYS     X
    """
    assert _parse_npu_numa_topo(no_affinity_col) == []

    malformed = "NPU0  X  HCCS  9-2\nNPU1  HCCS  X  bad\n"
    assert _parse_npu_numa_topo(malformed) == []


def test_detect_npu_numa_cpus_degrades_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(*_args, **_kwargs):
        raise FileNotFoundError("npu-smi not installed")

    monkeypatch.setattr(subprocess, "check_output", _missing)
    assert detect_npu_numa_cpus() == []


def test_shot_pool_validation() -> None:
    with pytest.raises(ValueError, match="devices must not be empty"):
        MultiNPUShotPool([], pin_numa=False)
    with pytest.raises(ValueError, match="duplicates"):
        MultiNPUShotPool([0, 0], pin_numa=False)
    with pytest.raises(ValueError, match="non-negative"):
        MultiNPUShotPool([-1], pin_numa=False)
    with pytest.raises(ValueError, match="non-negative"):
        MultiNPUShotPool([False], pin_numa=False)
    with pytest.raises(ValueError, match="backend must be one of"):
        MultiNPUShotPool([0], pin_numa=False, backend="gloo")


def test_shot_pool_single_device_bypasses_hccl_spawn() -> None:
    model, kw, w = _elastic3d_fixture(shots=2, nt=6)
    with elastic3d_cpu(*model, **kw) as ref:
        g_ref = ref.backward(w)
        rec_ref = ref.receivers

    # Default backend="hccl" must bypass HCCL completely when len(devices) == 1.
    with MultiNPUShotPool([0], pin_numa=False) as pool:
        res = pool.run(elastic3d_cpu_worker, model, kw, receiver_gradient=w)
    assert isinstance(res, ShotParallelResult)
    assert res.reduce_mode == "none"
    np.testing.assert_allclose(res.receivers, rec_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.lamb, g_ref.lamb, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.mu, g_ref.mu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.buoyancy, g_ref.buoyancy, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res.gradients.source_amplitudes, g_ref.source_amplitudes, rtol=1e-12, atol=1e-12
    )
    with pytest.raises(RuntimeError, match="closed"):
        pool.run(elastic3d_cpu_worker, model, kw)


@pytest.mark.parametrize("backend", ["shm", "host"])
def test_shot_pool_elastic3d_explicit_host_backends_spawn(backend: str) -> None:
    model, kw, w = _elastic3d_fixture(shots=5, nt=6)
    with elastic3d_cpu(*model, **kw) as ref:
        g_ref = ref.backward(w)
        rec_ref = ref.receivers

    with MultiNPUShotPool([0, 1], pin_numa=False, backend=backend) as pool:
        res = pool.run(elastic3d_cpu_worker, model, kw, receiver_gradient=w)
    assert res.reduce_mode == backend
    np.testing.assert_allclose(res.receivers, rec_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.lamb, g_ref.lamb, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.mu, g_ref.mu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.buoyancy, g_ref.buoyancy, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res.gradients.source_amplitudes, g_ref.source_amplitudes, rtol=1e-12, atol=1e-12
    )


def test_shot_pool_maxwell2d_matches_single_rank_spawn() -> None:
    shape = (14, 16)
    shots, nt = 4, 10
    rng = np.random.default_rng(7)
    eps = (4.0 + 2.0 * rng.random(shape)).astype(np.float64)
    sigma = (1e-3 + 2e-3 * rng.random(shape)).astype(np.float64)
    dx, dt = 0.05, 5e-11
    t = np.arange(nt, dtype=np.float64) * dt
    arg = (np.pi * 2e8 * (t - 3e-10)) ** 2
    wav = (1.0 - 2.0 * arg) * np.exp(-arg)
    src_amp = np.stack([wav * (1.0 + 0.2 * s) for s in range(shots)], axis=0)[:, None, :]
    sx = np.linspace(3, shape[1] - 4, shots, dtype=np.int64)
    src_loc = np.stack([np.full(shots, 3), sx], axis=1)[:, None, :]
    rx = np.linspace(3, shape[1] - 4, 4, dtype=np.int64)
    rec_loc = np.broadcast_to(
        np.stack([np.full(4, 5), rx], axis=1)[None, :, :], (shots, 4, 2)
    ).copy()
    w = rng.normal(size=(shots, 4, nt))
    kw = {
        "grid_spacing": (dx, dx),
        "dt": dt,
        "source_amplitudes": src_amp,
        "source_locations": src_loc,
        "receiver_locations": rec_loc,
        "pml_width": 4,
        "requires_grad": True,
    }
    with maxwell2d_cpu(eps, sigma, **kw) as ref:
        g_ref = ref.backward(w)
        rec_ref = ref.receivers

    with MultiNPUShotPool([0, 1], pin_numa=False, backend="shm") as pool:
        res = pool.run(maxwell2d_cpu, (eps, sigma), kw, receiver_gradient=w)
    assert res.reduce_mode == "shm"
    np.testing.assert_allclose(res.receivers, rec_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.epsilon_r, g_ref.epsilon_r, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.gradients.sigma, g_ref.sigma, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res.gradients.source_amplitudes, g_ref.source_amplitudes, rtol=1e-12, atol=1e-12
    )


def test_shot_pool_multi_device_default_hccl_no_silent_fallback() -> None:
    model, kw, w = _elastic3d_fixture(shots=2, nt=4)
    with MultiNPUShotPool([0, 1], pin_numa=False) as pool:
        if not _runtime.library_path().is_file():
            with pytest.raises(RuntimeError, match="HCCL get_root_info failed"):
                pool.run(elastic3d_cpu_worker, model, kw, receiver_gradient=w)


def test_shot_pool_hccl_protocol_active_subset_and_error_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls: list[tuple[int, int, int]] = []
    field_shapes: list[tuple[int, tuple[int, ...]]] = []
    closed: list[tuple[int, int]] = []
    groups: dict[int, list] = {}
    lock = threading.Lock()

    class _FakeHccl:
        def __init__(self, comm, device: int) -> None:
            self._comm = comm
            self.device = device

        @classmethod
        def get_root_info(cls) -> bytes:
            return b"shot-pool-root-info"

        @classmethod
        def from_root_info(cls, device: int, world_size: int, rank: int, root_info: bytes):
            assert root_info == b"shot-pool-root-info"
            with lock:
                init_calls.append((device, world_size, rank))
                if world_size not in groups:
                    groups[world_size] = LocalCommGroup(world_size).make_communicators()
                comm = groups[world_size][rank]
            return cls(comm, device)

        def all_reduce_sum(self, array: np.ndarray) -> np.ndarray:
            with lock:
                field_shapes.append((self._comm.rank, tuple(array.shape)))
            return self._comm.all_reduce_sum(array)

        def close(self) -> None:
            with lock:
                closed.append((self.device, self._comm.world_size))

    monkeypatch.setattr(_runtime, "HcclCommunicator", _FakeHccl)

    model, kw, w = _elastic3d_fixture(shots=2, nt=6)
    with elastic3d_cpu(*model, **kw) as ref:
        g_ref = ref.backward(w)
        rec_ref = ref.receivers

    # 4-device pool given 2 shots must initialize HCCL only for active devices (0, 1).
    with _make_threaded_shot_pool([0, 1, 2, 3], backend="hccl") as pool:
        res = pool.run(elastic3d_cpu_worker, model, kw, receiver_gradient=w)
        assert res.reduce_mode == "hccl"
        assert sorted(init_calls) == [(0, 2, 0), (1, 2, 1)]
        assert len(field_shapes) == 2 * 3
        np.testing.assert_allclose(res.receivers, rec_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res.gradients.lamb, g_ref.lamb, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res.gradients.mu, g_ref.mu, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            res.gradients.buoyancy, g_ref.buoyancy, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            res.gradients.source_amplitudes, g_ref.source_amplitudes, rtol=1e-12, atol=1e-12
        )

        # Single shot on multi-device pool bypasses HCCL completely.
        model1, kw1, w1 = _elastic3d_fixture(shots=1, nt=4)
        before = len(field_shapes)
        res1 = pool.run(elastic3d_cpu_worker, model1, kw1, receiver_gradient=w1)
        assert res1.reduce_mode == "none"
        assert len(field_shapes) == before

        # Failure on rank 1 during backward must abort sibling rank 0 without deadlocking.
        def scalar_fail_rank1(velocity, *, device: int, source_amplitudes, **_kw):
            class _Ctx:
                def __init__(self) -> None:
                    self.receivers = np.zeros(
                        (source_amplitudes.shape[0], 4, source_amplitudes.shape[2]),
                        dtype=np.float64,
                    )
                    self.compute_seconds = 0.0

                def backward(self, _grad_rec):
                    if device == 1:
                        raise ValueError("injected rank 1 backward failure")
                    return ascendwave.ScalarGradient(
                        velocity=np.ones_like(velocity),
                        source_amplitudes=np.zeros_like(source_amplitudes),
                        elapsed_seconds=0.0,
                    )

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

            return _Ctx()

        with pytest.raises(RuntimeError, match="injected rank 1 backward failure"):
            pool.run(
                scalar_fail_rank1,
                (np.ones((4, 4), dtype=np.float64),),
                kw,
                receiver_gradient=w,
            )

        # Returning None from backward() when receiver_gradient is provided must abort cleanly.
        def scalar_none_grad_rank1(velocity, *, device: int, source_amplitudes, **_kw):
            class _Ctx:
                def __init__(self) -> None:
                    self.receivers = np.zeros(
                        (source_amplitudes.shape[0], 4, source_amplitudes.shape[2]),
                        dtype=np.float64,
                    )
                    self.compute_seconds = 0.0

                def backward(self, _grad_rec):
                    if device == 1:
                        return None
                    return ascendwave.ScalarGradient(
                        velocity=np.ones_like(velocity),
                        source_amplitudes=np.zeros_like(source_amplitudes),
                        elapsed_seconds=0.0,
                    )

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    return False

            return _Ctx()

        with pytest.raises(RuntimeError, match="backward\\(\\) returned None"):
            pool.run(
                scalar_none_grad_rank1,
                (np.ones((4, 4), dtype=np.float64),),
                kw,
                receiver_gradient=w,
            )

    assert sorted(closed) == [(0, 2), (1, 2)]
