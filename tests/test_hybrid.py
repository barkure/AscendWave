"""CPU tests for 2D hybrid parallelism (shot groups x domain decomposition)."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ascendwave
from ascendwave.common import runtime as _runtime
from ascendwave.domain_decomp import native_dd
from ascendwave.hybrid import (
    HybridParallelPool,
    HybridParallelResult,
    partition_hybrid_groups,
)
from ascendwave.hybrid import pool as hybrid_pool_mod
from ascendwave.local_comm import LocalCommGroup

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


@pytest.mark.parametrize(
    "devices,domain_size,expected",
    [
        ([0], 1, [[0]]),
        ([0, 1], 1, [[0], [1]]),
        ([0, 1], 2, [[0, 1]]),
        ([0, 1, 2, 3], 1, [[0], [1], [2], [3]]),
        ([0, 1, 2, 3], 2, [[0, 1], [2, 3]]),
        ([0, 1, 2, 3], 4, [[0, 1, 2, 3]]),
        ([0, 1, 2, 3, 4, 5, 6, 7], 1, [[0], [1], [2], [3], [4], [5], [6], [7]]),
        ([0, 1, 2, 3, 4, 5, 6, 7], 2, [[0, 1], [2, 3], [4, 5], [6, 7]]),
        ([0, 1, 2, 3, 4, 5, 6, 7], 4, [[0, 1, 2, 3], [4, 5, 6, 7]]),
        ([0, 1, 2, 3, 4, 5, 6, 7], 8, [[0, 1, 2, 3, 4, 5, 6, 7]]),
        ([4, 5, 6, 7], 2, [[4, 5], [6, 7]]),
    ],
)
def test_partition_hybrid_groups_topologies(
    devices: list[int], domain_size: int, expected: list[list[int]]
) -> None:
    assert partition_hybrid_groups(devices, domain_size=domain_size) == expected


def test_partition_hybrid_groups_validation() -> None:
    with pytest.raises(ValueError):
        partition_hybrid_groups([0, 1, 2], domain_size=2)
    with pytest.raises(ValueError):
        partition_hybrid_groups([], domain_size=1)
    with pytest.raises(ValueError):
        partition_hybrid_groups([0, 1], domain_size=0)
    with pytest.raises(ValueError):
        partition_hybrid_groups([0, 1], domain_size=True)
    with pytest.raises(ValueError):
        partition_hybrid_groups([0, 0], domain_size=2)
    with pytest.raises(ValueError):
        partition_hybrid_groups([-1, 0], domain_size=2)


def test_hybrid_pool_backend_validation() -> None:
    with pytest.raises(ValueError, match="backend must be one of"):
        HybridParallelPool([0, 1], domain_size=1, pin_numa=False, backend="invalid")


def _make_threaded_hybrid_pool(
    devices: list[int], domain_size: int, backend: str
) -> HybridParallelPool:
    pool = HybridParallelPool.__new__(HybridParallelPool)
    pool.groups = partition_hybrid_groups(devices, domain_size)
    pool.devices = list(devices)
    pool.domain_size = domain_size
    pool.shot_groups = len(pool.groups)
    pool.backend = backend
    pool._cmd_qs = []
    pool._res_q = queue.Queue()
    pool._procs = []
    pool._hccl_initialized = set()
    pool._closed = False
    for gid, gdevs in enumerate(pool.groups):
        cmd_q: queue.Queue = queue.Queue()
        thread = threading.Thread(
            target=hybrid_pool_mod._hybrid_worker_main,
            args=(gid, gdevs, None, cmd_q, pool._res_q),
            daemon=True,
        )
        thread.start()
        pool._cmd_qs.append(cmd_q)
        pool._procs.append(thread)
    return pool


def test_hybrid_pool_hccl_reduction_and_single_group_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls: list[tuple[int, int, int]] = []
    reduce_calls: list[tuple[int, tuple[int, ...]]] = []
    closed_ranks: list[int] = []
    groups: dict[int, list] = {}
    lock = threading.Lock()

    class _FakeHccl:
        def __init__(self, comm, device: int) -> None:
            self._comm = comm
            self.device = device

        @classmethod
        def get_root_info(cls) -> bytes:
            return b"hybrid-root-info"

        @classmethod
        def from_root_info(cls, device: int, world_size: int, rank: int, root_info: bytes):
            assert root_info == b"hybrid-root-info"
            with lock:
                init_calls.append((device, world_size, rank))
                if world_size not in groups:
                    groups[world_size] = LocalCommGroup(world_size).make_communicators()
                comm = groups[world_size][rank]
            return cls(comm, device)

        def all_reduce_sum(self, array: np.ndarray) -> np.ndarray:
            with lock:
                reduce_calls.append((self._comm.rank, tuple(array.shape)))
            return self._comm.all_reduce_sum(array)

        def close(self) -> None:
            with lock:
                closed_ranks.append(self._comm.rank)

    def _fake_dd_fwi(
        lamb,
        mu,
        buoyancy,
        *,
        source_amplitudes,
        receiver_locations,
        receiver_gradient,
        devices,
        **_kwargs,
    ):
        del lamb, mu, buoyancy, receiver_locations, devices
        scale = float(np.sum(source_amplitudes))
        shape = (4, 4, 4)
        grad = ascendwave.ElasticGradient(
            lamb=np.full(shape, scale, dtype=np.float32),
            mu=np.full(shape, 2.0 * scale, dtype=np.float32),
            buoyancy=np.full(shape, 3.0 * scale, dtype=np.float32),
            source_amplitudes=(source_amplitudes * 0.5).astype(np.float32),
        )
        return SimpleNamespace(receivers=(receiver_gradient * 2.0).astype(np.float32), gradients=grad)

    monkeypatch.setattr(_runtime, "HcclCommunicator", _FakeHccl)
    monkeypatch.setattr(hybrid_pool_mod, "elastic3d_dd_fwi_npu", _fake_dd_fwi)
    monkeypatch.setattr(native_dd, "elastic3d_dd_fwi_npu", _fake_dd_fwi)

    shape = (4, 4, 4)
    model = (
        np.ones(shape, dtype=np.float32),
        np.ones(shape, dtype=np.float32),
        np.ones(shape, dtype=np.float32),
    )
    shots, nt = 4, 6
    src_amp = np.arange(1, shots * nt + 1, dtype=np.float32).reshape(shots, 1, nt)
    src_loc = np.zeros((shots, 1, 3), dtype=np.int64)
    rec_loc = np.zeros((shots, 2, 3), dtype=np.int64)
    grec = np.ones((shots, 2, nt), dtype=np.float32)
    kw = {
        "grid_spacing": (10.0, 10.0, 10.0),
        "dt": 0.001,
        "source_amplitudes": src_amp,
        "source_locations": src_loc,
        "receiver_locations": rec_loc,
        "pml_width": 2,
    }

    # 1x2 topology: single shot group must bypass HCCL completely.
    with _make_threaded_hybrid_pool([0, 1], domain_size=2, backend="hccl") as pool_1x2:
        res_1x2 = pool_1x2.run("elastic3d", model, kw, receiver_gradient=grec)
    assert isinstance(res_1x2, HybridParallelResult)
    assert (res_1x2.shot_groups, res_1x2.domain_size) == (1, 2)
    assert res_1x2.reduce_mode == "none"
    assert init_calls == []
    assert reduce_calls == []

    # 2x2 topology: default backend="hccl" reduces across group leaders (devices 0 and 2).
    with _make_threaded_hybrid_pool([0, 1, 2, 3], domain_size=2, backend="hccl") as pool_2x2:
        res_2x2 = pool_2x2.run("elastic3d", model, kw, receiver_gradient=grec)
    assert (res_2x2.shot_groups, res_2x2.domain_size) == (2, 2)
    assert res_2x2.reduce_mode == "hccl"
    assert sorted(init_calls) == [(0, 2, 0), (2, 2, 1)]
    assert len(reduce_calls) == 2 * 3
    assert sorted(closed_ranks) == [0, 1]
    total_scale = float(np.sum(src_amp))
    np.testing.assert_allclose(res_2x2.receivers, grec * 2.0)
    np.testing.assert_allclose(res_2x2.gradients.lamb, np.full(shape, total_scale, dtype=np.float32))
    np.testing.assert_allclose(res_2x2.gradients.mu, np.full(shape, 2.0 * total_scale, dtype=np.float32))
    np.testing.assert_allclose(
        res_2x2.gradients.buoyancy, np.full(shape, 3.0 * total_scale, dtype=np.float32)
    )
    np.testing.assert_allclose(res_2x2.gradients.source_amplitudes, src_amp * 0.5)

    # 2x2 topology with explicit backend="host" bypasses HCCL and matches identically.
    init_calls.clear()
    reduce_calls.clear()
    with _make_threaded_hybrid_pool([0, 1, 2, 3], domain_size=2, backend="host") as pool_host:
        res_host = pool_host.run("elastic3d", model, kw, receiver_gradient=grec)
    assert res_host.reduce_mode == "host"
    assert init_calls == []
    np.testing.assert_allclose(res_host.gradients.lamb, res_2x2.gradients.lamb)
    np.testing.assert_allclose(res_host.gradients.source_amplitudes, src_amp * 0.5)

    # Returning gradients=None on one hybrid group under HCCL must abort sibling cleanly.
    def _fake_dd_fwi_none_on_group1(
        lamb,
        mu,
        buoyancy,
        *,
        source_amplitudes,
        receiver_locations,
        receiver_gradient,
        devices,
        **_kwargs,
    ):
        del lamb, mu, buoyancy, receiver_locations
        if devices[0] == 2:
            return SimpleNamespace(
                receivers=(receiver_gradient * 2.0).astype(np.float32), gradients=None
            )
        grad = ascendwave.ElasticGradient(
            lamb=np.ones(shape, dtype=np.float32),
            mu=np.ones(shape, dtype=np.float32),
            buoyancy=np.ones(shape, dtype=np.float32),
            source_amplitudes=np.zeros_like(source_amplitudes, dtype=np.float32),
        )
        return SimpleNamespace(
            receivers=(receiver_gradient * 2.0).astype(np.float32), gradients=grad
        )

    monkeypatch.setattr(hybrid_pool_mod, "elastic3d_dd_fwi_npu", _fake_dd_fwi_none_on_group1)
    with _make_threaded_hybrid_pool([0, 1, 2, 3], domain_size=2, backend="hccl") as pool_err:
        with pytest.raises(RuntimeError, match="backward\\(\\) returned None"):
            pool_err.run("elastic3d", model, kw, receiver_gradient=grec)


def test_bench_hybrid_script_help_and_validation() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "bench_hybrid_npu.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--devices", "--domain-sizes", "--backend", "--label", "--json-out"):
        assert flag in proc.stdout

    bad = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "bench_hybrid_npu.py"),
            "--devices",
            "0,1,2",
            "--domain-sizes",
            "2",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
