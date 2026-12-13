"""Lightweight CPU CLI tests for verification and benchmark scripts."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
ALL_CLI_SCRIPTS = (
    "check_adjoint_dot_product.py",
    "bench_single_card_crossgen.py",
    "bench_multi_npu_scaling.py",
)


def _run_script(script_name: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("script_name", ALL_CLI_SCRIPTS)
def test_script_help_exits_zero(script_name: str) -> None:
    proc = _run_script(script_name, "--help")
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout.lower()


def test_single_card_crossgen_dry_run_json(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "single_card.json"
    proc = _run_script(
        "bench_single_card_crossgen.py",
        "--label",
        "910B2",
        "--peak-bw-tbs",
        "1.6",
        "--dry-run",
        "--json-out",
        str(out_file),
    )
    assert proc.returncode == 0, proc.stderr
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="ascii"))
    assert data["benchmark"] == "single_card_crossgen"
    assert data["label"] == "910B2"
    assert {"timestamp_utc", "python_version", "numpy_version", "env", "device_info"} <= set(
        data["metadata"]
    )
    assert data["config"]["dry_run"] is True
    assert len(data["results"]) == 6
    for entry in data["results"]:
        assert {
            "solver",
            "mode",
            "model_shape",
            "padded_shape",
            "shots",
            "nt",
            "checkpoint_plan",
            "wall_time",
            "gcells_per_s",
            "peak_device_bytes",
            "algorithmic_bandwidth_estimate",
        } <= set(entry)
        assert entry["dry_run"] is True
        assert entry["wall_time"] is None
        assert entry["gcells_per_s"] is None
        if entry["mode"] == "fwdbwd":
            assert entry["checkpoint_plan"] is not None
            assert entry["checkpoint_plan"]["interval"] >= 0
        else:
            assert entry["checkpoint_plan"] is None


def test_multi_npu_scaling_dry_run_json(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "multi_npu.json"
    proc = _run_script(
        "bench_multi_npu_scaling.py",
        "--label",
        "950PR",
        "--dry-run",
        "--ranks",
        "1,2,4,8",
        "--json-out",
        str(out_file),
    )
    assert proc.returncode == 0, proc.stderr
    assert "label=950PR" in proc.stdout
    assert "reduce=hccl" in proc.stdout
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="ascii"))
    assert data["benchmark"] == "multi_npu_scaling"
    assert data["label"] == "950PR"
    assert data["config"]["label"] == "950PR"
    assert data["config"]["reduce"] == "hccl"
    assert data["config"]["dry_run"] is True
    assert data["config"]["ranks"] == [1, 2, 4, 8]

    results = data["results"]
    scaling_modes = {item["scaling_mode"] for item in results}
    assert scaling_modes == {"strong", "weak"}
    assert len(results) == 2 * 3 * 4

    for solver in ("scalar3d", "maxwell3d", "elastic3d"):
        strong = sorted(
            (r for r in results if r["scaling_mode"] == "strong" and r["solver"] == solver),
            key=lambda r: r["ranks"],
        )
        assert [r["ranks"] for r in strong] == [1, 2, 4, 8]
        assert [r["shard_shot_counts"] for r in strong] == [
            [64],
            [32, 32],
            [16, 16, 16, 16],
            [8, 8, 8, 8, 8, 8, 8, 8],
        ]
        assert [r["total_shots"] for r in strong] == [64, 64, 64, 64]

        weak = sorted(
            (r for r in results if r["scaling_mode"] == "weak" and r["solver"] == solver),
            key=lambda r: r["ranks"],
        )
        assert [r["total_shots"] for r in weak] == [8, 16, 32, 64]
        assert [r["shard_shot_counts"] for r in weak] == [
            [8],
            [8, 8],
            [8, 8, 8, 8],
            [8, 8, 8, 8, 8, 8, 8, 8],
        ]
        for entry in strong + weak:
            assert entry["reduce"] == "hccl"
            assert entry["reduce_mode"] == ("none" if entry["ranks"] == 1 else "hccl")
            assert entry["max_estimated_peak_bytes"] > 0
            assert len(entry["checkpoint_intervals"]) == entry["ranks"]
            assert entry["wall_time"] is None
            assert entry["speedup"] is None
            assert entry["efficiency"] is None


def test_multi_npu_scaling_dry_run_reduce_host(tmp_path: Path) -> None:
    out_file = tmp_path / "multi_npu_host.json"
    proc = _run_script(
        "bench_multi_npu_scaling.py",
        "--label",
        "910B2",
        "--solvers",
        "scalar3d",
        "--mode",
        "strong",
        "--ranks",
        "1,4",
        "--reduce",
        "host",
        "--dry-run",
        "--json-out",
        str(out_file),
    )
    assert proc.returncode == 0, proc.stderr
    assert "reduce=host" in proc.stdout
    data = json.loads(out_file.read_text(encoding="ascii"))
    assert data["config"]["reduce"] == "host"
    by_rank = {entry["ranks"]: entry for entry in data["results"]}
    assert by_rank[1]["reduce"] == "host"
    assert by_rank[1]["reduce_mode"] == "none"
    assert by_rank[4]["reduce"] == "host"
    assert by_rank[4]["reduce_mode"] == "host"


def test_adjoint_dot_product_cpu_2d(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "adjoint_2d.json"
    proc = _run_script(
        "check_adjoint_dot_product.py",
        "--backend",
        "cpu",
        "--solvers",
        "scalar2d,maxwell2d,elastic2d",
        "--nt",
        "6",
        "--tol",
        "1e-4",
        "--json-out",
        str(out_file),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="ascii"))
    assert data["all_passed"] is True
    checks = {(row["solver"], row["check"], row["parameter"]): row for row in data["results"]}
    expected = {
        ("scalar2d", "dot_product", "source_amplitudes"),
        ("scalar2d", "central_fd", "velocity"),
        ("maxwell2d", "dot_product", "source_amplitudes"),
        ("maxwell2d", "central_fd", "epsilon_r"),
        ("maxwell2d", "central_fd", "sigma"),
        ("elastic2d", "dot_product", "source_amplitudes"),
        ("elastic2d", "central_fd", "lamb"),
        ("elastic2d", "central_fd", "mu"),
        ("elastic2d", "central_fd", "buoyancy"),
    }
    assert set(checks) == expected
    for row in checks.values():
        assert row["passed"] is True
        assert row["nontrivial"] is True
        assert row["rel_err"] <= 1e-4


def _load_multi_npu_module():
    spec = importlib.util.spec_from_file_location(
        "bench_multi_npu_scaling_mod",
        SCRIPTS_DIR / "bench_multi_npu_scaling.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_rank_communicator_two_ranks(tmp_path: Path, monkeypatch) -> None:
    mod = _load_multi_npu_module()
    root_payload = b"ascendwave-hccl-root-info-bytes-0123456789"

    class _FakeHcclCommunicator:
        root_calls = 0

        def __init__(self, handle, *, device, world_size, rank):
            self.handle = handle
            self.device = device
            self.world_size = world_size
            self.rank = rank
            self.root_info = handle
            self.closed = False

        @classmethod
        def get_root_info(cls) -> bytes:
            cls.root_calls += 1
            return root_payload

        @classmethod
        def from_root_info(cls, device, world_size, rank, root_info):
            return cls(
                bytes(root_info),
                device=device,
                world_size=world_size,
                rank=rank,
            )

        def close(self) -> None:
            self.closed = True

    monkeypatch.delenv("ASCENDWAVE_HCCL_ROOT_INFO_FILE", raising=False)
    monkeypatch.setattr(
        "ascendwave.common.runtime.HcclCommunicator", _FakeHcclCommunicator
    )
    root_file = tmp_path / "exchange" / "hccl.root"

    def join(rank: int, device: int):
        if rank == 0:
            sleep(0.03)
        return mod._build_rank_communicator(
            rank,
            2,
            device,
            root_info_file=root_file,
            timeout_s=5.0,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(join, 1, 3)
        f0 = pool.submit(join, 0, 2)
        c0 = f0.result()
        c1 = f1.result()

    assert _FakeHcclCommunicator.root_calls == 1
    assert (c0.device, c0.world_size, c0.rank, c0.root_info) == (2, 2, 0, root_payload)
    assert (c1.device, c1.world_size, c1.rank, c1.root_info) == (3, 2, 1, root_payload)
    c0.close()
    c1.close()
    assert c0.closed and c1.closed

    assert mod._build_rank_communicator(0, 1, 0, comm_cls=_FakeHcclCommunicator) is None
    with pytest.raises(ValueError, match="root-info-file"):
        mod._build_rank_communicator(0, 2, 0, comm_cls=_FakeHcclCommunicator)
    with pytest.raises(ValueError, match="rank must satisfy"):
        mod._build_rank_communicator(
            2, 2, 0, root_info_file=root_file, comm_cls=_FakeHcclCommunicator
        )


def test_main_closes_rank_communicator_on_error(tmp_path: Path, monkeypatch) -> None:
    mod = _load_multi_npu_module()
    closed = []

    class _DummyComm:
        def close(self) -> None:
            closed.append(True)

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(mod, "_build_rank_communicator", lambda *a, **kw: _DummyComm())

    def boom(**_kwargs):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(mod, "_run_entry", boom)
    with pytest.raises(RuntimeError, match="injected failure"):
        mod.main(
            [
                "--backend",
                "rank",
                "--ranks",
                "2",
                "--root-info-file",
                str(tmp_path / "hccl.root"),
            ]
        )
    assert closed == [True]


def test_multi_npu_scaling_dry_run_pool_backend(tmp_path: Path) -> None:
    out_hccl = tmp_path / "pool_hccl.json"
    proc = _run_script(
        "bench_multi_npu_scaling.py",
        "--label",
        "910B2",
        "--backend",
        "pool",
        "--reduce",
        "hccl",
        "--solvers",
        "scalar3d,maxwell3d,elastic3d",
        "--mode",
        "strong",
        "--ranks",
        "1,4",
        "--dry-run",
        "--json-out",
        str(out_hccl),
    )
    assert proc.returncode == 0, proc.stderr
    assert "backend=pool" in proc.stdout
    data = json.loads(out_hccl.read_text(encoding="ascii"))
    assert data["config"]["backend"] == "pool"
    assert data["config"]["reduce"] == "hccl"
    by_key = {(r["solver"], r["ranks"]): r for r in data["results"]}
    assert by_key[("scalar3d", 1)]["reduce_mode"] == "none"
    assert by_key[("scalar3d", 4)]["reduce_mode"] == "hccl"
    assert by_key[("scalar3d", 4)]["pool_init_s"] is None

    out_host = tmp_path / "pool_host.json"
    proc_host = _run_script(
        "bench_multi_npu_scaling.py",
        "--label",
        "910B2",
        "--backend",
        "pool",
        "--reduce",
        "host",
        "--solvers",
        "scalar3d",
        "--mode",
        "strong",
        "--ranks",
        "1,2",
        "--dry-run",
        "--json-out",
        str(out_host),
    )
    assert proc_host.returncode == 0, proc_host.stderr
    host_data = json.loads(out_host.read_text(encoding="ascii"))
    host_by_rank = {r["ranks"]: r for r in host_data["results"]}
    assert host_by_rank[1]["reduce_mode"] == "none"
    assert host_by_rank[2]["reduce_mode"] == "shm"


def test_multi_npu_scaling_pool_backend_mock_live(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    from ascendwave.shot_pool import ShotParallelResult

    mod = _load_multi_npu_module()
    created_pools = []

    class _FakePool:
        def __init__(self, devices, pin_numa=True, backend="hccl"):
            self.devices = tuple(devices)
            self.pin_numa = pin_numa
            self.backend = backend
            self.calls = []
            self.closed = False
            created_pools.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def run(self, solver_name, model_args, kwargs, receiver_gradient=None):
            self.calls.append(
                {
                    "solver": solver_name,
                    "n_model_args": len(model_args),
                    "checkpoint_interval": kwargs.get("checkpoint_interval"),
                    "memory_budget_bytes": kwargs.get("memory_budget_bytes"),
                    "grad_shape": None if receiver_gradient is None else receiver_gradient.shape,
                }
            )
            n = len(self.devices)
            return ShotParallelResult(
                receivers=np.zeros((4, 2, 6), dtype=np.float32),
                gradients=object() if receiver_gradient is not None else None,
                rank_compute_seconds=[0.20 / n] * n,
                rank_comm_seconds=[0.01 * n] * n,
                wall_seconds=0.20 / n + 0.01 * n,
                rank_device_compute_seconds=[0.12 / n] * n,
                reduce_mode="none" if n == 1 else self.backend,
            )

    monkeypatch.setattr(mod, "MultiNPUShotPool", _FakePool)
    monkeypatch.setattr(
        mod,
        "environment_metadata",
        lambda **_kw: {
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "python_version": "3.12",
            "numpy_version": "2.0",
            "env": {},
            "device_info": None,
        },
    )

    out_file = tmp_path / "pool_live.json"
    rc = mod.main(
        [
            "--label",
            "910B2",
            "--backend",
            "pool",
            "--reduce",
            "hccl",
            "--mode",
            "strong",
            "--solvers",
            "scalar3d,maxwell3d",
            "--shape",
            "8,8,8",
            "--total-shots",
            "4",
            "--receivers",
            "2",
            "--nt",
            "6",
            "--pml-width",
            "2",
            "--ranks",
            "1,2",
            "--warmup",
            "1",
            "--repeats",
            "2",
            "--budget-gb",
            "54.0",
            "--json-out",
            str(out_file),
        ]
    )
    assert rc == 0
    assert len(created_pools) == 4
    assert all(p.closed and p.pin_numa and p.backend == "hccl" for p in created_pools)
    assert [p.devices for p in created_pools] == [(0,), (0, 1), (0,), (0, 1)]
    assert all(len(p.calls) == 3 for p in created_pools)
    # scalar3d passes 1 model arg + memory_budget_bytes; maxwell3d passes 2 model args + k*.
    assert created_pools[0].calls[0]["n_model_args"] == 1
    assert created_pools[0].calls[0]["memory_budget_bytes"] is not None
    assert created_pools[2].calls[0]["n_model_args"] == 2
    assert created_pools[2].calls[0]["checkpoint_interval"] == 0
    assert created_pools[2].calls[0]["grad_shape"] == (4, 2, 6)

    data = json.loads(out_file.read_text(encoding="ascii"))
    assert data["config"]["backend"] == "pool"
    by_key = {(r["solver"], r["ranks"]): r for r in data["results"]}
    for key, entry in by_key.items():
        assert entry["status"] == "ok", key
        assert entry["pool_init_s"] is not None and entry["pool_init_s"] >= 0.0
        assert entry["wall_time"]["count"] == 2
        assert entry["compute_s"]["count"] == 2
        assert entry["comm_s"]["count"] == 2
        assert entry["reduce_s"]["count"] == 2
        assert entry["device_compute_s"]["count"] == 2
        assert entry["speedup"] is not None
        assert entry["efficiency"] is not None
    assert by_key[("scalar3d", 1)]["reduce_mode"] == "none"
    assert by_key[("scalar3d", 2)]["reduce_mode"] == "hccl"
