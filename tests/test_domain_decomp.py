"""CPU tests for 3D Z-slab domain decomposition, exact adjoints, and native DD binding."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ascendwave.common import runtime as _runtime
from ascendwave.domain_decomp import (
    elastic3d_dd_npu,
    elastic3d_domain_decomp,
    exchange_z_halo_adjoint,
    exchange_z_halo_forward,
    maxwell3d_dd_npu,
    native_dd,
    partition_z_slabs,
    scalar3d_dd_npu,
)
from ascendwave.local_comm import LocalCommGroup
from tests.reference.elastic_cpu.elastic3d import elastic3d_cpu

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_z_halo_exchange_adjoint_dot_product(world_size: int) -> None:
    """Verify <ForwardHalo(x), y> == <x, AdjointHalo(y)> to machine precision."""
    lz, ly, lx, halo = 20, 6, 6, 2
    layouts = partition_z_slabs(lz, halo, world_size)
    rng = np.random.default_rng(42 + world_size)

    xs = []
    ys = []
    for lay in layouts:
        x = np.zeros((2, lay.local_nz, ly, lx), dtype=np.float64)
        x[:, halo:-halo, :, :] = rng.normal(size=(2, lay.local_active, ly, lx))
        y = rng.normal(size=(2, lay.local_nz, ly, lx))
        xs.append(x)
        ys.append(y)

    group = LocalCommGroup(world_size)
    comms = group.make_communicators()

    fx = [x.copy() for x in xs]
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futs = [
            pool.submit(exchange_z_halo_forward, fx[r], layouts[r], comms[r])
            for r in range(world_size)
        ]
        for fut in futs:
            fut.result()

    ay = [y.copy() for y in ys]
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futs = [
            pool.submit(exchange_z_halo_adjoint, ay[r], layouts[r], comms[r])
            for r in range(world_size)
        ]
        for fut in futs:
            fut.result()

    lhs = sum(float(np.sum(fx[r] * ys[r])) for r in range(world_size))
    rhs = sum(float(np.sum(xs[r] * ay[r])) for r in range(world_size))
    assert np.isclose(lhs, rhs, rtol=1e-13, atol=1e-13), f"lhs={lhs} vs rhs={rhs}"


def test_partition_z_slabs_coverage_and_validation() -> None:
    layouts = partition_z_slabs(lz=38, halo=2, world_size=8)
    assert len(layouts) == 8
    assert layouts[0].z_start == 2
    assert layouts[-1].z_end == 36
    assert layouts[0].peer_lo == -1
    assert layouts[-1].peer_hi == -1
    assert [lay.local_active for lay in layouts] == [5, 5, 4, 4, 4, 4, 4, 4]
    for r in range(7):
        assert layouts[r].z_end == layouts[r + 1].z_start
        assert layouts[r].peer_hi == r + 1
        assert layouts[r + 1].peer_lo == r

    with pytest.raises(ValueError):
        partition_z_slabs(lz=10, halo=2, world_size=4)
    with pytest.raises(ValueError):
        partition_z_slabs(lz=20, halo=2, world_size=0)
    with pytest.raises(ValueError):
        partition_z_slabs(lz=20, halo=0, world_size=2)
    with pytest.raises(ValueError):
        partition_z_slabs(lz=20, halo=2, world_size=True)


@pytest.mark.parametrize(
    "world_size,widths",
    [
        (1, 3),
        (2, 3),
        (3, 3),
        (4, (3, 4, 3, 3, 2, 4)),
    ],
)
def test_elastic3d_domain_decomp_matches_single_domain_exact(
    world_size: int, widths: int | tuple[int, ...]
) -> None:
    """Multi-rank 3D Z-slab DD matches single-domain forward and gradients exactly."""
    shape = (12, 9, 10)
    shots, nt = 2, 10
    rng = np.random.default_rng(17 + world_size)
    vp = (2200.0 + 300.0 * rng.random(shape)).astype(np.float64)
    vs = (1200.0 + 200.0 * rng.random(shape)).astype(np.float64)
    rho = (2000.0 + 200.0 * rng.random(shape)).astype(np.float64)
    mu = rho * vs * vs
    lamb = rho * (vp * vp - 2.0 * vs * vs)
    b = 1.0 / rho

    dt = 0.001
    t = np.arange(nt, dtype=np.float64) * dt
    arg = (np.pi * 15.0 * (t - 0.005)) ** 2
    wav = (1.0 - 2.0 * arg) * np.exp(-arg)
    src_amp = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    src_loc = np.array([[[2, 4, 3]], [[9, 4, 6]]], dtype=np.int64)
    rec_loc = np.broadcast_to(
        np.array([[1, 4, 3], [5, 4, 5], [8, 4, 6], [10, 4, 4]], dtype=np.int64)[
            None, :, :
        ],
        (shots, 4, 3),
    ).copy()
    w = rng.normal(size=(shots, 4, nt))

    with elastic3d_cpu(
        lamb,
        mu,
        b,
        grid_spacing=(10.0, 10.0, 10.0),
        dt=dt,
        source_amplitudes=src_amp,
        source_locations=src_loc,
        receiver_locations=rec_loc,
        pml_width=widths,
        requires_grad=True,
        dtype=np.float64,
    ) as ref:
        g_ref = ref.backward(w)
        rec_ref = ref.receivers
        vz_ref = ref.vz_final

    dd = elastic3d_domain_decomp(
        lamb,
        mu,
        b,
        grid_spacing=(10.0, 10.0, 10.0),
        dt=dt,
        source_amplitudes=src_amp,
        source_locations=src_loc,
        receiver_locations=rec_loc,
        pml_width=widths,
        world_size=world_size,
        receiver_gradient=w,
        dtype=np.float64,
    )

    np.testing.assert_allclose(dd.receivers, rec_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dd.vz_final, vz_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dd.gradients.lamb, g_ref.lamb, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dd.gradients.mu, g_ref.mu, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        dd.gradients.buoyancy, g_ref.buoyancy, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        dd.gradients.source_amplitudes, g_ref.source_amplitudes, rtol=1e-12, atol=1e-12
    )


def test_native_dd_library_binding_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _StubFn:
        def __init__(self) -> None:
            self.bind_count = 0
            self._argtypes = None
            self.restype = None

        @property
        def argtypes(self):
            return self._argtypes

        @argtypes.setter
        def argtypes(self, value) -> None:
            self.bind_count += 1
            self._argtypes = value

    stubs = {name: _StubFn() for name, _, _ in native_dd._DD_SIGNATURES}
    fake_lib = SimpleNamespace(**stubs)
    monkeypatch.delenv("ASCENDWAVE_DD_LIBRARY", raising=False)
    monkeypatch.setattr(_runtime, "_library", lambda: fake_lib)

    with ThreadPoolExecutor(max_workers=4) as pool:
        loaded = [fut.result() for fut in [pool.submit(native_dd._lib) for _ in range(4)]]
    assert all(item is fake_lib for item in loaded)
    assert getattr(fake_lib, "_dd_configured", False) is True
    for name, expected_args, expected_res in native_dd._DD_SIGNATURES:
        assert stubs[name].bind_count == 1
        assert stubs[name].argtypes == expected_args
        assert stubs[name].restype == expected_res

    # Reloaded/fresh library object binds independently via per-lib flag.
    fresh_stubs = {name: _StubFn() for name, _, _ in native_dd._DD_SIGNATURES}
    fresh_lib = SimpleNamespace(**fresh_stubs)
    monkeypatch.setattr(_runtime, "_library", lambda: fresh_lib)
    assert native_dd._lib() is fresh_lib
    assert getattr(fresh_lib, "_dd_configured", False) is True
    for name, _, _ in native_dd._DD_SIGNATURES:
        assert fresh_stubs[name].bind_count == 1

    incomplete = SimpleNamespace(aw_e3_dd_clear_cache=_StubFn())
    monkeypatch.setattr(_runtime, "_library", lambda: incomplete)
    with pytest.raises(RuntimeError, match="aw_e3_dd_forward"):
        native_dd._lib()

    missing = tmp_path / "does_not_exist.so"
    monkeypatch.setenv("ASCENDWAVE_DD_LIBRARY", str(missing))
    with pytest.raises(RuntimeError, match="ASCENDWAVE_DD_LIBRARY"):
        native_dd._lib()


def test_native_dd_input_validation() -> None:
    sa = np.zeros((1, 1, 4), dtype=np.float32)
    loc = np.zeros((1, 1, 3), dtype=np.int64)
    arr = np.ones((8, 8, 8), dtype=np.float32)

    with pytest.raises(ValueError, match="devices must not be empty"):
        elastic3d_dd_npu(None, None, None, 10.0, 0.001, sa, loc, loc, devices=(), shape=(8, 8, 8))
    with pytest.raises(ValueError, match="shape must be provided"):
        elastic3d_dd_npu(None, None, None, 10.0, 0.001, sa, loc, loc, devices=(0, 1))
    with pytest.raises(ValueError, match="all be provided or all be None"):
        elastic3d_dd_npu(arr, None, None, 10.0, 0.001, sa, loc, loc, devices=(0, 1))
    with pytest.raises(ValueError, match="all be provided or all be None"):
        maxwell3d_dd_npu(arr, None, 0.01, 1e-11, sa, loc, loc, devices=(0, 1))
    with pytest.raises(ValueError, match="shape must be provided"):
        scalar3d_dd_npu(None, 10.0, 0.001, sa, loc, loc, devices=(0, 1))
    # Duplicate device IDs remain allowed for multi-rank same-device DD.
    assert native_dd._normalize_devices((0, 0)) == [0, 0]
    for bad_devs in ("01", b"01", (True,), (np.bool_(False),), (-1,), (2**31,)):
        with pytest.raises(ValueError):
            native_dd._normalize_devices(bad_devs)
    for bad_stride in (0, -1, True, np.bool_(True)):
        with pytest.raises(ValueError, match="receiver_stride"):
            elastic3d_dd_npu(
                None,
                None,
                None,
                10.0,
                0.001,
                sa,
                loc,
                loc,
                devices=(0, 1),
                receiver_stride=bad_stride,
                shape=(8, 8, 8),
            )
        with pytest.raises(ValueError, match="receiver_stride"):
            maxwell3d_dd_npu(
                None,
                None,
                0.01,
                1e-11,
                sa,
                loc,
                loc,
                devices=(0, 1),
                receiver_stride=bad_stride,
                shape=(8, 8, 8),
            )
        with pytest.raises(ValueError, match="receiver_stride"):
            scalar3d_dd_npu(
                None,
                10.0,
                0.001,
                sa,
                loc,
                loc,
                devices=(0, 1),
                receiver_stride=bad_stride,
                shape=(8, 8, 8),
            )


@pytest.mark.parametrize(
    "script_name",
    ("bench_dd_npu.py", "bench_dd_em_scalar_npu.py", "bench_dd_fwi_npu.py"),
)
def test_dd_benchmark_scripts_help_offline(script_name: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / script_name), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--devices" in proc.stdout
    assert "--label" in proc.stdout
    assert "--json-out" in proc.stdout


def test_top_level_exports_resolve_and_sorted() -> None:
    import ascendwave
    import ascendwave.distributed

    assert ascendwave.__all__ == sorted(ascendwave.__all__)
    for name in ascendwave.__all__:
        assert hasattr(ascendwave, name), f"missing top-level export: {name}"
    assert ascendwave.Communicator is ascendwave.distributed.Communicator
