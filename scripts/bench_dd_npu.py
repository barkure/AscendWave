#!/usr/bin/env python3
"""Verify and benchmark native multi-NPU P2P 3D Z-slab elastic domain decomposition.

Portable across Ascend NPU families including Atlas A2 (Ascend 910B, DAV_2201),
Atlas A3 (Ascend 910_93 / 910C, DAV_2201), and Atlas A5 (Ascend 950PR / 950DT,
DAV_3510). Supports arbitrary device sets via ``--devices`` (for example 0,1,
0,1,2,3, or 0,1,2,3,4,5,6,7).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import (  # noqa: E402
    ensure_repo_paths,
    environment_metadata,
    parse_int_tuple,
    write_json,
)

DEFAULT_CASES = (
    ((256, 256, 256), 2, 50),
    ((400, 400, 400), 1, 50),
    ((600, 600, 600), 1, 30),
    ((1000, 1000, 1000), 1, 20),
)


def _parse_devices(parser: argparse.ArgumentParser, raw: str) -> list[int]:
    try:
        devs = parse_int_tuple(raw, min_value=0)
    except ValueError as exc:
        parser.error(f"invalid --devices: {exc}")
    if len(set(devs)) != len(devs):
        parser.error(f"--devices must not contain duplicate IDs: {list(devs)}")
    return list(devs)


def run_parity(devices: list[int]) -> dict:
    """Verify multi-NPU P2P elastic3d Z-slab DD against single-card elastic3d."""
    ensure_repo_paths()
    from ascendwave import elastic3d, ricker, vp_vs_rho_to_lame
    from ascendwave.domain_decomp import elastic3d_dd_npu

    ndev = len(devices)
    base_dev = devices[0]
    nz = max(24, 4 * ndev + 8)
    shape = (nz, 20, 20)
    shots = max(2, min(ndev, 4))
    nt = 16
    rng = np.random.default_rng(19)
    vp = (2200.0 + 400.0 * rng.random(shape)).astype(np.float32)
    vs = (1200.0 + 250.0 * rng.random(shape)).astype(np.float32)
    rho = (2000.0 + 300.0 * rng.random(shape)).astype(np.float32)
    lamb, mu, b = vp_vs_rho_to_lame(vp, vs, rho)
    wav = ricker(15.0, nt, 0.001)
    src_amp = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()

    src_z = np.linspace(3, nz - 4, shots, dtype=np.int64)
    src_loc = np.stack(
        [src_z, np.full(shots, 10, dtype=np.int64), np.linspace(8, 12, shots, dtype=np.int64)],
        axis=1,
    )[:, None, :]
    nrec = max(4, ndev * 2)
    rec_z = np.linspace(2, nz - 3, nrec, dtype=np.int64)
    rec_pts = np.stack(
        [rec_z, np.full(nrec, 10, dtype=np.int64), np.linspace(8, 12, nrec, dtype=np.int64)],
        axis=1,
    )
    rec_loc = np.broadcast_to(rec_pts[None, :, :], (shots, nrec, 3)).copy()

    print(
        f"=== 1) Parity: {ndev}-NPU P2P Elastic3D DD (devices={devices}) "
        f"vs 1-NPU (device={base_dev}) ===",
        flush=True,
    )
    with elastic3d(
        lamb,
        mu,
        b,
        (10.0, 10.0, 10.0),
        0.001,
        source_amplitudes=src_amp,
        source_locations=src_loc,
        receiver_locations=rec_loc,
        pml_width=4,
        device=base_dev,
    ) as ref:
        ref_rec = np.asarray(ref.receivers).copy()
        ref_vz = np.asarray(ref.vy_final).copy()

    dd = elastic3d_dd_npu(
        lamb,
        mu,
        b,
        (10.0, 10.0, 10.0),
        0.001,
        source_amplitudes=src_amp,
        source_locations=src_loc,
        receiver_locations=rec_loc,
        pml_width=4,
        devices=devices,
        use_cache=False,
        overlap=True,
        return_vz_final=True,
    )
    np.testing.assert_allclose(dd.receivers, ref_rec, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(dd.vz_final, ref_vz, rtol=1e-4, atol=1e-5)
    max_rec_err = float(np.max(np.abs(dd.receivers - ref_rec)))
    max_vz_err = float(np.max(np.abs(dd.vz_final - ref_vz)))
    print(
        f"PASSED (overlap=True)! P2P={dd.p2p_enabled} "
        f"max_rec_err={max_rec_err:.2e} max_vz_err={max_vz_err:.2e}",
        flush=True,
    )
    return {
        "passed": True,
        "shape": list(shape),
        "shots": shots,
        "nt": nt,
        "p2p_enabled": bool(dd.p2p_enabled),
        "max_rec_err": max_rec_err,
        "max_vz_err": max_vz_err,
    }


def bench_persistent_cache(devices: list[int], label: str) -> dict:
    """Measure cold HBM allocation vs persistent slab cache reuse."""
    ensure_repo_paths()
    from ascendwave import ricker
    from ascendwave.domain_decomp import clear_hbm_cache, elastic3d_dd_npu

    ndev = len(devices)
    print(
        f"\n=== 2) Persistent HBM Cache Speedup ({ndev}x {label}, devices={devices}) ===",
        flush=True,
    )
    shape = (200, 200, 200)
    shots, nt = 4, 50
    wav = ricker(15.0, nt, 0.001)
    sa = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    sl = np.array([[[5, 100, 50 + 25 * s]] for s in range(shots)], dtype=np.int64)
    rl = np.broadcast_to(
        np.array([[5, 100, 100]], dtype=np.int64)[None, :, :], (shots, 1, 3)
    ).copy()

    clear_hbm_cache()
    r_cold = elastic3d_dd_npu(
        None,
        None,
        None,
        (10.0, 10.0, 10.0),
        0.001,
        sa,
        sl,
        rl,
        pml_width=10,
        devices=devices,
        use_cache=True,
        return_vz_final=False,
        shape=shape,
    )
    r_warm = elastic3d_dd_npu(
        None,
        None,
        None,
        (10.0, 10.0, 10.0),
        0.001,
        sa,
        sl,
        rl,
        pml_width=10,
        devices=devices,
        use_cache=True,
        return_vz_final=False,
        shape=shape,
    )
    clear_hbm_cache()
    init_speedup = r_cold.malloc_h2d_seconds / max(r_warm.malloc_h2d_seconds, 1e-6)
    print(
        f"200^3 4-shot nt=50 | Cold: init={r_cold.malloc_h2d_seconds:.4f}s "
        f"comp={r_cold.compute_seconds:.4f}s | Warm: init={r_warm.malloc_h2d_seconds:.4f}s "
        f"comp={r_warm.compute_seconds:.4f}s (init speedup={init_speedup:.1f}x)",
        flush=True,
    )
    return {
        "shape": list(shape),
        "shots": shots,
        "nt": nt,
        "cold_init_s": r_cold.malloc_h2d_seconds,
        "cold_compute_s": r_cold.compute_seconds,
        "warm_init_s": r_warm.malloc_h2d_seconds,
        "warm_compute_s": r_warm.compute_seconds,
        "init_speedup": init_speedup,
        "total_device_bytes": r_warm.total_device_bytes,
    }


def bench_domain_scaling(devices: list[int], label: str) -> list[dict]:
    """Benchmark 1-NPU baseline vs multi-NPU sync and overlapped Z-slab DD."""
    ensure_repo_paths()
    from ascendwave import ricker
    from ascendwave.domain_decomp import clear_hbm_cache, elastic3d_dd_npu

    ndev = len(devices)
    base_dev = devices[0]
    print(
        f"\n=== 3) Elastic3D Z-Slab DD Scaling & Large-Model Test "
        f"({ndev}x {label}, devices={devices}) ===",
        flush=True,
    )
    rows: list[dict] = []
    for shape, shots, nt in DEFAULT_CASES:
        wav = ricker(15.0, nt, 0.001)
        sa = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
        sl = np.array(
            [[[5, shape[1] // 2, shape[2] // 2]] for _ in range(shots)], dtype=np.int64
        )
        rl = np.broadcast_to(
            np.array([[5, shape[1] // 2, shape[2] // 2]], dtype=np.int64)[None, :, :],
            (shots, 1, 3),
        ).copy()

        single_bytes = None
        single_error = None
        try:
            clear_hbm_cache()
            r1 = elastic3d_dd_npu(
                None,
                None,
                None,
                (10.0, 10.0, 10.0),
                0.001,
                sa,
                sl,
                rl,
                pml_width=10,
                devices=[base_dev],
                use_cache=False,
                return_vz_final=False,
                shape=shape,
            )
            t1 = r1.compute_seconds
            single_bytes = r1.total_device_bytes
            s1 = f"1-NPU={t1:.4f}s ({single_bytes / 1e9:.2f}GB)"
        except Exception as exc:
            t1 = None
            single_error = repr(exc)
            s1 = f"1-NPU=OOM ({type(exc).__name__})"

        clear_hbm_cache()
        rn_sync = elastic3d_dd_npu(
            None,
            None,
            None,
            (10.0, 10.0, 10.0),
            0.001,
            sa,
            sl,
            rl,
            pml_width=10,
            devices=devices,
            use_cache=False,
            overlap=False,
            return_vz_final=False,
            shape=shape,
        )
        clear_hbm_cache()
        rn_ovl = elastic3d_dd_npu(
            None,
            None,
            None,
            (10.0, 10.0, 10.0),
            0.001,
            sa,
            sl,
            rl,
            pml_width=10,
            devices=devices,
            use_cache=False,
            overlap=True,
            return_vz_final=False,
            shape=shape,
        )
        clear_hbm_cache()

        speedup = (
            t1 / rn_ovl.compute_seconds
            if (t1 is not None and rn_ovl.compute_seconds > 0.0)
            else None
        )
        gain_pct = (
            (rn_sync.compute_seconds - rn_ovl.compute_seconds)
            / rn_sync.compute_seconds
            * 100.0
            if rn_sync.compute_seconds > 0.0
            else 0.0
        )
        sp_str = (
            f"speedup={speedup:.2f}x"
            if speedup is not None
            else f"exceeds single-card HBM ({rn_ovl.total_device_bytes / 1e9:.2f}GB total)"
        )
        print(
            f"{str(shape):18s} {shots}s nt={nt:2d} | {s1:28s} | "
            f"{ndev}N-sync={rn_sync.compute_seconds:.4f}s "
            f"(halo={rn_sync.halo_comm_seconds:.4f}s) | "
            f"{ndev}N-ovl={rn_ovl.compute_seconds:.4f}s ({gain_pct:+.1f}%) | {sp_str}",
            flush=True,
        )
        rows.append(
            {
                "shape": list(shape),
                "shots": shots,
                "nt": nt,
                "single_compute_s": t1,
                "single_device_bytes": single_bytes,
                "single_error": single_error,
                "dd_sync_compute_s": rn_sync.compute_seconds,
                "dd_sync_halo_s": rn_sync.halo_comm_seconds,
                "dd_overlap_compute_s": rn_ovl.compute_seconds,
                "dd_overlap_halo_s": rn_ovl.halo_comm_seconds,
                "overlap_gain_pct": gain_pct,
                "speedup": speedup,
                "total_device_bytes": rn_ovl.total_device_bytes,
                "p2p_enabled": bool(rn_ovl.p2p_enabled),
            }
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify and benchmark native multi-NPU P2P 3D elastic Z-slab domain "
            "decomposition across Atlas A2 (910B), A3 (910_93 / 910C), and A5 "
            "(950PR / 950DT) devices."
        )
    )
    parser.add_argument(
        "--devices",
        default="0,1",
        help="Comma-separated unique NPU device IDs (default: 0,1; e.g. 0,1,2,3 or 0..7).",
    )
    parser.add_argument(
        "--label",
        default="unknown",
        help="Hardware label recorded in output metadata (e.g. 910B2, 910C, 950PR, 950DT).",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip multi-NPU vs single-card numerical parity verification.",
    )
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Skip persistent HBM slab cache cold-vs-warm microbenchmark.",
    )
    parser.add_argument(
        "--skip-scaling",
        action="store_true",
        help="Skip domain-decomposition scaling and large-model sweep.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for deterministic pure-ASCII JSON report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    devices = _parse_devices(parser, args.devices)
    report = {
        "benchmark": "dd_elastic3d_npu",
        "label": args.label,
        "devices": devices,
        "world_size": len(devices),
        "metadata": environment_metadata(device=devices[0], query_device=True),
        "parity": None,
        "cache": None,
        "scaling": [],
    }
    if not args.skip_parity:
        report["parity"] = run_parity(devices)
    if not args.skip_cache:
        report["cache"] = bench_persistent_cache(devices, args.label)
    if not args.skip_scaling:
        report["scaling"] = bench_domain_scaling(devices, args.label)
    if args.json_out:
        out_path = write_json(args.json_out, report)
        print(f"Wrote JSON report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
