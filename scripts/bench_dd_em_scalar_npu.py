#!/usr/bin/env python3
"""Verify and benchmark multi-NPU P2P 3D Z-slab DD for maxwell3d and scalar3d.

Portable across Ascend NPU families including Atlas A2 (Ascend 910B, DAV_2201),
Atlas A3 (Ascend 910_93 / 910C, DAV_2201), and Atlas A5 (Ascend 950PR / 950DT,
DAV_3510). Supports arbitrary device counts via ``--devices``.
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
    parse_solvers,
    write_json,
)

DD_SOLVERS = ("maxwell3d", "scalar3d")
DEFAULT_CASES = {
    "maxwell3d": (
        ((256, 256, 256), 2, 50, 6, 0.01, 1e-11),
        ((400, 400, 400), 1, 50, 6, 0.01, 1e-11),
        ((600, 600, 600), 1, 30, 6, 0.01, 1e-11),
        ((1260, 1260, 1260), 1, 15, 6, 0.01, 1e-11),
    ),
    "scalar3d": (
        ((256, 256, 256), 2, 50, 10, 10.0, 0.001),
        ((400, 400, 400), 1, 50, 10, 10.0, 0.001),
        ((600, 600, 600), 1, 30, 10, 10.0, 0.001),
        ((1000, 1000, 1000), 1, 20, 10, 10.0, 0.001),
    ),
}


def _parse_devices(parser: argparse.ArgumentParser, raw: str) -> list[int]:
    try:
        devs = parse_int_tuple(raw, min_value=0)
    except ValueError as exc:
        parser.error(f"invalid --devices: {exc}")
    if len(set(devs)) != len(devs):
        parser.error(f"--devices must not contain duplicate IDs: {list(devs)}")
    return list(devs)


def run_maxwell3d_parity(devices: list[int]) -> list[dict]:
    """Verify multi-NPU maxwell3d Z-slab DD against single-card maxwell3d."""
    ensure_repo_paths()
    from ascendwave import maxwell3d, ricker
    from ascendwave.domain_decomp import maxwell3d_dd_npu

    ndev = len(devices)
    base_dev = devices[0]
    nz = max(24, 3 * ndev + 10)
    shape = (nz, 20, 20)
    shots = max(2, min(ndev, 4))
    nt, dt = 20, 1e-11
    rng = np.random.default_rng(42)
    eps = (2.0 + 1.5 * rng.random(shape)).astype(np.float32)
    sig = (0.001 + 0.002 * rng.random(shape)).astype(np.float32)
    wav = ricker(2.5e9, nt, dt)
    sa = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    sl = np.stack(
        [
            np.linspace(4, nz - 5, shots, dtype=np.int64),
            np.full(shots, 10, dtype=np.int64),
            np.linspace(8, 12, shots, dtype=np.int64),
        ],
        axis=1,
    )[:, None, :]
    nrec = max(4, ndev * 2)
    rec_pts = np.stack(
        [
            np.linspace(3, nz - 4, nrec, dtype=np.int64),
            np.full(nrec, 10, dtype=np.int64),
            np.linspace(8, 12, nrec, dtype=np.int64),
        ],
        axis=1,
    )
    rl = np.broadcast_to(rec_pts[None, :, :], (shots, nrec, 3)).copy()

    print(
        f"=== Maxwell3D Parity: {ndev}-NPU P2P DD (devices={devices}) "
        f"vs 1-NPU (device={base_dev}) ===",
        flush=True,
    )
    with maxwell3d(
        eps,
        sig,
        (0.01, 0.01, 0.01),
        dt,
        source_locations=sl,
        receiver_locations=rl,
        source_amplitudes=sa,
        pml_width=4,
        device=base_dev,
    ) as ref:
        ref_rec = np.asarray(ref.receivers).copy()
        ref_ez = np.asarray(ref.ez_final).copy()

    rows: list[dict] = []
    for ovl in (False, True):
        dd = maxwell3d_dd_npu(
            eps,
            sig,
            (0.01, 0.01, 0.01),
            dt,
            sa,
            sl,
            rl,
            pml_width=4,
            devices=devices,
            use_cache=False,
            overlap=ovl,
            return_ez_final=True,
        )
        np.testing.assert_allclose(dd.receivers, ref_rec, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(dd.ez_final, ref_ez, rtol=1e-4, atol=1e-6)
        max_rec_err = float(np.max(np.abs(dd.receivers - ref_rec)))
        max_ez_err = float(np.max(np.abs(dd.ez_final - ref_ez)))
        print(
            f"PASSED Maxwell3D (overlap={ovl})! P2P={dd.p2p_enabled} "
            f"max_rec_err={max_rec_err:.2e} max_ez_err={max_ez_err:.2e}",
            flush=True,
        )
        rows.append(
            {
                "solver": "maxwell3d",
                "overlap": ovl,
                "passed": True,
                "shape": list(shape),
                "p2p_enabled": bool(dd.p2p_enabled),
                "max_rec_err": max_rec_err,
                "max_field_err": max_ez_err,
            }
        )
    return rows


def run_scalar3d_parity(devices: list[int]) -> list[dict]:
    """Verify multi-NPU scalar3d (accuracy=4) Z-slab DD against single-card scalar3d."""
    ensure_repo_paths()
    from ascendwave import ricker, scalar3d
    from ascendwave.domain_decomp import scalar3d_dd_npu

    ndev = len(devices)
    base_dev = devices[0]
    nz = max(32, 4 * ndev + 12)
    shape = (nz, 24, 24)
    shots = max(2, min(ndev, 4))
    nt, dt = 24, 0.001
    rng = np.random.default_rng(77)
    vel = (2200.0 + 400.0 * rng.random(shape)).astype(np.float32)
    wav = ricker(25.0, nt, dt)
    sa = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    sl = np.stack(
        [
            np.linspace(6, nz - 7, shots, dtype=np.int64),
            np.full(shots, 12, dtype=np.int64),
            np.linspace(10, 14, shots, dtype=np.int64),
        ],
        axis=1,
    )[:, None, :]
    nrec = max(4, ndev * 2)
    rec_pts = np.stack(
        [
            np.linspace(5, nz - 6, nrec, dtype=np.int64),
            np.full(nrec, 12, dtype=np.int64),
            np.linspace(10, 14, nrec, dtype=np.int64),
        ],
        axis=1,
    )
    rl = np.broadcast_to(rec_pts[None, :, :], (shots, nrec, 3)).copy()

    print(
        f"\n=== Scalar3D Parity: {ndev}-NPU P2P DD (devices={devices}) "
        f"vs 1-NPU (device={base_dev}, accuracy=4) ===",
        flush=True,
    )
    with scalar3d(
        vel,
        (10.0, 10.0, 10.0),
        dt,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        accuracy=4,
        pml_width=6,
        pml_freq=25.0,
        device=base_dev,
    ) as ref:
        ref_rec = np.asarray(ref.receivers).copy()
        ref_u = np.asarray(ref.wavefield).copy()

    rows: list[dict] = []
    for ovl in (False, True):
        dd = scalar3d_dd_npu(
            vel,
            (10.0, 10.0, 10.0),
            dt,
            sa,
            sl,
            rl,
            pml_width=6,
            pml_freq=25.0,
            devices=devices,
            use_cache=False,
            overlap=ovl,
            return_u_final=True,
        )
        np.testing.assert_allclose(dd.receivers, ref_rec, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(dd.u_final, ref_u, rtol=1e-4, atol=1e-6)
        max_rec_err = float(np.max(np.abs(dd.receivers - ref_rec)))
        max_u_err = float(np.max(np.abs(dd.u_final - ref_u)))
        print(
            f"PASSED Scalar3D (overlap={ovl})! P2P={dd.p2p_enabled} "
            f"max_rec_err={max_rec_err:.2e} max_u_err={max_u_err:.2e}",
            flush=True,
        )
        rows.append(
            {
                "solver": "scalar3d",
                "overlap": ovl,
                "passed": True,
                "shape": list(shape),
                "p2p_enabled": bool(dd.p2p_enabled),
                "max_rec_err": max_rec_err,
                "max_field_err": max_u_err,
            }
        )
    return rows


def bench_scaling(solvers: list[str], devices: list[int], label: str) -> list[dict]:
    """Benchmark 1-NPU baseline vs multi-NPU sync and overlapped DD scaling."""
    ensure_repo_paths()
    from ascendwave import ricker
    from ascendwave.domain_decomp import (
        clear_hbm_cache,
        maxwell3d_dd_npu,
        scalar3d_dd_npu,
    )

    ndev = len(devices)
    base_dev = devices[0]
    fn_map = {"maxwell3d": maxwell3d_dd_npu, "scalar3d": scalar3d_dd_npu}
    print(
        f"\n=== Multi-NPU DD Scaling ({ndev}x {label}, devices={devices}) ===",
        flush=True,
    )
    rows: list[dict] = []
    for name in solvers:
        fn = fn_map[name]
        print(f"\n--- {name} ---", flush=True)
        for shape, shots, nt, pml, h, dt in DEFAULT_CASES[name]:
            wav = ricker(15.0 if name == "scalar3d" else 2e9, nt, dt)
            sa = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
            sl = np.array(
                [[[5, shape[1] // 2, shape[2] // 2]] for _ in range(shots)],
                dtype=np.int64,
            )
            rl = np.broadcast_to(
                np.array([[5, shape[1] // 2, shape[2] // 2]], dtype=np.int64)[None, :, :],
                (shots, 1, 3),
            ).copy()
            kw = {"pml_width": pml, "use_cache": False, "shape": shape}
            if name == "maxwell3d":
                args = (None, None, (h, h, h), dt, sa, sl, rl)
                kw["return_ez_final"] = False
            else:
                args = (None, (h, h, h), dt, sa, sl, rl)
                kw["return_u_final"] = False

            single_bytes = None
            single_error = None
            try:
                clear_hbm_cache()
                r1 = fn(*args, devices=[base_dev], overlap=False, **kw)
                t1 = r1.compute_seconds
                single_bytes = r1.total_device_bytes
                s1 = f"1-NPU={t1:.4f}s ({single_bytes / 1e9:.2f}GB)"
            except Exception as exc:
                t1 = None
                single_error = repr(exc)
                s1 = f"1-NPU=OOM ({type(exc).__name__})"

            clear_hbm_cache()
            rns = fn(*args, devices=devices, overlap=False, **kw)
            clear_hbm_cache()
            rno = fn(*args, devices=devices, overlap=True, **kw)
            clear_hbm_cache()

            gain_pct = (
                (rns.compute_seconds - rno.compute_seconds) / rns.compute_seconds * 100.0
                if rns.compute_seconds > 0.0
                else 0.0
            )
            speedup = (
                t1 / rno.compute_seconds
                if (t1 is not None and rno.compute_seconds > 0.0)
                else None
            )
            sp = (
                f"speedup={speedup:.2f}x"
                if speedup is not None
                else f"exceeds single-card HBM ({rno.total_device_bytes / 1e9:.2f}GB total)"
            )
            print(
                f"{str(shape):18s} {shots}s nt={nt:2d} | {s1:28s} | "
                f"{ndev}N-sync={rns.compute_seconds:.4f}s "
                f"(halo={rns.halo_comm_seconds:.4f}s) | "
                f"{ndev}N-ovl={rno.compute_seconds:.4f}s ({gain_pct:+.1f}%) | {sp}",
                flush=True,
            )
            rows.append(
                {
                    "solver": name,
                    "shape": list(shape),
                    "shots": shots,
                    "nt": nt,
                    "single_compute_s": t1,
                    "single_device_bytes": single_bytes,
                    "single_error": single_error,
                    "dd_sync_compute_s": rns.compute_seconds,
                    "dd_sync_halo_s": rns.halo_comm_seconds,
                    "dd_overlap_compute_s": rno.compute_seconds,
                    "dd_overlap_halo_s": rno.halo_comm_seconds,
                    "overlap_gain_pct": gain_pct,
                    "speedup": speedup,
                    "total_device_bytes": rno.total_device_bytes,
                    "p2p_enabled": bool(rno.p2p_enabled),
                }
            )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify and benchmark native multi-NPU P2P 3D Z-slab domain decomposition "
            "for maxwell3d and scalar3d across Atlas A2 (910B), A3 (910_93 / 910C), "
            "and A5 (950PR / 950DT) devices."
        )
    )
    parser.add_argument(
        "--devices",
        default="0,1",
        help="Comma-separated unique NPU device IDs (default: 0,1; e.g. 0,1,2,3 or 0..7).",
    )
    parser.add_argument(
        "--solvers",
        default="maxwell3d,scalar3d",
        help="Comma-separated solvers from maxwell3d,scalar3d (default: maxwell3d,scalar3d).",
    )
    parser.add_argument(
        "--label",
        default="unknown",
        help="Hardware label recorded in output metadata (e.g. 910B2, 910C, 950PR, 950DT).",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip multi-NPU vs single-card parity verification.",
    )
    parser.add_argument(
        "--skip-scaling",
        action="store_true",
        help="Skip multi-NPU scaling sweep.",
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
    try:
        solvers = parse_solvers(args.solvers, allowed=DD_SOLVERS)
    except ValueError as exc:
        parser.error(str(exc))

    report = {
        "benchmark": "dd_em_scalar_npu",
        "label": args.label,
        "devices": devices,
        "world_size": len(devices),
        "solvers": solvers,
        "metadata": environment_metadata(device=devices[0], query_device=True),
        "parity": [],
        "scaling": [],
    }
    if not args.skip_parity:
        if "maxwell3d" in solvers:
            report["parity"].extend(run_maxwell3d_parity(devices))
        if "scalar3d" in solvers:
            report["parity"].extend(run_scalar3d_parity(devices))
    if not args.skip_scaling:
        report["scaling"] = bench_scaling(solvers, devices, args.label)
    if args.json_out:
        out_path = write_json(args.json_out, report)
        print(f"Wrote JSON report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
