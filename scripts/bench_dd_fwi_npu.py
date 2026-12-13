#!/usr/bin/env python3
"""Verify and benchmark multi-NPU P2P 3D Z-slab checkpointed elastic FWI.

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
    write_json,
)

DEFAULT_FWI_CASES = (
    ((200, 200, 200), 1, 30, 10),
    ((300, 300, 300), 1, 30, 10),
    ((460, 460, 460), 1, 30, 10),
)


def _parse_devices(parser: argparse.ArgumentParser, raw: str) -> list[int]:
    try:
        devs = parse_int_tuple(raw, min_value=0)
    except ValueError as exc:
        parser.error(f"invalid --devices: {exc}")
    if len(set(devs)) != len(devs):
        parser.error(f"--devices must not contain duplicate IDs: {list(devs)}")
    return list(devs)


def run_fwi_parity(devices: list[int]) -> list[dict]:
    """Verify multi-NPU checkpointed elastic3d DD FWI against single-card elastic3d."""
    ensure_repo_paths()
    from ascendwave import elastic3d, ricker, vp_vs_rho_to_lame
    from ascendwave.domain_decomp import elastic3d_dd_fwi_npu

    ndev = len(devices)
    base_dev = devices[0]
    nz = max(24, 4 * ndev + 8)
    shape = (nz, 20, 20)
    shots = max(2, min(ndev, 4))
    nt = 32
    dt = 0.0015
    rng = np.random.default_rng(31)
    vp = (2400.0 + 350.0 * rng.random(shape)).astype(np.float32)
    vs = (1300.0 + 200.0 * rng.random(shape)).astype(np.float32)
    rho = (2000.0 + 250.0 * rng.random(shape)).astype(np.float32)
    lamb, mu, b = vp_vs_rho_to_lame(vp, vs, rho)
    wav = ricker(35.0, nt, dt)
    src_amp = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    src_loc = np.stack(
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
    rec_loc = np.broadcast_to(rec_pts[None, :, :], (shots, nrec, 3)).copy()
    grad_rec = rng.standard_normal((shots, nrec, nt)).astype(np.float32)

    print(
        f"=== 1) Parity: {ndev}-NPU P2P Checkpointed Elastic3D FWI (devices={devices}) "
        f"vs 1-NPU (device={base_dev}) ===",
        flush=True,
    )
    with elastic3d(
        lamb,
        mu,
        b,
        (10.0, 10.0, 10.0),
        dt,
        source_amplitudes=src_amp,
        source_locations=src_loc,
        receiver_locations=rec_loc,
        pml_width=4,
        requires_grad=True,
        checkpoint_interval=0,
        device=base_dev,
    ) as ref:
        g_ref = ref.backward(grad_rec)
        ref_rec = np.asarray(ref.receivers).copy()

    grad_names = ("lamb", "mu", "buoyancy", "source_amplitudes")
    for name in grad_names:
        assert np.linalg.norm(getattr(g_ref, name)) > 0, (
            f"Reference {name} gradient is zero"
        )

    rows: list[dict] = []
    for ckpt in (0, 8):
        for ovl in (False, True):
            dd = elastic3d_dd_fwi_npu(
                lamb,
                mu,
                b,
                (10.0, 10.0, 10.0),
                dt,
                source_amplitudes=src_amp,
                source_locations=src_loc,
                receiver_locations=rec_loc,
                receiver_gradient=grad_rec,
                pml_width=4,
                checkpoint_interval=ckpt,
                devices=devices,
                use_cache=False,
                overlap=ovl,
                return_grads=True,
            )
            g_dd = dd.gradients
            np.testing.assert_allclose(dd.receivers, ref_rec, rtol=1e-4, atol=1e-5)
            rels: dict[str, float] = {}
            for name in grad_names:
                actual = getattr(g_dd, name)
                expected = getattr(g_ref, name)
                rels[name] = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
                assert rels[name] < 1e-4, (
                    f"ckpt={ckpt} ovl={ovl} {name} rel_l2={rels[name]:.3e}"
                )
            print(
                f"PASSED (ckpt={ckpt}, overlap={ovl})! P2P={dd.p2p_enabled} "
                f"rel_l2(lamb)={rels['lamb']:.2e} rel_l2(mu)={rels['mu']:.2e} "
                f"rel_l2(b)={rels['buoyancy']:.2e} rel_l2(src)={rels['source_amplitudes']:.2e}",
                flush=True,
            )
            rows.append(
                {
                    "checkpoint_interval": ckpt,
                    "overlap": ovl,
                    "passed": True,
                    "shape": list(shape),
                    "p2p_enabled": bool(dd.p2p_enabled),
                    "rel_l2": rels,
                }
            )
    return rows


def bench_fwi_scaling(devices: list[int], label: str) -> list[dict]:
    """Benchmark 1-NPU baseline vs multi-NPU sync and overlapped checkpointed FWI."""
    ensure_repo_paths()
    from ascendwave import ricker
    from ascendwave.domain_decomp import clear_hbm_cache, elastic3d_dd_fwi_npu

    ndev = len(devices)
    base_dev = devices[0]
    print(
        f"\n=== 2) Multi-NPU Checkpointed 3D Elastic FWI Scaling "
        f"({ndev}x {label}, devices={devices}) ===",
        flush=True,
    )
    rows: list[dict] = []
    for shape, shots, nt, ckpt in DEFAULT_FWI_CASES:
        wav = ricker(25.0, nt, 0.001)
        sa = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
        sl = np.array(
            [[[5, shape[1] // 2, shape[2] // 2]] for _ in range(shots)], dtype=np.int64
        )
        rl = np.broadcast_to(
            np.array([[5, shape[1] // 2, shape[2] // 2]], dtype=np.int64)[None, :, :],
            (shots, 1, 3),
        ).copy()
        grec = np.ones((shots, 1, nt), dtype=np.float32)

        single_bytes = None
        single_error = None
        try:
            clear_hbm_cache()
            r1 = elastic3d_dd_fwi_npu(
                None,
                None,
                None,
                (10.0, 10.0, 10.0),
                0.001,
                sa,
                sl,
                rl,
                grec,
                pml_width=10,
                checkpoint_interval=ckpt,
                devices=[base_dev],
                use_cache=False,
                overlap=False,
                return_grads=False,
                shape=shape,
            )
            t1 = r1.fwd_seconds + r1.bwd_seconds
            single_bytes = r1.total_device_bytes
            s1 = f"1-NPU={t1:.4f}s ({single_bytes / 1e9:.2f}GB)"
        except Exception as exc:
            t1 = None
            single_error = repr(exc)
            s1 = f"1-NPU=OOM ({type(exc).__name__})"

        clear_hbm_cache()
        rn_sync = elastic3d_dd_fwi_npu(
            None,
            None,
            None,
            (10.0, 10.0, 10.0),
            0.001,
            sa,
            sl,
            rl,
            grec,
            pml_width=10,
            checkpoint_interval=ckpt,
            devices=devices,
            use_cache=False,
            overlap=False,
            return_grads=False,
            shape=shape,
        )
        tn_sync = rn_sync.fwd_seconds + rn_sync.bwd_seconds

        clear_hbm_cache()
        rn_ovl = elastic3d_dd_fwi_npu(
            None,
            None,
            None,
            (10.0, 10.0, 10.0),
            0.001,
            sa,
            sl,
            rl,
            grec,
            pml_width=10,
            checkpoint_interval=ckpt,
            devices=devices,
            use_cache=False,
            overlap=True,
            return_grads=False,
            shape=shape,
        )
        clear_hbm_cache()
        tn_ovl = rn_ovl.fwd_seconds + rn_ovl.bwd_seconds

        gain_pct = (tn_sync - tn_ovl) / tn_sync * 100.0 if tn_sync > 0.0 else 0.0
        speedup = t1 / tn_ovl if (t1 is not None and tn_ovl > 0.0) else None
        sp = (
            f"speedup={speedup:.2f}x"
            if speedup is not None
            else f"exceeds single-card HBM ({rn_ovl.total_device_bytes / 1e9:.2f}GB total)"
        )
        print(
            f"{str(shape):18s} {shots}s nt={nt} ckpt={ckpt} | {s1:28s} | "
            f"{ndev}N-sync={tn_sync:.4f}s (halo={rn_sync.halo_comm_seconds:.3f}s) | "
            f"{ndev}N-ovl={tn_ovl:.4f}s ({gain_pct:+.1f}%) | {sp}",
            flush=True,
        )
        rows.append(
            {
                "shape": list(shape),
                "shots": shots,
                "nt": nt,
                "checkpoint_interval": ckpt,
                "single_total_s": t1,
                "single_device_bytes": single_bytes,
                "single_error": single_error,
                "dd_sync_fwd_s": rn_sync.fwd_seconds,
                "dd_sync_bwd_s": rn_sync.bwd_seconds,
                "dd_sync_total_s": tn_sync,
                "dd_sync_halo_s": rn_sync.halo_comm_seconds,
                "dd_overlap_fwd_s": rn_ovl.fwd_seconds,
                "dd_overlap_bwd_s": rn_ovl.bwd_seconds,
                "dd_overlap_total_s": tn_ovl,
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
            "Verify and benchmark native multi-NPU P2P 3D Z-slab checkpointed "
            "elastic FWI across Atlas A2 (910B), A3 (910_93 / 910C), and A5 "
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
        help="Skip multi-NPU vs single-card FWI gradient parity verification.",
    )
    parser.add_argument(
        "--skip-scaling",
        action="store_true",
        help="Skip multi-NPU FWI scaling sweep.",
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
        "benchmark": "dd_elastic3d_fwi_npu",
        "label": args.label,
        "devices": devices,
        "world_size": len(devices),
        "metadata": environment_metadata(device=devices[0], query_device=True),
        "parity": [],
        "scaling": [],
    }
    if not args.skip_parity:
        report["parity"] = run_fwi_parity(devices)
    if not args.skip_scaling:
        report["scaling"] = bench_fwi_scaling(devices, args.label)
    if args.json_out:
        out_path = write_json(args.json_out, report)
        print(f"Wrote JSON report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
