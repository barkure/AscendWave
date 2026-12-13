#!/usr/bin/env python3
"""Verify HybridParallelPool across shot_groups x domain_size topologies on Ascend NPUs.

Portable across Atlas A2 (Ascend 910B, DAV_2201), Atlas A3 (Ascend 910_93 / 910C,
DAV_2201), and Atlas A5 (Ascend 950PR / 950DT, DAV_3510). Supports general 2D
factorizations (1x1, 2x1, 1x2, 4x1, 2x2, 1x4, 8x1, 4x2, 2x4, 1x8, etc.).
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


def _parse_devices(parser: argparse.ArgumentParser, raw: str) -> list[int]:
    try:
        devs = parse_int_tuple(raw, min_value=0)
    except ValueError as exc:
        parser.error(f"invalid --devices: {exc}")
    if len(set(devs)) != len(devs):
        parser.error(f"--devices must not contain duplicate IDs: {list(devs)}")
    return list(devs)


def _parse_domain_sizes(
    parser: argparse.ArgumentParser, raw: str | None, world_size: int
) -> list[int]:
    if raw is None:
        return [d for d in range(1, world_size + 1) if world_size % d == 0]
    try:
        values = list(dict.fromkeys(parse_int_tuple(raw, min_value=1)))
    except ValueError as exc:
        parser.error(f"invalid --domain-sizes: {exc}")
    invalid = [d for d in values if world_size % d != 0]
    if invalid:
        parser.error(
            f"--domain-sizes {invalid} do not evenly divide len(devices)={world_size}"
        )
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify and time HybridParallelPool across shot_groups x domain_size "
            "topologies on Atlas A2 (910B), A3 (910_93 / 910C), and A5 "
            "(950PR / 950DT) NPUs."
        )
    )
    parser.add_argument(
        "--devices",
        default="0,1",
        help="Comma-separated unique NPU device IDs (default: 0,1; e.g. 0,1,2,3 or 0..7).",
    )
    parser.add_argument(
        "--domain-sizes",
        default=None,
        help="Comma-separated domain-decomposition sizes dividing len(devices) (default: all divisors).",
    )
    parser.add_argument(
        "--backend",
        choices=("hccl", "shm", "host"),
        default="hccl",
        help="Inter-shot-group gradient reduction backend (default: hccl).",
    )
    parser.add_argument(
        "--label",
        default="unknown",
        help="Hardware label recorded in output metadata (e.g. 910B2, 910C, 950PR, 950DT).",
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
    ndev = len(devices)
    base_dev = devices[0]
    domain_sizes = _parse_domain_sizes(parser, args.domain_sizes, ndev)

    ensure_repo_paths()
    from ascendwave import elastic3d, maxwell3d, ricker, scalar3d, vp_vs_rho_to_lame
    from ascendwave.hybrid import HybridParallelPool

    print(
        f"=== HybridParallelPool Verification ({ndev}x {args.label}, "
        f"devices={devices}, domain_sizes={domain_sizes}, backend={args.backend}) ===",
        flush=True,
    )
    nz = max(24, 4 * max(domain_sizes) + 8)
    shape = (nz, 20, 20)
    shots = max(4, ndev)
    nt, dt = 24, 0.001
    rng = np.random.default_rng(9)
    vp = (2200.0 + 300.0 * rng.random(shape)).astype(np.float32)
    vs = (1200.0 + 200.0 * rng.random(shape)).astype(np.float32)
    rho = (2000.0 + 200.0 * rng.random(shape)).astype(np.float32)
    lamb, mu, b = vp_vs_rho_to_lame(vp, vs, rho)
    wav = ricker(25.0, nt, dt)
    sa = np.broadcast_to(wav[None, None, :], (shots, 1, nt)).copy()
    sl = np.stack(
        [
            np.linspace(4, nz - 5, shots, dtype=np.int64),
            np.full(shots, 10, dtype=np.int64),
            np.where(np.arange(shots) % 2 == 0, 8, 12).astype(np.int64),
        ],
        axis=1,
    )[:, None, :]
    nrec = max(2, max(domain_sizes) * 2)
    rec_pts = np.stack(
        [
            np.linspace(3, nz - 4, nrec, dtype=np.int64),
            np.full(nrec, 10, dtype=np.int64),
            np.linspace(8, 12, nrec, dtype=np.int64),
        ],
        axis=1,
    )
    rl = np.broadcast_to(rec_pts[None, :, :], (shots, nrec, 3)).copy()
    grec = rng.standard_normal((shots, nrec, nt)).astype(np.float32)

    with elastic3d(
        lamb,
        mu,
        b,
        (10.0, 10.0, 10.0),
        dt,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=4,
        requires_grad=True,
        checkpoint_interval=0,
        device=base_dev,
    ) as ref:
        g_ref = ref.backward(grec)
        rec_ref = np.asarray(ref.receivers).copy()

    results: list[dict] = []
    kw_e = {
        "grid_spacing": (10.0, 10.0, 10.0),
        "dt": dt,
        "source_amplitudes": sa,
        "source_locations": sl,
        "receiver_locations": rl,
        "pml_width": 4,
        "checkpoint_interval": 8,
    }
    for dsize in domain_sizes:
        with HybridParallelPool(devices, domain_size=dsize, backend=args.backend) as pool:
            res = pool.run("elastic3d", (lamb, mu, b), kw_e, receiver_gradient=grec)
            np.testing.assert_allclose(res.receivers, rec_ref, rtol=1e-4, atol=1e-5)
            rels: dict[str, float] = {}
            for name in ("lamb", "mu", "buoyancy", "source_amplitudes"):
                actual = getattr(res.gradients, name)
                expected = getattr(g_ref, name)
                rel = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
                assert rel < 1e-4, f"domain_size={dsize} {name} rel={rel:.2e}"
                rels[name] = rel
            print(
                f"PASSED elastic3d FWI ({pool.shot_groups}x{pool.domain_size}, "
                f"reduce={res.reduce_mode}) | wall={res.wall_seconds:.4f}s "
                f"comp={res.compute_seconds:.4f}s comm={res.comm_seconds:.4f}s",
                flush=True,
            )
            results.append(
                {
                    "solver": "elastic3d",
                    "mode": "fwdbwd",
                    "shot_groups": pool.shot_groups,
                    "domain_size": pool.domain_size,
                    "reduce_mode": res.reduce_mode,
                    "wall_seconds": res.wall_seconds,
                    "compute_seconds": res.compute_seconds,
                    "comm_seconds": res.comm_seconds,
                    "rel_l2": rels,
                    "passed": True,
                }
            )

    eps = (2.0 + 1.0 * rng.random(shape)).astype(np.float32)
    sig = (0.001 + 0.001 * rng.random(shape)).astype(np.float32)
    dt_m = 1e-11
    sa_m = np.broadcast_to(ricker(2.5e9, 16, dt_m)[None, None, :], (shots, 1, 16)).copy()
    with maxwell3d(
        eps,
        sig,
        (0.01, 0.01, 0.01),
        dt_m,
        source_locations=sl,
        receiver_locations=rl,
        source_amplitudes=sa_m,
        pml_width=4,
        device=base_dev,
    ) as ref_m:
        rec_ref_m = np.asarray(ref_m.receivers).copy()

    with scalar3d(
        vp,
        (10.0, 10.0, 10.0),
        dt,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        accuracy=4,
        pml_width=4,
        device=base_dev,
    ) as ref_s:
        rec_ref_s = np.asarray(ref_s.receivers).copy()

    fwd_dsize = max(domain_sizes)
    with HybridParallelPool(devices, domain_size=fwd_dsize, backend=args.backend) as pool:
        rm = pool.run(
            "maxwell3d",
            (eps, sig),
            {
                "grid_spacing": (0.01, 0.01, 0.01),
                "dt": dt_m,
                "source_amplitudes": sa_m,
                "source_locations": sl,
                "receiver_locations": rl,
                "pml_width": 4,
            },
        )
        np.testing.assert_allclose(rm.receivers, rec_ref_m, rtol=1e-4, atol=1e-6)
        print(
            f"PASSED maxwell3d ({pool.shot_groups}x{pool.domain_size}) | "
            f"wall={rm.wall_seconds:.4f}s",
            flush=True,
        )
        results.append(
            {
                "solver": "maxwell3d",
                "mode": "fwd",
                "shot_groups": pool.shot_groups,
                "domain_size": pool.domain_size,
                "reduce_mode": rm.reduce_mode,
                "wall_seconds": rm.wall_seconds,
                "compute_seconds": rm.compute_seconds,
                "comm_seconds": rm.comm_seconds,
                "passed": True,
            }
        )

        rs = pool.run(
            "scalar3d",
            (vp,),
            {
                "grid_spacing": (10.0, 10.0, 10.0),
                "dt": dt,
                "source_amplitudes": sa,
                "source_locations": sl,
                "receiver_locations": rl,
                "accuracy": 4,
                "pml_width": 4,
            },
        )
        np.testing.assert_allclose(rs.receivers, rec_ref_s, rtol=1e-4, atol=1e-6)
        print(
            f"PASSED scalar3d ({pool.shot_groups}x{pool.domain_size}) | "
            f"wall={rs.wall_seconds:.4f}s",
            flush=True,
        )
        results.append(
            {
                "solver": "scalar3d",
                "mode": "fwd",
                "shot_groups": pool.shot_groups,
                "domain_size": pool.domain_size,
                "reduce_mode": rs.reduce_mode,
                "wall_seconds": rs.wall_seconds,
                "compute_seconds": rs.compute_seconds,
                "comm_seconds": rs.comm_seconds,
                "passed": True,
            }
        )

    if args.json_out:
        report = {
            "benchmark": "hybrid_parallel_npu",
            "label": args.label,
            "devices": devices,
            "world_size": ndev,
            "domain_sizes": domain_sizes,
            "backend": args.backend,
            "shape": list(shape),
            "shots": shots,
            "metadata": environment_metadata(device=base_dev, query_device=True),
            "results": results,
        }
        out_path = write_json(args.json_out, report)
        print(f"Wrote JSON report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
