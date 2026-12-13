"""Shared helpers for AscendWave verification and benchmark CLI scripts."""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from math import ceil, prod, sqrt
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
TESTS_DIR = REPO_ROOT / "tests"

SOLVERS_2D = ("scalar2d", "maxwell2d", "elastic2d")
SOLVERS_3D = ("scalar3d", "maxwell3d", "elastic3d")
ALL_SOLVERS = SOLVERS_2D + SOLVERS_3D

SOLVER_NDIM = {
    "scalar2d": 2,
    "maxwell2d": 2,
    "elastic2d": 2,
    "scalar3d": 3,
    "maxwell3d": 3,
    "elastic3d": 3,
}

SOLVER_MATERIAL_PARAMS = {
    "scalar2d": ("velocity",),
    "scalar3d": ("velocity",),
    "maxwell2d": ("epsilon_r", "sigma"),
    "maxwell3d": ("epsilon_r", "sigma"),
    "elastic2d": ("lamb", "mu", "buoyancy"),
    "elastic3d": ("lamb", "mu", "buoyancy"),
}

DEFAULT_ADJOINT_SHAPES = {
    "scalar2d": (20, 20),
    "maxwell2d": (20, 20),
    "elastic2d": (20, 20),
    "scalar3d": (12, 12, 12),
    "maxwell3d": (12, 12, 12),
    "elastic3d": (12, 12, 12),
}

RELEVANT_ENV_VARS = (
    "ASCEND_HOME_PATH",
    "ASCENDWAVE_ARCH",
    "ASCENDWAVE_NUM_AIV",
    "ASCENDWAVE_UB_BYTES",
    "ASCEND_RT_VISIBLE_DEVICES",
)

# Minimum ideal-cache FP32 field reads plus writes per padded cell-step.
# Used solely for transparent algorithmic streaming-traffic estimates.
ALGORITHMIC_STENCIL_FIELDS = {
    "scalar2d": {
        "fwd_fields": 13,
        "bwd_fields": 16,
        "description": "6 state read, 5 state write, 2 coeff read (fwd); adjoint + grad accum (bwd)",
    },
    "scalar3d": {
        "fwd_fields": 17,
        "bwd_fields": 20,
        "description": "8 state read, 7 state write, 2 coeff read (fwd); adjoint + grad accum (bwd)",
    },
    "maxwell2d": {
        "fwd_fields": 16,
        "bwd_fields": 20,
        "description": "7 state read, 7 state write, 2 coeff read (fwd); adjoint + 2 hist + 2 grad (bwd)",
    },
    "maxwell3d": {
        "fwd_fields": 14,
        "bwd_fields": 22,
        "description": "6 state read, 6 state write, 2 coeff read (fwd); adjoint + 6 hist + 2 grad (bwd)",
    },
    "elastic2d": {
        "fwd_fields": 31,
        "bwd_fields": 41,
        "description": "13 state read, 13 state write, 5 coeff read (fwd); adjoint + 5 hist + 5 grad (bwd)",
    },
    "elastic3d": {
        "fwd_fields": 26,
        "bwd_fields": 43,
        "description": "9 state read, 9 state write, 8 coeff read (fwd); adjoint + 9 hist + 8 grad (bwd)",
    },
}

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi
C0 = 1.0 / sqrt(MU0 * EPS0)
GIB = 1024 ** 3


def ensure_repo_paths(*, include_tests: bool = False) -> None:
    """Prepend local src/ (and optionally tests/) so scripts run from any cwd."""
    src_str = str(SRC_DIR)
    if SRC_DIR.is_dir() and src_str not in sys.path:
        sys.path.insert(0, src_str)
    if include_tests:
        tests_str = str(TESTS_DIR)
        if TESTS_DIR.is_dir() and tests_str not in sys.path:
            sys.path.insert(0, tests_str)


def _to_jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return str(value)


def _git_head() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    head = proc.stdout.strip()
    return head or None


def _safe_device_snapshot(device: int) -> dict:
    """Query ascendwave.common.runtime defensively without failing off-device."""
    snapshot = {
        "device_count": None,
        "device_free_memory_bytes": None,
        "device_info": None,
    }
    try:
        ensure_repo_paths()
        from ascendwave.common import runtime
    except Exception:
        return snapshot

    count_fn = getattr(runtime, "device_count", None)
    if callable(count_fn):
        try:
            snapshot["device_count"] = int(count_fn())
        except Exception:
            snapshot["device_count"] = None

    free_fn = getattr(runtime, "device_free_memory", None)
    if callable(free_fn):
        try:
            free_val = free_fn(int(device))
            snapshot["device_free_memory_bytes"] = (
                None if free_val is None else int(free_val)
            )
        except Exception:
            snapshot["device_free_memory_bytes"] = None

    info_fn = getattr(runtime, "device_info", None)
    if callable(info_fn):
        try:
            params = inspect.signature(info_fn).parameters
            raw_info = info_fn(int(device)) if len(params) >= 1 else info_fn()
            snapshot["device_info"] = _to_jsonable(raw_info)
        except TypeError:
            try:
                snapshot["device_info"] = _to_jsonable(info_fn())
            except Exception:
                snapshot["device_info"] = None
        except Exception:
            snapshot["device_info"] = None
    return snapshot


def environment_metadata(*, device: int = 0, query_device: bool = True) -> dict:
    """Capture host, software, environment variable, and optional NPU metadata."""
    meta = {
        "timestamp_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "git_head": _git_head(),
        "env": {key: os.environ.get(key) for key in RELEVANT_ENV_VARS},
    }
    if query_device:
        meta.update(_safe_device_snapshot(device))
    else:
        meta["device_count"] = None
        meta["device_free_memory_bytes"] = None
        meta["device_info"] = None
    return meta


def summarize_timings(samples) -> dict:
    """Return summary timing statistics in seconds for a non-empty sample sequence."""
    arr = np.asarray(list(samples), dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("samples must be a non-empty 1D sequence of finite numbers")
    return {
        "count": int(arr.size),
        "median_s": float(np.median(arr)),
        "min_s": float(np.min(arr)),
        "max_s": float(np.max(arr)),
        "mean_s": float(np.mean(arr)),
        "std_s": float(np.std(arr, ddof=0)),
    }


def write_json(path: str | Path, payload: dict) -> Path:
    """Write deterministic pure-ASCII JSON, creating parent directories if needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_to_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=True)
    out_path.write_text(text + "\n", encoding="ascii")
    return out_path


def parse_solvers(raw: str, *, allowed=ALL_SOLVERS) -> list[str]:
    """Parse a comma-separated solver selector (or 'all')."""
    text = raw.strip().lower()
    if text == "all":
        return list(allowed)
    items = [part.strip().lower() for part in text.split(",") if part.strip()]
    if not items:
        raise ValueError("solver list must not be empty")
    unknown = [name for name in items if name not in allowed]
    if unknown:
        raise ValueError(
            f"unsupported solver(s): {', '.join(unknown)}; expected subset of {', '.join(allowed)}"
        )
    deduped = []
    for name in items:
        if name not in deduped:
            deduped.append(name)
    return deduped


def parse_int_tuple(raw: str, *, expected_len: int | None = None, min_value: int = 1) -> tuple[int, ...]:
    """Parse comma-separated positive integers."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"expected comma-separated integers, got {raw!r}")
    values = tuple(int(part) for part in parts)
    if expected_len is not None and len(values) != expected_len:
        raise ValueError(
            f"expected {expected_len} integer(s), got {len(values)} in {raw!r}"
        )
    if any(v < min_value for v in values):
        raise ValueError(f"all values in {raw!r} must be >= {min_value}")
    return values


def format_ascii_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a compact pure-ASCII grid table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    lines = [sep, header_line, sep]
    for row in rows:
        lines.append(
            "| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |"
        )
    lines.append(sep)
    return "\n".join(lines)


def _surface_coords_2d(shape: tuple[int, int], depth: int, count: int, margin: int) -> np.ndarray:
    _, nx = shape
    lo = min(margin, nx - 1)
    hi = max(lo, nx - 1 - margin)
    xs = np.linspace(lo, hi, count, dtype=np.int32)
    ys = np.full(count, int(np.clip(depth, 0, shape[0] - 1)), dtype=np.int32)
    return np.stack([ys, xs], axis=-1)


def _surface_coords_3d(
    shape: tuple[int, int, int], depth: int, count: int, margin: int
) -> np.ndarray:
    nz, ny, nx = shape
    ylo, yhi = min(margin, ny - 1), max(min(margin, ny - 1), ny - 1 - margin)
    xlo, xhi = min(margin, nx - 1), max(min(margin, nx - 1), nx - 1 - margin)
    span_y = max(yhi - ylo + 1, 1)
    span_x = max(xhi - xlo + 1, 1)
    gy = max(1, int(ceil(sqrt(count * span_y / span_x))))
    gx = max(1, int(ceil(count / gy)))
    ys = np.linspace(ylo, yhi, gy, dtype=np.int32)
    xs = np.linspace(xlo, xhi, gx, dtype=np.int32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    pts = np.stack(
        [
            np.full(yy.size, int(np.clip(depth, 0, nz - 1)), dtype=np.int32),
            yy.ravel(),
            xx.ravel(),
        ],
        axis=-1,
    )
    return np.ascontiguousarray(pts[:count])


def _compact_geometry(
    solver: str, shape: tuple[int, ...], shots: int, n_receivers: int
) -> tuple[np.ndarray, np.ndarray]:
    """Place compact nonzero-offset sources and receivers inside the unclipped layer."""
    nd = len(shape)
    split = shape[0] // 2
    if solver in ("maxwell2d", "maxwell3d"):
        anchor_d = int(np.clip(split + 2, 1, shape[0] - 2))
        d_lo, d_hi = min(split, shape[0] - 2), shape[0] - 2
    else:
        anchor_d = int(np.clip(split - 2, 1, shape[0] - 2))
        d_lo, d_hi = 1, max(1, split - 1)

    centers = [anchor_d] + [n // 2 for n in shape[1:]]
    src = np.empty((shots, 1, nd), dtype=np.int32)
    rec = np.empty((shots, n_receivers, nd), dtype=np.int32)

    if nd == 2:
        offsets = [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
            (0, 2),
            (0, -2),
        ]
    else:
        offsets = [
            (0, 0, 1),
            (0, 1, 0),
            (1, 0, 0),
            (0, 0, -1),
            (0, -1, 0),
            (-1, 0, 0),
            (0, 1, 1),
            (1, 0, 1),
            (1, 1, 0),
            (0, -1, 1),
        ]

    for s in range(shots):
        shift = (s % 2) if shape[-1] >= 7 else 0
        s_coord = list(centers)
        s_coord[-1] = int(np.clip(centers[-1] + shift, 1, shape[-1] - 2))
        src[s, 0] = s_coord
        for r in range(n_receivers):
            off = offsets[r % len(offsets)]
            rc = [s_coord[i] + off[i] for i in range(nd)]
            rc[0] = int(np.clip(rc[0], d_lo, d_hi))
            for axis in range(1, nd):
                rc[axis] = int(np.clip(rc[axis], 1, shape[axis] - 2))
            rec[s, r] = rc
    return src, rec


def build_two_layer_fixture(
    solver: str,
    shape: tuple[int, ...] | None = None,
    *,
    shots: int = 1,
    n_receivers: int | None = None,
    nt: int = 12,
    pml_width: int | None = None,
    dtype=np.float32,
    compact_geometry: bool = False,
) -> dict:
    """Build a synthetic CFL-stable two-layer fixture for any AscendWave solver."""
    ensure_repo_paths()
    from ascendwave.elastic import vp_vs_rho_to_lame
    from ascendwave.wavelets import ricker

    if solver not in SOLVER_NDIM:
        raise ValueError(f"unknown solver: {solver!r}")
    nd = SOLVER_NDIM[solver]
    shape = DEFAULT_ADJOINT_SHAPES[solver] if shape is None else tuple(int(x) for x in shape)
    if len(shape) != nd or min(shape) < 5:
        raise ValueError(f"{solver} requires a {nd}D shape with every dimension >= 5, got {shape}")
    if shots < 1 or nt < 1:
        raise ValueError("shots and nt must be positive integers")

    if pml_width is None:
        if compact_geometry:
            pml_width = 4 if nd == 2 or solver == "scalar3d" else 3
        else:
            pml_width = 10 if nd == 2 or solver == "scalar3d" else 6
    if pml_width < 0:
        raise ValueError("pml_width must be nonnegative")

    if n_receivers is None:
        n_receivers = 4 if compact_geometry else max(4, min(shape[-1], 32))
    if n_receivers < 1:
        raise ValueError("n_receivers must be a positive integer")

    split = shape[0] // 2
    np_dtype = np.dtype(dtype).type
    extra: dict = {}

    if solver in ("scalar2d", "scalar3d"):
        spacing = (10.0,) * nd
        v = np.full(shape, 2000.0, dtype=np_dtype)
        v[split:] = np_dtype(3000.0)
        vmax = 3000.0
        inv_norm = sqrt(sum(1.0 / (h * h) for h in spacing))
        cfl = 0.6 / (vmax * inv_norm)
        dt = float(0.75 * cfl)
        freq = 20.0
        params = {"velocity": v}
        extra.update(
            {
                "accuracy": 2,
                "pml_freq": freq,
                "max_velocity": float(vmax * 1.25),
                "frequency": freq,
                "cfl_limit": float(cfl),
            }
        )
    elif solver in ("maxwell2d", "maxwell3d"):
        spacing = (0.05,) * nd
        eps_r = np.full(shape, 4.0, dtype=np_dtype)
        eps_r[split:] = np_dtype(9.0)
        sigma = np.full(shape, 0.002, dtype=np_dtype)
        sigma[split:] = np_dtype(0.01)
        vmax = C0 / sqrt(4.0)
        inv_norm = sqrt(sum(1.0 / (h * h) for h in spacing))
        cfl = 1.0 / (vmax * inv_norm)
        dt = float(0.6 * cfl)
        freq = 1.0e8
        params = {"epsilon_r": eps_r, "sigma": sigma}
        extra.update({"pml_freq": freq, "frequency": freq, "cfl_limit": float(cfl)})
    else:
        spacing = (10.0,) * nd
        vp = np.full(shape, 2000.0, dtype=np.float64)
        vs = np.full(shape, 1150.0, dtype=np.float64)
        rho = np.full(shape, 2000.0, dtype=np.float64)
        vp[split:] = 3000.0
        vs[split:] = 1730.0
        rho[split:] = 2300.0
        lamb, mu, buoyancy = vp_vs_rho_to_lame(vp, vs, rho, dtype=np_dtype)
        inv_norm = sqrt(sum(1.0 / (h * h) for h in spacing))
        # 4th-order staggered-grid operator norm factor is |9/8| + |-1/24| = 7/6.
        cfl = (6.0 / 7.0) / (3000.0 * inv_norm)
        dt = float(0.55 * cfl)
        freq = 15.0
        params = {"lamb": lamb, "mu": mu, "buoyancy": buoyancy}
        extra.update(
            {
                "pml_freq": freq,
                "frequency": freq,
                "cfl_limit": float(cfl),
                "vp_max": 3000.0,
            }
        )

    if compact_geometry:
        src_loc, rec_loc = _compact_geometry(solver, shape, shots, n_receivers)
        peak_time = min(1.5 / freq, 0.25 * nt * dt)
    else:
        depth = min(2, shape[0] - 1)
        if nd == 2:
            src_pts = _surface_coords_2d(shape, depth, shots, margin=1)
            rec_pts = _surface_coords_2d(shape, depth, n_receivers, margin=0)
        else:
            src_pts = _surface_coords_3d(shape, depth, shots, margin=1)
            rec_pts = _surface_coords_3d(shape, depth, n_receivers, margin=0)
        src_loc = np.ascontiguousarray(src_pts[:, None, :])
        rec_loc = np.ascontiguousarray(np.broadcast_to(rec_pts[None, :, :], (shots, n_receivers, nd)).copy())
        peak_time = None

    wave = ricker(freq, nt, dt, peak_time=peak_time).astype(np_dtype)
    amplitudes = np.ascontiguousarray(np.broadcast_to(wave[None, None, :], (shots, 1, nt)).copy())

    return {
        "solver": solver,
        "ndim": nd,
        "shape": shape,
        "grid_spacing": spacing,
        "dt": dt,
        "nt": int(nt),
        "shots": int(shots),
        "n_receivers": int(n_receivers),
        "pml_width": int(pml_width),
        "dtype": str(np.dtype(np_dtype)),
        "params": params,
        "source_locations": src_loc,
        "receiver_locations": rec_loc,
        "source_amplitudes": amplitudes,
        "extra": extra,
    }


def make_checkpoint_plan(
    solver: str,
    shape: tuple[int, ...],
    shots: int,
    n_receivers: int,
    nt: int,
    pml_width: int,
    *,
    requires_grad: bool,
    checkpoint_interval: int | None = None,
    budget_bytes: int | None = None,
    reserve_bytes: int = 0,
    n_sources: int = 1,
    accuracy: int = 2,
    receiver_stride: int = 1,
    sample_steps: int = 1,
    itemsize: int = 4,
):
    """Return (grid, halo, state_bytes, forward_est_bytes, CheckpointPlan | None)."""
    ensure_repo_paths()
    from ascendwave.common.checkpoint import (
        SCALAR2D_CHECKPOINT_FIELDS,
        SCALAR2D_LIVE_FIELDS,
        plan_checkpoint,
    )
    from ascendwave.common.fd import validate_accuracy
    from ascendwave.common.grid2d import Grid2D, profile_layout
    from ascendwave.common.grid3d import Grid3D

    if solver not in SOLVER_NDIM:
        raise ValueError(f"unknown solver: {solver!r}")
    nd = SOLVER_NDIM[solver]
    shape = tuple(int(x) for x in shape)
    if len(shape) != nd or min(shape) < 5:
        raise ValueError(f"{solver} requires a {nd}D shape with every side >= 5, got {shape}")
    if shots < 1 or n_receivers < 1 or n_sources < 1 or nt < 1:
        raise ValueError("shots, n_receivers, n_sources, and nt must be positive")
    if pml_width < 0:
        raise ValueError("pml_width must be nonnegative")

    if solver in ("scalar2d", "scalar3d"):
        halo = validate_accuracy(accuracy)
    elif solver in ("maxwell2d", "maxwell3d"):
        halo = 1
    else:
        halo = 2

    if nd == 2:
        grid = Grid2D(shape, (int(pml_width),) * 4, halo, alignment=8)
    else:
        grid = Grid3D(shape, (int(pml_width),) * 6, halo, alignment=8)

    padded_cells = int(prod(grid.padded))
    state_bytes = int(shots) * padded_cells * int(itemsize)
    source_bytes = int(shots) * int(n_sources) * int(nt) * int(itemsize)
    nout = (int(nt) - 1) // int(receiver_stride) + 1
    records_bytes = int(shots) * int(n_receivers) * nout * int(itemsize)
    aligned_records = int(shots) * ((nout * int(n_receivers) + 15) // 16) * 16 * int(itemsize)
    aligned_source = int(shots) * ((int(nt) * int(n_sources) + 15) // 16) * 16 * int(itemsize)
    src_rec_idx_bytes = int(shots) * (int(n_sources) + int(n_receivers)) * 8

    if solver == "scalar2d":
        ny, pitch = grid.padded
        _, profile_floats = profile_layout(ny, pitch)
        coeff_bytes = (2 * padded_cells + profile_floats) * itemsize
        fixed = coeff_bytes + source_bytes + src_rec_idx_bytes + SCALAR2D_LIVE_FIELDS * state_bytes
        fwd_extra = aligned_records
        bwd_extra = state_bytes + records_bytes + aligned_source
        ckpt_kwargs = dict(
            checkpoint_fields=SCALAR2D_CHECKPOINT_FIELDS,
            history_fields=1,
            replay_fields=SCALAR2D_LIVE_FIELDS,
            fixed_bytes=fixed,
            forward_bytes=fwd_extra,
            backward_bytes=bwd_extra,
            sample_steps=sample_steps,
            checkpoint_initial=False,
        )
        forward_est_bytes = fixed + fwd_extra
    elif solver == "scalar3d":
        coeff_bytes = 18 * padded_cells * itemsize
        live = 15
        fixed = coeff_bytes + source_bytes + src_rec_idx_bytes + live * state_bytes
        fwd_extra = aligned_records
        bwd_extra = state_bytes + records_bytes + aligned_source
        ckpt_kwargs = dict(
            checkpoint_fields=8,
            history_fields=1,
            replay_fields=live,
            fixed_bytes=fixed,
            forward_bytes=fwd_extra,
            backward_bytes=bwd_extra,
            sample_steps=sample_steps,
            checkpoint_initial=False,
        )
        forward_est_bytes = fixed + fwd_extra
    elif solver == "maxwell2d":
        ckpt_kwargs = dict(checkpoint_fields=7, history_fields=2, replay_fields=7)
        forward_est_bytes = 7 * state_bytes + 2 * padded_cells * itemsize + source_bytes + records_bytes
    elif solver == "maxwell3d":
        ckpt_kwargs = dict(checkpoint_fields=6, history_fields=6, replay_fields=6)
        forward_est_bytes = 6 * state_bytes + 2 * padded_cells * itemsize + source_bytes + records_bytes
    elif solver == "elastic2d":
        ckpt_kwargs = dict(checkpoint_fields=13, history_fields=5, replay_fields=13)
        forward_est_bytes = 13 * state_bytes + 5 * padded_cells * itemsize + source_bytes + records_bytes
    else:
        ckpt_kwargs = dict(checkpoint_fields=9, history_fields=9, replay_fields=9)
        forward_est_bytes = 9 * state_bytes + 8 * padded_cells * itemsize + source_bytes + records_bytes

    plan = None
    if requires_grad:
        plan = plan_checkpoint(
            steps=int(nt),
            state_bytes=state_bytes,
            interval=checkpoint_interval,
            budget_bytes=budget_bytes,
            reserve_bytes=reserve_bytes,
            **ckpt_kwargs,
        )
    else:
        if checkpoint_interval is not None and (
            isinstance(checkpoint_interval, bool) or checkpoint_interval < 0
        ):
            raise ValueError("checkpoint_interval must be a nonnegative integer")
        if budget_bytes is not None and forward_est_bytes + reserve_bytes > budget_bytes:
            raise MemoryError(
                f"forward buffers need ~{forward_est_bytes} bytes plus {reserve_bytes} "
                f"reserved bytes, budget is {budget_bytes}"
            )
    return grid, int(halo), int(state_bytes), int(forward_est_bytes), plan


def estimate_solver_plan(
    solver: str,
    shape: tuple[int, ...],
    shots: int,
    n_receivers: int,
    nt: int,
    pml_width: int,
    *,
    requires_grad: bool,
    checkpoint_interval: int | None = None,
    budget_bytes: int | None = None,
    reserve_bytes: int = 0,
    n_sources: int = 1,
    accuracy: int = 2,
    receiver_stride: int = 1,
    sample_steps: int = 1,
    itemsize: int = 4,
) -> dict:
    """Compute grid geometry and CheckpointPlan metadata without allocating fields."""
    grid, halo, state_bytes, forward_est_bytes, plan = make_checkpoint_plan(
        solver,
        shape,
        shots,
        n_receivers,
        nt,
        pml_width,
        requires_grad=requires_grad,
        checkpoint_interval=checkpoint_interval,
        budget_bytes=budget_bytes,
        reserve_bytes=reserve_bytes,
        n_sources=n_sources,
        accuracy=accuracy,
        receiver_stride=receiver_stride,
        sample_steps=sample_steps,
        itemsize=itemsize,
    )
    plan_dict = None
    if plan is not None:
        plan_dict = {
            "mode": plan.mode,
            "interval": int(plan.interval),
            "steps": int(plan.steps),
            "state_bytes": int(plan.state_bytes),
            "checkpoint_fields": int(plan.checkpoint_fields),
            "history_fields": int(plan.history_fields),
            "checkpoint_bytes": int(plan.checkpoint_bytes),
            "segment_history_bytes": int(plan.segment_history_bytes),
            "replay_workspace_bytes": int(plan.replay_workspace_bytes),
            "retained_history_bytes": int(plan.retained_history_bytes),
            "estimated_peak_bytes": int(plan.estimated_peak_bytes),
            "full_peak_bytes": int(plan.full_peak_bytes),
            "sample_steps": int(plan.sample_steps),
        }

    return {
        "model_shape": list(grid.shape),
        "logical_shape": list(grid.logical),
        "padded_shape": list(grid.padded),
        "model_cells": int(prod(grid.shape)),
        "logical_cells": int(prod(grid.logical)),
        "padded_cells": int(prod(grid.padded)),
        "halo": halo,
        "alignment": int(grid.alignment),
        "state_bytes": state_bytes,
        "forward_estimated_bytes": forward_est_bytes,
        "checkpoint_plan": plan_dict,
    }


def run_solver_forward(
    solver: str,
    fixture: dict,
    *,
    backend: str,
    device: int = 0,
    requires_grad: bool = False,
    checkpoint_interval: int | None = None,
    memory_budget_bytes: int | None = None,
    params_override: dict | None = None,
    source_amplitudes_override: np.ndarray | None = None,
):
    """Invoke either the NPU solver entrypoint or the CPU reference implementation."""
    if backend not in ("cpu", "npu"):
        raise ValueError(f"backend must be 'cpu' or 'npu', got {backend!r}")
    ensure_repo_paths(include_tests=(backend == "cpu"))

    params = fixture["params"] if params_override is None else params_override
    waves = (
        fixture["source_amplitudes"]
        if source_amplitudes_override is None
        else source_amplitudes_override
    )
    src = fixture["source_locations"]
    rec = fixture["receiver_locations"]
    spacing = fixture["grid_spacing"]
    dt = fixture["dt"]
    pml = fixture["pml_width"]
    extra = fixture["extra"]

    if backend == "cpu":
        if solver == "scalar2d":
            from reference.scalar_cpu.scalar2d import scalar2d

            return scalar2d(
                params["velocity"],
                spacing,
                dt,
                source_amplitudes=waves,
                source_locations=src,
                receiver_locations=rec,
                accuracy=extra["accuracy"],
                pml_width=pml,
                pml_freq=extra["pml_freq"],
                max_velocity=extra["max_velocity"],
                backend="cpu",
                device=device,
                requires_grad=requires_grad,
                checkpoint_interval=checkpoint_interval,
                memory_budget_bytes=memory_budget_bytes,
            )
        if solver == "scalar3d":
            from reference.scalar_cpu.scalar3d import scalar3d

            return scalar3d(
                params["velocity"],
                spacing,
                dt,
                source_amplitudes=waves,
                source_locations=src,
                receiver_locations=rec,
                accuracy=extra["accuracy"],
                pml_width=pml,
                pml_freq=extra["pml_freq"],
                max_velocity=extra["max_velocity"],
                backend="cpu",
                device=device,
                requires_grad=requires_grad,
                checkpoint_interval=checkpoint_interval,
                memory_budget_bytes=memory_budget_bytes,
            )
        if solver == "maxwell2d":
            from reference.maxwell_cpu.maxwell2d import maxwell2d_cpu

            return maxwell2d_cpu(
                params["epsilon_r"],
                params["sigma"],
                spacing,
                dt,
                waves,
                src,
                rec,
                pml_width=pml,
                pml_freq=extra["pml_freq"],
                requires_grad=requires_grad,
                checkpoint_interval=checkpoint_interval,
                backend="cpu",
                device=device,
            )
        if solver == "maxwell3d":
            from reference.maxwell_cpu.maxwell3d import maxwell3d_cpu

            return maxwell3d_cpu(
                params["epsilon_r"],
                params["sigma"],
                spacing,
                dt,
                source_locations=src,
                receiver_locations=rec,
                source_amplitudes=waves,
                pml_width=pml,
                pml_freq=extra["pml_freq"],
                requires_grad=requires_grad,
                checkpoint_interval=checkpoint_interval,
                dtype=np.dtype(params["epsilon_r"].dtype).type,
            )
        if solver == "elastic2d":
            from reference.elastic_cpu.elastic2d import elastic2d_cpu

            return elastic2d_cpu(
                params["lamb"],
                params["mu"],
                params["buoyancy"],
                spacing,
                dt,
                source_amplitudes=waves,
                source_locations=src,
                receiver_locations=rec,
                pml_width=pml,
                pml_freq=extra["pml_freq"],
                requires_grad=requires_grad,
                checkpoint_interval=0 if checkpoint_interval is None else checkpoint_interval,
                dtype=np.dtype(params["lamb"].dtype).type,
            )
        from reference.elastic_cpu.elastic3d import elastic3d_cpu

        return elastic3d_cpu(
            params["lamb"],
            params["mu"],
            params["buoyancy"],
            spacing,
            dt,
            source_amplitudes=waves,
            source_locations=src,
            receiver_locations=rec,
            pml_width=pml,
            requires_grad=requires_grad,
            checkpoint_interval=0 if checkpoint_interval is None else checkpoint_interval,
            dtype=np.dtype(params["lamb"].dtype).type,
        )

    import ascendwave

    if solver == "scalar2d":
        return ascendwave.scalar2d(
            params["velocity"],
            spacing,
            dt,
            source_amplitudes=waves,
            source_locations=src,
            receiver_locations=rec,
            accuracy=extra["accuracy"],
            pml_width=pml,
            pml_freq=extra["pml_freq"],
            max_velocity=extra["max_velocity"],
            backend="npu",
            device=int(device),
            requires_grad=requires_grad,
            checkpoint_interval=checkpoint_interval,
            memory_budget_bytes=memory_budget_bytes,
        )
    if solver == "scalar3d":
        return ascendwave.scalar3d(
            params["velocity"],
            spacing,
            dt,
            source_amplitudes=waves,
            source_locations=src,
            receiver_locations=rec,
            accuracy=extra["accuracy"],
            pml_width=pml,
            pml_freq=extra["pml_freq"],
            max_velocity=extra["max_velocity"],
            backend="npu",
            device=int(device),
            requires_grad=requires_grad,
            checkpoint_interval=checkpoint_interval,
            memory_budget_bytes=memory_budget_bytes,
        )
    if solver == "maxwell2d":
        dy, dx = spacing
        return ascendwave.maxwell2d(
            params["epsilon_r"],
            params["sigma"],
            dx,
            dt,
            dy=dy,
            source_locations=src,
            receiver_locations=rec,
            source_amplitudes=waves,
            pml_width=pml,
            requires_grad=requires_grad,
            backend="auto",
            device=int(device),
            checkpoint_interval=checkpoint_interval,
        )
    if solver == "maxwell3d":
        return ascendwave.maxwell3d(
            params["epsilon_r"],
            params["sigma"],
            spacing,
            dt,
            source_locations=src,
            receiver_locations=rec,
            source_amplitudes=waves,
            pml_width=pml,
            requires_grad=requires_grad,
            backend="auto",
            device=int(device),
            checkpoint_interval=checkpoint_interval,
        )
    if solver == "elastic2d":
        return ascendwave.elastic2d(
            params["lamb"],
            params["mu"],
            params["buoyancy"],
            spacing,
            dt,
            source_amplitudes=waves,
            source_locations=src,
            receiver_locations=rec,
            pml_width=pml,
            pml_freq=extra["pml_freq"],
            requires_grad=requires_grad,
            checkpoint_interval=checkpoint_interval,
            device=int(device),
            backend="auto",
        )
    return ascendwave.elastic3d(
        params["lamb"],
        params["mu"],
        params["buoyancy"],
        spacing,
        dt,
        source_amplitudes=waves,
        source_locations=src,
        receiver_locations=rec,
        pml_width=pml,
        requires_grad=requires_grad,
        checkpoint_interval=checkpoint_interval,
        device=int(device),
        backend="auto",
    )


def close_result(result) -> None:
    """Release any native or reference adjoint context attached to a result object."""
    close_fn = getattr(result, "close", None)
    if callable(close_fn):
        close_fn()
    elif hasattr(result, "__exit__"):
        result.__exit__(None, None, None)
