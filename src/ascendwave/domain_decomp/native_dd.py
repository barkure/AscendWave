"""ctypes wrapper for native multi-NPU P2P 3D Z-slab domain decomposition.

Portable across Ascend NPU families including Atlas A2 (Ascend 910B, DAV_2201),
Atlas A3 (Ascend 910_93 / 910C, DAV_2201), and Atlas A5 (Ascend 950PR / 950DT,
DAV_3510). By default symbols are resolved from ``ascendwave.common.runtime._library()``
(``build/libascendwave.so``); set ``ASCENDWAVE_DD_LIBRARY`` to load a separate native
domain-decomposition shared library when needed.
"""

import ctypes
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common import runtime as _runtime
from ..common.checkpoint import _positive_int
from ..common.grid3d import Grid3D, spacing3d, widths3d
from ..elastic.elastic2d import ElasticGradient
from ..elastic.elastic3d import (
    _fold_staggered_elastic3d_gradients,
    _sponge_1d,
    _stagger_elastic3d_materials,
)
from ..maxwell.maxwell2d import EPS0, MU0
from ..scalar.common import _profiles
from .partition import partition_z_slabs

_FP = ctypes.POINTER(ctypes.c_float)
_IP = ctypes.POINTER(ctypes.c_int32)
_I64P = ctypes.POINTER(ctypes.c_int64)

_LIB_LOCK = threading.Lock()
_ENV_LIB_CACHE: dict[str, object] = {}


class _E3DDRankCfg(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("local_nz", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("pitch", ctypes.c_int32),
        ("local_lz", ctypes.c_int32),
        ("ly", ctypes.c_int32),
        ("lx", ctypes.c_int32),
        ("pml_z0", ctypes.c_int32),
        ("pml_z1", ctypes.c_int32),
        ("pml_y0", ctypes.c_int32),
        ("pml_y1", ctypes.c_int32),
        ("pml_x0", ctypes.c_int32),
        ("pml_x1", ctypes.c_int32),
        ("ns_local", ctypes.c_int32),
        ("nr_local", ctypes.c_int32),
    ]


class _E3DDConfig(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("shots", ctypes.c_int32),
        ("nt", ctypes.c_int32),
        ("receiver_stride", ctypes.c_int32),
        ("sample_steps", ctypes.c_int32),
        ("use_cache", ctypes.c_int32),
        ("overlap", ctypes.c_int32),
        ("dz", ctypes.c_float),
        ("dy", ctypes.c_float),
        ("dx", ctypes.c_float),
        ("dt", ctypes.c_float),
    ]


class _E3DDStats(ctypes.Structure):
    _fields_ = [
        ("total_compute_seconds", ctypes.c_double),
        ("halo_comm_seconds", ctypes.c_double),
        ("malloc_h2d_seconds", ctypes.c_double),
        ("total_device_bytes", ctypes.c_size_t),
        ("p2p_enabled", ctypes.c_int32),
    ]


class _E3DDFwiStats(ctypes.Structure):
    _fields_ = [
        ("fwd_seconds", ctypes.c_double),
        ("bwd_seconds", ctypes.c_double),
        ("halo_comm_seconds", ctypes.c_double),
        ("total_device_bytes", ctypes.c_size_t),
        ("p2p_enabled", ctypes.c_int32),
    ]


class _M3DDRankCfg(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("local_nz", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("pitch", ctypes.c_int32),
        ("local_lz", ctypes.c_int32),
        ("ly", ctypes.c_int32),
        ("lx", ctypes.c_int32),
        ("ns_local", ctypes.c_int32),
        ("nr_local", ctypes.c_int32),
    ]


class _M3DDConfig(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("shots", ctypes.c_int32),
        ("nt", ctypes.c_int32),
        ("receiver_stride", ctypes.c_int32),
        ("sample_steps", ctypes.c_int32),
        ("use_cache", ctypes.c_int32),
        ("overlap", ctypes.c_int32),
        ("dz", ctypes.c_float),
        ("dy", ctypes.c_float),
        ("dx", ctypes.c_float),
        ("db", ctypes.c_float),
    ]


class _S3DDRankCfg(ctypes.Structure):
    _fields_ = [
        ("device", ctypes.c_int32),
        ("local_nz", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("pitch", ctypes.c_int32),
        ("local_lz", ctypes.c_int32),
        ("ly", ctypes.c_int32),
        ("lx", ctypes.c_int32),
        ("fwd_lo_z", ctypes.c_int32),
        ("fwd_hi_z", ctypes.c_int32),
        ("fwd_lo_y", ctypes.c_int32),
        ("fwd_hi_y", ctypes.c_int32),
        ("fwd_lo_x", ctypes.c_int32),
        ("fwd_hi_x", ctypes.c_int32),
        ("off_ay", ctypes.c_int32),
        ("off_ax", ctypes.c_int32),
        ("profiles_len", ctypes.c_int32),
        ("ns_local", ctypes.c_int32),
        ("nr_local", ctypes.c_int32),
        ("exchange_psiz", ctypes.c_int32),
    ]


class _S3DDConfig(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("shots", ctypes.c_int32),
        ("nt", ctypes.c_int32),
        ("receiver_stride", ctypes.c_int32),
        ("sample_steps", ctypes.c_int32),
        ("use_cache", ctypes.c_int32),
        ("overlap", ctypes.c_int32),
        ("dz", ctypes.c_float),
        ("dy", ctypes.c_float),
        ("dx", ctypes.c_float),
    ]


_DD_SIGNATURES = (
    ("aw_e3_dd_clear_cache", [], None),
    (
        "aw_e3_dd_forward",
        [
            ctypes.POINTER(_E3DDConfig),
            ctypes.POINTER(_E3DDRankCfg),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_IP),
            ctypes.POINTER(_IP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_E3DDStats),
        ],
        ctypes.c_int,
    ),
    (
        "aw_e3_dd_fwi",
        [
            ctypes.POINTER(_E3DDConfig),
            ctypes.c_int32,
            ctypes.POINTER(_E3DDRankCfg),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_IP),
            ctypes.POINTER(_IP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_E3DDFwiStats),
        ],
        ctypes.c_int,
    ),
    (
        "aw_m3_dd_forward",
        [
            ctypes.POINTER(_M3DDConfig),
            ctypes.POINTER(_M3DDRankCfg),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_IP),
            ctypes.POINTER(_IP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_E3DDStats),
        ],
        ctypes.c_int,
    ),
    (
        "aw_s3_dd_forward",
        [
            ctypes.POINTER(_S3DDConfig),
            ctypes.POINTER(_S3DDRankCfg),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_I64P),
            ctypes.POINTER(_I64P),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_FP),
            ctypes.POINTER(_E3DDStats),
        ],
        ctypes.c_int,
    ),
)


def _bind_dd_symbols(lib: object, source_desc: str) -> object:
    if getattr(lib, "_dd_configured", False):
        return lib
    for name, argtypes, restype in _DD_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is None:
            raise RuntimeError(
                f"Native domain-decomposition symbol {name!r} not found in {source_desc}; "
                "rebuild with bash scripts/build_ascendc.sh or set ASCENDWAVE_DD_LIBRARY"
            )
        fn.argtypes = argtypes
        fn.restype = restype
    lib._dd_configured = True
    return lib


def _lib():
    """Lazily load and thread-safely bind native 3D domain-decomposition symbols."""
    override = os.environ.get("ASCENDWAVE_DD_LIBRARY", "").strip()
    with _LIB_LOCK:
        if override:
            path = Path(override)
            key = str(path.resolve())
            lib = _ENV_LIB_CACHE.get(key)
            if lib is None:
                if not path.is_file():
                    raise RuntimeError(
                        f"ASCENDWAVE_DD_LIBRARY not found at {path}; "
                        "build the native DD library or unset ASCENDWAVE_DD_LIBRARY"
                    )
                try:
                    lib = ctypes.CDLL(str(path))
                except OSError as exc:
                    raise RuntimeError(
                        f"Cannot load ASCENDWAVE_DD_LIBRARY from {path}; "
                        "load CANN's set_env.sh and rebuild"
                    ) from exc
                _bind_dd_symbols(lib, str(path))
                _ENV_LIB_CACHE[key] = lib
            return lib
        lib = _runtime._library()
        return _bind_dd_symbols(lib, str(_runtime.library_path()))


def _normalize_devices(devices: Sequence[int]) -> list[int]:
    if isinstance(devices, (str, bytes, bytearray)):
        raise ValueError("devices must be a sequence of non-negative integers")
    devs: list[int] = []
    for dev in devices:
        if (
            isinstance(dev, (bool, np.bool_))
            or not isinstance(dev, (int, np.integer))
            or not 0 <= dev < 2**31
        ):
            raise ValueError(
                f"device IDs must be non-negative int32 integers, got {dev!r}"
            )
        devs.append(int(dev))
    if not devs:
        raise ValueError("devices must not be empty")
    return devs


def _validate_material_group(
    names: tuple[str, ...],
    arrays: tuple[np.ndarray | None, ...],
    shape: tuple[int, int, int] | None,
) -> tuple[int, int, int]:
    present = [arr is not None for arr in arrays]
    if any(present) and not all(present):
        raise ValueError(f"{', '.join(names)} must all be provided or all be None")
    if not any(present):
        if shape is None:
            raise ValueError(
                f"shape must be provided when {', '.join(names)} are None"
            )
        return tuple(int(dim) for dim in shape)
    first_shape = tuple(int(dim) for dim in arrays[0].shape)
    for name, arr in zip(names[1:], arrays[1:], strict=True):
        if tuple(int(dim) for dim in arr.shape) != first_shape:
            raise ValueError(
                f"{name} shape {arr.shape} does not match {names[0]} shape {first_shape}"
            )
    return first_shape


def _prepare_elastic_materials(
    grid: Grid3D,
    lamb: np.ndarray,
    mu: np.ndarray,
    buoyancy: np.ndarray,
) -> tuple[np.ndarray, ...]:
    lamb_p = grid.extend(np.asarray(lamb, dtype=np.float32)).astype(np.float32)
    mu_p = grid.extend(np.asarray(mu, dtype=np.float32)).astype(np.float32)
    b_p = grid.extend(np.asarray(buoyancy, dtype=np.float32)).astype(np.float32)
    muzy_p, muzx_p, muyx_p, bz_p, by_p, bx_p = _stagger_elastic3d_materials(
        mu_p, b_p, grid.logical, dtype=np.float32
    )
    return lamb_p, mu_p, muzy_p, muzx_p, muyx_p, bz_p, by_p, bx_p


def _map_rank_sources(
    src_zyx: np.ndarray,
    lay,
    off_z: int,
    off_y: int,
    off_x: int,
    ny: int,
    pitch: int,
    idx_dtype,
) -> tuple[np.ndarray, bool]:
    shots, ns_all, _ = src_zyx.shape
    z_lo = lay.global_offset
    src_flat = np.full((shots, ns_all), -1, dtype=idx_dtype)
    for s in range(shots):
        for j in range(ns_all):
            gz = int(src_zyx[s, j, 0]) + off_z
            if lay.z_start <= gz < lay.z_end:
                gy = int(src_zyx[s, j, 1]) + off_y
                gx = int(src_zyx[s, j, 2]) + off_x
                src_flat[s, j] = (gz - z_lo) * ny * pitch + gy * pitch + gx
    return src_flat, bool(np.any(src_flat >= 0))


def _map_rank_receivers(
    rec_zyx: np.ndarray,
    lay,
    off_z: int,
    off_y: int,
    off_x: int,
    ny: int,
    pitch: int,
    idx_dtype,
) -> tuple[list[int], np.ndarray | None]:
    shots, nr_all, _ = rec_zyx.shape
    z_lo = lay.global_offset
    owned_r = [
        j
        for j in range(nr_all)
        if lay.z_start <= int(rec_zyx[0, j, 0]) + off_z < lay.z_end
    ]
    if not owned_r:
        return owned_r, None
    rec_flat = np.zeros((shots, len(owned_r)), dtype=idx_dtype)
    for s in range(shots):
        for idx_loc, j in enumerate(owned_r):
            gz = int(rec_zyx[s, j, 0]) + off_z
            if not (lay.z_start <= gz < lay.z_end):
                raise ValueError(
                    f"receiver index {j} shot {s} falls outside Z-slab rank {lay.rank} "
                    f"[{lay.z_start}, {lay.z_end}); receivers must stay in the same slab across shots"
                )
            gy = int(rec_zyx[s, j, 1]) + off_y
            gx = int(rec_zyx[s, j, 2]) + off_x
            rec_flat[s, idx_loc] = (gz - z_lo) * ny * pitch + gy * pitch + gx
    return owned_r, rec_flat


def _scatter_rank_receivers(
    rec_maps: Sequence[list[int]],
    out_bufs: Sequence[np.ndarray | None],
    shots: int,
    nr_all: int,
    sample_steps: int,
    *,
    packed_2d: bool = False,
) -> np.ndarray:
    receivers = np.zeros((shots, nr_all, sample_steps), dtype=np.float32)
    for r, owned_r in enumerate(rec_maps):
        if not owned_r:
            continue
        buf = out_bufs[r]
        if packed_2d:
            nr_loc = len(owned_r)
            rec_r = (
                buf[:, : sample_steps * nr_loc]
                .reshape(shots, sample_steps, nr_loc)
                .transpose(0, 2, 1)
            )
        else:
            rec_r = np.transpose(buf, (0, 2, 1))
        for idx_loc, j in enumerate(owned_r):
            receivers[:, j, :] = rec_r[:, idx_loc, :]
    return receivers


def _stitch_and_crop_field(
    grid: Grid3D,
    layouts,
    bufs: Sequence[np.ndarray | None],
    shots: int,
    halo: int,
) -> np.ndarray:
    nz, ny, pitch = grid.padded
    full = np.zeros((shots, nz, ny, pitch), dtype=np.float32)
    for r, lay in enumerate(layouts):
        full[:, lay.z_start : lay.z_end, :, :] = bufs[r][:, halo:-halo, :, :]
    return grid.crop(full)


def clear_hbm_cache() -> None:
    """Release cached persistent HBM domain-decomposition buffers across devices."""
    _lib().aw_e3_dd_clear_cache()


@dataclass
class Elastic3DDDNpuResult:
    """Result returned by ``elastic3d_dd_npu``."""

    receivers: np.ndarray
    vz_final: np.ndarray | None
    compute_seconds: float
    halo_comm_seconds: float
    malloc_h2d_seconds: float
    total_device_bytes: int
    p2p_enabled: bool


def elastic3d_dd_npu(
    lamb: np.ndarray | None,
    mu: np.ndarray | None,
    buoyancy: np.ndarray | None,
    grid_spacing,
    dt: float,
    source_amplitudes: np.ndarray,
    source_locations: np.ndarray,
    receiver_locations: np.ndarray,
    pml_width=10,
    devices: Sequence[int] = (0, 1),
    receiver_stride: int = 1,
    use_cache: bool = True,
    overlap: bool = True,
    return_vz_final: bool = True,
    shape: tuple[int, int, int] | None = None,
) -> Elastic3DDDNpuResult:
    """Run native multi-NPU 3D 4th-order elastic forward propagation with Z-slab DD.

    If ``lamb``, ``mu``, and ``buoyancy`` are ``None``, ``shape`` must be supplied to
    run synthetic constant-material large-grid benchmarks without allocating host
    material volumes.
    """
    devs = _normalize_devices(devices)
    world_size = len(devs)
    user_shape = _validate_material_group(
        ("lamb", "mu", "buoyancy"), (lamb, mu, buoyancy), shape
    )
    dz, dy, dx = spacing3d(grid_spacing)
    widths = widths3d(pml_width)
    grid = Grid3D(user_shape, widths, 2, alignment=8)
    _, ny, pitch = grid.padded
    lz, ly, lx = grid.logical
    layouts = partition_z_slabs(lz, halo=2, world_size=world_size)

    damp_z_all = _sponge_1d(lz, widths[0], widths[1], np.float32)
    damp_y = _sponge_1d(ly, widths[2], widths[3], np.float32)
    damp_x = np.ones(pitch, dtype=np.float32)
    damp_x[:lx] = _sponge_1d(lx, widths[4], widths[5], np.float32)

    q_all = np.ascontiguousarray(source_amplitudes, dtype=np.float32)
    shots, ns_all, nt = q_all.shape
    src_zyx = np.asarray(source_locations, dtype=np.int64)
    rec_zyx = np.asarray(receiver_locations, dtype=np.int64)
    nr_all = rec_zyx.shape[1]
    receiver_stride = _positive_int("receiver_stride", receiver_stride)
    sample_steps = (nt + receiver_stride - 1) // receiver_stride
    off_z, off_y, off_x = widths[0] + 2, widths[2] + 2, widths[4] + 2

    mats = None
    if lamb is not None:
        mats = _prepare_elastic_materials(grid, lamb, mu, buoyancy)

    rcfgs = (_E3DDRankCfg * world_size)()
    arr_keep = []
    lamb_ptrs = (_FP * world_size)()
    mu_ptrs = (_FP * world_size)()
    muzy_ptrs = (_FP * world_size)()
    muzx_ptrs = (_FP * world_size)()
    muyx_ptrs = (_FP * world_size)()
    bz_ptrs = (_FP * world_size)()
    by_ptrs = (_FP * world_size)()
    bx_ptrs = (_FP * world_size)()
    prof_ptrs = (_FP * world_size)()
    src_ptrs = (_IP * world_size)()
    rec_ptrs = (_IP * world_size)()
    q_ptrs = (_FP * world_size)()
    out_ptrs = (_FP * world_size)()
    vz_ptrs = (_FP * world_size)()
    mat_ptr_arrays = (
        lamb_ptrs,
        mu_ptrs,
        muzy_ptrs,
        muzx_ptrs,
        muyx_ptrs,
        bz_ptrs,
        by_ptrs,
        bx_ptrs,
    )

    rec_maps = []
    out_bufs = []
    vz_bufs = []

    for r, lay in enumerate(layouts):
        z_lo = lay.global_offset
        z_hi = z_lo + lay.local_nz

        src_flat, has_src = _map_rank_sources(
            src_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int32
        )

        owned_r, rec_flat = _map_rank_receivers(
            rec_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int32
        )
        nr_loc = len(owned_r)
        rec_maps.append(owned_r)

        if rec_flat is not None:
            out_buf = np.zeros((shots, sample_steps, nr_loc), dtype=np.float32)
            arr_keep.extend([rec_flat, out_buf])
            rec_ptrs[r] = rec_flat.ctypes.data_as(_IP)
            out_ptrs[r] = out_buf.ctypes.data_as(_FP)
            out_bufs.append(out_buf)
        else:
            out_bufs.append(None)

        if has_src:
            arr_keep.append(src_flat)
            src_ptrs[r] = src_flat.ctypes.data_as(_IP)
            q_ptrs[r] = q_all.ctypes.data_as(_FP)

        prof_loc = np.ascontiguousarray(
            np.concatenate([damp_z_all[z_lo:z_hi], damp_y, damp_x]), dtype=np.float32
        )
        arr_keep.append(prof_loc)
        prof_ptrs[r] = prof_loc.ctypes.data_as(_FP)

        if mats is not None:
            for ptr_arr, full in zip(mat_ptr_arrays, mats, strict=True):
                sl = np.ascontiguousarray(full[z_lo:z_hi, :, :], dtype=np.float32)
                arr_keep.append(sl)
                ptr_arr[r] = sl.ctypes.data_as(_FP)

        if return_vz_final:
            vzb = np.zeros((shots, lay.local_nz, ny, pitch), dtype=np.float32)
            arr_keep.append(vzb)
            vz_ptrs[r] = vzb.ctypes.data_as(_FP)
            vz_bufs.append(vzb)
        else:
            vz_bufs.append(None)

        rcfgs[r] = _E3DDRankCfg(
            device=devs[r],
            local_nz=lay.local_nz,
            ny=ny,
            pitch=pitch,
            local_lz=lay.local_nz,
            ly=ly,
            lx=lx,
            pml_z0=max(0, min(lay.local_nz, widths[0] - z_lo)),
            pml_z1=max(0, min(lay.local_nz, widths[1] - (lz - z_hi))),
            pml_y0=widths[2],
            pml_y1=widths[3],
            pml_x0=widths[4],
            pml_x1=widths[5],
            ns_local=ns_all if has_src else 0,
            nr_local=nr_loc,
        )

    cfg = _E3DDConfig(
        world_size=world_size,
        shots=shots,
        nt=nt,
        receiver_stride=receiver_stride,
        sample_steps=sample_steps,
        use_cache=1 if use_cache else 0,
        overlap=1 if overlap else 0,
        dz=dz,
        dy=dy,
        dx=dx,
        dt=float(dt),
    )
    stats = _E3DDStats()
    rc = _lib().aw_e3_dd_forward(
        ctypes.byref(cfg),
        rcfgs,
        lamb_ptrs,
        mu_ptrs,
        muzy_ptrs,
        muzx_ptrs,
        muyx_ptrs,
        bz_ptrs,
        by_ptrs,
        bx_ptrs,
        prof_ptrs,
        src_ptrs,
        rec_ptrs,
        q_ptrs,
        out_ptrs,
        vz_ptrs,
        ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"aw_e3_dd_forward failed with rc={rc}")

    receivers = _scatter_rank_receivers(rec_maps, out_bufs, shots, nr_all, sample_steps)
    vz_crop = (
        _stitch_and_crop_field(grid, layouts, vz_bufs, shots, 2)
        if return_vz_final
        else None
    )

    return Elastic3DDDNpuResult(
        receivers=receivers,
        vz_final=vz_crop,
        compute_seconds=float(stats.total_compute_seconds),
        halo_comm_seconds=float(stats.halo_comm_seconds),
        malloc_h2d_seconds=float(stats.malloc_h2d_seconds),
        total_device_bytes=int(stats.total_device_bytes),
        p2p_enabled=bool(stats.p2p_enabled),
    )


@dataclass
class Elastic3DDDFwiNpuResult:
    """Result returned by ``elastic3d_dd_fwi_npu``."""

    receivers: np.ndarray
    gradients: ElasticGradient | None
    fwd_seconds: float
    bwd_seconds: float
    halo_comm_seconds: float
    total_device_bytes: int
    p2p_enabled: bool


def elastic3d_dd_fwi_npu(
    lamb: np.ndarray | None,
    mu: np.ndarray | None,
    buoyancy: np.ndarray | None,
    grid_spacing,
    dt: float,
    source_amplitudes: np.ndarray,
    source_locations: np.ndarray,
    receiver_locations: np.ndarray,
    receiver_gradient: np.ndarray | None,
    pml_width=10,
    checkpoint_interval: int = 10,
    devices: Sequence[int] = (0, 1),
    receiver_stride: int = 1,
    use_cache: bool = False,
    overlap: bool = True,
    return_grads: bool = True,
    shape: tuple[int, int, int] | None = None,
) -> Elastic3DDDFwiNpuResult:
    """Run native multi-NPU P2P 3D elastic forward and checkpointed exact adjoint FWI."""
    devs = _normalize_devices(devices)
    world_size = len(devs)
    user_shape = _validate_material_group(
        ("lamb", "mu", "buoyancy"), (lamb, mu, buoyancy), shape
    )
    dz, dy, dx = spacing3d(grid_spacing)
    widths = widths3d(pml_width)
    grid = Grid3D(user_shape, widths, 2, alignment=8)
    _, ny, pitch = grid.padded
    lz, ly, lx = grid.logical
    layouts = partition_z_slabs(lz, halo=2, world_size=world_size)

    damp_z_all = _sponge_1d(lz, widths[0], widths[1], np.float32)
    damp_y = _sponge_1d(ly, widths[2], widths[3], np.float32)
    damp_x = np.ones(pitch, dtype=np.float32)
    damp_x[:lx] = _sponge_1d(lx, widths[4], widths[5], np.float32)

    q_all = np.ascontiguousarray(source_amplitudes, dtype=np.float32)
    shots, ns_all, nt = q_all.shape
    src_zyx = np.asarray(source_locations, dtype=np.int64)
    rec_zyx = np.asarray(receiver_locations, dtype=np.int64)
    nr_all = rec_zyx.shape[1]
    receiver_stride = _positive_int("receiver_stride", receiver_stride)
    sample_steps = (nt + receiver_stride - 1) // receiver_stride
    off_z, off_y, off_x = widths[0] + 2, widths[2] + 2, widths[4] + 2

    mats = None
    if lamb is not None:
        mats = _prepare_elastic_materials(grid, lamb, mu, buoyancy)

    rcfgs = (_E3DDRankCfg * world_size)()
    arr_keep = []
    lamb_ptrs, mu_ptrs, muzy_ptrs, muzx_ptrs, muyx_ptrs = [
        (_FP * world_size)() for _ in range(5)
    ]
    bz_ptrs, by_ptrs, bx_ptrs, prof_ptrs, q_ptrs = [
        (_FP * world_size)() for _ in range(5)
    ]
    grec_ptrs, out_ptrs = (_FP * world_size)(), (_FP * world_size)()
    gl_ptrs, gm_ptrs, gmzy_ptrs, gmzx_ptrs, gmyx_ptrs = [
        (_FP * world_size)() for _ in range(5)
    ]
    gbz_ptrs, gby_ptrs, gbx_ptrs, gq_ptrs = [(_FP * world_size)() for _ in range(4)]
    src_ptrs, rec_ptrs = (_IP * world_size)(), (_IP * world_size)()
    mat_ptr_arrays = (
        lamb_ptrs,
        mu_ptrs,
        muzy_ptrs,
        muzx_ptrs,
        muyx_ptrs,
        bz_ptrs,
        by_ptrs,
        bx_ptrs,
    )
    grad_ptr_arrays = (
        gl_ptrs,
        gm_ptrs,
        gmzy_ptrs,
        gmzx_ptrs,
        gmyx_ptrs,
        gbz_ptrs,
        gby_ptrs,
        gbx_ptrs,
    )

    rec_maps, out_bufs, g_bufs, gq_bufs = [], [], [], []
    grec_all = (
        None
        if receiver_gradient is None
        else np.asarray(receiver_gradient, dtype=np.float32)
    )

    for r, lay in enumerate(layouts):
        z_lo = lay.global_offset
        z_hi = z_lo + lay.local_nz

        src_flat, has_src = _map_rank_sources(
            src_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int32
        )

        owned_r, rec_flat = _map_rank_receivers(
            rec_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int32
        )
        nr_loc = len(owned_r)
        rec_maps.append(owned_r)

        if rec_flat is not None:
            out_buf = np.zeros((shots, sample_steps, nr_loc), dtype=np.float32)
            arr_keep.extend([rec_flat, out_buf])
            rec_ptrs[r] = rec_flat.ctypes.data_as(_IP)
            out_ptrs[r] = out_buf.ctypes.data_as(_FP)
            out_bufs.append(out_buf)
            if grec_all is not None:
                grec_r = np.ascontiguousarray(
                    np.transpose(grec_all[:, owned_r, :], (0, 2, 1)), dtype=np.float32
                )
                arr_keep.append(grec_r)
                grec_ptrs[r] = grec_r.ctypes.data_as(_FP)
        else:
            out_bufs.append(None)

        if has_src:
            arr_keep.append(src_flat)
            src_ptrs[r] = src_flat.ctypes.data_as(_IP)
            q_ptrs[r] = q_all.ctypes.data_as(_FP)
            if return_grads:
                gqb = np.zeros_like(q_all, dtype=np.float32)
                arr_keep.append(gqb)
                gq_ptrs[r] = gqb.ctypes.data_as(_FP)
                gq_bufs.append(gqb)
            else:
                gq_bufs.append(None)
        else:
            gq_bufs.append(None)

        prof_loc = np.ascontiguousarray(
            np.concatenate([damp_z_all[z_lo:z_hi], damp_y, damp_x]), dtype=np.float32
        )
        arr_keep.append(prof_loc)
        prof_ptrs[r] = prof_loc.ctypes.data_as(_FP)

        if mats is not None:
            for ptr_arr, full in zip(mat_ptr_arrays, mats, strict=True):
                sl = np.ascontiguousarray(full[z_lo:z_hi, :, :], dtype=np.float32)
                arr_keep.append(sl)
                ptr_arr[r] = sl.ctypes.data_as(_FP)

        if return_grads:
            r_grads = [
                np.zeros((lay.local_nz, ny, pitch), dtype=np.float32) for _ in range(8)
            ]
            arr_keep.extend(r_grads)
            for p_arr, gb in zip(grad_ptr_arrays, r_grads, strict=True):
                p_arr[r] = gb.ctypes.data_as(_FP)
            g_bufs.append(r_grads)
        else:
            g_bufs.append(None)

        rcfgs[r] = _E3DDRankCfg(
            device=devs[r],
            local_nz=lay.local_nz,
            ny=ny,
            pitch=pitch,
            local_lz=lay.local_nz,
            ly=ly,
            lx=lx,
            pml_z0=max(0, min(lay.local_nz, widths[0] - z_lo)),
            pml_z1=max(0, min(lay.local_nz, widths[1] - (lz - z_hi))),
            pml_y0=widths[2],
            pml_y1=widths[3],
            pml_x0=widths[4],
            pml_x1=widths[5],
            ns_local=ns_all if has_src else 0,
            nr_local=nr_loc,
        )

    cfg = _E3DDConfig(
        world_size=world_size,
        shots=shots,
        nt=nt,
        receiver_stride=receiver_stride,
        sample_steps=sample_steps,
        use_cache=1 if use_cache else 0,
        overlap=1 if overlap else 0,
        dz=dz,
        dy=dy,
        dx=dx,
        dt=float(dt),
    )
    stats = _E3DDFwiStats()
    rc = _lib().aw_e3_dd_fwi(
        ctypes.byref(cfg),
        int(checkpoint_interval),
        rcfgs,
        lamb_ptrs,
        mu_ptrs,
        muzy_ptrs,
        muzx_ptrs,
        muyx_ptrs,
        bz_ptrs,
        by_ptrs,
        bx_ptrs,
        prof_ptrs,
        src_ptrs,
        rec_ptrs,
        q_ptrs,
        grec_ptrs,
        out_ptrs,
        gl_ptrs,
        gm_ptrs,
        gmzy_ptrs,
        gmzx_ptrs,
        gmyx_ptrs,
        gbz_ptrs,
        gby_ptrs,
        gbx_ptrs,
        gq_ptrs,
        ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"aw_e3_dd_fwi failed with rc={rc}")

    receivers = _scatter_rank_receivers(rec_maps, out_bufs, shots, nr_all, sample_steps)

    grad_obj = None
    if return_grads:
        full_g = [np.zeros((lz, ly, lx), dtype=np.float32) for _ in range(8)]
        for r, lay in enumerate(layouts):
            for k in range(8):
                full_g[k][lay.z_start : lay.z_end] = g_bufs[r][k][2:-2, :ly, :lx]
        gl, gm, gmzy, gmzx, gmyx, gbz_l, gby_l, gbx_l = full_g
        gm, gb = _fold_staggered_elastic3d_gradients(
            gm, gmzy, gmzx, gmyx, gbz_l, gby_l, gbx_l
        )

        gq_sum = np.zeros_like(q_all, dtype=np.float32)
        for gqb in gq_bufs:
            if gqb is not None:
                gq_sum += gqb

        grad_obj = ElasticGradient(
            lamb=grid.fold(gl),
            mu=grid.fold(gm),
            buoyancy=grid.fold(gb),
            source_amplitudes=gq_sum,
        )

    return Elastic3DDDFwiNpuResult(
        receivers=receivers,
        gradients=grad_obj,
        fwd_seconds=float(stats.fwd_seconds),
        bwd_seconds=float(stats.bwd_seconds),
        halo_comm_seconds=float(stats.halo_comm_seconds),
        total_device_bytes=int(stats.total_device_bytes),
        p2p_enabled=bool(stats.p2p_enabled),
    )


@dataclass
class Maxwell3DDDNpuResult:
    """Result returned by ``maxwell3d_dd_npu``."""

    receivers: np.ndarray
    ez_final: np.ndarray | None
    compute_seconds: float
    halo_comm_seconds: float
    malloc_h2d_seconds: float
    total_device_bytes: int
    p2p_enabled: bool


def maxwell3d_dd_npu(
    epsilon_r: np.ndarray | None,
    sigma: np.ndarray | None,
    grid_spacing,
    dt: float,
    source_amplitudes: np.ndarray,
    source_locations: np.ndarray,
    receiver_locations: np.ndarray,
    pml_width=6,
    devices: Sequence[int] = (0, 1),
    receiver_stride: int = 1,
    use_cache: bool = True,
    overlap: bool = True,
    return_ez_final: bool = True,
    shape: tuple[int, int, int] | None = None,
) -> Maxwell3DDDNpuResult:
    """Run native multi-NPU 3D Yee Maxwell forward propagation with Z-slab DD."""
    devs = _normalize_devices(devices)
    world_size = len(devs)
    user_shape = _validate_material_group(
        ("epsilon_r", "sigma"), (epsilon_r, sigma), shape
    )
    dz, dy, dx = spacing3d(grid_spacing)
    widths = widths3d(pml_width)
    grid = Grid3D(user_shape, widths, 1, alignment=8)
    _, ny, pitch = grid.padded
    lz, ly, lx = grid.logical
    layouts = partition_z_slabs(lz, halo=1, world_size=world_size)
    db = float(dt / MU0)

    q_all = np.ascontiguousarray(source_amplitudes, dtype=np.float32)
    shots, ns_all, nt = q_all.shape
    src_zyx = np.asarray(source_locations, dtype=np.int64)
    rec_zyx = np.asarray(receiver_locations, dtype=np.int64)
    nr_all = rec_zyx.shape[1]
    receiver_stride = _positive_int("receiver_stride", receiver_stride)
    sample_steps = (nt + receiver_stride - 1) // receiver_stride
    off_z, off_y, off_x = widths[0] + 1, widths[2] + 1, widths[4] + 1

    if epsilon_r is not None:
        eps_p = grid.extend(np.asarray(epsilon_r, dtype=np.float32)).astype(np.float32)
        sig_p = grid.extend(np.asarray(sigma, dtype=np.float32)).astype(np.float32)
        denom = eps_p * EPS0 + 0.5 * sig_p * float(dt)
        numer = eps_p * EPS0 - 0.5 * sig_p * float(dt)
        valid = denom > 0
        safe_d = np.where(valid, denom, np.float32(1.0))
        ca_p = np.where(valid, numer / safe_d, np.float32(0.0)).astype(np.float32)
        cb_p = np.where(valid, float(dt) / safe_d, np.float32(0.0)).astype(np.float32)

    rcfgs = (_M3DDRankCfg * world_size)()
    arr_keep = []
    ca_ptrs, cb_ptrs = (_FP * world_size)(), (_FP * world_size)()
    src_ptrs, rec_ptrs = (_IP * world_size)(), (_IP * world_size)()
    q_ptrs, out_ptrs, ez_ptrs = (
        (_FP * world_size)(),
        (_FP * world_size)(),
        (_FP * world_size)(),
    )
    rec_maps, out_bufs, ez_bufs = [], [], []

    for r, lay in enumerate(layouts):
        z_lo = lay.global_offset
        z_hi = z_lo + lay.local_nz

        src_flat, has_src = _map_rank_sources(
            src_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int32
        )

        owned_r, rec_flat = _map_rank_receivers(
            rec_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int32
        )
        nr_loc = len(owned_r)
        rec_maps.append(owned_r)

        if rec_flat is not None:
            out_buf = np.zeros((shots, sample_steps, nr_loc), dtype=np.float32)
            arr_keep.extend([rec_flat, out_buf])
            rec_ptrs[r] = rec_flat.ctypes.data_as(_IP)
            out_ptrs[r] = out_buf.ctypes.data_as(_FP)
            out_bufs.append(out_buf)
        else:
            out_bufs.append(None)

        if has_src:
            arr_keep.append(src_flat)
            src_ptrs[r] = src_flat.ctypes.data_as(_IP)
            q_ptrs[r] = q_all.ctypes.data_as(_FP)

        if epsilon_r is not None:
            for ptr_arr, full in ((ca_ptrs, ca_p), (cb_ptrs, cb_p)):
                sl = np.ascontiguousarray(full[z_lo:z_hi, :, :], dtype=np.float32)
                arr_keep.append(sl)
                ptr_arr[r] = sl.ctypes.data_as(_FP)

        if return_ez_final:
            ezb = np.zeros((shots, lay.local_nz, ny, pitch), dtype=np.float32)
            arr_keep.append(ezb)
            ez_ptrs[r] = ezb.ctypes.data_as(_FP)
            ez_bufs.append(ezb)
        else:
            ez_bufs.append(None)

        rcfgs[r] = _M3DDRankCfg(
            device=devs[r],
            local_nz=lay.local_nz,
            ny=ny,
            pitch=pitch,
            local_lz=lay.local_nz,
            ly=ly,
            lx=lx,
            ns_local=ns_all if has_src else 0,
            nr_local=nr_loc,
        )

    cfg = _M3DDConfig(
        world_size=world_size,
        shots=shots,
        nt=nt,
        receiver_stride=receiver_stride,
        sample_steps=sample_steps,
        use_cache=1 if use_cache else 0,
        overlap=1 if overlap else 0,
        dz=dz,
        dy=dy,
        dx=dx,
        db=db,
    )
    stats = _E3DDStats()
    rc = _lib().aw_m3_dd_forward(
        ctypes.byref(cfg),
        rcfgs,
        ca_ptrs,
        cb_ptrs,
        src_ptrs,
        rec_ptrs,
        q_ptrs,
        out_ptrs,
        ez_ptrs,
        ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"aw_m3_dd_forward failed with rc={rc}")

    receivers = _scatter_rank_receivers(rec_maps, out_bufs, shots, nr_all, sample_steps)
    ez_crop = (
        _stitch_and_crop_field(grid, layouts, ez_bufs, shots, 1)
        if return_ez_final
        else None
    )

    return Maxwell3DDDNpuResult(
        receivers=receivers,
        ez_final=ez_crop,
        compute_seconds=float(stats.total_compute_seconds),
        halo_comm_seconds=float(stats.halo_comm_seconds),
        malloc_h2d_seconds=float(stats.malloc_h2d_seconds),
        total_device_bytes=int(stats.total_device_bytes),
        p2p_enabled=bool(stats.p2p_enabled),
    )


@dataclass
class Scalar3DDDNpuResult:
    """Result returned by ``scalar3d_dd_npu``."""

    receivers: np.ndarray
    u_final: np.ndarray | None
    compute_seconds: float
    halo_comm_seconds: float
    malloc_h2d_seconds: float
    total_device_bytes: int
    p2p_enabled: bool


def scalar3d_dd_npu(
    velocity: np.ndarray | None,
    grid_spacing,
    dt: float,
    source_amplitudes: np.ndarray,
    source_locations: np.ndarray,
    receiver_locations: np.ndarray,
    pml_width=10,
    pml_freq: float = 25.0,
    max_velocity: float | None = None,
    devices: Sequence[int] = (0, 1),
    receiver_stride: int = 1,
    use_cache: bool = True,
    overlap: bool = True,
    return_u_final: bool = True,
    shape: tuple[int, int, int] | None = None,
) -> Scalar3DDDNpuResult:
    """Run native multi-NPU 3D 4th-order scalar acoustic forward propagation with Z-slab DD."""
    devs = _normalize_devices(devices)
    world_size = len(devs)
    user_shape = _validate_material_group(("velocity",), (velocity,), shape)
    dz, dy, dx = spacing3d(grid_spacing)
    widths = widths3d(pml_width)
    radius = 2
    grid = Grid3D(user_shape, widths, radius, alignment=8)
    nz, ny, pitch = grid.padded
    lz, ly, lx = grid.logical
    layouts = partition_z_slabs(lz, halo=radius, world_size=world_size)

    q_all = np.ascontiguousarray(source_amplitudes, dtype=np.float32)
    shots, ns_all, nt = q_all.shape
    src_zyx = np.asarray(source_locations, dtype=np.int64)
    rec_zyx = np.asarray(receiver_locations, dtype=np.int64)
    nr_all = rec_zyx.shape[1]
    receiver_stride = _positive_int("receiver_stride", receiver_stride)
    sample_steps = (nt + receiver_stride - 1) // receiver_stride
    off_z, off_y, off_x = widths[0] + radius, widths[2] + radius, widths[4] + radius

    if velocity is not None and max_velocity is None:
        vmax = float(np.max(velocity))
    else:
        vmax = 3000.0 if max_velocity is None else float(max_velocity)
    max_w = max(w * (dz, dy, dx)[i // 2] for i, w in enumerate(widths))
    pz_all, py_all, px_all = tuple(
        _profiles(
            grid.logical[ax],
            *widths[2 * ax : 2 * ax + 2],
            (dz, dy, dx)[ax],
            float(dt),
            vmax,
            float(pml_freq),
            max_w,
            np.float32,
            4,
        )
        for ax in range(3)
    )

    g_bounds = []
    for axis, length in enumerate(grid.logical):
        lo = min(widths[2 * axis] + 2 * radius, length - radius)
        hi = max(lo, length - widths[2 * axis + 1] - 2 * radius)
        g_bounds.append((lo, hi))
    g_fwd_lo_z, g_fwd_hi_z = g_bounds[0]
    fwd_lo_y, fwd_hi_y = g_bounds[1]
    fwd_lo_x, fwd_hi_x = g_bounds[2]

    if velocity is not None:
        ve = grid.extend(np.asarray(velocity, dtype=np.float32)).astype(np.float32)
        c_full = np.zeros((2, nz, ny, pitch), dtype=np.float32)
        act = (
            slice(radius, lz - radius),
            slice(radius, ly - radius),
            slice(radius, lx - radius),
        )
        va = ve[act]
        c_full[(0, *act)] = va * va * np.float32(dt * dt)

    rcfgs = (_S3DDRankCfg * world_size)()
    arr_keep = []
    c_ptrs, prof_ptrs = (_FP * world_size)(), (_FP * world_size)()
    src_ptrs, rec_ptrs = (_I64P * world_size)(), (_I64P * world_size)()
    q_ptrs, out_ptrs, u_ptrs = (
        (_FP * world_size)(),
        (_FP * world_size)(),
        (_FP * world_size)(),
    )
    rec_maps, out_bufs, u_bufs = [], [], []

    for r, lay in enumerate(layouts):
        z_lo = lay.global_offset
        z_hi = z_lo + lay.local_nz
        loc_nz = lay.local_nz

        loc_fwd_lo_z = max(radius, min(loc_nz - radius, g_fwd_lo_z - z_lo))
        loc_fwd_hi_z = max(loc_fwd_lo_z, min(loc_nz - radius, g_fwd_hi_z - z_lo))
        ex_psiz = (
            1
            if (
                (r > 0 and lay.z_start - radius < g_fwd_lo_z)
                or (r + 1 < world_size and lay.z_end + radius > g_fwd_hi_z)
            )
            else 0
        )

        off_ay = ((3 * loc_nz + 7) // 8) * 8
        off_ax = off_ay + ((3 * ny + 7) // 8) * 8
        pad_x = pitch + 16
        prof_loc = np.zeros(off_ax + 3 * pad_x + 3 * pitch, dtype=np.float32)
        for comp in range(3):
            prof_loc[comp * loc_nz : comp * loc_nz + loc_nz] = pz_all[comp, z_lo:z_hi]
            prof_loc[off_ay + comp * ny : off_ay + comp * ny + ly] = py_all[comp]
            prof_loc[
                off_ax + comp * pad_x + 8 : off_ax + comp * pad_x + 8 + lx
            ] = px_all[comp]
        x_idx = np.arange(pitch)
        phys_x = ((x_idx >= radius) & (x_idx < lx - radius)).astype(np.float32)
        fwd_x = phys_x * ((x_idx < fwd_lo_x) | (x_idx >= fwd_hi_x))
        off_phys = off_ax + 3 * pad_x
        prof_loc[off_phys : off_phys + pitch] = phys_x
        prof_loc[off_phys + pitch : off_phys + 2 * pitch] = fwd_x
        arr_keep.append(prof_loc)
        prof_ptrs[r] = prof_loc.ctypes.data_as(_FP)

        src_flat, has_src = _map_rank_sources(
            src_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int64
        )

        owned_r, rec_flat = _map_rank_receivers(
            rec_zyx, lay, off_z, off_y, off_x, ny, pitch, np.int64
        )
        nr_loc = len(owned_r)
        rec_maps.append(owned_r)

        if rec_flat is not None:
            ostr = ((sample_steps * nr_loc + 15) // 16) * 16
            out_buf = np.zeros((shots, ostr), dtype=np.float32)
            arr_keep.extend([rec_flat, out_buf])
            rec_ptrs[r] = rec_flat.ctypes.data_as(_I64P)
            out_ptrs[r] = out_buf.ctypes.data_as(_FP)
            out_bufs.append(out_buf)
        else:
            out_bufs.append(None)

        if has_src:
            arr_keep.append(src_flat)
            src_ptrs[r] = src_flat.ctypes.data_as(_I64P)
            q_ptrs[r] = q_all.ctypes.data_as(_FP)

        if velocity is not None:
            c_loc = np.ascontiguousarray(c_full[:, z_lo:z_hi, :, :], dtype=np.float32)
            arr_keep.append(c_loc)
            c_ptrs[r] = c_loc.ctypes.data_as(_FP)

        if return_u_final:
            ub = np.zeros((shots, loc_nz, ny, pitch), dtype=np.float32)
            arr_keep.append(ub)
            u_ptrs[r] = ub.ctypes.data_as(_FP)
            u_bufs.append(ub)
        else:
            u_bufs.append(None)

        rcfgs[r] = _S3DDRankCfg(
            device=devs[r],
            local_nz=loc_nz,
            ny=ny,
            pitch=pitch,
            local_lz=loc_nz,
            ly=ly,
            lx=lx,
            fwd_lo_z=loc_fwd_lo_z,
            fwd_hi_z=loc_fwd_hi_z,
            fwd_lo_y=fwd_lo_y,
            fwd_hi_y=fwd_hi_y,
            fwd_lo_x=fwd_lo_x,
            fwd_hi_x=fwd_hi_x,
            off_ay=off_ay,
            off_ax=off_ax,
            profiles_len=len(prof_loc),
            ns_local=ns_all if has_src else 0,
            nr_local=nr_loc,
            exchange_psiz=ex_psiz,
        )

    cfg = _S3DDConfig(
        world_size=world_size,
        shots=shots,
        nt=nt,
        receiver_stride=receiver_stride,
        sample_steps=sample_steps,
        use_cache=1 if use_cache else 0,
        overlap=1 if overlap else 0,
        dz=dz,
        dy=dy,
        dx=dx,
    )
    stats = _E3DDStats()
    rc = _lib().aw_s3_dd_forward(
        ctypes.byref(cfg),
        rcfgs,
        c_ptrs,
        prof_ptrs,
        src_ptrs,
        rec_ptrs,
        q_ptrs,
        out_ptrs,
        u_ptrs,
        ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f"aw_s3_dd_forward failed with rc={rc}")

    receivers = _scatter_rank_receivers(
        rec_maps, out_bufs, shots, nr_all, sample_steps, packed_2d=True
    )
    u_crop = (
        _stitch_and_crop_field(grid, layouts, u_bufs, shots, radius)
        if return_u_final
        else None
    )

    return Scalar3DDDNpuResult(
        receivers=receivers,
        u_final=u_crop,
        compute_seconds=float(stats.total_compute_seconds),
        halo_comm_seconds=float(stats.halo_comm_seconds),
        malloc_h2d_seconds=float(stats.malloc_h2d_seconds),
        total_device_bytes=int(stats.total_device_bytes),
        p2p_enabled=bool(stats.p2p_enabled),
    )
