"""Shared native library loading, CANN device discovery, and HCCL bindings."""

import atexit
import ctypes as ct
import os
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

_ERR_BUF_LEN = 2048
_SOC_BUF_LEN = 128

_HCCL_SIGNATURES: dict[str, tuple[list[object], object]] = {
    "aw_hccl_root_info_size": ([], ct.c_size_t),
    "aw_hccl_get_root_info": (
        [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t],
        ct.c_int,
    ),
    "aw_hccl_comm_init_root": (
        [
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.c_void_p,
            ct.c_size_t,
            ct.POINTER(ct.c_void_p),
            ct.c_void_p,
            ct.c_size_t,
        ],
        ct.c_int,
    ),
    "aw_hccl_comm_init_all": (
        [
            ct.POINTER(ct.c_int),
            ct.c_int,
            ct.POINTER(ct.c_void_p),
            ct.c_void_p,
            ct.c_size_t,
        ],
        ct.c_int,
    ),
    "aw_hccl_comm_destroy": (
        [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_size_t],
        ct.c_int,
    ),
    "aw_hccl_allreduce_f32_sum": (
        [
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_size_t,
        ],
        ct.c_int,
    ),
    "aw_hccl_allreduce_f32_sum_dev": (
        [
            ct.c_void_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_size_t,
        ],
        ct.c_int,
    ),
}

_HCCL_GROUP_LOCK = threading.Lock()
_HCCL_GROUP_CACHE: dict[tuple[int, ...], tuple["HcclCommunicator", ...]] = {}
_HCCL_ATEXIT_REGISTERED = False


def _clear_hccl_group_cache_atexit() -> None:
    try:
        clear_hccl_group_cache()
    except Exception:
        pass


def _ensure_hccl_atexit_locked() -> None:
    global _HCCL_ATEXIT_REGISTERED
    if not _HCCL_ATEXIT_REGISTERED:
        atexit.register(_clear_hccl_group_cache_atexit)
        _HCCL_ATEXIT_REGISTERED = True


@dataclass(frozen=True)
class DeviceInfo:
    """Runtime hardware properties reported for a single Ascend NPU device."""

    device: int
    soc_name: str
    aiv_cores: int
    aic_cores: int
    ub_bytes: int


def _require_int(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _normalize_devices(devices: Sequence[int]) -> tuple[int, ...]:
    if isinstance(devices, (str, bytes, bytearray)) or not isinstance(devices, Sequence):
        raise TypeError("devices must be a sequence of non-negative integer device ids")
    if len(devices) == 0:
        raise ValueError("devices must not be empty")
    normalized: list[int] = []
    seen: set[int] = set()
    for idx, raw in enumerate(devices):
        dev = _require_int(f"devices[{idx}]", raw)
        if dev < 0:
            raise ValueError(f"devices[{idx}] must be non-negative, got {dev}")
        if dev in seen:
            raise ValueError("devices must not contain duplicate device ids")
        seen.add(dev)
        normalized.append(dev)
    return tuple(normalized)


def _require_symbol(lib, name):
    fn = getattr(lib, name, None)
    if fn is None:
        raise RuntimeError(
            f"Installed libascendwave.so does not export {name}; "
            "rebuild with bash scripts/build_ascendc.sh"
        )
    return fn


def _require_hccl_symbol(lib, name):
    fn = _require_symbol(lib, name)
    argtypes, restype = _HCCL_SIGNATURES[name]
    if getattr(fn, "argtypes", None) != argtypes:
        fn.argtypes = argtypes
    if getattr(fn, "restype", None) != restype:
        fn.restype = restype
    return fn


def _decode_error(buf, fallback):
    text = buf.value.decode(errors="replace").strip()
    return text or fallback


def library_path():
    return Path(
        os.environ.get(
            "ASCENDWAVE_LIBRARY",
            str(Path(__file__).resolve().parents[3] / "build/libascendwave.so"),
        )
    )


def _bind_if_present(lib, name, argtypes, restype):
    fn = getattr(lib, name, None)
    if fn is not None:
        fn.argtypes = argtypes
        fn.restype = restype


@lru_cache(maxsize=1)
def _library():
    path = library_path()
    if not path.is_file():
        raise RuntimeError("Build Ascend C first: bash scripts/build_ascendc.sh")
    try:
        lib = ct.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(
            "Cannot load AscendWave; load CANN's set_env.sh and rebuild"
        ) from exc
    lib.aw_device_count.argtypes = [ct.POINTER(ct.c_uint32), ct.c_void_p, ct.c_size_t]
    lib.aw_device_count.restype = ct.c_int
    _bind_if_present(
        lib,
        "aw_device_free_memory",
        [
            ct.c_int,
            ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_uint64),
            ct.c_void_p,
            ct.c_size_t,
        ],
        ct.c_int,
    )
    _bind_if_present(
        lib,
        "aw_device_info",
        [
            ct.c_int,
            ct.POINTER(ct.c_int32),
            ct.POINTER(ct.c_int32),
            ct.POINTER(ct.c_uint64),
            ct.c_void_p,
            ct.c_size_t,
            ct.c_void_p,
            ct.c_size_t,
        ],
        ct.c_int,
    )
    # Bind all required HCCL symbols when present so device_count() still works on an
    # older build while any HCCL invocation raises an actionable rebuild RuntimeError.
    for name, (argtypes, restype) in _HCCL_SIGNATURES.items():
        _bind_if_present(lib, name, argtypes, restype)
    return lib


def device_count():
    count, error = ct.c_uint32(), ct.create_string_buffer(_ERR_BUF_LEN)
    if _library().aw_device_count(ct.byref(count), error, len(error)):
        raise RuntimeError(_decode_error(error, "aw_device_count failed"))
    return count.value


def device_free_memory(device=0):
    """Return available HBM bytes on `device` (including pooled buffers), or None if unavailable."""
    try:
        lib = _library()
        if not hasattr(lib, "aw_device_free_memory"):
            return None
        free_b, total_b = ct.c_uint64(0), ct.c_uint64(0)
        error = ct.create_string_buffer(_ERR_BUF_LEN)
        if lib.aw_device_free_memory(
            int(device), ct.byref(free_b), ct.byref(total_b), error, len(error)
        ):
            return None
        return int(free_b.value)
    except Exception:
        return None


def device_info(device=0):
    """Query cached runtime DeviceInfo (SoC name, core counts, and UB size) for `device`."""
    dev = _require_int("device", device)
    if dev < 0:
        raise ValueError(f"device must be non-negative, got {dev}")
    fn = _require_symbol(_library(), "aw_device_info")
    aiv = ct.c_int32(0)
    aic = ct.c_int32(0)
    ub = ct.c_uint64(0)
    soc = ct.create_string_buffer(_SOC_BUF_LEN)
    error = ct.create_string_buffer(_ERR_BUF_LEN)
    if fn(dev, ct.byref(aiv), ct.byref(aic), ct.byref(ub), soc, len(soc), error, len(error)):
        raise RuntimeError(_decode_error(error, "aw_device_info failed"))
    return DeviceInfo(
        device=dev,
        soc_name=soc.value.decode(errors="replace"),
        aiv_cores=int(aiv.value),
        aic_cores=int(aic.value),
        ub_bytes=int(ub.value),
    )


def _close_communicators(comms: Sequence["HcclCommunicator"]) -> BaseException | None:
    first_exc: BaseException | None = None
    for comm in comms:
        try:
            comm.close()
        except BaseException as exc:
            if first_exc is None:
                first_exc = exc
    return first_exc


class HcclCommunicator:
    """Context-managed wrapper around an Ascend HCCL communicator handle."""

    def __init__(self, handle, *, device, world_size, rank, _close_on_del: bool = True):
        dev = _require_int("device", device)
        size = _require_int("world_size", world_size)
        rk = _require_int("rank", rank)
        if dev < 0:
            raise ValueError(f"device must be non-negative, got {dev}")
        if size < 1:
            raise ValueError(f"world_size must be at least 1, got {size}")
        if rk < 0 or rk >= size:
            raise ValueError(f"rank must satisfy 0 <= rank < world_size, got {rk} for {size}")
        raw = handle.value if isinstance(handle, ct.c_void_p) else handle
        if not raw:
            raise ValueError("HCCL communicator handle must be non-null")
        self._handle = ct.c_void_p(raw)
        self.device = dev
        self.world_size = size
        self.rank = rk
        self._close_on_del = bool(_close_on_del)

    @property
    def closed(self):
        return self._handle is None

    @classmethod
    def get_root_info(cls):
        """Generate serialized HcclRootInfo bytes on the coordinating rank."""
        lib = _library()
        size_fn = _require_hccl_symbol(lib, "aw_hccl_root_info_size")
        get_fn = _require_hccl_symbol(lib, "aw_hccl_get_root_info")
        info_size = int(size_fn())
        if info_size <= 0:
            raise RuntimeError(f"invalid HCCL root info size: {info_size}")
        buf = ct.create_string_buffer(info_size)
        error = ct.create_string_buffer(_ERR_BUF_LEN)
        if get_fn(buf, info_size, error, len(error)):
            raise RuntimeError(_decode_error(error, "aw_hccl_get_root_info failed"))
        return bytes(buf.raw)

    @classmethod
    def from_root_info(cls, device, world_size, rank, root_info):
        """Join an HCCL communicator group initialized with root_info bytes from rank 0."""
        dev = _require_int("device", device)
        size = _require_int("world_size", world_size)
        rk = _require_int("rank", rank)
        if dev < 0:
            raise ValueError(f"device must be non-negative, got {dev}")
        if size < 1:
            raise ValueError(f"world_size must be at least 1, got {size}")
        if rk < 0 or rk >= size:
            raise ValueError(f"rank must satisfy 0 <= rank < world_size, got {rk} for {size}")
        raw = bytes(root_info)
        lib = _library()
        size_fn = _require_hccl_symbol(lib, "aw_hccl_root_info_size")
        init_fn = _require_hccl_symbol(lib, "aw_hccl_comm_init_root")
        expected = int(size_fn())
        if len(raw) != expected:
            raise ValueError(f"root_info must be {expected} bytes, got {len(raw)}")
        buf = ct.create_string_buffer(raw, expected)
        handle = ct.c_void_p(0)
        error = ct.create_string_buffer(_ERR_BUF_LEN)
        if init_fn(dev, size, rk, buf, expected, ct.byref(handle), error, len(error)):
            raise RuntimeError(_decode_error(error, "aw_hccl_comm_init_root failed"))
        return cls(handle, device=dev, world_size=size, rank=rk)

    @classmethod
    def init_all(cls, devices: Sequence[int]) -> tuple["HcclCommunicator", ...]:
        """Initialize a single-process HCCL communicator group over ``devices``."""
        dev_tuple = _normalize_devices(devices)
        n_ranks = len(dev_tuple)
        lib = _library()
        init_fn = _require_hccl_symbol(lib, "aw_hccl_comm_init_all")
        destroy_fn = _require_hccl_symbol(lib, "aw_hccl_comm_destroy")
        dev_arr = (ct.c_int * n_ranks)(*dev_tuple)
        comm_arr = (ct.c_void_p * n_ranks)()
        error = ct.create_string_buffer(_ERR_BUF_LEN)
        if init_fn(dev_arr, n_ranks, comm_arr, error, len(error)):
            raise RuntimeError(_decode_error(error, "aw_hccl_comm_init_all failed"))
        created: list[HcclCommunicator] = []
        try:
            for rank, dev in enumerate(dev_tuple):
                created.append(cls(comm_arr[rank], device=dev, world_size=n_ranks, rank=rank))
        except BaseException:
            _close_communicators(created)
            cleanup_err = ct.create_string_buffer(_ERR_BUF_LEN)
            for idx in range(len(created), n_ranks):
                raw_handle = comm_arr[idx]
                if raw_handle:
                    try:
                        destroy_fn(
                            ct.c_void_p(raw_handle),
                            dev_tuple[idx],
                            cleanup_err,
                            len(cleanup_err),
                        )
                    except Exception:
                        pass
            raise
        return tuple(created)

    def all_reduce_sum(self, array: np.ndarray) -> np.ndarray:
        """Sum-reduce a real floating ndarray across ranks via FP32 HCCL transport.

        The underlying ``aw_hccl_allreduce_f32_sum`` binding transfers and reduces
        contiguous ``float32`` elements using ``HCCL_DATA_TYPE_FP32``. Non-``float32``
        real floating arrays are cast to ``float32`` for the collective and cast back
        to the caller's dtype afterward; use explicit host reduction when ``float64``
        accumulation precision is required.
        """
        if self._handle is None:
            raise RuntimeError("HcclCommunicator is closed")
        arr = np.asarray(array)
        if not np.issubdtype(arr.dtype, np.floating):
            raise TypeError(
                f"HcclCommunicator.all_reduce_sum requires a real floating dtype, got {arr.dtype}"
            )
        if arr.size == 0:
            return np.array(arr, copy=True)
        fn = _require_hccl_symbol(_library(), "aw_hccl_allreduce_f32_sum")
        send = np.ascontiguousarray(arr, dtype=np.float32)
        recv = np.empty_like(send)
        error = ct.create_string_buffer(_ERR_BUF_LEN)
        if fn(
            self._handle,
            self.device,
            ct.c_void_p(send.ctypes.data),
            ct.c_void_p(recv.ctypes.data),
            ct.c_size_t(send.size),
            error,
            len(error),
        ):
            raise RuntimeError(_decode_error(error, "aw_hccl_allreduce_f32_sum failed"))
        if arr.dtype == np.float32:
            return recv
        return recv.astype(arr.dtype, copy=False)

    def close(self):
        """Destroy the underlying HCCL communicator (idempotent)."""
        handle = self._handle
        if handle is None:
            return
        self._handle = None
        fn = _require_hccl_symbol(_library(), "aw_hccl_comm_destroy")
        error = ct.create_string_buffer(_ERR_BUF_LEN)
        if fn(handle, self.device, error, len(error)):
            raise RuntimeError(_decode_error(error, "aw_hccl_comm_destroy failed"))

    def __enter__(self):
        if self._handle is None:
            raise RuntimeError("HcclCommunicator is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        if not getattr(self, "_close_on_del", True) or sys.is_finalizing():
            return
        if getattr(self, "_handle", None) is not None:
            try:
                self.close()
            except Exception:
                pass


def get_hccl_group(devices: Sequence[int]) -> tuple[HcclCommunicator, ...]:
    """Return a cached process-level HCCL communicator tuple for ordered ``devices``.

    Callers must treat returned communicators as borrowed from the cache and release
    them explicitly via ``clear_hccl_group_cache()`` rather than closing individual
    ranks directly. Cached communicators disable ``__del__`` teardown so interpreter
    shutdown cannot race against ACL or driver unload.
    """
    key = _normalize_devices(devices)
    while True:
        stale: tuple[HcclCommunicator, ...] | None = None
        with _HCCL_GROUP_LOCK:
            cached = _HCCL_GROUP_CACHE.get(key)
            if cached is not None and not any(comm.closed for comm in cached):
                return cached
            if cached is not None:
                stale = _HCCL_GROUP_CACHE.pop(key)
            else:
                group = HcclCommunicator.init_all(key)
                for comm in group:
                    comm._close_on_del = False
                _HCCL_GROUP_CACHE[key] = group
                _ensure_hccl_atexit_locked()
                return group
        _close_communicators(stale)


def clear_hccl_group_cache() -> None:
    """Destroy and remove all communicators held by the process-level HCCL cache."""
    with _HCCL_GROUP_LOCK:
        groups = list(reversed(_HCCL_GROUP_CACHE.values()))
        _HCCL_GROUP_CACHE.clear()
    first_exc: BaseException | None = None
    for group in groups:
        exc = _close_communicators(group)
        if first_exc is None and exc is not None:
            first_exc = exc
    if first_exc is not None:
        raise first_exc
