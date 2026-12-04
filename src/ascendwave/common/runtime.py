"""Shared native library loading and CANN device discovery."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path


def library_path():
    return Path(
        os.environ.get(
            "ASCENDWAVE_LIBRARY",
            str(Path(__file__).resolve().parents[3] / "build/libascendwave.so"),
        )
    )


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
    if hasattr(lib, "aw_device_free_memory"):
        lib.aw_device_free_memory.argtypes = [
            ct.c_int,
            ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_uint64),
            ct.c_void_p,
            ct.c_size_t,
        ]
        lib.aw_device_free_memory.restype = ct.c_int
    return lib


def device_count():
    count, error = ct.c_uint32(), ct.create_string_buffer(2048)
    if _library().aw_device_count(ct.byref(count), error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))
    return count.value


def device_free_memory(device=0):
    """Return available HBM bytes on `device` (including pooled buffers), or None if unavailable."""
    try:
        lib = _library()
        if not hasattr(lib, "aw_device_free_memory"):
            return None
        free_b, total_b = ct.c_uint64(0), ct.c_uint64(0)
        error = ct.create_string_buffer(2048)
        if lib.aw_device_free_memory(
            int(device), ct.byref(free_b), ct.byref(total_b), error, len(error)
        ):
            return None
        return int(free_b.value)
    except Exception:
        return None
