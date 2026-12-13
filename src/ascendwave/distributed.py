"""Shot-level multi-NPU execution and deterministic adjoint gradient reduction."""

import inspect
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass, replace
from time import perf_counter
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .common import runtime as _runtime
from .common.checkpoint import _as_sequence, _positive_int, partition_shots
from .elastic.elastic2d import ElasticGradient, elastic2d
from .elastic.elastic3d import elastic3d
from .maxwell.maxwell2d import MaxwellGradient, maxwell2d
from .maxwell.maxwell3d import maxwell3d
from .scalar.common import ScalarGradient
from .scalar.scalar2d import scalar2d
from .scalar.scalar3d import scalar3d

__all__ = [
    "Communicator",
    "DistributedResult",
    "reduce_gradient_tree",
    "run_multi_device",
]

_CALLBACK_PARAMS = ("forward_callback", "backward_callback", "callback")
_SHOT_ARRAY_PARAMS = ("source_amplitudes", "source_locations", "receiver_locations")
_BUDGET_PARAMS = ("memory_budget_bytes", "budget_bytes")
_SHOT_GRADIENT_FIELDS = frozenset(
    {"source_amplitudes", "initial_state", "initial_state_grad"}
)
_METADATA_GRADIENT_FIELDS = frozenset(
    {"elapsed_seconds", "compute_seconds", "timings"}
)
_NATIVE_FP32_SOLVERS = (
    scalar2d,
    scalar3d,
    maxwell2d,
    maxwell3d,
    elastic2d,
    elastic3d,
)
_AUTO_BUDGET_FRACTION = 0.8


@runtime_checkable
class Communicator(Protocol):
    """Collective interface matching ``ascendwave.common.runtime.HcclCommunicator``."""

    def all_reduce_sum(self, array: np.ndarray) -> np.ndarray:
        """Return the element-wise sum of ``array`` across all participating ranks."""
        ...


def _validate_communicator(communicator: Any) -> None:
    if not hasattr(communicator, "all_reduce_sum") or not callable(
        communicator.all_reduce_sum
    ):
        raise TypeError("communicator must expose a callable all_reduce_sum(array)")


def _validate_communicator_group(
    communicators: Any, expected_len: int, *, source: str
) -> tuple[Communicator, ...]:
    items = _as_sequence(source, communicators)
    if len(items) != expected_len:
        raise ValueError(
            f"{source} length {len(items)} does not match active device count {expected_len}"
        )
    for comm in items:
        _validate_communicator(comm)
    return tuple(items)


def _ordered_mapping_keys(mapping: Mapping[Any, Any]) -> tuple[Any, ...]:
    keys = list(mapping.keys())
    try:
        return tuple(sorted(keys))
    except TypeError:
        return tuple(
            sorted(keys, key=lambda item: (type(item).__qualname__, repr(item)))
        )


def _validate_model_grad_arrays(
    arrays: Sequence[Any], field_label: str
) -> tuple[tuple[int, ...], np.dtype]:
    first = arrays[0]
    if not isinstance(first, np.ndarray):
        raise TypeError(
            f"shard 0 returned {type(first).__name__} for model gradient field {field_label!r}"
        )
    for idx, arr in enumerate(arrays[1:], start=1):
        if not isinstance(arr, np.ndarray):
            raise TypeError(
                f"shard {idx} returned {type(arr).__name__} for model gradient field {field_label!r}"
            )
        if arr.shape != first.shape:
            raise ValueError(
                f"shard {idx} shape {arr.shape} != shard 0 shape {first.shape} "
                f"for model gradient field {field_label!r}"
            )
        if arr.dtype != first.dtype:
            raise ValueError(
                f"shard {idx} dtype {arr.dtype} != shard 0 dtype {first.dtype} "
                f"for model gradient field {field_label!r}"
            )
    return first.shape, first.dtype


def _validate_grad_dataclass_shards(active_grads: Sequence[Any]) -> Any:
    first = active_grads[0]
    if not is_dataclass(first) or isinstance(first, type):
        raise TypeError(
            f"expected solver backward() to return a dataclass instance, "
            f"got {type(first).__name__}"
        )
    grad_type = type(first)
    for idx, grad in enumerate(active_grads[1:], start=1):
        if type(grad) is not grad_type:
            raise TypeError(
                f"shard {idx} returned {type(grad).__name__}, "
                f"expected {grad_type.__name__}"
            )
    return first


def _assemble_grad_dataclass(
    active_grads: Sequence[Any],
    resolve_field: Callable[[str, list[Any]], Any],
) -> Any:
    first = active_grads[0]
    updates: dict[str, Any] = {}
    extra_attrs: dict[str, Any] = {}
    for f in fields(first):
        values = [getattr(grad, f.name) for grad in active_grads]
        if all(val is None for val in values):
            merged_val: Any = None
        elif f.name in _SHOT_GRADIENT_FIELDS:
            merged_val = _concat_shot_values(values, f.name)
        elif f.name in _METADATA_GRADIENT_FIELDS:
            non_none = [val for val in values if val is not None]
            if isinstance(non_none[0], Mapping):
                merged_val = {"shard_timings": [dict(val) for val in non_none]}
            elif isinstance(
                non_none[0], (int, float, np.integer, np.floating)
            ) and not isinstance(non_none[0], (bool, np.bool_)):
                merged_val = max(float(val) for val in non_none)
            else:
                merged_val = non_none[0]
        else:
            merged_val = resolve_field(f.name, values)

        if f.init:
            updates[f.name] = merged_val
        else:
            extra_attrs[f.name] = merged_val

    combined = replace(first, **updates)
    for name, value in extra_attrs.items():
        object.__setattr__(combined, name, value)
    return combined


def _plan_mapping_reduction(
    values: Sequence[Any],
    prefix: tuple[Any, ...],
    plan: list[tuple[tuple[Any, ...], tuple[int, ...], np.dtype]],
) -> None:
    field_label = ".".join(str(part) for part in prefix)
    first = values[0]
    if not isinstance(first, Mapping):
        raise ValueError(f"inconsistent type for gradient field {field_label!r}")
    key_set = set(first.keys())
    for idx, item in enumerate(values[1:], start=1):
        if not isinstance(item, Mapping) or set(item.keys()) != key_set:
            raise ValueError(f"shard {idx} keys mismatch for gradient field {field_label!r}")
    for key in _ordered_mapping_keys(first):
        items = [item[key] for item in values]
        path = (*prefix, key)
        sub_label = f"{field_label}[{key!r}]"
        if all(val is None for val in items):
            continue
        if any(val is None for val in items):
            raise ValueError(f"inconsistent None for gradient field {sub_label!r}")
        if isinstance(items[0], np.ndarray) or any(
            isinstance(val, np.ndarray) for val in items
        ):
            shape, dtype = _validate_model_grad_arrays(items, sub_label)
            plan.append((path, shape, dtype))
        elif isinstance(items[0], Mapping) or any(
            isinstance(val, Mapping) for val in items
        ):
            _plan_mapping_reduction(items, path, plan)


def _build_reduction_plan(
    active_grads: Sequence[Any],
) -> list[tuple[tuple[Any, ...], tuple[int, ...], np.dtype]]:
    first = _validate_grad_dataclass_shards(active_grads)
    plan: list[tuple[tuple[Any, ...], tuple[int, ...], np.dtype]] = []
    for f in fields(first):
        values = [getattr(grad, f.name) for grad in active_grads]
        if (
            all(val is None for val in values)
            or f.name in _SHOT_GRADIENT_FIELDS
            or f.name in _METADATA_GRADIENT_FIELDS
        ):
            continue
        if isinstance(values[0], np.ndarray) or any(
            isinstance(val, np.ndarray) for val in values
        ):
            if any(val is None for val in values):
                raise ValueError(
                    f"inconsistent None for model gradient field {f.name!r}"
                )
            shape, dtype = _validate_model_grad_arrays(values, f.name)
            plan.append(((f.name,), shape, dtype))
        elif isinstance(values[0], Mapping) or any(
            isinstance(val, Mapping) for val in values
        ):
            if any(val is None for val in values):
                raise ValueError(
                    f"inconsistent None for model gradient field {f.name!r}"
                )
            _plan_mapping_reduction(values, (f.name,), plan)
    return plan


def _get_grad_path(grad: Any, path: tuple[Any, ...]) -> np.ndarray:
    current = getattr(grad, path[0])
    for key in path[1:]:
        current = current[key]
    return current


def _apply_reduced_mapping(
    template: Mapping[Any, Any],
    prefix: tuple[Any, ...],
    reduced_map: Mapping[tuple[Any, ...], np.ndarray],
) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for key in _ordered_mapping_keys(template):
        val = template[key]
        path = (*prefix, key)
        if path in reduced_map:
            out[key] = reduced_map[path]
        elif isinstance(val, Mapping):
            out[key] = _apply_reduced_mapping(val, path, reduced_map)
        else:
            out[key] = val
    return out


def _assemble_reduced_gradients(
    active_grads: Sequence[Any],
    reduced_map: Mapping[tuple[Any, ...], np.ndarray],
) -> Any:
    def _resolve(name: str, values: list[Any]) -> Any:
        path = (name,)
        if path in reduced_map:
            return reduced_map[path]
        if isinstance(values[0], Mapping):
            return _apply_reduced_mapping(values[0], path, reduced_map)
        return values[0]

    return _assemble_grad_dataclass(active_grads, _resolve)


def _var_keyword_name(sig: inspect.Signature) -> str | None:
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return name
    return None


def _has_arg(bound: inspect.BoundArguments, var_kw: str | None, name: str) -> bool:
    if name in bound.arguments:
        return True
    if var_kw is not None and var_kw in bound.arguments:
        return name in bound.arguments[var_kw]
    return False


def _get_arg(
    bound: inspect.BoundArguments,
    var_kw: str | None,
    name: str,
    default: Any = None,
) -> Any:
    if name in bound.arguments:
        return bound.arguments[name]
    if var_kw is not None and var_kw in bound.arguments:
        return bound.arguments[var_kw].get(name, default)
    return default


def _set_arg(
    sig: inspect.Signature,
    arguments: dict[str, Any],
    var_kw: str | None,
    name: str,
    value: Any,
) -> None:
    if name in sig.parameters and name != var_kw:
        arguments[name] = value
    elif var_kw is not None:
        extra = dict(arguments.get(var_kw, {}))
        extra[name] = value
        arguments[var_kw] = extra
    else:
        raise TypeError(f"solver does not accept parameter {name!r}")


def _solver_name(solver: Callable[..., Any]) -> str:
    return getattr(solver, "__qualname__", getattr(solver, "__name__", repr(solver)))


def _infer_model_schema(
    bound: inspect.BoundArguments,
    var_kw: str | None,
) -> tuple[type, tuple[str, ...]] | None:
    if all(_has_arg(bound, var_kw, name) for name in ("lamb", "mu", "buoyancy")):
        return ElasticGradient, ("lamb", "mu", "buoyancy")
    if all(_has_arg(bound, var_kw, name) for name in ("epsilon_r", "sigma")):
        return MaxwellGradient, ("epsilon_r", "sigma")
    if _has_arg(bound, var_kw, "velocity"):
        return ScalarGradient, ("velocity",)
    return None


def _is_native_fp32_solver(solver: Callable[..., Any]) -> bool:
    return any(solver is native for native in _NATIVE_FP32_SOLVERS)


def _infer_model_dtype(
    solver: Callable[..., Any],
    bound: inspect.BoundArguments,
    var_kw: str | None,
    param_name: str,
) -> np.dtype:
    if _is_native_fp32_solver(solver):
        return np.dtype(np.float32)
    arr = np.asarray(_get_arg(bound, var_kw, param_name))
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(
        arr.dtype, np.complexfloating
    ):
        return arr.dtype
    return np.dtype(np.float32)


def _infer_spatial_ndim(bound: inspect.BoundArguments, var_kw: str | None) -> int | None:
    schema = _infer_model_schema(bound, var_kw)
    if schema is not None:
        return int(np.asarray(_get_arg(bound, var_kw, schema[1][0])).ndim)
    for loc_name in ("source_locations", "receiver_locations"):
        loc = _get_arg(bound, var_kw, loc_name)
        if loc is not None:
            arr = np.asarray(loc)
            if arr.ndim == 3 and arr.shape[2] >= 1:
                return int(arr.shape[2])
    return None


def _infer_total_shots(bound: inspect.BoundArguments, var_kw: str | None) -> int:
    amplitudes = _get_arg(bound, var_kw, "source_amplitudes")
    sources = _get_arg(bound, var_kw, "source_locations")
    receivers = _get_arg(bound, var_kw, "receiver_locations")

    q = None if amplitudes is None else np.asarray(amplitudes)
    if q is not None:
        if q.ndim != 3 or q.shape[0] < 1 or q.shape[-1] < 1:
            raise ValueError(
                "source_amplitudes must be [shot,source,time] with positive shots/time"
            )
        shots = int(q.shape[0])
    elif sources is not None:
        s = np.asarray(sources)
        if s.ndim != 3 or s.shape[0] < 1:
            raise ValueError("source_locations must be [shot,source,dimension]")
        shots = int(s.shape[0])
    else:
        shots = 1

    for name, value in (
        ("source_locations", sources),
        ("receiver_locations", receivers),
    ):
        if value is None:
            continue
        arr = np.asarray(value)
        if arr.ndim != 3 or arr.shape[0] != shots:
            raise ValueError(
                f"{name} must have shape [shot,count,dimension] with {shots} shots"
            )

    initial_state = _get_arg(bound, var_kw, "initial_state")
    if initial_state is not None:
        if not isinstance(initial_state, Mapping):
            raise TypeError("initial_state must be a mapping of field names to arrays")
        nd = _infer_spatial_ndim(bound, var_kw)
        for field_name, field_val in initial_state.items():
            arr = np.asarray(field_val)
            if nd is None:
                if arr.ndim >= 1 and arr.shape[0] not in (1, shots):
                    raise ValueError(
                        f"initial_state[{field_name!r}] leading dimension "
                        f"{arr.shape[0]} does not match total_shots={shots}"
                    )
            elif arr.ndim == nd:
                continue
            elif arr.ndim == nd + 1:
                if arr.shape[0] not in (1, shots):
                    raise ValueError(
                        f"initial_state[{field_name!r}] leading dimension "
                        f"{arr.shape[0]} does not match total_shots={shots}"
                    )
            else:
                raise ValueError(
                    f"initial_state[{field_name!r}] must have {nd} or {nd + 1} "
                    f"dimensions, got {arr.ndim}"
                )

    return shots


def _slice_initial_state(
    initial_state: Mapping[str, Any],
    shot_slice: slice,
    total_shots: int,
    spatial_ndim: int | None,
) -> dict[str, Any]:
    sliced: dict[str, Any] = {}
    for field_name, field_val in initial_state.items():
        arr = np.asarray(field_val)
        if spatial_ndim is not None and arr.ndim == spatial_ndim:
            sliced[field_name] = field_val
        elif arr.ndim >= 1 and arr.shape[0] == total_shots and total_shots > 1:
            sliced[field_name] = np.ascontiguousarray(arr[shot_slice])
        elif arr.ndim >= 1 and arr.shape[0] == 1:
            sliced[field_name] = field_val
        else:
            sliced[field_name] = np.ascontiguousarray(arr[shot_slice])
    return sliced


def _build_shard_call(
    sig: inspect.Signature,
    bound: inspect.BoundArguments,
    var_kw: str | None,
    shot_slice: slice,
    total_shots: int,
    spatial_ndim: int | None,
    device: int,
    budget_param: str | None,
    budget_bytes: int | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    arguments = dict(bound.arguments)
    if var_kw is not None and var_kw in arguments:
        arguments[var_kw] = dict(arguments[var_kw])

    for name in _SHOT_ARRAY_PARAMS:
        value = _get_arg(bound, var_kw, name)
        if value is not None:
            shard_arr = np.ascontiguousarray(np.asarray(value)[shot_slice])
            _set_arg(sig, arguments, var_kw, name, shard_arr)

    initial_state = _get_arg(bound, var_kw, "initial_state")
    if initial_state:
        shard_state = _slice_initial_state(
            initial_state, shot_slice, total_shots, spatial_ndim
        )
        _set_arg(sig, arguments, var_kw, "initial_state", shard_state)

    _set_arg(sig, arguments, var_kw, "device", int(device))
    if budget_param is not None and budget_bytes is not None:
        _set_arg(sig, arguments, var_kw, budget_param, int(budget_bytes))

    shard_bound = inspect.BoundArguments(sig, arguments)
    return shard_bound.args, shard_bound.kwargs


def _infer_empty_receivers(
    solver: Callable[..., Any],
    bound: inspect.BoundArguments,
    var_kw: str | None,
) -> np.ndarray | None:
    amplitudes = _get_arg(bound, var_kw, "source_amplitudes")
    receivers = _get_arg(bound, var_kw, "receiver_locations")
    nt_arg = _get_arg(bound, var_kw, "nt")
    stride_arg = _get_arg(bound, var_kw, "receiver_stride", 1)
    if nt_arg is not None:
        nt = _positive_int("nt", nt_arg)
    elif amplitudes is not None:
        nt = int(np.asarray(amplitudes).shape[-1])
    else:
        return None
    stride = _positive_int("receiver_stride", stride_arg)
    nout = (nt - 1) // stride + 1
    nr = 0 if receivers is None else int(np.asarray(receivers).shape[1])
    schema = _infer_model_schema(bound, var_kw)
    if schema is not None:
        dtype = _infer_model_dtype(solver, bound, var_kw, schema[1][0])
    elif amplitudes is not None and np.issubdtype(
        np.asarray(amplitudes).dtype, np.floating
    ):
        dtype = np.asarray(amplitudes).dtype
    else:
        dtype = np.dtype(np.float32)
    return np.empty((0, nr, nout), dtype=dtype)


def _build_inactive_grad_factory(
    solver: Callable[..., Any],
    bound: inspect.BoundArguments,
    var_kw: str | None,
) -> Callable[[], Any] | None:
    schema = _infer_model_schema(bound, var_kw)
    if schema is None:
        return None
    grad_cls, param_names = schema
    model_specs = tuple(
        (
            name,
            tuple(np.asarray(_get_arg(bound, var_kw, name)).shape),
            _infer_model_dtype(solver, bound, var_kw, name),
        )
        for name in param_names
    )
    amplitudes = _get_arg(bound, var_kw, "source_amplitudes")
    sources = _get_arg(bound, var_kw, "source_locations")
    nt_arg = _get_arg(bound, var_kw, "nt")
    primary_dtype = model_specs[0][2]
    if amplitudes is not None:
        q_arr = np.asarray(amplitudes)
        q_dtype = (
            np.dtype(np.float32)
            if _is_native_fp32_solver(solver)
            else (
                q_arr.dtype
                if np.issubdtype(q_arr.dtype, np.floating)
                else primary_dtype
            )
        )
        source_spec: tuple[tuple[int, ...], np.dtype] | None = (
            (0, *q_arr.shape[1:]),
            q_dtype,
        )
    elif nt_arg is not None:
        ns = 0 if sources is None else int(np.asarray(sources).shape[1])
        source_spec = ((0, ns, _positive_int("nt", nt_arg)), primary_dtype)
    else:
        source_spec = None

    def make_zero_grad() -> Any:
        payload: dict[str, Any] = {
            name: np.zeros(shape, dtype=dtype) for name, shape, dtype in model_specs
        }
        payload["source_amplitudes"] = (
            None
            if source_spec is None
            else np.empty(source_spec[0], dtype=source_spec[1])
        )
        if grad_cls is ScalarGradient:
            payload["elapsed_seconds"] = 0.0
            payload["compute_seconds"] = None
            payload["timings"] = {}
        return grad_cls(**payload)

    return make_zero_grad


def _extract_peak_bytes(result: Any) -> int:
    if result is None:
        return 0
    dev_bytes = getattr(result, "device_bytes", None)
    if dev_bytes is not None and not isinstance(dev_bytes, (bool, np.bool_)):
        return int(dev_bytes)
    for attr in ("storage_plan", "checkpoint_plan"):
        plan = getattr(result, attr, None)
        if plan is not None and getattr(plan, "estimated_peak_bytes", None) is not None:
            return int(plan.estimated_peak_bytes)
    return 0


def _update_peak_from_grad(current: int, grad: Any) -> int:
    timings = getattr(grad, "timings", None)
    if isinstance(timings, Mapping):
        peak = timings.get("native_device_peak_bytes")
        if peak is not None and not isinstance(peak, (bool, np.bool_)):
            return max(current, int(peak))
    return current


def _close_shards(shards: Sequence[Any]) -> BaseException | None:
    first_exc: BaseException | None = None
    for shard in shards:
        if shard is None:
            continue
        close_fn = getattr(shard, "close", None)
        if not callable(close_fn):
            continue
        try:
            close_fn()
        except BaseException as exc:
            if first_exc is None:
                first_exc = exc
    return first_exc


def _sum_arrays_ordered(arrays: Sequence[np.ndarray], field_name: str) -> np.ndarray:
    first = arrays[0]
    expected_shape = first.shape
    target_dtype = first.dtype
    for idx, arr in enumerate(arrays[1:], start=1):
        if arr.shape != expected_shape:
            raise ValueError(
                f"shard {idx} shape {arr.shape} != shard 0 shape {expected_shape} "
                f"for model gradient field {field_name!r}"
            )
    if np.issubdtype(target_dtype, np.floating):
        acc = np.zeros(expected_shape, dtype=np.float64)
        for arr in arrays:
            acc += np.asarray(arr, dtype=np.float64)
        return acc.astype(target_dtype, copy=False)
    if np.issubdtype(target_dtype, np.complexfloating):
        acc = np.zeros(expected_shape, dtype=np.complex128)
        for arr in arrays:
            acc += np.asarray(arr, dtype=np.complex128)
        return acc.astype(target_dtype, copy=False)
    acc = np.array(first, copy=True)
    for arr in arrays[1:]:
        acc += arr
    return acc


def _concat_shot_values(values: Sequence[Any], field_name: str) -> Any:
    if all(val is None for val in values):
        return None
    if any(val is None for val in values):
        raise ValueError(f"inconsistent None for shot gradient field {field_name!r}")
    first = values[0]
    if isinstance(first, np.ndarray):
        if len(values) == 1:
            return np.ascontiguousarray(first)
        return np.concatenate(values, axis=0)
    if isinstance(first, Mapping):
        keys = tuple(first.keys())
        for idx, item in enumerate(values[1:], start=1):
            if not isinstance(item, Mapping) or tuple(item.keys()) != keys:
                raise ValueError(
                    f"shard {idx} keys mismatch for shot gradient field {field_name!r}"
                )
        return {
            key: _concat_shot_values([item[key] for item in values], f"{field_name}[{key!r}]")
            for key in keys
        }
    raise TypeError(
        f"unsupported type {type(first).__name__} for shot gradient field {field_name!r}"
    )


def _merge_model_mapping(values: Sequence[Mapping[str, Any]], field_name: str) -> dict:
    keys = tuple(values[0].keys())
    for idx, item in enumerate(values[1:], start=1):
        if not isinstance(item, Mapping) or tuple(item.keys()) != keys:
            raise ValueError(
                f"shard {idx} keys mismatch for gradient field {field_name!r}"
            )
    merged: dict[str, Any] = {}
    for key in keys:
        items = [item[key] for item in values]
        if all(val is None for val in items):
            merged[key] = None
        elif any(val is None for val in items):
            raise ValueError(
                f"inconsistent None for gradient field {field_name}[{key!r}]"
            )
        elif isinstance(items[0], np.ndarray):
            merged[key] = _sum_arrays_ordered(items, f"{field_name}[{key!r}]")
        elif isinstance(items[0], Mapping):
            merged[key] = _merge_model_mapping(items, f"{field_name}[{key!r}]")
        else:
            merged[key] = items[0]
    return merged


def _merge_shard_gradients(active_grads: Sequence[Any]) -> Any:
    _validate_grad_dataclass_shards(active_grads)

    def _resolve(name: str, values: list[Any]) -> Any:
        if isinstance(values[0], np.ndarray) or any(
            isinstance(val, np.ndarray) for val in values
        ):
            if any(val is None for val in values):
                raise ValueError(
                    f"inconsistent None for model gradient field {name!r}"
                )
            return _sum_arrays_ordered(values, name)
        if isinstance(values[0], Mapping):
            if any(val is None for val in values):
                raise ValueError(
                    f"inconsistent None for model gradient field {name!r}"
                )
            return _merge_model_mapping(values, name)
        return values[0]

    return _assemble_grad_dataclass(active_grads, _resolve)


def _all_reduce_array(array: np.ndarray, communicator: Communicator) -> np.ndarray:
    reduced = np.asarray(communicator.all_reduce_sum(array))
    if reduced.shape != array.shape:
        raise RuntimeError(
            f"communicator.all_reduce_sum returned shape {reduced.shape}, "
            f"expected {array.shape}"
        )
    return reduced


def reduce_gradient_tree(local_grad: Any, communicator: Communicator) -> Any:
    """All-reduce model gradient arrays in ``local_grad`` while leaving shot shards local.

    Supports solver gradient dataclasses (``ScalarGradient``, ``MaxwellGradient``,
    ``ElasticGradient``), nested mappings, tuples/lists, ``np.ndarray``, and
    ``None``. Fields indexed by shot (such as ``source_amplitudes``) and scalar
    timing metadata fields are returned without collective reduction.
    """
    _validate_communicator(communicator)
    if local_grad is None:
        return None
    if isinstance(local_grad, np.ndarray):
        return _all_reduce_array(local_grad, communicator)
    if is_dataclass(local_grad) and not isinstance(local_grad, type):
        updates: dict[str, Any] = {}
        extra_attrs: dict[str, Any] = {}
        for f in fields(local_grad):
            value = getattr(local_grad, f.name)
            if value is None or f.name in _SHOT_GRADIENT_FIELDS:
                reduced = value
            elif f.name in _METADATA_GRADIENT_FIELDS:
                reduced = dict(value) if isinstance(value, Mapping) else value
            elif isinstance(value, np.ndarray):
                reduced = _all_reduce_array(value, communicator)
            elif isinstance(value, Mapping):
                reduced = reduce_gradient_tree(value, communicator)
            else:
                reduced = value
            if f.init:
                updates[f.name] = reduced
            else:
                extra_attrs[f.name] = reduced
        out = replace(local_grad, **updates)
        for name, value in extra_attrs.items():
            object.__setattr__(out, name, value)
        return out
    if isinstance(local_grad, Mapping):
        return {
            key: (
                local_grad[key]
                if key in _SHOT_GRADIENT_FIELDS or key in _METADATA_GRADIENT_FIELDS
                else reduce_gradient_tree(local_grad[key], communicator)
            )
            for key in _ordered_mapping_keys(local_grad)
        }
    if isinstance(local_grad, tuple):
        return tuple(reduce_gradient_tree(item, communicator) for item in local_grad)
    if isinstance(local_grad, list):
        return [reduce_gradient_tree(item, communicator) for item in local_grad]
    return local_grad


def _run_indexed_tasks(
    items: Sequence[tuple[int, Callable[[], Any]]],
    *,
    close_on_error: bool = False,
) -> tuple[dict[int, Any], dict[int, float]]:
    if not items:
        return {}, {}
    if len(items) == 1:
        idx, fn = items[0]
        started = perf_counter()
        value = fn()
        return {idx: value}, {idx: perf_counter() - started}

    def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
        started = perf_counter()
        return fn(), perf_counter() - started

    outputs: dict[int, Any] = {}
    elapsed: dict[int, float] = {}
    first_exc: BaseException | None = None
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        futures = [(idx, pool.submit(timed, fn)) for idx, fn in items]
        for idx, future in futures:
            try:
                value, duration = future.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
            else:
                outputs[idx] = value
                elapsed[idx] = duration
    if first_exc is not None:
        if close_on_error:
            _close_shards(list(outputs.values()))
        raise first_exc
    return outputs, elapsed


class DistributedResult:
    """Handle holding shot-sharded forward outputs and optional adjoint contexts."""

    def __init__(
        self,
        *,
        receivers: np.ndarray | None,
        devices: tuple[int, ...],
        rank: int,
        world_size: int,
        backend: str,
        slices: tuple[slice, ...],
        active_ranks: int,
        timings: dict[str, Any],
        shard_results: tuple[Any, ...],
        shard_peak_bytes: tuple[int, ...],
        requires_grad: bool,
        reduce_mode: str = "none",
        communicator: Communicator | None = None,
        communicators: tuple[Communicator, ...] | None = None,
        inactive_grad_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.receivers = receivers
        self.devices = devices
        self.rank = rank
        self.world_size = world_size
        self.backend = backend
        self.reduce_mode = reduce_mode
        self.slices = slices
        self.active_ranks = active_ranks
        self.timings = timings
        self.shard_results = shard_results
        self.shard_peak_bytes = shard_peak_bytes
        self._requires_grad = bool(requires_grad)
        self._communicator = communicator
        self._communicators = communicators
        self._inactive_grad_factory = inactive_grad_factory
        self._closed = False

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    def backward(self, receiver_gradient: np.ndarray | None, **kwargs: Any) -> Any:
        """Execute adjoint backpropagation across active shards and reduce gradients."""
        if self._closed:
            raise RuntimeError("backward() called on a closed DistributedResult")
        if not self._requires_grad:
            raise RuntimeError("backward() requires requires_grad=True")

        if self.backend == "threads":
            if self.receivers is not None:
                grad_arr = np.asarray(receiver_gradient)
                if grad_arr.shape != self.receivers.shape:
                    raise ValueError(
                        f"receiver_gradient shape {grad_arr.shape} != "
                        f"receivers {self.receivers.shape}"
                    )
            else:
                grad_arr = receiver_gradient

            active_items: list[tuple[int, Any, np.ndarray | None]] = []
            for idx, shard in enumerate(self.shard_results):
                if shard is None:
                    continue
                sl = self.slices[idx]
                local_rec_grad = (
                    None if grad_arr is None else np.ascontiguousarray(grad_arr[sl])
                )
                active_items.append((idx, shard, local_rec_grad))

            if self.reduce_mode == "hccl" and len(active_items) > 1:
                if self._communicators is None or len(self._communicators) != len(
                    active_items
                ):
                    raise RuntimeError(
                        "HCCL communicator group is missing or does not match active shards"
                    )
                combined, backward_s, reduce_s, elapsed, active_grads = (
                    self._backward_threads_hccl(active_items, kwargs)
                )
                active_indices = [idx for idx, _, _ in active_items]
                peaks = list(self.shard_peak_bytes)
                for idx, local_grad in zip(active_indices, active_grads, strict=True):
                    peaks[idx] = _update_peak_from_grad(peaks[idx], local_grad)
                self.shard_peak_bytes = tuple(peaks)
            else:
                tasks = [
                    (idx, lambda s=shard, g=local_rec_grad: s.backward(g, **kwargs))
                    for idx, shard, local_rec_grad in active_items
                ]
                bwd_started = perf_counter()
                outputs, elapsed = _run_indexed_tasks(tasks)
                backward_s = perf_counter() - bwd_started

                active_indices = sorted(outputs)
                active_grads = [outputs[idx] for idx in active_indices]
                peaks = list(self.shard_peak_bytes)
                for idx in active_indices:
                    peaks[idx] = _update_peak_from_grad(peaks[idx], outputs[idx])
                self.shard_peak_bytes = tuple(peaks)

                reduce_started = perf_counter()
                combined = _merge_shard_gradients(active_grads)
                reduce_s = perf_counter() - reduce_started

            self.timings["backward_s"] = backward_s
            self.timings["reduce_s"] = reduce_s
            self.timings["shard_backward_s"] = [
                elapsed.get(idx, 0.0) for idx in range(self.world_size)
            ]
            return combined

        # SPMD rank mode
        local_shard = self.shard_results[0]
        if local_shard is not None:
            if self.receivers is not None:
                grad_arr = np.asarray(receiver_gradient)
                if grad_arr.shape != self.receivers.shape:
                    raise ValueError(
                        f"receiver_gradient shape {grad_arr.shape} != "
                        f"receivers {self.receivers.shape}"
                    )
            else:
                grad_arr = receiver_gradient
            bwd_started = perf_counter()
            local_grad = local_shard.backward(grad_arr, **kwargs)
            backward_s = perf_counter() - bwd_started
            self.shard_peak_bytes = (
                _update_peak_from_grad(self.shard_peak_bytes[0], local_grad),
            )
        else:
            if receiver_gradient is not None:
                grad_arr = np.asarray(receiver_gradient)
                if self.receivers is not None and grad_arr.shape != self.receivers.shape:
                    raise ValueError(
                        f"receiver_gradient shape {grad_arr.shape} != "
                        f"receivers {self.receivers.shape}"
                    )
                if self.receivers is None and (
                    grad_arr.ndim < 1 or grad_arr.shape[0] != 0
                ):
                    raise ValueError(
                        "inactive rank requires empty receiver_gradient or None"
                    )
            if self._inactive_grad_factory is None:
                if self._communicator is not None:
                    raise RuntimeError(
                        "cannot construct zero gradient buffers for inactive rank "
                        "with an unrecognized solver parameter layout"
                    )
                local_grad = None
            else:
                local_grad = self._inactive_grad_factory()
            backward_s = 0.0

        reduce_started = perf_counter()
        if self.reduce_mode == "hccl" and self._communicator is not None:
            reduced = reduce_gradient_tree(local_grad, self._communicator)
        else:
            reduced = local_grad
        reduce_s = perf_counter() - reduce_started

        self.timings["backward_s"] = backward_s
        self.timings["reduce_s"] = reduce_s
        self.timings["shard_backward_s"] = [backward_s]
        return reduced

    def _backward_threads_hccl(
        self,
        active_items: Sequence[tuple[int, Any, np.ndarray | None]],
        kwargs: Mapping[str, Any],
    ) -> tuple[Any, float, float, dict[int, float], list[Any]]:
        count = len(active_items)
        comms = self._communicators
        assert comms is not None
        local_grads: list[Any] = [None] * count
        slot_elapsed = [0.0] * count
        worker_errors: list[BaseException | None] = [None] * count
        plan_holder: list[list[tuple[tuple[Any, ...], tuple[int, ...], np.dtype]]] = []
        plan_error: list[BaseException | None] = [None]
        rank0_reduced: dict[tuple[Any, ...], np.ndarray] = {}
        timing_marks: dict[str, float] = {}

        def prepare_plan() -> None:
            try:
                plan_holder.append(_build_reduction_plan(local_grads))
                timing_marks["reduce_started"] = perf_counter()
            except BaseException as exc:
                plan_error[0] = exc
                raise

        # Synchronize once after local backward so a failure or layout/shape mismatch on
        # any shard aborts all siblings before entering blocking HCCL collectives.
        barrier = threading.Barrier(count, action=prepare_plan)

        def worker(
            slot: int,
            idx: int,
            shard: Any,
            local_rec_grad: np.ndarray | None,
            comm: Communicator,
        ) -> None:
            started = perf_counter()
            try:
                local_grad = shard.backward(local_rec_grad, **kwargs)
            except BaseException as exc:
                worker_errors[slot] = exc
                barrier.abort()
                return
            slot_elapsed[slot] = perf_counter() - started
            local_grads[slot] = local_grad

            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                return

            try:
                for path, _shape, _dtype in plan_holder[0]:
                    arr = _get_grad_path(local_grad, path)
                    reduced = _all_reduce_array(arr, comm)
                    if slot == 0:
                        rank0_reduced[path] = reduced
            except BaseException as exc:
                worker_errors[slot] = exc

        bwd_started = perf_counter()
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures = [
                pool.submit(worker, slot, idx, shard, local_rec_grad, comms[slot])
                for slot, (idx, shard, local_rec_grad) in enumerate(active_items)
            ]
            for future in futures:
                future.result()

        for err in worker_errors:
            if err is not None:
                raise err
        if plan_error[0] is not None:
            raise plan_error[0]

        reduce_started = timing_marks["reduce_started"]
        backward_s = reduce_started - bwd_started
        combined = _assemble_reduced_gradients(local_grads, rank0_reduced)
        reduce_s = perf_counter() - reduce_started
        shard_elapsed = {
            idx: slot_elapsed[slot] for slot, (idx, _, _) in enumerate(active_items)
        }
        return combined, backward_s, reduce_s, shard_elapsed, local_grads

    def close(self) -> None:
        """Close all underlying shard handles idempotently, raising the first error."""
        if self._closed:
            return
        self._closed = True
        first_exc = _close_shards(self.shard_results)
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> "DistributedResult":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _resolve_budget_param(
    sig: inspect.Signature, var_kw: str | None
) -> str | None:
    for name in _BUDGET_PARAMS:
        if name in sig.parameters:
            return name
    if var_kw is not None:
        return "memory_budget_bytes"
    return None


def _resolve_per_device_budgets(
    solver: Callable[..., Any],
    raw_bound: inspect.BoundArguments,
    var_kw: str | None,
    budget_param: str | None,
    world_size: int,
    per_device_budget_bytes: int | Sequence[int | None] | None,
    auto_device_budget: bool,
) -> tuple[int | None, ...]:
    if not isinstance(auto_device_budget, bool):
        raise ValueError("auto_device_budget must be a bool")
    if per_device_budget_bytes is not None and auto_device_budget:
        raise ValueError(
            "specify at most one of per_device_budget_bytes and auto_device_budget"
        )
    if per_device_budget_bytes is None:
        return (None,) * world_size
    if budget_param is None:
        raise ValueError(
            f"{_solver_name(solver)} does not accept a memory_budget_bytes parameter"
        )
    if _get_arg(raw_bound, var_kw, budget_param) is not None:
        raise ValueError(
            f"cannot specify both per_device_budget_bytes and {budget_param}"
        )
    if isinstance(per_device_budget_bytes, (bool, np.bool_)):
        raise ValueError("per_device_budget_bytes must be a positive integer")
    if isinstance(per_device_budget_bytes, (int, np.integer)):
        value = _positive_int("per_device_budget_bytes", per_device_budget_bytes)
        return (value,) * world_size
    raw = _as_sequence("per_device_budget_bytes", per_device_budget_bytes)
    if len(raw) != world_size:
        raise ValueError("per_device_budget_bytes length must match world_size")
    return tuple(
        None
        if item is None
        else _positive_int(f"per_device_budget_bytes[{idx}]", item)
        for idx, item in enumerate(raw)
    )


def _auto_budget_for_device(device: int) -> int | None:
    free_bytes = _runtime.device_free_memory(int(device))
    if free_bytes is None or free_bytes <= 0:
        return None
    return max(1, int(free_bytes * _AUTO_BUDGET_FRACTION))


def run_multi_device(
    solver: Callable[..., Any],
    *args: Any,
    devices: Sequence[int] | None = None,
    backend: str = "threads",
    reduce: str = "hccl",
    communicator: Communicator | None = None,
    communicators: Sequence[Communicator] | None = None,
    rank: int | None = None,
    world_size: int | None = None,
    weights: Sequence[float] | None = None,
    per_device_budget_bytes: int | Sequence[int | None] | None = None,
    auto_device_budget: bool = False,
    **kwargs: Any,
) -> DistributedResult:
    """Run an AscendWave wave solver with shot-level parallelism across devices.

    Args:
        solver: One of the six AscendWave solver entrypoints (or a callable with
            matching parameter names and result/gradient contracts).
        *args: Positional arguments forwarded to ``solver``.
        devices: Target device IDs. In ``backend="threads"`` mode, defaults to
            ``tuple(range(runtime.device_count()))`` and rejects empty or
            duplicate IDs. In ``backend="rank"`` mode, optional length-1
            sequence overriding the local device ID.
        backend: ``"threads"`` for single-process multi-card execution (default)
            or ``"rank"`` for SPMD multi-process execution.
        reduce: Gradient reduction mode when more than one card participates:
            ``"hccl"`` (default, no host CPU fallback) or ``"host"``
            (deterministic ``float64`` CPU-side summation in ``backend="threads"``
            mode, or explicit unreduced local rank gradients in ``backend="rank"``
            mode). Automatically bypassed with ``result.reduce_mode == "none"``
            when at most one active card executes in ``"threads"`` mode or when
            ``world_size == 1`` in ``"rank"`` mode.
        communicator: ``Communicator`` (such as
            ``ascendwave.common.runtime.HcclCommunicator``) required in
            ``backend="rank"`` mode when ``world_size > 1`` and ``reduce="hccl"``
            to sum model gradients across all ranks, including zero-buffer
            participation on inactive ranks when ``total_shots < world_size``.
        communicators: Optional sequence of per-active-device ``Communicator``
            objects overriding ``runtime.get_hccl_group(active_devices)`` in
            ``backend="threads"`` mode when ``reduce="hccl"``. Length must match
            the number of active shards receiving at least one shot.
        rank: Zero-based rank index (required for ``backend="rank"``).
        world_size: Total number of SPMD ranks (required for ``backend="rank"``).
        weights: Optional strictly positive per-rank weights passed to
            ``partition_shots``.
        per_device_budget_bytes: Optional explicit HBM budget in bytes (scalar
            or length-``world_size`` sequence of ``int | None``) forwarded to
            solvers exposing ``memory_budget_bytes`` (or ``budget_bytes``).
        auto_device_budget: When ``True``, queries ``runtime.device_free_memory``
            per executed device and passes 80% as ``memory_budget_bytes`` when
            supported by ``solver`` and not explicitly supplied.
        **kwargs: Keyword arguments forwarded to ``solver``.
    """
    if not callable(solver):
        raise TypeError("solver must be callable")
    if backend not in ("threads", "rank"):
        raise ValueError("backend must be 'threads' or 'rank'")
    if reduce not in ("hccl", "host"):
        raise ValueError("reduce must be 'hccl' or 'host'")

    sig = inspect.signature(solver)
    var_kw = _var_keyword_name(sig)
    if "device" not in sig.parameters and var_kw is None:
        raise TypeError(f"{_solver_name(solver)} does not accept a 'device' parameter")

    raw_bound = sig.bind(*args, **kwargs)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()

    for cb_name in _CALLBACK_PARAMS:
        if _get_arg(bound, var_kw, cb_name) is not None:
            raise ValueError(
                f"{cb_name} is not supported in run_multi_device because shots "
                "are partitioned across ranks/devices"
            )

    total_shots = _infer_total_shots(bound, var_kw)
    spatial_ndim = _infer_spatial_ndim(bound, var_kw)
    requires_grad = bool(_get_arg(bound, var_kw, "requires_grad", False))
    budget_param = _resolve_budget_param(sig, var_kw)

    if backend == "threads":
        if communicator is not None:
            raise ValueError("communicator is only supported when backend='rank'")
        if rank is not None or world_size is not None:
            raise ValueError("rank and world_size are only valid when backend='rank'")
        if devices is None:
            count = int(_runtime.device_count())
            if count < 1:
                raise RuntimeError("no Ascend devices available")
            device_tuple = tuple(range(count))
        else:
            raw_devices = _as_sequence("devices", devices)
            if not raw_devices:
                raise ValueError("devices must not be empty")
            device_tuple = tuple(
                _positive_int(f"devices[{idx}]", dev, zero=True)
                for idx, dev in enumerate(raw_devices)
            )
            if len(set(device_tuple)) != len(device_tuple):
                raise ValueError("devices must not contain duplicate device ids")
        resolved_world_size = len(device_tuple)
        budgets = _resolve_per_device_budgets(
            solver,
            raw_bound,
            var_kw,
            budget_param,
            resolved_world_size,
            per_device_budget_bytes,
            auto_device_budget,
        )
        slices = partition_shots(total_shots, resolved_world_size, weights=weights)
        active_devices = tuple(
            dev for dev, sl in zip(device_tuple, slices, strict=True) if sl.stop > sl.start
        )
        active_ranks = len(active_devices)

        if communicators is not None:
            if reduce != "hccl":
                raise ValueError("communicators is only supported when reduce='hccl'")
            validated_comms = _validate_communicator_group(
                communicators, active_ranks, source="communicators"
            )
        else:
            validated_comms = None

        if active_ranks <= 1:
            reduce_mode = "none"
            active_comms: tuple[Communicator, ...] | None = None
        elif reduce == "hccl":
            reduce_mode = "hccl"
            if validated_comms is not None:
                active_comms = validated_comms
            elif requires_grad:
                active_comms = _validate_communicator_group(
                    _runtime.get_hccl_group(active_devices),
                    active_ranks,
                    source="runtime.get_hccl_group()",
                )
            else:
                active_comms = None
        else:
            reduce_mode = "host"
            active_comms = None

        use_auto_budget = (
            auto_device_budget
            and budget_param is not None
            and _get_arg(raw_bound, var_kw, budget_param) is None
        )
        tasks: list[tuple[int, Callable[[], Any]]] = []
        for idx, (dev, sl) in enumerate(zip(device_tuple, slices, strict=True)):
            if sl.stop <= sl.start:
                continue
            shard_budget = _auto_budget_for_device(dev) if use_auto_budget else budgets[idx]
            call_args, call_kwargs = _build_shard_call(
                sig,
                bound,
                var_kw,
                sl,
                total_shots,
                spatial_ndim,
                dev,
                budget_param,
                shard_budget,
            )
            tasks.append(
                (idx, lambda a=call_args, kw=call_kwargs: solver(*a, **kw))
            )

        fwd_started = perf_counter()
        outputs, elapsed = _run_indexed_tasks(tasks, close_on_error=True)
        forward_s = perf_counter() - fwd_started

        shard_results = tuple(outputs.get(idx) for idx in range(resolved_world_size))
        active_results = [outputs[idx] for idx in sorted(outputs)]
        active_receivers = [getattr(res, "receivers", None) for res in active_results]
        if all(rec is None for rec in active_receivers):
            receivers: np.ndarray | None = None
        elif any(rec is None for rec in active_receivers):
            _close_shards(active_results)
            raise RuntimeError("inconsistent None receivers across shard results")
        elif len(active_receivers) == 1:
            receivers = np.ascontiguousarray(active_receivers[0])
        else:
            try:
                receivers = np.concatenate(active_receivers, axis=0)
            except BaseException:
                _close_shards(active_results)
                raise

        shard_peak_bytes = tuple(_extract_peak_bytes(res) for res in shard_results)
        timings: dict[str, Any] = {
            "forward_s": forward_s,
            "backward_s": 0.0,
            "reduce_s": 0.0,
            "shard_forward_s": [
                elapsed.get(idx, 0.0) for idx in range(resolved_world_size)
            ],
            "shard_backward_s": [],
        }
        return DistributedResult(
            receivers=receivers,
            devices=device_tuple,
            rank=0,
            world_size=resolved_world_size,
            backend="threads",
            slices=slices,
            active_ranks=active_ranks,
            timings=timings,
            shard_results=shard_results,
            shard_peak_bytes=shard_peak_bytes,
            requires_grad=requires_grad,
            reduce_mode=reduce_mode,
            communicators=active_comms,
        )

    # SPMD rank mode
    if communicators is not None:
        raise ValueError("communicators is only supported when backend='threads'")
    if rank is None or world_size is None:
        raise ValueError("rank and world_size are required when backend='rank'")
    resolved_world_size = _positive_int("world_size", world_size)
    resolved_rank = _positive_int("rank", rank, zero=True)
    if resolved_rank >= resolved_world_size:
        raise ValueError("rank must satisfy 0 <= rank < world_size")
    if communicator is not None:
        if reduce != "hccl":
            raise ValueError("communicator is only supported when reduce='hccl'")
        _validate_communicator(communicator)

    if devices is not None:
        raw_devices = _as_sequence("devices", devices)
        if len(raw_devices) != 1:
            raise ValueError(
                "devices must contain exactly one device id when backend='rank'"
            )
        local_device = _positive_int("devices[0]", raw_devices[0], zero=True)
    elif _has_arg(raw_bound, var_kw, "device"):
        local_device = _positive_int(
            "device", _get_arg(raw_bound, var_kw, "device"), zero=True
        )
    else:
        local_device = resolved_rank

    if resolved_world_size <= 1:
        reduce_mode = "none"
        effective_comm: Communicator | None = None
    elif reduce == "hccl":
        if communicator is None:
            raise ValueError(
                "backend='rank' with world_size > 1 and reduce='hccl' requires a communicator"
            )
        reduce_mode = "hccl"
        effective_comm = communicator
    else:
        reduce_mode = "host"
        effective_comm = None

    budgets = _resolve_per_device_budgets(
        solver,
        raw_bound,
        var_kw,
        budget_param,
        resolved_world_size,
        per_device_budget_bytes,
        auto_device_budget,
    )
    slices = partition_shots(total_shots, resolved_world_size, weights=weights)
    active_ranks = sum(1 for sl in slices if sl.stop > sl.start)
    local_slice = slices[resolved_rank]
    inactive_grad_factory = _build_inactive_grad_factory(solver, bound, var_kw)

    if local_slice.stop > local_slice.start:
        use_auto_budget = (
            auto_device_budget
            and budget_param is not None
            and _get_arg(raw_bound, var_kw, budget_param) is None
        )
        shard_budget = (
            _auto_budget_for_device(local_device)
            if use_auto_budget
            else budgets[resolved_rank]
        )
        call_args, call_kwargs = _build_shard_call(
            sig,
            bound,
            var_kw,
            local_slice,
            total_shots,
            spatial_ndim,
            local_device,
            budget_param,
            shard_budget,
        )
        fwd_started = perf_counter()
        local_result = solver(*call_args, **call_kwargs)
        forward_s = perf_counter() - fwd_started
        receivers = getattr(local_result, "receivers", None)
    else:
        local_result = None
        forward_s = 0.0
        receivers = _infer_empty_receivers(solver, bound, var_kw)

    timings = {
        "forward_s": forward_s,
        "backward_s": 0.0,
        "reduce_s": 0.0,
        "shard_forward_s": [forward_s],
        "shard_backward_s": [],
    }
    return DistributedResult(
        receivers=receivers,
        devices=(local_device,),
        rank=resolved_rank,
        world_size=resolved_world_size,
        backend="rank",
        slices=slices,
        active_ranks=active_ranks,
        timings=timings,
        shard_results=(local_result,),
        shard_peak_bytes=(_extract_peak_bytes(local_result),),
        requires_grad=requires_grad,
        reduce_mode=reduce_mode,
        communicator=effective_comm,
        inactive_grad_factory=inactive_grad_factory,
    )
