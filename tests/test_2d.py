"""CPU oracle for the 2D scalar solver: forward, adjoint, checkpoint, and shapes."""

import numpy as np
import pytest
from reference.scalar_cpu.scalar2d import scalar2d

from ascendwave.common.checkpoint import (
    SCALAR2D_CHECKPOINT_FIELDS,
    SCALAR2D_LIVE_FIELDS,
)
from ascendwave.common.state import scalar_state_names


def _model(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(1700, 2200, shape), rng


def _run(model, seed, **overrides):
    rng = np.random.default_rng(seed)
    ny, nx = model.shape
    shots = overrides.pop("shots", 2)
    ns = overrides.pop("nsources", 2)
    nr = overrides.pop("nreceivers", 3)
    nt = overrides.pop("nt", 12)
    sources = np.stack(
        [
            rng.integers(0, ny, size=(shots, ns)),
            rng.integers(0, nx, size=(shots, ns)),
        ],
        axis=-1,
    )
    receivers = np.stack(
        [
            rng.integers(0, ny, size=(shots, nr)),
            rng.integers(0, nx, size=(shots, nr)),
        ],
        axis=-1,
    )
    kw = dict(
        grid_spacing=(9.0, 10.0),
        dt=0.001,
        source_locations=sources,
        receiver_locations=receivers,
        source_amplitudes=rng.normal(size=(shots, ns, nt)),
        pml_width=(1, 2, 2, 1),
        pml_freq=20.0,
        max_velocity=2300.0,
        backend="cpu",
    )
    kw.update(overrides)
    return kw


def _adjoint_error(model, kw, parameter, eps, seed):
    rng = np.random.default_rng(seed)
    with scalar2d(model, requires_grad=True, **kw) as result:
        cotangent = rng.normal(size=result.receivers.shape)
        grad = result.backward(cotangent)
    direction = rng.normal(size=getattr(grad, parameter).shape)
    direction /= np.linalg.norm(direction)
    if parameter == "velocity":
        plus = scalar2d(model + eps * direction, **kw).receivers
        minus = scalar2d(model - eps * direction, **kw).receivers
    else:
        kp, km = dict(kw), dict(kw)
        kp[parameter] = kw[parameter] + eps * direction
        km[parameter] = kw[parameter] - eps * direction
        plus = scalar2d(model, **kp).receivers
        minus = scalar2d(model, **km).receivers
    fd = np.sum((plus - minus) * cotangent) / (2 * eps)
    actual = np.sum(getattr(grad, parameter) * direction)
    return actual, fd


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize(
    "parameter,eps", [("velocity", 1e-3), ("source_amplitudes", 1e-4)]
)
def test_2d_adjoint_matches_finite_difference(accuracy, parameter, eps):
    model, _ = _model((9, 10), 13)
    kw = _run(model, 13, accuracy=accuracy, nt=8, shots=1, nsources=1, nreceivers=2)
    actual, fd = _adjoint_error(model, kw, parameter, eps, 39)
    np.testing.assert_allclose(actual, fd, rtol=3e-6, atol=1e-9)


def test_2d_prime_grid_asymmetric_pml():
    model, _ = _model((11, 13), 17)
    kw = _run(
        model,
        17,
        accuracy=6,
        pml_width=(1, 4, 2, 3),
        nt=10,
        shots=2,
        nsources=2,
        nreceivers=2,
    )
    for parameter, eps in (("velocity", 1e-3), ("source_amplitudes", 1e-4)):
        actual, fd = _adjoint_error(model, kw, parameter, eps, 41)
        np.testing.assert_allclose(actual, fd, rtol=3e-6, atol=1e-9)


def test_2d_wide_row_adjoint():
    model, _ = _model((5, 801), 19)
    kw = _run(
        model,
        19,
        accuracy=4,
        pml_width=2,
        nt=6,
        shots=1,
        nsources=1,
        nreceivers=2,
    )
    actual, fd = _adjoint_error(model, kw, "velocity", 1e-3, 43)
    np.testing.assert_allclose(actual, fd, rtol=3e-6, atol=1e-8)


def test_2d_shots_are_independent_and_zero_source_is_quiet():
    model, _ = _model((7, 8), 23)
    kw = _run(model, 23, nt=8)
    full = scalar2d(model, **kw).receivers
    for i in range(kw["source_amplitudes"].shape[0]):
        one = {
            k: v[i : i + 1]
            if k in ("source_locations", "receiver_locations", "source_amplitudes")
            else v
            for k, v in kw.items()
        }
        np.testing.assert_allclose(
            scalar2d(model, **one).receivers, full[i : i + 1], rtol=1e-12, atol=1e-12
        )
    quiet = scalar2d(
        model, **kw | {"source_amplitudes": np.zeros_like(kw["source_amplitudes"])}
    )
    assert not quiet.receivers.any()
    with pytest.raises(ValueError, match="CFL"):
        scalar2d(model, **kw | {"dt": 1.0})


def test_2d_receiver_stride_is_the_recorded_subset():
    model, _ = _model((7, 8), 29)
    kw = _run(model, 29, nt=9, shots=1)
    dense = scalar2d(model, **kw).receivers
    stride = 3
    sampled = scalar2d(model, **kw | {"receiver_stride": stride})
    np.testing.assert_array_equal(sampled.receivers, dense[:, :, ::stride])
    np.testing.assert_array_equal(sampled.times, kw["dt"] * np.arange(0, 9, stride))


def test_2d_callback_and_state_continuation():
    model, _ = _model((7, 9), 31)
    kw = _run(model, 31, nt=6, shots=1, nsources=1, nreceivers=2)
    seen = []

    def callback(state):
        seen.append(state.step)
        # accuracy 2 halo is 1; pml faces are (1, 2) and (2, 1).
        assert state.get_wavefield("u", view="full").shape[-2:] == (7 + 5, 9 + 5)
        assert state.get_wavefield("u", view="inner").shape[-2:] == model.shape

    scalar2d(model, forward_callback=callback, callback_frequency=2, **kw)
    assert seen == [0, 2, 4]

    long = scalar2d(model, return_state=True, **kw)
    head = scalar2d(model, return_state=True, nt=3, **kw)
    assert set(head.final_state) == set(scalar_state_names(2))
    tail = scalar2d(model, initial_state=head.final_state, nt=3, **kw)
    np.testing.assert_allclose(tail.receivers, long.receivers[:, :, 3:], rtol=1e-12, atol=0)


def test_2d_checkpoint_counts_and_replay():
    model, _ = _model((7, 8), 37)
    kw = _run(model, 37, nt=12)
    with scalar2d(model, requires_grad=True, checkpoint_interval=0, **kw) as full:
        weight = np.random.default_rng(51).normal(size=full.receivers.shape)
        expected = full.backward(weight)
        with scalar2d(
            model, requires_grad=True, checkpoint_interval=5, **kw
        ) as replay:
            plan = replay.storage_plan
            assert plan.checkpoint_fields == SCALAR2D_CHECKPOINT_FIELDS == 6
            assert plan.history_fields == 1
            assert plan.replay_workspace_bytes == SCALAR2D_LIVE_FIELDS * plan.state_bytes
            assert SCALAR2D_LIVE_FIELDS == 11
            assert replay.host_history_bytes == plan.retained_history_bytes
            np.testing.assert_array_equal(replay.receivers, full.receivers)
            actual = replay.backward(weight)
            np.testing.assert_array_equal(actual.velocity, expected.velocity)
            np.testing.assert_array_equal(
                actual.source_amplitudes, expected.source_amplitudes
            )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_2d_checkpoint_matches_full_history(dtype):
    model, _ = _model((6, 8), 47)
    model = model.astype(dtype)
    kw = _run(model, 47, nt=9, shots=1)
    with scalar2d(model, requires_grad=True, checkpoint_interval=0, **kw) as full:
        weight = np.random.default_rng(53).normal(size=full.receivers.shape).astype(dtype)
        expected = full.backward(weight)
        for interval in (1, 4, 100):
            with scalar2d(
                model, requires_grad=True, checkpoint_interval=interval, **kw
            ) as replay:
                assert replay.storage_plan.interval == min(interval, 9)
                actual = replay.backward(weight)
                np.testing.assert_array_equal(actual.velocity, expected.velocity)
                np.testing.assert_array_equal(
                    actual.source_amplitudes, expected.source_amplitudes
                )


def test_2d_sample_steps_keeps_source_gradient_exact():
    model, _ = _model((7, 8), 59)
    kw = _run(model, 59, nt=8, shots=1)
    weight_shape = None
    with scalar2d(model, requires_grad=True, sample_steps=1, **kw) as fine:
        weight = np.random.default_rng(61).normal(size=fine.receivers.shape)
        weight_shape = fine.backward(weight)
        with scalar2d(model, requires_grad=True, sample_steps=2, **kw) as coarse:
            actual = coarse.backward(weight)
    assert weight_shape is not None
    np.testing.assert_array_equal(
        actual.source_amplitudes, weight_shape.source_amplitudes
    )


def test_2d_product_prepare_uses_two_planes_and_aligns_x():
    from ascendwave.scalar.scalar2d import prepare

    model = np.full((7, 9), 2000.0, np.float32)
    sources = np.zeros((1, 1, 2), np.int64)
    receivers = np.zeros((1, 1, 2), np.int64)
    waves = np.zeros((1, 1, 4), np.float32)
    problem = prepare(
        model,
        (10.0, 10.0),
        0.001,
        sources,
        receivers,
        waves,
        (1, 1, 1, 1),
        20.0,
        2000.0,
        "npu",
        0,
        1,
        4,
    )
    assert problem.coefficients.shape[0] == 2
    assert problem.coefficients.shape[1:] == problem.grid.padded
    assert problem.grid.padded[1] % 8 == 0
    assert problem.profiles_1d[0].shape[0] == 3
    assert problem.profiles_1d[1].shape[1] == problem.grid.logical[1]


def _relative(actual, expected):
    return np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30)


def _assert_native_matches(model, kw, weight_seed, limit=1e-5):
    from reference.scalar_dispatch import scalar2d as solve

    with (
        solve(model, requires_grad=True, checkpoint_interval=0, **kw) as cpu,
        solve(
            model,
            requires_grad=True,
            checkpoint_interval=0,
            **kw | {"backend": "npu"},
        ) as native,
    ):
        pairs = (
            (native.receivers, cpu.receivers),
            (native.wavefield, cpu.wavefield),
        )
        weight = np.random.default_rng(weight_seed).normal(size=cpu.receivers.shape)
        weight = weight.astype(np.float32)
        cg = cpu.backward(weight)
        ng = native.backward(weight)
        pairs += (
            (ng.velocity, cg.velocity),
            (ng.source_amplitudes, cg.source_amplitudes),
        )
        for actual, expected in pairs:
            error = _relative(actual, expected)
            assert error < limit, error


@pytest.mark.npu
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_native_2d_matches_reference(accuracy):
    model, _ = _model((9, 11), 3 + accuracy)
    model = model.astype(np.float32)
    kw = _run(model, 3 + accuracy, accuracy=accuracy, nt=8, shots=2)
    _assert_native_matches(model, kw, 11 + accuracy)


@pytest.mark.npu
def test_native_2d_asymmetric_pml():
    model, _ = _model((11, 13), 17)
    model = model.astype(np.float32)
    kw = _run(
        model,
        17,
        accuracy=6,
        nt=8,
        shots=1,
        pml_width=(1, 4, 2, 3),
    )
    _assert_native_matches(model, kw, 19)


@pytest.mark.npu
def test_native_2d_wide_row():
    model = np.full((5, 801), 2000.0, np.float32)
    kw = _run(model, 23, accuracy=4, nt=6, shots=1, nsources=1, nreceivers=2)
    _assert_native_matches(model, kw, 29)


@pytest.mark.npu
def test_native_2d_checkpoint_matches_full_store():
    from reference.scalar_dispatch import scalar2d as solve

    model, _ = _model((8, 9), 31)
    model = model.astype(np.float32)
    kw = _run(model, 31, accuracy=4, nt=9, shots=1)
    kw["backend"] = "npu"
    with solve(model, requires_grad=True, checkpoint_interval=0, **kw) as full:
        weight = np.random.default_rng(37).normal(size=full.receivers.shape)
        weight = weight.astype(np.float32)
        expected = full.backward(weight)
    with solve(model, requires_grad=True, checkpoint_interval=4, **kw) as replay:
        actual = replay.backward(weight)
    assert _relative(actual.velocity, expected.velocity) < 1e-6
    assert _relative(actual.source_amplitudes, expected.source_amplitudes) < 1e-6
