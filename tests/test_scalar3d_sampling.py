"""The sampled observation operator and its transpose, including replay tails."""

import numpy as np
import pytest
from test_3d import case


@pytest.mark.parametrize("stride", [1, 2, 4, 7, 23])
@pytest.mark.parametrize("checkpoint", [0, 5])
def test_sampled_operator_matches_full_output_and_zero_inserted_adjoint(
    stride, checkpoint
):
    fn, model, kw = case()
    with fn(model, requires_grad=True, checkpoint_interval=0, **kw) as full:
        with fn(
            model,
            requires_grad=True,
            receiver_stride=stride,
            checkpoint_interval=checkpoint,
            **kw,
        ) as sampled:
            np.testing.assert_array_equal(
                sampled.receivers, full.receivers[..., ::stride]
            )
            np.testing.assert_array_equal(sampled.wavefield, full.wavefield)
            np.testing.assert_array_equal(sampled.times, full.times[::stride])
            weight = np.random.default_rng(27).normal(size=sampled.receivers.shape)
            expanded = np.zeros_like(full.receivers)
            expanded[..., ::stride] = weight
            expected = full.backward(expanded)
            for _ in range(2):
                actual = sampled.backward(weight)
                np.testing.assert_array_equal(actual.velocity, expected.velocity)
                np.testing.assert_array_equal(
                    actual.source_amplitudes, expected.source_amplitudes
                )
            # Independent source-linearity dot test, with repeated receiver/source locations.
            np.testing.assert_allclose(
                np.sum(sampled.receivers * weight),
                np.sum(kw["source_amplitudes"] * actual.source_amplitudes),
                rtol=1e-12,
                atol=1e-12,
            )


def test_sampled_velocity_directional_derivative():
    fn, model, kw = case()
    kw.update(receiver_stride=4, checkpoint_interval=5)
    rng = np.random.default_rng(43)
    direction = rng.normal(size=model.shape)
    direction /= np.linalg.norm(direction)
    with fn(model, requires_grad=True, **kw) as result:
        weight = rng.normal(size=result.receivers.shape)
        actual = np.sum(result.backward(weight).velocity * direction)
    eps = 0.001
    with (
        fn(model + eps * direction, **kw) as plus,
        fn(model - eps * direction, **kw) as minus,
    ):
        expected = np.sum((plus.receivers - minus.receivers) * weight) / (2 * eps)
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-10)


@pytest.mark.parametrize("stride", [0, -1, 1.5, True, np.bool_(True), 2**31])
def test_invalid_receiver_stride(stride):
    fn, model, kw = case()
    with pytest.raises(ValueError, match="receiver_stride"):
        fn(model, receiver_stride=stride, **kw)


@pytest.mark.npu
@pytest.mark.parametrize("stride", [1, 4, 7])
@pytest.mark.parametrize("checkpoint", [0, 5])
def test_native_sampled_observation_and_repeated_adjoint(stride, checkpoint):
    fn, model, kw = case()
    model = model.astype(np.float32)
    kw.update(receiver_stride=stride, checkpoint_interval=checkpoint)
    with fn(model, requires_grad=True, **kw) as cpu:
        with fn(model, requires_grad=True, **(kw | {"backend": "npu"})) as native:
            for actual, expected in [
                (native.receivers, cpu.receivers),
                (native.wavefield, cpu.wavefield),
            ]:
                assert (
                    np.linalg.norm(actual - expected)
                    / max(np.linalg.norm(expected), 1e-30)
                    < 5e-5
                )
            np.testing.assert_array_equal(native.times, cpu.times)
            weight = (
                np.random.default_rng(7)
                .normal(size=cpu.receivers.shape)
                .astype(np.float32)
            )
            expected = cpu.backward(weight)
            for _ in range(2):
                actual = native.backward(weight)
                for name in ["velocity", "source_amplitudes"]:
                    a, b = getattr(actual, name), getattr(expected, name)
                    assert np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30) < 1e-4
                assert (
                    actual.timings["native_device_peak_bytes"]
                    <= native.storage_plan.estimated_peak_bytes
                )


@pytest.mark.npu
def test_native_sampling_across_multiple_x_tiles():
    """Exercise 256-point tile seams and right padding, absent in tiny 3D cases."""
    from reference.scalar_dispatch import scalar3d

    rng = np.random.default_rng(20261024)
    model = rng.uniform(1800, 2300, size=(9, 11, 513)).astype(np.float32)
    kw = dict(
        grid_spacing=(10.0, 11.0, 12.0),
        dt=0.001,
        max_velocity=2400.0,
        pml_width=(2, 3, 3, 2, 3, 4),
        pml_freq=20.0,
        source_amplitudes=rng.normal(size=(2, 2, 31)).astype(np.float32),
        source_locations=np.array(
            [[[4, 5, 250], [4, 5, 506]], [[3, 4, 251], [5, 6, 508]]]
        ),
        receiver_locations=np.array(
            [
                [[4, 5, 249], [4, 5, 252], [4, 5, 507], [4, 5, 512]],
                [[3, 4, 252], [3, 4, 252], [5, 6, 507], [5, 6, 511]],
            ]
        ),
        receiver_stride=4,
        checkpoint_interval=7,
        requires_grad=True,
    )
    with scalar3d(model, backend="cpu", **kw) as cpu:
        with scalar3d(model, backend="npu", **kw) as native:
            weight = rng.normal(size=cpu.receivers.shape).astype(np.float32)
            cg, ng = cpu.backward(weight), native.backward(weight)
            for actual, expected, tolerance in [
                (native.receivers, cpu.receivers, 5e-5),
                (native.wavefield, cpu.wavefield, 5e-5),
                (ng.velocity, cg.velocity, 1e-4),
                (ng.source_amplitudes, cg.source_amplitudes, 1e-4),
            ]:
                assert (
                    np.linalg.norm(actual - expected)
                    / max(np.linalg.norm(expected), 1e-30)
                    < tolerance
                )
            assert (
                ng.timings["native_device_peak_bytes"]
                <= native.storage_plan.estimated_peak_bytes
            )
