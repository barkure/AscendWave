"""Order-independent physical, transpose, replay, and hardware parity checks."""

import numpy as np
import pytest
from reference.scalar_dispatch import scalar3d

from ascendwave.common.fd import diff


def survey(nd, accuracy, dtype=np.float64):
    rng = np.random.default_rng(61)
    v = rng.uniform(1700, 2100, (7,) * nd).astype(dtype)
    src = np.array([[[0] * nd, [0] * nd, [3] * nd]])
    rec = np.array([[[0] * nd, [3] * nd, [6] * nd]])
    return (
        v,
        dict(
            grid_spacing=10.0,
            dt=0.001,
            accuracy=accuracy,
            source_locations=src,
            receiver_locations=rec,
            source_amplitudes=rng.normal(size=(1, 3, 25)).astype(dtype),
            pml_width=tuple([2, 0] * nd),
            max_velocity=2300.0,
            pml_freq=20.0,
        ),
    )


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize("derivative", [1, 2])
def test_stencil_polynomial_exactness(accuracy, derivative):
    x = np.linspace(-1, 1, 41)
    r = accuracy // 2
    for degree in range(derivative, accuracy + 1):
        expected = (
            degree * x ** (degree - 1)
            if derivative == 1
            else degree * (degree - 1) * x ** (degree - 2)
        )
        actual = diff(x**degree, 0, x[1] - x[0], derivative, accuracy)
        np.testing.assert_allclose(actual[r:-r], expected[r:-r], atol=2e-12, rtol=2e-12)
        assert not np.any(actual[:r]) and (not np.any(actual[-r:]))


@pytest.mark.parametrize("nd", [3])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_velocity_source_adjoint_and_exact_replay(nd, accuracy):
    solve = scalar3d
    v, kw = survey(nd, accuracy)
    rng = np.random.default_rng(17)
    dv, dq = (rng.normal(size=v.shape), rng.normal(size=kw["source_amplitudes"].shape))
    gr = rng.normal(size=(1, 3, 25))
    with (
        solve(
            v, backend="cpu", requires_grad=True, checkpoint_interval=0, **kw
        ) as full,
        solve(
            v, backend="cpu", requires_grad=True, checkpoint_interval=6, **kw
        ) as replay,
    ):
        grad, replay_grad = (full.backward(gr), replay.backward(gr))
        np.testing.assert_array_equal(full.receivers, replay.receivers)
        np.testing.assert_array_equal(full.wavefield, replay.wavefield)
        np.testing.assert_array_equal(grad.velocity, replay_grad.velocity)
        np.testing.assert_array_equal(
            grad.source_amplitudes, replay_grad.source_amplitudes
        )
    eps = 0.001
    for variable, direction, expected in [
        ("velocity", dv, grad.velocity),
        ("source", dq, grad.source_amplitudes),
    ]:

        def loss(sign):
            model = v + sign * eps * direction if variable == "velocity" else v
            options = (
                kw
                if variable == "velocity"
                else kw
                | {
                    "source_amplitudes": kw["source_amplitudes"]
                    + sign * eps * direction
                }
            )
            with solve(model, backend="cpu", **options) as result:
                return np.sum(result.receivers * gr)

        np.testing.assert_allclose(
            (loss(1) - loss(-1)) / (2 * eps),
            np.sum(expected * direction),
            rtol=2e-07,
            atol=1e-10,
        )


@pytest.mark.parametrize("nd", [3])
def test_default_second_order_and_explicit_cfl(nd):
    solve = scalar3d
    v, kw = survey(nd, 2)
    default_kw = {k: value for k, value in kw.items() if k != "accuracy"}
    with (
        solve(v, backend="cpu", **kw) as explicit,
        solve(v, backend="cpu", **default_kw) as default,
    ):
        np.testing.assert_array_equal(explicit.receivers, default.receivers)
    limit = 0.6 / (v.max() * np.sqrt(nd) / 10)
    with pytest.raises(ValueError, match="CFL"):
        solve(v, backend="cpu", **kw | {"dt": limit * 1.001})
    for accuracy in [True, 3, 4.0, 10]:
        with pytest.raises(ValueError, match="accuracy"):
            solve(v, backend="cpu", **kw | {"accuracy": accuracy})


@pytest.mark.npu
@pytest.mark.parametrize("nd", [3])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_native_all_orders_forward_adjoint(nd, accuracy):
    solve = scalar3d
    v, kw = survey(nd, accuracy, np.float32)
    gr = np.random.default_rng(17).normal(size=(1, 3, 25)).astype(np.float32)
    with solve(
        v, backend="cpu", requires_grad=True, checkpoint_interval=0, **kw
    ) as cpu:
        gc = cpu.backward(gr)
        expected = (cpu.receivers, cpu.wavefield, gc.velocity, gc.source_amplitudes)
    with solve(
        v, backend="npu", requires_grad=True, checkpoint_interval=0, **kw
    ) as npu:
        gn = npu.backward(gr)
        for actual, baseline in zip(
            (npu.receivers, npu.wavefield, gn.velocity, gn.source_amplitudes),
            expected,
            strict=True,
        ):
            assert np.linalg.norm(actual - baseline) <= 5e-05 * max(
                np.linalg.norm(baseline), 1e-20
            )
