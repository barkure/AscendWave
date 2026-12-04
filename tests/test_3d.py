import numpy as np
import pytest
from reference.scalar_dispatch import scalar3d


def case():
    rng = np.random.default_rng(13)
    shape = (5, 6, 7)
    sources = np.array([[[1, 2, 3], [1, 2, 3]], [[2, 3, 4], [3, 2, 3]]])
    receivers = np.array([[[1, 2, 3], [2, 3, 2]], [[2, 2, 3], [2, 2, 3]]])
    kw = dict(
        source_locations=sources,
        receiver_locations=receivers,
        source_amplitudes=rng.normal(size=(2, 2, 18)),
        pml_width=(1, 2, 2, 1, 1, 2),
        backend="cpu",
    )
    model = rng.uniform(1700, 2200, shape)
    kw.update(
        grid_spacing=(8.0, 9.0, 10.0), dt=0.001, pml_freq=20.0, max_velocity=2300.0
    )
    return (scalar3d, model, kw)


@pytest.mark.parametrize(
    "parameter,eps", [("velocity", 0.001), ("source_amplitudes", 1e-05)]
)
def test_3d_adjoint(parameter, eps):
    fn, model, kw = case()
    rng = np.random.default_rng(39)
    with fn(model, requires_grad=True, **kw) as result:
        cotangent = rng.normal(size=result.receivers.shape)
        grad = result.backward(cotangent)
        np.testing.assert_array_equal(
            getattr(grad, parameter), getattr(result.backward(cotangent), parameter)
        )
    a, b, kp, km = (model, model, dict(kw), dict(kw))
    direction = rng.normal(size=getattr(grad, parameter).shape)
    direction /= np.linalg.norm(direction)
    if parameter in ("velocity", "epsilon_r"):
        a, b = (model + eps * direction, model - eps * direction)
    else:
        kp[parameter], km[parameter] = (
            kw[parameter] + eps * direction,
            kw[parameter] - eps * direction,
        )
    delta = fn(a, **kp).receivers - fn(b, **km).receivers
    fd = np.sum(delta * cotangent) / (2 * eps)
    actual = np.sum(getattr(grad, parameter) * direction)
    np.testing.assert_allclose(actual, fd, rtol=3e-06, atol=1e-10)
    with pytest.raises(RuntimeError):
        result.backward(cotangent)


def test_3d_zero_cfl_and_batch():
    fn, model, kw = case()
    full = fn(model, **kw).receivers
    for i in range(2):
        one = {
            k: v[i : i + 1]
            if k in ("source_locations", "receiver_locations", "source_amplitudes")
            else v
            for k, v in kw.items()
        }
        np.testing.assert_allclose(
            fn(model, **one).receivers, full[i : i + 1], rtol=1e-13, atol=1e-13
        )
    with pytest.raises(ValueError, match="CFL"):
        fn(model, **kw | {"dt": 1.0})
    out = fn(
        model, **kw | {"source_amplitudes": np.zeros_like(kw["source_amplitudes"])}
    )
    assert not out.receivers.any()


@pytest.mark.npu
def test_native_3d_matches_reference():
    fn, model, kw = case()
    model = model.astype(np.float32)
    with (
        fn(model, requires_grad=True, **kw) as cpu,
        fn(model, requires_grad=True, **kw | {"backend": "npu"}) as native,
    ):
        expected_fields = [cpu.wavefield]
        actual_fields = [native.wavefield]
        for a, b in zip(
            [native.receivers] + actual_fields,
            [cpu.receivers] + expected_fields,
            strict=True,
        ):
            assert np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30) < 5e-05
        cotangent = (
            np.random.default_rng(4).normal(size=cpu.receivers.shape).astype(np.float32)
        )
        cg = cpu.backward(cotangent)
        names = ("velocity", "source_amplitudes")
        for _ in range(2):
            ng = native.backward(cotangent)
            for name in names:
                a, b = (getattr(ng, name), getattr(cg, name))
                assert np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30) < 0.0001


def test_cyclic_axis_rotation():
    fn, model, kw = case()
    original = fn(model, **kw).receivers
    axes = (2, 0, 1)
    rotated = dict(kw)
    rotated["source_locations"] = kw["source_locations"][..., axes]
    rotated["receiver_locations"] = kw["receiver_locations"][..., axes]
    rotated["grid_spacing"] = tuple((kw["grid_spacing"][a] for a in axes))
    rotated["pml_width"] = tuple(
        (w for a in axes for w in kw["pml_width"][2 * a : 2 * a + 2])
    )
    actual = fn(model.transpose(axes), **rotated).receivers
    np.testing.assert_allclose(actual, original, rtol=1e-11, atol=1e-12)
