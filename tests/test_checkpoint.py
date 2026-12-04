"""Exact replay, storage budgets and opt-in native parity."""

import numpy as np
import pytest
from test_3d import case

from ascendwave.common.checkpoint import plan_checkpoint


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("interval", [1, 5, 18, 100])
def test_replay_matches_full_history(dtype, interval):
    fn, model, kw = case()
    model = model.astype(dtype)
    with fn(model, requires_grad=True, checkpoint_interval=0, **kw) as full:
        weight = (
            np.random.default_rng(51).normal(size=full.receivers.shape).astype(dtype)
        )
        expected = full.backward(weight)
        with fn(
            model, requires_grad=True, checkpoint_interval=interval, **kw
        ) as replay:
            assert replay.storage_plan.interval == min(interval, 18)
            assert (
                replay.host_history_bytes == replay.storage_plan.retained_history_bytes
            )
            np.testing.assert_array_equal(full.receivers, replay.receivers)
            for name in ["wavefield"]:
                np.testing.assert_array_equal(
                    getattr(full, name), getattr(replay, name)
                )
            names = ["velocity", "source_amplitudes"]
            for _ in range(2):
                actual = replay.backward(weight)
                for name in names:
                    np.testing.assert_array_equal(
                        getattr(actual, name), getattr(expected, name)
                    )
        with pytest.raises(RuntimeError):
            replay.backward(weight)


def test_auto_replay_reduces_history_and_owns_source():
    fn, model, kw = case()
    kw["source_amplitudes"] = np.random.default_rng(2).normal(size=(2, 2, 151))
    with fn(model, requires_grad=True, checkpoint_interval=0, **kw) as full:
        weight = np.random.default_rng(3).normal(size=full.receivers.shape)
        expected = full.backward(weight)
        with fn(model, requires_grad=True, **kw) as replay:
            plan = replay.storage_plan
            assert plan.mode == "checkpoint"
            assert plan.estimated_peak_bytes < plan.full_peak_bytes
            assert replay.host_history_bytes < full.host_history_bytes
            np.testing.assert_array_equal(full.receivers, replay.receivers)
            kw["source_amplitudes"].fill(0)
            actual = replay.backward(weight)
            names = ["velocity", "source_amplitudes"]
            for name in names:
                np.testing.assert_array_equal(
                    getattr(actual, name), getattr(expected, name)
                )


def test_auto_planner_matches_exhaustive_search():
    rng = np.random.default_rng(18)
    for nt in [1, 2, 17, 36, 101, 256]:
        for _ in range(6):
            args = dict(
                steps=nt,
                state_bytes=2048,
                checkpoint_fields=int(rng.integers(1, 20)),
                history_fields=int(rng.integers(1, 8)),
                replay_fields=int(rng.integers(0, 25)),
                fixed_bytes=4096,
                forward_bytes=15000,
                backward_bytes=3000,
            )
            plans = [plan_checkpoint(**args, interval=k) for k in range(nt + 1)]
            best = min(plans, key=lambda p: p.estimated_peak_bytes)
            auto = plan_checkpoint(**args)
            assert auto == best
            assert (
                plan_checkpoint(
                    **args,
                    budget_bytes=auto.estimated_peak_bytes + 1024,
                    reserve_bytes=1024,
                )
                == best
            )
            with pytest.raises(MemoryError):
                plan_checkpoint(
                    **args,
                    budget_bytes=auto.estimated_peak_bytes + 1023,
                    reserve_bytes=1024,
                )


def test_budget_prefers_full_history_when_it_fits():
    args = dict(
        steps=200,
        state_bytes=1024 * 1024,
        checkpoint_fields=8,
        history_fields=1,
        replay_fields=15,
        fixed_bytes=2 * 1024 * 1024,
    )
    full = plan_checkpoint(**args, interval=0)
    tight = plan_checkpoint(**args)
    assert tight.mode == "checkpoint"
    assert tight.estimated_peak_bytes < full.estimated_peak_bytes
    assert (
        plan_checkpoint(
            **args, budget_bytes=full.estimated_peak_bytes + 4096, reserve_bytes=4096
        ).mode
        == "full"
    )
    assert (
        plan_checkpoint(
            **args, budget_bytes=full.estimated_peak_bytes - 1, reserve_bytes=0
        )
        == tight
    )


def test_invalid_budget_fails_before_native_execution():
    fn, model, kw = case()
    kw["backend"] = "npu"
    for requires_grad in [False, True]:
        with pytest.raises(MemoryError):
            fn(model, requires_grad=requires_grad, memory_budget_bytes=1, **kw)
        for invalid in [-1, 1.5, True]:
            with pytest.raises(ValueError):
                fn(
                    model,
                    requires_grad=requires_grad,
                    checkpoint_interval=invalid,
                    **kw,
                )


@pytest.mark.npu
def test_native_checkpoint_repeated_backward():
    fn, model, kw = case()
    model = model.astype(np.float32)
    kw["backend"] = "npu"
    with fn(model, requires_grad=True, checkpoint_interval=0, **kw) as full:
        weight = (
            np.random.default_rng(7)
            .normal(size=full.receivers.shape)
            .astype(np.float32)
        )
        expected = full.backward(weight)
        with fn(model, requires_grad=True, checkpoint_interval=5, **kw) as replay:
            np.testing.assert_array_equal(replay.receivers, full.receivers)
            plan = replay.storage_plan
            assert replay.device_bytes <= plan.estimated_peak_bytes
            names = ["velocity", "source_amplitudes"]
            for _ in range(2):
                actual = replay.backward(weight)
                for name in names:
                    np.testing.assert_allclose(
                        getattr(actual, name),
                        getattr(expected, name),
                        rtol=2e-06,
                        atol=1e-09,
                    )
