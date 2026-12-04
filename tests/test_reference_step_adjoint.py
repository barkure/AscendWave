"""Independent directional checks of the full-state discrete adjoint equations."""

import numpy as np
import pytest
from reference_step_adjoint import step_and_pullback


@pytest.mark.parametrize("nd", [2, 3])
@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_full_state_source_and_c0_pullback(nd, order):
    rng = np.random.default_rng(171)
    shape = (2, *(11,) * nd)
    r = order // 2
    w1 = {
        1: (0.5,),
        2: (2 / 3, -1 / 12),
        3: (3 / 4, -3 / 20, 1 / 60),
        4: (4 / 5, -1 / 5, 4 / 105, -1 / 280),
    }[r]
    w2 = {
        1: (-2, 1),
        2: (-2.5, 4 / 3, -1 / 12),
        3: (-49 / 18, 3 / 2, -3 / 20, 1 / 90),
        4: (-205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560),
    }[r]
    mask = np.zeros(shape[1:])
    mask[(slice(r, -r),) * nd] = 1
    state = tuple(
        (rng.normal(size=s) * mask for s in (shape, shape, (nd, *shape), (nd, *shape)))
    )
    direction = tuple((rng.normal(size=a.shape) * mask for a in state))
    c = rng.normal(scale=0.1, size=(2 + 3 * nd, *shape[1:]))
    c[0], c[1] = (0.1 + abs(c[0]), mask)
    q = rng.normal(size=(2, 2))
    dq, dc0 = (rng.normal(size=q.shape), rng.normal(size=c[0].shape))
    mid = np.ravel_multi_index((5,) * nd, shape[1:])
    indices = np.full((2, 2), mid)
    inv = [1 / (10 + d) for d in range(nd)]
    bar = tuple((rng.normal(size=a.shape) for a in state))
    recbar = rng.normal(size=(2, 2))
    (_, _), vjp = step_and_pullback(state, q, c, indices, indices, inv, w1, w2)
    gs, gq, gc0 = vjp(bar, recbar)
    analytic = (
        sum((np.sum(g * d) for g, d in zip(gs, direction)))
        + np.sum(gq * dq)
        + np.sum(gc0 * dc0)
    )

    def objective(eps):
        cc = c.copy()
        cc[0] += eps * dc0
        (output, records), _ = step_and_pullback(
            tuple((a + eps * d for a, d in zip(state, direction))),
            q + eps * dq,
            cc,
            indices,
            indices,
            inv,
            w1,
            w2,
        )
        return sum((np.sum(a * b) for a, b in zip(output, bar))) + np.sum(
            records * recbar
        )

    numerical = (objective(1e-05) - objective(-1e-05)) / 2e-05
    np.testing.assert_allclose(analytic, numerical, rtol=2e-07, atol=2e-07)


def test_multistep_reverse_including_recomputed_states():
    """Reverse a trajectory, recomputing a prefix as a future checkpoint replay would."""
    rng = np.random.default_rng(931)
    shape = (1, 5, 7, 9)
    state = tuple(
        (rng.normal(size=s) for s in (shape, shape, (3, *shape), (3, *shape)))
    )
    c = rng.normal(scale=0.05, size=(11, *shape[1:]))
    c[0], c[1] = (0.1, 1)
    indices = np.array([[20, 20]])
    q = rng.normal(size=(4, 1, 2))
    dq, dc = (rng.normal(size=q.shape), rng.normal(size=c[0].shape))
    bar = tuple((rng.normal(size=a.shape) for a in state))
    recbar = rng.normal(size=(4, 1, 2))

    def trajectory(cc, qq):
        current, outputs, pullbacks = (state, [], [])
        for source in qq:
            (current, records), pullback = step_and_pullback(
                current,
                source,
                cc,
                indices,
                indices,
                [0.1, 0.09, 0.08],
                (0.5,),
                (-2, 1),
            )
            outputs.append(records)
            pullbacks.append(pullback)
        return (current, np.stack(outputs), pullbacks)

    _, _, pullbacks = trajectory(c, q)
    adjoint, gradq, gradc = (bar, np.zeros_like(q), np.zeros_like(c[0]))
    for t in reversed(range(len(q))):
        _, _, replay = trajectory(c, q[: t + 1])
        adjoint, gradq[t], delta = replay[-1](adjoint, recbar[t])
        gradc += delta
    expected, reference_c = (bar, np.zeros_like(c[0]))
    for t in reversed(range(len(q))):
        expected, reference_q, delta = pullbacks[t](expected, recbar[t])
        np.testing.assert_array_equal(reference_q, gradq[t])
        reference_c += delta
    np.testing.assert_array_equal(reference_c, gradc)
    for a, b in zip(expected, adjoint):
        np.testing.assert_array_equal(a, b)

    def loss(eps):
        cc = c.copy()
        cc[0] += eps * dc
        final, records, _ = trajectory(cc, q + eps * dq)
        return sum((np.sum(a * b) for a, b in zip(final, bar))) + np.sum(
            records * recbar
        )

    finite = (loss(1e-05) - loss(-1e-05)) / 2e-05
    np.testing.assert_allclose(
        np.sum(gradq * dq) + np.sum(gradc * dc), finite, rtol=2e-07, atol=2e-07
    )
