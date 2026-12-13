"""FP64 mathematical oracle for the complete scalar step transpose.

Test support only: periodic shift notation is valid on zero-halo padded states.
This does not execute Ascend C or provide a CPU solver backend.
CPML coefficients are held fixed when differentiating c0=v^2 * dt^2.
"""

import numpy as np


def derivative(x, axis, inv, weights, second=False):
    if second:
        out = weights[0] * x
        weights = weights[1:]
    else:
        out = np.zeros_like(x)
    for k, weight in enumerate(weights, 1):
        plus, minus = np.roll(x, -k, axis), np.roll(x, k, axis)
        out = out + weight * (plus + minus if second else plus - minus)
    return out * (inv * inv if second else inv)


def step_and_pullback(state, q, c, source_indices, receiver_indices, inv, w1, w2):
    """Return (next state, records), and a VJP accepting cotangents for both."""
    u, previous, psi, zeta = state
    nd = len(psi)
    mask, c0 = c[1], c[0]
    total = np.zeros_like(u)
    psin, zetan, temporaries = [], [], []
    for d in range(nd):
        a, b, db = c[2 + 3 * d : 5 + 3 * d]
        first = derivative(u, d + 1, inv[d], w1)
        second = derivative(u, d + 1, inv[d], w2, True)
        tmp = (1 + b) * second + db * first + derivative(a * psi[d], d + 1, inv[d], w1)
        psin.append(mask * (b * first + a * psi[d]))
        zetan.append(mask * (b * tmp + a * zeta[d]))
        total += (1 + b) * tmp + a * zeta[d]
        temporaries.append((a, b, db))
    nxt = mask * (c0 * total + 2 * u - previous)
    shots = u.shape[0]
    records = np.take_along_axis(u.reshape(shots, -1), receiver_indices, axis=1)
    for shot in range(shots):
        np.add.at(
            nxt[shot].reshape(-1),
            source_indices[shot],
            -c0.reshape(-1)[source_indices[shot]] * q[shot],
        )

    def pullback(next_bar, records_bar):
        bu, bp, bpsi, bzeta = next_bar
        active = mask * bu
        gu = 2 * active + bp
        gp = -active
        gc0 = np.sum(active * total, axis=0)
        gq = np.empty_like(q)
        for shot in range(shots):
            si = source_indices[shot]
            gq[shot] = -c0.reshape(-1)[si] * bu[shot].reshape(-1)[si]
            np.add.at(gc0.reshape(-1), si, -q[shot] * bu[shot].reshape(-1)[si])
            np.add.at(gu[shot].reshape(-1), receiver_indices[shot], records_bar[shot])
        axis_bar = c0 * active
        gpsi, gzeta = [], []
        for d, (a, b, db) in enumerate(temporaries):
            tmp_bar = (1 + b) * axis_bar + b * mask * bzeta[d]
            first_bar = db * tmp_bar + b * mask * bpsi[d]
            second_bar = (1 + b) * tmp_bar
            # D1 transpose = -D1; D2 transpose = D2, with matched padded domain.
            gu += -derivative(first_bar, d + 1, inv[d], w1)
            gu += derivative(second_bar, d + 1, inv[d], w2, True)
            gpsi.append(a * mask * bpsi[d] - a * derivative(tmp_bar, d + 1, inv[d], w1))
            gzeta.append(a * (axis_bar + mask * bzeta[d]))
        return (gu, gp, np.stack(gpsi), np.stack(gzeta)), gq, gc0

    return ((nxt, u.copy(), np.stack(psin), np.stack(zetan)), records), pullback
