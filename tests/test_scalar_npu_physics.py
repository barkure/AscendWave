"""Physical absorption checks on real NPU solvers, with no CPU time-stepping reference."""

import numpy as np
import pytest

from ascendwave import ricker, scalar3d


@pytest.mark.npu
@pytest.mark.parametrize("nd", [3])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_homogeneous_pml_reduces_late_field(nd, accuracy, record_property):
    solve = scalar3d
    model = np.full((41,) * nd, 2000.0, np.float32)
    options = dict(
        grid_spacing=10.0,
        dt=0.001,
        accuracy=accuracy,
        source_amplitudes=ricker(20.0, 650, 0.001)[None, None],
        source_locations=np.array([[[20] * nd]]),
        receiver_locations=np.array([[[20] * nd]]),
        pml_freq=20.0,
        backend="npu",
    )
    norms = {}
    for width in (0, 16):
        with solve(model, **options, pml_width=width) as result:
            field = result.wavefield.astype(np.float64)
            assert np.isfinite(field).all() and np.isfinite(result.receivers).all()
            norms[width] = float(np.linalg.norm(field))
    assert norms[0] > 0
    ratio = norms[16] / norms[0]
    record_property("dimension", nd)
    record_property("accuracy", accuracy)
    record_property("late_field_norm_ratio", ratio)
    assert ratio < 0.1, (nd, accuracy, norms, ratio)
