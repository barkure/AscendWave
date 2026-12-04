import argparse
import json
import platform

import numpy as np

from . import ricker, scalar3d
from .common.runtime import device_count, library_path


def main():
    parser = argparse.ArgumentParser(description="AscendWave native seismic modelling")
    parser.add_argument("command", choices=["doctor", "scalar-smoke"])
    args = parser.parse_args()
    if args.command == "doctor":
        result = {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "native_library": str(library_path()),
            "backend": "Ascend C + ACL",
            "visible_npus": device_count(),
        }
    else:
        velocity = np.full((13, 17, 21), 2000, np.float32)
        kw = {
            "grid_spacing": 10,
            "dt": 0.001,
            "source_amplitudes": ricker(20, 60, 0.001)[None, None],
            "source_locations": np.array([[[4, 8, 10]]]),
            "receiver_locations": np.column_stack(
                (np.full(17, 3), np.full(17, 8), np.arange(2, 19))
            )[None],
            "pml_width": (3, 4, 2, 5, 3, 3),
            "pml_freq": 20,
            "max_velocity": 2000,
            "requires_grad": True,
        }
        cotangent = np.random.default_rng(8).normal(size=(1, 17, 60)).astype(np.float32)
        with scalar3d(velocity, backend="npu", **kw) as npu:
            gradient = npu.backward(cotangent)
            lhs = float(np.vdot(npu.receivers.astype(np.float64), cotangent))
            rhs = float(
                np.vdot(
                    kw["source_amplitudes"].astype(np.float64),
                    gradient.source_amplitudes,
                )
            )
            error = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
            finite = all(
                np.isfinite(value).all()
                for value in (
                    npu.receivers,
                    npu.wavefield,
                    gradient.velocity,
                    gradient.source_amplitudes,
                )
            )
            active = all(
                np.any(value != 0)
                for value in (
                    npu.receivers,
                    gradient.velocity,
                    gradient.source_amplitudes,
                )
            )
            result = {
                "passed": bool(finite and active and error < 2e-5),
                "source_dot_relative_error": error,
                "finite_outputs": bool(finite),
                "nonzero_outputs_and_gradients": bool(active),
                "npu_compute_seconds": npu.compute_seconds,
                "device_buffer_bytes": npu.device_bytes,
            }
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 1)
    print(json.dumps(result, indent=2))
