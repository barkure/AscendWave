"""Source waveforms: frequency in Hz, time in seconds."""

import numpy as np


def ricker(frequency, nt, dt, *, peak_time=None):
    """Ricker samples at t = 0, dt, ...; frequency Hz, dt/peak_time seconds."""
    if not isinstance(nt, (int, np.integer)) or nt < 1:
        raise ValueError("nt must be a positive integer")
    if not np.isfinite(frequency) or frequency <= 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("frequency and dt must be finite and positive")
    peak_time = 1.5 / frequency if peak_time is None else peak_time
    if not np.isfinite(peak_time) or peak_time < 0:
        raise ValueError("peak_time must be finite and nonnegative")
    t = np.arange(nt, dtype=np.float64) * dt
    a = (np.pi * frequency * (t - peak_time)) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)
