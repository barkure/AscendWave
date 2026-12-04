"""Two-dimensional padded grids and survey validation.

Padding is PML plus the finite-difference halo on each face. Only the fast x
axis is aligned, and only when a caller asks for it. CPU references use
alignment 1, so the padded grid is exactly the logical grid.
"""

from dataclasses import dataclass

import numpy as np


def spacing2d(value):
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        a = np.repeat(a, 2)
    if a.shape != (2,) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("spacing must be positive scalar or (dy,dx)")
    return tuple(float(x) for x in a)


def widths2d(value):
    a = np.asarray(value)
    if a.ndim == 0:
        a = np.repeat(a, 4)
    if a.shape != (4,) or not np.issubdtype(a.dtype, np.integer) or (a < 0).any():
        raise ValueError("pml_width must be nonnegative integer or four face widths")
    return tuple(int(x) for x in a)


@dataclass(frozen=True)
class Grid2D:
    shape: tuple
    widths: tuple
    halo: int
    alignment: int = 1

    @property
    def pad(self):
        return tuple(
            (self.widths[2 * i] + self.halo, self.widths[2 * i + 1] + self.halo)
            for i in range(2)
        )

    @property
    def logical(self):
        return tuple(n + sum(p) for n, p in zip(self.shape, self.pad, strict=True))

    @property
    def padded(self):
        y, x = self.logical
        return y, ((x + self.alignment - 1) // self.alignment) * self.alignment

    @property
    def mask(self):
        mask = np.zeros(self.padded, dtype=bool)
        mask[tuple(slice(self.halo, n - self.halo) for n in self.logical)] = True
        return mask

    def extend(self, model):
        a = np.pad(model, self.pad, mode="edge")
        return np.pad(
            a, tuple((0, n - m) for n, m in zip(self.padded, self.logical, strict=True))
        )

    def crop(self, array):
        return array[
            (...,)
            + tuple(
                slice(p[0], p[0] + n) for p, n in zip(self.pad, self.shape, strict=True)
            )
        ].copy()

    def fold(self, array):
        out = array[tuple(slice(0, n) for n in self.logical)]
        for axis, (n, (lo, hi)) in enumerate(zip(self.shape, self.pad, strict=True)):
            a = np.moveaxis(out, axis, 0)
            b = a[lo : lo + n].copy()
            b[0] += a[:lo].sum(axis=0)
            b[-1] += a[lo + n :].sum(axis=0)
            out = np.moveaxis(b, 0, axis)
        return out

    def locations(self, value, name):
        a = np.asarray(value)
        if (
            a.ndim != 3
            or a.shape[2] != 2
            or a.shape[0] < 1
            or not np.issubdtype(a.dtype, np.integer)
        ):
            raise ValueError(f"{name} must be integer [shot,count,2] in (y,x) order")
        if (a < 0).any() or (a >= np.array(self.shape)).any():
            raise ValueError(f"{name} outside model")
        b = a.astype(np.int64) + np.array([p[0] for p in self.pad])
        return np.ascontiguousarray(b[..., 0] * self.padded[1] + b[..., 1])


def profile_layout(ny, pitch):
    """Float layout of the device PML pack: y profiles, then the x section.

    The x section stores a, b, db and the physical mask with 8-float side padding.
    """
    off_ax = ((3 * int(ny) + 7) // 8) * 8
    total = off_ax + 4 * (int(pitch) + 16)
    return off_ax, total


def survey(grid, source_locations, receiver_locations, amplitudes, dtype):
    src = grid.locations(source_locations, "source_locations")
    rec = grid.locations(receiver_locations, "receiver_locations")
    q = np.asarray(amplitudes, dtype=dtype)
    if (
        q.ndim != 3
        or q.shape[:2] != src.shape
        or q.shape[-1] < 1
        or not np.isfinite(q).all()
    ):
        raise ValueError("source_amplitudes must be finite [shot,source,time]")
    if src.shape[0] != rec.shape[0]:
        raise ValueError("source and receiver shot counts differ")
    return src, rec, np.array(q, copy=True, order="C")
