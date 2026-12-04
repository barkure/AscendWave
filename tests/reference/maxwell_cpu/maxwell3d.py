"""3D Yee FDTD + CPML CPU reference and exact discrete adjoint for maxwell3d."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ascendwave.common.grid3d import Grid3D, survey
from ascendwave.common.survey import scatter_add as _scatter

EPS0 = 8.854187817e-12
MU0 = 4.0e-7 * np.pi


@dataclass
class Maxwell3DGradient:
    epsilon_r: np.ndarray
    sigma: np.ndarray
    source_amplitudes: np.ndarray


@dataclass
class Maxwell3DResult:
    receivers: np.ndarray
    ez_final: np.ndarray
    time: np.ndarray
    backend: str
    requires_grad: bool
    compute_seconds: float
    device_bytes: int
    callback_steps: int
    _context: object = None
    checkpoint_plan: object = None

    def backward(self, receiver_gradient):
        if not self.requires_grad or self._context is None:
            raise RuntimeError("backward() requires maxwell3d_cpu(..., requires_grad=True)")
        grad = np.asarray(receiver_gradient, dtype=self.receivers.dtype)
        return self._context.backward(grad)

    def close(self):
        if self._context is not None:
            self._context.close()
            self._context = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _cpml_1d(n, lo, hi, d, dt, f0, dtype):
    b = np.ones(n, dtype=dtype)
    a = np.zeros(n, dtype=dtype)
    if lo <= 0 and hi <= 0:
        return b, a
    m = 3.0
    sigma_max = (m + 1.0) / (150.0 * np.pi * d)
    alpha_max = 2.0 * np.pi * f0 * 0.1
    if lo > 0:
        dist = np.arange(lo, 0, -1, dtype=np.float64) / lo
        sig = sigma_max * (dist ** m)
        alp = alpha_max * (1.0 - dist)
        b[:lo] = np.exp(-(sig + alp) * dt / EPS0)
        denom = sig + alp
        a[:lo] = np.where(denom > 0, sig / denom * (b[:lo] - 1.0), 0.0)
    if hi > 0:
        dist = np.arange(1, hi + 1, dtype=np.float64) / hi
        sig = sigma_max * (dist ** m)
        alp = alpha_max * (1.0 - dist)
        b[n - hi :] = np.exp(-(sig + alp) * dt / EPS0)
        denom = sig + alp
        a[n - hi :] = np.where(denom > 0, sig / denom * (b[n - hi :] - 1.0), 0.0)
    return b.astype(dtype), a.astype(dtype)


def prepare_maxwell3d(
    epsilon_r,
    sigma,
    grid_spacing,
    dt,
    source_locations,
    receiver_locations,
    source_amplitudes,
    pml_width=6,
    pml_freq=1e8,
    receiver_stride=1,
    dtype=np.float64,
):
    eps = np.asarray(epsilon_r, dtype=dtype)
    sig = np.asarray(sigma, dtype=dtype)
    if eps.ndim != 3 or sig.shape != eps.shape:
        raise ValueError("epsilon_r and sigma must be 3D arrays with the same shape")
    dz, dy, dx = (
        (float(grid_spacing),) * 3
        if isinstance(grid_spacing, (int, float))
        else tuple(float(v) for v in grid_spacing)
    )
    dt = float(dt)
    widths = (
        (int(pml_width),) * 6
        if isinstance(pml_width, (int, np.integer))
        else tuple(int(v) for v in pml_width)
    )
    grid = Grid3D(eps.shape, widths, 1)
    eps_p = grid.extend(eps).astype(dtype)
    sig_p = grid.extend(sig).astype(dtype)

    denom = eps_p * EPS0 + 0.5 * sig_p * dt
    numer = eps_p * EPS0 - 0.5 * sig_p * dt
    ca = (numer / denom).astype(dtype)
    cb = (dt / denom).astype(dtype)
    db = dtype(dt / MU0)

    dca_deps = (EPS0 * sig_p * dt / (denom * denom)).astype(dtype)
    dca_dsig = (-eps_p * EPS0 * dt / (denom * denom)).astype(dtype)
    dcb_deps = (-dt * EPS0 / (denom * denom)).astype(dtype)
    dcb_dsig = (-0.5 * dt * dt / (denom * denom)).astype(dtype)

    lz = eps.shape[0] + widths[0] + widths[1] + 2
    ly = eps.shape[1] + widths[2] + widths[3] + 2
    lx = eps.shape[2] + widths[4] + widths[5] + 2

    bz, az = _cpml_1d(lz, widths[0], widths[1], dz, dt, pml_freq, dtype)
    by, ay = _cpml_1d(ly, widths[2], widths[3], dy, dt, pml_freq, dtype)
    bx, ax = _cpml_1d(lx, widths[4], widths[5], dx, dt, pml_freq, dtype)

    src, rec, q = survey(grid, source_locations, receiver_locations, source_amplitudes, dtype)
    return {
        "grid": grid,
        "lz": lz,
        "ly": ly,
        "lx": lx,
        "ca": ca,
        "cb": cb,
        "db": db,
        "dca_deps": dca_deps,
        "dca_dsig": dca_dsig,
        "dcb_deps": dcb_deps,
        "dcb_dsig": dcb_dsig,
        "bz": bz,
        "az": az,
        "by": by,
        "ay": ay,
        "bx": bx,
        "ax": ax,
        "src": src,
        "rec": rec,
        "q": q,
        "dz": dz,
        "dy": dy,
        "dx": dx,
        "dt": dt,
        "receiver_stride": int(receiver_stride),
    }


def _step_fwd(p, state, t, capture=False):
    ex, ey, ez, hx, hy, hz = state[:6]
    lz, ly, lx = p["lz"], p["ly"], p["lx"]
    dz, dy, dx = p["dz"], p["dy"], p["dx"]
    ca, cb, db = p["ca"], p["cb"], p["db"]

    # 1. Update Hx, Hy, Hz
    # Hx: [0..lz-2, 0..ly-2, 0..lx-1]
    dez_dy = (ez[:, : lz - 1, 1:ly, :lx] - ez[:, : lz - 1, : ly - 1, :lx]) / dy
    dey_dz = (ey[:, 1:lz, : ly - 1, :lx] - ey[:, : lz - 1, : ly - 1, :lx]) / dz
    hx[:, : lz - 1, : ly - 1, :lx] -= db * (dez_dy - dey_dz)

    # Hy: [0..lz-2, 0..ly-1, 0..lx-2]
    dex_dz = (ex[:, 1:lz, :ly, : lx - 1] - ex[:, : lz - 1, :ly, : lx - 1]) / dz
    dez_dx = (ez[:, : lz - 1, :ly, 1:lx] - ez[:, : lz - 1, :ly, : lx - 1]) / dx
    hy[:, : lz - 1, :ly, : lx - 1] -= db * (dex_dz - dez_dx)

    # Hz: [0..lz-1, 0..ly-2, 0..lx-2]
    dey_dx = (ey[:, :lz, : ly - 1, 1:lx] - ey[:, :lz, : ly - 1, : lx - 1]) / dx
    dex_dy = (ex[:, :lz, 1:ly, : lx - 1] - ex[:, :lz, : ly - 1, : lx - 1]) / dy
    hz[:, :lz, : ly - 1, : lx - 1] -= db * (dey_dx - dex_dy)

    # 2. Update Ex, Ey, Ez (interior [1..lz-2, 1..ly-2, 1..lx-2])
    saved = (ex.copy(), ey.copy(), ez.copy()) if capture else None

    dhz_dy = (hz[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] - hz[:, 1 : lz - 1, 0 : ly - 2, 1 : lx - 1]) / dy
    dhy_dz = (hy[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] - hy[:, 0 : lz - 2, 1 : ly - 1, 1 : lx - 1]) / dz
    ex[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] = (
        ca[1 : lz - 1, 1 : ly - 1, 1 : lx - 1] * ex[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1]
        + cb[1 : lz - 1, 1 : ly - 1, 1 : lx - 1] * (dhz_dy - dhy_dz)
    )

    dhx_dz = (hx[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] - hx[:, 0 : lz - 2, 1 : ly - 1, 1 : lx - 1]) / dz
    dhz_dx = (hz[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] - hz[:, 1 : lz - 1, 1 : ly - 1, 0 : lx - 2]) / dx
    ey[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] = (
        ca[1 : lz - 1, 1 : ly - 1, 1 : lx - 1] * ey[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1]
        + cb[1 : lz - 1, 1 : ly - 1, 1 : lx - 1] * (dhx_dz - dhz_dx)
    )

    dhy_dx = (hy[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] - hy[:, 1 : lz - 1, 1 : ly - 1, 0 : lx - 2]) / dx
    dhx_dy = (hx[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] - hx[:, 1 : lz - 1, 0 : ly - 2, 1 : lx - 1]) / dy
    ez[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1] = (
        ca[1 : lz - 1, 1 : ly - 1, 1 : lx - 1] * ez[:, 1 : lz - 1, 1 : ly - 1, 1 : lx - 1]
        + cb[1 : lz - 1, 1 : ly - 1, 1 : lx - 1] * (dhy_dx - dhx_dy)
    )

    _scatter(ez, p["src"], -cb.ravel()[p["src"]] * p["q"][..., t])
    if capture:
        saved = (*saved, ex.copy(), ey.copy(), ez.copy())
    return [ex, ey, ez, hx, hy, hz], saved


class Maxwell3DContext:
    def __init__(self, p, history):
        self.p, self.history = p, history

    def close(self):
        if self.history is not None:
            self.history.clear()
            self.history = None

    def backward(self, grad_in):
        p = self.p
        shots = p["q"].shape[0]
        lz, ly, lx = p["lz"], p["ly"], p["lx"]
        dz, dy, dx = p["dz"], p["dy"], p["dx"]
        ca, cb, db = p["ca"], p["cb"], p["db"]
        gradient = np.asarray(grad_in, dtype=ca.dtype).transpose(0, 2, 1)

        lex = np.zeros((shots, *ca.shape), ca.dtype)
        ley = np.zeros_like(lex)
        lez = np.zeros_like(lex)
        lhx = np.zeros_like(lex)
        lhy = np.zeros_like(lex)
        lhz = np.zeros_like(lex)
        geps = np.zeros(ca.shape, ca.dtype)
        gsig = np.zeros(ca.shape, ca.dtype)
        gq = np.zeros_like(p["q"])

        slz = slice(1, lz - 1)
        sly = slice(1, ly - 1)
        slx = slice(1, lx - 1)

        for t, saved in reversed(self.history):
            bar_ez = np.take_along_axis(lez.reshape(shots, -1), p["src"], axis=1)
            gq[..., t] = -cb.ravel()[p["src"]] * bar_ez
            np.add.at(geps.ravel(), p["src"], -p["dcb_deps"].ravel()[p["src"]] * p["q"][..., t] * bar_ez)
            np.add.at(gsig.ravel(), p["src"], -p["dcb_dsig"].ravel()[p["src"]] * p["q"][..., t] * bar_ez)

            if saved is not None:
                ex_p, ey_p, ez_p, ex_a, ey_a, ez_a = saved
                ez_ns = ez_a.copy()
                _scatter(ez_ns, p["src"], cb.ravel()[p["src"]] * p["q"][..., t])
                for lf, fp, fa in ((lex, ex_p, ex_a), (ley, ey_p, ey_a), (lez, ez_p, ez_ns)):
                    curl = (fa[:, slz, sly, slx] - ca[slz, sly, slx] * fp[:, slz, sly, slx]) / cb[slz, sly, slx]
                    dca_acc = np.sum(lf[:, slz, sly, slx] * fp[:, slz, sly, slx], axis=0)
                    dcb_acc = np.sum(lf[:, slz, sly, slx] * curl, axis=0)
                    geps[slz, sly, slx] += dca_acc * p["dca_deps"][slz, sly, slx] + dcb_acc * p["dcb_deps"][slz, sly, slx]
                    gsig[slz, sly, slx] += dca_acc * p["dca_dsig"][slz, sly, slx] + dcb_acc * p["dcb_dsig"][slz, sly, slx]

            # Adjoint of Ex, Ey, Ez
            lc_x = cb[slz, sly, slx] * lex[:, slz, sly, slx]
            lex[:, slz, sly, slx] *= ca[slz, sly, slx]
            lhz[:, slz, sly, slx] += lc_x / dy
            lhz[:, slz, 0 : ly - 2, slx] -= lc_x / dy
            lhy[:, slz, sly, slx] -= lc_x / dz
            lhy[:, 0 : lz - 2, sly, slx] += lc_x / dz

            lc_y = cb[slz, sly, slx] * ley[:, slz, sly, slx]
            ley[:, slz, sly, slx] *= ca[slz, sly, slx]
            lhx[:, slz, sly, slx] += lc_y / dz
            lhx[:, 0 : lz - 2, sly, slx] -= lc_y / dz
            lhz[:, slz, sly, slx] -= lc_y / dx
            lhz[:, slz, sly, 0 : lx - 2] += lc_y / dx

            lc_z = cb[slz, sly, slx] * lez[:, slz, sly, slx]
            lez[:, slz, sly, slx] *= ca[slz, sly, slx]
            lhy[:, slz, sly, slx] += lc_z / dx
            lhy[:, slz, sly, 0 : lx - 2] -= lc_z / dx
            lhx[:, slz, sly, slx] -= lc_z / dy
            lhx[:, slz, 0 : ly - 2, slx] += lc_z / dy

            # Adjoint of Hx, Hy, Hz
            lhx_s = -db * lhx[:, : lz - 1, : ly - 1, :lx]
            lez[:, : lz - 1, 1:ly, :lx] += lhx_s / dy
            lez[:, : lz - 1, : ly - 1, :lx] -= lhx_s / dy
            ley[:, 1:lz, : ly - 1, :lx] -= lhx_s / dz
            ley[:, : lz - 1, : ly - 1, :lx] += lhx_s / dz

            lhy_s = -db * lhy[:, : lz - 1, :ly, : lx - 1]
            lex[:, 1:lz, :ly, : lx - 1] += lhy_s / dz
            lex[:, : lz - 1, :ly, : lx - 1] -= lhy_s / dz
            lez[:, : lz - 1, :ly, 1:lx] -= lhy_s / dx
            lez[:, : lz - 1, :ly, : lx - 1] += lhy_s / dx

            lhz_s = -db * lhz[:, :lz, : ly - 1, : lx - 1]
            ley[:, :lz, : ly - 1, 1:lx] += lhz_s / dx
            ley[:, :lz, : ly - 1, : lx - 1] -= lhz_s / dx
            lex[:, :lz, 1:ly, : lx - 1] -= lhz_s / dy
            lex[:, :lz, : ly - 1, : lx - 1] += lhz_s / dy

            if t % p["receiver_stride"] == 0:
                _scatter(lez, p["rec"], gradient[:, t // p["receiver_stride"]])

        return Maxwell3DGradient(p["grid"].fold(geps), p["grid"].fold(gsig), gq)


def maxwell3d_cpu(
    epsilon_r,
    sigma,
    grid_spacing,
    dt,
    *,
    source_locations=None,
    receiver_locations=None,
    source_amplitudes=None,
    pml_width=6,
    pml_freq=1e8,
    receiver_stride=1,
    requires_grad=False,
    checkpoint_interval=None,
    dtype=np.float64,
):
    p = prepare_maxwell3d(
        epsilon_r,
        sigma,
        grid_spacing,
        dt,
        source_locations,
        receiver_locations,
        source_amplitudes,
        pml_width=pml_width,
        pml_freq=pml_freq,
        receiver_stride=receiver_stride,
        dtype=dtype,
    )
    shots, _, nt = p["q"].shape
    shape = (shots, *p["ca"].shape)
    state = [np.zeros(shape, p["ca"].dtype) for _ in range(6)]
    out = np.empty((shots, (nt - 1) // receiver_stride + 1, p["rec"].shape[1]), p["ca"].dtype)
    hist = [] if requires_grad else None
    t0 = perf_counter()
    for t in range(nt):
        if t % receiver_stride == 0:
            out[:, t // receiver_stride] = np.take_along_axis(state[2].reshape(shots, -1), p["rec"], axis=1)
        state, saved = _step_fwd(p, state, t, requires_grad)
        if hist is not None:
            hist.append((t, saved))
    compute = perf_counter() - t0
    return Maxwell3DResult(
        out.transpose(0, 2, 1).copy(),
        p["grid"].crop(state[2]),
        np.arange(0, nt, receiver_stride) * float(dt),
        "cpu",
        requires_grad,
        compute,
        0,
        0,
        Maxwell3DContext(p, hist) if requires_grad else None,
        None,
    )
