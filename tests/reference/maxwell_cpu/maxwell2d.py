"""Test-only NumPy reference for 2D TMz Maxwell (GPR) FDTD with CPML and discrete adjoint."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ascendwave.common.checkpoint import plan_checkpoint
from ascendwave.common.grid2d import Grid2D, spacing2d, survey, widths2d
from ascendwave.common.survey import scatter_add as _scatter
from ascendwave.scalar.common import ScalarResult

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi
C0 = 1.0 / np.sqrt(MU0 * EPS0)


@dataclass
class MaxwellResult(ScalarResult):
    def backward(self, receiver_gradient):
        if self._context is None:
            raise RuntimeError("Call maxwell2d(..., requires_grad=True) before backward; context may be closed")
        g = np.asarray(receiver_gradient, dtype=self.receivers.dtype)
        return self._context.backward(np.ascontiguousarray(g.transpose(0, 2, 1)))


@dataclass
class MaxwellGradient:
    epsilon_r: np.ndarray
    sigma: np.ndarray
    source_amplitudes: np.ndarray
    compute_seconds: float = 0.0
    timings: dict = field(default_factory=dict, repr=False)


def _cpml_1d(length, lo, hi, h, dt, freq, vmax, dtype):
    """1D CPML (a, b) for E-grid (integer) and H-grid (half-cell) nodes."""
    # Standard CPML: sigma_max = 0.8 * (m + 1) / (eta0 * h), kappa = 1, alpha_max = 2*pi*freq*eps0
    m = 3.0
    alpha_max = 2.0 * np.pi * freq * EPS0 * 0.5
    eta0 = np.sqrt(MU0 / EPS0)
    sigma_max = 0.8 * (m + 1.0) / (eta0 * h)

    def make(positions):
        d = np.zeros(length, dtype=np.float64)
        if lo > 0:
            idx = positions < lo
            d[idx] = np.clip((lo - positions[idx]) / lo, 0.0, 1.0)
        if hi > 0:
            start = length - hi
            idx = positions > start
            d[idx] = np.clip((positions[idx] - start) / hi, 0.0, 1.0)
        sig = sigma_max * (d**m)
        alp = alpha_max * np.maximum(1.0 - d, 0.0)
        b = np.exp(-(sig / EPS0 + alp / EPS0) * dt)
        denom = sig + alp
        a = np.where(denom > 0.0, (sig / denom) * (b - 1.0), 0.0)
        return a.astype(dtype), b.astype(dtype)

    pos_e = np.arange(length, dtype=np.float64)
    pos_h = np.arange(length, dtype=np.float64) + 0.5
    ae, be = make(pos_e)
    ah, bh = make(pos_h)
    return ae, be, ah, bh


def prepare_maxwell2d(
    epsilon_r,
    sigma,
    spacing,
    dt,
    sources,
    receivers,
    waves,
    widths,
    frequency,
    backend,
    device,
    receiver_stride=1,
):
    dtype = (
        np.float64
        if backend == "cpu" and np.asarray(epsilon_r).dtype == np.float64
        else np.float32
    )
    eps = np.asarray(epsilon_r, dtype=dtype)
    sig = np.asarray(sigma, dtype=dtype)
    if eps.ndim != 2 or eps.shape != sig.shape or min(eps.shape) < 5:
        raise ValueError("epsilon_r and sigma must have matching 2D shape >= 5")
    if not (np.isfinite(eps).all() and (eps >= 1.0).all()):
        raise ValueError("epsilon_r must be finite and >= 1.0")
    if not (np.isfinite(sig).all() and (sig >= 0.0).all()):
        raise ValueError("sigma must be finite and >= 0.0")
    h = spacing2d(spacing)
    vmax = C0 / float(np.sqrt(eps.min()))
    cfl = 1.0 / (vmax * np.linalg.norm(1.0 / np.array(h)))
    if not np.isfinite(dt) or not 0.0 < dt <= cfl:
        raise ValueError(f"dt={dt} exceeds 2D Yee CFL limit {cfl:.8g}")
    alignment = 8 if backend == "npu" else 1
    grid = Grid2D(eps.shape, widths2d(widths), 1, alignment)
    src, rec, q = survey(grid, sources, receivers, waves, dtype)
    eps_ext = grid.extend(eps)
    sig_ext = grid.extend(sig)
    denom = EPS0 * eps_ext / dt + 0.5 * sig_ext
    ca = ((EPS0 * eps_ext / dt - 0.5 * sig_ext) / denom).astype(dtype)
    cb = (1.0 / denom).astype(dtype)
    # Exact partial derivatives of (ca, cb) wrt (epsilon_r, sigma)
    dca_deps = (EPS0 * sig_ext / dt) / (denom * denom)
    dcb_deps = (-EPS0 / dt) / (denom * denom)
    dca_dsig = (-EPS0 * eps_ext / dt) / (denom * denom)
    dcb_dsig = (-0.5) / (denom * denom)
    db = np.float64(dt / MU0)

    ly, lx = grid.logical
    aey, bey, ahy, bhy = _cpml_1d(ly, grid.widths[0], grid.widths[1], h[0], dt, frequency, vmax, dtype)
    aex, bex, ahx, bhx = _cpml_1d(lx, grid.widths[2], grid.widths[3], h[1], dt, frequency, vmax, dtype)
    return dict(
        grid=grid,
        ca=ca,
        cb=cb,
        dca_deps=dca_deps.astype(dtype),
        dcb_deps=dcb_deps.astype(dtype),
        dca_dsig=dca_dsig.astype(dtype),
        dcb_dsig=dcb_dsig.astype(dtype),
        db=dtype(db),
        q=q,
        src=src,
        rec=rec,
        h=h,
        dt=dtype(dt),
        receiver_stride=int(receiver_stride),
        pml=(aey, bey, ahy, bhy, aex, bex, ahx, bhx),
        device=device,
    )


def _step_fwd(p, state, t, capture):
    ez, hx, hy, pe_y, pe_x, ph_y, ph_x = state
    ca, cb, db = p["ca"], p["cb"], p["db"]
    aey, bey, ahy, bhy, aex, bex, ahx, bhx = p["pml"]
    dy, dx = p["h"]
    ly, lx = p["grid"].logical

    # 1. Update Hx, Hy (half-step)
    dez_dy = (ez[:, 1:ly, :lx] - ez[:, : ly - 1, :lx]) / dy
    ph_y[:, : ly - 1, :lx] = bhy[: ly - 1, None] * ph_y[:, : ly - 1, :lx] + ahy[: ly - 1, None] * dez_dy
    hx[:, : ly - 1, :lx] = hx[:, : ly - 1, :lx] - db * (dez_dy + ph_y[:, : ly - 1, :lx])

    dez_dx = (ez[:, :ly, 1:lx] - ez[:, :ly, : lx - 1]) / dx
    ph_x[:, :ly, : lx - 1] = bhx[None, : lx - 1] * ph_x[:, :ly, : lx - 1] + ahx[None, : lx - 1] * dez_dx
    hy[:, :ly, : lx - 1] = hy[:, :ly, : lx - 1] + db * (dez_dx + ph_x[:, :ly, : lx - 1])

    # 2. Update Ez (interior y in [1..ly-2], x in [1..lx-2])
    ez_prev = ez.copy() if capture else None
    dhy_dx = (hy[:, 1 : ly - 1, 1 : lx - 1] - hy[:, 1 : ly - 1, 0 : lx - 2]) / dx
    dhx_dy = (hx[:, 1 : ly - 1, 1 : lx - 1] - hx[:, 0 : ly - 2, 1 : lx - 1]) / dy
    pe_x[:, 1 : ly - 1, 1 : lx - 1] = (
        bex[None, 1 : lx - 1] * pe_x[:, 1 : ly - 1, 1 : lx - 1]
        + aex[None, 1 : lx - 1] * dhy_dx
    )
    pe_y[:, 1 : ly - 1, 1 : lx - 1] = (
        bey[1 : ly - 1, None] * pe_y[:, 1 : ly - 1, 1 : lx - 1]
        + aey[1 : ly - 1, None] * dhx_dy
    )
    curl_h = (dhy_dx + pe_x[:, 1 : ly - 1, 1 : lx - 1]) - (dhx_dy + pe_y[:, 1 : ly - 1, 1 : lx - 1])
    ez[:, 1 : ly - 1, 1 : lx - 1] = (
        ca[1 : ly - 1, 1 : lx - 1] * ez[:, 1 : ly - 1, 1 : lx - 1]
        + cb[1 : ly - 1, 1 : lx - 1] * curl_h
    )
    _scatter(ez, p["src"], -cb.ravel()[p["src"]] * p["q"][..., t])
    saved = (ez_prev, ez.copy()) if capture else None
    return [ez, hx, hy, pe_y, pe_x, ph_y, ph_x], saved


class Maxwell2DContext:
    def __init__(self, p, history):
        self.p, self.history = p, history

    def close(self):
        if self.history is not None:
            self.history.close()
            self.history = None

    def backward(self, gradient):
        p = self.p
        if self.history is None:
            raise RuntimeError("closed maxwell2d context")
        ca, cb, db = p["ca"], p["cb"], p["db"]
        aey, bey, ahy, bhy, aex, bex, ahx, bhx = p["pml"]
        dy, dx = p["h"]
        ly, lx = p["grid"].logical
        shots = p["waves_shape"][0] if "waves_shape" in p else p["q"].shape[0]
        shape = (shots, *ca.shape)

        # Adjoint state variables (initialized to 0)
        lez, lhx, lhy, lpe_y, lpe_x, lph_y, lph_x = (np.zeros(shape, ca.dtype) for _ in range(7))
        geps = np.zeros(ca.shape, ca.dtype)
        gsig = np.zeros(ca.shape, ca.dtype)
        gq = np.zeros_like(p["q"])

        for t, saved in self.history.reverse():
            # Adjoint of source injection: ez[src] -= cb[src] * q[t]
            bar_ez = np.take_along_axis(lez.reshape(shots, -1), p["src"], axis=1)
            gq[..., t] = -cb.ravel()[p["src"]] * bar_ez
            # Source term also depends on cb[src] -> contributes to geps, gsig via dcb
            np.add.at(
                geps.ravel(),
                p["src"],
                -p["dcb_deps"].ravel()[p["src"]] * p["q"][..., t] * bar_ez,
            )
            np.add.at(
                gsig.ravel(),
                p["src"],
                -p["dcb_dsig"].ravel()[p["src"]] * p["q"][..., t] * bar_ez,
            )

            # Adjoint of Ez update on interior [1..ly-2, 1..lx-2]
            if saved is not None:
                ez_prev, ez_after = saved
                # Note: ez_after includes source injection, subtract it to get pure Ez^{t+1} before source?
                # Actually, ez_after[src] had -cb*q[t] added; we already accounted for -cb*q[t] above!
                # The remaining part of dL/dca and dL/dcb comes from ca*ez_prev + cb*curl_h:
                ez_no_src = ez_after.copy()
                _scatter(ez_no_src, p["src"], cb.ravel()[p["src"]] * p["q"][..., t])
                curl_h = (ez_no_src[:, 1 : ly - 1, 1 : lx - 1] - ca[1 : ly - 1, 1 : lx - 1] * ez_prev[:, 1 : ly - 1, 1 : lx - 1]) / cb[1 : ly - 1, 1 : lx - 1]
                lez_int = lez[:, 1 : ly - 1, 1 : lx - 1]
                dca_acc = np.sum(lez_int * ez_prev[:, 1 : ly - 1, 1 : lx - 1], axis=0)
                dcb_acc = np.sum(lez_int * curl_h, axis=0)
                geps[1 : ly - 1, 1 : lx - 1] += dca_acc * p["dca_deps"][1 : ly - 1, 1 : lx - 1] + dcb_acc * p["dcb_deps"][1 : ly - 1, 1 : lx - 1]
                gsig[1 : ly - 1, 1 : lx - 1] += dca_acc * p["dca_dsig"][1 : ly - 1, 1 : lx - 1] + dcb_acc * p["dcb_dsig"][1 : ly - 1, 1 : lx - 1]

            lcurl = np.zeros_like(lez)
            lcurl[:, 1 : ly - 1, 1 : lx - 1] = cb[1 : ly - 1, 1 : lx - 1] * lez[:, 1 : ly - 1, 1 : lx - 1]
            lez[:, 1 : ly - 1, 1 : lx - 1] = ca[1 : ly - 1, 1 : lx - 1] * lez[:, 1 : ly - 1, 1 : lx - 1]

            lpe_x[:, 1 : ly - 1, 1 : lx - 1] += lcurl[:, 1 : ly - 1, 1 : lx - 1]
            lpe_y[:, 1 : ly - 1, 1 : lx - 1] -= lcurl[:, 1 : ly - 1, 1 : lx - 1]

            ldhy_dx = lcurl[:, 1 : ly - 1, 1 : lx - 1] + aex[None, 1 : lx - 1] * lpe_x[:, 1 : ly - 1, 1 : lx - 1]
            ldhx_dy = -lcurl[:, 1 : ly - 1, 1 : lx - 1] + aey[1 : ly - 1, None] * lpe_y[:, 1 : ly - 1, 1 : lx - 1]
            lpe_x[:, 1 : ly - 1, 1 : lx - 1] *= bex[None, 1 : lx - 1]
            lpe_y[:, 1 : ly - 1, 1 : lx - 1] *= bey[1 : ly - 1, None]

            lhy[:, 1 : ly - 1, 1 : lx - 1] += ldhy_dx / dx
            lhy[:, 1 : ly - 1, 0 : lx - 2] -= ldhy_dx / dx
            lhx[:, 1 : ly - 1, 1 : lx - 1] += ldhx_dy / dy
            lhx[:, 0 : ly - 2, 1 : lx - 1] -= ldhx_dy / dy

            # Adjoint of Hx, Hy update
            lph_y[:, : ly - 1, :lx] -= db * lhx[:, : ly - 1, :lx]
            ldez_dy = -db * lhx[:, : ly - 1, :lx] + ahy[: ly - 1, None] * lph_y[:, : ly - 1, :lx]
            lph_y[:, : ly - 1, :lx] *= bhy[: ly - 1, None]
            lez[:, 1:ly, :lx] += ldez_dy / dy
            lez[:, : ly - 1, :lx] -= ldez_dy / dy

            lph_x[:, :ly, : lx - 1] += db * lhy[:, :ly, : lx - 1]
            ldez_dx = db * lhy[:, :ly, : lx - 1] + ahx[None, : lx - 1] * lph_x[:, :ly, : lx - 1]
            lph_x[:, :ly, : lx - 1] *= bhx[None, : lx - 1]
            lez[:, :ly, 1:lx] += ldez_dx / dx
            lez[:, :ly, : lx - 1] -= ldez_dx / dx

            if t % p["receiver_stride"] == 0:
                _scatter(lez, p["rec"], gradient[:, t // p["receiver_stride"]])

        return MaxwellGradient(
            p["grid"].fold(geps),
            p["grid"].fold(gsig),
            gq,
        )


def maxwell2d_cpu(
    epsilon_r,
    sigma,
    grid_spacing,
    dt,
    source_amplitudes,
    source_locations,
    receiver_locations,
    pml_width=10,
    pml_freq=1e8,
    requires_grad=False,
    checkpoint_interval=None,
    receiver_stride=1,
    backend="cpu",
    device=0,
):
    p = prepare_maxwell2d(
        epsilon_r,
        sigma,
        grid_spacing,
        dt,
        source_locations,
        receiver_locations,
        source_amplitudes,
        pml_width,
        pml_freq,
        backend,
        device,
        receiver_stride,
    )
    nt = p["q"].shape[-1]
    shots = p["q"].shape[0]
    shape = (shots, *p["grid"].padded)
    plan = (
        plan_checkpoint(
            steps=nt,
            state_bytes=shots * int(np.prod(p["grid"].padded)) * p["ca"].dtype.itemsize,
            checkpoint_fields=7,
            history_fields=2,
            replay_fields=7,
            interval=checkpoint_interval,
        )
        if requires_grad
        else None
    )
    state = [np.zeros(shape, p["ca"].dtype) for _ in range(7)]
    out = np.empty((shots, (nt - 1) // receiver_stride + 1, p["rec"].shape[1]), p["ca"].dtype)
    hist_list = [] if requires_grad else None
    t0 = perf_counter()
    for t in range(nt):
        if t % receiver_stride == 0:
            out[:, t // receiver_stride] = np.take_along_axis(
                state[0].reshape(shots, -1), p["rec"], axis=1
            )
        state, saved = _step_fwd(p, state, t, requires_grad)
        if hist_list is not None:
            hist_list.append((t, saved))
    compute = perf_counter() - t0

    class _Hist:
        def reverse(self):
            return reversed(hist_list)
        def close(self):
            hist_list.clear()

    return MaxwellResult(
        out.transpose(0, 2, 1).copy(),
        p["grid"].crop(state[0]),
        np.arange(0, nt, receiver_stride) * float(dt),
        backend,
        requires_grad,
        compute,
        0,
        0,
        Maxwell2DContext(p, _Hist()) if requires_grad else None,
        plan,
    )
