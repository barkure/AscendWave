"""Pure-NumPy 2D 4th-order staggered-grid elastic FDTD reference with exact discrete adjoint."""

from dataclasses import dataclass

import numpy as np

from ascendwave.common.grid2d import Grid2D, survey

C1 = 9.0 / 8.0
C2 = -1.0 / 24.0


@dataclass
class ElasticGradientCPU:
    lamb: np.ndarray
    mu: np.ndarray
    buoyancy: np.ndarray
    source_amplitudes: np.ndarray


def _cpml_1d(n, lo, hi, d, dt, vp_max, f0, dtype):
    b = np.ones(n, dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)
    if lo <= 0 and hi <= 0:
        return b.astype(dtype), a.astype(dtype)
    m = 3.0
    r_coeff = 1e-6
    d_max = -(m + 1.0) * vp_max * np.log(r_coeff) / (2.0 * max(lo, hi, 1) * d)
    alpha_max = np.pi * f0
    if lo > 0:
        dist = np.arange(lo, 0, -1, dtype=np.float64) / lo
        sigma = d_max * (dist ** m)
        alpha = alpha_max * (1.0 - dist)
        b[:lo] = np.exp(-(sigma + alpha) * dt)
        denom = sigma + alpha
        a[:lo] = np.where(denom > 0, sigma / denom * (b[:lo] - 1.0), 0.0)
    if hi > 0:
        dist = np.arange(1, hi + 1, dtype=np.float64) / hi
        sigma = d_max * (dist ** m)
        alpha = alpha_max * (1.0 - dist)
        b[n - hi :] = np.exp(-(sigma + alpha) * dt)
        denom = sigma + alpha
        a[n - hi :] = np.where(denom > 0, sigma / denom * (b[n - hi :] - 1.0), 0.0)
    return b.astype(dtype), a.astype(dtype)


def _dp_y(f, inv_dy):
    return (C1 * (f[:, 3:-1, 2:-2] - f[:, 2:-2, 2:-2]) + C2 * (f[:, 4:, 2:-2] - f[:, 1:-3, 2:-2])) * inv_dy


def _dm_y(f, inv_dy):
    return (C1 * (f[:, 2:-2, 2:-2] - f[:, 1:-3, 2:-2]) + C2 * (f[:, 3:-1, 2:-2] - f[:, :-4, 2:-2])) * inv_dy


def _dp_x(f, inv_dx):
    return (C1 * (f[:, 2:-2, 3:-1] - f[:, 2:-2, 2:-2]) + C2 * (f[:, 2:-2, 4:] - f[:, 2:-2, 1:-3])) * inv_dx


def _dm_x(f, inv_dx):
    return (C1 * (f[:, 2:-2, 2:-2] - f[:, 2:-2, 1:-3]) + C2 * (f[:, 2:-2, 3:-1] - f[:, 2:-2, :-4])) * inv_dx


def _adj_dp_y(adj_out, target, inv_dy):
    s = adj_out * inv_dy
    target[:, 3:-1, 2:-2] += C1 * s
    target[:, 2:-2, 2:-2] -= C1 * s
    target[:, 4:, 2:-2] += C2 * s
    target[:, 1:-3, 2:-2] -= C2 * s


def _adj_dm_y(adj_out, target, inv_dy):
    s = adj_out * inv_dy
    target[:, 2:-2, 2:-2] += C1 * s
    target[:, 1:-3, 2:-2] -= C1 * s
    target[:, 3:-1, 2:-2] += C2 * s
    target[:, :-4, 2:-2] -= C2 * s


def _adj_dp_x(adj_out, target, inv_dx):
    s = adj_out * inv_dx
    target[:, 2:-2, 3:-1] += C1 * s
    target[:, 2:-2, 2:-2] -= C1 * s
    target[:, 2:-2, 4:] += C2 * s
    target[:, 2:-2, 1:-3] -= C2 * s


def _adj_dm_x(adj_out, target, inv_dx):
    s = adj_out * inv_dx
    target[:, 2:-2, 2:-2] += C1 * s
    target[:, 2:-2, 1:-3] -= C1 * s
    target[:, 2:-2, 3:-1] += C2 * s
    target[:, 2:-2, :-4] -= C2 * s


class ElasticResultCPU:
    def __init__(self, receivers, vy_final, time, ctx):
        self.receivers = receivers
        self.vy_final = vy_final
        self.time = time
        self._ctx = ctx

    def backward(self, grad_rec):
        return self._ctx.backward(np.asarray(grad_rec, dtype=self._ctx.dtype))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._ctx = None


class _Elastic2DCPUContext:
    def __init__(self, grid, lamb_p, mu_p, b_p, dt, dy, dx, by_cpml, ay_cpml, bx_cpml, ax_cpml,
                 src_flat, rec_flat, q, receiver_stride, sample_steps, ckpt_plan, dtype):
        self.grid = grid
        self.lamb_p = lamb_p
        self.mu_p = mu_p
        self.b_p = b_p
        self.l2m_p = (lamb_p + 2.0 * mu_p).astype(dtype)
        # Staggered material averages
        ly, lx = grid.logical
        self.by = np.zeros_like(b_p)
        self.by[:-1, :] = 0.5 * (b_p[:-1, :] + b_p[1:, :])
        self.by[-1, :] = b_p[-1, :]
        self.bx = np.zeros_like(b_p)
        self.bx[:, :-1] = 0.5 * (b_p[:, :-1] + b_p[:, 1:])
        self.bx[:, -1] = b_p[:, -1]
        self.mu_xy = np.zeros_like(mu_p)
        self.mu_xy[:-1, :-1] = 0.25 * (mu_p[:-1, :-1] + mu_p[1:, :-1] + mu_p[:-1, 1:] + mu_p[1:, 1:])
        self.mu_xy[-1, :] = mu_p[-1, :]
        self.mu_xy[:, -1] = mu_p[:, -1]

        self.dt = dtype(dt)
        self.inv_dy = dtype(1.0 / dy)
        self.inv_dx = dtype(1.0 / dx)
        self.by_c = by_cpml
        self.ay_c = ay_cpml
        self.bx_c = bx_cpml
        self.ax_c = ax_cpml
        self.src_flat = src_flat
        self.rec_flat = rec_flat
        self.q = q
        self.shots = q.shape[0]
        self.ns = q.shape[1]
        self.nt = q.shape[2]
        self.nr = rec_flat.shape[1]
        self.receiver_stride = receiver_stride
        self.sample_steps = sample_steps
        self.ckpt_plan = ckpt_plan
        self.dtype = dtype
        self.checkpoints = {}
        self.history = {}

    def _zero_state(self):
        ly, lx = self.grid.logical
        return [np.zeros((self.shots, ly, lx), dtype=self.dtype) for _ in range(13)]  # vy, vx, syy, sxx, sxy, 8 psi

    def _step_fwd(self, state, t, save_hist=False):
        vy, vx, syy, sxx, sxy, p_syy_y, p_sxy_x, p_sxy_y, p_sxx_x, p_vy_y, p_vx_x, p_vx_y, p_vy_x = state
        dt = self.dt
        iy = slice(2, -2)
        ix = slice(2, -2)
        by_c = self.by_c[None, iy, None]
        ay_c = self.ay_c[None, iy, None]
        bx_c = self.bx_c[None, None, ix]
        ax_c = self.ax_c[None, None, ix]

        # 1) Velocity update
        dsyy_dy = _dp_y(syy, self.inv_dy)
        dsxy_dx = _dm_x(sxy, self.inv_dx)
        p_syy_y[:, iy, ix] = by_c * p_syy_y[:, iy, ix] + ay_c * dsyy_dy
        p_sxy_x[:, iy, ix] = bx_c * p_sxy_x[:, iy, ix] + ax_c * dsxy_dx
        fy_term = (dsyy_dy + p_syy_y[:, iy, ix]) + (dsxy_dx + p_sxy_x[:, iy, ix])
        vy[:, iy, ix] += dt * self.by[None, iy, ix] * fy_term

        dsxy_dy = _dm_y(sxy, self.inv_dy)
        dsxx_dx = _dp_x(sxx, self.inv_dx)
        p_sxy_y[:, iy, ix] = by_c * p_sxy_y[:, iy, ix] + ay_c * dsxy_dy
        p_sxx_x[:, iy, ix] = bx_c * p_sxx_x[:, iy, ix] + ax_c * dsxx_dx
        fx_term = (dsxy_dy + p_sxy_y[:, iy, ix]) + (dsxx_dx + p_sxx_x[:, iy, ix])
        vx[:, iy, ix] += dt * self.bx[None, iy, ix] * fx_term

        # 2) Source injection into vy
        vy_flat = vy.reshape(self.shots, -1)
        by_flat = self.by.reshape(-1)
        for s in range(self.shots):
            for i in range(self.ns):
                pos = int(self.src_flat[s, i])
                vy_flat[s, pos] += dt * by_flat[pos] * self.q[s, i, t]

        # 3) Stress update
        dvy_dy = _dm_y(vy, self.inv_dy)
        dvx_dx = _dm_x(vx, self.inv_dx)
        p_vy_y[:, iy, ix] = by_c * p_vy_y[:, iy, ix] + ay_c * dvy_dy
        p_vx_x[:, iy, ix] = bx_c * p_vx_x[:, iy, ix] + ax_c * dvx_dx
        eyy = dvy_dy + p_vy_y[:, iy, ix]
        exx = dvx_dx + p_vx_x[:, iy, ix]
        syy[:, iy, ix] += dt * (self.l2m_p[None, iy, ix] * eyy + self.lamb_p[None, iy, ix] * exx)
        sxx[:, iy, ix] += dt * (self.lamb_p[None, iy, ix] * eyy + self.l2m_p[None, iy, ix] * exx)

        dvx_dy = _dp_y(vx, self.inv_dy)
        dvy_dx = _dp_x(vy, self.inv_dx)
        p_vx_y[:, iy, ix] = by_c * p_vx_y[:, iy, ix] + ay_c * dvx_dy
        p_vy_x[:, iy, ix] = bx_c * p_vy_x[:, iy, ix] + ax_c * dvy_dx
        exy = (dvx_dy + p_vx_y[:, iy, ix]) + (dvy_dx + p_vy_x[:, iy, ix])
        sxy[:, iy, ix] += dt * self.mu_xy[None, iy, ix] * exy

        if save_hist:
            return (fy_term.copy(), fx_term.copy(), eyy.copy(), exx.copy(), exy.copy())
        return None

    def run_forward(self, requires_grad):
        state = self._zero_state()
        out = np.zeros((self.shots, self.nr, self.sample_steps), dtype=self.dtype)
        interval = self.ckpt_plan if requires_grad else 0

        for t in range(self.nt):
            if t % self.receiver_stride == 0:
                rec_t = t // self.receiver_stride
                vy_flat = state[0].reshape(self.shots, -1)
                for s in range(self.shots):
                    out[s, :, rec_t] = vy_flat[s, self.rec_flat[s]]
            if requires_grad:
                if interval == 0:
                    self.history[t] = self._step_fwd(state, t, save_hist=True)
                else:
                    if t % interval == 0:
                        self.checkpoints[t] = [a.copy() for a in state]
                    self._step_fwd(state, t, save_hist=False)
            else:
                self._step_fwd(state, t, save_hist=False)
        return out, state[0].copy()

    def _ensure_hist(self, t):
        if t in self.history:
            return self.history.pop(t)
        interval = self.ckpt_plan
        base = (t // interval) * interval
        state = [a.copy() for a in self.checkpoints[base]]
        end = min(base + interval, self.nt)
        for rt in range(base, end):
            self.history[rt] = self._step_fwd(state, rt, save_hist=True)
        return self.history.pop(t)

    def backward(self, grad_rec):
        ly, lx = self.grid.logical
        def z():
            return np.zeros((self.shots, ly, lx), dtype=self.dtype)
        l_vy, l_vx, l_syy, l_sxx, l_sxy = z(), z(), z(), z(), z()
        lp_syy_y, lp_sxy_x, lp_sxy_y, lp_sxx_x = z(), z(), z(), z()
        lp_vy_y, lp_vx_x, lp_vx_y, lp_vy_x = z(), z(), z(), z()

        g_lamb = np.zeros((ly, lx), dtype=self.dtype)
        g_mu = np.zeros((ly, lx), dtype=self.dtype)
        g_by = np.zeros((ly, lx), dtype=self.dtype)
        g_bx = np.zeros((ly, lx), dtype=self.dtype)
        g_muxy = np.zeros((ly, lx), dtype=self.dtype)
        g_q = np.zeros_like(self.q)

        dt = self.dt
        iy = slice(2, -2)
        ix = slice(2, -2)
        by_c = self.by_c[None, iy, None]
        ay_c = self.ay_c[None, iy, None]
        bx_c = self.bx_c[None, None, ix]
        ax_c = self.ax_c[None, None, ix]

        for t in range(self.nt - 1, -1, -1):
            fy_term, fx_term, eyy, exx, exy = self._ensure_hist(t)

            # 1) Adjoint of stress update
            # sxy += dt * mu_xy * exy
            g_muxy[iy, ix] += dt * np.sum(l_sxy[:, iy, ix] * exy, axis=0)
            l_exy = dt * self.mu_xy[None, iy, ix] * l_sxy[:, iy, ix]
            lp_vx_y_t = lp_vx_y[:, iy, ix] + l_exy
            lp_vy_x_t = lp_vy_x[:, iy, ix] + l_exy
            l_dvx_dy = l_exy + ay_c * lp_vx_y_t
            l_dvy_dx = l_exy + ax_c * lp_vy_x_t
            lp_vx_y[:, iy, ix] = by_c * lp_vx_y_t
            lp_vy_x[:, iy, ix] = bx_c * lp_vy_x_t
            _adj_dp_y(l_dvx_dy, l_vx, self.inv_dy)
            _adj_dp_x(l_dvy_dx, l_vy, self.inv_dx)

            # syy += dt * (l2m * eyy + lamb * exx), sxx += dt * (lamb * eyy + l2m * exx)
            l_eyy_sum = np.sum(l_syy[:, iy, ix] * eyy, axis=0)
            l_exx_sum = np.sum(l_sxx[:, iy, ix] * exx, axis=0)
            g_lamb[iy, ix] += dt * (l_eyy_sum + l_exx_sum + np.sum(l_syy[:, iy, ix] * exx + l_sxx[:, iy, ix] * eyy, axis=0))
            g_mu[iy, ix] += 2.0 * dt * (l_eyy_sum + l_exx_sum)

            l_eyy = dt * (self.l2m_p[None, iy, ix] * l_syy[:, iy, ix] + self.lamb_p[None, iy, ix] * l_sxx[:, iy, ix])
            l_exx = dt * (self.lamb_p[None, iy, ix] * l_syy[:, iy, ix] + self.l2m_p[None, iy, ix] * l_sxx[:, iy, ix])
            lp_vy_y_t = lp_vy_y[:, iy, ix] + l_eyy
            lp_vx_x_t = lp_vx_x[:, iy, ix] + l_exx
            l_dvy_dy = l_eyy + ay_c * lp_vy_y_t
            l_dvx_dx = l_exx + ax_c * lp_vx_x_t
            lp_vy_y[:, iy, ix] = by_c * lp_vy_y_t
            lp_vx_x[:, iy, ix] = bx_c * lp_vx_x_t
            _adj_dm_y(l_dvy_dy, l_vy, self.inv_dy)
            _adj_dm_x(l_dvx_dx, l_vx, self.inv_dx)

            # 2) Adjoint of source injection
            l_vy_flat = l_vy.reshape(self.shots, -1)
            by_flat = self.by.reshape(-1)
            g_by_flat = g_by.reshape(-1)
            for s in range(self.shots):
                for i in range(self.ns):
                    pos = int(self.src_flat[s, i])
                    lv = l_vy_flat[s, pos]
                    g_q[s, i, t] = dt * by_flat[pos] * lv
                    g_by_flat[pos] += dt * self.q[s, i, t] * lv

            # 3) Adjoint of velocity update
            g_by[iy, ix] += dt * np.sum(l_vy[:, iy, ix] * fy_term, axis=0)
            g_bx[iy, ix] += dt * np.sum(l_vx[:, iy, ix] * fx_term, axis=0)

            l_fy = dt * self.by[None, iy, ix] * l_vy[:, iy, ix]
            lp_syy_y_t = lp_syy_y[:, iy, ix] + l_fy
            lp_sxy_x_t = lp_sxy_x[:, iy, ix] + l_fy
            l_dsyy_dy = l_fy + ay_c * lp_syy_y_t
            l_dsxy_dx = l_fy + ax_c * lp_sxy_x_t
            lp_syy_y[:, iy, ix] = by_c * lp_syy_y_t
            lp_sxy_x[:, iy, ix] = bx_c * lp_sxy_x_t
            _adj_dp_y(l_dsyy_dy, l_syy, self.inv_dy)
            _adj_dm_x(l_dsxy_dx, l_sxy, self.inv_dx)

            l_fx = dt * self.bx[None, iy, ix] * l_vx[:, iy, ix]
            lp_sxy_y_t = lp_sxy_y[:, iy, ix] + l_fx
            lp_sxx_x_t = lp_sxx_x[:, iy, ix] + l_fx
            l_dsxy_dy = l_fx + ay_c * lp_sxy_y_t
            l_dsxx_dx = l_fx + ax_c * lp_sxx_x_t
            lp_sxy_y[:, iy, ix] = by_c * lp_sxy_y_t
            lp_sxx_x[:, iy, ix] = bx_c * lp_sxx_x_t
            _adj_dm_y(l_dsxy_dy, l_sxy, self.inv_dy)
            _adj_dp_x(l_dsxx_dx, l_sxx, self.inv_dx)

            # 4) Adjoint of receiver recording
            if t % self.receiver_stride == 0:
                rec_t = t // self.receiver_stride
                for s in range(self.shots):
                    np.add.at(l_vy_flat[s], self.rec_flat[s], grad_rec[s, :, rec_t])

        # Propagate staggered material averages back to cell-centered mu and buoyancy
        g_b = np.zeros((ly, lx), dtype=self.dtype)
        g_b[:-1, :] += 0.5 * g_by[:-1, :]
        g_b[1:, :] += 0.5 * g_by[:-1, :]
        g_b[-1, :] += g_by[-1, :]
        g_b[:, :-1] += 0.5 * g_bx[:, :-1]
        g_b[:, 1:] += 0.5 * g_bx[:, :-1]
        g_b[:, -1] += g_bx[:, -1]

        g_mu[:-1, :-1] += 0.25 * g_muxy[:-1, :-1]
        g_mu[1:, :-1] += 0.25 * g_muxy[:-1, :-1]
        g_mu[:-1, 1:] += 0.25 * g_muxy[:-1, :-1]
        g_mu[1:, 1:] += 0.25 * g_muxy[:-1, :-1]
        g_mu[-1, :] += g_muxy[-1, :]
        g_mu[:, -1] += g_muxy[:, -1]

        return ElasticGradientCPU(
            lamb=self.grid.fold(g_lamb),
            mu=self.grid.fold(g_mu),
            buoyancy=self.grid.fold(g_b),
            source_amplitudes=g_q,
        )


def elastic2d_cpu(
    lamb,
    mu,
    buoyancy,
    grid_spacing,
    dt,
    source_amplitudes=None,
    source_locations=None,
    receiver_locations=None,
    pml_width=10,
    pml_freq=15.0,
    receiver_stride=1,
    requires_grad=False,
    checkpoint_interval=0,
    dtype=np.float32,
):
    lamb = np.asarray(lamb, dtype=dtype)
    mu = np.asarray(mu, dtype=dtype)
    buoyancy = np.asarray(buoyancy, dtype=dtype)
    dy, dx = (grid_spacing, grid_spacing) if np.ndim(grid_spacing) == 0 else tuple(float(x) for x in grid_spacing)
    widths = (int(pml_width),) * 4 if isinstance(pml_width, (int, np.integer)) else tuple(int(x) for x in pml_width)
    grid = Grid2D(lamb.shape, widths, 2, alignment=1)
    lamb_p = grid.extend(lamb).astype(dtype)
    mu_p = grid.extend(mu).astype(dtype)
    b_p = grid.extend(buoyancy).astype(dtype)
    ly, lx = grid.logical

    vp_max = float(np.sqrt(np.max((lamb + 2.0 * mu) * buoyancy)))
    by_c, ay_c = _cpml_1d(ly, widths[0], widths[1], dy, dt, vp_max, pml_freq, dtype)
    bx_c, ax_c = _cpml_1d(lx, widths[2], widths[3], dx, dt, vp_max, pml_freq, dtype)

    src_flat, rec_flat, q = survey(grid, source_locations, receiver_locations, source_amplitudes, dtype)
    src_flat = src_flat.astype(np.int32)
    rec_flat = rec_flat.astype(np.int32)
    q = q.astype(dtype)
    nt = q.shape[2]
    sample_steps = (nt + receiver_stride - 1) // receiver_stride
    ckpt_interval = int(checkpoint_interval or 0)

    ctx = _Elastic2DCPUContext(
        grid, lamb_p, mu_p, b_p, dt, dy, dx, by_c, ay_c, bx_c, ax_c,
        src_flat, rec_flat, q, receiver_stride, sample_steps, ckpt_interval, dtype,
    )
    out, vy_final = ctx.run_forward(requires_grad)
    time_axis = np.arange(sample_steps, dtype=dtype) * dtype(dt * receiver_stride)
    return ElasticResultCPU(out, grid.crop(vy_final), time_axis, ctx if requires_grad else None)
