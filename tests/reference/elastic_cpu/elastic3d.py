"""Pure-NumPy 3D 4th-order staggered-grid elastic FDTD reference with exact discrete adjoint."""

from dataclasses import dataclass

import numpy as np

from ascendwave.common.grid3d import Grid3D, survey

C1 = 9.0 / 8.0
C2 = -1.0 / 24.0


@dataclass
class ElasticGradient3DCPU:
    lamb: np.ndarray
    mu: np.ndarray
    buoyancy: np.ndarray
    source_amplitudes: np.ndarray


def _sponge_1d(n, lo, hi, dtype):
    d = np.ones(n, dtype=np.float64)
    if lo > 0:
        dist = np.arange(lo, 0, -1, dtype=np.float64) / lo
        d[:lo] = np.exp(-0.015 * (dist ** 2))
    if hi > 0:
        dist = np.arange(1, hi + 1, dtype=np.float64) / hi
        d[n - hi :] = np.exp(-0.015 * (dist ** 2))
    return d.astype(dtype)


def _dp_z(f, inv_dz):
    return (C1 * (f[:, 3:-1, 2:-2, 2:-2] - f[:, 2:-2, 2:-2, 2:-2]) + C2 * (f[:, 4:, 2:-2, 2:-2] - f[:, 1:-3, 2:-2, 2:-2])) * inv_dz


def _dm_z(f, inv_dz):
    return (C1 * (f[:, 2:-2, 2:-2, 2:-2] - f[:, 1:-3, 2:-2, 2:-2]) + C2 * (f[:, 3:-1, 2:-2, 2:-2] - f[:, :-4, 2:-2, 2:-2])) * inv_dz


def _dp_y(f, inv_dy):
    return (C1 * (f[:, 2:-2, 3:-1, 2:-2] - f[:, 2:-2, 2:-2, 2:-2]) + C2 * (f[:, 2:-2, 4:, 2:-2] - f[:, 2:-2, 1:-3, 2:-2])) * inv_dy


def _dm_y(f, inv_dy):
    return (C1 * (f[:, 2:-2, 2:-2, 2:-2] - f[:, 2:-2, 1:-3, 2:-2]) + C2 * (f[:, 2:-2, 3:-1, 2:-2] - f[:, 2:-2, :-4, 2:-2])) * inv_dy


def _dp_x(f, inv_dx):
    return (C1 * (f[:, 2:-2, 2:-2, 3:-1] - f[:, 2:-2, 2:-2, 2:-2]) + C2 * (f[:, 2:-2, 2:-2, 4:] - f[:, 2:-2, 2:-2, 1:-3])) * inv_dx


def _dm_x(f, inv_dx):
    return (C1 * (f[:, 2:-2, 2:-2, 2:-2] - f[:, 2:-2, 2:-2, 1:-3]) + C2 * (f[:, 2:-2, 2:-2, 3:-1] - f[:, 2:-2, 2:-2, :-4])) * inv_dx


def _adj_dp_z(a, tgt, inv_dz):
    s = a * inv_dz
    tgt[:, 3:-1, 2:-2, 2:-2] += C1 * s
    tgt[:, 2:-2, 2:-2, 2:-2] -= C1 * s
    tgt[:, 4:, 2:-2, 2:-2] += C2 * s
    tgt[:, 1:-3, 2:-2, 2:-2] -= C2 * s


def _adj_dm_z(a, tgt, inv_dz):
    s = a * inv_dz
    tgt[:, 2:-2, 2:-2, 2:-2] += C1 * s
    tgt[:, 1:-3, 2:-2, 2:-2] -= C1 * s
    tgt[:, 3:-1, 2:-2, 2:-2] += C2 * s
    tgt[:, :-4, 2:-2, 2:-2] -= C2 * s


def _adj_dp_y(a, tgt, inv_dy):
    s = a * inv_dy
    tgt[:, 2:-2, 3:-1, 2:-2] += C1 * s
    tgt[:, 2:-2, 2:-2, 2:-2] -= C1 * s
    tgt[:, 2:-2, 4:, 2:-2] += C2 * s
    tgt[:, 2:-2, 1:-3, 2:-2] -= C2 * s


def _adj_dm_y(a, tgt, inv_dy):
    s = a * inv_dy
    tgt[:, 2:-2, 2:-2, 2:-2] += C1 * s
    tgt[:, 2:-2, 1:-3, 2:-2] -= C1 * s
    tgt[:, 2:-2, 3:-1, 2:-2] += C2 * s
    tgt[:, 2:-2, :-4, 2:-2] -= C2 * s


def _adj_dp_x(a, tgt, inv_dx):
    s = a * inv_dx
    tgt[:, 2:-2, 2:-2, 3:-1] += C1 * s
    tgt[:, 2:-2, 2:-2, 2:-2] -= C1 * s
    tgt[:, 2:-2, 2:-2, 4:] += C2 * s
    tgt[:, 2:-2, 2:-2, 1:-3] -= C2 * s


def _adj_dm_x(a, tgt, inv_dx):
    s = a * inv_dx
    tgt[:, 2:-2, 2:-2, 2:-2] += C1 * s
    tgt[:, 2:-2, 2:-2, 1:-3] -= C1 * s
    tgt[:, 2:-2, 2:-2, 3:-1] += C2 * s
    tgt[:, 2:-2, 2:-2, :-4] -= C2 * s


class ElasticResult3DCPU:
    def __init__(self, receivers, vz_final, time, ctx):
        self.receivers = receivers
        self.vz_final = vz_final
        self.time = time
        self._ctx = ctx

    def backward(self, grad_rec):
        return self._ctx.backward(np.asarray(grad_rec, dtype=self._ctx.dtype))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._ctx = None


class _Elastic3DCPUContext:
    def __init__(self, grid, lamb_p, mu_p, b_p, dt, dz, dy, dx, damp_z, damp_y, damp_x,
                 src_flat, rec_flat, q, receiver_stride, sample_steps, ckpt_interval, dtype):
        self.grid = grid
        self.lamb_p = lamb_p
        self.mu_p = mu_p
        self.b_p = b_p
        self.l2m_p = (lamb_p + 2.0 * mu_p).astype(dtype)

        self.bz = np.zeros_like(b_p)
        self.bz[:-1, :, :] = 0.5 * (b_p[:-1, :, :] + b_p[1:, :, :])
        self.bz[-1, :, :] = b_p[-1, :, :]

        self.by = np.zeros_like(b_p)
        self.by[:, :-1, :] = 0.5 * (b_p[:, :-1, :] + b_p[:, 1:, :])
        self.by[:, -1, :] = b_p[:, -1, :]

        self.bx = np.zeros_like(b_p)
        self.bx[:, :, :-1] = 0.5 * (b_p[:, :, :-1] + b_p[:, :, 1:])
        self.bx[:, :, -1] = b_p[:, :, -1]

        self.mu_zy = np.zeros_like(mu_p)
        self.mu_zy[:-1, :-1, :] = 0.25 * (mu_p[:-1, :-1, :] + mu_p[1:, :-1, :] + mu_p[:-1, 1:, :] + mu_p[1:, 1:, :])
        self.mu_zy[-1, :, :] = mu_p[-1, :, :]
        self.mu_zy[:, -1, :] = mu_p[:, -1, :]

        self.mu_zx = np.zeros_like(mu_p)
        self.mu_zx[:-1, :, :-1] = 0.25 * (mu_p[:-1, :, :-1] + mu_p[1:, :, :-1] + mu_p[:-1, :, 1:] + mu_p[1:, :, 1:])
        self.mu_zx[-1, :, :] = mu_p[-1, :, :]
        self.mu_zx[:, :, -1] = mu_p[:, :, -1]

        self.mu_yx = np.zeros_like(mu_p)
        self.mu_yx[:, :-1, :-1] = 0.25 * (mu_p[:, :-1, :-1] + mu_p[:, 1:, :-1] + mu_p[:, :-1, 1:] + mu_p[:, 1:, 1:])
        self.mu_yx[:, -1, :] = mu_p[:, -1, :]
        self.mu_yx[:, :, -1] = mu_p[:, :, -1]

        self.damp = (damp_z[:, None, None] * damp_y[None, :, None] * damp_x[None, None, :]).astype(dtype)
        self.dt = dtype(dt)
        self.inv_dz = dtype(1.0 / dz)
        self.inv_dy = dtype(1.0 / dy)
        self.inv_dx = dtype(1.0 / dx)
        self.src_flat = src_flat
        self.rec_flat = rec_flat
        self.q = q
        self.shots, self.ns, self.nt = q.shape
        self.nr = rec_flat.shape[1]
        self.receiver_stride = receiver_stride
        self.sample_steps = sample_steps
        self.ckpt_interval = ckpt_interval
        self.dtype = dtype
        self.checkpoints = {}
        self.history = {}

    def _zero_state(self):
        lz, ly, lx = self.grid.logical
        return [np.zeros((self.shots, lz, ly, lx), dtype=self.dtype) for _ in range(9)]  # vz, vy, vx, szz, syy, sxx, szy, szx, syx

    def _step_fwd(self, state, t, save_hist=False):
        vz, vy, vx, szz, syy, sxx, szy, szx, syx = state
        dt = self.dt
        sl = (slice(None), slice(2, -2), slice(2, -2), slice(2, -2))
        msl = (None, slice(2, -2), slice(2, -2), slice(2, -2))
        dmp = self.damp[msl]

        # 1) Velocity update
        fz = _dp_z(szz, self.inv_dz) + _dm_y(szy, self.inv_dy) + _dm_x(szx, self.inv_dx)
        fy = _dm_z(szy, self.inv_dz) + _dp_y(syy, self.inv_dy) + _dm_x(syx, self.inv_dx)
        fx = _dm_z(szx, self.inv_dz) + _dm_y(syx, self.inv_dy) + _dp_x(sxx, self.inv_dx)
        vz[sl] = dmp * (vz[sl] + dt * self.bz[msl] * fz)
        vy[sl] = dmp * (vy[sl] + dt * self.by[msl] * fy)
        vx[sl] = dmp * (vx[sl] + dt * self.bx[msl] * fx)

        # 2) Source injection into vz
        vz_flat = vz.reshape(self.shots, -1)
        bz_flat = self.bz.reshape(-1)
        for s in range(self.shots):
            for i in range(self.ns):
                pos = int(self.src_flat[s, i])
                vz_flat[s, pos] += dt * bz_flat[pos] * self.q[s, i, t]

        # 3) Stress update
        ezz = _dm_z(vz, self.inv_dz)
        eyy = _dm_y(vy, self.inv_dy)
        exx = _dm_x(vx, self.inv_dx)
        div = ezz + eyy + exx
        lam = self.lamb_p[msl]
        mu2 = 2.0 * self.mu_p[msl]
        szz[sl] = dmp * (szz[sl] + dt * (lam * div + mu2 * ezz))
        syy[sl] = dmp * (syy[sl] + dt * (lam * div + mu2 * eyy))
        sxx[sl] = dmp * (sxx[sl] + dt * (lam * div + mu2 * exx))

        ezy = _dp_z(vy, self.inv_dz) + _dp_y(vz, self.inv_dy)
        ezx = _dp_z(vx, self.inv_dz) + _dp_x(vz, self.inv_dx)
        eyx = _dp_y(vx, self.inv_dy) + _dp_x(vy, self.inv_dx)
        szy[sl] = dmp * (szy[sl] + dt * self.mu_zy[msl] * ezy)
        szx[sl] = dmp * (szx[sl] + dt * self.mu_zx[msl] * ezx)
        syx[sl] = dmp * (syx[sl] + dt * self.mu_yx[msl] * eyx)

        if save_hist:
            return (fz.copy(), fy.copy(), fx.copy(), ezz.copy(), eyy.copy(), exx.copy(), ezy.copy(), ezx.copy(), eyx.copy())
        return None

    def run_forward(self, requires_grad):
        state = self._zero_state()
        out = np.zeros((self.shots, self.nr, self.sample_steps), dtype=self.dtype)
        interval = self.ckpt_interval if requires_grad else 0
        for t in range(self.nt):
            if t % self.receiver_stride == 0:
                rec_t = t // self.receiver_stride
                vz_flat = state[0].reshape(self.shots, -1)
                for s in range(self.shots):
                    out[s, :, rec_t] = vz_flat[s, self.rec_flat[s]]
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
        interval = self.ckpt_interval
        base = (t // interval) * interval
        state = [a.copy() for a in self.checkpoints[base]]
        end = min(base + interval, self.nt)
        for rt in range(base, end):
            self.history[rt] = self._step_fwd(state, rt, save_hist=True)
        return self.history.pop(t)

    def backward(self, grad_rec):
        lz, ly, lx = self.grid.logical
        lvz, lvy, lvx, lszz, lsyy, lsxx, lszy, lszx, lsyx = [
            np.zeros((self.shots, lz, ly, lx), dtype=self.dtype) for _ in range(9)
        ]

        g_lamb = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_mu = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_muzy = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_muzx = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_muyx = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_bz = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_by = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_bx = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_q = np.zeros_like(self.q)

        dt = self.dt
        sl = (slice(None), slice(2, -2), slice(2, -2), slice(2, -2))
        isl = (slice(2, -2), slice(2, -2), slice(2, -2))
        msl = (None, slice(2, -2), slice(2, -2), slice(2, -2))
        dmp = self.damp[msl]

        for t in range(self.nt - 1, -1, -1):
            fz, fy, fx, ezz, eyy, exx, ezy, ezx, eyx = self._ensure_hist(t)

            # 1) Adjoint of stress update (account for outer damp factor!)
            lszz[sl] *= dmp
            lsyy[sl] *= dmp
            lsxx[sl] *= dmp
            lszy[sl] *= dmp
            lszx[sl] *= dmp
            lsyx[sl] *= dmp

            div = ezz + eyy + exx
            lsum = lszz[sl] + lsyy[sl] + lsxx[sl]
            g_lamb[isl] += dt * np.sum(lsum * div, axis=0)
            g_mu[isl] += 2.0 * dt * np.sum(lszz[sl] * ezz + lsyy[sl] * eyy + lsxx[sl] * exx, axis=0)
            g_muzy[isl] += dt * np.sum(lszy[sl] * ezy, axis=0)
            g_muzx[isl] += dt * np.sum(lszx[sl] * ezx, axis=0)
            g_muyx[isl] += dt * np.sum(lsyx[sl] * eyx, axis=0)

            lam = self.lamb_p[msl]
            mu2 = 2.0 * self.mu_p[msl]
            l_ezz = dt * (lam * lsum + mu2 * lszz[sl])
            l_eyy = dt * (lam * lsum + mu2 * lsyy[sl])
            l_exx = dt * (lam * lsum + mu2 * lsxx[sl])
            l_ezy = dt * self.mu_zy[msl] * lszy[sl]
            l_ezx = dt * self.mu_zx[msl] * lszx[sl]
            l_eyx = dt * self.mu_yx[msl] * lsyx[sl]

            _adj_dm_z(l_ezz, lvz, self.inv_dz)
            _adj_dm_y(l_eyy, lvy, self.inv_dy)
            _adj_dm_x(l_exx, lvx, self.inv_dx)
            _adj_dp_z(l_ezy, lvy, self.inv_dz)
            _adj_dp_y(l_ezy, lvz, self.inv_dy)
            _adj_dp_z(l_ezx, lvx, self.inv_dz)
            _adj_dp_x(l_ezx, lvz, self.inv_dx)
            _adj_dp_y(l_eyx, lvx, self.inv_dy)
            _adj_dp_x(l_eyx, lvy, self.inv_dx)

            # 2) Adjoint of source injection
            lvz_flat = lvz.reshape(self.shots, -1)
            bz_flat = self.bz.reshape(-1)
            g_bz_flat = g_bz.reshape(-1)
            for s in range(self.shots):
                for i in range(self.ns):
                    pos = int(self.src_flat[s, i])
                    lv = lvz_flat[s, pos]
                    g_q[s, i, t] = dt * bz_flat[pos] * lv
                    g_bz_flat[pos] += dt * self.q[s, i, t] * lv

            # 3) Adjoint of velocity update (account for outer damp factor!)
            lvz[sl] *= dmp
            lvy[sl] *= dmp
            lvx[sl] *= dmp

            g_bz[isl] += dt * np.sum(lvz[sl] * fz, axis=0)
            g_by[isl] += dt * np.sum(lvy[sl] * fy, axis=0)
            g_bx[isl] += dt * np.sum(lvx[sl] * fx, axis=0)

            l_fz = dt * self.bz[msl] * lvz[sl]
            l_fy = dt * self.by[msl] * lvy[sl]
            l_fx = dt * self.bx[msl] * lvx[sl]

            _adj_dp_z(l_fz, lszz, self.inv_dz)
            _adj_dm_y(l_fz, lszy, self.inv_dy)
            _adj_dm_x(l_fz, lszx, self.inv_dx)

            _adj_dm_z(l_fy, lszy, self.inv_dz)
            _adj_dp_y(l_fy, lsyy, self.inv_dy)
            _adj_dm_x(l_fy, lsyx, self.inv_dx)

            _adj_dm_z(l_fx, lszx, self.inv_dz)
            _adj_dm_y(l_fx, lsyx, self.inv_dy)
            _adj_dp_x(l_fx, lsxx, self.inv_dx)

            # 4) Adjoint of receiver recording
            if t % self.receiver_stride == 0:
                rec_t = t // self.receiver_stride
                for s in range(self.shots):
                    np.add.at(lvz_flat[s], self.rec_flat[s], grad_rec[s, :, rec_t])

        # Fold staggered material averages back to cell-centered mu & buoyancy
        g_b = np.zeros((lz, ly, lx), dtype=self.dtype)
        g_b[:-1, :, :] += 0.5 * g_bz[:-1, :, :]
        g_b[1:, :, :] += 0.5 * g_bz[:-1, :, :]
        g_b[-1, :, :] += g_bz[-1, :, :]

        g_b[:, :-1, :] += 0.5 * g_by[:, :-1, :]
        g_b[:, 1:, :] += 0.5 * g_by[:, :-1, :]
        g_b[:, -1, :] += g_by[:, -1, :]

        g_b[:, :, :-1] += 0.5 * g_bx[:, :, :-1]
        g_b[:, :, 1:] += 0.5 * g_bx[:, :, :-1]
        g_b[:, :, -1] += g_bx[:, :, -1]

        g_mu[:-1, :-1, :] += 0.25 * g_muzy[:-1, :-1, :]
        g_mu[1:, :-1, :] += 0.25 * g_muzy[:-1, :-1, :]
        g_mu[:-1, 1:, :] += 0.25 * g_muzy[:-1, :-1, :]
        g_mu[1:, 1:, :] += 0.25 * g_muzy[:-1, :-1, :]
        g_mu[-1, :, :] += g_muzy[-1, :, :]
        g_mu[:, -1, :] += g_muzy[:, -1, :]

        g_mu[:-1, :, :-1] += 0.25 * g_muzx[:-1, :, :-1]
        g_mu[1:, :, :-1] += 0.25 * g_muzx[:-1, :, :-1]
        g_mu[:-1, :, 1:] += 0.25 * g_muzx[:-1, :, :-1]
        g_mu[1:, :, 1:] += 0.25 * g_muzx[:-1, :, :-1]
        g_mu[-1, :, :] += g_muzx[-1, :, :]
        g_mu[:, :, -1] += g_muzx[:, :, -1]

        g_mu[:, :-1, :-1] += 0.25 * g_muyx[:, :-1, :-1]
        g_mu[:, 1:, :-1] += 0.25 * g_muyx[:, :-1, :-1]
        g_mu[:, :-1, 1:] += 0.25 * g_muyx[:, :-1, :-1]
        g_mu[:, 1:, 1:] += 0.25 * g_muyx[:, :-1, :-1]
        g_mu[:, -1, :] += g_muyx[:, -1, :]
        g_mu[:, :, -1] += g_muyx[:, :, -1]

        return ElasticGradient3DCPU(
            lamb=self.grid.fold(g_lamb),
            mu=self.grid.fold(g_mu),
            buoyancy=self.grid.fold(g_b),
            source_amplitudes=g_q,
        )


def elastic3d_cpu(
    lamb,
    mu,
    buoyancy,
    grid_spacing,
    dt,
    source_amplitudes=None,
    source_locations=None,
    receiver_locations=None,
    pml_width=6,
    receiver_stride=1,
    requires_grad=False,
    checkpoint_interval=0,
    dtype=np.float32,
):
    lamb = np.asarray(lamb, dtype=dtype)
    mu = np.asarray(mu, dtype=dtype)
    buoyancy = np.asarray(buoyancy, dtype=dtype)
    dz, dy, dx = (grid_spacing,) * 3 if np.ndim(grid_spacing) == 0 else tuple(float(x) for x in grid_spacing)
    widths = (int(pml_width),) * 6 if isinstance(pml_width, (int, np.integer)) else tuple(int(x) for x in pml_width)
    grid = Grid3D(lamb.shape, widths, 2, alignment=1)
    lamb_p = grid.extend(lamb).astype(dtype)
    mu_p = grid.extend(mu).astype(dtype)
    b_p = grid.extend(buoyancy).astype(dtype)
    lz, ly, lx = grid.logical

    damp_z = _sponge_1d(lz, widths[0], widths[1], dtype)
    damp_y = _sponge_1d(ly, widths[2], widths[3], dtype)
    damp_x = _sponge_1d(lx, widths[4], widths[5], dtype)

    src_flat, rec_flat, q = survey(grid, source_locations, receiver_locations, source_amplitudes, dtype)
    src_flat = src_flat.astype(np.int32)
    rec_flat = rec_flat.astype(np.int32)
    q = q.astype(dtype)
    nt = q.shape[2]
    sample_steps = (nt + receiver_stride - 1) // receiver_stride

    ctx = _Elastic3DCPUContext(
        grid, lamb_p, mu_p, b_p, dt, dz, dy, dx, damp_z, damp_y, damp_x,
        src_flat, rec_flat, q, receiver_stride, sample_steps, int(checkpoint_interval or 0), dtype,
    )
    out, vz_final = ctx.run_forward(requires_grad)
    time_axis = np.arange(sample_steps, dtype=dtype) * dtype(dt * receiver_stride)
    return ElasticResult3DCPU(out, grid.crop(vz_final), time_axis, ctx if requires_grad else None)
