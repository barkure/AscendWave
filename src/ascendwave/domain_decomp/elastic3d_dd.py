"""3D 4th-order staggered-grid elastic wave solver with Z-slab DD and exact adjoint."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..common.grid3d import Grid3D
from ..elastic.elastic3d import (
    _fold_staggered_elastic3d_gradients,
    _sponge_1d,
    _stagger_elastic3d_materials,
)
from ..local_comm import Communicator, LocalCommGroup
from .partition import (
    ZSlabLayout,
    exchange_z_halo_adjoint,
    exchange_z_halo_forward,
    partition_z_slabs,
)

C1 = 9.0 / 8.0
C2 = -1.0 / 24.0


@dataclass
class ElasticDDGradient:
    """Material and source gradients returned by ``elastic3d_domain_decomp``."""

    lamb: np.ndarray
    mu: np.ndarray
    buoyancy: np.ndarray
    source_amplitudes: np.ndarray


@dataclass
class ElasticDDResult:
    """Forward wavefield output and optional adjoint gradients for 3D elastic DD."""

    receivers: np.ndarray
    vz_final: np.ndarray
    gradients: ElasticDDGradient | None = None


def _dp_z(f, inv):
    return (
        C1 * (f[:, 3:-1, 2:-2, 2:-2] - f[:, 2:-2, 2:-2, 2:-2])
        + C2 * (f[:, 4:, 2:-2, 2:-2] - f[:, 1:-3, 2:-2, 2:-2])
    ) * inv


def _dm_z(f, inv):
    return (
        C1 * (f[:, 2:-2, 2:-2, 2:-2] - f[:, 1:-3, 2:-2, 2:-2])
        + C2 * (f[:, 3:-1, 2:-2, 2:-2] - f[:, :-4, 2:-2, 2:-2])
    ) * inv


def _dp_y(f, inv):
    return (
        C1 * (f[:, 2:-2, 3:-1, 2:-2] - f[:, 2:-2, 2:-2, 2:-2])
        + C2 * (f[:, 2:-2, 4:, 2:-2] - f[:, 2:-2, 1:-3, 2:-2])
    ) * inv


def _dm_y(f, inv):
    return (
        C1 * (f[:, 2:-2, 2:-2, 2:-2] - f[:, 2:-2, 1:-3, 2:-2])
        + C2 * (f[:, 2:-2, 3:-1, 2:-2] - f[:, 2:-2, :-4, 2:-2])
    ) * inv


def _dp_x(f, inv):
    return (
        C1 * (f[:, 2:-2, 2:-2, 3:-1] - f[:, 2:-2, 2:-2, 2:-2])
        + C2 * (f[:, 2:-2, 2:-2, 4:] - f[:, 2:-2, 2:-2, 1:-3])
    ) * inv


def _dm_x(f, inv):
    return (
        C1 * (f[:, 2:-2, 2:-2, 2:-2] - f[:, 2:-2, 2:-2, 1:-3])
        + C2 * (f[:, 2:-2, 2:-2, 3:-1] - f[:, 2:-2, 2:-2, :-4])
    ) * inv


def _adj_dp_z(a, tgt, inv):
    s = a * inv
    tgt[:, 3:-1, 2:-2, 2:-2] += C1 * s
    tgt[:, 2:-2, 2:-2, 2:-2] -= C1 * s
    tgt[:, 4:, 2:-2, 2:-2] += C2 * s
    tgt[:, 1:-3, 2:-2, 2:-2] -= C2 * s


def _adj_dm_z(a, tgt, inv):
    s = a * inv
    tgt[:, 2:-2, 2:-2, 2:-2] += C1 * s
    tgt[:, 1:-3, 2:-2, 2:-2] -= C1 * s
    tgt[:, 3:-1, 2:-2, 2:-2] += C2 * s
    tgt[:, :-4, 2:-2, 2:-2] -= C2 * s


def _adj_dp_y(a, tgt, inv):
    s = a * inv
    tgt[:, 2:-2, 3:-1, 2:-2] += C1 * s
    tgt[:, 2:-2, 2:-2, 2:-2] -= C1 * s
    tgt[:, 2:-2, 4:, 2:-2] += C2 * s
    tgt[:, 2:-2, 1:-3, 2:-2] -= C2 * s


def _adj_dm_y(a, tgt, inv):
    s = a * inv
    tgt[:, 2:-2, 2:-2, 2:-2] += C1 * s
    tgt[:, 2:-2, 1:-3, 2:-2] -= C1 * s
    tgt[:, 2:-2, 3:-1, 2:-2] += C2 * s
    tgt[:, 2:-2, :-4, 2:-2] -= C2 * s


def _adj_dp_x(a, tgt, inv):
    s = a * inv
    tgt[:, 2:-2, 2:-2, 3:-1] += C1 * s
    tgt[:, 2:-2, 2:-2, 2:-2] -= C1 * s
    tgt[:, 2:-2, 2:-2, 4:] += C2 * s
    tgt[:, 2:-2, 2:-2, 1:-3] -= C2 * s


def _adj_dm_x(a, tgt, inv):
    s = a * inv
    tgt[:, 2:-2, 2:-2, 2:-2] += C1 * s
    tgt[:, 2:-2, 2:-2, 1:-3] -= C1 * s
    tgt[:, 2:-2, 2:-2, 3:-1] += C2 * s
    tgt[:, 2:-2, 2:-2, :-4] -= C2 * s


def _run_dd_rank(
    layout: ZSlabLayout,
    comm: Communicator,
    lamb_full: np.ndarray,
    mu_full: np.ndarray,
    muzy_full: np.ndarray,
    muzx_full: np.ndarray,
    muyx_full: np.ndarray,
    bz_full: np.ndarray,
    by_full: np.ndarray,
    bx_full: np.ndarray,
    damp_full: np.ndarray,
    src_zyx: np.ndarray,
    rec_zyx: np.ndarray,
    q: np.ndarray,
    inv_dz: float,
    inv_dy: float,
    inv_dx: float,
    dt: float,
    grad_rec: np.ndarray | None,
    dtype,
):
    """Run Z-slab 3D elastic forward and optional exact adjoint on one rank."""
    shots, ns, nt = q.shape
    nr = rec_zyx.shape[1]
    lz_loc = layout.local_nz
    ly, lx = lamb_full.shape[1], lamb_full.shape[2]
    z0, z1 = layout.z_start, layout.z_end
    sl_a = slice(z0, z1)

    lamb = lamb_full[sl_a, 2:-2, 2:-2][None]
    mu = mu_full[sl_a, 2:-2, 2:-2][None]
    muzy = muzy_full[sl_a, 2:-2, 2:-2][None]
    muzx = muzx_full[sl_a, 2:-2, 2:-2][None]
    muyx = muyx_full[sl_a, 2:-2, 2:-2][None]
    bz = bz_full[sl_a, 2:-2, 2:-2][None]
    by = by_full[sl_a, 2:-2, 2:-2][None]
    bx = bx_full[sl_a, 2:-2, 2:-2][None]
    damp = damp_full[sl_a, 2:-2, 2:-2][None]

    vz, vy, vx, szz, syy, sxx, szy, szx, syx = [
        np.zeros((shots, lz_loc, ly, lx), dtype=dtype) for _ in range(9)
    ]

    src_mask = (src_zyx[:, :, 0] >= z0) & (src_zyx[:, :, 0] < z1)
    rec_mask = (rec_zyx[:, :, 0] >= z0) & (rec_zyx[:, :, 0] < z1)
    local_rec = np.zeros((shots, nr, nt), dtype=dtype)

    save = grad_rec is not None
    hist = [] if save else None

    for t in range(nt):
        for s in range(shots):
            for r in range(nr):
                if rec_mask[s, r]:
                    gz, gy, gx = rec_zyx[s, r]
                    local_rec[s, r, t] = vz[s, gz - layout.global_offset, gy, gx]

        # Only szz, szy, and szx have Z derivatives in the velocity update.
        exchange_z_halo_forward(szz, layout, comm)
        exchange_z_halo_forward(szy, layout, comm)
        exchange_z_halo_forward(szx, layout, comm)

        fz = _dp_z(szz, inv_dz) + _dm_y(szy, inv_dy) + _dm_x(szx, inv_dx)
        fy = _dm_z(szy, inv_dz) + _dp_y(syy, inv_dy) + _dm_x(syx, inv_dx)
        fx = _dm_z(szx, inv_dz) + _dm_y(syx, inv_dy) + _dp_x(sxx, inv_dx)

        vz[:, 2:-2, 2:-2, 2:-2] = (vz[:, 2:-2, 2:-2, 2:-2] + dt * bz * fz) * damp
        vy[:, 2:-2, 2:-2, 2:-2] = (vy[:, 2:-2, 2:-2, 2:-2] + dt * by * fy) * damp
        vx[:, 2:-2, 2:-2, 2:-2] = (vx[:, 2:-2, 2:-2, 2:-2] + dt * bx * fx) * damp

        for s in range(shots):
            for j in range(ns):
                if src_mask[s, j]:
                    gz, gy, gx = src_zyx[s, j]
                    vz[s, gz - layout.global_offset, gy, gx] += (
                        dt * bz_full[gz, gy, gx] * q[s, j, t]
                    )

        # All three velocity components have Z derivatives in the stress update.
        exchange_z_halo_forward(vz, layout, comm)
        exchange_z_halo_forward(vy, layout, comm)
        exchange_z_halo_forward(vx, layout, comm)

        ezz = _dm_z(vz, inv_dz)
        eyy = _dm_y(vy, inv_dy)
        exx = _dm_x(vx, inv_dx)
        ezy = _dp_z(vy, inv_dz) + _dp_y(vz, inv_dy)
        ezx = _dp_z(vx, inv_dz) + _dp_x(vz, inv_dx)
        eyx = _dp_y(vx, inv_dy) + _dp_x(vy, inv_dx)

        div = lamb * (ezz + eyy + exx)
        szz[:, 2:-2, 2:-2, 2:-2] = (
            szz[:, 2:-2, 2:-2, 2:-2] + dt * (div + 2.0 * mu * ezz)
        ) * damp
        syy[:, 2:-2, 2:-2, 2:-2] = (
            syy[:, 2:-2, 2:-2, 2:-2] + dt * (div + 2.0 * mu * eyy)
        ) * damp
        sxx[:, 2:-2, 2:-2, 2:-2] = (
            sxx[:, 2:-2, 2:-2, 2:-2] + dt * (div + 2.0 * mu * exx)
        ) * damp
        szy[:, 2:-2, 2:-2, 2:-2] = (szy[:, 2:-2, 2:-2, 2:-2] + dt * muzy * ezy) * damp
        szx[:, 2:-2, 2:-2, 2:-2] = (szx[:, 2:-2, 2:-2, 2:-2] + dt * muzx * ezx) * damp
        syx[:, 2:-2, 2:-2, 2:-2] = (syx[:, 2:-2, 2:-2, 2:-2] + dt * muyx * eyx) * damp

        if save:
            hist.append((fz, fy, fx, ezz, eyy, exx, ezy, ezx, eyx))

    all_rec = local_rec if layout.world_size == 1 else comm.all_reduce_sum(local_rec)
    vz_owned = vz[:, 2:-2, :, :].copy()

    if not save:
        return all_rec, vz_owned, None

    lvz, lvy, lvx, lszz, lsyy, lsxx, lszy, lszx, lsyx = [
        np.zeros((shots, lz_loc, ly, lx), dtype=dtype) for _ in range(9)
    ]
    g_lamb = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_mu = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_muzy = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_muzx = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_muyx = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_bz = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_by = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_bx = np.zeros((layout.local_active, ly, lx), dtype=dtype)
    g_q_loc = np.zeros_like(q)

    sl = (slice(None), slice(2, -2), slice(2, -2), slice(2, -2))
    isl = (slice(None), slice(2, -2), slice(2, -2))

    for t in range(nt - 1, -1, -1):
        fz, fy, fx, ezz, eyy, exx, ezy, ezx, eyx = hist[t]

        lszz[sl] *= damp
        lsyy[sl] *= damp
        lsxx[sl] *= damp
        lszy[sl] *= damp
        lszx[sl] *= damp
        lsyx[sl] *= damp

        lsum = lszz[sl] + lsyy[sl] + lsxx[sl]
        g_lamb[isl] += dt * np.sum(lsum * (ezz + eyy + exx), axis=0)
        g_mu[isl] += (
            2.0 * dt * np.sum(lszz[sl] * ezz + lsyy[sl] * eyy + lsxx[sl] * exx, axis=0)
        )
        g_muzy[isl] += dt * np.sum(lszy[sl] * ezy, axis=0)
        g_muzx[isl] += dt * np.sum(lszx[sl] * ezx, axis=0)
        g_muyx[isl] += dt * np.sum(lsyx[sl] * eyx, axis=0)

        l_ezz = dt * (lamb * lsum + 2.0 * mu * lszz[sl])
        l_eyy = dt * (lamb * lsum + 2.0 * mu * lsyy[sl])
        l_exx = dt * (lamb * lsum + 2.0 * mu * lsxx[sl])
        l_ezy = dt * muzy * lszy[sl]
        l_ezx = dt * muzx * lszx[sl]
        l_eyx = dt * muyx * lsyx[sl]

        _adj_dm_z(l_ezz, lvz, inv_dz)
        _adj_dm_y(l_eyy, lvy, inv_dy)
        _adj_dm_x(l_exx, lvx, inv_dx)
        _adj_dp_z(l_ezy, lvy, inv_dz)
        _adj_dp_y(l_ezy, lvz, inv_dy)
        _adj_dp_z(l_ezx, lvx, inv_dz)
        _adj_dp_x(l_ezx, lvz, inv_dx)
        _adj_dp_y(l_eyx, lvx, inv_dy)
        _adj_dp_x(l_eyx, lvy, inv_dx)

        exchange_z_halo_adjoint(lvz, layout, comm)
        exchange_z_halo_adjoint(lvy, layout, comm)
        exchange_z_halo_adjoint(lvx, layout, comm)

        for s in range(shots):
            for j in range(ns):
                if src_mask[s, j]:
                    gz, gy, gx = src_zyx[s, j]
                    lz_i = gz - z0
                    lv = lvz[s, gz - layout.global_offset, gy, gx]
                    g_q_loc[s, j, t] += dt * bz_full[gz, gy, gx] * lv
                    g_bz[lz_i, gy, gx] += dt * q[s, j, t] * lv

        lvz[sl] *= damp
        lvy[sl] *= damp
        lvx[sl] *= damp

        g_bz[isl] += dt * np.sum(lvz[sl] * fz, axis=0)
        g_by[isl] += dt * np.sum(lvy[sl] * fy, axis=0)
        g_bx[isl] += dt * np.sum(lvx[sl] * fx, axis=0)

        l_fz = dt * bz * lvz[sl]
        l_fy = dt * by * lvy[sl]
        l_fx = dt * bx * lvx[sl]

        _adj_dp_z(l_fz, lszz, inv_dz)
        _adj_dm_y(l_fz, lszy, inv_dy)
        _adj_dm_x(l_fz, lszx, inv_dx)
        _adj_dm_z(l_fy, lszy, inv_dz)
        _adj_dp_y(l_fy, lsyy, inv_dy)
        _adj_dm_x(l_fy, lsyx, inv_dx)
        _adj_dm_z(l_fx, lszx, inv_dz)
        _adj_dm_y(l_fx, lsyx, inv_dy)
        _adj_dp_x(l_fx, lsxx, inv_dx)

        exchange_z_halo_adjoint(lszz, layout, comm)
        exchange_z_halo_adjoint(lszy, layout, comm)
        exchange_z_halo_adjoint(lszx, layout, comm)

        for s in range(shots):
            for r in range(nr):
                if rec_mask[s, r]:
                    gz, gy, gx = rec_zyx[s, r]
                    lvz[s, gz - layout.global_offset, gy, gx] += grad_rec[s, r, t]

    g_q_all = g_q_loc if layout.world_size == 1 else comm.all_reduce_sum(g_q_loc)
    return (
        all_rec,
        vz_owned,
        (g_lamb, g_mu, g_muzy, g_muzx, g_muyx, g_bz, g_by, g_bx, g_q_all),
    )


def elastic3d_domain_decomp(
    lamb,
    mu,
    buoyancy,
    grid_spacing,
    dt,
    source_amplitudes,
    source_locations,
    receiver_locations,
    pml_width=6,
    world_size=2,
    receiver_gradient=None,
    dtype=np.float32,
) -> ElasticDDResult:
    """Run CPU 3D 4th-order elastic FDTD and exact adjoint split along Z."""
    lamb = np.asarray(lamb, dtype=dtype)
    mu = np.asarray(mu, dtype=dtype)
    buoyancy = np.asarray(buoyancy, dtype=dtype)
    dz, dy, dx = (
        (grid_spacing,) * 3
        if np.ndim(grid_spacing) == 0
        else tuple(float(x) for x in grid_spacing)
    )
    widths = (
        (int(pml_width),) * 6
        if isinstance(pml_width, (int, np.integer))
        else tuple(int(x) for x in pml_width)
    )
    grid = Grid3D(lamb.shape, widths, 2, alignment=1)
    lz, ly, lx = grid.logical

    lamb_p = grid.extend(lamb).astype(dtype)
    mu_p = grid.extend(mu).astype(dtype)
    b_p = grid.extend(buoyancy).astype(dtype)

    muzy_p, muzx_p, muyx_p, bz_p, by_p, bx_p = _stagger_elastic3d_materials(
        mu_p, b_p, grid.logical, dtype=dtype
    )

    damp = (
        _sponge_1d(lz, widths[0], widths[1], dtype)[:, None, None]
        * _sponge_1d(ly, widths[2], widths[3], dtype)[None, :, None]
        * _sponge_1d(lx, widths[4], widths[5], dtype)[None, None, :]
    ).astype(dtype)

    off = np.array([widths[0] + 2, widths[2] + 2, widths[4] + 2], dtype=np.int64)
    src_zyx = np.asarray(source_locations, dtype=np.int64) + off
    rec_zyx = np.asarray(receiver_locations, dtype=np.int64) + off
    q = np.asarray(source_amplitudes, dtype=dtype)
    g_rec = None if receiver_gradient is None else np.asarray(receiver_gradient, dtype=dtype)

    layouts = partition_z_slabs(lz, halo=2, world_size=world_size)
    group = LocalCommGroup(len(layouts))
    comms = group.make_communicators()
    common_args = (
        lamb_p,
        mu_p,
        muzy_p,
        muzx_p,
        muyx_p,
        bz_p,
        by_p,
        bx_p,
        damp,
        src_zyx,
        rec_zyx,
        q,
        dtype(1.0 / dz),
        dtype(1.0 / dy),
        dtype(1.0 / dx),
        dtype(dt),
        g_rec,
        dtype,
    )

    if len(layouts) == 1:
        outs = [_run_dd_rank(layouts[0], comms[0], *common_args)]
    else:
        with ThreadPoolExecutor(max_workers=len(layouts)) as pool:
            futs = [
                pool.submit(_run_dd_rank, layouts[r], comms[r], *common_args)
                for r in range(len(layouts))
            ]
            outs = [f.result() for f in futs]

    receivers = outs[0][0]
    vz_full = np.zeros((q.shape[0], lz, ly, lx), dtype=dtype)
    for r, lay in enumerate(layouts):
        vz_full[:, lay.z_start : lay.z_end, :, :] = outs[r][1]
    vz_crop = grid.crop(vz_full)

    if receiver_gradient is None:
        return ElasticDDResult(receivers=receivers, vz_final=vz_crop, gradients=None)

    g_lamb = np.zeros((lz, ly, lx), dtype=dtype)
    g_mu = np.zeros((lz, ly, lx), dtype=dtype)
    g_muzy = np.zeros((lz, ly, lx), dtype=dtype)
    g_muzx = np.zeros((lz, ly, lx), dtype=dtype)
    g_muyx = np.zeros((lz, ly, lx), dtype=dtype)
    g_bz = np.zeros((lz, ly, lx), dtype=dtype)
    g_by = np.zeros((lz, ly, lx), dtype=dtype)
    g_bx = np.zeros((lz, ly, lx), dtype=dtype)
    for r, lay in enumerate(layouts):
        gl, gm, gmzy, gmzx, gmyx, gbz, gby, gbx, _ = outs[r][2]
        sl_z = slice(lay.z_start, lay.z_end)
        g_lamb[sl_z] = gl
        g_mu[sl_z] = gm
        g_muzy[sl_z] = gmzy
        g_muzx[sl_z] = gmzx
        g_muyx[sl_z] = gmyx
        g_bz[sl_z] = gbz
        g_by[sl_z] = gby
        g_bx[sl_z] = gbx
    g_q = outs[0][2][8]

    g_mu, g_b = _fold_staggered_elastic3d_gradients(
        g_mu, g_muzy, g_muzx, g_muyx, g_bz, g_by, g_bx
    )

    return ElasticDDResult(
        receivers=receivers,
        vz_final=vz_crop,
        gradients=ElasticDDGradient(
            lamb=grid.fold(g_lamb),
            mu=grid.fold(g_mu),
            buoyancy=grid.fold(g_b),
            source_amplitudes=g_q,
        ),
    )
