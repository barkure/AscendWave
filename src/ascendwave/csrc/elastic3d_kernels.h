#pragma once

#include <kernel_operator.h>
#include <cstdint>
using namespace AscendC;
#include "ub_tile_copy.h"

namespace {

#ifdef AW_ARCH_DAV3510
constexpr int32_t E3_TILE = 2560;
constexpr int32_t E3_WIN  = 3584;
#else
constexpr int32_t E3_TILE = 2048;
constexpr int32_t E3_WIN  = 3072;
#endif
constexpr float E3_C1 = 9.0f / 8.0f;
constexpr float E3_C2 = -1.0f / 24.0f;

__aicore__ inline void aw_e3_copy_in(LocalTensor<float> dst, GlobalTensor<float> src, int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(dst, src, cp, pad);
}

__aicore__ inline void aw_e3_copy_out(GlobalTensor<float> dst, LocalTensor<float> src, int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPad(dst, src, cp);
}

__aicore__ inline void aw_e3_build_xmask(
    LocalTensor<float>& xMask, int chunkRows, int w, int x0, int lx) {
    Duplicate(xMask, 1.0f, chunkRows * w);
    PipeBarrier<PIPE_ALL>();
    for (int r = 0; r < chunkRows; ++r) {
        int ro = r * w;
        if (x0 < 2) {
            int zEnd = 2 - x0;
            if (zEnd > w) zEnd = w;
            for (int c = 0; c < zEnd; ++c) xMask.SetValue(ro + c, 0.0f);
        }
        if (x0 + w > lx - 2) {
            int xStart = lx - 2 - x0;
            if (xStart < 0) xStart = 0;
            for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// D+_y from win (rows+4 starting at y-2)
__aicore__ inline void aw_e3_dp_y(
    LocalTensor<float> out, LocalTensor<float> tmp, LocalTensor<float> win, int w, int n, float inv_dy) {
    Sub(out, win[3 * w], win[2 * w], n);
    Sub(tmp, win[4 * w], win[1 * w], n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E3_C1 * inv_dy, n);
    Muls(tmp, tmp, E3_C2 * inv_dy, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

// D-_y from win (rows+4 starting at y-2)
__aicore__ inline void aw_e3_dm_y(
    LocalTensor<float> out, LocalTensor<float> tmp, LocalTensor<float> win, int w, int n, float inv_dy) {
    Sub(out, win[2 * w], win[1 * w], n);
    Sub(tmp, win[3 * w], win[0 * w], n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E3_C1 * inv_dy, n);
    Muls(tmp, tmp, E3_C2 * inv_dy, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

// D+_4pt: (C1*(p1 - p0) + C2*(p2 - m1)) * scale
__aicore__ inline void aw_e3_dp_4(
    LocalTensor<float> out, LocalTensor<float> tmp,
    LocalTensor<float> p0, LocalTensor<float> p1, LocalTensor<float> p2, LocalTensor<float> m1,
    int n, float scale) {
    Sub(out, p1, p0, n);
    Sub(tmp, p2, m1, n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E3_C1 * scale, n);
    Muls(tmp, tmp, E3_C2 * scale, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

// D-_4pt: (C1*(p0 - m1) + C2*(p1 - m2)) * scale
__aicore__ inline void aw_e3_dm_4(
    LocalTensor<float> out, LocalTensor<float> tmp,
    LocalTensor<float> p0, LocalTensor<float> m1, LocalTensor<float> p1, LocalTensor<float> m2,
    int n, float scale) {
    Sub(out, p0, m1, n);
    Sub(tmp, p1, m2, n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E3_C1 * scale, n);
    Muls(tmp, tmp, E3_C2 * scale, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

// Build 2D damp tile in UB for slice z: damp[r, c] = dz_v * dy[y+r] * dx[x0+c]
__aicore__ inline void aw_e3_build_damp(
    LocalTensor<float>& dTile, LocalTensor<float>& dxRow,
    GlobalTensor<float>& dz_g, GlobalTensor<float>& dy_g,
    int z, int y0, int rows, int w) {
    float dzv = dz_g.GetValue(z);
    for (int r = 0; r < rows; ++r) {
        float sc = dzv * dy_g.GetValue(y0 + r);
        Muls(dTile[r * w], dxRow, sc, w);
    }
    PipeBarrier<PIPE_V>();
}

} // namespace

// ---------------------------------------------------------------------------
// Forward 3D velocity update (vz, vy, vx): 48-core fused multi-row UB window
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_fwd_v_kernel(
    GM_ADDR vz_gm, GM_ADDR vy_gm, GM_ADDR vx_gm,
    GM_ADDR szz_gm, GM_ADDR syy_gm, GM_ADDR sxx_gm,
    GM_ADDR szy_gm, GM_ADDR szx_gm, GM_ADDR syx_gm,
    GM_ADDR bz_gm, GM_ADDR by_gm, GM_ADDR bx_gm,
    GM_ADDR dz_p_gm, GM_ADDR dy_p_gm, GM_ADDR dx_p_gm,
    GM_ADDR fz_h_gm, GM_ADDR fy_h_gm, GM_ADDR fx_h_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    int32_t pz0, int32_t pz1, int32_t py0, int32_t py1, int32_t px0, int32_t px1,
    float inv_dz, float inv_dy, float inv_dx, float dt, int32_t save_hist) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4;
    int activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * activeZ * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 2 * E3_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 18 * E3_TILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto szyWin  = winBase[0 * E3_WIN];
    auto syxWin  = winBase[1 * E3_WIN];
    auto wBase   = workBuf.Get<float>();
    auto v0      = wBase[0 * E3_TILE];
    auto v1      = wBase[1 * E3_TILE];
    auto mat0    = wBase[2 * E3_TILE];
    auto mat1    = wBase[3 * E3_TILE];
    auto f0      = wBase[4 * E3_TILE];
    auto f1      = wBase[5 * E3_TILE];
    auto s0_a    = wBase[6 * E3_TILE];
    auto sA_a    = wBase[7 * E3_TILE];
    auto sB_a    = wBase[8 * E3_TILE];
    auto sC_a    = wBase[9 * E3_TILE];
    auto s0_b    = wBase[10 * E3_TILE];
    auto sA_b    = wBase[11 * E3_TILE];
    auto sB_b    = wBase[12 * E3_TILE];
    auto sC_b    = wBase[13 * E3_TILE];
    auto d1      = wBase[14 * E3_TILE];
    auto d2      = wBase[15 * E3_TILE];
    auto dTile   = wBase[16 * E3_TILE];
    auto xMask   = wBase[17 * E3_TILE];

    GlobalTensor<float> vz_g, vy_g, vx_g, szz_g, syy_g, sxx_g, szy_g, szx_g, syx_g;
    GlobalTensor<float> bz_g, by_g, bx_g, dzp_g, dyp_g, dxp_g, fzh_g, fyh_g, fxh_g;
    vz_g.SetGlobalBuffer((__gm__ float*)vz_gm);
    vy_g.SetGlobalBuffer((__gm__ float*)vy_gm);
    vx_g.SetGlobalBuffer((__gm__ float*)vx_gm);
    szz_g.SetGlobalBuffer((__gm__ float*)szz_gm);
    syy_g.SetGlobalBuffer((__gm__ float*)syy_gm);
    sxx_g.SetGlobalBuffer((__gm__ float*)sxx_gm);
    szy_g.SetGlobalBuffer((__gm__ float*)szy_gm);
    szx_g.SetGlobalBuffer((__gm__ float*)szx_gm);
    syx_g.SetGlobalBuffer((__gm__ float*)syx_gm);
    bz_g.SetGlobalBuffer((__gm__ float*)bz_gm);
    by_g.SetGlobalBuffer((__gm__ float*)by_gm);
    bx_g.SetGlobalBuffer((__gm__ float*)bx_gm);
    dzp_g.SetGlobalBuffer((__gm__ float*)dz_p_gm);
    dyp_g.SetGlobalBuffer((__gm__ float*)dy_p_gm);
    dxp_g.SetGlobalBuffer((__gm__ float*)dx_p_gm);
    if (save_hist) {
        fzh_g.SetGlobalBuffer((__gm__ float*)fz_h_gm);
        fyh_g.SetGlobalBuffer((__gm__ float*)fy_h_gm);
        fxh_g.SetGlobalBuffer((__gm__ float*)fx_h_gm);
    }

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) {
        aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx);
        lastMaskX0 = 0;
        lastMaskW = pitch;
    }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        bool inPml = (loc.z < pz0 || loc.z >= lz - pz1 ||
                      loc.y < py0 || loc.y + loc.rows > ly - py1 ||
                      loc.x0 < px0 || loc.x0 + w > lx - px1);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        // Batch 0: shared y-windows + dxRow + szz(z) into slot A
        aw_load_span(szyWin, szy_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(syxWin, syx_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        if (inPml) DataCopy(v1, dxp_g[loc.x0], w);
        aw_load_span(s0_a, szz_g, pos, loc.rows, w, pitch);
        aw_load_span(sA_a, szz_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sB_a, szz_g, pos + 2 * zStride, loc.rows, w, pitch);
        aw_load_span(sC_a, szz_g, pos - zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Batch 1 (overlapped): szx(x) + vz + bz into slot B
        aw_load_span(s0_b, szx_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA_b, szx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB_b, szx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sC_b, szx_g, pos - 2, loc.rows, w, pitch);
        aw_load_span(v0, vz_g, pos, loc.rows, w, pitch);
        aw_load_span(mat0, bz_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // Stage 0: D+_z(szz) + D-_y(szy) -> f0
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (inPml) aw_e3_build_damp(dTile, v1, dzp_g, dyp_g, loc.z, loc.y, loc.rows, w);
        aw_e3_dp_4(f0, d2, s0_a, sA_a, sB_a, sC_a, n, inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dm_y(d1, d2, szyWin, w, n, inv_dy);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, d1, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        // Batch 2 (overlapped with Stage 1): szy(z) + syx(x) into slot A + v1/mat1
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        aw_load_span(sA_a, szy_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(sB_a, szy_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sC_a, szy_g, pos - 2 * zStride, loc.rows, w, pitch);
        aw_load_span_unaligned(s0_a, syx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(v1, syx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(mat1, syx_g, pos - 2, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Stage 1: finish vz -> store vz
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        aw_e3_dm_4(d1, d2, s0_b, sA_b, sB_b, sC_b, n, inv_dx);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, d1, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(f0, f0, xMask, n); }
        PipeBarrier<PIPE_V>();
        Mul(d1, mat0, f0, n);
        PipeBarrier<PIPE_V>();
        Muls(d1, d1, dt, n);
        PipeBarrier<PIPE_V>();
        Add(v0, v0, d1, n);
        if (inPml) { PipeBarrier<PIPE_V>(); Mul(v0, v0, dTile, n); }
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(v0, v0, xMask, n); }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(vz_g, v0, pos, loc.rows, w, pitch);
        if (save_hist) aw_store_span(fzh_g, f0, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        // Stage 2: D-_z(szy) + D-_x(syx) -> f1
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dm_4(f1, d2, szyWin[2 * w], sA_a, sB_a, sC_a, n, inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dm_4(d1, d2, syxWin[2 * w], s0_a, v1, mat1, n, inv_dx);
        PipeBarrier<PIPE_V>();
        Add(f1, f1, d1, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        // Batch 3: syyWin + vy + by (slot 0) + prefetch szx(z) into slot B (slot 1)
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        aw_load_span(szyWin, syy_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(v1, vy_g, pos, loc.rows, w, pitch);
        aw_load_span(mat1, by_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        aw_load_span(s0_b, szx_g, pos, loc.rows, w, pitch);
        aw_load_span(sA_b, szx_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(sB_b, szx_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sC_b, szx_g, pos - 2 * zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // Stage 3: finish vy -> store vy
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_y(d1, d2, szyWin, w, n, inv_dy);
        PipeBarrier<PIPE_V>();
        Add(f1, f1, d1, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(f1, f1, xMask, n); }
        PipeBarrier<PIPE_V>();
        Mul(d1, mat1, f1, n);
        PipeBarrier<PIPE_V>();
        Muls(d1, d1, dt, n);
        PipeBarrier<PIPE_V>();
        Add(v1, v1, d1, n);
        if (inPml) { PipeBarrier<PIPE_V>(); Mul(v1, v1, dTile, n); }
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(v1, v1, xMask, n); }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        aw_store_span(vy_g, v1, pos, loc.rows, w, pitch);
        if (save_hist) aw_store_span(fyh_g, f1, pos, loc.rows, w, pitch);

        // Batch 4 (overlapped with Stage 4): sxx(x) + vx + bx into slot A + v0/mat0
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        aw_load_span(s0_a, sxx_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA_a, sxx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB_a, sxx_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC_a, sxx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(v0, vx_g, pos, loc.rows, w, pitch);
        aw_load_span(mat0, bx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Stage 4: vx -> store vx
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        aw_e3_dm_4(f0, d2, s0_b, sA_b, sB_b, sC_b, n, inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dm_y(d1, d2, syxWin, w, n, inv_dy);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, d1, n);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_4(d1, d2, s0_a, sA_a, sB_a, sC_a, n, inv_dx);
        PipeBarrier<PIPE_V>();
        Add(f0, f0, d1, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(f0, f0, xMask, n); }
        PipeBarrier<PIPE_V>();
        Mul(d1, mat0, f0, n);
        PipeBarrier<PIPE_V>();
        Muls(d1, d1, dt, n);
        PipeBarrier<PIPE_V>();
        Add(v0, v0, d1, n);
        if (inPml) { PipeBarrier<PIPE_V>(); Mul(v0, v0, dTile, n); }
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(v0, v0, xMask, n); }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(vx_g, v0, pos, loc.rows, w, pitch);
        if (save_hist) aw_store_span(fxh_g, f0, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Forward 3D stress update (szz, syy, sxx, szy, szx, syx): 48-core fused UB
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_fwd_s_kernel(
    GM_ADDR vz_gm, GM_ADDR vy_gm, GM_ADDR vx_gm,
    GM_ADDR szz_gm, GM_ADDR syy_gm, GM_ADDR sxx_gm,
    GM_ADDR szy_gm, GM_ADDR szx_gm, GM_ADDR syx_gm,
    GM_ADDR lamb_gm, GM_ADDR mu_gm,
    GM_ADDR muzy_gm, GM_ADDR muzx_gm, GM_ADDR muyx_gm,
    GM_ADDR dz_p_gm, GM_ADDR dy_p_gm, GM_ADDR dx_p_gm,
    GM_ADDR ezz_h_gm, GM_ADDR eyy_h_gm, GM_ADDR exx_h_gm,
    GM_ADDR ezy_h_gm, GM_ADDR ezx_h_gm, GM_ADDR eyx_h_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    int32_t pz0, int32_t pz1, int32_t py0, int32_t py1, int32_t px0, int32_t px1,
    float inv_dz, float inv_dy, float inv_dx, float dt, int32_t save_hist) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4;
    int activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * activeZ * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 3 * E3_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 16 * E3_TILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto vzWin   = winBase[0 * E3_WIN];
    auto vyWin   = winBase[1 * E3_WIN];
    auto vxWin   = winBase[2 * E3_WIN];
    auto wBase   = workBuf.Get<float>();
    auto ezz     = wBase[0 * E3_TILE];
    auto eyy     = wBase[1 * E3_TILE];
    auto exx     = wBase[2 * E3_TILE];
    auto div     = wBase[3 * E3_TILE];
    auto sA_a    = wBase[4 * E3_TILE];
    auto sB_a    = wBase[5 * E3_TILE];
    auto sC_a    = wBase[6 * E3_TILE];
    auto sCur_a  = wBase[7 * E3_TILE];
    auto mat_a   = wBase[8 * E3_TILE];
    auto sA_b    = wBase[9 * E3_TILE];
    auto sB_b    = wBase[10 * E3_TILE];
    auto sC_b    = wBase[11 * E3_TILE];
    auto sCur_b  = wBase[12 * E3_TILE];
    auto mat_b   = wBase[13 * E3_TILE];
    auto dTile   = wBase[14 * E3_TILE];
    auto xMask   = wBase[15 * E3_TILE];

    GlobalTensor<float> vz_g, vy_g, vx_g, szz_g, syy_g, sxx_g, szy_g, szx_g, syx_g;
    GlobalTensor<float> lamb_g, mu_g, muzy_g, muzx_g, muyx_g, dzp_g, dyp_g, dxp_g;
    GlobalTensor<float> ezzh_g, eyyh_g, exxh_g, ezyh_g, ezxh_g, eyxh_g;
    vz_g.SetGlobalBuffer((__gm__ float*)vz_gm);
    vy_g.SetGlobalBuffer((__gm__ float*)vy_gm);
    vx_g.SetGlobalBuffer((__gm__ float*)vx_gm);
    szz_g.SetGlobalBuffer((__gm__ float*)szz_gm);
    syy_g.SetGlobalBuffer((__gm__ float*)syy_gm);
    sxx_g.SetGlobalBuffer((__gm__ float*)sxx_gm);
    szy_g.SetGlobalBuffer((__gm__ float*)szy_gm);
    szx_g.SetGlobalBuffer((__gm__ float*)szx_gm);
    syx_g.SetGlobalBuffer((__gm__ float*)syx_gm);
    lamb_g.SetGlobalBuffer((__gm__ float*)lamb_gm);
    mu_g.SetGlobalBuffer((__gm__ float*)mu_gm);
    muzy_g.SetGlobalBuffer((__gm__ float*)muzy_gm);
    muzx_g.SetGlobalBuffer((__gm__ float*)muzx_gm);
    muyx_g.SetGlobalBuffer((__gm__ float*)muyx_gm);
    dzp_g.SetGlobalBuffer((__gm__ float*)dz_p_gm);
    dyp_g.SetGlobalBuffer((__gm__ float*)dy_p_gm);
    dxp_g.SetGlobalBuffer((__gm__ float*)dx_p_gm);
    if (save_hist) {
        ezzh_g.SetGlobalBuffer((__gm__ float*)ezz_h_gm);
        eyyh_g.SetGlobalBuffer((__gm__ float*)eyy_h_gm);
        exxh_g.SetGlobalBuffer((__gm__ float*)exx_h_gm);
        ezyh_g.SetGlobalBuffer((__gm__ float*)ezy_h_gm);
        ezxh_g.SetGlobalBuffer((__gm__ float*)ezx_h_gm);
        eyxh_g.SetGlobalBuffer((__gm__ float*)eyx_h_gm);
    }

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) {
        aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx);
        lastMaskX0 = 0;
        lastMaskW = pitch;
    }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        bool inPml = (loc.z < pz0 || loc.z >= lz - pz1 ||
                      loc.y < py0 || loc.y + loc.rows > ly - py1 ||
                      loc.x0 < px0 || loc.x0 + w > lx - px1);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        // Batch 0: shared velocity windows + vz(z) into slot A + dxRow into sCur_a
        aw_load_span(vzWin, vz_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(vyWin, vy_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(vxWin, vx_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(sA_a, vz_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(sB_a, vz_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sC_a, vz_g, pos - 2 * zStride, loc.rows, w, pitch);
        if (inPml) DataCopy(sCur_a, dxp_g[loc.x0], w);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Batch 1 (overlapped): vx(x) into slot B + lamb, mu
        aw_load_span_unaligned(sA_b, vx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB_b, vx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sC_b, vx_g, pos - 2, loc.rows, w, pitch);
        aw_load_span(mat_a, lamb_g, matPos, loc.rows, w, pitch);
        aw_load_span(mat_b, mu_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // Stage 0: ezz, eyy + damp
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (inPml) aw_e3_build_damp(dTile, sCur_a, dzp_g, dyp_g, loc.z, loc.y, loc.rows, w);
        aw_e3_dm_4(ezz, div, vzWin[2 * w], sA_a, sB_a, sC_a, n, inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dm_y(eyy, div, vyWin, w, n, inv_dy);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        // Batch 2 (overlapped with Stage 1): load szz, syy, sxx together into sCur_a, sCur_b, sA_a
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        aw_load_span(sCur_a, szz_g, pos, loc.rows, w, pitch);
        aw_load_span(sCur_b, syy_g, pos, loc.rows, w, pitch);
        aw_load_span(sA_a, sxx_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Stage 1: exx, div, 2*mu*dt
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        aw_e3_dm_4(exx, div, vxWin[2 * w], sA_b, sB_b, sC_b, n, inv_dx);
        PipeBarrier<PIPE_V>();
        if (needMask) {
            Mul(ezz, ezz, xMask, n);
            Mul(eyy, eyy, xMask, n);
            Mul(exx, exx, xMask, n);
            PipeBarrier<PIPE_V>();
        }
        Add(div, ezz, eyy, n);
        PipeBarrier<PIPE_V>();
        Add(div, div, exx, n);
        PipeBarrier<PIPE_V>();
        Mul(div, mat_a, div, n);
        Muls(mat_b, mat_b, 2.0f * dt, n);
        PipeBarrier<PIPE_V>();
        Muls(div, div, dt, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        // Batch 3 (overlapped with Stage 2): prefetch vy(z), szy, muzy into slot B + sB_a + mat_a
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        aw_load_span(sA_b, vy_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sB_b, vy_g, pos + 2 * zStride, loc.rows, w, pitch);
        aw_load_span(sC_b, vy_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(sB_a, szy_g, pos, loc.rows, w, pitch);
        aw_load_span(mat_a, muzy_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // Stage 2: update & store szz, syy, sxx in one burst
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Mul(sC_a, mat_b, ezz, n); PipeBarrier<PIPE_V>(); Add(sC_a, sC_a, div, n); PipeBarrier<PIPE_V>(); Add(sCur_a, sCur_a, sC_a, n);
        PipeBarrier<PIPE_V>();
        Mul(sC_a, mat_b, eyy, n); PipeBarrier<PIPE_V>(); Add(sC_a, sC_a, div, n); PipeBarrier<PIPE_V>(); Add(sCur_b, sCur_b, sC_a, n);
        PipeBarrier<PIPE_V>();
        Mul(sC_a, mat_b, exx, n); PipeBarrier<PIPE_V>(); Add(sC_a, sC_a, div, n); PipeBarrier<PIPE_V>(); Add(sA_a, sA_a, sC_a, n);
        if (inPml) {
            PipeBarrier<PIPE_V>();
            Mul(sCur_a, sCur_a, dTile, n);
            Mul(sCur_b, sCur_b, dTile, n);
            Mul(sA_a, sA_a, dTile, n);
        }
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(sCur_a, sCur_a, xMask, n);
            Mul(sCur_b, sCur_b, xMask, n);
            Mul(sA_a, sA_a, xMask, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(szz_g, sCur_a, pos, loc.rows, w, pitch);
        aw_store_span(syy_g, sCur_b, pos, loc.rows, w, pitch);
        aw_store_span(sxx_g, sA_a, pos, loc.rows, w, pitch);
        if (save_hist) {
            aw_store_span(ezzh_g, ezz, pos, loc.rows, w, pitch);
            aw_store_span(eyyh_g, eyy, pos, loc.rows, w, pitch);
            aw_store_span(exxh_g, exx, pos, loc.rows, w, pitch);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // Stage 3: szy = D+_z(vy) + D+_y(vz)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        aw_e3_dp_4(ezz, div, vyWin[2 * w], sA_b, sB_b, sC_b, n, inv_dz);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        // Batch 4 (overlapped): prefetch vx(z) into slot B
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        aw_load_span(sA_b, vx_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sB_b, vx_g, pos + 2 * zStride, loc.rows, w, pitch);
        aw_load_span(sC_b, vx_g, pos - zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        PipeBarrier<PIPE_V>();
        aw_e3_dp_y(eyy, div, vzWin, w, n, inv_dy);
        PipeBarrier<PIPE_V>();
        Add(ezz, ezz, eyy, n); // ezy
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(ezz, ezz, xMask, n); }
        PipeBarrier<PIPE_V>();
        Mul(div, mat_a, ezz, n);
        PipeBarrier<PIPE_V>();
        Muls(div, div, dt, n);
        PipeBarrier<PIPE_V>();
        Add(sB_a, sB_a, div, n);
        if (inPml) { PipeBarrier<PIPE_V>(); Mul(sB_a, sB_a, dTile, n); }
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(sB_a, sB_a, xMask, n); }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        aw_store_span(szy_g, sB_a, pos, loc.rows, w, pitch);
        if (save_hist) aw_store_span(ezyh_g, ezz, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

        // Batch 5 (overlapped with Stage 4): vz(x) + szx + muzx into sA_a, sCur_a, sC_a, sCur_b, mat_b
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        aw_load_span_unaligned(sA_a, vz_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sCur_a, vz_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC_a, vz_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(sCur_b, szx_g, pos, loc.rows, w, pitch);
        aw_load_span(mat_b, muzx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Stage 4: szx = D+_z(vx) + D+_x(vz)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        aw_e3_dp_4(exx, div, vxWin[2 * w], sA_b, sB_b, sC_b, n, inv_dz);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        // Batch 6 (overlapped): vy(x) + syx + muyx into slot B + sB_a + mat_a
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        aw_load_span_unaligned(sA_b, vy_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB_b, vy_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC_b, vy_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(sB_a, syx_g, pos, loc.rows, w, pitch);
        aw_load_span(mat_a, muyx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_4(eyy, div, vzWin[2 * w], sA_a, sCur_a, sC_a, n, inv_dx);
        PipeBarrier<PIPE_V>();
        Add(exx, exx, eyy, n); // ezx
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(exx, exx, xMask, n); }
        PipeBarrier<PIPE_V>();
        Mul(div, mat_b, exx, n);
        PipeBarrier<PIPE_V>();
        Muls(div, div, dt, n);
        PipeBarrier<PIPE_V>();
        Add(sCur_b, sCur_b, div, n);
        if (inPml) { PipeBarrier<PIPE_V>(); Mul(sCur_b, sCur_b, dTile, n); }
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(sCur_b, sCur_b, xMask, n); }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(szx_g, sCur_b, pos, loc.rows, w, pitch);
        if (save_hist) aw_store_span(ezxh_g, exx, pos, loc.rows, w, pitch);

        // Stage 5: syx = D+_y(vx) + D+_x(vy)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        aw_e3_dp_y(eyy, div, vxWin, w, n, inv_dy);
        PipeBarrier<PIPE_V>();
        aw_e3_dp_4(sCur_a, div, vyWin[2 * w], sA_b, sB_b, sC_b, n, inv_dx);
        PipeBarrier<PIPE_V>();
        Add(eyy, eyy, sCur_a, n); // eyx
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(eyy, eyy, xMask, n); }
        PipeBarrier<PIPE_V>();
        Mul(div, mat_a, eyy, n);
        PipeBarrier<PIPE_V>();
        Muls(div, div, dt, n);
        PipeBarrier<PIPE_V>();
        Add(sB_a, sB_a, div, n);
        if (inPml) { PipeBarrier<PIPE_V>(); Mul(sB_a, sB_a, dTile, n); }
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(sB_a, sB_a, xMask, n); }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        aw_store_span(syx_g, sB_a, pos, loc.rows, w, pitch);
        if (save_hist) aw_store_span(eyxh_g, eyy, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// 3D Source injection, receiver recording, receiver adjoint, source adjoint
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_inject_source_kernel(
    GM_ADDR vz_gm, GM_ADDR bz_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t vol, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> vz_g, bz_g, q_g;
    GlobalTensor<int32_t> src_g;
    vz_g.SetGlobalBuffer((__gm__ float*)vz_gm);
    bz_g.SetGlobalBuffer((__gm__ float*)bz_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);
    int32_t total = shots * ns;
    for (int32_t idx = block_idx; idx < total; idx += block_dim) {
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        int32_t pos = src_g.GetValue(idx);
        float bz_v = bz_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);
        int64_t off = int64_t(s) * vol + pos;
        aw_e3_copy_in(val, vz_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + dt * bz_v * q_v);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e3_copy_out(vz_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_e3_record_kernel(
    GM_ADDR vz_gm, GM_ADDR rec_gm, GM_ADDR out_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t vol) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> vz_g, out_g;
    GlobalTensor<int32_t> rec_g;
    vz_g.SetGlobalBuffer((__gm__ float*)vz_gm);
    out_g.SetGlobalBuffer((__gm__ float*)out_gm);
    rec_g.SetGlobalBuffer((__gm__ int32_t*)rec_gm);
    int32_t total = shots * nr;
    for (int32_t i = block_idx; i < total; i += block_dim) {
        int32_t s = i / nr;
        int32_t r = i - s * nr;
        aw_e3_copy_in(val, vz_g[int64_t(s) * vol + rec_g.GetValue(s * nr + r)], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e3_copy_out(out_g[(int64_t(s) * sample_steps + rec_t) * nr + r], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_e3_inject_rec_kernel(
    GM_ADDR lvz_gm, GM_ADDR rec_gm, GM_ADDR grad_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t vol) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> lvz_g, grad_g;
    GlobalTensor<int32_t> rec_g;
    lvz_g.SetGlobalBuffer((__gm__ float*)lvz_gm);
    grad_g.SetGlobalBuffer((__gm__ float*)grad_gm);
    rec_g.SetGlobalBuffer((__gm__ int32_t*)rec_gm);
    int32_t total = shots * nr;
    for (int32_t i = block_idx; i < total; i += block_dim) {
        int32_t s = i / nr;
        int32_t r = i - s * nr;
        int64_t off = int64_t(s) * vol + rec_g.GetValue(s * nr + r);
        float gv = grad_g.GetValue((int64_t(s) * sample_steps + rec_t) * nr + r);
        aw_e3_copy_in(val, lvz_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + gv);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e3_copy_out(lvz_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_e3_adj_source_kernel(
    GM_ADDR lvz_gm, GM_ADDR bz_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    GM_ADDR gq_gm, GM_ADDR gbz_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t vol, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 3 * 32);
    auto vBase = ub.Get<float>();
    auto vLv   = vBase[0];
    auto vGq   = vBase[8];
    auto vGbz  = vBase[16];

    GlobalTensor<float> lvz_g, bz_g, q_g, gq_g, gbz_g;
    GlobalTensor<int32_t> src_g;
    lvz_g.SetGlobalBuffer((__gm__ float*)lvz_gm);
    bz_g.SetGlobalBuffer((__gm__ float*)bz_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    gq_g.SetGlobalBuffer((__gm__ float*)gq_gm);
    gbz_g.SetGlobalBuffer((__gm__ float*)gbz_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);

    int32_t total = shots * ns;
    for (int32_t idx = 0; idx < total; ++idx) {
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        int32_t pos = src_g.GetValue(idx);
        float bz_v = bz_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);
        aw_e3_copy_in(vLv, lvz_g[int64_t(s) * vol + pos], 1);
        aw_e3_copy_in(vGbz, gbz_g[pos], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        float lv = vLv.GetValue(0);
        vGq.SetValue(0, dt * bz_v * lv);
        vGbz.SetValue(0, vGbz.GetValue(0) + dt * q_v * lv);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e3_copy_out(gq_g[(int64_t(s) * ns + i) * nt + t], vGq, 1);
        aw_e3_copy_out(gbz_g[pos], vGbz, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward stress prep: damp ls* in-place and write l_ezz..l_eyx (48-core vec)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_bwd_s_prep_kernel(
    GM_ADDR lszz_gm, GM_ADDR lsyy_gm, GM_ADDR lsxx_gm,
    GM_ADDR lszy_gm, GM_ADDR lszx_gm, GM_ADDR lsyx_gm,
    GM_ADDR lamb_gm, GM_ADDR mu_gm,
    GM_ADDR muzy_gm, GM_ADDR muzx_gm, GM_ADDR muyx_gm,
    GM_ADDR dz_p_gm, GM_ADDR dy_p_gm, GM_ADDR dx_p_gm,
    GM_ADDR t_ezz_gm, GM_ADDR t_eyy_gm, GM_ADDR t_exx_gm,
    GM_ADDR t_ezy_gm, GM_ADDR t_ezx_gm, GM_ADDR t_eyx_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    int32_t pz0, int32_t pz1, int32_t py0, int32_t py1, int32_t px0, int32_t px1,
    float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4, activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * activeZ * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 11 * E3_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto s0    = wBase[0 * E3_TILE];
    auto s1    = wBase[1 * E3_TILE];
    auto s2    = wBase[2 * E3_TILE];
    auto mat0  = wBase[3 * E3_TILE];
    auto mat1  = wBase[4 * E3_TILE];
    auto lsum  = wBase[5 * E3_TILE];
    auto o0    = wBase[6 * E3_TILE];
    auto o1    = wBase[7 * E3_TILE];
    auto o2    = wBase[8 * E3_TILE];
    auto dTile = wBase[9 * E3_TILE];
    auto xMask = wBase[10 * E3_TILE];

    GlobalTensor<float> lszz_g, lsyy_g, lsxx_g, lszy_g, lszx_g, lsyx_g;
    GlobalTensor<float> lamb_g, mu_g, muzy_g, muzx_g, muyx_g, dzp_g, dyp_g, dxp_g;
    GlobalTensor<float> tezz_g, teyy_g, texx_g, tezy_g, tezx_g, teyx_g;
    lszz_g.SetGlobalBuffer((__gm__ float*)lszz_gm);
    lsyy_g.SetGlobalBuffer((__gm__ float*)lsyy_gm);
    lsxx_g.SetGlobalBuffer((__gm__ float*)lsxx_gm);
    lszy_g.SetGlobalBuffer((__gm__ float*)lszy_gm);
    lszx_g.SetGlobalBuffer((__gm__ float*)lszx_gm);
    lsyx_g.SetGlobalBuffer((__gm__ float*)lsyx_gm);
    lamb_g.SetGlobalBuffer((__gm__ float*)lamb_gm);
    mu_g.SetGlobalBuffer((__gm__ float*)mu_gm);
    muzy_g.SetGlobalBuffer((__gm__ float*)muzy_gm);
    muzx_g.SetGlobalBuffer((__gm__ float*)muzx_gm);
    muyx_g.SetGlobalBuffer((__gm__ float*)muyx_gm);
    dzp_g.SetGlobalBuffer((__gm__ float*)dz_p_gm);
    dyp_g.SetGlobalBuffer((__gm__ float*)dy_p_gm);
    dxp_g.SetGlobalBuffer((__gm__ float*)dx_p_gm);
    tezz_g.SetGlobalBuffer((__gm__ float*)t_ezz_gm);
    teyy_g.SetGlobalBuffer((__gm__ float*)t_eyy_gm);
    texx_g.SetGlobalBuffer((__gm__ float*)t_exx_gm);
    tezy_g.SetGlobalBuffer((__gm__ float*)t_ezy_gm);
    tezx_g.SetGlobalBuffer((__gm__ float*)t_ezx_gm);
    teyx_g.SetGlobalBuffer((__gm__ float*)t_eyx_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) { aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx); lastMaskX0 = 0; lastMaskW = pitch; }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        bool inPml = (loc.z < pz0 || loc.z >= lz - pz1 || loc.y < py0 || loc.y + loc.rows > ly - py1 || loc.x0 < px0 || loc.x0 + w > lx - px1);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) { aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx); lastMaskX0 = loc.x0; lastMaskW = w; }

        // Normal stresses
        aw_load_span(s0, lszz_g, pos, loc.rows, w, pitch);
        aw_load_span(s1, lsyy_g, pos, loc.rows, w, pitch);
        aw_load_span(s2, lsxx_g, pos, loc.rows, w, pitch);
        aw_load_span(mat0, lamb_g, matPos, loc.rows, w, pitch);
        aw_load_span(mat1, mu_g, matPos, loc.rows, w, pitch);
        if (inPml) DataCopy(o0, dxp_g[loc.x0], w);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (inPml) {
            aw_e3_build_damp(dTile, o0, dzp_g, dyp_g, loc.z, loc.y, loc.rows, w);
            Mul(s0, s0, dTile, n);
            Mul(s1, s1, dTile, n);
            Mul(s2, s2, dTile, n);
            PipeBarrier<PIPE_V>();
        }
        if (needMask) {
            Mul(s0, s0, xMask, n);
            Mul(s1, s1, xMask, n);
            Mul(s2, s2, xMask, n);
            PipeBarrier<PIPE_V>();
        }
        Add(lsum, s0, s1, n);
        PipeBarrier<PIPE_V>();
        Add(lsum, lsum, s2, n);
        PipeBarrier<PIPE_V>();
        Mul(lsum, mat0, lsum, n);
        Muls(mat1, mat1, 2.0f * dt, n);
        PipeBarrier<PIPE_V>();
        Muls(lsum, lsum, dt, n);
        PipeBarrier<PIPE_V>();
        Mul(o0, mat1, s0, n);
        Mul(o1, mat1, s1, n);
        Mul(o2, mat1, s2, n);
        PipeBarrier<PIPE_V>();
        Add(o0, o0, lsum, n);
        Add(o1, o1, lsum, n);
        Add(o2, o2, lsum, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (inPml) {
            aw_store_span(lszz_g, s0, pos, loc.rows, w, pitch);
            aw_store_span(lsyy_g, s1, pos, loc.rows, w, pitch);
            aw_store_span(lsxx_g, s2, pos, loc.rows, w, pitch);
        }
        aw_store_span(tezz_g, o0, pos, loc.rows, w, pitch);
        aw_store_span(teyy_g, o1, pos, loc.rows, w, pitch);
        aw_store_span(texx_g, o2, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // Shear stresses
        aw_load_span(s0, lszy_g, pos, loc.rows, w, pitch);
        aw_load_span(s1, lszx_g, pos, loc.rows, w, pitch);
        aw_load_span(s2, lsyx_g, pos, loc.rows, w, pitch);
        aw_load_span(mat0, muzy_g, matPos, loc.rows, w, pitch);
        aw_load_span(mat1, muzx_g, matPos, loc.rows, w, pitch);
        aw_load_span(lsum, muyx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (inPml) {
            Mul(s0, s0, dTile, n);
            Mul(s1, s1, dTile, n);
            Mul(s2, s2, dTile, n);
            PipeBarrier<PIPE_V>();
        }
        if (needMask) {
            Mul(s0, s0, xMask, n);
            Mul(s1, s1, xMask, n);
            Mul(s2, s2, xMask, n);
            PipeBarrier<PIPE_V>();
        }
        Mul(o0, mat0, s0, n);
        Mul(o1, mat1, s1, n);
        Mul(o2, lsum, s2, n);
        PipeBarrier<PIPE_V>();
        Muls(o0, o0, dt, n);
        Muls(o1, o1, dt, n);
        Muls(o2, o2, dt, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (inPml) {
            aw_store_span(lszy_g, s0, pos, loc.rows, w, pitch);
            aw_store_span(lszx_g, s1, pos, loc.rows, w, pitch);
            aw_store_span(lsyx_g, s2, pos, loc.rows, w, pitch);
        }
        aw_store_span(tezy_g, o0, pos, loc.rows, w, pitch);
        aw_store_span(tezx_g, o1, pos, loc.rows, w, pitch);
        aw_store_span(teyx_g, o2, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward stress gradient accumulation: 48-core spatially partitioned
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_bwd_s_grad_kernel(
    GM_ADDR lszz_gm, GM_ADDR lsyy_gm, GM_ADDR lsxx_gm,
    GM_ADDR lszy_gm, GM_ADDR lszx_gm, GM_ADDR lsyx_gm,
    GM_ADDR ezz_gm, GM_ADDR eyy_gm, GM_ADDR exx_gm,
    GM_ADDR ezy_gm, GM_ADDR ezx_gm, GM_ADDR eyx_gm,
    GM_ADDR glamb_gm, GM_ADDR gmu_gm,
    GM_ADDR gmuzy_gm, GM_ADDR gmuzx_gm, GM_ADDR gmuyx_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4, activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(activeZ) * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 14 * E3_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto accL  = wBase[0 * E3_TILE];
    auto accM  = wBase[1 * E3_TILE];
    auto accZY = wBase[2 * E3_TILE];
    auto accZX = wBase[3 * E3_TILE];
    auto accYX = wBase[4 * E3_TILE];
    auto a0    = wBase[5 * E3_TILE];
    auto a1    = wBase[6 * E3_TILE];
    auto a2    = wBase[7 * E3_TILE];
    auto b0    = wBase[8 * E3_TILE];
    auto b1    = wBase[9 * E3_TILE];
    auto b2    = wBase[10 * E3_TILE];
    auto t0    = wBase[11 * E3_TILE];
    auto t1    = wBase[12 * E3_TILE];
    auto xMask = wBase[13 * E3_TILE];

    GlobalTensor<float> lszz_g, lsyy_g, lsxx_g, lszy_g, lszx_g, lsyx_g;
    GlobalTensor<float> ezz_g, eyy_g, exx_g, ezy_g, ezx_g, eyx_g;
    GlobalTensor<float> glamb_g, gmu_g, gmuzy_g, gmuzx_g, gmuyx_g;
    lszz_g.SetGlobalBuffer((__gm__ float*)lszz_gm);
    lsyy_g.SetGlobalBuffer((__gm__ float*)lsyy_gm);
    lsxx_g.SetGlobalBuffer((__gm__ float*)lsxx_gm);
    lszy_g.SetGlobalBuffer((__gm__ float*)lszy_gm);
    lszx_g.SetGlobalBuffer((__gm__ float*)lszx_gm);
    lsyx_g.SetGlobalBuffer((__gm__ float*)lsyx_gm);
    ezz_g.SetGlobalBuffer((__gm__ float*)ezz_gm);
    eyy_g.SetGlobalBuffer((__gm__ float*)eyy_gm);
    exx_g.SetGlobalBuffer((__gm__ float*)exx_gm);
    ezy_g.SetGlobalBuffer((__gm__ float*)ezy_gm);
    ezx_g.SetGlobalBuffer((__gm__ float*)ezx_gm);
    eyx_g.SetGlobalBuffer((__gm__ float*)eyx_gm);
    glamb_g.SetGlobalBuffer((__gm__ float*)glamb_gm);
    gmu_g.SetGlobalBuffer((__gm__ float*)gmu_gm);
    gmuzy_g.SetGlobalBuffer((__gm__ float*)gmuzy_gm);
    gmuzx_g.SetGlobalBuffer((__gm__ float*)gmuzx_gm);
    gmuyx_g.SetGlobalBuffer((__gm__ float*)gmuyx_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) { aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx); lastMaskX0 = 0; lastMaskW = pitch; }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) { aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx); lastMaskX0 = loc.x0; lastMaskW = w; }

        Duplicate(accL, 0.0f, n);
        Duplicate(accM, 0.0f, n);
        Duplicate(accZY, 0.0f, n);
        Duplicate(accZX, 0.0f, n);
        Duplicate(accYX, 0.0f, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        for (int32_t s = 0; s < shots; ++s) {
            int64_t sp = int64_t(s) * vol + matPos;
            aw_load_span(a0, lszz_g, sp, loc.rows, w, pitch);
            aw_load_span(a1, lsyy_g, sp, loc.rows, w, pitch);
            aw_load_span(a2, lsxx_g, sp, loc.rows, w, pitch);
            aw_load_span(b0, ezz_g, sp, loc.rows, w, pitch);
            aw_load_span(b1, eyy_g, sp, loc.rows, w, pitch);
            aw_load_span(b2, exx_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Mul(t0, a0, b0, n);
            Mul(t1, a1, b1, n);
            PipeBarrier<PIPE_V>();
            Add(t0, t0, t1, n);
            Mul(t1, a2, b2, n);
            PipeBarrier<PIPE_V>();
            Add(t0, t0, t1, n);
            PipeBarrier<PIPE_V>();
            Add(accM, accM, t0, n);

            Add(t0, a0, a1, n);
            Add(t1, b0, b1, n);
            PipeBarrier<PIPE_V>();
            Add(t0, t0, a2, n);
            Add(t1, t1, b2, n);
            PipeBarrier<PIPE_V>();
            Mul(t0, t0, t1, n);
            PipeBarrier<PIPE_V>();
            Add(accL, accL, t0, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            aw_load_span(a0, lszy_g, sp, loc.rows, w, pitch);
            aw_load_span(a1, lszx_g, sp, loc.rows, w, pitch);
            aw_load_span(a2, lsyx_g, sp, loc.rows, w, pitch);
            aw_load_span(b0, ezy_g, sp, loc.rows, w, pitch);
            aw_load_span(b1, ezx_g, sp, loc.rows, w, pitch);
            aw_load_span(b2, eyx_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Mul(t0, a0, b0, n);
            Mul(t1, a1, b1, n);
            PipeBarrier<PIPE_V>();
            Add(accZY, accZY, t0, n);
            Add(accZX, accZX, t1, n);
            Mul(t0, a2, b2, n);
            PipeBarrier<PIPE_V>();
            Add(accYX, accYX, t0, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        Muls(accL, accL, dt, n);
        Muls(accM, accM, 2.0f * dt, n);
        Muls(accZY, accZY, dt, n);
        Muls(accZX, accZX, dt, n);
        Muls(accYX, accYX, dt, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(accL, accL, xMask, n);
            Mul(accM, accM, xMask, n);
            Mul(accZY, accZY, xMask, n);
            Mul(accZX, accZX, xMask, n);
            Mul(accYX, accYX, xMask, n);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span(a0, glamb_g, matPos, loc.rows, w, pitch);
        aw_load_span(a1, gmu_g, matPos, loc.rows, w, pitch);
        aw_load_span(a2, gmuzy_g, matPos, loc.rows, w, pitch);
        aw_load_span(b0, gmuzx_g, matPos, loc.rows, w, pitch);
        aw_load_span(b1, gmuyx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(a0, a0, accL, n);
        Add(a1, a1, accM, n);
        Add(a2, a2, accZY, n);
        Add(b0, b0, accZX, n);
        Add(b1, b1, accYX, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(glamb_g, a0, matPos, loc.rows, w, pitch);
        aw_store_span(gmu_g, a1, matPos, loc.rows, w, pitch);
        aw_store_span(gmuzy_g, a2, matPos, loc.rows, w, pitch);
        aw_store_span(gmuzx_g, b0, matPos, loc.rows, w, pitch);
        aw_store_span(gmuyx_g, b1, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward stress gather into lvz, lvy, lvx (48-core vectorized)
// lvz += -D+_z(t_ezz) - D-_y(t_ezy) - D-_x(t_ezx)
// lvy += -D-_z(t_ezy) - D+_y(t_eyy) - D-_x(t_eyx)
// lvx += -D-_z(t_ezx) - D-_y(t_eyx) - D+_x(t_exx)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_bwd_s_gather_kernel(
    GM_ADDR lvz_gm, GM_ADDR lvy_gm, GM_ADDR lvx_gm,
    GM_ADDR tezz_gm, GM_ADDR teyy_gm, GM_ADDR texx_gm,
    GM_ADDR tezy_gm, GM_ADDR tezx_gm, GM_ADDR teyx_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    float inv_dz, float inv_dy, float inv_dx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4, activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * activeZ * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 2 * E3_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 9 * E3_TILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto zyWin   = winBase[0 * E3_WIN];
    auto yxWin   = winBase[1 * E3_WIN];
    auto wBase   = workBuf.Get<float>();
    auto lv      = wBase[0 * E3_TILE];
    auto acc     = wBase[1 * E3_TILE];
    auto s0      = wBase[2 * E3_TILE];
    auto sA      = wBase[3 * E3_TILE];
    auto sB      = wBase[4 * E3_TILE];
    auto sC      = wBase[5 * E3_TILE];
    auto d1      = wBase[6 * E3_TILE];
    auto d2      = wBase[7 * E3_TILE];
    auto xMask   = wBase[8 * E3_TILE];

    GlobalTensor<float> lvz_g, lvy_g, lvx_g, tezz_g, teyy_g, texx_g, tezy_g, tezx_g, teyx_g;
    lvz_g.SetGlobalBuffer((__gm__ float*)lvz_gm);
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    lvx_g.SetGlobalBuffer((__gm__ float*)lvx_gm);
    tezz_g.SetGlobalBuffer((__gm__ float*)tezz_gm);
    teyy_g.SetGlobalBuffer((__gm__ float*)teyy_gm);
    texx_g.SetGlobalBuffer((__gm__ float*)texx_gm);
    tezy_g.SetGlobalBuffer((__gm__ float*)tezy_gm);
    tezx_g.SetGlobalBuffer((__gm__ float*)tezx_gm);
    teyx_g.SetGlobalBuffer((__gm__ float*)teyx_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) { aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx); lastMaskX0 = 0; lastMaskW = pitch; }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) { aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx); lastMaskX0 = loc.x0; lastMaskW = w; }

        aw_load_span(zyWin, tezy_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(yxWin, teyx_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);

        // 1) lvz += -D+_z(tezz) - D-_y(tezy) - D-_x(tezx)
        aw_load_span(s0, tezz_g, pos, loc.rows, w, pitch);
        aw_load_span(sA, tezz_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sB, tezz_g, pos + 2 * zStride, loc.rows, w, pitch);
        aw_load_span(sC, tezz_g, pos - zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_4(acc, d2, s0, sA, sB, sC, n, -inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dm_y(d1, d2, zyWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, d1, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span(s0, tezx_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA, tezx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, tezx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, tezx_g, pos - 2, loc.rows, w, pitch);
        aw_load_span(lv, lvz_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dm_4(d1, d2, s0, sA, sB, sC, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, d1, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(acc, acc, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(lv, lv, acc, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lvz_g, lv, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) lvy += -D-_z(tezy) - D+_y(teyy) - D-_x(teyx)
        aw_load_span(sA, tezy_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(sB, tezy_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sC, tezy_g, pos - 2 * zStride, loc.rows, w, pitch);
        aw_load_span_unaligned(d1, teyx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(d2, teyx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(s0, teyx_g, pos - 2, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dm_4(acc, lv, zyWin[2 * w], sA, sB, sC, n, -inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dm_4(lv, sA, yxWin[2 * w], d1, d2, s0, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, lv, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span(zyWin, teyy_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(lv, lvy_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_y(d1, d2, zyWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, d1, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(acc, acc, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(lv, lv, acc, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lvy_g, lv, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 3) lvx += -D-_z(tezx) - D-_y(teyx) - D+_x(texx)
        aw_load_span(s0, tezx_g, pos, loc.rows, w, pitch);
        aw_load_span(sA, tezx_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(sB, tezx_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sC, tezx_g, pos - 2 * zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dm_4(acc, d2, s0, sA, sB, sC, n, -inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dm_y(d1, d2, yxWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, d1, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span(s0, texx_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA, texx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, texx_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, texx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(lv, lvx_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_4(d1, d2, s0, sA, sB, sC, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, d1, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(acc, acc, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(lv, lv, acc, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lvx_g, lv, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward velocity prep: damp lv* in-place and write t_fz, t_fy, t_fx
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_bwd_v_prep_kernel(
    GM_ADDR lvz_gm, GM_ADDR lvy_gm, GM_ADDR lvx_gm,
    GM_ADDR bz_gm, GM_ADDR by_gm, GM_ADDR bx_gm,
    GM_ADDR dz_p_gm, GM_ADDR dy_p_gm, GM_ADDR dx_p_gm,
    GM_ADDR tfz_gm, GM_ADDR tfy_gm, GM_ADDR tfx_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    int32_t pz0, int32_t pz1, int32_t py0, int32_t py1, int32_t px0, int32_t px1,
    float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4, activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * activeZ * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 11 * E3_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto v0    = wBase[0 * E3_TILE];
    auto v1    = wBase[1 * E3_TILE];
    auto v2    = wBase[2 * E3_TILE];
    auto m0    = wBase[3 * E3_TILE];
    auto m1    = wBase[4 * E3_TILE];
    auto m2    = wBase[5 * E3_TILE];
    auto o0    = wBase[6 * E3_TILE];
    auto o1    = wBase[7 * E3_TILE];
    auto o2    = wBase[8 * E3_TILE];
    auto dTile = wBase[9 * E3_TILE];
    auto xMask = wBase[10 * E3_TILE];

    GlobalTensor<float> lvz_g, lvy_g, lvx_g, bz_g, by_g, bx_g, dzp_g, dyp_g, dxp_g, tfz_g, tfy_g, tfx_g;
    lvz_g.SetGlobalBuffer((__gm__ float*)lvz_gm);
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    lvx_g.SetGlobalBuffer((__gm__ float*)lvx_gm);
    bz_g.SetGlobalBuffer((__gm__ float*)bz_gm);
    by_g.SetGlobalBuffer((__gm__ float*)by_gm);
    bx_g.SetGlobalBuffer((__gm__ float*)bx_gm);
    dzp_g.SetGlobalBuffer((__gm__ float*)dz_p_gm);
    dyp_g.SetGlobalBuffer((__gm__ float*)dy_p_gm);
    dxp_g.SetGlobalBuffer((__gm__ float*)dx_p_gm);
    tfz_g.SetGlobalBuffer((__gm__ float*)tfz_gm);
    tfy_g.SetGlobalBuffer((__gm__ float*)tfy_gm);
    tfx_g.SetGlobalBuffer((__gm__ float*)tfx_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) { aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx); lastMaskX0 = 0; lastMaskW = pitch; }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        bool inPml = (loc.z < pz0 || loc.z >= lz - pz1 || loc.y < py0 || loc.y + loc.rows > ly - py1 || loc.x0 < px0 || loc.x0 + w > lx - px1);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) { aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx); lastMaskX0 = loc.x0; lastMaskW = w; }

        aw_load_span(v0, lvz_g, pos, loc.rows, w, pitch);
        aw_load_span(v1, lvy_g, pos, loc.rows, w, pitch);
        aw_load_span(v2, lvx_g, pos, loc.rows, w, pitch);
        aw_load_span(m0, bz_g, matPos, loc.rows, w, pitch);
        aw_load_span(m1, by_g, matPos, loc.rows, w, pitch);
        aw_load_span(m2, bx_g, matPos, loc.rows, w, pitch);
        if (inPml) DataCopy(o0, dxp_g[loc.x0], w);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (inPml) {
            aw_e3_build_damp(dTile, o0, dzp_g, dyp_g, loc.z, loc.y, loc.rows, w);
            Mul(v0, v0, dTile, n);
            Mul(v1, v1, dTile, n);
            Mul(v2, v2, dTile, n);
            PipeBarrier<PIPE_V>();
        }
        if (needMask) {
            Mul(v0, v0, xMask, n);
            Mul(v1, v1, xMask, n);
            Mul(v2, v2, xMask, n);
            PipeBarrier<PIPE_V>();
        }
        Mul(o0, m0, v0, n);
        Mul(o1, m1, v1, n);
        Mul(o2, m2, v2, n);
        PipeBarrier<PIPE_V>();
        Muls(o0, o0, dt, n);
        Muls(o1, o1, dt, n);
        Muls(o2, o2, dt, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (inPml) {
            aw_store_span(lvz_g, v0, pos, loc.rows, w, pitch);
            aw_store_span(lvy_g, v1, pos, loc.rows, w, pitch);
            aw_store_span(lvx_g, v2, pos, loc.rows, w, pitch);
        }
        aw_store_span(tfz_g, o0, pos, loc.rows, w, pitch);
        aw_store_span(tfy_g, o1, pos, loc.rows, w, pitch);
        aw_store_span(tfx_g, o2, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward velocity gradient accumulation (g_bz, g_by, g_bx): 48-core vec
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_bwd_v_grad_kernel(
    GM_ADDR lvz_gm, GM_ADDR lvy_gm, GM_ADDR lvx_gm,
    GM_ADDR fz_gm, GM_ADDR fy_gm, GM_ADDR fx_gm,
    GM_ADDR gbz_gm, GM_ADDR gby_gm, GM_ADDR gbx_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4, activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(activeZ) * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 12 * E3_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto accZ  = wBase[0 * E3_TILE];
    auto accY  = wBase[1 * E3_TILE];
    auto accX  = wBase[2 * E3_TILE];
    auto a0    = wBase[3 * E3_TILE];
    auto a1    = wBase[4 * E3_TILE];
    auto a2    = wBase[5 * E3_TILE];
    auto b0    = wBase[6 * E3_TILE];
    auto b1    = wBase[7 * E3_TILE];
    auto b2    = wBase[8 * E3_TILE];
    auto t0    = wBase[9 * E3_TILE];
    auto t1    = wBase[10 * E3_TILE];
    auto xMask = wBase[11 * E3_TILE];

    GlobalTensor<float> lvz_g, lvy_g, lvx_g, fz_g, fy_g, fx_g, gbz_g, gby_g, gbx_g;
    lvz_g.SetGlobalBuffer((__gm__ float*)lvz_gm);
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    lvx_g.SetGlobalBuffer((__gm__ float*)lvx_gm);
    fz_g.SetGlobalBuffer((__gm__ float*)fz_gm);
    fy_g.SetGlobalBuffer((__gm__ float*)fy_gm);
    fx_g.SetGlobalBuffer((__gm__ float*)fx_gm);
    gbz_g.SetGlobalBuffer((__gm__ float*)gbz_gm);
    gby_g.SetGlobalBuffer((__gm__ float*)gby_gm);
    gbx_g.SetGlobalBuffer((__gm__ float*)gbx_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) { aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx); lastMaskX0 = 0; lastMaskW = pitch; }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) { aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx); lastMaskX0 = loc.x0; lastMaskW = w; }

        Duplicate(accZ, 0.0f, n);
        Duplicate(accY, 0.0f, n);
        Duplicate(accX, 0.0f, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        for (int32_t s = 0; s < shots; ++s) {
            int64_t sp = int64_t(s) * vol + matPos;
            aw_load_span(a0, lvz_g, sp, loc.rows, w, pitch);
            aw_load_span(a1, lvy_g, sp, loc.rows, w, pitch);
            aw_load_span(a2, lvx_g, sp, loc.rows, w, pitch);
            aw_load_span(b0, fz_g, sp, loc.rows, w, pitch);
            aw_load_span(b1, fy_g, sp, loc.rows, w, pitch);
            aw_load_span(b2, fx_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(t0, a0, b0, n);
            Mul(t1, a1, b1, n);
            PipeBarrier<PIPE_V>();
            Add(accZ, accZ, t0, n);
            Add(accY, accY, t1, n);
            Mul(t0, a2, b2, n);
            PipeBarrier<PIPE_V>();
            Add(accX, accX, t0, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        Muls(accZ, accZ, dt, n);
        Muls(accY, accY, dt, n);
        Muls(accX, accX, dt, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(accZ, accZ, xMask, n);
            Mul(accY, accY, xMask, n);
            Mul(accX, accX, xMask, n);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span(a0, gbz_g, matPos, loc.rows, w, pitch);
        aw_load_span(a1, gby_g, matPos, loc.rows, w, pitch);
        aw_load_span(a2, gbx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(a0, a0, accZ, n);
        Add(a1, a1, accY, n);
        Add(a2, a2, accX, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(gbz_g, a0, matPos, loc.rows, w, pitch);
        aw_store_span(gby_g, a1, matPos, loc.rows, w, pitch);
        aw_store_span(gbx_g, a2, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward velocity gather into lszz, lsyy, lsxx, lszy, lszx, lsyx (48-core)
// lszz += -D-_z(tfz); lsyy += -D-_y(tfy); lsxx += -D-_x(tfx)
// lszy += -D+_z(tfy) - D+_y(tfz); lszx += -D+_z(tfx) - D+_x(tfz); lsyx += -D+_y(tfx) - D+_x(tfy)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e3_bwd_v_gather_kernel(
    GM_ADDR lszz_gm, GM_ADDR lsyy_gm, GM_ADDR lsxx_gm,
    GM_ADDR lszy_gm, GM_ADDR lszx_gm, GM_ADDR lsyx_gm,
    GM_ADDR tfz_gm, GM_ADDR tfy_gm, GM_ADDR tfx_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    float inv_dz, float inv_dy, float inv_dx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 4, activeY = ly - 4;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E3_TILE, E3_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * activeZ * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 3 * E3_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 8 * E3_TILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto fzWin   = winBase[0 * E3_WIN];
    auto fyWin   = winBase[1 * E3_WIN];
    auto fxWin   = winBase[2 * E3_WIN];
    auto wBase   = workBuf.Get<float>();
    auto ls      = wBase[0 * E3_TILE];
    auto d1      = wBase[1 * E3_TILE];
    auto d2      = wBase[2 * E3_TILE];
    auto tmp     = wBase[3 * E3_TILE];
    auto sA      = wBase[4 * E3_TILE];
    auto sB      = wBase[5 * E3_TILE];
    auto sC      = wBase[6 * E3_TILE];
    auto xMask   = wBase[7 * E3_TILE];

    GlobalTensor<float> lszz_g, lsyy_g, lsxx_g, lszy_g, lszx_g, lsyx_g, tfz_g, tfy_g, tfx_g;
    lszz_g.SetGlobalBuffer((__gm__ float*)lszz_gm);
    lsyy_g.SetGlobalBuffer((__gm__ float*)lsyy_gm);
    lsxx_g.SetGlobalBuffer((__gm__ float*)lsxx_gm);
    lszy_g.SetGlobalBuffer((__gm__ float*)lszy_gm);
    lszx_g.SetGlobalBuffer((__gm__ float*)lszx_gm);
    lsyx_g.SetGlobalBuffer((__gm__ float*)lsyx_gm);
    tfz_g.SetGlobalBuffer((__gm__ float*)tfz_gm);
    tfy_g.SetGlobalBuffer((__gm__ float*)tfy_gm);
    tfx_g.SetGlobalBuffer((__gm__ float*)tfx_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) { aw_e3_build_xmask(xMask, chunkRows, pitch, 0, lx); lastMaskX0 = 0; lastMaskW = pitch; }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 2, 2, ly - 2, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) { aw_e3_build_xmask(xMask, chunkRows, w, loc.x0, lx); lastMaskX0 = loc.x0; lastMaskW = w; }

        aw_load_span(fzWin, tfz_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(fyWin, tfy_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(fxWin, tfx_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);

        // 1) lszz += -D-_z(tfz)
        aw_load_span(sA, tfz_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(sB, tfz_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sC, tfz_g, pos - 2 * zStride, loc.rows, w, pitch);
        aw_load_span(ls, lszz_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dm_4(d1, tmp, fzWin[2 * w], sA, sB, sC, n, -inv_dz);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(d1, d1, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lszz_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) lsyy += -D-_y(tfy)
        aw_load_span(ls, lsyy_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dm_y(d1, tmp, fyWin, w, n, -inv_dy);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(d1, d1, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lsyy_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 3) lsxx += -D-_x(tfx)
        aw_load_span_unaligned(sA, tfx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, tfx_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, tfx_g, pos - 2, loc.rows, w, pitch);
        aw_load_span(ls, lsxx_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dm_4(d1, tmp, fxWin[2 * w], sA, sB, sC, n, -inv_dx);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(d1, d1, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lsxx_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 4) lszy += -D+_z(tfy) - D+_y(tfz)
        aw_load_span(sA, tfy_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sB, tfy_g, pos + 2 * zStride, loc.rows, w, pitch);
        aw_load_span(sC, tfy_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span(ls, lszy_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_4(d1, tmp, fyWin[2 * w], sA, sB, sC, n, -inv_dz);
        PipeBarrier<PIPE_V>();
        aw_e3_dp_y(d2, tmp, fzWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        Add(d1, d1, d2, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(d1, d1, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lszy_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 5) lszx += -D+_z(tfx) - D+_x(tfz)
        aw_load_span(sA, tfx_g, pos + zStride, loc.rows, w, pitch);
        aw_load_span(sB, tfx_g, pos + 2 * zStride, loc.rows, w, pitch);
        aw_load_span(sC, tfx_g, pos - zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_4(d1, tmp, fxWin[2 * w], sA, sB, sC, n, -inv_dz);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span_unaligned(sA, tfz_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, tfz_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, tfz_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(ls, lszx_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_4(d2, tmp, fzWin[2 * w], sA, sB, sC, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(d1, d1, d2, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(d1, d1, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lszx_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 6) lsyx += -D+_y(tfx) - D+_x(tfy)
        aw_load_span_unaligned(sA, tfy_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, tfy_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, tfy_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(ls, lsyx_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e3_dp_y(d1, tmp, fxWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        aw_e3_dp_4(d2, tmp, fyWin[2 * w], sA, sB, sC, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(d1, d1, d2, n);
        if (needMask) { PipeBarrier<PIPE_V>(); Mul(d1, d1, xMask, n); }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lsyx_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
