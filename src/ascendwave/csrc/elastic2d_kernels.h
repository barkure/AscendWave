#pragma once

#include <kernel_operator.h>
#include <cstdint>
using namespace AscendC;
#include "ub_tile_copy.h"

namespace {

#ifdef AW_ARCH_DAV3510
constexpr int32_t E2_TILE = 2560;
constexpr int32_t E2_WIN  = 3584;
#else
constexpr int32_t E2_TILE = 2048;
constexpr int32_t E2_WIN  = 3072;
#endif
constexpr float E2_C1 = 9.0f / 8.0f;
constexpr float E2_C2 = -1.0f / 24.0f;

__aicore__ inline void aw_e2_copy_in(LocalTensor<float> dst, GlobalTensor<float> src, int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(dst, src, cp, pad);
}

__aicore__ inline void aw_e2_copy_out(GlobalTensor<float> dst, LocalTensor<float> src, int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPad(dst, src, cp);
}

__aicore__ inline void aw_e2_build_xmask(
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

// Compute D+_y from win (rows+4 starting at y-2):
// (C1*(win[y+1] - win[y]) + C2*(win[y+2] - win[y-1])) * inv_dy
__aicore__ inline void aw_e2_dp_y(
    LocalTensor<float>& out, LocalTensor<float>& tmp, LocalTensor<float>& win, int w, int n, float inv_dy) {
    Sub(out, win[3 * w], win[2 * w], n);
    Sub(tmp, win[4 * w], win[1 * w], n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E2_C1 * inv_dy, n);
    Muls(tmp, tmp, E2_C2 * inv_dy, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

// Compute D-_y from win (rows+4 starting at y-2):
// (C1*(win[y] - win[y-1]) + C2*(win[y+1] - win[y-2])) * inv_dy
__aicore__ inline void aw_e2_dm_y(
    LocalTensor<float>& out, LocalTensor<float>& tmp, LocalTensor<float>& win, int w, int n, float inv_dy) {
    Sub(out, win[2 * w], win[1 * w], n);
    Sub(tmp, win[3 * w], win[0 * w], n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E2_C1 * inv_dy, n);
    Muls(tmp, tmp, E2_C2 * inv_dy, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

// Compute D+_x from s0, sR1, sR2, sL1:
// (C1*(sR1 - s0) + C2*(sR2 - sL1)) * inv_dx
__aicore__ inline void aw_e2_dp_x(
    LocalTensor<float> out, LocalTensor<float> tmp,
    LocalTensor<float> s0, LocalTensor<float> sR1, LocalTensor<float> sR2, LocalTensor<float> sL1,
    int n, float inv_dx) {
    Sub(out, sR1, s0, n);
    Sub(tmp, sR2, sL1, n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E2_C1 * inv_dx, n);
    Muls(tmp, tmp, E2_C2 * inv_dx, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

// Compute D-_x from s0, sL1, sR1, sL2:
// (C1*(s0 - sL1) + C2*(sR1 - sL2)) * inv_dx
__aicore__ inline void aw_e2_dm_x(
    LocalTensor<float> out, LocalTensor<float> tmp,
    LocalTensor<float> s0, LocalTensor<float> sL1, LocalTensor<float> sR1, LocalTensor<float> sL2,
    int n, float inv_dx) {
    Sub(out, s0, sL1, n);
    Sub(tmp, sR1, sL2, n);
    PipeBarrier<PIPE_V>();
    Muls(out, out, E2_C1 * inv_dx, n);
    Muls(tmp, tmp, E2_C2 * inv_dx, n);
    PipeBarrier<PIPE_V>();
    Add(out, out, tmp, n);
}

__aicore__ inline void aw_e2_push_seg(
    int* segX0, int* segW, int& nSegs, int& maxSegW,
    int xStart, int xEnd, int maxW) {
    if (xEnd <= xStart) return;
    for (int x = xStart; x < xEnd; x += maxW) {
        int w = (x + maxW <= xEnd) ? maxW : (xEnd - x);
        if (nSegs < 32) {
            segX0[nSegs] = x;
            segW[nSegs] = w;
            if (w > maxSegW) maxSegW = w;
            ++nSegs;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Forward velocity update (vy, vx): 48-core pure-interior / PML split + pipeline
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_fwd_v_kernel(
    GM_ADDR vy_gm, GM_ADDR vx_gm,
    GM_ADDR syy_gm, GM_ADDR sxx_gm, GM_ADDR sxy_gm,
    GM_ADDR p_syy_y_gm, GM_ADDR p_sxy_x_gm, GM_ADDR p_sxy_y_gm, GM_ADDR p_sxx_x_gm,
    GM_ADDR by_gm, GM_ADDR bx_gm,
    GM_ADDR by_c_gm, GM_ADDR ay_c_gm, GM_ADDR bx_c_gm, GM_ADDR ax_c_gm,
    GM_ADDR fy_hist_gm, GM_ADDR fx_hist_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx,
    int32_t pml_y0, int32_t pml_y1, int32_t pml_x0, int32_t pml_x1,
    float inv_dy, float inv_dx, float dt, int32_t save_hist) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;

    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    int64_t plane = int64_t(ny) * pitch;

    int xIntLo = ((pml_x0 > 2 ? pml_x0 : 2) + 7) & ~7;
    int xIntHi = (lx - (pml_x1 > 2 ? pml_x1 : 2)) & ~7;
    bool hasSplit = (xIntHi - xIntLo >= 64);

    int intX0[32], intW[32], pmlX0[32], pmlW[32];
    int nInt = 0, maxIntW = 0, nPml = 0, maxPmlW = 0;
    if (hasSplit) {
        aw_e2_push_seg(intX0, intW, nInt, maxIntW, xIntLo, xIntHi, 256);
        aw_e2_push_seg(pmlX0, pmlW, nPml, maxPmlW, 0, xIntLo, 256);
        aw_e2_push_seg(pmlX0, pmlW, nPml, maxPmlW, xIntHi, pitch, 256);
    } else {
        aw_e2_push_seg(pmlX0, pmlW, nPml, maxPmlW, 0, pitch, 256);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 2 * E2_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 14 * E2_TILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto syyWin  = winBase[0 * E2_WIN];
    auto sxyWin  = winBase[1 * E2_WIN];
    auto wBase   = workBuf.Get<float>();
    auto v0      = wBase[0 * E2_TILE];
    auto v1      = wBase[1 * E2_TILE];
    auto p1      = wBase[2 * E2_TILE];
    auto p2      = wBase[3 * E2_TILE];
    auto mat0    = wBase[4 * E2_TILE];
    auto mat1    = wBase[5 * E2_TILE];
    auto s0      = wBase[6 * E2_TILE];
    auto sA      = wBase[7 * E2_TILE];
    auto sB      = wBase[8 * E2_TILE];
    auto sC      = wBase[9 * E2_TILE];
    auto d1      = wBase[10 * E2_TILE];
    auto d2      = wBase[11 * E2_TILE];
    auto bxC     = wBase[12 * E2_TILE];
    auto xMask   = wBase[13 * E2_TILE];

    GlobalTensor<float> vy_g, vx_g, syy_g, sxx_g, sxy_g;
    GlobalTensor<float> psyy_g, psxyx_g, psxyy_g, psxxx_g;
    GlobalTensor<float> by_g, bx_g, byc_g, ayc_g, bxc_g, axc_g, fyh_g, fxh_g;
    vy_g.SetGlobalBuffer((__gm__ float*)vy_gm);
    vx_g.SetGlobalBuffer((__gm__ float*)vx_gm);
    syy_g.SetGlobalBuffer((__gm__ float*)syy_gm);
    sxx_g.SetGlobalBuffer((__gm__ float*)sxx_gm);
    sxy_g.SetGlobalBuffer((__gm__ float*)sxy_gm);
    psyy_g.SetGlobalBuffer((__gm__ float*)p_syy_y_gm);
    psxyx_g.SetGlobalBuffer((__gm__ float*)p_sxy_x_gm);
    psxyy_g.SetGlobalBuffer((__gm__ float*)p_sxy_y_gm);
    psxxx_g.SetGlobalBuffer((__gm__ float*)p_sxx_x_gm);
    by_g.SetGlobalBuffer((__gm__ float*)by_gm);
    bx_g.SetGlobalBuffer((__gm__ float*)bx_gm);
    byc_g.SetGlobalBuffer((__gm__ float*)by_c_gm);
    ayc_g.SetGlobalBuffer((__gm__ float*)ay_c_gm);
    bxc_g.SetGlobalBuffer((__gm__ float*)bx_c_gm);
    axc_g.SetGlobalBuffer((__gm__ float*)ax_c_gm);
    if (save_hist) {
        fyh_g.SetGlobalBuffer((__gm__ float*)fy_hist_gm);
        fxh_g.SetGlobalBuffer((__gm__ float*)fx_hist_gm);
    }

    // Pass 1: Pure X-interior (all 48 cores balanced on equal ~256-col x 8-row tiles)
    if (nInt > 0 && maxIntW >= 8) {
        int maxRows = aw_span_rows(maxIntW, 4, E2_TILE, E2_WIN);
        int yChunks = (activeY + maxRows - 1) / maxRows;
        int chunkRows = (activeY + yChunks - 1) / yChunks;
        int64_t totalTasks = int64_t(shots) * yChunks * nInt;
        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            int seg = static_cast<int>(task % nInt);
            int64_t tmpT = task / nInt;
            int yChunk = static_cast<int>(tmpT % yChunks);
            int64_t shot = tmpT / yChunks;
            int y0 = 2 + yChunk * chunkRows;
            int rows = (ly - 2 - y0) < chunkRows ? (ly - 2 - y0) : chunkRows;
            int x0 = intX0[seg];
            int w = intW[seg];
            int n = rows * w;
            int64_t matPos = int64_t(y0) * pitch + x0;
            int64_t pos = shot * plane + matPos;
            bool yInPml = (y0 < pml_y0 || y0 + rows > ly - pml_y1);

            if (!yInPml) {
                aw_load_span(syyWin, syy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span(sxyWin, sxy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span_unaligned(sA, sxy_g, pos - 1, rows, w, pitch);
                aw_load_span_unaligned(sB, sxy_g, pos + 1, rows, w, pitch);
                aw_load_span_unaligned(sC, sxy_g, pos - 2, rows, w, pitch);
                aw_load_span(v0, vy_g, pos, rows, w, pitch);
                aw_load_span(mat0, by_g, matPos, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                aw_load_span(v1, vx_g, pos, rows, w, pitch);
                aw_load_span(mat1, bx_g, matPos, rows, w, pitch);
                aw_load_span(p1, sxx_g, pos, rows, w, pitch);
                aw_load_span_unaligned(p2, sxx_g, pos + 1, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                aw_e2_dp_y(d1, s0, syyWin, w, n, inv_dy);
                aw_e2_dm_x(d2, s0, sxyWin[2 * w], sA, sB, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, d2, n);
                PipeBarrier<PIPE_V>();
                Mul(d2, mat0, d1, n);
                PipeBarrier<PIPE_V>();
                Muls(d2, d2, dt, n);
                PipeBarrier<PIPE_V>();
                Add(v0, v0, d2, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(vy_g, v0, pos, rows, w, pitch);
                if (save_hist) aw_store_span(fyh_g, d1, pos, rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                aw_load_span_unaligned(sB, sxx_g, pos + 2, rows, w, pitch);
                aw_load_span_unaligned(sC, sxx_g, pos - 1, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if (save_hist) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                aw_e2_dm_y(d1, s0, sxyWin, w, n, inv_dy);
                aw_e2_dp_x(d2, s0, p1, p2, sB, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, d2, n);
                PipeBarrier<PIPE_V>();
                Mul(d2, mat1, d1, n);
                PipeBarrier<PIPE_V>();
                Muls(d2, d2, dt, n);
                PipeBarrier<PIPE_V>();
                Add(v1, v1, d2, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                aw_store_span(vx_g, v1, pos, rows, w, pitch);
                if (save_hist) aw_store_span(fxh_g, d1, pos, rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            } else {
                // Y-PML only (no X-PML, no xMask)
                aw_load_span(syyWin, syy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span(sxyWin, sxy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span_unaligned(sA, sxy_g, pos - 1, rows, w, pitch);
                aw_load_span_unaligned(sB, sxy_g, pos + 1, rows, w, pitch);
                aw_load_span_unaligned(sC, sxy_g, pos - 2, rows, w, pitch);
                aw_load_span(v0, vy_g, pos, rows, w, pitch);
                aw_load_span(p1, psyy_g, pos, rows, w, pitch);
                aw_load_span(mat0, by_g, matPos, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                aw_e2_dp_y(d1, s0, syyWin, w, n, inv_dy);
                aw_e2_dm_x(d2, s0, sxyWin[2 * w], sA, sB, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(s0[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, s0, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, d2, n);
                PipeBarrier<PIPE_V>();
                Mul(d2, mat0, d1, n);
                PipeBarrier<PIPE_V>();
                Muls(d2, d2, dt, n);
                PipeBarrier<PIPE_V>();
                Add(v0, v0, d2, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(vy_g, v0, pos, rows, w, pitch);
                aw_store_span(psyy_g, p1, pos, rows, w, pitch);
                if (save_hist) aw_store_span(fyh_g, d1, pos, rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                aw_load_span(s0, sxx_g, pos, rows, w, pitch);
                aw_load_span_unaligned(sA, sxx_g, pos + 1, rows, w, pitch);
                aw_load_span_unaligned(sB, sxx_g, pos + 2, rows, w, pitch);
                aw_load_span_unaligned(sC, sxx_g, pos - 1, rows, w, pitch);
                aw_load_span(v0, vx_g, pos, rows, w, pitch);
                aw_load_span(p1, psxyy_g, pos, rows, w, pitch);
                aw_load_span(mat0, bx_g, matPos, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                aw_e2_dm_y(d1, d2, sxyWin, w, n, inv_dy);
                PipeBarrier<PIPE_V>();
                aw_e2_dp_x(d2, s0, s0, sA, sB, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(sA[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, d2, n);
                PipeBarrier<PIPE_V>();
                Mul(d2, mat0, d1, n);
                PipeBarrier<PIPE_V>();
                Muls(d2, d2, dt, n);
                PipeBarrier<PIPE_V>();
                Add(v0, v0, d2, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(vx_g, v0, pos, rows, w, pitch);
                aw_store_span(psxyy_g, p1, pos, rows, w, pitch);
                if (save_hist) aw_store_span(fxh_g, d1, pos, rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // Pass 2: Left & right X-PML strips (all 48 cores balanced on equal narrow PML strips)
    if (nPml > 0 && maxPmlW >= 8) {
        int maxRows = aw_span_rows(maxPmlW, 4, E2_TILE, E2_WIN);
        int yChunks = (activeY + maxRows - 1) / maxRows;
        int chunkRows = (activeY + yChunks - 1) / yChunks;
        int64_t totalTasks = int64_t(shots) * yChunks * nPml;
        int lastMaskX0 = -1, lastMaskW = -1;
        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            int seg = static_cast<int>(task % nPml);
            int64_t tmpT = task / nPml;
            int yChunk = static_cast<int>(tmpT % yChunks);
            int64_t shot = tmpT / yChunks;
            int y0 = 2 + yChunk * chunkRows;
            int rows = (ly - 2 - y0) < chunkRows ? (ly - 2 - y0) : chunkRows;
            int x0 = pmlX0[seg];
            int w = pmlW[seg];
            int n = rows * w;
            int64_t matPos = int64_t(y0) * pitch + x0;
            int64_t pos = shot * plane + matPos;
            bool yInPml = (y0 < pml_y0 || y0 + rows > ly - pml_y1);
            bool xInPml = true;
            bool needMask = (x0 < 2 || x0 + w > lx - 2);
            if (needMask && (x0 != lastMaskX0 || w != lastMaskW)) {
                aw_e2_build_xmask(xMask, chunkRows, w, x0, lx);
                lastMaskX0 = x0;
                lastMaskW = w;
            }

            aw_load_span(syyWin, syy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
            aw_load_span(sxyWin, sxy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
            aw_load_span_unaligned(sA, sxy_g, pos - 1, rows, w, pitch);
            aw_load_span_unaligned(sB, sxy_g, pos + 1, rows, w, pitch);
            aw_load_span_unaligned(sC, sxy_g, pos - 2, rows, w, pitch);
            aw_load_span(v0, vy_g, pos, rows, w, pitch);
            if (yInPml) aw_load_span(p1, psyy_g, pos, rows, w, pitch);
            if (xInPml) {
                aw_load_span(p2, psxyx_g, pos, rows, w, pitch);
                DataCopy(bxC, bxc_g[x0], w);
                DataCopy(mat1, axc_g[x0], w);
            }
            aw_load_span(mat0, by_g, matPos, rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            aw_e2_dp_y(d1, s0, syyWin, w, n, inv_dy);
            aw_e2_dm_x(d2, s0, sxyWin[2 * w], sA, sB, sC, n, inv_dx);
            PipeBarrier<PIPE_V>();
            if (yInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(s0[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, s0, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
            }
            if (xInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    Mul(p2[ro], p2[ro], bxC, w);
                    Mul(s0[ro], d2[ro], mat1, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p2, p2, s0, n);
                PipeBarrier<PIPE_V>();
                Add(d2, d2, p2, n);
            }
            PipeBarrier<PIPE_V>();
            Add(d1, d1, d2, n);
            if (needMask) {
                PipeBarrier<PIPE_V>();
                Mul(d1, d1, xMask, n);
                if (yInPml) Mul(p1, p1, xMask, n);
                if (xInPml) Mul(p2, p2, xMask, n);
            }
            PipeBarrier<PIPE_V>();
            Mul(d2, mat0, d1, n);
            PipeBarrier<PIPE_V>();
            Muls(d2, d2, dt, n);
            PipeBarrier<PIPE_V>();
            Add(v0, v0, d2, n);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(vy_g, v0, pos, rows, w, pitch);
            if (yInPml) aw_store_span(psyy_g, p1, pos, rows, w, pitch);
            if (xInPml) aw_store_span(psxyx_g, p2, pos, rows, w, pitch);
            if (save_hist) aw_store_span(fyh_g, d1, pos, rows, w, pitch);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

            aw_load_span(s0, sxx_g, pos, rows, w, pitch);
            aw_load_span_unaligned(sA, sxx_g, pos + 1, rows, w, pitch);
            aw_load_span_unaligned(sB, sxx_g, pos + 2, rows, w, pitch);
            aw_load_span_unaligned(sC, sxx_g, pos - 1, rows, w, pitch);
            aw_load_span(v0, vx_g, pos, rows, w, pitch);
            if (yInPml) aw_load_span(p1, psxyy_g, pos, rows, w, pitch);
            if (xInPml) aw_load_span(p2, psxxx_g, pos, rows, w, pitch);
            aw_load_span(mat0, bx_g, matPos, rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            aw_e2_dm_y(d1, d2, sxyWin, w, n, inv_dy);
            PipeBarrier<PIPE_V>();
            aw_e2_dp_x(d2, s0, s0, sA, sB, sC, n, inv_dx);
            PipeBarrier<PIPE_V>();
            if (yInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(sA[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
            }
            if (xInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    Mul(p2[ro], p2[ro], bxC, w);
                    Mul(sA[ro], d2[ro], mat1, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p2, p2, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d2, d2, p2, n);
            }
            PipeBarrier<PIPE_V>();
            Add(d1, d1, d2, n);
            if (needMask) {
                PipeBarrier<PIPE_V>();
                Mul(d1, d1, xMask, n);
                if (yInPml) Mul(p1, p1, xMask, n);
                if (xInPml) Mul(p2, p2, xMask, n);
            }
            PipeBarrier<PIPE_V>();
            Mul(d2, mat0, d1, n);
            PipeBarrier<PIPE_V>();
            Muls(d2, d2, dt, n);
            PipeBarrier<PIPE_V>();
            Add(v0, v0, d2, n);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(vx_g, v0, pos, rows, w, pitch);
            if (yInPml) aw_store_span(psxyy_g, p1, pos, rows, w, pitch);
            if (xInPml) aw_store_span(psxxx_g, p2, pos, rows, w, pitch);
            if (save_hist) aw_store_span(fxh_g, d1, pos, rows, w, pitch);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ---------------------------------------------------------------------------
// Forward stress update (syy, sxx, sxy): 48-core pure-interior / PML split
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_fwd_s_kernel(
    GM_ADDR vy_gm, GM_ADDR vx_gm,
    GM_ADDR syy_gm, GM_ADDR sxx_gm, GM_ADDR sxy_gm,
    GM_ADDR p_vy_y_gm, GM_ADDR p_vx_x_gm, GM_ADDR p_vx_y_gm, GM_ADDR p_vy_x_gm,
    GM_ADDR lamb_gm, GM_ADDR l2m_gm, GM_ADDR muxy_gm,
    GM_ADDR by_c_gm, GM_ADDR ay_c_gm, GM_ADDR bx_c_gm, GM_ADDR ax_c_gm,
    GM_ADDR eyy_hist_gm, GM_ADDR exx_hist_gm, GM_ADDR exy_hist_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx,
    int32_t pml_y0, int32_t pml_y1, int32_t pml_x0, int32_t pml_x1,
    float inv_dy, float inv_dx, float dt, int32_t save_hist) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;

    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    int64_t plane = int64_t(ny) * pitch;

    int xIntLo = ((pml_x0 > 2 ? pml_x0 : 2) + 7) & ~7;
    int xIntHi = (lx - (pml_x1 > 2 ? pml_x1 : 2)) & ~7;
    bool hasSplit = (xIntHi - xIntLo >= 64);

    int intX0[32], intW[32], pmlX0[32], pmlW[32];
    int nInt = 0, maxIntW = 0, nPml = 0, maxPmlW = 0;
    if (hasSplit) {
        aw_e2_push_seg(intX0, intW, nInt, maxIntW, xIntLo, xIntHi, 256);
        aw_e2_push_seg(pmlX0, pmlW, nPml, maxPmlW, 0, xIntLo, 256);
        aw_e2_push_seg(pmlX0, pmlW, nPml, maxPmlW, xIntHi, pitch, 256);
    } else {
        aw_e2_push_seg(pmlX0, pmlW, nPml, maxPmlW, 0, pitch, 256);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 2 * E2_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 14 * E2_TILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto vyWin   = winBase[0 * E2_WIN];
    auto vxWin   = winBase[1 * E2_WIN];
    auto wBase   = workBuf.Get<float>();
    auto syy     = wBase[0 * E2_TILE];
    auto sxx     = wBase[1 * E2_TILE];
    auto p1      = wBase[2 * E2_TILE];
    auto p2      = wBase[3 * E2_TILE];
    auto lamb    = wBase[4 * E2_TILE];
    auto l2m     = wBase[5 * E2_TILE];
    auto sA      = wBase[6 * E2_TILE];
    auto sB      = wBase[7 * E2_TILE];
    auto sC      = wBase[8 * E2_TILE];
    auto d1      = wBase[9 * E2_TILE];
    auto d2      = wBase[10 * E2_TILE];
    auto bxC     = wBase[11 * E2_TILE];
    auto axC     = wBase[12 * E2_TILE];
    auto xMask   = wBase[13 * E2_TILE];

    GlobalTensor<float> vy_g, vx_g, syy_g, sxx_g, sxy_g;
    GlobalTensor<float> pvyy_g, pvxx_g, pvxy_g, pvyx_g;
    GlobalTensor<float> lamb_g, l2m_g, muxy_g, byc_g, ayc_g, bxc_g, axc_g;
    GlobalTensor<float> eyyh_g, exxh_g, exyh_g;
    vy_g.SetGlobalBuffer((__gm__ float*)vy_gm);
    vx_g.SetGlobalBuffer((__gm__ float*)vx_gm);
    syy_g.SetGlobalBuffer((__gm__ float*)syy_gm);
    sxx_g.SetGlobalBuffer((__gm__ float*)sxx_gm);
    sxy_g.SetGlobalBuffer((__gm__ float*)sxy_gm);
    pvyy_g.SetGlobalBuffer((__gm__ float*)p_vy_y_gm);
    pvxx_g.SetGlobalBuffer((__gm__ float*)p_vx_x_gm);
    pvxy_g.SetGlobalBuffer((__gm__ float*)p_vx_y_gm);
    pvyx_g.SetGlobalBuffer((__gm__ float*)p_vy_x_gm);
    lamb_g.SetGlobalBuffer((__gm__ float*)lamb_gm);
    l2m_g.SetGlobalBuffer((__gm__ float*)l2m_gm);
    muxy_g.SetGlobalBuffer((__gm__ float*)muxy_gm);
    byc_g.SetGlobalBuffer((__gm__ float*)by_c_gm);
    ayc_g.SetGlobalBuffer((__gm__ float*)ay_c_gm);
    bxc_g.SetGlobalBuffer((__gm__ float*)bx_c_gm);
    axc_g.SetGlobalBuffer((__gm__ float*)ax_c_gm);
    if (save_hist) {
        eyyh_g.SetGlobalBuffer((__gm__ float*)eyy_hist_gm);
        exxh_g.SetGlobalBuffer((__gm__ float*)exx_hist_gm);
        exyh_g.SetGlobalBuffer((__gm__ float*)exy_hist_gm);
    }

    // Pass 1: Pure X-interior (all 48 cores balanced on equal ~256-col x 8-row tiles)
    if (nInt > 0 && maxIntW >= 8) {
        int maxRows = aw_span_rows(maxIntW, 4, E2_TILE, E2_WIN);
        int yChunks = (activeY + maxRows - 1) / maxRows;
        int chunkRows = (activeY + yChunks - 1) / yChunks;
        int64_t totalTasks = int64_t(shots) * yChunks * nInt;
        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            int seg = static_cast<int>(task % nInt);
            int64_t tmpT = task / nInt;
            int yChunk = static_cast<int>(tmpT % yChunks);
            int64_t shot = tmpT / yChunks;
            int y0 = 2 + yChunk * chunkRows;
            int rows = (ly - 2 - y0) < chunkRows ? (ly - 2 - y0) : chunkRows;
            int x0 = intX0[seg];
            int w = intW[seg];
            int n = rows * w;
            int64_t matPos = int64_t(y0) * pitch + x0;
            int64_t pos = shot * plane + matPos;
            bool yInPml = (y0 < pml_y0 || y0 + rows > ly - pml_y1);

            if (!yInPml) {
                aw_load_span(vyWin, vy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span(vxWin, vx_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span_unaligned(sA, vx_g, pos - 1, rows, w, pitch);
                aw_load_span_unaligned(sB, vx_g, pos + 1, rows, w, pitch);
                aw_load_span_unaligned(sC, vx_g, pos - 2, rows, w, pitch);
                aw_load_span(syy, syy_g, pos, rows, w, pitch);
                aw_load_span(sxx, sxx_g, pos, rows, w, pitch);
                aw_load_span(lamb, lamb_g, matPos, rows, w, pitch);
                aw_load_span(l2m, l2m_g, matPos, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

                aw_load_span(p1, sxy_g, pos, rows, w, pitch);
                aw_load_span(p2, muxy_g, matPos, rows, w, pitch);
                aw_load_span_unaligned(bxC, vy_g, pos + 1, rows, w, pitch);
                aw_load_span_unaligned(axC, vy_g, pos + 2, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                aw_e2_dm_y(d1, d2, vyWin, w, n, inv_dy);
                PipeBarrier<PIPE_V>();
                aw_e2_dm_x(d2, sC, vxWin[2 * w], sA, sB, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();

                Mul(sA, l2m, d1, n);
                Mul(sB, lamb, d2, n);
                PipeBarrier<PIPE_V>();
                Add(sA, sA, sB, n);
                PipeBarrier<PIPE_V>();
                Muls(sA, sA, dt, n);
                PipeBarrier<PIPE_V>();
                Add(syy, syy, sA, n);

                Mul(sA, lamb, d1, n);
                Mul(sB, l2m, d2, n);
                PipeBarrier<PIPE_V>();
                Add(sA, sA, sB, n);
                PipeBarrier<PIPE_V>();
                Muls(sA, sA, dt, n);
                PipeBarrier<PIPE_V>();
                Add(sxx, sxx, sA, n);

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(syy_g, syy, pos, rows, w, pitch);
                aw_store_span(sxx_g, sxx, pos, rows, w, pitch);
                if (save_hist) {
                    aw_store_span(eyyh_g, d1, pos, rows, w, pitch);
                    aw_store_span(exxh_g, d2, pos, rows, w, pitch);
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                aw_load_span_unaligned(sC, vy_g, pos - 1, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if (save_hist) {
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                aw_e2_dp_y(d1, d2, vxWin, w, n, inv_dy);
                PipeBarrier<PIPE_V>();
                aw_e2_dp_x(d2, sC, vyWin[2 * w], bxC, axC, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, d2, n);
                PipeBarrier<PIPE_V>();
                Mul(d2, p2, d1, n);
                PipeBarrier<PIPE_V>();
                Muls(d2, d2, dt, n);
                PipeBarrier<PIPE_V>();
                Add(p1, p1, d2, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                aw_store_span(sxy_g, p1, pos, rows, w, pitch);
                if (save_hist) aw_store_span(exyh_g, d1, pos, rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            } else {
                // Y-PML only (no X-PML, no xMask)
                aw_load_span(vyWin, vy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span(vxWin, vx_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
                aw_load_span_unaligned(sA, vx_g, pos - 1, rows, w, pitch);
                aw_load_span_unaligned(sB, vx_g, pos + 1, rows, w, pitch);
                aw_load_span_unaligned(sC, vx_g, pos - 2, rows, w, pitch);
                aw_load_span(syy, syy_g, pos, rows, w, pitch);
                aw_load_span(sxx, sxx_g, pos, rows, w, pitch);
                aw_load_span(p1, pvyy_g, pos, rows, w, pitch);
                aw_load_span(lamb, lamb_g, matPos, rows, w, pitch);
                aw_load_span(l2m, l2m_g, matPos, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                aw_e2_dm_y(d1, d2, vyWin, w, n, inv_dy);
                PipeBarrier<PIPE_V>();
                aw_e2_dm_x(d2, sC, vxWin[2 * w], sA, sB, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(sA[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
                PipeBarrier<PIPE_V>();
                Mul(sA, l2m, d1, n);
                Mul(sB, lamb, d2, n);
                PipeBarrier<PIPE_V>();
                Add(sA, sA, sB, n);
                PipeBarrier<PIPE_V>();
                Muls(sA, sA, dt, n);
                PipeBarrier<PIPE_V>();
                Add(syy, syy, sA, n);

                Mul(sA, lamb, d1, n);
                Mul(sB, l2m, d2, n);
                PipeBarrier<PIPE_V>();
                Add(sA, sA, sB, n);
                PipeBarrier<PIPE_V>();
                Muls(sA, sA, dt, n);
                PipeBarrier<PIPE_V>();
                Add(sxx, sxx, sA, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(syy_g, syy, pos, rows, w, pitch);
                aw_store_span(sxx_g, sxx, pos, rows, w, pitch);
                aw_store_span(pvyy_g, p1, pos, rows, w, pitch);
                if (save_hist) {
                    aw_store_span(eyyh_g, d1, pos, rows, w, pitch);
                    aw_store_span(exxh_g, d2, pos, rows, w, pitch);
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                aw_load_span_unaligned(sA, vy_g, pos + 1, rows, w, pitch);
                aw_load_span_unaligned(sB, vy_g, pos + 2, rows, w, pitch);
                aw_load_span_unaligned(sC, vy_g, pos - 1, rows, w, pitch);
                aw_load_span(syy, sxy_g, pos, rows, w, pitch);
                aw_load_span(p1, pvxy_g, pos, rows, w, pitch);
                aw_load_span(l2m, muxy_g, matPos, rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                aw_e2_dp_y(d1, d2, vxWin, w, n, inv_dy);
                PipeBarrier<PIPE_V>();
                aw_e2_dp_x(d2, sC, vyWin[2 * w], sA, sB, sC, n, inv_dx);
                PipeBarrier<PIPE_V>();
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(sA[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, d2, n);
                PipeBarrier<PIPE_V>();
                Mul(d2, l2m, d1, n);
                PipeBarrier<PIPE_V>();
                Muls(d2, d2, dt, n);
                PipeBarrier<PIPE_V>();
                Add(syy, syy, d2, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(sxy_g, syy, pos, rows, w, pitch);
                aw_store_span(pvxy_g, p1, pos, rows, w, pitch);
                if (save_hist) aw_store_span(exyh_g, d1, pos, rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // Pass 2: Left & right X-PML strips
    if (nPml > 0 && maxPmlW >= 8) {
        int maxRows = aw_span_rows(maxPmlW, 4, E2_TILE, E2_WIN);
        int yChunks = (activeY + maxRows - 1) / maxRows;
        int chunkRows = (activeY + yChunks - 1) / yChunks;
        int64_t totalTasks = int64_t(shots) * yChunks * nPml;
        int lastMaskX0 = -1, lastMaskW = -1;
        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            int seg = static_cast<int>(task % nPml);
            int64_t tmpT = task / nPml;
            int yChunk = static_cast<int>(tmpT % yChunks);
            int64_t shot = tmpT / yChunks;
            int y0 = 2 + yChunk * chunkRows;
            int rows = (ly - 2 - y0) < chunkRows ? (ly - 2 - y0) : chunkRows;
            int x0 = pmlX0[seg];
            int w = pmlW[seg];
            int n = rows * w;
            int64_t matPos = int64_t(y0) * pitch + x0;
            int64_t pos = shot * plane + matPos;
            bool yInPml = (y0 < pml_y0 || y0 + rows > ly - pml_y1);
            bool xInPml = true;
            bool needMask = (x0 < 2 || x0 + w > lx - 2);
            if (needMask && (x0 != lastMaskX0 || w != lastMaskW)) {
                aw_e2_build_xmask(xMask, chunkRows, w, x0, lx);
                lastMaskX0 = x0;
                lastMaskW = w;
            }

            aw_load_span(vyWin, vy_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
            aw_load_span(vxWin, vx_g, pos - 2 * int64_t(pitch), rows + 4, w, pitch);
            aw_load_span_unaligned(sA, vx_g, pos - 1, rows, w, pitch);
            aw_load_span_unaligned(sB, vx_g, pos + 1, rows, w, pitch);
            aw_load_span_unaligned(sC, vx_g, pos - 2, rows, w, pitch);
            aw_load_span(syy, syy_g, pos, rows, w, pitch);
            aw_load_span(sxx, sxx_g, pos, rows, w, pitch);
            if (yInPml) aw_load_span(p1, pvyy_g, pos, rows, w, pitch);
            if (xInPml) {
                aw_load_span(p2, pvxx_g, pos, rows, w, pitch);
                DataCopy(bxC, bxc_g[x0], w);
                DataCopy(axC, axc_g[x0], w);
            }
            aw_load_span(lamb, lamb_g, matPos, rows, w, pitch);
            aw_load_span(l2m, l2m_g, matPos, rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            aw_e2_dm_y(d1, d2, vyWin, w, n, inv_dy);
            PipeBarrier<PIPE_V>();
            aw_e2_dm_x(d2, sC, vxWin[2 * w], sA, sB, sC, n, inv_dx);
            PipeBarrier<PIPE_V>();
            if (yInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(sA[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
            }
            if (xInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    Mul(p2[ro], p2[ro], bxC, w);
                    Mul(sA[ro], d2[ro], axC, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p2, p2, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d2, d2, p2, n);
            }
            if (needMask) {
                PipeBarrier<PIPE_V>();
                Mul(d1, d1, xMask, n);
                Mul(d2, d2, xMask, n);
                if (yInPml) Mul(p1, p1, xMask, n);
                if (xInPml) Mul(p2, p2, xMask, n);
            }
            PipeBarrier<PIPE_V>();
            Mul(sA, l2m, d1, n);
            Mul(sB, lamb, d2, n);
            PipeBarrier<PIPE_V>();
            Add(sA, sA, sB, n);
            PipeBarrier<PIPE_V>();
            Muls(sA, sA, dt, n);
            PipeBarrier<PIPE_V>();
            Add(syy, syy, sA, n);

            Mul(sA, lamb, d1, n);
            Mul(sB, l2m, d2, n);
            PipeBarrier<PIPE_V>();
            Add(sA, sA, sB, n);
            PipeBarrier<PIPE_V>();
            Muls(sA, sA, dt, n);
            PipeBarrier<PIPE_V>();
            Add(sxx, sxx, sA, n);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(syy_g, syy, pos, rows, w, pitch);
            aw_store_span(sxx_g, sxx, pos, rows, w, pitch);
            if (yInPml) aw_store_span(pvyy_g, p1, pos, rows, w, pitch);
            if (xInPml) aw_store_span(pvxx_g, p2, pos, rows, w, pitch);
            if (save_hist) {
                aw_store_span(eyyh_g, d1, pos, rows, w, pitch);
                aw_store_span(exxh_g, d2, pos, rows, w, pitch);
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

            aw_load_span_unaligned(sA, vy_g, pos + 1, rows, w, pitch);
            aw_load_span_unaligned(sB, vy_g, pos + 2, rows, w, pitch);
            aw_load_span_unaligned(sC, vy_g, pos - 1, rows, w, pitch);
            aw_load_span(syy, sxy_g, pos, rows, w, pitch);
            if (yInPml) aw_load_span(p1, pvxy_g, pos, rows, w, pitch);
            if (xInPml) aw_load_span(p2, pvyx_g, pos, rows, w, pitch);
            aw_load_span(l2m, muxy_g, matPos, rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            aw_e2_dp_y(d1, d2, vxWin, w, n, inv_dy);
            PipeBarrier<PIPE_V>();
            aw_e2_dp_x(d2, sC, vyWin[2 * w], sA, sB, sC, n, inv_dx);
            PipeBarrier<PIPE_V>();
            if (yInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    float byv = byc_g.GetValue(y0 + r);
                    float ayv = ayc_g.GetValue(y0 + r);
                    Muls(p1[ro], p1[ro], byv, w);
                    Muls(sA[ro], d1[ro], ayv, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p1, p1, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d1, d1, p1, n);
            }
            if (xInPml) {
                for (int r = 0; r < rows; ++r) {
                    int ro = r * w;
                    Mul(p2[ro], p2[ro], bxC, w);
                    Mul(sA[ro], d2[ro], axC, w);
                }
                PipeBarrier<PIPE_V>();
                Add(p2, p2, sA, n);
                PipeBarrier<PIPE_V>();
                Add(d2, d2, p2, n);
            }
            PipeBarrier<PIPE_V>();
            Add(d1, d1, d2, n);
            if (needMask) {
                PipeBarrier<PIPE_V>();
                Mul(d1, d1, xMask, n);
                if (yInPml) Mul(p1, p1, xMask, n);
                if (xInPml) Mul(p2, p2, xMask, n);
            }
            PipeBarrier<PIPE_V>();
            Mul(d2, l2m, d1, n);
            PipeBarrier<PIPE_V>();
            Muls(d2, d2, dt, n);
            PipeBarrier<PIPE_V>();
            Add(syy, syy, d2, n);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(sxy_g, syy, pos, rows, w, pitch);
            if (yInPml) aw_store_span(pvxy_g, p1, pos, rows, w, pitch);
            if (xInPml) aw_store_span(pvyx_g, p2, pos, rows, w, pitch);
            if (save_hist) aw_store_span(exyh_g, d1, pos, rows, w, pitch);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ---------------------------------------------------------------------------
// Source injection & receiver recording (48-core parallel DataCopyPad)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_inject_source_kernel(
    GM_ADDR vy_gm, GM_ADDR by_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t plane, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> vy_g, by_g, q_g;
    GlobalTensor<int32_t> src_g;
    vy_g.SetGlobalBuffer((__gm__ float*)vy_gm);
    by_g.SetGlobalBuffer((__gm__ float*)by_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);
    int32_t total = shots * ns;
    for (int32_t idx = block_idx; idx < total; idx += block_dim) {
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        int32_t pos = src_g.GetValue(idx);
        float by_v = by_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);
        int64_t off = int64_t(s) * plane + pos;
        aw_e2_copy_in(val, vy_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + dt * by_v * q_v);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e2_copy_out(vy_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_e2_record_kernel(
    GM_ADDR vy_gm, GM_ADDR rec_gm, GM_ADDR out_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t plane) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> vy_g, out_g;
    GlobalTensor<int32_t> rec_g;
    vy_g.SetGlobalBuffer((__gm__ float*)vy_gm);
    out_g.SetGlobalBuffer((__gm__ float*)out_gm);
    rec_g.SetGlobalBuffer((__gm__ int32_t*)rec_gm);
    int32_t total = shots * nr;
    for (int32_t i = block_idx; i < total; i += block_dim) {
        int32_t s = i / nr;
        int32_t r = i - s * nr;
        aw_e2_copy_in(val, vy_g[int64_t(s) * plane + rec_g.GetValue(s * nr + r)], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e2_copy_out(out_g[(int64_t(s) * sample_steps + rec_t) * nr + r], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_e2_inject_rec_kernel(
    GM_ADDR lvy_gm, GM_ADDR rec_gm, GM_ADDR grad_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t plane) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> lvy_g, grad_g;
    GlobalTensor<int32_t> rec_g;
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    grad_g.SetGlobalBuffer((__gm__ float*)grad_gm);
    rec_g.SetGlobalBuffer((__gm__ int32_t*)rec_gm);
    int32_t total = shots * nr;
    for (int32_t i = block_idx; i < total; i += block_dim) {
        int32_t s = i / nr;
        int32_t r = i - s * nr;
        int64_t off = int64_t(s) * plane + rec_g.GetValue(s * nr + r);
        float gv = grad_g.GetValue((int64_t(s) * sample_steps + rec_t) * nr + r);
        aw_e2_copy_in(val, lvy_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + gv);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e2_copy_out(lvy_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_e2_adj_source_kernel(
    GM_ADDR lvy_gm, GM_ADDR by_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    GM_ADDR gq_gm, GM_ADDR gby_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t plane, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 3 * 32);
    auto vBase = ub.Get<float>();
    auto vLv   = vBase[0];
    auto vGq   = vBase[8];
    auto vGby  = vBase[16];

    GlobalTensor<float> lvy_g, by_g, q_g, gq_g, gby_g;
    GlobalTensor<int32_t> src_g;
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    by_g.SetGlobalBuffer((__gm__ float*)by_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    gq_g.SetGlobalBuffer((__gm__ float*)gq_gm);
    gby_g.SetGlobalBuffer((__gm__ float*)gby_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);

    int32_t total = shots * ns;
    for (int32_t idx = 0; idx < total; ++idx) {
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        int32_t pos = src_g.GetValue(idx);
        float by_v = by_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);
        aw_e2_copy_in(vLv, lvy_g[int64_t(s) * plane + pos], 1);
        aw_e2_copy_in(vGby, gby_g[pos], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        float lv = vLv.GetValue(0);
        vGq.SetValue(0, dt * by_v * lv);
        vGby.SetValue(0, vGby.GetValue(0) + dt * q_v * lv);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e2_copy_out(gq_g[(int64_t(s) * ns + i) * nt + t], vGq, 1);
        aw_e2_copy_out(gby_g[pos], vGby, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward stress gradient accumulation (g_lamb, g_mu, g_muxy): 48-core vec
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_bwd_s_grad_kernel(
    GM_ADDR lsyy_gm, GM_ADDR lsxx_gm, GM_ADDR lsxy_gm,
    GM_ADDR eyy_gm, GM_ADDR exx_gm, GM_ADDR exy_gm,
    GM_ADDR glamb_gm, GM_ADDR gmu_gm, GM_ADDR gmuxy_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E2_TILE, E2_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(yChunks) * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 10 * E2_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto accL  = wBase[0 * E2_TILE];
    auto accM  = wBase[1 * E2_TILE];
    auto accXY = wBase[2 * E2_TILE];
    auto lsyy  = wBase[3 * E2_TILE];
    auto lsxx  = wBase[4 * E2_TILE];
    auto eyy   = wBase[5 * E2_TILE];
    auto exx   = wBase[6 * E2_TILE];
    auto tmp0  = wBase[7 * E2_TILE];
    auto tmp1  = wBase[8 * E2_TILE];
    auto xMask = wBase[9 * E2_TILE];

    GlobalTensor<float> lsyy_g, lsxx_g, lsxy_g, eyy_g, exx_g, exy_g, glamb_g, gmu_g, gmuxy_g;
    lsyy_g.SetGlobalBuffer((__gm__ float*)lsyy_gm);
    lsxx_g.SetGlobalBuffer((__gm__ float*)lsxx_gm);
    lsxy_g.SetGlobalBuffer((__gm__ float*)lsxy_gm);
    eyy_g.SetGlobalBuffer((__gm__ float*)eyy_gm);
    exx_g.SetGlobalBuffer((__gm__ float*)exx_gm);
    exy_g.SetGlobalBuffer((__gm__ float*)exy_gm);
    glamb_g.SetGlobalBuffer((__gm__ float*)glamb_gm);
    gmu_g.SetGlobalBuffer((__gm__ float*)gmu_gm);
    gmuxy_g.SetGlobalBuffer((__gm__ float*)gmuxy_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 2, ly - 2, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e2_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        Duplicate(accL, 0.0f, n);
        Duplicate(accM, 0.0f, n);
        Duplicate(accXY, 0.0f, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        for (int32_t s = 0; s < shots; ++s) {
            int64_t sp = int64_t(s) * plane + matPos;
            aw_load_span(lsyy, lsyy_g, sp, loc.rows, w, pitch);
            aw_load_span(lsxx, lsxx_g, sp, loc.rows, w, pitch);
            aw_load_span(eyy, eyy_g, sp, loc.rows, w, pitch);
            aw_load_span(exx, exx_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            // accM += lsyy*eyy + lsxx*exx; accL += (lsyy + lsxx) * (eyy + exx)
            Mul(tmp0, lsyy, eyy, n);
            Mul(tmp1, lsxx, exx, n);
            PipeBarrier<PIPE_V>();
            Add(tmp0, tmp0, tmp1, n);
            PipeBarrier<PIPE_V>();
            Add(accM, accM, tmp0, n);

            Add(tmp0, lsyy, lsxx, n);
            Add(tmp1, eyy, exx, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp0, tmp0, tmp1, n);
            PipeBarrier<PIPE_V>();
            Add(accL, accL, tmp0, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            aw_load_span(lsyy, lsxy_g, sp, loc.rows, w, pitch);
            aw_load_span(eyy, exy_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(tmp0, lsyy, eyy, n);
            PipeBarrier<PIPE_V>();
            Add(accXY, accXY, tmp0, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        Muls(accL, accL, dt, n);
        Muls(accM, accM, 2.0f * dt, n);
        Muls(accXY, accXY, dt, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(accL, accL, xMask, n);
            Mul(accM, accM, xMask, n);
            Mul(accXY, accXY, xMask, n);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span(tmp0, glamb_g, matPos, loc.rows, w, pitch);
        aw_load_span(tmp1, gmu_g, matPos, loc.rows, w, pitch);
        aw_load_span(lsyy, gmuxy_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(tmp0, tmp0, accL, n);
        Add(tmp1, tmp1, accM, n);
        Add(lsyy, lsyy, accXY, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(glamb_g, tmp0, matPos, loc.rows, w, pitch);
        aw_store_span(gmu_g, tmp1, matPos, loc.rows, w, pitch);
        aw_store_span(gmuxy_g, lsyy, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward stress adjoint Pass 1: update lp_v* and write tmp derivative terms
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_bwd_s_prep_kernel(
    GM_ADDR lsyy_gm, GM_ADDR lsxx_gm, GM_ADDR lsxy_gm,
    GM_ADDR lpvyy_gm, GM_ADDR lpvxx_gm, GM_ADDR lpvxy_gm, GM_ADDR lpvyx_gm,
    GM_ADDR lamb_gm, GM_ADDR l2m_gm, GM_ADDR muxy_gm,
    GM_ADDR by_c_gm, GM_ADDR ay_c_gm, GM_ADDR bx_c_gm, GM_ADDR ax_c_gm,
    GM_ADDR t0_gm, GM_ADDR t1_gm, GM_ADDR t2_gm, GM_ADDR t3_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E2_TILE, E2_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 12 * E2_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto lsyy  = wBase[0 * E2_TILE];
    auto lsxx  = wBase[1 * E2_TILE];
    auto lp1   = wBase[2 * E2_TILE];
    auto lp2   = wBase[3 * E2_TILE];
    auto lamb  = wBase[4 * E2_TILE];
    auto l2m   = wBase[5 * E2_TILE];
    auto le1   = wBase[6 * E2_TILE];
    auto le2   = wBase[7 * E2_TILE];
    auto tmp   = wBase[8 * E2_TILE];
    auto bxC   = wBase[9 * E2_TILE];
    auto axC   = wBase[10 * E2_TILE];
    auto xMask = wBase[11 * E2_TILE];

    GlobalTensor<float> lsyy_g, lsxx_g, lsxy_g, lpvyy_g, lpvxx_g, lpvxy_g, lpvyx_g;
    GlobalTensor<float> lamb_g, l2m_g, muxy_g, byc_g, ayc_g, bxc_g, axc_g;
    GlobalTensor<float> t0_g, t1_g, t2_g, t3_g;
    lsyy_g.SetGlobalBuffer((__gm__ float*)lsyy_gm);
    lsxx_g.SetGlobalBuffer((__gm__ float*)lsxx_gm);
    lsxy_g.SetGlobalBuffer((__gm__ float*)lsxy_gm);
    lpvyy_g.SetGlobalBuffer((__gm__ float*)lpvyy_gm);
    lpvxx_g.SetGlobalBuffer((__gm__ float*)lpvxx_gm);
    lpvxy_g.SetGlobalBuffer((__gm__ float*)lpvxy_gm);
    lpvyx_g.SetGlobalBuffer((__gm__ float*)lpvyx_gm);
    lamb_g.SetGlobalBuffer((__gm__ float*)lamb_gm);
    l2m_g.SetGlobalBuffer((__gm__ float*)l2m_gm);
    muxy_g.SetGlobalBuffer((__gm__ float*)muxy_gm);
    byc_g.SetGlobalBuffer((__gm__ float*)by_c_gm);
    ayc_g.SetGlobalBuffer((__gm__ float*)ay_c_gm);
    bxc_g.SetGlobalBuffer((__gm__ float*)bx_c_gm);
    axc_g.SetGlobalBuffer((__gm__ float*)ax_c_gm);
    t0_g.SetGlobalBuffer((__gm__ float*)t0_gm); // l_dvy_dy
    t1_g.SetGlobalBuffer((__gm__ float*)t1_gm); // l_dvx_dx
    t2_g.SetGlobalBuffer((__gm__ float*)t2_gm); // l_dvx_dy
    t3_g.SetGlobalBuffer((__gm__ float*)t3_gm); // l_dvy_dx

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 2, ly - 2, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e2_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        // 1) syy, sxx -> l_dvy_dy (t0), l_dvx_dx (t1)
        aw_load_span(lsyy, lsyy_g, pos, loc.rows, w, pitch);
        aw_load_span(lsxx, lsxx_g, pos, loc.rows, w, pitch);
        aw_load_span(lp1, lpvyy_g, pos, loc.rows, w, pitch);
        aw_load_span(lp2, lpvxx_g, pos, loc.rows, w, pitch);
        aw_load_span(lamb, lamb_g, matPos, loc.rows, w, pitch);
        aw_load_span(l2m, l2m_g, matPos, loc.rows, w, pitch);
        DataCopy(bxC, bxc_g[loc.x0], w);
        DataCopy(axC, axc_g[loc.x0], w);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Mul(le1, l2m, lsyy, n);
        Mul(tmp, lamb, lsxx, n);
        PipeBarrier<PIPE_V>();
        Add(le1, le1, tmp, n);
        PipeBarrier<PIPE_V>();
        Muls(le1, le1, dt, n);

        Mul(le2, lamb, lsyy, n);
        Mul(tmp, l2m, lsxx, n);
        PipeBarrier<PIPE_V>();
        Add(le2, le2, tmp, n);
        PipeBarrier<PIPE_V>();
        Muls(le2, le2, dt, n);
        PipeBarrier<PIPE_V>();

        Add(lp1, lp1, le1, n);
        Add(lp2, lp2, le2, n);
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            float byv = byc_g.GetValue(loc.y + r);
            float ayv = ayc_g.GetValue(loc.y + r);
            Muls(tmp[ro], lp1[ro], ayv, w);
            Muls(lp1[ro], lp1[ro], byv, w);
        }
        PipeBarrier<PIPE_V>();
        Add(le1, le1, tmp, n); // l_dvy_dy
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            Mul(tmp[ro], lp2[ro], axC, w);
            Mul(lp2[ro], lp2[ro], bxC, w);
        }
        PipeBarrier<PIPE_V>();
        Add(le2, le2, tmp, n); // l_dvx_dx
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(le1, le1, xMask, n);
            Mul(le2, le2, xMask, n);
            Mul(lp1, lp1, xMask, n);
            Mul(lp2, lp2, xMask, n);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lpvyy_g, lp1, pos, loc.rows, w, pitch);
        aw_store_span(lpvxx_g, lp2, pos, loc.rows, w, pitch);
        aw_store_span(t0_g, le1, pos, loc.rows, w, pitch);
        aw_store_span(t1_g, le2, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) sxy -> l_dvx_dy (t2), l_dvy_dx (t3)
        aw_load_span(lsyy, lsxy_g, pos, loc.rows, w, pitch);
        aw_load_span(lp1, lpvxy_g, pos, loc.rows, w, pitch);
        aw_load_span(lp2, lpvyx_g, pos, loc.rows, w, pitch);
        aw_load_span(l2m, muxy_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Mul(le1, l2m, lsyy, n);
        PipeBarrier<PIPE_V>();
        Muls(le1, le1, dt, n); // l_exy
        PipeBarrier<PIPE_V>();
        Add(lp1, lp1, le1, n);
        Add(lp2, lp2, le1, n);
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            float byv = byc_g.GetValue(loc.y + r);
            float ayv = ayc_g.GetValue(loc.y + r);
            Muls(tmp[ro], lp1[ro], ayv, w);
            Muls(lp1[ro], lp1[ro], byv, w);
        }
        PipeBarrier<PIPE_V>();
        Add(le2, le1, tmp, n); // l_dvx_dy
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            Mul(tmp[ro], lp2[ro], axC, w);
            Mul(lp2[ro], lp2[ro], bxC, w);
        }
        PipeBarrier<PIPE_V>();
        Add(le1, le1, tmp, n); // l_dvy_dx
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(le2, le2, xMask, n);
            Mul(le1, le1, xMask, n);
            Mul(lp1, lp1, xMask, n);
            Mul(lp2, lp2, xMask, n);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lpvxy_g, lp1, pos, loc.rows, w, pitch);
        aw_store_span(lpvyx_g, lp2, pos, loc.rows, w, pitch);
        aw_store_span(t2_g, le2, pos, loc.rows, w, pitch);
        aw_store_span(t3_g, le1, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward stress adjoint Pass 2: gather into l_vy and l_vx (48-core vec)
// l_vy += -D+_y(t0) - D-_x(t3); l_vx += -D-_y(t2) - D+_x(t1)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_bwd_s_gather_kernel(
    GM_ADDR lvy_gm, GM_ADDR lvx_gm,
    GM_ADDR t0_gm, GM_ADDR t1_gm, GM_ADDR t2_gm, GM_ADDR t3_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx,
    float inv_dy, float inv_dx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E2_TILE, E2_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, E2_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 8 * E2_TILE * sizeof(float));
    auto tWin  = winBuf.Get<float>();
    auto wBase = workBuf.Get<float>();
    auto lv    = wBase[0 * E2_TILE];
    auto s0    = wBase[1 * E2_TILE];
    auto sA    = wBase[2 * E2_TILE];
    auto sB    = wBase[3 * E2_TILE];
    auto sC    = wBase[4 * E2_TILE];
    auto d1    = wBase[5 * E2_TILE];
    auto d2    = wBase[6 * E2_TILE];
    auto xMask = wBase[7 * E2_TILE];

    GlobalTensor<float> lvy_g, lvx_g, t0_g, t1_g, t2_g, t3_g;
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    lvx_g.SetGlobalBuffer((__gm__ float*)lvx_gm);
    t0_g.SetGlobalBuffer((__gm__ float*)t0_gm);
    t1_g.SetGlobalBuffer((__gm__ float*)t1_gm);
    t2_g.SetGlobalBuffer((__gm__ float*)t2_gm);
    t3_g.SetGlobalBuffer((__gm__ float*)t3_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 2, ly - 2, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e2_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        // 1) l_vy += -D+_y(t0) - D-_x(t3)
        aw_load_span(tWin, t0_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(s0, t3_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA, t3_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, t3_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, t3_g, pos - 2, loc.rows, w, pitch);
        aw_load_span(lv, lvy_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        aw_e2_dp_y(d1, d2, tWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        aw_e2_dm_x(d2, sC, s0, sA, sB, sC, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(d1, d1, d2, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(d1, d1, xMask, n);
        }
        PipeBarrier<PIPE_V>();
        Add(lv, lv, d1, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lvy_g, lv, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) l_vx += -D-_y(t2) - D+_x(t1)
        aw_load_span(tWin, t2_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(s0, t1_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA, t1_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, t1_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, t1_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(lv, lvx_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        aw_e2_dm_y(d1, d2, tWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        aw_e2_dp_x(d2, sC, s0, sA, sB, sC, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(d1, d1, d2, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(d1, d1, xMask, n);
        }
        PipeBarrier<PIPE_V>();
        Add(lv, lv, d1, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lvx_g, lv, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward velocity gradient accumulation (g_by, g_bx): 48-core vec
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_bwd_v_grad_kernel(
    GM_ADDR lvy_gm, GM_ADDR lvx_gm,
    GM_ADDR fy_gm, GM_ADDR fx_gm,
    GM_ADDR gby_gm, GM_ADDR gbx_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E2_TILE, E2_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(yChunks) * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 9 * E2_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto accY  = wBase[0 * E2_TILE];
    auto accX  = wBase[1 * E2_TILE];
    auto lvy   = wBase[2 * E2_TILE];
    auto lvx   = wBase[3 * E2_TILE];
    auto fy    = wBase[4 * E2_TILE];
    auto fx    = wBase[5 * E2_TILE];
    auto tmp0  = wBase[6 * E2_TILE];
    auto tmp1  = wBase[7 * E2_TILE];
    auto xMask = wBase[8 * E2_TILE];

    GlobalTensor<float> lvy_g, lvx_g, fy_g, fx_g, gby_g, gbx_g;
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    lvx_g.SetGlobalBuffer((__gm__ float*)lvx_gm);
    fy_g.SetGlobalBuffer((__gm__ float*)fy_gm);
    fx_g.SetGlobalBuffer((__gm__ float*)fx_gm);
    gby_g.SetGlobalBuffer((__gm__ float*)gby_gm);
    gbx_g.SetGlobalBuffer((__gm__ float*)gbx_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 2, ly - 2, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e2_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        Duplicate(accY, 0.0f, n);
        Duplicate(accX, 0.0f, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        for (int32_t s = 0; s < shots; ++s) {
            int64_t sp = int64_t(s) * plane + matPos;
            aw_load_span(lvy, lvy_g, sp, loc.rows, w, pitch);
            aw_load_span(lvx, lvx_g, sp, loc.rows, w, pitch);
            aw_load_span(fy, fy_g, sp, loc.rows, w, pitch);
            aw_load_span(fx, fx_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(tmp0, lvy, fy, n);
            Mul(tmp1, lvx, fx, n);
            PipeBarrier<PIPE_V>();
            Add(accY, accY, tmp0, n);
            Add(accX, accX, tmp1, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        Muls(accY, accY, dt, n);
        Muls(accX, accX, dt, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(accY, accY, xMask, n);
            Mul(accX, accX, xMask, n);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        aw_load_span(tmp0, gby_g, matPos, loc.rows, w, pitch);
        aw_load_span(tmp1, gbx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Add(tmp0, tmp0, accY, n);
        Add(tmp1, tmp1, accX, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(gby_g, tmp0, matPos, loc.rows, w, pitch);
        aw_store_span(gbx_g, tmp1, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward velocity adjoint Pass 1: update lp_s* and write tmp derivative terms
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_bwd_v_prep_kernel(
    GM_ADDR lvy_gm, GM_ADDR lvx_gm,
    GM_ADDR lpsyy_gm, GM_ADDR lpsxyx_gm, GM_ADDR lpsxyy_gm, GM_ADDR lpsxxx_gm,
    GM_ADDR by_gm, GM_ADDR bx_gm,
    GM_ADDR by_c_gm, GM_ADDR ay_c_gm, GM_ADDR bx_c_gm, GM_ADDR ax_c_gm,
    GM_ADDR t0_gm, GM_ADDR t1_gm, GM_ADDR t2_gm, GM_ADDR t3_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E2_TILE, E2_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 10 * E2_TILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto lv    = wBase[0 * E2_TILE];
    auto lp1   = wBase[1 * E2_TILE];
    auto lp2   = wBase[2 * E2_TILE];
    auto mat   = wBase[3 * E2_TILE];
    auto lf    = wBase[4 * E2_TILE];
    auto out1  = wBase[5 * E2_TILE];
    auto tmp   = wBase[6 * E2_TILE];
    auto bxC   = wBase[7 * E2_TILE];
    auto axC   = wBase[8 * E2_TILE];
    auto xMask = wBase[9 * E2_TILE];

    GlobalTensor<float> lvy_g, lvx_g, lpsyy_g, lpsxyx_g, lpsxyy_g, lpsxxx_g;
    GlobalTensor<float> by_g, bx_g, byc_g, ayc_g, bxc_g, axc_g;
    GlobalTensor<float> t0_g, t1_g, t2_g, t3_g;
    lvy_g.SetGlobalBuffer((__gm__ float*)lvy_gm);
    lvx_g.SetGlobalBuffer((__gm__ float*)lvx_gm);
    lpsyy_g.SetGlobalBuffer((__gm__ float*)lpsyy_gm);
    lpsxyx_g.SetGlobalBuffer((__gm__ float*)lpsxyx_gm);
    lpsxyy_g.SetGlobalBuffer((__gm__ float*)lpsxyy_gm);
    lpsxxx_g.SetGlobalBuffer((__gm__ float*)lpsxxx_gm);
    by_g.SetGlobalBuffer((__gm__ float*)by_gm);
    bx_g.SetGlobalBuffer((__gm__ float*)bx_gm);
    byc_g.SetGlobalBuffer((__gm__ float*)by_c_gm);
    ayc_g.SetGlobalBuffer((__gm__ float*)ay_c_gm);
    bxc_g.SetGlobalBuffer((__gm__ float*)bx_c_gm);
    axc_g.SetGlobalBuffer((__gm__ float*)ax_c_gm);
    t0_g.SetGlobalBuffer((__gm__ float*)t0_gm); // l_dsyy_dy
    t1_g.SetGlobalBuffer((__gm__ float*)t1_gm); // l_dsxy_dx
    t2_g.SetGlobalBuffer((__gm__ float*)t2_gm); // l_dsxy_dy
    t3_g.SetGlobalBuffer((__gm__ float*)t3_gm); // l_dsxx_dx

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 2, ly - 2, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e2_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        // 1) vy -> l_dsyy_dy (t0), l_dsxy_dx (t1)
        aw_load_span(lv, lvy_g, pos, loc.rows, w, pitch);
        aw_load_span(lp1, lpsyy_g, pos, loc.rows, w, pitch);
        aw_load_span(lp2, lpsxyx_g, pos, loc.rows, w, pitch);
        aw_load_span(mat, by_g, matPos, loc.rows, w, pitch);
        DataCopy(bxC, bxc_g[loc.x0], w);
        DataCopy(axC, axc_g[loc.x0], w);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Mul(lf, mat, lv, n);
        PipeBarrier<PIPE_V>();
        Muls(lf, lf, dt, n);
        PipeBarrier<PIPE_V>();
        Add(lp1, lp1, lf, n);
        Add(lp2, lp2, lf, n);
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            float byv = byc_g.GetValue(loc.y + r);
            float ayv = ayc_g.GetValue(loc.y + r);
            Muls(tmp[ro], lp1[ro], ayv, w);
            Muls(lp1[ro], lp1[ro], byv, w);
        }
        PipeBarrier<PIPE_V>();
        Add(out1, lf, tmp, n); // l_dsyy_dy
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            Mul(tmp[ro], lp2[ro], axC, w);
            Mul(lp2[ro], lp2[ro], bxC, w);
        }
        PipeBarrier<PIPE_V>();
        Add(lf, lf, tmp, n); // l_dsxy_dx
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(out1, out1, xMask, n);
            Mul(lf, lf, xMask, n);
            Mul(lp1, lp1, xMask, n);
            Mul(lp2, lp2, xMask, n);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lpsyy_g, lp1, pos, loc.rows, w, pitch);
        aw_store_span(lpsxyx_g, lp2, pos, loc.rows, w, pitch);
        aw_store_span(t0_g, out1, pos, loc.rows, w, pitch);
        aw_store_span(t1_g, lf, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) vx -> l_dsxy_dy (t2), l_dsxx_dx (t3)
        aw_load_span(lv, lvx_g, pos, loc.rows, w, pitch);
        aw_load_span(lp1, lpsxyy_g, pos, loc.rows, w, pitch);
        aw_load_span(lp2, lpsxxx_g, pos, loc.rows, w, pitch);
        aw_load_span(mat, bx_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Mul(lf, mat, lv, n);
        PipeBarrier<PIPE_V>();
        Muls(lf, lf, dt, n);
        PipeBarrier<PIPE_V>();
        Add(lp1, lp1, lf, n);
        Add(lp2, lp2, lf, n);
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            float byv = byc_g.GetValue(loc.y + r);
            float ayv = ayc_g.GetValue(loc.y + r);
            Muls(tmp[ro], lp1[ro], ayv, w);
            Muls(lp1[ro], lp1[ro], byv, w);
        }
        PipeBarrier<PIPE_V>();
        Add(out1, lf, tmp, n); // l_dsxy_dy
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            Mul(tmp[ro], lp2[ro], axC, w);
            Mul(lp2[ro], lp2[ro], bxC, w);
        }
        PipeBarrier<PIPE_V>();
        Add(lf, lf, tmp, n); // l_dsxx_dx
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(out1, out1, xMask, n);
            Mul(lf, lf, xMask, n);
            Mul(lp1, lp1, xMask, n);
            Mul(lp2, lp2, xMask, n);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lpsxyy_g, lp1, pos, loc.rows, w, pitch);
        aw_store_span(lpsxxx_g, lp2, pos, loc.rows, w, pitch);
        aw_store_span(t2_g, out1, pos, loc.rows, w, pitch);
        aw_store_span(t3_g, lf, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Backward velocity adjoint Pass 2: gather into l_syy, l_sxx, l_sxy
// l_syy += -D-_y(t0); l_sxx += -D-_x(t3); l_sxy += -D+_y(t2) - D+_x(t1)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_e2_bwd_v_gather_kernel(
    GM_ADDR lsyy_gm, GM_ADDR lsxx_gm, GM_ADDR lsxy_gm,
    GM_ADDR t0_gm, GM_ADDR t1_gm, GM_ADDR t2_gm, GM_ADDR t3_gm,
    int32_t shots, int32_t ny, int32_t pitch, int32_t ly, int32_t lx,
    float inv_dy, float inv_dx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 4;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 2, E2_TILE, E2_WIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, E2_WIN * sizeof(float));
    pipe.InitBuffer(workBuf, 8 * E2_TILE * sizeof(float));
    auto tWin  = winBuf.Get<float>();
    auto wBase = workBuf.Get<float>();
    auto ls    = wBase[0 * E2_TILE];
    auto s0    = wBase[1 * E2_TILE];
    auto sA    = wBase[2 * E2_TILE];
    auto sB    = wBase[3 * E2_TILE];
    auto sC    = wBase[4 * E2_TILE];
    auto d1    = wBase[5 * E2_TILE];
    auto d2    = wBase[6 * E2_TILE];
    auto xMask = wBase[7 * E2_TILE];

    GlobalTensor<float> lsyy_g, lsxx_g, lsxy_g, t0_g, t1_g, t2_g, t3_g;
    lsyy_g.SetGlobalBuffer((__gm__ float*)lsyy_gm);
    lsxx_g.SetGlobalBuffer((__gm__ float*)lsxx_gm);
    lsxy_g.SetGlobalBuffer((__gm__ float*)lsxy_gm);
    t0_g.SetGlobalBuffer((__gm__ float*)t0_gm);
    t1_g.SetGlobalBuffer((__gm__ float*)t1_gm);
    t2_g.SetGlobalBuffer((__gm__ float*)t2_gm);
    t3_g.SetGlobalBuffer((__gm__ float*)t3_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 2, ly - 2, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        bool needMask = (loc.x0 < 2 || loc.x0 + w > lx - 2);
        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            aw_e2_build_xmask(xMask, chunkRows, w, loc.x0, lx);
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        // 1) l_syy += -D-_y(t0)
        aw_load_span(tWin, t0_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(ls, lsyy_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e2_dm_y(d1, d2, tWin, w, n, -inv_dy);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(d1, d1, xMask, n);
        }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lsyy_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) l_sxx += -D-_x(t3)
        aw_load_span(s0, t3_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA, t3_g, pos - 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, t3_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, t3_g, pos - 2, loc.rows, w, pitch);
        aw_load_span(ls, lsxx_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e2_dm_x(d1, d2, s0, sA, sB, sC, n, -inv_dx);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(d1, d1, xMask, n);
        }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lsxx_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 3) l_sxy += -D+_y(t2) - D+_x(t1)
        aw_load_span(tWin, t2_g, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
        aw_load_span(s0, t1_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(sA, t1_g, pos + 1, loc.rows, w, pitch);
        aw_load_span_unaligned(sB, t1_g, pos + 2, loc.rows, w, pitch);
        aw_load_span_unaligned(sC, t1_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(ls, lsxy_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        aw_e2_dp_y(d1, d2, tWin, w, n, -inv_dy);
        PipeBarrier<PIPE_V>();
        aw_e2_dp_x(d2, sC, s0, sA, sB, sC, n, -inv_dx);
        PipeBarrier<PIPE_V>();
        Add(d1, d1, d2, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(d1, d1, xMask, n);
        }
        PipeBarrier<PIPE_V>();
        Add(ls, ls, d1, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lsxy_g, ls, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
