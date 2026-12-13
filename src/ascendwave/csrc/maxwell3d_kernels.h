#pragma once

#include <kernel_operator.h>
#include <cstdint>
using namespace AscendC;
#include "ub_tile_copy.h"

namespace {

constexpr int32_t M3_ALIGN = 8;
#ifdef AW_ARCH_DAV3510
constexpr int32_t M3_HTILE = 4608;
constexpr int32_t M3_HWIN  = 5632;
constexpr int32_t M3_ETILE = 3840;
constexpr int32_t M3_EWIN  = 5120;
#else
constexpr int32_t M3_HTILE = 3072;
constexpr int32_t M3_HWIN  = 4096;
constexpr int32_t M3_ETILE = 3072;
constexpr int32_t M3_EWIN  = 4096;
#endif

__aicore__ inline void aw_m3_copy_in(
    LocalTensor<float> dst,
    GlobalTensor<float> src,
    int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(dst, src, cp, pad);
}

__aicore__ inline void aw_m3_copy_out(
    GlobalTensor<float> dst,
    LocalTensor<float> src,
    int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPad(dst, src, cp);
}

} // namespace

// ---------------------------------------------------------------------------
// Forward Hx, Hy, Hz update: 48-core fused multi-row UB sliding window
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m3_fwd_h_kernel(
    GM_ADDR ex_gm, GM_ADDR ey_gm, GM_ADDR ez_gm,
    GM_ADDR hx_gm, GM_ADDR hy_gm, GM_ADDR hz_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    float inv_dz, float inv_dy, float inv_dx, float db) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M3_HTILE, M3_HWIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 2 * M3_HWIN * sizeof(float));
    pipe.InitBuffer(workBuf, 9 * M3_HTILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto exWin = winBase[0 * M3_HWIN];
    auto ezWin = winBase[1 * M3_HWIN];
    auto wBase = workBuf.Get<float>();
    auto ey0   = wBase[0 * M3_HTILE];
    auto a0    = wBase[1 * M3_HTILE];
    auto a1    = wBase[2 * M3_HTILE];
    auto a2    = wBase[3 * M3_HTILE];
    auto h0    = wBase[4 * M3_HTILE];
    auto h1    = wBase[5 * M3_HTILE];
    auto t0    = wBase[6 * M3_HTILE];
    auto t1    = wBase[7 * M3_HTILE];
    auto xMask = wBase[8 * M3_HTILE];

    GlobalTensor<float> ex_g, ey_g, ez_g, hx_g, hy_g, hz_g;
    ex_g.SetGlobalBuffer((__gm__ float*)ex_gm);
    ey_g.SetGlobalBuffer((__gm__ float*)ey_gm);
    ez_g.SetGlobalBuffer((__gm__ float*)ez_gm);
    hx_g.SetGlobalBuffer((__gm__ float*)hx_gm);
    hy_g.SetGlobalBuffer((__gm__ float*)hy_gm);
    hz_g.SetGlobalBuffer((__gm__ float*)hz_gm);

    // Main fused pass: z in [0..lz-1], y in [0..ly-2]
    int activeY = ly - 1;
    if (activeY > 0) {
        int yChunks = (activeY + fit.rows - 1) / fit.rows;
        int chunkRows = (activeY + yChunks - 1) / yChunks;
        int64_t totalTasks = int64_t(shots) * lz * yChunks * fit.xChunks;

        int lastMaskX0 = -1;
        int lastMaskW = -1;
        if (fit.xChunks == 1) {
            int w = pitch;
            int nMax = chunkRows * w;
            Duplicate(xMask, 1.0f, nMax);
            PipeBarrier<PIPE_ALL>();
            if (w >= lx) {
                int xStart = lx - 1;
                if (xStart < 0) xStart = 0;
                for (int r = 0; r < chunkRows; ++r) {
                    int ro = r * w;
                    for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            lastMaskX0 = 0;
            lastMaskW = w;
        }

        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, lz, 0, 0, activeY, chunkRows, fit.span, pitch, ny, vol);
            int w = loc.width;
            int n = loc.rows * w;
            int64_t pos = loc.at + loc.x0;
            bool doZ = (loc.z < lz - 1);
            bool needMask = (loc.x0 + w >= lx);

            if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
                int nMax = chunkRows * w;
                Duplicate(xMask, 1.0f, nMax);
                PipeBarrier<PIPE_ALL>();
                int xStart = lx - 1 - loc.x0;
                if (xStart < 0) xStart = 0;
                for (int r = 0; r < chunkRows; ++r) {
                    int ro = r * w;
                    for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
                }
                PipeBarrier<PIPE_ALL>();
                lastMaskX0 = loc.x0;
                lastMaskW = w;
            }

            // Load shared E components + Hz inputs
            aw_load_span(exWin, ex_g, pos, loc.rows + 1, w, pitch);
            aw_load_span(ey0, ey_g, pos, loc.rows, w, pitch);
            aw_load_span_unaligned(a0, ey_g, pos + 1, loc.rows, w, pitch);
            aw_load_span(h0, hz_g, pos, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (doZ) {
                // Prefetch ezWin + Hx inputs into disjoint buffers while V computes Hz
                aw_load_span(ezWin, ez_g, pos, loc.rows + 1, w, pitch);
                aw_load_span(a1, ey_g, pos + zStride, loc.rows, w, pitch);
                aw_load_span(h1, hx_g, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            // 1) Hz: z < lz, y < ly-1, x < lx-1
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Sub(t0, a0, ey0, n);
            Sub(t1, exWin[w], exWin[0], n);
            PipeBarrier<PIPE_V>();
            Muls(t0, t0, inv_dx, n);
            Muls(t1, t1, inv_dy, n);
            PipeBarrier<PIPE_V>();
            Sub(t0, t0, t1, n);
            PipeBarrier<PIPE_V>();
            Muls(t0, t0, -db, n);
            PipeBarrier<PIPE_V>();
            Add(h0, h0, t0, n);
            if (needMask) {
                PipeBarrier<PIPE_V>();
                Mul(h0, h0, xMask, n);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(hz_g, h0, pos, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

            if (doZ) {
                // 2) Hx: z < lz-1, y < ly-1, x < lx
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                Sub(t0, ezWin[w], ezWin[0], n);
                Sub(t1, a1, ey0, n);
                PipeBarrier<PIPE_V>();
                Muls(t0, t0, inv_dy, n);
                Muls(t1, t1, inv_dz, n);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, n);
                PipeBarrier<PIPE_V>();
                Muls(t0, t0, -db, n);
                PipeBarrier<PIPE_V>();
                Add(h1, h1, t0, n);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                aw_store_span(hx_g, h1, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

                // 3) Hy: reuse h0, a0, a2 after Hz store finishes (overlaps with Hx store)
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                aw_load_span(a0, ex_g, pos + zStride, loc.rows, w, pitch);
                aw_load_span_unaligned(a2, ez_g, pos + 1, loc.rows, w, pitch);
                aw_load_span(h0, hy_g, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                Sub(t0, a0, exWin[0], n);
                Sub(t1, a2, ezWin[0], n);
                PipeBarrier<PIPE_V>();
                Muls(t0, t0, inv_dz, n);
                Muls(t1, t1, inv_dx, n);
                PipeBarrier<PIPE_V>();
                Sub(t0, t0, t1, n);
                PipeBarrier<PIPE_V>();
                Muls(t0, t0, -db, n);
                PipeBarrier<PIPE_V>();
                Add(h0, h0, t0, n);
                if (needMask) {
                    PipeBarrier<PIPE_V>();
                    Mul(h0, h0, xMask, n);
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(hy_g, h0, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    // Boundary pass for Hy at y = ly - 1, z in [0..lz-2]
    if (lz > 1 && ly > 0) {
        int activeZ = lz - 1;
        int64_t totalTasks = int64_t(shots) * activeZ * fit.xChunks;
        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            AwSpanLoc loc = aw_span_loc(task, fit.xChunks, 1, activeZ, 0, ly - 1, ly, 1, fit.span, pitch, ny, vol);
            int w = loc.width;
            int64_t pos = loc.at + loc.x0;

            aw_load_span(exWin, ex_g, pos, 1, w, pitch);
            aw_load_span(a0, ex_g, pos + zStride, 1, w, pitch);
            aw_load_span(ezWin, ez_g, pos, 1, w, pitch);
            aw_load_span_unaligned(a1, ez_g, pos + 1, 1, w, pitch);
            aw_load_span(h0, hy_g, pos, 1, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Sub(t0, a0, exWin[0], w);
            Sub(t1, a1, ezWin[0], w);
            PipeBarrier<PIPE_V>();
            Muls(t0, t0, inv_dz, w);
            Muls(t1, t1, inv_dx, w);
            PipeBarrier<PIPE_V>();
            Sub(t0, t0, t1, w);
            PipeBarrier<PIPE_V>();
            Muls(t0, t0, -db, w);
            PipeBarrier<PIPE_V>();
            Add(h0, h0, t0, w);
            PipeBarrier<PIPE_V>();

            if (loc.x0 + w >= lx) {
                int xStart = lx - 1 - loc.x0;
                if (xStart < 0) xStart = 0;
                for (int c = xStart; c < w; ++c) {
                    h0.SetValue(c, 0.0f);
                }
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(hy_g, h0, pos, 1, w, pitch);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ---------------------------------------------------------------------------
// Forward Ex, Ey, Ez update: 48-core fused multi-row UB sliding window
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m3_fwd_e_kernel(
    GM_ADDR ex_gm, GM_ADDR ey_gm, GM_ADDR ez_gm,
    GM_ADDR hx_gm, GM_ADDR hy_gm, GM_ADDR hz_gm,
    GM_ADDR ca_gm, GM_ADDR cb_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    float inv_dz, float inv_dy, float inv_dx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 2;
    int activeY = ly - 2;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M3_ETILE, M3_EWIN);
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
    pipe.InitBuffer(winBuf, 2 * M3_EWIN * sizeof(float));
    pipe.InitBuffer(workBuf, 11 * M3_ETILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto hxWin = winBase[0 * M3_EWIN];
    auto hzWin = winBase[1 * M3_EWIN];
    auto wBase = workBuf.Get<float>();
    auto hy0   = wBase[0 * M3_ETILE];
    auto ca    = wBase[1 * M3_ETILE];
    auto cb    = wBase[2 * M3_ETILE];
    auto e0    = wBase[3 * M3_ETILE];
    auto e1    = wBase[4 * M3_ETILE];
    auto a0    = wBase[5 * M3_ETILE];
    auto a1    = wBase[6 * M3_ETILE];
    auto a2    = wBase[7 * M3_ETILE];
    auto t0    = wBase[8 * M3_ETILE];
    auto t1    = wBase[9 * M3_ETILE];
    auto xMask = wBase[10 * M3_ETILE];

    GlobalTensor<float> ex_g, ey_g, ez_g, hx_g, hy_g, hz_g, ca_g, cb_g;
    ex_g.SetGlobalBuffer((__gm__ float*)ex_gm);
    ey_g.SetGlobalBuffer((__gm__ float*)ey_gm);
    ez_g.SetGlobalBuffer((__gm__ float*)ez_gm);
    hx_g.SetGlobalBuffer((__gm__ float*)hx_gm);
    hy_g.SetGlobalBuffer((__gm__ float*)hy_gm);
    hz_g.SetGlobalBuffer((__gm__ float*)hz_gm);
    ca_g.SetGlobalBuffer((__gm__ float*)ca_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);

    int lastMaskX0 = -1;
    int lastMaskW = -1;
    if (fit.xChunks == 1) {
        int w = pitch;
        int nMax = chunkRows * w;
        Duplicate(xMask, 1.0f, nMax);
        PipeBarrier<PIPE_ALL>();
        for (int r = 0; r < chunkRows; ++r) {
            int ro = r * w;
            xMask.SetValue(ro, 0.0f);
            int xStart = lx - 1;
            if (xStart < 0) xStart = 0;
            for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
        }
        PipeBarrier<PIPE_ALL>();
        lastMaskX0 = 0;
        lastMaskW = w;
    }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 1, 1, ly - 1, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 == 0 || loc.x0 + w >= lx);

        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            int nMax = chunkRows * w;
            Duplicate(xMask, 1.0f, nMax);
            PipeBarrier<PIPE_ALL>();
            for (int r = 0; r < chunkRows; ++r) {
                int ro = r * w;
                if (loc.x0 == 0) xMask.SetValue(ro, 0.0f);
                if (loc.x0 + w >= lx) {
                    int xStart = lx - 1 - loc.x0;
                    if (xStart < 0) xStart = 0;
                    for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        // Shared loads across Ex, Ey, Ez + Ex-specific loads
        aw_load_span(hxWin, hx_g, pos - pitch, loc.rows + 1, w, pitch);
        aw_load_span(hzWin, hz_g, pos - pitch, loc.rows + 1, w, pitch);
        aw_load_span(hy0, hy_g, pos, loc.rows, w, pitch);
        aw_load_span(ca, ca_g, matPos, loc.rows, w, pitch);
        aw_load_span(cb, cb_g, matPos, loc.rows, w, pitch);
        aw_load_span(e0, ex_g, pos, loc.rows, w, pitch);
        aw_load_span(a0, hy_g, pos - zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // Prefetch Ey-specific loads into disjoint buffers while V computes Ex
        aw_load_span(e1, ey_g, pos, loc.rows, w, pitch);
        aw_load_span(a1, hx_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span_unaligned(a2, hz_g, pos - 1, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // 1) Ex: (hz[y] - hz[y-1])/dy - (hy[z] - hy[z-1])/dz
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sub(t0, hzWin[w], hzWin[0], n);
        Sub(t1, hy0, a0, n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_dy, n);
        Muls(t1, t1, inv_dz, n);
        PipeBarrier<PIPE_V>();
        Sub(t0, t0, t1, n);
        PipeBarrier<PIPE_V>();
        Mul(e0, e0, ca, n);
        Mul(t0, t0, cb, n);
        PipeBarrier<PIPE_V>();
        Add(e0, e0, t0, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(e0, e0, xMask, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(ex_g, e0, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) Ey: (hx[z] - hx[z-1])/dz - (hz[x] - hz[x-1])/dx
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Sub(t0, hxWin[w], a1, n);
        Sub(t1, hzWin[w], a2, n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_dz, n);
        Muls(t1, t1, inv_dx, n);
        PipeBarrier<PIPE_V>();
        Sub(t0, t0, t1, n);
        PipeBarrier<PIPE_V>();
        Mul(e1, e1, ca, n);
        Mul(t0, t0, cb, n);
        PipeBarrier<PIPE_V>();
        Add(e1, e1, t0, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(e1, e1, xMask, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        aw_store_span(ey_g, e1, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

        // 3) Ez: reuse e0, a0 after Ex store finishes (overlaps with Ey store)
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        aw_load_span(e0, ez_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(a0, hy_g, pos - 1, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Sub(t0, hy0, a0, n);
        Sub(t1, hxWin[w], hxWin[0], n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_dx, n);
        Muls(t1, t1, inv_dy, n);
        PipeBarrier<PIPE_V>();
        Sub(t0, t0, t1, n);
        PipeBarrier<PIPE_V>();
        Mul(e0, e0, ca, n);
        Mul(t0, t0, cb, n);
        PipeBarrier<PIPE_V>();
        Add(e0, e0, t0, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(e0, e0, xMask, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(ez_g, e0, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_m3_inject_source_kernel(
    GM_ADDR ez_gm, GM_ADDR cb_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t vol, float sign) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> ez_g, cb_g, q_g;
    GlobalTensor<int32_t> src_g;
    ez_g.SetGlobalBuffer((__gm__ float*)ez_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);
    int32_t total = shots * ns;
    for (int32_t idx = block_idx; idx < total; idx += block_dim) {
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        int32_t pos = src_g.GetValue(idx);
        float cb_v = cb_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);
        int64_t off = int64_t(s) * vol + pos;
        aw_m3_copy_in(val, ez_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + sign * cb_v * q_v);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_m3_copy_out(ez_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_m3_record_kernel(
    GM_ADDR ez_gm, GM_ADDR rec_gm, GM_ADDR out_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t vol) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> ez_g, out_g;
    GlobalTensor<int32_t> rec_g;
    ez_g.SetGlobalBuffer((__gm__ float*)ez_gm);
    out_g.SetGlobalBuffer((__gm__ float*)out_gm);
    rec_g.SetGlobalBuffer((__gm__ int32_t*)rec_gm);
    int32_t total = shots * nr;
    for (int32_t i = block_idx; i < total; i += block_dim) {
        int32_t s = i / nr;
        int32_t r = i - s * nr;
        int32_t pos = rec_g.GetValue(s * nr + r);
        aw_m3_copy_in(val, ez_g[int64_t(s) * vol + pos], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_m3_copy_out(out_g[(int64_t(s) * sample_steps + rec_t) * nr + r], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Adjoint of source injection (MTE2/MTE3 coherent with vectorized kernels)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m3_adj_source_kernel(
    GM_ADDR lez_gm, GM_ADDR cb_gm,
    GM_ADDR dcbe_gm, GM_ADDR dcbs_gm,
    GM_ADDR src_gm, GM_ADDR q_gm, GM_ADDR gq_gm,
    GM_ADDR geps_gm, GM_ADDR gsig_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t vol) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;

    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 4 * 32);
    auto vBase = ub.Get<float>();
    auto vEz   = vBase[0];
    auto vGq   = vBase[8];
    auto vGeps = vBase[16];
    auto vGsig = vBase[24];

    GlobalTensor<float> lez_g, cb_g, dcbe_g, dcbs_g, q_g, gq_g, geps_g, gsig_g;
    GlobalTensor<int32_t> src_g;
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    dcbe_g.SetGlobalBuffer((__gm__ float*)dcbe_gm);
    dcbs_g.SetGlobalBuffer((__gm__ float*)dcbs_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    gq_g.SetGlobalBuffer((__gm__ float*)gq_gm);
    geps_g.SetGlobalBuffer((__gm__ float*)geps_gm);
    gsig_g.SetGlobalBuffer((__gm__ float*)gsig_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);

    int32_t total = shots * ns;
    for (int32_t idx = 0; idx < total; ++idx) {
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        int32_t pos = src_g.GetValue(idx);
        float cb_v = cb_g.GetValue(pos);
        float dcbe_v = dcbe_g.GetValue(pos);
        float dcbs_v = dcbs_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);

        aw_m3_copy_in(vEz, lez_g[int64_t(s) * vol + pos], 1);
        aw_m3_copy_in(vGeps, geps_g[pos], 1);
        aw_m3_copy_in(vGsig, gsig_g[pos], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        float bar_ez = vEz.GetValue(0);
        vGq.SetValue(0, -cb_v * bar_ez);
        vGeps.SetValue(0, vGeps.GetValue(0) - dcbe_v * q_v * bar_ez);
        vGsig.SetValue(0, vGsig.GetValue(0) - dcbs_v * q_v * bar_ez);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_m3_copy_out(gq_g[(int64_t(s) * ns + i) * nt + t], vGq, 1);
        aw_m3_copy_out(geps_g[pos], vGeps, 1);
        aw_m3_copy_out(gsig_g[pos], vGsig, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// 3D Gradient accumulation for epsilon_r, sigma (48-core vectorized)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m3_bwd_grad_kernel(
    GM_ADDR lex_gm, GM_ADDR ley_gm, GM_ADDR lez_gm,
    GM_ADDR ex_p_gm, GM_ADDR ey_p_gm, GM_ADDR ez_p_gm,
    GM_ADDR ex_a_gm, GM_ADDR ey_a_gm, GM_ADDR ez_ns_gm,
    GM_ADDR ca_gm, GM_ADDR cb_gm,
    GM_ADDR dcae_gm, GM_ADDR dcas_gm, GM_ADDR dcbe_gm, GM_ADDR dcbs_gm,
    GM_ADDR geps_gm, GM_ADDR gsig_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 2;
    int activeY = ly - 2;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M3_ETILE, M3_EWIN);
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
    pipe.InitBuffer(workBuf, 11 * M3_ETILE * sizeof(float));
    auto wBase  = workBuf.Get<float>();
    auto ca     = wBase[0 * M3_ETILE];
    auto cbSafe = wBase[1 * M3_ETILE];
    auto dcaAcc = wBase[2 * M3_ETILE];
    auto dcbAcc = wBase[3 * M3_ETILE];
    auto le     = wBase[4 * M3_ETILE];
    auto ep     = wBase[5 * M3_ETILE];
    auto ea     = wBase[6 * M3_ETILE];
    auto tmp0   = wBase[7 * M3_ETILE];
    auto tmp1   = wBase[8 * M3_ETILE];
    auto gOut   = wBase[9 * M3_ETILE];
    auto xMask  = wBase[10 * M3_ETILE];

    GlobalTensor<float> lex_g, ley_g, lez_g, exp_g, eyp_g, ezp_g, exa_g, eya_g, ezn_g;
    GlobalTensor<float> ca_g, cb_g, dcae_g, dcas_g, dcbe_g, dcbs_g, geps_g, gsig_g;
    lex_g.SetGlobalBuffer((__gm__ float*)lex_gm);
    ley_g.SetGlobalBuffer((__gm__ float*)ley_gm);
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    exp_g.SetGlobalBuffer((__gm__ float*)ex_p_gm);
    eyp_g.SetGlobalBuffer((__gm__ float*)ey_p_gm);
    ezp_g.SetGlobalBuffer((__gm__ float*)ez_p_gm);
    exa_g.SetGlobalBuffer((__gm__ float*)ex_a_gm);
    eya_g.SetGlobalBuffer((__gm__ float*)ey_a_gm);
    ezn_g.SetGlobalBuffer((__gm__ float*)ez_ns_gm);
    ca_g.SetGlobalBuffer((__gm__ float*)ca_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    dcae_g.SetGlobalBuffer((__gm__ float*)dcae_gm);
    dcas_g.SetGlobalBuffer((__gm__ float*)dcas_gm);
    dcbe_g.SetGlobalBuffer((__gm__ float*)dcbe_gm);
    dcbs_g.SetGlobalBuffer((__gm__ float*)dcbs_gm);
    geps_g.SetGlobalBuffer((__gm__ float*)geps_gm);
    gsig_g.SetGlobalBuffer((__gm__ float*)gsig_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 1, 1, ly - 1, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t matPos = loc.local + loc.x0;

        if (loc.x0 != lastMaskX0 || w != lastMaskW) {
            Duplicate(xMask, 1.0f, chunkRows * w);
            PipeBarrier<PIPE_ALL>();
            for (int r = 0; r < chunkRows; ++r) {
                int ro = r * w;
                if (loc.x0 == 0) xMask.SetValue(ro, 0.0f);
                if (loc.x0 + w >= lx) {
                    int xStart = lx - 1 - loc.x0;
                    if (xStart < 0) xStart = 0;
                    for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        aw_load_span(ca, ca_g, matPos, loc.rows, w, pitch);
        aw_load_span(cbSafe, cb_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Maxs(cbSafe, cbSafe, 1e-30f, n);
        Duplicate(tmp0, 1.0f, n);
        Duplicate(dcaAcc, 0.0f, n);
        Duplicate(dcbAcc, 0.0f, n);
        PipeBarrier<PIPE_V>();
        Div(cbSafe, tmp0, cbSafe, n); // cbSafe now holds inv_cb
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        for (int32_t s = 0; s < shots; ++s) {
            int64_t sp = int64_t(s) * vol + matPos;
            // Ex
            aw_load_span(le, lex_g, sp, loc.rows, w, pitch);
            aw_load_span(ep, exp_g, sp, loc.rows, w, pitch);
            aw_load_span(ea, exa_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(tmp0, le, ep, n);
            Mul(tmp1, ca, ep, n);
            PipeBarrier<PIPE_V>();
            Add(dcaAcc, dcaAcc, tmp0, n);
            Sub(tmp1, ea, tmp1, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, tmp1, cbSafe, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, le, tmp1, n);
            PipeBarrier<PIPE_V>();
            Add(dcbAcc, dcbAcc, tmp1, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            // Ey
            aw_load_span(le, ley_g, sp, loc.rows, w, pitch);
            aw_load_span(ep, eyp_g, sp, loc.rows, w, pitch);
            aw_load_span(ea, eya_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(tmp0, le, ep, n);
            Mul(tmp1, ca, ep, n);
            PipeBarrier<PIPE_V>();
            Add(dcaAcc, dcaAcc, tmp0, n);
            Sub(tmp1, ea, tmp1, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, tmp1, cbSafe, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, le, tmp1, n);
            PipeBarrier<PIPE_V>();
            Add(dcbAcc, dcbAcc, tmp1, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            // Ez
            aw_load_span(le, lez_g, sp, loc.rows, w, pitch);
            aw_load_span(ep, ezp_g, sp, loc.rows, w, pitch);
            aw_load_span(ea, ezn_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul(tmp0, le, ep, n);
            Mul(tmp1, ca, ep, n);
            PipeBarrier<PIPE_V>();
            Add(dcaAcc, dcaAcc, tmp0, n);
            Sub(tmp1, ea, tmp1, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, tmp1, cbSafe, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, le, tmp1, n);
            PipeBarrier<PIPE_V>();
            Add(dcbAcc, dcbAcc, tmp1, n);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        Mul(dcaAcc, dcaAcc, xMask, n);
        Mul(dcbAcc, dcbAcc, xMask, n);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

        // Accumulate geps
        aw_load_span(tmp0, dcae_g, matPos, loc.rows, w, pitch);
        aw_load_span(tmp1, dcbe_g, matPos, loc.rows, w, pitch);
        aw_load_span(gOut, geps_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Mul(tmp0, dcaAcc, tmp0, n);
        Mul(tmp1, dcbAcc, tmp1, n);
        PipeBarrier<PIPE_V>();
        Add(tmp0, tmp0, tmp1, n);
        PipeBarrier<PIPE_V>();
        Add(gOut, gOut, tmp0, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(geps_g, gOut, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // Accumulate gsig
        aw_load_span(tmp0, dcas_g, matPos, loc.rows, w, pitch);
        aw_load_span(tmp1, dcbs_g, matPos, loc.rows, w, pitch);
        aw_load_span(gOut, gsig_g, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Mul(tmp0, dcaAcc, tmp0, n);
        Mul(tmp1, dcbAcc, tmp1, n);
        PipeBarrier<PIPE_V>();
        Add(tmp0, tmp0, tmp1, n);
        PipeBarrier<PIPE_V>();
        Add(gOut, gOut, tmp0, n);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(gsig_g, gOut, matPos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// 3D Adjoint of Ex, Ey, Ez: Pass 1 (lc = cb * le * xMask, le = ca * le * xMask)
// Pass 2 reuses aw_m3_fwd_h_kernel(lcx, lcy, lcz, lhx, lhy, lhz, ..., db=-1.0f)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m3_bwd_e_prep_kernel(
    GM_ADDR lex_gm, GM_ADDR ley_gm, GM_ADDR lez_gm,
    GM_ADDR lcx_gm, GM_ADDR lcy_gm, GM_ADDR lcz_gm,
    GM_ADDR ca_gm, GM_ADDR cb_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 2;
    int activeY = ly - 2;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M3_ETILE, M3_EWIN);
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
    pipe.InitBuffer(workBuf, 9 * M3_ETILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto ca    = wBase[0 * M3_ETILE];
    auto cb    = wBase[1 * M3_ETILE];
    auto e0    = wBase[2 * M3_ETILE];
    auto c0    = wBase[3 * M3_ETILE];
    auto e1    = wBase[4 * M3_ETILE];
    auto c1    = wBase[5 * M3_ETILE];
    auto e2    = wBase[6 * M3_ETILE];
    auto c2    = wBase[7 * M3_ETILE];
    auto xMask = wBase[8 * M3_ETILE];

    GlobalTensor<float> lex_g, ley_g, lez_g, lcx_g, lcy_g, lcz_g, ca_g, cb_g;
    lex_g.SetGlobalBuffer((__gm__ float*)lex_gm);
    ley_g.SetGlobalBuffer((__gm__ float*)ley_gm);
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    lcx_g.SetGlobalBuffer((__gm__ float*)lcx_gm);
    lcy_g.SetGlobalBuffer((__gm__ float*)lcy_gm);
    lcz_g.SetGlobalBuffer((__gm__ float*)lcz_gm);
    ca_g.SetGlobalBuffer((__gm__ float*)ca_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) {
        int w = pitch;
        Duplicate(xMask, 1.0f, chunkRows * w);
        PipeBarrier<PIPE_ALL>();
        for (int r = 0; r < chunkRows; ++r) {
            int ro = r * w;
            xMask.SetValue(ro, 0.0f);
            int xStart = lx - 1;
            if (xStart < 0) xStart = 0;
            for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
        }
        PipeBarrier<PIPE_ALL>();
        lastMaskX0 = 0;
        lastMaskW = w;
    }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 1, 1, ly - 1, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;
        bool needMask = (loc.x0 == 0 || loc.x0 + w >= lx);

        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            Duplicate(xMask, 1.0f, chunkRows * w);
            PipeBarrier<PIPE_ALL>();
            for (int r = 0; r < chunkRows; ++r) {
                int ro = r * w;
                if (loc.x0 == 0) xMask.SetValue(ro, 0.0f);
                if (loc.x0 + w >= lx) {
                    int xStart = lx - 1 - loc.x0;
                    if (xStart < 0) xStart = 0;
                    for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        aw_load_span(ca, ca_g, matPos, loc.rows, w, pitch);
        aw_load_span(cb, cb_g, matPos, loc.rows, w, pitch);
        aw_load_span(e0, lex_g, pos, loc.rows, w, pitch);
        aw_load_span(e1, ley_g, pos, loc.rows, w, pitch);
        aw_load_span(e2, lez_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (needMask) {
            Mul(ca, ca, xMask, n);
            Mul(cb, cb, xMask, n);
            PipeBarrier<PIPE_V>();
        }
        Mul(c0, cb, e0, n);
        Mul(e0, ca, e0, n);
        Mul(c1, cb, e1, n);
        Mul(e1, ca, e1, n);
        Mul(c2, cb, e2, n);
        Mul(e2, ca, e2, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lcx_g, c0, pos, loc.rows, w, pitch);
        aw_store_span(lex_g, e0, pos, loc.rows, w, pitch);
        aw_store_span(lcy_g, c1, pos, loc.rows, w, pitch);
        aw_store_span(ley_g, e1, pos, loc.rows, w, pitch);
        aw_store_span(lcz_g, c2, pos, loc.rows, w, pitch);
        aw_store_span(lez_g, e2, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// 3D Adjoint of Hx, Hy, Hz: fused 48-core multi-row UB sliding window
// le += -db * curl_adj(lh) on interior [1..lz-2, 1..ly-2, 1..lx-2]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m3_bwd_h_kernel(
    GM_ADDR lex_gm, GM_ADDR ley_gm, GM_ADDR lez_gm,
    GM_ADDR lhx_gm, GM_ADDR lhy_gm, GM_ADDR lhz_gm,
    int32_t shots, int32_t nz, int32_t ny, int32_t pitch,
    int32_t lz, int32_t ly, int32_t lx,
    float inv_dz, float inv_dy, float inv_dx, float db) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeZ = lz - 2;
    int activeY = ly - 2;
    if (activeZ <= 0 || activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M3_ETILE, M3_EWIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int yChunks = (activeY + fit.rows - 1) / fit.rows;
    int chunkRows = (activeY + yChunks - 1) / yChunks;
    int64_t totalTasks = int64_t(shots) * activeZ * yChunks * fit.xChunks;
    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    if (blkIdx >= totalTasks) return;

    int64_t zStride = int64_t(ny) * pitch;
    int64_t vol = int64_t(nz) * zStride;
    float neg_db = -db;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, 2 * M3_EWIN * sizeof(float));
    pipe.InitBuffer(workBuf, 9 * M3_ETILE * sizeof(float));
    auto winBase = winBuf.Get<float>();
    auto hxWin = winBase[0 * M3_EWIN];
    auto hzWin = winBase[1 * M3_EWIN];
    auto wBase = workBuf.Get<float>();
    auto hy0   = wBase[0 * M3_ETILE];
    auto e0    = wBase[1 * M3_ETILE];
    auto e1    = wBase[2 * M3_ETILE];
    auto a0    = wBase[3 * M3_ETILE];
    auto a1    = wBase[4 * M3_ETILE];
    auto a2    = wBase[5 * M3_ETILE];
    auto t0    = wBase[6 * M3_ETILE];
    auto t1    = wBase[7 * M3_ETILE];
    auto xMask = wBase[8 * M3_ETILE];

    GlobalTensor<float> lex_g, ley_g, lez_g, lhx_g, lhy_g, lhz_g;
    lex_g.SetGlobalBuffer((__gm__ float*)lex_gm);
    ley_g.SetGlobalBuffer((__gm__ float*)ley_gm);
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    lhx_g.SetGlobalBuffer((__gm__ float*)lhx_gm);
    lhy_g.SetGlobalBuffer((__gm__ float*)lhy_gm);
    lhz_g.SetGlobalBuffer((__gm__ float*)lhz_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    if (fit.xChunks == 1) {
        int w = pitch;
        Duplicate(xMask, 1.0f, chunkRows * w);
        PipeBarrier<PIPE_ALL>();
        for (int r = 0; r < chunkRows; ++r) {
            int ro = r * w;
            xMask.SetValue(ro, 0.0f);
            int xStart = lx - 1;
            if (xStart < 0) xStart = 0;
            for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
        }
        PipeBarrier<PIPE_ALL>();
        lastMaskX0 = 0;
        lastMaskW = w;
    }

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, activeZ, 1, 1, ly - 1, chunkRows, fit.span, pitch, ny, vol);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        bool needMask = (loc.x0 == 0 || loc.x0 + w >= lx);

        if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
            Duplicate(xMask, 1.0f, chunkRows * w);
            PipeBarrier<PIPE_ALL>();
            for (int r = 0; r < chunkRows; ++r) {
                int ro = r * w;
                if (loc.x0 == 0) xMask.SetValue(ro, 0.0f);
                if (loc.x0 + w >= lx) {
                    int xStart = lx - 1 - loc.x0;
                    if (xStart < 0) xStart = 0;
                    for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        aw_load_span(hxWin, lhx_g, pos - pitch, loc.rows + 1, w, pitch);
        aw_load_span(hzWin, lhz_g, pos - pitch, loc.rows + 1, w, pitch);
        aw_load_span(hy0, lhy_g, pos, loc.rows, w, pitch);
        aw_load_span(e0, lex_g, pos, loc.rows, w, pitch);
        aw_load_span(a0, lhy_g, pos - zStride, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        aw_load_span(e1, ley_g, pos, loc.rows, w, pitch);
        aw_load_span(a1, lhx_g, pos - zStride, loc.rows, w, pitch);
        aw_load_span_unaligned(a2, lhz_g, pos - 1, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // 1) lex += -db * ((lhz[y] - lhz[y-1])*inv_dy - (lhy[z] - lhy[z-1])*inv_dz)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Sub(t0, hzWin[w], hzWin[0], n);
        Sub(t1, hy0, a0, n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_dy, n);
        Muls(t1, t1, inv_dz, n);
        PipeBarrier<PIPE_V>();
        Sub(t0, t0, t1, n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, neg_db, n);
        PipeBarrier<PIPE_V>();
        Add(e0, e0, t0, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(e0, e0, xMask, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lex_g, e0, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        // 2) ley += -db * ((lhx[z] - lhx[z-1])*inv_dz - (lhz[x] - lhz[x-1])*inv_dx)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Sub(t0, hxWin[w], a1, n);
        Sub(t1, hzWin[w], a2, n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_dz, n);
        Muls(t1, t1, inv_dx, n);
        PipeBarrier<PIPE_V>();
        Sub(t0, t0, t1, n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, neg_db, n);
        PipeBarrier<PIPE_V>();
        Add(e1, e1, t0, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(e1, e1, xMask, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        aw_store_span(ley_g, e1, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

        // 3) lez += -db * ((lhy[x] - lhy[x-1])*inv_dx - (lhx[y] - lhx[y-1])*inv_dy)
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        aw_load_span(e0, lez_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(a0, lhy_g, pos - 1, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Sub(t0, hy0, a0, n);
        Sub(t1, hxWin[w], hxWin[0], n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, inv_dx, n);
        Muls(t1, t1, inv_dy, n);
        PipeBarrier<PIPE_V>();
        Sub(t0, t0, t1, n);
        PipeBarrier<PIPE_V>();
        Muls(t0, t0, neg_db, n);
        PipeBarrier<PIPE_V>();
        Add(e0, e0, t0, n);
        if (needMask) {
            PipeBarrier<PIPE_V>();
            Mul(e0, e0, xMask, n);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lez_g, e0, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// 3D Adjoint of receiver recording (48-core parallel DataCopyPad)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m3_inject_rec_kernel(
    GM_ADDR lez_gm, GM_ADDR rec_gm, GM_ADDR grad_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t vol) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> lez_g, grad_g;
    GlobalTensor<int32_t> rec_g;
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    grad_g.SetGlobalBuffer((__gm__ float*)grad_gm);
    rec_g.SetGlobalBuffer((__gm__ int32_t*)rec_gm);
    int32_t total = shots * nr;
    for (int32_t i = block_idx; i < total; i += block_dim) {
        int32_t s = i / nr;
        int32_t r = i - s * nr;
        int64_t off = int64_t(s) * vol + rec_g.GetValue(s * nr + r);
        float gv = grad_g.GetValue((int64_t(s) * sample_steps + rec_t) * nr + r);
        aw_m3_copy_in(val, lez_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + gv);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_m3_copy_out(lez_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
