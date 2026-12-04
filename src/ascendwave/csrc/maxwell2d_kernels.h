#pragma once

#include <kernel_operator.h>
#include <cstdint>
using namespace AscendC;
#include "ub_tile_copy.h"

namespace {

constexpr int32_t M2_ALIGN = 8;
constexpr int32_t M2_HTILE = 2048;
constexpr int32_t M2_HWIN  = 3072;
constexpr int32_t M2_ETILE = 2048;
constexpr int32_t M2_EWIN  = 3072;

__aicore__ inline void aw_m2_copy_in(
    LocalTensor<float> dst,
    GlobalTensor<float> src,
    int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
    DataCopyPad(dst, src, cp, pad);
}

__aicore__ inline void aw_m2_copy_out(
    GlobalTensor<float> dst,
    LocalTensor<float> src,
    int32_t count) {
    DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPad(dst, src, cp);
}

} // namespace

// ---------------------------------------------------------------------------
// Forward Hx & Hy update: 48-core multi-row UB sliding window + aligned DataCopy
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_fwd_hx_hy_kernel(
    GM_ADDR ez_gm,
    GM_ADDR hx_gm,
    GM_ADDR hy_gm,
    GM_ADDR ph_y_gm,
    GM_ADDR ph_x_gm,
    GM_ADDR bhy_gm,
    GM_ADDR ahy_gm,
    GM_ADDR bhx_gm,
    GM_ADDR ahx_gm,
    int32_t shots,
    int32_t ny,
    int32_t pitch,
    int32_t ly,
    int32_t lx,
    float inv_dy,
    float inv_dx,
    float db) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M2_HTILE, M2_HWIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, M2_HWIN * sizeof(float));
    pipe.InitBuffer(workBuf, 7 * M2_HTILE * sizeof(float));
    auto ezWin = winBuf.Get<float>();
    auto wBase = workBuf.Get<float>();
    auto ezR   = wBase[0 * M2_HTILE];
    auto ph    = wBase[1 * M2_HTILE];
    auto h     = wBase[2 * M2_HTILE];
    auto tmp   = wBase[3 * M2_HTILE];
    auto tmp2  = wBase[4 * M2_HTILE];
    auto bh    = wBase[5 * M2_HTILE];
    auto ah    = wBase[6 * M2_HTILE];

    GlobalTensor<float> ez_g, hx_g, hy_g, phy_g, phx_g, bhy_g, ahy_g, bhx_g, ahx_g;
    ez_g.SetGlobalBuffer((__gm__ float*)ez_gm);
    hx_g.SetGlobalBuffer((__gm__ float*)hx_gm);
    hy_g.SetGlobalBuffer((__gm__ float*)hy_gm);
    phy_g.SetGlobalBuffer((__gm__ float*)ph_y_gm);
    phx_g.SetGlobalBuffer((__gm__ float*)ph_x_gm);
    bhy_g.SetGlobalBuffer((__gm__ float*)bhy_gm);
    ahy_g.SetGlobalBuffer((__gm__ float*)ahy_gm);
    bhx_g.SetGlobalBuffer((__gm__ float*)bhx_gm);
    ahx_g.SetGlobalBuffer((__gm__ float*)ahx_gm);

    // 1) Hx: y in [0..ly-2], x in [0..lx-1]
    {
        int activeY = ly - 1;
        if (activeY > 0) {
            int yChunks = (activeY + fit.rows - 1) / fit.rows;
            int chunkRows = (activeY + yChunks - 1) / yChunks;
            int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
            for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
                AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 0, activeY, chunkRows, fit.span, pitch, 0, plane);
                int w = loc.width;
                int n = loc.rows * w;
                int64_t pos = loc.at + loc.x0;

                aw_load_span(ezWin, ez_g, pos, loc.rows + 1, w, pitch);
                aw_load_span(ph, phy_g, pos, loc.rows, w, pitch);
                aw_load_span(h, hx_g, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                Sub(tmp, ezWin[w], ezWin[0], n);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, inv_dy, n);
                PipeBarrier<PIPE_V>();
                for (int r = 0; r < loc.rows; ++r) {
                    int ro = r * w;
                    float bhy_v = bhy_g.GetValue(loc.y + r);
                    float ahy_v = ahy_g.GetValue(loc.y + r);
                    Muls(ph[ro], ph[ro], bhy_v, w);
                    Muls(tmp2[ro], tmp[ro], ahy_v, w);
                }
                PipeBarrier<PIPE_V>();
                Add(ph, ph, tmp2, n);
                PipeBarrier<PIPE_V>();
                Add(tmp, tmp, ph, n);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, -db, n);
                PipeBarrier<PIPE_V>();
                Add(h, h, tmp, n);

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(phy_g, ph, pos, loc.rows, w, pitch);
                aw_store_span(hx_g, h, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // 2) Hy: y in [0..ly-1], x in [0..lx-2]
    {
        int activeY = ly;
        int yChunks = (activeY + fit.rows - 1) / fit.rows;
        int chunkRows = (activeY + yChunks - 1) / yChunks;
        int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 0, activeY, chunkRows, fit.span, pitch, 0, plane);
            int w = loc.width;
            int n = loc.rows * w;
            int64_t pos = loc.at + loc.x0;
            aw_load_span(ezWin, ez_g, pos, loc.rows, w, pitch);
            aw_load_span_unaligned(ezR, ez_g, pos + 1, loc.rows, w, pitch);
            aw_load_span(ph, phx_g, pos, loc.rows, w, pitch);
            aw_load_span(h, hy_g, pos, loc.rows, w, pitch);
            DataCopy(bh, bhx_g[loc.x0], w);
            DataCopy(ah, ahx_g[loc.x0], w);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Sub(tmp, ezR, ezWin, n);
            PipeBarrier<PIPE_V>();
            Muls(tmp, tmp, inv_dx, n);
            PipeBarrier<PIPE_V>();
            for (int r = 0; r < loc.rows; ++r) {
                int ro = r * w;
                Mul(ph[ro], ph[ro], bh, w);
                Mul(tmp2[ro], tmp[ro], ah, w);
            }
            PipeBarrier<PIPE_V>();
            Add(ph, ph, tmp2, n);
            PipeBarrier<PIPE_V>();
            Add(tmp, tmp, ph, n);
            PipeBarrier<PIPE_V>();
            Muls(tmp, tmp, db, n);
            PipeBarrier<PIPE_V>();
            Add(h, h, tmp, n);
            PipeBarrier<PIPE_V>();

            if (loc.x0 + w >= lx) {
                int xStart = lx - 1 - loc.x0;
                if (xStart < 0) xStart = 0;
                for (int r = 0; r < loc.rows; ++r) {
                    int ro = r * w;
                    for (int c = xStart; c < w; ++c) {
                        ph.SetValue(ro + c, 0.0f);
                        h.SetValue(ro + c, 0.0f);
                    }
                }
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(phx_g, ph, pos, loc.rows, w, pitch);
            aw_store_span(hy_g, h, pos, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ---------------------------------------------------------------------------
// Forward Ez update: 48-core multi-row UB sliding window + aligned DataCopy
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_fwd_ez_kernel(
    GM_ADDR ez_gm,
    GM_ADDR hx_gm,
    GM_ADDR hy_gm,
    GM_ADDR pe_y_gm,
    GM_ADDR pe_x_gm,
    GM_ADDR ca_gm,
    GM_ADDR cb_gm,
    GM_ADDR bey_gm,
    GM_ADDR aey_gm,
    GM_ADDR bex_gm,
    GM_ADDR aex_gm,
    int32_t shots,
    int32_t ny,
    int32_t pitch,
    int32_t ly,
    int32_t lx,
    float inv_dy,
    float inv_dx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 2;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M2_ETILE, M2_EWIN);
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
    pipe.InitBuffer(winBuf, M2_EWIN * sizeof(float));
    pipe.InitBuffer(workBuf, 11 * M2_ETILE * sizeof(float));
    auto hxWin = winBuf.Get<float>();
    auto wBase = workBuf.Get<float>();
    auto ez    = wBase[0 * M2_ETILE];
    auto hy0   = wBase[1 * M2_ETILE];
    auto hyL   = wBase[2 * M2_ETILE];
    auto pex   = wBase[3 * M2_ETILE];
    auto pey   = wBase[4 * M2_ETILE];
    auto ca    = wBase[5 * M2_ETILE];
    auto cb    = wBase[6 * M2_ETILE];
    auto dhx   = wBase[7 * M2_ETILE];
    auto tmp   = wBase[8 * M2_ETILE];
    auto bex   = wBase[9 * M2_ETILE];
    auto aex   = wBase[10 * M2_ETILE];

    GlobalTensor<float> ez_g, hx_g, hy_g, pey_g, pex_g, ca_g, cb_g, bey_g, aey_g, bex_g, aex_g;
    ez_g.SetGlobalBuffer((__gm__ float*)ez_gm);
    hx_g.SetGlobalBuffer((__gm__ float*)hx_gm);
    hy_g.SetGlobalBuffer((__gm__ float*)hy_gm);
    pey_g.SetGlobalBuffer((__gm__ float*)pe_y_gm);
    pex_g.SetGlobalBuffer((__gm__ float*)pe_x_gm);
    ca_g.SetGlobalBuffer((__gm__ float*)ca_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    bey_g.SetGlobalBuffer((__gm__ float*)bey_gm);
    aey_g.SetGlobalBuffer((__gm__ float*)aey_gm);
    bex_g.SetGlobalBuffer((__gm__ float*)bex_gm);
    aex_g.SetGlobalBuffer((__gm__ float*)aex_gm);

    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 1, ly - 1, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;

        aw_load_span(hxWin, hx_g, pos - pitch, loc.rows + 1, w, pitch);
        aw_load_span(ez, ez_g, pos, loc.rows, w, pitch);
        aw_load_span(hy0, hy_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(hyL, hy_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(pex, pex_g, pos, loc.rows, w, pitch);
        aw_load_span(pey, pey_g, pos, loc.rows, w, pitch);
        aw_load_span(ca, ca_g, matPos, loc.rows, w, pitch);
        aw_load_span(cb, cb_g, matPos, loc.rows, w, pitch);
        DataCopy(bex, bex_g[loc.x0], w);
        DataCopy(aex, aex_g[loc.x0], w);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Sub(hy0, hy0, hyL, n);
        Sub(dhx, hxWin[w], hxWin[0], n);
        PipeBarrier<PIPE_V>();
        Muls(hy0, hy0, inv_dx, n);
        Muls(dhx, dhx, inv_dy, n);
        PipeBarrier<PIPE_V>();

        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            Mul(pex[ro], pex[ro], bex, w);
            Mul(tmp[ro], hy0[ro], aex, w);
        }
        PipeBarrier<PIPE_V>();
        Add(pex, pex, tmp, n);

        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            float bey_v = bey_g.GetValue(loc.y + r);
            float aey_v = aey_g.GetValue(loc.y + r);
            Muls(pey[ro], pey[ro], bey_v, w);
            Muls(tmp[ro], dhx[ro], aey_v, w);
        }
        PipeBarrier<PIPE_V>();
        Add(pey, pey, tmp, n);
        PipeBarrier<PIPE_V>();

        Add(hy0, hy0, pex, n);
        Add(dhx, dhx, pey, n);
        PipeBarrier<PIPE_V>();
        Sub(tmp, hy0, dhx, n);
        PipeBarrier<PIPE_V>();

        Mul(ez, ez, ca, n);
        Mul(tmp, tmp, cb, n);
        PipeBarrier<PIPE_V>();
        Add(ez, ez, tmp, n);
        PipeBarrier<PIPE_V>();

        if (loc.x0 == 0) {
            for (int r = 0; r < loc.rows; ++r) {
                int ro = r * w;
                ez.SetValue(ro, 0.0f);
                pex.SetValue(ro, 0.0f);
                pey.SetValue(ro, 0.0f);
            }
        }
        if (loc.x0 + w >= lx) {
            int xStart = lx - 1 - loc.x0;
            if (xStart < 0) xStart = 0;
            for (int r = 0; r < loc.rows; ++r) {
                int ro = r * w;
                for (int c = xStart; c < w; ++c) {
                    ez.SetValue(ro + c, 0.0f);
                    pex.SetValue(ro + c, 0.0f);
                    pey.SetValue(ro + c, 0.0f);
                }
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(pex_g, pex, pos, loc.rows, w, pitch);
        aw_store_span(pey_g, pey, pos, loc.rows, w, pitch);
        aw_store_span(ez_g, ez, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Source injection: ez[s, src[s, i]] -= cb[src[s, i]] * q[s, i, t]
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_inject_source_kernel(
    GM_ADDR ez_gm,
    GM_ADDR cb_gm,
    GM_ADDR src_gm,
    GM_ADDR q_gm,
    int32_t shots,
    int32_t ns,
    int32_t nt,
    int32_t t,
    int32_t plane,
    float sign) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = AscendC::GetBlockIdx();
    int32_t block_dim = AscendC::GetBlockNum();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    AscendC::GlobalTensor<float> ez_g, cb_g, q_g;
    AscendC::GlobalTensor<int32_t> src_g;
    ez_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ez_gm));
    cb_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cb_gm));
    q_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_gm));
    src_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_gm));

    int32_t total = shots * ns;
    for (int32_t idx = block_idx; idx < total; idx += block_dim) {
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        int32_t pos = src_g.GetValue(idx);
        float cb_v = cb_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);
        aw_m2_copy_in(val, ez_g[s * plane + pos], 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        val.SetValue(0, val.GetValue(0) + sign * cb_v * q_v);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        aw_m2_copy_out(ez_g[s * plane + pos], val, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}

// ---------------------------------------------------------------------------
// Adjoint of source injection (MTE2/MTE3 coherent with vectorized kernels)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_adj_source_kernel(
    GM_ADDR lez_gm,
    GM_ADDR cb_gm,
    GM_ADDR dcb_deps_gm,
    GM_ADDR dcb_dsig_gm,
    GM_ADDR src_gm,
    GM_ADDR q_gm,
    GM_ADDR gq_gm,
    GM_ADDR geps_gm,
    GM_ADDR gsig_gm,
    int32_t shots,
    int32_t ns,
    int32_t nt,
    int32_t t,
    int32_t plane) {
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

    GlobalTensor<float> lez_g, cb_g, dcb_e_g, dcb_s_g, q_g, gq_g, geps_g, gsig_g;
    GlobalTensor<int32_t> src_g;
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    dcb_e_g.SetGlobalBuffer((__gm__ float*)dcb_deps_gm);
    dcb_s_g.SetGlobalBuffer((__gm__ float*)dcb_dsig_gm);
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
        float dcbe_v = dcb_e_g.GetValue(pos);
        float dcbs_v = dcb_s_g.GetValue(pos);
        float q_v = q_g.GetValue((s * ns + i) * nt + t);

        aw_m2_copy_in(vEz, lez_g[int64_t(s) * plane + pos], 1);
        aw_m2_copy_in(vGeps, geps_g[pos], 1);
        aw_m2_copy_in(vGsig, gsig_g[pos], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        float bar_ez = vEz.GetValue(0);
        vGq.SetValue(0, -cb_v * bar_ez);
        vGeps.SetValue(0, vGeps.GetValue(0) - dcbe_v * q_v * bar_ez);
        vGsig.SetValue(0, vGsig.GetValue(0) - dcbs_v * q_v * bar_ez);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_m2_copy_out(gq_g[(int64_t(s) * ns + i) * nt + t], vGq, 1);
        aw_m2_copy_out(geps_g[pos], vGeps, 1);
        aw_m2_copy_out(gsig_g[pos], vGsig, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Gradient accumulation for epsilon_r and sigma from Ez update (48-core vec)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_bwd_ez_grad_kernel(
    GM_ADDR lez_gm,
    GM_ADDR ez_prev_gm,
    GM_ADDR ez_no_src_gm,
    GM_ADDR ca_gm,
    GM_ADDR cb_gm,
    GM_ADDR dca_deps_gm,
    GM_ADDR dca_dsig_gm,
    GM_ADDR dcb_deps_gm,
    GM_ADDR dcb_dsig_gm,
    GM_ADDR geps_gm,
    GM_ADDR gsig_gm,
    int32_t shots,
    int32_t ny,
    int32_t pitch,
    int32_t ly,
    int32_t lx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 2;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M2_ETILE, M2_EWIN);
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
    pipe.InitBuffer(workBuf, 11 * M2_ETILE * sizeof(float));
    auto wBase  = workBuf.Get<float>();
    auto ca     = wBase[0 * M2_ETILE];
    auto cbSafe = wBase[1 * M2_ETILE];
    auto dcaAcc = wBase[2 * M2_ETILE];
    auto dcbAcc = wBase[3 * M2_ETILE];
    auto lez    = wBase[4 * M2_ETILE];
    auto ezp    = wBase[5 * M2_ETILE];
    auto ezn    = wBase[6 * M2_ETILE];
    auto tmp0   = wBase[7 * M2_ETILE];
    auto tmp1   = wBase[8 * M2_ETILE];
    auto gOut   = wBase[9 * M2_ETILE];
    auto xMask  = wBase[10 * M2_ETILE];

    GlobalTensor<float> lez_g, ezp_g, ezn_g, ca_g, cb_g, dcae_g, dcas_g, dcbe_g, dcbs_g, geps_g, gsig_g;
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    ezp_g.SetGlobalBuffer((__gm__ float*)ez_prev_gm);
    ezn_g.SetGlobalBuffer((__gm__ float*)ez_no_src_gm);
    ca_g.SetGlobalBuffer((__gm__ float*)ca_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    dcae_g.SetGlobalBuffer((__gm__ float*)dca_deps_gm);
    dcas_g.SetGlobalBuffer((__gm__ float*)dca_dsig_gm);
    dcbe_g.SetGlobalBuffer((__gm__ float*)dcb_deps_gm);
    dcbs_g.SetGlobalBuffer((__gm__ float*)dcb_dsig_gm);
    geps_g.SetGlobalBuffer((__gm__ float*)geps_gm);
    gsig_g.SetGlobalBuffer((__gm__ float*)gsig_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 1, ly - 1, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t matPos = loc.local + loc.x0;

        if (loc.x0 != lastMaskX0 || w != lastMaskW) {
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
            int64_t sp = int64_t(s) * plane + matPos;
            aw_load_span(lez, lez_g, sp, loc.rows, w, pitch);
            aw_load_span(ezp, ezp_g, sp, loc.rows, w, pitch);
            aw_load_span(ezn, ezn_g, sp, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Mul(tmp0, lez, ezp, n);
            Mul(tmp1, ca, ezp, n);
            PipeBarrier<PIPE_V>();
            Add(dcaAcc, dcaAcc, tmp0, n);
            Sub(tmp1, ezn, tmp1, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, tmp1, cbSafe, n);
            PipeBarrier<PIPE_V>();
            Mul(tmp1, lez, tmp1, n);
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
// Adjoint of Ez update: Pass 1 (prep ldhx_dy, ldhy_dx and update lez/lpe)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_bwd_ez_prep_kernel(
    GM_ADDR lez_gm,
    GM_ADDR lpe_y_gm,
    GM_ADDR lpe_x_gm,
    GM_ADDR tmp_y_gm,
    GM_ADDR tmp_x_gm,
    GM_ADDR ca_gm,
    GM_ADDR cb_gm,
    GM_ADDR bey_gm,
    GM_ADDR aey_gm,
    GM_ADDR bex_gm,
    GM_ADDR aex_gm,
    int32_t shots,
    int32_t ny,
    int32_t pitch,
    int32_t ly,
    int32_t lx,
    float inv_dy,
    float inv_dx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 2;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M2_ETILE, M2_EWIN);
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
    pipe.InitBuffer(workBuf, 12 * M2_ETILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto lez   = wBase[0 * M2_ETILE];
    auto lpex  = wBase[1 * M2_ETILE];
    auto lpey  = wBase[2 * M2_ETILE];
    auto ca    = wBase[3 * M2_ETILE];
    auto cb    = wBase[4 * M2_ETILE];
    auto lcurl = wBase[5 * M2_ETILE];
    auto tmp0  = wBase[6 * M2_ETILE];
    auto tmp1  = wBase[7 * M2_ETILE];
    auto bex   = wBase[8 * M2_ETILE];
    auto aex   = wBase[9 * M2_ETILE];
    auto xMask = wBase[10 * M2_ETILE];
    auto xInv  = wBase[11 * M2_ETILE];

    GlobalTensor<float> lez_g, lpey_g, lpex_g, tmpy_g, tmpx_g, ca_g, cb_g, bey_g, aey_g, bex_g, aex_g;
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    lpey_g.SetGlobalBuffer((__gm__ float*)lpe_y_gm);
    lpex_g.SetGlobalBuffer((__gm__ float*)lpe_x_gm);
    tmpy_g.SetGlobalBuffer((__gm__ float*)tmp_y_gm);
    tmpx_g.SetGlobalBuffer((__gm__ float*)tmp_x_gm);
    ca_g.SetGlobalBuffer((__gm__ float*)ca_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    bey_g.SetGlobalBuffer((__gm__ float*)bey_gm);
    aey_g.SetGlobalBuffer((__gm__ float*)aey_gm);
    bex_g.SetGlobalBuffer((__gm__ float*)bex_gm);
    aex_g.SetGlobalBuffer((__gm__ float*)aex_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 1, ly - 1, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;
        int64_t matPos = loc.local + loc.x0;

        if (loc.x0 != lastMaskX0 || w != lastMaskW) {
            int nMax = chunkRows * w;
            Duplicate(xMask, 1.0f, nMax);
            Duplicate(xInv, 0.0f, nMax);
            PipeBarrier<PIPE_ALL>();
            for (int r = 0; r < chunkRows; ++r) {
                int ro = r * w;
                if (loc.x0 == 0) { xMask.SetValue(ro, 0.0f); xInv.SetValue(ro, 1.0f); }
                if (loc.x0 + w >= lx) {
                    int xStart = lx - 1 - loc.x0;
                    if (xStart < 0) xStart = 0;
                    for (int c = xStart; c < w; ++c) { xMask.SetValue(ro + c, 0.0f); xInv.SetValue(ro + c, 1.0f); }
                }
            }
            PipeBarrier<PIPE_ALL>();
            lastMaskX0 = loc.x0;
            lastMaskW = w;
        }

        aw_load_span(lez, lez_g, pos, loc.rows, w, pitch);
        aw_load_span(lpex, lpex_g, pos, loc.rows, w, pitch);
        aw_load_span(lpey, lpey_g, pos, loc.rows, w, pitch);
        aw_load_span(ca, ca_g, matPos, loc.rows, w, pitch);
        aw_load_span(cb, cb_g, matPos, loc.rows, w, pitch);
        DataCopy(bex, bex_g[loc.x0], w);
        DataCopy(aex, aex_g[loc.x0], w);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // lcurl = cb * lez * xMask (0 on boundary x=0, x>=lx-1)
        Mul(lcurl, cb, lez, n);
        PipeBarrier<PIPE_V>();
        Mul(lcurl, lcurl, xMask, n);

        // lez_new = xMask * (ca * lez) + xInv * lez
        Mul(tmp0, ca, lez, n);
        Mul(tmp1, xInv, lez, n);
        PipeBarrier<PIPE_V>();
        Mul(tmp0, tmp0, xMask, n);
        PipeBarrier<PIPE_V>();
        Add(lez, tmp0, tmp1, n);

        // lpex_tmp = lpex + lcurl; ldhy_dx = (lcurl + aex * lpex_tmp) * inv_dx * xMask
        // lpex_new = xMask * (bex * lpex_tmp) + xInv * lpex
        Add(tmp0, lpex, lcurl, n);
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            Mul(tmp1[ro], tmp0[ro], aex, w);
            Mul(ca[ro], tmp0[ro], bex, w);
        }
        PipeBarrier<PIPE_V>();
        Add(tmp1, tmp1, lcurl, n);
        PipeBarrier<PIPE_V>();
        Muls(tmp1, tmp1, inv_dx, n);
        PipeBarrier<PIPE_V>();
        Mul(tmp1, tmp1, xMask, n); // tmp1 = ldhy_dx
        Mul(ca, ca, xMask, n);
        Mul(cb, lpex, xInv, n);
        PipeBarrier<PIPE_V>();
        Add(lpex, ca, cb, n);

        // lpey_tmp = lpey - lcurl; ldhx_dy = (-lcurl + aey * lpey_tmp) * inv_dy * xMask
        // lpey_new = xMask * (bey * lpey_tmp) + xInv * lpey
        Sub(tmp0, lpey, lcurl, n);
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < loc.rows; ++r) {
            int ro = r * w;
            float bey_v = bey_g.GetValue(loc.y + r);
            float aey_v = aey_g.GetValue(loc.y + r);
            Muls(ca[ro], tmp0[ro], bey_v, w);
            Muls(tmp0[ro], tmp0[ro], aey_v, w);
        }
        PipeBarrier<PIPE_V>();
        Sub(tmp0, tmp0, lcurl, n);
        PipeBarrier<PIPE_V>();
        Muls(tmp0, tmp0, inv_dy, n);
        PipeBarrier<PIPE_V>();
        Mul(tmp0, tmp0, xMask, n); // tmp0 = ldhx_dy
        Mul(ca, ca, xMask, n);
        Mul(cb, lpey, xInv, n);
        PipeBarrier<PIPE_V>();
        Add(lpey, ca, cb, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lez_g, lez, pos, loc.rows, w, pitch);
        aw_store_span(lpex_g, lpex, pos, loc.rows, w, pitch);
        aw_store_span(lpey_g, lpey, pos, loc.rows, w, pitch);
        aw_store_span(tmpy_g, tmp0, pos, loc.rows, w, pitch);
        aw_store_span(tmpx_g, tmp1, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ---------------------------------------------------------------------------
// Adjoint of Ez update: Pass 2 (gather into lhx and lhy, 48-core vec)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_bwd_ez_gather_kernel(
    GM_ADDR lhx_gm,
    GM_ADDR lhy_gm,
    GM_ADDR tmp_y_gm,
    GM_ADDR tmp_x_gm,
    int32_t shots,
    int32_t ny,
    int32_t pitch,
    int32_t ly,
    int32_t lx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M2_HTILE, M2_HWIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> winBuf, workBuf;
    pipe.InitBuffer(winBuf, M2_HWIN * sizeof(float));
    pipe.InitBuffer(workBuf, 3 * M2_HTILE * sizeof(float));
    auto tWin  = winBuf.Get<float>();
    auto wBase = workBuf.Get<float>();
    auto h     = wBase[0 * M2_HTILE];
    auto tR    = wBase[1 * M2_HTILE];
    auto diff  = wBase[2 * M2_HTILE];

    GlobalTensor<float> lhx_g, lhy_g, tmpy_g, tmpx_g;
    lhx_g.SetGlobalBuffer((__gm__ float*)lhx_gm);
    lhy_g.SetGlobalBuffer((__gm__ float*)lhy_gm);
    tmpy_g.SetGlobalBuffer((__gm__ float*)tmp_y_gm);
    tmpx_g.SetGlobalBuffer((__gm__ float*)tmp_x_gm);

    // 1) lhx(y, x) += tmp_y(y, x) - tmp_y(y + 1, x), y in [0..ly-2]
    {
        int activeY = ly - 1;
        if (activeY > 0) {
            int yChunks = (activeY + fit.rows - 1) / fit.rows;
            int chunkRows = (activeY + yChunks - 1) / yChunks;
            int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
            for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
                AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 0, activeY, chunkRows, fit.span, pitch, 0, plane);
                int w = loc.width;
                int n = loc.rows * w;
                int64_t pos = loc.at + loc.x0;

                aw_load_span(tWin, tmpy_g, pos, loc.rows + 1, w, pitch);
                aw_load_span(h, lhx_g, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                if (loc.y == 0) {
                    Duplicate(tWin[0], 0.0f, w);
                    PipeBarrier<PIPE_V>();
                }
                Sub(diff, tWin[0], tWin[w], n);
                PipeBarrier<PIPE_V>();
                Add(h, h, diff, n);

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(lhx_g, h, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // 2) lhy(y, x) += tmp_x(y, x) - tmp_x(y, x + 1), y in [1..ly-2]
    {
        int activeY = ly - 2;
        if (activeY > 0) {
            int yChunks = (activeY + fit.rows - 1) / fit.rows;
            int chunkRows = (activeY + yChunks - 1) / yChunks;
            int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
            for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
                AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 1, ly - 1, chunkRows, fit.span, pitch, 0, plane);
                int w = loc.width;
                int n = loc.rows * w;
                int64_t pos = loc.at + loc.x0;

                aw_load_span(tWin, tmpx_g, pos, loc.rows, w, pitch);
                aw_load_span_unaligned(tR, tmpx_g, pos + 1, loc.rows, w, pitch);
                aw_load_span(h, lhy_g, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                if (loc.x0 + w >= lx) {
                    int xStart = lx - 1 - loc.x0;
                    if (xStart < 0) xStart = 0;
                    PipeBarrier<PIPE_ALL>();
                    for (int r = 0; r < loc.rows; ++r) {
                        int ro = r * w;
                        for (int c = xStart; c < w; ++c) tR.SetValue(ro + c, 0.0f);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                Sub(diff, tWin[0], tR, n);
                PipeBarrier<PIPE_V>();
                Add(h, h, diff, n);

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(lhy_g, h, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Adjoint of Hx & Hy updates: Pass 1 (prep ldez_dy, ldez_dx, update lph)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_bwd_h_prep_kernel(
    GM_ADDR lhx_gm,
    GM_ADDR lhy_gm,
    GM_ADDR lph_y_gm,
    GM_ADDR lph_x_gm,
    GM_ADDR tmp_y_gm,
    GM_ADDR tmp_x_gm,
    GM_ADDR bhy_gm,
    GM_ADDR ahy_gm,
    GM_ADDR bhx_gm,
    GM_ADDR ahx_gm,
    int32_t shots,
    int32_t ny,
    int32_t pitch,
    int32_t ly,
    int32_t lx,
    float inv_dy,
    float inv_dx,
    float db) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M2_HTILE, M2_HWIN);
    if (fit.rows < 1 || fit.span < 8) return;

    int64_t blkIdx = int64_t(GetBlockIdx());
    int64_t blkNum = int64_t(GetBlockNum());
    int64_t plane = int64_t(ny) * pitch;

    TPipe pipe;
    TBuf<TPosition::VECCALC> workBuf;
    pipe.InitBuffer(workBuf, 7 * M2_HTILE * sizeof(float));
    auto wBase = workBuf.Get<float>();
    auto lh    = wBase[0 * M2_HTILE];
    auto lph   = wBase[1 * M2_HTILE];
    auto tmp0  = wBase[2 * M2_HTILE];
    auto tmp1  = wBase[3 * M2_HTILE];
    auto bh    = wBase[4 * M2_HTILE];
    auto ah    = wBase[5 * M2_HTILE];
    auto xMask = wBase[6 * M2_HTILE];

    GlobalTensor<float> lhx_g, lhy_g, lphy_g, lphx_g, tmpy_g, tmpx_g, bhy_g, ahy_g, bhx_g, ahx_g;
    lhx_g.SetGlobalBuffer((__gm__ float*)lhx_gm);
    lhy_g.SetGlobalBuffer((__gm__ float*)lhy_gm);
    lphy_g.SetGlobalBuffer((__gm__ float*)lph_y_gm);
    lphx_g.SetGlobalBuffer((__gm__ float*)lph_x_gm);
    tmpy_g.SetGlobalBuffer((__gm__ float*)tmp_y_gm);
    tmpx_g.SetGlobalBuffer((__gm__ float*)tmp_x_gm);
    bhy_g.SetGlobalBuffer((__gm__ float*)bhy_gm);
    ahy_g.SetGlobalBuffer((__gm__ float*)ahy_gm);
    bhx_g.SetGlobalBuffer((__gm__ float*)bhx_gm);
    ahx_g.SetGlobalBuffer((__gm__ float*)ahx_gm);

    // 1) Hx: y in [0..ly-2], x in [0..lx-1]
    {
        int activeY = ly - 1;
        if (activeY > 0) {
            int yChunks = (activeY + fit.rows - 1) / fit.rows;
            int chunkRows = (activeY + yChunks - 1) / yChunks;
            int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
            int lastMaskX0 = -1, lastMaskW = -1;
            for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
                AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 0, activeY, chunkRows, fit.span, pitch, 0, plane);
                int w = loc.width;
                int n = loc.rows * w;
                int64_t pos = loc.at + loc.x0;
                bool needMask = (loc.x0 + w > lx);
                if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
                    Duplicate(xMask, 1.0f, chunkRows * w);
                    PipeBarrier<PIPE_ALL>();
                    int xStart = lx - loc.x0;
                    if (xStart < 0) xStart = 0;
                    for (int r = 0; r < chunkRows; ++r) {
                        int ro = r * w;
                        for (int c = xStart; c < w; ++c) xMask.SetValue(ro + c, 0.0f);
                    }
                    PipeBarrier<PIPE_ALL>();
                    lastMaskX0 = loc.x0;
                    lastMaskW = w;
                }

                aw_load_span(lh, lhx_g, pos, loc.rows, w, pitch);
                aw_load_span(lph, lphy_g, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                Muls(tmp0, lh, -db, n);
                PipeBarrier<PIPE_V>();
                Add(lph, lph, tmp0, n);
                PipeBarrier<PIPE_V>();
                for (int r = 0; r < loc.rows; ++r) {
                    int ro = r * w;
                    float bhy_v = bhy_g.GetValue(loc.y + r);
                    float ahy_v = ahy_g.GetValue(loc.y + r);
                    Muls(tmp1[ro], lph[ro], ahy_v, w);
                    Muls(lph[ro], lph[ro], bhy_v, w);
                }
                PipeBarrier<PIPE_V>();
                Add(tmp0, tmp0, tmp1, n);
                PipeBarrier<PIPE_V>();
                Muls(tmp0, tmp0, inv_dy, n);
                if (needMask) {
                    PipeBarrier<PIPE_V>();
                    Mul(tmp0, tmp0, xMask, n);
                    Mul(lph, lph, xMask, n);
                }

                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                aw_store_span(lphy_g, lph, pos, loc.rows, w, pitch);
                aw_store_span(tmpy_g, tmp0, pos, loc.rows, w, pitch);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // 2) Hy: y in [0..ly-1], x in [0..lx-2]
    {
        int activeY = ly;
        int yChunks = (activeY + fit.rows - 1) / fit.rows;
        int chunkRows = (activeY + yChunks - 1) / yChunks;
        int64_t totalTasks = int64_t(shots) * yChunks * fit.xChunks;
        int lastMaskX0 = -1, lastMaskW = -1;
        for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
            AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 0, activeY, chunkRows, fit.span, pitch, 0, plane);
            int w = loc.width;
            int n = loc.rows * w;
            int64_t pos = loc.at + loc.x0;
            bool needMask = (loc.x0 + w >= lx);
            if (needMask && (loc.x0 != lastMaskX0 || w != lastMaskW)) {
                Duplicate(xMask, 1.0f, chunkRows * w);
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

            aw_load_span(lh, lhy_g, pos, loc.rows, w, pitch);
            aw_load_span(lph, lphx_g, pos, loc.rows, w, pitch);
            DataCopy(bh, bhx_g[loc.x0], w);
            DataCopy(ah, ahx_g[loc.x0], w);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            Muls(tmp0, lh, db, n);
            PipeBarrier<PIPE_V>();
            Add(lph, lph, tmp0, n);
            PipeBarrier<PIPE_V>();
            for (int r = 0; r < loc.rows; ++r) {
                int ro = r * w;
                Mul(tmp1[ro], lph[ro], ah, w);
                Mul(lph[ro], lph[ro], bh, w);
            }
            PipeBarrier<PIPE_V>();
            Add(tmp0, tmp0, tmp1, n);
            PipeBarrier<PIPE_V>();
            Muls(tmp0, tmp0, inv_dx, n);
            if (needMask) {
                PipeBarrier<PIPE_V>();
                Mul(tmp0, tmp0, xMask, n);
                Mul(lph, lph, xMask, n);
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            aw_store_span(lphx_g, lph, pos, loc.rows, w, pitch);
            aw_store_span(tmpx_g, tmp0, pos, loc.rows, w, pitch);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// ---------------------------------------------------------------------------
// Adjoint of Hx & Hy updates: Pass 2 (gather into lez, 48-core vec)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void aw_m2_bwd_h_gather_kernel(
    GM_ADDR lez_gm,
    GM_ADDR tmp_y_gm,
    GM_ADDR tmp_x_gm,
    int32_t shots,
    int32_t ny,
    int32_t pitch,
    int32_t ly,
    int32_t lx) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int activeY = ly - 2;
    if (activeY <= 0) return;
    AwRowSpan fit = aw_fit_row_span(pitch, 1, M2_HTILE, M2_HWIN);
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
    pipe.InitBuffer(winBuf, M2_HWIN * sizeof(float));
    pipe.InitBuffer(workBuf, 5 * M2_HTILE * sizeof(float));
    auto tyWin = winBuf.Get<float>();
    auto wBase = workBuf.Get<float>();
    auto lez   = wBase[0 * M2_HTILE];
    auto tx0   = wBase[1 * M2_HTILE];
    auto txL   = wBase[2 * M2_HTILE];
    auto diff  = wBase[3 * M2_HTILE];
    auto xMask = wBase[4 * M2_HTILE];

    GlobalTensor<float> lez_g, tmpy_g, tmpx_g;
    lez_g.SetGlobalBuffer((__gm__ float*)lez_gm);
    tmpy_g.SetGlobalBuffer((__gm__ float*)tmp_y_gm);
    tmpx_g.SetGlobalBuffer((__gm__ float*)tmp_x_gm);

    int lastMaskX0 = -1, lastMaskW = -1;
    for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
        AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, 1, ly - 1, chunkRows, fit.span, pitch, 0, plane);
        int w = loc.width;
        int n = loc.rows * w;
        int64_t pos = loc.at + loc.x0;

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

        aw_load_span(tyWin, tmpy_g, pos - pitch, loc.rows + 1, w, pitch);
        aw_load_span(tx0, tmpx_g, pos, loc.rows, w, pitch);
        aw_load_span_unaligned(txL, tmpx_g, pos - 1, loc.rows, w, pitch);
        aw_load_span(lez, lez_g, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Sub(diff, tyWin[0], tyWin[w], n);
        Sub(txL, txL, tx0, n);
        PipeBarrier<PIPE_V>();
        Add(diff, diff, txL, n);
        PipeBarrier<PIPE_V>();
        Mul(diff, diff, xMask, n);
        PipeBarrier<PIPE_V>();
        Add(lez, lez, diff, n);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_store_span(lez_g, lez, pos, loc.rows, w, pitch);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_m2_zero_kernel(GM_ADDR dst_gm, int64_t n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int64_t idx = AscendC::GetBlockIdx();
    int64_t dim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<float> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst_gm));
    for (int64_t i = idx; i < n; i += dim) g.SetValue(i, 0.0f);
}

extern "C" __global__ __aicore__ void aw_m2_record_kernel(
    GM_ADDR ez_gm, GM_ADDR rec_gm, GM_ADDR out_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t plane) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = AscendC::GetBlockIdx();
    int32_t block_dim = AscendC::GetBlockNum();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    AscendC::GlobalTensor<float> ez_g, out_g;
    AscendC::GlobalTensor<int32_t> rec_g;
    ez_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ez_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));
    rec_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rec_gm));
    int32_t total = shots * nr;
    for (int32_t i = block_idx; i < total; i += block_dim) {
        int32_t s = i / nr;
        int32_t r = i - s * nr;
        aw_m2_copy_in(val, ez_g[int64_t(s) * plane + rec_g.GetValue(s * nr + r)], 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        aw_m2_copy_out(out_g[(int64_t(s) * sample_steps + rec_t) * nr + r], val, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
}

extern "C" __global__ __aicore__ void aw_m2_inject_rec_kernel(
    GM_ADDR lez_gm, GM_ADDR rec_gm, GM_ADDR grad_gm,
    int32_t shots, int32_t nr, int32_t sample_steps, int32_t rec_t, int32_t plane) {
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
        int64_t off = int64_t(s) * plane + rec_g.GetValue(s * nr + r);
        float gv = grad_g.GetValue((int64_t(s) * sample_steps + rec_t) * nr + r);
        aw_m2_copy_in(val, lez_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + gv);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_m2_copy_out(lez_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
