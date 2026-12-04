#pragma once
// Dedicated 4th-order (radius == 2) 2D interior kernels with full-tile vectorization,
// UB y-sliding windows, X-span tiling for arbitrary widths, and ping-pong async MTE2/MTE3.
#include "scalar_coeff_io.h"
#include "ub_tile_copy.h"

constexpr int S2_FTILE = 2048;
constexpr int S2_FWIN = 3072;

extern "C" __global__ __aicore__ void aw_scalar2_fwd_interior(
 GM_ADDR current, GM_ADDR previous, GM_ADDR next, GM_ADDR material, GM_ADDR history,
 int64_t count, int64_t plane, int pitch,
 int fwdLoY, int fwdHiY, float invy2, float invx2, int hasHist) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeY = fwdHiY - fwdLoY;
 if (activeY <= 0) return;
 AwRowSpan fit = aw_fit_row_span(pitch, 2, S2_FTILE, S2_FWIN);
 if (fit.rows < 1 || fit.span < 8) return;

 int yChunks = (activeY + fit.rows - 1) / fit.rows;
 int chunkRows = (activeY + yChunks - 1) / yChunks;
 int64_t totalTasks = (count / plane) * yChunks * fit.xChunks;
 int64_t blkIdx = int64_t(GetBlockIdx());
 int64_t blkNum = int64_t(GetBlockNum());
 if (blkIdx >= totalTasks) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> uWinBuf, workBuf, outBuf;
 pipe.InitBuffer(uWinBuf, 2 * S2_FWIN * sizeof(float));
 pipe.InitBuffer(workBuf, 14 * S2_FTILE * sizeof(float));
 pipe.InitBuffer(outBuf, 2 * S2_FTILE * sizeof(float));
 auto uBase = uWinBuf.Get<float>();
 LocalTensor<float> uWin[2] = {uBase[0], uBase[S2_FWIN]};
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> xBank[2][4];
 for (int i = 0; i < 4; ++i) {
  xBank[0][i] = wBase[i * S2_FTILE];
  xBank[1][i] = wBase[(4 + i) * S2_FTILE];
 }
 LocalTensor<float> s[6];
 for (int i = 0; i < 6; ++i) s[i] = wBase[(8 + i) * S2_FTILE];
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[S2_FTILE]};

 GlobalTensor<float> uGM, prevGM, nextGM, matGM, histGM;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 prevGM.SetGlobalBuffer((__gm__ float*)previous);
 nextGM.SetGlobalBuffer((__gm__ float*)next);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 if (hasHist) histGM.SetGlobalBuffer((__gm__ float*)history);

 float c0 = aw_scalar_c2(2, 0) * (invy2 + invx2);
 float cy1 = aw_scalar_c2(2, 1) * invy2, cy2 = aw_scalar_c2(2, 2) * invy2;
 float cx1 = aw_scalar_c2(2, 1) * invx2, cx2 = aw_scalar_c2(2, 2) * invx2;

 // Prefetch task 0 into bank 0.
 {
  AwSpanLoc l0 = aw_span_loc(blkIdx, fit.xChunks, yChunks, 1, 0, fwdLoY, fwdHiY, chunkRows, fit.span, pitch, 0, plane);
  int64_t pos0 = l0.at + l0.x0;
  aw_load_span(uWin[0], uGM, pos0 - 2 * int64_t(pitch), l0.rows + 4, l0.width, pitch);
  aw_load_span_unaligned(xBank[0][0], uGM, pos0 + 1, l0.rows, l0.width, pitch);
  aw_load_span_unaligned(xBank[0][1], uGM, pos0 - 1, l0.rows, l0.width, pitch);
  aw_load_span_unaligned(xBank[0][2], uGM, pos0 + 2, l0.rows, l0.width, pitch);
  aw_load_span_unaligned(xBank[0][3], uGM, pos0 - 2, l0.rows, l0.width, pitch);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
 }

 bool inFlight[2] = {false, false};
 bool inSlotUsed[2] = {false, false};
 bool prevMatUsed = false;
 int iter = 0;
 for (int64_t task = blkIdx; task < totalTasks; task += blkNum, ++iter) {
  int cur = iter & 1;
  int nxt = cur ^ 1;
  AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, fwdLoY, fwdHiY, chunkRows, fit.span, pitch, 0, plane);
  int w = loc.width;
  int n = loc.rows * w;
  int64_t pos = loc.at + loc.x0;
  int64_t locPos = loc.local + loc.x0;

  if (cur == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
  else WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

  if (prevMatUsed) {
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   prevMatUsed = false;
  }
  aw_load_span(s[2], prevGM, pos, loc.rows, w, pitch);
  aw_load_span(s[3], matGM, locPos, loc.rows, w, pitch);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

  int64_t nextTask = task + blkNum;
  if (nextTask < totalTasks) {
   if (inSlotUsed[nxt]) {
    if (nxt == 0) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    else WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    inSlotUsed[nxt] = false;
   }
   AwSpanLoc nl = aw_span_loc(nextTask, fit.xChunks, yChunks, 1, 0, fwdLoY, fwdHiY, chunkRows, fit.span, pitch, 0, plane);
   int64_t npos = nl.at + nl.x0;
   aw_load_span(uWin[nxt], uGM, npos - 2 * int64_t(pitch), nl.rows + 4, nl.width, pitch);
   aw_load_span_unaligned(xBank[nxt][0], uGM, npos + 1, nl.rows, nl.width, pitch);
   aw_load_span_unaligned(xBank[nxt][1], uGM, npos - 1, nl.rows, nl.width, pitch);
   aw_load_span_unaligned(xBank[nxt][2], uGM, npos + 2, nl.rows, nl.width, pitch);
   aw_load_span_unaligned(xBank[nxt][3], uGM, npos - 2, nl.rows, nl.width, pitch);
   if (nxt == 0) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
   else SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
  }

  Add(xBank[cur][0], xBank[cur][0], xBank[cur][1], n);
  Add(xBank[cur][2], xBank[cur][2], xBank[cur][3], n);
  Add(s[0], uWin[cur][3 * w], uWin[cur][w], n);
  Add(s[1], uWin[cur][4 * w], uWin[cur][0], n);
  PipeBarrier<PIPE_V>();

  Muls(s[4], uWin[cur][2 * w], c0, n);
  Muls(xBank[cur][0], xBank[cur][0], cx1, n);
  Muls(xBank[cur][2], xBank[cur][2], cx2, n);
  Muls(s[0], s[0], cy1, n);
  Muls(s[1], s[1], cy2, n);
  PipeBarrier<PIPE_V>();

  Add(xBank[cur][0], xBank[cur][0], xBank[cur][2], n);
  Add(s[0], s[0], s[1], n);
  PipeBarrier<PIPE_V>();
  Add(s[0], s[0], xBank[cur][0], n);
  PipeBarrier<PIPE_V>();
  Add(s[5], s[4], s[0], n);
  Muls(s[4], uWin[cur][2 * w], 2.f, n);

  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  PipeBarrier<PIPE_V>();

  Mul(s[0], s[3], s[5], n);
  PipeBarrier<PIPE_V>();
  Add(s[0], s[0], s[4], n);
  PipeBarrier<PIPE_V>();
  if (inFlight[cur]) {
   if (cur == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
   else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
   inFlight[cur] = false;
  }
  Sub(outSlot[cur], s[0], s[2], n);
  if (cur == 0) {
   SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
   aw_store_span(nextGM, outSlot[0], pos, loc.rows, w, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
  } else {
   SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
   aw_store_span(nextGM, outSlot[1], pos, loc.rows, w, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
  }
  inFlight[cur] = true;

  if (hasHist) {
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   aw_load_span(s[3], matGM, plane + locPos, loc.rows, w, pitch);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Mul(s[0], s[3], s[5], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   aw_store_span(histGM, s[0], pos, loc.rows, w, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  prevMatUsed = true;
  if (cur == 0) SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
  else SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
  inSlotUsed[cur] = true;
 }
 if (prevMatUsed) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
 if (inSlotUsed[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
 if (inSlotUsed[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
 if (inFlight[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
 if (inFlight[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
}

// Helper: load a 1D row of width w from profGM and replicate it `rows` times in UB.
__aicore__ inline void aw2_load_and_tile(LocalTensor<float>& dst, GlobalTensor<float>& prof,
 int64_t off, int x0, int shift, int w, int rows) {
 aw2_v2m2();
 aw_load_span_unaligned(dst, prof, off + x0 + shift, 1, w, w);
 aw2_wait2();
 for (int filled = 1; filled < rows; filled *= 2) {
  int chunk = (rows - filled < filled ? rows - filled : filled) * w;
  Muls(dst[filled * w], dst[0], 1.f, chunk);
  aw2_vbar();
 }
}

// 2D batched X-PML strip kernel for y in [loY, hiY), x in [0, xLeftEnd) and [xRightStart, pitch).
// Batches `rows` rows per task (up to AW2_TILE floats) with 2D strided DataCopy/DataCopyPad!
extern "C" __global__ __aicore__ void aw_scalar2_fwd_x_strips(
 GM_ADDR current, GM_ADDR previous, GM_ADDR psiX, GM_ADDR zetaX,
 GM_ADDR next, GM_ADDR psiXNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr, GM_ADDR history,
 int64_t count, int64_t plane, int pitch,
 int loY, int hiY, int xLeftEnd, int xRightStart,
 int offAx, float invy, float invx, int hasHist) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeY = hiY - loY;
 int nLeft = xLeftEnd;
 int nRight = pitch - xRightStart;
 if (activeY <= 0 || (nLeft <= 0 && nRight <= 0)) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, profBuf;
 pipe.InitBuffer(workBuf, 14 * AW2_TILE * sizeof(float));
 pipe.InitBuffer(profBuf, 4 * AW2_TILE * sizeof(float));
 auto base = workBuf.Get<float>();
 LocalTensor<float> s[14];
 for (int i = 0; i < 14; ++i) s[i] = base[i * AW2_TILE];
 auto pBase = profBuf.Get<float>();
 LocalTensor<float> pA = pBase[0], pB = pBase[AW2_TILE], pD = pBase[2 * AW2_TILE], pM = pBase[3 * AW2_TILE];

 GlobalTensor<float> uGM, prevGM, pX, zX, nGM, pXn, zXn, mat, prof, hist;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 prevGM.SetGlobalBuffer((__gm__ float*)previous);
 pX.SetGlobalBuffer((__gm__ float*)psiX);
 zX.SetGlobalBuffer((__gm__ float*)zetaX);
 nGM.SetGlobalBuffer((__gm__ float*)next);
 pXn.SetGlobalBuffer((__gm__ float*)psiXNew);
 zXn.SetGlobalBuffer((__gm__ float*)zetaXNew);
 mat.SetGlobalBuffer((__gm__ float*)material);
 prof.SetGlobalBuffer((__gm__ float*)profilesAddr);
 if (hasHist) hist.SetGlobalBuffer((__gm__ float*)history);

 int64_t shots = count / plane;
 int64_t offA = int64_t(offAx) + 8;
 int padX = pitch + 16;
 int64_t offB = offA + padX, offD = offB + padX, offP = int64_t(offAx) + 3 * int64_t(padX) + 8;
 float invy2 = invy * invy, invx2 = invx * invx;
 int64_t blk = GetBlockIdx(), stride = GetBlockNum();

 for (int side = 0; side < 2; ++side) {
  int x0 = side == 0 ? 0 : xRightStart;
  int w = side == 0 ? nLeft : nRight;
  if (w <= 0 || w > AW2_TILE) continue;
  int maxRows = AW2_TILE / w;
  if (maxRows > activeY) maxRows = activeY;
  if (maxRows > 64) maxRows = 64;
  int yChunks = (activeY + maxRows - 1) / maxRows;
  int chunkRows = (activeY + yChunks - 1) / yChunks;
  aw2_load_and_tile(pM, prof, offP, x0, 0, w, chunkRows);
  aw2_load_and_tile(pA, prof, offA, x0, 0, w, chunkRows);
  aw2_load_and_tile(pB, prof, offB, x0, 0, w, chunkRows);
  aw2_load_and_tile(pD, prof, offD, x0, 0, w, chunkRows);

  int64_t total = shots * yChunks;
  for (int64_t task = blk; task < total; task += stride) {
   int yChunk = static_cast<int>(task % yChunks);
   int64_t shot = task / yChunks;
   int yy = loY + yChunk * chunkRows;
   int rows = hiY - yy < chunkRows ? (hiY - yy) : chunkRows;
   int n = rows * w;
   int64_t at = shot * plane + int64_t(yy) * pitch + x0;
   int64_t local = int64_t(yy) * pitch + x0;

   // Y-stencil: 2D strided DataCopy
   aw2_v2m2();
   aw_load_span(s[13], uGM, at, rows, w, pitch);
   aw_load_span(s[0], uGM, at + pitch, rows, w, pitch);
   aw_load_span(s[1], uGM, at - pitch, rows, w, pitch);
   aw_load_span(s[2], uGM, at + 2 * pitch, rows, w, pitch);
   aw_load_span(s[3], uGM, at - 2 * pitch, rows, w, pitch);
   aw2_wait2();

   Muls(s[12], s[13], aw_scalar_c2(2, 0) * invy2, n);
   Add(s[0], s[0], s[1], n);
   Add(s[2], s[2], s[3], n);
   aw2_vbar();
   Muls(s[0], s[0], aw_scalar_c2(2, 1) * invy2, n);
   Muls(s[2], s[2], aw_scalar_c2(2, 2) * invy2, n);
   aw2_vbar();
   Add(s[0], s[0], s[2], n);
   aw2_vbar();
   Add(s[12], s[12], s[0], n); // s[12] = d2y

   // X-stencil on u: 2D unaligned DataCopyPad
   aw2_v2m2();
   aw_load_span_unaligned(s[0], uGM, at + 1, rows, w, pitch);
   aw_load_span_unaligned(s[1], uGM, at - 1, rows, w, pitch);
   aw_load_span_unaligned(s[2], uGM, at + 2, rows, w, pitch);
   aw_load_span_unaligned(s[3], uGM, at - 2, rows, w, pitch);
   aw2_wait2();
   Add(s[4], s[0], s[1], n); Sub(s[5], s[0], s[1], n);
   Add(s[6], s[2], s[3], n); Sub(s[7], s[2], s[3], n);
   Muls(s[8], s[13], aw_scalar_c2(2, 0), n);
   aw2_vbar();
   Muls(s[4], s[4], aw_scalar_c2(2, 1), n); Muls(s[5], s[5], aw_scalar_c1(2, 1), n);
   Muls(s[6], s[6], aw_scalar_c2(2, 2), n); Muls(s[7], s[7], aw_scalar_c1(2, 2), n);
   aw2_vbar();
   Add(s[8], s[8], s[4], n); Add(s[9], s[5], s[7], n);
   aw2_vbar();
   Add(s[8], s[8], s[6], n);
   aw2_vbar();
   Muls(s[8], s[8], invx2, n); // d2x
   Muls(s[9], s[9], invx, n);  // d1x

   // d1(a * psiX)
   aw2_v2m2();
   aw_load_span_unaligned(s[0], pX, at + 1, rows, w, pitch);
   aw_load_span_unaligned(s[1], pX, at - 1, rows, w, pitch);
   aw_load_span_unaligned(s[2], pX, at + 2, rows, w, pitch);
   aw_load_span_unaligned(s[3], pX, at - 2, rows, w, pitch);
   aw2_load_and_tile(s[4], prof, offA, x0, 1, w, rows);
   aw2_load_and_tile(s[5], prof, offA, x0, -1, w, rows);
   aw2_load_and_tile(s[6], prof, offA, x0, 2, w, rows);
   aw2_load_and_tile(s[7], prof, offA, x0, -2, w, rows);
   Mul(s[0], s[0], s[4], n); Mul(s[1], s[1], s[5], n);
   Mul(s[2], s[2], s[6], n); Mul(s[3], s[3], s[7], n);
   aw2_vbar();
   Sub(s[0], s[0], s[1], n); Sub(s[2], s[2], s[3], n);
   aw2_vbar();
   Muls(s[0], s[0], aw_scalar_c1(2, 1) * invx, n);
   Muls(s[2], s[2], aw_scalar_c1(2, 2) * invx, n);
   aw2_vbar();
   Add(s[10], s[0], s[2], n); // d1(a*pX)

   aw2_v2m2();
   aw_load_span(s[0], pX, at, rows, w, pitch);
   aw_load_span(s[1], zX, at, rows, w, pitch);
   aw_load_span(s[2], mat, local, rows, w, pitch);
   aw_load_span(s[3], prevGM, at, rows, w, pitch);
   aw2_wait2();

   Adds(s[4], pB, 1.f, n);
   aw2_vbar();
   Mul(s[5], s[4], s[8], n);
   Mul(s[6], pD, s[9], n);
   aw2_vbar();
   Add(s[5], s[5], s[6], n);
   aw2_vbar();
   Add(s[5], s[5], s[10], n); // temp
   aw2_vbar();
   Mul(s[6], s[4], s[5], n);
   Mul(s[7], pA, s[1], n);
   aw2_vbar();
   Add(s[6], s[6], s[7], n);
   aw2_vbar();
   Add(s[12], s[12], s[6], n); // summed = d2y + Lx

   Mul(s[7], pB, s[9], n);
   Mul(s[0], pA, s[0], n);
   Mul(s[4], pB, s[5], n);
   Mul(s[1], pA, s[1], n);
   aw2_vbar();
   Add(s[7], s[7], s[0], n);
   Add(s[4], s[4], s[1], n);
   aw2_vbar();
   Mul(s[7], s[7], pM, n);
   Mul(s[4], s[4], pM, n);

   Mul(s[0], s[12], s[2], n);
   Muls(s[1], s[13], 2.f, n);
   aw2_vbar();
   Add(s[0], s[0], s[1], n);
   aw2_vbar();
   Sub(s[0], s[0], s[3], n);
   aw2_vbar();
   Mul(s[0], s[0], pM, n);

   SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
   aw_store_span(pXn, s[7], at, rows, w, pitch);
   aw_store_span(zXn, s[4], at, rows, w, pitch);
   aw_store_span(nGM, s[0], at, rows, w, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);

   if (hasHist) {
    aw2_v2m2();
    aw_load_span(s[2], mat, plane + local, rows, w, pitch);
    aw2_wait2();
    Mul(s[0], s[12], s[2], n);
    aw2_vbar();
    Mul(s[0], s[0], pM, n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    aw_store_span(hist, s[0], at, rows, w, pitch);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
   }
  }
  PipeBarrier<PIPE_ALL>();
 }
}

extern "C" __global__ __aicore__ void aw_scalar2_adj_x_strips(
 GM_ADDR current, GM_ADDR previous, GM_ADDR psiX, GM_ADDR zetaX,
 GM_ADDR next, GM_ADDR psiXNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr,
 int64_t count, int64_t plane, int pitch,
 int loY, int hiY, int xLeftEnd, int xRightStart,
 int offAx, float invy, float invx) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeY = hiY - loY;
 int nLeft = xLeftEnd;
 int nRight = pitch - xRightStart;
 if (activeY <= 0 || (nLeft <= 0 && nRight <= 0)) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, profBuf;
 pipe.InitBuffer(workBuf, 14 * AW2_TILE * sizeof(float));
 pipe.InitBuffer(profBuf, 4 * AW2_TILE * sizeof(float));
 auto base = workBuf.Get<float>();
 LocalTensor<float> s[14];
 for (int i = 0; i < 14; ++i) s[i] = base[i * AW2_TILE];
 auto pBase = profBuf.Get<float>();
 LocalTensor<float> pA = pBase[0], pB = pBase[AW2_TILE], pD = pBase[2 * AW2_TILE], pM = pBase[3 * AW2_TILE];

 GlobalTensor<float> uGM, prevGM, pX, zX, nGM, pXn, zXn, mat, prof;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 prevGM.SetGlobalBuffer((__gm__ float*)previous);
 pX.SetGlobalBuffer((__gm__ float*)psiX);
 zX.SetGlobalBuffer((__gm__ float*)zetaX);
 nGM.SetGlobalBuffer((__gm__ float*)next);
 pXn.SetGlobalBuffer((__gm__ float*)psiXNew);
 zXn.SetGlobalBuffer((__gm__ float*)zetaXNew);
 mat.SetGlobalBuffer((__gm__ float*)material);
 prof.SetGlobalBuffer((__gm__ float*)profilesAddr);

 int64_t shots = count / plane;
 int64_t offA = int64_t(offAx) + 8;
 int padX = pitch + 16;
 int64_t offB = offA + padX, offD = offB + padX, offP = int64_t(offAx) + 3 * int64_t(padX) + 8;
 float invy2 = invy * invy, invx2 = invx * invx;
 int64_t blk = GetBlockIdx(), stride = GetBlockNum();

 for (int side = 0; side < 2; ++side) {
  int x0 = side == 0 ? 0 : xRightStart;
  int w = side == 0 ? nLeft : nRight;
  if (w <= 0 || w > AW2_TILE) continue;
  int maxRows = AW2_TILE / w;
  if (maxRows > activeY) maxRows = activeY;
  if (maxRows > 64) maxRows = 64;
  int yChunks = (activeY + maxRows - 1) / maxRows;
  int chunkRows = (activeY + yChunks - 1) / yChunks;
  aw2_load_and_tile(pM, prof, offP, x0, 0, w, chunkRows);
  aw2_load_and_tile(pA, prof, offA, x0, 0, w, chunkRows);
  aw2_load_and_tile(pB, prof, offB, x0, 0, w, chunkRows);
  aw2_load_and_tile(pD, prof, offD, x0, 0, w, chunkRows);

  int64_t total = shots * yChunks;
  for (int64_t task = blk; task < total; task += stride) {
   int yChunk = static_cast<int>(task % yChunks);
   int64_t shot = task / yChunks;
   int yy = loY + yChunk * chunkRows;
   int rows = hiY - yy < chunkRows ? (hiY - yy) : chunkRows;
   int n = rows * w;
   int64_t at = shot * plane + int64_t(yy) * pitch + x0;
   int64_t local = int64_t(yy) * pitch + x0;

   // Y-stencil on (lam * mat)
   aw2_v2m2();
   aw_load_span(s[13], uGM, at, rows, w, pitch);
   aw_load_span(s[0], mat, local, rows, w, pitch);
   aw_load_span(s[1], uGM, at + pitch, rows, w, pitch);
   aw_load_span(s[2], mat, local + pitch, rows, w, pitch);
   aw_load_span(s[3], uGM, at - pitch, rows, w, pitch);
   aw_load_span(s[4], mat, local - pitch, rows, w, pitch);
   aw2_wait2();

   Mul(s[11], s[13], s[0], n); // w0 = lam * c0
   Mul(s[1], s[1], s[2], n);
   Mul(s[3], s[3], s[4], n);
   aw2_vbar();
   Muls(s[12], s[11], aw_scalar_c2(2, 0) * invy2, n);
   Add(s[1], s[1], s[3], n);
   aw2_vbar();
   Muls(s[1], s[1], aw_scalar_c2(2, 1) * invy2, n);

   aw2_v2m2();
   aw_load_span(s[2], uGM, at + 2 * pitch, rows, w, pitch);
   aw_load_span(s[3], mat, local + 2 * pitch, rows, w, pitch);
   aw_load_span(s[4], uGM, at - 2 * pitch, rows, w, pitch);
   aw_load_span(s[5], mat, local - 2 * pitch, rows, w, pitch);
   aw_load_span(s[6], zX, at, rows, w, pitch);
   aw2_wait2();

   Add(s[12], s[12], s[1], n);
   Mul(s[2], s[2], s[3], n);
   Mul(s[4], s[4], s[5], n);
   aw2_vbar();
   Add(s[2], s[2], s[4], n);
   aw2_vbar();
   Muls(s[2], s[2], aw_scalar_c2(2, 2) * invy2, n);
   aw2_vbar();
   Add(s[12], s[12], s[2], n); // s[12] = adj_d2y

   // X-PML adjoint: center term
   Adds(s[7], pB, 1.f, n);
   aw2_vbar();
   Mul(s[0], s[7], s[11], n);
   Mul(s[1], pB, s[6], n);
   aw2_vbar();
   Add(s[0], s[0], s[1], n);
   aw2_vbar();
   Mul(s[0], s[0], pM, n);
   aw2_vbar();
   Mul(s[0], s[0], s[7], n);
   aw2_vbar();
   Muls(s[8], s[0], aw_scalar_c2(2, 0), n); // acc1
   Duplicate(s[9], 0.f, n);                 // acc0
   Duplicate(s[10], 0.f, n);                // acc2

   for (int k = 1; k <= 2; ++k) {
    for (int sgn = 0; sgn < 2; ++sgn) {
     int sh = sgn == 0 ? k : -k;
     aw2_v2m2();
     aw_load_span_unaligned(s[0], uGM, at + sh, rows, w, pitch);
     aw_load_span_unaligned(s[1], mat, local + sh, rows, w, pitch);
     aw_load_span_unaligned(s[2], zX, at + sh, rows, w, pitch);
     aw_load_span_unaligned(s[3], pX, at + sh, rows, w, pitch);
     aw2_load_and_tile(s[4], prof, offB, x0, sh, w, rows);
     aw2_load_and_tile(s[5], prof, offD, x0, sh, w, rows);
     aw2_load_and_tile(s[6], prof, offP, x0, sh, w, rows);
     Mul(s[0], s[0], s[1], n);
     Adds(s[7], s[4], 1.f, n);
     aw2_vbar();
     Mul(s[0], s[0], s[7], n);
     Mul(s[2], s[2], s[4], n);
     aw2_vbar();
     Add(s[0], s[0], s[2], n);
     aw2_vbar();
     Mul(s[0], s[0], s[6], n); // hb
     aw2_vbar();
     Mul(s[1], s[7], s[0], n); // (1+b)*hb
     Mul(s[2], s[5], s[0], n); // db*hb
     Mul(s[3], s[3], s[6], n); // pX*mask
     aw2_vbar();
     Mul(s[3], s[3], s[4], n); // b*pX*mask
     aw2_vbar();
     Add(s[2], s[2], s[3], n); // db*hb + b*pX
     aw2_vbar();
     Muls(s[1], s[1], aw_scalar_c2(2, k), n);
     Muls(s[2], s[2], (sgn == 0 ? 1.f : -1.f) * aw_scalar_c1(2, k), n);
     Muls(s[0], s[0], (sgn == 0 ? 1.f : -1.f) * aw_scalar_c1(2, k), n);
     aw2_vbar();
     Add(s[8], s[8], s[1], n);
     Add(s[9], s[9], s[2], n);
     Add(s[10], s[10], s[0], n);
     aw2_vbar();
    }
   }

   Muls(s[8], s[8], invx2, n);
   Muls(s[9], s[9], invx, n);
   Muls(s[10], s[10], invx, n);
   aw2_vbar();
   Sub(s[8], s[8], s[9], n);
   aw2_vbar();
   Add(s[12], s[12], s[8], n); // summed = adj_d2y + Lx^T

   aw2_v2m2();
   aw_load_span(s[0], pX, at, rows, w, pitch);
   aw_load_span(s[1], zX, at, rows, w, pitch);
   aw_load_span(s[2], prevGM, at, rows, w, pitch);
   aw2_wait2();

   Sub(s[0], s[0], s[10], n);
   Add(s[1], s[11], s[1], n);
   Muls(s[3], s[13], 2.f, n);
   aw2_vbar();
   Mul(s[0], s[0], pA, n);
   Mul(s[1], s[1], pA, n);
   Add(s[3], s[3], s[12], n);
   aw2_vbar();
   Mul(s[0], s[0], pM, n);
   Mul(s[1], s[1], pM, n);
   Sub(s[3], s[3], s[2], n);
   aw2_vbar();
   Mul(s[3], s[3], pM, n);

   SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
   aw_store_span(pXn, s[0], at, rows, w, pitch);
   aw_store_span(zXn, s[1], at, rows, w, pitch);
   aw_store_span(nGM, s[3], at, rows, w, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
  }
  PipeBarrier<PIPE_ALL>();
 }
}

constexpr int S2_ATILE = 1792;
constexpr int S2_AWIN = 2688;

extern "C" __global__ __aicore__ void aw_scalar2_adj_interior(
 GM_ADDR lambdaNext, GM_ADDR lambdaNext2, GM_ADDR lambdaCurrent,
 GM_ADDR material, GM_ADDR history, GM_ADDR gradient,
 int64_t count, int64_t plane, int pitch,
 int bwdLoY, int bwdHiY, float invy2, float invx2, float scale, int hasHist) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeY = bwdHiY - bwdLoY;
 if (activeY <= 0) return;
 AwRowSpan fit = aw_fit_row_span(pitch, 2, S2_ATILE, S2_AWIN);
 if (fit.rows < 1 || fit.span < 8) return;

 int yChunks = (activeY + fit.rows - 1) / fit.rows;
 int chunkRows = (activeY + yChunks - 1) / yChunks;
 int64_t totalTasks = (count / plane) * yChunks * fit.xChunks;
 int64_t blkIdx = int64_t(GetBlockIdx());
 int64_t blkNum = int64_t(GetBlockNum());
 if (blkIdx >= totalTasks) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> lamWinBuf, matWinBuf, workBuf, outBuf, gradBuf;
 pipe.InitBuffer(lamWinBuf, S2_AWIN * sizeof(float));
 pipe.InitBuffer(matWinBuf, S2_AWIN * sizeof(float));
 pipe.InitBuffer(workBuf, 12 * S2_ATILE * sizeof(float));
 pipe.InitBuffer(outBuf, 2 * S2_ATILE * sizeof(float));
 pipe.InitBuffer(gradBuf, 2 * S2_ATILE * sizeof(float));
 LocalTensor<float> lamWin = lamWinBuf.Get<float>();
 LocalTensor<float> matWin = matWinBuf.Get<float>();
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> b[12];
 for (int i = 0; i < 12; ++i) b[i] = wBase[i * S2_ATILE];
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[S2_ATILE]};
 auto gBase = gradBuf.Get<float>();
 LocalTensor<float> gradSlot[2] = {gBase[0], gBase[S2_ATILE]};

 GlobalTensor<float> lamGM, prevGM, outGM, matGM, histGM, gradGM;
 lamGM.SetGlobalBuffer((__gm__ float*)lambdaNext);
 prevGM.SetGlobalBuffer((__gm__ float*)lambdaNext2);
 outGM.SetGlobalBuffer((__gm__ float*)lambdaCurrent);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 if (hasHist) {
  histGM.SetGlobalBuffer((__gm__ float*)history);
  gradGM.SetGlobalBuffer((__gm__ float*)gradient);
 }

 float c0 = aw_scalar_c2(2, 0) * (invy2 + invx2);
 float cy1 = aw_scalar_c2(2, 1) * invy2, cy2 = aw_scalar_c2(2, 2) * invy2;
 float cx1 = aw_scalar_c2(2, 1) * invx2, cx2 = aw_scalar_c2(2, 2) * invx2;

 bool inFlight[2] = {false, false};
 int iter = 0;
 for (int64_t task = blkIdx; task < totalTasks; task += blkNum, ++iter) {
  int ping = iter & 1;
  AwSpanLoc loc = aw_span_loc(task, fit.xChunks, yChunks, 1, 0, bwdLoY, bwdHiY, chunkRows, fit.span, pitch, 0, plane);
  int w = loc.width;
  int n = loc.rows * w;
  int winN = (loc.rows + 4) * w;
  int64_t pos = loc.at + loc.x0;
  int64_t locPos = loc.local + loc.x0;

  aw_load_span(lamWin, lamGM, pos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
  aw_load_span(matWin, matGM, locPos - 2 * int64_t(pitch), loc.rows + 4, w, pitch);
  aw_load_span(b[8], prevGM, pos, loc.rows, w, pitch);
  if (hasHist) {
   aw_load_span(b[10], histGM, pos, loc.rows, w, pitch);
   aw_load_span(b[11], gradGM, pos, loc.rows, w, pitch);
  }
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

  Mul(matWin, lamWin, matWin, winN);
  PipeBarrier<PIPE_V>();

  Add(b[0], matWin[3 * w], matWin[w], n);
  Add(b[1], matWin[4 * w], matWin[0], n);
  Muls(b[2], matWin[2 * w], c0, n);
  Muls(b[3], lamWin[2 * w], 2.f, n);
  PipeBarrier<PIPE_V>();
  Muls(b[0], b[0], cy1, n);
  Muls(b[1], b[1], cy2, n);
  Add(b[9], b[2], b[3], n);
  PipeBarrier<PIPE_V>();
  Add(b[0], b[0], b[1], n);
  PipeBarrier<PIPE_V>();
  Add(b[9], b[9], b[0], n);
  PipeBarrier<PIPE_V>();

  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  aw_load_span_unaligned(b[0], lamGM, pos + 1, loc.rows, w, pitch);
  aw_load_span_unaligned(b[1], matGM, locPos + 1, loc.rows, w, pitch);
  aw_load_span_unaligned(b[2], lamGM, pos - 1, loc.rows, w, pitch);
  aw_load_span_unaligned(b[3], matGM, locPos - 1, loc.rows, w, pitch);
  aw_load_span_unaligned(b[4], lamGM, pos + 2, loc.rows, w, pitch);
  aw_load_span_unaligned(b[5], matGM, locPos + 2, loc.rows, w, pitch);
  aw_load_span_unaligned(b[6], lamGM, pos - 2, loc.rows, w, pitch);
  aw_load_span_unaligned(b[7], matGM, locPos - 2, loc.rows, w, pitch);
  if (hasHist) {
   Mul(b[10], lamWin[2 * w], b[10], n);
   PipeBarrier<PIPE_V>();
   Muls(b[10], b[10], scale, n);
   PipeBarrier<PIPE_V>();
   if (inFlight[ping]) {
    if (ping == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    inFlight[ping] = false;
   }
   Add(gradSlot[ping], b[10], b[11], n);
  }
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Mul(b[0], b[0], b[1], n);
  Mul(b[2], b[2], b[3], n);
  Mul(b[4], b[4], b[5], n);
  Mul(b[6], b[6], b[7], n);
  PipeBarrier<PIPE_V>();
  Add(b[0], b[0], b[2], n);
  Add(b[4], b[4], b[6], n);
  PipeBarrier<PIPE_V>();
  Muls(b[0], b[0], cx1, n);
  Muls(b[4], b[4], cx2, n);
  PipeBarrier<PIPE_V>();
  Add(b[0], b[0], b[4], n);
  PipeBarrier<PIPE_V>();
  Add(b[9], b[9], b[0], n);
  PipeBarrier<PIPE_V>();
  if (inFlight[ping]) {
   if (ping == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
   else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
   inFlight[ping] = false;
  }
  Sub(outSlot[ping], b[9], b[8], n);
  if (ping == 0) {
   SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
   aw_store_span(outGM, outSlot[0], pos, loc.rows, w, pitch);
   if (hasHist) aw_store_span(gradGM, gradSlot[0], pos, loc.rows, w, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
  } else {
   SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
   aw_store_span(outGM, outSlot[1], pos, loc.rows, w, pitch);
   if (hasHist) aw_store_span(gradGM, gradSlot[1], pos, loc.rows, w, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
  }
  inFlight[ping] = true;
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
 }
 if (inFlight[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
 if (inFlight[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
}

