#pragma once
#include "scalar_coeff_io.h"
#include "ub_tile_copy.h"

constexpr int AW_INT_TILE = 3072;
constexpr int AW_INT_UWIN = 4608;

__aicore__ inline void aw_int_read_unaligned(LocalTensor<float>& dst, GlobalTensor<float>& gm, int64_t pos, int n) {
 DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
 DataCopyPadExtParams<float> pad{false, 0, 0, 0};
 DataCopyPad(dst, gm[pos], p, pad);
}

__aicore__ inline void aw_strip_read2d(LocalTensor<float>& dst, GlobalTensor<float>& gm,
 int64_t basePos, int rows, uint16_t blkLen, uint16_t gmStride, uint32_t byteLen, uint32_t byteStride, int xOff = 0) {
 int64_t pos = basePos + xOff;
 if ((pos & 7) == 0) {
  DataCopyParams dp(static_cast<uint16_t>(rows), blkLen, gmStride, 0);
  DataCopy(dst, gm[pos], dp);
 } else {
  DataCopyExtParams ep{static_cast<uint16_t>(rows), byteLen, byteStride, 0, 0};
  DataCopyPadExtParams<float> pad{false, 0, 0, 0};
  DataCopyPad(dst, gm[pos], ep, pad);
 }
}

__aicore__ inline void aw_strip_write2d(LocalTensor<float>& src, GlobalTensor<float>& gm,
 int64_t basePos, int rows, uint16_t blkLen, uint16_t gmStride) {
 DataCopyParams dp(static_cast<uint16_t>(rows), blkLen, 0, gmStride);
 DataCopy(gm[basePos], src, dp);
}

// Dedicated pure-interior 3D stencil forward kernel (zero psi/zeta, zero profiles).
// Covers z in [fwdLoZ, fwdHiZ), y in [fwdLoY, fwdHiY), full row x in [0, pitch).
// Uses a contiguous UB sliding window for y-neighbors (zero extra HBM reads for y-stencil)
// and 12 KB DataCopy bursts. Caller follows with the PML boundary shell kernel to overwrite
// the left/right x-PML strips [0, xLeftEnd) and [xRightStart, pitch).
extern "C" __global__ __aicore__ void aw_scalar3_fwd_interior(
 GM_ADDR current, GM_ADDR previous, GM_ADDR next, GM_ADDR material, GM_ADDR history,
 int64_t count, int64_t plane, int ny, int pitch, int radius,
 int fwdLoZ, int fwdHiZ, int fwdLoY, int fwdHiY,
 float invz2, float invy2, float invx2) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeZ = fwdHiZ - fwdLoZ;
 int activeY = fwdHiY - fwdLoY;
 if (activeZ <= 0 || activeY <= 0) return;

#ifdef AW_ARCH_DAV3510
 constexpr int FINT_TILE = 2048;
 constexpr int FINT_UWIN = 3072;
#else
 constexpr int FINT_TILE = 1792;
 constexpr int FINT_UWIN = 2688;
#endif
 TPipe pipe;
 TBuf<TPosition::VECCALC> uWinBuf, workBuf, outBuf;
 pipe.InitBuffer(uWinBuf, 2 * FINT_UWIN * sizeof(float));
 pipe.InitBuffer(workBuf, 20 * FINT_TILE * sizeof(float));
 pipe.InitBuffer(outBuf, 2 * FINT_TILE * sizeof(float));
 auto uBase = uWinBuf.Get<float>();
 LocalTensor<float> uWin[2] = {uBase[0], uBase[FINT_UWIN]};
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> inBank[2][8];
 for (int i = 0; i < 8; ++i) {
  inBank[0][i] = wBase[i * FINT_TILE];
  inBank[1][i] = wBase[(8 + i) * FINT_TILE];
 }
 LocalTensor<float> s[4] = {
  wBase[16 * FINT_TILE], wBase[17 * FINT_TILE], wBase[18 * FINT_TILE], wBase[19 * FINT_TILE]
 };
 LocalTensor<float> b[10];
 for (int i = 0; i < 10; ++i) b[i] = wBase[i * FINT_TILE];
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[FINT_TILE]};

 GlobalTensor<float> uGM, prevGM, nextGM, matGM, histGM;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 prevGM.SetGlobalBuffer((__gm__ float*)previous);
 nextGM.SetGlobalBuffer((__gm__ float*)next);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 if (history) histGM.SetGlobalBuffer((__gm__ float*)history);

 int64_t shots = count / plane;
 int stepZ = ny * pitch;
 // Fit both rows * pitch <= FINT_TILE and (rows + 2*radius) * pitch <= FINT_UWIN.
 int maxRowsByTile = pitch <= FINT_TILE ? (FINT_TILE / pitch) : 1;
 int maxRowsByWin = (FINT_UWIN / pitch) - 2 * radius;
 int maxRows = maxRowsByTile < maxRowsByWin ? maxRowsByTile : maxRowsByWin;
 if (maxRows < 1) maxRows = 1;
 bool useWin = (pitch <= FINT_TILE) && ((maxRows + 2 * radius) * pitch <= FINT_UWIN);
 AwRowSpan spanFit = aw_fit_row_span(pitch, radius, FINT_TILE, FINT_UWIN);
 bool useSpan = radius == 2 && !useWin && spanFit.rows >= 1 && spanFit.xChunks > 1;
 int yChunks = (activeY + maxRows - 1) / maxRows;
 int chunkRows = (activeY + yChunks - 1) / yChunks;
 int xChunks = pitch <= FINT_TILE ? 1 : ((pitch + FINT_TILE - 1) / FINT_TILE);
 int64_t totalTasks = shots * activeZ * yChunks * xChunks;

 int64_t blkIdx = int64_t(GetBlockIdx());
 int64_t blkNum = int64_t(GetBlockNum());

 if (radius == 2 && useWin) {
  if (blkIdx >= totalTasks) return;
  // Prefetch task 0 into bank 0.
  {
   int64_t tmp0 = blkIdx / xChunks;
   int yChunk0 = static_cast<int>(tmp0 % yChunks);
   tmp0 /= yChunks;
   int z0 = fwdLoZ + static_cast<int>(tmp0 % activeZ);
   int64_t shot0 = tmp0 / activeZ;
   int y0 = fwdLoY + yChunk0 * chunkRows;
   int rows0 = fwdHiY - y0 < chunkRows ? (fwdHiY - y0) : chunkRows;
   int n0 = rows0 * pitch;
   int winN0 = (rows0 + 4) * pitch;
   int64_t local0 = (int64_t(z0) * ny + y0) * pitch;
   int64_t at0 = shot0 * plane + local0;
   DataCopy(uWin[0], uGM[at0 - 2 * pitch], winN0);
   DataCopy(inBank[0][0], uGM[at0 + stepZ], n0);
   DataCopy(inBank[0][1], uGM[at0 - stepZ], n0);
   DataCopy(inBank[0][2], uGM[at0 + 2 * stepZ], n0);
   DataCopy(inBank[0][3], uGM[at0 - 2 * stepZ], n0);
   aw_int_read_unaligned(inBank[0][4], uGM, at0 + 1, n0);
   aw_int_read_unaligned(inBank[0][5], uGM, at0 - 1, n0);
   aw_int_read_unaligned(inBank[0][6], uGM, at0 + 2, n0);
   aw_int_read_unaligned(inBank[0][7], uGM, at0 - 2, n0);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
  }

  bool inFlight[2] = {false, false};
  bool inSlotUsed[2] = {false, false};
  bool prevMatUsed = false;
  int iter = 0;
  for (int64_t task = blkIdx; task < totalTasks; task += blkNum, ++iter) {
   int cur = iter & 1;
   int nxt = cur ^ 1;
   int64_t tmp = task / xChunks;
   int yChunk = static_cast<int>(tmp % yChunks);
   tmp /= yChunks;
   int z = fwdLoZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;
   int y = fwdLoY + yChunk * chunkRows;
   int rows = fwdHiY - y < chunkRows ? (fwdHiY - y) : chunkRows;
   int n = rows * pitch;
   int64_t local = (int64_t(z) * ny + y) * pitch;
   int64_t at = shot * plane + local;

   // Wait for current bank's 9 stencil reads.
   if (cur == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
   else WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

   // Queue prev & mat FIRST (small 2 reads -> ready long before PIPE_V needs them!),
   // then immediately prefetch nextTask's 9 stencil reads into bank nxt!
   if (prevMatUsed) {
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    prevMatUsed = false;
   }
   DataCopy(s[2], prevGM[at], n);
   DataCopy(s[3], matGM[local], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

   int64_t nextTask = task + blkNum;
   if (nextTask < totalTasks) {
    if (inSlotUsed[nxt]) {
     if (nxt == 0) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
     else WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
     inSlotUsed[nxt] = false;
    }
    int64_t ntmp = nextTask / xChunks;
    int nyChunk = static_cast<int>(ntmp % yChunks);
    ntmp /= yChunks;
    int nzIdx = fwdLoZ + static_cast<int>(ntmp % activeZ);
    int64_t nshot = ntmp / activeZ;
    int nyPos = fwdLoY + nyChunk * chunkRows;
    int nrows = fwdHiY - nyPos < chunkRows ? (fwdHiY - nyPos) : chunkRows;
    int nn = nrows * pitch;
    int nwinN = (nrows + 4) * pitch;
    int64_t nlocal = (int64_t(nzIdx) * ny + nyPos) * pitch;
    int64_t nat = nshot * plane + nlocal;
    DataCopy(uWin[nxt], uGM[nat - 2 * pitch], nwinN);
    DataCopy(inBank[nxt][0], uGM[nat + stepZ], nn);
    DataCopy(inBank[nxt][1], uGM[nat - stepZ], nn);
    DataCopy(inBank[nxt][2], uGM[nat + 2 * stepZ], nn);
    DataCopy(inBank[nxt][3], uGM[nat - 2 * stepZ], nn);
    aw_int_read_unaligned(inBank[nxt][4], uGM, nat + 1, nn);
    aw_int_read_unaligned(inBank[nxt][5], uGM, nat - 1, nn);
    aw_int_read_unaligned(inBank[nxt][6], uGM, nat + 2, nn);
    aw_int_read_unaligned(inBank[nxt][7], uGM, nat - 2, nn);
    if (nxt == 0) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    else SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
   }

   // 6 parallel pair sums (overlapped with MTE2 prefetch of nextTask!).
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][1], n);
   Add(inBank[cur][2], inBank[cur][2], inBank[cur][3], n);
   Add(inBank[cur][4], inBank[cur][4], inBank[cur][5], n);
   Add(inBank[cur][6], inBank[cur][6], inBank[cur][7], n);
   Add(s[0], uWin[cur][3 * pitch], uWin[cur][1 * pitch], n);
   Add(s[1], uWin[cur][4 * pitch], uWin[cur][0], n);
   PipeBarrier<PIPE_V>();

   Muls(inBank[cur][1], uWin[cur][2 * pitch], aw_scalar_c2(2, 0) * (invz2 + invy2 + invx2), n);
   Muls(inBank[cur][0], inBank[cur][0], aw_scalar_c2(2, 1) * invz2, n);
   Muls(inBank[cur][2], inBank[cur][2], aw_scalar_c2(2, 2) * invz2, n);
   Muls(s[0], s[0], aw_scalar_c2(2, 1) * invy2, n);
   Muls(s[1], s[1], aw_scalar_c2(2, 2) * invy2, n);
   Muls(inBank[cur][4], inBank[cur][4], aw_scalar_c2(2, 1) * invx2, n);
   Muls(inBank[cur][6], inBank[cur][6], aw_scalar_c2(2, 2) * invx2, n);
   PipeBarrier<PIPE_V>();

   Add(inBank[cur][0], inBank[cur][0], inBank[cur][2], n);
   Add(s[0], s[0], s[1], n);
   Add(inBank[cur][4], inBank[cur][4], inBank[cur][6], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], s[0], n);
   Add(inBank[cur][1], inBank[cur][1], inBank[cur][4], n);
   PipeBarrier<PIPE_V>();
   Add(s[1], inBank[cur][0], inBank[cur][1], n);
   Muls(inBank[cur][1], uWin[cur][2 * pitch], 2.f, n);

   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   PipeBarrier<PIPE_V>();

   Mul(inBank[cur][0], s[3], s[1], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][1], n);
   PipeBarrier<PIPE_V>();
   if (inFlight[cur]) {
    if (cur == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    inFlight[cur] = false;
   }
   Sub(outSlot[cur], inBank[cur][0], s[2], n);
   if (cur == 0) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(nextGM[at], outSlot[0], n);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
   } else {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(nextGM[at], outSlot[1], n);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
   }
   inFlight[cur] = true;

   if (history) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(s[3], matGM[plane + local], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(inBank[cur][0], s[3], s[1], n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(histGM[at], inBank[cur][0], n);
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
 } else if (useSpan) {
  int span = spanFit.span;
  int spanRows = spanFit.rows;
  int spanX = spanFit.xChunks;
  int spanY = (activeY + spanRows - 1) / spanRows;
  int spanChunk = (activeY + spanY - 1) / spanY;
  int64_t spanTasks = shots * int64_t(activeZ) * spanY * spanX;
  if (blkIdx < spanTasks) {
   AwSpanLoc first = aw_span_loc(blkIdx, spanX, spanY, activeZ, fwdLoZ, fwdLoY, fwdHiY, spanChunk, span, pitch, ny, plane);
   aw_fint_load_bank(uWin[0], &inBank[0][0], uGM, first.at, first.rows, first.x0, first.width, pitch, stepZ);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
  }
  bool inFlight[2] = {false, false};
  bool inSlotUsed[2] = {false, false};
  bool prevMatUsed = false;
  int iter = 0;
  for (int64_t task = blkIdx; task < spanTasks; task += blkNum, ++iter) {
   int cur = iter & 1;
   int nxt = cur ^ 1;
   AwSpanLoc loc = aw_span_loc(task, spanX, spanY, activeZ, fwdLoZ, fwdLoY, fwdHiY, spanChunk, span, pitch, ny, plane);
   int n = loc.rows * loc.width;
   int width = loc.width;
   if (cur == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
   else WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
   if (prevMatUsed) {
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    prevMatUsed = false;
   }
   aw_load_span(s[2], prevGM, loc.at + loc.x0, loc.rows, width, pitch);
   aw_load_span(s[3], matGM, loc.local + loc.x0, loc.rows, width, pitch);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   int64_t nextTask = task + blkNum;
   if (nextTask < spanTasks) {
    if (inSlotUsed[nxt]) {
     if (nxt == 0) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
     else WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
     inSlotUsed[nxt] = false;
    }
    AwSpanLoc nxtLoc = aw_span_loc(nextTask, spanX, spanY, activeZ, fwdLoZ, fwdLoY, fwdHiY, spanChunk, span, pitch, ny, plane);
    aw_fint_load_bank(uWin[nxt], &inBank[nxt][0], uGM, nxtLoc.at, nxtLoc.rows, nxtLoc.x0, nxtLoc.width, pitch, stepZ);
    if (nxt == 0) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    else SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
   }
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][1], n);
   Add(inBank[cur][2], inBank[cur][2], inBank[cur][3], n);
   Add(inBank[cur][4], inBank[cur][4], inBank[cur][5], n);
   Add(inBank[cur][6], inBank[cur][6], inBank[cur][7], n);
   Add(s[0], uWin[cur][3 * width], uWin[cur][1 * width], n);
   Add(s[1], uWin[cur][4 * width], uWin[cur][0], n);
   PipeBarrier<PIPE_V>();
   Muls(inBank[cur][1], uWin[cur][2 * width], aw_scalar_c2(2, 0) * (invz2 + invy2 + invx2), n);
   Muls(inBank[cur][0], inBank[cur][0], aw_scalar_c2(2, 1) * invz2, n);
   Muls(inBank[cur][2], inBank[cur][2], aw_scalar_c2(2, 2) * invz2, n);
   Muls(s[0], s[0], aw_scalar_c2(2, 1) * invy2, n);
   Muls(s[1], s[1], aw_scalar_c2(2, 2) * invy2, n);
   Muls(inBank[cur][4], inBank[cur][4], aw_scalar_c2(2, 1) * invx2, n);
   Muls(inBank[cur][6], inBank[cur][6], aw_scalar_c2(2, 2) * invx2, n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][2], n);
   Add(s[0], s[0], s[1], n);
   Add(inBank[cur][4], inBank[cur][4], inBank[cur][6], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], s[0], n);
   Add(inBank[cur][1], inBank[cur][1], inBank[cur][4], n);
   PipeBarrier<PIPE_V>();
   Add(s[1], inBank[cur][0], inBank[cur][1], n);
   Muls(inBank[cur][1], uWin[cur][2 * width], 2.f, n);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   PipeBarrier<PIPE_V>();
   Mul(inBank[cur][0], s[3], s[1], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][1], n);
   PipeBarrier<PIPE_V>();
   if (inFlight[cur]) {
    if (cur == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    inFlight[cur] = false;
   }
   Sub(outSlot[cur], inBank[cur][0], s[2], n);
   if (cur == 0) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    aw_store_span(nextGM, outSlot[0], loc.at + loc.x0, loc.rows, width, pitch);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
   } else {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    aw_store_span(nextGM, outSlot[1], loc.at + loc.x0, loc.rows, width, pitch);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
   }
   inFlight[cur] = true;
   if (history) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    aw_load_span(s[3], matGM, plane + loc.local + loc.x0, loc.rows, width, pitch);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(inBank[cur][0], s[3], s[1], n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    aw_store_span(histGM, inBank[cur][0], loc.at + loc.x0, loc.rows, width, pitch);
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
 } else {
  for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
   int xChunk = static_cast<int>(task % xChunks);
   int64_t tmp = task / xChunks;
   int yChunk = static_cast<int>(tmp % yChunks);
   tmp /= yChunks;
   int z = fwdLoZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;

   int y = fwdLoY + yChunk * chunkRows;
   int rows = fwdHiY - y < chunkRows ? (fwdHiY - y) : chunkRows;
   int x0 = xChunk * FINT_TILE;
   int n = (xChunks == 1) ? (rows * pitch) : (pitch - x0 < FINT_TILE ? (pitch - x0) : FINT_TILE);
   int64_t local = (int64_t(z) * ny + y) * pitch + x0;
   int64_t at = shot * plane + local;

   // General radius (1, 2, 3, 4) or pitch > FINT_TILE fallback.
   DataCopy(b[8], uGM[at], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Muls(b[9], b[8], aw_scalar_c2(radius, 0) * (invz2 + invy2 + invx2), n);
   PipeBarrier<PIPE_V>();
   for (int k = 1; k <= radius; ++k) {
    DataCopy(b[0], uGM[at + k * stepZ], n);
    DataCopy(b[1], uGM[at - k * stepZ], n);
    DataCopy(b[2], uGM[at + k * pitch], n);
    DataCopy(b[3], uGM[at - k * pitch], n);
    aw_int_read_unaligned(b[4], uGM, at + k, n);
    aw_int_read_unaligned(b[5], uGM, at - k, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Add(b[0], b[0], b[1], n);
    Add(b[2], b[2], b[3], n);
    Add(b[4], b[4], b[5], n);
    PipeBarrier<PIPE_V>();
    Muls(b[0], b[0], aw_scalar_c2(radius, k) * invz2, n);
    Muls(b[2], b[2], aw_scalar_c2(radius, k) * invy2, n);
    Muls(b[4], b[4], aw_scalar_c2(radius, k) * invx2, n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[0], b[2], n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[0], b[4], n);
    PipeBarrier<PIPE_V>();
    Add(b[9], b[9], b[0], n);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   }
   DataCopy(b[3], prevGM[at], n);
   DataCopy(b[5], matGM[local], n);
   Muls(b[1], b[8], 2.f, n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   PipeBarrier<PIPE_V>();
   Mul(b[0], b[5], b[9], n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[1], n);
   PipeBarrier<PIPE_V>();
   Sub(b[0], b[0], b[3], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(nextGM[at], b[0], n);
   if (history) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(b[5], matGM[plane + local], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    Mul(b[0], b[5], b[9], n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(histGM[at], b[0], n);
   }
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
 }
}

// Batched 2D-strided ADDITIVE x-PML strip correction kernel (runs AFTER fwd_interior & stage_forward):
// Updates poX, zoX and adds v2dt2 * fwdX * (L_x_pml - d2x_int) into next (and 2vdt2 * ... into history)
// on [0, xLeftEnd) and [xRightStart, pitch) for ALL active (z, y). ZERO z/y-neighbor or prev reads!
extern "C" __global__ __aicore__ void aw_scalar3_fwd_x_pml_strips(
 GM_ADDR current, GM_ADDR previous, GM_ADDR psiX, GM_ADDR zetaX,
 GM_ADDR next, GM_ADDR psiXNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr, GM_ADDR history,
 int64_t count, int64_t plane, int ny, int pitch, int radius,
 int fwdLoZ, int fwdHiZ, int fwdLoY, int fwdHiY, int xLeftEnd, int xRightStart,
 int offAx, float invz, float invy, float invx) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 (void)previous; (void)invz; (void)invy;
 int activeZ = fwdHiZ - fwdLoZ;
 int activeY = fwdHiY - fwdLoY;
 int nLeft = xLeftEnd;
 int nRight = pitch - xRightStart;
 if (activeZ <= 0 || activeY <= 0 || (nLeft <= 0 && nRight <= 0)) return;

 StaggeredVectors v;
 v.Init(current, material, next, count);
 constexpr int AW_STRIP_WIN = 2560;
 TBuf<TPosition::VECCALC> uWinBuf, pXWinBuf, idxBuf;
 v.pipe.InitBuffer(uWinBuf, AW_STRIP_WIN * sizeof(float));
 v.pipe.InitBuffer(pXWinBuf, AW_STRIP_WIN * sizeof(float));
 v.pipe.InitBuffer(idxBuf, STAGGERED_TILE * sizeof(uint32_t));
 LocalTensor<float> uWin = uWinBuf.Get<float>();
 LocalTensor<float> pXWin = pXWinBuf.Get<float>();
 LocalTensor<uint32_t> gatherIdx = idxBuf.Get<uint32_t>();
 GlobalTensor<float> h, prof, pX, zX, poX, zoX;
 prof.SetGlobalBuffer((__gm__ float*)profilesAddr);
 if (history) h.SetGlobalBuffer((__gm__ float*)history);
 pX.SetGlobalBuffer((__gm__ float*)psiX); zX.SetGlobalBuffer((__gm__ float*)zetaX);
 poX.SetGlobalBuffer((__gm__ float*)psiXNew); zoX.SetGlobalBuffer((__gm__ float*)zetaXNew);

 int64_t shots = count / plane;
 int padX = pitch + 16;
 int offAxData = offAx + 8;
 int offBxData = offAx + padX + 8;
 int offDbxData = offAx + 2 * padX + 8;
 int offPhysX = offAx + 3 * padX;
 int offFwdX = offPhysX + pitch;

 for (int side = 0; side < 2; ++side) {
  int x0 = side == 0 ? 0 : xRightStart;
  int w = side == 0 ? nLeft : nRight;
  if (w <= 0 || w > STAGGERED_TILE) continue;
  int maxRows = STAGGERED_TILE / w;
  if (maxRows > activeY) maxRows = activeY;
  if (maxRows > 4095) maxRows = 4095;
  int wPad = w + 16;
  bool useGatherStrip = (radius == 2) && (wPad <= pitch) && ((AW_STRIP_WIN / wPad) >= 1);
  if (useGatherStrip) {
   int maxRowsWin = AW_STRIP_WIN / wPad;
   if (maxRows > maxRowsWin) maxRows = maxRowsWin;
   aw_init_strip_gather_idx(gatherIdx, maxRows, w, wPad);
  }
  int yChunks = (activeY + maxRows - 1) / maxRows;
  int64_t totalTasks = shots * activeZ * yChunks;

  bool axShiftCached = (radius <= 2);
  aw_load_x_profile_row0(v, 21, prof, offAxData, w, x0, w);
  aw_load_x_profile_row0(v, 22, prof, offBxData, w, x0, w);
  aw_load_x_profile_row0(v, 23, prof, offDbxData, w, x0, w);
  aw_load_x_profile_row0(v, 24, prof, offFwdX, w, x0, w);
  aw_load_x_profile_row0(v, 25, prof, offPhysX, w, x0, w);
  if (axShiftCached) {
   aw_load_x_profile_row0(v, 7, prof, offAxData, w, x0, w, 1);
   aw_load_x_profile_row0(v, 8, prof, offAxData, w, x0, w, -1);
   if (radius == 2) {
    aw_load_x_profile_row0(v, 9, prof, offAxData, w, x0, w, 2);
    aw_load_x_profile_row0(v, 10, prof, offAxData, w, x0, w, -2);
   }
  }
  v.WaitMte2ToV();
  if (maxRows > 1) {
   aw_tile_x_in_ub(v, 21, w, maxRows);
   aw_tile_x_in_ub(v, 22, w, maxRows);
   aw_tile_x_in_ub(v, 23, w, maxRows);
   aw_tile_x_in_ub(v, 24, w, maxRows);
   aw_tile_x_in_ub(v, 25, w, maxRows);
   if (axShiftCached) {
    aw_tile_x_in_ub(v, 7, w, maxRows);
    aw_tile_x_in_ub(v, 8, w, maxRows);
    if (radius == 2) {
     aw_tile_x_in_ub(v, 9, w, maxRows);
     aw_tile_x_in_ub(v, 10, w, maxRows);
    }
   }
  }

  uint16_t blkLen = static_cast<uint16_t>(w / 8);
  uint16_t gmStride = static_cast<uint16_t>((pitch - w) / 8);
  uint32_t byteLen = static_cast<uint32_t>(w * sizeof(float));
  uint32_t byteStride = static_cast<uint32_t>((pitch - w) * sizeof(float));

  for (int64_t task = int64_t(GetBlockIdx()); task < totalTasks; task += int64_t(GetBlockNum())) {
   int yChunk = static_cast<int>(task % yChunks);
   int64_t tmp = task / yChunks;
   int z = fwdLoZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;

   int y = fwdLoY + yChunk * maxRows;
   int rows = fwdHiY - y < maxRows ? (fwdHiY - y) : maxRows;
   int n = rows * w;
   int64_t local = (int64_t(z) * ny + y) * pitch + x0;
   int64_t at = shot * plane + local;

   if (useGatherStrip && axShiftCached) {
    // ONLY 5 aligned 2D reads total (uWin, pXWin, zX, v2dt2, next_old) -- ZERO z/y/prev reads!
    uint16_t blkLenPad = static_cast<uint16_t>(wPad / 8);
    uint16_t gmStridePad = static_cast<uint16_t>((pitch - wPad) / 8);
    DataCopyParams dpP(static_cast<uint16_t>(rows), blkLenPad, gmStridePad, 0);
    DataCopy(uWin, v.f[at - 8], dpP);
    DataCopy(pXWin, pX[at - 8], dpP);
    aw_strip_read2d(v.b[11], zX, at, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[26], v.c, local, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[28], v.s, at, rows, blkLen, gmStride, byteLen, byteStride);
    v.WaitMte2ToV();

    Gather(v.b[27], uWin, gatherIdx, 8 * 4, n);
    Gather(v.b[3], uWin, gatherIdx, 9 * 4, n);
    Gather(v.b[4], uWin, gatherIdx, 7 * 4, n);
    Gather(v.b[5], uWin, gatherIdx, 10 * 4, n);
    Gather(v.b[6], uWin, gatherIdx, 6 * 4, n);
    Gather(v.b[12], pXWin, gatherIdx, 9 * 4, n);
    Gather(v.b[13], pXWin, gatherIdx, 7 * 4, n);
    Gather(v.b[14], pXWin, gatherIdx, 10 * 4, n);
    Gather(v.b[15], pXWin, gatherIdx, 6 * 4, n);
    v.VBarrier();
    Muls(v.b[1], v.b[27], aw_scalar_c2(2, 0), n);
    Sub(v.b[0], v.b[3], v.b[4], n);
    Add(v.b[3], v.b[3], v.b[4], n);
    Sub(v.b[16], v.b[5], v.b[6], n);
    Add(v.b[5], v.b[5], v.b[6], n);
    Mul(v.b[12], v.b[12], v.b[7], n);
    Mul(v.b[13], v.b[13], v.b[8], n);
    Mul(v.b[14], v.b[14], v.b[9], n);
    Mul(v.b[15], v.b[15], v.b[10], n);
    v.VBarrier();
    Muls(v.b[0], v.b[0], aw_scalar_c1(2, 1), n);
    Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1), n);
    Muls(v.b[16], v.b[16], aw_scalar_c1(2, 2), n);
    Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2), n);
    Sub(v.b[2], v.b[12], v.b[13], n);
    Sub(v.b[17], v.b[14], v.b[15], n);
    v.VBarrier();
    Add(v.b[0], v.b[0], v.b[16], n);
    Add(v.b[1], v.b[1], v.b[3], n);
    Muls(v.b[2], v.b[2], aw_scalar_c1(2, 1), n);
    Muls(v.b[17], v.b[17], aw_scalar_c1(2, 2), n);
    Gather(v.b[12], pXWin, gatherIdx, 8 * 4, n);
    v.VBarrier();
    Add(v.b[1], v.b[1], v.b[5], n);
    Add(v.b[2], v.b[2], v.b[17], n);
    v.VBarrier();
    Muls(v.b[0], v.b[0], invx, n);
    Muls(v.b[1], v.b[1], invx * invx, n);
    Muls(v.b[2], v.b[2], invx, n);
    Adds(v.b[16], v.b[22], 1.f, n);
    v.VBarrier();
    Mul(v.b[15], v.b[16], v.b[1], n);
    Mul(v.b[17], v.b[23], v.b[0], n);
    Mul(v.b[18], v.b[22], v.b[0], n);
    Mul(v.b[19], v.b[21], v.b[12], n);
    v.VBarrier();
    Add(v.b[15], v.b[15], v.b[17], n);
    Add(v.b[18], v.b[18], v.b[19], n);
    v.VBarrier();
    Add(v.b[15], v.b[15], v.b[2], n);
    Mul(v.b[20], v.b[18], v.b[24], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], poX, at, rows, blkLen, gmStride);
    Mul(v.b[18], v.b[22], v.b[15], n);
    Mul(v.b[19], v.b[21], v.b[11], n);
    v.VBarrier();
    Add(v.b[18], v.b[18], v.b[19], n);
    Mul(v.b[17], v.b[16], v.b[15], n);
    v.VBarrier();
    Mul(v.b[18], v.b[18], v.b[24], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[18], zoX, at, rows, blkLen, gmStride);
    Add(v.b[17], v.b[17], v.b[19], n);
    v.VBarrier();
    // deltaLx = fwdX * (L_x_pml - d2x_int)
    Sub(v.b[17], v.b[17], v.b[1], n);
    v.VBarrier();
    Mul(v.b[17], v.b[17], v.b[24], n);
    v.VBarrier();
    Mul(v.b[0], v.b[26], v.b[17], n);
    v.VBarrier();
    Add(v.b[0], v.b[28], v.b[0], n);
    v.VBarrier();
    v.WaitMte3Done();
    Mul(v.b[20], v.b[0], v.b[25], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], v.s, at, rows, blkLen, gmStride);
    v.WaitMte3Done();
    if (history) {
     v.WaitVToMte2();
     aw_strip_read2d(v.b[0], v.c, plane + local, rows, blkLen, gmStride, byteLen, byteStride);
     aw_strip_read2d(v.b[2], h, at, rows, blkLen, gmStride, byteLen, byteStride);
     v.WaitMte2ToV();
     Mul(v.b[0], v.b[0], v.b[17], n);
     v.VBarrier();
     Add(v.b[0], v.b[2], v.b[0], n);
     v.VBarrier();
     Mul(v.b[20], v.b[0], v.b[25], n);
     v.WaitVToMte3();
     aw_strip_write2d(v.b[20], h, at, rows, blkLen, gmStride);
     v.WaitMte3Done();
    }
    v.WaitVToMte2();
   } else {
    // General radius (1, 2, 3, 4) additive X-PML correction
    aw_strip_read2d(v.b[27], v.f, at, rows, blkLen, gmStride, byteLen, byteStride);
    v.WaitMte2ToV();
    Duplicate(v.b[0], 0.f, n);
    Duplicate(v.b[2], 0.f, n);
    Muls(v.b[1], v.b[27], aw_scalar_c2(radius, 0), n);
    v.VBarrier();
    for (int k = 1; k <= radius; ++k) {
     aw_strip_read2d(v.b[3], v.f, at, rows, blkLen, gmStride, byteLen, byteStride, k);
     aw_strip_read2d(v.b[4], v.f, at, rows, blkLen, gmStride, byteLen, byteStride, -k);
     v.WaitMte2ToV();
     Sub(v.b[5], v.b[3], v.b[4], n);
     Add(v.b[6], v.b[3], v.b[4], n);
     v.VBarrier();
     v.WaitVToMte2();
     aw_strip_read2d(v.b[3], pX, at, rows, blkLen, gmStride, byteLen, byteStride, k);
     aw_strip_read2d(v.b[4], pX, at, rows, blkLen, gmStride, byteLen, byteStride, -k);
     Muls(v.b[5], v.b[5], aw_scalar_c1(radius, k), n);
     Muls(v.b[6], v.b[6], aw_scalar_c2(radius, k), n);
     v.VBarrier();
     Add(v.b[0], v.b[0], v.b[5], n);
     Add(v.b[1], v.b[1], v.b[6], n);
     if (axShiftCached) {
      int sp = (k == 1) ? 7 : 9;
      int sm = (k == 1) ? 8 : 10;
      v.WaitMte2ToV();
      Mul(v.b[3], v.b[3], v.b[sp], n);
      Mul(v.b[4], v.b[4], v.b[sm], n);
     } else {
      v.WaitVToMte2();
      aw_load_x_profile_row0(v, 5, prof, offAxData, w, x0, w, k);
      aw_load_x_profile_row0(v, 6, prof, offAxData, w, x0, w, -k);
      v.WaitMte2ToV();
      if (rows > 1) {
       aw_tile_x_in_ub(v, 5, w, rows);
       aw_tile_x_in_ub(v, 6, w, rows);
      }
      Mul(v.b[3], v.b[3], v.b[5], n);
      Mul(v.b[4], v.b[4], v.b[6], n);
     }
     v.VBarrier();
     Sub(v.b[3], v.b[3], v.b[4], n);
     v.VBarrier();
     Muls(v.b[3], v.b[3], aw_scalar_c1(radius, k), n);
     v.VBarrier();
     Add(v.b[2], v.b[2], v.b[3], n);
     v.VBarrier();
     v.WaitVToMte2();
    }
    aw_strip_read2d(v.b[11], zX, at, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[12], pX, at, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[26], v.c, local, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[28], v.s, at, rows, blkLen, gmStride, byteLen, byteStride);
    Muls(v.b[0], v.b[0], invx, n);
    Muls(v.b[1], v.b[1], invx * invx, n);
    Muls(v.b[2], v.b[2], invx, n);
    v.WaitMte2ToV();
    Adds(v.b[16], v.b[22], 1.f, n);
    v.VBarrier();
    Mul(v.b[15], v.b[16], v.b[1], n);
    Mul(v.b[17], v.b[23], v.b[0], n);
    Mul(v.b[18], v.b[22], v.b[0], n);
    Mul(v.b[19], v.b[21], v.b[12], n);
    v.VBarrier();
    Add(v.b[15], v.b[15], v.b[17], n);
    Add(v.b[18], v.b[18], v.b[19], n);
    v.VBarrier();
    Add(v.b[15], v.b[15], v.b[2], n);
    Mul(v.b[20], v.b[18], v.b[24], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], poX, at, rows, blkLen, gmStride);
    Mul(v.b[18], v.b[22], v.b[15], n);
    Mul(v.b[19], v.b[21], v.b[11], n);
    v.VBarrier();
    Add(v.b[18], v.b[18], v.b[19], n);
    Mul(v.b[17], v.b[16], v.b[15], n);
    v.VBarrier();
    Mul(v.b[18], v.b[18], v.b[24], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[18], zoX, at, rows, blkLen, gmStride);
    Add(v.b[17], v.b[17], v.b[19], n);
    v.VBarrier();
    Sub(v.b[17], v.b[17], v.b[1], n);
    v.VBarrier();
    Mul(v.b[17], v.b[17], v.b[24], n);
    v.VBarrier();
    Mul(v.b[0], v.b[26], v.b[17], n);
    v.VBarrier();
    Add(v.b[0], v.b[28], v.b[0], n);
    v.VBarrier();
    v.WaitMte3Done();
    Mul(v.b[20], v.b[0], v.b[25], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], v.s, at, rows, blkLen, gmStride);
    v.WaitMte3Done();
    if (history) {
     v.WaitVToMte2();
     aw_strip_read2d(v.b[0], v.c, plane + local, rows, blkLen, gmStride, byteLen, byteStride);
     aw_strip_read2d(v.b[2], h, at, rows, blkLen, gmStride, byteLen, byteStride);
     v.WaitMte2ToV();
     Mul(v.b[0], v.b[0], v.b[17], n);
     v.VBarrier();
     Add(v.b[0], v.b[2], v.b[0], n);
     v.VBarrier();
     Mul(v.b[20], v.b[0], v.b[25], n);
     v.WaitVToMte3();
     aw_strip_write2d(v.b[20], h, at, rows, blkLen, gmStride);
     v.WaitMte3Done();
    }
    v.WaitVToMte2();
   }
  }
 }
}

constexpr int AW_ADJ_TILE = 2048;
constexpr int AW_ADJ_WIN = 3072;

// Dedicated pure-interior 3D stencil adjoint kernel (zero psi/zeta, zero profiles).
// Covers z in [bwdLoZ, bwdHiZ), y in [bwdLoY, bwdHiY), full row x in [0, pitch).
// Uses UB sliding windows for (lambdaNext * v2dt2) along y (zero extra HBM reads for y-stencil).
// Also accumulates velocity gradient g += lambdaNext * history * scale for the full row once.
extern "C" __global__ __aicore__ void aw_scalar3_adj_interior(
 GM_ADDR lambdaNext, GM_ADDR lambdaNext2, GM_ADDR lambdaCurrent,
 GM_ADDR material, GM_ADDR history, GM_ADDR gradient,
 int64_t count, int64_t plane, int ny, int pitch, int radius,
 int bwdLoZ, int bwdHiZ, int bwdLoY, int bwdHiY,
 float invz2, float invy2, float invx2, float scale) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeZ = bwdHiZ - bwdLoZ;
 int activeY = bwdHiY - bwdLoY;
 if (activeZ <= 0 || activeY <= 0) return;

#ifdef AW_ARCH_DAV3510
 constexpr int AINT_TILE = 1664;
 constexpr int AINT_WIN = 2560;
#else
 constexpr int AINT_TILE = 1408;
 constexpr int AINT_WIN = 2176;
#endif
 TPipe pipe;
 TBuf<TPosition::VECCALC> lamWinBuf, matWinBuf, workBuf, idxBuf, outBuf, gradBuf;
 pipe.InitBuffer(lamWinBuf, 2 * AINT_WIN * sizeof(float));
 pipe.InitBuffer(matWinBuf, 2 * AINT_WIN * sizeof(float));
 pipe.InitBuffer(workBuf, 20 * AINT_TILE * sizeof(float));
 pipe.InitBuffer(idxBuf, AINT_TILE * sizeof(uint32_t));
 pipe.InitBuffer(outBuf, 2 * AINT_TILE * sizeof(float));
 pipe.InitBuffer(gradBuf, 2 * AINT_TILE * sizeof(float));
 auto lwBase = lamWinBuf.Get<float>();
 LocalTensor<float> lamWin[2] = {lwBase[0], lwBase[AINT_WIN]};
 auto mwBase = matWinBuf.Get<float>();
 LocalTensor<float> matWin[2] = {mwBase[0], mwBase[AINT_WIN]};
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> inBank[2][8];
 for (int i = 0; i < 8; ++i) {
  inBank[0][i] = wBase[i * AINT_TILE];
  inBank[1][i] = wBase[(8 + i) * AINT_TILE];
 }
 LocalTensor<float> s[4] = {
  wBase[16 * AINT_TILE], wBase[17 * AINT_TILE], wBase[18 * AINT_TILE], wBase[19 * AINT_TILE]
 };
 LocalTensor<float> b[10];
 for (int i = 0; i < 10; ++i) b[i] = wBase[i * AINT_TILE];
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[AINT_TILE]};
 auto gBase = gradBuf.Get<float>();
 LocalTensor<float> gradSlot[2] = {gBase[0], gBase[AINT_TILE]};
 LocalTensor<uint32_t> gatherIdx = idxBuf.Get<uint32_t>();

 GlobalTensor<float> lamGM, prevGM, outGM, matGM, histGM, gradGM;
 lamGM.SetGlobalBuffer((__gm__ float*)lambdaNext);
 prevGM.SetGlobalBuffer((__gm__ float*)lambdaNext2);
 outGM.SetGlobalBuffer((__gm__ float*)lambdaCurrent);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 if (history) {
  histGM.SetGlobalBuffer((__gm__ float*)history);
  gradGM.SetGlobalBuffer((__gm__ float*)gradient);
 }

 int64_t shots = count / plane;
 int stepZ = ny * pitch;
 int maxRowsByTile = pitch <= AINT_TILE ? (AINT_TILE / pitch) : 1;
 int maxRowsByWin = (AINT_WIN / pitch) - 2 * radius;
 int maxRows = maxRowsByTile < maxRowsByWin ? maxRowsByTile : maxRowsByWin;
 if (maxRows < 1) maxRows = 1;
 bool useWin = (pitch <= AINT_TILE) && ((maxRows + 2 * radius) * pitch <= AINT_WIN);
 AwRowSpan spanFit = aw_fit_row_span(pitch, radius, AINT_TILE, AINT_WIN);
 bool useSpan = radius == 2 && !useWin && spanFit.rows >= 1 && spanFit.xChunks > 1;
 int yChunks = (activeY + maxRows - 1) / maxRows;
 int chunkRows = (activeY + yChunks - 1) / yChunks;
 int xChunks = pitch <= AINT_TILE ? 1 : ((pitch + AINT_TILE - 1) / AINT_TILE);
 int64_t totalTasks = shots * activeZ * yChunks * xChunks;

 int64_t blkIdx = int64_t(GetBlockIdx());
 int64_t blkNum = int64_t(GetBlockNum());

 if (radius == 2 && useWin) {
  if (blkIdx >= totalTasks) return;
  aw_init_linear_gather_idx(gatherIdx, chunkRows * pitch);
  // Prefetch task 0 into bank 0.
  {
   int64_t tmp0 = blkIdx / xChunks;
   int yChunk0 = static_cast<int>(tmp0 % yChunks);
   tmp0 /= yChunks;
   int z0 = bwdLoZ + static_cast<int>(tmp0 % activeZ);
   int64_t shot0 = tmp0 / activeZ;
   int y0 = bwdLoY + yChunk0 * chunkRows;
   int rows0 = bwdHiY - y0 < chunkRows ? (bwdHiY - y0) : chunkRows;
   int n0 = rows0 * pitch;
   int winN0 = (rows0 + 4) * pitch;
   int64_t local0 = (int64_t(z0) * ny + y0) * pitch;
   int64_t at0 = shot0 * plane + local0;
   DataCopy(lamWin[0], lamGM[at0 - 2 * pitch], winN0);
   DataCopy(matWin[0], matGM[local0 - 2 * pitch], winN0);
   DataCopy(inBank[0][0], lamGM[at0 + stepZ], n0);
   DataCopy(inBank[0][1], matGM[local0 + stepZ], n0);
   DataCopy(inBank[0][2], lamGM[at0 - stepZ], n0);
   DataCopy(inBank[0][3], matGM[local0 - stepZ], n0);
   DataCopy(inBank[0][4], lamGM[at0 + 2 * stepZ], n0);
   DataCopy(inBank[0][5], matGM[local0 + 2 * stepZ], n0);
   DataCopy(inBank[0][6], lamGM[at0 - 2 * stepZ], n0);
   DataCopy(inBank[0][7], matGM[local0 - 2 * stepZ], n0);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
  }

  bool inFlight[2] = {false, false};
  bool inSlotUsed[2] = {false, false};
  bool prevUsed = false;
  int iter = 0;
  for (int64_t task = blkIdx; task < totalTasks; task += blkNum, ++iter) {
   int cur = iter & 1;
   int nxt = cur ^ 1;
   int64_t tmp = task / xChunks;
   int yChunk = static_cast<int>(tmp % yChunks);
   tmp /= yChunks;
   int z = bwdLoZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;
   int y = bwdLoY + yChunk * chunkRows;
   int rows = bwdHiY - y < chunkRows ? (bwdHiY - y) : chunkRows;
   int n = rows * pitch;
   int winN = (rows + 4) * pitch;
   int64_t local = (int64_t(z) * ny + y) * pitch;
   int64_t at = shot * plane + local;

   if (cur == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
   else WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

   // Queue prev + hist + grad FIRST, then immediately prefetch nextTask's 10 reads into bank nxt!
   if (prevUsed) {
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    prevUsed = false;
   }
   DataCopy(s[0], prevGM[at], n);
   if (history) {
    DataCopy(s[1], histGM[at], n);
    DataCopy(s[2], gradGM[at], n);
   }
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

   int64_t nextTask = task + blkNum;
   if (nextTask < totalTasks) {
    if (inSlotUsed[nxt]) {
     if (nxt == 0) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
     else WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
     inSlotUsed[nxt] = false;
    }
    int64_t ntmp = nextTask / xChunks;
    int nyChunk = static_cast<int>(ntmp % yChunks);
    ntmp /= yChunks;
    int nzIdx = bwdLoZ + static_cast<int>(ntmp % activeZ);
    int64_t nshot = ntmp / activeZ;
    int nyPos = bwdLoY + nyChunk * chunkRows;
    int nrows = bwdHiY - nyPos < chunkRows ? (bwdHiY - nyPos) : chunkRows;
    int nn = nrows * pitch;
    int nwinN = (nrows + 4) * pitch;
    int64_t nlocal = (int64_t(nzIdx) * ny + nyPos) * pitch;
    int64_t nat = nshot * plane + nlocal;
    DataCopy(lamWin[nxt], lamGM[nat - 2 * pitch], nwinN);
    DataCopy(matWin[nxt], matGM[nlocal - 2 * pitch], nwinN);
    DataCopy(inBank[nxt][0], lamGM[nat + stepZ], nn);
    DataCopy(inBank[nxt][1], matGM[nlocal + stepZ], nn);
    DataCopy(inBank[nxt][2], lamGM[nat - stepZ], nn);
    DataCopy(inBank[nxt][3], matGM[nlocal - stepZ], nn);
    DataCopy(inBank[nxt][4], lamGM[nat + 2 * stepZ], nn);
    DataCopy(inBank[nxt][5], matGM[nlocal + 2 * stepZ], nn);
    DataCopy(inBank[nxt][6], lamGM[nat - 2 * stepZ], nn);
    DataCopy(inBank[nxt][7], matGM[nlocal - 2 * stepZ], nn);
    if (nxt == 0) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    else SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
   }

   // wWin = lamWin * matWin in-place in matWin[cur] (100% overlapped with MTE2 prefetch of nextTask!).
   Mul(matWin[cur], lamWin[cur], matWin[cur], winN);
   Mul(inBank[cur][0], inBank[cur][0], inBank[cur][1], n);
   Mul(inBank[cur][2], inBank[cur][2], inBank[cur][3], n);
   Mul(inBank[cur][4], inBank[cur][4], inBank[cur][5], n);
   Mul(inBank[cur][6], inBank[cur][6], inBank[cur][7], n);
   PipeBarrier<PIPE_V>();

   Add(inBank[cur][0], inBank[cur][0], inBank[cur][2], n);
   Add(inBank[cur][4], inBank[cur][4], inBank[cur][6], n);
   Add(inBank[cur][1], matWin[cur][3 * pitch], matWin[cur][1 * pitch], n);
   Add(s[3], matWin[cur][4 * pitch], matWin[cur][0], n);
   PipeBarrier<PIPE_V>();

   Muls(inBank[cur][0], inBank[cur][0], aw_scalar_c2(2, 1) * invz2, n);
   Muls(inBank[cur][4], inBank[cur][4], aw_scalar_c2(2, 2) * invz2, n);
   Muls(inBank[cur][1], inBank[cur][1], aw_scalar_c2(2, 1) * invy2, n);
   Muls(s[3], s[3], aw_scalar_c2(2, 2) * invy2, n);
   Muls(inBank[cur][2], matWin[cur][2 * pitch], aw_scalar_c2(2, 0) * (invz2 + invy2 + invx2), n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][4], n);
   Add(inBank[cur][1], inBank[cur][1], s[3], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][1], n);
   PipeBarrier<PIPE_V>();
   Add(s[3], inBank[cur][2], inBank[cur][0], n);
   Muls(inBank[cur][1], lamWin[cur][2 * pitch], 2.f, n);
   PipeBarrier<PIPE_V>();
   Add(s[3], inBank[cur][1], s[3], n);
   PipeBarrier<PIPE_V>();

   auto wShiftBase = matWin[cur][2 * pitch - 8];
   Gather(inBank[cur][0], wShiftBase, gatherIdx, 9 * 4, n);
   Gather(inBank[cur][2], wShiftBase, gatherIdx, 7 * 4, n);
   Gather(inBank[cur][4], wShiftBase, gatherIdx, 10 * 4, n);
   Gather(inBank[cur][6], wShiftBase, gatherIdx, 6 * 4, n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][2], n);
   Add(inBank[cur][4], inBank[cur][4], inBank[cur][6], n);
   PipeBarrier<PIPE_V>();
   Muls(inBank[cur][0], inBank[cur][0], aw_scalar_c2(2, 1) * invx2, n);
   Muls(inBank[cur][4], inBank[cur][4], aw_scalar_c2(2, 2) * invx2, n);
   PipeBarrier<PIPE_V>();
   Add(inBank[cur][0], inBank[cur][0], inBank[cur][4], n);
   PipeBarrier<PIPE_V>();
   Add(s[3], s[3], inBank[cur][0], n);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   PipeBarrier<PIPE_V>();
   if (inFlight[cur]) {
    if (cur == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    inFlight[cur] = false;
   }
   Sub(outSlot[cur], s[3], s[0], n);
   if (history) {
    Mul(s[1], lamWin[cur][2 * pitch], s[1], n);
    PipeBarrier<PIPE_V>();
    Muls(s[1], s[1], scale, n);
    PipeBarrier<PIPE_V>();
    Add(gradSlot[cur], s[1], s[2], n);
   }
   if (cur == 0) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(outGM[at], outSlot[0], n);
    if (history) DataCopy(gradGM[at], gradSlot[0], n);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
   } else {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(outGM[at], outSlot[1], n);
    if (history) DataCopy(gradGM[at], gradSlot[1], n);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
   }
   inFlight[cur] = true;
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   prevUsed = true;
   if (cur == 0) SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
   else SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
   inSlotUsed[cur] = true;
  }
  if (prevUsed) WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  if (inSlotUsed[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
  if (inSlotUsed[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
  if (inFlight[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
  if (inFlight[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
 } else if (useSpan) {
  int span = spanFit.span;
  int spanRows = spanFit.rows;
  int spanX = spanFit.xChunks;
  int spanY = (activeY + spanRows - 1) / spanRows;
  int spanChunk = (activeY + spanY - 1) / spanY;
  int64_t spanTasks = shots * int64_t(activeZ) * spanY * spanX;
  for (int64_t task = blkIdx; task < spanTasks; task += blkNum) {
   AwSpanLoc loc = aw_span_loc(task, spanX, spanY, activeZ, bwdLoZ, bwdLoY, bwdHiY, spanChunk, span, pitch, ny, plane);
   int n = loc.rows * loc.width;
   int winN = (loc.rows + 4) * loc.width;
   int width = loc.width;
   aw_load_span(lamWin[0], lamGM, loc.at - 2 * int64_t(pitch) + loc.x0, loc.rows + 4, width, pitch);
   aw_load_span(matWin[0], matGM, loc.local - 2 * int64_t(pitch) + loc.x0, loc.rows + 4, width, pitch);
   aw_load_span(inBank[0][0], lamGM, loc.at + stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(inBank[0][1], matGM, loc.local + stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(inBank[0][2], lamGM, loc.at - stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(inBank[0][3], matGM, loc.local - stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(inBank[0][4], lamGM, loc.at + 2 * stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(inBank[0][5], matGM, loc.local + 2 * stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(inBank[0][6], lamGM, loc.at - 2 * stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(inBank[0][7], matGM, loc.local - 2 * stepZ + loc.x0, loc.rows, width, pitch);
   aw_load_span(s[0], prevGM, loc.at + loc.x0, loc.rows, width, pitch);
   if (history) {
    aw_load_span(s[1], histGM, loc.at + loc.x0, loc.rows, width, pitch);
    aw_load_span(s[2], gradGM, loc.at + loc.x0, loc.rows, width, pitch);
   }
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Mul(matWin[0], lamWin[0], matWin[0], winN);
   Mul(inBank[0][0], inBank[0][0], inBank[0][1], n);
   Mul(inBank[0][2], inBank[0][2], inBank[0][3], n);
   Mul(inBank[0][4], inBank[0][4], inBank[0][5], n);
   Mul(inBank[0][6], inBank[0][6], inBank[0][7], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[0][0], inBank[0][0], inBank[0][2], n);
   Add(inBank[0][4], inBank[0][4], inBank[0][6], n);
   Add(inBank[0][1], matWin[0][3 * width], matWin[0][1 * width], n);
   Add(s[3], matWin[0][4 * width], matWin[0][0], n);
   PipeBarrier<PIPE_V>();
   Muls(inBank[0][0], inBank[0][0], aw_scalar_c2(2, 1) * invz2, n);
   Muls(inBank[0][4], inBank[0][4], aw_scalar_c2(2, 2) * invz2, n);
   Muls(inBank[0][1], inBank[0][1], aw_scalar_c2(2, 1) * invy2, n);
   Muls(s[3], s[3], aw_scalar_c2(2, 2) * invy2, n);
   Muls(inBank[0][2], matWin[0][2 * width], aw_scalar_c2(2, 0) * (invz2 + invy2 + invx2), n);
   PipeBarrier<PIPE_V>();
   Add(inBank[0][0], inBank[0][0], inBank[0][4], n);
   Add(inBank[0][1], inBank[0][1], s[3], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[0][0], inBank[0][0], inBank[0][1], n);
   PipeBarrier<PIPE_V>();
   Add(s[3], inBank[0][2], inBank[0][0], n);
   Muls(inBank[0][1], lamWin[0][2 * width], 2.f, n);
   PipeBarrier<PIPE_V>();
   Add(s[3], inBank[0][1], s[3], n);
   PipeBarrier<PIPE_V>();
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   aw_load_span_unaligned(inBank[0][0], lamGM, loc.at + loc.x0 + 1, loc.rows, width, pitch);
   aw_load_span_unaligned(inBank[0][1], matGM, loc.local + loc.x0 + 1, loc.rows, width, pitch);
   aw_load_span_unaligned(inBank[0][2], lamGM, loc.at + loc.x0 - 1, loc.rows, width, pitch);
   aw_load_span_unaligned(inBank[0][3], matGM, loc.local + loc.x0 - 1, loc.rows, width, pitch);
   aw_load_span_unaligned(inBank[0][4], lamGM, loc.at + loc.x0 + 2, loc.rows, width, pitch);
   aw_load_span_unaligned(inBank[0][5], matGM, loc.local + loc.x0 + 2, loc.rows, width, pitch);
   aw_load_span_unaligned(inBank[0][6], lamGM, loc.at + loc.x0 - 2, loc.rows, width, pitch);
   aw_load_span_unaligned(inBank[0][7], matGM, loc.local + loc.x0 - 2, loc.rows, width, pitch);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Mul(inBank[0][0], inBank[0][0], inBank[0][1], n);
   Mul(inBank[0][2], inBank[0][2], inBank[0][3], n);
   Mul(inBank[0][4], inBank[0][4], inBank[0][5], n);
   Mul(inBank[0][6], inBank[0][6], inBank[0][7], n);
   PipeBarrier<PIPE_V>();
   Add(inBank[0][0], inBank[0][0], inBank[0][2], n);
   Add(inBank[0][4], inBank[0][4], inBank[0][6], n);
   PipeBarrier<PIPE_V>();
   Muls(inBank[0][0], inBank[0][0], aw_scalar_c2(2, 1) * invx2, n);
   Muls(inBank[0][4], inBank[0][4], aw_scalar_c2(2, 2) * invx2, n);
   PipeBarrier<PIPE_V>();
   Add(inBank[0][0], inBank[0][0], inBank[0][4], n);
   PipeBarrier<PIPE_V>();
   Add(s[3], s[3], inBank[0][0], n);
   PipeBarrier<PIPE_V>();
   Sub(outSlot[0], s[3], s[0], n);
   if (history) {
    Mul(s[1], lamWin[0][2 * width], s[1], n);
    PipeBarrier<PIPE_V>();
    Muls(s[1], s[1], scale, n);
    PipeBarrier<PIPE_V>();
    Add(gradSlot[0], s[1], s[2], n);
   }
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   aw_store_span(outGM, outSlot[0], loc.at + loc.x0, loc.rows, width, pitch);
   if (history) aw_store_span(gradGM, gradSlot[0], loc.at + loc.x0, loc.rows, width, pitch);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
 } else {
  for (int64_t task = blkIdx; task < totalTasks; task += blkNum) {
   int xChunk = static_cast<int>(task % xChunks);
   int64_t tmp = task / xChunks;
   int yChunk = static_cast<int>(tmp % yChunks);
   tmp /= yChunks;
   int z = bwdLoZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;

   int y = bwdLoY + yChunk * chunkRows;
   int rows = bwdHiY - y < chunkRows ? (bwdHiY - y) : chunkRows;
   int x0 = xChunk * AINT_TILE;
   int n = (xChunks == 1) ? (rows * pitch) : (pitch - x0 < AINT_TILE ? (pitch - x0) : AINT_TILE);
   int64_t local = (int64_t(z) * ny + y) * pitch + x0;
   int64_t at = shot * plane + local;

   // General radius (1, 2, 3, 4) or pitch > AINT_TILE fallback.
   DataCopy(b[7], lamGM[at], n);
   DataCopy(b[8], matGM[local], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Mul(b[8], b[7], b[8], n);
   Muls(b[9], b[7], 2.f, n);
   PipeBarrier<PIPE_V>();
   Muls(b[8], b[8], aw_scalar_c2(radius, 0) * (invz2 + invy2 + invx2), n);
   PipeBarrier<PIPE_V>();
   Add(b[9], b[9], b[8], n);
   PipeBarrier<PIPE_V>();
   for (int k = 1; k <= radius; ++k) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(b[0], lamGM[at + k * stepZ], n);
    DataCopy(b[1], matGM[local + k * stepZ], n);
    DataCopy(b[2], lamGM[at - k * stepZ], n);
    DataCopy(b[3], matGM[local - k * stepZ], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(b[0], b[0], b[1], n);
    Mul(b[2], b[2], b[3], n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[0], b[2], n);
    PipeBarrier<PIPE_V>();
    Muls(b[0], b[0], aw_scalar_c2(radius, k) * invz2, n);
    PipeBarrier<PIPE_V>();
    Add(b[9], b[9], b[0], n);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(b[0], lamGM[at + k * pitch], n);
    DataCopy(b[1], matGM[local + k * pitch], n);
    DataCopy(b[2], lamGM[at - k * pitch], n);
    DataCopy(b[3], matGM[local - k * pitch], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(b[0], b[0], b[1], n);
    Mul(b[2], b[2], b[3], n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[0], b[2], n);
    PipeBarrier<PIPE_V>();
    Muls(b[0], b[0], aw_scalar_c2(radius, k) * invy2, n);
    PipeBarrier<PIPE_V>();
    Add(b[9], b[9], b[0], n);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    aw_int_read_unaligned(b[0], lamGM, at + k, n);
    aw_int_read_unaligned(b[1], matGM, local + k, n);
    aw_int_read_unaligned(b[2], lamGM, at - k, n);
    aw_int_read_unaligned(b[3], matGM, local - k, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(b[0], b[0], b[1], n);
    Mul(b[2], b[2], b[3], n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[0], b[2], n);
    PipeBarrier<PIPE_V>();
    Muls(b[0], b[0], aw_scalar_c2(radius, k) * invx2, n);
    PipeBarrier<PIPE_V>();
    Add(b[9], b[9], b[0], n);
    PipeBarrier<PIPE_V>();
   }
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   DataCopy(b[8], prevGM[at], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Sub(b[9], b[9], b[8], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(outGM[at], b[9], n);
   if (history) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(b[0], histGM[at], n);
    DataCopy(b[1], gradGM[at], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(b[0], b[7], b[0], n);
    PipeBarrier<PIPE_V>();
    Muls(b[0], b[0], scale, n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[0], b[1], n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gradGM[at], b[0], n);
   }
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
 }
}

// Batched 2D-strided ADDITIVE adjoint x-PML strip correction kernel (runs AFTER adj_interior & stage_adjoint):
// Updates poX, zoX and adds bwdX * (L_x_pml^T - d2x_int_adj) into lambdaCurrent on [0, xLeftEnd) and [xRightStart, pitch)
// for ALL active (z, y). ZERO z/y-neighbor or prev reads!
extern "C" __global__ __aicore__ void aw_scalar3_adj_x_pml_strips(
 GM_ADDR lambdaNext, GM_ADDR lambdaNext2, GM_ADDR psiX, GM_ADDR zetaX,
 GM_ADDR lambdaCurrent, GM_ADDR psiXNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr,
 int64_t count, int64_t plane, int ny, int pitch, int radius,
 int bwdLoZ, int bwdHiZ, int bwdLoY, int bwdHiY, int xLeftEnd, int xRightStart,
 int offAx, float invz, float invy, float invx) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 (void)lambdaNext2; (void)invz; (void)invy;
 int activeZ = bwdHiZ - bwdLoZ;
 int activeY = bwdHiY - bwdLoY;
 int nLeft = xLeftEnd;
 int nRight = pitch - xRightStart;
 if (activeZ <= 0 || activeY <= 0 || (nLeft <= 0 && nRight <= 0)) return;

 StaggeredVectors v;
 v.Init(lambdaNext, material, lambdaCurrent, count);
 constexpr int AW_ADJ_STRIP_WIN = 2560;
 constexpr int AW_STRIP_PROF = 256;
 TBuf<TPosition::VECCALC> lamWinBuf, matWinBuf, zXWinBuf, idxBuf, profIdxBuf, bxProfBuf;
 v.pipe.InitBuffer(lamWinBuf, AW_ADJ_STRIP_WIN * sizeof(float));
 v.pipe.InitBuffer(matWinBuf, AW_ADJ_STRIP_WIN * sizeof(float));
 v.pipe.InitBuffer(zXWinBuf, AW_ADJ_STRIP_WIN * sizeof(float));
 v.pipe.InitBuffer(idxBuf, STAGGERED_TILE * sizeof(uint32_t));
 v.pipe.InitBuffer(profIdxBuf, STAGGERED_TILE * sizeof(uint32_t));
 v.pipe.InitBuffer(bxProfBuf, 2 * AW_STRIP_PROF * sizeof(float));
 LocalTensor<float> lamWin = lamWinBuf.Get<float>();
 LocalTensor<float> matWin = matWinBuf.Get<float>();
 LocalTensor<float> zXWin = zXWinBuf.Get<float>();
 LocalTensor<uint32_t> gatherIdx = idxBuf.Get<uint32_t>();
 LocalTensor<uint32_t> profTileIdx = profIdxBuf.Get<uint32_t>();
 LocalTensor<float> bxProf = bxProfBuf.Get<float>();
 LocalTensor<float> dbxProf = bxProf[AW_STRIP_PROF];
 GlobalTensor<float> prof, pX, zX, poX, zoX;
 prof.SetGlobalBuffer((__gm__ float*)profilesAddr);
 pX.SetGlobalBuffer((__gm__ float*)psiX); zX.SetGlobalBuffer((__gm__ float*)zetaX);
 poX.SetGlobalBuffer((__gm__ float*)psiXNew); zoX.SetGlobalBuffer((__gm__ float*)zetaXNew);

 int64_t shots = count / plane;
 int padX = pitch + 16;
 int offAxData = offAx + 8;
 int offBxData = offAx + padX + 8;
 int offDbxData = offAx + 2 * padX + 8;
 int offPhysX = offAx + 3 * padX;
 int offBwdX = offPhysX + 2 * pitch;

 for (int side = 0; side < 2; ++side) {
  int x0 = side == 0 ? 0 : xRightStart;
  int w = side == 0 ? nLeft : nRight;
  if (w <= 0 || w > STAGGERED_TILE) continue;
  int maxRows = STAGGERED_TILE / w;
  if (maxRows > activeY) maxRows = activeY;
  if (maxRows > 4095) maxRows = 4095;
  int wPad = w + 16;
  bool useGatherStrip = (radius == 2) && (wPad <= pitch) && ((AW_ADJ_STRIP_WIN / wPad) >= 1);
  if (useGatherStrip) {
   int maxRowsWin = AW_ADJ_STRIP_WIN / wPad;
   if (maxRows > maxRowsWin) maxRows = maxRowsWin;
   aw_init_strip_gather_idx(gatherIdx, maxRows, w, wPad);
   aw_init_strip_gather_idx(profTileIdx, maxRows, w, 0);
  }
  int yChunks = (activeY + maxRows - 1) / maxRows;
  int64_t totalTasks = shots * activeZ * yChunks;

  bool bxStripCached = useGatherStrip && (wPad <= AW_STRIP_PROF);
  aw_load_x_profile_row0(v, 21, prof, offAxData, w, x0, w);
  aw_load_x_profile_row0(v, 22, prof, offPhysX, w, x0, w);
  aw_load_x_profile_row0(v, 19, prof, offBwdX, w, x0, w);
  if (bxStripCached) {
   DataCopyExtParams ep{1, static_cast<uint32_t>(wPad * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{false, 0, 0, 0};
   DataCopyPad(bxProf, prof[offBxData + x0 - 8], ep, pad);
   DataCopyPad(dbxProf, prof[offDbxData + x0 - 8], ep, pad);
  }
  v.WaitMte2ToV();
  if (maxRows > 1) {
   aw_tile_x_in_ub(v, 21, w, maxRows);
   aw_tile_x_in_ub(v, 22, w, maxRows);
   aw_tile_x_in_ub(v, 19, w, maxRows);
  }

  uint16_t blkLen = static_cast<uint16_t>(w / 8);
  uint16_t gmStride = static_cast<uint16_t>((pitch - w) / 8);
  uint32_t byteLen = static_cast<uint32_t>(w * sizeof(float));
  uint32_t byteStride = static_cast<uint32_t>((pitch - w) * sizeof(float));

  for (int64_t task = int64_t(GetBlockIdx()); task < totalTasks; task += int64_t(GetBlockNum())) {
   int yChunk = static_cast<int>(task % yChunks);
   int64_t tmp = task / yChunks;
   int z = bwdLoZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;

   int y = bwdLoY + yChunk * maxRows;
   int rows = bwdHiY - y < maxRows ? (bwdHiY - y) : maxRows;
   int n = rows * w;
   int64_t local = (int64_t(z) * ny + y) * pitch + x0;
   int64_t at = shot * plane + local;

   if (useGatherStrip) {
    // ONLY 5 aligned 2D reads total (lamWin, matWin, pXWin, zXWin, lam_old) -- ZERO z/y/prev reads!
    uint16_t blkLenPad = static_cast<uint16_t>(wPad / 8);
    uint16_t gmStridePad = static_cast<uint16_t>((pitch - wPad) / 8);
    int winN = rows * wPad;
    DataCopyParams dpP(static_cast<uint16_t>(rows), blkLenPad, gmStridePad, 0);
    DataCopy(lamWin, v.f[at - 8], dpP);
    DataCopy(matWin, v.c[local - 8], dpP);
    DataCopy(zXWin, zX[at - 8], dpP);
    aw_strip_read2d(v.b[28], v.s, at, rows, blkLen, gmStride, byteLen, byteStride);
    v.WaitMte2ToV();

    Mul(matWin, lamWin, matWin, winN);
    v.VBarrier();
    v.WaitVToMte2();
    // lamWin is now FREE -> reuse for pXWin!
    DataCopy(lamWin, pX[at - 8], dpP);
    if (!bxStripCached) {
     aw_load_x_profile_row0(v, 5, prof, offBxData, w, x0, w, 0);
    }

    Gather(v.b[27], matWin, gatherIdx, 8 * 4, n);
    Gather(v.b[18], zXWin, gatherIdx, 8 * 4, n);
    Duplicate(v.b[23], 0.f, n);
    Duplicate(v.b[25], 0.f, n);
    if (bxStripCached) {
     Gather(v.b[5], bxProf, profTileIdx, 8 * 4, n);
    }
    v.WaitMte2ToV();
    if (!bxStripCached && rows > 1) {
     aw_tile_x_in_ub(v, 5, w, rows);
    }
    Gather(v.b[13], lamWin, gatherIdx, 8 * 4, n);
    // b[26] accumulates d2x_int_adj (pure interior second derivative of w = lam * v2dt2)
    Muls(v.b[26], v.b[27], aw_scalar_c2(2, 0), n);
    Adds(v.b[10], v.b[5], 1.f, n);
    v.VBarrier();
    Mul(v.b[11], v.b[10], v.b[27], n);
    Mul(v.b[12], v.b[5], v.b[18], n);
    v.VBarrier();
    Add(v.b[11], v.b[11], v.b[12], n);
    v.VBarrier();
    Mul(v.b[1], v.b[10], v.b[11], n);
    v.VBarrier();
    Muls(v.b[24], v.b[1], aw_scalar_c2(2, 0), n);
    v.VBarrier();
    if (!bxStripCached) v.WaitVToMte2();

    for (int pass = 1; pass <= 4; ++pass) {
     int kOff = (pass & 1) ? ((pass + 1) / 2) : -(pass / 2);
     uint32_t baseB = static_cast<uint32_t>((8 + kOff) * 4);
     if (bxStripCached) {
      // 1-shot Gather shifts AND tiles bxProf/dbxProf across all rows (ZERO aw_tile_x_in_ub scalar loops!)
      Gather(v.b[5], bxProf, profTileIdx, baseB, n);
      Gather(v.b[6], dbxProf, profTileIdx, baseB, n);
      Gather(v.b[3], matWin, gatherIdx, baseB, n);
      Gather(v.b[7], lamWin, gatherIdx, baseB, n);
      Gather(v.b[8], zXWin, gatherIdx, baseB, n);
      v.VBarrier();
     } else {
      aw_load_x_profile_row0(v, 5, prof, offBxData, w, x0, w, kOff);
      aw_load_x_profile_row0(v, 6, prof, offDbxData, w, x0, w, kOff);
      Gather(v.b[3], matWin, gatherIdx, baseB, n);
      Gather(v.b[7], lamWin, gatherIdx, baseB, n);
      Gather(v.b[8], zXWin, gatherIdx, baseB, n);
      v.WaitMte2ToV();
      if (rows > 1) {
       aw_tile_x_in_ub(v, 5, w, rows);
       aw_tile_x_in_ub(v, 6, w, rows);
      }
     }
     // Accumulate w[kOff] * c2(2, |kOff|) into b[26] (d2x_int_adj)!
     int kAbs = (pass + 1) / 2;
     Muls(v.b[4], v.b[3], aw_scalar_c2(2, kAbs), n);
     Adds(v.b[10], v.b[5], 1.f, n);
     v.VBarrier();
     Add(v.b[26], v.b[26], v.b[4], n);
     Mul(v.b[11], v.b[10], v.b[3], n);
     Mul(v.b[12], v.b[5], v.b[8], n);
     v.VBarrier();
     Add(v.b[11], v.b[11], v.b[12], n);
     v.VBarrier();
     Muls(v.b[2], v.b[11], 1.f, n);
     Mul(v.b[1], v.b[10], v.b[11], n);
     v.VBarrier();
     Mul(v.b[0], v.b[6], v.b[2], n);
     Mul(v.b[12], v.b[5], v.b[7], n);
     v.VBarrier();
     Add(v.b[0], v.b[0], v.b[12], n);
     v.VBarrier();
     if (pass & 1) {
      Muls(v.b[14], v.b[0], 1.f, n);
      Muls(v.b[15], v.b[1], 1.f, n);
      Muls(v.b[16], v.b[2], 1.f, n);
     } else {
      int k = pass / 2;
      Sub(v.b[0], v.b[14], v.b[0], n);
      Add(v.b[1], v.b[15], v.b[1], n);
      Sub(v.b[2], v.b[16], v.b[2], n);
      v.VBarrier();
      Muls(v.b[0], v.b[0], aw_scalar_c1(2, k), n);
      Muls(v.b[1], v.b[1], aw_scalar_c2(2, k), n);
      Muls(v.b[2], v.b[2], aw_scalar_c1(2, k), n);
      v.VBarrier();
      Add(v.b[23], v.b[23], v.b[0], n);
      Add(v.b[24], v.b[24], v.b[1], n);
      Add(v.b[25], v.b[25], v.b[2], n);
     }
     v.VBarrier();
     if (!bxStripCached) v.WaitVToMte2();
    }
    Muls(v.b[23], v.b[23], invx, n);
    Muls(v.b[24], v.b[24], invx * invx, n);
    Muls(v.b[25], v.b[25], invx, n);
    Muls(v.b[26], v.b[26], invx * invx, n);
    v.VBarrier();
    Sub(v.b[24], v.b[24], v.b[23], n);
    Sub(v.b[15], v.b[13], v.b[25], n);
    Add(v.b[16], v.b[27], v.b[18], n);
    v.VBarrier();
    // deltaLxAdj = bwdX * (L_x_pml^T - d2x_int_adj)
    Sub(v.b[24], v.b[24], v.b[26], n);
    Mul(v.b[15], v.b[15], v.b[21], n);
    Mul(v.b[16], v.b[16], v.b[21], n);
    v.VBarrier();
    Mul(v.b[24], v.b[24], v.b[19], n);
    Mul(v.b[20], v.b[15], v.b[19], n);
    Mul(v.b[18], v.b[16], v.b[19], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], poX, at, rows, blkLen, gmStride);
    aw_strip_write2d(v.b[18], zoX, at, rows, blkLen, gmStride);
    Add(v.b[0], v.b[28], v.b[24], n);
    v.VBarrier();
    v.WaitMte3Done();
    Mul(v.b[20], v.b[0], v.b[22], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], v.s, at, rows, blkLen, gmStride);
    v.WaitMte3Done();
    v.WaitVToMte2();
   } else {
    // General radius (1, 2, 3, 4) additive X-PML adjoint correction
    aw_strip_read2d(v.b[28], v.f, at, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[27], v.c, local, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[13], pX, at, rows, blkLen, gmStride, byteLen, byteStride);
    aw_strip_read2d(v.b[18], zX, at, rows, blkLen, gmStride, byteLen, byteStride);
    aw_load_x_profile_row0(v, 5, prof, offBxData, w, x0, w, 0);
    Duplicate(v.b[23], 0.f, n);
    Duplicate(v.b[25], 0.f, n);
    v.WaitMte2ToV();
    if (rows > 1) aw_tile_x_in_ub(v, 5, w, rows);
    Mul(v.b[27], v.b[28], v.b[27], n);
    Adds(v.b[10], v.b[5], 1.f, n);
    v.VBarrier();
    Muls(v.b[26], v.b[27], aw_scalar_c2(radius, 0), n);
    Mul(v.b[11], v.b[10], v.b[27], n);
    Mul(v.b[12], v.b[5], v.b[18], n);
    v.VBarrier();
    Add(v.b[11], v.b[11], v.b[12], n);
    v.VBarrier();
    Mul(v.b[1], v.b[10], v.b[11], n);
    v.VBarrier();
    Muls(v.b[24], v.b[1], aw_scalar_c2(radius, 0), n);
    v.VBarrier();
    v.WaitVToMte2();

    for (int pass = 1; pass <= 2 * radius; ++pass) {
     int kOff = (pass & 1) ? ((pass + 1) / 2) : -(pass / 2);
     aw_strip_read2d(v.b[3], v.f, at, rows, blkLen, gmStride, byteLen, byteStride, kOff);
     aw_strip_read2d(v.b[4], v.c, local, rows, blkLen, gmStride, byteLen, byteStride, kOff);
     aw_strip_read2d(v.b[7], pX, at, rows, blkLen, gmStride, byteLen, byteStride, kOff);
     aw_strip_read2d(v.b[8], zX, at, rows, blkLen, gmStride, byteLen, byteStride, kOff);
     aw_load_x_profile_row0(v, 5, prof, offBxData, w, x0, w, kOff);
     aw_load_x_profile_row0(v, 6, prof, offDbxData, w, x0, w, kOff);
     v.WaitMte2ToV();
     if (rows > 1) {
      aw_tile_x_in_ub(v, 5, w, rows);
      aw_tile_x_in_ub(v, 6, w, rows);
     }
     Mul(v.b[3], v.b[3], v.b[4], n);
     Adds(v.b[10], v.b[5], 1.f, n);
     v.VBarrier();
     int kAbs = (pass + 1) / 2;
     Muls(v.b[4], v.b[3], aw_scalar_c2(radius, kAbs), n);
     Mul(v.b[11], v.b[10], v.b[3], n);
     Mul(v.b[12], v.b[5], v.b[8], n);
     v.VBarrier();
     Add(v.b[26], v.b[26], v.b[4], n);
     Add(v.b[11], v.b[11], v.b[12], n);
     v.VBarrier();
     Muls(v.b[2], v.b[11], 1.f, n);
     Mul(v.b[1], v.b[10], v.b[11], n);
     v.VBarrier();
     Mul(v.b[0], v.b[6], v.b[2], n);
     Mul(v.b[12], v.b[5], v.b[7], n);
     v.VBarrier();
     Add(v.b[0], v.b[0], v.b[12], n);
     v.VBarrier();
     if (pass & 1) {
      Muls(v.b[14], v.b[0], 1.f, n);
      Muls(v.b[15], v.b[1], 1.f, n);
      Muls(v.b[16], v.b[2], 1.f, n);
     } else {
      int k = pass / 2;
      Sub(v.b[0], v.b[14], v.b[0], n);
      Add(v.b[1], v.b[15], v.b[1], n);
      Sub(v.b[2], v.b[16], v.b[2], n);
      v.VBarrier();
      Muls(v.b[0], v.b[0], aw_scalar_c1(radius, k), n);
      Muls(v.b[1], v.b[1], aw_scalar_c2(radius, k), n);
      Muls(v.b[2], v.b[2], aw_scalar_c1(radius, k), n);
      v.VBarrier();
      Add(v.b[23], v.b[23], v.b[0], n);
      Add(v.b[24], v.b[24], v.b[1], n);
      Add(v.b[25], v.b[25], v.b[2], n);
     }
     v.VBarrier();
     v.WaitVToMte2();
    }
    aw_strip_read2d(v.b[28], v.s, at, rows, blkLen, gmStride, byteLen, byteStride);
    Muls(v.b[23], v.b[23], invx, n);
    Muls(v.b[24], v.b[24], invx * invx, n);
    Muls(v.b[25], v.b[25], invx, n);
    Muls(v.b[26], v.b[26], invx * invx, n);
    v.VBarrier();
    Sub(v.b[24], v.b[24], v.b[23], n);
    Sub(v.b[15], v.b[13], v.b[25], n);
    Add(v.b[16], v.b[27], v.b[18], n);
    v.VBarrier();
    Sub(v.b[24], v.b[24], v.b[26], n);
    Mul(v.b[15], v.b[15], v.b[21], n);
    Mul(v.b[16], v.b[16], v.b[21], n);
    v.VBarrier();
    Mul(v.b[24], v.b[24], v.b[19], n);
    Mul(v.b[20], v.b[15], v.b[19], n);
    Mul(v.b[18], v.b[16], v.b[19], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], poX, at, rows, blkLen, gmStride);
    aw_strip_write2d(v.b[18], zoX, at, rows, blkLen, gmStride);
    v.WaitMte2ToV();
    Add(v.b[0], v.b[28], v.b[24], n);
    v.VBarrier();
    v.WaitMte3Done();
    Mul(v.b[20], v.b[0], v.b[22], n);
    v.WaitVToMte3();
    aw_strip_write2d(v.b[20], v.s, at, rows, blkLen, gmStride);
    v.WaitMte3Done();
    v.WaitVToMte2();
   }
  }
 }
}

