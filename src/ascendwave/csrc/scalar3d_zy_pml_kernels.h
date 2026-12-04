#pragma once
#include "scalar_coeff_io.h"

constexpr int AW_ZY_TILE = 2048;
constexpr int AW_ZY_WIN = 3200;
constexpr int AW_ZY_PROF = 1536;

// Dedicated 4th-order (radius == 2) forward Z/Y-PML shell kernel with 2048-float tiles (156 KB UB).
// Eliminates 9 unused x-PML profile slots, doubles rows/task (10-row Y-PML fits in 1 single task on 128^3!),
// uses UB uWin + pYWin sliding windows, and computes pure-interior X via UB Gather overlapped with v2dt2/prev reads.
extern "C" __global__ __aicore__ void aw_scalar3_fwd_zy_pml(
 GM_ADDR current, GM_ADDR previous, GM_ADDR psiZ, GM_ADDR psiY, GM_ADDR zetaZ, GM_ADDR zetaY,
 GM_ADDR next, GM_ADDR psiZNew, GM_ADDR psiYNew, GM_ADDR zetaZNew, GM_ADDR zetaYNew,
 GM_ADDR material, GM_ADDR profilesAddr, GM_ADDR history,
 int64_t count, int64_t plane, int nz, int ny, int pitch, int lz, int ly,
 int fwdLoZ, int fwdHiZ, int fwdLoY, int fwdHiY,
 int offAy, int offAx, float invz, float invy, float invx) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 constexpr int radius = 2;
 int activeZ = lz - 4;
 if (activeZ <= 0 || ly - 4 <= 0) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, uWinBuf, pYWinBuf, profBuf, outBuf;
 pipe.InitBuffer(workBuf, 15 * AW_ZY_TILE * sizeof(float));
 pipe.InitBuffer(uWinBuf, AW_ZY_WIN * sizeof(float));
 pipe.InitBuffer(pYWinBuf, AW_ZY_WIN * sizeof(float));
 pipe.InitBuffer(profBuf, AW_ZY_PROF * sizeof(float));
 pipe.InitBuffer(outBuf, 2 * AW_ZY_TILE * sizeof(float));
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> b[15];
 for (int i = 0; i < 15; ++i) b[i] = wBase[i * AW_ZY_TILE];
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[AW_ZY_TILE]};
 LocalTensor<float> uWin = uWinBuf.Get<float>();
 LocalTensor<float> pYWin = pYWinBuf.Get<float>();
 LocalTensor<float> profUB = profBuf.Get<float>();

 GlobalTensor<float> uGM, prevGM, nextGM, matGM, profGM, histGM;
 GlobalTensor<float> pZ, zZ, poZ, zoZ, pY, zY, poY, zoY;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 prevGM.SetGlobalBuffer((__gm__ float*)previous);
 nextGM.SetGlobalBuffer((__gm__ float*)next);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 profGM.SetGlobalBuffer((__gm__ float*)profilesAddr);
 if (history) histGM.SetGlobalBuffer((__gm__ float*)history);
 pZ.SetGlobalBuffer((__gm__ float*)psiZ); zZ.SetGlobalBuffer((__gm__ float*)zetaZ);
 poZ.SetGlobalBuffer((__gm__ float*)psiZNew); zoZ.SetGlobalBuffer((__gm__ float*)zetaZNew);
 pY.SetGlobalBuffer((__gm__ float*)psiY); zY.SetGlobalBuffer((__gm__ float*)zetaY);
 poY.SetGlobalBuffer((__gm__ float*)psiYNew); zoY.SetGlobalBuffer((__gm__ float*)zetaYNew);

 int maxRowsTile = AW_ZY_TILE / pitch;
 int maxRowsWin = (AW_ZY_WIN / pitch) - 4;
 int maxRows = maxRowsTile < maxRowsWin ? maxRowsTile : maxRowsWin;
 if (maxRows > 24) maxRows = 24;
 if (maxRows < 1) return;

 int64_t shots = count / plane;
 int lowYCount = fwdLoY > 2 ? (fwdLoY - 2) : 0;
 int nLowY = lowYCount > 0 ? ((lowYCount + maxRows - 1) / maxRows) : 0;
 int midY = fwdHiY > fwdLoY ? (fwdHiY - fwdLoY) : 0;
 int nMidY = midY > 0 ? ((midY + maxRows - 1) / maxRows) : 0;
 int yEnd = ly - 2;
 int highYCount = yEnd > fwdHiY ? (yEnd - fwdHiY) : 0;
 int nHighY = highYCount > 0 ? ((highYCount + maxRows - 1) / maxRows) : 0;
 int yChunks = nLowY + nMidY + nHighY;
 int pmlZLow = fwdLoZ > 2 ? (fwdLoZ - 2) : 0;
 int intZ = fwdHiZ > fwdLoZ ? (fwdHiZ - fwdLoZ) : 0;
 int zEnd = lz - 2;
 int pmlZHigh = zEnd > fwdHiZ ? (zEnd - fwdHiZ) : 0;
 int pmlZCount = pmlZLow + pmlZHigh;
 int pmlYChunks = nLowY + nHighY;
 int64_t pmlZTasks = int64_t(pmlZCount) * yChunks;
 int64_t tasksPerShot = pmlZTasks + int64_t(intZ) * pmlYChunks;
 int64_t totalTasks = shots * tasksPerShot;
 if (totalTasks <= 0) return;

 int padX = pitch + 16;
 int offPhysX = offAx + 3 * padX;
 int stepZ = ny * pitch;

 // Cache 1D z/y profiles + physX (tiled maxRows times in b[13]) + gatherIdx ONCE per kernel!
 bool profCached = (offAx <= AW_ZY_PROF);
 if (profCached) {
  DataCopy(profUB, profGM, (offAx + 7) & ~7);
 }
 {
  int64_t pos = offPhysX;
  if ((pos & 7) == 0) {
   DataCopy(b[13], profGM[pos], pitch);
  } else {
   DataCopyExtParams ep{1, static_cast<uint32_t>(pitch * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{false, 0, 0, 0};
   DataCopyPad(b[13], profGM[pos], ep, pad);
  }
 }
 SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
 WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
 for (int filled = 1; filled < maxRows; filled *= 2) {
  int chunk = (maxRows - filled < filled ? maxRows - filled : filled) * pitch;
  Muls(b[13][filled * pitch], b[13][0], 1.f, chunk);
  PipeBarrier<PIPE_V>();
 }
 PipeBarrier<PIPE_ALL>();

 float invz2 = invz * invz;
 float invy2 = invy * invy;
 float invx2 = invx * invx;

 bool inFlight[2] = {false, false};
 int cachedY = -1, cachedRows = -1;
 float ayR[28], byR[24], dbyR[24];
 int iter = 0;
 for (int64_t task = int64_t(GetBlockIdx()); task < totalTasks; task += int64_t(GetBlockNum()), ++iter) {
  int ping = iter & 1;
  int64_t shot = task / tasksPerShot;
  int64_t sTask = task % tasksPerShot;
  int z, yChunk;
  if (sTask < pmlZTasks) {
   int zIdx = static_cast<int>(sTask % pmlZCount);
   yChunk = static_cast<int>(sTask / pmlZCount);
   z = zIdx < pmlZLow ? (2 + zIdx) : (fwdHiZ + (zIdx - pmlZLow));
  } else {
   int64_t rem = sTask - pmlZTasks;
   int py = static_cast<int>(rem / intZ);
   yChunk = py < nLowY ? py : (nLowY + nMidY + (py - nLowY));
   z = fwdLoZ + static_cast<int>(rem % intZ);
  }

  int y, rows;
  bool isPmlY;
  if (yChunk < nLowY) {
   y = 2 + yChunk * maxRows;
   rows = fwdLoY - y < maxRows ? (fwdLoY - y) : maxRows;
   isPmlY = true;
  } else if (yChunk < nLowY + nMidY) {
   int m = yChunk - nLowY;
   y = fwdLoY + m * maxRows;
   rows = fwdHiY - y < maxRows ? (fwdHiY - y) : maxRows;
   isPmlY = false;
  } else {
   int hIdx = yChunk - nLowY - nMidY;
   y = fwdHiY + hIdx * maxRows;
   rows = yEnd - y < maxRows ? (yEnd - y) : maxRows;
   isPmlY = true;
  }
  int n = rows * pitch;
  int winN = (rows + 4) * pitch;
  bool isPmlZ = (z < fwdLoZ || z >= fwdHiZ);
  int64_t local = (int64_t(z) * ny + y) * pitch;
  int64_t at = shot * plane + local;

  // === AXIS 0: Z (burst uWin + z+/-1,2 together!) ===
  if (!isPmlZ) {
   DataCopy(uWin, uGM[at - 2 * pitch], winN);
   DataCopy(b[0], uGM[at + stepZ], n);
   DataCopy(b[1], uGM[at - stepZ], n);
   DataCopy(b[2], uGM[at + 2 * stepZ], n);
   DataCopy(b[3], uGM[at - 2 * stepZ], n);
   if (isPmlY) {
    // Overlap pYWin & zY reads in the SAME burst!
    DataCopy(pYWin, pY[at - 2 * pitch], winN);
    DataCopy(b[4], zY[at], n);
   }
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Add(b[0], b[0], b[1], n);
   Add(b[2], b[2], b[3], n);
   Muls(b[14], uWin[2 * pitch], aw_scalar_c2(2, 0) * invz2, n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c2(2, 1) * invz2, n);
   Muls(b[2], b[2], aw_scalar_c2(2, 2) * invz2, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[2], n);
   PipeBarrier<PIPE_V>();
   Add(b[14], b[14], b[0], n);
   PipeBarrier<PIPE_V>();
  } else {
   float ap1 = (z + 1 < lz) ? (profCached ? profUB.GetValue(z + 1) : profGM.GetValue(z + 1)) : 0.f;
   float am1 = (z - 1 >= 0) ? (profCached ? profUB.GetValue(z - 1) : profGM.GetValue(z - 1)) : 0.f;
   float ap2 = (z + 2 < lz) ? (profCached ? profUB.GetValue(z + 2) : profGM.GetValue(z + 2)) : 0.f;
   float am2 = (z - 2 >= 0) ? (profCached ? profUB.GetValue(z - 2) : profGM.GetValue(z - 2)) : 0.f;
   float a0 = profCached ? profUB.GetValue(z) : profGM.GetValue(z);
   float b0 = profCached ? profUB.GetValue(nz + z) : profGM.GetValue(nz + z);
   float db0 = profCached ? profUB.GetValue(2 * nz + z) : profGM.GetValue(2 * nz + z);
   float bp1 = b0 + 1.f;

   DataCopy(uWin, uGM[at - 2 * pitch], winN);
   DataCopy(b[0], uGM[at + stepZ], n);
   DataCopy(b[1], uGM[at - stepZ], n);
   DataCopy(b[2], uGM[at + 2 * stepZ], n);
   DataCopy(b[3], uGM[at - 2 * stepZ], n);
   DataCopy(b[4], pZ[at + stepZ], n);
   DataCopy(b[5], pZ[at - stepZ], n);
   DataCopy(b[6], pZ[at + 2 * stepZ], n);
   DataCopy(b[7], pZ[at - 2 * stepZ], n);
   DataCopy(b[11], zZ[at], n);
   DataCopy(b[12], pZ[at], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

   Sub(b[8], b[0], b[1], n);
   Add(b[0], b[0], b[1], n);
   Sub(b[1], b[2], b[3], n);
   Add(b[2], b[2], b[3], n);
   Muls(b[9], uWin[2 * pitch], aw_scalar_c2(2, 0), n);
   Muls(b[4], b[4], ap1, n);
   Muls(b[5], b[5], am1, n);
   Muls(b[6], b[6], ap2, n);
   Muls(b[7], b[7], am2, n);
   PipeBarrier<PIPE_V>();
   Muls(b[8], b[8], aw_scalar_c1(2, 1), n);
   Muls(b[0], b[0], aw_scalar_c2(2, 1), n);
   Muls(b[1], b[1], aw_scalar_c1(2, 2), n);
   Muls(b[2], b[2], aw_scalar_c2(2, 2), n);
   Sub(b[10], b[4], b[5], n);
   Sub(b[3], b[6], b[7], n);
   PipeBarrier<PIPE_V>();
   Add(b[8], b[8], b[1], n);
   Add(b[9], b[9], b[0], n);
   Muls(b[10], b[10], aw_scalar_c1(2, 1) * invz, n);
   Muls(b[3], b[3], aw_scalar_c1(2, 2) * invz, n);
   PipeBarrier<PIPE_V>();
   Add(b[9], b[9], b[2], n);
   Add(b[10], b[10], b[3], n);
   Muls(b[8], b[8], invz, n);
   PipeBarrier<PIPE_V>();
   Muls(b[9], b[9], invz2, n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[9], bp1, n);
   Muls(b[1], b[8], db0, n);
   Muls(b[2], b[8], b0, n);
   Muls(b[3], b[12], a0, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[1], n);
   Add(b[2], b[2], b[3], n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[10], n);
   Mul(b[6], b[2], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(poZ[at], b[6], n);
   Muls(b[2], b[0], b0, n);
   Muls(b[3], b[11], a0, n);
   PipeBarrier<PIPE_V>();
   Add(b[2], b[2], b[3], n);
   Muls(b[14], b[0], bp1, n);
   PipeBarrier<PIPE_V>();
   Mul(b[7], b[2], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(zoZ[at], b[7], n);
   Add(b[14], b[14], b[3], n);
   PipeBarrier<PIPE_V>();
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   if (isPmlY) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(pYWin, pY[at - 2 * pitch], winN);
    DataCopy(b[4], zY[at], n);
   }
  }

  // === AXIS 1: Y ===
  if (!isPmlY) {
   Add(b[0], uWin[3 * pitch], uWin[pitch], n);
   Add(b[1], uWin[4 * pitch], uWin[0], n);
   Muls(b[2], uWin[2 * pitch], aw_scalar_c2(2, 0) * invy2, n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c2(2, 1) * invy2, n);
   Muls(b[1], b[1], aw_scalar_c2(2, 2) * invy2, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[1], n);
   PipeBarrier<PIPE_V>();
   Add(b[2], b[2], b[0], n);
   PipeBarrier<PIPE_V>();
   Add(b[14], b[14], b[2], n);
   PipeBarrier<PIPE_V>();
  } else {
   // pYWin and zY (b[4]) are ALREADY loaded (if !isPmlZ) or in-flight (if isPmlZ)!
   Sub(b[8], uWin[3 * pitch], uWin[pitch], n);
   Add(b[9], uWin[3 * pitch], uWin[pitch], n);
   Sub(b[0], uWin[4 * pitch], uWin[0], n);
   Add(b[1], uWin[4 * pitch], uWin[0], n);
   Muls(b[2], uWin[2 * pitch], aw_scalar_c2(2, 0), n);
   PipeBarrier<PIPE_V>();
   Muls(b[8], b[8], aw_scalar_c1(2, 1), n);
   Muls(b[9], b[9], aw_scalar_c2(2, 1), n);
   Muls(b[0], b[0], aw_scalar_c1(2, 2), n);
   Muls(b[1], b[1], aw_scalar_c2(2, 2), n);
   PipeBarrier<PIPE_V>();
   Add(b[8], b[8], b[0], n);
   Add(b[9], b[9], b[2], n);
   PipeBarrier<PIPE_V>();
   Add(b[9], b[9], b[1], n);
   Muls(b[8], b[8], invy, n);
   PipeBarrier<PIPE_V>();
   Muls(b[9], b[9], invy2, n);

   if (y != cachedY || rows != cachedRows) {
    for (int i = 0; i < rows + 4; ++i) {
     int j = y - 2 + i;
     ayR[i] = (j >= 0 && j < ly) ? (profCached ? profUB.GetValue(offAy + j) : profGM.GetValue(offAy + j)) : 0.f;
    }
    for (int r = 0; r < rows; ++r) {
     int j = y + r;
     byR[r] = (j >= 0 && j < ly) ? (profCached ? profUB.GetValue(offAy + ny + j) : profGM.GetValue(offAy + ny + j)) : 0.f;
     dbyR[r] = (j >= 0 && j < ly) ? (profCached ? profUB.GetValue(offAy + 2 * ny + j) : profGM.GetValue(offAy + 2 * ny + j)) : 0.f;
    }
    cachedY = y;
    cachedRows = rows;
   }
   // Alias ayWin (2816 floats) over b[0..1] (4096 floats, both dead!) to compute apWin = ayWin * pYWin ONCE!
   LocalTensor<float> ayWin = wBase[0];
   for (int i = 0; i < rows + 4; ++i) {
    Duplicate(ayWin[i * pitch], ayR[i], pitch);
   }
   for (int r = 0; r < rows; ++r) {
    Duplicate(b[6][r * pitch], byR[r], pitch);
    Duplicate(b[7][r * pitch], dbyR[r], pitch);
   }
   PipeBarrier<PIPE_V>();
   if (isPmlZ) {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   }
   // One single Mul over winN replaces 4*rows per-row Muls + rows Duplicate(ay)!
   Mul(pYWin, ayWin, pYWin, winN);
   Mul(b[3], ayWin[2 * pitch], b[4], n);
   Adds(b[11], b[6], 1.f, n);
   PipeBarrier<PIPE_V>();
   Sub(b[10], pYWin[3 * pitch], pYWin[1 * pitch], n);
   Sub(b[2], pYWin[4 * pitch], pYWin[0], n);
   Mul(b[0], b[7], b[8], n);
   Mul(b[1], b[6], b[8], n);
   Mul(b[7], b[11], b[9], n);
   PipeBarrier<PIPE_V>();
   Muls(b[10], b[10], aw_scalar_c1(2, 1) * invy, n);
   Muls(b[2], b[2], aw_scalar_c1(2, 2) * invy, n);
   Add(b[7], b[7], b[0], n);
   Add(b[1], b[1], pYWin[2 * pitch], n);
   PipeBarrier<PIPE_V>();
   Add(b[10], b[10], b[2], n);
   Mul(b[12], b[1], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(poY[at], b[12], n);
   PipeBarrier<PIPE_V>();
   Add(b[7], b[7], b[10], n);
   PipeBarrier<PIPE_V>();
   Mul(b[1], b[6], b[7], n);
   PipeBarrier<PIPE_V>();
   Add(b[1], b[1], b[3], n);
   Mul(b[0], b[11], b[7], n);
   PipeBarrier<PIPE_V>();
   Mul(b[1], b[1], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(zoY[at], b[1], n);
   Add(b[0], b[0], b[3], n);
   PipeBarrier<PIPE_V>();
   Add(b[14], b[14], b[0], n);
   PipeBarrier<PIPE_V>();
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }

  // === AXIS 2: Pure interior X via DataCopyPad on idle MTE2 (offloads saturated PIPE_V!) ===
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  DataCopy(b[0], matGM[local], n);
  DataCopy(b[1], prevGM[at], n);
  {
   DataCopyExtParams ep{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{false, 0, 0, 0};
   DataCopyPad(b[2], uGM[at + 1], ep, pad);
   DataCopyPad(b[3], uGM[at - 1], ep, pad);
   DataCopyPad(b[4], uGM[at + 2], ep, pad);
   DataCopyPad(b[5], uGM[at - 2], ep, pad);
  }
  Muls(b[6], uWin[2 * pitch], aw_scalar_c2(2, 0) * invx2, n);
  Muls(b[7], uWin[2 * pitch], 2.f, n);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Add(b[2], b[2], b[3], n);
  Add(b[4], b[4], b[5], n);
  PipeBarrier<PIPE_V>();
  Muls(b[2], b[2], aw_scalar_c2(2, 1) * invx2, n);
  Muls(b[4], b[4], aw_scalar_c2(2, 2) * invx2, n);
  PipeBarrier<PIPE_V>();
  Add(b[2], b[2], b[4], n);
  PipeBarrier<PIPE_V>();
  Add(b[6], b[6], b[2], n);
  PipeBarrier<PIPE_V>();
  Add(b[14], b[14], b[6], n);
  PipeBarrier<PIPE_V>();
  Mul(b[0], b[0], b[14], n);
  PipeBarrier<PIPE_V>();
  Add(b[0], b[0], b[7], n);
  PipeBarrier<PIPE_V>();
  Sub(b[0], b[0], b[1], n);
  PipeBarrier<PIPE_V>();
  if (inFlight[ping]) {
   if (ping == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
   else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
   inFlight[ping] = false;
  }
  Mul(outSlot[ping], b[0], b[13], n);
  if (ping == 0) {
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
  inFlight[ping] = true;
  if (history) {
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   DataCopy(b[0], matGM[plane + local], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Mul(b[0], b[0], b[14], n);
   PipeBarrier<PIPE_V>();
   Mul(b[6], b[0], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(histGM[at], b[6], n);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
 }
 if (inFlight[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
 if (inFlight[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
}

// Helper: fill per-row scalar profile values from a stack array into a UB slot.
__aicore__ inline void aw_zy_fill_from_arr(LocalTensor<float>& dst, const float* arr, int rows, int pitch) {
 for (int r = 0; r < rows; ++r) {
  Duplicate(dst[r * pitch], arr[r], pitch);
 }
}

// Dedicated 4th-order (radius == 2) adjoint Z/Y-PML shell kernel with 2048-float tiles (179.5 KB UB).
// Cuts 128^3 adjoint Z/Y-PML tasks from 756 -> 408 (zero 2-row remainder tasks!), uses UB wWin/pYWin/zYWin
// sliding windows, 8-read z-PML bursts, and Gather pure-interior X overlapped with prev read.
extern "C" __global__ __aicore__ void aw_scalar3_adj_zy_pml(
 GM_ADDR lambdaNext, GM_ADDR lambdaNext2, GM_ADDR psiZ, GM_ADDR psiY, GM_ADDR zetaZ, GM_ADDR zetaY,
 GM_ADDR lambdaCurrent, GM_ADDR psiZNew, GM_ADDR psiYNew, GM_ADDR zetaZNew, GM_ADDR zetaYNew,
 GM_ADDR material, GM_ADDR profilesAddr, GM_ADDR history, GM_ADDR gradient,
 int64_t count, int64_t plane, int nz, int ny, int pitch, int lz, int ly,
 int bwdLoZ, int bwdHiZ, int bwdLoY, int bwdHiY,
 int offAy, int offAx, float invz, float invy, float invx, float scale) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeZ = lz - 4;
 if (activeZ <= 0 || ly - 4 <= 0) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, wWinBuf, pYWinBuf, zYWinBuf, lam0Buf, profBuf, outBuf;
 pipe.InitBuffer(workBuf, 15 * AW_ZY_TILE * sizeof(float));
 pipe.InitBuffer(wWinBuf, AW_ZY_WIN * sizeof(float));
 pipe.InitBuffer(pYWinBuf, AW_ZY_WIN * sizeof(float));
 pipe.InitBuffer(zYWinBuf, AW_ZY_WIN * sizeof(float));
 pipe.InitBuffer(lam0Buf, AW_ZY_TILE * sizeof(float));
 pipe.InitBuffer(profBuf, AW_ZY_PROF * sizeof(float));
 pipe.InitBuffer(outBuf, 2 * AW_ZY_TILE * sizeof(float));
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> b[15];
 for (int i = 0; i < 15; ++i) b[i] = wBase[i * AW_ZY_TILE];
 LocalTensor<float> wWin = wWinBuf.Get<float>();
 LocalTensor<float> pYWin = pYWinBuf.Get<float>();
 LocalTensor<float> zYWin = zYWinBuf.Get<float>();
 LocalTensor<float> lam0 = lam0Buf.Get<float>();
 LocalTensor<float> profUB = profBuf.Get<float>();
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[AW_ZY_TILE]};

 GlobalTensor<float> lamGM, prevGM, outGM, matGM, profGM, histGM, gradGM;
 GlobalTensor<float> pZ, zZ, poZ, zoZ, pY, zY, poY, zoY;
 lamGM.SetGlobalBuffer((__gm__ float*)lambdaNext);
 prevGM.SetGlobalBuffer((__gm__ float*)lambdaNext2);
 outGM.SetGlobalBuffer((__gm__ float*)lambdaCurrent);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 profGM.SetGlobalBuffer((__gm__ float*)profilesAddr);
 if (history) {
  histGM.SetGlobalBuffer((__gm__ float*)history);
  gradGM.SetGlobalBuffer((__gm__ float*)gradient);
 }
 pZ.SetGlobalBuffer((__gm__ float*)psiZ); zZ.SetGlobalBuffer((__gm__ float*)zetaZ);
 poZ.SetGlobalBuffer((__gm__ float*)psiZNew); zoZ.SetGlobalBuffer((__gm__ float*)zetaZNew);
 pY.SetGlobalBuffer((__gm__ float*)psiY); zY.SetGlobalBuffer((__gm__ float*)zetaY);
 poY.SetGlobalBuffer((__gm__ float*)psiYNew); zoY.SetGlobalBuffer((__gm__ float*)zetaYNew);

 int maxRowsTile = AW_ZY_TILE / pitch;
 int maxRowsWin = (AW_ZY_WIN / pitch) - 4;
 int maxRows = maxRowsTile < maxRowsWin ? maxRowsTile : maxRowsWin;
 if (maxRows > 24) maxRows = 24;
 if (maxRows < 1) return;

 int64_t shots = count / plane;
 int lowYCount = bwdLoY > 2 ? (bwdLoY - 2) : 0;
 int nLowY = lowYCount > 0 ? ((lowYCount + maxRows - 1) / maxRows) : 0;
 int midY = bwdHiY > bwdLoY ? (bwdHiY - bwdLoY) : 0;
 int nMidY = midY > 0 ? ((midY + maxRows - 1) / maxRows) : 0;
 int yEnd = ly - 2;
 int highYCount = yEnd > bwdHiY ? (yEnd - bwdHiY) : 0;
 int nHighY = highYCount > 0 ? ((highYCount + maxRows - 1) / maxRows) : 0;
 int yChunks = nLowY + nMidY + nHighY;
 int pmlZLow = bwdLoZ > 2 ? (bwdLoZ - 2) : 0;
 int intZ = bwdHiZ > bwdLoZ ? (bwdHiZ - bwdLoZ) : 0;
 int zEnd = lz - 2;
 int pmlZHigh = zEnd > bwdHiZ ? (zEnd - bwdHiZ) : 0;
 int pmlZCount = pmlZLow + pmlZHigh;
 int pmlYChunks = nLowY + nHighY;
 int64_t pmlZTasks = int64_t(pmlZCount) * yChunks;
 int64_t tasksPerShot = pmlZTasks + int64_t(intZ) * pmlYChunks;
 int64_t totalTasks = shots * tasksPerShot;
 if (totalTasks <= 0) return;

 int padX = pitch + 16;
 int offPhysX = offAx + 3 * padX;
 int stepZ = ny * pitch;

 bool profCached = (offAx <= AW_ZY_PROF);
 if (profCached) {
  DataCopy(profUB, profGM, (offAx + 7) & ~7);
 }
 {
  int64_t pos = offPhysX;
  if ((pos & 7) == 0) {
   DataCopy(b[13], profGM[pos], pitch);
  } else {
   DataCopyExtParams ep{1, static_cast<uint32_t>(pitch * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{false, 0, 0, 0};
   DataCopyPad(b[13], profGM[pos], ep, pad);
  }
 }
 SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
 WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
 for (int filled = 1; filled < maxRows; filled *= 2) {
  int chunk = (maxRows - filled < filled ? maxRows - filled : filled) * pitch;
  Muls(b[13][filled * pitch], b[13][0], 1.f, chunk);
  PipeBarrier<PIPE_V>();
 }
 PipeBarrier<PIPE_ALL>();

 float invz2 = invz * invz;
 float invy2 = invy * invy;
 float invx2 = invx * invx;

 bool inFlight[2] = {false, false};
 int cachedY = -1, cachedRows = -1;
 float ayR[24], byR[28], dbyR[28];
 int iter = 0;
 for (int64_t task = int64_t(GetBlockIdx()); task < totalTasks; task += int64_t(GetBlockNum()), ++iter) {
  int ping = iter & 1;
  int64_t shot = task / tasksPerShot;
  int64_t sTask = task % tasksPerShot;
  int z, yChunk;
  if (sTask < pmlZTasks) {
   int zIdx = static_cast<int>(sTask % pmlZCount);
   yChunk = static_cast<int>(sTask / pmlZCount);
   z = zIdx < pmlZLow ? (2 + zIdx) : (bwdHiZ + (zIdx - pmlZLow));
  } else {
   int64_t rem = sTask - pmlZTasks;
   int py = static_cast<int>(rem / intZ);
   yChunk = py < nLowY ? py : (nLowY + nMidY + (py - nLowY));
   z = bwdLoZ + static_cast<int>(rem % intZ);
  }

  int y, rows;
  bool isPmlY;
  if (yChunk < nLowY) {
   y = 2 + yChunk * maxRows;
   rows = bwdLoY - y < maxRows ? (bwdLoY - y) : maxRows;
   isPmlY = true;
  } else if (yChunk < nLowY + nMidY) {
   int m = yChunk - nLowY;
   y = bwdLoY + m * maxRows;
   rows = bwdHiY - y < maxRows ? (bwdHiY - y) : maxRows;
   isPmlY = false;
  } else {
   int hIdx = yChunk - nLowY - nMidY;
   y = bwdHiY + hIdx * maxRows;
   rows = yEnd - y < maxRows ? (yEnd - y) : maxRows;
   isPmlY = true;
  }
  int n = rows * pitch;
  int winN = (rows + 4) * pitch;
  bool isPmlZ = (z < bwdLoZ || z >= bwdHiZ);
  int64_t local = (int64_t(z) * ny + y) * pitch;
  int64_t at = shot * plane + local;

  // Load lamWin into pYWin, matWin into wWin -> wWin = lamWin * matWin, save lam0 & 2*lam0!
  DataCopy(pYWin, lamGM[at - 2 * pitch], winN);
  DataCopy(wWin, matGM[local - 2 * pitch], winN);
  if (!isPmlZ) {
   // Overlap z+/-1,2 interior reads in the SAME burst!
   DataCopy(b[0], lamGM[at + stepZ], n);
   DataCopy(b[1], matGM[local + stepZ], n);
   DataCopy(b[2], lamGM[at - stepZ], n);
   DataCopy(b[3], matGM[local - stepZ], n);
   DataCopy(b[4], lamGM[at + 2 * stepZ], n);
   DataCopy(b[5], matGM[local + 2 * stepZ], n);
   DataCopy(b[6], lamGM[at - 2 * stepZ], n);
   DataCopy(b[7], matGM[local - 2 * stepZ], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Muls(lam0, pYWin[2 * pitch], 1.f, n);
   Muls(b[14], pYWin[2 * pitch], 2.f, n);
   Mul(wWin, pYWin, wWin, winN);
   Mul(b[0], b[0], b[1], n);
   Mul(b[2], b[2], b[3], n);
   Mul(b[4], b[4], b[5], n);
   Mul(b[6], b[6], b[7], n);
   PipeBarrier<PIPE_V>();
   if (isPmlY) {
    // pYWin is now FREE -> load pYWin & zYWin overlapped with z-interior math!
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(pYWin, pY[at - 2 * pitch], winN);
    DataCopy(zYWin, zY[at - 2 * pitch], winN);
   }
   Add(b[0], b[0], b[2], n);
   Add(b[4], b[4], b[6], n);
   Muls(b[1], wWin[2 * pitch], aw_scalar_c2(2, 0) * invz2, n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c2(2, 1) * invz2, n);
   Muls(b[4], b[4], aw_scalar_c2(2, 2) * invz2, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[4], n);
   PipeBarrier<PIPE_V>();
   Add(b[1], b[1], b[0], n);
   PipeBarrier<PIPE_V>();
   Add(b[14], b[14], b[1], n);
   PipeBarrier<PIPE_V>();
  } else {
   DataCopy(b[11], pZ[at], n);
   DataCopy(b[12], zZ[at], n);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Muls(lam0, pYWin[2 * pitch], 1.f, n);
   Muls(b[14], pYWin[2 * pitch], 2.f, n);
   Mul(wWin, pYWin, wWin, winN);
   float b0 = profCached ? profUB.GetValue(nz + z) : profGM.GetValue(nz + z);
   float bp10 = b0 + 1.f;
   PipeBarrier<PIPE_V>();
   Muls(b[0], wWin[2 * pitch], bp10, n);
   Muls(b[1], b[12], b0, n);
   Duplicate(b[8], 0.f, n);
   Duplicate(b[10], 0.f, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[1], n);
   PipeBarrier<PIPE_V>();
   Muls(b[9], b[0], bp10 * aw_scalar_c2(2, 0), n);
   PipeBarrier<PIPE_V>();
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

   for (int k = 1; k <= 2; ++k) {
    int jp = z + k;
    int jm = z - k;
    float bp = (jp < lz) ? (profCached ? profUB.GetValue(nz + jp) : profGM.GetValue(nz + jp)) : 0.f;
    float dbp = (jp < lz) ? (profCached ? profUB.GetValue(2 * nz + jp) : profGM.GetValue(2 * nz + jp)) : 0.f;
    float bp1p = bp + 1.f;
    float bm = (jm >= 0) ? (profCached ? profUB.GetValue(nz + jm) : profGM.GetValue(nz + jm)) : 0.f;
    float dbm = (jm >= 0) ? (profCached ? profUB.GetValue(2 * nz + jm) : profGM.GetValue(2 * nz + jm)) : 0.f;
    float bp1m = bm + 1.f;
    DataCopy(b[0], lamGM[at + k * stepZ], n);
    DataCopy(b[1], matGM[local + k * stepZ], n);
    DataCopy(b[2], pZ[at + k * stepZ], n);
    DataCopy(b[3], zZ[at + k * stepZ], n);
    DataCopy(b[4], lamGM[at - k * stepZ], n);
    DataCopy(b[5], matGM[local - k * stepZ], n);
    DataCopy(b[6], pZ[at - k * stepZ], n);
    DataCopy(b[7], zZ[at - k * stepZ], n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(b[0], b[0], b[1], n);
    Mul(b[4], b[4], b[5], n);
    Muls(b[3], b[3], bp, n);
    Muls(b[7], b[7], bm, n);
    PipeBarrier<PIPE_V>();
    Muls(b[0], b[0], bp1p, n);
    Muls(b[4], b[4], bp1m, n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[0], b[3], n);
    Add(b[4], b[4], b[7], n);
    PipeBarrier<PIPE_V>();
    Muls(b[1], b[0], bp1p, n);
    Muls(b[5], b[4], bp1m, n);
    Muls(b[3], b[0], dbp, n);
    Muls(b[7], b[4], dbm, n);
    Muls(b[2], b[2], bp, n);
    Muls(b[6], b[6], bm, n);
    PipeBarrier<PIPE_V>();
    Add(b[2], b[2], b[3], n);
    Add(b[6], b[6], b[7], n);
    Add(b[1], b[1], b[5], n);
    Sub(b[0], b[0], b[4], n);
    PipeBarrier<PIPE_V>();
    Sub(b[2], b[2], b[6], n);
    PipeBarrier<PIPE_V>();
    Muls(b[2], b[2], aw_scalar_c1(2, k), n);
    Muls(b[1], b[1], aw_scalar_c2(2, k), n);
    Muls(b[0], b[0], aw_scalar_c1(2, k), n);
    PipeBarrier<PIPE_V>();
    Add(b[8], b[8], b[2], n);
    Add(b[9], b[9], b[1], n);
    Add(b[10], b[10], b[0], n);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   }
   if (isPmlY) {
    DataCopy(pYWin, pY[at - 2 * pitch], winN);
    DataCopy(zYWin, zY[at - 2 * pitch], winN);
   }
   float a0 = profCached ? profUB.GetValue(z) : profGM.GetValue(z);
   Muls(b[8], b[8], invz, n);
   Muls(b[9], b[9], invz2, n);
   Muls(b[10], b[10], invz, n);
   PipeBarrier<PIPE_V>();
   Sub(b[9], b[9], b[8], n);
   Sub(b[0], b[11], b[10], n);
   Add(b[1], wWin[2 * pitch], b[12], n);
   PipeBarrier<PIPE_V>();
   Add(b[14], b[14], b[9], n);
   Muls(b[0], b[0], a0, n);
   Muls(b[1], b[1], a0, n);
   PipeBarrier<PIPE_V>();
   Mul(b[2], b[0], b[13], n);
   Mul(b[3], b[1], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(poZ[at], b[2], n);
   DataCopy(zoZ[at], b[3], n);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }

  // === AXIS 1: Y ===
  if (!isPmlY) {
   Add(b[0], wWin[3 * pitch], wWin[pitch], n);
   Add(b[1], wWin[4 * pitch], wWin[0], n);
   Muls(b[2], wWin[2 * pitch], aw_scalar_c2(2, 0) * invy2, n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c2(2, 1) * invy2, n);
   Muls(b[1], b[1], aw_scalar_c2(2, 2) * invy2, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[1], n);
   PipeBarrier<PIPE_V>();
   Add(b[2], b[2], b[0], n);
   PipeBarrier<PIPE_V>();
   Add(b[14], b[14], b[2], n);
   PipeBarrier<PIPE_V>();
  } else {
   // pYWin & zYWin are already in-flight from Z-axis! Fill stack arrays while waiting!
   // Alias 7 contiguous AW_ZY_WIN (2816-float) windows inside wBase[0..19712] (zero extra UB!).
   LocalTensor<float> byWin = wBase[0];
   LocalTensor<float> dbyWin = wBase[AW_ZY_WIN];
   LocalTensor<float> bp1Win = wBase[2 * AW_ZY_WIN];
   LocalTensor<float> sWin = wBase[3 * AW_ZY_WIN];
   LocalTensor<float> t1Win = wBase[4 * AW_ZY_WIN];
   LocalTensor<float> t2Win = wBase[5 * AW_ZY_WIN];
   LocalTensor<float> tmpWin = wBase[6 * AW_ZY_WIN];

   if (y != cachedY || rows != cachedRows) {
    for (int i = 0; i < rows + 4; ++i) {
     int j = y - 2 + i;
     byR[i] = (j >= 0 && j < ly) ? (profCached ? profUB.GetValue(offAy + ny + j) : profGM.GetValue(offAy + ny + j)) : 0.f;
     dbyR[i] = (j >= 0 && j < ly) ? (profCached ? profUB.GetValue(offAy + 2 * ny + j) : profGM.GetValue(offAy + 2 * ny + j)) : 0.f;
    }
    for (int r = 0; r < rows; ++r) {
     int j = y + r;
     ayR[r] = (j >= 0 && j < ly) ? (profCached ? profUB.GetValue(offAy + j) : profGM.GetValue(offAy + j)) : 0.f;
    }
    cachedY = y;
    cachedRows = rows;
   }
   aw_zy_fill_from_arr(byWin, byR, rows + 4, pitch);
   aw_zy_fill_from_arr(dbyWin, dbyR, rows + 4, pitch);
   PipeBarrier<PIPE_V>();
   Adds(bp1Win, byWin, 1.f, winN);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   PipeBarrier<PIPE_V>();

   // Precompute sWin, t1Win, t2Win ONCE over the (rows+4) window (eliminates 5x redundant Mul/Add + 9x Duplicate loops!).
   Mul(sWin, bp1Win, wWin, winN);
   Mul(tmpWin, byWin, zYWin, winN);
   PipeBarrier<PIPE_V>();
   Add(sWin, sWin, tmpWin, winN);
   PipeBarrier<PIPE_V>();
   Mul(t1Win, bp1Win, sWin, winN);
   Mul(t2Win, dbyWin, sWin, winN);
   Mul(tmpWin, byWin, pYWin, winN);
   PipeBarrier<PIPE_V>();
   Add(t2Win, t2Win, tmpWin, winN);
   PipeBarrier<PIPE_V>();

   // Stencil over sWin/t1Win/t2Win using b[10..12] (which are above 7*AW_ZY_WIN = 19712 < 10*2048 = 20480!) + dead byWin/dbyWin/bp1Win.
   Sub(b[10], sWin[3 * pitch], sWin[1 * pitch], n);
   Sub(b[11], sWin[4 * pitch], sWin[0], n);
   Sub(b[12], t2Win[3 * pitch], t2Win[1 * pitch], n);
   Sub(byWin, t2Win[4 * pitch], t2Win[0], n);
   Add(dbyWin, t1Win[3 * pitch], t1Win[1 * pitch], n);
   Add(bp1Win, t1Win[4 * pitch], t1Win[0], n);
   Muls(tmpWin, t1Win[2 * pitch], aw_scalar_c2(2, 0), n);
   PipeBarrier<PIPE_V>();
   Muls(b[10], b[10], aw_scalar_c1(2, 1), n);
   Muls(b[11], b[11], aw_scalar_c1(2, 2), n);
   Muls(b[12], b[12], aw_scalar_c1(2, 1), n);
   Muls(byWin, byWin, aw_scalar_c1(2, 2), n);
   Muls(dbyWin, dbyWin, aw_scalar_c2(2, 1), n);
   Muls(bp1Win, bp1Win, aw_scalar_c2(2, 2), n);
   PipeBarrier<PIPE_V>();
   Add(b[10], b[10], b[11], n);
   Add(b[12], b[12], byWin, n);
   Add(dbyWin, dbyWin, bp1Win, n);
   PipeBarrier<PIPE_V>();
   Add(b[9], dbyWin, tmpWin, n);
   PipeBarrier<PIPE_V>();
   aw_zy_fill_from_arr(b[2], ayR, rows, pitch);
   Muls(b[8], b[12], invy, n);
   Muls(b[9], b[9], invy2, n);
   Muls(b[10], b[10], invy, n);
   PipeBarrier<PIPE_V>();
   Sub(b[9], b[9], b[8], n);
   Sub(b[0], pYWin[2 * pitch], b[10], n);
   Add(b[1], wWin[2 * pitch], zYWin[2 * pitch], n);
   PipeBarrier<PIPE_V>();
   Add(b[14], b[14], b[9], n);
   Mul(b[0], b[0], b[2], n);
   Mul(b[1], b[1], b[2], n);
   PipeBarrier<PIPE_V>();
   Mul(b[3], b[0], b[13], n);
   Mul(b[4], b[1], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(poY[at], b[3], n);
   DataCopy(zoY[at], b[4], n);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }

  // === AXIS 2: Pure interior X via DataCopyPad on idle MTE2 (overlapped with histGM/gradGM!) ===
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  DataCopy(b[0], prevGM[at], n);
  if (history) {
   DataCopy(b[10], histGM[at], n);
   DataCopy(b[11], gradGM[at], n);
  }
  {
   DataCopyExtParams ep{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{false, 0, 0, 0};
   DataCopyPad(b[1], lamGM[at + 1], ep, pad);
   DataCopyPad(b[2], matGM[local + 1], ep, pad);
   DataCopyPad(b[3], lamGM[at - 1], ep, pad);
   DataCopyPad(b[4], matGM[local - 1], ep, pad);
   DataCopyPad(b[5], lamGM[at + 2], ep, pad);
   DataCopyPad(b[6], matGM[local + 2], ep, pad);
   DataCopyPad(b[7], lamGM[at - 2], ep, pad);
   DataCopyPad(b[8], matGM[local - 2], ep, pad);
  }
  Muls(b[9], wWin[2 * pitch], aw_scalar_c2(2, 0) * invx2, n);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Mul(b[1], b[1], b[2], n);
  Mul(b[3], b[3], b[4], n);
  Mul(b[5], b[5], b[6], n);
  Mul(b[7], b[7], b[8], n);
  PipeBarrier<PIPE_V>();
  Add(b[1], b[1], b[3], n);
  Add(b[5], b[5], b[7], n);
  PipeBarrier<PIPE_V>();
  Muls(b[1], b[1], aw_scalar_c2(2, 1) * invx2, n);
  Muls(b[5], b[5], aw_scalar_c2(2, 2) * invx2, n);
  PipeBarrier<PIPE_V>();
  Add(b[1], b[1], b[5], n);
  PipeBarrier<PIPE_V>();
  Add(b[9], b[9], b[1], n);
  PipeBarrier<PIPE_V>();
  Add(b[14], b[14], b[9], n);
  PipeBarrier<PIPE_V>();
  Sub(b[14], b[14], b[0], n);
  PipeBarrier<PIPE_V>();
  if (inFlight[ping]) {
   if (ping == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
   else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
   inFlight[ping] = false;
  }
  Mul(outSlot[ping], b[14], b[13], n);
  if (ping == 0) {
   SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
   DataCopy(outGM[at], outSlot[0], n);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
  } else {
   SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
   DataCopy(outGM[at], outSlot[1], n);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
  }
  inFlight[ping] = true;
  if (history) {
   Mul(b[0], lam0, b[10], n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], scale, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[11], n);
   PipeBarrier<PIPE_V>();
   Mul(b[2], b[0], b[13], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(gradGM[at], b[2], n);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
 }
 if (inFlight[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
 if (inFlight[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
}

constexpr int AW_FSTRIP_TILE = 1536;
constexpr int AW_FSTRIP_WIN = 2816;

__aicore__ inline void aw_fstrip_load_row0(LocalTensor<float>& dst, GlobalTensor<float>& profGM,
 int off, int x0, int w, int shift = 0) {
 int64_t pos = int64_t(off) + x0 + shift;
 if ((pos & 7) == 0) {
  DataCopy(dst, profGM[pos], w);
 } else {
  DataCopyExtParams ep{1, static_cast<uint32_t>(w * sizeof(float)), 0, 0, 0};
  DataCopyPadExtParams<float> pad{false, 0, 0, 0};
  DataCopyPad(dst, profGM[pos], ep, pad);
 }
}

__aicore__ inline void aw_fstrip_tile_ub(LocalTensor<float>& buf, int w, int rows) {
 for (int filled = 1; filled < rows; filled *= 2) {
  int chunk = (rows - filled < filled ? rows - filled : filled) * w;
  Muls(buf[filled * w], buf[0], 1.f, chunk);
  PipeBarrier<PIPE_V>();
 }
}

// Dedicated 4th-order (radius == 2) additive forward X-PML strip kernel with full MTE2/V/MTE3 double-buffering (182 KB UB).
// Overlaps next task's uWin/pXWin/zX/mat MTE2 prefetch with current task's PIPE_V and previous task's MTE3!
extern "C" __global__ __aicore__ void aw_scalar3_fwd_x_pml_strips_fast(
 GM_ADDR current, GM_ADDR psiX, GM_ADDR zetaX,
 GM_ADDR next, GM_ADDR psiXNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr, GM_ADDR history,
 int64_t count, int64_t plane, int ny, int pitch,
 int loZ, int hiZ, int loY, int hiY, int xLeftEnd, int xRightStart,
 int offAx, float invx) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeZ = hiZ - loZ;
 int activeY = hiY - loY;
 int nLeft = xLeftEnd;
 int nRight = pitch - xRightStart;
 if (activeZ <= 0 || activeY <= 0 || (nLeft <= 0 && nRight <= 0)) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, uWinBuf, pXWinBuf, zXBuf, matBuf, idxBuf, outBuf;
 pipe.InitBuffer(workBuf, 16 * AW_FSTRIP_TILE * sizeof(float));
 pipe.InitBuffer(uWinBuf, 2 * AW_FSTRIP_WIN * sizeof(float));
 pipe.InitBuffer(pXWinBuf, 2 * AW_FSTRIP_WIN * sizeof(float));
 pipe.InitBuffer(zXBuf, 2 * AW_FSTRIP_TILE * sizeof(float));
 pipe.InitBuffer(matBuf, 2 * AW_FSTRIP_TILE * sizeof(float));
 pipe.InitBuffer(idxBuf, AW_FSTRIP_TILE * sizeof(uint32_t));
 pipe.InitBuffer(outBuf, 2 * AW_FSTRIP_TILE * sizeof(float));
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> b[16];
 for (int i = 0; i < 16; ++i) b[i] = wBase[i * AW_FSTRIP_TILE];
 auto uBase = uWinBuf.Get<float>();
 LocalTensor<float> uWin[2] = {uBase[0], uBase[AW_FSTRIP_WIN]};
 auto pBase = pXWinBuf.Get<float>();
 LocalTensor<float> pXWin[2] = {pBase[0], pBase[AW_FSTRIP_WIN]};
 auto zBase = zXBuf.Get<float>();
 LocalTensor<float> zXSlot[2] = {zBase[0], zBase[AW_FSTRIP_TILE]};
 auto mBase = matBuf.Get<float>();
 LocalTensor<float> matSlot[2] = {mBase[0], mBase[AW_FSTRIP_TILE]};
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[AW_FSTRIP_TILE]};
 LocalTensor<uint32_t> gatherIdx = idxBuf.Get<uint32_t>();

 GlobalTensor<float> uGM, nextGM, matGM, profGM, histGM, pX, zX, poX, zoX;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 nextGM.SetGlobalBuffer((__gm__ float*)next);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 profGM.SetGlobalBuffer((__gm__ float*)profilesAddr);
 if (history) histGM.SetGlobalBuffer((__gm__ float*)history);
 pX.SetGlobalBuffer((__gm__ float*)psiX); zX.SetGlobalBuffer((__gm__ float*)zetaX);
 poX.SetGlobalBuffer((__gm__ float*)psiXNew); zoX.SetGlobalBuffer((__gm__ float*)zetaXNew);

 int64_t shots = count / plane;
 int padX = pitch + 16;
 int offAxData = offAx + 8;
 int offBxData = offAx + padX + 8;
 int offDbxData = offAx + 2 * padX + 8;
 int offPhysX = offAx + 3 * padX;
 int offFwdX = offPhysX + pitch;
 float invx2 = invx * invx;

 for (int side = 0; side < 2; ++side) {
  int x0 = side == 0 ? 0 : xRightStart;
  int w = side == 0 ? nLeft : nRight;
  if (w <= 0) continue;
  int wPad = w + 16;
  int maxRows = AW_FSTRIP_TILE / w;
  int maxRowsWin = AW_FSTRIP_WIN / wPad;
  if (maxRows > maxRowsWin) maxRows = maxRowsWin;
  if (maxRows > activeY) maxRows = activeY;
  if (maxRows > 4095) maxRows = 4095;
  int yChunks = (activeY + maxRows - 1) / maxRows;
  int chunkRows = (activeY + yChunks - 1) / yChunks;
  int64_t totalTasks = shots * activeZ * yChunks;

  // Profile tiles occupy b[7..15]:
  // b[7]=ax, b[8]=bx, b[9]=dbx, b[10]=fwdX, b[11]=physX, b[12]=ax+1, b[13]=ax-1, b[14]=ax+2, b[15]=ax-2
  aw_fstrip_load_row0(b[7], profGM, offAxData, x0, w);
  aw_fstrip_load_row0(b[8], profGM, offBxData, x0, w);
  aw_fstrip_load_row0(b[9], profGM, offDbxData, x0, w);
  aw_fstrip_load_row0(b[10], profGM, offFwdX, x0, w);
  aw_fstrip_load_row0(b[11], profGM, offPhysX, x0, w);
  aw_fstrip_load_row0(b[12], profGM, offAxData, x0, w, 1);
  aw_fstrip_load_row0(b[13], profGM, offAxData, x0, w, -1);
  aw_fstrip_load_row0(b[14], profGM, offAxData, x0, w, 2);
  aw_fstrip_load_row0(b[15], profGM, offAxData, x0, w, -2);
  aw_init_strip_gather_idx(gatherIdx, chunkRows, w, wPad);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (chunkRows > 1) {
   for (int s = 7; s <= 15; ++s) aw_fstrip_tile_ub(b[s], w, chunkRows);
  }

  uint16_t blkLen = static_cast<uint16_t>(w / 8);
  uint16_t gmStride = static_cast<uint16_t>((pitch - w) / 8);
  uint16_t blkLenPad = static_cast<uint16_t>(wPad / 8);
  uint16_t gmStridePad = static_cast<uint16_t>((pitch - wPad) / 8);

  int64_t blkIdx = int64_t(GetBlockIdx());
  int64_t blkNum = int64_t(GetBlockNum());
  if (blkIdx >= totalTasks) continue;

  // Prefetch first task into slot 0.
  {
   int yChunk0 = static_cast<int>(blkIdx % yChunks);
   int64_t tmp0 = blkIdx / yChunks;
   int z0 = loZ + static_cast<int>(tmp0 % activeZ);
   int64_t shot0 = tmp0 / activeZ;
   int y0 = loY + yChunk0 * chunkRows;
   int rows0 = hiY - y0 < chunkRows ? (hiY - y0) : chunkRows;
   int64_t local0 = (int64_t(z0) * ny + y0) * pitch + x0;
   int64_t at0 = shot0 * plane + local0;
   DataCopyParams dpP0(static_cast<uint16_t>(rows0), blkLenPad, gmStridePad, 0);
   DataCopyParams dpR0(static_cast<uint16_t>(rows0), blkLen, gmStride, 0);
   DataCopy(uWin[0], uGM[at0 - 8], dpP0);
   DataCopy(pXWin[0], pX[at0 - 8], dpP0);
   DataCopy(zXSlot[0], zX[at0], dpR0);
   DataCopy(matSlot[0], matGM[local0], dpR0);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
  }

  bool inFlight[2] = {false, false};
  bool inSlotUsed[2] = {false, false};
  int iter = 0;
  for (int64_t task = blkIdx; task < totalTasks; task += blkNum, ++iter) {
   int cur = iter & 1;
   int nxt = cur ^ 1;
   int yChunk = static_cast<int>(task % yChunks);
   int64_t tmp = task / yChunks;
   int z = loZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;
   int y = loY + yChunk * chunkRows;
   int rows = hiY - y < chunkRows ? (hiY - y) : chunkRows;
   int n = rows * w;
   int64_t local = (int64_t(z) * ny + y) * pitch + x0;
   int64_t at = shot * plane + local;

   DataCopyParams dpR(static_cast<uint16_t>(rows), blkLen, gmStride, 0);
   DataCopyParams dpW(static_cast<uint16_t>(rows), blkLen, 0, gmStride);

   // Wait for current task's MTE2 inputs.
   if (cur == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
   else WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

   // Immediately kick off next task's MTE2 prefetch into slot nxt (100% overlapped with PIPE_V!).
   int64_t nextTask = task + blkNum;
   if (nextTask < totalTasks) {
    if (inSlotUsed[nxt]) {
     if (nxt == 0) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
     else WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
     inSlotUsed[nxt] = false;
    }
    int nyChunk = static_cast<int>(nextTask % yChunks);
    int64_t ntmp = nextTask / yChunks;
    int nzIdx = loZ + static_cast<int>(ntmp % activeZ);
    int64_t nshot = ntmp / activeZ;
    int nyPos = loY + nyChunk * chunkRows;
    int nrows = hiY - nyPos < chunkRows ? (hiY - nyPos) : chunkRows;
    int64_t nlocal = (int64_t(nzIdx) * ny + nyPos) * pitch + x0;
    int64_t nat = nshot * plane + nlocal;
    DataCopyParams dpPn(static_cast<uint16_t>(nrows), blkLenPad, gmStridePad, 0);
    DataCopyParams dpRn(static_cast<uint16_t>(nrows), blkLen, gmStride, 0);
    DataCopy(uWin[nxt], uGM[nat - 8], dpPn);
    DataCopy(pXWin[nxt], pX[nat - 8], dpPn);
    DataCopy(zXSlot[nxt], zX[nat], dpRn);
    DataCopy(matSlot[nxt], matGM[nlocal], dpRn);
    if (nxt == 0) SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    else SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
   }

   Gather(b[4], uWin[cur], gatherIdx, 8 * 4, n);
   Gather(b[0], uWin[cur], gatherIdx, 9 * 4, n);
   Gather(b[1], uWin[cur], gatherIdx, 7 * 4, n);
   Gather(b[2], uWin[cur], gatherIdx, 10 * 4, n);
   Gather(b[3], uWin[cur], gatherIdx, 6 * 4, n);
   PipeBarrier<PIPE_V>();
   Sub(b[5], b[0], b[1], n);
   Add(b[0], b[0], b[1], n);
   Sub(b[6], b[2], b[3], n);
   Add(b[2], b[2], b[3], n);
   Muls(b[4], b[4], aw_scalar_c2(2, 0), n);
   PipeBarrier<PIPE_V>();
   Muls(b[5], b[5], aw_scalar_c1(2, 1), n);
   Muls(b[0], b[0], aw_scalar_c2(2, 1), n);
   Muls(b[6], b[6], aw_scalar_c1(2, 2), n);
   Muls(b[2], b[2], aw_scalar_c2(2, 2), n);
   PipeBarrier<PIPE_V>();
   Add(b[5], b[5], b[6], n);
   Add(b[4], b[4], b[0], n);
   PipeBarrier<PIPE_V>();
   Add(b[4], b[4], b[2], n);
   Muls(b[5], b[5], invx, n);
   Gather(b[0], pXWin[cur], gatherIdx, 9 * 4, n);
   Gather(b[1], pXWin[cur], gatherIdx, 7 * 4, n);
   Gather(b[2], pXWin[cur], gatherIdx, 10 * 4, n);
   Gather(b[3], pXWin[cur], gatherIdx, 6 * 4, n);
   PipeBarrier<PIPE_V>();
   Muls(b[4], b[4], invx2, n);
   Mul(b[0], b[0], b[12], n);
   Mul(b[1], b[1], b[13], n);
   Mul(b[2], b[2], b[14], n);
   Mul(b[3], b[3], b[15], n);
   PipeBarrier<PIPE_V>();
   Sub(b[6], b[0], b[1], n);
   Sub(b[2], b[2], b[3], n);
   PipeBarrier<PIPE_V>();
   Muls(b[6], b[6], aw_scalar_c1(2, 1) * invx, n);
   Muls(b[2], b[2], aw_scalar_c1(2, 2) * invx, n);
   Gather(b[0], pXWin[cur], gatherIdx, 8 * 4, n);
   Adds(b[1], b[8], 1.f, n);
   PipeBarrier<PIPE_V>();
   Add(b[6], b[6], b[2], n);
   Mul(b[2], b[1], b[4], n);
   Mul(b[3], b[9], b[5], n);
   Mul(b[0], b[7], b[0], n);
   Mul(b[5], b[8], b[5], n);
   PipeBarrier<PIPE_V>();
   Add(b[2], b[2], b[3], n);
   Add(b[5], b[5], b[0], n);
   PipeBarrier<PIPE_V>();
   Add(b[2], b[2], b[6], n);
   Mul(b[3], b[5], b[10], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(poX[at], b[3], dpW);
   // Overlap next_old read into b[5] with poX/zoX MTE3 writes!
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   DataCopy(b[5], nextGM[at], dpR);
   Mul(b[0], b[7], zXSlot[cur], n);
   Mul(b[6], b[8], b[2], n);
   PipeBarrier<PIPE_V>();
   Add(b[6], b[6], b[0], n);
   Mul(b[2], b[1], b[2], n);
   PipeBarrier<PIPE_V>();
   Mul(b[6], b[6], b[10], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(zoX[at], b[6], dpW);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   Add(b[2], b[2], b[0], n);
   PipeBarrier<PIPE_V>();
   Sub(b[2], b[2], b[4], n);
   PipeBarrier<PIPE_V>();
   Mul(b[2], b[2], b[10], n);
   PipeBarrier<PIPE_V>();
   Mul(b[0], matSlot[cur], b[2], n);
   // All 4 input slots of `cur` (uWin/pXWin/zXSlot/matSlot) are now dead!
   if (cur == 0) SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
   else SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
   inSlotUsed[cur] = true;
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[5], b[0], n);
   PipeBarrier<PIPE_V>();
   if (inFlight[cur]) {
    if (cur == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    inFlight[cur] = false;
   }
   Mul(outSlot[cur], b[0], b[11], n);
   if (cur == 0) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(nextGM[at], outSlot[0], dpW);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
   } else {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(nextGM[at], outSlot[1], dpW);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
   }
   inFlight[cur] = true;
   // Only waits for poX/zoX (already finished!); nextGM stays 100% in flight into next task!
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   if (history) {
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(b[0], matGM[plane + local], dpR);
    DataCopy(b[5], histGM[at], dpR);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Mul(b[0], b[0], b[2], n);
    PipeBarrier<PIPE_V>();
    Add(b[0], b[5], b[0], n);
    PipeBarrier<PIPE_V>();
    Mul(b[3], b[0], b[11], n);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(histGM[at], b[3], dpW);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   }
  }
  if (inSlotUsed[0]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
  if (inSlotUsed[1]) WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
  if (inFlight[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
  if (inFlight[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
  if (side == 0) {
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
 }
}

// Dedicated 4th-order (radius == 2) additive adjoint X-PML strip kernel with 1792-float tiles (177 KB UB).
// Dedicated 4th-order (radius == 2) additive adjoint X-PML strip kernel (178 KB UB).
// Precomputes bxWin/dbxWin/bp1Win ONCE per side and sWin/t1Win/t2Win ONCE per task (eliminates 5x redundant
// Mul/Add + 9x per-task aw_fstrip_tile_ub calls), plus ping-pong async MTE3 for lambdaCurrent!
extern "C" __global__ __aicore__ void aw_scalar3_adj_x_pml_strips_fast(
 GM_ADDR lambdaNext, GM_ADDR psiX, GM_ADDR zetaX,
 GM_ADDR lambdaCurrent, GM_ADDR psiXNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr,
 int64_t count, int64_t plane, int ny, int pitch,
 int loZ, int hiZ, int loY, int hiY, int xLeftEnd, int xRightStart,
 int offAx, float invx) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 int activeZ = hiZ - loZ;
 int activeY = hiY - loY;
 int nLeft = xLeftEnd;
 int nRight = pitch - xRightStart;
 if (activeZ <= 0 || activeY <= 0 || (nLeft <= 0 && nRight <= 0)) return;

 constexpr int AW_ASTRIP_TILE = AW_FSTRIP_TILE;
 constexpr int AW_ASTRIP_WIN = AW_FSTRIP_WIN;
 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, winBuf, idxBuf, outBuf;
 pipe.InitBuffer(workBuf, 12 * AW_ASTRIP_TILE * sizeof(float));
 pipe.InitBuffer(winBuf, 8 * AW_ASTRIP_WIN * sizeof(float));
 pipe.InitBuffer(idxBuf, AW_ASTRIP_TILE * sizeof(uint32_t));
 pipe.InitBuffer(outBuf, 2 * AW_ASTRIP_TILE * sizeof(float));
 auto wBase = workBuf.Get<float>();
 LocalTensor<float> b[12];
 for (int i = 0; i < 12; ++i) b[i] = wBase[i * AW_ASTRIP_TILE];
 auto winBase = winBuf.Get<float>();
 LocalTensor<float> bxWin = winBase[0];
 LocalTensor<float> dbxWin = winBase[AW_ASTRIP_WIN];
 LocalTensor<float> bp1Win = winBase[2 * AW_ASTRIP_WIN];
 LocalTensor<float> wWin = winBase[3 * AW_ASTRIP_WIN];
 LocalTensor<float> pXWin = winBase[4 * AW_ASTRIP_WIN];
 LocalTensor<float> zXWin = winBase[5 * AW_ASTRIP_WIN];
 LocalTensor<float> sWin = winBase[6 * AW_ASTRIP_WIN];
 LocalTensor<float> t2Win = winBase[7 * AW_ASTRIP_WIN];
 LocalTensor<uint32_t> gatherIdx = idxBuf.Get<uint32_t>();
 auto oBase = outBuf.Get<float>();
 LocalTensor<float> outSlot[2] = {oBase[0], oBase[AW_ASTRIP_TILE]};

 GlobalTensor<float> lamGM, outGM, matGM, profGM, pX, zX, poX, zoX;
 lamGM.SetGlobalBuffer((__gm__ float*)lambdaNext);
 outGM.SetGlobalBuffer((__gm__ float*)lambdaCurrent);
 matGM.SetGlobalBuffer((__gm__ float*)material);
 profGM.SetGlobalBuffer((__gm__ float*)profilesAddr);
 pX.SetGlobalBuffer((__gm__ float*)psiX); zX.SetGlobalBuffer((__gm__ float*)zetaX);
 poX.SetGlobalBuffer((__gm__ float*)psiXNew); zoX.SetGlobalBuffer((__gm__ float*)zetaXNew);

 int64_t shots = count / plane;
 int padX = pitch + 16;
 int offAxData = offAx + 8;
 int offBxData = offAx + padX + 8;
 int offDbxData = offAx + 2 * padX + 8;
 int offPhysX = offAx + 3 * padX;
 int offBwdX = offPhysX + 2 * pitch;
 float invx2 = invx * invx;

 // Persistent tile slots: b[9]=ax, b[10]=bwdX, b[11]=physX.
 for (int side = 0; side < 2; ++side) {
  int x0 = side == 0 ? 0 : xRightStart;
  int w = side == 0 ? nLeft : nRight;
  if (w <= 0) continue;
  int wPad = w + 16;
  int maxRows = AW_ASTRIP_TILE / w;
  int maxRowsWin = AW_ASTRIP_WIN / wPad;
  if (maxRows > maxRowsWin) maxRows = maxRowsWin;
  if (maxRows > activeY) maxRows = activeY;
  if (maxRows > 4095) maxRows = 4095;
  int yChunks = (activeY + maxRows - 1) / maxRows;
  int chunkRows = (activeY + yChunks - 1) / yChunks;
  int64_t totalTasks = shots * activeZ * yChunks;

  aw_fstrip_load_row0(b[9], profGM, offAxData, x0, w);
  aw_fstrip_load_row0(b[10], profGM, offBwdX, x0, w);
  aw_fstrip_load_row0(b[11], profGM, offPhysX, x0, w);
  {
   DataCopyExtParams ep{1, static_cast<uint32_t>(wPad * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{false, 0, 0, 0};
   DataCopyPad(bxWin, profGM[offBxData + x0 - 8], ep, pad);
   DataCopyPad(dbxWin, profGM[offDbxData + x0 - 8], ep, pad);
  }
  aw_init_strip_gather_idx(gatherIdx, chunkRows, w, wPad);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (chunkRows > 1) {
   aw_fstrip_tile_ub(b[9], w, chunkRows);
   aw_fstrip_tile_ub(b[10], w, chunkRows);
   aw_fstrip_tile_ub(b[11], w, chunkRows);
   aw_fstrip_tile_ub(bxWin, wPad, chunkRows);
   aw_fstrip_tile_ub(dbxWin, wPad, chunkRows);
  }
  Adds(bp1Win, bxWin, 1.f, chunkRows * wPad);
  PipeBarrier<PIPE_V>();

  uint16_t blkLen = static_cast<uint16_t>(w / 8);
  uint16_t gmStride = static_cast<uint16_t>((pitch - w) / 8);
  uint16_t blkLenPad = static_cast<uint16_t>(wPad / 8);
  uint16_t gmStridePad = static_cast<uint16_t>((pitch - wPad) / 8);

  bool inFlight[2] = {false, false};
  int iter = 0;
  for (int64_t task = int64_t(GetBlockIdx()); task < totalTasks; task += int64_t(GetBlockNum()), ++iter) {
   int ping = iter & 1;
   int yChunk = static_cast<int>(task % yChunks);
   int64_t tmp = task / yChunks;
   int z = loZ + static_cast<int>(tmp % activeZ);
   int64_t shot = tmp / activeZ;

   int y = loY + yChunk * chunkRows;
   int rows = hiY - y < chunkRows ? (hiY - y) : chunkRows;
   int n = rows * w;
   int winN = rows * wPad;
   int64_t local = (int64_t(z) * ny + y) * pitch + x0;
   int64_t at = shot * plane + local;

   DataCopyParams dpP(static_cast<uint16_t>(rows), blkLenPad, gmStridePad, 0);
   DataCopyParams dpR(static_cast<uint16_t>(rows), blkLen, gmStride, 0);
   DataCopyParams dpW(static_cast<uint16_t>(rows), blkLen, 0, gmStride);
   DataCopy(wWin, lamGM[at - 8], dpP);
   DataCopy(pXWin, matGM[local - 8], dpP);
   DataCopy(zXWin, zX[at - 8], dpP);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

   Mul(wWin, wWin, pXWin, winN);
   PipeBarrier<PIPE_V>();
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   // pXWin is now free -> load pX[at - 8] overlapped with sWin + d2x_int!
   DataCopy(pXWin, pX[at - 8], dpP);

   Gather(b[8], wWin, gatherIdx, 8 * 4, n);
   Gather(b[7], zXWin, gatherIdx, 8 * 4, n);
   Mul(sWin, bp1Win, wWin, winN);
   Mul(t2Win, bxWin, zXWin, winN);
   PipeBarrier<PIPE_V>();
   Add(sWin, sWin, t2Win, winN);
   Muls(b[4], b[8], aw_scalar_c2(2, 0), n);
   Add(b[8], b[8], b[7], n); // w0 + zX0 in b[8]
   Gather(b[0], wWin, gatherIdx, 9 * 4, n);
   Gather(b[1], wWin, gatherIdx, 7 * 4, n);
   Gather(b[2], wWin, gatherIdx, 10 * 4, n);
   Gather(b[3], wWin, gatherIdx, 6 * 4, n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[1], n);
   Add(b[2], b[2], b[3], n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c2(2, 1), n);
   Muls(b[2], b[2], aw_scalar_c2(2, 2), n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[2], n);
   PipeBarrier<PIPE_V>();
   Add(b[4], b[4], b[0], n); // d2x_int (unscaled) in b[4]; wWin & zXWin are now dead!
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

   // Precompute t1Win (into dead zXWin) and t2Win (using dead wWin as temp) ONCE over winN!
   Mul(zXWin, bp1Win, sWin, winN); // t1Win in zXWin
   Mul(t2Win, dbxWin, sWin, winN);
   Mul(wWin, bxWin, pXWin, winN);
   Gather(b[7], pXWin, gatherIdx, 8 * 4, n); // pX0 in b[7]
   PipeBarrier<PIPE_V>();
   Add(t2Win, t2Win, wWin, winN);
   PipeBarrier<PIPE_V>();

   // Stencil 1: acc2 = d1(sWin) -> b[6]
   Gather(b[0], sWin, gatherIdx, 9 * 4, n);
   Gather(b[1], sWin, gatherIdx, 7 * 4, n);
   Gather(b[2], sWin, gatherIdx, 10 * 4, n);
   Gather(b[3], sWin, gatherIdx, 6 * 4, n);
   PipeBarrier<PIPE_V>();
   Sub(b[0], b[0], b[1], n);
   Sub(b[2], b[2], b[3], n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c1(2, 1), n);
   Muls(b[2], b[2], aw_scalar_c1(2, 2), n);
   PipeBarrier<PIPE_V>();
   Add(b[6], b[0], b[2], n);

   // Stencil 2: acc1 = d2(t1Win = zXWin) -> b[5]
   Gather(b[5], zXWin, gatherIdx, 8 * 4, n);
   Gather(b[0], zXWin, gatherIdx, 9 * 4, n);
   Gather(b[1], zXWin, gatherIdx, 7 * 4, n);
   Gather(b[2], zXWin, gatherIdx, 10 * 4, n);
   Gather(b[3], zXWin, gatherIdx, 6 * 4, n);
   PipeBarrier<PIPE_V>();
   Muls(b[5], b[5], aw_scalar_c2(2, 0), n);
   Add(b[0], b[0], b[1], n);
   Add(b[2], b[2], b[3], n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c2(2, 1), n);
   Muls(b[2], b[2], aw_scalar_c2(2, 2), n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[2], n);
   PipeBarrier<PIPE_V>();
   Add(b[5], b[5], b[0], n);

   // Stencil 3: acc0 = d1(t2Win) -> b[0]
   Gather(b[0], t2Win, gatherIdx, 9 * 4, n);
   Gather(b[1], t2Win, gatherIdx, 7 * 4, n);
   Gather(b[2], t2Win, gatherIdx, 10 * 4, n);
   Gather(b[3], t2Win, gatherIdx, 6 * 4, n);
   PipeBarrier<PIPE_V>();
   Sub(b[0], b[0], b[1], n);
   Sub(b[2], b[2], b[3], n);
   PipeBarrier<PIPE_V>();
   Muls(b[0], b[0], aw_scalar_c1(2, 1), n);
   Muls(b[2], b[2], aw_scalar_c1(2, 2), n);
   PipeBarrier<PIPE_V>();
   Add(b[0], b[0], b[2], n);
   PipeBarrier<PIPE_V>();

   // Overlap outGM[at] read into b[3] with final math + poX/zoX MTE3 writes!
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
   DataCopy(b[3], outGM[at], dpR);

   Muls(b[0], b[0], invx, n);
   Muls(b[5], b[5], invx2, n);
   Muls(b[6], b[6], invx, n);
   Muls(b[4], b[4], invx2, n);
   PipeBarrier<PIPE_V>();
   Sub(b[5], b[5], b[0], n);
   Sub(b[1], b[7], b[6], n);
   PipeBarrier<PIPE_V>();
   Sub(b[5], b[5], b[4], n);
   Mul(b[1], b[1], b[9], n);
   Mul(b[2], b[8], b[9], n);
   PipeBarrier<PIPE_V>();
   Mul(b[5], b[5], b[10], n);
   Mul(b[1], b[1], b[10], n);
   Mul(b[2], b[2], b[10], n);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(poX[at], b[1], dpW);
   DataCopy(zoX[at], b[2], dpW);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   Add(b[3], b[3], b[5], n);
   PipeBarrier<PIPE_V>();
   if (inFlight[ping]) {
    if (ping == 0) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    else WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
    inFlight[ping] = false;
   }
   Mul(outSlot[ping], b[3], b[11], n);
   if (ping == 0) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(outGM[at], outSlot[0], dpW);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
   } else {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
    DataCopy(outGM[at], outSlot[1], dpW);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
   }
   inFlight[ping] = true;
   WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
   WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
  if (inFlight[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
  if (inFlight[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
  if (side == 0) {
   SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
   WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
 }
}
