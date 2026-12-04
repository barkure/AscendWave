#pragma once
// Device entry points for the 2D scalar step. Included at the bottom of scalar2d_kernels.h.

__aicore__ inline void aw2_load_task_window(LocalTensor<float>& dst, GlobalTensor<float>& gm,
 int64_t at, int rows, int radius, int width, int pitch) {
 aw_load_span(dst, gm, at - int64_t(radius) * pitch, rows + 2 * radius, width, pitch);
}

extern "C" __global__ __aicore__ void aw_scalar2_forward(
 GM_ADDR current, GM_ADDR previous, GM_ADDR psiY, GM_ADDR psiX, GM_ADDR zetaY, GM_ADDR zetaX,
 GM_ADDR next, GM_ADDR psiYNew, GM_ADDR psiXNew, GM_ADDR zetaYNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profiles, GM_ADDR history,
 int64_t count, int64_t plane, int ny, int pitch, int ly, int lx, int radius,
 int fwdLoY, int fwdHiY, int fwdLoX, int fwdHiX, int offAx, float invy, float invx, int hasHist, int skipInterior) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 (void)lx;
 if (radius < 1 || radius > 4 || ly <= 2 * radius) return;
 AwRowSpan fit = aw_fit_row_span(pitch, radius, AW2_TILE, AW2_WIN);
 if (fit.rows < 1 || fit.span < 8) return;
 int yBegin = radius, yEnd = ly - radius, activeY = yEnd - yBegin;
 if (activeY <= 0) return;
 int yChunks = (activeY + fit.rows - 1) / fit.rows;
 int64_t total = (count / plane) * yChunks * fit.xChunks;
 int64_t blk = GetBlockIdx(), stride = GetBlockNum();
 if (blk >= total) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, winBuf, profBuf;
 pipe.InitBuffer(workBuf, 16 * AW2_TILE * sizeof(float));
 pipe.InitBuffer(winBuf, 2 * AW2_WIN * sizeof(float));
 pipe.InitBuffer(profBuf, 4096 * sizeof(float));
 auto base = workBuf.Get<float>();
 LocalTensor<float> s[16];
 for (int i = 0; i < 16; ++i) s[i] = base[i * AW2_TILE];
 auto wins = winBuf.Get<float>();
 LocalTensor<float> uWin[2] = {wins[0], wins[AW2_WIN]};
 LocalTensor<float> profUB = profBuf.Get<float>();

 GlobalTensor<float> uGM, prevGM, pY, pX, zY, zX, nGM, pYn, pXn, zYn, zXn, mat, profGM, hist;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 prevGM.SetGlobalBuffer((__gm__ float*)previous);
 pY.SetGlobalBuffer((__gm__ float*)psiY);
 pX.SetGlobalBuffer((__gm__ float*)psiX);
 zY.SetGlobalBuffer((__gm__ float*)zetaY);
 zX.SetGlobalBuffer((__gm__ float*)zetaX);
 nGM.SetGlobalBuffer((__gm__ float*)next);
 pYn.SetGlobalBuffer((__gm__ float*)psiYNew);
 pXn.SetGlobalBuffer((__gm__ float*)psiXNew);
 zYn.SetGlobalBuffer((__gm__ float*)zetaYNew);
 zXn.SetGlobalBuffer((__gm__ float*)zetaXNew);
 mat.SetGlobalBuffer((__gm__ float*)material);
 profGM.SetGlobalBuffer((__gm__ float*)profiles);
 if (hasHist) hist.SetGlobalBuffer((__gm__ float*)history);
 bool cache = offAx > 0 && offAx <= 4096;
 if (cache) {
  DataCopy(profUB, profGM, offAx);
  aw2_wait2();
 } else {
  DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE>(profGM);
 }
 int64_t offA = int64_t(offAx) + 8;
 int padX = pitch + 16;
 int64_t offB = offA + padX, offD = offB + padX, offP = int64_t(offAx) + 3 * int64_t(padX) + 8;
 float invy2 = invy * invy, invx2 = invx * invx;

 {
  Aw2Loc loc = aw2_loc(blk, fit.xChunks, yChunks, yBegin, yEnd, fit.rows, fit.span, pitch, plane);
  aw2_load_task_window(uWin[0], uGM, loc.at, loc.rows, radius, loc.width, pitch);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
 }
 for (int64_t task = blk; task < total; task += stride) {
  int cur = static_cast<int>(((task - blk) / stride) & 1);
  if (cur == 0) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  else WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
  PipeBarrier<PIPE_ALL>();
  int64_t nxt = task + stride;
  if (nxt < total) {
   Aw2Loc nloc = aw2_loc(nxt, fit.xChunks, yChunks, yBegin, yEnd, fit.rows, fit.span, pitch, plane);
   int slot = cur ^ 1;
   aw2_load_task_window(uWin[slot], uGM, nloc.at, nloc.rows, radius, nloc.width, pitch);
   if (slot == 0) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
   else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
  }
  Aw2Loc loc = aw2_loc(task, fit.xChunks, yChunks, yBegin, yEnd, fit.rows, fit.span, pitch, plane);
  int n = loc.width;
  bool xInt = loc.x0 >= fwdLoX && loc.x0 + n <= fwdHiX;
  bool yAllInt = loc.y >= fwdLoY && (loc.y + loc.rows) <= fwdHiY;
  if (skipInterior && yAllInt) continue;
  if (xInt) {
   Duplicate(s[11], 1.f, n);
   aw2_vbar();
  } else {
   aw2_load_x(s[11], profGM, offP, loc.x0, 0, n);
   aw2_load_x(s[8], profGM, offA, loc.x0, 0, n);
   aw2_load_x(s[9], profGM, offB, loc.x0, 0, n);
   aw2_load_x(s[10], profGM, offD, loc.x0, 0, n);
   aw2_wait2();
  }
  for (int r = 0; r < loc.rows; ++r) {
   int yy = loc.y + r;
   bool yInt = yy >= fwdLoY && yy < fwdHiY;
   if (skipInterior && yInt) continue;
   int center = (r + radius) * n;
   int64_t row = loc.shot * plane + int64_t(yy) * pitch;
   int64_t at = row + loc.x0;
   int64_t local = int64_t(yy) * pitch + loc.x0;
   Duplicate(s[15], 0.f, n);
   Duplicate(s[12], 0.f, n);
   Duplicate(s[13], 0.f, n);
   aw2_vbar();
   if (yInt) {
    aw2_d2_y(s[15], uWin[cur], s, center, n, radius, invy2);
   } else {
    PipeBarrier<PIPE_ALL>();
    float a0 = aw2_prof_at(profGM, profUB, cache, yy, ly, 0);
    float b0 = aw2_prof_at(profGM, profUB, cache, yy, ly, ny);
    float db0 = aw2_prof_at(profGM, profUB, cache, yy, ly, 2 * ny);
    float ap[4], am[4];
    for (int k = 1; k <= radius; ++k) {
     ap[k - 1] = aw2_prof_at(profGM, profUB, cache, yy + k, ly, 0);
     am[k - 1] = aw2_prof_at(profGM, profUB, cache, yy - k, ly, 0);
    }
    aw2_pml_y_row(s[15], s[12], s[13], uWin[cur], pY, zY, s, at, center, n, pitch, radius, invy, a0, b0, db0, ap, am);
   }
   aw2_mask_store(pYn, s[12], s[11], at, n, pitch);
   aw2_mask_store(zYn, s[13], s[11], at, n, pitch);
   Duplicate(s[12], 0.f, n);
   Duplicate(s[13], 0.f, n);
   aw2_vbar();
   LocalTensor<float> uc = uWin[cur][center];
   if (xInt) aw2_d2_x(s[15], uc, uGM, s, row, loc.x0, n, radius, invx2);
   else aw2_pml_x_row(s[15], s[12], s[13], uc, uGM, pX, zX, profGM, s, row, at, loc.x0, n, radius, invx, offA);
   aw2_mask_store(pXn, s[12], s[11], at, n, pitch);
   aw2_mask_store(zXn, s[13], s[11], at, n, pitch);
   aw2_v2m2();
   DataCopy(s[0], mat[local], n);
   DataCopy(s[1], prevGM[at], n);
   DataCopy(s[2], mat[plane + local], n);
   aw2_wait2();
   Mul(s[3], s[15], s[0], n);
   Muls(s[4], uWin[cur][center], 2.f, n);
   aw2_vbar();
   Add(s[3], s[3], s[4], n);
   aw2_vbar();
   Sub(s[3], s[3], s[1], n);
   aw2_vbar();
   Mul(s[3], s[3], s[11], n);
   aw2_vbar();
   aw2_store_row(nGM, s[3], at, n, pitch);
   if (hasHist) {
    Mul(s[3], s[15], s[2], n);
    aw2_vbar();
    Mul(s[3], s[3], s[11], n);
    aw2_vbar();
    aw2_store_row(hist, s[3], at, n, pitch);
   }
  }
 }
}

extern "C" __global__ __aicore__ void aw_scalar2_adjoint(
 GM_ADDR current, GM_ADDR previous, GM_ADDR psiY, GM_ADDR psiX, GM_ADDR zetaY, GM_ADDR zetaX,
 GM_ADDR next, GM_ADDR psiYNew, GM_ADDR psiXNew, GM_ADDR zetaYNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profiles, GM_ADDR history, GM_ADDR gradient,
 int64_t count, int64_t plane, int ny, int pitch, int ly, int lx, int radius,
 int fwdLoY, int fwdHiY, int fwdLoX, int fwdHiX, int offAx, float invy, float invx, float scale, int hasHist, int skipInterior) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 (void)lx;
 if (radius < 1 || radius > 4 || ly <= 2 * radius) return;
 AwRowSpan fit = aw_fit_row_span(pitch, radius, AW2_TILE, AW2_WIN);
 if (fit.rows < 1 || fit.span < 8) return;
 int yBegin = radius, yEnd = ly - radius, activeY = yEnd - yBegin;
 if (activeY <= 0) return;
 int yChunks = (activeY + fit.rows - 1) / fit.rows;
 int64_t total = (count / plane) * yChunks * fit.xChunks;
 int64_t blk = GetBlockIdx(), stride = GetBlockNum();
 if (blk >= total) return;

 TPipe pipe;
 TBuf<TPosition::VECCALC> workBuf, uBuf, cBuf, profBuf;
 pipe.InitBuffer(workBuf, 16 * AW2_TILE * sizeof(float));
 pipe.InitBuffer(uBuf, AW2_WIN * sizeof(float));
 pipe.InitBuffer(cBuf, AW2_WIN * sizeof(float));
 pipe.InitBuffer(profBuf, 4096 * sizeof(float));
 auto base = workBuf.Get<float>();
 LocalTensor<float> s[16];
 for (int i = 0; i < 16; ++i) s[i] = base[i * AW2_TILE];
 LocalTensor<float> uWin = uBuf.Get<float>();
 LocalTensor<float> cWin = cBuf.Get<float>();
 LocalTensor<float> profUB = profBuf.Get<float>();

 GlobalTensor<float> uGM, prevGM, pY, pX, zY, zX, nGM, pYn, pXn, zYn, zXn, mat, profGM, hist, gGM;
 uGM.SetGlobalBuffer((__gm__ float*)current);
 prevGM.SetGlobalBuffer((__gm__ float*)previous);
 pY.SetGlobalBuffer((__gm__ float*)psiY);
 pX.SetGlobalBuffer((__gm__ float*)psiX);
 zY.SetGlobalBuffer((__gm__ float*)zetaY);
 zX.SetGlobalBuffer((__gm__ float*)zetaX);
 nGM.SetGlobalBuffer((__gm__ float*)next);
 pYn.SetGlobalBuffer((__gm__ float*)psiYNew);
 pXn.SetGlobalBuffer((__gm__ float*)psiXNew);
 zYn.SetGlobalBuffer((__gm__ float*)zetaYNew);
 zXn.SetGlobalBuffer((__gm__ float*)zetaXNew);
 mat.SetGlobalBuffer((__gm__ float*)material);
 profGM.SetGlobalBuffer((__gm__ float*)profiles);
 if (hasHist) hist.SetGlobalBuffer((__gm__ float*)history);
 gGM.SetGlobalBuffer((__gm__ float*)gradient);
 bool cache = offAx > 0 && offAx <= 4096;
 if (cache) {
  DataCopy(profUB, profGM, offAx);
  aw2_wait2();
 } else {
  DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE>(profGM);
 }
 int64_t offA = int64_t(offAx) + 8;
 int padX = pitch + 16;
 int64_t offB = offA + padX, offD = offB + padX, offP = int64_t(offAx) + 3 * int64_t(padX) + 8;
 float invy2 = invy * invy, invx2 = invx * invx;
 int bwdLoY = fwdLoY, bwdHiY = fwdHiY;
 int bwdLoX = fwdLoX, bwdHiX = fwdHiX;

 for (int64_t task = blk; task < total; task += stride) {
  Aw2Loc loc = aw2_loc(task, fit.xChunks, yChunks, yBegin, yEnd, fit.rows, fit.span, pitch, plane);
  int n = loc.width;
  bool xInt = loc.x0 >= bwdLoX && loc.x0 + n <= bwdHiX;
  bool yAllInt = loc.y >= bwdLoY && (loc.y + loc.rows) <= bwdHiY;
  if (skipInterior && yAllInt) continue;
  aw2_load_task_window(uWin, uGM, loc.at, loc.rows, radius, n, pitch);
  aw_load_span(cWin, mat, int64_t(loc.y - radius) * pitch + loc.x0, loc.rows + 2 * radius, n, pitch);
  aw2_wait2();
  if (xInt) {
   Duplicate(s[11], 1.f, n);
   aw2_vbar();
  } else {
   aw2_load_x(s[11], profGM, offP, loc.x0, 0, n);
   aw2_load_x(s[8], profGM, offA, loc.x0, 0, n);
   aw2_load_x(s[9], profGM, offB, loc.x0, 0, n);
   aw2_load_x(s[10], profGM, offD, loc.x0, 0, n);
   aw2_wait2();
  }
  for (int r = 0; r < loc.rows; ++r) {
   int yy = loc.y + r;
   bool yInt = yy >= bwdLoY && yy < bwdHiY;
   if (skipInterior && yInt) continue;
   int center = (r + radius) * n;
   int64_t row = loc.shot * plane + int64_t(yy) * pitch;
   int64_t at = row + loc.x0;
   int64_t local = int64_t(yy) * pitch + loc.x0;
   Duplicate(s[15], 0.f, n);
   Duplicate(s[12], 0.f, n);
   Duplicate(s[13], 0.f, n);
   aw2_vbar();
   if (yInt) {
    aw2_adj_d2_y(s[15], uWin, cWin, s, center, n, radius, invy2);
   } else {
    PipeBarrier<PIPE_ALL>();
    float a0 = aw2_prof_at(profGM, profUB, cache, yy, ly, 0);
    float b0 = aw2_prof_at(profGM, profUB, cache, yy, ly, ny);
    float db0 = aw2_prof_at(profGM, profUB, cache, yy, ly, 2 * ny);
    float bp[4], bm[4], dp[4], dm[4];
    for (int k = 1; k <= radius; ++k) {
     bp[k - 1] = aw2_prof_at(profGM, profUB, cache, yy + k, ly, ny);
     bm[k - 1] = aw2_prof_at(profGM, profUB, cache, yy - k, ly, ny);
     dp[k - 1] = aw2_prof_at(profGM, profUB, cache, yy + k, ly, 2 * ny);
     dm[k - 1] = aw2_prof_at(profGM, profUB, cache, yy - k, ly, 2 * ny);
    }
    aw2_adj_pml_y(s[15], s[12], s[13], uWin, cWin, s[11], pY, zY, s, at, center, n, pitch, radius, invy, a0, b0, db0, bp, bm, dp, dm);
   }
   aw2_mask_store(pYn, s[12], s[11], at, n, pitch);
   aw2_mask_store(zYn, s[13], s[11], at, n, pitch);
   Duplicate(s[12], 0.f, n);
   Duplicate(s[13], 0.f, n);
   aw2_vbar();
   LocalTensor<float> uc = uWin[center];
   LocalTensor<float> cc = cWin[center];
   if (xInt) aw2_adj_d2_x(s[15], uc, cc, uGM, mat, s, row, local, loc.x0, n, radius, invx2);
   else aw2_adj_pml_x(s[15], s[12], s[13], uc, cc, s[11], uGM, mat, pX, zX, profGM, s, row, at, local, loc.x0, n, radius, invx, offA, offB, offD, offP);
   aw2_mask_store(pXn, s[12], s[11], at, n, pitch);
   aw2_mask_store(zXn, s[13], s[11], at, n, pitch);
   aw2_v2m2();
   DataCopy(s[0], prevGM[at], n);
   DataCopy(s[4], uGM[at], n);
   aw2_wait2();
   Muls(s[1], s[4], 2.f, n);
   aw2_vbar();
   Add(s[1], s[1], s[15], n);
   aw2_vbar();
   Sub(s[1], s[1], s[0], n);
   aw2_vbar();
   Mul(s[1], s[1], s[11], n);
   aw2_vbar();
   aw2_store_row(nGM, s[1], at, n, pitch);
   if (hasHist && !(skipInterior && yInt)) {
    aw2_v2m2();
    DataCopy(s[0], hist[at], n);
    DataCopy(s[1], gGM[at], n);
    aw2_wait2();
    Mul(s[0], s[0], s[4], n);
    aw2_vbar();
    Muls(s[0], s[0], scale, n);
    aw2_vbar();
    Add(s[0], s[0], s[1], n);
    aw2_vbar();
    Mul(s[0], s[0], s[11], n);
    aw2_vbar();
    aw2_store_row(gGM, s[0], at, n, pitch);
   }
  }
 }
}
