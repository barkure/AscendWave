#pragma once
// 2D constant-density scalar step. The x span and the y-row count come from the
// on-chip window (910B2 vector UB), so a long row stays on the same stencil.
#include "scalar_coeff_io.h"
#include "ub_tile_copy.h"

constexpr int AW2_TILE = 1024;
constexpr int AW2_WIN = 4096;

__aicore__ inline void aw2_vbar() { PipeBarrier<PIPE_V>(); }

__aicore__ inline void aw2_v2m2() {
 SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
 WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
}

__aicore__ inline void aw2_wait2() {
 SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
 WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
 PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void aw2_store_row(GlobalTensor<float>& gm, LocalTensor<float>& src,
 int64_t pos, int width, int pitch) {
 SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
 WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
 aw_store_span(gm, src, pos, 1, width, pitch);
 SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
 WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
 SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
 WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
}

__aicore__ inline void aw2_load_x(LocalTensor<float>& dst, GlobalTensor<float>& gm,
 int64_t row, int x0, int shift, int width) {
 aw2_v2m2();
 aw_load_span_unaligned(dst, gm, row + x0 + shift, 1, width, width);
}

__aicore__ inline float aw2_at(GlobalTensor<float>& prof, LocalTensor<float>& cached,
 bool useCache, int index) {
 if (index < 0) return 0.f;
 return useCache ? cached.GetValue(index) : prof.GetValue(index);
}

struct Aw2Loc {
 int x0;
 int width;
 int y;
 int rows;
 int64_t shot;
 int64_t at;
};

__aicore__ inline Aw2Loc aw2_loc(int64_t task, int xChunks, int yChunks, int yBegin,
 int yEnd, int chunkRows, int span, int pitch, int64_t plane) {
 Aw2Loc loc;
 int xChunk = static_cast<int>(task % xChunks);
 int64_t tmp = task / xChunks;
 int yChunk = static_cast<int>(tmp % yChunks);
 loc.shot = tmp / yChunks;
 loc.y = yBegin + yChunk * chunkRows;
 int roomY = yEnd - loc.y;
 loc.rows = roomY < chunkRows ? roomY : chunkRows;
 loc.x0 = xChunk * span;
 int roomX = pitch - loc.x0;
 loc.width = roomX < span ? roomX : span;
 loc.at = loc.shot * plane + int64_t(loc.y) * pitch + loc.x0;
 return loc;
}

__aicore__ inline void aw2_d2_y(LocalTensor<float>& sum, LocalTensor<float>& uWin,
 LocalTensor<float>* s, int center, int width, int radius, float invh2) {
 Muls(s[0], uWin[center], aw_scalar_c2(radius, 0) * invh2, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  Add(s[1], uWin[center + k * width], uWin[center - k * width], width);
  aw2_vbar();
  Muls(s[1], s[1], aw_scalar_c2(radius, k) * invh2, width);
  aw2_vbar();
  Add(s[0], s[0], s[1], width);
  aw2_vbar();
 }
 Add(sum, sum, s[0], width);
 aw2_vbar();
}

__aicore__ inline void aw2_d2_x(LocalTensor<float>& sum, LocalTensor<float>& u,
 GlobalTensor<float>& field, LocalTensor<float>* s, int64_t row, int x0, int width,
 int radius, float invh2) {
 Muls(s[0], u, aw_scalar_c2(radius, 0) * invh2, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  aw2_load_x(s[2], field, row, x0, k, width);
  aw2_load_x(s[3], field, row, x0, -k, width);
  aw2_wait2();
  Add(s[1], s[2], s[3], width);
  aw2_vbar();
  Muls(s[1], s[1], aw_scalar_c2(radius, k) * invh2, width);
  aw2_vbar();
  Add(s[0], s[0], s[1], width);
  aw2_vbar();
 }
 Add(sum, sum, s[0], width);
 aw2_vbar();
}

// Forward CPML along y. u neighbors are packed in the window; memory uses the row pitch.
__aicore__ inline void aw2_pml_y_row(LocalTensor<float>& sum, LocalTensor<float>& psiOut,
 LocalTensor<float>& zetaOut, LocalTensor<float>& uWin, GlobalTensor<float>& psiGM,
 GlobalTensor<float>& zetaGM, LocalTensor<float>* s, int64_t at, int center, int width,
 int pitch, int radius, float invh, float a0, float b0, float db0, const float* aPlus,
 const float* aMinus) {
 float invh2 = invh * invh;
 Muls(s[0], uWin[center], aw_scalar_c2(radius, 0), width);
 Duplicate(s[1], 0.f, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  Add(s[2], uWin[center + k * width], uWin[center - k * width], width);
  Sub(s[3], uWin[center + k * width], uWin[center - k * width], width);
  aw2_vbar();
  Muls(s[2], s[2], aw_scalar_c2(radius, k), width);
  Muls(s[3], s[3], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[0], s[0], s[2], width);
  Add(s[1], s[1], s[3], width);
  aw2_vbar();
 }
 Duplicate(s[2], 0.f, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  aw2_v2m2();
  DataCopy(s[4], psiGM[at + int64_t(k) * pitch], width);
  DataCopy(s[5], psiGM[at - int64_t(k) * pitch], width);
  aw2_wait2();
  Muls(s[4], s[4], aPlus[k - 1], width);
  Muls(s[5], s[5], aMinus[k - 1], width);
  aw2_vbar();
  Sub(s[4], s[4], s[5], width);
  aw2_vbar();
  Muls(s[4], s[4], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[2], s[2], s[4], width);
  aw2_vbar();
 }
 aw2_v2m2();
 DataCopy(s[5], psiGM[at], width);
 DataCopy(s[6], zetaGM[at], width);
 aw2_wait2();
 Muls(s[0], s[0], invh2, width);
 Muls(s[1], s[1], invh, width);
 Muls(s[2], s[2], invh, width);
 aw2_vbar();
 Muls(s[3], s[0], 1.f + b0, width);
 Muls(s[4], s[1], db0, width);
 aw2_vbar();
 Add(s[3], s[3], s[4], width);
 aw2_vbar();
 Add(s[3], s[3], s[2], width);
 aw2_vbar();
 Muls(s[4], s[3], 1.f + b0, width);
 Muls(s[2], s[6], a0, width);
 aw2_vbar();
 Add(s[4], s[4], s[2], width);
 aw2_vbar();
 Add(sum, sum, s[4], width);
 Muls(psiOut, s[1], b0, width);
 Muls(s[2], s[5], a0, width);
 aw2_vbar();
 Add(psiOut, psiOut, s[2], width);
 aw2_vbar();
 Muls(s[4], s[3], b0, width);
 Muls(s[2], s[6], a0, width);
 aw2_vbar();
 Add(zetaOut, s[4], s[2], width);
 aw2_vbar();
}

// Forward CPML along x. s[8]=a, s[9]=b, s[10]=db for this x chunk, left intact.
__aicore__ inline void aw2_pml_x_row(LocalTensor<float>& sum, LocalTensor<float>& psiOut,
 LocalTensor<float>& zetaOut, LocalTensor<float>& u, GlobalTensor<float>& uGM,
 GlobalTensor<float>& psiGM, GlobalTensor<float>& zetaGM, GlobalTensor<float>& prof,
 LocalTensor<float>* s, int64_t row, int64_t at, int x0, int width, int radius,
 float invh, int64_t offA) {
 float invh2 = invh * invh;
 Muls(s[0], u, aw_scalar_c2(radius, 0), width);
 Duplicate(s[1], 0.f, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  aw2_load_x(s[2], uGM, row, x0, k, width);
  aw2_load_x(s[3], uGM, row, x0, -k, width);
  aw2_wait2();
  Add(s[4], s[2], s[3], width);
  Sub(s[5], s[2], s[3], width);
  aw2_vbar();
  Muls(s[4], s[4], aw_scalar_c2(radius, k), width);
  Muls(s[5], s[5], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[0], s[0], s[4], width);
  Add(s[1], s[1], s[5], width);
  aw2_vbar();
 }
 Duplicate(s[2], 0.f, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  aw2_load_x(s[3], prof, offA, x0, k, width);
  aw2_load_x(s[4], prof, offA, x0, -k, width);
  aw2_load_x(s[5], psiGM, row, x0, k, width);
  aw2_load_x(s[6], psiGM, row, x0, -k, width);
  aw2_wait2();
  Mul(s[5], s[5], s[3], width);
  Mul(s[6], s[6], s[4], width);
  aw2_vbar();
  Sub(s[5], s[5], s[6], width);
  aw2_vbar();
  Muls(s[5], s[5], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[2], s[2], s[5], width);
  aw2_vbar();
 }
 aw2_v2m2();
 DataCopy(s[5], psiGM[at], width);
 DataCopy(s[6], zetaGM[at], width);
 aw2_wait2();
 Muls(s[0], s[0], invh2, width);
 Muls(s[1], s[1], invh, width);
 Muls(s[2], s[2], invh, width);
 aw2_vbar();
 Adds(s[3], s[9], 1.f, width);
 aw2_vbar();
 Mul(s[4], s[3], s[0], width);
 Mul(s[7], s[10], s[1], width);
 aw2_vbar();
 Add(s[4], s[4], s[7], width);
 aw2_vbar();
 Add(s[4], s[4], s[2], width);
 aw2_vbar();
 Mul(s[7], s[3], s[4], width);
 Mul(s[2], s[8], s[6], width);
 aw2_vbar();
 Add(s[7], s[7], s[2], width);
 aw2_vbar();
 Add(sum, sum, s[7], width);
 Mul(psiOut, s[9], s[1], width);
 Mul(s[2], s[8], s[5], width);
 aw2_vbar();
 Add(psiOut, psiOut, s[2], width);
 aw2_vbar();
 Mul(zetaOut, s[9], s[4], width);
 Mul(s[2], s[8], s[6], width);
 aw2_vbar();
 Add(zetaOut, zetaOut, s[2], width);
 aw2_vbar();
}

__aicore__ inline void aw2_mask_store(GlobalTensor<float>& gm, LocalTensor<float>& value,
 LocalTensor<float>& mask, int64_t pos, int width, int pitch) {
 Mul(value, value, mask, width);
 aw2_vbar();
 aw2_store_row(gm, value, pos, width, pitch);
}

__aicore__ inline void aw2_adj_d2_y(LocalTensor<float>& sum, LocalTensor<float>& uWin,
 LocalTensor<float>& cWin, LocalTensor<float>* s, int center, int width, int radius,
 float invh2) {
 Mul(s[0], uWin[center], cWin[center], width);
 aw2_vbar();
 Muls(s[0], s[0], aw_scalar_c2(radius, 0) * invh2, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  Mul(s[1], uWin[center + k * width], cWin[center + k * width], width);
  Mul(s[2], uWin[center - k * width], cWin[center - k * width], width);
  aw2_vbar();
  Add(s[1], s[1], s[2], width);
  aw2_vbar();
  Muls(s[1], s[1], aw_scalar_c2(radius, k) * invh2, width);
  aw2_vbar();
  Add(s[0], s[0], s[1], width);
  aw2_vbar();
 }
 Add(sum, sum, s[0], width);
 aw2_vbar();
}

__aicore__ inline void aw2_adj_d2_x(LocalTensor<float>& sum, LocalTensor<float>& u,
 LocalTensor<float>& c0, GlobalTensor<float>& uGM, GlobalTensor<float>& mat,
 LocalTensor<float>* s, int64_t row, int64_t local, int x0, int width, int radius,
 float invh2) {
 Mul(s[0], u, c0, width);
 aw2_vbar();
 Muls(s[0], s[0], aw_scalar_c2(radius, 0) * invh2, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  aw2_load_x(s[2], uGM, row, x0, k, width);
  aw2_load_x(s[3], uGM, row, x0, -k, width);
  aw2_load_x(s[4], mat, local - x0, x0, k, width);
  aw2_load_x(s[5], mat, local - x0, x0, -k, width);
  aw2_wait2();
  Mul(s[2], s[2], s[4], width);
  Mul(s[3], s[3], s[5], width);
  aw2_vbar();
  Add(s[2], s[2], s[3], width);
  aw2_vbar();
  Muls(s[2], s[2], aw_scalar_c2(radius, k) * invh2, width);
  aw2_vbar();
  Add(s[0], s[0], s[2], width);
  aw2_vbar();
 }
 Add(sum, sum, s[0], width);
 aw2_vbar();
}

__aicore__ inline float aw2_prof_at(GlobalTensor<float>& prof, LocalTensor<float>& cached,
 bool useCache, int index, int length, int base) {
 if (index < 0 || index >= length) return 0.f;
 return aw2_at(prof, cached, useCache, base + index);
}

// Adjoint CPML along y. Samples of c0*lambda live in the packed windows.
__aicore__ inline void aw2_adj_pml_y(LocalTensor<float>& sum, LocalTensor<float>& psiOut,
 LocalTensor<float>& zetaOut, LocalTensor<float>& uWin, LocalTensor<float>& cWin,
 LocalTensor<float>& mask, GlobalTensor<float>& psiGM, GlobalTensor<float>& zetaGM,
 LocalTensor<float>* s, int64_t at, int center, int width, int pitch, int radius,
 float invh, float a0, float b0, float db0, const float* bPlus, const float* bMinus,
 const float* dPlus, const float* dMinus) {
 float invh2 = invh * invh;
 DataCopy(s[4], zetaGM[at], width);
 aw2_wait2();
 Mul(s[6], uWin[center], cWin[center], width);
 aw2_vbar();
 Muls(s[6], s[6], 1.f + b0, width);
 Muls(s[5], s[4], b0, width);
 aw2_vbar();
 Add(s[6], s[6], s[5], width);
 aw2_vbar();
 Mul(s[6], s[6], mask, width);
 aw2_vbar();
 Muls(s[0], s[6], (1.f + b0) * aw_scalar_c2(radius, 0), width);
 Duplicate(s[1], 0.f, width);
 Duplicate(s[7], 0.f, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  float bp = bPlus[k - 1], bm = bMinus[k - 1], dp = dPlus[k - 1], dm = dMinus[k - 1];
  aw2_v2m2();
  DataCopy(s[4], zetaGM[at + int64_t(k) * pitch], width);
  DataCopy(s[5], zetaGM[at - int64_t(k) * pitch], width);
  aw2_wait2();
  Mul(s[2], uWin[center + k * width], cWin[center + k * width], width);
  aw2_vbar();
  Muls(s[2], s[2], 1.f + bp, width);
  Muls(s[3], s[4], bp, width);
  aw2_vbar();
  Add(s[2], s[2], s[3], width);
  aw2_vbar();
  Mul(s[2], s[2], mask, width);
  Mul(s[3], uWin[center - k * width], cWin[center - k * width], width);
  aw2_vbar();
  Muls(s[3], s[3], 1.f + bm, width);
  Muls(s[4], s[5], bm, width);
  aw2_vbar();
  Add(s[3], s[3], s[4], width);
  aw2_vbar();
  Mul(s[3], s[3], mask, width);
  aw2_vbar();
  Muls(s[4], s[2], (1.f + bp) * aw_scalar_c2(radius, k), width);
  Muls(s[5], s[3], (1.f + bm) * aw_scalar_c2(radius, k), width);
  aw2_vbar();
  Add(s[4], s[4], s[5], width);
  aw2_vbar();
  Add(s[0], s[0], s[4], width);
  aw2_vbar();
  Sub(s[4], s[2], s[3], width);
  aw2_vbar();
  Muls(s[4], s[4], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[7], s[7], s[4], width);
  aw2_v2m2();
  DataCopy(s[4], psiGM[at + int64_t(k) * pitch], width);
  DataCopy(s[5], psiGM[at - int64_t(k) * pitch], width);
  aw2_wait2();
  Mul(s[4], s[4], mask, width);
  Mul(s[5], s[5], mask, width);
  aw2_vbar();
  Muls(s[4], s[4], bp, width);
  Muls(s[5], s[5], bm, width);
  Muls(s[2], s[2], dp, width);
  Muls(s[3], s[3], dm, width);
  aw2_vbar();
  Add(s[4], s[4], s[2], width);
  Add(s[5], s[5], s[3], width);
  aw2_vbar();
  Sub(s[4], s[4], s[5], width);
  aw2_vbar();
  Muls(s[4], s[4], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[1], s[1], s[4], width);
  aw2_vbar();
 }
 Muls(s[0], s[0], invh2, width);
 Muls(s[1], s[1], invh, width);
 Muls(s[7], s[7], invh, width);
 aw2_vbar();
 Sub(s[0], s[0], s[1], width);
 aw2_vbar();
 Add(sum, sum, s[0], width);
 aw2_v2m2();
 DataCopy(s[4], psiGM[at], width);
 aw2_wait2();
 Sub(s[5], s[4], s[7], width);
 aw2_vbar();
 Muls(s[5], s[5], a0, width);
 aw2_vbar();
 Mul(psiOut, s[5], mask, width);
 Mul(s[4], uWin[center], cWin[center], width);
 aw2_v2m2();
 DataCopy(s[5], zetaGM[at], width);
 aw2_wait2();
 Add(s[4], s[4], s[5], width);
 aw2_vbar();
 Muls(s[4], s[4], a0, width);
 aw2_vbar();
 Mul(zetaOut, s[4], mask, width);
 aw2_vbar();
 (void)db0;
}

// Adjoint CPML along x. s[8]=a, s[9]=b and s[10]=db of this chunk stay intact.
__aicore__ inline void aw2_adj_pml_x(LocalTensor<float>& sum, LocalTensor<float>& psiOut,
 LocalTensor<float>& zetaOut, LocalTensor<float>& u, LocalTensor<float>& c0,
 LocalTensor<float>& mask, GlobalTensor<float>& uGM, GlobalTensor<float>& mat,
 GlobalTensor<float>& psiGM, GlobalTensor<float>& zetaGM, GlobalTensor<float>& prof,
 LocalTensor<float>* s, int64_t row, int64_t at, int64_t local, int x0, int width,
 int radius, float invh, int64_t offA, int64_t offB, int64_t offD, int64_t offP) {
 float invh2 = invh * invh;
 DataCopy(s[4], zetaGM[at], width);
 aw2_wait2();
 Mul(s[6], u, c0, width);
 aw2_vbar();
 Mul(s[5], s[6], s[9], width);
 aw2_vbar();
 Add(s[6], s[6], s[5], width);
 Mul(s[5], s[4], s[9], width);
 aw2_vbar();
 Add(s[6], s[6], s[5], width);
 aw2_vbar();
 Mul(s[6], s[6], mask, width);
 aw2_vbar();
 Adds(s[3], s[9], 1.f, width);
 aw2_vbar();
 Mul(s[0], s[3], s[6], width);
 aw2_vbar();
 Muls(s[0], s[0], aw_scalar_c2(radius, 0), width);
 Duplicate(s[1], 0.f, width);
 Duplicate(s[7], 0.f, width);
 aw2_vbar();
 for (int k = 1; k <= radius; ++k) {
  aw2_load_x(s[2], uGM, row, x0, k, width);
  aw2_load_x(s[3], mat, local - x0, x0, k, width);
  aw2_load_x(s[4], zetaGM, row, x0, k, width);
  aw2_load_x(s[5], prof, offB, x0, k, width);
  aw2_load_x(psiOut, prof, offP, x0, k, width);
  aw2_wait2();
  Mul(s[2], s[2], s[3], width);
  aw2_vbar();
  Adds(s[3], s[5], 1.f, width);
  aw2_vbar();
  Mul(s[2], s[2], s[3], width);
  Mul(s[4], s[4], s[5], width);
  aw2_vbar();
  Add(s[2], s[2], s[4], width);
  aw2_vbar();
  Mul(s[2], s[2], psiOut, width);
  aw2_vbar();
  Mul(s[4], s[3], s[2], width);
  aw2_vbar();
  Muls(s[4], s[4], aw_scalar_c2(radius, k), width);
  aw2_vbar();
  Add(s[0], s[0], s[4], width);
  Muls(s[6], s[2], 1.f, width);
  aw2_vbar();
  aw2_load_x(s[2], uGM, row, x0, -k, width);
  aw2_load_x(s[3], mat, local - x0, x0, -k, width);
  aw2_load_x(s[4], zetaGM, row, x0, -k, width);
  aw2_load_x(s[5], prof, offB, x0, -k, width);
  aw2_load_x(psiOut, prof, offP, x0, -k, width);
  aw2_wait2();
  Mul(s[2], s[2], s[3], width);
  aw2_vbar();
  Adds(s[3], s[5], 1.f, width);
  aw2_vbar();
  Mul(s[2], s[2], s[3], width);
  Mul(s[4], s[4], s[5], width);
  aw2_vbar();
  Add(s[2], s[2], s[4], width);
  aw2_vbar();
  Mul(s[2], s[2], psiOut, width);
  aw2_vbar();
  Mul(s[4], s[3], s[2], width);
  aw2_vbar();
  Muls(s[4], s[4], aw_scalar_c2(radius, k), width);
  aw2_vbar();
  Add(s[0], s[0], s[4], width);
  Sub(s[4], s[6], s[2], width);
  aw2_vbar();
  Muls(s[4], s[4], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[7], s[7], s[4], width);
  Muls(s[3], s[2], 1.f, width);
  aw2_vbar();
  aw2_load_x(s[2], psiGM, row, x0, k, width);
  aw2_load_x(s[4], psiGM, row, x0, -k, width);
  aw2_load_x(s[5], prof, offB, x0, k, width);
  aw2_load_x(psiOut, prof, offB, x0, -k, width);
  aw2_load_x(zetaOut, prof, offP, x0, k, width);
  aw2_wait2();
  Mul(s[2], s[2], zetaOut, width);
  aw2_vbar();
  Mul(s[2], s[2], s[5], width);
  aw2_load_x(s[5], prof, offP, x0, -k, width);
  aw2_wait2();
  Mul(s[4], s[4], s[5], width);
  aw2_vbar();
  Mul(s[4], s[4], psiOut, width);
  aw2_load_x(s[5], prof, offD, x0, k, width);
  aw2_load_x(psiOut, prof, offD, x0, -k, width);
  aw2_wait2();
  Mul(s[5], s[5], s[6], width);
  Mul(psiOut, psiOut, s[3], width);
  aw2_vbar();
  Add(s[2], s[2], s[5], width);
  Add(s[4], s[4], psiOut, width);
  aw2_vbar();
  Sub(s[2], s[2], s[4], width);
  aw2_vbar();
  Muls(s[2], s[2], aw_scalar_c1(radius, k), width);
  aw2_vbar();
  Add(s[1], s[1], s[2], width);
  aw2_vbar();
 }
 Muls(s[0], s[0], invh2, width);
 Muls(s[1], s[1], invh, width);
 Muls(s[7], s[7], invh, width);
 aw2_vbar();
 Sub(s[0], s[0], s[1], width);
 aw2_vbar();
 Add(sum, sum, s[0], width);
 aw2_v2m2();
 DataCopy(s[4], psiGM[at], width);
 aw2_wait2();
 Sub(s[5], s[4], s[7], width);
 aw2_vbar();
 Mul(s[5], s[5], s[8], width);
 aw2_vbar();
 Mul(psiOut, s[5], mask, width);
 Mul(s[4], u, c0, width);
 aw2_v2m2();
 DataCopy(s[5], zetaGM[at], width);
 aw2_wait2();
 Add(s[4], s[4], s[5], width);
 aw2_vbar();
 Mul(s[4], s[4], s[8], width);
 aw2_vbar();
 Mul(zetaOut, s[4], mask, width);
 aw2_vbar();
}

#include "scalar2d_dispatch.h"
