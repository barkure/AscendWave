#pragma once
#include "scalar_coeff_io.h"

constexpr int AW_PROF_UB_FLOATS = 1792;
constexpr int AW_YWIN_FLOATS = 2048;

// Load a 1D x-profile (length pitch) from GM into row 0 of `slot` (only 1 GM read!).
__aicore__ inline void aw_load_x_profile_row0(StaggeredVectors& v, int slot, GlobalTensor<float>& prof,
 int off, int pitch, int x0, int n, int offset = 0) {
 int64_t pos = int64_t(off) + x0 + offset;
 if ((pos & 7) == 0) {
  DataCopy(v.b[slot], prof[pos], n);
 } else {
  DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
  DataCopyPadExtParams<float> pad{false, 0, 0, 0};
  DataCopyPad(v.b[slot], prof[pos], p, pad);
 }
}

// Replicate row 0 (length pitch) across rows 1..rows-1 purely inside UB (zero GM reads!).
__aicore__ inline void aw_tile_x_in_ub(StaggeredVectors& v, int slot, int pitch, int rows) {
 for (int filled = 1; filled < rows; filled *= 2) {
  int chunk = (rows - filled < filled ? rows - filled : filled) * pitch;
  Muls(v.b[slot][filled * pitch], v.b[slot][0], 1.f, chunk);
  v.VBarrier();
 }
}

// Load a 1D x-profile (length pitch) tiled across `rows` consecutive rows in UB.
__aicore__ inline void aw_load_x_profile(StaggeredVectors& v, int slot, GlobalTensor<float>& prof,
 int off, int pitch, int rows, int x0, int n, int offset = 0) {
 if (rows == 1) {
  aw_load_x_profile_row0(v, slot, prof, off, pitch, x0, n, offset);
 } else {
  aw_load_x_profile_row0(v, slot, prof, off, pitch, 0, pitch, offset);
  v.WaitMte2ToV();
  aw_tile_x_in_ub(v, slot, pitch, rows);
 }
}

__aicore__ inline float aw_prof_val(LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool cached, int idx) {
 return cached ? profUB.GetValue(idx) : profGM.GetValue(idx);
}

// Fused pure-interior Z+Y second derivative for 4th-order (radius == 2):
// fires all 8 contiguous MTE2 reads back-to-back in one burst.
__aicore__ inline void aw_scalar3_fwd_interior_zy_r2(StaggeredVectors& v,
 int64_t at, int n, int stepZ, int stepY, float invz2, float invy2) {
 v.Read(3, v.f, 0, at, n, stepZ);
 v.Read(4, v.f, 0, at, n, -stepZ);
 v.Read(5, v.f, 0, at, n, 2 * stepZ);
 v.Read(6, v.f, 0, at, n, -2 * stepZ);
 v.Read(11, v.f, 0, at, n, stepY);
 v.Read(12, v.f, 0, at, n, -stepY);
 v.Read(13, v.f, 0, at, n, 2 * stepY);
 v.Read(14, v.f, 0, at, n, -2 * stepY);
 Muls(v.b[26], v.b[27], aw_scalar_c2(2, 0) * (invz2 + invy2), n);
 v.WaitMte2ToV();
 Add(v.b[3], v.b[3], v.b[4], n);
 Add(v.b[5], v.b[5], v.b[6], n);
 Add(v.b[11], v.b[11], v.b[12], n);
 Add(v.b[13], v.b[13], v.b[14], n);
 v.VBarrier();
 Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1) * invz2, n);
 Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2) * invz2, n);
 Muls(v.b[11], v.b[11], aw_scalar_c2(2, 1) * invy2, n);
 Muls(v.b[13], v.b[13], aw_scalar_c2(2, 2) * invy2, n);
 v.VBarrier();
 Add(v.b[3], v.b[3], v.b[5], n);
 Add(v.b[11], v.b[11], v.b[13], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[3], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[11], n);
 v.VBarrier();
 v.WaitVToMte2();
}

// Forward pure interior 1D second derivative along `step`, accumulated into b[26].
__aicore__ inline void aw_scalar3_fwd_interior_axis(StaggeredVectors& v,
 int64_t at, int n, int step, int radius, float invh2, bool firstAxis) {
 if (radius == 2) {
  v.Read(3, v.f, 0, at, n, step);
  v.Read(4, v.f, 0, at, n, -step);
  v.Read(5, v.f, 0, at, n, 2 * step);
  v.Read(6, v.f, 0, at, n, -2 * step);
  Muls(v.b[1], v.b[27], aw_scalar_c2(2, 0) * invh2, n);
  v.WaitMte2ToV();
  Add(v.b[3], v.b[3], v.b[4], n);
  Add(v.b[5], v.b[5], v.b[6], n);
  v.VBarrier();
  Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1) * invh2, n);
  Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2) * invh2, n);
  v.VBarrier();
  Add(v.b[3], v.b[3], v.b[5], n);
  v.VBarrier();
  if (firstAxis) {
   Add(v.b[26], v.b[1], v.b[3], n);
  } else {
   Add(v.b[1], v.b[1], v.b[3], n);
   v.VBarrier();
   Add(v.b[26], v.b[26], v.b[1], n);
  }
  v.VBarrier();
  v.WaitVToMte2();
  return;
 }
 Muls(v.b[1], v.b[27], aw_scalar_c2(radius, 0), n);
 v.VBarrier();
 for (int k = 1; k <= radius; ++k) {
  v.Read(3, v.f, 0, at, n, k * step);
  v.Read(4, v.f, 0, at, n, -k * step);
  v.WaitMte2ToV();
  Add(v.b[6], v.b[3], v.b[4], n);
  v.VBarrier();
  Muls(v.b[6], v.b[6], aw_scalar_c2(radius, k), n);
  v.VBarrier();
  Add(v.b[1], v.b[1], v.b[6], n);
  v.VBarrier();
  v.WaitVToMte2();
 }
 if (firstAxis) {
  Muls(v.b[26], v.b[1], invh2, n);
  v.VBarrier();
 } else {
  Muls(v.b[1], v.b[1], invh2, n);
  v.VBarrier();
  Add(v.b[26], v.b[26], v.b[1], n);
  v.VBarrier();
 }
}

// Forward pure interior Y second derivative directly from UB uWin (0 GM reads!), radius == 2.
__aicore__ inline void aw_scalar3_fwd_interior_y_from_win(StaggeredVectors& v,
 LocalTensor<float>& uWin, int pitch, int n, float invy2) {
 Add(v.b[3], uWin[3 * pitch], uWin[pitch], n);
 Add(v.b[5], uWin[4 * pitch], uWin[0], n);
 Muls(v.b[1], uWin[2 * pitch], aw_scalar_c2(2, 0) * invy2, n);
 v.VBarrier();
 Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1) * invy2, n);
 Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2) * invy2, n);
 v.VBarrier();
 Add(v.b[3], v.b[3], v.b[5], n);
 v.VBarrier();
 Add(v.b[1], v.b[1], v.b[3], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[1], n);
 v.VBarrier();
 v.WaitVToMte2();
}

// Forward PML axis for z or y where a, b, db are scalar constants across the tile.
__aicore__ inline void aw_scalar3_fwd_scalar_pml_axis(StaggeredVectors& v,
 GlobalTensor<float>& p, GlobalTensor<float>& z, GlobalTensor<float>& po, GlobalTensor<float>& zo,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int profBase, int axisLen, int axisLogical, int idx,
 int64_t at, int n, int step, int radius, float invh, bool firstAxis) {
 float apArr[4], amArr[4];
 for (int k = 1; k <= radius; ++k) {
  apArr[k - 1] = (idx + k < axisLogical) ? aw_prof_val(profUB, profGM, profCached, profBase + idx + k) : 0.f;
  amArr[k - 1] = (idx - k >= 0) ? aw_prof_val(profUB, profGM, profCached, profBase + idx - k) : 0.f;
 }
 float a0 = aw_prof_val(profUB, profGM, profCached, profBase + idx);
 float b0 = aw_prof_val(profUB, profGM, profCached, profBase + axisLen + idx);
 float db0 = aw_prof_val(profUB, profGM, profCached, profBase + 2 * axisLen + idx);
 float bp1 = b0 + 1.f;
 if (radius == 2) {
  v.Read(3, v.f, 0, at, n, step);
  v.Read(4, v.f, 0, at, n, -step);
  v.Read(5, v.f, 0, at, n, 2 * step);
  v.Read(6, v.f, 0, at, n, -2 * step);
  v.Read(11, p, 0, at, n, step);
  v.Read(12, p, 0, at, n, -step);
  v.Read(13, p, 0, at, n, 2 * step);
  v.Read(14, p, 0, at, n, -2 * step);
  Muls(v.b[1], v.b[27], aw_scalar_c2(2, 0), n);
  v.WaitMte2ToV();
  Sub(v.b[0], v.b[3], v.b[4], n);
  Add(v.b[3], v.b[3], v.b[4], n);
  Sub(v.b[15], v.b[5], v.b[6], n);
  Add(v.b[5], v.b[5], v.b[6], n);
  Muls(v.b[11], v.b[11], apArr[0], n);
  Muls(v.b[12], v.b[12], amArr[0], n);
  Muls(v.b[13], v.b[13], apArr[1], n);
  Muls(v.b[14], v.b[14], amArr[1], n);
  v.VBarrier();
  Muls(v.b[0], v.b[0], aw_scalar_c1(2, 1), n);
  Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1), n);
  Muls(v.b[15], v.b[15], aw_scalar_c1(2, 2), n);
  Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2), n);
  Sub(v.b[2], v.b[11], v.b[12], n);
  Sub(v.b[16], v.b[13], v.b[14], n);
  v.VBarrier();
  Add(v.b[0], v.b[0], v.b[15], n);
  Add(v.b[1], v.b[1], v.b[3], n);
  Muls(v.b[2], v.b[2], aw_scalar_c1(2, 1), n);
  Muls(v.b[16], v.b[16], aw_scalar_c1(2, 2), n);
  v.VBarrier();
  Add(v.b[1], v.b[1], v.b[5], n);
  Add(v.b[2], v.b[2], v.b[16], n);
  v.VBarrier();
  v.WaitVToMte2();
 } else {
  Duplicate(v.b[0], 0.f, n);
  Duplicate(v.b[2], 0.f, n);
  Muls(v.b[1], v.b[27], aw_scalar_c2(radius, 0), n);
  v.VBarrier();
  for (int k = 1; k <= radius; ++k) {
   v.Read(3, v.f, 0, at, n, k * step);
   v.Read(4, v.f, 0, at, n, -k * step);
   v.WaitMte2ToV();
   Sub(v.b[5], v.b[3], v.b[4], n);
   Add(v.b[6], v.b[3], v.b[4], n);
   v.VBarrier();
   v.WaitVToMte2();
   v.Read(3, p, 0, at, n, k * step);
   v.Read(4, p, 0, at, n, -k * step);
   Muls(v.b[5], v.b[5], aw_scalar_c1(radius, k), n);
   Muls(v.b[6], v.b[6], aw_scalar_c2(radius, k), n);
   v.VBarrier();
   Add(v.b[0], v.b[0], v.b[5], n);
   Add(v.b[1], v.b[1], v.b[6], n);
   v.WaitMte2ToV();
   Muls(v.b[3], v.b[3], apArr[k - 1], n);
   Muls(v.b[4], v.b[4], amArr[k - 1], n);
   v.VBarrier();
   Sub(v.b[3], v.b[3], v.b[4], n);
   v.VBarrier();
   Muls(v.b[3], v.b[3], aw_scalar_c1(radius, k), n);
   v.VBarrier();
   Add(v.b[2], v.b[2], v.b[3], n);
   v.VBarrier();
   v.WaitVToMte2();
  }
 }
 v.Read(11, z, 0, at, n);
 v.Read(12, p, 0, at, n);
 Muls(v.b[0], v.b[0], invh, n);
 Muls(v.b[1], v.b[1], invh * invh, n);
 Muls(v.b[2], v.b[2], invh, n);
 v.WaitMte2ToV();
 Muls(v.b[15], v.b[1], bp1, n);
 Muls(v.b[17], v.b[0], db0, n);
 Muls(v.b[18], v.b[0], b0, n);
 Muls(v.b[19], v.b[12], a0, n);
 v.VBarrier();
 Add(v.b[15], v.b[15], v.b[17], n);
 Add(v.b[18], v.b[18], v.b[19], n);
 v.VBarrier();
 Add(v.b[15], v.b[15], v.b[2], n);
 Mul(v.b[20], v.b[18], v.b[25], n);
 v.WaitVToMte3();
 v.Write(20, po, 0, at, n);
 Muls(v.b[18], v.b[15], b0, n);
 Muls(v.b[19], v.b[11], a0, n);
 v.VBarrier();
 Add(v.b[18], v.b[18], v.b[19], n);
 Muls(v.b[17], v.b[15], bp1, n);
 v.VBarrier();
 Mul(v.b[18], v.b[18], v.b[25], n);
 v.WaitVToMte3();
 v.Write(18, zo, 0, at, n);
 Add(v.b[17], v.b[17], v.b[19], n);
 v.VBarrier();
 if (firstAxis) {
  Muls(v.b[26], v.b[17], 1.f, n);
  v.VBarrier();
 } else {
  Add(v.b[26], v.b[26], v.b[17], n);
  v.VBarrier();
 }
 v.WaitMte3Done();
 v.WaitVToMte2();
}

// Fill a UB slot with per-row scalar profile values for `rows` consecutive rows of width `pitch`.
// Reads all scalar values from UB into registers FIRST to avoid PIPE_S <-> PIPE_V ping-pong stalls.
__aicore__ inline void aw_fill_y_profile(StaggeredVectors& v, int slot,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int base, int y, int rows, int pitch, int yLogical, int kOffset = 0) {
 float vals[32];
 int r = 0;
 while (r < rows) {
  int batch = rows - r < 32 ? (rows - r) : 32;
  for (int i = 0; i < batch; ++i) {
   int j = y + r + i + kOffset;
   vals[i] = (j >= 0 && j < yLogical) ? aw_prof_val(profUB, profGM, profCached, base + j) : 0.f;
  }
  for (int i = 0; i < batch; ++i) {
   Duplicate(v.b[slot][(r + i) * pitch], vals[i], pitch);
  }
  r += batch;
 }
}

// Forward PML axis for batched y-PML rows (rows >= 1, n = rows * pitch).
__aicore__ inline void aw_scalar3_fwd_batched_y_pml_axis(StaggeredVectors& v,
 GlobalTensor<float>& p, GlobalTensor<float>& z, GlobalTensor<float>& po, GlobalTensor<float>& zo,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int offAy, int ny, int ly, int y, int rows, int pitch,
 int64_t at, int n, int radius, float invy) {
 Duplicate(v.b[0], 0.f, n);
 Duplicate(v.b[2], 0.f, n);
 Muls(v.b[1], v.b[27], aw_scalar_c2(radius, 0), n);
 v.VBarrier();
 for (int k = 1; k <= radius; ++k) {
  v.Read(3, v.f, 0, at, n, k * pitch);
  v.Read(4, v.f, 0, at, n, -k * pitch);
  v.WaitMte2ToV();
  Sub(v.b[5], v.b[3], v.b[4], n);
  Add(v.b[6], v.b[3], v.b[4], n);
  v.VBarrier();
  v.WaitVToMte2();
  v.Read(3, p, 0, at, n, k * pitch);
  v.Read(4, p, 0, at, n, -k * pitch);
  Muls(v.b[5], v.b[5], aw_scalar_c1(radius, k), n);
  Muls(v.b[6], v.b[6], aw_scalar_c2(radius, k), n);
  v.VBarrier();
  Add(v.b[0], v.b[0], v.b[5], n);
  Add(v.b[1], v.b[1], v.b[6], n);
  v.VBarrier();
  aw_fill_y_profile(v, 5, profUB, profGM, profCached, offAy, y, rows, pitch, ly, k);
  aw_fill_y_profile(v, 6, profUB, profGM, profCached, offAy, y, rows, pitch, ly, -k);
  v.WaitMte2ToV();
  Mul(v.b[3], v.b[3], v.b[5], n);
  Mul(v.b[4], v.b[4], v.b[6], n);
  v.VBarrier();
  Sub(v.b[3], v.b[3], v.b[4], n);
  v.VBarrier();
  Muls(v.b[3], v.b[3], aw_scalar_c1(radius, k), n);
  v.VBarrier();
  Add(v.b[2], v.b[2], v.b[3], n);
  v.VBarrier();
  v.WaitVToMte2();
 }
 v.Read(11, z, 0, at, n);
 v.Read(12, p, 0, at, n);
 Muls(v.b[0], v.b[0], invy, n);
 Muls(v.b[1], v.b[1], invy * invy, n);
 Muls(v.b[2], v.b[2], invy, n);
 aw_fill_y_profile(v, 13, profUB, profGM, profCached, offAy, y, rows, pitch, ly, 0);
 aw_fill_y_profile(v, 14, profUB, profGM, profCached, offAy + ny, y, rows, pitch, ly, 0);
 aw_fill_y_profile(v, 16, profUB, profGM, profCached, offAy + 2 * ny, y, rows, pitch, ly, 0);
 v.WaitMte2ToV();
 Adds(v.b[15], v.b[14], 1.f, n);
 v.VBarrier();
 Mul(v.b[17], v.b[16], v.b[0], n);
 Mul(v.b[18], v.b[14], v.b[0], n);
 Mul(v.b[19], v.b[13], v.b[12], n);
 Mul(v.b[16], v.b[15], v.b[1], n);
 v.VBarrier();
 Add(v.b[16], v.b[16], v.b[17], n);
 Add(v.b[18], v.b[18], v.b[19], n);
 v.VBarrier();
 Add(v.b[16], v.b[16], v.b[2], n);
 Mul(v.b[20], v.b[18], v.b[25], n);
 v.WaitVToMte3();
 v.Write(20, po, 0, at, n);
 Mul(v.b[18], v.b[14], v.b[16], n);
 Mul(v.b[19], v.b[13], v.b[11], n);
 v.VBarrier();
 Add(v.b[18], v.b[18], v.b[19], n);
 Mul(v.b[17], v.b[15], v.b[16], n);
 v.VBarrier();
 Mul(v.b[18], v.b[18], v.b[25], n);
 v.WaitVToMte3();
 v.Write(18, zo, 0, at, n);
 Add(v.b[17], v.b[17], v.b[19], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[17], n);
 v.VBarrier();
 v.WaitMte3Done();
 v.WaitVToMte2();
}

// Forward Y-PML axis using UB uWin + single contiguous pYWin read (radius == 2).
// Cuts 10 GM reads + 5 serial waits down to 2 GM reads + 1 wait, with overlapped profile fill & async MTE3!
__aicore__ inline void aw_scalar3_fwd_y_pml_from_win(StaggeredVectors& v,
 LocalTensor<float>& uWin, LocalTensor<float>& pYWin,
 GlobalTensor<float>& p, GlobalTensor<float>& z, GlobalTensor<float>& po, GlobalTensor<float>& zo,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int offAy, int ny, int ly, int y, int rows, int pitch, int64_t at, int n, float invy) {
 int winN = (rows + 4) * pitch;
 DataCopy(pYWin, p[at - 2 * pitch], winN);
 v.Read(11, z, 0, at, n);

 // Overlap uWin derivatives and y-profile fills with the 2 MTE2 reads!
 Sub(v.b[0], uWin[3 * pitch], uWin[pitch], n);
 Add(v.b[1], uWin[3 * pitch], uWin[pitch], n);
 Sub(v.b[15], uWin[4 * pitch], uWin[0], n);
 Add(v.b[16], uWin[4 * pitch], uWin[0], n);
 Muls(v.b[12], uWin[2 * pitch], aw_scalar_c2(2, 0), n);
 v.VBarrier();
 Muls(v.b[0], v.b[0], aw_scalar_c1(2, 1), n);
 Muls(v.b[1], v.b[1], aw_scalar_c2(2, 1), n);
 Muls(v.b[15], v.b[15], aw_scalar_c1(2, 2), n);
 Muls(v.b[16], v.b[16], aw_scalar_c2(2, 2), n);
 v.VBarrier();
 Add(v.b[0], v.b[0], v.b[15], n);
 Add(v.b[1], v.b[1], v.b[12], n);
 v.VBarrier();
 Add(v.b[1], v.b[1], v.b[16], n);
 Muls(v.b[0], v.b[0], invy, n);
 v.VBarrier();
 Muls(v.b[1], v.b[1], invy * invy, n);

 if (rows == 1) {
  float ap1 = (y + 1 < ly) ? aw_prof_val(profUB, profGM, profCached, offAy + y + 1) : 0.f;
  float am1 = (y - 1 >= 0) ? aw_prof_val(profUB, profGM, profCached, offAy + y - 1) : 0.f;
  float ap2 = (y + 2 < ly) ? aw_prof_val(profUB, profGM, profCached, offAy + y + 2) : 0.f;
  float am2 = (y - 2 >= 0) ? aw_prof_val(profUB, profGM, profCached, offAy + y - 2) : 0.f;
  float a0 = aw_prof_val(profUB, profGM, profCached, offAy + y);
  float b0 = aw_prof_val(profUB, profGM, profCached, offAy + ny + y);
  float db0 = aw_prof_val(profUB, profGM, profCached, offAy + 2 * ny + y);
  float bp1 = b0 + 1.f;
  v.WaitMte2ToV();
  Muls(v.b[3], pYWin[3 * pitch], ap1, n);
  Muls(v.b[4], pYWin[pitch], am1, n);
  Muls(v.b[5], pYWin[4 * pitch], ap2, n);
  Muls(v.b[6], pYWin[0], am2, n);
  v.VBarrier();
  Sub(v.b[2], v.b[3], v.b[4], n);
  Sub(v.b[16], v.b[5], v.b[6], n);
  v.VBarrier();
  Muls(v.b[2], v.b[2], aw_scalar_c1(2, 1) * invy, n);
  Muls(v.b[16], v.b[16], aw_scalar_c1(2, 2) * invy, n);
  Muls(v.b[15], v.b[1], bp1, n);
  Muls(v.b[17], v.b[0], db0, n);
  Muls(v.b[18], v.b[0], b0, n);
  Muls(v.b[19], pYWin[2 * pitch], a0, n);
  v.VBarrier();
  Add(v.b[2], v.b[2], v.b[16], n);
  Add(v.b[15], v.b[15], v.b[17], n);
  Add(v.b[18], v.b[18], v.b[19], n);
  v.VBarrier();
  Add(v.b[15], v.b[15], v.b[2], n);
  Mul(v.b[20], v.b[18], v.b[25], n);
  v.WaitVToMte3();
  v.Write(20, po, 0, at, n);
  Muls(v.b[18], v.b[15], b0, n);
  Muls(v.b[19], v.b[11], a0, n);
  v.VBarrier();
  Add(v.b[18], v.b[18], v.b[19], n);
  Muls(v.b[17], v.b[15], bp1, n);
  v.VBarrier();
  Mul(v.b[18], v.b[18], v.b[25], n);
  v.WaitVToMte3();
  v.Write(18, zo, 0, at, n);
  Add(v.b[17], v.b[17], v.b[19], n);
  v.VBarrier();
  Add(v.b[26], v.b[26], v.b[17], n);
  v.VBarrier();
  v.WaitMte3Done();
  v.WaitVToMte2();
  return;
 }

 // Batched rows > 1: read y-profiles ONCE into stack arrays, direct Muls on pYWin (saves 4 full-tile Muls + 28 GetValue)!
 float ayR[24], byR[20], dbyR[20];
 if (rows <= 20) {
  for (int i = 0; i < rows + 4; ++i) {
   int j = y - 2 + i;
   ayR[i] = (j >= 0 && j < ly) ? aw_prof_val(profUB, profGM, profCached, offAy + j) : 0.f;
  }
  for (int r = 0; r < rows; ++r) {
   int j = y + r;
   byR[r] = (j >= 0 && j < ly) ? aw_prof_val(profUB, profGM, profCached, offAy + ny + j) : 0.f;
   dbyR[r] = (j >= 0 && j < ly) ? aw_prof_val(profUB, profGM, profCached, offAy + 2 * ny + j) : 0.f;
  }
  for (int r = 0; r < rows; ++r) {
   Duplicate(v.b[13][r * pitch], ayR[r + 2], pitch);
   Duplicate(v.b[14][r * pitch], byR[r], pitch);
   Duplicate(v.b[17][r * pitch], dbyR[r], pitch);
  }
  v.VBarrier();
  v.WaitMte2ToV();
  for (int r = 0; r < rows; ++r) {
   Muls(v.b[3][r * pitch], pYWin[(r + 3) * pitch], ayR[r + 3], pitch);
   Muls(v.b[4][r * pitch], pYWin[(r + 1) * pitch], ayR[r + 1], pitch);
   Muls(v.b[5][r * pitch], pYWin[(r + 4) * pitch], ayR[r + 4], pitch);
   Muls(v.b[6][r * pitch], pYWin[r * pitch], ayR[r], pitch);
  }
 } else {
  aw_fill_y_profile(v, 3, profUB, profGM, profCached, offAy, y, rows, pitch, ly, 1);
  aw_fill_y_profile(v, 4, profUB, profGM, profCached, offAy, y, rows, pitch, ly, -1);
  aw_fill_y_profile(v, 5, profUB, profGM, profCached, offAy, y, rows, pitch, ly, 2);
  aw_fill_y_profile(v, 6, profUB, profGM, profCached, offAy, y, rows, pitch, ly, -2);
  aw_fill_y_profile(v, 13, profUB, profGM, profCached, offAy, y, rows, pitch, ly, 0);
  aw_fill_y_profile(v, 14, profUB, profGM, profCached, offAy + ny, y, rows, pitch, ly, 0);
  aw_fill_y_profile(v, 17, profUB, profGM, profCached, offAy + 2 * ny, y, rows, pitch, ly, 0);
  v.VBarrier();
  v.WaitMte2ToV();
  Mul(v.b[3], pYWin[3 * pitch], v.b[3], n);
  Mul(v.b[4], pYWin[pitch], v.b[4], n);
  Mul(v.b[5], pYWin[4 * pitch], v.b[5], n);
  Mul(v.b[6], pYWin[0], v.b[6], n);
 }
 Adds(v.b[15], v.b[14], 1.f, n);
 v.VBarrier();
 Sub(v.b[2], v.b[3], v.b[4], n);
 Sub(v.b[12], v.b[5], v.b[6], n);
 Mul(v.b[17], v.b[17], v.b[0], n);
 Mul(v.b[18], v.b[14], v.b[0], n);
 Mul(v.b[19], v.b[13], pYWin[2 * pitch], n);
 Mul(v.b[16], v.b[15], v.b[1], n);
 v.VBarrier();
 Muls(v.b[2], v.b[2], aw_scalar_c1(2, 1) * invy, n);
 Muls(v.b[12], v.b[12], aw_scalar_c1(2, 2) * invy, n);
 Add(v.b[16], v.b[16], v.b[17], n);
 Add(v.b[18], v.b[18], v.b[19], n);
 v.VBarrier();
 Add(v.b[2], v.b[2], v.b[12], n);
 Mul(v.b[20], v.b[18], v.b[25], n);
 v.WaitVToMte3();
 v.Write(20, po, 0, at, n);
 v.VBarrier();
 Add(v.b[16], v.b[16], v.b[2], n);
 v.VBarrier();
 Mul(v.b[18], v.b[14], v.b[16], n);
 Mul(v.b[19], v.b[13], v.b[11], n);
 v.VBarrier();
 Add(v.b[18], v.b[18], v.b[19], n);
 Mul(v.b[17], v.b[15], v.b[16], n);
 v.VBarrier();
 Mul(v.b[18], v.b[18], v.b[25], n);
 v.WaitVToMte3();
 v.Write(18, zo, 0, at, n);
 Add(v.b[17], v.b[17], v.b[19], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[17], n);
 v.VBarrier();
 v.WaitMte3Done();
 v.WaitVToMte2();
}

// 3D scalar acoustic single forward stage using compact 2-channel material + 1D PML profiles.
extern "C" __global__ __aicore__ void aw_scalar3_stage_forward(
 GM_ADDR current, GM_ADDR previous, GM_ADDR psiZ, GM_ADDR psiY, GM_ADDR psiX, GM_ADDR zetaZ, GM_ADDR zetaY, GM_ADDR zetaX,
 GM_ADDR next, GM_ADDR psiZNew, GM_ADDR psiYNew, GM_ADDR psiXNew, GM_ADDR zetaZNew, GM_ADDR zetaYNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr, GM_ADDR history,
 int64_t count, int64_t plane, int nz, int ny, int pitch, int lz, int ly, int radius,
 int fwdLoZ, int fwdHiZ, int fwdLoY, int fwdHiY, int fwdLoX, int fwdHiX,
 int offAy, int offAx, float invz, float invy, float invx, int skipInteriorZY) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 StaggeredVectors v;
 v.Init(current, material, next, count);
 TBuf<TPosition::VECCALC> profBuf, uWinBuf, pYWinBuf, idxBuf;
 v.pipe.InitBuffer(profBuf, AW_PROF_UB_FLOATS * sizeof(float));
 v.pipe.InitBuffer(uWinBuf, AW_YWIN_FLOATS * sizeof(float));
 v.pipe.InitBuffer(pYWinBuf, AW_YWIN_FLOATS * sizeof(float));
 v.pipe.InitBuffer(idxBuf, STAGGERED_TILE * sizeof(uint32_t));
 LocalTensor<float> profUB = profBuf.Get<float>();
 LocalTensor<float> uWin = uWinBuf.Get<float>();
 LocalTensor<float> pYWin = pYWinBuf.Get<float>();
 LocalTensor<uint32_t> gatherIdx = idxBuf.Get<uint32_t>();
 if (radius == 2 && pitch <= STAGGERED_TILE) {
  aw_init_linear_gather_idx(gatherIdx, STAGGERED_TILE);
 }

 GlobalTensor<float> prev, h, prof;
 prev.SetGlobalBuffer((__gm__ float*)previous);
 prof.SetGlobalBuffer((__gm__ float*)profilesAddr);
 if (history) h.SetGlobalBuffer((__gm__ float*)history);
 GlobalTensor<float> pZ, zZ, poZ, zoZ, pY, zY, poY, zoY, pX, zX, poX, zoX;
 pZ.SetGlobalBuffer((__gm__ float*)psiZ); zZ.SetGlobalBuffer((__gm__ float*)zetaZ);
 poZ.SetGlobalBuffer((__gm__ float*)psiZNew); zoZ.SetGlobalBuffer((__gm__ float*)zetaZNew);
 pY.SetGlobalBuffer((__gm__ float*)psiY); zY.SetGlobalBuffer((__gm__ float*)zetaY);
 poY.SetGlobalBuffer((__gm__ float*)psiYNew); zoY.SetGlobalBuffer((__gm__ float*)zetaYNew);
 pX.SetGlobalBuffer((__gm__ float*)psiX); zX.SetGlobalBuffer((__gm__ float*)zetaX);
 poX.SetGlobalBuffer((__gm__ float*)psiXNew); zoX.SetGlobalBuffer((__gm__ float*)zetaXNew);

 // Cache 1D z/y profiles in UB once per kernel (eliminates uncached GM scalar reads).
 bool profCached = (offAx <= AW_PROF_UB_FLOATS);
 int padX = pitch + 16;
 int bxUbBase = (offAx + 7) & ~7;
 int dbxUbBase = bxUbBase + padX;
 bool bxUbCached = profCached && (dbxUbBase + padX <= AW_PROF_UB_FLOATS);
 if (profCached) {
  DataCopy(profUB, prof, (offAx + 7) & ~7);
 }
 if (bxUbCached) {
  DataCopyExtParams ep{1, static_cast<uint32_t>(padX * sizeof(float)), 0, 0, 0};
  DataCopyPadExtParams<float> pad{false, 0, 0, 0};
  DataCopyPad(profUB[bxUbBase], prof[offAx + padX], ep, pad);
  DataCopyPad(profUB[dbxUbBase], prof[offAx + 2 * padX], ep, pad);
 }

 int64_t shots = count / plane;
 int activeZ = lz - 2 * radius;
 if (activeZ <= 0 || ly - 2 * radius <= 0) return;
 int maxRows = pitch <= STAGGERED_TILE ? (STAGGERED_TILE / pitch) : 1;
 int lowYCount = fwdLoY > radius ? (fwdLoY - radius) : 0;
 int nLowY = lowYCount > 0 ? ((lowYCount + maxRows - 1) / maxRows) : 0;
 int midY = fwdHiY > fwdLoY ? (fwdHiY - fwdLoY) : 0;
 int nMidY = midY > 0 ? ((midY + maxRows - 1) / maxRows) : 0;
 int yEnd = ly - radius;
 int highYCount = yEnd > fwdHiY ? (yEnd - fwdHiY) : 0;
 int nHighY = highYCount > 0 ? ((highYCount + maxRows - 1) / maxRows) : 0;
 int yChunks = nLowY + nMidY + nHighY;
 int xChunks = pitch <= STAGGERED_TILE ? 1 : ((pitch + STAGGERED_TILE - 1) / STAGGERED_TILE);
 int pmlZLow = fwdLoZ > radius ? (fwdLoZ - radius) : 0;
 int intZ = fwdHiZ > fwdLoZ ? (fwdHiZ - fwdLoZ) : 0;
 int zEnd = lz - radius;
 int pmlZHigh = zEnd > fwdHiZ ? (zEnd - fwdHiZ) : 0;
 int pmlZCount = pmlZLow + pmlZHigh;
 int pmlYChunks = nLowY + nHighY;
 int64_t tasksPerShot = skipInteriorZY
  ? (int64_t(pmlZCount) * yChunks + int64_t(intZ) * pmlYChunks) * xChunks
  : (int64_t(activeZ) * yChunks) * xChunks;
 int64_t totalTasks = shots * tasksPerShot;

 int offAxData = offAx + 8;
 int offBxData = offAx + padX + 8;
 int offDbxData = offAx + 2 * padX + 8;
 int offPhysX = offAx + 3 * padX;
 int offFwdX = offPhysX + pitch;
 int stepZ = ny * pitch;
 int stepY = pitch;

 // When pitch <= TILE, cache x profiles tiled to maxRows in b[21..25, 28] ONCE per kernel!
 // Also cache ax[+/-k] in b[7..10] for radius <= 2 so the main loop does ZERO profile GM reads.
 bool xCached = (xChunks == 1);
 bool axShiftCached = xCached && (radius <= 2);
 if (xCached) {
  int maxN = maxRows * pitch;
  aw_load_x_profile_row0(v, 21, prof, offAxData, pitch, 0, pitch);
  aw_load_x_profile_row0(v, 22, prof, offBxData, pitch, 0, pitch);
  aw_load_x_profile_row0(v, 23, prof, offDbxData, pitch, 0, pitch);
  aw_load_x_profile_row0(v, 24, prof, offFwdX, pitch, 0, pitch);
  aw_load_x_profile_row0(v, 25, prof, offPhysX, pitch, 0, pitch);
  if (axShiftCached) {
   aw_load_x_profile_row0(v, 7, prof, offAxData, pitch, 0, pitch, 1);
   aw_load_x_profile_row0(v, 8, prof, offAxData, pitch, 0, pitch, -1);
   if (radius == 2) {
    aw_load_x_profile_row0(v, 9, prof, offAxData, pitch, 0, pitch, 2);
    aw_load_x_profile_row0(v, 10, prof, offAxData, pitch, 0, pitch, -2);
   }
  }
  v.WaitMte2ToV();
  if (maxRows > 1) {
   aw_tile_x_in_ub(v, 21, pitch, maxRows);
   aw_tile_x_in_ub(v, 22, pitch, maxRows);
   aw_tile_x_in_ub(v, 23, pitch, maxRows);
   aw_tile_x_in_ub(v, 24, pitch, maxRows);
   aw_tile_x_in_ub(v, 25, pitch, maxRows);
   if (axShiftCached) {
    aw_tile_x_in_ub(v, 7, pitch, maxRows);
    aw_tile_x_in_ub(v, 8, pitch, maxRows);
    if (radius == 2) {
     aw_tile_x_in_ub(v, 9, pitch, maxRows);
     aw_tile_x_in_ub(v, 10, pitch, maxRows);
    }
   }
  }
  Muls(v.b[28], v.b[24], -1.f, maxN);
  v.VBarrier();
  Adds(v.b[28], v.b[28], 1.f, maxN);
  v.VBarrier();
 } else if (profCached) {
  v.WaitMte2ToV();
 }
 if (profCached) {
  PipeBarrier<PIPE_ALL>();
 }

 int64_t pmlZTasks = int64_t(pmlZCount) * yChunks;
 for (int64_t task = int64_t(GetBlockIdx()); task < totalTasks; task += int64_t(GetBlockNum())) {
  int xChunk = static_cast<int>(task % xChunks);
  int64_t tmp = task / xChunks;
  int64_t shot = tmp / (tasksPerShot / xChunks);
  int64_t sTask = tmp % (tasksPerShot / xChunks);

  int z, yChunk;
  if (!skipInteriorZY) {
   yChunk = static_cast<int>(sTask % yChunks);
   z = radius + static_cast<int>(sTask / yChunks);
  } else if (sTask < pmlZTasks) {
   yChunk = static_cast<int>(sTask % yChunks);
   int zIdx = static_cast<int>(sTask / yChunks);
   z = zIdx < pmlZLow ? (radius + zIdx) : (fwdHiZ + (zIdx - pmlZLow));
  } else {
   int64_t rem = sTask - pmlZTasks;
   int py = static_cast<int>(rem % pmlYChunks);
   yChunk = py < nLowY ? py : (nLowY + nMidY + (py - nLowY));
   z = fwdLoZ + static_cast<int>(rem / pmlYChunks);
  }

  int y, rows;
  bool isPmlY;
  if (yChunk < nLowY) {
   y = radius + yChunk * maxRows;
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
  int x0 = xChunk * STAGGERED_TILE;
  int n = rows == 1 ? (pitch - x0 < STAGGERED_TILE ? (pitch - x0) : STAGGERED_TILE) : (rows * pitch);
  bool isPmlZ = (z < fwdLoZ || z >= fwdHiZ);
  bool isPmlX = !skipInteriorZY && !(rows == 1 && x0 >= fwdLoX && x0 + n <= fwdHiX);

  int64_t local = (int64_t(z) * ny + y) * pitch + x0;
  int64_t at = shot * plane + local;

  bool useYWin = (radius == 2) && xCached && ((rows + 4) * pitch <= AW_YWIN_FLOATS);
  if (useYWin) {
   DataCopy(uWin, v.f[at - 2 * pitch], (rows + 4) * pitch);
   v.WaitMte2ToV();
   Muls(v.b[27], uWin[2 * pitch], 1.f, n);
   v.VBarrier();
   if (!isPmlZ) {
    aw_scalar3_fwd_interior_axis(v, at, n, stepZ, 2, invz * invz, true);
   } else {
    aw_scalar3_fwd_scalar_pml_axis(v, pZ, zZ, poZ, zoZ, profUB, prof, profCached, 0, nz, lz, z, at, n, stepZ, 2, invz, true);
   }
   if (!isPmlY) {
    aw_scalar3_fwd_interior_y_from_win(v, uWin, pitch, n, invy * invy);
   } else {
    aw_scalar3_fwd_y_pml_from_win(v, uWin, pYWin, pY, zY, poY, zoY, profUB, prof, profCached, offAy, ny, ly, y, rows, pitch, at, n, invy);
   }
  } else {
   v.Read(27, v.f, 0, at, n);
   if (!xCached) {
    aw_load_x_profile(v, 25, prof, offPhysX, pitch, 1, x0, n);
   }
   v.WaitMte2ToV();

   // Axes 0 & 1: z and y
   if (!isPmlZ && !isPmlY && radius == 2) {
    aw_scalar3_fwd_interior_zy_r2(v, at, n, stepZ, stepY, invz * invz, invy * invy);
   } else {
    if (!isPmlZ) {
     aw_scalar3_fwd_interior_axis(v, at, n, stepZ, radius, invz * invz, true);
    } else {
     aw_scalar3_fwd_scalar_pml_axis(v, pZ, zZ, poZ, zoZ, profUB, prof, profCached, 0, nz, lz, z, at, n, stepZ, radius, invz, true);
    }
    if (!isPmlY) {
     aw_scalar3_fwd_interior_axis(v, at, n, stepY, radius, invy * invy, false);
    } else if (rows == 1) {
     aw_scalar3_fwd_scalar_pml_axis(v, pY, zY, poY, zoY, profUB, prof, profCached, offAy, ny, ly, y, at, n, stepY, radius, invy, false);
    } else {
     aw_scalar3_fwd_batched_y_pml_axis(v, pY, zY, poY, zoY, profUB, prof, profCached, offAy, ny, ly, y, rows, pitch, at, n, radius, invy);
    }
   }
  }

  // Axis 2: x
  if (!isPmlX) {
   if (useYWin) {
    // Pure interior X from uWin[2*pitch - 8] via UB Gather (ZERO GM reads!) + overlap v2dt2 & prev reads!
    aw_scalar_read_coeff(v, 0, 0, local, plane, n);
    v.Read(2, prev, 0, at, n);
    auto uShiftBase = uWin[2 * pitch - 8];
    Gather(v.b[3], uShiftBase, gatherIdx, 9 * 4, n);
    Gather(v.b[4], uShiftBase, gatherIdx, 7 * 4, n);
    Gather(v.b[5], uShiftBase, gatherIdx, 10 * 4, n);
    Gather(v.b[6], uShiftBase, gatherIdx, 6 * 4, n);
    Muls(v.b[1], v.b[27], aw_scalar_c2(2, 0) * (invx * invx), n);
    v.VBarrier();
    Add(v.b[3], v.b[3], v.b[4], n);
    Add(v.b[5], v.b[5], v.b[6], n);
    v.VBarrier();
    Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1) * (invx * invx), n);
    Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2) * (invx * invx), n);
    v.VBarrier();
    Add(v.b[3], v.b[3], v.b[5], n);
    v.VBarrier();
    Add(v.b[1], v.b[1], v.b[3], n);
    v.VBarrier();
    Add(v.b[26], v.b[26], v.b[1], n);
    Muls(v.b[1], v.b[27], 2.f, n);
    v.WaitMte2ToV();
    v.VBarrier();
    Mul(v.b[0], v.b[0], v.b[26], n);
    v.VBarrier();
    Add(v.b[0], v.b[0], v.b[1], n);
    v.VBarrier();
    Sub(v.b[0], v.b[0], v.b[2], n);
    v.VBarrier();
    aw_scalar_masked_store(v, v.s, 0, 25, at, n);
    if (history) {
     v.WaitVToMte2();
     aw_scalar_read_coeff(v, 0, 1, local, plane, n);
     v.WaitMte2ToV();
     Mul(v.b[0], v.b[0], v.b[26], n);
     v.VBarrier();
     aw_scalar_masked_store(v, h, 0, 25, at, n);
    }
    v.WaitVToMte2();
    continue;
   }
   aw_scalar3_fwd_interior_axis(v, at, n, 1, radius, invx * invx, false);
  } else {
   if (radius == 2 && axShiftCached && useYWin && (n + 16 <= AW_YWIN_FLOATS)) {
    // 1 single aligned read for pX[at-8 .. at+n+8] into pYWin + zX[at] into b[11].
    // u[+/-1,2] come from uWin[2*pitch-8] and pX[+/-1,2] come from pYWin via UB Gather (ZERO DataCopyPad!).
    DataCopy(pYWin, pX[at - 8], n + 16);
    v.Read(11, zX, 0, at, n);
    auto uShiftBase = uWin[2 * pitch - 8];
    Gather(v.b[3], uShiftBase, gatherIdx, 9 * 4, n);
    Gather(v.b[4], uShiftBase, gatherIdx, 7 * 4, n);
    Gather(v.b[5], uShiftBase, gatherIdx, 10 * 4, n);
    Gather(v.b[6], uShiftBase, gatherIdx, 6 * 4, n);
    Muls(v.b[1], v.b[27], aw_scalar_c2(2, 0), n);
    v.VBarrier();
    Sub(v.b[0], v.b[3], v.b[4], n);
    Add(v.b[3], v.b[3], v.b[4], n);
    Sub(v.b[15], v.b[5], v.b[6], n);
    Add(v.b[5], v.b[5], v.b[6], n);
    v.VBarrier();
    Muls(v.b[0], v.b[0], aw_scalar_c1(2, 1), n);
    Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1), n);
    Muls(v.b[15], v.b[15], aw_scalar_c1(2, 2), n);
    Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2), n);
    v.VBarrier();
    Add(v.b[0], v.b[0], v.b[15], n);
    Add(v.b[1], v.b[1], v.b[3], n);
    v.WaitMte2ToV();
    Gather(v.b[12], pYWin, gatherIdx, 9 * 4, n);
    Gather(v.b[13], pYWin, gatherIdx, 7 * 4, n);
    Gather(v.b[14], pYWin, gatherIdx, 10 * 4, n);
    Gather(v.b[16], pYWin, gatherIdx, 6 * 4, n);
    Add(v.b[1], v.b[1], v.b[5], n);
    v.VBarrier();
    Mul(v.b[12], v.b[12], v.b[7], n);
    Mul(v.b[13], v.b[13], v.b[8], n);
    Mul(v.b[14], v.b[14], v.b[9], n);
    Mul(v.b[16], v.b[16], v.b[10], n);
    Muls(v.b[0], v.b[0], invx, n);
    Muls(v.b[1], v.b[1], invx * invx, n);
    v.VBarrier();
    Sub(v.b[2], v.b[12], v.b[13], n);
    Sub(v.b[15], v.b[14], v.b[16], n);
    Adds(v.b[16], v.b[22], 1.f, n);
    v.VBarrier();
    Muls(v.b[2], v.b[2], aw_scalar_c1(2, 1) * invx, n);
    Muls(v.b[15], v.b[15], aw_scalar_c1(2, 2) * invx, n);
    v.VBarrier();
    Add(v.b[2], v.b[2], v.b[15], n);
    Mul(v.b[15], v.b[16], v.b[1], n);
    Mul(v.b[17], v.b[23], v.b[0], n);
    Mul(v.b[18], v.b[22], v.b[0], n);
    Mul(v.b[19], v.b[21], pYWin[8], n);
    v.VBarrier();
    Add(v.b[15], v.b[15], v.b[17], n);
    Add(v.b[18], v.b[18], v.b[19], n);
    v.VBarrier();
    Add(v.b[15], v.b[15], v.b[2], n);
    Mul(v.b[20], v.b[18], v.b[24], n);
    v.WaitVToMte3();
    v.Write(20, poX, 0, at, n);
    Mul(v.b[18], v.b[22], v.b[15], n);
    Mul(v.b[19], v.b[21], v.b[11], n);
    v.VBarrier();
    Add(v.b[18], v.b[18], v.b[19], n);
    Mul(v.b[17], v.b[16], v.b[15], n);
    v.VBarrier();
    Mul(v.b[18], v.b[18], v.b[24], n);
    v.WaitVToMte3();
    v.Write(18, zoX, 0, at, n);
    Add(v.b[17], v.b[17], v.b[19], n);
    v.VBarrier();
    Mul(v.b[17], v.b[17], v.b[24], n);
    Mul(v.b[1], v.b[1], v.b[28], n);
    v.VBarrier();
    Add(v.b[17], v.b[17], v.b[1], n);
    v.VBarrier();
    Add(v.b[26], v.b[26], v.b[17], n);
    v.VBarrier();
    v.WaitMte3Done();
    v.WaitVToMte2();
   } else {
    if (radius == 2 && axShiftCached) {
     v.Read(3, v.f, 0, at, n, 1);
     v.Read(4, v.f, 0, at, n, -1);
     v.Read(5, v.f, 0, at, n, 2);
     v.Read(6, v.f, 0, at, n, -2);
     v.Read(11, pX, 0, at, n, 1);
     v.Read(12, pX, 0, at, n, -1);
     v.Read(13, pX, 0, at, n, 2);
     v.Read(14, pX, 0, at, n, -2);
     Muls(v.b[1], v.b[27], aw_scalar_c2(2, 0), n);
     v.WaitMte2ToV();
     Sub(v.b[0], v.b[3], v.b[4], n);
     Add(v.b[3], v.b[3], v.b[4], n);
     Sub(v.b[15], v.b[5], v.b[6], n);
     Add(v.b[5], v.b[5], v.b[6], n);
     Mul(v.b[11], v.b[11], v.b[7], n);
     Mul(v.b[12], v.b[12], v.b[8], n);
     Mul(v.b[13], v.b[13], v.b[9], n);
     Mul(v.b[14], v.b[14], v.b[10], n);
     v.VBarrier();
     Muls(v.b[0], v.b[0], aw_scalar_c1(2, 1), n);
     Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1), n);
     Muls(v.b[15], v.b[15], aw_scalar_c1(2, 2), n);
     Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2), n);
     Sub(v.b[2], v.b[11], v.b[12], n);
     Sub(v.b[16], v.b[13], v.b[14], n);
     v.VBarrier();
     Add(v.b[0], v.b[0], v.b[15], n);
     Add(v.b[1], v.b[1], v.b[3], n);
     Muls(v.b[2], v.b[2], aw_scalar_c1(2, 1), n);
     Muls(v.b[16], v.b[16], aw_scalar_c1(2, 2), n);
     v.VBarrier();
     Add(v.b[1], v.b[1], v.b[5], n);
     Add(v.b[2], v.b[2], v.b[16], n);
     v.VBarrier();
     v.WaitVToMte2();
    } else {
     Duplicate(v.b[0], 0.f, n);
     Duplicate(v.b[2], 0.f, n);
     Muls(v.b[1], v.b[27], aw_scalar_c2(radius, 0), n);
     v.VBarrier();
     for (int k = 1; k <= radius; ++k) {
      v.Read(3, v.f, 0, at, n, k);
      v.Read(4, v.f, 0, at, n, -k);
      v.WaitMte2ToV();
      Sub(v.b[5], v.b[3], v.b[4], n);
      Add(v.b[6], v.b[3], v.b[4], n);
      v.VBarrier();
      v.WaitVToMte2();
      v.Read(3, pX, 0, at, n, k);
      v.Read(4, pX, 0, at, n, -k);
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
       aw_load_x_profile(v, 5, prof, offAxData, pitch, rows, x0, n, k);
       aw_load_x_profile(v, 6, prof, offAxData, pitch, rows, x0, n, -k);
       v.WaitMte2ToV();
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
    }
    v.Read(11, zX, 0, at, n);
    v.Read(12, pX, 0, at, n);
    if (!xCached) {
     aw_load_x_profile(v, 21, prof, offAxData, pitch, 1, x0, n);
     aw_load_x_profile(v, 22, prof, offBxData, pitch, 1, x0, n);
     aw_load_x_profile(v, 23, prof, offDbxData, pitch, 1, x0, n);
     aw_load_x_profile(v, 24, prof, offFwdX, pitch, 1, x0, n);
    }
    Muls(v.b[0], v.b[0], invx, n);
    Muls(v.b[1], v.b[1], invx * invx, n);
    Muls(v.b[2], v.b[2], invx, n);
    v.WaitMte2ToV();
    Adds(v.b[16], v.b[22], 1.f, n);
    if (!xCached) {
     Muls(v.b[28], v.b[24], -1.f, n);
     v.VBarrier();
     Adds(v.b[28], v.b[28], 1.f, n);
    }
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
    v.Write(20, poX, 0, at, n);
    Mul(v.b[18], v.b[22], v.b[15], n);
    Mul(v.b[19], v.b[21], v.b[11], n);
    v.VBarrier();
    Add(v.b[18], v.b[18], v.b[19], n);
    Mul(v.b[17], v.b[16], v.b[15], n);
    v.VBarrier();
    Mul(v.b[18], v.b[18], v.b[24], n);
    v.WaitVToMte3();
    v.Write(18, zoX, 0, at, n);
    Add(v.b[17], v.b[17], v.b[19], n);
    v.VBarrier();
    Mul(v.b[17], v.b[17], v.b[24], n);
    Mul(v.b[1], v.b[1], v.b[28], n);
    v.VBarrier();
    Add(v.b[17], v.b[17], v.b[1], n);
    v.VBarrier();
    Add(v.b[26], v.b[26], v.b[17], n);
    v.VBarrier();
    v.WaitMte3Done();
    v.WaitVToMte2();
   }
  }

  aw_scalar_read_coeff(v, 0, 0, local, plane, n);
  v.Read(2, prev, 0, at, n);
  Muls(v.b[1], v.b[27], 2.f, n);
  v.WaitMte2ToV();
  Mul(v.b[0], v.b[0], v.b[26], n);
  v.VBarrier();
  Add(v.b[0], v.b[0], v.b[1], n);
  v.VBarrier();
  Sub(v.b[0], v.b[0], v.b[2], n);
  v.VBarrier();
  aw_scalar_masked_store(v, v.s, 0, 25, at, n);
  if (history) {
   v.WaitVToMte2();
   aw_scalar_read_coeff(v, 0, 1, local, plane, n);
   v.WaitMte2ToV();
   Mul(v.b[0], v.b[0], v.b[26], n);
   v.VBarrier();
   aw_scalar_masked_store(v, h, 0, 25, at, n);
  }
  v.WaitVToMte2();
 }
}


// Adjoint pure interior 1D second derivative of (lambdaNext * v2dt2), accumulated into b[26] & b[28].
__aicore__ inline void aw_scalar3_adj_interior_axis(StaggeredVectors& v,
 int64_t at, int64_t local, int64_t plane, int n, int step, int radius, float invh2) {
 if (radius == 2) {
  v.Read(3, v.f, 0, at, n, step);
  aw_scalar_read_coeff(v, 4, 0, local, plane, n, step);
  v.Read(5, v.f, 0, at, n, -step);
  aw_scalar_read_coeff(v, 6, 0, local, plane, n, -step);
  v.Read(7, v.f, 0, at, n, 2 * step);
  aw_scalar_read_coeff(v, 8, 0, local, plane, n, 2 * step);
  v.Read(9, v.f, 0, at, n, -2 * step);
  aw_scalar_read_coeff(v, 10, 0, local, plane, n, -2 * step);
  Muls(v.b[24], v.b[27], aw_scalar_c2(2, 0) * invh2, n);
  v.WaitMte2ToV();
  Mul(v.b[3], v.b[3], v.b[4], n);
  Mul(v.b[5], v.b[5], v.b[6], n);
  Mul(v.b[7], v.b[7], v.b[8], n);
  Mul(v.b[9], v.b[9], v.b[10], n);
  v.VBarrier();
  Add(v.b[3], v.b[3], v.b[5], n);
  Add(v.b[7], v.b[7], v.b[9], n);
  v.VBarrier();
  Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1) * invh2, n);
  Muls(v.b[7], v.b[7], aw_scalar_c2(2, 2) * invh2, n);
  v.VBarrier();
  Add(v.b[3], v.b[3], v.b[7], n);
  v.VBarrier();
  Add(v.b[24], v.b[24], v.b[3], n);
  v.VBarrier();
  Add(v.b[26], v.b[26], v.b[24], n);
  Add(v.b[28], v.b[28], v.b[24], n);
  v.VBarrier();
  v.WaitVToMte2();
  return;
 }
 Muls(v.b[24], v.b[27], aw_scalar_c2(radius, 0), n);
 v.VBarrier();
 for (int k = 1; k <= radius; ++k) {
  v.Read(3, v.f, 0, at, n, k * step);
  aw_scalar_read_coeff(v, 4, 0, local, plane, n, k * step);
  v.Read(5, v.f, 0, at, n, -k * step);
  aw_scalar_read_coeff(v, 6, 0, local, plane, n, -k * step);
  v.WaitMte2ToV();
  Mul(v.b[3], v.b[3], v.b[4], n);
  Mul(v.b[5], v.b[5], v.b[6], n);
  v.VBarrier();
  Add(v.b[3], v.b[3], v.b[5], n);
  v.VBarrier();
  Muls(v.b[3], v.b[3], aw_scalar_c2(radius, k), n);
  v.VBarrier();
  Add(v.b[24], v.b[24], v.b[3], n);
  v.VBarrier();
  v.WaitVToMte2();
 }
 Muls(v.b[24], v.b[24], invh2, n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[24], n);
 Add(v.b[28], v.b[28], v.b[24], n);
 v.VBarrier();
 v.WaitVToMte2();
}

// Adjoint pure interior Y second derivative directly from UB wWin = lam * mat (0 GM reads!), radius == 2.
__aicore__ inline void aw_scalar3_adj_interior_y_from_win(StaggeredVectors& v,
 LocalTensor<float>& wWin, int pitch, int n, float invy2) {
 Add(v.b[3], wWin[3 * pitch], wWin[pitch], n);
 Add(v.b[5], wWin[4 * pitch], wWin[0], n);
 Muls(v.b[24], wWin[2 * pitch], aw_scalar_c2(2, 0) * invy2, n);
 v.VBarrier();
 Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1) * invy2, n);
 Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2) * invy2, n);
 v.VBarrier();
 Add(v.b[3], v.b[3], v.b[5], n);
 v.VBarrier();
 Add(v.b[24], v.b[24], v.b[3], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[24], n);
 Add(v.b[28], v.b[28], v.b[24], n);
 v.VBarrier();
 v.WaitVToMte2();
}

// Adjoint transpose terms for z/y axis where b, db are scalar constants at (idx + offset).
__aicore__ inline void aw_scalar3_adj_scalar_terms(StaggeredVectors& v,
 GlobalTensor<float>& psi, GlobalTensor<float>& zeta,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int profBase, int axisLen, int axisLogical, int idx, int kOffset,
 int64_t at, int64_t local, int stepOffset, int64_t plane, int n) {
 v.Read(3, v.f, 0, at, n, stepOffset);
 aw_scalar_read_coeff(v, 4, 0, local, plane, n, stepOffset);
 v.Read(7, psi, 0, at, n, stepOffset);
 v.Read(8, zeta, 0, at, n, stepOffset);
 int j = idx + kOffset;
 float bVal = (j >= 0 && j < axisLogical) ? aw_prof_val(profUB, profGM, profCached, profBase + axisLen + j) : 0.f;
 float dbVal = (j >= 0 && j < axisLogical) ? aw_prof_val(profUB, profGM, profCached, profBase + 2 * axisLen + j) : 0.f;
 float bp1 = bVal + 1.f;
 v.WaitMte2ToV();
 Mul(v.b[3], v.b[3], v.b[4], n);
 Muls(v.b[12], v.b[8], bVal, n);
 v.VBarrier();
 Muls(v.b[11], v.b[3], bp1, n);
 v.VBarrier();
 Add(v.b[11], v.b[11], v.b[12], n);
 v.VBarrier();
 Muls(v.b[2], v.b[11], 1.f, n);
 Muls(v.b[1], v.b[11], bp1, n);
 Muls(v.b[0], v.b[11], dbVal, n);
 Muls(v.b[12], v.b[7], bVal, n);
 v.VBarrier();
 Add(v.b[0], v.b[0], v.b[12], n);
 v.VBarrier();
}

 // Adjoint PML axis for z or y with scalar profile values.
 // Reuses b[27] (= lam[0]*mat[0]) for kOffset==0 and keeps p[0], z[0] in b[13], b[17].
__aicore__ inline void aw_scalar3_adj_scalar_pml_axis(StaggeredVectors& v,
 GlobalTensor<float>& p, GlobalTensor<float>& z, GlobalTensor<float>& po, GlobalTensor<float>& zo,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int profBase, int axisLen, int axisLogical, int idx,
 int64_t at, int64_t local, int64_t plane, int n, int step, int radius, float invh) {
 v.Read(13, p, 0, at, n);
 v.Read(17, z, 0, at, n);
 float b0 = aw_prof_val(profUB, profGM, profCached, profBase + axisLen + idx);
 float db0 = aw_prof_val(profUB, profGM, profCached, profBase + 2 * axisLen + idx);
 float bp10 = b0 + 1.f;
 v.WaitMte2ToV();
 Muls(v.b[11], v.b[27], bp10, n);
 Muls(v.b[12], v.b[17], b0, n);
 v.VBarrier();
 Add(v.b[11], v.b[11], v.b[12], n);
 v.VBarrier();
 Muls(v.b[1], v.b[11], bp10, n);
 Duplicate(v.b[23], 0.f, n);
 Duplicate(v.b[25], 0.f, n);
 v.VBarrier();
 Muls(v.b[24], v.b[1], aw_scalar_c2(radius, 0), n);
 v.VBarrier();
 v.WaitVToMte2();
 for (int k = 1; k <= radius; ++k) {
  // Burst all 8 reads for +k and -k in a single MTE2 wave (cuts WaitMte2ToV stalls in half!).
  int jp = idx + k;
  int jm = idx - k;
  float bp = (jp >= 0 && jp < axisLogical) ? aw_prof_val(profUB, profGM, profCached, profBase + axisLen + jp) : 0.f;
  float dbp = (jp >= 0 && jp < axisLogical) ? aw_prof_val(profUB, profGM, profCached, profBase + 2 * axisLen + jp) : 0.f;
  float bp1p = bp + 1.f;
  float bm = (jm >= 0 && jm < axisLogical) ? aw_prof_val(profUB, profGM, profCached, profBase + axisLen + jm) : 0.f;
  float dbm = (jm >= 0 && jm < axisLogical) ? aw_prof_val(profUB, profGM, profCached, profBase + 2 * axisLen + jm) : 0.f;
  float bp1m = bm + 1.f;
  v.Read(3, v.f, 0, at, n, k * step);
  aw_scalar_read_coeff(v, 4, 0, local, plane, n, k * step);
  v.Read(7, p, 0, at, n, k * step);
  v.Read(8, z, 0, at, n, k * step);
  v.Read(5, v.f, 0, at, n, -k * step);
  aw_scalar_read_coeff(v, 6, 0, local, plane, n, -k * step);
  v.Read(9, p, 0, at, n, -k * step);
  v.Read(10, z, 0, at, n, -k * step);
  v.WaitMte2ToV();
  Mul(v.b[3], v.b[3], v.b[4], n);
  Mul(v.b[5], v.b[5], v.b[6], n);
  Muls(v.b[12], v.b[8], bp, n);
  Muls(v.b[16], v.b[10], bm, n);
  v.VBarrier();
  Muls(v.b[11], v.b[3], bp1p, n);
  Muls(v.b[15], v.b[5], bp1m, n);
  v.VBarrier();
  Add(v.b[11], v.b[11], v.b[12], n);
  Add(v.b[15], v.b[15], v.b[16], n);
  v.VBarrier();
  // +k terms: b[11]=t2+, b[1]=t1+, b[0]=t0+; -k terms: b[15]=t2-, b[4]=t1-, b[6]=t0-
  Muls(v.b[1], v.b[11], bp1p, n);
  Muls(v.b[0], v.b[11], dbp, n);
  Muls(v.b[12], v.b[7], bp, n);
  Muls(v.b[4], v.b[15], bp1m, n);
  Muls(v.b[6], v.b[15], dbm, n);
  Muls(v.b[16], v.b[9], bm, n);
  v.VBarrier();
  Add(v.b[0], v.b[0], v.b[12], n);
  Add(v.b[6], v.b[6], v.b[16], n);
  Add(v.b[1], v.b[1], v.b[4], n);
  Sub(v.b[2], v.b[11], v.b[15], n);
  v.VBarrier();
  Sub(v.b[0], v.b[0], v.b[6], n);
  v.VBarrier();
  Muls(v.b[0], v.b[0], aw_scalar_c1(radius, k), n);
  Muls(v.b[1], v.b[1], aw_scalar_c2(radius, k), n);
  Muls(v.b[2], v.b[2], aw_scalar_c1(radius, k), n);
  v.VBarrier();
  Add(v.b[23], v.b[23], v.b[0], n);
  Add(v.b[24], v.b[24], v.b[1], n);
  Add(v.b[25], v.b[25], v.b[2], n);
  v.VBarrier();
  v.WaitVToMte2();
 }
 Muls(v.b[23], v.b[23], invh, n);
 Muls(v.b[24], v.b[24], invh * invh, n);
 Muls(v.b[25], v.b[25], invh, n);
 float a0 = aw_prof_val(profUB, profGM, profCached, profBase + idx);
 v.VBarrier();
 Sub(v.b[24], v.b[24], v.b[23], n);
 Sub(v.b[18], v.b[13], v.b[25], n);
 Add(v.b[14], v.b[27], v.b[17], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[24], n);
 Add(v.b[28], v.b[28], v.b[24], n);
 Muls(v.b[18], v.b[18], a0, n);
 Muls(v.b[14], v.b[14], a0, n);
 v.VBarrier();
 Mul(v.b[20], v.b[18], v.b[22], n);
 Mul(v.b[18], v.b[14], v.b[22], n);
 v.WaitVToMte3();
 v.Write(20, po, 0, at, n);
 v.Write(18, zo, 0, at, n);
 v.WaitMte3Done();
 v.WaitVToMte2();
}

// Adjoint transpose terms for batched y-PML rows (rows > 1, n = rows * pitch).
__aicore__ inline void aw_scalar3_adj_batched_y_terms(StaggeredVectors& v,
 GlobalTensor<float>& psi, GlobalTensor<float>& zeta,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int offAy, int ny, int ly, int y, int rows, int pitch, int kOffset,
 int64_t at, int64_t local, int stepOffset, int64_t plane, int n) {
 v.Read(3, v.f, 0, at, n, stepOffset);
 aw_scalar_read_coeff(v, 4, 0, local, plane, n, stepOffset);
 v.Read(7, psi, 0, at, n, stepOffset);
 v.Read(8, zeta, 0, at, n, stepOffset);
 aw_fill_y_profile(v, 5, profUB, profGM, profCached, offAy + ny, y, rows, pitch, ly, kOffset);
 aw_fill_y_profile(v, 6, profUB, profGM, profCached, offAy + 2 * ny, y, rows, pitch, ly, kOffset);
 v.WaitMte2ToV();
 Mul(v.b[3], v.b[3], v.b[4], n);
 Adds(v.b[10], v.b[5], 1.f, n);
 v.VBarrier();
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
}

// Adjoint PML axis for batched y-PML rows (rows > 1, n = rows * pitch).
__aicore__ inline void aw_scalar3_adj_batched_y_pml_axis(StaggeredVectors& v,
 GlobalTensor<float>& p, GlobalTensor<float>& z, GlobalTensor<float>& po, GlobalTensor<float>& zo,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int offAy, int ny, int ly, int y, int rows, int pitch,
 int64_t at, int64_t local, int64_t plane, int n, int radius, float invy) {
 aw_scalar3_adj_batched_y_terms(v, p, z, profUB, profGM, profCached, offAy, ny, ly, y, rows, pitch, 0, at, local, 0, plane, n);
 Muls(v.b[24], v.b[1], aw_scalar_c2(radius, 0), n);
 Duplicate(v.b[23], 0.f, n);
 Duplicate(v.b[25], 0.f, n);
 v.VBarrier();
 v.WaitVToMte2();
 for (int k = 1; k <= radius; ++k) {
  aw_scalar3_adj_batched_y_terms(v, p, z, profUB, profGM, profCached, offAy, ny, ly, y, rows, pitch, k, at, local, k * pitch, plane, n);
  Muls(v.b[14], v.b[0], 1.f, n);
  Muls(v.b[15], v.b[1], 1.f, n);
  Muls(v.b[16], v.b[2], 1.f, n);
  v.VBarrier();
  v.WaitVToMte2();
  aw_scalar3_adj_batched_y_terms(v, p, z, profUB, profGM, profCached, offAy, ny, ly, y, rows, pitch, -k, at, local, -k * pitch, plane, n);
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
  v.VBarrier();
  v.WaitVToMte2();
 }
 v.Read(15, p, 0, at, n);
 v.Read(16, z, 0, at, n);
 aw_fill_y_profile(v, 14, profUB, profGM, profCached, offAy, y, rows, pitch, ly, 0);
 Muls(v.b[23], v.b[23], invy, n);
 Muls(v.b[24], v.b[24], invy * invy, n);
 Muls(v.b[25], v.b[25], invy, n);
 v.VBarrier();
 Sub(v.b[24], v.b[24], v.b[23], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[24], n);
 Add(v.b[28], v.b[28], v.b[24], n);
 v.WaitMte2ToV();
 Sub(v.b[18], v.b[15], v.b[25], n);
 v.VBarrier();
 Mul(v.b[18], v.b[18], v.b[14], n);
 v.VBarrier();
 aw_scalar_masked_store(v, po, 18, 22, at, n);
 Add(v.b[18], v.b[27], v.b[16], n);
 v.VBarrier();
 Mul(v.b[18], v.b[18], v.b[14], n);
 v.VBarrier();
 aw_scalar_masked_store(v, zo, 18, 22, at, n);
 v.WaitVToMte2();
}

// Adjoint Y-PML transpose term from UB windows (wWin, pYWin, zYWin) -- ZERO GM reads!
__aicore__ inline void aw_scalar3_adj_y_win_term(StaggeredVectors& v,
 LocalTensor<float>& wWin, LocalTensor<float>& pYWin, LocalTensor<float>& zYWin,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int offAy, int ny, int ly, int y, int rows, int pitch, int kOffset, int n) {
 int rOff = (2 + kOffset) * pitch;
 if (rows == 1) {
  int j = y + kOffset;
  float bVal = (j >= 0 && j < ly) ? aw_prof_val(profUB, profGM, profCached, offAy + ny + j) : 0.f;
  float dbVal = (j >= 0 && j < ly) ? aw_prof_val(profUB, profGM, profCached, offAy + 2 * ny + j) : 0.f;
  float bp1 = bVal + 1.f;
  Muls(v.b[11], wWin[rOff], bp1, n);
  Muls(v.b[12], zYWin[rOff], bVal, n);
  v.VBarrier();
  Add(v.b[11], v.b[11], v.b[12], n);
  v.VBarrier();
  Muls(v.b[2], v.b[11], 1.f, n);
  Muls(v.b[1], v.b[11], bp1, n);
  Muls(v.b[0], v.b[11], dbVal, n);
  Muls(v.b[12], pYWin[rOff], bVal, n);
  v.VBarrier();
  Add(v.b[0], v.b[0], v.b[12], n);
  v.VBarrier();
  return;
 }
 aw_fill_y_profile(v, 5, profUB, profGM, profCached, offAy + ny, y, rows, pitch, ly, kOffset);
 aw_fill_y_profile(v, 6, profUB, profGM, profCached, offAy + 2 * ny, y, rows, pitch, ly, kOffset);
 v.VBarrier();
 Adds(v.b[10], v.b[5], 1.f, n);
 v.VBarrier();
 Mul(v.b[11], v.b[10], wWin[rOff], n);
 Mul(v.b[12], v.b[5], zYWin[rOff], n);
 v.VBarrier();
 Add(v.b[11], v.b[11], v.b[12], n);
 v.VBarrier();
 Muls(v.b[2], v.b[11], 1.f, n);
 Mul(v.b[1], v.b[10], v.b[11], n);
 v.VBarrier();
 Mul(v.b[0], v.b[6], v.b[2], n);
 Mul(v.b[12], v.b[5], pYWin[rOff], n);
 v.VBarrier();
 Add(v.b[0], v.b[0], v.b[12], n);
 v.VBarrier();
}

// Adjoint Y-PML axis using UB windows (wWin, pYWin, zYWin), radius == 2.
// Cuts 22 GM reads + 6 serial waits down to 2 GM reads + 1 wait, with async MTE3 poY/zoY writes!
__aicore__ inline void aw_scalar3_adj_y_pml_from_win(StaggeredVectors& v,
 LocalTensor<float>& wWin, LocalTensor<float>& pYWin, LocalTensor<float>& zYWin,
 GlobalTensor<float>& p, GlobalTensor<float>& z, GlobalTensor<float>& po, GlobalTensor<float>& zo,
 LocalTensor<float>& profUB, GlobalTensor<float>& profGM, bool profCached,
 int offAy, int ny, int ly, int y, int rows, int pitch, int64_t at, int n, float invy) {
 int winN = (rows + 4) * pitch;
 DataCopy(pYWin, p[at - 2 * pitch], winN);
 DataCopy(zYWin, z[at - 2 * pitch], winN);
 v.WaitMte2ToV();

 aw_scalar3_adj_y_win_term(v, wWin, pYWin, zYWin, profUB, profGM, profCached, offAy, ny, ly, y, rows, pitch, 0, n);
 Muls(v.b[24], v.b[1], aw_scalar_c2(2, 0), n);
 Duplicate(v.b[23], 0.f, n);
 Duplicate(v.b[25], 0.f, n);
 v.VBarrier();
 for (int k = 1; k <= 2; ++k) {
  aw_scalar3_adj_y_win_term(v, wWin, pYWin, zYWin, profUB, profGM, profCached, offAy, ny, ly, y, rows, pitch, k, n);
  Muls(v.b[14], v.b[0], 1.f, n);
  Muls(v.b[15], v.b[1], 1.f, n);
  Muls(v.b[16], v.b[2], 1.f, n);
  v.VBarrier();
  aw_scalar3_adj_y_win_term(v, wWin, pYWin, zYWin, profUB, profGM, profCached, offAy, ny, ly, y, rows, pitch, -k, n);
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
  v.VBarrier();
 }
 Muls(v.b[23], v.b[23], invy, n);
 Muls(v.b[24], v.b[24], invy * invy, n);
 Muls(v.b[25], v.b[25], invy, n);
 v.VBarrier();
 Sub(v.b[24], v.b[24], v.b[23], n);
 Sub(v.b[18], pYWin[2 * pitch], v.b[25], n);
 Add(v.b[17], v.b[27], zYWin[2 * pitch], n);
 v.VBarrier();
 Add(v.b[26], v.b[26], v.b[24], n);
 Add(v.b[28], v.b[28], v.b[24], n);
 if (rows == 1) {
  float a0 = aw_prof_val(profUB, profGM, profCached, offAy + y);
  Muls(v.b[18], v.b[18], a0, n);
  Muls(v.b[17], v.b[17], a0, n);
 } else {
  aw_fill_y_profile(v, 14, profUB, profGM, profCached, offAy, y, rows, pitch, ly, 0);
  v.VBarrier();
  Mul(v.b[18], v.b[18], v.b[14], n);
  Mul(v.b[17], v.b[17], v.b[14], n);
 }
 v.VBarrier();
 Mul(v.b[20], v.b[18], v.b[22], n);
 Mul(v.b[18], v.b[17], v.b[22], n);
 v.WaitVToMte3();
 v.Write(20, po, 0, at, n);
 v.Write(18, zo, 0, at, n);
 v.WaitMte3Done();
 v.WaitVToMte2();
}

// Adjoint transpose terms for x axis using padded 1D bx, dbx profiles.
// Fires all 6 GM reads back-to-back before a single WaitMte2ToV(), then tiles bx/dbx in UB.
__aicore__ inline void aw_scalar3_adj_x_terms(StaggeredVectors& v,
 GlobalTensor<float>& psi, GlobalTensor<float>& zeta, GlobalTensor<float>& prof,
 int offBxData, int offDbxData, int pitch, int rows, int x0,
 int64_t at, int64_t local, int offset, int64_t plane, int n) {
 v.Read(3, v.f, 0, at, n, offset);
 aw_scalar_read_coeff(v, 4, 0, local, plane, n, offset);
 v.Read(7, psi, 0, at, n, offset);
 v.Read(8, zeta, 0, at, n, offset);
 if (rows == 1) {
  aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, x0, n, offset);
  aw_load_x_profile_row0(v, 6, prof, offDbxData, pitch, x0, n, offset);
 } else {
  aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, 0, pitch, offset);
  aw_load_x_profile_row0(v, 6, prof, offDbxData, pitch, 0, pitch, offset);
 }
 v.WaitMte2ToV();
 if (rows > 1) {
  aw_tile_x_in_ub(v, 5, pitch, rows);
  aw_tile_x_in_ub(v, 6, pitch, rows);
 }
 Mul(v.b[3], v.b[3], v.b[4], n);
 Adds(v.b[10], v.b[5], 1.f, n);
 v.VBarrier();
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
}

// One complete adjoint step using compact 2-channel material + 1D PML profiles.
extern "C" __global__ __aicore__ void aw_scalar3_stage_adjoint(
 GM_ADDR lambdaNext, GM_ADDR lambdaNext2, GM_ADDR psiZ, GM_ADDR psiY, GM_ADDR psiX, GM_ADDR zetaZ, GM_ADDR zetaY, GM_ADDR zetaX,
 GM_ADDR lambdaCurrent, GM_ADDR psiZNew, GM_ADDR psiYNew, GM_ADDR psiXNew, GM_ADDR zetaZNew, GM_ADDR zetaYNew, GM_ADDR zetaXNew,
 GM_ADDR material, GM_ADDR profilesAddr, GM_ADDR history, GM_ADDR gradient,
 int64_t count, int64_t plane, int nz, int ny, int pitch, int lz, int ly, int radius,
 int bwdLoZ, int bwdHiZ, int bwdLoY, int bwdHiY, int bwdLoX, int bwdHiX,
 int offAy, int offAx, float invz, float invy, float invx, float scale, int skipInteriorZY) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 StaggeredVectors v;
 v.Init(lambdaNext, material, lambdaCurrent, count);
 TBuf<TPosition::VECCALC> profBuf, wWinBuf, pYWinBuf, zYWinBuf, lam0Buf, idxBuf;
 v.pipe.InitBuffer(profBuf, AW_PROF_UB_FLOATS * sizeof(float));
 v.pipe.InitBuffer(wWinBuf, AW_YWIN_FLOATS * sizeof(float));
 v.pipe.InitBuffer(pYWinBuf, AW_YWIN_FLOATS * sizeof(float));
 v.pipe.InitBuffer(zYWinBuf, AW_YWIN_FLOATS * sizeof(float));
 v.pipe.InitBuffer(lam0Buf, STAGGERED_TILE * sizeof(float));
 v.pipe.InitBuffer(idxBuf, STAGGERED_TILE * sizeof(uint32_t));
 LocalTensor<float> profUB = profBuf.Get<float>();
 LocalTensor<float> wWin = wWinBuf.Get<float>();
 LocalTensor<float> pYWin = pYWinBuf.Get<float>();
 LocalTensor<float> zYWin = zYWinBuf.Get<float>();
 LocalTensor<float> lam0 = lam0Buf.Get<float>();
 LocalTensor<uint32_t> gatherIdx = idxBuf.Get<uint32_t>();
 if (radius == 2 && pitch <= STAGGERED_TILE) {
  aw_init_linear_gather_idx(gatherIdx, STAGGERED_TILE);
 }

 GlobalTensor<float> prev, h, g, prof;
 prev.SetGlobalBuffer((__gm__ float*)lambdaNext2);
 prof.SetGlobalBuffer((__gm__ float*)profilesAddr);
 if (history) {
  h.SetGlobalBuffer((__gm__ float*)history);
  g.SetGlobalBuffer((__gm__ float*)gradient);
 }
 GlobalTensor<float> pZ, zZ, poZ, zoZ, pY, zY, poY, zoY, pX, zX, poX, zoX;
 pZ.SetGlobalBuffer((__gm__ float*)psiZ); zZ.SetGlobalBuffer((__gm__ float*)zetaZ);
 poZ.SetGlobalBuffer((__gm__ float*)psiZNew); zoZ.SetGlobalBuffer((__gm__ float*)zetaZNew);
 pY.SetGlobalBuffer((__gm__ float*)psiY); zY.SetGlobalBuffer((__gm__ float*)zetaY);
 poY.SetGlobalBuffer((__gm__ float*)psiYNew); zoY.SetGlobalBuffer((__gm__ float*)zetaYNew);
 pX.SetGlobalBuffer((__gm__ float*)psiX); zX.SetGlobalBuffer((__gm__ float*)zetaX);
 poX.SetGlobalBuffer((__gm__ float*)psiXNew); zoX.SetGlobalBuffer((__gm__ float*)zetaXNew);

 bool profCached = (offAx <= AW_PROF_UB_FLOATS);
 int padX = pitch + 16;
 int bxUbBase = (offAx + 7) & ~7;
 int dbxUbBase = bxUbBase + padX;
 bool bxUbCached = profCached && (dbxUbBase + padX <= AW_PROF_UB_FLOATS);
 if (profCached) {
  DataCopy(profUB, prof, (offAx + 7) & ~7);
 }
 if (bxUbCached) {
  DataCopyExtParams ep{1, static_cast<uint32_t>(padX * sizeof(float)), 0, 0, 0};
  DataCopyPadExtParams<float> pad{false, 0, 0, 0};
  DataCopyPad(profUB[bxUbBase], prof[offAx + padX], ep, pad);
  DataCopyPad(profUB[dbxUbBase], prof[offAx + 2 * padX], ep, pad);
 }

 int64_t shots = count / plane;
 int activeZ = lz - 2 * radius;
 if (activeZ <= 0 || ly - 2 * radius <= 0) return;
 int maxRows = pitch <= STAGGERED_TILE ? (STAGGERED_TILE / pitch) : 1;
 int lowYCount = bwdLoY > radius ? (bwdLoY - radius) : 0;
 int nLowY = lowYCount > 0 ? ((lowYCount + maxRows - 1) / maxRows) : 0;
 int midY = bwdHiY > bwdLoY ? (bwdHiY - bwdLoY) : 0;
 int nMidY = midY > 0 ? ((midY + maxRows - 1) / maxRows) : 0;
 int yEnd = ly - radius;
 int highYCount = yEnd > bwdHiY ? (yEnd - bwdHiY) : 0;
 int nHighY = highYCount > 0 ? ((highYCount + maxRows - 1) / maxRows) : 0;
 int yChunks = nLowY + nMidY + nHighY;
 int xChunks = pitch <= STAGGERED_TILE ? 1 : ((pitch + STAGGERED_TILE - 1) / STAGGERED_TILE);
 int pmlZLow = bwdLoZ > radius ? (bwdLoZ - radius) : 0;
 int intZ = bwdHiZ > bwdLoZ ? (bwdHiZ - bwdLoZ) : 0;
 int zEnd = lz - radius;
 int pmlZHigh = zEnd > bwdHiZ ? (zEnd - bwdHiZ) : 0;
 int pmlZCount = pmlZLow + pmlZHigh;
 int pmlYChunks = nLowY + nHighY;
 int64_t tasksPerShot = skipInteriorZY
  ? (int64_t(pmlZCount) * yChunks + int64_t(intZ) * pmlYChunks) * xChunks
  : (int64_t(activeZ) * yChunks) * xChunks;
 int64_t totalTasks = shots * tasksPerShot;

 int offAxData = offAx + 8;
 int offBxData = offAx + padX + 8;
 int offDbxData = offAx + 2 * padX + 8;
 int offPhysX = offAx + 3 * padX;
 int offBwdX = offPhysX + 2 * pitch;
 int stepZ = ny * pitch;
 int stepY = pitch;

 bool xCached = (xChunks == 1);
 if (xCached) {
  aw_load_x_profile_row0(v, 21, prof, offAxData, pitch, 0, pitch);
  aw_load_x_profile_row0(v, 22, prof, offPhysX, pitch, 0, pitch);
  aw_load_x_profile_row0(v, 19, prof, offBwdX, pitch, 0, pitch);
  v.WaitMte2ToV();
  if (maxRows > 1) {
   aw_tile_x_in_ub(v, 21, pitch, maxRows);
   aw_tile_x_in_ub(v, 22, pitch, maxRows);
   aw_tile_x_in_ub(v, 19, pitch, maxRows);
  }
 } else if (profCached) {
  v.WaitMte2ToV();
 }
 if (profCached) {
  PipeBarrier<PIPE_ALL>();
 }

 int64_t pmlZTasks = int64_t(pmlZCount) * yChunks;
 for (int64_t task = int64_t(GetBlockIdx()); task < totalTasks; task += int64_t(GetBlockNum())) {
  int xChunk = static_cast<int>(task % xChunks);
  int64_t tmp = task / xChunks;
  int64_t shot = tmp / (tasksPerShot / xChunks);
  int64_t sTask = tmp % (tasksPerShot / xChunks);

  int z, yChunk;
  if (!skipInteriorZY) {
   yChunk = static_cast<int>(sTask % yChunks);
   z = radius + static_cast<int>(sTask / yChunks);
  } else if (sTask < pmlZTasks) {
   yChunk = static_cast<int>(sTask % yChunks);
   int zIdx = static_cast<int>(sTask / yChunks);
   z = zIdx < pmlZLow ? (radius + zIdx) : (bwdHiZ + (zIdx - pmlZLow));
  } else {
   int64_t rem = sTask - pmlZTasks;
   int py = static_cast<int>(rem % pmlYChunks);
   yChunk = py < nLowY ? py : (nLowY + nMidY + (py - nLowY));
   z = bwdLoZ + static_cast<int>(rem / pmlYChunks);
  }

  int y, rows;
  bool isPmlY;
  if (yChunk < nLowY) {
   y = radius + yChunk * maxRows;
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
  int x0 = xChunk * STAGGERED_TILE;
  int n = rows == 1 ? (pitch - x0 < STAGGERED_TILE ? (pitch - x0) : STAGGERED_TILE) : (rows * pitch);
  bool isPmlZ = (z < bwdLoZ || z >= bwdHiZ);
  bool isPmlX = !skipInteriorZY && !(rows == 1 && x0 >= bwdLoX && x0 + n <= bwdHiX);

  int64_t local = (int64_t(z) * ny + y) * pitch + x0;
  int64_t at = shot * plane + local;

  bool useYWin = (radius == 2) && xCached && ((rows + 4) * pitch <= AW_YWIN_FLOATS);
  Duplicate(v.b[26], 0.f, n);
  if (useYWin) {
   int winN = (rows + 4) * pitch;
   DataCopy(pYWin, v.f[at - 2 * pitch], winN);
   DataCopy(wWin, v.c[local - 2 * pitch], winN);
   v.WaitMte2ToV();
   Muls(lam0, pYWin[2 * pitch], 1.f, n);
   Muls(v.b[28], pYWin[2 * pitch], 2.f, n);
   Mul(wWin, pYWin, wWin, winN);
   v.VBarrier();
   Muls(v.b[27], wWin[2 * pitch], 1.f, n);
   v.VBarrier();
   v.WaitVToMte2();
  } else {
   v.Read(28, v.f, 0, at, n);
   aw_scalar_read_coeff(v, 27, 0, local, plane, n);
   if (!xCached) {
    aw_load_x_profile(v, 22, prof, offPhysX, pitch, 1, x0, n);
   }
   v.WaitMte2ToV();
   Muls(lam0, v.b[28], 1.f, n);
   Mul(v.b[27], v.b[28], v.b[27], n);
   Muls(v.b[28], v.b[28], 2.f, n);
   v.VBarrier();
   v.WaitVToMte2();
  }

  // Axis 0: z
  if (!isPmlZ) {
   aw_scalar3_adj_interior_axis(v, at, local, plane, n, stepZ, radius, invz * invz);
  } else {
   aw_scalar3_adj_scalar_pml_axis(v, pZ, zZ, poZ, zoZ, profUB, prof, profCached, 0, nz, lz, z, at, local, plane, n, stepZ, radius, invz);
  }

  // Axis 1: y
  if (useYWin) {
   if (!isPmlY) {
    aw_scalar3_adj_interior_y_from_win(v, wWin, pitch, n, invy * invy);
   } else {
    aw_scalar3_adj_y_pml_from_win(v, wWin, pYWin, zYWin, pY, zY, poY, zoY, profUB, prof, profCached, offAy, ny, ly, y, rows, pitch, at, n, invy);
   }
  } else {
   if (!isPmlY) {
    aw_scalar3_adj_interior_axis(v, at, local, plane, n, stepY, radius, invy * invy);
   } else if (rows == 1) {
    aw_scalar3_adj_scalar_pml_axis(v, pY, zY, poY, zoY, profUB, prof, profCached, offAy, ny, ly, y, at, local, plane, n, stepY, radius, invy);
   } else {
    aw_scalar3_adj_batched_y_pml_axis(v, pY, zY, poY, zoY, profUB, prof, profCached, offAy, ny, ly, y, rows, pitch, at, local, plane, n, radius, invy);
   }
  }

  // Axis 2: x
  if (!isPmlX) {
   if (useYWin) {
    // Pure interior X adjoint from wWin[2*pitch - 8] via UB Gather (eliminates 8 DataCopyPad reads + 4 Muls!)
    // Overlap prev read with Gather + reduction!
    v.Read(1, prev, 0, at, n);
    auto wShiftBase = wWin[2 * pitch - 8];
    Gather(v.b[3], wShiftBase, gatherIdx, 9 * 4, n);
    Gather(v.b[4], wShiftBase, gatherIdx, 7 * 4, n);
    Gather(v.b[5], wShiftBase, gatherIdx, 10 * 4, n);
    Gather(v.b[6], wShiftBase, gatherIdx, 6 * 4, n);
    Muls(v.b[24], v.b[27], aw_scalar_c2(2, 0) * (invx * invx), n);
    v.VBarrier();
    Add(v.b[3], v.b[3], v.b[4], n);
    Add(v.b[5], v.b[5], v.b[6], n);
    v.VBarrier();
    Muls(v.b[3], v.b[3], aw_scalar_c2(2, 1) * (invx * invx), n);
    Muls(v.b[5], v.b[5], aw_scalar_c2(2, 2) * (invx * invx), n);
    v.VBarrier();
    Add(v.b[3], v.b[3], v.b[5], n);
    v.VBarrier();
    Add(v.b[24], v.b[24], v.b[3], n);
    v.VBarrier();
    Add(v.b[28], v.b[28], v.b[24], n);
    v.WaitMte2ToV();
    v.VBarrier();
    Sub(v.b[28], v.b[28], v.b[1], n);
    v.VBarrier();
    aw_scalar_masked_store(v, v.s, 28, 22, at, n);
    if (history) {
     v.WaitVToMte2();
     v.Read(1, h, 0, at, n);
     v.Read(2, g, 0, at, n);
     v.WaitMte2ToV();
     Mul(v.b[0], lam0, v.b[1], n);
     v.VBarrier();
     Muls(v.b[0], v.b[0], scale, n);
     v.VBarrier();
     Add(v.b[0], v.b[0], v.b[2], n);
     v.VBarrier();
     aw_scalar_masked_store(v, g, 0, 22, at, n);
    }
    v.WaitVToMte2();
    continue;
   }
   aw_scalar3_adj_interior_axis(v, at, local, plane, n, 1, radius, invx * invx);
  } else if (useYWin && (n + 16 <= AW_YWIN_FLOATS)) {
   // Fast UB Gather path (radius == 2): load pXWin and zXWin ONCE (2 aligned reads instead of 18 DataCopyPad reads!),
   // and gather (lam*mat)[+/-1,2] straight from wWin[2*pitch - 8] (eliminates 8 DataCopyPad reads + 4 Muls!).
   DataCopy(pYWin, pX[at - 8], n + 16);
   DataCopy(zYWin, zX[at - 8], n + 16);
   if (!bxUbCached) {
    if (rows == 1) {
     aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, x0, n, 0);
    } else {
     aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, 0, pitch, 0);
    }
   }
   Duplicate(v.b[23], 0.f, n);
   Duplicate(v.b[25], 0.f, n);
   if (bxUbCached) {
    Muls(v.b[5], profUB[bxUbBase + 8], 1.f, pitch);
    v.VBarrier();
    if (rows > 1) {
     aw_tile_x_in_ub(v, 5, pitch, rows);
    }
    Adds(v.b[10], v.b[5], 1.f, n);
    v.VBarrier();
    Mul(v.b[11], v.b[10], v.b[27], n);
    v.WaitMte2ToV();
    Mul(v.b[12], v.b[5], zYWin[8], n);
   } else {
    v.WaitMte2ToV();
    if (rows > 1) {
     aw_tile_x_in_ub(v, 5, pitch, rows);
    }
    Adds(v.b[10], v.b[5], 1.f, n);
    v.VBarrier();
    Mul(v.b[11], v.b[10], v.b[27], n);
    Mul(v.b[12], v.b[5], zYWin[8], n);
   }
   v.VBarrier();
   Add(v.b[11], v.b[11], v.b[12], n);
   v.VBarrier();
   Mul(v.b[1], v.b[10], v.b[11], n);
   v.VBarrier();
   Muls(v.b[24], v.b[1], aw_scalar_c2(2, 0), n);
   v.VBarrier();
   if (!bxUbCached) {
    v.WaitVToMte2();
   }
   auto wShiftBase = wWin[2 * pitch - 8];
   for (int k = 1; k <= 2; ++k) {
    for (int side = 0; side < 2; ++side) {
     int kOff = side == 0 ? k : -k;
     uint32_t baseB = static_cast<uint32_t>((8 + kOff) * 4);
     if (bxUbCached) {
      Gather(v.b[5], profUB[bxUbBase], gatherIdx, baseB, pitch);
      Gather(v.b[6], profUB[dbxUbBase], gatherIdx, baseB, pitch);
      Gather(v.b[3], wShiftBase, gatherIdx, baseB, n);
      Gather(v.b[7], pYWin, gatherIdx, baseB, n);
      Gather(v.b[8], zYWin, gatherIdx, baseB, n);
      v.VBarrier();
     } else {
      if (rows == 1) {
       aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, x0, n, kOff);
       aw_load_x_profile_row0(v, 6, prof, offDbxData, pitch, x0, n, kOff);
      } else {
       aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, 0, pitch, kOff);
       aw_load_x_profile_row0(v, 6, prof, offDbxData, pitch, 0, pitch, kOff);
      }
      Gather(v.b[3], wShiftBase, gatherIdx, baseB, n);
      Gather(v.b[7], pYWin, gatherIdx, baseB, n);
      Gather(v.b[8], zYWin, gatherIdx, baseB, n);
      v.WaitMte2ToV();
     }
     if (rows > 1) {
      aw_tile_x_in_ub(v, 5, pitch, rows);
      aw_tile_x_in_ub(v, 6, pitch, rows);
     }
     Adds(v.b[10], v.b[5], 1.f, n);
     v.VBarrier();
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
     if (side == 0) {
      Muls(v.b[14], v.b[0], 1.f, n);
      Muls(v.b[15], v.b[1], 1.f, n);
      Muls(v.b[16], v.b[2], 1.f, n);
      v.VBarrier();
      if (!bxUbCached) v.WaitVToMte2();
     } else {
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
      v.VBarrier();
      if (!bxUbCached) v.WaitVToMte2();
     }
    }
   }
   Muls(v.b[23], v.b[23], invx, n);
   Muls(v.b[24], v.b[24], invx * invx, n);
   Muls(v.b[25], v.b[25], invx, n);
   v.VBarrier();
   Sub(v.b[24], v.b[24], v.b[23], n);
   Sub(v.b[15], pYWin[8], v.b[25], n);
   Add(v.b[16], v.b[27], zYWin[8], n);
   v.VBarrier();
   Add(v.b[26], v.b[26], v.b[24], n);
   Add(v.b[28], v.b[28], v.b[24], n);
   Mul(v.b[15], v.b[15], v.b[21], n);
   Mul(v.b[16], v.b[16], v.b[21], n);
   v.VBarrier();
   Mul(v.b[20], v.b[15], v.b[19], n);
   Mul(v.b[18], v.b[16], v.b[19], n);
   v.WaitVToMte3();
   v.Write(20, poX, 0, at, n);
   v.Write(18, zoX, 0, at, n);
   v.WaitMte3Done();
   v.WaitVToMte2();
  } else {
   // kOff == 0: reuse b[27] (= lam[0]*mat[0]) and save pX[0], zX[0] in b[13], b[18]!
   v.Read(13, pX, 0, at, n);
   v.Read(18, zX, 0, at, n);
   if (rows == 1) {
    aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, x0, n, 0);
   } else {
    aw_load_x_profile_row0(v, 5, prof, offBxData, pitch, 0, pitch, 0);
   }
   Duplicate(v.b[23], 0.f, n);
   Duplicate(v.b[25], 0.f, n);
   v.WaitMte2ToV();
   if (rows > 1) {
    aw_tile_x_in_ub(v, 5, pitch, rows);
   }
   Adds(v.b[10], v.b[5], 1.f, n);
   v.VBarrier();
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
   for (int k = 1; k <= radius; ++k) {
    aw_scalar3_adj_x_terms(v, pX, zX, prof, offBxData, offDbxData, pitch, rows, x0, at, local, k, plane, n);
    Muls(v.b[14], v.b[0], 1.f, n);
    Muls(v.b[15], v.b[1], 1.f, n);
    Muls(v.b[16], v.b[2], 1.f, n);
    v.VBarrier();
    v.WaitVToMte2();
    aw_scalar3_adj_x_terms(v, pX, zX, prof, offBxData, offDbxData, pitch, rows, x0, at, local, -k, plane, n);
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
    v.VBarrier();
    v.WaitVToMte2();
   }
   int axSlot = xCached ? 21 : 14;
   int bwdMaskSlot = xCached ? 19 : 17;
   if (!xCached) {
    aw_load_x_profile_row0(v, 14, prof, offAxData, pitch, x0, n);
    aw_load_x_profile_row0(v, 17, prof, offBwdX, pitch, x0, n);
   }
   Muls(v.b[23], v.b[23], invx, n);
   Muls(v.b[24], v.b[24], invx * invx, n);
   Muls(v.b[25], v.b[25], invx, n);
   v.VBarrier();
   Sub(v.b[24], v.b[24], v.b[23], n);
   Sub(v.b[15], v.b[13], v.b[25], n);
   Add(v.b[16], v.b[27], v.b[18], n);
   v.VBarrier();
   Add(v.b[26], v.b[26], v.b[24], n);
   Add(v.b[28], v.b[28], v.b[24], n);
   if (!xCached) {
    v.WaitMte2ToV();
   }
   Mul(v.b[15], v.b[15], v.b[axSlot], n);
   Mul(v.b[16], v.b[16], v.b[axSlot], n);
   v.VBarrier();
   Mul(v.b[20], v.b[15], v.b[bwdMaskSlot], n);
   Mul(v.b[18], v.b[16], v.b[bwdMaskSlot], n);
   v.WaitVToMte3();
   v.Write(20, poX, 0, at, n);
   v.Write(18, zoX, 0, at, n);
   v.WaitMte3Done();
   v.WaitVToMte2();
  }

  v.Read(1, prev, 0, at, n);
  if (isPmlZ || isPmlY) {
   Muls(v.b[0], lam0, 2.f, n);
   v.WaitMte2ToV();
   Add(v.b[0], v.b[0], v.b[26], n);
   v.VBarrier();
   Sub(v.b[0], v.b[0], v.b[1], n);
   v.VBarrier();
   aw_scalar_masked_store(v, v.s, 0, 22, at, n);
  } else if (!isPmlX) {
   v.WaitMte2ToV();
   Sub(v.b[28], v.b[28], v.b[1], n);
   v.VBarrier();
   aw_scalar_masked_store(v, v.s, 28, 22, at, n);
  } else {
   int bwdMaskSlot = xCached ? 19 : 4;
   if (!xCached) {
    aw_load_x_profile(v, 4, prof, offBwdX, pitch, 1, x0, n);
   }
   Muls(v.b[0], lam0, 2.f, n);
   v.WaitMte2ToV();
   Sub(v.b[28], v.b[28], v.b[1], n);
   Muls(v.b[5], v.b[bwdMaskSlot], -1.f, n);
   v.VBarrier();
   Add(v.b[0], v.b[0], v.b[26], n);
   Adds(v.b[5], v.b[5], 1.f, n);
   v.VBarrier();
   Sub(v.b[0], v.b[0], v.b[1], n);
   v.VBarrier();
   Mul(v.b[0], v.b[0], v.b[bwdMaskSlot], n);
   Mul(v.b[28], v.b[28], v.b[5], n);
   v.VBarrier();
   Add(v.b[0], v.b[0], v.b[28], n);
   v.VBarrier();
   aw_scalar_masked_store(v, v.s, 0, 22, at, n);
  }

  if (history) {
   v.WaitVToMte2();
   v.Read(1, h, 0, at, n);
   v.Read(2, g, 0, at, n);
   v.WaitMte2ToV();
   Mul(v.b[0], lam0, v.b[1], n);
   v.VBarrier();
   Muls(v.b[0], v.b[0], scale, n);
   v.VBarrier();
   Add(v.b[0], v.b[0], v.b[2], n);
   v.VBarrier();
   aw_scalar_masked_store(v, g, 0, 22, at, n);
  }
  v.WaitVToMte2();
 }
}
