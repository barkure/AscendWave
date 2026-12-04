#pragma once
#include "ub_tile_buffer.h"

// Coefficients may be shared across shots (one padded plane) or batched.
// Caller guarantees local + n <= coefficientCount and both local and n are multiples of 8 floats (32B).
// Offset neighbours are clipped within that view, never wrapped into its halo.
__aicore__ inline void aw_scalar_read_coeff(StaggeredVectors& v, int slot, int channel,
 int64_t local, int64_t coefficientCount, int n, int offset = 0) {
 int64_t pos = local + offset;
 if (pos >= 0 && pos + n <= coefficientCount) {
  if ((pos & 7) == 0) {
   DataCopy(v.b[slot], v.c[int64_t(channel) * coefficientCount + pos], n);
  } else {
   DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{false, 0, 0, 0};
   DataCopyPad(v.b[slot], v.c[int64_t(channel) * coefficientCount + pos], p, pad);
  }
 } else if (pos >= coefficientCount || pos + n <= 0) {
  Duplicate(v.b[slot], 0.f, n);
 } else {
  int64_t first = pos < 0 ? 0 : pos;
  int64_t last = pos + n > coefficientCount ? coefficientCount : pos + n;
  int left = static_cast<int>(first - pos);
  int right = static_cast<int>(pos + n - last);
  if (left < 8 && right < 8) {
   DataCopyExtParams p{1, static_cast<uint32_t>((last - first) * sizeof(float)), 0, 0, 0};
   DataCopyPadExtParams<float> pad{true, static_cast<uint8_t>(left), static_cast<uint8_t>(right), 0.f};
   DataCopyPad(v.b[slot], v.c[int64_t(channel) * coefficientCount + first], p, pad);
   return;
  }
  PipeBarrier<PIPE_ALL>();
  for (int j = 0; j < n; ++j)
   v.b[slot].SetValue(j, pos + j >= 0 && pos + j < coefficientCount ? v.c.GetValue(int64_t(channel) * coefficientCount + pos + j) : 0.f);
  PipeBarrier<PIPE_ALL>();
 }
}

// Regular-grid weights from common/fd.py (2/4/6/8-order centred differences).
__aicore__ inline float aw_scalar_c1(int radius, int k) {
 constexpr float w[4][4] = {{.5f, 0, 0, 0}, {2.f / 3, -1.f / 12, 0, 0},
  {.75f, -3.f / 20, 1.f / 60, 0}, {.8f, -.2f, 4.f / 105, -1.f / 280}};
 return w[radius - 1][k - 1];
}
__aicore__ inline float aw_scalar_c2(int radius, int k) {
 constexpr float w[4][5] = {{-2, 1, 0, 0, 0}, {-2.5f, 4.f / 3, -1.f / 12, 0, 0},
  {-49.f / 18, 1.5f, -3.f / 20, 1.f / 90, 0}, {-205.f / 72, 1.6f, -.2f, 8.f / 315, -1.f / 560}};
 return w[radius - 1][k];
}

// Store value * mask directly (inactive halo/ring cells are zero).
__aicore__ inline void aw_scalar_masked_store(StaggeredVectors& v, GlobalTensor<float>& out,
 int value, int mask, int64_t at, int n) {
 Mul(v.b[20], v.b[value], v.b[mask], n);
 v.WaitVToMte3();
 v.Write(20, out, 0, at, n);
 v.WaitMte3Done();
}

// Build linear byte-offset table idx[i] = i * 4 (for UB Gather with baseAddr shift).
__aicore__ inline void aw_init_linear_gather_idx(LocalTensor<uint32_t>& idx, int n) {
 int seed = n < 64 ? n : 64;
 for (int i = 0; i < seed; ++i) {
  idx.SetValue(i, static_cast<uint32_t>(i * 4));
 }
 PipeBarrier<PIPE_ALL>();
 auto idxI32 = idx.ReinterpretCast<int32_t>();
 for (int filled = seed; filled < n; filled *= 2) {
  int chunk = (n - filled < filled) ? (n - filled) : filled;
  Adds(idxI32[filled], idxI32[0], filled * 4, chunk);
  PipeBarrier<PIPE_V>();
 }
}

// Build 2D-strip byte-offset table idx[r * w + c] = (r * wPad + c) * 4.
__aicore__ inline void aw_init_strip_gather_idx(LocalTensor<uint32_t>& idx, int rows, int w, int wPad) {
 for (int c = 0; c < w; ++c) {
  idx.SetValue(c, static_cast<uint32_t>(c * 4));
 }
 PipeBarrier<PIPE_ALL>();
 auto idxI32 = idx.ReinterpretCast<int32_t>();
 for (int filled = 1; filled < rows; filled *= 2) {
  int rChunk = (rows - filled < filled) ? (rows - filled) : filled;
  Adds(idxI32[filled * w], idxI32[0], filled * wPad * 4, rChunk * w);
  PipeBarrier<PIPE_V>();
 }
}
