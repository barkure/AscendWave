#pragma once
#include "kernel_operator.h"
using namespace AscendC;

#ifndef AW_SCALAR_TILE
#define AW_SCALAR_TILE 1280
#endif
constexpr int STAGGERED_TILE = AW_SCALAR_TILE;

class StaggeredVectors {
public:
 __aicore__ inline void Init(GM_ADDR fields, GM_ADDR coefficients, GM_ADDR scratch, int64_t count_) {
  count = count_;
  f.SetGlobalBuffer((__gm__ float*)fields);
  c.SetGlobalBuffer((__gm__ float*)coefficients);
  s.SetGlobalBuffer((__gm__ float*)scratch);
  pipe.InitBuffer(storage, 29 * STAGGERED_TILE * sizeof(float));
  auto base = storage.Get<float>();
  for (int i = 0; i < 29; ++i) b[i] = base[i * STAGGERED_TILE];
 }

 __aicore__ inline void Read(int slot, GlobalTensor<float>& a, int channel, int64_t at, int n, int offset = 0) {
  int64_t pos = at + offset;
  if (pos >= 0 && pos + n <= count) {
   if ((pos & 7) == 0) {
    DataCopy(b[slot], a[channel * count + pos], n);
   } else {
    DataCopyExtParams p{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyPad(b[slot], a[channel * count + pos], p, pad);
   }
  } else if (pos >= count || pos + n <= 0) {
   Duplicate(b[slot], 0.f, n);
  } else {
   int64_t first = pos < 0 ? 0 : pos;
   int64_t last = pos + n > count ? count : pos + n;
   int left = static_cast<int>(first - pos);
   int right = static_cast<int>(pos + n - last);
   if (left < 8 && right < 8) {
    DataCopyExtParams p{1, static_cast<uint32_t>((last - first) * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{true, static_cast<uint8_t>(left), static_cast<uint8_t>(right), 0.f};
    DataCopyPad(b[slot], a[channel * count + first], p, pad);
    return;
   }
   PipeBarrier<PIPE_ALL>();
   for (int j = 0; j < n; ++j)
    b[slot].SetValue(j, pos + j >= 0 && pos + j < count ? a.GetValue(channel * count + pos + j) : 0.f);
   PipeBarrier<PIPE_ALL>();
  }
 }

 __aicore__ inline void Write(int slot, GlobalTensor<float>& a, int channel, int64_t at, int n) {
  DataCopy(a[channel * count + at], b[slot], n);
 }

 __aicore__ inline void Barrier() { PipeBarrier<PIPE_ALL>(); }
 __aicore__ inline void VBarrier() { PipeBarrier<PIPE_V>(); }
 __aicore__ inline void WaitMte2ToV() {
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  PipeBarrier<PIPE_V>();
 }
 __aicore__ inline void WaitVToMte2() {
  SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
 }
 __aicore__ inline void WaitVToMte3() {
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
 }
 __aicore__ inline void WaitMte3Done() {
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
 }

 TPipe pipe;
 TBuf<TPosition::VECCALC> storage;
 LocalTensor<float> b[29];
 GlobalTensor<float> f, c, s;
 int64_t count;
};
