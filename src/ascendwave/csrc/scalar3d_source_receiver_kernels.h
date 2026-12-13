#pragma once
#include "kernel_operator.h"
using namespace AscendC;

// Fixed nami's four sparse exchanges. Pressure sources are represented here
// before frontend scaling, so inject/source-gradient include -v^2 dt^2 and its VJP.
// Each shot has one block owner; duplicates within a shot accumulate serially.
// coefficientCount is plane for a shared model or plane*shots for batched models.
// Velocity gradients remain per shot; the host bridge reduces shared-model VJPs.
extern "C" __global__ __aicore__ void aw_scalar3_inject(GM_ADDR next,GM_ADDR coefficients,
 GM_ADDR waves,GM_ADDR sources,int64_t plane,int64_t coefficientCount,int shots,int nt,int ns,int t){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 GlobalTensor<float>f,c,q;GlobalTensor<int64_t>s;
 f.SetGlobalBuffer((__gm__ float*)next);c.SetGlobalBuffer((__gm__ float*)coefficients);
 q.SetGlobalBuffer((__gm__ float*)waves);s.SetGlobalBuffer((__gm__ int64_t*)sources);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(c);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(q);
 DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE>(s);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(f);
 for(int shot=GetBlockIdx();shot<shots;shot+=GetBlockNum())for(int j=0;j<ns;++j){
  int64_t index=s.GetValue(int64_t(shot)*ns+j);if(index<0)continue;
  int64_t at=int64_t(shot)*plane+index,qi=(int64_t(shot)*ns+j)*nt+t;
  f.SetValue(at,f.GetValue(at)-c.GetValue(at%coefficientCount)*q.GetValue(qi));
 }
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(f);
}

extern "C" __global__ __aicore__ void aw_scalar3_record(GM_ADDR current,GM_ADDR receivers,GM_ADDR records,
 int64_t plane,int shots,int nt,int nr,int ostr,int t){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 if(shots<=0||nr<=0)return;
 GlobalTensor<float>f,o;GlobalTensor<int64_t>r;
 f.SetGlobalBuffer((__gm__ float*)current);o.SetGlobalBuffer((__gm__ float*)records);
 r.SetGlobalBuffer((__gm__ int64_t*)receivers);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(f);
 DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE>(r);
 // Partition output by 16-float (64-byte) cache lines so all 48 cores run in parallel with zero cache-line races.
 int64_t offT=int64_t(t)*nr;
 int64_t line0=offT/16;
 int64_t line1=(offT+nr-1)/16;
 int64_t nLines=line1-line0+1;
 int64_t totalTasks=int64_t(shots)*nLines;
 for(int64_t task=int64_t(GetBlockIdx());task<totalTasks;task+=int64_t(GetBlockNum())){
  int shot=static_cast<int>(task/nLines);
  int64_t line=line0+(task%nLines);
  int64_t base=int64_t(shot)*ostr+offT;
  int64_t lo=int64_t(shot)*ostr+line*16;
  int64_t hi=lo+16;
  if(lo<base)lo=base;
  if(hi>base+nr)hi=base+nr;
  for(int64_t p=lo;p<hi;++p){
   int j=static_cast<int>(p-base);
   int64_t index=r.GetValue(int64_t(shot)*nr+j);
   o.SetValue(p,index<0?0.f:f.GetValue(int64_t(shot)*plane+index));
  }
 }
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(o);
}

// Read next-time adjoint before the propagation adjoint step. Material source
// chain rule is exact every time step, even if propagation imaging is sampled.
extern "C" __global__ __aicore__ void aw_scalar3_record_grad_f(GM_ADDR lambdaNext,GM_ADDR coefficients,
 GM_ADDR waves,GM_ADDR sources,GM_ADDR sourceGradient,GM_ADDR velocityGradient,
 int64_t plane,int64_t coefficientCount,int shots,int nt,int ns,int qstr,int t){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 GlobalTensor<float>f,c,q,gq,gv;GlobalTensor<int64_t>s;
 f.SetGlobalBuffer((__gm__ float*)lambdaNext);c.SetGlobalBuffer((__gm__ float*)coefficients);
 q.SetGlobalBuffer((__gm__ float*)waves);s.SetGlobalBuffer((__gm__ int64_t*)sources);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(c);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(q);
 DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE>(s);
 gq.SetGlobalBuffer((__gm__ float*)sourceGradient);gv.SetGlobalBuffer((__gm__ float*)velocityGradient);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(gv);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(f);
 for(int shot=GetBlockIdx();shot<shots;shot+=GetBlockNum())for(int j=0;j<ns;++j){
  int64_t index=s.GetValue(int64_t(shot)*ns+j),oi=int64_t(shot)*qstr+int64_t(j)*nt+t;
  if(index<0){gq.SetValue(oi,0.f);continue;}
  int64_t at=int64_t(shot)*plane+index,qi=(int64_t(shot)*ns+j)*nt+t;
  float adj=f.GetValue(at);
  gq.SetValue(oi,-c.GetValue(at%coefficientCount)*adj);
  gv.SetValue(at,gv.GetValue(at)-c.GetValue(coefficientCount+at%coefficientCount)*q.GetValue(qi)*adj);
 }
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(gq);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(gv);
}

// Add receiver cotangent to current-time adjoint after the propagation step.
// Native bridge supplies contiguous [shot, time, receiver] cotangents.
extern "C" __global__ __aicore__ void aw_scalar3_record_grad_r(GM_ADDR lambdaCurrent,GM_ADDR receivers,
 GM_ADDR receiverGradient,int64_t plane,int shots,int nt,int nr,int t){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 GlobalTensor<float>f,g;GlobalTensor<int64_t>r;
 f.SetGlobalBuffer((__gm__ float*)lambdaCurrent);g.SetGlobalBuffer((__gm__ float*)receiverGradient);
 r.SetGlobalBuffer((__gm__ int64_t*)receivers);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(f);
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(g);
 DataCacheCleanAndInvalid<int64_t,CacheLine::ENTIRE_DATA_CACHE>(r);
 for(int shot=GetBlockIdx();shot<shots;shot+=GetBlockNum())for(int j=0;j<nr;++j){
  int64_t index=r.GetValue(int64_t(shot)*nr+j);if(index<0)continue;
  int64_t at=int64_t(shot)*plane+index;
  f.SetValue(at,f.GetValue(at)+g.GetValue((int64_t(shot)*nt+t)*nr+j));
 }
 DataCacheCleanAndInvalid<float,CacheLine::ENTIRE_DATA_CACHE>(f);
}

// Fast multi-core HBM zero-fill for 32-byte-aligned float buffers (count % 8 == 0).
extern "C" __global__ __aicore__ void aw_scalar3_zero_f32(GM_ADDR dst, int64_t count) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 if (count <= 0) return;
 constexpr int TILE = 16384;
 TPipe pipe;
 TBuf<TPosition::VECCALC> zBuf;
 pipe.InitBuffer(zBuf, TILE * sizeof(float));
 LocalTensor<float> z = zBuf.Get<float>();
 Duplicate(z, 0.f, TILE);
 SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
 WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
 GlobalTensor<float> gm;
 gm.SetGlobalBuffer((__gm__ float*)dst);
 int64_t totalTiles = (count + TILE - 1) / TILE;
 for (int64_t t = int64_t(GetBlockIdx()); t < totalTiles; t += int64_t(GetBlockNum())) {
  int64_t off = t * TILE;
  int n = (count - off < TILE) ? static_cast<int>(count - off) : TILE;
  DataCopy(gm[off], z, n);
 }
}
