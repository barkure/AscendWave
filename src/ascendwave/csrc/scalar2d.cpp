// 2D scalar acoustic step. Sparse inject/record launches live next to the 3D
// definitions; this file owns the 2D field slab and the y/x stencil.
#include "scalar2d_kernels.h"
#include "scalar2d_4th_order_kernels.h"
#include "runtime.h"
#include "checkpoint.h"
#include "callback.h"
#include <algorithm>
#include <chrono>
#include <memory>
#include <vector>

struct S2Config {
 int32_t ny, pitch, ly, lx, shots, nt, ns, nr, device, save, checkpoint, receiver_stride, radius, sample_steps;
 int32_t fwd_lo_y, fwd_hi_y, fwd_lo_x, fwd_hi_x, off_ax, profiles_len;
 float dy, dx;
};
struct S2Stats { double compute; uint64_t bytes; };
struct S2Context : ascendwave::Resources {
 S2Config cfg;
 int blocks, sparse;
 int64_t plane;
 size_t state;
 void *c, *profiles, *q, *src, *rec, *fieldSlab = nullptr, *u, *prev, *next, *history = nullptr, *checkpoints = nullptr, *replayInitial = nullptr;
 void *psi[2], *pn[2], *zeta[2], *zn[2];
};

extern "C" void aw_sparse_zero(int blocks, aclrtStream stream, uint8_t* ptr, int64_t count);
extern "C" void aw_sparse_inject(int blocks, aclrtStream stream, uint8_t* next, uint8_t* coefficients, uint8_t* waves, uint8_t* sources, int64_t plane, int64_t coefficientCount, int shots, int nt, int ns, int t);
extern "C" void aw_sparse_record(int blocks, aclrtStream stream, uint8_t* current, uint8_t* receivers, uint8_t* records, int64_t plane, int shots, int nt, int nr, int ostr, int t);
extern "C" void aw_sparse_record_grad_f(int blocks, aclrtStream stream, uint8_t* lambdaNext, uint8_t* coefficients, uint8_t* waves, uint8_t* sources, uint8_t* sourceGradient, uint8_t* velocityGradient, int64_t plane, int64_t coefficientCount, int shots, int nt, int ns, int qstr, int t);
extern "C" void aw_sparse_record_grad_r(int blocks, aclrtStream stream, uint8_t* lambdaCurrent, uint8_t* receivers, uint8_t* receiverGradient, int64_t plane, int shots, int nt, int nr, int t);

static uint8_t* s2ptr(void* p) { return (uint8_t*)p; }
static std::array<void*, 6> s2fields(S2Context* x) {
 return {x->u, x->prev, x->psi[0], x->psi[1], x->zeta[0], x->zeta[1]};
}
static void s2zero(S2Context* x, void* ptr, size_t bytes) {
 if (!ptr || !bytes) return;
 if ((bytes & 31) == 0) aw_sparse_zero(x->blocks, x->stream, s2ptr(ptr), int64_t(bytes / 4));
 else ascendwave::check(aclrtMemsetAsync(ptr, bytes, 0, bytes, x->stream), "zero scalar2 buffer");
}
static void s2allocate(S2Context* x) {
 x->fieldSlab = x->alloc(11 * x->state, nullptr, false);
 s2zero(x, x->fieldSlab, 11 * x->state);
 auto* base = static_cast<uint8_t*>(x->fieldSlab);
 x->u = base;
 x->prev = base + x->state;
 x->next = base + 2 * x->state;
 for (int a = 0; a < 2; ++a) {
  x->psi[a] = base + (3 + 4 * a) * x->state;
  x->pn[a] = base + (4 + 4 * a) * x->state;
  x->zeta[a] = base + (5 + 4 * a) * x->state;
  x->zn[a] = base + (6 + 4 * a) * x->state;
 }
}
static void s2rotate(S2Context* x) {
 std::swap(x->prev, x->u);
 std::swap(x->u, x->next);
 for (int a = 0; a < 2; ++a) {
  std::swap(x->psi[a], x->pn[a]);
  std::swap(x->zeta[a], x->zn[a]);
 }
}
static void s2step(S2Context* x, int t, void* history, void* output) {
 auto& c = x->cfg;
 int xLeftEnd = (c.fwd_lo_x > c.radius) ? ((c.fwd_lo_x + 7) & ~7) : 0;
 int xRightStart = (c.fwd_hi_x < c.lx - c.radius) ? (c.fwd_hi_x & ~7) : c.pitch;
 bool useFast = (c.radius == 2) && (c.fwd_hi_y > c.fwd_lo_y) && (xLeftEnd < xRightStart)
  && (xLeftEnd <= AW2_TILE) && (c.pitch - xRightStart <= AW2_TILE);
 if (useFast) {
  aw_scalar2_fwd_interior<<<x->blocks, nullptr, x->stream>>>(
   s2ptr(x->u), s2ptr(x->prev), s2ptr(x->next), s2ptr(x->c), s2ptr(history),
   x->plane * c.shots, x->plane, c.pitch,
   c.fwd_lo_y, c.fwd_hi_y, 1.f / (c.dy * c.dy), 1.f / (c.dx * c.dx), history ? 1 : 0);
  if (xLeftEnd > 0 || xRightStart < c.pitch) {
   aw_scalar2_fwd_x_strips<<<x->blocks, nullptr, x->stream>>>(
    s2ptr(x->u), s2ptr(x->prev), s2ptr(x->psi[1]), s2ptr(x->zeta[1]),
    s2ptr(x->next), s2ptr(x->pn[1]), s2ptr(x->zn[1]),
    s2ptr(x->c), s2ptr(x->profiles), s2ptr(history),
    x->plane * c.shots, x->plane, c.pitch,
    c.fwd_lo_y, c.fwd_hi_y, xLeftEnd, xRightStart,
    c.off_ax, 1.f / c.dy, 1.f / c.dx, history ? 1 : 0);
  }
 }
 aw_scalar2_forward<<<x->blocks, nullptr, x->stream>>>(
  s2ptr(x->u), s2ptr(x->prev), s2ptr(x->psi[0]), s2ptr(x->psi[1]), s2ptr(x->zeta[0]), s2ptr(x->zeta[1]),
  s2ptr(x->next), s2ptr(x->pn[0]), s2ptr(x->pn[1]), s2ptr(x->zn[0]), s2ptr(x->zn[1]),
  s2ptr(x->c), s2ptr(x->profiles), s2ptr(history),
  x->plane * c.shots, x->plane, c.ny, c.pitch, c.ly, c.lx, c.radius,
  c.fwd_lo_y, c.fwd_hi_y, c.fwd_lo_x, c.fwd_hi_x, c.off_ax, 1.f / c.dy, 1.f / c.dx, history ? 1 : 0, useFast ? 1 : 0);
 if (c.ns)
  aw_sparse_inject(x->sparse, x->stream, s2ptr(x->next), s2ptr(x->c), s2ptr(x->q), s2ptr(x->src), x->plane, x->plane, c.shots, c.nt, c.ns, t);
 if (output && c.nr && t % c.receiver_stride == 0) {
  int nout = (c.nt - 1) / c.receiver_stride + 1;
  int ostr = (int64_t(nout) * c.nr + 15) / 16 * 16;
  int recBlocks = std::min<int>(x->blocks, int(int64_t(c.shots) * ((c.nr + 15) / 16 + 1)));
  aw_sparse_record(std::max(1, recBlocks), x->stream, s2ptr(x->u), s2ptr(x->rec), s2ptr(output), x->plane, c.shots, nout, c.nr, ostr, t / c.receiver_stride);
 }
 s2rotate(x);
}

extern "C" int aw_s2_checkpoint_abi() { return 1; }

static int s2forward(const S2Config* cfg, const float* c, const float* profiles, const float* q, const int64_t* src, const int64_t* rec,
 float* out, float* field, S2Stats* stats, void** context, char* error, size_t cap,
 const float* initialState, float* finalState, ascendwave::ForwardCallback callback, int callbackFrequency, void* callbackFirst, void* callbackSecond) {
 try {
  if (cfg->radius < 1 || cfg->radius > 4 || cfg->sample_steps < 1) throw std::runtime_error("invalid scalar radius");
  ascendwave::initialize();
  ascendwave::check(aclrtSetDevice(cfg->device), "set device");
  *context = nullptr;
  auto owner = std::make_unique<S2Context>();
  auto* x = owner.get();
  x->device = cfg->device;
  x->cfg = *cfg;
  x->plane = int64_t(cfg->ny) * cfg->pitch;
  x->state = cfg->shots * x->plane * 4;
  ascendwave::check(aclrtCreateStream(&x->stream), "stream");
  int64_t cores = 0;
  ascendwave::check(aclrtGetDeviceInfo(cfg->device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores), "cores");
  if (cores < 1) throw std::runtime_error("no vector cores");
  int64_t activeY = std::max<int64_t>(1, cfg->ly - 2 * cfg->radius);
  x->blocks = std::min<int64_t>(cores, cfg->shots * activeY);
  x->sparse = std::min<int64_t>(cores, std::max<int64_t>(1, cfg->shots));
  x->c = x->alloc(2 * x->plane * 4, c);
  x->profiles = x->alloc(size_t(cfg->profiles_len) * 4, profiles);
  x->q = x->alloc(int64_t(cfg->shots) * cfg->ns * cfg->nt * 4, q);
  x->src = x->alloc(int64_t(cfg->shots) * cfg->ns * 8, src);
  x->rec = x->alloc(int64_t(cfg->shots) * cfg->nr * 8, rec);
  s2allocate(x);
  ascendwave::transferHostState((void*)initialState, x->state, s2fields(x), true, x->stream);
  int nout = (cfg->nt - 1) / cfg->receiver_stride + 1;
  size_t outBytes = cfg->shots * ((int64_t(nout) * cfg->nr + 15) / 16 * 16) * 4;
  void* o = x->alloc(outBytes, nullptr, false);
  s2zero(x, o, outBytes);
  if (cfg->save) {
   int count = cfg->checkpoint ? cfg->checkpoint : cfg->nt;
   x->history = x->alloc(size_t((count - 1) / cfg->sample_steps + 1) * x->state, nullptr, false);
   if (cfg->checkpoint) {
    x->checkpoints = x->alloc(size_t((cfg->nt - 1) / count) * 6 * x->state, nullptr, false);
    if (initialState) x->replayInitial = x->alloc(6 * x->state, initialState);
   }
  }
  auto start = std::chrono::steady_clock::now();
  for (int t = 0; t < cfg->nt; ++t) {
   if (x->checkpoints && t > 0 && t % cfg->checkpoint == 0)
    ascendwave::transferCheckpoint(x->checkpoints, t / cfg->checkpoint - 1, x->state, s2fields(x), false, x->stream);
   ascendwave::forwardCallback(callback, callbackFrequency, t, x->u, x->prev, callbackFirst, callbackSecond, x->state, x->stream);
   void* h = cfg->save && !cfg->checkpoint && t % cfg->sample_steps == 0
    ? s2ptr(x->history) + size_t(t / cfg->sample_steps) * x->state : nullptr;
   s2step(x, t, h, o);
  }
  ascendwave::check(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL), "scalar2d forward");
  ascendwave::check(aclrtSynchronizeStream(x->stream), "scalar2d sync");
  stats->compute = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  stats->bytes = x->peak;
  if (outBytes) ascendwave::check(aclrtMemcpy(out, outBytes, o, outBytes, ACL_MEMCPY_DEVICE_TO_HOST), "data D2H");
  ascendwave::check(aclrtMemcpy(field, x->state, x->u, x->state, ACL_MEMCPY_DEVICE_TO_HOST), "field D2H");
  x->release(o, outBytes);
  ascendwave::transferHostState(finalState, x->state, s2fields(x), false, x->stream);
  if (cfg->save) *context = owner.release();
  return 0;
 } catch (const std::exception& e) {
  ascendwave::writeError(error, cap, e.what());
  return 1;
 }
}

extern "C" int aw_s2_forward(const S2Config* cfg, const float* c, const float* profiles, const float* q, const int64_t* src, const int64_t* rec, float* out, float* field, S2Stats* stats, void** context, char* error, size_t cap, const float* initialState, float* finalState, ascendwave::ForwardCallback callback, int callbackFrequency, void* callbackFirst, void* callbackSecond) {
 return s2forward(cfg, c, profiles, q, src, rec, out, field, stats, context, error, cap, initialState, finalState, callback, callbackFrequency, callbackFirst, callbackSecond);
}

extern "C" int aw_s2_backward(void* context, const float* grad, float* gv, float* gq, S2Stats* stats, char* error, size_t cap) {
 try {
  auto* x = (S2Context*)context;
  auto& c = x->cfg;
  ascendwave::check(aclrtSetDevice(c.device), "set device");
  ascendwave::Resources scratch;
  scratch.device = c.device;
  struct Sync { aclrtStream s; ~Sync() { aclrtSynchronizeStream(s); } } sync{x->stream};
  int nout = (c.nt - 1) / c.receiver_stride + 1;
  int64_t sourceStride = (int64_t(c.ns) * c.nt + 15) / 16 * 16;
  size_t qBytes = int64_t(c.shots) * sourceStride * 4;
  void *gr = scratch.alloc(int64_t(c.shots) * c.nr * nout * 4, grad), *v = scratch.alloc(x->state, nullptr, false), *q = scratch.alloc(qBytes, nullptr, false);
  s2zero(x, v, x->state);
  s2zero(x, q, qBytes);
  s2zero(x, x->fieldSlab, 11 * x->state);
  S2Context replay{};
  ascendwave::BorrowedStream borrowed(replay, x->stream);
  if (c.checkpoint) {
   replay.device = c.device;
   replay.cfg = c;
   replay.blocks = x->blocks;
   replay.sparse = x->sparse;
   replay.plane = x->plane;
   replay.state = x->state;
   replay.c = x->c;
   replay.profiles = x->profiles;
   replay.q = x->q;
   replay.src = x->src;
   replay.rec = x->rec;
   s2allocate(&replay);
  }
  auto start = std::chrono::steady_clock::now();
  int segment = c.checkpoint ? c.checkpoint : c.nt;
  for (int begin = ((c.nt - 1) / segment) * segment; begin >= 0; begin -= segment) {
   int end = std::min(begin + segment, c.nt);
   if (c.checkpoint) {
    s2zero(x, replay.fieldSlab, 11 * x->state);
    if (begin > 0) ascendwave::transferCheckpoint(x->checkpoints, begin / segment - 1, x->state, s2fields(&replay), true, x->stream);
    else if (x->replayInitial) ascendwave::transferCheckpoint(x->replayInitial, 0, x->state, s2fields(&replay), true, x->stream);
    int first = begin / c.sample_steps + (begin % c.sample_steps != 0);
    for (int t = begin; t < end; ++t) {
     void* h = t % c.sample_steps == 0 ? s2ptr(x->history) + size_t(t / c.sample_steps - first) * x->state : nullptr;
     s2step(&replay, t, h, nullptr);
    }
   }
   for (int t = end - 1; t >= begin; --t) {
    int first = c.checkpoint ? begin / c.sample_steps + (begin % c.sample_steps != 0) : 0;
    void* h = t % c.sample_steps == 0 ? s2ptr(x->history) + size_t(t / c.sample_steps - first) * x->state : nullptr;
    if (c.ns)
     aw_sparse_record_grad_f(x->sparse, x->stream, s2ptr(x->u), s2ptr(x->c), s2ptr(x->q), s2ptr(x->src), s2ptr(q), s2ptr(v), x->plane, x->plane, c.shots, c.nt, c.ns, (int)sourceStride, t);
    int bwdLoY = std::min(c.fwd_lo_y + c.radius, c.ly - c.radius);
    int bwdHiY = std::max(bwdLoY, c.fwd_hi_y - c.radius);
    int bwdLoX = std::min(c.fwd_lo_x + c.radius, c.lx - c.radius);
    int bwdHiX = std::max(bwdLoX, c.fwd_hi_x - c.radius);
    int xBwdLeftEnd = (bwdLoX > c.radius) ? ((bwdLoX + 7) & ~7) : 0;
    int xBwdRightStart = (bwdHiX < c.lx - c.radius) ? (bwdHiX & ~7) : c.pitch;
    bool useAdjFast = (c.radius == 2) && (bwdHiY > bwdLoY) && (xBwdLeftEnd < xBwdRightStart)
     && (xBwdLeftEnd <= AW2_TILE) && (c.pitch - xBwdRightStart <= AW2_TILE);
    if (useAdjFast) {
     aw_scalar2_adj_interior<<<x->blocks, nullptr, x->stream>>>(
      s2ptr(x->u), s2ptr(x->prev), s2ptr(x->next), s2ptr(x->c), s2ptr(h), s2ptr(v),
      x->plane * c.shots, x->plane, c.pitch,
      bwdLoY, bwdHiY, 1.f / (c.dy * c.dy), 1.f / (c.dx * c.dx), float(c.sample_steps), h ? 1 : 0);
     if (xBwdLeftEnd > 0 || xBwdRightStart < c.pitch) {
      aw_scalar2_adj_x_strips<<<x->blocks, nullptr, x->stream>>>(
       s2ptr(x->u), s2ptr(x->prev), s2ptr(x->psi[1]), s2ptr(x->zeta[1]),
       s2ptr(x->next), s2ptr(x->pn[1]), s2ptr(x->zn[1]),
       s2ptr(x->c), s2ptr(x->profiles),
       x->plane * c.shots, x->plane, c.pitch,
       bwdLoY, bwdHiY, xBwdLeftEnd, xBwdRightStart,
       c.off_ax, 1.f / c.dy, 1.f / c.dx);
     }
    }
    aw_scalar2_adjoint<<<x->blocks, nullptr, x->stream>>>(
     s2ptr(x->u), s2ptr(x->prev), s2ptr(x->psi[0]), s2ptr(x->psi[1]), s2ptr(x->zeta[0]), s2ptr(x->zeta[1]),
     s2ptr(x->next), s2ptr(x->pn[0]), s2ptr(x->pn[1]), s2ptr(x->zn[0]), s2ptr(x->zn[1]),
     s2ptr(x->c), s2ptr(x->profiles), s2ptr(h), s2ptr(v),
     x->plane * c.shots, x->plane, c.ny, c.pitch, c.ly, c.lx, c.radius,
     bwdLoY, bwdHiY, bwdLoX, bwdHiX, c.off_ax, 1.f / c.dy, 1.f / c.dx, float(c.sample_steps), h ? 1 : 0, useAdjFast ? 1 : 0);
    if (c.nr && t % c.receiver_stride == 0)
     aw_sparse_record_grad_r(x->sparse, x->stream, s2ptr(x->next), s2ptr(x->rec), s2ptr(gr), x->plane, c.shots, nout, c.nr, t / c.receiver_stride);
    s2rotate(x);
   }
  }
  ascendwave::check(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL), "scalar2d backward");
  ascendwave::check(aclrtSynchronizeStream(x->stream), "scalar2d backward sync");
  stats->compute = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  stats->bytes = x->bytes + scratch.peak + replay.peak;
  ascendwave::check(aclrtMemcpy(gv, x->state, v, x->state, ACL_MEMCPY_DEVICE_TO_HOST), "gv D2H");
  std::vector<float> sq(qBytes / 4);
  if (qBytes) ascendwave::check(aclrtMemcpy(sq.data(), qBytes, q, qBytes, ACL_MEMCPY_DEVICE_TO_HOST), "gq D2H");
  for (int shot = 0; c.ns && shot < c.shots; ++shot)
   std::copy_n(sq.data() + int64_t(shot) * sourceStride, int64_t(c.ns) * c.nt, gq + int64_t(shot) * c.ns * c.nt);
  return 0;
 } catch (const std::exception& e) {
  ascendwave::writeError(error, cap, e.what());
  return 1;
 }
}
extern "C" void aw_s2_free(void* p) { delete (S2Context*)p; }
