// 3D scalar acoustic stage organization (forward and discrete adjoint).
#include "scalar3d_general_kernels.h"
#include "scalar3d_interior_kernels.h"
#include "scalar3d_zy_pml_kernels.h"
#include "scalar3d_source_receiver_kernels.h"
#include "runtime.h"
#include "checkpoint.h"
#include "callback.h"
#include <chrono>
#include <memory>
struct S3Config {
 int32_t nz, ny, pitch, lz, ly, lx, shots, nt, ns, nr, device, save, checkpoint, receiver_stride, radius, sample_steps;
 int32_t fwd_lo_z, fwd_hi_z, fwd_lo_y, fwd_hi_y, fwd_lo_x, fwd_hi_x;
 int32_t bwd_lo_z, bwd_hi_z, bwd_lo_y, bwd_hi_y, bwd_lo_x, bwd_hi_x;
 int32_t off_ay, off_ax, profiles_len;
 float dz, dy, dx;
};
struct S3Stats { double compute; uint64_t bytes; };
struct S3Context : ascendwave::Resources {
 S3Config cfg;
 int blocks, sparse;
 int64_t plane;
 size_t state;
 void *c, *profiles, *q, *src, *rec, *fieldSlab = nullptr, *u, *prev, *next, *history = nullptr, *checkpoints = nullptr, *replayInitial = nullptr;
 void *psi[3];
 void *pn[3];
 void *zeta[3];
 void *zn[3];
};
static uint8_t* s3ptr(void* p) { return (uint8_t*)p; }
// Saved state has eight fields; ring output slots are rebuilt on replay.
static std::array<void*, 8> s3fields(S3Context* x) {
 return {x->u, x->prev, x->psi[0], x->psi[1], x->psi[2], x->zeta[0], x->zeta[1], x->zeta[2]};
}
static void s3zeroBuf(S3Context* x, void* ptr, size_t bytes) {
 if (!ptr || !bytes) return;
 if ((bytes & 31) == 0) {
  aw_scalar3_zero_f32<<<x->blocks, nullptr, x->stream>>>(s3ptr(ptr), int64_t(bytes / 4));
 } else {
  ascendwave::check(aclrtMemsetAsync(ptr, bytes, 0, bytes, x->stream), "zero scalar buffer");
 }
}
static void s3allocateFields(S3Context* x) {
 x->fieldSlab = x->alloc(15 * x->state, nullptr, false);
 s3zeroBuf(x, x->fieldSlab, 15 * x->state);
 auto* base = static_cast<uint8_t*>(x->fieldSlab);
 x->u = base;
 x->prev = base + x->state;
 x->next = base + 2 * x->state;
 for (int a = 0; a < 3; ++a) {
  x->psi[a] = base + (3 + 4 * a) * x->state;
  x->pn[a] = base + (4 + 4 * a) * x->state;
  x->zeta[a] = base + (5 + 4 * a) * x->state;
  x->zn[a] = base + (6 + 4 * a) * x->state;
 }
}
static void s3zeroFields(S3Context* x) {
 s3zeroBuf(x, x->fieldSlab, 15 * x->state);
}
static void s3rotate(S3Context* x) {
 std::swap(x->prev, x->u);
 std::swap(x->u, x->next);
 for (int a = 0; a < 3; ++a) {
  std::swap(x->psi[a], x->pn[a]);
  std::swap(x->zeta[a], x->zn[a]);
 }
}
static void s3step(S3Context* x, int t, int localStep, void* history, void* output) {
 auto& c = x->cfg;
 int xLeftEnd = (c.fwd_lo_x > c.radius) ? ((c.fwd_lo_x + 7) & ~7) : 0;
 int xRightStart = (c.fwd_hi_x < c.lx - c.radius) ? (c.fwd_hi_x & ~7) : c.pitch;
 bool useSplitInterior = (c.fwd_hi_z > c.fwd_lo_z) && (c.fwd_hi_y > c.fwd_lo_y)
  && (xLeftEnd < xRightStart) && (xLeftEnd <= STAGGERED_TILE) && (c.pitch - xRightStart <= STAGGERED_TILE);
 if (useSplitInterior) {
  aw_scalar3_fwd_interior<<<x->blocks, nullptr, x->stream>>>(
   s3ptr(x->u), s3ptr(x->prev), s3ptr(x->next), s3ptr(x->c), s3ptr(history),
   x->plane * c.shots, x->plane, c.ny, c.pitch, c.radius,
   c.fwd_lo_z, c.fwd_hi_z, c.fwd_lo_y, c.fwd_hi_y,
   1.f / (c.dz * c.dz), 1.f / (c.dy * c.dy), 1.f / (c.dx * c.dx));
 }
 bool useFastZyPml = useSplitInterior && (c.radius == 2) && (c.pitch <= AW_ZY_TILE) && ((AW_ZY_WIN / c.pitch) >= 5);
 if (useFastZyPml) {
  aw_scalar3_fwd_zy_pml<<<x->blocks, nullptr, x->stream>>>(
   s3ptr(x->u), s3ptr(x->prev),
   s3ptr(x->psi[0]), s3ptr(x->psi[1]), s3ptr(x->zeta[0]), s3ptr(x->zeta[1]),
   s3ptr(x->next), s3ptr(x->pn[0]), s3ptr(x->pn[1]), s3ptr(x->zn[0]), s3ptr(x->zn[1]),
   s3ptr(x->c), s3ptr(x->profiles), s3ptr(history),
   x->plane * c.shots, x->plane, c.nz, c.ny, c.pitch, c.lz, c.ly,
   c.fwd_lo_z, c.fwd_hi_z, c.fwd_lo_y, c.fwd_hi_y,
   c.off_ay, c.off_ax, 1.f / c.dz, 1.f / c.dy, 1.f / c.dx);
 } else {
  aw_scalar3_stage_forward<<<x->blocks, nullptr, x->stream>>>(
   s3ptr(x->u), s3ptr(x->prev),
   s3ptr(x->psi[0]), s3ptr(x->psi[1]), s3ptr(x->psi[2]),
   s3ptr(x->zeta[0]), s3ptr(x->zeta[1]), s3ptr(x->zeta[2]),
   s3ptr(x->next), s3ptr(x->pn[0]), s3ptr(x->pn[1]), s3ptr(x->pn[2]),
   s3ptr(x->zn[0]), s3ptr(x->zn[1]), s3ptr(x->zn[2]),
   s3ptr(x->c), s3ptr(x->profiles), s3ptr(history),
   x->plane * c.shots, x->plane, c.nz, c.ny, c.pitch, c.lz, c.ly, c.radius,
   c.fwd_lo_z, c.fwd_hi_z, c.fwd_lo_y, c.fwd_hi_y, c.fwd_lo_x, c.fwd_hi_x,
   c.off_ay, c.off_ax, 1.f / c.dz, 1.f / c.dy, 1.f / c.dx, useSplitInterior ? 1 : 0);
 }
 if (useSplitInterior && (xLeftEnd > 0 || xRightStart < c.pitch)) {
  int maxW = std::max(xLeftEnd, c.pitch - xRightStart);
  bool useFastStrip = (c.radius == 2) && (maxW + 16 <= c.pitch) && (maxW <= AW_FSTRIP_TILE) && (AW_FSTRIP_WIN >= maxW + 16);
  if (useFastStrip) {
   aw_scalar3_fwd_x_pml_strips_fast<<<x->blocks, nullptr, x->stream>>>(
    s3ptr(x->u), s3ptr(x->psi[2]), s3ptr(x->zeta[2]),
    s3ptr(x->next), s3ptr(x->pn[2]), s3ptr(x->zn[2]),
    s3ptr(x->c), s3ptr(x->profiles), s3ptr(history),
    x->plane * c.shots, x->plane, c.ny, c.pitch,
    c.radius, c.lz - c.radius, c.radius, c.ly - c.radius, xLeftEnd, xRightStart,
    c.off_ax, 1.f / c.dx);
  } else {
   aw_scalar3_fwd_x_pml_strips<<<x->blocks, nullptr, x->stream>>>(
    s3ptr(x->u), s3ptr(x->prev), s3ptr(x->psi[2]), s3ptr(x->zeta[2]),
    s3ptr(x->next), s3ptr(x->pn[2]), s3ptr(x->zn[2]),
    s3ptr(x->c), s3ptr(x->profiles), s3ptr(history),
    x->plane * c.shots, x->plane, c.ny, c.pitch, c.radius,
    c.radius, c.lz - c.radius, c.radius, c.ly - c.radius, xLeftEnd, xRightStart,
    c.off_ax, 1.f / c.dz, 1.f / c.dy, 1.f / c.dx);
  }
 }
 if (c.ns)
  aw_scalar3_inject<<<x->sparse, nullptr, x->stream>>>(
   s3ptr(x->next), s3ptr(x->c), s3ptr(x->q), s3ptr(x->src), x->plane, x->plane, c.shots, c.nt, c.ns, t);
 if (output && c.nr && t % c.receiver_stride == 0) {
  int nout = (c.nt - 1) / c.receiver_stride + 1;
  int ostr = (int64_t(nout) * c.nr + 15) / 16 * 16;
  int recBlocks = std::min<int>(x->blocks, int(int64_t(c.shots) * ((c.nr + 15) / 16 + 1)));
  aw_scalar3_record<<<std::max(1, recBlocks), nullptr, x->stream>>>(
   s3ptr(x->u), s3ptr(x->rec), s3ptr(output), x->plane, c.shots, nout, c.nr, ostr, t / c.receiver_stride);
 }
 s3rotate(x);
}
extern "C" int aw_s3_checkpoint_abi() { return 9; }
static int s3forward(const S3Config* cfg, const float* c, const float* profiles, const float* q, const int64_t* src, const int64_t* rec,
 float* out, float* field, S3Stats* stats, void** context, char* error, size_t cap,
 const float* initialState, float* finalState,
 ascendwave::ForwardCallback callback, int callbackFrequency, void* callbackFirst, void* callbackSecond) {
 try {
  if (cfg->radius < 1 || cfg->radius > 4 || cfg->sample_steps < 1) throw std::runtime_error("invalid scalar radius");
  ascendwave::initialize();
  ascendwave::check(aclrtSetDevice(cfg->device), "set device");
  *context = nullptr;
  auto owner = std::make_unique<S3Context>();
  auto* x = owner.get();
  x->device = cfg->device;
  x->cfg = *cfg;
  x->plane = int64_t(cfg->nz) * cfg->ny * cfg->pitch;
  x->state = cfg->shots * x->plane * 4;
  ascendwave::check(aclrtCreateStream(&x->stream), "stream");
  int64_t cores = 0;
  ascendwave::check(aclrtGetDeviceInfo(cfg->device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores), "cores");
  if (cores < 1) throw std::runtime_error("no vector cores");
  int64_t activeZ = std::max<int64_t>(1, cfg->lz - 2 * cfg->radius);
  int64_t activeY = std::max<int64_t>(1, cfg->ly - 2 * cfg->radius);
  x->blocks = std::min<int64_t>(cores, cfg->shots * activeZ * activeY);
  x->sparse = std::min<int64_t>(cores, cfg->shots);
  x->c = x->alloc(2 * x->plane * 4, c);
  x->profiles = x->alloc(size_t(cfg->profiles_len) * 4, profiles);
  x->q = x->alloc(int64_t(cfg->shots) * cfg->ns * cfg->nt * 4, q);
  x->src = x->alloc(int64_t(cfg->shots) * cfg->ns * 8, src);
  x->rec = x->alloc(int64_t(cfg->shots) * cfg->nr * 8, rec);
  s3allocateFields(x);
  ascendwave::transferHostState((void*)initialState, x->state, s3fields(x), true, x->stream);
  int nout = (cfg->nt - 1) / cfg->receiver_stride + 1;
  size_t outBytes = cfg->shots * ((int64_t(nout) * cfg->nr + 15) / 16 * 16) * 4;
  void* o = x->alloc(outBytes, nullptr, false);
  s3zeroBuf(x, o, outBytes);
  if (cfg->save) {
   int count = cfg->checkpoint ? cfg->checkpoint : cfg->nt;
   x->history = x->alloc(size_t((count - 1) / cfg->sample_steps + 1) * x->state, nullptr, false);
   if (cfg->checkpoint) {
    x->checkpoints = x->alloc(size_t((cfg->nt - 1) / count) * 8 * x->state, nullptr, false);
    if (initialState) x->replayInitial = x->alloc(8 * x->state, initialState);
   }
  }
  auto start = std::chrono::steady_clock::now();
  for (int t = 0; t < cfg->nt; ++t) {
   if (x->checkpoints && t > 0 && t % cfg->checkpoint == 0)
    ascendwave::transferCheckpoint(x->checkpoints, t / cfg->checkpoint - 1, x->state, s3fields(x), false, x->stream);
   ascendwave::forwardCallback(callback, callbackFrequency, t, x->u, x->prev, callbackFirst, callbackSecond, x->state, x->stream);
   void* h = cfg->save && !cfg->checkpoint && t % cfg->sample_steps == 0
    ? s3ptr(x->history) + size_t(t / cfg->sample_steps) * x->state : nullptr;
   s3step(x, t, t, h, o);
  }
  ascendwave::check(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL), "scalar3d forward");
  ascendwave::check(aclrtSynchronizeStream(x->stream), "scalar3d sync");
  stats->compute = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  stats->bytes = x->peak;
  if (outBytes) ascendwave::check(aclrtMemcpy(out, outBytes, o, outBytes, ACL_MEMCPY_DEVICE_TO_HOST), "data D2H");
  ascendwave::check(aclrtMemcpy(field, x->state, x->u, x->state, ACL_MEMCPY_DEVICE_TO_HOST), "field D2H");
  x->release(o, outBytes);
  ascendwave::transferHostState(finalState, x->state, s3fields(x), false, x->stream);
  if (cfg->save) *context = owner.release();
  return 0;
 } catch (const std::exception& e) {
  ascendwave::writeError(error, cap, e.what());
  return 1;
 }
}
#define S3_FORWARD_ARGS const S3Config* cfg, const float* c, const float* profiles, const float* q, const int64_t* src, const int64_t* rec, float* out, float* field, S3Stats* stats, void** context, char* error, size_t cap, const float* initialState, float* finalState, ascendwave::ForwardCallback callback, int callbackFrequency, void* callbackFirst, void* callbackSecond
#define S3_FORWARD_PASS cfg, c, profiles, q, src, rec, out, field, stats, context, error, cap, initialState, finalState, callback, callbackFrequency, callbackFirst, callbackSecond
extern "C" int aw_s3_forward(S3_FORWARD_ARGS) { return s3forward(S3_FORWARD_PASS); }
#undef S3_FORWARD_ARGS
#undef S3_FORWARD_PASS
extern "C" int aw_s3_backward(void* context, const float* grad, float* gv, float* gq, S3Stats* stats, char* error, size_t cap) {
 try {
  auto* x = (S3Context*)context;
  auto& c = x->cfg;
  ascendwave::check(aclrtSetDevice(c.device), "set device");
  ascendwave::Resources scratch;
  scratch.device = c.device;
  struct Sync { aclrtStream s; ~Sync() { aclrtSynchronizeStream(s); } } sync{x->stream};
  int nout = (c.nt - 1) / c.receiver_stride + 1;
  int64_t sourceStride = (int64_t(c.ns) * c.nt + 15) / 16 * 16;
  size_t qBytes = int64_t(c.shots) * sourceStride * 4;
  void *gr = scratch.alloc(int64_t(c.shots) * c.nr * nout * 4, grad), *v = scratch.alloc(x->state, nullptr, false), *q = scratch.alloc(qBytes, nullptr, false);
  s3zeroBuf(x, v, x->state);
  s3zeroBuf(x, q, qBytes);
  s3zeroFields(x);
  S3Context replay{};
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
   s3allocateFields(&replay);
  }
  auto start = std::chrono::steady_clock::now();
  int segment = c.checkpoint ? c.checkpoint : c.nt;
  for (int begin = ((c.nt - 1) / segment) * segment; begin >= 0; begin -= segment) {
   int end = std::min(begin + segment, c.nt);
   if (c.checkpoint) {
    s3zeroFields(&replay);
    if (begin > 0) ascendwave::transferCheckpoint(x->checkpoints, begin / segment - 1, x->state, s3fields(&replay), true, x->stream);
    else if (x->replayInitial) ascendwave::transferCheckpoint(x->replayInitial, 0, x->state, s3fields(&replay), true, x->stream);
    int first = begin / c.sample_steps + (begin % c.sample_steps != 0);
    for (int t = begin; t < end; ++t) {
     void* h = t % c.sample_steps == 0 ? s3ptr(x->history) + size_t(t / c.sample_steps - first) * x->state : nullptr;
     s3step(&replay, t, t - begin, h, nullptr);
    }
   }
   for (int t = end - 1; t >= begin; --t) {
    int first = c.checkpoint ? begin / c.sample_steps + (begin % c.sample_steps != 0) : 0;
    void* h = t % c.sample_steps == 0 ? s3ptr(x->history) + size_t(t / c.sample_steps - first) * x->state : nullptr;
    if (c.ns)
     aw_scalar3_record_grad_f<<<x->sparse, nullptr, x->stream>>>(
      s3ptr(x->u), s3ptr(x->c), s3ptr(x->q), s3ptr(x->src), s3ptr(q), s3ptr(v),
      x->plane, x->plane, c.shots, c.nt, c.ns, sourceStride, t);
    int xBwdLeftEnd = (c.bwd_lo_x > c.radius) ? ((c.bwd_lo_x + 7) & ~7) : 0;
    int xBwdRightStart = (c.bwd_hi_x < c.lx - c.radius) ? (c.bwd_hi_x & ~7) : c.pitch;
    bool useAdjSplit = (c.bwd_hi_z > c.bwd_lo_z) && (c.bwd_hi_y > c.bwd_lo_y)
     && (xBwdLeftEnd < xBwdRightStart) && (xBwdLeftEnd <= STAGGERED_TILE) && (c.pitch - xBwdRightStart <= STAGGERED_TILE);
    if (useAdjSplit) {
     aw_scalar3_adj_interior<<<x->blocks, nullptr, x->stream>>>(
      s3ptr(x->u), s3ptr(x->prev), s3ptr(x->next), s3ptr(x->c), s3ptr(h), s3ptr(v),
      x->plane * c.shots, x->plane, c.ny, c.pitch, c.radius,
      c.bwd_lo_z, c.bwd_hi_z, c.bwd_lo_y, c.bwd_hi_y,
      1.f / (c.dz * c.dz), 1.f / (c.dy * c.dy), 1.f / (c.dx * c.dx), float(c.sample_steps));
    }
    bool useFastAdjZyPml = useAdjSplit && (c.radius == 2) && (c.pitch <= AW_ZY_TILE) && ((AW_ZY_WIN / c.pitch) >= 5);
    if (useFastAdjZyPml) {
     aw_scalar3_adj_zy_pml<<<x->blocks, nullptr, x->stream>>>(
      s3ptr(x->u), s3ptr(x->prev),
      s3ptr(x->psi[0]), s3ptr(x->psi[1]), s3ptr(x->zeta[0]), s3ptr(x->zeta[1]),
      s3ptr(x->next), s3ptr(x->pn[0]), s3ptr(x->pn[1]), s3ptr(x->zn[0]), s3ptr(x->zn[1]),
      s3ptr(x->c), s3ptr(x->profiles), s3ptr(h), s3ptr(v),
      x->plane * c.shots, x->plane, c.nz, c.ny, c.pitch, c.lz, c.ly,
      c.bwd_lo_z, c.bwd_hi_z, c.bwd_lo_y, c.bwd_hi_y,
      c.off_ay, c.off_ax, 1.f / c.dz, 1.f / c.dy, 1.f / c.dx, float(c.sample_steps));
    } else {
     aw_scalar3_stage_adjoint<<<x->blocks, nullptr, x->stream>>>(
      s3ptr(x->u), s3ptr(x->prev),
      s3ptr(x->psi[0]), s3ptr(x->psi[1]), s3ptr(x->psi[2]),
      s3ptr(x->zeta[0]), s3ptr(x->zeta[1]), s3ptr(x->zeta[2]),
      s3ptr(x->next), s3ptr(x->pn[0]), s3ptr(x->pn[1]), s3ptr(x->pn[2]),
      s3ptr(x->zn[0]), s3ptr(x->zn[1]), s3ptr(x->zn[2]),
      s3ptr(x->c), s3ptr(x->profiles), s3ptr(h), s3ptr(v),
      x->plane * c.shots, x->plane, c.nz, c.ny, c.pitch, c.lz, c.ly, c.radius,
      c.bwd_lo_z, c.bwd_hi_z, c.bwd_lo_y, c.bwd_hi_y, c.bwd_lo_x, c.bwd_hi_x,
      c.off_ay, c.off_ax, 1.f / c.dz, 1.f / c.dy, 1.f / c.dx, float(c.sample_steps), useAdjSplit ? 1 : 0);
    }
    if (useAdjSplit && (xBwdLeftEnd > 0 || xBwdRightStart < c.pitch)) {
     int maxW = std::max(xBwdLeftEnd, c.pitch - xBwdRightStart);
     bool useFastAdjStrip = (c.radius == 2) && (maxW + 16 <= c.pitch) && (maxW <= AW_FSTRIP_TILE) && (AW_FSTRIP_WIN >= maxW + 16);
     if (useFastAdjStrip) {
      aw_scalar3_adj_x_pml_strips_fast<<<x->blocks, nullptr, x->stream>>>(
       s3ptr(x->u), s3ptr(x->psi[2]), s3ptr(x->zeta[2]),
       s3ptr(x->next), s3ptr(x->pn[2]), s3ptr(x->zn[2]),
       s3ptr(x->c), s3ptr(x->profiles),
       x->plane * c.shots, x->plane, c.ny, c.pitch,
       c.radius, c.lz - c.radius, c.radius, c.ly - c.radius, xBwdLeftEnd, xBwdRightStart,
       c.off_ax, 1.f / c.dx);
     } else {
      aw_scalar3_adj_x_pml_strips<<<x->blocks, nullptr, x->stream>>>(
       s3ptr(x->u), s3ptr(x->prev), s3ptr(x->psi[2]), s3ptr(x->zeta[2]),
       s3ptr(x->next), s3ptr(x->pn[2]), s3ptr(x->zn[2]),
       s3ptr(x->c), s3ptr(x->profiles),
       x->plane * c.shots, x->plane, c.ny, c.pitch, c.radius,
       c.radius, c.lz - c.radius, c.radius, c.ly - c.radius, xBwdLeftEnd, xBwdRightStart,
       c.off_ax, 1.f / c.dz, 1.f / c.dy, 1.f / c.dx);
     }
    }
    if (c.nr && t % c.receiver_stride == 0)
     aw_scalar3_record_grad_r<<<x->sparse, nullptr, x->stream>>>(
      s3ptr(x->next), s3ptr(x->rec), s3ptr(gr), x->plane, c.shots, nout, c.nr, t / c.receiver_stride);
    s3rotate(x);
   }
  }
  ascendwave::check(aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL), "scalar3d backward");
  ascendwave::check(aclrtSynchronizeStream(x->stream), "scalar3d backward sync");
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
extern "C" void aw_s3_free(void* p) { delete (S3Context*)p; }

// 2D reuses the flat-index sparse kernels. The launch stays in this translation
// unit because that is where the __global__ definitions are visible.
extern "C" void aw_sparse_zero(int blocks, aclrtStream stream, uint8_t* ptr, int64_t count) {
 aw_scalar3_zero_f32<<<blocks, nullptr, stream>>>(ptr, count);
}
extern "C" void aw_sparse_inject(int blocks, aclrtStream stream, uint8_t* next, uint8_t* coefficients,
 uint8_t* waves, uint8_t* sources, int64_t plane, int64_t coefficientCount, int shots, int nt, int ns, int t) {
 aw_scalar3_inject<<<blocks, nullptr, stream>>>(next, coefficients, waves, sources, plane, coefficientCount, shots, nt, ns, t);
}
extern "C" void aw_sparse_record(int blocks, aclrtStream stream, uint8_t* current, uint8_t* receivers, uint8_t* records,
 int64_t plane, int shots, int nt, int nr, int ostr, int t) {
 aw_scalar3_record<<<blocks, nullptr, stream>>>(current, receivers, records, plane, shots, nt, nr, ostr, t);
}
extern "C" void aw_sparse_record_grad_f(int blocks, aclrtStream stream, uint8_t* lambdaNext, uint8_t* coefficients,
 uint8_t* waves, uint8_t* sources, uint8_t* sourceGradient, uint8_t* velocityGradient,
 int64_t plane, int64_t coefficientCount, int shots, int nt, int ns, int qstr, int t) {
 aw_scalar3_record_grad_f<<<blocks, nullptr, stream>>>(lambdaNext, coefficients, waves, sources, sourceGradient, velocityGradient, plane, coefficientCount, shots, nt, ns, qstr, t);
}
extern "C" void aw_sparse_record_grad_r(int blocks, aclrtStream stream, uint8_t* lambdaCurrent, uint8_t* receivers,
 uint8_t* receiverGradient, int64_t plane, int shots, int nt, int nr, int t) {
 aw_scalar3_record_grad_r<<<blocks, nullptr, stream>>>(lambdaCurrent, receivers, receiverGradient, plane, shots, nt, nr, t);
}
