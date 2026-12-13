#include "runtime.h"
#include "checkpoint.h"
#include "maxwell3d_kernels.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

struct M3Pool {
    int device = 0;
    std::vector<std::pair<void*, size_t>> allocs;
    uint64_t total_bytes = 0;

    M3Pool() = default;
    M3Pool(const M3Pool&) = delete;
    M3Pool& operator=(const M3Pool&) = delete;
    ~M3Pool() noexcept { release(); }

    void* alloc(size_t bytes) {
        if (bytes == 0) bytes = 32;
        ascendwave::DeviceGuard guard(device);
        void* p = ascendwave::devicePool().acquire(device, bytes);
        try {
            allocs.push_back({p, bytes});
        } catch (...) {
            ascendwave::devicePool().release(device, p, bytes);
            throw;
        }
        total_bytes += bytes;
        return p;
    }

    void release() noexcept {
        if (!allocs.empty()) {
            ascendwave::DeviceGuard guard(device, std::nothrow);
            for (auto& kv : allocs) {
                ascendwave::devicePool().release(device, kv.first, kv.second);
            }
            allocs.clear();
        }
        total_bytes = 0;
    }
};

struct M3CheckpointRing {
    M3Pool pool;
    int32_t nt = 0;
    int32_t interval = 0;
    size_t field_bytes = 0;
    void* ckpt_storage = nullptr;
    void* hist_storage = nullptr;
    int32_t n_ckpt = 0;
    int32_t hist_slots = 0;
    int32_t replayed_seg = -1;

    void init(int32_t nt_, int32_t interval_, size_t field_bytes_) {
        nt = nt_;
        interval = interval_;
        field_bytes = field_bytes_;
        if (interval <= 0) {
            n_ckpt = 0;
            hist_slots = nt;
        } else {
            n_ckpt = (nt + interval - 1) / interval;
            hist_slots = interval;
        }
        if (n_ckpt > 0) {
            ckpt_storage = pool.alloc(static_cast<size_t>(n_ckpt) * 6 * field_bytes);
        }
        hist_storage = pool.alloc(static_cast<size_t>(hist_slots) * 6 * field_bytes);
        replayed_seg = -1;
    }

    void save_checkpoint(int32_t t, const std::array<void*, 6>& fields, aclrtStream stream) {
        if (interval > 0 && (t % interval == 0)) {
            int32_t slot = t / interval;
            ascendwave::transferCheckpoint<6>(ckpt_storage, static_cast<size_t>(slot), field_bytes, fields, false, stream);
        }
    }

    bool step_buffers(int32_t t, void* hist[6]) {
        int32_t slot = (interval <= 0) ? t : (t % interval);
        auto* base = static_cast<uint8_t*>(hist_storage) + static_cast<size_t>(slot) * 6 * field_bytes;
        for (int i = 0; i < 6; ++i) hist[i] = base + i * field_bytes;
        return true;
    }

    template <typename StepFn>
    void ensure_step(int32_t t, const std::array<void*, 6>& fields, aclrtStream stream, StepFn&& step_fn, void* hist[6]) {
        if (interval <= 0) {
            step_buffers(t, hist);
            return;
        }
        int32_t seg = t / interval;
        if (replayed_seg != seg) {
            ascendwave::transferCheckpoint<6>(ckpt_storage, static_cast<size_t>(seg), field_bytes, fields, true, stream);
            int32_t t_start = seg * interval;
            int32_t t_end = std::min(nt, t_start + interval);
            for (int32_t rt = t_start; rt < t_end; ++rt) {
                void* rhist[6] = {nullptr};
                bool cap = step_buffers(rt, rhist);
                step_fn(rt, rhist, cap);
            }
            replayed_seg = seg;
        }
        step_buffers(t, hist);
    }

    uint64_t total_bytes() const { return pool.total_bytes; }
    void release() { pool.release(); }
};

} // namespace

struct M3Config {
    int32_t nz, ny, pitch, lz, ly, lx, shots, nt, ns, nr;
    int32_t device, save, checkpoint, receiver_stride, sample_steps;
    float dz, dy, dx, db;
};

struct M3Stats {
    double compute;
    uint64_t bytes;
};

struct M3Context {
    M3Config cfg{};
    uint32_t block_dim = 0;
    aclrtStream stream{};
    M3Pool pool{};
    void *ca{}, *cb{}, *src{}, *rec{}, *q{};
    void *ex{}, *ey{}, *ez{}, *hx{}, *hy{}, *hz{};
    M3CheckpointRing ring{};
    size_t field_bytes{};
};

static inline void m3_step_fwd(M3Context* ctx, int32_t t, bool capture, void* hist[6]) {
    const auto& c = ctx->cfg;
    uint32_t bd = ctx->block_dim;
    float inv_dz = 1.0f / c.dz;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;

    aw_m3_fwd_h_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->ex), (GM_ADDR)(ctx->ey), (GM_ADDR)(ctx->ez),
        (GM_ADDR)(ctx->hx), (GM_ADDR)(ctx->hy), (GM_ADDR)(ctx->hz),
        c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
        inv_dz, inv_dy, inv_dx, c.db);

    if (capture && hist[0]) {
        ascendwave::check(aclrtMemcpyAsync(hist[0], ctx->field_bytes, ctx->ex, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ex_p");
        ascendwave::check(aclrtMemcpyAsync(hist[1], ctx->field_bytes, ctx->ey, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ey_p");
        ascendwave::check(aclrtMemcpyAsync(hist[2], ctx->field_bytes, ctx->ez, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ez_p");
    }

    aw_m3_fwd_e_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->ex), (GM_ADDR)(ctx->ey), (GM_ADDR)(ctx->ez),
        (GM_ADDR)(ctx->hx), (GM_ADDR)(ctx->hy), (GM_ADDR)(ctx->hz),
        (GM_ADDR)(ctx->ca), (GM_ADDR)(ctx->cb),
        c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
        inv_dz, inv_dy, inv_dx);

    if (c.ns > 0) {
        aw_m3_inject_source_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(ctx->ez), (GM_ADDR)(ctx->cb),
            (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
            c.shots, c.ns, c.nt, t, c.nz * c.ny * c.pitch, -1.0f);
    }

    if (capture && hist[3]) {
        ascendwave::check(aclrtMemcpyAsync(hist[3], ctx->field_bytes, ctx->ex, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ex_a");
        ascendwave::check(aclrtMemcpyAsync(hist[4], ctx->field_bytes, ctx->ey, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ey_a");
        ascendwave::check(aclrtMemcpyAsync(hist[5], ctx->field_bytes, ctx->ez, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ez_a");
    }
}

extern "C" int aw_m3_checkpoint_abi() { return 1; }

extern "C" void aw_m3_free(void* ptr) {
    if (!ptr) return;
    auto* ctx = static_cast<M3Context*>(ptr);
    ascendwave::DeviceGuard deviceGuard(ctx->cfg.device, std::nothrow);
    if (deviceGuard.ok() && ctx->stream) (void)aclrtSynchronizeStream(ctx->stream);
    ctx->ring.release();
    ctx->pool.release();
    if (deviceGuard.ok() && ctx->stream) (void)aclrtDestroyStream(ctx->stream);
    delete ctx;
}

extern "C" int aw_m3_forward(
    const M3Config* cfg,
    const float* ca_host,
    const float* cb_host,
    const int32_t* src_host,
    const int32_t* rec_host,
    const float* q_host,
    float* out_host,
    float* ez_final_host,
    size_t out_elems,
    void** ctx_out,
    M3Stats* stats) {
    M3Context* ctx = nullptr;
    try {
    if (ctx_out) *ctx_out = nullptr;
    ascendwave::initialize();
    ascendwave::DeviceGuard deviceGuard(cfg->device);
    ctx = new M3Context();
    ctx->cfg = *cfg;
    const auto& c = ctx->cfg;
    ctx->pool.device = c.device;
    ctx->ring.pool.device = c.device;
    int32_t aiv_cores = ascendwave::queryDeviceInfo(c.device).aivCores;
    if (aiv_cores < 1) throw std::runtime_error("no vector cores");
    ctx->block_dim = static_cast<uint32_t>(aiv_cores);
    ascendwave::check(aclrtCreateStream(&ctx->stream), "aclrtCreateStream");

    size_t vol_elems = static_cast<size_t>(c.nz) * c.ny * c.pitch;
    size_t vol_bytes = vol_elems * sizeof(float);
    size_t field_elems = static_cast<size_t>(c.shots) * vol_elems;
    ctx->field_bytes = field_elems * sizeof(float);

    ctx->ca  = ctx->pool.alloc(vol_bytes);
    ctx->cb  = ctx->pool.alloc(vol_bytes);
    ctx->src = ctx->pool.alloc(static_cast<size_t>(c.shots) * c.ns * sizeof(int32_t));
    ctx->rec = ctx->pool.alloc(static_cast<size_t>(c.shots) * c.nr * sizeof(int32_t));
    ctx->q   = ctx->pool.alloc(static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float));

    size_t alloc_field_bytes = ctx->field_bytes + 256;
    ctx->ex = ctx->pool.alloc(alloc_field_bytes);
    ctx->ey = ctx->pool.alloc(alloc_field_bytes);
    ctx->ez = ctx->pool.alloc(alloc_field_bytes);
    ctx->hx = ctx->pool.alloc(alloc_field_bytes);
    ctx->hy = ctx->pool.alloc(alloc_field_bytes);
    ctx->hz = ctx->pool.alloc(alloc_field_bytes);
    void* out_dev = ctx->pool.alloc(out_elems * sizeof(float));

    ascendwave::check(aclrtMemcpy(ctx->ca, vol_bytes, ca_host, vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d ca");
    ascendwave::check(aclrtMemcpy(ctx->cb, vol_bytes, cb_host, vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d cb");
    ascendwave::check(aclrtMemcpy(ctx->src, static_cast<size_t>(c.shots) * c.ns * sizeof(int32_t), src_host, static_cast<size_t>(c.shots) * c.ns * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d src");
    ascendwave::check(aclrtMemcpy(ctx->rec, static_cast<size_t>(c.shots) * c.nr * sizeof(int32_t), rec_host, static_cast<size_t>(c.shots) * c.nr * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d rec");
    ascendwave::check(aclrtMemcpy(ctx->q, static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float), q_host, static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d q");

    std::array<void*, 6> state_ptrs = {ctx->ex, ctx->ey, ctx->ez, ctx->hx, ctx->hy, ctx->hz};
    for (int i = 0; i < 6; ++i) {
        ascendwave::check(aclrtMemsetAsync(state_ptrs[i], ctx->field_bytes, 0, ctx->field_bytes, ctx->stream), "memset state");
    }

    if (c.save) {
        ctx->ring.init(c.nt, c.checkpoint, ctx->field_bytes);
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync init");
    auto t0 = std::chrono::steady_clock::now();

    for (int32_t t = 0; t < c.nt; ++t) {
        if (t % c.receiver_stride == 0) {
            int32_t rec_t = t / c.receiver_stride;
            aw_m3_record_kernel<<<ctx->block_dim, nullptr, ctx->stream>>>(
                (GM_ADDR)(ctx->ez), (GM_ADDR)(ctx->rec), (GM_ADDR)(out_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(vol_elems));
        }
        if (c.save) {
            ctx->ring.save_checkpoint(t, state_ptrs, ctx->stream);
            void* hist[6] = {nullptr};
            bool cap = ctx->ring.step_buffers(t, hist);
            m3_step_fwd(ctx, t, cap, hist);
        } else {
            void* hist[6] = {nullptr};
            m3_step_fwd(ctx, t, false, hist);
        }
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync fwd");
    auto t1 = std::chrono::steady_clock::now();
    stats->compute = std::chrono::duration<double>(t1 - t0).count();
    stats->bytes = ctx->pool.total_bytes + (c.save ? ctx->ring.total_bytes() : 0);

    ascendwave::check(aclrtMemcpy(out_host, out_elems * sizeof(float), out_dev, out_elems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "d2h out");
    ascendwave::check(aclrtMemcpy(ez_final_host, ctx->field_bytes, ctx->ez, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h ez");

    if (c.save) {
        *ctx_out = ctx;
    } else {
        *ctx_out = nullptr;
        aw_m3_free(ctx);
    }
    return 0;
    } catch (const std::exception& e) {
        if (ctx) aw_m3_free(ctx);
        std::fprintf(stderr, "[aw_m3_forward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        if (ctx) aw_m3_free(ctx);
        std::fprintf(stderr, "[aw_m3_forward] unknown error\n");
        return -1;
    }
}

extern "C" int aw_m3_backward(
    void* ptr,
    const float* grad_host,
    const float* dca_deps_host,
    const float* dca_dsig_host,
    const float* dcb_deps_host,
    const float* dcb_dsig_host,
    float* geps_host,
    float* gsig_host,
    float* gq_host,
    size_t grad_elems) {
    try {
    auto* ctx = static_cast<M3Context*>(ptr);
    const auto& c = ctx->cfg;
    ascendwave::DeviceGuard deviceGuard(c.device);

    size_t vol_elems = static_cast<size_t>(c.nz) * c.ny * c.pitch;
    size_t vol_bytes = vol_elems * sizeof(float);
    uint32_t bd = ctx->block_dim;
    float inv_dz = 1.0f / c.dz;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;

    M3Pool bpool;
    bpool.device = c.device;
    ascendwave::StreamSyncGuard bwdSync{ctx->stream, true};
    void* grad_dev     = bpool.alloc(grad_elems * sizeof(float));
    void* dca_deps_dev = bpool.alloc(vol_bytes);
    void* dca_dsig_dev = bpool.alloc(vol_bytes);
    void* dcb_deps_dev = bpool.alloc(vol_bytes);
    void* dcb_dsig_dev = bpool.alloc(vol_bytes);
    void* geps_dev     = bpool.alloc(vol_bytes);
    void* gsig_dev     = bpool.alloc(vol_bytes);
    size_t gq_bytes    = static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float);
    void* gq_dev       = bpool.alloc(gq_bytes);

    void* lex   = bpool.alloc(ctx->field_bytes + 256);
    void* ley   = bpool.alloc(ctx->field_bytes + 256);
    void* lez   = bpool.alloc(ctx->field_bytes + 256);
    void* lhx   = bpool.alloc(ctx->field_bytes + 256);
    void* lhy   = bpool.alloc(ctx->field_bytes + 256);
    void* lhz   = bpool.alloc(ctx->field_bytes + 256);
    void* lcx   = bpool.alloc(ctx->field_bytes + 256);
    void* lcy   = bpool.alloc(ctx->field_bytes + 256);
    void* lcz   = bpool.alloc(ctx->field_bytes + 256);
    void* ez_ns = bpool.alloc(ctx->field_bytes + 256);

    ascendwave::check(aclrtMemcpy(grad_dev, grad_elems * sizeof(float), grad_host, grad_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d grad");
    ascendwave::check(aclrtMemcpy(dca_deps_dev, vol_bytes, dca_deps_host, vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcae");
    ascendwave::check(aclrtMemcpy(dca_dsig_dev, vol_bytes, dca_dsig_host, vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcas");
    ascendwave::check(aclrtMemcpy(dcb_deps_dev, vol_bytes, dcb_deps_host, vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcbe");
    ascendwave::check(aclrtMemcpy(dcb_dsig_dev, vol_bytes, dcb_dsig_host, vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcbs");

    std::array<void*, 9> adj_ptrs = {lex, ley, lez, lhx, lhy, lhz, lcx, lcy, lcz};
    for (int i = 0; i < 9; ++i) {
        ascendwave::check(aclrtMemsetAsync(adj_ptrs[i], ctx->field_bytes + 256, 0, ctx->field_bytes + 256, ctx->stream), "memset adj");
    }
    ascendwave::check(aclrtMemsetAsync(geps_dev, vol_bytes, 0, vol_bytes, ctx->stream), "memset geps");
    ascendwave::check(aclrtMemsetAsync(gsig_dev, vol_bytes, 0, vol_bytes, ctx->stream), "memset gsig");
    ascendwave::check(aclrtMemsetAsync(gq_dev, gq_bytes, 0, gq_bytes, ctx->stream), "memset gq");

    std::array<void*, 6> state_ptrs = {ctx->ex, ctx->ey, ctx->ez, ctx->hx, ctx->hy, ctx->hz};

    for (int32_t t = c.nt - 1; t >= 0; --t) {
        void* hist[6] = {nullptr};
        ctx->ring.ensure_step(t, state_ptrs, ctx->stream, [&](int32_t rt, void* rhist[6], bool cap) {
            m3_step_fwd(ctx, rt, cap, rhist);
        }, hist);

        // 1) Adjoint of source injection
        if (c.ns > 0) {
            aw_m3_adj_source_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(lez), (GM_ADDR)(ctx->cb),
                (GM_ADDR)(dcb_deps_dev), (GM_ADDR)(dcb_dsig_dev),
                (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q), (GM_ADDR)(gq_dev),
                (GM_ADDR)(geps_dev), (GM_ADDR)(gsig_dev),
                c.shots, c.ns, c.nt, t, static_cast<int32_t>(vol_elems));
        }

        // 2) Gradient accumulation for epsilon_r, sigma
        if (hist[0] && hist[5]) {
            ascendwave::check(aclrtMemcpyAsync(ez_ns, ctx->field_bytes, hist[5], ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ez_ns");
            if (c.ns > 0) {
                aw_m3_inject_source_kernel<<<bd, nullptr, ctx->stream>>>(
                    (GM_ADDR)(ez_ns), (GM_ADDR)(ctx->cb),
                    (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
                    c.shots, c.ns, c.nt, t, static_cast<int32_t>(vol_elems), 1.0f);
            }
            aw_m3_bwd_grad_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(lex), (GM_ADDR)(ley), (GM_ADDR)(lez),
                (GM_ADDR)(hist[0]), (GM_ADDR)(hist[1]), (GM_ADDR)(hist[2]),
                (GM_ADDR)(hist[3]), (GM_ADDR)(hist[4]), (GM_ADDR)(ez_ns),
                (GM_ADDR)(ctx->ca), (GM_ADDR)(ctx->cb),
                (GM_ADDR)(dca_deps_dev), (GM_ADDR)(dca_dsig_dev),
                (GM_ADDR)(dcb_deps_dev), (GM_ADDR)(dcb_dsig_dev),
                (GM_ADDR)(geps_dev), (GM_ADDR)(gsig_dev),
                c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx);
        }

        // 3) Adjoint of Ex, Ey, Ez -> lhx, lhy, lhz (reuses aw_m3_fwd_h_kernel with db=-1.0f)
        aw_m3_bwd_e_prep_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(lex), (GM_ADDR)(ley), (GM_ADDR)(lez),
            (GM_ADDR)(lcx), (GM_ADDR)(lcy), (GM_ADDR)(lcz),
            (GM_ADDR)(ctx->ca), (GM_ADDR)(ctx->cb),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx);

        aw_m3_fwd_h_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(lcx), (GM_ADDR)(lcy), (GM_ADDR)(lcz),
            (GM_ADDR)(lhx), (GM_ADDR)(lhy), (GM_ADDR)(lhz),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
            inv_dz, inv_dy, inv_dx, -1.0f);

        // 4) Adjoint of Hx, Hy, Hz -> lex, ley, lez
        aw_m3_bwd_h_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(lex), (GM_ADDR)(ley), (GM_ADDR)(lez),
            (GM_ADDR)(lhx), (GM_ADDR)(lhy), (GM_ADDR)(lhz),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
            inv_dz, inv_dy, inv_dx, c.db);

        // 5) Adjoint of receiver recording
        if (t % c.receiver_stride == 0) {
            int32_t rec_t = t / c.receiver_stride;
            aw_m3_inject_rec_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(lez), (GM_ADDR)(ctx->rec), (GM_ADDR)(grad_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(vol_elems));
        }
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync bwd");
    bwdSync.armed = false;
    ascendwave::check(aclrtMemcpy(geps_host, vol_bytes, geps_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h geps");
    ascendwave::check(aclrtMemcpy(gsig_host, vol_bytes, gsig_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gsig");
    ascendwave::check(aclrtMemcpy(gq_host, gq_bytes, gq_dev, gq_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gq");
    bpool.release();
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_m3_backward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_m3_backward] unknown error\n");
        return -1;
    }
}
