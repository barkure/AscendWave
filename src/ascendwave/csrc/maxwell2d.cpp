#include "runtime.h"
#include "checkpoint.h"
#include "maxwell2d_kernels.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

struct M2Pool {
    int device = 0;
    std::vector<std::pair<void*, size_t>> allocs;
    uint64_t total_bytes = 0;

    M2Pool() = default;
    M2Pool(const M2Pool&) = delete;
    M2Pool& operator=(const M2Pool&) = delete;
    ~M2Pool() noexcept { release(); }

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

struct M2CheckpointRing {
    M2Pool pool;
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
            ckpt_storage = pool.alloc(static_cast<size_t>(n_ckpt) * 7 * field_bytes);
        }
        hist_storage = pool.alloc(static_cast<size_t>(hist_slots) * 2 * field_bytes);
        replayed_seg = -1;
    }

    void save_checkpoint(int32_t t, const std::array<void*, 7>& fields, aclrtStream stream) {
        if (interval > 0 && (t % interval == 0)) {
            int32_t slot = t / interval;
            ascendwave::transferCheckpoint<7>(ckpt_storage, static_cast<size_t>(slot), field_bytes, fields, false, stream);
        }
    }

    bool step_buffers(int32_t t, void* hist[2]) {
        int32_t slot = (interval <= 0) ? t : (t % interval);
        auto* base = static_cast<uint8_t*>(hist_storage) + static_cast<size_t>(slot) * 2 * field_bytes;
        hist[0] = base;
        hist[1] = base + field_bytes;
        return true;
    }

    template <typename StepFn>
    void ensure_step(int32_t t, const std::array<void*, 7>& fields, aclrtStream stream, StepFn&& step_fn, void* hist[2]) {
        if (interval <= 0) {
            step_buffers(t, hist);
            return;
        }
        int32_t seg = t / interval;
        if (replayed_seg != seg) {
            ascendwave::transferCheckpoint<7>(ckpt_storage, static_cast<size_t>(seg), field_bytes, fields, true, stream);
            int32_t t_start = seg * interval;
            int32_t t_end = std::min(nt, t_start + interval);
            for (int32_t rt = t_start; rt < t_end; ++rt) {
                void* rhist[2] = {nullptr, nullptr};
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

struct M2Config {
    int32_t ny, pitch, ly, lx, shots, nt, ns, nr;
    int32_t device, save, checkpoint, receiver_stride, sample_steps, profiles_len;
    float dy, dx, db;
};

struct M2Stats {
    double compute;
    uint64_t bytes;
};

struct M2Context {
    M2Config cfg{};
    uint32_t block_dim = 0;
    aclrtStream stream{};
    M2Pool pool{};
    void *ca{}, *cb{}, *profiles{};
    void *bey{}, *aey{}, *bhy{}, *ahy{}, *bex{}, *aex{}, *bhx{}, *ahx{};
    void *src{}, *rec{}, *q{};
    void *ez{}, *hx{}, *hy{}, *pe_y{}, *pe_x{}, *ph_y{}, *ph_x{};
    M2CheckpointRing ring{};
    size_t field_bytes{};
};

static inline void m2_step_fwd(M2Context* ctx, int32_t t, bool capture, void* ez_prev, void* ez_after) {
    const auto& c = ctx->cfg;
    uint32_t bd = ctx->block_dim;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;

    aw_m2_fwd_hx_hy_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->ez), (GM_ADDR)(ctx->hx), (GM_ADDR)(ctx->hy),
        (GM_ADDR)(ctx->ph_y), (GM_ADDR)(ctx->ph_x),
        (GM_ADDR)(ctx->bhy), (GM_ADDR)(ctx->ahy),
        (GM_ADDR)(ctx->bhx), (GM_ADDR)(ctx->ahx),
        c.shots, c.ny, c.pitch, c.ly, c.lx, inv_dy, inv_dx, c.db);

    if (capture && ez_prev) {
        ascendwave::check(aclrtMemcpyAsync(ez_prev, ctx->field_bytes, ctx->ez, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ez_prev");
    }

    aw_m2_fwd_ez_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->ez), (GM_ADDR)(ctx->hx), (GM_ADDR)(ctx->hy),
        (GM_ADDR)(ctx->pe_y), (GM_ADDR)(ctx->pe_x),
        (GM_ADDR)(ctx->ca), (GM_ADDR)(ctx->cb),
        (GM_ADDR)(ctx->bey), (GM_ADDR)(ctx->aey),
        (GM_ADDR)(ctx->bex), (GM_ADDR)(ctx->aex),
        c.shots, c.ny, c.pitch, c.ly, c.lx, inv_dy, inv_dx);

    if (c.ns > 0) {
        aw_m2_inject_source_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(ctx->ez), (GM_ADDR)(ctx->cb),
            (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
            c.shots, c.ns, c.nt, t, c.ny * c.pitch, -1.0f);
    }

    if (capture && ez_after) {
        ascendwave::check(aclrtMemcpyAsync(ez_after, ctx->field_bytes, ctx->ez, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ez_after");
    }
}

extern "C" int aw_m2_checkpoint_abi() { return 1; }

extern "C" void aw_m2_free(void* ptr) {
    if (!ptr) return;
    auto* ctx = static_cast<M2Context*>(ptr);
    ascendwave::DeviceGuard deviceGuard(ctx->cfg.device, std::nothrow);
    if (deviceGuard.ok() && ctx->stream) (void)aclrtSynchronizeStream(ctx->stream);
    ctx->ring.release();
    ctx->pool.release();
    if (deviceGuard.ok() && ctx->stream) (void)aclrtDestroyStream(ctx->stream);
    delete ctx;
}

extern "C" int aw_m2_forward(
    const M2Config* cfg,
    const float* ca_host,
    const float* cb_host,
    const float* profiles_host,
    const int32_t* src_host,
    const int32_t* rec_host,
    const float* q_host,
    float* out_host,
    float* ez_final_host,
    size_t out_elems,
    void** ctx_out,
    M2Stats* stats) {
    M2Context* ctx = nullptr;
    try {
    if (ctx_out) *ctx_out = nullptr;
    ascendwave::initialize();
    ascendwave::DeviceGuard deviceGuard(cfg->device);
    ctx = new M2Context();
    ctx->cfg = *cfg;
    const auto& c = ctx->cfg;
    ctx->pool.device = c.device;
    ctx->ring.pool.device = c.device;
    int32_t aiv_cores = ascendwave::queryDeviceInfo(c.device).aivCores;
    if (aiv_cores < 1) throw std::runtime_error("no vector cores");
    ctx->block_dim = static_cast<uint32_t>(aiv_cores);
    ascendwave::check(aclrtCreateStream(&ctx->stream), "aclrtCreateStream");

    size_t plane_elems = static_cast<size_t>(c.ny) * c.pitch;
    size_t plane_bytes = plane_elems * sizeof(float);
    size_t field_elems = static_cast<size_t>(c.shots) * plane_elems;
    ctx->field_bytes = field_elems * sizeof(float);

    ctx->ca = ctx->pool.alloc(plane_bytes);
    ctx->cb = ctx->pool.alloc(plane_bytes);
    ctx->profiles = ctx->pool.alloc(static_cast<size_t>(c.profiles_len) * sizeof(float));
    ctx->src = ctx->pool.alloc(static_cast<size_t>(c.shots) * c.ns * sizeof(int32_t));
    ctx->rec = ctx->pool.alloc(static_cast<size_t>(c.shots) * c.nr * sizeof(int32_t));
    ctx->q   = ctx->pool.alloc(static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float));

    size_t alloc_field_bytes = ctx->field_bytes + 256;
    ctx->ez   = ctx->pool.alloc(alloc_field_bytes);
    ctx->hx   = ctx->pool.alloc(alloc_field_bytes);
    ctx->hy   = ctx->pool.alloc(alloc_field_bytes);
    ctx->pe_y = ctx->pool.alloc(alloc_field_bytes);
    ctx->pe_x = ctx->pool.alloc(alloc_field_bytes);
    ctx->ph_y = ctx->pool.alloc(alloc_field_bytes);
    ctx->ph_x = ctx->pool.alloc(alloc_field_bytes);
    void* out_dev = ctx->pool.alloc(out_elems * sizeof(float));

    ascendwave::check(aclrtMemcpy(ctx->ca, plane_bytes, ca_host, plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d ca");
    ascendwave::check(aclrtMemcpy(ctx->cb, plane_bytes, cb_host, plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d cb");
    ascendwave::check(aclrtMemcpy(ctx->profiles, static_cast<size_t>(c.profiles_len) * sizeof(float), profiles_host, static_cast<size_t>(c.profiles_len) * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d prof");
    ascendwave::check(aclrtMemcpy(ctx->src, static_cast<size_t>(c.shots) * c.ns * sizeof(int32_t), src_host, static_cast<size_t>(c.shots) * c.ns * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d src");
    ascendwave::check(aclrtMemcpy(ctx->rec, static_cast<size_t>(c.shots) * c.nr * sizeof(int32_t), rec_host, static_cast<size_t>(c.shots) * c.nr * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d rec");
    ascendwave::check(aclrtMemcpy(ctx->q, static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float), q_host, static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d q");

    float* prof_base = static_cast<float*>(ctx->profiles);
    ctx->bey = prof_base;
    ctx->aey = prof_base + c.ly;
    ctx->bhy = prof_base + 2 * c.ly;
    ctx->ahy = prof_base + 3 * c.ly;
    ctx->bex = prof_base + 4 * c.ly;
    ctx->aex = prof_base + 4 * c.ly + c.pitch;
    ctx->bhx = prof_base + 4 * c.ly + 2 * c.pitch;
    ctx->ahx = prof_base + 4 * c.ly + 3 * c.pitch;

    std::array<void*, 7> state_ptrs = {ctx->ez, ctx->hx, ctx->hy, ctx->pe_y, ctx->pe_x, ctx->ph_y, ctx->ph_x};
    for (int i = 0; i < 7; ++i) {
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
            aw_m2_record_kernel<<<ctx->block_dim, nullptr, ctx->stream>>>(
                (GM_ADDR)(ctx->ez), (GM_ADDR)(ctx->rec), (GM_ADDR)(out_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(plane_elems));
        }
        if (c.save) {
            ctx->ring.save_checkpoint(t, state_ptrs, ctx->stream);
            void* hist[2] = {nullptr, nullptr};
            bool cap = ctx->ring.step_buffers(t, hist);
            m2_step_fwd(ctx, t, cap, hist[0], hist[1]);
        } else {
            m2_step_fwd(ctx, t, false, nullptr, nullptr);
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
        aw_m2_free(ctx);
    }
    return 0;
    } catch (const std::exception& e) {
        if (ctx) aw_m2_free(ctx);
        std::fprintf(stderr, "[aw_m2_forward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        if (ctx) aw_m2_free(ctx);
        std::fprintf(stderr, "[aw_m2_forward] unknown error\n");
        return -1;
    }
}

extern "C" int aw_m2_backward(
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
    auto* ctx = static_cast<M2Context*>(ptr);
    const auto& c = ctx->cfg;
    ascendwave::DeviceGuard deviceGuard(c.device);

    size_t plane_elems = static_cast<size_t>(c.ny) * c.pitch;
    size_t plane_bytes = plane_elems * sizeof(float);
    size_t field_elems = static_cast<size_t>(c.shots) * plane_elems;
    uint32_t bd = ctx->block_dim;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;

    M2Pool bpool;
    bpool.device = c.device;
    ascendwave::StreamSyncGuard bwdSync{ctx->stream, true};
    void* grad_dev     = bpool.alloc(grad_elems * sizeof(float));
    void* dca_deps_dev = bpool.alloc(plane_bytes);
    void* dca_dsig_dev = bpool.alloc(plane_bytes);
    void* dcb_deps_dev = bpool.alloc(plane_bytes);
    void* dcb_dsig_dev = bpool.alloc(plane_bytes);
    void* geps_dev     = bpool.alloc(plane_bytes);
    void* gsig_dev     = bpool.alloc(plane_bytes);
    void* gq_dev       = bpool.alloc(static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float));

    void* lez   = bpool.alloc(ctx->field_bytes + 256);
    void* lhx   = bpool.alloc(ctx->field_bytes + 256);
    void* lhy   = bpool.alloc(ctx->field_bytes + 256);
    void* lpe_y = bpool.alloc(ctx->field_bytes + 256);
    void* lpe_x = bpool.alloc(ctx->field_bytes + 256);
    void* lph_y = bpool.alloc(ctx->field_bytes + 256);
    void* lph_x = bpool.alloc(ctx->field_bytes + 256);
    void* ez_ns = bpool.alloc(ctx->field_bytes + 256);
    void* tmp_y = bpool.alloc(ctx->field_bytes + 256);
    void* tmp_x = bpool.alloc(ctx->field_bytes + 256);

    ascendwave::check(aclrtMemcpy(grad_dev, grad_elems * sizeof(float), grad_host, grad_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d grad");
    ascendwave::check(aclrtMemcpy(dca_deps_dev, plane_bytes, dca_deps_host, plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcae");
    ascendwave::check(aclrtMemcpy(dca_dsig_dev, plane_bytes, dca_dsig_host, plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcas");
    ascendwave::check(aclrtMemcpy(dcb_deps_dev, plane_bytes, dcb_deps_host, plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcbe");
    ascendwave::check(aclrtMemcpy(dcb_dsig_dev, plane_bytes, dcb_dsig_host, plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d dcbs");

    std::array<void*, 9> adj_ptrs = {lez, lhx, lhy, lpe_y, lpe_x, lph_y, lph_x, tmp_y, tmp_x};
    for (int i = 0; i < 9; ++i) {
        ascendwave::check(aclrtMemsetAsync(adj_ptrs[i], ctx->field_bytes + 256, 0, ctx->field_bytes + 256, ctx->stream), "memset adj");
    }
    ascendwave::check(aclrtMemsetAsync(geps_dev, plane_bytes, 0, plane_bytes, ctx->stream), "memset geps");
    ascendwave::check(aclrtMemsetAsync(gsig_dev, plane_bytes, 0, plane_bytes, ctx->stream), "memset gsig");
    size_t gq_bytes = static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float);
    ascendwave::check(aclrtMemsetAsync(gq_dev, gq_bytes, 0, gq_bytes, ctx->stream), "memset gq");

    std::array<void*, 7> state_ptrs = {ctx->ez, ctx->hx, ctx->hy, ctx->pe_y, ctx->pe_x, ctx->ph_y, ctx->ph_x};

    for (int32_t t = c.nt - 1; t >= 0; --t) {
        void* hist[2] = {nullptr, nullptr};
        ctx->ring.ensure_step(t, state_ptrs, ctx->stream, [&](int32_t rt, void* rhist[2], bool cap) {
            m2_step_fwd(ctx, rt, cap, rhist[0], rhist[1]);
        }, hist);

        if (c.ns > 0) {
            aw_m2_adj_source_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(lez), (GM_ADDR)(ctx->cb),
                (GM_ADDR)(dcb_deps_dev), (GM_ADDR)(dcb_dsig_dev),
                (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
                (GM_ADDR)(gq_dev), (GM_ADDR)(geps_dev), (GM_ADDR)(gsig_dev),
                c.shots, c.ns, c.nt, t, static_cast<int32_t>(plane_elems));
        }

        if (hist[0] && hist[1]) {
            ascendwave::check(aclrtMemcpyAsync(ez_ns, ctx->field_bytes, hist[1], ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "ez_ns");
            if (c.ns > 0) {
                aw_m2_inject_source_kernel<<<bd, nullptr, ctx->stream>>>(
                    (GM_ADDR)(ez_ns), (GM_ADDR)(ctx->cb),
                    (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
                    c.shots, c.ns, c.nt, t, static_cast<int32_t>(plane_elems), 1.0f);
            }
            aw_m2_bwd_ez_grad_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(lez), (GM_ADDR)(hist[0]), (GM_ADDR)(ez_ns),
                (GM_ADDR)(ctx->ca), (GM_ADDR)(ctx->cb),
                (GM_ADDR)(dca_deps_dev), (GM_ADDR)(dca_dsig_dev),
                (GM_ADDR)(dcb_deps_dev), (GM_ADDR)(dcb_dsig_dev),
                (GM_ADDR)(geps_dev), (GM_ADDR)(gsig_dev),
                c.shots, c.ny, c.pitch, c.ly, c.lx);
        }

        aw_m2_bwd_ez_prep_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(lez), (GM_ADDR)(lpe_y), (GM_ADDR)(lpe_x),
            (GM_ADDR)(tmp_y), (GM_ADDR)(tmp_x),
            (GM_ADDR)(ctx->ca), (GM_ADDR)(ctx->cb),
            (GM_ADDR)(ctx->bey), (GM_ADDR)(ctx->aey),
            (GM_ADDR)(ctx->bex), (GM_ADDR)(ctx->aex),
            c.shots, c.ny, c.pitch, c.ly, c.lx, inv_dy, inv_dx);

        aw_m2_bwd_ez_gather_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(lhx), (GM_ADDR)(lhy), (GM_ADDR)(tmp_y), (GM_ADDR)(tmp_x),
            c.shots, c.ny, c.pitch, c.ly, c.lx);

        aw_m2_bwd_h_prep_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(lhx), (GM_ADDR)(lhy), (GM_ADDR)(lph_y), (GM_ADDR)(lph_x),
            (GM_ADDR)(tmp_y), (GM_ADDR)(tmp_x),
            (GM_ADDR)(ctx->bhy), (GM_ADDR)(ctx->ahy),
            (GM_ADDR)(ctx->bhx), (GM_ADDR)(ctx->ahx),
            c.shots, c.ny, c.pitch, c.ly, c.lx, inv_dy, inv_dx, c.db);

        aw_m2_bwd_h_gather_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(lez), (GM_ADDR)(tmp_y), (GM_ADDR)(tmp_x),
            c.shots, c.ny, c.pitch, c.ly, c.lx);

        if (t % c.receiver_stride == 0) {
            int32_t rec_t = t / c.receiver_stride;
            aw_m2_inject_rec_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(lez), (GM_ADDR)(ctx->rec), (GM_ADDR)(grad_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(plane_elems));
        }
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync bwd");
    bwdSync.armed = false;
    ascendwave::check(aclrtMemcpy(geps_host, plane_bytes, geps_dev, plane_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h geps");
    ascendwave::check(aclrtMemcpy(gsig_host, plane_bytes, gsig_dev, plane_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gsig");
    ascendwave::check(aclrtMemcpy(gq_host, static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float), gq_dev, static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "d2h gq");
    bpool.release();
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_m2_backward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_m2_backward] unknown error\n");
        return -1;
    }
}
