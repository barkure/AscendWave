#include "elastic2d_kernels.h"
#include "checkpoint.h"
#include "runtime.h"

#include <acl/acl.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace {

struct E2Config {
    int32_t device;
    int32_t ny, nx, pitch, ly, lx;
    int32_t pml_y0, pml_y1, pml_x0, pml_x1;
    int32_t shots, ns, nr, nt;
    int32_t receiver_stride, sample_steps;
    int32_t save, checkpoint;
    float dy, dx, dt;
};

struct E2Stats {
    double compute;
    size_t bytes;
};

struct E2Pool {
    int device = 0;
    std::vector<std::pair<void*, size_t>> allocs;
    size_t total_bytes = 0;

    E2Pool() = default;
    E2Pool(const E2Pool&) = delete;
    E2Pool& operator=(const E2Pool&) = delete;
    ~E2Pool() noexcept { release(); }

    void* alloc(size_t bytes) {
        if (bytes == 0) bytes = 64;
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

struct E2Ring {
    int32_t nt = 0;
    int32_t interval = 0;
    size_t field_bytes = 0;
    int32_t window_len = 0;
    int32_t active_start = -1;
    std::vector<std::array<void*, 13>> ckpts;
    std::vector<std::array<void*, 5>> hist; // fy, fx, eyy, exx, exy
    E2Pool pool;

    void init(int32_t nt_, int32_t interval_, size_t field_bytes_) {
        nt = nt_;
        interval = interval_;
        field_bytes = field_bytes_;
        size_t stride = (field_bytes + 256 + 255) & ~size_t(255);
        if (interval <= 0) {
            window_len = nt;
            hist.resize(nt);
            auto* hbase = static_cast<uint8_t*>(
                pool.alloc(static_cast<size_t>(nt) * 5 * stride));
            for (int32_t t = 0; t < nt; ++t) {
                for (int k = 0; k < 5; ++k) {
                    hist[t][k] = hbase + (static_cast<size_t>(t) * 5 + k) * stride;
                }
            }
            active_start = 0;
        } else {
            int32_t n_ckpts = (nt + interval - 1) / interval;
            ckpts.resize(n_ckpts);
            auto* cbase = static_cast<uint8_t*>(
                pool.alloc(static_cast<size_t>(n_ckpts) * 13 * stride));
            for (int32_t c = 0; c < n_ckpts; ++c) {
                for (int k = 0; k < 13; ++k) {
                    ckpts[c][k] = cbase + (static_cast<size_t>(c) * 13 + k) * stride;
                }
            }
            window_len = interval;
            hist.resize(window_len);
            auto* hbase = static_cast<uint8_t*>(
                pool.alloc(static_cast<size_t>(window_len) * 5 * stride));
            for (int32_t s = 0; s < window_len; ++s) {
                for (int k = 0; k < 5; ++k) {
                    hist[s][k] = hbase + (static_cast<size_t>(s) * 5 + k) * stride;
                }
            }
            active_start = -1;
        }
    }

    size_t total_bytes() const { return pool.total_bytes; }

    void save_checkpoint(int32_t t, const std::array<void*, 13>& state, aclrtStream stream) {
        if (interval <= 0) return;
        if (t % interval == 0) {
            int32_t idx = t / interval;
            for (int k = 0; k < 13; ++k) {
                ascendwave::check(aclrtMemcpyAsync(ckpts[idx][k], field_bytes, state[k], field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream), "e2 save ckpt");
            }
        }
    }

    bool step_buffers(int32_t t, void* out_hist[5]) {
        if (interval <= 0) {
            for (int k = 0; k < 5; ++k) out_hist[k] = hist[t][k];
            return true;
        }
        for (int k = 0; k < 5; ++k) out_hist[k] = nullptr;
        return false;
    }

    template <typename StepFn>
    void ensure_step(int32_t t, const std::array<void*, 13>& state, aclrtStream stream, StepFn step_fn, void* out_hist[5]) {
        if (interval <= 0) {
            for (int k = 0; k < 5; ++k) out_hist[k] = hist[t][k];
            return;
        }
        int32_t base = (t / interval) * interval;
        if (active_start != base) {
            int32_t idx = base / interval;
            for (int k = 0; k < 13; ++k) {
                ascendwave::check(aclrtMemcpyAsync(state[k], field_bytes, ckpts[idx][k], field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream), "e2 load ckpt");
            }
            int32_t end = base + interval;
            if (end > nt) end = nt;
            for (int32_t rt = base; rt < end; ++rt) {
                int32_t slot = rt - base;
                void* sh[5] = {hist[slot][0], hist[slot][1], hist[slot][2], hist[slot][3], hist[slot][4]};
                step_fn(rt, sh, true);
            }
            active_start = base;
        }
        int32_t slot = t - base;
        for (int k = 0; k < 5; ++k) out_hist[k] = hist[slot][k];
    }

    void release() {
        pool.release();
        ckpts.clear();
        hist.clear();
    }
};

struct E2Context {
    E2Config cfg;
    uint32_t block_dim = 0;
    aclrtStream stream = nullptr;
    size_t plane_bytes = 0;
    size_t field_bytes = 0;

    void* lamb = nullptr;
    void* l2m = nullptr;
    void* muxy = nullptr;
    void* by = nullptr;
    void* bx = nullptr;
    void* profiles = nullptr; // by_c(ly), ay_c(ly), bx_c(pitch), ax_c(pitch)
    float* by_c = nullptr;
    float* ay_c = nullptr;
    float* bx_c = nullptr;
    float* ax_c = nullptr;
    void* src = nullptr;
    void* rec = nullptr;
    void* q = nullptr;

    // 13 state fields
    void* vy = nullptr;
    void* vx = nullptr;
    void* syy = nullptr;
    void* sxx = nullptr;
    void* sxy = nullptr;
    void* p_syy_y = nullptr;
    void* p_sxy_x = nullptr;
    void* p_sxy_y = nullptr;
    void* p_sxx_x = nullptr;
    void* p_vy_y = nullptr;
    void* p_vx_x = nullptr;
    void* p_vx_y = nullptr;
    void* p_vy_x = nullptr;

    E2Pool pool;
    E2Ring ring;
};

static void e2_step_fwd(E2Context* ctx, int32_t t, bool cap, void* hist[5]) {
    const auto& c = ctx->cfg;
    uint32_t bd = ctx->block_dim;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;
    int32_t plane = c.ny * c.pitch;

    aw_e2_fwd_v_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->vy), (GM_ADDR)(ctx->vx),
        (GM_ADDR)(ctx->syy), (GM_ADDR)(ctx->sxx), (GM_ADDR)(ctx->sxy),
        (GM_ADDR)(ctx->p_syy_y), (GM_ADDR)(ctx->p_sxy_x),
        (GM_ADDR)(ctx->p_sxy_y), (GM_ADDR)(ctx->p_sxx_x),
        (GM_ADDR)(ctx->by), (GM_ADDR)(ctx->bx),
        (GM_ADDR)(ctx->by_c), (GM_ADDR)(ctx->ay_c),
        (GM_ADDR)(ctx->bx_c), (GM_ADDR)(ctx->ax_c),
        (GM_ADDR)(cap ? hist[0] : nullptr), (GM_ADDR)(cap ? hist[1] : nullptr),
        c.shots, c.ny, c.pitch, c.ly, c.lx,
        c.pml_y0, c.pml_y1, c.pml_x0, c.pml_x1,
        inv_dy, inv_dx, c.dt, cap ? 1 : 0);

    if (c.ns > 0) {
        aw_e2_inject_source_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(ctx->vy), (GM_ADDR)(ctx->by),
            (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
            c.shots, c.ns, c.nt, t, plane, c.dt);
    }

    aw_e2_fwd_s_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->vy), (GM_ADDR)(ctx->vx),
        (GM_ADDR)(ctx->syy), (GM_ADDR)(ctx->sxx), (GM_ADDR)(ctx->sxy),
        (GM_ADDR)(ctx->p_vy_y), (GM_ADDR)(ctx->p_vx_x),
        (GM_ADDR)(ctx->p_vx_y), (GM_ADDR)(ctx->p_vy_x),
        (GM_ADDR)(ctx->lamb), (GM_ADDR)(ctx->l2m), (GM_ADDR)(ctx->muxy),
        (GM_ADDR)(ctx->by_c), (GM_ADDR)(ctx->ay_c),
        (GM_ADDR)(ctx->bx_c), (GM_ADDR)(ctx->ax_c),
        (GM_ADDR)(cap ? hist[2] : nullptr),
        (GM_ADDR)(cap ? hist[3] : nullptr),
        (GM_ADDR)(cap ? hist[4] : nullptr),
        c.shots, c.ny, c.pitch, c.ly, c.lx,
        c.pml_y0, c.pml_y1, c.pml_x0, c.pml_x1,
        inv_dy, inv_dx, c.dt, cap ? 1 : 0);
}

} // namespace

extern "C" void aw_e2_free(void* ptr) {
    if (!ptr) return;
    auto* ctx = static_cast<E2Context*>(ptr);
    ascendwave::DeviceGuard deviceGuard(ctx->cfg.device, std::nothrow);
    if (deviceGuard.ok() && ctx->stream) (void)aclrtSynchronizeStream(ctx->stream);
    ctx->ring.release();
    ctx->pool.release();
    if (deviceGuard.ok() && ctx->stream) (void)aclrtDestroyStream(ctx->stream);
    delete ctx;
}

extern "C" int aw_e2_forward(
    const E2Config* cfg,
    const float* lamb_host,
    const float* l2m_host,
    const float* muxy_host,
    const float* by_host,
    const float* bx_host,
    const float* profiles_host,
    const int32_t* src_host,
    const int32_t* rec_host,
    const float* q_host,
    float* out_host,
    float* vy_final_host,
    E2Stats* stats,
    void** ctx_out) {
    E2Context* ctx = nullptr;
    try {
    if (ctx_out) *ctx_out = nullptr;
    ascendwave::initialize();
    ascendwave::DeviceGuard deviceGuard(cfg->device);
    ctx = new E2Context();
    ctx->cfg = *cfg;
    const auto& c = ctx->cfg;
    ctx->pool.device = c.device;
    ctx->ring.pool.device = c.device;
    int32_t aiv_cores = ascendwave::queryDeviceInfo(c.device).aivCores;
    if (aiv_cores < 1) throw std::runtime_error("no vector cores");
    ctx->block_dim = static_cast<uint32_t>(aiv_cores);
    ascendwave::check(aclrtCreateStream(&ctx->stream), "aclrtCreateStream e2");

    size_t plane_elems = static_cast<size_t>(c.ny) * c.pitch;
    ctx->plane_bytes = plane_elems * sizeof(float);
    ctx->field_bytes = static_cast<size_t>(c.shots) * ctx->plane_bytes;
    size_t prof_elems = static_cast<size_t>(2 * c.ly + 2 * c.pitch);
    size_t src_elems = static_cast<size_t>(c.shots) * c.ns;
    size_t rec_elems = static_cast<size_t>(c.shots) * c.nr;
    size_t q_elems = src_elems * c.nt;
    size_t out_elems = static_cast<size_t>(c.shots) * c.sample_steps * c.nr;

    ctx->lamb     = ctx->pool.alloc(ctx->plane_bytes);
    ctx->l2m      = ctx->pool.alloc(ctx->plane_bytes);
    ctx->muxy     = ctx->pool.alloc(ctx->plane_bytes);
    ctx->by       = ctx->pool.alloc(ctx->plane_bytes);
    ctx->bx       = ctx->pool.alloc(ctx->plane_bytes);
    ctx->profiles = ctx->pool.alloc(prof_elems * sizeof(float));
    ctx->src      = ctx->pool.alloc(src_elems * sizeof(int32_t));
    ctx->rec      = ctx->pool.alloc(rec_elems * sizeof(int32_t));
    ctx->q        = ctx->pool.alloc(q_elems * sizeof(float));
    void* out_dev = ctx->pool.alloc(out_elems * sizeof(float));

    ctx->vy      = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->vx      = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->syy     = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->sxx     = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->sxy     = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_syy_y = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_sxy_x = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_sxy_y = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_sxx_x = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_vy_y  = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_vx_x  = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_vx_y  = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->p_vy_x  = ctx->pool.alloc(ctx->field_bytes + 256);

    ascendwave::check(aclrtMemcpy(ctx->lamb, ctx->plane_bytes, lamb_host, ctx->plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d lamb");
    ascendwave::check(aclrtMemcpy(ctx->l2m, ctx->plane_bytes, l2m_host, ctx->plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d l2m");
    ascendwave::check(aclrtMemcpy(ctx->muxy, ctx->plane_bytes, muxy_host, ctx->plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d muxy");
    ascendwave::check(aclrtMemcpy(ctx->by, ctx->plane_bytes, by_host, ctx->plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d by");
    ascendwave::check(aclrtMemcpy(ctx->bx, ctx->plane_bytes, bx_host, ctx->plane_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d bx");
    ascendwave::check(aclrtMemcpy(ctx->profiles, prof_elems * sizeof(float), profiles_host, prof_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d prof");
    if (src_elems) ascendwave::check(aclrtMemcpy(ctx->src, src_elems * sizeof(int32_t), src_host, src_elems * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d src");
    if (rec_elems) ascendwave::check(aclrtMemcpy(ctx->rec, rec_elems * sizeof(int32_t), rec_host, rec_elems * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d rec");
    if (q_elems)   ascendwave::check(aclrtMemcpy(ctx->q, q_elems * sizeof(float), q_host, q_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d q");

    float* pbase = static_cast<float*>(ctx->profiles);
    ctx->by_c = pbase;
    ctx->ay_c = pbase + c.ly;
    ctx->bx_c = pbase + 2 * c.ly;
    ctx->ax_c = pbase + 2 * c.ly + c.pitch;

    std::array<void*, 13> state_ptrs = {
        ctx->vy, ctx->vx, ctx->syy, ctx->sxx, ctx->sxy,
        ctx->p_syy_y, ctx->p_sxy_x, ctx->p_sxy_y, ctx->p_sxx_x,
        ctx->p_vy_y, ctx->p_vx_x, ctx->p_vx_y, ctx->p_vy_x
    };
    for (int i = 0; i < 13; ++i) {
        ascendwave::check(aclrtMemsetAsync(state_ptrs[i], ctx->field_bytes + 256, 0, ctx->field_bytes + 256, ctx->stream), "memset e2 state");
    }

    if (c.save) {
        ctx->ring.init(c.nt, c.checkpoint, ctx->field_bytes);
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync e2 init");
    auto t0 = std::chrono::steady_clock::now();

    for (int32_t t = 0; t < c.nt; ++t) {
        if (t % c.receiver_stride == 0) {
            int32_t rec_t = t / c.receiver_stride;
            aw_e2_record_kernel<<<ctx->block_dim, nullptr, ctx->stream>>>(
                (GM_ADDR)(ctx->vy), (GM_ADDR)(ctx->rec), (GM_ADDR)(out_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(plane_elems));
        }
        if (c.save) {
            ctx->ring.save_checkpoint(t, state_ptrs, ctx->stream);
            void* hist[5] = {nullptr};
            bool cap = ctx->ring.step_buffers(t, hist);
            e2_step_fwd(ctx, t, cap, hist);
        } else {
            void* hist[5] = {nullptr};
            e2_step_fwd(ctx, t, false, hist);
        }
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync e2 fwd");
    auto t1 = std::chrono::steady_clock::now();
    stats->compute = std::chrono::duration<double>(t1 - t0).count();
    stats->bytes = ctx->pool.total_bytes + (c.save ? ctx->ring.total_bytes() : 0);

    ascendwave::check(aclrtMemcpy(out_host, out_elems * sizeof(float), out_dev, out_elems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "d2h e2 out");
    ascendwave::check(aclrtMemcpy(vy_final_host, ctx->field_bytes, ctx->vy, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h e2 vy");

    if (c.save) {
        *ctx_out = ctx;
    } else {
        *ctx_out = nullptr;
        aw_e2_free(ctx);
    }
    return 0;
    } catch (const std::exception& e) {
        if (ctx) aw_e2_free(ctx);
        std::fprintf(stderr, "[aw_e2_forward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        if (ctx) aw_e2_free(ctx);
        std::fprintf(stderr, "[aw_e2_forward] unknown error\n");
        return -1;
    }
}

extern "C" int aw_e2_backward(
    void* ptr,
    const float* grad_host,
    float* glamb_host,
    float* gmu_host,
    float* gmuxy_host,
    float* gby_host,
    float* gbx_host,
    float* gq_host,
    size_t grad_elems) {
    try {
    auto* ctx = static_cast<E2Context*>(ptr);
    const auto& c = ctx->cfg;
    ascendwave::DeviceGuard deviceGuard(c.device);

    size_t plane_elems = static_cast<size_t>(c.ny) * c.pitch;
    size_t plane_bytes = plane_elems * sizeof(float);
    uint32_t bd = ctx->block_dim;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;

    E2Pool bpool;
    bpool.device = c.device;
    ascendwave::StreamSyncGuard bwdSync{ctx->stream, true};
    void* grad_dev  = bpool.alloc(grad_elems * sizeof(float));
    void* glamb_dev = bpool.alloc(plane_bytes);
    void* gmu_dev   = bpool.alloc(plane_bytes);
    void* gmuxy_dev = bpool.alloc(plane_bytes);
    void* gby_dev   = bpool.alloc(plane_bytes);
    void* gbx_dev   = bpool.alloc(plane_bytes);
    size_t gq_bytes = static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float);
    void* gq_dev    = bpool.alloc(gq_bytes);

    void* l_vy     = bpool.alloc(ctx->field_bytes + 256);
    void* l_vx     = bpool.alloc(ctx->field_bytes + 256);
    void* l_syy    = bpool.alloc(ctx->field_bytes + 256);
    void* l_sxx    = bpool.alloc(ctx->field_bytes + 256);
    void* l_sxy    = bpool.alloc(ctx->field_bytes + 256);
    void* lp_syy_y = bpool.alloc(ctx->field_bytes + 256);
    void* lp_sxy_x = bpool.alloc(ctx->field_bytes + 256);
    void* lp_sxy_y = bpool.alloc(ctx->field_bytes + 256);
    void* lp_sxx_x = bpool.alloc(ctx->field_bytes + 256);
    void* lp_vy_y  = bpool.alloc(ctx->field_bytes + 256);
    void* lp_vx_x  = bpool.alloc(ctx->field_bytes + 256);
    void* lp_vx_y  = bpool.alloc(ctx->field_bytes + 256);
    void* lp_vy_x  = bpool.alloc(ctx->field_bytes + 256);
    void* tmp0     = bpool.alloc(ctx->field_bytes + 256);
    void* tmp1     = bpool.alloc(ctx->field_bytes + 256);
    void* tmp2     = bpool.alloc(ctx->field_bytes + 256);
    void* tmp3     = bpool.alloc(ctx->field_bytes + 256);

    ascendwave::check(aclrtMemcpy(grad_dev, grad_elems * sizeof(float), grad_host, grad_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d e2 grad");

    std::array<void*, 17> zero_fields = {
        l_vy, l_vx, l_syy, l_sxx, l_sxy,
        lp_syy_y, lp_sxy_x, lp_sxy_y, lp_sxx_x,
        lp_vy_y, lp_vx_x, lp_vx_y, lp_vy_x,
        tmp0, tmp1, tmp2, tmp3
    };
    for (auto* p : zero_fields) {
        ascendwave::check(aclrtMemsetAsync(p, ctx->field_bytes + 256, 0, ctx->field_bytes + 256, ctx->stream), "memset e2 adj");
    }
    ascendwave::check(aclrtMemsetAsync(glamb_dev, plane_bytes, 0, plane_bytes, ctx->stream), "memset glamb");
    ascendwave::check(aclrtMemsetAsync(gmu_dev, plane_bytes, 0, plane_bytes, ctx->stream), "memset gmu");
    ascendwave::check(aclrtMemsetAsync(gmuxy_dev, plane_bytes, 0, plane_bytes, ctx->stream), "memset gmuxy");
    ascendwave::check(aclrtMemsetAsync(gby_dev, plane_bytes, 0, plane_bytes, ctx->stream), "memset gby");
    ascendwave::check(aclrtMemsetAsync(gbx_dev, plane_bytes, 0, plane_bytes, ctx->stream), "memset gbx");
    ascendwave::check(aclrtMemsetAsync(gq_dev, gq_bytes, 0, gq_bytes, ctx->stream), "memset gq");

    std::array<void*, 13> state_ptrs = {
        ctx->vy, ctx->vx, ctx->syy, ctx->sxx, ctx->sxy,
        ctx->p_syy_y, ctx->p_sxy_x, ctx->p_sxy_y, ctx->p_sxx_x,
        ctx->p_vy_y, ctx->p_vx_x, ctx->p_vx_y, ctx->p_vy_x
    };

    for (int32_t t = c.nt - 1; t >= 0; --t) {
        void* hist[5] = {nullptr};
        ctx->ring.ensure_step(t, state_ptrs, ctx->stream, [&](int32_t rt, void* rhist[5], bool cap) {
            e2_step_fwd(ctx, rt, cap, rhist);
        }, hist);

        // 1) Adjoint of stress update
        aw_e2_bwd_s_grad_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_syy), (GM_ADDR)(l_sxx), (GM_ADDR)(l_sxy),
            (GM_ADDR)(hist[2]), (GM_ADDR)(hist[3]), (GM_ADDR)(hist[4]),
            (GM_ADDR)(glamb_dev), (GM_ADDR)(gmu_dev), (GM_ADDR)(gmuxy_dev),
            c.shots, c.ny, c.pitch, c.ly, c.lx, c.dt);

        aw_e2_bwd_s_prep_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_syy), (GM_ADDR)(l_sxx), (GM_ADDR)(l_sxy),
            (GM_ADDR)(lp_vy_y), (GM_ADDR)(lp_vx_x), (GM_ADDR)(lp_vx_y), (GM_ADDR)(lp_vy_x),
            (GM_ADDR)(ctx->lamb), (GM_ADDR)(ctx->l2m), (GM_ADDR)(ctx->muxy),
            (GM_ADDR)(ctx->by_c), (GM_ADDR)(ctx->ay_c), (GM_ADDR)(ctx->bx_c), (GM_ADDR)(ctx->ax_c),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2), (GM_ADDR)(tmp3),
            c.shots, c.ny, c.pitch, c.ly, c.lx, c.dt);

        aw_e2_bwd_s_gather_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_vy), (GM_ADDR)(l_vx),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2), (GM_ADDR)(tmp3),
            c.shots, c.ny, c.pitch, c.ly, c.lx, inv_dy, inv_dx);

        // 2) Adjoint of source injection
        if (c.ns > 0) {
            aw_e2_adj_source_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(l_vy), (GM_ADDR)(ctx->by), (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
                (GM_ADDR)(gq_dev), (GM_ADDR)(gby_dev),
                c.shots, c.ns, c.nt, t, static_cast<int32_t>(plane_elems), c.dt);
        }

        // 3) Adjoint of velocity update
        aw_e2_bwd_v_grad_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_vy), (GM_ADDR)(l_vx),
            (GM_ADDR)(hist[0]), (GM_ADDR)(hist[1]),
            (GM_ADDR)(gby_dev), (GM_ADDR)(gbx_dev),
            c.shots, c.ny, c.pitch, c.ly, c.lx, c.dt);

        aw_e2_bwd_v_prep_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_vy), (GM_ADDR)(l_vx),
            (GM_ADDR)(lp_syy_y), (GM_ADDR)(lp_sxy_x), (GM_ADDR)(lp_sxy_y), (GM_ADDR)(lp_sxx_x),
            (GM_ADDR)(ctx->by), (GM_ADDR)(ctx->bx),
            (GM_ADDR)(ctx->by_c), (GM_ADDR)(ctx->ay_c), (GM_ADDR)(ctx->bx_c), (GM_ADDR)(ctx->ax_c),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2), (GM_ADDR)(tmp3),
            c.shots, c.ny, c.pitch, c.ly, c.lx, c.dt);

        aw_e2_bwd_v_gather_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_syy), (GM_ADDR)(l_sxx), (GM_ADDR)(l_sxy),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2), (GM_ADDR)(tmp3),
            c.shots, c.ny, c.pitch, c.ly, c.lx, inv_dy, inv_dx);

        // 4) Adjoint of receiver recording
        if (t % c.receiver_stride == 0) {
            int32_t rec_t = t / c.receiver_stride;
            aw_e2_inject_rec_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(l_vy), (GM_ADDR)(ctx->rec), (GM_ADDR)(grad_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(plane_elems));
        }
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync e2 bwd");
    bwdSync.armed = false;
    ascendwave::check(aclrtMemcpy(glamb_host, plane_bytes, glamb_dev, plane_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h glamb");
    ascendwave::check(aclrtMemcpy(gmu_host, plane_bytes, gmu_dev, plane_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmu");
    ascendwave::check(aclrtMemcpy(gmuxy_host, plane_bytes, gmuxy_dev, plane_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmuxy");
    ascendwave::check(aclrtMemcpy(gby_host, plane_bytes, gby_dev, plane_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gby");
    ascendwave::check(aclrtMemcpy(gbx_host, plane_bytes, gbx_dev, plane_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gbx");
    ascendwave::check(aclrtMemcpy(gq_host, gq_bytes, gq_dev, gq_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gq");
    bpool.release();
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_e2_backward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_e2_backward] unknown error\n");
        return -1;
    }
}
