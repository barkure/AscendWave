#include "elastic3d_kernels.h"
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

struct E3Config {
    int32_t device;
    int32_t nz, ny, nx, pitch, lz, ly, lx;
    int32_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
    int32_t shots, ns, nr, nt;
    int32_t receiver_stride, sample_steps;
    int32_t save, checkpoint;
    float dz, dy, dx, dt;
};

struct E3Stats {
    double compute;
    size_t bytes;
};

struct E3Pool {
    int device = 0;
    std::vector<std::pair<void*, size_t>> allocs;
    size_t total_bytes = 0;

    E3Pool() = default;
    E3Pool(const E3Pool&) = delete;
    E3Pool& operator=(const E3Pool&) = delete;
    ~E3Pool() noexcept { release(); }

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

struct E3Ring {
    int32_t nt = 0;
    int32_t interval = 0;
    size_t field_bytes = 0;
    int32_t window_len = 0;
    int32_t active_start = -1;
    std::vector<std::array<void*, 9>> ckpts; // vz, vy, vx, szz, syy, sxx, szy, szx, syx
    std::vector<std::array<void*, 9>> hist;  // fz, fy, fx, ezz, eyy, exx, ezy, ezx, eyx
    E3Pool pool;

    void init(int32_t nt_, int32_t interval_, size_t field_bytes_) {
        nt = nt_;
        interval = interval_;
        field_bytes = field_bytes_;
        size_t stride = (field_bytes + 256 + 255) & ~size_t(255);
        if (interval <= 0) {
            window_len = nt;
            hist.resize(nt);
            auto* hbase = static_cast<uint8_t*>(
                pool.alloc(static_cast<size_t>(nt) * 9 * stride));
            for (int32_t t = 0; t < nt; ++t) {
                for (int k = 0; k < 9; ++k) {
                    hist[t][k] = hbase + (static_cast<size_t>(t) * 9 + k) * stride;
                }
            }
            active_start = 0;
        } else {
            int32_t n_ckpts = (nt + interval - 1) / interval;
            ckpts.resize(n_ckpts);
            auto* cbase = static_cast<uint8_t*>(
                pool.alloc(static_cast<size_t>(n_ckpts) * 9 * stride));
            for (int32_t c = 0; c < n_ckpts; ++c) {
                for (int k = 0; k < 9; ++k) {
                    ckpts[c][k] = cbase + (static_cast<size_t>(c) * 9 + k) * stride;
                }
            }
            window_len = interval;
            hist.resize(window_len);
            auto* hbase = static_cast<uint8_t*>(
                pool.alloc(static_cast<size_t>(window_len) * 9 * stride));
            for (int32_t s = 0; s < window_len; ++s) {
                for (int k = 0; k < 9; ++k) {
                    hist[s][k] = hbase + (static_cast<size_t>(s) * 9 + k) * stride;
                }
            }
            active_start = -1;
        }
    }

    size_t total_bytes() const { return pool.total_bytes; }

    void save_checkpoint(int32_t t, const std::array<void*, 9>& state, aclrtStream stream) {
        if (interval <= 0) return;
        if (t % interval == 0) {
            int32_t idx = t / interval;
            for (int k = 0; k < 9; ++k) {
                ascendwave::check(
                    aclrtMemcpyAsync(ckpts[idx][k], field_bytes, state[k], field_bytes,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "e3 save ckpt");
            }
        }
    }

    bool step_buffers(int32_t t, void* out_hist[9]) {
        if (interval <= 0) {
            for (int k = 0; k < 9; ++k) out_hist[k] = hist[t][k];
            return true;
        }
        for (int k = 0; k < 9; ++k) out_hist[k] = nullptr;
        return false;
    }

    template <typename StepFn>
    void ensure_step(int32_t t, const std::array<void*, 9>& state, aclrtStream stream,
                     StepFn step_fn, void* out_hist[9]) {
        if (interval <= 0) {
            for (int k = 0; k < 9; ++k) out_hist[k] = hist[t][k];
            return;
        }
        int32_t base = (t / interval) * interval;
        if (active_start != base) {
            int32_t idx = base / interval;
            for (int k = 0; k < 9; ++k) {
                ascendwave::check(
                    aclrtMemcpyAsync(state[k], field_bytes, ckpts[idx][k], field_bytes,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
                    "e3 load ckpt");
            }
            int32_t end = base + interval;
            if (end > nt) end = nt;
            for (int32_t rt = base; rt < end; ++rt) {
                int32_t slot = rt - base;
                void* sh[9];
                for (int k = 0; k < 9; ++k) sh[k] = hist[slot][k];
                step_fn(rt, sh, true);
            }
            active_start = base;
        }
        int32_t slot = t - base;
        for (int k = 0; k < 9; ++k) out_hist[k] = hist[slot][k];
    }

    void release() {
        pool.release();
        ckpts.clear();
        hist.clear();
    }
};

struct E3Context {
    E3Config cfg;
    uint32_t block_dim = 0;
    aclrtStream stream = nullptr;
    size_t vol_bytes = 0;
    size_t field_bytes = 0;

    void* lamb = nullptr;
    void* mu = nullptr;
    void* muzy = nullptr;
    void* muzx = nullptr;
    void* muyx = nullptr;
    void* bz = nullptr;
    void* by = nullptr;
    void* bx = nullptr;
    void* profiles = nullptr; // damp_z(lz), damp_y(ly), damp_x(pitch)
    float* damp_z = nullptr;
    float* damp_y = nullptr;
    float* damp_x = nullptr;
    void* src = nullptr;
    void* rec = nullptr;
    void* q = nullptr;

    // 9 state fields
    void* vz = nullptr;
    void* vy = nullptr;
    void* vx = nullptr;
    void* szz = nullptr;
    void* syy = nullptr;
    void* sxx = nullptr;
    void* szy = nullptr;
    void* szx = nullptr;
    void* syx = nullptr;

    E3Pool pool;
    E3Ring ring;
};

static void e3_step_fwd(E3Context* ctx, int32_t t, bool cap, void* hist[9]) {
    const auto& c = ctx->cfg;
    uint32_t bd = ctx->block_dim;
    float inv_dz = 1.0f / c.dz;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;
    int32_t vol = c.nz * c.ny * c.pitch;

    aw_e3_fwd_v_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->vz), (GM_ADDR)(ctx->vy), (GM_ADDR)(ctx->vx),
        (GM_ADDR)(ctx->szz), (GM_ADDR)(ctx->syy), (GM_ADDR)(ctx->sxx),
        (GM_ADDR)(ctx->szy), (GM_ADDR)(ctx->szx), (GM_ADDR)(ctx->syx),
        (GM_ADDR)(ctx->bz), (GM_ADDR)(ctx->by), (GM_ADDR)(ctx->bx),
        (GM_ADDR)(ctx->damp_z), (GM_ADDR)(ctx->damp_y), (GM_ADDR)(ctx->damp_x),
        (GM_ADDR)(cap ? hist[0] : nullptr),
        (GM_ADDR)(cap ? hist[1] : nullptr),
        (GM_ADDR)(cap ? hist[2] : nullptr),
        c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
        c.pml_z0, c.pml_z1, c.pml_y0, c.pml_y1, c.pml_x0, c.pml_x1,
        inv_dz, inv_dy, inv_dx, c.dt, cap ? 1 : 0);

    if (c.ns > 0) {
        aw_e3_inject_source_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(ctx->vz), (GM_ADDR)(ctx->bz),
            (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
            c.shots, c.ns, c.nt, t, vol, c.dt);
    }

    aw_e3_fwd_s_kernel<<<bd, nullptr, ctx->stream>>>(
        (GM_ADDR)(ctx->vz), (GM_ADDR)(ctx->vy), (GM_ADDR)(ctx->vx),
        (GM_ADDR)(ctx->szz), (GM_ADDR)(ctx->syy), (GM_ADDR)(ctx->sxx),
        (GM_ADDR)(ctx->szy), (GM_ADDR)(ctx->szx), (GM_ADDR)(ctx->syx),
        (GM_ADDR)(ctx->lamb), (GM_ADDR)(ctx->mu),
        (GM_ADDR)(ctx->muzy), (GM_ADDR)(ctx->muzx), (GM_ADDR)(ctx->muyx),
        (GM_ADDR)(ctx->damp_z), (GM_ADDR)(ctx->damp_y), (GM_ADDR)(ctx->damp_x),
        (GM_ADDR)(cap ? hist[3] : nullptr),
        (GM_ADDR)(cap ? hist[4] : nullptr),
        (GM_ADDR)(cap ? hist[5] : nullptr),
        (GM_ADDR)(cap ? hist[6] : nullptr),
        (GM_ADDR)(cap ? hist[7] : nullptr),
        (GM_ADDR)(cap ? hist[8] : nullptr),
        c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
        c.pml_z0, c.pml_z1, c.pml_y0, c.pml_y1, c.pml_x0, c.pml_x1,
        inv_dz, inv_dy, inv_dx, c.dt, cap ? 1 : 0);
}

} // namespace

extern "C" void aw_e3_free(void* ptr) {
    if (!ptr) return;
    auto* ctx = static_cast<E3Context*>(ptr);
    ascendwave::DeviceGuard deviceGuard(ctx->cfg.device, std::nothrow);
    if (deviceGuard.ok() && ctx->stream) (void)aclrtSynchronizeStream(ctx->stream);
    ctx->ring.release();
    ctx->pool.release();
    if (deviceGuard.ok() && ctx->stream) (void)aclrtDestroyStream(ctx->stream);
    delete ctx;
}

extern "C" int aw_e3_forward(
    const E3Config* cfg,
    const float* lamb_host,
    const float* mu_host,
    const float* muzy_host,
    const float* muzx_host,
    const float* muyx_host,
    const float* bz_host,
    const float* by_host,
    const float* bx_host,
    const float* profiles_host,
    const int32_t* src_host,
    const int32_t* rec_host,
    const float* q_host,
    float* out_host,
    float* vz_final_host,
    E3Stats* stats,
    void** ctx_out) {
    E3Context* ctx = nullptr;
    try {
    if (ctx_out) *ctx_out = nullptr;
    ascendwave::initialize();
    ascendwave::DeviceGuard deviceGuard(cfg->device);
    ctx = new E3Context();
    ctx->cfg = *cfg;
    const auto& c = ctx->cfg;
    ctx->pool.device = c.device;
    ctx->ring.pool.device = c.device;
    int32_t aiv_cores = ascendwave::queryDeviceInfo(c.device).aivCores;
    if (aiv_cores < 1) throw std::runtime_error("no vector cores");
    ctx->block_dim = static_cast<uint32_t>(aiv_cores);
    ascendwave::check(aclrtCreateStream(&ctx->stream), "aclrtCreateStream e3");

    size_t vol_elems = static_cast<size_t>(c.nz) * c.ny * c.pitch;
    ctx->vol_bytes = vol_elems * sizeof(float);
    ctx->field_bytes = static_cast<size_t>(c.shots) * ctx->vol_bytes;
    size_t prof_elems = static_cast<size_t>(c.lz + c.ly + c.pitch);
    size_t src_elems = static_cast<size_t>(c.shots) * c.ns;
    size_t rec_elems = static_cast<size_t>(c.shots) * c.nr;
    size_t q_elems = src_elems * c.nt;
    size_t out_elems = static_cast<size_t>(c.shots) * c.sample_steps * c.nr;

    ctx->lamb     = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->mu       = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->muzy     = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->muzx     = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->muyx     = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->bz       = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->by       = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->bx       = ctx->pool.alloc(ctx->vol_bytes + 256);
    ctx->profiles = ctx->pool.alloc(prof_elems * sizeof(float));
    ctx->src      = ctx->pool.alloc(src_elems * sizeof(int32_t));
    ctx->rec      = ctx->pool.alloc(rec_elems * sizeof(int32_t));
    ctx->q        = ctx->pool.alloc(q_elems * sizeof(float));
    void* out_dev = ctx->pool.alloc(out_elems * sizeof(float));

    ctx->vz  = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->vy  = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->vx  = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->szz = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->syy = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->sxx = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->szy = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->szx = ctx->pool.alloc(ctx->field_bytes + 256);
    ctx->syx = ctx->pool.alloc(ctx->field_bytes + 256);

    ascendwave::check(aclrtMemcpy(ctx->lamb, ctx->vol_bytes, lamb_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d lamb");
    ascendwave::check(aclrtMemcpy(ctx->mu, ctx->vol_bytes, mu_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d mu");
    ascendwave::check(aclrtMemcpy(ctx->muzy, ctx->vol_bytes, muzy_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d muzy");
    ascendwave::check(aclrtMemcpy(ctx->muzx, ctx->vol_bytes, muzx_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d muzx");
    ascendwave::check(aclrtMemcpy(ctx->muyx, ctx->vol_bytes, muyx_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d muyx");
    ascendwave::check(aclrtMemcpy(ctx->bz, ctx->vol_bytes, bz_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d bz");
    ascendwave::check(aclrtMemcpy(ctx->by, ctx->vol_bytes, by_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d by");
    ascendwave::check(aclrtMemcpy(ctx->bx, ctx->vol_bytes, bx_host, ctx->vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d bx");
    ascendwave::check(aclrtMemcpy(ctx->profiles, prof_elems * sizeof(float), profiles_host, prof_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d prof");
    if (src_elems) ascendwave::check(aclrtMemcpy(ctx->src, src_elems * sizeof(int32_t), src_host, src_elems * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d src");
    if (rec_elems) ascendwave::check(aclrtMemcpy(ctx->rec, rec_elems * sizeof(int32_t), rec_host, rec_elems * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "h2d rec");
    if (q_elems)   ascendwave::check(aclrtMemcpy(ctx->q, q_elems * sizeof(float), q_host, q_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d q");

    float* pbase = static_cast<float*>(ctx->profiles);
    ctx->damp_z = pbase;
    ctx->damp_y = pbase + c.lz;
    ctx->damp_x = pbase + c.lz + c.ly;

    std::array<void*, 9> state_ptrs = {
        ctx->vz, ctx->vy, ctx->vx,
        ctx->szz, ctx->syy, ctx->sxx,
        ctx->szy, ctx->szx, ctx->syx
    };
    for (int i = 0; i < 9; ++i) {
        ascendwave::check(aclrtMemsetAsync(state_ptrs[i], ctx->field_bytes + 256, 0, ctx->field_bytes + 256, ctx->stream), "memset e3 state");
    }

    if (c.save) {
        ctx->ring.init(c.nt, c.checkpoint, ctx->field_bytes);
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync e3 init");
    auto t0 = std::chrono::steady_clock::now();

    for (int32_t t = 0; t < c.nt; ++t) {
        if (t % c.receiver_stride == 0) {
            int32_t rec_t = t / c.receiver_stride;
            aw_e3_record_kernel<<<ctx->block_dim, nullptr, ctx->stream>>>(
                (GM_ADDR)(ctx->vz), (GM_ADDR)(ctx->rec), (GM_ADDR)(out_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(vol_elems));
        }
        if (c.save) {
            ctx->ring.save_checkpoint(t, state_ptrs, ctx->stream);
            void* hist[9] = {nullptr};
            bool cap = ctx->ring.step_buffers(t, hist);
            e3_step_fwd(ctx, t, cap, hist);
        } else {
            void* hist[9] = {nullptr};
            e3_step_fwd(ctx, t, false, hist);
        }
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync e3 fwd");
    auto t1 = std::chrono::steady_clock::now();
    stats->compute = std::chrono::duration<double>(t1 - t0).count();
    stats->bytes = ctx->pool.total_bytes + (c.save ? ctx->ring.total_bytes() : 0);

    ascendwave::check(aclrtMemcpy(out_host, out_elems * sizeof(float), out_dev, out_elems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST), "d2h e3 out");
    ascendwave::check(aclrtMemcpy(vz_final_host, ctx->field_bytes, ctx->vz, ctx->field_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h e3 vz");

    if (c.save) {
        *ctx_out = ctx;
    } else {
        *ctx_out = nullptr;
        aw_e3_free(ctx);
    }
    return 0;
    } catch (const std::exception& e) {
        if (ctx) aw_e3_free(ctx);
        std::fprintf(stderr, "[aw_e3_forward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        if (ctx) aw_e3_free(ctx);
        std::fprintf(stderr, "[aw_e3_forward] unknown error\n");
        return -1;
    }
}

extern "C" int aw_e3_backward(
    void* ptr,
    const float* grad_host,
    float* glamb_host,
    float* gmu_host,
    float* gmuzy_host,
    float* gmuzx_host,
    float* gmuyx_host,
    float* gbz_host,
    float* gby_host,
    float* gbx_host,
    float* gq_host,
    size_t grad_elems) {
    try {
    auto* ctx = static_cast<E3Context*>(ptr);
    const auto& c = ctx->cfg;
    ascendwave::DeviceGuard deviceGuard(c.device);

    size_t vol_elems = static_cast<size_t>(c.nz) * c.ny * c.pitch;
    size_t vol_bytes = vol_elems * sizeof(float);
    uint32_t bd = ctx->block_dim;
    float inv_dz = 1.0f / c.dz;
    float inv_dy = 1.0f / c.dy;
    float inv_dx = 1.0f / c.dx;

    E3Pool bpool;
    bpool.device = c.device;
    ascendwave::StreamSyncGuard bwdSync{ctx->stream, true};
    void* grad_dev  = bpool.alloc(grad_elems * sizeof(float));
    void* glamb_dev = bpool.alloc(vol_bytes + 256);
    void* gmu_dev   = bpool.alloc(vol_bytes + 256);
    void* gmuzy_dev = bpool.alloc(vol_bytes + 256);
    void* gmuzx_dev = bpool.alloc(vol_bytes + 256);
    void* gmuyx_dev = bpool.alloc(vol_bytes + 256);
    void* gbz_dev   = bpool.alloc(vol_bytes + 256);
    void* gby_dev   = bpool.alloc(vol_bytes + 256);
    void* gbx_dev   = bpool.alloc(vol_bytes + 256);
    size_t gq_bytes = static_cast<size_t>(c.shots) * c.ns * c.nt * sizeof(float);
    void* gq_dev    = bpool.alloc(gq_bytes);

    // 9 adjoint fields + 6 scratch fields
    void* l_vz  = bpool.alloc(ctx->field_bytes + 256);
    void* l_vy  = bpool.alloc(ctx->field_bytes + 256);
    void* l_vx  = bpool.alloc(ctx->field_bytes + 256);
    void* l_szz = bpool.alloc(ctx->field_bytes + 256);
    void* l_syy = bpool.alloc(ctx->field_bytes + 256);
    void* l_sxx = bpool.alloc(ctx->field_bytes + 256);
    void* l_szy = bpool.alloc(ctx->field_bytes + 256);
    void* l_szx = bpool.alloc(ctx->field_bytes + 256);
    void* l_syx = bpool.alloc(ctx->field_bytes + 256);
    void* tmp0  = bpool.alloc(ctx->field_bytes + 256);
    void* tmp1  = bpool.alloc(ctx->field_bytes + 256);
    void* tmp2  = bpool.alloc(ctx->field_bytes + 256);
    void* tmp3  = bpool.alloc(ctx->field_bytes + 256);
    void* tmp4  = bpool.alloc(ctx->field_bytes + 256);
    void* tmp5  = bpool.alloc(ctx->field_bytes + 256);

    ascendwave::check(aclrtMemcpy(grad_dev, grad_elems * sizeof(float), grad_host, grad_elems * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "h2d e3 grad");

    std::array<void*, 15> zero_fields = {
        l_vz, l_vy, l_vx, l_szz, l_syy, l_sxx, l_szy, l_szx, l_syx,
        tmp0, tmp1, tmp2, tmp3, tmp4, tmp5
    };
    for (auto* p : zero_fields) {
        ascendwave::check(aclrtMemsetAsync(p, ctx->field_bytes + 256, 0, ctx->field_bytes + 256, ctx->stream), "memset e3 adj");
    }
    std::array<void*, 8> zero_vols = {
        glamb_dev, gmu_dev, gmuzy_dev, gmuzx_dev, gmuyx_dev, gbz_dev, gby_dev, gbx_dev
    };
    for (auto* p : zero_vols) {
        ascendwave::check(aclrtMemsetAsync(p, vol_bytes + 256, 0, vol_bytes + 256, ctx->stream), "memset e3 grad");
    }
    ascendwave::check(aclrtMemsetAsync(gq_dev, gq_bytes, 0, gq_bytes, ctx->stream), "memset e3 gq");

    std::array<void*, 9> state_ptrs = {
        ctx->vz, ctx->vy, ctx->vx,
        ctx->szz, ctx->syy, ctx->sxx,
        ctx->szy, ctx->szx, ctx->syx
    };

    for (int32_t t = c.nt - 1; t >= 0; --t) {
        void* hist[9] = {nullptr};
        ctx->ring.ensure_step(t, state_ptrs, ctx->stream, [&](int32_t rt, void* rhist[9], bool cap) {
            e3_step_fwd(ctx, rt, cap, rhist);
        }, hist);

        // 1) Adjoint of stress update (prep damps ls* in-place and writes t_ezz..t_eyx)
        aw_e3_bwd_s_prep_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_szz), (GM_ADDR)(l_syy), (GM_ADDR)(l_sxx),
            (GM_ADDR)(l_szy), (GM_ADDR)(l_szx), (GM_ADDR)(l_syx),
            (GM_ADDR)(ctx->lamb), (GM_ADDR)(ctx->mu),
            (GM_ADDR)(ctx->muzy), (GM_ADDR)(ctx->muzx), (GM_ADDR)(ctx->muyx),
            (GM_ADDR)(ctx->damp_z), (GM_ADDR)(ctx->damp_y), (GM_ADDR)(ctx->damp_x),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2),
            (GM_ADDR)(tmp3), (GM_ADDR)(tmp4), (GM_ADDR)(tmp5),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
            c.pml_z0, c.pml_z1, c.pml_y0, c.pml_y1, c.pml_x0, c.pml_x1, c.dt);

        aw_e3_bwd_s_grad_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_szz), (GM_ADDR)(l_syy), (GM_ADDR)(l_sxx),
            (GM_ADDR)(l_szy), (GM_ADDR)(l_szx), (GM_ADDR)(l_syx),
            (GM_ADDR)(hist[3]), (GM_ADDR)(hist[4]), (GM_ADDR)(hist[5]),
            (GM_ADDR)(hist[6]), (GM_ADDR)(hist[7]), (GM_ADDR)(hist[8]),
            (GM_ADDR)(glamb_dev), (GM_ADDR)(gmu_dev),
            (GM_ADDR)(gmuzy_dev), (GM_ADDR)(gmuzx_dev), (GM_ADDR)(gmuyx_dev),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx, c.dt);

        aw_e3_bwd_s_gather_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_vz), (GM_ADDR)(l_vy), (GM_ADDR)(l_vx),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2),
            (GM_ADDR)(tmp3), (GM_ADDR)(tmp4), (GM_ADDR)(tmp5),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
            inv_dz, inv_dy, inv_dx);

        // 2) Adjoint of source injection
        if (c.ns > 0) {
            aw_e3_adj_source_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(l_vz), (GM_ADDR)(ctx->bz), (GM_ADDR)(ctx->src), (GM_ADDR)(ctx->q),
                (GM_ADDR)(gq_dev), (GM_ADDR)(gbz_dev),
                c.shots, c.ns, c.nt, t, static_cast<int32_t>(vol_elems), c.dt);
        }

        // 3) Adjoint of velocity update (prep damps lv* in-place and writes t_fz..t_fx)
        aw_e3_bwd_v_prep_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_vz), (GM_ADDR)(l_vy), (GM_ADDR)(l_vx),
            (GM_ADDR)(ctx->bz), (GM_ADDR)(ctx->by), (GM_ADDR)(ctx->bx),
            (GM_ADDR)(ctx->damp_z), (GM_ADDR)(ctx->damp_y), (GM_ADDR)(ctx->damp_x),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
            c.pml_z0, c.pml_z1, c.pml_y0, c.pml_y1, c.pml_x0, c.pml_x1, c.dt);

        aw_e3_bwd_v_grad_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_vz), (GM_ADDR)(l_vy), (GM_ADDR)(l_vx),
            (GM_ADDR)(hist[0]), (GM_ADDR)(hist[1]), (GM_ADDR)(hist[2]),
            (GM_ADDR)(gbz_dev), (GM_ADDR)(gby_dev), (GM_ADDR)(gbx_dev),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx, c.dt);

        aw_e3_bwd_v_gather_kernel<<<bd, nullptr, ctx->stream>>>(
            (GM_ADDR)(l_szz), (GM_ADDR)(l_syy), (GM_ADDR)(l_sxx),
            (GM_ADDR)(l_szy), (GM_ADDR)(l_szx), (GM_ADDR)(l_syx),
            (GM_ADDR)(tmp0), (GM_ADDR)(tmp1), (GM_ADDR)(tmp2),
            c.shots, c.nz, c.ny, c.pitch, c.lz, c.ly, c.lx,
            inv_dz, inv_dy, inv_dx);

        // 4) Adjoint of receiver recording
        if (t % c.receiver_stride == 0) {
            int32_t rec_t = t / c.receiver_stride;
            aw_e3_inject_rec_kernel<<<bd, nullptr, ctx->stream>>>(
                (GM_ADDR)(l_vz), (GM_ADDR)(ctx->rec), (GM_ADDR)(grad_dev),
                c.shots, c.nr, c.sample_steps, rec_t, static_cast<int32_t>(vol_elems));
        }
    }

    ascendwave::check(aclrtSynchronizeStream(ctx->stream), "sync e3 bwd");
    bwdSync.armed = false;
    ascendwave::check(aclrtMemcpy(glamb_host, vol_bytes, glamb_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h glamb");
    ascendwave::check(aclrtMemcpy(gmu_host, vol_bytes, gmu_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmu");
    ascendwave::check(aclrtMemcpy(gmuzy_host, vol_bytes, gmuzy_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmuzy");
    ascendwave::check(aclrtMemcpy(gmuzx_host, vol_bytes, gmuzx_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmuzx");
    ascendwave::check(aclrtMemcpy(gmuyx_host, vol_bytes, gmuyx_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmuyx");
    ascendwave::check(aclrtMemcpy(gbz_host, vol_bytes, gbz_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gbz");
    ascendwave::check(aclrtMemcpy(gby_host, vol_bytes, gby_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gby");
    ascendwave::check(aclrtMemcpy(gbx_host, vol_bytes, gbx_dev, vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gbx");
    ascendwave::check(aclrtMemcpy(gq_host, gq_bytes, gq_dev, gq_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gq");
    bpool.release();
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_e3_backward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_e3_backward] unknown error\n");
        return -1;
    }
}
