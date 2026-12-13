// Native multi-NPU 3D Yee Maxwell Z-slab domain decomposition (forward).
#include "dd_common.h"
#include "runtime.h"

// Rename included extern "C" __global__ __aicore__ entry points so this translation
// unit links alongside maxwell3d.cpp inside a single libascendwave.so without
// duplicate host-stub or device-kernel symbols under bisheng -x asc.
#define aw_m3_fwd_h_kernel         aw_m3dd_inc_fwd_h_kernel
#define aw_m3_fwd_e_kernel         aw_m3dd_inc_fwd_e_kernel
#define aw_m3_inject_source_kernel aw_m3dd_inc_inject_source_kernel
#define aw_m3_record_kernel        aw_m3dd_inc_record_kernel
#define aw_m3_adj_source_kernel    aw_m3dd_inc_adj_source_kernel
#define aw_m3_bwd_grad_kernel      aw_m3dd_inc_bwd_grad_kernel
#define aw_m3_bwd_e_prep_kernel    aw_m3dd_inc_bwd_e_prep_kernel
#define aw_m3_bwd_h_kernel         aw_m3dd_inc_bwd_h_kernel
#define aw_m3_inject_rec_kernel    aw_m3dd_inc_inject_rec_kernel
#include "maxwell3d_kernels.h"
#undef aw_m3_fwd_h_kernel
#undef aw_m3_fwd_e_kernel
#undef aw_m3_inject_source_kernel
#undef aw_m3_record_kernel
#undef aw_m3_adj_source_kernel
#undef aw_m3_bwd_grad_kernel
#undef aw_m3_bwd_e_prep_kernel
#undef aw_m3_bwd_h_kernel
#undef aw_m3_inject_rec_kernel

#include <acl/acl.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr int32_t M3DD_ZERO_CHUNK = 4096;
} // namespace

extern "C" __global__ __aicore__ void aw_m3dd_zero_f32(GM_ADDR dst_gm, int64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (count <= 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, M3DD_ZERO_CHUNK * sizeof(float));
    auto z = buf.Get<float>();
    Duplicate(z, 0.0f, M3DD_ZERO_CHUNK);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    GlobalTensor<float> dst;
    dst.SetGlobalBuffer((__gm__ float*)dst_gm);
    int64_t chunks = (count + M3DD_ZERO_CHUNK - 1) / M3DD_ZERO_CHUNK;
    for (int64_t c = GetBlockIdx(); c < chunks; c += GetBlockNum()) {
        int64_t off = c * M3DD_ZERO_CHUNK;
        int32_t n = static_cast<int32_t>(
            (count - off < M3DD_ZERO_CHUNK) ? (count - off) : M3DD_ZERO_CHUNK);
        if ((n & 7) == 0) {
            DataCopy(dst[off], z, n);
        } else {
            aw_m3_copy_out(dst[off], z, n);
        }
    }
}

extern "C" __global__ __aicore__ void aw_m3dd_inject_source_kernel(
    GM_ADDR ez_gm, GM_ADDR cb_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t vol, float sign) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> ez_g, cb_g, q_g;
    GlobalTensor<int32_t> src_g;
    ez_g.SetGlobalBuffer((__gm__ float*)ez_gm);
    cb_g.SetGlobalBuffer((__gm__ float*)cb_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);
    int32_t total = shots * ns;
    for (int32_t idx = block_idx; idx < total; idx += block_dim) {
        int32_t pos = src_g.GetValue(idx);
        if (pos < 0) continue;
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        float cb_v = cb_g.GetValue(pos);
        float q_v = q_g.GetValue((int64_t(s) * ns + i) * nt + t);
        int64_t off = int64_t(s) * vol + pos;
        aw_m3_copy_in(val, ez_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + sign * cb_v * q_v);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_m3_copy_out(ez_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

namespace {

struct M3DDRankCfg {
    int32_t device;
    int32_t local_nz, ny, pitch, local_lz, ly, lx;
    int32_t ns_local, nr_local;
};

struct M3DDConfig {
    int32_t world_size;
    int32_t shots, nt, receiver_stride, sample_steps;
    int32_t use_cache, overlap;
    float dz, dy, dx, db;
};

struct M3DDStats {
    double total_compute_seconds;
    double halo_comm_seconds;
    double malloc_h2d_seconds;
    size_t total_device_bytes;
    int32_t p2p_enabled;
};

struct M3RankState {
    M3DDRankCfg rcfg{};
    bool device_bound = false;
    uint32_t block_dim = 1;
    aclrtStream comp_stream = nullptr;
    aclrtStream comm_stream = nullptr;
    aclrtEvent comp_done = nullptr;

    size_t vol_elems = 0;
    size_t vol_bytes = 0;
    size_t field_bytes = 0;
    size_t halo_slice_bytes = 0; // 1 * ny * pitch * sizeof(float)

    std::vector<void*> allocs;
    size_t total_bytes = 0;
    bool use_cache = false;

    void *ca = nullptr, *cb = nullptr;
    void *src = nullptr, *src_bnd = nullptr, *src_int = nullptr, *rec = nullptr, *q = nullptr, *out = nullptr;
    void *ex = nullptr, *ey = nullptr, *ez = nullptr;
    void *hx = nullptr, *hy = nullptr, *hz = nullptr;

    M3RankState() = default;
    M3RankState(const M3RankState&) = delete;
    M3RankState& operator=(const M3RankState&) = delete;
    ~M3RankState() noexcept { cleanup(); }

    void* alloc(size_t bytes) {
        if (bytes == 0) bytes = 64;
        void* p = nullptr;
        if (use_cache) {
            p = ascendwave::dd::global_hbm_cache().acquire(rcfg.device, bytes);
        } else {
            p = ascendwave::mallocWithTrim(rcfg.device, bytes, "m3dd malloc");
        }
        try {
            allocs.push_back(p);
        } catch (...) {
            if (use_cache) {
                ascendwave::dd::global_hbm_cache().release(rcfg.device, p);
            } else {
                ascendwave::DeviceGuard guard(rcfg.device, std::nothrow);
                if (guard.ok()) (void)aclrtFree(p);
            }
            throw;
        }
        total_bytes += bytes;
        return p;
    }

    void cleanup() noexcept {
        if (!device_bound) return;
        ascendwave::DeviceGuard guard(rcfg.device, std::nothrow);
        if (guard.ok()) {
            if (comp_stream) (void)aclrtSynchronizeStream(comp_stream);
            if (comm_stream) (void)aclrtSynchronizeStream(comm_stream);
        }
        for (void* p : allocs) {
            if (!p) continue;
            if (use_cache) {
                ascendwave::dd::global_hbm_cache().release(rcfg.device, p);
            } else if (guard.ok()) {
                (void)aclrtFree(p);
            }
        }
        allocs.clear();
        if (guard.ok()) {
            if (comp_done) (void)aclrtDestroyEvent(comp_done);
            if (comp_stream) (void)aclrtDestroyStream(comp_stream);
            if (comm_stream) (void)aclrtDestroyStream(comm_stream);
        }
        comp_done = nullptr;
        comp_stream = nullptr;
        comm_stream = nullptr;
        device_bound = false;
    }
};

void launch_m3_zero_f32(const M3RankState& rs, void* dst, int64_t count) {
    if (!dst || count <= 0) return;
    int64_t chunks = (count + M3DD_ZERO_CHUNK - 1) / M3DD_ZERO_CHUNK;
    uint32_t bd = ascendwave::dd::clamped_block_dim(rs.block_dim, chunks);
    aw_m3dd_zero_f32<<<bd, nullptr, rs.comp_stream>>>((GM_ADDR)(dst), count);
}

void validate_m3_inputs(const M3DDConfig* cfg, const M3DDRankCfg* rcfgs) {
    if (!cfg || !rcfgs) {
        throw std::runtime_error("cfg and rcfgs must be non-null");
    }
    if (cfg->world_size < 1) {
        throw std::runtime_error("world_size must be at least 1");
    }
    if (cfg->shots < 1) {
        throw std::runtime_error("shots must be at least 1");
    }
    if (cfg->nt < 0) {
        throw std::runtime_error("nt must be non-negative");
    }
    if (cfg->receiver_stride < 1) {
        throw std::runtime_error("receiver_stride must be at least 1");
    }
    for (int r = 0; r < cfg->world_size; ++r) {
        const auto& rc = rcfgs[r];
        if (rc.device < 0) {
            throw std::runtime_error("rank device index must be non-negative");
        }
        if (rc.local_nz < 2 || rc.local_lz < 2 || rc.local_lz > rc.local_nz ||
            rc.ny < 1 || rc.pitch < 1) {
            throw std::runtime_error("invalid rank grid dimensions for maxwell3d DD");
        }
        if (rc.ny != rcfgs[0].ny || rc.pitch != rcfgs[0].pitch) {
            throw std::runtime_error("all ranks must share identical ny and pitch");
        }
    }
}

bool supports_m3_overlap(const std::vector<M3RankState>& ranks, int32_t req_overlap, bool p2p_ok) {
    int P = static_cast<int>(ranks.size());
    if (req_overlap == 0 || P <= 1 || !p2p_ok) return false;
    for (int r = 0; r < P; ++r) {
        // Middle ranks update both z=1 and z=local_lz-2 in-place; require disjoint slices.
        int32_t min_lz = (r > 0 && r + 1 < P) ? 4 : 3;
        if (ranks[r].rcfg.local_lz < min_lz) return false;
    }
    return true;
}

double exchange_e_halos_sync(
    std::vector<M3RankState>& ranks,
    int32_t shots,
    bool p2p_ok,
    void* host_stage) {
    int P = static_cast<int>(ranks.size());
    if (P <= 1) return 0.0;
    for (int r = 0; r < P; ++r) {
        ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
        ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "m3dd sync comp");
    }
    auto th0 = std::chrono::steady_clock::now();
    for (int r = 0; r + 1 < P; ++r) {
        M3RankState& lo = ranks[r];
        M3RankState& hi = ranks[r + 1];
        size_t slice_b = lo.halo_slice_bytes;
        size_t lo_send_off = static_cast<size_t>(lo.rcfg.local_lz - 2) * slice_b;
        size_t lo_recv_off = static_cast<size_t>(lo.rcfg.local_lz - 1) * slice_b;
        size_t hi_send_off = 1 * slice_b;
        size_t hi_recv_off = 0;
        std::array<std::pair<void*, void*>, 3> pairs = {
            std::make_pair(lo.ex, hi.ex),
            std::make_pair(lo.ey, hi.ey),
            std::make_pair(lo.ez, hi.ez),
        };
        if (p2p_ok) {
            {
                ascendwave::DeviceGuard guard(lo.rcfg.device);
                for (const auto& pr : pairs) {
                    auto* lo_base = static_cast<uint8_t*>(pr.first);
                    auto* hi_base = static_cast<uint8_t*>(pr.second);
                    for (int32_t s = 0; s < shots; ++s) {
                        uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                        uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                        ascendwave::check(aclrtMemcpyAsync(
                            hi_shot + hi_recv_off, slice_b,
                            lo_shot + lo_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, lo.comm_stream), "m3dd lo->hi");
                    }
                }
            }
            {
                ascendwave::DeviceGuard guard(hi.rcfg.device);
                for (const auto& pr : pairs) {
                    auto* lo_base = static_cast<uint8_t*>(pr.first);
                    auto* hi_base = static_cast<uint8_t*>(pr.second);
                    for (int32_t s = 0; s < shots; ++s) {
                        uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                        uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                        ascendwave::check(aclrtMemcpyAsync(
                            lo_shot + lo_recv_off, slice_b,
                            hi_shot + hi_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, hi.comm_stream), "m3dd hi->lo");
                    }
                }
            }
        } else {
            for (const auto& pr : pairs) {
                auto* lo_base = static_cast<uint8_t*>(pr.first);
                auto* hi_base = static_cast<uint8_t*>(pr.second);
                for (int32_t s = 0; s < shots; ++s) {
                    uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                    uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                    {
                        ascendwave::DeviceGuard guard(lo.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            host_stage, slice_b, lo_shot + lo_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_HOST), "m3dd d2h");
                    }
                    {
                        ascendwave::DeviceGuard guard(hi.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            hi_shot + hi_recv_off, slice_b, host_stage, slice_b,
                            ACL_MEMCPY_HOST_TO_DEVICE), "m3dd h2d");
                        ascendwave::check(aclrtMemcpy(
                            host_stage, slice_b, hi_shot + hi_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_HOST), "m3dd d2h2");
                    }
                    {
                        ascendwave::DeviceGuard guard(lo.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            lo_shot + lo_recv_off, slice_b, host_stage, slice_b,
                            ACL_MEMCPY_HOST_TO_DEVICE), "m3dd h2d2");
                    }
                }
            }
        }
    }
    if (p2p_ok) {
        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "m3dd comm sync");
        }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
}

void enqueue_e_halos_async(std::vector<M3RankState>& ranks, int32_t shots) {
    int P = static_cast<int>(ranks.size());
    for (int r = 0; r + 1 < P; ++r) {
        M3RankState& lo = ranks[r];
        M3RankState& hi = ranks[r + 1];
        size_t slice_b = lo.halo_slice_bytes;
        size_t lo_send_off = static_cast<size_t>(lo.rcfg.local_lz - 2) * slice_b;
        size_t lo_recv_off = static_cast<size_t>(lo.rcfg.local_lz - 1) * slice_b;
        size_t hi_send_off = 1 * slice_b;
        size_t hi_recv_off = 0;
        std::array<std::pair<void*, void*>, 3> pairs = {
            std::make_pair(lo.ex, hi.ex),
            std::make_pair(lo.ey, hi.ey),
            std::make_pair(lo.ez, hi.ez),
        };
        {
            ascendwave::DeviceGuard guard(lo.rcfg.device);
            for (const auto& pr : pairs) {
                auto* lo_base = static_cast<uint8_t*>(pr.first);
                auto* hi_base = static_cast<uint8_t*>(pr.second);
                for (int32_t s = 0; s < shots; ++s) {
                    uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                    uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                    ascendwave::check(aclrtMemcpyAsync(
                        hi_shot + hi_recv_off, slice_b,
                        lo_shot + lo_send_off, slice_b,
                        ACL_MEMCPY_DEVICE_TO_DEVICE, lo.comm_stream), "m3dd ovl lo->hi");
                }
            }
        }
        {
            ascendwave::DeviceGuard guard(hi.rcfg.device);
            for (const auto& pr : pairs) {
                auto* lo_base = static_cast<uint8_t*>(pr.first);
                auto* hi_base = static_cast<uint8_t*>(pr.second);
                for (int32_t s = 0; s < shots; ++s) {
                    uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                    uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                    ascendwave::check(aclrtMemcpyAsync(
                        lo_shot + lo_recv_off, slice_b,
                        hi_shot + hi_send_off, slice_b,
                        ACL_MEMCPY_DEVICE_TO_DEVICE, hi.comm_stream), "m3dd ovl hi->lo");
                }
            }
        }
    }
}

void partition_m3_overlap_sources(
    std::vector<M3RankState>& ranks,
    int32_t shots,
    const int32_t* const* src_hosts) {
    int P = static_cast<int>(ranks.size());
    for (int r = 0; r < P; ++r) {
        auto& rs = ranks[r];
        rs.src_bnd = nullptr;
        rs.src_int = nullptr;
        if (rs.rcfg.ns_local <= 0) continue;
        int64_t z_stride = static_cast<int64_t>(rs.rcfg.ny) * rs.rcfg.pitch;
        int64_t total_s = static_cast<int64_t>(shots) * rs.rcfg.ns_local;
        bool has_bnd = false;
        bool has_int = false;
        for (int64_t i = 0; i < total_s; ++i) {
            int32_t idx = src_hosts[r][i];
            if (idx < 0) continue;
            int32_t zl = static_cast<int32_t>(static_cast<int64_t>(idx) / z_stride);
            if ((r > 0 && zl == 1) || (r + 1 < P && zl == rs.rcfg.local_lz - 2)) {
                has_bnd = true;
            } else {
                has_int = true;
            }
        }
        if (has_bnd && has_int) {
            std::vector<int32_t> bnd(static_cast<size_t>(total_s), -1);
            std::vector<int32_t> intr(static_cast<size_t>(total_s), -1);
            for (int64_t i = 0; i < total_s; ++i) {
                int32_t idx = src_hosts[r][i];
                if (idx < 0) continue;
                int32_t zl = static_cast<int32_t>(static_cast<int64_t>(idx) / z_stride);
                if ((r > 0 && zl == 1) || (r + 1 < P && zl == rs.rcfg.local_lz - 2)) {
                    bnd[static_cast<size_t>(i)] = idx;
                } else {
                    intr[static_cast<size_t>(i)] = idx;
                }
            }
            size_t src_bytes = static_cast<size_t>(total_s) * sizeof(int32_t);
            ascendwave::DeviceGuard guard(rs.rcfg.device);
            rs.src_bnd = rs.alloc(src_bytes);
            rs.src_int = rs.alloc(src_bytes);
            ascendwave::check(aclrtMemcpy(rs.src_bnd, src_bytes, bnd.data(), src_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "m3dd h2d src_bnd");
            ascendwave::check(aclrtMemcpy(rs.src_int, src_bytes, intr.data(), src_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "m3dd h2d src_int");
        } else if (has_bnd) {
            rs.src_bnd = rs.src;
        } else if (has_int) {
            rs.src_int = rs.src;
        }
    }
}

void launch_e_subrange(
    const M3RankState& rs,
    int32_t shots,
    int32_t z_off,
    int32_t sub_active,
    float inv_dz, float inv_dy, float inv_dx,
    aclrtStream stream) {
    if (sub_active <= 0) return;
    size_t off_b = static_cast<size_t>(z_off) * rs.halo_slice_bytes;
    int32_t sub_lz = sub_active + 2;
    auto ptr = [&](void* base) {
        return (GM_ADDR)(static_cast<uint8_t*>(base) + off_b);
    };
    aw_m3dd_inc_fwd_e_kernel<<<rs.block_dim, nullptr, stream>>>(
        ptr(rs.ex), ptr(rs.ey), ptr(rs.ez),
        ptr(rs.hx), ptr(rs.hy), ptr(rs.hz),
        ptr(rs.ca), ptr(rs.cb),
        shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
        sub_lz, rs.rcfg.ly, rs.rcfg.lx,
        inv_dz, inv_dy, inv_dx);
}

} // namespace

extern "C" int aw_m3_dd_forward(
    const M3DDConfig* cfg,
    const M3DDRankCfg* rcfgs,
    const float* const* ca_hosts,
    const float* const* cb_hosts,
    const int32_t* const* src_hosts,
    const int32_t* const* rec_hosts,
    const float* const* q_hosts,
    float* const* out_hosts,
    float* const* ez_final_hosts,
    M3DDStats* stats) {
    auto t_init0 = std::chrono::steady_clock::now();
    try {
        if (!stats) throw std::runtime_error("stats pointer must be non-null");
        validate_m3_inputs(cfg, rcfgs);
        int P = cfg->world_size;

        ascendwave::initialize();
        ascendwave::DeviceGuard entry_guard(rcfgs[0].device);
        std::vector<M3RankState> ranks(P);
        ascendwave::dd::HostStageBuffer host_stage;

        bool p2p_ok = ascendwave::dd::enable_adjacent_p2p(P, rcfgs);
        size_t max_halo_bytes = 64;
        size_t total_dev_bytes = 0;

        for (int r = 0; r < P; ++r) {
            auto& rs = ranks[r];
            rs.rcfg = rcfgs[r];
            rs.device_bound = true;
            rs.use_cache = (cfg->use_cache != 0);
            rs.block_dim = ascendwave::dd::query_aiv_cores(rs.rcfg.device);

            ascendwave::DeviceGuard guard(rs.rcfg.device);
            ascendwave::check(aclrtCreateStream(&rs.comp_stream), "m3dd comp_stream");
            ascendwave::check(aclrtCreateStream(&rs.comm_stream), "m3dd comm_stream");
            ascendwave::check(aclrtCreateEvent(&rs.comp_done), "m3dd comp_done");

            rs.vol_elems = static_cast<size_t>(rs.rcfg.local_nz) *
                           static_cast<size_t>(rs.rcfg.ny) *
                           static_cast<size_t>(rs.rcfg.pitch);
            rs.vol_bytes = rs.vol_elems * sizeof(float);
            rs.field_bytes = static_cast<size_t>(cfg->shots) * rs.vol_bytes;
            rs.halo_slice_bytes = static_cast<size_t>(rs.rcfg.ny) *
                                  static_cast<size_t>(rs.rcfg.pitch) *
                                  sizeof(float);
            if (rs.halo_slice_bytes > max_halo_bytes) max_halo_bytes = rs.halo_slice_bytes;

            size_t src_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * sizeof(int32_t);
            size_t rec_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.nr_local) * sizeof(int32_t);
            size_t q_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * static_cast<size_t>(cfg->nt) * sizeof(float);
            size_t out_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(cfg->sample_steps) * static_cast<size_t>(rs.rcfg.nr_local) * sizeof(float);

            rs.ca = rs.alloc(rs.vol_bytes + 256);
            rs.cb = rs.alloc(rs.vol_bytes + 256);
            if (rs.rcfg.ns_local > 0) {
                rs.src = rs.alloc(src_bytes);
                rs.q = rs.alloc(q_bytes);
            }
            if (rs.rcfg.nr_local > 0) {
                rs.rec = rs.alloc(rec_bytes);
                rs.out = rs.alloc(out_bytes);
            }
            rs.ex = rs.alloc(rs.field_bytes + 256);
            rs.ey = rs.alloc(rs.field_bytes + 256);
            rs.ez = rs.alloc(rs.field_bytes + 256);
            rs.hx = rs.alloc(rs.field_bytes + 256);
            rs.hy = rs.alloc(rs.field_bytes + 256);
            rs.hz = rs.alloc(rs.field_bytes + 256);
            total_dev_bytes += rs.total_bytes;

            if (ca_hosts && ca_hosts[r]) {
                ascendwave::check(aclrtMemcpyAsync(rs.ca, rs.vol_bytes, ca_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "m3dd h2d ca");
                ascendwave::check(aclrtMemcpyAsync(rs.cb, rs.vol_bytes, cb_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "m3dd h2d cb");
            } else {
                int64_t mc = static_cast<int64_t>(rs.vol_elems);
                launch_m3_zero_f32(rs, rs.ca, mc);
                launch_m3_zero_f32(rs, rs.cb, mc);
            }
            if (rs.rcfg.ns_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.src, src_bytes, src_hosts[r], src_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "m3dd h2d src");
                ascendwave::check(aclrtMemcpyAsync(rs.q, q_bytes, q_hosts[r], q_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "m3dd h2d q");
            }
            if (rs.rcfg.nr_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.rec, rec_bytes, rec_hosts[r], rec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "m3dd h2d rec");
            }
            int64_t fc = static_cast<int64_t>(cfg->shots) * static_cast<int64_t>(rs.vol_elems);
            for (void* st : {rs.ex, rs.ey, rs.ez, rs.hx, rs.hy, rs.hz}) {
                launch_m3_zero_f32(rs, st, fc);
            }
        }

        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "m3dd init sync");
        }
        if (!p2p_ok && P > 1) {
            host_stage.allocate(ranks[0].rcfg.device, max_halo_bytes, "m3dd alloc host_stage");
        }

        auto t_comp0 = std::chrono::steady_clock::now();
        double halo_sec = 0.0;
        float inv_dz = 1.0f / cfg->dz;
        float inv_dy = 1.0f / cfg->dy;
        float inv_dx = 1.0f / cfg->dx;
        const bool do_overlap = supports_m3_overlap(ranks, cfg->overlap, p2p_ok);
        if (do_overlap) {
            partition_m3_overlap_sources(ranks, cfg->shots, src_hosts);
        }

        for (int32_t t = 0; t < cfg->nt; ++t) {
            if (t % cfg->receiver_stride == 0) {
                int32_t rec_t = t / cfg->receiver_stride;
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    if (rs.rcfg.nr_local > 0) {
                        ascendwave::DeviceGuard guard(rs.rcfg.device);
                        uint32_t rec_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.nr_local);
                        aw_m3dd_inc_record_kernel<<<rec_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.ez),
                            (GM_ADDR)(rs.rec),
                            (GM_ADDR)(rs.out),
                            cfg->shots, rs.rcfg.nr_local, cfg->sample_steps, rec_t,
                            static_cast<int32_t>(rs.vol_elems));
                    }
                }
            }

            // 1) Update H across full local slab [0..local_lz-1]
            for (int r = 0; r < P; ++r) {
                auto& rs = ranks[r];
                ascendwave::DeviceGuard guard(rs.rcfg.device);
                aw_m3dd_inc_fwd_h_kernel<<<rs.block_dim, nullptr, rs.comp_stream>>>(
                    (GM_ADDR)(rs.ex), (GM_ADDR)(rs.ey), (GM_ADDR)(rs.ez),
                    (GM_ADDR)(rs.hx), (GM_ADDR)(rs.hy), (GM_ADDR)(rs.hz),
                    cfg->shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
                    rs.rcfg.local_lz, rs.rcfg.ly, rs.rcfg.lx,
                    inv_dz, inv_dy, inv_dx, cfg->db);
            }

            // 2) Update E and exchange {ex, ey, ez} Z-halos
            if (!do_overlap) {
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    launch_e_subrange(rs, cfg->shots, 0, rs.rcfg.local_lz - 2, inv_dz, inv_dy, inv_dx, rs.comp_stream);
                    if (rs.rcfg.ns_local > 0) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_m3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.ez), (GM_ADDR)(rs.cb),
                            (GM_ADDR)(rs.src), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), -1.0f);
                    }
                }
                if (P > 1 && t + 1 < cfg->nt) {
                    halo_sec += exchange_e_halos_sync(ranks, cfg->shots, p2p_ok, host_stage.ptr);
                }
            } else {
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    if (r > 0) launch_e_subrange(rs, cfg->shots, 0, 1, inv_dz, inv_dy, inv_dx, rs.comp_stream);
                    if (r + 1 < P) launch_e_subrange(rs, cfg->shots, rs.rcfg.local_lz - 3, 1, inv_dz, inv_dy, inv_dx, rs.comp_stream);
                    if (rs.src_bnd != nullptr) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_m3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.ez), (GM_ADDR)(rs.cb),
                            (GM_ADDR)(rs.src_bnd), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), -1.0f);
                    }
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "m3dd bnd ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "m3dd bnd wait");
                }
                if (t + 1 < cfg->nt) {
                    enqueue_e_halos_async(ranks, cfg->shots);
                }
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    int32_t int_start = (r > 0) ? 2 : 1;
                    int32_t int_end = (r + 1 < P) ? (rs.rcfg.local_lz - 2) : (rs.rcfg.local_lz - 1);
                    launch_e_subrange(rs, cfg->shots, int_start - 1, int_end - int_start, inv_dz, inv_dy, inv_dx, rs.comp_stream);
                    if (rs.src_int != nullptr) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_m3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.ez), (GM_ADDR)(rs.cb),
                            (GM_ADDR)(rs.src_int), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), -1.0f);
                    }
                }
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "m3dd ovl cs");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "m3dd ovl cm");
                }
            }
        }

        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "m3dd fin sync");
        }
        auto t_comp1 = std::chrono::steady_clock::now();
        stats->malloc_h2d_seconds = std::chrono::duration<double>(t_comp0 - t_init0).count();
        stats->total_compute_seconds = std::chrono::duration<double>(t_comp1 - t_comp0).count();
        stats->halo_comm_seconds = halo_sec;
        stats->total_device_bytes = total_dev_bytes;
        stats->p2p_enabled = p2p_ok ? 1 : 0;

        for (int r = 0; r < P; ++r) {
            auto& rs = ranks[r];
            ascendwave::DeviceGuard guard(rs.rcfg.device);
            if (rs.rcfg.nr_local > 0 && out_hosts && out_hosts[r]) {
                size_t out_bytes = static_cast<size_t>(cfg->shots) *
                                   static_cast<size_t>(cfg->sample_steps) *
                                   static_cast<size_t>(rs.rcfg.nr_local) *
                                   sizeof(float);
                ascendwave::check(aclrtMemcpy(out_hosts[r], out_bytes, rs.out, out_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "m3dd d2h out");
            }
            if (ez_final_hosts && ez_final_hosts[r]) {
                ascendwave::check(aclrtMemcpy(ez_final_hosts[r], rs.field_bytes, rs.ez, rs.field_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "m3dd d2h ez");
            }
        }

        host_stage.release();
        for (int r = 0; r < P; ++r) ranks[r].cleanup();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_m3_dd_forward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_m3_dd_forward] unknown error\n");
        return -1;
    }
}
