// Native multi-NPU 3D 4th-order elastic Z-slab domain decomposition (forward and FWI).
#include "dd_common.h"
#include "runtime.h"

// Rename included extern "C" __global__ __aicore__ entry points so this translation
// unit links alongside elastic3d.cpp inside a single libascendwave.so without
// duplicate host-stub or device-kernel symbols under bisheng -x asc.
#define aw_e3_fwd_v_kernel         aw_e3dd_inc_fwd_v_kernel
#define aw_e3_fwd_s_kernel         aw_e3dd_inc_fwd_s_kernel
#define aw_e3_inject_source_kernel aw_e3dd_inc_inject_source_kernel
#define aw_e3_record_kernel        aw_e3dd_inc_record_kernel
#define aw_e3_inject_rec_kernel    aw_e3dd_inc_inject_rec_kernel
#define aw_e3_adj_source_kernel    aw_e3dd_inc_adj_source_kernel
#define aw_e3_bwd_s_prep_kernel    aw_e3dd_inc_bwd_s_prep_kernel
#define aw_e3_bwd_s_grad_kernel    aw_e3dd_inc_bwd_s_grad_kernel
#define aw_e3_bwd_s_gather_kernel  aw_e3dd_inc_bwd_s_gather_kernel
#define aw_e3_bwd_v_prep_kernel    aw_e3dd_inc_bwd_v_prep_kernel
#define aw_e3_bwd_v_grad_kernel    aw_e3dd_inc_bwd_v_grad_kernel
#define aw_e3_bwd_v_gather_kernel  aw_e3dd_inc_bwd_v_gather_kernel
#include "elastic3d_kernels.h"
#undef aw_e3_fwd_v_kernel
#undef aw_e3_fwd_s_kernel
#undef aw_e3_inject_source_kernel
#undef aw_e3_record_kernel
#undef aw_e3_inject_rec_kernel
#undef aw_e3_adj_source_kernel
#undef aw_e3_bwd_s_prep_kernel
#undef aw_e3_bwd_s_grad_kernel
#undef aw_e3_bwd_s_gather_kernel
#undef aw_e3_bwd_v_prep_kernel
#undef aw_e3_bwd_v_grad_kernel
#undef aw_e3_bwd_v_gather_kernel

#include <acl/acl.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
constexpr int32_t E3DD_ZERO_CHUNK = 4096;
} // namespace

extern "C" __global__ __aicore__ void aw_e3dd_zero_f32(GM_ADDR dst_gm, int64_t count) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (count <= 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, E3DD_ZERO_CHUNK * sizeof(float));
    auto z = buf.Get<float>();
    Duplicate(z, 0.0f, E3DD_ZERO_CHUNK);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    GlobalTensor<float> dst;
    dst.SetGlobalBuffer((__gm__ float*)dst_gm);
    int64_t chunks = (count + E3DD_ZERO_CHUNK - 1) / E3DD_ZERO_CHUNK;
    for (int64_t c = GetBlockIdx(); c < chunks; c += GetBlockNum()) {
        int64_t off = c * E3DD_ZERO_CHUNK;
        int32_t n = static_cast<int32_t>(
            (count - off < E3DD_ZERO_CHUNK) ? (count - off) : E3DD_ZERO_CHUNK);
        if ((n & 7) == 0) {
            DataCopy(dst[off], z, n);
        } else {
            aw_e3_copy_out(dst[off], z, n);
        }
    }
}

extern "C" __global__ __aicore__ void aw_e3dd_inject_source_kernel(
    GM_ADDR vz_gm, GM_ADDR bz_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t vol, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t block_idx = GetBlockIdx();
    int32_t block_dim = GetBlockNum();
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32);
    auto val = ub.Get<float>();

    GlobalTensor<float> vz_g, bz_g, q_g;
    GlobalTensor<int32_t> src_g;
    vz_g.SetGlobalBuffer((__gm__ float*)vz_gm);
    bz_g.SetGlobalBuffer((__gm__ float*)bz_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);
    int32_t total = shots * ns;
    for (int32_t idx = block_idx; idx < total; idx += block_dim) {
        int32_t pos = src_g.GetValue(idx);
        if (pos < 0) continue;
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        float bz_v = bz_g.GetValue(pos);
        float q_v = q_g.GetValue((int64_t(s) * ns + i) * nt + t);
        int64_t off = int64_t(s) * vol + pos;
        aw_e3_copy_in(val, vz_g[off], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        val.SetValue(0, val.GetValue(0) + dt * bz_v * q_v);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e3_copy_out(vz_g[off], val, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

extern "C" __global__ __aicore__ void aw_e3dd_adj_source_kernel(
    GM_ADDR lvz_gm, GM_ADDR bz_gm, GM_ADDR src_gm, GM_ADDR q_gm,
    GM_ADDR gq_gm, GM_ADDR gbz_gm,
    int32_t shots, int32_t ns, int32_t nt, int32_t t, int32_t vol, float dt) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (GetBlockIdx() != 0) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 3 * 32);
    auto vBase = ub.Get<float>();
    auto vLv   = vBase[0];
    auto vGq   = vBase[8];
    auto vGbz  = vBase[16];

    GlobalTensor<float> lvz_g, bz_g, q_g, gq_g, gbz_g;
    GlobalTensor<int32_t> src_g;
    lvz_g.SetGlobalBuffer((__gm__ float*)lvz_gm);
    bz_g.SetGlobalBuffer((__gm__ float*)bz_gm);
    q_g.SetGlobalBuffer((__gm__ float*)q_gm);
    gq_g.SetGlobalBuffer((__gm__ float*)gq_gm);
    gbz_g.SetGlobalBuffer((__gm__ float*)gbz_gm);
    src_g.SetGlobalBuffer((__gm__ int32_t*)src_gm);

    int32_t total = shots * ns;
    for (int32_t idx = 0; idx < total; ++idx) {
        int32_t pos = src_g.GetValue(idx);
        if (pos < 0) continue;
        int32_t s = idx / ns;
        int32_t i = idx - s * ns;
        float bz_v = bz_g.GetValue(pos);
        float q_v = q_g.GetValue((int64_t(s) * ns + i) * nt + t);
        aw_e3_copy_in(vLv, lvz_g[int64_t(s) * vol + pos], 1);
        aw_e3_copy_in(vGbz, gbz_g[pos], 1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        float lv = vLv.GetValue(0);
        vGq.SetValue(0, dt * bz_v * lv);
        vGbz.SetValue(0, vGbz.GetValue(0) + dt * q_v * lv);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        aw_e3_copy_out(gq_g[(int64_t(s) * ns + i) * nt + t], vGq, 1);
        aw_e3_copy_out(gbz_g[pos], vGbz, 1);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

namespace {

struct E3DDRankCfg {
    int32_t device;
    int32_t local_nz, ny, pitch, local_lz, ly, lx;
    int32_t pml_z0, pml_z1, pml_y0, pml_y1, pml_x0, pml_x1;
    int32_t ns_local, nr_local;
};

struct E3DDConfig {
    int32_t world_size;
    int32_t shots, nt, receiver_stride, sample_steps;
    int32_t use_cache, overlap;
    float dz, dy, dx, dt;
};

struct E3DDStats {
    double total_compute_seconds;
    double halo_comm_seconds;
    double malloc_h2d_seconds;
    size_t total_device_bytes;
    int32_t p2p_enabled;
};

struct E3DDFwiStats {
    double fwd_seconds;
    double bwd_seconds;
    double halo_comm_seconds;
    size_t total_device_bytes;
    int32_t p2p_enabled;
};

struct E3RankState {
    E3DDRankCfg rcfg{};
    bool device_bound = false;
    uint32_t block_dim = 1;
    aclrtStream comp_stream = nullptr;
    aclrtStream comm_stream = nullptr;
    aclrtEvent comp_done = nullptr;
    aclrtEvent comm_done = nullptr;

    size_t vol_elems = 0;
    size_t vol_bytes = 0;
    size_t field_bytes = 0;
    size_t halo_slice_bytes = 0; // 2 * ny * pitch * sizeof(float)

    std::vector<void*> allocs;
    size_t total_bytes = 0;
    bool use_cache = false;

    void* lamb = nullptr;
    void* mu = nullptr;
    void* muzy = nullptr;
    void* muzx = nullptr;
    void* muyx = nullptr;
    void* bz = nullptr;
    void* by = nullptr;
    void* bx = nullptr;
    void* profiles = nullptr;
    float* damp_z = nullptr;
    float* damp_y = nullptr;
    float* damp_x = nullptr;

    void* src = nullptr;
    void* src_bnd = nullptr;
    void* src_int = nullptr;
    void* rec = nullptr;
    void* q = nullptr;
    void* out = nullptr;

    // 9 wavefields
    void* vz = nullptr;
    void* vy = nullptr;
    void* vx = nullptr;
    void* szz = nullptr;
    void* syy = nullptr;
    void* sxx = nullptr;
    void* szy = nullptr;
    void* szx = nullptr;
    void* syx = nullptr;

    E3RankState() = default;
    E3RankState(const E3RankState&) = delete;
    E3RankState& operator=(const E3RankState&) = delete;
    ~E3RankState() noexcept { cleanup(); }

    void* alloc(size_t bytes) {
        if (bytes == 0) bytes = 64;
        void* p = nullptr;
        if (use_cache) {
            p = ascendwave::dd::global_hbm_cache().acquire(rcfg.device, bytes);
        } else {
            p = ascendwave::mallocWithTrim(rcfg.device, bytes, "e3dd malloc");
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
            if (comm_done) (void)aclrtDestroyEvent(comm_done);
            if (comp_stream) (void)aclrtDestroyStream(comp_stream);
            if (comm_stream) (void)aclrtDestroyStream(comm_stream);
        }
        comp_done = nullptr;
        comm_done = nullptr;
        comp_stream = nullptr;
        comm_stream = nullptr;
        device_bound = false;
    }
};

struct E3RankBwd {
    std::vector<std::array<void*, 9>> ckpts;
    std::vector<std::array<void*, 9>> hist;
    void *grad_rec = nullptr, *gq = nullptr;
    void *glamb = nullptr, *gmu = nullptr, *gmuzy = nullptr, *gmuzx = nullptr, *gmuyx = nullptr;
    void *gbz = nullptr, *gby = nullptr, *gbx = nullptr;
    void *lvz = nullptr, *lvy = nullptr, *lvx = nullptr;
    void *lszz = nullptr, *lsyy = nullptr, *lsxx = nullptr, *lszy = nullptr, *lszx = nullptr, *lsyx = nullptr;
    void *tmp0 = nullptr, *tmp1 = nullptr, *tmp2 = nullptr, *tmp3 = nullptr, *tmp4 = nullptr, *tmp5 = nullptr;
};

void launch_zero_f32(const E3RankState& rs, void* dst, int64_t count) {
    if (!dst || count <= 0) return;
    int64_t chunks = (count + E3DD_ZERO_CHUNK - 1) / E3DD_ZERO_CHUNK;
    uint32_t bd = ascendwave::dd::clamped_block_dim(rs.block_dim, chunks);
    aw_e3dd_zero_f32<<<bd, nullptr, rs.comp_stream>>>((GM_ADDR)(dst), count);
}

void validate_e3_inputs(const E3DDConfig* cfg, const E3DDRankCfg* rcfgs) {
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
        if (rc.local_nz < 4 || rc.local_lz < 4 || rc.local_lz > rc.local_nz ||
            rc.ny < 1 || rc.pitch < 1) {
            throw std::runtime_error("invalid rank grid dimensions for elastic3d DD");
        }
        if (rc.ny != rcfgs[0].ny || rc.pitch != rcfgs[0].pitch) {
            throw std::runtime_error("all ranks must share identical ny and pitch");
        }
    }
}

bool supports_e3_overlap(const std::vector<E3RankState>& ranks, int32_t req_overlap, bool p2p_ok) {
    int P = static_cast<int>(ranks.size());
    if (req_overlap == 0 || P <= 1 || !p2p_ok) return false;
    for (int r = 0; r < P; ++r) {
        // Middle ranks update both [2, 4) and [local_lz - 4, local_lz - 2) in-place;
        // require disjoint 2-layer boundary bands before enabling overlap.
        int32_t min_lz = (r > 0 && r + 1 < P) ? 8 : 6;
        if (ranks[r].rcfg.local_lz < min_lz) return false;
    }
    return true;
}

// Exchange 2-layer Z-halos for 3 arbitrary per-rank wavefield pointers between r <-> r+1.
// Returns pure halo transfer time in seconds (excluding prior compute wait).
double exchange_ptr_halos(
    std::vector<E3RankState>& ranks,
    int32_t shots,
    const std::vector<std::array<void*, 3>>& field_ptrs,
    bool p2p_ok,
    void* host_stage) {
    int P = static_cast<int>(ranks.size());
    if (P <= 1) return 0.0;

    for (int r = 0; r < P; ++r) {
        ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
        ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "halo sync comp");
    }

    auto th0 = std::chrono::steady_clock::now();
    for (int r = 0; r + 1 < P; ++r) {
        E3RankState& lo = ranks[r];
        E3RankState& hi = ranks[r + 1];
        size_t slice_b = lo.halo_slice_bytes; // 2 * ny * pitch * 4
        size_t z_bytes = slice_b / 2;         // 1 * ny * pitch * 4
        size_t lo_send_off = static_cast<size_t>(lo.rcfg.local_lz - 4) * z_bytes;
        size_t lo_recv_off = static_cast<size_t>(lo.rcfg.local_lz - 2) * z_bytes;
        size_t hi_send_off = 2 * z_bytes;
        size_t hi_recv_off = 0;

        if (p2p_ok) {
            {
                ascendwave::DeviceGuard guard(lo.rcfg.device);
                for (int k = 0; k < 3; ++k) {
                    auto* lo_base = static_cast<uint8_t*>(field_ptrs[r][k]);
                    auto* hi_base = static_cast<uint8_t*>(field_ptrs[r + 1][k]);
                    for (int32_t s = 0; s < shots; ++s) {
                        uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                        uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                        ascendwave::check(aclrtMemcpyAsync(
                            hi_shot + hi_recv_off, slice_b,
                            lo_shot + lo_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, lo.comm_stream), "p2p lo->hi");
                    }
                }
            }
            {
                ascendwave::DeviceGuard guard(hi.rcfg.device);
                for (int k = 0; k < 3; ++k) {
                    auto* lo_base = static_cast<uint8_t*>(field_ptrs[r][k]);
                    auto* hi_base = static_cast<uint8_t*>(field_ptrs[r + 1][k]);
                    for (int32_t s = 0; s < shots; ++s) {
                        uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                        uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                        ascendwave::check(aclrtMemcpyAsync(
                            lo_shot + lo_recv_off, slice_b,
                            hi_shot + hi_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, hi.comm_stream), "p2p hi->lo");
                    }
                }
            }
        } else {
            for (int k = 0; k < 3; ++k) {
                auto* lo_base = static_cast<uint8_t*>(field_ptrs[r][k]);
                auto* hi_base = static_cast<uint8_t*>(field_ptrs[r + 1][k]);
                for (int32_t s = 0; s < shots; ++s) {
                    uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                    uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                    {
                        ascendwave::DeviceGuard guard(lo.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            host_stage, slice_b, lo_shot + lo_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_HOST), "stage lo d2h");
                    }
                    {
                        ascendwave::DeviceGuard guard(hi.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            hi_shot + hi_recv_off, slice_b, host_stage, slice_b,
                            ACL_MEMCPY_HOST_TO_DEVICE), "stage hi h2d");
                        ascendwave::check(aclrtMemcpy(
                            host_stage, slice_b, hi_shot + hi_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_HOST), "stage hi d2h");
                    }
                    {
                        ascendwave::DeviceGuard guard(lo.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            lo_shot + lo_recv_off, slice_b, host_stage, slice_b,
                            ACL_MEMCPY_HOST_TO_DEVICE), "stage lo h2d");
                    }
                }
            }
        }
    }

    if (p2p_ok) {
        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "p2p sync comm");
        }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
}

// Async P2P halo enqueue on comm_stream (caller ensures boundary kernels are ordered
// before comm_stream via comp_done event wait).
void enqueue_ptr_halos_async(
    std::vector<E3RankState>& ranks,
    int32_t shots,
    const std::vector<std::array<void*, 3>>& field_ptrs) {
    int P = static_cast<int>(ranks.size());
    for (int r = 0; r + 1 < P; ++r) {
        E3RankState& lo = ranks[r];
        E3RankState& hi = ranks[r + 1];
        size_t slice_b = lo.halo_slice_bytes;
        size_t z_bytes = slice_b / 2;
        size_t lo_send_off = static_cast<size_t>(lo.rcfg.local_lz - 4) * z_bytes;
        size_t lo_recv_off = static_cast<size_t>(lo.rcfg.local_lz - 2) * z_bytes;
        size_t hi_send_off = 2 * z_bytes;
        size_t hi_recv_off = 0;
        {
            ascendwave::DeviceGuard guard(lo.rcfg.device);
            for (int k = 0; k < 3; ++k) {
                auto* lo_base = static_cast<uint8_t*>(field_ptrs[r][k]);
                auto* hi_base = static_cast<uint8_t*>(field_ptrs[r + 1][k]);
                for (int32_t s = 0; s < shots; ++s) {
                    uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                    uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                    ascendwave::check(aclrtMemcpyAsync(
                        hi_shot + hi_recv_off, slice_b,
                        lo_shot + lo_send_off, slice_b,
                        ACL_MEMCPY_DEVICE_TO_DEVICE, lo.comm_stream), "ovl ptr lo->hi");
                }
            }
        }
        {
            ascendwave::DeviceGuard guard(hi.rcfg.device);
            for (int k = 0; k < 3; ++k) {
                auto* lo_base = static_cast<uint8_t*>(field_ptrs[r][k]);
                auto* hi_base = static_cast<uint8_t*>(field_ptrs[r + 1][k]);
                for (int32_t s = 0; s < shots; ++s) {
                    uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * lo.vol_bytes;
                    uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi.vol_bytes;
                    ascendwave::check(aclrtMemcpyAsync(
                        lo_shot + lo_recv_off, slice_b,
                        hi_shot + hi_send_off, slice_b,
                        ACL_MEMCPY_DEVICE_TO_DEVICE, hi.comm_stream), "ovl ptr hi->lo");
                }
            }
        }
    }
}

// Launch forward velocity kernel on a Z sub-range: active local z in [z_off + 2, z_off + 2 + sub_active).
void launch_v_subrange(
    const E3RankState& rs,
    int32_t shots,
    int32_t z_off,
    int32_t sub_active,
    float inv_dz, float inv_dy, float inv_dx, float dt,
    aclrtStream stream,
    void* h0 = nullptr, void* h1 = nullptr, void* h2 = nullptr) {
    if (sub_active <= 0) return;
    size_t z_bytes = rs.halo_slice_bytes / 2;
    size_t off_b = static_cast<size_t>(z_off) * z_bytes;
    int32_t sub_lz = sub_active + 4;
    int32_t pz0_s = rs.rcfg.pml_z0 - z_off;
    if (pz0_s < 0) pz0_s = 0;
    int32_t z_tail = rs.rcfg.local_lz - (z_off + sub_lz);
    int32_t pz1_s = rs.rcfg.pml_z1 - z_tail;
    if (pz1_s < 0) pz1_s = 0;

    auto ptr = [&](void* base) {
        return base ? (GM_ADDR)(static_cast<uint8_t*>(base) + off_b)
                    : (GM_ADDR)(nullptr);
    };
    aw_e3dd_inc_fwd_v_kernel<<<rs.block_dim, nullptr, stream>>>(
        ptr(rs.vz), ptr(rs.vy), ptr(rs.vx),
        ptr(rs.szz), ptr(rs.syy), ptr(rs.sxx),
        ptr(rs.szy), ptr(rs.szx), ptr(rs.syx),
        ptr(rs.bz), ptr(rs.by), ptr(rs.bx),
        (GM_ADDR)(rs.damp_z + z_off),
        (GM_ADDR)(rs.damp_y),
        (GM_ADDR)(rs.damp_x),
        ptr(h0), ptr(h1), ptr(h2),
        shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
        sub_lz, rs.rcfg.ly, rs.rcfg.lx,
        pz0_s, pz1_s, rs.rcfg.pml_y0, rs.rcfg.pml_y1, rs.rcfg.pml_x0, rs.rcfg.pml_x1,
        inv_dz, inv_dy, inv_dx, dt, h0 ? 1 : 0);
}

// Launch forward stress kernel on a Z sub-range: active local z in [z_off + 2, z_off + 2 + sub_active).
void launch_s_subrange(
    const E3RankState& rs,
    int32_t shots,
    int32_t z_off,
    int32_t sub_active,
    float inv_dz, float inv_dy, float inv_dx, float dt,
    aclrtStream stream,
    void* h3 = nullptr, void* h4 = nullptr, void* h5 = nullptr,
    void* h6 = nullptr, void* h7 = nullptr, void* h8 = nullptr) {
    if (sub_active <= 0) return;
    size_t z_bytes = rs.halo_slice_bytes / 2;
    size_t off_b = static_cast<size_t>(z_off) * z_bytes;
    int32_t sub_lz = sub_active + 4;
    int32_t pz0_s = rs.rcfg.pml_z0 - z_off;
    if (pz0_s < 0) pz0_s = 0;
    int32_t z_tail = rs.rcfg.local_lz - (z_off + sub_lz);
    int32_t pz1_s = rs.rcfg.pml_z1 - z_tail;
    if (pz1_s < 0) pz1_s = 0;

    auto ptr = [&](void* base) {
        return base ? (GM_ADDR)(static_cast<uint8_t*>(base) + off_b)
                    : (GM_ADDR)(nullptr);
    };
    aw_e3dd_inc_fwd_s_kernel<<<rs.block_dim, nullptr, stream>>>(
        ptr(rs.vz), ptr(rs.vy), ptr(rs.vx),
        ptr(rs.szz), ptr(rs.syy), ptr(rs.sxx),
        ptr(rs.szy), ptr(rs.szx), ptr(rs.syx),
        ptr(rs.lamb), ptr(rs.mu),
        ptr(rs.muzy), ptr(rs.muzx), ptr(rs.muyx),
        (GM_ADDR)(rs.damp_z + z_off),
        (GM_ADDR)(rs.damp_y),
        (GM_ADDR)(rs.damp_x),
        ptr(h3), ptr(h4), ptr(h5),
        ptr(h6), ptr(h7), ptr(h8),
        shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
        sub_lz, rs.rcfg.ly, rs.rcfg.lx,
        pz0_s, pz1_s, rs.rcfg.pml_y0, rs.rcfg.pml_y1, rs.rcfg.pml_x0, rs.rcfg.pml_x1,
        inv_dz, inv_dy, inv_dx, dt, h3 ? 1 : 0);
}

void partition_e3_overlap_sources(
    std::vector<E3RankState>& ranks,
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
            if ((r > 0 && zl < 4) || (r + 1 < P && zl >= rs.rcfg.local_lz - 4)) {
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
                if ((r > 0 && zl < 4) || (r + 1 < P && zl >= rs.rcfg.local_lz - 4)) {
                    bnd[static_cast<size_t>(i)] = idx;
                } else {
                    intr[static_cast<size_t>(i)] = idx;
                }
            }
            size_t src_bytes = static_cast<size_t>(total_s) * sizeof(int32_t);
            ascendwave::DeviceGuard guard(rs.rcfg.device);
            rs.src_bnd = rs.alloc(src_bytes);
            rs.src_int = rs.alloc(src_bytes);
            ascendwave::check(aclrtMemcpy(rs.src_bnd, src_bytes, bnd.data(), src_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "e3dd h2d src_bnd");
            ascendwave::check(aclrtMemcpy(rs.src_int, src_bytes, intr.data(), src_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "e3dd h2d src_int");
        } else if (has_bnd) {
            rs.src_bnd = rs.src;
        } else if (has_int) {
            rs.src_int = rs.src;
        }
    }
}

} // namespace

extern "C" void aw_e3_dd_clear_cache() {
    ascendwave::dd::global_hbm_cache().clear_all();
}

extern "C" int aw_e3_dd_forward(
    const E3DDConfig* cfg,
    const E3DDRankCfg* rcfgs,
    const float* const* lamb_hosts,
    const float* const* mu_hosts,
    const float* const* muzy_hosts,
    const float* const* muzx_hosts,
    const float* const* muyx_hosts,
    const float* const* bz_hosts,
    const float* const* by_hosts,
    const float* const* bx_hosts,
    const float* const* prof_hosts,
    const int32_t* const* src_hosts,
    const int32_t* const* rec_hosts,
    const float* const* q_hosts,
    float* const* out_hosts,
    float* const* vz_final_hosts,
    E3DDStats* stats) {
    auto t_init0 = std::chrono::steady_clock::now();
    try {
        if (!stats) throw std::runtime_error("stats pointer must be non-null");
        validate_e3_inputs(cfg, rcfgs);
        int P = cfg->world_size;

        ascendwave::initialize();
        ascendwave::DeviceGuard entry_guard(rcfgs[0].device);
        std::vector<E3RankState> ranks(P);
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
            ascendwave::check(aclrtCreateStream(&rs.comp_stream), "e3dd comp_stream");
            ascendwave::check(aclrtCreateStream(&rs.comm_stream), "e3dd comm_stream");
            ascendwave::check(aclrtCreateEvent(&rs.comp_done), "e3dd comp_done");
            ascendwave::check(aclrtCreateEvent(&rs.comm_done), "e3dd comm_done");

            rs.vol_elems = static_cast<size_t>(rs.rcfg.local_nz) *
                           static_cast<size_t>(rs.rcfg.ny) *
                           static_cast<size_t>(rs.rcfg.pitch);
            rs.vol_bytes = rs.vol_elems * sizeof(float);
            rs.field_bytes = static_cast<size_t>(cfg->shots) * rs.vol_bytes;
            rs.halo_slice_bytes = static_cast<size_t>(2) *
                                  static_cast<size_t>(rs.rcfg.ny) *
                                  static_cast<size_t>(rs.rcfg.pitch) *
                                  sizeof(float);
            if (rs.halo_slice_bytes > max_halo_bytes) max_halo_bytes = rs.halo_slice_bytes;

            size_t prof_bytes = static_cast<size_t>(rs.rcfg.local_lz + rs.rcfg.ly + rs.rcfg.pitch) * sizeof(float);
            size_t src_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * sizeof(int32_t);
            size_t rec_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.nr_local) * sizeof(int32_t);
            size_t q_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * static_cast<size_t>(cfg->nt) * sizeof(float);
            size_t out_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(cfg->sample_steps) * static_cast<size_t>(rs.rcfg.nr_local) * sizeof(float);

            rs.lamb     = rs.alloc(rs.vol_bytes + 256);
            rs.mu       = rs.alloc(rs.vol_bytes + 256);
            rs.muzy     = rs.alloc(rs.vol_bytes + 256);
            rs.muzx     = rs.alloc(rs.vol_bytes + 256);
            rs.muyx     = rs.alloc(rs.vol_bytes + 256);
            rs.bz       = rs.alloc(rs.vol_bytes + 256);
            rs.by       = rs.alloc(rs.vol_bytes + 256);
            rs.bx       = rs.alloc(rs.vol_bytes + 256);
            rs.profiles = rs.alloc(prof_bytes);
            if (rs.rcfg.ns_local > 0) {
                rs.src = rs.alloc(src_bytes);
                rs.q = rs.alloc(q_bytes);
            }
            if (rs.rcfg.nr_local > 0) {
                rs.rec = rs.alloc(rec_bytes);
                rs.out = rs.alloc(out_bytes);
            }

            rs.vz  = rs.alloc(rs.field_bytes + 256);
            rs.vy  = rs.alloc(rs.field_bytes + 256);
            rs.vx  = rs.alloc(rs.field_bytes + 256);
            rs.szz = rs.alloc(rs.field_bytes + 256);
            rs.syy = rs.alloc(rs.field_bytes + 256);
            rs.sxx = rs.alloc(rs.field_bytes + 256);
            rs.szy = rs.alloc(rs.field_bytes + 256);
            rs.szx = rs.alloc(rs.field_bytes + 256);
            rs.syx = rs.alloc(rs.field_bytes + 256);
            total_dev_bytes += rs.total_bytes;

            // Async H2D copy of materials and profiles
            if (lamb_hosts && lamb_hosts[r]) {
                ascendwave::check(aclrtMemcpyAsync(rs.lamb, rs.vol_bytes, lamb_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d lamb");
                ascendwave::check(aclrtMemcpyAsync(rs.mu, rs.vol_bytes, mu_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d mu");
                ascendwave::check(aclrtMemcpyAsync(rs.muzy, rs.vol_bytes, muzy_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d muzy");
                ascendwave::check(aclrtMemcpyAsync(rs.muzx, rs.vol_bytes, muzx_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d muzx");
                ascendwave::check(aclrtMemcpyAsync(rs.muyx, rs.vol_bytes, muyx_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d muyx");
                ascendwave::check(aclrtMemcpyAsync(rs.bz, rs.vol_bytes, bz_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d bz");
                ascendwave::check(aclrtMemcpyAsync(rs.by, rs.vol_bytes, by_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d by");
                ascendwave::check(aclrtMemcpyAsync(rs.bx, rs.vol_bytes, bx_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d bx");
            } else {
                // Synthetic constant-material benchmark mode using vectorized HBM zero kernel.
                std::array<void*, 8> mats = {rs.lamb, rs.mu, rs.muzy, rs.muzx, rs.muyx, rs.bz, rs.by, rs.bx};
                int64_t mat_cnt = static_cast<int64_t>(rs.vol_elems);
                for (void* m : mats) {
                    launch_zero_f32(rs, m, mat_cnt);
                }
            }
            ascendwave::check(aclrtMemcpyAsync(rs.profiles, prof_bytes, prof_hosts[r], prof_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d prof");
            if (rs.rcfg.ns_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.src, src_bytes, src_hosts[r], src_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d src");
                ascendwave::check(aclrtMemcpyAsync(rs.q, q_bytes, q_hosts[r], q_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d q");
            }
            if (rs.rcfg.nr_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.rec, rec_bytes, rec_hosts[r], rec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d rec");
            }

            float* pbase = static_cast<float*>(rs.profiles);
            rs.damp_z = pbase;
            rs.damp_y = pbase + rs.rcfg.local_lz;
            rs.damp_x = pbase + rs.rcfg.local_lz + rs.rcfg.ly;

            std::array<void*, 9> states = {rs.vz, rs.vy, rs.vx, rs.szz, rs.syy, rs.sxx, rs.szy, rs.szx, rs.syx};
            int64_t field_cnt = static_cast<int64_t>(cfg->shots) * static_cast<int64_t>(rs.vol_elems);
            for (void* st : states) {
                launch_zero_f32(rs, st, field_cnt);
            }
        }

        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "init sync");
        }

        if (!p2p_ok && P > 1) {
            host_stage.allocate(ranks[0].rcfg.device, max_halo_bytes, "alloc host_stage");
        }

        std::vector<std::array<void*, 3>> fwd_s_ptrs(P);
        std::vector<std::array<void*, 3>> fwd_v_ptrs(P);
        for (int r = 0; r < P; ++r) {
            fwd_s_ptrs[r] = {ranks[r].szz, ranks[r].szy, ranks[r].szx};
            fwd_v_ptrs[r] = {ranks[r].vz, ranks[r].vy, ranks[r].vx};
        }

        auto t_comp0 = std::chrono::steady_clock::now();
        double halo_sec = 0.0;
        float inv_dz = 1.0f / cfg->dz;
        float inv_dy = 1.0f / cfg->dy;
        float inv_dx = 1.0f / cfg->dx;

        const bool do_overlap = supports_e3_overlap(ranks, cfg->overlap, p2p_ok);
        if (do_overlap) {
            partition_e3_overlap_sources(ranks, cfg->shots, src_hosts);
        }

        for (int32_t t = 0; t < cfg->nt; ++t) {
            // 1) Record receivers
            if (t % cfg->receiver_stride == 0) {
                int32_t rec_t = t / cfg->receiver_stride;
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    if (rs.rcfg.nr_local > 0) {
                        ascendwave::DeviceGuard guard(rs.rcfg.device);
                        uint32_t rec_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.nr_local);
                        aw_e3dd_inc_record_kernel<<<rec_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz),
                            (GM_ADDR)(rs.rec),
                            (GM_ADDR)(rs.out),
                            cfg->shots, rs.rcfg.nr_local, cfg->sample_steps, rec_t,
                            static_cast<int32_t>(rs.vol_elems));
                        if (do_overlap) {
                            ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "rec ev");
                            ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "rec wait");
                        }
                    }
                }
            }

            if (!do_overlap) {
                // Synchronous mode: full compute -> halo exchange -> next substep
                if (P > 1 && t > 0) {
                    halo_sec += exchange_ptr_halos(ranks, cfg->shots, fwd_s_ptrs, p2p_ok, host_stage.ptr);
                }
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    launch_v_subrange(rs, cfg->shots, 0, rs.rcfg.local_lz - 4, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                    if (rs.rcfg.ns_local > 0) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_e3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz), (GM_ADDR)(rs.bz),
                            (GM_ADDR)(rs.src), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), cfg->dt);
                    }
                }
                if (P > 1) {
                    halo_sec += exchange_ptr_halos(ranks, cfg->shots, fwd_v_ptrs, p2p_ok, host_stage.ptr);
                }
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    launch_s_subrange(rs, cfg->shots, 0, rs.rcfg.local_lz - 4, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                }
            } else {
                // Boundary-first dual-stream overlap (AIV on comp_stream, SDMA P2P on comm_stream)
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    if (r > 0) launch_v_subrange(rs, cfg->shots, 0, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                    if (r + 1 < P) launch_v_subrange(rs, cfg->shots, rs.rcfg.local_lz - 6, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                    if (rs.src_bnd != nullptr) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_e3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz), (GM_ADDR)(rs.bz),
                            (GM_ADDR)(rs.src_bnd), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), cfg->dt);
                    }
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "ovl v bnd ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "ovl v wait bnd");
                }
                enqueue_ptr_halos_async(ranks, cfg->shots, fwd_v_ptrs);

                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    int32_t int_start = (r > 0) ? 4 : 2;
                    int32_t int_end = (r + 1 < P) ? (rs.rcfg.local_lz - 4) : (rs.rcfg.local_lz - 2);
                    launch_v_subrange(rs, cfg->shots, int_start - 2, int_end - int_start, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                    if (rs.src_int != nullptr) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_e3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz), (GM_ADDR)(rs.bz),
                            (GM_ADDR)(rs.src_int), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), cfg->dt);
                    }
                }
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "ovl v comp");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "ovl v comm");
                }

                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    if (r > 0) launch_s_subrange(rs, cfg->shots, 0, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                    if (r + 1 < P) launch_s_subrange(rs, cfg->shots, rs.rcfg.local_lz - 6, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "ovl s bnd ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "ovl s wait bnd");
                }
                if (t + 1 < cfg->nt) {
                    enqueue_ptr_halos_async(ranks, cfg->shots, fwd_s_ptrs);
                }
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    int32_t int_start = (r > 0) ? 4 : 2;
                    int32_t int_end = (r + 1 < P) ? (rs.rcfg.local_lz - 4) : (rs.rcfg.local_lz - 2);
                    launch_s_subrange(rs, cfg->shots, int_start - 2, int_end - int_start, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream);
                }
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "ovl s comp");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "ovl s comm");
                }
            }
        }

        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "fin sync");
        }
        auto t_comp1 = std::chrono::steady_clock::now();

        stats->malloc_h2d_seconds = std::chrono::duration<double>(t_comp0 - t_init0).count();
        stats->total_compute_seconds = std::chrono::duration<double>(t_comp1 - t_comp0).count();
        stats->halo_comm_seconds = halo_sec;
        stats->total_device_bytes = total_dev_bytes;
        stats->p2p_enabled = p2p_ok ? 1 : 0;

        // D2H copy receivers and optional final vz
        for (int r = 0; r < P; ++r) {
            auto& rs = ranks[r];
            ascendwave::DeviceGuard guard(rs.rcfg.device);
            if (rs.rcfg.nr_local > 0 && out_hosts && out_hosts[r]) {
                size_t out_bytes = static_cast<size_t>(cfg->shots) *
                                   static_cast<size_t>(cfg->sample_steps) *
                                   static_cast<size_t>(rs.rcfg.nr_local) *
                                   sizeof(float);
                ascendwave::check(aclrtMemcpy(out_hosts[r], out_bytes, rs.out, out_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h out");
            }
            if (vz_final_hosts && vz_final_hosts[r]) {
                ascendwave::check(aclrtMemcpy(vz_final_hosts[r], rs.field_bytes, rs.vz, rs.field_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h vz");
            }
        }

        host_stage.release();
        for (int r = 0; r < P; ++r) ranks[r].cleanup();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_e3_dd_forward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_e3_dd_forward] unknown error\n");
        return -1;
    }
}

extern "C" int aw_e3_dd_fwi(
    const E3DDConfig* cfg,
    int32_t checkpoint_interval,
    const E3DDRankCfg* rcfgs,
    const float* const* lamb_hosts,
    const float* const* mu_hosts,
    const float* const* muzy_hosts,
    const float* const* muzx_hosts,
    const float* const* muyx_hosts,
    const float* const* bz_hosts,
    const float* const* by_hosts,
    const float* const* bx_hosts,
    const float* const* prof_hosts,
    const int32_t* const* src_hosts,
    const int32_t* const* rec_hosts,
    const float* const* q_hosts,
    const float* const* grad_rec_hosts,
    float* const* out_hosts,
    float* const* glamb_hosts,
    float* const* gmu_hosts,
    float* const* gmuzy_hosts,
    float* const* gmuzx_hosts,
    float* const* gmuyx_hosts,
    float* const* gbz_hosts,
    float* const* gby_hosts,
    float* const* gbx_hosts,
    float* const* gq_hosts,
    E3DDFwiStats* stats) {
    try {
        if (!stats) throw std::runtime_error("stats pointer must be non-null");
        validate_e3_inputs(cfg, rcfgs);
        int P = cfg->world_size;

        ascendwave::initialize();
        ascendwave::DeviceGuard entry_guard(rcfgs[0].device);
        std::vector<E3RankState> ranks(P);
        std::vector<E3RankBwd> bwds(P);
        ascendwave::dd::HostStageBuffer host_stage;

        bool p2p_ok = ascendwave::dd::enable_adjacent_p2p(P, rcfgs);
        size_t max_halo_bytes = 64;
        int32_t ckpt = checkpoint_interval;
        int32_t n_ckpts = (ckpt > 0) ? ((cfg->nt + ckpt - 1) / ckpt) : 0;
        int32_t win_len = (ckpt > 0) ? ckpt : cfg->nt;
        size_t total_dev_bytes = 0;

        for (int r = 0; r < P; ++r) {
            auto& rs = ranks[r];
            auto& bw = bwds[r];
            rs.rcfg = rcfgs[r];
            rs.device_bound = true;
            rs.use_cache = (cfg->use_cache != 0);
            rs.block_dim = ascendwave::dd::query_aiv_cores(rs.rcfg.device);

            ascendwave::DeviceGuard guard(rs.rcfg.device);
            ascendwave::check(aclrtCreateStream(&rs.comp_stream), "fwi comp_stream");
            ascendwave::check(aclrtCreateStream(&rs.comm_stream), "fwi comm_stream");
            ascendwave::check(aclrtCreateEvent(&rs.comp_done), "fwi comp_done");
            ascendwave::check(aclrtCreateEvent(&rs.comm_done), "fwi comm_done");

            rs.vol_elems = static_cast<size_t>(rs.rcfg.local_nz) *
                           static_cast<size_t>(rs.rcfg.ny) *
                           static_cast<size_t>(rs.rcfg.pitch);
            rs.vol_bytes = rs.vol_elems * sizeof(float);
            rs.field_bytes = static_cast<size_t>(cfg->shots) * rs.vol_bytes;
            rs.halo_slice_bytes = static_cast<size_t>(2) *
                                  static_cast<size_t>(rs.rcfg.ny) *
                                  static_cast<size_t>(rs.rcfg.pitch) *
                                  sizeof(float);
            if (rs.halo_slice_bytes > max_halo_bytes) max_halo_bytes = rs.halo_slice_bytes;

            size_t prof_bytes = static_cast<size_t>(rs.rcfg.local_lz + rs.rcfg.ly + rs.rcfg.pitch) * sizeof(float);
            size_t src_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * sizeof(int32_t);
            size_t rec_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.nr_local) * sizeof(int32_t);
            size_t q_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * static_cast<size_t>(cfg->nt) * sizeof(float);
            size_t out_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(cfg->sample_steps) * static_cast<size_t>(rs.rcfg.nr_local) * sizeof(float);

            rs.lamb     = rs.alloc(rs.vol_bytes + 256);
            rs.mu       = rs.alloc(rs.vol_bytes + 256);
            rs.muzy     = rs.alloc(rs.vol_bytes + 256);
            rs.muzx     = rs.alloc(rs.vol_bytes + 256);
            rs.muyx     = rs.alloc(rs.vol_bytes + 256);
            rs.bz       = rs.alloc(rs.vol_bytes + 256);
            rs.by       = rs.alloc(rs.vol_bytes + 256);
            rs.bx       = rs.alloc(rs.vol_bytes + 256);
            rs.profiles = rs.alloc(prof_bytes);
            if (rs.rcfg.ns_local > 0) {
                rs.src = rs.alloc(src_bytes);
                rs.q = rs.alloc(q_bytes);
                bw.gq = rs.alloc(q_bytes);
            }
            if (rs.rcfg.nr_local > 0) {
                rs.rec = rs.alloc(rec_bytes);
                rs.out = rs.alloc(out_bytes);
                bw.grad_rec = rs.alloc(out_bytes);
            }

            rs.vz  = rs.alloc(rs.field_bytes + 256);
            rs.vy  = rs.alloc(rs.field_bytes + 256);
            rs.vx  = rs.alloc(rs.field_bytes + 256);
            rs.szz = rs.alloc(rs.field_bytes + 256);
            rs.syy = rs.alloc(rs.field_bytes + 256);
            rs.sxx = rs.alloc(rs.field_bytes + 256);
            rs.szy = rs.alloc(rs.field_bytes + 256);
            rs.szx = rs.alloc(rs.field_bytes + 256);
            rs.syx = rs.alloc(rs.field_bytes + 256);

            // Checkpoint and history window buffers
            bw.ckpts.resize(static_cast<size_t>(n_ckpts));
            for (int32_t c = 0; c < n_ckpts; ++c) {
                for (int k = 0; k < 9; ++k) bw.ckpts[c][k] = rs.alloc(rs.field_bytes + 256);
            }
            bw.hist.resize(static_cast<size_t>(win_len));
            for (int32_t s = 0; s < win_len; ++s) {
                for (int k = 0; k < 9; ++k) bw.hist[s][k] = rs.alloc(rs.field_bytes + 256);
            }

            // Adjoint state, scratch, and local model gradients
            bw.glamb = rs.alloc(rs.vol_bytes + 256);
            bw.gmu   = rs.alloc(rs.vol_bytes + 256);
            bw.gmuzy = rs.alloc(rs.vol_bytes + 256);
            bw.gmuzx = rs.alloc(rs.vol_bytes + 256);
            bw.gmuyx = rs.alloc(rs.vol_bytes + 256);
            bw.gbz   = rs.alloc(rs.vol_bytes + 256);
            bw.gby   = rs.alloc(rs.vol_bytes + 256);
            bw.gbx   = rs.alloc(rs.vol_bytes + 256);

            bw.lvz  = rs.alloc(rs.field_bytes + 256);
            bw.lvy  = rs.alloc(rs.field_bytes + 256);
            bw.lvx  = rs.alloc(rs.field_bytes + 256);
            bw.lszz = rs.alloc(rs.field_bytes + 256);
            bw.lsyy = rs.alloc(rs.field_bytes + 256);
            bw.lsxx = rs.alloc(rs.field_bytes + 256);
            bw.lszy = rs.alloc(rs.field_bytes + 256);
            bw.lszx = rs.alloc(rs.field_bytes + 256);
            bw.lsyx = rs.alloc(rs.field_bytes + 256);
            bw.tmp0 = rs.alloc(rs.field_bytes + 256);
            bw.tmp1 = rs.alloc(rs.field_bytes + 256);
            bw.tmp2 = rs.alloc(rs.field_bytes + 256);
            bw.tmp3 = rs.alloc(rs.field_bytes + 256);
            bw.tmp4 = rs.alloc(rs.field_bytes + 256);
            bw.tmp5 = rs.alloc(rs.field_bytes + 256);

            total_dev_bytes += rs.total_bytes;

            // H2D copies and vectorized HBM zeroing across runtime aivCores
            if (lamb_hosts && lamb_hosts[r]) {
                ascendwave::check(aclrtMemcpyAsync(rs.lamb, rs.vol_bytes, lamb_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d lamb");
                ascendwave::check(aclrtMemcpyAsync(rs.mu, rs.vol_bytes, mu_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d mu");
                ascendwave::check(aclrtMemcpyAsync(rs.muzy, rs.vol_bytes, muzy_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d muzy");
                ascendwave::check(aclrtMemcpyAsync(rs.muzx, rs.vol_bytes, muzx_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d muzx");
                ascendwave::check(aclrtMemcpyAsync(rs.muyx, rs.vol_bytes, muyx_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d muyx");
                ascendwave::check(aclrtMemcpyAsync(rs.bz, rs.vol_bytes, bz_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d bz");
                ascendwave::check(aclrtMemcpyAsync(rs.by, rs.vol_bytes, by_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d by");
                ascendwave::check(aclrtMemcpyAsync(rs.bx, rs.vol_bytes, bx_hosts[r], rs.vol_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d bx");
            } else {
                int64_t mc = static_cast<int64_t>(rs.vol_elems);
                for (void* m : {rs.lamb, rs.mu, rs.muzy, rs.muzx, rs.muyx, rs.bz, rs.by, rs.bx}) {
                    launch_zero_f32(rs, m, mc);
                }
            }
            ascendwave::check(aclrtMemcpyAsync(rs.profiles, prof_bytes, prof_hosts[r], prof_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d prof");
            if (rs.rcfg.ns_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.src, src_bytes, src_hosts[r], src_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d src");
                ascendwave::check(aclrtMemcpyAsync(rs.q, q_bytes, q_hosts[r], q_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d q");
                launch_zero_f32(
                    rs, bw.gq,
                    static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local * cfg->nt);
            }
            if (rs.rcfg.nr_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.rec, rec_bytes, rec_hosts[r], rec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d rec");
                if (grad_rec_hosts && grad_rec_hosts[r]) {
                    ascendwave::check(aclrtMemcpyAsync(bw.grad_rec, out_bytes, grad_rec_hosts[r], out_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "h2d grec");
                } else {
                    launch_zero_f32(
                        rs, bw.grad_rec,
                        static_cast<int64_t>(cfg->shots) * cfg->sample_steps * rs.rcfg.nr_local);
                }
            }

            float* pbase = static_cast<float*>(rs.profiles);
            rs.damp_z = pbase;
            rs.damp_y = pbase + rs.rcfg.local_lz;
            rs.damp_x = pbase + rs.rcfg.local_lz + rs.rcfg.ly;

            int64_t fc = static_cast<int64_t>(cfg->shots) * static_cast<int64_t>(rs.vol_elems);
            for (void* st : {rs.vz, rs.vy, rs.vx, rs.szz, rs.syy, rs.sxx, rs.szy, rs.szx, rs.syx,
                             bw.lvz, bw.lvy, bw.lvx, bw.lszz, bw.lsyy, bw.lsxx, bw.lszy, bw.lszx, bw.lsyx,
                             bw.tmp0, bw.tmp1, bw.tmp2, bw.tmp3, bw.tmp4, bw.tmp5}) {
                launch_zero_f32(rs, st, fc);
            }
            int64_t vc = static_cast<int64_t>(rs.vol_elems);
            for (void* gr : {bw.glamb, bw.gmu, bw.gmuzy, bw.gmuzx, bw.gmuyx, bw.gbz, bw.gby, bw.gbx}) {
                launch_zero_f32(rs, gr, vc);
            }
        }

        if (!p2p_ok && P > 1) {
            host_stage.allocate(ranks[0].rcfg.device, max_halo_bytes, "alloc host_stage fwi");
        }
        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "fwi init sync s");
        }

        float inv_dz = 1.0f / cfg->dz;
        float inv_dy = 1.0f / cfg->dy;
        float inv_dx = 1.0f / cfg->dx;
        double halo_sec = 0.0;

        std::vector<std::array<void*, 3>> fwd_s_ptrs(P), fwd_v_ptrs(P), bwd_te_ptrs(P), bwd_tf_ptrs(P);
        for (int r = 0; r < P; ++r) {
            fwd_s_ptrs[r]  = {ranks[r].szz, ranks[r].szy, ranks[r].szx};
            fwd_v_ptrs[r]  = {ranks[r].vz, ranks[r].vy, ranks[r].vx};
            bwd_te_ptrs[r] = {bwds[r].tmp0, bwds[r].tmp3, bwds[r].tmp4}; // t_ezz, t_ezy, t_ezx
            bwd_tf_ptrs[r] = {bwds[r].tmp0, bwds[r].tmp1, bwds[r].tmp2}; // t_fz, t_fy, t_fx
        }

        const bool do_overlap = supports_e3_overlap(ranks, cfg->overlap, p2p_ok);
        if (do_overlap) {
            partition_e3_overlap_sources(ranks, cfg->shots, src_hosts);
        }

        auto step_fwd_all = [&](int32_t t, bool cap, int32_t hslot) {
            if (!do_overlap) {
                if (P > 1) {
                    halo_sec += exchange_ptr_halos(ranks, cfg->shots, fwd_s_ptrs, p2p_ok, host_stage.ptr);
                }
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    auto& bw = bwds[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    launch_v_subrange(
                        rs, cfg->shots, 0, rs.rcfg.local_lz - 4, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream,
                        cap ? bw.hist[hslot][0] : nullptr, cap ? bw.hist[hslot][1] : nullptr, cap ? bw.hist[hslot][2] : nullptr);
                    if (rs.rcfg.ns_local > 0) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_e3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz), (GM_ADDR)(rs.bz),
                            (GM_ADDR)(rs.src), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), cfg->dt);
                    }
                }
                if (P > 1) {
                    halo_sec += exchange_ptr_halos(ranks, cfg->shots, fwd_v_ptrs, p2p_ok, host_stage.ptr);
                }
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    auto& bw = bwds[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    launch_s_subrange(
                        rs, cfg->shots, 0, rs.rcfg.local_lz - 4, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream,
                        cap ? bw.hist[hslot][3] : nullptr, cap ? bw.hist[hslot][4] : nullptr, cap ? bw.hist[hslot][5] : nullptr,
                        cap ? bw.hist[hslot][6] : nullptr, cap ? bw.hist[hslot][7] : nullptr, cap ? bw.hist[hslot][8] : nullptr);
                }
            } else {
                // Boundary-first dual-stream overlap for forward and checkpoint replay
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    auto& bw = bwds[r];
                    void* h0 = cap ? bw.hist[hslot][0] : nullptr;
                    void* h1 = cap ? bw.hist[hslot][1] : nullptr;
                    void* h2 = cap ? bw.hist[hslot][2] : nullptr;
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    if (r > 0) launch_v_subrange(rs, cfg->shots, 0, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream, h0, h1, h2);
                    if (r + 1 < P) launch_v_subrange(rs, cfg->shots, rs.rcfg.local_lz - 6, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream, h0, h1, h2);
                    if (rs.src_bnd != nullptr) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_e3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz), (GM_ADDR)(rs.bz),
                            (GM_ADDR)(rs.src_bnd), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), cfg->dt);
                    }
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "fwi v ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "fwi v wait");
                }
                enqueue_ptr_halos_async(ranks, cfg->shots, fwd_v_ptrs);
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    auto& bw = bwds[r];
                    void* h0 = cap ? bw.hist[hslot][0] : nullptr;
                    void* h1 = cap ? bw.hist[hslot][1] : nullptr;
                    void* h2 = cap ? bw.hist[hslot][2] : nullptr;
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    int32_t int_start = (r > 0) ? 4 : 2;
                    int32_t int_end = (r + 1 < P) ? (rs.rcfg.local_lz - 4) : (rs.rcfg.local_lz - 2);
                    launch_v_subrange(rs, cfg->shots, int_start - 2, int_end - int_start, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream, h0, h1, h2);
                    if (rs.src_int != nullptr) {
                        uint32_t src_bd = ascendwave::dd::clamped_block_dim(
                            rs.block_dim,
                            static_cast<int64_t>(cfg->shots) * rs.rcfg.ns_local);
                        aw_e3dd_inject_source_kernel<<<src_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz), (GM_ADDR)(rs.bz),
                            (GM_ADDR)(rs.src_int), (GM_ADDR)(rs.q),
                            cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                            static_cast<int32_t>(rs.vol_elems), cfg->dt);
                    }
                }
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "fwi ovl v cs");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "fwi ovl v cm");
                }

                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    auto& bw = bwds[r];
                    void* h3 = cap ? bw.hist[hslot][3] : nullptr;
                    void* h4 = cap ? bw.hist[hslot][4] : nullptr;
                    void* h5 = cap ? bw.hist[hslot][5] : nullptr;
                    void* h6 = cap ? bw.hist[hslot][6] : nullptr;
                    void* h7 = cap ? bw.hist[hslot][7] : nullptr;
                    void* h8 = cap ? bw.hist[hslot][8] : nullptr;
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    if (r > 0) launch_s_subrange(rs, cfg->shots, 0, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream, h3, h4, h5, h6, h7, h8);
                    if (r + 1 < P) launch_s_subrange(rs, cfg->shots, rs.rcfg.local_lz - 6, 2, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream, h3, h4, h5, h6, h7, h8);
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "fwi s ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "fwi s wait");
                }
                enqueue_ptr_halos_async(ranks, cfg->shots, fwd_s_ptrs);
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    auto& bw = bwds[r];
                    void* h3 = cap ? bw.hist[hslot][3] : nullptr;
                    void* h4 = cap ? bw.hist[hslot][4] : nullptr;
                    void* h5 = cap ? bw.hist[hslot][5] : nullptr;
                    void* h6 = cap ? bw.hist[hslot][6] : nullptr;
                    void* h7 = cap ? bw.hist[hslot][7] : nullptr;
                    void* h8 = cap ? bw.hist[hslot][8] : nullptr;
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    int32_t int_start = (r > 0) ? 4 : 2;
                    int32_t int_end = (r + 1 < P) ? (rs.rcfg.local_lz - 4) : (rs.rcfg.local_lz - 2);
                    launch_s_subrange(rs, cfg->shots, int_start - 2, int_end - int_start, inv_dz, inv_dy, inv_dx, cfg->dt, rs.comp_stream, h3, h4, h5, h6, h7, h8);
                }
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "fwi ovl s cs");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "fwi ovl s cm");
                }
            }
        };

        // ---- Forward pass ----
        auto t_fwd0 = std::chrono::steady_clock::now();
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
                        aw_e3dd_inc_record_kernel<<<rec_bd, nullptr, rs.comp_stream>>>(
                            (GM_ADDR)(rs.vz),
                            (GM_ADDR)(rs.rec),
                            (GM_ADDR)(rs.out),
                            cfg->shots, rs.rcfg.nr_local, cfg->sample_steps, rec_t,
                            static_cast<int32_t>(rs.vol_elems));
                    }
                }
            }
            if (ckpt > 0 && (t % ckpt == 0)) {
                int32_t cidx = t / ckpt;
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    std::array<void*, 9> st = {rs.vz, rs.vy, rs.vx, rs.szz, rs.syy, rs.sxx, rs.szy, rs.szx, rs.syx};
                    for (int k = 0; k < 9; ++k) {
                        ascendwave::check(aclrtMemcpyAsync(bwds[r].ckpts[cidx][k], rs.field_bytes, st[k], rs.field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rs.comp_stream), "ckpt d2d");
                    }
                }
            }
            step_fwd_all(t, ckpt <= 0, ckpt <= 0 ? t : 0);
        }
        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "fwd sync s");
        }
        auto t_fwd1 = std::chrono::steady_clock::now();

        // ---- Exact discrete-adjoint backward pass ----
        int32_t active_base = (ckpt <= 0) ? 0 : -1;
        for (int32_t t = cfg->nt - 1; t >= 0; --t) {
            int32_t hslot = t;
            if (ckpt > 0) {
                int32_t base = (t / ckpt) * ckpt;
                if (active_base != base) {
                    int32_t cidx = base / ckpt;
                    for (int r = 0; r < P; ++r) {
                        auto& rs = ranks[r];
                        ascendwave::DeviceGuard guard(rs.rcfg.device);
                        std::array<void*, 9> st = {rs.vz, rs.vy, rs.vx, rs.szz, rs.syy, rs.sxx, rs.szy, rs.szx, rs.syx};
                        for (int k = 0; k < 9; ++k) {
                            ascendwave::check(aclrtMemcpyAsync(st[k], rs.field_bytes, bwds[r].ckpts[cidx][k], rs.field_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, rs.comp_stream), "load d2d");
                        }
                    }
                    int32_t end = base + ckpt;
                    if (end > cfg->nt) end = cfg->nt;
                    for (int32_t rt = base; rt < end; ++rt) {
                        step_fwd_all(rt, true, rt - base);
                    }
                    active_base = base;
                }
                hslot = t - base;
            }

            // 1) Stress adjoint prep, overlapping P2P (t_ezz, t_ezy, t_ezx) with material grad accumulation
            for (int r = 0; r < P; ++r) {
                auto& rs = ranks[r];
                auto& bw = bwds[r];
                ascendwave::DeviceGuard guard(rs.rcfg.device);
                aw_e3dd_inc_bwd_s_prep_kernel<<<rs.block_dim, nullptr, rs.comp_stream>>>(
                    (GM_ADDR)(bw.lszz), (GM_ADDR)(bw.lsyy), (GM_ADDR)(bw.lsxx),
                    (GM_ADDR)(bw.lszy), (GM_ADDR)(bw.lszx), (GM_ADDR)(bw.lsyx),
                    (GM_ADDR)(rs.lamb), (GM_ADDR)(rs.mu),
                    (GM_ADDR)(rs.muzy), (GM_ADDR)(rs.muzx), (GM_ADDR)(rs.muyx),
                    (GM_ADDR)(rs.damp_z), (GM_ADDR)(rs.damp_y), (GM_ADDR)(rs.damp_x),
                    (GM_ADDR)(bw.tmp0), (GM_ADDR)(bw.tmp1), (GM_ADDR)(bw.tmp2),
                    (GM_ADDR)(bw.tmp3), (GM_ADDR)(bw.tmp4), (GM_ADDR)(bw.tmp5),
                    cfg->shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
                    rs.rcfg.local_lz, rs.rcfg.ly, rs.rcfg.lx,
                    rs.rcfg.pml_z0, rs.rcfg.pml_z1, rs.rcfg.pml_y0, rs.rcfg.pml_y1,
                    rs.rcfg.pml_x0, rs.rcfg.pml_x1, cfg->dt);
                if (do_overlap) {
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "bwd s prep ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "bwd s prep wait");
                }
            }
            if (do_overlap) {
                enqueue_ptr_halos_async(ranks, cfg->shots, bwd_te_ptrs);
            }
            for (int r = 0; r < P; ++r) {
                auto& rs = ranks[r];
                auto& bw = bwds[r];
                ascendwave::DeviceGuard guard(rs.rcfg.device);
                aw_e3dd_inc_bwd_s_grad_kernel<<<rs.block_dim, nullptr, rs.comp_stream>>>(
                    (GM_ADDR)(bw.lszz), (GM_ADDR)(bw.lsyy), (GM_ADDR)(bw.lsxx),
                    (GM_ADDR)(bw.lszy), (GM_ADDR)(bw.lszx), (GM_ADDR)(bw.lsyx),
                    (GM_ADDR)(bw.hist[hslot][3]), (GM_ADDR)(bw.hist[hslot][4]), (GM_ADDR)(bw.hist[hslot][5]),
                    (GM_ADDR)(bw.hist[hslot][6]), (GM_ADDR)(bw.hist[hslot][7]), (GM_ADDR)(bw.hist[hslot][8]),
                    (GM_ADDR)(bw.glamb), (GM_ADDR)(bw.gmu),
                    (GM_ADDR)(bw.gmuzy), (GM_ADDR)(bw.gmuzx), (GM_ADDR)(bw.gmuyx),
                    cfg->shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
                    rs.rcfg.local_lz, rs.rcfg.ly, rs.rcfg.lx, cfg->dt);
            }
            if (do_overlap) {
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "bwd te cs");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "bwd te cm");
                }
            } else if (P > 1) {
                halo_sec += exchange_ptr_halos(ranks, cfg->shots, bwd_te_ptrs, p2p_ok, host_stage.ptr);
            }

            // 2) Stress gather -> source adjoint -> sync before reusing tmp0..tmp2 in v_prep
            for (int r = 0; r < P; ++r) {
                auto& rs = ranks[r];
                auto& bw = bwds[r];
                ascendwave::DeviceGuard guard(rs.rcfg.device);
                aw_e3dd_inc_bwd_s_gather_kernel<<<rs.block_dim, nullptr, rs.comp_stream>>>(
                    (GM_ADDR)(bw.lvz), (GM_ADDR)(bw.lvy), (GM_ADDR)(bw.lvx),
                    (GM_ADDR)(bw.tmp0), (GM_ADDR)(bw.tmp1), (GM_ADDR)(bw.tmp2),
                    (GM_ADDR)(bw.tmp3), (GM_ADDR)(bw.tmp4), (GM_ADDR)(bw.tmp5),
                    cfg->shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
                    rs.rcfg.local_lz, rs.rcfg.ly, rs.rcfg.lx,
                    inv_dz, inv_dy, inv_dx);

                if (rs.rcfg.ns_local > 0) {
                    // Kernel executes serially on block 0 for deterministic gbz accumulation.
                    uint32_t adj_src_bd = ascendwave::dd::clamped_block_dim(rs.block_dim, 1);
                    aw_e3dd_adj_source_kernel<<<adj_src_bd, nullptr, rs.comp_stream>>>(
                        (GM_ADDR)(bw.lvz), (GM_ADDR)(rs.bz),
                        (GM_ADDR)(rs.src), (GM_ADDR)(rs.q),
                        (GM_ADDR)(bw.gq), (GM_ADDR)(bw.gbz),
                        cfg->shots, rs.rcfg.ns_local, cfg->nt, t,
                        static_cast<int32_t>(rs.vol_elems), cfg->dt);
                }
            }
            if (do_overlap) {
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "bwd sg cs");
                }
            }

            // 3) Velocity prep, overlapping P2P (t_fz, t_fy, t_fx) with buoyancy grad accumulation
            for (int r = 0; r < P; ++r) {
                auto& rs = ranks[r];
                auto& bw = bwds[r];
                ascendwave::DeviceGuard guard(rs.rcfg.device);
                aw_e3dd_inc_bwd_v_prep_kernel<<<rs.block_dim, nullptr, rs.comp_stream>>>(
                    (GM_ADDR)(bw.lvz), (GM_ADDR)(bw.lvy), (GM_ADDR)(bw.lvx),
                    (GM_ADDR)(rs.bz), (GM_ADDR)(rs.by), (GM_ADDR)(rs.bx),
                    (GM_ADDR)(rs.damp_z), (GM_ADDR)(rs.damp_y), (GM_ADDR)(rs.damp_x),
                    (GM_ADDR)(bw.tmp0), (GM_ADDR)(bw.tmp1), (GM_ADDR)(bw.tmp2),
                    cfg->shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
                    rs.rcfg.local_lz, rs.rcfg.ly, rs.rcfg.lx,
                    rs.rcfg.pml_z0, rs.rcfg.pml_z1, rs.rcfg.pml_y0, rs.rcfg.pml_y1,
                    rs.rcfg.pml_x0, rs.rcfg.pml_x1, cfg->dt);
                if (do_overlap) {
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "bwd v prep ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "bwd v prep wait");
                }
            }
            if (do_overlap) {
                enqueue_ptr_halos_async(ranks, cfg->shots, bwd_tf_ptrs);
            }
            for (int r = 0; r < P; ++r) {
                auto& rs = ranks[r];
                auto& bw = bwds[r];
                ascendwave::DeviceGuard guard(rs.rcfg.device);
                aw_e3dd_inc_bwd_v_grad_kernel<<<rs.block_dim, nullptr, rs.comp_stream>>>(
                    (GM_ADDR)(bw.lvz), (GM_ADDR)(bw.lvy), (GM_ADDR)(bw.lvx),
                    (GM_ADDR)(bw.hist[hslot][0]), (GM_ADDR)(bw.hist[hslot][1]), (GM_ADDR)(bw.hist[hslot][2]),
                    (GM_ADDR)(bw.gbz), (GM_ADDR)(bw.gby), (GM_ADDR)(bw.gbx),
                    cfg->shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
                    rs.rcfg.local_lz, rs.rcfg.ly, rs.rcfg.lx, cfg->dt);
            }
            if (do_overlap) {
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "bwd tf cs");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "bwd tf cm");
                }
            } else if (P > 1) {
                halo_sec += exchange_ptr_halos(ranks, cfg->shots, bwd_tf_ptrs, p2p_ok, host_stage.ptr);
            }

            // 4) Velocity gather and receiver residual injection
            for (int r = 0; r < P; ++r) {
                auto& rs = ranks[r];
                auto& bw = bwds[r];
                ascendwave::DeviceGuard guard(rs.rcfg.device);
                aw_e3dd_inc_bwd_v_gather_kernel<<<rs.block_dim, nullptr, rs.comp_stream>>>(
                    (GM_ADDR)(bw.lszz), (GM_ADDR)(bw.lsyy), (GM_ADDR)(bw.lsxx),
                    (GM_ADDR)(bw.lszy), (GM_ADDR)(bw.lszx), (GM_ADDR)(bw.lsyx),
                    (GM_ADDR)(bw.tmp0), (GM_ADDR)(bw.tmp1), (GM_ADDR)(bw.tmp2),
                    cfg->shots, rs.rcfg.local_nz, rs.rcfg.ny, rs.rcfg.pitch,
                    rs.rcfg.local_lz, rs.rcfg.ly, rs.rcfg.lx,
                    inv_dz, inv_dy, inv_dx);

                if (t % cfg->receiver_stride == 0 && rs.rcfg.nr_local > 0) {
                    int32_t rec_t = t / cfg->receiver_stride;
                    uint32_t rec_bd = ascendwave::dd::clamped_block_dim(
                        rs.block_dim,
                        static_cast<int64_t>(cfg->shots) * rs.rcfg.nr_local);
                    aw_e3dd_inc_inject_rec_kernel<<<rec_bd, nullptr, rs.comp_stream>>>(
                        (GM_ADDR)(bw.lvz), (GM_ADDR)(rs.rec), (GM_ADDR)(bw.grad_rec),
                        cfg->shots, rs.rcfg.nr_local, cfg->sample_steps, rec_t,
                        static_cast<int32_t>(rs.vol_elems));
                }
            }
            if (do_overlap) {
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "bwd vg cs");
                }
            }
        }

        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "bwd sync s");
        }
        auto t_bwd1 = std::chrono::steady_clock::now();

        stats->fwd_seconds = std::chrono::duration<double>(t_fwd1 - t_fwd0).count();
        stats->bwd_seconds = std::chrono::duration<double>(t_bwd1 - t_fwd1).count();
        stats->halo_comm_seconds = halo_sec;
        stats->total_device_bytes = total_dev_bytes;
        stats->p2p_enabled = p2p_ok ? 1 : 0;

        // D2H copy receivers and gradients when host buffers are provided
        for (int r = 0; r < P; ++r) {
            auto& rs = ranks[r];
            auto& bw = bwds[r];
            ascendwave::DeviceGuard guard(rs.rcfg.device);
            if (rs.rcfg.nr_local > 0 && out_hosts && out_hosts[r]) {
                size_t out_bytes = static_cast<size_t>(cfg->shots) *
                                   static_cast<size_t>(cfg->sample_steps) *
                                   static_cast<size_t>(rs.rcfg.nr_local) *
                                   sizeof(float);
                ascendwave::check(aclrtMemcpy(out_hosts[r], out_bytes, rs.out, out_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h out");
            }
            if (glamb_hosts && glamb_hosts[r]) {
                ascendwave::check(aclrtMemcpy(glamb_hosts[r], rs.vol_bytes, bw.glamb, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gl");
                ascendwave::check(aclrtMemcpy(gmu_hosts[r], rs.vol_bytes, bw.gmu, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gm");
                ascendwave::check(aclrtMemcpy(gmuzy_hosts[r], rs.vol_bytes, bw.gmuzy, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmzy");
                ascendwave::check(aclrtMemcpy(gmuzx_hosts[r], rs.vol_bytes, bw.gmuzx, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmzx");
                ascendwave::check(aclrtMemcpy(gmuyx_hosts[r], rs.vol_bytes, bw.gmuyx, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gmyx");
                ascendwave::check(aclrtMemcpy(gbz_hosts[r], rs.vol_bytes, bw.gbz, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gbz");
                ascendwave::check(aclrtMemcpy(gby_hosts[r], rs.vol_bytes, bw.gby, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gby");
                ascendwave::check(aclrtMemcpy(gbx_hosts[r], rs.vol_bytes, bw.gbx, rs.vol_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gbx");
            }
            if (rs.rcfg.ns_local > 0 && gq_hosts && gq_hosts[r]) {
                size_t q_bytes = static_cast<size_t>(cfg->shots) *
                                 static_cast<size_t>(rs.rcfg.ns_local) *
                                 static_cast<size_t>(cfg->nt) *
                                 sizeof(float);
                ascendwave::check(aclrtMemcpy(gq_hosts[r], q_bytes, bw.gq, q_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h gq");
            }
        }

        host_stage.release();
        for (int r = 0; r < P; ++r) ranks[r].cleanup();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_e3_dd_fwi] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_e3_dd_fwi] unknown error\n");
        return -1;
    }
}
