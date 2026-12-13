// Native multi-NPU 3D 4th-order scalar acoustic Z-slab domain decomposition (forward).
#include "dd_common.h"
#include "runtime.h"

// Rename included extern "C" __global__ __aicore__ entry points so this translation
// unit links alongside scalar3d.cpp inside a single libascendwave.so without
// duplicate host-stub or device-kernel symbols under bisheng -x asc.
#define aw_scalar3_stage_forward         aw_s3dd_inc_stage_forward
#define aw_scalar3_stage_adjoint         aw_s3dd_inc_stage_adjoint
#define aw_scalar3_fwd_interior          aw_s3dd_inc_fwd_interior
#define aw_scalar3_fwd_x_pml_strips      aw_s3dd_inc_fwd_x_pml_strips
#define aw_scalar3_adj_interior          aw_s3dd_inc_adj_interior
#define aw_scalar3_adj_x_pml_strips      aw_s3dd_inc_adj_x_pml_strips
#define aw_scalar3_inject                aw_s3dd_inc_inject
#define aw_scalar3_record                aw_s3dd_inc_record
#define aw_scalar3_record_grad_f         aw_s3dd_inc_record_grad_f
#define aw_scalar3_record_grad_r         aw_s3dd_inc_record_grad_r
#define aw_scalar3_zero_f32              aw_s3dd_inc_zero_f32
#define aw_scalar3_fwd_zy_pml            aw_s3dd_inc_fwd_zy_pml
#define aw_scalar3_adj_zy_pml            aw_s3dd_inc_adj_zy_pml
#define aw_scalar3_fwd_x_pml_strips_fast aw_s3dd_inc_fwd_x_pml_strips_fast
#define aw_scalar3_adj_x_pml_strips_fast aw_s3dd_inc_adj_x_pml_strips_fast
#include "scalar3d_general_kernels.h"
#include "scalar3d_interior_kernels.h"
#include "scalar3d_source_receiver_kernels.h"
#include "scalar3d_zy_pml_kernels.h"
#undef aw_scalar3_stage_forward
#undef aw_scalar3_stage_adjoint
#undef aw_scalar3_fwd_interior
#undef aw_scalar3_fwd_x_pml_strips
#undef aw_scalar3_adj_interior
#undef aw_scalar3_adj_x_pml_strips
#undef aw_scalar3_inject
#undef aw_scalar3_record
#undef aw_scalar3_record_grad_f
#undef aw_scalar3_record_grad_r
#undef aw_scalar3_zero_f32
#undef aw_scalar3_fwd_zy_pml
#undef aw_scalar3_adj_zy_pml
#undef aw_scalar3_fwd_x_pml_strips_fast
#undef aw_scalar3_adj_x_pml_strips_fast

#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr int32_t S3DD_RADIUS = 2;
constexpr int64_t S3DD_ZERO_TILE = 16384;

struct S3DDRankCfg {
    int32_t device;
    int32_t local_nz, ny, pitch, local_lz, ly, lx;
    int32_t fwd_lo_z, fwd_hi_z, fwd_lo_y, fwd_hi_y, fwd_lo_x, fwd_hi_x;
    int32_t off_ay, off_ax, profiles_len;
    int32_t ns_local, nr_local;
    int32_t exchange_psiz; // 1 if rank boundary touches Z-PML, else 0
};

struct S3DDConfig {
    int32_t world_size;
    int32_t shots, nt, receiver_stride, sample_steps;
    int32_t use_cache, overlap;
    float dz, dy, dx;
};

struct S3DDStats {
    double total_compute_seconds;
    double halo_comm_seconds;
    double malloc_h2d_seconds;
    size_t total_device_bytes;
    int32_t p2p_enabled;
};

struct S3RankState {
    S3DDRankCfg rcfg{};
    bool device_bound = false;
    aclrtStream comp_stream = nullptr;
    aclrtStream comm_stream = nullptr;
    aclrtEvent comp_done = nullptr;

    uint32_t aiv_cores = 1;
    uint32_t blocks = 1;
    uint32_t sparse = 1;
    int64_t plane = 0;
    size_t state_bytes = 0;
    size_t halo_slice_bytes = 0; // 2 * ny * pitch * sizeof(float)

    std::vector<void*> allocs;
    size_t total_bytes = 0;
    bool use_cache = false;

    void *c = nullptr, *profiles = nullptr;
    void *src = nullptr, *src_bnd = nullptr, *src_int = nullptr, *rec = nullptr, *q = nullptr, *out = nullptr;
    void *u = nullptr, *prev = nullptr, *next = nullptr;
    void *psi[3]{}, *pn[3]{}, *zeta[3]{}, *zn[3]{};

    S3RankState() = default;
    S3RankState(const S3RankState&) = delete;
    S3RankState& operator=(const S3RankState&) = delete;
    ~S3RankState() noexcept { cleanup(); }

    void* alloc(size_t bytes) {
        if (bytes == 0) bytes = 64;
        void* p = nullptr;
        if (use_cache) {
            p = ascendwave::dd::global_hbm_cache().acquire(rcfg.device, bytes);
        } else {
            p = ascendwave::mallocWithTrim(rcfg.device, bytes, "s3dd malloc");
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

    void rotate() noexcept {
        std::swap(prev, u);
        std::swap(u, next);
        for (int a = 0; a < 3; ++a) {
            std::swap(psi[a], pn[a]);
            std::swap(zeta[a], zn[a]);
        }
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

uint8_t* s3dd_ptr(void* p) noexcept { return static_cast<uint8_t*>(p); }

void launch_s3_zero_bytes(const S3RankState& rs, void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    if ((bytes & 31) == 0) {
        int64_t count = static_cast<int64_t>(bytes / sizeof(float));
        int64_t tiles = (count + S3DD_ZERO_TILE - 1) / S3DD_ZERO_TILE;
        uint32_t bd = ascendwave::dd::clamped_block_dim(rs.aiv_cores, tiles);
        aw_s3dd_inc_zero_f32<<<bd, nullptr, rs.comp_stream>>>(s3dd_ptr(ptr), count);
    } else {
        ascendwave::check(
            aclrtMemsetAsync(ptr, bytes, 0, bytes, rs.comp_stream),
            "s3dd zero memset");
    }
}

void validate_s3_inputs(const S3DDConfig* cfg, const S3DDRankCfg* rcfgs) {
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
            throw std::runtime_error("invalid rank grid dimensions for scalar3d DD");
        }
        if (rc.ny != rcfgs[0].ny || rc.pitch != rcfgs[0].pitch) {
            throw std::runtime_error("all ranks must share identical ny and pitch");
        }
    }
}

bool supports_s3_overlap(const std::vector<S3RankState>& ranks, int32_t req_overlap, bool p2p_ok) {
    int P = static_cast<int>(ranks.size());
    if (req_overlap == 0 || P <= 1 || !p2p_ok) return false;
    for (int r = 0; r < P; ++r) {
        const auto& c = ranks[r].rcfg;
        if (c.exchange_psiz != 0) return false;
        int32_t min_lz = (r > 0 && r + 1 < P) ? 8 : 6;
        if (c.local_lz < min_lz) return false;
        if (r > 0 && c.fwd_lo_z > 2) return false;
        if (r + 1 < P && c.fwd_hi_z < c.local_lz - 2) return false;
        // Require a non-empty remaining interior Z-range in overlap step 2 so
        // launch_s3_subrange keeps useSplitInterior true instead of falling back
        // to full-slab stage_forward(..., skipInterior=0) during async halo DMA.
        int32_t int_lo = std::max(c.fwd_lo_z, (r > 0) ? 4 : S3DD_RADIUS);
        int32_t int_hi = std::min(c.fwd_hi_z, (r + 1 < P) ? (c.local_lz - 4) : (c.local_lz - S3DD_RADIUS));
        if (int_hi <= int_lo) return false;
        int xLeftEnd = (c.fwd_lo_x > S3DD_RADIUS) ? ((c.fwd_lo_x + 7) & ~7) : 0;
        int xRightStart = (c.fwd_hi_x < c.lx - S3DD_RADIUS) ? (c.fwd_hi_x & ~7) : c.pitch;
        bool split_ok = (c.fwd_hi_y > c.fwd_lo_y) &&
                        (xLeftEnd < xRightStart) &&
                        (xLeftEnd <= STAGGERED_TILE) &&
                        (c.pitch - xRightStart <= STAGGERED_TILE);
        if (!split_ok) return false;
        if (xLeftEnd > 0 || xRightStart < c.pitch) {
            int maxW = std::max(xLeftEnd, c.pitch - xRightStart);
            bool fast_strip = (maxW + 16 <= c.pitch) &&
                              (maxW <= AW_FSTRIP_TILE) &&
                              (AW_FSTRIP_WIN >= maxW + 16);
            if (!fast_strip) return false;
        }
    }
    return true;
}

void launch_s3_zy_pml(
    S3RankState& rs,
    int32_t shots,
    bool useSplitInterior,
    float dz, float dy, float dx) {
    const auto& c = rs.rcfg;
    bool useFastZyPml = useSplitInterior && (c.pitch <= AW_ZY_TILE) && ((AW_ZY_WIN / c.pitch) >= 5);
    if (useFastZyPml) {
        aw_s3dd_inc_fwd_zy_pml<<<rs.blocks, nullptr, rs.comp_stream>>>(
            s3dd_ptr(rs.u), s3dd_ptr(rs.prev),
            s3dd_ptr(rs.psi[0]), s3dd_ptr(rs.psi[1]), s3dd_ptr(rs.zeta[0]), s3dd_ptr(rs.zeta[1]),
            s3dd_ptr(rs.next), s3dd_ptr(rs.pn[0]), s3dd_ptr(rs.pn[1]), s3dd_ptr(rs.zn[0]), s3dd_ptr(rs.zn[1]),
            s3dd_ptr(rs.c), s3dd_ptr(rs.profiles), nullptr,
            rs.plane * shots, rs.plane, c.local_nz, c.ny, c.pitch, c.local_lz, c.ly,
            c.fwd_lo_z, c.fwd_hi_z, c.fwd_lo_y, c.fwd_hi_y,
            c.off_ay, c.off_ax, 1.f / dz, 1.f / dy, 1.f / dx);
    } else {
        aw_s3dd_inc_stage_forward<<<rs.blocks, nullptr, rs.comp_stream>>>(
            s3dd_ptr(rs.u), s3dd_ptr(rs.prev),
            s3dd_ptr(rs.psi[0]), s3dd_ptr(rs.psi[1]), s3dd_ptr(rs.psi[2]),
            s3dd_ptr(rs.zeta[0]), s3dd_ptr(rs.zeta[1]), s3dd_ptr(rs.zeta[2]),
            s3dd_ptr(rs.next), s3dd_ptr(rs.pn[0]), s3dd_ptr(rs.pn[1]), s3dd_ptr(rs.pn[2]),
            s3dd_ptr(rs.zn[0]), s3dd_ptr(rs.zn[1]), s3dd_ptr(rs.zn[2]),
            s3dd_ptr(rs.c), s3dd_ptr(rs.profiles), nullptr,
            rs.plane * shots, rs.plane, c.local_nz, c.ny, c.pitch, c.local_lz, c.ly, S3DD_RADIUS,
            c.fwd_lo_z, c.fwd_hi_z, c.fwd_lo_y, c.fwd_hi_y, c.fwd_lo_x, c.fwd_hi_x,
            c.off_ay, c.off_ax, 1.f / dz, 1.f / dy, 1.f / dx, useSplitInterior ? 1 : 0);
    }
}

void partition_s3_overlap_sources(
    std::vector<S3RankState>& ranks,
    int32_t shots,
    const int64_t* const* src_hosts) {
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
            int64_t idx = src_hosts[r][i];
            if (idx < 0) continue;
            int32_t zl = static_cast<int32_t>(idx / z_stride);
            if ((r > 0 && zl < 4) || (r + 1 < P && zl >= rs.rcfg.local_lz - 4)) {
                has_bnd = true;
            } else {
                has_int = true;
            }
        }
        if (has_bnd && has_int) {
            std::vector<int64_t> bnd(static_cast<size_t>(total_s), -1);
            std::vector<int64_t> intr(static_cast<size_t>(total_s), -1);
            for (int64_t i = 0; i < total_s; ++i) {
                int64_t idx = src_hosts[r][i];
                if (idx < 0) continue;
                int32_t zl = static_cast<int32_t>(idx / z_stride);
                if ((r > 0 && zl < 4) || (r + 1 < P && zl >= rs.rcfg.local_lz - 4)) {
                    bnd[static_cast<size_t>(i)] = idx;
                } else {
                    intr[static_cast<size_t>(i)] = idx;
                }
            }
            size_t src_bytes = static_cast<size_t>(total_s) * sizeof(int64_t);
            ascendwave::DeviceGuard guard(rs.rcfg.device);
            rs.src_bnd = rs.alloc(src_bytes);
            rs.src_int = rs.alloc(src_bytes);
            ascendwave::check(aclrtMemcpy(rs.src_bnd, src_bytes, bnd.data(), src_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "s3dd h2d src_bnd");
            ascendwave::check(aclrtMemcpy(rs.src_int, src_bytes, intr.data(), src_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "s3dd h2d src_int");
        } else if (has_bnd) {
            rs.src_bnd = rs.src;
        } else if (has_int) {
            rs.src_int = rs.src;
        }
    }
}

void launch_s3_subrange(
    S3RankState& rs,
    int32_t shots,
    int32_t z_lo,
    int32_t z_hi,
    bool run_zy_pml,
    int32_t strip_z0,
    int32_t strip_z1,
    float dz, float dy, float dx) {
    const auto& c = rs.rcfg;
    int xLeftEnd = (c.fwd_lo_x > S3DD_RADIUS) ? ((c.fwd_lo_x + 7) & ~7) : 0;
    int xRightStart = (c.fwd_hi_x < c.lx - S3DD_RADIUS) ? (c.fwd_hi_x & ~7) : c.pitch;
    bool useSplitInterior = (z_hi > z_lo) && (c.fwd_hi_y > c.fwd_lo_y) &&
        (xLeftEnd < xRightStart) && (xLeftEnd <= STAGGERED_TILE) &&
        (c.pitch - xRightStart <= STAGGERED_TILE);

    if (useSplitInterior) {
        aw_s3dd_inc_fwd_interior<<<rs.blocks, nullptr, rs.comp_stream>>>(
            s3dd_ptr(rs.u), s3dd_ptr(rs.prev), s3dd_ptr(rs.next), s3dd_ptr(rs.c), nullptr,
            rs.plane * shots, rs.plane, c.ny, c.pitch, S3DD_RADIUS,
            z_lo, z_hi, c.fwd_lo_y, c.fwd_hi_y,
            1.f / (dz * dz), 1.f / (dy * dy), 1.f / (dx * dx));
    }

    if (run_zy_pml) {
        launch_s3_zy_pml(rs, shots, useSplitInterior, dz, dy, dx);
    }

    if (useSplitInterior && strip_z1 > strip_z0 && (xLeftEnd > 0 || xRightStart < c.pitch)) {
        int maxW = std::max(xLeftEnd, c.pitch - xRightStart);
        bool useFastStrip = (maxW + 16 <= c.pitch) && (maxW <= AW_FSTRIP_TILE) && (AW_FSTRIP_WIN >= maxW + 16);
        if (useFastStrip) {
            aw_s3dd_inc_fwd_x_pml_strips_fast<<<rs.blocks, nullptr, rs.comp_stream>>>(
                s3dd_ptr(rs.u), s3dd_ptr(rs.psi[2]), s3dd_ptr(rs.zeta[2]),
                s3dd_ptr(rs.next), s3dd_ptr(rs.pn[2]), s3dd_ptr(rs.zn[2]),
                s3dd_ptr(rs.c), s3dd_ptr(rs.profiles), nullptr,
                rs.plane * shots, rs.plane, c.ny, c.pitch,
                strip_z0, strip_z1, S3DD_RADIUS, c.ly - S3DD_RADIUS, xLeftEnd, xRightStart,
                c.off_ax, 1.f / dx);
        } else if (run_zy_pml) {
            aw_s3dd_inc_fwd_x_pml_strips<<<rs.blocks, nullptr, rs.comp_stream>>>(
                s3dd_ptr(rs.u), s3dd_ptr(rs.prev), s3dd_ptr(rs.psi[2]), s3dd_ptr(rs.zeta[2]),
                s3dd_ptr(rs.next), s3dd_ptr(rs.pn[2]), s3dd_ptr(rs.zn[2]),
                s3dd_ptr(rs.c), s3dd_ptr(rs.profiles), nullptr,
                rs.plane * shots, rs.plane, c.ny, c.pitch, S3DD_RADIUS,
                strip_z0, strip_z1, S3DD_RADIUS, c.ly - S3DD_RADIUS, xLeftEnd, xRightStart,
                c.off_ax, 1.f / dz, 1.f / dy, 1.f / dx);
        }
    }
}

double exchange_s3_halos_sync(
    std::vector<S3RankState>& ranks,
    int32_t shots,
    bool p2p_ok,
    void* host_stage) {
    int P = static_cast<int>(ranks.size());
    if (P <= 1) return 0.0;
    for (int r = 0; r < P; ++r) {
        ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
        ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "s3dd sync comp");
    }
    auto th0 = std::chrono::steady_clock::now();
    for (int r = 0; r + 1 < P; ++r) {
        S3RankState& lo = ranks[r];
        S3RankState& hi = ranks[r + 1];
        size_t slice_b = lo.halo_slice_bytes;
        size_t z_bytes = slice_b / 2;
        size_t lo_send_off = static_cast<size_t>(lo.rcfg.local_lz - 4) * z_bytes;
        size_t lo_recv_off = static_cast<size_t>(lo.rcfg.local_lz - 2) * z_bytes;
        size_t hi_send_off = 2 * z_bytes;
        size_t hi_recv_off = 0;
        size_t shot_bytes = static_cast<size_t>(lo.plane) * sizeof(float);
        size_t hi_shot_bytes = static_cast<size_t>(hi.plane) * sizeof(float);

        int nfields = (lo.rcfg.exchange_psiz || hi.rcfg.exchange_psiz) ? 2 : 1;
        std::array<std::pair<void*, void*>, 2> pairs = {
            std::make_pair(lo.next, hi.next),
            std::make_pair(lo.pn[0], hi.pn[0]),
        };
        if (p2p_ok) {
            {
                ascendwave::DeviceGuard guard(lo.rcfg.device);
                for (int k = 0; k < nfields; ++k) {
                    auto* lo_base = s3dd_ptr(pairs[k].first);
                    auto* hi_base = s3dd_ptr(pairs[k].second);
                    for (int32_t s = 0; s < shots; ++s) {
                        uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * shot_bytes;
                        uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi_shot_bytes;
                        ascendwave::check(aclrtMemcpyAsync(
                            hi_shot + hi_recv_off, slice_b,
                            lo_shot + lo_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, lo.comm_stream), "s3dd lo->hi");
                    }
                }
            }
            {
                ascendwave::DeviceGuard guard(hi.rcfg.device);
                for (int k = 0; k < nfields; ++k) {
                    auto* lo_base = s3dd_ptr(pairs[k].first);
                    auto* hi_base = s3dd_ptr(pairs[k].second);
                    for (int32_t s = 0; s < shots; ++s) {
                        uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * shot_bytes;
                        uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi_shot_bytes;
                        ascendwave::check(aclrtMemcpyAsync(
                            lo_shot + lo_recv_off, slice_b,
                            hi_shot + hi_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_DEVICE, hi.comm_stream), "s3dd hi->lo");
                    }
                }
            }
        } else {
            for (int k = 0; k < nfields; ++k) {
                auto* lo_base = s3dd_ptr(pairs[k].first);
                auto* hi_base = s3dd_ptr(pairs[k].second);
                for (int32_t s = 0; s < shots; ++s) {
                    uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * shot_bytes;
                    uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi_shot_bytes;
                    {
                        ascendwave::DeviceGuard guard(lo.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            host_stage, slice_b, lo_shot + lo_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_HOST), "s3dd d2h");
                    }
                    {
                        ascendwave::DeviceGuard guard(hi.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            hi_shot + hi_recv_off, slice_b, host_stage, slice_b,
                            ACL_MEMCPY_HOST_TO_DEVICE), "s3dd h2d");
                        ascendwave::check(aclrtMemcpy(
                            host_stage, slice_b, hi_shot + hi_send_off, slice_b,
                            ACL_MEMCPY_DEVICE_TO_HOST), "s3dd d2h2");
                    }
                    {
                        ascendwave::DeviceGuard guard(lo.rcfg.device);
                        ascendwave::check(aclrtMemcpy(
                            lo_shot + lo_recv_off, slice_b, host_stage, slice_b,
                            ACL_MEMCPY_HOST_TO_DEVICE), "s3dd h2d2");
                    }
                }
            }
        }
    }
    if (p2p_ok) {
        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "s3dd comm sync");
        }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
}

void enqueue_s3_halos_async(std::vector<S3RankState>& ranks, int32_t shots) {
    int P = static_cast<int>(ranks.size());
    for (int r = 0; r + 1 < P; ++r) {
        S3RankState& lo = ranks[r];
        S3RankState& hi = ranks[r + 1];
        size_t slice_b = lo.halo_slice_bytes;
        size_t z_bytes = slice_b / 2;
        size_t lo_send_off = static_cast<size_t>(lo.rcfg.local_lz - 4) * z_bytes;
        size_t lo_recv_off = static_cast<size_t>(lo.rcfg.local_lz - 2) * z_bytes;
        size_t hi_send_off = 2 * z_bytes;
        size_t hi_recv_off = 0;
        size_t shot_bytes = static_cast<size_t>(lo.plane) * sizeof(float);
        size_t hi_shot_bytes = static_cast<size_t>(hi.plane) * sizeof(float);
        auto* lo_base = s3dd_ptr(lo.next);
        auto* hi_base = s3dd_ptr(hi.next);
        {
            ascendwave::DeviceGuard guard(lo.rcfg.device);
            for (int32_t s = 0; s < shots; ++s) {
                uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * shot_bytes;
                uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi_shot_bytes;
                ascendwave::check(aclrtMemcpyAsync(
                    hi_shot + hi_recv_off, slice_b,
                    lo_shot + lo_send_off, slice_b,
                    ACL_MEMCPY_DEVICE_TO_DEVICE, lo.comm_stream), "s3dd ovl lo->hi");
            }
        }
        {
            ascendwave::DeviceGuard guard(hi.rcfg.device);
            for (int32_t s = 0; s < shots; ++s) {
                uint8_t* lo_shot = lo_base + static_cast<size_t>(s) * shot_bytes;
                uint8_t* hi_shot = hi_base + static_cast<size_t>(s) * hi_shot_bytes;
                ascendwave::check(aclrtMemcpyAsync(
                    lo_shot + lo_recv_off, slice_b,
                    hi_shot + hi_send_off, slice_b,
                    ACL_MEMCPY_DEVICE_TO_DEVICE, hi.comm_stream), "s3dd ovl hi->lo");
            }
        }
    }
}

} // namespace

extern "C" int aw_s3_dd_forward(
    const S3DDConfig* cfg,
    const S3DDRankCfg* rcfgs,
    const float* const* c_hosts,
    const float* const* prof_hosts,
    const int64_t* const* src_hosts,
    const int64_t* const* rec_hosts,
    const float* const* q_hosts,
    float* const* out_hosts,
    float* const* u_final_hosts,
    S3DDStats* stats) {
    auto t_init0 = std::chrono::steady_clock::now();
    try {
        if (!stats) throw std::runtime_error("stats pointer must be non-null");
        validate_s3_inputs(cfg, rcfgs);
        int P = cfg->world_size;

        ascendwave::initialize();
        ascendwave::DeviceGuard entry_guard(rcfgs[0].device);
        std::vector<S3RankState> ranks(P);
        ascendwave::dd::HostStageBuffer host_stage;

        bool p2p_ok = ascendwave::dd::enable_adjacent_p2p(P, rcfgs);
        size_t max_halo_bytes = 64;
        size_t total_dev_bytes = 0;

        for (int r = 0; r < P; ++r) {
            auto& rs = ranks[r];
            rs.rcfg = rcfgs[r];
            rs.device_bound = true;
            rs.use_cache = (cfg->use_cache != 0);
            rs.aiv_cores = ascendwave::dd::query_aiv_cores(rs.rcfg.device);

            int64_t activeZ = std::max<int64_t>(1, static_cast<int64_t>(rs.rcfg.local_lz) - 4);
            int64_t activeY = std::max<int64_t>(1, static_cast<int64_t>(rs.rcfg.ly) - 4);
            rs.blocks = ascendwave::dd::clamped_block_dim(
                rs.aiv_cores, static_cast<int64_t>(cfg->shots) * activeZ * activeY);
            rs.sparse = ascendwave::dd::clamped_block_dim(
                rs.aiv_cores, static_cast<int64_t>(cfg->shots));

            ascendwave::DeviceGuard guard(rs.rcfg.device);
            ascendwave::check(aclrtCreateStream(&rs.comp_stream), "s3dd comp_stream");
            ascendwave::check(aclrtCreateStream(&rs.comm_stream), "s3dd comm_stream");
            ascendwave::check(aclrtCreateEvent(&rs.comp_done), "s3dd comp_done");

            rs.plane = static_cast<int64_t>(rs.rcfg.local_nz) * rs.rcfg.ny * rs.rcfg.pitch;
            rs.state_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.plane) * sizeof(float);
            rs.halo_slice_bytes = static_cast<size_t>(2) *
                                  static_cast<size_t>(rs.rcfg.ny) *
                                  static_cast<size_t>(rs.rcfg.pitch) *
                                  sizeof(float);
            if (rs.halo_slice_bytes > max_halo_bytes) max_halo_bytes = rs.halo_slice_bytes;

            size_t c_bytes = 2 * static_cast<size_t>(rs.plane) * sizeof(float);
            size_t prof_bytes = static_cast<size_t>(rs.rcfg.profiles_len) * sizeof(float);
            size_t src_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * sizeof(int64_t);
            size_t rec_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.nr_local) * sizeof(int64_t);
            size_t q_bytes = static_cast<size_t>(cfg->shots) * static_cast<size_t>(rs.rcfg.ns_local) * static_cast<size_t>(cfg->nt) * sizeof(float);
            size_t out_bytes = static_cast<size_t>(cfg->shots) *
                               ((static_cast<size_t>(cfg->sample_steps) * static_cast<size_t>(rs.rcfg.nr_local) + 15) / 16 * 16) *
                               sizeof(float);

            rs.c = rs.alloc(c_bytes);
            rs.profiles = rs.alloc(prof_bytes);
            if (rs.rcfg.ns_local > 0) {
                rs.src = rs.alloc(src_bytes);
                rs.q = rs.alloc(q_bytes);
            }
            if (rs.rcfg.nr_local > 0) {
                rs.rec = rs.alloc(rec_bytes);
                rs.out = rs.alloc(out_bytes);
                launch_s3_zero_bytes(rs, rs.out, out_bytes);
            }
            // Allocate 15 contiguous state fields: u, prev, next, psi[0..2], pn[0..2], zeta[0..2], zn[0..2].
            void* slab = rs.alloc(15 * rs.state_bytes);
            launch_s3_zero_bytes(rs, slab, 15 * rs.state_bytes);
            uint8_t* base = s3dd_ptr(slab);
            rs.u = base;
            rs.prev = base + rs.state_bytes;
            rs.next = base + 2 * rs.state_bytes;
            for (int a = 0; a < 3; ++a) {
                rs.psi[a]  = base + (3 + 4 * a) * rs.state_bytes;
                rs.pn[a]   = base + (4 + 4 * a) * rs.state_bytes;
                rs.zeta[a] = base + (5 + 4 * a) * rs.state_bytes;
                rs.zn[a]   = base + (6 + 4 * a) * rs.state_bytes;
            }
            total_dev_bytes += rs.total_bytes;

            if (c_hosts && c_hosts[r]) {
                ascendwave::check(aclrtMemcpyAsync(rs.c, c_bytes, c_hosts[r], c_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "s3dd h2d c");
            } else {
                launch_s3_zero_bytes(rs, rs.c, c_bytes);
            }
            ascendwave::check(aclrtMemcpyAsync(rs.profiles, prof_bytes, prof_hosts[r], prof_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "s3dd h2d prof");
            if (rs.rcfg.ns_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.src, src_bytes, src_hosts[r], src_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "s3dd h2d src");
                ascendwave::check(aclrtMemcpyAsync(rs.q, q_bytes, q_hosts[r], q_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "s3dd h2d q");
            }
            if (rs.rcfg.nr_local > 0) {
                ascendwave::check(aclrtMemcpyAsync(rs.rec, rec_bytes, rec_hosts[r], rec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, rs.comp_stream), "s3dd h2d rec");
            }
        }

        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "s3dd init sync");
        }
        if (!p2p_ok && P > 1) {
            host_stage.allocate(ranks[0].rcfg.device, max_halo_bytes, "s3dd alloc host_stage");
        }

        auto t_comp0 = std::chrono::steady_clock::now();
        double halo_sec = 0.0;
        const bool do_overlap = supports_s3_overlap(ranks, cfg->overlap, p2p_ok);
        if (do_overlap) {
            partition_s3_overlap_sources(ranks, cfg->shots, src_hosts);
        }

        for (int32_t t = 0; t < cfg->nt; ++t) {
            if (!do_overlap) {
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    launch_s3_subrange(
                        rs, cfg->shots, rs.rcfg.fwd_lo_z, rs.rcfg.fwd_hi_z, true,
                        S3DD_RADIUS, rs.rcfg.local_lz - S3DD_RADIUS,
                        cfg->dz, cfg->dy, cfg->dx);
                    if (rs.rcfg.ns_local > 0) {
                        aw_s3dd_inc_inject<<<rs.sparse, nullptr, rs.comp_stream>>>(
                            s3dd_ptr(rs.next), s3dd_ptr(rs.c), s3dd_ptr(rs.q), s3dd_ptr(rs.src),
                            rs.plane, rs.plane, cfg->shots, cfg->nt, rs.rcfg.ns_local, t);
                    }
                    if (rs.rcfg.nr_local > 0 && (t % cfg->receiver_stride == 0)) {
                        int32_t ostr = static_cast<int32_t>((static_cast<int64_t>(cfg->sample_steps) * rs.rcfg.nr_local + 15) / 16 * 16);
                        int64_t rec_work = static_cast<int64_t>(cfg->shots) * ((rs.rcfg.nr_local + 15) / 16 + 1);
                        uint32_t rec_blocks = ascendwave::dd::clamped_block_dim(rs.blocks, rec_work);
                        aw_s3dd_inc_record<<<rec_blocks, nullptr, rs.comp_stream>>>(
                            s3dd_ptr(rs.u), s3dd_ptr(rs.rec), s3dd_ptr(rs.out),
                            rs.plane, cfg->shots, cfg->sample_steps, rs.rcfg.nr_local, ostr, t / cfg->receiver_stride);
                    }
                }
                if (P > 1) {
                    halo_sec += exchange_s3_halos_sync(ranks, cfg->shots, p2p_ok, host_stage.ptr);
                }
                for (int r = 0; r < P; ++r) ranks[r].rotate();
            } else {
                // Boundary-first dual-stream overlap:
                // 1) Z/Y-PML shell + boundary 2 interior Z-slices (+ boundary X-PML strips
                //    after Z/Y-PML so X-Y corner accumulation matches sync ordering) -> async P2P.
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    launch_s3_zy_pml(rs, cfg->shots, true, cfg->dz, cfg->dy, cfg->dx);
                    if (r > 0) {
                        launch_s3_subrange(rs, cfg->shots, 2, 4, false, 2, 4, cfg->dz, cfg->dy, cfg->dx);
                    }
                    if (r + 1 < P) {
                        launch_s3_subrange(
                            rs, cfg->shots,
                            rs.rcfg.local_lz - 4, rs.rcfg.local_lz - 2, false,
                            rs.rcfg.local_lz - 4, rs.rcfg.local_lz - 2,
                            cfg->dz, cfg->dy, cfg->dx);
                    }
                    if (rs.src_bnd != nullptr) {
                        aw_s3dd_inc_inject<<<rs.sparse, nullptr, rs.comp_stream>>>(
                            s3dd_ptr(rs.next), s3dd_ptr(rs.c), s3dd_ptr(rs.q), s3dd_ptr(rs.src_bnd),
                            rs.plane, rs.plane, cfg->shots, cfg->nt, rs.rcfg.ns_local, t);
                    }
                    ascendwave::check(aclrtRecordEvent(rs.comp_done, rs.comp_stream), "s3dd bnd ev");
                    ascendwave::check(aclrtStreamWaitEvent(rs.comm_stream, rs.comp_done), "s3dd bnd wait");
                }
                enqueue_s3_halos_async(ranks, cfg->shots);

                // 2) Simultaneously compute bulk interior + remaining X-PML on comp_stream
                for (int r = 0; r < P; ++r) {
                    auto& rs = ranks[r];
                    ascendwave::DeviceGuard guard(rs.rcfg.device);
                    int32_t strip_lo = (r > 0) ? 4 : S3DD_RADIUS;
                    int32_t strip_hi = (r + 1 < P) ? (rs.rcfg.local_lz - 4) : (rs.rcfg.local_lz - S3DD_RADIUS);
                    int32_t int_lo = std::max(rs.rcfg.fwd_lo_z, strip_lo);
                    int32_t int_hi = std::min(rs.rcfg.fwd_hi_z, strip_hi);
                    launch_s3_subrange(
                        rs, cfg->shots, int_lo, int_hi, false,
                        strip_lo, strip_hi,
                        cfg->dz, cfg->dy, cfg->dx);
                    if (rs.src_int != nullptr) {
                        aw_s3dd_inc_inject<<<rs.sparse, nullptr, rs.comp_stream>>>(
                            s3dd_ptr(rs.next), s3dd_ptr(rs.c), s3dd_ptr(rs.q), s3dd_ptr(rs.src_int),
                            rs.plane, rs.plane, cfg->shots, cfg->nt, rs.rcfg.ns_local, t);
                    }
                    if (rs.rcfg.nr_local > 0 && (t % cfg->receiver_stride == 0)) {
                        int32_t ostr = static_cast<int32_t>((static_cast<int64_t>(cfg->sample_steps) * rs.rcfg.nr_local + 15) / 16 * 16);
                        int64_t rec_work = static_cast<int64_t>(cfg->shots) * ((rs.rcfg.nr_local + 15) / 16 + 1);
                        uint32_t rec_blocks = ascendwave::dd::clamped_block_dim(rs.blocks, rec_work);
                        aw_s3dd_inc_record<<<rec_blocks, nullptr, rs.comp_stream>>>(
                            s3dd_ptr(rs.u), s3dd_ptr(rs.rec), s3dd_ptr(rs.out),
                            rs.plane, cfg->shots, cfg->sample_steps, rs.rcfg.nr_local, ostr, t / cfg->receiver_stride);
                    }
                }
                for (int r = 0; r < P; ++r) {
                    ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "s3dd ovl cs");
                    ascendwave::check(aclrtSynchronizeStream(ranks[r].comm_stream), "s3dd ovl cm");
                    ranks[r].rotate();
                }
            }
        }

        for (int r = 0; r < P; ++r) {
            ascendwave::DeviceGuard guard(ranks[r].rcfg.device);
            ascendwave::check(aclrtSynchronizeStream(ranks[r].comp_stream), "s3dd fin sync");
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
                                   ((static_cast<size_t>(cfg->sample_steps) * static_cast<size_t>(rs.rcfg.nr_local) + 15) / 16 * 16) *
                                   sizeof(float);
                ascendwave::check(aclrtMemcpy(out_hosts[r], out_bytes, rs.out, out_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "s3dd d2h out");
            }
            if (u_final_hosts && u_final_hosts[r]) {
                ascendwave::check(aclrtMemcpy(u_final_hosts[r], rs.state_bytes, rs.u, rs.state_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "s3dd d2h u");
            }
        }

        host_stage.release();
        for (int r = 0; r < P; ++r) ranks[r].cleanup();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[aw_s3_dd_forward] error: %s\n", e.what());
        return -1;
    } catch (...) {
        std::fprintf(stderr, "[aw_s3_dd_forward] unknown error\n");
        return -1;
    }
}
