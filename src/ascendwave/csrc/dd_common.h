#pragma once

// Shared host utilities for native multi-NPU 3D Z-slab domain decomposition.
#include "runtime.h"

#include <acl/acl.h>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ascendwave {
namespace dd {

// Query runtime AIV core count via shared cross-generation device discovery.
inline uint32_t query_aiv_cores(int32_t device) {
    int32_t cores = ascendwave::queryDeviceInfo(static_cast<int>(device)).aivCores;
    if (cores < 1) {
        throw std::runtime_error(
            "no vector cores available on device " + std::to_string(device));
    }
    return static_cast<uint32_t>(cores);
}

// Clamp launch block dimension to active work items while keeping at least 1 block.
inline uint32_t clamped_block_dim(uint32_t aiv_cores, int64_t work_items) noexcept {
    if (aiv_cores <= 1 || work_items <= 1) return 1u;
    if (work_items < static_cast<int64_t>(aiv_cores)) {
        return static_cast<uint32_t>(work_items);
    }
    return aiv_cores;
}

// RAII owner for pinned host staging memory used when adjacent P2P is unavailable.
struct HostStageBuffer {
    int32_t device = -1;
    void* ptr = nullptr;

    void allocate(int32_t dev, size_t bytes, const char* op) {
        release();
        if (bytes == 0) bytes = 64;
        ascendwave::DeviceGuard guard(static_cast<int>(dev));
        ascendwave::check(aclrtMallocHost(&ptr, bytes), op);
        device = dev;
    }

    void release() noexcept {
        if (ptr) {
            ascendwave::DeviceGuard guard(static_cast<int>(device), std::nothrow);
            if (guard.ok()) {
                (void)aclrtFreeHost(ptr);
            }
            ptr = nullptr;
        }
        device = -1;
    }

    ~HostStageBuffer() noexcept { release(); }

    HostStageBuffer() = default;
    HostStageBuffer(const HostStageBuffer&) = delete;
    HostStageBuffer& operator=(const HostStageBuffer&) = delete;
};

// Persistent per-device HBM slab cache for multi-NPU Z-slab buffers.
// Distinct from ascendwave::DevicePool (which caps cached blocks at
// MAX_CACHED_BLOCKS = 256 and total bytes at dynamic HBM headroom or
// DEFAULT_MAX_CACHED_BYTES = 24 GiB); cleared explicitly via
// aw_e3_dd_clear_cache(). Never holds mu_ across ACL runtime calls.
class HbmSlabCache {
public:
    void* acquire(int32_t device, size_t bytes) {
        if (device < 0) {
            throw std::runtime_error("device index must be non-negative");
        }
        if (bytes == 0) bytes = 64;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = pools_.find(device);
            if (it != pools_.end()) {
                for (auto& e : it->second) {
                    if (!e.in_use && e.bytes == bytes) {
                        e.in_use = true;
                        return e.ptr;
                    }
                }
            }
        }
        void* p = nullptr;
        {
            ascendwave::DeviceGuard guard(static_cast<int>(device));
            aclError err = aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
            if (err != ACL_SUCCESS) {
                trim_unused(device);
                ascendwave::devicePool().trim(static_cast<int>(device));
                ascendwave::check(
                    aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST),
                    "hbm_cache malloc");
            }
        }
        try {
            std::lock_guard<std::mutex> lock(mu_);
            pools_[device].push_back({p, bytes, true});
        } catch (...) {
            ascendwave::DeviceGuard guard(static_cast<int>(device), std::nothrow);
            if (guard.ok()) {
                (void)aclrtFree(p);
            }
            throw;
        }
        return p;
    }

    void release(int32_t device, void* ptr) noexcept {
        if (!ptr) return;
        std::lock_guard<std::mutex> lock(mu_);
        auto it = pools_.find(device);
        if (it == pools_.end()) return;
        for (auto& e : it->second) {
            if (e.ptr == ptr) {
                e.in_use = false;
                return;
            }
        }
    }

    void trim_unused(int32_t device) noexcept {
        std::vector<void*> to_free;
        try {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = pools_.find(device);
            if (it != pools_.end()) {
                std::vector<Entry> keep;
                keep.reserve(it->second.size());
                for (const auto& e : it->second) {
                    if (e.in_use) {
                        keep.push_back(e);
                    } else if (e.ptr) {
                        to_free.push_back(e.ptr);
                    }
                }
                if (keep.empty()) {
                    pools_.erase(it);
                } else {
                    it->second.swap(keep);
                }
            }
        } catch (...) {
            // Leave pool untouched if temporary storage allocation fails.
            return;
        }
        if (to_free.empty()) return;
        ascendwave::DeviceGuard guard(static_cast<int>(device), std::nothrow);
        if (!guard.ok()) return;
        for (void* ptr : to_free) {
            (void)aclrtFree(ptr);
        }
    }

    void clear_all() noexcept {
        std::vector<std::pair<int32_t, std::vector<void*>>> to_free;
        try {
            std::lock_guard<std::mutex> lock(mu_);
            for (auto it = pools_.begin(); it != pools_.end(); ) {
                std::vector<void*> dev_ptrs;
                std::vector<Entry> keep;
                for (const auto& e : it->second) {
                    if (e.in_use) {
                        keep.push_back(e);
                    } else if (e.ptr) {
                        dev_ptrs.push_back(e.ptr);
                    }
                }
                if (!dev_ptrs.empty()) {
                    to_free.emplace_back(it->first, std::move(dev_ptrs));
                }
                if (keep.empty()) {
                    it = pools_.erase(it);
                } else {
                    it->second.swap(keep);
                    ++it;
                }
            }
        } catch (...) {
            // Free any entries already detached from pools_ below.
        }
        for (const auto& item : to_free) {
            ascendwave::DeviceGuard guard(static_cast<int>(item.first), std::nothrow);
            if (!guard.ok()) continue;
            for (void* ptr : item.second) {
                (void)aclrtFree(ptr);
            }
        }
    }

private:
    struct Entry {
        void* ptr;
        size_t bytes;
        bool in_use;
    };

    std::mutex mu_;
    std::unordered_map<int32_t, std::vector<Entry>> pools_;
};

inline HbmSlabCache& global_hbm_cache() {
    static HbmSlabCache cache;
    return cache;
}

inline uint64_t peer_pair_key(int32_t src_dev, int32_t dst_dev) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(src_dev)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(dst_dev));
}

inline bool contains_ascii_icase(const std::string& haystack, const char* needle) noexcept {
    if (!needle || needle[0] == '\0') return false;
    size_t nlen = std::strlen(needle);
    if (haystack.size() < nlen) return false;
    for (size_t i = 0; i + nlen <= haystack.size(); ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            unsigned char hc = static_cast<unsigned char>(haystack[i + j]);
            unsigned char nc = static_cast<unsigned char>(needle[j]);
            if (std::tolower(hc) != std::tolower(nc)) break;
        }
        if (j == nlen) return true;
    }
    return false;
}

inline bool is_peer_already_enabled_error(aclError err, const std::string& recent) noexcept {
#ifdef ACL_ERROR_RT_PEER_ACCESS_ALREADY_ENABLED
    if (err == ACL_ERROR_RT_PEER_ACCESS_ALREADY_ENABLED) return true;
#endif
#ifdef ACL_ERROR_RT_REPEATED_INIT
    if (err == ACL_ERROR_RT_REPEATED_INIT) return true;
#endif
    (void)err;
    return contains_ascii_icase(recent, "already enable") ||
           contains_ascii_icase(recent, "already_enable") ||
           contains_ascii_icase(recent, "repeated");
}

inline void log_p2p_fallback_once(int32_t dev_a, int32_t dev_b, const char* detail) noexcept {
    try {
        static std::mutex log_mu;
        static std::unordered_set<uint64_t> logged;
        uint64_t key = peer_pair_key(dev_a, dev_b);
        {
            std::lock_guard<std::mutex> lock(log_mu);
            if (!logged.insert(key).second) return;
        }
        std::fprintf(
            stderr,
            "[ascendwave_dd] P2P peer access unsupported or failed between adjacent devices "
            "%d and %d (%s); falling back to synchronous host-staged halo exchange\n",
            dev_a,
            dev_b,
            detail ? detail : "unavailable");
    } catch (...) {
        // Best-effort diagnostic only.
    }
}

inline bool enable_peer_direction(int32_t src_dev, int32_t dst_dev) {
    static std::mutex peer_mu;
    static std::unordered_set<uint64_t> enabled_pairs;
    uint64_t key = peer_pair_key(src_dev, dst_dev);
    {
        std::lock_guard<std::mutex> lock(peer_mu);
        if (enabled_pairs.find(key) != enabled_pairs.end()) {
            return true;
        }
    }
    aclError err = ACL_SUCCESS;
    std::string recent;
    {
        ascendwave::DeviceGuard guard(static_cast<int>(src_dev));
        err = aclrtDeviceEnablePeerAccess(dst_dev, 0);
        if (err != ACL_SUCCESS) {
            const char* msg = aclGetRecentErrMsg();
            if (msg && msg[0] != '\0') recent = msg;
        }
    }
    if (err == ACL_SUCCESS || is_peer_already_enabled_error(err, recent)) {
        std::lock_guard<std::mutex> lock(peer_mu);
        enabled_pairs.insert(key);
        return true;
    }
    char detail[512];
    std::snprintf(
        detail,
        sizeof(detail),
        "aclrtDeviceEnablePeerAccess(%d -> %d) failed with ACL %d%s%s",
        src_dev,
        dst_dev,
        static_cast<int>(err),
        recent.empty() ? "" : ": ",
        recent.c_str());
    log_p2p_fallback_once(src_dev, dst_dev, detail);
    return false;
}

// Verify and enable bidirectional P2P access along the 1D Z-slab chain r <-> r+1.
// Returns true for P > 1 when every adjacent rank pair shares a device or has
// bidirectional P2P enabled; otherwise logs an actionable diagnostic once per
// failing pair and returns false so callers fall back to host-staged exchange.
template <typename RankCfg>
inline bool enable_adjacent_p2p(int P, const RankCfg* rcfgs) {
    if (P <= 1) return false;
    for (int r = 0; r + 1 < P; ++r) {
        int32_t dev_lo = rcfgs[r].device;
        int32_t dev_hi = rcfgs[r + 1].device;
        if (dev_lo == dev_hi) continue;
        int32_t can01 = 0;
        int32_t can10 = 0;
        aclError e01 = ACL_SUCCESS;
        aclError e10 = ACL_SUCCESS;
        {
            ascendwave::DeviceGuard guard(static_cast<int>(dev_lo));
            e01 = aclrtDeviceCanAccessPeer(&can01, dev_lo, dev_hi);
        }
        {
            ascendwave::DeviceGuard guard(static_cast<int>(dev_hi));
            e10 = aclrtDeviceCanAccessPeer(&can10, dev_hi, dev_lo);
        }
        if (e01 != ACL_SUCCESS || e10 != ACL_SUCCESS || !can01 || !can10) {
            char detail[256];
            std::snprintf(
                detail,
                sizeof(detail),
                "aclrtDeviceCanAccessPeer(%d->%d)=%d [ACL %d], (%d->%d)=%d [ACL %d]",
                dev_lo,
                dev_hi,
                can01,
                static_cast<int>(e01),
                dev_hi,
                dev_lo,
                can10,
                static_cast<int>(e10));
            log_p2p_fallback_once(dev_lo, dev_hi, detail);
            return false;
        }
    }
    for (int r = 0; r + 1 < P; ++r) {
        int32_t dev_lo = rcfgs[r].device;
        int32_t dev_hi = rcfgs[r + 1].device;
        if (dev_lo == dev_hi) continue;
        if (!enable_peer_direction(dev_lo, dev_hi) ||
            !enable_peer_direction(dev_hi, dev_lo)) {
            return false;
        }
    }
    return true;
}

} // namespace dd
} // namespace ascendwave
