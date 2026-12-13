#pragma once

// Host-only CANN ownership shared by all physics kernels.
#include "acl/acl.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ascendwave {
inline void check(aclError code, const char* operation) {
    if (code == ACL_SUCCESS) return;
    const char* recent = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(operation) + " failed, ACL " +
        std::to_string(code) + (recent ? std::string(": ") + recent : ""));
}

inline void initialize() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        aclError code = aclInit(nullptr);
        if (code != ACL_ERROR_REPEAT_INITIALIZE) check(code, "aclInit");
    });
}

inline void writeError(char* output, size_t capacity, const char* message) {
    if (output && capacity) {
        std::snprintf(output, capacity, "%s", message ? message : "unknown error");
    }
}

// RAII guard binding the calling host thread to targetDevice and restoring any
// previously bound ACL device on scope exit without throwing.
class DeviceGuard {
public:
    explicit DeviceGuard(int targetDevice) {
        if (targetDevice < 0) {
            throw std::runtime_error("device index must be non-negative");
        }
        int32_t current = -1;
        if (aclrtGetDevice(&current) == ACL_SUCCESS) {
            hadPrior_ = true;
            priorDevice_ = static_cast<int>(current);
        }
        if (!hadPrior_ || priorDevice_ != targetDevice) {
            check(aclrtSetDevice(static_cast<int32_t>(targetDevice)), "aclrtSetDevice");
            switched_ = true;
        }
        active_ = true;
    }

    DeviceGuard(int targetDevice, std::nothrow_t) noexcept {
        if (targetDevice < 0) return;
        int32_t current = -1;
        if (aclrtGetDevice(&current) == ACL_SUCCESS) {
            hadPrior_ = true;
            priorDevice_ = static_cast<int>(current);
        }
        if (!hadPrior_ || priorDevice_ != targetDevice) {
            if (aclrtSetDevice(static_cast<int32_t>(targetDevice)) == ACL_SUCCESS) {
                switched_ = true;
                active_ = true;
            }
        } else {
            active_ = true;
        }
    }

    ~DeviceGuard() noexcept {
        if (switched_ && hadPrior_) {
            (void)aclrtSetDevice(static_cast<int32_t>(priorDevice_));
        }
    }

    bool ok() const noexcept { return active_; }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    DeviceGuard(DeviceGuard&&) = delete;
    DeviceGuard& operator=(DeviceGuard&&) = delete;

private:
    int priorDevice_ = -1;
    bool hadPrior_ = false;
    bool switched_ = false;
    bool active_ = false;
};

struct DeviceInfo {
    int device;
    int32_t aivCores;
    int32_t aicCores;
    uint64_t ubBytes;
    char socName[128];
};

inline bool parsePositiveEnvU64(const char* name, uint64_t maxValue, uint64_t& valueOut) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return false;
    const char* p = raw;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p < '0' || *p > '9') {
        throw std::runtime_error(std::string(name) + " must be a positive integer");
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(p, &end, 10);
    while (end && (*end == ' ' || *end == '\t')) ++end;
    if (errno == ERANGE || !end || *end != '\0' || parsed == 0 ||
        static_cast<uint64_t>(parsed) > maxValue) {
        throw std::runtime_error(std::string(name) + " must be a positive integer within range");
    }
    valueOut = static_cast<uint64_t>(parsed);
    return true;
}

inline DeviceInfo queryDeviceInfo(int device) {
    if (device < 0) {
        throw std::runtime_error("device index must be non-negative");
    }
    static std::mutex cacheMu;
    static std::unordered_map<int, DeviceInfo> cache;

    DeviceInfo info{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(cacheMu);
        auto it = cache.find(device);
        if (it != cache.end()) {
            info = it->second;
            found = true;
        }
    }

    if (!found) {
        initialize();
        DeviceGuard guard(device);
        info.device = device;
        const char* soc = aclrtGetSocName();
        std::snprintf(info.socName, sizeof(info.socName), "%s",
            (soc && soc[0] != '\0') ? soc : "unknown");

        int64_t vecCores = 0;
        int64_t cubeCores = 0;
        int64_t aiCores = 0;
        if (aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vecCores) != ACL_SUCCESS ||
            vecCores <= 0) {
            vecCores = 0;
        }
#if defined(ACL_DEV_ATTR_CUBE_CORE_NUM) || !defined(AW_DISABLE_ACL_CUBE_ATTR)
        if (aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cubeCores) != ACL_SUCCESS ||
            cubeCores <= 0) {
            cubeCores = 0;
        }
#endif
#if defined(ACL_DEV_ATTR_AICORE_CORE_NUM) || !defined(AW_DISABLE_ACL_AICORE_ATTR)
        if (aclrtGetDeviceInfo(device, ACL_DEV_ATTR_AICORE_CORE_NUM, &aiCores) != ACL_SUCCESS ||
            aiCores <= 0) {
            aiCores = 0;
        }
#endif
        int64_t resolvedAic = (cubeCores > 0) ? cubeCores : aiCores;
        int64_t resolvedAiv = vecCores;
        if (resolvedAiv <= 0) {
            resolvedAiv = (resolvedAic > 0) ? (2 * resolvedAic) : 48;
        }
        if (resolvedAic <= 0) {
            resolvedAic = (resolvedAiv >= 2) ? (resolvedAiv / 2) : resolvedAiv;
        }
        constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
        info.aivCores = static_cast<int32_t>(std::min(resolvedAiv, kMaxI32));
        info.aicCores = static_cast<int32_t>(std::min(resolvedAic, kMaxI32));

        int64_t ubAttr = 0;
#if defined(ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE) || defined(AW_HAS_ACL_UBUF_ATTR)
        if (aclrtGetDeviceInfo(device, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &ubAttr) != ACL_SUCCESS ||
            ubAttr <= 0) {
            ubAttr = 0;
        }
#endif
        if (ubAttr > 0) {
            info.ubBytes = static_cast<uint64_t>(ubAttr);
        } else if (std::strstr(info.socName, "950") != nullptr) {
            // DAV_3510 (Ascend 950PR / 950DT) typical per-AIV UB fallback when attribute is unavailable.
            info.ubBytes = uint64_t(248) * 1024;
        } else {
            // DAV_2201 (Ascend 910B / 910_93) per-AIV UB fallback.
            info.ubBytes = uint64_t(192) * 1024;
        }

        std::lock_guard<std::mutex> lock(cacheMu);
        auto inserted = cache.emplace(device, info);
        info = inserted.first->second;
    }

    uint64_t overrideVal = 0;
    if (parsePositiveEnvU64(
            "ASCENDWAVE_NUM_AIV",
            static_cast<uint64_t>(std::numeric_limits<int32_t>::max()),
            overrideVal)) {
        info.aivCores = static_cast<int32_t>(overrideVal);
    }
    if (parsePositiveEnvU64(
            "ASCENDWAVE_UB_BYTES",
            std::numeric_limits<uint64_t>::max(),
            overrideVal)) {
        info.ubBytes = overrideVal;
    }
    return info;
}

// RAII guard draining an ACL stream on unwind if still armed.
struct StreamSyncGuard {
    aclrtStream stream = nullptr;
    bool armed = false;

    ~StreamSyncGuard() noexcept {
        if (armed && stream) {
            (void)aclrtSynchronizeStream(stream);
        }
    }
};

// Per-device free-block cache safe for concurrent multi-card host threads.
// Uses per-device bucket mutexes so distinct devices never contend on pool locks.
// Never holds any bucket mutex across ACL runtime calls; every malloc/free runs under DeviceGuard.
struct DevicePool {
    struct Entry {
        int device;
        size_t size;
        void* ptr;
    };
    struct Bucket {
        std::mutex mu;
        std::vector<Entry> freeList;
        size_t cachedBytes = 0;
        size_t maxCachedBytes = 0;
        bool maxBytesInitialized = false;
    };

    static constexpr int FAST_BUCKETS = 64;
    static constexpr size_t DEFAULT_MAX_CACHED_BYTES = size_t(24) << 30;
    static constexpr size_t DEFAULT_HEADROOM_BYTES = size_t(6) << 30;
    static constexpr size_t MAX_CACHED_BLOCKS = 256;

    std::array<Bucket, FAST_BUCKETS> fastBuckets;
    std::mutex overflowMu;
    std::unordered_map<int, std::shared_ptr<Bucket>> overflowBuckets;

    Bucket& bucketFor(int device) {
        if (device >= 0 && device < FAST_BUCKETS) {
            return fastBuckets[static_cast<size_t>(device)];
        }
        std::lock_guard<std::mutex> lock(overflowMu);
        auto& slot = overflowBuckets[device];
        if (!slot) {
            slot = std::make_shared<Bucket>();
        }
        return *slot;
    }

    Bucket* findBucket(int device) noexcept {
        if (device < 0) return nullptr;
        if (device < FAST_BUCKETS) {
            return &fastBuckets[static_cast<size_t>(device)];
        }
        try {
            std::lock_guard<std::mutex> lock(overflowMu);
            auto it = overflowBuckets.find(device);
            return (it != overflowBuckets.end()) ? it->second.get() : nullptr;
        } catch (...) {
            return nullptr;
        }
    }

    static bool parsePoolMaxBytesEnv(size_t& out) noexcept {
        const char* raw = std::getenv("ASCENDWAVE_POOL_MAX_GB");
        if (!raw || raw[0] == '\0') return false;
        const char* p = raw;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p < '0' || *p > '9') return false;
        errno = 0;
        char* end = nullptr;
        unsigned long long parsed = std::strtoull(p, &end, 10);
        while (end && (*end == ' ' || *end == '\t')) ++end;
        if (errno == ERANGE || !end || *end != '\0') return false;
        constexpr unsigned long long kMaxGb =
            static_cast<unsigned long long>(std::numeric_limits<size_t>::max() >> 30);
        if (parsed > kMaxGb) parsed = kMaxGb;
        out = static_cast<size_t>(parsed) << 30;
        return true;
    }

    size_t resolveMaxCachedBytes(int device, Bucket& bucket) noexcept {
        size_t envBytes = 0;
        if (parsePoolMaxBytesEnv(envBytes)) {
            return envBytes;
        }
        {
            std::lock_guard<std::mutex> lock(bucket.mu);
            if (bucket.maxBytesInitialized) {
                return bucket.maxCachedBytes;
            }
        }
        size_t computed = DEFAULT_MAX_CACHED_BYTES;
        DeviceGuard guard(device, std::nothrow);
        if (guard.ok()) {
            size_t freeMem = 0, totalMem = 0;
            if (aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem) == ACL_SUCCESS &&
                totalMem > 0) {
                size_t headroom = std::min(totalMem / 8, DEFAULT_HEADROOM_BYTES);
                computed = (totalMem > headroom) ? (totalMem - headroom) : totalMem;
            }
        }
        std::lock_guard<std::mutex> lock(bucket.mu);
        if (!bucket.maxBytesInitialized) {
            bucket.maxCachedBytes = computed;
            bucket.maxBytesInitialized = true;
        }
        return bucket.maxCachedBytes;
    }

    static void freeEntries(const std::vector<Entry>& entries) noexcept {
        for (const auto& entry : entries) {
            if (!entry.ptr) continue;
            DeviceGuard guard(entry.device, std::nothrow);
            if (guard.ok()) {
                (void)aclrtFree(entry.ptr);
            }
        }
    }

    void* acquire(int device, size_t size) {
        if (device < 0) {
            throw std::runtime_error("device index must be non-negative");
        }
        if (size == 0) {
            return nullptr;
        }
        {
            Bucket& bucket = bucketFor(device);
            std::lock_guard<std::mutex> lock(bucket.mu);
            auto& list = bucket.freeList;
            for (size_t i = list.size(); i-- > 0;) {
                if (list[i].size == size) {
                    void* ptr = list[i].ptr;
                    bucket.cachedBytes -= list[i].size;
                    list.erase(list.begin() + static_cast<std::ptrdiff_t>(i));
                    return ptr;
                }
            }
        }
        DeviceGuard guard(device);
        void* ptr = nullptr;
        aclError err = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
        if (err != ACL_SUCCESS) {
            trim(device);
            err = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
            check(err, "aclrtMalloc");
        }
        return ptr;
    }

    void release(int device, void* ptr, size_t size) noexcept {
        if (!ptr || device < 0) return;
        std::vector<Entry> toFree;
        try {
            Bucket& bucket = bucketFor(device);
            const size_t maxBytes = resolveMaxCachedBytes(device, bucket);
            if (maxBytes > 0 && size <= maxBytes) {
                std::lock_guard<std::mutex> lock(bucket.mu);
                bucket.freeList.push_back({device, size, ptr});
                bucket.cachedBytes += size;
                ptr = nullptr; // Ownership transferred before eviction loop.
                while (bucket.freeList.size() > MAX_CACHED_BLOCKS ||
                       bucket.cachedBytes > maxBytes) {
                    Entry front = bucket.freeList.front();
                    toFree.push_back(front);
                    bucket.cachedBytes -= front.size;
                    bucket.freeList.erase(bucket.freeList.begin());
                }
            }
        } catch (...) {
            // Fall through and release any uncached/evicted entries without holding bucket.mu.
        }
        if (ptr) {
            DeviceGuard guard(device, std::nothrow);
            if (guard.ok()) {
                (void)aclrtFree(ptr);
            }
        }
        freeEntries(toFree);
    }

    void trim(int device) noexcept {
        if (device < 0) return;
        std::vector<Entry> toFree;
        if (Bucket* bucket = findBucket(device)) {
            std::lock_guard<std::mutex> lock(bucket->mu);
            toFree.swap(bucket->freeList);
            bucket->cachedBytes = 0;
        }
        freeEntries(toFree);
    }

    size_t cachedBytesFor(int device) {
        if (device < 0) return 0;
        if (Bucket* bucket = findBucket(device)) {
            std::lock_guard<std::mutex> lock(bucket->mu);
            return bucket->cachedBytes;
        }
        return 0;
    }
};

inline DevicePool& devicePool() {
    static DevicePool pool;
    return pool;
}

inline void* mallocWithTrim(int device, size_t bytes, const char* op) {
    DeviceGuard guard(device);
    void* ptr = nullptr;
    aclError err = aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        devicePool().trim(device);
        err = aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    check(err, op);
    return ptr;
}

struct Resources {
    int device = 0;
    aclrtStream stream = nullptr;
    std::vector<void*> buffers;
    std::vector<size_t> bufferSizes;
    void* hostHistory = nullptr;
    uint64_t bytes = 0, peak = 0;

    Resources() = default;
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;
    ~Resources() noexcept {
        DeviceGuard guard(device, std::nothrow);
        if (guard.ok() && stream) {
            (void)aclrtSynchronizeStream(stream);
        }
        for (size_t i = 0; i < buffers.size(); ++i) {
            devicePool().release(device, buffers[i], bufferSizes[i]);
        }
        if (guard.ok() && hostHistory) {
            (void)aclrtFreeHost(hostHistory);
        }
        if (guard.ok() && stream) {
            (void)aclrtDestroyStream(stream);
        }
        // ACL may be shared with other clients: never finalize/reset it here.
    }

    // zero=false requires every consumed element to be written before its first read.
    void* alloc(size_t size, const void* host = nullptr, bool zero = true) {
        if (!size) return nullptr;
        DeviceGuard guard(device);
        void* pointer = devicePool().acquire(device, size);
        try {
            buffers.push_back(pointer);
            bufferSizes.push_back(size);
        } catch (...) {
            if (buffers.size() > bufferSizes.size()) buffers.pop_back();
            devicePool().release(device, pointer, size);
            throw;
        }
        bytes += size;
        peak = std::max(peak, bytes);
        if (host) {
            check(aclrtMemcpy(pointer, size, host, size, ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
        } else if (zero) {
            if (stream) {
                check(aclrtMemsetAsync(pointer, size, 0, size, stream), "aclrtMemsetAsync");
            } else {
                check(aclrtMemset(pointer, size, 0, size), "aclrtMemset");
            }
        }
        return pointer;
    }

    void release(void*& pointer, size_t size) {
        if (!pointer) return;
        auto entry = std::find(buffers.begin(), buffers.end(), pointer);
        if (entry == buffers.end()) throw std::runtime_error("unowned device buffer");
        size_t idx = static_cast<size_t>(entry - buffers.begin());
        size_t ownedSize = bufferSizes[idx];
        DeviceGuard guard(device);
        devicePool().release(device, pointer, ownedSize);
        buffers.erase(entry);
        bufferSizes.erase(bufferSizes.begin() + static_cast<std::ptrdiff_t>(idx));
        pointer = nullptr;
        bytes -= ownedSize;
        (void)size;
    }
};
} // namespace ascendwave
