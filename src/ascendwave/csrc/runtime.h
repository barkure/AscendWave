#pragma once

// Host-only CANN ownership shared by all physics kernels.
#include "acl/acl.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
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
    if (output && capacity) std::snprintf(output, capacity, "%s", message);
}

struct DevicePool {
    struct Entry { int device; size_t size; void* ptr; };
    std::mutex mu;
    std::vector<Entry> freeList;
    size_t cachedBytes = 0;
    static constexpr size_t MAX_CACHED_BYTES = size_t(8) << 30;
    static constexpr size_t MAX_CACHED_BLOCKS = 64;

    void* acquire(int device, size_t size) {
        {
            std::lock_guard<std::mutex> lock(mu);
            for (auto it = freeList.begin(); it != freeList.end(); ++it) {
                if (it->device == device && it->size == size) {
                    void* ptr = it->ptr;
                    cachedBytes -= it->size;
                    freeList.erase(it);
                    return ptr;
                }
            }
        }
        void* ptr = nullptr;
        aclError err = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
        if (err != ACL_SUCCESS) {
            trim(device);
            check(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        }
        return ptr;
    }

    void release(int device, void* ptr, size_t size) {
        if (!ptr) return;
        std::vector<void*> toFree;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (size <= MAX_CACHED_BYTES) {
                freeList.push_back({device, size, ptr});
                cachedBytes += size;
                while (freeList.size() > MAX_CACHED_BLOCKS || cachedBytes > MAX_CACHED_BYTES) {
                    auto front = freeList.front();
                    freeList.erase(freeList.begin());
                    cachedBytes -= front.size;
                    toFree.push_back(front.ptr);
                }
                ptr = nullptr;
            }
        }
        if (ptr) aclrtFree(ptr);
        for (void* p : toFree) aclrtFree(p);
    }

    void trim(int device) {
        std::vector<void*> toFree;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto it = freeList.begin();
            while (it != freeList.end()) {
                if (it->device == device) {
                    cachedBytes -= it->size;
                    toFree.push_back(it->ptr);
                    it = freeList.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (void* p : toFree) aclrtFree(p);
    }
};

inline DevicePool& devicePool() {
    static DevicePool pool;
    return pool;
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
    ~Resources() {
        if (stream) aclrtSynchronizeStream(stream);
        for (size_t i = 0; i < buffers.size(); ++i) devicePool().release(device, buffers[i], bufferSizes[i]);
        if (hostHistory) aclrtFreeHost(hostHistory);
        if (stream) aclrtDestroyStream(stream);
        // ACL may be shared with other clients: never finalize/reset it here.
    }

    // zero=false requires every consumed element to be written before its first read.
    void* alloc(size_t size, const void* host = nullptr, bool zero = true) {
        if (!size) return nullptr;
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

    void* allocate(size_t size, const void* host = nullptr) {
        return alloc(size, host);
    }

    void release(void*& pointer, size_t size) {
        if (!pointer) return;
        auto entry = std::find(buffers.begin(), buffers.end(), pointer);
        if (entry == buffers.end()) throw std::runtime_error("unowned device buffer");
        size_t idx = static_cast<size_t>(entry - buffers.begin());
        devicePool().release(device, pointer, bufferSizes[idx]);
        buffers.erase(entry);
        bufferSizes.erase(bufferSizes.begin() + idx);
        pointer = nullptr;
        bytes -= size;
    }
};
} // namespace ascendwave
