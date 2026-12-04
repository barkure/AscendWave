// Shared CANN discovery entry point; only explicit calls initialize ACL.
#include "runtime.h"

extern "C" int aw_device_count(uint32_t* count, char* error, size_t cap) {
    try {
        ascendwave::initialize();
        ascendwave::check(aclrtGetDeviceCount(count), "aclrtGetDeviceCount");
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, cap, e.what());
        return 1;
    }
}

extern "C" int aw_device_free_memory(int device, uint64_t* freeBytes, uint64_t* totalBytes, char* error, size_t cap) {
    try {
        ascendwave::initialize();
        ascendwave::check(aclrtSetDevice(device), "aclrtSetDevice");
        size_t freeMem = 0, totalMem = 0;
        ascendwave::check(aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem), "aclrtGetMemInfo");
        size_t pooled = 0;
        {
            auto& pool = ascendwave::devicePool();
            std::lock_guard<std::mutex> lock(pool.mu);
            for (const auto& e : pool.freeList) {
                if (e.device == device) pooled += e.size;
            }
        }
        uint64_t avail = static_cast<uint64_t>(freeMem) + static_cast<uint64_t>(pooled);
        if (avail > static_cast<uint64_t>(totalMem)) avail = static_cast<uint64_t>(totalMem);
        if (freeBytes) *freeBytes = avail;
        if (totalBytes) *totalBytes = static_cast<uint64_t>(totalMem);
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, cap, e.what());
        return 1;
    }
}
