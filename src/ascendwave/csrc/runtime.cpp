// Shared CANN discovery entry points; only explicit calls initialize ACL.
#include "runtime.h"

extern "C" int aw_device_count(uint32_t* count, char* error, size_t cap) {
    try {
        if (!count) throw std::runtime_error("count output pointer is null");
        ascendwave::initialize();
        ascendwave::check(aclrtGetDeviceCount(count), "aclrtGetDeviceCount");
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, cap, e.what());
        return 1;
    }
}

extern "C" int aw_device_free_memory(
    int device,
    uint64_t* freeBytes,
    uint64_t* totalBytes,
    char* error,
    size_t cap) {
    try {
        ascendwave::initialize();
        ascendwave::DeviceGuard guard(device);
        size_t freeMem = 0, totalMem = 0;
        ascendwave::check(aclrtGetMemInfo(ACL_HBM_MEM, &freeMem, &totalMem), "aclrtGetMemInfo");
        size_t pooled = ascendwave::devicePool().cachedBytesFor(device);
        uint64_t avail = static_cast<uint64_t>(freeMem);
        uint64_t total = static_cast<uint64_t>(totalMem);
        uint64_t pooledU64 = static_cast<uint64_t>(pooled);
        avail = (pooledU64 >= total || avail > total - pooledU64) ? total : (avail + pooledU64);
        if (freeBytes) *freeBytes = avail;
        if (totalBytes) *totalBytes = total;
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, cap, e.what());
        return 1;
    }
}

extern "C" int aw_device_info(
    int device,
    int32_t* aivCores,
    int32_t* aicCores,
    uint64_t* ubBytes,
    char* socName,
    size_t socCap,
    char* error,
    size_t errCap) {
    try {
        ascendwave::DeviceInfo info = ascendwave::queryDeviceInfo(device);
        if (aivCores) *aivCores = info.aivCores;
        if (aicCores) *aicCores = info.aicCores;
        if (ubBytes) *ubBytes = info.ubBytes;
        if (socName && socCap) {
            std::snprintf(socName, socCap, "%s", info.socName);
        }
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, errCap, e.what());
        return 1;
    }
}
