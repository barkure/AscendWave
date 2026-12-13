// Unconditional CANN HCCL C ABI bridge shared across Atlas A2, A3, and A5 NPUs.
#include "hccl_comm.h"
#include "runtime.h"

#include "hccl/hccl.h"
#include "hccl/hccl_types.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
struct AwHcclHandle {
    HcclComm comm = nullptr;
    aclrtStream stream = nullptr;
    int device = 0;
    std::mutex opMu;
};

// Restores the calling thread's previously bound ACL device even when the scope
// switches across multiple devices before exiting.
class RestoreDeviceGuard {
public:
    RestoreDeviceGuard() noexcept {
        int32_t current = -1;
        if (aclrtGetDevice(&current) == ACL_SUCCESS) {
            hadPrior_ = true;
            priorDevice_ = current;
        }
    }

    ~RestoreDeviceGuard() noexcept {
        if (hadPrior_) {
            (void)aclrtSetDevice(priorDevice_);
        }
    }

    RestoreDeviceGuard(const RestoreDeviceGuard&) = delete;
    RestoreDeviceGuard& operator=(const RestoreDeviceGuard&) = delete;

private:
    int32_t priorDevice_ = -1;
    bool hadPrior_ = false;
};

void checkHccl(HcclResult code, const char* operation) {
    if (code == HCCL_SUCCESS) return;
    throw std::runtime_error(
        std::string(operation) + " failed, HCCL " + std::to_string(static_cast<int>(code)));
}

void destroyRawBestEffort(HcclComm raw, aclrtStream stream, int device) noexcept {
    ascendwave::DeviceGuard guard(device, std::nothrow);
    if (!guard.ok()) return;
    if (stream) {
        (void)aclrtSynchronizeStream(stream);
        (void)aclrtDestroyStream(stream);
    }
    if (raw) {
        (void)HcclCommDestroy(raw);
    }
}

AwHcclHandle* createHandle(HcclComm raw, int device) {
    ascendwave::DeviceGuard guard(device);
    aclrtStream stream = nullptr;
    ascendwave::check(aclrtCreateStream(&stream), "aclrtCreateStream");
    try {
        auto* handle = new AwHcclHandle();
        handle->comm = raw;
        handle->stream = stream;
        handle->device = device;
        return handle;
    } catch (...) {
        (void)aclrtDestroyStream(stream);
        throw;
    }
}

AwHcclHandle* validateHandle(void* comm, int device) {
    if (!comm) throw std::runtime_error("HCCL communicator handle is null");
    if (device < 0) throw std::runtime_error("device index must be non-negative");
    auto* handle = static_cast<AwHcclHandle*>(comm);
    if (!handle->comm) throw std::runtime_error("HCCL communicator is closed");
    if (device != handle->device) {
        throw std::runtime_error(
            "device index " + std::to_string(device) +
            " does not match HCCL communicator device " + std::to_string(handle->device));
    }
    return handle;
}
} // namespace

extern "C" size_t aw_hccl_root_info_size(void) {
    return sizeof(HcclRootInfo);
}

extern "C" int aw_hccl_get_root_info(void* rootInfo, size_t cap, char* error, size_t errCap) {
    try {
        if (!rootInfo) throw std::runtime_error("rootInfo buffer is null");
        if (cap < sizeof(HcclRootInfo)) {
            throw std::runtime_error("rootInfo buffer capacity is smaller than HcclRootInfo");
        }
        ascendwave::initialize();
        int32_t currentDevice = -1;
        int targetDevice = (aclrtGetDevice(&currentDevice) == ACL_SUCCESS)
            ? static_cast<int>(currentDevice)
            : 0;
        ascendwave::DeviceGuard guard(targetDevice);
        HcclRootInfo info{};
        checkHccl(HcclGetRootInfo(&info), "HcclGetRootInfo");
        std::memcpy(rootInfo, &info, sizeof(info));
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, errCap, e.what());
        return 1;
    }
}

extern "C" int aw_hccl_comm_init_root(
    int device,
    int nRanks,
    int rank,
    const void* rootInfo,
    size_t rootInfoSize,
    void** commOut,
    char* error,
    size_t errCap) {
    try {
        if (!commOut) throw std::runtime_error("commOut pointer is null");
        *commOut = nullptr;
        if (device < 0) throw std::runtime_error("device index must be non-negative");
        if (nRanks < 1) throw std::runtime_error("nRanks must be at least 1");
        if (rank < 0 || rank >= nRanks) throw std::runtime_error("rank out of range");
        if (!rootInfo) throw std::runtime_error("rootInfo buffer is null");
        if (rootInfoSize != sizeof(HcclRootInfo)) {
            throw std::runtime_error("rootInfoSize does not match sizeof(HcclRootInfo)");
        }
        ascendwave::initialize();
        ascendwave::DeviceGuard guard(device);
        // Copy into a local object so both const and non-const hccl.h declarations compile.
        HcclRootInfo info{};
        std::memcpy(&info, rootInfo, sizeof(info));
        HcclComm raw = nullptr;
        checkHccl(
            HcclCommInitRootInfo(
                static_cast<uint32_t>(nRanks), &info, static_cast<uint32_t>(rank), &raw),
            "HcclCommInitRootInfo");
        if (!raw) {
            throw std::runtime_error("HcclCommInitRootInfo returned null communicator");
        }
        try {
            *commOut = createHandle(raw, device);
        } catch (...) {
            destroyRawBestEffort(raw, nullptr, device);
            throw;
        }
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, errCap, e.what());
        return 1;
    }
}

extern "C" int aw_hccl_comm_init_all(
    const int* devices,
    int nRanks,
    void** commsOut,
    char* error,
    size_t errCap) {
    try {
        if (!commsOut) throw std::runtime_error("commsOut pointer is null");
        if (nRanks < 1) throw std::runtime_error("nRanks must be at least 1");
        const auto count = static_cast<size_t>(nRanks);
        for (size_t i = 0; i < count; ++i) {
            commsOut[i] = nullptr;
        }
        if (!devices) throw std::runtime_error("devices pointer is null");

        std::vector<int32_t> devIds(count);
        std::unordered_set<int32_t> seen;
        seen.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (devices[i] < 0) {
                throw std::runtime_error("device index must be non-negative");
            }
            auto dev = static_cast<int32_t>(devices[i]);
            if (!seen.insert(dev).second) {
                throw std::runtime_error("devices must not contain duplicate device ids");
            }
            devIds[i] = dev;
        }

        ascendwave::initialize();
        // Serialize single-process HcclCommInitAll calls and bind each target device's
        // implicit default context before batch communicator creation (official CANN API
        // for single-node, single-process multi-device initialization).
        static std::mutex initAllMu;
        std::lock_guard<std::mutex> initLock(initAllMu);
        RestoreDeviceGuard restoreGuard;
        for (int32_t dev : devIds) {
            ascendwave::check(aclrtSetDevice(dev), "aclrtSetDevice");
        }
        if (count > 1) {
            ascendwave::check(aclrtSetDevice(devIds[0]), "aclrtSetDevice");
        }

        std::vector<HcclComm> rawComms(count, nullptr);
        HcclResult rc = HcclCommInitAll(
            static_cast<uint32_t>(nRanks), devIds.data(), rawComms.data());
        if (rc != HCCL_SUCCESS) {
            for (size_t i = 0; i < count; ++i) {
                if (rawComms[i]) {
                    destroyRawBestEffort(rawComms[i], nullptr, static_cast<int>(devIds[i]));
                }
            }
            checkHccl(rc, "HcclCommInitAll");
        }

        std::vector<AwHcclHandle*> handles(count, nullptr);
        try {
            for (size_t i = 0; i < count; ++i) {
                if (!rawComms[i]) {
                    throw std::runtime_error("HcclCommInitAll returned null communicator");
                }
                handles[i] = createHandle(rawComms[i], static_cast<int>(devIds[i]));
                rawComms[i] = nullptr;
            }
        } catch (...) {
            for (size_t i = 0; i < count; ++i) {
                if (handles[i]) {
                    destroyRawBestEffort(handles[i]->comm, handles[i]->stream, handles[i]->device);
                    delete handles[i];
                    handles[i] = nullptr;
                } else if (rawComms[i]) {
                    destroyRawBestEffort(rawComms[i], nullptr, static_cast<int>(devIds[i]));
                    rawComms[i] = nullptr;
                }
            }
            throw;
        }

        for (size_t i = 0; i < count; ++i) {
            commsOut[i] = handles[i];
        }
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, errCap, e.what());
        return 1;
    }
}

extern "C" int aw_hccl_comm_destroy(void* comm, int device, char* error, size_t errCap) {
    try {
        if (!comm) return 0;
        auto* handle = static_cast<AwHcclHandle*>(comm);
        if (device >= 0 && device != handle->device) {
            throw std::runtime_error(
                "device index " + std::to_string(device) +
                " does not match HCCL communicator device " + std::to_string(handle->device));
        }
        HcclComm raw = handle->comm;
        aclrtStream stream = handle->stream;
        int targetDevice = handle->device;
        handle->comm = nullptr;
        handle->stream = nullptr;
        delete handle;
        if (!raw && !stream) return 0;

        ascendwave::initialize();
        ascendwave::DeviceGuard guard(targetDevice);
        std::string firstError;
        auto capture = [&firstError](auto&& fn) {
            try {
                fn();
            } catch (const std::exception& e) {
                if (firstError.empty()) firstError = e.what();
            }
        };
        if (stream) {
            capture([stream]() {
                ascendwave::check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
            });
            capture([stream]() {
                ascendwave::check(aclrtDestroyStream(stream), "aclrtDestroyStream");
            });
        }
        if (raw) {
            capture([raw]() { checkHccl(HcclCommDestroy(raw), "HcclCommDestroy"); });
        }
        if (!firstError.empty()) {
            throw std::runtime_error(firstError);
        }
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, errCap, e.what());
        return 1;
    }
}

extern "C" int aw_hccl_allreduce_f32_sum_dev(
    void* comm,
    int device,
    const void* sendBuf,
    void* recvBuf,
    size_t count,
    void* stream,
    char* error,
    size_t errCap) {
    try {
        auto* handle = validateHandle(comm, device);
        if (count == 0) return 0;
        if (!sendBuf || !recvBuf) {
            throw std::runtime_error("allreduce device buffers must be non-null");
        }
        std::lock_guard<std::mutex> opLock(handle->opMu);
        ascendwave::initialize();
        ascendwave::DeviceGuard guard(device);
        checkHccl(
            HcclAllReduce(
                const_cast<void*>(sendBuf),
                recvBuf,
                static_cast<uint64_t>(count),
                HCCL_DATA_TYPE_FP32,
                HCCL_REDUCE_SUM,
                handle->comm,
                static_cast<aclrtStream>(stream)),
            "HcclAllReduce");
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, errCap, e.what());
        return 1;
    }
}

extern "C" int aw_hccl_allreduce_f32_sum(
    void* comm,
    int device,
    const float* hostSend,
    float* hostRecv,
    size_t count,
    char* error,
    size_t errCap) {
    try {
        auto* handle = validateHandle(comm, device);
        if (count == 0) return 0;
        if (!hostSend || !hostRecv) {
            throw std::runtime_error("allreduce host buffers must be non-null");
        }
        if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
            throw std::runtime_error("allreduce buffer size overflow");
        }
        if (!handle->stream) {
            throw std::runtime_error("HCCL communicator stream is null");
        }
        const size_t bytes = count * sizeof(float);
        std::lock_guard<std::mutex> opLock(handle->opMu);
        ascendwave::initialize();
        ascendwave::DeviceGuard guard(device);
        ascendwave::Resources staging;
        staging.device = device;
        // Declared after staging so destructor drains handle->stream before buffers return
        // to DevicePool if an asynchronous submission or collective returns an error.
        ascendwave::StreamSyncGuard syncGuard{handle->stream, false};
        void* sendDev = staging.alloc(bytes, nullptr, false);
        void* recvDev = staging.alloc(bytes, nullptr, false);
        syncGuard.armed = true;
        ascendwave::check(
            aclrtMemcpyAsync(
                sendDev, bytes, hostSend, bytes, ACL_MEMCPY_HOST_TO_DEVICE, handle->stream),
            "aclrtMemcpyAsync(H2D)");
        checkHccl(
            HcclAllReduce(
                sendDev,
                recvDev,
                static_cast<uint64_t>(count),
                HCCL_DATA_TYPE_FP32,
                HCCL_REDUCE_SUM,
                handle->comm,
                handle->stream),
            "HcclAllReduce");
        ascendwave::check(
            aclrtMemcpyAsync(
                hostRecv, bytes, recvDev, bytes, ACL_MEMCPY_DEVICE_TO_HOST, handle->stream),
            "aclrtMemcpyAsync(D2H)");
        ascendwave::check(aclrtSynchronizeStream(handle->stream), "aclrtSynchronizeStream");
        syncGuard.armed = false;
        return 0;
    } catch (const std::exception& e) {
        ascendwave::writeError(error, errCap, e.what());
        return 1;
    }
}
