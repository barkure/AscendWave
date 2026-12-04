#pragma once
#include "runtime.h"
#include <array>

namespace ascendwave {
// Replay and adjoint use one stream: snapshot copies, recomputation and
// consumption of a segment are ordered without host transfers or per-step sync.
// Construct after the replay Resources so exceptions also drain before free.
struct BorrowedStream {
    Resources& owner;
    BorrowedStream(Resources& resource, aclrtStream stream) : owner(resource) {
        owner.stream = stream;
    }
    ~BorrowedStream() {
        if (owner.stream) aclrtSynchronizeStream(owner.stream);
        owner.stream = nullptr; // the forward context owns the stream
    }
    BorrowedStream(const BorrowedStream&) = delete;
    BorrowedStream& operator=(const BorrowedStream&) = delete;
};

template<size_t N>
void transferCheckpoint(void* storage, size_t slot, size_t fieldBytes,
                        const std::array<void*, N>& fields, bool restore,
                        aclrtStream stream) {
    auto* base = static_cast<uint8_t*>(storage) + slot*N*fieldBytes;
    for (size_t i=0; i<N; ++i) {
        void* saved = base+i*fieldBytes;
        check(aclrtMemcpyAsync(restore ? fields[i] : saved, fieldBytes,
                              restore ? saved : fields[i], fieldBytes,
                              ACL_MEMCPY_DEVICE_TO_DEVICE, stream), "checkpoint D2D");
    }
}

// Public snapshots cross the host/device boundary only once per solve.
template<size_t N>
void transferHostState(void* packed, size_t fieldBytes,
                       const std::array<void*, N>& fields, bool restore,
                       aclrtStream stream) {
    if (!packed) return;
    check(aclrtSynchronizeStream(stream), "state transfer sync");
    auto* base = static_cast<uint8_t*>(packed);
    for (size_t i=0; i<N; ++i) {
        void* host = base+i*fieldBytes;
        check(aclrtMemcpy(restore ? fields[i] : host, fieldBytes,
                         restore ? host : fields[i], fieldBytes,
                         restore ? ACL_MEMCPY_HOST_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST),
              "public state transfer");
    }
}

inline void zeroReplay(Resources& resource, size_t fieldBytes) {
    for (void* p : resource.buffers)
        check(aclrtMemsetAsync(p, fieldBytes, 0, fieldBytes, resource.stream),
              "zero replay fields");
}
} // namespace ascendwave
