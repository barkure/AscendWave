#pragma once
#include "runtime.h"

namespace ascendwave {
using ForwardCallback = int (*)(int);
// Python owns two host staging arrays until the synchronous forward call ends.
inline void forwardCallback(ForwardCallback callback,int frequency,int step,
                           void*first,void*second,void*hostFirst,void*hostSecond,
                           size_t bytes,aclrtStream stream) {
 if(!callback)return;
 if(frequency<1||!hostFirst||!hostSecond)throw std::runtime_error("invalid forward callback buffers");
 if(step%frequency)return;
 check(aclrtSynchronizeStream(stream),"callback sync");
 check(aclrtMemcpy(hostFirst,bytes,first,bytes,ACL_MEMCPY_DEVICE_TO_HOST),"callback first field D2H");
 check(aclrtMemcpy(hostSecond,bytes,second,bytes,ACL_MEMCPY_DEVICE_TO_HOST),"callback second field D2H");
 if(callback(step))throw std::runtime_error("forward callback failed");
}
}
