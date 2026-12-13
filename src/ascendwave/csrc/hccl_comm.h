#pragma once

// Unconditional C ABI wrapper around CANN HCCL collective communication.
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t aw_hccl_root_info_size(void);
int aw_hccl_get_root_info(void* rootInfo, size_t cap, char* error, size_t errCap);
int aw_hccl_comm_init_root(
    int device,
    int nRanks,
    int rank,
    const void* rootInfo,
    size_t rootInfoSize,
    void** commOut,
    char* error,
    size_t errCap);
int aw_hccl_comm_init_all(
    const int* devices,
    int nRanks,
    void** commsOut,
    char* error,
    size_t errCap);
int aw_hccl_comm_destroy(void* comm, int device, char* error, size_t errCap);
int aw_hccl_allreduce_f32_sum(
    void* comm,
    int device,
    const float* hostSend,
    float* hostRecv,
    size_t count,
    char* error,
    size_t errCap);
int aw_hccl_allreduce_f32_sum_dev(
    void* comm,
    int device,
    const void* sendBuf,
    void* recvBuf,
    size_t count,
    void* stream,
    char* error,
    size_t errCap);

#ifdef __cplusplus
}
#endif
