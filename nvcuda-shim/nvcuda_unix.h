/*
 * nvcuda_unix.h — Shared Wine PE <-> macOS Unix-callout ABI for nvcuda.dll / nvcuda.so
 *
 * Thin Wine Unix-call proxy: nvcuda.dll dispatches via Wine's
 * __wine_unix_call_dispatcher into nvcuda.so, which forwards directly to
 * universal macOS libcuda.dylib (x86_64 slice) backed by real NVIDIA
 * libcuda.so.1 + libnvidia-ptxjitcompiler.so inside nv-vm.
 */

#ifndef NVCUDA_UNIX_H
#define NVCUDA_UNIX_H

#include <stdint.h>

enum nvgpu_cuda_unix_op {
    NVGPU_CUDA_OP_INIT              = 0,
    NVGPU_CUDA_OP_SHUTDOWN          = 1,
    NVGPU_CUDA_OP_MEM_ALLOC         = 2,
    NVGPU_CUDA_OP_MEM_FREE          = 3,
    NVGPU_CUDA_OP_MEM_GET_INFO      = 4,
    NVGPU_CUDA_OP_MEMCPY_H2D        = 5,
    NVGPU_CUDA_OP_MEMCPY_D2H        = 6,
    NVGPU_CUDA_OP_MEMCPY_D2D        = 7,
    NVGPU_CUDA_OP_MEMSET_D8         = 8,
    NVGPU_CUDA_OP_MEMSET_D32        = 9,
    NVGPU_CUDA_OP_MODULE_LOAD       = 10,
    NVGPU_CUDA_OP_MODULE_UNLOAD     = 11,
    NVGPU_CUDA_OP_MODULE_GET_FUNC   = 12,
    NVGPU_CUDA_OP_LAUNCH_KERNEL     = 13,
    NVGPU_CUDA_OP_STREAM_CREATE     = 14,
    NVGPU_CUDA_OP_STREAM_DESTROY    = 15,
    NVGPU_CUDA_OP_STREAM_SYNC       = 16,
    NVGPU_CUDA_OP_STREAM_WAIT_EVENT = 17,
    NVGPU_CUDA_OP_EVENT_CREATE      = 18,
    NVGPU_CUDA_OP_EVENT_DESTROY     = 19,
    NVGPU_CUDA_OP_EVENT_RECORD      = 20,
    NVGPU_CUDA_OP_EVENT_SYNC        = 21,
    NVGPU_CUDA_OP_EVENT_ELAPSED     = 22,
    NVGPU_CUDA_OP_CTX_SYNC          = 23,
    NVGPU_CUDA_OP_CONTEXT           = 24,
    NVGPU_CUDA_OP_HOST              = 25,
    NVGPU_CUDA_OP_STREAM_QUERY      = 26,
    NVGPU_CUDA_OP_EVENT_QUERY       = 27,
    NVGPU_CUDA_OP_DEV_ATTR          = 28,
    NVGPU_CUDA_OP_FUNC_ATTR         = 29,
    NVGPU_CUDA_OP_COUNT             = 30,
};

/* During INIT the PE sets driver_version to the ABI magic and Unix echoes
 * it via abi_ack so mismatched PE/Unix binaries fail cleanly. */
#define NVGPU_CUDA_ABI 0x4e564304u

enum cuda_context_action { CUDA_SELECT, CUDA_CREATE, CUDA_DESTROY };
typedef struct nvgpu_cuda_context_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t id;
} nvgpu_cuda_context_args;

typedef struct nvgpu_cuda_init_args {
    int32_t  cu_result;
    uint32_t driver_version;
    char     device_name[64];
    uint32_t cc_major;
    uint32_t cc_minor;
    uint32_t mp_count;
    uint32_t max_warps_per_mp;
    uint32_t warp_size;
    uint32_t clock_khz;
    uint32_t mem_clock_khz;
    uint32_t l2_cache_bytes;
    uint64_t total_vram;
    uint64_t free_vram;
    uint32_t abi_ack;
    uint8_t  uuid[16];
} nvgpu_cuda_init_args;

typedef struct nvgpu_cuda_result_args {
    int32_t  cu_result;
    uint32_t pad;
} nvgpu_cuda_result_args;

typedef struct nvgpu_cuda_attr_args {
    int32_t  cu_result;
    int32_t  attrib;
    uint64_t handle; /* CUdevice (as uint64) or CUfunction */
    int32_t  value;
    uint32_t pad;
} nvgpu_cuda_attr_args;

typedef struct nvgpu_cuda_mem_alloc_args {
    int32_t  cu_result;
    uint32_t pad;
    uint64_t size;
    uint64_t align;
    uint64_t dev_ptr;
} nvgpu_cuda_mem_alloc_args;

typedef struct nvgpu_cuda_mem_free_args {
    int32_t  cu_result;
    uint32_t pad;
    uint64_t dev_ptr;
} nvgpu_cuda_mem_free_args;

typedef struct nvgpu_cuda_mem_info_args {
    int32_t  cu_result;
    uint32_t pad;
    uint64_t free_bytes;
    uint64_t total_bytes;
} nvgpu_cuda_mem_info_args;

enum cuda_host_action { HOST_ALLOC, HOST_FREE, HOST_GET_PTR, HOST_GET_FLAGS };
typedef struct nvgpu_cuda_host_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t size, host, device;
    uint32_t flags, pad;
} nvgpu_cuda_host_args;

typedef struct nvgpu_cuda_memcpy_args {
    int32_t  cu_result;
    uint32_t async;
    uint64_t dst;       /* GPU VA (H2D/D2D) or host_ptr (D2H) */
    uint64_t src;       /* host_ptr (H2D) or GPU VA (D2H/D2D) */
    uint64_t size;
    uint64_t stream_id;
} nvgpu_cuda_memcpy_args;

typedef struct nvgpu_cuda_memset_args {
    int32_t  cu_result;
    uint32_t value;
    uint64_t dst;
    uint64_t count;
    uint64_t stream_id;
} nvgpu_cuda_memset_args;

typedef struct nvgpu_cuda_module_load_args {
    int32_t  cu_result;
    uint32_t pad;
    uint64_t image_ptr;
    uint64_t image_size;
    uint64_t mod_id;
} nvgpu_cuda_module_load_args;

typedef struct nvgpu_cuda_module_unload_args {
    int32_t  cu_result;
    uint32_t pad;
    uint64_t mod_id;
} nvgpu_cuda_module_unload_args;

typedef struct nvgpu_cuda_get_func_args {
    int32_t  cu_result;
    uint32_t num_gprs;
    uint64_t mod_id;
    char     name[256];
    uint64_t func_id;
    uint32_t smem_size;
    uint32_t params_offset;
    uint32_t params_size;
    uint32_t slm_size;
    uint32_t const_size;
} nvgpu_cuda_get_func_args;

typedef struct nvgpu_cuda_launch_args {
    int32_t  cu_result;
    uint32_t shared_mem_bytes;
    uint64_t func_id;
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block_x, block_y, block_z;
    uint64_t params_ptr;
    uint32_t params_size;
    uint32_t pointer_array;
    uint64_t stream_id;
} nvgpu_cuda_launch_args;

typedef struct nvgpu_cuda_stream_event_args {
    int32_t  cu_result;
    uint32_t pad;
    uint64_t stream_id;
    uint64_t event_id;
    uint64_t event2_id;
    uint64_t out_handle;
    float    elapsed_ms;
    uint32_t flags;
} nvgpu_cuda_stream_event_args;

#endif /* NVCUDA_UNIX_H */
