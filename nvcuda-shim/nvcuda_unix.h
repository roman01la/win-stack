/*
 * nvcuda_unix.h — Shared Wine PE <-> macOS Unix-callout ABI for nvcuda.dll / nvcuda.so
 *
 * Thin Wine Unix-call proxy: nvcuda.dll dispatches via Wine's
 * __wine_unix_call_dispatcher into nvcuda.so, which forwards directly to
 * universal macOS libcuda.dylib (x86_64 slice) backed by real NVIDIA
 * libcuda.so.1 + libnvidia-ptxjitcompiler.so inside nv-vm.
 *
 * IMPORTANT: Only fixed-width integer/float types are used here so MinGW LLP64
 * (nvcuda.dll) and macOS LP64 (nvcuda.so) share byte-identical struct layouts.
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
    NVGPU_CUDA_OP_MANAGED           = 30,
    NVGPU_CUDA_OP_MEM_ALLOC_PITCH   = 31,
    NVGPU_CUDA_OP_MEMSET_D16        = 32,
    NVGPU_CUDA_OP_MEMCPY_2D         = 33,
    NVGPU_CUDA_OP_MEMCPY_3D         = 34,
    NVGPU_CUDA_OP_ARRAY             = 35,
    NVGPU_CUDA_OP_TEX_OBJ           = 36,
    NVGPU_CUDA_OP_OCCUPANCY         = 37,
    NVGPU_CUDA_OP_GRAPH             = 38,
    NVGPU_CUDA_OP_PTR_ATTR          = 39,
    NVGPU_CUDA_OP_LAUNCH_EX         = 40,
    NVGPU_CUDA_OP_MODULE_GET_GLOBAL = 41,
    NVGPU_CUDA_OP_LINK              = 42,
    NVGPU_CUDA_OP_MISC              = 43,
    NVGPU_CUDA_OP_COUNT             = 44,
};

/* During INIT the PE sets driver_version to the ABI magic and Unix echoes
 * it via abi_ack so mismatched PE/Unix binaries fail cleanly. */
#define NVGPU_CUDA_ABI 0x4e564306u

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
    uint32_t elem_bytes;
    uint64_t size;
    uint64_t align; /* or height for MEM_ALLOC_PITCH */
    uint64_t dev_ptr;
    uint64_t pitch;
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

enum cuda_managed_action {
    MANAGED_ALLOC       = 0,
    MANAGED_PREFETCH_V1 = 1,
    MANAGED_PREFETCH_V2 = 2,
    MANAGED_ADVISE_V1   = 3,
    MANAGED_ADVISE_V2   = 4,
};
typedef struct nvgpu_cuda_managed_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t dev_ptr;
    uint64_t size;
    uint64_t stream_id;
    int32_t  loc_type;
    int32_t  loc_id;
    int32_t  advice;
    uint32_t flags;
} nvgpu_cuda_managed_args;

typedef struct nvgpu_cuda_ptr_attr_args {
    int32_t  cu_result;
    int32_t  attrib;
    uint64_t ptr;
    uint64_t out_ptr; /* void* destination in caller process */
} nvgpu_cuda_ptr_attr_args;

typedef struct nvgpu_cuda_memcpy_args {
    int32_t  cu_result;
    uint32_t async;
    uint64_t dst;       /* GPU VA (H2D/D2D) or host_ptr (D2H) */
    uint64_t src;       /* host_ptr (H2D) or GPU VA (D2H/D2D) */
    uint64_t size;
    uint64_t stream_id;
} nvgpu_cuda_memcpy_args;

typedef struct nvgpu_cuda_memcpy2d_args {
    int32_t  cu_result;
    uint32_t is_async;
    uint32_t unaligned;
    int32_t  src_mem_type;
    int32_t  dst_mem_type;
    uint32_t pad;
    uint64_t src_x_bytes;
    uint64_t src_y;
    uint64_t src_host;
    uint64_t src_dev;
    uint64_t src_array;
    uint64_t src_pitch;
    uint64_t dst_x_bytes;
    uint64_t dst_y;
    uint64_t dst_host;
    uint64_t dst_dev;
    uint64_t dst_array;
    uint64_t dst_pitch;
    uint64_t width_bytes;
    uint64_t height;
    uint64_t stream_id;
} nvgpu_cuda_memcpy2d_args;

typedef struct nvgpu_cuda_memcpy3d_args {
    int32_t  cu_result;
    uint32_t is_async;
    int32_t  src_mem_type;
    int32_t  dst_mem_type;
    uint64_t src_x_bytes, src_y, src_z, src_lod;
    uint64_t src_host, src_dev, src_array;
    uint64_t src_pitch, src_height;
    uint64_t dst_x_bytes, dst_y, dst_z, dst_lod;
    uint64_t dst_host, dst_dev, dst_array;
    uint64_t dst_pitch, dst_height;
    uint64_t width_bytes, height, depth;
    uint64_t stream_id;
} nvgpu_cuda_memcpy3d_args;

typedef struct nvgpu_cuda_memset_args {
    int32_t  cu_result;
    uint32_t value;
    uint64_t dst;
    uint64_t count;
    uint64_t stream_id;
    uint32_t is_async;
    uint32_t pad;
} nvgpu_cuda_memset_args;

enum cuda_array_action {
    ARRAY_CREATE       = 0,
    ARRAY_GET_DESC     = 1,
    ARRAY3D_CREATE     = 2,
    ARRAY3D_GET_DESC   = 3,
    ARRAY_DESTROY      = 4,
    MIPMAP_CREATE      = 5,
    MIPMAP_GET_LEVEL   = 6,
    MIPMAP_DESTROY     = 7,
};
typedef struct nvgpu_cuda_array_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t handle;
    uint64_t out_handle;
    uint64_t width;
    uint64_t height;
    uint64_t depth;
    int32_t  format;
    uint32_t num_channels;
    uint32_t flags;
    uint32_t level_or_count;
} nvgpu_cuda_array_args;

enum cuda_tex_action {
    TEX_CREATE   = 0,
    TEX_DESTROY  = 1,
    TEX_GET_RES  = 2,
    TEX_GET_TEX  = 3,
    TEX_GET_VIEW = 4,
};
typedef struct nvgpu_cuda_tex_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t tex_obj;
    /* Resource desc */
    int32_t  res_type;
    uint32_t res_flags;
    uint64_t res_handle_or_devptr;
    int32_t  res_format;
    uint32_t res_num_channels;
    uint64_t res_size_or_width;
    uint64_t res_height;
    uint64_t res_pitch_bytes;
    /* Texture desc */
    int32_t  address_mode[3];
    int32_t  filter_mode;
    uint32_t tex_flags;
    uint32_t max_anisotropy;
    int32_t  mipmap_filter_mode;
    float    mipmap_level_bias;
    float    min_mipmap_level_clamp;
    float    max_mipmap_level_clamp;
    float    border_color[4];
    /* Resource view desc */
    uint32_t has_view;
    int32_t  view_format;
    uint64_t view_width, view_height, view_depth;
    uint32_t first_mipmap_level, last_mipmap_level;
    uint32_t first_layer, last_layer;
} nvgpu_cuda_tex_args;

enum cuda_occ_action {
    OCC_MAX_BLOCKS     = 0,
    OCC_POTENTIAL_NULL = 1,
};
typedef struct nvgpu_cuda_occ_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t func_id;
    int32_t  block_size;
    int32_t  block_size_limit;
    uint64_t dynamic_smem;
    uint32_t flags;
    int32_t  out_min_grid;
    int32_t  out_block_size; /* or out_num_blocks for OCC_MAX_BLOCKS */
    uint32_t pad;
} nvgpu_cuda_occ_args;

enum cuda_graph_action {
    GRAPH_BEGIN_CAP    = 0,
    GRAPH_END_CAP      = 1,
    GRAPH_IS_CAP       = 2,
    GRAPH_CREATE       = 3,
    GRAPH_DESTROY      = 4,
    GRAPH_INSTANTIATE  = 5,
    GRAPH_LAUNCH       = 6,
    GRAPH_UPLOAD       = 7,
    GRAPH_EXEC_DESTROY = 8,
};
typedef struct nvgpu_cuda_graph_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t stream_id;
    uint64_t graph_id;
    uint64_t graph_exec_id;
    uint64_t flags;
    int32_t  mode_or_status;
    uint32_t pad;
} nvgpu_cuda_graph_args;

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

typedef struct nvgpu_cuda_launch_ex_args {
    int32_t  cu_result;
    uint32_t shared_mem_bytes;
    uint64_t func_id;
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block_x, block_y, block_z;
    uint64_t params_ptr;
    uint32_t params_size;
    uint32_t pointer_array;
    uint64_t stream_id;
    uint64_t attrs_ptr;
    uint32_t num_attrs;
    uint32_t pad;
} nvgpu_cuda_launch_ex_args;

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

typedef struct nvgpu_cuda_get_global_args {
    int32_t  cu_result;
    uint32_t pad;
    uint64_t mod_id;
    char     name[256];
    uint64_t dev_ptr;
    uint64_t bytes;
} nvgpu_cuda_get_global_args;

enum cuda_link_action {
    LINK_CREATE   = 0,
    LINK_ADD_DATA = 1,
    LINK_COMPLETE = 2,
    LINK_DESTROY  = 3,
};
typedef struct nvgpu_cuda_link_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t link_id;
    int32_t  jit_type;
    uint32_t num_options;
    uint64_t options_ptr;
    uint64_t option_vals_ptr;
    uint64_t data_ptr;
    uint64_t data_size;
    uint64_t name_ptr;
    uint64_t cubin_out;
    uint64_t size_out;
} nvgpu_cuda_link_args;

enum cuda_misc_action {
    MISC_DEV_GET_PCI_BUS_ID    = 0,
    MISC_DEV_GET_BY_PCI_BUS_ID = 1,
    MISC_DEV_CAN_ACCESS_PEER   = 2,
    MISC_PRIMARY_CTX_RESET     = 3,
    MISC_PRIMARY_CTX_SET_FLAGS = 4,
    MISC_CTX_GET_LIMIT         = 5,
    MISC_CTX_SET_LIMIT         = 6,
    MISC_CTX_GET_CACHE_CFG     = 7,
    MISC_CTX_SET_CACHE_CFG     = 8,
    MISC_CTX_GET_FLAGS         = 9,
    MISC_CTX_GET_SMEM_CFG      = 10,
    MISC_CTX_SET_SMEM_CFG      = 11,
    MISC_FUNC_SET_CACHE_CFG    = 12,
    MISC_FUNC_SET_ATTR         = 13,
    MISC_FUNC_SET_SMEM_CFG     = 14,
    MISC_STREAM_CREATE_PRIO    = 15,
    MISC_STREAM_GET_PRIO       = 16,
    MISC_STREAM_GET_FLAGS      = 17,
    MISC_MEM_GET_ADDR_RANGE    = 18,
};
typedef struct nvgpu_cuda_misc_args {
    int32_t  cu_result;
    uint32_t action;
    uint64_t handle;
    uint64_t arg0;
    uint64_t arg1;
    uint64_t out0;
    uint64_t out1;
    char     str[64];
} nvgpu_cuda_misc_args;

#endif /* NVCUDA_UNIX_H */
