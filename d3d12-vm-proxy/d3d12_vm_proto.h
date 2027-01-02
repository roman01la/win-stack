/*
 * d3d12_vm_proto.h — Shared D3D12-over-SHM wire protocol between:
 *   - Wine 11 x86_64 PE proxy (d3d12.dll / d3d12core.dll)
 *   - macOS x86_64 Unix bridge (d3d12core.so)
 *   - Linux ARM64 guest server (d3d12_vkd.c inside nvidia-vkd, driving native ARM64 vkd3d-proton 3.2)
 *
 * All D3D12 opcodes live in 0xD3120000..0xD312FFFF so they multiplex cleanly onto
 * nv-vm's existing direct-SHM channels (1..15), SPSC ring slab (slots 0..8),
 * 1:1 DART CMA g_ram FD (zero-copy ID3D12Resource::Map), and sem_pool (zero-IPC ID3D12Fence!).
 */
#ifndef D3D12_VM_PROTO_H
#define D3D12_VM_PROTO_H

#include <stdint.h>

#define D3D12_OP_BASE                 0xD3120000U
#define D3D12_OP_MAX                  0xD312FFFFU
#define D3D12_IS_OP(op)               ((op) >= D3D12_OP_BASE && (op) <= D3D12_OP_MAX)

/* Special sentinel for NVK_VKD_OP_BRIDGE_QUERY_MEM to fetch NV_BRIDGE_FD_RAM once */
#define D3D12_RAM_FD_SENTINEL_DEV     0xD3120000ULL
#define D3D12_RAM_FD_SENTINEL_MEM     0xD312CAFEULL

/* ---- Device & Global RPCs (direct-SHM channels 1..15) ---- */
#define D3D12_OP_CREATE_DEVICE        0xD3120001U
#define D3D12_OP_RELEASE_OBJ          0xD3120002U
#define D3D12_OP_CHECK_FEATURE        0xD3120003U
#define D3D12_OP_SERIALIZE_RS         0xD3120004U
#define D3D12_OP_SERIALIZE_VRS        0xD3120005U
#define D3D12_OP_CREATE_CMD_QUEUE     0xD3120006U
#define D3D12_OP_CREATE_CMD_ALLOC     0xD3120007U
#define D3D12_OP_CREATE_CMD_LIST      0xD3120008U
#define D3D12_OP_CREATE_DESC_HEAP     0xD3120009U
#define D3D12_OP_CREATE_ROOT_SIG      0xD312000AU
#define D3D12_OP_CREATE_GFX_PSO       0xD312000BU
#define D3D12_OP_CREATE_COMP_PSO      0xD312000CU
#define D3D12_OP_CREATE_PSO_STREAM    0xD312000DU
#define D3D12_OP_CREATE_COMMITTED_RES 0xD312000EU
#define D3D12_OP_CREATE_HEAP          0xD312000FU
#define D3D12_OP_CREATE_PLACED_RES    0xD3120010U
#define D3D12_OP_CREATE_FENCE         0xD3120011U
#define D3D12_OP_CREATE_QUERY_HEAP    0xD3120012U
#define D3D12_OP_CREATE_CMD_SIG       0xD3120013U
#define D3D12_OP_GET_COPYABLE_FP      0xD3120014U
#define D3D12_OP_GET_RES_ALLOC_INFO   0xD3120015U
#define D3D12_OP_CREATE_CMD_LIST1     0xD3120016U
#define D3D12_OP_CREATE_RESERVED_RES  0xD3120017U
#define D3D12_OP_CREATE_STATE_OBJ     0xD3120018U
#define D3D12_OP_ADD_TO_STATE_OBJ     0xD3120019U
#define D3D12_OP_SO_GET_SHADER_ID     0xD312001AU
#define D3D12_OP_SO_GET_STACK_SIZE    0xD312001BU
#define D3D12_OP_SO_SET_STACK_SIZE    0xD312001CU
#define D3D12_OP_SO_GET_PIPE_STACK    0xD312001DU
#define D3D12_OP_GET_RTAS_PREBUILD    0xD312001EU
#define D3D12_OP_GET_RES_TILING       0xD312001FU

/* ---- Descriptor creation & copy (async on CTRL_RING slot 15!) ---- */
#define D3D12_OP_CREATE_RTV           0xD3120020U
#define D3D12_OP_CREATE_DSV           0xD3120021U
#define D3D12_OP_CREATE_SRV           0xD3120022U
#define D3D12_OP_CREATE_UAV           0xD3120023U
#define D3D12_OP_CREATE_CBV           0xD3120024U
#define D3D12_OP_CREATE_SAMPLER       0xD3120025U
#define D3D12_OP_COPY_DESCRIPTORS     0xD3120026U
#define D3D12_OP_COPY_DESC_SIMPLE     0xD3120027U
#define D3D12_OP_CREATE_SAMPLER2      0xD3120028U
#define D3D12_OP_CREATE_RS_SUBOBJ     0xD3120029U
#define D3D12_OP_DESERIALIZE_VRS      0xD312002AU
#define D3D12_OP_PSO_GET_CACHED_BLOB  0xD312002BU
#define D3D12_OP_RES_WRITE_SUBRES     0xD312002CU
#define D3D12_OP_RES_READ_SUBRES      0xD312002DU
#define D3D12_OP_CREATE_COMMITTED_EX  0xD312002EU
#define D3D12_OP_DEV_GET_REMOVED_REASON 0xD312002FU

/* ---- Resource Map/Unmap & Fence ---- */
#define D3D12_OP_RES_MAP              0xD3120030U
#define D3D12_OP_RES_UNMAP            0xD3120031U
#define D3D12_OP_ALLOC_RESET          0xD3120032U
#define D3D12_OP_FENCE_SIGNAL         0xD3120033U
#define D3D12_OP_FENCE_GET_VAL        0xD3120034U
#define D3D12_OP_GET_CUSTOM_HEAP_PROPS 0xD3120035U
#define D3D12_OP_GET_RES_ALLOC_INFO3  0xD3120036U
#define D3D12_OP_CREATE_PLACED_RES_ASYNC    0xD3120037U
#define D3D12_OP_CREATE_COMMITTED_RES_ASYNC 0xD3120038U
#define D3D12_OP_COPY_DESC_BATCH            0xD3120039U
#define D3D12_OP_CREATE_CBV_BATCH           0xD312003AU
#define D3D12_OP_CREATE_GFX_PSO_ASYNC       0xD312003BU
#define D3D12_OP_CREATE_COMP_PSO_ASYNC      0xD312003CU
#define D3D12_OP_CREATE_PSO_STREAM_ASYNC    0xD312003DU
#define D3D12_OP_COPY_DESC_MULTI            0xD312003EU
#define D3D12_OP_CREATE_SRV_BATCH           0xD312003FU

/* Proxy ID encoding for async-created resources (bit 63) & PSOs (bit 62, bit 63==0) */
#define D3D12_ASYNC_RES_FLAG          (1ULL << 63)
#define D3D12_ASYNC_RES_SLOTS         65536U
#define D3D12_ASYNC_RES_MASK          (D3D12_ASYNC_RES_SLOTS - 1U)

#define D3D12_ASYNC_PSO_FLAG          (1ULL << 62)
#define D3D12_ASYNC_PSO_TAG_MASK      (3ULL << 62)
#define D3D12_IS_ASYNC_PSO(h)         (((h) & D3D12_ASYNC_PSO_TAG_MASK) == D3D12_ASYNC_PSO_FLAG)
#define D3D12_ASYNC_PSO_SLOTS         65536U
#define D3D12_ASYNC_PSO_MASK          (D3D12_ASYNC_PSO_SLOTS - 1U)

/* ---- Command Queue ---- */
#define D3D12_OP_QUEUE_EXEC           0xD3120040U
#define D3D12_OP_QUEUE_SIGNAL         0xD3120041U
#define D3D12_OP_QUEUE_WAIT           0xD3120042U
#define D3D12_OP_QUEUE_GET_TS_FREQ    0xD3120043U
#define D3D12_OP_QUEUE_GET_CLOCK_CAL  0xD3120044U
#define D3D12_OP_QUEUE_UPDATE_TILES   0xD3120045U
#define D3D12_OP_QUEUE_COPY_TILES     0xD3120046U
#define D3D12_OP_DESC_STREAM          0xD3120047U

/* ---- Pipeline Library ---- */
#define D3D12_OP_CREATE_PIPE_LIB      0xD3120060U
#define D3D12_OP_PLIB_STORE           0xD3120061U
#define D3D12_OP_PLIB_LOAD_GFX        0xD3120062U
#define D3D12_OP_PLIB_LOAD_COMP       0xD3120063U
#define D3D12_OP_PLIB_LOAD_STREAM     0xD3120064U
#define D3D12_OP_PLIB_GET_SIZE        0xD3120065U
#define D3D12_OP_PLIB_SERIALIZE       0xD3120066U

/* ---- Milestone 4: NVIDIA / DLSS 4 / vkd3d-proton COM Extensions ---- */
#define D3D12_OP_EXT_GET_SUPPORT      0xD3120070U
#define D3D12_OP_EXT_CREATE_CUBIN     0xD3120071U
#define D3D12_OP_EXT_DESTROY_CUBIN    0xD3120072U
#define D3D12_OP_EXT_GET_CUDA_TEX     0xD3120073U
#define D3D12_OP_EXT_GET_CUDA_SURF    0xD3120074U
#define D3D12_OP_EXT_CREATE_UAV_CAP   0xD3120075U
#define D3D12_OP_EXT_SUPPORTS_CUBIN64 0xD3120076U
#define D3D12_OP_EXT_GET_CUDA_MERGED  0xD3120077U
#define D3D12_OP_EXT_GET_CUDA_INDEP   0xD3120078U
#define D3D12_OP_EXT_NV_SHADER_OP     0xD3120079U
#define D3D12_OP_EXT_SET_NV_SLOT      0xD312007AU
#define D3D12_OP_EXT_SET_PSO_FLAGS    0xD312007BU

/* In-guest inter-ring happens-before barrier (zero host drain in sync_mode==0!) */
#define D3D12_OP_RING_BARRIER         0xD31201FFU

struct d3d12_w_ring_barrier {
   uint32_t mask;
   uint32_t _pad;
   uint32_t target_wp[16];
};
#define D3D12_OP_EXT_NOTIFY_OOB_Q     0xD312007CU
#define D3D12_OP_EXT_VERIFY_OMM       0xD312007DU

/* ---- Swapchain (guest backbuffers + 1:1 DART CMA staging -> host Metal blit) ---- */
#define D3D12_OP_SC_CREATE            0xD3120050U
#define D3D12_OP_SC_RESIZE            0xD3120051U
#define D3D12_OP_SC_PRESENT           0xD3120052U
#define D3D12_OP_SC_DESTROY           0xD3120053U

/* ---- Command List Streaming Ops (SPSC CMD_RING slots 0..6, ZERO RPC!) ---- */
#define D3D12_OP_CL_RESET             0xD3120100U
#define D3D12_OP_CL_CLOSE             0xD3120101U
#define D3D12_OP_CL_BARRIER           0xD3120102U
#define D3D12_OP_CL_OM_SET_RTS        0xD3120103U
#define D3D12_OP_CL_RS_SET_VIEWPORTS  0xD3120104U
#define D3D12_OP_CL_RS_SET_SCISSORS   0xD3120105U
#define D3D12_OP_CL_CLEAR_RTV         0xD3120106U
#define D3D12_OP_CL_CLEAR_DSV         0xD3120107U
#define D3D12_OP_CL_SET_GFX_RS        0xD3120108U
#define D3D12_OP_CL_SET_COMP_RS       0xD3120109U
#define D3D12_OP_CL_SET_PSO           0xD312010AU
#define D3D12_OP_CL_IA_SET_TOPO       0xD312010BU
#define D3D12_OP_CL_IA_SET_VBS        0xD312010CU
#define D3D12_OP_CL_IA_SET_IB         0xD312010DU
#define D3D12_OP_CL_DRAW_INST         0xD312010EU
#define D3D12_OP_CL_DRAW_IDX_INST     0xD312010FU
#define D3D12_OP_CL_DISPATCH          0xD3120110U
#define D3D12_OP_CL_COPY_BUF_REG      0xD3120111U
#define D3D12_OP_CL_COPY_TEX_REG      0xD3120112U
#define D3D12_OP_CL_COPY_RES          0xD3120113U
#define D3D12_OP_CL_SET_DESC_HEAPS    0xD3120114U
#define D3D12_OP_CL_SET_GFX_TABLE     0xD3120115U
#define D3D12_OP_CL_SET_COMP_TABLE    0xD3120116U
#define D3D12_OP_CL_SET_GFX_32C       0xD3120117U
#define D3D12_OP_CL_SET_GFX_32CS      0xD3120118U
#define D3D12_OP_CL_SET_COMP_32C      0xD3120119U
#define D3D12_OP_CL_SET_COMP_32CS     0xD312011AU
#define D3D12_OP_CL_SET_GFX_CBV       0xD312011BU
#define D3D12_OP_CL_SET_GFX_SRV       0xD312011CU
#define D3D12_OP_CL_SET_GFX_UAV       0xD312011DU
#define D3D12_OP_CL_SET_COMP_CBV      0xD312011EU
#define D3D12_OP_CL_SET_COMP_SRV      0xD312011FU
#define D3D12_OP_CL_SET_COMP_UAV      0xD3120120U
#define D3D12_OP_CL_EXEC_INDIRECT     0xD3120121U
#define D3D12_OP_CL_OM_BLEND_FACTOR   0xD3120122U
#define D3D12_OP_CL_OM_STENCIL_REF    0xD3120123U
#define D3D12_OP_CL_BEGIN_QUERY       0xD3120124U
#define D3D12_OP_CL_END_QUERY         0xD3120125U
#define D3D12_OP_CL_RESOLVE_QUERY     0xD3120126U
#define D3D12_OP_CL_CLEAR_UAV_UINT    0xD3120127U
#define D3D12_OP_CL_CLEAR_UAV_FLOAT   0xD3120128U
#define D3D12_OP_CL_DISCARD_RES       0xD3120129U
#define D3D12_OP_CL_SET_PREDICATION   0xD312012AU
#define D3D12_OP_CL_RESOLVE_SUBRES    0xD312012BU
#define D3D12_OP_CL_RESOLVE_SUBRES_RG 0xD312012CU
#define D3D12_OP_CL_COPY_TILES        0xD312012DU
#define D3D12_OP_CL_SO_SET_TARGETS    0xD312012EU
#define D3D12_OP_CL_EXEC_BUNDLE       0xD312012FU
#define D3D12_OP_CL_CLEAR_STATE       0xD3120130U
#define D3D12_OP_CL_OM_DEPTH_BOUNDS   0xD3120131U
#define D3D12_OP_CL_SET_SAMPLE_POS    0xD3120132U
#define D3D12_OP_CL_SET_VIEW_INST     0xD3120133U
#define D3D12_OP_CL_WRITE_BUF_IMM     0xD3120134U
#define D3D12_OP_CL_BEGIN_RPASS       0xD3120135U
#define D3D12_OP_CL_END_RPASS         0xD3120136U
#define D3D12_OP_CL_BUILD_RTAS        0xD3120137U
#define D3D12_OP_CL_EMIT_RTAS_INFO    0xD3120138U
#define D3D12_OP_CL_COPY_RTAS         0xD3120139U
#define D3D12_OP_CL_SET_PSO1          0xD312013AU
#define D3D12_OP_CL_DISPATCH_RAYS     0xD312013BU
#define D3D12_OP_CL_RS_SHADING_RATE   0xD312013CU
#define D3D12_OP_CL_RS_SHADING_IMG    0xD312013DU
#define D3D12_OP_CL_DISPATCH_MESH     0xD312013EU
#define D3D12_OP_CL_ENHANCED_BARRIER  0xD312013FU
#define D3D12_OP_CL_OM_STENCIL_FB     0xD3120140U
#define D3D12_OP_CL_RS_DEPTH_BIAS     0xD3120141U
#define D3D12_OP_CL_IA_STRIP_CUT      0xD3120142U
#define D3D12_OP_CL_LAUNCH_CUBIN      0xD3120143U
#define D3D12_OP_CL_SET_GFX_ROOT_BATCH  0xD3120144U
#define D3D12_OP_CL_SET_COMP_ROOT_BATCH 0xD3120145U
#define D3D12_OP_CL_GFX_DRAW_PACK       0xD3120146U
#define D3D12_OP_CL_DRAW_IDX_BATCH      0xD3120147U
#define D3D12_OP_CL_EXEC_IND_BATCH      0xD3120148U
#define D3D12_OP_CL_COMP_DISPATCH_PACK  0xD3120149U

/* ---- Wine Unix-callout function numbers (d3d12core.dll -> d3d12core.so) ---- */
#define D3D12_UOP_INIT                0U
#define D3D12_UOP_RPC                 1U
#define D3D12_UOP_RING_WRITE          2U
#define D3D12_UOP_RING_BATCH          3U
#define D3D12_UOP_RING_DRAIN          4U
#define D3D12_UOP_WAIT_FENCE          5U
#define D3D12_UOP_METAL_CREATE        6U
#define D3D12_UOP_METAL_RESIZE        7U
#define D3D12_UOP_METAL_PRESENT       8U
#define D3D12_UOP_METAL_DESTROY       9U
#define D3D12_UOP_FREE_BUF            10U
#define D3D12_UOP_GET_LAST_LAYER      11U
#define D3D12_UOP_STITCH_GRAM         12U
#define D3D12_UOP_UNSTITCH_GRAM       13U

/* Unix-callout argument structs (shared PE x86_64 <-> macOS x86_64) */
struct d3d12_uop_init_args {
   uint64_t g_ram_base;       /* out: permanent host mmap of 1:1 DART g_ram */
   uint64_t g_ram_size;       /* out: size of g_ram */
   uint64_t sem_pool_base;    /* out: host mmap of 64 KiB fence completion pool */
   uint64_t sem_pool_size;    /* out */
   uint32_t sem_epoch_off;    /* out */
   int32_t  status;           /* out: 0 or negative errno */
   int32_t  sync_mode;        /* out: active ring sync mode (0=multi-ring, 2=single-FIFO) */
   uint32_t _pad_init;
   uint64_t app_exe_ptr;      /* in: optional NUL-terminated PE module path for per-game shader cache */
   uint32_t app_exe_len;      /* in: byte length excluding NUL */
   uint32_t _pad_exe;
};

struct d3d12_uop_rpc_args {
   uint32_t op;
   uint32_t req_len;
   uint64_t req_ptr;
   uint64_t resp_ptr;         /* out: malloc'd response buffer (free via UOP_FREE_BUF) or inline */
   uint32_t resp_len;         /* out */
   int32_t  status;           /* out */
   int64_t  hr;               /* out: HRESULT from guest */
   uint64_t inline_resp_ptr;  /* in: optional caller buffer to avoid malloc/free! */
   uint32_t inline_resp_cap;  /* in */
   uint32_t _pad;
};

struct d3d12_uop_ring_write_args {
   uint32_t slot;
   uint32_t op;
   uint64_t data_ptr;
   uint32_t data_len;
   int32_t  status;
   uint32_t wait_mask;
   uint32_t _pad;
};

struct d3d12_uop_ring_batch_args {
   uint32_t slot;
   uint32_t batch_len;
   uint32_t last_rec_off;
   int32_t  status;
   uint64_t batch_ptr;
   uint32_t wait_mask;
   uint32_t _pad;
};

struct d3d12_uop_ring_drain_args {
   uint32_t slot_mask;
   int32_t  status;
};

struct d3d12_uop_wait_fence_args {
   uint32_t sem_id;
   uint32_t timeout_ms;
   uint64_t target_val;
   int32_t  status;           /* 0=signaled, 1=timeout, <0=err */
   uint32_t _pad;
};

struct d3d12_uop_metal_create_args {
   uint64_t ca_metal_layer;
   uint32_t width;
   uint32_t height;
   uint32_t is_srgb;
   uint32_t is_bgra;
   uint64_t out_mtl_ctx;
   int32_t  status;
   uint32_t _pad;
};

struct d3d12_uop_metal_present_args {
   uint64_t mtl_ctx;
   uint64_t staging_cpu_ptr;
   uint32_t width;
   uint32_t height;
   uint32_t row_pitch;
   uint32_t is_srgb;
   int32_t  status;
   uint32_t packed_422;
   /* Optional FG/Reflex counters piggybacked from PE for host logging & HUD */
   uint64_t fg_sim_starts;
   uint64_t fg_pres_starts;
   uint64_t fg_oob_pres;
   uint64_t fg_sleep_us;
   uint32_t fg_min_us;
   uint32_t fg_ll_mode;
   uint32_t wsi_flags;
   uint32_t _wsi_pad;
   uint32_t render_w;
   uint32_t render_h;
   uint64_t base_frame_seq;
};

struct d3d12_uop_get_layer_args {
   uint64_t out_layer;
   uint64_t out_hwnd;
};

/* ---- Common fixed wire payloads (exact same layout on x86_64 Windows & ARM64 Linux!) ---- */
struct d3d12_w_create_device_req {
   uint32_t min_feature_level;
   uint32_t flags;
   uint32_t adapter_luid_lo;
   int32_t  adapter_luid_hi;
};

struct d3d12_w_create_device_resp {
   uint64_t dev_handle;
   uint32_t desc_inc[4];      /* CBV_SRV_UAV, SAMPLER, RTV, DSV */
   uint32_t adapter_luid_lo;
   int32_t  adapter_luid_hi;
   uint32_t node_count;
   uint32_t _pad;
};

struct d3d12_w_release_req {
   uint64_t obj_handle;
   uint32_t obj_kind; /* 0=generic IUnknown, 1=fence (also frees sem_slot) */
   uint32_t _pad;
};

struct d3d12_w_check_feature_req {
   uint64_t dev_handle;
   uint32_t feature;
   uint32_t data_size;
   /* followed by data_size bytes of input struct */
};

struct d3d12_w_create_queue_req {
   uint64_t dev_handle;
   uint32_t type;
   int32_t  priority;
   uint32_t flags;
   uint32_t node_mask;
};

struct d3d12_w_create_alloc_req {
   uint64_t dev_handle;
   uint32_t type;
   uint32_t _pad;
};

struct d3d12_w_create_cl_req {
   uint64_t dev_handle;
   uint64_t alloc_handle;
   uint64_t pso_handle;
   uint32_t node_mask;
   uint32_t type;
};

struct d3d12_w_create_desc_heap_req {
   uint64_t dev_handle;
   uint32_t type;
   uint32_t num_descriptors;
   uint32_t flags;
   uint32_t node_mask;
};

struct d3d12_w_create_desc_heap_resp {
   uint64_t heap_handle;
   uint64_t cpu_start;
   uint64_t gpu_start;
};

struct d3d12_w_create_rs_req {
   uint64_t dev_handle;
   uint32_t node_mask;
   uint32_t blob_size;
   /* followed by blob_size bytes */
};

struct d3d12_w_create_fence_req {
   uint64_t dev_handle;
   uint64_t init_value;
   uint32_t flags;
   uint32_t _pad;
};

struct d3d12_w_create_fence_resp {
   uint64_t fence_handle;
   uint32_t sem_id;
   uint32_t _pad;
};

struct d3d12_w_res_desc {
   uint32_t dimension;
   uint32_t _pad0;
   uint64_t alignment;
   uint64_t width;
   uint32_t height;
   uint16_t depth_or_array;
   uint16_t mip_levels;
   uint32_t format;
   uint32_t sample_count;
   uint32_t sample_quality;
   uint32_t layout;
   uint32_t flags;
   uint32_t _pad1;
};

struct d3d12_w_heap_props {
   uint32_t type;
   uint32_t cpu_page_prop;
   uint32_t mem_pool_pref;
   uint32_t creation_node_mask;
   uint32_t visible_node_mask;
   uint32_t _pad;
};

struct d3d12_w_clear_val {
   uint32_t format;
   uint32_t is_depth;
   float    color[4];
   float    depth;
   uint8_t  stencil;
   uint8_t  _pad[3];
};

struct d3d12_w_create_committed_res_req {
   uint64_t dev_handle;
   struct d3d12_w_heap_props heap_props;
   uint32_t heap_flags;
   uint32_t initial_state;
   uint32_t has_clear_val;
   uint32_t _pad;
   struct d3d12_w_res_desc desc;
   struct d3d12_w_clear_val clear_val;
};

struct d3d12_w_create_res_resp {
   uint64_t res_handle;
   uint64_t gpu_va;
   uint64_t map_gram_off;     /* UINT64_MAX if not mappable/not CMA */
   uint64_t map_size;
   struct d3d12_w_res_desc actual_desc;
};

struct d3d12_w_res_map_req {
   uint64_t res_handle;
   uint32_t subresource;
   uint32_t has_read_range;
   uint64_t read_begin;
   uint64_t read_end;
};

#define D3D12_GRAM_STITCHED_SENTINEL  (UINT64_MAX - 1ULL)

struct d3d12_gram_page_extent {
   uint32_t gram_page; /* 4 KiB page index into g_ram (gram_off >> 12) */
   uint32_t num_pages; /* contiguous 4 KiB pages */
};

struct d3d12_uop_stitch_gram_args {
   uint64_t extents_ptr;      /* in: const struct d3d12_gram_page_extent * */
   uint32_t num_extents;      /* in */
   uint32_t page_sub_off;     /* in: byte offset within first 4 KiB page */
   uint64_t out_base_ptr;     /* out: mmap base to munmap on release */
   uint64_t out_total_bytes;  /* out: total mmap length */
   uint64_t out_data_ptr;     /* out: out_base_ptr + page_sub_off */
   int32_t  status;           /* out: 0 on success */
   uint32_t _pad;
};

struct d3d12_uop_unstitch_gram_args {
   uint64_t base_ptr;
   uint64_t total_bytes;
};

struct d3d12_w_res_map_resp {
   uint64_t gram_off;  /* < g_ram_size for contiguous CMA, or D3D12_GRAM_STITCHED_SENTINEL */
   uint64_t size;
   /* When gram_off == D3D12_GRAM_STITCHED_SENTINEL, followed by:
    *   uint32_t page_sub_off;
    *   uint32_t num_extents;
    *   struct d3d12_gram_page_extent extents[num_extents];
    */
};

struct d3d12_w_create_rtv_req {
   uint64_t dev_handle;
   uint64_t res_handle;
   uint64_t cpu_dest;
   uint32_t has_desc;
   uint32_t desc_bytes[6]; /* sizeof(D3D12_RENDER_TARGET_VIEW_DESC) == 20 */
};

struct d3d12_w_create_dsv_req {
   uint64_t dev_handle;
   uint64_t res_handle;
   uint64_t cpu_dest;
   uint32_t has_desc;
   uint32_t desc_bytes[6];
};

struct d3d12_w_create_srv_req {
   uint64_t dev_handle;
   uint64_t res_handle;
   uint64_t cpu_dest;
   uint32_t has_desc;
   uint32_t desc_bytes[12]; /* sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC) == 40 */
};

struct d3d12_w_create_uav_req {
   uint64_t dev_handle;
   uint64_t res_handle;
   uint64_t counter_handle;
   uint64_t cpu_dest;
   uint32_t has_desc;
   uint32_t desc_bytes[12];
};

struct d3d12_w_create_cbv_req {
   uint64_t dev_handle;
   uint64_t cpu_dest;
   uint32_t has_desc;
   uint32_t size_in_bytes;
   uint64_t buf_location;
};

struct d3d12_w_create_sampler_req {
   uint64_t dev_handle;
   uint64_t cpu_dest;
   uint32_t desc_bytes[14]; /* sizeof(D3D12_SAMPLER_DESC) == 52 */
};

struct d3d12_w_queue_exec_req {
   uint64_t queue_handle;
   uint32_t count;
   uint32_t _pad;
   /* followed by count x uint64_t cl_handles */
};

struct d3d12_w_queue_fence_req {
   uint64_t queue_handle;
   uint64_t fence_handle;
   uint64_t value;
};

/* Swapchain wire structs */
#define D3D12_SC_MAX_BUFS 16U

struct d3d12_w_sc_create_req {
   uint64_t dev_handle;
   uint64_t queue_handle;
   uint32_t width;
   uint32_t height;
   uint32_t format;
   uint32_t buffer_count;
};

struct d3d12_w_sc_create_resp {
   uint64_t sc_handle;
   uint32_t width;
   uint32_t height;
   uint32_t row_pitch;
   uint32_t buffer_count;
   uint64_t buf_handles[D3D12_SC_MAX_BUFS];
   uint64_t staging_gram_off[D3D12_SC_MAX_BUFS];
   uint64_t staging_size;
   struct d3d12_w_res_desc buf_desc;
   uint32_t present_sem_id;
   uint32_t packed_422;
};

struct d3d12_w_sc_resize_req {
   uint64_t sc_handle;
   uint32_t width;
   uint32_t height;
   uint32_t format;
   uint32_t buffer_count;
};

struct d3d12_w_sc_present_req {
   uint64_t sc_handle;
   uint32_t buf_idx;
   uint32_t flags;
};

/* Command List streaming record payloads */
struct d3d12_w_cl_reset { uint64_t cl, alloc, pso; };
struct d3d12_w_cl_close { uint64_t cl; };
struct d3d12_w_cl_set_obj { uint64_t cl, obj; };
struct d3d12_w_cl_set_u32 { uint64_t cl; uint32_t val, _pad; };
struct d3d12_w_cl_draw_inst { uint64_t cl; uint32_t vtx_cnt, inst_cnt, start_vtx, start_inst; };
struct d3d12_w_cl_draw_idx { uint64_t cl; uint32_t idx_cnt, inst_cnt, start_idx; int32_t base_vtx; uint32_t start_inst, _pad; };
struct d3d12_w_cl_dispatch { uint64_t cl; uint32_t x, y, z, _pad; };
struct d3d12_w_cl_clear_rtv { uint64_t cl, rtv_cpu; float color[4]; uint32_t num_rects, _pad; /* rects follow */ };
struct d3d12_w_cl_clear_dsv { uint64_t cl, dsv_cpu; uint32_t flags; float depth; uint8_t stencil, _p[3]; uint32_t num_rects; /* rects follow */ };
struct d3d12_w_cl_om_rts { uint64_t cl; uint32_t num_rtvs, single_handle, has_dsv, _pad; uint64_t dsv_cpu; uint64_t rtvs[8]; };
struct d3d12_w_cl_viewports { uint64_t cl; uint32_t count, _pad; /* count x 6 floats */ };
struct d3d12_w_cl_scissors { uint64_t cl; uint32_t count, _pad; /* count x 4 int32s */ };
struct d3d12_w_cl_barrier { uint64_t cl; uint32_t count, _pad; /* count x d3d12_w_barrier_item */ };
struct d3d12_w_barrier_item {
   uint32_t type;
   uint32_t flags;
   uint64_t res0;
   uint64_t res1;
   uint32_t subresource;
   uint32_t state_before;
   uint32_t state_after;
   uint32_t _pad;
};
struct d3d12_w_cl_copy_buf { uint64_t cl, dst, dst_off, src, src_off, num_bytes; };
struct d3d12_w_cl_copy_res { uint64_t cl, dst, src; };
struct d3d12_w_tex_copy_loc {
   uint64_t res_handle;
   uint32_t type;       /* 0=SUBRESOURCE_INDEX, 1=PLACED_FOOTPRINT */
   uint32_t subresource;
   uint64_t fp_offset;
   uint32_t fp_format;
   uint32_t fp_width;
   uint32_t fp_height;
   uint32_t fp_depth;
   uint32_t fp_row_pitch;
   uint32_t _pad;
};
struct d3d12_w_cl_copy_tex {
   uint64_t cl;
   struct d3d12_w_tex_copy_loc dst;
   uint32_t dst_x, dst_y, dst_z, has_box;
   struct d3d12_w_tex_copy_loc src;
   uint32_t box_left, box_top, box_front, box_right, box_bottom, box_back;
};
struct d3d12_w_cl_root_u64 { uint64_t cl; uint32_t root_idx, _pad; uint64_t val; };
#define D3D12_ROOT_BATCH_MAX   32U
#define D3D12_ROOT_KIND_CBV    0U
#define D3D12_ROOT_KIND_TABLE  1U
#define D3D12_ROOT_KIND_SRV    2U
#define D3D12_ROOT_KIND_UAV    3U
#define D3D12_ROOT_KIND_32C    4U /* _pad = dst_off (u16), val = u32 constant */
#define D3D12_ROOT_KIND_32C2   5U /* _pad = dst_off (u16), val = lo32 | (hi32 << 32) */
struct d3d12_w_root_batch_item { uint32_t root_idx; uint16_t kind, _pad; uint64_t val; };
struct d3d12_w_cl_root_batch_hdr { uint64_t cl; uint32_t count, _pad; };

/* Fused single-ring graphics state + draw/indirect packet (D3D12_OP_CL_GFX_DRAW_PACK) */
#define D3D12_GFX_PACK_ACT_NONE      0U
#define D3D12_GFX_PACK_ACT_DRAW_IDX  1U
#define D3D12_GFX_PACK_ACT_DRAW_INST 2U
#define D3D12_GFX_PACK_ACT_EXEC_IND  3U
#define D3D12_GFX_PACK_ACT_MASK      0x3U
#define D3D12_GFX_PACK_HAS_RS        (1U << 2)
#define D3D12_GFX_PACK_HAS_PSO       (1U << 3)
#define D3D12_GFX_PACK_HAS_TOPO      (1U << 4)
#define D3D12_GFX_PACK_HAS_IB        (1U << 5)
#define D3D12_GFX_PACK_NULL_IB       (1U << 6)
#define D3D12_GFX_PACK_HAS_STENCIL   (1U << 7)
#define D3D12_GFX_PACK_HAS_DBOUNDS   (1U << 8)
#define D3D12_GFX_PACK_HAS_VP1       (1U << 9)
#define D3D12_GFX_PACK_HAS_SC1       (1U << 10)
#define D3D12_GFX_PACK_MAX_VBS       16U

struct d3d12_w_cl_gfx_pack_hdr {
   uint64_t cl;
   uint16_t flags;
   uint16_t vb_mask; /* bit s (0..15) => 16B {u64 loc, u32 sz, u32 stride} follows */
   uint8_t  n_roots; /* 0..D3D12_ROOT_BATCH_MAX x d3d12_w_root_batch_item */
   uint8_t  _pad[3];
};
struct d3d12_w_gfx_pack_ib {
   uint64_t buf_loc;
   uint32_t size_bytes;
   uint32_t format;
};
struct d3d12_w_gfx_pack_draw_idx {
   uint32_t idx_cnt, inst_cnt, start_idx;
   int32_t  base_vtx;
   uint32_t start_inst, _pad;
};
struct d3d12_w_gfx_pack_draw_inst {
   uint32_t vtx_cnt, inst_cnt, start_vtx, start_inst;
};
struct d3d12_w_gfx_pack_exec_ind {
   uint64_t cmd_sig;
   uint32_t max_cmd_count, _pad;
   uint64_t arg_buf, arg_off, cnt_buf, cnt_off;
};

/* Fused single-ring compute state + dispatch/indirect packet (D3D12_OP_CL_COMP_DISPATCH_PACK) */
#define D3D12_COMP_PACK_ACT_NONE     0U
#define D3D12_COMP_PACK_ACT_DISPATCH 1U
#define D3D12_COMP_PACK_ACT_EXEC_IND 2U
#define D3D12_COMP_PACK_ACT_MASK     0x3U
#define D3D12_COMP_PACK_HAS_RS       (1U << 2)
#define D3D12_COMP_PACK_HAS_PSO      (1U << 3)

struct d3d12_w_cl_comp_pack_hdr {
   uint64_t cl;
   uint16_t flags;
   uint8_t  n_roots; /* 0..D3D12_ROOT_BATCH_MAX x d3d12_w_root_batch_item */
   uint8_t  _pad[5];
};
struct d3d12_w_comp_pack_dispatch {
   uint32_t x, y, z, _pad;
};
struct d3d12_w_cl_root_32c { uint64_t cl; uint32_t root_idx, src_data, dst_off, _pad; };
struct d3d12_w_cl_root_32cs { uint64_t cl; uint32_t root_idx, num_vals, dst_off, _pad; /* num_vals x uint32 */ };
struct d3d12_w_cl_set_heaps { uint64_t cl; uint32_t count, _pad; uint64_t heaps[2]; };
struct d3d12_w_cl_ia_ib { uint64_t cl; uint64_t buf_loc; uint32_t size_bytes, format; };
struct d3d12_w_cl_ia_vbs { uint64_t cl; uint32_t start_slot, num_views; /* num_views x { u64 loc; u32 sz; u32 stride; } */ };

/* ---- Milestone 3: D3D12.14 Wire Payloads ---- */
struct d3d12_w_create_heap_req {
   uint64_t dev_handle;
   uint64_t size_in_bytes;
   uint32_t heap_type;
   uint32_t cpu_page_prop;
   uint32_t mem_pool_pref;
   uint32_t creation_node_mask;
   uint32_t visible_node_mask;
   uint32_t heap_flags;
   uint64_t alignment;
};

struct d3d12_w_create_heap_resp {
   uint64_t heap_handle;
   uint64_t base_gpu_va;      /* non-zero for heaps allowing buffers: placed buffer VA = base_gpu_va + offset */
   uint64_t base_gram_off;    /* UINT64_MAX for GPU-only heaps; CMA offset for CPU-visible heaps (UPLOAD/READBACK/CUSTOM) */
};

struct d3d12_w_create_placed_res_req {
   uint64_t dev_handle;
   uint64_t heap_handle;
   uint64_t heap_offset;
   uint32_t api_ver;          /* 0=Placed, 1=Placed1, 2=Placed2 (layout) */
   uint32_t initial_state;    /* D3D12_RESOURCE_STATES or D3D12_BARRIER_LAYOUT */
   uint32_t has_clear;
   uint32_t num_castable_fmts;
   uint32_t clear_format;
   float    clear_color[4];
   uint8_t  clear_stencil;
   uint8_t  _pad0[3];
   uint32_t desc1_size;       /* sizeof(D3D12_RESOURCE_DESC1) */
   /* Followed by: D3D12_RESOURCE_DESC1, then num_castable_fmts x uint32_t DXGI_FORMAT */
};

struct d3d12_w_create_placed_async_req {
   uint64_t async_handle;     /* D3D12_ASYNC_RES_FLAG | slot_idx */
   struct d3d12_w_create_placed_res_req base;
   /* Followed by: D3D12_RESOURCE_DESC1, then base.num_castable_fmts x uint32_t DXGI_FORMAT */
};

struct d3d12_w_create_committed_ex_req {
   uint64_t dev_handle;
   uint32_t api_ver;          /* 0=0, 1=1, 2=2, 3=3 (layout) */
   uint32_t heap_type;
   uint32_t cpu_page_prop;
   uint32_t mem_pool_pref;
   uint32_t creation_node_mask;
   uint32_t visible_node_mask;
   uint32_t heap_flags;
   uint32_t initial_state;    /* D3D12_RESOURCE_STATES or D3D12_BARRIER_LAYOUT */
   uint32_t has_clear;
   uint32_t num_castable_fmts;
   uint32_t clear_format;
   float    clear_color[4];
   uint8_t  clear_stencil;
   uint8_t  _pad0[3];
   uint32_t desc1_size;
   /* Followed by: D3D12_RESOURCE_DESC1, then num_castable_fmts x uint32_t */
};

struct d3d12_w_create_committed_async_req {
   uint64_t async_handle;     /* D3D12_ASYNC_RES_FLAG | slot_idx */
   struct d3d12_w_create_committed_ex_req base;
   /* Followed by: D3D12_RESOURCE_DESC1, then base.num_castable_fmts x uint32_t */
};

struct d3d12_w_create_reserved_res_req {
   uint64_t dev_handle;
   uint32_t api_ver;          /* 0=0, 1=1, 2=2 (layout) */
   uint32_t initial_state;
   uint32_t has_clear;
   uint32_t num_castable_fmts;
   uint32_t clear_format;
   float    clear_color[4];
   uint8_t  clear_stencil;
   uint8_t  _pad0[3];
   uint32_t desc1_size;
   /* Followed by: D3D12_RESOURCE_DESC1, then num_castable_fmts x uint32_t */
};

struct d3d12_w_create_cl1_req {
   uint64_t dev_handle;
   uint32_t node_mask;
   uint32_t type;
   uint32_t flags;
   uint32_t _pad;
};

struct d3d12_w_create_qheap_req {
   uint64_t dev_handle;
   uint32_t type;
   uint32_t count;
   uint32_t node_mask;
   uint32_t _pad;
};

struct d3d12_w_create_cmd_sig_req {
   uint64_t dev_handle;
   uint64_t root_sig_handle;
   uint32_t byte_stride;
   uint32_t num_args;
   uint32_t node_mask;
   uint32_t arg_struct_size;  /* sizeof(D3D12_INDIRECT_ARGUMENT_DESC) */
   /* Followed by: num_args x D3D12_INDIRECT_ARGUMENT_DESC */
};

struct d3d12_w_get_copyable_fp_req {
   uint64_t dev_handle;
   uint32_t first_subres;
   uint32_t num_subres;
   uint64_t base_offset;
   uint32_t want_layouts;
   uint32_t want_num_rows;
   uint32_t want_row_sizes;
   uint32_t desc1_size;
   /* Followed by: D3D12_RESOURCE_DESC1 */
};

struct d3d12_w_get_alloc_info_req {
   uint64_t dev_handle;
   uint32_t visible_mask;
   uint32_t num_descs;
   uint32_t want_info1;
   uint32_t desc1_size;
   /* Followed by: num_descs x D3D12_RESOURCE_DESC1 */
};

struct d3d12_w_create_uav {
   uint64_t dev_handle;
   uint64_t res_handle;
   uint64_t counter_handle;
   uint64_t cpu_desc;
   uint32_t has_desc;
   uint32_t desc_size;
   /* Followed by: D3D12_UNORDERED_ACCESS_VIEW_DESC if has_desc */
};

struct d3d12_w_create_sampler {
   uint64_t dev_handle;
   uint64_t cpu_desc;
   uint32_t desc_size;
   uint32_t _pad;
   /* Followed by: D3D12_SAMPLER_DESC or D3D12_SAMPLER_DESC2 */
};

struct d3d12_w_copy_descs {
   uint64_t dev_handle;
   uint32_t num_dst;
   uint32_t num_src;
   uint32_t has_dst_sizes;
   uint32_t has_src_sizes;
   uint32_t heap_type;
   uint32_t _pad;
   /* Followed by: num_dst*u64 dst_starts, [num_dst*u32 dst_sizes], num_src*u64 src_starts, [num_src*u32 src_sizes] */
};

struct d3d12_w_copy_desc_simple {
   uint64_t dev_handle;
   uint64_t dst_start;
   uint64_t src_start;
   uint32_t num_descs;
   uint32_t heap_type;
};

#define D3D12_DESC_BATCH_MAX 256U
#define D3D12_COPY_MULTI_MAX 128U

struct d3d12_w_copy_desc_span {
   uint64_t src_start;
   uint32_t num_descs;
   uint32_t _pad;
};

struct d3d12_w_copy_desc_batch {
   uint64_t dev_handle;
   uint64_t dst_start;
   uint32_t total_descs;
   uint16_t num_spans;
   uint16_t heap_type;
   /* Followed by: num_spans x d3d12_w_copy_desc_span */
};

struct d3d12_w_copy_multi_item {
   uint64_t dst_start;
   uint64_t src_start;
   uint32_t num_descs;
   uint32_t _pad;
};

struct d3d12_w_copy_desc_multi {
   uint64_t dev_handle;
   uint16_t count;
   uint16_t heap_type;
   uint32_t _pad;
   /* Followed by: count x d3d12_w_copy_multi_item */
};

struct d3d12_w_create_cbv_item {
   uint64_t cpu_dest;
   uint64_t copy_dst; /* optional fused 1-desc CBV_SRV_UAV CopyDescriptorsSimple dest (0 = none) */
   uint64_t buf_location;
   uint32_t size_in_bytes;
   uint32_t has_desc;
};

struct d3d12_w_create_cbv_batch {
   uint64_t dev_handle;
   uint32_t count;
   uint32_t _pad;
   /* Followed by: count x d3d12_w_create_cbv_item */
};

struct d3d12_w_create_srv_item {
   uint64_t res_handle;
   uint64_t cpu_dest;
   uint64_t copy_dst; /* optional fused 1-desc CBV_SRV_UAV CopyDescriptorsSimple dest (0 = none) */
   uint32_t has_desc;
   uint32_t desc_bytes[12];
   uint32_t _pad;
};

struct d3d12_w_create_srv_batch {
   uint64_t dev_handle;
   uint32_t count;
   uint32_t _pad;
   /* Followed by: count x d3d12_w_create_srv_item */
};

#define D3D12_DESC_SUB_CBV          1U
#define D3D12_DESC_SUB_SRV          2U
#define D3D12_DESC_SUB_UAV          3U
#define D3D12_DESC_SUB_COPY_SPAN    4U

#define D3D12_DESC_STREAM_MAX_OPS   1024U
#define D3D12_DESC_STREAM_MAX_BYTES 65536U

struct d3d12_w_desc_stream_hdr {
   uint64_t dev_handle;
   uint32_t count;
   uint8_t  heap_mask; /* bit0=CBV_SRV_UAV, bit1=SAMPLER, bit2=RTV, bit3=DSV */
   uint8_t  _pad[3];
   /* Followed by `count` variable-length 8-byte-aligned sub-records */
};

struct d3d12_w_desc_sub_cbv {
   uint8_t  kind;     /* D3D12_DESC_SUB_CBV */
   uint8_t  has_desc;
   uint16_t _pad;
   uint32_t size_in_bytes;
   uint64_t cpu_dest;
   uint64_t copy_dst; /* optional fused 1-desc CBV_SRV_UAV CopyDescriptorsSimple dest */
   uint64_t buf_location;
}; /* 32B */

struct d3d12_w_desc_sub_srv {
   uint8_t  kind;     /* D3D12_DESC_SUB_SRV */
   uint8_t  has_desc;
   uint16_t _pad;
   uint32_t _pad2;
   uint64_t res_handle;
   uint64_t cpu_dest;
   uint64_t copy_dst; /* optional fused 1-desc CBV_SRV_UAV CopyDescriptorsSimple dest */
   /* Followed by 48B (uint32_t desc_bytes[12]) ONLY when has_desc != 0 */
}; /* 32B or 80B */

struct d3d12_w_desc_sub_uav {
   uint8_t  kind;     /* D3D12_DESC_SUB_UAV */
   uint8_t  has_desc;
   uint16_t _pad;
   uint32_t _pad2;
   uint64_t res_handle;
   uint64_t counter_handle;
   uint64_t cpu_dest;
   uint64_t copy_dst; /* optional fused 1-desc CBV_SRV_UAV CopyDescriptorsSimple dest */
   /* Followed by 48B (uint32_t desc_bytes[12]) ONLY when has_desc != 0 */
}; /* 40B or 88B */

struct d3d12_w_desc_sub_copy_span {
   uint8_t  kind;      /* D3D12_DESC_SUB_COPY_SPAN */
   uint8_t  heap_type; /* 0..3 */
   uint16_t _pad;
   uint32_t num_descs;
   uint64_t dst_start;
   uint64_t src_start;
}; /* 24B */

#define D3D12_CL_ACTION_BATCH_MAX 64U

struct d3d12_w_cl_draw_idx_batch_hdr {
   uint64_t cl;
   uint32_t count;
   uint32_t _pad;
   /* Followed by: count x d3d12_w_gfx_pack_draw_idx (24B each) */
};

struct d3d12_w_exec_ind_item {
   uint32_t max_cmd_count;
   uint32_t _pad;
   uint64_t arg_off;
   uint64_t cnt_off;
};

struct d3d12_w_cl_exec_ind_batch_hdr {
   uint64_t cl;
   uint64_t cmd_sig;
   uint64_t arg_buf;
   uint64_t cnt_buf;
   uint32_t count;
   uint32_t _pad;
   /* Followed by: count x d3d12_w_exec_ind_item (24B each) */
};

struct d3d12_w_cl_exec_indirect {
   uint64_t cl;
   uint64_t cmd_sig;
   uint32_t max_cmd_count;
   uint32_t _pad;
   uint64_t arg_buf;
   uint64_t arg_off;
   uint64_t cnt_buf;
   uint64_t cnt_off;
};

struct d3d12_w_cl_query {
   uint64_t cl;
   uint64_t qheap;
   uint32_t type;
   uint32_t idx;
};

struct d3d12_w_cl_resolve_query {
   uint64_t cl;
   uint64_t qheap;
   uint32_t type;
   uint32_t start_idx;
   uint32_t num_queries;
   uint32_t _pad;
   uint64_t dst_buf;
   uint64_t dst_off;
};

struct d3d12_w_cl_clear_uav {
   uint64_t cl;
   uint64_t gpu_handle;
   uint64_t cpu_handle;
   uint64_t res_handle;
   uint32_t vals[4]; /* uint32 or float bits */
   uint32_t num_rects;
   uint32_t _pad;
   /* Followed by: num_rects x D3D12_RECT */
};

struct d3d12_w_cl_discard_res {
   uint64_t cl;
   uint64_t res_handle;
   uint32_t has_region;
   uint32_t num_rects;
   uint32_t first_subres;
   uint32_t num_subres;
   /* Followed by: num_rects x D3D12_RECT */
};

struct d3d12_w_cl_predication {
   uint64_t cl;
   uint64_t buf_handle;
   uint64_t aligned_off;
   uint32_t op;
   uint32_t _pad;
};

struct d3d12_w_cl_resolve_subres {
   uint64_t cl;
   uint64_t dst_res;
   uint64_t src_res;
   uint32_t dst_sub;
   uint32_t src_sub;
   uint32_t format;
   uint32_t _pad;
};

struct d3d12_w_cl_resolve_subres_rg {
   uint64_t cl;
   uint64_t dst_res;
   uint64_t src_res;
   uint32_t dst_sub;
   uint32_t src_sub;
   uint32_t dst_x;
   uint32_t dst_y;
   uint32_t has_rect;
   int32_t  rect[4];
   uint32_t format;
   uint32_t mode;
   uint32_t _pad;
};

struct d3d12_w_cl_so_targets {
   uint64_t cl;
   uint32_t start_slot;
   uint32_t num_views;
   /* Followed by: num_views x D3D12_STREAM_OUTPUT_BUFFER_VIEW (24 B each) */
};

struct d3d12_w_cl_depth_bounds { uint64_t cl; float fmin, fmax; };
struct d3d12_w_cl_depth_bias   { uint64_t cl; float bias, clamp, slope; uint32_t _pad; };
struct d3d12_w_cl_shading_rate { uint64_t cl; uint32_t rate, has_comb, c0, c1; };
struct d3d12_w_cl_dispatch_mesh { uint64_t cl; uint32_t x, y, z, _pad; };
struct d3d12_w_cl_u32_pair     { uint64_t cl; uint32_t a, b; };
struct d3d12_w_cl_copy_rtas    { uint64_t cl; uint64_t dst, src; uint32_t mode, _pad; };
struct d3d12_w_cl_emit_rtas    { uint64_t cl; uint32_t num_src, info_type; uint64_t dst_va; /* num_src x u64 src_vas */ };

#endif /* D3D12_VM_PROTO_H */
