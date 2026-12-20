/*
 * nvcuda_unix.c — Native macOS x86_64 Wine Unix-callout backend for nvcuda.dll
 *
 * Replaces the legacy loopback TCP CUDA RPC server (127.0.0.1:19570) completely.
 * Connects directly to nvgpu-brokerd via libnvgpu_compute.dylib using the same
 * Unix domain socket (/tmp/nvgpu_rtx5070.sock) and zero-copy mmap'd shared
 * memory slabs as Mesa NVK (libvulkan_nouveau.dylib).
 */

#include "nvcuda_unix.h"
#include "nvgpu_vk.h"

#include <pthread.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t NTSTATUS;
typedef NTSTATUS (*unixlib_entry_t)(void *args);

#define STATUS_SUCCESS ((NTSTATUS)0x00000000U)

/* CUDA error codes (CUresult) */
#define CU_SUCCESS                   0
#define CU_ERROR_INVALID_VALUE       1
#define CU_ERROR_OUT_OF_MEMORY       2
#define CU_ERROR_NOT_INITIALIZED     3
#define CU_ERROR_NO_DEVICE           100
#define CU_ERROR_INVALID_CONTEXT     201
#define CU_ERROR_NOT_SUPPORTED       801
#define CU_ERROR_INVALID_IMAGE       200
#define CU_ERROR_NO_BINARY_FOR_GPU   209
#define CU_ERROR_NOT_FOUND           500
#define CU_ERROR_NOT_READY           600
#define CU_ERROR_LAUNCH_FAILED       719

/* Blackwell Compute (0xCEC0) & Copy (0xCAB5) pushbuffer methods */
#define COMP_SET_SHADER_SHARED_MEMORY_WINDOW_A       0x02A0U
#define COMP_SEND_PCAS_A                             0x02B4U
#define COMP_SEND_SIGNALING_PCAS2_B                  0x02C0U
#define COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x02E4U
#define COMP_SET_SHADER_LOCAL_MEMORY_A               0x0790U
#define COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_A        0x07B0U
#define COMP_INVALIDATE_SHADER_CACHES_NO_WFI         0x1698U
#define PCAS_ACTION_PREFETCH_SCHEDULE                0x00000009U

#define CE_LAUNCH_DMA                                0x0300U
#define CE_OFFSET_IN_UPPER                           0x0400U

#define CUDA_LMEM_WINDOW                             0x729300000000ULL
#define CUDA_SMEM_WINDOW                             0x729400000000ULL
#define CUDA_QMD_SLOTS                               32U
#define CUDA_QMD_STRIDE                              512U
#define CUDA_CBUF0_STRIDE                            4096U
#define CUDA_PB_STRIDE                               256U
#define CUDA_STAGE_DEFAULT_BYTES                     (4ULL * 1024ULL * 1024ULL)

static inline uint32_t pb_hdr_incr(uint32_t subch, uint32_t mthd, uint32_t count) {
    return (1U << 29) | ((count & 0x1FFFU) << 16) | ((subch & 7U) << 13) | ((mthd >> 2) & 0xFFFU);
}

static inline uint64_t align_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static void qmd_set_bits(uint32_t *q, uint32_t hi, uint32_t lo, uint64_t val) {
    uint32_t cur = lo;
    uint32_t shift = 0;
    while (cur <= hi) {
        uint32_t word = cur >> 5;
        uint32_t wbit = cur & 31U;
        uint32_t rem  = hi - cur + 1U;
        uint32_t take = 32U - wbit;
        if (take > rem) take = rem;
        uint32_t mask = (take == 32U) ? 0xFFFFFFFFU : (((1U << take) - 1U) << wbit);
        q[word] = (q[word] & ~mask) | (((uint32_t)(val >> shift) << wbit) & mask);
        cur += take;
        shift += take;
    }
}

/* =========================================================================
 * Minimal ELF64 + CUDA Fatbin (incl. LZ4) Parser for sm_120 Cubins
 * ========================================================================= */
#define FATBIN_MAGIC            0xBA55ED50U
#define FATBIN_KIND_ELF         2U
#define FATBIN_FLAG_LZ4         0x00002000U

typedef struct __attribute__((packed)) FatbinHdr {
    uint32_t magic;
    uint16_t version;
    uint16_t header_size;
    uint64_t size;
} FatbinHdr;

typedef struct __attribute__((packed)) FatbinObjHdr {
    uint16_t kind;
    uint16_t unknown1;
    uint32_t header_size;
    uint64_t size;
    uint32_t compressed_size;
    uint32_t unknown3;
    uint16_t minor_ver;
    uint16_t major_ver;
    uint32_t sm;
    uint32_t unknown5;
    uint32_t unknown6;
    uint32_t flags;
    uint32_t unknown7;
    uint32_t unknown8;
    uint64_t uncompressed_size;
} FatbinObjHdr;

static int lz4_decompress_block(const uint8_t *src, size_t src_len,
                                uint8_t *dst, size_t dst_cap, size_t *out_len) {
    size_t sp = 0, dp = 0;
    while (sp < src_len) {
        uint8_t tok = src[sp++];
        size_t lit_len = (tok >> 4) & 0x0FU;
        if (lit_len == 15) {
            uint8_t b;
            do {
                if (sp >= src_len) return -1;
                b = src[sp++];
                lit_len += b;
            } while (b == 255);
        }
        if (sp + lit_len > src_len || dp + lit_len > dst_cap) return -1;
        memcpy(dst + dp, src + sp, lit_len);
        sp += lit_len;
        dp += lit_len;
        if (sp >= src_len) break;
        if (sp + 2 > src_len) return -1;
        uint16_t offset = (uint16_t)src[sp] | ((uint16_t)src[sp + 1] << 8);
        sp += 2;
        if (offset == 0 || offset > dp) return -1;
        size_t match_len = (tok & 0x0FU) + 4U;
        if ((tok & 0x0FU) == 15) {
            uint8_t b;
            do {
                if (sp >= src_len) return -1;
                b = src[sp++];
                match_len += b;
            } while (b == 255);
        }
        if (dp + match_len > dst_cap) return -1;
        for (size_t i = 0; i < match_len; i++) {
            dst[dp + i] = dst[dp + i - offset];
        }
        dp += match_len;
    }
    *out_len = dp;
    return 0;
}

typedef struct __attribute__((packed)) Elf64Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type, e_machine;
    uint32_t e_version;
    uint64_t e_entry, e_phoff, e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
} Elf64Ehdr;

typedef struct __attribute__((packed)) Elf64Shdr {
    uint32_t sh_name, sh_type;
    uint64_t sh_flags, sh_addr, sh_offset, sh_size;
    uint32_t sh_link, sh_info;
    uint64_t sh_addralign, sh_entsize;
} Elf64Shdr;

#define RAW_SASS_MAGIC 0x3153564EU /* "NVS1" */
typedef struct __attribute__((packed)) RawSassHdr {
    uint32_t magic;
    uint32_t num_gprs;
    uint32_t smem_size;
    uint32_t slm_size;
    uint32_t num_barriers;
    uint32_t params_offset;
    uint32_t params_size;
    uint32_t code_size;
    char     name[64];
} RawSassHdr;
_Static_assert(sizeof(RawSassHdr) == 96 && offsetof(RawSassHdr, code_size) == 28 &&
               offsetof(RawSassHdr, name) == 32, "RawSassHdr ABI");

typedef struct CudaParam { uint16_t offset, size; } CudaParam;


typedef struct CudaFunc {
    uint64_t id;
    char     name[256];
    uint64_t code_pa;
    uint64_t code_va;
    uint64_t code_alloc_sz;
    uint32_t code_size;
    uint32_t num_gprs;
    uint32_t smem_size;
    uint32_t slm_size;
    uint32_t num_barriers;
    uint32_t params_offset;
    uint32_t params_size;
    uint16_t param_count;
    CudaParam *params;
    uint64_t cbuf2_va;
    uint32_t cbuf2_size;
} CudaFunc;

typedef struct CudaModule {
    uint64_t   id;
    CudaFunc  *funcs;
    uint32_t   func_count;
    uint64_t   const_pa;
    uint64_t   const_va;
    uint64_t   const_sz;
} CudaModule;

typedef struct CudaAlloc {
    uint64_t gpu_va;
    uint64_t vram_pa;
    uint64_t size, alloc_size;
} CudaAlloc;

typedef struct HostAlloc {
    struct HostAlloc *next;
    uint8_t *cpu;
    uint64_t iova, va, size, alloc_size;
    uint32_t flags;
} HostAlloc;

typedef struct CudaStream {
    uint64_t        id;
    NVGPUVkChannel *chan;
    bool            nonblocking;
    bool            has_lmem;
    uint64_t        lmem_pa;
    uint64_t        lmem_va;
    uint64_t        lmem_sz;
    uint64_t        ring_iova;
    uint64_t        ring_va;
    uint8_t        *ring_cpu;
    uint64_t        ring_sz;
    uint32_t        ring_slot;
    uint64_t        last_seq;
    NVGPUVkSem      sem;
} CudaStream;

typedef struct CudaEvent {
    uint64_t   id;
    NVGPUVkSem sem;
    uint64_t   target_val;
    NVGPUVkSem timestamp;
    bool       timing;
    bool       recorded;
} CudaEvent;

typedef struct CudaState {
    NVGPUContext   *ctx;
    bool            inited;
    uint64_t        id;
    struct CudaState *next;
    int             async_error;
    HostAlloc      *hosts;
    CudaAlloc      *allocs;
    uint32_t        alloc_cnt, alloc_cap;
    CudaModule     *mods;
    uint32_t        mod_cnt, mod_cap;
    CudaStream     *streams;
    uint32_t        stream_cnt, stream_cap;
    CudaEvent      *events;
    uint32_t        event_cnt, event_cap;
    /* Persistent zero-copy mmap'd GART staging buffer for pageable H2D/D2H and module uploads */
    uint64_t        stage_iova;
    uint64_t        stage_va;
    uint8_t        *stage_cpu;
    uint64_t        stage_sz;
} CudaState;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
/* The PE critical section serializes SELECT followed by the resource call.
 * Contexts own disjoint resources and share the process GPU connection. */
static CudaState g_root;
static CudaState *active = &g_root;
static uint64_t next_handle = 100;
#define g_cc (*active)

static int sync_all_locked(void) {
    int status = CU_SUCCESS;
    for (uint32_t i = 0; i < g_cc.stream_cnt; ++i)
        if (nvgpu_vk_chan_sync(g_cc.ctx, g_cc.streams[i].chan, 10000))
            status = CU_ERROR_LAUNCH_FAILED;
    if (status) g_cc.async_error = status;
    return status;
}

static HostAlloc *find_host(uint64_t addr, uint64_t size) {
    for (HostAlloc *h = g_cc.hosts; h; h = h->next) {
        uint64_t start = (uintptr_t)h->cpu;
        if (addr >= start && addr - start < h->size && size <= h->size - (addr - start))
            return h;
    }
    return NULL;
}

static bool owns_range(uint64_t va, uint64_t size) {
    if (!size) return true;
    for (HostAlloc *h = g_cc.hosts; h; h = h->next)
        if ((h->flags & 2) && va >= h->va && size <= h->size && va - h->va <= h->size - size)
            return true;
    for (uint32_t i = 0; i < g_cc.alloc_cnt; ++i) {
        const CudaAlloc *a = &g_cc.allocs[i];
        if (va >= a->gpu_va && size <= a->size && va - a->gpu_va <= a->size - size)
            return true;
    }
    return false;
}

static int cuda_alloc_vram_va(uint64_t size, uint64_t align,
                              uint64_t *out_pa, uint64_t *out_va, uint64_t *out_sz) {
    uint64_t al = align < 65536ULL ? 65536ULL : align_u64(align, 65536ULL);
    if (!size || size > UINT64_MAX - 65535) return -1;
    uint64_t sz = align_u64(size, 65536ULL);
    uint64_t pa = 0, va = 0;
    if (nvgpu_vk_alloc_vram(g_cc.ctx, sz, al, &pa) != 0) return -1;
    if (nvgpu_vk_va_alloc(g_cc.ctx, sz, al, 0ULL, false, &va) != 0) {
        nvgpu_vk_free_vram(g_cc.ctx, pa, sz);
        return -1;
    }
    if (nvgpu_vk_va_bind(g_cc.ctx, va, pa, sz, false, 0, true) != 0) {
        nvgpu_vk_va_free(g_cc.ctx, va, sz);
        nvgpu_vk_free_vram(g_cc.ctx, pa, sz);
        return -1;
    }
    *out_pa = pa;
    *out_va = va;
    *out_sz = sz;
    return 0;
}

static int cuda_alloc_gart_va(uint64_t size,
                              uint64_t *out_iova, uint64_t *out_va, uint8_t **out_cpu, uint64_t *out_sz) {
    if (!size || size > UINT64_MAX - 65535) return -1;
    uint64_t sz = align_u64(size, 65536ULL);
    uint64_t iova = 0, va = 0;
    void *cpu = NULL;
    if (nvgpu_vk_alloc_gart(g_cc.ctx, sz, 65536ULL, &iova, &cpu) != 0) return -1;
    if (nvgpu_vk_va_alloc(g_cc.ctx, sz, 65536ULL, 0ULL, false, &va) != 0) {
        nvgpu_vk_free_gart(g_cc.ctx, iova, sz);
        return -1;
    }
    if (nvgpu_vk_va_bind(g_cc.ctx, va, iova, sz, true, 0, true) != 0) {
        nvgpu_vk_va_free(g_cc.ctx, va, sz);
        nvgpu_vk_free_gart(g_cc.ctx, iova, sz);
        return -1;
    }
    *out_iova = iova;
    *out_va   = va;
    *out_cpu  = (uint8_t *)cpu;
    *out_sz   = sz;
    return 0;
}

static void cuda_free_vram_va(uint64_t pa, uint64_t va, uint64_t sz) {
    if (!g_cc.ctx || (!va && !pa)) return;
    if (va) {
        nvgpu_vk_va_unbind(g_cc.ctx, va, sz, false, true);
        nvgpu_vk_va_free(g_cc.ctx, va, sz);
    }
    if (pa) nvgpu_vk_free_vram(g_cc.ctx, pa, sz);
}

static void cuda_free_gart_va(uint64_t iova, uint64_t va, uint64_t sz) {
    if (!g_cc.ctx || (!va && !iova)) return;
    if (va) {
        nvgpu_vk_va_unbind(g_cc.ctx, va, sz, false, true);
        nvgpu_vk_va_free(g_cc.ctx, va, sz);
    }
    if (iova) nvgpu_vk_free_gart(g_cc.ctx, iova, sz);
}

static int cuda_ensure_stage_locked(void) {
    if (g_cc.stage_cpu && g_cc.stage_sz > 0) return 0;
    return cuda_alloc_gart_va(CUDA_STAGE_DEFAULT_BYTES,
                              &g_cc.stage_iova, &g_cc.stage_va, &g_cc.stage_cpu, &g_cc.stage_sz);
}

static int cuda_init_stream_locked(uint64_t forced_id, CudaStream **out_st) {
    if (g_cc.stream_cnt == g_cc.stream_cap) {
        uint32_t nc = g_cc.stream_cap ? g_cc.stream_cap * 2U : 8U;
        CudaStream *ns = (CudaStream *)realloc(g_cc.streams, nc * sizeof(*ns));
        if (!ns) return -1;
        g_cc.streams = ns;
        g_cc.stream_cap = nc;
    }
    CudaStream *s = &g_cc.streams[g_cc.stream_cnt];
    memset(s, 0, sizeof(*s));
    s->id = forced_id;

    if (nvgpu_vk_chan_create(g_cc.ctx,
                             NVGPU_VK_ENG_COMPUTE | NVGPU_VK_ENG_COPY | NVGPU_VK_ENG_M2MF,
                             &s->chan) != 0) {
        return -1;
    }
    if (nvgpu_vk_sem_alloc(g_cc.ctx, 0ULL, &s->sem) != 0) {
        nvgpu_vk_chan_destroy(g_cc.ctx, s->chan);
        return -1;
    }
    uint64_t ring_bytes = CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE + CUDA_PB_STRIDE);
    if (cuda_alloc_gart_va(ring_bytes, &s->ring_iova, &s->ring_va, &s->ring_cpu, &s->ring_sz) != 0) {
        nvgpu_vk_sem_free(g_cc.ctx, s->sem.id);
        nvgpu_vk_chan_destroy(g_cc.ctx, s->chan);
        return -1;
    }
    memset(s->ring_cpu, 0, s->ring_sz);

    /* Allocate per-TPC Shader Local Memory (SLM) & bind 0xCEC0 windows */
    NVGPUVkDeviceInfo di;
    nvgpu_vk_get_info(g_cc.ctx, &di);
    uint64_t tpc = di.tpc_count ? di.tpc_count : 24U;
    uint64_t lmem_per_tpc = 256ULL * 1024ULL;
    if (cuda_alloc_vram_va(lmem_per_tpc * tpc, 65536ULL, &s->lmem_pa, &s->lmem_va, &s->lmem_sz) == 0) {
        s->has_lmem = true;
        uint32_t *pb = (uint32_t *)s->ring_cpu;
        uint32_t n = 0;
        pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2);
        pb[n++] = (uint32_t)(CUDA_LMEM_WINDOW >> 32);
        pb[n++] = (uint32_t)(CUDA_LMEM_WINDOW & 0xFFFFFFFFULL);
        pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2);
        pb[n++] = (uint32_t)(CUDA_SMEM_WINDOW >> 32);
        pb[n++] = (uint32_t)(CUDA_SMEM_WINDOW & 0xFFFFFFFFULL);
        pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_LOCAL_MEMORY_A, 2);
        pb[n++] = (uint32_t)(s->lmem_va >> 32);
        pb[n++] = (uint32_t)(s->lmem_va & 0xFFFFFFFFULL);
        pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3);
        pb[n++] = (uint32_t)(lmem_per_tpc >> 32);
        pb[n++] = (uint32_t)(lmem_per_tpc & 0xFFFFFFFFULL);
        pb[n++] = 0xFFU;
        NVGPUGpfifoEntry e = { .addr = s->ring_va, .size_bytes = n * 4U, .no_prefetch = false };
        NVGPUVkSemOp sig = { .sem_id = s->sem.id, .value = ++s->last_seq };
        if (nvgpu_vk_chan_submit(g_cc.ctx, s->chan, NULL, 0, &e, 1, &sig, 1) ||
            nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 3000)) goto failed;
    } else goto failed;

    g_cc.stream_cnt++;
    if (out_st) *out_st = s;
    return 0;
failed:
    nvgpu_vk_chan_destroy(g_cc.ctx, s->chan);
    nvgpu_vk_sem_free(g_cc.ctx, s->sem.id);
    if (s->has_lmem) cuda_free_vram_va(s->lmem_pa, s->lmem_va, s->lmem_sz);
    cuda_free_gart_va(s->ring_iova, s->ring_va, s->ring_sz);
    return -1;
}

static CudaStream *cuda_get_stream_locked(uint64_t stream_id) {
    for (uint32_t i = 0; i < g_cc.stream_cnt; ++i)
        if (g_cc.streams[i].id == stream_id) return &g_cc.streams[i];
    CudaStream *s = NULL;
    if (!stream_id && !cuda_init_stream_locked(0, &s)) return s;
    return NULL;
}

/* Never overwrite a QMD, parameter bank or pushbuffer still visible to the GPU. */
static int reserve_slot(CudaStream *s, uint32_t *slot) {
    if (s->ring_slot == CUDA_QMD_SLOTS) {
        if (nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 10000)) return -1;
        s->ring_slot = 0;
    }
    *slot = s->ring_slot++;
    return 0;
}

/* Preserve legacy default-stream ordering. Nonblocking streams opt out. */
static int order_stream(CudaStream *s) {
    if (s->nonblocking) return 0;
    for (uint32_t i = 0; i < g_cc.stream_cnt; ++i) {
        CudaStream *other = &g_cc.streams[i];
        if (other == s || other->nonblocking || (other->id && s->id) || !other->last_seq)
            continue;
        NVGPUVkSemOp wait = { .sem_id = other->sem.id, .value = other->last_seq };
        if (nvgpu_vk_chan_submit(g_cc.ctx, s->chan, &wait, 1, NULL, 0, NULL, 0)) return -1;
    }
    return 0;
}

static int submit_entry(CudaStream *s, const NVGPUGpfifoEntry *entry, NVGPUVkSemOp *extra) {
    if (order_stream(s)) return -1;
    NVGPUVkSemOp sigs[2] = {{ .sem_id = s->sem.id, .value = s->last_seq + 1 }};
    if (extra) sigs[1] = *extra;
    __sync_synchronize();
    int rc = nvgpu_vk_chan_submit(g_cc.ctx, s->chan, NULL, 0, entry, entry ? 1 : 0,
                                  sigs, extra ? 2 : 1);
    if (!rc) ++s->last_seq;
    return rc;
}

static CudaEvent *cuda_find_event_locked(uint64_t id) {
    for (uint32_t i = 0; i < g_cc.event_cnt; i++) {
        if (g_cc.events[i].id == id) return &g_cc.events[i];
    }
    return NULL;
}

static CudaFunc *cuda_find_func_locked(uint64_t id) {
    for (uint32_t i = 0; i < g_cc.mod_cnt; i++) {
        CudaModule *m = &g_cc.mods[i];
        for (uint32_t j = 0; j < m->func_count; j++) {
            if (m->funcs[j].id == id) return &m->funcs[j];
        }
    }
    return NULL;
}

static int submit_ce_batch(CudaStream *s, uint64_t dst_va, uint64_t src_va, uint64_t bytes) {
    uint32_t slot;
    if (reserve_slot(s, &slot)) return -1;
    uint64_t pb_off = CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE) + (uint64_t)slot * CUDA_PB_STRIDE;
    uint32_t *pb = (uint32_t *)(s->ring_cpu + pb_off);
    uint64_t pb_va = s->ring_va + pb_off;
    uint32_t n = 0;

    uint64_t rem = bytes, cur_dst = dst_va, cur_src = src_va;
    while (rem > 0 && n + 12U <= CUDA_PB_STRIDE / 4U) {
        uint32_t chunk = (rem > 0x10000000ULL) ? 0x10000000U : (uint32_t)rem;
        pb[n++] = pb_hdr_incr(4, CE_OFFSET_IN_UPPER, 8);
        pb[n++] = (uint32_t)(cur_src >> 32);
        pb[n++] = (uint32_t)(cur_src & 0xFFFFFFFFULL);
        pb[n++] = (uint32_t)(cur_dst >> 32);
        pb[n++] = (uint32_t)(cur_dst & 0xFFFFFFFFULL);
        pb[n++] = chunk;
        pb[n++] = chunk;
        pb[n++] = chunk;
        pb[n++] = 1U;
        pb[n++] = pb_hdr_incr(4, CE_LAUNCH_DMA, 1);
        /* DATA_TRANSFER_TYPE_NON_PIPELINED(2) | SRC_MEMORY_LAYOUT_PITCH(1<<7) | DST_MEMORY_LAYOUT_PITCH(1<<8) | FLUSH_ENABLE(1<<2) */
        pb[n++] = 2U | (1U << 2) | (1U << 7) | (1U << 8);
        cur_src += chunk;
        cur_dst += chunk;
        rem -= chunk;
    }

    NVGPUGpfifoEntry e = { .addr = pb_va, .size_bytes = n * 4U, .no_prefetch = false };
    return submit_entry(s, &e, NULL);
}

static int cuda_submit_ce_copy_locked(CudaStream *s, uint64_t dst, uint64_t src, uint64_t bytes) {
    /* A PB can hold five copy commands. Emit more PBs for larger ranges. */
    while (bytes) {
        uint64_t count = bytes > 5ULL * 0x10000000 ? 5ULL * 0x10000000 : bytes;
        if (submit_ce_batch(s, dst, src, count)) return -1;
        dst += count;
        src += count;
        bytes -= count;
    }
    return 0;
}

/* Upload bytes to GPU VRAM VA via zero-copy GART staging + 0xCAB5 CE DMA (broker-safe, no BAR0 PRAMIN). */
static int cuda_upload_vram_locked(uint64_t dst_va, const void *src, uint64_t size) {
    if (size == 0) return 0;
    CudaStream *s = cuda_get_stream_locked(0ULL);
    if (!s || cuda_ensure_stage_locked() != 0) return -1;
    const uint8_t *p = (const uint8_t *)src;
    uint64_t off = 0;
    while (off < size) {
        uint64_t chunk = size - off;
        if (chunk > g_cc.stage_sz) chunk = g_cc.stage_sz;
        memcpy(g_cc.stage_cpu, p + off, (size_t)chunk);
        __sync_synchronize();
        if (cuda_submit_ce_copy_locked(s, dst_va + off, g_cc.stage_va, chunk) != 0 ||
            nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 5000) != 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

static void cuda_build_qmd_v5(uint32_t *q, const CudaFunc *f,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t bx, uint32_t by, uint32_t bz,
                              uint32_t dyn_smem,
                              uint64_t cbuf0_va, uint32_t cbuf0_aligned) {
    uint32_t smem = (uint32_t)align_u64(f->smem_size + dyn_smem, 128U);
    uint32_t smem_conf_kb = (smem > 16U * 1024U) ? 100U : (smem > 0U ? 64U : 32U);
    uint32_t smem_cfg = (smem_conf_kb * 1024U) / 4096U + 1U;
    uint32_t prefetch_sz = (f->code_size + 255U) >> 8;
    if (prefetch_sz == 0) prefetch_sz = 1U;
    if (prefetch_sz > 0x1FFU) prefetch_sz = 0x1FFU;

    memset(q, 0, 384U);
    qmd_set_bits(q, 149, 144, 0x3FU);
    qmd_set_bits(q, 153, 151, 2U);
    qmd_set_bits(q, 455, 448, 0xC0U); /* sm_120 */
    qmd_set_bits(q, 456, 456, 1U);
    qmd_set_bits(q, 457, 457, 1U);
    qmd_set_bits(q, 471, 468, 5U);    /* QMD v5.0 */
    qmd_set_bits(q, 472, 472, 1U);
    qmd_set_bits(q, 473, 473, 1U);
    qmd_set_bits(q, 474, 474, 1U);
    qmd_set_bits(q, 475, 475, 1U);
    qmd_set_bits(q, 476, 476, 1U);
    qmd_set_bits(q, 477, 477, 1U);
    qmd_set_bits(q, 625, 624, 1U);

    uint64_t prog_sh4 = f->code_va >> 4;
    uint64_t prog_sh8 = f->code_va >> 8;
    qmd_set_bits(q, 1055, 1024, prog_sh4 & 0xFFFFFFFFULL);
    qmd_set_bits(q, 1076, 1056, (prog_sh4 >> 32) & 0x1FFFFFULL);
    qmd_set_bits(q, 1085, 1077, prefetch_sz);
    qmd_set_bits(q, 1919, 1888, prog_sh8 & 0xFFFFFFFFULL);
    qmd_set_bits(q, 1936, 1920, (prog_sh8 >> 32) & 0x1FFFFULL);

    qmd_set_bits(q, 1103, 1088, bx);
    qmd_set_bits(q, 1119, 1104, by);
    qmd_set_bits(q, 1127, 1120, bz);
    qmd_set_bits(q, 1136, 1128, f->num_gprs ? f->num_gprs : 32U);
    qmd_set_bits(q, 1141, 1137, f->num_barriers);
    qmd_set_bits(q, 1162, 1152, smem >> 7);
    qmd_set_bits(q, 1168, 1163, smem_cfg);
    qmd_set_bits(q, 1174, 1169, 0x1AU);
    qmd_set_bits(q, 1180, 1175, smem_cfg);
    qmd_set_bits(q, 1199, 1184, align_u64(f->slm_size, 16) >> 4);

    qmd_set_bits(q, 1279, 1248, gx);
    qmd_set_bits(q, 1295, 1280, gy);
    qmd_set_bits(q, 1327, 1312, gz);

    uint64_t cb0_sh6 = cbuf0_va >> 6;
    qmd_set_bits(q, 1375, 1344, cb0_sh6 & 0xFFFFFFFFULL);
    qmd_set_bits(q, 1394, 1376, (cb0_sh6 >> 32) & 0x7FFFFULL);
    qmd_set_bits(q, 1407, 1395, cbuf0_aligned >> 4);
    qmd_set_bits(q, 1856, 1856, 1U);
    qmd_set_bits(q, 1859, 1859, 1U);

    if (f->cbuf2_va && f->cbuf2_size) {
        uint64_t cb2_sh6 = f->cbuf2_va >> 6;
        uint32_t cb2_al = (uint32_t)align_u64(f->cbuf2_size, 16U);
        qmd_set_bits(q, 1503, 1472, cb2_sh6 & 0xFFFFFFFFULL);
        qmd_set_bits(q, 1522, 1504, (cb2_sh6 >> 32) & 0x7FFFFULL);
        qmd_set_bits(q, 1535, 1523, cb2_al >> 4);
        qmd_set_bits(q, 1858, 1858, 1U);
    }
}

static void release_module(CudaModule *m) {
    for (uint32_t j = 0; j < m->func_count; ++j) {
        CudaFunc *f = &m->funcs[j];
        cuda_free_vram_va(f->code_pa, f->code_va, f->code_alloc_sz);
        free(f->params);
    }
    free(m->funcs);
    if (m->const_pa) cuda_free_vram_va(m->const_pa, m->const_va, m->const_sz);
}

static int parse_nvinfo(CudaFunc *f, const uint8_t *p, size_t n) {
    while (n) {
        if (n < 4) return CU_ERROR_INVALID_IMAGE;
        uint8_t fmt = p[0], tag = p[1];
        uint16_t val;
        memcpy(&val, p + 2, 2);
        p += 4;
        n -= 4;
        if (fmt == 2 && tag == 0x4c) f->num_barriers = val & 0xff;
        if ((tag == 10 && (fmt != 4 || val != 8)) ||
            (tag == 23 && (fmt != 4 || val != 12))) return CU_ERROR_INVALID_IMAGE;
        if (fmt != 4) continue;
        if (val > n) return CU_ERROR_INVALID_IMAGE;
        if (tag == 10 && val >= 8) {
            f->params_offset = p[4] | ((uint32_t)p[5] << 8);
            f->params_size = p[6] | ((uint32_t)p[7] << 8);
        } else if (tag == 23 && val >= 12) {
            /* EIATTR_KPARAM_INFO. Records often arrive in reverse order. */
            uint16_t ordinal, offset;
            uint32_t packed;
            memcpy(&ordinal, p + 4, 2);
            memcpy(&offset, p + 6, 2);
            memcpy(&packed, p + 8, 4);
            uint32_t bytes = packed >> 18;
            if (!bytes || ordinal >= CUDA_CBUF0_STRIDE) return CU_ERROR_INVALID_IMAGE;
            if (ordinal >= f->param_count) {
                CudaParam *v = realloc(f->params, (ordinal + 1) * sizeof(*v));
                if (!v) return CU_ERROR_OUT_OF_MEMORY;
                memset(v + f->param_count, 0, (ordinal + 1 - f->param_count) * sizeof(*v));
                f->params = v;
                f->param_count = ordinal + 1;
            }
            if (f->params[ordinal].size) return CU_ERROR_INVALID_IMAGE;
            f->params[ordinal] = (CudaParam){offset, (uint16_t)bytes};
        } else if (tag == 30 && val >= 4) {
            memcpy(&f->slm_size, p, 4);
        }
        p += val;
        n -= val;
    }
    if (f->params_offset > CUDA_CBUF0_STRIDE ||
        f->params_size > CUDA_CBUF0_STRIDE - f->params_offset) return CU_ERROR_NOT_SUPPORTED;
    for (uint32_t i = 0; i < f->param_count; ++i) {
        CudaParam p = f->params[i];
        if (!p.size || p.offset + p.size > f->params_size) return CU_ERROR_INVALID_IMAGE;
        if (i && f->params[i-1].offset + f->params[i-1].size > p.offset)
            return CU_ERROR_INVALID_IMAGE;
    }
    return CU_SUCCESS;
}

static int pack_params(const CudaFunc *f, const nvgpu_cuda_launch_args *a, uint8_t *dst) {
    const void *input = (const void *)(uintptr_t)a->params_ptr;
    if (!a->pointer_array) {
        if (a->params_size != f->params_size || (a->params_size && !input))
            return CU_ERROR_INVALID_VALUE;
        if (a->params_size) memcpy(dst, input, a->params_size);
        return CU_SUCCESS;
    }
    if (!input) return CU_ERROR_INVALID_VALUE;
    if (f->params_size && !f->param_count) return CU_ERROR_NOT_SUPPORTED;
    const void *const *args = input;
    for (uint32_t i = 0; i < f->param_count; ++i) {
        if (!args[i]) return CU_ERROR_INVALID_VALUE;
        memcpy(dst + f->params[i].offset, args[i], f->params[i].size);
    }
    return CU_SUCCESS;
}

static int cuda_load_module_data_locked(const uint8_t *data, size_t size, uint64_t *out_mod_id) {
    if (!data || size < 16) return CU_ERROR_INVALID_IMAGE;

    uint8_t *decomp = NULL;
    const uint8_t *img = data;
    size_t img_sz = size;

    /* 1. Unwrap CUDA fatbin if present (incl. LZ4 decompression) */
    if (size >= sizeof(FatbinHdr) && ((const FatbinHdr *)data)->magic == FATBIN_MAGIC) {
        const FatbinHdr *fh = (const FatbinHdr *)data;
        if (fh->header_size < sizeof(*fh) || fh->header_size > size ||
            fh->size > size - fh->header_size) return CU_ERROR_INVALID_IMAGE;
        const uint8_t *p = data + fh->header_size;
        const uint8_t *end = data + (fh->header_size + fh->size < size ? fh->header_size + fh->size : size);
        bool found = false;
        while ((size_t)(end - p) >= sizeof(FatbinObjHdr)) {
            const FatbinObjHdr *oh = (const FatbinObjHdr *)p;
            if (oh->header_size < sizeof(*oh) || oh->header_size > (size_t)(end - p) ||
                oh->size > (size_t)(end - p) - oh->header_size || oh->compressed_size > oh->size) break;
            const uint8_t *payload = p + oh->header_size;
            if (oh->kind == FATBIN_KIND_ELF && oh->sm == 120U) {
                if ((oh->flags & FATBIN_FLAG_LZ4) && oh->uncompressed_size > 0 && oh->uncompressed_size < (64ULL << 20)) {
                    decomp = (uint8_t *)malloc((size_t)oh->uncompressed_size);
                    size_t out_n = 0;
                    if (decomp && lz4_decompress_block(payload, oh->compressed_size ? oh->compressed_size : (size_t)oh->size,
                                                       decomp, (size_t)oh->uncompressed_size, &out_n) == 0) {
                        img = decomp;
                        img_sz = out_n;
                        found = true;
                        break;
                    }
                    free(decomp);
                    decomp = NULL;
                } else {
                    img = payload;
                    img_sz = (size_t)oh->size;
                    found = true;
                    break;
                }
            }
            p += oh->header_size + oh->size;
        }
        if (!found) return CU_ERROR_NO_BINARY_FOR_GPU;
    }

    CudaModule mod;
    memset(&mod, 0, sizeof(mod));
    mod.id = ++next_handle;

    /* 2. Fast path: raw SASS container ("NVS1") for direct sm_120 kernels */
    if (img_sz >= sizeof(RawSassHdr) && ((const RawSassHdr *)img)->magic == RAW_SASS_MAGIC) {
        const RawSassHdr *rh = (const RawSassHdr *)img;
        if (!rh->code_size || rh->code_size % 16 || rh->params_offset > CUDA_CBUF0_STRIDE ||
            rh->params_size > CUDA_CBUF0_STRIDE - rh->params_offset ||
            sizeof(RawSassHdr) + rh->code_size > img_sz) { free(decomp); return CU_ERROR_INVALID_IMAGE; }
        CudaFunc *f = (CudaFunc *)calloc(1, sizeof(*f));
        if (!f) { free(decomp); return CU_ERROR_OUT_OF_MEMORY; }
        f->id = ++next_handle;
        snprintf(f->name, sizeof(f->name), "%.*s", 63, rh->name);
        f->code_size = rh->code_size;
        f->num_gprs = rh->num_gprs ? rh->num_gprs : 32U;
        f->smem_size = rh->smem_size;
        f->slm_size = rh->slm_size;
        f->num_barriers = rh->num_barriers;
        f->params_offset = rh->params_offset;
        f->params_size = rh->params_size;

        if (cuda_alloc_vram_va(f->code_size + 4096U, 65536ULL, &f->code_pa, &f->code_va, &f->code_alloc_sz) != 0) {
            free(f); free(decomp); return CU_ERROR_OUT_OF_MEMORY;
        }
        if (cuda_upload_vram_locked(f->code_va, img + sizeof(RawSassHdr), f->code_size) != 0) {
            cuda_free_vram_va(f->code_pa, f->code_va, f->code_alloc_sz);
            free(f); free(decomp); return CU_ERROR_LAUNCH_FAILED;
        }
        mod.funcs = f;
        mod.func_count = 1;
        free(decomp);
        goto store_mod;
    }

    /* 3. ELF64 CUDA cubin loader (.text.<sym>, .nv.info.<sym>) */
    if (img_sz < sizeof(Elf64Ehdr) || memcmp(img, "\x7f""ELF", 4) != 0) {
        free(decomp);
        return CU_ERROR_INVALID_IMAGE;
    }
    const Elf64Ehdr *eh = (const Elf64Ehdr *)img;
    if (eh->e_machine != 190 || eh->e_ident[4] != 2 || eh->e_ident[5] != 1 ||
        eh->e_shentsize != sizeof(Elf64Shdr) || eh->e_shstrndx >= eh->e_shnum ||
        eh->e_shoff > img_sz || eh->e_shnum > (img_sz - eh->e_shoff) / sizeof(Elf64Shdr)) {
        free(decomp);
        return CU_ERROR_INVALID_IMAGE;
    }
    unsigned sm = (eh->e_flags >> (eh->e_ident[7] >= 0x41 ? 8 : 16)) & 0xff;
    if (sm != 120) { free(decomp); return CU_ERROR_NO_BINARY_FOR_GPU; }
    const Elf64Shdr *shdrs = (const Elf64Shdr *)(img + eh->e_shoff);
    const Elf64Shdr *str = &shdrs[eh->e_shstrndx];
    if (str->sh_type != 3 || str->sh_offset > img_sz || str->sh_size > img_sz - str->sh_offset) {
        free(decomp);
        return CU_ERROR_INVALID_IMAGE;
    }
    const char *shstr = (const char *)img + str->sh_offset;
    for (uint16_t i = 0; i < eh->e_shnum; ++i) {
        const Elf64Shdr *sh = &shdrs[i];
        if (sh->sh_name >= str->sh_size || !memchr(shstr + sh->sh_name, 0, str->sh_size - sh->sh_name) ||
            (sh->sh_type != 8 && (sh->sh_offset > img_sz || sh->sh_size > img_sz - sh->sh_offset))) {
            free(decomp);
            return CU_ERROR_INVALID_IMAGE;
        }
        if ((sh->sh_type == 4 || sh->sh_type == 9) && sh->sh_size &&
            sh->sh_info < eh->e_shnum && (shdrs[sh->sh_info].sh_flags & 2)) {
            free(decomp);
            return CU_ERROR_NOT_SUPPORTED; /* no relocation/linker support */
        }
    }

    uint32_t max_funcs = 0;
    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        const char *sn = shstr + shdrs[i].sh_name;
        if (strncmp(sn, ".text.", 6) == 0 && shdrs[i].sh_size > 0) max_funcs++;
    }
    if (max_funcs == 0) { free(decomp); return CU_ERROR_NO_BINARY_FOR_GPU; }

    mod.funcs = (CudaFunc *)calloc(max_funcs, sizeof(CudaFunc));
    if (!mod.funcs) { free(decomp); return CU_ERROR_OUT_OF_MEMORY; }

    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        const char *sn = shstr + shdrs[i].sh_name;
        if (strncmp(sn, ".text.", 6) != 0 || shdrs[i].sh_size == 0) continue;
        if (shdrs[i].sh_type != 1 || shdrs[i].sh_size % 16 || strlen(sn + 6) >= 256) {
            release_module(&mod); free(decomp); return CU_ERROR_INVALID_IMAGE;
        }

        CudaFunc *f = &mod.funcs[mod.func_count++];
        f->id = ++next_handle;
        snprintf(f->name, sizeof(f->name), "%s", sn + 6);
        f->code_size = (uint32_t)shdrs[i].sh_size;
        f->num_gprs  = (shdrs[i].sh_info >> 24) & 0xFFU;
        if (f->num_gprs == 0) f->num_gprs = 32U;
        f->params_offset = 0x160U;

        f->num_barriers = (shdrs[i].sh_flags >> 20) & 15;
        const Elf64Shdr *cb2 = NULL;
        int st = CU_SUCCESS;
        for (uint16_t j = 0; j < eh->e_shnum; ++j) {
            const Elf64Shdr *sh = &shdrs[j];
            const char *section = shstr + sh->sh_name;
            if (!strncmp(section, ".nv.shared.", 11) && !strcmp(section + 11, f->name)) {
                if (sh->sh_size > 99 * 1024) { st = CU_ERROR_NOT_SUPPORTED; break; }
                f->smem_size = (uint32_t)sh->sh_size;
            } else if (sh->sh_type != 8) {
                if (!strncmp(section, ".nv.info.", 9) && !strcmp(section + 9, f->name)) {
                    st = parse_nvinfo(f, img + sh->sh_offset, sh->sh_size);
                    if (st) break;
                } else if ((!strncmp(section, ".nv.constant2.", 14) && !strcmp(section + 14, f->name)) ||
                           (!cb2 && !strcmp(section, ".nv.constant2"))) cb2 = sh;
            }
        }
        if (cb2 && cb2->sh_size > 65536) st = CU_ERROR_NOT_SUPPORTED;
        if (st) { release_module(&mod); free(decomp); return st; }
        uint64_t cb2_off = align_u64(f->code_size + 4096ULL, 256);
        f->cbuf2_size = cb2 ? (uint32_t)cb2->sh_size : 0;
        if (cuda_alloc_vram_va(cb2_off + f->cbuf2_size, 65536ULL, &f->code_pa,
                               &f->code_va, &f->code_alloc_sz) != 0) {
            release_module(&mod); free(decomp); return CU_ERROR_OUT_OF_MEMORY;
        }
        if (cb2) f->cbuf2_va = f->code_va + cb2_off;
        if (cuda_upload_vram_locked(f->code_va, img + shdrs[i].sh_offset, f->code_size) ||
            (cb2 && cuda_upload_vram_locked(f->cbuf2_va, img + cb2->sh_offset, f->cbuf2_size))) {
            release_module(&mod); free(decomp); return CU_ERROR_LAUNCH_FAILED;
        }
    }
    free(decomp);

store_mod:
    if (g_cc.mod_cnt == g_cc.mod_cap) {
        uint32_t nc = g_cc.mod_cap ? g_cc.mod_cap * 2U : 8U;
        CudaModule *nm = (CudaModule *)realloc(g_cc.mods, nc * sizeof(*nm));
        if (!nm) { release_module(&mod); return CU_ERROR_OUT_OF_MEMORY; }
        g_cc.mods = nm;
        g_cc.mod_cap = nc;
    }
    g_cc.mods[g_cc.mod_cnt++] = mod;
    *out_mod_id = mod.id;
    return CU_SUCCESS;
}

static void cuda_shutdown_locked(void) {
    if (!g_cc.inited && !g_cc.ctx) return;

    for (uint32_t i = 0; i < g_cc.stream_cnt; i++) {
        CudaStream *s = &g_cc.streams[i];
        if (s->chan) {
            nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 2000);
            nvgpu_vk_chan_destroy(g_cc.ctx, s->chan);
        }
        nvgpu_vk_sem_free(g_cc.ctx, s->sem.id);
        if (s->has_lmem) cuda_free_vram_va(s->lmem_pa, s->lmem_va, s->lmem_sz);
        if (s->ring_iova) cuda_free_gart_va(s->ring_iova, s->ring_va, s->ring_sz);
    }
    free(g_cc.streams);
    g_cc.streams = NULL; g_cc.stream_cnt = 0; g_cc.stream_cap = 0;

    for (uint32_t i = 0; i < g_cc.event_cnt; i++) {
        if (g_cc.events[i].timing) nvgpu_vk_sem_free(g_cc.ctx, g_cc.events[i].timestamp.id);
        nvgpu_vk_sem_free(g_cc.ctx, g_cc.events[i].sem.id);
    }
    free(g_cc.events);
    g_cc.events = NULL; g_cc.event_cnt = 0; g_cc.event_cap = 0;

    for (uint32_t i = 0; i < g_cc.mod_cnt; i++) {
        release_module(&g_cc.mods[i]);
    }
    free(g_cc.mods);
    g_cc.mods = NULL; g_cc.mod_cnt = 0; g_cc.mod_cap = 0;

    for (uint32_t i = 0; i < g_cc.alloc_cnt; i++) {
        cuda_free_vram_va(g_cc.allocs[i].vram_pa, g_cc.allocs[i].gpu_va, g_cc.allocs[i].alloc_size);
    }
    while (g_cc.hosts) {
        HostAlloc *h = g_cc.hosts;
        g_cc.hosts = h->next;
        cuda_free_gart_va(h->iova, h->va, h->alloc_size);
        free(h);
    }
    free(g_cc.allocs);
    g_cc.allocs = NULL; g_cc.alloc_cnt = 0; g_cc.alloc_cap = 0;

    if (g_cc.stage_iova) {
        cuda_free_gart_va(g_cc.stage_iova, g_cc.stage_va, g_cc.stage_sz);
        g_cc.stage_iova = 0; g_cc.stage_va = 0; g_cc.stage_cpu = NULL; g_cc.stage_sz = 0;
    }

    if (active == &g_root && g_cc.ctx) {
        nvgpu_vk_close(g_cc.ctx);
        g_cc.ctx = NULL;
    }
    g_cc.inited = false;
}

static void shutdown_all_locked(void) {
    while (g_root.next) {
        active = g_root.next;
        g_root.next = active->next;
        cuda_shutdown_locked();
        free(active);
    }
    active = &g_root;
    cuda_shutdown_locked();
}

static NTSTATUS op_context(void *arg) {
    nvgpu_cuda_context_args *a = arg;
    pthread_mutex_lock(&g_lock);
    a->cu_result = CU_ERROR_INVALID_CONTEXT;
    if (!g_root.inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->action == CUDA_CREATE) {
        CudaState *state = calloc(1, sizeof(*state));
        if (!state) a->cu_result = CU_ERROR_OUT_OF_MEMORY;
        else {
            state->ctx = g_root.ctx;
            state->inited = true;
            state->id = ++next_handle;
            state->next = g_root.next;
            g_root.next = state;
            a->id = state->id;
            a->cu_result = CU_SUCCESS;
        }
    } else {
        for (CudaState **link = &g_root.next; *link; link = &(*link)->next) {
            if ((*link)->id != a->id) continue;
            active = *link;
            a->cu_result = CU_SUCCESS;
            if (a->action == CUDA_SELECT) a->cu_result = active->async_error;
            if (a->action == CUDA_DESTROY && !(a->cu_result = sync_all_locked())) {
                *link = active->next;
                cuda_shutdown_locked();
                free(active);
                active = &g_root;
            }
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

__attribute__((destructor))
static void nvcuda_unix_fini(void) {
    pthread_mutex_lock(&g_lock);
    shutdown_all_locked();
    pthread_mutex_unlock(&g_lock);
}

/* =========================================================================
 * Wine Unix-callout Entrypoints
 * ========================================================================= */
static NTSTATUS op_init(void *arg) {
    nvgpu_cuda_init_args *a = (nvgpu_cuda_init_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (a->driver_version != NVGPU_CUDA_ABI) {
        a->cu_result = CU_ERROR_NOT_SUPPORTED;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    a->abi_ack = NVGPU_CUDA_ABI;
    active = &g_root;
    if (!g_cc.inited) {
        NVGPUContext *ctx = NULL;
        if (nvgpu_vk_open(NULL, &ctx) != 0 || !ctx) {
            pthread_mutex_unlock(&g_lock);
            a->cu_result = CU_ERROR_NO_DEVICE;
            return STATUS_SUCCESS;
        }
        g_cc.ctx = ctx;
        g_cc.inited = true;
    }
    NVGPUVkDeviceInfo di;
    memset(&di, 0, sizeof(di));
    nvgpu_vk_get_info(g_cc.ctx, &di);
    uint64_t used = nvgpu_vk_get_vram_used(g_cc.ctx);
    snprintf(a->device_name, sizeof(a->device_name), "%s", di.device_name);
    /* PCI identity, stable for the current topology. */
    uint16_t fields[] = {di.pci_vendor_id, di.pci_device_id, di.pci_subsys_vendor_id,
                         di.pci_subsys_id, di.chipset, di.sm};
    memcpy(a->uuid, fields, sizeof(fields));
    a->uuid[12] = di.pci_bus; a->uuid[13] = di.pci_dev;
    a->uuid[14] = di.pci_func; a->uuid[15] = di.pci_revision_id;
    a->driver_version   = 12080U;
    a->cc_major         = di.sm / 10U;
    a->cc_minor         = di.sm % 10U;
    a->mp_count         = di.mp_count;
    a->max_warps_per_mp = di.max_warps_per_mp;
    a->warp_size        = 32U;
    a->clock_khz        = 2512000U;
    a->mem_clock_khz    = 14001000U;
    a->l2_cache_bytes   = 48U * 1024U * 1024U;
    a->total_vram       = di.vram_size_bytes;
    a->free_vram        = di.vram_size_bytes > used ? (di.vram_size_bytes - used) : 0ULL;
    a->cu_result        = CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_shutdown(void *arg) {
    nvgpu_cuda_result_args *a = (nvgpu_cuda_result_args *)arg;
    pthread_mutex_lock(&g_lock);
    shutdown_all_locked();
    pthread_mutex_unlock(&g_lock);
    if (a) a->cu_result = CU_SUCCESS;
    return STATUS_SUCCESS;
}

static NTSTATUS op_mem_alloc(void *arg) {
    nvgpu_cuda_mem_alloc_args *a = (nvgpu_cuda_mem_alloc_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    uint64_t pa = 0, va = 0, sz = 0;
    int rc = cuda_alloc_vram_va(a->size, a->align ? a->align : 256ULL, &pa, &va, &sz);
    if (rc == 0) {
        if (g_cc.alloc_cnt == g_cc.alloc_cap) {
            uint32_t nc = g_cc.alloc_cap ? g_cc.alloc_cap * 2U : 32U;
            CudaAlloc *na = (CudaAlloc *)realloc(g_cc.allocs, nc * sizeof(*na));
            if (na) { g_cc.allocs = na; g_cc.alloc_cap = nc; }
        }
        if (g_cc.alloc_cnt < g_cc.alloc_cap) {
            g_cc.allocs[g_cc.alloc_cnt++] = (CudaAlloc){ .gpu_va = va, .vram_pa = pa, .size = a->size, .alloc_size = sz };
        } else {
            cuda_free_vram_va(pa, va, sz);
            rc = -1;
        }
    }
    a->dev_ptr = va;
    a->cu_result = (rc == 0) ? CU_SUCCESS : CU_ERROR_OUT_OF_MEMORY;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_mem_free(void *arg) {
    nvgpu_cuda_mem_free_args *a = (nvgpu_cuda_mem_free_args *)arg;
    pthread_mutex_lock(&g_lock);
    a->cu_result = CU_ERROR_INVALID_VALUE;
    for (uint32_t i = 0; i < g_cc.alloc_cnt; i++) {
        if (g_cc.allocs[i].gpu_va == a->dev_ptr) {
            if ((a->cu_result = sync_all_locked())) break;
            cuda_free_vram_va(g_cc.allocs[i].vram_pa, g_cc.allocs[i].gpu_va, g_cc.allocs[i].alloc_size);
            g_cc.allocs[i] = g_cc.allocs[--g_cc.alloc_cnt];
            a->cu_result = CU_SUCCESS;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_mem_get_info(void *arg) {
    nvgpu_cuda_mem_info_args *a = (nvgpu_cuda_mem_info_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    NVGPUVkDeviceInfo di;
    nvgpu_vk_get_info(g_cc.ctx, &di);
    uint64_t used = nvgpu_vk_get_vram_used(g_cc.ctx);
    a->free_bytes  = di.vram_size_bytes > used ? (di.vram_size_bytes - used) : 0ULL;
    a->total_bytes = di.vram_size_bytes;
    a->cu_result   = CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

/* Pinned memory is mapped directly from the broker's coherent GART slab.
 * Portable and write-combined allocations are not supported. */
static NTSTATUS op_host(void *arg) {
    nvgpu_cuda_host_args *a = arg;
    pthread_mutex_lock(&g_lock);
    a->cu_result = CU_ERROR_INVALID_VALUE;
    if (a->action == HOST_ALLOC) {
        if (!a->size) goto done;
        if (a->flags & ~2u) { a->cu_result = CU_ERROR_NOT_SUPPORTED; goto done; }
        HostAlloc *h = calloc(1, sizeof(*h));
        if (!h || cuda_alloc_gart_va(a->size, &h->iova, &h->va, &h->cpu, &h->alloc_size)) {
            free(h);
            a->cu_result = CU_ERROR_OUT_OF_MEMORY;
            goto done;
        }
        h->size = a->size;
        h->flags = a->flags;
        h->next = g_cc.hosts;
        g_cc.hosts = h;
        a->host = (uintptr_t)h->cpu;
        a->cu_result = CU_SUCCESS;
    } else if (a->action == HOST_FREE) {
        for (HostAlloc **p = &g_cc.hosts; *p; p = &(*p)->next) {
            HostAlloc *h = *p;
            if ((uintptr_t)h->cpu != a->host) continue;
            if ((a->cu_result = sync_all_locked())) break;
            *p = h->next;
            cuda_free_gart_va(h->iova, h->va, h->alloc_size);
            free(h);
            break;
        }
    } else {
        HostAlloc *h = find_host(a->host, 1);
        if (!h || (a->action == HOST_GET_PTR && !(h->flags & 2))) goto done;
        a->device = h->va + (a->host - (uintptr_t)h->cpu);
        a->flags = h->flags;
        a->cu_result = CU_SUCCESS;
    }
done:
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static int copy_pinned(CudaStream *s, HostAlloc *h, nvgpu_cuda_memcpy_args *a, bool upload) {
    uint64_t host = upload ? a->src : a->dst;
    if (!find_host(host, a->size)) return CU_ERROR_INVALID_VALUE;
    uint64_t va = h->va + (host - (uintptr_t)h->cpu);
    if (cuda_submit_ce_copy_locked(s, upload ? a->dst : va, upload ? va : a->src, a->size) ||
        (!a->async && nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 10000)))
        return CU_ERROR_LAUNCH_FAILED;
    return CU_SUCCESS;
}

static NTSTATUS op_memcpy_h2d(void *arg) {
    nvgpu_cuda_memcpy_args *a = (nvgpu_cuda_memcpy_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    if (!owns_range(a->dst, a->size)) {
        a->cu_result = CU_ERROR_INVALID_VALUE;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    HostAlloc *pinned = find_host(a->src, 1);
    if (s && pinned) {
        a->cu_result = copy_pinned(s, pinned, a, true);
        if (a->cu_result == CU_ERROR_LAUNCH_FAILED) g_cc.async_error = a->cu_result;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    if (!s || (a->size > 0 && cuda_ensure_stage_locked() != 0)) {
        a->cu_result = s ? CU_ERROR_OUT_OF_MEMORY : CU_ERROR_INVALID_VALUE;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    const uint8_t *src = (const uint8_t *)(uintptr_t)a->src;
    uint64_t off = 0;
    int st = CU_SUCCESS;
    while (off < a->size) {
        uint64_t chunk = a->size - off;
        if (chunk > g_cc.stage_sz) chunk = g_cc.stage_sz;
        memcpy(g_cc.stage_cpu, src + off, (size_t)chunk);
        __sync_synchronize();
        if (cuda_submit_ce_copy_locked(s, a->dst + off, g_cc.stage_va, chunk) != 0 ||
            nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 5000) != 0) {
            st = CU_ERROR_LAUNCH_FAILED;
            break;
        }
        off += chunk;
    }
    a->cu_result = st;
    if (st == CU_ERROR_LAUNCH_FAILED) g_cc.async_error = st;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_d2h(void *arg) {
    nvgpu_cuda_memcpy_args *a = (nvgpu_cuda_memcpy_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    if (!owns_range(a->src, a->size)) {
        a->cu_result = CU_ERROR_INVALID_VALUE;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    HostAlloc *pinned = find_host(a->dst, 1);
    if (s && pinned) {
        a->cu_result = copy_pinned(s, pinned, a, false);
        if (a->cu_result == CU_ERROR_LAUNCH_FAILED) g_cc.async_error = a->cu_result;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    if (!s || (a->size > 0 && cuda_ensure_stage_locked() != 0)) {
        a->cu_result = s ? CU_ERROR_OUT_OF_MEMORY : CU_ERROR_INVALID_VALUE;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    uint8_t *dst = (uint8_t *)(uintptr_t)a->dst;
    uint64_t off = 0;
    int st = CU_SUCCESS;
    while (off < a->size) {
        uint64_t chunk = a->size - off;
        if (chunk > g_cc.stage_sz) chunk = g_cc.stage_sz;
        if (cuda_submit_ce_copy_locked(s, g_cc.stage_va, a->src + off, chunk) != 0 ||
            nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 5000) != 0) {
            st = CU_ERROR_LAUNCH_FAILED;
            break;
        }
        __sync_synchronize();
        memcpy(dst + off, g_cc.stage_cpu, (size_t)chunk);
        off += chunk;
    }
    a->cu_result = st;
    if (st == CU_ERROR_LAUNCH_FAILED) g_cc.async_error = st;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_d2d(void *arg) {
    nvgpu_cuda_memcpy_args *a = (nvgpu_cuda_memcpy_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    if (!owns_range(a->dst, a->size) || !owns_range(a->src, a->size)) {
        a->cu_result = CU_ERROR_INVALID_VALUE;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    a->cu_result = !s ? CU_ERROR_INVALID_VALUE :
        cuda_submit_ce_copy_locked(s, a->dst, a->src, a->size) ? CU_ERROR_LAUNCH_FAILED : CU_SUCCESS;
    if (a->cu_result == CU_ERROR_LAUNCH_FAILED) g_cc.async_error = a->cu_result;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

/* Same constant-source remap as nvk_cmd_fill_memory_ce. Width is measured
 * in elements, pitch in bytes. A queued fill needs no host staging lifetime. */
static int submit_fill(CudaStream *s, uint64_t dst, uint64_t count, uint32_t value,
                       uint32_t element_bytes) {
    const uint32_t dimension = 1u << 15;
    while (count) {
        uint32_t slot;
        if (reserve_slot(s, &slot)) return -1;
        uint64_t off = CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE)
                     + (uint64_t)slot * CUDA_PB_STRIDE;
        uint32_t *pb = (uint32_t *)(s->ring_cpu + off);
        uint32_t width = count < dimension ? (uint32_t)count : dimension;
        uint32_t height = count / width > dimension ? dimension : (uint32_t)(count / width);
        uint32_t n = 0;
        pb[n++] = pb_hdr_incr(4, 0x0700, 1); /* SET_REMAP_CONST_A */
        pb[n++] = value;
        pb[n++] = pb_hdr_incr(4, 0x0708, 1); /* SET_REMAP_COMPONENTS */
        pb[n++] = 0x4444u | ((element_bytes - 1) << 16);
        pb[n++] = pb_hdr_incr(4, 0x0408, 6); /* OFFSET_OUT_UPPER through LINE_COUNT */
        pb[n++] = (uint32_t)(dst >> 32);
        pb[n++] = (uint32_t)dst;
        pb[n++] = dimension * element_bytes;
        pb[n++] = dimension * element_bytes;
        pb[n++] = width;
        pb[n++] = height;
        pb[n++] = pb_hdr_incr(4, CE_LAUNCH_DMA, 1);
        pb[n++] = 1u | (1u << 2) | (1u << 7) | (1u << 8) |
                  ((height > 1) << 9) | (1u << 10);
        NVGPUGpfifoEntry e = {.addr = s->ring_va + off, .size_bytes = n * 4};
        if (submit_entry(s, &e, NULL)) return -1;
        count -= (uint64_t)width * height;
        dst += (uint64_t)width * height * element_bytes;
    }
    return 0;
}

static NTSTATUS op_memset_impl(nvgpu_cuda_memset_args *a, bool is_d32) {
    pthread_mutex_lock(&g_lock);
    uint32_t element_bytes = is_d32 ? 4 : 1;
    a->cu_result = CU_ERROR_INVALID_VALUE;
    if (!g_cc.inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else if (a->count <= UINT64_MAX / element_bytes && !(a->dst % element_bytes) &&
               owns_range(a->dst, a->count * element_bytes)) {
        CudaStream *s = cuda_get_stream_locked(a->stream_id);
        if (s) {
            if (submit_fill(s, a->dst, a->count, a->value, element_bytes))
                a->cu_result = g_cc.async_error = CU_ERROR_LAUNCH_FAILED;
            else
                a->cu_result = CU_SUCCESS;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memset_d8(void *arg)  { return op_memset_impl((nvgpu_cuda_memset_args *)arg, false); }
static NTSTATUS op_memset_d32(void *arg) { return op_memset_impl((nvgpu_cuda_memset_args *)arg, true); }

static NTSTATUS op_module_load(void *arg) {
    nvgpu_cuda_module_load_args *a = (nvgpu_cuda_module_load_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    uint64_t mod_id = 0;
    a->cu_result = cuda_load_module_data_locked((const uint8_t *)(uintptr_t)a->image_ptr,
                                                (size_t)a->image_size, &mod_id);
    a->mod_id = mod_id;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_module_unload(void *arg) {
    nvgpu_cuda_module_unload_args *a = (nvgpu_cuda_module_unload_args *)arg;
    pthread_mutex_lock(&g_lock);
    a->cu_result = CU_ERROR_INVALID_VALUE;
    for (uint32_t i = 0; i < g_cc.mod_cnt; i++) {
        if (g_cc.mods[i].id == a->mod_id) {
            if ((a->cu_result = sync_all_locked())) break;
            release_module(&g_cc.mods[i]);
            g_cc.mods[i] = g_cc.mods[--g_cc.mod_cnt];
            a->cu_result = CU_SUCCESS;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_module_get_func(void *arg) {
    nvgpu_cuda_get_func_args *a = (nvgpu_cuda_get_func_args *)arg;
    pthread_mutex_lock(&g_lock);
    int st = CU_ERROR_NOT_FOUND;
    for (uint32_t i = 0; i < g_cc.mod_cnt; i++) {
        if (g_cc.mods[i].id != a->mod_id) continue;
        for (uint32_t j = 0; j < g_cc.mods[i].func_count; j++) {
            CudaFunc *f = &g_cc.mods[i].funcs[j];
            if (strcmp(f->name, a->name) == 0) {
                a->func_id       = f->id;
                a->num_gprs      = f->num_gprs;
                a->smem_size     = f->smem_size;
                a->slm_size      = f->slm_size;
                a->const_size    = f->cbuf2_size;
                a->params_offset = f->params_offset;
                a->params_size   = f->params_size;
                st = CU_SUCCESS;
                break;
            }
        }
    }
    a->cu_result = st;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_launch_kernel(void *arg) {
    nvgpu_cuda_launch_args *a = (nvgpu_cuda_launch_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaFunc *f = cuda_find_func_locked(a->func_id);
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    int st = CU_SUCCESS;
    uint32_t slot;
    if (!f || !s || (uint64_t)f->smem_size + a->shared_mem_bytes > 99 * 1024) {
        st = CU_ERROR_INVALID_VALUE;
    } else if (reserve_slot(s, &slot)) {
        st = CU_ERROR_LAUNCH_FAILED;
    } else {
        uint64_t qmd_off = (uint64_t)slot * CUDA_QMD_STRIDE;
        uint64_t cb_off  = CUDA_QMD_SLOTS * CUDA_QMD_STRIDE + (uint64_t)slot * CUDA_CBUF0_STRIDE;
        uint64_t pb_off  = CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE) + (uint64_t)slot * CUDA_PB_STRIDE;

        uint32_t total_cb = (uint32_t)align_u64(f->params_offset + f->params_size, 256U);
        if (total_cb < 512U) total_cb = 512U;
        if (total_cb > CUDA_CBUF0_STRIDE) {
            st = CU_ERROR_INVALID_VALUE;
        } else {
            uint8_t *cb = s->ring_cpu + cb_off;
            memset(cb, 0, total_cb);
            uint32_t dims[6] = { a->block_x, a->block_y, a->block_z,
                                 a->grid_x, a->grid_y, a->grid_z };
            memcpy(cb, dims, sizeof(dims));
            st = pack_params(f, a, cb + f->params_offset);
            if (st) {
                a->cu_result = st;
                pthread_mutex_unlock(&g_lock);
                return STATUS_SUCCESS;
            }
            cuda_build_qmd_v5((uint32_t *)(s->ring_cpu + qmd_off), f,
                              a->grid_x, a->grid_y, a->grid_z,
                              a->block_x, a->block_y, a->block_z,
                              a->shared_mem_bytes,
                              s->ring_va + cb_off, total_cb);
            uint32_t *pb = (uint32_t *)(s->ring_cpu + pb_off);
            uint32_t n = 0;
            pb[n++] = pb_hdr_incr(1, COMP_INVALIDATE_SHADER_CACHES_NO_WFI, 1);
            pb[n++] = (1U << 0) | (1U << 4) | (1U << 12);
            pb[n++] = pb_hdr_incr(1, COMP_SEND_PCAS_A, 1);
            pb[n++] = (uint32_t)((s->ring_va + qmd_off) >> 8);
            pb[n++] = pb_hdr_incr(1, COMP_SEND_SIGNALING_PCAS2_B, 1);
            pb[n++] = PCAS_ACTION_PREFETCH_SCHEDULE;
            __sync_synchronize();
            NVGPUGpfifoEntry e = { .addr = s->ring_va + pb_off, .size_bytes = n * 4U, .no_prefetch = false };
            if (submit_entry(s, &e, NULL) != 0) {
                st = CU_ERROR_LAUNCH_FAILED;
            }
        }
    }
    a->cu_result = st;
    if (st == CU_ERROR_LAUNCH_FAILED) g_cc.async_error = st;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_create(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = NULL;
    int rc = cuda_init_stream_locked(++next_handle, &s);
    if (!rc) s->nonblocking = (a->flags & 1) != 0;
    a->out_handle = (rc == 0 && s) ? s->id : 0ULL;
    a->cu_result = (rc == 0) ? CU_SUCCESS : CU_ERROR_OUT_OF_MEMORY;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_destroy(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    a->cu_result = CU_ERROR_INVALID_VALUE;
    for (uint32_t i = 0; i < g_cc.stream_cnt; i++) {
        if (a->stream_id && g_cc.streams[i].id == a->stream_id) {
            CudaStream *s = &g_cc.streams[i];
            if (sync_all_locked()) { a->cu_result = CU_ERROR_LAUNCH_FAILED; break; }
            nvgpu_vk_chan_destroy(g_cc.ctx, s->chan);
            nvgpu_vk_sem_free(g_cc.ctx, s->sem.id);
            if (s->has_lmem) cuda_free_vram_va(s->lmem_pa, s->lmem_va, s->lmem_sz);
            if (s->ring_iova) cuda_free_gart_va(s->ring_iova, s->ring_va, s->ring_sz);
            g_cc.streams[i] = g_cc.streams[--g_cc.stream_cnt];
            a->cu_result = CU_SUCCESS;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_sync(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    int rc = s ? nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 10000) : -1;
    a->cu_result = !s ? CU_ERROR_INVALID_VALUE : rc ? CU_ERROR_LAUNCH_FAILED : CU_SUCCESS;
    if (s && rc) g_cc.async_error = CU_ERROR_LAUNCH_FAILED;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_wait_event(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    CudaEvent *ev = cuda_find_event_locked(a->event_id);
    int rc = (!s || !ev) ? -1 : 0;
    if (s && ev && ev->recorded) {
        NVGPUVkSemOp w = { .sem_id = ev->sem.id, .value = ev->target_val };
        NVGPUVkSemOp sig = {.sem_id = s->sem.id, .value = s->last_seq + 1};
        rc = order_stream(s) || nvgpu_vk_chan_submit(g_cc.ctx, s->chan, &w, 1, NULL, 0, &sig, 1);
        if (!rc) s->last_seq = sig.value;
        else g_cc.async_error = CU_ERROR_LAUNCH_FAILED;
    }
    a->cu_result = !s || !ev ? CU_ERROR_INVALID_VALUE : rc ? CU_ERROR_LAUNCH_FAILED : CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_create(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    int st = CU_ERROR_OUT_OF_MEMORY;
    uint64_t eid = 0;
    if (g_cc.event_cnt == g_cc.event_cap) {
        uint32_t nc = g_cc.event_cap ? g_cc.event_cap * 2U : 16U;
        CudaEvent *ne = (CudaEvent *)realloc(g_cc.events, nc * sizeof(*ne));
        if (ne) { g_cc.events = ne; g_cc.event_cap = nc; }
    }
    if (g_cc.event_cnt < g_cc.event_cap) {
        CudaEvent *ev = &g_cc.events[g_cc.event_cnt];
        memset(ev, 0, sizeof(*ev));
        if (nvgpu_vk_sem_alloc(g_cc.ctx, 0ULL, &ev->sem) == 0) {
            ev->timing = !(a->flags & 2);
            if (ev->timing && nvgpu_vk_sem_alloc(g_cc.ctx, 0, &ev->timestamp)) {
                nvgpu_vk_sem_free(g_cc.ctx, ev->sem.id);
                a->cu_result = CU_ERROR_OUT_OF_MEMORY;
                pthread_mutex_unlock(&g_lock);
                return STATUS_SUCCESS;
            }
            ev->id = ++next_handle;
            eid = ev->id;
            g_cc.event_cnt++;
            st = CU_SUCCESS;
        }
    }
    a->out_handle = eid;
    a->cu_result = st;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_destroy(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    a->cu_result = CU_ERROR_INVALID_VALUE;
    for (uint32_t i = 0; i < g_cc.event_cnt; i++) {
        if (g_cc.events[i].id == a->event_id) {
            if ((a->cu_result = sync_all_locked())) break;
            if (g_cc.events[i].timing) nvgpu_vk_sem_free(g_cc.ctx, g_cc.events[i].timestamp.id);
            nvgpu_vk_sem_free(g_cc.ctx, g_cc.events[i].sem.id);
            g_cc.events[i] = g_cc.events[--g_cc.event_cnt];
            a->cu_result = CU_SUCCESS;
            break;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_record(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_lock);
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    CudaEvent *ev = cuda_find_event_locked(a->event_id);
    a->cu_result = CU_ERROR_INVALID_VALUE;
    if (s && ev) {
        NVGPUGpfifoEntry entry = {0};
        NVGPUVkSemOp sig = {.sem_id = ev->sem.id, .value = ev->target_val + 1};
        a->cu_result = CU_ERROR_LAUNCH_FAILED;
        if (ev->recorded && nvgpu_vk_sem_wait(g_cc.ctx, &ev->sem.id, &ev->target_val,
                                              1, false, 10000000000ULL)) goto done;
        if (ev->timing) {
            /* Same four-word WFI timestamp release used by nvgpu_compute.c.
             * A separate timeline signal publishes completion to waiting streams. */
            uint32_t slot;
            if (reserve_slot(s, &slot)) goto done;
            uint64_t off = CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE)
                         + (uint64_t)slot * CUDA_PB_STRIDE;
            uint32_t *pb = (uint32_t *)(s->ring_cpu + off);
            pb[0] = pb_hdr_incr(0, 0x005c, 5);
            pb[1] = (uint32_t)ev->timestamp.gpu_va;
            pb[2] = (uint32_t)(ev->timestamp.gpu_va >> 32);
            pb[3] = (uint32_t)sig.value;
            pb[4] = 0;
            pb[5] = 1U | (1U << 20) | (1U << 25);
            entry.addr = s->ring_va + off;
            entry.size_bytes = 24;
        }
        if (!submit_entry(s, ev->timing ? &entry : NULL, &sig)) {
            ev->target_val = sig.value;
            ev->recorded = true;
            a->cu_result = CU_SUCCESS;
        }
    }
done:
    if (a->cu_result == CU_ERROR_LAUNCH_FAILED) g_cc.async_error = a->cu_result;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_sync(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_lock);
    CudaEvent *ev = cuda_find_event_locked(a->event_id);
    a->cu_result = ev ? CU_SUCCESS : CU_ERROR_INVALID_VALUE;
    if (ev && ev->recorded && nvgpu_vk_sem_wait(g_cc.ctx, &ev->sem.id, &ev->target_val,
                                                1, false, 10000000000ULL))
        a->cu_result = g_cc.async_error = CU_ERROR_LAUNCH_FAILED;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_elapsed(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_lock);
    CudaEvent *start = cuda_find_event_locked(a->event_id);
    CudaEvent *end = cuda_find_event_locked(a->event2_id);
    a->cu_result = CU_ERROR_INVALID_VALUE;
    if (start && end && start->timing && end->timing && start->recorded && end->recorded) {
        a->cu_result = CU_ERROR_NOT_READY;
        if (nvgpu_vk_sem_get(g_cc.ctx, start->sem.id) >= start->target_val &&
            nvgpu_vk_sem_get(g_cc.ctx, end->sem.id) >= end->target_val) {
            uint64_t t0 = __atomic_load_n(start->timestamp.cpu_ptr + 1, __ATOMIC_ACQUIRE);
            uint64_t t1 = __atomic_load_n(end->timestamp.cpu_ptr + 1, __ATOMIC_ACQUIRE);
            a->elapsed_ms = (float)((double)(int64_t)(t1 - t0) / 1e6);
            a->cu_result = t0 && t1 ? CU_SUCCESS : CU_ERROR_LAUNCH_FAILED;
        }
    }
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_query(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_lock);
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    a->cu_result = !s ? CU_ERROR_INVALID_VALUE :
        nvgpu_vk_sem_get(g_cc.ctx, s->sem.id) < s->last_seq ? CU_ERROR_NOT_READY : CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_query(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_lock);
    CudaEvent *ev = cuda_find_event_locked(a->event_id);
    a->cu_result = !ev ? CU_ERROR_INVALID_VALUE :
        ev->recorded && nvgpu_vk_sem_get(g_cc.ctx, ev->sem.id) < ev->target_val
        ? CU_ERROR_NOT_READY : CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_ctx_sync(void *arg) {
    nvgpu_cuda_result_args *a = arg;
    pthread_mutex_lock(&g_lock);
    a->cu_result = g_cc.inited ? sync_all_locked() : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

const unixlib_entry_t __wine_unix_call_funcs[NVGPU_CUDA_OP_COUNT] = {
    [NVGPU_CUDA_OP_HOST]              = op_host,
    [NVGPU_CUDA_OP_EVENT_QUERY]       = op_event_query,
    [NVGPU_CUDA_OP_STREAM_QUERY]      = op_stream_query,
    [NVGPU_CUDA_OP_CONTEXT]           = op_context,
    [NVGPU_CUDA_OP_INIT]              = op_init,
    [NVGPU_CUDA_OP_SHUTDOWN]          = op_shutdown,
    [NVGPU_CUDA_OP_MEM_ALLOC]         = op_mem_alloc,
    [NVGPU_CUDA_OP_MEM_FREE]          = op_mem_free,
    [NVGPU_CUDA_OP_MEM_GET_INFO]      = op_mem_get_info,
    [NVGPU_CUDA_OP_MEMCPY_H2D]        = op_memcpy_h2d,
    [NVGPU_CUDA_OP_MEMCPY_D2H]        = op_memcpy_d2h,
    [NVGPU_CUDA_OP_MEMCPY_D2D]        = op_memcpy_d2d,
    [NVGPU_CUDA_OP_MEMSET_D8]         = op_memset_d8,
    [NVGPU_CUDA_OP_MEMSET_D32]        = op_memset_d32,
    [NVGPU_CUDA_OP_MODULE_LOAD]       = op_module_load,
    [NVGPU_CUDA_OP_MODULE_UNLOAD]     = op_module_unload,
    [NVGPU_CUDA_OP_MODULE_GET_FUNC]   = op_module_get_func,
    [NVGPU_CUDA_OP_LAUNCH_KERNEL]     = op_launch_kernel,
    [NVGPU_CUDA_OP_STREAM_CREATE]     = op_stream_create,
    [NVGPU_CUDA_OP_STREAM_DESTROY]    = op_stream_destroy,
    [NVGPU_CUDA_OP_STREAM_SYNC]       = op_stream_sync,
    [NVGPU_CUDA_OP_STREAM_WAIT_EVENT] = op_stream_wait_event,
    [NVGPU_CUDA_OP_EVENT_CREATE]      = op_event_create,
    [NVGPU_CUDA_OP_EVENT_DESTROY]     = op_event_destroy,
    [NVGPU_CUDA_OP_EVENT_RECORD]      = op_event_record,
    [NVGPU_CUDA_OP_EVENT_SYNC]        = op_event_sync,
    [NVGPU_CUDA_OP_EVENT_ELAPSED]     = op_event_elapsed,
    [NVGPU_CUDA_OP_CTX_SYNC]          = op_ctx_sync,
};
