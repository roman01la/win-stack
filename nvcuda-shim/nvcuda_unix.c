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
    uint64_t size;
} CudaAlloc;

typedef struct CudaStream {
    uint64_t        id;
    NVGPUVkChannel *chan;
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
    uint64_t   recorded_ns;
    bool       recorded;
} CudaEvent;

typedef struct CudaState {
    NVGPUContext   *ctx;
    bool            inited;
    uint64_t        next_id;
    CudaAlloc      *allocs;
    uint32_t        alloc_cnt, alloc_cap;
    CudaModule     *mods;
    uint32_t        mod_cnt, mod_cap;
    CudaStream     *streams;
    uint32_t        stream_cnt, stream_cap;
    CudaEvent      *events;
    uint32_t        event_cnt, event_cap;
    /* Persistent zero-copy mmap'd GART staging buffer for H2D/D2H/memset/module uploads */
    uint64_t        stage_iova;
    uint64_t        stage_va;
    uint8_t        *stage_cpu;
    uint64_t        stage_sz;
} CudaState;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static CudaState       g_cc = { .next_id = 100 };

static int cuda_alloc_vram_va(uint64_t size, uint64_t align,
                              uint64_t *out_pa, uint64_t *out_va, uint64_t *out_sz) {
    uint64_t al = align < 65536ULL ? 65536ULL : align_u64(align, 65536ULL);
    uint64_t sz = align_u64(size ? size : 4096ULL, 65536ULL);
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
    uint64_t sz = align_u64(size ? size : 4096ULL, 65536ULL);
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
    s->id = forced_id ? forced_id : (++g_cc.next_id);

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
        nvgpu_vk_chan_submit(g_cc.ctx, s->chan, NULL, 0, &e, 1, &sig, 1);
        nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 3000);
    }

    g_cc.stream_cnt++;
    if (out_st) *out_st = s;
    return 0;
}

static CudaStream *cuda_get_stream_locked(uint64_t stream_id) {
    if (stream_id == 0ULL) {
        if (g_cc.stream_cnt > 0) return &g_cc.streams[0];
        CudaStream *s = NULL;
        if (cuda_init_stream_locked(0ULL, &s) == 0) return s;
        return NULL;
    }
    for (uint32_t i = 0; i < g_cc.stream_cnt; i++) {
        if (g_cc.streams[i].id == stream_id) return &g_cc.streams[i];
    }
    return g_cc.stream_cnt > 0 ? &g_cc.streams[0] : NULL;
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

static int cuda_submit_ce_copy_locked(CudaStream *s, uint64_t dst_va, uint64_t src_va, uint64_t bytes) {
    uint32_t slot = (s->ring_slot++) & (CUDA_QMD_SLOTS - 1U);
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
    NVGPUVkSemOp sig = { .sem_id = s->sem.id, .value = ++s->last_seq };
    return nvgpu_vk_chan_submit(g_cc.ctx, s->chan, NULL, 0, &e, 1, &sig, 1);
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
    qmd_set_bits(q, 1199, 1184, f->slm_size >> 4);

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

static int cuda_load_module_data_locked(const uint8_t *data, size_t size, uint64_t *out_mod_id) {
    if (!data || size < 16) return CU_ERROR_INVALID_IMAGE;

    uint8_t *decomp = NULL;
    const uint8_t *img = data;
    size_t img_sz = size;

    /* 1. Unwrap CUDA fatbin if present (incl. LZ4 decompression) */
    if (size >= sizeof(FatbinHdr) && ((const FatbinHdr *)data)->magic == FATBIN_MAGIC) {
        const FatbinHdr *fh = (const FatbinHdr *)data;
        const uint8_t *p = data + fh->header_size;
        const uint8_t *end = data + (fh->header_size + fh->size < size ? fh->header_size + fh->size : size);
        bool found = false;
        while (p + sizeof(FatbinObjHdr) <= end) {
            const FatbinObjHdr *oh = (const FatbinObjHdr *)p;
            if (oh->header_size == 0 || p + oh->header_size + oh->size > end) break;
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
    mod.id = ++g_cc.next_id;

    /* 2. Fast path: raw SASS container ("NVS1") for direct sm_120 kernels */
    if (img_sz >= sizeof(RawSassHdr) && ((const RawSassHdr *)img)->magic == RAW_SASS_MAGIC) {
        const RawSassHdr *rh = (const RawSassHdr *)img;
        if (sizeof(RawSassHdr) + rh->code_size > img_sz) { free(decomp); return CU_ERROR_INVALID_IMAGE; }
        CudaFunc *f = (CudaFunc *)calloc(1, sizeof(*f));
        if (!f) { free(decomp); return CU_ERROR_OUT_OF_MEMORY; }
        f->id = ++g_cc.next_id;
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
    if (eh->e_shoff + (uint64_t)eh->e_shnum * sizeof(Elf64Shdr) > img_sz) {
        free(decomp);
        return CU_ERROR_INVALID_IMAGE;
    }
    const Elf64Shdr *shdrs = (const Elf64Shdr *)(img + eh->e_shoff);
    const char *shstr = (eh->e_shstrndx < eh->e_shnum)
                        ? (const char *)(img + shdrs[eh->e_shstrndx].sh_offset) : "";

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
        if (shdrs[i].sh_offset + shdrs[i].sh_size > img_sz) continue;

        CudaFunc *f = &mod.funcs[mod.func_count++];
        f->id = ++g_cc.next_id;
        snprintf(f->name, sizeof(f->name), "%s", sn + 6);
        f->code_size = (uint32_t)shdrs[i].sh_size;
        f->num_gprs  = (shdrs[i].sh_info >> 24) & 0xFFU;
        if (f->num_gprs == 0) f->num_gprs = 32U;
        f->params_offset = 0x160U;

        if (cuda_alloc_vram_va(f->code_size + 4096U, 65536ULL, &f->code_pa, &f->code_va, &f->code_alloc_sz) != 0) {
            for (uint32_t k = 0; k + 1U < mod.func_count; k++)
                cuda_free_vram_va(mod.funcs[k].code_pa, mod.funcs[k].code_va, mod.funcs[k].code_alloc_sz);
            free(mod.funcs); free(decomp);
            return CU_ERROR_OUT_OF_MEMORY;
        }
        if (cuda_upload_vram_locked(f->code_va, img + shdrs[i].sh_offset, f->code_size) != 0) {
            for (uint32_t k = 0; k < mod.func_count; k++)
                cuda_free_vram_va(mod.funcs[k].code_pa, mod.funcs[k].code_va, mod.funcs[k].code_alloc_sz);
            free(mod.funcs); free(decomp);
            return CU_ERROR_LAUNCH_FAILED;
        }

        char info_name[300];
        snprintf(info_name, sizeof(info_name), ".nv.info.%s", f->name);
        for (uint16_t j = 0; j < eh->e_shnum; j++) {
            const char *isn = shstr + shdrs[j].sh_name;
            if (strcmp(isn, info_name) != 0 || shdrs[j].sh_offset + shdrs[j].sh_size > img_sz) continue;
            const uint8_t *ip = img + shdrs[j].sh_offset;
            const uint8_t *iend = ip + shdrs[j].sh_size;
            while (ip + 4 <= iend) {
                uint8_t fmt = ip[0], attr = ip[1];
                uint16_t val = (uint16_t)ip[2] | ((uint16_t)ip[3] << 8);
                ip += 4;
                if (fmt == 0x04) {
                    if (ip + val > iend) break;
                    if (attr == 0x0A && val >= 8) { /* EIATTR_PARAM_CBANK */
                        uint16_t poff = (uint16_t)ip[4] | ((uint16_t)ip[5] << 8);
                        uint16_t psiz = (uint16_t)ip[6] | ((uint16_t)ip[7] << 8);
                        f->params_offset = poff;
                        f->params_size   = psiz;
                    } else if (attr == 0x1E && val >= 8) { /* EIATTR_CRS_STACK_SIZE */
                        uint32_t crs = 0;
                        memcpy(&crs, ip + 4, 4);
                        f->slm_size += crs;
                    } else if (attr == 0x12 && val >= 8) { /* EIATTR_MIN_STACK_SIZE */
                        uint32_t ms = 0;
                        memcpy(&ms, ip + 4, 4);
                        f->slm_size += ms;
                    } else if (attr == 0x2F && val >= 8) { /* EIATTR_REGCOUNT */
                        uint32_t rc = 0;
                        memcpy(&rc, ip + 4, 4);
                        if (rc) f->num_gprs = rc;
                    }
                    ip += val;
                }
            }
            break;
        }
    }
    free(decomp);

store_mod:
    if (g_cc.mod_cnt == g_cc.mod_cap) {
        uint32_t nc = g_cc.mod_cap ? g_cc.mod_cap * 2U : 8U;
        CudaModule *nm = (CudaModule *)realloc(g_cc.mods, nc * sizeof(*nm));
        if (!nm) return CU_ERROR_OUT_OF_MEMORY;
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
        if (s->sem.id) nvgpu_vk_sem_free(g_cc.ctx, s->sem.id);
        if (s->has_lmem) cuda_free_vram_va(s->lmem_pa, s->lmem_va, s->lmem_sz);
        if (s->ring_iova) cuda_free_gart_va(s->ring_iova, s->ring_va, s->ring_sz);
    }
    free(g_cc.streams);
    g_cc.streams = NULL; g_cc.stream_cnt = 0; g_cc.stream_cap = 0;

    for (uint32_t i = 0; i < g_cc.event_cnt; i++) {
        if (g_cc.events[i].sem.id) nvgpu_vk_sem_free(g_cc.ctx, g_cc.events[i].sem.id);
    }
    free(g_cc.events);
    g_cc.events = NULL; g_cc.event_cnt = 0; g_cc.event_cap = 0;

    for (uint32_t i = 0; i < g_cc.mod_cnt; i++) {
        CudaModule *m = &g_cc.mods[i];
        for (uint32_t j = 0; j < m->func_count; j++) {
            cuda_free_vram_va(m->funcs[j].code_pa, m->funcs[j].code_va, m->funcs[j].code_alloc_sz);
        }
        free(m->funcs);
        if (m->const_pa) cuda_free_vram_va(m->const_pa, m->const_va, m->const_sz);
    }
    free(g_cc.mods);
    g_cc.mods = NULL; g_cc.mod_cnt = 0; g_cc.mod_cap = 0;

    for (uint32_t i = 0; i < g_cc.alloc_cnt; i++) {
        cuda_free_vram_va(g_cc.allocs[i].vram_pa, g_cc.allocs[i].gpu_va, g_cc.allocs[i].size);
    }
    free(g_cc.allocs);
    g_cc.allocs = NULL; g_cc.alloc_cnt = 0; g_cc.alloc_cap = 0;

    if (g_cc.stage_iova) {
        cuda_free_gart_va(g_cc.stage_iova, g_cc.stage_va, g_cc.stage_sz);
        g_cc.stage_iova = 0; g_cc.stage_va = 0; g_cc.stage_cpu = NULL; g_cc.stage_sz = 0;
    }

    if (g_cc.ctx) {
        nvgpu_vk_close(g_cc.ctx);
        g_cc.ctx = NULL;
    }
    g_cc.inited = false;
}

__attribute__((destructor))
static void nvcuda_unix_fini(void) {
    pthread_mutex_lock(&g_lock);
    cuda_shutdown_locked();
    pthread_mutex_unlock(&g_lock);
}

/* =========================================================================
 * Wine Unix-callout Entrypoints
 * ========================================================================= */
static NTSTATUS op_init(void *arg) {
    nvgpu_cuda_init_args *a = (nvgpu_cuda_init_args *)arg;
    pthread_mutex_lock(&g_lock);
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
    cuda_shutdown_locked();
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
            g_cc.allocs[g_cc.alloc_cnt++] = (CudaAlloc){ .gpu_va = va, .vram_pa = pa, .size = sz };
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
    for (uint32_t i = 0; i < g_cc.alloc_cnt; i++) {
        if (g_cc.allocs[i].gpu_va == a->dev_ptr) {
            cuda_free_vram_va(g_cc.allocs[i].vram_pa, g_cc.allocs[i].gpu_va, g_cc.allocs[i].size);
            g_cc.allocs[i] = g_cc.allocs[--g_cc.alloc_cnt];
            break;
        }
    }
    a->cu_result = CU_SUCCESS;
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

static NTSTATUS op_memcpy_h2d(void *arg) {
    nvgpu_cuda_memcpy_args *a = (nvgpu_cuda_memcpy_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    if (!s || (a->size > 0 && cuda_ensure_stage_locked() != 0)) {
        a->cu_result = s ? CU_ERROR_OUT_OF_MEMORY : CU_ERROR_LAUNCH_FAILED;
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
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_d2h(void *arg) {
    nvgpu_cuda_memcpy_args *a = (nvgpu_cuda_memcpy_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    if (!s || (a->size > 0 && cuda_ensure_stage_locked() != 0)) {
        a->cu_result = s ? CU_ERROR_OUT_OF_MEMORY : CU_ERROR_LAUNCH_FAILED;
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
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_d2d(void *arg) {
    nvgpu_cuda_memcpy_args *a = (nvgpu_cuda_memcpy_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    a->cu_result = (s && cuda_submit_ce_copy_locked(s, a->dst, a->src, a->size) == 0)
                   ? CU_SUCCESS : CU_ERROR_LAUNCH_FAILED;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memset_impl(nvgpu_cuda_memset_args *a, bool is_d32) {
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    uint64_t bytes = a->count * (is_d32 ? 4ULL : 1ULL);
    if (bytes == 0) { a->cu_result = CU_SUCCESS; pthread_mutex_unlock(&g_lock); return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    if (!s || cuda_ensure_stage_locked() != 0) {
        a->cu_result = s ? CU_ERROR_OUT_OF_MEMORY : CU_ERROR_LAUNCH_FAILED;
        pthread_mutex_unlock(&g_lock);
        return STATUS_SUCCESS;
    }
    uint64_t fill_sz = bytes < g_cc.stage_sz ? bytes : g_cc.stage_sz;
    if (is_d32) {
        uint32_t *w = (uint32_t *)g_cc.stage_cpu;
        uint64_t nwords = fill_sz / 4ULL;
        for (uint64_t i = 0; i < nwords; i++) w[i] = a->value;
    } else {
        memset(g_cc.stage_cpu, (int)(a->value & 0xFFU), (size_t)fill_sz);
    }
    __sync_synchronize();
    uint64_t off = 0;
    int st = CU_SUCCESS;
    while (off < bytes) {
        uint64_t chunk = bytes - off;
        if (chunk > fill_sz) chunk = fill_sz;
        if (cuda_submit_ce_copy_locked(s, a->dst + off, g_cc.stage_va, chunk) != 0 ||
            nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 5000) != 0) {
            st = CU_ERROR_LAUNCH_FAILED;
            break;
        }
        off += chunk;
    }
    a->cu_result = st;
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
    for (uint32_t i = 0; i < g_cc.mod_cnt; i++) {
        if (g_cc.mods[i].id == a->mod_id) {
            CudaModule *m = &g_cc.mods[i];
            for (uint32_t j = 0; j < m->func_count; j++) {
                cuda_free_vram_va(m->funcs[j].code_pa, m->funcs[j].code_va, m->funcs[j].code_alloc_sz);
            }
            free(m->funcs);
            if (m->const_pa) cuda_free_vram_va(m->const_pa, m->const_va, m->const_sz);
            g_cc.mods[i] = g_cc.mods[--g_cc.mod_cnt];
            break;
        }
    }
    a->cu_result = CU_SUCCESS;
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
    if (!f || !s) {
        st = CU_ERROR_INVALID_VALUE;
    } else {
        uint32_t slot = (s->ring_slot++) & (CUDA_QMD_SLOTS - 1U);
        uint64_t qmd_off = (uint64_t)slot * CUDA_QMD_STRIDE;
        uint64_t cb_off  = CUDA_QMD_SLOTS * CUDA_QMD_STRIDE + (uint64_t)slot * CUDA_CBUF0_STRIDE;
        uint64_t pb_off  = CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE) + (uint64_t)slot * CUDA_PB_STRIDE;

        uint32_t total_cb = (uint32_t)align_u64(f->params_offset + a->params_size, 256U);
        if (total_cb < 512U) total_cb = 512U;
        if (total_cb > CUDA_CBUF0_STRIDE) {
            st = CU_ERROR_INVALID_VALUE;
        } else {
            uint8_t *cb = s->ring_cpu + cb_off;
            memset(cb, 0, total_cb);
            uint32_t dims[6] = { a->block_x, a->block_y, a->block_z,
                                 a->grid_x, a->grid_y, a->grid_z };
            memcpy(cb, dims, sizeof(dims));
            if (a->params_size > 0 && a->params_ptr != 0) {
                memcpy(cb + f->params_offset, (const void *)(uintptr_t)a->params_ptr, a->params_size);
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
            NVGPUVkSemOp sig = { .sem_id = s->sem.id, .value = ++s->last_seq };
            if (nvgpu_vk_chan_submit(g_cc.ctx, s->chan, NULL, 0, &e, 1, &sig, 1) != 0) {
                st = CU_ERROR_LAUNCH_FAILED;
            }
        }
    }
    a->cu_result = st;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_create(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = NULL;
    int rc = cuda_init_stream_locked(0ULL, &s);
    a->out_handle = (rc == 0 && s) ? s->id : 0ULL;
    a->cu_result = (rc == 0) ? CU_SUCCESS : CU_ERROR_OUT_OF_MEMORY;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_destroy(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    for (uint32_t i = 0; i < g_cc.stream_cnt; i++) {
        if (g_cc.streams[i].id == a->stream_id) {
            CudaStream *s = &g_cc.streams[i];
            nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 2000);
            nvgpu_vk_chan_destroy(g_cc.ctx, s->chan);
            nvgpu_vk_sem_free(g_cc.ctx, s->sem.id);
            if (s->has_lmem) cuda_free_vram_va(s->lmem_pa, s->lmem_va, s->lmem_sz);
            if (s->ring_iova) cuda_free_gart_va(s->ring_iova, s->ring_va, s->ring_sz);
            g_cc.streams[i] = g_cc.streams[--g_cc.stream_cnt];
            break;
        }
    }
    a->cu_result = CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_sync(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    int rc = s ? nvgpu_vk_chan_sync(g_cc.ctx, s->chan, 10000) : 0;
    a->cu_result = (rc == 0) ? CU_SUCCESS : CU_ERROR_LAUNCH_FAILED;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_wait_event(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    CudaEvent *ev = cuda_find_event_locked(a->event_id);
    int rc = 0;
    if (s && ev && ev->recorded) {
        NVGPUVkSemOp w = { .sem_id = ev->sem.id, .value = ev->target_val };
        rc = nvgpu_vk_chan_submit(g_cc.ctx, s->chan, &w, 1, NULL, 0, NULL, 0);
    }
    a->cu_result = (rc == 0) ? CU_SUCCESS : CU_ERROR_INVALID_VALUE;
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
            ev->id = ++g_cc.next_id;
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
    for (uint32_t i = 0; i < g_cc.event_cnt; i++) {
        if (g_cc.events[i].id == a->event_id) {
            nvgpu_vk_sem_free(g_cc.ctx, g_cc.events[i].sem.id);
            g_cc.events[i] = g_cc.events[--g_cc.event_cnt];
            break;
        }
    }
    a->cu_result = CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_record(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaStream *s = cuda_get_stream_locked(a->stream_id);
    CudaEvent *ev = cuda_find_event_locked(a->event_id);
    int rc = -1;
    if (s && ev) {
        ev->target_val++;
        NVGPUVkSemOp sig = { .sem_id = ev->sem.id, .value = ev->target_val };
        rc = nvgpu_vk_chan_submit(g_cc.ctx, s->chan, NULL, 0, NULL, 0, &sig, 1);
        if (rc == 0) {
            ev->recorded = true;
            ev->recorded_ns = nvgpu_vk_get_gpu_timestamp(g_cc.ctx);
        }
    }
    a->cu_result = (rc == 0) ? CU_SUCCESS : CU_ERROR_INVALID_VALUE;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_sync(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    CudaEvent *ev = cuda_find_event_locked(a->event_id);
    uint32_t sid = ev ? ev->sem.id : 0;
    uint64_t val = ev ? ev->target_val : 0;
    bool rec = ev ? ev->recorded : false;
    NVGPUContext *ctx = g_cc.ctx;
    pthread_mutex_unlock(&g_lock);
    int rc = 0;
    if (rec && sid) {
        rc = nvgpu_vk_sem_wait(ctx, &sid, &val, 1, false, 10000000000ULL);
        if (rc == 0) {
            uint64_t ts = nvgpu_vk_get_gpu_timestamp(ctx);
            pthread_mutex_lock(&g_lock);
            CudaEvent *ev2 = cuda_find_event_locked(a->event_id);
            if (ev2) ev2->recorded_ns = ts;
            pthread_mutex_unlock(&g_lock);
        }
    }
    a->cu_result = (rc == 0) ? CU_SUCCESS : CU_ERROR_NOT_READY;
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_elapsed(void *arg) {
    nvgpu_cuda_stream_event_args *a = (nvgpu_cuda_stream_event_args *)arg;
    pthread_mutex_lock(&g_lock);
    CudaEvent *e1 = cuda_find_event_locked(a->event_id);
    CudaEvent *e2 = cuda_find_event_locked(a->event2_id);
    int st = CU_ERROR_INVALID_VALUE;
    a->elapsed_ms = 0.0f;
    if (e1 && e2 && e1->recorded && e2->recorded) {
        int64_t diff = (int64_t)(e2->recorded_ns - e1->recorded_ns);
        a->elapsed_ms = (float)((double)diff / 1e6);
        st = CU_SUCCESS;
    }
    a->cu_result = st;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

static NTSTATUS op_ctx_sync(void *arg) {
    nvgpu_cuda_result_args *a = (nvgpu_cuda_result_args *)arg;
    pthread_mutex_lock(&g_lock);
    if (!g_cc.inited) { pthread_mutex_unlock(&g_lock); a->cu_result = CU_ERROR_NOT_INITIALIZED; return STATUS_SUCCESS; }
    for (uint32_t i = 0; i < g_cc.stream_cnt; i++) {
        nvgpu_vk_chan_sync(g_cc.ctx, g_cc.streams[i].chan, 10000);
    }
    a->cu_result = CU_SUCCESS;
    pthread_mutex_unlock(&g_lock);
    return STATUS_SUCCESS;
}

const unixlib_entry_t __wine_unix_call_funcs[NVGPU_CUDA_OP_COUNT] = {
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
