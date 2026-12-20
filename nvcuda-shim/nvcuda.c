/*
 * nvcuda.c — Windows x86_64 CUDA Driver API shim for Wine / Sikarugir
 *
 * Connects over authenticated local loopback TCP (127.0.0.1:19570 or
 * NVGPU_CUDA_PORT) to nvgpu-brokerd's CUDA RPC service, executing real
 * sm_120 CUDA cubins, LZ4 fatbins, GDDR7 allocations, CE DMA copies,
 * streams, and events on the external NVIDIA GeForce RTX 5070 (GB205).
 */

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Wire protocol (matches nvgpu-apple-kext/compute/src/nvgpu_cuda_rpc.h) ---- */
#define NVGPU_CUDA_RPC_MAGIC        0x43554441U
#define NVGPU_CUDA_RPC_VER          1U
#define NVGPU_CUDA_DEFAULT_PORT     19570
#define NVGPU_CUDA_COOKIE_LEN       16U

enum {
    NVGPU_COP_HELLO             = 1,
    NVGPU_COP_MEM_ALLOC         = 2,
    NVGPU_COP_MEM_FREE          = 3,
    NVGPU_COP_MEM_GET_INFO      = 4,
    NVGPU_COP_MEMCPY_H2D        = 5,
    NVGPU_COP_MEMCPY_D2H        = 6,
    NVGPU_COP_MEMCPY_D2D        = 7,
    NVGPU_COP_MEMSET_D8         = 8,
    NVGPU_COP_MEMSET_D32        = 9,
    NVGPU_COP_MODULE_LOAD       = 10,
    NVGPU_COP_MODULE_UNLOAD     = 11,
    NVGPU_COP_MODULE_GET_FUNC   = 12,
    NVGPU_COP_LAUNCH_KERNEL     = 13,
    NVGPU_COP_STREAM_CREATE     = 14,
    NVGPU_COP_STREAM_DESTROY    = 15,
    NVGPU_COP_STREAM_SYNC       = 16,
    NVGPU_COP_STREAM_WAIT_EVENT = 17,
    NVGPU_COP_EVENT_CREATE      = 18,
    NVGPU_COP_EVENT_DESTROY     = 19,
    NVGPU_COP_EVENT_RECORD      = 20,
    NVGPU_COP_EVENT_SYNC        = 21,
    NVGPU_COP_EVENT_ELAPSED     = 22,
    NVGPU_COP_CTX_SYNC          = 23,
    NVGPU_COP_PING              = 24,
};

typedef struct NVGPUCudaHdr {
    uint32_t magic;
    uint32_t op;
    uint32_t payload_len;
    int32_t  status;
} NVGPUCudaHdr;

typedef struct NVGPUCudaHelloReq {
    uint32_t version;
    uint8_t  cookie[NVGPU_CUDA_COOKIE_LEN];
} NVGPUCudaHelloReq;

typedef struct NVGPUCudaHelloResp {
    char     device_name[64];
    uint32_t driver_version;
    uint32_t cc_major;
    uint32_t cc_minor;
    uint32_t mp_count;
    uint32_t max_warps_per_mp;
    uint32_t warp_size;
    uint64_t total_vram;
    uint64_t free_vram;
    uint32_t clock_khz;
    uint32_t mem_clock_khz;
    uint32_t l2_cache_bytes;
    uint32_t pad;
} NVGPUCudaHelloResp;

typedef struct NVGPUCudaMemAllocReq {
    uint64_t size;
    uint64_t align;
} NVGPUCudaMemAllocReq;

typedef struct NVGPUCudaMemAllocResp {
    uint64_t dev_ptr;
} NVGPUCudaMemAllocResp;

typedef struct NVGPUCudaMemFreeReq {
    uint64_t dev_ptr;
} NVGPUCudaMemFreeReq;

typedef struct NVGPUCudaMemInfoResp {
    uint64_t free_bytes;
    uint64_t total_bytes;
} NVGPUCudaMemInfoResp;

typedef struct NVGPUCudaMemcpyHdr {
    uint64_t dst;
    uint64_t src;
    uint64_t size;
    uint64_t stream_id;
} NVGPUCudaMemcpyHdr;

typedef struct NVGPUCudaMemsetReq {
    uint64_t dst;
    uint32_t value;
    uint32_t elem_size;
    uint64_t count;
    uint64_t stream_id;
} NVGPUCudaMemsetReq;

typedef struct NVGPUCudaModResp {
    uint64_t mod_id;
} NVGPUCudaModResp;

typedef struct NVGPUCudaGetFuncReq {
    uint64_t mod_id;
    char     name[256];
} NVGPUCudaGetFuncReq;

typedef struct NVGPUCudaGetFuncResp {
    uint64_t func_id;
    uint32_t num_gprs;
    uint32_t smem_size;
    uint32_t params_offset;
    uint32_t params_size;
} NVGPUCudaGetFuncResp;

typedef struct NVGPUCudaLaunchReq {
    uint64_t func_id;
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block_x, block_y, block_z;
    uint32_t shared_mem_bytes;
    uint32_t param_bytes;
    uint64_t stream_id;
} NVGPUCudaLaunchReq;

typedef struct NVGPUCudaStreamEventReq {
    uint64_t stream_id;
    uint64_t event_id;
    uint64_t event2_id;
} NVGPUCudaStreamEventReq;

typedef struct NVGPUCudaHandleResp {
    uint64_t handle;
} NVGPUCudaHandleResp;

typedef struct NVGPUCudaElapsedResp {
    float ms;
} NVGPUCudaElapsedResp;

/* ---- CUDA Driver API types & constants ---- */
typedef int      CUresult;
typedef int      CUdevice;
typedef uint64_t CUdeviceptr;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef void    *CUevent;

#define CUDA_SUCCESS                    0
#define CUDA_ERROR_INVALID_VALUE        1
#define CUDA_ERROR_OUT_OF_MEMORY        2
#define CUDA_ERROR_NOT_INITIALIZED      3
#define CUDA_ERROR_NO_DEVICE            100
#define CUDA_ERROR_INVALID_DEVICE       101
#define CUDA_ERROR_INVALID_IMAGE        200
#define CUDA_ERROR_INVALID_CONTEXT      201
#define CUDA_ERROR_NO_BINARY_FOR_GPU    209
#define CUDA_ERROR_FILE_NOT_FOUND       301
#define CUDA_ERROR_NOT_FOUND            500
#define CUDA_ERROR_NOT_READY            600
#define CUDA_ERROR_LAUNCH_FAILED        719
#define CUDA_ERROR_NOT_SUPPORTED        801
#define CUDA_ERROR_UNKNOWN              999

#define CU_LAUNCH_PARAM_END             ((void *)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER  ((void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE     ((void *)0x02)

/* Subset of CUdevice_attribute */
#define CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK             1
#define CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X                   2
#define CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y                   3
#define CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z                   4
#define CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X                    5
#define CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y                    6
#define CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z                    7
#define CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK       8
#define CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY             9
#define CU_DEVICE_ATTRIBUTE_WARP_SIZE                         10
#define CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK           12
#define CU_DEVICE_ATTRIBUTE_CLOCK_RATE                        13
#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT              16
#define CU_DEVICE_ATTRIBUTE_INTEGRATED                        18
#define CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY               19
#define CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS                31
#define CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE                 36
#define CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH           37
#define CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE                     38
#define CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR    39
#define CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT                40
#define CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING                41
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR          75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR          76
#define CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY                    83
#define CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR 81
#define CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN 97
#define CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED 102

/* CUfunction_attribute */
#define CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK 0
#define CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES     1
#define CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES      2
#define CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES      3
#define CU_FUNC_ATTRIBUTE_NUM_REGS              4
#define CU_FUNC_ATTRIBUTE_PTX_VERSION           5
#define CU_FUNC_ATTRIBUTE_BINARY_VERSION        6

typedef struct FuncCacheEntry {
    uint64_t func_id;
    uint32_t num_gprs;
    uint32_t smem_size;
    uint32_t params_offset;
    uint32_t params_size;
} FuncCacheEntry;

/* ---- Global connection state ---- */
static CRITICAL_SECTION g_lock;
static BOOL             g_cs_inited = FALSE;
static BOOL             g_wsa_inited = FALSE;
static BOOL             g_inited = FALSE;
static SOCKET           g_sock = INVALID_SOCKET;
static NVGPUCudaHelloResp g_info;
static CUcontext        g_dummy_ctx = (CUcontext)(uintptr_t)0x5070C0DEULL;
static CUcontext        g_cur_ctx = NULL;
static int              g_primary_ref = 0;

static FuncCacheEntry  *g_funcs = NULL;
static size_t           g_func_cnt = 0;
static size_t           g_func_cap = 0;

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)hinst;
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        InitializeCriticalSection(&g_lock);
        g_cs_inited = TRUE;
    } else if (reason == DLL_PROCESS_DETACH) {
        if (g_sock != INVALID_SOCKET) {
            closesocket(g_sock);
            g_sock = INVALID_SOCKET;
        }
        if (g_wsa_inited) {
            WSACleanup();
            g_wsa_inited = FALSE;
        }
        free(g_funcs);
        g_funcs = NULL;
        if (g_cs_inited) {
            DeleteCriticalSection(&g_lock);
            g_cs_inited = FALSE;
        }
    }
    return TRUE;
}

static int tcp_send_all(SOCKET s, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        int chunk = len > (size_t)0x40000000U ? 0x40000000 : (int)len;
        int n = send(s, (const char *)p, chunk, 0);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static int tcp_recv_all(SOCKET s, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        int chunk = len > (size_t)0x40000000U ? 0x40000000 : (int)len;
        int n = recv(s, (char *)p, chunk, 0);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

static int load_auth_cookie(uint8_t out[NVGPU_CUDA_COOKIE_LEN]) {
    const char *env = getenv("NVGPU_CUDA_COOKIE");
    if (env && strlen(env) == NVGPU_CUDA_COOKIE_LEN * 2) {
        for (size_t i = 0; i < NVGPU_CUDA_COOKIE_LEN; i++) {
            unsigned int byte = 0;
            if (sscanf(env + i * 2, "%02x", &byte) != 1)
                return -1;
            out[i] = (uint8_t)byte;
        }
        return 0;
    }
    const char *paths[] = {
        "Z:\\tmp\\nvgpu_cuda_cookie",
        "/tmp/nvgpu_cuda_cookie",
    };
    for (size_t i = 0; i < 2; i++) {
        FILE *fp = fopen(paths[i], "rb");
        if (fp) {
            size_t n = fread(out, 1, NVGPU_CUDA_COOKIE_LEN, fp);
            fclose(fp);
            if (n == NVGPU_CUDA_COOKIE_LEN)
                return 0;
        }
    }
    return -1;
}

static CUresult rpc_call_locked(uint32_t op,
                                const void *req_hdr, size_t req_hdr_len,
                                const void *req_body, size_t req_body_len,
                                void *resp_buf, size_t resp_cap, uint32_t *out_resp_len) {
    if (g_sock == INVALID_SOCKET)
        return CUDA_ERROR_NOT_INITIALIZED;

    NVGPUCudaHdr hdr = {
        .magic = NVGPU_CUDA_RPC_MAGIC,
        .op = op,
        .payload_len = (uint32_t)(req_hdr_len + req_body_len),
        .status = 0,
    };
    if (tcp_send_all(g_sock, &hdr, sizeof(hdr)) != 0 ||
        (req_hdr_len > 0 && tcp_send_all(g_sock, req_hdr, req_hdr_len) != 0) ||
        (req_body_len > 0 && tcp_send_all(g_sock, req_body, req_body_len) != 0)) {
        closesocket(g_sock);
        g_sock = INVALID_SOCKET;
        return CUDA_ERROR_UNKNOWN;
    }

    NVGPUCudaHdr rh;
    if (tcp_recv_all(g_sock, &rh, sizeof(rh)) != 0 || rh.magic != NVGPU_CUDA_RPC_MAGIC) {
        closesocket(g_sock);
        g_sock = INVALID_SOCKET;
        return CUDA_ERROR_UNKNOWN;
    }

    size_t to_read = rh.payload_len;
    if (resp_buf && to_read <= resp_cap) {
        if (to_read > 0 && tcp_recv_all(g_sock, resp_buf, to_read) != 0) {
            closesocket(g_sock);
            g_sock = INVALID_SOCKET;
            return CUDA_ERROR_UNKNOWN;
        }
        if (out_resp_len) *out_resp_len = (uint32_t)to_read;
    } else if (to_read > 0) {
        /* Copy what fits and drain the rest */
        size_t keep = (resp_buf && resp_cap > 0) ? (to_read < resp_cap ? to_read : resp_cap) : 0;
        if (keep > 0 && tcp_recv_all(g_sock, resp_buf, keep) != 0) {
            closesocket(g_sock);
            g_sock = INVALID_SOCKET;
            return CUDA_ERROR_UNKNOWN;
        }
        size_t rem = to_read - keep;
        uint8_t sink[4096];
        while (rem > 0) {
            size_t chunk = rem > sizeof(sink) ? sizeof(sink) : rem;
            if (tcp_recv_all(g_sock, sink, chunk) != 0) {
                closesocket(g_sock);
                g_sock = INVALID_SOCKET;
                return CUDA_ERROR_UNKNOWN;
            }
            rem -= chunk;
        }
        if (out_resp_len) *out_resp_len = (uint32_t)keep;
    } else {
        if (out_resp_len) *out_resp_len = 0;
    }

    return rh.status;
}

static void cache_func_locked(const NVGPUCudaGetFuncResp *fr) {
    for (size_t i = 0; i < g_func_cnt; i++) {
        if (g_funcs[i].func_id == fr->func_id) {
            g_funcs[i].num_gprs = fr->num_gprs;
            g_funcs[i].smem_size = fr->smem_size;
            g_funcs[i].params_offset = fr->params_offset;
            g_funcs[i].params_size = fr->params_size;
            return;
        }
    }
    if (g_func_cnt == g_func_cap) {
        size_t nc = g_func_cap ? g_func_cap * 2 : 32;
        FuncCacheEntry *nf = (FuncCacheEntry *)realloc(g_funcs, nc * sizeof(*nf));
        if (!nf) return;
        g_funcs = nf;
        g_func_cap = nc;
    }
    g_funcs[g_func_cnt++] = (FuncCacheEntry){
        .func_id = fr->func_id,
        .num_gprs = fr->num_gprs,
        .smem_size = fr->smem_size,
        .params_offset = fr->params_offset,
        .params_size = fr->params_size,
    };
}

static const FuncCacheEntry *lookup_func_locked(uint64_t func_id) {
    for (size_t i = 0; i < g_func_cnt; i++) {
        if (g_funcs[i].func_id == func_id)
            return &g_funcs[i];
    }
    return NULL;
}

static CUresult ensure_connected_locked(void) {
    if (g_inited && g_sock != INVALID_SOCKET)
        return CUDA_SUCCESS;

    if (!g_wsa_inited) {
        WSADATA wd;
        if (WSAStartup(MAKEWORD(2, 2), &wd) != 0)
            return CUDA_ERROR_NO_DEVICE;
        g_wsa_inited = TRUE;
    }

    uint8_t cookie[NVGPU_CUDA_COOKIE_LEN];
    if (load_auth_cookie(cookie) != 0)
        return CUDA_ERROR_NO_DEVICE;

    const char *port_env = getenv("NVGPU_CUDA_PORT");
    int port = (port_env && port_env[0]) ? atoi(port_env) : NVGPU_CUDA_DEFAULT_PORT;
    if (port <= 0 || port > 65535)
        port = NVGPU_CUDA_DEFAULT_PORT;

    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET)
        return CUDA_ERROR_NO_DEVICE;

    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));

    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_port = htons((uint16_t)port);
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (connect(s, (struct sockaddr *)&sin, sizeof(sin)) != 0) {
        closesocket(s);
        return CUDA_ERROR_NO_DEVICE;
    }

    g_sock = s;
    NVGPUCudaHelloReq hreq;
    hreq.version = NVGPU_CUDA_RPC_VER;
    memcpy(hreq.cookie, cookie, NVGPU_CUDA_COOKIE_LEN);
    uint32_t rlen = 0;
    CUresult st = rpc_call_locked(NVGPU_COP_HELLO, &hreq, sizeof(hreq), NULL, 0,
                                  &g_info, sizeof(g_info), &rlen);
    if (st != CUDA_SUCCESS || rlen < sizeof(g_info)) {
        if (g_sock != INVALID_SOCKET) {
            closesocket(g_sock);
            g_sock = INVALID_SOCKET;
        }
        return st != CUDA_SUCCESS ? st : CUDA_ERROR_UNKNOWN;
    }
    g_inited = TRUE;
    return CUDA_SUCCESS;
}

/* ---- Error strings ---- */
static const char *err_name(CUresult err) {
    switch (err) {
    case CUDA_SUCCESS:                 return "CUDA_SUCCESS";
    case CUDA_ERROR_INVALID_VALUE:     return "CUDA_ERROR_INVALID_VALUE";
    case CUDA_ERROR_OUT_OF_MEMORY:     return "CUDA_ERROR_OUT_OF_MEMORY";
    case CUDA_ERROR_NOT_INITIALIZED:   return "CUDA_ERROR_NOT_INITIALIZED";
    case CUDA_ERROR_NO_DEVICE:         return "CUDA_ERROR_NO_DEVICE";
    case CUDA_ERROR_INVALID_DEVICE:    return "CUDA_ERROR_INVALID_DEVICE";
    case CUDA_ERROR_INVALID_IMAGE:     return "CUDA_ERROR_INVALID_IMAGE";
    case CUDA_ERROR_INVALID_CONTEXT:   return "CUDA_ERROR_INVALID_CONTEXT";
    case CUDA_ERROR_NO_BINARY_FOR_GPU: return "CUDA_ERROR_NO_BINARY_FOR_GPU";
    case CUDA_ERROR_FILE_NOT_FOUND:    return "CUDA_ERROR_FILE_NOT_FOUND";
    case CUDA_ERROR_NOT_FOUND:         return "CUDA_ERROR_NOT_FOUND";
    case CUDA_ERROR_NOT_READY:         return "CUDA_ERROR_NOT_READY";
    case CUDA_ERROR_LAUNCH_FAILED:     return "CUDA_ERROR_LAUNCH_FAILED";
    case CUDA_ERROR_NOT_SUPPORTED:     return "CUDA_ERROR_NOT_SUPPORTED";
    default:                           return "CUDA_ERROR_UNKNOWN";
    }
}

/* ---- Exported CUDA Driver API ---- */
CUresult WINAPI cuInit(unsigned int Flags) {
    (void)Flags;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    if (!g_inited) {
        LeaveCriticalSection(&g_lock);
        *driverVersion = 12080;
        return CUDA_SUCCESS;
    }
    *driverVersion = (int)(g_info.driver_version ? g_info.driver_version : 12080U);
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuGetErrorName(CUresult error, const char **pStr) {
    if (!pStr) return CUDA_ERROR_INVALID_VALUE;
    *pStr = err_name(error);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuGetErrorString(CUresult error, const char **pStr) {
    return cuGetErrorName(error, pStr);
}

CUresult WINAPI cuDeviceGetCount(int *count) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    LeaveCriticalSection(&g_lock);
    *count = (st == CUDA_SUCCESS) ? 1 : 0;
    return st;
}

CUresult WINAPI cuDeviceGet(CUdevice *device, int ordinal) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult WINAPI cuDeviceGetName(char *name, int len, CUdevice dev) {
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    if (st == CUDA_SUCCESS) {
        snprintf(name, (size_t)len, "%s", g_info.device_name[0] ? g_info.device_name : "NVIDIA GeForce RTX 5070");
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    if (st == CUDA_SUCCESS) *bytes = (size_t)g_info.total_vram;
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDeviceTotalMem(unsigned int *bytes, CUdevice dev) {
    size_t sz = 0;
    CUresult st = cuDeviceTotalMem_v2(&sz, dev);
    if (st == CUDA_SUCCESS && bytes)
        *bytes = sz > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (unsigned int)sz;
    return st;
}

CUresult WINAPI cuDeviceComputeCapability(int *major, int *minor, CUdevice dev) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    if (st == CUDA_SUCCESS) {
        if (major) *major = (int)g_info.cc_major;
        if (minor) *minor = (int)g_info.cc_minor;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    if (st != CUDA_SUCCESS) {
        LeaveCriticalSection(&g_lock);
        return st;
    }
    int v = 0;
    switch (attrib) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:             v = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:                   v = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:                   v = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:                   v = 64; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:                    v = 0x7FFFFFFF; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:                    v = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:                    v = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:       v = 49152; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: v = 232448; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: v = 233472; break;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:             v = 65536; break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE:                         v = (int)(g_info.warp_size ? g_info.warp_size : 32); break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:           v = 65536; break;
    case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:                        v = (int)g_info.clock_khz; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:                 v = (int)g_info.mem_clock_khz; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:           v = 192; break;
    case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:                     v = (int)g_info.l2_cache_bytes; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:              v = (int)g_info.mp_count; break;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR:    v = (int)(g_info.max_warps_per_mp * 32U); break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:          v = (int)g_info.cc_major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:          v = (int)g_info.cc_minor; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:                v = 1; break;
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:               v = 1; break;
    case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:                v = 2; break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:                v = 1; break;
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:                    v = 0; break;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED:                        v = 0; break;
    default:                                                    v = 0; break;
    }
    *pi = v;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuDeviceGetUuid(unsigned char uuid[16], CUdevice dev) {
    if (!uuid || dev != 0) return CUDA_ERROR_INVALID_VALUE;
    static const unsigned char k_uuid[16] = {
        0x50,0x70,0x67,0x62,0x32,0x30,0x35,0x00,0xde,0xad,0xbe,0xef,0x00,0x00,0x50,0x70
    };
    memcpy(uuid, k_uuid, 16);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuDeviceGetUuid_v2(unsigned char uuid[16], CUdevice dev) {
    return cuDeviceGetUuid(uuid, dev);
}

/* ---- Contexts ---- */
CUresult WINAPI cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    (void)flags;
    if (!pctx || dev != 0) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    if (st == CUDA_SUCCESS) {
        g_cur_ctx = g_dummy_ctx;
        *pctx = g_dummy_ctx;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    return cuCtxCreate_v2(pctx, flags, dev);
}

CUresult WINAPI cuCtxDestroy_v2(CUcontext ctx) {
    (void)ctx;
    EnterCriticalSection(&g_lock);
    if (g_inited && g_sock != INVALID_SOCKET)
        (void)rpc_call_locked(NVGPU_COP_CTX_SYNC, NULL, 0, NULL, 0, NULL, 0, NULL);
    g_cur_ctx = NULL;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxDestroy(CUcontext ctx) {
    return cuCtxDestroy_v2(ctx);
}

CUresult WINAPI cuCtxSetCurrent(CUcontext ctx) {
    EnterCriticalSection(&g_lock);
    g_cur_ctx = ctx;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxGetCurrent(CUcontext *pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    *pctx = g_cur_ctx;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxPushCurrent_v2(CUcontext ctx) {
    return cuCtxSetCurrent(ctx);
}

CUresult WINAPI cuCtxPopCurrent_v2(CUcontext *pctx) {
    return cuCtxGetCurrent(pctx);
}

CUresult WINAPI cuCtxGetDevice(CUdevice *device) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
    (void)ctx;
    if (!version) return CUDA_ERROR_INVALID_VALUE;
    *version = 3020;
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxSynchronize(void) {
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_CTX_SYNC, NULL, 0, NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    if (!pctx || dev != 0) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_connected_locked();
    if (st == CUDA_SUCCESS) {
        g_primary_ref++;
        g_cur_ctx = g_dummy_ctx;
        *pctx = g_dummy_ctx;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    if (g_primary_ref > 0) g_primary_ref--;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuDevicePrimaryCtxRelease(CUdevice dev) {
    return cuDevicePrimaryCtxRelease_v2(dev);
}

CUresult WINAPI cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    if (flags) *flags = 0;
    if (active) *active = g_primary_ref > 0 ? 1 : 0;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

/* ---- Memory ---- */
CUresult WINAPI cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    if (!dptr) return CUDA_ERROR_INVALID_VALUE;
    NVGPUCudaMemAllocReq req = { .size = (uint64_t)bytesize, .align = 65536ULL };
    NVGPUCudaMemAllocResp resp = { 0 };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEM_ALLOC, &req, sizeof(req), NULL, 0,
                                  &resp, sizeof(resp), &rlen);
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *dptr = resp.dev_ptr;
    return st;
}

CUresult WINAPI cuMemAlloc(CUdeviceptr *dptr, unsigned int bytesize) {
    return cuMemAlloc_v2(dptr, (size_t)bytesize);
}

CUresult WINAPI cuMemFree_v2(CUdeviceptr dptr) {
    NVGPUCudaMemFreeReq req = { .dev_ptr = dptr };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEM_FREE, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemFree(CUdeviceptr dptr) {
    return cuMemFree_v2(dptr);
}

CUresult WINAPI cuMemGetInfo_v2(size_t *free_b, size_t *total_b) {
    NVGPUCudaMemInfoResp resp = { 0, 0 };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEM_GET_INFO, NULL, 0, NULL, 0,
                                  &resp, sizeof(resp), &rlen);
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) {
        if (free_b) *free_b = (size_t)resp.free_bytes;
        if (total_b) *total_b = (size_t)resp.total_bytes;
    }
    return st;
}

CUresult WINAPI cuMemGetInfo(unsigned int *free_b, unsigned int *total_b) {
    size_t f = 0, t = 0;
    CUresult st = cuMemGetInfo_v2(&f, &t);
    if (st == CUDA_SUCCESS) {
        if (free_b) *free_b = f > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (unsigned int)f;
        if (total_b) *total_b = t > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (unsigned int)t;
    }
    return st;
}

CUresult WINAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) {
    if (ByteCount > 0 && !srcHost) return CUDA_ERROR_INVALID_VALUE;
    NVGPUCudaMemcpyHdr req = {
        .dst = dstDevice,
        .src = 0,
        .size = (uint64_t)ByteCount,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEMCPY_H2D, &req, sizeof(req),
                                  srcHost, ByteCount, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    return cuMemcpyHtoDAsync_v2(dstDevice, srcHost, ByteCount, NULL);
}

CUresult WINAPI cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, unsigned int ByteCount) {
    return cuMemcpyHtoDAsync_v2(dstDevice, srcHost, (size_t)ByteCount, NULL);
}

CUresult WINAPI cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    if (ByteCount > 0 && !dstHost) return CUDA_ERROR_INVALID_VALUE;
    NVGPUCudaMemcpyHdr req = {
        .dst = 0,
        .src = srcDevice,
        .size = (uint64_t)ByteCount,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEMCPY_D2H, &req, sizeof(req), NULL, 0,
                                  dstHost, ByteCount, &rlen);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoHAsync_v2(dstHost, srcDevice, ByteCount, NULL);
}

CUresult WINAPI cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, unsigned int ByteCount) {
    return cuMemcpyDtoHAsync_v2(dstHost, srcDevice, (size_t)ByteCount, NULL);
}

CUresult WINAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    NVGPUCudaMemcpyHdr req = {
        .dst = dstDevice,
        .src = srcDevice,
        .size = (uint64_t)ByteCount,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEMCPY_D2D, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, NULL);
}

CUresult WINAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
    NVGPUCudaMemsetReq req = {
        .dst = dstDevice, .value = uc, .elem_size = 1,
        .count = (uint64_t)N, .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEMSET_D8, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    return cuMemsetD8Async(dstDevice, uc, N, NULL);
}

CUresult WINAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    NVGPUCudaMemsetReq req = {
        .dst = dstDevice, .value = ui, .elem_size = 4,
        .count = (uint64_t)N, .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MEMSET_D32, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    return cuMemsetD32Async(dstDevice, ui, N, NULL);
}

/* ---- Modules & Functions ---- */
CUresult WINAPI cuModuleLoadData(CUmodule *module, const void *image) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    /* Infer size for known containers: NVS1, Fatbin (0xBA55ED50), or ELF64 */
    size_t sz = 0;
    const uint8_t *p = (const uint8_t *)image;
    uint32_t magic = 0;
    memcpy(&magic, p, 4);
    if (magic == 0x3153564EU) { /* "NVS1" RawSassHdr: code_size at offset 28, total header 96 bytes */
        uint32_t code_sz = 0;
        memcpy(&code_sz, p + 28, 4);
        sz = 96 + (size_t)code_sz;
    } else if (magic == 0xBA55ED50U) { /* FatbinHdr */
        uint16_t hdr_sz = 0;
        uint64_t body_sz = 0;
        memcpy(&hdr_sz, p + 6, 2);
        memcpy(&body_sz, p + 8, 8);
        sz = (size_t)hdr_sz + (size_t)body_sz;
    } else if (memcmp(p, "\x7f""ELF", 4) == 0) {
        uint64_t e_shoff = 0;
        uint16_t e_shentsize = 0, e_shnum = 0;
        memcpy(&e_shoff, p + 40, 8);
        memcpy(&e_shentsize, p + 58, 2);
        memcpy(&e_shnum, p + 60, 2);
        sz = (size_t)(e_shoff + (uint64_t)e_shentsize * e_shnum);
        for (uint16_t i = 0; i < e_shnum; i++) {
            const uint8_t *sh = p + e_shoff + (size_t)i * e_shentsize;
            uint32_t sh_type = 0;
            uint64_t sh_off = 0, sh_sz = 0;
            memcpy(&sh_type, sh + 4, 4);
            memcpy(&sh_off, sh + 24, 8);
            memcpy(&sh_sz, sh + 32, 8);
            if (sh_type != 8 /* SHT_NOBITS */ && sh_off + sh_sz > sz)
                sz = (size_t)(sh_off + sh_sz);
        }
    } else {
        return CUDA_ERROR_INVALID_IMAGE;
    }

    NVGPUCudaModResp resp = { 0 };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MODULE_LOAD, NULL, 0, image, sz,
                                  &resp, sizeof(resp), &rlen);
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *module = (CUmodule)(uintptr_t)resp.mod_id;
    return st;
}

CUresult WINAPI cuModuleLoadDataEx(CUmodule *module, const void *image,
                                   unsigned int numOptions, void *options, void **optionValues) {
    (void)numOptions; (void)options; (void)optionValues;
    return cuModuleLoadData(module, image);
}

CUresult WINAPI cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
    return cuModuleLoadData(module, fatCubin);
}

CUresult WINAPI cuModuleLoad(CUmodule *module, const char *fname) {
    if (!module || !fname) return CUDA_ERROR_INVALID_VALUE;
    FILE *fp = fopen(fname, "rb");
    if (!fp) return CUDA_ERROR_FILE_NOT_FOUND;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > (64L << 20)) {
        fclose(fp);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(fp);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    size_t n = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (n != (size_t)sz) {
        free(buf);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    NVGPUCudaModResp resp = { 0 };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MODULE_LOAD, NULL, 0, buf, (size_t)sz,
                                  &resp, sizeof(resp), &rlen);
    LeaveCriticalSection(&g_lock);
    free(buf);
    if (st == CUDA_SUCCESS) *module = (CUmodule)(uintptr_t)resp.mod_id;
    return st;
}

CUresult WINAPI cuModuleUnload(CUmodule hmod) {
    uint64_t mid = (uint64_t)(uintptr_t)hmod;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MODULE_UNLOAD, &mid, sizeof(mid), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    if (!hfunc || !name) return CUDA_ERROR_INVALID_VALUE;
    NVGPUCudaGetFuncReq req;
    memset(&req, 0, sizeof(req));
    req.mod_id = (uint64_t)(uintptr_t)hmod;
    snprintf(req.name, sizeof(req.name), "%s", name);
    NVGPUCudaGetFuncResp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_MODULE_GET_FUNC, &req, sizeof(req), NULL, 0,
                                  &resp, sizeof(resp), &rlen);
    if (st == CUDA_SUCCESS) {
        cache_func_locked(&resp);
        *hfunc = (CUfunction)(uintptr_t)resp.func_id;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    const FuncCacheEntry *fe = lookup_func_locked((uint64_t)(uintptr_t)hfunc);
    if (!fe) {
        LeaveCriticalSection(&g_lock);
        return CUDA_ERROR_NOT_FOUND;
    }
    switch (attrib) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:     *pi = (int)fe->smem_size; break;
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:      *pi = 0; break;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:      *pi = 0; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS:              *pi = (int)(fe->num_gprs ? fe->num_gprs : 32); break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION:           *pi = 120; break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION:        *pi = 120; break;
    default:                                      *pi = 0; break;
    }
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuLaunchKernel(CUfunction f,
                               unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                               unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                               unsigned int sharedMemBytes,
                               CUstream hStream,
                               void **kernelParams,
                               void **extra) {
    const uint8_t *pbytes = NULL;
    uint32_t psize = 0;
    uint8_t *temp_buf = NULL;

    if (extra) {
        const void *buf_ptr = NULL;
        size_t buf_sz = 0;
        for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; i++) {
            if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) {
                buf_ptr = extra[++i];
            } else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) {
                const size_t *szp = (const size_t *)extra[++i];
                if (szp) buf_sz = *szp;
            }
        }
        if (buf_ptr && buf_sz > 0) {
            pbytes = (const uint8_t *)buf_ptr;
            psize = (uint32_t)buf_sz;
        }
    } else if (kernelParams) {
        EnterCriticalSection(&g_lock);
        const FuncCacheEntry *fe = lookup_func_locked((uint64_t)(uintptr_t)f);
        uint32_t expected = fe ? fe->params_size : 0;
        LeaveCriticalSection(&g_lock);
        if (expected > 0) {
            temp_buf = (uint8_t *)calloc(1, expected);
            if (!temp_buf) return CUDA_ERROR_OUT_OF_MEMORY;
            uint32_t off = 0;
            for (uint32_t idx = 0; off < expected && kernelParams[idx] != NULL; idx++) {
                uint32_t step = (expected - off >= 8U) ? 8U : (expected - off);
                memcpy(temp_buf + off, kernelParams[idx], step);
                off += step;
            }
            pbytes = temp_buf;
            psize = expected;
        }
    }

    NVGPUCudaLaunchReq req = {
        .func_id = (uint64_t)(uintptr_t)f,
        .grid_x = gridDimX ? gridDimX : 1U,
        .grid_y = gridDimY ? gridDimY : 1U,
        .grid_z = gridDimZ ? gridDimZ : 1U,
        .block_x = blockDimX ? blockDimX : 1U,
        .block_y = blockDimY ? blockDimY : 1U,
        .block_z = blockDimZ ? blockDimZ : 1U,
        .shared_mem_bytes = sharedMemBytes,
        .param_bytes = psize,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };

    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_LAUNCH_KERNEL, &req, sizeof(req),
                                  pbytes, psize, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    free(temp_buf);
    return st;
}

/* ---- Streams & Events ---- */
CUresult WINAPI cuStreamCreate(CUstream *phStream, unsigned int Flags) {
    (void)Flags;
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    NVGPUCudaHandleResp resp = { 0 };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_STREAM_CREATE, NULL, 0, NULL, 0,
                                  &resp, sizeof(resp), &rlen);
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *phStream = (CUstream)(uintptr_t)resp.handle;
    return st;
}

CUresult WINAPI cuStreamDestroy_v2(CUstream hStream) {
    NVGPUCudaStreamEventReq req = { .stream_id = (uint64_t)(uintptr_t)hStream };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_STREAM_DESTROY, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuStreamDestroy(CUstream hStream) {
    return cuStreamDestroy_v2(hStream);
}

CUresult WINAPI cuStreamSynchronize(CUstream hStream) {
    NVGPUCudaStreamEventReq req = { .stream_id = (uint64_t)(uintptr_t)hStream };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_STREAM_SYNC, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    (void)Flags;
    NVGPUCudaStreamEventReq req = {
        .stream_id = (uint64_t)(uintptr_t)hStream,
        .event_id = (uint64_t)(uintptr_t)hEvent,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_STREAM_WAIT_EVENT, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventCreate(CUevent *phEvent, unsigned int Flags) {
    (void)Flags;
    if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
    NVGPUCudaHandleResp resp = { 0 };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_EVENT_CREATE, NULL, 0, NULL, 0,
                                  &resp, sizeof(resp), &rlen);
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *phEvent = (CUevent)(uintptr_t)resp.handle;
    return st;
}

CUresult WINAPI cuEventDestroy_v2(CUevent hEvent) {
    NVGPUCudaStreamEventReq req = { .event_id = (uint64_t)(uintptr_t)hEvent };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_EVENT_DESTROY, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventDestroy(CUevent hEvent) {
    return cuEventDestroy_v2(hEvent);
}

CUresult WINAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
    NVGPUCudaStreamEventReq req = {
        .stream_id = (uint64_t)(uintptr_t)hStream,
        .event_id = (uint64_t)(uintptr_t)hEvent,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_EVENT_RECORD, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventSynchronize(CUevent hEvent) {
    NVGPUCudaStreamEventReq req = { .event_id = (uint64_t)(uintptr_t)hEvent };
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_EVENT_SYNC, &req, sizeof(req), NULL, 0, NULL, 0, NULL);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    if (!pMilliseconds) return CUDA_ERROR_INVALID_VALUE;
    NVGPUCudaStreamEventReq req = {
        .event_id = (uint64_t)(uintptr_t)hStart,
        .event2_id = (uint64_t)(uintptr_t)hEnd,
    };
    NVGPUCudaElapsedResp resp = { 0.0f };
    uint32_t rlen = 0;
    EnterCriticalSection(&g_lock);
    CUresult st = rpc_call_locked(NVGPU_COP_EVENT_ELAPSED, &req, sizeof(req), NULL, 0,
                                  &resp, sizeof(resp), &rlen);
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *pMilliseconds = resp.ms;
    return st;
}

/* ---- cuGetProcAddress ---- */
typedef struct ProcEntry {
    const char *name;
    void       *fn;
} ProcEntry;

static const ProcEntry g_procs[] = {
    { "cuInit", (void *)cuInit },
    { "cuDriverGetVersion", (void *)cuDriverGetVersion },
    { "cuGetErrorName", (void *)cuGetErrorName },
    { "cuGetErrorString", (void *)cuGetErrorString },
    { "cuDeviceGetCount", (void *)cuDeviceGetCount },
    { "cuDeviceGet", (void *)cuDeviceGet },
    { "cuDeviceGetName", (void *)cuDeviceGetName },
    { "cuDeviceTotalMem", (void *)cuDeviceTotalMem_v2 },
    { "cuDeviceTotalMem_v2", (void *)cuDeviceTotalMem_v2 },
    { "cuDeviceComputeCapability", (void *)cuDeviceComputeCapability },
    { "cuDeviceGetAttribute", (void *)cuDeviceGetAttribute },
    { "cuDeviceGetUuid", (void *)cuDeviceGetUuid },
    { "cuDeviceGetUuid_v2", (void *)cuDeviceGetUuid_v2 },
    { "cuCtxCreate", (void *)cuCtxCreate_v2 },
    { "cuCtxCreate_v2", (void *)cuCtxCreate_v2 },
    { "cuCtxDestroy", (void *)cuCtxDestroy_v2 },
    { "cuCtxDestroy_v2", (void *)cuCtxDestroy_v2 },
    { "cuCtxSetCurrent", (void *)cuCtxSetCurrent },
    { "cuCtxGetCurrent", (void *)cuCtxGetCurrent },
    { "cuCtxPushCurrent", (void *)cuCtxPushCurrent_v2 },
    { "cuCtxPushCurrent_v2", (void *)cuCtxPushCurrent_v2 },
    { "cuCtxPopCurrent", (void *)cuCtxPopCurrent_v2 },
    { "cuCtxPopCurrent_v2", (void *)cuCtxPopCurrent_v2 },
    { "cuCtxGetDevice", (void *)cuCtxGetDevice },
    { "cuCtxGetApiVersion", (void *)cuCtxGetApiVersion },
    { "cuCtxSynchronize", (void *)cuCtxSynchronize },
    { "cuDevicePrimaryCtxRetain", (void *)cuDevicePrimaryCtxRetain },
    { "cuDevicePrimaryCtxRelease", (void *)cuDevicePrimaryCtxRelease_v2 },
    { "cuDevicePrimaryCtxRelease_v2", (void *)cuDevicePrimaryCtxRelease_v2 },
    { "cuDevicePrimaryCtxGetState", (void *)cuDevicePrimaryCtxGetState },
    { "cuMemAlloc", (void *)cuMemAlloc_v2 },
    { "cuMemAlloc_v2", (void *)cuMemAlloc_v2 },
    { "cuMemFree", (void *)cuMemFree_v2 },
    { "cuMemFree_v2", (void *)cuMemFree_v2 },
    { "cuMemGetInfo", (void *)cuMemGetInfo_v2 },
    { "cuMemGetInfo_v2", (void *)cuMemGetInfo_v2 },
    { "cuMemcpyHtoD", (void *)cuMemcpyHtoD_v2 },
    { "cuMemcpyHtoD_v2", (void *)cuMemcpyHtoD_v2 },
    { "cuMemcpyHtoDAsync", (void *)cuMemcpyHtoDAsync_v2 },
    { "cuMemcpyHtoDAsync_v2", (void *)cuMemcpyHtoDAsync_v2 },
    { "cuMemcpyDtoH", (void *)cuMemcpyDtoH_v2 },
    { "cuMemcpyDtoH_v2", (void *)cuMemcpyDtoH_v2 },
    { "cuMemcpyDtoHAsync", (void *)cuMemcpyDtoHAsync_v2 },
    { "cuMemcpyDtoHAsync_v2", (void *)cuMemcpyDtoHAsync_v2 },
    { "cuMemcpyDtoD", (void *)cuMemcpyDtoD_v2 },
    { "cuMemcpyDtoD_v2", (void *)cuMemcpyDtoD_v2 },
    { "cuMemcpyDtoDAsync", (void *)cuMemcpyDtoDAsync_v2 },
    { "cuMemcpyDtoDAsync_v2", (void *)cuMemcpyDtoDAsync_v2 },
    { "cuMemsetD8", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8_v2", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8Async", (void *)cuMemsetD8Async },
    { "cuMemsetD32", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32_v2", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32Async", (void *)cuMemsetD32Async },
    { "cuModuleLoad", (void *)cuModuleLoad },
    { "cuModuleLoadData", (void *)cuModuleLoadData },
    { "cuModuleLoadDataEx", (void *)cuModuleLoadDataEx },
    { "cuModuleLoadFatBinary", (void *)cuModuleLoadFatBinary },
    { "cuModuleUnload", (void *)cuModuleUnload },
    { "cuModuleGetFunction", (void *)cuModuleGetFunction },
    { "cuFuncGetAttribute", (void *)cuFuncGetAttribute },
    { "cuLaunchKernel", (void *)cuLaunchKernel },
    { "cuStreamCreate", (void *)cuStreamCreate },
    { "cuStreamDestroy", (void *)cuStreamDestroy_v2 },
    { "cuStreamDestroy_v2", (void *)cuStreamDestroy_v2 },
    { "cuStreamSynchronize", (void *)cuStreamSynchronize },
    { "cuStreamWaitEvent", (void *)cuStreamWaitEvent },
    { "cuEventCreate", (void *)cuEventCreate },
    { "cuEventDestroy", (void *)cuEventDestroy_v2 },
    { "cuEventDestroy_v2", (void *)cuEventDestroy_v2 },
    { "cuEventRecord", (void *)cuEventRecord },
    { "cuEventSynchronize", (void *)cuEventSynchronize },
    { "cuEventElapsedTime", (void *)cuEventElapsedTime },
    { NULL, NULL },
};

CUresult WINAPI cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    (void)cudaVersion; (void)flags;
    if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
    for (size_t i = 0; g_procs[i].name != NULL; i++) {
        if (strcmp(symbol, g_procs[i].name) == 0) {
            *pfn = g_procs[i].fn;
            return CUDA_SUCCESS;
        }
    }
    *pfn = NULL;
    return CUDA_ERROR_NOT_FOUND;
}

CUresult WINAPI cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion,
                                    uint64_t flags, int *symbolStatus) {
    CUresult st = cuGetProcAddress(symbol, pfn, cudaVersion, flags);
    if (symbolStatus) *symbolStatus = (st == CUDA_SUCCESS) ? 0 : 1;
    return st;
}
