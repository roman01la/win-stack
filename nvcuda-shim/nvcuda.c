/*
 * nvcuda.c — Wine builtin Windows x86_64 CUDA Driver API DLL
 *
 * Zero TCP, zero Winsock, zero auth cookie. Dispatches directly into the paired
 * macOS x86_64 Unix library (x86_64-unix/nvcuda.so) via Wine's Unix-call ABI
 * (__wine_unix_call_dispatcher), driving RTX 5070 through libnvgpu_compute.dylib
 * over nvgpu-brokerd's zero-copy shm + Unix domain socket.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvcuda_unix.h"

/* ---- Wine 11 Unix-callout ABI ---- */
extern IMAGE_DOS_HEADER __ImageBase;

typedef int32_t  NTSTATUS;
typedef uint64_t unixlib_handle_t;
typedef NTSTATUS (WINAPI *pfn_NtQueryVirtualMemory)(
    HANDLE ProcessHandle, PVOID BaseAddress, uint32_t MemoryInformationClass,
    PVOID MemoryInformation, SIZE_T MemoryInformationLength, PSIZE_T ReturnLength);
typedef NTSTATUS (WINAPI *unix_call_dispatcher_t)(
    unixlib_handle_t handle, unsigned int code, void *args);

#define MemoryWineUnixFuncs 1000U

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
    CUcontext ctx;
    uint64_t mod_id;
    uint64_t func_id;
    uint32_t num_gprs;
    uint32_t smem_size;
    uint32_t slm_size;
    uint32_t const_size;
} FuncCacheEntry;

/* ---- Global state ---- */
static CRITICAL_SECTION       g_lock;
static BOOL                   g_cs_inited = FALSE;
static unixlib_handle_t       g_unix_handle = 0;
static unix_call_dispatcher_t g_unix_dispatch = NULL;
static BOOL                   g_inited = FALSE;
static nvgpu_cuda_init_args   g_info;
static CUcontext g_primary;
static DWORD g_tls = TLS_OUT_OF_INDEXES;
typedef struct ContextFrame {
    CUcontext ctx;
    struct ContextFrame *prev;
} ContextFrame;

static ContextFrame *top(void) { return TlsGetValue(g_tls); }
static CUcontext current(void) { ContextFrame *f = top(); return f ? f->ctx : NULL; }
static CUresult push(CUcontext ctx) {
    ContextFrame *f = malloc(sizeof(*f));
    if (!f) return CUDA_ERROR_OUT_OF_MEMORY;
    *f = (ContextFrame){ctx, top()};
    if (!TlsSetValue(g_tls, f)) { free(f); return CUDA_ERROR_OUT_OF_MEMORY; }
    return CUDA_SUCCESS;
}
static void pop(void) {
    ContextFrame *f = top();
    if (f) { TlsSetValue(g_tls, f->prev); free(f); }
}
static int                    g_primary_ref = 0;

static FuncCacheEntry        *g_funcs = NULL;
static size_t                 g_func_cnt = 0;
static size_t                 g_func_cap = 0;

static BOOL ensure_unix_dispatcher_locked(void) {
    if (g_unix_dispatch && g_unix_handle) return TRUE;
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    if (!ntdll) return FALSE;
    pfn_NtQueryVirtualMemory pNtQVM =
        (pfn_NtQueryVirtualMemory)(void *)GetProcAddress(ntdll, "NtQueryVirtualMemory");
    unix_call_dispatcher_t *pdisp =
        (unix_call_dispatcher_t *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher");
    if (!pNtQVM || !pdisp || !*pdisp) return FALSE;

    unixlib_handle_t handle = 0;
    NTSTATUS st = pNtQVM((HANDLE)(intptr_t)-1, &__ImageBase, MemoryWineUnixFuncs,
                         &handle, sizeof(handle), NULL);
    if (st != 0 || handle == 0) return FALSE;

    g_unix_handle = handle;
    g_unix_dispatch = *pdisp;
    return TRUE;
}

static inline NTSTATUS unix_call(unsigned int op, void *args) {
    NTSTATUS status = g_unix_dispatch(g_unix_handle, op, args);
    if (status) *(int32_t *)args = CUDA_ERROR_UNKNOWN;
    return status;
}

static CUresult ensure_inited_locked(void) {
    if (g_inited && g_unix_dispatch && g_unix_handle)
        return CUDA_SUCCESS;
    if (!ensure_unix_dispatcher_locked())
        return CUDA_ERROR_NO_DEVICE;
    memset(&g_info, 0, sizeof(g_info));
    g_info.driver_version = NVGPU_CUDA_ABI;
    if (unix_call(NVGPU_CUDA_OP_INIT, &g_info) != 0)
        return CUDA_ERROR_NO_DEVICE;
    if (g_info.cu_result != CUDA_SUCCESS)
        return g_info.cu_result;
    if (g_info.abi_ack != NVGPU_CUDA_ABI) return CUDA_ERROR_NOT_SUPPORTED;
    g_inited = TRUE;
    return CUDA_SUCCESS;
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)hinst;
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        g_tls = TlsAlloc();
        if (g_tls == TLS_OUT_OF_INDEXES) return FALSE;
        InitializeCriticalSection(&g_lock);
        g_cs_inited = TRUE;
    } else if (reason == DLL_THREAD_DETACH || reason == DLL_PROCESS_DETACH) {
        if (g_tls != TLS_OUT_OF_INDEXES) while (top()) pop();
        if (reason == DLL_THREAD_DETACH) return TRUE;
        if (g_tls != TLS_OUT_OF_INDEXES) TlsFree(g_tls);
        if (g_inited && g_unix_dispatch && g_unix_handle) {
            nvgpu_cuda_result_args a = { 0, 0 };
            (void)unix_call(NVGPU_CUDA_OP_SHUTDOWN, &a);
            g_inited = FALSE;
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

static CUresult cache_func_locked(const nvgpu_cuda_get_func_args *fr) {
    for (size_t i = 0; i < g_func_cnt; i++) {
        if (g_funcs[i].func_id == fr->func_id) {
            g_funcs[i].num_gprs = fr->num_gprs;
            g_funcs[i].smem_size = fr->smem_size;
            g_funcs[i].slm_size = fr->slm_size;
            g_funcs[i].const_size = fr->const_size;
            return CUDA_SUCCESS;
        }
    }
    if (g_func_cnt == g_func_cap) {
        size_t nc = g_func_cap ? g_func_cap * 2 : 32;
        FuncCacheEntry *nf = (FuncCacheEntry *)realloc(g_funcs, nc * sizeof(*nf));
        if (!nf) return CUDA_ERROR_OUT_OF_MEMORY;
        g_funcs = nf;
        g_func_cap = nc;
    }
    g_funcs[g_func_cnt++] = (FuncCacheEntry){
        .ctx = current(), .mod_id = fr->mod_id,
        .func_id = fr->func_id,
        .num_gprs = fr->num_gprs,
        .smem_size = fr->smem_size,
        .slm_size = fr->slm_size,
        .const_size = fr->const_size,
    };
    return CUDA_SUCCESS;
}

static const FuncCacheEntry *lookup_func_locked(uint64_t func_id) {
    for (size_t i = 0; i < g_func_cnt; i++) {
        if (g_funcs[i].ctx == current() && g_funcs[i].func_id == func_id)
            return &g_funcs[i];
    }
    return NULL;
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
    if (Flags) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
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
    CUresult st = ensure_inited_locked();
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
    CUresult st = ensure_inited_locked();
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
    CUresult st = ensure_inited_locked();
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
    CUresult st = ensure_inited_locked();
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
    CUresult st = ensure_inited_locked();
    if (st != CUDA_SUCCESS) {
        LeaveCriticalSection(&g_lock);
        return st;
    }
    int v = 0;
    switch (attrib) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:                v = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:                      v = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:                      v = 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:                      v = 64; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:                       v = 0x7FFFFFFF; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:                       v = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:                       v = 65535; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:          v = 49152; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:    v = 99 * 1024; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: v = 100 * 1024; break;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY:                v = 65536; break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE:                            v = (int)(g_info.warp_size ? g_info.warp_size : 32); break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:              v = 65536; break;
    case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:                           v = (int)g_info.clock_khz; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE:                    v = (int)g_info.mem_clock_khz; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH:              v = 192; break;
    case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:                        v = (int)g_info.l2_cache_bytes; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:                 v = (int)g_info.mp_count; break;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR:       v = (int)(g_info.max_warps_per_mp * 32U); break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:             v = (int)g_info.cc_major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:             v = (int)g_info.cc_minor; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:                   v = 1; break;
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:                  v = 1; break;
    case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:                   v = 1; break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:                   v = 0; break;
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED:  v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:                       v = 0; break;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED:                           v = 0; break;
    default: LeaveCriticalSection(&g_lock); return CUDA_ERROR_INVALID_VALUE;
    }
    *pi = v;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuDeviceGetUuid(unsigned char uuid[16], CUdevice dev) {
    if (!uuid || dev != 0) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    if (st == CUDA_SUCCESS) memcpy(uuid, g_info.uuid, 16);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDeviceGetUuid_v2(unsigned char uuid[16], CUdevice dev) {
    return cuDeviceGetUuid(uuid, dev);
}

/* All context operations, including selection and the following Unix call,
 * run under g_lock. Thread-local stacks cannot select a destroyed backend. */
static CUresult context_locked(unsigned action, CUcontext *ctx) {
    CUresult st = ensure_inited_locked();
    if (st != CUDA_SUCCESS) return st;
    nvgpu_cuda_context_args a = {.action = action, .id = (uintptr_t)*ctx};
    unix_call(NVGPU_CUDA_OP_CONTEXT, &a);
    if (a.cu_result == CUDA_SUCCESS) *ctx = (CUcontext)(uintptr_t)a.id;
    return a.cu_result;
}

static CUresult require_context_locked(void) {
    CUcontext ctx = current();
    return ctx ? context_locked(CUDA_SELECT, &ctx) : CUDA_ERROR_INVALID_CONTEXT;
}

static void invalidate_functions_locked(CUcontext ctx, uint64_t module) {
    for (size_t i = 0; i < g_func_cnt;) {
        if (g_funcs[i].ctx == ctx && (!module || g_funcs[i].mod_id == module))
            g_funcs[i] = g_funcs[--g_func_cnt];
        else i++;
    }
}

CUresult WINAPI cuCtxCreate_v2(CUcontext *pctx, unsigned flags, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    if (flags & ~8u) return CUDA_ERROR_NOT_SUPPORTED; /* CU_CTX_MAP_HOST */
    EnterCriticalSection(&g_lock);
    CUcontext ctx = NULL;
    CUresult st = context_locked(CUDA_CREATE, &ctx);
    if (!st) {
        st = push(ctx);
        if (st) context_locked(CUDA_DESTROY, &ctx);
        else *pctx = ctx;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    return cuCtxCreate_v2(pctx, flags, dev);
}

static CUresult destroy_locked(CUcontext ctx) {
    CUresult st = context_locked(CUDA_DESTROY, &ctx);
    if (!st) {
        invalidate_functions_locked(ctx, 0);
        if (current() == ctx) pop();
    }
    return st;
}

CUresult WINAPI cuCtxDestroy_v2(CUcontext ctx) {
    EnterCriticalSection(&g_lock);
    CUresult st = (!ctx || ctx == g_primary) ? CUDA_ERROR_INVALID_CONTEXT : destroy_locked(ctx);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxDestroy(CUcontext ctx) { return cuCtxDestroy_v2(ctx); }

CUresult WINAPI cuCtxSetCurrent(CUcontext ctx) {
    EnterCriticalSection(&g_lock);
    CUresult st = ctx ? context_locked(CUDA_SELECT, &ctx) : CUDA_SUCCESS;
    if (!st) {
        if (!ctx) pop();
        else if (top()) top()->ctx = ctx;
        else st = push(ctx);
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxGetCurrent(CUcontext *pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = current();
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxPushCurrent_v2(CUcontext ctx) {
    EnterCriticalSection(&g_lock);
    CUresult st = context_locked(CUDA_SELECT, &ctx);
    if (!st) st = push(ctx);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxPopCurrent_v2(CUcontext *pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (!top()) return CUDA_ERROR_INVALID_CONTEXT;
    *pctx = current();
    pop();
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxGetDevice(CUdevice *device) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (!st) *device = 0;
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxGetApiVersion(CUcontext ctx, unsigned *version) {
    if (!version) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = context_locked(CUDA_SELECT, &ctx);
    if (!st) *version = 3020;
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxSynchronize(void) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (!st) {
        nvgpu_cuda_result_args a = {0};
        unix_call(NVGPU_CUDA_OP_CTX_SYNC, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = g_primary ? CUDA_SUCCESS : context_locked(CUDA_CREATE, &g_primary);
    if (!st) { g_primary_ref++; *pctx = g_primary; }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = CUDA_SUCCESS;
    if (!g_primary_ref) st = CUDA_ERROR_INVALID_CONTEXT;
    else if (g_primary_ref > 1) g_primary_ref--;
    else if (!(st = destroy_locked(g_primary))) { g_primary_ref = 0; g_primary = NULL; }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDevicePrimaryCtxRelease(CUdevice dev) { return cuDevicePrimaryCtxRelease_v2(dev); }

CUresult WINAPI cuDevicePrimaryCtxGetState(CUdevice dev, unsigned *flags, int *active) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    if (!active || !flags) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    *flags = 0;
    *active = g_primary_ref > 0;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

/* ---- Memory ---- */
CUresult WINAPI cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    if (!dptr || !bytesize) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_mem_alloc_args a = { .size = (uint64_t)bytesize, .align = 65536ULL };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEM_ALLOC, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *dptr = a.dev_ptr;
    return st;
}

CUresult WINAPI cuMemAlloc(CUdeviceptr *dptr, unsigned int bytesize) {
    return cuMemAlloc_v2(dptr, (size_t)bytesize);
}

CUresult WINAPI cuMemFree_v2(CUdeviceptr dptr) {
    nvgpu_cuda_mem_free_args a = { .dev_ptr = dptr };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEM_FREE, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemFree(CUdeviceptr dptr) {
    return cuMemFree_v2(dptr);
}

CUresult WINAPI cuMemGetInfo_v2(size_t *free_b, size_t *total_b) {
    nvgpu_cuda_mem_info_args a = { 0 };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEM_GET_INFO, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) {
        if (free_b) *free_b = (size_t)a.free_bytes;
        if (total_b) *total_b = (size_t)a.total_bytes;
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

static CUresult host_op(nvgpu_cuda_host_args *a) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (!st) {
        unix_call(NVGPU_CUDA_OP_HOST, a);
        st = a->cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemHostAlloc(void **ptr, size_t size, unsigned flags) {
    if (!ptr || !size) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_host_args a = {.action = HOST_ALLOC, .size = size, .flags = flags};
    CUresult st = host_op(&a);
    if (!st) *ptr = (void *)(uintptr_t)a.host;
    return st;
}

CUresult WINAPI cuMemAllocHost_v2(void **ptr, size_t size) {
    return cuMemHostAlloc(ptr, size, 0);
}

CUresult WINAPI cuMemAllocHost(void **ptr, unsigned size) {
    return cuMemAllocHost_v2(ptr, size);
}

CUresult WINAPI cuMemFreeHost(void *ptr) {
    nvgpu_cuda_host_args a = {.action = HOST_FREE, .host = (uintptr_t)ptr};
    return host_op(&a);
}

CUresult WINAPI cuMemHostGetDevicePointer_v2(CUdeviceptr *dev, void *ptr, unsigned flags) {
    if (!dev || flags) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_host_args a = {.action = HOST_GET_PTR, .host = (uintptr_t)ptr};
    CUresult st = host_op(&a);
    if (!st) *dev = a.device;
    return st;
}

CUresult WINAPI cuMemHostGetFlags(unsigned *flags, void *ptr) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_host_args a = {.action = HOST_GET_FLAGS, .host = (uintptr_t)ptr};
    CUresult st = host_op(&a);
    if (!st) *flags = a.flags;
    return st;
}

static CUresult cuMemcpyHtoD_impl(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream, BOOL async) {
    if (ByteCount > 0 && !srcHost) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_memcpy_args a = {
        .async = async, .dst = dstDevice,
        .src = (uint64_t)(uintptr_t)srcHost,
        .size = (uint64_t)ByteCount,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEMCPY_H2D, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoD_impl(dstDevice, srcHost, ByteCount, hStream, TRUE);
}

CUresult WINAPI cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    return cuMemcpyHtoD_impl(dstDevice, srcHost, ByteCount, NULL, FALSE);
}

CUresult WINAPI cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, unsigned int ByteCount) {
    return cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount);
}

static CUresult cuMemcpyDtoH_impl(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream, BOOL async) {
    if (ByteCount > 0 && !dstHost) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_memcpy_args a = {
        .async = async, .dst = (uint64_t)(uintptr_t)dstHost,
        .src = srcDevice,
        .size = (uint64_t)ByteCount,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEMCPY_D2H, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoH_impl(dstHost, srcDevice, ByteCount, hStream, TRUE);
}

CUresult WINAPI cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoH_impl(dstHost, srcDevice, ByteCount, NULL, FALSE);
}

CUresult WINAPI cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, unsigned int ByteCount) {
    return cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}

CUresult WINAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    nvgpu_cuda_memcpy_args a = {
        .dst = dstDevice,
        .src = srcDevice,
        .size = (uint64_t)ByteCount,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEMCPY_D2D, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, NULL);
}

CUresult WINAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
    nvgpu_cuda_memset_args a = {
        .dst = dstDevice, .value = uc,
        .count = (uint64_t)N, .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEMSET_D8, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    return cuMemsetD8Async(dstDevice, uc, N, NULL);
}

CUresult WINAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    nvgpu_cuda_memset_args a = {
        .dst = dstDevice, .value = ui,
        .count = (uint64_t)N, .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEMSET_D32, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    return cuMemsetD32Async(dstDevice, ui, N, NULL);
}

/* ---- Modules & Functions ---- */
CUresult WINAPI cuModuleLoadData(CUmodule *module, const void *image) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    const size_t limit = 64u << 20;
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
        if (hdr_sz < 16 || body_sz > limit - hdr_sz) return CUDA_ERROR_INVALID_IMAGE;
        sz = (size_t)hdr_sz + (size_t)body_sz;
    } else if (memcmp(p, "\x7f""ELF", 4) == 0) {
        uint64_t e_shoff = 0;
        uint16_t e_shentsize = 0, e_shnum = 0;
        memcpy(&e_shoff, p + 40, 8);
        memcpy(&e_shentsize, p + 58, 2);
        memcpy(&e_shnum, p + 60, 2);
        if (e_shentsize != 64 || !e_shnum || e_shoff > limit ||
            (uint64_t)e_shnum * e_shentsize > limit - e_shoff) return CUDA_ERROR_INVALID_IMAGE;
        sz = (size_t)(e_shoff + (uint64_t)e_shentsize * e_shnum);
        for (uint16_t i = 0; i < e_shnum; i++) {
            const uint8_t *sh = p + e_shoff + (size_t)i * e_shentsize;
            uint32_t sh_type = 0;
            uint64_t sh_off = 0, sh_sz = 0;
            memcpy(&sh_type, sh + 4, 4);
            memcpy(&sh_off, sh + 24, 8);
            memcpy(&sh_sz, sh + 32, 8);
            if (sh_type != 8 && (sh_off > limit || sh_sz > limit - sh_off)) return CUDA_ERROR_INVALID_IMAGE;
            if (sh_type != 8 /* SHT_NOBITS */ && sh_off + sh_sz > sz)
                sz = (size_t)(sh_off + sh_sz);
        }
    } else {
        return CUDA_ERROR_INVALID_IMAGE;
    }

    if (!sz || sz > limit) return CUDA_ERROR_INVALID_IMAGE;
    nvgpu_cuda_module_load_args a = {
        .image_ptr = (uint64_t)(uintptr_t)image,
        .image_size = (uint64_t)sz,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MODULE_LOAD, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *module = (CUmodule)(uintptr_t)a.mod_id;
    return st;
}

CUresult WINAPI cuModuleLoadDataEx(CUmodule *module, const void *image,
                                   unsigned int numOptions, void *options, void **optionValues) {
    (void)options; (void)optionValues;
    if (numOptions) return CUDA_ERROR_NOT_SUPPORTED;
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
    nvgpu_cuda_module_load_args a = {
        .image_ptr = (uint64_t)(uintptr_t)buf,
        .image_size = (uint64_t)sz,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MODULE_LOAD, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    free(buf);
    if (st == CUDA_SUCCESS) *module = (CUmodule)(uintptr_t)a.mod_id;
    return st;
}

CUresult WINAPI cuModuleUnload(CUmodule hmod) {
    nvgpu_cuda_module_unload_args a = { .mod_id = (uint64_t)(uintptr_t)hmod };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        unix_call(NVGPU_CUDA_OP_MODULE_UNLOAD, &a);
        if (!a.cu_result) invalidate_functions_locked(current(), a.mod_id);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    if (!hfunc || !name || strlen(name) >= 256) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_get_func_args a;
    memset(&a, 0, sizeof(a));
    a.mod_id = (uint64_t)(uintptr_t)hmod;
    snprintf(a.name, sizeof(a.name), "%s", name);
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MODULE_GET_FUNC, &a);
        st = a.cu_result;
        if (st == CUDA_SUCCESS) {
            st = cache_func_locked(&a);
            if (!st) *hfunc = (CUfunction)(uintptr_t)a.func_id;
        }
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
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:      *pi = (int)fe->const_size; break;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:      *pi = (int)fe->slm_size; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS:              *pi = (int)(fe->num_gprs ? fe->num_gprs : 32); break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION:           *pi = 120; break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION:        *pi = 120; break;
    default: LeaveCriticalSection(&g_lock); return CUDA_ERROR_INVALID_VALUE;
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
    if (!gridDimX || !gridDimY || !gridDimZ || gridDimX > 0x7fffffff ||
        gridDimY > 65535 || gridDimZ > 65535 || !blockDimX || !blockDimY ||
        !blockDimZ || blockDimX > 1024 || blockDimY > 1024 || blockDimZ > 64 ||
        blockDimX * blockDimY * blockDimZ > 1024 || (kernelParams && extra))
        return CUDA_ERROR_INVALID_VALUE;
    const void *pbytes = kernelParams;
    size_t psize = 0;
    if (extra) {
        for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; i++) {
            if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) pbytes = extra[++i];
            else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE && extra[i+1])
                psize = *(const size_t *)extra[++i];
            else return CUDA_ERROR_INVALID_VALUE;
        }
        if (psize > 4096 || (psize && !pbytes)) return CUDA_ERROR_INVALID_VALUE;
    }

    nvgpu_cuda_launch_args a = {
        .func_id = (uint64_t)(uintptr_t)f,
        .grid_x = gridDimX ? gridDimX : 1U,
        .grid_y = gridDimY ? gridDimY : 1U,
        .grid_z = gridDimZ ? gridDimZ : 1U,
        .block_x = blockDimX ? blockDimX : 1U,
        .block_y = blockDimY ? blockDimY : 1U,
        .block_z = blockDimZ ? blockDimZ : 1U,
        .shared_mem_bytes = sharedMemBytes,
        .params_ptr = (uint64_t)(uintptr_t)pbytes,
        .params_size = (uint32_t)psize,
        .pointer_array = kernelParams != NULL,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };

    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_LAUNCH_KERNEL, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

/* ---- Streams & Events ---- */
CUresult WINAPI cuStreamCreate(CUstream *phStream, unsigned int Flags) {
    if (Flags & ~1u) return CUDA_ERROR_INVALID_VALUE;
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_stream_event_args a = { 0 };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        a.flags = Flags;
        (void)unix_call(NVGPU_CUDA_OP_STREAM_CREATE, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *phStream = (CUstream)(uintptr_t)a.out_handle;
    return st;
}

CUresult WINAPI cuStreamDestroy_v2(CUstream hStream) {
    nvgpu_cuda_stream_event_args a = { .stream_id = (uint64_t)(uintptr_t)hStream };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_STREAM_DESTROY, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuStreamDestroy(CUstream hStream) {
    return cuStreamDestroy_v2(hStream);
}

CUresult WINAPI cuStreamSynchronize(CUstream hStream) {
    nvgpu_cuda_stream_event_args a = { .stream_id = (uint64_t)(uintptr_t)hStream };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_STREAM_SYNC, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    if (Flags) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_stream_event_args a = {
        .stream_id = (uint64_t)(uintptr_t)hStream,
        .event_id = (uint64_t)(uintptr_t)hEvent,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_STREAM_WAIT_EVENT, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventCreate(CUevent *phEvent, unsigned int Flags) {
    if (Flags & ~3u) return CUDA_ERROR_NOT_SUPPORTED;
    if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_stream_event_args a = { 0 };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        a.flags = Flags;
        (void)unix_call(NVGPU_CUDA_OP_EVENT_CREATE, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *phEvent = (CUevent)(uintptr_t)a.out_handle;
    return st;
}

CUresult WINAPI cuEventDestroy_v2(CUevent hEvent) {
    nvgpu_cuda_stream_event_args a = { .event_id = (uint64_t)(uintptr_t)hEvent };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_EVENT_DESTROY, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventDestroy(CUevent hEvent) {
    return cuEventDestroy_v2(hEvent);
}

CUresult WINAPI cuEventRecord(CUevent hEvent, CUstream hStream) {
    nvgpu_cuda_stream_event_args a = {
        .stream_id = (uint64_t)(uintptr_t)hStream,
        .event_id = (uint64_t)(uintptr_t)hEvent,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_EVENT_RECORD, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventSynchronize(CUevent hEvent) {
    nvgpu_cuda_stream_event_args a = { .event_id = (uint64_t)(uintptr_t)hEvent };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_EVENT_SYNC, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    if (!pMilliseconds) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_stream_event_args a = {
        .event_id = (uint64_t)(uintptr_t)hStart,
        .event2_id = (uint64_t)(uintptr_t)hEnd,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_EVENT_ELAPSED, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *pMilliseconds = a.elapsed_ms;
    return st;
}

static CUresult query(unsigned op, CUstream stream, CUevent event) {
    nvgpu_cuda_stream_event_args a = {.stream_id = (uintptr_t)stream, .event_id = (uintptr_t)event};
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (!st) {
        unix_call(op, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuStreamQuery(CUstream stream) {
    return query(NVGPU_CUDA_OP_STREAM_QUERY, stream, NULL);
}

CUresult WINAPI cuEventQuery(CUevent event) {
    return query(NVGPU_CUDA_OP_EVENT_QUERY, NULL, event);
}

/* ---- cuGetProcAddress ---- */
typedef struct ProcEntry {
    const char *name;
    void       *fn;
} ProcEntry;

CUresult WINAPI cuGetProcAddress(const char *, void **, int, uint64_t);
CUresult WINAPI cuGetProcAddress_v2(const char *, void **, int, uint64_t, int *);

static const ProcEntry g_procs[] = {
    { "cuGetProcAddress", (void *)cuGetProcAddress },
    { "cuGetProcAddress_v2", (void *)cuGetProcAddress_v2 },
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
    { "cuMemHostAlloc", (void *)cuMemHostAlloc },
    { "cuMemAllocHost", (void *)cuMemAllocHost_v2 },
    { "cuMemAllocHost_v2", (void *)cuMemAllocHost_v2 },
    { "cuMemFreeHost", (void *)cuMemFreeHost },
    { "cuMemHostGetDevicePointer_v2", (void *)cuMemHostGetDevicePointer_v2 },
    { "cuMemHostGetFlags", (void *)cuMemHostGetFlags },
    { "cuStreamQuery", (void *)cuStreamQuery },
    { "cuEventQuery", (void *)cuEventQuery },
    { "cuMemHostGetDevicePointer", (void *)cuMemHostGetDevicePointer_v2 },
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
    if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
    *pfn = NULL;
    if (flags > 2 || cudaVersion <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (flags == 2 || cudaVersion < 3020 || cudaVersion > 12080) return CUDA_ERROR_NOT_SUPPORTED;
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
    if (symbolStatus) *symbolStatus = st == CUDA_SUCCESS ? 0 : st == CUDA_ERROR_NOT_SUPPORTED ? 2 : 1;
    return st;
}
