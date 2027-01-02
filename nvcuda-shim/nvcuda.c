/*
 * nvcuda.c — Wine builtin Windows x86_64 CUDA Driver API DLL
 *
 * Zero TCP, zero Winsock, zero auth cookie. Dispatches directly into the paired
 * macOS x86_64 Unix library (x86_64-unix/nvcuda.so) via Wine's Unix-call ABI
 * (__wine_unix_call_dispatcher), forwarding to universal macOS libcuda.dylib
 * backed by real NVIDIA libcuda.so.1 + PTX JIT inside nv-vm.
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
typedef void    *CUgraph;
typedef void    *CUgraphExec;
typedef void    *CUarray;
typedef void    *CUmipmappedArray;
typedef void    *CUlinkState;
typedef uint64_t CUtexObject;
typedef size_t (WINAPI *CUoccupancyB2DSize)(int blockSize);

typedef struct {
    int type;
    int id;
} CUmemLocation;

typedef struct {
    size_t       Width;
    size_t       Height;
    int          Format;
    unsigned int NumChannels;
} CUDA_ARRAY_DESCRIPTOR;

typedef struct {
    size_t       Width;
    size_t       Height;
    size_t       Depth;
    int          Format;
    unsigned int NumChannels;
    unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR;

typedef struct {
    size_t srcXInBytes, srcY;
    int    srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int    dstMemoryType;
    void  *dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} CUDA_MEMCPY2D;

typedef struct {
    size_t srcXInBytes, srcY, srcZ;
    size_t srcLOD;
    int    srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    void  *reserved0;
    size_t srcPitch;
    size_t srcHeight;
    size_t dstXInBytes, dstY, dstZ;
    size_t dstLOD;
    int    dstMemoryType;
    void  *dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    void  *reserved1;
    size_t dstPitch;
    size_t dstHeight;
    size_t WidthInBytes;
    size_t Height;
    size_t Depth;
} CUDA_MEMCPY3D;

typedef struct {
    int resType;
    union {
        struct { CUarray hArray; } array;
        struct { CUmipmappedArray hMipmappedArray; } mipmap;
        struct {
            CUdeviceptr  devPtr;
            int          format;
            unsigned int numChannels;
            size_t       sizeInBytes;
        } linear;
        struct {
            CUdeviceptr  devPtr;
            int          format;
            unsigned int numChannels;
            size_t       width;
            size_t       height;
            size_t       pitchInBytes;
        } pitch2D;
        struct { int reserved[32]; } reserved;
    } res;
    unsigned int flags;
} CUDA_RESOURCE_DESC;

typedef struct {
    int          addressMode[3];
    int          filterMode;
    unsigned int flags;
    unsigned int maxAnisotropy;
    int          mipmapFilterMode;
    float        mipmapLevelBias;
    float        minMipmapLevelClamp;
    float        maxMipmapLevelClamp;
    float        borderColor[4];
    int          reserved[12];
} CUDA_TEXTURE_DESC;

typedef struct {
    int          format;
    size_t       width;
    size_t       height;
    size_t       depth;
    unsigned int firstMipmapLevel;
    unsigned int lastMipmapLevel;
    unsigned int firstLayer;
    unsigned int lastLayer;
    unsigned int reserved[16];
} CUDA_RESOURCE_VIEW_DESC;

typedef struct {
    int  id;
    char pad[4];
    union { char pad[64]; } value;
} CUlaunchAttribute;

typedef struct {
    unsigned int       gridDimX, gridDimY, gridDimZ;
    unsigned int       blockDimX, blockDimY, blockDimZ;
    unsigned int       sharedMemBytes;
    CUstream           hStream;
    CUlaunchAttribute *attrs;
    unsigned int       numAttrs;
} CUlaunchConfig;

_Static_assert(sizeof(CUDA_ARRAY_DESCRIPTOR) == 24, "CUDA_ARRAY_DESCRIPTOR Win64 ABI");
_Static_assert(sizeof(CUDA_ARRAY3D_DESCRIPTOR) == 40, "CUDA_ARRAY3D_DESCRIPTOR Win64 ABI");
_Static_assert(sizeof(CUDA_MEMCPY3D) == 200, "CUDA_MEMCPY3D Win64 ABI");
_Static_assert(sizeof(CUDA_RESOURCE_DESC) == 144, "CUDA_RESOURCE_DESC Win64 ABI");
_Static_assert(sizeof(CUDA_TEXTURE_DESC) == 104, "CUDA_TEXTURE_DESC Win64 ABI");
_Static_assert(sizeof(CUDA_RESOURCE_VIEW_DESC) == 112, "CUDA_RESOURCE_VIEW_DESC Win64 ABI");
_Static_assert(sizeof(CUlaunchAttribute) == 72, "CUlaunchAttribute Win64 ABI");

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
#define CUDA_ERROR_INVALID_HANDLE       400
#define CUDA_ERROR_NOT_FOUND            500
#define CUDA_ERROR_NOT_READY            600
#define CUDA_ERROR_PEER_ACCESS_UNSUPPORTED 704
#define CUDA_ERROR_PEER_ACCESS_NOT_ENABLED 705
#define CUDA_ERROR_LAUNCH_FAILED        719
#define CUDA_ERROR_NOT_SUPPORTED        801
#define CUDA_ERROR_UNKNOWN              999

#define CU_LAUNCH_PARAM_END             ((void *)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER  ((void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE     ((void *)0x02)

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
static unsigned int           g_primary_flags = 0;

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
        (unix_call_dispatcher_t *)(void *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher");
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
    case CUDA_ERROR_INVALID_HANDLE:    return "CUDA_ERROR_INVALID_HANDLE";
    case CUDA_ERROR_NOT_FOUND:         return "CUDA_ERROR_NOT_FOUND";
    case CUDA_ERROR_NOT_READY:         return "CUDA_ERROR_NOT_READY";
    case CUDA_ERROR_PEER_ACCESS_UNSUPPORTED: return "CUDA_ERROR_PEER_ACCESS_UNSUPPORTED";
    case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED: return "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED";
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
        *driverVersion = 13020;
        return CUDA_SUCCESS;
    }
    *driverVersion = (int)(g_info.driver_version ? g_info.driver_version : 13020U);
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
    if (st == CUDA_SUCCESS) {
        nvgpu_cuda_attr_args a = { .attrib = attrib, .handle = (uint64_t)(int64_t)dev };
        (void)unix_call(NVGPU_CUDA_OP_DEV_ATTR, &a);
        st = a.cu_result;
        if (st == CUDA_SUCCESS) *pi = a.value;
    }
    LeaveCriticalSection(&g_lock);
    return st;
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

CUresult WINAPI cuDeviceGetLuid(char *luid, unsigned int *deviceNodeMask, CUdevice dev) {
    if (!luid || !deviceNodeMask) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    if (st == CUDA_SUCCESS) {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) {
            ((unsigned char *)&v)[i] = (unsigned char)(g_info.uuid[i] ^ g_info.uuid[i + 8]);
        }
        if (v == 0) v = 0x507010DE00000001ULL;
        memcpy(luid, &v, 8);
        *deviceNodeMask = 1u;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

typedef struct {
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int sharedMemPerBlock;
    int totalConstantMemory;
    int SIMDWidth;
    int memPitch;
    int regsPerBlock;
    int clockRate;
    int textureAlign;
} nvgpu_cudevprop_t;

CUresult WINAPI cuDeviceGetProperties(nvgpu_cudevprop_t *prop, CUdevice dev) {
    if (!prop) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    LeaveCriticalSection(&g_lock);
    if (st != CUDA_SUCCESS) return st;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024;
    prop->maxThreadsDim[1] = 1024;
    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    prop->sharedMemPerBlock = 49152;
    prop->totalConstantMemory = 65536;
    prop->SIMDWidth = 32;
    prop->memPitch = 2147483647;
    prop->regsPerBlock = 65536;
    prop->clockRate = 2535000;
    prop->textureAlign = 512;
    return CUDA_SUCCESS;
}

CUresult WINAPI cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    if (!pciBusId || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    if (st == CUDA_SUCCESS) {
        nvgpu_cuda_misc_args a;
        memset(&a, 0, sizeof(a));
        a.action = MISC_DEV_GET_PCI_BUS_ID;
        a.handle = (uint64_t)(int64_t)dev;
        (void)unix_call(NVGPU_CUDA_OP_MISC, &a);
        st = a.cu_result;
        if (st == CUDA_SUCCESS) snprintf(pciBusId, (size_t)len, "%s", a.str);
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
    if (!dev || !pciBusId) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    if (st == CUDA_SUCCESS) {
        nvgpu_cuda_misc_args a;
        memset(&a, 0, sizeof(a));
        a.action = MISC_DEV_GET_BY_PCI_BUS_ID;
        snprintf(a.str, sizeof(a.str), "%s", pciBusId);
        (void)unix_call(NVGPU_CUDA_OP_MISC, &a);
        st = a.cu_result;
        if (st == CUDA_SUCCESS) *dev = (CUdevice)a.out0;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev, CUdevice peerDev) {
    if (!canAccessPeer) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0 || peerDev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    if (st == CUDA_SUCCESS) {
        nvgpu_cuda_misc_args a;
        memset(&a, 0, sizeof(a));
        a.action = MISC_DEV_CAN_ACCESS_PEER;
        a.handle = (uint64_t)(int64_t)dev;
        a.arg0 = (uint64_t)(int64_t)peerDev;
        (void)unix_call(NVGPU_CUDA_OP_MISC, &a);
        st = a.cu_result;
        if (st == CUDA_SUCCESS) *canAccessPeer = (int)a.out0;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDeviceGetP2PAttribute(int *value, int attrib, CUdevice srcDevice, CUdevice dstDevice) {
    (void)attrib;
    if (!value) return CUDA_ERROR_INVALID_VALUE;
    if (srcDevice != 0 || dstDevice != 0) return CUDA_ERROR_INVALID_DEVICE;
    *value = 0;
    return CUDA_SUCCESS;
}

/* All context operations run under g_lock. */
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
    if (flags & ~0x3fu) return CUDA_ERROR_INVALID_VALUE;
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

CUresult WINAPI cuCtxGetId(CUcontext ctx, unsigned long long *ctxId) {
    if (!ctxId) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUcontext c = ctx ? ctx : current();
    CUresult st = c ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
    if (st == CUDA_SUCCESS) *ctxId = (unsigned long long)(uintptr_t)c;
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxPushCurrent_v2(CUcontext ctx) {
    EnterCriticalSection(&g_lock);
    CUresult st = context_locked(CUDA_SELECT, &ctx);
    if (!st) st = push(ctx);
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxPushCurrent(CUcontext ctx) {
    return cuCtxPushCurrent_v2(ctx);
}

CUresult WINAPI cuCtxPopCurrent_v2(CUcontext *pctx) {
    if (!top()) return CUDA_ERROR_INVALID_CONTEXT;
    if (pctx) *pctx = current();
    pop();
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxPopCurrent(CUcontext *pctx) {
    return cuCtxPopCurrent_v2(pctx);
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

static CUresult ctx_misc_op(nvgpu_cuda_misc_args *a) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MISC, a);
        st = a->cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuCtxGetLimit(size_t *pvalue, int limit) {
    if (!pvalue) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = { .action = MISC_CTX_GET_LIMIT, .arg0 = (uint64_t)(int64_t)limit };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) *pvalue = (size_t)a.out0;
    return st;
}

CUresult WINAPI cuCtxSetLimit(int limit, size_t value) {
    nvgpu_cuda_misc_args a = {
        .action = MISC_CTX_SET_LIMIT, .arg0 = (uint64_t)(int64_t)limit, .arg1 = (uint64_t)value,
    };
    return ctx_misc_op(&a);
}

CUresult WINAPI cuCtxGetCacheConfig(int *pconfig) {
    if (!pconfig) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = { .action = MISC_CTX_GET_CACHE_CFG };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) *pconfig = (int)a.out0;
    return st;
}

CUresult WINAPI cuCtxSetCacheConfig(int config) {
    nvgpu_cuda_misc_args a = { .action = MISC_CTX_SET_CACHE_CFG, .arg0 = (uint64_t)(int64_t)config };
    return ctx_misc_op(&a);
}

CUresult WINAPI cuCtxGetFlags(unsigned int *flags) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = { .action = MISC_CTX_GET_FLAGS };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) *flags = (unsigned int)a.out0;
    return st;
}

CUresult WINAPI cuCtxGetSharedMemConfig(int *pConfig) {
    if (!pConfig) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = { .action = MISC_CTX_GET_SMEM_CFG };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) *pConfig = (int)a.out0;
    return st;
}

CUresult WINAPI cuCtxSetSharedMemConfig(int config) {
    nvgpu_cuda_misc_args a = { .action = MISC_CTX_SET_SMEM_CFG, .arg0 = (uint64_t)(int64_t)config };
    return ctx_misc_op(&a);
}

CUresult WINAPI cuCtxGetStreamPriorityRange(int *leastPriority, int *greatestPriority) {
    if (!current()) return CUDA_ERROR_INVALID_CONTEXT;
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = -1;
    return CUDA_SUCCESS;
}

CUresult WINAPI cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags) {
    (void)peerContext;
    if (!current()) return CUDA_ERROR_INVALID_CONTEXT;
    if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
}

CUresult WINAPI cuCtxDisablePeerAccess(CUcontext peerContext) {
    (void)peerContext;
    if (!current()) return CUDA_ERROR_INVALID_CONTEXT;
    return CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;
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
    *flags = g_primary_flags;
    *active = g_primary_ref > 0;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}

CUresult WINAPI cuDevicePrimaryCtxReset_v2(CUdevice dev) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    if (st == CUDA_SUCCESS) {
        if (g_primary) {
            st = destroy_locked(g_primary);
            if (st == CUDA_SUCCESS) {
                g_primary = NULL;
                g_primary_ref = 0;
            }
        }
        if (st == CUDA_SUCCESS) {
            nvgpu_cuda_misc_args a = { .action = MISC_PRIMARY_CTX_RESET, .handle = (uint64_t)(int64_t)dev };
            (void)unix_call(NVGPU_CUDA_OP_MISC, &a);
            st = a.cu_result;
        }
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDevicePrimaryCtxReset(CUdevice dev) {
    return cuDevicePrimaryCtxReset_v2(dev);
}

CUresult WINAPI cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    if (flags & ~0x3fu) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = ensure_inited_locked();
    if (st == CUDA_SUCCESS) {
        nvgpu_cuda_misc_args a = {
            .action = MISC_PRIMARY_CTX_SET_FLAGS,
            .handle = (uint64_t)(int64_t)dev,
            .arg0 = flags,
        };
        (void)unix_call(NVGPU_CUDA_OP_MISC, &a);
        st = a.cu_result;
        if (st == CUDA_SUCCESS) g_primary_flags = flags;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
    return cuDevicePrimaryCtxSetFlags_v2(dev, flags);
}

/* ---- Memory & Managed Memory (UVM) ---- */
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

CUresult WINAPI cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch,
                                   size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    if (!dptr || !pPitch) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_mem_alloc_args a = {
        .elem_bytes = ElementSizeBytes,
        .size = (uint64_t)WidthInBytes,
        .align = (uint64_t)Height,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEM_ALLOC_PITCH, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) {
        *dptr = a.dev_ptr;
        *pPitch = (size_t)a.pitch;
    }
    return st;
}

CUresult WINAPI cuMemAllocPitch(CUdeviceptr *dptr, size_t *pPitch,
                                size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    return cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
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

CUresult WINAPI cuMemGetAddressRange_v2(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
    nvgpu_cuda_misc_args a = { .action = MISC_MEM_GET_ADDR_RANGE, .arg0 = dptr };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) {
        if (pbase) *pbase = (CUdeviceptr)a.out0;
        if (psize) *psize = (size_t)a.out1;
    }
    return st;
}

CUresult WINAPI cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
    return cuMemGetAddressRange_v2(pbase, psize, dptr);
}

CUresult WINAPI cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_managed_args a = {
        .action = MANAGED_ALLOC, .size = (uint64_t)bytesize, .flags = flags,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MANAGED, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *dptr = a.dev_ptr;
    return st;
}

CUresult WINAPI cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count, CUdevice dstDevice, CUstream hStream) {
    if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_managed_args a = {
        .action = MANAGED_PREFETCH_V1,
        .dev_ptr = devPtr, .size = (uint64_t)count,
        .loc_id = dstDevice, .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MANAGED, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemPrefetchAsync_v2(CUdeviceptr dptr, size_t count, CUmemLocation location,
                                      unsigned int flags, CUstream hStream) {
    if (!dptr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_managed_args a = {
        .action = MANAGED_PREFETCH_V2,
        .dev_ptr = dptr, .size = (uint64_t)count,
        .loc_type = location.type, .loc_id = location.id,
        .flags = flags, .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MANAGED, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemAdvise(CUdeviceptr devPtr, size_t count, int advice, CUdevice device) {
    if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_managed_args a = {
        .action = MANAGED_ADVISE_V1,
        .dev_ptr = devPtr, .size = (uint64_t)count,
        .advice = advice, .loc_id = device,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MANAGED, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemAdvise_v2(CUdeviceptr devPtr, size_t count, int advice, CUmemLocation location) {
    if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_managed_args a = {
        .action = MANAGED_ADVISE_V2,
        .dev_ptr = devPtr, .size = (uint64_t)count,
        .advice = advice, .loc_type = location.type, .loc_id = location.id,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MANAGED, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuPointerGetAttribute(void *data, int attribute, CUdeviceptr ptr) {
    if (!data) return CUDA_ERROR_INVALID_VALUE;
    CUcontext cur = current();
    if (!cur) return CUDA_ERROR_INVALID_CONTEXT;
    if (attribute == 1 /* CU_POINTER_ATTRIBUTE_CONTEXT */) {
        /* Query backend to verify pointer validity, then substitute PE CUcontext handle */
        uint64_t dummy = 0;
        nvgpu_cuda_ptr_attr_args a = {
            .attrib = attribute, .ptr = ptr, .out_ptr = (uint64_t)(uintptr_t)&dummy,
        };
        EnterCriticalSection(&g_lock);
        CUresult st = require_context_locked();
        if (st == CUDA_SUCCESS) {
            (void)unix_call(NVGPU_CUDA_OP_PTR_ATTR, &a);
            st = a.cu_result;
        }
        LeaveCriticalSection(&g_lock);
        if (st == CUDA_SUCCESS) *(CUcontext *)data = (CUcontext)(uintptr_t)dummy;
        return st;
    }
    nvgpu_cuda_ptr_attr_args a = {
        .attrib = attribute, .ptr = ptr, .out_ptr = (uint64_t)(uintptr_t)data,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_PTR_ATTR, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuPointerGetAttributes(unsigned int numAttributes, int *attributes,
                                       void **data, CUdeviceptr ptr) {
    if (numAttributes == 0) return CUDA_SUCCESS;
    if (!attributes || !data) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned int i = 0; i < numAttributes; i++) {
        if (!data[i]) return CUDA_ERROR_INVALID_VALUE;
    }
    for (unsigned int i = 0; i < numAttributes; i++) {
        CUresult r = cuPointerGetAttribute(data[i], attributes[i], ptr);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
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
        .async = async ? 1U : 0U, .dst = dstDevice,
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

CUresult WINAPI cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoDAsync_v2(dstDevice, srcHost, ByteCount, hStream);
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
        .async = async ? 1U : 0U, .dst = (uint64_t)(uintptr_t)dstHost,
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

CUresult WINAPI cuMemcpyDtoHAsync(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoHAsync_v2(dstHost, srcDevice, ByteCount, hStream);
}

CUresult WINAPI cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoH_impl(dstHost, srcDevice, ByteCount, NULL, FALSE);
}

CUresult WINAPI cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, unsigned int ByteCount) {
    return cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}

static CUresult cuMemcpyDtoD_impl(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream, BOOL async) {
    nvgpu_cuda_memcpy_args a = {
        .async = async ? 1U : 0U,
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

CUresult WINAPI cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoD_impl(dstDevice, srcDevice, ByteCount, hStream, TRUE);
}

CUresult WINAPI cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoDAsync_v2(dstDevice, srcDevice, ByteCount, hStream);
}

CUresult WINAPI cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoD_impl(dstDevice, srcDevice, ByteCount, NULL, FALSE);
}

CUresult WINAPI cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoD_v2(dstDevice, srcDevice, ByteCount);
}

CUresult WINAPI cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
    return cuMemcpyDtoD_v2(dst, src, ByteCount);
}

CUresult WINAPI cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoDAsync_v2(dst, src, ByteCount, hStream);
}

static CUresult cuMemcpy2D_impl(const CUDA_MEMCPY2D *p, CUstream hStream, BOOL async, BOOL unaligned) {
    if (!p) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_memcpy2d_args a;
    memset(&a, 0, sizeof(a));
    a.is_async = async ? 1U : 0U;
    a.unaligned = unaligned ? 1U : 0U;
    a.src_mem_type = p->srcMemoryType;
    a.dst_mem_type = p->dstMemoryType;
    a.src_x_bytes = (uint64_t)p->srcXInBytes;
    a.src_y = (uint64_t)p->srcY;
    a.src_host = (uint64_t)(uintptr_t)p->srcHost;
    a.src_dev = p->srcDevice;
    a.src_array = (uint64_t)(uintptr_t)p->srcArray;
    a.src_pitch = (uint64_t)p->srcPitch;
    a.dst_x_bytes = (uint64_t)p->dstXInBytes;
    a.dst_y = (uint64_t)p->dstY;
    a.dst_host = (uint64_t)(uintptr_t)p->dstHost;
    a.dst_dev = p->dstDevice;
    a.dst_array = (uint64_t)(uintptr_t)p->dstArray;
    a.dst_pitch = (uint64_t)p->dstPitch;
    a.width_bytes = (uint64_t)p->WidthInBytes;
    a.height = (uint64_t)p->Height;
    a.stream_id = (uint64_t)(uintptr_t)hStream;
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEMCPY_2D, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpy2D_v2(const CUDA_MEMCPY2D *pCopy) {
    return cuMemcpy2D_impl(pCopy, NULL, FALSE, FALSE);
}
CUresult WINAPI cuMemcpy2D(const CUDA_MEMCPY2D *pCopy) {
    return cuMemcpy2D_v2(pCopy);
}
CUresult WINAPI cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *pCopy) {
    return cuMemcpy2D_impl(pCopy, NULL, FALSE, TRUE);
}
CUresult WINAPI cuMemcpy2DUnaligned(const CUDA_MEMCPY2D *pCopy) {
    return cuMemcpy2DUnaligned_v2(pCopy);
}
CUresult WINAPI cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *pCopy, CUstream hStream) {
    return cuMemcpy2D_impl(pCopy, hStream, TRUE, FALSE);
}
CUresult WINAPI cuMemcpy2DAsync(const CUDA_MEMCPY2D *pCopy, CUstream hStream) {
    return cuMemcpy2DAsync_v2(pCopy, hStream);
}

/* 1D CUarray memory copies built on top of cuMemcpy2D_v2 / cuMemcpy2DAsync_v2 */
static CUresult array1d_zero_copy_check(void) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpyHtoA_v2(CUarray dstArray, size_t dstOffset, const void *srcHost, size_t ByteCount) {
    if (!dstArray || (ByteCount > 0 && !srcHost)) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount == 0) return array1d_zero_copy_check();
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 1; /* CU_MEMORYTYPE_HOST */
    cp.srcHost = srcHost;
    cp.srcPitch = ByteCount;
    cp.dstMemoryType = 3; /* CU_MEMORYTYPE_ARRAY */
    cp.dstArray = dstArray;
    cp.dstXInBytes = dstOffset;
    cp.WidthInBytes = ByteCount;
    cp.Height = 1;
    return cuMemcpy2D_v2(&cp);
}
CUresult WINAPI cuMemcpyHtoA(CUarray dstArray, size_t dstOffset, const void *srcHost, size_t ByteCount) {
    return cuMemcpyHtoA_v2(dstArray, dstOffset, srcHost, ByteCount);
}

CUresult WINAPI cuMemcpyHtoAAsync_v2(CUarray dstArray, size_t dstOffset, const void *srcHost,
                                     size_t ByteCount, CUstream hStream) {
    if (!dstArray || (ByteCount > 0 && !srcHost)) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount == 0) return array1d_zero_copy_check();
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 1;
    cp.srcHost = srcHost;
    cp.srcPitch = ByteCount;
    cp.dstMemoryType = 3;
    cp.dstArray = dstArray;
    cp.dstXInBytes = dstOffset;
    cp.WidthInBytes = ByteCount;
    cp.Height = 1;
    return cuMemcpy2DAsync_v2(&cp, hStream);
}
CUresult WINAPI cuMemcpyHtoAAsync(CUarray dstArray, size_t dstOffset, const void *srcHost,
                                  size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoAAsync_v2(dstArray, dstOffset, srcHost, ByteCount, hStream);
}

CUresult WINAPI cuMemcpyAtoH_v2(void *dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (!srcArray || (ByteCount > 0 && !dstHost)) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount == 0) return array1d_zero_copy_check();
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 3;
    cp.srcArray = srcArray;
    cp.srcXInBytes = srcOffset;
    cp.dstMemoryType = 1;
    cp.dstHost = dstHost;
    cp.dstPitch = ByteCount;
    cp.WidthInBytes = ByteCount;
    cp.Height = 1;
    return cuMemcpy2D_v2(&cp);
}
CUresult WINAPI cuMemcpyAtoH(void *dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoH_v2(dstHost, srcArray, srcOffset, ByteCount);
}

CUresult WINAPI cuMemcpyAtoHAsync_v2(void *dstHost, CUarray srcArray, size_t srcOffset,
                                     size_t ByteCount, CUstream hStream) {
    if (!srcArray || (ByteCount > 0 && !dstHost)) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount == 0) return array1d_zero_copy_check();
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 3;
    cp.srcArray = srcArray;
    cp.srcXInBytes = srcOffset;
    cp.dstMemoryType = 1;
    cp.dstHost = dstHost;
    cp.dstPitch = ByteCount;
    cp.WidthInBytes = ByteCount;
    cp.Height = 1;
    return cuMemcpy2DAsync_v2(&cp, hStream);
}
CUresult WINAPI cuMemcpyAtoHAsync(void *dstHost, CUarray srcArray, size_t srcOffset,
                                  size_t ByteCount, CUstream hStream) {
    return cuMemcpyAtoHAsync_v2(dstHost, srcArray, srcOffset, ByteCount, hStream);
}

CUresult WINAPI cuMemcpyDtoA_v2(CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) {
    if (!dstArray || (ByteCount > 0 && !srcDevice)) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount == 0) return array1d_zero_copy_check();
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 2; /* CU_MEMORYTYPE_DEVICE */
    cp.srcDevice = srcDevice;
    cp.srcPitch = ByteCount;
    cp.dstMemoryType = 3;
    cp.dstArray = dstArray;
    cp.dstXInBytes = dstOffset;
    cp.WidthInBytes = ByteCount;
    cp.Height = 1;
    return cuMemcpy2D_v2(&cp);
}
CUresult WINAPI cuMemcpyDtoA(CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoA_v2(dstArray, dstOffset, srcDevice, ByteCount);
}

CUresult WINAPI cuMemcpyAtoD_v2(CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (!srcArray || (ByteCount > 0 && !dstDevice)) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount == 0) return array1d_zero_copy_check();
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 3;
    cp.srcArray = srcArray;
    cp.srcXInBytes = srcOffset;
    cp.dstMemoryType = 2;
    cp.dstDevice = dstDevice;
    cp.dstPitch = ByteCount;
    cp.WidthInBytes = ByteCount;
    cp.Height = 1;
    return cuMemcpy2D_v2(&cp);
}
CUresult WINAPI cuMemcpyAtoD(CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoD_v2(dstDevice, srcArray, srcOffset, ByteCount);
}

CUresult WINAPI cuMemcpyAtoA_v2(CUarray dstArray, size_t dstOffset, CUarray srcArray,
                                size_t srcOffset, size_t ByteCount) {
    if (!dstArray || !srcArray) return CUDA_ERROR_INVALID_VALUE;
    if (ByteCount == 0) return array1d_zero_copy_check();
    CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 3;
    cp.srcArray = srcArray;
    cp.srcXInBytes = srcOffset;
    cp.dstMemoryType = 3;
    cp.dstArray = dstArray;
    cp.dstXInBytes = dstOffset;
    cp.WidthInBytes = ByteCount;
    cp.Height = 1;
    return cuMemcpy2D_v2(&cp);
}
CUresult WINAPI cuMemcpyAtoA(CUarray dstArray, size_t dstOffset, CUarray srcArray,
                             size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoA_v2(dstArray, dstOffset, srcArray, srcOffset, ByteCount);
}

static CUresult cuMemcpy3D_impl(const CUDA_MEMCPY3D *p, CUstream hStream, BOOL async) {
    if (!p) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_memcpy3d_args a;
    memset(&a, 0, sizeof(a));
    a.is_async = async ? 1U : 0U;
    a.src_mem_type = p->srcMemoryType;
    a.dst_mem_type = p->dstMemoryType;
    a.src_x_bytes = (uint64_t)p->srcXInBytes;
    a.src_y = (uint64_t)p->srcY;
    a.src_z = (uint64_t)p->srcZ;
    a.src_lod = (uint64_t)p->srcLOD;
    a.src_host = (uint64_t)(uintptr_t)p->srcHost;
    a.src_dev = p->srcDevice;
    a.src_array = (uint64_t)(uintptr_t)p->srcArray;
    a.src_pitch = (uint64_t)p->srcPitch;
    a.src_height = (uint64_t)p->srcHeight;
    a.dst_x_bytes = (uint64_t)p->dstXInBytes;
    a.dst_y = (uint64_t)p->dstY;
    a.dst_z = (uint64_t)p->dstZ;
    a.dst_lod = (uint64_t)p->dstLOD;
    a.dst_host = (uint64_t)(uintptr_t)p->dstHost;
    a.dst_dev = p->dstDevice;
    a.dst_array = (uint64_t)(uintptr_t)p->dstArray;
    a.dst_pitch = (uint64_t)p->dstPitch;
    a.dst_height = (uint64_t)p->dstHeight;
    a.width_bytes = (uint64_t)p->WidthInBytes;
    a.height = (uint64_t)p->Height;
    a.depth = (uint64_t)p->Depth;
    a.stream_id = (uint64_t)(uintptr_t)hStream;
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MEMCPY_3D, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemcpy3D_v2(const CUDA_MEMCPY3D *pCopy) {
    return cuMemcpy3D_impl(pCopy, NULL, FALSE);
}
CUresult WINAPI cuMemcpy3D(const CUDA_MEMCPY3D *pCopy) {
    return cuMemcpy3D_v2(pCopy);
}
CUresult WINAPI cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *pCopy, CUstream hStream) {
    return cuMemcpy3D_impl(pCopy, hStream, TRUE);
}
CUresult WINAPI cuMemcpy3DAsync(const CUDA_MEMCPY3D *pCopy, CUstream hStream) {
    return cuMemcpy3DAsync_v2(pCopy, hStream);
}

static CUresult memset_impl(unsigned int op, CUdeviceptr dst, uint32_t val, size_t N, CUstream strm, BOOL async) {
    nvgpu_cuda_memset_args a = {
        .dst = dst, .value = val,
        .count = (uint64_t)N, .stream_id = (uint64_t)(uintptr_t)strm,
        .is_async = async ? 1U : 0U,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(op, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
    return memset_impl(NVGPU_CUDA_OP_MEMSET_D8, dstDevice, uc, N, hStream, TRUE);
}
CUresult WINAPI cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    return memset_impl(NVGPU_CUDA_OP_MEMSET_D8, dstDevice, uc, N, NULL, FALSE);
}
CUresult WINAPI cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
    return memset_impl(NVGPU_CUDA_OP_MEMSET_D16, dstDevice, us, N, hStream, TRUE);
}
CUresult WINAPI cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    return memset_impl(NVGPU_CUDA_OP_MEMSET_D16, dstDevice, us, N, NULL, FALSE);
}
CUresult WINAPI cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    return memset_impl(NVGPU_CUDA_OP_MEMSET_D32, dstDevice, ui, N, hStream, TRUE);
}
CUresult WINAPI cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    return memset_impl(NVGPU_CUDA_OP_MEMSET_D32, dstDevice, ui, N, NULL, FALSE);
}

/* ---- CUDA Arrays, Mipmapped Arrays & Texture Objects ---- */
static CUresult array_op(nvgpu_cuda_array_args *a) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_ARRAY, a);
        st = a->cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuArrayCreate_v2(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    if (!pHandle || !pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = {
        .action = ARRAY_CREATE,
        .width = pAllocateArray->Width, .height = pAllocateArray->Height,
        .format = pAllocateArray->Format, .num_channels = pAllocateArray->NumChannels,
    };
    CUresult st = array_op(&a);
    if (st == CUDA_SUCCESS) *pHandle = (CUarray)(uintptr_t)a.out_handle;
    return st;
}
CUresult WINAPI cuArrayCreate(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    return cuArrayCreate_v2(pHandle, pAllocateArray);
}

CUresult WINAPI cuArrayGetDescriptor_v2(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor || !hArray) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = { .action = ARRAY_GET_DESC, .handle = (uint64_t)(uintptr_t)hArray };
    CUresult st = array_op(&a);
    if (st == CUDA_SUCCESS) {
        pArrayDescriptor->Width = (size_t)a.width;
        pArrayDescriptor->Height = (size_t)a.height;
        pArrayDescriptor->Format = a.format;
        pArrayDescriptor->NumChannels = a.num_channels;
    }
    return st;
}
CUresult WINAPI cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    return cuArrayGetDescriptor_v2(pArrayDescriptor, hArray);
}

CUresult WINAPI cuArray3DCreate_v2(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    if (!pHandle || !pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = {
        .action = ARRAY3D_CREATE,
        .width = pAllocateArray->Width, .height = pAllocateArray->Height, .depth = pAllocateArray->Depth,
        .format = pAllocateArray->Format, .num_channels = pAllocateArray->NumChannels,
        .flags = pAllocateArray->Flags,
    };
    CUresult st = array_op(&a);
    if (st == CUDA_SUCCESS) *pHandle = (CUarray)(uintptr_t)a.out_handle;
    return st;
}
CUresult WINAPI cuArray3DCreate(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    return cuArray3DCreate_v2(pHandle, pAllocateArray);
}

CUresult WINAPI cuArray3DGetDescriptor_v2(CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor || !hArray) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = { .action = ARRAY3D_GET_DESC, .handle = (uint64_t)(uintptr_t)hArray };
    CUresult st = array_op(&a);
    if (st == CUDA_SUCCESS) {
        pArrayDescriptor->Width = (size_t)a.width;
        pArrayDescriptor->Height = (size_t)a.height;
        pArrayDescriptor->Depth = (size_t)a.depth;
        pArrayDescriptor->Format = a.format;
        pArrayDescriptor->NumChannels = a.num_channels;
        pArrayDescriptor->Flags = a.flags;
    }
    return st;
}
CUresult WINAPI cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    return cuArray3DGetDescriptor_v2(pArrayDescriptor, hArray);
}

CUresult WINAPI cuArrayDestroy(CUarray hArray) {
    if (!hArray) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = { .action = ARRAY_DESTROY, .handle = (uint64_t)(uintptr_t)hArray };
    return array_op(&a);
}

CUresult WINAPI cuMipmappedArrayCreate(CUmipmappedArray *pHandle,
                                       const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc,
                                       unsigned int numMipmapLevels) {
    if (!pHandle || !pMipmappedArrayDesc || !numMipmapLevels) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = {
        .action = MIPMAP_CREATE,
        .width = pMipmappedArrayDesc->Width, .height = pMipmappedArrayDesc->Height,
        .depth = pMipmappedArrayDesc->Depth, .format = pMipmappedArrayDesc->Format,
        .num_channels = pMipmappedArrayDesc->NumChannels, .flags = pMipmappedArrayDesc->Flags,
        .level_or_count = numMipmapLevels,
    };
    CUresult st = array_op(&a);
    if (st == CUDA_SUCCESS) *pHandle = (CUmipmappedArray)(uintptr_t)a.out_handle;
    return st;
}

CUresult WINAPI cuMipmappedArrayGetLevel(CUarray *pLevelArray, CUmipmappedArray hMipmappedArray, unsigned int level) {
    if (!pLevelArray || !hMipmappedArray) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = {
        .action = MIPMAP_GET_LEVEL,
        .handle = (uint64_t)(uintptr_t)hMipmappedArray,
        .level_or_count = level,
    };
    CUresult st = array_op(&a);
    if (st == CUDA_SUCCESS) *pLevelArray = (CUarray)(uintptr_t)a.out_handle;
    return st;
}

CUresult WINAPI cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
    if (!hMipmappedArray) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_array_args a = { .action = MIPMAP_DESTROY, .handle = (uint64_t)(uintptr_t)hMipmappedArray };
    return array_op(&a);
}

static CUresult tex_op(nvgpu_cuda_tex_args *a) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_TEX_OBJ, a);
        st = a->cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuTexObjectCreate(CUtexObject *pTexObject,
                                  const CUDA_RESOURCE_DESC *pResDesc,
                                  const CUDA_TEXTURE_DESC *pTexDesc,
                                  const CUDA_RESOURCE_VIEW_DESC *pResViewDesc) {
    if (!pTexObject || !pResDesc || !pTexDesc) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_tex_args a;
    memset(&a, 0, sizeof(a));
    a.action = TEX_CREATE;
    a.res_type = pResDesc->resType;
    a.res_flags = pResDesc->flags;
    if (pResDesc->resType == 0) a.res_handle_or_devptr = (uint64_t)(uintptr_t)pResDesc->res.array.hArray;
    else if (pResDesc->resType == 1) a.res_handle_or_devptr = (uint64_t)(uintptr_t)pResDesc->res.mipmap.hMipmappedArray;
    else if (pResDesc->resType == 2) {
        a.res_handle_or_devptr = pResDesc->res.linear.devPtr;
        a.res_format = pResDesc->res.linear.format;
        a.res_num_channels = pResDesc->res.linear.numChannels;
        a.res_size_or_width = pResDesc->res.linear.sizeInBytes;
    } else if (pResDesc->resType == 3) {
        a.res_handle_or_devptr = pResDesc->res.pitch2D.devPtr;
        a.res_format = pResDesc->res.pitch2D.format;
        a.res_num_channels = pResDesc->res.pitch2D.numChannels;
        a.res_size_or_width = pResDesc->res.pitch2D.width;
        a.res_height = pResDesc->res.pitch2D.height;
        a.res_pitch_bytes = pResDesc->res.pitch2D.pitchInBytes;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (int i = 0; i < 3; i++) a.address_mode[i] = pTexDesc->addressMode[i];
    a.filter_mode = pTexDesc->filterMode;
    a.tex_flags = pTexDesc->flags;
    a.max_anisotropy = pTexDesc->maxAnisotropy;
    a.mipmap_filter_mode = pTexDesc->mipmapFilterMode;
    a.mipmap_level_bias = pTexDesc->mipmapLevelBias;
    a.min_mipmap_level_clamp = pTexDesc->minMipmapLevelClamp;
    a.max_mipmap_level_clamp = pTexDesc->maxMipmapLevelClamp;
    for (int i = 0; i < 4; i++) a.border_color[i] = pTexDesc->borderColor[i];
    if (pResViewDesc) {
        a.has_view = 1U;
        a.view_format = pResViewDesc->format;
        a.view_width = pResViewDesc->width;
        a.view_height = pResViewDesc->height;
        a.view_depth = pResViewDesc->depth;
        a.first_mipmap_level = pResViewDesc->firstMipmapLevel;
        a.last_mipmap_level = pResViewDesc->lastMipmapLevel;
        a.first_layer = pResViewDesc->firstLayer;
        a.last_layer = pResViewDesc->lastLayer;
    }
    CUresult st = tex_op(&a);
    if (st == CUDA_SUCCESS) *pTexObject = a.tex_obj;
    return st;
}

CUresult WINAPI cuTexObjectDestroy(CUtexObject texObject) {
    nvgpu_cuda_tex_args a;
    memset(&a, 0, sizeof(a));
    a.action = TEX_DESTROY;
    a.tex_obj = texObject;
    return tex_op(&a);
}

CUresult WINAPI cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc, CUtexObject texObject) {
    if (!pResDesc) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_tex_args a;
    memset(&a, 0, sizeof(a));
    a.action = TEX_GET_RES;
    a.tex_obj = texObject;
    CUresult st = tex_op(&a);
    if (st == CUDA_SUCCESS) {
        memset(pResDesc, 0, sizeof(*pResDesc));
        pResDesc->resType = a.res_type;
        pResDesc->flags = a.res_flags;
        if (a.res_type == 0) pResDesc->res.array.hArray = (CUarray)(uintptr_t)a.res_handle_or_devptr;
        else if (a.res_type == 1) pResDesc->res.mipmap.hMipmappedArray = (CUmipmappedArray)(uintptr_t)a.res_handle_or_devptr;
        else if (a.res_type == 2) {
            pResDesc->res.linear.devPtr = a.res_handle_or_devptr;
            pResDesc->res.linear.format = a.res_format;
            pResDesc->res.linear.numChannels = a.res_num_channels;
            pResDesc->res.linear.sizeInBytes = (size_t)a.res_size_or_width;
        } else if (a.res_type == 3) {
            pResDesc->res.pitch2D.devPtr = a.res_handle_or_devptr;
            pResDesc->res.pitch2D.format = a.res_format;
            pResDesc->res.pitch2D.numChannels = a.res_num_channels;
            pResDesc->res.pitch2D.width = (size_t)a.res_size_or_width;
            pResDesc->res.pitch2D.height = (size_t)a.res_height;
            pResDesc->res.pitch2D.pitchInBytes = (size_t)a.res_pitch_bytes;
        }
    }
    return st;
}

CUresult WINAPI cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *pTexDesc, CUtexObject texObject) {
    if (!pTexDesc) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_tex_args a;
    memset(&a, 0, sizeof(a));
    a.action = TEX_GET_TEX;
    a.tex_obj = texObject;
    CUresult st = tex_op(&a);
    if (st == CUDA_SUCCESS) {
        memset(pTexDesc, 0, sizeof(*pTexDesc));
        for (int i = 0; i < 3; i++) pTexDesc->addressMode[i] = a.address_mode[i];
        pTexDesc->filterMode = a.filter_mode;
        pTexDesc->flags = a.tex_flags;
        pTexDesc->maxAnisotropy = a.max_anisotropy;
        pTexDesc->mipmapFilterMode = a.mipmap_filter_mode;
        pTexDesc->mipmapLevelBias = a.mipmap_level_bias;
        pTexDesc->minMipmapLevelClamp = a.min_mipmap_level_clamp;
        pTexDesc->maxMipmapLevelClamp = a.max_mipmap_level_clamp;
        for (int i = 0; i < 4; i++) pTexDesc->borderColor[i] = a.border_color[i];
    }
    return st;
}

CUresult WINAPI cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC *pResViewDesc, CUtexObject texObject) {
    if (!pResViewDesc) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_tex_args a;
    memset(&a, 0, sizeof(a));
    a.action = TEX_GET_VIEW;
    a.tex_obj = texObject;
    CUresult st = tex_op(&a);
    if (st == CUDA_SUCCESS) {
        memset(pResViewDesc, 0, sizeof(*pResViewDesc));
        pResViewDesc->format = a.view_format;
        pResViewDesc->width = (size_t)a.view_width;
        pResViewDesc->height = (size_t)a.view_height;
        pResViewDesc->depth = (size_t)a.view_depth;
        pResViewDesc->firstMipmapLevel = a.first_mipmap_level;
        pResViewDesc->lastMipmapLevel = a.last_mipmap_level;
        pResViewDesc->firstLayer = a.first_layer;
        pResViewDesc->lastLayer = a.last_layer;
    }
    return st;
}

/* ---- Modules, Functions & Occupancy ---- */
CUresult WINAPI cuModuleLoadData(CUmodule *module, const void *image) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    const size_t limit = 256u << 20;
    const uint8_t *p = (const uint8_t *)image;
    uint32_t magic = 0;
    memcpy(&magic, p, 4);
    if (magic == 0x466243B1U) { /* __fatBinC_Wrapper_t */
        const void *inner = NULL;
        memcpy(&inner, p + 8, sizeof(inner));
        if (!inner) return CUDA_ERROR_INVALID_IMAGE;
        image = inner;
        p = (const uint8_t *)inner;
        memcpy(&magic, p, 4);
    }

    size_t sz = 0;
    if (magic == 0xBA55ED50U) { /* FatbinHdr */
        uint16_t hdr_sz = 0;
        uint64_t body_sz = 0;
        memcpy(&hdr_sz, p + 6, 2);
        memcpy(&body_sz, p + 8, 8);
        if (hdr_sz < 16 || body_sz > limit - hdr_sz) return CUDA_ERROR_INVALID_IMAGE;
        sz = (size_t)hdr_sz + (size_t)body_sz;
    } else if (memcmp(p, "\x7f""ELF", 4) == 0) {
        uint64_t e_phoff = 0, e_shoff = 0;
        uint16_t e_phentsize = 0, e_phnum16 = 0, e_shentsize = 0, e_shnum16 = 0;
        memcpy(&e_phoff, p + 32, 8);
        memcpy(&e_shoff, p + 40, 8);
        memcpy(&e_phentsize, p + 54, 2);
        memcpy(&e_phnum16, p + 56, 2);
        memcpy(&e_shentsize, p + 58, 2);
        memcpy(&e_shnum16, p + 60, 2);
        if (e_shentsize != 64 || !e_shoff || e_shoff > limit)
            return CUDA_ERROR_INVALID_IMAGE;
        uint64_t shnum = e_shnum16;
        if (shnum == 0) {
            /* ELF64 SHN_XINDEX: true section count lives in shdr[0].sh_size */
            if (e_shoff > limit - 64) return CUDA_ERROR_INVALID_IMAGE;
            memcpy(&shnum, p + e_shoff + 32, 8);
        }
        if (!shnum || shnum > (limit - e_shoff) / e_shentsize)
            return CUDA_ERROR_INVALID_IMAGE;
        sz = (size_t)(e_shoff + shnum * e_shentsize);
        for (uint64_t i = 0; i < shnum; i++) {
            const uint8_t *sh = p + e_shoff + (size_t)(i * e_shentsize);
            uint32_t sh_type = 0;
            uint64_t sh_off = 0, sh_sz = 0;
            memcpy(&sh_type, sh + 4, 4);
            memcpy(&sh_off, sh + 24, 8);
            memcpy(&sh_sz, sh + 32, 8);
            if (i == 0 && sh_type == 0 /* SHT_NULL */) continue;
            if (sh_type != 8 && (sh_off > limit || sh_sz > limit - sh_off)) return CUDA_ERROR_INVALID_IMAGE;
            if (sh_type != 8 /* SHT_NOBITS */ && sh_off + sh_sz > sz)
                sz = (size_t)(sh_off + sh_sz);
        }
        if (e_phoff && e_phnum16) {
            uint64_t phnum = e_phnum16;
            if (phnum == 0xFFFFU) {
                /* PN_XNUM: real program header count lives in shdr[0].sh_info */
                uint32_t sh0_info = 0;
                memcpy(&sh0_info, p + e_shoff + 44, 4);
                phnum = sh0_info;
            }
            if (e_phentsize != 56 || e_phoff > limit || phnum > (limit - e_phoff) / e_phentsize)
                return CUDA_ERROR_INVALID_IMAGE;
            size_t ph_end = (size_t)(e_phoff + phnum * e_phentsize);
            if (ph_end > sz) sz = ph_end;
            for (uint64_t i = 0; i < phnum; i++) {
                const uint8_t *ph = p + e_phoff + (size_t)(i * e_phentsize);
                uint64_t p_off = 0, p_filesz = 0;
                memcpy(&p_off, ph + 8, 8);
                memcpy(&p_filesz, ph + 32, 8);
                if (p_off > limit || p_filesz > limit - p_off)
                    return CUDA_ERROR_INVALID_IMAGE;
                if (p_filesz && p_off + p_filesz > sz)
                    sz = (size_t)(p_off + p_filesz);
            }
        }
    } else {
        size_t slen = strnlen((const char *)p, limit);
        if (slen == 0 || slen >= limit) return CUDA_ERROR_INVALID_IMAGE;
        sz = slen + 1;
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
    if (sz <= 0 || sz > (256L << 20)) {
        fclose(fp);
        return CUDA_ERROR_INVALID_IMAGE;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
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
    buf[sz] = 0;
    nvgpu_cuda_module_load_args a = {
        .image_ptr = (uint64_t)(uintptr_t)buf,
        .image_size = (uint64_t)sz + 1,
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
    CUcontext ctx = current() ? current() : g_primary;
    CUresult st = ctx ? context_locked(CUDA_SELECT, &ctx) : CUDA_ERROR_INVALID_CONTEXT;
    if (st == CUDA_SUCCESS) {
        unix_call(NVGPU_CUDA_OP_MODULE_UNLOAD, &a);
        if (!a.cu_result) invalidate_functions_locked(ctx, a.mod_id);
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

CUresult WINAPI cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    if (!hmod || !name || strlen(name) >= 256) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_get_global_args a;
    memset(&a, 0, sizeof(a));
    a.mod_id = (uint64_t)(uintptr_t)hmod;
    snprintf(a.name, sizeof(a.name), "%s", name);
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_MODULE_GET_GLOBAL, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) {
        if (dptr) *dptr = (CUdeviceptr)a.dev_ptr;
        if (bytes) *bytes = (size_t)a.bytes;
    }
    return st;
}

CUresult WINAPI cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    return cuModuleGetGlobal_v2(dptr, bytes, hmod, name);
}

static CUresult link_op(nvgpu_cuda_link_args *a) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_LINK, a);
        st = a->cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuLinkCreate_v2(unsigned int numOptions, int *options, void **optionValues, CUlinkState *stateOut) {
    if (!stateOut) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_link_args a = {
        .action = LINK_CREATE,
        .num_options = numOptions,
        .options_ptr = (uint64_t)(uintptr_t)options,
        .option_vals_ptr = (uint64_t)(uintptr_t)optionValues,
    };
    CUresult st = link_op(&a);
    if (st == CUDA_SUCCESS) *stateOut = (CUlinkState)(uintptr_t)a.link_id;
    return st;
}

CUresult WINAPI cuLinkCreate(unsigned int numOptions, int *options, void **optionValues, CUlinkState *stateOut) {
    return cuLinkCreate_v2(numOptions, options, optionValues, stateOut);
}

CUresult WINAPI cuLinkAddData_v2(CUlinkState state, int type, void *data, size_t size,
                                 const char *name, unsigned int numOptions, int *options, void **optionValues) {
    if (!state || !data || !size) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_link_args a = {
        .action = LINK_ADD_DATA,
        .link_id = (uint64_t)(uintptr_t)state,
        .jit_type = type,
        .num_options = numOptions,
        .options_ptr = (uint64_t)(uintptr_t)options,
        .option_vals_ptr = (uint64_t)(uintptr_t)optionValues,
        .data_ptr = (uint64_t)(uintptr_t)data,
        .data_size = (uint64_t)size,
        .name_ptr = (uint64_t)(uintptr_t)name,
    };
    return link_op(&a);
}

CUresult WINAPI cuLinkAddData(CUlinkState state, int type, void *data, size_t size,
                              const char *name, unsigned int numOptions, int *options, void **optionValues) {
    return cuLinkAddData_v2(state, type, data, size, name, numOptions, options, optionValues);
}

CUresult WINAPI cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut) {
    if (!state || !cubinOut) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_link_args a = {
        .action = LINK_COMPLETE,
        .link_id = (uint64_t)(uintptr_t)state,
    };
    CUresult st = link_op(&a);
    if (st == CUDA_SUCCESS) {
        *cubinOut = (void *)(uintptr_t)a.cubin_out;
        if (sizeOut) *sizeOut = (size_t)a.size_out;
    }
    return st;
}

CUresult WINAPI cuLinkDestroy(CUlinkState state) {
    if (!state) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_link_args a = {
        .action = LINK_DESTROY,
        .link_id = (uint64_t)(uintptr_t)state,
    };
    return link_op(&a);
}

CUresult WINAPI cuFuncSetCacheConfig(CUfunction hfunc, int config) {
    if (!hfunc) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = {
        .action = MISC_FUNC_SET_CACHE_CFG,
        .handle = (uint64_t)(uintptr_t)hfunc,
        .arg0 = (uint64_t)(int64_t)config,
    };
    return ctx_misc_op(&a);
}

CUresult WINAPI cuFuncSetAttribute(CUfunction hfunc, int attrib, int value) {
    if (!hfunc) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = {
        .action = MISC_FUNC_SET_ATTR,
        .handle = (uint64_t)(uintptr_t)hfunc,
        .arg0 = (uint64_t)(int64_t)attrib,
        .arg1 = (uint64_t)(int64_t)value,
    };
    return ctx_misc_op(&a);
}

CUresult WINAPI cuFuncSetSharedMemConfig(CUfunction hfunc, int config) {
    if (!hfunc) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = {
        .action = MISC_FUNC_SET_SMEM_CFG,
        .handle = (uint64_t)(uintptr_t)hfunc,
        .arg0 = (uint64_t)(int64_t)config,
    };
    return ctx_misc_op(&a);
}

CUresult WINAPI cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc) {
    if (!pi || !hfunc) return CUDA_ERROR_INVALID_VALUE;
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        nvgpu_cuda_attr_args a = { .attrib = attrib, .handle = (uint64_t)(uintptr_t)hfunc };
        (void)unix_call(NVGPU_CUDA_OP_FUNC_ATTR, &a);
        st = a.cu_result;
        if (st == CUDA_SUCCESS) {
            *pi = a.value;
        } else {
            const FuncCacheEntry *fe = lookup_func_locked((uint64_t)(uintptr_t)hfunc);
            if (fe) {
                st = CUDA_SUCCESS;
                switch (attrib) {
                case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = 1024; break;
                case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:     *pi = (int)fe->smem_size; break;
                case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:      *pi = (int)fe->const_size; break;
                case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:      *pi = (int)fe->slm_size; break;
                case CU_FUNC_ATTRIBUTE_NUM_REGS:              *pi = (int)(fe->num_gprs ? fe->num_gprs : 32); break;
                case CU_FUNC_ATTRIBUTE_PTX_VERSION:           *pi = 120; break;
                case CU_FUNC_ATTRIBUTE_BINARY_VERSION:        *pi = 120; break;
                default: st = CUDA_ERROR_INVALID_VALUE; break;
                }
            }
        }
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
    if (!numBlocks || !func || blockSize <= 0) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_occ_args a = {
        .action = OCC_MAX_BLOCKS,
        .func_id = (uint64_t)(uintptr_t)func,
        .block_size = blockSize,
        .dynamic_smem = (uint64_t)dynamicSMemSize,
        .flags = flags,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_OCCUPANCY, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    if (st == CUDA_SUCCESS) *numBlocks = a.out_block_size;
    return st;
}

CUresult WINAPI cuOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize) {
    return cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        numBlocks, func, blockSize, dynamicSMemSize, 0);
}

CUresult WINAPI cuOccupancyMaxPotentialBlockSizeWithFlags(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize,
    size_t dynamicSMemSize, int blockSizeLimit, unsigned int flags) {
    if (!minGridSize || !blockSize || !func) return CUDA_ERROR_INVALID_VALUE;
    if (!blockSizeToDynamicSMemSize) {
        nvgpu_cuda_occ_args a = {
            .action = OCC_POTENTIAL_NULL,
            .func_id = (uint64_t)(uintptr_t)func,
            .dynamic_smem = (uint64_t)dynamicSMemSize,
            .block_size_limit = blockSizeLimit,
            .flags = flags,
        };
        EnterCriticalSection(&g_lock);
        CUresult st = require_context_locked();
        if (st == CUDA_SUCCESS) {
            (void)unix_call(NVGPU_CUDA_OP_OCCUPANCY, &a);
            st = a.cu_result;
        }
        LeaveCriticalSection(&g_lock);
        if (st == CUDA_SUCCESS) {
            *minGridSize = a.out_min_grid;
            *blockSize = a.out_block_size;
        }
        return st;
    }

    /* Evaluate Windows x64 callback inside PE space so Windows function pointers
     * are NEVER passed across Wine's Unix boundary or into the Linux guest! */
    int max_threads = 1024;
    (void)cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func);
    if (max_threads <= 0 || max_threads > 1024) max_threads = 1024;
    int limit = (blockSizeLimit > 0 && blockSizeLimit < max_threads) ? blockSizeLimit : max_threads;
    int num_sms = (int)(g_info.mp_count ? g_info.mp_count : 48U);

    int best_threads = -1, best_block = 0, best_blocks_per_sm = 0;
    int start = (limit < 32) ? limit : ((limit / 32) * 32);
    int step = (limit < 32) ? limit : 32;
    if (step <= 0) return CUDA_ERROR_INVALID_VALUE;

    for (int b = start; b >= 1; b -= step) {
        size_t dsmem = blockSizeToDynamicSMemSize(b);
        int nblk = 0;
        CUresult r = cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&nblk, func, b, dsmem, flags);
        if (r != CUDA_SUCCESS) return r;
        int active = nblk * b;
        if (active > best_threads) {
            best_threads = active;
            best_block = b;
            best_blocks_per_sm = nblk;
        }
        if (limit < 32) break;
    }
    *blockSize = best_block;
    *minGridSize = best_blocks_per_sm * num_sms;
    return CUDA_SUCCESS;
}

CUresult WINAPI cuOccupancyMaxPotentialBlockSize(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize,
    size_t dynamicSMemSize, int blockSizeLimit) {
    return cuOccupancyMaxPotentialBlockSizeWithFlags(
        minGridSize, blockSize, func, blockSizeToDynamicSMemSize,
        dynamicSMemSize, blockSizeLimit, 0);
}

/* ---- Kernel Launch & LaunchEx ---- */
CUresult WINAPI cuLaunchKernel(CUfunction f,
                               unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                               unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                               unsigned int sharedMemBytes,
                               CUstream hStream,
                               void **kernelParams,
                               void **extra) {
    if (!f || !gridDimX || !gridDimY || !gridDimZ || gridDimX > 0x7fffffff ||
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
        .grid_x = gridDimX,
        .grid_y = gridDimY,
        .grid_z = gridDimZ,
        .block_x = blockDimX,
        .block_y = blockDimY,
        .block_z = blockDimZ,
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

CUresult WINAPI cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f,
                                 void **kernelParams, void **extra) {
    if (!config || !f || (kernelParams && extra)) return CUDA_ERROR_INVALID_VALUE;
    if (config->numAttrs == 0) {
        return cuLaunchKernel(f,
                              config->gridDimX, config->gridDimY, config->gridDimZ,
                              config->blockDimX, config->blockDimY, config->blockDimZ,
                              config->sharedMemBytes, config->hStream,
                              kernelParams, extra);
    }
    if (!config->gridDimX || !config->gridDimY || !config->gridDimZ ||
        !config->blockDimX || !config->blockDimY || !config->blockDimZ ||
        config->blockDimX * config->blockDimY * config->blockDimZ > 1024 ||
        config->numAttrs > 16 || !config->attrs)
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

    nvgpu_cuda_launch_ex_args a = {
        .func_id = (uint64_t)(uintptr_t)f,
        .grid_x = config->gridDimX, .grid_y = config->gridDimY, .grid_z = config->gridDimZ,
        .block_x = config->blockDimX, .block_y = config->blockDimY, .block_z = config->blockDimZ,
        .shared_mem_bytes = config->sharedMemBytes,
        .params_ptr = (uint64_t)(uintptr_t)pbytes,
        .params_size = (uint32_t)psize,
        .pointer_array = kernelParams != NULL,
        .stream_id = (uint64_t)(uintptr_t)config->hStream,
        .attrs_ptr = (uint64_t)(uintptr_t)config->attrs,
        .num_attrs = config->numAttrs,
    };
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_LAUNCH_EX, &a);
        st = a.cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

/* ---- Streams, Events & CUDA Graphs ---- */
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

CUresult WINAPI cuStreamCreateWithPriority(CUstream *phStream, unsigned int flags, int priority) {
    if (!phStream || (flags & ~1u)) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = {
        .action = MISC_STREAM_CREATE_PRIO,
        .arg0 = flags,
        .arg1 = (uint64_t)(int64_t)priority,
    };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) *phStream = (CUstream)(uintptr_t)a.out0;
    return st;
}

CUresult WINAPI cuStreamGetPriority(CUstream hStream, int *priority) {
    if (!priority) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = {
        .action = MISC_STREAM_GET_PRIO,
        .handle = (uint64_t)(uintptr_t)hStream,
    };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) *priority = (int)a.out0;
    return st;
}

CUresult WINAPI cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_misc_args a = {
        .action = MISC_STREAM_GET_FLAGS,
        .handle = (uint64_t)(uintptr_t)hStream,
    };
    CUresult st = ctx_misc_op(&a);
    if (st == CUDA_SUCCESS) *flags = (unsigned int)a.out0;
    return st;
}

CUresult WINAPI cuStreamGetCtx(CUstream hStream, CUcontext *pctx) {
    (void)hStream;
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = current();
    if (!c) return CUDA_ERROR_INVALID_CONTEXT;
    *pctx = c;
    return CUDA_SUCCESS;
}

CUresult WINAPI cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr, size_t length, unsigned int flags) {
    (void)hStream; (void)dptr; (void)length; (void)flags;
    if (!current()) return CUDA_ERROR_INVALID_CONTEXT;
    return CUDA_SUCCESS;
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
    nvgpu_cuda_stream_event_args a = {
        .stream_id = (uint64_t)(uintptr_t)hStream,
        .event_id = (uint64_t)(uintptr_t)hEvent,
        .flags = Flags,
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
    if (Flags & ~7u) return CUDA_ERROR_NOT_SUPPORTED;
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

CUresult WINAPI cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
    (void)flags;
    return cuEventRecord(hEvent, hStream);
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

static CUresult graph_op(nvgpu_cuda_graph_args *a) {
    EnterCriticalSection(&g_lock);
    CUresult st = require_context_locked();
    if (st == CUDA_SUCCESS) {
        (void)unix_call(NVGPU_CUDA_OP_GRAPH, a);
        st = a->cu_result;
    }
    LeaveCriticalSection(&g_lock);
    return st;
}

CUresult WINAPI cuStreamBeginCapture_v2(CUstream hStream, int mode) {
    nvgpu_cuda_graph_args a = {
        .action = GRAPH_BEGIN_CAP,
        .stream_id = (uint64_t)(uintptr_t)hStream,
        .mode_or_status = mode,
    };
    return graph_op(&a);
}
CUresult WINAPI cuStreamBeginCapture(CUstream hStream, int mode) {
    return cuStreamBeginCapture_v2(hStream, mode);
}

CUresult WINAPI cuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = {
        .action = GRAPH_END_CAP,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    CUresult st = graph_op(&a);
    if (st == CUDA_SUCCESS) *phGraph = (CUgraph)(uintptr_t)a.graph_id;
    return st;
}

CUresult WINAPI cuStreamIsCapturing(CUstream hStream, int *captureStatus) {
    if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = {
        .action = GRAPH_IS_CAP,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    CUresult st = graph_op(&a);
    if (st == CUDA_SUCCESS) *captureStatus = a.mode_or_status;
    return st;
}

CUresult WINAPI cuGraphCreate(CUgraph *phGraph, unsigned int flags) {
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = { .action = GRAPH_CREATE, .flags = flags };
    CUresult st = graph_op(&a);
    if (st == CUDA_SUCCESS) *phGraph = (CUgraph)(uintptr_t)a.graph_id;
    return st;
}

CUresult WINAPI cuGraphDestroy(CUgraph hGraph) {
    if (!hGraph) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = { .action = GRAPH_DESTROY, .graph_id = (uint64_t)(uintptr_t)hGraph };
    return graph_op(&a);
}

CUresult WINAPI cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags) {
    if (!phGraphExec || !hGraph) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = {
        .action = GRAPH_INSTANTIATE,
        .graph_id = (uint64_t)(uintptr_t)hGraph,
        .flags = flags,
    };
    CUresult st = graph_op(&a);
    if (st == CUDA_SUCCESS) *phGraphExec = (CUgraphExec)(uintptr_t)a.graph_exec_id;
    return st;
}

CUresult WINAPI cuGraphInstantiate_v2(CUgraphExec *phGraphExec, CUgraph hGraph,
                                      void *phErrorNode, char *logBuffer, size_t bufferSize) {
    (void)phErrorNode; (void)logBuffer; (void)bufferSize;
    return cuGraphInstantiateWithFlags(phGraphExec, hGraph, 0);
}

CUresult WINAPI cuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph,
                                   void *phErrorNode, char *logBuffer, size_t bufferSize) {
    return cuGraphInstantiate_v2(phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize);
}

CUresult WINAPI cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    if (!hGraphExec) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = {
        .action = GRAPH_LAUNCH,
        .graph_exec_id = (uint64_t)(uintptr_t)hGraphExec,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    return graph_op(&a);
}

CUresult WINAPI cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream) {
    if (!hGraphExec) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = {
        .action = GRAPH_UPLOAD,
        .graph_exec_id = (uint64_t)(uintptr_t)hGraphExec,
        .stream_id = (uint64_t)(uintptr_t)hStream,
    };
    return graph_op(&a);
}

CUresult WINAPI cuGraphExecDestroy(CUgraphExec hGraphExec) {
    if (!hGraphExec) return CUDA_ERROR_INVALID_VALUE;
    nvgpu_cuda_graph_args a = {
        .action = GRAPH_EXEC_DESTROY,
        .graph_exec_id = (uint64_t)(uintptr_t)hGraphExec,
    };
    return graph_op(&a);
}

typedef void (WINAPI *nvgpu_custream_cb_t)(CUstream hStream, CUresult status, void *userData);

CUresult WINAPI cuStreamAddCallback(CUstream hStream, nvgpu_custream_cb_t callback,
                                    void *userData, unsigned int flags) {
    if (!callback || flags != 0) return CUDA_ERROR_INVALID_VALUE;
    CUresult st = cuStreamSynchronize(hStream);
    if (st == CUDA_SUCCESS) callback(hStream, CUDA_SUCCESS, userData);
    return st;
}

CUresult WINAPI cuLaunchCooperativeKernel(CUfunction f,
                                          unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                          unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                          unsigned int sharedMemBytes, CUstream hStream, void **kernelParams) {
    return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ,
                          blockDimX, blockDimY, blockDimZ,
                          sharedMemBytes, hStream, kernelParams, NULL);
}

CUresult WINAPI cuModuleGetTexRef(void **pTexRef, CUmodule hmod, const char *name) {
    (void)hmod; (void)name;
    if (!pTexRef) return CUDA_ERROR_INVALID_VALUE;
    *pTexRef = NULL;
    return CUDA_ERROR_NOT_FOUND;
}

CUresult WINAPI cuImportExternalMemory(void **extMem_out, const void *memHandleDesc) {
    (void)memHandleDesc;
    if (!extMem_out) return CUDA_ERROR_INVALID_VALUE;
    *extMem_out = NULL;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuDestroyExternalMemory(void *extMem) {
    return extMem ? CUDA_ERROR_NOT_SUPPORTED : CUDA_ERROR_INVALID_VALUE;
}

CUresult WINAPI cuExternalMemoryGetMappedBuffer(CUdeviceptr *devPtr, void *extMem, const void *bufferDesc) {
    (void)extMem; (void)bufferDesc;
    if (!devPtr) return CUDA_ERROR_INVALID_VALUE;
    *devPtr = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuExternalMemoryGetMappedMipmappedArray(CUmipmappedArray *mipmap, void *extMem, const void *mipmapDesc) {
    (void)extMem; (void)mipmapDesc;
    if (!mipmap) return CUDA_ERROR_INVALID_VALUE;
    *mipmap = NULL;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuGLCtxCreate_v2(CUcontext *pCtx, unsigned int Flags, CUdevice device) {
    (void)Flags; (void)device;
    if (!pCtx) return CUDA_ERROR_INVALID_VALUE;
    *pCtx = NULL;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuGraphicsGLRegisterImage(void **pCudaResource, unsigned int image, unsigned int target, unsigned int Flags) {
    (void)image; (void)target; (void)Flags;
    if (!pCudaResource) return CUDA_ERROR_INVALID_VALUE;
    *pCudaResource = NULL;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuGraphicsResourceSetMapFlags_v2(void *resource, unsigned int flags) {
    (void)resource; (void)flags;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuGraphicsSubResourceGetMappedArray(CUarray *pArray, void *resource, unsigned int arrayIndex, unsigned int mipLevel) {
    (void)resource; (void)arrayIndex; (void)mipLevel;
    if (!pArray) return CUDA_ERROR_INVALID_VALUE;
    *pArray = NULL;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuGraphicsUnmapResources(unsigned int count, void **resources, CUstream hStream) {
    (void)count; (void)resources; (void)hStream;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuGraphicsUnregisterResource(void *resource) {
    (void)resource;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult WINAPI cuGetExportTable(const void **ppExportTable, const void *pExportTableId) {
    (void)pExportTableId;
    if (!ppExportTable) return CUDA_ERROR_INVALID_VALUE;
    *ppExportTable = NULL;
    return CUDA_ERROR_NOT_FOUND;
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
    { "cuDeviceGetPCIBusId", (void *)cuDeviceGetPCIBusId },
    { "cuDeviceGetByPCIBusId", (void *)cuDeviceGetByPCIBusId },
    { "cuDeviceCanAccessPeer", (void *)cuDeviceCanAccessPeer },
    { "cuDeviceGetP2PAttribute", (void *)cuDeviceGetP2PAttribute },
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
    { "cuCtxGetLimit", (void *)cuCtxGetLimit },
    { "cuCtxSetLimit", (void *)cuCtxSetLimit },
    { "cuCtxGetCacheConfig", (void *)cuCtxGetCacheConfig },
    { "cuCtxSetCacheConfig", (void *)cuCtxSetCacheConfig },
    { "cuCtxGetFlags", (void *)cuCtxGetFlags },
    { "cuCtxGetSharedMemConfig", (void *)cuCtxGetSharedMemConfig },
    { "cuCtxSetSharedMemConfig", (void *)cuCtxSetSharedMemConfig },
    { "cuCtxGetStreamPriorityRange", (void *)cuCtxGetStreamPriorityRange },
    { "cuCtxEnablePeerAccess", (void *)cuCtxEnablePeerAccess },
    { "cuCtxDisablePeerAccess", (void *)cuCtxDisablePeerAccess },
    { "cuDevicePrimaryCtxRetain", (void *)cuDevicePrimaryCtxRetain },
    { "cuDevicePrimaryCtxRelease", (void *)cuDevicePrimaryCtxRelease_v2 },
    { "cuDevicePrimaryCtxRelease_v2", (void *)cuDevicePrimaryCtxRelease_v2 },
    { "cuDevicePrimaryCtxGetState", (void *)cuDevicePrimaryCtxGetState },
    { "cuDevicePrimaryCtxReset", (void *)cuDevicePrimaryCtxReset_v2 },
    { "cuDevicePrimaryCtxReset_v2", (void *)cuDevicePrimaryCtxReset_v2 },
    { "cuDevicePrimaryCtxSetFlags", (void *)cuDevicePrimaryCtxSetFlags_v2 },
    { "cuDevicePrimaryCtxSetFlags_v2", (void *)cuDevicePrimaryCtxSetFlags_v2 },
    { "cuMemHostAlloc", (void *)cuMemHostAlloc },
    { "cuMemAllocHost", (void *)cuMemAllocHost_v2 },
    { "cuMemAllocHost_v2", (void *)cuMemAllocHost_v2 },
    { "cuMemFreeHost", (void *)cuMemFreeHost },
    { "cuMemHostGetDevicePointer", (void *)cuMemHostGetDevicePointer_v2 },
    { "cuMemHostGetDevicePointer_v2", (void *)cuMemHostGetDevicePointer_v2 },
    { "cuMemHostGetFlags", (void *)cuMemHostGetFlags },
    { "cuMemAlloc", (void *)cuMemAlloc_v2 },
    { "cuMemAlloc_v2", (void *)cuMemAlloc_v2 },
    { "cuMemAllocPitch", (void *)cuMemAllocPitch_v2 },
    { "cuMemAllocPitch_v2", (void *)cuMemAllocPitch_v2 },
    { "cuMemFree", (void *)cuMemFree_v2 },
    { "cuMemFree_v2", (void *)cuMemFree_v2 },
    { "cuMemGetInfo", (void *)cuMemGetInfo_v2 },
    { "cuMemGetInfo_v2", (void *)cuMemGetInfo_v2 },
    { "cuMemGetAddressRange", (void *)cuMemGetAddressRange_v2 },
    { "cuMemGetAddressRange_v2", (void *)cuMemGetAddressRange_v2 },
    { "cuMemAllocManaged", (void *)cuMemAllocManaged },
    { "cuMemPrefetchAsync", (void *)cuMemPrefetchAsync },
    { "cuMemPrefetchAsync_v2", (void *)cuMemPrefetchAsync_v2 },
    { "cuMemAdvise", (void *)cuMemAdvise },
    { "cuMemAdvise_v2", (void *)cuMemAdvise_v2 },
    { "cuPointerGetAttribute", (void *)cuPointerGetAttribute },
    { "cuPointerGetAttributes", (void *)cuPointerGetAttributes },
    { "cuMemcpy", (void *)cuMemcpy },
    { "cuMemcpyAsync", (void *)cuMemcpyAsync },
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
    { "cuMemcpyHtoA", (void *)cuMemcpyHtoA_v2 },
    { "cuMemcpyHtoA_v2", (void *)cuMemcpyHtoA_v2 },
    { "cuMemcpyHtoAAsync", (void *)cuMemcpyHtoAAsync_v2 },
    { "cuMemcpyHtoAAsync_v2", (void *)cuMemcpyHtoAAsync_v2 },
    { "cuMemcpyAtoH", (void *)cuMemcpyAtoH_v2 },
    { "cuMemcpyAtoH_v2", (void *)cuMemcpyAtoH_v2 },
    { "cuMemcpyAtoHAsync", (void *)cuMemcpyAtoHAsync_v2 },
    { "cuMemcpyAtoHAsync_v2", (void *)cuMemcpyAtoHAsync_v2 },
    { "cuMemcpyDtoA", (void *)cuMemcpyDtoA_v2 },
    { "cuMemcpyDtoA_v2", (void *)cuMemcpyDtoA_v2 },
    { "cuMemcpyAtoD", (void *)cuMemcpyAtoD_v2 },
    { "cuMemcpyAtoD_v2", (void *)cuMemcpyAtoD_v2 },
    { "cuMemcpyAtoA", (void *)cuMemcpyAtoA_v2 },
    { "cuMemcpyAtoA_v2", (void *)cuMemcpyAtoA_v2 },
    { "cuMemcpy2D", (void *)cuMemcpy2D_v2 },
    { "cuMemcpy2D_v2", (void *)cuMemcpy2D_v2 },
    { "cuMemcpy2DUnaligned", (void *)cuMemcpy2DUnaligned_v2 },
    { "cuMemcpy2DUnaligned_v2", (void *)cuMemcpy2DUnaligned_v2 },
    { "cuMemcpy2DAsync", (void *)cuMemcpy2DAsync_v2 },
    { "cuMemcpy2DAsync_v2", (void *)cuMemcpy2DAsync_v2 },
    { "cuMemcpy3D", (void *)cuMemcpy3D_v2 },
    { "cuMemcpy3D_v2", (void *)cuMemcpy3D_v2 },
    { "cuMemcpy3DAsync", (void *)cuMemcpy3DAsync_v2 },
    { "cuMemcpy3DAsync_v2", (void *)cuMemcpy3DAsync_v2 },
    { "cuMemsetD8", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8_v2", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8Async", (void *)cuMemsetD8Async },
    { "cuMemsetD16", (void *)cuMemsetD16_v2 },
    { "cuMemsetD16_v2", (void *)cuMemsetD16_v2 },
    { "cuMemsetD16Async", (void *)cuMemsetD16Async },
    { "cuMemsetD32", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32_v2", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32Async", (void *)cuMemsetD32Async },
    { "cuArrayCreate", (void *)cuArrayCreate_v2 },
    { "cuArrayCreate_v2", (void *)cuArrayCreate_v2 },
    { "cuArrayGetDescriptor", (void *)cuArrayGetDescriptor_v2 },
    { "cuArrayGetDescriptor_v2", (void *)cuArrayGetDescriptor_v2 },
    { "cuArray3DCreate", (void *)cuArray3DCreate_v2 },
    { "cuArray3DCreate_v2", (void *)cuArray3DCreate_v2 },
    { "cuArray3DGetDescriptor", (void *)cuArray3DGetDescriptor_v2 },
    { "cuArray3DGetDescriptor_v2", (void *)cuArray3DGetDescriptor_v2 },
    { "cuArrayDestroy", (void *)cuArrayDestroy },
    { "cuMipmappedArrayCreate", (void *)cuMipmappedArrayCreate },
    { "cuMipmappedArrayGetLevel", (void *)cuMipmappedArrayGetLevel },
    { "cuMipmappedArrayDestroy", (void *)cuMipmappedArrayDestroy },
    { "cuTexObjectCreate", (void *)cuTexObjectCreate },
    { "cuTexObjectDestroy", (void *)cuTexObjectDestroy },
    { "cuTexObjectGetResourceDesc", (void *)cuTexObjectGetResourceDesc },
    { "cuTexObjectGetTextureDesc", (void *)cuTexObjectGetTextureDesc },
    { "cuTexObjectGetResourceViewDesc", (void *)cuTexObjectGetResourceViewDesc },
    { "cuModuleLoad", (void *)cuModuleLoad },
    { "cuModuleLoadData", (void *)cuModuleLoadData },
    { "cuModuleLoadDataEx", (void *)cuModuleLoadDataEx },
    { "cuModuleLoadFatBinary", (void *)cuModuleLoadFatBinary },
    { "cuModuleUnload", (void *)cuModuleUnload },
    { "cuModuleGetFunction", (void *)cuModuleGetFunction },
    { "cuModuleGetGlobal", (void *)cuModuleGetGlobal_v2 },
    { "cuModuleGetGlobal_v2", (void *)cuModuleGetGlobal_v2 },
    { "cuLinkCreate", (void *)cuLinkCreate_v2 },
    { "cuLinkCreate_v2", (void *)cuLinkCreate_v2 },
    { "cuLinkAddData", (void *)cuLinkAddData_v2 },
    { "cuLinkAddData_v2", (void *)cuLinkAddData_v2 },
    { "cuLinkComplete", (void *)cuLinkComplete },
    { "cuLinkDestroy", (void *)cuLinkDestroy },
    { "cuFuncGetAttribute", (void *)cuFuncGetAttribute },
    { "cuFuncSetAttribute", (void *)cuFuncSetAttribute },
    { "cuFuncSetCacheConfig", (void *)cuFuncSetCacheConfig },
    { "cuFuncSetSharedMemConfig", (void *)cuFuncSetSharedMemConfig },
    { "cuOccupancyMaxActiveBlocksPerMultiprocessor", (void *)cuOccupancyMaxActiveBlocksPerMultiprocessor },
    { "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", (void *)cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags },
    { "cuOccupancyMaxPotentialBlockSize", (void *)cuOccupancyMaxPotentialBlockSize },
    { "cuOccupancyMaxPotentialBlockSizeWithFlags", (void *)cuOccupancyMaxPotentialBlockSizeWithFlags },
    { "cuLaunchKernel", (void *)cuLaunchKernel },
    { "cuLaunchKernelEx", (void *)cuLaunchKernelEx },
    { "cuStreamCreate", (void *)cuStreamCreate },
    { "cuStreamCreateWithPriority", (void *)cuStreamCreateWithPriority },
    { "cuStreamGetPriority", (void *)cuStreamGetPriority },
    { "cuStreamGetFlags", (void *)cuStreamGetFlags },
    { "cuStreamGetCtx", (void *)cuStreamGetCtx },
    { "cuStreamAttachMemAsync", (void *)cuStreamAttachMemAsync },
    { "cuStreamDestroy", (void *)cuStreamDestroy_v2 },
    { "cuStreamDestroy_v2", (void *)cuStreamDestroy_v2 },
    { "cuStreamSynchronize", (void *)cuStreamSynchronize },
    { "cuStreamQuery", (void *)cuStreamQuery },
    { "cuStreamWaitEvent", (void *)cuStreamWaitEvent },
    { "cuEventCreate", (void *)cuEventCreate },
    { "cuEventDestroy", (void *)cuEventDestroy_v2 },
    { "cuEventDestroy_v2", (void *)cuEventDestroy_v2 },
    { "cuEventRecord", (void *)cuEventRecord },
    { "cuEventRecordWithFlags", (void *)cuEventRecordWithFlags },
    { "cuEventSynchronize", (void *)cuEventSynchronize },
    { "cuEventQuery", (void *)cuEventQuery },
    { "cuEventElapsedTime", (void *)cuEventElapsedTime },
    { "cuStreamBeginCapture", (void *)cuStreamBeginCapture_v2 },
    { "cuStreamBeginCapture_v2", (void *)cuStreamBeginCapture_v2 },
    { "cuStreamEndCapture", (void *)cuStreamEndCapture },
    { "cuStreamIsCapturing", (void *)cuStreamIsCapturing },
    { "cuGraphCreate", (void *)cuGraphCreate },
    { "cuGraphDestroy", (void *)cuGraphDestroy },
    { "cuGraphInstantiate", (void *)cuGraphInstantiate_v2 },
    { "cuGraphInstantiate_v2", (void *)cuGraphInstantiate_v2 },
    { "cuGraphInstantiateWithFlags", (void *)cuGraphInstantiateWithFlags },
    { "cuGraphLaunch", (void *)cuGraphLaunch },
    { "cuGraphUpload", (void *)cuGraphUpload },
    { "cuGraphExecDestroy", (void *)cuGraphExecDestroy },
    { "cuDeviceGetLuid", (void *)cuDeviceGetLuid },
    { "cuDeviceGetProperties", (void *)cuDeviceGetProperties },
    { "cuCtxGetId", (void *)cuCtxGetId },
    { "cuStreamAddCallback", (void *)cuStreamAddCallback },
    { "cuLaunchCooperativeKernel", (void *)cuLaunchCooperativeKernel },
    { "cuModuleGetTexRef", (void *)cuModuleGetTexRef },
    { "cuImportExternalMemory", (void *)cuImportExternalMemory },
    { "cuDestroyExternalMemory", (void *)cuDestroyExternalMemory },
    { "cuExternalMemoryGetMappedBuffer", (void *)cuExternalMemoryGetMappedBuffer },
    { "cuExternalMemoryGetMappedMipmappedArray", (void *)cuExternalMemoryGetMappedMipmappedArray },
    { "cuGLCtxCreate_v2", (void *)cuGLCtxCreate_v2 },
    { "cuGraphicsGLRegisterImage", (void *)cuGraphicsGLRegisterImage },
    { "cuGraphicsResourceSetMapFlags_v2", (void *)cuGraphicsResourceSetMapFlags_v2 },
    { "cuGraphicsSubResourceGetMappedArray", (void *)cuGraphicsSubResourceGetMappedArray },
    { "cuGraphicsUnmapResources", (void *)cuGraphicsUnmapResources },
    { "cuGraphicsUnregisterResource", (void *)cuGraphicsUnregisterResource },
    { "cuGetExportTable", (void *)cuGetExportTable },
    { NULL, NULL },
};

CUresult WINAPI cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
    *pfn = NULL;
    if (flags > 2 || cudaVersion <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (flags == 2 || cudaVersion < 3020 || cudaVersion > 13090) return CUDA_ERROR_NOT_SUPPORTED;
    if (cudaVersion >= 12020) {
        if (strcmp(symbol, "cuMemPrefetchAsync") == 0) {
            *pfn = (void *)cuMemPrefetchAsync_v2;
            return CUDA_SUCCESS;
        }
        if (strcmp(symbol, "cuMemAdvise") == 0) {
            *pfn = (void *)cuMemAdvise_v2;
            return CUDA_SUCCESS;
        }
    }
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
