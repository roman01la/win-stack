/*
 * nvcuda_unix.c — Thin macOS x86_64 Wine Unix-callout proxy for nvcuda.dll.
 *
 * Loads universal macOS libcuda.dylib (x86_64 slice) via dlopen() and forwards
 * all CUDA Driver API calls straight into nv-vm's unmodified NVIDIA libcuda.so.1
 * + libnvidia-ptxjitcompiler.so over the shared-memory bridge (automatically
 * leveraging libcuda.dylib's NV_CUDA_OP_BATCH_ASYNC and zero-IPC sem_pool!).
 */

#include "nvcuda_unix.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t NTSTATUS;
typedef NTSTATUS (*unixlib_entry_t)(void *args);

#define STATUS_SUCCESS ((NTSTATUS)0x00000000U)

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
typedef struct { uint8_t bytes[16]; } CUuuid;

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

#define CU_SUCCESS                   0
#define CU_ERROR_INVALID_VALUE       1
#define CU_ERROR_NOT_INITIALIZED     3
#define CU_ERROR_NO_DEVICE           100
#define CU_ERROR_INVALID_CONTEXT     201
#define CU_ERROR_NOT_SUPPORTED       801

#define CU_LAUNCH_PARAM_END             ((void *)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER  ((void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE     ((void *)0x02)

typedef struct CudaVtable {
    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDriverGetVersion)(int *);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetUuid_v2)(CUuuid *, CUdevice);
    CUresult (*cuDeviceTotalMem_v2)(size_t *, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDeviceComputeCapability)(int *, int *, CUdevice);
    CUresult (*cuDeviceGetPCIBusId)(char *, int, CUdevice);
    CUresult (*cuDeviceGetByPCIBusId)(CUdevice *, const char *);
    CUresult (*cuDeviceCanAccessPeer)(int *, CUdevice, CUdevice);
    CUresult (*cuDevicePrimaryCtxReset_v2)(CUdevice);
    CUresult (*cuDevicePrimaryCtxSetFlags_v2)(CUdevice, unsigned int);
    CUresult (*cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy_v2)(CUcontext);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxPopCurrent_v2)(CUcontext *);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuCtxGetLimit)(size_t *, int);
    CUresult (*cuCtxSetLimit)(int, size_t);
    CUresult (*cuCtxGetCacheConfig)(int *);
    CUresult (*cuCtxSetCacheConfig)(int);
    CUresult (*cuCtxGetFlags)(unsigned int *);
    CUresult (*cuCtxGetSharedMemConfig)(int *);
    CUresult (*cuCtxSetSharedMemConfig)(int);
    CUresult (*cuMemAlloc_v2)(CUdeviceptr *, size_t);
    CUresult (*cuMemAllocPitch_v2)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
    CUresult (*cuMemFree_v2)(CUdeviceptr);
    CUresult (*cuMemGetInfo_v2)(size_t *, size_t *);
    CUresult (*cuMemGetAddressRange_v2)(CUdeviceptr *, size_t *, CUdeviceptr);
    CUresult (*cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int);
    CUresult (*cuMemPrefetchAsync)(CUdeviceptr, size_t, CUdevice, CUstream);
    CUresult (*cuMemPrefetchAsync_v2)(CUdeviceptr, size_t, CUmemLocation, unsigned int, CUstream);
    CUresult (*cuMemAdvise)(CUdeviceptr, size_t, int, CUdevice);
    CUresult (*cuMemAdvise_v2)(CUdeviceptr, size_t, int, CUmemLocation);
    CUresult (*cuPointerGetAttribute)(void *, int, CUdeviceptr);
    CUresult (*cuMemHostAlloc)(void **, size_t, unsigned int);
    CUresult (*cuMemFreeHost)(void *);
    CUresult (*cuMemHostGetDevicePointer_v2)(CUdeviceptr *, void *, unsigned int);
    CUresult (*cuMemHostGetFlags)(unsigned int *, void *);
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoHAsync_v2)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpyDtoD_v2)(CUdeviceptr, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpy2D_v2)(const CUDA_MEMCPY2D *);
    CUresult (*cuMemcpy2DUnaligned_v2)(const CUDA_MEMCPY2D *);
    CUresult (*cuMemcpy2DAsync_v2)(const CUDA_MEMCPY2D *, CUstream);
    CUresult (*cuMemcpy3D_v2)(const CUDA_MEMCPY3D *);
    CUresult (*cuMemcpy3DAsync_v2)(const CUDA_MEMCPY3D *, CUstream);
    CUresult (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuMemsetD16_v2)(CUdeviceptr, unsigned short, size_t);
    CUresult (*cuMemsetD16Async)(CUdeviceptr, unsigned short, size_t, CUstream);
    CUresult (*cuMemsetD32_v2)(CUdeviceptr, unsigned int, size_t);
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);
    CUresult (*cuArrayCreate_v2)(CUarray *, const CUDA_ARRAY_DESCRIPTOR *);
    CUresult (*cuArrayGetDescriptor_v2)(CUDA_ARRAY_DESCRIPTOR *, CUarray);
    CUresult (*cuArray3DCreate_v2)(CUarray *, const CUDA_ARRAY3D_DESCRIPTOR *);
    CUresult (*cuArray3DGetDescriptor_v2)(CUDA_ARRAY3D_DESCRIPTOR *, CUarray);
    CUresult (*cuArrayDestroy)(CUarray);
    CUresult (*cuMipmappedArrayCreate)(CUmipmappedArray *, const CUDA_ARRAY3D_DESCRIPTOR *, unsigned int);
    CUresult (*cuMipmappedArrayGetLevel)(CUarray *, CUmipmappedArray, unsigned int);
    CUresult (*cuMipmappedArrayDestroy)(CUmipmappedArray);
    CUresult (*cuTexObjectCreate)(CUtexObject *, const CUDA_RESOURCE_DESC *, const CUDA_TEXTURE_DESC *, const CUDA_RESOURCE_VIEW_DESC *);
    CUresult (*cuTexObjectDestroy)(CUtexObject);
    CUresult (*cuTexObjectGetResourceDesc)(CUDA_RESOURCE_DESC *, CUtexObject);
    CUresult (*cuTexObjectGetTextureDesc)(CUDA_TEXTURE_DESC *, CUtexObject);
    CUresult (*cuTexObjectGetResourceViewDesc)(CUDA_RESOURCE_VIEW_DESC *, CUtexObject);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuModuleGetGlobal_v2)(CUdeviceptr *, size_t *, CUmodule, const char *);
    CUresult (*cuLinkCreate_v2)(unsigned int, int *, void **, CUlinkState *);
    CUresult (*cuLinkAddData_v2)(CUlinkState, int, void *, size_t, const char *, unsigned int, int *, void **);
    CUresult (*cuLinkComplete)(CUlinkState, void **, size_t *);
    CUresult (*cuLinkDestroy)(CUlinkState);
    CUresult (*cuFuncGetAttribute)(int *, int, CUfunction);
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int);
    CUresult (*cuFuncSetCacheConfig)(CUfunction, int);
    CUresult (*cuFuncSetSharedMemConfig)(CUfunction, int);
    CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags)(int *, CUfunction, int, size_t, unsigned int);
    CUresult (*cuOccupancyMaxPotentialBlockSizeWithFlags)(int *, int *, CUfunction, void *, size_t, int, unsigned int);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
    CUresult (*cuLaunchKernelEx)(const CUlaunchConfig *, CUfunction, void **, void **);
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamCreateWithPriority)(CUstream *, unsigned int, int);
    CUresult (*cuStreamGetPriority)(CUstream, int *);
    CUresult (*cuStreamGetFlags)(CUstream, unsigned int *);
    CUresult (*cuStreamDestroy_v2)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamQuery)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventDestroy_v2)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventQuery)(CUevent);
    CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);
    CUresult (*cuStreamBeginCapture_v2)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *);
    CUresult (*cuStreamIsCapturing)(CUstream, int *);
    CUresult (*cuGraphCreate)(CUgraph *, unsigned int);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphUpload)(CUgraphExec, CUstream);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
} CudaVtable;

static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static void           *g_dl  = NULL;
static CudaVtable      g_cu;
static bool            g_loaded = false;
static bool            g_inited = false;

static void *open_libcuda_locked(void) {
    if (g_dl) return g_dl;

    const char *env_path = getenv("NVGPU_LIBCUDA_PATH");
    if (env_path && env_path[0]) {
        g_dl = dlopen(env_path, RTLD_NOW | RTLD_LOCAL);
        if (g_dl) return g_dl;
    }

    Dl_info dli;
    if (dladdr((const void *)&open_libcuda_locked, &dli) && dli.dli_fname) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof(dir), "%s", dli.dli_fname);
        char *slash = strrchr(dir, '/');
        if (slash) {
            *slash = '\0';
            static const char *const k_rel[] = {
                "../../lib/libcuda.dylib",
                "../../../nvidia-linux-icd/build/libcuda.dylib",
                "../../nvidia-linux-icd/build/libcuda.dylib",
            };
            for (size_t i = 0; i < sizeof(k_rel) / sizeof(k_rel[0]); i++) {
                char cand[PATH_MAX];
                snprintf(cand, sizeof(cand), "%s/%s", dir, k_rel[i]);
                g_dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
                if (g_dl) return g_dl;
            }
        }
    }

    static const char *const k_abs[] = {
        "/Library/Application Support/NVGPU/lib/libcuda.dylib",
        "/usr/local/lib/libcuda.dylib",
        "libcuda.dylib",
    };
    for (size_t i = 0; i < sizeof(k_abs) / sizeof(k_abs[0]); i++) {
        g_dl = dlopen(k_abs[i], RTLD_NOW | RTLD_LOCAL);
        if (g_dl) return g_dl;
    }
    return NULL;
}

static bool load_vtable_locked(void) {
    if (g_loaded) return true;
    void *h = open_libcuda_locked();
    if (!h) return false;

    #define SYM(name, alt) do { \
        void *_p = dlsym(h, #name); \
        if (!_p && (alt)) _p = dlsym(h, (alt)); \
        g_cu.name = _p; \
    } while (0)

    SYM(cuInit, NULL);
    SYM(cuDriverGetVersion, NULL);
    SYM(cuDeviceGetCount, NULL);
    SYM(cuDeviceGet, NULL);
    SYM(cuDeviceGetName, NULL);
    SYM(cuDeviceGetUuid_v2, "cuDeviceGetUuid");
    SYM(cuDeviceTotalMem_v2, "cuDeviceTotalMem");
    SYM(cuDeviceGetAttribute, NULL);
    SYM(cuDeviceComputeCapability, NULL);
    SYM(cuDeviceGetPCIBusId, NULL);
    SYM(cuDeviceGetByPCIBusId, NULL);
    SYM(cuDeviceCanAccessPeer, NULL);
    SYM(cuDevicePrimaryCtxReset_v2, "cuDevicePrimaryCtxReset");
    SYM(cuDevicePrimaryCtxSetFlags_v2, "cuDevicePrimaryCtxSetFlags");
    SYM(cuCtxCreate_v2, "cuCtxCreate");
    SYM(cuCtxDestroy_v2, "cuCtxDestroy");
    SYM(cuCtxSetCurrent, NULL);
    SYM(cuCtxPopCurrent_v2, "cuCtxPopCurrent");
    SYM(cuCtxSynchronize, NULL);
    SYM(cuCtxGetLimit, NULL);
    SYM(cuCtxSetLimit, NULL);
    SYM(cuCtxGetCacheConfig, NULL);
    SYM(cuCtxSetCacheConfig, NULL);
    SYM(cuCtxGetFlags, NULL);
    SYM(cuCtxGetSharedMemConfig, NULL);
    SYM(cuCtxSetSharedMemConfig, NULL);
    SYM(cuMemAlloc_v2, "cuMemAlloc");
    SYM(cuMemAllocPitch_v2, "cuMemAllocPitch");
    SYM(cuMemFree_v2, "cuMemFree");
    SYM(cuMemGetInfo_v2, "cuMemGetInfo");
    SYM(cuMemGetAddressRange_v2, "cuMemGetAddressRange");
    SYM(cuMemAllocManaged, NULL);
    SYM(cuMemPrefetchAsync, NULL);
    SYM(cuMemPrefetchAsync_v2, NULL);
    SYM(cuMemAdvise, NULL);
    SYM(cuMemAdvise_v2, NULL);
    SYM(cuPointerGetAttribute, NULL);
    SYM(cuMemHostAlloc, NULL);
    SYM(cuMemFreeHost, NULL);
    SYM(cuMemHostGetDevicePointer_v2, "cuMemHostGetDevicePointer");
    SYM(cuMemHostGetFlags, NULL);
    SYM(cuMemcpyHtoD_v2, "cuMemcpyHtoD");
    SYM(cuMemcpyHtoDAsync_v2, "cuMemcpyHtoDAsync");
    SYM(cuMemcpyDtoH_v2, "cuMemcpyDtoH");
    SYM(cuMemcpyDtoHAsync_v2, "cuMemcpyDtoHAsync");
    SYM(cuMemcpyDtoD_v2, "cuMemcpyDtoD");
    SYM(cuMemcpyDtoDAsync_v2, "cuMemcpyDtoDAsync");
    SYM(cuMemcpy2D_v2, "cuMemcpy2D");
    SYM(cuMemcpy2DUnaligned_v2, "cuMemcpy2DUnaligned");
    SYM(cuMemcpy2DAsync_v2, "cuMemcpy2DAsync");
    SYM(cuMemcpy3D_v2, "cuMemcpy3D");
    SYM(cuMemcpy3DAsync_v2, "cuMemcpy3DAsync");
    SYM(cuMemsetD8_v2, "cuMemsetD8");
    SYM(cuMemsetD8Async, NULL);
    SYM(cuMemsetD16_v2, "cuMemsetD16");
    SYM(cuMemsetD16Async, NULL);
    SYM(cuMemsetD32_v2, "cuMemsetD32");
    SYM(cuMemsetD32Async, NULL);
    SYM(cuArrayCreate_v2, "cuArrayCreate");
    SYM(cuArrayGetDescriptor_v2, "cuArrayGetDescriptor");
    SYM(cuArray3DCreate_v2, "cuArray3DCreate");
    SYM(cuArray3DGetDescriptor_v2, "cuArray3DGetDescriptor");
    SYM(cuArrayDestroy, NULL);
    SYM(cuMipmappedArrayCreate, NULL);
    SYM(cuMipmappedArrayGetLevel, NULL);
    SYM(cuMipmappedArrayDestroy, NULL);
    SYM(cuTexObjectCreate, NULL);
    SYM(cuTexObjectDestroy, NULL);
    SYM(cuTexObjectGetResourceDesc, NULL);
    SYM(cuTexObjectGetTextureDesc, NULL);
    SYM(cuTexObjectGetResourceViewDesc, NULL);
    SYM(cuModuleLoadData, NULL);
    SYM(cuModuleUnload, NULL);
    SYM(cuModuleGetFunction, NULL);
    SYM(cuModuleGetGlobal_v2, "cuModuleGetGlobal");
    SYM(cuLinkCreate_v2, "cuLinkCreate");
    SYM(cuLinkAddData_v2, "cuLinkAddData");
    SYM(cuLinkComplete, NULL);
    SYM(cuLinkDestroy, NULL);
    SYM(cuFuncGetAttribute, NULL);
    SYM(cuFuncSetAttribute, NULL);
    SYM(cuFuncSetCacheConfig, NULL);
    SYM(cuFuncSetSharedMemConfig, NULL);
    SYM(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
        "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    SYM(cuOccupancyMaxPotentialBlockSizeWithFlags, NULL);
    SYM(cuLaunchKernel, NULL);
    SYM(cuLaunchKernelEx, NULL);
    SYM(cuStreamCreate, NULL);
    SYM(cuStreamCreateWithPriority, NULL);
    SYM(cuStreamGetPriority, NULL);
    SYM(cuStreamGetFlags, NULL);
    SYM(cuStreamDestroy_v2, "cuStreamDestroy");
    SYM(cuStreamSynchronize, NULL);
    SYM(cuStreamQuery, NULL);
    SYM(cuStreamWaitEvent, NULL);
    SYM(cuEventCreate, NULL);
    SYM(cuEventDestroy_v2, "cuEventDestroy");
    SYM(cuEventRecord, NULL);
    SYM(cuEventSynchronize, NULL);
    SYM(cuEventQuery, NULL);
    SYM(cuEventElapsedTime, NULL);
    SYM(cuStreamBeginCapture_v2, "cuStreamBeginCapture");
    SYM(cuStreamEndCapture, NULL);
    SYM(cuStreamIsCapturing, NULL);
    SYM(cuGraphCreate, NULL);
    SYM(cuGraphDestroy, NULL);
    SYM(cuGraphInstantiateWithFlags, NULL);
    SYM(cuGraphLaunch, NULL);
    SYM(cuGraphUpload, NULL);
    SYM(cuGraphExecDestroy, NULL);
    #undef SYM

    g_loaded = (g_cu.cuInit && g_cu.cuCtxCreate_v2 && g_cu.cuLaunchKernel &&
                g_cu.cuMemAlloc_v2 && g_cu.cuModuleLoadData);
    return g_loaded;
}

static NTSTATUS op_init(void *arg) {
    nvgpu_cuda_init_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!load_vtable_locked()) {
        a->cu_result = CU_ERROR_NO_DEVICE;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    CUresult r = g_cu.cuInit(0);
    if (r != CU_SUCCESS) {
        a->cu_result = r;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }

    int count = 0;
    if (g_cu.cuDeviceGetCount && (r = g_cu.cuDeviceGetCount(&count)) == CU_SUCCESS && count <= 0) {
        a->cu_result = CU_ERROR_NO_DEVICE;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }

    CUdevice dev = 0;
    if (g_cu.cuDeviceGet) g_cu.cuDeviceGet(&dev, 0);

    int drv = 13020, maj = 12, min = 0, val = 0;
    size_t total = 0;
    if (g_cu.cuDriverGetVersion) g_cu.cuDriverGetVersion(&drv);
    if (g_cu.cuDeviceGetName) g_cu.cuDeviceGetName(a->device_name, sizeof(a->device_name), dev);
    if (g_cu.cuDeviceTotalMem_v2) g_cu.cuDeviceTotalMem_v2(&total, dev);
    if (g_cu.cuDeviceComputeCapability) g_cu.cuDeviceComputeCapability(&maj, &min, dev);
    if (g_cu.cuDeviceGetUuid_v2) {
        CUuuid u = {0};
        if (g_cu.cuDeviceGetUuid_v2(&u, dev) == CU_SUCCESS) memcpy(a->uuid, u.bytes, 16);
    }

    a->driver_version = (uint32_t)drv;
    a->cc_major = (uint32_t)maj;
    a->cc_minor = (uint32_t)min;
    a->total_vram = (uint64_t)total;
    a->free_vram = (uint64_t)total;
    a->warp_size = 32;
    a->mp_count = 48;
    a->max_warps_per_mp = 48;
    if (g_cu.cuDeviceGetAttribute) {
        if (g_cu.cuDeviceGetAttribute(&val, 10, dev) == CU_SUCCESS) a->warp_size = (uint32_t)val;
        if (g_cu.cuDeviceGetAttribute(&val, 16, dev) == CU_SUCCESS) a->mp_count = (uint32_t)val;
        if (g_cu.cuDeviceGetAttribute(&val, 39, dev) == CU_SUCCESS && a->warp_size)
            a->max_warps_per_mp = (uint32_t)(val / (int)a->warp_size);
        if (g_cu.cuDeviceGetAttribute(&val, 13, dev) == CU_SUCCESS) a->clock_khz = (uint32_t)val;
        if (g_cu.cuDeviceGetAttribute(&val, 36, dev) == CU_SUCCESS) a->mem_clock_khz = (uint32_t)val;
        if (g_cu.cuDeviceGetAttribute(&val, 38, dev) == CU_SUCCESS) a->l2_cache_bytes = (uint32_t)val;
    }

    a->abi_ack = NVGPU_CUDA_ABI;
    a->cu_result = CU_SUCCESS;
    g_inited = true;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_shutdown(void *arg) {
    nvgpu_cuda_result_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    g_inited = false;
    a->cu_result = CU_SUCCESS;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_context(void *arg) {
    nvgpu_cuda_context_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited || !g_loaded) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    if (a->action == CUDA_CREATE) {
        CUcontext ctx = NULL;
        CUresult r = g_cu.cuCtxCreate_v2(&ctx, 0, 0);
        if (r == CU_SUCCESS) {
            if (g_cu.cuCtxPopCurrent_v2) {
                CUcontext dummy = NULL;
                g_cu.cuCtxPopCurrent_v2(&dummy);
            }
            a->id = (uint64_t)(uintptr_t)ctx;
        }
        a->cu_result = r;
    } else if (a->action == CUDA_SELECT) {
        a->cu_result = g_cu.cuCtxSetCurrent((CUcontext)(uintptr_t)a->id);
    } else if (a->action == CUDA_DESTROY) {
        a->cu_result = g_cu.cuCtxDestroy_v2((CUcontext)(uintptr_t)a->id);
    } else {
        a->cu_result = CU_ERROR_INVALID_VALUE;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_dev_attr(void *arg) {
    nvgpu_cuda_attr_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited || !g_cu.cuDeviceGetAttribute) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else {
        int val = 0;
        a->cu_result = g_cu.cuDeviceGetAttribute(&val, a->attrib, (CUdevice)a->handle);
        a->value = val;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_func_attr(void *arg) {
    nvgpu_cuda_attr_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited || !g_cu.cuFuncGetAttribute) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else {
        int val = 0;
        a->cu_result = g_cu.cuFuncGetAttribute(&val, a->attrib, (CUfunction)(uintptr_t)a->handle);
        a->value = val;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_mem_alloc(void *arg) {
    nvgpu_cuda_mem_alloc_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    CUdeviceptr dp = 0;
    a->cu_result = g_inited ? g_cu.cuMemAlloc_v2(&dp, (size_t)a->size) : CU_ERROR_NOT_INITIALIZED;
    if (a->cu_result == CU_SUCCESS) a->dev_ptr = dp;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_mem_alloc_pitch(void *arg) {
    nvgpu_cuda_mem_alloc_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else if (!g_cu.cuMemAllocPitch_v2) {
        a->cu_result = CU_ERROR_NOT_SUPPORTED;
    } else {
        CUdeviceptr dp = 0;
        size_t pitch = 0;
        a->cu_result = g_cu.cuMemAllocPitch_v2(&dp, &pitch, (size_t)a->size,
                                               (size_t)a->align, a->elem_bytes);
        if (a->cu_result == CU_SUCCESS) {
            a->dev_ptr = dp;
            a->pitch = (uint64_t)pitch;
        }
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_mem_free(void *arg) {
    nvgpu_cuda_mem_free_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuMemFree_v2(a->dev_ptr) : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_mem_get_info(void *arg) {
    nvgpu_cuda_mem_info_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    size_t fr = 0, tot = 0;
    a->cu_result = g_inited ? g_cu.cuMemGetInfo_v2(&fr, &tot) : CU_ERROR_NOT_INITIALIZED;
    if (a->cu_result == CU_SUCCESS) {
        a->free_bytes = fr;
        a->total_bytes = tot;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_managed(void *arg) {
    nvgpu_cuda_managed_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    switch (a->action) {
    case MANAGED_ALLOC: {
        CUdeviceptr dp = 0;
        a->cu_result = g_cu.cuMemAllocManaged
                           ? g_cu.cuMemAllocManaged(&dp, (size_t)a->size, a->flags)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->dev_ptr = dp;
        break;
    }
    case MANAGED_PREFETCH_V1:
        a->cu_result = g_cu.cuMemPrefetchAsync
                           ? g_cu.cuMemPrefetchAsync(a->dev_ptr, (size_t)a->size,
                                                     (CUdevice)a->loc_id,
                                                     (CUstream)(uintptr_t)a->stream_id)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case MANAGED_PREFETCH_V2: {
        CUmemLocation loc = { a->loc_type, a->loc_id };
        if (g_cu.cuMemPrefetchAsync_v2) {
            a->cu_result = g_cu.cuMemPrefetchAsync_v2(a->dev_ptr, (size_t)a->size, loc,
                                                      a->flags, (CUstream)(uintptr_t)a->stream_id);
        } else if (g_cu.cuMemPrefetchAsync) {
            CUdevice dst = (loc.type == 2) ? (CUdevice)-1 : (CUdevice)loc.id;
            a->cu_result = g_cu.cuMemPrefetchAsync(a->dev_ptr, (size_t)a->size, dst,
                                                   (CUstream)(uintptr_t)a->stream_id);
        } else {
            a->cu_result = CU_ERROR_NOT_SUPPORTED;
        }
        break;
    }
    case MANAGED_ADVISE_V1:
        a->cu_result = g_cu.cuMemAdvise
                           ? g_cu.cuMemAdvise(a->dev_ptr, (size_t)a->size, a->advice, (CUdevice)a->loc_id)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case MANAGED_ADVISE_V2: {
        CUmemLocation loc = { a->loc_type, a->loc_id };
        if (g_cu.cuMemAdvise_v2) {
            a->cu_result = g_cu.cuMemAdvise_v2(a->dev_ptr, (size_t)a->size, a->advice, loc);
        } else if (g_cu.cuMemAdvise) {
            CUdevice dev = (loc.type == 2) ? (CUdevice)-1 : (CUdevice)loc.id;
            a->cu_result = g_cu.cuMemAdvise(a->dev_ptr, (size_t)a->size, a->advice, dev);
        } else {
            a->cu_result = CU_ERROR_NOT_SUPPORTED;
        }
        break;
    }
    default:
        a->cu_result = CU_ERROR_INVALID_VALUE;
        break;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_ptr_attr(void *arg) {
    nvgpu_cuda_ptr_attr_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else if (!g_cu.cuPointerGetAttribute) {
        a->cu_result = CU_ERROR_NOT_SUPPORTED;
    } else {
        a->cu_result = g_cu.cuPointerGetAttribute((void *)(uintptr_t)a->out_ptr, a->attrib, a->ptr);
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_host(void *arg) {
    nvgpu_cuda_host_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    switch (a->action) {
    case HOST_ALLOC: {
        void *p = NULL;
        a->cu_result = g_cu.cuMemHostAlloc(&p, (size_t)a->size, a->flags);
        if (a->cu_result == CU_SUCCESS) a->host = (uint64_t)(uintptr_t)p;
        break;
    }
    case HOST_FREE:
        a->cu_result = g_cu.cuMemFreeHost((void *)(uintptr_t)a->host);
        break;
    case HOST_GET_PTR: {
        CUdeviceptr dp = 0;
        a->cu_result = g_cu.cuMemHostGetDevicePointer_v2(&dp, (void *)(uintptr_t)a->host, 0);
        if (a->cu_result == CU_SUCCESS) a->device = dp;
        break;
    }
    case HOST_GET_FLAGS: {
        unsigned int fl = 0;
        a->cu_result = g_cu.cuMemHostGetFlags(&fl, (void *)(uintptr_t)a->host);
        if (a->cu_result == CU_SUCCESS) a->flags = fl;
        break;
    }
    default:
        a->cu_result = CU_ERROR_INVALID_VALUE;
        break;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_h2d(void *arg) {
    nvgpu_cuda_memcpy_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->async)
        a->cu_result = g_cu.cuMemcpyHtoDAsync_v2(a->dst, (const void *)(uintptr_t)a->src,
                                                 (size_t)a->size, (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemcpyHtoD_v2(a->dst, (const void *)(uintptr_t)a->src, (size_t)a->size);
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_d2h(void *arg) {
    nvgpu_cuda_memcpy_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->async)
        a->cu_result = g_cu.cuMemcpyDtoHAsync_v2((void *)(uintptr_t)a->dst, a->src,
                                                 (size_t)a->size, (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemcpyDtoH_v2((void *)(uintptr_t)a->dst, a->src, (size_t)a->size);
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_d2d(void *arg) {
    nvgpu_cuda_memcpy_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->async || a->stream_id)
        a->cu_result = g_cu.cuMemcpyDtoDAsync_v2(a->dst, a->src, (size_t)a->size,
                                                 (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemcpyDtoD_v2(a->dst, a->src, (size_t)a->size);
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_2d(void *arg) {
    nvgpu_cuda_memcpy2d_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else if (!g_cu.cuMemcpy2D_v2) {
        a->cu_result = CU_ERROR_NOT_SUPPORTED;
    } else {
        CUDA_MEMCPY2D cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcXInBytes = (size_t)a->src_x_bytes;
        cp.srcY = (size_t)a->src_y;
        cp.srcMemoryType = a->src_mem_type;
        cp.srcHost = (const void *)(uintptr_t)a->src_host;
        cp.srcDevice = a->src_dev;
        cp.srcArray = (CUarray)(uintptr_t)a->src_array;
        cp.srcPitch = (size_t)a->src_pitch;
        cp.dstXInBytes = (size_t)a->dst_x_bytes;
        cp.dstY = (size_t)a->dst_y;
        cp.dstMemoryType = a->dst_mem_type;
        cp.dstHost = (void *)(uintptr_t)a->dst_host;
        cp.dstDevice = a->dst_dev;
        cp.dstArray = (CUarray)(uintptr_t)a->dst_array;
        cp.dstPitch = (size_t)a->dst_pitch;
        cp.WidthInBytes = (size_t)a->width_bytes;
        cp.Height = (size_t)a->height;
        if (a->is_async && g_cu.cuMemcpy2DAsync_v2) {
            a->cu_result = g_cu.cuMemcpy2DAsync_v2(&cp, (CUstream)(uintptr_t)a->stream_id);
        } else if (a->unaligned && g_cu.cuMemcpy2DUnaligned_v2) {
            a->cu_result = g_cu.cuMemcpy2DUnaligned_v2(&cp);
        } else {
            a->cu_result = g_cu.cuMemcpy2D_v2(&cp);
        }
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memcpy_3d(void *arg) {
    nvgpu_cuda_memcpy3d_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else if (!g_cu.cuMemcpy3D_v2) {
        a->cu_result = CU_ERROR_NOT_SUPPORTED;
    } else {
        CUDA_MEMCPY3D cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcXInBytes = (size_t)a->src_x_bytes;
        cp.srcY = (size_t)a->src_y;
        cp.srcZ = (size_t)a->src_z;
        cp.srcLOD = (size_t)a->src_lod;
        cp.srcMemoryType = a->src_mem_type;
        cp.srcHost = (const void *)(uintptr_t)a->src_host;
        cp.srcDevice = a->src_dev;
        cp.srcArray = (CUarray)(uintptr_t)a->src_array;
        cp.srcPitch = (size_t)a->src_pitch;
        cp.srcHeight = (size_t)a->src_height;
        cp.dstXInBytes = (size_t)a->dst_x_bytes;
        cp.dstY = (size_t)a->dst_y;
        cp.dstZ = (size_t)a->dst_z;
        cp.dstLOD = (size_t)a->dst_lod;
        cp.dstMemoryType = a->dst_mem_type;
        cp.dstHost = (void *)(uintptr_t)a->dst_host;
        cp.dstDevice = a->dst_dev;
        cp.dstArray = (CUarray)(uintptr_t)a->dst_array;
        cp.dstPitch = (size_t)a->dst_pitch;
        cp.dstHeight = (size_t)a->dst_height;
        cp.WidthInBytes = (size_t)a->width_bytes;
        cp.Height = (size_t)a->height;
        cp.Depth = (size_t)a->depth;
        if (a->is_async && g_cu.cuMemcpy3DAsync_v2) {
            a->cu_result = g_cu.cuMemcpy3DAsync_v2(&cp, (CUstream)(uintptr_t)a->stream_id);
        } else {
            a->cu_result = g_cu.cuMemcpy3D_v2(&cp);
        }
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memset_d8(void *arg) {
    nvgpu_cuda_memset_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->is_async || a->stream_id)
        a->cu_result = g_cu.cuMemsetD8Async(a->dst, (unsigned char)a->value, (size_t)a->count,
                                            (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemsetD8_v2(a->dst, (unsigned char)a->value, (size_t)a->count);
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memset_d16(void *arg) {
    nvgpu_cuda_memset_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if ((a->is_async || a->stream_id) && g_cu.cuMemsetD16Async)
        a->cu_result = g_cu.cuMemsetD16Async(a->dst, (unsigned short)a->value, (size_t)a->count,
                                             (CUstream)(uintptr_t)a->stream_id);
    else if (g_cu.cuMemsetD16_v2)
        a->cu_result = g_cu.cuMemsetD16_v2(a->dst, (unsigned short)a->value, (size_t)a->count);
    else
        a->cu_result = CU_ERROR_NOT_SUPPORTED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memset_d32(void *arg) {
    nvgpu_cuda_memset_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->is_async || a->stream_id)
        a->cu_result = g_cu.cuMemsetD32Async(a->dst, a->value, (size_t)a->count,
                                             (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemsetD32_v2(a->dst, a->value, (size_t)a->count);
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_array(void *arg) {
    nvgpu_cuda_array_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    switch (a->action) {
    case ARRAY_CREATE: {
        CUDA_ARRAY_DESCRIPTOR d = { (size_t)a->width, (size_t)a->height, a->format, a->num_channels };
        CUarray arr = NULL;
        a->cu_result = g_cu.cuArrayCreate_v2 ? g_cu.cuArrayCreate_v2(&arr, &d) : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->out_handle = (uint64_t)(uintptr_t)arr;
        break;
    }
    case ARRAY_GET_DESC: {
        CUDA_ARRAY_DESCRIPTOR d = {0};
        a->cu_result = g_cu.cuArrayGetDescriptor_v2
                           ? g_cu.cuArrayGetDescriptor_v2(&d, (CUarray)(uintptr_t)a->handle)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            a->width = d.Width;
            a->height = d.Height;
            a->format = d.Format;
            a->num_channels = d.NumChannels;
        }
        break;
    }
    case ARRAY3D_CREATE: {
        CUDA_ARRAY3D_DESCRIPTOR d = {
            (size_t)a->width, (size_t)a->height, (size_t)a->depth,
            a->format, a->num_channels, a->flags
        };
        CUarray arr = NULL;
        a->cu_result = g_cu.cuArray3DCreate_v2 ? g_cu.cuArray3DCreate_v2(&arr, &d) : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->out_handle = (uint64_t)(uintptr_t)arr;
        break;
    }
    case ARRAY3D_GET_DESC: {
        CUDA_ARRAY3D_DESCRIPTOR d = {0};
        a->cu_result = g_cu.cuArray3DGetDescriptor_v2
                           ? g_cu.cuArray3DGetDescriptor_v2(&d, (CUarray)(uintptr_t)a->handle)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            a->width = d.Width;
            a->height = d.Height;
            a->depth = d.Depth;
            a->format = d.Format;
            a->num_channels = d.NumChannels;
            a->flags = d.Flags;
        }
        break;
    }
    case ARRAY_DESTROY:
        a->cu_result = g_cu.cuArrayDestroy
                           ? g_cu.cuArrayDestroy((CUarray)(uintptr_t)a->handle)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case MIPMAP_CREATE: {
        CUDA_ARRAY3D_DESCRIPTOR d = {
            (size_t)a->width, (size_t)a->height, (size_t)a->depth,
            a->format, a->num_channels, a->flags
        };
        CUmipmappedArray mm = NULL;
        a->cu_result = g_cu.cuMipmappedArrayCreate
                           ? g_cu.cuMipmappedArrayCreate(&mm, &d, a->level_or_count)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->out_handle = (uint64_t)(uintptr_t)mm;
        break;
    }
    case MIPMAP_GET_LEVEL: {
        CUarray lvl = NULL;
        a->cu_result = g_cu.cuMipmappedArrayGetLevel
                           ? g_cu.cuMipmappedArrayGetLevel(&lvl, (CUmipmappedArray)(uintptr_t)a->handle,
                                                           a->level_or_count)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->out_handle = (uint64_t)(uintptr_t)lvl;
        break;
    }
    case MIPMAP_DESTROY:
        a->cu_result = g_cu.cuMipmappedArrayDestroy
                           ? g_cu.cuMipmappedArrayDestroy((CUmipmappedArray)(uintptr_t)a->handle)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    default:
        a->cu_result = CU_ERROR_INVALID_VALUE;
        break;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_tex_obj(void *arg) {
    nvgpu_cuda_tex_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    switch (a->action) {
    case TEX_CREATE: {
        if (!g_cu.cuTexObjectCreate) { a->cu_result = CU_ERROR_NOT_SUPPORTED; break; }
        CUDA_RESOURCE_DESC rd;
        CUDA_TEXTURE_DESC td;
        CUDA_RESOURCE_VIEW_DESC vd;
        memset(&rd, 0, sizeof(rd));
        memset(&td, 0, sizeof(td));
        memset(&vd, 0, sizeof(vd));
        rd.resType = a->res_type;
        rd.flags = a->res_flags;
        if (a->res_type == 0) rd.res.array.hArray = (CUarray)(uintptr_t)a->res_handle_or_devptr;
        else if (a->res_type == 1) rd.res.mipmap.hMipmappedArray = (CUmipmappedArray)(uintptr_t)a->res_handle_or_devptr;
        else if (a->res_type == 2) {
            rd.res.linear.devPtr = a->res_handle_or_devptr;
            rd.res.linear.format = a->res_format;
            rd.res.linear.numChannels = a->res_num_channels;
            rd.res.linear.sizeInBytes = (size_t)a->res_size_or_width;
        } else if (a->res_type == 3) {
            rd.res.pitch2D.devPtr = a->res_handle_or_devptr;
            rd.res.pitch2D.format = a->res_format;
            rd.res.pitch2D.numChannels = a->res_num_channels;
            rd.res.pitch2D.width = (size_t)a->res_size_or_width;
            rd.res.pitch2D.height = (size_t)a->res_height;
            rd.res.pitch2D.pitchInBytes = (size_t)a->res_pitch_bytes;
        }
        for (int i = 0; i < 3; i++) td.addressMode[i] = a->address_mode[i];
        td.filterMode = a->filter_mode;
        td.flags = a->tex_flags;
        td.maxAnisotropy = a->max_anisotropy;
        td.mipmapFilterMode = a->mipmap_filter_mode;
        td.mipmapLevelBias = a->mipmap_level_bias;
        td.minMipmapLevelClamp = a->min_mipmap_level_clamp;
        td.maxMipmapLevelClamp = a->max_mipmap_level_clamp;
        for (int i = 0; i < 4; i++) td.borderColor[i] = a->border_color[i];
        if (a->has_view) {
            vd.format = a->view_format;
            vd.width = (size_t)a->view_width;
            vd.height = (size_t)a->view_height;
            vd.depth = (size_t)a->view_depth;
            vd.firstMipmapLevel = a->first_mipmap_level;
            vd.lastMipmapLevel = a->last_mipmap_level;
            vd.firstLayer = a->first_layer;
            vd.lastLayer = a->last_layer;
        }
        CUtexObject tex = 0;
        a->cu_result = g_cu.cuTexObjectCreate(&tex, &rd, &td, a->has_view ? &vd : NULL);
        if (a->cu_result == CU_SUCCESS) a->tex_obj = tex;
        break;
    }
    case TEX_DESTROY:
        a->cu_result = g_cu.cuTexObjectDestroy
                           ? g_cu.cuTexObjectDestroy(a->tex_obj)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case TEX_GET_RES: {
        CUDA_RESOURCE_DESC rd;
        memset(&rd, 0, sizeof(rd));
        a->cu_result = g_cu.cuTexObjectGetResourceDesc
                           ? g_cu.cuTexObjectGetResourceDesc(&rd, a->tex_obj)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            a->res_type = rd.resType;
            a->res_flags = rd.flags;
            if (rd.resType == 0) a->res_handle_or_devptr = (uint64_t)(uintptr_t)rd.res.array.hArray;
            else if (rd.resType == 1) a->res_handle_or_devptr = (uint64_t)(uintptr_t)rd.res.mipmap.hMipmappedArray;
            else if (rd.resType == 2) {
                a->res_handle_or_devptr = rd.res.linear.devPtr;
                a->res_format = rd.res.linear.format;
                a->res_num_channels = rd.res.linear.numChannels;
                a->res_size_or_width = rd.res.linear.sizeInBytes;
            } else if (rd.resType == 3) {
                a->res_handle_or_devptr = rd.res.pitch2D.devPtr;
                a->res_format = rd.res.pitch2D.format;
                a->res_num_channels = rd.res.pitch2D.numChannels;
                a->res_size_or_width = rd.res.pitch2D.width;
                a->res_height = rd.res.pitch2D.height;
                a->res_pitch_bytes = rd.res.pitch2D.pitchInBytes;
            }
        }
        break;
    }
    case TEX_GET_TEX: {
        CUDA_TEXTURE_DESC td;
        memset(&td, 0, sizeof(td));
        a->cu_result = g_cu.cuTexObjectGetTextureDesc
                           ? g_cu.cuTexObjectGetTextureDesc(&td, a->tex_obj)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            for (int i = 0; i < 3; i++) a->address_mode[i] = td.addressMode[i];
            a->filter_mode = td.filterMode;
            a->tex_flags = td.flags;
            a->max_anisotropy = td.maxAnisotropy;
            a->mipmap_filter_mode = td.mipmapFilterMode;
            a->mipmap_level_bias = td.mipmapLevelBias;
            a->min_mipmap_level_clamp = td.minMipmapLevelClamp;
            a->max_mipmap_level_clamp = td.maxMipmapLevelClamp;
            for (int i = 0; i < 4; i++) a->border_color[i] = td.borderColor[i];
        }
        break;
    }
    case TEX_GET_VIEW: {
        CUDA_RESOURCE_VIEW_DESC vd;
        memset(&vd, 0, sizeof(vd));
        a->cu_result = g_cu.cuTexObjectGetResourceViewDesc
                           ? g_cu.cuTexObjectGetResourceViewDesc(&vd, a->tex_obj)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            a->view_format = vd.format;
            a->view_width = vd.width;
            a->view_height = vd.height;
            a->view_depth = vd.depth;
            a->first_mipmap_level = vd.firstMipmapLevel;
            a->last_mipmap_level = vd.lastMipmapLevel;
            a->first_layer = vd.firstLayer;
            a->last_layer = vd.lastLayer;
        }
        break;
    }
    default:
        a->cu_result = CU_ERROR_INVALID_VALUE;
        break;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_occupancy(void *arg) {
    nvgpu_cuda_occ_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else if (a->action == OCC_MAX_BLOCKS) {
        int nb = 0;
        a->cu_result = g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
                           ? g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                                 &nb, (CUfunction)(uintptr_t)a->func_id,
                                 a->block_size, (size_t)a->dynamic_smem, a->flags)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->out_block_size = nb;
    } else if (a->action == OCC_POTENTIAL_NULL) {
        int mg = 0, bs = 0;
        a->cu_result = g_cu.cuOccupancyMaxPotentialBlockSizeWithFlags
                           ? g_cu.cuOccupancyMaxPotentialBlockSizeWithFlags(
                                 &mg, &bs, (CUfunction)(uintptr_t)a->func_id,
                                 NULL, (size_t)a->dynamic_smem, a->block_size_limit, a->flags)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            a->out_min_grid = mg;
            a->out_block_size = bs;
        }
    } else {
        a->cu_result = CU_ERROR_INVALID_VALUE;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_graph(void *arg) {
    nvgpu_cuda_graph_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    switch (a->action) {
    case GRAPH_BEGIN_CAP:
        a->cu_result = g_cu.cuStreamBeginCapture_v2
                           ? g_cu.cuStreamBeginCapture_v2((CUstream)(uintptr_t)a->stream_id, a->mode_or_status)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case GRAPH_END_CAP: {
        CUgraph g = NULL;
        a->cu_result = g_cu.cuStreamEndCapture
                           ? g_cu.cuStreamEndCapture((CUstream)(uintptr_t)a->stream_id, &g)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->graph_id = (uint64_t)(uintptr_t)g;
        break;
    }
    case GRAPH_IS_CAP: {
        int st = 0;
        a->cu_result = g_cu.cuStreamIsCapturing
                           ? g_cu.cuStreamIsCapturing((CUstream)(uintptr_t)a->stream_id, &st)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->mode_or_status = st;
        break;
    }
    case GRAPH_CREATE: {
        CUgraph g = NULL;
        a->cu_result = g_cu.cuGraphCreate
                           ? g_cu.cuGraphCreate(&g, (unsigned int)a->flags)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->graph_id = (uint64_t)(uintptr_t)g;
        break;
    }
    case GRAPH_DESTROY:
        a->cu_result = g_cu.cuGraphDestroy
                           ? g_cu.cuGraphDestroy((CUgraph)(uintptr_t)a->graph_id)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case GRAPH_INSTANTIATE: {
        CUgraphExec ge = NULL;
        a->cu_result = g_cu.cuGraphInstantiateWithFlags
                           ? g_cu.cuGraphInstantiateWithFlags(&ge, (CUgraph)(uintptr_t)a->graph_id, a->flags)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->graph_exec_id = (uint64_t)(uintptr_t)ge;
        break;
    }
    case GRAPH_LAUNCH:
        a->cu_result = g_cu.cuGraphLaunch
                           ? g_cu.cuGraphLaunch((CUgraphExec)(uintptr_t)a->graph_exec_id,
                                                (CUstream)(uintptr_t)a->stream_id)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case GRAPH_UPLOAD:
        a->cu_result = g_cu.cuGraphUpload
                           ? g_cu.cuGraphUpload((CUgraphExec)(uintptr_t)a->graph_exec_id,
                                                (CUstream)(uintptr_t)a->stream_id)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case GRAPH_EXEC_DESTROY:
        a->cu_result = g_cu.cuGraphExecDestroy
                           ? g_cu.cuGraphExecDestroy((CUgraphExec)(uintptr_t)a->graph_exec_id)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    default:
        a->cu_result = CU_ERROR_INVALID_VALUE;
        break;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_module_load(void *arg) {
    nvgpu_cuda_module_load_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    CUmodule mod = NULL;
    a->cu_result = g_cu.cuModuleLoadData(&mod, (const void *)(uintptr_t)a->image_ptr);
    if (a->cu_result == CU_SUCCESS) a->mod_id = (uint64_t)(uintptr_t)mod;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_module_unload(void *arg) {
    nvgpu_cuda_module_unload_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuModuleUnload((CUmodule)(uintptr_t)a->mod_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_module_get_func(void *arg) {
    nvgpu_cuda_get_func_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    CUfunction fn = NULL;
    a->cu_result = g_cu.cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)a->mod_id, a->name);
    if (a->cu_result == CU_SUCCESS && fn) {
        a->func_id = (uint64_t)(uintptr_t)fn;
        if (g_cu.cuFuncGetAttribute) {
            int v = 0;
            if (g_cu.cuFuncGetAttribute(&v, 4, fn) == CU_SUCCESS) a->num_gprs = (uint32_t)v;
            if (g_cu.cuFuncGetAttribute(&v, 1, fn) == CU_SUCCESS) a->smem_size = (uint32_t)v;
            if (g_cu.cuFuncGetAttribute(&v, 2, fn) == CU_SUCCESS) a->const_size = (uint32_t)v;
            if (g_cu.cuFuncGetAttribute(&v, 3, fn) == CU_SUCCESS) a->slm_size = (uint32_t)v;
        }
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_launch_kernel(void *arg) {
    nvgpu_cuda_launch_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    if (a->pointer_array) {
        void **kp = (void **)(uintptr_t)a->params_ptr;
        a->cu_result = g_cu.cuLaunchKernel((CUfunction)(uintptr_t)a->func_id,
                                           a->grid_x, a->grid_y, a->grid_z,
                                           a->block_x, a->block_y, a->block_z,
                                           a->shared_mem_bytes,
                                           (CUstream)(uintptr_t)a->stream_id,
                                           kp, NULL);
    } else {
        size_t psz = a->params_size;
        void *extra[5] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, (void *)(uintptr_t)a->params_ptr,
            CU_LAUNCH_PARAM_BUFFER_SIZE, &psz,
            CU_LAUNCH_PARAM_END
        };
        a->cu_result = g_cu.cuLaunchKernel((CUfunction)(uintptr_t)a->func_id,
                                           a->grid_x, a->grid_y, a->grid_z,
                                           a->block_x, a->block_y, a->block_z,
                                           a->shared_mem_bytes,
                                           (CUstream)(uintptr_t)a->stream_id,
                                           NULL, psz ? extra : NULL);
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_launch_ex(void *arg) {
    nvgpu_cuda_launch_ex_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    CUlaunchConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.gridDimX = a->grid_x;
    cfg.gridDimY = a->grid_y;
    cfg.gridDimZ = a->grid_z;
    cfg.blockDimX = a->block_x;
    cfg.blockDimY = a->block_y;
    cfg.blockDimZ = a->block_z;
    cfg.sharedMemBytes = a->shared_mem_bytes;
    cfg.hStream = (CUstream)(uintptr_t)a->stream_id;
    cfg.attrs = (CUlaunchAttribute *)(uintptr_t)a->attrs_ptr;
    cfg.numAttrs = a->num_attrs;

    size_t psz = a->params_size;
    void *extra[5] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, (void *)(uintptr_t)a->params_ptr,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &psz,
        CU_LAUNCH_PARAM_END
    };
    void **kp = a->pointer_array ? (void **)(uintptr_t)a->params_ptr : NULL;
    void **ex = (!a->pointer_array && psz > 0) ? extra : NULL;

    if (g_cu.cuLaunchKernelEx) {
        a->cu_result = g_cu.cuLaunchKernelEx(&cfg, (CUfunction)(uintptr_t)a->func_id, kp, ex);
    } else {
        a->cu_result = g_cu.cuLaunchKernel((CUfunction)(uintptr_t)a->func_id,
                                           a->grid_x, a->grid_y, a->grid_z,
                                           a->block_x, a->block_y, a->block_z,
                                           a->shared_mem_bytes,
                                           (CUstream)(uintptr_t)a->stream_id, kp, ex);
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_create(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    CUstream s = NULL;
    a->cu_result = g_inited ? g_cu.cuStreamCreate(&s, a->flags) : CU_ERROR_NOT_INITIALIZED;
    if (a->cu_result == CU_SUCCESS) a->out_handle = (uint64_t)(uintptr_t)s;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_destroy(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuStreamDestroy_v2((CUstream)(uintptr_t)a->stream_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_sync(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuStreamSynchronize((CUstream)(uintptr_t)a->stream_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_wait_event(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuStreamWaitEvent((CUstream)(uintptr_t)a->stream_id,
                                                     (CUevent)(uintptr_t)a->event_id, a->flags)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_stream_query(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuStreamQuery((CUstream)(uintptr_t)a->stream_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_create(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    CUevent ev = NULL;
    a->cu_result = g_inited ? g_cu.cuEventCreate(&ev, a->flags) : CU_ERROR_NOT_INITIALIZED;
    if (a->cu_result == CU_SUCCESS) a->out_handle = (uint64_t)(uintptr_t)ev;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_destroy(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuEventDestroy_v2((CUevent)(uintptr_t)a->event_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_record(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuEventRecord((CUevent)(uintptr_t)a->event_id,
                                                 (CUstream)(uintptr_t)a->stream_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_sync(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuEventSynchronize((CUevent)(uintptr_t)a->event_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_query(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuEventQuery((CUevent)(uintptr_t)a->event_id)
                            : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_event_elapsed(void *arg) {
    nvgpu_cuda_stream_event_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    float ms = 0.0f;
    a->cu_result = g_inited ? g_cu.cuEventElapsedTime(&ms, (CUevent)(uintptr_t)a->event_id,
                                                      (CUevent)(uintptr_t)a->event2_id)
                            : CU_ERROR_NOT_INITIALIZED;
    if (a->cu_result == CU_SUCCESS) a->elapsed_ms = ms;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_ctx_sync(void *arg) {
    nvgpu_cuda_result_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    a->cu_result = g_inited ? g_cu.cuCtxSynchronize() : CU_ERROR_NOT_INITIALIZED;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_module_get_global(void *arg) {
    nvgpu_cuda_get_global_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
    } else if (!g_cu.cuModuleGetGlobal_v2) {
        a->cu_result = CU_ERROR_NOT_SUPPORTED;
    } else {
        CUdeviceptr dp = 0;
        size_t sz = 0;
        a->cu_result = g_cu.cuModuleGetGlobal_v2(&dp, &sz, (CUmodule)(uintptr_t)a->mod_id, a->name);
        if (a->cu_result == CU_SUCCESS) {
            a->dev_ptr = dp;
            a->bytes = (uint64_t)sz;
        }
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_link(void *arg) {
    nvgpu_cuda_link_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    switch (a->action) {
    case LINK_CREATE: {
        CUlinkState ls = NULL;
        a->cu_result = g_cu.cuLinkCreate_v2
                           ? g_cu.cuLinkCreate_v2(a->num_options, (int *)(uintptr_t)a->options_ptr,
                                                  (void **)(uintptr_t)a->option_vals_ptr, &ls)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->link_id = (uint64_t)(uintptr_t)ls;
        break;
    }
    case LINK_ADD_DATA:
        a->cu_result = g_cu.cuLinkAddData_v2
                           ? g_cu.cuLinkAddData_v2((CUlinkState)(uintptr_t)a->link_id, a->jit_type,
                                                   (void *)(uintptr_t)a->data_ptr, (size_t)a->data_size,
                                                   (const char *)(uintptr_t)a->name_ptr, a->num_options,
                                                   (int *)(uintptr_t)a->options_ptr,
                                                   (void **)(uintptr_t)a->option_vals_ptr)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case LINK_COMPLETE: {
        void *cubin = NULL;
        size_t sz = 0;
        a->cu_result = g_cu.cuLinkComplete
                           ? g_cu.cuLinkComplete((CUlinkState)(uintptr_t)a->link_id, &cubin, &sz)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            a->cubin_out = (uint64_t)(uintptr_t)cubin;
            a->size_out = (uint64_t)sz;
        }
        break;
    }
    case LINK_DESTROY:
        a->cu_result = g_cu.cuLinkDestroy
                           ? g_cu.cuLinkDestroy((CUlinkState)(uintptr_t)a->link_id)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    default:
        a->cu_result = CU_ERROR_INVALID_VALUE;
        break;
    }
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_misc(void *arg) {
    nvgpu_cuda_misc_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) {
        a->cu_result = CU_ERROR_NOT_INITIALIZED;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }
    switch (a->action) {
    case MISC_DEV_GET_PCI_BUS_ID:
        if (g_cu.cuDeviceGetPCIBusId) {
            a->cu_result = g_cu.cuDeviceGetPCIBusId(a->str, (int)sizeof(a->str), (CUdevice)a->handle);
        } else {
            snprintf(a->str, sizeof(a->str), "0000:01:00.0");
            a->cu_result = CU_SUCCESS;
        }
        break;
    case MISC_DEV_GET_BY_PCI_BUS_ID: {
        CUdevice d = 0;
        if (g_cu.cuDeviceGetByPCIBusId) {
            a->cu_result = g_cu.cuDeviceGetByPCIBusId(&d, a->str);
        } else {
            a->cu_result = CU_SUCCESS;
        }
        if (a->cu_result == CU_SUCCESS) a->out0 = (uint64_t)(int64_t)d;
        break;
    }
    case MISC_DEV_CAN_ACCESS_PEER: {
        int can = 0;
        if (g_cu.cuDeviceCanAccessPeer) {
            a->cu_result = g_cu.cuDeviceCanAccessPeer(&can, (CUdevice)a->handle, (CUdevice)a->arg0);
        } else {
            a->cu_result = CU_SUCCESS;
        }
        if (a->cu_result == CU_SUCCESS) a->out0 = (uint64_t)(int64_t)can;
        break;
    }
    case MISC_PRIMARY_CTX_RESET:
        a->cu_result = g_cu.cuDevicePrimaryCtxReset_v2
                           ? g_cu.cuDevicePrimaryCtxReset_v2((CUdevice)a->handle)
                           : CU_SUCCESS;
        break;
    case MISC_PRIMARY_CTX_SET_FLAGS:
        a->cu_result = g_cu.cuDevicePrimaryCtxSetFlags_v2
                           ? g_cu.cuDevicePrimaryCtxSetFlags_v2((CUdevice)a->handle, (unsigned int)a->arg0)
                           : CU_SUCCESS;
        break;
    case MISC_CTX_GET_LIMIT: {
        size_t val = 0;
        a->cu_result = g_cu.cuCtxGetLimit
                           ? g_cu.cuCtxGetLimit(&val, (int)a->arg0)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) a->out0 = (uint64_t)val;
        break;
    }
    case MISC_CTX_SET_LIMIT:
        a->cu_result = g_cu.cuCtxSetLimit
                           ? g_cu.cuCtxSetLimit((int)a->arg0, (size_t)a->arg1)
                           : CU_ERROR_NOT_SUPPORTED;
        break;
    case MISC_CTX_GET_CACHE_CFG: {
        int cfg = 0;
        a->cu_result = g_cu.cuCtxGetCacheConfig ? g_cu.cuCtxGetCacheConfig(&cfg) : CU_SUCCESS;
        if (a->cu_result == CU_SUCCESS) a->out0 = (uint64_t)(int64_t)cfg;
        break;
    }
    case MISC_CTX_SET_CACHE_CFG:
        a->cu_result = g_cu.cuCtxSetCacheConfig ? g_cu.cuCtxSetCacheConfig((int)a->arg0) : CU_SUCCESS;
        break;
    case MISC_CTX_GET_FLAGS: {
        unsigned int fl = 0;
        a->cu_result = g_cu.cuCtxGetFlags ? g_cu.cuCtxGetFlags(&fl) : CU_SUCCESS;
        if (a->cu_result == CU_SUCCESS) a->out0 = fl;
        break;
    }
    case MISC_CTX_GET_SMEM_CFG: {
        int cfg = 1;
        a->cu_result = g_cu.cuCtxGetSharedMemConfig ? g_cu.cuCtxGetSharedMemConfig(&cfg) : CU_SUCCESS;
        if (a->cu_result == CU_SUCCESS) a->out0 = (uint64_t)(int64_t)cfg;
        break;
    }
    case MISC_CTX_SET_SMEM_CFG:
        a->cu_result = g_cu.cuCtxSetSharedMemConfig ? g_cu.cuCtxSetSharedMemConfig((int)a->arg0) : CU_SUCCESS;
        break;
    case MISC_FUNC_SET_CACHE_CFG:
        a->cu_result = g_cu.cuFuncSetCacheConfig
                           ? g_cu.cuFuncSetCacheConfig((CUfunction)(uintptr_t)a->handle, (int)a->arg0)
                           : CU_SUCCESS;
        break;
    case MISC_FUNC_SET_ATTR:
        a->cu_result = g_cu.cuFuncSetAttribute
                           ? g_cu.cuFuncSetAttribute((CUfunction)(uintptr_t)a->handle, (int)a->arg0, (int)a->arg1)
                           : CU_SUCCESS;
        break;
    case MISC_FUNC_SET_SMEM_CFG:
        a->cu_result = g_cu.cuFuncSetSharedMemConfig
                           ? g_cu.cuFuncSetSharedMemConfig((CUfunction)(uintptr_t)a->handle, (int)a->arg0)
                           : CU_SUCCESS;
        break;
    case MISC_STREAM_CREATE_PRIO: {
        CUstream s = NULL;
        if (g_cu.cuStreamCreateWithPriority) {
            a->cu_result = g_cu.cuStreamCreateWithPriority(&s, (unsigned int)a->arg0, (int)a->arg1);
        } else {
            a->cu_result = g_cu.cuStreamCreate(&s, (unsigned int)a->arg0);
        }
        if (a->cu_result == CU_SUCCESS) a->out0 = (uint64_t)(uintptr_t)s;
        break;
    }
    case MISC_STREAM_GET_PRIO: {
        int prio = 0;
        a->cu_result = g_cu.cuStreamGetPriority
                           ? g_cu.cuStreamGetPriority((CUstream)(uintptr_t)a->handle, &prio)
                           : CU_SUCCESS;
        if (a->cu_result == CU_SUCCESS) a->out0 = (uint64_t)(int64_t)prio;
        break;
    }
    case MISC_STREAM_GET_FLAGS: {
        unsigned int fl = 0;
        a->cu_result = g_cu.cuStreamGetFlags
                           ? g_cu.cuStreamGetFlags((CUstream)(uintptr_t)a->handle, &fl)
                           : CU_SUCCESS;
        if (a->cu_result == CU_SUCCESS) a->out0 = fl;
        break;
    }
    case MISC_MEM_GET_ADDR_RANGE: {
        CUdeviceptr base = 0;
        size_t sz = 0;
        a->cu_result = g_cu.cuMemGetAddressRange_v2
                           ? g_cu.cuMemGetAddressRange_v2(&base, &sz, (CUdeviceptr)a->arg0)
                           : CU_ERROR_NOT_SUPPORTED;
        if (a->cu_result == CU_SUCCESS) {
            a->out0 = base;
            a->out1 = (uint64_t)sz;
        }
        break;
    }
    default:
        a->cu_result = CU_ERROR_INVALID_VALUE;
        break;
    }
    pthread_mutex_unlock(&g_mtx);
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
    [NVGPU_CUDA_OP_CONTEXT]           = op_context,
    [NVGPU_CUDA_OP_HOST]              = op_host,
    [NVGPU_CUDA_OP_STREAM_QUERY]      = op_stream_query,
    [NVGPU_CUDA_OP_EVENT_QUERY]       = op_event_query,
    [NVGPU_CUDA_OP_DEV_ATTR]          = op_dev_attr,
    [NVGPU_CUDA_OP_FUNC_ATTR]         = op_func_attr,
    [NVGPU_CUDA_OP_MANAGED]           = op_managed,
    [NVGPU_CUDA_OP_MEM_ALLOC_PITCH]   = op_mem_alloc_pitch,
    [NVGPU_CUDA_OP_MEMSET_D16]        = op_memset_d16,
    [NVGPU_CUDA_OP_MEMCPY_2D]         = op_memcpy_2d,
    [NVGPU_CUDA_OP_MEMCPY_3D]         = op_memcpy_3d,
    [NVGPU_CUDA_OP_ARRAY]             = op_array,
    [NVGPU_CUDA_OP_TEX_OBJ]           = op_tex_obj,
    [NVGPU_CUDA_OP_OCCUPANCY]         = op_occupancy,
    [NVGPU_CUDA_OP_GRAPH]             = op_graph,
    [NVGPU_CUDA_OP_PTR_ATTR]          = op_ptr_attr,
    [NVGPU_CUDA_OP_LAUNCH_EX]         = op_launch_ex,
    [NVGPU_CUDA_OP_MODULE_GET_GLOBAL] = op_module_get_global,
    [NVGPU_CUDA_OP_LINK]              = op_link,
    [NVGPU_CUDA_OP_MISC]              = op_misc,
};
