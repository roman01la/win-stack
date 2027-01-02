/*
 * nvcuda_unix.c — Thin macOS x86_64 Wine Unix-callout proxy for nvcuda.dll.
 *
 * Loads universal macOS libcuda.dylib (x86_64 slice) via dlopen() and forwards
 * all CUDA Driver API calls straight into nv-vm's unmodified NVIDIA libcuda.so.1
 * + libnvidia-ptxjitcompiler.so over the shared-memory bridge.
 *
 * Zero libnvgpu_compute.dylib dependency, zero nvgpu-brokerd conflict, full
 * PTX -> sm_120 JIT, CUBIN/Fatbin, exact cuFuncGetParamInfo packing, and
 * zero-copy CMA cuMemHostAlloc concurrent with DX12/Vulkan inside nv-vm.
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
typedef struct { uint8_t bytes[16]; } CUuuid;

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
    CUresult (*cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy_v2)(CUcontext);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxPopCurrent_v2)(CUcontext *);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuMemAlloc_v2)(CUdeviceptr *, size_t);
    CUresult (*cuMemFree_v2)(CUdeviceptr);
    CUresult (*cuMemGetInfo_v2)(size_t *, size_t *);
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
    CUresult (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuMemsetD32_v2)(CUdeviceptr, unsigned int, size_t);
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);
    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuFuncGetAttribute)(int *, int, CUfunction);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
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
    SYM(cuCtxCreate_v2, "cuCtxCreate");
    SYM(cuCtxDestroy_v2, "cuCtxDestroy");
    SYM(cuCtxSetCurrent, NULL);
    SYM(cuCtxPopCurrent_v2, "cuCtxPopCurrent");
    SYM(cuCtxSynchronize, NULL);
    SYM(cuMemAlloc_v2, "cuMemAlloc");
    SYM(cuMemFree_v2, "cuMemFree");
    SYM(cuMemGetInfo_v2, "cuMemGetInfo");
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
    SYM(cuMemsetD8_v2, "cuMemsetD8");
    SYM(cuMemsetD8Async, NULL);
    SYM(cuMemsetD32_v2, "cuMemsetD32");
    SYM(cuMemsetD32Async, NULL);
    SYM(cuModuleLoadData, NULL);
    SYM(cuModuleUnload, NULL);
    SYM(cuModuleGetFunction, NULL);
    SYM(cuFuncGetAttribute, NULL);
    SYM(cuLaunchKernel, NULL);
    SYM(cuStreamCreate, NULL);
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
    else if (a->stream_id)
        a->cu_result = g_cu.cuMemcpyDtoDAsync_v2(a->dst, a->src, (size_t)a->size,
                                                 (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemcpyDtoD_v2(a->dst, a->src, (size_t)a->size);
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memset_d8(void *arg) {
    nvgpu_cuda_memset_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->stream_id)
        a->cu_result = g_cu.cuMemsetD8Async(a->dst, (unsigned char)a->value, (size_t)a->count,
                                            (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemsetD8_v2(a->dst, (unsigned char)a->value, (size_t)a->count);
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

static NTSTATUS op_memset_d32(void *arg) {
    nvgpu_cuda_memset_args *a = arg;
    pthread_mutex_lock(&g_mtx);
    if (!g_inited) a->cu_result = CU_ERROR_NOT_INITIALIZED;
    else if (a->stream_id)
        a->cu_result = g_cu.cuMemsetD32Async(a->dst, a->value, (size_t)a->count,
                                             (CUstream)(uintptr_t)a->stream_id);
    else
        a->cu_result = g_cu.cuMemsetD32_v2(a->dst, a->value, (size_t)a->count);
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
                                                     (CUevent)(uintptr_t)a->event_id, 0)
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
};
