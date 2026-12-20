#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef void *CUcontext, *CUmodule, *CUfunction, *CUstream, *CUevent;

#define CHECK(expr) do { CUresult _r = (expr); if (_r != 0) { fprintf(stderr, "FAIL: %s -> CUresult=%d\n", #expr, _r); return 1; } } while (0)

static const uint8_t SM120_EXIT_SASS[16] = {
    0x4d, 0x79, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x80, 0x03, 0x00, 0xc2, 0x0f, 0x00
};

typedef struct __attribute__((packed)) {
    uint32_t magic, num_gprs, smem_size, slm_size;
    uint32_t num_barriers, params_offset, params_size, code_size;
    char name[64];
} RawSassHdr;

int main(void) {
    printf("=== Windows x64 nvcuda.dll -> nvgpu-brokerd CUDA RPC Test ===\n");
    HMODULE h = LoadLibraryA("nvcuda.dll");
    if (!h) { fprintf(stderr, "FAIL: LoadLibraryA(nvcuda.dll) err=%lu\n", GetLastError()); return 1; }
    #define LOAD(ret, n, args) ret (WINAPI *n) args = (void *)GetProcAddress(h, #n); if (!n) { fprintf(stderr, "Missing %s\n", #n); return 1; }
    LOAD(CUresult, cuInit, (unsigned));
    LOAD(CUresult, cuDriverGetVersion, (int *));
    LOAD(CUresult, cuDeviceGetCount, (int *));
    LOAD(CUresult, cuDeviceGet, (CUdevice *, int));
    LOAD(CUresult, cuDeviceGetName, (char *, int, CUdevice));
    LOAD(CUresult, cuDeviceComputeCapability, (int *, int *, CUdevice));
    LOAD(CUresult, cuDeviceTotalMem_v2, (size_t *, CUdevice));
    LOAD(CUresult, cuDeviceGetAttribute, (int *, int, CUdevice));
    LOAD(CUresult, cuCtxCreate_v2, (CUcontext *, unsigned, CUdevice));
    LOAD(CUresult, cuCtxDestroy_v2, (CUcontext));
    LOAD(CUresult, cuCtxSynchronize, (void));
    LOAD(CUresult, cuMemAlloc_v2, (CUdeviceptr *, size_t));
    LOAD(CUresult, cuMemFree_v2, (CUdeviceptr));
    LOAD(CUresult, cuMemcpyHtoD_v2, (CUdeviceptr, const void *, size_t));
    LOAD(CUresult, cuMemcpyDtoH_v2, (void *, CUdeviceptr, size_t));
    LOAD(CUresult, cuMemcpyDtoD_v2, (CUdeviceptr, CUdeviceptr, size_t));
    LOAD(CUresult, cuMemsetD32_v2, (CUdeviceptr, unsigned, size_t));
    LOAD(CUresult, cuModuleLoadData, (CUmodule *, const void *));
    LOAD(CUresult, cuModuleUnload, (CUmodule));
    LOAD(CUresult, cuModuleGetFunction, (CUfunction *, CUmodule, const char *));
    LOAD(CUresult, cuLaunchKernel, (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **));
    LOAD(CUresult, cuStreamCreate, (CUstream *, unsigned));
    LOAD(CUresult, cuStreamDestroy_v2, (CUstream));
    LOAD(CUresult, cuStreamSynchronize, (CUstream));
    LOAD(CUresult, cuEventCreate, (CUevent *, unsigned));
    LOAD(CUresult, cuEventDestroy_v2, (CUevent));
    LOAD(CUresult, cuEventRecord, (CUevent, CUstream));
    LOAD(CUresult, cuEventSynchronize, (CUevent));
    LOAD(CUresult, cuEventElapsedTime, (float *, CUevent, CUevent));

    CHECK(cuInit(0));
    int drv = 0, cnt = 0, maj = 0, min = 0, sms = 0; size_t total = 0; char name[128] = {0}; CUdevice dev = 0;
    CHECK(cuDriverGetVersion(&drv)); CHECK(cuDeviceGetCount(&cnt)); CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuDeviceGetName(name, sizeof(name), dev)); CHECK(cuDeviceComputeCapability(&maj, &min, dev));
    CHECK(cuDeviceTotalMem_v2(&total, dev)); CHECK(cuDeviceGetAttribute(&sms, 16, dev));
    printf("CUDA driver=%d count=%d name='%s' sm=%d.%d sms=%d total=%.2f GB\n", drv, cnt, name, maj, min, sms, (double)total / (1024.0*1024.0*1024.0));

    CUcontext ctx = NULL; CHECK(cuCtxCreate_v2(&ctx, 0, dev));
    const size_t N = 1024;
    CUdeviceptr d_a = 0, d_b = 0;
    CHECK(cuMemAlloc_v2(&d_a, N * 4)); CHECK(cuMemAlloc_v2(&d_b, N * 4));
    uint32_t h_in[N], h_out[N];
    for (size_t i = 0; i < N; i++) h_in[i] = 0x50700000U ^ (uint32_t)(i * 2654435761U);
    CHECK(cuMemcpyHtoD_v2(d_a, h_in, N * 4));
    CHECK(cuMemcpyDtoD_v2(d_b, d_a, N * 4));
    CHECK(cuCtxSynchronize());
    memset(h_out, 0, sizeof(h_out));
    CHECK(cuMemcpyDtoH_v2(h_out, d_b, N * 4));
    if (memcmp(h_in, h_out, sizeof(h_in)) != 0) { fprintf(stderr, "FAIL: H2D/D2D/D2H mismatch!\n"); return 1; }
    CHECK(cuMemsetD32_v2(d_b, 0xCAFEBABEU, N));
    CHECK(cuMemcpyDtoH_v2(h_out, d_b, N * 4));
    if (h_out[0] != 0xCAFEBABEU || h_out[N-1] != 0xCAFEBABEU) { fprintf(stderr, "FAIL: MemsetD32 mismatch!\n"); return 1; }
    printf("PASS: CE DMA H2D/D2D/D2H + MemsetD32 exact (%zu bytes)\n", N * 4);

    uint8_t img[sizeof(RawSassHdr) + sizeof(SM120_EXIT_SASS)];
    memset(img, 0, sizeof(img));
    RawSassHdr *rh = (RawSassHdr *)img;
    rh->magic = 0x3153564EU; rh->code_size = sizeof(SM120_EXIT_SASS);
    rh->num_gprs = 19; rh->num_barriers = 1; snprintf(rh->name, sizeof(rh->name), "sm120_nop_exit");
    memcpy(img + sizeof(RawSassHdr), SM120_EXIT_SASS, sizeof(SM120_EXIT_SASS));

    CUmodule mod = NULL; CUfunction fn = NULL; CUstream strm = NULL; CUevent ev0 = NULL, ev1 = NULL;
    CHECK(cuModuleLoadData(&mod, img));
    CHECK(cuModuleGetFunction(&fn, mod, "sm120_nop_exit"));
    CHECK(cuStreamCreate(&strm, 0)); CHECK(cuEventCreate(&ev0, 0)); CHECK(cuEventCreate(&ev1, 0));
    CHECK(cuEventRecord(ev0, strm));
    CHECK(cuLaunchKernel(fn, 48, 1, 1, 32, 1, 1, 0, strm, NULL, NULL));
    CHECK(cuEventRecord(ev1, strm));
    CHECK(cuStreamSynchronize(strm)); CHECK(cuEventSynchronize(ev1));
    float ms = 0.0f; CHECK(cuEventElapsedTime(&ms, ev0, ev1));
    printf("PASS: sm_120 QMD v5.00 kernel (48x32) via nvcuda.dll! elapsed=%.3f ms\n", ms);

    cuEventDestroy_v2(ev0); cuEventDestroy_v2(ev1); cuStreamDestroy_v2(strm);
    cuModuleUnload(mod); cuMemFree_v2(d_a); cuMemFree_v2(d_b); cuCtxDestroy_v2(ctx);
    printf("CUDA_RTX5070_PASS=YES\n");
    return 0;
}
