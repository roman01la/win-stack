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
typedef void *CUarray, *CUmipmappedArray, *CUgraph, *CUgraphExec;
typedef uint64_t CUtexObject;
typedef size_t (WINAPI *CUoccupancyB2DSize)(int blockSize);

typedef struct { size_t Width, Height; int Format; unsigned int NumChannels; } CUDA_ARRAY_DESCRIPTOR;
typedef struct {
    size_t srcXInBytes, srcY; int srcMemoryType; const void *srcHost;
    CUdeviceptr srcDevice; CUarray srcArray; size_t srcPitch;
    size_t dstXInBytes, dstY; int dstMemoryType; void *dstHost;
    CUdeviceptr dstDevice; CUarray dstArray; size_t dstPitch;
    size_t WidthInBytes, Height;
} CUDA_MEMCPY2D;
typedef struct {
    int resType;
    union {
        struct { CUarray hArray; } array;
        struct { int reserved[32]; } reserved;
    } res;
    unsigned int flags;
} CUDA_RESOURCE_DESC;
typedef struct {
    int addressMode[3]; int filterMode; unsigned int flags; unsigned int maxAnisotropy;
    int mipmapFilterMode; float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
    float borderColor[4]; int reserved[12];
} CUDA_TEXTURE_DESC;

#define CHECK(expr) do { CUresult _r = (expr); if (_r != 0) { fprintf(stderr, "FAIL: %s -> CUresult=%d\n", #expr, _r); return 1; } } while (0)

/* Real PTX kernels JIT-compiled to sm_120 SASS inside nv-vm by NVIDIA libnvidia-ptxjitcompiler. */
static const char PTX_MIXED_ARGS[] =
    ".version 8.5\n"
    ".target sm_90\n"
    ".address_size 64\n"
    ".visible .entry mixed_args(\n"
    "    .param .u32 p_base,\n"
    "    .param .u32 p_step,\n"
    "    .param .u64 p_out\n"
    ")\n"
    "{\n"
    "    .reg .u32 %r<6>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    ld.param.u32 %r1, [p_base];\n"
    "    ld.param.u32 %r2, [p_step];\n"
    "    ld.param.u64 %rd1, [p_out];\n"
    "    mov.u32 %r3, %tid.x;\n"
    "    mad.lo.u32 %r4, %r3, %r2, %r1;\n"
    "    mul.wide.u32 %rd2, %r3, 4;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    st.global.u32 [%rd3], %r4;\n"
    "    ret;\n"
    "}\n"
    ".visible .entry sample_tex_1d2d(\n"
    "    .param .u64 p_tex,\n"
    "    .param .u64 p_out\n"
    ")\n"
    "{\n"
    "    .reg .u32 %r<3>;\n"
    "    .reg .u64 %rd<5>;\n"
    "    .reg .f32 %f<7>;\n"
    "    ld.param.u64 %rd1, [p_tex];\n"
    "    ld.param.u64 %rd2, [p_out];\n"
    "    mov.u32 %r1, %tid.x;\n"
    "    cvt.rn.f32.u32 %f1, %r1;\n"
    "    add.f32 %f1, %f1, 0f3F000000;\n"
    "    mov.f32 %f2, 0f3F000000;\n"
    "    tex.2d.v4.f32.f32 {%f3, %f4, %f5, %f6}, [%rd1, {%f1, %f2}];\n"
    "    mul.wide.u32 %rd3, %r1, 4;\n"
    "    add.u64 %rd4, %rd2, %rd3;\n"
    "    st.global.f32 [%rd4], %f3;\n"
    "    ret;\n"
    "}\n";

static int g_win_cb_calls = 0;
static size_t WINAPI win_b2d_cb(int blockSize) {
    g_win_cb_calls++;
    return (size_t)blockSize * 8U;
}

typedef struct {
    CUcontext ctx;
    CUresult (WINAPI *get)(CUcontext *);
    CUresult (WINAPI *push)(CUcontext);
    CUresult (WINAPI *pop)(CUcontext *);
} ThreadTest;

static DWORD WINAPI verify_thread(void *ptr) {
    ThreadTest *t = ptr;
    CUcontext c = t->ctx;
    if (t->get(&c) || c || t->push(t->ctx) || t->get(&c) || c != t->ctx) return 1;
    if (t->pop(&c) || c != t->ctx || t->get(&c) || c) return 1;
    return 0;
}

int main(void) {
    printf("=== Windows x64 nvcuda.dll -> libcuda.dylib -> nv-vm CUDA 13 Test ===\n");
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
    LOAD(CUresult, cuCtxPushCurrent_v2, (CUcontext));
    LOAD(CUresult, cuCtxPopCurrent_v2, (CUcontext *));
    LOAD(CUresult, cuCtxGetCurrent, (CUcontext *));
    LOAD(CUresult, cuDevicePrimaryCtxRetain, (CUcontext *, CUdevice));
    LOAD(CUresult, cuDevicePrimaryCtxRelease_v2, (CUdevice));
    LOAD(CUresult, cuCtxDestroy_v2, (CUcontext));
    LOAD(CUresult, cuCtxSynchronize, (void));
    LOAD(CUresult, cuMemHostAlloc, (void **, size_t, unsigned));
    LOAD(CUresult, cuMemFreeHost, (void *));
    LOAD(CUresult, cuMemHostGetDevicePointer_v2, (CUdeviceptr *, void *, unsigned));
    LOAD(CUresult, cuMemcpyHtoDAsync_v2, (CUdeviceptr, const void *, size_t, CUstream));
    LOAD(CUresult, cuMemcpyDtoHAsync_v2, (void *, CUdeviceptr, size_t, CUstream));
    LOAD(CUresult, cuStreamQuery, (CUstream));
    LOAD(CUresult, cuEventQuery, (CUevent));
    LOAD(CUresult, cuGetProcAddress_v2, (const char *, void **, int, uint64_t, int *));
    LOAD(CUresult, cuMemAlloc_v2, (CUdeviceptr *, size_t));
    LOAD(CUresult, cuMemAllocPitch_v2, (CUdeviceptr *, size_t *, size_t, size_t, unsigned));
    LOAD(CUresult, cuMemFree_v2, (CUdeviceptr));
    LOAD(CUresult, cuMemAllocManaged, (CUdeviceptr *, size_t, unsigned));
    LOAD(CUresult, cuMemAdvise, (CUdeviceptr, size_t, int, CUdevice));
    LOAD(CUresult, cuMemPrefetchAsync, (CUdeviceptr, size_t, CUdevice, CUstream));
    LOAD(CUresult, cuPointerGetAttribute, (void *, int, CUdeviceptr));
    LOAD(CUresult, cuMemcpyHtoD_v2, (CUdeviceptr, const void *, size_t));
    LOAD(CUresult, cuMemcpyDtoH_v2, (void *, CUdeviceptr, size_t));
    LOAD(CUresult, cuMemcpyDtoD_v2, (CUdeviceptr, CUdeviceptr, size_t));
    LOAD(CUresult, cuMemcpy2D_v2, (const CUDA_MEMCPY2D *));
    LOAD(CUresult, cuMemsetD8Async, (CUdeviceptr, unsigned char, size_t, CUstream));
    LOAD(CUresult, cuMemsetD32_v2, (CUdeviceptr, unsigned, size_t));
    LOAD(CUresult, cuArrayCreate_v2, (CUarray *, const CUDA_ARRAY_DESCRIPTOR *));
    LOAD(CUresult, cuArrayDestroy, (CUarray));
    LOAD(CUresult, cuTexObjectCreate, (CUtexObject *, const CUDA_RESOURCE_DESC *, const CUDA_TEXTURE_DESC *, const void *));
    LOAD(CUresult, cuTexObjectDestroy, (CUtexObject));
    LOAD(CUresult, cuModuleLoadData, (CUmodule *, const void *));
    LOAD(CUresult, cuModuleUnload, (CUmodule));
    LOAD(CUresult, cuModuleGetFunction, (CUfunction *, CUmodule, const char *));
    LOAD(CUresult, cuFuncGetAttribute, (int *, int, CUfunction));
    LOAD(CUresult, cuOccupancyMaxActiveBlocksPerMultiprocessor, (int *, CUfunction, int, size_t));
    LOAD(CUresult, cuOccupancyMaxPotentialBlockSize, (int *, int *, CUfunction, CUoccupancyB2DSize, size_t, int));
    LOAD(CUresult, cuLaunchKernel, (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **));
    LOAD(CUresult, cuStreamCreate, (CUstream *, unsigned));
    LOAD(CUresult, cuStreamDestroy_v2, (CUstream));
    LOAD(CUresult, cuStreamSynchronize, (CUstream));
    LOAD(CUresult, cuEventCreate, (CUevent *, unsigned));
    LOAD(CUresult, cuEventDestroy_v2, (CUevent));
    LOAD(CUresult, cuEventRecord, (CUevent, CUstream));
    LOAD(CUresult, cuEventSynchronize, (CUevent));
    LOAD(CUresult, cuEventElapsedTime, (float *, CUevent, CUevent));
    LOAD(CUresult, cuStreamBeginCapture_v2, (CUstream, int));
    LOAD(CUresult, cuStreamEndCapture, (CUstream, CUgraph *));
    LOAD(CUresult, cuGraphInstantiateWithFlags, (CUgraphExec *, CUgraph, unsigned long long));
    LOAD(CUresult, cuGraphLaunch, (CUgraphExec, CUstream));
    LOAD(CUresult, cuGraphExecDestroy, (CUgraphExec));
    LOAD(CUresult, cuGraphDestroy, (CUgraph));

    CHECK(cuInit(0));
    void *proc = NULL;
    int status = -1;
    CHECK(cuGetProcAddress_v2("cuMemAlloc", &proc, 13020, 0, &status));
    if (proc != (void *)cuMemAlloc_v2 || status != 0) return 1;
    if (cuGetProcAddress_v2("cuMemAlloc", &proc, 14000, 0, &status) != 801 ||
        proc || status != 2) return 1;
    if (cuGetProcAddress_v2("cuMemAlloc", &proc, 13020, 2, &status) != 801 ||
        proc || status != 2) return 1;

    int drv = 0, cnt = 0, maj = 0, min = 0, sms = 0, vmm = 0;
    size_t total = 0;
    char name[128] = {0};
    CUdevice dev = 0;
    CHECK(cuDriverGetVersion(&drv));
    CHECK(cuDeviceGetCount(&cnt));
    CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuDeviceGetName(name, sizeof(name), dev));
    CHECK(cuDeviceComputeCapability(&maj, &min, dev));
    CHECK(cuDeviceTotalMem_v2(&total, dev));
    CHECK(cuDeviceGetAttribute(&sms, 16, dev));
    CHECK(cuDeviceGetAttribute(&vmm, 102, dev));
    printf("CUDA driver=%d count=%d name='%s' sm=%d.%d sms=%d vmm=%d total=%.2f GB\n",
           drv, cnt, name, maj, min, sms, vmm, (double)total / (1024.0 * 1024.0 * 1024.0));
    if (drv < 13000 || maj < 12 || sms <= 0 || vmm != 1) return 1;

    CUcontext ctx = NULL;
    CHECK(cuCtxCreate_v2(&ctx, 0, dev));
    CUcontext primary, duplicate, current;
    CHECK(cuDevicePrimaryCtxRetain(&primary, dev));
    CHECK(cuDevicePrimaryCtxRetain(&duplicate, dev));
    CHECK(cuCtxGetCurrent(&current));
    if (!primary || primary != duplicate || primary == ctx || current != ctx) return 1;
    CHECK(cuDevicePrimaryCtxRelease_v2(dev));
    CHECK(cuCtxPushCurrent_v2(primary));
    CHECK(cuCtxGetCurrent(&current));
    if (current != primary) return 1;
    CHECK(cuCtxPopCurrent_v2(&current));
    if (current != primary) return 1;
    ThreadTest thread = {primary, cuCtxGetCurrent, cuCtxPushCurrent_v2, cuCtxPopCurrent_v2};
    HANDLE worker = CreateThread(NULL, 0, verify_thread, &thread, 0, NULL);
    DWORD result;
    if (!worker || WaitForSingleObject(worker, 5000) != WAIT_OBJECT_0 ||
        !GetExitCodeThread(worker, &result) || result) return 1;
    CloseHandle(worker);
    CHECK(cuCtxGetCurrent(&current));
    if (current != ctx) return 1;
    CHECK(cuDevicePrimaryCtxRelease_v2(dev));
    if (cuCtxPushCurrent_v2(primary) != 201) return 1;
    printf("PASS: primary lifetime and per-thread context stack\n");

    const size_t N = 1024;
    CUdeviceptr d_a = 0, d_b = 0;
    CHECK(cuMemAlloc_v2(&d_a, N * 4));
    CHECK(cuMemAlloc_v2(&d_b, N * 4));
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
    for (size_t i = 0; i < N; ++i) if (h_out[i] != 0xCAFEBABEU) { fprintf(stderr, "FAIL: MemsetD32 mismatch!\n"); return 1; }
    printf("PASS: VRAM H2D/D2D/D2H + MemsetD32 exact (%zu bytes)\n", N * 4);

    CUmodule mod = NULL;
    CUfunction fn = NULL, fn_tex = NULL;
    CUstream strm = NULL;
    CUevent ev0 = NULL, ev1 = NULL;
    CHECK(cuModuleLoadData(&mod, PTX_MIXED_ARGS));
    CHECK(cuModuleGetFunction(&fn, mod, "mixed_args"));
    CHECK(cuModuleGetFunction(&fn_tex, mod, "sample_tex_1d2d"));
    int nregs = 0, binver = 0;
    CHECK(cuFuncGetAttribute(&nregs, 4, fn));
    CHECK(cuFuncGetAttribute(&binver, 6, fn));
    printf("PASS: PTX -> sm_%d JIT compiled mixed_args (regs=%d)\n", binver, nregs);

    CHECK(cuStreamCreate(&strm, 0));
    CHECK(cuEventCreate(&ev0, 0));
    CHECK(cuEventCreate(&ev1, 0));

    void *pinned = NULL;
    CUdeviceptr mapped = 0;
    CHECK(cuMemHostAlloc(&pinned, 2 * sizeof(h_in), 2));
    CHECK(cuMemHostGetDevicePointer_v2(&mapped, pinned, 0));
    if (!mapped) return 1;
    memcpy(pinned, h_in, sizeof(h_in));
    void *back = (uint8_t *)pinned + sizeof(h_in);
    memset(back, 0, sizeof(h_in));
    CHECK(cuMemcpyHtoDAsync_v2(d_a, pinned, sizeof(h_in), strm));
    CHECK(cuMemcpyDtoHAsync_v2(back, d_a, sizeof(h_in), strm));
    CHECK(cuStreamSynchronize(strm));
    CHECK(cuStreamQuery(strm));
    if (memcmp(back, h_in, sizeof(h_in))) return 1;
    CHECK(cuMemsetD8Async(d_a + 1, 0x5a, sizeof(h_in) - 2, strm));
    CHECK(cuMemcpyDtoHAsync_v2(back, d_a, sizeof(h_in), strm));
    CHECK(cuStreamSynchronize(strm));
    memset((uint8_t *)h_in + 1, 0x5a, sizeof(h_in) - 2);
    if (memcmp(back, h_in, sizeof(h_in))) return 1;
    CHECK(cuMemFreeHost(pinned));
    printf("PASS: zero-copy CMA pinned host transfers and stream query\n");

    /* Launch 1: extra[] packed parameter buffer */
    CHECK(cuEventRecord(ev0, strm));
    struct { uint32_t base, step; CUdeviceptr dest; } params = {123, 7, d_b};
    size_t size = sizeof(params);
    void *extra[] = {(void *)1, &params, (void *)2, &size, NULL};
    CHECK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, strm, NULL, extra));
    CHECK(cuEventRecord(ev1, strm));
    CHECK(cuStreamSynchronize(strm));
    CHECK(cuEventSynchronize(ev1));
    CHECK(cuEventQuery(ev1));
    float ms = 0.0f;
    CHECK(cuEventElapsedTime(&ms, ev0, ev1));
    Sleep(20);
    CHECK(cuEventSynchronize(ev1));
    float later = 0.0f;
    CHECK(cuEventElapsedTime(&later, ev0, ev1));
    if (later != ms || !(ms > 0.0f)) { fprintf(stderr, "FAIL: invalid GPU elapsed time %g / %g\n", ms, later); return 1; }
    CHECK(cuMemcpyDtoH_v2(h_out, d_b, N * 4));
    for (size_t i = 0; i < N; ++i) {
        uint32_t expected = i < 32 ? params.base + params.step * (uint32_t)i : 0xCAFEBABEU;
        if (h_out[i] != expected) {
            fprintf(stderr, "FAIL: extra launch word %zu got %08x expected %08x\n", i, h_out[i], expected);
            return 1;
        }
    }
    printf("PASS: PTX JIT extra[] kernel launch & guard words, GPU time %.6f ms\n", ms);

    /* Launch 2: kernelParams** pointer array (packed via cuFuncGetParamInfo) */
    float bias = 1.5f;
    uint32_t bias_bits = 0, stride = 13;
    memcpy(&bias_bits, &bias, sizeof(bias));
    void *argv[] = {&bias, &stride, &d_b};
    CHECK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, strm, argv, NULL));
    CHECK(cuStreamSynchronize(strm));
    CHECK(cuMemcpyDtoH_v2(h_out, d_b, sizeof(h_out)));
    for (size_t i = 0; i < N; ++i) {
        uint32_t expected = i < 32 ? bias_bits + stride * (uint32_t)i : 0xCAFEBABEU;
        if (h_out[i] != expected) {
            fprintf(stderr, "FAIL: kernelParams word %zu got %08x expected %08x\n", i, h_out[i], expected);
            return 1;
        }
    }
    printf("PASS: PTX JIT mixed float/u32/u64* arguments via kernelParams**\n");

    /* Roadmap Sections 3 & 4: Managed Memory, Pitched 2D + TexObject, Occupancy, CUDA Graphs */
    CUdeviceptr d_um = 0;
    CHECK(cuMemAllocManaged(&d_um, 128, 1));
    unsigned int is_mgd = 0;
    CHECK(cuPointerGetAttribute(&is_mgd, 8, d_um));
    if (is_mgd != 1) return 1;
    CHECK(cuMemAdvise(d_um, 128, 3, dev));
    CHECK(cuMemPrefetchAsync(d_um, 128, dev, strm));
    CHECK(cuMemFree_v2(d_um));

    CUdeviceptr d_pitch = 0;
    size_t pitch = 0;
    CHECK(cuMemAllocPitch_v2(&d_pitch, &pitch, 32 * sizeof(float), 1, 4));
    float tex_in[32], tex_out[32] = {0};
    for (int i = 0; i < 32; i++) tex_in[i] = (float)i * 2.5f + 1.0f;
    CUDA_ARRAY_DESCRIPTOR ad = { 32, 1, 0x20 /* FLOAT */, 1 };
    CUarray arr = NULL;
    CHECK(cuArrayCreate_v2(&arr, &ad));
    CUDA_MEMCPY2D c2 = {0};
    c2.srcMemoryType = 1; c2.srcHost = tex_in; c2.srcPitch = sizeof(tex_in);
    c2.dstMemoryType = 3; c2.dstArray = arr;
    c2.WidthInBytes = sizeof(tex_in); c2.Height = 1;
    CHECK(cuMemcpy2D_v2(&c2));
    CUDA_RESOURCE_DESC rd = {0};
    rd.resType = 0; rd.res.array.hArray = arr;
    CUDA_TEXTURE_DESC td = {0};
    td.addressMode[0] = 1; td.addressMode[1] = 1; td.addressMode[2] = 1;
    CUtexObject tex = 0;
    CHECK(cuTexObjectCreate(&tex, &rd, &td, NULL));
    void *targs[] = { &tex, &d_pitch };
    CHECK(cuLaunchKernel(fn_tex, 1, 1, 1, 32, 1, 1, 0, strm, targs, NULL));
    CHECK(cuStreamSynchronize(strm));
    CHECK(cuMemcpyDtoH_v2(tex_out, d_pitch, sizeof(tex_out)));
    if (memcmp(tex_in, tex_out, sizeof(tex_in)) != 0) return 1;
    CHECK(cuTexObjectDestroy(tex));
    CHECK(cuArrayDestroy(arr));
    CHECK(cuMemFree_v2(d_pitch));

    int act_blks = 0, min_grid = 0, best_blk = 0;
    CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&act_blks, fn, 128, 0));
    CHECK(cuOccupancyMaxPotentialBlockSize(&min_grid, &best_blk, fn, win_b2d_cb, 0, 256));
    if (act_blks <= 0 || g_win_cb_calls <= 0 || best_blk <= 0 || min_grid <= 0) return 1;

    CUstream cap_strm = NULL;
    CUgraph graph = NULL;
    CUgraphExec gexec = NULL;
    CHECK(cuStreamCreate(&cap_strm, 1));
    CHECK(cuStreamBeginCapture_v2(cap_strm, 0));
    uint32_t gbase = 777, gstep = 3;
    void *gargv[] = { &gbase, &gstep, &d_b };
    CHECK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, cap_strm, gargv, NULL));
    CHECK(cuStreamEndCapture(cap_strm, &graph));
    CHECK(cuGraphInstantiateWithFlags(&gexec, graph, 0));
    CHECK(cuGraphLaunch(gexec, cap_strm));
    CHECK(cuStreamSynchronize(cap_strm));
    CHECK(cuMemcpyDtoH_v2(h_out, d_b, 32 * 4));
    for (uint32_t i = 0; i < 32; i++) if (h_out[i] != 777U + 3U * i) return 1;
    CHECK(cuGraphExecDestroy(gexec));
    CHECK(cuGraphDestroy(graph));
    CHECK(cuStreamDestroy_v2(cap_strm));
    printf("PASS: Managed UVM, 2D CUarray/CUtexObject, Win64 Occupancy callback, and CUDA Graphs\n");

    CHECK(cuEventDestroy_v2(ev0));
    CHECK(cuEventDestroy_v2(ev1));
    CHECK(cuStreamDestroy_v2(strm));
    CHECK(cuModuleUnload(mod));
    CHECK(cuMemFree_v2(d_a));
    CHECK(cuMemFree_v2(d_b));
    CHECK(cuCtxDestroy_v2(ctx));
    printf("CUDA_RTX5070_PASS=YES\n");
    return 0;
}
