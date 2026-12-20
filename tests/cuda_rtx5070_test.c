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

/* Compiled by nvgpu_nak.NIRKernel for sm_120, local_size=(32,1,1).
 * CBUF0[32:48] = u32 base, u32 step, u64 output.
 * output[threadIdx.x] = base + threadIdx.x * step. */
static const uint8_t SM120_MIXED_SASS[] = {
    0xac, 0x77, 0x00, 0xff, 0x00, 0x04, 0x00, 0x00, 0x00, 0x08, 0x00, 0x08, 0x00, 0x02, 0x0e, 0x00,
    0xac, 0x77, 0x01, 0xff, 0x80, 0x04, 0x00, 0x00, 0x00, 0x08, 0x00, 0x08, 0x00, 0x42, 0x0e, 0x00,
    0xac, 0x77, 0x02, 0xff, 0x00, 0x05, 0x00, 0x00, 0x00, 0x08, 0x00, 0x08, 0x00, 0x82, 0x0e, 0x00,
    0xac, 0x77, 0x03, 0xff, 0x80, 0x05, 0x00, 0x00, 0x00, 0x08, 0x00, 0x08, 0x00, 0xc2, 0x0e, 0x00,
    0x19, 0x79, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x0c, 0x0f, 0x00,
    0x19, 0x78, 0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0xff, 0x0c, 0x00, 0x00, 0x00, 0xcc, 0x0f, 0x01,
    0x10, 0x7c, 0x02, 0x01, 0x02, 0x00, 0x00, 0x00, 0xff, 0xe0, 0xf1, 0x0f, 0x00, 0xd0, 0x4f, 0x00,
    0x02, 0x7c, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x00, 0x08, 0x00, 0xca, 0x1f, 0x00,
    0x10, 0x7c, 0x03, 0xff, 0x03, 0x00, 0x00, 0x00, 0xff, 0xe4, 0x7f, 0x08, 0x00, 0xc2, 0x8f, 0x00,
    0x24, 0x7c, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x0e, 0x08, 0x00, 0xcc, 0x2f, 0x00,
    0x86, 0x73, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0xe9, 0x10, 0x00, 0x00, 0xc4, 0x01, 0x00,
    0x4d, 0x79, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x03, 0x00, 0xc2, 0x1f, 0x00,
};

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

typedef struct __attribute__((packed)) {
    uint32_t magic, num_gprs, smem_size, slm_size;
    uint32_t num_barriers, params_offset, params_size, code_size;
    char name[64];
} RawSassHdr;

/* Same program wrapped in a minimal little-endian CUDA ELF. Distinct
 * argument pointers force the driver to read .nv.info in ordinal order. */
typedef struct {
    uint8_t ident[16];
    uint16_t type, machine;
    uint32_t version;
    uint64_t entry, phoff, shoff;
    uint32_t flags;
    uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx;
} Header;
typedef struct {
    uint32_t name, type;
    uint64_t flags, addr, offset, size;
    uint32_t link, info;
    uint64_t alignment, entsize;
} Section;
_Static_assert(sizeof(Header) == 64 && sizeof(Section) == 64, "ELF64 layout");

static void build_cubin(uint8_t *image) {
    const char names[] = "\0.shstrtab\0.text.mixed_args\0.nv.info.mixed_args";
    const uint8_t info[] = {
        4,10,8,0, 0,0,0,0, 32,0,16,0,
        4,23,12,0, 0,0,0,0, 2,0,8,0, 0,0,32,0,
        4,23,12,0, 0,0,0,0, 1,0,4,0, 0,0,16,0,
        4,23,12,0, 0,0,0,0, 0,0,0,0, 0,0,16,0
    };
    Header h = {.ident={127,'E','L','F',2,1,1,0x33}, .type=2, .machine=190,
                .version=1, .shoff=64, .flags=120u << 16, .ehsize=64,
                .shentsize=64, .shnum=4, .shstrndx=1};
    Section sections[4] = {
        {0}, {.name=1, .type=3, .offset=320, .size=sizeof(names)},
        {.name=11, .type=1, .flags=(1u << 20) | 6, .offset=512,
         .size=sizeof(SM120_MIXED_SASS), .info=19u << 24},
        {.name=28, .type=0x70000000, .offset=384, .size=sizeof(info)}
    };
    memcpy(image, &h, sizeof(h));
    memcpy(image + h.shoff, sections, sizeof(sections));
    memcpy(image + 320, names, sizeof(names));
    memcpy(image + 384, info, sizeof(info));
    memcpy(image + 512, SM120_MIXED_SASS, sizeof(SM120_MIXED_SASS));
}

int main(void) {
    printf("=== Windows x64 nvcuda.dll -> nvgpu-brokerd CUDA Unix-call Test ===\n");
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
    LOAD(CUresult, cuMemFree_v2, (CUdeviceptr));
    LOAD(CUresult, cuMemcpyHtoD_v2, (CUdeviceptr, const void *, size_t));
    LOAD(CUresult, cuMemcpyDtoH_v2, (void *, CUdeviceptr, size_t));
    LOAD(CUresult, cuMemcpyDtoD_v2, (CUdeviceptr, CUdeviceptr, size_t));
    LOAD(CUresult, cuMemsetD8Async, (CUdeviceptr, unsigned char, size_t, CUstream));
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
    void *proc = NULL;
    int status;
    CHECK(cuGetProcAddress_v2("cuMemAlloc", &proc, 12080, 0, &status));
    if (proc != (void *)cuMemAlloc_v2 || status) return 1;
    if (cuGetProcAddress_v2("cuMemAlloc", &proc, 13000, 0, &status) != 801 ||
        proc || status != 2) return 1;
    if (cuGetProcAddress_v2("cuMemAlloc", &proc, 12080, 2, &status) != 801 ||
        proc || status != 2) return 1;
    int drv = 0, cnt = 0, maj = 0, min = 0, sms = 0; size_t total = 0; char name[128] = {0}; CUdevice dev = 0;
    CHECK(cuDriverGetVersion(&drv)); CHECK(cuDeviceGetCount(&cnt)); CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuDeviceGetName(name, sizeof(name), dev)); CHECK(cuDeviceComputeCapability(&maj, &min, dev));
    CHECK(cuDeviceTotalMem_v2(&total, dev)); CHECK(cuDeviceGetAttribute(&sms, 16, dev));
    printf("CUDA driver=%d count=%d name='%s' sm=%d.%d sms=%d total=%.2f GB\n", drv, cnt, name, maj, min, sms, (double)total / (1024.0*1024.0*1024.0));

    CUcontext ctx = NULL; CHECK(cuCtxCreate_v2(&ctx, 0, dev));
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
    for (size_t i = 0; i < N; ++i) if (h_out[i] != 0xCAFEBABEU) { fprintf(stderr, "FAIL: MemsetD32 mismatch!\n"); return 1; }
    printf("PASS: CE DMA H2D/D2D/D2H + MemsetD32 exact (%zu bytes)\n", N * 4);

    uint8_t img[sizeof(RawSassHdr) + sizeof(SM120_MIXED_SASS)];
    memset(img, 0, sizeof(img));
    RawSassHdr *rh = (RawSassHdr *)img;
    rh->magic = 0x3153564EU; rh->code_size = sizeof(SM120_MIXED_SASS);
    rh->params_offset = 32; rh->params_size = 16;
    rh->num_gprs = 19; rh->num_barriers = 1; snprintf(rh->name, sizeof(rh->name), "mixed_args");
    memcpy(img + sizeof(RawSassHdr), SM120_MIXED_SASS, sizeof(SM120_MIXED_SASS));

    CUmodule mod = NULL; CUfunction fn = NULL; CUstream strm = NULL; CUevent ev0 = NULL, ev1 = NULL;
    CHECK(cuModuleLoadData(&mod, img));
    CHECK(cuModuleGetFunction(&fn, mod, "mixed_args"));
    CHECK(cuStreamCreate(&strm, 0)); CHECK(cuEventCreate(&ev0, 0)); CHECK(cuEventCreate(&ev1, 0));
    void *pinned = NULL;
    CUdeviceptr mapped;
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
    printf("PASS: pinned host transfers and stream query\n");
    CHECK(cuEventRecord(ev0, strm));
    struct { uint32_t base, step; CUdeviceptr dest; } params = {123, 7, d_b};
    size_t size = sizeof(params);
    void *extra[] = {(void *)1, &params, (void *)2, &size, NULL};
    CHECK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, strm, NULL, extra));
    CHECK(cuEventRecord(ev1, strm));
    CHECK(cuStreamSynchronize(strm)); CHECK(cuEventSynchronize(ev1));
    CHECK(cuEventQuery(ev1));
    float ms = 0.0f; CHECK(cuEventElapsedTime(&ms, ev0, ev1));
    Sleep(20);
    CHECK(cuEventSynchronize(ev1));
    float later = 0.0f;
    CHECK(cuEventElapsedTime(&later, ev0, ev1));
    if (later != ms) return 1;
    if (!(ms > 0.0f)) { fprintf(stderr, "FAIL: invalid GPU elapsed time %g\n", ms); return 1; }
    CHECK(cuMemcpyDtoH_v2(h_out, d_b, N * 4));
    for (size_t i = 0; i < N; ++i) {
        uint32_t expected = i < 32 ? params.base + params.step * i : 0xCAFEBABEU;
        if (h_out[i] != expected) {
            fprintf(stderr, "FAIL: word %zu got %08x expected %08x\n", i, h_out[i], expected);
            return 1;
        }
    }
    printf("PASS: sm_120 mixed argument kernel and guard words, GPU time %.6f ms\n", ms);

    CHECK(cuModuleUnload(mod));
    uint8_t cubin[512 + sizeof(SM120_MIXED_SASS)] = {0};
    build_cubin(cubin);
    CHECK(cuModuleLoadData(&mod, cubin));
    CHECK(cuModuleGetFunction(&fn, mod, "mixed_args"));
    float bias = 1.5f;
    uint32_t bias_bits, stride = 13;
    memcpy(&bias_bits, &bias, sizeof(bias));
    void *argv[] = {&bias, &stride, &d_b};
    CHECK(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, strm, argv, NULL));
    CHECK(cuStreamSynchronize(strm));
    CHECK(cuMemcpyDtoH_v2(h_out, d_b, sizeof(h_out)));
    for (size_t i = 0; i < N; ++i) {
        uint32_t expected = i < 32 ? bias_bits + stride * i : 0xCAFEBABEU;
        if (h_out[i] != expected) {
            fprintf(stderr, "FAIL: cubin argument packing at word %zu\n", i);
            return 1;
        }
    }
    printf("PASS: ELF float bits, integer and pointer arguments via kernelParams\n");
    CHECK(cuEventDestroy_v2(ev0)); CHECK(cuEventDestroy_v2(ev1)); CHECK(cuStreamDestroy_v2(strm));
    CHECK(cuModuleUnload(mod)); CHECK(cuMemFree_v2(d_a)); CHECK(cuMemFree_v2(d_b)); CHECK(cuCtxDestroy_v2(ctx));
    printf("CUDA_RTX5070_PASS=YES\n");
    return 0;
}
