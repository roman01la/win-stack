/* Host-only ABI and lifecycle tests. No CUDA connection or Wine required. */
#include <assert.h>
#include "nvgpu_vk.h"

static unsigned calls;
static int fail_sync;
static uint64_t completed;
static int mock_sync(NVGPUContext *ctx, NVGPUVkChannel *chan, uint32_t timeout) {
    (void)ctx; (void)chan;
    assert(timeout == 10000);
    ++calls;
    return fail_sync && calls == 1;
}
static uint64_t mock_get(NVGPUContext *ctx, uint32_t id) {
    (void)ctx; (void)id;
    return completed;
}
static unsigned submissions, expected_bytes = 44;
static int mock_submit(NVGPUContext *ctx, NVGPUVkChannel *chan, const NVGPUVkSemOp *waits,
                       uint32_t nw, const NVGPUGpfifoEntry *exec, uint32_t ne,
                       const NVGPUVkSemOp *signals, uint32_t ns) {
    (void)ctx; (void)chan;
    assert(!waits && !nw && ne == 1 && ns == 1);
    assert(exec->size_bytes == expected_bytes && signals->value == submissions + 1);
    ++submissions;
    return 0;
}
#define nvgpu_vk_chan_submit mock_submit
#define nvgpu_vk_chan_sync mock_sync
#define nvgpu_vk_sem_get mock_get
#include "nvcuda_unix.c"

static void test_parameters(void) {
    const uint8_t info[] = {
        4,10,8,0, 0,0,0,0, 32,0,24,0,
        4,23,12,0, 0,0,0,0, 2,0,16,0, 0,0,8,0,
        4,23,12,0, 0,0,0,0, 1,0,8,0, 0,0,32,0,
        4,23,12,0, 0,0,0,0, 0,0,0,0, 0,0,16,0
    };
    CudaFunc f = {0};
    assert(parse_nvinfo(&f, info, sizeof(info)) == CU_SUCCESS);
    assert(f.params_offset == 32 && f.params_size == 24 && f.param_count == 3);
    uint32_t first = 0xabcd3401;
    uint64_t second = 0x9876543210abcdefULL;
    uint16_t third = 0x3456;
    const void *args[] = { &first, &second, &third };
    nvgpu_cuda_launch_args a = { .params_ptr = (uintptr_t)args, .pointer_array = 1 };
    uint8_t result[24] = {0}, expected[24] = {0};
    memcpy(expected, &first, 4);
    memcpy(expected + 8, &second, 8);
    memcpy(expected + 16, &third, 2);
    assert(pack_params(&f, &a, result) == CU_SUCCESS);
    assert(!memcmp(result, expected, sizeof(result)));
    args[2] = NULL;
    assert(pack_params(&f, &a, result) == CU_ERROR_INVALID_VALUE);
    a.pointer_array = 0;
    a.params_ptr = (uintptr_t)expected;
    a.params_size = 23;
    assert(pack_params(&f, &a, result) == CU_ERROR_INVALID_VALUE);
    a.params_size = 24;
    assert(pack_params(&f, &a, result) == CU_SUCCESS);
    assert(parse_nvinfo(&f, info, sizeof(info)) == CU_ERROR_INVALID_IMAGE);
    free(f.params);
    f = (CudaFunc){0};
    assert(parse_nvinfo(&f, info, sizeof(info)-1) == CU_ERROR_INVALID_IMAGE);
    free(f.params);
    f = (CudaFunc){0};
    assert(parse_nvinfo(&f, info, 28) == CU_ERROR_INVALID_IMAGE);
    free(f.params);
}

static void test_contexts(void) {
    nvgpu_cuda_context_args a = {.action = CUDA_CREATE}, b = a;
    op_context(&a);
    assert(a.cu_result == CU_ERROR_NOT_INITIALIZED);
    g_root.inited = true;
    op_context(&a);
    op_context(&b);
    assert(!a.cu_result && !b.cu_result && a.id && b.id && a.id != b.id);
    a.action = b.action = CUDA_SELECT;
    op_context(&a);
    assert(active->id == a.id);
    CudaAlloc allocation = {.gpu_va = 0x10000, .size = 16};
    active->allocs = &allocation;
    active->alloc_cnt = 1;
    assert(owns_range(0x10008, 8) && !owns_range(0x10009, 8));
    assert(!owns_range(UINT64_MAX, 8) && !owns_range(0x10000, UINT64_MAX));
    op_context(&b);
    assert(active->id == b.id && !owns_range(0x10008, 8));
    op_context(&a);
    active->allocs = NULL;
    active->alloc_cnt = 0;
    CudaStream streams[2] = {{0}, {.id = 12}};
    active->streams = streams;
    active->stream_cnt = 2;
    nvgpu_cuda_result_args sync = {0};
    fail_sync = 1;
    op_ctx_sync(&sync);
    assert(calls == 2 && sync.cu_result == CU_ERROR_LAUNCH_FAILED);
    op_context(&a);
    assert(a.cu_result == CU_ERROR_LAUNCH_FAILED);
    calls = 0;
    a.action = CUDA_DESTROY;
    op_context(&a);
    assert(calls == 2 && a.cu_result == CU_ERROR_LAUNCH_FAILED && active->id == a.id);
    active->stream_cnt = 0;
    active->streams = NULL;
    op_context(&a);
    assert(!a.cu_result);
    a.action = CUDA_SELECT;
    op_context(&a);
    assert(a.cu_result == CU_ERROR_INVALID_CONTEXT);
    b.action = CUDA_DESTROY;
    op_context(&b);
    assert(!b.cu_result && !g_root.next && active == &g_root);
    g_root.inited = false;
}

static void test_events(void) {
    uint64_t stamp0[2] = {1, 2000000}, stamp1[2] = {1, 4500000};
    CudaEvent ev[2] = {
        {.id = 1, .recorded = true, .timing = true, .timestamp.cpu_ptr = stamp0, .target_val = 1},
        {.id = 2, .recorded = true, .timing = true, .timestamp.cpu_ptr = stamp1, .target_val = 1}
    };
    g_root.events = ev;
    g_root.event_cnt = 2;
    nvgpu_cuda_stream_event_args a = {.event_id = 1, .event2_id = 2};
    op_event_elapsed(&a);
    assert(a.cu_result == CU_ERROR_NOT_READY);
    completed = 1;
    op_event_elapsed(&a);
    assert(!a.cu_result && a.elapsed_ms == 2.5f);
    ev[1].timing = false;
    op_event_elapsed(&a);
    assert(a.cu_result == CU_ERROR_INVALID_VALUE);
    g_root.events = NULL;
    g_root.event_cnt = 0;
}

static void test_pinned(void) {
    static uint32_t ring[CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE + CUDA_PB_STRIDE) / 4];
    uint8_t host[64];
    HostAlloc h = {.cpu = host, .va = 0x30000, .size = sizeof(host), .flags = 2};
    CudaStream s = {.ring_cpu = (uint8_t *)ring};
    CudaAlloc dev = {.gpu_va = 0x50000, .size = 32};
    g_root = (CudaState){.inited = true, .hosts = &h, .streams = &s, .stream_cnt = 1,
                         .allocs = &dev, .alloc_cnt = 1};
    fail_sync = calls = completed = 0;
    nvgpu_cuda_host_args ptr = {.action = HOST_GET_PTR, .host = (uintptr_t)(host + 12)};
    op_host(&ptr);
    assert(!ptr.cu_result && ptr.device == 0x3000c && owns_range(ptr.device, 52));
    nvgpu_cuda_memcpy_args a = {.src = ptr.host, .dst = dev.gpu_va, .size = 32, .async = 1};
    op_memcpy_h2d(&a);
    assert(!a.cu_result && submissions == 1 && !calls);
    uint32_t *pb = ring + CUDA_QMD_SLOTS * (CUDA_QMD_STRIDE + CUDA_CBUF0_STRIDE) / 4;
    assert(pb[2] == ptr.device && pb[4] == dev.gpu_va && pb[7] == 32);
    nvgpu_cuda_stream_event_args q = {0};
    op_stream_query(&q);
    assert(q.cu_result == CU_ERROR_NOT_READY);
    completed = 1;
    op_stream_query(&q);
    assert(!q.cu_result);
    a.src = dev.gpu_va;
    a.dst = ptr.host;
    op_memcpy_d2h(&a);
    assert(!a.cu_result && submissions == 2 && !calls);
    pb += CUDA_PB_STRIDE / 4;
    assert(pb[2] == dev.gpu_va && pb[4] == ptr.device && pb[7] == 32);
    a.async = 0;
    op_memcpy_d2h(&a);
    assert(!a.cu_result && submissions == 3 && calls == 1);
    a.dst += 21;
    op_memcpy_d2h(&a);
    assert(a.cu_result == CU_ERROR_INVALID_VALUE && submissions == 3);
    expected_bytes = 52;
    dev.size = 0x40000;
    nvgpu_cuda_memset_args fill = {.dst = dev.gpu_va, .count = 65536, .value = 0xfedcba98};
    op_memset_d32(&fill);
    assert(!fill.cu_result && submissions == 4 && calls == 1);
    pb += 2 * CUDA_PB_STRIDE / 4;
    assert(pb[1] == fill.value && pb[3] == 0x34444 && pb[6] == dev.gpu_va);
    assert(pb[9] == 32768 && pb[10] == 2 && (pb[12] & 0x600u) == 0x600u);
    fill.count = 32771;
    fill.dst++;
    op_memset_d32(&fill);
    assert(fill.cu_result == CU_ERROR_INVALID_VALUE && submissions == 4);
    op_memset_d8(&fill);
    assert(!fill.cu_result && submissions == 6 && calls == 1);
    pb += 2 * CUDA_PB_STRIDE / 4;
    assert(pb[3] == 0x4444 && pb[6] == fill.dst + 32768 && pb[9] == 3 &&
           pb[10] == 1 && (pb[12] & 0x600u) == 0x400u);
    g_root = (CudaState){0};
}

int main(void) {
    test_parameters();
    test_contexts();
    test_events();
    test_pinned();
    puts("PASS CUDA host tests (packing, contexts, synchronization errors, GPU timestamp decoding, pinned DMA, CE fills)");
}
