/* Host-only ABI and forwarding tests for thin nvcuda_unix.c (no GPU/Wine required). */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "nvcuda_unix.c"

static CUcontext g_mock_cur_ctx = NULL;
static int g_mock_next_ctx = 1;
static int g_mock_launches = 0;
static int g_mock_last_ptr_array = -1;
static size_t g_mock_last_extra_sz = 0;
static uint8_t g_mock_host_buf[256];
static uint32_t g_mock_host_flags = 0;

static CUresult m_init(unsigned int fl) { return fl ? CU_ERROR_INVALID_VALUE : CU_SUCCESS; }
static CUresult m_drv_ver(int *v) { *v = 13020; return CU_SUCCESS; }
static CUresult m_dev_cnt(int *c) { *c = 1; return CU_SUCCESS; }
static CUresult m_dev_get(CUdevice *d, int o) { *d = o; return o == 0 ? CU_SUCCESS : 101; }
static CUresult m_dev_name(char *s, int n, CUdevice d) { (void)d; snprintf(s, (size_t)n, "Mock RTX 5070"); return CU_SUCCESS; }
static CUresult m_dev_uuid(CUuuid *u, CUdevice d) { (void)d; for (int i = 0; i < 16; i++) u->bytes[i] = (uint8_t)(0xA0 + i); return CU_SUCCESS; }
static CUresult m_dev_mem(size_t *b, CUdevice d) { (void)d; *b = 12ULL << 30; return CU_SUCCESS; }
static CUresult m_dev_attr(int *pi, int a, CUdevice d) {
    (void)d;
    if (a == 16) *pi = 48;
    else if (a == 10) *pi = 32;
    else if (a == 39) *pi = 1536;
    else if (a == 102) *pi = 1;
    else *pi = a * 10;
    return CU_SUCCESS;
}
static CUresult m_dev_cc(int *maj, int *min, CUdevice d) { (void)d; *maj = 12; *min = 0; return CU_SUCCESS; }
static CUresult m_ctx_create(CUcontext *p, unsigned int fl, CUdevice d) {
    (void)fl; (void)d;
    *p = (CUcontext)(uintptr_t)(0x1000 + g_mock_next_ctx++);
    g_mock_cur_ctx = *p;
    return CU_SUCCESS;
}
static CUresult m_ctx_destroy(CUcontext c) {
    if (g_mock_cur_ctx == c) g_mock_cur_ctx = NULL;
    return c ? CU_SUCCESS : CU_ERROR_INVALID_CONTEXT;
}
static CUresult m_ctx_set(CUcontext c) { g_mock_cur_ctx = c; return CU_SUCCESS; }
static CUresult m_ctx_pop(CUcontext *p) { if (p) *p = g_mock_cur_ctx; g_mock_cur_ctx = NULL; return CU_SUCCESS; }
static CUresult m_ctx_sync(void) { return g_mock_cur_ctx ? CU_SUCCESS : CU_ERROR_INVALID_CONTEXT; }
static CUresult m_mem_alloc(CUdeviceptr *d, size_t sz) { *d = 0x70000000ULL + sz; return CU_SUCCESS; }
static CUresult m_mem_free(CUdeviceptr d) { return d ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_mem_info(size_t *f, size_t *t) { *f = 10ULL << 30; *t = 12ULL << 30; return CU_SUCCESS; }
static CUresult m_host_alloc(void **p, size_t sz, unsigned int fl) {
    if (sz > sizeof(g_mock_host_buf)) return 2;
    g_mock_host_flags = fl;
    *p = g_mock_host_buf;
    return CU_SUCCESS;
}
static CUresult m_host_free(void *p) { return p == g_mock_host_buf ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_host_devptr(CUdeviceptr *dp, void *p, unsigned int fl) {
    (void)fl;
    if (p < (void *)g_mock_host_buf || p >= (void *)(g_mock_host_buf + sizeof(g_mock_host_buf)))
        return CU_ERROR_INVALID_VALUE;
    *dp = 0x90000000ULL + (uint64_t)((uint8_t *)p - g_mock_host_buf);
    return CU_SUCCESS;
}
static CUresult m_host_flags(unsigned int *fl, void *p) { (void)p; *fl = g_mock_host_flags; return CU_SUCCESS; }
static CUresult m_h2d(CUdeviceptr d, const void *s, size_t n) { (void)d; (void)s; (void)n; return CU_SUCCESS; }
static CUresult m_h2da(CUdeviceptr d, const void *s, size_t n, CUstream st) { (void)d; (void)s; (void)n; (void)st; return CU_SUCCESS; }
static CUresult m_d2h(void *d, CUdeviceptr s, size_t n) { (void)d; (void)s; (void)n; return CU_SUCCESS; }
static CUresult m_d2ha(void *d, CUdeviceptr s, size_t n, CUstream st) { (void)d; (void)s; (void)n; (void)st; return CU_SUCCESS; }
static CUresult m_d2d(CUdeviceptr d, CUdeviceptr s, size_t n) { (void)d; (void)s; (void)n; return CU_SUCCESS; }
static CUresult m_d2da(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) { (void)d; (void)s; (void)n; (void)st; return CU_SUCCESS; }
static CUresult m_m8(CUdeviceptr d, unsigned char v, size_t n) { (void)d; (void)v; (void)n; return CU_SUCCESS; }
static CUresult m_m8a(CUdeviceptr d, unsigned char v, size_t n, CUstream st) { (void)d; (void)v; (void)n; (void)st; return CU_SUCCESS; }
static CUresult m_m32(CUdeviceptr d, unsigned int v, size_t n) { (void)d; (void)v; (void)n; return CU_SUCCESS; }
static CUresult m_m32a(CUdeviceptr d, unsigned int v, size_t n, CUstream st) { (void)d; (void)v; (void)n; (void)st; return CU_SUCCESS; }
static CUresult m_mod_load(CUmodule *m, const void *img) { (void)img; *m = (CUmodule)(uintptr_t)0x2001; return CU_SUCCESS; }
static CUresult m_mod_unload(CUmodule m) { return m == (CUmodule)(uintptr_t)0x2001 ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_mod_fn(CUfunction *f, CUmodule m, const char *name) {
    (void)m; (void)name;
    *f = (CUfunction)(uintptr_t)0x3001;
    return CU_SUCCESS;
}
static CUresult m_fn_attr(int *pi, int a, CUfunction f) {
    (void)f;
    *pi = (a == 4) ? 24 : (a == 6 ? 120 : 1024);
    return CU_SUCCESS;
}
static CUresult m_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                         unsigned bx, unsigned by, unsigned bz, unsigned smem,
                         CUstream s, void **kp, void **ex) {
    (void)f; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)s;
    g_mock_launches++;
    if (kp) {
        g_mock_last_ptr_array = 1;
        g_mock_last_extra_sz = 0;
    } else if (ex) {
        g_mock_last_ptr_array = 0;
        g_mock_last_extra_sz = *(size_t *)ex[3];
    } else {
        g_mock_last_ptr_array = 0;
        g_mock_last_extra_sz = 0;
    }
    return CU_SUCCESS;
}
static CUresult m_sc(CUstream *s, unsigned fl) { (void)fl; *s = (CUstream)(uintptr_t)0x4001; return CU_SUCCESS; }
static CUresult m_sd(CUstream s) { (void)s; return CU_SUCCESS; }
static CUresult m_ss(CUstream s) { (void)s; return CU_SUCCESS; }
static CUresult m_sq(CUstream s) { (void)s; return CU_SUCCESS; }
static CUresult m_swe(CUstream s, CUevent e, unsigned fl) { (void)s; (void)e; (void)fl; return CU_SUCCESS; }
static CUresult m_ec(CUevent *e, unsigned fl) { (void)fl; *e = (CUevent)(uintptr_t)0x5001; return CU_SUCCESS; }
static CUresult m_ed(CUevent e) { (void)e; return CU_SUCCESS; }
static CUresult m_er(CUevent e, CUstream s) { (void)e; (void)s; return CU_SUCCESS; }
static CUresult m_es(CUevent e) { (void)e; return CU_SUCCESS; }
static CUresult m_eq(CUevent e) { (void)e; return CU_SUCCESS; }
static CUresult m_ee(float *ms, CUevent e0, CUevent e1) { (void)e0; (void)e1; *ms = 1.25f; return CU_SUCCESS; }

int main(void) {
    /* Inject mock libcuda vtable directly (zero GPU / dlopen required) */
    g_cu = (CudaVtable){
        .cuInit = m_init, .cuDriverGetVersion = m_drv_ver, .cuDeviceGetCount = m_dev_cnt,
        .cuDeviceGet = m_dev_get, .cuDeviceGetName = m_dev_name, .cuDeviceGetUuid_v2 = m_dev_uuid,
        .cuDeviceTotalMem_v2 = m_dev_mem, .cuDeviceGetAttribute = m_dev_attr,
        .cuDeviceComputeCapability = m_dev_cc, .cuCtxCreate_v2 = m_ctx_create,
        .cuCtxDestroy_v2 = m_ctx_destroy, .cuCtxSetCurrent = m_ctx_set,
        .cuCtxPopCurrent_v2 = m_ctx_pop, .cuCtxSynchronize = m_ctx_sync,
        .cuMemAlloc_v2 = m_mem_alloc, .cuMemFree_v2 = m_mem_free, .cuMemGetInfo_v2 = m_mem_info,
        .cuMemHostAlloc = m_host_alloc, .cuMemFreeHost = m_host_free,
        .cuMemHostGetDevicePointer_v2 = m_host_devptr, .cuMemHostGetFlags = m_host_flags,
        .cuMemcpyHtoD_v2 = m_h2d, .cuMemcpyHtoDAsync_v2 = m_h2da,
        .cuMemcpyDtoH_v2 = m_d2h, .cuMemcpyDtoHAsync_v2 = m_d2ha,
        .cuMemcpyDtoD_v2 = m_d2d, .cuMemcpyDtoDAsync_v2 = m_d2da,
        .cuMemsetD8_v2 = m_m8, .cuMemsetD8Async = m_m8a,
        .cuMemsetD32_v2 = m_m32, .cuMemsetD32Async = m_m32a,
        .cuModuleLoadData = m_mod_load, .cuModuleUnload = m_mod_unload,
        .cuModuleGetFunction = m_mod_fn, .cuFuncGetAttribute = m_fn_attr,
        .cuLaunchKernel = m_launch,
        .cuStreamCreate = m_sc, .cuStreamDestroy_v2 = m_sd, .cuStreamSynchronize = m_ss,
        .cuStreamQuery = m_sq, .cuStreamWaitEvent = m_swe,
        .cuEventCreate = m_ec, .cuEventDestroy_v2 = m_ed, .cuEventRecord = m_er,
        .cuEventSynchronize = m_es, .cuEventQuery = m_eq, .cuEventElapsedTime = m_ee,
    };
    g_loaded = true;

    nvgpu_cuda_context_args c = { .action = CUDA_CREATE };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_CONTEXT](&c);
    assert(c.cu_result == CU_ERROR_NOT_INITIALIZED);

    nvgpu_cuda_init_args init = { .driver_version = NVGPU_CUDA_ABI };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_INIT](&init);
    assert(init.cu_result == CU_SUCCESS && init.abi_ack == NVGPU_CUDA_ABI);
    assert(init.driver_version == 13020 && init.cc_major == 12 && init.mp_count == 48);
    assert(strcmp(init.device_name, "Mock RTX 5070") == 0);

    nvgpu_cuda_attr_args da = { .attrib = 102, .handle = 0 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_DEV_ATTR](&da);
    assert(da.cu_result == CU_SUCCESS && da.value == 1);

    __wine_unix_call_funcs[NVGPU_CUDA_OP_CONTEXT](&c);
    assert(c.cu_result == CU_SUCCESS && c.id != 0 && g_mock_cur_ctx == NULL);
    c.action = CUDA_SELECT;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_CONTEXT](&c);
    assert(c.cu_result == CU_SUCCESS && g_mock_cur_ctx == (CUcontext)(uintptr_t)c.id);

    nvgpu_cuda_host_args h = { .action = HOST_ALLOC, .size = 64, .flags = 2 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_HOST](&h);
    assert(h.cu_result == CU_SUCCESS && h.host == (uintptr_t)g_mock_host_buf);
    h.action = HOST_GET_PTR;
    h.host += 16;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_HOST](&h);
    assert(h.cu_result == CU_SUCCESS && h.device == 0x90000010ULL);
    h.action = HOST_FREE;
    h.host = (uintptr_t)g_mock_host_buf;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_HOST](&h);
    assert(h.cu_result == CU_SUCCESS);

    nvgpu_cuda_module_load_args ml = { .image_ptr = (uintptr_t)".version 8.5", .image_size = 13 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MODULE_LOAD](&ml);
    assert(ml.cu_result == CU_SUCCESS && ml.mod_id == 0x2001);

    nvgpu_cuda_get_func_args gf = { .mod_id = ml.mod_id, .name = "k" };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MODULE_GET_FUNC](&gf);
    assert(gf.cu_result == CU_SUCCESS && gf.func_id == 0x3001 && gf.num_gprs == 24);

    nvgpu_cuda_attr_args fa = { .attrib = 6, .handle = gf.func_id };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_FUNC_ATTR](&fa);
    assert(fa.cu_result == CU_SUCCESS && fa.value == 120);

    uint32_t x = 42;
    void *kp[] = { &x };
    nvgpu_cuda_launch_args la = {
        .func_id = gf.func_id, .grid_x = 1, .grid_y = 1, .grid_z = 1,
        .block_x = 32, .block_y = 1, .block_z = 1,
        .params_ptr = (uintptr_t)kp, .pointer_array = 1,
    };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LAUNCH_KERNEL](&la);
    assert(la.cu_result == CU_SUCCESS && g_mock_launches == 1 && g_mock_last_ptr_array == 1);

    uint8_t packed[16] = {0};
    la.pointer_array = 0;
    la.params_ptr = (uintptr_t)packed;
    la.params_size = 16;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LAUNCH_KERNEL](&la);
    assert(la.cu_result == CU_SUCCESS && g_mock_launches == 2 &&
           g_mock_last_ptr_array == 0 && g_mock_last_extra_sz == 16);

    nvgpu_cuda_stream_event_args ev = { .event_id = 1, .event2_id = 2 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_EVENT_ELAPSED](&ev);
    assert(ev.cu_result == CU_SUCCESS && ev.elapsed_ms == 1.25f);

    c.action = CUDA_DESTROY;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_CONTEXT](&c);
    assert(c.cu_result == CU_SUCCESS);

    nvgpu_cuda_result_args sh = {0};
    __wine_unix_call_funcs[NVGPU_CUDA_OP_SHUTDOWN](&sh);
    assert(sh.cu_result == CU_SUCCESS && !g_inited);

    puts("PASS thin nvcuda_unix.c ABI & libcuda.dylib forwarding tests");
    return 0;
}
