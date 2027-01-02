/* Host-only ABI and forwarding tests for thin nvcuda_unix.c (no GPU/Wine required). */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "nvcuda_unix.c"

static CUcontext g_mock_cur_ctx = NULL;
static int g_mock_next_ctx = 1;
static int g_mock_launches = 0;
static int g_mock_launches_ex = 0;
static int g_mock_last_ptr_array = -1;
static size_t g_mock_last_extra_sz = 0;
static uint8_t g_mock_host_buf[256];
static uint32_t g_mock_host_flags = 0;
static int g_mock_prefetches = 0;
static int g_mock_advises = 0;
static int g_mock_graph_launches = 0;
static size_t g_mock_stack_limit = 2048;
static int g_mock_cache_cfg = 0;
static uint8_t g_mock_linked_cubin[64] = "\x7f""ELF_MOCK_CYCLES_CUBIN";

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
static CUresult m_mem_alloc_pitch(CUdeviceptr *d, size_t *p, size_t w, size_t h, unsigned el) {
    (void)el;
    *p = (w + 511U) & ~511ULL;
    *d = 0x74000000ULL + (*p) * h;
    return CU_SUCCESS;
}
static CUresult m_mem_free(CUdeviceptr d) { return d ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_mem_info(size_t *f, size_t *t) { *f = 10ULL << 30; *t = 12ULL << 30; return CU_SUCCESS; }
static CUresult m_alloc_managed(CUdeviceptr *d, size_t sz, unsigned fl) {
    (void)fl;
    *d = 0x80000000ULL + sz;
    return CU_SUCCESS;
}
static CUresult m_prefetch_v2(CUdeviceptr d, size_t sz, CUmemLocation loc, unsigned fl, CUstream s) {
    (void)d; (void)sz; (void)loc; (void)fl; (void)s;
    g_mock_prefetches++;
    return CU_SUCCESS;
}
static CUresult m_advise_v2(CUdeviceptr d, size_t sz, int adv, CUmemLocation loc) {
    (void)d; (void)sz; (void)adv; (void)loc;
    g_mock_advises++;
    return CU_SUCCESS;
}
static CUresult m_ptr_attr(void *data, int attr, CUdeviceptr ptr) {
    if (attr == 8 /* IS_MANAGED */) {
        *(unsigned int *)data = (ptr >= 0x80000000ULL) ? 1U : 0U;
        return CU_SUCCESS;
    }
    *(uint64_t *)data = (uint64_t)(uintptr_t)g_mock_cur_ctx;
    return CU_SUCCESS;
}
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
static CUresult m_mc2d(const CUDA_MEMCPY2D *p) { return (p && p->WidthInBytes == 32) ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_mc3d(const CUDA_MEMCPY3D *p) { return (p && p->Depth == 4) ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_m8(CUdeviceptr d, unsigned char v, size_t n) { (void)d; (void)v; (void)n; return CU_SUCCESS; }
static CUresult m_m8a(CUdeviceptr d, unsigned char v, size_t n, CUstream st) { (void)d; (void)v; (void)n; (void)st; return CU_SUCCESS; }
static CUresult m_m32(CUdeviceptr d, unsigned int v, size_t n) { (void)d; (void)v; (void)n; return CU_SUCCESS; }
static CUresult m_m32a(CUdeviceptr d, unsigned int v, size_t n, CUstream st) { (void)d; (void)v; (void)n; (void)st; return CU_SUCCESS; }
static CUresult m_arr_create(CUarray *a, const CUDA_ARRAY_DESCRIPTOR *d) {
    if (d->Width != 16 || d->Height != 8) return CU_ERROR_INVALID_VALUE;
    *a = (CUarray)(uintptr_t)0xA001;
    return CU_SUCCESS;
}
static CUresult m_arr_desc(CUDA_ARRAY_DESCRIPTOR *d, CUarray a) {
    if (a != (CUarray)(uintptr_t)0xA001) return CU_ERROR_INVALID_VALUE;
    *d = (CUDA_ARRAY_DESCRIPTOR){ 16, 8, 0x20, 4 };
    return CU_SUCCESS;
}
static CUresult m_arr_destroy(CUarray a) { return a == (CUarray)(uintptr_t)0xA001 ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_tex_create(CUtexObject *t, const CUDA_RESOURCE_DESC *r, const CUDA_TEXTURE_DESC *td, const CUDA_RESOURCE_VIEW_DESC *vd) {
    (void)vd;
    if (r->resType != 0 || r->res.array.hArray != (CUarray)(uintptr_t)0xA001 || td->addressMode[0] != 1)
        return CU_ERROR_INVALID_VALUE;
    *t = 0xBEEFCAFEULL;
    return CU_SUCCESS;
}
static CUresult m_tex_destroy(CUtexObject t) { return t == 0xBEEFCAFEULL ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_mod_load(CUmodule *m, const void *img) { (void)img; *m = (CUmodule)(uintptr_t)0x2001; return CU_SUCCESS; }
static CUresult m_mod_unload(CUmodule m) { return m == (CUmodule)(uintptr_t)0x2001 ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_mod_fn(CUfunction *f, CUmodule m, const char *name) {
    (void)m; (void)name;
    *f = (CUfunction)(uintptr_t)0x3001;
    return CU_SUCCESS;
}
static CUresult m_mod_global(CUdeviceptr *dp, size_t *sz, CUmodule m, const char *name) {
    if (m != (CUmodule)(uintptr_t)0x2001 || strcmp(name, "kernel_params") != 0)
        return CU_ERROR_INVALID_VALUE;
    *dp = 0x77001000ULL;
    *sz = 4096;
    return CU_SUCCESS;
}
static CUresult m_link_create(unsigned int n, int *o, void **ov, CUlinkState *ls) {
    (void)n; (void)o; (void)ov;
    *ls = (CUlinkState)(uintptr_t)0x8801;
    return CU_SUCCESS;
}
static CUresult m_link_add(CUlinkState ls, int t, void *d, size_t sz, const char *nm,
                           unsigned int n, int *o, void **ov) {
    (void)t; (void)nm; (void)n; (void)o; (void)ov;
    return (ls == (CUlinkState)(uintptr_t)0x8801 && d && sz > 0) ? CU_SUCCESS : CU_ERROR_INVALID_VALUE;
}
static CUresult m_link_complete(CUlinkState ls, void **cubin, size_t *sz) {
    if (ls != (CUlinkState)(uintptr_t)0x8801) return CU_ERROR_INVALID_VALUE;
    *cubin = g_mock_linked_cubin;
    *sz = sizeof(g_mock_linked_cubin);
    return CU_SUCCESS;
}
static CUresult m_link_destroy(CUlinkState ls) {
    return ls == (CUlinkState)(uintptr_t)0x8801 ? CU_SUCCESS : CU_ERROR_INVALID_VALUE;
}
static CUresult m_pci_bus(char *s, int len, CUdevice d) {
    if (d != 0) return 101;
    snprintf(s, (size_t)len, "0000:04:00.0");
    return CU_SUCCESS;
}
static CUresult m_by_pci_bus(CUdevice *d, const char *s) {
    if (strcmp(s, "0000:04:00.0") != 0) return 101;
    *d = 0;
    return CU_SUCCESS;
}
static CUresult m_can_peer(int *can, CUdevice d0, CUdevice d1) {
    (void)d0; (void)d1; *can = 0; return CU_SUCCESS;
}
static CUresult m_get_limit(size_t *v, int lim) {
    (void)lim; *v = g_mock_stack_limit; return CU_SUCCESS;
}
static CUresult m_set_limit(int lim, size_t v) {
    (void)lim; g_mock_stack_limit = v; return CU_SUCCESS;
}
static CUresult m_get_cache(int *c) { *c = g_mock_cache_cfg; return CU_SUCCESS; }
static CUresult m_set_cache(int c) { g_mock_cache_cfg = c; return CU_SUCCESS; }
static CUresult m_get_flags(unsigned int *fl) { *fl = 8U; return CU_SUCCESS; }
static CUresult m_addr_range(CUdeviceptr *base, size_t *sz, CUdeviceptr dptr) {
    *base = dptr & ~0xFFFULL;
    *sz = 4096;
    return CU_SUCCESS;
}
static CUresult m_sc_prio(CUstream *s, unsigned int fl, int prio) {
    (void)fl;
    *s = (CUstream)(uintptr_t)(prio < 0 ? 0x4002 : 0x4001);
    return CU_SUCCESS;
}
static CUresult m_sg_prio(CUstream s, int *prio) {
    *prio = (s == (CUstream)(uintptr_t)0x4002) ? -1 : 0;
    return CU_SUCCESS;
}
static CUresult m_sg_flags(CUstream s, unsigned int *fl) {
    (void)s; *fl = 1U; return CU_SUCCESS;
}
static CUresult m_fn_attr(int *pi, int a, CUfunction f) {
    (void)f;
    *pi = (a == 4) ? 24 : (a == 6 ? 120 : 1024);
    return CU_SUCCESS;
}
static CUresult m_occ_blocks(int *nb, CUfunction f, int bsz, size_t dsm, unsigned fl) {
    (void)f; (void)dsm; (void)fl;
    *nb = 1536 / bsz;
    return CU_SUCCESS;
}
static CUresult m_occ_pot(int *mg, int *bs, CUfunction f, void *cb, size_t dsm, int lim, unsigned fl) {
    (void)f; (void)cb; (void)dsm; (void)lim; (void)fl;
    *mg = 48 * 6;
    *bs = 256;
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
static CUresult m_launch_ex(const CUlaunchConfig *cfg, CUfunction f, void **kp, void **ex) {
    (void)cfg; (void)f; (void)kp; (void)ex;
    g_mock_launches_ex++;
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
static CUresult m_beg_cap(CUstream s, int m) { (void)s; return m == 0 ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_is_cap(CUstream s, int *st) { (void)s; *st = 1; return CU_SUCCESS; }
static CUresult m_end_cap(CUstream s, CUgraph *g) { (void)s; *g = (CUgraph)(uintptr_t)0x6001; return CU_SUCCESS; }
static CUresult m_g_inst(CUgraphExec *ge, CUgraph g, unsigned long long fl) {
    (void)fl;
    if (g != (CUgraph)(uintptr_t)0x6001) return CU_ERROR_INVALID_VALUE;
    *ge = (CUgraphExec)(uintptr_t)0x7001;
    return CU_SUCCESS;
}
static CUresult m_g_launch(CUgraphExec ge, CUstream s) {
    (void)s;
    if (ge != (CUgraphExec)(uintptr_t)0x7001) return CU_ERROR_INVALID_VALUE;
    g_mock_graph_launches++;
    return CU_SUCCESS;
}
static CUresult m_ge_destroy(CUgraphExec ge) { return ge == (CUgraphExec)(uintptr_t)0x7001 ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }
static CUresult m_g_destroy(CUgraph g) { return g == (CUgraph)(uintptr_t)0x6001 ? CU_SUCCESS : CU_ERROR_INVALID_VALUE; }

int main(void) {
    /* Inject mock libcuda vtable directly (zero GPU / dlopen required) */
    g_cu = (CudaVtable){
        .cuInit = m_init, .cuDriverGetVersion = m_drv_ver, .cuDeviceGetCount = m_dev_cnt,
        .cuDeviceGet = m_dev_get, .cuDeviceGetName = m_dev_name, .cuDeviceGetUuid_v2 = m_dev_uuid,
        .cuDeviceTotalMem_v2 = m_dev_mem, .cuDeviceGetAttribute = m_dev_attr,
        .cuDeviceComputeCapability = m_dev_cc, .cuDeviceGetPCIBusId = m_pci_bus,
        .cuDeviceGetByPCIBusId = m_by_pci_bus, .cuDeviceCanAccessPeer = m_can_peer,
        .cuCtxCreate_v2 = m_ctx_create,
        .cuCtxDestroy_v2 = m_ctx_destroy, .cuCtxSetCurrent = m_ctx_set,
        .cuCtxPopCurrent_v2 = m_ctx_pop, .cuCtxSynchronize = m_ctx_sync,
        .cuCtxGetLimit = m_get_limit, .cuCtxSetLimit = m_set_limit,
        .cuCtxGetCacheConfig = m_get_cache, .cuCtxSetCacheConfig = m_set_cache,
        .cuCtxGetFlags = m_get_flags,
        .cuMemAlloc_v2 = m_mem_alloc, .cuMemAllocPitch_v2 = m_mem_alloc_pitch,
        .cuMemFree_v2 = m_mem_free, .cuMemGetInfo_v2 = m_mem_info,
        .cuMemGetAddressRange_v2 = m_addr_range,
        .cuMemAllocManaged = m_alloc_managed, .cuMemPrefetchAsync_v2 = m_prefetch_v2,
        .cuMemAdvise_v2 = m_advise_v2, .cuPointerGetAttribute = m_ptr_attr,
        .cuMemHostAlloc = m_host_alloc, .cuMemFreeHost = m_host_free,
        .cuMemHostGetDevicePointer_v2 = m_host_devptr, .cuMemHostGetFlags = m_host_flags,
        .cuMemcpyHtoD_v2 = m_h2d, .cuMemcpyHtoDAsync_v2 = m_h2da,
        .cuMemcpyDtoH_v2 = m_d2h, .cuMemcpyDtoHAsync_v2 = m_d2ha,
        .cuMemcpyDtoD_v2 = m_d2d, .cuMemcpyDtoDAsync_v2 = m_d2da,
        .cuMemcpy2D_v2 = m_mc2d, .cuMemcpy3D_v2 = m_mc3d,
        .cuMemsetD8_v2 = m_m8, .cuMemsetD8Async = m_m8a,
        .cuMemsetD32_v2 = m_m32, .cuMemsetD32Async = m_m32a,
        .cuArrayCreate_v2 = m_arr_create, .cuArrayGetDescriptor_v2 = m_arr_desc,
        .cuArrayDestroy = m_arr_destroy,
        .cuTexObjectCreate = m_tex_create, .cuTexObjectDestroy = m_tex_destroy,
        .cuModuleLoadData = m_mod_load, .cuModuleUnload = m_mod_unload,
        .cuModuleGetFunction = m_mod_fn, .cuModuleGetGlobal_v2 = m_mod_global,
        .cuLinkCreate_v2 = m_link_create, .cuLinkAddData_v2 = m_link_add,
        .cuLinkComplete = m_link_complete, .cuLinkDestroy = m_link_destroy,
        .cuFuncGetAttribute = m_fn_attr,
        .cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags = m_occ_blocks,
        .cuOccupancyMaxPotentialBlockSizeWithFlags = m_occ_pot,
        .cuLaunchKernel = m_launch, .cuLaunchKernelEx = m_launch_ex,
        .cuStreamCreate = m_sc, .cuStreamCreateWithPriority = m_sc_prio,
        .cuStreamGetPriority = m_sg_prio, .cuStreamGetFlags = m_sg_flags,
        .cuStreamDestroy_v2 = m_sd, .cuStreamSynchronize = m_ss,
        .cuStreamQuery = m_sq, .cuStreamWaitEvent = m_swe,
        .cuEventCreate = m_ec, .cuEventDestroy_v2 = m_ed, .cuEventRecord = m_er,
        .cuEventSynchronize = m_es, .cuEventQuery = m_eq, .cuEventElapsedTime = m_ee,
        .cuStreamBeginCapture_v2 = m_beg_cap, .cuStreamIsCapturing = m_is_cap,
        .cuStreamEndCapture = m_end_cap, .cuGraphInstantiateWithFlags = m_g_inst,
        .cuGraphLaunch = m_g_launch, .cuGraphExecDestroy = m_ge_destroy,
        .cuGraphDestroy = m_g_destroy,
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

    /* Pitched alloc & 2D/3D memcpy */
    nvgpu_cuda_mem_alloc_args pa = { .size = 32, .align = 8, .elem_bytes = 4 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MEM_ALLOC_PITCH](&pa);
    assert(pa.cu_result == CU_SUCCESS && pa.pitch == 512 && pa.dev_ptr != 0);

    nvgpu_cuda_memcpy2d_args c2 = { .src_mem_type = 1, .dst_mem_type = 2, .width_bytes = 32, .height = 8 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MEMCPY_2D](&c2);
    assert(c2.cu_result == CU_SUCCESS);

    nvgpu_cuda_memcpy3d_args c3 = { .src_mem_type = 1, .dst_mem_type = 3, .width_bytes = 16, .height = 4, .depth = 4 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MEMCPY_3D](&c3);
    assert(c3.cu_result == CU_SUCCESS);

    /* Managed memory + PointerGetAttribute */
    nvgpu_cuda_managed_args ma = { .action = MANAGED_ALLOC, .size = 4096, .flags = 1 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MANAGED](&ma);
    assert(ma.cu_result == CU_SUCCESS && ma.dev_ptr == 0x80001000ULL);
    ma.action = MANAGED_ADVISE_V2;
    ma.loc_type = 1;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MANAGED](&ma);
    assert(ma.cu_result == CU_SUCCESS && g_mock_advises == 1);
    ma.action = MANAGED_PREFETCH_V2;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MANAGED](&ma);
    assert(ma.cu_result == CU_SUCCESS && g_mock_prefetches == 1);

    unsigned int is_mgd = 0;
    nvgpu_cuda_ptr_attr_args ptra = { .attrib = 8, .ptr = ma.dev_ptr, .out_ptr = (uintptr_t)&is_mgd };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_PTR_ATTR](&ptra);
    assert(ptra.cu_result == CU_SUCCESS && is_mgd == 1);

    /* Arrays & TexObjects */
    nvgpu_cuda_array_args aa = { .action = ARRAY_CREATE, .width = 16, .height = 8, .format = 0x20, .num_channels = 4 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_ARRAY](&aa);
    assert(aa.cu_result == CU_SUCCESS && aa.out_handle == 0xA001);
    aa.action = ARRAY_GET_DESC;
    aa.handle = aa.out_handle;
    aa.width = 0;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_ARRAY](&aa);
    assert(aa.cu_result == CU_SUCCESS && aa.width == 16 && aa.num_channels == 4);

    nvgpu_cuda_tex_args ta = { .action = TEX_CREATE, .res_type = 0, .res_handle_or_devptr = 0xA001, .address_mode = {1, 1, 1} };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_TEX_OBJ](&ta);
    assert(ta.cu_result == CU_SUCCESS && ta.tex_obj == 0xBEEFCAFEULL);
    ta.action = TEX_DESTROY;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_TEX_OBJ](&ta);
    assert(ta.cu_result == CU_SUCCESS);
    aa.action = ARRAY_DESTROY;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_ARRAY](&aa);
    assert(aa.cu_result == CU_SUCCESS);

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

    /* Module global, JIT linker, PCI/Ctx/Stream/AddrRange Cycles extensions */
    nvgpu_cuda_get_global_args gg = { .mod_id = ml.mod_id, .name = "kernel_params" };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MODULE_GET_GLOBAL](&gg);
    assert(gg.cu_result == CU_SUCCESS && gg.dev_ptr == 0x77001000ULL && gg.bytes == 4096);

    nvgpu_cuda_link_args lnk = { .action = LINK_CREATE };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LINK](&lnk);
    assert(lnk.cu_result == CU_SUCCESS && lnk.link_id == 0x8801);
    lnk.action = LINK_ADD_DATA;
    lnk.jit_type = 1;
    lnk.data_ptr = (uintptr_t)".version 8.5";
    lnk.data_size = 13;
    lnk.name_ptr = (uintptr_t)"cycles.ptx";
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LINK](&lnk);
    assert(lnk.cu_result == CU_SUCCESS);
    lnk.action = LINK_COMPLETE;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LINK](&lnk);
    assert(lnk.cu_result == CU_SUCCESS && lnk.cubin_out == (uintptr_t)g_mock_linked_cubin &&
           lnk.size_out == sizeof(g_mock_linked_cubin));
    lnk.action = LINK_DESTROY;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LINK](&lnk);
    assert(lnk.cu_result == CU_SUCCESS);

    nvgpu_cuda_misc_args ms = { .action = MISC_DEV_GET_PCI_BUS_ID, .handle = 0 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS && strcmp(ms.str, "0000:04:00.0") == 0);
    ms.action = MISC_DEV_GET_BY_PCI_BUS_ID;
    ms.out0 = 99;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS && ms.out0 == 0);
    ms.action = MISC_CTX_SET_LIMIT;
    ms.arg0 = 0;
    ms.arg1 = 16384;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS);
    ms.action = MISC_CTX_GET_LIMIT;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS && ms.out0 == 16384);
    ms.action = MISC_CTX_GET_SMEM_CFG;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS && ms.out0 == 1);
    ms.action = MISC_FUNC_SET_CACHE_CFG;
    ms.handle = gf.func_id;
    ms.arg0 = 2;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS);
    ms.action = MISC_STREAM_CREATE_PRIO;
    ms.arg0 = 1;
    ms.arg1 = (uint64_t)(int64_t)-1;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS && ms.out0 == 0x4002);
    ms.action = MISC_STREAM_GET_PRIO;
    ms.handle = ms.out0;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS && (int)ms.out0 == -1);
    ms.action = MISC_MEM_GET_ADDR_RANGE;
    ms.arg0 = 0x70001234ULL;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_MISC](&ms);
    assert(ms.cu_result == CU_SUCCESS && ms.out0 == 0x70001000ULL && ms.out1 == 4096);

    /* Occupancy */
    nvgpu_cuda_occ_args oa = { .action = OCC_MAX_BLOCKS, .func_id = gf.func_id, .block_size = 256 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_OCCUPANCY](&oa);
    assert(oa.cu_result == CU_SUCCESS && oa.out_block_size == 6);
    oa.action = OCC_POTENTIAL_NULL;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_OCCUPANCY](&oa);
    assert(oa.cu_result == CU_SUCCESS && oa.out_min_grid == 288 && oa.out_block_size == 256);

    uint32_t x = 42;
    void *kp[] = { &x };
    nvgpu_cuda_launch_args la = {
        .func_id = gf.func_id, .grid_x = 1, .grid_y = 1, .grid_z = 1,
        .block_x = 32, .block_y = 1, .block_z = 1,
        .params_ptr = (uintptr_t)kp, .pointer_array = 1,
    };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LAUNCH_KERNEL](&la);
    assert(la.cu_result == CU_SUCCESS && g_mock_launches == 1 && g_mock_last_ptr_array == 1);

    nvgpu_cuda_launch_ex_args lx = {
        .func_id = gf.func_id, .grid_x = 1, .grid_y = 1, .grid_z = 1,
        .block_x = 32, .block_y = 1, .block_z = 1,
        .params_ptr = (uintptr_t)kp, .pointer_array = 1,
    };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_LAUNCH_EX](&lx);
    assert(lx.cu_result == CU_SUCCESS && g_mock_launches_ex == 1);

    /* Stream Capture & CUDA Graphs */
    nvgpu_cuda_graph_args ga = { .action = GRAPH_BEGIN_CAP, .stream_id = 0x4001, .mode_or_status = 0 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_GRAPH](&ga);
    assert(ga.cu_result == CU_SUCCESS);
    ga.action = GRAPH_IS_CAP;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_GRAPH](&ga);
    assert(ga.cu_result == CU_SUCCESS && ga.mode_or_status == 1);
    ga.action = GRAPH_END_CAP;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_GRAPH](&ga);
    assert(ga.cu_result == CU_SUCCESS && ga.graph_id == 0x6001);
    ga.action = GRAPH_INSTANTIATE;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_GRAPH](&ga);
    assert(ga.cu_result == CU_SUCCESS && ga.graph_exec_id == 0x7001);
    ga.action = GRAPH_LAUNCH;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_GRAPH](&ga);
    assert(ga.cu_result == CU_SUCCESS && g_mock_graph_launches == 1);
    ga.action = GRAPH_EXEC_DESTROY;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_GRAPH](&ga);
    assert(ga.cu_result == CU_SUCCESS);
    ga.action = GRAPH_DESTROY;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_GRAPH](&ga);
    assert(ga.cu_result == CU_SUCCESS);

    nvgpu_cuda_stream_event_args ev = { .event_id = 1, .event2_id = 2 };
    __wine_unix_call_funcs[NVGPU_CUDA_OP_EVENT_ELAPSED](&ev);
    assert(ev.cu_result == CU_SUCCESS && ev.elapsed_ms == 1.25f);

    c.action = CUDA_DESTROY;
    __wine_unix_call_funcs[NVGPU_CUDA_OP_CONTEXT](&c);
    assert(c.cu_result == CU_SUCCESS);

    nvgpu_cuda_result_args sh = {0};
    __wine_unix_call_funcs[NVGPU_CUDA_OP_SHUTDOWN](&sh);
    assert(sh.cu_result == CU_SUCCESS && !g_inited);

    puts("PASS thin nvcuda_unix.c ABI & libcuda.dylib forwarding tests (managed, 2D/3D, tex, occupancy, graphs)");
    return 0;
}
