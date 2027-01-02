/*
 * test_optix_cpu.c — Offline mock test for nvoptix_unix.c (zero GPU / Wine required).
 *
 * When compiled with -DBUILD_MOCK_LIBNVOPTIX, builds a standalone mock
 * libnvoptix.dylib in /tmp exporting optixQueryFunctionTable (ABI 87, 48 slots).
 * Otherwise, exercises nvoptix_unix.c's dlopen loader, ABI negotiation, all 48
 * ABI 87 dispatch slots, cross-platform struct _Static_asserts, and SysV->PE
 * log callback capture ring.
 */

#include "nvoptix_unix.h"

#ifdef BUILD_MOCK_LIBNVOPTIX

#include <stdio.h>
#include <string.h>

static OptixLogCallback g_mock_log_cb = NULL;
static void            *g_mock_log_data = NULL;
static uint32_t         g_mock_log_level = 0;
static int32_t          g_mock_cache_en = 1;
static char             g_mock_cache_loc[256] = "/tmp/nvoptix_mock_cache";
static size_t           g_mock_low_wm = 16ULL << 20;
static size_t           g_mock_high_wm = 128ULL << 20;

static void emit_mock_log(uint32_t lvl, const char *tag, const char *msg) {
    if (g_mock_log_cb && g_mock_log_level > 0 && lvl <= g_mock_log_level) {
        g_mock_log_cb(lvl, tag, msg, g_mock_log_data);
    }
}

static const char *m_err_name(OptixResult r) {
    return r == OPTIX_SUCCESS ? "MOCK_OPTIX_SUCCESS" : "MOCK_OPTIX_ERR";
}
static const char *m_err_str(OptixResult r) {
    return r == OPTIX_SUCCESS ? "Mock OptiX success" : "Mock OptiX failure";
}
static OptixResult m_ctx_create(CUcontext c, const OptixDeviceContextOptions *o, OptixDeviceContext *out) {
    (void)c;
    if (!out) return OPTIX_ERROR_INVALID_VALUE;
    if (o) {
        g_mock_log_cb = o->logCallbackFunction;
        g_mock_log_data = o->logCallbackData;
        g_mock_log_level = (uint32_t)(o->logCallbackLevel > 0 ? o->logCallbackLevel : 0);
    }
    *out = (OptixDeviceContext)(uintptr_t)0xC001ULL;
    emit_mock_log(4, "DISK CACHE", "Mock OptiX context initialized");
    return OPTIX_SUCCESS;
}
static OptixResult m_ctx_destroy(OptixDeviceContext ctx) {
    if (ctx != (OptixDeviceContext)(uintptr_t)0xC001ULL) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    emit_mock_log(4, "CTX", "Mock OptiX context shutting down");
    return OPTIX_SUCCESS;
}
static OptixResult m_ctx_get_prop(OptixDeviceContext ctx, int32_t prop, void *val, size_t sz) {
    if (ctx != (OptixDeviceContext)(uintptr_t)0xC001ULL || !val || sz != 4) return OPTIX_ERROR_INVALID_VALUE;
    *(uint32_t *)val = (prop == 0x2005) ? 40U : 31U;
    return OPTIX_SUCCESS;
}
static OptixResult m_ctx_set_log(OptixDeviceContext ctx, OptixLogCallback cb, void *cbd, uint32_t lvl) {
    if (ctx != (OptixDeviceContext)(uintptr_t)0xC001ULL) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    g_mock_log_cb = cb;
    g_mock_log_data = cbd;
    g_mock_log_level = lvl;
    emit_mock_log(3, "LOG", "Updated log callback");
    return OPTIX_SUCCESS;
}
static OptixResult m_set_cache_en(OptixDeviceContext c, int32_t en) {
    (void)c; g_mock_cache_en = en; return OPTIX_SUCCESS;
}
static OptixResult m_set_cache_loc(OptixDeviceContext c, const char *loc) {
    (void)c; if (!loc) return OPTIX_ERROR_INVALID_VALUE;
    snprintf(g_mock_cache_loc, sizeof(g_mock_cache_loc), "%s", loc);
    return OPTIX_SUCCESS;
}
static OptixResult m_set_cache_db(OptixDeviceContext c, size_t lo, size_t hi) {
    (void)c; g_mock_low_wm = lo; g_mock_high_wm = hi; return OPTIX_SUCCESS;
}
static OptixResult m_get_cache_en(OptixDeviceContext c, int32_t *en) {
    (void)c; *en = g_mock_cache_en; return OPTIX_SUCCESS;
}
static OptixResult m_get_cache_loc(OptixDeviceContext c, char *loc, size_t sz) {
    (void)c; snprintf(loc, sz, "%s", g_mock_cache_loc); return OPTIX_SUCCESS;
}
static OptixResult m_get_cache_db(OptixDeviceContext c, size_t *lo, size_t *hi) {
    (void)c; *lo = g_mock_low_wm; *hi = g_mock_high_wm; return OPTIX_SUCCESS;
}
static OptixResult m_mod_create(OptixDeviceContext c, const OptixModuleCompileOptions *mc,
                                const OptixPipelineCompileOptions *pc, const char *in, size_t insz,
                                char *log, size_t *logsz, OptixModule *m) {
    (void)c; (void)mc; (void)pc; (void)in; (void)insz;
    if (log && logsz && *logsz > 0) { snprintf(log, *logsz, "ok"); *logsz = 3; }
    *m = (OptixModule)(uintptr_t)0xD001ULL;
    return OPTIX_SUCCESS;
}
static OptixResult m_mod_create_tasks(OptixDeviceContext c, const OptixModuleCompileOptions *mc,
                                      const OptixPipelineCompileOptions *pc, const char *in, size_t insz,
                                      char *log, size_t *logsz, OptixModule *m, OptixTask *t) {
    (void)c; (void)mc; (void)pc; (void)in; (void)insz; (void)log; (void)logsz;
    *m = (OptixModule)(uintptr_t)0xD002ULL;
    *t = (OptixTask)(uintptr_t)0xE001ULL;
    return OPTIX_SUCCESS;
}
static OptixResult m_mod_state(OptixModule m, int32_t *st) {
    (void)m; *st = 0x2364; return OPTIX_SUCCESS;
}
static OptixResult m_mod_destroy(OptixModule m) {
    return m ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_builtin_is(OptixDeviceContext c, const OptixModuleCompileOptions *mc,
                                const OptixPipelineCompileOptions *pc, const OptixBuiltinISOptions *is,
                                OptixModule *bm) {
    (void)c; (void)mc; (void)pc; (void)is;
    *bm = (OptixModule)(uintptr_t)0xD003ULL;
    return OPTIX_SUCCESS;
}
static OptixResult m_task_exec(OptixTask t, OptixTask *add, uint32_t max_add, uint32_t *n_created) {
    (void)t; (void)add; (void)max_add;
    *n_created = 0;
    return OPTIX_SUCCESS;
}
static OptixResult m_pg_create(OptixDeviceContext c, const OptixProgramGroupDesc *d, uint32_t n,
                               const OptixProgramGroupOptions *o, char *log, size_t *logsz,
                               OptixProgramGroup *pgs) {
    (void)c; (void)d; (void)o; (void)log; (void)logsz;
    for (uint32_t i = 0; i < n; i++) pgs[i] = (OptixProgramGroup)(uintptr_t)(0xF001ULL + i);
    return OPTIX_SUCCESS;
}
static OptixResult m_pg_destroy(OptixProgramGroup pg) {
    return pg ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_pg_stack(OptixProgramGroup pg, OptixStackSizes *ss, OptixPipeline p) {
    (void)pg; (void)p;
    *ss = (OptixStackSizes){ 256, 128, 512, 64, 64, 0, 0 };
    return OPTIX_SUCCESS;
}
static OptixResult m_pipe_create(OptixDeviceContext c, const OptixPipelineCompileOptions *pc,
                                 const OptixPipelineLinkOptions *pl, const OptixProgramGroup *pgs,
                                 uint32_t n, char *log, size_t *logsz, OptixPipeline *p) {
    (void)c; (void)pc; (void)pl; (void)pgs; (void)n; (void)log; (void)logsz;
    *p = (OptixPipeline)(uintptr_t)0x1101ULL;
    return OPTIX_SUCCESS;
}
static OptixResult m_pipe_destroy(OptixPipeline p) {
    return p == (OptixPipeline)(uintptr_t)0x1101ULL ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_pipe_stack(OptixPipeline p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    (void)p; (void)a; (void)b;
    return (c > 0 && d > 0) ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_accel_mem(OptixDeviceContext c, const OptixAccelBuildOptions *ao,
                               const OptixBuildInput *bi, uint32_t n, OptixAccelBufferSizes *bs) {
    (void)c; (void)ao; (void)bi;
    *bs = (OptixAccelBufferSizes){ 4096ULL * n, 2048ULL * n, 1024ULL * n };
    return OPTIX_SUCCESS;
}
static OptixResult m_accel_build(OptixDeviceContext c, CUstream s, const OptixAccelBuildOptions *ao,
                                 const OptixBuildInput *bi, uint32_t n, CUdeviceptr tmp, size_t tmpsz,
                                 CUdeviceptr outb, size_t outsz, OptixTraversableHandle *h,
                                 const OptixAccelEmitDesc *ep, uint32_t nep) {
    (void)c; (void)s; (void)ao; (void)bi; (void)n; (void)tmp; (void)tmpsz; (void)outsz; (void)ep; (void)nep;
    *h = outb | 1ULL;
    return OPTIX_SUCCESS;
}
static OptixResult m_accel_reloc_info(OptixDeviceContext c, OptixTraversableHandle h, OptixRelocationInfo *ri) {
    (void)c; ri->info[0] = h; ri->info[1] = 0x87ULL; return OPTIX_SUCCESS;
}
static OptixResult m_check_reloc(OptixDeviceContext c, const OptixRelocationInfo *ri, int32_t *compat) {
    (void)c; *compat = (ri->info[1] == 0x87ULL) ? 1 : 0; return OPTIX_SUCCESS;
}
static OptixResult m_accel_reloc(OptixDeviceContext c, CUstream s, const OptixRelocationInfo *ri,
                                 const OptixRelocateInput *in, size_t nin, CUdeviceptr tgt,
                                 size_t tgtsz, OptixTraversableHandle *th) {
    (void)c; (void)s; (void)ri; (void)in; (void)nin; (void)tgtsz;
    *th = tgt | 1ULL;
    return OPTIX_SUCCESS;
}
static OptixResult m_accel_compact(OptixDeviceContext c, CUstream s, OptixTraversableHandle ih,
                                   CUdeviceptr outb, size_t outsz, OptixTraversableHandle *oh) {
    (void)c; (void)s; (void)ih; (void)outsz;
    *oh = outb | 3ULL;
    return OPTIX_SUCCESS;
}
static OptixResult m_accel_emit(OptixDeviceContext c, CUstream s, OptixTraversableHandle h,
                                const OptixAccelEmitDesc *ed) {
    (void)c; (void)s; (void)h;
    return ed ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_ptr_to_trav(OptixDeviceContext c, CUdeviceptr ptr, int32_t tt, OptixTraversableHandle *th) {
    (void)c; (void)tt; *th = ptr | 5ULL; return OPTIX_SUCCESS;
}
static OptixResult m_omm_mem(OptixDeviceContext c, const OptixOpacityMicromapArrayBuildInput *bi,
                             OptixMicromapBufferSizes *bs) {
    (void)c; (void)bi; *bs = (OptixMicromapBufferSizes){ 1024, 512 }; return OPTIX_SUCCESS;
}
static OptixResult m_omm_build(OptixDeviceContext c, CUstream s,
                               const OptixOpacityMicromapArrayBuildInput *bi, const OptixMicromapBuffers *b) {
    (void)c; (void)s; (void)bi; return b ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_omm_reloc_info(OptixDeviceContext c, CUdeviceptr omm, OptixRelocationInfo *ri) {
    (void)c; ri->info[0] = omm; ri->info[1] = 0x87ULL; return OPTIX_SUCCESS;
}
static OptixResult m_omm_reloc(OptixDeviceContext c, CUstream s, const OptixRelocationInfo *ri,
                               CUdeviceptr tgt, size_t sz) {
    (void)c; (void)s; (void)ri; (void)tgt; return sz ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_dmm_mem(OptixDeviceContext c, const OptixDisplacementMicromapArrayBuildInput *bi,
                             OptixMicromapBufferSizes *bs) {
    (void)c; (void)bi; *bs = (OptixMicromapBufferSizes){ 2048, 1024 }; return OPTIX_SUCCESS;
}
static OptixResult m_dmm_build(OptixDeviceContext c, CUstream s,
                               const OptixDisplacementMicromapArrayBuildInput *bi, const OptixMicromapBuffers *b) {
    (void)c; (void)s; (void)bi; return b ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_sbt_pack(OptixProgramGroup pg, void *hdr) {
    if (!pg || !hdr) return OPTIX_ERROR_INVALID_VALUE;
    memset(hdr, 0x5A, 32);
    return OPTIX_SUCCESS;
}
static OptixResult m_launch(OptixPipeline p, CUstream s, CUdeviceptr pp, size_t ppsz,
                            const OptixShaderBindingTable *sbt, uint32_t w, uint32_t h, uint32_t d) {
    (void)p; (void)s; (void)pp; (void)ppsz;
    if (!sbt || !w || !h || !d) return OPTIX_ERROR_INVALID_VALUE;
    emit_mock_log(4, "LAUNCH", "Mock optixLaunch executed");
    return OPTIX_SUCCESS;
}
static OptixResult m_den_create(OptixDeviceContext c, int32_t mk, const OptixDenoiserOptions *o,
                                OptixDenoiser *dh) {
    (void)c; (void)mk; (void)o; *dh = (OptixDenoiser)(uintptr_t)0x9001ULL; return OPTIX_SUCCESS;
}
static OptixResult m_den_destroy(OptixDenoiser dh) {
    return dh ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_den_mem(const OptixDenoiser dh, uint32_t w, uint32_t h, OptixDenoiserSizes *sz) {
    (void)dh;
    *sz = (OptixDenoiserSizes){ 65536, (size_t)w * h * 16, (size_t)w * h * 8, 64, 4096, 2048, 32 };
    return OPTIX_SUCCESS;
}
static OptixResult m_den_setup(OptixDenoiser dh, CUstream s, uint32_t w, uint32_t h,
                               CUdeviceptr st, size_t stsz, CUdeviceptr sc, size_t scsz) {
    (void)dh; (void)s; (void)w; (void)h; (void)st; (void)sc;
    return (stsz && scsz) ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_den_invoke(OptixDenoiser dh, CUstream s, const OptixDenoiserParams *p,
                                CUdeviceptr st, size_t stsz, const OptixDenoiserGuideLayer *gl,
                                const OptixDenoiserLayer *ly, uint32_t nly, uint32_t ox, uint32_t oy,
                                CUdeviceptr sc, size_t scsz) {
    (void)dh; (void)s; (void)p; (void)st; (void)stsz; (void)gl; (void)ox; (void)oy; (void)sc; (void)scsz;
    return (ly && nly > 0) ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_den_intensity(OptixDenoiser dh, CUstream s, const OptixImage2D *img,
                                   CUdeviceptr out, CUdeviceptr sc, size_t scsz) {
    (void)dh; (void)s; (void)sc; (void)scsz;
    return (img && out) ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_den_avg_color(OptixDenoiser dh, CUstream s, const OptixImage2D *img,
                                   CUdeviceptr out, CUdeviceptr sc, size_t scsz) {
    (void)dh; (void)s; (void)sc; (void)scsz;
    return (img && out) ? OPTIX_SUCCESS : OPTIX_ERROR_INVALID_VALUE;
}
static OptixResult m_den_user_model(OptixDeviceContext c, const void *data, size_t sz, OptixDenoiser *dh) {
    (void)c;
    if (!data || !sz || !dh) return OPTIX_ERROR_INVALID_VALUE;
    *dh = (OptixDenoiser)(uintptr_t)0x9002ULL;
    return OPTIX_SUCCESS;
}

__attribute__((visibility("default")))
OptixResult optixQueryFunctionTable(int abiId, unsigned int numOptions, void *optionKeys,
                                    const void **optionValues, void *functionTable,
                                    size_t sizeOfFunctionTable) {
    if (numOptions != 0 && (!optionKeys || !optionValues))
        return OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS;
    if (abiId != NVOPTIX_ABI_VERSION)
        return OPTIX_ERROR_UNSUPPORTED_ABI_VERSION;
    if (!functionTable)
        return OPTIX_ERROR_INVALID_VALUE;
    if (sizeOfFunctionTable != sizeof(OptixFunctionTable))
        return OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH;

    OptixFunctionTable tbl = {
        .optixGetErrorName                                = m_err_name,
        .optixGetErrorString                              = m_err_str,
        .optixDeviceContextCreate                         = m_ctx_create,
        .optixDeviceContextDestroy                        = m_ctx_destroy,
        .optixDeviceContextGetProperty                    = m_ctx_get_prop,
        .optixDeviceContextSetLogCallback                 = m_ctx_set_log,
        .optixDeviceContextSetCacheEnabled                = m_set_cache_en,
        .optixDeviceContextSetCacheLocation               = m_set_cache_loc,
        .optixDeviceContextSetCacheDatabaseSizes          = m_set_cache_db,
        .optixDeviceContextGetCacheEnabled                = m_get_cache_en,
        .optixDeviceContextGetCacheLocation               = m_get_cache_loc,
        .optixDeviceContextGetCacheDatabaseSizes          = m_get_cache_db,
        .optixModuleCreate                                = m_mod_create,
        .optixModuleCreateWithTasks                       = m_mod_create_tasks,
        .optixModuleGetCompilationState                   = m_mod_state,
        .optixModuleDestroy                               = m_mod_destroy,
        .optixBuiltinISModuleGet                          = m_builtin_is,
        .optixTaskExecute                                 = m_task_exec,
        .optixProgramGroupCreate                          = m_pg_create,
        .optixProgramGroupDestroy                         = m_pg_destroy,
        .optixProgramGroupGetStackSize                    = m_pg_stack,
        .optixPipelineCreate                              = m_pipe_create,
        .optixPipelineDestroy                             = m_pipe_destroy,
        .optixPipelineSetStackSize                        = m_pipe_stack,
        .optixAccelComputeMemoryUsage                     = m_accel_mem,
        .optixAccelBuild                                  = m_accel_build,
        .optixAccelGetRelocationInfo                      = m_accel_reloc_info,
        .optixCheckRelocationCompatibility                = m_check_reloc,
        .optixAccelRelocate                               = m_accel_reloc,
        .optixAccelCompact                                = m_accel_compact,
        .optixAccelEmitProperty                           = m_accel_emit,
        .optixConvertPointerToTraversableHandle           = m_ptr_to_trav,
        .optixOpacityMicromapArrayComputeMemoryUsage      = m_omm_mem,
        .optixOpacityMicromapArrayBuild                   = m_omm_build,
        .optixOpacityMicromapArrayGetRelocationInfo       = m_omm_reloc_info,
        .optixOpacityMicromapArrayRelocate                = m_omm_reloc,
        .optixDisplacementMicromapArrayComputeMemoryUsage = m_dmm_mem,
        .optixDisplacementMicromapArrayBuild              = m_dmm_build,
        .optixSbtRecordPackHeader                         = m_sbt_pack,
        .optixLaunch                                      = m_launch,
        .optixDenoiserCreate                              = m_den_create,
        .optixDenoiserDestroy                             = m_den_destroy,
        .optixDenoiserComputeMemoryResources              = m_den_mem,
        .optixDenoiserSetup                               = m_den_setup,
        .optixDenoiserInvoke                              = m_den_invoke,
        .optixDenoiserComputeIntensity                    = m_den_intensity,
        .optixDenoiserComputeAverageColor                 = m_den_avg_color,
        .optixDenoiserCreateWithUserModel                 = m_den_user_model,
    };
    memcpy(functionTable, &tbl, sizeof(tbl));
    return OPTIX_SUCCESS;
}

#else /* !BUILD_MOCK_LIBNVOPTIX */

#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "nvoptix_unix.c"

int main(void) {
    /* Verify all 49 unix_call dispatch slots (query + 48 ABI 87 slots) are non-NULL */
    assert(NVOPTIX_OP_COUNT == 49);
    for (int i = 0; i < NVOPTIX_OP_COUNT; i++) {
        assert(__wine_unix_call_funcs[i] != NULL);
    }

    /* 1. ABI negotiation error & success paths */
    nvoptix_query_table_args qa = {
        .magic = NVOPTIX_UNIX_MAGIC,
        .abi_id = 55,
        .has_table_ptr = 1,
        .table_size = sizeof(OptixFunctionTable),
    };
    __wine_unix_call_funcs[NVOPTIX_OP_QUERY_TABLE](&qa);
    assert(qa.magic_ack == NVOPTIX_UNIX_MAGIC);
    assert(qa.result == OPTIX_ERROR_UNSUPPORTED_ABI_VERSION);

    qa.abi_id = NVOPTIX_ABI_VERSION;
    qa.table_size = 376;
    __wine_unix_call_funcs[NVOPTIX_OP_QUERY_TABLE](&qa);
    assert(qa.result == OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH);

    qa.table_size = sizeof(OptixFunctionTable);
    __wine_unix_call_funcs[NVOPTIX_OP_QUERY_TABLE](&qa);
    assert(qa.result == OPTIX_SUCCESS && g_tbl_loaded);

    /* 2. Slots 1..2: Error name / string */
    nvoptix_log_ring ring;
    memset(&ring, 0, sizeof(ring));
    nvoptix_call_args ca = { .log_ring_ptr = (uintptr_t)&ring, .a = { OPTIX_SUCCESS } };
    __wine_unix_call_funcs[NVOPTIX_OP_GET_ERROR_NAME](&ca);
    assert(ca.result == OPTIX_SUCCESS && strcmp((const char *)(uintptr_t)ca.ret_ptr, "MOCK_OPTIX_SUCCESS") == 0);
    __wine_unix_call_funcs[NVOPTIX_OP_GET_ERROR_STRING](&ca);
    assert(ca.result == OPTIX_SUCCESS && strcmp((const char *)(uintptr_t)ca.ret_ptr, "Mock OptiX success") == 0);

    /* 3. Slots 3..12: DeviceContext + SysV->PE log callback capture */
    memset(&ring, 0, sizeof(ring));
    nvoptix_ctx_create_args cca = {
        .has_options = 1,
        .log_ring_ptr = (uintptr_t)&ring,
        .from_ctx = 0x1234ULL,
        .has_log_cb = 1,
        .log_level = 4,
        .validation_mode = 0,
        .cb_token = 0xCAFEBABE01ULL,
    };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_CREATE](&cca);
    assert(cca.result == OPTIX_SUCCESS && cca.out_ctx == 0xC001ULL);
    assert(ring.count == 1);
    assert(ring.entries[0].cb_token == 0xCAFEBABE01ULL && ring.entries[0].level == 4);
    assert(strcmp(ring.entries[0].tag, "DISK CACHE") == 0);
    assert(strcmp(ring.entries[0].message, "Mock OptiX context initialized") == 0);

    uint32_t rtcore_ver = 0;
    ca = (nvoptix_call_args){ .log_ring_ptr = (uintptr_t)&ring,
                              .a = { cca.out_ctx, 0x2005, (uintptr_t)&rtcore_ver, sizeof(rtcore_ver) } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_GET_PROPERTY](&ca);
    assert(ca.result == OPTIX_SUCCESS && rtcore_ver == 40U);

    memset(&ring, 0, sizeof(ring));
    nvoptix_set_log_cb_args lca = {
        .has_log_cb = 1,
        .log_ring_ptr = (uintptr_t)&ring,
        .ctx = cca.out_ctx,
        .cb_token = 0xCAFEBABE02ULL,
        .log_level = 4,
    };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_SET_LOG_CALLBACK](&lca);
    assert(lca.result == OPTIX_SUCCESS && ring.count == 1 && ring.entries[0].cb_token == 0xCAFEBABE02ULL);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0 } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_ENABLED](&ca);
    assert(ca.result == OPTIX_SUCCESS);
    int32_t cache_en = 1;
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&cache_en } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_ENABLED](&ca);
    assert(ca.result == OPTIX_SUCCESS && cache_en == 0);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)"/tmp/cycles_optix_cache" } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_LOCATION](&ca);
    assert(ca.result == OPTIX_SUCCESS);
    char loc_buf[128] = {0};
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)loc_buf, sizeof(loc_buf) } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_LOCATION](&ca);
    assert(ca.result == OPTIX_SUCCESS && strcmp(loc_buf, "/tmp/cycles_optix_cache") == 0);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 32ULL << 20, 256ULL << 20 } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_DATABASE_SIZES](&ca);
    assert(ca.result == OPTIX_SUCCESS);
    size_t lo = 0, hi = 0;
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&lo, (uintptr_t)&hi } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_DATABASE_SIZES](&ca);
    assert(ca.result == OPTIX_SUCCESS && lo == (32ULL << 20) && hi == (256ULL << 20));

    /* 4. Slots 13..24: Modules, Tasks, ProgramGroups, Pipelines */
    OptixModuleCompileOptions mco = {0};
    OptixPipelineCompileOptions pco = {0};
    OptixBuiltinISOptions bis = { .builtinISModuleType = 0x2503 };
    char mod_log[32] = {0};
    size_t mod_log_sz = sizeof(mod_log);
    OptixModule mod1 = NULL, mod2 = NULL, mod_is = NULL;
    OptixTask task1 = NULL;

    ca = (nvoptix_call_args){ .a = {
        cca.out_ctx, (uintptr_t)&mco, (uintptr_t)&pco, (uintptr_t)".version 8.5", 12,
        (uintptr_t)mod_log, (uintptr_t)&mod_log_sz, (uintptr_t)&mod1
    } };
    __wine_unix_call_funcs[NVOPTIX_OP_MODULE_CREATE](&ca);
    assert(ca.result == OPTIX_SUCCESS && mod1 == (OptixModule)(uintptr_t)0xD001ULL && strcmp(mod_log, "ok") == 0);

    ca = (nvoptix_call_args){ .a = {
        cca.out_ctx, (uintptr_t)&mco, (uintptr_t)&pco, (uintptr_t)".version 8.5", 12,
        0, 0, (uintptr_t)&mod2, (uintptr_t)&task1
    } };
    __wine_unix_call_funcs[NVOPTIX_OP_MODULE_CREATE_WITH_TASKS](&ca);
    assert(ca.result == OPTIX_SUCCESS && mod2 == (OptixModule)(uintptr_t)0xD002ULL && task1 != NULL);

    uint32_t n_add = 99;
    ca = (nvoptix_call_args){ .a = { (uintptr_t)task1, 0, 0, (uintptr_t)&n_add } };
    __wine_unix_call_funcs[NVOPTIX_OP_TASK_EXECUTE](&ca);
    assert(ca.result == OPTIX_SUCCESS && n_add == 0);

    int32_t comp_state = 0;
    ca = (nvoptix_call_args){ .a = { (uintptr_t)mod2, (uintptr_t)&comp_state } };
    __wine_unix_call_funcs[NVOPTIX_OP_MODULE_GET_COMPILATION_STATE](&ca);
    assert(ca.result == OPTIX_SUCCESS && comp_state == 0x2364);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&mco, (uintptr_t)&pco, (uintptr_t)&bis, (uintptr_t)&mod_is } };
    __wine_unix_call_funcs[NVOPTIX_OP_BUILTIN_IS_MODULE_GET](&ca);
    assert(ca.result == OPTIX_SUCCESS && mod_is == (OptixModule)(uintptr_t)0xD003ULL);

    OptixProgramGroupDesc pgd = { .kind = 0x2421, .raygen = { mod1, "__raygen__rg" } };
    OptixProgramGroupOptions pgo = {0};
    OptixProgramGroup pg = NULL;
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&pgd, 1, (uintptr_t)&pgo, 0, 0, (uintptr_t)&pg } };
    __wine_unix_call_funcs[NVOPTIX_OP_PROGRAM_GROUP_CREATE](&ca);
    assert(ca.result == OPTIX_SUCCESS && pg == (OptixProgramGroup)(uintptr_t)0xF001ULL);

    OptixPipelineLinkOptions plo = { .maxTraceDepth = 2 };
    OptixPipeline pipe = NULL;
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&pco, (uintptr_t)&plo, (uintptr_t)&pg, 1, 0, 0, (uintptr_t)&pipe } };
    __wine_unix_call_funcs[NVOPTIX_OP_PIPELINE_CREATE](&ca);
    assert(ca.result == OPTIX_SUCCESS && pipe == (OptixPipeline)(uintptr_t)0x1101ULL);

    OptixStackSizes ss = {0};
    ca = (nvoptix_call_args){ .a = { (uintptr_t)pg, (uintptr_t)&ss, (uintptr_t)pipe } };
    __wine_unix_call_funcs[NVOPTIX_OP_PROGRAM_GROUP_GET_STACK_SIZE](&ca);
    assert(ca.result == OPTIX_SUCCESS && ss.cssRG == 256 && ss.cssCH == 512);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)pipe, 0, 0, 2048, 2 } };
    __wine_unix_call_funcs[NVOPTIX_OP_PIPELINE_SET_STACK_SIZE](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    /* 5. Slots 25..38: Accel & Micromaps */
    OptixAccelBuildOptions abo = { .operation = 0x2161 };
    OptixBuildInput bi;
    memset(&bi, 0, sizeof(bi));
    bi.type = 0x2141;
    OptixAccelBufferSizes absz = {0};
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&abo, (uintptr_t)&bi, 1, (uintptr_t)&absz } };
    __wine_unix_call_funcs[NVOPTIX_OP_ACCEL_COMPUTE_MEMORY_USAGE](&ca);
    assert(ca.result == OPTIX_SUCCESS && absz.outputSizeInBytes == 4096);

    OptixTraversableHandle gas = 0, reloc_gas = 0, comp_gas = 0, ptr_trav = 0;
    OptixAccelEmitDesc emit = { .result = 0x70001000ULL, .type = 0x2181 };
    ca = (nvoptix_call_args){ .a = {
        cca.out_ctx, 0, (uintptr_t)&abo, (uintptr_t)&bi, 1,
        0x70002000ULL, 2048, 0x70004000ULL, 4096, (uintptr_t)&gas, (uintptr_t)&emit, 1
    } };
    __wine_unix_call_funcs[NVOPTIX_OP_ACCEL_BUILD](&ca);
    assert(ca.result == OPTIX_SUCCESS && gas == 0x70004001ULL);

    OptixRelocationInfo rinfo = {0};
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, gas, (uintptr_t)&rinfo } };
    __wine_unix_call_funcs[NVOPTIX_OP_ACCEL_GET_RELOCATION_INFO](&ca);
    assert(ca.result == OPTIX_SUCCESS && rinfo.info[1] == 0x87ULL);

    int32_t compat = 0;
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&rinfo, (uintptr_t)&compat } };
    __wine_unix_call_funcs[NVOPTIX_OP_CHECK_RELOCATION_COMPATIBILITY](&ca);
    assert(ca.result == OPTIX_SUCCESS && compat == 1);

    OptixRelocateInput rin = { .type = 0x2141 };
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0, (uintptr_t)&rinfo, (uintptr_t)&rin, 1, 0x70008000ULL, 4096, (uintptr_t)&reloc_gas } };
    __wine_unix_call_funcs[NVOPTIX_OP_ACCEL_RELOCATE](&ca);
    assert(ca.result == OPTIX_SUCCESS && reloc_gas == 0x70008001ULL);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0, gas, 0x7000C000ULL, 2048, (uintptr_t)&comp_gas } };
    __wine_unix_call_funcs[NVOPTIX_OP_ACCEL_COMPACT](&ca);
    assert(ca.result == OPTIX_SUCCESS && comp_gas == 0x7000C003ULL);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0, gas, (uintptr_t)&emit } };
    __wine_unix_call_funcs[NVOPTIX_OP_ACCEL_EMIT_PROPERTY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0x70010000ULL, 0x21C1, (uintptr_t)&ptr_trav } };
    __wine_unix_call_funcs[NVOPTIX_OP_CONVERT_POINTER_TO_TRAVERSABLE_HANDLE](&ca);
    assert(ca.result == OPTIX_SUCCESS && ptr_trav == 0x70010005ULL);

    OptixOpacityMicromapArrayBuildInput omm_in = {0};
    OptixDisplacementMicromapArrayBuildInput dmm_in = {0};
    OptixMicromapBufferSizes mmsz = {0};
    OptixMicromapBuffers mmbuf = { 0x70020000ULL, 1024, 0x70021000ULL, 512 };

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&omm_in, (uintptr_t)&mmsz } };
    __wine_unix_call_funcs[NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_COMPUTE_MEMORY_USAGE](&ca);
    assert(ca.result == OPTIX_SUCCESS && mmsz.outputSizeInBytes == 1024);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0, (uintptr_t)&omm_in, (uintptr_t)&mmbuf } };
    __wine_unix_call_funcs[NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_BUILD](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0x70020000ULL, (uintptr_t)&rinfo } };
    __wine_unix_call_funcs[NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_GET_RELOCATION_INFO](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0, (uintptr_t)&rinfo, 0x70022000ULL, 1024 } };
    __wine_unix_call_funcs[NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_RELOCATE](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)&dmm_in, (uintptr_t)&mmsz } };
    __wine_unix_call_funcs[NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_COMPUTE_MEMORY](&ca);
    assert(ca.result == OPTIX_SUCCESS && mmsz.outputSizeInBytes == 2048);

    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0, (uintptr_t)&dmm_in, (uintptr_t)&mmbuf } };
    __wine_unix_call_funcs[NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_BUILD](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    /* 6. Slots 39..40: SBT & Launch (verifying log callback capture without ctx arg!) */
    uint8_t sbt_hdr[32] = {0};
    ca = (nvoptix_call_args){ .a = { (uintptr_t)pg, (uintptr_t)sbt_hdr } };
    __wine_unix_call_funcs[NVOPTIX_OP_SBT_RECORD_PACK_HEADER](&ca);
    assert(ca.result == OPTIX_SUCCESS && sbt_hdr[0] == 0x5A && sbt_hdr[31] == 0x5A);

    OptixShaderBindingTable sbt = { .raygenRecord = 0x70030000ULL };
    memset(&ring, 0, sizeof(ring));
    ca = (nvoptix_call_args){
        .log_ring_ptr = (uintptr_t)&ring,
        .a = { (uintptr_t)pipe, 0, 0x70040000ULL, 64, (uintptr_t)&sbt, 1920, 1080, 1 },
    };
    __wine_unix_call_funcs[NVOPTIX_OP_LAUNCH](&ca);
    assert(ca.result == OPTIX_SUCCESS && ring.count == 1);
    assert(ring.entries[0].cb_token == 0xCAFEBABE02ULL);
    assert(strcmp(ring.entries[0].tag, "LAUNCH") == 0);

    /* 7. Slots 41..48: Denoiser */
    OptixDenoiserOptions deno = { 1, 1, 0 };
    OptixDenoiser den = NULL, den_user = NULL;
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, 0x2323, (uintptr_t)&deno, (uintptr_t)&den } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_CREATE](&ca);
    assert(ca.result == OPTIX_SUCCESS && den == (OptixDenoiser)(uintptr_t)0x9001ULL);

    OptixDenoiserSizes dsz = {0};
    ca = (nvoptix_call_args){ .a = { (uintptr_t)den, 1920, 1080, (uintptr_t)&dsz } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_COMPUTE_MEMORY_RESOURCES](&ca);
    assert(ca.result == OPTIX_SUCCESS && dsz.stateSizeInBytes == 65536);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)den, 0, 1920, 1080, 0x70050000ULL, 65536, 0x70060000ULL, 16384 } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_SETUP](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    OptixDenoiserParams dparams;
    OptixDenoiserGuideLayer dguide;
    memset(&dparams, 0, sizeof(dparams));
    memset(&dguide, 0, sizeof(dguide));
    OptixDenoiserLayer dlayer = { .input = { .data = 0x70070000ULL, .width = 1920, .height = 1080 } };
    ca = (nvoptix_call_args){ .a = {
        (uintptr_t)den, 0, (uintptr_t)&dparams, 0x70050000ULL, 65536,
        (uintptr_t)&dguide, (uintptr_t)&dlayer, 1, 0, 0, 0x70060000ULL, 16384
    } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_INVOKE](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)den, 0, (uintptr_t)&dlayer.input, 0x70080000ULL, 0x70060000ULL, 2048 } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_COMPUTE_INTENSITY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)den, 0, (uintptr_t)&dlayer.input, 0x70081000ULL, 0x70060000ULL, 4096 } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_COMPUTE_AVERAGE_COLOR](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    uint8_t model_blob[16] = { 1, 2, 3, 4 };
    ca = (nvoptix_call_args){ .a = { cca.out_ctx, (uintptr_t)model_blob, sizeof(model_blob), (uintptr_t)&den_user } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_CREATE_WITH_USER_MODEL](&ca);
    assert(ca.result == OPTIX_SUCCESS && den_user == (OptixDenoiser)(uintptr_t)0x9002ULL);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)den_user } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)den } };
    __wine_unix_call_funcs[NVOPTIX_OP_DENOISER_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    /* 8. Cleanup pipeline, program group, modules, and device context */
    ca = (nvoptix_call_args){ .a = { (uintptr_t)pipe } };
    __wine_unix_call_funcs[NVOPTIX_OP_PIPELINE_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)pg } };
    __wine_unix_call_funcs[NVOPTIX_OP_PROGRAM_GROUP_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)mod_is } };
    __wine_unix_call_funcs[NVOPTIX_OP_MODULE_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)mod2 } };
    __wine_unix_call_funcs[NVOPTIX_OP_MODULE_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    ca = (nvoptix_call_args){ .a = { (uintptr_t)mod1 } };
    __wine_unix_call_funcs[NVOPTIX_OP_MODULE_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS);

    memset(&ring, 0, sizeof(ring));
    ca = (nvoptix_call_args){ .log_ring_ptr = (uintptr_t)&ring, .a = { cca.out_ctx } };
    __wine_unix_call_funcs[NVOPTIX_OP_DEVICE_CONTEXT_DESTROY](&ca);
    assert(ca.result == OPTIX_SUCCESS && ring.count == 1 && strcmp(ring.entries[0].tag, "CTX") == 0);

    puts("PASS nvoptix_unix.c ABI 87 (all 48 slots, struct sizes, dlopen loader, SysV->PE log callback capture)");
    return 0;
}

#endif /* BUILD_MOCK_LIBNVOPTIX */
