/*
 * nvoptix_unix.c — macOS x86_64 Wine Unix-callout proxy for nvoptix.dll.
 *
 * Dynamically loads universal macOS libnvoptix.dylib, negotiates OptiX ABI 87
 * (48 slots, 384 bytes) via optixQueryFunctionTable, intercepts SysV log
 * callbacks into per-call capture rings so zero Win64 callbacks ever cross into
 * SysV code, and forwards all 48 ABI 87 operations.
 */

#include "nvoptix_unix.h"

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

typedef OptixResult (*pfn_optixQueryFunctionTable)(
    int abiId, unsigned int numOptions, void *optionKeys, const void **optionValues,
    void *functionTable, size_t sizeOfFunctionTable);

static pthread_mutex_t             g_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t             g_async_log_mtx = PTHREAD_MUTEX_INITIALIZER;
static void                       *g_dl = NULL;
static pfn_optixQueryFunctionTable g_query_fn = NULL;
static OptixFunctionTable          g_host_tbl;
static bool                        g_tbl_loaded = false;
static nvoptix_log_ring            g_async_log_ring;
static __thread nvoptix_log_ring  *tls_active_ring = NULL;

static void append_log_entry(nvoptix_log_ring *ring, uint64_t tok,
                             uint32_t level, const char *tag, const char *msg) {
    if (!ring) return;
    if (ring->count >= NVOPTIX_LOG_RING_CAP) {
        ring->dropped++;
        return;
    }
    nvoptix_log_entry *e = &ring->entries[ring->count++];
    e->cb_token = tok;
    e->level = level;
    e->pad = 0;
    snprintf(e->tag, sizeof(e->tag), "%s", tag ? tag : "");
    snprintf(e->message, sizeof(e->message), "%s", msg ? msg : "");
}

static void unix_optix_log_cb(uint32_t level, const char *tag, const char *message, void *cbdata) {
    uint64_t tok = (uint64_t)(uintptr_t)cbdata;
    nvoptix_log_ring *ring = tls_active_ring;
    if (ring) {
        append_log_entry(ring, tok, level, tag, message);
        return;
    }
    pthread_mutex_lock(&g_async_log_mtx);
    append_log_entry(&g_async_log_ring, tok, level, tag, message);
    pthread_mutex_unlock(&g_async_log_mtx);
}

static nvoptix_log_ring *enter_log_scope(uint64_t ring_ptr, nvoptix_log_ring **prev_out) {
    *prev_out = tls_active_ring;
    nvoptix_log_ring *r = (nvoptix_log_ring *)(uintptr_t)ring_ptr;
    tls_active_ring = r;
    return r;
}

static void leave_log_scope(nvoptix_log_ring *cur, nvoptix_log_ring *prev) {
    if (cur) {
        pthread_mutex_lock(&g_async_log_mtx);
        if (g_async_log_ring.count > 0) {
            uint32_t n = g_async_log_ring.count;
            if (n > NVOPTIX_LOG_RING_CAP) n = NVOPTIX_LOG_RING_CAP;
            for (uint32_t i = 0; i < n; i++) {
                const nvoptix_log_entry *ae = &g_async_log_ring.entries[i];
                append_log_entry(cur, ae->cb_token, ae->level, ae->tag, ae->message);
            }
            g_async_log_ring.count = 0;
            g_async_log_ring.dropped = 0;
        }
        pthread_mutex_unlock(&g_async_log_mtx);
    }
    tls_active_ring = prev;
}

static void *open_libnvoptix_locked(void) {
    if (g_dl) return g_dl;

    const char *env_optix = getenv("NVGPU_LIBNVOPTIX_PATH");
    if (env_optix && env_optix[0]) {
        g_dl = dlopen(env_optix, RTLD_NOW | RTLD_LOCAL);
        if (g_dl) return g_dl;
    }

    const char *env_cuda = getenv("NVGPU_LIBCUDA_PATH");
    if (env_cuda && env_cuda[0]) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof(dir), "%s", env_cuda);
        char *slash = strrchr(dir, '/');
        if (slash) {
            *slash = '\0';
            char cand[PATH_MAX];
            snprintf(cand, sizeof(cand), "%s/libnvoptix.dylib", dir);
            g_dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            if (g_dl) return g_dl;
        }
    }

    Dl_info dli;
    if (dladdr((const void *)&open_libnvoptix_locked, &dli) && dli.dli_fname) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof(dir), "%s", dli.dli_fname);
        char *slash = strrchr(dir, '/');
        if (slash) {
            *slash = '\0';
            static const char *const k_rel[] = {
                "../../lib/libnvoptix.dylib",
                "../../../nvidia-linux-icd/build/libnvoptix.dylib",
                "../../nvidia-linux-icd/build/libnvoptix.dylib",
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
        "@loader_path/../../lib/libnvoptix.dylib",
        "/Library/Application Support/NVGPU/lib/libnvoptix.dylib",
        "/usr/local/lib/libnvoptix.dylib",
        "libnvoptix.dylib",
    };
    for (size_t i = 0; i < sizeof(k_abs) / sizeof(k_abs[0]); i++) {
        g_dl = dlopen(k_abs[i], RTLD_NOW | RTLD_LOCAL);
        if (g_dl) return g_dl;
    }
    return NULL;
}

static bool ensure_query_fn_locked(void) {
    if (g_query_fn) return true;
    void *h = open_libnvoptix_locked();
    if (!h) return false;
    g_query_fn = (pfn_optixQueryFunctionTable)dlsym(h, "optixQueryFunctionTable");
    return g_query_fn != NULL;
}

static OptixResult ensure_host_table_locked(void) {
    if (g_tbl_loaded) return OPTIX_SUCCESS;
    if (!ensure_query_fn_locked()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;
    memset(&g_host_tbl, 0, sizeof(g_host_tbl));
    OptixResult r = g_query_fn(NVOPTIX_ABI_VERSION, 0, NULL, NULL,
                               &g_host_tbl, sizeof(g_host_tbl));
    if (r == OPTIX_SUCCESS) g_tbl_loaded = true;
    return r;
}

static OptixResult ensure_host_table(void) {
    pthread_mutex_lock(&g_mtx);
    OptixResult r = ensure_host_table_locked();
    pthread_mutex_unlock(&g_mtx);
    return r;
}

/* ---- Opcode 0: optixQueryFunctionTable ---- */
static NTSTATUS op_query_table(void *arg) {
    nvoptix_query_table_args *a = arg;
    a->magic_ack = NVOPTIX_UNIX_MAGIC;

    pthread_mutex_lock(&g_mtx);
    if (!ensure_query_fn_locked()) {
        a->result = OPTIX_ERROR_LIBRARY_NOT_FOUND;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }

    void *keys = (void *)(uintptr_t)a->option_keys;
    const void **vals = (const void **)(uintptr_t)a->option_values;

    if (a->has_table_ptr && a->abi_id == NVOPTIX_ABI_VERSION &&
        a->table_size == sizeof(OptixFunctionTable)) {
        OptixFunctionTable tmp;
        memset(&tmp, 0, sizeof(tmp));
        OptixResult r = g_query_fn(a->abi_id, a->num_options, keys, vals, &tmp, sizeof(tmp));
        if (r == OPTIX_SUCCESS) {
            g_host_tbl = tmp;
            g_tbl_loaded = true;
        }
        a->result = r;
        pthread_mutex_unlock(&g_mtx);
        return STATUS_SUCCESS;
    }

    /* Probe or older/subset table request: forward validation cleanly to libnvoptix.dylib
     * using a temporary Unix buffer so SysV function pointers never enter PE memory. */
    void *probe_buf = NULL;
    if (a->has_table_ptr && a->table_size > 0) {
        if (a->table_size > 65536ULL) {
            a->result = OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH;
            pthread_mutex_unlock(&g_mtx);
            return STATUS_SUCCESS;
        }
        probe_buf = calloc(1, (size_t)a->table_size);
        if (!probe_buf) {
            a->result = OPTIX_ERROR_HOST_OUT_OF_MEMORY;
            pthread_mutex_unlock(&g_mtx);
            return STATUS_SUCCESS;
        }
    }
    OptixResult r = g_query_fn(a->abi_id, a->num_options, keys, vals,
                               probe_buf, (size_t)a->table_size);
    free(probe_buf);
    if (r == OPTIX_SUCCESS && !g_tbl_loaded) {
        (void)ensure_host_table_locked();
    }
    a->result = r;
    pthread_mutex_unlock(&g_mtx);
    return STATUS_SUCCESS;
}

/* ---- Helper macro for log-scoped ABI 87 dispatch ---- */
#define BEGIN_OP(a_ptr, fn_field) \
    nvoptix_call_args *a = (nvoptix_call_args *)(a_ptr); \
    OptixResult _tr = ensure_host_table(); \
    if (_tr != OPTIX_SUCCESS) { a->result = _tr; return STATUS_SUCCESS; } \
    if (!g_host_tbl.fn_field) { a->result = OPTIX_ERROR_NOT_SUPPORTED; return STATUS_SUCCESS; } \
    nvoptix_log_ring *_prev_ring = NULL; \
    nvoptix_log_ring *_cur_ring = enter_log_scope(a->log_ring_ptr, &_prev_ring)

#define END_OP() \
    leave_log_scope(_cur_ring, _prev_ring); \
    return STATUS_SUCCESS

/* 1..2: Error handling */
static NTSTATUS op_get_error_name(void *arg) {
    BEGIN_OP(arg, optixGetErrorName);
    const char *s = g_host_tbl.optixGetErrorName((OptixResult)a->a[0]);
    a->ret_ptr = (uint64_t)(uintptr_t)s;
    a->result = OPTIX_SUCCESS;
    END_OP();
}

static NTSTATUS op_get_error_string(void *arg) {
    BEGIN_OP(arg, optixGetErrorString);
    const char *s = g_host_tbl.optixGetErrorString((OptixResult)a->a[0]);
    a->ret_ptr = (uint64_t)(uintptr_t)s;
    a->result = OPTIX_SUCCESS;
    END_OP();
}

/* 3..12: Device context */
static NTSTATUS op_device_context_create(void *arg) {
    nvoptix_ctx_create_args *a = arg;
    OptixResult tr = ensure_host_table();
    if (tr != OPTIX_SUCCESS) { a->result = tr; return STATUS_SUCCESS; }
    if (!g_host_tbl.optixDeviceContextCreate) {
        a->result = OPTIX_ERROR_NOT_SUPPORTED;
        return STATUS_SUCCESS;
    }

    OptixDeviceContextOptions host_opts;
    memset(&host_opts, 0, sizeof(host_opts));
    const OptixDeviceContextOptions *opts_ptr = NULL;
    if (a->has_options) {
        host_opts.logCallbackFunction = a->has_log_cb ? unix_optix_log_cb : NULL;
        host_opts.logCallbackData = a->has_log_cb ? (void *)(uintptr_t)a->cb_token : NULL;
        host_opts.logCallbackLevel = a->log_level;
        host_opts.validationMode = a->validation_mode;
        opts_ptr = &host_opts;
    }

    nvoptix_log_ring *prev_ring = NULL;
    nvoptix_log_ring *cur_ring = enter_log_scope(a->log_ring_ptr, &prev_ring);
    OptixDeviceContext ctx = NULL;
    a->result = g_host_tbl.optixDeviceContextCreate(
        (CUcontext)(uintptr_t)a->from_ctx, opts_ptr, &ctx);
    if (a->result == OPTIX_SUCCESS) a->out_ctx = (uint64_t)(uintptr_t)ctx;
    leave_log_scope(cur_ring, prev_ring);
    return STATUS_SUCCESS;
}

static NTSTATUS op_device_context_destroy(void *arg) {
    BEGIN_OP(arg, optixDeviceContextDestroy);
    a->result = g_host_tbl.optixDeviceContextDestroy((OptixDeviceContext)(uintptr_t)a->a[0]);
    END_OP();
}

static NTSTATUS op_device_context_get_property(void *arg) {
    BEGIN_OP(arg, optixDeviceContextGetProperty);
    a->result = g_host_tbl.optixDeviceContextGetProperty(
        (OptixDeviceContext)(uintptr_t)a->a[0], (int32_t)a->a[1],
        (void *)(uintptr_t)a->a[2], (size_t)a->a[3]);
    END_OP();
}

static NTSTATUS op_device_context_set_log_callback(void *arg) {
    nvoptix_set_log_cb_args *a = arg;
    OptixResult tr = ensure_host_table();
    if (tr != OPTIX_SUCCESS) { a->result = tr; return STATUS_SUCCESS; }
    if (!g_host_tbl.optixDeviceContextSetLogCallback) {
        a->result = OPTIX_ERROR_NOT_SUPPORTED;
        return STATUS_SUCCESS;
    }

    nvoptix_log_ring *prev_ring = NULL;
    nvoptix_log_ring *cur_ring = enter_log_scope(a->log_ring_ptr, &prev_ring);
    a->result = g_host_tbl.optixDeviceContextSetLogCallback(
        (OptixDeviceContext)(uintptr_t)a->ctx,
        a->has_log_cb ? unix_optix_log_cb : NULL,
        a->has_log_cb ? (void *)(uintptr_t)a->cb_token : NULL,
        a->log_level);
    leave_log_scope(cur_ring, prev_ring);
    return STATUS_SUCCESS;
}

static NTSTATUS op_device_context_set_cache_enabled(void *arg) {
    BEGIN_OP(arg, optixDeviceContextSetCacheEnabled);
    a->result = g_host_tbl.optixDeviceContextSetCacheEnabled(
        (OptixDeviceContext)(uintptr_t)a->a[0], (int32_t)a->a[1]);
    END_OP();
}

static NTSTATUS op_device_context_set_cache_location(void *arg) {
    BEGIN_OP(arg, optixDeviceContextSetCacheLocation);
    a->result = g_host_tbl.optixDeviceContextSetCacheLocation(
        (OptixDeviceContext)(uintptr_t)a->a[0], (const char *)(uintptr_t)a->a[1]);
    END_OP();
}

static NTSTATUS op_device_context_set_cache_database_sizes(void *arg) {
    BEGIN_OP(arg, optixDeviceContextSetCacheDatabaseSizes);
    a->result = g_host_tbl.optixDeviceContextSetCacheDatabaseSizes(
        (OptixDeviceContext)(uintptr_t)a->a[0], (size_t)a->a[1], (size_t)a->a[2]);
    END_OP();
}

static NTSTATUS op_device_context_get_cache_enabled(void *arg) {
    BEGIN_OP(arg, optixDeviceContextGetCacheEnabled);
    a->result = g_host_tbl.optixDeviceContextGetCacheEnabled(
        (OptixDeviceContext)(uintptr_t)a->a[0], (int32_t *)(uintptr_t)a->a[1]);
    END_OP();
}

static NTSTATUS op_device_context_get_cache_location(void *arg) {
    BEGIN_OP(arg, optixDeviceContextGetCacheLocation);
    a->result = g_host_tbl.optixDeviceContextGetCacheLocation(
        (OptixDeviceContext)(uintptr_t)a->a[0], (char *)(uintptr_t)a->a[1], (size_t)a->a[2]);
    END_OP();
}

static NTSTATUS op_device_context_get_cache_database_sizes(void *arg) {
    BEGIN_OP(arg, optixDeviceContextGetCacheDatabaseSizes);
    a->result = g_host_tbl.optixDeviceContextGetCacheDatabaseSizes(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (size_t *)(uintptr_t)a->a[1], (size_t *)(uintptr_t)a->a[2]);
    END_OP();
}

/* 13..17: Modules */
static NTSTATUS op_module_create(void *arg) {
    BEGIN_OP(arg, optixModuleCreate);
    a->result = g_host_tbl.optixModuleCreate(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixModuleCompileOptions *)(uintptr_t)a->a[1],
        (const OptixPipelineCompileOptions *)(uintptr_t)a->a[2],
        (const char *)(uintptr_t)a->a[3], (size_t)a->a[4],
        (char *)(uintptr_t)a->a[5], (size_t *)(uintptr_t)a->a[6],
        (OptixModule *)(uintptr_t)a->a[7]);
    END_OP();
}

static NTSTATUS op_module_create_with_tasks(void *arg) {
    BEGIN_OP(arg, optixModuleCreateWithTasks);
    a->result = g_host_tbl.optixModuleCreateWithTasks(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixModuleCompileOptions *)(uintptr_t)a->a[1],
        (const OptixPipelineCompileOptions *)(uintptr_t)a->a[2],
        (const char *)(uintptr_t)a->a[3], (size_t)a->a[4],
        (char *)(uintptr_t)a->a[5], (size_t *)(uintptr_t)a->a[6],
        (OptixModule *)(uintptr_t)a->a[7], (OptixTask *)(uintptr_t)a->a[8]);
    END_OP();
}

static NTSTATUS op_module_get_compilation_state(void *arg) {
    BEGIN_OP(arg, optixModuleGetCompilationState);
    a->result = g_host_tbl.optixModuleGetCompilationState(
        (OptixModule)(uintptr_t)a->a[0], (int32_t *)(uintptr_t)a->a[1]);
    END_OP();
}

static NTSTATUS op_module_destroy(void *arg) {
    BEGIN_OP(arg, optixModuleDestroy);
    a->result = g_host_tbl.optixModuleDestroy((OptixModule)(uintptr_t)a->a[0]);
    END_OP();
}

static NTSTATUS op_builtin_is_module_get(void *arg) {
    BEGIN_OP(arg, optixBuiltinISModuleGet);
    a->result = g_host_tbl.optixBuiltinISModuleGet(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixModuleCompileOptions *)(uintptr_t)a->a[1],
        (const OptixPipelineCompileOptions *)(uintptr_t)a->a[2],
        (const OptixBuiltinISOptions *)(uintptr_t)a->a[3],
        (OptixModule *)(uintptr_t)a->a[4]);
    END_OP();
}

/* 18: Tasks */
static NTSTATUS op_task_execute(void *arg) {
    BEGIN_OP(arg, optixTaskExecute);
    a->result = g_host_tbl.optixTaskExecute(
        (OptixTask)(uintptr_t)a->a[0],
        (OptixTask *)(uintptr_t)a->a[1],
        (uint32_t)a->a[2],
        (uint32_t *)(uintptr_t)a->a[3]);
    END_OP();
}

/* 19..21: Program groups */
static NTSTATUS op_program_group_create(void *arg) {
    BEGIN_OP(arg, optixProgramGroupCreate);
    a->result = g_host_tbl.optixProgramGroupCreate(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixProgramGroupDesc *)(uintptr_t)a->a[1],
        (uint32_t)a->a[2],
        (const OptixProgramGroupOptions *)(uintptr_t)a->a[3],
        (char *)(uintptr_t)a->a[4], (size_t *)(uintptr_t)a->a[5],
        (OptixProgramGroup *)(uintptr_t)a->a[6]);
    END_OP();
}

static NTSTATUS op_program_group_destroy(void *arg) {
    BEGIN_OP(arg, optixProgramGroupDestroy);
    a->result = g_host_tbl.optixProgramGroupDestroy((OptixProgramGroup)(uintptr_t)a->a[0]);
    END_OP();
}

static NTSTATUS op_program_group_get_stack_size(void *arg) {
    BEGIN_OP(arg, optixProgramGroupGetStackSize);
    a->result = g_host_tbl.optixProgramGroupGetStackSize(
        (OptixProgramGroup)(uintptr_t)a->a[0],
        (OptixStackSizes *)(uintptr_t)a->a[1],
        (OptixPipeline)(uintptr_t)a->a[2]);
    END_OP();
}

/* 22..24: Pipelines */
static NTSTATUS op_pipeline_create(void *arg) {
    BEGIN_OP(arg, optixPipelineCreate);
    a->result = g_host_tbl.optixPipelineCreate(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixPipelineCompileOptions *)(uintptr_t)a->a[1],
        (const OptixPipelineLinkOptions *)(uintptr_t)a->a[2],
        (const OptixProgramGroup *)(uintptr_t)a->a[3],
        (uint32_t)a->a[4],
        (char *)(uintptr_t)a->a[5], (size_t *)(uintptr_t)a->a[6],
        (OptixPipeline *)(uintptr_t)a->a[7]);
    END_OP();
}

static NTSTATUS op_pipeline_destroy(void *arg) {
    BEGIN_OP(arg, optixPipelineDestroy);
    a->result = g_host_tbl.optixPipelineDestroy((OptixPipeline)(uintptr_t)a->a[0]);
    END_OP();
}

static NTSTATUS op_pipeline_set_stack_size(void *arg) {
    BEGIN_OP(arg, optixPipelineSetStackSize);
    a->result = g_host_tbl.optixPipelineSetStackSize(
        (OptixPipeline)(uintptr_t)a->a[0],
        (uint32_t)a->a[1], (uint32_t)a->a[2],
        (uint32_t)a->a[3], (uint32_t)a->a[4]);
    END_OP();
}

/* 25..38: Acceleration structures & Micromaps */
static NTSTATUS op_accel_compute_memory_usage(void *arg) {
    BEGIN_OP(arg, optixAccelComputeMemoryUsage);
    a->result = g_host_tbl.optixAccelComputeMemoryUsage(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixAccelBuildOptions *)(uintptr_t)a->a[1],
        (const OptixBuildInput *)(uintptr_t)a->a[2],
        (uint32_t)a->a[3],
        (OptixAccelBufferSizes *)(uintptr_t)a->a[4]);
    END_OP();
}

static NTSTATUS op_accel_build(void *arg) {
    BEGIN_OP(arg, optixAccelBuild);
    a->result = g_host_tbl.optixAccelBuild(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixAccelBuildOptions *)(uintptr_t)a->a[2],
        (const OptixBuildInput *)(uintptr_t)a->a[3],
        (uint32_t)a->a[4],
        (CUdeviceptr)a->a[5], (size_t)a->a[6],
        (CUdeviceptr)a->a[7], (size_t)a->a[8],
        (OptixTraversableHandle *)(uintptr_t)a->a[9],
        (const OptixAccelEmitDesc *)(uintptr_t)a->a[10],
        (uint32_t)a->a[11]);
    END_OP();
}

static NTSTATUS op_accel_get_relocation_info(void *arg) {
    BEGIN_OP(arg, optixAccelGetRelocationInfo);
    a->result = g_host_tbl.optixAccelGetRelocationInfo(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (OptixTraversableHandle)a->a[1],
        (OptixRelocationInfo *)(uintptr_t)a->a[2]);
    END_OP();
}

static NTSTATUS op_check_relocation_compatibility(void *arg) {
    BEGIN_OP(arg, optixCheckRelocationCompatibility);
    a->result = g_host_tbl.optixCheckRelocationCompatibility(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixRelocationInfo *)(uintptr_t)a->a[1],
        (int32_t *)(uintptr_t)a->a[2]);
    END_OP();
}

static NTSTATUS op_accel_relocate(void *arg) {
    BEGIN_OP(arg, optixAccelRelocate);
    a->result = g_host_tbl.optixAccelRelocate(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixRelocationInfo *)(uintptr_t)a->a[2],
        (const OptixRelocateInput *)(uintptr_t)a->a[3],
        (size_t)a->a[4],
        (CUdeviceptr)a->a[5], (size_t)a->a[6],
        (OptixTraversableHandle *)(uintptr_t)a->a[7]);
    END_OP();
}

static NTSTATUS op_accel_compact(void *arg) {
    BEGIN_OP(arg, optixAccelCompact);
    a->result = g_host_tbl.optixAccelCompact(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (OptixTraversableHandle)a->a[2],
        (CUdeviceptr)a->a[3], (size_t)a->a[4],
        (OptixTraversableHandle *)(uintptr_t)a->a[5]);
    END_OP();
}

static NTSTATUS op_accel_emit_property(void *arg) {
    BEGIN_OP(arg, optixAccelEmitProperty);
    a->result = g_host_tbl.optixAccelEmitProperty(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (OptixTraversableHandle)a->a[2],
        (const OptixAccelEmitDesc *)(uintptr_t)a->a[3]);
    END_OP();
}

static NTSTATUS op_convert_pointer_to_traversable_handle(void *arg) {
    BEGIN_OP(arg, optixConvertPointerToTraversableHandle);
    a->result = g_host_tbl.optixConvertPointerToTraversableHandle(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUdeviceptr)a->a[1], (int32_t)a->a[2],
        (OptixTraversableHandle *)(uintptr_t)a->a[3]);
    END_OP();
}

static NTSTATUS op_opacity_micromap_array_compute_memory_usage(void *arg) {
    BEGIN_OP(arg, optixOpacityMicromapArrayComputeMemoryUsage);
    a->result = g_host_tbl.optixOpacityMicromapArrayComputeMemoryUsage(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixOpacityMicromapArrayBuildInput *)(uintptr_t)a->a[1],
        (OptixMicromapBufferSizes *)(uintptr_t)a->a[2]);
    END_OP();
}

static NTSTATUS op_opacity_micromap_array_build(void *arg) {
    BEGIN_OP(arg, optixOpacityMicromapArrayBuild);
    a->result = g_host_tbl.optixOpacityMicromapArrayBuild(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixOpacityMicromapArrayBuildInput *)(uintptr_t)a->a[2],
        (const OptixMicromapBuffers *)(uintptr_t)a->a[3]);
    END_OP();
}

static NTSTATUS op_opacity_micromap_array_get_relocation_info(void *arg) {
    BEGIN_OP(arg, optixOpacityMicromapArrayGetRelocationInfo);
    a->result = g_host_tbl.optixOpacityMicromapArrayGetRelocationInfo(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUdeviceptr)a->a[1],
        (OptixRelocationInfo *)(uintptr_t)a->a[2]);
    END_OP();
}

static NTSTATUS op_opacity_micromap_array_relocate(void *arg) {
    BEGIN_OP(arg, optixOpacityMicromapArrayRelocate);
    a->result = g_host_tbl.optixOpacityMicromapArrayRelocate(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixRelocationInfo *)(uintptr_t)a->a[2],
        (CUdeviceptr)a->a[3], (size_t)a->a[4]);
    END_OP();
}

static NTSTATUS op_displacement_micromap_array_compute_memory(void *arg) {
    BEGIN_OP(arg, optixDisplacementMicromapArrayComputeMemoryUsage);
    a->result = g_host_tbl.optixDisplacementMicromapArrayComputeMemoryUsage(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const OptixDisplacementMicromapArrayBuildInput *)(uintptr_t)a->a[1],
        (OptixMicromapBufferSizes *)(uintptr_t)a->a[2]);
    END_OP();
}

static NTSTATUS op_displacement_micromap_array_build(void *arg) {
    BEGIN_OP(arg, optixDisplacementMicromapArrayBuild);
    a->result = g_host_tbl.optixDisplacementMicromapArrayBuild(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixDisplacementMicromapArrayBuildInput *)(uintptr_t)a->a[2],
        (const OptixMicromapBuffers *)(uintptr_t)a->a[3]);
    END_OP();
}

/* 39..40: SBT & Launch */
static NTSTATUS op_sbt_record_pack_header(void *arg) {
    BEGIN_OP(arg, optixSbtRecordPackHeader);
    a->result = g_host_tbl.optixSbtRecordPackHeader(
        (OptixProgramGroup)(uintptr_t)a->a[0],
        (void *)(uintptr_t)a->a[1]);
    END_OP();
}

static NTSTATUS op_launch(void *arg) {
    BEGIN_OP(arg, optixLaunch);
    a->result = g_host_tbl.optixLaunch(
        (OptixPipeline)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (CUdeviceptr)a->a[2], (size_t)a->a[3],
        (const OptixShaderBindingTable *)(uintptr_t)a->a[4],
        (uint32_t)a->a[5], (uint32_t)a->a[6], (uint32_t)a->a[7]);
    END_OP();
}

/* 41..48: Denoiser */
static NTSTATUS op_denoiser_create(void *arg) {
    BEGIN_OP(arg, optixDenoiserCreate);
    a->result = g_host_tbl.optixDenoiserCreate(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (int32_t)a->a[1],
        (const OptixDenoiserOptions *)(uintptr_t)a->a[2],
        (OptixDenoiser *)(uintptr_t)a->a[3]);
    END_OP();
}

static NTSTATUS op_denoiser_destroy(void *arg) {
    BEGIN_OP(arg, optixDenoiserDestroy);
    a->result = g_host_tbl.optixDenoiserDestroy((OptixDenoiser)(uintptr_t)a->a[0]);
    END_OP();
}

static NTSTATUS op_denoiser_compute_memory_resources(void *arg) {
    BEGIN_OP(arg, optixDenoiserComputeMemoryResources);
    a->result = g_host_tbl.optixDenoiserComputeMemoryResources(
        (const OptixDenoiser)(uintptr_t)a->a[0],
        (uint32_t)a->a[1], (uint32_t)a->a[2],
        (OptixDenoiserSizes *)(uintptr_t)a->a[3]);
    END_OP();
}

static NTSTATUS op_denoiser_setup(void *arg) {
    BEGIN_OP(arg, optixDenoiserSetup);
    a->result = g_host_tbl.optixDenoiserSetup(
        (OptixDenoiser)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (uint32_t)a->a[2], (uint32_t)a->a[3],
        (CUdeviceptr)a->a[4], (size_t)a->a[5],
        (CUdeviceptr)a->a[6], (size_t)a->a[7]);
    END_OP();
}

static NTSTATUS op_denoiser_invoke(void *arg) {
    BEGIN_OP(arg, optixDenoiserInvoke);
    a->result = g_host_tbl.optixDenoiserInvoke(
        (OptixDenoiser)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixDenoiserParams *)(uintptr_t)a->a[2],
        (CUdeviceptr)a->a[3], (size_t)a->a[4],
        (const OptixDenoiserGuideLayer *)(uintptr_t)a->a[5],
        (const OptixDenoiserLayer *)(uintptr_t)a->a[6],
        (uint32_t)a->a[7], (uint32_t)a->a[8], (uint32_t)a->a[9],
        (CUdeviceptr)a->a[10], (size_t)a->a[11]);
    END_OP();
}

static NTSTATUS op_denoiser_compute_intensity(void *arg) {
    BEGIN_OP(arg, optixDenoiserComputeIntensity);
    a->result = g_host_tbl.optixDenoiserComputeIntensity(
        (OptixDenoiser)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixImage2D *)(uintptr_t)a->a[2],
        (CUdeviceptr)a->a[3], (CUdeviceptr)a->a[4], (size_t)a->a[5]);
    END_OP();
}

static NTSTATUS op_denoiser_compute_average_color(void *arg) {
    BEGIN_OP(arg, optixDenoiserComputeAverageColor);
    a->result = g_host_tbl.optixDenoiserComputeAverageColor(
        (OptixDenoiser)(uintptr_t)a->a[0],
        (CUstream)(uintptr_t)a->a[1],
        (const OptixImage2D *)(uintptr_t)a->a[2],
        (CUdeviceptr)a->a[3], (CUdeviceptr)a->a[4], (size_t)a->a[5]);
    END_OP();
}

static NTSTATUS op_denoiser_create_with_user_model(void *arg) {
    BEGIN_OP(arg, optixDenoiserCreateWithUserModel);
    a->result = g_host_tbl.optixDenoiserCreateWithUserModel(
        (OptixDeviceContext)(uintptr_t)a->a[0],
        (const void *)(uintptr_t)a->a[1],
        (size_t)a->a[2],
        (OptixDenoiser *)(uintptr_t)a->a[3]);
    END_OP();
}

const unixlib_entry_t __wine_unix_call_funcs[NVOPTIX_OP_COUNT] = {
    [NVOPTIX_OP_QUERY_TABLE]                                 = op_query_table,
    [NVOPTIX_OP_GET_ERROR_NAME]                              = op_get_error_name,
    [NVOPTIX_OP_GET_ERROR_STRING]                            = op_get_error_string,
    [NVOPTIX_OP_DEVICE_CONTEXT_CREATE]                       = op_device_context_create,
    [NVOPTIX_OP_DEVICE_CONTEXT_DESTROY]                      = op_device_context_destroy,
    [NVOPTIX_OP_DEVICE_CONTEXT_GET_PROPERTY]                 = op_device_context_get_property,
    [NVOPTIX_OP_DEVICE_CONTEXT_SET_LOG_CALLBACK]             = op_device_context_set_log_callback,
    [NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_ENABLED]            = op_device_context_set_cache_enabled,
    [NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_LOCATION]           = op_device_context_set_cache_location,
    [NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_DATABASE_SIZES]     = op_device_context_set_cache_database_sizes,
    [NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_ENABLED]            = op_device_context_get_cache_enabled,
    [NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_LOCATION]           = op_device_context_get_cache_location,
    [NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_DATABASE_SIZES]     = op_device_context_get_cache_database_sizes,
    [NVOPTIX_OP_MODULE_CREATE]                               = op_module_create,
    [NVOPTIX_OP_MODULE_CREATE_WITH_TASKS]                    = op_module_create_with_tasks,
    [NVOPTIX_OP_MODULE_GET_COMPILATION_STATE]                = op_module_get_compilation_state,
    [NVOPTIX_OP_MODULE_DESTROY]                              = op_module_destroy,
    [NVOPTIX_OP_BUILTIN_IS_MODULE_GET]                       = op_builtin_is_module_get,
    [NVOPTIX_OP_TASK_EXECUTE]                                = op_task_execute,
    [NVOPTIX_OP_PROGRAM_GROUP_CREATE]                        = op_program_group_create,
    [NVOPTIX_OP_PROGRAM_GROUP_DESTROY]                       = op_program_group_destroy,
    [NVOPTIX_OP_PROGRAM_GROUP_GET_STACK_SIZE]                = op_program_group_get_stack_size,
    [NVOPTIX_OP_PIPELINE_CREATE]                             = op_pipeline_create,
    [NVOPTIX_OP_PIPELINE_DESTROY]                            = op_pipeline_destroy,
    [NVOPTIX_OP_PIPELINE_SET_STACK_SIZE]                     = op_pipeline_set_stack_size,
    [NVOPTIX_OP_ACCEL_COMPUTE_MEMORY_USAGE]                  = op_accel_compute_memory_usage,
    [NVOPTIX_OP_ACCEL_BUILD]                                 = op_accel_build,
    [NVOPTIX_OP_ACCEL_GET_RELOCATION_INFO]                   = op_accel_get_relocation_info,
    [NVOPTIX_OP_CHECK_RELOCATION_COMPATIBILITY]              = op_check_relocation_compatibility,
    [NVOPTIX_OP_ACCEL_RELOCATE]                              = op_accel_relocate,
    [NVOPTIX_OP_ACCEL_COMPACT]                               = op_accel_compact,
    [NVOPTIX_OP_ACCEL_EMIT_PROPERTY]                         = op_accel_emit_property,
    [NVOPTIX_OP_CONVERT_POINTER_TO_TRAVERSABLE_HANDLE]       = op_convert_pointer_to_traversable_handle,
    [NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_COMPUTE_MEMORY_USAGE] = op_opacity_micromap_array_compute_memory_usage,
    [NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_BUILD]                = op_opacity_micromap_array_build,
    [NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_GET_RELOCATION_INFO]  = op_opacity_micromap_array_get_relocation_info,
    [NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_RELOCATE]             = op_opacity_micromap_array_relocate,
    [NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_COMPUTE_MEMORY]  = op_displacement_micromap_array_compute_memory,
    [NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_BUILD]           = op_displacement_micromap_array_build,
    [NVOPTIX_OP_SBT_RECORD_PACK_HEADER]                      = op_sbt_record_pack_header,
    [NVOPTIX_OP_LAUNCH]                                      = op_launch,
    [NVOPTIX_OP_DENOISER_CREATE]                             = op_denoiser_create,
    [NVOPTIX_OP_DENOISER_DESTROY]                            = op_denoiser_destroy,
    [NVOPTIX_OP_DENOISER_COMPUTE_MEMORY_RESOURCES]           = op_denoiser_compute_memory_resources,
    [NVOPTIX_OP_DENOISER_SETUP]                              = op_denoiser_setup,
    [NVOPTIX_OP_DENOISER_INVOKE]                             = op_denoiser_invoke,
    [NVOPTIX_OP_DENOISER_COMPUTE_INTENSITY]                  = op_denoiser_compute_intensity,
    [NVOPTIX_OP_DENOISER_COMPUTE_AVERAGE_COLOR]              = op_denoiser_compute_average_color,
    [NVOPTIX_OP_DENOISER_CREATE_WITH_USER_MODEL]             = op_denoiser_create_with_user_model,
};
