/*
 * nvoptix.c — Wine builtin Windows x86_64 NVIDIA OptiX ABI 87 forwarder DLL.
 *
 * Exports optixQueryFunctionTable (WINAPI / MS x64 ABI) and provides 48 MS-ABI
 * function-table thunks that forward over Wine 11's __wine_unix_call_dispatcher
 * into x86_64-unix/nvoptix.so -> libnvoptix.dylib -> nv-vm libnvoptix.so.1.
 *
 * Win64 log callbacks (OptixDeviceContextOptions::logCallbackFunction and
 * optixDeviceContextSetLogCallback) are NEVER passed across the SysV boundary;
 * instead, SysV log messages are captured into a per-call ring buffer and
 * replayed onto the registered Win64 callback in PE space after unix_call.
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nvoptix_unix.h"

/* ---- Wine 11 Unix-callout ABI ---- */
extern IMAGE_DOS_HEADER __ImageBase;

typedef int32_t  NTSTATUS;
typedef uint64_t unixlib_handle_t;
typedef NTSTATUS (WINAPI *pfn_NtQueryVirtualMemory)(
    HANDLE ProcessHandle, PVOID BaseAddress, uint32_t MemoryInformationClass,
    PVOID MemoryInformation, SIZE_T MemoryInformationLength, PSIZE_T ReturnLength);
typedef NTSTATUS (WINAPI *unix_call_dispatcher_t)(
    unixlib_handle_t handle, unsigned int code, void *args);

#define MemoryWineUnixFuncs 1000U

/* Optional nvcuda.dll context-sync hooks for fromContext == NULL */
typedef int (WINAPI *pfn_cuCtxGetCurrent)(CUcontext *pctx);
typedef int (WINAPI *pfn_cuCtxSetCurrent)(CUcontext ctx);

typedef struct PeLogCbEntry {
    uint64_t           token;
    OptixDeviceContext ctx;
    OptixLogCallback   cb;
    void              *cbdata;
    uint32_t           level;
    BOOL               in_use;
} PeLogCbEntry;

#define MAX_OPTIX_CB_ENTRIES 64

static CRITICAL_SECTION       g_lock;
static CRITICAL_SECTION       g_cb_lock;
static BOOL                   g_cs_inited = FALSE;
static DWORD                  g_tls_ring = TLS_OUT_OF_INDEXES;
static unixlib_handle_t       g_unix_handle = 0;
static unix_call_dispatcher_t g_unix_dispatch = NULL;
static PeLogCbEntry           g_cb_entries[MAX_OPTIX_CB_ENTRIES];
static uint64_t               g_next_token = 1;

static BOOL ensure_unix_dispatcher_locked(void) {
    if (g_unix_dispatch && g_unix_handle) return TRUE;
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    if (!ntdll) return FALSE;
    pfn_NtQueryVirtualMemory pNtQVM =
        (pfn_NtQueryVirtualMemory)(void *)GetProcAddress(ntdll, "NtQueryVirtualMemory");
    unix_call_dispatcher_t *pdisp =
        (unix_call_dispatcher_t *)(void *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher");
    if (!pNtQVM || !pdisp || !*pdisp) return FALSE;

    unixlib_handle_t handle = 0;
    NTSTATUS st = pNtQVM((HANDLE)(intptr_t)-1, &__ImageBase, MemoryWineUnixFuncs,
                         &handle, sizeof(handle), NULL);
    if (st != 0 || handle == 0) return FALSE;

    g_unix_handle = handle;
    g_unix_dispatch = *pdisp;
    return TRUE;
}

static BOOL ensure_unix_dispatcher(void) {
    if (g_unix_dispatch && g_unix_handle) return TRUE;
    EnterCriticalSection(&g_lock);
    BOOL ok = ensure_unix_dispatcher_locked();
    LeaveCriticalSection(&g_lock);
    return ok;
}

static nvoptix_log_ring *get_thread_log_ring(void) {
    if (g_tls_ring == TLS_OUT_OF_INDEXES) return NULL;
    nvoptix_log_ring *r = (nvoptix_log_ring *)TlsGetValue(g_tls_ring);
    if (!r) {
        r = (nvoptix_log_ring *)calloc(1, sizeof(*r));
        if (r && !TlsSetValue(g_tls_ring, r)) {
            free(r);
            return NULL;
        }
    }
    if (r) {
        r->count = 0;
        r->dropped = 0;
    }
    return r;
}

static void drain_log_ring(const nvoptix_log_ring *ring) {
    if (!ring || ring->count == 0) return;
    uint32_t n = ring->count;
    if (n > NVOPTIX_LOG_RING_CAP) n = NVOPTIX_LOG_RING_CAP;
    for (uint32_t i = 0; i < n; i++) {
        const nvoptix_log_entry *e = &ring->entries[i];
        OptixLogCallback cb = NULL;
        void *cbdata = NULL;
        uint32_t max_lvl = 0;
        EnterCriticalSection(&g_cb_lock);
        for (size_t j = 0; j < MAX_OPTIX_CB_ENTRIES; j++) {
            if (g_cb_entries[j].in_use && g_cb_entries[j].token == e->cb_token) {
                cb = g_cb_entries[j].cb;
                cbdata = g_cb_entries[j].cbdata;
                max_lvl = g_cb_entries[j].level;
                break;
            }
        }
        LeaveCriticalSection(&g_cb_lock);
        if (cb && max_lvl > 0 && e->level <= max_lvl) {
            cb(e->level, e->tag, e->message, cbdata);
        }
    }
}

static uint64_t alloc_cb_slot(OptixLogCallback cb, void *cbdata, uint32_t level) {
    uint64_t tok = 0;
    EnterCriticalSection(&g_cb_lock);
    for (size_t i = 0; i < MAX_OPTIX_CB_ENTRIES; i++) {
        if (!g_cb_entries[i].in_use) {
            tok = g_next_token++;
            if (tok == 0) tok = g_next_token++;
            g_cb_entries[i] = (PeLogCbEntry){
                .token = tok,
                .ctx = NULL,
                .cb = cb,
                .cbdata = cbdata,
                .level = level,
                .in_use = TRUE,
            };
            break;
        }
    }
    LeaveCriticalSection(&g_cb_lock);
    return tok;
}

static void bind_or_free_cb_slot(uint64_t tok, OptixDeviceContext ctx, BOOL ok) {
    if (!tok) return;
    EnterCriticalSection(&g_cb_lock);
    for (size_t i = 0; i < MAX_OPTIX_CB_ENTRIES; i++) {
        if (g_cb_entries[i].in_use && g_cb_entries[i].token == tok) {
            if (ok && ctx) {
                g_cb_entries[i].ctx = ctx;
            } else {
                memset(&g_cb_entries[i], 0, sizeof(g_cb_entries[i]));
            }
            break;
        }
    }
    LeaveCriticalSection(&g_cb_lock);
}

static uint64_t update_cb_slot(OptixDeviceContext ctx, OptixLogCallback cb,
                               void *cbdata, uint32_t level) {
    uint64_t tok = 0;
    EnterCriticalSection(&g_cb_lock);
    for (size_t i = 0; i < MAX_OPTIX_CB_ENTRIES; i++) {
        if (g_cb_entries[i].in_use && g_cb_entries[i].ctx == ctx) {
            g_cb_entries[i].cb = cb;
            g_cb_entries[i].cbdata = cbdata;
            g_cb_entries[i].level = level;
            tok = g_cb_entries[i].token;
            LeaveCriticalSection(&g_cb_lock);
            return tok;
        }
    }
    if (cb && level > 0) {
        for (size_t i = 0; i < MAX_OPTIX_CB_ENTRIES; i++) {
            if (!g_cb_entries[i].in_use) {
                tok = g_next_token++;
                if (tok == 0) tok = g_next_token++;
                g_cb_entries[i] = (PeLogCbEntry){
                    .token = tok,
                    .ctx = ctx,
                    .cb = cb,
                    .cbdata = cbdata,
                    .level = level,
                    .in_use = TRUE,
                };
                break;
            }
        }
    }
    LeaveCriticalSection(&g_cb_lock);
    return tok;
}

static void remove_cb_slot(OptixDeviceContext ctx) {
    if (!ctx) return;
    EnterCriticalSection(&g_cb_lock);
    for (size_t i = 0; i < MAX_OPTIX_CB_ENTRIES; i++) {
        if (g_cb_entries[i].in_use && g_cb_entries[i].ctx == ctx) {
            memset(&g_cb_entries[i], 0, sizeof(g_cb_entries[i]));
            break;
        }
    }
    LeaveCriticalSection(&g_cb_lock);
}

static OptixResult dispatch_call(unsigned int op, nvoptix_call_args *a) {
    if (!ensure_unix_dispatcher()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;
    nvoptix_log_ring *ring = get_thread_log_ring();
    a->log_ring_ptr = (uint64_t)(uintptr_t)ring;
    NTSTATUS st = g_unix_dispatch(g_unix_handle, op, a);
    if (st != 0) return OPTIX_ERROR_INTERNAL_ERROR;
    drain_log_ring(ring);
    return a->result;
}

static CUcontext sync_nvcuda_current_context(CUcontext fromContext) {
    HMODULE nvcuda = GetModuleHandleA("nvcuda.dll");
    if (!nvcuda) return fromContext;
    pfn_cuCtxGetCurrent pGet = (pfn_cuCtxGetCurrent)(void *)GetProcAddress(nvcuda, "cuCtxGetCurrent");
    pfn_cuCtxSetCurrent pSet = (pfn_cuCtxSetCurrent)(void *)GetProcAddress(nvcuda, "cuCtxSetCurrent");
    if (!pGet || !pSet) return fromContext;
    CUcontext cur = NULL;
    (void)pGet(&cur);
    if (fromContext == NULL) {
        if (cur != NULL) {
            (void)pSet(cur);
            return cur;
        }
        return NULL;
    }
    (void)pSet(fromContext);
    if (cur != NULL && cur != fromContext) {
        (void)pSet(cur);
    }
    return fromContext;
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved) {
    (void)hinst;
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        g_tls_ring = TlsAlloc();
        if (g_tls_ring == TLS_OUT_OF_INDEXES) return FALSE;
        InitializeCriticalSection(&g_lock);
        InitializeCriticalSection(&g_cb_lock);
        g_cs_inited = TRUE;
    } else if (reason == DLL_THREAD_DETACH || reason == DLL_PROCESS_DETACH) {
        if (g_tls_ring != TLS_OUT_OF_INDEXES) {
            void *r = TlsGetValue(g_tls_ring);
            if (r) {
                free(r);
                TlsSetValue(g_tls_ring, NULL);
            }
            if (reason == DLL_PROCESS_DETACH) {
                TlsFree(g_tls_ring);
                g_tls_ring = TLS_OUT_OF_INDEXES;
            }
        }
        if (reason == DLL_PROCESS_DETACH && g_cs_inited) {
            DeleteCriticalSection(&g_cb_lock);
            DeleteCriticalSection(&g_lock);
            g_cs_inited = FALSE;
        }
    }
    return TRUE;
}

/* ---- Local fallback error strings ---- */
static const char *fallback_err_name(OptixResult r) {
    switch (r) {
    case OPTIX_SUCCESS:                            return "OPTIX_SUCCESS";
    case OPTIX_ERROR_INVALID_VALUE:                return "OPTIX_ERROR_INVALID_VALUE";
    case OPTIX_ERROR_HOST_OUT_OF_MEMORY:           return "OPTIX_ERROR_HOST_OUT_OF_MEMORY";
    case OPTIX_ERROR_INVALID_OPERATION:            return "OPTIX_ERROR_INVALID_OPERATION";
    case OPTIX_ERROR_LAUNCH_FAILURE:               return "OPTIX_ERROR_LAUNCH_FAILURE";
    case OPTIX_ERROR_INVALID_DEVICE_CONTEXT:       return "OPTIX_ERROR_INVALID_DEVICE_CONTEXT";
    case OPTIX_ERROR_CUDA_NOT_INITIALIZED:         return "OPTIX_ERROR_CUDA_NOT_INITIALIZED";
    case OPTIX_ERROR_INVALID_INPUT:                return "OPTIX_ERROR_INVALID_INPUT";
    case OPTIX_ERROR_PIPELINE_LINK_ERROR:          return "OPTIX_ERROR_PIPELINE_LINK_ERROR";
    case OPTIX_ERROR_NOT_SUPPORTED:                return "OPTIX_ERROR_NOT_SUPPORTED";
    case OPTIX_ERROR_UNSUPPORTED_ABI_VERSION:      return "OPTIX_ERROR_UNSUPPORTED_ABI_VERSION";
    case OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH: return "OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH";
    case OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS:return "OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS";
    case OPTIX_ERROR_LIBRARY_NOT_FOUND:            return "OPTIX_ERROR_LIBRARY_NOT_FOUND";
    case OPTIX_ERROR_DEVICE_OUT_OF_MEMORY:         return "OPTIX_ERROR_DEVICE_OUT_OF_MEMORY";
    case OPTIX_ERROR_CUDA_ERROR:                   return "OPTIX_ERROR_CUDA_ERROR";
    case OPTIX_ERROR_INTERNAL_ERROR:               return "OPTIX_ERROR_INTERNAL_ERROR";
    default:                                       return "OPTIX_ERROR_UNKNOWN";
    }
}

/* ---- 48 WINAPI (MS x64 ABI) OptiX ABI 87 Thunks ---- */

static const char *WINAPI pe_optixGetErrorName(OptixResult result) {
    nvoptix_call_args a = { 0 };
    a.a[0] = (uint64_t)(int64_t)result;
    if (dispatch_call(NVOPTIX_OP_GET_ERROR_NAME, &a) == OPTIX_SUCCESS && a.ret_ptr != 0)
        return (const char *)(uintptr_t)a.ret_ptr;
    return fallback_err_name(result);
}

static const char *WINAPI pe_optixGetErrorString(OptixResult result) {
    nvoptix_call_args a = { 0 };
    a.a[0] = (uint64_t)(int64_t)result;
    if (dispatch_call(NVOPTIX_OP_GET_ERROR_STRING, &a) == OPTIX_SUCCESS && a.ret_ptr != 0)
        return (const char *)(uintptr_t)a.ret_ptr;
    return fallback_err_name(result);
}

static OptixResult WINAPI pe_optixDeviceContextCreate(
    CUcontext fromContext, const OptixDeviceContextOptions *options, OptixDeviceContext *context) {
    if (!context) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_unix_dispatcher()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    CUcontext synced_ctx = sync_nvcuda_current_context(fromContext);
    uint64_t tok = 0;
    uint32_t has_cb = 0;
    int32_t lvl = 0;
    uint32_t val_mode = 0;
    if (options) {
        lvl = options->logCallbackLevel;
        val_mode = options->validationMode;
        if (options->logCallbackFunction && lvl > 0) {
            tok = alloc_cb_slot(options->logCallbackFunction, options->logCallbackData, (uint32_t)lvl);
            has_cb = (tok != 0) ? 1U : 0U;
        }
    }

    nvoptix_log_ring *ring = get_thread_log_ring();
    nvoptix_ctx_create_args a = {
        .has_options = options ? 1U : 0U,
        .log_ring_ptr = (uint64_t)(uintptr_t)ring,
        .from_ctx = (uint64_t)(uintptr_t)synced_ctx,
        .has_log_cb = has_cb,
        .log_level = lvl,
        .validation_mode = val_mode,
        .cb_token = tok,
    };
    NTSTATUS st = g_unix_dispatch(g_unix_handle, NVOPTIX_OP_DEVICE_CONTEXT_CREATE, &a);
    if (st != 0) {
        bind_or_free_cb_slot(tok, NULL, FALSE);
        return OPTIX_ERROR_INTERNAL_ERROR;
    }

    OptixDeviceContext out = (OptixDeviceContext)(uintptr_t)a.out_ctx;
    if (a.result == OPTIX_SUCCESS) {
        *context = out;
        bind_or_free_cb_slot(tok, out, TRUE);
        drain_log_ring(ring);
    } else {
        drain_log_ring(ring);
        bind_or_free_cb_slot(tok, NULL, FALSE);
    }
    return a.result;
}

static OptixResult WINAPI pe_optixDeviceContextDestroy(OptixDeviceContext context) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)context } };
    OptixResult r = dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_DESTROY, &a);
    if (r == OPTIX_SUCCESS) remove_cb_slot(context);
    return r;
}

static OptixResult WINAPI pe_optixDeviceContextGetProperty(
    OptixDeviceContext context, int32_t property, void *value, size_t sizeInBytes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(int64_t)property,
        (uint64_t)(uintptr_t)value, (uint64_t)sizeInBytes
    } };
    return dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_GET_PROPERTY, &a);
}

static OptixResult WINAPI pe_optixDeviceContextSetLogCallback(
    OptixDeviceContext context, OptixLogCallback callbackFunction, void *callbackData, uint32_t callbackLevel) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!ensure_unix_dispatcher()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    uint64_t tok = update_cb_slot(context, callbackFunction, callbackData, callbackLevel);
    nvoptix_log_ring *ring = get_thread_log_ring();
    nvoptix_set_log_cb_args a = {
        .has_log_cb = (callbackFunction != NULL && callbackLevel > 0 && tok != 0) ? 1U : 0U,
        .log_ring_ptr = (uint64_t)(uintptr_t)ring,
        .ctx = (uint64_t)(uintptr_t)context,
        .cb_token = tok,
        .log_level = callbackLevel,
    };
    NTSTATUS st = g_unix_dispatch(g_unix_handle, NVOPTIX_OP_DEVICE_CONTEXT_SET_LOG_CALLBACK, &a);
    if (st != 0) return OPTIX_ERROR_INTERNAL_ERROR;
    drain_log_ring(ring);
    return a.result;
}

static OptixResult WINAPI pe_optixDeviceContextSetCacheEnabled(OptixDeviceContext context, int32_t enabled) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)context, (uint64_t)(int64_t)enabled } };
    return dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_ENABLED, &a);
}

static OptixResult WINAPI pe_optixDeviceContextSetCacheLocation(OptixDeviceContext context, const char *location) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)location } };
    return dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_LOCATION, &a);
}

static OptixResult WINAPI pe_optixDeviceContextSetCacheDatabaseSizes(
    OptixDeviceContext context, size_t lowWaterMark, size_t highWaterMark) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)lowWaterMark, (uint64_t)highWaterMark
    } };
    return dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_SET_CACHE_DATABASE_SIZES, &a);
}

static OptixResult WINAPI pe_optixDeviceContextGetCacheEnabled(OptixDeviceContext context, int32_t *enabled) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)enabled } };
    return dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_ENABLED, &a);
}

static OptixResult WINAPI pe_optixDeviceContextGetCacheLocation(
    OptixDeviceContext context, char *location, size_t locationSize) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)location, (uint64_t)locationSize
    } };
    return dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_LOCATION, &a);
}

static OptixResult WINAPI pe_optixDeviceContextGetCacheDatabaseSizes(
    OptixDeviceContext context, size_t *lowWaterMark, size_t *highWaterMark) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)lowWaterMark, (uint64_t)(uintptr_t)highWaterMark
    } };
    return dispatch_call(NVOPTIX_OP_DEVICE_CONTEXT_GET_CACHE_DATABASE_SIZES, &a);
}

static OptixResult WINAPI pe_optixModuleCreate(
    OptixDeviceContext context, const OptixModuleCompileOptions *moduleCompileOptions,
    const OptixPipelineCompileOptions *pipelineCompileOptions, const char *input, size_t inputSize,
    char *logString, size_t *logStringSize, OptixModule *module) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)moduleCompileOptions,
        (uint64_t)(uintptr_t)pipelineCompileOptions, (uint64_t)(uintptr_t)input,
        (uint64_t)inputSize, (uint64_t)(uintptr_t)logString,
        (uint64_t)(uintptr_t)logStringSize, (uint64_t)(uintptr_t)module
    } };
    return dispatch_call(NVOPTIX_OP_MODULE_CREATE, &a);
}

static OptixResult WINAPI pe_optixModuleCreateWithTasks(
    OptixDeviceContext context, const OptixModuleCompileOptions *moduleCompileOptions,
    const OptixPipelineCompileOptions *pipelineCompileOptions, const char *input, size_t inputSize,
    char *logString, size_t *logStringSize, OptixModule *module, OptixTask *firstTask) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)moduleCompileOptions,
        (uint64_t)(uintptr_t)pipelineCompileOptions, (uint64_t)(uintptr_t)input,
        (uint64_t)inputSize, (uint64_t)(uintptr_t)logString,
        (uint64_t)(uintptr_t)logStringSize, (uint64_t)(uintptr_t)module,
        (uint64_t)(uintptr_t)firstTask
    } };
    return dispatch_call(NVOPTIX_OP_MODULE_CREATE_WITH_TASKS, &a);
}

static OptixResult WINAPI pe_optixModuleGetCompilationState(OptixModule module, int32_t *state) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)module, (uint64_t)(uintptr_t)state } };
    return dispatch_call(NVOPTIX_OP_MODULE_GET_COMPILATION_STATE, &a);
}

static OptixResult WINAPI pe_optixModuleDestroy(OptixModule module) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)module } };
    return dispatch_call(NVOPTIX_OP_MODULE_DESTROY, &a);
}

static OptixResult WINAPI pe_optixBuiltinISModuleGet(
    OptixDeviceContext context, const OptixModuleCompileOptions *moduleCompileOptions,
    const OptixPipelineCompileOptions *pipelineCompileOptions, const OptixBuiltinISOptions *builtinISOptions,
    OptixModule *builtinModule) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)moduleCompileOptions,
        (uint64_t)(uintptr_t)pipelineCompileOptions, (uint64_t)(uintptr_t)builtinISOptions,
        (uint64_t)(uintptr_t)builtinModule
    } };
    return dispatch_call(NVOPTIX_OP_BUILTIN_IS_MODULE_GET, &a);
}

static OptixResult WINAPI pe_optixTaskExecute(
    OptixTask task, OptixTask *additionalTasks, uint32_t maxNumAdditionalTasks,
    uint32_t *numAdditionalTasksCreated) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)task, (uint64_t)(uintptr_t)additionalTasks,
        (uint64_t)maxNumAdditionalTasks, (uint64_t)(uintptr_t)numAdditionalTasksCreated
    } };
    return dispatch_call(NVOPTIX_OP_TASK_EXECUTE, &a);
}

static OptixResult WINAPI pe_optixProgramGroupCreate(
    OptixDeviceContext context, const OptixProgramGroupDesc *programDescriptions, uint32_t numProgramGroups,
    const OptixProgramGroupOptions *options, char *logString, size_t *logStringSize,
    OptixProgramGroup *programGroups) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)programDescriptions,
        (uint64_t)numProgramGroups, (uint64_t)(uintptr_t)options,
        (uint64_t)(uintptr_t)logString, (uint64_t)(uintptr_t)logStringSize,
        (uint64_t)(uintptr_t)programGroups
    } };
    return dispatch_call(NVOPTIX_OP_PROGRAM_GROUP_CREATE, &a);
}

static OptixResult WINAPI pe_optixProgramGroupDestroy(OptixProgramGroup programGroup) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)programGroup } };
    return dispatch_call(NVOPTIX_OP_PROGRAM_GROUP_DESTROY, &a);
}

static OptixResult WINAPI pe_optixProgramGroupGetStackSize(
    OptixProgramGroup programGroup, OptixStackSizes *stackSizes, OptixPipeline pipeline) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)programGroup, (uint64_t)(uintptr_t)stackSizes, (uint64_t)(uintptr_t)pipeline
    } };
    return dispatch_call(NVOPTIX_OP_PROGRAM_GROUP_GET_STACK_SIZE, &a);
}

static OptixResult WINAPI pe_optixPipelineCreate(
    OptixDeviceContext context, const OptixPipelineCompileOptions *pipelineCompileOptions,
    const OptixPipelineLinkOptions *pipelineLinkOptions, const OptixProgramGroup *programGroups,
    uint32_t numProgramGroups, char *logString, size_t *logStringSize, OptixPipeline *pipeline) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)pipelineCompileOptions,
        (uint64_t)(uintptr_t)pipelineLinkOptions, (uint64_t)(uintptr_t)programGroups,
        (uint64_t)numProgramGroups, (uint64_t)(uintptr_t)logString,
        (uint64_t)(uintptr_t)logStringSize, (uint64_t)(uintptr_t)pipeline
    } };
    return dispatch_call(NVOPTIX_OP_PIPELINE_CREATE, &a);
}

static OptixResult WINAPI pe_optixPipelineDestroy(OptixPipeline pipeline) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)pipeline } };
    return dispatch_call(NVOPTIX_OP_PIPELINE_DESTROY, &a);
}

static OptixResult WINAPI pe_optixPipelineSetStackSize(
    OptixPipeline pipeline, uint32_t directCallableStackSizeFromTraversal,
    uint32_t directCallableStackSizeFromState, uint32_t continuationStackSize,
    uint32_t maxTraversableGraphDepth) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)pipeline, (uint64_t)directCallableStackSizeFromTraversal,
        (uint64_t)directCallableStackSizeFromState, (uint64_t)continuationStackSize,
        (uint64_t)maxTraversableGraphDepth
    } };
    return dispatch_call(NVOPTIX_OP_PIPELINE_SET_STACK_SIZE, &a);
}

static OptixResult WINAPI pe_optixAccelComputeMemoryUsage(
    OptixDeviceContext context, const OptixAccelBuildOptions *accelOptions,
    const OptixBuildInput *buildInputs, uint32_t numBuildInputs, OptixAccelBufferSizes *bufferSizes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)accelOptions,
        (uint64_t)(uintptr_t)buildInputs, (uint64_t)numBuildInputs,
        (uint64_t)(uintptr_t)bufferSizes
    } };
    return dispatch_call(NVOPTIX_OP_ACCEL_COMPUTE_MEMORY_USAGE, &a);
}

static OptixResult WINAPI pe_optixAccelBuild(
    OptixDeviceContext context, CUstream stream, const OptixAccelBuildOptions *accelOptions,
    const OptixBuildInput *buildInputs, uint32_t numBuildInputs, CUdeviceptr tempBuffer,
    size_t tempBufferSizeInBytes, CUdeviceptr outputBuffer, size_t outputBufferSizeInBytes,
    OptixTraversableHandle *outputHandle, const OptixAccelEmitDesc *emittedProperties,
    uint32_t numEmittedProperties) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)accelOptions, (uint64_t)(uintptr_t)buildInputs,
        (uint64_t)numBuildInputs, tempBuffer,
        (uint64_t)tempBufferSizeInBytes, outputBuffer,
        (uint64_t)outputBufferSizeInBytes, (uint64_t)(uintptr_t)outputHandle,
        (uint64_t)(uintptr_t)emittedProperties, (uint64_t)numEmittedProperties
    } };
    return dispatch_call(NVOPTIX_OP_ACCEL_BUILD, &a);
}

static OptixResult WINAPI pe_optixAccelGetRelocationInfo(
    OptixDeviceContext context, OptixTraversableHandle handle, OptixRelocationInfo *info) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, handle, (uint64_t)(uintptr_t)info
    } };
    return dispatch_call(NVOPTIX_OP_ACCEL_GET_RELOCATION_INFO, &a);
}

static OptixResult WINAPI pe_optixCheckRelocationCompatibility(
    OptixDeviceContext context, const OptixRelocationInfo *info, int32_t *compatible) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)info, (uint64_t)(uintptr_t)compatible
    } };
    return dispatch_call(NVOPTIX_OP_CHECK_RELOCATION_COMPATIBILITY, &a);
}

static OptixResult WINAPI pe_optixAccelRelocate(
    OptixDeviceContext context, CUstream stream, const OptixRelocationInfo *info,
    const OptixRelocateInput *relocateInputs, size_t numRelocateInputs, CUdeviceptr targetAccel,
    size_t targetAccelSizeInBytes, OptixTraversableHandle *targetHandle) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)info, (uint64_t)(uintptr_t)relocateInputs,
        (uint64_t)numRelocateInputs, targetAccel,
        (uint64_t)targetAccelSizeInBytes, (uint64_t)(uintptr_t)targetHandle
    } };
    return dispatch_call(NVOPTIX_OP_ACCEL_RELOCATE, &a);
}

static OptixResult WINAPI pe_optixAccelCompact(
    OptixDeviceContext context, CUstream stream, OptixTraversableHandle inputHandle,
    CUdeviceptr outputBuffer, size_t outputBufferSizeInBytes, OptixTraversableHandle *outputHandle) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)stream,
        inputHandle, outputBuffer,
        (uint64_t)outputBufferSizeInBytes, (uint64_t)(uintptr_t)outputHandle
    } };
    return dispatch_call(NVOPTIX_OP_ACCEL_COMPACT, &a);
}

static OptixResult WINAPI pe_optixAccelEmitProperty(
    OptixDeviceContext context, CUstream stream, OptixTraversableHandle handle,
    const OptixAccelEmitDesc *emittedProperty) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)stream,
        handle, (uint64_t)(uintptr_t)emittedProperty
    } };
    return dispatch_call(NVOPTIX_OP_ACCEL_EMIT_PROPERTY, &a);
}

static OptixResult WINAPI pe_optixConvertPointerToTraversableHandle(
    OptixDeviceContext onDevice, CUdeviceptr pointer, int32_t traversableType,
    OptixTraversableHandle *traversableHandle) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)onDevice, pointer,
        (uint64_t)(int64_t)traversableType, (uint64_t)(uintptr_t)traversableHandle
    } };
    return dispatch_call(NVOPTIX_OP_CONVERT_POINTER_TO_TRAVERSABLE_HANDLE, &a);
}

static OptixResult WINAPI pe_optixOpacityMicromapArrayComputeMemoryUsage(
    OptixDeviceContext context, const OptixOpacityMicromapArrayBuildInput *buildInput,
    OptixMicromapBufferSizes *bufferSizes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)buildInput, (uint64_t)(uintptr_t)bufferSizes
    } };
    return dispatch_call(NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_COMPUTE_MEMORY_USAGE, &a);
}

static OptixResult WINAPI pe_optixOpacityMicromapArrayBuild(
    OptixDeviceContext context, CUstream stream, const OptixOpacityMicromapArrayBuildInput *buildInput,
    const OptixMicromapBuffers *buffers) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)buildInput, (uint64_t)(uintptr_t)buffers
    } };
    return dispatch_call(NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_BUILD, &a);
}

static OptixResult WINAPI pe_optixOpacityMicromapArrayGetRelocationInfo(
    OptixDeviceContext context, CUdeviceptr opacityMicromapArray, OptixRelocationInfo *info) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, opacityMicromapArray, (uint64_t)(uintptr_t)info
    } };
    return dispatch_call(NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_GET_RELOCATION_INFO, &a);
}

static OptixResult WINAPI pe_optixOpacityMicromapArrayRelocate(
    OptixDeviceContext context, CUstream stream, const OptixRelocationInfo *info,
    CUdeviceptr targetOpacityMicromapArray, size_t targetOpacityMicromapArraySizeInBytes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)info, targetOpacityMicromapArray,
        (uint64_t)targetOpacityMicromapArraySizeInBytes
    } };
    return dispatch_call(NVOPTIX_OP_OPACITY_MICROMAP_ARRAY_RELOCATE, &a);
}

static OptixResult WINAPI pe_optixDisplacementMicromapArrayComputeMemoryUsage(
    OptixDeviceContext context, const OptixDisplacementMicromapArrayBuildInput *buildInput,
    OptixMicromapBufferSizes *bufferSizes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)buildInput, (uint64_t)(uintptr_t)bufferSizes
    } };
    return dispatch_call(NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_COMPUTE_MEMORY, &a);
}

static OptixResult WINAPI pe_optixDisplacementMicromapArrayBuild(
    OptixDeviceContext context, CUstream stream, const OptixDisplacementMicromapArrayBuildInput *buildInput,
    const OptixMicromapBuffers *buffers) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)buildInput, (uint64_t)(uintptr_t)buffers
    } };
    return dispatch_call(NVOPTIX_OP_DISPLACEMENT_MICROMAP_ARRAY_BUILD, &a);
}

static OptixResult WINAPI pe_optixSbtRecordPackHeader(
    OptixProgramGroup programGroup, void *sbtRecordHeaderHostPointer) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)programGroup, (uint64_t)(uintptr_t)sbtRecordHeaderHostPointer
    } };
    return dispatch_call(NVOPTIX_OP_SBT_RECORD_PACK_HEADER, &a);
}

static OptixResult WINAPI pe_optixLaunch(
    OptixPipeline pipeline, CUstream stream, CUdeviceptr pipelineParams, size_t pipelineParamsSize,
    const OptixShaderBindingTable *sbt, uint32_t width, uint32_t height, uint32_t depth) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)pipeline, (uint64_t)(uintptr_t)stream,
        pipelineParams, (uint64_t)pipelineParamsSize,
        (uint64_t)(uintptr_t)sbt, (uint64_t)width,
        (uint64_t)height, (uint64_t)depth
    } };
    return dispatch_call(NVOPTIX_OP_LAUNCH, &a);
}

static OptixResult WINAPI pe_optixDenoiserCreate(
    OptixDeviceContext context, int32_t modelKind, const OptixDenoiserOptions *options,
    OptixDenoiser *returnHandle) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(int64_t)modelKind,
        (uint64_t)(uintptr_t)options, (uint64_t)(uintptr_t)returnHandle
    } };
    return dispatch_call(NVOPTIX_OP_DENOISER_CREATE, &a);
}

static OptixResult WINAPI pe_optixDenoiserDestroy(OptixDenoiser handle) {
    nvoptix_call_args a = { .a = { (uint64_t)(uintptr_t)handle } };
    return dispatch_call(NVOPTIX_OP_DENOISER_DESTROY, &a);
}

static OptixResult WINAPI pe_optixDenoiserComputeMemoryResources(
    const OptixDenoiser handle, uint32_t maximumInputWidth, uint32_t maximumInputHeight,
    OptixDenoiserSizes *returnSizes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)handle, (uint64_t)maximumInputWidth,
        (uint64_t)maximumInputHeight, (uint64_t)(uintptr_t)returnSizes
    } };
    return dispatch_call(NVOPTIX_OP_DENOISER_COMPUTE_MEMORY_RESOURCES, &a);
}

static OptixResult WINAPI pe_optixDenoiserSetup(
    OptixDenoiser denoiser, CUstream stream, uint32_t inputWidth, uint32_t inputHeight,
    CUdeviceptr state, size_t stateSizeInBytes, CUdeviceptr scratch, size_t scratchSizeInBytes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)denoiser, (uint64_t)(uintptr_t)stream,
        (uint64_t)inputWidth, (uint64_t)inputHeight,
        state, (uint64_t)stateSizeInBytes,
        scratch, (uint64_t)scratchSizeInBytes
    } };
    return dispatch_call(NVOPTIX_OP_DENOISER_SETUP, &a);
}

static OptixResult WINAPI pe_optixDenoiserInvoke(
    OptixDenoiser denoiser, CUstream stream, const OptixDenoiserParams *params,
    CUdeviceptr denoiserState, size_t denoiserStateSizeInBytes,
    const OptixDenoiserGuideLayer *guideLayer, const OptixDenoiserLayer *layers,
    uint32_t numLayers, uint32_t inputOffsetX, uint32_t inputOffsetY,
    CUdeviceptr scratch, size_t scratchSizeInBytes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)denoiser, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)params, denoiserState,
        (uint64_t)denoiserStateSizeInBytes, (uint64_t)(uintptr_t)guideLayer,
        (uint64_t)(uintptr_t)layers, (uint64_t)numLayers,
        (uint64_t)inputOffsetX, (uint64_t)inputOffsetY,
        scratch, (uint64_t)scratchSizeInBytes
    } };
    return dispatch_call(NVOPTIX_OP_DENOISER_INVOKE, &a);
}

static OptixResult WINAPI pe_optixDenoiserComputeIntensity(
    OptixDenoiser handle, CUstream stream, const OptixImage2D *inputImage,
    CUdeviceptr outputIntensity, CUdeviceptr scratch, size_t scratchSizeInBytes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)handle, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)inputImage, outputIntensity,
        scratch, (uint64_t)scratchSizeInBytes
    } };
    return dispatch_call(NVOPTIX_OP_DENOISER_COMPUTE_INTENSITY, &a);
}

static OptixResult WINAPI pe_optixDenoiserComputeAverageColor(
    OptixDenoiser handle, CUstream stream, const OptixImage2D *inputImage,
    CUdeviceptr outputAverageColor, CUdeviceptr scratch, size_t scratchSizeInBytes) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)handle, (uint64_t)(uintptr_t)stream,
        (uint64_t)(uintptr_t)inputImage, outputAverageColor,
        scratch, (uint64_t)scratchSizeInBytes
    } };
    return dispatch_call(NVOPTIX_OP_DENOISER_COMPUTE_AVERAGE_COLOR, &a);
}

static OptixResult WINAPI pe_optixDenoiserCreateWithUserModel(
    OptixDeviceContext context, const void *data, size_t dataSizeInBytes, OptixDenoiser *returnHandle) {
    nvoptix_call_args a = { .a = {
        (uint64_t)(uintptr_t)context, (uint64_t)(uintptr_t)data,
        (uint64_t)dataSizeInBytes, (uint64_t)(uintptr_t)returnHandle
    } };
    return dispatch_call(NVOPTIX_OP_DENOISER_CREATE_WITH_USER_MODEL, &a);
}

static OptixResult WINAPI pe_optixUnsupportedStub(void) {
    return OPTIX_ERROR_NOT_SUPPORTED;
}

static const OptixFunctionTable g_pe_tbl = {
    .optixGetErrorName                                  = pe_optixGetErrorName,
    .optixGetErrorString                                = pe_optixGetErrorString,
    .optixDeviceContextCreate                           = pe_optixDeviceContextCreate,
    .optixDeviceContextDestroy                          = pe_optixDeviceContextDestroy,
    .optixDeviceContextGetProperty                      = pe_optixDeviceContextGetProperty,
    .optixDeviceContextSetLogCallback                   = pe_optixDeviceContextSetLogCallback,
    .optixDeviceContextSetCacheEnabled                  = pe_optixDeviceContextSetCacheEnabled,
    .optixDeviceContextSetCacheLocation                 = pe_optixDeviceContextSetCacheLocation,
    .optixDeviceContextSetCacheDatabaseSizes            = pe_optixDeviceContextSetCacheDatabaseSizes,
    .optixDeviceContextGetCacheEnabled                  = pe_optixDeviceContextGetCacheEnabled,
    .optixDeviceContextGetCacheLocation                 = pe_optixDeviceContextGetCacheLocation,
    .optixDeviceContextGetCacheDatabaseSizes            = pe_optixDeviceContextGetCacheDatabaseSizes,
    .optixModuleCreate                                  = pe_optixModuleCreate,
    .optixModuleCreateWithTasks                         = pe_optixModuleCreateWithTasks,
    .optixModuleGetCompilationState                     = pe_optixModuleGetCompilationState,
    .optixModuleDestroy                                 = pe_optixModuleDestroy,
    .optixBuiltinISModuleGet                            = pe_optixBuiltinISModuleGet,
    .optixTaskExecute                                   = pe_optixTaskExecute,
    .optixProgramGroupCreate                            = pe_optixProgramGroupCreate,
    .optixProgramGroupDestroy                           = pe_optixProgramGroupDestroy,
    .optixProgramGroupGetStackSize                      = pe_optixProgramGroupGetStackSize,
    .optixPipelineCreate                                = pe_optixPipelineCreate,
    .optixPipelineDestroy                               = pe_optixPipelineDestroy,
    .optixPipelineSetStackSize                          = pe_optixPipelineSetStackSize,
    .optixAccelComputeMemoryUsage                       = pe_optixAccelComputeMemoryUsage,
    .optixAccelBuild                                    = pe_optixAccelBuild,
    .optixAccelGetRelocationInfo                        = pe_optixAccelGetRelocationInfo,
    .optixCheckRelocationCompatibility                  = pe_optixCheckRelocationCompatibility,
    .optixAccelRelocate                                 = pe_optixAccelRelocate,
    .optixAccelCompact                                  = pe_optixAccelCompact,
    .optixAccelEmitProperty                             = pe_optixAccelEmitProperty,
    .optixConvertPointerToTraversableHandle             = pe_optixConvertPointerToTraversableHandle,
    .optixOpacityMicromapArrayComputeMemoryUsage        = pe_optixOpacityMicromapArrayComputeMemoryUsage,
    .optixOpacityMicromapArrayBuild                     = pe_optixOpacityMicromapArrayBuild,
    .optixOpacityMicromapArrayGetRelocationInfo         = pe_optixOpacityMicromapArrayGetRelocationInfo,
    .optixOpacityMicromapArrayRelocate                  = pe_optixOpacityMicromapArrayRelocate,
    .optixDisplacementMicromapArrayComputeMemoryUsage   = pe_optixDisplacementMicromapArrayComputeMemoryUsage,
    .optixDisplacementMicromapArrayBuild                = pe_optixDisplacementMicromapArrayBuild,
    .optixSbtRecordPackHeader                           = pe_optixSbtRecordPackHeader,
    .optixLaunch                                        = pe_optixLaunch,
    .optixDenoiserCreate                                = pe_optixDenoiserCreate,
    .optixDenoiserDestroy                               = pe_optixDenoiserDestroy,
    .optixDenoiserComputeMemoryResources                = pe_optixDenoiserComputeMemoryResources,
    .optixDenoiserSetup                                 = pe_optixDenoiserSetup,
    .optixDenoiserInvoke                                = pe_optixDenoiserInvoke,
    .optixDenoiserComputeIntensity                      = pe_optixDenoiserComputeIntensity,
    .optixDenoiserComputeAverageColor                   = pe_optixDenoiserComputeAverageColor,
    .optixDenoiserCreateWithUserModel                   = pe_optixDenoiserCreateWithUserModel,
};

OptixResult WINAPI optixQueryFunctionTable(
    int abiId, unsigned int numOptions, void *optionKeys, const void **optionValues,
    void *functionTable, size_t sizeOfFunctionTable) {
    if (!ensure_unix_dispatcher()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    nvoptix_query_table_args a = {
        .magic = NVOPTIX_UNIX_MAGIC,
        .abi_id = abiId,
        .num_options = numOptions,
        .has_table_ptr = (functionTable != NULL) ? 1U : 0U,
        .option_keys = (uint64_t)(uintptr_t)optionKeys,
        .option_values = (uint64_t)(uintptr_t)optionValues,
        .table_size = (uint64_t)sizeOfFunctionTable,
    };
    NTSTATUS st = g_unix_dispatch(g_unix_handle, NVOPTIX_OP_QUERY_TABLE, &a);
    if (st != 0) return OPTIX_ERROR_INTERNAL_ERROR;
    if (a.magic_ack != NVOPTIX_UNIX_MAGIC) return OPTIX_ERROR_NOT_SUPPORTED;
    if (a.result != OPTIX_SUCCESS) return a.result;

    if (!functionTable || sizeOfFunctionTable == 0 || (sizeOfFunctionTable % sizeof(void *)) != 0)
        return OPTIX_ERROR_INVALID_VALUE;

    size_t copy_bytes = sizeOfFunctionTable <= sizeof(g_pe_tbl) ? sizeOfFunctionTable : sizeof(g_pe_tbl);
    memcpy(functionTable, &g_pe_tbl, copy_bytes);
    if (sizeOfFunctionTable > sizeof(g_pe_tbl)) {
        void **slots = (void **)functionTable;
        size_t start = sizeof(g_pe_tbl) / sizeof(void *);
        size_t total = sizeOfFunctionTable / sizeof(void *);
        for (size_t i = start; i < total; i++) {
            slots[i] = (void *)pe_optixUnsupportedStub;
        }
    }
    return OPTIX_SUCCESS;
}
