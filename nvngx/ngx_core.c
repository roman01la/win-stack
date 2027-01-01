/*
 * SPDX-License-Identifier: MIT
 *
 * Open-source Windows NGX Core Loader (nvngx.dll / _nvngx.dll) for Wine +
 * VKD3D-Proton + dxvk-nvapi + Mesa NVK on macOS.
 *
 * Dispatches NVSDK_NGX_{D3D12,D3D11,VULKAN}_* calls directly into game-supplied
 * NVIDIA snippet DLLs (nvngx_dlss.dll, nvngx_dlssd.dll, nvngx_dlssg.dll,
 * nvngx_deepdvc.dll) without requiring Linux libnvidia-ngx.so.
 */
#include "nvngx_abi.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

/* ---- Logging ---- */
static CRITICAL_SECTION g_state_lock;
static LONG g_lock_ready = 0;
static FILE *g_log_fp = NULL;
static int g_log_init = 0;

static void ngx_ensure_lock(void)
{
    if (InterlockedCompareExchange(&g_lock_ready, 1, 0) == 0) {
        InitializeCriticalSection(&g_state_lock);
        InterlockedExchange(&g_lock_ready, 2);
    } else {
        while (g_lock_ready != 2)
            Sleep(0);
    }
}

static void ngx_log(const char *fmt, ...)
{
    if (!g_log_init) {
        g_log_init = 1;
        const char *en = getenv("NVNGX_LOG");
        const char *path = getenv("NVNGX_LOG_PATH");
        if (path && *path) {
            g_log_fp = fopen(path, "a");
        }
        if (!g_log_fp && en && strcmp(en, "1") == 0) {
            g_log_fp = stderr;
        }
    }
    if (!g_log_fp)
        return;
    fprintf(g_log_fp, "[nvngx] ");
    va_list ap;
    va_start(ap, fmt);
    vfprintf(g_log_fp, fmt, ap);
    va_end(ap);
    fprintf(g_log_fp, "\n");
    fflush(g_log_fp);
}

/* ---- Snippet DLL ABI ---- */
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_populate_t)(NVSDK_NGX_Parameter *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d_populate_dev_t)(void *, NVSDK_NGX_Parameter *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_populate_dev_t)(void *, void *, void *, void *, void *, NVSDK_NGX_Parameter *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d12_init_ext_t)(
    unsigned long long, const wchar_t *, void *, NVSDK_NGX_Version, const NVSDK_NGX_Parameter *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d11_init_ext_t)(
    unsigned long long, const wchar_t *, void *, NVSDK_NGX_Version, const NVSDK_NGX_Parameter *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_init_ext_t)(
    unsigned long long, const wchar_t *, void *, void *, void *, NVSDK_NGX_Version, const NVSDK_NGX_Parameter *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_init_ext2_t)(
    unsigned long long, const wchar_t *, void *, void *, void *, void *, void *, NVSDK_NGX_Version, const NVSDK_NGX_Parameter *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d_get_req_t)(
    void *, const NVSDK_NGX_FeatureDiscoveryInfo *, NVSDK_NGX_FeatureRequirement *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_get_req_t)(
    void *, void *, const NVSDK_NGX_FeatureDiscoveryInfo *, NVSDK_NGX_FeatureRequirement *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_get_scratch_t)(NVSDK_NGX_Feature, const NVSDK_NGX_Parameter *, size_t *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d12_create_t)(void *, NVSDK_NGX_Feature, NVSDK_NGX_Parameter *, NVSDK_NGX_Handle **);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d12_eval_t)(void *, const NVSDK_NGX_Handle *, const NVSDK_NGX_Parameter *, void *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d11_create_t)(void *, NVSDK_NGX_Feature, NVSDK_NGX_Parameter *, NVSDK_NGX_Handle **);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_d3d11_eval_t)(void *, const NVSDK_NGX_Handle *, const NVSDK_NGX_Parameter *, void *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_create_t)(void *, NVSDK_NGX_Feature, NVSDK_NGX_Parameter *, NVSDK_NGX_Handle **);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_create1_t)(void *, void *, NVSDK_NGX_Feature, NVSDK_NGX_Parameter *, NVSDK_NGX_Handle **);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_eval_t)(void *, const NVSDK_NGX_Handle *, const NVSDK_NGX_Parameter *, void *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_vk_ext_req_t)(
    const NVSDK_NGX_FeatureDiscoveryInfo *, unsigned int *, void **);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_release_t)(NVSDK_NGX_Handle *);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_shutdown_t)(void);
typedef NVSDK_NGX_Result (NVSDK_CONV *pfn_snippet_shutdown1_t)(void *);

struct ngx_snippet {
    NVSDK_NGX_Feature feature;
    const wchar_t *dll_name;
    HMODULE mod;
    int load_attempted;
    int d3d12_inited;
    int d3d11_inited;
    int vk_inited;
};

#define MAX_SNIPPETS 4
static struct ngx_snippet g_snippets[MAX_SNIPPETS] = {
    { NVSDK_NGX_Feature_SuperSampling,     L"nvngx_dlss.dll",    NULL, 0, 0, 0, 0 },
    { NVSDK_NGX_Feature_FrameGeneration,   L"nvngx_dlssg.dll",   NULL, 0, 0, 0, 0 },
    { NVSDK_NGX_Feature_DeepDVC,           L"nvngx_deepdvc.dll", NULL, 0, 0, 0, 0 },
    { NVSDK_NGX_Feature_RayReconstruction, L"nvngx_dlssd.dll",   NULL, 0, 0, 0, 0 },
};

#define MAX_HANDLES 64
struct ngx_handle_slot {
    NVSDK_NGX_Handle *handle;
    struct ngx_snippet *snippet;
    int api; /* 1=d3d11, 2=d3d12, 3=vk */
};
static struct ngx_handle_slot g_handles[MAX_HANDLES];

/* ---- Live telemetry exported via NVGPU_NGX_GetState ---- */
static volatile LONG g_ngx_fg_supported = 0;
static volatile LONG g_ngx_fg_handles = 0;
static volatile LONG g_ngx_sr_handles = 0;
static volatile LONG g_ngx_fg_eval_seq = 0;
static volatile LONG g_ngx_sr_eval_seq = 0;
static volatile LONG g_ngx_sr_in_w = 0;
static volatile LONG g_ngx_sr_in_h = 0;
static volatile LONG g_ngx_sr_out_w = 0;
static volatile LONG g_ngx_sr_out_h = 0;

/* Cached context state */
static int g_d3d12_inited = 0;
static void *g_d3d12_device = NULL;
static unsigned long long g_d3d12_appid = 0;
static wchar_t g_d3d12_datapath[MAX_PATH];
static NVSDK_NGX_Version g_d3d12_ver = NVSDK_NGX_Version_API;
static NVSDK_NGX_Parameter *g_d3d12_params = NULL;

static int g_d3d11_inited = 0;
static void *g_d3d11_device = NULL;
static unsigned long long g_d3d11_appid = 0;
static wchar_t g_d3d11_datapath[MAX_PATH];
static NVSDK_NGX_Version g_d3d11_ver = NVSDK_NGX_Version_API;
static NVSDK_NGX_Parameter *g_d3d11_params = NULL;

static int g_vk_inited = 0;
static void *g_vk_inst = NULL;
static void *g_vk_phys = NULL;
static void *g_vk_dev = NULL;
static void *g_vk_gipa = NULL;
static void *g_vk_gdpa = NULL;
static unsigned long long g_vk_appid = 0;
static wchar_t g_vk_datapath[MAX_PATH];
static NVSDK_NGX_Version g_vk_ver = NVSDK_NGX_Version_API;
static NVSDK_NGX_Parameter *g_vk_params = NULL;

#define MAX_SEARCH_PATHS 32
static wchar_t g_search_paths[MAX_SEARCH_PATHS][MAX_PATH];
static unsigned g_search_path_count = 0;

static void add_search_path_w(const wchar_t *p)
{
    if (!p || !*p || g_search_path_count >= MAX_SEARCH_PATHS)
        return;
    for (unsigned i = 0; i < g_search_path_count; i++) {
        if (_wcsicmp(g_search_paths[i], p) == 0)
            return;
    }
    wcsncpy(g_search_paths[g_search_path_count], p, MAX_PATH - 1);
    g_search_paths[g_search_path_count][MAX_PATH - 1] = L'\0';
    g_search_path_count++;
}

static void record_common_paths(const NVSDK_NGX_FeatureCommonInfo *info)
{
    if (info && info->PathListInfo.Path) {
        for (unsigned i = 0; i < info->PathListInfo.Length; i++)
            add_search_path_w(info->PathListInfo.Path[i]);
    }
    const char *env_path = getenv("NVNGX_SNIPPET_PATH");
    if (env_path && *env_path) {
        wchar_t wp[MAX_PATH];
        if (MultiByteToWideChar(CP_UTF8, 0, env_path, -1, wp, MAX_PATH) > 0)
            add_search_path_w(wp);
    }
    wchar_t reg_path[MAX_PATH];
    DWORD sz = sizeof(reg_path);
    DWORD type = 0;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore",
                     L"FullPath", RRF_RT_REG_SZ, &type, reg_path, &sz) == ERROR_SUCCESS) {
        add_search_path_w(reg_path);
    }
    wchar_t exe[MAX_PATH];
    DWORD elen = GetModuleFileNameW(NULL, exe, MAX_PATH);
    if (elen > 0 && elen < MAX_PATH) {
        wchar_t *slash = wcsrchr(exe, L'\\');
        if (slash) {
            *slash = L'\0';
            add_search_path_w(exe);
        }
    }
}

static struct ngx_snippet *find_snippet(NVSDK_NGX_Feature f)
{
    for (int i = 0; i < MAX_SNIPPETS; i++) {
        if (g_snippets[i].feature == f)
            return &g_snippets[i];
    }
    return NULL;
}

static struct ngx_handle_slot *find_handle_slot(const NVSDK_NGX_Handle *h)
{
    for (int i = 0; i < MAX_HANDLES; i++) {
        if (g_handles[i].handle == h)
            return &g_handles[i];
    }
    return NULL;
}

static void register_handle(NVSDK_NGX_Handle *h, struct ngx_snippet *s, int api)
{
    if (!h) return;
    for (int i = 0; i < MAX_HANDLES; i++) {
        if (!g_handles[i].handle) {
            g_handles[i].handle = h;
            g_handles[i].snippet = s;
            g_handles[i].api = api;
            if (s && s->feature == NVSDK_NGX_Feature_FrameGeneration)
                InterlockedIncrement(&g_ngx_fg_handles);
            else if (s && (s->feature == NVSDK_NGX_Feature_SuperSampling ||
                           s->feature == NVSDK_NGX_Feature_RayReconstruction))
                InterlockedIncrement(&g_ngx_sr_handles);
            return;
        }
    }
}

static void unregister_handle(NVSDK_NGX_Handle *h)
{
    struct ngx_handle_slot *slot = find_handle_slot(h);
    if (slot) {
        if (slot->snippet && slot->snippet->feature == NVSDK_NGX_Feature_FrameGeneration)
            InterlockedDecrement(&g_ngx_fg_handles);
        else if (slot->snippet && (slot->snippet->feature == NVSDK_NGX_Feature_SuperSampling ||
                                   slot->snippet->feature == NVSDK_NGX_Feature_RayReconstruction)) {
            if (InterlockedDecrement(&g_ngx_sr_handles) <= 0) {
                InterlockedExchange(&g_ngx_sr_in_w, 0);
                InterlockedExchange(&g_ngx_sr_in_h, 0);
                InterlockedExchange(&g_ngx_sr_out_w, 0);
                InterlockedExchange(&g_ngx_sr_out_h, 0);
            }
        }
        slot->handle = NULL;
        slot->snippet = NULL;
        slot->api = 0;
    }
}

static void capture_sr_dims(NVSDK_NGX_Feature feat, const NVSDK_NGX_Parameter *params)
{
    if (!params || (feat != NVSDK_NGX_Feature_SuperSampling &&
                    feat != NVSDK_NGX_Feature_RayReconstruction))
        return;
    unsigned int iw = 0, ih = 0, ow = 0, oh = 0;
    if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "Width", &iw)) && iw > 0)
        InterlockedExchange(&g_ngx_sr_in_w, (LONG)iw);
    if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "Height", &ih)) && ih > 0)
        InterlockedExchange(&g_ngx_sr_in_h, (LONG)ih);
    if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "OutWidth", &ow)) && ow > 0)
        InterlockedExchange(&g_ngx_sr_out_w, (LONG)ow);
    if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "OutHeight", &oh)) && oh > 0)
        InterlockedExchange(&g_ngx_sr_out_h, (LONG)oh);
}

static void capture_eval_sr_dims(NVSDK_NGX_Feature feat, const NVSDK_NGX_Parameter *params)
{
    if (!params || (feat != NVSDK_NGX_Feature_SuperSampling &&
                    feat != NVSDK_NGX_Feature_RayReconstruction))
        return;
    unsigned int sw = 0, sh = 0;
    if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "DLSS.Render.Subrect.Dimensions.Width", &sw)) && sw > 0)
        InterlockedExchange(&g_ngx_sr_in_w, (LONG)sw);
    else if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "DLSSD.Render.Subrect.Dimensions.Width", &sw)) && sw > 0)
        InterlockedExchange(&g_ngx_sr_in_w, (LONG)sw);

    if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "DLSS.Render.Subrect.Dimensions.Height", &sh)) && sh > 0)
        InterlockedExchange(&g_ngx_sr_in_h, (LONG)sh);
    else if (NVSDK_NGX_SUCCEED(params->lpVtbl->GetUI(params, "DLSSD.Render.Subrect.Dimensions.Height", &sh)) && sh > 0)
        InterlockedExchange(&g_ngx_sr_in_h, (LONG)sh);
}

static void clear_api_handles(int api)
{
    for (int i = 0; i < MAX_HANDLES; i++) {
        if (g_handles[i].handle && g_handles[i].api == api) {
            if (g_handles[i].snippet && g_handles[i].snippet->feature == NVSDK_NGX_Feature_FrameGeneration)
                InterlockedDecrement(&g_ngx_fg_handles);
            else if (g_handles[i].snippet && (g_handles[i].snippet->feature == NVSDK_NGX_Feature_SuperSampling ||
                                              g_handles[i].snippet->feature == NVSDK_NGX_Feature_RayReconstruction)) {
                if (InterlockedDecrement(&g_ngx_sr_handles) <= 0) {
                    InterlockedExchange(&g_ngx_sr_in_w, 0);
                    InterlockedExchange(&g_ngx_sr_in_h, 0);
                    InterlockedExchange(&g_ngx_sr_out_w, 0);
                    InterlockedExchange(&g_ngx_sr_out_h, 0);
                }
            }
            g_handles[i].handle = NULL;
            g_handles[i].snippet = NULL;
            g_handles[i].api = 0;
        }
    }
}

static void note_eval_telemetry(const struct ngx_snippet *s)
{
    if (!s) return;
    if (s->feature == NVSDK_NGX_Feature_FrameGeneration)
        InterlockedIncrement(&g_ngx_fg_eval_seq);
    else if (s->feature == NVSDK_NGX_Feature_SuperSampling ||
             s->feature == NVSDK_NGX_Feature_RayReconstruction)
        InterlockedIncrement(&g_ngx_sr_eval_seq);
}

static HMODULE load_snippet_dll(struct ngx_snippet *s, const NVSDK_NGX_FeatureCommonInfo *info)
{
    if (s->mod) {
        if (s->feature == NVSDK_NGX_Feature_FrameGeneration)
            InterlockedExchange(&g_ngx_fg_supported, 1);
        return s->mod;
    }
    record_common_paths(info);

    wchar_t candidate[MAX_PATH];
    for (unsigned i = 0; i < g_search_path_count; i++) {
        _snwprintf(candidate, MAX_PATH, L"%ls\\%ls", g_search_paths[i], s->dll_name);
        candidate[MAX_PATH - 1] = L'\0';
        HMODULE m = LoadLibraryW(candidate);
        if (m) {
            s->mod = m;
            if (s->feature == NVSDK_NGX_Feature_FrameGeneration)
                InterlockedExchange(&g_ngx_fg_supported, 1);
            ngx_log("loaded snippet %ls from %ls", s->dll_name, candidate);
            return m;
        }
    }
    HMODULE m = LoadLibraryW(s->dll_name);
    if (m) {
        s->mod = m;
        if (s->feature == NVSDK_NGX_Feature_FrameGeneration)
            InterlockedExchange(&g_ngx_fg_supported, 1);
        ngx_log("loaded snippet %ls from default search path", s->dll_name);
    } else if (!s->load_attempted) {
        ngx_log("snippet %ls not found (err=%lu)", s->dll_name, (unsigned long)GetLastError());
    }
    s->load_attempted = 1;
    return s->mod;
}

static NVSDK_NGX_Result ensure_d3d12_snippet(struct ngx_snippet *s);
static NVSDK_NGX_Result ensure_d3d11_snippet(struct ngx_snippet *s);
static NVSDK_NGX_Result ensure_vk_snippet(struct ngx_snippet *s);

static volatile LONG g_eval_log_d3d12[32];
static volatile LONG g_eval_log_d3d11[32];
static volatile LONG g_eval_log_vk[32];

static void log_eval_result(const char *api_name, volatile LONG *counters,
                            NVSDK_NGX_Feature feat, NVSDK_NGX_Result r)
{
    unsigned int idx = (unsigned int)feat;
    LONG n = (idx < 32U) ? InterlockedIncrement(&counters[idx]) : 999;
    if (n <= 5 || NVSDK_NGX_FAILED(r)) {
        ngx_log("%s_EvaluateFeature(feat=%d #%ld) -> 0x%x", api_name, feat, (long)n, r);
    }
}

static void ensure_avail_default(NVSDK_NGX_Parameter *params, const char *avail_key,
                                 NVSDK_NGX_Result ir)
{
    if (!params || !avail_key)
        return;
    int avail_val = 0;
    NVSDK_NGX_Result gr = params->lpVtbl->GetI(params, avail_key, &avail_val);
    ngx_log("cap %s get=0x%x val=%d (init=0x%x)", avail_key, gr, avail_val, ir);
    if (NVSDK_NGX_FAILED(gr) && NVSDK_NGX_SUCCEED(ir)) {
        params->lpVtbl->SetI(params, avail_key, 1);
        ngx_log("cap %s defaulted to 1", avail_key);
    }
}

static void populate_base_caps(NVSDK_NGX_Parameter *params)
{
    if (!params) return;
    params->lpVtbl->SetI(params, "SuperSampling.NeedsUpdatedDriver", 0);
    params->lpVtbl->SetI(params, "SuperSampling.MinDriverVersionMajor", 520);
    params->lpVtbl->SetI(params, "SuperSampling.MinDriverVersionMinor", 0);
    params->lpVtbl->SetI(params, "SuperSampling.FeatureInitResult", 1);
    params->lpVtbl->SetI(params, "SuperSamplingDenoising.NeedsUpdatedDriver", 0);
    params->lpVtbl->SetI(params, "SuperSamplingDenoising.MinDriverVersionMajor", 535);
    params->lpVtbl->SetI(params, "SuperSamplingDenoising.MinDriverVersionMinor", 0);
    params->lpVtbl->SetI(params, "SuperSamplingDenoising.FeatureInitResult", 1);
    params->lpVtbl->SetI(params, "FrameGeneration.NeedsUpdatedDriver", 0);
    params->lpVtbl->SetI(params, "FrameGeneration.MinDriverVersionMajor", 526);
    params->lpVtbl->SetI(params, "FrameGeneration.MinDriverVersionMinor", 0);
    params->lpVtbl->SetI(params, "FrameGeneration.FeatureInitResult", 1);
    params->lpVtbl->SetI(params, "FrameInterpolation.NeedsUpdatedDriver", 0);
    params->lpVtbl->SetI(params, "FrameInterpolation.MinDriverVersionMajor", 526);
    params->lpVtbl->SetI(params, "FrameInterpolation.MinDriverVersionMinor", 0);
    params->lpVtbl->SetI(params, "FrameInterpolation.FeatureInitResult", 1);

    for (int i = 0; i < MAX_SNIPPETS; i++) {
        struct ngx_snippet *s = &g_snippets[i];
        HMODULE m = load_snippet_dll(s, NULL);
        if (!m) continue;
        NVSDK_NGX_Result ir = NVSDK_NGX_Result_Success;
        if (g_d3d12_inited && !s->d3d12_inited)
            ir = ensure_d3d12_snippet(s);
        else if (g_vk_inited && !s->vk_inited)
            ir = ensure_vk_snippet(s);
        else if (g_d3d11_inited && !s->d3d11_inited)
            ir = ensure_d3d11_snippet(s);

        int dev_pop_ok = 0;
        if (g_d3d12_inited && g_d3d12_device) {
            pfn_snippet_d3d_populate_dev_t pop_dev =
                (pfn_snippet_d3d_populate_dev_t)GetProcAddress(
                    m, "NVSDK_NGX_D3D12_PopulateDeviceParameters_Impl");
            if (pop_dev) {
                NVSDK_NGX_Result r = pop_dev(g_d3d12_device, params);
                ngx_log("D3D12_PopulateDeviceParameters_Impl(%ls) -> 0x%x", s->dll_name, r);
                if (NVSDK_NGX_SUCCEED(r))
                    dev_pop_ok = 1;
            }
        } else if (g_vk_inited && g_vk_dev) {
            pfn_snippet_vk_populate_dev_t pop_dev =
                (pfn_snippet_vk_populate_dev_t)GetProcAddress(
                    m, "NVSDK_NGX_VULKAN_PopulateDeviceParameters_Impl");
            if (pop_dev) {
                NVSDK_NGX_Result r = pop_dev(g_vk_inst, g_vk_phys, g_vk_dev,
                                             g_vk_gipa, g_vk_gdpa, params);
                ngx_log("VULKAN_PopulateDeviceParameters_Impl(%ls) -> 0x%x", s->dll_name, r);
                if (NVSDK_NGX_SUCCEED(r))
                    dev_pop_ok = 1;
            }
        } else if (g_d3d11_inited && g_d3d11_device) {
            pfn_snippet_d3d_populate_dev_t pop_dev =
                (pfn_snippet_d3d_populate_dev_t)GetProcAddress(
                    m, "NVSDK_NGX_D3D11_PopulateDeviceParameters_Impl");
            if (pop_dev) {
                NVSDK_NGX_Result r = pop_dev(g_d3d11_device, params);
                ngx_log("D3D11_PopulateDeviceParameters_Impl(%ls) -> 0x%x", s->dll_name, r);
                if (NVSDK_NGX_SUCCEED(r))
                    dev_pop_ok = 1;
            }
        }

        if (!dev_pop_ok) {
            pfn_snippet_populate_t pop = (pfn_snippet_populate_t)GetProcAddress(
                m, g_d3d12_inited ? "NVSDK_NGX_D3D12_PopulateParameters_Impl" :
                   g_vk_inited    ? "NVSDK_NGX_VULKAN_PopulateParameters_Impl" :
                                    "NVSDK_NGX_D3D11_PopulateParameters_Impl");
            if (pop) {
                NVSDK_NGX_Result r = pop(params);
                ngx_log("PopulateParameters_Impl(%ls) -> 0x%x", s->dll_name, r);
            }
        }

        if (s->feature == NVSDK_NGX_Feature_SuperSampling) {
            ensure_avail_default(params, "SuperSampling.Available", ir);
        } else if (s->feature == NVSDK_NGX_Feature_RayReconstruction) {
            ensure_avail_default(params, "SuperSamplingDenoising.Available", ir);
        } else if (s->feature == NVSDK_NGX_Feature_FrameGeneration) {
            ensure_avail_default(params, "FrameGeneration.Available", ir);
            ensure_avail_default(params, "FrameInterpolation.Available", ir);
        } else if (s->feature == NVSDK_NGX_Feature_DeepDVC) {
            ensure_avail_default(params, "DeepDVC.Available", ir);
        }
    }
}

static NVSDK_NGX_Result ensure_d3d12_snippet(struct ngx_snippet *s)
{
    if (!g_d3d12_inited) return NVSDK_NGX_Result_FAIL_NotInitialized;
    HMODULE m = load_snippet_dll(s, NULL);
    if (!m) return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    if (s->d3d12_inited) return NVSDK_NGX_Result_Success;

    pfn_snippet_d3d12_init_ext_t fn =
        (pfn_snippet_d3d12_init_ext_t)GetProcAddress(m, "NVSDK_NGX_D3D12_Init_Ext");
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(g_d3d12_appid, g_d3d12_datapath, g_d3d12_device, g_d3d12_ver, g_d3d12_params);
    ngx_log("D3D12_Init_Ext(%ls) -> 0x%x", s->dll_name, r);
    if (NVSDK_NGX_SUCCEED(r)) s->d3d12_inited = 1;
    return r;
}

static NVSDK_NGX_Result ensure_d3d11_snippet(struct ngx_snippet *s)
{
    if (!g_d3d11_inited) return NVSDK_NGX_Result_FAIL_NotInitialized;
    HMODULE m = load_snippet_dll(s, NULL);
    if (!m) return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    if (s->d3d11_inited) return NVSDK_NGX_Result_Success;

    pfn_snippet_d3d11_init_ext_t fn =
        (pfn_snippet_d3d11_init_ext_t)GetProcAddress(m, "NVSDK_NGX_D3D11_Init_Ext");
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(g_d3d11_appid, g_d3d11_datapath, g_d3d11_device, g_d3d11_ver, g_d3d11_params);
    ngx_log("D3D11_Init_Ext(%ls) -> 0x%x", s->dll_name, r);
    if (NVSDK_NGX_SUCCEED(r)) s->d3d11_inited = 1;
    return r;
}

static NVSDK_NGX_Result ensure_vk_snippet(struct ngx_snippet *s)
{
    if (!g_vk_inited) return NVSDK_NGX_Result_FAIL_NotInitialized;
    HMODULE m = load_snippet_dll(s, NULL);
    if (!m) return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    if (s->vk_inited) return NVSDK_NGX_Result_Success;

    pfn_snippet_vk_init_ext2_t fn2 =
        (pfn_snippet_vk_init_ext2_t)GetProcAddress(m, "NVSDK_NGX_VULKAN_Init_Ext2");
    if (fn2 && g_vk_gipa) {
        NVSDK_NGX_Result r = fn2(g_vk_appid, g_vk_datapath, g_vk_inst, g_vk_phys,
                                 g_vk_dev, g_vk_gipa, g_vk_gdpa, g_vk_ver, g_vk_params);
        ngx_log("VULKAN_Init_Ext2(%ls) -> 0x%x", s->dll_name, r);
        if (NVSDK_NGX_SUCCEED(r)) s->vk_inited = 1;
        return r;
    }
    pfn_snippet_vk_init_ext_t fn =
        (pfn_snippet_vk_init_ext_t)GetProcAddress(m, "NVSDK_NGX_VULKAN_Init_Ext");
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    NVSDK_NGX_Result r = fn(g_vk_appid, g_vk_datapath, g_vk_inst, g_vk_phys,
                            g_vk_dev, g_vk_ver, g_vk_params);
    ngx_log("VULKAN_Init_Ext(%ls) -> 0x%x", s->dll_name, r);
    if (NVSDK_NGX_SUCCEED(r)) s->vk_inited = 1;
    return r;
}

static NVSDK_NGX_Result query_feature_req(
    int api,
    void *arg0,
    void *arg1,
    const NVSDK_NGX_FeatureDiscoveryInfo *info,
    NVSDK_NGX_FeatureRequirement *out_req,
    const char *export_name)
{
    if (!info || !out_req)
        return NVSDK_NGX_Result_FAIL_InvalidParameter;
    memset(out_req, 0, sizeof(*out_req));
    out_req->FeatureSupported = NVSDK_NGX_FeatureSupportResult_FeatureUnsupported;
    strncpy(out_req->MinOSVersion, "10.0.19041", sizeof(out_req->MinOSVersion) - 1);

    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(info->FeatureID);
    if (!s) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    }
    HMODULE m = load_snippet_dll(s, info->FeatureInfo);
    if (!m) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    }
    FARPROC raw_fn = GetProcAddress(m, export_name);
    if (!raw_fn) {
        /* Older snippets (e.g. DLSS 2.1.x) do not export GetFeatureRequirements */
        out_req->FeatureSupported = NVSDK_NGX_FeatureSupportResult_Supported;
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_Success;
    }
    NVSDK_NGX_Result r;
    if (api == 3) {
        r = ((pfn_snippet_vk_get_req_t)raw_fn)(arg0, arg1, info, out_req);
    } else {
        r = ((pfn_snippet_d3d_get_req_t)raw_fn)(arg0, info, out_req);
    }
    if (info->FeatureID == NVSDK_NGX_Feature_FrameGeneration &&
        out_req->FeatureSupported == NVSDK_NGX_FeatureSupportResult_Supported) {
        InterlockedExchange(&g_ngx_fg_supported, 1);
    }
    ngx_log("%s(%ls) -> 0x%x (supported=0x%x minArch=0x%x)",
            export_name, s->dll_name, r, out_req->FeatureSupported, out_req->MinHWArchitecture);
    LeaveCriticalSection(&g_state_lock);
    return r;
}

/* ---- Common ---- */
NVSDK_API void NVSDK_CONV NVGPU_NGX_GetState(
    unsigned int *out_flags,
    unsigned int *out_sr_eval_seq,
    unsigned int *out_fg_eval_seq,
    unsigned int *out_dims4)
{
    if (out_flags) {
        unsigned int fl = 0;
        if (InterlockedCompareExchange(&g_ngx_fg_supported, 0, 0) != 0) fl |= 1U;
        if (InterlockedCompareExchange(&g_ngx_fg_handles, 0, 0) > 0)    fl |= 2U;
        if (InterlockedCompareExchange(&g_ngx_sr_handles, 0, 0) > 0)    fl |= 4U;
        *out_flags = fl;
    }
    if (out_sr_eval_seq)
        *out_sr_eval_seq = (unsigned int)InterlockedCompareExchange(&g_ngx_sr_eval_seq, 0, 0);
    if (out_fg_eval_seq)
        *out_fg_eval_seq = (unsigned int)InterlockedCompareExchange(&g_ngx_fg_eval_seq, 0, 0);
    if (out_dims4) {
        out_dims4[0] = (unsigned int)InterlockedCompareExchange(&g_ngx_sr_in_w, 0, 0);
        out_dims4[1] = (unsigned int)InterlockedCompareExchange(&g_ngx_sr_in_h, 0, 0);
        out_dims4[2] = (unsigned int)InterlockedCompareExchange(&g_ngx_sr_out_w, 0, 0);
        out_dims4[3] = (unsigned int)InterlockedCompareExchange(&g_ngx_sr_out_h, 0, 0);
    }
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_UpdateFeature(
    const NVSDK_NGX_Application_Identifier *ApplicationId,
    const NVSDK_NGX_Feature FeatureID)
{
    (void)ApplicationId;
    (void)FeatureID;
    return NVSDK_NGX_Result_Success;
}

/* ---- D3D12 ---- */
NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_AllocateParameters(NVSDK_NGX_Parameter **OutParameters)
{
    if (!OutParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Parameter *p = ngx_params_create();
    if (!p) {
        *OutParameters = NULL;
        return NVSDK_NGX_Result_FAIL_PlatformError;
    }
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    if (g_d3d12_inited || g_d3d11_inited || g_vk_inited)
        populate_base_caps(p);
    LeaveCriticalSection(&g_state_lock);
    *OutParameters = p;
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_DestroyParameters(NVSDK_NGX_Parameter *InParameters)
{
    ngx_params_destroy(InParameters);
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetParameters(NVSDK_NGX_Parameter **OutParameters)
{
    if (!OutParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    if (!g_d3d12_params) g_d3d12_params = ngx_params_create();
    if (g_d3d12_params && g_d3d12_inited)
        populate_base_caps(g_d3d12_params);
    *OutParameters = g_d3d12_params;
    LeaveCriticalSection(&g_state_lock);
    return *OutParameters ? NVSDK_NGX_Result_Success : NVSDK_NGX_Result_FAIL_PlatformError;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetCapabilityParameters(NVSDK_NGX_Parameter **OutParameters)
{
    if (!OutParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Parameter *p = ngx_params_create();
    if (!p) return NVSDK_NGX_Result_FAIL_PlatformError;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    populate_base_caps(p);
    LeaveCriticalSection(&g_state_lock);
    *OutParameters = p;
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetFeatureRequirements(
    void *Adapter, const NVSDK_NGX_FeatureDiscoveryInfo *FeatureDiscoveryInfo,
    NVSDK_NGX_FeatureRequirement *OutSupported)
{
    return query_feature_req(2, Adapter, NULL, FeatureDiscoveryInfo, OutSupported,
                             "NVSDK_NGX_D3D12_GetFeatureRequirements");
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Init_Ext(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InDevice, NVSDK_NGX_Version InSDKVersion,
    const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    if (!InDevice) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    record_common_paths(InFeatureInfo);
    g_d3d12_inited = 1;
    g_d3d12_device = InDevice;
    g_d3d12_appid = InApplicationId;
    g_d3d12_ver = InSDKVersion;
    if (InApplicationDataPath) {
        wcsncpy(g_d3d12_datapath, InApplicationDataPath, MAX_PATH - 1);
        g_d3d12_datapath[MAX_PATH - 1] = L'\0';
    }
    if (!g_d3d12_params) g_d3d12_params = ngx_params_create();
    ngx_log("D3D12_Init_Ext(appId=0x%llx ver=0x%x dev=%p paths=%u)",
            InApplicationId, InSDKVersion, InDevice, g_search_path_count);
    LeaveCriticalSection(&g_state_lock);
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Init(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InDevice, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo,
    NVSDK_NGX_Version InSDKVersion)
{
    return NVSDK_NGX_D3D12_Init_Ext(InApplicationId, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Init_with_ProjectID(
    const char *InProjectId, NVSDK_NGX_EngineType InEngineType, const char *InEngineVersion,
    const wchar_t *InApplicationDataPath, void *InDevice,
    const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo, NVSDK_NGX_Version InSDKVersion)
{
    (void)InProjectId; (void)InEngineType; (void)InEngineVersion;
    return NVSDK_NGX_D3D12_Init_Ext(0, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Init_ProjectID(
    const char *InProjectId, NVSDK_NGX_EngineType InEngineType, const char *InEngineVersion,
    const wchar_t *InApplicationDataPath, void *InDevice,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    (void)InProjectId; (void)InEngineType; (void)InEngineVersion;
    return NVSDK_NGX_D3D12_Init_Ext(0, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_GetScratchBufferSize(
    NVSDK_NGX_Feature InFeatureId, const NVSDK_NGX_Parameter *InParameters, size_t *OutSizeInBytes)
{
    if (!OutSizeInBytes) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(InFeatureId);
    if (!s || !NVSDK_NGX_SUCCEED(ensure_d3d12_snippet(s))) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    }
    pfn_snippet_get_scratch_t fn =
        (pfn_snippet_get_scratch_t)GetProcAddress(s->mod, "NVSDK_NGX_D3D12_GetScratchBufferSize");
    NVSDK_NGX_Result r = fn ? fn(InFeatureId, InParameters, OutSizeInBytes) : NVSDK_NGX_Result_Success;
    if (!fn) *OutSizeInBytes = 0;
    ngx_log("D3D12_GetScratchBufferSize(feat=%d) -> 0x%x sz=%zu", InFeatureId, r, *OutSizeInBytes);
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_CreateFeature(
    void *InCmdList, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter *InParameters, NVSDK_NGX_Handle **OutHandle)
{
    if (!InCmdList || !InParameters || !OutHandle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(InFeatureID);
    if (!s) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    NVSDK_NGX_Result ir = ensure_d3d12_snippet(s);
    if (NVSDK_NGX_FAILED(ir)) { LeaveCriticalSection(&g_state_lock); return ir; }
    pfn_snippet_d3d12_create_t fn =
        (pfn_snippet_d3d12_create_t)GetProcAddress(s->mod, "NVSDK_NGX_D3D12_CreateFeature");
    if (!fn) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    NVSDK_NGX_Result r = fn(InCmdList, InFeatureID, InParameters, OutHandle);
    ngx_log("D3D12_CreateFeature(%d) -> 0x%x handle=%p", InFeatureID, r, *OutHandle);
    if (NVSDK_NGX_SUCCEED(r)) {
        capture_sr_dims(InFeatureID, InParameters);
        register_handle(*OutHandle, s, 2);
    }
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_EvaluateFeature(
    void *InCmdList, const NVSDK_NGX_Handle *InFeatureHandle,
    const NVSDK_NGX_Parameter *InParameters, void *InCallback)
{
    if (!InCmdList || !InFeatureHandle || !InParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_handle_slot *slot = find_handle_slot(InFeatureHandle);
    if (!slot || !slot->snippet || !slot->snippet->mod) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    }
    const struct ngx_snippet *sn = slot->snippet;
    NVSDK_NGX_Feature feat = sn->feature;
    pfn_snippet_d3d12_eval_t fn =
        (pfn_snippet_d3d12_eval_t)GetProcAddress(sn->mod, "NVSDK_NGX_D3D12_EvaluateFeature");
    LeaveCriticalSection(&g_state_lock);
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    capture_eval_sr_dims(feat, InParameters);
    note_eval_telemetry(sn);
    NVSDK_NGX_Result r = fn(InCmdList, InFeatureHandle, InParameters, InCallback);
    log_eval_result("D3D12", g_eval_log_d3d12, feat, r);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_ReleaseFeature(NVSDK_NGX_Handle *InHandle)
{
    if (!InHandle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_handle_slot *slot = find_handle_slot(InHandle);
    if (!slot || !slot->snippet || !slot->snippet->mod) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    }
    NVSDK_NGX_Feature feat = slot->snippet->feature;
    pfn_snippet_release_t fn =
        (pfn_snippet_release_t)GetProcAddress(slot->snippet->mod, "NVSDK_NGX_D3D12_ReleaseFeature");
    NVSDK_NGX_Result r = fn ? fn(InHandle) : NVSDK_NGX_Result_Success;
    ngx_log("D3D12_ReleaseFeature(feat=%d) -> 0x%x", feat, r);
    unregister_handle(InHandle);
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Shutdown1(void *InDevice)
{
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    for (int i = 0; i < MAX_SNIPPETS; i++) {
        if (g_snippets[i].mod && g_snippets[i].d3d12_inited) {
            pfn_snippet_shutdown1_t fn1 =
                (pfn_snippet_shutdown1_t)GetProcAddress(g_snippets[i].mod, "NVSDK_NGX_D3D12_Shutdown1");
            if (fn1) fn1(InDevice);
            else {
                pfn_snippet_shutdown_t fn =
                    (pfn_snippet_shutdown_t)GetProcAddress(g_snippets[i].mod, "NVSDK_NGX_D3D12_Shutdown");
                if (fn) fn();
            }
            g_snippets[i].d3d12_inited = 0;
        }
    }
    clear_api_handles(2);
    g_d3d12_inited = 0;
    g_d3d12_device = NULL;
    LeaveCriticalSection(&g_state_lock);
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D12_Shutdown(void)
{
    return NVSDK_NGX_D3D12_Shutdown1(g_d3d12_device);
}

/* ---- D3D11 ---- */
NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_AllocateParameters(NVSDK_NGX_Parameter **OutParameters)
{
    return NVSDK_NGX_D3D12_AllocateParameters(OutParameters);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_DestroyParameters(NVSDK_NGX_Parameter *InParameters)
{
    return NVSDK_NGX_D3D12_DestroyParameters(InParameters);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetParameters(NVSDK_NGX_Parameter **OutParameters)
{
    if (!OutParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    if (!g_d3d11_params) g_d3d11_params = ngx_params_create();
    if (g_d3d11_params && g_d3d11_inited)
        populate_base_caps(g_d3d11_params);
    *OutParameters = g_d3d11_params;
    LeaveCriticalSection(&g_state_lock);
    return *OutParameters ? NVSDK_NGX_Result_Success : NVSDK_NGX_Result_FAIL_PlatformError;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetCapabilityParameters(NVSDK_NGX_Parameter **OutParameters)
{
    return NVSDK_NGX_D3D12_GetCapabilityParameters(OutParameters);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetFeatureRequirements(
    void *Adapter, const NVSDK_NGX_FeatureDiscoveryInfo *FeatureDiscoveryInfo,
    NVSDK_NGX_FeatureRequirement *OutSupported)
{
    return query_feature_req(1, Adapter, NULL, FeatureDiscoveryInfo, OutSupported,
                             "NVSDK_NGX_D3D11_GetFeatureRequirements");
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init_Ext(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InDevice, NVSDK_NGX_Version InSDKVersion,
    const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    if (!InDevice) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    record_common_paths(InFeatureInfo);
    g_d3d11_inited = 1;
    g_d3d11_device = InDevice;
    g_d3d11_appid = InApplicationId;
    g_d3d11_ver = InSDKVersion;
    if (InApplicationDataPath) {
        wcsncpy(g_d3d11_datapath, InApplicationDataPath, MAX_PATH - 1);
        g_d3d11_datapath[MAX_PATH - 1] = L'\0';
    }
    if (!g_d3d11_params) g_d3d11_params = ngx_params_create();
    LeaveCriticalSection(&g_state_lock);
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InDevice, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo,
    NVSDK_NGX_Version InSDKVersion)
{
    return NVSDK_NGX_D3D11_Init_Ext(InApplicationId, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init_with_ProjectID(
    const char *InProjectId, NVSDK_NGX_EngineType InEngineType, const char *InEngineVersion,
    const wchar_t *InApplicationDataPath, void *InDevice,
    const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo, NVSDK_NGX_Version InSDKVersion)
{
    (void)InProjectId; (void)InEngineType; (void)InEngineVersion;
    return NVSDK_NGX_D3D11_Init_Ext(0, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Init_ProjectID(
    const char *InProjectId, NVSDK_NGX_EngineType InEngineType, const char *InEngineVersion,
    const wchar_t *InApplicationDataPath, void *InDevice,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    (void)InProjectId; (void)InEngineType; (void)InEngineVersion;
    return NVSDK_NGX_D3D11_Init_Ext(0, InApplicationDataPath, InDevice, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_GetScratchBufferSize(
    NVSDK_NGX_Feature InFeatureId, const NVSDK_NGX_Parameter *InParameters, size_t *OutSizeInBytes)
{
    if (!OutSizeInBytes) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(InFeatureId);
    if (!s || !NVSDK_NGX_SUCCEED(ensure_d3d11_snippet(s))) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    }
    pfn_snippet_get_scratch_t fn =
        (pfn_snippet_get_scratch_t)GetProcAddress(s->mod, "NVSDK_NGX_D3D11_GetScratchBufferSize");
    NVSDK_NGX_Result r = fn ? fn(InFeatureId, InParameters, OutSizeInBytes) : NVSDK_NGX_Result_Success;
    if (!fn) *OutSizeInBytes = 0;
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_CreateFeature(
    void *InDevCtx, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter *InParameters, NVSDK_NGX_Handle **OutHandle)
{
    if (!InDevCtx || !InParameters || !OutHandle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(InFeatureID);
    if (!s) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    NVSDK_NGX_Result ir = ensure_d3d11_snippet(s);
    if (NVSDK_NGX_FAILED(ir)) { LeaveCriticalSection(&g_state_lock); return ir; }
    pfn_snippet_d3d11_create_t fn =
        (pfn_snippet_d3d11_create_t)GetProcAddress(s->mod, "NVSDK_NGX_D3D11_CreateFeature");
    if (!fn) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    NVSDK_NGX_Result r = fn(InDevCtx, InFeatureID, InParameters, OutHandle);
    if (NVSDK_NGX_SUCCEED(r)) {
        capture_sr_dims(InFeatureID, InParameters);
        register_handle(*OutHandle, s, 1);
    }
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_EvaluateFeature(
    void *InDevCtx, const NVSDK_NGX_Handle *InFeatureHandle,
    const NVSDK_NGX_Parameter *InParameters, void *InCallback)
{
    if (!InDevCtx || !InFeatureHandle || !InParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_handle_slot *slot = find_handle_slot(InFeatureHandle);
    if (!slot || !slot->snippet || !slot->snippet->mod) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    }
    const struct ngx_snippet *sn = slot->snippet;
    NVSDK_NGX_Feature feat = sn->feature;
    pfn_snippet_d3d11_eval_t fn =
        (pfn_snippet_d3d11_eval_t)GetProcAddress(sn->mod, "NVSDK_NGX_D3D11_EvaluateFeature");
    LeaveCriticalSection(&g_state_lock);
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    capture_eval_sr_dims(feat, InParameters);
    note_eval_telemetry(sn);
    NVSDK_NGX_Result r = fn(InDevCtx, InFeatureHandle, InParameters, InCallback);
    log_eval_result("D3D11", g_eval_log_d3d11, feat, r);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_ReleaseFeature(NVSDK_NGX_Handle *InHandle)
{
    if (!InHandle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_handle_slot *slot = find_handle_slot(InHandle);
    if (!slot || !slot->snippet || !slot->snippet->mod) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    }
    pfn_snippet_release_t fn =
        (pfn_snippet_release_t)GetProcAddress(slot->snippet->mod, "NVSDK_NGX_D3D11_ReleaseFeature");
    NVSDK_NGX_Result r = fn ? fn(InHandle) : NVSDK_NGX_Result_Success;
    unregister_handle(InHandle);
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Shutdown1(void *InDevice)
{
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    for (int i = 0; i < MAX_SNIPPETS; i++) {
        if (g_snippets[i].mod && g_snippets[i].d3d11_inited) {
            pfn_snippet_shutdown1_t fn1 =
                (pfn_snippet_shutdown1_t)GetProcAddress(g_snippets[i].mod, "NVSDK_NGX_D3D11_Shutdown1");
            if (fn1) fn1(InDevice);
            else {
                pfn_snippet_shutdown_t fn =
                    (pfn_snippet_shutdown_t)GetProcAddress(g_snippets[i].mod, "NVSDK_NGX_D3D11_Shutdown");
                if (fn) fn();
            }
            g_snippets[i].d3d11_inited = 0;
        }
    }
    clear_api_handles(1);
    g_d3d11_inited = 0;
    g_d3d11_device = NULL;
    LeaveCriticalSection(&g_state_lock);
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_D3D11_Shutdown(void)
{
    return NVSDK_NGX_D3D11_Shutdown1(g_d3d11_device);
}

/* ---- Vulkan ---- */
NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_AllocateParameters(NVSDK_NGX_Parameter **OutParameters)
{
    return NVSDK_NGX_D3D12_AllocateParameters(OutParameters);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_DestroyParameters(NVSDK_NGX_Parameter *InParameters)
{
    return NVSDK_NGX_D3D12_DestroyParameters(InParameters);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetParameters(NVSDK_NGX_Parameter **OutParameters)
{
    if (!OutParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    if (!g_vk_params) g_vk_params = ngx_params_create();
    if (g_vk_params && g_vk_inited)
        populate_base_caps(g_vk_params);
    *OutParameters = g_vk_params;
    LeaveCriticalSection(&g_state_lock);
    return *OutParameters ? NVSDK_NGX_Result_Success : NVSDK_NGX_Result_FAIL_PlatformError;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetCapabilityParameters(NVSDK_NGX_Parameter **OutParameters)
{
    return NVSDK_NGX_D3D12_GetCapabilityParameters(OutParameters);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetFeatureRequirements(
    void *Instance, void *PhysicalDevice,
    const NVSDK_NGX_FeatureDiscoveryInfo *FeatureDiscoveryInfo,
    NVSDK_NGX_FeatureRequirement *OutSupported)
{
    return query_feature_req(3, Instance, PhysicalDevice, FeatureDiscoveryInfo, OutSupported,
                             "NVSDK_NGX_VULKAN_GetFeatureRequirements");
}

static NVSDK_NGX_Result vk_get_ext_req(
    const NVSDK_NGX_FeatureDiscoveryInfo *info,
    unsigned int *out_count, void **out_exts, const char *export_name)
{
    if (!info || !out_count || !out_exts)
        return NVSDK_NGX_Result_FAIL_InvalidParameter;
    *out_count = 0;
    *out_exts = NULL;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(info->FeatureID);
    if (!s) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    HMODULE m = load_snippet_dll(s, info->FeatureInfo);
    if (!m) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotFound; }
    pfn_snippet_vk_ext_req_t fn = (pfn_snippet_vk_ext_req_t)GetProcAddress(m, export_name);
    NVSDK_NGX_Result r = fn ? fn(info, out_count, out_exts) : NVSDK_NGX_Result_Success;
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(
    const NVSDK_NGX_FeatureDiscoveryInfo *FeatureDiscoveryInfo,
    unsigned int *OutExtensionCount, void **OutExtensionProperties)
{
    return vk_get_ext_req(FeatureDiscoveryInfo, OutExtensionCount, OutExtensionProperties,
                          "NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements");
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
    void *Instance, void *PhysicalDevice,
    const NVSDK_NGX_FeatureDiscoveryInfo *FeatureDiscoveryInfo,
    unsigned int *OutExtensionCount, void **OutExtensionProperties)
{
    (void)Instance; (void)PhysicalDevice;
    return vk_get_ext_req(FeatureDiscoveryInfo, OutExtensionCount, OutExtensionProperties,
                          "NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements");
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_Ext2(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InInstance, void *InPD, void *InDevice,
    void *InGIPA, void *InGDPA,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    if (!InDevice) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    record_common_paths(InFeatureInfo);
    g_vk_inited = 1;
    g_vk_inst = InInstance;
    g_vk_phys = InPD;
    g_vk_dev = InDevice;
    g_vk_gipa = InGIPA;
    g_vk_gdpa = InGDPA;
    g_vk_appid = InApplicationId;
    g_vk_ver = InSDKVersion;
    if (InApplicationDataPath) {
        wcsncpy(g_vk_datapath, InApplicationDataPath, MAX_PATH - 1);
        g_vk_datapath[MAX_PATH - 1] = L'\0';
    }
    if (!g_vk_params) g_vk_params = ngx_params_create();
    LeaveCriticalSection(&g_state_lock);
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_Ext(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InInstance, void *InPD, void *InDevice,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    return NVSDK_NGX_VULKAN_Init_Ext2(InApplicationId, InApplicationDataPath, InInstance,
                                      InPD, InDevice, NULL, NULL, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InInstance, void *InPD, void *InDevice,
    void *InGIPA, void *InGDPA,
    const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo, NVSDK_NGX_Version InSDKVersion)
{
    return NVSDK_NGX_VULKAN_Init_Ext2(InApplicationId, InApplicationDataPath, InInstance,
                                      InPD, InDevice, InGIPA, InGDPA, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_Common(
    unsigned long long InApplicationId, const wchar_t *InApplicationDataPath,
    void *InInstance, void *InPD, void *InDevice,
    void *InGIPA, void *InGDPA,
    const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo, NVSDK_NGX_Version InSDKVersion)
{
    return NVSDK_NGX_VULKAN_Init_Ext2(InApplicationId, InApplicationDataPath, InInstance,
                                      InPD, InDevice, InGIPA, InGDPA, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_ProjectID(
    const char *InProjectId, NVSDK_NGX_EngineType InEngineType, const char *InEngineVersion,
    const wchar_t *InApplicationDataPath, void *InInstance, void *InPD, void *InDevice,
    void *InGIPA, void *InGDPA,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    (void)InProjectId; (void)InEngineType; (void)InEngineVersion;
    return NVSDK_NGX_VULKAN_Init_Ext2(0, InApplicationDataPath, InInstance,
                                      InPD, InDevice, InGIPA, InGDPA, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_ProjectID_Ext(
    const char *InProjectId, NVSDK_NGX_EngineType InEngineType, const char *InEngineVersion,
    const wchar_t *InApplicationDataPath, void *InInstance, void *InPD, void *InDevice,
    void *InGIPA, void *InGDPA,
    NVSDK_NGX_Version InSDKVersion, const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo)
{
    (void)InProjectId; (void)InEngineType; (void)InEngineVersion;
    return NVSDK_NGX_VULKAN_Init_Ext2(0, InApplicationDataPath, InInstance,
                                      InPD, InDevice, InGIPA, InGDPA, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init_with_ProjectID(
    const char *InProjectId, NVSDK_NGX_EngineType InEngineType, const char *InEngineVersion,
    const wchar_t *InApplicationDataPath, void *InInstance, void *InPD, void *InDevice,
    void *InGIPA, void *InGDPA,
    const NVSDK_NGX_FeatureCommonInfo *InFeatureInfo, NVSDK_NGX_Version InSDKVersion)
{
    (void)InProjectId; (void)InEngineType; (void)InEngineVersion;
    return NVSDK_NGX_VULKAN_Init_Ext2(0, InApplicationDataPath, InInstance,
                                      InPD, InDevice, InGIPA, InGDPA, InSDKVersion, InFeatureInfo);
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_GetScratchBufferSize(
    NVSDK_NGX_Feature InFeatureId, const NVSDK_NGX_Parameter *InParameters, size_t *OutSizeInBytes)
{
    if (!OutSizeInBytes) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(InFeatureId);
    if (!s || !NVSDK_NGX_SUCCEED(ensure_vk_snippet(s))) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    }
    pfn_snippet_get_scratch_t fn =
        (pfn_snippet_get_scratch_t)GetProcAddress(s->mod, "NVSDK_NGX_VULKAN_GetScratchBufferSize");
    NVSDK_NGX_Result r = fn ? fn(InFeatureId, InParameters, OutSizeInBytes) : NVSDK_NGX_Result_Success;
    if (!fn) *OutSizeInBytes = 0;
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_CreateFeature(
    void *InCmdBuffer, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter *InParameters, NVSDK_NGX_Handle **OutHandle)
{
    if (!InCmdBuffer || !InParameters || !OutHandle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(InFeatureID);
    if (!s) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    NVSDK_NGX_Result ir = ensure_vk_snippet(s);
    if (NVSDK_NGX_FAILED(ir)) { LeaveCriticalSection(&g_state_lock); return ir; }
    pfn_snippet_vk_create_t fn =
        (pfn_snippet_vk_create_t)GetProcAddress(s->mod, "NVSDK_NGX_VULKAN_CreateFeature");
    if (!fn) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    NVSDK_NGX_Result r = fn(InCmdBuffer, InFeatureID, InParameters, OutHandle);
    if (NVSDK_NGX_SUCCEED(r)) {
        capture_sr_dims(InFeatureID, InParameters);
        register_handle(*OutHandle, s, 3);
    }
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_CreateFeature1(
    void *InDevice, void *InCmdBuffer, NVSDK_NGX_Feature InFeatureID,
    NVSDK_NGX_Parameter *InParameters, NVSDK_NGX_Handle **OutHandle)
{
    if (!InDevice || !InCmdBuffer || !InParameters || !OutHandle)
        return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_snippet *s = find_snippet(InFeatureID);
    if (!s) { LeaveCriticalSection(&g_state_lock); return NVSDK_NGX_Result_FAIL_FeatureNotSupported; }
    NVSDK_NGX_Result ir = ensure_vk_snippet(s);
    if (NVSDK_NGX_FAILED(ir)) { LeaveCriticalSection(&g_state_lock); return ir; }
    pfn_snippet_vk_create1_t fn1 =
        (pfn_snippet_vk_create1_t)GetProcAddress(s->mod, "NVSDK_NGX_VULKAN_CreateFeature1");
    NVSDK_NGX_Result r;
    if (fn1) {
        r = fn1(InDevice, InCmdBuffer, InFeatureID, InParameters, OutHandle);
    } else {
        pfn_snippet_vk_create_t fn =
            (pfn_snippet_vk_create_t)GetProcAddress(s->mod, "NVSDK_NGX_VULKAN_CreateFeature");
        r = fn ? fn(InCmdBuffer, InFeatureID, InParameters, OutHandle)
               : NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    }
    if (NVSDK_NGX_SUCCEED(r)) {
        capture_sr_dims(InFeatureID, InParameters);
        register_handle(*OutHandle, s, 3);
    }
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_EvaluateFeature(
    void *InCmdBuffer, const NVSDK_NGX_Handle *InFeatureHandle,
    const NVSDK_NGX_Parameter *InParameters, void *InCallback)
{
    if (!InCmdBuffer || !InFeatureHandle || !InParameters) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_handle_slot *slot = find_handle_slot(InFeatureHandle);
    if (!slot || !slot->snippet || !slot->snippet->mod) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    }
    const struct ngx_snippet *sn = slot->snippet;
    NVSDK_NGX_Feature feat = sn->feature;
    pfn_snippet_vk_eval_t fn =
        (pfn_snippet_vk_eval_t)GetProcAddress(sn->mod, "NVSDK_NGX_VULKAN_EvaluateFeature");
    LeaveCriticalSection(&g_state_lock);
    if (!fn) return NVSDK_NGX_Result_FAIL_FeatureNotSupported;
    capture_eval_sr_dims(feat, InParameters);
    note_eval_telemetry(sn);
    NVSDK_NGX_Result r = fn(InCmdBuffer, InFeatureHandle, InParameters, InCallback);
    log_eval_result("VULKAN", g_eval_log_vk, feat, r);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_ReleaseFeature(NVSDK_NGX_Handle *InHandle)
{
    if (!InHandle) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    struct ngx_handle_slot *slot = find_handle_slot(InHandle);
    if (!slot || !slot->snippet || !slot->snippet->mod) {
        LeaveCriticalSection(&g_state_lock);
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    }
    pfn_snippet_release_t fn =
        (pfn_snippet_release_t)GetProcAddress(slot->snippet->mod, "NVSDK_NGX_VULKAN_ReleaseFeature");
    NVSDK_NGX_Result r = fn ? fn(InHandle) : NVSDK_NGX_Result_Success;
    unregister_handle(InHandle);
    LeaveCriticalSection(&g_state_lock);
    return r;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Shutdown1(void *InDevice)
{
    ngx_ensure_lock();
    EnterCriticalSection(&g_state_lock);
    for (int i = 0; i < MAX_SNIPPETS; i++) {
        if (g_snippets[i].mod && g_snippets[i].vk_inited) {
            pfn_snippet_shutdown1_t fn1 =
                (pfn_snippet_shutdown1_t)GetProcAddress(g_snippets[i].mod, "NVSDK_NGX_VULKAN_Shutdown1");
            if (fn1) fn1(InDevice);
            else {
                pfn_snippet_shutdown_t fn =
                    (pfn_snippet_shutdown_t)GetProcAddress(g_snippets[i].mod, "NVSDK_NGX_VULKAN_Shutdown");
                if (fn) fn();
            }
            g_snippets[i].vk_inited = 0;
        }
    }
    clear_api_handles(3);
    g_vk_inited = 0;
    g_vk_inst = NULL;
    g_vk_phys = NULL;
    g_vk_dev = NULL;
    LeaveCriticalSection(&g_state_lock);
    return NVSDK_NGX_Result_Success;
}

NVSDK_API NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Shutdown(void)
{
    return NVSDK_NGX_VULKAN_Shutdown1(g_vk_dev);
}

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID reserved)
{
    (void)hinst;
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        ngx_ensure_lock();
        DisableThreadLibraryCalls(hinst);
    }
    return TRUE;
}
