/*
 * SPDX-License-Identifier: MIT
 *
 * Thread-safe NVSDK_NGX_Parameter implementation with numeric cross-conversion.
 */
#include "nvngx_abi.h"

#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
typedef CRITICAL_SECTION ngx_lock_t;
static void ngx_lock_init(ngx_lock_t *l)    { InitializeCriticalSection(l); }
static void ngx_lock_destroy(ngx_lock_t *l) { DeleteCriticalSection(l); }
static void ngx_lock_acquire(ngx_lock_t *l) { EnterCriticalSection(l); }
static void ngx_lock_release(ngx_lock_t *l) { LeaveCriticalSection(l); }
#else
#include <pthread.h>
typedef pthread_mutex_t ngx_lock_t;
static void ngx_lock_init(ngx_lock_t *l)    { pthread_mutex_init(l, NULL); }
static void ngx_lock_destroy(ngx_lock_t *l) { pthread_mutex_destroy(l); }
static void ngx_lock_acquire(ngx_lock_t *l) { pthread_mutex_lock(l); }
static void ngx_lock_release(ngx_lock_t *l) { pthread_mutex_unlock(l); }
#endif

enum ngx_val_kind {
    NGX_VAL_ULL = 1,
    NGX_VAL_F,
    NGX_VAL_D,
    NGX_VAL_UI,
    NGX_VAL_I,
    NGX_VAL_D3D11,
    NGX_VAL_D3D12,
    NGX_VAL_PTR
};

struct ngx_param_entry {
    char *key;
    enum ngx_val_kind kind;
    union {
        unsigned long long ull;
        float f;
        double d;
        unsigned int ui;
        int i;
        ID3D11Resource *d3d11;
        ID3D12Resource *d3d12;
        void *ptr;
    } v;
};

struct ngx_params_impl {
    NVSDK_NGX_Parameter base;
    ngx_lock_t lock;
    struct ngx_param_entry *entries;
    size_t count;
    size_t cap;
};

static struct ngx_param_entry *find_entry(const struct ngx_params_impl *impl, const char *name)
{
    if (!name)
        return NULL;
    for (size_t i = 0; i < impl->count; i++) {
        if (strcmp(impl->entries[i].key, name) == 0)
            return &impl->entries[i];
    }
    return NULL;
}

static struct ngx_param_entry *get_or_add_entry(struct ngx_params_impl *impl, const char *name)
{
    if (!name)
        return NULL;
    struct ngx_param_entry *e = find_entry(impl, name);
    if (e)
        return e;
    if (impl->count == impl->cap) {
        size_t new_cap = impl->cap ? impl->cap * 2 : 32;
        struct ngx_param_entry *n =
            (struct ngx_param_entry *)realloc(impl->entries, new_cap * sizeof(*n));
        if (!n)
            return NULL;
        impl->entries = n;
        impl->cap = new_cap;
    }
    size_t len = strlen(name) + 1;
    char *dup = (char *)malloc(len);
    if (!dup)
        return NULL;
    memcpy(dup, name, len);
    e = &impl->entries[impl->count++];
    memset(e, 0, sizeof(*e));
    e->key = dup;
    return e;
}

static void NVSDK_CONV p_SetULL(NVSDK_NGX_Parameter *self, const char *name, unsigned long long val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_ULL; e->v.ull = val; }
    ngx_lock_release(&impl->lock);
}

static void NVSDK_CONV p_SetF(NVSDK_NGX_Parameter *self, const char *name, float val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_F; e->v.f = val; }
    ngx_lock_release(&impl->lock);
}

static void NVSDK_CONV p_SetD(NVSDK_NGX_Parameter *self, const char *name, double val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_D; e->v.d = val; }
    ngx_lock_release(&impl->lock);
}

static void NVSDK_CONV p_SetUI(NVSDK_NGX_Parameter *self, const char *name, unsigned int val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_UI; e->v.ui = val; }
    ngx_lock_release(&impl->lock);
}

static void NVSDK_CONV p_SetI(NVSDK_NGX_Parameter *self, const char *name, int val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_I; e->v.i = val; }
    ngx_lock_release(&impl->lock);
}

static void NVSDK_CONV p_SetD3d11(NVSDK_NGX_Parameter *self, const char *name, ID3D11Resource *val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_D3D11; e->v.d3d11 = val; }
    ngx_lock_release(&impl->lock);
}

static void NVSDK_CONV p_SetD3d12(NVSDK_NGX_Parameter *self, const char *name, ID3D12Resource *val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_D3D12; e->v.d3d12 = val; }
    ngx_lock_release(&impl->lock);
}

static void NVSDK_CONV p_SetPtr(NVSDK_NGX_Parameter *self, const char *name, void *val)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    struct ngx_param_entry *e = get_or_add_entry(impl, name);
    if (e) { e->kind = NGX_VAL_PTR; e->v.ptr = val; }
    ngx_lock_release(&impl->lock);
}

static NVSDK_NGX_Result NVSDK_CONV p_GetULL(const NVSDK_NGX_Parameter *self, const char *name, unsigned long long *out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else switch (e->kind) {
        case NGX_VAL_ULL: *out = e->v.ull; break;
        case NGX_VAL_UI:  *out = (unsigned long long)e->v.ui; break;
        case NGX_VAL_I:   *out = (unsigned long long)(long long)e->v.i; break;
        case NGX_VAL_F:   *out = (unsigned long long)e->v.f; break;
        case NGX_VAL_D:   *out = (unsigned long long)e->v.d; break;
        default:          res = NVSDK_NGX_Result_FAIL_UnsupportedParameter; break;
    }
    ngx_lock_release(&impl->lock);
    return res;
}

static NVSDK_NGX_Result NVSDK_CONV p_GetF(const NVSDK_NGX_Parameter *self, const char *name, float *out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else switch (e->kind) {
        case NGX_VAL_F:   *out = e->v.f; break;
        case NGX_VAL_D:   *out = (float)e->v.d; break;
        case NGX_VAL_I:   *out = (float)e->v.i; break;
        case NGX_VAL_UI:  *out = (float)e->v.ui; break;
        case NGX_VAL_ULL: *out = (float)e->v.ull; break;
        default:          res = NVSDK_NGX_Result_FAIL_UnsupportedParameter; break;
    }
    ngx_lock_release(&impl->lock);
    return res;
}

static NVSDK_NGX_Result NVSDK_CONV p_GetD(const NVSDK_NGX_Parameter *self, const char *name, double *out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else switch (e->kind) {
        case NGX_VAL_D:   *out = e->v.d; break;
        case NGX_VAL_F:   *out = (double)e->v.f; break;
        case NGX_VAL_I:   *out = (double)e->v.i; break;
        case NGX_VAL_UI:  *out = (double)e->v.ui; break;
        case NGX_VAL_ULL: *out = (double)e->v.ull; break;
        default:          res = NVSDK_NGX_Result_FAIL_UnsupportedParameter; break;
    }
    ngx_lock_release(&impl->lock);
    return res;
}

static NVSDK_NGX_Result NVSDK_CONV p_GetUI(const NVSDK_NGX_Parameter *self, const char *name, unsigned int *out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else switch (e->kind) {
        case NGX_VAL_UI:  *out = e->v.ui; break;
        case NGX_VAL_I:   *out = (unsigned int)e->v.i; break;
        case NGX_VAL_ULL: *out = (unsigned int)e->v.ull; break;
        case NGX_VAL_F:   *out = (unsigned int)e->v.f; break;
        case NGX_VAL_D:   *out = (unsigned int)e->v.d; break;
        default:          res = NVSDK_NGX_Result_FAIL_UnsupportedParameter; break;
    }
    ngx_lock_release(&impl->lock);
    return res;
}

static NVSDK_NGX_Result NVSDK_CONV p_GetI(const NVSDK_NGX_Parameter *self, const char *name, int *out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else switch (e->kind) {
        case NGX_VAL_I:   *out = e->v.i; break;
        case NGX_VAL_UI:  *out = (int)e->v.ui; break;
        case NGX_VAL_ULL: *out = (int)e->v.ull; break;
        case NGX_VAL_F:   *out = (int)e->v.f; break;
        case NGX_VAL_D:   *out = (int)e->v.d; break;
        default:          res = NVSDK_NGX_Result_FAIL_UnsupportedParameter; break;
    }
    ngx_lock_release(&impl->lock);
    return res;
}

static NVSDK_NGX_Result NVSDK_CONV p_GetD3d11(const NVSDK_NGX_Parameter *self, const char *name, ID3D11Resource **out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else if (e->kind == NGX_VAL_D3D11) *out = e->v.d3d11;
    else if (e->kind == NGX_VAL_PTR)   *out = (ID3D11Resource *)e->v.ptr;
    else res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    ngx_lock_release(&impl->lock);
    return res;
}

static NVSDK_NGX_Result NVSDK_CONV p_GetD3d12(const NVSDK_NGX_Parameter *self, const char *name, ID3D12Resource **out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else if (e->kind == NGX_VAL_D3D12) *out = e->v.d3d12;
    else if (e->kind == NGX_VAL_PTR)   *out = (ID3D12Resource *)e->v.ptr;
    else res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    ngx_lock_release(&impl->lock);
    return res;
}

static NVSDK_NGX_Result NVSDK_CONV p_GetPtr(const NVSDK_NGX_Parameter *self, const char *name, void **out)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    if (!name || !out) return NVSDK_NGX_Result_FAIL_InvalidParameter;
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Success;
    ngx_lock_acquire(&impl->lock);
    const struct ngx_param_entry *e = find_entry(impl, name);
    if (!e) res = NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    else switch (e->kind) {
        case NGX_VAL_PTR:   *out = e->v.ptr; break;
        case NGX_VAL_D3D11: *out = e->v.d3d11; break;
        case NGX_VAL_D3D12: *out = e->v.d3d12; break;
        default:            res = NVSDK_NGX_Result_FAIL_UnsupportedParameter; break;
    }
    ngx_lock_release(&impl->lock);
    return res;
}

static void NVSDK_CONV p_Reset(NVSDK_NGX_Parameter *self)
{
    struct ngx_params_impl *impl = (struct ngx_params_impl *)self;
    ngx_lock_acquire(&impl->lock);
    for (size_t i = 0; i < impl->count; i++)
        free(impl->entries[i].key);
    impl->count = 0;
    ngx_lock_release(&impl->lock);
}

static const NVSDK_NGX_Parameter_Vtbl g_ngx_param_vtbl = {
    .SetVoidPointer   = p_SetPtr,
    .SetD3d12Resource = p_SetD3d12,
    .SetD3d11Resource = p_SetD3d11,
    .SetI             = p_SetI,
    .SetUI            = p_SetUI,
    .SetD             = p_SetD,
    .SetF             = p_SetF,
    .SetULL           = p_SetULL,
    .GetVoidPointer   = p_GetPtr,
    .GetD3d12Resource = p_GetD3d12,
    .GetD3d11Resource = p_GetD3d11,
    .GetI             = p_GetI,
    .GetUI            = p_GetUI,
    .GetD             = p_GetD,
    .GetF             = p_GetF,
    .GetULL           = p_GetULL,
    .Reset            = p_Reset,
};

NVSDK_NGX_Parameter *ngx_params_create(void)
{
    struct ngx_params_impl *impl =
        (struct ngx_params_impl *)calloc(1, sizeof(*impl));
    if (!impl)
        return NULL;
    impl->base.lpVtbl = &g_ngx_param_vtbl;
    ngx_lock_init(&impl->lock);
    return &impl->base;
}

void ngx_params_destroy(NVSDK_NGX_Parameter *params)
{
    if (!params)
        return;
    struct ngx_params_impl *impl = (struct ngx_params_impl *)params;
    p_Reset(params);
    free(impl->entries);
    ngx_lock_destroy(&impl->lock);
    free(impl);
}
