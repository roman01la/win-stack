/*
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for ngx_params.c and MSVC x64 NVSDK_NGX_Parameter vtable ABI.
 */
#include "nvngx_abi.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void)
{
    NVSDK_NGX_Parameter *p = ngx_params_create();
    assert(p != NULL);
    assert(p->lpVtbl != NULL);

    /* Verify exact MSVC x64 reverse-overload vtable offsets observed in nvngx_dlss.dll */
    const unsigned char *vtbl_base = (const unsigned char *)p->lpVtbl;
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetVoidPointer   - vtbl_base) == 0x00);
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetD3d12Resource - vtbl_base) == 0x08);
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetD3d11Resource - vtbl_base) == 0x10);
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetI             - vtbl_base) == 0x18);
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetUI            - vtbl_base) == 0x20);
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetD             - vtbl_base) == 0x28);
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetF             - vtbl_base) == 0x30);
    assert((size_t)((const unsigned char *)&p->lpVtbl->SetULL           - vtbl_base) == 0x38);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetVoidPointer   - vtbl_base) == 0x40);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetD3d12Resource - vtbl_base) == 0x48);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetD3d11Resource - vtbl_base) == 0x50);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetI             - vtbl_base) == 0x58);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetUI            - vtbl_base) == 0x60);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetD             - vtbl_base) == 0x68);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetF             - vtbl_base) == 0x70);
    assert((size_t)((const unsigned char *)&p->lpVtbl->GetULL           - vtbl_base) == 0x78);
    assert((size_t)((const unsigned char *)&p->lpVtbl->Reset            - vtbl_base) == 0x80);

    /* Missing key returns UnsupportedParameter */
    int iv = -1;
    assert(p->lpVtbl->GetI(p, "Missing", &iv) == NVSDK_NGX_Result_FAIL_UnsupportedParameter);

    /* SetI -> GetUI cross-conversion (matches nvngx_dlss.dll DLSS.Render.Subrect.Dimensions.Width) */
    p->lpVtbl->SetI(p, "DLSS.Render.Subrect.Dimensions.Width", 1920);
    unsigned int uv = 0;
    assert(p->lpVtbl->GetUI(p, "DLSS.Render.Subrect.Dimensions.Width", &uv) == NVSDK_NGX_Result_Success);
    assert(uv == 1920u);

    /* Float / double / ULL roundtrips & coercion */
    p->lpVtbl->SetF(p, "DLSS.Pre.Exposure", 1.5f);
    float fv = 0.0f;
    double dv = 0.0;
    assert(p->lpVtbl->GetF(p, "DLSS.Pre.Exposure", &fv) == NVSDK_NGX_Result_Success);
    assert(fabsf(fv - 1.5f) < 1e-6f);
    assert(p->lpVtbl->GetD(p, "DLSS.Pre.Exposure", &dv) == NVSDK_NGX_Result_Success);
    assert(fabs(dv - 1.5) < 1e-6);

    p->lpVtbl->SetULL(p, "BigVal", 0x123456789ABCDEF0ULL);
    unsigned long long ullv = 0;
    assert(p->lpVtbl->GetULL(p, "BigVal", &ullv) == NVSDK_NGX_Result_Success);
    assert(ullv == 0x123456789ABCDEF0ULL);

    /* Overwrite existing key */
    p->lpVtbl->SetI(p, "DLSS.Render.Subrect.Dimensions.Width", 2560);
    assert(p->lpVtbl->GetI(p, "DLSS.Render.Subrect.Dimensions.Width", &iv) == NVSDK_NGX_Result_Success);
    assert(iv == 2560);

    /* Resource / void* pointers */
    int sentinel = 42;
    void *pv = NULL;
    ID3D12Resource *r12 = NULL;
    p->lpVtbl->SetD3d12Resource(p, "Color", (ID3D12Resource *)&sentinel);
    assert(p->lpVtbl->GetD3d12Resource(p, "Color", &r12) == NVSDK_NGX_Result_Success);
    assert(r12 == (ID3D12Resource *)&sentinel);
    assert(p->lpVtbl->GetVoidPointer(p, "Color", &pv) == NVSDK_NGX_Result_Success);
    assert(pv == (void *)&sentinel);

    /* Dynamic growth past initial capacity (32) */
    char kbuf[32];
    for (int i = 0; i < 100; i++) {
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        p->lpVtbl->SetI(p, kbuf, i * 3);
    }
    for (int i = 0; i < 100; i++) {
        snprintf(kbuf, sizeof(kbuf), "key_%d", i);
        assert(p->lpVtbl->GetI(p, kbuf, &iv) == NVSDK_NGX_Result_Success);
        assert(iv == i * 3);
    }

    /* Bidirectional EParameter (#\xNN) <-> canonical string mapping */
    p->lpVtbl->SetI(p, "SuperSampling.Available", 1);
    iv = 0;
    assert(p->lpVtbl->GetI(p, "#\x01", &iv) == NVSDK_NGX_Result_Success && iv == 1);

    p->lpVtbl->SetUI(p, "#\x10", 1280);
    uv = 0;
    assert(p->lpVtbl->GetUI(p, "Width", &uv) == NVSDK_NGX_Result_Success && uv == 1280u);

    p->lpVtbl->SetI(p, "PerfQualityValue", 2);
    iv = -1;
    assert(p->lpVtbl->GetI(p, "#\x3f", &iv) == NVSDK_NGX_Result_Success && iv == 2);

    int cb_dlss = 101;
    int cb_dlssg = 202;
    p->lpVtbl->SetVoidPointer(p, "#\x3e", &cb_dlss);
    pv = NULL;
    assert(p->lpVtbl->GetVoidPointer(p, "DLSSOptimalSettingsCallback", &pv) == NVSDK_NGX_Result_Success);
    assert(pv == &cb_dlss);
    p->lpVtbl->SetVoidPointer(p, "DLSSG.GetCurrentSettingsCallback", &cb_dlssg);

    /* Reset clears non-callback entries while preserving *Callback pointers */
    p->lpVtbl->Reset(p);
    assert(p->lpVtbl->GetI(p, "key_0", &iv) == NVSDK_NGX_Result_FAIL_UnsupportedParameter);
    assert(p->lpVtbl->GetF(p, "DLSS.Pre.Exposure", &fv) == NVSDK_NGX_Result_FAIL_UnsupportedParameter);
    assert(p->lpVtbl->GetI(p, "SuperSampling.Available", &iv) == NVSDK_NGX_Result_FAIL_UnsupportedParameter);
    assert(p->lpVtbl->GetUI(p, "Width", &uv) == NVSDK_NGX_Result_FAIL_UnsupportedParameter);
    pv = NULL;
    assert(p->lpVtbl->GetVoidPointer(p, "DLSSOptimalSettingsCallback", &pv) == NVSDK_NGX_Result_Success);
    assert(pv == &cb_dlss);
    pv = NULL;
    assert(p->lpVtbl->GetVoidPointer(p, "DLSSG.GetCurrentSettingsCallback", &pv) == NVSDK_NGX_Result_Success);
    assert(pv == &cb_dlssg);

    ngx_params_destroy(p);
    printf("test_ngx_params: ALL CHECKS PASSED\n");
    return 0;
}
