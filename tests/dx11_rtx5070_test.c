#define COBJMACROS
#define INITGUID
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <initguid.h>
#include <d3d11.h>
#include <dxgi.h>
#include <d3dcompiler.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "dx_verify.h"

typedef HRESULT (WINAPI *PFN_D3DCompile)(
    LPCVOID pSrcData, SIZE_T SrcDataSize, LPCSTR pSourceName,
    const D3D_SHADER_MACRO *pDefines, ID3DInclude *pInclude,
    LPCSTR pEntrypoint, LPCSTR pTarget, UINT Flags1, UINT Flags2,
    ID3DBlob **ppCode, ID3DBlob **ppErrorMsgs);

static const char *g_hlsl =
"cbuffer CB : register(b0) {\n"
"    float time;\n"
"    float aspect;\n"
"    float2 pad;\n"
"};\n"
"struct VSIn { float3 pos : POSITION; float3 col : COLOR; };\n"
"struct PSIn { float4 pos : SV_POSITION; float3 col : COLOR; float2 uv : TEXCOORD0; };\n"
"PSIn VSMain(VSIn i) {\n"
"    PSIn o;\n"
"    float c = cos(time), s = sin(time);\n"
"    float2 p = float2(i.pos.x * c - i.pos.y * s, i.pos.x * s + i.pos.y * c);\n"
"    p.x /= aspect;\n"
"    o.pos = float4(p, i.pos.z, 1.0);\n"
"    o.col = i.col;\n"
"    o.uv  = i.pos.xy * 0.5 + 0.5;\n"
"    return o;\n"
"}\n"
"float4 PSMain(PSIn i) : SV_TARGET {\n"
"    float wave = 0.85 + 0.15 * sin(i.uv.x * 18.0 + time * 4.0) * cos(i.uv.y * 18.0 - time * 3.0);\n"
"    return float4(saturate(i.col * wave), 1.0);\n"
"}\n";

static LRESULT CALLBACK WndProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    return DefWindowProcA(h, m, w, l);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    printf("=== Windows x64 DirectX 11 (DXVK) Test on RTX 5070 ===\n");

    const int W = 1280, H = 720;
    WNDCLASSA wc = {0};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleA(NULL);
    wc.lpszClassName = "DX11RTX5070";
    RegisterClassA(&wc);
    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "DX11 RTX 5070 (DXVK + NVK)",
                                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                                100, 100, W, H, NULL, NULL, wc.hInstance, NULL);
    if (!hwnd) { fprintf(stderr, "CreateWindowExA failed\n"); return 1; }

    DXGI_SWAP_CHAIN_DESC scd;
    memset(&scd, 0, sizeof(scd));
    scd.BufferCount = 2;
    scd.BufferDesc.Width = W;
    scd.BufferDesc.Height = H;
    scd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.OutputWindow = hwnd;
    scd.SampleDesc.Count = 1;
    scd.Windowed = TRUE;
    scd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    D3D_FEATURE_LEVEL fls[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    D3D_FEATURE_LEVEL fl = 0;
    IDXGISwapChain *sc = NULL;
    ID3D11Device *dev = NULL;
    ID3D11DeviceContext *ctx = NULL;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0,
        fls, 2, D3D11_SDK_VERSION, &scd, &sc, &dev, &fl, &ctx);
    if (FAILED(hr)) {
        fprintf(stderr, "D3D11CreateDeviceAndSwapChain failed: 0x%08lx\n", (unsigned long)hr);
        return 1;
    }

    IDXGIDevice *dxgiDev = NULL;
    IDXGIAdapter *adapter = NULL;
    DXGI_ADAPTER_DESC desc;
    memset(&desc, 0, sizeof(desc));
    CHECK_HR(ID3D11Device_QueryInterface(dev, &IID_IDXGIDevice, (void **)&dxgiDev));
    CHECK_HR(IDXGIDevice_GetAdapter(dxgiDev, &adapter));
    CHECK_HR(IDXGIAdapter_GetDesc(adapter, &desc));
    printf("DX11 Feature Level : 0x%x\n", (unsigned)fl);
    printf("DXGI Adapter       : %ls\n", desc.Description);
    printf("Vendor / Device ID : 0x%04x : 0x%04x\n", desc.VendorId, desc.DeviceId);
    printf("Dedicated VRAM     : %.1f MB\n", (double)desc.DedicatedVideoMemory / (1024.0 * 1024.0));

    if (!check_backend(desc.VendorId, desc.DeviceId, desc.AdapterLuid, 0)) return 1;
    HMODULE hComp = LoadLibraryA("d3dcompiler_47.dll");
    PFN_D3DCompile pD3DCompile = hComp ? (PFN_D3DCompile)(void *)GetProcAddress(hComp, "D3DCompile") : NULL;
    if (!pD3DCompile) { fprintf(stderr, "Failed to load d3dcompiler_47.dll\n"); return 1; }

    ID3DBlob *vsBlob = NULL, *psBlob = NULL, *errBlob = NULL;
    hr = pD3DCompile(g_hlsl, strlen(g_hlsl), "dx11.hlsl", NULL, NULL, "VSMain", "vs_5_0", 0, 0, &vsBlob, &errBlob);
    if (FAILED(hr)) {
        fprintf(stderr, "VS compile failed: %s\n", errBlob ? (char *)ID3D10Blob_GetBufferPointer(errBlob) : "?");
        return 1;
    }
    hr = pD3DCompile(g_hlsl, strlen(g_hlsl), "dx11.hlsl", NULL, NULL, "PSMain", "ps_5_0", 0, 0, &psBlob, &errBlob);
    if (FAILED(hr)) {
        fprintf(stderr, "PS compile failed: %s\n", errBlob ? (char *)ID3D10Blob_GetBufferPointer(errBlob) : "?");
        return 1;
    }

    ID3D11VertexShader *vs = NULL;
    ID3D11PixelShader *ps = NULL;
    CHECK_HR(ID3D11Device_CreateVertexShader(dev, ID3D10Blob_GetBufferPointer(vsBlob), ID3D10Blob_GetBufferSize(vsBlob), NULL, &vs));
    CHECK_HR(ID3D11Device_CreatePixelShader(dev, ID3D10Blob_GetBufferPointer(psBlob), ID3D10Blob_GetBufferSize(psBlob), NULL, &ps));

    D3D11_INPUT_ELEMENT_DESC ied[2] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "COLOR",    0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    ID3D11InputLayout *layout = NULL;
    CHECK_HR(ID3D11Device_CreateInputLayout(dev, ied, 2, ID3D10Blob_GetBufferPointer(vsBlob), ID3D10Blob_GetBufferSize(vsBlob), &layout));

    /* Star / geometric crystal mesh (6 triangles) */
    Vertex verts[18];
    for (int i = 0; i < 6; i++) {
        float a0 = (float)i * 6.2831853f / 6.0f;
        float a1 = (float)(i + 1) * 6.2831853f / 6.0f;
        float r0 = (i % 2 == 0) ? 0.85f : 0.45f;
        float r1 = (i % 2 == 0) ? 0.45f : 0.85f;
        verts[i*3 + 0] = (Vertex){ 0.0f, 0.0f, 0.5f, 1.0f, 0.95f, 0.2f };
        verts[i*3 + 1] = (Vertex){ cosf(a1)*r1, sinf(a1)*r1, 0.5f, (i%3==2)?1.0f:0.1f,  (i%3==0)?1.0f:0.6f,  (i%3==1)?1.0f:0.85f };
        verts[i*3 + 2] = (Vertex){ cosf(a0)*r0, sinf(a0)*r0, 0.5f, (i%3==0)?1.0f:0.15f, (i%3==1)?1.0f:0.35f, (i%3==2)?1.0f:0.9f };
    }
    D3D11_BUFFER_DESC vbd = { sizeof(verts), D3D11_USAGE_DEFAULT, D3D11_BIND_VERTEX_BUFFER, 0, 0, 0 };
    D3D11_SUBRESOURCE_DATA vsd = { verts, 0, 0 };
    ID3D11Buffer *vbuf = NULL;
    CHECK_HR(ID3D11Device_CreateBuffer(dev, &vbd, &vsd, &vbuf));

    D3D11_BUFFER_DESC cbd = { 16, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
    ID3D11Buffer *cbuf = NULL;
    CHECK_HR(ID3D11Device_CreateBuffer(dev, &cbd, NULL, &cbuf));

    ID3D11Texture2D *backbuf = NULL;
    CHECK_HR(IDXGISwapChain_GetBuffer(sc, 0, &IID_ID3D11Texture2D, (void **)&backbuf));
    ID3D11RenderTargetView *rtv = NULL;
    CHECK_HR(ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)backbuf, NULL, &rtv));

    D3D11_TEXTURE2D_DESC std;
    ID3D11Texture2D_GetDesc(backbuf, &std);
    std.Usage = D3D11_USAGE_STAGING;
    std.BindFlags = 0;
    std.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ID3D11Texture2D *staging = NULL;
    CHECK_HR(ID3D11Device_CreateTexture2D(dev, &std, NULL, &staging));

    D3D11_VIEWPORT vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
    UINT stride = sizeof(Vertex), offset = 0;

    const int NFRAMES = 300;
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);

    for (int f = 0; f < NFRAMES; f++) {
        MSG msg;
        while (PeekMessageA(&msg, NULL, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT || !IsWindow(hwnd)) return 1;
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (f == NFRAMES / 3 || f == 2 * NFRAMES / 3) {
            UINT width = (f == NFRAMES / 3) ? W / 2 : W;
            UINT height = (f == NFRAMES / 3) ? H / 2 : H;

            ID3D11DeviceContext_OMSetRenderTargets(ctx, 0, NULL, NULL);
            ID3D11RenderTargetView_Release(rtv);
            ID3D11Texture2D_Release(backbuf);
            ID3D11DeviceContext_Flush(ctx);
            CHECK_HR(IDXGISwapChain_ResizeBuffers(sc, 2, width, height, DXGI_FORMAT_UNKNOWN, 0));
            CHECK_HR(IDXGISwapChain_GetBuffer(sc, 0, &IID_ID3D11Texture2D, (void **)&backbuf));
            CHECK_HR(ID3D11Device_CreateRenderTargetView(dev, (ID3D11Resource *)backbuf, NULL, &rtv));
            D3D11_TEXTURE2D_DESC resized;
            ID3D11Texture2D_GetDesc(backbuf, &resized);
            if (resized.Width != width || resized.Height != height) return 1;

            vp.Width = (float)width;
            vp.Height = (float)height;
            printf("Resized swapchain to %ux%u at frame %d\n", width, height, f);
        }
        D3D11_MAPPED_SUBRESOURCE ms;
        CHECK_HR(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)cbuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms));
        {
            float cb[4] = { (float)f * 0.02f, (float)W / (float)H, 0.0f, 0.0f };
            memcpy(ms.pData, cb, sizeof(cb));
            ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)cbuf, 0);
        }
        float clearColor[4] = { 0.06f, 0.08f, 0.16f, 1.0f };
        ID3D11DeviceContext_OMSetRenderTargets(ctx, 1, &rtv, NULL);
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &vp);
        ID3D11DeviceContext_ClearRenderTargetView(ctx, rtv, clearColor);
        ID3D11DeviceContext_IASetInputLayout(ctx, layout);
        ID3D11DeviceContext_IASetVertexBuffers(ctx, 0, 1, &vbuf, &stride, &offset);
        ID3D11DeviceContext_IASetPrimitiveTopology(ctx, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D11DeviceContext_VSSetShader(ctx, vs, NULL, 0);
        ID3D11DeviceContext_VSSetConstantBuffers(ctx, 0, 1, &cbuf);
        ID3D11DeviceContext_PSSetShader(ctx, ps, NULL, 0);
        ID3D11DeviceContext_PSSetConstantBuffers(ctx, 0, 1, &cbuf);
        ID3D11DeviceContext_Draw(ctx, 18, 0);

        if (f == NFRAMES - 1) {
            ID3D11DeviceContext_CopyResource(ctx, (ID3D11Resource *)staging, (ID3D11Resource *)backbuf);
        }
        CHECK_HR(IDXGISwapChain_Present(sc, 0, 0));
    }
    ID3D11DeviceContext_Flush(ctx);
    CHECK_HR(ID3D11Device_GetDeviceRemovedReason(dev));
    QueryPerformanceCounter(&t1);
    double secs = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;
    printf("Submitted %d frames (1280x720 -> 640x360 -> 1280x720) in %.3f s -> %.1f FPS\n", NFRAMES, secs, (double)NFRAMES / secs);

    D3D11_MAPPED_SUBRESOURCE rmap;
    hr = ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)staging, 0, D3D11_MAP_READ, 0, &rmap);
    if (SUCCEEDED(hr)) {
        const uint8_t *px = (const uint8_t *)rmap.pData;
        const uint8_t *c = px + (H / 2) * rmap.RowPitch + (W / 2) * 4;
        const uint8_t *bg = px + 8 * rmap.RowPitch + 8 * 4;
        printf("Pixel verify: center RGBA=(%u,%u,%u,%u) bg RGBA=(%u,%u,%u,%u)\n",
               c[0], c[1], c[2], c[3], bg[0], bg[1], bg[2], bg[3]);
        int saved = save_bmp("dx11_rtx5070.bmp", px, W, H, (int)rmap.RowPitch);
        int pass = check_frame(px, rmap.RowPitch, W, H, verts, NFRAMES - 1);
        ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)staging, 0);
        if (!saved) { fprintf(stderr, "Saving readback failed\n"); return 1; }
        printf("DX11_DXVK_PASS=%s\n", pass ? "YES" : "NO");
        return pass ? 0 : 2;
    }
    fprintf(stderr, "Staging Map failed: 0x%08lx\n", (unsigned long)hr);
    return 1;
}
