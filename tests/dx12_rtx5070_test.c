#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#define INITGUID
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <initguid.h>
#include <d3d12.h>
#include <dxgi1_4.h>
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
"struct PSIn { float4 pos : SV_POSITION; float3 col : COLOR; };\n"
"PSIn VSMain(uint vid : SV_VertexID) {\n"
"    float2 pts[6] = {\n"
"        float2( 0.0,  0.75), float2( 0.65, -0.55), float2(-0.65, -0.55),\n"
"        float2( 0.0, -0.75), float2(-0.55,  0.45), float2( 0.55,  0.45)\n"
"    };\n"
"    float3 cols[6] = {\n"
"        float3(0.10, 0.95, 0.35), float3(0.10, 0.55, 1.00), float3(1.00, 0.25, 0.35),\n"
"        float3(1.00, 0.85, 0.10), float3(0.20, 0.95, 0.90), float3(0.95, 0.20, 0.90)\n"
"    };\n"
"    PSIn o;\n"
"    o.pos = float4(pts[vid], 0.5, 1.0);\n"
"    o.col = cols[vid];\n"
"    return o;\n"
"}\n"
"float4 PSMain(PSIn i) : SV_TARGET {\n"
"    return float4(i.col, 1.0);\n"
"}\n";

static LRESULT CALLBACK WndProc(HWND h, UINT m, WPARAM w, LPARAM l) {
    return DefWindowProcA(h, m, w, l);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    printf("=== Windows x64 DirectX 12 (VKD3D-Proton) Test on RTX 5070 ===\n");

    const int W = 1280, H = 720;
    WNDCLASSA wc = {0};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleA(NULL);
    wc.lpszClassName = "DX12RTX5070";
    RegisterClassA(&wc);
    HWND hwnd = CreateWindowExA(0, wc.lpszClassName, "DX12 RTX 5070 (VKD3D-Proton + NVK)",
                                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                                120, 120, W, H, NULL, NULL, wc.hInstance, NULL);
    if (!hwnd) { fprintf(stderr, "CreateWindowExA failed\n"); return 1; }

    IDXGIFactory4 *factory = NULL;
    HRESULT hr = CreateDXGIFactory1(&IID_IDXGIFactory4, (void **)&factory);
    if (FAILED(hr)) { fprintf(stderr, "CreateDXGIFactory1 failed: 0x%08lx\n", (unsigned long)hr); return 1; }

    IDXGIAdapter1 *adapter = NULL;
    hr = IDXGIFactory4_EnumAdapters1(factory, 0, &adapter);
    if (FAILED(hr)) { fprintf(stderr, "EnumAdapters1 failed: 0x%08lx\n", (unsigned long)hr); return 1; }

    DXGI_ADAPTER_DESC1 desc;
    memset(&desc, 0, sizeof(desc));
    CHECK_HR(IDXGIAdapter1_GetDesc1(adapter, &desc));
    printf("DXGI Adapter       : %ls\n", desc.Description);
    printf("Vendor / Device ID : 0x%04x : 0x%04x\n", desc.VendorId, desc.DeviceId);
    printf("Dedicated VRAM     : %.1f MB\n", (double)desc.DedicatedVideoMemory / (1024.0 * 1024.0));

    ID3D12Device *dev = NULL;
    hr = D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&dev);
    if (FAILED(hr)) { fprintf(stderr, "D3D12CreateDevice failed: 0x%08lx\n", (unsigned long)hr); return 1; }

    if (!check_backend(desc.VendorId, desc.DeviceId, desc.AdapterLuid, 1)) return 1;
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 opts5;
    memset(&opts5, 0, sizeof(opts5));
    if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(dev, D3D12_FEATURE_D3D12_OPTIONS5, &opts5, sizeof(opts5)))) {
        printf("DX12 RaytracingTier: %u (0=None, 10=Tier1.0, 11=Tier1.1)\n", (unsigned)opts5.RaytracingTier);
    }

    D3D12_COMMAND_QUEUE_DESC qd = { D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
    ID3D12CommandQueue *queue = NULL;
    hr = ID3D12Device_CreateCommandQueue(dev, &qd, &IID_ID3D12CommandQueue, (void **)&queue);
    if (FAILED(hr)) { fprintf(stderr, "CreateCommandQueue failed: 0x%08lx\n", (unsigned long)hr); return 1; }

    DXGI_SWAP_CHAIN_DESC1 scd;
    memset(&scd, 0, sizeof(scd));
    scd.Width = W; scd.Height = H;
    scd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scd.SampleDesc.Count = 1;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = 2;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

    IDXGISwapChain1 *sc1 = NULL;
    hr = IDXGIFactory4_CreateSwapChainForHwnd(factory, (IUnknown *)queue, hwnd, &scd, NULL, NULL, &sc1);
    if (FAILED(hr)) { fprintf(stderr, "CreateSwapChainForHwnd failed: 0x%08lx\n", (unsigned long)hr); return 1; }
    IDXGISwapChain3 *sc = NULL;
    CHECK_HR(IDXGISwapChain1_QueryInterface(sc1, &IID_IDXGISwapChain3, (void **)&sc));

    D3D12_DESCRIPTOR_HEAP_DESC hd = { D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
    ID3D12DescriptorHeap *rtvHeap = NULL;
    CHECK_HR(ID3D12Device_CreateDescriptorHeap(dev, &hd, &IID_ID3D12DescriptorHeap, (void **)&rtvHeap));
    UINT rtvStep = ID3D12Device_GetDescriptorHandleIncrementSize(dev, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    D3D12_CPU_DESCRIPTOR_HANDLE rtvStart =
        ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(rtvHeap);

    ID3D12Resource *rts[2] = {0};
    for (UINT i = 0; i < 2; i++) {
        CHECK_HR(IDXGISwapChain3_GetBuffer(sc, i, &IID_ID3D12Resource, (void **)&rts[i]));
        D3D12_CPU_DESCRIPTOR_HANDLE h = { rtvStart.ptr + i * rtvStep };
        ID3D12Device_CreateRenderTargetView(dev, rts[i], NULL, h);
    }

    HMODULE hComp = LoadLibraryA("d3dcompiler_47.dll");
    PFN_D3DCompile pD3DCompile = hComp ? (PFN_D3DCompile)(void *)GetProcAddress(hComp, "D3DCompile") : NULL;
    if (!pD3DCompile) { fprintf(stderr, "d3dcompiler_47.dll not found\n"); return 1; }

    ID3DBlob *vsBlob = NULL, *psBlob = NULL, *errBlob = NULL;
    hr = pD3DCompile(g_hlsl, strlen(g_hlsl), "dx12.hlsl", NULL, NULL, "VSMain", "vs_5_0", 0, 0, &vsBlob, &errBlob);
    if (FAILED(hr)) { fprintf(stderr, "VS compile failed\n"); return 1; }
    hr = pD3DCompile(g_hlsl, strlen(g_hlsl), "dx12.hlsl", NULL, NULL, "PSMain", "ps_5_0", 0, 0, &psBlob, &errBlob);
    if (FAILED(hr)) { fprintf(stderr, "PS compile failed\n"); return 1; }

    D3D12_ROOT_SIGNATURE_DESC rsd;
    memset(&rsd, 0, sizeof(rsd));
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    ID3DBlob *sigBlob = NULL;
    hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob);
    if (FAILED(hr)) { fprintf(stderr, "SerializeRootSignature failed: 0x%08lx\n", (unsigned long)hr); return 1; }
    ID3D12RootSignature *rootSig = NULL;
    hr = ID3D12Device_CreateRootSignature(dev, 0, ID3D10Blob_GetBufferPointer(sigBlob), ID3D10Blob_GetBufferSize(sigBlob), &IID_ID3D12RootSignature, (void **)&rootSig);
    if (FAILED(hr)) { fprintf(stderr, "CreateRootSignature failed: 0x%08lx\n", (unsigned long)hr); return 1; }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psoDesc;
    memset(&psoDesc, 0, sizeof(psoDesc));
    psoDesc.pRootSignature = rootSig;
    psoDesc.VS.pShaderBytecode = ID3D10Blob_GetBufferPointer(vsBlob);
    psoDesc.VS.BytecodeLength = ID3D10Blob_GetBufferSize(vsBlob);
    psoDesc.PS.pShaderBytecode = ID3D10Blob_GetBufferPointer(psBlob);
    psoDesc.PS.BytecodeLength = ID3D10Blob_GetBufferSize(psBlob);
    psoDesc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    psoDesc.SampleMask = UINT_MAX;
    psoDesc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psoDesc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psoDesc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    psoDesc.NumRenderTargets = 1;
    psoDesc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    psoDesc.SampleDesc.Count = 1;

    ID3D12PipelineState *pso = NULL;
    hr = ID3D12Device_CreateGraphicsPipelineState(dev, &psoDesc, &IID_ID3D12PipelineState, (void **)&pso);
    if (FAILED(hr)) { fprintf(stderr, "CreateGraphicsPipelineState failed: 0x%08lx\n", (unsigned long)hr); return 1; }

    ID3D12CommandAllocator *alloc = NULL;
    CHECK_HR(ID3D12Device_CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &IID_ID3D12CommandAllocator, (void **)&alloc));
    ID3D12GraphicsCommandList *cmd = NULL;
    CHECK_HR(ID3D12Device_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, pso, &IID_ID3D12GraphicsCommandList, (void **)&cmd));
    CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));

    /* Readback buffer (row pitch aligned to 256 bytes) */
    UINT rowPitch = (W * 4 + 255) & ~255;
    D3D12_HEAP_PROPERTIES rbhp = { D3D12_HEAP_TYPE_READBACK, 0, 0, 1, 1 };
    D3D12_RESOURCE_DESC rbrd;
    memset(&rbrd, 0, sizeof(rbrd));
    rbrd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rbrd.Width = (UINT64)rowPitch * H;
    rbrd.Height = 1; rbrd.DepthOrArraySize = 1; rbrd.MipLevels = 1;
    rbrd.SampleDesc.Count = 1;
    rbrd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource *rbuf = NULL;
    CHECK_HR(ID3D12Device_CreateCommittedResource(dev, &rbhp, D3D12_HEAP_FLAG_NONE, &rbrd, D3D12_RESOURCE_STATE_COPY_DEST, NULL, &IID_ID3D12Resource, (void **)&rbuf));

    ID3D12Fence *fence = NULL;
    CHECK_HR(ID3D12Device_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&fence));
    HANDLE ev = CreateEventA(NULL, FALSE, FALSE, NULL);
    if (!ev) { fprintf(stderr, "CreateEvent failed\n"); return 1; }
    UINT64 fenceVal = 0;

    D3D12_VIEWPORT vp = { 0.0f, 0.0f, (float)W, (float)H, 0.0f, 1.0f };
    D3D12_RECT scRect = { 0, 0, W, H };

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

            /* The previous iteration waited for its queue fence. */
            for (UINT i = 0; i < 2; i++) ID3D12Resource_Release(rts[i]);
            CHECK_HR(IDXGISwapChain3_ResizeBuffers(sc, 2, width, height, DXGI_FORMAT_UNKNOWN, 0));
            for (UINT i = 0; i < 2; i++) {
                CHECK_HR(IDXGISwapChain3_GetBuffer(sc, i, &IID_ID3D12Resource, (void **)&rts[i]));
                D3D12_RESOURCE_DESC resized = ID3D12Resource_GetDesc(rts[i]);
                if (resized.Width != width || resized.Height != height) return 1;
                D3D12_CPU_DESCRIPTOR_HANDLE h = { rtvStart.ptr + i * rtvStep };
                ID3D12Device_CreateRenderTargetView(dev, rts[i], NULL, h);
            }
            scRect.right = (LONG)width;
            scRect.bottom = (LONG)height;

            vp.Width = (float)width;
            vp.Height = (float)height;
            printf("Resized swapchain to %ux%u at frame %d\n", width, height, f);
        }
        UINT idx = IDXGISwapChain3_GetCurrentBackBufferIndex(sc);
        CHECK_HR(ID3D12CommandAllocator_Reset(alloc));
        CHECK_HR(ID3D12GraphicsCommandList_Reset(cmd, alloc, pso));

        D3D12_RESOURCE_BARRIER b = {0};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = rts[idx];
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
        ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b);

        D3D12_CPU_DESCRIPTOR_HANDLE rtv = { rtvStart.ptr + idx * rtvStep };
        float clearCol[4] = { 0.04f, 0.12f, 0.08f, 1.0f };
        ID3D12GraphicsCommandList_OMSetRenderTargets(cmd, 1, &rtv, FALSE, NULL);
        ID3D12GraphicsCommandList_RSSetViewports(cmd, 1, &vp);
        ID3D12GraphicsCommandList_RSSetScissorRects(cmd, 1, &scRect);
        ID3D12GraphicsCommandList_ClearRenderTargetView(cmd, rtv, clearCol, 0, NULL);
        ID3D12GraphicsCommandList_SetGraphicsRootSignature(cmd, rootSig);
        ID3D12GraphicsCommandList_IASetPrimitiveTopology(cmd, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ID3D12GraphicsCommandList_DrawInstanced(cmd, 6, 1, 0, 0);

        if (f == NFRAMES - 1) {
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b);
            D3D12_TEXTURE_COPY_LOCATION srcLoc = {0}, dstLoc = {0};
            srcLoc.pResource = rts[idx];
            srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            srcLoc.SubresourceIndex = 0;
            dstLoc.pResource = rbuf;
            dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dstLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            dstLoc.PlacedFootprint.Footprint.Width = W;
            dstLoc.PlacedFootprint.Footprint.Height = H;
            dstLoc.PlacedFootprint.Footprint.Depth = 1;
            dstLoc.PlacedFootprint.Footprint.RowPitch = rowPitch;
            ID3D12GraphicsCommandList_CopyTextureRegion(cmd, &dstLoc, 0, 0, 0, &srcLoc, NULL);
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b);
        } else {
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
            ID3D12GraphicsCommandList_ResourceBarrier(cmd, 1, &b);
        }

        CHECK_HR(ID3D12GraphicsCommandList_Close(cmd));
        ID3D12CommandList *lists[1] = { (ID3D12CommandList *)cmd };
        ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
        CHECK_HR(IDXGISwapChain3_Present(sc, 0, 0));

        fenceVal++;
        CHECK_HR(ID3D12CommandQueue_Signal(queue, fence, fenceVal));
        UINT64 value = ID3D12Fence_GetCompletedValue(fence);
        if (value == UINT64_MAX) { fprintf(stderr, "Device removed during fence wait\n"); return 1; }
        if (value < fenceVal) {
            CHECK_HR(ID3D12Fence_SetEventOnCompletion(fence, fenceVal, ev));
            if (WaitForSingleObject(ev, 5000) != WAIT_OBJECT_0) { fprintf(stderr,"Fence wait failed or timed out\n"); return 1; }
        }
    }

    CloseHandle(ev);
    CHECK_HR(ID3D12Device_GetDeviceRemovedReason(dev));
    QueryPerformanceCounter(&t1);
    double secs = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;
    printf("Submitted %d frames (1280x720 -> 640x360 -> 1280x720) in %.3f s -> %.1f FPS\n", NFRAMES, secs, (double)NFRAMES / secs);

    void *mapped = NULL;
    D3D12_RANGE range = { 0, (SIZE_T)rowPitch * H };
    hr = ID3D12Resource_Map(rbuf, 0, &range, &mapped);
    if (SUCCEEDED(hr) && mapped) {
        const uint8_t *px = (const uint8_t *)mapped;
        const uint8_t *c = px + (H / 2) * rowPitch + (W / 2) * 4;
        const uint8_t *bg = px + 8 * rowPitch + 8 * 4;
        printf("Pixel verify: center RGBA=(%u,%u,%u,%u) bg RGBA=(%u,%u,%u,%u)\n",
               c[0], c[1], c[2], c[3], bg[0], bg[1], bg[2], bg[3]);
        int saved = save_bmp("dx12_rtx5070.bmp", px, W, H, (int)rowPitch);
        int pass = check_frame(px, rowPitch, W, H, NULL, NFRAMES - 1);
        ID3D12Resource_Unmap(rbuf, 0, NULL);
        if (!saved) { fprintf(stderr, "Saving readback failed\n"); return 1; }
        printf("DX12_VKD3D_PASS=%s\n", pass ? "YES" : "NO");
        return pass ? 0 : 2;
    }
    fprintf(stderr, "Readback Map failed: 0x%08lx\n", (unsigned long)hr);
    return 1;
}
