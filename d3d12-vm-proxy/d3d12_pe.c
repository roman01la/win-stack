/* d3d12_pe.c — Thin Wine 11 builtin d3d12.dll forwarding straight to d3d12core.dll */
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vkd3d_d3d12.h>

extern HRESULT WINAPI D3D12VMCreateDevice(IUnknown *, D3D_FEATURE_LEVEL, REFIID, void **);
extern HRESULT WINAPI D3D12VMSerializeRootSignature(const D3D12_ROOT_SIGNATURE_DESC *, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob **, ID3DBlob **);
extern HRESULT WINAPI D3D12VMSerializeVersionedRootSignature(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *, ID3DBlob **, ID3DBlob **);
extern HRESULT WINAPI D3D12VMCreateRootSignatureDeserializer(LPCVOID, SIZE_T, REFIID, void **);
extern HRESULT WINAPI D3D12VMCreateVersionedRootSignatureDeserializer(LPCVOID, SIZE_T, REFIID, void **);
extern HRESULT WINAPI D3D12GetInterface(REFCLSID, REFIID, void **);

HRESULT WINAPI D3D12CreateDevice(IUnknown *pAdapter, D3D_FEATURE_LEVEL MinFL, REFIID riid, void **ppDevice) {
   return D3D12VMCreateDevice(pAdapter, MinFL, riid, ppDevice);
}

HRESULT WINAPI D3D12SerializeRootSignature(const D3D12_ROOT_SIGNATURE_DESC *pRS, D3D_ROOT_SIGNATURE_VERSION ver, ID3DBlob **ppBlob, ID3DBlob **ppErr) {
   return D3D12VMSerializeRootSignature(pRS, ver, ppBlob, ppErr);
}

HRESULT WINAPI D3D12SerializeVersionedRootSignature(const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *pRS, ID3DBlob **ppBlob, ID3DBlob **ppErr) {
   return D3D12VMSerializeVersionedRootSignature(pRS, ppBlob, ppErr);
}

HRESULT WINAPI D3D12GetDebugInterface(REFIID riid, void **ppv) {
   (void)riid; if (ppv) *ppv = NULL; return E_NOINTERFACE;
}

HRESULT WINAPI D3D12CreateRootSignatureDeserializer(LPCVOID src, SIZE_T sz, REFIID riid, void **ppv) {
   return D3D12VMCreateRootSignatureDeserializer(src, sz, riid, ppv);
}

HRESULT WINAPI D3D12CreateVersionedRootSignatureDeserializer(LPCVOID src, SIZE_T sz, REFIID riid, void **ppv) {
   return D3D12VMCreateVersionedRootSignatureDeserializer(src, sz, riid, ppv);
}

HRESULT WINAPI D3D12EnableExperimentalFeatures(UINT n, const IID *iids, void *cfg, UINT *cfgsz) {
   (void)n; (void)iids; (void)cfg; (void)cfgsz; return S_OK;
}

HRESULT WINAPI D3D12GetInterface_fwd(REFCLSID clsid, REFIID riid, void **ppv) {
   return D3D12GetInterface(clsid, riid, ppv);
}

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) {
   (void)inst; (void)reason; (void)reserved;
   return TRUE;
}
