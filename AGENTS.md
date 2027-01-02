# AGENTS.md — win-stack

Windows gaming launchers (Wine / Sikarugir), `d3d12-vm-proxy`, `vk-arm64-thunk`, `hags-shim`, `nvngx`, Wine 11 builtin `nvcuda.dll` + `nvcuda.so`, and DX11/DX12/CUDA verification tests targeting an external **NVIDIA GeForce RTX 5070 (GB205)** eGPU over USB4/Thunderbolt via `../nvidia-linux-icd` (`nvidia-linux-d3d12`, the sole graphics backend).

## Repository Layout

| Path | Description |
| --- | --- |
| `sikarugir-rtx5070` | Non-destructive launcher targeting an existing Sikarugir `Steam.app` prefix via env vars (auto-enables `wine-cx26-opt`, auto-starts/reuses `nv-vm`, and halts it cleanly with `SIGTERM`). |
| `rtx5070-env.sh`, `rtx5070_session.py` | `nvidia-linux-d3d12` environment setup (`WINEMSYNC=1`, `WINEMSYNC_QLIMIT=1024`, `VKD3D_CONFIG` defaults), automatic per-game shader cache derivation (`glcache_<slug>.pack`), Wine overrides, and GSP-halt supervision. |
| `d3d12-vm-proxy/` | Wine 11 builtin PE `d3d12.dll` / `d3d12core.dll` + macOS `x86_64` `d3d12core.so` proxy forwarding D3D12 over `256 KiB` ping-pong shared-memory rings, fused `GfxDrawPack`/`CompDispPk`/`DescStream` ops, `ZONE_DMA32` 4 KB page-stitched `Map` fallback, and `sem_pool` to `nvidia-linux-icd`. |
| `vk-arm64-thunk/` | Thin `x86_64` Vulkan ICD shim (`libvulkan_nouveau_thunk.dylib`) talking to `nv-vm`, plus `vk_thunk_metal.m` (MetalFX + CAS), `vk_thunk_hud.m`, and `vk_thunk_mac_fg.m`. |
| `vkd3d-arm64-offload/` | Hosts `build/tools/widl` plus `build/vkd3d-proton-src` and `build/wine-widl-src` required by `nvidia-linux-icd`. |
| `hags-shim/` | Wine `D3DKMTQueryAdapterInfo` HAGS shim + `swtch_pri(0)`-free `NtYieldExecution` backoff, in-process `NtSetInformationThread` cache, `win32u.so` RPC cache, and engine-agnostic P-core worker QoS promotion. |
| `nvngx/` | Open-source Authenticode-signed NGX core loader (`nvngx.dll` / `_nvngx.dll` + `ngx_root.cer`). |
| `nvcuda-shim/` | Wine 11 builtin PE `nvcuda.dll` + macOS `x86_64` `nvcuda.so` targeting `nvgpu-brokerd` / `libnvgpu_compute.dylib`. |
| `scripts/build-sikarugir-cx26-opt.sh`, `patches/wine-cx26-opt/` | Builds the non-destructive `wine-cx26-opt/` CrossOver 26 performance overlay for Sikarugir Wine 11.0. |
| `tests/` | Windows x64 tests (`dx11_rtx5070_test.c`, `dx12_rtx5070_test.c`, `cuda_rtx5070_test.c`), `run_dx.py`, and offline `test_launchers.py`. |

Local third-party/runtime directories (`.gitignore`d — never commit): `d3d12-vm-dlls/`, `Wine Staging.app/`, `prefix-rtx5070/`, `dxvk-3.2.1/`, `vkd3d-proton-3.2/`, `dxvk-nvapi/`, `Vulkan-Loader/`, `vkquake-win64/`, `dxvk-cache-nvidia/`, tarballs, `.dll`/`.exe`/`.bmp` outputs.

## Developing & Safety Rules

- **Never modify `$HOME/Applications/Sikarugir/Steam.app`.** `sikarugir-rtx5070` must stay strictly non-destructive via environment overrides.
- **Keep `d3d12-vm-dlls/` safe:** `d3d12-vm-proxy/Makefile` `clean` must never delete `d3d12-vm-dlls/`.
- **Preserve `vkd3d-arm64-offload/build/{vkd3d-proton-src,wine-widl-src,tools/widl}`:** `nvidia-linux-icd` depends on them.
- **Keep `nvcuda-shim/nvcuda.c` and `nvcuda-shim/nvcuda_unix.c` in lockstep** with `nvcuda_unix.h`.
- **DART safety:** Stop Wine cleanly (`wineserver -k && wineserver -w`) before sending `SIGTERM` to `nv-vm`; never `kill -9` `nv-vm`.
- **Repo hygiene:** Never commit binaries, archives, caches, Wine prefixes, personal paths, or proprietary NVIDIA DLLs.

## Building & Testing

```bash
make thunk && make install-d3d12-proxy
make shim && make install-shim
make hags ngx tests
make check-offline
bash -n sikarugir-rtx5070 && bash -n rtx5070-env.sh
```
