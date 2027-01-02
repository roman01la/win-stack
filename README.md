# win-stack

> **Full Setup Guide & `.pkg` Installer:** See **[nvgpu-apple-kext/README.md](https://github.com/roman01la/nvgpu-apple-kext#readme)** for hardware, macOS/Recovery OS, firmware, and Windows gaming setup, or install **[`NVGPU-macOS-1.2.7-macOS15-arm64.pkg`](https://github.com/roman01la/nvgpu-installer/releases/latest)** directly for a zero-toolchain setup.

Windows gaming, Wine/Sikarugir launcher scripts, `d3d12-vm-proxy`, `vk-arm64-thunk`, `hags-shim`, `nvngx`, and a Wine 11 builtin PE `nvcuda.dll` + macOS `x86_64` `nvcuda.so` CUDA shim for running DirectX 11/12, Vulkan, and CUDA workloads on an external **NVIDIA GeForce RTX 5070 (GB205)** eGPU over USB4/Thunderbolt on Apple Silicon macOS.

Part of the five-repo NVGPU stack:

- **[nvgpu-apple-kext](https://github.com/roman01la/nvgpu-apple-kext)** — `NVGPUDirect.kext`, GSP-RM bring-up, compute/engine drivers, and `nvgpu-brokerd` (used by standalone CUDA workloads).
- **[nvidia-linux-icd](https://github.com/roman01la/nvidia-linux-icd)** — Hypervisor.framework ARM64 Linux micro-VM (`nv-vm`) running the official NVIDIA 620.85.02 ARM64 Linux Vulkan ICD + native ARM64 VKD3D-Proton 3.2 (`nvidia-linux-d3d12`, the sole graphics backend).
- **[mesa-nvk-macos](https://github.com/roman01la/mesa-nvk-macos)** — Native macOS port of open-source Mesa NVK + NAK producing Universal `libvulkan_nouveau.dylib`.
- **win-stack** *(this repo)* — Non-destructive Wine/Sikarugir launchers, `d3d12-vm-proxy`, `vk-arm64-thunk`, `vkd3d-arm64-offload`, `hags-shim`, `nvngx`, Windows `nvcuda.dll` shim, and DX11/DX12/CUDA verification tests.
- **[nvgpu-installer](https://github.com/roman01la/nvgpu-installer)** — Self-contained macOS `.pkg` installer, `nvgpu` CLI, and zero-Terminal **NVGPU Monitor** menu-bar app.

## Contents

| Path | Description |
| --- | --- |
| `sikarugir-rtx5070` | Non-destructive launcher targeting an existing Sikarugir `Steam.app` prefix without modifying the app bundle. Auto-enables the `wine-cx26-opt` CrossOver 26 overlay, auto-starts/reuses `nv-vm`, and shuts it down cleanly via `SIGTERM`. |
| `rtx5070-env.sh`, `rtx5070_session.py` | Shared `nvidia-linux-d3d12` environment setup (`WINEMSYNC=1`, `WINEMSYNC_QLIMIT=1024`, `VKD3D_CONFIG` defaults), automatic per-game shader cache selection, Wine override configuration, and clean GSP-halt session supervisor. |
| `d3d12-vm-proxy/` | Wine 11 builtin PE `d3d12.dll` / `d3d12core.dll` + macOS `x86_64` `d3d12core.so` proxy forwarding D3D12 over lock-free `256 KiB` ping-pong shared-memory rings, super-batched `GfxDrawPack`/`CompDispPk`/`DescStream` packets, zero-copy `ZONE_DMA32` 4 KB page-stitched `Map` fallback, per-CL state elision, async PSO creation, zero-IPC `sem_pool`, and adaptive YCoCg Metal WSI to `nvidia-linux-icd`. |
| `vk-arm64-thunk/` | Thin `x86_64` Vulkan ICD shim (`libvulkan_nouveau_thunk.dylib`) forwarding DXVK/Vulkan/surface creation calls to `nv-vm`, plus shared Metal presentation (`vk_thunk_metal.m` with MetalFX SpatialScaler + CAS), optional zero-RTX-cost overlay (`vk_thunk_hud.m`), and Mac-side optical-flow 2× frame generation (`vk_thunk_mac_fg.m`). |
| `vkd3d-arm64-offload/` | Hosts `build/tools/widl` plus the `build/vkd3d-proton-src` and `build/wine-widl-src` trees used by `nvidia-linux-icd` to cross-build guest ARM64 Linux `libvkd3d-proton.a`. |
| `hags-shim/` | Universal (`x86_64` + `arm64`) `DYLD_INSERT_LIBRARIES` shim exposing WDDM 2.7/3.0 HAGS caps (`D3DKMTQueryAdapterInfo`) for DLSS 4 Multi-Frame Generation, plus Rosetta 2 / Wine CPU scheduling optimizations (`swtch_pri(0)`-free progressive `NtYieldExecution` backoff, engine-agnostic Win32 → macOS P-core QoS worker promotion, in-process `NtSetInformationThread` cache, and `win32u.so` `WindowFromPoint`/`ValidateRect` RPC cache). |
| `nvngx/` | Open-source MIT NGX core loader (`nvngx.dll` / `_nvngx.dll`) with deterministic Authenticode PE signing (`sign_pe_authenticode.py` + `ngx_root.cer` root-store registration for `WinVerifyTrust` titles), powering DLSS 4 Super Resolution, Ray Reconstruction, and 2×–4× Multi-Frame Generation. |
| `nvcuda-shim/` | Wine 11 builtin PE `nvcuda.dll` (`nvcuda=b`) + macOS `x86_64` `nvcuda.so` Unix-callout library linking `libnvgpu_compute.dylib`. |
| `scripts/build-sikarugir-cx26-opt.sh`, `patches/wine-cx26-opt/` | Builds the non-destructive `wine-cx26-opt/` CrossOver 26 + Proton performance overlay for Sikarugir Wine 11.0 (native `arm64` `wineserver` with `LATENCY_QOS_TIER_0` Mach pump + `SetCursorPos` throttle, `WINEMSYNC_QLIMIT=1024`, zero-syscall MSync wakeups & lazy `NtQuerySystemTime`, user-space 1 GHz `RDTSC` QPC, 128 B `futex_queue` + zero-lock `SRWLOCK` wakes, per-thread heap magazine, Proton zero-RPC MSync IOCP polls / `.mrdata` exception directory table / 60s threadpool timeout, and `win32u`/`kernelbase` rawinput & TZ caches). |
| `tests/` | Windows x64 test binaries (`dx11_rtx5070_test.c`, `dx12_rtx5070_test.c`, `cuda_rtx5070_test.c`), `run_dx.py`, and offline `test_launchers.py`. |

## Runtime Layout (`d3d12-vm-dlls/`, Not Committed)

- `d3d12-vm-dlls/x86_64-windows/`:
  - `d3d12.dll`, `d3d12core.dll` (built from `d3d12-vm-proxy/` via `make install-d3d12-proxy`)
  - DXVK **3.2.1** (`dxgi.dll`, `d3d8.dll`, `d3d9.dll`, `d3d10core.dll`, `d3d11.dll`)
  - DXVK-NVAPI **v0.9.3** (`nvapi64.dll`, `nvofapi64.dll`)
  - `nvcuda.dll` (`nvcuda=b`, built from `nvcuda-shim/` via `make install-shim`)
  - `nvngx.dll` / `_nvngx.dll` (`nvngx/install-ngx.sh` or user-supplied)
- `d3d12-vm-dlls/x86_64-unix/`:
  - `d3d12core.so` (`d3d12-vm-proxy/`)
  - `nvcuda.so` (`nvcuda-shim/`)
- `d3d12-vm-dlls/i386-windows/`:
  - 32-bit DXVK **3.2.1** (`dxgi.dll`, `d3d8.dll`, `d3d9.dll`, `d3d10core.dll`, `d3d11.dll`) and `nvapi.dll`

## Building

```bash
make thunk && make install-d3d12-proxy
make shim && make install-shim
make hags ngx cx26-opt tests
```

## Verification

```bash
make check-offline
python3 tests/run_dx.py dx11
python3 tests/run_dx.py dx12
python3 tests/run_dx.py nvapi
python3 tests/run_dx.py nvofapi
```

## Usage

```bash
# Launch Sikarugir Steam (automatic per-game shader caches in ~/.cache/nvidia-linux-icd/glcache_<game>.pack)
./sikarugir-rtx5070 --steam

# Launch a specific Steam appid
./sikarugir-rtx5070 --steam-app 1643320

# Optional HUD (native render resolution + pre-FG native FPS + final post-FG FPS + game/wineserver RAM),
# MetalFX SpatialScaler upscaling, and Mac-side 2x optical-flow FG:
NV_HUD=1 NVGPU_METALFX_UPSCALE=1 ./sikarugir-rtx5070 --steam-app 1091500
NV_HUD=1 NVGPU_MAC_FG=1 ./sikarugir-rtx5070 --steam-app 1449560
```

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `NV_GLCACHE_FILE` | auto per-game (`~/.cache/nvidia-linux-icd/glcache_<slug>.pack`) | Explicit override for the persistent NVIDIA `GLCache` + `vkd3d-proton` shader cache pack |
| `NV_HUD` | unset (`off`) | Set `1`, `tl`, `tr`, `bl`, or `br` to enable the zero-RTX-cost Metal overlay (native render → output resolution, pre-FG `NATIVE` FPS + final post-FG `FPS`, active tags, GPU/CPU telemetry, and game/`wineserver` RAM); also live-configurable via `~/.config/nvgpu/settings.conf` / `NVGPU Monitor.app` |
| `NVGPU_METALFX_UPSCALE` | `auto` | Set `auto` (sub-native → live Retina backing pixels), `dlss` (only when DLSS SR/RR is active), `2x`/float scale, `WxH`, or `0`/`off` |
| `NVGPU_METALFX_CAS` / `NVGPU_CAS_SHARPEN` | `auto` | Set `auto` (`0.25` when DLSS SR/RR is active, `0.45` otherwise) or `0.0`..`1.0` |
| `NVGPU_MAC_FG` | `auto` | Set `auto` (enables Apple Silicon 2× optical-flow FG for non-DLSS-FG games with refresh-ceiling hysteresis; respects in-game FG setting for DLSS-FG games), `1`/`on`, or `0`/`off` |
| `RTX5070_HAGS_SHIM` | `1` | Set `0` to disable `libwine_hags_shim.dylib` |
| `SIKARUGIR_APP` | `$HOME/Applications/Sikarugir/Steam.app` | Path to Sikarugir app bundle |
| `WINEPREFIX` | `$SIKARUGIR_APP/Contents/SharedSupport/prefix` | Wine prefix path |
| `NV_VM_ROOT` | `../nvidia-linux-icd` | Path to `nvidia-linux-icd` checkout (`nv-vm`, `initrd_vkd.cpio`, `nv_vm_vkd.dtb`) |
| `DLL_ROOT` | `./d3d12-vm-dlls` | Root directory for Windows override DLLs |
| `STEAM_ENABLE_GPU` | unset | Steam runs with `-cef-disable-gpu` by default to save ~128 MiB of DART GART; set `1` to re-enable |

## License

MIT License — see [LICENSE](LICENSE).
