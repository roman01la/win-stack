# win-stack

> **Full Setup Guide:** See **[nvgpu-apple-kext/README.md](https://github.com/roman01la/nvgpu-apple-kext#readme)** for the complete end-to-end hardware, macOS/Recovery OS, firmware, Mesa NVK, and Windows gaming setup guide.

Windows gaming, Wine/Sikarugir launcher scripts, and a Wine 11 builtin PE `nvcuda.dll` + macOS `x86_64` `nvcuda.so` CUDA shim for running DirectX 11/12, Vulkan, and CUDA workloads on an external **NVIDIA GeForce RTX 5070 (GB205)** eGPU over USB4/Thunderbolt on Apple Silicon macOS.

This repository is part of a four-repo stack:

- **[nvgpu-apple-kext](https://github.com/roman01la/nvgpu-apple-kext)** — `NVGPUDirect.kext`, GSP-RM bring-up, compute/engine drivers, and multi-process `nvgpu-brokerd` (zero-copy `shm` + `/tmp/nvgpu_rtx5070.sock`).
- **[nvidia-linux-icd](https://github.com/roman01la/nvidia-linux-icd)** — Hypervisor.framework ARM64 Linux micro-VM (`nv-vm`) running the official NVIDIA 620.85.02 ARM64 Linux Vulkan ICD + native ARM64 VKD3D-Proton 3.2 (default `NVK_BACKEND=nvidia-linux-d3d12`).
- **[mesa-nvk-macos](https://github.com/roman01la/mesa-nvk-macos)** — macOS port of Mesa NVK + NAK producing Universal (`arm64` + `x86_64`) `libvulkan_nouveau.dylib` (`NVK_BACKEND=nvk`).
- **win-stack** *(this repo)* — Non-destructive Wine/Sikarugir launchers, `d3d12-vm-proxy`, `vk-arm64-thunk`, `hags-shim`, `nvngx`, Windows `nvcuda.dll` shim, and DX11/DX12/CUDA verification tests.

## Contents

| Path | Description |
| --- | --- |
| `sikarugir-rtx5070` | Non-destructive launcher targeting an existing Sikarugir `Steam.app` prefix without modifying the app bundle. Auto-starts/reuses `nv-vm` (default) or `nvgpu-brokerd` and shuts it down cleanly via `SIGTERM`. |
| `wine-rtx5070` | Minimal launcher for standalone Wine Staging (`prefix-rtx5070`). |
| `rtx5070-env.sh`, `rtx5070_session.py` | Shared backend selector (`nvidia-linux-d3d12` default, `nvidia-linux`, `nvk`), Wine override configuration, and clean GSP-halt session supervisor. |
| `d3d12-vm-proxy/` | Wine 11 builtin PE `d3d12.dll` / `d3d12core.dll` + macOS `x86_64` `d3d12core.so` proxy forwarding D3D12 over lock-free shared-memory rings, zero-IPC `sem_pool`, fast-lane RPC channels, deterministic query caches, and `YCoCg-422` Metal WSI to `nvidia-linux-icd`'s guest ARM64 VKD3D-Proton 3.2 server. |
| `hags-shim/` | Wine `D3DKMTQueryAdapterInfo` (`KMTQAITYPE_WDDM_2_7_CAPS`) Hardware-Accelerated GPU Scheduling shim enabling DLSS 4 Frame Generation / Multi-Frame Generation options in Windows games. |
| `nvngx/`, `ptxjit/` | Open-source NGX core loader (`nvngx.dll`) and CUDA `ptxas` `sm_120` JIT cubin cache tooling. |
| `nvcuda-shim/` | Wine 11 builtin PE `nvcuda.dll` (`nvcuda=b`) + macOS `x86_64` `nvcuda.so` Unix-callout library linking `libnvgpu_compute.dylib` over zero-copy `shm` + `/tmp/nvgpu_rtx5070.sock` (no TCP RPC). |
| `vk-arm64-thunk/` | Native `arm64` Vulkan host daemon (`nvk-vkd`) + thin `x86_64` ICD shim (`libvulkan_nouveau_thunk.dylib`) forwarding Vulkan calls over lock-free `MAP_SHARED` POSIX `shm` SPSC rings + zero-copy `CAMetalLayer` WSI + local descriptor packing (also used by `NVK_BACKEND=nvidia-linux`). |
| `vkd3d-arm64-offload/` | Native `arm64` `vkd3d-shader`/`dxil-spirv` compiler dylib (`libvkd3d_shader_arm64.dylib`) + Wine 11 builtin `vkd3d_arm64_bridge.dll`/`.so` + VKD3D-Proton 3.2 cross-build script moving DXBC/DXIL→SPIR-V compilation off Rosetta 2. |
| `scripts/build-arm64-wineserver.sh` | Builds a native `arm64` `wineserver` for Wine Staging 11.23 with `WINESERVER_X86_64_CLIENTS=1` (backs up the original binary as `wineserver.x86_64`). |
| `tests/` | Windows x64 test binaries (`dx11_rtx5070_test.c`, `dx12_rtx5070_test.c`, `cuda_rtx5070_test.c`). |
| `vk_x64_probe.c` | Minimal Rosetta 2 `x86_64` Vulkan physical device enumeration probe. |
| `Makefile` | Top-level build delegating to `nvcuda-shim`, `tests`, and `vk_x64_probe`. |

## Prerequisites

- Apple Silicon Mac with **Rosetta 2** enabled
- Built & loaded `NVGPUDirect.kext` + `nvgpu-brokerd` from [nvgpu-apple-kext](https://github.com/roman01la/nvgpu-apple-kext)
- Built Universal (`arm64` + `x86_64`) `libvulkan_nouveau.dylib` and `nouveau_devenv_icd.aarch64.json` from [mesa-nvk-macos](https://github.com/roman01la/mesa-nvk-macos)
- `mingw-w64` (`x86_64-w64-mingw32-gcc`) for building `nvcuda.dll` and the Windows tests
- Sikarugir (`$HOME/Applications/Sikarugir/Steam.app`) or Wine Staging (`./Wine Staging.app`)

## Third-Party Runtime Layout (Not Committed)

Third-party binaries, Wine prefixes, and proprietary files are intentionally excluded via `.gitignore`. Populate `sikarugir-rtx5070-dlls/` locally with:

- `sikarugir-rtx5070-dlls/x86_64-windows/`:
  - DXVK **3.2.1** (`dxgi.dll`, `d3d8.dll`, `d3d9.dll`, `d3d10core.dll`, `d3d11.dll`)
  - VKD3D-Proton **3.2** (`d3d12.dll`, `d3d12core.dll`)
  - DXVK-NVAPI **v0.9.3** (`nvapi64.dll`, `nvofapi64.dll`)
  - `nvcuda.dll` *(Wine 11 builtin PE, `nvcuda=b`, built from `nvcuda-shim/` via `make install-shim`)*
  - *(Optional, user-supplied proprietary binaries)* `nvngx.dll` / `_nvngx.dll` for DLSS titles
- `sikarugir-rtx5070-dlls/x86_64-unix/`:
  - `nvcuda.so` *(macOS `x86_64` Unix-callout library paired with `nvcuda.dll`, built and installed via `make install-shim`)*
- `sikarugir-rtx5070-dlls/i386-windows/`:
  - DXVK **3.2.1**, VKD3D-Proton **3.2**, and DXVK-NVAPI **v0.9.3** (`nvapi.dll`)
- Universal Khronos **Vulkan-Loader v1.4.341** installed for Rosetta 2 `x86_64` processes (e.g., `/usr/local/lib/libvulkan.dylib`).

## Building

```bash
# Build and install D3D12-in-VM proxy (d3d12.dll, d3d12core.dll, d3d12core.so -> d3d12-vm-dlls/)
make -C d3d12-vm-proxy install

# Build Wine builtin nvcuda.dll + x86_64-unix/nvcuda.so and install into sikarugir-rtx5070-dlls/
make shim && make install-shim

# Build Windows DX11, DX12, and CUDA verification tests
make tests

# Optional: build Rosetta 2 x86_64 Vulkan probe
make probe
# Override include/lib paths if needed:
# make probe VULKAN_INC=/path/to/include VULKAN_LIB=/path/to/lib
```

## Verification

Rebuild both shim components against the updated compute library. Clients and broker must agree on protocol v3. CUDA version 12080 describes a subset. Tests exercise contexts, pinned memory, copies, fills, events and precompiled sm_120 kernels. Pageable copies may block. PTX JIT, general relocations and arbitrary page registration are unavailable.

```sh
make -C nvcuda-shim check TEST_CFLAGS=-fsanitize=address,undefined
python3 -B tests/test_launchers.py
python3 tests/run_dx.py dx11
python3 tests/run_dx.py dx12
python3 tests/run_dx.py nvapi
python3 tests/run_dx.py nvofapi
./wine-rtx5070 tests/cuda_rtx5070_test.exe
```

The runner stages native DLLs next to a temporary copy of the test and logs their paths and hashes. It prefers `dxvk-3.2.1/x64`, `vkd3d-proton-3.2/x64` and `dxvk-nvapi/x64`. Use `DXVK_X64` or `VKD3D_X64` to select other builds. Both launchers inspect the Wine builtin marker at offset 64 of each renderer DLL in `DLL_ROOT`. Wine requires `b` for marked DXVK and VKD3D builds and `n` for native builds. A native-only override can cause `dxgi.dll` to fail with `c0000135` before device creation. The launcher prints the selected overrides. Mixed 32-bit and 64-bit builds use `n,b` for that DLL. Set `RTX5070_D3D_MODE=native` for native application-local DLLs or `builtin` to require Wine builtins. The staged test runner explicitly selects native mode. Inspect the logged Vulkan vendor, device and driver ID. Wine can give an NVIDIA device the host Mac display name. NVAPI checks alone do not establish title compatibility or DLSS.

## Usage

```bash
# Launch Sikarugir Steam on the RTX 5070 (defaults to NVK_BACKEND=nvidia-linux-d3d12)
./sikarugir-rtx5070 --steam

# Launch a specific Steam appid
./sikarugir-rtx5070 --steam-app 1643320

# Switch backends explicitly
NVK_BACKEND=nvidia-linux-d3d12 ./sikarugir-rtx5070 tests/dx12_rtx5070_test.exe  # Default: NVIDIA 620.85.02 VM + native ARM64 VKD3D-Proton
NVK_BACKEND=nvidia-linux       ./sikarugir-rtx5070 tests/dx12_rtx5070_test.exe  # NVIDIA 620.85.02 VM via Vulkan thunk
NVK_BACKEND=nvk                ./sikarugir-rtx5070 tests/dx12_rtx5070_test.exe  # Open-source Mesa NVK + NAK

# Run any Windows executable inside the Sikarugir prefix
python3 tests/run_dx.py dx12 --launcher sikarugir-rtx5070
./sikarugir-rtx5070 tests/cuda_rtx5070_test.exe

# Run with standalone Wine Staging
python3 tests/run_dx.py dx11
```

### Environment Variables (`sikarugir-rtx5070`)

| Variable | Default | Description |
| --- | --- | --- |
| `NVK_BACKEND` | `nvidia-linux-d3d12` | Backend selector: `nvidia-linux-d3d12` (default: official NVIDIA 620.85.02 ARM64 Linux VM + native ARM64 VKD3D-Proton 3.2), `nvidia-linux` (official NVIDIA VM via Vulkan thunk), or `nvk` (open-source Mesa NVK+NAK) |
| `SIKARUGIR_APP` | `$HOME/Applications/Sikarugir/Steam.app` | Path to Sikarugir app bundle |
| `WINEPREFIX` | `$SIKARUGIR_APP/Contents/SharedSupport/prefix` | Wine prefix path |
| `NVGPU_ROOT` | `../nvgpu-apple-kext` | Path to `nvgpu-apple-kext` checkout |
| `NV_VM_ROOT` | `../nvidia-linux-icd` | Path to `nvidia-linux-icd` checkout (`nv-vm`, `initrd_vkd.cpio`, `nv_vm_vkd.dtb`) |
| `MESA_ROOT` | `../mesa-nvk-macos` | Path to `mesa-nvk-macos` checkout |
| `NV_GLCACHE_FILE` | `~/.cache/nvidia-linux-icd/glcache.pack` | Persistent NVIDIA `GLCache` + `vkd3d-proton` shader cache pack used by `nvidia-linux-d3d12` / `nvidia-linux` |
| `BROKER_BIN` | `$NVGPU_ROOT/compute/build/nvgpu-brokerd` | Path to `nvgpu-brokerd` binary (used by `NVK_BACKEND=nvk`) |
| `NVK_ICD` | `$THUNK_ICD` (when thunk enabled) else `$NVK_REAL_ICD` | Vulkan ICD manifest path (explicit override disables auto-thunk) |
| `NVK_USE_ARM64_THUNK` | `1` for `nvidia-linux*`, `0` for `nvk` | Route Vulkan through `nv-vm` / `nvk-vkd`; set `0` under `nvk` to use in-process `nouveau_devenv_icd.aarch64.json` + `nvk-shaderd` |
| `NVGPU_DIRECT` | `0` | Opt-in in-process direct GPU mode for `nvk` thunk (`nvk-vkd` owns GSP-RM directly without `nvgpu-brokerd`) |
| `NVK_NO_VKD3D_OFFLOAD` | unset | Set `1` to disable VKD3D-Proton DXBC/DXIL offload to `nvk-vkd` and compile locally in `x86_64` |
| `DLL_ROOT` | `./d3d12-vm-dlls` (`nvidia-linux-d3d12`) or `./sikarugir-rtx5070-dlls` | Root directory for Windows override DLLs |
| `DXVK_NVAPI_ALLOW_OTHER_DRIVERS` | `1` | Allow DXVK-NVAPI on NVK / VM backends |
| `DXVK_NVAPI_GPU_ARCH` | `GB200` (`nvidia-linux*`) / `AD100` (`nvk`) | Reported NVIDIA GPU architecture |
| `DXVK_NVAPI_DRIVER_VERSION` | `57283` | Reported driver version string |
| `NVK_EXPERIMENTAL` | `dlss,dlss_backwards_compat` | Experimental NVK feature flags |
| `NVGPU_REMOTE_BAR1` | enabled (`1`) | Remote 176 MiB WC BAR1 pool is enabled by default for `nvk`; set `0` (or `NVGPU_NO_BAR1=1`) to disable |
| `STEAM_ENABLE_GPU` | unset | Steam runs with `-cef-disable-gpu` by default to save ~128 MiB of Apple DART GART; set `1` to re-enable CEF GPU acceleration |

*(Note: `rtx5070-env.sh` appends `no_gpu_upload_heap` to `VKD3D_CONFIG` by default so small `GPU_UPLOAD_HEAP` support does not disable VKD3D-Proton `UPLOAD → BAR1` VRAM promotion.)*

## License

MIT License — see [LICENSE](LICENSE).
