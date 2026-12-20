# win-stack

> **Full Setup Guide:** See **[nvgpu-apple-kext/README.md](https://github.com/roman01la/nvgpu-apple-kext#readme)** for the complete end-to-end hardware, macOS/Recovery OS, firmware, Mesa NVK, and Windows gaming setup guide.

Windows gaming, Wine/Sikarugir launcher scripts, and a Wine 11 builtin PE `nvcuda.dll` + macOS `x86_64` `nvcuda.so` CUDA shim for running DirectX 11/12, Vulkan, and CUDA workloads on an external **NVIDIA GeForce RTX 5070 (GB205)** eGPU over USB4/Thunderbolt on Apple Silicon macOS.

This repository is part of a three-repo stack:

- **[nvgpu-apple-kext](https://github.com/roman01la/nvgpu-apple-kext)** — `NVGPUDirect.kext`, GSP-RM bring-up, compute/engine drivers, and multi-process `nvgpu-brokerd` (zero-copy `shm` + `/tmp/nvgpu_rtx5070.sock`).
- **[mesa-nvk-macos](https://github.com/roman01la/mesa-nvk-macos)** — macOS port of Mesa NVK + NAK producing Universal (`arm64` + `x86_64`) `libvulkan_nouveau.dylib`.
- **win-stack** *(this repo)* — Non-destructive Wine/Sikarugir launchers, Windows `nvcuda.dll` shim, Rosetta 2 Vulkan probe, and DX11/DX12/CUDA verification tests.

## Contents

| Path | Description |
| --- | --- |
| `sikarugir-rtx5070` | Non-destructive launcher targeting an existing Sikarugir `Steam.app` prefix without modifying the app bundle. Auto-starts/reuses `nvgpu-brokerd` and shuts it down cleanly via `SIGTERM`. |
| `wine-rtx5070` | Minimal launcher for standalone Wine Staging (`prefix-rtx5070`). |
| `nvcuda-shim/` | Wine 11 builtin PE `nvcuda.dll` (`nvcuda=b`) + macOS `x86_64` `nvcuda.so` Unix-callout library linking `libnvgpu_compute.dylib` over zero-copy `shm` + `/tmp/nvgpu_rtx5070.sock` (no TCP RPC). |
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
# Build Wine builtin nvcuda.dll + x86_64-unix/nvcuda.so and install into sikarugir-rtx5070-dlls/
make shim && make install-shim

# Build Windows DX11, DX12, and CUDA verification tests
make tests

# Optional: build Rosetta 2 x86_64 Vulkan probe
make probe
# Override include/lib paths if needed:
# make probe VULKAN_INC=/path/to/include VULKAN_LIB=/path/to/lib
```

## Usage

```bash
# Launch Sikarugir Steam on the RTX 5070
./sikarugir-rtx5070 --steam

# Launch a specific Steam appid
./sikarugir-rtx5070 --steam-app 2862860

# Run any Windows executable inside the Sikarugir prefix
./sikarugir-rtx5070 tests/dx12_rtx5070_test.exe
./sikarugir-rtx5070 tests/cuda_rtx5070_test.exe

# Run with standalone Wine Staging
./wine-rtx5070 tests/dx11_rtx5070_test.exe
```

### Environment Variables (`sikarugir-rtx5070`)

| Variable | Default | Description |
| --- | --- | --- |
| `SIKARUGIR_APP` | `$HOME/Applications/Sikarugir/Steam.app` | Path to Sikarugir app bundle |
| `WINEPREFIX` | `$SIKARUGIR_APP/Contents/SharedSupport/prefix` | Wine prefix path |
| `NVGPU_ROOT` | `../nvgpu-apple-kext` | Path to `nvgpu-apple-kext` checkout |
| `MESA_ROOT` | `../mesa-nvk-macos` | Path to `mesa-nvk-macos` checkout |
| `BROKER_BIN` | `$NVGPU_ROOT/compute/build/nvgpu-brokerd` | Path to `nvgpu-brokerd` binary |
| `NVK_ICD` | `$MESA_ROOT/build-macos/src/nouveau/vulkan/nouveau_devenv_icd.aarch64.json` | Vulkan ICD manifest path |
| `DLL_ROOT` | `./sikarugir-rtx5070-dlls` | Root directory for Windows override DLLs |
| `DXVK_NVAPI_ALLOW_OTHER_DRIVERS` | `1` | Allow DXVK-NVAPI on NVK |
| `DXVK_NVAPI_GPU_ARCH` | `GB200` | Reported NVIDIA GPU architecture |
| `DXVK_NVAPI_DRIVER_VERSION` | `57283` | Reported driver version string |
| `NVK_EXPERIMENTAL` | `dlss,dlss_backwards_compat` | Experimental NVK feature flags |
| `NVGPU_NO_BAR1` | unset | Set to `1` to disable BAR1 WC mapping |

## License

MIT License — see [LICENSE](LICENSE).
