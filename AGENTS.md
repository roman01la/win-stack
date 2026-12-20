# AGENTS.md — win-stack

Windows gaming launchers (Wine / Sikarugir), a Wine 11 builtin `nvcuda.dll` + macOS `x86_64` Unix-callout `nvcuda.so` backend, and DX11/DX12/CUDA verification tests for running Windows titles on an external **NVIDIA GeForce RTX 5070 (GB205)** eGPU via `../nvgpu-apple-kext` and `../mesa-nvk-macos`.

## Repository Layout

| Path | Description |
| --- | --- |
| `sikarugir-rtx5070` | Non-destructive launcher targeting an existing Sikarugir `Steam.app` prefix via env vars (auto-starts/reuses `nvgpu-brokerd` and halts it with `SIGTERM`). |
| `wine-rtx5070` | Minimal launcher for standalone Wine Staging (`prefix-rtx5070`). |
| `nvcuda-shim/` | Wine 11 builtin PE `nvcuda.dll` + macOS `x86_64` Unix-callout `nvcuda.so` (`nvcuda_unix.{h,c}`) calling `libnvgpu_compute.dylib` directly over zero-copy `shm` + `/tmp/nvgpu_rtx5070.sock` (no TCP/Winsock). |
| `tests/` | Windows `x64` tests: `dx11_rtx5070_test.c`, `dx12_rtx5070_test.c`, `cuda_rtx5070_test.c`, and `Makefile`. |
| `vk_x64_probe.c` | Minimal Rosetta 2 `x86_64` Vulkan physical device probe. |
| `Makefile` | Top-level build delegating to `nvcuda-shim`, `tests`, and `vk_x64_probe`. |

Local third-party/runtime directories (`.gitignore`d — never commit): `sikarugir-rtx5070-dlls/`, `Wine Staging.app/`, `prefix-rtx5070/`, `dxvk-3.2.1/`, `vkd3d-proton-3.2/`, `dxvk-nvapi/`, `Vulkan-Loader/`, `vkquake-win64/`, `dxvk-cache/`, `vkd3d-cache/`, tarballs, `.dll`/`.exe`/`.bmp` outputs.

## Developing & Safety Rules

- **Never modify `$HOME/Applications/Sikarugir/Steam.app`.** `sikarugir-rtx5070` must stay strictly non-destructive via environment overrides.
- **Wine DLL search gotcha:** `WINEDLLPATH` is searched for Wine builtin (`b`) DLLs and paired `x86_64-unix/*.so` Unix libraries (used by `nvcuda=b`). Native (`n`) DLL overrides require `WINEPATH` containing `Z:\...\sikarugir-rtx5070-dlls\x86_64-windows` (already configured in `sikarugir-rtx5070`).
- **Keep `nvcuda-shim/nvcuda.c` and `nvcuda-shim/nvcuda_unix.c` in lockstep** with `nvcuda_unix.h`, the 96-byte `RawSassHdr` layout (`code_size` at offset `28`, `name[64]` at offset `32`), and `pb_hdr_incr()` INCR opcode `(1U << 29)`. Never call `nvgpu_vk_vram_write_pramin()` from `nvcuda.so` (upload code via GART staging + `0xCAB5` CE DMA).
- **DART safety:** Stop Wine cleanly (`wineserver -k && wineserver -w`) before sending `SIGTERM` to `nvgpu-brokerd`; never `kill -9` the broker.
- **Repo hygiene:** Never commit binaries (`.dll`, `.exe`, `.bmp`), archives, caches, Wine prefixes, personal paths, game-specific paths, or proprietary NVIDIA DLLs (`nvngx*.dll`). Keep launcher paths script-relative or env-overridable.

## Building

Requires `mingw-w64` (`x86_64-w64-mingw32-gcc`) and macOS `clang`:
```bash
# Build and install Wine builtin nvcuda.dll + x86_64-unix/nvcuda.so
make shim && make install-shim

# Build Windows DX11, DX12, and CUDA tests
make tests

# Optional: build Rosetta 2 x86_64 Vulkan probe
make probe
# (Override VULKAN_INC / VULKAN_LIB if needed.)

# Syntax-check launcher scripts
bash -n sikarugir-rtx5070 && bash -n wine-rtx5070
```

## Running & Testing

`sikarugir-rtx5070` auto-starts `nvgpu-brokerd` (if not already running) and sends `SIGTERM` on exit after `wineserver -w`. When running multiple tests back-to-back, wrap them in a single self-cleaning script with a `trap` running `wineserver -k`, `wineserver -w`, and `kill -TERM $BROKER_PID` (verify `CPUCTL=0x000002a0`).

```bash
# DX11 (DXVK 3.2.1)
./sikarugir-rtx5070 tests/dx11_rtx5070_test.exe

# DX12 (VKD3D-Proton 3.2) — expect DX12_VKD3D_PASS=YES
./sikarugir-rtx5070 tests/dx12_rtx5070_test.exe

# CUDA Driver API (builtin nvcuda.dll -> nvcuda.so -> nvgpu-brokerd, zero TCP) — expect CUDA_RTX5070_PASS=YES
./sikarugir-rtx5070 tests/cuda_rtx5070_test.exe

# DXVK-NVAPI (v0.9.3) — expect 92 assertions passed, Blackwell 0x000001b0
./sikarugir-rtx5070 dxvk-nvapi/x64/nvapi64-tests.exe

# Launch Steam or a specific Steam appid
./sikarugir-rtx5070 --steam
./sikarugir-rtx5070 --steam-app <appid>
```

Useful env overrides: `SIKARUGIR_APP`, `WINEPREFIX`, `NVGPU_ROOT`, `MESA_ROOT`, `BROKER_BIN`, `NVK_ICD`, `DLL_ROOT`, `DXVK_NVAPI_ALLOW_OTHER_DRIVERS`, `DXVK_NVAPI_GPU_ARCH`, `DXVK_NVAPI_DRIVER_VERSION`, `NVK_EXPERIMENTAL`, `NVGPU_NO_BAR1`.
