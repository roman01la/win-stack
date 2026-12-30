# Shared by sikarugir-rtx5070 and wine-rtx5070.
NVGPU_ROOT="${NVGPU_ROOT:-$WIN_STACK/../nvgpu-apple-kext}"
MESA_ROOT="${MESA_ROOT:-$WIN_STACK/../mesa-nvk-macos}"

BROKER_BIN="${BROKER_BIN:-$NVGPU_ROOT/compute/build/nvgpu-brokerd}"
export NVGPU_BROKER_SOCK="${NVGPU_BROKER_SOCK:-${BROKER_SOCK:-/tmp/nvgpu_rtx5070.sock}}"
BROKER_LOG="${BROKER_LOG:-/tmp/nvgpu_broker_sikarugir.log}"
SHADERD_BIN="${SHADERD_BIN:-$MESA_ROOT/build-macos/src/nouveau/vulkan/nvk-shaderd}"
export NVK_SHADERD_SOCK="${NVK_SHADERD_SOCK:-/tmp/nvk_shaderd.sock}"
SHADERD_LOG="${SHADERD_LOG:-/tmp/nvk_shaderd.log}"
_USER_NVK_ICD="${NVK_ICD:-}"
NVK_REAL_ICD="${NVK_REAL_ICD:-$MESA_ROOT/build-macos/src/nouveau/vulkan/nouveau_devenv_icd.aarch64.json}"
VKD_BIN="${VKD_BIN:-$WIN_STACK/vk-arm64-thunk/build/nvk-vkd}"
export NVK_VKD_SOCK="${NVK_VKD_SOCK:-/tmp/nvk_vkd.sock}"
VKD_LOG="${VKD_LOG:-/tmp/nvk_vkd.log}"
THUNK_ICD="${THUNK_ICD:-$WIN_STACK/vk-arm64-thunk/build/nouveau_thunk_icd.x86_64.json}"
# Backend selector:
#   "nvidia-linux-d3d12" (default: official NVIDIA 620.85.02 ARM64 Linux + native vkd3d-proton 3.2 in VM)
#   "nvidia-linux"       (official NVIDIA 620.85.02 ARM64 Linux driver via Vulkan thunk)
#   "nvk"                (Mesa NVK+NAK)
export NVK_BACKEND="${NVK_BACKEND:-nvidia-linux-d3d12}"
if [[ "$NVK_BACKEND" == "nvidia-linux-d3d12" ]]; then
    export NVK_BACKEND="nvidia-linux"
    export NVK_D3D12_VM="1"
fi
export NVK_D3D12_VM="${NVK_D3D12_VM:-0}"
NV_VM_ROOT="${NV_VM_ROOT:-$WIN_STACK/../nvidia-linux-icd}"
NV_VM_BIN="${NV_VM_BIN:-$NV_VM_ROOT/build/nv-vm}"
NV_VM_KERNEL="${NV_VM_KERNEL:-$NV_VM_ROOT/linux-guest/kernel/Image}"
NV_VM_DTB="${NV_VM_DTB:-$NV_VM_ROOT/build/nv_vm_vkd.dtb}"
NV_VM_INITRD="${NV_VM_INITRD:-$NV_VM_ROOT/build/initrd_vkd.cpio}"
NV_VM_LOG="${NV_VM_LOG:-/tmp/nvvm_vkd.log}"

# Default to in-process NVK + multi-core arm64 nvk-shaderd + parallel DXIL-only
# vkd3d-arm64-offload (faster on macOS 15.6: 36.14 FPS / 98% GPU vs 29.41 FPS /
# 78.7% GPU for the cross-process thunk). Opt into NVK_USE_ARM64_THUNK=1 explicitly
# or automatically when NVGPU_DIRECT=1 or NVK_BACKEND=nvidia-linux is requested.
if [[ "$NVK_BACKEND" == "nvidia-linux" ]]; then
    NVK_USE_ARM64_THUNK=1
elif [[ -z "${NVK_USE_ARM64_THUNK+x}" ]]; then
    if [[ "${NVGPU_DIRECT:-0}" == "1" && -z "$_USER_NVK_ICD" && -x "$VKD_BIN" && -f "$THUNK_ICD" ]]; then
        NVK_USE_ARM64_THUNK=1
    else
        NVK_USE_ARM64_THUNK=0
    fi
fi
if [[ "$NVK_USE_ARM64_THUNK" == "1" ]]; then
    NVK_ICD="${_USER_NVK_ICD:-$THUNK_ICD}"
else
    NVK_ICD="${_USER_NVK_ICD:-$NVK_REAL_ICD}"
fi
if [[ "$NVK_D3D12_VM" == "1" ]]; then
    DLL_ROOT="${DLL_ROOT:-$WIN_STACK/d3d12-vm-dlls}"
else
    DLL_ROOT="${DLL_ROOT:-$WIN_STACK/sikarugir-rtx5070-dlls}"
fi

export WINEDLLPATH_DXVK="$DLL_ROOT"
export WINEDLLPATH_PREPEND="$DLL_ROOT"
export WINEDLLPATH="$DLL_ROOT:$WINE_DIR/lib/wine"
WIN_DLL_X64="Z:${DLL_ROOT//\//\\}\\x86_64-windows"
export WINEPATH="${WINEPATH:+${WINEPATH};}${WIN_DLL_X64}"
# The supervisor selects the renderer & NVIDIA DLL load order from the installed PE files.
export DLL_ROOT
NV_OVERRIDES="nvcuda=b"
if [[ -f "$DLL_ROOT/x86_64-windows/vkd3d_arm64_bridge.dll" ]]; then
    NV_OVERRIDES="${NV_OVERRIDES};vkd3d_arm64_bridge=b"
fi
export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:+${WINEDLLOVERRIDES};}${NV_OVERRIDES}"

export VK_ICD_FILENAMES="$NVK_ICD"
export VK_DRIVER_FILES="$NVK_ICD"
export VK_LOADER_DRIVERS_SELECT="*nouveau*"
export NVGPU_LIBRARY_PATH="${SIKARUGIR_FW:+$SIKARUGIR_FW:}$WINE_DIR/lib:$NVGPU_ROOT/compute/build:$NVGPU_ROOT/build:/usr/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"

if [[ "$NVK_BACKEND" == "nvidia-linux" ]]; then
    export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$WIN_STACK/vkd3d-cache-nvidia}"
    export DXVK_STATE_CACHE_PATH="${DXVK_STATE_CACHE_PATH:-$WIN_STACK/dxvk-cache-nvidia}"
else
    export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$WIN_STACK/vkd3d-cache}"
    export DXVK_STATE_CACHE_PATH="${DXVK_STATE_CACHE_PATH:-$WIN_STACK/dxvk-cache}"
fi
mkdir -p "$VKD3D_SHADER_CACHE_PATH" "$DXVK_STATE_CACHE_PATH"
export MESA_DISK_CACHE_DATABASE="${MESA_DISK_CACHE_DATABASE:-1}"
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-4G}"
export DXVK_ENABLE_NVAPI="${DXVK_ENABLE_NVAPI:-1}"
export DXVK_NVAPI_ALLOW_OTHER_DRIVERS="${DXVK_NVAPI_ALLOW_OTHER_DRIVERS:-1}"
# Report GB200 (Blackwell sm_120) and real NVIDIA 620.85 driver version on official
# NVIDIA 620.85.02 so DLSS 4 SR/RR2/FG select native sm_120 cubins and Preset_F;
# keep AD100 + synthetic driver version only for Mesa NVK.
if [[ "$NVK_BACKEND" == "nvidia-linux" ]]; then
    export DXVK_NVAPI_GPU_ARCH="${DXVK_NVAPI_GPU_ARCH:-GB200}"
    export DXVK_NVAPI_D3D12_NV_SHADER_EXTN="${DXVK_NVAPI_D3D12_NV_SHADER_EXTN:-1}"
else
    export DXVK_NVAPI_GPU_ARCH="${DXVK_NVAPI_GPU_ARCH:-AD100}"
    export DXVK_NVAPI_DRIVER_VERSION="${DXVK_NVAPI_DRIVER_VERSION:-57283}"
fi
export NVK_EXPERIMENTAL="${NVK_EXPERIMENTAL:-dlss,dlss_backwards_compat}"
export NVK_PTXJIT_CMD="${NVK_PTXJIT_CMD:-$WIN_STACK/ptxjit/nvk-ptxjit}"
export NVK_CUBIN_CACHE_DIR="${NVK_CUBIN_CACHE_DIR:-$HOME/.cache/mesa_shader_cache}"
export WINEDEBUG="${WINEDEBUG:--all}"
export VKD3D_DEBUG="${VKD3D_DEBUG:-none}"
export DXVK_LOG_LEVEL="${DXVK_LOG_LEVEL:-none}"
# Prevent UE5's small D3D12_HEAP_TYPE_GPU_UPLOAD allocation from disabling
# VKD3D-Proton's automatic UPLOAD -> 176 MB WC BAR1 VRAM promotion (saves ~150 MB DART GART).
if [[ ",${VKD3D_CONFIG:-}," != *",no_gpu_upload_heap,"* && ",${VKD3D_CONFIG:-}," != *",gpu_upload_heap,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}no_gpu_upload_heap"
fi
# Avoid per-command-buffer vkWaitSemaphores stalls when DIRECT and COMPUTE share queue family 0.
if [[ ",${VKD3D_CONFIG:-}," != *",no_staggered_submit,"* && ",${VKD3D_CONFIG:-}," != *",staggered_submit,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}no_staggered_submit"
fi

export ROSETTA_ADVERTISE_AVX=1
export WINEMSYNC="${WINEMSYNC:-1}"

export NVGPU_DIRECT="${NVGPU_DIRECT:-0}"
export BROKER_BIN BROKER_LOG SHADERD_BIN SHADERD_LOG NVK_USE_ARM64_THUNK NVK_REAL_ICD VKD_BIN VKD_LOG WINESERVER_BIN
export NV_VM_BIN NV_VM_KERNEL NV_VM_DTB NV_VM_INITRD NV_VM_LOG
exec python3 "$WIN_STACK/rtx5070_session.py" "$WINE_BIN" "$@"
