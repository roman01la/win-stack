# Shared by sikarugir-rtx5070 and wine-rtx5070.
NVGPU_ROOT="${NVGPU_ROOT:-$WIN_STACK/../nvgpu-apple-kext}"
MESA_ROOT="${MESA_ROOT:-$WIN_STACK/../mesa-nvk-macos}"

BROKER_BIN="${BROKER_BIN:-$NVGPU_ROOT/compute/build/nvgpu-brokerd}"
export NVGPU_BROKER_SOCK="${NVGPU_BROKER_SOCK:-${BROKER_SOCK:-/tmp/nvgpu_rtx5070.sock}}"
BROKER_LOG="${BROKER_LOG:-/tmp/nvgpu_broker_sikarugir.log}"
SHADERD_BIN="${SHADERD_BIN:-$MESA_ROOT/build-macos/src/nouveau/vulkan/nvk-shaderd}"
export NVK_SHADERD_SOCK="${NVK_SHADERD_SOCK:-/tmp/nvk_shaderd.sock}"
SHADERD_LOG="${SHADERD_LOG:-/tmp/nvk_shaderd.log}"
NVK_ICD="${NVK_ICD:-$MESA_ROOT/build-macos/src/nouveau/vulkan/nouveau_devenv_icd.aarch64.json}"
DLL_ROOT="${DLL_ROOT:-$WIN_STACK/sikarugir-rtx5070-dlls}"

export WINEDLLPATH_DXVK="$DLL_ROOT"
export WINEDLLPATH_PREPEND="$DLL_ROOT"
export WINEDLLPATH="$DLL_ROOT:$WINE_DIR/lib/wine"
WIN_DLL_X64="Z:${DLL_ROOT//\//\\}\\x86_64-windows"
export WINEPATH="${WINEPATH:+${WINEPATH};}${WIN_DLL_X64}"
# The supervisor selects the renderer load order from the installed PE files.
export DLL_ROOT
NV_OVERRIDES="nvapi,nvapi64,nvofapi64=n;nvcuda=b"
if [[ -f "$DLL_ROOT/x86_64-windows/nvngx.dll" || -f "$DLL_ROOT/x86_64-windows/_nvngx.dll" ]]; then
    NV_OVERRIDES="${NV_OVERRIDES};nvngx,_nvngx=n"
fi
export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:+${WINEDLLOVERRIDES};}${NV_OVERRIDES}"

export VK_ICD_FILENAMES="$NVK_ICD"
export VK_DRIVER_FILES="$NVK_ICD"
export VK_LOADER_DRIVERS_SELECT="*nouveau*"
export NVGPU_LIBRARY_PATH="${SIKARUGIR_FW:+$SIKARUGIR_FW:}$WINE_DIR/lib:$NVGPU_ROOT/compute/build:$NVGPU_ROOT/build:/usr/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"

export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$WIN_STACK/vkd3d-cache}"
export DXVK_STATE_CACHE_PATH="${DXVK_STATE_CACHE_PATH:-$WIN_STACK/dxvk-cache}"
mkdir -p "$VKD3D_SHADER_CACHE_PATH" "$DXVK_STATE_CACHE_PATH"
export MESA_DISK_CACHE_DATABASE="${MESA_DISK_CACHE_DATABASE:-1}"
export MESA_SHADER_CACHE_MAX_SIZE="${MESA_SHADER_CACHE_MAX_SIZE:-4G}"
export DXVK_ENABLE_NVAPI="${DXVK_ENABLE_NVAPI:-1}"
export DXVK_NVAPI_ALLOW_OTHER_DRIVERS="${DXVK_NVAPI_ALLOW_OTHER_DRIVERS:-1}"
export DXVK_NVAPI_GPU_ARCH="${DXVK_NVAPI_GPU_ARCH:-GB200}"
export DXVK_NVAPI_DRIVER_VERSION="${DXVK_NVAPI_DRIVER_VERSION:-57283}"
export NVK_EXPERIMENTAL="${NVK_EXPERIMENTAL:-dlss,dlss_backwards_compat}"
export VKD3D_DEBUG="${VKD3D_DEBUG:-warn}"
export DXVK_LOG_LEVEL="${DXVK_LOG_LEVEL:-warn}"
# Prevent UE5's small D3D12_HEAP_TYPE_GPU_UPLOAD allocation from disabling
# VKD3D-Proton's automatic UPLOAD -> 176 MB WC BAR1 VRAM promotion (saves ~150 MB DART GART).
if [[ ",${VKD3D_CONFIG:-}," != *",no_gpu_upload_heap,"* && ",${VKD3D_CONFIG:-}," != *",gpu_upload_heap,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}no_gpu_upload_heap"
fi

export ROSETTA_ADVERTISE_AVX=1
export WINEMSYNC="${WINEMSYNC:-1}"

export BROKER_BIN BROKER_LOG SHADERD_BIN SHADERD_LOG WINESERVER_BIN
exec python3 "$WIN_STACK/rtx5070_session.py" "$WINE_BIN" "$@"
