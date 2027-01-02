# Shared environment setup for sikarugir-rtx5070.
NVGPU_ROOT="${NVGPU_ROOT:-$WIN_STACK/../nvgpu-apple-kext}"

# Sole supported backend: nvidia-linux-d3d12
# (official NVIDIA 620.85.02 ARM64 Linux + native ARM64 vkd3d-proton 3.2 in nv-vm micro-VM).
if [[ -n "${NVK_BACKEND:-}" && "$NVK_BACKEND" != "nvidia-linux-d3d12" ]]; then
    echo "[RTX5070] Unsupported NVK_BACKEND='$NVK_BACKEND' (only nvidia-linux-d3d12 is supported)" >&2
    exit 1
fi
export NVK_BACKEND="nvidia-linux-d3d12"
export NVGPU_BROKER_SOCK="${NVGPU_BROKER_SOCK:-${BROKER_SOCK:-/tmp/nvgpu_rtx5070.sock}}"
export NVK_VKD_SOCK="${NVK_VKD_SOCK:-/tmp/nvk_vkd.sock}"
THUNK_ICD="${THUNK_ICD:-$WIN_STACK/vk-arm64-thunk/build/nouveau_thunk_icd.x86_64.json}"
NVK_ICD="${NVK_ICD:-$THUNK_ICD}"

NV_VM_ROOT="${NV_VM_ROOT:-$WIN_STACK/../nvidia-linux-icd}"
NV_VM_BIN="${NV_VM_BIN:-$NV_VM_ROOT/build/nv-vm}"
NV_VM_KERNEL="${NV_VM_KERNEL:-$NV_VM_ROOT/linux-guest/kernel/Image}"
NV_VM_DTB="${NV_VM_DTB:-$NV_VM_ROOT/build/nv_vm_vkd.dtb}"
NV_VM_INITRD="${NV_VM_INITRD:-$NV_VM_ROOT/build/initrd_vkd.cpio}"
NV_VM_LOG="${NV_VM_LOG:-/tmp/nvvm_vkd.log}"

DLL_ROOT="${DLL_ROOT:-$WIN_STACK/d3d12-vm-dlls}"
export WINEDLLPATH_DXVK="$DLL_ROOT"
export WINEDLLPATH_PREPEND="$DLL_ROOT"
export WINEDLLPATH="$DLL_ROOT:$WINE_DIR/lib/wine"
WIN_DLL_X64="Z:${DLL_ROOT//\//\\}\\x86_64-windows"
export WINEPATH="${WINEPATH:+${WINEPATH};}${WIN_DLL_X64}"
export DLL_ROOT
export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:+${WINEDLLOVERRIDES};}nvcuda=b"

export VK_ICD_FILENAMES="$NVK_ICD"
export VK_DRIVER_FILES="$NVK_ICD"
export VK_LOADER_DRIVERS_SELECT="*nouveau*"
export NVGPU_LIBRARY_PATH="${SIKARUGIR_FW:+$SIKARUGIR_FW:}$WINE_DIR/lib:$NVGPU_ROOT/compute/build:$NVGPU_ROOT/build:/usr/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"

export DXVK_STATE_CACHE_PATH="${DXVK_STATE_CACHE_PATH:-$WIN_STACK/dxvk-cache-nvidia}"
mkdir -p "$DXVK_STATE_CACHE_PATH"

export DXVK_ENABLE_NVAPI="${DXVK_ENABLE_NVAPI:-1}"
export DXVK_NVAPI_ALLOW_OTHER_DRIVERS="${DXVK_NVAPI_ALLOW_OTHER_DRIVERS:-1}"
export DXVK_NVAPI_GPU_ARCH="${DXVK_NVAPI_GPU_ARCH:-GB200}"
export DXVK_NVAPI_D3D12_NV_SHADER_EXTN="${DXVK_NVAPI_D3D12_NV_SHADER_EXTN:-1}"

export WINEDEBUG="${WINEDEBUG:--all}"
export VKD3D_DEBUG="${VKD3D_DEBUG:-err}"
export DXVK_LOG_LEVEL="${DXVK_LOG_LEVEL:-none}"

# Prevent UE5's small D3D12_HEAP_TYPE_GPU_UPLOAD allocation from disabling
# VKD3D-Proton's automatic UPLOAD -> 176 MB WC BAR1 VRAM promotion.
if [[ ",${VKD3D_CONFIG:-}," != *",no_gpu_upload_heap,"* && ",${VKD3D_CONFIG:-}," != *",gpu_upload_heap,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}no_gpu_upload_heap"
fi
# Avoid per-command-buffer vkWaitSemaphores stalls and mid-ExecuteCommandLists splitting
# (CPU fence-wait resolution for shared VkQueues stays active automatically in vkd3d-proton).
if [[ ",${VKD3D_CONFIG:-}," != *",no_staggered_submit,"* && ",${VKD3D_CONFIG:-}," != *",staggered_submit,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}no_staggered_submit"
fi
# Insert RTAS batch barrier when engines mix BLAS CREATE and PERFORM_UPDATE without explicit UAV barriers.
if [[ ",${VKD3D_CONFIG:-}," != *",extra_rtas_sync,"* && ",${VKD3D_CONFIG:-}," != *",no_extra_rtas_sync,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}extra_rtas_sync"
fi
# Retain released ID3D12Resource across active queue timelines so async scene-unload Release bursts
# never unmap GPU page tables while in-flight RT/compute submissions are still active.
if [[ ",${VKD3D_CONFIG:-}," != *",defer_resource_destruction,"* && ",${VKD3D_CONFIG:-}," != *",no_defer_resource_destruction,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}defer_resource_destruction"
fi
if [[ ",${VKD3D_CONFIG:-}," != *",rtas_allow_blas_rebuild_sizes,"* && ",${VKD3D_CONFIG:-}," != *",no_rtas_allow_blas_rebuild_sizes,"* ]]; then
    export VKD3D_CONFIG="${VKD3D_CONFIG:+${VKD3D_CONFIG},}rtas_allow_blas_rebuild_sizes"
fi

export ROSETTA_ADVERTISE_AVX=1
export WINEMSYNC="${WINEMSYNC:-1}"
export WINEMSYNC_QLIMIT="${WINEMSYNC_QLIMIT:-1024}"

export WINESERVER="${WINESERVER:-$WINESERVER_BIN}"
export WINESERVER_BIN
export NV_VM_BIN NV_VM_KERNEL NV_VM_DTB NV_VM_INITRD NV_VM_LOG
exec python3 "$WIN_STACK/rtx5070_session.py" "$WINE_BIN" "$@"
