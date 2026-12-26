#!/usr/bin/env bash
# Safe installer for staged nvngx.dll / _nvngx.dll.
# Refuses to overwrite live DLLs while Wine, Steam, or nvgpu-brokerd is active.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DLL_DEST="${DLL_ROOT:-$HERE/../sikarugir-rtx5070-dlls}/x86_64-windows"

if pgrep -x nvgpu-brokerd >/dev/null 2>&1 || pgrep -f 'wineserver|Stalker2|MetroExodus' >/dev/null 2>&1; then
    echo "ERROR: Refusing to install while nvgpu-brokerd or Wine/game process is running." >&2
    exit 1
fi

for f in nvngx.dll _nvngx.dll; do
    if [[ ! -f "$HERE/build/$f" ]]; then
        echo "ERROR: Missing $HERE/build/$f — run 'make' first." >&2
        exit 1
    fi
done

mkdir -p "$DLL_DEST"
cp "$HERE/build/nvngx.dll" "$DLL_DEST/nvngx.dll"
cp "$HERE/build/_nvngx.dll" "$DLL_DEST/_nvngx.dll"
echo "Installed nvngx.dll and _nvngx.dll -> $DLL_DEST"
echo ""
echo "Next, set the NGXCore FullPath registry key inside your Wine prefix (once Wine is idle):"
echo "  WINEPREFIX=\"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/prefix\" \\"
echo "    \"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/wine/bin/wine\" reg add \\"
echo "    'HKLM\\Software\\NVIDIA Corporation\\Global\\NGXCore' /v FullPath /t REG_SZ /d 'C:\\windows\\system32' /f"
