#!/usr/bin/env bash
# Safe installer for staged nvngx.dll / _nvngx.dll.
# Refuses to overwrite live DLLs while Wine, Steam, or nv-vm is active.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DLL_DEST="${DLL_ROOT:-$HERE/../d3d12-vm-dlls}/x86_64-windows"

if pgrep -x nv-vm >/dev/null 2>&1 || pgrep -f 'wineserver|Stalker2|MetroExodus|Cyberpunk2077' >/dev/null 2>&1; then
    echo "ERROR: Refusing to install while nv-vm or Wine/game process is running." >&2
    exit 1
fi

for f in nvngx.dll _nvngx.dll ngx_root.cer; do
    if [[ ! -f "$HERE/build/$f" ]]; then
        echo "ERROR: Missing $HERE/build/$f — run 'make' first." >&2
        exit 1
    fi
done

mkdir -p "$DLL_DEST"
cp "$HERE/build/nvngx.dll" "$DLL_DEST/nvngx.dll"
cp "$HERE/build/_nvngx.dll" "$DLL_DEST/_nvngx.dll"
cp "$HERE/build/ngx_root.cer" "$DLL_DEST/ngx_root.cer"
echo "Installed nvngx.dll, _nvngx.dll, and ngx_root.cer -> $DLL_DEST"
echo ""
echo "Next, set the NGXCore registry keys inside your Wine prefix (once Wine is idle;"
echo "sikarugir-rtx5070 and nvgpu wine now sync C:\\ProgramData\\NVIDIA\\NGX DLLs and these keys automatically):"
echo "  WINEPREFIX=\"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/prefix\" \\"
echo "    \"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/wine/bin/wine\" reg add \\"
echo "    'HKLM\\Software\\NVIDIA Corporation\\Global\\NGXCore' /v FullPath /t REG_SZ /d 'C:\\ProgramData\\NVIDIA\\NGX' /f"
echo "  WINEPREFIX=\"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/prefix\" \\"
echo "    \"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/wine/bin/wine\" reg add \\"
echo "    'HKLM\\System\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore' /v NGXPath /t REG_SZ /d 'C:\\ProgramData\\NVIDIA\\NGX' /f"
echo "  WINEPREFIX=\"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/prefix\" \\"
echo "    \"\$HOME/Applications/Sikarugir/Steam.app/Contents/SharedSupport/wine/bin/wine\" reg add \\"
echo "    'HKLM\\System\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore' /v NGXPath /t REG_SZ /d 'C:\\ProgramData\\NVIDIA\\NGX' /f"
