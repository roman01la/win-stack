#!/usr/bin/env python3
"""Stage a DX verification executable next to its native DLLs, outside the prefix."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api", choices=["dx11", "dx12", "nvapi", "nvofapi"])
    parser.add_argument("--launcher", choices=["wine-rtx5070", "sikarugir-rtx5070"], default="wine-rtx5070")
    args = parser.parse_args()
    app = ROOT / "tests" / (args.api + "_rtx5070_test.exe")
    nvdir = ROOT / "dxvk-nvapi/x64"
    if args.api in ("nvapi", "nvofapi"):
        app = nvdir / (args.api + "64-tests.exe")
    # WINEDLLPATH is for Wine builtins. A fresh prefix may still resolve its
    # system32 stubs before searching WINEPATH for native DXVK libraries.
    dllroot = Path(os.environ.get("DLL_ROOT", ROOT / "sikarugir-rtx5070-dlls")) / "x86_64-windows"
    dxvk = Path(os.environ.get("DXVK_X64", ROOT / "dxvk-3.2.1/x64"))
    vkd3d = Path(os.environ.get("VKD3D_X64", ROOT / "vkd3d-proton-3.2/x64"))
    sources = {"dxgi.dll": dxvk, "d3d11.dll": dxvk}
    if args.api != "dx11":
        sources.update({"d3d12.dll": vkd3d, "d3d12core.dll": vkd3d})
    if args.api in ("nvapi", "nvofapi"):
        sources.update({"nvapi64.dll": nvdir, "nvofapi64.dll": nvdir})
    with tempfile.TemporaryDirectory(prefix="rtx-dx-") as tmp:
        target = Path(tmp)
        shutil.copy2(app, target / app.name)
        for name, folder in sources.items():
            source = folder / name if folder.is_dir() else dllroot / name
            dest = target / name
            shutil.copy2(source, dest)
            print(f"{name}  {hashlib.sha256(dest.read_bytes()).hexdigest()}  {source.resolve()}", flush=True)
        cmd = [ROOT / args.launcher, target / app.name]
        if args.api == "nvofapi":
            cmd.append("[.]")  # Catch2 marks the interface-specific tests hidden.
        # These fixtures explicitly stage unmarked native DLLs next to the EXE.
        return subprocess.call(cmd, env={**os.environ, "RTX5070_D3D_MODE": "native"})


if __name__ == "__main__":
    raise SystemExit(main())
