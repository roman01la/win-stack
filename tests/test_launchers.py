"""Offline tests. All processes and the nv-vm socket are temporary fixtures."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rtx5070_session  # noqa: E402

NV_VM = '''#!/usr/bin/env python3
import os, signal, socket, struct, sys
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *a: exit(0))
assert sys.argv[4] == "--daemon"
sock_path = Path(sys.argv[5])
if sock_path.exists():
    sock_path.unlink()
with socket.socket(socket.AF_UNIX) as s:
    s.bind(str(sock_path))
    s.listen()
    with open("order", "a") as f:
        print(f"boot:cache={os.environ.get('NV_GLCACHE_FILE','')}:auto={os.environ.get('NV_GLCACHE_AUTO','')}", file=f)
    try:
        while True:
            c, _ = s.accept()
            with c:
                p = c.recv(16, socket.MSG_WAITALL)
                assert p == struct.pack("<IIIi", 0x4E565644, 1, 0, 0)
                c.sendall(p if "BAD_PING" not in os.environ else bytes(16))
    finally:
        sock_path.unlink(missing_ok=True)
        with open("order", "a") as f:
            print("exit", file=f)
        if "EARLY_HALT" in os.environ:
            print("[gsp] GSP RISC-V halted cleanly (CPUCTL=0x000002a0)")
            print("[nvk-vkd] Exited cleanly.")
        elif "FAIL_HALT" not in os.environ:
            print("[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)")
        print("[nvk-vkd] Exited cleanly.")
'''

WINE = """#!/usr/bin/env bash
set -eu
[[ "$NVK_VKD_SOCK" == "$TEST_VKD_SOCK" && -S "$TEST_VKD_SOCK" ]]
[[ "$WINEDLLOVERRIDES" == *";$EXPECTED_RENDERER" && "$WINEDLLOVERRIDES" == *nvcuda=b* ]] || exit 80
[[ "$VK_DRIVER_FILES" == "$THUNK_ICD" && "$WINEPATH" == *x86_64-windows* ]]
[[ "$NVK_BACKEND" == "nvidia-linux-d3d12" ]] || exit 81
echo "$*" >> order
while test -e "block-$1" && ! test -e stop; do sleep 0.05; done
exit "${TEST_STATUS:-0}"
"""

SERVER = """#!/usr/bin/env bash
echo "$1" >> order
if [[ "$1" == -k ]]; then touch stop; fi
"""


class LauncherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        wine = self.root / "Fixture.app/Contents/SharedSupport/wine"
        (wine / "bin").mkdir(parents=True)
        for file, script in [(wine / "bin/wine", WINE), (wine / "bin/wineserver", SERVER),
                             (self.root / "fake-nv-vm", NV_VM)]:
            file.write_text(script)
            file.chmod(0o700)
        for name in ("kernel", "dtb", "initrd", "thunk-icd.json"):
            (self.root / name).touch()
        self.sock = str(self.root / "nv_vkd.sock")
        self.env = dict(
            PATH=os.environ["PATH"],
            HOME=tmp.name,
            DLL_ROOT=str(self.root / "dlls"),
            EXPECTED_RENDERER="d3d8,d3d9,d3d10core,d3d11,d3d12,d3d12core,dxgi,nvapi64,nvofapi64=n",
            SIKARUGIR_APP=str(self.root / "Fixture.app"),
            RTX5070_CX26_OPT="0",
            THUNK_ICD=str(self.root / "thunk-icd.json"),
            NV_VM_BIN=str(self.root / "fake-nv-vm"),
            NV_VM_KERNEL=str(self.root / "kernel"),
            NV_VM_DTB=str(self.root / "dtb"),
            NV_VM_INITRD=str(self.root / "initrd"),
            NV_VM_LOG=str(self.root / "nvvm.log"),
            NVK_VKD_SOCK=self.sock,
            TEST_VKD_SOCK=self.sock,
            DXVK_STATE_CACHE_PATH=tmp.name,
            RTX5070_HAGS_SHIM="0",
        )
        self.order = self.root / "order"
        self.order.touch()

    def launch(self, *args, cmd="sikarugir-rtx5070", **kwargs):
        p = subprocess.Popen(["bash", str(ROOT / cmd), *args], cwd=self.root,
                             env={**self.env, **kwargs})
        self.addCleanup(self.stop, p)
        return p

    def stop(self, p):
        if p.poll() is None:
            (self.root / "stop").touch()
            p.terminate()
            p.wait(timeout=8)

    def until(self, marker):
        for _ in range(100):
            if any(line == marker or line.startswith(marker + ":") for line in self.order.read_text().splitlines()):
                return
            time.sleep(.05)
        self.fail(self.order.read_text())

    def test_renderer_selection(self):
        root = Path(self.env["DLL_ROOT"])
        x64 = root / "x86_64-windows"
        x86 = root / "i386-windows"
        x64.mkdir(parents=True)
        x86.mkdir()
        builtin = b"MZ" + bytes(62) + b"Wine builtin DLL" + bytes(4)
        names = "d3d8,d3d9,d3d10core,d3d11,d3d12,d3d12core,dxgi"
        for name in names.split(","):
            (x64 / (name + ".dll")).write_bytes(builtin)
        self.assertEqual(self.launch("builtin.exe", cmd="sikarugir-rtx5070",
                                     EXPECTED_RENDERER=names + "=b;nvapi64,nvofapi64=n").wait(8), 0)
        self.assertEqual(self.launch("staged.exe", cmd="sikarugir-rtx5070",
                                     RTX5070_D3D_MODE="native").wait(8), 0)
        (x86 / "dxgi.dll").write_bytes(b"MZ" + bytes(80))
        (x64 / "d3d11.dll").write_bytes(b"MZ" + bytes(80))
        mixed = "d3d8,d3d9,d3d10core,d3d12,d3d12core=b;d3d11,nvapi64,nvofapi64=n;dxgi=n,b"
        self.assertEqual(self.launch("mixed.exe", EXPECTED_RENDERER=mixed).wait(8), 0)

    def test_invalid_backend_rejected(self):
        self.assertEqual(self.launch("a.exe", NVK_BACKEND="nvk").wait(8), 1)
        self.assertEqual(self.launch("a.exe", NVK_BACKEND="nvidia-linux").wait(8), 1)
        self.assertEqual(self.order.read_text(), "")

    def test_invalid_renderer_mode(self):
        self.assertEqual(self.launch("a.exe", RTX5070_D3D_MODE="invalid").wait(8), 1)
        self.assertEqual(self.order.read_text(), "")

    def test_exit_and_auto_per_game_cache(self):
        self.assertEqual(self.launch("MyGame.exe", TEST_STATUS="7").wait(8), 7)
        lines = self.order.read_text().splitlines()
        self.assertTrue(lines[0].startswith(f"boot:cache={self.root}/.cache/nvidia-linux-icd/glcache_mygame.pack:auto="))
        self.assertEqual(lines[1:], ["MyGame.exe", "-w", "exit"])

    def test_steam_gui_enables_auto_cache(self):
        self.assertEqual(self.launch("--steam", cmd="sikarugir-rtx5070").wait(8), 0)
        lines = self.order.read_text().splitlines()
        self.assertEqual(lines[0], "boot:cache=:auto=1")

    def test_explicit_glcache_override_preserved(self):
        custom = str(self.root / "custom.pack")
        self.assertEqual(self.launch("MyGame.exe", NV_GLCACHE_FILE=custom).wait(8), 0)
        lines = self.order.read_text().splitlines()
        self.assertEqual(lines[0], f"boot:cache={custom}:auto=")

    def test_derive_glcache_path_rules(self):
        steamapps = self.root / "pfx/drive_c/Program Files (x86)/Steam/steamapps"
        steamapps.mkdir(parents=True)
        (steamapps / "appmanifest_1091500.acf").write_text('"installdir"\t\t"Cyberpunk 2077"\n')
        env = {"HOME": str(self.root), "WINEPREFIX": str(self.root / "pfx")}

        p_app, auto_app = rtx5070_session.derive_glcache_path(["steam.exe", "-applaunch", "1091500"], env)
        p_exe, auto_exe = rtx5070_session.derive_glcache_path(
            ["/x/steamapps/common/Cyberpunk 2077/bin/x64/Cyberpunk2077.exe"], env)
        self.assertFalse(auto_app)
        self.assertFalse(auto_exe)
        self.assertEqual(p_app, p_exe)
        self.assertEqual(Path(p_app).name, "glcache_cyberpunk_2077.pack")

        p_gui, auto_gui = rtx5070_session.derive_glcache_path(["steam.exe", "-cef-disable-gpu"], env)
        self.assertIsNone(p_gui)
        self.assertTrue(auto_gui)

    def test_interrupted(self):
        (self.root / "block-a").touch()
        p = self.launch("a")
        self.until("a")
        p.terminate()
        self.assertEqual(p.wait(8), 143)
        self.assertEqual(self.order.read_text().splitlines()[1:], ["a", "-k", "-w", "exit"])

    def test_bad_halt(self):
        self.assertEqual(self.launch("a", FAIL_HALT="1").wait(8), 1)

    def test_early_halt_rejected(self):
        self.assertEqual(self.launch("a", EARLY_HALT="1").wait(8), 1)

    def test_bad_ping(self):
        self.assertEqual(self.launch("a", BAD_PING="1").wait(8), 1)
        lines = self.order.read_text().splitlines()
        self.assertTrue(lines[0].startswith("boot:"))
        self.assertEqual(lines[1:], ["exit"])

    def test_stale_socket(self):
        with socket.socket(socket.AF_UNIX) as s:
            s.bind(self.sock)
        self.assertEqual(self.launch("a").wait(8), 0)
        self.assertEqual(self.order.read_text().splitlines()[1:], ["a", "-w", "exit"])

    def test_non_socket(self):
        path = Path(self.sock)
        path.write_text("preserve")
        self.assertEqual(self.launch("a").wait(8), 1)
        self.assertEqual(path.read_text(), "preserve")
        self.assertEqual(self.order.read_text(), "")

    def test_external_nv_vm(self):
        proc = subprocess.Popen(
            [self.env["NV_VM_BIN"], "k", "d", "i", "--daemon", self.sock],
            cwd=self.root, env=self.env, stdout=subprocess.DEVNULL,
        )
        try:
            self.until("boot")
            self.assertEqual(self.launch("a").wait(8), 0)
            self.assertIsNone(proc.poll())
            self.assertEqual(self.order.read_text().splitlines()[1:], ["a", "-w"])
        finally:
            self.stop(proc)

    def test_share(self):
        for arg in ("a", "b"):
            (self.root / ("block-" + arg)).touch()
        owner = self.launch("a")
        self.until("a")
        guest = self.launch("b", cmd="sikarugir-rtx5070")
        self.until("b")
        (self.root / "block-a").unlink()
        self.until("-w")
        self.assertIsNone(owner.poll())
        (self.root / "block-b").unlink()
        self.assertEqual(guest.wait(8), 0)
        self.assertEqual(owner.wait(8), 0)
        self.assertEqual(self.order.read_text().splitlines()[1:], ["a", "b", "-w", "-w", "exit"])

    def test_cx26_opt_overlay_selection(self):
        cx = self.root / "cx26-opt"
        (cx / "bin").mkdir(parents=True)
        (self.root / "Fixture.app/Contents/SharedSupport/wine/lib/wine/x86_64-unix").mkdir(parents=True)
        cx_wine = """#!/usr/bin/env bash
set -eu
[[ "$WINEMSYNC" == "1" && "$WINEMSYNC_QLIMIT" == "1024" ]] || exit 82
[[ -z "${WINEESYNC:-}" ]] || exit 83
[[ "$WINESERVER" == "$EXPECTED_CX_WS" ]] || exit 84
echo "cx26:$*" >> order
"""
        cx_ws = """#!/usr/bin/env bash
echo "cxws:$1" >> order
"""
        for path, body in [(cx / "bin/wine", cx_wine), (cx / "bin/wineserver", cx_ws)]:
            path.write_text(body)
            path.chmod(0o700)
        self.assertEqual(
            self.launch(
                "Game.exe",
                RTX5070_CX26_OPT="auto",
                CX26_OPT_DIR=str(cx),
                EXPECTED_CX_WS=str(cx / "bin/wineserver"),
            ).wait(8),
            0,
        )
        lines = self.order.read_text().splitlines()
        self.assertEqual(lines[1:], ["cx26:Game.exe", "cxws:-w", "exit"])


if __name__ == "__main__":
    unittest.main()
