"""Offline tests. All processes and the broker socket are temporary fixtures."""
import os
from pathlib import Path
import subprocess
import socket
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BROKER = '''#!/usr/bin/env python3
import os, signal, socket, struct
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *a: exit(0))
with socket.socket(socket.AF_UNIX) as s:
    path = Path(os.environ["NVGPU_BROKER_SOCK"])
    if path.exists():
        path.unlink()
    s.bind(str(path))
    s.listen()
    with open("order","a") as f:
        print("boot",file=f)
    try:
        while True:
            c,_=s.accept()
            with c:
                p=c.recv(16, socket.MSG_WAITALL)
                assert p==struct.pack("<4I",0x4e56424b,25,0,0)
                c.sendall(p if "BAD_PING" not in os.environ else bytes(16))
    finally:
        path.unlink()
        with open("order","a") as f:
            print("exit",file=f)
        if "EARLY_HALT" in os.environ:
            print("[gsp] GSP RISC-V halted cleanly (CPUCTL=0x000002a0)")
            print("[broker] Exited cleanly.")
        elif "FAIL_HALT" not in os.environ:
            print("[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)")
        print("[broker] Exited cleanly.")
'''
WINE = """#!/usr/bin/env bash
set -eu
[[ "$NVGPU_BROKER_SOCK" == "$BROKER_SOCK" && -S "$BROKER_SOCK" ]]
[[ "$WINEDLLOVERRIDES" == *";$EXPECTED_RENDERER" && "$WINEDLLOVERRIDES" == *nvcuda=b* ]] || exit 80
[[ "$VK_DRIVER_FILES" == "$NVK_ICD" && "$WINEPATH" == *x86_64-windows* ]]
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
                             (self.root / "fake", BROKER)]:
            file.write_text(script)
            file.chmod(0o700)
        self.env = dict(PATH=os.environ['PATH'], HOME=tmp.name,
                        DLL_ROOT=str(self.root / "dlls"),
                        EXPECTED_RENDERER="d3d8,d3d9,d3d10core,d3d11,d3d12,d3d12core,dxgi=n",
                        WINE_ROOT=str(wine), SIKARUGIR_APP=str(self.root / 'Fixture.app'),
                        NVK_ICD=str(self.root / 'icd'), BROKER_BIN=str(self.root / 'fake'),
                        BROKER_LOG=str(self.root / 'log'), BROKER_SOCK=str(self.root / 'socket'),
                        VKD3D_SHADER_CACHE_PATH=tmp.name, DXVK_STATE_CACHE_PATH=tmp.name)
        (self.root / 'icd').touch()
        self.order = self.root / 'order'
        self.order.touch()

    def launch(self, name, cmd='wine-rtx5070', **kwargs):
        p = subprocess.Popen(['bash', str(ROOT / cmd), name], cwd=self.root,
                             env={**self.env, **kwargs})
        self.addCleanup(self.stop, p)
        return p

    def stop(self, p):
        if p.poll() is None:
            (self.root / 'stop').touch()
            p.terminate()
            p.wait(timeout=8)

    def until(self, marker):
        for _ in range(100):
            if marker in self.order.read_text().splitlines():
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
        self.assertEqual(self.launch("builtin", "sikarugir-rtx5070",
                                     EXPECTED_RENDERER=names+"=b").wait(8), 0)
        self.assertEqual(self.launch("staged", "sikarugir-rtx5070",
                                     RTX5070_D3D_MODE="native").wait(8), 0)
        (x86 / "dxgi.dll").write_bytes(b"MZ" + bytes(80))
        (x64 / "d3d11.dll").write_bytes(b"MZ" + bytes(80))
        mixed = "d3d8,d3d9,d3d10core,d3d12,d3d12core=b;d3d11=n;dxgi=n,b"
        self.assertEqual(self.launch("mixed", EXPECTED_RENDERER=mixed).wait(8), 0)

    def test_invalid_renderer_mode(self):
        self.assertEqual(self.launch("a", RTX5070_D3D_MODE="invalid").wait(8), 1)
        self.assertEqual(self.order.read_text(), "")

    def test_exit(self):
        self.assertEqual(self.launch("test arg", TEST_STATUS="7").wait(8), 7)
        self.assertEqual(self.order.read_text().splitlines(), ["boot","test arg","-w","exit"])

    def test_interrupted(self):
        (self.root / 'block-a').touch()
        p = self.launch("a")
        self.until("a")
        p.terminate()
        self.assertEqual(p.wait(8), 143)
        self.assertEqual(self.order.read_text().splitlines(), ["boot","a","-k","-w","exit"])

    def test_bad_halt(self):
        self.assertEqual(self.launch("a", FAIL_HALT="1").wait(8), 1)

    def test_early_halt_rejected(self):
        self.assertEqual(self.launch("a", EARLY_HALT="1").wait(8), 1)

    def test_bad_ping(self):
        self.assertEqual(self.launch("a", BAD_PING="1").wait(8), 1)
        self.assertEqual(self.order.read_text().splitlines(), ["boot", "exit"])

    def test_stale_socket(self):
        with socket.socket(socket.AF_UNIX) as s:
            s.bind(self.env["BROKER_SOCK"])
        self.assertEqual(self.launch("a").wait(8), 0)
        self.assertEqual(self.order.read_text().splitlines(), ["boot", "a", "-w", "exit"])

    def test_non_socket(self):
        path = self.root / "socket"
        path.write_text("preserve")
        self.assertEqual(self.launch("a").wait(8), 1)
        self.assertEqual(path.read_text(), "preserve")
        self.assertEqual(self.order.read_text(), "")

    def test_external_broker(self):
        proc = subprocess.Popen([self.env["BROKER_BIN"]], cwd=self.root,
                                env={**self.env, "NVGPU_BROKER_SOCK": self.env["BROKER_SOCK"]},
                                stdout=subprocess.DEVNULL)
        try:
            self.until("boot")
            self.assertEqual(self.launch("a").wait(8), 0)
            self.assertIsNone(proc.poll())
            self.assertEqual(self.order.read_text().splitlines(), ["boot", "a", "-w"])
        finally:
            self.stop(proc)

    def test_share(self):
        for arg in ["a","b"]:
            (self.root / ('block-' + arg)).touch()
        owner = self.launch("a")
        self.until("a")
        guest = self.launch("b", "sikarugir-rtx5070")
        self.until("b")
        (self.root / 'block-a').unlink()
        self.until("-w")
        self.assertIsNone(owner.poll())
        (self.root / 'block-b').unlink()
        self.assertEqual(guest.wait(8), 0)
        self.assertEqual(owner.wait(8), 0)
        self.assertEqual(self.order.read_text().splitlines(), ["boot","a","b","-w","-w","exit"])


if __name__ == "__main__":
    unittest.main()
