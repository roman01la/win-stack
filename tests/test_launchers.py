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
VKD = '''#!/usr/bin/env python3
import os, signal, socket, struct, sys
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *a: exit(0))
sock_path = Path(sys.argv[1])
if sock_path.exists():
    sock_path.unlink()
with socket.socket(socket.AF_UNIX) as s:
    s.bind(str(sock_path))
    s.listen()
    with open("order", "a") as f:
        print(f"vkd-boot:{os.environ.get('VK_DRIVER_FILES','')}:{os.environ.get('NVK_NO_SHADER_OFFLOAD','')}:direct={os.environ.get('NVGPU_DIRECT','')}:nobroker={os.environ.get('NVGPU_NO_BROKER','')}", file=f)
    try:
        while True:
            c, _ = s.accept()
            with c:
                p = c.recv(16, socket.MSG_WAITALL)
                assert p == struct.pack("<IIIi", 0x4E565644, 1, 0, 0)
                c.sendall(p)
    finally:
        sock_path.unlink(missing_ok=True)
        with open("order", "a") as f:
            print("vkd-exit", file=f)
        if os.environ.get("NVGPU_DIRECT") == "1":
            if "FAIL_HALT" not in os.environ:
                print("[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)")
            print("[nvk-vkd] Exited cleanly.")
'''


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
                        NVK_NO_SHADER_OFFLOAD="1",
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

    def _setup_vkd_fixture(self):
        vkd_bin = self.root / "fake-vkd"
        vkd_bin.write_text(VKD)
        vkd_bin.chmod(0o700)
        thunk_icd = self.root / "thunk-icd.json"
        thunk_icd.write_text("{}")
        real_icd = self.root / "real-icd.json"
        real_icd.write_text("{}")
        dll_x64 = Path(self.env["DLL_ROOT"]) / "x86_64-windows"
        dll_x64.mkdir(parents=True, exist_ok=True)
        (dll_x64 / "vkd3d_arm64_bridge.dll").write_bytes(b"MZ" + bytes(62) + b"Wine builtin DLL\x00")
        wine_check = self.root / "Fixture.app/Contents/SharedSupport/wine/bin/wine"
        wine_check.write_text("""#!/usr/bin/env bash
set -eu
[[ "$NVGPU_BROKER_SOCK" == "$BROKER_SOCK" && -S "$BROKER_SOCK" ]]
[[ "$WINEDLLOVERRIDES" == *"$EXPECTED_BRIDGE"* ]] || exit 81
[[ "$VK_DRIVER_FILES" == "$EXPECTED_ICD" ]] || exit 82
echo "$*" >> order
while test -e "block-$1" && ! test -e stop; do sleep 0.05; done
exit 0
""")
        wine_check.chmod(0o700)
        env = dict(self.env)
        env.pop("NVK_ICD", None)
        env.update(
            VKD_BIN=str(vkd_bin),
            THUNK_ICD=str(thunk_icd),
            NVK_REAL_ICD=str(real_icd),
            NVK_VKD_SOCK=str(self.root / "vkd.sock"),
            VKD_LOG=str(self.root / "vkd.log"),
            EXPECTED_BRIDGE="vkd3d_arm64_bridge=b",
            EXPECTED_ICD=str(thunk_icd),
        )
        return env, thunk_icd, real_icd

    def test_vkd_startup_and_ordered_shutdown(self):
        env, _, real_icd = self._setup_vkd_fixture()
        p = subprocess.Popen(["bash", str(ROOT / "wine-rtx5070"), "vkd-test"],
                             cwd=self.root, env=env)
        self.addCleanup(self.stop, p)
        self.assertEqual(p.wait(8), 0)
        lines = self.order.read_text().splitlines()
        self.assertEqual(lines, [
            "boot",
            f"vkd-boot:{real_icd}:1:direct=0:nobroker=",
            "vkd-test",
            "-w",
            "vkd-exit",
            "exit",
        ])

    def test_vkd_reuse_across_clients(self):
        env, _, real_icd = self._setup_vkd_fixture()
        (self.root / "block-a").touch()
        (self.root / "block-b").touch()
        owner = subprocess.Popen(["bash", str(ROOT / "wine-rtx5070"), "a"], cwd=self.root, env=env)
        self.addCleanup(self.stop, owner)
        self.until("a")
        guest = subprocess.Popen(["bash", str(ROOT / "sikarugir-rtx5070"), "b"], cwd=self.root, env=env)
        self.addCleanup(self.stop, guest)
        self.until("b")
        (self.root / "block-a").unlink()
        self.until("-w")
        self.assertIsNone(owner.poll())
        (self.root / "block-b").unlink()
        self.assertEqual(guest.wait(8), 0)
        self.assertEqual(owner.wait(8), 0)
        lines = self.order.read_text().splitlines()
        self.assertEqual(lines.count(f"vkd-boot:{real_icd}:1:direct=0:nobroker="), 1)
        self.assertEqual(lines[-2:], ["vkd-exit", "exit"])

    def test_direct_gpu_vkd_mode(self):
        env, _, real_icd = self._setup_vkd_fixture()
        env["NVGPU_DIRECT"] = "1"
        wine_check = self.root / "Fixture.app/Contents/SharedSupport/wine/bin/wine"
        wine_check.write_text("""#!/usr/bin/env bash
set -eu
[[ -z "${NVGPU_DIRECT:-}" && -z "${NVGPU_NO_BROKER:-}" ]] || exit 83
[[ "$WINEDLLOVERRIDES" == *"$EXPECTED_BRIDGE"* ]] || exit 81
[[ "$VK_DRIVER_FILES" == "$EXPECTED_ICD" ]] || exit 82
echo "$*" >> order
exit 0
""")
        wine_check.chmod(0o700)
        p = subprocess.Popen(["bash", str(ROOT / "wine-rtx5070"), "direct-test"],
                             cwd=self.root, env=env)
        self.addCleanup(self.stop, p)
        self.assertEqual(p.wait(8), 0)
        self.assertEqual(self.order.read_text().splitlines(), [
            f"vkd-boot:{real_icd}:1:direct=1:nobroker=1",
            "direct-test",
            "-w",
            "vkd-exit",
        ])

    def test_direct_gpu_bad_halt_rejected(self):
        env, _, _ = self._setup_vkd_fixture()
        env["NVGPU_DIRECT"] = "1"
        env["FAIL_HALT"] = "1"
        wine_check = self.root / "Fixture.app/Contents/SharedSupport/wine/bin/wine"
        wine_check.write_text("#!/usr/bin/env bash\nexit 0\n")
        wine_check.chmod(0o700)
        p = subprocess.Popen(["bash", str(ROOT / "wine-rtx5070"), "direct-bad-halt"],
                             cwd=self.root, env=env)
        self.addCleanup(self.stop, p)
        self.assertEqual(p.wait(8), 1)

    def test_direct_gpu_requires_vkd(self):
        env, _, real_icd = self._setup_vkd_fixture()
        env["NVGPU_DIRECT"] = "1"
        env["NVK_USE_ARM64_THUNK"] = "0"
        env["EXPECTED_ICD"] = str(real_icd)
        p = subprocess.Popen(["bash", str(ROOT / "wine-rtx5070"), "direct-no-vkd"],
                             cwd=self.root, env=env)
        self.addCleanup(self.stop, p)
        self.assertEqual(p.wait(8), 1)
        self.assertEqual(self.order.read_text(), "")

    def test_direct_gpu_rejects_running_broker(self):
        env, _, _ = self._setup_vkd_fixture()
        env["NVGPU_DIRECT"] = "1"
        proc = subprocess.Popen([env["BROKER_BIN"]], cwd=self.root,
                                env={**env, "NVGPU_BROKER_SOCK": env["BROKER_SOCK"]},
                                stdout=subprocess.DEVNULL)
        try:
            self.until("boot")
            p = subprocess.Popen(["bash", str(ROOT / "wine-rtx5070"), "direct-conflict"],
                                 cwd=self.root, env=env)
            self.addCleanup(self.stop, p)
            self.assertEqual(p.wait(8), 1)
            self.assertEqual(self.order.read_text().splitlines(), ["boot"])
        finally:
            self.stop(proc)

    def test_vkd_disabled_fallback(self):
        env, _, real_icd = self._setup_vkd_fixture()
        env["NVK_USE_ARM64_THUNK"] = "0"
        env["EXPECTED_ICD"] = str(real_icd)
        p = subprocess.Popen(["bash", str(ROOT / "wine-rtx5070"), "fallback"],
                             cwd=self.root, env=env)
        self.addCleanup(self.stop, p)
        self.assertEqual(p.wait(8), 0)
        self.assertEqual(self.order.read_text().splitlines(), ["boot", "fallback", "-w", "exit"])


if __name__ == "__main__":
    unittest.main()
