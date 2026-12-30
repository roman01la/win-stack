"""Supervise one Wine session. Only the launcher that booted a broker may stop it."""
import contextlib
import fcntl
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import subprocess
import sys
import time

# NVGPUBrokerHdr and NVGPU_BOP_PING from compute/src/nvgpu_broker_proto.h
PING = struct.pack("<IIIi", 0x4E56424B, 25, 0, 0)
# nvk_sd_hdr and NVK_SD_OP_PING from src/nouveau/vulkan/nvk_shader_offload.h
SHADERD_PING = struct.pack("<IIIi", 0x4E565344, 1, 0, 0)
# nvk_vkd_hdr and NVK_VKD_OP_PING from vk-arm64-thunk/vk_thunk_proto.h
VKD_PING = struct.pack("<IIIi", 0x4E565644, 1, 0, 0)
HALT = b"[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)"
EXIT = b"[broker] Exited cleanly."
VKD_EXIT = b"[nvk-vkd] Exited cleanly."
interrupted = 0


def cancel(sig, frame):
    global interrupted
    interrupted = sig


def ready(path):
    """Only absence or a stale socket permits starting a replacement."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        try:
            sock.connect(path)
        except FileNotFoundError:
            return False
        except ConnectionRefusedError:
            if not stat.S_ISSOCK(os.lstat(path).st_mode):
                raise RuntimeError(f"{path} is not a broker socket")
            return False
        sock.sendall(PING)
        reply = bytearray()
        while len(reply) < len(PING):
            part = sock.recv(len(PING) - len(reply))
            if not part:
                break
            reply.extend(part)
        if reply != PING:
            raise RuntimeError(f"invalid broker PING reply on {path}")
        return True


def _ping_daemon(path, ping_pkt, expected_magic, expected_op=1):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        try:
            sock.connect(path)
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            return False
        try:
            sock.sendall(ping_pkt)
            reply = bytearray()
            while len(reply) < len(ping_pkt):
                part = sock.recv(len(ping_pkt) - len(reply))
                if not part:
                    return False
                reply.extend(part)
            magic, op, plen, status = struct.unpack("<IIIi", reply)
            if magic != expected_magic or op != expected_op or status != 0:
                return False
            rem = plen
            while rem > 0:
                part = sock.recv(rem)
                if not part:
                    return False
                rem -= len(part)
            return True
        except OSError:
            return False


def shaderd_ready(path):
    return _ping_daemon(path, SHADERD_PING, 0x4E565344, 1)


def vkd_ready(path):
    return _ping_daemon(path, VKD_PING, 0x4E565644, 1)


@contextlib.contextmanager
def lock(path, mode):
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, mode)
        yield
    finally:
        os.close(fd)


def renderer_overrides(root, mode):
    """Wine rejects its marked builtin PE files under native-only overrides."""
    if mode not in ("auto", "native", "builtin"):
        raise RuntimeError("RTX5070_D3D_MODE must be auto, native or builtin")
    groups = {}
    for name in ("d3d8", "d3d9", "d3d10core", "d3d11", "d3d12", "d3d12core", "dxgi",
                 "nvapi", "nvapi64", "nvofapi64", "nvngx", "_nvngx"):
        order = {"native": "n", "builtin": "b"}.get(mode)
        if name in ("nvapi", "nvapi64", "nvofapi64", "nvngx", "_nvngx"):
            order = None  # always auto-detect from staged PE header
        if order is None:
            kinds = set()
            for arch in ("x86_64-windows", "i386-windows"):
                path = root / arch / (name + ".dll")
                try:
                    with path.open("rb") as dll:
                        dll.seek(64)
                        kinds.add("b" if dll.read(16) == b"Wine builtin DLL" else "n")
                except FileNotFoundError:
                    continue
            if not kinds and name in ("nvapi", "nvngx", "_nvngx"):
                continue
            # One override covers both architectures in a WoW64 session.
            order = "n,b" if len(kinds) > 1 else next(iter(kinds), "n")
        groups.setdefault(order, []).append(name)
    return ";".join(",".join(names) + "=" + order for order, names in groups.items())


def run_wine(argv, wine_env=None):
    server = os.environ["WINESERVER_BIN"]
    wine = subprocess.Popen(argv, env=wine_env)
    try:
        while wine.poll() is None and not interrupted:
            time.sleep(.1)
    finally:
        # Steam can detach from the initial Wine process. Wait for its prefix
        # even on success. Only an interrupted run asks Wine to stop early.
        if interrupted or wine.poll() is None:
            subprocess.run([server, "-k"], check=False)
        with subprocess.Popen([server, "-w"]) as drain:
            stopped = bool(interrupted)
            while drain.poll() is None:
                if interrupted and not stopped:
                    subprocess.run([server, "-k"], check=False)
                    stopped = True
                time.sleep(.1)
            if drain.returncode:
                raise RuntimeError(f"wineserver -w exited {drain.returncode}")
        wine.wait()
    return 128 + interrupted if interrupted else wine.returncode


def main(argv):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)
    for p in (argv[0], os.environ["WINESERVER_BIN"]):
        if not os.access(p, os.X_OK):
            raise RuntimeError(f"missing Wine executable {p}")
    if not Path(os.environ["VK_DRIVER_FILES"]).is_file():
        raise RuntimeError("NVK ICD manifest missing, check NVK_ICD")
    if "NVGPU_NO_BROKER" in os.environ:
        raise RuntimeError("Wine requires the broker, unset NVGPU_NO_BROKER (use NVGPU_DIRECT=1 with NVK_USE_ARM64_THUNK=1)")
    direct_gpu = os.environ.get("NVGPU_DIRECT") == "1"
    nvidia_linux = os.environ.get("NVK_BACKEND") == "nvidia-linux"
    if nvidia_linux:
        direct_gpu = True
    renderer = renderer_overrides(Path(os.environ["DLL_ROOT"]),
                                  os.environ.get("RTX5070_D3D_MODE", "auto"))
    os.environ["WINEDLLOVERRIDES"] += ";" + renderer
    print(f"[RTX5070] Wine renderer overrides: {renderer}", flush=True)
    path = os.environ["NVGPU_BROKER_SOCK"]
    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = os.environ["NVGPU_LIBRARY_PATH"]
    gate = f"/tmp/nvgpu-launch-{os.getuid()}.lock"
    leases = gate + ".clients"
    proc = None
    shaderd_proc = None
    vkd_proc = None
    status = 1
    vkd_bin = os.environ.get("VKD_BIN", "")
    vkd_sock = os.environ.get("NVK_VKD_SOCK", "/tmp/nvk_vkd.sock")
    vkd_log = os.environ.get("NV_VM_LOG", "/tmp/nvvm_vkd.log") if nvidia_linux else os.environ.get("VKD_LOG", "/tmp/nvk_vkd.log")
    use_vkd = (
        nvidia_linux
        or (
            os.environ.get("NVK_USE_ARM64_THUNK") == "1"
            and bool(vkd_bin)
            and os.access(vkd_bin, os.X_OK)
        )
    )
    if direct_gpu and not use_vkd:
        raise RuntimeError("NVGPU_DIRECT=1 under Wine requires NVK_USE_ARM64_THUNK=1 (nvk-vkd)")
    if direct_gpu:
        # Wine client processes talk to nvk-vkd over NVK_VKD_SOCK; never expose direct mode to Wine.
        os.environ.pop("NVGPU_DIRECT", None)
    vkd_mock_lib = Path(vkd_bin).parent / "libvulkan_mock_arm64.dylib" if vkd_bin else Path("/nonexistent")
    use_vkd_dxil_only = (
        not use_vkd
        and bool(vkd_bin)
        and os.access(vkd_bin, os.X_OK)
        and (Path(os.environ["DLL_ROOT"]) / "x86_64-unix/vkd3d_arm64_bridge.so").is_file()
        and vkd_mock_lib.is_file()
    )
    shaderd_bin = os.environ.get("SHADERD_BIN", "")
    shaderd_sock = os.environ.get("NVK_SHADERD_SOCK", "/tmp/nvk_shaderd.sock")
    shaderd_log = os.environ.get("SHADERD_LOG", "/tmp/nvk_shaderd.log")
    use_shaderd = (
        not use_vkd
        and bool(shaderd_bin)
        and os.access(shaderd_bin, os.X_OK)
        and os.environ.get("NVK_NO_SHADER_OFFLOAD") != "1"
    )
    with contextlib.ExitStack() as session:
        try:
            # Serialize transitions while allowing multiple clients during play.
            with lock(gate, fcntl.LOCK_EX):
                if interrupted:
                    return 128 + interrupted
                if direct_gpu:
                    if ready(path):
                        raise RuntimeError(f"NVGPU_DIRECT=1 cannot start while broker is running on {path}")
                elif not ready(path):
                    with lock(leases, fcntl.LOCK_EX | fcntl.LOCK_NB):
                        log = os.environ["BROKER_LOG"]
                        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                        with os.fdopen(fd, "wb") as stream:
                            proc = subprocess.Popen([os.environ["BROKER_BIN"]], stdout=stream,
                                                    stderr=subprocess.STDOUT, start_new_session=True)
                        deadline = time.monotonic() + 40
                        while not ready(path):
                            if interrupted:
                                return 128 + interrupted
                            if proc.poll() is not None or time.monotonic() >= deadline:
                                raise RuntimeError(f"broker startup failed, see {log}")
                            time.sleep(.1)
                        if proc.poll() is not None:
                            raise RuntimeError(f"broker exited during startup, see {log}")
                if (use_vkd or use_vkd_dxil_only) and not vkd_ready(vkd_sock):
                    vfd = os.open(vkd_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                    vkd_env = dict(os.environ)
                    if nvidia_linux:
                        vkd_cmd = [
                            os.environ["NV_VM_BIN"],
                            os.environ["NV_VM_KERNEL"],
                            os.environ["NV_VM_DTB"],
                            os.environ["NV_VM_INITRD"],
                            "--daemon",
                            vkd_sock,
                        ]
                    else:
                        vkd_cmd = [vkd_bin, vkd_sock]
                        if use_vkd_dxil_only:
                            vkd_env["NVK_VKD_BACKEND_LIB"] = str(vkd_mock_lib)
                            vkd_env.pop("NVGPU_DIRECT", None)
                            vkd_env.pop("NVGPU_NO_BROKER", None)
                        else:
                            real_icd = os.environ.get("NVK_REAL_ICD", "")
                            if real_icd:
                                vkd_env["VK_DRIVER_FILES"] = real_icd
                                vkd_env["VK_ICD_FILENAMES"] = real_icd
                                vkd_env["NVK_REAL_ICD"] = real_icd
                            if direct_gpu:
                                vkd_env["NVGPU_DIRECT"] = "1"
                                vkd_env["NVGPU_NO_BROKER"] = "1"
                        vkd_env["NVK_NO_SHADER_OFFLOAD"] = "1"
                    with os.fdopen(vfd, "wb") as stream:
                        vkd_proc = subprocess.Popen(
                            vkd_cmd,
                            env=vkd_env,
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                        )
                    vdeadline = time.monotonic() + (60 if direct_gpu else 5)
                    while not vkd_ready(vkd_sock):
                        if interrupted:
                            return 128 + interrupted
                        if vkd_proc.poll() is not None or time.monotonic() >= vdeadline:
                            raise RuntimeError(f"nvk-vkd startup failed, see {vkd_log}")
                        time.sleep(.05)
                    mode_tag = " (NVIDIA 620.85.02 Linux VM)" if nvidia_linux else (" (direct GPU mode)" if direct_gpu else (" (dxil-only)" if use_vkd_dxil_only else ""))
                    print(f"[RTX5070] Started {'nv-vm' if nvidia_linux else 'nvk-vkd'} on {vkd_sock}{mode_tag}", flush=True)
                if use_shaderd and not shaderd_ready(shaderd_sock):
                    sfd = os.open(shaderd_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(sfd, "wb") as stream:
                        shaderd_proc = subprocess.Popen(
                            [shaderd_bin, shaderd_sock],
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                        )
                    sdeadline = time.monotonic() + 5
                    while not shaderd_ready(shaderd_sock):
                        if shaderd_proc.poll() is not None or time.monotonic() >= sdeadline:
                            print(f"[RTX5070] shaderd startup failed, falling back to Rosetta compile (see {shaderd_log})", flush=True)
                            shaderd_proc = None
                            break
                        time.sleep(.05)
                    if shaderd_proc is not None:
                        print(f"[RTX5070] Started shaderd on {shaderd_sock}", flush=True)
                session.enter_context(lock(leases, fcntl.LOCK_SH))
            if direct_gpu:
                print(f"[RTX5070] {'Started' if vkd_proc else 'Reusing'} nvk-vkd (direct GPU) on {vkd_sock}", flush=True)
            else:
                print(f"[RTX5070] {'Started' if proc else 'Reusing'} broker on {path}", flush=True)
            if not interrupted:
                wine_env = None
                hags_flag = os.environ.get("RTX5070_HAGS_SHIM")
                want_hags = (hags_flag == "1") or (nvidia_linux and hags_flag != "0")
                hags_lib = Path(__file__).resolve().parent / "hags-shim/build/libwine_hags_shim.dylib"
                if want_hags and hags_lib.is_file():
                    wine_env = dict(os.environ)
                    prev = wine_env.get("DYLD_INSERT_LIBRARIES", "")
                    wine_env["DYLD_INSERT_LIBRARIES"] = f"{hags_lib}:{prev}" if prev else str(hags_lib)
                status = run_wine(argv, wine_env=wine_env)
        finally:
            session.close()
            if proc is not None or shaderd_proc is not None or vkd_proc is not None:
                # Block fresh joins while waiting for any other launchers to drain.
                with lock(gate, fcntl.LOCK_EX), lock(leases, fcntl.LOCK_EX):
                    if vkd_proc is not None:
                        if vkd_proc.poll() is None:
                            vkd_proc.terminate()
                        try:
                            vrc = vkd_proc.wait(timeout=40 if direct_gpu else 10)
                        except subprocess.TimeoutExpired:
                            if not direct_gpu and proc is not None and proc.poll() is None:
                                # Terminate broker first so client socket SHUT_RDWR unblocks any remote wait in nvk-vkd.
                                proc.terminate()
                                vrc = vkd_proc.wait(timeout=10)
                            else:
                                raise
                        if direct_gpu:
                            with open(vkd_log, "rb") as stream:
                                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                                vtail = stream.read()
                            if vrc or HALT not in vtail or VKD_EXIT not in vtail.split(HALT)[-1]:
                                raise RuntimeError(f"nvk-vkd direct shutdown unconfirmed (exit {vrc}), see {vkd_log}")
                            print("[RTX5070] GSP halt and nvk-vkd direct exit confirmed", flush=True)
                    if shaderd_proc is not None:
                        if shaderd_proc.poll() is None:
                            shaderd_proc.terminate()
                        shaderd_proc.wait(timeout=5)
                    if proc is not None:
                        if proc.poll() is None:
                            proc.terminate()
                        rc = proc.wait()
                        with open(log, "rb") as stream:
                            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                            tail = stream.read()
                        if rc or HALT not in tail or EXIT not in tail.split(HALT)[-1]:
                            raise RuntimeError(f"broker shutdown unconfirmed (exit {rc}), see {log}")
                        print("[RTX5070] GSP halt and broker exit confirmed", flush=True)
    return 128 + interrupted if interrupted else status


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (RuntimeError, OSError) as error:
        print(f"[RTX5070] {error}", file=sys.stderr)
        sys.exit(1)
