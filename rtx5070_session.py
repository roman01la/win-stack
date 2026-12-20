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
HALT = b"[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)"
EXIT = b"[broker] Exited cleanly."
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


def shaderd_ready(path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        try:
            sock.connect(path)
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            return False
        try:
            sock.sendall(SHADERD_PING)
            reply = bytearray()
            while len(reply) < len(SHADERD_PING):
                part = sock.recv(len(SHADERD_PING) - len(reply))
                if not part:
                    return False
                reply.extend(part)
            magic, op, plen, status = struct.unpack("<IIIi", reply)
            if magic != 0x4E565344 or op != 1 or status != 0:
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
    for name in ("d3d8", "d3d9", "d3d10core", "d3d11", "d3d12", "d3d12core", "dxgi"):
        order = {"native": "n", "builtin": "b"}.get(mode)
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
            # One override covers both architectures in a WoW64 session.
            order = "n,b" if len(kinds) > 1 else next(iter(kinds), "n")
        groups.setdefault(order, []).append(name)
    return ";".join(",".join(names) + "=" + order for order, names in groups.items())


def run_wine(argv):
    server = os.environ["WINESERVER_BIN"]
    wine = subprocess.Popen(argv)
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
        raise RuntimeError("Wine requires the broker, unset NVGPU_NO_BROKER")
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
    status = 1
    shaderd_bin = os.environ.get("SHADERD_BIN", "")
    shaderd_sock = os.environ.get("NVK_SHADERD_SOCK", "/tmp/nvk_shaderd.sock")
    shaderd_log = os.environ.get("SHADERD_LOG", "/tmp/nvk_shaderd.log")
    use_shaderd = (
        bool(shaderd_bin)
        and os.access(shaderd_bin, os.X_OK)
        and os.environ.get("NVK_NO_SHADER_OFFLOAD") != "1"
    )
    with contextlib.ExitStack() as session:
        try:
            # Serialize transitions while allowing multiple clients during play.
            with lock(gate, fcntl.LOCK_EX):
                if interrupted:
                    return 128 + interrupted
                if not ready(path):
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
            print(f"[RTX5070] {'Started' if proc else 'Reusing'} broker on {path}", flush=True)
            if not interrupted:
                status = run_wine(argv)
        finally:
            session.close()
            if proc is not None or shaderd_proc is not None:
                # Block fresh joins while waiting for any other launchers to drain.
                with lock(gate, fcntl.LOCK_EX), lock(leases, fcntl.LOCK_EX):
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
