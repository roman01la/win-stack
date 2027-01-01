"""Supervise one Wine session over nvidia-linux-d3d12 (nv-vm). Only the launcher that booted nv-vm may stop it."""
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import socket
import stat
import struct
import subprocess
import sys
import time

# nvk_vkd_hdr and NVK_VKD_OP_PING from vk-arm64-thunk/vk_thunk_proto.h
VKD_PING = struct.pack("<IIIi", 0x4E565644, 1, 0, 0)
HALT = b"[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)"
VKD_EXIT = b"[nvk-vkd] Exited cleanly."
interrupted = 0

HELPER_EXES = {
    "steam.exe", "steamwebhelper.exe", "steamservice.exe", "steamerrorreporter.exe",
    "services.exe", "explorer.exe", "plugplay.exe", "svchost.exe", "rpcss.exe",
    "winedevice.exe", "conhost.exe", "rundll32.exe", "reg.exe", "cmd.exe",
    "crashreporter.exe", "redengineerrorreporter.exe", "crs-handler.exe",
    "redprelauncher.exe", "ueprereqsetup_x64.exe", "vc_redist.x64.exe",
    "launcher.exe", "launcherpatcher.exe", "socialclubhelper.exe",
    "rockstarservice.exe", "rockstarerrorhandler.exe", "playrdr2.exe", "playgtav.exe", "gtavlauncher.exe",
    "wineboot.exe", "winemenubuilder.exe", "start.exe",
}


def cancel(sig, frame):
    global interrupted
    interrupted = sig


def vkd_ready(path):
    """Only absence or a stale socket permits starting a replacement."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        try:
            sock.connect(path)
        except FileNotFoundError:
            return False
        except (ConnectionRefusedError, OSError):
            try:
                if not stat.S_ISSOCK(os.lstat(path).st_mode):
                    raise RuntimeError(f"{path} is not a daemon socket")
            except FileNotFoundError:
                pass
            return False
        try:
            sock.sendall(VKD_PING)
            reply = bytearray()
            while len(reply) < len(VKD_PING):
                part = sock.recv(len(VKD_PING) - len(reply))
                if not part:
                    return False
                reply.extend(part)
            magic, op, plen, status = struct.unpack("<IIIi", reply)
            if magic != 0x4E565644 or op != 1 or status != 0:
                raise RuntimeError(f"invalid nv-vm PING reply on {path}")
            rem = plen
            while rem > 0:
                part = sock.recv(rem)
                if not part:
                    return False
                rem -= len(part)
            return True
        except OSError:
            return False


def slugify_cache_name(name):
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug[:80].rstrip("_")


def steam_installdir_for_appid(appid, wineprefix):
    if not wineprefix:
        return None
    manifest = Path(wineprefix) / "drive_c/Program Files (x86)/Steam/steamapps" / f"appmanifest_{appid}.acf"
    try:
        text = manifest.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r'"installdir"\s+"([^"]+)"', text)
    return m.group(1) if m else None


def derive_glcache_path(wine_args, env):
    """Return (cache_path, auto_mode) matching nv_vm_daemon.c slug rules."""
    cache_dir = Path(env.get("HOME") or "/tmp") / ".cache/nvidia-linux-icd"
    wineprefix = env.get("WINEPREFIX", "")
    for i, tok in enumerate(wine_args):
        if tok == "-applaunch" and i + 1 < len(wine_args):
            appid = wine_args[i + 1].strip()
            if appid.isdigit():
                installdir = steam_installdir_for_appid(appid, wineprefix)
                name = installdir if installdir else f"appid_{appid}"
                slug = slugify_cache_name(name)
                if slug:
                    return str(cache_dir / f"glcache_{slug}.pack"), False
    for tok in wine_args:
        norm = tok.replace("\\", "/")
        base = norm.rsplit("/", 1)[-1]
        base_low = base.lower()
        if not base_low.endswith(".exe"):
            continue
        if base_low == "steam.exe":
            return None, True
        if base_low in HELPER_EXES:
            continue
        norm_low = norm.lower()
        name_src = None
        marker = "steamapps/common/"
        idx = norm_low.find(marker)
        if idx >= 0:
            rest = norm[idx + len(marker):]
            seg = rest.split("/", 1)[0]
            if seg:
                name_src = seg
        if not name_src:
            name_src = base[:-4]
        slug = slugify_cache_name(name_src)
        if slug:
            return str(cache_dir / f"glcache_{slug}.pack"), False
    return None, False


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


def _resolve_wineprefix(wine_bin, env):
    wp = env.get("WINEPREFIX")
    if wp:
        return Path(wp)
    # Sikarugir layout: .../Contents/SharedSupport/wine/bin/wine
    try:
        cand = Path(wine_bin).resolve().parents[2] / "prefix"
        if cand.is_dir():
            return cand
    except (IndexError, OSError):
        pass
    return None


def _ngx_reg_ok(system_reg, cert_thumb=""):
    try:
        text = system_reg.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    checks = [
        (r"\[Software\\\\NVIDIA Corporation\\\\Global\\\\NGXCore\]", r'"FullPath"="C:\\\\ProgramData\\\\NVIDIA\\\\NGX"'),
        (r"\[System\\\\(?:CurrentControlSet|ControlSet001)\\\\Services\\\\nvlddmkm\\\\NGXCore\]", r'"NGXPath"="C:\\\\ProgramData\\\\NVIDIA\\\\NGX"'),
        (r"\[System\\\\(?:CurrentControlSet|ControlSet001)\\\\Services\\\\nvlddmkm\\\\Parameters\\\\NGXCore\]", r'"NGXPath"="C:\\\\ProgramData\\\\NVIDIA\\\\NGX"'),
    ]
    for sec_pat, val_pat in checks:
        m = re.search(sec_pat + r"[^\[]*?" + val_pat, text, flags=re.IGNORECASE)
        if not m:
            return False
    if cert_thumb:
        if not re.search(rf"\[Software\\\\Microsoft\\\\SystemCertificates\\\\Root\\\\Certificates\\\\{cert_thumb}\]", text, flags=re.IGNORECASE):
            return False
    return True


def ensure_ngx_setup(wine_bin, prefix, dll_root, env):
    if not prefix or not prefix.is_dir():
        return
    for sub in ("drive_c/windows/system32", "drive_c/windows/syswow64"):
        for fn in ("_nvngx.dll", "nvngx.dll"):
            stale = prefix / sub / fn
            if stale.is_file() or stale.is_symlink():
                try:
                    stale.unlink()
                except OSError:
                    pass
    ngx_dir = prefix / "drive_c/ProgramData/NVIDIA/NGX"
    cert_thumb = ""
    cert_blob_hex = ""
    if dll_root:
        ngx_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("_nvngx.dll", "nvngx.dll"):
            src = Path(dll_root) / "x86_64-windows" / fn
            if not src.is_file():
                continue
            dst = ngx_dir / fn
            src_data = None
            need_copy = False
            try:
                if dst.is_symlink() or not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                    need_copy = True
                else:
                    src_data = src.read_bytes()
                    if dst.read_bytes() != src_data:
                        need_copy = True
            except OSError:
                need_copy = True
            if need_copy:
                if src_data is None:
                    src_data = src.read_bytes()
                tmp = ngx_dir / f".{fn}.tmp.{os.getpid()}"
                tmp.write_bytes(src_data)
                os.replace(tmp, dst)
        cer_path = Path(dll_root) / "x86_64-windows/ngx_root.cer"
        if cer_path.is_file():
            cer_bytes = cer_path.read_bytes()
            sha1 = hashlib.sha1(cer_bytes).digest()
            cert_thumb = sha1.hex().upper()
            cert_blob_hex = (struct.pack("<III", 3, 1, 20) + sha1 + struct.pack("<III", 32, 1, len(cer_bytes)) + cer_bytes).hex()
    if _ngx_reg_ok(prefix / "system.reg", cert_thumb):
        return
    reg_env = dict(env)
    reg_env["WINEPREFIX"] = str(prefix)
    for key, name in (
        (r"HKLM\Software\NVIDIA Corporation\Global\NGXCore", "FullPath"),
        (r"HKLM\System\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"HKLM\System\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
    ):
        subprocess.run(
            [str(wine_bin), "reg", "add", key, "/v", name, "/t", "REG_SZ", "/d", r"C:\ProgramData\NVIDIA\NGX", "/f"],
            env=reg_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=20, check=False,
        )
    if cert_thumb and cert_blob_hex:
        subprocess.run(
            [str(wine_bin), "reg", "add", rf"HKLM\Software\Microsoft\SystemCertificates\Root\Certificates\{cert_thumb}", "/v", "Blob", "/t", "REG_BINARY", "/d", cert_blob_hex, "/f"],
            env=reg_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=20, check=False,
        )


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
    backend = os.environ.get("NVK_BACKEND", "nvidia-linux-d3d12")
    if backend != "nvidia-linux-d3d12":
        raise RuntimeError(f"Unsupported NVK_BACKEND='{backend}' (only nvidia-linux-d3d12 is supported)")
    for p in (argv[0], os.environ["WINESERVER_BIN"]):
        if not os.access(p, os.X_OK):
            raise RuntimeError(f"missing Wine executable {p}")
    if not Path(os.environ["VK_DRIVER_FILES"]).is_file():
        raise RuntimeError("Vulkan thunk ICD manifest missing, check NVK_ICD")

    renderer = renderer_overrides(Path(os.environ["DLL_ROOT"]),
                                  os.environ.get("RTX5070_D3D_MODE", "auto"))
    os.environ["WINEDLLOVERRIDES"] += ";" + renderer
    print(f"[RTX5070] Wine renderer overrides: {renderer}", flush=True)

    # Automatic per-game shader cache selection unless NV_GLCACHE_FILE is explicitly overridden.
    if not os.environ.get("NV_GLCACHE_FILE"):
        cache_path, auto_mode = derive_glcache_path(argv[1:], os.environ)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            os.environ["NV_GLCACHE_FILE"] = cache_path
            os.environ.pop("NV_GLCACHE_AUTO", None)
            print(f"[RTX5070] Shader cache: {cache_path}", flush=True)
        elif auto_mode:
            os.environ["NV_GLCACHE_AUTO"] = "1"
            print("[RTX5070] Shader cache: auto per-game (Steam GUI mode)", flush=True)

    os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = os.environ["NVGPU_LIBRARY_PATH"]
    gate = f"/tmp/nvgpu-launch-{os.getuid()}.lock"
    leases = gate + ".clients"
    vkd_proc = None
    status = 1
    vkd_sock = os.environ.get("NVK_VKD_SOCK", "/tmp/nvk_vkd.sock")
    vkd_log = os.environ.get("NV_VM_LOG", "/tmp/nvvm_vkd.log")

    with contextlib.ExitStack() as session:
        try:
            # Serialize transitions while allowing multiple clients during play.
            with lock(gate, fcntl.LOCK_EX):
                if interrupted:
                    return 128 + interrupted
                if not vkd_ready(vkd_sock):
                    with lock(leases, fcntl.LOCK_EX | fcntl.LOCK_NB):
                        vfd = os.open(vkd_log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                        vkd_cmd = [
                            os.environ["NV_VM_BIN"],
                            os.environ["NV_VM_KERNEL"],
                            os.environ["NV_VM_DTB"],
                            os.environ["NV_VM_INITRD"],
                            "--daemon",
                            vkd_sock,
                        ]
                        with os.fdopen(vfd, "wb") as stream:
                            vkd_proc = subprocess.Popen(
                                vkd_cmd,
                                env=dict(os.environ),
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                            )
                        vdeadline = time.monotonic() + 60
                        while not vkd_ready(vkd_sock):
                            if interrupted:
                                return 128 + interrupted
                            if vkd_proc.poll() is not None or time.monotonic() >= vdeadline:
                                raise RuntimeError(f"nv-vm startup failed, see {vkd_log}")
                            time.sleep(.05)
                        print(f"[RTX5070] Started nv-vm on {vkd_sock} (NVIDIA 620.85.02 Linux VM)", flush=True)
                session.enter_context(lock(leases, fcntl.LOCK_SH))
            print(f"[RTX5070] {'Started' if vkd_proc else 'Reusing'} nv-vm on {vkd_sock}", flush=True)
            if not interrupted:
                wine_env = None
                hags_flag = os.environ.get("RTX5070_HAGS_SHIM")
                hags_lib = Path(__file__).resolve().parent / "hags-shim/build/libwine_hags_shim.dylib"
                if hags_flag != "0" and hags_lib.is_file():
                    wine_env = dict(os.environ)
                    prev = wine_env.get("DYLD_INSERT_LIBRARIES", "")
                    wine_env["DYLD_INSERT_LIBRARIES"] = f"{hags_lib}:{prev}" if prev else str(hags_lib)
                ensure_ngx_setup(argv[0], _resolve_wineprefix(argv[0], os.environ), os.environ.get("DLL_ROOT"), wine_env or os.environ)
                status = run_wine(argv, wine_env=wine_env)
        finally:
            session.close()
            if vkd_proc is not None:
                # Block fresh joins while waiting for any other launchers to drain.
                with lock(gate, fcntl.LOCK_EX), lock(leases, fcntl.LOCK_EX):
                    if vkd_proc.poll() is None:
                        vkd_proc.terminate()
                    vrc = vkd_proc.wait(timeout=40)
                    with open(vkd_log, "rb") as stream:
                        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                        vtail = stream.read()
                    if vrc or HALT not in vtail or VKD_EXIT not in vtail.split(HALT)[-1]:
                        raise RuntimeError(f"nv-vm shutdown unconfirmed (exit {vrc}), see {vkd_log}")
                    print("[RTX5070] GSP halt and nv-vm exit confirmed", flush=True)
    return 128 + interrupted if interrupted else status


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (RuntimeError, OSError) as error:
        print(f"[RTX5070] {error}", file=sys.stderr)
        sys.exit(1)
