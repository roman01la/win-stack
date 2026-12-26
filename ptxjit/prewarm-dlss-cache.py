#!/usr/bin/env python3
"""Pre-warm NVK's SHA-256 PTX->sm_120 cubin cache across installed DLSS DLLs."""
import argparse
import concurrent.futures
import glob
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import time


def lz4_decompress(src: bytes, out_len: int) -> bytes:
    out = bytearray()
    i, n = 0, len(src)
    while i < n and len(out) < out_len:
        tok = src[i]
        i += 1
        lit = tok >> 4
        if lit == 15:
            while i < n:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        out.extend(src[i:i + lit])
        i += lit
        if len(out) >= out_len or i >= n:
            break
        if i + 2 > n:
            raise ValueError("Truncated LZ4 match offset")
        off = src[i] | (src[i + 1] << 8)
        i += 2
        if off == 0 or off > len(out):
            raise ValueError("Invalid LZ4 match offset")
        ml = (tok & 0xF) + 4
        if ml == 19:
            while i < n:
                b = src[i]
                i += 1
                ml += b
                if b != 255:
                    break
        for _ in range(ml):
            out.append(out[-off])
    return bytes(out[:out_len])


def extract_best_ptx_per_fatbin(dll_path: str, max_sm: int):
    data = open(dll_path, "rb").read()
    results = []
    pos = 0
    while True:
        idx = data.find(b"\x50\xed\x55\xba", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 16 > len(data):
            continue
        ver, hsz = struct.unpack_from("<HH", data, idx + 4)
        fsz = struct.unpack_from("<Q", data, idx + 8)[0]
        if ver != 1 or hsz < 16 or fsz == 0 or idx + hsz + fsz > len(data):
            continue
        off = idx + hsz
        end = off + fsz
        best = None
        while off + 32 <= end:
            kind, _unk1, ohsz = struct.unpack_from("<HHI", data, off)
            osz = struct.unpack_from("<Q", data, off + 8)[0]
            if ohsz < 32 or off + ohsz + osz > end:
                break
            if kind == 1 and ohsz >= 64:
                comp_sz = struct.unpack_from("<I", data, off + 16)[0]
                sm = struct.unpack_from("<I", data, off + 28)[0]
                flags = struct.unpack_from("<I", data, off + 40)[0]
                uncomp_sz = struct.unpack_from("<Q", data, off + 56)[0]
                if sm <= max_sm and (best is None or sm >= best[0]):
                    best = (sm, off + ohsz, osz, comp_sz, flags, uncomp_sz)
            off += ohsz + osz
        if best is not None:
            sm, poff, osz, comp_sz, flags, uncomp_sz = best
            raw = data[poff:poff + osz]
            if (flags & 0x2000) and uncomp_sz > 0:
                src = raw[:min(len(raw), comp_sz)] if comp_sz else raw
                ptx = lz4_decompress(src, uncomp_sz)
            else:
                ptx = raw
            ptx = ptx.rstrip(b"\x00")
            if ptx:
                results.append((sm, ptx))
    return results


def cache_key(target_sm: int, ptx: bytes) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<I", target_sm))
    h.update(ptx)
    return h.hexdigest()


def compile_one(args):
    jit_cmd, target_sm, cache_dir, key, src_sm, ptx, prefix_base = args
    final_path = os.path.join(cache_dir, f"{key}.cubin")
    if os.path.isfile(final_path) and os.path.getsize(final_path) > 0:
        return ("hit", key, src_sm, os.path.getsize(final_path), "")
    fd_in, tmp_in = tempfile.mkstemp(prefix=f".pre_{key[:12]}_", suffix=".ptx", dir=cache_dir)
    tmp_out = tmp_in[:-4] + ".cubin"
    try:
        with os.fdopen(fd_in, "wb") as f:
            f.write(ptx)
        env = os.environ.copy()
        if prefix_base:
            env["NVK_PTXJIT_WINEPREFIX"] = prefix_base
        proc = subprocess.run(
            [jit_cmd, f"sm_{target_sm}", tmp_in, tmp_out],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=120,
        )
        if proc.returncode != 0 or not os.path.isfile(tmp_out) or os.path.getsize(tmp_out) == 0:
            err = (proc.stderr + proc.stdout).decode("utf-8", "replace").strip()
            return ("fail", key, src_sm, 0, err[:400])
        sz = os.path.getsize(tmp_out)
        os.replace(tmp_out, final_path)
        return ("ok", key, src_sm, sz, "")
    except Exception as exc:
        return ("fail", key, src_sm, 0, str(exc))
    finally:
        for p in (tmp_in, tmp_out):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sm", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="Compile at most N unique modules (0=all)")
    ap.add_argument("--jit-cmd", default=os.environ.get("NVK_PTXJIT_CMD",
        "/Users/romanliutikov/.gemini/antigravity/scratch/win-stack/ptxjit/nvk-ptxjit"))
    ap.add_argument("--cache-dir", default=os.environ.get("NVK_CUBIN_CACHE_DIR",
        os.path.expanduser("~/.cache/mesa_shader_cache")))
    ap.add_argument("dlls", nargs="*")
    args = ap.parse_args()

    dlls = args.dlls
    if not dlls:
        common = os.path.expanduser(
            "~/Applications/Sikarugir/Steam.app/Contents/SharedSupport/prefix/drive_c/"
            "Program Files (x86)/Steam/steamapps/common"
        )
        patterns = [
            f"{common}/Metro Exodus Enhanced Edition/nvngx_dlss.dll",
            f"{common}/S.T.A.L.K.E.R. 2*/**/nvngx_dlss.dll",
            f"{common}/S.T.A.L.K.E.R. 2*/**/nvngx_dlssd.dll",
            f"{common}/S.T.A.L.K.E.R. 2*/**/nvngx_dlssg.dll",
        ]
        for pat in patterns:
            dlls.extend(sorted(glob.glob(pat, recursive=True)))

    if not dlls:
        print("No DLSS DLLs found.", file=sys.stderr)
        return 1

    sm_dir = os.path.join(args.cache_dir, f"nvk_cubin_sm{args.sm}")
    os.makedirs(sm_dir, exist_ok=True)

    unique = {}
    for dll in dlls:
        mods = extract_best_ptx_per_fatbin(dll, args.sm)
        print(f"[scan] {os.path.basename(dll)}: {len(mods)} PTX fatbins ({dll})")
        for src_sm, ptx in mods:
            k = cache_key(args.sm, ptx)
            unique.setdefault(k, (src_sm, ptx))

    items = list(unique.items())
    if args.limit > 0:
        items = items[:args.limit]
    print(f"[prewarm] {len(items)} unique PTX modules -> {sm_dir} (jobs={args.jobs})")

    shared_prefix = os.path.expanduser("~/.cache/nvk-ptxjit-wineprefix")
    os.makedirs(shared_prefix, exist_ok=True)

    work = [
        (args.jit_cmd, args.sm, sm_dir, k, src_sm, ptx, shared_prefix)
        for k, (src_sm, ptx) in items
    ]
    t0 = time.monotonic()
    counts = {"hit": 0, "ok": 0, "fail": 0}
    total_bytes = 0
    fails = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for i, (status, key, src_sm, sz, err) in enumerate(ex.map(compile_one, work), 1):
            counts[status] += 1
            total_bytes += sz
            if status == "fail":
                fails.append((key[:12], src_sm, err))
            if i % 10 == 0 or i == len(work) or status == "fail":
                print(f"  [{i}/{len(work)}] hit={counts['hit']} ok={counts['ok']} fail={counts['fail']}"
                      + (f" FAIL {key[:12]}(sm_{src_sm}): {err}" if status == "fail" else ""), flush=True)

    dt = time.monotonic() - t0
    print(f"[done] {dt:.1f}s | hit={counts['hit']} ok={counts['ok']} fail={counts['fail']} "
          f"| total_cubin={total_bytes / (1024 * 1024):.2f} MiB")
    if fails:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
