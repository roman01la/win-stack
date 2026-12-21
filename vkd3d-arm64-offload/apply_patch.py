#!/usr/bin/env python3
"""Idempotently hooks vkd3d_shader_compile_dxil{,_export} in libs/vkd3d-shader/dxil.c
to offload compilation to native arm64 nvk-vkd via vkd3d_arm64_bridge.dll."""
from pathlib import Path
import sys

MARKER = "VKD3D_ARM64_OFFLOAD_HOOK"

HOOK_HELPER = r'''
/* VKD3D_ARM64_OFFLOAD_HOOK */
#if defined(_WIN32) && !defined(VKD3D_ARM64_HOST_BUILD)
#include "vkd3d_platform.h"
#include "vkd3d_arm64_proto.h"

typedef int (__cdecl *pfn_vkd3d_arm64_bridge_call)(
    uint32_t op, const void *req, uint32_t req_len,
    void **out_resp, uint32_t *out_resp_len);
typedef void (__cdecl *pfn_vkd3d_arm64_bridge_free)(void *ptr);

static INIT_ONCE g_arm64_once = INIT_ONCE_STATIC_INIT;
static pfn_vkd3d_arm64_bridge_call g_arm64_call = NULL;
static pfn_vkd3d_arm64_bridge_free g_arm64_free = NULL;

static BOOL CALLBACK vkd3d_arm64_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
    HMODULE mod;
    (void)once; (void)param; (void)ctx;
    mod = GetModuleHandleA("vkd3d_arm64_bridge.dll");
    if (!mod)
        mod = LoadLibraryA("vkd3d_arm64_bridge.dll");
    if (mod)
    {
        g_arm64_call = (pfn_vkd3d_arm64_bridge_call)(void *)GetProcAddress(mod, "vkd3d_arm64_bridge_call");
        g_arm64_free = (pfn_vkd3d_arm64_bridge_free)(void *)GetProcAddress(mod, "vkd3d_arm64_bridge_free");
    }
    return TRUE;
}

static bool vkd3d_try_arm64_offload(bool is_export, bool is_dxil,
        const struct vkd3d_shader_code *dxbc,
        const char *export_name, const char *demangled_export,
        struct vkd3d_shader_code *spirv,
        struct vkd3d_shader_code_debug *spirv_debug,
        const struct vkd3d_shader_interface_info *shader_interface_info,
        const struct vkd3d_shader_interface_local_info *shader_interface_local_info,
        const struct vkd3d_shader_compile_arguments *compiler_args,
        int *out_ret)
{
    char env_buf[16];
    struct vkd3d_wbuf w;
    struct vkd3d_rbuf r;
    void *resp = NULL;
    uint32_t resp_len = 0;
    uint32_t magic, spirv_size, io_cnt, i;
    int32_t vret;
    struct vkd3d_shader_meta meta;
    char *dbg_name = NULL;
    uint8_t has_io = 0;
    int rc;

    if (vkd3d_get_env_var("NVK_NO_VKD3D_OFFLOAD", env_buf, sizeof(env_buf)) &&
            strcmp(env_buf, "1") == 0)
        return false;

    InitOnceExecuteOnce(&g_arm64_once, vkd3d_arm64_init_cb, NULL, NULL);
    if (!g_arm64_call || !g_arm64_free)
        return false;

    vkd3d_wb_init(&w, dxbc->size + 1024);
    vkd3d_wb_u32(&w, VKD3D_ARM64_PROTO_MAGIC);
    vkd3d_wb_u32(&w, VKD3D_ARM64_PROTO_VER);
    vkd3d_wb_u8(&w, is_dxil ? 1 : 0);
    vkd3d_wb_u8(&w, spirv_debug ? 1 : 0);
    vkd3d_wb_u64(&w, spirv->meta.hash);
    vkd3d_wb_u32(&w, (uint32_t)dxbc->size);
    if (dxbc->size && dxbc->code)
        vkd3d_wb_bytes(&w, dxbc->code, dxbc->size);

    if (is_export)
    {
        vkd3d_wb_cstr(&w, export_name);
        vkd3d_wb_cstr(&w, demangled_export);
    }

    vkd3d_wb_interface_info(&w, shader_interface_info);
    if (is_export)
        vkd3d_wb_local_info(&w, shader_interface_local_info, shader_interface_info);
    vkd3d_wb_compile_args(&w, compiler_args);

    if (w.oom)
    {
        vkd3d_wb_fini(&w);
        return false;
    }

    rc = g_arm64_call(is_export ? VKD3D_ARM64_OP_COMPILE_DXIL_EXPORT : VKD3D_ARM64_OP_COMPILE_DXIL,
                      w.data, (uint32_t)w.len, &resp, &resp_len);
    vkd3d_wb_fini(&w);
    if (rc != 0 || !resp || resp_len < 44)
    {
        if (resp)
            g_arm64_free(resp);
        return false;
    }

    vkd3d_rb_init(&r, (const uint8_t *)resp, resp_len);
    magic = vkd3d_rb_u32(&r);
    vret = vkd3d_rb_i32(&r);
    spirv_size = vkd3d_rb_u32(&r);
    vkd3d_rb_bytes(&r, &meta, sizeof(meta));
    dbg_name = vkd3d_rb_cstr(&r);

    if (r.err || magic != VKD3D_ARM64_PROTO_MAGIC || spirv_size > r.len - r.pos)
    {
        free(dbg_name);
        g_arm64_free(resp);
        return false;
    }

    spirv->meta = meta;
    if (spirv_size > 0 && vret == VKD3D_OK)
    {
        void *code = vkd3d_malloc(spirv_size);
        if (!code)
        {
            free(dbg_name);
            g_arm64_free(resp);
            return false;
        }
        memcpy(code, r.data + r.pos, spirv_size);
        spirv->code = code;
        spirv->size = spirv_size;
    }
    r.pos += spirv_size;

    if (spirv_debug)
    {
        memset(spirv_debug, 0, sizeof(*spirv_debug));
        if (dbg_name)
            spirv_debug->debug_entry_point_name = vkd3d_strdup(dbg_name);
    }
    free(dbg_name);

    has_io = vkd3d_rb_u8(&r);
    if (!r.err && has_io)
    {
        io_cnt = vkd3d_rb_u32(&r);
        if (!r.err && shader_interface_info && shader_interface_info->stage_output_map)
        {
            vkd3d_shader_stage_io_map_free(shader_interface_info->stage_output_map);
            for (i = 0; i < io_cnt && !r.err; i++)
            {
                char *sname = vkd3d_rb_cstr(&r);
                uint32_t sidx = vkd3d_rb_u32(&r);
                uint32_t loc = vkd3d_rb_u32(&r);
                uint32_t cmp = vkd3d_rb_u32(&r);
                uint32_t flg = vkd3d_rb_u32(&r);
                if (!r.err)
                {
                    struct vkd3d_shader_stage_io_entry *e =
                        vkd3d_shader_stage_io_map_append(shader_interface_info->stage_output_map,
                                                         sname ? sname : "", sidx);
                    if (e)
                    {
                        e->vk_location = loc;
                        e->vk_component = cmp;
                        e->vk_flags = flg;
                    }
                }
                free(sname);
            }
        }
    }

    g_arm64_free(resp);
    *out_ret = vret;
    return true;
}
#endif
'''

DXIL_ANCHOR = """    /* Cannot replace mesh shaders until we have reflected the IO layout. */
    if (shader_interface_info->stage != VK_SHADER_STAGE_MESH_BIT_EXT &&
            vkd3d_shader_replace(hash, &spirv->code, &spirv->size))
    {
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_REPLACED;
        return ret;
    }"""

DXIL_HOOK = DXIL_ANCHOR + """

#if defined(_WIN32) && !defined(VKD3D_ARM64_HOST_BUILD)
    if (vkd3d_try_arm64_offload(false, is_dxil, dxbc, NULL, NULL, spirv, spirv_debug,
            shader_interface_info, NULL, compiler_args, &ret))
        return ret;
#endif"""

EXPORT_ANCHOR = """    if (demangled_export && vkd3d_shader_replace_export(hash, &spirv->code, &spirv->size, demangled_export))
    {
        spirv->meta.flags |= VKD3D_SHADER_META_FLAG_REPLACED;
        return ret;
    }"""

EXPORT_HOOK = EXPORT_ANCHOR + """

#if defined(_WIN32) && !defined(VKD3D_ARM64_HOST_BUILD)
    if (vkd3d_try_arm64_offload(true, true, dxil, export, demangled_export, spirv, spirv_debug,
            shader_interface_info, shader_interface_local_info, compiler_args, &ret))
        return ret;
#endif"""


def patch_macos_compat(root: Path):
    th = root / "include/private/vkd3d_threads.h"
    if th.exists():
        s = th.read_text()
        if "pthread_setname_np(name)" not in s:
            s = s.replace(
                "    pthread_setname_np(pthread_self(), name);",
                "#ifdef __APPLE__\n    pthread_setname_np(name);\n#else\n    pthread_setname_np(pthread_self(), name);\n#endif",
                1,
            )
            s = s.replace(
                "    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);",
                "#ifndef __APPLE__\n    pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);\n#endif",
                1,
            )
            th.write_text(s)
            print(f"[apply_patch] Patched macOS threads in {th}")
    fu = root / "libs/vkd3d-common/file_utils.c"
    if fu.exists():
        s = fu.read_text()
        if "renamex_np" not in s:
            s = s.replace(
                "    return renameat2(AT_FDCWD, from_path, AT_FDCWD, to_path, RENAME_NOREPLACE) == 0;",
                "#ifdef __APPLE__\n    return renamex_np(from_path, to_path, RENAME_EXCL) == 0;\n#else\n    return renameat2(AT_FDCWD, from_path, AT_FDCWD, to_path, RENAME_NOREPLACE) == 0;\n#endif",
                1,
            )
            fu.write_text(s)
            print(f"[apply_patch] Patched macOS file_utils in {fu}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: apply_patch.py <path/to/dxil.c>")
    p = Path(sys.argv[1])
    patch_macos_compat(p.parents[2])
    src = p.read_text()
    if MARKER in src:
        print(f"[apply_patch] Already patched: {p}")
        return
    inc_anchor = "#include <dxil_spirv_c.h>"
    assert inc_anchor in src, "missing dxil_spirv_c.h include"
    assert DXIL_ANCHOR in src, "missing DXIL anchor"
    assert EXPORT_ANCHOR in src, "missing EXPORT anchor"
    src = src.replace(inc_anchor, inc_anchor + "\n" + HOOK_HELPER, 1)
    src = src.replace(DXIL_ANCHOR, DXIL_HOOK, 1)
    src = src.replace(EXPORT_ANCHOR, EXPORT_HOOK, 1)
    p.write_text(src)
    print(f"[apply_patch] Patched {p}")


if __name__ == "__main__":
    main()
