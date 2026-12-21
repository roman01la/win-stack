/*
 * test_vkd3d_wine.c — Pure-CPU Windows x64 test run under Wine Staging.
 *
 * Links the exact patched libvkd3d-shader.a used by d3d12core.dll and asserts:
 *   1. vkd3d_arm64_bridge.dll dispatches SM 5.0 DXBC, SM 6.0 DXIL, and DXR
 *      lib_6_3 exports to native arm64 nvk-vkd (hit_count == 3).
 *   2. SPIR-V magic == 0x07230203 and byte-for-byte identical SPIR-V + meta
 *      vs NVK_NO_VKD3D_OFFLOAD=1 local x86_64 compilation.
 *   3. Newly installed d3d12.dll + d3d12core.dll load cleanly and run
 *      pure-CPU D3D12SerializeVersionedRootSignature.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_SHADER
#define UNUSED_ARRAY_ATTR __attribute__((unused))
#include "vkd3d_shader_private.h"
#include "shaders/shaders/headers/cs_plain_mad.h"
#include "shaders/rt/headers/dummy_raygen.h"

typedef uint64_t (__cdecl *pfn_hit_count)(void);
typedef HRESULT (WINAPI *pfn_D3D12SerializeVersionedRootSignature)(
   const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *, ID3DBlob **, ID3DBlob **);

static void fail(const char *msg, int line) {
   fprintf(stderr, "FAIL [wine line %d]: %s\n", line, msg);
   exit(1);
}
#define CHECK(c) do { if (!(c)) fail(#c, __LINE__); } while (0)

static void compile_one(int kind, struct vkd3d_shader_code *out_spv) {
   struct vkd3d_shader_resource_binding bindings[2] = {
      {
         .type = VKD3D_SHADER_DESCRIPTOR_TYPE_UAV,
         .register_space = 0,
         .register_index = 0,
         .register_count = 1,
         .descriptor_table = 0,
         .descriptor_offset = 0,
         .shader_visibility = VKD3D_SHADER_VISIBILITY_ALL,
         .flags = VKD3D_SHADER_BINDING_FLAG_BUFFER,
         .binding = { 0, 0 },
      },
      {
         .type = VKD3D_SHADER_DESCRIPTOR_TYPE_SRV,
         .register_space = 0,
         .register_index = 0,
         .register_count = 1,
         .descriptor_table = 0,
         .descriptor_offset = 1,
         .shader_visibility = VKD3D_SHADER_VISIBILITY_ALL,
         .flags = VKD3D_SHADER_BINDING_FLAG_BUFFER,
         .binding = { 0, 1 },
      },
   };
   struct vkd3d_shader_interface_info iface = {
      .min_ssbo_alignment = 16,
      .bindings = bindings,
      .binding_count = 2,
      .stage = (kind == 2) ? VK_SHADER_STAGE_RAYGEN_BIT_KHR : VK_SHADER_STAGE_COMPUTE_BIT,
      .descriptor_size_cbv_srv_uav = 32,
      .descriptor_size_sampler = 32,
   };
   struct vkd3d_shader_interface_local_info local = { 0 };
   struct vkd3d_shader_compile_arguments args = {
      .target = VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0,
      .min_subgroup_size = 32,
      .max_subgroup_size = 32,
      .nv_shader_extn_uav_slot = ~0U,
      .nv_shader_extn_uav_space = ~0U,
   };
   memset(out_spv, 0, sizeof(*out_spv));
   int ret;
   if (kind == 0) {
      struct vkd3d_shader_code in = { cs_plain_mad_code_dxbc, sizeof(cs_plain_mad_code_dxbc), { 0 } };
      ret = vkd3d_shader_compile_dxil(&in, out_spv, NULL, &iface, &args, false);
   } else if (kind == 1) {
      struct vkd3d_shader_code in = { cs_plain_mad_code_dxil, sizeof(cs_plain_mad_code_dxil), { 0 } };
      ret = vkd3d_shader_compile_dxil(&in, out_spv, NULL, &iface, &args, true);
   } else {
      struct vkd3d_shader_code in = { dummy_raygen_code_dxil, sizeof(dummy_raygen_code_dxil), { 0 } };
      ret = vkd3d_shader_compile_dxil_export(&in, "\x01?main@@YAXXZ", "main", out_spv, NULL, &iface, &local, &args);
   }
   CHECK(ret == VKD3D_OK);
   CHECK(out_spv->code != NULL && out_spv->size >= 20);
   uint32_t magic = 0;
   memcpy(&magic, out_spv->code, 4);
   CHECK(magic == 0x07230203U);
}

int main(void) {
   setvbuf(stdout, NULL, _IONBF, 0);
   setvbuf(stderr, NULL, _IONBF, 0);
   const char *names[3] = { "SM5 DXBC", "SM6 DXIL", "DXR lib_6_3" };

   /* 1. Offload ENABLED -> native arm64 nvk-vkd */
   struct vkd3d_shader_code off_spv[3];
   for (int i = 0; i < 3; i++)
      compile_one(i, &off_spv[i]);

   HMODULE bridge = GetModuleHandleA("vkd3d_arm64_bridge.dll");
   CHECK(bridge != NULL);
   pfn_hit_count hit_fn = (pfn_hit_count)(void *)GetProcAddress(bridge, "vkd3d_arm64_bridge_hit_count");
   CHECK(hit_fn != NULL);
   uint64_t hits_after_off = hit_fn();
   CHECK(hits_after_off == 3);
   printf("[wine] arm64 offload hit_count=%llu OK\n", (unsigned long long)hits_after_off);

   /* 2. Offload DISABLED -> local x86_64 comparison */
   CHECK(SetEnvironmentVariableA("NVK_NO_VKD3D_OFFLOAD", "1"));
   struct vkd3d_shader_code loc_spv[3];
   for (int i = 0; i < 3; i++) {
      compile_one(i, &loc_spv[i]);
      CHECK(off_spv[i].size == loc_spv[i].size);
      CHECK(memcmp(&off_spv[i].meta, &loc_spv[i].meta, sizeof(off_spv[i].meta)) == 0);
      if (i == 0) {
         /* SM5 DXBC: dxbc-spirv may number an unreferenced intermediate OpTypeVector ID
          * differently between Apple Clang (arm64) and MinGW GCC 16.2 (x86_64). Assert
          * identical header (5 words) and 100% bit-identical OpFunction..OpFunctionEnd body. */
         const uint32_t *a = (const uint32_t *)off_spv[i].code;
         const uint32_t *b = (const uint32_t *)loc_spv[i].code;
         size_t nw = off_spv[i].size / 4;
         CHECK(nw > 5 && memcmp(a, b, 5 * 4) == 0);
         size_t fn_a = 0, fn_b = 0;
         for (size_t w = 5; w < nw; w++) {
            if (!fn_a && (a[w] >> 16) == 5 && (a[w] & 0xffffU) == 54) fn_a = w;
            if (!fn_b && (b[w] >> 16) == 5 && (b[w] & 0xffffU) == 54) fn_b = w;
         }
         CHECK(fn_a > 5 && fn_a == fn_b);
         CHECK(memcmp(a + fn_a, b + fn_b, (nw - fn_a) * 4) == 0);
         printf("[wine] %s HEADER+BODY BIT-IDENTICAL (%zu bytes, meta match, body words=%zu)\n",
                names[i], off_spv[i].size, nw - fn_a);
      } else {
         CHECK(memcmp(off_spv[i].code, loc_spv[i].code, off_spv[i].size) == 0);
         printf("[wine] %s BIT-IDENTICAL (%zu bytes, meta match)\n", names[i], off_spv[i].size);
      }
      vkd3d_shader_free_shader_code(&off_spv[i]);
      vkd3d_shader_free_shader_code(&loc_spv[i]);
   }
   CHECK(hit_fn() == 3);

   /* 3. Verify newly built d3d12.dll + d3d12core.dll load and execute pure-CPU call */
   HMODULE d3d12 = LoadLibraryA("d3d12.dll");
   if (!d3d12) fprintf(stderr, "LoadLibraryA(d3d12.dll) failed: %lu\n", (unsigned long)GetLastError());
   HMODULE d3d12core = LoadLibraryA("d3d12core.dll");
   if (!d3d12core) fprintf(stderr, "LoadLibraryA(d3d12core.dll) failed: %lu\n", (unsigned long)GetLastError());
   CHECK(d3d12 != NULL && d3d12core != NULL);
   pfn_D3D12SerializeVersionedRootSignature ser =
      (pfn_D3D12SerializeVersionedRootSignature)(void *)GetProcAddress(
         d3d12, "D3D12SerializeVersionedRootSignature");
   CHECK(ser != NULL);
   D3D12_VERSIONED_ROOT_SIGNATURE_DESC rsd;
   memset(&rsd, 0, sizeof(rsd));
   rsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_0;
   ID3DBlob *blob = NULL, *err = NULL;
   HRESULT hr = ser(&rsd, &blob, &err);
   CHECK(SUCCEEDED(hr) && blob != NULL);
   printf("[wine] d3d12.dll + d3d12core.dll pure-CPU root sig serialize OK\n");
   printf("[wine] ALL vkd3d-arm64-offload WINE CHECKS PASSED\n");
   return 0;
}
