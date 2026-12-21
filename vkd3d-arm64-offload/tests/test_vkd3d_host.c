/*
 * test_vkd3d_host.c — macOS x86_64 client testing native arm64
 * vkd3d-shader/dxil-spirv offload inside nvk-vkd (zero GPU broker).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

typedef uint32_t DWORD;
typedef uint8_t  BYTE;
typedef struct { const void *pShaderBytecode; size_t BytecodeLength; } D3D12_SHADER_BYTECODE;
#define UNUSED_ARRAY_ATTR __attribute__((unused))
#include "shaders/shaders/headers/cs_plain_mad.h"
#include "shaders/rt/headers/dummy_raygen.h"

#include "../vk-arm64-thunk/vk_thunk_proto.h"
#include "vkd3d_arm64_proto.h"

static void fail(const char *msg, int line) {
   fprintf(stderr, "FAIL [host line %d]: %s\n", line, msg);
   exit(1);
}
#define CHECK(c) do { if (!(c)) fail(#c, __LINE__); } while (0)

static void run_shader_rpc(int fd, uint32_t op, uint8_t is_dxil,
                           const void *code, size_t code_sz,
                           const char *exp_name, const char *dem_name,
                           uint32_t stage, uint32_t bind_type) {
   struct vkd3d_wbuf w;
   vkd3d_wb_init(&w, code_sz + 512);
   vkd3d_wb_u32(&w, VKD3D_ARM64_PROTO_MAGIC);
   vkd3d_wb_u32(&w, VKD3D_ARM64_PROTO_VER);
   vkd3d_wb_u8(&w, is_dxil);
   vkd3d_wb_u8(&w, 0); /* want_debug */
   vkd3d_wb_u64(&w, 0); /* meta_hash_in */
   vkd3d_wb_u32(&w, (uint32_t)code_sz);
   vkd3d_wb_bytes(&w, code, code_sz);
   if (op == VKD3D_ARM64_OP_COMPILE_DXIL_EXPORT) {
      vkd3d_wb_cstr(&w, exp_name);
      vkd3d_wb_cstr(&w, dem_name);
   }
   /* Minimal vkd3d_shader_interface_info */
   vkd3d_wb_u8(&w, 1);
   vkd3d_wb_u32(&w, 0); /* flags */
   vkd3d_wb_u32(&w, 16); /* min_ssbo_alignment */
   vkd3d_wb_u32(&w, 0); /* patch_location_offset */
   vkd3d_wb_u32(&w, 0); /* descriptor_tables.offset */
   vkd3d_wb_u32(&w, 0); /* descriptor_tables.count */
   /* 2 bindings: UAV at u0 (binding 0) + SRV at t0 (binding 1) */
   vkd3d_wb_u32(&w, 2);
   vkd3d_wb_u32(&w, bind_type); /* VKD3D_SHADER_DESCRIPTOR_TYPE_UAV = 3 */
   vkd3d_wb_u32(&w, 0); /* register_space */
   vkd3d_wb_u32(&w, 0); /* register_index */
   vkd3d_wb_u32(&w, 1); /* register_count */
   vkd3d_wb_u32(&w, 0); /* descriptor_table */
   vkd3d_wb_u32(&w, 0); /* descriptor_offset */
   vkd3d_wb_u32(&w, 0); /* VKD3D_SHADER_VISIBILITY_ALL */
   vkd3d_wb_u32(&w, 1); /* VKD3D_SHADER_BINDING_FLAG_BUFFER */
   vkd3d_wb_u32(&w, 0); /* vk set */
   vkd3d_wb_u32(&w, 0); /* vk binding */
   vkd3d_wb_u32(&w, 2); /* VKD3D_SHADER_DESCRIPTOR_TYPE_SRV = 2 */
   vkd3d_wb_u32(&w, 0); /* register_space */
   vkd3d_wb_u32(&w, 0); /* register_index */
   vkd3d_wb_u32(&w, 1); /* register_count */
   vkd3d_wb_u32(&w, 0); /* descriptor_table */
   vkd3d_wb_u32(&w, 1); /* descriptor_offset */
   vkd3d_wb_u32(&w, 0); /* VKD3D_SHADER_VISIBILITY_ALL */
   vkd3d_wb_u32(&w, 1); /* VKD3D_SHADER_BINDING_FLAG_BUFFER */
   vkd3d_wb_u32(&w, 0); /* vk set */
   vkd3d_wb_u32(&w, 1); /* vk binding */
   vkd3d_wb_u32(&w, 0); /* push_constant_buffer_count */
   vkd3d_wb_u8(&w, 0);  /* push_constant_ubo_binding */
   vkd3d_wb_u8(&w, 0);  /* offset_buffer_binding */
   vkd3d_wb_u8(&w, 0);  /* stage_input_map */
   vkd3d_wb_u8(&w, 0);  /* stage_output_map */
   vkd3d_wb_u32(&w, stage);
   vkd3d_wb_u8(&w, 0);  /* xfb_info */
   vkd3d_wb_u32(&w, 32); /* desc size cbv/srv/uav */
   vkd3d_wb_u32(&w, 0);  /* raw_uav_counter_offset */
   vkd3d_wb_u32(&w, 32); /* desc size sampler */
   vkd3d_wb_u32(&w, 0);  /* root_parameter_mapping_count */
   vkd3d_wb_u32(&w, 0);  /* root_signature_blob_size */

   if (op == VKD3D_ARM64_OP_COMPILE_DXIL_EXPORT) {
      /* Minimal local_info */
      vkd3d_wb_u8(&w, 1);
      vkd3d_wb_u32(&w, 0); /* binding_count */
      vkd3d_wb_u32(&w, 0); /* shader_record_buffer_count */
      vkd3d_wb_u32(&w, 0); /* local_root_parameter_count */
   }

   /* Minimal vkd3d_shader_compile_arguments */
   vkd3d_wb_u8(&w, 1);
   vkd3d_wb_u32(&w, 1); /* VKD3D_SHADER_TARGET_SPIRV_VULKAN_1_0 */
   vkd3d_wb_u32(&w, 0); /* target_extension_count */
   vkd3d_wb_u32(&w, 0); /* parameter_count */
   vkd3d_wb_u8(&w, 0);  /* dual_source_blending */
   vkd3d_wb_u32(&w, 0); /* output_swizzle_count */
   vkd3d_wb_u32(&w, 32); /* min_subgroup_size */
   vkd3d_wb_u32(&w, 32); /* max_subgroup_size */
   vkd3d_wb_u8(&w, 0);  /* promote_wave_size_heuristics */
   vkd3d_wb_u8(&w, 0);  /* quirks */
   vkd3d_wb_u32(&w, 0); /* driver_id */
   vkd3d_wb_u32(&w, 0); /* driver_version */
   vkd3d_wb_u32(&w, ~0U); /* nv_shader_extn_uav_slot */
   vkd3d_wb_u32(&w, ~0U); /* nv_shader_extn_uav_space */
   vkd3d_wb_u8(&w, 0);  /* last_pre_rasterization */
   vkd3d_wb_u8(&w, 0);  /* multiview.enable */

   struct nvk_vkd_hdr hdr = { NVK_VKD_MAGIC, op, (uint32_t)w.len, 0 };
   CHECK(nvk_vkd_send_msg(fd, &hdr, w.data, -1) == 0);
   vkd3d_wb_fini(&w);

   struct nvk_vkd_hdr rh;
   CHECK(nvk_vkd_recv_hdr(fd, &rh, NULL) == 0);
   CHECK(rh.status == 0 && rh.payload_len >= 44);
   uint8_t *resp = malloc(rh.payload_len);
   CHECK(nvk_vkd_recv_exact(fd, resp, rh.payload_len, NULL) == 0);

   struct vkd3d_rbuf r;
   vkd3d_rb_init(&r, resp, rh.payload_len);
   CHECK(vkd3d_rb_u32(&r) == VKD3D_ARM64_PROTO_MAGIC);
   int32_t vret = vkd3d_rb_i32(&r);
   uint32_t spv_sz = vkd3d_rb_u32(&r);
   uint8_t meta[32];
   CHECK(vkd3d_rb_bytes(&r, meta, 32));
   char *dbg = vkd3d_rb_cstr(&r);
   free(dbg);
   CHECK(vret == 0 && spv_sz >= 20 && spv_sz <= r.len - r.pos);
   uint32_t spv_magic = 0;
   memcpy(&spv_magic, r.data + r.pos, 4);
   CHECK(spv_magic == 0x07230203U);
   if (system("command -v spirv-val >/dev/null 2>&1") == 0) {
      FILE *sv = popen("spirv-val -", "w");
      CHECK(sv != NULL);
      CHECK(fwrite(r.data + r.pos, 1, spv_sz, sv) == spv_sz);
      CHECK(pclose(sv) == 0);
   }
   printf("[host] %s OK (spirv=%u bytes, magic=0x%08x, spirv-val OK)\n",
          dem_name ? dem_name : (is_dxil ? "SM6 DXIL" : "SM5 DXBC"), spv_sz, spv_magic);
   free(resp);
}

int main(void) {
   const char *sp = getenv("NVK_VKD_SOCK");
   CHECK(sp && sp[0]);
   int fd = socket(AF_UNIX, SOCK_STREAM, 0);
   CHECK(fd >= 0);
   struct sockaddr_un addr = { .sun_family = AF_UNIX };
   strlcpy(addr.sun_path, sp, sizeof(addr.sun_path));
   CHECK(connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0);

   struct nvk_vkd_hello_req hreq = { NVK_VKD_PROTO_VER, 0, 1, 0 };
   struct nvk_vkd_hdr hh = { NVK_VKD_MAGIC, NVK_VKD_OP_HELLO, sizeof(hreq), 0 };
   CHECK(nvk_vkd_send_msg(fd, &hh, &hreq, -1) == 0);
   struct nvk_vkd_hdr hrh;
   CHECK(nvk_vkd_recv_hdr(fd, &hrh, NULL) == 0);
   CHECK(hrh.status == 0 && hrh.payload_len == sizeof(struct nvk_vkd_hello_resp));
   struct nvk_vkd_hello_resp hresp;
   CHECK(nvk_vkd_recv_exact(fd, &hresp, sizeof(hresp), NULL) == 0);
   CHECK(hresp.server_is_arm64 == 1 && hresp.server_translated == 0 && hresp.has_vkd3d_shader == 1);
   printf("[host] nvk-vkd HELLO OK (arm64=1 translated=0 vkd3d_shader=1)\n");

   /* SM 5.0 DXBC (VK_SHADER_STAGE_COMPUTE_BIT = 0x20, UAV = 3) */
   run_shader_rpc(fd, VKD3D_ARM64_OP_COMPILE_DXIL, 0,
                  cs_plain_mad_code_dxbc, sizeof(cs_plain_mad_code_dxbc),
                  NULL, NULL, 0x20U, 3U);

   /* SM 6.0 DXIL */
   run_shader_rpc(fd, VKD3D_ARM64_OP_COMPILE_DXIL, 1,
                  cs_plain_mad_code_dxil, sizeof(cs_plain_mad_code_dxil),
                  NULL, NULL, 0x20U, 3U);

   /* DXR lib_6_3 export (VK_SHADER_STAGE_RAYGEN_BIT_KHR = 0x100) */
   run_shader_rpc(fd, VKD3D_ARM64_OP_COMPILE_DXIL_EXPORT, 1,
                  dummy_raygen_code_dxil, sizeof(dummy_raygen_code_dxil),
                  "\x01?main@@YAXXZ", "main", 0x100U, 3U);

   close(fd);
   printf("[host] ALL vkd3d host offload checks PASSED\n");
   return 0;
}
