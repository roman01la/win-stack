/*
 * vkd3d_shader_arm64_host.c
 *
 * Native arm64 shared library loaded by nvk-vkd to execute VKD3D-Proton 3.2's
 * vkd3d-shader + dxil-spirv + dxbc-spirv compiler natively on Apple Silicon.
 */
#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_SHADER
#include "vkd3d_shader_private.h"
#include "vkd3d_arm64_proto.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* Tiny arena for reconstructed structs freed after one compile call */
struct d_arena_node {
   void *ptr;
   struct d_arena_node *next;
};
struct d_arena {
   struct d_arena_node *head;
};
static void *d_alloc(struct d_arena *a, size_t n) {
   if (!n) return NULL;
   void *p = calloc(1, n);
   if (!p) return NULL;
   struct d_arena_node *nd = (struct d_arena_node *)malloc(sizeof(*nd));
   if (!nd) { free(p); return NULL; }
   nd->ptr = p;
   nd->next = a->head;
   a->head = nd;
   return p;
}
static char *d_dup_cstr(struct d_arena *a, struct vkd3d_rbuf *r) {
   char *tmp = vkd3d_rb_cstr(r);
   if (!tmp) return NULL;
   struct d_arena_node *nd = (struct d_arena_node *)malloc(sizeof(*nd));
   if (!nd) { free(tmp); r->err = true; return NULL; }
   nd->ptr = tmp;
   nd->next = a->head;
   a->head = nd;
   return tmp;
}
static void d_arena_fini(struct d_arena *a) {
   for (struct d_arena_node *n = a->head; n; ) {
      struct d_arena_node *nx = n->next;
      free(n->ptr);
      free(n);
      n = nx;
   }
   a->head = NULL;
}

static struct vkd3d_shader_stage_io_map *rb_stage_io_map(struct d_arena *a, struct vkd3d_rbuf *r) {
   if (!vkd3d_rb_u8(r)) return NULL;
   uint32_t cnt = vkd3d_rb_u32(r);
   struct vkd3d_shader_stage_io_map *m = (struct vkd3d_shader_stage_io_map *)d_alloc(a, sizeof(*m));
   if (!m || r->err) return NULL;
   for (uint32_t i = 0; i < cnt && !r->err; i++) {
      char *name = d_dup_cstr(a, r);
      uint32_t idx = vkd3d_rb_u32(r);
      uint32_t loc = vkd3d_rb_u32(r);
      uint32_t cmp = vkd3d_rb_u32(r);
      uint32_t flg = vkd3d_rb_u32(r);
      if (r->err) break;
      struct vkd3d_shader_stage_io_entry *e = vkd3d_shader_stage_io_map_append(m, name ? name : "", idx);
      if (e) { e->vk_location = loc; e->vk_component = cmp; e->vk_flags = flg; }
   }
   return m;
}

static struct vkd3d_shader_interface_info *rb_interface_info(struct d_arena *a, struct vkd3d_rbuf *r,
                                                             struct vkd3d_shader_stage_io_map **out_map_to_free) {
   *out_map_to_free = NULL;
   if (!vkd3d_rb_u8(r)) return NULL;
   struct vkd3d_shader_interface_info *ii =
      (struct vkd3d_shader_interface_info *)d_alloc(a, sizeof(*ii));
   if (!ii) { r->err = true; return NULL; }
   ii->flags = vkd3d_rb_u32(r);
   ii->min_ssbo_alignment = vkd3d_rb_u32(r);
   ii->patch_location_offset = vkd3d_rb_u32(r);
   ii->descriptor_tables.offset = vkd3d_rb_u32(r);
   ii->descriptor_tables.count = vkd3d_rb_u32(r);

   ii->binding_count = vkd3d_rb_u32(r);
   if (ii->binding_count) {
      struct vkd3d_shader_resource_binding *bs =
         (struct vkd3d_shader_resource_binding *)d_alloc(a, ii->binding_count * sizeof(*bs));
      if (!bs) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < ii->binding_count && !r->err; i++)
         vkd3d_rb_res_binding(r, &bs[i]);
      ii->bindings = bs;
   }

   ii->push_constant_buffer_count = vkd3d_rb_u32(r);
   if (ii->push_constant_buffer_count) {
      struct vkd3d_shader_push_constant_buffer *pcs =
         (struct vkd3d_shader_push_constant_buffer *)d_alloc(a, ii->push_constant_buffer_count * sizeof(*pcs));
      if (!pcs) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < ii->push_constant_buffer_count && !r->err; i++) {
         pcs[i].register_space = vkd3d_rb_u32(r);
         pcs[i].register_index = vkd3d_rb_u32(r);
         pcs[i].shader_visibility = (enum vkd3d_shader_visibility)vkd3d_rb_u32(r);
         pcs[i].offset = vkd3d_rb_u32(r);
         pcs[i].size = vkd3d_rb_u32(r);
      }
      ii->push_constant_buffers = pcs;
   }

   if (vkd3d_rb_u8(r)) {
      struct vkd3d_shader_descriptor_binding *db =
         (struct vkd3d_shader_descriptor_binding *)d_alloc(a, sizeof(*db));
      if (!db) { r->err = true; return NULL; }
      db->set = vkd3d_rb_u32(r);
      db->binding = vkd3d_rb_u32(r);
      ii->push_constant_ubo_binding = db;
   }

   if (vkd3d_rb_u8(r)) {
      struct vkd3d_shader_descriptor_binding *db =
         (struct vkd3d_shader_descriptor_binding *)d_alloc(a, sizeof(*db));
      if (!db) { r->err = true; return NULL; }
      db->set = vkd3d_rb_u32(r);
      db->binding = vkd3d_rb_u32(r);
      ii->offset_buffer_binding = db;
   }

   struct vkd3d_shader_stage_io_map *in_map = rb_stage_io_map(a, r);
   struct vkd3d_shader_stage_io_map *out_map = rb_stage_io_map(a, r);
   ii->stage_input_map = in_map;
   ii->stage_output_map = out_map;
   /* Note: in_map entries are owned by vkd3d_shader_stage_io_map_free */
   if (in_map) { /* track for free after compile */ }
   *out_map_to_free = out_map;

   ii->stage = (VkShaderStageFlagBits)vkd3d_rb_u32(r);

   if (vkd3d_rb_u8(r)) {
      struct vkd3d_shader_transform_feedback_info *xfb =
         (struct vkd3d_shader_transform_feedback_info *)d_alloc(a, sizeof(*xfb));
      if (!xfb) { r->err = true; return NULL; }
      xfb->element_count = vkd3d_rb_u32(r);
      if (xfb->element_count) {
         struct vkd3d_shader_transform_feedback_element *es =
            (struct vkd3d_shader_transform_feedback_element *)d_alloc(a, xfb->element_count * sizeof(*es));
         if (!es) { r->err = true; return NULL; }
         for (unsigned int i = 0; i < xfb->element_count && !r->err; i++) {
            es[i].stream_index = vkd3d_rb_u32(r);
            es[i].semantic_name = d_dup_cstr(a, r);
            es[i].semantic_index = vkd3d_rb_u32(r);
            es[i].component_index = vkd3d_rb_u8(r);
            es[i].component_count = vkd3d_rb_u8(r);
            es[i].output_slot = vkd3d_rb_u8(r);
         }
         xfb->elements = es;
      }
      xfb->buffer_stride_count = vkd3d_rb_u32(r);
      if (xfb->buffer_stride_count) {
         unsigned int *st = (unsigned int *)d_alloc(a, xfb->buffer_stride_count * sizeof(*st));
         if (!st) { r->err = true; return NULL; }
         for (unsigned int i = 0; i < xfb->buffer_stride_count && !r->err; i++)
            st[i] = vkd3d_rb_u32(r);
         xfb->buffer_strides = st;
      }
      ii->xfb_info = xfb;
   }

   ii->descriptor_size_cbv_srv_uav = vkd3d_rb_u32(r);
   ii->raw_uav_counter_offset = vkd3d_rb_u32(r);
   ii->descriptor_size_sampler = vkd3d_rb_u32(r);

   ii->root_parameter_mapping_count = vkd3d_rb_u32(r);
   if (ii->root_parameter_mapping_count) {
      struct vkd3d_shader_root_parameter_mapping *ms =
         (struct vkd3d_shader_root_parameter_mapping *)d_alloc(a, ii->root_parameter_mapping_count * sizeof(*ms));
      if (!ms) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < ii->root_parameter_mapping_count && !r->err; i++) {
         ms[i].root_parameter = vkd3d_rb_u32(r);
         ms[i].offset = vkd3d_rb_u32(r);
         ms[i].vk_set = vkd3d_rb_u32(r);
         ms[i].vk_binding = vkd3d_rb_u32(r);
         ms[i].descriptor = vkd3d_rb_u8(r) != 0;
      }
      ii->root_parameter_mappings = ms;
   }

   uint32_t rs_sz = vkd3d_rb_u32(r);
   if (rs_sz) {
      void *rs_buf = d_alloc(a, rs_sz);
      if (!rs_buf || !vkd3d_rb_bytes(r, rs_buf, rs_sz)) { r->err = true; return NULL; }
      ii->root_signature_blob = rs_buf;
      ii->root_signature_blob_size = rs_sz;
   }
   return ii;
}

static struct vkd3d_shader_resource_binding *rb_binding_ref(
   struct d_arena *a, struct vkd3d_rbuf *r,
   const struct vkd3d_shader_interface_local_info *li,
   const struct vkd3d_shader_interface_info *gi) {
   uint8_t tag = vkd3d_rb_u8(r);
   if (tag == 0) return NULL;
   if (tag == 1) {
      uint32_t idx = vkd3d_rb_u32(r);
      if (!li || idx >= li->binding_count) { r->err = true; return NULL; }
      return (struct vkd3d_shader_resource_binding *)&li->bindings[idx];
   }
   if (tag == 2) {
      uint32_t idx = vkd3d_rb_u32(r);
      if (!gi || idx >= gi->binding_count) { r->err = true; return NULL; }
      return (struct vkd3d_shader_resource_binding *)&gi->bindings[idx];
   }
   struct vkd3d_shader_resource_binding *b =
      (struct vkd3d_shader_resource_binding *)d_alloc(a, sizeof(*b));
   if (!b) { r->err = true; return NULL; }
   vkd3d_rb_res_binding(r, b);
   return b;
}

static struct vkd3d_shader_interface_local_info *rb_local_info(
   struct d_arena *a, struct vkd3d_rbuf *r, const struct vkd3d_shader_interface_info *gi) {
   if (!vkd3d_rb_u8(r)) return NULL;
   struct vkd3d_shader_interface_local_info *li =
      (struct vkd3d_shader_interface_local_info *)d_alloc(a, sizeof(*li));
   if (!li) { r->err = true; return NULL; }

   li->binding_count = vkd3d_rb_u32(r);
   if (li->binding_count) {
      struct vkd3d_shader_resource_binding *bs =
         (struct vkd3d_shader_resource_binding *)d_alloc(a, li->binding_count * sizeof(*bs));
      if (!bs) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < li->binding_count && !r->err; i++)
         vkd3d_rb_res_binding(r, &bs[i]);
      li->bindings = bs;
   }

   li->shader_record_buffer_count = vkd3d_rb_u32(r);
   if (li->shader_record_buffer_count) {
      struct vkd3d_shader_push_constant_buffer *pcs =
         (struct vkd3d_shader_push_constant_buffer *)d_alloc(a, li->shader_record_buffer_count * sizeof(*pcs));
      if (!pcs) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < li->shader_record_buffer_count && !r->err; i++) {
         pcs[i].register_space = vkd3d_rb_u32(r);
         pcs[i].register_index = vkd3d_rb_u32(r);
         pcs[i].shader_visibility = (enum vkd3d_shader_visibility)vkd3d_rb_u32(r);
         pcs[i].offset = vkd3d_rb_u32(r);
         pcs[i].size = vkd3d_rb_u32(r);
      }
      li->shader_record_constant_buffers = pcs;
   }

   li->local_root_parameter_count = vkd3d_rb_u32(r);
   if (li->local_root_parameter_count) {
      struct vkd3d_shader_root_parameter *ps =
         (struct vkd3d_shader_root_parameter *)d_alloc(a, li->local_root_parameter_count * sizeof(*ps));
      if (!ps) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < li->local_root_parameter_count && !r->err; i++) {
         ps[i].parameter_type = (D3D12_ROOT_PARAMETER_TYPE)vkd3d_rb_u32(r);
         if (ps[i].parameter_type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            ps[i].constant.constant_index = vkd3d_rb_u32(r);
            ps[i].constant.constant_count = vkd3d_rb_u32(r);
         } else if (ps[i].parameter_type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            ps[i].descriptor_table.table_index = vkd3d_rb_u32(r);
            ps[i].descriptor_table.binding_count = vkd3d_rb_u32(r);
            ps[i].descriptor_table.first_binding = rb_binding_ref(a, r, li, gi);
         } else {
            ps[i].descriptor.raw_va_root_descriptor_index = vkd3d_rb_u32(r);
            ps[i].descriptor.binding = rb_binding_ref(a, r, li, gi);
         }
      }
      li->local_root_parameters = ps;
   }
   return li;
}

static struct vkd3d_shader_compile_arguments *rb_compile_args(struct d_arena *a, struct vkd3d_rbuf *r) {
   if (!vkd3d_rb_u8(r)) return NULL;
   struct vkd3d_shader_compile_arguments *ca =
      (struct vkd3d_shader_compile_arguments *)d_alloc(a, sizeof(*ca));
   if (!ca) { r->err = true; return NULL; }
   ca->target = (enum vkd3d_shader_target)vkd3d_rb_u32(r);
   ca->target_extension_count = vkd3d_rb_u32(r);
   if (ca->target_extension_count) {
      enum vkd3d_shader_target_extension *exts =
         (enum vkd3d_shader_target_extension *)d_alloc(a, ca->target_extension_count * sizeof(*exts));
      if (!exts) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < ca->target_extension_count && !r->err; i++)
         exts[i] = (enum vkd3d_shader_target_extension)vkd3d_rb_u32(r);
      ca->target_extensions = exts;
   }

   ca->parameter_count = vkd3d_rb_u32(r);
   if (ca->parameter_count) {
      struct vkd3d_shader_parameter *ps =
         (struct vkd3d_shader_parameter *)d_alloc(a, ca->parameter_count * sizeof(*ps));
      if (!ps) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < ca->parameter_count && !r->err; i++) {
         ps[i].name = (enum vkd3d_shader_parameter_name)vkd3d_rb_u32(r);
         ps[i].type = (enum vkd3d_shader_parameter_type)vkd3d_rb_u32(r);
         ps[i].data_type = (enum vkd3d_shader_parameter_data_type)vkd3d_rb_u32(r);
         uint32_t v = vkd3d_rb_u32(r);
         if (ps[i].type == VKD3D_SHADER_PARAMETER_TYPE_SPECIALIZATION_CONSTANT)
            ps[i].specialization_constant.id = v;
         else
            ps[i].immediate_constant.u32 = v;
      }
      ca->parameters = ps;
   }

   ca->dual_source_blending = vkd3d_rb_u8(r) != 0;
   ca->output_swizzle_count = vkd3d_rb_u32(r);
   if (ca->output_swizzle_count) {
      unsigned int *sw = (unsigned int *)d_alloc(a, ca->output_swizzle_count * sizeof(*sw));
      if (!sw) { r->err = true; return NULL; }
      for (unsigned int i = 0; i < ca->output_swizzle_count && !r->err; i++)
         sw[i] = vkd3d_rb_u32(r);
      ca->output_swizzles = sw;
   }

   ca->min_subgroup_size = vkd3d_rb_u32(r);
   ca->max_subgroup_size = vkd3d_rb_u32(r);
   ca->promote_wave_size_heuristics = vkd3d_rb_u8(r) != 0;

   if (vkd3d_rb_u8(r)) {
      struct vkd3d_shader_quirk_info *qi =
         (struct vkd3d_shader_quirk_info *)d_alloc(a, sizeof(*qi));
      if (!qi) { r->err = true; return NULL; }
      qi->default_quirks = vkd3d_rb_u64(r);
      qi->global_quirks = vkd3d_rb_u64(r);
      qi->num_entry_points = vkd3d_rb_u32(r);
      if (qi->num_entry_points) {
         struct vkd3d_shader_quirk_hash *ep =
            (struct vkd3d_shader_quirk_hash *)d_alloc(a, qi->num_entry_points * sizeof(*ep));
         if (!ep) { r->err = true; return NULL; }
         for (unsigned int i = 0; i < qi->num_entry_points && !r->err; i++) {
            ep[i].entry = d_dup_cstr(a, r);
            ep[i].shader_hash = vkd3d_rb_u64(r);
            ep[i].quirks = vkd3d_rb_u64(r);
         }
         qi->entry_points = ep;
      }
      ca->quirks = qi;
   }

   ca->driver_id = (VkDriverId)vkd3d_rb_u32(r);
   ca->driver_version = vkd3d_rb_u32(r);
   ca->nv_shader_extn_uav_slot = vkd3d_rb_u32(r);
   ca->nv_shader_extn_uav_space = vkd3d_rb_u32(r);
   ca->last_pre_rasterization = vkd3d_rb_u8(r) != 0;
   ca->multiview.enable = vkd3d_rb_u8(r) != 0;
   return ca;
}

static int compile_common(bool is_export, const uint8_t *req, uint32_t req_len,
                          uint8_t **out_resp, uint32_t *out_len) {
   if (!req || req_len < 16 || !out_resp || !out_len) return -EINVAL;
   *out_resp = NULL;
   *out_len = 0;

   struct vkd3d_rbuf r;
   vkd3d_rb_init(&r, req, req_len);
   uint32_t magic = vkd3d_rb_u32(&r);
   uint32_t ver = vkd3d_rb_u32(&r);
   if (r.err || magic != VKD3D_ARM64_PROTO_MAGIC || ver != VKD3D_ARM64_PROTO_VER)
      return -EPROTO;

   uint8_t is_dxil = vkd3d_rb_u8(&r);
   uint8_t want_debug = vkd3d_rb_u8(&r);
   uint64_t meta_hash_in = vkd3d_rb_u64(&r);
   uint32_t dxbc_len = vkd3d_rb_u32(&r);
   if (r.err || dxbc_len > r.len - r.pos) return -EPROTO;
   const uint8_t *dxbc_ptr = r.data + r.pos;
   r.pos += dxbc_len;

   struct d_arena arena = { NULL };
   const char *export_name = NULL;
   const char *demangled_name = NULL;
   if (is_export) {
      export_name = d_dup_cstr(&arena, &r);
      demangled_name = d_dup_cstr(&arena, &r);
   }

   struct vkd3d_shader_stage_io_map *out_map = NULL;
   struct vkd3d_shader_interface_info *ii = rb_interface_info(&arena, &r, &out_map);
   struct vkd3d_shader_interface_local_info *li = is_export ? rb_local_info(&arena, &r, ii) : NULL;
   struct vkd3d_shader_compile_arguments *ca = rb_compile_args(&arena, &r);
   if (r.err) {
      if (ii && ii->stage_input_map)
         vkd3d_shader_stage_io_map_free((struct vkd3d_shader_stage_io_map *)ii->stage_input_map);
      if (out_map) vkd3d_shader_stage_io_map_free(out_map);
      d_arena_fini(&arena);
      return -EPROTO;
   }

   struct vkd3d_shader_code in_code = { 0 };
   in_code.code = dxbc_ptr;
   in_code.size = dxbc_len;
   struct vkd3d_shader_code spirv = { 0 };
   spirv.meta.hash = meta_hash_in;
   struct vkd3d_shader_code_debug dbg = { 0 };

   int vret;
   if (is_export) {
      vret = vkd3d_shader_compile_dxil_export(&in_code, export_name, demangled_name,
                                              &spirv, want_debug ? &dbg : NULL, ii, li, ca);
   } else {
      vret = vkd3d_shader_compile_dxil(&in_code, &spirv, want_debug ? &dbg : NULL,
                                       ii, ca, is_dxil != 0);
   }

   struct vkd3d_wbuf w;
   vkd3d_wb_init(&w, spirv.size + 256);
   vkd3d_wb_u32(&w, VKD3D_ARM64_PROTO_MAGIC);
   vkd3d_wb_i32(&w, vret);
   vkd3d_wb_u32(&w, (uint32_t)spirv.size);
   vkd3d_wb_bytes(&w, &spirv.meta, sizeof(spirv.meta));
   vkd3d_wb_cstr(&w, want_debug ? dbg.debug_entry_point_name : NULL);
   if (spirv.code && spirv.size)
      vkd3d_wb_bytes(&w, spirv.code, spirv.size);
   vkd3d_wb_stage_io_map(&w, out_map);

   vkd3d_shader_free_shader_code(&spirv);
   if (want_debug) vkd3d_shader_free_shader_code_debug(&dbg);
   if (ii && ii->stage_input_map)
      vkd3d_shader_stage_io_map_free((struct vkd3d_shader_stage_io_map *)ii->stage_input_map);
   if (out_map) vkd3d_shader_stage_io_map_free(out_map);
   d_arena_fini(&arena);

   if (w.oom) { vkd3d_wb_fini(&w); return -ENOMEM; }
   *out_resp = w.data;
   *out_len = (uint32_t)w.len;
   return 0;
}

__attribute__((visibility("default")))
int vkd3d_arm64_host_compile_dxil(const uint8_t *req, uint32_t req_len,
                                  uint8_t **out_resp, uint32_t *out_len) {
   return compile_common(false, req, req_len, out_resp, out_len);
}

__attribute__((visibility("default")))
int vkd3d_arm64_host_compile_dxil_export(const uint8_t *req, uint32_t req_len,
                                         uint8_t **out_resp, uint32_t *out_len) {
   return compile_common(true, req, req_len, out_resp, out_len);
}
