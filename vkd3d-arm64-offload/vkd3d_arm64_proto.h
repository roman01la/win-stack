/*
 * vkd3d_arm64_proto.h
 *
 * Shared wire protocol and lossless serializer for offloading
 * vkd3d_shader_compile_dxil / vkd3d_shader_compile_dxil_export
 * from Wine x86_64 VKD3D-Proton 3.2 to native arm64 nvk-vkd.
 */
#ifndef VKD3D_ARM64_PROTO_H
#define VKD3D_ARM64_PROTO_H 1

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define VKD3D_ARM64_PROTO_MAGIC 0x4E565350U /* "NVSP" */
#define VKD3D_ARM64_PROTO_VER   1U

/* Must match vk-arm64-thunk/vk_thunk_proto.h */
#define VKD3D_ARM64_OP_COMPILE_DXIL        50U
#define VKD3D_ARM64_OP_COMPILE_DXIL_EXPORT 51U

/* Wine Unix-callout opcodes for vkd3d_arm64_bridge.dll/.so */
enum vkd3d_arm64_unix_op {
   VKD3D_ARM64_UOP_CALL = 0,
   VKD3D_ARM64_UOP_FREE = 1,
   VKD3D_ARM64_UOP_COUNT
};

struct vkd3d_arm64_unix_call_args {
   uint32_t op;          /* VKD3D_ARM64_OP_COMPILE_DXIL* */
   uint32_t req_len;
   uint64_t req_ptr;
   uint64_t resp_ptr;    /* out: Unix-heap pointer, free via UOP_FREE */
   uint32_t resp_len;    /* out */
   int32_t  status;      /* out: 0 = OK, else negative errno */
};

struct vkd3d_arm64_unix_free_args {
   uint64_t resp_ptr;
};

/* Growable binary writer */
struct vkd3d_wbuf {
   uint8_t *data;
   size_t   len;
   size_t   cap;
   bool     oom;
};

static inline void vkd3d_wb_init(struct vkd3d_wbuf *w, size_t initial_cap) {
   w->len = 0;
   w->oom = false;
   w->cap = initial_cap ? initial_cap : 4096;
   w->data = (uint8_t *)malloc(w->cap);
   if (!w->data) { w->cap = 0; w->oom = true; }
}

static inline void vkd3d_wb_fini(struct vkd3d_wbuf *w) {
   free(w->data);
   w->data = NULL;
   w->len = w->cap = 0;
}

static inline bool vkd3d_wb_reserve(struct vkd3d_wbuf *w, size_t add) {
   if (w->oom) return false;
   if (w->len + add <= w->cap) return true;
   size_t nc = w->cap ? w->cap * 2 : 4096;
   while (nc < w->len + add) nc *= 2;
   uint8_t *p = (uint8_t *)realloc(w->data, nc);
   if (!p) { w->oom = true; return false; }
   w->data = p;
   w->cap = nc;
   return true;
}

static inline void vkd3d_wb_bytes(struct vkd3d_wbuf *w, const void *src, size_t n) {
   if (n == 0) return;
   if (!vkd3d_wb_reserve(w, n)) return;
   memcpy(w->data + w->len, src, n);
   w->len += n;
}

static inline void vkd3d_wb_u8(struct vkd3d_wbuf *w, uint8_t v)   { vkd3d_wb_bytes(w, &v, 1); }
static inline void vkd3d_wb_u32(struct vkd3d_wbuf *w, uint32_t v) { vkd3d_wb_bytes(w, &v, 4); }
static inline void vkd3d_wb_i32(struct vkd3d_wbuf *w, int32_t v)  { vkd3d_wb_bytes(w, &v, 4); }
static inline void vkd3d_wb_u64(struct vkd3d_wbuf *w, uint64_t v) { vkd3d_wb_bytes(w, &v, 8); }

static inline void vkd3d_wb_cstr(struct vkd3d_wbuf *w, const char *s) {
   if (!s) { vkd3d_wb_u32(w, UINT32_MAX); return; }
   uint32_t n = (uint32_t)strlen(s);
   vkd3d_wb_u32(w, n);
   if (n) vkd3d_wb_bytes(w, s, n);
}

/* Bounds-checked binary reader */
struct vkd3d_rbuf {
   const uint8_t *data;
   size_t         len;
   size_t         pos;
   bool           err;
};

static inline void vkd3d_rb_init(struct vkd3d_rbuf *r, const uint8_t *d, size_t len) {
   r->data = d; r->len = len; r->pos = 0; r->err = false;
}

static inline bool vkd3d_rb_bytes(struct vkd3d_rbuf *r, void *dst, size_t n) {
   if (r->err || n > r->len - r->pos) { r->err = true; return false; }
   if (n && dst) memcpy(dst, r->data + r->pos, n);
   r->pos += n;
   return true;
}

static inline uint8_t vkd3d_rb_u8(struct vkd3d_rbuf *r) {
   uint8_t v = 0; vkd3d_rb_bytes(r, &v, 1); return v;
}
static inline uint32_t vkd3d_rb_u32(struct vkd3d_rbuf *r) {
   uint32_t v = 0; vkd3d_rb_bytes(r, &v, 4); return v;
}
static inline int32_t vkd3d_rb_i32(struct vkd3d_rbuf *r) {
   int32_t v = 0; vkd3d_rb_bytes(r, &v, 4); return v;
}
static inline uint64_t vkd3d_rb_u64(struct vkd3d_rbuf *r) {
   uint64_t v = 0; vkd3d_rb_bytes(r, &v, 8); return v;
}

static inline char *vkd3d_rb_cstr(struct vkd3d_rbuf *r) {
   uint32_t n = vkd3d_rb_u32(r);
   if (r->err || n == UINT32_MAX) return NULL;
   if (n > r->len - r->pos) { r->err = true; return NULL; }
   char *s = (char *)malloc((size_t)n + 1);
   if (!s) { r->err = true; return NULL; }
   if (n) memcpy(s, r->data + r->pos, n);
   s[n] = '\0';
   r->pos += n;
   return s;
}

/* Wire serialization helpers available when vkd3d_shader.h is included */
#ifdef __VKD3D_SHADER_H

static inline void vkd3d_wb_res_binding(struct vkd3d_wbuf *w, const struct vkd3d_shader_resource_binding *b) {
   vkd3d_wb_u32(w, (uint32_t)b->type);
   vkd3d_wb_u32(w, b->register_space);
   vkd3d_wb_u32(w, b->register_index);
   vkd3d_wb_u32(w, b->register_count);
   vkd3d_wb_u32(w, b->descriptor_table);
   vkd3d_wb_u32(w, b->descriptor_offset);
   vkd3d_wb_u32(w, (uint32_t)b->shader_visibility);
   vkd3d_wb_u32(w, b->flags);
   vkd3d_wb_u32(w, b->binding.set);
   vkd3d_wb_u32(w, b->binding.binding);
}

static inline void vkd3d_rb_res_binding(struct vkd3d_rbuf *r, struct vkd3d_shader_resource_binding *b) {
   b->type = (enum vkd3d_shader_descriptor_type)vkd3d_rb_u32(r);
   b->register_space = vkd3d_rb_u32(r);
   b->register_index = vkd3d_rb_u32(r);
   b->register_count = vkd3d_rb_u32(r);
   b->descriptor_table = vkd3d_rb_u32(r);
   b->descriptor_offset = vkd3d_rb_u32(r);
   b->shader_visibility = (enum vkd3d_shader_visibility)vkd3d_rb_u32(r);
   b->flags = vkd3d_rb_u32(r);
   b->binding.set = vkd3d_rb_u32(r);
   b->binding.binding = vkd3d_rb_u32(r);
}

static inline void vkd3d_wb_stage_io_map(struct vkd3d_wbuf *w, const struct vkd3d_shader_stage_io_map *m) {
   if (!m) { vkd3d_wb_u8(w, 0); return; }
   vkd3d_wb_u8(w, 1);
   vkd3d_wb_u32(w, (uint32_t)m->entry_count);
   for (size_t i = 0; i < m->entry_count; i++) {
      vkd3d_wb_cstr(w, m->entries[i].semantic_name);
      vkd3d_wb_u32(w, m->entries[i].semantic_index);
      vkd3d_wb_u32(w, m->entries[i].vk_location);
      vkd3d_wb_u32(w, m->entries[i].vk_component);
      vkd3d_wb_u32(w, m->entries[i].vk_flags);
   }
}

static inline void vkd3d_wb_interface_info(struct vkd3d_wbuf *w, const struct vkd3d_shader_interface_info *ii) {
   if (!ii) { vkd3d_wb_u8(w, 0); return; }
   vkd3d_wb_u8(w, 1);
   vkd3d_wb_u32(w, ii->flags);
   vkd3d_wb_u32(w, ii->min_ssbo_alignment);
   vkd3d_wb_u32(w, ii->patch_location_offset);
   vkd3d_wb_u32(w, ii->descriptor_tables.offset);
   vkd3d_wb_u32(w, ii->descriptor_tables.count);

   vkd3d_wb_u32(w, ii->binding_count);
   for (unsigned int i = 0; i < ii->binding_count; i++)
      vkd3d_wb_res_binding(w, &ii->bindings[i]);

   vkd3d_wb_u32(w, ii->push_constant_buffer_count);
   for (unsigned int i = 0; i < ii->push_constant_buffer_count; i++) {
      const struct vkd3d_shader_push_constant_buffer *pc = &ii->push_constant_buffers[i];
      vkd3d_wb_u32(w, pc->register_space);
      vkd3d_wb_u32(w, pc->register_index);
      vkd3d_wb_u32(w, (uint32_t)pc->shader_visibility);
      vkd3d_wb_u32(w, pc->offset);
      vkd3d_wb_u32(w, pc->size);
   }

   if (ii->push_constant_ubo_binding) {
      vkd3d_wb_u8(w, 1);
      vkd3d_wb_u32(w, ii->push_constant_ubo_binding->set);
      vkd3d_wb_u32(w, ii->push_constant_ubo_binding->binding);
   } else vkd3d_wb_u8(w, 0);

   if (ii->offset_buffer_binding) {
      vkd3d_wb_u8(w, 1);
      vkd3d_wb_u32(w, ii->offset_buffer_binding->set);
      vkd3d_wb_u32(w, ii->offset_buffer_binding->binding);
   } else vkd3d_wb_u8(w, 0);

   vkd3d_wb_stage_io_map(w, ii->stage_input_map);
   vkd3d_wb_stage_io_map(w, ii->stage_output_map);

   vkd3d_wb_u32(w, (uint32_t)ii->stage);

   if (ii->xfb_info) {
      vkd3d_wb_u8(w, 1);
      vkd3d_wb_u32(w, ii->xfb_info->element_count);
      for (unsigned int i = 0; i < ii->xfb_info->element_count; i++) {
         const struct vkd3d_shader_transform_feedback_element *e = &ii->xfb_info->elements[i];
         vkd3d_wb_u32(w, e->stream_index);
         vkd3d_wb_cstr(w, e->semantic_name);
         vkd3d_wb_u32(w, e->semantic_index);
         vkd3d_wb_u8(w, e->component_index);
         vkd3d_wb_u8(w, e->component_count);
         vkd3d_wb_u8(w, e->output_slot);
      }
      vkd3d_wb_u32(w, ii->xfb_info->buffer_stride_count);
      for (unsigned int i = 0; i < ii->xfb_info->buffer_stride_count; i++)
         vkd3d_wb_u32(w, ii->xfb_info->buffer_strides[i]);
   } else vkd3d_wb_u8(w, 0);

   vkd3d_wb_u32(w, ii->descriptor_size_cbv_srv_uav);
   vkd3d_wb_u32(w, ii->raw_uav_counter_offset);
   vkd3d_wb_u32(w, ii->descriptor_size_sampler);

   vkd3d_wb_u32(w, ii->root_parameter_mapping_count);
   for (unsigned int i = 0; i < ii->root_parameter_mapping_count; i++) {
      const struct vkd3d_shader_root_parameter_mapping *m = &ii->root_parameter_mappings[i];
      vkd3d_wb_u32(w, m->root_parameter);
      vkd3d_wb_u32(w, m->offset);
      vkd3d_wb_u32(w, m->vk_set);
      vkd3d_wb_u32(w, m->vk_binding);
      vkd3d_wb_u8(w, m->descriptor ? 1 : 0);
   }

   if (ii->root_signature_blob && ii->root_signature_blob_size) {
      vkd3d_wb_u32(w, (uint32_t)ii->root_signature_blob_size);
      vkd3d_wb_bytes(w, ii->root_signature_blob, ii->root_signature_blob_size);
   } else {
      vkd3d_wb_u32(w, 0);
   }
}

static inline void vkd3d_wb_binding_ref(struct vkd3d_wbuf *w,
                                        const struct vkd3d_shader_resource_binding *ptr,
                                        const struct vkd3d_shader_interface_local_info *li,
                                        const struct vkd3d_shader_interface_info *gi) {
   if (!ptr) { vkd3d_wb_u8(w, 0); return; }
   if (li && li->bindings && ptr >= li->bindings && ptr < li->bindings + li->binding_count) {
      vkd3d_wb_u8(w, 1);
      vkd3d_wb_u32(w, (uint32_t)(ptr - li->bindings));
      return;
   }
   if (gi && gi->bindings && ptr >= gi->bindings && ptr < gi->bindings + gi->binding_count) {
      vkd3d_wb_u8(w, 2);
      vkd3d_wb_u32(w, (uint32_t)(ptr - gi->bindings));
      return;
   }
   vkd3d_wb_u8(w, 3);
   vkd3d_wb_res_binding(w, ptr);
}

static inline void vkd3d_wb_local_info(struct vkd3d_wbuf *w,
                                       const struct vkd3d_shader_interface_local_info *li,
                                       const struct vkd3d_shader_interface_info *gi) {
   if (!li) { vkd3d_wb_u8(w, 0); return; }
   vkd3d_wb_u8(w, 1);
   vkd3d_wb_u32(w, li->binding_count);
   for (unsigned int i = 0; i < li->binding_count; i++)
      vkd3d_wb_res_binding(w, &li->bindings[i]);

   vkd3d_wb_u32(w, li->shader_record_buffer_count);
   for (unsigned int i = 0; i < li->shader_record_buffer_count; i++) {
      const struct vkd3d_shader_push_constant_buffer *pc = &li->shader_record_constant_buffers[i];
      vkd3d_wb_u32(w, pc->register_space);
      vkd3d_wb_u32(w, pc->register_index);
      vkd3d_wb_u32(w, (uint32_t)pc->shader_visibility);
      vkd3d_wb_u32(w, pc->offset);
      vkd3d_wb_u32(w, pc->size);
   }

   vkd3d_wb_u32(w, li->local_root_parameter_count);
   for (unsigned int i = 0; i < li->local_root_parameter_count; i++) {
      const struct vkd3d_shader_root_parameter *p = &li->local_root_parameters[i];
      vkd3d_wb_u32(w, (uint32_t)p->parameter_type);
      if (p->parameter_type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
         vkd3d_wb_u32(w, p->constant.constant_index);
         vkd3d_wb_u32(w, p->constant.constant_count);
      } else if (p->parameter_type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
         vkd3d_wb_u32(w, p->descriptor_table.table_index);
         vkd3d_wb_u32(w, p->descriptor_table.binding_count);
         vkd3d_wb_binding_ref(w, p->descriptor_table.first_binding, li, gi);
      } else {
         vkd3d_wb_u32(w, p->descriptor.raw_va_root_descriptor_index);
         vkd3d_wb_binding_ref(w, p->descriptor.binding, li, gi);
      }
   }
}

static inline void vkd3d_wb_compile_args(struct vkd3d_wbuf *w, const struct vkd3d_shader_compile_arguments *a) {
   if (!a) { vkd3d_wb_u8(w, 0); return; }
   vkd3d_wb_u8(w, 1);
   vkd3d_wb_u32(w, (uint32_t)a->target);
   vkd3d_wb_u32(w, a->target_extension_count);
   for (unsigned int i = 0; i < a->target_extension_count; i++)
      vkd3d_wb_u32(w, (uint32_t)a->target_extensions[i]);

   vkd3d_wb_u32(w, a->parameter_count);
   for (unsigned int i = 0; i < a->parameter_count; i++) {
      const struct vkd3d_shader_parameter *p = &a->parameters[i];
      vkd3d_wb_u32(w, (uint32_t)p->name);
      vkd3d_wb_u32(w, (uint32_t)p->type);
      vkd3d_wb_u32(w, (uint32_t)p->data_type);
      vkd3d_wb_u32(w, p->type == VKD3D_SHADER_PARAMETER_TYPE_SPECIALIZATION_CONSTANT
                      ? p->specialization_constant.id : p->immediate_constant.u32);
   }

   vkd3d_wb_u8(w, a->dual_source_blending ? 1 : 0);
   vkd3d_wb_u32(w, a->output_swizzle_count);
   for (unsigned int i = 0; i < a->output_swizzle_count; i++)
      vkd3d_wb_u32(w, a->output_swizzles[i]);

   vkd3d_wb_u32(w, a->min_subgroup_size);
   vkd3d_wb_u32(w, a->max_subgroup_size);
   vkd3d_wb_u8(w, a->promote_wave_size_heuristics ? 1 : 0);

   if (a->quirks) {
      vkd3d_wb_u8(w, 1);
      vkd3d_wb_u64(w, a->quirks->default_quirks);
      vkd3d_wb_u64(w, a->quirks->global_quirks);
      vkd3d_wb_u32(w, a->quirks->num_entry_points);
      for (unsigned int i = 0; i < a->quirks->num_entry_points; i++) {
         vkd3d_wb_cstr(w, a->quirks->entry_points[i].entry);
         vkd3d_wb_u64(w, a->quirks->entry_points[i].shader_hash);
         vkd3d_wb_u64(w, a->quirks->entry_points[i].quirks);
      }
   } else vkd3d_wb_u8(w, 0);

   vkd3d_wb_u32(w, (uint32_t)a->driver_id);
   vkd3d_wb_u32(w, a->driver_version);
   vkd3d_wb_u32(w, a->nv_shader_extn_uav_slot);
   vkd3d_wb_u32(w, a->nv_shader_extn_uav_space);
   vkd3d_wb_u8(w, a->last_pre_rasterization ? 1 : 0);
   vkd3d_wb_u8(w, a->multiview.enable ? 1 : 0);
}

#endif /* __VKD3D_SHADER_H */
#endif /* VKD3D_ARM64_PROTO_H */
