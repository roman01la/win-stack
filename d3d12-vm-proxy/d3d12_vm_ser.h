/*
 * d3d12_vm_ser.h — Shared binary serializers/deserializers for complex nested
 * D3D12.14 structures used by both Wine PE (d3d12core_pe.c) and Linux ARM64
 * guest (d3d12_vkd.c). Both sides include vkd3d_d3d12.h (identical struct
 * layouts, WCHAR == uint16_t).
 */
#ifndef D3D12_VM_SER_H
#define D3D12_VM_SER_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

/* ---- Growable write buffer ---- */
struct d3d12_wbuf {
   uint8_t *data;
   size_t   len;
   size_t   cap;
   bool     oom;
};

static inline void wbuf_init(struct d3d12_wbuf *b, size_t init_cap) {
   b->data = init_cap ? (uint8_t *)malloc(init_cap) : NULL;
   b->len = 0;
   b->cap = b->data ? init_cap : 0;
   b->oom = (init_cap && !b->data);
}

static inline void wbuf_free(struct d3d12_wbuf *b) {
   free(b->data);
   b->data = NULL; b->len = b->cap = 0;
}

static inline bool wbuf_reserve(struct d3d12_wbuf *b, size_t add) {
   if (b->oom) return false;
   if (b->len + add <= b->cap) return true;
   size_t ncap = b->cap ? b->cap * 2U : 4096U;
   while (ncap < b->len + add) ncap *= 2U;
   uint8_t *nd = (uint8_t *)realloc(b->data, ncap);
   if (!nd) { b->oom = true; return false; }
   b->data = nd; b->cap = ncap;
   return true;
}

static inline void wbuf_bytes(struct d3d12_wbuf *b, const void *p, size_t n) {
   if (!n || !wbuf_reserve(b, n)) return;
   memcpy(b->data + b->len, p, n);
   b->len += n;
}

static inline void wbuf_u32(struct d3d12_wbuf *b, uint32_t v) { wbuf_bytes(b, &v, 4); }
static inline void wbuf_u64(struct d3d12_wbuf *b, uint64_t v) { wbuf_bytes(b, &v, 8); }

static inline void wbuf_str(struct d3d12_wbuf *b, const char *s) {
   if (!s) { wbuf_u32(b, UINT32_MAX); return; }
   uint32_t n = (uint32_t)strlen(s);
   wbuf_u32(b, n);
   if (n) wbuf_bytes(b, s, n);
}

static inline void wbuf_wstr(struct d3d12_wbuf *b, const WCHAR *s) {
   if (!s) { wbuf_u32(b, UINT32_MAX); return; }
   uint32_t n = 0;
   while (s[n]) n++;
   wbuf_u32(b, n);
   if (n) wbuf_bytes(b, s, (size_t)n * 2U);
}

static inline void wbuf_blob(struct d3d12_wbuf *b, const void *p, size_t sz) {
   if (!p || !sz) { wbuf_u64(b, 0); return; }
   wbuf_u64(b, (uint64_t)sz);
   wbuf_bytes(b, p, sz);
}

/* ---- Bounds-checked reader + chunked arena allocator ---- */
struct d3d12_rbuf {
   const uint8_t *data;
   size_t         len;
   size_t         pos;
   bool           err;
};

static inline void rbuf_init(struct d3d12_rbuf *r, const uint8_t *p, size_t n) {
   r->data = p; r->len = n; r->pos = 0; r->err = false;
}

static inline bool rbuf_bytes(struct d3d12_rbuf *r, void *out, size_t n) {
   if (r->err || r->pos + n > r->len) { r->err = true; return false; }
   if (n) { memcpy(out, r->data + r->pos, n); r->pos += n; }
   return true;
}

static inline const uint8_t *rbuf_ptr(struct d3d12_rbuf *r, size_t n) {
   if (r->err || r->pos + n > r->len) { r->err = true; return NULL; }
   const uint8_t *p = r->data + r->pos;
   r->pos += n;
   return p;
}

static inline uint32_t rbuf_u32(struct d3d12_rbuf *r) { uint32_t v = 0; rbuf_bytes(r, &v, 4); return v; }
static inline uint64_t rbuf_u64(struct d3d12_rbuf *r) { uint64_t v = 0; rbuf_bytes(r, &v, 8); return v; }

struct d3d12_arena_blk {
   struct d3d12_arena_blk *next;
   size_t cap, used;
   uint8_t data[];
};

struct d3d12_arena {
   struct d3d12_arena_blk *head;
};

static inline void arena_init(struct d3d12_arena *a) { a->head = NULL; }

static inline void arena_free(struct d3d12_arena *a) {
   struct d3d12_arena_blk *b = a->head;
   while (b) { struct d3d12_arena_blk *nx = b->next; free(b); b = nx; }
   a->head = NULL;
}

static inline void *arena_alloc(struct d3d12_arena *a, size_t sz) {
   size_t asz = (sz + 15U) & ~(size_t)15U;
   if (asz == 0) asz = 16;
   if (!a->head || a->head->used + asz > a->head->cap) {
      size_t cap = asz > 16384U ? asz : 16384U;
      struct d3d12_arena_blk *b = (struct d3d12_arena_blk *)malloc(sizeof(*b) + cap);
      if (!b) return NULL;
      b->next = a->head; b->cap = cap; b->used = 0;
      a->head = b;
   }
   void *p = a->head->data + a->head->used;
   a->head->used += asz;
   memset(p, 0, sz);
   return p;
}

static inline const char *rbuf_str(struct d3d12_rbuf *r, struct d3d12_arena *a) {
   uint32_t n = rbuf_u32(r);
   if (r->err || n == UINT32_MAX) return NULL;
   const uint8_t *p = rbuf_ptr(r, n);
   if (!p) return NULL;
   char *s = (char *)arena_alloc(a, (size_t)n + 1U);
   if (!s) { r->err = true; return NULL; }
   if (n) memcpy(s, p, n);
   s[n] = '\0';
   return s;
}

static inline const WCHAR *rbuf_wstr(struct d3d12_rbuf *r, struct d3d12_arena *a) {
   uint32_t n = rbuf_u32(r);
   if (r->err || n == UINT32_MAX) return NULL;
   const uint8_t *p = rbuf_ptr(r, (size_t)n * 2U);
   if (!p) return NULL;
   WCHAR *s = (WCHAR *)arena_alloc(a, ((size_t)n + 1U) * 2U);
   if (!s) { r->err = true; return NULL; }
   if (n) memcpy(s, p, (size_t)n * 2U);
   s[n] = 0;
   return s;
}

/* ============================================================================
 * 1. D3D12_VERSIONED_ROOT_SIGNATURE_DESC (v1.0, v1.1, v1.2)
 * ============================================================================ */
static inline void ser_pack_vrs(struct d3d12_wbuf *b, const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *d) {
   wbuf_u32(b, (uint32_t)d->Version);
   if (d->Version == D3D_ROOT_SIGNATURE_VERSION_1_0) {
      const D3D12_ROOT_SIGNATURE_DESC *s = &d->Desc_1_0;
      wbuf_u32(b, s->NumParameters); wbuf_u32(b, s->NumStaticSamplers); wbuf_u32(b, (uint32_t)s->Flags);
      for (UINT i = 0; i < s->NumParameters; i++) {
         const D3D12_ROOT_PARAMETER *p = &s->pParameters[i];
         wbuf_u32(b, (uint32_t)p->ParameterType); wbuf_u32(b, (uint32_t)p->ShaderVisibility);
         if (p->ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            wbuf_u32(b, p->DescriptorTable.NumDescriptorRanges);
            wbuf_bytes(b, p->DescriptorTable.pDescriptorRanges,
                       (size_t)p->DescriptorTable.NumDescriptorRanges * sizeof(D3D12_DESCRIPTOR_RANGE));
         } else if (p->ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            wbuf_bytes(b, &p->Constants, sizeof(p->Constants));
         } else {
            wbuf_bytes(b, &p->Descriptor, sizeof(p->Descriptor));
         }
      }
      if (s->NumStaticSamplers && s->pStaticSamplers)
         wbuf_bytes(b, s->pStaticSamplers, (size_t)s->NumStaticSamplers * sizeof(D3D12_STATIC_SAMPLER_DESC));
   } else if (d->Version == D3D_ROOT_SIGNATURE_VERSION_1_1) {
      const D3D12_ROOT_SIGNATURE_DESC1 *s = &d->Desc_1_1;
      wbuf_u32(b, s->NumParameters); wbuf_u32(b, s->NumStaticSamplers); wbuf_u32(b, (uint32_t)s->Flags);
      for (UINT i = 0; i < s->NumParameters; i++) {
         const D3D12_ROOT_PARAMETER1 *p = &s->pParameters[i];
         wbuf_u32(b, (uint32_t)p->ParameterType); wbuf_u32(b, (uint32_t)p->ShaderVisibility);
         if (p->ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            wbuf_u32(b, p->DescriptorTable.NumDescriptorRanges);
            wbuf_bytes(b, p->DescriptorTable.pDescriptorRanges,
                       (size_t)p->DescriptorTable.NumDescriptorRanges * sizeof(D3D12_DESCRIPTOR_RANGE1));
         } else if (p->ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            wbuf_bytes(b, &p->Constants, sizeof(p->Constants));
         } else {
            wbuf_bytes(b, &p->Descriptor, sizeof(p->Descriptor));
         }
      }
      if (s->NumStaticSamplers && s->pStaticSamplers)
         wbuf_bytes(b, s->pStaticSamplers, (size_t)s->NumStaticSamplers * sizeof(D3D12_STATIC_SAMPLER_DESC));
   } else { /* 1_2 */
      const D3D12_ROOT_SIGNATURE_DESC2 *s = &d->Desc_1_2;
      wbuf_u32(b, s->NumParameters); wbuf_u32(b, s->NumStaticSamplers); wbuf_u32(b, (uint32_t)s->Flags);
      for (UINT i = 0; i < s->NumParameters; i++) {
         const D3D12_ROOT_PARAMETER1 *p = &s->pParameters[i];
         wbuf_u32(b, (uint32_t)p->ParameterType); wbuf_u32(b, (uint32_t)p->ShaderVisibility);
         if (p->ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            wbuf_u32(b, p->DescriptorTable.NumDescriptorRanges);
            wbuf_bytes(b, p->DescriptorTable.pDescriptorRanges,
                       (size_t)p->DescriptorTable.NumDescriptorRanges * sizeof(D3D12_DESCRIPTOR_RANGE1));
         } else if (p->ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            wbuf_bytes(b, &p->Constants, sizeof(p->Constants));
         } else {
            wbuf_bytes(b, &p->Descriptor, sizeof(p->Descriptor));
         }
      }
      if (s->NumStaticSamplers && s->pStaticSamplers)
         wbuf_bytes(b, s->pStaticSamplers, (size_t)s->NumStaticSamplers * sizeof(D3D12_STATIC_SAMPLER_DESC1));
   }
}

static inline bool ser_unpack_vrs(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                  D3D12_VERSIONED_ROOT_SIGNATURE_DESC *out)
{
   memset(out, 0, sizeof(*out));
   out->Version = (D3D_ROOT_SIGNATURE_VERSION)rbuf_u32(r);
   uint32_t np = rbuf_u32(r), ns = rbuf_u32(r), fl = rbuf_u32(r);
   if (r->err) return false;
   if (out->Version == D3D_ROOT_SIGNATURE_VERSION_1_0) {
      D3D12_ROOT_PARAMETER *ps = np ? (D3D12_ROOT_PARAMETER *)arena_alloc(a, (size_t)np * sizeof(*ps)) : NULL;
      for (uint32_t i = 0; i < np; i++) {
         ps[i].ParameterType = (D3D12_ROOT_PARAMETER_TYPE)rbuf_u32(r);
         ps[i].ShaderVisibility = (D3D12_SHADER_VISIBILITY)rbuf_u32(r);
         if (ps[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            uint32_t nr = rbuf_u32(r);
            ps[i].DescriptorTable.NumDescriptorRanges = nr;
            if (nr) {
               D3D12_DESCRIPTOR_RANGE *rg = (D3D12_DESCRIPTOR_RANGE *)arena_alloc(a, (size_t)nr * sizeof(*rg));
               rbuf_bytes(r, rg, (size_t)nr * sizeof(*rg));
               ps[i].DescriptorTable.pDescriptorRanges = rg;
            }
         } else if (ps[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            rbuf_bytes(r, &ps[i].Constants, sizeof(ps[i].Constants));
         } else {
            rbuf_bytes(r, &ps[i].Descriptor, sizeof(ps[i].Descriptor));
         }
      }
      D3D12_STATIC_SAMPLER_DESC *ss = ns ? (D3D12_STATIC_SAMPLER_DESC *)arena_alloc(a, (size_t)ns * sizeof(*ss)) : NULL;
      if (ns) rbuf_bytes(r, ss, (size_t)ns * sizeof(*ss));
      out->Desc_1_0.NumParameters = np; out->Desc_1_0.pParameters = ps;
      out->Desc_1_0.NumStaticSamplers = ns; out->Desc_1_0.pStaticSamplers = ss;
      out->Desc_1_0.Flags = (D3D12_ROOT_SIGNATURE_FLAGS)fl;
   } else {
      D3D12_ROOT_PARAMETER1 *ps = np ? (D3D12_ROOT_PARAMETER1 *)arena_alloc(a, (size_t)np * sizeof(*ps)) : NULL;
      for (uint32_t i = 0; i < np; i++) {
         ps[i].ParameterType = (D3D12_ROOT_PARAMETER_TYPE)rbuf_u32(r);
         ps[i].ShaderVisibility = (D3D12_SHADER_VISIBILITY)rbuf_u32(r);
         if (ps[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            uint32_t nr = rbuf_u32(r);
            ps[i].DescriptorTable.NumDescriptorRanges = nr;
            if (nr) {
               D3D12_DESCRIPTOR_RANGE1 *rg = (D3D12_DESCRIPTOR_RANGE1 *)arena_alloc(a, (size_t)nr * sizeof(*rg));
               rbuf_bytes(r, rg, (size_t)nr * sizeof(*rg));
               ps[i].DescriptorTable.pDescriptorRanges = rg;
            }
         } else if (ps[i].ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            rbuf_bytes(r, &ps[i].Constants, sizeof(ps[i].Constants));
         } else {
            rbuf_bytes(r, &ps[i].Descriptor, sizeof(ps[i].Descriptor));
         }
      }
      if (out->Version == D3D_ROOT_SIGNATURE_VERSION_1_1) {
         D3D12_STATIC_SAMPLER_DESC *ss = ns ? (D3D12_STATIC_SAMPLER_DESC *)arena_alloc(a, (size_t)ns * sizeof(*ss)) : NULL;
         if (ns) rbuf_bytes(r, ss, (size_t)ns * sizeof(*ss));
         out->Desc_1_1.NumParameters = np; out->Desc_1_1.pParameters = ps;
         out->Desc_1_1.NumStaticSamplers = ns; out->Desc_1_1.pStaticSamplers = ss;
         out->Desc_1_1.Flags = (D3D12_ROOT_SIGNATURE_FLAGS)fl;
      } else {
         D3D12_STATIC_SAMPLER_DESC1 *ss = ns ? (D3D12_STATIC_SAMPLER_DESC1 *)arena_alloc(a, (size_t)ns * sizeof(*ss)) : NULL;
         if (ns) rbuf_bytes(r, ss, (size_t)ns * sizeof(*ss));
         out->Desc_1_2.NumParameters = np; out->Desc_1_2.pParameters = ps;
         out->Desc_1_2.NumStaticSamplers = ns; out->Desc_1_2.pStaticSamplers = ss;
         out->Desc_1_2.Flags = (D3D12_ROOT_SIGNATURE_FLAGS)fl;
      }
   }
   return !r->err;
}

/* ============================================================================
 * 2. D3D12_PIPELINE_STATE_STREAM_DESC (UE5.5.4 primary PSO creation!)
 *    Callback resolves local ID3D12RootSignature* -> remote uint64 handle.
 * ============================================================================ */
typedef uint64_t (*ser_rs_handle_fn)(ID3D12RootSignature *rs);

static inline size_t pso_subobj_align8(size_t x) { return (x + 7U) & ~(size_t)7U; }

static inline bool ser_pack_pso_stream(struct d3d12_wbuf *b,
                                       const D3D12_PIPELINE_STATE_STREAM_DESC *desc,
                                       ser_rs_handle_fn get_rs)
{
   const uint8_t *p = (const uint8_t *)desc->pPipelineStateSubobjectStream;
   size_t end = desc->SizeInBytes;
   size_t off = 0;
   /* Reserve count slot */
   size_t cnt_pos = b->len;
   wbuf_u32(b, 0);
   uint32_t count = 0;

   while (off + 4U <= end) {
      D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t;
      memcpy(&t, p + off, 4);
      off += 4;
      size_t al = 4, psz = 0;
      switch (t) {
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: al = 8; psz = sizeof(ID3D12RootSignature *); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS:             al = 8; psz = sizeof(D3D12_SHADER_BYTECODE); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT:  al = 8; psz = sizeof(D3D12_STREAM_OUTPUT_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND:          al = 4; psz = sizeof(D3D12_BLEND_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK:    al = 4; psz = sizeof(UINT); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER:     al = 4; psz = sizeof(D3D12_RASTERIZER_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1:    al = 4; psz = sizeof(D3D12_RASTERIZER_DESC1); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2:    al = 4; psz = sizeof(D3D12_RASTERIZER_DESC2); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL:  al = 4; psz = sizeof(D3D12_DEPTH_STENCIL_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: al = 4; psz = sizeof(D3D12_DEPTH_STENCIL_DESC1); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2: al = 4; psz = sizeof(D3D12_DEPTH_STENCIL_DESC2); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT:   al = 8; psz = sizeof(D3D12_INPUT_LAYOUT_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE: al = 4; psz = sizeof(D3D12_INDEX_BUFFER_STRIP_CUT_VALUE); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY: al = 4; psz = sizeof(D3D12_PRIMITIVE_TOPOLOGY_TYPE); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS: al = 4; psz = sizeof(D3D12_RT_FORMAT_ARRAY); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT: al = 4; psz = sizeof(DXGI_FORMAT); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC:    al = 4; psz = sizeof(DXGI_SAMPLE_DESC); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK:      al = 4; psz = sizeof(UINT); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO:     al = 8; psz = sizeof(D3D12_CACHED_PIPELINE_STATE); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS:          al = 4; psz = sizeof(D3D12_PIPELINE_STATE_FLAGS); break;
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: al = 8; psz = sizeof(D3D12_VIEW_INSTANCING_DESC); break;
      default: return false;
      }
      off = (off + al - 1U) & ~(al - 1U);
      if (off + psz > end) return false;
      const uint8_t *val = p + off;
      off = pso_subobj_align8(off + psz);

      wbuf_u32(b, (uint32_t)t);
      count++;
      switch (t) {
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: {
         ID3D12RootSignature *rs = NULL;
         memcpy(&rs, val, sizeof(rs));
         wbuf_u64(b, (rs && get_rs) ? get_rs(rs) : 0ULL);
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: {
         D3D12_SHADER_BYTECODE bc;
         memcpy(&bc, val, sizeof(bc));
         wbuf_blob(b, bc.pShaderBytecode, bc.BytecodeLength);
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO: {
         D3D12_CACHED_PIPELINE_STATE cp;
         memcpy(&cp, val, sizeof(cp));
         wbuf_blob(b, cp.pCachedBlob, cp.CachedBlobSizeInBytes);
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: {
         D3D12_INPUT_LAYOUT_DESC il;
         memcpy(&il, val, sizeof(il));
         wbuf_u32(b, il.NumElements);
         for (UINT i = 0; i < il.NumElements; i++) {
            const D3D12_INPUT_ELEMENT_DESC *e = &il.pInputElementDescs[i];
            wbuf_str(b, e->SemanticName);
            wbuf_u32(b, e->SemanticIndex);
            wbuf_u32(b, (uint32_t)e->Format);
            wbuf_u32(b, e->InputSlot);
            wbuf_u32(b, e->AlignedByteOffset);
            wbuf_u32(b, (uint32_t)e->InputSlotClass);
            wbuf_u32(b, e->InstanceDataStepRate);
         }
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: {
         D3D12_STREAM_OUTPUT_DESC so;
         memcpy(&so, val, sizeof(so));
         wbuf_u32(b, so.NumEntries);
         wbuf_u32(b, so.NumStrides);
         wbuf_u32(b, so.RasterizedStream);
         for (UINT i = 0; i < so.NumEntries; i++) {
            const D3D12_SO_DECLARATION_ENTRY *e = &so.pSODeclaration[i];
            wbuf_u32(b, e->Stream);
            wbuf_str(b, e->SemanticName);
            wbuf_u32(b, e->SemanticIndex);
            wbuf_bytes(b, &e->StartComponent, 1);
            wbuf_bytes(b, &e->ComponentCount, 1);
            wbuf_bytes(b, &e->OutputSlot, 1);
         }
         if (so.NumStrides && so.pBufferStrides)
            wbuf_bytes(b, so.pBufferStrides, (size_t)so.NumStrides * sizeof(UINT));
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: {
         D3D12_VIEW_INSTANCING_DESC vi;
         memcpy(&vi, val, sizeof(vi));
         wbuf_u32(b, vi.ViewInstanceCount);
         wbuf_u32(b, (uint32_t)vi.Flags);
         if (vi.ViewInstanceCount && vi.pViewInstanceLocations)
            wbuf_bytes(b, vi.pViewInstanceLocations, (size_t)vi.ViewInstanceCount * sizeof(D3D12_VIEW_INSTANCE_LOCATION));
         break;
      }
      default:
         /* Pure POD subobject */
         wbuf_u32(b, (uint32_t)psz);
         wbuf_bytes(b, val, psz);
         break;
      }
   }
   if (!b->oom) memcpy(b->data + cnt_pos, &count, 4);
   return !b->oom;
}

static inline bool ser_unpack_pso_stream(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                         D3D12_PIPELINE_STATE_STREAM_DESC *out)
{
   uint32_t count = rbuf_u32(r);
   if (r->err) return false;
   struct d3d12_wbuf sb;
   wbuf_init(&sb, 1024);

   for (uint32_t idx = 0; idx < count; idx++) {
      D3D12_PIPELINE_STATE_SUBOBJECT_TYPE t = (D3D12_PIPELINE_STATE_SUBOBJECT_TYPE)rbuf_u32(r);
      if (r->err) { wbuf_free(&sb); return false; }
      /* Every subobject in D3D12 stream starts at 8-byte boundary */
      while (sb.len & 7U) { uint8_t z = 0; wbuf_bytes(&sb, &z, 1); }
      uint32_t tv = (uint32_t)t;
      wbuf_bytes(&sb, &tv, 4);

      switch (t) {
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE: {
         uint32_t pad = 0; wbuf_bytes(&sb, &pad, 4);
         uint64_t h = rbuf_u64(r);
         ID3D12RootSignature *rs = (ID3D12RootSignature *)(uintptr_t)h;
         wbuf_bytes(&sb, &rs, sizeof(rs));
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS:
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: {
         uint32_t pad = 0; wbuf_bytes(&sb, &pad, 4);
         uint64_t sz = rbuf_u64(r);
         const uint8_t *bp = sz ? rbuf_ptr(r, (size_t)sz) : NULL;
         D3D12_SHADER_BYTECODE bc = { bp, (SIZE_T)sz };
         wbuf_bytes(&sb, &bc, sizeof(bc));
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO: {
         uint32_t pad = 0; wbuf_bytes(&sb, &pad, 4);
         uint64_t sz = rbuf_u64(r);
         const uint8_t *bp = sz ? rbuf_ptr(r, (size_t)sz) : NULL;
         D3D12_CACHED_PIPELINE_STATE cp = { bp, (SIZE_T)sz };
         wbuf_bytes(&sb, &cp, sizeof(cp));
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: {
         uint32_t pad = 0; wbuf_bytes(&sb, &pad, 4);
         uint32_t ne = rbuf_u32(r);
         D3D12_INPUT_ELEMENT_DESC *els = ne ? (D3D12_INPUT_ELEMENT_DESC *)arena_alloc(a, (size_t)ne * sizeof(*els)) : NULL;
         for (uint32_t i = 0; i < ne; i++) {
            els[i].SemanticName = rbuf_str(r, a);
            els[i].SemanticIndex = rbuf_u32(r);
            els[i].Format = (DXGI_FORMAT)rbuf_u32(r);
            els[i].InputSlot = rbuf_u32(r);
            els[i].AlignedByteOffset = rbuf_u32(r);
            els[i].InputSlotClass = (D3D12_INPUT_CLASSIFICATION)rbuf_u32(r);
            els[i].InstanceDataStepRate = rbuf_u32(r);
         }
         D3D12_INPUT_LAYOUT_DESC il = { els, ne };
         wbuf_bytes(&sb, &il, sizeof(il));
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: {
         uint32_t pad = 0; wbuf_bytes(&sb, &pad, 4);
         uint32_t ne = rbuf_u32(r), ns = rbuf_u32(r), rs = rbuf_u32(r);
         D3D12_SO_DECLARATION_ENTRY *els = ne ? (D3D12_SO_DECLARATION_ENTRY *)arena_alloc(a, (size_t)ne * sizeof(*els)) : NULL;
         for (uint32_t i = 0; i < ne; i++) {
            els[i].Stream = rbuf_u32(r);
            els[i].SemanticName = rbuf_str(r, a);
            els[i].SemanticIndex = rbuf_u32(r);
            rbuf_bytes(r, &els[i].StartComponent, 1);
            rbuf_bytes(r, &els[i].ComponentCount, 1);
            rbuf_bytes(r, &els[i].OutputSlot, 1);
         }
         UINT *st = ns ? (UINT *)arena_alloc(a, (size_t)ns * sizeof(UINT)) : NULL;
         if (ns) rbuf_bytes(r, st, (size_t)ns * sizeof(UINT));
         D3D12_STREAM_OUTPUT_DESC so = { els, ne, st, ns, rs };
         wbuf_bytes(&sb, &so, sizeof(so));
         break;
      }
      case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: {
         uint32_t pad = 0; wbuf_bytes(&sb, &pad, 4);
         uint32_t vc = rbuf_u32(r), fl = rbuf_u32(r);
         D3D12_VIEW_INSTANCE_LOCATION *locs = vc ? (D3D12_VIEW_INSTANCE_LOCATION *)arena_alloc(a, (size_t)vc * sizeof(*locs)) : NULL;
         if (vc) rbuf_bytes(r, locs, (size_t)vc * sizeof(*locs));
         D3D12_VIEW_INSTANCING_DESC vi = { vc, locs, (D3D12_VIEW_INSTANCING_FLAGS)fl };
         wbuf_bytes(&sb, &vi, sizeof(vi));
         break;
      }
      default: {
         uint32_t psz = rbuf_u32(r);
         const uint8_t *vp = rbuf_ptr(r, psz);
         if (!vp) { wbuf_free(&sb); return false; }
         wbuf_bytes(&sb, vp, psz);
         break;
      }
      }
   }
   while (sb.len & 7U) { uint8_t z = 0; wbuf_bytes(&sb, &z, 1); }
   if (r->err || sb.oom) { wbuf_free(&sb); return false; }
   void *mem = arena_alloc(a, sb.len);
   if (!mem) { wbuf_free(&sb); return false; }
   memcpy(mem, sb.data, sb.len);
   out->SizeInBytes = sb.len;
   out->pPipelineStateSubobjectStream = mem;
   wbuf_free(&sb);
   return true;
}

/* ============================================================================
 * 3. D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS (DXR / OMM / NVAPI)
 * ============================================================================ */
#define D3D12_SER_GEOM_TYPE_SPHERES_NVAPI 0x10de0004U
#define D3D12_SER_GEOM_TYPE_LSS_NVAPI     0x10de0005U

struct d3d12_ser_nvapi_spheres_desc {
   UINT VertexCount;
   UINT IndexCount;
   D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE VertexPositionBuffer;
   DXGI_FORMAT VertexPositionFormat;
   D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE VertexRadiusBuffer;
   DXGI_FORMAT VertexRadiusFormat;
   D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE IndexBuffer;
   DXGI_FORMAT IndexFormat;
};

struct d3d12_ser_nvapi_lss_desc {
   UINT VertexCount;
   UINT IndexCount;
   UINT PrimitiveCount;
   D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE VertexPositionBuffer;
   DXGI_FORMAT VertexPositionFormat;
   D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE VertexRadiusBuffer;
   DXGI_FORMAT VertexRadiusFormat;
   D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE IndexBuffer;
   DXGI_FORMAT IndexFormat;
   UINT EndcapMode;
   UINT PrimitiveFormat;
};

static inline void ser_pack_rtas_inputs(struct d3d12_wbuf *b,
                                        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *in)
{
   wbuf_u32(b, (uint32_t)in->Type);
   wbuf_u32(b, (uint32_t)in->Flags);
   wbuf_u32(b, in->NumDescs);
   wbuf_u32(b, (uint32_t)in->DescsLayout);
   if (in->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL) {
      wbuf_u64(b, in->InstanceDescs);
   } else if (in->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL) {
      for (UINT i = 0; i < in->NumDescs; i++) {
         const D3D12_RAYTRACING_GEOMETRY_DESC *g =
            (in->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
               ? in->ppGeometryDescs[i] : &in->pGeometryDescs[i];
         wbuf_bytes(b, g, sizeof(*g));
         if (g->Type == D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES) {
            uint32_t has_t = g->OmmTriangles.pTriangles ? 1U : 0U;
            uint32_t has_l = g->OmmTriangles.pOmmLinkage ? 1U : 0U;
            wbuf_u32(b, has_t);
            if (has_t) wbuf_bytes(b, g->OmmTriangles.pTriangles, sizeof(D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC));
            wbuf_u32(b, has_l);
            if (has_l) wbuf_bytes(b, g->OmmTriangles.pOmmLinkage, sizeof(D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC));
         } else if ((uint32_t)g->Type == D3D12_SER_GEOM_TYPE_SPHERES_NVAPI) {
            const void *sp = g->OmmTriangles.pTriangles;
            wbuf_u32(b, sp ? 1U : 0U);
            if (sp) wbuf_bytes(b, sp, sizeof(struct d3d12_ser_nvapi_spheres_desc));
         } else if ((uint32_t)g->Type == D3D12_SER_GEOM_TYPE_LSS_NVAPI) {
            const void *lp = g->OmmTriangles.pTriangles;
            wbuf_u32(b, lp ? 1U : 0U);
            if (lp) wbuf_bytes(b, lp, sizeof(struct d3d12_ser_nvapi_lss_desc));
         }
      }
   } else if (in->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY) {
      const D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC *od = in->pOpacityMicromapArrayDesc;
      wbuf_u32(b, od ? 1U : 0U);
      if (od) {
         UINT n = od->pOmmHistogram ? od->NumOmmHistogramEntries : 0U;
         wbuf_u32(b, n);
         wbuf_u64(b, od->InputBuffer);
         wbuf_u64(b, od->PerOmmDescs.StartAddress);
         wbuf_u64(b, od->PerOmmDescs.StrideInBytes);
         if (n) wbuf_bytes(b, od->pOmmHistogram, (size_t)n * sizeof(D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY));
      }
   }
}

static inline bool ser_unpack_rtas_inputs(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                          D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *out)
{
   memset(out, 0, sizeof(*out));
   out->Type = (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE)rbuf_u32(r);
   out->Flags = (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS)rbuf_u32(r);
   out->NumDescs = rbuf_u32(r);
   out->DescsLayout = (D3D12_ELEMENTS_LAYOUT)rbuf_u32(r);
   if (r->err) return false;
   if (out->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL) {
      out->InstanceDescs = rbuf_u64(r);
   } else if (out->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL) {
      out->DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
      if (out->NumDescs) {
         D3D12_RAYTRACING_GEOMETRY_DESC *gs = (D3D12_RAYTRACING_GEOMETRY_DESC *)
            arena_alloc(a, (size_t)out->NumDescs * sizeof(*gs));
         if (!gs) return false;
         for (UINT i = 0; i < out->NumDescs; i++) {
            rbuf_bytes(r, &gs[i], sizeof(gs[i]));
            if (r->err) return false;
            if (gs[i].Type == D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES) {
               gs[i].OmmTriangles.pTriangles = NULL;
               gs[i].OmmTriangles.pOmmLinkage = NULL;
               uint32_t has_t = rbuf_u32(r);
               if (has_t) {
                  D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC *tp =
                     (D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC *)arena_alloc(a, sizeof(*tp));
                  if (!tp) return false;
                  rbuf_bytes(r, tp, sizeof(*tp));
                  gs[i].OmmTriangles.pTriangles = tp;
               }
               uint32_t has_l = rbuf_u32(r);
               if (has_l) {
                  D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC *lp =
                     (D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC *)arena_alloc(a, sizeof(*lp));
                  if (!lp) return false;
                  rbuf_bytes(r, lp, sizeof(*lp));
                  gs[i].OmmTriangles.pOmmLinkage = lp;
               }
            } else if ((uint32_t)gs[i].Type == D3D12_SER_GEOM_TYPE_SPHERES_NVAPI) {
               gs[i].OmmTriangles.pTriangles = NULL;
               uint32_t has_s = rbuf_u32(r);
               if (has_s) {
                  void *sp = arena_alloc(a, sizeof(struct d3d12_ser_nvapi_spheres_desc));
                  if (!sp) return false;
                  rbuf_bytes(r, sp, sizeof(struct d3d12_ser_nvapi_spheres_desc));
                  gs[i].OmmTriangles.pTriangles = (const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC *)sp;
               }
            } else if ((uint32_t)gs[i].Type == D3D12_SER_GEOM_TYPE_LSS_NVAPI) {
               gs[i].OmmTriangles.pTriangles = NULL;
               uint32_t has_l = rbuf_u32(r);
               if (has_l) {
                  void *lp = arena_alloc(a, sizeof(struct d3d12_ser_nvapi_lss_desc));
                  if (!lp) return false;
                  rbuf_bytes(r, lp, sizeof(struct d3d12_ser_nvapi_lss_desc));
                  gs[i].OmmTriangles.pTriangles = (const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC *)lp;
               }
            }
         }
         out->pGeometryDescs = gs;
      }
   } else if (out->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY) {
      uint32_t has_od = rbuf_u32(r);
      if (has_od) {
         D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC *od =
            (D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC *)arena_alloc(a, sizeof(*od));
         if (!od) return false;
         memset(od, 0, sizeof(*od));
         od->NumOmmHistogramEntries = rbuf_u32(r);
         od->InputBuffer = rbuf_u64(r);
         od->PerOmmDescs.StartAddress = rbuf_u64(r);
         od->PerOmmDescs.StrideInBytes = rbuf_u64(r);
         if (od->NumOmmHistogramEntries) {
            size_t hsz = (size_t)od->NumOmmHistogramEntries * sizeof(D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY);
            D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY *hs =
               (D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY *)arena_alloc(a, hsz);
            if (!hs) return false;
            rbuf_bytes(r, hs, hsz);
            od->pOmmHistogram = hs;
         }
         out->pOpacityMicromapArrayDesc = od;
      }
   }
   return !r->err;
}

/* ============================================================================
 * 4. D3D12_STATE_OBJECT_DESC (DXR / Lumen HWRT state objects)
 * ============================================================================ */
typedef uint64_t (*ser_so_handle_fn)(ID3D12StateObject *so);

static inline void ser_pack_exports(struct d3d12_wbuf *b, UINT n, const D3D12_EXPORT_DESC *ex) {
   wbuf_u32(b, n);
   for (UINT i = 0; i < n; i++) {
      wbuf_wstr(b, ex[i].Name);
      wbuf_wstr(b, ex[i].ExportToRename);
      wbuf_u32(b, (uint32_t)ex[i].Flags);
   }
}

static inline D3D12_EXPORT_DESC *ser_unpack_exports(struct d3d12_rbuf *r, struct d3d12_arena *a, UINT *out_n) {
   uint32_t n = rbuf_u32(r);
   *out_n = n;
   if (!n || r->err) return NULL;
   D3D12_EXPORT_DESC *ex = (D3D12_EXPORT_DESC *)arena_alloc(a, (size_t)n * sizeof(*ex));
   if (!ex) { r->err = true; return NULL; }
   for (uint32_t i = 0; i < n; i++) {
      ex[i].Name = rbuf_wstr(r, a);
      ex[i].ExportToRename = rbuf_wstr(r, a);
      ex[i].Flags = (D3D12_EXPORT_FLAGS)rbuf_u32(r);
   }
   return ex;
}

static inline bool ser_pack_state_object(struct d3d12_wbuf *b, const D3D12_STATE_OBJECT_DESC *d,
                                         ser_rs_handle_fn get_rs, ser_so_handle_fn get_so)
{
   wbuf_u32(b, (uint32_t)d->Type);
   wbuf_u32(b, d->NumSubobjects);
   for (UINT i = 0; i < d->NumSubobjects; i++) {
      const D3D12_STATE_SUBOBJECT *so = &d->pSubobjects[i];
      wbuf_u32(b, (uint32_t)so->Type);
      switch (so->Type) {
      case D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG:
         wbuf_bytes(b, so->pDesc, sizeof(D3D12_STATE_OBJECT_CONFIG)); break;
      case D3D12_STATE_SUBOBJECT_TYPE_NODE_MASK:
         wbuf_bytes(b, so->pDesc, sizeof(D3D12_NODE_MASK)); break;
      case D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE: {
         const D3D12_GLOBAL_ROOT_SIGNATURE *g = (const D3D12_GLOBAL_ROOT_SIGNATURE *)so->pDesc;
         wbuf_u64(b, (g->pGlobalRootSignature && get_rs) ? get_rs(g->pGlobalRootSignature) : 0ULL);
         break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE: {
         const D3D12_LOCAL_ROOT_SIGNATURE *l = (const D3D12_LOCAL_ROOT_SIGNATURE *)so->pDesc;
         wbuf_u64(b, (l->pLocalRootSignature && get_rs) ? get_rs(l->pLocalRootSignature) : 0ULL);
         break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY: {
         const D3D12_DXIL_LIBRARY_DESC *l = (const D3D12_DXIL_LIBRARY_DESC *)so->pDesc;
         wbuf_blob(b, l->DXILLibrary.pShaderBytecode, l->DXILLibrary.BytecodeLength);
         ser_pack_exports(b, l->NumExports, l->pExports);
         break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION: {
         const D3D12_EXISTING_COLLECTION_DESC *c = (const D3D12_EXISTING_COLLECTION_DESC *)so->pDesc;
         wbuf_u64(b, (c->pExistingCollection && get_so) ? get_so(c->pExistingCollection) : 0ULL);
         ser_pack_exports(b, c->NumExports, c->pExports);
         break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION: {
         const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION *a = (const D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION *)so->pDesc;
         uint32_t target_idx = UINT32_MAX;
         if (a->pSubobjectToAssociate >= d->pSubobjects &&
             a->pSubobjectToAssociate < d->pSubobjects + d->NumSubobjects) {
            target_idx = (uint32_t)(a->pSubobjectToAssociate - d->pSubobjects);
         }
         wbuf_u32(b, target_idx);
         wbuf_u32(b, a->NumExports);
         for (UINT j = 0; j < a->NumExports; j++) wbuf_wstr(b, a->pExports[j]);
         break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION: {
         const D3D12_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION *a = (const D3D12_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION *)so->pDesc;
         wbuf_wstr(b, a->SubobjectToAssociate);
         wbuf_u32(b, a->NumExports);
         for (UINT j = 0; j < a->NumExports; j++) wbuf_wstr(b, a->pExports[j]);
         break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG:
         wbuf_bytes(b, so->pDesc, sizeof(D3D12_RAYTRACING_SHADER_CONFIG)); break;
      case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG:
         wbuf_bytes(b, so->pDesc, sizeof(D3D12_RAYTRACING_PIPELINE_CONFIG)); break;
      case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1:
         wbuf_bytes(b, so->pDesc, sizeof(D3D12_RAYTRACING_PIPELINE_CONFIG1)); break;
      case D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP: {
         const D3D12_HIT_GROUP_DESC *h = (const D3D12_HIT_GROUP_DESC *)so->pDesc;
         wbuf_wstr(b, h->HitGroupExport);
         wbuf_u32(b, (uint32_t)h->Type);
         wbuf_wstr(b, h->AnyHitShaderImport);
         wbuf_wstr(b, h->ClosestHitShaderImport);
         wbuf_wstr(b, h->IntersectionShaderImport);
         break;
      }
      default:
         return false;
      }
   }
   return !b->oom;
}

static inline bool ser_unpack_state_object(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                           D3D12_STATE_OBJECT_DESC *out)
{
   memset(out, 0, sizeof(*out));
   out->Type = (D3D12_STATE_OBJECT_TYPE)rbuf_u32(r);
   out->NumSubobjects = rbuf_u32(r);
   if (r->err) return false;
   D3D12_STATE_SUBOBJECT *subs = out->NumSubobjects
      ? (D3D12_STATE_SUBOBJECT *)arena_alloc(a, (size_t)out->NumSubobjects * sizeof(*subs)) : NULL;
   out->pSubobjects = subs;
   for (UINT i = 0; i < out->NumSubobjects; i++) {
      subs[i].Type = (D3D12_STATE_SUBOBJECT_TYPE)rbuf_u32(r);
      switch (subs[i].Type) {
      case D3D12_STATE_SUBOBJECT_TYPE_STATE_OBJECT_CONFIG: {
         D3D12_STATE_OBJECT_CONFIG *p = (D3D12_STATE_OBJECT_CONFIG *)arena_alloc(a, sizeof(*p));
         rbuf_bytes(r, p, sizeof(*p)); subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_NODE_MASK: {
         D3D12_NODE_MASK *p = (D3D12_NODE_MASK *)arena_alloc(a, sizeof(*p));
         rbuf_bytes(r, p, sizeof(*p)); subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_GLOBAL_ROOT_SIGNATURE: {
         D3D12_GLOBAL_ROOT_SIGNATURE *p = (D3D12_GLOBAL_ROOT_SIGNATURE *)arena_alloc(a, sizeof(*p));
         p->pGlobalRootSignature = (ID3D12RootSignature *)(uintptr_t)rbuf_u64(r);
         subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_LOCAL_ROOT_SIGNATURE: {
         D3D12_LOCAL_ROOT_SIGNATURE *p = (D3D12_LOCAL_ROOT_SIGNATURE *)arena_alloc(a, sizeof(*p));
         p->pLocalRootSignature = (ID3D12RootSignature *)(uintptr_t)rbuf_u64(r);
         subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_DXIL_LIBRARY: {
         D3D12_DXIL_LIBRARY_DESC *p = (D3D12_DXIL_LIBRARY_DESC *)arena_alloc(a, sizeof(*p));
         uint64_t sz = rbuf_u64(r);
         p->DXILLibrary.pShaderBytecode = sz ? rbuf_ptr(r, (size_t)sz) : NULL;
         p->DXILLibrary.BytecodeLength = (SIZE_T)sz;
         p->pExports = ser_unpack_exports(r, a, &p->NumExports);
         subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_EXISTING_COLLECTION: {
         D3D12_EXISTING_COLLECTION_DESC *p = (D3D12_EXISTING_COLLECTION_DESC *)arena_alloc(a, sizeof(*p));
         p->pExistingCollection = (ID3D12StateObject *)(uintptr_t)rbuf_u64(r);
         p->pExports = ser_unpack_exports(r, a, &p->NumExports);
         subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_SUBOBJECT_TO_EXPORTS_ASSOCIATION: {
         D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION *p = (D3D12_SUBOBJECT_TO_EXPORTS_ASSOCIATION *)arena_alloc(a, sizeof(*p));
         uint32_t ti = rbuf_u32(r);
         p->pSubobjectToAssociate = (ti < out->NumSubobjects) ? &subs[ti] : NULL;
         p->NumExports = rbuf_u32(r);
         if (p->NumExports) {
            LPCWSTR *arr = (LPCWSTR *)arena_alloc(a, (size_t)p->NumExports * sizeof(LPCWSTR));
            for (UINT j = 0; j < p->NumExports; j++) arr[j] = rbuf_wstr(r, a);
            p->pExports = arr;
         }
         subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION: {
         D3D12_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION *p = (D3D12_DXIL_SUBOBJECT_TO_EXPORTS_ASSOCIATION *)arena_alloc(a, sizeof(*p));
         p->SubobjectToAssociate = rbuf_wstr(r, a);
         p->NumExports = rbuf_u32(r);
         if (p->NumExports) {
            LPCWSTR *arr = (LPCWSTR *)arena_alloc(a, (size_t)p->NumExports * sizeof(LPCWSTR));
            for (UINT j = 0; j < p->NumExports; j++) arr[j] = rbuf_wstr(r, a);
            p->pExports = arr;
         }
         subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_SHADER_CONFIG: {
         D3D12_RAYTRACING_SHADER_CONFIG *p = (D3D12_RAYTRACING_SHADER_CONFIG *)arena_alloc(a, sizeof(*p));
         rbuf_bytes(r, p, sizeof(*p)); subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG: {
         D3D12_RAYTRACING_PIPELINE_CONFIG *p = (D3D12_RAYTRACING_PIPELINE_CONFIG *)arena_alloc(a, sizeof(*p));
         rbuf_bytes(r, p, sizeof(*p)); subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_RAYTRACING_PIPELINE_CONFIG1: {
         D3D12_RAYTRACING_PIPELINE_CONFIG1 *p = (D3D12_RAYTRACING_PIPELINE_CONFIG1 *)arena_alloc(a, sizeof(*p));
         rbuf_bytes(r, p, sizeof(*p)); subs[i].pDesc = p; break;
      }
      case D3D12_STATE_SUBOBJECT_TYPE_HIT_GROUP: {
         D3D12_HIT_GROUP_DESC *p = (D3D12_HIT_GROUP_DESC *)arena_alloc(a, sizeof(*p));
         p->HitGroupExport = rbuf_wstr(r, a);
         p->Type = (D3D12_HIT_GROUP_TYPE)rbuf_u32(r);
         p->AnyHitShaderImport = rbuf_wstr(r, a);
         p->ClosestHitShaderImport = rbuf_wstr(r, a);
         p->IntersectionShaderImport = rbuf_wstr(r, a);
         subs[i].pDesc = p; break;
      }
      default:
         return false;
      }
   }
   return !r->err;
}

/* ============================================================================
 * 5. D3D12_BARRIER_GROUP[] (Enhanced Barriers — ID3D12GraphicsCommandList7)
 * ============================================================================ */
typedef uint64_t (*ser_res_handle_fn)(ID3D12Resource *res);

static inline void ser_pack_barrier_groups(struct d3d12_wbuf *b, uint64_t cl,
                                           UINT num_groups, const D3D12_BARRIER_GROUP *groups,
                                           ser_res_handle_fn get_res)
{
   wbuf_u64(b, cl);
   wbuf_u32(b, num_groups);
   for (UINT g = 0; g < num_groups; g++) {
      wbuf_u32(b, (uint32_t)groups[g].Type);
      wbuf_u32(b, groups[g].NumBarriers);
      if (groups[g].Type == D3D12_BARRIER_TYPE_GLOBAL) {
         wbuf_bytes(b, groups[g].pGlobalBarriers,
                    (size_t)groups[g].NumBarriers * sizeof(D3D12_GLOBAL_BARRIER));
      } else if (groups[g].Type == D3D12_BARRIER_TYPE_TEXTURE) {
         for (UINT i = 0; i < groups[g].NumBarriers; i++) {
            D3D12_TEXTURE_BARRIER tb = groups[g].pTextureBarriers[i];
            tb.pResource = (ID3D12Resource *)(uintptr_t)((tb.pResource && get_res) ? get_res(tb.pResource) : 0ULL);
            wbuf_bytes(b, &tb, sizeof(tb));
         }
      } else if (groups[g].Type == D3D12_BARRIER_TYPE_BUFFER) {
         for (UINT i = 0; i < groups[g].NumBarriers; i++) {
            D3D12_BUFFER_BARRIER bb = groups[g].pBufferBarriers[i];
            bb.pResource = (ID3D12Resource *)(uintptr_t)((bb.pResource && get_res) ? get_res(bb.pResource) : 0ULL);
            wbuf_bytes(b, &bb, sizeof(bb));
         }
      }
   }
}

static inline bool ser_unpack_barrier_groups(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                             uint64_t *out_cl, UINT *out_ng, D3D12_BARRIER_GROUP **out_groups)
{
   *out_cl = rbuf_u64(r);
   uint32_t ng = rbuf_u32(r);
   *out_ng = ng;
   if (r->err) return false;
   D3D12_BARRIER_GROUP *gs = ng ? (D3D12_BARRIER_GROUP *)arena_alloc(a, (size_t)ng * sizeof(*gs)) : NULL;
   *out_groups = gs;
   for (uint32_t g = 0; g < ng; g++) {
      gs[g].Type = (D3D12_BARRIER_TYPE)rbuf_u32(r);
      gs[g].NumBarriers = rbuf_u32(r);
      if (gs[g].Type == D3D12_BARRIER_TYPE_GLOBAL && gs[g].NumBarriers) {
         size_t sz = (size_t)gs[g].NumBarriers * sizeof(D3D12_GLOBAL_BARRIER);
         D3D12_GLOBAL_BARRIER *arr = (D3D12_GLOBAL_BARRIER *)arena_alloc(a, sz);
         rbuf_bytes(r, arr, sz);
         gs[g].pGlobalBarriers = arr;
      } else if (gs[g].Type == D3D12_BARRIER_TYPE_TEXTURE && gs[g].NumBarriers) {
         size_t sz = (size_t)gs[g].NumBarriers * sizeof(D3D12_TEXTURE_BARRIER);
         D3D12_TEXTURE_BARRIER *arr = (D3D12_TEXTURE_BARRIER *)arena_alloc(a, sz);
         rbuf_bytes(r, arr, sz);
         gs[g].pTextureBarriers = arr;
      } else if (gs[g].Type == D3D12_BARRIER_TYPE_BUFFER && gs[g].NumBarriers) {
         size_t sz = (size_t)gs[g].NumBarriers * sizeof(D3D12_BUFFER_BARRIER);
         D3D12_BUFFER_BARRIER *arr = (D3D12_BUFFER_BARRIER *)arena_alloc(a, sz);
         rbuf_bytes(r, arr, sz);
         gs[g].pBufferBarriers = arr;
      }
   }
   return !r->err;
}

/* ============================================================================
 * 6. D3D12 Render Pass (ID3D12GraphicsCommandList4::BeginRenderPass)
 * ============================================================================ */
static inline void ser_pack_rp_end(struct d3d12_wbuf *b, const D3D12_RENDER_PASS_ENDING_ACCESS *e,
                                   ser_res_handle_fn get_res)
{
   wbuf_u32(b, (uint32_t)e->Type);
   if (e->Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
      const D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_PARAMETERS *rp = &e->Resolve;
      wbuf_u64(b, (rp->pSrcResource && get_res) ? get_res(rp->pSrcResource) : 0ULL);
      wbuf_u64(b, (rp->pDstResource && get_res) ? get_res(rp->pDstResource) : 0ULL);
      wbuf_u32(b, rp->SubresourceCount);
      wbuf_u32(b, (uint32_t)rp->Format);
      wbuf_u32(b, (uint32_t)rp->ResolveMode);
      wbuf_u32(b, rp->PreserveResolveSource ? 1U : 0U);
      if (rp->SubresourceCount && rp->pSubresourceParameters)
         wbuf_bytes(b, rp->pSubresourceParameters,
                    (size_t)rp->SubresourceCount * sizeof(D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_SUBRESOURCE_PARAMETERS));
   }
}

static inline void ser_unpack_rp_end(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                     D3D12_RENDER_PASS_ENDING_ACCESS *e)
{
   memset(e, 0, sizeof(*e));
   e->Type = (D3D12_RENDER_PASS_ENDING_ACCESS_TYPE)rbuf_u32(r);
   if (e->Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
      e->Resolve.pSrcResource = (ID3D12Resource *)(uintptr_t)rbuf_u64(r);
      e->Resolve.pDstResource = (ID3D12Resource *)(uintptr_t)rbuf_u64(r);
      e->Resolve.SubresourceCount = rbuf_u32(r);
      e->Resolve.Format = (DXGI_FORMAT)rbuf_u32(r);
      e->Resolve.ResolveMode = (D3D12_RESOLVE_MODE)rbuf_u32(r);
      e->Resolve.PreserveResolveSource = rbuf_u32(r) != 0;
      if (e->Resolve.SubresourceCount) {
         size_t sz = (size_t)e->Resolve.SubresourceCount * sizeof(D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_SUBRESOURCE_PARAMETERS);
         D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_SUBRESOURCE_PARAMETERS *sp =
            (D3D12_RENDER_PASS_ENDING_ACCESS_RESOLVE_SUBRESOURCE_PARAMETERS *)arena_alloc(a, sz);
         rbuf_bytes(r, sp, sz);
         e->Resolve.pSubresourceParameters = sp;
      }
   }
}

static inline void ser_pack_begin_rpass(struct d3d12_wbuf *b, uint64_t cl,
                                        UINT num_rt, const D3D12_RENDER_PASS_RENDER_TARGET_DESC *rts,
                                        const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC *ds,
                                        D3D12_RENDER_PASS_FLAGS flags, ser_res_handle_fn get_res)
{
   wbuf_u64(b, cl);
   wbuf_u32(b, num_rt);
   wbuf_u32(b, ds ? 1U : 0U);
   wbuf_u32(b, (uint32_t)flags);
   for (UINT i = 0; i < num_rt; i++) {
      wbuf_u64(b, rts[i].cpuDescriptor.ptr);
      wbuf_bytes(b, &rts[i].BeginningAccess, sizeof(rts[i].BeginningAccess));
      ser_pack_rp_end(b, &rts[i].EndingAccess, get_res);
   }
   if (ds) {
      wbuf_u64(b, ds->cpuDescriptor.ptr);
      wbuf_bytes(b, &ds->DepthBeginningAccess, sizeof(ds->DepthBeginningAccess));
      wbuf_bytes(b, &ds->StencilBeginningAccess, sizeof(ds->StencilBeginningAccess));
      ser_pack_rp_end(b, &ds->DepthEndingAccess, get_res);
      ser_pack_rp_end(b, &ds->StencilEndingAccess, get_res);
   }
}

static inline bool ser_unpack_begin_rpass(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                          uint64_t *out_cl, UINT *out_nrt,
                                          D3D12_RENDER_PASS_RENDER_TARGET_DESC **out_rts,
                                          D3D12_RENDER_PASS_DEPTH_STENCIL_DESC **out_ds,
                                          D3D12_RENDER_PASS_FLAGS *out_flags)
{
   *out_cl = rbuf_u64(r);
   uint32_t nrt = rbuf_u32(r), has_ds = rbuf_u32(r);
   *out_flags = (D3D12_RENDER_PASS_FLAGS)rbuf_u32(r);
   *out_nrt = nrt;
   if (r->err) return false;
   D3D12_RENDER_PASS_RENDER_TARGET_DESC *rts = nrt
      ? (D3D12_RENDER_PASS_RENDER_TARGET_DESC *)arena_alloc(a, (size_t)nrt * sizeof(*rts)) : NULL;
   for (uint32_t i = 0; i < nrt; i++) {
      rts[i].cpuDescriptor.ptr = (SIZE_T)rbuf_u64(r);
      rbuf_bytes(r, &rts[i].BeginningAccess, sizeof(rts[i].BeginningAccess));
      ser_unpack_rp_end(r, a, &rts[i].EndingAccess);
   }
   *out_rts = rts;
   if (has_ds) {
      D3D12_RENDER_PASS_DEPTH_STENCIL_DESC *ds = (D3D12_RENDER_PASS_DEPTH_STENCIL_DESC *)arena_alloc(a, sizeof(*ds));
      ds->cpuDescriptor.ptr = (SIZE_T)rbuf_u64(r);
      rbuf_bytes(r, &ds->DepthBeginningAccess, sizeof(ds->DepthBeginningAccess));
      rbuf_bytes(r, &ds->StencilBeginningAccess, sizeof(ds->StencilBeginningAccess));
      ser_unpack_rp_end(r, a, &ds->DepthEndingAccess);
      ser_unpack_rp_end(r, a, &ds->StencilEndingAccess);
      *out_ds = ds;
   } else {
      *out_ds = NULL;
   }
   return !r->err;
}

/* ============================================================================
 * 7. Legacy D3D12_GRAPHICS_PIPELINE_STATE_DESC & D3D12_COMPUTE_PIPELINE_STATE_DESC
 *    (shared by CreateGraphics/ComputePipelineState and PipelineLibrary::Load*)
 * ============================================================================ */
static inline bool ser_pack_gfx_pso_desc(struct d3d12_wbuf *b,
                                         const D3D12_GRAPHICS_PIPELINE_STATE_DESC *d,
                                         ser_rs_handle_fn get_rs)
{
   if (!d) return false;
   wbuf_u64(b, (d->pRootSignature && get_rs) ? get_rs(d->pRootSignature) : 0ULL);
   wbuf_blob(b, d->VS.pShaderBytecode, d->VS.BytecodeLength);
   wbuf_blob(b, d->PS.pShaderBytecode, d->PS.BytecodeLength);
   wbuf_blob(b, d->DS.pShaderBytecode, d->DS.BytecodeLength);
   wbuf_blob(b, d->HS.pShaderBytecode, d->HS.BytecodeLength);
   wbuf_blob(b, d->GS.pShaderBytecode, d->GS.BytecodeLength);

   /* StreamOutput */
   wbuf_u32(b, d->StreamOutput.NumEntries);
   wbuf_u32(b, d->StreamOutput.NumStrides);
   wbuf_u32(b, d->StreamOutput.RasterizedStream);
   for (UINT i = 0; i < d->StreamOutput.NumEntries; i++) {
      const D3D12_SO_DECLARATION_ENTRY *e = &d->StreamOutput.pSODeclaration[i];
      wbuf_u32(b, e->Stream);
      wbuf_str(b, e->SemanticName);
      wbuf_u32(b, e->SemanticIndex);
      wbuf_u32(b, e->StartComponent);
      wbuf_u32(b, e->ComponentCount);
      wbuf_u32(b, e->OutputSlot);
   }
   if (d->StreamOutput.NumStrides && d->StreamOutput.pBufferStrides)
      wbuf_bytes(b, d->StreamOutput.pBufferStrides, (size_t)d->StreamOutput.NumStrides * sizeof(UINT));

   wbuf_bytes(b, &d->BlendState, sizeof(d->BlendState));
   wbuf_u32(b, d->SampleMask);
   wbuf_bytes(b, &d->RasterizerState, sizeof(d->RasterizerState));
   wbuf_bytes(b, &d->DepthStencilState, sizeof(d->DepthStencilState));

   /* InputLayout */
   wbuf_u32(b, d->InputLayout.NumElements);
   for (UINT i = 0; i < d->InputLayout.NumElements; i++) {
      const D3D12_INPUT_ELEMENT_DESC *ie = &d->InputLayout.pInputElementDescs[i];
      wbuf_str(b, ie->SemanticName);
      wbuf_u32(b, ie->SemanticIndex);
      wbuf_u32(b, (uint32_t)ie->Format);
      wbuf_u32(b, ie->InputSlot);
      wbuf_u32(b, ie->AlignedByteOffset);
      wbuf_u32(b, (uint32_t)ie->InputSlotClass);
      wbuf_u32(b, ie->InstanceDataStepRate);
   }

   wbuf_u32(b, (uint32_t)d->IBStripCutValue);
   wbuf_u32(b, (uint32_t)d->PrimitiveTopologyType);
   wbuf_u32(b, d->NumRenderTargets);
   for (int i = 0; i < 8; i++) wbuf_u32(b, (uint32_t)d->RTVFormats[i]);
   wbuf_u32(b, (uint32_t)d->DSVFormat);
   wbuf_u32(b, d->SampleDesc.Count);
   wbuf_u32(b, d->SampleDesc.Quality);
   wbuf_u32(b, d->NodeMask);
   wbuf_blob(b, d->CachedPSO.pCachedBlob, d->CachedPSO.CachedBlobSizeInBytes);
   wbuf_u32(b, (uint32_t)d->Flags);
   return !b->oom;
}

static inline bool ser_unpack_gfx_pso_desc(struct d3d12_rbuf *r, struct d3d12_arena *a,
                                           D3D12_GRAPHICS_PIPELINE_STATE_DESC *d)
{
   memset(d, 0, sizeof(*d));
   d->pRootSignature = (ID3D12RootSignature *)(uintptr_t)rbuf_u64(r);
   D3D12_SHADER_BYTECODE *bcs[5] = { &d->VS, &d->PS, &d->DS, &d->HS, &d->GS };
   for (int i = 0; i < 5; i++) {
      uint64_t sz = rbuf_u64(r);
      if (sz) {
         const uint8_t *p = rbuf_ptr(r, (size_t)sz);
         if (!p) return false;
         bcs[i]->pShaderBytecode = p;
         bcs[i]->BytecodeLength = (SIZE_T)sz;
      }
   }

   /* StreamOutput */
   uint32_t nso = rbuf_u32(r), nst = rbuf_u32(r);
   d->StreamOutput.RasterizedStream = rbuf_u32(r);
   d->StreamOutput.NumEntries = nso;
   d->StreamOutput.NumStrides = nst;
   if (nso) {
      D3D12_SO_DECLARATION_ENTRY *es = (D3D12_SO_DECLARATION_ENTRY *)arena_alloc(a, (size_t)nso * sizeof(*es));
      if (!es) return false;
      for (uint32_t i = 0; i < nso; i++) {
         es[i].Stream = rbuf_u32(r);
         es[i].SemanticName = rbuf_str(r, a);
         es[i].SemanticIndex = rbuf_u32(r);
         es[i].StartComponent = (BYTE)rbuf_u32(r);
         es[i].ComponentCount = (BYTE)rbuf_u32(r);
         es[i].OutputSlot = (BYTE)rbuf_u32(r);
      }
      d->StreamOutput.pSODeclaration = es;
   }
   if (nst) {
      UINT *st = (UINT *)arena_alloc(a, (size_t)nst * sizeof(UINT));
      if (!st) return false;
      rbuf_bytes(r, st, (size_t)nst * sizeof(UINT));
      d->StreamOutput.pBufferStrides = st;
   }

   rbuf_bytes(r, &d->BlendState, sizeof(d->BlendState));
   d->SampleMask = rbuf_u32(r);
   rbuf_bytes(r, &d->RasterizerState, sizeof(d->RasterizerState));
   rbuf_bytes(r, &d->DepthStencilState, sizeof(d->DepthStencilState));

   /* InputLayout */
   uint32_t nie = rbuf_u32(r);
   d->InputLayout.NumElements = nie;
   if (nie) {
      D3D12_INPUT_ELEMENT_DESC *ies = (D3D12_INPUT_ELEMENT_DESC *)arena_alloc(a, (size_t)nie * sizeof(*ies));
      if (!ies) return false;
      for (uint32_t i = 0; i < nie; i++) {
         ies[i].SemanticName = rbuf_str(r, a);
         ies[i].SemanticIndex = rbuf_u32(r);
         ies[i].Format = (DXGI_FORMAT)rbuf_u32(r);
         ies[i].InputSlot = rbuf_u32(r);
         ies[i].AlignedByteOffset = rbuf_u32(r);
         ies[i].InputSlotClass = (D3D12_INPUT_CLASSIFICATION)rbuf_u32(r);
         ies[i].InstanceDataStepRate = rbuf_u32(r);
      }
      d->InputLayout.pInputElementDescs = ies;
   }

   d->IBStripCutValue = (D3D12_INDEX_BUFFER_STRIP_CUT_VALUE)rbuf_u32(r);
   d->PrimitiveTopologyType = (D3D12_PRIMITIVE_TOPOLOGY_TYPE)rbuf_u32(r);
   d->NumRenderTargets = rbuf_u32(r);
   for (int i = 0; i < 8; i++) d->RTVFormats[i] = (DXGI_FORMAT)rbuf_u32(r);
   d->DSVFormat = (DXGI_FORMAT)rbuf_u32(r);
   uint32_t scnt = rbuf_u32(r);
   d->SampleDesc.Count = scnt ? scnt : 1U;
   d->SampleDesc.Quality = rbuf_u32(r);
   d->NodeMask = rbuf_u32(r);
   uint64_t csz = rbuf_u64(r);
   if (csz) {
      const uint8_t *cp = rbuf_ptr(r, (size_t)csz);
      if (!cp) return false;
      d->CachedPSO.pCachedBlob = cp;
      d->CachedPSO.CachedBlobSizeInBytes = (SIZE_T)csz;
   }
   d->Flags = (D3D12_PIPELINE_STATE_FLAGS)rbuf_u32(r);
   return !r->err;
}

static inline bool ser_pack_comp_pso_desc(struct d3d12_wbuf *b,
                                          const D3D12_COMPUTE_PIPELINE_STATE_DESC *d,
                                          ser_rs_handle_fn get_rs)
{
   if (!d) return false;
   wbuf_u64(b, (d->pRootSignature && get_rs) ? get_rs(d->pRootSignature) : 0ULL);
   wbuf_blob(b, d->CS.pShaderBytecode, d->CS.BytecodeLength);
   wbuf_u32(b, d->NodeMask);
   wbuf_blob(b, d->CachedPSO.pCachedBlob, d->CachedPSO.CachedBlobSizeInBytes);
   wbuf_u32(b, (uint32_t)d->Flags);
   return !b->oom;
}

static inline bool ser_unpack_comp_pso_desc(struct d3d12_rbuf *r,
                                            D3D12_COMPUTE_PIPELINE_STATE_DESC *d)
{
   memset(d, 0, sizeof(*d));
   d->pRootSignature = (ID3D12RootSignature *)(uintptr_t)rbuf_u64(r);
   uint64_t csz = rbuf_u64(r);
   if (csz) {
      const uint8_t *cp = rbuf_ptr(r, (size_t)csz);
      if (!cp) return false;
      d->CS.pShaderBytecode = cp;
      d->CS.BytecodeLength = (SIZE_T)csz;
   }
   d->NodeMask = rbuf_u32(r);
   uint64_t cache_sz = rbuf_u64(r);
   if (cache_sz) {
      const uint8_t *cp = rbuf_ptr(r, (size_t)cache_sz);
      if (!cp) return false;
      d->CachedPSO.pCachedBlob = cp;
      d->CachedPSO.CachedBlobSizeInBytes = (SIZE_T)cache_sz;
   }
   d->Flags = (D3D12_PIPELINE_STATE_FLAGS)rbuf_u32(r);
   return !r->err;
}

#endif /* D3D12_VM_SER_H */
