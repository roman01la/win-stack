/*
 * d3d12core_pe_cl_dev.inc — ID3D12GraphicsCommandList10 (all 86 methods),
 * ID3D12Device14 (all 83 methods), and Agility SDK / DLL entrypoints.
 */

/* ============================================================================
 * ID3D12GraphicsCommandList10 (Direct-to-tape SPSC ring streaming!)
 * ============================================================================ */
static void cl_flush_pend_gfx(struct px_cmd_list *c);
static void cl_flush_pend_comp(struct px_cmd_list *c);

static inline void cl_reset_tracked_state(struct px_cmd_list *c, uint64_t initial_pso) {
   c->cur_gfx_rs = 0ULL;
   c->cur_comp_rs = 0ULL;
   c->cur_pso = initial_pso;
   c->cur_topo = 0U;
   c->cur_stencil_ref = 0U;
   c->cur_topo_valid = false;
   c->cur_stencil_valid = false;
   c->cur_dbounds_valid = false;
   c->cur_vp1_valid = false;
   c->cur_sc1_valid = false;
   c->cur_vp0_valid = false;
   c->cur_has_dsv = false;
   c->in_gfx_pipe = false;
   c->cur_dsv_slot = -1;
   c->dsv_vp_cnt = 0;
}

static inline void cl_update_dsv_vp_slot(struct px_cmd_list *c) {
   if (c->type != D3D12_COMMAND_LIST_TYPE_DIRECT || !c->cur_has_dsv || !c->cur_vp0_valid) {
      c->cur_dsv_slot = -1;
      return;
   }
   float fw = c->cur_vp0.Width, fh = c->cur_vp0.Height;
   if (!(fw >= 160.0f && fh >= 90.0f && fw <= 16384.0f && fh <= 16384.0f)) {
      c->cur_dsv_slot = -1;
      return;
   }
   uint16_t vw = (uint16_t)(fw + 0.5f), vh = (uint16_t)(fh + 0.5f);
   if (vw == vh) { /* Exclude square shadow maps / cubemap faces */
      c->cur_dsv_slot = -1;
      return;
   }
   for (uint32_t i = 0; i < c->dsv_vp_cnt; i++) {
      if (c->dsv_vps[i].w == vw && c->dsv_vps[i].h == vh) {
         c->cur_dsv_slot = (int8_t)i;
         return;
      }
   }
   if (c->dsv_vp_cnt < PX_DSV_VP_SLOTS) {
      uint32_t idx = c->dsv_vp_cnt++;
      c->dsv_vps[idx].w = vw;
      c->dsv_vps[idx].h = vh;
      c->dsv_vps[idx].draws = 0;
      c->cur_dsv_slot = (int8_t)idx;
      return;
   }
   uint32_t min_i = 0, min_d = c->dsv_vps[0].draws;
   for (uint32_t i = 1; i < PX_DSV_VP_SLOTS; i++) {
      if (c->dsv_vps[i].draws < min_d) { min_d = c->dsv_vps[i].draws; min_i = i; }
   }
   if (min_d == 0) {
      c->dsv_vps[min_i].w = vw;
      c->dsv_vps[min_i].h = vh;
      c->cur_dsv_slot = (int8_t)min_i;
   } else {
      c->cur_dsv_slot = -1;
   }
}

static void cl_flush_tape_raw(struct px_cmd_list *cl) {
   if (cl->tape_len == 0) return;
   uint32_t wmask = 0;
   /* In multi-ring mode (g_sync_mode==0 or 3), prepend an in-guest D3D12_OP_RING_BARRIER
    * for CTRL_RING whenever new descriptor/resource writes occurred (ZERO host stall!). */
   if (is_multiring()) {
      LONG64 gen = InterlockedCompareExchange64(&g_ctrl_ring_gen, 0, 0);
      if (gen != cl->last_ctrl_gen) {
         wmask |= (1U << D3D12_CTRL_RING_SLOT);
         cl->last_ctrl_gen = gen;
      }
      if (cl->pending_wait_mask) {
         wmask |= cl->pending_wait_mask;
         cl->pending_wait_mask = 0;
      }
   }
   vm_ring_batch_wait(cl->ring_slot, cl->tape, cl->tape_len, cl->tape_last_off, wmask);
   cl->tape_len = 0;
   cl->tape_last_off = 0;
}

static void cl_flush_tape(struct px_cmd_list *cl) {
   if (__builtin_expect(cl->pend_flags != 0, 0)) cl_flush_pend_gfx(cl);
   if (__builtin_expect(cl->cpend_flags != 0, 0)) cl_flush_pend_comp(cl);
   cl_flush_tape_raw(cl);
}

static void *cl_tape_alloc_raw(struct px_cmd_list *cl, uint32_t op, uint32_t len) {
   uint32_t rsz = (uint32_t)((sizeof(struct px_ring_rec) + len + 7U) & ~7U);
   if (cl->tape_len > 0 && cl->tape_len + rsz > 131072U) cl_flush_tape_raw(cl);
   if (cl->tape_len + rsz > cl->tape_cap) {
      uint32_t ncap = cl->tape_cap ? cl->tape_cap * 2U : 65536U;
      while (ncap < cl->tape_len + rsz) ncap *= 2U;
      uint8_t *nb = realloc(cl->tape, ncap);
      if (!nb) return NULL;
      cl->tape = nb; cl->tape_cap = ncap;
   }
   struct px_ring_rec *rec = (struct px_ring_rec *)(cl->tape + cl->tape_len);
   rec->opcode = op; rec->payload_len = len; rec->rec_size = rsz; rec->_pad = 0;
   cl->tape_last_off = cl->tape_len;
   cl->tape_len += rsz;
   return (void *)(rec + 1);
}

static inline bool cl_can_fuse_gfx(const struct px_cmd_list *c) {
   return c->type == D3D12_COMMAND_LIST_TYPE_DIRECT ||
          c->type == D3D12_COMMAND_LIST_TYPE_BUNDLE;
}

static inline bool cl_can_fuse_comp(const struct px_cmd_list *c) {
   return c->type == D3D12_COMMAND_LIST_TYPE_DIRECT ||
          c->type == D3D12_COMMAND_LIST_TYPE_COMPUTE ||
          c->type == D3D12_COMMAND_LIST_TYPE_BUNDLE;
}

static void cl_emit_gfx_pack(struct px_cmd_list *c, uint16_t action,
                             const void *act_pay, uint32_t act_len) {
   uint16_t fl = (uint16_t)((c->pend_flags & ~D3D12_GFX_PACK_DIRTY & ~D3D12_GFX_PACK_ACT_MASK) |
                            (action & D3D12_GFX_PACK_ACT_MASK));
   uint16_t vbm = c->pend_vb_mask;
   uint8_t  nr  = c->pend_n_roots;
   c->pend_flags = 0;
   c->pend_vb_mask = 0;
   c->pend_n_roots = 0;

   uint32_t n_vbs = (uint32_t)__builtin_popcount((unsigned)vbm);
   uint32_t plen = (uint32_t)sizeof(struct d3d12_w_cl_gfx_pack_hdr);
   if (fl & D3D12_GFX_PACK_HAS_RS)      plen += 8U;
   if (fl & D3D12_GFX_PACK_HAS_PSO)     plen += 8U;
   if (fl & D3D12_GFX_PACK_HAS_TOPO)    plen += 8U;
   if (fl & D3D12_GFX_PACK_HAS_STENCIL) plen += 8U;
   if (fl & D3D12_GFX_PACK_HAS_DBOUNDS) plen += 8U;
   if (fl & D3D12_GFX_PACK_HAS_VP1)     plen += (uint32_t)sizeof(D3D12_VIEWPORT);
   if (fl & D3D12_GFX_PACK_HAS_SC1)     plen += (uint32_t)sizeof(D3D12_RECT);
   plen += (uint32_t)nr * (uint32_t)sizeof(struct d3d12_w_root_batch_item);
   plen += n_vbs * (uint32_t)sizeof(D3D12_VERTEX_BUFFER_VIEW);
   if (fl & D3D12_GFX_PACK_HAS_IB)      plen += (uint32_t)sizeof(struct d3d12_w_gfx_pack_ib);
   plen += act_len;

   uint8_t *p = (uint8_t *)cl_tape_alloc_raw(c, D3D12_OP_CL_GFX_DRAW_PACK, plen);
   if (!p) return;
   struct d3d12_w_cl_gfx_pack_hdr *h = (struct d3d12_w_cl_gfx_pack_hdr *)p;
   h->cl = c->remote;
   h->flags = fl;
   h->vb_mask = vbm;
   h->n_roots = nr;
   h->_pad[0] = h->_pad[1] = h->_pad[2] = 0;
   uint8_t *cur = p + sizeof(*h);
   if (fl & D3D12_GFX_PACK_HAS_RS) {
      memcpy(cur, &c->pend_gfx_rs, 8U);
      cur += 8U;
   }
   if (fl & D3D12_GFX_PACK_HAS_PSO) {
      memcpy(cur, &c->pend_pso, 8U);
      cur += 8U;
   }
   if (fl & D3D12_GFX_PACK_HAS_TOPO) {
      uint32_t tp[2] = { c->pend_topo, 0U };
      memcpy(cur, tp, 8U);
      cur += 8U;
   }
   if (fl & D3D12_GFX_PACK_HAS_STENCIL) {
      uint32_t sr[2] = { c->pend_stencil_ref, 0U };
      memcpy(cur, sr, 8U);
      cur += 8U;
   }
   if (fl & D3D12_GFX_PACK_HAS_DBOUNDS) {
      float db[2] = { c->pend_dbounds_min, c->pend_dbounds_max };
      memcpy(cur, db, 8U);
      cur += 8U;
   }
   if (fl & D3D12_GFX_PACK_HAS_VP1) {
      memcpy(cur, &c->pend_vp1, sizeof(D3D12_VIEWPORT));
      cur += sizeof(D3D12_VIEWPORT);
   }
   if (fl & D3D12_GFX_PACK_HAS_SC1) {
      memcpy(cur, &c->pend_sc1, sizeof(D3D12_RECT));
      cur += sizeof(D3D12_RECT);
   }
   if (nr > 0) {
      size_t rsz = (size_t)nr * sizeof(struct d3d12_w_root_batch_item);
      memcpy(cur, c->pend_roots, rsz);
      cur += rsz;
   }
   if (vbm != 0) {
      uint32_t m = vbm;
      while (m) {
         uint32_t s = (uint32_t)__builtin_ctz(m);
         m &= m - 1U;
         memcpy(cur, &c->pend_vbs[s], sizeof(D3D12_VERTEX_BUFFER_VIEW));
         cur += sizeof(D3D12_VERTEX_BUFFER_VIEW);
      }
   }
   if (fl & D3D12_GFX_PACK_HAS_IB) {
      memcpy(cur, &c->pend_ib, sizeof(c->pend_ib));
      cur += sizeof(c->pend_ib);
   }
   if (act_len > 0 && act_pay) {
      memcpy(cur, act_pay, act_len);
   }
}

static void cl_emit_comp_pack(struct px_cmd_list *c, uint16_t action,
                              const void *act_pay, uint32_t act_len) {
   uint16_t fl = (uint16_t)((c->cpend_flags & ~D3D12_COMP_PACK_DIRTY & ~D3D12_COMP_PACK_ACT_MASK) |
                            (action & D3D12_COMP_PACK_ACT_MASK));
   uint8_t nr = c->cpend_n_roots;
   c->cpend_flags = 0;
   c->cpend_n_roots = 0;

   uint32_t plen = (uint32_t)sizeof(struct d3d12_w_cl_comp_pack_hdr);
   if (fl & D3D12_COMP_PACK_HAS_RS)  plen += 8U;
   if (fl & D3D12_COMP_PACK_HAS_PSO) plen += 8U;
   plen += (uint32_t)nr * (uint32_t)sizeof(struct d3d12_w_root_batch_item);
   plen += act_len;

   uint8_t *p = (uint8_t *)cl_tape_alloc_raw(c, D3D12_OP_CL_COMP_DISPATCH_PACK, plen);
   if (!p) return;
   struct d3d12_w_cl_comp_pack_hdr *h = (struct d3d12_w_cl_comp_pack_hdr *)p;
   h->cl = c->remote;
   h->flags = fl;
   h->n_roots = nr;
   memset(h->_pad, 0, sizeof(h->_pad));
   uint8_t *cur = p + sizeof(*h);
   if (fl & D3D12_COMP_PACK_HAS_RS) {
      memcpy(cur, &c->cpend_comp_rs, 8U);
      cur += 8U;
   }
   if (fl & D3D12_COMP_PACK_HAS_PSO) {
      memcpy(cur, &c->cpend_pso, 8U);
      cur += 8U;
   }
   if (nr > 0) {
      size_t rsz = (size_t)nr * sizeof(struct d3d12_w_root_batch_item);
      memcpy(cur, c->cpend_roots, rsz);
      cur += rsz;
   }
   if (act_len > 0 && act_pay) {
      memcpy(cur, act_pay, act_len);
   }
}

static void cl_flush_pend_gfx(struct px_cmd_list *c) {
   if (c->pend_flags != 0)
      cl_emit_gfx_pack(c, D3D12_GFX_PACK_ACT_NONE, NULL, 0U);
}

static void cl_flush_pend_comp(struct px_cmd_list *c) {
   if (c->cpend_flags != 0)
      cl_emit_comp_pack(c, D3D12_COMP_PACK_ACT_NONE, NULL, 0U);
}

static inline void cl_prepare_comp_stage(struct px_cmd_list *c) {
   if (__builtin_expect(c->pend_flags != 0, 0)) {
      if ((c->pend_flags & ~(D3D12_GFX_PACK_HAS_PSO | D3D12_GFX_PACK_DIRTY)) == 0 &&
          c->pend_vb_mask == 0 && c->pend_n_roots == 0) {
         if (c->pend_flags & D3D12_GFX_PACK_HAS_PSO) {
            c->cpend_pso = c->pend_pso;
            c->cpend_flags |= (uint16_t)(D3D12_COMP_PACK_HAS_PSO | D3D12_COMP_PACK_DIRTY);
         }
         c->pend_flags = 0;
      } else {
         cl_flush_pend_gfx(c);
      }
   }
}

static inline void cl_prepare_gfx_stage(struct px_cmd_list *c) {
   if (__builtin_expect(c->cpend_flags != 0, 0))
      cl_flush_pend_comp(c);
}

static void *cl_tape_alloc(struct px_cmd_list *cl, uint32_t op, uint32_t len) {
   if (__builtin_expect(cl->pend_flags != 0, 0)) cl_flush_pend_gfx(cl);
   if (__builtin_expect(cl->cpend_flags != 0, 0)) cl_flush_pend_comp(cl);
   return cl_tape_alloc_raw(cl, op, len);
}

static void cl_emit_buf(struct px_cmd_list *cl, uint32_t op, const void *data, uint32_t len) {
   if (len <= 1024U * 1024U) {
      void *p = cl_tape_alloc(cl, op, len);
      if (p && len) memcpy(p, data, len);
   } else {
      cl_flush_tape(cl);
      vm_ring_drain(1U << cl->ring_slot);
      vm_rpc(op, data, len, NULL, 0, NULL, NULL);
   }
}

static HRESULT STDMETHODCALLTYPE cl_QI(ID3D12GraphicsCommandList10 *This, REFIID riid, void **ppv) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12CommandList) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList) || IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList1) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList2) || IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList3) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList4) || IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList5) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList6) || IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList7) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList8) || IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList9) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandList10)) {
      InterlockedIncrement(&c->ref); *ppv = &c->iface; return S_OK;
   }
   if (IsEqualGUID(riid, &IID_ID3D12GraphicsCommandListExt) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandListExt1) ||
       IsEqualGUID(riid, &IID_ID3D12GraphicsCommandListExt2)) {
      InterlockedIncrement(&c->ref); *ppv = &c->ext_iface; return S_OK;
   }
   log_unknown_iid("cl_QI", riid);
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE cl_AddRef(ID3D12GraphicsCommandList10 *This) { return (ULONG)InterlockedIncrement(&((struct px_cmd_list *)This)->ref); }
static ULONG STDMETHODCALLTYPE cl_Release(ID3D12GraphicsCommandList10 *This) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   ULONG r = (ULONG)InterlockedDecrement(&c->ref);
   if (r == 0) {
      priv_data_cleanup(c);
      if (c->is_open) {
         /* Never flush half-recorded commands of an abandoned un-closed command list! */
         c->pend_flags = 0;
         c->pend_vb_mask = 0;
         c->pend_n_roots = 0;
         c->cpend_flags = 0;
         c->cpend_n_roots = 0;
         c->tape_len = 0;
         c->tape_last_off = 0;
         c->is_open = false;
      } else {
         cl_flush_tape(c);
      }
      if (is_multiring()) {
         struct d3d12_w_release_req rq = { c->remote, 0, 0 };
         vm_ring_write_wait(c->ring_slot, D3D12_OP_RELEASE_OBJ, &rq, sizeof(rq), 1U << D3D12_CTRL_RING_SLOT);
      } else {
         if (g_sync_mode != 2) vm_ring_drain(1U << c->ring_slot);
         vm_release_guest_obj(c->remote, 0);
      }
      if (c->cur_alloc) {
         ID3D12CommandAllocator_Release(&c->cur_alloc->iface);
         c->cur_alloc = NULL;
      }
      free(c->tape);
      if (c->dev) ID3D12Device14_Release(&c->dev->iface);
      free(c);
   }
   return r;
}
static HRESULT STDMETHODCALLTYPE cl_GetDevice(ID3D12GraphicsCommandList10 *This, REFIID riid, void **ppv) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   return c->dev ? ID3D12Device14_QueryInterface(&c->dev->iface, riid, ppv) : E_FAIL;
}
static D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE cl_GetType(ID3D12GraphicsCommandList10 *This) { return ((struct px_cmd_list *)This)->type; }
static HRESULT STDMETHODCALLTYPE cl_Close(ID3D12GraphicsCommandList10 *This) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_close *a = cl_tape_alloc(c, D3D12_OP_CL_CLOSE, sizeof(*a));
   if (a) a->cl = c->remote;
   cl_flush_tape(c);
   c->is_open = false;
   if (c->cur_alloc) {
      ID3D12CommandAllocator_Release(&c->cur_alloc->iface);
      c->cur_alloc = NULL;
   }
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE cl_Reset(ID3D12GraphicsCommandList10 *This, ID3D12CommandAllocator *al, ID3D12PipelineState *pso) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct px_cmd_alloc *pa = (struct px_cmd_alloc *)al;
   uint64_t pso_h = pso ? ((struct px_simple_obj *)pso)->remote : 0ULL;
   if (pa) ID3D12CommandAllocator_AddRef(al);
   if (c->cur_alloc) ID3D12CommandAllocator_Release(&c->cur_alloc->iface);
   c->cur_alloc = pa;
   c->is_open = true;
   c->pend_flags = 0;
   c->pend_vb_mask = 0;
   c->pend_n_roots = 0;
   c->cpend_flags = 0;
   c->cpend_n_roots = 0;
   cl_reset_tracked_state(c, pso_h);
   if (pa) InterlockedExchange(&pa->dirty_on_ring, 1);
   if (g_sync_mode != 2 && pa) {
      if (pa->ring_slot != c->ring_slot) {
         cl_flush_tape(c);
         if (is_multiring()) c->pending_wait_mask |= (1U << c->ring_slot);
         else vm_ring_drain(1U << c->ring_slot);
         c->ring_slot = pa->ring_slot;
      }
      if (is_multiring()) InterlockedOr(&pa->used_slot_mask, (LONG)(1U << pa->ring_slot));
   }
   struct d3d12_w_cl_reset *a = cl_tape_alloc(c, D3D12_OP_CL_RESET, sizeof(*a));
   if (a) { a->cl = c->remote; a->alloc = pa ? pa->remote : 0; a->pso = pso_h; }
   return S_OK;
}
static void STDMETHODCALLTYPE cl_ClearState(ID3D12GraphicsCommandList10 *This, ID3D12PipelineState *pso) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint64_t pso_h = pso ? ((struct px_simple_obj *)pso)->remote : 0ULL;
   c->pend_flags = 0;
   c->pend_vb_mask = 0;
   c->pend_n_roots = 0;
   c->cpend_flags = 0;
   c->cpend_n_roots = 0;
   cl_reset_tracked_state(c, pso_h);
   struct d3d12_w_cl_set_obj *a = cl_tape_alloc(c, D3D12_OP_CL_CLEAR_STATE, sizeof(*a));
   if (a) { a->cl = c->remote; a->obj = pso_h; }
}
static void STDMETHODCALLTYPE cl_DrawInstanced(ID3D12GraphicsCommandList10 *This, UINT vc, UINT ic, UINT sv, UINT si) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (c->cur_dsv_slot >= 0) c->dsv_vps[(unsigned)c->cur_dsv_slot].draws++;
   cl_prepare_gfx_stage(c);
   if (c->pend_flags != 0) {
      struct d3d12_w_gfx_pack_draw_inst di = { vc, ic, sv, si };
      cl_emit_gfx_pack(c, D3D12_GFX_PACK_ACT_DRAW_INST, &di, sizeof(di));
      return;
   }
   struct d3d12_w_cl_draw_inst *a = cl_tape_alloc_raw(c, D3D12_OP_CL_DRAW_INST, sizeof(*a));
   if (a) { a->cl = c->remote; a->vtx_cnt = vc; a->inst_cnt = ic; a->start_vtx = sv; a->start_inst = si; }
}
static bool cl_tape_ensure_extra(struct px_cmd_list *c, uint32_t extra);

static void STDMETHODCALLTYPE cl_DrawIndexedInstanced(ID3D12GraphicsCommandList10 *This, UINT ic, UINT instc, UINT si, INT bv, UINT sinst) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (c->cur_dsv_slot >= 0) c->dsv_vps[(unsigned)c->cur_dsv_slot].draws++;
   cl_prepare_gfx_stage(c);
   if (c->pend_flags != 0) {
      struct d3d12_w_gfx_pack_draw_idx dx = { ic, instc, si, bv, sinst, 0 };
      cl_emit_gfx_pack(c, D3D12_GFX_PACK_ACT_DRAW_IDX, &dx, sizeof(dx));
      return;
   }
   if (c->tape && c->tape_len >= sizeof(struct px_ring_rec) && c->tape_last_off < c->tape_len) {
      struct px_ring_rec *rec = (struct px_ring_rec *)(c->tape + c->tape_last_off);
      if (c->tape_last_off + rec->rec_size == c->tape_len) {
         if (rec->opcode == D3D12_OP_CL_DRAW_IDX_BATCH &&
             rec->payload_len >= sizeof(struct d3d12_w_cl_draw_idx_batch_hdr)) {
            struct d3d12_w_cl_draw_idx_batch_hdr *bh = (struct d3d12_w_cl_draw_idx_batch_hdr *)(rec + 1);
            const uint32_t isz = (uint32_t)sizeof(struct d3d12_w_gfx_pack_draw_idx);
            if (bh->count < D3D12_CL_ACTION_BATCH_MAX && c->tape_len + isz <= 131072U &&
                cl_tape_ensure_extra(c, isz)) {
               rec = (struct px_ring_rec *)(c->tape + c->tape_last_off);
               bh = (struct d3d12_w_cl_draw_idx_batch_hdr *)(rec + 1);
               struct d3d12_w_gfx_pack_draw_idx *it = (struct d3d12_w_gfx_pack_draw_idx *)(bh + 1);
               struct d3d12_w_gfx_pack_draw_idx *ni = &it[bh->count++];
               ni->idx_cnt = ic; ni->inst_cnt = instc; ni->start_idx = si;
               ni->base_vtx = bv; ni->start_inst = sinst; ni->_pad = 0;
               rec->payload_len += isz;
               rec->rec_size += isz;
               c->tape_len += isz;
               return;
            }
         } else if (rec->opcode == D3D12_OP_CL_DRAW_IDX_INST &&
                    rec->payload_len >= sizeof(struct d3d12_w_cl_draw_idx)) {
            const uint32_t npsz = (uint32_t)(sizeof(struct d3d12_w_cl_draw_idx_batch_hdr) +
                                             2U * sizeof(struct d3d12_w_gfx_pack_draw_idx));
            const uint32_t nrsz = (uint32_t)((sizeof(struct px_ring_rec) + npsz + 7U) & ~7U);
            uint32_t extra = nrsz - rec->rec_size;
            if (c->tape_len + extra <= 131072U && cl_tape_ensure_extra(c, extra)) {
               rec = (struct px_ring_rec *)(c->tape + c->tape_last_off);
               struct d3d12_w_cl_draw_idx old;
               memcpy(&old, rec + 1, sizeof(old));
               rec->opcode = D3D12_OP_CL_DRAW_IDX_BATCH;
               rec->payload_len = npsz;
               rec->rec_size = nrsz;
               struct d3d12_w_cl_draw_idx_batch_hdr *bh = (struct d3d12_w_cl_draw_idx_batch_hdr *)(rec + 1);
               bh->cl = old.cl; bh->count = 2U; bh->_pad = 0;
               struct d3d12_w_gfx_pack_draw_idx *it = (struct d3d12_w_gfx_pack_draw_idx *)(bh + 1);
               it[0].idx_cnt = old.idx_cnt; it[0].inst_cnt = old.inst_cnt; it[0].start_idx = old.start_idx;
               it[0].base_vtx = old.base_vtx; it[0].start_inst = old.start_inst; it[0]._pad = 0;
               it[1].idx_cnt = ic; it[1].inst_cnt = instc; it[1].start_idx = si;
               it[1].base_vtx = bv; it[1].start_inst = sinst; it[1]._pad = 0;
               c->tape_len = c->tape_last_off + nrsz;
               return;
            }
         }
      }
   }
   struct d3d12_w_cl_draw_idx *a = cl_tape_alloc_raw(c, D3D12_OP_CL_DRAW_IDX_INST, sizeof(*a));
   if (a) { a->cl = c->remote; a->idx_cnt = ic; a->inst_cnt = instc; a->start_idx = si; a->base_vtx = bv; a->start_inst = sinst; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_Dispatch(ID3D12GraphicsCommandList10 *This, UINT x, UINT y, UINT z) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   cl_prepare_comp_stage(c);
   if (c->cpend_flags != 0) {
      struct d3d12_w_comp_pack_dispatch dp = { x, y, z, 0U };
      cl_emit_comp_pack(c, D3D12_COMP_PACK_ACT_DISPATCH, &dp, sizeof(dp));
      return;
   }
   struct d3d12_w_cl_dispatch *a = cl_tape_alloc_raw(c, D3D12_OP_CL_DISPATCH, sizeof(*a));
   if (a) { a->cl = c->remote; a->x = x; a->y = y; a->z = z; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_CopyBufferRegion(ID3D12GraphicsCommandList10 *This, ID3D12Resource *dst, UINT64 doff, ID3D12Resource *src, UINT64 soff, UINT64 bytes) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_copy_buf *a = cl_tape_alloc(c, D3D12_OP_CL_COPY_BUF_REG, sizeof(*a));
   if (a) { a->cl = c->remote; a->dst = get_res_remote(dst); a->dst_off = doff; a->src = get_res_remote(src); a->src_off = soff; a->num_bytes = bytes; }
}
static void pack_tex_loc(const D3D12_TEXTURE_COPY_LOCATION *s, struct d3d12_w_tex_copy_loc *w) {
   memset(w, 0, sizeof(*w));
   w->res_handle = get_res_remote(s->pResource);
   w->type = (uint32_t)s->Type;
   if (s->Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) {
      w->subresource = s->SubresourceIndex;
   } else {
      w->fp_offset = s->PlacedFootprint.Offset;
      w->fp_format = (uint32_t)s->PlacedFootprint.Footprint.Format;
      w->fp_width = s->PlacedFootprint.Footprint.Width;
      w->fp_height = s->PlacedFootprint.Footprint.Height;
      w->fp_depth = s->PlacedFootprint.Footprint.Depth;
      w->fp_row_pitch = s->PlacedFootprint.Footprint.RowPitch;
   }
}
static void STDMETHODCALLTYPE cl_CopyTextureRegion(ID3D12GraphicsCommandList10 *This, const D3D12_TEXTURE_COPY_LOCATION *dst, UINT dx, UINT dy, UINT dz, const D3D12_TEXTURE_COPY_LOCATION *src, const D3D12_BOX *box) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_copy_tex *a = cl_tape_alloc(c, D3D12_OP_CL_COPY_TEX_REG, sizeof(*a));
   if (!a) return;
   memset(a, 0, sizeof(*a));
   a->cl = c->remote; pack_tex_loc(dst, &a->dst); a->dst_x = dx; a->dst_y = dy; a->dst_z = dz; pack_tex_loc(src, &a->src);
   if (box) { a->has_box = 1; a->box_left = box->left; a->box_top = box->top; a->box_front = box->front; a->box_right = box->right; a->box_bottom = box->bottom; a->box_back = box->back; }
}
static void STDMETHODCALLTYPE cl_CopyResource(ID3D12GraphicsCommandList10 *This, ID3D12Resource *dst, ID3D12Resource *src) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_copy_res *a = cl_tape_alloc(c, D3D12_OP_CL_COPY_RES, sizeof(*a));
   if (a) { a->cl = c->remote; a->dst = get_res_remote(dst); a->src = get_res_remote(src); }
}
static void STDMETHODCALLTYPE cl_CopyTiles(ID3D12GraphicsCommandList10 *This, ID3D12Resource *tres, const D3D12_TILED_RESOURCE_COORDINATE *tc, const D3D12_TILE_REGION_SIZE *trs, ID3D12Resource *buf, UINT64 boff, D3D12_TILE_COPY_FLAGS fl) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_wbuf wb; wbuf_init(&wb, 128);
   wbuf_u64(&wb, c->remote); wbuf_u64(&wb, get_res_remote(tres));
   wbuf_bytes(&wb, tc, sizeof(*tc)); wbuf_bytes(&wb, trs, sizeof(*trs));
   wbuf_u64(&wb, get_res_remote(buf)); wbuf_u64(&wb, boff); wbuf_u32(&wb, (uint32_t)fl);
   cl_emit_buf(c, D3D12_OP_CL_COPY_TILES, wb.data, (uint32_t)wb.len);
   wbuf_free(&wb);
}
static void STDMETHODCALLTYPE cl_ResolveSubresource(ID3D12GraphicsCommandList10 *This, ID3D12Resource *dst, UINT dsub, ID3D12Resource *src, UINT ssub, DXGI_FORMAT fmt) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_resolve_subres *a = cl_tape_alloc(c, D3D12_OP_CL_RESOLVE_SUBRES, sizeof(*a));
   if (a) { a->cl = c->remote; a->dst_res = get_res_remote(dst); a->src_res = get_res_remote(src); a->dst_sub = dsub; a->src_sub = ssub; a->format = (uint32_t)fmt; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_IASetPrimitiveTopology(ID3D12GraphicsCommandList10 *This, D3D12_PRIMITIVE_TOPOLOGY topo) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t tp = (uint32_t)topo;
   if (c->cur_topo_valid && c->cur_topo == tp) return;
   c->cur_topo = tp;
   c->cur_topo_valid = true;
   if (cl_can_fuse_gfx(c)) {
      cl_prepare_gfx_stage(c);
      c->pend_topo = tp;
      c->pend_flags |= (uint16_t)(D3D12_GFX_PACK_HAS_TOPO | D3D12_GFX_PACK_DIRTY);
      return;
   }
   struct d3d12_w_cl_set_u32 *a = cl_tape_alloc(c, D3D12_OP_CL_IA_SET_TOPO, sizeof(*a));
   if (a) { a->cl = c->remote; a->val = tp; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_RSSetViewports(ID3D12GraphicsCommandList10 *This, UINT n, const D3D12_VIEWPORT *vps) {
   if (n == 0 || !vps) return;
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->cur_vp0 = vps[0];
   c->cur_vp0_valid = true;
   cl_update_dsv_vp_slot(c);
   if (n == 1U) {
      if (c->cur_vp1_valid && memcmp(&c->cur_vp1, vps, sizeof(D3D12_VIEWPORT)) == 0) return;
      c->cur_vp1 = vps[0];
      c->cur_vp1_valid = true;
      if (c->type == D3D12_COMMAND_LIST_TYPE_DIRECT) {
         cl_prepare_gfx_stage(c);
         c->pend_vp1 = vps[0];
         c->pend_flags |= (uint16_t)(D3D12_GFX_PACK_HAS_VP1 | D3D12_GFX_PACK_DIRTY);
         return;
      }
   } else {
      c->cur_vp1_valid = false;
   }
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_viewports) + (size_t)n * sizeof(D3D12_VIEWPORT));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_RS_SET_VIEWPORTS, sz);
   if (!p) return;
   struct d3d12_w_cl_viewports *a = (struct d3d12_w_cl_viewports *)p;
   a->cl = c->remote; a->count = n; a->_pad = 0;
   memcpy(p + sizeof(*a), vps, (size_t)n * sizeof(D3D12_VIEWPORT));
}
static void STDMETHODCALLTYPE cl_RSSetScissorRects(ID3D12GraphicsCommandList10 *This, UINT n, const D3D12_RECT *rs) {
   if (n == 0 || !rs) return;
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (n == 1U) {
      if (c->cur_sc1_valid && memcmp(&c->cur_sc1, rs, sizeof(D3D12_RECT)) == 0) return;
      c->cur_sc1 = rs[0];
      c->cur_sc1_valid = true;
      if (c->type == D3D12_COMMAND_LIST_TYPE_DIRECT) {
         cl_prepare_gfx_stage(c);
         c->pend_sc1 = rs[0];
         c->pend_flags |= (uint16_t)(D3D12_GFX_PACK_HAS_SC1 | D3D12_GFX_PACK_DIRTY);
         return;
      }
   } else {
      c->cur_sc1_valid = false;
   }
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_scissors) + (size_t)n * sizeof(D3D12_RECT));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_RS_SET_SCISSORS, sz);
   if (!p) return;
   struct d3d12_w_cl_scissors *a = (struct d3d12_w_cl_scissors *)p;
   a->cl = c->remote; a->count = n; a->_pad = 0;
   memcpy(p + sizeof(*a), rs, (size_t)n * sizeof(D3D12_RECT));
}
static void STDMETHODCALLTYPE cl_OMSetBlendFactor(ID3D12GraphicsCommandList10 *This, const FLOAT f[4]) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_OM_BLEND_FACTOR, 24U);
   if (!p) return;
   static const FLOAT zeros[4] = { 0, 0, 0, 0 };
   memcpy(p, &c->remote, 8); memcpy(p + 8, f ? f : zeros, 16);
}
static void STDMETHODCALLTYPE cl_OMSetStencilRef(ID3D12GraphicsCommandList10 *This, UINT ref) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (c->cur_stencil_valid && c->cur_stencil_ref == ref) return;
   c->cur_stencil_ref = ref;
   c->cur_stencil_valid = true;
   if (cl_can_fuse_gfx(c)) {
      cl_prepare_gfx_stage(c);
      c->pend_stencil_ref = ref;
      c->pend_flags |= (uint16_t)(D3D12_GFX_PACK_HAS_STENCIL | D3D12_GFX_PACK_DIRTY);
      return;
   }
   struct d3d12_w_cl_set_u32 *a = cl_tape_alloc(c, D3D12_OP_CL_OM_STENCIL_REF, sizeof(*a));
   if (a) { a->cl = c->remote; a->val = ref; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_SetPipelineState(ID3D12GraphicsCommandList10 *This, ID3D12PipelineState *pso) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint64_t pso_h = pso ? ((struct px_simple_obj *)pso)->remote : 0ULL;
   if (pso_h != 0ULL && c->cur_pso == pso_h) return;
   c->cur_pso = pso_h;
   if (c->type == D3D12_COMMAND_LIST_TYPE_COMPUTE || (c->cpend_flags != 0 && c->pend_flags == 0)) {
      c->cpend_pso = pso_h;
      c->cpend_flags |= (uint16_t)(D3D12_COMP_PACK_HAS_PSO | D3D12_COMP_PACK_DIRTY);
      return;
   }
   if (cl_can_fuse_gfx(c)) {
      cl_prepare_gfx_stage(c);
      c->pend_pso = pso_h;
      c->pend_flags |= (uint16_t)(D3D12_GFX_PACK_HAS_PSO | D3D12_GFX_PACK_DIRTY);
      return;
   }
   struct d3d12_w_cl_set_obj *a = cl_tape_alloc(c, D3D12_OP_CL_SET_PSO, sizeof(*a));
   if (a) { a->cl = c->remote; a->obj = pso_h; }
}
static void STDMETHODCALLTYPE cl_ResourceBarrier(ID3D12GraphicsCommandList10 *This, UINT n, const D3D12_RESOURCE_BARRIER *bs) {
   if (n == 0 || !bs) return;
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_barrier) + (size_t)n * sizeof(struct d3d12_w_barrier_item));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_BARRIER, sz);
   if (!p) return;
   struct d3d12_w_cl_barrier *a = (struct d3d12_w_cl_barrier *)p;
   a->cl = c->remote; a->count = n; a->_pad = 0;
   struct d3d12_w_barrier_item *dst = (struct d3d12_w_barrier_item *)(p + sizeof(*a));
   for (UINT i = 0; i < n; i++) {
      memset(&dst[i], 0, sizeof(dst[i]));
      dst[i].type = (uint32_t)bs[i].Type; dst[i].flags = (uint32_t)bs[i].Flags;
      if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
         dst[i].res0 = get_res_remote(bs[i].Transition.pResource);
         dst[i].subresource = bs[i].Transition.Subresource;
         dst[i].state_before = (uint32_t)bs[i].Transition.StateBefore;
         dst[i].state_after = (uint32_t)bs[i].Transition.StateAfter;
      } else if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING) {
         dst[i].res0 = get_res_remote(bs[i].Aliasing.pResourceBefore);
         dst[i].res1 = get_res_remote(bs[i].Aliasing.pResourceAfter);
      } else {
         dst[i].res0 = get_res_remote(bs[i].UAV.pResource);
      }
   }
}
static void STDMETHODCALLTYPE cl_ExecuteBundle(ID3D12GraphicsCommandList10 *This, ID3D12GraphicsCommandList *b) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct px_cmd_list *bc = (struct px_cmd_list *)b;
   if (bc) { cl_flush_tape(bc); vm_ring_drain(1U << bc->ring_slot); }
   cl_reset_tracked_state(c, 0ULL);
   struct d3d12_w_cl_set_obj *a = cl_tape_alloc(c, D3D12_OP_CL_EXEC_BUNDLE, sizeof(*a));
   if (a) { a->cl = c->remote; a->obj = bc ? bc->remote : 0; }
}
static void STDMETHODCALLTYPE cl_SetDescriptorHeaps(ID3D12GraphicsCommandList10 *This, UINT n, ID3D12DescriptorHeap *const *hs) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_set_heaps *a = cl_tape_alloc(c, D3D12_OP_CL_SET_DESC_HEAPS, sizeof(*a));
   if (!a) return;
   memset(a, 0, sizeof(*a));
   a->cl = c->remote; a->count = n <= 2U ? n : 2U;
   for (UINT i = 0; i < a->count && hs; i++) a->heaps[i] = hs[i] ? ((struct px_desc_heap *)hs[i])->remote : 0;
}
static void STDMETHODCALLTYPE cl_SetComputeRootSignature(ID3D12GraphicsCommandList10 *This, ID3D12RootSignature *rs) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->in_gfx_pipe = false;
   uint64_t rs_h = get_rs_remote(rs);
   if (rs_h != 0ULL && c->cur_comp_rs == rs_h) return;
   c->cur_comp_rs = rs_h;
   if (cl_can_fuse_comp(c)) {
      cl_prepare_comp_stage(c);
      if (c->cpend_n_roots > 0) cl_flush_pend_comp(c);
      c->cpend_comp_rs = rs_h;
      c->cpend_flags |= (uint16_t)(D3D12_COMP_PACK_HAS_RS | D3D12_COMP_PACK_DIRTY);
      return;
   }
   struct d3d12_w_cl_set_obj *a = cl_tape_alloc(c, D3D12_OP_CL_SET_COMP_RS, sizeof(*a));
   if (a) { a->cl = c->remote; a->obj = rs_h; }
}
static void STDMETHODCALLTYPE cl_SetGraphicsRootSignature(ID3D12GraphicsCommandList10 *This, ID3D12RootSignature *rs) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->in_gfx_pipe = true;
   uint64_t rs_h = get_rs_remote(rs);
   if (rs_h != 0ULL && c->cur_gfx_rs == rs_h) return;
   c->cur_gfx_rs = rs_h;
   if (cl_can_fuse_gfx(c)) {
      cl_prepare_gfx_stage(c);
      if (c->pend_n_roots > 0) cl_flush_pend_gfx(c);
      c->pend_gfx_rs = rs_h;
      c->pend_flags |= (uint16_t)(D3D12_GFX_PACK_HAS_RS | D3D12_GFX_PACK_DIRTY);
      return;
   }
   struct d3d12_w_cl_set_obj *a = cl_tape_alloc(c, D3D12_OP_CL_SET_GFX_RS, sizeof(*a));
   if (a) { a->cl = c->remote; a->obj = rs_h; }
}
static inline void cl_stage_gfx_root_item(struct px_cmd_list *c, UINT idx, uint16_t kind,
                                          uint16_t pad, uint64_t val) {
   cl_prepare_gfx_stage(c);
   if (c->pend_n_roots >= D3D12_ROOT_BATCH_MAX)
      cl_flush_pend_gfx(c);
   struct d3d12_w_root_batch_item *it = &c->pend_roots[c->pend_n_roots++];
   it->root_idx = idx;
   it->kind = kind;
   it->_pad = pad;
   it->val = val;
   c->pend_flags |= D3D12_GFX_PACK_DIRTY;
}
static inline void cl_stage_comp_root_item(struct px_cmd_list *c, UINT idx, uint16_t kind,
                                           uint16_t pad, uint64_t val) {
   cl_prepare_comp_stage(c);
   if (c->cpend_n_roots >= D3D12_ROOT_BATCH_MAX)
      cl_flush_pend_comp(c);
   struct d3d12_w_root_batch_item *it = &c->cpend_roots[c->cpend_n_roots++];
   it->root_idx = idx;
   it->kind = kind;
   it->_pad = pad;
   it->val = val;
   c->cpend_flags |= D3D12_COMP_PACK_DIRTY;
}
static inline bool cl_tape_ensure_extra(struct px_cmd_list *c, uint32_t extra) {
   if (c->tape_len + extra <= c->tape_cap) return true;
   uint32_t ncap = c->tape_cap ? c->tape_cap * 2U : 65536U;
   while (ncap < c->tape_len + extra) ncap *= 2U;
   uint8_t *nb = realloc(c->tape, ncap);
   if (!nb) return false;
   c->tape = nb;
   c->tape_cap = ncap;
   return true;
}
static void cl_emit_root_u64(struct px_cmd_list *c, bool is_comp, uint32_t single_op,
                             uint16_t kind, UINT idx, uint64_t val) {
   if (!is_comp && cl_can_fuse_gfx(c)) {
      cl_stage_gfx_root_item(c, idx, kind, 0U, val);
      return;
   }
   if (is_comp && cl_can_fuse_comp(c)) {
      cl_stage_comp_root_item(c, idx, kind, 0U, val);
      return;
   }
   struct d3d12_w_cl_root_u64 *a = cl_tape_alloc(c, single_op, sizeof(*a));
   if (a) { a->cl = c->remote; a->root_idx = idx; a->_pad = 0; a->val = val; }
}
static void STDMETHODCALLTYPE cl_SetComputeRootDescTable(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_DESCRIPTOR_HANDLE h) {
   cl_emit_root_u64((struct px_cmd_list *)This, true, D3D12_OP_CL_SET_COMP_TABLE, D3D12_ROOT_KIND_TABLE, idx, h.ptr);
}
static void STDMETHODCALLTYPE cl_SetGraphicsRootDescTable(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_DESCRIPTOR_HANDLE h) {
   cl_emit_root_u64((struct px_cmd_list *)This, false, D3D12_OP_CL_SET_GFX_TABLE, D3D12_ROOT_KIND_TABLE, idx, h.ptr);
}
static void STDMETHODCALLTYPE cl_SetComputeRoot32C(ID3D12GraphicsCommandList10 *This, UINT idx, UINT v, UINT off) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (off <= 0xFFFFU && cl_can_fuse_comp(c)) {
      cl_stage_comp_root_item(c, idx, D3D12_ROOT_KIND_32C, (uint16_t)off, (uint64_t)v);
      return;
   }
   struct d3d12_w_cl_root_32c *a = cl_tape_alloc(c, D3D12_OP_CL_SET_COMP_32C, sizeof(*a));
   if (a) { a->cl = c->remote; a->root_idx = idx; a->src_data = v; a->dst_off = off; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_SetGraphicsRoot32C(ID3D12GraphicsCommandList10 *This, UINT idx, UINT v, UINT off) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (off <= 0xFFFFU && cl_can_fuse_gfx(c)) {
      cl_stage_gfx_root_item(c, idx, D3D12_ROOT_KIND_32C, (uint16_t)off, (uint64_t)v);
      return;
   }
   struct d3d12_w_cl_root_32c *a = cl_tape_alloc(c, D3D12_OP_CL_SET_GFX_32C, sizeof(*a));
   if (a) { a->cl = c->remote; a->root_idx = idx; a->src_data = v; a->dst_off = off; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_SetComputeRoot32Cs(ID3D12GraphicsCommandList10 *This, UINT idx, UINT n, const void *d, UINT off) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (n > 0 && n <= 16U && d && off + n <= 0xFFFFU && cl_can_fuse_comp(c)) {
      cl_prepare_comp_stage(c);
      uint32_t need = (n + 1U) >> 1;
      if ((uint32_t)c->cpend_n_roots + need > D3D12_ROOT_BATCH_MAX)
         cl_flush_pend_comp(c);
      const uint32_t *u = (const uint32_t *)d;
      UINT i = 0;
      while (i + 2U <= n) {
         uint64_t pair = (uint64_t)u[i] | ((uint64_t)u[i + 1U] << 32);
         cl_stage_comp_root_item(c, idx, D3D12_ROOT_KIND_32C2, (uint16_t)(off + i), pair);
         i += 2U;
      }
      if (i < n)
         cl_stage_comp_root_item(c, idx, D3D12_ROOT_KIND_32C, (uint16_t)(off + i), (uint64_t)u[i]);
      return;
   }
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_root_32cs) + (size_t)n * 4U);
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_SET_COMP_32CS, sz);
   if (!p) return;
   struct d3d12_w_cl_root_32cs *a = (struct d3d12_w_cl_root_32cs *)p;
   a->cl = c->remote; a->root_idx = idx; a->num_vals = n; a->dst_off = off; a->_pad = 0;
   if (n && d) memcpy(p + sizeof(*a), d, (size_t)n * 4U);
}
static void STDMETHODCALLTYPE cl_SetGraphicsRoot32Cs(ID3D12GraphicsCommandList10 *This, UINT idx, UINT n, const void *d, UINT off) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (n > 0 && n <= 16U && d && off + n <= 0xFFFFU && cl_can_fuse_gfx(c)) {
      uint32_t need = (n + 1U) >> 1;
      if ((uint32_t)c->pend_n_roots + need > D3D12_ROOT_BATCH_MAX)
         cl_flush_pend_gfx(c);
      const uint32_t *u = (const uint32_t *)d;
      UINT i = 0;
      while (i + 2U <= n) {
         uint64_t pair = (uint64_t)u[i] | ((uint64_t)u[i + 1U] << 32);
         cl_stage_gfx_root_item(c, idx, D3D12_ROOT_KIND_32C2, (uint16_t)(off + i), pair);
         i += 2U;
      }
      if (i < n)
         cl_stage_gfx_root_item(c, idx, D3D12_ROOT_KIND_32C, (uint16_t)(off + i), (uint64_t)u[i]);
      return;
   }
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_root_32cs) + (size_t)n * 4U);
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_SET_GFX_32CS, sz);
   if (!p) return;
   struct d3d12_w_cl_root_32cs *a = (struct d3d12_w_cl_root_32cs *)p;
   a->cl = c->remote; a->root_idx = idx; a->num_vals = n; a->dst_off = off; a->_pad = 0;
   if (n && d) memcpy(p + sizeof(*a), d, (size_t)n * 4U);
}
static void STDMETHODCALLTYPE cl_SetComputeRootCBV(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) {
   cl_emit_root_u64((struct px_cmd_list *)This, true, D3D12_OP_CL_SET_COMP_CBV, D3D12_ROOT_KIND_CBV, idx, va);
}
static void STDMETHODCALLTYPE cl_SetGraphicsRootCBV(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) {
   cl_emit_root_u64((struct px_cmd_list *)This, false, D3D12_OP_CL_SET_GFX_CBV, D3D12_ROOT_KIND_CBV, idx, va);
}
static void STDMETHODCALLTYPE cl_SetComputeRootSRV(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) {
   cl_emit_root_u64((struct px_cmd_list *)This, true, D3D12_OP_CL_SET_COMP_SRV, D3D12_ROOT_KIND_SRV, idx, va);
}
static void STDMETHODCALLTYPE cl_SetGraphicsRootSRV(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) {
   cl_emit_root_u64((struct px_cmd_list *)This, false, D3D12_OP_CL_SET_GFX_SRV, D3D12_ROOT_KIND_SRV, idx, va);
}
static void STDMETHODCALLTYPE cl_SetComputeRootUAV(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) {
   cl_emit_root_u64((struct px_cmd_list *)This, true, D3D12_OP_CL_SET_COMP_UAV, D3D12_ROOT_KIND_UAV, idx, va);
}
static void STDMETHODCALLTYPE cl_SetGraphicsRootUAV(ID3D12GraphicsCommandList10 *This, UINT idx, D3D12_GPU_VIRTUAL_ADDRESS va) {
   cl_emit_root_u64((struct px_cmd_list *)This, false, D3D12_OP_CL_SET_GFX_UAV, D3D12_ROOT_KIND_UAV, idx, va);
}
static void STDMETHODCALLTYPE cl_IASetIndexBuffer(ID3D12GraphicsCommandList10 *This, const D3D12_INDEX_BUFFER_VIEW *ib) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (cl_can_fuse_gfx(c)) {
      cl_prepare_gfx_stage(c);
      if (ib && ib->SizeInBytes) {
         c->pend_ib.buf_loc = ib->BufferLocation;
         c->pend_ib.size_bytes = ib->SizeInBytes;
         c->pend_ib.format = (uint32_t)ib->Format;
         c->pend_flags = (uint16_t)((c->pend_flags & ~D3D12_GFX_PACK_NULL_IB) |
                                    D3D12_GFX_PACK_HAS_IB | D3D12_GFX_PACK_DIRTY);
      } else {
         c->pend_flags = (uint16_t)((c->pend_flags & ~D3D12_GFX_PACK_HAS_IB) |
                                    D3D12_GFX_PACK_NULL_IB | D3D12_GFX_PACK_DIRTY);
      }
      return;
   }
   struct d3d12_w_cl_ia_ib *a = cl_tape_alloc(c, D3D12_OP_CL_IA_SET_IB, sizeof(*a));
   if (!a) return;
   a->cl = c->remote; a->buf_loc = ib ? ib->BufferLocation : 0; a->size_bytes = ib ? ib->SizeInBytes : 0; a->format = ib ? (uint32_t)ib->Format : 0;
}
static void STDMETHODCALLTYPE cl_IASetVertexBuffers(ID3D12GraphicsCommandList10 *This, UINT slot, UINT n, const D3D12_VERTEX_BUFFER_VIEW *vbs) {
   if (n == 0 || !vbs) return;
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (cl_can_fuse_gfx(c) && slot + n <= D3D12_GFX_PACK_MAX_VBS) {
      cl_prepare_gfx_stage(c);
      memcpy(&c->pend_vbs[slot], vbs, (size_t)n * sizeof(D3D12_VERTEX_BUFFER_VIEW));
      c->pend_vb_mask |= (uint16_t)(((1U << n) - 1U) << slot);
      c->pend_flags |= D3D12_GFX_PACK_DIRTY;
      return;
   }
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_ia_vbs) + (size_t)n * sizeof(D3D12_VERTEX_BUFFER_VIEW));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_IA_SET_VBS, sz);
   if (!p) return;
   struct d3d12_w_cl_ia_vbs *a = (struct d3d12_w_cl_ia_vbs *)p;
   a->cl = c->remote; a->start_slot = slot; a->num_views = n;
   memcpy(p + sizeof(*a), vbs, (size_t)n * sizeof(D3D12_VERTEX_BUFFER_VIEW));
}
static void STDMETHODCALLTYPE cl_SOSetTargets(ID3D12GraphicsCommandList10 *This, UINT slot, UINT n, const D3D12_STREAM_OUTPUT_BUFFER_VIEW *vs) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_so_targets) + (vs ? (size_t)n * sizeof(D3D12_STREAM_OUTPUT_BUFFER_VIEW) : 0));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_SO_SET_TARGETS, sz);
   if (!p) return;
   struct d3d12_w_cl_so_targets *a = (struct d3d12_w_cl_so_targets *)p;
   a->cl = c->remote; a->start_slot = slot; a->num_views = vs ? n : 0;
   if (vs && n) memcpy(p + sizeof(*a), vs, (size_t)n * sizeof(D3D12_STREAM_OUTPUT_BUFFER_VIEW));
}
static void STDMETHODCALLTYPE cl_OMSetRenderTargets(ID3D12GraphicsCommandList10 *This, UINT n, const D3D12_CPU_DESCRIPTOR_HANDLE *rtvs, BOOL single, const D3D12_CPU_DESCRIPTOR_HANDLE *dsv) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->cur_has_dsv = (dsv != NULL && dsv->ptr != 0ULL);
   cl_update_dsv_vp_slot(c);
   struct d3d12_w_cl_om_rts *a = cl_tape_alloc(c, D3D12_OP_CL_OM_SET_RTS, sizeof(*a));
   if (!a) return;
   memset(a, 0, sizeof(*a));
   a->cl = c->remote; a->num_rtvs = n <= 8U ? n : 8U; a->single_handle = single ? 1U : 0U;
   a->has_dsv = dsv ? 1U : 0U; a->dsv_cpu = dsv ? dsv->ptr : 0ULL;
   if (rtvs) {
      uint32_t copy_n = single ? (a->num_rtvs ? 1U : 0U) : a->num_rtvs;
      for (uint32_t i = 0; i < copy_n; i++) a->rtvs[i] = rtvs[i].ptr;
   }
   cl_flush_tape(c);
   if (is_multiring()) {
      if (g_sync_mode == 0) InterlockedOr(&g_cpu_desc_dirty_slots, (LONG)(1U << c->ring_slot));
      else InterlockedOr(&g_rtv_dsv_dirty_slots, (LONG)(1U << c->ring_slot));
   }
}
static void STDMETHODCALLTYPE cl_ClearDSV(ID3D12GraphicsCommandList10 *This, D3D12_CPU_DESCRIPTOR_HANDLE dsv, D3D12_CLEAR_FLAGS fl, FLOAT depth, UINT8 stencil, UINT nr, const D3D12_RECT *rects) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_clear_dsv) + (rects ? (size_t)nr * sizeof(D3D12_RECT) : 0));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_CLEAR_DSV, sz);
   if (!p) return;
   struct d3d12_w_cl_clear_dsv *a = (struct d3d12_w_cl_clear_dsv *)p;
   memset(a, 0, sizeof(*a));
   a->cl = c->remote; a->dsv_cpu = dsv.ptr; a->flags = (uint32_t)fl; a->depth = depth; a->stencil = stencil; a->num_rects = rects ? nr : 0;
   if (rects && nr) memcpy(p + sizeof(*a), rects, (size_t)nr * sizeof(D3D12_RECT));
   cl_flush_tape(c);
   if (is_multiring()) {
      if (g_sync_mode == 0) InterlockedOr(&g_cpu_desc_dirty_slots, (LONG)(1U << c->ring_slot));
      else InterlockedOr(&g_rtv_dsv_dirty_slots, (LONG)(1U << c->ring_slot));
   }
}
static void STDMETHODCALLTYPE cl_ClearRTV(ID3D12GraphicsCommandList10 *This, D3D12_CPU_DESCRIPTOR_HANDLE rtv, const FLOAT col[4], UINT nr, const D3D12_RECT *rects) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_clear_rtv) + (rects ? (size_t)nr * sizeof(D3D12_RECT) : 0));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_CLEAR_RTV, sz);
   if (!p) return;
   struct d3d12_w_cl_clear_rtv *a = (struct d3d12_w_cl_clear_rtv *)p;
   memset(a, 0, sizeof(*a));
   a->cl = c->remote; a->rtv_cpu = rtv.ptr; memcpy(a->color, col, 16); a->num_rects = rects ? nr : 0;
   if (rects && nr) memcpy(p + sizeof(*a), rects, (size_t)nr * sizeof(D3D12_RECT));
   cl_flush_tape(c);
   if (is_multiring()) {
      if (g_sync_mode == 0) InterlockedOr(&g_cpu_desc_dirty_slots, (LONG)(1U << c->ring_slot));
      else InterlockedOr(&g_rtv_dsv_dirty_slots, (LONG)(1U << c->ring_slot));
   }
}
static void STDMETHODCALLTYPE cl_ClearUAVUint(ID3D12GraphicsCommandList10 *This, D3D12_GPU_DESCRIPTOR_HANDLE gh, D3D12_CPU_DESCRIPTOR_HANDLE ch, ID3D12Resource *res, const UINT v[4], UINT nr, const D3D12_RECT *rects) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_clear_uav) + (rects ? (size_t)nr * sizeof(D3D12_RECT) : 0));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_CLEAR_UAV_UINT, sz);
   if (!p) return;
   struct d3d12_w_cl_clear_uav *a = (struct d3d12_w_cl_clear_uav *)p;
   a->cl = c->remote; a->gpu_handle = gh.ptr; a->cpu_handle = ch.ptr; a->res_handle = get_res_remote(res);
   memcpy(a->vals, v, 16); a->num_rects = rects ? nr : 0; a->_pad = 0;
   if (rects && nr) memcpy(p + sizeof(*a), rects, (size_t)nr * sizeof(D3D12_RECT));
   cl_flush_tape(c);
   if (is_multiring()) {
      if (g_sync_mode == 0) InterlockedOr(&g_cpu_desc_dirty_slots, (LONG)(1U << c->ring_slot));
      else InterlockedOr(&g_uav_clear_dirty_slots, (LONG)(1U << c->ring_slot));
   }
}
static void STDMETHODCALLTYPE cl_ClearUAVFloat(ID3D12GraphicsCommandList10 *This, D3D12_GPU_DESCRIPTOR_HANDLE gh, D3D12_CPU_DESCRIPTOR_HANDLE ch, ID3D12Resource *res, const FLOAT v[4], UINT nr, const D3D12_RECT *rects) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_clear_uav) + (rects ? (size_t)nr * sizeof(D3D12_RECT) : 0));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_CLEAR_UAV_FLOAT, sz);
   if (!p) return;
   struct d3d12_w_cl_clear_uav *a = (struct d3d12_w_cl_clear_uav *)p;
   a->cl = c->remote; a->gpu_handle = gh.ptr; a->cpu_handle = ch.ptr; a->res_handle = get_res_remote(res);
   memcpy(a->vals, v, 16); a->num_rects = rects ? nr : 0; a->_pad = 0;
   if (rects && nr) memcpy(p + sizeof(*a), rects, (size_t)nr * sizeof(D3D12_RECT));
   cl_flush_tape(c);
   if (is_multiring()) {
      if (g_sync_mode == 0) InterlockedOr(&g_cpu_desc_dirty_slots, (LONG)(1U << c->ring_slot));
      else InterlockedOr(&g_uav_clear_dirty_slots, (LONG)(1U << c->ring_slot));
   }
}
static void STDMETHODCALLTYPE cl_DiscardResource(ID3D12GraphicsCommandList10 *This, ID3D12Resource *res, const D3D12_DISCARD_REGION *reg) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t nr = (reg && reg->pRects) ? reg->NumRects : 0;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_discard_res) + (size_t)nr * sizeof(D3D12_RECT));
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_DISCARD_RES, sz);
   if (!p) return;
   struct d3d12_w_cl_discard_res *a = (struct d3d12_w_cl_discard_res *)p;
   a->cl = c->remote; a->res_handle = get_res_remote(res); a->has_region = reg ? 1U : 0U;
   a->num_rects = nr; a->first_subres = reg ? reg->FirstSubresource : 0; a->num_subres = reg ? reg->NumSubresources : 0;
   if (nr) memcpy(p + sizeof(*a), reg->pRects, (size_t)nr * sizeof(D3D12_RECT));
}
static void STDMETHODCALLTYPE cl_BeginQuery(ID3D12GraphicsCommandList10 *This, ID3D12QueryHeap *qh, D3D12_QUERY_TYPE t, UINT idx) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_query *a = cl_tape_alloc(c, D3D12_OP_CL_BEGIN_QUERY, sizeof(*a));
   if (a) { a->cl = c->remote; a->qheap = qh ? ((struct px_simple_obj *)qh)->remote : 0; a->type = (uint32_t)t; a->idx = idx; }
}
static void STDMETHODCALLTYPE cl_EndQuery(ID3D12GraphicsCommandList10 *This, ID3D12QueryHeap *qh, D3D12_QUERY_TYPE t, UINT idx) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_query *a = cl_tape_alloc(c, D3D12_OP_CL_END_QUERY, sizeof(*a));
   if (a) { a->cl = c->remote; a->qheap = qh ? ((struct px_simple_obj *)qh)->remote : 0; a->type = (uint32_t)t; a->idx = idx; }
}
static void STDMETHODCALLTYPE cl_ResolveQueryData(ID3D12GraphicsCommandList10 *This, ID3D12QueryHeap *qh, D3D12_QUERY_TYPE t, UINT si, UINT nq, ID3D12Resource *dst, UINT64 doff) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_resolve_query *a = cl_tape_alloc(c, D3D12_OP_CL_RESOLVE_QUERY, sizeof(*a));
   if (a) { a->cl = c->remote; a->qheap = qh ? ((struct px_simple_obj *)qh)->remote : 0; a->type = (uint32_t)t; a->start_idx = si; a->num_queries = nq; a->_pad = 0; a->dst_buf = get_res_remote(dst); a->dst_off = doff; }
}
static void STDMETHODCALLTYPE cl_SetPredication(ID3D12GraphicsCommandList10 *This, ID3D12Resource *buf, UINT64 off, D3D12_PREDICATION_OP op) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_predication *a = cl_tape_alloc(c, D3D12_OP_CL_SET_PREDICATION, sizeof(*a));
   if (a) { a->cl = c->remote; a->buf_handle = get_res_remote(buf); a->aligned_off = off; a->op = (uint32_t)op; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_SetMarker(ID3D12GraphicsCommandList10 *T, UINT a, const void *b, UINT c) { (void)T;(void)a;(void)b;(void)c; }
static void STDMETHODCALLTYPE cl_BeginEvent(ID3D12GraphicsCommandList10 *T, UINT a, const void *b, UINT c) { (void)T;(void)a;(void)b;(void)c; }
static void STDMETHODCALLTYPE cl_EndEvent(ID3D12GraphicsCommandList10 *T) { (void)T; }
static void STDMETHODCALLTYPE cl_ExecuteIndirect(ID3D12GraphicsCommandList10 *This, ID3D12CommandSignature *cs, UINT maxc, ID3D12Resource *arg, UINT64 aoff, ID3D12Resource *cnt, UINT64 coff) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (c->in_gfx_pipe && c->cur_dsv_slot >= 0)
      c->dsv_vps[(unsigned)c->cur_dsv_slot].draws += (maxc > 64U ? 64U : (maxc ? maxc : 1U));
   uint64_t cs_h = cs ? ((struct px_simple_obj *)cs)->remote : 0ULL;
   uint64_t arg_h = get_res_remote(arg);
   uint64_t cnt_h = get_res_remote(cnt);
   if (c->cpend_flags != 0) {
      struct d3d12_w_gfx_pack_exec_ind ei = {
         cs_h, maxc, 0U, arg_h, aoff, cnt_h, coff
      };
      cl_emit_comp_pack(c, D3D12_COMP_PACK_ACT_EXEC_IND, &ei, sizeof(ei));
      return;
   }
   if (c->pend_flags != 0) {
      struct d3d12_w_gfx_pack_exec_ind ei = {
         cs_h, maxc, 0U, arg_h, aoff, cnt_h, coff
      };
      cl_emit_gfx_pack(c, D3D12_GFX_PACK_ACT_EXEC_IND, &ei, sizeof(ei));
      return;
   }
   if (c->tape && c->tape_len >= sizeof(struct px_ring_rec) && c->tape_last_off < c->tape_len) {
      struct px_ring_rec *rec = (struct px_ring_rec *)(c->tape + c->tape_last_off);
      if (c->tape_last_off + rec->rec_size == c->tape_len) {
         if (rec->opcode == D3D12_OP_CL_EXEC_IND_BATCH &&
             rec->payload_len >= sizeof(struct d3d12_w_cl_exec_ind_batch_hdr)) {
            struct d3d12_w_cl_exec_ind_batch_hdr *bh = (struct d3d12_w_cl_exec_ind_batch_hdr *)(rec + 1);
            const uint32_t isz = (uint32_t)sizeof(struct d3d12_w_exec_ind_item);
            if (bh->cmd_sig == cs_h && bh->arg_buf == arg_h && bh->cnt_buf == cnt_h &&
                bh->count < D3D12_CL_ACTION_BATCH_MAX && c->tape_len + isz <= 131072U &&
                cl_tape_ensure_extra(c, isz)) {
               rec = (struct px_ring_rec *)(c->tape + c->tape_last_off);
               bh = (struct d3d12_w_cl_exec_ind_batch_hdr *)(rec + 1);
               struct d3d12_w_exec_ind_item *it = (struct d3d12_w_exec_ind_item *)(bh + 1);
               struct d3d12_w_exec_ind_item *ni = &it[bh->count++];
               ni->max_cmd_count = maxc; ni->_pad = 0; ni->arg_off = aoff; ni->cnt_off = coff;
               rec->payload_len += isz;
               rec->rec_size += isz;
               c->tape_len += isz;
               return;
            }
         } else if (rec->opcode == D3D12_OP_CL_EXEC_INDIRECT &&
                    rec->payload_len >= sizeof(struct d3d12_w_cl_exec_indirect)) {
            struct d3d12_w_cl_exec_indirect old;
            memcpy(&old, rec + 1, sizeof(old));
            if (old.cmd_sig == cs_h && old.arg_buf == arg_h && old.cnt_buf == cnt_h) {
               const uint32_t npsz = (uint32_t)(sizeof(struct d3d12_w_cl_exec_ind_batch_hdr) +
                                                2U * sizeof(struct d3d12_w_exec_ind_item));
               const uint32_t nrsz = (uint32_t)((sizeof(struct px_ring_rec) + npsz + 7U) & ~7U);
               uint32_t extra = nrsz - rec->rec_size;
               if (c->tape_len + extra <= 131072U && cl_tape_ensure_extra(c, extra)) {
                  rec = (struct px_ring_rec *)(c->tape + c->tape_last_off);
                  rec->opcode = D3D12_OP_CL_EXEC_IND_BATCH;
                  rec->payload_len = npsz;
                  rec->rec_size = nrsz;
                  struct d3d12_w_cl_exec_ind_batch_hdr *bh = (struct d3d12_w_cl_exec_ind_batch_hdr *)(rec + 1);
                  bh->cl = old.cl; bh->cmd_sig = cs_h; bh->arg_buf = arg_h; bh->cnt_buf = cnt_h;
                  bh->count = 2U; bh->_pad = 0;
                  struct d3d12_w_exec_ind_item *it = (struct d3d12_w_exec_ind_item *)(bh + 1);
                  it[0].max_cmd_count = old.max_cmd_count; it[0]._pad = 0; it[0].arg_off = old.arg_off; it[0].cnt_off = old.cnt_off;
                  it[1].max_cmd_count = maxc; it[1]._pad = 0; it[1].arg_off = aoff; it[1].cnt_off = coff;
                  c->tape_len = c->tape_last_off + nrsz;
                  return;
               }
            }
         }
      }
   }
   struct d3d12_w_cl_exec_indirect *a = cl_tape_alloc_raw(c, D3D12_OP_CL_EXEC_INDIRECT, sizeof(*a));
   if (a) {
      a->cl = c->remote; a->cmd_sig = cs_h;
      a->max_cmd_count = maxc; a->_pad = 0;
      a->arg_buf = arg_h; a->arg_off = aoff;
      a->cnt_buf = cnt_h; a->cnt_off = coff;
   }
}
/* ID3D12GraphicsCommandList1 */
static void STDMETHODCALLTYPE cl_AtomicCopyUINT(ID3D12GraphicsCommandList10 *T, ID3D12Resource *a, UINT64 b, ID3D12Resource *c, UINT64 d, UINT e, ID3D12Resource *const *f, const D3D12_SUBRESOURCE_RANGE_UINT64 *g) { (void)T;(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g; }
static void STDMETHODCALLTYPE cl_AtomicCopyUINT64(ID3D12GraphicsCommandList10 *T, ID3D12Resource *a, UINT64 b, ID3D12Resource *c, UINT64 d, UINT e, ID3D12Resource *const *f, const D3D12_SUBRESOURCE_RANGE_UINT64 *g) { (void)T;(void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g; }
static void STDMETHODCALLTYPE cl_OMSetDepthBounds(ID3D12GraphicsCommandList10 *This, FLOAT fmin, FLOAT fmax) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (c->cur_dbounds_valid &&
       memcmp(&c->cur_dbounds_min, &fmin, sizeof(FLOAT)) == 0 &&
       memcmp(&c->cur_dbounds_max, &fmax, sizeof(FLOAT)) == 0)
      return;
   c->cur_dbounds_min = fmin;
   c->cur_dbounds_max = fmax;
   c->cur_dbounds_valid = true;
   if (c->type == D3D12_COMMAND_LIST_TYPE_DIRECT) {
      cl_prepare_gfx_stage(c);
      c->pend_dbounds_min = fmin;
      c->pend_dbounds_max = fmax;
      c->pend_flags |= (uint16_t)(D3D12_GFX_PACK_HAS_DBOUNDS | D3D12_GFX_PACK_DIRTY);
      return;
   }
   struct d3d12_w_cl_depth_bounds *a = cl_tape_alloc(c, D3D12_OP_CL_OM_DEPTH_BOUNDS, sizeof(*a));
   if (a) { a->cl = c->remote; a->fmin = fmin; a->fmax = fmax; }
}
static void STDMETHODCALLTYPE cl_SetSamplePositions(ID3D12GraphicsCommandList10 *This, UINT ns, UINT np, D3D12_SAMPLE_POSITION *pos) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   size_t psz = pos ? (size_t)ns * (size_t)np * sizeof(D3D12_SAMPLE_POSITION) : 0;
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_SET_SAMPLE_POS, (uint32_t)(16U + psz));
   if (!p) return;
   memcpy(p, &c->remote, 8); memcpy(p + 8, &ns, 4); memcpy(p + 12, &np, 4);
   if (psz) memcpy(p + 16, pos, psz);
}
static void STDMETHODCALLTYPE cl_ResolveSubresourceRegion(ID3D12GraphicsCommandList10 *This, ID3D12Resource *dst, UINT ds, UINT dx, UINT dy, ID3D12Resource *src, UINT ss, D3D12_RECT *r, DXGI_FORMAT fmt, D3D12_RESOLVE_MODE mode) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_resolve_subres_rg *a = cl_tape_alloc(c, D3D12_OP_CL_RESOLVE_SUBRES_RG, sizeof(*a));
   if (!a) return;
   memset(a, 0, sizeof(*a));
   a->cl = c->remote; a->dst_res = get_res_remote(dst); a->src_res = get_res_remote(src);
   a->dst_sub = ds; a->src_sub = ss; a->dst_x = dx; a->dst_y = dy;
   if (r) { a->has_rect = 1; a->rect[0] = r->left; a->rect[1] = r->top; a->rect[2] = r->right; a->rect[3] = r->bottom; }
   a->format = (uint32_t)fmt; a->mode = (uint32_t)mode;
}
static void STDMETHODCALLTYPE cl_SetViewInstanceMask(ID3D12GraphicsCommandList10 *This, UINT mask) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_set_u32 *a = cl_tape_alloc(c, D3D12_OP_CL_SET_VIEW_INST, sizeof(*a));
   if (a) { a->cl = c->remote; a->val = mask; a->_pad = 0; }
}
/* ID3D12GraphicsCommandList2..3 */
static void STDMETHODCALLTYPE cl_WriteBufferImmediate(ID3D12GraphicsCommandList10 *This, UINT cnt, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER *ps, const D3D12_WRITEBUFFERIMMEDIATE_MODE *ms) {
   if (!cnt || !ps) return;
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   size_t psz = (size_t)cnt * sizeof(*ps), msz = ms ? (size_t)cnt * sizeof(*ms) : 0;
   uint32_t hm = ms ? 1U : 0U;
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_WRITE_BUF_IMM, (uint32_t)(16U + psz + msz));
   if (!p) return;
   memcpy(p, &c->remote, 8); memcpy(p + 8, &cnt, 4); memcpy(p + 12, &hm, 4);
   memcpy(p + 16, ps, psz);
   if (msz) memcpy(p + 16 + psz, ms, msz);
}
static void STDMETHODCALLTYPE cl_SetProtectedSession(ID3D12GraphicsCommandList10 *T, ID3D12ProtectedResourceSession *s) { (void)T;(void)s; }
/* ID3D12GraphicsCommandList4 */
static void STDMETHODCALLTYPE cl_BeginRenderPass(ID3D12GraphicsCommandList10 *This, UINT nrt, const D3D12_RENDER_PASS_RENDER_TARGET_DESC *rts, const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC *ds, D3D12_RENDER_PASS_FLAGS fl) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->cur_has_dsv = (ds != NULL && ds->cpuDescriptor.ptr != 0ULL);
   cl_update_dsv_vp_slot(c);
   struct d3d12_wbuf wb; wbuf_init(&wb, 512);
   ser_pack_begin_rpass(&wb, c->remote, nrt, rts, ds, fl, get_res_remote);
   cl_emit_buf(c, D3D12_OP_CL_BEGIN_RPASS, wb.data, (uint32_t)wb.len);
   cl_flush_tape(c);
   if (is_multiring()) {
      if (g_sync_mode == 0) InterlockedOr(&g_cpu_desc_dirty_slots, (LONG)(1U << c->ring_slot));
      else InterlockedOr(&g_rtv_dsv_dirty_slots, (LONG)(1U << c->ring_slot));
   }
   wbuf_free(&wb);
}
static void STDMETHODCALLTYPE cl_EndRenderPass(ID3D12GraphicsCommandList10 *This) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->cur_has_dsv = false;
   c->cur_dsv_slot = -1;
   uint64_t *p = cl_tape_alloc(c, D3D12_OP_CL_END_RPASS, 8U);
   if (p) *p = c->remote;
}
static void STDMETHODCALLTYPE cl_InitMetaCmd(ID3D12GraphicsCommandList10 *T, ID3D12MetaCommand *m, const void *d, SIZE_T s) { (void)T;(void)m;(void)d;(void)s; }
static void STDMETHODCALLTYPE cl_ExecMetaCmd(ID3D12GraphicsCommandList10 *T, ID3D12MetaCommand *m, const void *d, SIZE_T s) { (void)T;(void)m;(void)d;(void)s; }
static void STDMETHODCALLTYPE cl_BuildRTAS(ID3D12GraphicsCommandList10 *This, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC *bd, UINT npb, const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *pbs) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_wbuf wb; wbuf_init(&wb, 512);
   wbuf_u64(&wb, c->remote);
   wbuf_u64(&wb, bd->DestAccelerationStructureData);
   wbuf_u64(&wb, bd->SourceAccelerationStructureData);
   wbuf_u64(&wb, bd->ScratchAccelerationStructureData);
   wbuf_u32(&wb, pbs ? npb : 0U);
   if (pbs && npb) wbuf_bytes(&wb, pbs, (size_t)npb * sizeof(*pbs));
   ser_pack_rtas_inputs(&wb, &bd->Inputs);
   cl_emit_buf(c, D3D12_OP_CL_BUILD_RTAS, wb.data, (uint32_t)wb.len);
   wbuf_free(&wb);
}
static void STDMETHODCALLTYPE cl_EmitRTASInfo(ID3D12GraphicsCommandList10 *This, const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *pb, UINT n, const D3D12_GPU_VIRTUAL_ADDRESS *srcs) {
   if (!pb || !n || !srcs) return;
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint32_t sz = (uint32_t)(sizeof(struct d3d12_w_cl_emit_rtas) + (size_t)n * 8U);
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_EMIT_RTAS_INFO, sz);
   if (!p) return;
   struct d3d12_w_cl_emit_rtas *a = (struct d3d12_w_cl_emit_rtas *)p;
   a->cl = c->remote; a->num_src = n; a->info_type = (uint32_t)pb->InfoType; a->dst_va = pb->DestBuffer;
   memcpy(p + sizeof(*a), srcs, (size_t)n * 8U);
}
static void STDMETHODCALLTYPE cl_CopyRTAS(ID3D12GraphicsCommandList10 *This, D3D12_GPU_VIRTUAL_ADDRESS dst, D3D12_GPU_VIRTUAL_ADDRESS src, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_copy_rtas *a = cl_tape_alloc(c, D3D12_OP_CL_COPY_RTAS, sizeof(*a));
   if (a) { a->cl = c->remote; a->dst = dst; a->src = src; a->mode = (uint32_t)mode; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_SetPipelineState1(ID3D12GraphicsCommandList10 *This, ID3D12StateObject *so) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->cur_pso = 0ULL;
   c->cur_comp_rs = 0ULL;
   struct d3d12_w_cl_set_obj *a = cl_tape_alloc(c, D3D12_OP_CL_SET_PSO1, sizeof(*a));
   if (a) { a->cl = c->remote; a->obj = get_so_remote(so); }
}
static void STDMETHODCALLTYPE cl_DispatchRays(ID3D12GraphicsCommandList10 *This, const D3D12_DISPATCH_RAYS_DESC *d) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_DISPATCH_RAYS, (uint32_t)(8U + sizeof(*d)));
   if (!p) return;
   memcpy(p, &c->remote, 8); memcpy(p + 8, d, sizeof(*d));
}
/* ID3D12GraphicsCommandList5..10 */
static void STDMETHODCALLTYPE cl_RSSetShadingRate(ID3D12GraphicsCommandList10 *This, D3D12_SHADING_RATE r, const D3D12_SHADING_RATE_COMBINER *comb) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_shading_rate *a = cl_tape_alloc(c, D3D12_OP_CL_RS_SHADING_RATE, sizeof(*a));
   if (a) { a->cl = c->remote; a->rate = (uint32_t)r; a->has_comb = comb ? 1U : 0U; a->c0 = comb ? (uint32_t)comb[0] : 0; a->c1 = comb ? (uint32_t)comb[1] : 0; }
}
static void STDMETHODCALLTYPE cl_RSSetShadingRateImage(ID3D12GraphicsCommandList10 *This, ID3D12Resource *img) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_set_obj *a = cl_tape_alloc(c, D3D12_OP_CL_RS_SHADING_IMG, sizeof(*a));
   if (a) { a->cl = c->remote; a->obj = get_res_remote(img); }
}
static void STDMETHODCALLTYPE cl_DispatchMesh(ID3D12GraphicsCommandList10 *This, UINT x, UINT y, UINT z) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   if (c->cur_dsv_slot >= 0) c->dsv_vps[(unsigned)c->cur_dsv_slot].draws++;
   struct d3d12_w_cl_dispatch_mesh *a = cl_tape_alloc(c, D3D12_OP_CL_DISPATCH_MESH, sizeof(*a));
   if (a) { a->cl = c->remote; a->x = x; a->y = y; a->z = z; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_Barrier(ID3D12GraphicsCommandList10 *This, UINT32 ng, const D3D12_BARRIER_GROUP *gs) {
   if (!ng || !gs) return;
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_wbuf wb; wbuf_init(&wb, 512);
   ser_pack_barrier_groups(&wb, c->remote, ng, gs, get_res_remote);
   cl_emit_buf(c, D3D12_OP_CL_ENHANCED_BARRIER, wb.data, (uint32_t)wb.len);
   wbuf_free(&wb);
}
static void STDMETHODCALLTYPE cl_OMSetStencilFB(ID3D12GraphicsCommandList10 *This, UINT f, UINT b) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   c->cur_stencil_valid = false;
   struct d3d12_w_cl_u32_pair *a = cl_tape_alloc(c, D3D12_OP_CL_OM_STENCIL_FB, sizeof(*a));
   if (a) { a->cl = c->remote; a->a = f; a->b = b; }
}
static void STDMETHODCALLTYPE cl_RSSetDepthBias(ID3D12GraphicsCommandList10 *This, FLOAT bias, FLOAT clamp, FLOAT slope) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_depth_bias *a = cl_tape_alloc(c, D3D12_OP_CL_RS_DEPTH_BIAS, sizeof(*a));
   if (a) { a->cl = c->remote; a->bias = bias; a->clamp = clamp; a->slope = slope; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_IASetStripCut(ID3D12GraphicsCommandList10 *This, D3D12_INDEX_BUFFER_STRIP_CUT_VALUE v) {
   struct px_cmd_list *c = (struct px_cmd_list *)This;
   struct d3d12_w_cl_set_u32 *a = cl_tape_alloc(c, D3D12_OP_CL_IA_STRIP_CUT, sizeof(*a));
   if (a) { a->cl = c->remote; a->val = (uint32_t)v; a->_pad = 0; }
}
static void STDMETHODCALLTYPE cl_SetProgram(ID3D12GraphicsCommandList10 *T, const D3D12_SET_PROGRAM_DESC *d) { (void)T;(void)d; }
static void STDMETHODCALLTYPE cl_DispatchGraph(ID3D12GraphicsCommandList10 *T, const D3D12_DISPATCH_GRAPH_DESC *d) { (void)T;(void)d; }

static const ID3D12GraphicsCommandList10Vtbl g_cl_vtbl = {
   cl_QI, cl_AddRef, cl_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   cl_GetDevice, cl_GetType, cl_Close, cl_Reset, cl_ClearState,
   cl_DrawInstanced, cl_DrawIndexedInstanced, cl_Dispatch,
   cl_CopyBufferRegion, cl_CopyTextureRegion, cl_CopyResource, cl_CopyTiles, cl_ResolveSubresource,
   cl_IASetPrimitiveTopology, cl_RSSetViewports, cl_RSSetScissorRects,
   cl_OMSetBlendFactor, cl_OMSetStencilRef, cl_SetPipelineState, cl_ResourceBarrier, cl_ExecuteBundle,
   cl_SetDescriptorHeaps, cl_SetComputeRootSignature, cl_SetGraphicsRootSignature,
   cl_SetComputeRootDescTable, cl_SetGraphicsRootDescTable,
   cl_SetComputeRoot32C, cl_SetGraphicsRoot32C, cl_SetComputeRoot32Cs, cl_SetGraphicsRoot32Cs,
   cl_SetComputeRootCBV, cl_SetGraphicsRootCBV, cl_SetComputeRootSRV, cl_SetGraphicsRootSRV,
   cl_SetComputeRootUAV, cl_SetGraphicsRootUAV,
   cl_IASetIndexBuffer, cl_IASetVertexBuffers, cl_SOSetTargets, cl_OMSetRenderTargets,
   cl_ClearDSV, cl_ClearRTV, cl_ClearUAVUint, cl_ClearUAVFloat, cl_DiscardResource,
   cl_BeginQuery, cl_EndQuery, cl_ResolveQueryData, cl_SetPredication,
   cl_SetMarker, cl_BeginEvent, cl_EndEvent, cl_ExecuteIndirect,
   /* List1 */ cl_AtomicCopyUINT, cl_AtomicCopyUINT64, cl_OMSetDepthBounds, cl_SetSamplePositions, cl_ResolveSubresourceRegion, cl_SetViewInstanceMask,
   /* List2 */ cl_WriteBufferImmediate,
   /* List3 */ cl_SetProtectedSession,
   /* List4 */ cl_BeginRenderPass, cl_EndRenderPass, cl_InitMetaCmd, cl_ExecMetaCmd, cl_BuildRTAS, cl_EmitRTASInfo, cl_CopyRTAS, cl_SetPipelineState1, cl_DispatchRays,
   /* List5 */ cl_RSSetShadingRate, cl_RSSetShadingRateImage,
   /* List6 */ cl_DispatchMesh,
   /* List7 */ cl_Barrier,
   /* List8 */ cl_OMSetStencilFB,
   /* List9 */ cl_RSSetDepthBias, cl_IASetStripCut,
   /* List10 */ cl_SetProgram, cl_DispatchGraph,
};

/* ---- ID3D12GraphicsCommandListExt2 (streamed CUBIN launches for DLSS 4 / FG!) ---- */
static struct px_cmd_list *cl_from_ext(ID3D12GraphicsCommandListExt2 *e) {
   return (struct px_cmd_list *)((uint8_t *)e - offsetof(struct px_cmd_list, ext_iface));
}
static HRESULT STDMETHODCALLTYPE clext_QI(ID3D12GraphicsCommandListExt2 *This, REFIID riid, void **ppv) {
   return cl_QI(&cl_from_ext(This)->iface, riid, ppv);
}
static ULONG STDMETHODCALLTYPE clext_AddRef(ID3D12GraphicsCommandListExt2 *This) {
   return cl_AddRef(&cl_from_ext(This)->iface);
}
static ULONG STDMETHODCALLTYPE clext_Release(ID3D12GraphicsCommandListExt2 *This) {
   return cl_Release(&cl_from_ext(This)->iface);
}
static HRESULT STDMETHODCALLTYPE clext_GetVulkanHandle(ID3D12GraphicsCommandListExt2 *This, VkCommandBuffer *cb) {
   (void)This; if (cb) *cb = NULL; return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE clext_LaunchCubinShaderEx(
   ID3D12GraphicsCommandListExt2 *This, D3D12_CUBIN_DATA_HANDLE *handle,
   UINT32 bx, UINT32 by, UINT32 bz, UINT32 smem_size,
   const void *params, UINT32 param_size, const void *raw_params, UINT32 raw_params_count)
{
   (void)raw_params; (void)raw_params_count;
   struct px_cmd_list *c = cl_from_ext(This);
   if (!handle || !params || !param_size) return E_INVALIDARG;
   uint64_t gh = (uint64_t)(uintptr_t)handle->vkCuFunction;
   uint32_t tot = 40U + param_size;
   uint8_t *p = cl_tape_alloc(c, D3D12_OP_CL_LAUNCH_CUBIN, tot);
   if (!p) return E_OUTOFMEMORY;
   uint32_t z = 0;
   memcpy(p + 0,  &c->remote, 8);
   memcpy(p + 8,  &gh, 8);
   memcpy(p + 16, &bx, 4);
   memcpy(p + 20, &by, 4);
   memcpy(p + 24, &bz, 4);
   memcpy(p + 28, &smem_size, 4);
   memcpy(p + 32, &param_size, 4);
   memcpy(p + 36, &z, 4);
   memcpy(p + 40, params, param_size);
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE clext_LaunchCubinShader(
   ID3D12GraphicsCommandListExt2 *This, D3D12_CUBIN_DATA_HANDLE *handle,
   UINT32 bx, UINT32 by, UINT32 bz, const void *params, UINT32 param_size)
{
   return clext_LaunchCubinShaderEx(This, handle, bx, by, bz, 0, params, param_size, NULL, 0);
}
static BOOL STDMETHODCALLTYPE clext_VerifyOMM(ID3D12GraphicsCommandListExt2 *This, D3D12_GPU_VIRTUAL_ADDRESS va) {
   struct px_cmd_list *c = cl_from_ext(This);
   if (!va) return FALSE;
   cl_flush_tape(c);
   vm_ring_drain(D3D12_ALL_RING_MASK);
   uint64_t req[2] = { c->remote, (uint64_t)va };
   uint32_t ok = 0, rl = 0;
   if (SUCCEEDED(vm_rpc(D3D12_OP_EXT_VERIFY_OMM, req, sizeof(req), &ok, 4, NULL, &rl)) && rl >= 4)
      return ok ? TRUE : FALSE;
   return FALSE;
}
static const ID3D12GraphicsCommandListExt2Vtbl g_clext_vtbl = {
   clext_QI, clext_AddRef, clext_Release,
   clext_GetVulkanHandle, clext_LaunchCubinShader, clext_LaunchCubinShaderEx, clext_VerifyOMM,
};

/* ============================================================================
 * ID3D12Device14 (all 83 methods!)
 * ============================================================================ */
static HRESULT wrap_new_resource(struct px_device *d, const struct d3d12_w_create_res_resp *rp,
                                 const D3D12_HEAP_PROPERTIES *hp, D3D12_HEAP_FLAGS hf,
                                 const D3D12_RESOURCE_DESC1 *req_desc1, REFIID riid, void **ppv)
{
   struct px_resource *r = calloc(1, sizeof(*r));
   if (!r) return E_OUTOFMEMORY;
   r->iface.lpVtbl = &g_res_vtbl; r->ref = 1; r->remote = rp->res_handle; r->dev = d;
   w_to_d3d_res_desc1(&rp->actual_desc, &r->desc1);
   if (req_desc1) r->desc1.SamplerFeedbackMipRegion = req_desc1->SamplerFeedbackMipRegion;
   if (hp) r->heap_props = *hp;
   r->heap_flags = hf;
   r->gpu_va = rp->gpu_va; r->map_gram_off = rp->map_gram_off; r->map_size = rp->map_size;
   r->pool_kind = POOL_KIND_NONE;
   r->pool_slab = -1;
   ID3D12Device14_AddRef(&d->iface);
   HRESULT hr = ID3D12Resource2_QueryInterface(&r->iface, riid, ppv);
   ID3D12Resource2_Release(&r->iface);
   return hr;
}

static HRESULT STDMETHODCALLTYPE dev_QI(ID3D12Device14 *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12Device) || IsEqualGUID(riid, &IID_ID3D12Device1) ||
       IsEqualGUID(riid, &IID_ID3D12Device2) || IsEqualGUID(riid, &IID_ID3D12Device3) ||
       IsEqualGUID(riid, &IID_ID3D12Device4) || IsEqualGUID(riid, &IID_ID3D12Device5) ||
       IsEqualGUID(riid, &IID_ID3D12Device6) || IsEqualGUID(riid, &IID_ID3D12Device7) ||
       IsEqualGUID(riid, &IID_ID3D12Device8) || IsEqualGUID(riid, &IID_ID3D12Device9) ||
       IsEqualGUID(riid, &IID_ID3D12Device10) || IsEqualGUID(riid, &IID_ID3D12Device11) ||
       IsEqualGUID(riid, &IID_ID3D12Device12) || IsEqualGUID(riid, &IID_ID3D12Device13) ||
       IsEqualGUID(riid, &IID_ID3D12Device14)) {
      InterlockedIncrement(&((struct px_device *)This)->ref); *ppv = This; return S_OK;
   }
   if (IsEqualGUID(riid, &IID_ID3D12DeviceExt) || IsEqualGUID(riid, &IID_ID3D12DeviceExt1) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceExt2) || IsEqualGUID(riid, &IID_ID3D12DeviceExt3) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceExt4) || IsEqualGUID(riid, &IID_ID3D12DeviceExt5)) {
      struct px_device *d = (struct px_device *)This;
      InterlockedIncrement(&d->ref); *ppv = &d->ext_iface; return S_OK;
   }
   if (IsEqualGUID(riid, &IID_ID3DLowLatencyDevice)) {
      struct px_device *d = (struct px_device *)This;
      InterlockedIncrement(&d->ref); *ppv = &d->ll_iface; return S_OK;
   }
   log_unknown_iid("dev_QI", riid);
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE dev_AddRef(ID3D12Device14 *This) { return (ULONG)InterlockedIncrement(&((struct px_device *)This)->ref); }
static ULONG STDMETHODCALLTYPE dev_Release(ID3D12Device14 *This) {
   struct px_device *d = (struct px_device *)This;
   ULONG r = (ULONG)InterlockedDecrement(&d->ref);
   if (r == 0) {
      priv_data_cleanup(d);
      vm_ring_drain(D3D12_ALL_RING_MASK);
      for (int s = 0; s < CBUF_POOL_SLABS; s++) {
         if (d->cbuf_heaps[s]) {
            vm_release_guest_obj(d->cbuf_heaps[s]->remote, 0);
            free(d->cbuf_heaps[s]);
            d->cbuf_heaps[s] = NULL;
         }
      }
      for (int s = 0; s < UP_POOL_SLABS; s++) {
         if (d->up_heaps[s]) {
            vm_release_guest_obj(d->up_heaps[s]->remote, 0);
            free(d->up_heaps[s]);
            d->up_heaps[s] = NULL;
         }
      }
      vm_release_guest_obj(d->remote, 0);
      if (d->adapter) IUnknown_Release(d->adapter);
      free(d);
   }
   return r;
}
static UINT STDMETHODCALLTYPE dev_GetNodeCount(ID3D12Device14 *This) { return ((struct px_device *)This)->node_count; }
static HRESULT STDMETHODCALLTYPE dev_CreateCommandQueue(ID3D12Device14 *This, const D3D12_COMMAND_QUEUE_DESC *desc, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_w_create_queue_req rq = { d->remote, (uint32_t)desc->Type, desc->Priority, (uint32_t)desc->Flags, desc->NodeMask };
   uint64_t qh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_CMD_QUEUE, &rq, sizeof(rq), &qh, 8, NULL, &rl);
   if (FAILED(hr) || !qh) return FAILED(hr) ? hr : E_FAIL;
   struct px_cmd_queue *q = calloc(1, sizeof(*q));
   q->iface.lpVtbl = &g_queue_vtbl; q->sc_factory_iface.lpVtbl = &g_sc_factory_vtbl; q->ext_iface.lpVtbl = &g_qext_vtbl;
   q->ref = 1; q->remote = qh; q->dev = d; q->desc = *desc;
   InitializeSRWLock(&q->cal_lock);
   ID3D12Device14_AddRef(This);
   hr = ID3D12CommandQueue_QueryInterface(&q->iface, riid, ppv);
   ID3D12CommandQueue_Release(&q->iface);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_CreateCommandAllocator(ID3D12Device14 *This, D3D12_COMMAND_LIST_TYPE type, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_w_create_alloc_req rq = { d->remote, (uint32_t)type, 0 };
   uint64_t ah = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_CMD_ALLOC, &rq, sizeof(rq), &ah, 8, NULL, &rl);
   if (FAILED(hr) || !ah) return FAILED(hr) ? hr : E_FAIL;
   struct px_cmd_alloc *a = calloc(1, sizeof(*a));
   a->iface.lpVtbl = &g_alloc_vtbl; a->ref = 1; a->remote = ah; a->dev = d;
   a->ring_slot = (uint32_t)(InterlockedIncrement(&d->next_ring_slot) - 1) % active_cmd_slots();
   a->used_slot_mask = (LONG)(1U << a->ring_slot);
   ID3D12Device14_AddRef(This);
   hr = ID3D12CommandAllocator_QueryInterface(&a->iface, riid, ppv);
   ID3D12CommandAllocator_Release(&a->iface);
   return hr;
}
static DWORD g_tls_nv_ext_idx = TLS_OUT_OF_INDEXES;
static volatile LONG64 g_nv_global_packed = 0;

static inline uint64_t pack_nv_slot_space(uint32_t slot, uint32_t space) {
   if (slot == 0xFFFFFFFFU) return 0ULL;
   return 1ULL | ((uint64_t)(slot & 0x7FFFFFFFU) << 1) | ((uint64_t)space << 32);
}

static inline void get_effective_nv_slot_space(uint32_t *out_slot, uint32_t *out_space) {
   uint64_t pk = (g_tls_nv_ext_idx != TLS_OUT_OF_INDEXES)
      ? (uint64_t)(uintptr_t)TlsGetValue(g_tls_nv_ext_idx) : 0ULL;
   if (!(pk & 1ULL))
      pk = (uint64_t)InterlockedCompareExchange64(&g_nv_global_packed, 0, 0);
   if (pk & 1ULL) {
      *out_slot = (uint32_t)((pk >> 1) & 0x7FFFFFFFU);
      *out_space = (uint32_t)(pk >> 32);
   } else {
      *out_slot = 0xFFFFFFFFU;
      *out_space = 0U;
   }
}

static inline bool can_async_create_pso(const void *ppv, size_t ser_len) {
   return is_ctrl_batched() && ppv != NULL && ser_len <= 262144U;
}

static HRESULT STDMETHODCALLTYPE dev_CreateGraphicsPipelineState(ID3D12Device14 *This, const D3D12_GRAPHICS_PIPELINE_STATE_DESC *desc, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   if (!desc) return E_INVALIDARG;
   if (ppv) *ppv = NULL;
   struct d3d12_wbuf wb; wbuf_init(&wb, 4096);
   wbuf_u64(&wb, 0ULL); /* reserved slot for async_handle */
   wbuf_u64(&wb, 0ULL); /* reserved slot for (nv_slot, nv_space) */
   wbuf_u64(&wb, d->remote);
   if (!ser_pack_gfx_pso_desc(&wb, desc, get_rs_remote)) { wbuf_free(&wb); return E_OUTOFMEMORY; }
   uint64_t ph = 0;
   if (can_async_create_pso(ppv, wb.len)) {
      ph = async_pso_id_alloc();
      if (ph) {
         uint32_t nv_slot = 0xFFFFFFFFU, nv_space = 0U;
         get_effective_nv_slot_space(&nv_slot, &nv_space);
         memcpy(wb.data, &ph, 8U);
         memcpy(wb.data + 8U, &nv_slot, 4U);
         memcpy(wb.data + 12U, &nv_space, 4U);
         vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_GFX_PSO_ASYNC, wb.data, (uint32_t)wb.len);
         wbuf_free(&wb);
         struct px_simple_obj *o = calloc(1, sizeof(*o));
         if (!o) { vm_release_guest_obj(ph, 0); async_pso_id_free(ph); return E_OUTOFMEMORY; }
         o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = d;
         ID3D12Device14_AddRef(This);
         HRESULT qhr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
         ID3D12PipelineState_Release((ID3D12PipelineState *)o);
         return qhr;
      }
   }
   uint32_t rl = 0;
   HRESULT hr = vm_rpc_no_flush(D3D12_OP_CREATE_GFX_PSO, wb.data + 16U, (uint32_t)(wb.len - 16U), &ph, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr)) return hr;
   if (!ppv) { if (ph) vm_release_guest_obj(ph, 0); return S_FALSE; }
   if (!ph) return E_FAIL;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   if (!o) { vm_release_guest_obj(ph, 0); return E_OUTOFMEMORY; }
   o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
   ID3D12PipelineState_Release((ID3D12PipelineState *)o);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_CreateComputePipelineState(ID3D12Device14 *This, const D3D12_COMPUTE_PIPELINE_STATE_DESC *desc, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   if (!desc || !desc->CS.pShaderBytecode || !desc->CS.BytecodeLength) return E_INVALIDARG;
   if (ppv) *ppv = NULL;
   struct d3d12_wbuf wb; wbuf_init(&wb, 4096);
   wbuf_u64(&wb, 0ULL); /* reserved slot for async_handle */
   wbuf_u64(&wb, 0ULL); /* reserved slot for (nv_slot, nv_space) */
   wbuf_u64(&wb, d->remote);
   if (!ser_pack_comp_pso_desc(&wb, desc, get_rs_remote)) { wbuf_free(&wb); return E_OUTOFMEMORY; }
   uint64_t ph = 0;
   if (can_async_create_pso(ppv, wb.len)) {
      ph = async_pso_id_alloc();
      if (ph) {
         uint32_t nv_slot = 0xFFFFFFFFU, nv_space = 0U;
         get_effective_nv_slot_space(&nv_slot, &nv_space);
         memcpy(wb.data, &ph, 8U);
         memcpy(wb.data + 8U, &nv_slot, 4U);
         memcpy(wb.data + 12U, &nv_space, 4U);
         vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_COMP_PSO_ASYNC, wb.data, (uint32_t)wb.len);
         wbuf_free(&wb);
         struct px_simple_obj *o = calloc(1, sizeof(*o));
         if (!o) { vm_release_guest_obj(ph, 0); async_pso_id_free(ph); return E_OUTOFMEMORY; }
         o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = d;
         ID3D12Device14_AddRef(This);
         HRESULT qhr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
         ID3D12PipelineState_Release((ID3D12PipelineState *)o);
         return qhr;
      }
   }
   uint32_t rl = 0;
   HRESULT hr = vm_rpc_no_flush(D3D12_OP_CREATE_COMP_PSO, wb.data + 16U, (uint32_t)(wb.len - 16U), &ph, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr)) return hr;
   if (!ppv) { if (ph) vm_release_guest_obj(ph, 0); return S_FALSE; }
   if (!ph) return E_FAIL;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   if (!o) { vm_release_guest_obj(ph, 0); return E_OUTOFMEMORY; }
   o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
   ID3D12PipelineState_Release((ID3D12PipelineState *)o);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_CreateCommandList(ID3D12Device14 *This, UINT nm, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator *al, ID3D12PipelineState *pso, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct px_cmd_alloc *pa = (struct px_cmd_alloc *)al;
   uint64_t pso_h = pso ? ((struct px_simple_obj *)pso)->remote : 0ULL;
   /* Only drain allocator's ring slot when allocator was previously used/reset on the ring
    * (or initial PSO is an async PSO not yet flushed), avoiding 300us drains on fresh allocators! */
   if (pa && InterlockedCompareExchange(&pa->dirty_on_ring, 0, 0) != 0) {
      if (is_multiring()) vm_ring_drain((1U << pa->ring_slot) | (1U << D3D12_CTRL_RING_SLOT));
      else vm_ring_drain(1U << pa->ring_slot);
   } else if (D3D12_IS_ASYNC_PSO(pso_h)) {
      vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   }
   if (pa) InterlockedExchange(&pa->dirty_on_ring, 1);
   struct d3d12_w_create_cl_req rq = { d->remote, pa ? pa->remote : 0, pso_h, nm, (uint32_t)type };
   uint64_t clh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_CMD_LIST, &rq, sizeof(rq), &clh, 8, NULL, &rl);
   if (FAILED(hr) || !clh) {
      fprintf(stderr, "[d3d12-proxy] CreateCommandList FAILED hr=0x%08lx nm=%u type=%u al=%p(slot=%u) pso=%p\n",
              (unsigned long)hr, nm, (unsigned)type, (void *)al, pa ? pa->ring_slot : 99U, (void *)pso);
      return FAILED(hr) ? hr : E_FAIL;
   }
   struct px_cmd_list *c = calloc(1, sizeof(*c));
   c->iface.lpVtbl = &g_cl_vtbl; c->ext_iface.lpVtbl = &g_clext_vtbl; c->ref = 1; c->remote = clh; c->dev = d; c->type = type;
   c->is_open = true;
   cl_reset_tracked_state(c, pso_h);
   if (pa) { ID3D12CommandAllocator_AddRef(al); c->cur_alloc = pa; }
   c->ring_slot = pa ? pa->ring_slot : ((uint32_t)(InterlockedIncrement(&d->next_ring_slot) - 1) % active_cmd_slots());
   if (pa && is_multiring()) InterlockedOr(&pa->used_slot_mask, (LONG)(1U << c->ring_slot));
   ID3D12Device14_AddRef(This);
   hr = ID3D12GraphicsCommandList10_QueryInterface(&c->iface, riid, ppv);
   ID3D12GraphicsCommandList10_Release(&c->iface);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_CheckFeatureSupport(ID3D12Device14 *This, D3D12_FEATURE feat, void *data, UINT sz) {
   struct px_device *d = (struct px_device *)This;
   if (!data) return E_INVALIDARG;
   /* Only 3 D3D12_FEATURE structs contain host pointers: handle them safely on PE side */
   if (feat == D3D12_FEATURE_FEATURE_LEVELS) {
      if (sz < sizeof(D3D12_FEATURE_DATA_FEATURE_LEVELS)) return E_INVALIDARG;
      D3D12_FEATURE_DATA_FEATURE_LEVELS *fl = (D3D12_FEATURE_DATA_FEATURE_LEVELS *)data;
      D3D_FEATURE_LEVEL best = (D3D_FEATURE_LEVEL)0;
      for (UINT i = 0; i < fl->NumFeatureLevels; i++) {
         D3D_FEATURE_LEVEL cand = fl->pFeatureLevelsRequested[i];
         if (cand <= D3D_FEATURE_LEVEL_12_2 && cand > best) best = cand;
      }
      fl->MaxSupportedFeatureLevel = best;
      return best ? S_OK : DXGI_ERROR_UNSUPPORTED;
   }
   if (feat == D3D12_FEATURE_QUERY_META_COMMAND || feat == D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_TYPES) {
      return E_NOTIMPL;
   }
   uint8_t stk[256];
   uint32_t rsz = (uint32_t)(sizeof(struct d3d12_w_check_feature_req) + sz);
   uint8_t *buf = (rsz <= sizeof(stk)) ? stk : malloc(rsz);
   struct d3d12_w_check_feature_req *rq = (struct d3d12_w_check_feature_req *)buf;
   rq->dev_handle = d->remote; rq->feature = (uint32_t)feat; rq->data_size = sz;
   if (sz) memcpy(buf + sizeof(*rq), data, sz);
   uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CHECK_FEATURE, buf, rsz, data, sz, NULL, &rl);
   if (buf != stk) free(buf);
   if (SUCCEEDED(hr)) {
      if (feat == D3D12_FEATURE_D3D12_OPTIONS7 && sz >= sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS7)) {
         ((D3D12_FEATURE_DATA_D3D12_OPTIONS7 *)data)->SamplerFeedbackTier = D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
      } else if (feat == D3D12_FEATURE_D3D12_OPTIONS21 && sz >= sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS21)) {
         ((D3D12_FEATURE_DATA_D3D12_OPTIONS21 *)data)->WorkGraphsTier = D3D12_WORK_GRAPHS_TIER_NOT_SUPPORTED;
      }
   }
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_CreateDescriptorHeap(ID3D12Device14 *This, const D3D12_DESCRIPTOR_HEAP_DESC *desc, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_w_create_desc_heap_req rq = { d->remote, (uint32_t)desc->Type, desc->NumDescriptors, (uint32_t)desc->Flags, desc->NodeMask };
   struct d3d12_w_create_desc_heap_resp rp; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_DESC_HEAP, &rq, sizeof(rq), &rp, sizeof(rp), NULL, &rl);
   if (FAILED(hr) || rl < sizeof(rp)) return FAILED(hr) ? hr : E_FAIL;
   struct px_desc_heap *h = calloc(1, sizeof(*h));
   h->iface.lpVtbl = &g_dheap_vtbl; h->ref = 1; h->remote = rp.heap_handle; h->dev = d; h->desc = *desc;
   h->cpu_start = rp.cpu_start; h->gpu_start = rp.gpu_start;
   ID3D12Device14_AddRef(This);
   hr = ID3D12DescriptorHeap_QueryInterface(&h->iface, riid, ppv);
   ID3D12DescriptorHeap_Release(&h->iface);
   return hr;
}
static UINT STDMETHODCALLTYPE dev_GetDescIncSize(ID3D12Device14 *This, D3D12_DESCRIPTOR_HEAP_TYPE t) {
   struct px_device *d = (struct px_device *)This;
   return ((uint32_t)t < 4U) ? d->desc_inc[t] : 32U;
}
static HRESULT STDMETHODCALLTYPE dev_CreateRootSignature(ID3D12Device14 *This, UINT nm, const void *blob, SIZE_T blen, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   uint32_t rsz = (uint32_t)(sizeof(struct d3d12_w_create_rs_req) + blen);
   uint8_t *buf = malloc(rsz);
   if (!buf) return E_OUTOFMEMORY;
   struct d3d12_w_create_rs_req *rq = (struct d3d12_w_create_rs_req *)buf;
   rq->dev_handle = d->remote; rq->node_mask = nm; rq->blob_size = (uint32_t)blen;
   if (blen && blob) memcpy(buf + sizeof(*rq), blob, blen);
   uint64_t rsh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_ROOT_SIG, buf, rsz, &rsh, 8, NULL, &rl);
   free(buf);
   if (FAILED(hr) || !rsh) return FAILED(hr) ? hr : E_FAIL;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   o->lpVtbl = &g_rs_vtbl; o->ref = 1; o->remote = rsh; o->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12RootSignature_QueryInterface((ID3D12RootSignature *)o, riid, ppv);
   ID3D12RootSignature_Release((ID3D12RootSignature *)o);
   return hr;
}
static void STDMETHODCALLTYPE dev_CreateCBV(ID3D12Device14 *This, const D3D12_CONSTANT_BUFFER_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
   uint64_t dev_h = ((struct px_device *)This)->remote;
   uint32_t has = desc ? 1U : 0U, sz = desc ? desc->SizeInBytes : 0U;
   uint64_t loc = desc ? desc->BufferLocation : 0ULL;
   if (g_sync_mode == 3) {
      uint32_t um = (uint32_t)InterlockedExchange(&g_uav_clear_dirty_slots, 0);
      if (um != 0) {
         struct d3d12_w_create_cbv_req rq = { dev_h, dest.ptr, has, sz, loc };
         vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_CBV, &rq, sizeof(rq), um);
         InterlockedIncrement64(&g_ctrl_ring_gen);
         return;
      }
   }
   if (is_ctrl_batched() && ensure_unix() == 0) {
      ctrl_tape_coalesce_create_cbv(dev_h, dest.ptr, has, sz, loc);
      return;
   }
   struct d3d12_w_create_cbv_req rq = { dev_h, dest.ptr, has, sz, loc };
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_CBV, &rq, sizeof(rq));
}
static void STDMETHODCALLTYPE dev_CreateSRV(ID3D12Device14 *This, ID3D12Resource *res, const D3D12_SHADER_RESOURCE_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
   uint64_t dev_h = ((struct px_device *)This)->remote;
   uint64_t res_h = get_res_remote(res);
   if (g_sync_mode == 3) {
      uint32_t um = (uint32_t)InterlockedExchange(&g_uav_clear_dirty_slots, 0);
      if (um != 0) {
         struct d3d12_w_create_srv_req rq; memset(&rq, 0, sizeof(rq));
         rq.dev_handle = dev_h; rq.res_handle = res_h; rq.cpu_dest = dest.ptr;
         if (desc) { rq.has_desc = 1; memcpy(rq.desc_bytes, desc, sizeof(*desc)); }
         vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_SRV, &rq, sizeof(rq), um);
         InterlockedIncrement64(&g_ctrl_ring_gen);
         return;
      }
   }
   if (is_ctrl_batched() && ensure_unix() == 0) {
      ctrl_tape_coalesce_create_srv(dev_h, res_h, dest.ptr, desc);
      return;
   }
   struct d3d12_w_create_srv_req rq; memset(&rq, 0, sizeof(rq));
   rq.dev_handle = dev_h; rq.res_handle = res_h; rq.cpu_dest = dest.ptr;
   if (desc) { rq.has_desc = 1; memcpy(rq.desc_bytes, desc, sizeof(*desc)); }
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_SRV, &rq, sizeof(rq));
}
static void STDMETHODCALLTYPE dev_CreateUAV(ID3D12Device14 *This, ID3D12Resource *res, ID3D12Resource *cnt, const D3D12_UNORDERED_ACCESS_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
   uint64_t dev_h = ((struct px_device *)This)->remote;
   uint64_t res_h = get_res_remote(res);
   uint64_t cnt_h = get_res_remote(cnt);
   D3D12_UAV_INFO *dst_info = tls_get_capture_uav();
   if (__builtin_expect(dst_info != NULL, 0)) {
      struct d3d12_w_create_uav_req rq; memset(&rq, 0, sizeof(rq));
      rq.dev_handle = dev_h; rq.res_handle = res_h; rq.counter_handle = cnt_h; rq.cpu_dest = dest.ptr;
      if (desc) { rq.has_desc = 1; memcpy(rq.desc_bytes, desc, sizeof(*desc)); }
      tls_set_capture_uav(NULL);
      vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
      D3D12_UAV_INFO cap; memset(&cap, 0, sizeof(cap));
      uint32_t rl = 0;
      if (SUCCEEDED(vm_rpc(D3D12_OP_EXT_CREATE_UAV_CAP, &rq, sizeof(rq), &cap, (uint32_t)sizeof(cap), NULL, &rl)) && rl >= sizeof(cap)) {
         *dst_info = cap;
      }
      return;
   }
   if (g_sync_mode == 3) {
      uint32_t um = (uint32_t)InterlockedExchange(&g_uav_clear_dirty_slots, 0);
      if (um != 0) {
         struct d3d12_w_create_uav_req rq; memset(&rq, 0, sizeof(rq));
         rq.dev_handle = dev_h; rq.res_handle = res_h; rq.counter_handle = cnt_h; rq.cpu_dest = dest.ptr;
         if (desc) { rq.has_desc = 1; memcpy(rq.desc_bytes, desc, sizeof(*desc)); }
         vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_UAV, &rq, sizeof(rq), um);
         InterlockedIncrement64(&g_ctrl_ring_gen);
         return;
      }
   }
   if (is_ctrl_batched() && ensure_unix() == 0) {
      ctrl_tape_coalesce_create_uav(dev_h, res_h, cnt_h, dest.ptr, desc);
      return;
   }
   struct d3d12_w_create_uav_req rq; memset(&rq, 0, sizeof(rq));
   rq.dev_handle = dev_h; rq.res_handle = res_h; rq.counter_handle = cnt_h; rq.cpu_dest = dest.ptr;
   if (desc) { rq.has_desc = 1; memcpy(rq.desc_bytes, desc, sizeof(*desc)); }
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_UAV, &rq, sizeof(rq));
}
static void STDMETHODCALLTYPE dev_CreateRTV(ID3D12Device14 *This, ID3D12Resource *res, const D3D12_RENDER_TARGET_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
   struct d3d12_w_create_rtv_req rq; memset(&rq, 0, sizeof(rq));
   rq.dev_handle = ((struct px_device *)This)->remote; rq.res_handle = get_res_remote(res); rq.cpu_dest = dest.ptr;
   if (desc) { rq.has_desc = 1; memcpy(rq.desc_bytes, desc, sizeof(*desc)); }
   if (g_sync_mode == 3) {
      uint32_t dm = (uint32_t)InterlockedExchange(&g_rtv_dsv_dirty_slots, 0);
      if (dm != 0) {
         vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_RTV, &rq, sizeof(rq), dm);
         InterlockedIncrement64(&g_ctrl_ring_gen);
         return;
      }
   }
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_RTV, &rq, sizeof(rq));
}
static void STDMETHODCALLTYPE dev_CreateDSV(ID3D12Device14 *This, ID3D12Resource *res, const D3D12_DEPTH_STENCIL_VIEW_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
   struct d3d12_w_create_dsv_req rq; memset(&rq, 0, sizeof(rq));
   rq.dev_handle = ((struct px_device *)This)->remote; rq.res_handle = get_res_remote(res); rq.cpu_dest = dest.ptr;
   if (desc) { rq.has_desc = 1; memcpy(rq.desc_bytes, desc, sizeof(*desc)); }
   if (g_sync_mode == 3) {
      uint32_t dm = (uint32_t)InterlockedExchange(&g_rtv_dsv_dirty_slots, 0);
      if (dm != 0) {
         vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_DSV, &rq, sizeof(rq), dm);
         InterlockedIncrement64(&g_ctrl_ring_gen);
         return;
      }
   }
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_DSV, &rq, sizeof(rq));
}
static void STDMETHODCALLTYPE dev_CreateSampler(ID3D12Device14 *This, const D3D12_SAMPLER_DESC *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
   struct d3d12_w_create_sampler_req rq; memset(&rq, 0, sizeof(rq));
   rq.dev_handle = ((struct px_device *)This)->remote; rq.cpu_dest = dest.ptr;
   if (desc) memcpy(rq.desc_bytes, desc, sizeof(*desc));
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_SAMPLER, &rq, sizeof(rq));
}
static void STDMETHODCALLTYPE dev_CopyDescriptors(ID3D12Device14 *This, UINT nd, const D3D12_CPU_DESCRIPTOR_HANDLE *ds, const UINT *dsz, UINT ns, const D3D12_CPU_DESCRIPTOR_HANDLE *ss, const UINT *ssz, D3D12_DESCRIPTOR_HEAP_TYPE ht) {
   if (!nd || !ns) return;
   struct px_device *d = (struct px_device *)This;
   if (is_ctrl_batched() && nd <= 64U && ns <= 256U && (uint32_t)ht < 4U && ensure_unix() == 0) {
      uint32_t inc = d->desc_inc[ht];
      if (inc > 0) {
         ctrl_tape_coalesce_copy_descs(d->remote, nd, ds, dsz, ns, ss, ssz, (uint32_t)ht, inc);
         return;
      }
   }
   size_t tot = sizeof(struct d3d12_w_copy_descs) + (size_t)nd * 8U + (dsz ? (size_t)nd * 4U : 0) + (size_t)ns * 8U + (ssz ? (size_t)ns * 4U : 0);
   uint8_t stk[1024];
   uint8_t *buf = (tot <= sizeof(stk)) ? stk : malloc(tot);
   if (!buf) return;
   struct d3d12_w_copy_descs *rq = (struct d3d12_w_copy_descs *)buf;
   rq->dev_handle = ((struct px_device *)This)->remote;
   rq->num_dst = nd; rq->num_src = ns;
   rq->has_dst_sizes = dsz ? 1U : 0U; rq->has_src_sizes = ssz ? 1U : 0U;
   rq->heap_type = (uint32_t)ht; rq->_pad = 0;
   size_t off = sizeof(*rq);
   if (nd) { memcpy(buf + off, ds, (size_t)nd * 8U); off += (size_t)nd * 8U; }
   if (dsz && nd) { memcpy(buf + off, dsz, (size_t)nd * 4U); off += (size_t)nd * 4U; }
   if (ns) { memcpy(buf + off, ss, (size_t)ns * 8U); off += (size_t)ns * 8U; }
   if (ssz && ns) { memcpy(buf + off, ssz, (size_t)ns * 4U); }
   if (tot <= 1024U * 1024U) {
      if (g_sync_mode == 3) {
         uint32_t wm = 0;
         if (ht == D3D12_DESCRIPTOR_HEAP_TYPE_RTV || ht == D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
            wm = (uint32_t)InterlockedExchange(&g_rtv_dsv_dirty_slots, 0);
         else if (ht == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            wm = (uint32_t)InterlockedExchange(&g_uav_clear_dirty_slots, 0);
         if (wm != 0) {
            vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_COPY_DESCRIPTORS, buf, (uint32_t)tot, wm);
            InterlockedIncrement64(&g_ctrl_ring_gen);
            if (buf != stk) free(buf);
            return;
         }
      }
      vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_COPY_DESCRIPTORS, buf, (uint32_t)tot);
   } else { vm_ring_drain(D3D12_ALL_RING_MASK); vm_rpc(D3D12_OP_COPY_DESCRIPTORS, buf, (uint32_t)tot, NULL, 0, NULL, NULL); }
   if (buf != stk) free(buf);
}
static void STDMETHODCALLTYPE dev_CopyDescriptorsSimple(ID3D12Device14 *This, UINT n, D3D12_CPU_DESCRIPTOR_HANDLE dst, D3D12_CPU_DESCRIPTOR_HANDLE src, D3D12_DESCRIPTOR_HEAP_TYPE ht) {
   if (!n) return;
   struct px_device *d = (struct px_device *)This;
   if (g_sync_mode == 3) {
      uint32_t wm = 0;
      if (ht == D3D12_DESCRIPTOR_HEAP_TYPE_RTV || ht == D3D12_DESCRIPTOR_HEAP_TYPE_DSV)
         wm = (uint32_t)InterlockedExchange(&g_rtv_dsv_dirty_slots, 0);
      else if (ht == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
         wm = (uint32_t)InterlockedExchange(&g_uav_clear_dirty_slots, 0);
      if (wm != 0) {
         struct d3d12_w_copy_desc_simple rq = { d->remote, dst.ptr, src.ptr, n, (uint32_t)ht };
         vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_COPY_DESC_SIMPLE, &rq, sizeof(rq), wm);
         InterlockedIncrement64(&g_ctrl_ring_gen);
         return;
      }
   }
   if (is_ctrl_batched() && ensure_unix() == 0) {
      uint32_t inc = ((uint32_t)ht < 4U) ? d->desc_inc[ht] : 0U;
      ctrl_tape_coalesce_copy_desc_simple(d->remote, dst.ptr, src.ptr, n, (uint32_t)ht, inc);
      return;
   }
   struct d3d12_w_copy_desc_simple rq = { d->remote, dst.ptr, src.ptr, n, (uint32_t)ht };
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_COPY_DESC_SIMPLE, &rq, sizeof(rq));
}
/* Host-side deterministic caches for GetResourceAllocationInfo (n==1) and GetCopyableFootprints1 */
struct px_rd1_key {
   uint64_t dev_handle;
   uint64_t alignment;
   uint64_t width;
   uint32_t extra0;       /* visible_mask or first_subres */
   uint32_t extra1;       /* 0 or num_subres */
   uint32_t dimension;
   uint32_t height;
   uint16_t depth_or_array;
   uint16_t mip_levels;
   uint32_t format;
   uint32_t sample_count;
   uint32_t sample_quality;
   uint32_t layout;
   uint32_t flags;
   uint32_t mip_w, mip_h, mip_d;
};
static inline void fill_rd1_key(struct px_rd1_key *k, uint64_t dev, uint32_t e0, uint32_t e1, const D3D12_RESOURCE_DESC1 *d) {
   memset(k, 0, sizeof(*k));
   k->dev_handle = dev; k->alignment = d->Alignment; k->width = d->Width;
   k->extra0 = e0; k->extra1 = e1;
   k->dimension = (uint32_t)d->Dimension; k->height = d->Height;
   k->depth_or_array = d->DepthOrArraySize; k->mip_levels = d->MipLevels;
   k->format = (uint32_t)d->Format; k->sample_count = d->SampleDesc.Count;
   k->sample_quality = d->SampleDesc.Quality; k->layout = (uint32_t)d->Layout;
   k->flags = (uint32_t)d->Flags;
   k->mip_w = d->SamplerFeedbackMipRegion.Width;
   k->mip_h = d->SamplerFeedbackMipRegion.Height;
   k->mip_d = d->SamplerFeedbackMipRegion.Depth;
}
static inline uint64_t hash_rd1_key(const struct px_rd1_key *k) {
   const uint8_t *p = (const uint8_t *)k;
   uint64_t h = 14695981039346656037ULL;
   for (size_t i = 0; i < sizeof(*k); i++) { h ^= p[i]; h *= 1099511628211ULL; }
   return h;
}
#define ALLOC_CACHE_SLOTS 1024U
struct alloc_cache_ent { uint32_t valid; uint8_t has_i1; struct px_rd1_key key; D3D12_RESOURCE_ALLOCATION_INFO val; D3D12_RESOURCE_ALLOCATION_INFO1 val1; };
static SRWLOCK g_alloc_cache_lock = SRWLOCK_INIT;
static struct alloc_cache_ent g_alloc_cache[ALLOC_CACHE_SLOTS];

static D3D12_RESOURCE_ALLOCATION_INFO *dev_get_alloc_info_common(
   struct px_device *d, D3D12_RESOURCE_ALLOCATION_INFO *ret, UINT vm, UINT n,
   const D3D12_RESOURCE_DESC1 *descs1, D3D12_RESOURCE_ALLOCATION_INFO1 *out_i1)
{
   struct px_rd1_key ck;
   uint32_t cslot = 0;
   bool can_cache = (n == 1U && descs1);
   if (can_cache) {
      fill_rd1_key(&ck, d->remote, vm, 0, &descs1[0]);
      cslot = (uint32_t)(hash_rd1_key(&ck) & (ALLOC_CACHE_SLOTS - 1U));
      AcquireSRWLockShared(&g_alloc_cache_lock);
      if (g_alloc_cache[cslot].valid && memcmp(&g_alloc_cache[cslot].key, &ck, sizeof(ck)) == 0 &&
          (!out_i1 || g_alloc_cache[cslot].has_i1)) {
         *ret = g_alloc_cache[cslot].val;
         if (out_i1) *out_i1 = g_alloc_cache[cslot].val1;
         ReleaseSRWLockShared(&g_alloc_cache_lock);
         return ret;
      }
      ReleaseSRWLockShared(&g_alloc_cache_lock);
   }
   size_t rsz = sizeof(struct d3d12_w_get_alloc_info_req) + (size_t)n * sizeof(D3D12_RESOURCE_DESC1);
   uint8_t stk[1024];
   uint8_t *buf = (rsz <= sizeof(stk)) ? stk : malloc(rsz);
   struct d3d12_w_get_alloc_info_req *rq = (struct d3d12_w_get_alloc_info_req *)buf;
   rq->dev_handle = d->remote; rq->visible_mask = vm; rq->num_descs = n;
   rq->want_info1 = out_i1 ? 1U : 0U; rq->desc1_size = (uint32_t)sizeof(D3D12_RESOURCE_DESC1);
   if (n) memcpy(buf + sizeof(*rq), descs1, (size_t)n * sizeof(D3D12_RESOURCE_DESC1));
   size_t resp_sz = sizeof(D3D12_RESOURCE_ALLOCATION_INFO) + (out_i1 ? (size_t)n * sizeof(D3D12_RESOURCE_ALLOCATION_INFO1) : 0);
   uint8_t rstk[1024];
   uint8_t *rbuf = (resp_sz <= sizeof(rstk)) ? rstk : malloc(resp_sz);
   uint32_t rl = 0;
   memset(ret, 0, sizeof(*ret));
   if (SUCCEEDED(vm_rpc_no_flush(D3D12_OP_GET_RES_ALLOC_INFO, buf, (uint32_t)rsz, rbuf, (uint32_t)resp_sz, NULL, &rl)) && rl >= sizeof(*ret)) {
      memcpy(ret, rbuf, sizeof(*ret));
      bool got_i1 = (out_i1 && rl >= resp_sz);
      if (got_i1) memcpy(out_i1, rbuf + sizeof(*ret), (size_t)n * sizeof(D3D12_RESOURCE_ALLOCATION_INFO1));
      if (can_cache && ret->SizeInBytes != UINT64_MAX) {
         AcquireSRWLockExclusive(&g_alloc_cache_lock);
         bool same = (g_alloc_cache[cslot].valid && memcmp(&g_alloc_cache[cslot].key, &ck, sizeof(ck)) == 0);
         g_alloc_cache[cslot].key = ck;
         g_alloc_cache[cslot].val = *ret;
         if (got_i1) {
            g_alloc_cache[cslot].val1 = *out_i1;
            g_alloc_cache[cslot].has_i1 = 1;
         } else if (!same) {
            g_alloc_cache[cslot].has_i1 = 0;
         }
         g_alloc_cache[cslot].valid = 1;
         ReleaseSRWLockExclusive(&g_alloc_cache_lock);
      }
   }
   if (buf != stk) free(buf);
   if (rbuf != rstk) free(rbuf);
   return ret;
}
static D3D12_RESOURCE_ALLOCATION_INFO *STDMETHODCALLTYPE dev_GetResAllocInfo(ID3D12Device14 *This, D3D12_RESOURCE_ALLOCATION_INFO *ret, UINT vm, UINT n, const D3D12_RESOURCE_DESC *ds) {
   if (!n) return dev_get_alloc_info_common((struct px_device *)This, ret, vm, 0, NULL, NULL);
   D3D12_RESOURCE_DESC1 stk[16];
   D3D12_RESOURCE_DESC1 *d1 = (n <= 16U) ? stk : malloc((size_t)n * sizeof(*d1));
   for (UINT i = 0; i < n; i++) res_desc0_to_1(&ds[i], &d1[i]);
   dev_get_alloc_info_common((struct px_device *)This, ret, vm, n, d1, NULL);
   if (d1 != stk) free(d1);
   return ret;
}
static D3D12_HEAP_PROPERTIES *STDMETHODCALLTYPE dev_GetCustomHeapProps(ID3D12Device14 *This, D3D12_HEAP_PROPERTIES *ret, UINT nm, D3D12_HEAP_TYPE ht) {
   struct px_device *d = (struct px_device *)This;
   uint32_t hti = (uint32_t)ht;
   if (nm <= 1U && hti < 6U && __atomic_load_n(&d->custom_heap_cached[hti], __ATOMIC_ACQUIRE)) {
      *ret = d->custom_heap_props[hti];
      return ret;
   }
   uint8_t req[16];
   memcpy(req, &d->remote, 8);
   memcpy(req + 8, &nm, 4);
   memcpy(req + 12, &hti, 4);
   D3D12_HEAP_PROPERTIES hp;
   memset(&hp, 0, sizeof(hp));
   uint32_t rl = 0;
   if (SUCCEEDED(vm_rpc(D3D12_OP_GET_CUSTOM_HEAP_PROPS, req, sizeof(req), &hp, (uint32_t)sizeof(hp), NULL, &rl)) && rl >= sizeof(hp)) {
      *ret = hp;
      if (nm <= 1U && hti < 6U) {
         d->custom_heap_props[hti] = hp;
         __atomic_store_n(&d->custom_heap_cached[hti], true, __ATOMIC_RELEASE);
      }
      return ret;
   }
   memset(ret, 0, sizeof(*ret));
   ret->Type = D3D12_HEAP_TYPE_CUSTOM;
   ret->CreationNodeMask = nm ? nm : 1U;
   ret->VisibleNodeMask = nm ? nm : 1U;
   if (ht == D3D12_HEAP_TYPE_UPLOAD) {
      ret->CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
      ret->MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
   } else if (ht == D3D12_HEAP_TYPE_READBACK) {
      ret->CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
      ret->MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
   } else {
      ret->CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE;
      ret->MemoryPoolPreference = D3D12_MEMORY_POOL_L1;
   }
   return ret;
}
static void fill_async_res_desc(struct d3d12_w_res_desc *ad, const D3D12_RESOURCE_DESC1 *rd1, bool is_buf) {
   ad->dimension = (uint32_t)rd1->Dimension;
   ad->alignment = rd1->Alignment ? rd1->Alignment :
      (is_buf ? 65536ULL : ((rd1->SampleDesc.Count > 1U) ? 4194304ULL : 65536ULL));
   ad->width = rd1->Width;
   ad->height = is_buf ? 1U : rd1->Height;
   ad->depth_or_array = is_buf ? 1U : rd1->DepthOrArraySize;
   uint16_t mips = is_buf ? 1U : rd1->MipLevels;
   if (mips == 0) {
      mips = 1;
      uint64_t mx = rd1->Width;
      if (rd1->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D && rd1->Height > mx) mx = rd1->Height;
      if (rd1->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && rd1->DepthOrArraySize > mx) mx = rd1->DepthOrArraySize;
      while (mx > 1ULL) { mx >>= 1; mips++; }
   }
   ad->mip_levels = mips;
   ad->format = (uint32_t)rd1->Format;
   ad->sample_count = rd1->SampleDesc.Count ? rd1->SampleDesc.Count : 1U;
   ad->sample_quality = rd1->SampleDesc.Quality;
   ad->layout = (uint32_t)rd1->Layout;
   ad->flags = (uint32_t)rd1->Flags;
}

static HRESULT dev_create_placed_common(struct px_device *d, uint32_t api_ver, ID3D12Heap *heap, UINT64 hoff,
   const D3D12_RESOURCE_DESC1 *rd1, uint32_t init_state, const D3D12_CLEAR_VALUE *cv,
   UINT32 ncf, const DXGI_FORMAT *cf, REFIID riid, void **ppv);

static void pool_quar_drain_locked(struct px_device *d, bool force_all) {
   uint64_t cur_ep = (uint64_t)InterlockedCompareExchange64(&d->pool_present_epoch, 0, 0);
   uint64_t cur_ms = GetTickCount64();
   while (d->pool_quar_cnt > 0) {
      struct buf_pool_quar *q = &d->pool_quar[d->pool_quar_head];
      if (!force_all && (cur_ep < q->release_epoch + 16ULL || (cur_ms - q->release_ms) < 1500ULL))
         break;
      if (q->kind == POOL_KIND_DEFAULT) {
         for (uint32_t k = 0; k < q->nblks; k++) {
            uint32_t bi = (uint32_t)q->blk + k;
            if (q->slab >= 0 && q->slab < CBUF_POOL_SLABS && bi < CBUF_POOL_BLOCKS)
               d->cbuf_bmap[q->slab][bi >> 6] &= ~(1ULL << (bi & 63U));
         }
      } else if (q->kind == POOL_KIND_UPLOAD) {
         for (uint32_t k = 0; k < q->nblks; k++) {
            uint32_t bi = (uint32_t)q->blk + k;
            if (q->slab >= 0 && q->slab < UP_POOL_SLABS && bi < UP_POOL_BLOCKS)
               d->up_bmap[q->slab][bi >> 6] &= ~(1ULL << (bi & 63U));
         }
      }
      d->pool_quar_head = (d->pool_quar_head + 1U) % BUF_POOL_QUAR_CAP;
      d->pool_quar_cnt--;
   }
}

static bool cbuf_pool_alloc(struct px_device *d, uint16_t nblks, bool allow_reused,
                            int8_t *out_slab, uint16_t *out_blk, struct px_heap **out_heap) {
   if (nblks == 0 || nblks > CBUF_POOL_BLOCKS) return false;
   AcquireSRWLockExclusive(&d->cbuf_lock);
   pool_quar_drain_locked(d, false);
   for (int s = 0; s < CBUF_POOL_SLABS; s++) {
      if (!d->cbuf_heaps[s]) {
         D3D12_HEAP_DESC hd;
         memset(&hd, 0, sizeof(hd));
         hd.SizeInBytes = (UINT64)CBUF_POOL_BLOCKS * 65536ULL;
         hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
         hd.Alignment = 65536ULL;
         hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
         struct d3d12_w_create_heap_req hrq = {
            d->remote, hd.SizeInBytes, (uint32_t)hd.Properties.Type, (uint32_t)hd.Properties.CPUPageProperty,
            (uint32_t)hd.Properties.MemoryPoolPreference, hd.Properties.CreationNodeMask,
            hd.Properties.VisibleNodeMask, (uint32_t)hd.Flags, hd.Alignment
         };
         struct d3d12_w_create_heap_resp hrp = { 0 };
         uint32_t rl = 0;
         HRESULT hr = vm_rpc_no_flush(D3D12_OP_CREATE_HEAP, &hrq, sizeof(hrq), &hrp, sizeof(hrp), NULL, &rl);
         if (FAILED(hr) || !hrp.heap_handle || rl < 16U || !hrp.base_gpu_va) {
            if (SUCCEEDED(hr) && hrp.heap_handle) vm_release_guest_obj(hrp.heap_handle, 0);
            break;
         }
         struct px_heap *nh = calloc(1, sizeof(*nh));
         if (!nh) { vm_release_guest_obj(hrp.heap_handle, 0); break; }
         nh->iface.lpVtbl = &g_heap_vtbl;
         nh->ref = 1;
         nh->remote = hrp.heap_handle;
         nh->dev = NULL; /* owned by px_device without refcycle */
         nh->desc = hd;
         nh->base_gpu_va = hrp.base_gpu_va;
         nh->base_gram_off = UINT64_MAX;
         d->cbuf_heaps[s] = nh;
      }
      uint32_t start = (s == 0) ? (d->cbuf_rover % CBUF_POOL_BLOCKS) : 0U;
      for (int pass = 0; pass < 2; pass++) {
         uint32_t lo = (pass == 0) ? start : 0U;
         uint32_t hi = (pass == 0) ? CBUF_POOL_BLOCKS : start;
         uint32_t run = 0, run_start = lo;
         for (uint32_t i = lo; i < hi; ) {
            uint32_t w = i >> 6, bit = i & 63U;
            uint64_t occ = d->cbuf_bmap[s][w];
            if (!allow_reused) occ |= d->cbuf_ever_used[s][w];
            if (occ == ~0ULL) { run = 0; i = (w + 1U) << 6; continue; }
            if ((occ & (1ULL << bit)) == 0ULL) {
               if (run == 0) run_start = i;
               if (++run == nblks) {
                  for (uint32_t k = 0; k < nblks; k++) {
                     uint32_t bi = run_start + k;
                     d->cbuf_bmap[s][bi >> 6] |= (1ULL << (bi & 63U));
                     d->cbuf_ever_used[s][bi >> 6] |= (1ULL << (bi & 63U));
                  }
                  if (s == 0) d->cbuf_rover = (run_start + nblks) % CBUF_POOL_BLOCKS;
                  *out_slab = (int8_t)s;
                  *out_blk = (uint16_t)run_start;
                  *out_heap = d->cbuf_heaps[s];
                  ReleaseSRWLockExclusive(&d->cbuf_lock);
                  return true;
               }
            } else {
               run = 0;
            }
            i++;
         }
         if (lo == 0U) break;
      }
   }
   ReleaseSRWLockExclusive(&d->cbuf_lock);
   return false;
}

static void cbuf_pool_free(struct px_device *d, int8_t slab, uint16_t blk, uint16_t nblks) {
   if (slab < 0 || slab >= CBUF_POOL_SLABS) return;
   AcquireSRWLockExclusive(&d->cbuf_lock);
   for (uint32_t k = 0; k < nblks; k++) {
      uint32_t bi = (uint32_t)blk + k;
      if (bi < CBUF_POOL_BLOCKS) d->cbuf_bmap[slab][bi >> 6] &= ~(1ULL << (bi & 63U));
   }
   ReleaseSRWLockExclusive(&d->cbuf_lock);
}

static bool up_pool_alloc(struct px_device *d, uint16_t nblks,
                          int8_t *out_slab, uint16_t *out_blk, struct px_heap **out_heap) {
   if (nblks == 0 || nblks > UP_POOL_BLOCKS) return false;
   AcquireSRWLockExclusive(&d->cbuf_lock);
   pool_quar_drain_locked(d, false);
   for (int s = 0; s < UP_POOL_SLABS; s++) {
      if (!d->up_heaps[s]) {
         D3D12_HEAP_DESC hd;
         memset(&hd, 0, sizeof(hd));
         hd.SizeInBytes = (UINT64)UP_POOL_BLOCKS * 65536ULL;
         hd.Properties.Type = D3D12_HEAP_TYPE_UPLOAD;
         hd.Alignment = 65536ULL;
         hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
         struct d3d12_w_create_heap_req hrq = {
            d->remote, hd.SizeInBytes, (uint32_t)hd.Properties.Type, (uint32_t)hd.Properties.CPUPageProperty,
            (uint32_t)hd.Properties.MemoryPoolPreference, hd.Properties.CreationNodeMask,
            hd.Properties.VisibleNodeMask, (uint32_t)hd.Flags, hd.Alignment
         };
         struct d3d12_w_create_heap_resp hrp = { 0 };
         uint32_t rl = 0;
         HRESULT hr = vm_rpc_no_flush(D3D12_OP_CREATE_HEAP, &hrq, sizeof(hrq), &hrp, sizeof(hrp), NULL, &rl);
         if (FAILED(hr) || !hrp.heap_handle || rl < sizeof(hrp) ||
             !hrp.base_gpu_va || hrp.base_gram_off == UINT64_MAX) {
            if (SUCCEEDED(hr) && hrp.heap_handle) vm_release_guest_obj(hrp.heap_handle, 0);
            break;
         }
         struct px_heap *nh = calloc(1, sizeof(*nh));
         if (!nh) { vm_release_guest_obj(hrp.heap_handle, 0); break; }
         nh->iface.lpVtbl = &g_heap_vtbl;
         nh->ref = 1;
         nh->remote = hrp.heap_handle;
         nh->dev = NULL;
         nh->desc = hd;
         nh->base_gpu_va = hrp.base_gpu_va;
         nh->base_gram_off = hrp.base_gram_off;
         d->up_heaps[s] = nh;
      }
      uint32_t start = (s == 0) ? (d->up_rover % UP_POOL_BLOCKS) : 0U;
      for (int pass = 0; pass < 2; pass++) {
         uint32_t lo = (pass == 0) ? start : 0U;
         uint32_t hi = (pass == 0) ? UP_POOL_BLOCKS : start;
         uint32_t run = 0, run_start = lo;
         for (uint32_t i = lo; i < hi; ) {
            uint32_t w = i >> 6, bit = i & 63U;
            uint64_t occ = d->up_bmap[s][w];
            if (occ == ~0ULL) { run = 0; i = (w + 1U) << 6; continue; }
            if ((occ & (1ULL << bit)) == 0ULL) {
               if (run == 0) run_start = i;
               if (++run == nblks) {
                  for (uint32_t k = 0; k < nblks; k++) {
                     uint32_t bi = run_start + k;
                     d->up_bmap[s][bi >> 6] |= (1ULL << (bi & 63U));
                  }
                  if (s == 0) d->up_rover = (run_start + nblks) % UP_POOL_BLOCKS;
                  *out_slab = (int8_t)s;
                  *out_blk = (uint16_t)run_start;
                  *out_heap = d->up_heaps[s];
                  ReleaseSRWLockExclusive(&d->cbuf_lock);
                  return true;
               }
            } else {
               run = 0;
            }
            i++;
         }
         if (lo == 0U) break;
      }
   }
   ReleaseSRWLockExclusive(&d->cbuf_lock);
   return false;
}

static void up_pool_free(struct px_device *d, int8_t slab, uint16_t blk, uint16_t nblks) {
   if (slab < 0 || slab >= UP_POOL_SLABS) return;
   AcquireSRWLockExclusive(&d->cbuf_lock);
   for (uint32_t k = 0; k < nblks; k++) {
      uint32_t bi = (uint32_t)blk + k;
      if (bi < UP_POOL_BLOCKS) d->up_bmap[slab][bi >> 6] &= ~(1ULL << (bi & 63U));
   }
   ReleaseSRWLockExclusive(&d->cbuf_lock);
}

static HRESULT dev_create_committed_common(struct px_device *d, uint32_t api_ver,
   const D3D12_HEAP_PROPERTIES *hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC1 *rd1,
   uint32_t init_state, const D3D12_CLEAR_VALUE *cv, UINT32 ncf, const DXGI_FORMAT *cf, REFIID riid, void **ppv)
{
   size_t rsz = sizeof(struct d3d12_w_create_committed_ex_req) + sizeof(D3D12_RESOURCE_DESC1) + (cf ? (size_t)ncf * 4U : 0);
   bool is_buf = (rd1->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
   bool not_shared = !(hf & (D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER));

   /* WS3C Part A: zero-RPC async GPU-only committed textures */
   bool async_tex_ok = (is_ctrl_batched() && ppv && !is_buf && not_shared &&
      (hp->Type == D3D12_HEAP_TYPE_DEFAULT ||
       (hp->Type == D3D12_HEAP_TYPE_CUSTOM && hp->CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE)) &&
      rsz + sizeof(uint64_t) <= 2048U);
   if (async_tex_ok) {
      uint64_t ah = async_res_id_alloc();
      if (ah) {
         size_t asz = sizeof(struct d3d12_w_create_committed_async_req) + sizeof(D3D12_RESOURCE_DESC1) + (cf ? (size_t)ncf * 4U : 0);
         uint8_t astk[512];
         uint8_t *abuf = (asz <= sizeof(astk)) ? astk : malloc(asz);
         if (abuf) {
            struct d3d12_w_create_committed_async_req *arq = (struct d3d12_w_create_committed_async_req *)abuf;
            memset(arq, 0, sizeof(*arq));
            arq->async_handle = ah;
            arq->base.dev_handle = d->remote; arq->base.api_ver = api_ver;
            arq->base.heap_type = (uint32_t)hp->Type; arq->base.cpu_page_prop = (uint32_t)hp->CPUPageProperty;
            arq->base.mem_pool_pref = (uint32_t)hp->MemoryPoolPreference;
            arq->base.creation_node_mask = hp->CreationNodeMask; arq->base.visible_node_mask = hp->VisibleNodeMask;
            arq->base.heap_flags = (uint32_t)hf; arq->base.initial_state = init_state;
            arq->base.num_castable_fmts = cf ? ncf : 0; arq->base.desc1_size = (uint32_t)sizeof(D3D12_RESOURCE_DESC1);
            if (cv) {
               bool depth = (rd1->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || is_depth_format(cv->Format);
               arq->base.has_clear = depth ? 2U : 1U;
               arq->base.clear_format = (uint32_t)cv->Format;
               if (depth) { arq->base.clear_color[0] = cv->DepthStencil.Depth; arq->base.clear_stencil = cv->DepthStencil.Stencil; }
               else memcpy(arq->base.clear_color, cv->Color, 16);
            }
            memcpy(abuf + sizeof(*arq), rd1, sizeof(*rd1));
            if (cf && ncf) memcpy(abuf + sizeof(*arq) + sizeof(*rd1), cf, (size_t)ncf * 4U);
            vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_COMMITTED_RES_ASYNC, abuf, (uint32_t)asz);
            if (abuf != astk) free(abuf);

            struct d3d12_w_create_res_resp rp;
            memset(&rp, 0, sizeof(rp));
            rp.res_handle = ah;
            rp.gpu_va = 0ULL;
            rp.map_gram_off = UINT64_MAX;
            rp.map_size = rd1->Width;
            fill_async_res_desc(&rp.actual_desc, rd1, false);
            return wrap_new_resource(d, &rp, hp, hf, rd1, riid, ppv);
         }
         async_res_id_free(ah);
      }
   }

   /* WS3C Part B: zero-RPC sub-allocated transient DEFAULT buffers (<= 8 MiB) via placed async.
    * Exclude DXR acceleration structures: vkd3d-proton caches VkAccelerationStructureKHR views on
    * the backing VkBuffer's view_map until the heap itself is destroyed, so pooling committed
    * BLAS/TLAS buffers onto persistent cbuf_heaps leaks ZONE_DMA32 AS handles and risks slice
    * reuse collisions across streaming pass transitions. */
#ifndef D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE
#define D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE 0x100U
#endif
#ifndef D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE
#define D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE 0x400000U
#endif
   bool is_rtas = ((uint32_t)rd1->Flags & (uint32_t)D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE) != 0U ||
                  (api_ver < 3U && (init_state & (uint32_t)D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) != 0U);
   if (is_ctrl_batched() && ppv && is_buf && !is_rtas && hp->Type == D3D12_HEAP_TYPE_DEFAULT &&
       not_shared && rd1->Width > 0 && rd1->Width <= (8ULL << 20) &&
       rd1->Alignment <= 65536ULL && !cv) {
      uint16_t nblks = (uint16_t)((rd1->Width + 65535ULL) >> 16);
      bool allow_reused = (hf & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED) != 0;
      int8_t slab = -1; uint16_t blk = 0; struct px_heap *sh = NULL;
      if (cbuf_pool_alloc(d, nblks, allow_reused, &slab, &blk, &sh)) {
         /* Map committed API ver (2=STATES, 3=LAYOUT) -> placed API ver (1=STATES, 2=LAYOUT) */
         uint32_t placed_ver = (api_ver >= 3U) ? 2U : (api_ver >= 1U ? 1U : 0U);
         HRESULT phr = dev_create_placed_common(d, placed_ver, (ID3D12Heap *)&sh->iface,
                                                (uint64_t)blk * 65536ULL, rd1, init_state,
                                                NULL, ncf, cf, riid, ppv);
         if (SUCCEEDED(phr) && *ppv) {
            struct px_resource *pr = (struct px_resource *)(*ppv);
            pr->pool_kind = POOL_KIND_DEFAULT;
            pr->pool_slab = slab;
            pr->pool_blk = blk;
            pr->pool_nblks = nblks;
            return phr;
         }
         cbuf_pool_free(d, slab, blk, nblks);
      }
   }

   /* WS3C Part B2: zero-RPC sub-allocated transient UPLOAD buffers (<= 4 MiB) via placed async */
   if (is_ctrl_batched() && ppv && is_buf && hp->Type == D3D12_HEAP_TYPE_UPLOAD &&
       not_shared && rd1->Width > 0 && rd1->Width <= (4ULL << 20) &&
       rd1->Alignment <= 65536ULL && !cv) {
      uint16_t nblks = (uint16_t)((rd1->Width + 65535ULL) >> 16);
      int8_t slab = -1; uint16_t blk = 0; struct px_heap *sh = NULL;
      if (up_pool_alloc(d, nblks, &slab, &blk, &sh)) {
         uint32_t placed_ver = (api_ver >= 3U) ? 2U : (api_ver >= 1U ? 1U : 0U);
         HRESULT phr = dev_create_placed_common(d, placed_ver, (ID3D12Heap *)&sh->iface,
                                                (uint64_t)blk * 65536ULL, rd1, init_state,
                                                NULL, ncf, cf, riid, ppv);
         if (SUCCEEDED(phr) && *ppv) {
            struct px_resource *pr = (struct px_resource *)(*ppv);
            pr->pool_kind = POOL_KIND_UPLOAD;
            pr->pool_slab = slab;
            pr->pool_blk = blk;
            pr->pool_nblks = nblks;
            return phr;
         }
         up_pool_free(d, slab, blk, nblks);
      }
   }

   /* WS3C Part C: non-flushing fallback so large/CPU-visible allocs don't flush g_ctrl_tape */
   uint8_t stk[512];
   uint8_t *buf = (rsz <= sizeof(stk)) ? stk : malloc(rsz);
   struct d3d12_w_create_committed_ex_req *rq = (struct d3d12_w_create_committed_ex_req *)buf;
   memset(rq, 0, sizeof(*rq));
   rq->dev_handle = d->remote; rq->api_ver = api_ver;
   rq->heap_type = (uint32_t)hp->Type; rq->cpu_page_prop = (uint32_t)hp->CPUPageProperty;
   rq->mem_pool_pref = (uint32_t)hp->MemoryPoolPreference;
   rq->creation_node_mask = hp->CreationNodeMask; rq->visible_node_mask = hp->VisibleNodeMask;
   rq->heap_flags = (uint32_t)hf; rq->initial_state = init_state;
   rq->num_castable_fmts = cf ? ncf : 0; rq->desc1_size = (uint32_t)sizeof(D3D12_RESOURCE_DESC1);
   if (cv) {
      bool depth = (rd1->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || is_depth_format(cv->Format);
      rq->has_clear = depth ? 2U : 1U;
      rq->clear_format = (uint32_t)cv->Format;
      if (depth) { rq->clear_color[0] = cv->DepthStencil.Depth; rq->clear_stencil = cv->DepthStencil.Stencil; }
      else memcpy(rq->clear_color, cv->Color, 16);
   }
   memcpy(buf + sizeof(*rq), rd1, sizeof(*rd1));
   if (cf && ncf) memcpy(buf + sizeof(*rq) + sizeof(*rd1), cf, (size_t)ncf * 4U);
   struct d3d12_w_create_res_resp rp; uint32_t rl = 0;
   HRESULT hr = vm_rpc_no_flush(D3D12_OP_CREATE_COMMITTED_EX, buf, (uint32_t)rsz, &rp, sizeof(rp), NULL, &rl);
   if (buf != stk) free(buf);
   if (FAILED(hr) || rl < sizeof(rp)) return FAILED(hr) ? hr : E_FAIL;
   return wrap_new_resource(d, &rp, hp, hf, rd1, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateCommittedResource(ID3D12Device14 *This, const D3D12_HEAP_PROPERTIES *hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE *cv, REFIID riid, void **ppv) {
   D3D12_RESOURCE_DESC1 rd1; res_desc0_to_1(desc, &rd1);
   return dev_create_committed_common((struct px_device *)This, 0, hp, hf, &rd1, (uint32_t)st, cv, 0, NULL, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateHeap(ID3D12Device14 *This, const D3D12_HEAP_DESC *desc, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_w_create_heap_req rq = {
      d->remote, desc->SizeInBytes, (uint32_t)desc->Properties.Type, (uint32_t)desc->Properties.CPUPageProperty,
      (uint32_t)desc->Properties.MemoryPoolPreference, desc->Properties.CreationNodeMask,
      desc->Properties.VisibleNodeMask, (uint32_t)desc->Flags, desc->Alignment
   };
   struct d3d12_w_create_heap_resp rp = { 0 }; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_HEAP, &rq, sizeof(rq), &rp, sizeof(rp), NULL, &rl);
   if (FAILED(hr) || !rp.heap_handle) return FAILED(hr) ? hr : E_FAIL;
   struct px_heap *h = calloc(1, sizeof(*h));
   h->iface.lpVtbl = &g_heap_vtbl; h->ref = 1; h->remote = rp.heap_handle; h->dev = d; h->desc = *desc;
   h->base_gpu_va = (rl >= 16U) ? rp.base_gpu_va : 0ULL;
   h->base_gram_off = (rl >= sizeof(rp)) ? rp.base_gram_off : UINT64_MAX;
   ID3D12Device14_AddRef(This);
   hr = ID3D12Heap1_QueryInterface(&h->iface, riid, ppv);
   ID3D12Heap1_Release(&h->iface);
   return hr;
}
static HRESULT dev_create_placed_common(struct px_device *d, uint32_t api_ver, ID3D12Heap *heap, UINT64 hoff,
   const D3D12_RESOURCE_DESC1 *rd1, uint32_t init_state, const D3D12_CLEAR_VALUE *cv,
   UINT32 ncf, const DXGI_FORMAT *cf, REFIID riid, void **ppv)
{
   struct px_heap *ph = (struct px_heap *)heap;
   size_t rsz = sizeof(struct d3d12_w_create_placed_res_req) + sizeof(D3D12_RESOURCE_DESC1) + (cf ? (size_t)ncf * 4U : 0);

   /* Async zero-RPC fast path for BOTH GPU-only (DEFAULT / non-CPU CUSTOM) textures & buffers
    * AND CPU-visible (UPLOAD / READBACK / CPU-visible CUSTOM) placed buffers when heap base VA & CMA offset are known! */
   bool is_buf = (rd1->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER);
   bool heap_gpu_only = ph && (
       ph->desc.Properties.Type == D3D12_HEAP_TYPE_DEFAULT ||
       (ph->desc.Properties.Type == D3D12_HEAP_TYPE_CUSTOM &&
        ph->desc.Properties.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE));
   bool heap_cpu_vis = ph && (
       ph->desc.Properties.Type == D3D12_HEAP_TYPE_UPLOAD ||
       ph->desc.Properties.Type == D3D12_HEAP_TYPE_READBACK ||
       (ph->desc.Properties.Type == D3D12_HEAP_TYPE_CUSTOM &&
        ph->desc.Properties.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE));
   bool async_gpu_ok = heap_gpu_only &&
       (!is_buf || (ph->base_gpu_va != 0ULL && hoff + rd1->Width <= ph->desc.SizeInBytes));
   bool async_cpu_ok = heap_cpu_vis && is_buf &&
       ph->base_gpu_va != 0ULL && ph->base_gram_off != UINT64_MAX &&
       hoff + rd1->Width <= ph->desc.SizeInBytes;
   bool async_ok = (is_ctrl_batched() && ppv && ph &&
       hoff < ph->desc.SizeInBytes &&
       rsz + sizeof(uint64_t) <= 2048U &&
       (async_gpu_ok || async_cpu_ok));
   if (async_ok) {
      uint64_t ah = async_res_id_alloc();
      if (ah) {
         size_t asz = sizeof(struct d3d12_w_create_placed_async_req) + sizeof(D3D12_RESOURCE_DESC1) + (cf ? (size_t)ncf * 4U : 0);
         uint8_t astk[512];
         uint8_t *abuf = (asz <= sizeof(astk)) ? astk : malloc(asz);
         if (abuf) {
            struct d3d12_w_create_placed_async_req *arq = (struct d3d12_w_create_placed_async_req *)abuf;
            memset(arq, 0, sizeof(*arq));
            arq->async_handle = ah;
            arq->base.dev_handle = d->remote;
            arq->base.heap_handle = ph->remote;
            arq->base.heap_offset = hoff;
            arq->base.api_ver = api_ver;
            arq->base.initial_state = init_state;
            arq->base.num_castable_fmts = cf ? ncf : 0;
            arq->base.desc1_size = (uint32_t)sizeof(D3D12_RESOURCE_DESC1);
            if (cv) {
               bool depth = (rd1->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || is_depth_format(cv->Format);
               arq->base.has_clear = depth ? 2U : 1U;
               arq->base.clear_format = (uint32_t)cv->Format;
               if (depth) { arq->base.clear_color[0] = cv->DepthStencil.Depth; arq->base.clear_stencil = cv->DepthStencil.Stencil; }
               else memcpy(arq->base.clear_color, cv->Color, 16);
            }
            memcpy(abuf + sizeof(*arq), rd1, sizeof(*rd1));
            if (cf && ncf) memcpy(abuf + sizeof(*arq) + sizeof(*rd1), cf, (size_t)ncf * 4U);
            vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_PLACED_RES_ASYNC, abuf, (uint32_t)asz);
            if (abuf != astk) free(abuf);

            struct d3d12_w_create_res_resp rp;
            memset(&rp, 0, sizeof(rp));
            rp.res_handle = ah;
            rp.gpu_va = is_buf ? (ph->base_gpu_va + hoff) : 0ULL;
            rp.map_gram_off = async_cpu_ok ? (ph->base_gram_off + hoff) : UINT64_MAX;
            rp.map_size = rd1->Width;
            fill_async_res_desc(&rp.actual_desc, rd1, is_buf);
            return wrap_new_resource(d, &rp, &ph->desc.Properties, ph->desc.Flags, rd1, riid, ppv);
         }
         async_res_id_free(ah);
      }
   }

   uint8_t stk[512];
   uint8_t *buf = (rsz <= sizeof(stk)) ? stk : malloc(rsz);
   struct d3d12_w_create_placed_res_req *rq = (struct d3d12_w_create_placed_res_req *)buf;
   memset(rq, 0, sizeof(*rq));
   rq->dev_handle = d->remote; rq->heap_handle = ph ? ph->remote : 0; rq->heap_offset = hoff;
   rq->api_ver = api_ver; rq->initial_state = init_state;
   rq->num_castable_fmts = cf ? ncf : 0; rq->desc1_size = (uint32_t)sizeof(D3D12_RESOURCE_DESC1);
   if (cv) {
      bool depth = (rd1->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || is_depth_format(cv->Format);
      rq->has_clear = depth ? 2U : 1U;
      rq->clear_format = (uint32_t)cv->Format;
      if (depth) { rq->clear_color[0] = cv->DepthStencil.Depth; rq->clear_stencil = cv->DepthStencil.Stencil; }
      else memcpy(rq->clear_color, cv->Color, 16);
   }
   memcpy(buf + sizeof(*rq), rd1, sizeof(*rd1));
   if (cf && ncf) memcpy(buf + sizeof(*rq) + sizeof(*rd1), cf, (size_t)ncf * 4U);
   struct d3d12_w_create_res_resp rp; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_PLACED_RES, buf, (uint32_t)rsz, &rp, sizeof(rp), NULL, &rl);
   if (buf != stk) free(buf);
   if (FAILED(hr) || rl < sizeof(rp)) return FAILED(hr) ? hr : E_FAIL;
   return wrap_new_resource(d, &rp, ph ? &ph->desc.Properties : NULL, ph ? ph->desc.Flags : 0, rd1, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreatePlacedResource(ID3D12Device14 *This, ID3D12Heap *heap, UINT64 hoff, const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE *cv, REFIID riid, void **ppv) {
   D3D12_RESOURCE_DESC1 rd1; res_desc0_to_1(desc, &rd1);
   return dev_create_placed_common((struct px_device *)This, 0, heap, hoff, &rd1, (uint32_t)st, cv, 0, NULL, riid, ppv);
}
static HRESULT dev_create_reserved_common(struct px_device *d, uint32_t api_ver, const D3D12_RESOURCE_DESC *desc,
   uint32_t init_state, const D3D12_CLEAR_VALUE *cv, UINT32 ncf, const DXGI_FORMAT *cf, REFIID riid, void **ppv)
{
   D3D12_RESOURCE_DESC1 rd1; res_desc0_to_1(desc, &rd1);
   size_t rsz = sizeof(struct d3d12_w_create_reserved_res_req) + sizeof(D3D12_RESOURCE_DESC1) + (cf ? (size_t)ncf * 4U : 0);
   uint8_t stk[512];
   uint8_t *buf = (rsz <= sizeof(stk)) ? stk : malloc(rsz);
   struct d3d12_w_create_reserved_res_req *rq = (struct d3d12_w_create_reserved_res_req *)buf;
   memset(rq, 0, sizeof(*rq));
   rq->dev_handle = d->remote; rq->api_ver = api_ver; rq->initial_state = init_state;
   rq->num_castable_fmts = cf ? ncf : 0; rq->desc1_size = (uint32_t)sizeof(D3D12_RESOURCE_DESC1);
   if (cv) {
      bool depth = (rd1.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || is_depth_format(cv->Format);
      rq->has_clear = depth ? 2U : 1U;
      rq->clear_format = (uint32_t)cv->Format;
      if (depth) { rq->clear_color[0] = cv->DepthStencil.Depth; rq->clear_stencil = cv->DepthStencil.Stencil; }
      else memcpy(rq->clear_color, cv->Color, 16);
   }
   memcpy(buf + sizeof(*rq), &rd1, sizeof(rd1));
   if (cf && ncf) memcpy(buf + sizeof(*rq) + sizeof(rd1), cf, (size_t)ncf * 4U);
   struct d3d12_w_create_res_resp rp; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_RESERVED_RES, buf, (uint32_t)rsz, &rp, sizeof(rp), NULL, &rl);
   if (buf != stk) free(buf);
   if (FAILED(hr) || rl < sizeof(rp)) return FAILED(hr) ? hr : E_FAIL;
   D3D12_HEAP_PROPERTIES zhp; memset(&zhp, 0, sizeof(zhp));
   return wrap_new_resource(d, &rp, &zhp, D3D12_HEAP_FLAG_NONE, &rd1, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateReservedResource(ID3D12Device14 *This, const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE *cv, REFIID riid, void **ppv) {
   return dev_create_reserved_common((struct px_device *)This, 0, desc, (uint32_t)st, cv, 0, NULL, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateSharedHandle(ID3D12Device14 *T, ID3D12DeviceChild *a, const SECURITY_ATTRIBUTES *b, DWORD c, LPCWSTR d, HANDLE *e) { (void)T;(void)a;(void)b;(void)c;(void)d;(void)e; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_OpenSharedHandle(ID3D12Device14 *T, HANDLE a, REFIID b, void **c) { (void)T;(void)a;(void)b; if (c)*c=NULL; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_OpenSharedHandleByName(ID3D12Device14 *T, LPCWSTR a, DWORD b, HANDLE *c) { (void)T;(void)a;(void)b;(void)c; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_MakeResident(ID3D12Device14 *T, UINT a, ID3D12Pageable *const *b) { (void)T;(void)a;(void)b; return S_OK; }
static HRESULT STDMETHODCALLTYPE dev_Evict(ID3D12Device14 *T, UINT a, ID3D12Pageable *const *b) { (void)T;(void)a;(void)b; return S_OK; }
static HRESULT STDMETHODCALLTYPE dev_CreateFence(ID3D12Device14 *This, UINT64 init_val, D3D12_FENCE_FLAGS fl, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_w_create_fence_req rq = { d->remote, init_val, (uint32_t)fl, 0 };
   struct d3d12_w_create_fence_resp rp; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_FENCE, &rq, sizeof(rq), &rp, sizeof(rp), NULL, &rl);
   if (FAILED(hr) || rl < sizeof(rp)) return FAILED(hr) ? hr : E_FAIL;
   struct px_fence *f = calloc(1, sizeof(*f));
   f->iface.lpVtbl = &g_fence_vtbl; f->ref = 1; f->remote = rp.fence_handle; f->dev = d; f->sem_id = rp.sem_id; f->flags = fl;
   ID3D12Device14_AddRef(This);
   hr = ID3D12Fence1_QueryInterface(&f->iface, riid, ppv);
   ID3D12Fence1_Release(&f->iface);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_GetDeviceRemovedReason(ID3D12Device14 *This) {
   struct px_device *d = (struct px_device *)This;
   /* Zero-RPC fast path: UE5 calls GetDeviceRemovedReason ~3,600x/sec!
    * Return cached S_OK (or latched failure HR if device removal ever occurs). */
   return __atomic_load_n(&d->removed_hr, __ATOMIC_ACQUIRE);
}
#define FP_CACHE_SLOTS 4096U
#define FP_CACHE_MAX_NS 32U
struct fp_cache_ent {
   uint32_t valid;
   struct px_rd1_key key;
   uint64_t total_bytes;
   D3D12_PLACED_SUBRESOURCE_FOOTPRINT layouts[FP_CACHE_MAX_NS];
   UINT num_rows[FP_CACHE_MAX_NS];
   UINT64 row_sizes[FP_CACHE_MAX_NS];
};
static SRWLOCK g_fp_cache_lock = SRWLOCK_INIT;
static struct fp_cache_ent g_fp_cache[FP_CACHE_SLOTS];

static void STDMETHODCALLTYPE dev_GetCopyableFootprints1(ID3D12Device14 *This, const D3D12_RESOURCE_DESC1 *rd1, UINT fs, UINT ns, UINT64 bo, D3D12_PLACED_SUBRESOURCE_FOOTPRINT *fp, UINT *nr, UINT64 *rs, UINT64 *tb) {
   struct px_device *d = (struct px_device *)This;
   bool can_cache = (rd1 && ns >= 1U && ns <= FP_CACHE_MAX_NS);
   struct px_rd1_key ck;
   uint32_t cslot = 0;
   if (can_cache) {
      fill_rd1_key(&ck, d->remote, fs, ns, rd1);
      cslot = (uint32_t)(hash_rd1_key(&ck) & (FP_CACHE_SLOTS - 1U));
      AcquireSRWLockShared(&g_fp_cache_lock);
      if (g_fp_cache[cslot].valid && memcmp(&g_fp_cache[cslot].key, &ck, sizeof(ck)) == 0) {
         if (tb) *tb = g_fp_cache[cslot].total_bytes;
         if (fp) {
            for (UINT i = 0; i < ns; i++) {
               fp[i] = g_fp_cache[cslot].layouts[i];
               fp[i].Offset += bo;
            }
         }
         if (nr) memcpy(nr, g_fp_cache[cslot].num_rows, (size_t)ns * sizeof(UINT));
         if (rs) memcpy(rs, g_fp_cache[cslot].row_sizes, (size_t)ns * sizeof(UINT64));
         ReleaseSRWLockShared(&g_fp_cache_lock);
         return;
      }
      ReleaseSRWLockShared(&g_fp_cache_lock);
   }
   uint8_t req[sizeof(struct d3d12_w_get_copyable_fp_req) + sizeof(D3D12_RESOURCE_DESC1)];
   struct d3d12_w_get_copyable_fp_req *rq = (struct d3d12_w_get_copyable_fp_req *)req;
   rq->dev_handle = d->remote; rq->first_subres = fs; rq->num_subres = ns;
   rq->base_offset = can_cache ? 0ULL : bo;
   rq->want_layouts = (can_cache || fp) ? 1U : 0U;
   rq->want_num_rows = (can_cache || nr) ? 1U : 0U;
   rq->want_row_sizes = (can_cache || rs) ? 1U : 0U;
   rq->desc1_size = (uint32_t)sizeof(*rd1);
   memcpy(req + sizeof(*rq), rd1, sizeof(*rd1));
   size_t l_sz = rq->want_layouts ? (size_t)ns * sizeof(*fp) : 0;
   size_t r_sz = rq->want_num_rows ? (size_t)ns * sizeof(UINT) : 0;
   size_t s_sz = rq->want_row_sizes ? (size_t)ns * sizeof(UINT64) : 0;
   size_t resp_sz = 8U + l_sz + r_sz + s_sz;
   uint8_t rstk[4096];
   uint8_t *rbuf = (resp_sz <= sizeof(rstk)) ? rstk : malloc(resp_sz);
   uint32_t rl = 0;
   if (SUCCEEDED(vm_rpc_no_flush(D3D12_OP_GET_COPYABLE_FP, req, sizeof(req), rbuf, (uint32_t)resp_sz, NULL, &rl)) && rl >= resp_sz) {
      uint64_t tot_b = 0;
      memcpy(&tot_b, rbuf, 8);
      if (tb) *tb = tot_b;
      if (fp && l_sz) {
         memcpy(fp, rbuf + 8U, l_sz);
         if (can_cache && bo) for (UINT i = 0; i < ns; i++) fp[i].Offset += bo;
      }
      if (nr && r_sz) memcpy(nr, rbuf + 8U + l_sz, r_sz);
      if (rs && s_sz) memcpy(rs, rbuf + 8U + l_sz + r_sz, s_sz);
      if (can_cache && tot_b != UINT64_MAX) {
         AcquireSRWLockExclusive(&g_fp_cache_lock);
         g_fp_cache[cslot].key = ck;
         g_fp_cache[cslot].total_bytes = tot_b;
         memcpy(g_fp_cache[cslot].layouts, rbuf + 8U, l_sz);
         memcpy(g_fp_cache[cslot].num_rows, rbuf + 8U + l_sz, r_sz);
         memcpy(g_fp_cache[cslot].row_sizes, rbuf + 8U + l_sz + r_sz, s_sz);
         g_fp_cache[cslot].valid = 1;
         ReleaseSRWLockExclusive(&g_fp_cache_lock);
      }
   }
   if (rbuf != rstk) free(rbuf);
}
static void STDMETHODCALLTYPE dev_GetCopyableFootprints(ID3D12Device14 *This, const D3D12_RESOURCE_DESC *d, UINT fs, UINT ns, UINT64 bo, D3D12_PLACED_SUBRESOURCE_FOOTPRINT *fp, UINT *nr, UINT64 *rs, UINT64 *tb) {
   D3D12_RESOURCE_DESC1 rd1; res_desc0_to_1(d, &rd1);
   dev_GetCopyableFootprints1(This, &rd1, fs, ns, bo, fp, nr, rs, tb);
}
static HRESULT STDMETHODCALLTYPE dev_CreateQueryHeap(ID3D12Device14 *This, const D3D12_QUERY_HEAP_DESC *desc, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_w_create_qheap_req rq = { d->remote, (uint32_t)desc->Type, desc->Count, desc->NodeMask, 0 };
   uint64_t qh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_QUERY_HEAP, &rq, sizeof(rq), &qh, 8, NULL, &rl);
   if (FAILED(hr) || !qh) return FAILED(hr) ? hr : E_FAIL;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   o->lpVtbl = &g_qheap_vtbl; o->ref = 1; o->remote = qh; o->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12QueryHeap_QueryInterface((ID3D12QueryHeap *)o, riid, ppv);
   ID3D12QueryHeap_Release((ID3D12QueryHeap *)o);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_SetStablePowerState(ID3D12Device14 *T, BOOL a) { (void)T;(void)a; return S_OK; }
static HRESULT STDMETHODCALLTYPE dev_CreateCommandSignature(ID3D12Device14 *This, const D3D12_COMMAND_SIGNATURE_DESC *desc, ID3D12RootSignature *rs, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   size_t rsz = sizeof(struct d3d12_w_create_cmd_sig_req) + (size_t)desc->NumArgumentDescs * sizeof(D3D12_INDIRECT_ARGUMENT_DESC);
   uint8_t stk[512];
   uint8_t *buf = (rsz <= sizeof(stk)) ? stk : malloc(rsz);
   struct d3d12_w_create_cmd_sig_req *rq = (struct d3d12_w_create_cmd_sig_req *)buf;
   rq->dev_handle = d->remote; rq->root_sig_handle = get_rs_remote(rs);
   rq->byte_stride = desc->ByteStride; rq->num_args = desc->NumArgumentDescs;
   rq->node_mask = desc->NodeMask; rq->arg_struct_size = (uint32_t)sizeof(D3D12_INDIRECT_ARGUMENT_DESC);
   if (desc->NumArgumentDescs && desc->pArgumentDescs)
      memcpy(buf + sizeof(*rq), desc->pArgumentDescs, (size_t)desc->NumArgumentDescs * sizeof(D3D12_INDIRECT_ARGUMENT_DESC));
   uint64_t ch = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_CMD_SIG, buf, (uint32_t)rsz, &ch, 8, NULL, &rl);
   if (buf != stk) free(buf);
   if (FAILED(hr) || !ch) return FAILED(hr) ? hr : E_FAIL;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   o->lpVtbl = &g_cmdsig_vtbl; o->ref = 1; o->remote = ch; o->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12CommandSignature_QueryInterface((ID3D12CommandSignature *)o, riid, ppv);
   ID3D12CommandSignature_Release((ID3D12CommandSignature *)o);
   return hr;
}
static void STDMETHODCALLTYPE dev_GetResourceTiling(ID3D12Device14 *This, ID3D12Resource *res, UINT *tot_tiles, D3D12_PACKED_MIP_INFO *pm, D3D12_TILE_SHAPE *ts, UINT *num_sub, UINT first_sub, D3D12_SUBRESOURCE_TILING *til) {
   struct px_device *d = (struct px_device *)This;
   uint32_t nsub = (num_sub && til) ? *num_sub : 0U;
   uint8_t req[24];
   uint64_t rh = get_res_remote(res);
   if (rh & D3D12_ASYNC_RES_FLAG) vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   memcpy(req, &d->remote, 8); memcpy(req + 8, &rh, 8); memcpy(req + 16, &nsub, 4); memcpy(req + 20, &first_sub, 4);
   size_t resp_sz = 8U + sizeof(D3D12_PACKED_MIP_INFO) + sizeof(D3D12_TILE_SHAPE) + (size_t)nsub * sizeof(D3D12_SUBRESOURCE_TILING);
   uint8_t rstk[512];
   uint8_t *rbuf = (resp_sz <= sizeof(rstk)) ? rstk : malloc(resp_sz);
   uint32_t rl = 0;
   if (SUCCEEDED(vm_rpc(D3D12_OP_GET_RES_TILING, req, sizeof(req), rbuf, (uint32_t)resp_sz, NULL, &rl)) && rl >= 8U + sizeof(*pm) + sizeof(*ts)) {
      if (tot_tiles) memcpy(tot_tiles, rbuf, 4);
      if (num_sub) memcpy(num_sub, rbuf + 4, 4);
      if (pm) memcpy(pm, rbuf + 8, sizeof(*pm));
      if (ts) memcpy(ts, rbuf + 8 + sizeof(*pm), sizeof(*ts));
      if (til && nsub && rl >= resp_sz) memcpy(til, rbuf + 8 + sizeof(*pm) + sizeof(*ts), (size_t)nsub * sizeof(*til));
   }
   if (rbuf != rstk) free(rbuf);
}
static LUID *STDMETHODCALLTYPE dev_GetAdapterLuid(ID3D12Device14 *This, LUID *ret) { *ret = ((struct px_device *)This)->luid; return ret; }

/* ---- ID3D12Device1 ---- */
static HRESULT STDMETHODCALLTYPE dev_CreatePipelineLibrary(ID3D12Device14 *This, const void *blob, SIZE_T bsz, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   uint8_t *buf = malloc(16U + bsz);
   if (!buf) return E_OUTOFMEMORY;
   uint64_t sz64 = (uint64_t)bsz;
   memcpy(buf, &d->remote, 8); memcpy(buf + 8, &sz64, 8);
   if (bsz && blob) memcpy(buf + 16, blob, bsz);
   uint64_t plh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_PIPE_LIB, buf, (uint32_t)(16U + bsz), &plh, 8, NULL, &rl);
   free(buf);
   if (FAILED(hr) || !plh) return FAILED(hr) ? hr : E_FAIL;
   struct px_pipe_lib *p = calloc(1, sizeof(*p));
   p->iface.lpVtbl = &g_plib_vtbl; p->ref = 1; p->remote = plh; p->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12PipelineLibrary1_QueryInterface(&p->iface, riid, ppv);
   ID3D12PipelineLibrary1_Release(&p->iface);
   return hr;
}
struct multi_fence_ctx {
   uint32_t count;
   bool     wait_any;
   HANDLE   event;
   struct px_fence **fences;
   uint64_t *values;
};
static DWORD WINAPI multi_fence_wait_thread(LPVOID param) {
   struct multi_fence_ctx *c = (struct multi_fence_ctx *)param;
   for (;;) {
      uint32_t done = 0;
      for (uint32_t i = 0; i < c->count; i++) {
         if (fence_GetCompletedValue(&c->fences[i]->iface) >= c->values[i]) done++;
      }
      if ((c->wait_any && done > 0) || (!c->wait_any && done == c->count)) break;
      if (g_sem_pool_base && g_unix_disp) {
         struct d3d12_uop_wait_fence_args wa = { UINT32_MAX, 2, 0, 0, 0 };
         g_unix_disp(g_unix_handle, D3D12_UOP_WAIT_FENCE, &wa);
      } else {
         Sleep(1);
      }
   }
   if (c->event) SetEvent(c->event);
   for (uint32_t i = 0; i < c->count; i++) ID3D12Fence1_Release(&c->fences[i]->iface);
   free(c->fences); free(c->values); free(c);
   return 0;
}
static HRESULT STDMETHODCALLTYPE dev_SetEventOnMultiFence(ID3D12Device14 *This, ID3D12Fence *const *fs, const UINT64 *vs, UINT cnt, D3D12_MULTIPLE_FENCE_WAIT_FLAGS fl, HANDLE ev) {
   (void)This;
   if (cnt == 0) { if (ev) SetEvent(ev); return S_OK; }
   if (!fs || !vs) return E_INVALIDARG;
   if (cnt == 1) return fence_SetEventOnCompletion((ID3D12Fence1 *)fs[0], vs[0], ev);
   struct multi_fence_ctx *c = calloc(1, sizeof(*c));
   if (!c) return E_OUTOFMEMORY;
   c->count = cnt; c->wait_any = (fl & D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY) != 0; c->event = ev;
   c->fences = malloc((size_t)cnt * sizeof(*c->fences));
   c->values = malloc((size_t)cnt * sizeof(uint64_t));
   if (!c->fences || !c->values) { free(c->fences); free(c->values); free(c); return E_OUTOFMEMORY; }
   for (UINT i = 0; i < cnt; i++) { c->fences[i] = (struct px_fence *)fs[i]; ID3D12Fence1_AddRef(&c->fences[i]->iface); c->values[i] = vs[i]; }
   if (!ev) { multi_fence_wait_thread(c); return S_OK; }
   HANDLE th = CreateThread(NULL, 65536, multi_fence_wait_thread, c, 0, NULL);
   if (!th) {
      for (UINT i = 0; i < cnt; i++) ID3D12Fence1_Release(&c->fences[i]->iface);
      free(c->fences); free(c->values); free(c);
      return E_FAIL;
   }
   CloseHandle(th);
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE dev_SetResidencyPriority(ID3D12Device14 *T, UINT a, ID3D12Pageable *const *b, const D3D12_RESIDENCY_PRIORITY *c) { (void)T;(void)a;(void)b;(void)c; return S_OK; }

/* ---- ID3D12Device2 ---- */
static HRESULT STDMETHODCALLTYPE dev_CreatePipelineState(ID3D12Device14 *This, const D3D12_PIPELINE_STATE_STREAM_DESC *sd, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   if (!sd || (sd->SizeInBytes > 0 && !sd->pPipelineStateSubobjectStream)) return E_INVALIDARG;
   if (ppv) *ppv = NULL;
   struct d3d12_wbuf wb; wbuf_init(&wb, 4096);
   wbuf_u64(&wb, 0ULL); /* reserved slot for async_handle */
   wbuf_u64(&wb, 0ULL); /* reserved slot for (nv_slot, nv_space) */
   wbuf_u64(&wb, d->remote);
   if (!ser_pack_pso_stream(&wb, sd, get_rs_remote)) { wbuf_free(&wb); return E_INVALIDARG; }
   uint64_t ph = 0;
   if (can_async_create_pso(ppv, wb.len)) {
      ph = async_pso_id_alloc();
      if (ph) {
         uint32_t nv_slot = 0xFFFFFFFFU, nv_space = 0U;
         get_effective_nv_slot_space(&nv_slot, &nv_space);
         memcpy(wb.data, &ph, 8U);
         memcpy(wb.data + 8U, &nv_slot, 4U);
         memcpy(wb.data + 12U, &nv_space, 4U);
         vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_PSO_STREAM_ASYNC, wb.data, (uint32_t)wb.len);
         wbuf_free(&wb);
         struct px_simple_obj *o = calloc(1, sizeof(*o));
         if (!o) { vm_release_guest_obj(ph, 0); async_pso_id_free(ph); return E_OUTOFMEMORY; }
         o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = d;
         ID3D12Device14_AddRef(This);
         HRESULT qhr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
         ID3D12PipelineState_Release((ID3D12PipelineState *)o);
         return qhr;
      }
   }
   uint32_t rl = 0;
   HRESULT hr = vm_rpc_no_flush(D3D12_OP_CREATE_PSO_STREAM, wb.data + 16U, (uint32_t)(wb.len - 16U), &ph, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr)) return hr;
   if (!ppv) { if (ph) vm_release_guest_obj(ph, 0); return S_FALSE; }
   if (!ph) return E_FAIL;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   if (!o) { vm_release_guest_obj(ph, 0); return E_OUTOFMEMORY; }
   o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
   ID3D12PipelineState_Release((ID3D12PipelineState *)o);
   return hr;
}

/* ---- ID3D12Device3 ---- */
static HRESULT STDMETHODCALLTYPE dev_OpenHeapFromAddr(ID3D12Device14 *T, const void *a, REFIID b, void **c) { (void)T;(void)a;(void)b; if (c)*c=NULL; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_OpenHeapFromFile(ID3D12Device14 *T, HANDLE a, REFIID b, void **c) { (void)T;(void)a;(void)b; if (c)*c=NULL; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_EnqueueMakeResident(ID3D12Device14 *T, D3D12_RESIDENCY_FLAGS f, UINT n, ID3D12Pageable *const *objs, ID3D12Fence *fence, UINT64 val) {
   (void)T; (void)f; (void)n; (void)objs;
   if (fence) return fence_Signal((ID3D12Fence1 *)fence, val);
   return S_OK;
}

/* ---- ID3D12Device4 ---- */
static HRESULT STDMETHODCALLTYPE dev_CreateCommandList1(ID3D12Device14 *This, UINT nm, D3D12_COMMAND_LIST_TYPE type, D3D12_COMMAND_LIST_FLAGS fl, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_w_create_cl1_req rq = { d->remote, nm, (uint32_t)type, (uint32_t)fl, 0 };
   uint64_t clh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_CMD_LIST1, &rq, sizeof(rq), &clh, 8, NULL, &rl);
   if (FAILED(hr) || !clh) return FAILED(hr) ? hr : E_FAIL;
   struct px_cmd_list *c = calloc(1, sizeof(*c));
   c->iface.lpVtbl = &g_cl_vtbl; c->ext_iface.lpVtbl = &g_clext_vtbl; c->ref = 1; c->remote = clh; c->dev = d; c->type = type;
   c->ring_slot = (uint32_t)(InterlockedIncrement(&d->next_ring_slot) - 1) % active_cmd_slots();
   ID3D12Device14_AddRef(This);
   hr = ID3D12GraphicsCommandList10_QueryInterface(&c->iface, riid, ppv);
   ID3D12GraphicsCommandList10_Release(&c->iface);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_CreateProtectedSession(ID3D12Device14 *T, const D3D12_PROTECTED_RESOURCE_SESSION_DESC *a, REFIID b, void **c) { (void)T;(void)a;(void)b; if (c)*c=NULL; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_CreateCommittedResource1(ID3D12Device14 *This, const D3D12_HEAP_PROPERTIES *hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *ps, REFIID riid, void **ppv) {
   (void)ps;
   D3D12_RESOURCE_DESC1 rd1; res_desc0_to_1(desc, &rd1);
   return dev_create_committed_common((struct px_device *)This, 1, hp, hf, &rd1, (uint32_t)st, cv, 0, NULL, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateHeap1(ID3D12Device14 *This, const D3D12_HEAP_DESC *desc, ID3D12ProtectedResourceSession *ps, REFIID riid, void **ppv) {
   (void)ps; return dev_CreateHeap(This, desc, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateReservedResource1(ID3D12Device14 *This, const D3D12_RESOURCE_DESC *desc, D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *ps, REFIID riid, void **ppv) {
   (void)ps; return dev_create_reserved_common((struct px_device *)This, 1, desc, (uint32_t)st, cv, 0, NULL, riid, ppv);
}
static D3D12_RESOURCE_ALLOCATION_INFO *STDMETHODCALLTYPE dev_GetResAllocInfo1(ID3D12Device14 *This, D3D12_RESOURCE_ALLOCATION_INFO *ret, UINT vm, UINT n, const D3D12_RESOURCE_DESC *ds, D3D12_RESOURCE_ALLOCATION_INFO1 *i1) {
   if (!n) return dev_get_alloc_info_common((struct px_device *)This, ret, vm, 0, NULL, i1);
   D3D12_RESOURCE_DESC1 stk[16];
   D3D12_RESOURCE_DESC1 *d1 = (n <= 16U) ? stk : malloc((size_t)n * sizeof(*d1));
   for (UINT i = 0; i < n; i++) res_desc0_to_1(&ds[i], &d1[i]);
   dev_get_alloc_info_common((struct px_device *)This, ret, vm, n, d1, i1);
   if (d1 != stk) free(d1);
   return ret;
}

/* ---- ID3D12Device5..7 ---- */
static HRESULT STDMETHODCALLTYPE dev_CreateLifetimeTracker(ID3D12Device14 *T, ID3D12LifetimeOwner *a, REFIID b, void **c) { (void)T;(void)a;(void)b; if (c)*c=NULL; return E_NOTIMPL; }
static void STDMETHODCALLTYPE dev_RemoveDevice(ID3D12Device14 *T) { (void)T; }
static HRESULT STDMETHODCALLTYPE dev_EnumMetaCommands(ID3D12Device14 *T, UINT *n, D3D12_META_COMMAND_DESC *d) { (void)T;(void)d; if (n)*n=0; return S_OK; }
static HRESULT STDMETHODCALLTYPE dev_EnumMetaParams(ID3D12Device14 *T, REFGUID a, D3D12_META_COMMAND_PARAMETER_STAGE b, UINT *c, UINT *d, D3D12_META_COMMAND_PARAMETER_DESC *e) { (void)T;(void)a;(void)b;(void)c;(void)d;(void)e; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_CreateMetaCmd(ID3D12Device14 *T, REFGUID a, UINT b, const void *c, SIZE_T d, REFIID e, void **f) { (void)T;(void)a;(void)b;(void)c;(void)d;(void)e; if (f)*f=NULL; return E_NOTIMPL; }
static HRESULT dev_state_obj_common(struct px_device *d, bool is_add, const D3D12_STATE_OBJECT_DESC *desc, ID3D12StateObject *base, REFIID riid, void **ppv) {
   struct d3d12_wbuf wb; wbuf_init(&wb, 4096);
   wbuf_u64(&wb, d->remote);
   if (is_add) wbuf_u64(&wb, get_so_remote(base));
   if (!ser_pack_state_object(&wb, desc, get_rs_remote, get_so_remote)) { wbuf_free(&wb); return E_INVALIDARG; }
   uint64_t tpk = (g_tls_nv_ext_idx != TLS_OUT_OF_INDEXES)
      ? (uint64_t)(uintptr_t)TlsGetValue(g_tls_nv_ext_idx) : 0ULL;
   if (tpk & 1ULL) {
      uint32_t ts = (uint32_t)((tpk >> 1) & 0x7FFFFFFFU), tsp = (uint32_t)(tpk >> 32), loc = 0U;
      uint8_t nrq[20];
      memcpy(nrq, &d->remote, 8); memcpy(nrq + 8, &ts, 4); memcpy(nrq + 12, &tsp, 4); memcpy(nrq + 16, &loc, 4);
      vm_rpc_no_flush(D3D12_OP_EXT_SET_NV_SLOT, nrq, sizeof(nrq), NULL, 0, NULL, NULL);
   }
   uint64_t hs[2] = { 0, 0 }; uint32_t rl = 0;
   HRESULT hr = vm_rpc(is_add ? D3D12_OP_ADD_TO_STATE_OBJ : D3D12_OP_CREATE_STATE_OBJ, wb.data, (uint32_t)wb.len, hs, sizeof(hs), NULL, &rl);
   if (tpk & 1ULL) {
      uint64_t gpk = (uint64_t)InterlockedCompareExchange64(&g_nv_global_packed, 0, 0);
      uint32_t gs = (gpk & 1ULL) ? (uint32_t)((gpk >> 1) & 0x7FFFFFFFU) : 0xFFFFFFFFU;
      uint32_t gsp = (gpk & 1ULL) ? (uint32_t)(gpk >> 32) : 0U, loc = 0U;
      uint8_t nrq[20];
      memcpy(nrq, &d->remote, 8); memcpy(nrq + 8, &gs, 4); memcpy(nrq + 12, &gsp, 4); memcpy(nrq + 16, &loc, 4);
      vm_rpc_no_flush(D3D12_OP_EXT_SET_NV_SLOT, nrq, sizeof(nrq), NULL, 0, NULL, NULL);
   }
   wbuf_free(&wb);
   if (FAILED(hr) || !hs[0]) return FAILED(hr) ? hr : E_FAIL;
   struct px_state_object *s = calloc(1, sizeof(*s));
   s->iface.lpVtbl = &g_so_vtbl; s->props_iface.lpVtbl = &g_sop_vtbl;
   s->ref = 1; s->remote = hs[0]; s->remote_props = hs[1]; s->dev = d;
   InitializeSRWLock(&s->id_lock);
   ID3D12Device14_AddRef(&d->iface);
   hr = ID3D12StateObject_QueryInterface(&s->iface, riid, ppv);
   ID3D12StateObject_Release(&s->iface);
   return hr;
}
static HRESULT STDMETHODCALLTYPE dev_CreateStateObject(ID3D12Device14 *This, const D3D12_STATE_OBJECT_DESC *desc, REFIID riid, void **ppv) {
   return dev_state_obj_common((struct px_device *)This, false, desc, NULL, riid, ppv);
}
/* Host-side 4-way set-associative cache for GetRaytracingAccelerationStructurePrebuildInfo:
 * per D3D12 spec, prebuild sizes depend ONLY on Type/Flags/NumDescs and geometry counts/formats
 * (GPU virtual addresses are ignored). Eliminates 1,800-3,900/s sync RPCs in RT games! */
#define RTAS_PB_CACHE_SETS 8192U
#define RTAS_PB_CACHE_WAYS 4U
struct rtas_pb_ent {
   uint32_t valid;
   uint32_t type;
   uint32_t flags;
   uint32_t num_descs;
   uint64_t dev_handle;
   uint64_t h0;
   uint64_t h1;
   D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info;
};
static SRWLOCK g_rtas_pb_lock = SRWLOCK_INIT;
static struct rtas_pb_ent g_rtas_pb_cache[RTAS_PB_CACHE_SETS][RTAS_PB_CACHE_WAYS];
static uint8_t g_rtas_pb_rr[RTAS_PB_CACHE_SETS];

static inline void rtas_pb_mix(uint64_t *h0, uint64_t *h1, uint64_t v) {
   *h0 = (*h0 ^ v) * 0x9e3779b185ebca87ULL;
   *h0 ^= *h0 >> 33;
   *h1 = (*h1 + (v ^ 0xbf58476d1ce4e5b9ULL)) * 0xc2b2ae3d27d4eb4fULL;
   *h1 ^= *h1 >> 29;
}

static inline UINT rtas_bucket_u32_sub(UINT n, UINT gran, int sub_bits) {
   if (n == 0) return 0;
   UINT v = (n < gran) ? gran : n;
   if (sub_bits <= 0) {
      int msb = 31 - __builtin_clz(v);
      uint64_t p2 = ((v & (v - 1U)) == 0U) ? (uint64_t)v : (1ULL << (msb + 1));
      return (p2 > 0x7FFFFFFFULL) ? n : (UINT)p2;
   }
   int msb = 31 - __builtin_clz(v);
   int shift = (msb > sub_bits) ? (msb - sub_bits) : 0;
   UINT step = 1U << shift;
   if (step < gran) step = gran;
   uint64_t aligned = (((uint64_t)n + (uint64_t)step - 1ULL) / (uint64_t)step) * (uint64_t)step;
   return (aligned > 0xFFFFFFFFULL) ? n : (UINT)aligned;
}

static inline UINT rtas_bucket_u32(UINT n, UINT gran) {
   return rtas_bucket_u32_sub(n, gran, 2);
}

static inline UINT64 rtas_bucket_u64_sub(UINT64 n, UINT gran, int sub_bits) {
   if (n == 0) return 0;
   if (n <= 0xFFFFFFFFULL) return (UINT64)rtas_bucket_u32_sub((UINT)n, gran, sub_bits);
   UINT64 g = (UINT64)gran;
   return ((n + g - 1ULL) / g) * g;
}

static inline UINT rtas_bucket_vert_indexed(UINT v) {
   return rtas_bucket_u32_sub(v, 256U, 2);
}

static inline UINT64 rtas_pad_bucketed_size(UINT64 sz) {
   if (!sz) return 0ULL;
   /* Conservative +3.125% + 1 KiB (256B-aligned) upper-bound pad whenever count bucketing
    * rounded any geometry primitive/vertex/instance count, preventing sub-allocated BLAS or
    * scratch buffer overruns across internal rtcore BVH builder thresholds. */
   return (sz + (sz >> 5) + 1024ULL + 255ULL) & ~255ULL;
}

static bool rtas_prepare_canonical_inputs(
   uint64_t dev_h, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *in,
   D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *out_in,
   D3D12_RAYTRACING_GEOMETRY_DESC *gstk, uint32_t gstk_cap,
   D3D12_RAYTRACING_GEOMETRY_DESC **out_gheap,
   uint64_t *out_h0, uint64_t *out_h1, UINT *out_b_num_descs)
{
   *out_gheap = NULL;
   if (!in) return false;
   uint64_t h0 = 0x14650fb0739d0383ULL, h1 = 0x9e3779b97f4a7c15ULL;
   rtas_pb_mix(&h0, &h1, dev_h);
   rtas_pb_mix(&h0, &h1, ((uint64_t)in->Type << 32) | (uint64_t)in->Flags);
   *out_in = *in;
   if (in->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL) {
      rtas_pb_mix(&h0, &h1, (uint64_t)in->NumDescs);
      *out_h0 = h0; *out_h1 = h1; *out_b_num_descs = in->NumDescs;
      return true;
   }
   if (in->Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL || in->NumDescs > 4096U)
      return false;

   /* Preserve exact geometry order AND exact primitive/vertex/AABB counts!
    * On NVIDIA Blackwell rtcore, vkGetAccelerationStructureBuildSizesKHR switches between
    * distinct BVH builder algorithms across internal count thresholds (non-monotonic scratch
    * and result sizes), so count bucketing can underestimate BLAS/scratch sizes and corrupt
    * sub-allocated BVH nodes. Exact-key caching still deduplicates all repeated assets in 0 ns! */
   D3D12_RAYTRACING_GEOMETRY_DESC *gd = NULL;
   if (in->NumDescs > 0) {
      gd = (in->NumDescs <= gstk_cap)
         ? gstk : (*out_gheap = malloc((size_t)in->NumDescs * sizeof(*gd)));
      if (!gd) return false;
      for (UINT i = 0; i < in->NumDescs; i++) {
         const D3D12_RAYTRACING_GEOMETRY_DESC *src =
            (in->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
               ? (in->ppGeometryDescs ? in->ppGeometryDescs[i] : NULL)
               : (in->pGeometryDescs ? &in->pGeometryDescs[i] : NULL);
         if (!src) { if (*out_gheap) { free(*out_gheap); *out_gheap = NULL; } return false; }
         memset(&gd[i], 0, sizeof(gd[i]));
         gd[i].Type = src->Type;
         gd[i].Flags = src->Flags;
         if (src->Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) {
            gd[i].Triangles.Transform3x4 = src->Triangles.Transform3x4 ? 16ULL : 0ULL;
            gd[i].Triangles.IndexFormat = src->Triangles.IndexFormat;
            gd[i].Triangles.VertexFormat = src->Triangles.VertexFormat;
            gd[i].Triangles.VertexBuffer.StrideInBytes = src->Triangles.VertexBuffer.StrideInBytes;
            gd[i].Triangles.IndexCount = (src->Triangles.IndexFormat != DXGI_FORMAT_UNKNOWN)
               ? src->Triangles.IndexCount : 0U;
            gd[i].Triangles.VertexCount = src->Triangles.VertexCount;
         } else if (src->Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS) {
            gd[i].AABBs.AABBCount = src->AABBs.AABBCount;
            gd[i].AABBs.AABBs.StrideInBytes = src->AABBs.AABBs.StrideInBytes;
         } else {
            if (*out_gheap) { free(*out_gheap); *out_gheap = NULL; }
            return false;
         }
      }
      out_in->DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
      out_in->pGeometryDescs = gd;
   }

   rtas_pb_mix(&h0, &h1, (uint64_t)in->NumDescs);
   for (UINT i = 0; i < in->NumDescs; i++) {
      const D3D12_RAYTRACING_GEOMETRY_DESC *g = &gd[i];
      rtas_pb_mix(&h0, &h1, ((uint64_t)g->Type << 32) | (uint64_t)g->Flags);
      if (g->Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) {
         rtas_pb_mix(&h0, &h1, ((uint64_t)(g->Triangles.Transform3x4 != 0ULL) << 48) |
                               ((uint64_t)g->Triangles.IndexFormat << 24) |
                               (uint64_t)g->Triangles.VertexFormat);
         rtas_pb_mix(&h0, &h1, g->Triangles.VertexBuffer.StrideInBytes);
         rtas_pb_mix(&h0, &h1, ((uint64_t)g->Triangles.IndexCount << 32) |
                               (uint64_t)g->Triangles.VertexCount);
      } else {
         rtas_pb_mix(&h0, &h1, g->AABBs.AABBCount);
         rtas_pb_mix(&h0, &h1, g->AABBs.AABBs.StrideInBytes);
      }
   }
   *out_h0 = h0; *out_h1 = h1; *out_b_num_descs = in->NumDescs;
   return true;
}

static void STDMETHODCALLTYPE dev_GetRTASPrebuild(ID3D12Device14 *This, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *in, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO *info) {
   struct px_device *d = (struct px_device *)This;
   uint64_t h0 = 0, h1 = 0;
   UINT b_num_descs = in ? in->NumDescs : 0;
   D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in_b;
   D3D12_RAYTRACING_GEOMETRY_DESC gstk[64];
   D3D12_RAYTRACING_GEOMETRY_DESC *gheap = NULL;
   bool can_cache = rtas_prepare_canonical_inputs(d->remote, in, &in_b, gstk, 64U, &gheap, &h0, &h1, &b_num_descs);
   uint32_t set = (uint32_t)((h0 ^ h1) & (RTAS_PB_CACHE_SETS - 1U));
   if (can_cache) {
      AcquireSRWLockShared(&g_rtas_pb_lock);
      for (uint32_t w = 0; w < RTAS_PB_CACHE_WAYS; w++) {
         struct rtas_pb_ent *e = &g_rtas_pb_cache[set][w];
         if (e->valid && e->dev_handle == d->remote && e->type == (uint32_t)in->Type &&
             e->flags == (uint32_t)in->Flags && e->num_descs == b_num_descs &&
             e->h0 == h0 && e->h1 == h1) {
            *info = e->info;
            ReleaseSRWLockShared(&g_rtas_pb_lock);
            if (gheap) free(gheap);
            return;
         }
      }
      ReleaseSRWLockShared(&g_rtas_pb_lock);
   }
   const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *ser_in = can_cache ? &in_b : in;
   struct d3d12_wbuf wb; wbuf_init(&wb, 256);
   wbuf_u64(&wb, d->remote);
   ser_pack_rtas_inputs(&wb, ser_in);
   if (gheap) free(gheap);
   uint32_t rl = 0;
   memset(info, 0, sizeof(*info));
   HRESULT hr = vm_rpc_no_flush(D3D12_OP_GET_RTAS_PREBUILD, wb.data, (uint32_t)wb.len, info, (uint32_t)sizeof(*info), NULL, &rl);
   wbuf_free(&wb);
   if (can_cache && SUCCEEDED(hr) && rl >= sizeof(*info)) {
      AcquireSRWLockExclusive(&g_rtas_pb_lock);
      uint32_t way = RTAS_PB_CACHE_WAYS;
      for (uint32_t w = 0; w < RTAS_PB_CACHE_WAYS; w++) {
         if (!g_rtas_pb_cache[set][w].valid) { way = w; break; }
      }
      if (way >= RTAS_PB_CACHE_WAYS) way = g_rtas_pb_rr[set]++ & (RTAS_PB_CACHE_WAYS - 1U);
      struct rtas_pb_ent *e = &g_rtas_pb_cache[set][way];
      e->dev_handle = d->remote;
      e->type = (uint32_t)in->Type;
      e->flags = (uint32_t)in->Flags;
      e->num_descs = b_num_descs;
      e->h0 = h0;
      e->h1 = h1;
      e->info = *info;
      e->valid = 1;
      ReleaseSRWLockExclusive(&g_rtas_pb_lock);
   }
}
static D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS STDMETHODCALLTYPE dev_CheckDriverId(ID3D12Device14 *T, D3D12_SERIALIZED_DATA_TYPE a, const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER *b) {
   (void)T; (void)a; (void)b; return D3D12_DRIVER_MATCHING_IDENTIFIER_COMPATIBLE_WITH_DEVICE;
}
static HRESULT STDMETHODCALLTYPE dev_SetBgProcMode(ID3D12Device14 *T, D3D12_BACKGROUND_PROCESSING_MODE a, D3D12_MEASUREMENTS_ACTION b, HANDLE c, BOOL d) { (void)T;(void)a;(void)b;(void)c;(void)d; return S_OK; }
static HRESULT STDMETHODCALLTYPE dev_AddToStateObject(ID3D12Device14 *This, const D3D12_STATE_OBJECT_DESC *add, ID3D12StateObject *base, REFIID riid, void **ppv) {
   return dev_state_obj_common((struct px_device *)This, true, add, base, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateProtectedSession1(ID3D12Device14 *T, const D3D12_PROTECTED_RESOURCE_SESSION_DESC1 *a, REFIID b, void **c) { (void)T;(void)a;(void)b; if (c)*c=NULL; return E_NOTIMPL; }

/* ---- ID3D12Device8..14 ---- */
static D3D12_RESOURCE_ALLOCATION_INFO *STDMETHODCALLTYPE dev_GetResAllocInfo2(ID3D12Device14 *This, D3D12_RESOURCE_ALLOCATION_INFO *ret, UINT vm, UINT n, const D3D12_RESOURCE_DESC1 *d1, D3D12_RESOURCE_ALLOCATION_INFO1 *i1) {
   return dev_get_alloc_info_common((struct px_device *)This, ret, vm, n, d1, i1);
}
static HRESULT STDMETHODCALLTYPE dev_CreateCommittedResource2(ID3D12Device14 *This, const D3D12_HEAP_PROPERTIES *hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC1 *rd1, D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *ps, REFIID riid, void **ppv) {
   (void)ps; return dev_create_committed_common((struct px_device *)This, 2, hp, hf, rd1, (uint32_t)st, cv, 0, NULL, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreatePlacedResource1(ID3D12Device14 *This, ID3D12Heap *heap, UINT64 hoff, const D3D12_RESOURCE_DESC1 *rd1, D3D12_RESOURCE_STATES st, const D3D12_CLEAR_VALUE *cv, REFIID riid, void **ppv) {
   return dev_create_placed_common((struct px_device *)This, 1, heap, hoff, rd1, (uint32_t)st, cv, 0, NULL, riid, ppv);
}
static void STDMETHODCALLTYPE dev_CreateSamplerFeedbackUAV(ID3D12Device14 *T, ID3D12Resource *a, ID3D12Resource *b, D3D12_CPU_DESCRIPTOR_HANDLE c) { (void)T;(void)a;(void)b;(void)c; }
static HRESULT STDMETHODCALLTYPE dev_CreateShaderCacheSession(ID3D12Device14 *T, const D3D12_SHADER_CACHE_SESSION_DESC *a, REFIID b, void **c) { (void)T;(void)a;(void)b; if (c)*c=NULL; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_ShaderCacheControl(ID3D12Device14 *T, D3D12_SHADER_CACHE_KIND_FLAGS a, D3D12_SHADER_CACHE_CONTROL_FLAGS b) { (void)T;(void)a;(void)b; return S_OK; }
static HRESULT STDMETHODCALLTYPE dev_CreateCommandQueue1(ID3D12Device14 *This, const D3D12_COMMAND_QUEUE_DESC *desc, REFIID cid, REFIID riid, void **ppv) { (void)cid; return dev_CreateCommandQueue(This, desc, riid, ppv); }
static HRESULT STDMETHODCALLTYPE dev_CreateCommittedResource3(ID3D12Device14 *This, const D3D12_HEAP_PROPERTIES *hp, D3D12_HEAP_FLAGS hf, const D3D12_RESOURCE_DESC1 *rd1, D3D12_BARRIER_LAYOUT lay, const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *ps, UINT32 ncf, const DXGI_FORMAT *cf, REFIID riid, void **ppv) {
   (void)ps; return dev_create_committed_common((struct px_device *)This, 3, hp, hf, rd1, (uint32_t)lay, cv, ncf, cf, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreatePlacedResource2(ID3D12Device14 *This, ID3D12Heap *heap, UINT64 hoff, const D3D12_RESOURCE_DESC1 *rd1, D3D12_BARRIER_LAYOUT lay, const D3D12_CLEAR_VALUE *cv, UINT32 ncf, const DXGI_FORMAT *cf, REFIID riid, void **ppv) {
   return dev_create_placed_common((struct px_device *)This, 2, heap, hoff, rd1, (uint32_t)lay, cv, ncf, cf, riid, ppv);
}
static HRESULT STDMETHODCALLTYPE dev_CreateReservedResource2(ID3D12Device14 *This, const D3D12_RESOURCE_DESC *desc, D3D12_BARRIER_LAYOUT lay, const D3D12_CLEAR_VALUE *cv, ID3D12ProtectedResourceSession *ps, UINT32 ncf, const DXGI_FORMAT *cf, REFIID riid, void **ppv) {
   (void)ps; return dev_create_reserved_common((struct px_device *)This, 2, desc, (uint32_t)lay, cv, ncf, cf, riid, ppv);
}
static void STDMETHODCALLTYPE dev_CreateSampler2(ID3D12Device14 *This, const D3D12_SAMPLER_DESC2 *desc, D3D12_CPU_DESCRIPTOR_HANDLE dest) {
   uint8_t buf[sizeof(struct d3d12_w_create_sampler) + sizeof(D3D12_SAMPLER_DESC2)];
   struct d3d12_w_create_sampler *rq = (struct d3d12_w_create_sampler *)buf;
   rq->dev_handle = ((struct px_device *)This)->remote; rq->cpu_desc = dest.ptr;
   rq->desc_size = (uint32_t)sizeof(*desc); rq->_pad = 0;
   memcpy(buf + sizeof(*rq), desc, sizeof(*desc));
   vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_CREATE_SAMPLER2, buf, sizeof(buf));
}
static D3D12_RESOURCE_ALLOCATION_INFO *STDMETHODCALLTYPE dev_GetResAllocInfo3(ID3D12Device14 *This, D3D12_RESOURCE_ALLOCATION_INFO *ret, UINT vm, UINT n, const D3D12_RESOURCE_DESC1 *d1, const UINT32 *ncf, const DXGI_FORMAT *const *cf, D3D12_RESOURCE_ALLOCATION_INFO1 *i1) {
   struct px_device *d = (struct px_device *)This;
   if (!ncf || !cf) return dev_get_alloc_info_common(d, ret, vm, n, d1, i1);
   struct d3d12_wbuf wb; wbuf_init(&wb, 1024);
   wbuf_u64(&wb, d->remote);
   wbuf_u32(&wb, vm);
   wbuf_u32(&wb, n);
   wbuf_u32(&wb, i1 ? 1U : 0U);
   wbuf_u32(&wb, 1U); /* has_cf */
   if (n && d1) wbuf_bytes(&wb, d1, (size_t)n * sizeof(D3D12_RESOURCE_DESC1));
   if (n) wbuf_bytes(&wb, ncf, (size_t)n * sizeof(UINT32));
   for (UINT i = 0; i < n; i++) {
      uint32_t cnt = (cf[i] && ncf[i]) ? ncf[i] : 0U;
      wbuf_u32(&wb, cnt);
      if (cnt) wbuf_bytes(&wb, cf[i], (size_t)cnt * sizeof(DXGI_FORMAT));
   }
   size_t resp_sz = sizeof(D3D12_RESOURCE_ALLOCATION_INFO) + (i1 ? (size_t)n * sizeof(D3D12_RESOURCE_ALLOCATION_INFO1) : 0);
   uint8_t rstk[1024];
   uint8_t *rbuf = (resp_sz <= sizeof(rstk)) ? rstk : malloc(resp_sz);
   uint32_t rl = 0;
   memset(ret, 0, sizeof(*ret));
   if (!wb.oom && rbuf &&
       SUCCEEDED(vm_rpc(D3D12_OP_GET_RES_ALLOC_INFO3, wb.data, (uint32_t)wb.len, rbuf, (uint32_t)resp_sz, NULL, &rl)) &&
       rl >= sizeof(*ret)) {
      memcpy(ret, rbuf, sizeof(*ret));
      if (i1 && rl >= resp_sz) memcpy(i1, rbuf + sizeof(*ret), (size_t)n * sizeof(D3D12_RESOURCE_ALLOCATION_INFO1));
   }
   wbuf_free(&wb);
   if (rbuf != rstk) free(rbuf);
   return ret;
}
static HRESULT STDMETHODCALLTYPE dev_OpenHeapFromAddr1(ID3D12Device14 *T, const void *a, SIZE_T s, REFIID b, void **c) { (void)T;(void)a;(void)s;(void)b; if (c)*c=NULL; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dev_CreateRSFromSubobj(ID3D12Device14 *This, UINT nm, const void *blob, SIZE_T bsz, LPCWSTR name, REFIID riid, void **ppv) {
   struct px_device *d = (struct px_device *)This;
   struct d3d12_wbuf wb; wbuf_init(&wb, bsz + 128);
   wbuf_u64(&wb, d->remote); wbuf_u32(&wb, nm); wbuf_wstr(&wb, name); wbuf_blob(&wb, blob, bsz);
   uint64_t rsh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_RS_SUBOBJ, wb.data, (uint32_t)wb.len, &rsh, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr) || !rsh) return FAILED(hr) ? hr : E_FAIL;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   o->lpVtbl = &g_rs_vtbl; o->ref = 1; o->remote = rsh; o->dev = d;
   ID3D12Device14_AddRef(This);
   hr = ID3D12RootSignature_QueryInterface((ID3D12RootSignature *)o, riid, ppv);
   ID3D12RootSignature_Release((ID3D12RootSignature *)o);
   return hr;
}

static const ID3D12Device14Vtbl g_dev_vtbl = {
   dev_QI, dev_AddRef, dev_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   dev_GetNodeCount, dev_CreateCommandQueue, dev_CreateCommandAllocator,
   dev_CreateGraphicsPipelineState, dev_CreateComputePipelineState, dev_CreateCommandList,
   dev_CheckFeatureSupport, dev_CreateDescriptorHeap, dev_GetDescIncSize, dev_CreateRootSignature,
   dev_CreateCBV, dev_CreateSRV, dev_CreateUAV, dev_CreateRTV, dev_CreateDSV, dev_CreateSampler,
   dev_CopyDescriptors, dev_CopyDescriptorsSimple, dev_GetResAllocInfo, dev_GetCustomHeapProps,
   dev_CreateCommittedResource, dev_CreateHeap, dev_CreatePlacedResource, dev_CreateReservedResource,
   dev_CreateSharedHandle, dev_OpenSharedHandle, dev_OpenSharedHandleByName,
   dev_MakeResident, dev_Evict, dev_CreateFence, dev_GetDeviceRemovedReason,
   dev_GetCopyableFootprints, dev_CreateQueryHeap, dev_SetStablePowerState,
   dev_CreateCommandSignature, dev_GetResourceTiling, dev_GetAdapterLuid,
   /* Device1 */ dev_CreatePipelineLibrary, dev_SetEventOnMultiFence, dev_SetResidencyPriority,
   /* Device2 */ dev_CreatePipelineState,
   /* Device3 */ dev_OpenHeapFromAddr, dev_OpenHeapFromFile, dev_EnqueueMakeResident,
   /* Device4 */ dev_CreateCommandList1, dev_CreateProtectedSession, dev_CreateCommittedResource1, dev_CreateHeap1, dev_CreateReservedResource1, dev_GetResAllocInfo1,
   /* Device5 */ dev_CreateLifetimeTracker, dev_RemoveDevice, dev_EnumMetaCommands, dev_EnumMetaParams, dev_CreateMetaCmd, dev_CreateStateObject, dev_GetRTASPrebuild, dev_CheckDriverId,
   /* Device6 */ dev_SetBgProcMode,
   /* Device7 */ dev_AddToStateObject, dev_CreateProtectedSession1,
   /* Device8 */ dev_GetResAllocInfo2, dev_CreateCommittedResource2, dev_CreatePlacedResource1, dev_CreateSamplerFeedbackUAV, dev_GetCopyableFootprints1,
   /* Device9 */ dev_CreateShaderCacheSession, dev_ShaderCacheControl, dev_CreateCommandQueue1,
   /* Device10 */ dev_CreateCommittedResource3, dev_CreatePlacedResource2, dev_CreateReservedResource2,
   /* Device11 */ dev_CreateSampler2,
   /* Device12 */ dev_GetResAllocInfo3,
   /* Device13 */ dev_OpenHeapFromAddr1,
   /* Device14 */ dev_CreateRSFromSubobj,
};

/* ============================================================================
 * Milestone 4: ID3D12DeviceExt5 (DLSS 4 CUBINs / CUDA descriptors / NVShaderExtn)
 *              + ID3DLowLatencyDevice (NVIDIA Reflex + DLSS Frame Generation!)
 * ============================================================================ */
static struct px_device *dev_from_ext(ID3D12DeviceExt5 *e) {
   return (struct px_device *)((uint8_t *)e - offsetof(struct px_device, ext_iface));
}
static HRESULT STDMETHODCALLTYPE devext_QI(ID3D12DeviceExt5 *This, REFIID riid, void **ppv) {
   return dev_QI(&dev_from_ext(This)->iface, riid, ppv);
}
static ULONG STDMETHODCALLTYPE devext_AddRef(ID3D12DeviceExt5 *This) { return dev_AddRef(&dev_from_ext(This)->iface); }
static ULONG STDMETHODCALLTYPE devext_Release(ID3D12DeviceExt5 *This) { return dev_Release(&dev_from_ext(This)->iface); }
static HRESULT STDMETHODCALLTYPE devext_GetVulkanHandles(ID3D12DeviceExt5 *This, VkInstance *i, VkPhysicalDevice *p, VkDevice *d) {
   (void)This; if (i) *i = NULL; if (p) *p = NULL; if (d) *d = NULL; return E_NOTIMPL;
}
static BOOL STDMETHODCALLTYPE devext_GetExtensionSupport(ID3D12DeviceExt5 *This, D3D12_VK_EXTENSION ext) {
   struct px_device *d = dev_from_ext(This);
   if (ext == D3D12_VK_NV_LOW_LATENCY_2) return TRUE; /* backed by native PE ID3DLowLatencyDevice */
   uint8_t req[12]; uint32_t e = (uint32_t)ext;
   memcpy(req, &d->remote, 8); memcpy(req + 8, &e, 4);
   uint32_t sup = 0, rl = 0;
   if (SUCCEEDED(vm_rpc(D3D12_OP_EXT_GET_SUPPORT, req, sizeof(req), &sup, 4, NULL, &rl)) && rl >= 4)
      return sup ? TRUE : FALSE;
   return FALSE;
}
static HRESULT devext_create_cubin_common(struct px_device *d, bool is_ex2,
   const void *cubin, UINT32 csz, UINT32 bx, UINT32 by, UINT32 bz, UINT32 smem, UINT32 flags,
   const char *name, D3D12_CUBIN_DATA_HANDLE **out_h)
{
   if (!cubin || !csz || !name || !out_h) return E_INVALIDARG;
   *out_h = NULL;
   struct d3d12_wbuf wb; wbuf_init(&wb, csz + 128U);
   wbuf_u64(&wb, d->remote);
   wbuf_u32(&wb, is_ex2 ? 1U : 0U);
   wbuf_u32(&wb, bx); wbuf_u32(&wb, by); wbuf_u32(&wb, bz);
   wbuf_u32(&wb, smem); wbuf_u32(&wb, flags);
   wbuf_str(&wb, name);
   wbuf_blob(&wb, cubin, csz);
   if (wb.oom) { wbuf_free(&wb); return E_OUTOFMEMORY; }
   uint64_t gh = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_EXT_CREATE_CUBIN, wb.data, (uint32_t)wb.len, &gh, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr) || !gh) return FAILED(hr) ? hr : E_FAIL;
   D3D12_CUBIN_DATA_HANDLE *h = calloc(1, sizeof(*h));
   if (!h) {
      uint64_t dq[2] = { d->remote, gh };
      vm_rpc(D3D12_OP_EXT_DESTROY_CUBIN, dq, sizeof(dq), NULL, 0, NULL, NULL);
      return E_OUTOFMEMORY;
   }
   h->vkCuFunction = (VkCuFunctionNVX)(uintptr_t)gh;
   h->blockX = bx; h->blockY = by; h->blockZ = bz;
   *out_h = h;
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE devext_CreateCubinWithName(
   ID3D12DeviceExt5 *This, const void *data, UINT32 sz, UINT32 bx, UINT32 by, UINT32 bz,
   const char *name, D3D12_CUBIN_DATA_HANDLE **out_h)
{
   return devext_create_cubin_common(dev_from_ext(This), false, data, sz, bx, by, bz, 0, 0, name, out_h);
}
static HRESULT STDMETHODCALLTYPE devext_DestroyCubin(ID3D12DeviceExt5 *This, D3D12_CUBIN_DATA_HANDLE *h) {
   struct px_device *d = dev_from_ext(This);
   if (!h) return E_INVALIDARG;
   vm_ring_drain(D3D12_ALL_RING_MASK);
   uint64_t req[2] = { d->remote, (uint64_t)(uintptr_t)h->vkCuFunction };
   HRESULT hr = vm_rpc(D3D12_OP_EXT_DESTROY_CUBIN, req, sizeof(req), NULL, 0, NULL, NULL);
   free(h);
   return hr;
}
static HRESULT STDMETHODCALLTYPE devext_GetCudaTexObj(
   ID3D12DeviceExt5 *This, D3D12_CPU_DESCRIPTOR_HANDLE srv, D3D12_CPU_DESCRIPTOR_HANDLE smp, UINT32 *out)
{
   struct px_device *d = dev_from_ext(This);
   if (!out) return E_INVALIDARG;
   vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   uint64_t req[3] = { d->remote, (uint64_t)srv.ptr, (uint64_t)smp.ptr };
   uint32_t h = 0, rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_EXT_GET_CUDA_TEX, req, sizeof(req), &h, 4, NULL, &rl);
   if (SUCCEEDED(hr) && rl >= 4) *out = h;
   return hr;
}
static HRESULT STDMETHODCALLTYPE devext_GetCudaSurfObj(
   ID3D12DeviceExt5 *This, D3D12_CPU_DESCRIPTOR_HANDLE uav, UINT32 *out)
{
   struct px_device *d = dev_from_ext(This);
   if (!out) return E_INVALIDARG;
   vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   uint64_t req[2] = { d->remote, (uint64_t)uav.ptr };
   uint32_t h = 0, rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_EXT_GET_CUDA_SURF, req, sizeof(req), &h, 4, NULL, &rl);
   if (SUCCEEDED(hr) && rl >= 4) *out = h;
   return hr;
}
static HRESULT STDMETHODCALLTYPE devext_CaptureUAVInfo(ID3D12DeviceExt5 *This, D3D12_UAV_INFO *info) {
   (void)This;
   tls_set_capture_uav(info);
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE devext_CreateResFromBorrowed(
   ID3D12DeviceExt5 *T, const D3D12_RESOURCE_DESC1 *d, UINT64 h, ID3D12Resource **r)
{
   (void)T; (void)d; (void)h; if (r) *r = NULL; return E_NOTIMPL;
}
static HRESULT STDMETHODCALLTYPE devext_GetVkQueueInfoEx(
   ID3D12DeviceExt5 *T, ID3D12CommandQueue *q, VkQueue *vq, UINT32 *qi, UINT32 *qf, UINT32 *qfam)
{
   (void)T; (void)q; if (vq) *vq = NULL; if (qi) *qi = 0; if (qf) *qf = 0; if (qfam) *qfam = 0; return E_NOTIMPL;
}
static BOOL STDMETHODCALLTYPE devext_SupportsCubin64(ID3D12DeviceExt5 *This) {
   struct px_device *d = dev_from_ext(This);
   if (d->cubin64_cached >= 0) return d->cubin64_cached ? TRUE : FALSE;
   uint32_t sup = 0, rl = 0;
   if (SUCCEEDED(vm_rpc(D3D12_OP_EXT_SUPPORTS_CUBIN64, &d->remote, 8, &sup, 4, NULL, &rl)) && rl >= 4) {
      d->cubin64_cached = sup ? 1 : 0;
      return sup ? TRUE : FALSE;
   }
   return FALSE;
}
static HRESULT STDMETHODCALLTYPE devext_CreateCubinExV2(
   ID3D12DeviceExt5 *This, D3D12_CREATE_CUBIN_SHADER_PARAMS *p)
{
   if (!p) return E_INVALIDARG;
   p->pNext = NULL;
   return devext_create_cubin_common(dev_from_ext(This), true,
      p->pCubin, p->size, p->blockX, p->blockY, p->blockZ, p->dynSharedMemBytes, p->flags,
      p->pShaderName, &p->hShader);
}
static HRESULT STDMETHODCALLTYPE devext_GetCudaMerged(
   ID3D12DeviceExt5 *This, D3D12_GET_CUDA_MERGED_TEXTURE_SAMPLER_OBJECT_PARAMS *p)
{
   struct px_device *d = dev_from_ext(This);
   if (!p) return E_INVALIDARG;
   p->pNext = NULL;
   vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   uint64_t req[3] = { d->remote, (uint64_t)p->texDesc, (uint64_t)p->smpDesc };
   uint64_t h = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_EXT_GET_CUDA_MERGED, req, sizeof(req), &h, 8, NULL, &rl);
   if (SUCCEEDED(hr) && rl >= 8) p->textureHandle = h;
   return hr;
}
static HRESULT STDMETHODCALLTYPE devext_GetCudaIndep(
   ID3D12DeviceExt5 *This, D3D12_GET_CUDA_INDEPENDENT_DESCRIPTOR_OBJECT_PARAMS *p)
{
   struct px_device *d = dev_from_ext(This);
   if (!p) return E_INVALIDARG;
   p->pNext = NULL;
   vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   uint8_t req[24];
   uint64_t desc_u64 = (uint64_t)p->desc;
   uint32_t ty = (uint32_t)p->type, z = 0;
   memcpy(req + 0, &d->remote, 8); memcpy(req + 8, &desc_u64, 8);
   memcpy(req + 16, &ty, 4); memcpy(req + 20, &z, 4);
   uint64_t h = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_EXT_GET_CUDA_INDEP, req, sizeof(req), &h, 8, NULL, &rl);
   if (SUCCEEDED(hr) && rl >= 8) p->handle = h;
   return hr;
}
static BOOL STDMETHODCALLTYPE devext_SupportsAGS(ID3D12DeviceExt5 *T, D3D12_AGS_EXTENSION e) { (void)T; (void)e; return FALSE; }
static HRESULT STDMETHODCALLTYPE devext_SetAGSSlot(ID3D12DeviceExt5 *T, UINT s) { (void)T; (void)s; return E_NOTIMPL; }
static BOOL STDMETHODCALLTYPE devext_IsNvShaderOpSup(ID3D12DeviceExt5 *This, UINT32 op) {
   struct px_device *d = dev_from_ext(This);
   uint8_t req[12]; memcpy(req, &d->remote, 8); memcpy(req + 8, &op, 4);
   uint32_t sup = 0, rl = 0;
   if (SUCCEEDED(vm_rpc(D3D12_OP_EXT_NV_SHADER_OP, req, sizeof(req), &sup, 4, NULL, &rl)) && rl >= 4)
      return sup ? TRUE : FALSE;
   return FALSE;
}
static HRESULT STDMETHODCALLTYPE devext_SetNvShaderSlot(ID3D12DeviceExt5 *This, UINT32 slot, UINT32 space, BOOL local) {
   struct px_device *d = dev_from_ext(This);
   uint64_t pk = pack_nv_slot_space(slot, space);
   if (local) {
      if (g_tls_nv_ext_idx != TLS_OUT_OF_INDEXES)
         TlsSetValue(g_tls_nv_ext_idx, (void *)(uintptr_t)pk);
      return S_OK;
   }
   InterlockedExchange64(&g_nv_global_packed, (LONG64)pk);
   uint8_t req[20];
   uint32_t loc = 0U;
   memcpy(req, &d->remote, 8); memcpy(req + 8, &slot, 4); memcpy(req + 12, &space, 4); memcpy(req + 16, &loc, 4);
   return vm_rpc_no_flush(D3D12_OP_EXT_SET_NV_SLOT, req, sizeof(req), NULL, 0, NULL, NULL);
}
static BOOL STDMETHODCALLTYPE devext_SetPsoFlagsNVAPI(ID3D12DeviceExt5 *This, D3D12_VK_EXT_PIPELINE_CREATION_STATE_FLAG fl) {
   struct px_device *d = dev_from_ext(This);
   uint8_t req[12]; uint32_t f = (uint32_t)fl;
   memcpy(req, &d->remote, 8); memcpy(req + 8, &f, 4);
   uint32_t ok = 0, rl = 0;
   if (SUCCEEDED(vm_rpc_no_flush(D3D12_OP_EXT_SET_PSO_FLAGS, req, sizeof(req), &ok, 4, NULL, &rl)) && rl >= 4)
      return ok ? TRUE : FALSE;
   return FALSE;
}
static const ID3D12DeviceExt5Vtbl g_devext_vtbl = {
   devext_QI, devext_AddRef, devext_Release,
   devext_GetVulkanHandles, devext_GetExtensionSupport,
   devext_CreateCubinWithName, devext_DestroyCubin,
   devext_GetCudaTexObj, devext_GetCudaSurfObj, devext_CaptureUAVInfo,
   devext_CreateResFromBorrowed, devext_GetVkQueueInfoEx,
   devext_SupportsCubin64, devext_CreateCubinExV2,
   devext_GetCudaMerged, devext_GetCudaIndep,
   devext_SupportsAGS, devext_SetAGSSlot,
   devext_IsNvShaderOpSup, devext_SetNvShaderSlot,
   devext_SetPsoFlagsNVAPI,
};

/* ---- Native PE-side ID3DLowLatencyDevice (Reflex + DLSS Frame Generation) ---- */
static uint64_t qpc_now_us(void) {
   static LARGE_INTEGER freq = { 0 };
   if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
   LARGE_INTEGER now;
   QueryPerformanceCounter(&now);
   return freq.QuadPart ? (uint64_t)((now.QuadPart * 1000000ULL) / (uint64_t)freq.QuadPart) : 0ULL;
}
static inline uint64_t ll_sem_read(uint32_t sem_id) {
   if (g_sem_pool_base && sem_id != UINT32_MAX && (size_t)sem_id * 16U + 8U <= g_sem_pool_size) {
      return __atomic_load_n((uint64_t *)(g_sem_pool_base + (size_t)sem_id * 16U), __ATOMIC_ACQUIRE);
   }
   return UINT64_MAX;
}
static void ll_poll_completed_locked(struct px_device *d, uint64_t now_us) {
   struct px_swapchain *sc = d->ll_active_sc;
   if (!sc || sc->present_sem_id == UINT32_MAX) return;
   uint64_t gpu_done = ll_sem_read(sc->present_sem_id);
   if (gpu_done == UINT64_MAX) return;
   for (UINT32 i = 0; i < 64U; i++) {
      if (d->ll_reports[i].frameID && !d->ll_rep_gpu_done[i] &&
          d->ll_rep_pseq[i] > 0 && d->ll_rep_pseq[i] <= gpu_done) {
         D3D12_FRAME_REPORT *rep = &d->ll_reports[i];
         rep->gpuRenderEndTime = now_us;
         if (rep->gpuRenderStartTime && now_us > rep->gpuRenderStartTime) {
            uint64_t dt = now_us - rep->gpuRenderStartTime;
            if (dt > 500000ULL) dt = 500000ULL;
            rep->gpuActiveRenderTimeUs = (UINT32)dt;
            rep->gpuFrameTimeUs = (UINT32)dt;
            if (d->ll_ema_gpu_us == 0) d->ll_ema_gpu_us = dt;
            else d->ll_ema_gpu_us = (d->ll_ema_gpu_us * 7ULL + dt) / 8ULL;
         }
         d->ll_rep_gpu_done[i] = 1;
      }
   }
}
static volatile LONG64 g_fg_tot_pres = 0;
static volatile LONG64 g_fg_sim_starts = 0;
static volatile LONG64 g_fg_pres_starts = 0;
static volatile LONG64 g_fg_oob_pres = 0;
static volatile LONG64 g_fg_sleep_us = 0;
static volatile LONG64 g_fg_last_log_us = 0;

static void ll_fill_present_diag(struct px_device *d, uint32_t sc_w, uint32_t sc_h,
                                 struct d3d12_uop_metal_present_args *pa) {
   typedef void (WINAPI *pfn_ngx_state_t)(unsigned int *, unsigned int *, unsigned int *, unsigned int *);
   static int s_helper_checked = 0;
   static int s_is_helper = 0;
   static uint32_t s_poll_div = 0;
   static int s_has_dlssg_mod = 0;
   static int s_has_fsr_fg_mod = 0;
   static pfn_ngx_state_t s_ngx_get_state = NULL;
   static unsigned int s_prev_sr_seq = 0;
   static unsigned int s_prev_fg_seq = 0;
   static uint32_t s_sr_hold = 0;
   static uint32_t s_fg_hold = 0;
   static uint32_t s_fg_supp = 0;
   static uint32_t s_ngx_in_w = 0;
   static uint32_t s_ngx_in_h = 0;
   static uint32_t s_vp_latched_w = 0;
   static uint32_t s_vp_latched_h = 0;
   static uint32_t s_vp_hold = 0;
   static uint64_t s_prev_sim = 0;
   static uint64_t s_prev_oob = 0;
   static uint32_t s_sim_hold = 0;
   static uint32_t s_oob_hold = 0;
   static uint32_t s_fsr_fg_hold = 0;
   static uint64_t s_base_seq = 0;

   if (!s_helper_checked) {
      s_helper_checked = 1;
      WCHAR exe_path[MAX_PATH];
      DWORD len = GetModuleFileNameW(NULL, exe_path, MAX_PATH);
      if (len > 0 && len < MAX_PATH) {
         const WCHAR *base = exe_path;
         for (const WCHAR *p = exe_path; *p; p++) {
            if (*p == L'\\' || *p == L'/') base = p + 1;
         }
         if (_wcsicmp(base, L"steam.exe") == 0 ||
             _wcsicmp(base, L"steamwebhelper.exe") == 0 ||
             _wcsicmp(base, L"redprelauncher.exe") == 0 ||
             _wcsicmp(base, L"crashreporter.exe") == 0 ||
             _wcsicmp(base, L"redengineerrorreporter.exe") == 0 ||
             _wcsicmp(base, L"crs-handler.exe") == 0) {
            s_is_helper = 1;
         }
      }
   }

   uint64_t sim = (uint64_t)InterlockedCompareExchange64(&g_fg_sim_starts, 0, 0);
   uint64_t oob = (uint64_t)InterlockedCompareExchange64(&g_fg_oob_pres, 0, 0);
   uint64_t d_sim = sim - s_prev_sim;
   uint64_t d_oob = oob - s_prev_oob;
   s_prev_sim = sim;
   s_prev_oob = oob;
   if (d_sim > 0) s_sim_hold = 16U;
   else if (s_sim_hold > 0) s_sim_hold--;
   if (d_oob > 0) s_oob_hold = 30U;
   else if (s_oob_hold > 0) s_oob_hold--;

   if ((s_poll_div++ & 15U) == 0U) {
      if (!s_has_dlssg_mod &&
          (GetModuleHandleW(L"nvngx_dlssg.dll") != NULL || GetModuleHandleW(L"sl.dlss_g.dll") != NULL)) {
         s_has_dlssg_mod = 1;
      }
      if (!s_has_fsr_fg_mod &&
          (GetModuleHandleW(L"amd_fidelityfx_framegeneration_dx12.dll") != NULL ||
           GetModuleHandleW(L"ffx_frameinterpolation_x64.dll") != NULL ||
           GetModuleHandleW(L"ffx_fsr3_x64.dll") != NULL ||
           GetModuleHandleW(L"sl.fsr_fg.dll") != NULL ||
           GetModuleHandleW(L"libxefg.dll") != NULL)) {
         s_has_fsr_fg_mod = 1;
      }
      if (!s_ngx_get_state) {
         HMODULE m = GetModuleHandleW(L"_nvngx.dll");
         if (!m) m = GetModuleHandleW(L"nvngx.dll");
         if (m) s_ngx_get_state = (pfn_ngx_state_t)(void *)GetProcAddress(m, "NVGPU_NGX_GetState");
      }
   }

   unsigned int nflags = 0, sr_seq = 0, fg_seq = 0, dims[4] = {0, 0, 0, 0};
   unsigned int d_sr = 0, d_fg = 0;
   if (s_ngx_get_state) {
      s_ngx_get_state(&nflags, &sr_seq, &fg_seq, dims);
      d_sr = sr_seq - s_prev_sr_seq;
      d_fg = fg_seq - s_prev_fg_seq;
      s_prev_sr_seq = sr_seq;
      s_prev_fg_seq = fg_seq;
      if (d_sr != 0U && (nflags & 4U) != 0U) s_sr_hold = 30U;
      else if ((nflags & 4U) == 0U) s_sr_hold = 0U;
      else if (s_sr_hold > 0U) s_sr_hold--;

      if (d_fg != 0U && (nflags & 2U) != 0U) s_fg_hold = 30U;
      else if ((nflags & 2U) == 0U) s_fg_hold = 0U;
      else if (s_fg_hold > 0U) s_fg_hold--;

      if ((nflags & 4U) != 0U && dims[0] >= 160U && dims[1] >= 90U) {
         s_ngx_in_w = dims[0];
         s_ngx_in_h = dims[1];
      } else if ((nflags & 4U) == 0U) {
         s_ngx_in_w = 0U;
         s_ngx_in_h = 0U;
      }
   }
   s_fg_supp = (s_has_dlssg_mod || s_has_fsr_fg_mod || (nflags & 1U) != 0U || oob > 0ULL) ? 1U : 0U;

   /* Harvest accumulated DSV-bound 3D scene viewports for non-DLSS upscalers (FSR/XeSS/TSR/TAAU) */
   uint32_t frame_3d_draws = 0;
   if (d && sc_w >= 320U && sc_h >= 180U) {
      struct px_vp_cand snap[PX_DSV_VP_SLOTS];
      AcquireSRWLockExclusive(&d->vp_lock);
      memcpy(snap, d->frame_dsv_vps, sizeof(snap));
      frame_3d_draws = d->frame_dsv_total_draws;
      memset(d->frame_dsv_vps, 0, sizeof(d->frame_dsv_vps));
      d->frame_dsv_total_draws = 0;
      ReleaseSRWLockExclusive(&d->vp_lock);

      uint32_t best_draws = 0, best_w = 0, best_h = 0;
      for (uint32_t i = 0; i < PX_DSV_VP_SLOTS; i++) {
         uint32_t vw = snap[i].w, vh = snap[i].h, dr = snap[i].draws;
         if (dr < 8U || vw > sc_w || vh > sc_h || vw < 160U || vh < 90U) continue;
         /* Match swapchain aspect ratio within ~10% */
         int64_t lhs = (int64_t)vw * (int64_t)sc_h;
         int64_t rhs = (int64_t)vh * (int64_t)sc_w;
         int64_t diff = (lhs >= rhs) ? (lhs - rhs) : (rhs - lhs);
         if (diff * 10LL > rhs) continue;
         if (dr > best_draws) {
            best_draws = dr;
            best_w = vw;
            best_h = vh;
         }
      }
      if (best_draws >= 8U) {
         s_vp_latched_w = best_w;
         s_vp_latched_h = best_h;
         s_vp_hold = 30U;
      } else if (s_vp_hold > 0U) {
         s_vp_hold--;
      }
   }

   /* Detect non-DLSS guest frame generation (e.g. FSR 3 FG / XeFG):
    * require >=3 interpolated (scene-less or sim_start-less) presents within a sliding
    * window so single-frame menu/loading hiccups never trigger a false FG state. */
   static uint32_t s_interp_score = 0;
   bool is_interp_cand = (s_sim_hold > 0U && d_sim == 0ULL) ||
                         (s_has_fsr_fg_mod && frame_3d_draws == 0U && s_vp_hold > 0U);
   if (is_interp_cand) {
      if (s_interp_score < 8U) s_interp_score += 2U;
   } else if (s_interp_score > 0U) {
      s_interp_score--;
   }
   if (s_interp_score >= 5U) {
      s_fsr_fg_hold = 20U;
   } else if (s_fsr_fg_hold > 0U) {
      s_fsr_fg_hold--;
   }

   bool guest_fg_on = (s_fg_hold > 0U || s_oob_hold > 0U || s_fsr_fg_hold > 0U);
   uint64_t d_base = 1ULL;
   if (s_sim_hold > 0U) {
      d_base = d_sim;
   } else if (s_fg_hold > 0U || s_oob_hold > 0U) {
      if (d_oob > 0ULL) d_base = 0ULL;
      else if (s_sr_hold > 0U) d_base = (uint64_t)d_sr;
      else d_base = 1ULL;
   } else if (s_has_fsr_fg_mod && s_fsr_fg_hold > 0U) {
      d_base = (frame_3d_draws >= 8U) ? 1ULL : 0ULL;
   }
   s_base_seq += d_base;

   uint32_t rw = sc_w, rh = sc_h;
   if (s_sr_hold > 0U && s_ngx_in_w > 0U && s_ngx_in_h > 0U) {
      rw = s_ngx_in_w;
      rh = s_ngx_in_h;
   } else if (s_vp_hold > 0U && s_vp_latched_w > 0U && s_vp_latched_h > 0U &&
              s_vp_latched_w <= sc_w && s_vp_latched_h <= sc_h) {
      rw = s_vp_latched_w;
      rh = s_vp_latched_h;
   }

   uint32_t wflags = 0U;
   if (guest_fg_on)    wflags |= (1U << 0);  /* NVK_WSI_FLAG_GUEST_FG_ACTIVE */
   if (s_fg_supp)      wflags |= (1U << 1);  /* NVK_WSI_FLAG_GUEST_FG_SUPPORTED */
   if (s_sr_hold > 0U) wflags |= (1U << 2);  /* NVK_WSI_FLAG_DLSS_SR_ACTIVE */
   if (s_is_helper)    wflags |= (1U << 3);  /* NVK_WSI_FLAG_HELPER_APP */
   if (s_fg_hold == 0U && s_oob_hold == 0U && s_fsr_fg_hold > 0U)
      wflags |= (1U << 4);                   /* NVK_WSI_FLAG_OTHER_FG_ACTIVE (FSR3/XeFG) */

   pa->fg_sim_starts = sim;
   pa->fg_pres_starts = (uint64_t)InterlockedCompareExchange64(&g_fg_pres_starts, 0, 0);
   pa->fg_oob_pres = oob;
   pa->fg_sleep_us = (uint64_t)InterlockedCompareExchange64(&g_fg_sleep_us, 0, 0);
   pa->fg_min_us = d ? d->ll_min_us : 0U;
   pa->fg_ll_mode = d ? (uint32_t)d->ll_mode : 0U;
   pa->wsi_flags = wflags;
   pa->_wsi_pad = 0U;
   pa->render_w = rw;
   pa->render_h = rh;
   pa->base_frame_seq = s_base_seq;
}

static void ll_on_present_complete(struct px_device *d, uint64_t present_seq) {
   if (!d) return;
   uint64_t now = qpc_now_us();
   InterlockedIncrement64(&g_fg_tot_pres);
   AcquireSRWLockExclusive(&d->ll_lock);
   /* Bind the most recent unbound frame report to this present sequence */
   for (UINT32 step = 1; step <= 4U; step++) {
      UINT32 idx = (d->ll_rep_idx + 64U - step) & 63U;
      if (d->ll_reports[idx].frameID && d->ll_rep_pseq[idx] == 0) {
         d->ll_rep_pseq[idx] = present_seq;
         break;
      }
   }
   ll_poll_completed_locked(d, now);
   ReleaseSRWLockExclusive(&d->ll_lock);
}
static void ll_sleep_until_us(uint64_t target_us) {
   uint64_t now;
   while ((now = qpc_now_us()) < target_us) {
      uint64_t rem = target_us - now;
      if (rem > 2000ULL) Sleep((DWORD)((rem - 1000ULL) / 1000ULL));
      else SwitchToThread();
   }
}
static struct px_device *dev_from_ll(ID3DLowLatencyDevice *l) {
   return (struct px_device *)((uint8_t *)l - offsetof(struct px_device, ll_iface));
}
static HRESULT STDMETHODCALLTYPE ll_QI(ID3DLowLatencyDevice *This, REFIID riid, void **ppv) { return dev_QI(&dev_from_ll(This)->iface, riid, ppv); }
static ULONG STDMETHODCALLTYPE ll_AddRef(ID3DLowLatencyDevice *This) { return dev_AddRef(&dev_from_ll(This)->iface); }
static ULONG STDMETHODCALLTYPE ll_Release(ID3DLowLatencyDevice *This) { return dev_Release(&dev_from_ll(This)->iface); }
static BOOL STDMETHODCALLTYPE ll_SupportsLowLatency(ID3DLowLatencyDevice *This) { (void)This; return TRUE; }
static HRESULT STDMETHODCALLTYPE ll_LatencySleep(ID3DLowLatencyDevice *This) {
   struct px_device *d = dev_from_ll(This);
   uint64_t now = qpc_now_us();
   AcquireSRWLockExclusive(&d->ll_lock);
   ll_poll_completed_locked(d, now);
   BOOL mode = d->ll_mode;
   UINT32 min_us = d->ll_min_us;
   UINT64 last = d->ll_last_sleep_us;
   uint32_t sc_sem = UINT32_MAX;
   uint64_t sc_pseq = 0;
   if (d->ll_active_sc) {
      sc_sem = d->ll_active_sc->present_sem_id;
      sc_pseq = d->ll_active_sc->present_count;
   }
   ReleaseSRWLockExclusive(&d->ll_lock);

   if (mode) {
      /* 1. Reflex GPU queue-depth back-pressure: allow 4 queued presents so 2x/3x/4x
       * DLSS Frame Generation can pipeline generated + real presents without stalling! */
      if (sc_sem != UINT32_MAX && sc_pseq > 4ULL) {
         uint64_t want = sc_pseq - 4ULL;
         if (ll_sem_read(sc_sem) < want && g_unix_disp) {
            struct d3d12_uop_wait_fence_args wa = { sc_sem, UINT32_MAX, want, 0, 0 };
            g_unix_disp(g_unix_handle, D3D12_UOP_WAIT_FENCE, &wa);
         }
      }
      /* 2. Reflex FPS cap (minimum_interval_us, 0 when uncapped) */
      if (min_us > 0 && last > 0) {
         ll_sleep_until_us(last + (uint64_t)min_us);
      }
   }
   uint64_t done_us = qpc_now_us();
   if (done_us > now) InterlockedAdd64(&g_fg_sleep_us, (LONG64)(done_us - now));
   AcquireSRWLockExclusive(&d->ll_lock);
   ll_poll_completed_locked(d, done_us);
   d->ll_last_sleep_us = done_us;
   ReleaseSRWLockExclusive(&d->ll_lock);
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE ll_SetSleepMode(ID3DLowLatencyDevice *This, BOOL mode, BOOL boost, UINT32 min_us) {
   struct px_device *d = dev_from_ll(This);
   AcquireSRWLockExclusive(&d->ll_lock);
   d->ll_mode = mode; d->ll_boost = boost; d->ll_min_us = min_us;
   ReleaseSRWLockExclusive(&d->ll_lock);
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE ll_SetMarker(ID3DLowLatencyDevice *This, UINT64 frame_id, UINT32 marker) {
   struct px_device *d = dev_from_ll(This);
   if (frame_id == 0) return S_OK;
   uint64_t ts = qpc_now_us();
   AcquireSRWLockExclusive(&d->ll_lock);
   ll_poll_completed_locked(d, ts);
   INT32 slot = -1;
   for (UINT32 i = 0; i < 64U; i++) {
      if (d->ll_reports[i].frameID == frame_id) { slot = (INT32)i; break; }
   }
   if (slot < 0) {
      slot = (INT32)(d->ll_rep_idx & 63U);
      d->ll_rep_idx = (d->ll_rep_idx + 1U) & 63U;
      memset(&d->ll_reports[slot], 0, sizeof(d->ll_reports[slot]));
      d->ll_reports[slot].frameID = frame_id;
      d->ll_rep_pseq[slot] = 0;
      d->ll_rep_gpu_done[slot] = 0;
   }
   D3D12_FRAME_REPORT *rep = &d->ll_reports[slot];
   switch (marker) {
   case 0: /* VK_LATENCY_MARKER_SIMULATION_START_NV */
      InterlockedIncrement64(&g_fg_sim_starts);
      rep->simStartTime = ts; break;
   case 1: /* VK_LATENCY_MARKER_SIMULATION_END_NV */
      rep->simEndTime = ts; break;
   case 2: /* VK_LATENCY_MARKER_RENDERSUBMIT_START_NV */
      rep->renderSubmitStartTime = ts;
      rep->driverStartTime = ts;
      rep->osRenderQueueStartTime = ts;
      rep->gpuRenderStartTime = ts;
      break;
   case 3: /* VK_LATENCY_MARKER_RENDERSUBMIT_END_NV */
      rep->renderSubmitEndTime = ts;
      rep->driverEndTime = ts;
      rep->osRenderQueueEndTime = ts;
      if (rep->simStartTime && ts > rep->simStartTime) {
         uint64_t cpu_dt = ts - rep->simStartTime;
         if (cpu_dt > 200000ULL) cpu_dt = 200000ULL;
         if (d->ll_ema_cpu_us == 0) d->ll_ema_cpu_us = cpu_dt;
         else d->ll_ema_cpu_us = (d->ll_ema_cpu_us * 7ULL + cpu_dt) / 8ULL;
      }
      break;
   case 4: /* VK_LATENCY_MARKER_PRESENT_START_NV */
      InterlockedIncrement64(&g_fg_pres_starts);
      rep->presentStartTime = ts; break;
   case 5: /* VK_LATENCY_MARKER_PRESENT_END_NV */
      rep->presentEndTime = ts;
      if (d->ll_active_sc && d->ll_rep_pseq[slot] == 0)
         d->ll_rep_pseq[slot] = d->ll_active_sc->present_count;
      if (!d->ll_rep_gpu_done[slot]) {
         rep->gpuRenderEndTime = ts;
         if (rep->gpuRenderStartTime && ts > rep->gpuRenderStartTime) {
            rep->gpuActiveRenderTimeUs = (UINT32)(ts - rep->gpuRenderStartTime);
            rep->gpuFrameTimeUs = rep->gpuActiveRenderTimeUs;
         }
      }
      break;
   case 6: /* VK_LATENCY_MARKER_INPUT_SAMPLE_NV */
      rep->inputSampleTime = ts; break;
   case 7: /* VK_LATENCY_MARKER_TRIGGER_FLASH_NV */
      break;
   case 8: /* VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV (DLSS FG) */
      if (!rep->renderSubmitStartTime) rep->renderSubmitStartTime = ts;
      if (!rep->driverStartTime) rep->driverStartTime = ts;
      if (!rep->osRenderQueueStartTime) rep->osRenderQueueStartTime = ts;
      if (!rep->gpuRenderStartTime) rep->gpuRenderStartTime = ts;
      break;
   case 9: /* VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV (DLSS FG) */
      if (!rep->renderSubmitEndTime) rep->renderSubmitEndTime = ts;
      if (!rep->driverEndTime) rep->driverEndTime = ts;
      if (!rep->osRenderQueueEndTime) rep->osRenderQueueEndTime = ts;
      break;
   case 10: /* VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV (DLSS FG) */
      InterlockedIncrement64(&g_fg_oob_pres);
      if (!rep->presentStartTime) rep->presentStartTime = ts;
      break;
   case 11: /* VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV (DLSS FG) */
      rep->presentEndTime = ts;
      if (d->ll_active_sc && d->ll_rep_pseq[slot] == 0)
         d->ll_rep_pseq[slot] = d->ll_active_sc->present_count;
      if (!d->ll_rep_gpu_done[slot]) {
         rep->gpuRenderEndTime = ts;
         if (rep->gpuRenderStartTime && ts > rep->gpuRenderStartTime) {
            rep->gpuActiveRenderTimeUs = (UINT32)(ts - rep->gpuRenderStartTime);
            rep->gpuFrameTimeUs = rep->gpuActiveRenderTimeUs;
         }
      }
      break;
   default: break;
   }
   ReleaseSRWLockExclusive(&d->ll_lock);
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE ll_GetLatencyInfo(ID3DLowLatencyDevice *This, D3D12_LATENCY_RESULTS *res) {
   struct px_device *d = dev_from_ll(This);
   if (!res) return E_INVALIDARG;
   memset(res, 0, sizeof(*res));
   res->version = 1;
   uint64_t now = qpc_now_us();
   AcquireSRWLockExclusive(&d->ll_lock);
   ll_poll_completed_locked(d, now);
   UINT32 head = d->ll_rep_idx & 63U;
   UINT32 out = 0;
   for (UINT32 i = 0; i < 64U; i++) {
      const D3D12_FRAME_REPORT *rep = &d->ll_reports[(head + i) & 63U];
      if (rep->frameID != 0 && rep->presentEndTime != 0) {
         res->frame_reports[out++] = *rep;
      }
   }
   ReleaseSRWLockExclusive(&d->ll_lock);
   return S_OK;
}
static const ID3DLowLatencyDeviceVtbl g_ll_vtbl = {
   ll_QI, ll_AddRef, ll_Release,
   ll_SupportsLowLatency, ll_LatencySleep, ll_SetSleepMode, ll_SetMarker, ll_GetLatencyInfo,
};

/* ============================================================================
 * Exported D3D12Core entrypoints + Agility SDK DeviceFactory / SDKConfiguration / DRED
 * ============================================================================ */
static LUID resolve_dxgi_adapter_luid(IUnknown *pAdapter) {
   LUID luid = { 0, 0 };
   IDXGIAdapter *adp = NULL;
   if (pAdapter) {
      IUnknown_QueryInterface(pAdapter, &IID_IDXGIAdapter, (void **)&adp);
   }
   if (!adp) {
      HMODULE hdxgi = GetModuleHandleA("dxgi.dll");
      if (!hdxgi) hdxgi = LoadLibraryA("dxgi.dll");
      if (hdxgi) {
         typedef HRESULT (WINAPI *PFN_CreateDXGIFactory1)(REFIID, void **);
         PFN_CreateDXGIFactory1 pCreate = (PFN_CreateDXGIFactory1)(void *)GetProcAddress(hdxgi, "CreateDXGIFactory1");
         if (pCreate) {
            IDXGIFactory1 *fac = NULL;
            if (SUCCEEDED(pCreate(&IID_IDXGIFactory1, (void **)&fac)) && fac) {
               IDXGIFactory1_EnumAdapters(fac, 0, &adp);
               IDXGIFactory1_Release(fac);
            }
         }
      }
   }
   if (adp) {
      DXGI_ADAPTER_DESC desc;
      memset(&desc, 0, sizeof(desc));
      if (SUCCEEDED(IDXGIAdapter_GetDesc(adp, &desc))) {
         luid = desc.AdapterLuid;
      }
      IDXGIAdapter_Release(adp);
   }
   return luid;
}

__declspec(dllexport) HRESULT WINAPI D3D12VMCreateDevice(
   IUnknown *pAdapter, D3D_FEATURE_LEVEL MinFeatureLevel, REFIID riid, void **ppDevice)
{
   (void)g_vkd3d_marker;
   LUID dxgi_luid = resolve_dxgi_adapter_luid(pAdapter);
   struct {
      struct d3d12_w_create_device_req hdr;
      char app_name[256];
   } rq_pkt;
   memset(&rq_pkt, 0, sizeof(rq_pkt));
   rq_pkt.hdr.min_feature_level = (uint32_t)MinFeatureLevel;
   rq_pkt.hdr.flags = 0;
   rq_pkt.hdr.adapter_luid_lo = dxgi_luid.LowPart;
   rq_pkt.hdr.adapter_luid_hi = dxgi_luid.HighPart;
   uint32_t rq_len = (uint32_t)sizeof(rq_pkt.hdr);
   char exe_path[MAX_PATH];
   DWORD elen = GetModuleFileNameA(NULL, exe_path, sizeof(exe_path));
   if (elen > 0 && elen < sizeof(exe_path)) {
      const char *s1 = strrchr(exe_path, '\\');
      const char *s2 = strrchr(exe_path, '/');
      const char *base = (s1 > s2) ? (s1 + 1) : (s2 ? (s2 + 1) : exe_path);
      size_t bl = strlen(base);
      if (bl > 0 && bl < sizeof(rq_pkt.app_name)) {
         memcpy(rq_pkt.app_name, base, bl + 1U);
         rq_len += (uint32_t)(bl + 1U);
      }
   }
   struct d3d12_w_create_device_resp rp; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_CREATE_DEVICE, &rq_pkt, rq_len, &rp, sizeof(rp), NULL, &rl);
   if (FAILED(hr) || rl < sizeof(rp) || !rp.dev_handle) return FAILED(hr) ? hr : E_FAIL;
   if (!ppDevice) { vm_release_guest_obj(rp.dev_handle, 0); return S_FALSE; }
   struct px_device *d = calloc(1, sizeof(*d));
   if (!d) return E_OUTOFMEMORY;
   d->iface.lpVtbl = &g_dev_vtbl; d->ext_iface.lpVtbl = &g_devext_vtbl; d->ll_iface.lpVtbl = &g_ll_vtbl;
   d->ref = 1; d->remote = rp.dev_handle; d->cubin64_cached = -1;
   InitializeSRWLock(&d->ll_lock);
   InitializeSRWLock(&d->dev_cal_lock);
   InitializeSRWLock(&d->cbuf_lock);
   d->adapter = pAdapter; if (pAdapter) IUnknown_AddRef(pAdapter);
   memcpy(d->desc_inc, rp.desc_inc, sizeof(d->desc_inc));
   if (dxgi_luid.LowPart || dxgi_luid.HighPart) {
      d->luid = dxgi_luid;
   } else {
      d->luid.LowPart = rp.adapter_luid_lo; d->luid.HighPart = rp.adapter_luid_hi;
   }
   d->node_count = rp.node_count ? rp.node_count : 1U;
   hr = ID3D12Device14_QueryInterface(&d->iface, riid, ppDevice);
   ID3D12Device14_Release(&d->iface);
   return hr;
}

__declspec(dllexport) HRESULT WINAPI D3D12VMSerializeVersionedRootSignature(
   const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *pRS, ID3DBlob **ppBlob, ID3DBlob **ppErr)
{
   if (ppErr) *ppErr = NULL;
   if (!pRS || !ppBlob) return E_INVALIDARG;
   struct d3d12_wbuf wb; wbuf_init(&wb, 1024);
   ser_pack_vrs(&wb, pRS);
   if (wb.oom) { wbuf_free(&wb); return E_OUTOFMEMORY; }
   void *heap_rp = NULL; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_SERIALIZE_VRS, wb.data, (uint32_t)wb.len, NULL, 0, &heap_rp, &rl);
   wbuf_free(&wb);
   if (SUCCEEDED(hr) && heap_rp && rl > 0) *ppBlob = create_blob(heap_rp, rl);
   vm_free_resp(heap_rp);
   return hr;
}

__declspec(dllexport) HRESULT WINAPI D3D12VMSerializeRootSignature(
   const D3D12_ROOT_SIGNATURE_DESC *pRS, D3D_ROOT_SIGNATURE_VERSION ver, ID3DBlob **ppBlob, ID3DBlob **ppErr)
{
   if (!pRS) return E_INVALIDARG;
   D3D12_VERSIONED_ROOT_SIGNATURE_DESC v; memset(&v, 0, sizeof(v));
   v.Version = ver; v.Desc_1_0 = *pRS;
   return D3D12VMSerializeVersionedRootSignature(&v, ppBlob, ppErr);
}

__declspec(dllexport) HRESULT WINAPI D3D12VMCreateVersionedRootSignatureDeserializer(
   LPCVOID src, SIZE_T sz, REFIID riid, void **ppv)
{
   if (!src || !sz || !ppv) return E_INVALIDARG;
   void *rp = NULL; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_DESERIALIZE_VRS, src, (uint32_t)sz, NULL, 0, &rp, &rl);
   if (FAILED(hr) || !rp || !rl) { vm_free_resp(rp); return FAILED(hr) ? hr : E_FAIL; }
   struct px_vrs_deser *d = calloc(1, sizeof(*d));
   d->iface.lpVtbl = &g_vrsd_vtbl; d->ref = 1; arena_init(&d->arena);
   struct d3d12_rbuf r; rbuf_init(&r, (const uint8_t *)rp, rl);
   bool ok = ser_unpack_vrs(&r, &d->arena, &d->desc);
   vm_free_resp(rp);
   if (!ok) { arena_free(&d->arena); free(d); return E_FAIL; }
   hr = ID3D12VersionedRootSignatureDeserializer_QueryInterface(&d->iface, riid, ppv);
   ID3D12VersionedRootSignatureDeserializer_Release(&d->iface);
   return hr;
}

__declspec(dllexport) HRESULT WINAPI D3D12VMCreateRootSignatureDeserializer(
   LPCVOID src, SIZE_T sz, REFIID riid, void **ppv)
{
   return D3D12VMCreateVersionedRootSignatureDeserializer(src, sz, riid, ppv);
}

/* ---- Agility SDK: ID3D12DeviceFactory + ID3D12DeviceConfiguration1 + ID3D12SDKConfiguration1 ---- */
struct px_dev_factory {
   ID3D12DeviceFactory        fac_iface;
   ID3D12DeviceConfiguration1 cfg_iface;
   LONG                       ref;
   D3D12_DEVICE_FACTORY_FLAGS flags;
};
static const ID3D12DeviceFactoryVtbl        g_dfac_vtbl;
static const ID3D12DeviceConfiguration1Vtbl g_dcfg_vtbl;

static struct px_dev_factory *dfac_from_cfg(ID3D12DeviceConfiguration1 *c) {
   return (struct px_dev_factory *)((uint8_t *)c - offsetof(struct px_dev_factory, cfg_iface));
}
static HRESULT STDMETHODCALLTYPE dfac_QI(ID3D12DeviceFactory *This, REFIID riid, void **ppv) {
   struct px_dev_factory *f = (struct px_dev_factory *)This;
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12DeviceFactory)) {
      InterlockedIncrement(&f->ref); *ppv = &f->fac_iface; return S_OK;
   }
   if (IsEqualGUID(riid, &IID_ID3D12DeviceConfiguration) || IsEqualGUID(riid, &IID_ID3D12DeviceConfiguration1)) {
      InterlockedIncrement(&f->ref); *ppv = &f->cfg_iface; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE dfac_AddRef(ID3D12DeviceFactory *This) { return (ULONG)InterlockedIncrement(&((struct px_dev_factory *)This)->ref); }
static ULONG STDMETHODCALLTYPE dfac_Release(ID3D12DeviceFactory *This) {
   struct px_dev_factory *f = (struct px_dev_factory *)This;
   ULONG r = (ULONG)InterlockedDecrement(&f->ref);
   if (r == 0) free(f);
   return r;
}
static HRESULT STDMETHODCALLTYPE dfac_InitGlobal(ID3D12DeviceFactory *T) { (void)T; return S_OK; }
static HRESULT STDMETHODCALLTYPE dfac_ApplyGlobal(ID3D12DeviceFactory *T) { (void)T; return S_OK; }
static HRESULT STDMETHODCALLTYPE dfac_SetFlags(ID3D12DeviceFactory *T, D3D12_DEVICE_FACTORY_FLAGS f) { ((struct px_dev_factory *)T)->flags = f; return S_OK; }
static D3D12_DEVICE_FACTORY_FLAGS STDMETHODCALLTYPE dfac_GetFlags(ID3D12DeviceFactory *T) { return ((struct px_dev_factory *)T)->flags; }
static HRESULT STDMETHODCALLTYPE dfac_GetCfgIface(ID3D12DeviceFactory *T, REFCLSID c, REFIID i, void **p) { (void)T;(void)c;(void)i; if (p)*p=NULL; return E_NOINTERFACE; }
static HRESULT STDMETHODCALLTYPE dfac_EnableExp(ID3D12DeviceFactory *T, UINT n, const IID *i, void *c, UINT *s) { (void)T;(void)n;(void)i;(void)c;(void)s; return S_OK; }
static HRESULT STDMETHODCALLTYPE dfac_CreateDevice(ID3D12DeviceFactory *T, IUnknown *a, D3D_FEATURE_LEVEL fl, REFIID riid, void **ppv) {
   (void)T; return D3D12VMCreateDevice(a, fl, riid, ppv);
}
static const ID3D12DeviceFactoryVtbl g_dfac_vtbl = {
   dfac_QI, dfac_AddRef, dfac_Release,
   dfac_InitGlobal, dfac_ApplyGlobal, dfac_SetFlags, dfac_GetFlags, dfac_GetCfgIface, dfac_EnableExp, dfac_CreateDevice,
};

static HRESULT STDMETHODCALLTYPE dcfg_QI(ID3D12DeviceConfiguration1 *T, REFIID r, void **p) { return dfac_QI(&dfac_from_cfg(T)->fac_iface, r, p); }
static ULONG STDMETHODCALLTYPE dcfg_AddRef(ID3D12DeviceConfiguration1 *T) { return dfac_AddRef(&dfac_from_cfg(T)->fac_iface); }
static ULONG STDMETHODCALLTYPE dcfg_Release(ID3D12DeviceConfiguration1 *T) { return dfac_Release(&dfac_from_cfg(T)->fac_iface); }
static D3D12_DEVICE_CONFIGURATION_DESC *STDMETHODCALLTYPE dcfg_GetDesc(ID3D12DeviceConfiguration1 *T, D3D12_DEVICE_CONFIGURATION_DESC *ret) {
   (void)T; memset(ret, 0, sizeof(*ret)); ret->SDKVersion = D3D12_SDK_VERSION; return ret;
}
static HRESULT STDMETHODCALLTYPE dcfg_GetExp(ID3D12DeviceConfiguration1 *T, GUID *g, UINT n) { (void)T;(void)g;(void)n; return E_NOTIMPL; }
static HRESULT STDMETHODCALLTYPE dcfg_SerVRS(ID3D12DeviceConfiguration1 *T, const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *d, ID3DBlob **b, ID3DBlob **e) {
   (void)T; return D3D12VMSerializeVersionedRootSignature(d, b, e);
}
static HRESULT STDMETHODCALLTYPE dcfg_DeserVRS(ID3D12DeviceConfiguration1 *T, const void *b, SIZE_T s, REFIID r, void **p) {
   (void)T; return D3D12VMCreateVersionedRootSignatureDeserializer(b, s, r, p);
}
static HRESULT STDMETHODCALLTYPE dcfg_DeserSubobj(ID3D12DeviceConfiguration1 *T, const void *b, SIZE_T s, LPCWSTR n, REFIID r, void **p) {
   (void)T;(void)b;(void)s;(void)n;(void)r; if (p)*p=NULL; return E_NOTIMPL;
}
static const ID3D12DeviceConfiguration1Vtbl g_dcfg_vtbl = {
   dcfg_QI, dcfg_AddRef, dcfg_Release, dcfg_GetDesc, dcfg_GetExp, dcfg_SerVRS, dcfg_DeserVRS, dcfg_DeserSubobj,
};

static ID3D12DeviceFactory *create_dev_factory(void) {
   struct px_dev_factory *f = calloc(1, sizeof(*f));
   if (!f) return NULL;
   f->fac_iface.lpVtbl = &g_dfac_vtbl; f->cfg_iface.lpVtbl = &g_dcfg_vtbl; f->ref = 1;
   return &f->fac_iface;
}

static HRESULT STDMETHODCALLTYPE sdkcfg_QI(ID3D12SDKConfiguration1 *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12SDKConfiguration) || IsEqualGUID(riid, &IID_ID3D12SDKConfiguration1)) {
      *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE sdkcfg_AddRef(ID3D12SDKConfiguration1 *T) { (void)T; return 2; }
static ULONG STDMETHODCALLTYPE sdkcfg_Release(ID3D12SDKConfiguration1 *T) { (void)T; return 1; }
static HRESULT STDMETHODCALLTYPE sdkcfg_SetSDKVer(ID3D12SDKConfiguration1 *T, UINT v, LPCSTR p) { (void)T;(void)v;(void)p; return S_OK; }
static HRESULT STDMETHODCALLTYPE sdkcfg_CreateDevFactory(ID3D12SDKConfiguration1 *T, UINT v, LPCSTR p, REFIID riid, void **ppv) {
   (void)T;(void)v;(void)p;
   ID3D12DeviceFactory *f = create_dev_factory();
   if (!f) return E_OUTOFMEMORY;
   HRESULT hr = ID3D12DeviceFactory_QueryInterface(f, riid, ppv);
   ID3D12DeviceFactory_Release(f);
   return hr;
}
static void STDMETHODCALLTYPE sdkcfg_FreeUnused(ID3D12SDKConfiguration1 *T) { (void)T; }
static const ID3D12SDKConfiguration1Vtbl g_sdkcfg_vtbl = {
   sdkcfg_QI, sdkcfg_AddRef, sdkcfg_Release, sdkcfg_SetSDKVer, sdkcfg_CreateDevFactory, sdkcfg_FreeUnused,
};
static ID3D12SDKConfiguration1 g_sdkcfg_obj = { &g_sdkcfg_vtbl };

__declspec(dllexport) HRESULT WINAPI D3D12GetInterface(REFCLSID clsid, REFIID riid, void **ppv) {
   if (IsEqualGUID(clsid, &CLSID_D3D12DeviceFactory)) {
      if (!ppv) return S_FALSE;
      ID3D12DeviceFactory *f = create_dev_factory();
      if (!f) return E_OUTOFMEMORY;
      HRESULT hr = ID3D12DeviceFactory_QueryInterface(f, riid, ppv);
      ID3D12DeviceFactory_Release(f);
      return hr;
   }
   if (IsEqualGUID(clsid, &CLSID_D3D12SDKConfiguration)) {
      if (!ppv) return S_FALSE;
      return ID3D12SDKConfiguration1_QueryInterface(&g_sdkcfg_obj, riid, ppv);
   }
   if (ppv) *ppv = NULL;
   return E_NOINTERFACE;
}

__declspec(dllexport) const UINT D3D12SDKVersion = D3D12_SDK_VERSION;

BOOL WINAPI DllMain(HINSTANCE inst, DWORD reason, LPVOID reserved) {
   (void)inst; (void)reserved;
   if (reason == DLL_PROCESS_ATTACH) {
      g_tls_capture_uav_idx = TlsAlloc();
      g_tls_nv_ext_idx = TlsAlloc();
   } else if (reason == DLL_PROCESS_DETACH) {
      if (g_tls_capture_uav_idx != TLS_OUT_OF_INDEXES) {
         TlsFree(g_tls_capture_uav_idx);
         g_tls_capture_uav_idx = TLS_OUT_OF_INDEXES;
      }
      if (g_tls_nv_ext_idx != TLS_OUT_OF_INDEXES) {
         TlsFree(g_tls_nv_ext_idx);
         g_tls_nv_ext_idx = TLS_OUT_OF_INDEXES;
      }
   }
   return TRUE;
}
