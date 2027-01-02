/*
 * d3d12core_unix.c — macOS x86_64 Wine 11 Unix-callout backend for d3d12core.dll.
 *
 * Connects to nv-vm's AF_UNIX socket (/tmp/nvk_vkd.sock), establishes:
 *   1. Direct shared-memory RPC channels (1..15, zero AF_UNIX on hot path!)
 *   2. 64.25 MiB SPSC ring slab (slots 0..6 CMD_RING, slot 8 CTRL_RING)
 *   3. Permanent zero-copy mmap of 2016 MiB 1:1 DART CMA g_ram (for ID3D12Resource::Map)
 *   4. 64 KiB zero-IPC shared fence pool + os_sync_wait_on_address_with_timeout
 *   5. Direct CAMetalLayer presentation via vk_thunk_metal.o (0.15 ms blit)
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <os/lock.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "../vk-arm64-thunk/vk_thunk_proto.h"
#include "../vk-arm64-thunk/vk_thunk_ring.h"
#include "../vk-arm64-thunk/vk_thunk_metal.h"
#include "d3d12_vm_proto.h"

typedef uint32_t NTSTATUS;
typedef NTSTATUS (*unixlib_entry_t)(void *args);
#define STATUS_SUCCESS ((NTSTATUS)0x00000000U)

struct d3d12_unix_state {
   pthread_mutex_t           init_lock;
   bool                      inited;
   int                       sock;
   int                       wake_sock;
   os_unfair_lock            wake_lock;
   pthread_mutex_t           sock_lock;
   uint64_t                  session_id;

   /* Direct-SHM bridge (g_ctrl_shm, 63 MiB) */
   uint8_t                  *direct_ctrl;
   uint64_t                  direct_ctrl_size;
   uint32_t                  direct_num_chans;
   uint32_t                  direct_chan_off;
   uint32_t                  direct_chan_stride;
   uint32_t                  direct_max_pay;

   /* Permanent zero-copy 1:1 DART g_ram mmap (2016 MiB) + retained shm FD for 4K DMA32 stitching */
   uint8_t                  *g_ram_cpu;
   uint64_t                  g_ram_size;
   int                       g_ram_fd;

   /* Shared 64 KiB fence completion pool */
   uint8_t                  *sem_pool_cpu;
   uint64_t                  sem_pool_size;
   uint32_t                  sem_epoch_off;

   /* 16-slot SPSC ring slab (64.25 MiB) */
   uint8_t                  *ring_slab;
   uint64_t                  ring_slab_size;
   int                       sync_mode; /* 0=normal, 1=sync all, 2=single-FIFO slot 15, 4=sync write, 8=sync batch */
   pthread_mutex_t           sync_lock;
   struct {
      struct nvk_vkd_ring_view view;
      os_unfair_lock           lock;
   } rings[NVK_VKD_TOTAL_RING_SLOTS];
};

static struct d3d12_unix_state g_st = {
   .init_lock = PTHREAD_MUTEX_INITIALIZER,
   .sock = -1,
   .wake_sock = -1,
   .g_ram_fd = -1,
   .wake_lock = OS_UNFAIR_LOCK_INIT,
   .sock_lock = PTHREAD_MUTEX_INITIALIZER,
   .sync_lock = PTHREAD_MUTEX_INITIALIZER,
};

static uint64_t now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void wake_guest(void) {
   if (g_st.wake_sock < 0) return;
   struct nvk_vkd_hdr sh = { NVK_VKD_MAGIC, NVK_VKD_OP_WAKE_GUEST, 0, 1 };
   os_unfair_lock_lock(&g_st.wake_lock);
   ssize_t n = send(g_st.wake_sock, &sh, sizeof(sh), MSG_DONTWAIT);
   if (n > 0 && (size_t)n < sizeof(sh)) {
      const uint8_t *p = (const uint8_t *)&sh + n;
      size_t rem = sizeof(sh) - (size_t)n;
      while (rem > 0) {
         ssize_t w = send(g_st.wake_sock, p, rem, 0);
         if (w <= 0) break;
         p += w; rem -= (size_t)w;
      }
   }
   os_unfair_lock_unlock(&g_st.wake_lock);
}

static inline void wake_ring(uint32_t slot) {
   if (!g_st.direct_ctrl || slot >= 16U || !g_st.rings[slot].view.hdr) return;
   if (__builtin_expect(__atomic_load_n(&g_st.rings[slot].view.hdr->cons_waiting, __ATOMIC_SEQ_CST) != 0, 0)) {
      struct nvk_vkd_direct_ctrl_hdr *ctrl = (struct nvk_vkd_direct_ctrl_hdr *)g_st.direct_ctrl;
      uint32_t prev = __atomic_fetch_or(&ctrl->guest_wake_mask, 1U << (16U + slot), __ATOMIC_SEQ_CST);
      if (prev == 0) wake_guest();
   }
}

static int sock_rpc_raw(uint32_t op, const void *req, uint32_t req_len,
                        void **out_resp, uint32_t *out_rlen, int *out_fd) {
   if (out_resp) *out_resp = NULL;
   if (out_rlen) *out_rlen = 0;
   if (out_fd) *out_fd = -1;
   pthread_mutex_lock(&g_st.sock_lock);
   struct nvk_vkd_hdr sh = { NVK_VKD_MAGIC, op, req_len, 0 };
   int rc = nvk_vkd_send_msg(g_st.sock, &sh, req, -1);
   if (rc != 0) { pthread_mutex_unlock(&g_st.sock_lock); return rc; }
   struct nvk_vkd_hdr rh;
   int rfd = -1;
   rc = nvk_vkd_recv_hdr(g_st.sock, &rh, &rfd);
   if (rc != 0) { pthread_mutex_unlock(&g_st.sock_lock); return rc; }
   uint8_t *buf = NULL;
   if (rh.payload_len > 0) {
      buf = malloc(rh.payload_len);
      if (!buf || nvk_vkd_recv_exact(g_st.sock, buf, rh.payload_len, NULL) != 0) {
         free(buf);
         if (rfd >= 0) close(rfd);
         pthread_mutex_unlock(&g_st.sock_lock);
         return -EIO;
      }
   }
   pthread_mutex_unlock(&g_st.sock_lock);
   if (out_resp) *out_resp = buf; else free(buf);
   if (out_rlen) *out_rlen = rh.payload_len;
   if (out_fd) *out_fd = rfd; else if (rfd >= 0) close(rfd);
   return rh.status;
}

static inline bool is_heavy_compile_op(uint32_t op) {
   return op == D3D12_OP_CREATE_PSO_STREAM || op == D3D12_OP_CREATE_GFX_PSO ||
          op == D3D12_OP_CREATE_COMP_PSO || op == D3D12_OP_CREATE_STATE_OBJ ||
          op == D3D12_OP_ADD_TO_STATE_OBJ || op == D3D12_OP_PLIB_LOAD_GFX ||
          op == D3D12_OP_PLIB_LOAD_COMP || op == D3D12_OP_PLIB_LOAD_STREAM;
}

static int direct_rpc_call(uint32_t op, const void *req, uint32_t req_len,
                           uint8_t **out_resp, uint32_t *out_rlen, int64_t *out_hr) {
   struct nvk_vk_call_hdr ch = { .opcode = op, .payload_len = req_len };
   uint32_t total_req = (uint32_t)sizeof(ch) + req_len;
   const bool slow_op = is_heavy_compile_op(op);

   /* Fast path: direct shared-memory channel (zero AF_UNIX!) */
   if (g_st.direct_ctrl && total_req <= g_st.direct_max_pay) {
      struct nvk_vkd_direct_ctrl_hdr *ctrl = (struct nvk_vkd_direct_ctrl_hdr *)g_st.direct_ctrl;
      if (__atomic_load_n(&ctrl->host_stop, __ATOMIC_ACQUIRE) != 0) return -EPIPE;
      /* Reserve top 3 channels (13..15) for fast non-compile RPCs so PSO compilation bursts
       * never starve latency-sensitive CreateDescriptorHeap / Fence / Query / Map calls. */
      const uint32_t fast_bits = ((1U << g_st.direct_num_chans) - 1U) & ~1U; /* channels 1..15 */
      const uint32_t slow_bits = (g_st.direct_num_chans > 6U)
         ? (((1U << (g_st.direct_num_chans - 3U)) - 1U) & ~1U)
         : fast_bits;
      const uint32_t valid_bits = slow_op ? slow_bits : fast_bits;
      uint32_t cid = UINT32_MAX;
      for (int attempt = 0; attempt < 4000; attempt++) {
         uint32_t mask = __atomic_load_n(&ctrl->chan_mask, __ATOMIC_ACQUIRE);
         uint32_t avail = (~mask) & valid_bits;
         if (avail != 0) {
            uint32_t cand = (uint32_t)__builtin_ctz(avail);
            if (__atomic_compare_exchange_n(&ctrl->chan_mask, &mask, mask | (1U << cand),
                                            false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
               cid = cand;
               break;
            }
            continue;
         }
         if (slow_op) {
            if (attempt < 8) { __asm__ __volatile__("pause"); }
            else { usleep(50); }
         } else {
            if (attempt < 64) { __asm__ __volatile__("pause"); }
            else if (attempt < 256) { sched_yield(); }
            else { usleep(25); }
         }
      }
      if (cid != UINT32_MAX) {
         uint8_t *slot = g_st.direct_ctrl + g_st.direct_chan_off + (size_t)cid * g_st.direct_chan_stride;
         struct nvk_vkd_direct_chan_hdr *dch = (struct nvk_vkd_direct_chan_hdr *)slot;
         uint8_t *pay = slot + 4096U;
         memcpy(pay, &ch, sizeof(ch));
         if (req_len > 0 && req) memcpy(pay + sizeof(ch), req, req_len);
         dch->op = NVK_VKD_OP_VK_CALL;
         dch->session_id = g_st.session_id;
         dch->req_len = total_req;
         dch->resp_len = 0;
         dch->status = 0;
         dch->use_big = 0;
         dch->resp_fd_kind = 0;
         __atomic_store_n(&dch->state, 1U /* NV_CHAN_REQ_READY */, __ATOMIC_SEQ_CST);
         if (__atomic_load_n(&dch->guest_sleeping, __ATOMIC_SEQ_CST) != 0) {
            uint32_t prev = __atomic_fetch_or(&ctrl->guest_wake_mask, 1U << cid, __ATOMIC_SEQ_CST);
            if (prev == 0) wake_guest();
         }
         uint32_t spins = 0;
         while (__atomic_load_n(&dch->state, __ATOMIC_ACQUIRE) != 2U /* NV_CHAN_RESP_READY */) {
            if (__atomic_load_n(&ctrl->host_stop, __ATOMIC_ACQUIRE) != 0) {
               __atomic_store_n(&dch->host_sleeping, 0U, __ATOMIC_RELEASE);
               __atomic_store_n(&dch->state, 0U, __ATOMIC_RELEASE);
               __atomic_fetch_and(&ctrl->chan_mask, ~(1U << cid), __ATOMIC_RELEASE);
               return -EPIPE;
            }
            ++spins;
            if (spins < (slow_op ? 64U : 12000U)) {
               __asm__ __volatile__("pause");
            } else {
               __atomic_store_n(&dch->host_sleeping, 1U, __ATOMIC_SEQ_CST);
               if (__atomic_load_n(&dch->state, __ATOMIC_SEQ_CST) == 1U) {
                  os_sync_wait_on_address_with_timeout(
                     (void *)&dch->state, 1U, sizeof(uint32_t),
                     OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                     OS_CLOCK_MACH_ABSOLUTE_TIME, 500000ULL /* 500 us safety cap */);
               }
               __atomic_store_n(&dch->host_sleeping, 0U, __ATOMIC_RELEASE);
            }
         }
         int32_t st = dch->status;
         uint32_t rlen = dch->resp_len;
         uint8_t *src = dch->use_big ? (g_st.direct_ctrl + 0x02010000U) : pay;
         struct nvk_vk_resp_hdr vrh = { 0, 0, 0 };
         uint8_t *body = NULL;
         uint32_t blen = 0;
         if (st == 0 && rlen >= sizeof(vrh)) {
            memcpy(&vrh, src, sizeof(vrh));
            blen = rlen - (uint32_t)sizeof(vrh);
            if (blen > 0) {
               body = malloc(blen);
               if (body) memcpy(body, src + sizeof(vrh), blen);
               else { st = -ENOMEM; blen = 0; }
            }
         }
         __atomic_store_n(&dch->state, 0U, __ATOMIC_RELEASE);
         __atomic_fetch_and(&ctrl->chan_mask, ~(1U << cid), __ATOMIC_RELEASE);
         if (out_hr) *out_hr = vrh.ret_val;
         if (out_resp) *out_resp = body; else free(body);
         if (out_rlen) *out_rlen = blen;
         return st;
      }
   }

   /* Fallback: AF_UNIX socket */
   uint8_t *sbuf = malloc(total_req);
   if (!sbuf) return -ENOMEM;
   memcpy(sbuf, &ch, sizeof(ch));
   if (req_len > 0 && req) memcpy(sbuf + sizeof(ch), req, req_len);
   void *raw_resp = NULL;
   uint32_t raw_rlen = 0;
   int rc = sock_rpc_raw(NVK_VKD_OP_VK_CALL, sbuf, total_req, &raw_resp, &raw_rlen, NULL);
   free(sbuf);
   if (rc != 0 || raw_rlen < sizeof(struct nvk_vk_resp_hdr)) {
      free(raw_resp);
      return rc ? rc : -EPROTO;
   }
   struct nvk_vk_resp_hdr vrh;
   memcpy(&vrh, raw_resp, sizeof(vrh));
   uint32_t blen = raw_rlen - (uint32_t)sizeof(vrh);
   uint8_t *body = NULL;
   if (blen > 0) {
      body = malloc(blen);
      if (body) memcpy(body, (uint8_t *)raw_resp + sizeof(vrh), blen);
   }
   free(raw_resp);
   if (out_hr) *out_hr = vrh.ret_val;
   if (out_resp) *out_resp = body; else free(body);
   if (out_rlen) *out_rlen = blen;
   return 0;
}

static int ensure_connected(void) {
   pthread_mutex_lock(&g_st.init_lock);
   if (g_st.inited) { pthread_mutex_unlock(&g_st.init_lock); return 0; }

   const char *sp = getenv("NVK_VKD_SOCK");
   if (!sp || !sp[0]) sp = NVK_VKD_DEFAULT_SOCK;
   int fd = socket(AF_UNIX, SOCK_STREAM, 0);
   if (fd < 0) { pthread_mutex_unlock(&g_st.init_lock); return -errno; }
   fcntl(fd, F_SETFD, FD_CLOEXEC);
   nvk_vkd_tune_sock(fd);
   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   addr.sun_family = AF_UNIX;
   strlcpy(addr.sun_path, sp, sizeof(addr.sun_path));
   if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
      int err = -errno; close(fd);
      pthread_mutex_unlock(&g_st.init_lock);
      return err;
   }
   g_st.sock = fd;

   /* 1. Hello -> session_id */
   struct nvk_vkd_hello_req hreq = { .version = NVK_VKD_PROTO_VER };
   void *hresp = NULL; uint32_t hlen = 0;
   if (sock_rpc_raw(NVK_VKD_OP_HELLO, &hreq, sizeof(hreq), &hresp, &hlen, NULL) == 0 &&
       hlen >= sizeof(struct nvk_vkd_hello_resp)) {
      g_st.session_id = ((struct nvk_vkd_hello_resp *)hresp)->session_id;
   }
   free(hresp);

   /* 2. Setup Direct-SHM bridge (g_ctrl_shm) + wake_sock */
   void *dresp_buf = NULL; uint32_t dlen = 0; int dfd = -1;
   if (sock_rpc_raw(NVK_VKD_OP_SETUP_DIRECT_BRIDGE, NULL, 0, &dresp_buf, &dlen, &dfd) == 0 &&
       dfd >= 0 && dlen == sizeof(struct nvk_vkd_direct_bridge_resp)) {
      struct nvk_vkd_direct_bridge_resp dr;
      memcpy(&dr, dresp_buf, sizeof(dr));
      void *mp = mmap(NULL, (size_t)dr.ctrl_size, PROT_READ | PROT_WRITE, MAP_SHARED, dfd, 0);
      close(dfd);
      if (mp != MAP_FAILED) {
         g_st.direct_ctrl = (uint8_t *)mp;
         g_st.direct_ctrl_size = dr.ctrl_size;
         g_st.direct_num_chans = dr.num_chans;
         g_st.direct_chan_off = dr.chan_off;
         g_st.direct_chan_stride = dr.chan_stride;
         g_st.direct_max_pay = dr.max_pay;
         int ws = socket(AF_UNIX, SOCK_STREAM, 0);
         if (ws >= 0) {
            fcntl(ws, F_SETFD, FD_CLOEXEC);
            nvk_vkd_tune_sock(ws);
            if (connect(ws, (struct sockaddr *)&addr, sizeof(addr)) == 0) g_st.wake_sock = ws;
            else close(ws);
         }
      }
   } else if (dfd >= 0) close(dfd);
   free(dresp_buf);

   /* 3. Permanent zero-copy mmap of 1:1 DART CMA g_ram (NV_BRIDGE_FD_RAM) */
   struct nvk_thunk_mem_bridge_req mr = {
      .device = D3D12_RAM_FD_SENTINEL_DEV,
      .memory = D3D12_RAM_FD_SENTINEL_MEM,
      .want_fd = 1,
      ._pad = 0,
   };
   void *mresp = NULL; uint32_t mlen = 0; int ram_fd = -1;
   if (sock_rpc_raw(NVK_VKD_OP_BRIDGE_QUERY_MEM, &mr, sizeof(mr), &mresp, &mlen, &ram_fd) == 0 &&
       ram_fd >= 0 && mlen == sizeof(struct nvk_thunk_mem_bridge_info)) {
      struct nvk_thunk_mem_bridge_info bi;
      memcpy(&bi, mresp, sizeof(bi));
      void *rp = mmap(NULL, (size_t)bi.slab_size, PROT_READ | PROT_WRITE, MAP_SHARED, ram_fd, 0);
      if (rp != MAP_FAILED) {
         fcntl(ram_fd, F_SETFD, FD_CLOEXEC);
         g_st.g_ram_fd = ram_fd;
         g_st.g_ram_cpu = (uint8_t *)rp;
         g_st.g_ram_size = bi.slab_size;
      } else {
         close(ram_fd);
      }
   } else if (ram_fd >= 0) close(ram_fd);
   free(mresp);

   /* 4. Setup 16-slot SPSC ring slab */
   struct nvk_vkd_ring_setup_req sr = { .device = D3D12_RAM_FD_SENTINEL_DEV };
   void *sresp = NULL; uint32_t slen = 0; int rfd = -1;
   if (sock_rpc_raw(NVK_VKD_OP_SETUP_DEV_RING, &sr, sizeof(sr), &sresp, &slen, &rfd) == 0 &&
       rfd >= 0 && slen == sizeof(struct nvk_vkd_ring_setup_resp)) {
      struct nvk_vkd_ring_setup_resp rsr;
      memcpy(&rsr, sresp, sizeof(rsr));
      void *rp = mmap(NULL, (size_t)rsr.total_size, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
      close(rfd);
      if (rp != MAP_FAILED) {
         g_st.ring_slab = (uint8_t *)rp;
         g_st.ring_slab_size = rsr.total_size;
         for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
            g_st.rings[i].view = nvk_vkd_ring_slot_view(g_st.ring_slab, i);
            g_st.rings[i].lock = OS_UNFAIR_LOCK_INIT;
         }
      }
   } else if (rfd >= 0) close(rfd);
   free(sresp);

   /* 5. Zero-IPC shared fence pool lives directly inside g_ctrl_shm at 0x03810000 */
   if (g_st.direct_ctrl && g_st.direct_ctrl_size >= 0x03821000ULL) {
      g_st.sem_pool_cpu = g_st.direct_ctrl + 0x03810000U;
      g_st.sem_pool_size = 4096U * 16U + 4096U;
      g_st.sem_epoch_off = 4096U * 16U;
   }
   if (g_st.direct_ctrl) {
      const char *pe = getenv("NV_D3D12_PROF");
      if (pe && pe[0] == '1') {
         struct nvk_vkd_direct_ctrl_hdr *ctrl = (struct nvk_vkd_direct_ctrl_hdr *)g_st.direct_ctrl;
         __atomic_fetch_or(&ctrl->prof_flags, 1U, __ATOMIC_RELEASE);
      }
   }

   const char *sa = getenv("NV_D3D12_SYNC_ALL");
   g_st.sync_mode = sa ? atoi(sa) : 2; /* 2=batched single-FIFO (default), 3=hybrid multi-ring recording */
   fprintf(stderr, "[d3d12-vm-unix] Connected to nv-vm: direct=%s g_ram=%llu MiB ring=%s sem_pool=%s sync_mode=%d\n",
           g_st.direct_ctrl ? "YES" : "NO",
           (unsigned long long)(g_st.g_ram_size >> 20),
           g_st.ring_slab ? "YES" : "NO",
           g_st.sem_pool_cpu ? "YES" : "NO",
           g_st.sync_mode);
   g_st.inited = true;
   pthread_mutex_unlock(&g_st.init_lock);
   return 0;
}

/* ============================================================================
 * Wine Unix-callout entrypoints
 * ============================================================================ */
static uint64_t g_prof_drain_calls = 0;
static uint64_t g_prof_drain_empty = 0;
static uint64_t g_prof_drain_spin_ok = 0;
static uint64_t g_prof_drain_slept = 0;
static uint64_t g_prof_drain_ns = 0;
static uint64_t g_prof_rpc_calls = 0;
static uint64_t g_prof_rpc_ns = 0;
static uint64_t g_prof_w_calls = 0;
static uint64_t g_prof_w_ns = 0;
static uint64_t g_prof_b_calls = 0;
static uint64_t g_prof_b_ns = 0;
static uint64_t g_prof_wf_calls = 0;
static uint64_t g_prof_wf_ns = 0;
static uint64_t g_prof_pres_calls = 0;
static uint64_t g_prof_fg_sim = 0;
static uint64_t g_prof_fg_ps = 0;
static uint64_t g_prof_fg_oob = 0;
static uint64_t g_prof_fg_sl = 0;
static uint32_t g_prof_fg_min_us = 0;
static uint32_t g_prof_fg_mode = 0;
static uint64_t g_prof_last_log_ns = 0;

static int g_host_prof_en = -1;

static void maybe_log_host_prof(uint64_t now) {
   if (__builtin_expect(g_host_prof_en < 0, 0)) {
      const char *e = getenv("NV_D3D12_PROF");
      g_host_prof_en = (e && e[0] == '1') ? 1 : 0;
   }
   if (__builtin_expect(!g_host_prof_en, 1)) return;
   uint64_t last = __atomic_load_n(&g_prof_last_log_ns, __ATOMIC_RELAXED);
   if (last == 0) {
      __atomic_compare_exchange_n(&g_prof_last_log_ns, &last, now, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
      return;
   }
   if (now - last < 5000000000ULL) return;
   if (!__atomic_compare_exchange_n(&g_prof_last_log_ns, &last, now, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
      return;
   static uint64_t p_dc, p_de, p_ds, p_dsl, p_dn, p_rc, p_rn, p_wc, p_wn, p_bc, p_bn, p_fc, p_fn;
   static uint64_t p_pc, p_sim, p_ps, p_oob, p_sl;
   uint64_t dc = __atomic_load_n(&g_prof_drain_calls, __ATOMIC_RELAXED);
   uint64_t de = __atomic_load_n(&g_prof_drain_empty, __ATOMIC_RELAXED);
   uint64_t ds = __atomic_load_n(&g_prof_drain_spin_ok, __ATOMIC_RELAXED);
   uint64_t dsl = __atomic_load_n(&g_prof_drain_slept, __ATOMIC_RELAXED);
   uint64_t dn = __atomic_load_n(&g_prof_drain_ns, __ATOMIC_RELAXED);
   uint64_t rc = __atomic_load_n(&g_prof_rpc_calls, __ATOMIC_RELAXED);
   uint64_t rn = __atomic_load_n(&g_prof_rpc_ns, __ATOMIC_RELAXED);
   uint64_t wc = __atomic_load_n(&g_prof_w_calls, __ATOMIC_RELAXED);
   uint64_t wn = __atomic_load_n(&g_prof_w_ns, __ATOMIC_RELAXED);
   uint64_t bc = __atomic_load_n(&g_prof_b_calls, __ATOMIC_RELAXED);
   uint64_t bn = __atomic_load_n(&g_prof_b_ns, __ATOMIC_RELAXED);
   uint64_t fc = __atomic_load_n(&g_prof_wf_calls, __ATOMIC_RELAXED);
   uint64_t fn = __atomic_load_n(&g_prof_wf_ns, __ATOMIC_RELAXED);
   uint64_t pc = __atomic_load_n(&g_prof_pres_calls, __ATOMIC_RELAXED);
   uint64_t sim = __atomic_load_n(&g_prof_fg_sim, __ATOMIC_RELAXED);
   uint64_t ps = __atomic_load_n(&g_prof_fg_ps, __ATOMIC_RELAXED);
   uint64_t oob = __atomic_load_n(&g_prof_fg_oob, __ATOMIC_RELAXED);
   uint64_t sl = __atomic_load_n(&g_prof_fg_sl, __ATOMIC_RELAXED);
   uint64_t ddc = dc - p_dc; p_dc = dc;
   uint64_t dde = de - p_de; p_de = de;
   uint64_t dds = ds - p_ds; p_ds = ds;
   uint64_t ddsl = dsl - p_dsl; p_dsl = dsl;
   uint64_t ddn = dn - p_dn; p_dn = dn;
   uint64_t drc = rc - p_rc; p_rc = rc;
   uint64_t drn = rn - p_rn; p_rn = rn;
   uint64_t dwc = wc - p_wc; p_wc = wc;
   uint64_t dwn = wn - p_wn; p_wn = wn;
   uint64_t dbc = bc - p_bc; p_bc = bc;
   uint64_t dbn = bn - p_bn; p_bn = bn;
   uint64_t dfc = fc - p_fc; p_fc = fc;
   uint64_t dfn = fn - p_fn; p_fn = fn;
   uint64_t dpc = pc - p_pc; p_pc = pc;
   uint64_t dsim = sim - p_sim; p_sim = sim;
   uint64_t dps = ps - p_ps; p_ps = ps;
   uint64_t doob = oob - p_oob; p_oob = oob;
   uint64_t dslp = sl - p_sl; p_sl = sl;
   fprintf(stderr,
           "[d3d12-host-prof] sync=%d drain=%llu/s(empty=%llu spin=%llu slept=%llu tot=%.1fms/s) rpc=%llu/s(tot=%.1fms/s avg=%.1fus) rwrite=%llu/s(%.1fms/s) rbatch=%llu/s(%.1fms/s) wfence=%llu/s(%.1fms/s)\n",
           g_st.sync_mode,
           (unsigned long long)(ddc / 5), (unsigned long long)(dde / 5),
           (unsigned long long)(dds / 5), (unsigned long long)(ddsl / 5),
           (double)ddn / 5e6,
           (unsigned long long)(drc / 5), (double)drn / 5e6,
           drc ? ((double)drn / (double)drc / 1000.0) : 0.0,
           (unsigned long long)(dwc / 5), (double)dwn / 5e6,
           (unsigned long long)(dbc / 5), (double)dbn / 5e6,
           (unsigned long long)(dfc / 5), (double)dfn / 5e6);
   if (dpc > 0) {
      fprintf(stderr,
              "[d3d12-fg-diag] pres=%.1f/s sim_start=%.1f/s pres_start=%.1f/s oob_pres=%.1f/s ll_sleep=%.1fms/s min_us=%u mode=%u\n",
              (double)dpc / 5.0, (double)dsim / 5.0, (double)dps / 5.0, (double)doob / 5.0,
              (double)dslp / 5000.0,
              __atomic_load_n(&g_prof_fg_min_us, __ATOMIC_RELAXED),
              __atomic_load_n(&g_prof_fg_mode, __ATOMIC_RELAXED));
   }
   fflush(stderr);
}

/* VM-tuned ring drain wait:
 * - 12,000 pause spins (~35-50 us) catches nearly all drains with ZERO kernel/VM-exit overhead.
 * - Atomic refcount on prod_waiting (fetch_add / fetch_sub) prevents multi-thread lost wakeups.
 * - 100 us timeout safety net instead of 1.0 ms! */
static bool d3d12_ring_wait_pos(struct nvk_vkd_ring_view v, uint32_t target_wp, bool *out_slept) {
   if (out_slept) *out_slept = false;
   if (!v.hdr) return false;
   if ((int32_t)(__atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE) - target_wp) >= 0)
      return true;
   uint32_t spins = 0;
   for (;;) {
      uint32_t rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE);
      if ((int32_t)(rp - target_wp) >= 0) return true;
      if (__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE)) return false;
      if (spins < 12000U) {
         nvk_vkd_cpu_pause();
         spins++;
      } else {
         if (out_slept) *out_slept = true;
         __atomic_fetch_add(&v.hdr->prod_waiting, 1U, __ATOMIC_SEQ_CST);
         rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_SEQ_CST);
         if ((int32_t)(rp - target_wp) < 0 &&
             !__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE)) {
            os_sync_wait_on_address_with_timeout(
               &v.hdr->read_pos, rp, sizeof(uint32_t),
               OS_SYNC_WAIT_ON_ADDRESS_SHARED,
               OS_CLOCK_MACH_ABSOLUTE_TIME, 100000ULL);
         }
         __atomic_fetch_sub(&v.hdr->prod_waiting, 1U, __ATOMIC_RELEASE);
      }
   }
}

static NTSTATUS uop_init(void *raw) {
   struct d3d12_uop_init_args *a = (struct d3d12_uop_init_args *)raw;
   int rc = ensure_connected();
   if (rc == 0 && a->app_exe_ptr && a->app_exe_len > 0 && a->app_exe_len < 1024U) {
      const char *exe = (const char *)(uintptr_t)a->app_exe_ptr;
      void *resp = NULL; uint32_t rlen = 0;
      (void)sock_rpc_raw(NVK_VKD_OP_SET_APP_CACHE, exe, a->app_exe_len + 1U, &resp, &rlen, NULL);
      free(resp);
   }
   a->status = rc;
   a->g_ram_base = (uint64_t)(uintptr_t)g_st.g_ram_cpu;
   a->g_ram_size = g_st.g_ram_size;
   a->sem_pool_base = (uint64_t)(uintptr_t)g_st.sem_pool_cpu;
   a->sem_pool_size = g_st.sem_pool_size;
   a->sem_epoch_off = g_st.sem_epoch_off;
   a->sync_mode = g_st.sync_mode;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_rpc(void *raw) {
   struct d3d12_uop_rpc_args *a = (struct d3d12_uop_rpc_args *)raw;
   a->resp_ptr = 0;
   a->resp_len = 0;
   a->hr = 0;
   int rc = ensure_connected();
   if (rc != 0) { a->status = rc; return STATUS_SUCCESS; }
   uint8_t *rp = NULL;
   uint32_t rl = 0;
   int64_t hr = 0;
   uint64_t t0 = now_ns();
   rc = direct_rpc_call(a->op, (const void *)(uintptr_t)a->req_ptr, a->req_len, &rp, &rl, &hr);
   uint64_t t1 = now_ns();
   __atomic_fetch_add(&g_prof_rpc_calls, 1, __ATOMIC_RELAXED);
   __atomic_fetch_add(&g_prof_rpc_ns, t1 - t0, __ATOMIC_RELAXED);
   maybe_log_host_prof(t1);
   a->status = rc;
   a->hr = hr;
   if (rc == 0 && rp && rl > 0) {
      if (a->inline_resp_ptr && rl <= a->inline_resp_cap) {
         memcpy((void *)(uintptr_t)a->inline_resp_ptr, rp, rl);
         free(rp);
         a->resp_ptr = a->inline_resp_ptr;
         a->resp_len = rl;
      } else {
         a->resp_ptr = (uint64_t)(uintptr_t)rp;
         a->resp_len = rl;
      }
   } else {
      free(rp);
   }
   return STATUS_SUCCESS;
}

static inline void emit_ring_barrier_locked(uint32_t dst_slot, uint32_t wait_mask) {
   if ((g_st.sync_mode != 0 && g_st.sync_mode != 3) || !wait_mask || !g_st.ring_slab) return;
   wait_mask &= ((1U << NVK_VKD_TOTAL_RING_SLOTS) - 1U) & ~(1U << dst_slot);
   if (!wait_mask) return;
   struct d3d12_w_ring_barrier bar;
   memset(&bar, 0, sizeof(bar));
   uint32_t active = 0;
   for (uint32_t s = 0; s < NVK_VKD_TOTAL_RING_SLOTS; s++) {
      if (!(wait_mask & (1U << s)) || !g_st.rings[s].view.hdr) continue;
      uint32_t wp = __atomic_load_n(&g_st.rings[s].view.hdr->write_pos, __ATOMIC_ACQUIRE);
      uint32_t rp = __atomic_load_n(&g_st.rings[s].view.hdr->read_pos, __ATOMIC_ACQUIRE);
      if ((int32_t)(rp - wp) >= 0) continue; /* already caught up! */
      bar.target_wp[s] = wp;
      active |= (1U << s);
   }
   if (!active) return;
   bar.mask = active;
   if (!nvk_vkd_ring_write(g_st.rings[dst_slot].view, D3D12_OP_RING_BARRIER, &bar, sizeof(bar))) {
      for (uint32_t s = 0; s < NVK_VKD_TOTAL_RING_SLOTS; s++) {
         if (active & (1U << s)) {
            wake_ring(s);
            d3d12_ring_wait_pos(g_st.rings[s].view, bar.target_wp[s], NULL);
         }
      }
   }
}

static NTSTATUS uop_ring_write(void *raw) {
   struct d3d12_uop_ring_write_args *a = (struct d3d12_uop_ring_write_args *)raw;
   if (g_st.sync_mode == 1 || g_st.sync_mode == 4) {
      pthread_mutex_lock(&g_st.sync_lock);
      a->status = direct_rpc_call(a->op, (const void *)(uintptr_t)a->data_ptr, a->data_len, NULL, NULL, NULL);
      pthread_mutex_unlock(&g_st.sync_lock);
      return STATUS_SUCCESS;
   }
   uint32_t slot = (g_st.sync_mode == 2) ? (NVK_VKD_TOTAL_RING_SLOTS - 1U) : a->slot;
   if (!g_st.ring_slab || slot >= NVK_VKD_TOTAL_RING_SLOTS) {
      a->status = direct_rpc_call(a->op, (const void *)(uintptr_t)a->data_ptr, a->data_len, NULL, NULL, NULL);
      return STATUS_SUCCESS;
   }
   os_unfair_lock_lock(&g_st.rings[slot].lock);
   if (a->wait_mask) emit_ring_barrier_locked(slot, a->wait_mask);
   bool ok = nvk_vkd_ring_write(g_st.rings[slot].view, a->op,
                                (const void *)(uintptr_t)a->data_ptr, a->data_len);
   if (!ok) {
      /* Keep ring lock held across drain + RPC fallback so concurrent producers
       * cannot overtake this record and violate FIFO ordering! */
      uint32_t wp = __atomic_load_n(&g_st.rings[slot].view.hdr->write_pos, __ATOMIC_ACQUIRE);
      wake_ring(slot);
      d3d12_ring_wait_pos(g_st.rings[slot].view, wp, NULL);
      a->status = direct_rpc_call(a->op, (const void *)(uintptr_t)a->data_ptr, a->data_len, NULL, NULL, NULL);
      os_unfair_lock_unlock(&g_st.rings[slot].lock);
      __atomic_fetch_add(&g_prof_w_calls, 1, __ATOMIC_RELAXED);
      return STATUS_SUCCESS;
   }
   os_unfair_lock_unlock(&g_st.rings[slot].lock);
   wake_ring(slot);
   __atomic_fetch_add(&g_prof_w_calls, 1, __ATOMIC_RELAXED);
   a->status = 0;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_ring_batch(void *raw) {
   struct d3d12_uop_ring_batch_args *a = (struct d3d12_uop_ring_batch_args *)raw;
   if (g_st.sync_mode == 1 || g_st.sync_mode == 8 || !g_st.ring_slab) {
      if (a->batch_len == 0) { a->status = 0; return STATUS_SUCCESS; }
      const uint8_t *buf = (const uint8_t *)(uintptr_t)a->batch_ptr;
      pthread_mutex_lock(&g_st.sync_lock);
      uint32_t off = 0;
      while (off + sizeof(struct nvk_vkd_ring_rec) <= a->batch_len) {
         const struct nvk_vkd_ring_rec *rec = (const struct nvk_vkd_ring_rec *)(buf + off);
         if (rec->rec_size < sizeof(*rec) || off + rec->rec_size > a->batch_len) break;
         direct_rpc_call(rec->opcode, rec + 1, rec->payload_len, NULL, NULL, NULL);
         off += rec->rec_size;
      }
      pthread_mutex_unlock(&g_st.sync_lock);
      a->status = 0;
      return STATUS_SUCCESS;
   }
   uint32_t slot = (g_st.sync_mode == 2) ? (NVK_VKD_TOTAL_RING_SLOTS - 1U) : a->slot;
   if (!g_st.ring_slab || slot >= NVK_VKD_TOTAL_RING_SLOTS || a->batch_len == 0) {
      a->status = -EINVAL;
      return STATUS_SUCCESS;
   }
   const uint8_t *buf = (const uint8_t *)(uintptr_t)a->batch_ptr;
   uint64_t bt0 = now_ns();
   os_unfair_lock_lock(&g_st.rings[slot].lock);
   if (a->wait_mask) emit_ring_barrier_locked(slot, a->wait_mask);
   bool ok = nvk_vkd_ring_write_batch(g_st.rings[slot].view, buf, a->batch_len, a->last_rec_off);
   if (!ok) {
      /* Keep ring lock held across per-record drain + RPC fallback to preserve strict FIFO! */
      uint32_t off = 0;
      while (off + sizeof(struct nvk_vkd_ring_rec) <= a->batch_len) {
         const struct nvk_vkd_ring_rec *rec = (const struct nvk_vkd_ring_rec *)(buf + off);
         if (rec->rec_size < sizeof(*rec) || off + rec->rec_size > a->batch_len) break;
         if (!nvk_vkd_ring_write(g_st.rings[slot].view, rec->opcode, rec + 1, rec->payload_len)) {
            uint32_t wp = __atomic_load_n(&g_st.rings[slot].view.hdr->write_pos, __ATOMIC_ACQUIRE);
            wake_ring(slot);
            d3d12_ring_wait_pos(g_st.rings[slot].view, wp, NULL);
            direct_rpc_call(rec->opcode, rec + 1, rec->payload_len, NULL, NULL, NULL);
         } else {
            wake_ring(slot);
         }
         off += rec->rec_size;
      }
      os_unfair_lock_unlock(&g_st.rings[slot].lock);
   } else {
      os_unfair_lock_unlock(&g_st.rings[slot].lock);
      wake_ring(slot);
   }
   __atomic_fetch_add(&g_prof_b_calls, 1, __ATOMIC_RELAXED);
   __atomic_fetch_add(&g_prof_b_ns, now_ns() - bt0, __ATOMIC_RELAXED);
   a->status = 0;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_ring_drain(void *raw) {
   struct d3d12_uop_ring_drain_args *a = (struct d3d12_uop_ring_drain_args *)raw;
   if (!g_st.ring_slab || g_st.sync_mode == 1) { a->status = 0; return STATUS_SUCCESS; }
   /* NOTE: In sync_mode==2, NEVER skip draining slot 15 here! Synchronous RPCs
    * (EXT_CREATE_UAV_CAP, EXT_GET_CUDA_*, res_Map, queue_UpdateTileMappings, etc.)
    * execute on direct-SHM RPC channels concurrently with slot 15 and rely on
    * vm_ring_drain(1U << D3D12_CTRL_RING_SLOT) to wait until prior async placed
    * resource creations and descriptor writes on slot 15 have completed! */
   uint32_t mask = (g_st.sync_mode == 2)
      ? (1U << (NVK_VKD_TOTAL_RING_SLOTS - 1U))
      : (g_st.sync_mode == 3)
         ? ((a->slot_mask | (1U << (NVK_VKD_TOTAL_RING_SLOTS - 1U))) & ((1U << NVK_VKD_TOTAL_RING_SLOTS) - 1U))
         : (a->slot_mask & ((1U << NVK_VKD_TOTAL_RING_SLOTS) - 1U));
   uint32_t wps[NVK_VKD_TOTAL_RING_SLOTS];
   uint32_t dirty = 0;
   while (mask) {
      uint32_t s = (uint32_t)__builtin_ctz(mask);
      mask &= ~(1U << s);
      if (!g_st.rings[s].view.hdr) continue;
      os_unfair_lock_lock(&g_st.rings[s].lock);
      uint32_t wp = __atomic_load_n(&g_st.rings[s].view.hdr->write_pos, __ATOMIC_ACQUIRE);
      os_unfair_lock_unlock(&g_st.rings[s].lock);
      wps[s] = wp;
      if ((int32_t)(__atomic_load_n(&g_st.rings[s].view.hdr->read_pos, __ATOMIC_ACQUIRE) - wp) < 0) {
         dirty |= (1U << s);
         wake_ring(s);
      }
   }
   __atomic_fetch_add(&g_prof_drain_calls, 1, __ATOMIC_RELAXED);
   if (dirty == 0) {
      __atomic_fetch_add(&g_prof_drain_empty, 1, __ATOMIC_RELAXED);
      a->status = 0;
      return STATUS_SUCCESS;
   }
   uint64_t t0 = now_ns();
   bool any_slept = false;
   while (dirty) {
      uint32_t s = (uint32_t)__builtin_ctz(dirty);
      dirty &= ~(1U << s);
      bool slept = false;
      d3d12_ring_wait_pos(g_st.rings[s].view, wps[s], &slept);
      if (slept) any_slept = true;
   }
   uint64_t t1 = now_ns();
   __atomic_fetch_add(&g_prof_drain_ns, t1 - t0, __ATOMIC_RELAXED);
   if (any_slept) __atomic_fetch_add(&g_prof_drain_slept, 1, __ATOMIC_RELAXED);
   else __atomic_fetch_add(&g_prof_drain_spin_ok, 1, __ATOMIC_RELAXED);
   maybe_log_host_prof(t1);
   a->status = 0;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_wait_fence(void *raw) {
   struct d3d12_uop_wait_fence_args *a = (struct d3d12_uop_wait_fence_args *)raw;
   uint32_t *ep_ptr = (g_st.sem_pool_cpu && g_st.sem_epoch_off && g_st.sem_epoch_off + 4U <= g_st.sem_pool_size)
      ? (uint32_t *)(g_st.sem_pool_cpu + g_st.sem_epoch_off) : NULL;
   if (a->sem_id == UINT32_MAX) {
      /* Wait for ANY fence completion (used by fence_dispatcher_thread & SetEventOnMultiple) */
      if (ep_ptr) {
         uint32_t ep = (a->target_val != 0 && a->target_val != UINT64_MAX)
            ? (uint32_t)a->target_val
            : __atomic_load_n(ep_ptr, __ATOMIC_ACQUIRE);
         uint64_t wns = (a->timeout_ms == UINT32_MAX) ? 2000000ULL : ((uint64_t)a->timeout_ms * 1000000ULL);
         if (wns > 2000000ULL) wns = 2000000ULL;
         os_sync_wait_on_address_with_timeout(ep_ptr, ep, 4,
            OS_SYNC_WAIT_ON_ADDRESS_SHARED, OS_CLOCK_MACH_ABSOLUTE_TIME, wns);
      } else {
         usleep(50);
      }
      a->status = 0;
      return STATUS_SUCCESS;
   }
   if (!g_st.sem_pool_cpu || (size_t)a->sem_id * 16U + 8U > g_st.sem_pool_size) {
      a->status = -EINVAL;
      return STATUS_SUCCESS;
   }
   uint64_t *val_ptr = (uint64_t *)(g_st.sem_pool_cpu + (size_t)a->sem_id * 16U);
   uint64_t start = now_ns();
   uint64_t dl = (a->timeout_ms == UINT32_MAX) ? UINT64_MAX : (start + (uint64_t)a->timeout_ms * 1000000ULL);
   bool warned = false;
   for (;;) {
      uint32_t ep = ep_ptr ? __atomic_load_n(ep_ptr, __ATOMIC_ACQUIRE) : 0U;
      uint64_t cur = __atomic_load_n(val_ptr, __ATOMIC_ACQUIRE);
      if (cur >= a->target_val) {
         __atomic_fetch_add(&g_prof_wf_calls, 1, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_prof_wf_ns, now_ns() - start, __ATOMIC_RELAXED);
         a->status = 0;
         return STATUS_SUCCESS;
      }
      uint64_t now = now_ns();
      if (now >= dl) { a->status = 1; return STATUS_SUCCESS; }
      if (!warned && (now - start) >= 5000000000ULL) {
         warned = true;
         fprintf(stderr, "[d3d12-vm-unix] WARN: fence wait >5s sem_id=%u cur=%llu target=%llu\n",
                 a->sem_id, (unsigned long long)cur, (unsigned long long)a->target_val);
         fflush(stderr);
      }
      uint64_t rem = dl - now;
      if (ep_ptr) {
         uint64_t wns = rem < 2000000ULL ? rem : 2000000ULL;
         os_sync_wait_on_address_with_timeout(ep_ptr, ep, 4,
            OS_SYNC_WAIT_ON_ADDRESS_SHARED, OS_CLOCK_MACH_ABSOLUTE_TIME, wns);
      } else {
         usleep(50);
      }
   }
}

static uint32_t dxgi_to_mtl_vkfmt(uint32_t dxgi_fmt, uint32_t is_srgb) {
   switch (dxgi_fmt) {
   case 10: return VK_FORMAT_R16G16B16A16_SFLOAT;       /* DXGI_FORMAT_R16G16B16A16_FLOAT */
   case 24: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;  /* DXGI_FORMAT_R10G10B10A2_UNORM */
   case 91: return VK_FORMAT_B8G8R8A8_SRGB;             /* DXGI_FORMAT_B8G8R8A8_UNORM_SRGB */
   case 87: return VK_FORMAT_B8G8R8A8_UNORM;            /* DXGI_FORMAT_B8G8R8A8_UNORM */
   default: return is_srgb ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_B8G8R8A8_UNORM;
   }
}

static NTSTATUS uop_metal_create(void *raw) {
   struct d3d12_uop_metal_create_args *a = (struct d3d12_uop_metal_create_args *)raw;
   const void *layer = (const void *)(uintptr_t)a->ca_metal_layer;
   if (!layer) { a->out_mtl_ctx = 0; a->status = -EINVAL; return STATUS_SUCCESS; }
   uint32_t fmt = dxgi_to_mtl_vkfmt(a->is_bgra, a->is_srgb);
   VkResult vr = nvk_thunk_metal_layer_configure(layer, a->width, a->height, 3,
                                                 fmt,
                                                 VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, true, true);
   struct nvk_thunk_metal_ctx *ctx = nvk_thunk_metal_ctx_create(layer);
   if (ctx) {
      volatile void *hud_shm = (g_st.direct_ctrl && g_st.direct_ctrl_size >= 0x2000ULL)
         ? (volatile void *)(g_st.direct_ctrl + 0x1000U) : NULL;
      nvk_thunk_metal_set_hud_source(ctx, hud_shm, "D3D12");
   }
   fprintf(stderr, "[d3d12-vm-unix] metal_create %ux%u dxgi_fmt=%u vkfmt=%u cfg=%d layer=%p -> ctx=%p\n",
           a->width, a->height, a->is_bgra, fmt, (int)vr, layer, (void *)ctx);
   fflush(stderr);
   a->out_mtl_ctx = (uint64_t)(uintptr_t)ctx;
   a->status = ctx ? 0 : -EIO;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_metal_resize(void *raw) {
   struct d3d12_uop_metal_create_args *a = (struct d3d12_uop_metal_create_args *)raw;
   const void *layer = (const void *)(uintptr_t)a->ca_metal_layer;
   if (layer) {
      uint32_t fmt = dxgi_to_mtl_vkfmt(a->is_bgra, a->is_srgb);
      nvk_thunk_metal_layer_configure(layer, a->width, a->height, 3,
                                      fmt,
                                      VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, true, true);
   }
   a->status = 0;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_metal_present(void *raw) {
   static uint64_t s_prev_oob = 0;
   static uint32_t s_oob_hold = 0;
   struct d3d12_uop_metal_present_args *a = (struct d3d12_uop_metal_present_args *)raw;
   struct nvk_thunk_metal_ctx *ctx = (struct nvk_thunk_metal_ctx *)(uintptr_t)a->mtl_ctx;
   void *cpu = (void *)(uintptr_t)a->staging_cpu_ptr;
   if (a->fg_oob_pres != s_prev_oob) {
      s_prev_oob = a->fg_oob_pres;
      s_oob_hold = 30U;
   } else if (s_oob_hold > 0) {
      s_oob_hold--;
   }
   uint32_t wsi_flags = a->wsi_flags | ((s_oob_hold > 0) ? NVK_WSI_FLAG_GUEST_FG_ACTIVE : 0U);
   __atomic_fetch_add(&g_prof_pres_calls, 1, __ATOMIC_RELAXED);
   __atomic_store_n(&g_prof_fg_sim, a->fg_sim_starts, __ATOMIC_RELAXED);
   __atomic_store_n(&g_prof_fg_ps, a->fg_pres_starts, __ATOMIC_RELAXED);
   __atomic_store_n(&g_prof_fg_oob, a->fg_oob_pres, __ATOMIC_RELAXED);
   __atomic_store_n(&g_prof_fg_sl, a->fg_sleep_us, __ATOMIC_RELAXED);
   __atomic_store_n(&g_prof_fg_min_us, a->fg_min_us, __ATOMIC_RELAXED);
   __atomic_store_n(&g_prof_fg_mode, a->fg_ll_mode, __ATOMIC_RELAXED);
   if (!ctx || !cpu) { a->status = 0; return STATUS_SUCCESS; }
   nvk_thunk_metal_blit_and_present_telemetry(ctx, cpu, NULL, a->width, a->height, a->row_pitch,
                                              a->packed_422, a->is_srgb != 0, wsi_flags,
                                              a->render_w, a->render_h, a->base_frame_seq);
   maybe_log_host_prof(now_ns());
   a->status = 0;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_metal_destroy(void *raw) {
   uint64_t *p = (uint64_t *)raw;
   if (p && *p) nvk_thunk_metal_ctx_destroy((struct nvk_thunk_metal_ctx *)(uintptr_t)*p);
   return STATUS_SUCCESS;
}

static NTSTATUS uop_free_buf(void *raw) {
   uint64_t *p = (uint64_t *)raw;
   if (p && *p) free((void *)(uintptr_t)*p);
   return STATUS_SUCCESS;
}

static NTSTATUS uop_get_last_layer(void *raw) {
   struct d3d12_uop_get_layer_args *a = (struct d3d12_uop_get_layer_args *)raw;
   typedef const void *(*pfn_get_layer)(void);
   static pfn_get_layer fn = NULL;
   if (!fn) {
      fn = (pfn_get_layer)dlsym(RTLD_DEFAULT, "nvk_thunk_get_last_metal_layer");
      if (!fn) {
         uint32_t cnt = _dyld_image_count();
         for (uint32_t i = 0; i < cnt; i++) {
            const char *name = _dyld_get_image_name(i);
            if (name && strstr(name, "libvulkan_nouveau_thunk.dylib")) {
               void *h = dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
               if (h) {
                  fn = (pfn_get_layer)dlsym(h, "nvk_thunk_get_last_metal_layer");
                  if (fn) break;
               }
            }
         }
      }
   }
   a->out_layer = fn ? (uint64_t)(uintptr_t)fn() : 0ULL;
   a->out_hwnd = a->out_layer ? nvk_thunk_metal_get_hwnd((const void *)(uintptr_t)a->out_layer) : 0ULL;
   fprintf(stderr, "[d3d12-vm-unix] get_last_layer fn=%p -> layer=%p hwnd=0x%llx\n",
           (void *)fn, (void *)(uintptr_t)a->out_layer, (unsigned long long)a->out_hwnd);
   fflush(stderr);
   return STATUS_SUCCESS;
}

static NTSTATUS uop_stitch_gram(void *raw) {
   struct d3d12_uop_stitch_gram_args *a = (struct d3d12_uop_stitch_gram_args *)raw;
   a->out_base_ptr = 0;
   a->out_total_bytes = 0;
   a->out_data_ptr = 0;
   int rc = ensure_connected();
   if (rc != 0) { a->status = rc; return STATUS_SUCCESS; }
   if (g_st.g_ram_fd < 0 || a->num_extents == 0 || !a->extents_ptr || a->page_sub_off >= 4096U) {
      a->status = -EINVAL;
      return STATUS_SUCCESS;
   }
   const struct d3d12_gram_page_extent *exts =
      (const struct d3d12_gram_page_extent *)(uintptr_t)a->extents_ptr;
   uint64_t total_pages = 0;
   uint64_t max_gram_pages = g_st.g_ram_size >> 12;
   for (uint32_t i = 0; i < a->num_extents; i++) {
      if (exts[i].num_pages == 0 ||
          (uint64_t)exts[i].gram_page + (uint64_t)exts[i].num_pages > max_gram_pages) {
         a->status = -ERANGE;
         return STATUS_SUCCESS;
      }
      total_pages += exts[i].num_pages;
   }
   size_t total_bytes = (size_t)(total_pages << 12);
   uint8_t *base = (uint8_t *)mmap(NULL, total_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
   if (base == MAP_FAILED) {
      a->status = errno ? -errno : -ENOMEM;
      return STATUS_SUCCESS;
   }
   size_t cur_off = 0;
   for (uint32_t i = 0; i < a->num_extents; i++) {
      size_t elen = (size_t)exts[i].num_pages << 12;
      off_t  goff = (off_t)exts[i].gram_page << 12;
      void *r = mmap(base + cur_off, elen, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_FIXED, g_st.g_ram_fd, goff);
      if (r == MAP_FAILED) {
         int err = errno;
         munmap(base, total_bytes);
         a->status = err ? -err : -ENOMEM;
         return STATUS_SUCCESS;
      }
      cur_off += elen;
   }
   a->out_base_ptr = (uint64_t)(uintptr_t)base;
   a->out_total_bytes = (uint64_t)total_bytes;
   a->out_data_ptr = (uint64_t)(uintptr_t)(base + a->page_sub_off);
   a->status = 0;
   return STATUS_SUCCESS;
}

static NTSTATUS uop_unstitch_gram(void *raw) {
   struct d3d12_uop_unstitch_gram_args *a = (struct d3d12_uop_unstitch_gram_args *)raw;
   if (a && a->base_ptr && a->total_bytes)
      munmap((void *)(uintptr_t)a->base_ptr, (size_t)a->total_bytes);
   return STATUS_SUCCESS;
}

__attribute__((visibility("default")))
const unixlib_entry_t __wine_unix_call_funcs[] = {
   uop_init,           /* 0: D3D12_UOP_INIT */
   uop_rpc,            /* 1: D3D12_UOP_RPC */
   uop_ring_write,     /* 2: D3D12_UOP_RING_WRITE */
   uop_ring_batch,     /* 3: D3D12_UOP_RING_BATCH */
   uop_ring_drain,     /* 4: D3D12_UOP_RING_DRAIN */
   uop_wait_fence,     /* 5: D3D12_UOP_WAIT_FENCE */
   uop_metal_create,   /* 6: D3D12_UOP_METAL_CREATE */
   uop_metal_resize,   /* 7: D3D12_UOP_METAL_RESIZE */
   uop_metal_present,  /* 8: D3D12_UOP_METAL_PRESENT */
   uop_metal_destroy,  /* 9: D3D12_UOP_METAL_DESTROY */
   uop_free_buf,       /* 10: D3D12_UOP_FREE_BUF */
   uop_get_last_layer, /* 11: D3D12_UOP_GET_LAST_LAYER */
   uop_stitch_gram,    /* 12: D3D12_UOP_STITCH_GRAM */
   uop_unstitch_gram,  /* 13: D3D12_UOP_UNSTITCH_GRAM */
};
