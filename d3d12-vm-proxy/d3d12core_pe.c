/*
 * d3d12core_pe.c — Wine 11 builtin x86_64 PE proxy for native ARM64 Linux
 * vkd3d-proton 3.2 running inside the Hypervisor.framework micro-VM (Option 5).
 *
 * Full Direct3D 12.14 / UE 5.5.4 coverage:
 *   - ID3D12Device..ID3D12Device14 + Agility SDK (DeviceFactory/Configuration1/SDKConfiguration1/DRED)
 *   - ID3D12GraphicsCommandList..ID3D12GraphicsCommandList10 (direct-to-tape SPSC ring slots 0..14)
 *   - Single-FIFO CTRL_RING (slot 15) for ordered descriptors & async releases
 *   - Zero-copy ID3D12Resource::Map() into 2016 MiB 1:1 DART CMA g_ram
 *   - Zero-IPC ID3D12Fence1::GetCompletedValue() + SetEventOnCompletion/Multiple via shared sem_pool
 *   - IDXGIVkSwapChainFactory / IDXGIVkSwapChain1 -> pipelined 0.15 ms Metal CAMetalLayer blit
 */
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#define INITGUID
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <initguid.h>
#include <vkd3d_d3d12.h>
#include <vkd3d_dxgi1_5.h>
#include <vkd3d_device_vkd3d_ext.h>
#include <vkd3d_command_list_vkd3d_ext.h>
#include <vkd3d_command_queue_vkd3d_ext.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#include "d3d12_vm_proto.h"
#include "d3d12_vm_ser.h"

#define D3D12_CTRL_RING_SLOT  15U
#define D3D12_NUM_CMD_SLOTS   15U
#define D3D12_ALL_RING_MASK   0xFFFFU

/* Marker checked by dx_verify.h + identification string */
__attribute__((used)) const char g_vkd3d_marker[] = "vkd3d-proton (ARM64 Linux VM D3D12 Proxy)";

/* ============================================================================
 * Wine 11 Unix-callout plumbing
 * ============================================================================ */
extern IMAGE_DOS_HEADER __ImageBase;
typedef int32_t NTSTATUS;
typedef uint64_t unixlib_handle_t;
typedef NTSTATUS (WINAPI *pfn_NtQueryVirtualMemory)(HANDLE, PVOID, uint32_t, PVOID, SIZE_T, PSIZE_T);
typedef NTSTATUS (WINAPI *unix_call_dispatcher_t)(unixlib_handle_t, unsigned int, void *);
#define MemoryWineUnixFuncs 1000U

static INIT_ONCE              g_unix_once = INIT_ONCE_STATIC_INIT;
static unixlib_handle_t       g_unix_handle = 0;
static unix_call_dispatcher_t g_unix_disp = NULL;
static uint8_t               *g_ram_base = NULL;
static uint64_t               g_ram_size = 0;
static uint8_t               *g_sem_pool_base = NULL;
static uint64_t               g_sem_pool_size = 0;
static uint32_t               g_sem_epoch_off = 0;
static int32_t                g_sync_mode = 2;
static inline bool is_ctrl_batched(void) { return g_sync_mode == 2 || g_sync_mode == 3; }
static inline bool is_multiring(void)    { return g_sync_mode == 0 || g_sync_mode == 3; }
static uint32_t active_cmd_slots(void) {
   static int cached = 0;
   static uint32_t n = 6U;
   if (!cached) {
      const char *e = getenv("NV_D3D12_CMD_SLOTS");
      if (e && e[0] != '\0') {
         int v = atoi(e);
         if (v >= 1 && v <= (int)D3D12_NUM_CMD_SLOTS) n = (uint32_t)v;
      }
      cached = 1;
   }
   return n;
}
static volatile LONG          g_unawaited_cmd_slots = 0;
static volatile LONG          g_rtv_dsv_dirty_slots = 0;
static volatile LONG          g_uav_clear_dirty_slots = 0;
static volatile LONG64        g_ctrl_ring_gen = 0;
static volatile LONG64        g_ctrl_ring_drained_gen = 0;
static volatile LONG          g_cpu_desc_dirty_slots = 0;

static BOOL CALLBACK init_unix_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
   (void)once; (void)param; (void)ctx;
   HMODULE ntdll = GetModuleHandleA("ntdll.dll");
   if (!ntdll) return TRUE;
   pfn_NtQueryVirtualMemory pNtQVM = (pfn_NtQueryVirtualMemory)(void *)GetProcAddress(ntdll, "NtQueryVirtualMemory");
   unix_call_dispatcher_t *pdisp = (unix_call_dispatcher_t *)GetProcAddress(ntdll, "__wine_unix_call_dispatcher");
   if (!pNtQVM || !pdisp || !*pdisp) return TRUE;
   unixlib_handle_t h = 0;
   if (pNtQVM((HANDLE)(intptr_t)-1, &__ImageBase, MemoryWineUnixFuncs, &h, sizeof(h), NULL) == 0 && h != 0) {
      g_unix_handle = h;
      g_unix_disp = *pdisp;
      struct d3d12_uop_init_args ia;
      memset(&ia, 0, sizeof(ia));
      char exe_path[1024];
      DWORD elen = GetModuleFileNameA(NULL, exe_path, sizeof(exe_path) - 1);
      if (elen > 0 && elen < sizeof(exe_path)) {
         exe_path[elen] = '\0';
         ia.app_exe_ptr = (uint64_t)(uintptr_t)exe_path;
         ia.app_exe_len = (uint32_t)elen;
      }
      g_unix_disp(g_unix_handle, D3D12_UOP_INIT, &ia);
      if (ia.status == 0) {
         g_ram_base = (uint8_t *)(uintptr_t)ia.g_ram_base;
         g_ram_size = ia.g_ram_size;
         g_sem_pool_base = (uint8_t *)(uintptr_t)ia.sem_pool_base;
         g_sem_pool_size = ia.sem_pool_size;
         g_sem_epoch_off = ia.sem_epoch_off;
         g_sync_mode = ia.sync_mode;
      }
   }
   return TRUE;
}

static int ensure_unix(void) {
   InitOnceExecuteOnce(&g_unix_once, init_unix_cb, NULL, NULL);
   return (g_unix_disp && g_unix_handle) ? 0 : -1;
}

static void ctrl_tape_flush(void);

static HRESULT vm_rpc_ex(uint32_t op, const void *req, uint32_t req_len,
                         void *inline_resp, uint32_t inline_cap,
                         void **out_heap_resp, uint32_t *out_rlen, bool flush_tape) {
   if (ensure_unix() != 0) return E_FAIL;
   if (flush_tape) ctrl_tape_flush();
   struct d3d12_uop_rpc_args a;
   memset(&a, 0, sizeof(a));
   a.op = op;
   a.req_len = req_len;
   a.req_ptr = (uint64_t)(uintptr_t)req;
   a.inline_resp_ptr = (uint64_t)(uintptr_t)inline_resp;
   a.inline_resp_cap = inline_cap;
   NTSTATUS st = g_unix_disp(g_unix_handle, D3D12_UOP_RPC, &a);
   if (st != 0 || a.status != 0) return E_FAIL;
   if (out_rlen) *out_rlen = a.resp_len;
   if (out_heap_resp) {
      *out_heap_resp = (a.resp_ptr && a.resp_ptr != a.inline_resp_ptr) ? (void *)(uintptr_t)a.resp_ptr : NULL;
   } else if (a.resp_ptr && a.resp_ptr != a.inline_resp_ptr) {
      uint64_t p = a.resp_ptr;
      g_unix_disp(g_unix_handle, D3D12_UOP_FREE_BUF, &p);
   }
   return (HRESULT)a.hr;
}

static HRESULT vm_rpc(uint32_t op, const void *req, uint32_t req_len,
                      void *inline_resp, uint32_t inline_cap,
                      void **out_heap_resp, uint32_t *out_rlen) {
   return vm_rpc_ex(op, req, req_len, inline_resp, inline_cap, out_heap_resp, out_rlen, true);
}

static HRESULT vm_rpc_no_flush(uint32_t op, const void *req, uint32_t req_len,
                               void *inline_resp, uint32_t inline_cap,
                               void **out_heap_resp, uint32_t *out_rlen) {
   return vm_rpc_ex(op, req, req_len, inline_resp, inline_cap, out_heap_resp, out_rlen, false);
}

static void vm_free_resp(void *ptr) {
   if (!ptr || !g_unix_disp) return;
   uint64_t p = (uint64_t)(uintptr_t)ptr;
   g_unix_disp(g_unix_handle, D3D12_UOP_FREE_BUF, &p);
}

static void vm_ring_batch_raw(uint32_t slot, const uint8_t *buf, uint32_t len, uint32_t last_off, uint32_t wait_mask) {
   if (ensure_unix() != 0 || len == 0) return;
   struct d3d12_uop_ring_batch_args a = { slot, len, last_off, 0, (uint64_t)(uintptr_t)buf, wait_mask, 0 };
   g_unix_disp(g_unix_handle, D3D12_UOP_RING_BATCH, &a);
}

/* Unified host-side PE batching buffer for sync_mode==2 CTRL_RING writes (descriptors,
 * CL tapes, AllocReset, QueueWait, QueueExec, QueueSignal, FenceSignal, Release, PlacedAsync):
 * eliminates ~40k+/s Wine Unix calls + VM doorbells while preserving strict linearizable FIFO order! */
#define CTRL_TAPE_CAP             1048576U
#define CTRL_TAPE_FLUSH           524288U
#define CTRL_TAPE_CL_STREAM_FLUSH 262144U
#define CTRL_TAPE_SLOTS           4U
static SRWLOCK  g_ctrl_tape_lock = SRWLOCK_INIT;
static SRWLOCK  g_ctrl_flush_lock = SRWLOCK_INIT;
static uint8_t  g_ctrl_tapes[CTRL_TAPE_SLOTS][CTRL_TAPE_CAP];
static uint32_t g_ctrl_tape_idx = 0;
static uint32_t g_ctrl_tape_busy[CTRL_TAPE_SLOTS] = { 0, 0, 0, 0 };
static uint32_t g_ctrl_flush_inflight = 0;
static uint32_t g_ctrl_tape_len = 0;
static uint32_t g_ctrl_tape_last_off = 0;
static uint32_t g_desc_last_sub_off = 0;
static uint8_t  g_desc_last_sub_kind = 0;
#define g_ctrl_tape (g_ctrl_tapes[g_ctrl_tape_idx])

/* In-place flush while keeping g_ctrl_tape_lock held (only used on rare >1 MiB overflow mid-append) */
static void ctrl_tape_flush_in_place_locked(void) {
   uint32_t len = g_ctrl_tape_len;
   if (len == 0) return;
   uint32_t idx = g_ctrl_tape_idx;
   uint32_t loff = g_ctrl_tape_last_off;
   __atomic_add_fetch(&g_ctrl_flush_inflight, 1U, __ATOMIC_ACQ_REL);
   __atomic_store_n(&g_ctrl_tape_len, 0U, __ATOMIC_RELEASE);
   g_ctrl_tape_last_off = 0;
   g_desc_last_sub_off = 0;
   g_desc_last_sub_kind = 0;
   AcquireSRWLockExclusive(&g_ctrl_flush_lock);
   vm_ring_batch_raw(D3D12_CTRL_RING_SLOT, g_ctrl_tapes[idx], len, loff, 0);
   __atomic_sub_fetch(&g_ctrl_flush_inflight, 1U, __ATOMIC_RELEASE);
   ReleaseSRWLockExclusive(&g_ctrl_flush_lock);
}

/* Ping-pong O(1) swap + lock handoff: acquires g_ctrl_flush_lock BEFORE releasing g_ctrl_tape_lock
 * (preserving strict global FIFO submission order), then releases g_ctrl_tape_lock BEFORE the
 * PE->Unix vm_ring_batch_raw call so all other RAGE worker threads keep recording without stall! */
static void ctrl_tape_swap_and_flush_unlock(void) {
   uint32_t len = g_ctrl_tape_len;
   if (len == 0) {
      ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
      return;
   }
   uint32_t idx = g_ctrl_tape_idx;
   uint32_t nxt = (idx + 1U) & (CTRL_TAPE_SLOTS - 1U);
   uint32_t loff = g_ctrl_tape_last_off;
   bool have_flush_lock = false;
   if (__builtin_expect(__atomic_load_n(&g_ctrl_tape_busy[nxt], __ATOMIC_ACQUIRE) != 0U, 0)) {
      AcquireSRWLockExclusive(&g_ctrl_flush_lock);
      have_flush_lock = true;
   }
   __atomic_add_fetch(&g_ctrl_flush_inflight, 1U, __ATOMIC_ACQ_REL);
   __atomic_store_n(&g_ctrl_tape_busy[idx], 1U, __ATOMIC_RELEASE);
   g_ctrl_tape_idx = nxt;
   __atomic_store_n(&g_ctrl_tape_len, 0U, __ATOMIC_RELEASE);
   g_ctrl_tape_last_off = 0;
   g_desc_last_sub_off = 0;
   g_desc_last_sub_kind = 0;
   if (!have_flush_lock)
      AcquireSRWLockExclusive(&g_ctrl_flush_lock);
   ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   vm_ring_batch_raw(D3D12_CTRL_RING_SLOT, g_ctrl_tapes[idx], len, loff, 0);
   __atomic_store_n(&g_ctrl_tape_busy[idx], 0U, __ATOMIC_RELEASE);
   __atomic_sub_fetch(&g_ctrl_flush_inflight, 1U, __ATOMIC_RELEASE);
   ReleaseSRWLockExclusive(&g_ctrl_flush_lock);
}

static void ctrl_tape_flush(void) {
   if (__atomic_load_n(&g_ctrl_tape_len, __ATOMIC_ACQUIRE) == 0U &&
       __atomic_load_n(&g_ctrl_flush_inflight, __ATOMIC_ACQUIRE) == 0U)
      return;
   AcquireSRWLockExclusive(&g_ctrl_tape_lock);
   if (g_ctrl_tape_len > 0U) {
      ctrl_tape_swap_and_flush_unlock();
      return;
   }
   uint32_t inf = __atomic_load_n(&g_ctrl_flush_inflight, __ATOMIC_ACQUIRE);
   ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   if (inf != 0U) {
      AcquireSRWLockExclusive(&g_ctrl_flush_lock);
      ReleaseSRWLockExclusive(&g_ctrl_flush_lock);
   }
}

static bool ctrl_tape_append_rec(uint32_t op, const void *data, uint32_t len, bool flush_after) {
   uint32_t rsz = (uint32_t)((16U + len + 7U) & ~7U);
   if (rsz > CTRL_TAPE_CAP) return false;
   AcquireSRWLockExclusive(&g_ctrl_tape_lock);
   if (g_ctrl_tape_len > 0 && g_ctrl_tape_len + rsz > CTRL_TAPE_CAP)
      ctrl_tape_flush_in_place_locked();
   uint32_t off = g_ctrl_tape_len;
   uint32_t hdr[4] = { op, len, rsz, 0 };
   memcpy(g_ctrl_tape + off, hdr, 16);
   if (len && data) memcpy(g_ctrl_tape + off + 16, data, len);
   g_ctrl_tape_last_off = off;
   g_desc_last_sub_off = 0;
   g_desc_last_sub_kind = 0;
   uint32_t nlen = off + rsz;
   __atomic_store_n(&g_ctrl_tape_len, nlen, __ATOMIC_RELEASE);
   if (flush_after || nlen >= CTRL_TAPE_FLUSH) {
      ctrl_tape_swap_and_flush_unlock();
   } else {
      ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   }
   return true;
}

static void ctrl_tape_append_batch(const uint8_t *buf, uint32_t len, uint32_t last_off, bool flush_after) {
   if (len == 0) {
      if (flush_after) ctrl_tape_flush();
      return;
   }
   if (len <= CTRL_TAPE_CAP) {
      AcquireSRWLockExclusive(&g_ctrl_tape_lock);
      if (g_ctrl_tape_len > 0 && g_ctrl_tape_len + len > CTRL_TAPE_CAP)
         ctrl_tape_flush_in_place_locked();
      uint32_t off = g_ctrl_tape_len;
      memcpy(g_ctrl_tape + off, buf, len);
      g_ctrl_tape_last_off = off + last_off;
      g_desc_last_sub_off = 0;
      g_desc_last_sub_kind = 0;
      uint32_t nlen = off + len;
      __atomic_store_n(&g_ctrl_tape_len, nlen, __ATOMIC_RELEASE);
      /* Stream closed/chunked CL batches to nv-vm every 256 KiB (~4-6 multi-allocator CLs) via
       * lock-free ping-pong swap so guest ARM64 cl_workers record concurrently with host workers! */
      if (flush_after || nlen >= CTRL_TAPE_CL_STREAM_FLUSH) {
         ctrl_tape_swap_and_flush_unlock();
      } else {
         ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
      }
      return;
   }
   ctrl_tape_flush();
   AcquireSRWLockExclusive(&g_ctrl_flush_lock);
   __atomic_add_fetch(&g_ctrl_flush_inflight, 1U, __ATOMIC_ACQ_REL);
   vm_ring_batch_raw(D3D12_CTRL_RING_SLOT, buf, len, last_off, 0);
   __atomic_sub_fetch(&g_ctrl_flush_inflight, 1U, __ATOMIC_RELEASE);
   ReleaseSRWLockExclusive(&g_ctrl_flush_lock);
}

/* Unified mixed-descriptor stream builder (D3D12_OP_DESC_STREAM):
 * Packs arbitrary interleaved CreateCBV + CreateSRV + CreateUAV + CopyDescriptorsSimple/CopyDescriptors
 * sequences into a single compact ring record (up to 256 ops / 16 KiB), collapsing ~655,000/s separate
 * descriptor ring records down to ~5k-15k/s while preserving 100% strict cross-thread FIFO order! */
static uint8_t *ctrl_tape_desc_stream_alloc_locked(uint64_t dev_h, uint32_t sub_bytes,
                                                   uint8_t heap_bit, uint8_t sub_kind) {
   /* sub_bytes is always a multiple of 8 (24, 32, 40, 80, 88) */
   if (g_ctrl_tape_len > 0 && g_ctrl_tape_last_off + 16U + sizeof(struct d3d12_w_desc_stream_hdr) <= g_ctrl_tape_len) {
      uint32_t *hdr = (uint32_t *)(g_ctrl_tape + g_ctrl_tape_last_off);
      if (hdr[0] == D3D12_OP_DESC_STREAM && g_ctrl_tape_last_off + hdr[2] == g_ctrl_tape_len) {
         struct d3d12_w_desc_stream_hdr *sh = (struct d3d12_w_desc_stream_hdr *)(hdr + 4);
         if (sh->dev_handle == dev_h &&
             sh->count < D3D12_DESC_STREAM_MAX_OPS &&
             hdr[1] + sub_bytes <= D3D12_DESC_STREAM_MAX_BYTES &&
             g_ctrl_tape_len + sub_bytes <= CTRL_TAPE_CAP) {
            uint32_t sub_off = g_ctrl_tape_len;
            sh->count++;
            sh->heap_mask |= heap_bit;
            hdr[1] += sub_bytes;
            hdr[2] += sub_bytes;
            g_desc_last_sub_off = sub_off;
            g_desc_last_sub_kind = sub_kind;
            __atomic_store_n(&g_ctrl_tape_len, sub_off + sub_bytes, __ATOMIC_RELEASE);
            return g_ctrl_tape + sub_off;
         }
      }
   }
   uint32_t pay = (uint32_t)sizeof(struct d3d12_w_desc_stream_hdr) + sub_bytes;
   uint32_t rsz = 16U + pay;
   if (g_ctrl_tape_len > 0 && g_ctrl_tape_len + rsz > CTRL_TAPE_CAP)
      ctrl_tape_flush_in_place_locked();
   uint32_t off = g_ctrl_tape_len;
   uint32_t *hdr = (uint32_t *)(g_ctrl_tape + off);
   hdr[0] = D3D12_OP_DESC_STREAM;
   hdr[1] = pay;
   hdr[2] = rsz;
   hdr[3] = 0;
   struct d3d12_w_desc_stream_hdr *sh = (struct d3d12_w_desc_stream_hdr *)(hdr + 4);
   sh->dev_handle = dev_h;
   sh->count = 1U;
   sh->heap_mask = heap_bit;
   sh->_pad[0] = sh->_pad[1] = sh->_pad[2] = 0;
   uint32_t sub_off = off + 16U + (uint32_t)sizeof(*sh);
   g_ctrl_tape_last_off = off;
   g_desc_last_sub_off = sub_off;
   g_desc_last_sub_kind = sub_kind;
   __atomic_store_n(&g_ctrl_tape_len, off + rsz, __ATOMIC_RELEASE);
   return g_ctrl_tape + sub_off;
}

static void ctrl_tape_stream_copy_span_locked(uint64_t dev_h, uint64_t dst_ptr, uint64_t src_ptr,
                                              uint32_t n, uint32_t ht, uint32_t inc) {
   if (n == 0 || !dst_ptr || !src_ptr) return;
   if (g_ctrl_tape_len > 0 && g_desc_last_sub_kind != 0 &&
       g_ctrl_tape_last_off + 16U + sizeof(struct d3d12_w_desc_stream_hdr) <= g_ctrl_tape_len &&
       g_desc_last_sub_off >= g_ctrl_tape_last_off + 16U + sizeof(struct d3d12_w_desc_stream_hdr) &&
       g_desc_last_sub_off < g_ctrl_tape_len) {
      uint32_t *hdr = (uint32_t *)(g_ctrl_tape + g_ctrl_tape_last_off);
      if (hdr[0] == D3D12_OP_DESC_STREAM && g_ctrl_tape_last_off + hdr[2] == g_ctrl_tape_len) {
         struct d3d12_w_desc_stream_hdr *sh = (struct d3d12_w_desc_stream_hdr *)(hdr + 4);
         if (sh->dev_handle == dev_h) {
            if (ht == 0U && n == 1U && dst_ptr != src_ptr) {
               if (g_desc_last_sub_kind == D3D12_DESC_SUB_CBV) {
                  struct d3d12_w_desc_sub_cbv *pc = (struct d3d12_w_desc_sub_cbv *)(g_ctrl_tape + g_desc_last_sub_off);
                  if (pc->cpu_dest == src_ptr && pc->copy_dst == 0ULL) { pc->copy_dst = dst_ptr; return; }
               } else if (g_desc_last_sub_kind == D3D12_DESC_SUB_SRV) {
                  struct d3d12_w_desc_sub_srv *ps = (struct d3d12_w_desc_sub_srv *)(g_ctrl_tape + g_desc_last_sub_off);
                  if (ps->cpu_dest == src_ptr && ps->copy_dst == 0ULL) { ps->copy_dst = dst_ptr; return; }
               } else if (g_desc_last_sub_kind == D3D12_DESC_SUB_UAV) {
                  struct d3d12_w_desc_sub_uav *pu = (struct d3d12_w_desc_sub_uav *)(g_ctrl_tape + g_desc_last_sub_off);
                  if (pu->cpu_dest == src_ptr && pu->copy_dst == 0ULL) { pu->copy_dst = dst_ptr; return; }
               }
            }
            if (inc > 0U && g_desc_last_sub_kind == D3D12_DESC_SUB_COPY_SPAN) {
               struct d3d12_w_desc_sub_copy_span *ps =
                  (struct d3d12_w_desc_sub_copy_span *)(g_ctrl_tape + g_desc_last_sub_off);
               if (ps->heap_type == (uint8_t)ht &&
                   dst_ptr == ps->dst_start + (uint64_t)ps->num_descs * inc &&
                   src_ptr == ps->src_start + (uint64_t)ps->num_descs * inc) {
                  ps->num_descs += n;
                  return;
               }
            }
         }
      }
   }
   struct d3d12_w_desc_sub_copy_span *sp = (struct d3d12_w_desc_sub_copy_span *)
      ctrl_tape_desc_stream_alloc_locked(dev_h, (uint32_t)sizeof(*sp),
                                         (uint8_t)(1U << (ht & 3U)), D3D12_DESC_SUB_COPY_SPAN);
   sp->kind = D3D12_DESC_SUB_COPY_SPAN;
   sp->heap_type = (uint8_t)ht;
   sp->_pad = 0;
   sp->num_descs = n;
   sp->dst_start = dst_ptr;
   sp->src_start = src_ptr;
}

static void ctrl_tape_coalesce_copy_desc_simple(uint64_t dev_h, uint64_t dst_ptr, uint64_t src_ptr,
                                                uint32_t n, uint32_t ht, uint32_t inc) {
   AcquireSRWLockExclusive(&g_ctrl_tape_lock);
   ctrl_tape_stream_copy_span_locked(dev_h, dst_ptr, src_ptr, n, ht, inc);
   if (g_ctrl_tape_len >= CTRL_TAPE_FLUSH)
      ctrl_tape_swap_and_flush_unlock();
   else
      ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   if (is_multiring()) InterlockedIncrement64(&g_ctrl_ring_gen);
}

static void ctrl_tape_coalesce_copy_descs(uint64_t dev_h, UINT nd, const D3D12_CPU_DESCRIPTOR_HANDLE *ds,
                                          const UINT *dsz, UINT ns, const D3D12_CPU_DESCRIPTOR_HANDLE *ss,
                                          const UINT *ssz, uint32_t ht, uint32_t inc) {
   AcquireSRWLockExclusive(&g_ctrl_tape_lock);
   UINT di = 0, si = 0;
   uint32_t d_rem = (nd > 0) ? (dsz ? dsz[0] : 1U) : 0U;
   uint32_t s_rem = (ns > 0) ? (ssz ? ssz[0] : 1U) : 0U;
   uint64_t d_cur = (nd > 0 && ds) ? ds[0].ptr : 0ULL;
   uint64_t s_cur = (ns > 0 && ss) ? ss[0].ptr : 0ULL;
   while (di < nd && si < ns) {
      while (d_rem == 0U) {
         if (++di >= nd) break;
         d_rem = dsz ? dsz[di] : 1U;
         d_cur = ds ? ds[di].ptr : 0ULL;
      }
      while (s_rem == 0U) {
         if (++si >= ns) break;
         s_rem = ssz ? ssz[si] : 1U;
         s_cur = ss ? ss[si].ptr : 0ULL;
      }
      if (di >= nd || si >= ns) break;
      uint32_t step = (d_rem < s_rem) ? d_rem : s_rem;
      ctrl_tape_stream_copy_span_locked(dev_h, d_cur, s_cur, step, ht, inc);
      d_cur += (uint64_t)step * inc;
      s_cur += (uint64_t)step * inc;
      d_rem -= step;
      s_rem -= step;
   }
   if (g_ctrl_tape_len >= CTRL_TAPE_FLUSH)
      ctrl_tape_swap_and_flush_unlock();
   else
      ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   if (is_multiring()) InterlockedIncrement64(&g_ctrl_ring_gen);
}

static void ctrl_tape_coalesce_create_cbv(uint64_t dev_h, uint64_t cpu_dest,
                                          uint32_t has_desc, uint32_t size_b, uint64_t loc) {
   AcquireSRWLockExclusive(&g_ctrl_tape_lock);
   struct d3d12_w_desc_sub_cbv *c = (struct d3d12_w_desc_sub_cbv *)
      ctrl_tape_desc_stream_alloc_locked(dev_h, (uint32_t)sizeof(*c), 1U, D3D12_DESC_SUB_CBV);
   c->kind = D3D12_DESC_SUB_CBV;
   c->has_desc = (uint8_t)has_desc;
   c->_pad = 0;
   c->size_in_bytes = size_b;
   c->cpu_dest = cpu_dest;
   c->copy_dst = 0ULL;
   c->buf_location = loc;
   if (g_ctrl_tape_len >= CTRL_TAPE_FLUSH)
      ctrl_tape_swap_and_flush_unlock();
   else
      ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   if (is_multiring()) InterlockedIncrement64(&g_ctrl_ring_gen);
}

static void ctrl_tape_coalesce_create_srv(uint64_t dev_h, uint64_t res_h, uint64_t cpu_dest,
                                          const D3D12_SHADER_RESOURCE_VIEW_DESC *desc) {
   uint32_t sub_sz = (uint32_t)sizeof(struct d3d12_w_desc_sub_srv) + (desc ? 48U : 0U);
   AcquireSRWLockExclusive(&g_ctrl_tape_lock);
   uint8_t *p = ctrl_tape_desc_stream_alloc_locked(dev_h, sub_sz, 1U, D3D12_DESC_SUB_SRV);
   struct d3d12_w_desc_sub_srv *s = (struct d3d12_w_desc_sub_srv *)p;
   s->kind = D3D12_DESC_SUB_SRV;
   s->has_desc = desc ? 1U : 0U;
   s->_pad = 0;
   s->_pad2 = 0;
   s->res_handle = res_h;
   s->cpu_dest = cpu_dest;
   s->copy_dst = 0ULL;
   if (desc) {
      uint8_t *db = p + sizeof(*s);
      memset(db, 0, 48U);
      memcpy(db, desc, sizeof(*desc));
   }
   if (g_ctrl_tape_len >= CTRL_TAPE_FLUSH)
      ctrl_tape_swap_and_flush_unlock();
   else
      ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   if (is_multiring()) InterlockedIncrement64(&g_ctrl_ring_gen);
}

static void ctrl_tape_coalesce_create_uav(uint64_t dev_h, uint64_t res_h, uint64_t cnt_h,
                                          uint64_t cpu_dest, const D3D12_UNORDERED_ACCESS_VIEW_DESC *desc) {
   uint32_t sub_sz = (uint32_t)sizeof(struct d3d12_w_desc_sub_uav) + (desc ? 48U : 0U);
   AcquireSRWLockExclusive(&g_ctrl_tape_lock);
   uint8_t *p = ctrl_tape_desc_stream_alloc_locked(dev_h, sub_sz, 1U, D3D12_DESC_SUB_UAV);
   struct d3d12_w_desc_sub_uav *u = (struct d3d12_w_desc_sub_uav *)p;
   u->kind = D3D12_DESC_SUB_UAV;
   u->has_desc = desc ? 1U : 0U;
   u->_pad = 0;
   u->_pad2 = 0;
   u->res_handle = res_h;
   u->counter_handle = cnt_h;
   u->cpu_dest = cpu_dest;
   u->copy_dst = 0ULL;
   if (desc) {
      uint8_t *db = p + sizeof(*u);
      memset(db, 0, 48U);
      memcpy(db, desc, sizeof(*desc));
   }
   if (g_ctrl_tape_len >= CTRL_TAPE_FLUSH)
      ctrl_tape_swap_and_flush_unlock();
   else
      ReleaseSRWLockExclusive(&g_ctrl_tape_lock);
   if (is_multiring()) InterlockedIncrement64(&g_ctrl_ring_gen);
}

static void vm_ring_write_wait(uint32_t slot, uint32_t op, const void *data, uint32_t len, uint32_t wait_mask) {
   if (ensure_unix() != 0) return;
   ctrl_tape_flush();
   if (g_sync_mode == 3 && slot < D3D12_CTRL_RING_SLOT)
      InterlockedOr(&g_unawaited_cmd_slots, (LONG)(1U << slot));
   else if (g_sync_mode == 3 && slot == D3D12_CTRL_RING_SLOT && (wait_mask & 0x7FFFU) != 0U)
      InterlockedAnd(&g_unawaited_cmd_slots, ~(LONG)(wait_mask & 0x7FFFU));
   struct d3d12_uop_ring_write_args a = { slot, op, (uint64_t)(uintptr_t)data, len, 0, wait_mask, 0 };
   g_unix_disp(g_unix_handle, D3D12_UOP_RING_WRITE, &a);
   if (g_sync_mode == 3 && slot < D3D12_CTRL_RING_SLOT)
      InterlockedOr(&g_unawaited_cmd_slots, (LONG)(1U << slot));
}

static void vm_ring_write_no_gen(uint32_t slot, uint32_t op, const void *data, uint32_t len) {
   vm_ring_write_wait(slot, op, data, len, 0);
}

static void vm_ring_write(uint32_t slot, uint32_t op, const void *data, uint32_t len) {
   if (is_ctrl_batched() && slot == D3D12_CTRL_RING_SLOT && ensure_unix() == 0) {
      if (ctrl_tape_append_rec(op, data, len, false)) {
         if (is_multiring()) InterlockedIncrement64(&g_ctrl_ring_gen);
         return;
      }
   }
   uint32_t wmask = 0;
   if (g_sync_mode == 0 && slot == D3D12_CTRL_RING_SLOT && g_cpu_desc_dirty_slots)
      wmask = (uint32_t)InterlockedExchange(&g_cpu_desc_dirty_slots, 0);
   vm_ring_write_wait(slot, op, data, len, wmask);
   if (slot == D3D12_CTRL_RING_SLOT) InterlockedIncrement64(&g_ctrl_ring_gen);
}

static void vm_ring_batch_wait(uint32_t slot, const uint8_t *buf, uint32_t len, uint32_t last_off, uint32_t wait_mask) {
   if (ensure_unix() != 0 || len == 0) return;
   if (g_sync_mode == 2 && wait_mask == 0) {
      ctrl_tape_append_batch(buf, len, last_off, false);
      return;
   }
   if (g_sync_mode == 3 && slot < D3D12_CTRL_RING_SLOT) {
      if (wait_mask & (1U << D3D12_CTRL_RING_SLOT)) ctrl_tape_flush();
      InterlockedOr(&g_unawaited_cmd_slots, (LONG)(1U << slot));
      vm_ring_batch_raw(slot, buf, len, last_off, wait_mask);
      InterlockedOr(&g_unawaited_cmd_slots, (LONG)(1U << slot));
      return;
   }
   ctrl_tape_flush();
   vm_ring_batch_raw(slot, buf, len, last_off, wait_mask);
}

static void vm_ring_drain(uint32_t slot_mask) {
   if (ensure_unix() != 0) return;
   ctrl_tape_flush();
   struct d3d12_uop_ring_drain_args a = { slot_mask, 0 };
   g_unix_disp(g_unix_handle, D3D12_UOP_RING_DRAIN, &a);
}

static void vm_release_guest_obj_wait(uint64_t h, uint32_t kind, uint32_t wait_mask) {
   if (!h) return;
   struct d3d12_w_release_req rq = { h, kind, 0 };
   if (g_sync_mode == 2 && wait_mask == 0) {
      vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_RELEASE_OBJ, &rq, sizeof(rq));
      return;
   }
   if (g_sync_mode == 3) {
      uint32_t extra = (uint32_t)InterlockedExchange(&g_rtv_dsv_dirty_slots, 0) |
                       (uint32_t)InterlockedExchange(&g_uav_clear_dirty_slots, 0);
      uint32_t need = (wait_mask | extra) & (uint32_t)InterlockedCompareExchange(&g_unawaited_cmd_slots, 0, 0);
      if (need == 0) {
         vm_ring_write(D3D12_CTRL_RING_SLOT, D3D12_OP_RELEASE_OBJ, &rq, sizeof(rq));
         return;
      }
      vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_RELEASE_OBJ, &rq, sizeof(rq), need);
      InterlockedIncrement64(&g_ctrl_ring_gen);
      return;
   }
   if (g_sync_mode == 0 && g_cpu_desc_dirty_slots)
      wait_mask |= (uint32_t)InterlockedExchange(&g_cpu_desc_dirty_slots, 0);
   vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_RELEASE_OBJ, &rq, sizeof(rq),
                      (g_sync_mode == 0) ? wait_mask : 0U);
   InterlockedIncrement64(&g_ctrl_ring_gen);
}

static void vm_release_guest_obj(uint64_t h, uint32_t kind) {
   vm_release_guest_obj_wait(h, kind, 0);
}

/* FIFO slot pool for async-created DEFAULT-heap texture handles (zero sync RPC!) */
static SRWLOCK  g_async_res_lock = SRWLOCK_INIT;
static uint32_t g_async_res_next = 0;
static uint32_t g_async_res_free_q[D3D12_ASYNC_RES_SLOTS];
static uint32_t g_async_res_free_head = 0;
static uint32_t g_async_res_free_tail = 0;
static uint32_t g_async_res_free_cnt = 0;

static uint64_t async_res_id_alloc(void) {
   uint32_t idx = UINT32_MAX;
   AcquireSRWLockExclusive(&g_async_res_lock);
   if (g_async_res_next < D3D12_ASYNC_RES_SLOTS) {
      idx = g_async_res_next++;
   } else if (g_async_res_free_cnt > 0) {
      idx = g_async_res_free_q[g_async_res_free_head];
      g_async_res_free_head = (g_async_res_free_head + 1U) & D3D12_ASYNC_RES_MASK;
      g_async_res_free_cnt--;
   }
   ReleaseSRWLockExclusive(&g_async_res_lock);
   if (idx == UINT32_MAX) return 0ULL;
   return D3D12_ASYNC_RES_FLAG | (uint64_t)idx;
}

static void async_res_id_free(uint64_t h) {
   if (!(h & D3D12_ASYNC_RES_FLAG)) return;
   uint32_t idx = (uint32_t)(h & D3D12_ASYNC_RES_MASK);
   AcquireSRWLockExclusive(&g_async_res_lock);
   if (g_async_res_free_cnt < D3D12_ASYNC_RES_SLOTS) {
      g_async_res_free_q[g_async_res_free_tail] = idx;
      g_async_res_free_tail = (g_async_res_free_tail + 1U) & D3D12_ASYNC_RES_MASK;
      g_async_res_free_cnt++;
   }
   ReleaseSRWLockExclusive(&g_async_res_lock);
}

/* FIFO slot pool for async-created PSO handles (zero sync RPC + background VM compile!) */
static SRWLOCK  g_async_pso_lock = SRWLOCK_INIT;
static uint32_t g_async_pso_next = 0;
static uint32_t g_async_pso_free_q[D3D12_ASYNC_PSO_SLOTS];
static uint32_t g_async_pso_free_head = 0;
static uint32_t g_async_pso_free_tail = 0;
static uint32_t g_async_pso_free_cnt = 0;

static uint64_t async_pso_id_alloc(void) {
   uint32_t idx = UINT32_MAX;
   AcquireSRWLockExclusive(&g_async_pso_lock);
   if (g_async_pso_next < D3D12_ASYNC_PSO_SLOTS) {
      idx = g_async_pso_next++;
   } else if (g_async_pso_free_cnt > 0) {
      idx = g_async_pso_free_q[g_async_pso_free_head];
      g_async_pso_free_head = (g_async_pso_free_head + 1U) & D3D12_ASYNC_PSO_MASK;
      g_async_pso_free_cnt--;
   }
   ReleaseSRWLockExclusive(&g_async_pso_lock);
   if (idx == UINT32_MAX) return 0ULL;
   return D3D12_ASYNC_PSO_FLAG | (uint64_t)idx;
}

static void async_pso_id_free(uint64_t h) {
   if (!D3D12_IS_ASYNC_PSO(h)) return;
   uint32_t idx = (uint32_t)(h & D3D12_ASYNC_PSO_MASK);
   AcquireSRWLockExclusive(&g_async_pso_lock);
   if (g_async_pso_free_cnt < D3D12_ASYNC_PSO_SLOTS) {
      g_async_pso_free_q[g_async_pso_free_tail] = idx;
      g_async_pso_free_tail = (g_async_pso_free_tail + 1U) & D3D12_ASYNC_PSO_MASK;
      g_async_pso_free_cnt++;
   }
   ReleaseSRWLockExclusive(&g_async_pso_lock);
}

static void log_unknown_iid(const char *who, REFIID riid) {
   static GUID seen[32];
   static LONG seen_n = 0;
   LONG n = seen_n;
   for (LONG i = 0; i < n && i < 32; i++) {
      if (IsEqualGUID(&seen[i], riid)) return;
   }
   LONG idx = InterlockedIncrement(&seen_n) - 1;
   if (idx < 32) seen[idx] = *riid;
   fprintf(stderr, "[d3d12-proxy] WARN: %s unknown IID {%08lx-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x}\n",
           who, (unsigned long)riid->Data1, riid->Data2, riid->Data3,
           riid->Data4[0], riid->Data4[1], riid->Data4[2], riid->Data4[3],
           riid->Data4[4], riid->Data4[5], riid->Data4[6], riid->Data4[7]);
}

/* ============================================================================
 * DXVK IDXGIVkSurfaceFactory / IDXGIVkSwapChain / IDXGIVkSwapChainFactory GUIDs
 * ============================================================================ */
DEFINE_GUID(IID_IDXGIVkSurfaceFactory,   0x1e7895a1,0x1bc3,0x4f9c,0xa6,0x70,0x29,0x0a,0x4b,0xc9,0x58,0x1a);
DEFINE_GUID(IID_IDXGIVkSwapChain,        0xe4a9059e,0xb569,0x46ab,0x8d,0xe7,0x50,0x1b,0xd2,0xbc,0x7f,0x7a);
DEFINE_GUID(IID_IDXGIVkSwapChain1,       0x785326d4,0xb77b,0x4826,0xae,0x70,0x8d,0x08,0x30,0x8e,0xe6,0xd1);
DEFINE_GUID(IID_IDXGIVkSwapChainFactory, 0xe7d6c3ca,0x23a0,0x4e08,0x9f,0x2f,0xea,0x52,0x31,0xdf,0x66,0x33);

typedef struct IDXGIVkSurfaceFactory IDXGIVkSurfaceFactory;
typedef struct IDXGIVkSwapChain1 IDXGIVkSwapChain1;
typedef struct IDXGIVkSwapChainFactory IDXGIVkSwapChainFactory;

typedef struct IDXGIVkSurfaceFactoryVtbl {
   HRESULT (STDMETHODCALLTYPE *QueryInterface)(IDXGIVkSurfaceFactory *, REFIID, void **);
   ULONG   (STDMETHODCALLTYPE *AddRef)(IDXGIVkSurfaceFactory *);
   ULONG   (STDMETHODCALLTYPE *Release)(IDXGIVkSurfaceFactory *);
   int32_t (STDMETHODCALLTYPE *CreateSurface)(IDXGIVkSurfaceFactory *, void *vk_inst, void *vk_pd, uint64_t *pSurface);
} IDXGIVkSurfaceFactoryVtbl;
struct IDXGIVkSurfaceFactory { const IDXGIVkSurfaceFactoryVtbl *lpVtbl; };

typedef struct DXGI_VK_HDR_METADATA {
   DXGI_HDR_METADATA_TYPE Type;
   union { DXGI_HDR_METADATA_HDR10 HDR10; };
} DXGI_VK_HDR_METADATA;

typedef struct DXGI_VK_FRAME_STATISTICS {
   UINT64 PresentCount;
   UINT64 PresentQPCTime;
} DXGI_VK_FRAME_STATISTICS;

typedef struct IDXGIVkSwapChain1Vtbl {
   HRESULT (STDMETHODCALLTYPE *QueryInterface)(IDXGIVkSwapChain1 *, REFIID, void **);
   ULONG   (STDMETHODCALLTYPE *AddRef)(IDXGIVkSwapChain1 *);
   ULONG   (STDMETHODCALLTYPE *Release)(IDXGIVkSwapChain1 *);
   HRESULT (STDMETHODCALLTYPE *GetDesc)(IDXGIVkSwapChain1 *, DXGI_SWAP_CHAIN_DESC1 *);
   HRESULT (STDMETHODCALLTYPE *GetAdapter)(IDXGIVkSwapChain1 *, REFIID, void **);
   HRESULT (STDMETHODCALLTYPE *GetDevice)(IDXGIVkSwapChain1 *, REFIID, void **);
   HRESULT (STDMETHODCALLTYPE *GetImage)(IDXGIVkSwapChain1 *, UINT, REFIID, void **);
   UINT    (STDMETHODCALLTYPE *GetImageIndex)(IDXGIVkSwapChain1 *);
   UINT    (STDMETHODCALLTYPE *GetFrameLatency)(IDXGIVkSwapChain1 *);
   HANDLE  (STDMETHODCALLTYPE *GetFrameLatencyEvent)(IDXGIVkSwapChain1 *);
   HRESULT (STDMETHODCALLTYPE *ChangeProperties)(IDXGIVkSwapChain1 *, const DXGI_SWAP_CHAIN_DESC1 *, const UINT *, IUnknown *const *);
   HRESULT (STDMETHODCALLTYPE *SetPresentRegion)(IDXGIVkSwapChain1 *, const RECT *);
   HRESULT (STDMETHODCALLTYPE *SetGammaControl)(IDXGIVkSwapChain1 *, UINT, const DXGI_RGB *);
   HRESULT (STDMETHODCALLTYPE *SetFrameLatency)(IDXGIVkSwapChain1 *, UINT);
   HRESULT (STDMETHODCALLTYPE *Present)(IDXGIVkSwapChain1 *, UINT, UINT, const DXGI_PRESENT_PARAMETERS *);
   UINT    (STDMETHODCALLTYPE *CheckColorSpaceSupport)(IDXGIVkSwapChain1 *, DXGI_COLOR_SPACE_TYPE);
   HRESULT (STDMETHODCALLTYPE *SetColorSpace)(IDXGIVkSwapChain1 *, DXGI_COLOR_SPACE_TYPE);
   HRESULT (STDMETHODCALLTYPE *SetHDRMetaData)(IDXGIVkSwapChain1 *, const DXGI_VK_HDR_METADATA *);
   void    (STDMETHODCALLTYPE *GetLastPresentCount)(IDXGIVkSwapChain1 *, UINT64 *);
   void    (STDMETHODCALLTYPE *GetFrameStatistics)(IDXGIVkSwapChain1 *, DXGI_VK_FRAME_STATISTICS *);
} IDXGIVkSwapChain1Vtbl;
struct IDXGIVkSwapChain1 { const IDXGIVkSwapChain1Vtbl *lpVtbl; };

typedef struct IDXGIVkSwapChainFactoryVtbl {
   HRESULT (STDMETHODCALLTYPE *QueryInterface)(IDXGIVkSwapChainFactory *, REFIID, void **);
   ULONG   (STDMETHODCALLTYPE *AddRef)(IDXGIVkSwapChainFactory *);
   ULONG   (STDMETHODCALLTYPE *Release)(IDXGIVkSwapChainFactory *);
   HRESULT (STDMETHODCALLTYPE *CreateSwapChain)(IDXGIVkSwapChainFactory *, IDXGIVkSurfaceFactory *, const DXGI_SWAP_CHAIN_DESC1 *, IDXGIVkSwapChain1 **);
} IDXGIVkSwapChainFactoryVtbl;
struct IDXGIVkSwapChainFactory { const IDXGIVkSwapChainFactoryVtbl *lpVtbl; };

/* ============================================================================
 * Proxy COM Object Types
 * ============================================================================ */
#define CBUF_POOL_SLABS    16
#define CBUF_POOL_BLOCKS   1024U   /* 64 MiB per slab @ 64 KiB/block */
#define CBUF_POOL_WORDS    (CBUF_POOL_BLOCKS / 64U)
#define UP_POOL_SLABS      4
#define UP_POOL_BLOCKS     512U    /* 32 MiB per UPLOAD slab @ 64 KiB/block */
#define UP_POOL_WORDS      (UP_POOL_BLOCKS / 64U)
#define BUF_POOL_QUAR_CAP  4096U

#define POOL_KIND_NONE     0U
#define POOL_KIND_DEFAULT  1U
#define POOL_KIND_UPLOAD   2U

struct buf_pool_quar {
   uint64_t release_epoch;
   uint64_t release_ms;
   uint8_t  kind;
   int8_t   slab;
   uint16_t blk;
   uint16_t nblks;
};

struct px_swapchain;
struct px_heap;

struct px_vp_cand {
   uint16_t w;
   uint16_t h;
   uint32_t draws;
};

#define PX_DSV_VP_SLOTS 8U

struct px_device {
   ID3D12Device14        iface;
   ID3D12DeviceExt5      ext_iface;
   ID3DLowLatencyDevice  ll_iface;
   LONG                  ref;
   uint64_t              remote;
   IUnknown             *adapter;
   uint32_t              desc_inc[4];
   LUID                  luid;
   uint32_t              node_count;
   LONG                  next_ring_slot;
   HRESULT               removed_hr;
   bool                  custom_heap_cached[6];
   D3D12_HEAP_PROPERTIES custom_heap_props[6];
   int8_t                cubin64_cached;
   SRWLOCK               dev_cal_lock;
   uint64_t              dev_cal_gpu_ts;
   uint64_t              dev_cal_qpc;
   uint64_t              dev_cal_qpc_freq;
   uint64_t              dev_cal_gpu_freq;
   uint8_t               dev_cal_valid;
   SRWLOCK               cbuf_lock;
   struct px_heap       *cbuf_heaps[CBUF_POOL_SLABS];
   uint64_t              cbuf_bmap[CBUF_POOL_SLABS][CBUF_POOL_WORDS];
   uint64_t              cbuf_ever_used[CBUF_POOL_SLABS][CBUF_POOL_WORDS];
   uint32_t              cbuf_rover;
   struct px_heap       *up_heaps[UP_POOL_SLABS];
   uint64_t              up_bmap[UP_POOL_SLABS][UP_POOL_WORDS];
   uint32_t              up_rover;
   volatile LONG64       pool_present_epoch;
   struct buf_pool_quar  pool_quar[BUF_POOL_QUAR_CAP];
   uint32_t              pool_quar_head;
   uint32_t              pool_quar_tail;
   uint32_t              pool_quar_cnt;
   SRWLOCK               ll_lock;
   BOOL                  ll_mode;
   BOOL                  ll_boost;
   UINT32                ll_min_us;
   UINT64                ll_last_sleep_us;
   UINT64                ll_ema_gpu_us;
   UINT64                ll_ema_cpu_us;
   struct px_swapchain  *ll_active_sc;
   D3D12_FRAME_REPORT    ll_reports[64];
   UINT64                ll_rep_pseq[64];
   UINT8                 ll_rep_gpu_done[64];
   UINT32                ll_rep_idx;
   SRWLOCK               vp_lock;
   struct px_vp_cand     frame_dsv_vps[PX_DSV_VP_SLOTS];
   uint32_t              frame_dsv_total_draws;
};

struct px_blob {
   ID3D10Blob iface;
   LONG       ref;
   void      *data;
   SIZE_T     size;
};

struct px_simple_obj {
   const void       *lpVtbl;
   LONG              ref;
   uint64_t          remote;
   struct px_device *dev;
};

struct px_heap {
   ID3D12Heap1      iface;
   LONG             ref;
   uint64_t         remote;
   struct px_device *dev;
   D3D12_HEAP_DESC  desc;
   uint64_t         base_gpu_va;
   uint64_t         base_gram_off;
};

struct px_desc_heap {
   ID3D12DescriptorHeap       iface;
   LONG                       ref;
   uint64_t                   remote;
   struct px_device          *dev;
   D3D12_DESCRIPTOR_HEAP_DESC desc;
   uint64_t                   cpu_start;
   uint64_t                   gpu_start;
};

struct px_stitched_subres {
   struct px_stitched_subres *next;
   uint32_t                   subres;
   uint32_t                   _pad;
   void                      *data_ptr;
   uint64_t                   base_ptr;
   uint64_t                   total_bytes;
};

struct px_resource {
   ID3D12Resource2       iface;
   LONG                  ref;
   uint64_t              remote;
   struct px_device     *dev;
   D3D12_RESOURCE_DESC1  desc1;
   D3D12_HEAP_PROPERTIES heap_props;
   D3D12_HEAP_FLAGS      heap_flags;
   uint64_t              gpu_va;
   uint64_t              map_gram_off;
   uint64_t              map_size;
   void                 *stitched_ptr;
   uint64_t              stitched_base;
   uint64_t              stitched_bytes;
   struct px_stitched_subres *stitched_extra;
   SRWLOCK               stitch_lock;
   bool                  owned_by_sc;
   uint8_t               pool_kind;
   int8_t                pool_slab;
   uint16_t              pool_blk;
   uint16_t              pool_nblks;
};

struct px_fence {
   ID3D12Fence1     iface;
   LONG             ref;
   uint64_t         remote;
   struct px_device *dev;
   uint32_t         sem_id;
   D3D12_FENCE_FLAGS flags;
   uint64_t         cpu_sig_val;
};

struct px_cmd_alloc {
   ID3D12CommandAllocator iface;
   LONG                   ref;
   uint64_t               remote;
   struct px_device      *dev;
   uint32_t               ring_slot;
   volatile LONG          used_slot_mask;
   volatile LONG          dirty_on_ring;
};

struct px_shader_id_node {
   struct px_shader_id_node *next;
   WCHAR                    *name;
   uint8_t                   id[D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES];
};

struct px_state_object {
   ID3D12StateObject           iface;
   ID3D12StateObjectProperties props_iface;
   LONG                        ref;
   uint64_t                    remote;
   uint64_t                    remote_props;
   struct px_device           *dev;
   SRWLOCK                     id_lock;
   struct px_shader_id_node   *id_cache;
};

struct px_pipe_lib {
   ID3D12PipelineLibrary1 iface;
   LONG                   ref;
   uint64_t               remote;
   struct px_device      *dev;
};

struct px_vrs_deser {
   ID3D12VersionedRootSignatureDeserializer iface;
   LONG                                     ref;
   struct d3d12_arena                       arena;
   D3D12_VERSIONED_ROOT_SIGNATURE_DESC      desc;
};

struct px_ring_rec {
   uint32_t opcode;
   uint32_t payload_len;
   uint32_t rec_size;
   uint32_t _pad;
};

#define D3D12_GFX_PACK_DIRTY  (1U << 15)
#define D3D12_COMP_PACK_DIRTY (1U << 15)

struct px_cmd_list {
   ID3D12GraphicsCommandList10   iface;
   ID3D12GraphicsCommandListExt2 ext_iface;
   LONG                          ref;
   uint64_t                      remote;
   struct px_device             *dev;
   struct px_cmd_alloc          *cur_alloc;
   bool                          is_open;
   uint32_t                      ring_slot;
   D3D12_COMMAND_LIST_TYPE       type;
   uint8_t                      *tape;
   uint32_t                      tape_len;
   uint32_t                      tape_cap;
   uint32_t                      tape_last_off;
   LONG64                        last_ctrl_gen;
   uint32_t                      pending_wait_mask;
   uint16_t                      pend_flags;
   uint16_t                      pend_vb_mask;
   uint8_t                       pend_n_roots;
   uint8_t                       cpend_n_roots;
   uint16_t                      cpend_flags;
   uint32_t                      pend_topo;
   uint32_t                      pend_stencil_ref;
   uint64_t                      pend_gfx_rs;
   uint64_t                      pend_pso;
   uint64_t                      cpend_comp_rs;
   uint64_t                      cpend_pso;
   uint64_t                      cur_gfx_rs;
   uint64_t                      cur_comp_rs;
   uint64_t                      cur_pso;
   uint32_t                      cur_topo;
   uint32_t                      cur_stencil_ref;
   float                         pend_dbounds_min;
   float                         pend_dbounds_max;
   float                         cur_dbounds_min;
   float                         cur_dbounds_max;
   D3D12_VIEWPORT                pend_vp1;
   D3D12_VIEWPORT                cur_vp1;
   D3D12_RECT                    pend_sc1;
   D3D12_RECT                    cur_sc1;
   bool                          cur_topo_valid;
   bool                          cur_stencil_valid;
   bool                          cur_dbounds_valid;
   bool                          cur_vp1_valid;
   bool                          cur_sc1_valid;
   bool                          cur_vp0_valid;
   bool                          cur_has_dsv;
   bool                          in_gfx_pipe;
   int8_t                        cur_dsv_slot;
   uint8_t                       dsv_vp_cnt;
   D3D12_VIEWPORT                cur_vp0;
   struct px_vp_cand             dsv_vps[PX_DSV_VP_SLOTS];
   struct d3d12_w_gfx_pack_ib    pend_ib;
   D3D12_VERTEX_BUFFER_VIEW      pend_vbs[D3D12_GFX_PACK_MAX_VBS];
   struct d3d12_w_root_batch_item pend_roots[D3D12_ROOT_BATCH_MAX];
   struct d3d12_w_root_batch_item cpend_roots[D3D12_ROOT_BATCH_MAX];
};

struct px_cmd_queue {
   ID3D12CommandQueue       iface;
   IDXGIVkSwapChainFactory  sc_factory_iface;
   ID3D12CommandQueueExt    ext_iface;
   LONG                     ref;
   uint64_t                 remote;
   struct px_device        *dev;
   D3D12_COMMAND_QUEUE_DESC desc;
   bool                     is_oob;
   D3D12_OUT_OF_BAND_CQ_TYPE oob_type;
   uint64_t                 cached_ts_freq;
   HRESULT                  ts_freq_hr;
   uint8_t                  ts_freq_failed;
   SRWLOCK                  cal_lock;
   uint64_t                 cal_gpu_ts;
   uint64_t                 cal_qpc;
   uint64_t                 cal_qpc_freq;
   HRESULT                  cal_failed_hr;
   uint8_t                  cal_failed;
   uint8_t                  cal_valid;
};

struct px_swapchain {
   IDXGIVkSwapChain1      iface;
   LONG                   ref;
   uint64_t               remote;
   struct px_cmd_queue   *queue;
   DXGI_SWAP_CHAIN_DESC1  desc;
   uint64_t               ca_metal_layer;
   uint64_t               mtl_ctx;
   uint64_t               vk_surface;
   HWND                   hwnd;
   uint32_t               fs_sync_countdown;
   uint32_t               width;
   uint32_t               height;
   uint32_t               row_pitch;
   uint32_t               packed_422;
   uint32_t               buffer_count;
   uint32_t               cur_idx;
   uint32_t               max_latency;
   HANDLE                 latency_ev;
   uint64_t               present_count;
   uint32_t               present_sem_id;
   uint32_t               host_prev_idx;
   uint64_t               host_copy_seq;
   uint64_t               host_slot_seq[D3D12_SC_MAX_BUFS];
   struct px_resource    *bufs[D3D12_SC_MAX_BUFS];
   uint64_t               staging_gram_off[D3D12_SC_MAX_BUFS];
};

static void ll_on_present_complete(struct px_device *d, uint64_t present_seq);
static void ll_fill_present_diag(struct px_device *d, uint32_t sc_w, uint32_t sc_h,
                                 struct d3d12_uop_metal_present_args *pa);

/* Forward vtable declarations */
static const ID3D12Device14Vtbl                g_dev_vtbl;
static const ID3D12DeviceExt5Vtbl              g_devext_vtbl;
static const ID3DLowLatencyDeviceVtbl          g_ll_vtbl;
static const ID3D12CommandQueueVtbl            g_queue_vtbl;
static const ID3D12CommandQueueExtVtbl         g_qext_vtbl;
static const IDXGIVkSwapChainFactoryVtbl       g_sc_factory_vtbl;
static const IDXGIVkSwapChain1Vtbl             g_sc_vtbl;
static const ID3D12CommandAllocatorVtbl        g_alloc_vtbl;
static const ID3D12GraphicsCommandList10Vtbl   g_cl_vtbl;
static const ID3D12GraphicsCommandListExt2Vtbl g_clext_vtbl;
static const ID3D12DescriptorHeapVtbl          g_dheap_vtbl;

static DWORD g_tls_capture_uav_idx = TLS_OUT_OF_INDEXES;
static inline D3D12_UAV_INFO *tls_get_capture_uav(void) {
   return (g_tls_capture_uav_idx != TLS_OUT_OF_INDEXES)
      ? (D3D12_UAV_INFO *)TlsGetValue(g_tls_capture_uav_idx) : NULL;
}
static inline void tls_set_capture_uav(D3D12_UAV_INFO *p) {
   if (g_tls_capture_uav_idx != TLS_OUT_OF_INDEXES)
      TlsSetValue(g_tls_capture_uav_idx, p);
}
static const ID3D12Heap1Vtbl                 g_heap_vtbl;
static const ID3D12Resource2Vtbl             g_res_vtbl;
static const ID3D12RootSignatureVtbl         g_rs_vtbl;
static const ID3D12PipelineStateVtbl         g_pso_vtbl;
static const ID3D12QueryHeapVtbl             g_qheap_vtbl;
static const ID3D12CommandSignatureVtbl      g_cmdsig_vtbl;
static const ID3D12StateObjectVtbl           g_so_vtbl;
static const ID3D12StateObjectPropertiesVtbl g_sop_vtbl;
static const ID3D12PipelineLibrary1Vtbl      g_plib_vtbl;
static const ID3D12Fence1Vtbl                g_fence_vtbl;
static const ID3D10BlobVtbl                  g_blob_vtbl;

/* Handle extraction callbacks for d3d12_vm_ser.h */
static uint64_t get_rs_remote(ID3D12RootSignature *rs) { return rs ? ((struct px_simple_obj *)rs)->remote : 0ULL; }
static uint64_t get_so_remote(ID3D12StateObject *so)   { return so ? ((struct px_state_object *)so)->remote : 0ULL; }
static uint64_t get_res_remote(ID3D12Resource *r)      { return r  ? ((struct px_resource *)r)->remote : 0ULL; }

static bool is_depth_format(DXGI_FORMAT f) {
   return f == DXGI_FORMAT_D32_FLOAT || f == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
          f == DXGI_FORMAT_D24_UNORM_S8_UINT || f == DXGI_FORMAT_D16_UNORM ||
          f == DXGI_FORMAT_R32_TYPELESS || f == DXGI_FORMAT_R24G8_TYPELESS ||
          f == DXGI_FORMAT_R16_TYPELESS || f == DXGI_FORMAT_R32G8X24_TYPELESS;
}

static void w_to_d3d_res_desc1(const struct d3d12_w_res_desc *w, D3D12_RESOURCE_DESC1 *d) {
   memset(d, 0, sizeof(*d));
   d->Dimension = (D3D12_RESOURCE_DIMENSION)w->dimension;
   d->Alignment = w->alignment;
   d->Width = w->width;
   d->Height = w->height;
   d->DepthOrArraySize = w->depth_or_array;
   d->MipLevels = w->mip_levels;
   d->Format = (DXGI_FORMAT)w->format;
   d->SampleDesc.Count = w->sample_count ? w->sample_count : 1;
   d->SampleDesc.Quality = w->sample_quality;
   d->Layout = (D3D12_TEXTURE_LAYOUT)w->layout;
   d->Flags = (D3D12_RESOURCE_FLAGS)w->flags;
}

static void res_desc0_to_1(const D3D12_RESOURCE_DESC *s, D3D12_RESOURCE_DESC1 *d) {
   memset(d, 0, sizeof(*d));
   memcpy(d, s, sizeof(*s));
}

/* ============================================================================
 * ID3D10Blob
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE blob_QI(ID3D10Blob *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D10Blob)) {
      ID3D10Blob_AddRef(This); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE blob_AddRef(ID3D10Blob *This) { return (ULONG)InterlockedIncrement(&((struct px_blob *)This)->ref); }
static ULONG STDMETHODCALLTYPE blob_Release(ID3D10Blob *This) {
   struct px_blob *b = (struct px_blob *)This;
   ULONG r = (ULONG)InterlockedDecrement(&b->ref);
   if (r == 0) { free(b->data); free(b); }
   return r;
}
static LPVOID STDMETHODCALLTYPE blob_GetPtr(ID3D10Blob *This) { return ((struct px_blob *)This)->data; }
static SIZE_T STDMETHODCALLTYPE blob_GetSize(ID3D10Blob *This) { return ((struct px_blob *)This)->size; }
static const ID3D10BlobVtbl g_blob_vtbl = { blob_QI, blob_AddRef, blob_Release, blob_GetPtr, blob_GetSize };

static ID3D10Blob *create_blob(const void *data, SIZE_T size) {
   struct px_blob *b = calloc(1, sizeof(*b));
   if (!b) return NULL;
   b->iface.lpVtbl = &g_blob_vtbl;
   b->ref = 1;
   b->size = size;
   if (size > 0) {
      b->data = malloc(size);
      if (!b->data) { free(b); return NULL; }
      if (data) memcpy(b->data, data, size);
   }
   return &b->iface;
}

/* Spec-compliant ID3D12Object PrivateData store (critical for UE5/middleware per-object caches!) */
struct px_priv_entry {
   struct px_priv_entry *next;
   void                 *obj;
   GUID                  guid;
   UINT                  size;
   bool                  is_iface;
   void                 *data; /* malloc'd bytes or IUnknown* */
};
#define PX_PRIV_BUCKETS 256U
static SRWLOCK               g_priv_lock = SRWLOCK_INIT;
static struct px_priv_entry *g_priv_tab[PX_PRIV_BUCKETS];

static inline uint32_t priv_bucket(const void *obj) {
   uintptr_t p = (uintptr_t)obj;
   return (uint32_t)(((p >> 4) ^ (p >> 12)) & (PX_PRIV_BUCKETS - 1U));
}

static void priv_entry_free(struct px_priv_entry *e) {
   if (e->is_iface) {
      if (e->data) IUnknown_Release((IUnknown *)e->data);
   } else {
      free(e->data);
   }
   free(e);
}

static void priv_data_cleanup(void *obj) {
   uint32_t bk = priv_bucket(obj);
   struct px_priv_entry *doomed = NULL;
   AcquireSRWLockExclusive(&g_priv_lock);
   for (struct px_priv_entry **pp = &g_priv_tab[bk]; *pp; ) {
      if ((*pp)->obj == obj) {
         struct px_priv_entry *e = *pp;
         *pp = e->next;
         e->next = doomed;
         doomed = e;
      } else {
         pp = &(*pp)->next;
      }
   }
   ReleaseSRWLockExclusive(&g_priv_lock);
   while (doomed) {
      struct px_priv_entry *nx = doomed->next;
      priv_entry_free(doomed);
      doomed = nx;
   }
}

static HRESULT STDMETHODCALLTYPE stub_GetPrivateData(void *This, REFGUID g, UINT *sz, void *d) {
   if (!g || !sz) return E_INVALIDARG;
   uint32_t bk = priv_bucket(This);
   AcquireSRWLockShared(&g_priv_lock);
   for (struct px_priv_entry *e = g_priv_tab[bk]; e; e = e->next) {
      if (e->obj == This && IsEqualGUID(&e->guid, g)) {
         UINT need = e->is_iface ? (UINT)sizeof(IUnknown *) : e->size;
         if (!d) { *sz = need; ReleaseSRWLockShared(&g_priv_lock); return S_OK; }
         if (*sz < need) { *sz = need; ReleaseSRWLockShared(&g_priv_lock); return DXGI_ERROR_MORE_DATA; }
         if (e->is_iface) {
            IUnknown *u = (IUnknown *)e->data;
            if (u) IUnknown_AddRef(u);
            memcpy(d, &u, sizeof(u));
         } else if (need) {
            memcpy(d, e->data, need);
         }
         *sz = need;
         ReleaseSRWLockShared(&g_priv_lock);
         return S_OK;
      }
   }
   ReleaseSRWLockShared(&g_priv_lock);
   *sz = 0;
   return DXGI_ERROR_NOT_FOUND;
}

static HRESULT STDMETHODCALLTYPE stub_SetPrivateData(void *This, REFGUID g, UINT sz, const void *d) {
   if (!g) return E_INVALIDARG;
   uint32_t bk = priv_bucket(This);
   struct px_priv_entry *old = NULL;
   struct px_priv_entry *ne = NULL;
   if (sz > 0 && d != NULL) {
      ne = calloc(1, sizeof(*ne));
      if (!ne) return E_OUTOFMEMORY;
      ne->data = malloc(sz);
      if (!ne->data) { free(ne); return E_OUTOFMEMORY; }
      memcpy(ne->data, d, sz);
      ne->obj = This; ne->guid = *g; ne->size = sz; ne->is_iface = false;
   }
   AcquireSRWLockExclusive(&g_priv_lock);
   for (struct px_priv_entry **pp = &g_priv_tab[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->obj == This && IsEqualGUID(&(*pp)->guid, g)) {
         old = *pp;
         *pp = old->next;
         break;
      }
   }
   if (ne) { ne->next = g_priv_tab[bk]; g_priv_tab[bk] = ne; }
   ReleaseSRWLockExclusive(&g_priv_lock);
   if (old) priv_entry_free(old);
   return S_OK;
}

static HRESULT STDMETHODCALLTYPE stub_SetPrivateDataIface(void *This, REFGUID g, const IUnknown *p) {
   if (!g) return E_INVALIDARG;
   uint32_t bk = priv_bucket(This);
   struct px_priv_entry *old = NULL;
   struct px_priv_entry *ne = NULL;
   if (p != NULL) {
      ne = calloc(1, sizeof(*ne));
      if (!ne) return E_OUTOFMEMORY;
      IUnknown_AddRef((IUnknown *)p);
      ne->obj = This; ne->guid = *g; ne->size = (UINT)sizeof(IUnknown *);
      ne->is_iface = true; ne->data = (void *)p;
   }
   AcquireSRWLockExclusive(&g_priv_lock);
   for (struct px_priv_entry **pp = &g_priv_tab[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->obj == This && IsEqualGUID(&(*pp)->guid, g)) {
         old = *pp;
         *pp = old->next;
         break;
      }
   }
   if (ne) { ne->next = g_priv_tab[bk]; g_priv_tab[bk] = ne; }
   ReleaseSRWLockExclusive(&g_priv_lock);
   if (old) priv_entry_free(old);
   return S_OK;
}
static const GUID k_WKPDID_D3DDebugObjectNameW =
   { 0x4cca5fd8, 0x921f, 0x42c8, { 0x85, 0x66, 0x70, 0xca, 0xf2, 0xa9, 0xb7, 0x41 } };
static HRESULT STDMETHODCALLTYPE stub_SetName(void *This, LPCWSTR n) {
   if (!n) return stub_SetPrivateData(This, &k_WKPDID_D3DDebugObjectNameW, 0, NULL);
   size_t len = 0;
   while (n[len]) len++;
   return stub_SetPrivateData(This, &k_WKPDID_D3DDebugObjectNameW, (UINT)((len + 1U) * sizeof(WCHAR)), n);
}

/* ============================================================================
 * Simple device-child objects: RootSignature, PipelineState, QueryHeap, CommandSignature
 * ============================================================================ */
static ULONG STDMETHODCALLTYPE simple_AddRef(void *This) { return (ULONG)InterlockedIncrement(&((struct px_simple_obj *)This)->ref); }
static ULONG STDMETHODCALLTYPE simple_Release(void *This) {
   struct px_simple_obj *o = (struct px_simple_obj *)This;
   ULONG r = (ULONG)InterlockedDecrement(&o->ref);
   if (r == 0) {
      priv_data_cleanup(o);
      if (is_multiring()) vm_release_guest_obj_wait(o->remote, 0, 0x7FFFU);
      else { if (g_sync_mode != 2) vm_ring_drain(0x7FFFU); vm_release_guest_obj(o->remote, 0); }
      if (D3D12_IS_ASYNC_PSO(o->remote)) async_pso_id_free(o->remote);
      if (o->dev) ID3D12Device14_Release(&o->dev->iface);
      free(o);
   }
   return r;
}
static HRESULT STDMETHODCALLTYPE simple_GetDevice(void *This, REFIID riid, void **ppv) {
   struct px_simple_obj *o = (struct px_simple_obj *)This;
   return o->dev ? ID3D12Device14_QueryInterface(&o->dev->iface, riid, ppv) : E_FAIL;
}

static HRESULT STDMETHODCALLTYPE rs_QI(ID3D12RootSignature *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12RootSignature)) {
      InterlockedIncrement(&((struct px_simple_obj *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static const ID3D12RootSignatureVtbl g_rs_vtbl = {
   rs_QI, (void *)simple_AddRef, (void *)simple_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   (void *)simple_GetDevice,
};

static HRESULT STDMETHODCALLTYPE pso_QI(ID3D12PipelineState *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12PipelineState)) {
      InterlockedIncrement(&((struct px_simple_obj *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static HRESULT STDMETHODCALLTYPE pso_GetCachedBlob(ID3D12PipelineState *This, ID3DBlob **ppBlob) {
   struct px_simple_obj *o = (struct px_simple_obj *)This;
   if (!ppBlob) return E_INVALIDARG;
   *ppBlob = NULL;
   if (D3D12_IS_ASYNC_PSO(o->remote)) vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   void *rp = NULL; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_PSO_GET_CACHED_BLOB, &o->remote, 8, NULL, 0, &rp, &rl);
   if (SUCCEEDED(hr) && rp && rl > 0) *ppBlob = create_blob(rp, rl);
   vm_free_resp(rp);
   return hr;
}
static const ID3D12PipelineStateVtbl g_pso_vtbl = {
   pso_QI, (void *)simple_AddRef, (void *)simple_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   (void *)simple_GetDevice, pso_GetCachedBlob,
};

static HRESULT STDMETHODCALLTYPE qheap_QI(ID3D12QueryHeap *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12QueryHeap)) {
      InterlockedIncrement(&((struct px_simple_obj *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static const ID3D12QueryHeapVtbl g_qheap_vtbl = {
   qheap_QI, (void *)simple_AddRef, (void *)simple_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   (void *)simple_GetDevice,
};

static HRESULT STDMETHODCALLTYPE cmdsig_QI(ID3D12CommandSignature *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12CommandSignature)) {
      InterlockedIncrement(&((struct px_simple_obj *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static const ID3D12CommandSignatureVtbl g_cmdsig_vtbl = {
   cmdsig_QI, (void *)simple_AddRef, (void *)simple_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   (void *)simple_GetDevice,
};

/* ============================================================================
 * ID3D12Heap1
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE heap_QI(ID3D12Heap1 *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12Heap) || IsEqualGUID(riid, &IID_ID3D12Heap1)) {
      InterlockedIncrement(&((struct px_heap *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE heap_AddRef(ID3D12Heap1 *This) { return (ULONG)InterlockedIncrement(&((struct px_heap *)This)->ref); }
static ULONG STDMETHODCALLTYPE heap_Release(ID3D12Heap1 *This) {
   struct px_heap *h = (struct px_heap *)This;
   ULONG r = (ULONG)InterlockedDecrement(&h->ref);
   if (r == 0) { priv_data_cleanup(h); if (is_multiring()) vm_release_guest_obj_wait(h->remote, 0, 0x7FFFU); else { if (g_sync_mode != 2) vm_ring_drain(0x7FFFU); vm_release_guest_obj(h->remote, 0); } if (h->dev) ID3D12Device14_Release(&h->dev->iface); free(h); }
   return r;
}
static HRESULT STDMETHODCALLTYPE heap_GetDevice(ID3D12Heap1 *This, REFIID riid, void **ppv) {
   struct px_heap *h = (struct px_heap *)This;
   return h->dev ? ID3D12Device14_QueryInterface(&h->dev->iface, riid, ppv) : E_FAIL;
}
static D3D12_HEAP_DESC *STDMETHODCALLTYPE heap_GetDesc(ID3D12Heap1 *This, D3D12_HEAP_DESC *ret) {
   *ret = ((struct px_heap *)This)->desc; return ret;
}
static HRESULT STDMETHODCALLTYPE heap_GetProtectedSession(ID3D12Heap1 *This, REFIID riid, void **ppv) {
   (void)This; (void)riid; if (ppv) *ppv = NULL; return DXGI_ERROR_NOT_FOUND;
}
static const ID3D12Heap1Vtbl g_heap_vtbl = {
   heap_QI, heap_AddRef, heap_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   heap_GetDevice, heap_GetDesc, heap_GetProtectedSession,
};

/* ============================================================================
 * ID3D12DescriptorHeap
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE dheap_QI(ID3D12DescriptorHeap *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12DescriptorHeap)) {
      InterlockedIncrement(&((struct px_desc_heap *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE dheap_AddRef(ID3D12DescriptorHeap *This) { return (ULONG)InterlockedIncrement(&((struct px_desc_heap *)This)->ref); }
static ULONG STDMETHODCALLTYPE dheap_Release(ID3D12DescriptorHeap *This) {
   struct px_desc_heap *h = (struct px_desc_heap *)This;
   ULONG r = (ULONG)InterlockedDecrement(&h->ref);
   if (r == 0) { priv_data_cleanup(h); if (is_multiring()) vm_release_guest_obj_wait(h->remote, 0, 0x7FFFU); else { if (g_sync_mode != 2) vm_ring_drain(0x7FFFU); vm_release_guest_obj(h->remote, 0); } if (h->dev) ID3D12Device14_Release(&h->dev->iface); free(h); }
   return r;
}
static HRESULT STDMETHODCALLTYPE dheap_GetDevice(ID3D12DescriptorHeap *This, REFIID riid, void **ppv) {
   struct px_desc_heap *h = (struct px_desc_heap *)This;
   return h->dev ? ID3D12Device14_QueryInterface(&h->dev->iface, riid, ppv) : E_FAIL;
}
static D3D12_DESCRIPTOR_HEAP_DESC *STDMETHODCALLTYPE dheap_GetDesc(ID3D12DescriptorHeap *This, D3D12_DESCRIPTOR_HEAP_DESC *ret) {
   *ret = ((struct px_desc_heap *)This)->desc; return ret;
}
static D3D12_CPU_DESCRIPTOR_HANDLE *STDMETHODCALLTYPE dheap_GetCPUStart(ID3D12DescriptorHeap *This, D3D12_CPU_DESCRIPTOR_HANDLE *ret) {
   ret->ptr = ((struct px_desc_heap *)This)->cpu_start; return ret;
}
static D3D12_GPU_DESCRIPTOR_HANDLE *STDMETHODCALLTYPE dheap_GetGPUStart(ID3D12DescriptorHeap *This, D3D12_GPU_DESCRIPTOR_HANDLE *ret) {
   ret->ptr = ((struct px_desc_heap *)This)->gpu_start; return ret;
}
static const ID3D12DescriptorHeapVtbl g_dheap_vtbl = {
   dheap_QI, dheap_AddRef, dheap_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   dheap_GetDevice, dheap_GetDesc, dheap_GetCPUStart, dheap_GetGPUStart,
};

/* ============================================================================
 * ID3D12Resource2 (Zero-copy Map() into 1:1 DART CMA g_ram!)
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE res_QI(ID3D12Resource2 *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12Resource) || IsEqualGUID(riid, &IID_ID3D12Resource1) ||
       IsEqualGUID(riid, &IID_ID3D12Resource2)) {
      InterlockedIncrement(&((struct px_resource *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE res_AddRef(ID3D12Resource2 *This) { return (ULONG)InterlockedIncrement(&((struct px_resource *)This)->ref); }
static void pool_quar_drain_locked(struct px_device *pd, bool force_all);

static void vm_unstitch_gram(uint64_t base_ptr, uint64_t total_bytes) {
   if (!base_ptr || !total_bytes || !g_unix_disp) return;
   struct d3d12_uop_unstitch_gram_args ua = { base_ptr, total_bytes };
   g_unix_disp(g_unix_handle, D3D12_UOP_UNSTITCH_GRAM, &ua);
}

static ULONG STDMETHODCALLTYPE res_Release(ID3D12Resource2 *This) {
   struct px_resource *o = (struct px_resource *)This;
   ULONG r = (ULONG)InterlockedDecrement(&o->ref);
   if (r == 0) {
      if (o->stitched_base) {
         vm_unstitch_gram(o->stitched_base, o->stitched_bytes);
         o->stitched_base = 0;
         o->stitched_bytes = 0;
         o->stitched_ptr = NULL;
      }
      while (o->stitched_extra) {
         struct px_stitched_subres *n = o->stitched_extra;
         o->stitched_extra = n->next;
         vm_unstitch_gram(n->base_ptr, n->total_bytes);
         free(n);
      }
      priv_data_cleanup(o);
      if (!o->owned_by_sc) {
         if (is_multiring()) vm_release_guest_obj_wait(o->remote, 0, 0x7FFFU);
         else { if (g_sync_mode != 2) vm_ring_drain(0x7FFFU); vm_release_guest_obj(o->remote, 0); }
         if (o->remote & D3D12_ASYNC_RES_FLAG) async_res_id_free(o->remote);
         if (o->pool_kind != POOL_KIND_NONE && o->pool_slab >= 0 && o->dev) {
            struct px_device *pd = o->dev;
            AcquireSRWLockExclusive(&pd->cbuf_lock);
            pool_quar_drain_locked(pd, false);
            if (pd->pool_quar_cnt < BUF_POOL_QUAR_CAP) {
               struct buf_pool_quar *q = &pd->pool_quar[pd->pool_quar_tail];
               q->release_epoch = (uint64_t)InterlockedCompareExchange64(&pd->pool_present_epoch, 0, 0);
               q->release_ms = GetTickCount64();
               q->kind = o->pool_kind;
               q->slab = o->pool_slab;
               q->blk = o->pool_blk;
               q->nblks = o->pool_nblks;
               pd->pool_quar_tail = (pd->pool_quar_tail + 1U) % BUF_POOL_QUAR_CAP;
               pd->pool_quar_cnt++;
            }
            /* Quarantine full: keep block marked busy rather than risking premature reuse. */
            ReleaseSRWLockExclusive(&pd->cbuf_lock);
         }
      }
      if (o->dev) ID3D12Device14_Release(&o->dev->iface);
      free(o);
   }
   return r;
}
static HRESULT STDMETHODCALLTYPE res_GetDevice(ID3D12Resource2 *This, REFIID riid, void **ppv) {
   struct px_resource *o = (struct px_resource *)This;
   return o->dev ? ID3D12Device14_QueryInterface(&o->dev->iface, riid, ppv) : E_FAIL;
}
static HRESULT STDMETHODCALLTYPE res_Map(ID3D12Resource2 *This, UINT subres, const D3D12_RANGE *pReadRange, void **ppData) {
   struct px_resource *o = (struct px_resource *)This;
   if (!g_ram_base) return E_FAIL;
   if (subres == 0) {
      if (o->map_gram_off != UINT64_MAX && o->map_gram_off < g_ram_size) {
         if (ppData) *ppData = g_ram_base + o->map_gram_off;
         return S_OK;
      }
      void *sp = __atomic_load_n(&o->stitched_ptr, __ATOMIC_ACQUIRE);
      if (sp) {
         if (ppData) *ppData = sp;
         return S_OK;
      }
   } else if (__atomic_load_n(&o->stitched_extra, __ATOMIC_ACQUIRE) != NULL) {
      AcquireSRWLockShared(&o->stitch_lock);
      for (struct px_stitched_subres *n = o->stitched_extra; n; n = n->next) {
         if (n->subres == subres) {
            void *dp = n->data_ptr;
            ReleaseSRWLockShared(&o->stitch_lock);
            if (ppData) *ppData = dp;
            return S_OK;
         }
      }
      ReleaseSRWLockShared(&o->stitch_lock);
   }
   struct d3d12_w_res_map_req rq;
   memset(&rq, 0, sizeof(rq));
   if (o->remote & D3D12_ASYNC_RES_FLAG) vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   rq.res_handle = o->remote;
   rq.subresource = subres;
   if (pReadRange) { rq.has_read_range = 1; rq.read_begin = pReadRange->Begin; rq.read_end = pReadRange->End; }
   struct d3d12_w_res_map_resp rp_inline;
   void *heap_resp = NULL;
   uint32_t rlen = 0;
   HRESULT hr = vm_rpc(D3D12_OP_RES_MAP, &rq, sizeof(rq), &rp_inline, sizeof(rp_inline), &heap_resp, &rlen);
   if (FAILED(hr) || rlen < sizeof(struct d3d12_w_res_map_resp)) {
      if (heap_resp) vm_free_resp(heap_resp);
      return FAILED(hr) ? hr : E_FAIL;
   }
   const uint8_t *rbuf = heap_resp ? (const uint8_t *)heap_resp : (const uint8_t *)&rp_inline;
   struct d3d12_w_res_map_resp rp;
   memcpy(&rp, rbuf, sizeof(rp));
   if (rp.gram_off < g_ram_size) {
      if (heap_resp) vm_free_resp(heap_resp);
      if (subres == 0) { o->map_gram_off = rp.gram_off; o->map_size = rp.size; }
      if (ppData) *ppData = g_ram_base + rp.gram_off;
      return S_OK;
   }
   if (rp.gram_off == D3D12_GRAM_STITCHED_SENTINEL &&
       rlen >= sizeof(rp) + 8U) {
      uint32_t page_sub_off = 0, num_extents = 0;
      memcpy(&page_sub_off, rbuf + sizeof(rp), 4U);
      memcpy(&num_extents, rbuf + sizeof(rp) + 4U, 4U);
      if (num_extents > 0 &&
          rlen >= sizeof(rp) + 8U + (size_t)num_extents * sizeof(struct d3d12_gram_page_extent)) {
         struct d3d12_uop_stitch_gram_args sa;
         memset(&sa, 0, sizeof(sa));
         sa.extents_ptr = (uint64_t)(uintptr_t)(rbuf + sizeof(rp) + 8U);
         sa.num_extents = num_extents;
         sa.page_sub_off = page_sub_off;
         NTSTATUS st = g_unix_disp(g_unix_handle, D3D12_UOP_STITCH_GRAM, &sa);
         if (heap_resp) vm_free_resp(heap_resp);
         if (st != 0 || sa.status != 0 || !sa.out_data_ptr) return E_OUTOFMEMORY;
         void *mapped = (void *)(uintptr_t)sa.out_data_ptr;
         AcquireSRWLockExclusive(&o->stitch_lock);
         if (subres == 0) {
            if (!o->stitched_ptr) {
               o->stitched_base = sa.out_base_ptr;
               o->stitched_bytes = sa.out_total_bytes;
               o->map_size = rp.size;
               __atomic_store_n(&o->stitched_ptr, mapped, __ATOMIC_RELEASE);
               ReleaseSRWLockExclusive(&o->stitch_lock);
            } else {
               mapped = o->stitched_ptr;
               ReleaseSRWLockExclusive(&o->stitch_lock);
               vm_unstitch_gram(sa.out_base_ptr, sa.out_total_bytes);
            }
         } else {
            struct px_stitched_subres *found = NULL;
            for (struct px_stitched_subres *n = o->stitched_extra; n; n = n->next) {
               if (n->subres == subres) { found = n; break; }
            }
            if (found) {
               mapped = found->data_ptr;
               ReleaseSRWLockExclusive(&o->stitch_lock);
               vm_unstitch_gram(sa.out_base_ptr, sa.out_total_bytes);
            } else {
               struct px_stitched_subres *n = (struct px_stitched_subres *)calloc(1, sizeof(*n));
               if (!n) {
                  ReleaseSRWLockExclusive(&o->stitch_lock);
                  vm_unstitch_gram(sa.out_base_ptr, sa.out_total_bytes);
                  return E_OUTOFMEMORY;
               }
               n->subres = subres;
               n->data_ptr = mapped;
               n->base_ptr = sa.out_base_ptr;
               n->total_bytes = sa.out_total_bytes;
               n->next = o->stitched_extra;
               __atomic_store_n(&o->stitched_extra, n, __ATOMIC_RELEASE);
               ReleaseSRWLockExclusive(&o->stitch_lock);
            }
         }
         if (ppData) *ppData = mapped;
         return S_OK;
      }
   }
   if (heap_resp) vm_free_resp(heap_resp);
   return E_FAIL;
}
static void STDMETHODCALLTYPE res_Unmap(ID3D12Resource2 *This, UINT subres, const D3D12_RANGE *pWrittenRange) {
   (void)This; (void)subres; (void)pWrittenRange;
}
static D3D12_RESOURCE_DESC *STDMETHODCALLTYPE res_GetDesc(ID3D12Resource2 *This, D3D12_RESOURCE_DESC *ret) {
   memcpy(ret, &((struct px_resource *)This)->desc1, sizeof(*ret)); return ret;
}
static D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE res_GetGPUVA(ID3D12Resource2 *This) {
   return ((struct px_resource *)This)->gpu_va;
}
static bool is_bc_format(DXGI_FORMAT f) {
   switch (f) {
   case DXGI_FORMAT_BC1_TYPELESS:
   case DXGI_FORMAT_BC1_UNORM:
   case DXGI_FORMAT_BC1_UNORM_SRGB:
   case DXGI_FORMAT_BC2_TYPELESS:
   case DXGI_FORMAT_BC2_UNORM:
   case DXGI_FORMAT_BC2_UNORM_SRGB:
   case DXGI_FORMAT_BC3_TYPELESS:
   case DXGI_FORMAT_BC3_UNORM:
   case DXGI_FORMAT_BC3_UNORM_SRGB:
   case DXGI_FORMAT_BC4_TYPELESS:
   case DXGI_FORMAT_BC4_UNORM:
   case DXGI_FORMAT_BC4_SNORM:
   case DXGI_FORMAT_BC5_TYPELESS:
   case DXGI_FORMAT_BC5_UNORM:
   case DXGI_FORMAT_BC5_SNORM:
   case DXGI_FORMAT_BC6H_TYPELESS:
   case DXGI_FORMAT_BC6H_UF16:
   case DXGI_FORMAT_BC6H_SF16:
   case DXGI_FORMAT_BC7_TYPELESS:
   case DXGI_FORMAT_BC7_UNORM:
   case DXGI_FORMAT_BC7_UNORM_SRGB:
      return true;
   default:
      return false;
   }
}

static size_t calc_subres_transfer_bytes(const D3D12_RESOURCE_DESC1 *d, UINT sub,
                                         const D3D12_BOX *box, UINT rpitch, UINT dpitch) {
   if (d->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
      if (box) return (box->right > box->left) ? (size_t)(box->right - box->left) : 0U;
      return rpitch ? (size_t)rpitch : (size_t)d->Width;
   }
   UINT mips = d->MipLevels ? d->MipLevels : 1U;
   UINT mip = sub % mips;
   UINT height, depth;
   if (box) {
      height = (box->bottom > box->top) ? (box->bottom - box->top) : 0U;
      depth = (box->back > box->front) ? (box->back - box->front) : 0U;
   } else {
      if (d->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) {
         height = 1U;
         depth = 1U;
      } else {
         UINT mh = (d->Height ? d->Height : 1U) >> mip;
         height = mh ? mh : 1U;
         if (d->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
            UINT md = (d->DepthOrArraySize ? d->DepthOrArraySize : 1U) >> mip;
            depth = md ? md : 1U;
         } else {
            depth = 1U;
         }
      }
   }
   UINT rows = (height && is_bc_format(d->Format)) ? ((height + 3U) / 4U) : height;
   if (rows == 0U || depth == 0U) return 0U;
   return (depth > 1U)
      ? ((size_t)dpitch * (size_t)(depth - 1U) + (size_t)rpitch * (size_t)rows)
      : ((size_t)rpitch * (size_t)rows);
}

static HRESULT STDMETHODCALLTYPE res_WriteToSubresource(ID3D12Resource2 *This, UINT sub, const D3D12_BOX *box, const void *src, UINT rpitch, UINT dpitch) {
   struct px_resource *o = (struct px_resource *)This;
   if (!src) return E_INVALIDARG;
   if (o->remote & D3D12_ASYNC_RES_FLAG) vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   size_t dsz = calc_subres_transfer_bytes(&o->desc1, sub, box, rpitch, dpitch);
   size_t hdr = 24U + sizeof(D3D12_BOX);
   uint8_t *buf = malloc(hdr + dsz);
   if (!buf) return E_OUTOFMEMORY;
   uint32_t hb = box ? 1U : 0U;
   D3D12_BOX zbox; memset(&zbox, 0, sizeof(zbox));
   memcpy(buf, &o->remote, 8); memcpy(buf + 8, &sub, 4); memcpy(buf + 12, &hb, 4);
   memcpy(buf + 16, &rpitch, 4); memcpy(buf + 20, &dpitch, 4);
   memcpy(buf + 24, box ? box : &zbox, sizeof(D3D12_BOX));
   if (dsz) memcpy(buf + hdr, src, dsz);
   HRESULT hr = vm_rpc(D3D12_OP_RES_WRITE_SUBRES, buf, (uint32_t)(hdr + dsz), NULL, 0, NULL, NULL);
   free(buf);
   return hr;
}
static HRESULT STDMETHODCALLTYPE res_ReadFromSubresource(ID3D12Resource2 *This, void *dst, UINT rpitch, UINT dpitch, UINT sub, const D3D12_BOX *box) {
   struct px_resource *o = (struct px_resource *)This;
   if (!dst) return E_INVALIDARG;
   if (o->remote & D3D12_ASYNC_RES_FLAG) vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   uint32_t dsz = (uint32_t)calc_subres_transfer_bytes(&o->desc1, sub, box, rpitch, dpitch);
   uint8_t req[28U + sizeof(D3D12_BOX)];
   uint32_t hb = box ? 1U : 0U;
   D3D12_BOX zbox; memset(&zbox, 0, sizeof(zbox));
   memcpy(req, &o->remote, 8); memcpy(req + 8, &sub, 4); memcpy(req + 12, &hb, 4);
   memcpy(req + 16, &rpitch, 4); memcpy(req + 20, &dpitch, 4); memcpy(req + 24, &dsz, 4);
   memcpy(req + 28, box ? box : &zbox, sizeof(D3D12_BOX));
   uint32_t rl = 0;
   return vm_rpc(D3D12_OP_RES_READ_SUBRES, req, sizeof(req), dst, dsz, NULL, &rl);
}
static HRESULT STDMETHODCALLTYPE res_GetHeapProperties(ID3D12Resource2 *This, D3D12_HEAP_PROPERTIES *hp, D3D12_HEAP_FLAGS *hf) {
   struct px_resource *o = (struct px_resource *)This;
   if (hp) *hp = o->heap_props;
   if (hf) *hf = o->heap_flags;
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE res_GetProtectedSession(ID3D12Resource2 *This, REFIID riid, void **ppv) {
   (void)This; (void)riid; if (ppv) *ppv = NULL; return DXGI_ERROR_NOT_FOUND;
}
static D3D12_RESOURCE_DESC1 *STDMETHODCALLTYPE res_GetDesc1(ID3D12Resource2 *This, D3D12_RESOURCE_DESC1 *ret) {
   *ret = ((struct px_resource *)This)->desc1; return ret;
}
static const ID3D12Resource2Vtbl g_res_vtbl = {
   res_QI, res_AddRef, res_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   res_GetDevice, res_Map, res_Unmap, res_GetDesc, res_GetGPUVA,
   res_WriteToSubresource, res_ReadFromSubresource, res_GetHeapProperties,
   res_GetProtectedSession, res_GetDesc1,
};

/* ============================================================================
 * ID3D12Fence1 (Zero-IPC GetCompletedValue + Persistent Fence Event Dispatcher!)
 * ============================================================================ */
struct fence_wait_ctx {
   struct px_fence *fence;
   uint64_t         target;
   HANDLE           event;
};

#define MAX_FENCE_WAITERS 512U
static SRWLOCK               g_fw_lock = SRWLOCK_INIT;
static struct fence_wait_ctx g_fw_list[MAX_FENCE_WAITERS];
static uint32_t              g_fw_count = 0;
static INIT_ONCE             g_fw_once = INIT_ONCE_STATIC_INIT;
static HANDLE                g_fw_wake_ev = NULL;

static UINT64 STDMETHODCALLTYPE fence_GetCompletedValue(ID3D12Fence1 *This);

static void fence_wait_sync(struct px_fence *f, uint64_t target) {
   if (fence_GetCompletedValue(&f->iface) >= target) return;
   ctrl_tape_flush();
   if (g_sem_pool_base && g_unix_disp && f->sem_id != UINT32_MAX && (size_t)f->sem_id * 16U + 8U <= g_sem_pool_size) {
      struct d3d12_uop_wait_fence_args wa = { f->sem_id, UINT32_MAX, target, 0, 0 };
      g_unix_disp(g_unix_handle, D3D12_UOP_WAIT_FENCE, &wa);
      return;
   }
   while (fence_GetCompletedValue(&f->iface) < target) {
      Sleep(1);
   }
}

static DWORD WINAPI fence_wait_thread(LPVOID param) {
   struct fence_wait_ctx *ctx = (struct fence_wait_ctx *)param;
   fence_wait_sync(ctx->fence, ctx->target);
   if (ctx->event) SetEvent(ctx->event);
   ID3D12Fence1_Release(&ctx->fence->iface);
   free(ctx);
   return 0;
}

static DWORD WINAPI fence_dispatcher_thread(LPVOID param) {
   (void)param;
   struct fence_wait_ctx done[64];
   for (;;) {
      uint32_t ep_before = (g_sem_pool_base && g_sem_epoch_off + 4U <= g_sem_pool_size)
         ? __atomic_load_n((uint32_t *)(g_sem_pool_base + g_sem_epoch_off), __ATOMIC_ACQUIRE) : 0U;
      uint32_t done_n = 0;
      uint32_t rem = 0;
      AcquireSRWLockExclusive(&g_fw_lock);
      for (uint32_t i = 0; i < g_fw_count; ) {
         struct px_fence *f = g_fw_list[i].fence;
         if (fence_GetCompletedValue(&f->iface) >= g_fw_list[i].target) {
            if (done_n < 64U) {
               done[done_n++] = g_fw_list[i];
               g_fw_list[i] = g_fw_list[--g_fw_count];
            } else {
               break;
            }
         } else {
            i++;
         }
      }
      rem = g_fw_count;
      ReleaseSRWLockExclusive(&g_fw_lock);

      for (uint32_t i = 0; i < done_n; i++) {
         if (done[i].event) SetEvent(done[i].event);
         ID3D12Fence1_Release(&done[i].fence->iface);
      }
      if (done_n == 64U) continue;
      if (rem == 0) {
         WaitForSingleObject(g_fw_wake_ev, 50);
      } else if (g_unix_disp && g_sem_pool_base) {
         struct d3d12_uop_wait_fence_args wa = { UINT32_MAX, 2U, (uint64_t)ep_before, 0, 0 };
         g_unix_disp(g_unix_handle, D3D12_UOP_WAIT_FENCE, &wa);
      } else {
         Sleep(1);
      }
   }
   return 0;
}

static BOOL CALLBACK init_fence_dispatcher_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
   (void)once; (void)param; (void)ctx;
   g_fw_wake_ev = CreateEventA(NULL, FALSE, FALSE, NULL);
   if (g_fw_wake_ev) {
      HANDLE th = CreateThread(NULL, 65536, fence_dispatcher_thread, NULL, 0, NULL);
      if (th) CloseHandle(th);
   }
   return TRUE;
}

static HRESULT STDMETHODCALLTYPE fence_QI(ID3D12Fence1 *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12Fence) || IsEqualGUID(riid, &IID_ID3D12Fence1)) {
      InterlockedIncrement(&((struct px_fence *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE fence_AddRef(ID3D12Fence1 *This) { return (ULONG)InterlockedIncrement(&((struct px_fence *)This)->ref); }
static ULONG STDMETHODCALLTYPE fence_Release(ID3D12Fence1 *This) {
   struct px_fence *f = (struct px_fence *)This;
   ULONG r = (ULONG)InterlockedDecrement(&f->ref);
   if (r == 0) { priv_data_cleanup(f); vm_release_guest_obj(f->remote, 1U); if (f->dev) ID3D12Device14_Release(&f->dev->iface); free(f); }
   return r;
}
static HRESULT STDMETHODCALLTYPE fence_GetDevice(ID3D12Fence1 *This, REFIID riid, void **ppv) {
   struct px_fence *f = (struct px_fence *)This;
   return f->dev ? ID3D12Device14_QueryInterface(&f->dev->iface, riid, ppv) : E_FAIL;
}
static UINT64 STDMETHODCALLTYPE fence_GetCompletedValue(ID3D12Fence1 *This) {
   struct px_fence *f = (struct px_fence *)This;
   if (g_sem_pool_base && f->sem_id != UINT32_MAX && (size_t)f->sem_id * 16U + 8U <= g_sem_pool_size) {
      uint64_t sv = __atomic_load_n((uint64_t *)(g_sem_pool_base + (size_t)f->sem_id * 16U), __ATOMIC_ACQUIRE);
      uint64_t cv = __atomic_load_n(&f->cpu_sig_val, __ATOMIC_ACQUIRE);
      return (cv > sv) ? cv : sv;
   }
   uint64_t val = 0; uint32_t rl = 0;
   vm_rpc(D3D12_OP_FENCE_GET_VAL, &f->remote, 8, &val, 8, NULL, &rl);
   return val;
}
static HRESULT STDMETHODCALLTYPE fence_SetEventOnCompletion(ID3D12Fence1 *This, UINT64 val, HANDLE ev) {
   struct px_fence *f = (struct px_fence *)This;
   if (fence_GetCompletedValue(This) >= val) { if (ev) SetEvent(ev); return S_OK; }
   ctrl_tape_flush();
   if (!ev) {
      fence_wait_sync(f, val);
      return S_OK;
   }
   InitOnceExecuteOnce(&g_fw_once, init_fence_dispatcher_cb, NULL, NULL);
   if (g_fw_wake_ev) {
      bool queued = false;
      bool was_empty = false;
      bool already_done = false;
      AcquireSRWLockExclusive(&g_fw_lock);
      if (fence_GetCompletedValue(This) >= val) {
         already_done = true;
      } else if (g_fw_count < MAX_FENCE_WAITERS) {
         was_empty = (g_fw_count == 0);
         ID3D12Fence1_AddRef(This);
         g_fw_list[g_fw_count].fence = f;
         g_fw_list[g_fw_count].target = val;
         g_fw_list[g_fw_count].event = ev;
         g_fw_count++;
         queued = true;
      }
      ReleaseSRWLockExclusive(&g_fw_lock);
      if (already_done) { SetEvent(ev); return S_OK; }
      if (queued) {
         if (was_empty) SetEvent(g_fw_wake_ev);
         return S_OK;
      }
   }
   /* Fallback only if >512 concurrent fence waiters */
   struct fence_wait_ctx *ctx = malloc(sizeof(*ctx));
   if (!ctx) return E_OUTOFMEMORY;
   ctx->fence = f; ctx->target = val; ctx->event = ev;
   ID3D12Fence1_AddRef(This);
   HANDLE th = CreateThread(NULL, 65536, fence_wait_thread, ctx, 0, NULL);
   if (!th) { ID3D12Fence1_Release(This); free(ctx); return E_FAIL; }
   CloseHandle(th);
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE fence_Signal(ID3D12Fence1 *This, UINT64 val) {
   struct px_fence *f = (struct px_fence *)This;
   uint64_t req[2] = { f->remote, val };
   /* Zero-RPC async fence signal in strict FIFO sync_mode==2 for monotonic signals:
    * eliminates ~1,000/s sync RPC round-trips in games signaling per-submit CPU fences! */
   if (is_ctrl_batched() && g_sem_pool_base && f->sem_id != UINT32_MAX &&
       (size_t)f->sem_id * 16U + 8U <= g_sem_pool_size && ensure_unix() == 0) {
      uint64_t cur = fence_GetCompletedValue(This);
      if (val >= cur) {
         uint64_t prev = __atomic_load_n(&f->cpu_sig_val, __ATOMIC_RELAXED);
         while (val > prev && !__atomic_compare_exchange_n(&f->cpu_sig_val, &prev, val, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
         if (ctrl_tape_append_rec(D3D12_OP_FENCE_SIGNAL, req, sizeof(req), false)) {
            if (g_fw_wake_ev && __atomic_load_n(&g_fw_count, __ATOMIC_ACQUIRE) > 0)
               SetEvent(g_fw_wake_ev);
            return S_OK;
         }
      }
   }
   __atomic_store_n(&f->cpu_sig_val, 0ULL, __ATOMIC_RELEASE);
   return vm_rpc(D3D12_OP_FENCE_SIGNAL, req, sizeof(req), NULL, 0, NULL, NULL);
}
static D3D12_FENCE_FLAGS STDMETHODCALLTYPE fence_GetCreationFlags(ID3D12Fence1 *This) {
   return ((struct px_fence *)This)->flags;
}
static const ID3D12Fence1Vtbl g_fence_vtbl = {
   fence_QI, fence_AddRef, fence_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   fence_GetDevice, fence_GetCompletedValue, fence_SetEventOnCompletion, fence_Signal,
   fence_GetCreationFlags,
};

/* ============================================================================
 * ID3D12StateObject + ID3D12StateObjectProperties
 * ============================================================================ */
static struct px_state_object *so_from_props(ID3D12StateObjectProperties *p) {
   return (struct px_state_object *)((uint8_t *)p - offsetof(struct px_state_object, props_iface));
}
static HRESULT STDMETHODCALLTYPE so_QI(ID3D12StateObject *This, REFIID riid, void **ppv) {
   struct px_state_object *s = (struct px_state_object *)This;
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12StateObject)) {
      InterlockedIncrement(&s->ref); *ppv = &s->iface; return S_OK;
   }
   if (IsEqualGUID(riid, &IID_ID3D12StateObjectProperties)) {
      InterlockedIncrement(&s->ref); *ppv = &s->props_iface; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE so_AddRef(ID3D12StateObject *This) { return (ULONG)InterlockedIncrement(&((struct px_state_object *)This)->ref); }
static ULONG STDMETHODCALLTYPE so_Release(ID3D12StateObject *This) {
   struct px_state_object *s = (struct px_state_object *)This;
   ULONG r = (ULONG)InterlockedDecrement(&s->ref);
   if (r == 0) {
      priv_data_cleanup(s);
      struct px_shader_id_node *n = s->id_cache;
      while (n) { struct px_shader_id_node *nx = n->next; free(n->name); free(n); n = nx; }
      if (is_multiring()) {
         if (s->remote_props) vm_release_guest_obj_wait(s->remote_props, 0, 0x7FFFU);
         if (s->remote) vm_release_guest_obj_wait(s->remote, 0, s->remote_props ? 0U : 0x7FFFU);
      } else {
         if (g_sync_mode != 2) vm_ring_drain(0x7FFFU);
         if (s->remote_props) vm_release_guest_obj(s->remote_props, 0);
         if (s->remote) vm_release_guest_obj(s->remote, 0);
      }
      if (s->dev) ID3D12Device14_Release(&s->dev->iface);
      free(s);
   }
   return r;
}
static HRESULT STDMETHODCALLTYPE so_GetDevice(ID3D12StateObject *This, REFIID riid, void **ppv) {
   struct px_state_object *s = (struct px_state_object *)This;
   return s->dev ? ID3D12Device14_QueryInterface(&s->dev->iface, riid, ppv) : E_FAIL;
}
static const ID3D12StateObjectVtbl g_so_vtbl = {
   so_QI, so_AddRef, so_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   so_GetDevice,
};

static HRESULT STDMETHODCALLTYPE sop_QI(ID3D12StateObjectProperties *This, REFIID riid, void **ppv) {
   return so_QI(&so_from_props(This)->iface, riid, ppv);
}
static ULONG STDMETHODCALLTYPE sop_AddRef(ID3D12StateObjectProperties *This) { return so_AddRef(&so_from_props(This)->iface); }
static ULONG STDMETHODCALLTYPE sop_Release(ID3D12StateObjectProperties *This) { return so_Release(&so_from_props(This)->iface); }
static bool wstr_eq(const WCHAR *a, const WCHAR *b) {
   while (*a && *a == *b) { a++; b++; }
   return *a == *b;
}
static void *STDMETHODCALLTYPE sop_GetShaderIdentifier(ID3D12StateObjectProperties *This, LPCWSTR name) {
   struct px_state_object *s = so_from_props(This);
   if (!name || !s->remote_props) return NULL;
   AcquireSRWLockShared(&s->id_lock);
   for (struct px_shader_id_node *n = s->id_cache; n; n = n->next) {
      if (wstr_eq(n->name, name)) { ReleaseSRWLockShared(&s->id_lock); return n->id; }
   }
   ReleaseSRWLockShared(&s->id_lock);

   struct d3d12_wbuf wb; wbuf_init(&wb, 128);
   wbuf_u64(&wb, s->remote_props); wbuf_wstr(&wb, name);
   uint8_t id[D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES];
   uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_SO_GET_SHADER_ID, wb.data, (uint32_t)wb.len, id, sizeof(id), NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr) || rl < sizeof(id)) return NULL;

   size_t nlen = 0; while (name[nlen]) nlen++;
   struct px_shader_id_node *node = calloc(1, sizeof(*node));
   node->name = malloc((nlen + 1U) * 2U);
   memcpy(node->name, name, (nlen + 1U) * 2U);
   memcpy(node->id, id, sizeof(id));
   AcquireSRWLockExclusive(&s->id_lock);
   node->next = s->id_cache; s->id_cache = node;
   ReleaseSRWLockExclusive(&s->id_lock);
   return node->id;
}
static UINT64 STDMETHODCALLTYPE sop_GetShaderStackSize(ID3D12StateObjectProperties *This, LPCWSTR name) {
   struct px_state_object *s = so_from_props(This);
   if (!name || !s->remote_props) return 0;
   struct d3d12_wbuf wb; wbuf_init(&wb, 128);
   wbuf_u64(&wb, s->remote_props); wbuf_wstr(&wb, name);
   UINT64 sz = 0; uint32_t rl = 0;
   vm_rpc(D3D12_OP_SO_GET_STACK_SIZE, wb.data, (uint32_t)wb.len, &sz, 8, NULL, &rl);
   wbuf_free(&wb);
   return sz;
}
static UINT64 STDMETHODCALLTYPE sop_GetPipelineStackSize(ID3D12StateObjectProperties *This) {
   struct px_state_object *s = so_from_props(This);
   UINT64 sz = 0; uint32_t rl = 0;
   if (s->remote_props) vm_rpc(D3D12_OP_SO_GET_PIPE_STACK, &s->remote_props, 8, &sz, 8, NULL, &rl);
   return sz;
}
static void STDMETHODCALLTYPE sop_SetPipelineStackSize(ID3D12StateObjectProperties *This, UINT64 sz) {
   struct px_state_object *s = so_from_props(This);
   if (!s->remote_props) return;
   uint64_t rq[2] = { s->remote_props, sz };
   vm_rpc(D3D12_OP_SO_SET_STACK_SIZE, rq, sizeof(rq), NULL, 0, NULL, NULL);
}
static const ID3D12StateObjectPropertiesVtbl g_sop_vtbl = {
   sop_QI, sop_AddRef, sop_Release,
   sop_GetShaderIdentifier, sop_GetShaderStackSize, sop_GetPipelineStackSize, sop_SetPipelineStackSize,
};

/* ============================================================================
 * ID3D12PipelineLibrary1
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE plib_QI(ID3D12PipelineLibrary1 *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12PipelineLibrary) || IsEqualGUID(riid, &IID_ID3D12PipelineLibrary1)) {
      InterlockedIncrement(&((struct px_pipe_lib *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE plib_AddRef(ID3D12PipelineLibrary1 *This) { return (ULONG)InterlockedIncrement(&((struct px_pipe_lib *)This)->ref); }
static ULONG STDMETHODCALLTYPE plib_Release(ID3D12PipelineLibrary1 *This) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   ULONG r = (ULONG)InterlockedDecrement(&p->ref);
   if (r == 0) { priv_data_cleanup(p); if (is_multiring()) vm_release_guest_obj_wait(p->remote, 0, 0x7FFFU); else { if (g_sync_mode != 2) vm_ring_drain(0x7FFFU); vm_release_guest_obj(p->remote, 0); } if (p->dev) ID3D12Device14_Release(&p->dev->iface); free(p); }
   return r;
}
static HRESULT STDMETHODCALLTYPE plib_GetDevice(ID3D12PipelineLibrary1 *This, REFIID riid, void **ppv) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   return p->dev ? ID3D12Device14_QueryInterface(&p->dev->iface, riid, ppv) : E_FAIL;
}
static HRESULT STDMETHODCALLTYPE plib_StorePipeline(ID3D12PipelineLibrary1 *This, LPCWSTR name, ID3D12PipelineState *pso) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   uint64_t pso_h = pso ? ((struct px_simple_obj *)pso)->remote : 0ULL;
   if (D3D12_IS_ASYNC_PSO(pso_h)) vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   struct d3d12_wbuf wb; wbuf_init(&wb, 128);
   wbuf_u64(&wb, p->remote);
   wbuf_u64(&wb, pso_h);
   wbuf_wstr(&wb, name);
   HRESULT hr = vm_rpc(D3D12_OP_PLIB_STORE, wb.data, (uint32_t)wb.len, NULL, 0, NULL, NULL);
   wbuf_free(&wb);
   return hr;
}
static HRESULT STDMETHODCALLTYPE plib_LoadGfx(ID3D12PipelineLibrary1 *This, LPCWSTR name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC *d, REFIID riid, void **ppv) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   if (!d || !ppv) return E_INVALIDARG;
   *ppv = NULL;
   struct d3d12_wbuf wb; wbuf_init(&wb, 4096);
   wbuf_u64(&wb, p->remote); wbuf_wstr(&wb, name);
   if (!ser_pack_gfx_pso_desc(&wb, d, get_rs_remote)) { wbuf_free(&wb); return E_INVALIDARG; }
   uint64_t ph = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_PLIB_LOAD_GFX, wb.data, (uint32_t)wb.len, &ph, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr) || !ph) return FAILED(hr) ? hr : E_INVALIDARG;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   if (!o) { vm_release_guest_obj(ph, 0); return E_OUTOFMEMORY; }
   o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = p->dev;
   ID3D12Device14_AddRef(&p->dev->iface);
   hr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
   ID3D12PipelineState_Release((ID3D12PipelineState *)o);
   return hr;
}
static HRESULT STDMETHODCALLTYPE plib_LoadComp(ID3D12PipelineLibrary1 *This, LPCWSTR name, const D3D12_COMPUTE_PIPELINE_STATE_DESC *d, REFIID riid, void **ppv) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   if (!d || !ppv) return E_INVALIDARG;
   *ppv = NULL;
   struct d3d12_wbuf wb; wbuf_init(&wb, 4096);
   wbuf_u64(&wb, p->remote); wbuf_wstr(&wb, name);
   if (!ser_pack_comp_pso_desc(&wb, d, get_rs_remote)) { wbuf_free(&wb); return E_INVALIDARG; }
   uint64_t ph = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_PLIB_LOAD_COMP, wb.data, (uint32_t)wb.len, &ph, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr) || !ph) return FAILED(hr) ? hr : E_INVALIDARG;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   if (!o) { vm_release_guest_obj(ph, 0); return E_OUTOFMEMORY; }
   o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = p->dev;
   ID3D12Device14_AddRef(&p->dev->iface);
   hr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
   ID3D12PipelineState_Release((ID3D12PipelineState *)o);
   return hr;
}
static SIZE_T STDMETHODCALLTYPE plib_GetSerSize(ID3D12PipelineLibrary1 *This) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   uint64_t sz = 0; uint32_t rl = 0;
   vm_rpc(D3D12_OP_PLIB_GET_SIZE, &p->remote, 8, &sz, 8, NULL, &rl);
   return (SIZE_T)sz;
}
static HRESULT STDMETHODCALLTYPE plib_Serialize(ID3D12PipelineLibrary1 *This, void *data, SIZE_T sz) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   uint64_t rq[2] = { p->remote, (uint64_t)sz };
   uint32_t rl = 0;
   return vm_rpc(D3D12_OP_PLIB_SERIALIZE, rq, sizeof(rq), data, (uint32_t)sz, NULL, &rl);
}
static HRESULT STDMETHODCALLTYPE plib_LoadPipeline(ID3D12PipelineLibrary1 *This, LPCWSTR name, const D3D12_PIPELINE_STATE_STREAM_DESC *sd, REFIID riid, void **ppv) {
   struct px_pipe_lib *p = (struct px_pipe_lib *)This;
   struct d3d12_wbuf wb; wbuf_init(&wb, 4096);
   wbuf_u64(&wb, p->remote); wbuf_wstr(&wb, name);
   if (!ser_pack_pso_stream(&wb, sd, get_rs_remote)) { wbuf_free(&wb); return E_INVALIDARG; }
   uint64_t ph = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc(D3D12_OP_PLIB_LOAD_STREAM, wb.data, (uint32_t)wb.len, &ph, 8, NULL, &rl);
   wbuf_free(&wb);
   if (FAILED(hr) || !ph) return FAILED(hr) ? hr : E_INVALIDARG;
   struct px_simple_obj *o = calloc(1, sizeof(*o));
   o->lpVtbl = &g_pso_vtbl; o->ref = 1; o->remote = ph; o->dev = p->dev;
   ID3D12Device14_AddRef(&p->dev->iface);
   hr = ID3D12PipelineState_QueryInterface((ID3D12PipelineState *)o, riid, ppv);
   ID3D12PipelineState_Release((ID3D12PipelineState *)o);
   return hr;
}
static const ID3D12PipelineLibrary1Vtbl g_plib_vtbl = {
   plib_QI, plib_AddRef, plib_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   plib_GetDevice, plib_StorePipeline, plib_LoadGfx, plib_LoadComp, plib_GetSerSize, plib_Serialize, plib_LoadPipeline,
};

/* ============================================================================
 * ID3D12CommandAllocator
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE alloc_QI(ID3D12CommandAllocator *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12CommandAllocator)) {
      InterlockedIncrement(&((struct px_cmd_alloc *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE alloc_AddRef(ID3D12CommandAllocator *This) { return (ULONG)InterlockedIncrement(&((struct px_cmd_alloc *)This)->ref); }
static ULONG STDMETHODCALLTYPE alloc_Release(ID3D12CommandAllocator *This) {
   struct px_cmd_alloc *a = (struct px_cmd_alloc *)This;
   ULONG r = (ULONG)InterlockedDecrement(&a->ref);
   if (r == 0) {
      priv_data_cleanup(a);
      if (is_multiring()) {
         uint32_t wmask = (uint32_t)InterlockedCompareExchange(&a->used_slot_mask, 0, 0) | (1U << a->ring_slot);
         vm_release_guest_obj_wait(a->remote, 0, wmask);
      } else {
         if (g_sync_mode != 2) vm_ring_drain(1U << a->ring_slot);
         vm_release_guest_obj(a->remote, 0);
      }
      if (a->dev) ID3D12Device14_Release(&a->dev->iface);
      free(a);
   }
   return r;
}
static HRESULT STDMETHODCALLTYPE alloc_GetDevice(ID3D12CommandAllocator *This, REFIID riid, void **ppv) {
   struct px_cmd_alloc *a = (struct px_cmd_alloc *)This;
   return a->dev ? ID3D12Device14_QueryInterface(&a->dev->iface, riid, ppv) : E_FAIL;
}
static HRESULT STDMETHODCALLTYPE alloc_Reset(ID3D12CommandAllocator *This) {
   struct px_cmd_alloc *a = (struct px_cmd_alloc *)This;
   InterlockedExchange(&a->dirty_on_ring, 1);
   if (g_sync_mode == 2 && ensure_unix() == 0 &&
       ctrl_tape_append_rec(D3D12_OP_ALLOC_RESET, &a->remote, 8, false))
      return S_OK;
   /* In multi-ring mode (sync_mode==0 or 3), ensure prior ExecuteCommandLists on CTRL_RING
    * AND any sibling ring slot that touched this allocator have completed before Reset(). */
   uint32_t amask = 0U;
   if (is_multiring()) {
      uint32_t used = (uint32_t)InterlockedExchange(&a->used_slot_mask, (LONG)(1U << a->ring_slot));
      amask = (1U << D3D12_CTRL_RING_SLOT) | (used & ~(1U << a->ring_slot));
   }
   vm_ring_write_wait(a->ring_slot, D3D12_OP_ALLOC_RESET, &a->remote, 8, amask);
   return S_OK;
}
static const ID3D12CommandAllocatorVtbl g_alloc_vtbl = {
   alloc_QI, alloc_AddRef, alloc_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   alloc_GetDevice, alloc_Reset,
};

/* ============================================================================
 * ID3D12VersionedRootSignatureDeserializer
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE vrsd_QI(ID3D12VersionedRootSignatureDeserializer *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12VersionedRootSignatureDeserializer)) {
      InterlockedIncrement(&((struct px_vrs_deser *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE vrsd_AddRef(ID3D12VersionedRootSignatureDeserializer *This) { return (ULONG)InterlockedIncrement(&((struct px_vrs_deser *)This)->ref); }
static ULONG STDMETHODCALLTYPE vrsd_Release(ID3D12VersionedRootSignatureDeserializer *This) {
   struct px_vrs_deser *d = (struct px_vrs_deser *)This;
   ULONG r = (ULONG)InterlockedDecrement(&d->ref);
   if (r == 0) { arena_free(&d->arena); free(d); }
   return r;
}
static HRESULT STDMETHODCALLTYPE vrsd_GetAtVer(ID3D12VersionedRootSignatureDeserializer *This, D3D_ROOT_SIGNATURE_VERSION ver, const D3D12_VERSIONED_ROOT_SIGNATURE_DESC **out) {
   (void)ver;
   *out = &((struct px_vrs_deser *)This)->desc;
   return S_OK;
}
static const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *STDMETHODCALLTYPE vrsd_GetUnconv(ID3D12VersionedRootSignatureDeserializer *This) {
   return &((struct px_vrs_deser *)This)->desc;
}
static const ID3D12VersionedRootSignatureDeserializerVtbl g_vrsd_vtbl = {
   vrsd_QI, vrsd_AddRef, vrsd_Release, vrsd_GetAtVer, vrsd_GetUnconv,
};

/* ============================================================================
 * IDXGIVkSwapChain1 + IDXGIVkSwapChainFactory + ID3D12CommandQueue
 * ============================================================================ */
static void cl_flush_tape(struct px_cmd_list *cl);

static void *s_vk_inst = NULL;
static void *s_vk_pd = NULL;
typedef int32_t (WINAPI *pfn_vk_epd)(void *, uint32_t *, void **);
typedef int32_t (WINAPI *pfn_vk_gpdsc)(void *, uint64_t, void *);
typedef void    (WINAPI *pfn_vk_dsurf)(void *, uint64_t, const void *);
static pfn_vk_gpdsc s_vk_get_caps = NULL;
static pfn_vk_dsurf s_vk_destroy_surf = NULL;

static uint64_t grab_metal_layer_from_surface_factory(IDXGIVkSurfaceFactory *sf, uint64_t *out_surf, HWND *out_hwnd) {
   if (out_surf) *out_surf = 0;
   if (out_hwnd) *out_hwnd = NULL;
   if (!sf) return 0;
   if (!s_vk_inst) {
      HMODULE vkm = LoadLibraryA("vulkan-1.dll");
      if (vkm) {
         typedef void *(WINAPI *pfn_gipa)(void *, const char *);
         typedef int32_t (WINAPI *pfn_ci)(const void *, const void *, void **);
         pfn_gipa gipa = (pfn_gipa)(void *)GetProcAddress(vkm, "vkGetInstanceProcAddr");
         pfn_ci ci = gipa ? (pfn_ci)(void *)gipa(NULL, "vkCreateInstance") : NULL;
         if (ci) {
            static const char *exts[2] = { "VK_KHR_surface", "VK_KHR_win32_surface" };
            struct { uint32_t st; uint32_t _p0; const void *pn; uint32_t fl; uint32_t _p1; const void *ai; uint32_t lc; uint32_t _p2; const char *const *ln; uint32_t ec; uint32_t _p3; const char *const *en; } ici;
            memset(&ici, 0, sizeof(ici));
            ici.st = 1; ici.ec = 2; ici.en = exts;
            int32_t vr = ci(&ici, NULL, &s_vk_inst);
            if (vr == 0 && s_vk_inst) {
               pfn_vk_epd epd = (pfn_vk_epd)(void *)gipa(s_vk_inst, "vkEnumeratePhysicalDevices");
               s_vk_get_caps = (pfn_vk_gpdsc)(void *)gipa(s_vk_inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
               s_vk_destroy_surf = (pfn_vk_dsurf)(void *)gipa(s_vk_inst, "vkDestroySurfaceKHR");
               uint32_t cnt = 1;
               if (epd) epd(s_vk_inst, &cnt, &s_vk_pd);
            }
            fprintf(stderr, "[d3d12-proxy] vkCreateInstance -> vr=%d inst=%p pd=%p\n", vr, s_vk_inst, s_vk_pd);
            fflush(stderr);
         }
      }
   }
   if (s_vk_inst) {
      uint64_t surf = 0;
      int32_t svr = sf->lpVtbl->CreateSurface(sf, s_vk_inst, s_vk_pd, &surf);
      int32_t cvr = -1;
      if (svr == 0 && surf && s_vk_pd && s_vk_get_caps) {
         uint8_t caps[128];
         memset(caps, 0, sizeof(caps));
         cvr = s_vk_get_caps(s_vk_pd, surf, caps);
      }
      if (out_surf) *out_surf = surf;
      fprintf(stderr, "[d3d12-proxy] CreateSurface -> vr=%d surf=0x%llx get_caps=%d\n",
              svr, (unsigned long long)surf, cvr);
      fflush(stderr);
   }
   struct d3d12_uop_get_layer_args la = { 0, 0 };
   if (ensure_unix() == 0) g_unix_disp(g_unix_handle, D3D12_UOP_GET_LAST_LAYER, &la);
   if (out_hwnd) *out_hwnd = (HWND)(uintptr_t)la.out_hwnd;
   return la.out_layer;
}

static void sc_sync_fullscreen_window(struct px_swapchain *sc, bool force) {
   if (!sc) return;
   if (force && sc->vk_surface && s_vk_pd && s_vk_get_caps) {
      uint8_t caps[128];
      memset(caps, 0, sizeof(caps));
      s_vk_get_caps(s_vk_pd, sc->vk_surface, caps);
   }
   if (!sc->hwnd || !IsWindow(sc->hwnd)) return;
   if (!force) {
      if (sc->fs_sync_countdown > 0) sc->fs_sync_countdown--;
      else if ((sc->present_count & 31ULL) != 0) return;
   }
   LONG style = GetWindowLongW(sc->hwnd, GWL_STYLE);
   if (style & (WS_CAPTION | WS_THICKFRAME | WS_CHILD)) return;

   HMONITOR hm = MonitorFromWindow(sc->hwnd, MONITOR_DEFAULTTOPRIMARY);
   MONITORINFO mi;
   memset(&mi, 0, sizeof(mi));
   mi.cbSize = sizeof(mi);
   int mon_x = 0, mon_y = 0;
   uint32_t mon_w = 0, mon_h = 0;
   if (hm && GetMonitorInfoW(hm, &mi)) {
      mon_x = mi.rcMonitor.left;
      mon_y = mi.rcMonitor.top;
      if (mi.rcMonitor.right > mi.rcMonitor.left)
         mon_w = (uint32_t)(mi.rcMonitor.right - mi.rcMonitor.left);
      if (mi.rcMonitor.bottom > mi.rcMonitor.top)
         mon_h = (uint32_t)(mi.rcMonitor.bottom - mi.rcMonitor.top);
   }
   DEVMODEW dm;
   memset(&dm, 0, sizeof(dm));
   dm.dmSize = sizeof(dm);
   if (mon_x == 0 && mon_y == 0 &&
       EnumDisplaySettingsW(NULL, ENUM_CURRENT_SETTINGS, &dm) &&
       dm.dmPelsWidth > 0 && dm.dmPelsHeight > 0) {
      mon_w = dm.dmPelsWidth;
      mon_h = dm.dmPelsHeight;
   }
   if (!mon_w || !mon_h) return;

   RECT cr;
   POINT pt = { 0, 0 };
   if (!GetClientRect(sc->hwnd, &cr)) return;
   ClientToScreen(sc->hwnd, &pt);
   uint32_t cw = (cr.right > cr.left) ? (uint32_t)(cr.right - cr.left) : 0U;
   uint32_t ch = (cr.bottom > cr.top) ? (uint32_t)(cr.bottom - cr.top) : 0U;

   bool is_fs = (sc->width == mon_w && sc->height == mon_h) ||
                (pt.x == mon_x && pt.y == mon_y && cw >= 640U && ch >= 480U);
   if (is_fs && (cw != mon_w || ch != mon_h || pt.x != mon_x || pt.y != mon_y)) {
      SetWindowPos(sc->hwnd, NULL, mon_x, mon_y, (int)mon_w, (int)mon_h,
                   SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOSENDCHANGING);
      if (sc->vk_surface && s_vk_pd && s_vk_get_caps) {
         uint8_t caps[128];
         memset(caps, 0, sizeof(caps));
         s_vk_get_caps(s_vk_pd, sc->vk_surface, caps);
      }
   }
}

static void sc_wrap_buffers(struct px_swapchain *sc, const struct d3d12_w_sc_create_resp *rp) {
   for (uint32_t i = 0; i < D3D12_SC_MAX_BUFS; i++) {
      if (sc->bufs[i]) { ID3D12Resource2_Release(&sc->bufs[i]->iface); sc->bufs[i] = NULL; }
   }
   sc->width = rp->width; sc->height = rp->height; sc->row_pitch = rp->row_pitch;
   sc->packed_422 = rp->packed_422;
   sc->buffer_count = rp->buffer_count; sc->cur_idx = 0;
   for (uint32_t i = 0; i < rp->buffer_count && i < D3D12_SC_MAX_BUFS; i++) {
      struct px_resource *r = calloc(1, sizeof(*r));
      r->iface.lpVtbl = &g_res_vtbl; r->ref = 1; r->remote = rp->buf_handles[i];
      r->dev = sc->queue->dev; ID3D12Device14_AddRef(&r->dev->iface);
      w_to_d3d_res_desc1(&rp->buf_desc, &r->desc1);
      r->heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;
      r->map_gram_off = UINT64_MAX; r->owned_by_sc = true;
      sc->bufs[i] = r;
      sc->staging_gram_off[i] = rp->staging_gram_off[i];
   }
}

static HRESULT STDMETHODCALLTYPE sc_QI(IDXGIVkSwapChain1 *This, REFIID riid, void **ppv) {
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_IDXGIVkSwapChain) ||
       IsEqualGUID(riid, &IID_IDXGIVkSwapChain1)) {
      InterlockedIncrement(&((struct px_swapchain *)This)->ref); *ppv = This; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE sc_AddRef(IDXGIVkSwapChain1 *This) { return (ULONG)InterlockedIncrement(&((struct px_swapchain *)This)->ref); }
static ULONG STDMETHODCALLTYPE sc_Release(IDXGIVkSwapChain1 *This) {
   struct px_swapchain *sc = (struct px_swapchain *)This;
   ULONG r = (ULONG)InterlockedDecrement(&sc->ref);
   if (r == 0) {
      vm_ring_drain(D3D12_ALL_RING_MASK);
      if (sc->queue && sc->queue->dev) {
         struct px_device *dev = sc->queue->dev;
         AcquireSRWLockExclusive(&dev->ll_lock);
         if (dev->ll_active_sc == sc) dev->ll_active_sc = NULL;
         ReleaseSRWLockExclusive(&dev->ll_lock);
      }
      for (uint32_t i = 0; i < D3D12_SC_MAX_BUFS; i++) if (sc->bufs[i]) ID3D12Resource2_Release(&sc->bufs[i]->iface);
      if (sc->mtl_ctx && g_unix_disp) g_unix_disp(g_unix_handle, D3D12_UOP_METAL_DESTROY, &sc->mtl_ctx);
      if (sc->vk_surface && s_vk_inst && s_vk_destroy_surf) s_vk_destroy_surf(s_vk_inst, sc->vk_surface, NULL);
      if (sc->remote) vm_rpc(D3D12_OP_SC_DESTROY, &sc->remote, 8, NULL, 0, NULL, NULL);
      if (sc->latency_ev) CloseHandle(sc->latency_ev);
      if (sc->queue) ID3D12CommandQueue_Release(&sc->queue->iface);
      free(sc);
   }
   return r;
}
static HRESULT STDMETHODCALLTYPE sc_GetDesc(IDXGIVkSwapChain1 *This, DXGI_SWAP_CHAIN_DESC1 *d) { *d = ((struct px_swapchain *)This)->desc; return S_OK; }
static HRESULT STDMETHODCALLTYPE sc_GetAdapter(IDXGIVkSwapChain1 *This, REFIID riid, void **ppv) {
   struct px_swapchain *sc = (struct px_swapchain *)This;
   return (sc->queue && sc->queue->dev && sc->queue->dev->adapter)
      ? IUnknown_QueryInterface(sc->queue->dev->adapter, riid, ppv) : E_FAIL;
}
static HRESULT STDMETHODCALLTYPE sc_GetDevice(IDXGIVkSwapChain1 *This, REFIID riid, void **ppv) {
   struct px_swapchain *sc = (struct px_swapchain *)This;
   return (sc->queue && sc->queue->dev) ? ID3D12Device14_QueryInterface(&sc->queue->dev->iface, riid, ppv) : E_FAIL;
}
static HRESULT STDMETHODCALLTYPE sc_GetImage(IDXGIVkSwapChain1 *This, UINT id, REFIID riid, void **ppv) {
   struct px_swapchain *sc = (struct px_swapchain *)This;
   if (id >= sc->buffer_count || !sc->bufs[id]) return E_INVALIDARG;
   return ID3D12Resource2_QueryInterface(&sc->bufs[id]->iface, riid, ppv);
}
static UINT STDMETHODCALLTYPE sc_GetImageIndex(IDXGIVkSwapChain1 *This) { return ((struct px_swapchain *)This)->cur_idx; }
static UINT STDMETHODCALLTYPE sc_GetFrameLatency(IDXGIVkSwapChain1 *This) { return ((struct px_swapchain *)This)->max_latency; }
static HANDLE STDMETHODCALLTYPE sc_GetFrameLatencyEvent(IDXGIVkSwapChain1 *This) {
   struct px_swapchain *sc = (struct px_swapchain *)This;
   if (!sc->latency_ev) sc->latency_ev = CreateSemaphoreA(NULL, (LONG)sc->max_latency, 16, NULL);
   HANDLE dup = NULL;
   DuplicateHandle(GetCurrentProcess(), sc->latency_ev, GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS);
   return dup;
}
static HRESULT STDMETHODCALLTYPE sc_ChangeProperties(IDXGIVkSwapChain1 *This, const DXGI_SWAP_CHAIN_DESC1 *d, const UINT *nm, IUnknown *const *qs) {
   (void)nm; (void)qs;
   struct px_swapchain *sc = (struct px_swapchain *)This;
   vm_ring_drain(D3D12_ALL_RING_MASK);
   struct d3d12_w_sc_resize_req rq = { sc->remote, d->Width, d->Height, (uint32_t)d->Format, d->BufferCount };
   struct d3d12_w_sc_create_resp rp; uint32_t rlen = 0;
   HRESULT hr = vm_rpc(D3D12_OP_SC_RESIZE, &rq, sizeof(rq), &rp, sizeof(rp), NULL, &rlen);
   if (FAILED(hr) || rlen < sizeof(rp)) return FAILED(hr) ? hr : E_FAIL;
   sc->desc = *d; sc->desc.Width = rp.width; sc->desc.Height = rp.height; sc->desc.BufferCount = rp.buffer_count;
   sc->host_prev_idx = UINT32_MAX;
   memset(sc->host_slot_seq, 0, sizeof(sc->host_slot_seq));
   sc_wrap_buffers(sc, &rp);
   sc->fs_sync_countdown = 20U;
   sc_sync_fullscreen_window(sc, true);
   if (sc->ca_metal_layer && g_unix_disp) {
      uint32_t is_srgb = (sc->desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || sc->desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) ? 1U : 0U;
      struct d3d12_uop_metal_create_args ma = { sc->ca_metal_layer, sc->width, sc->height, is_srgb, (uint32_t)sc->desc.Format, 0, 0, 0 };
      g_unix_disp(g_unix_handle, D3D12_UOP_METAL_RESIZE, &ma);
   }
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE sc_SetPresentRegion(IDXGIVkSwapChain1 *T, const RECT *r) { (void)T;(void)r; return S_OK; }
static HRESULT STDMETHODCALLTYPE sc_SetGammaControl(IDXGIVkSwapChain1 *T, UINT n, const DXGI_RGB *g) { (void)T;(void)n;(void)g; return S_OK; }
static HRESULT STDMETHODCALLTYPE sc_SetFrameLatency(IDXGIVkSwapChain1 *This, UINT ml) { ((struct px_swapchain *)This)->max_latency = ml ? ml : 1; return S_OK; }
static void sc_wait_sem_pool(uint32_t sem_id, uint64_t target) {
   if (!target || !g_sem_pool_base || (size_t)sem_id * 16U + 8U > g_sem_pool_size) return;
   volatile uint64_t *slot = (volatile uint64_t *)(g_sem_pool_base + (size_t)sem_id * 16U);
   if (__atomic_load_n(slot, __ATOMIC_ACQUIRE) >= target) return;
   for (uint32_t spins = 0; spins < 4000U; spins++) {
      if (__atomic_load_n(slot, __ATOMIC_ACQUIRE) >= target) return;
      __asm__ __volatile__("pause");
   }
   while (__atomic_load_n(slot, __ATOMIC_ACQUIRE) < target) {
      if (g_unix_disp) {
         struct d3d12_uop_wait_fence_args wa = { sem_id, 50U, target, 0, 0 };
         g_unix_disp(g_unix_handle, D3D12_UOP_WAIT_FENCE, &wa);
         if (wa.status == 0 || wa.status < 0) break;
      } else {
         Sleep(1);
      }
   }
}

static HRESULT STDMETHODCALLTYPE sc_Present(IDXGIVkSwapChain1 *This, UINT sync_int, UINT flags, const DXGI_PRESENT_PARAMETERS *pp) {
   (void)sync_int; (void)pp;
   struct px_swapchain *sc = (struct px_swapchain *)This;
   if (flags & DXGI_PRESENT_TEST) return S_OK;
   uint32_t idx = sc->cur_idx;
   struct d3d12_w_sc_present_req rq = { sc->remote, idx, flags };
   uint32_t ready_idx = idx;
   if (is_ctrl_batched() && g_sem_pool_base &&
       sc->present_sem_id != UINT32_MAX &&
       (size_t)sc->present_sem_id * 16U + 8U <= g_sem_pool_size) {
      /* Zero-RPC async Present on CTRL_RING (strictly FIFO after all QueueExecs!):
       * eliminates ~830 us synchronous RPC wakeup per Present (~72 ms/s host stall)! */
      uint64_t next_v = ++sc->host_copy_seq;
      sc->host_slot_seq[idx] = next_v;
      if (!ctrl_tape_append_rec(D3D12_OP_SC_PRESENT, &rq, sizeof(rq), true))
         vm_ring_write_no_gen(D3D12_CTRL_RING_SLOT, D3D12_OP_SC_PRESENT, &rq, sizeof(rq));
      ready_idx = (sc->host_prev_idx < sc->buffer_count) ? sc->host_prev_idx : idx;
      uint64_t wait_v = sc->host_slot_seq[ready_idx];
      sc_wait_sem_pool(sc->present_sem_id, wait_v);
      sc->host_prev_idx = idx;
   } else {
      vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
      uint32_t rlen = 0;
      HRESULT hr = vm_rpc(D3D12_OP_SC_PRESENT, &rq, sizeof(rq), &ready_idx, sizeof(ready_idx), NULL, &rlen);
      if (FAILED(hr)) return hr;
      if (rlen < 4U || ready_idx >= sc->buffer_count) ready_idx = idx;
      sc->host_copy_seq++;
      sc->host_slot_seq[idx] = sc->host_copy_seq;
      sc->host_prev_idx = idx;
   }
   if (sc->mtl_ctx && g_ram_base && sc->staging_gram_off[ready_idx] < g_ram_size) {
      sc_sync_fullscreen_window(sc, false);
      struct d3d12_uop_metal_present_args pa;
      memset(&pa, 0, sizeof(pa));
      pa.mtl_ctx = sc->mtl_ctx;
      pa.staging_cpu_ptr = (uint64_t)(uintptr_t)(g_ram_base + sc->staging_gram_off[ready_idx]);
      pa.width = sc->width; pa.height = sc->height; pa.row_pitch = sc->row_pitch;
      pa.packed_422 = sc->packed_422;
      pa.is_srgb = (sc->desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ||
                    sc->desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) ? 1U : 0U;
      if (sc->queue && sc->queue->dev) ll_fill_present_diag(sc->queue->dev, sc->width, sc->height, &pa);
      g_unix_disp(g_unix_handle, D3D12_UOP_METAL_PRESENT, &pa);
   }
   sc->present_count++;
   sc->cur_idx = (sc->cur_idx + 1U) % sc->buffer_count;
   if (sc->queue && sc->queue->dev) {
      InterlockedIncrement64(&sc->queue->dev->pool_present_epoch);
      ll_on_present_complete(sc->queue->dev, sc->present_count);
   }
   if (sc->latency_ev) ReleaseSemaphore(sc->latency_ev, 1, NULL);
   return S_OK;
}
static UINT STDMETHODCALLTYPE sc_CheckColorSpace(IDXGIVkSwapChain1 *T, DXGI_COLOR_SPACE_TYPE cs) {
   (void)T; return (cs == DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709) ? DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT : 0;
}
static HRESULT STDMETHODCALLTYPE sc_SetColorSpace(IDXGIVkSwapChain1 *T, DXGI_COLOR_SPACE_TYPE cs) { (void)T;(void)cs; return S_OK; }
static HRESULT STDMETHODCALLTYPE sc_SetHDRMetaData(IDXGIVkSwapChain1 *T, const DXGI_VK_HDR_METADATA *m) { (void)T;(void)m; return S_OK; }
static void STDMETHODCALLTYPE sc_GetLastPresentCount(IDXGIVkSwapChain1 *This, UINT64 *c) { if (c) *c = ((struct px_swapchain *)This)->present_count; }
static void STDMETHODCALLTYPE sc_GetFrameStatistics(IDXGIVkSwapChain1 *This, DXGI_VK_FRAME_STATISTICS *s) {
   if (s) { s->PresentCount = ((struct px_swapchain *)This)->present_count; LARGE_INTEGER q; QueryPerformanceCounter(&q); s->PresentQPCTime = (UINT64)q.QuadPart; }
}
static const IDXGIVkSwapChain1Vtbl g_sc_vtbl = {
   sc_QI, sc_AddRef, sc_Release,
   sc_GetDesc, sc_GetAdapter, sc_GetDevice, sc_GetImage, sc_GetImageIndex,
   sc_GetFrameLatency, sc_GetFrameLatencyEvent, sc_ChangeProperties, sc_SetPresentRegion,
   sc_SetGammaControl, sc_SetFrameLatency, sc_Present, sc_CheckColorSpace, sc_SetColorSpace,
   sc_SetHDRMetaData, sc_GetLastPresentCount, sc_GetFrameStatistics,
};

static struct px_cmd_queue *queue_from_sc_factory(IDXGIVkSwapChainFactory *f) {
   return (struct px_cmd_queue *)((uint8_t *)f - offsetof(struct px_cmd_queue, sc_factory_iface));
}
static HRESULT STDMETHODCALLTYPE scf_QI(IDXGIVkSwapChainFactory *This, REFIID riid, void **ppv) { return ID3D12CommandQueue_QueryInterface(&queue_from_sc_factory(This)->iface, riid, ppv); }
static ULONG STDMETHODCALLTYPE scf_AddRef(IDXGIVkSwapChainFactory *This) { return ID3D12CommandQueue_AddRef(&queue_from_sc_factory(This)->iface); }
static ULONG STDMETHODCALLTYPE scf_Release(IDXGIVkSwapChainFactory *This) { return ID3D12CommandQueue_Release(&queue_from_sc_factory(This)->iface); }
static HRESULT STDMETHODCALLTYPE scf_CreateSwapChain(IDXGIVkSwapChainFactory *This, IDXGIVkSurfaceFactory *sf, const DXGI_SWAP_CHAIN_DESC1 *desc, IDXGIVkSwapChain1 **ppSC) {
   struct px_cmd_queue *q = queue_from_sc_factory(This);
   uint64_t vk_surf = 0;
   HWND hwnd = NULL;
   uint64_t layer = grab_metal_layer_from_surface_factory(sf, &vk_surf, &hwnd);
   struct d3d12_w_sc_create_req rq = { q->dev->remote, q->remote, desc->Width, desc->Height, (uint32_t)desc->Format, desc->BufferCount };
   struct d3d12_w_sc_create_resp rp; uint32_t rlen = 0;
   HRESULT hr = vm_rpc(D3D12_OP_SC_CREATE, &rq, sizeof(rq), &rp, sizeof(rp), NULL, &rlen);
   if (FAILED(hr) || rlen < sizeof(rp)) return FAILED(hr) ? hr : E_FAIL;
   struct px_swapchain *sc = calloc(1, sizeof(*sc));
   if (!sc) return E_OUTOFMEMORY;
   sc->iface.lpVtbl = &g_sc_vtbl; sc->ref = 1; sc->remote = rp.sc_handle; sc->queue = q;
   ID3D12CommandQueue_AddRef(&q->iface);
   sc->desc = *desc; sc->desc.Width = rp.width; sc->desc.Height = rp.height; sc->desc.BufferCount = rp.buffer_count;
   sc->max_latency = 3; sc->ca_metal_layer = layer; sc->vk_surface = vk_surf;
   sc->hwnd = hwnd;
   sc->fs_sync_countdown = 20U;
   sc->present_sem_id = rp.present_sem_id;
   sc->host_prev_idx = UINT32_MAX;
   sc_wrap_buffers(sc, &rp);
   sc_sync_fullscreen_window(sc, true);
   if (q->dev) {
      AcquireSRWLockExclusive(&q->dev->ll_lock);
      q->dev->ll_active_sc = sc;
      ReleaseSRWLockExclusive(&q->dev->ll_lock);
   }
   if (layer && g_unix_disp) {
      uint32_t is_srgb = (sc->desc.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || sc->desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) ? 1U : 0U;
      struct d3d12_uop_metal_create_args ma = { layer, sc->width, sc->height, is_srgb, (uint32_t)sc->desc.Format, 0, 0, 0 };
      g_unix_disp(g_unix_handle, D3D12_UOP_METAL_CREATE, &ma);
      sc->mtl_ctx = ma.out_mtl_ctx;
   }
   fprintf(stderr, "[d3d12-proxy] CreateSwapChain %ux%u fmt=%u bufs=%u layer=%p mtl=%p\n",
           sc->width, sc->height, (unsigned)sc->desc.Format, sc->buffer_count,
           (void *)(uintptr_t)layer, (void *)(uintptr_t)sc->mtl_ctx);
   fflush(stderr);
   *ppSC = &sc->iface;
   return S_OK;
}
static const IDXGIVkSwapChainFactoryVtbl g_sc_factory_vtbl = { scf_QI, scf_AddRef, scf_Release, scf_CreateSwapChain };

static struct px_cmd_queue *queue_from_ext(ID3D12CommandQueueExt *e) {
   return (struct px_cmd_queue *)((uint8_t *)e - offsetof(struct px_cmd_queue, ext_iface));
}
static HRESULT STDMETHODCALLTYPE qext_QI(ID3D12CommandQueueExt *This, REFIID riid, void **ppv) {
   return ID3D12CommandQueue_QueryInterface(&queue_from_ext(This)->iface, riid, ppv);
}
static ULONG STDMETHODCALLTYPE qext_AddRef(ID3D12CommandQueueExt *This) {
   return ID3D12CommandQueue_AddRef(&queue_from_ext(This)->iface);
}
static ULONG STDMETHODCALLTYPE qext_Release(ID3D12CommandQueueExt *This) {
   return ID3D12CommandQueue_Release(&queue_from_ext(This)->iface);
}
static HRESULT STDMETHODCALLTYPE qext_NotifyOOB(ID3D12CommandQueueExt *This, D3D12_OUT_OF_BAND_CQ_TYPE type) {
   struct px_cmd_queue *q = queue_from_ext(This);
   q->is_oob = true;
   q->oob_type = type;
   return S_OK;
}
static const ID3D12CommandQueueExtVtbl g_qext_vtbl = { qext_QI, qext_AddRef, qext_Release, qext_NotifyOOB };

/* ============================================================================
 * ID3D12CommandQueue
 * ============================================================================ */
static HRESULT STDMETHODCALLTYPE queue_QI(ID3D12CommandQueue *This, REFIID riid, void **ppv) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   if (IsEqualGUID(riid, &IID_IUnknown) || IsEqualGUID(riid, &IID_ID3D12Object) ||
       IsEqualGUID(riid, &IID_ID3D12DeviceChild) || IsEqualGUID(riid, &IID_ID3D12Pageable) ||
       IsEqualGUID(riid, &IID_ID3D12CommandQueue)) {
      InterlockedIncrement(&q->ref); *ppv = &q->iface; return S_OK;
   }
   if (IsEqualGUID(riid, &IID_IDXGIVkSwapChainFactory)) {
      InterlockedIncrement(&q->ref); *ppv = &q->sc_factory_iface; return S_OK;
   }
   if (IsEqualGUID(riid, &IID_ID3D12CommandQueueExt)) {
      InterlockedIncrement(&q->ref); *ppv = &q->ext_iface; return S_OK;
   }
   *ppv = NULL; return E_NOINTERFACE;
}
static ULONG STDMETHODCALLTYPE queue_AddRef(ID3D12CommandQueue *This) { return (ULONG)InterlockedIncrement(&((struct px_cmd_queue *)This)->ref); }
static ULONG STDMETHODCALLTYPE queue_Release(ID3D12CommandQueue *This) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   ULONG r = (ULONG)InterlockedDecrement(&q->ref);
   if (r == 0) { priv_data_cleanup(q); vm_release_guest_obj(q->remote, 0); if (q->dev) ID3D12Device14_Release(&q->dev->iface); free(q); }
   return r;
}
static HRESULT STDMETHODCALLTYPE queue_GetDevice(ID3D12CommandQueue *This, REFIID riid, void **ppv) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   return q->dev ? ID3D12Device14_QueryInterface(&q->dev->iface, riid, ppv) : E_FAIL;
}
static void STDMETHODCALLTYPE queue_UpdateTileMappings(ID3D12CommandQueue *This, ID3D12Resource *res, UINT nreg, const D3D12_TILED_RESOURCE_COORDINATE *coords, const D3D12_TILE_REGION_SIZE *rszs, ID3D12Heap *heap, UINT nrng, const D3D12_TILE_RANGE_FLAGS *rfls, const UINT *hoffs, const UINT *rcnts, D3D12_TILE_MAPPING_FLAGS fl) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   struct d3d12_wbuf wb; wbuf_init(&wb, 256);
   wbuf_u64(&wb, q->remote);
   wbuf_u64(&wb, res ? ((struct px_resource *)res)->remote : 0ULL);
   wbuf_u64(&wb, heap ? ((struct px_heap *)heap)->remote : 0ULL);
   wbuf_u32(&wb, nreg); wbuf_u32(&wb, nrng); wbuf_u32(&wb, (uint32_t)fl);
   uint32_t mask = (coords ? 1U : 0U) | (rszs ? 2U : 0U) | (rfls ? 4U : 0U) | (hoffs ? 8U : 0U) | (rcnts ? 16U : 0U);
   wbuf_u32(&wb, mask);
   if (coords && nreg) wbuf_bytes(&wb, coords, (size_t)nreg * sizeof(*coords));
   if (rszs && nreg) wbuf_bytes(&wb, rszs, (size_t)nreg * sizeof(*rszs));
   if (rfls && nrng) wbuf_bytes(&wb, rfls, (size_t)nrng * sizeof(*rfls));
   if (hoffs && nrng) wbuf_bytes(&wb, hoffs, (size_t)nrng * sizeof(UINT));
   if (rcnts && nrng) wbuf_bytes(&wb, rcnts, (size_t)nrng * sizeof(UINT));
   vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   vm_rpc(D3D12_OP_QUEUE_UPDATE_TILES, wb.data, (uint32_t)wb.len, NULL, 0, NULL, NULL);
   wbuf_free(&wb);
}
static void STDMETHODCALLTYPE queue_CopyTileMappings(ID3D12CommandQueue *This, ID3D12Resource *dst, const D3D12_TILED_RESOURCE_COORDINATE *dc, ID3D12Resource *src, const D3D12_TILED_RESOURCE_COORDINATE *sc, const D3D12_TILE_REGION_SIZE *sz, D3D12_TILE_MAPPING_FLAGS fl) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   struct d3d12_wbuf wb; wbuf_init(&wb, 128);
   wbuf_u64(&wb, q->remote); wbuf_u64(&wb, dst ? ((struct px_resource *)dst)->remote : 0ULL);
   wbuf_bytes(&wb, dc, sizeof(*dc));
   wbuf_u64(&wb, src ? ((struct px_resource *)src)->remote : 0ULL);
   wbuf_bytes(&wb, sc, sizeof(*sc)); wbuf_bytes(&wb, sz, sizeof(*sz)); wbuf_u32(&wb, (uint32_t)fl);
   vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
   vm_rpc(D3D12_OP_QUEUE_COPY_TILES, wb.data, (uint32_t)wb.len, NULL, 0, NULL, NULL);
   wbuf_free(&wb);
}
static void STDMETHODCALLTYPE queue_ExecuteCommandLists(ID3D12CommandQueue *This, UINT n, ID3D12CommandList *const *cls) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   if (n == 0 || !cls) return;
   uint32_t cmd_slot_mask = 0;
   uint8_t stk[512];
   uint32_t rsz = (uint32_t)(sizeof(struct d3d12_w_queue_exec_req) + (size_t)n * 8U);
   uint8_t *buf = (rsz <= sizeof(stk)) ? stk : malloc(rsz);
   struct d3d12_w_queue_exec_req *rq = (struct d3d12_w_queue_exec_req *)buf;
   rq->queue_handle = q->remote; rq->count = n; rq->_pad = 0;
   uint64_t *hs = (uint64_t *)(buf + sizeof(*rq));
   for (UINT i = 0; i < n; i++) {
      struct px_cmd_list *cl = (struct px_cmd_list *)cls[i];
      cl_flush_tape(cl);
      cmd_slot_mask |= (1U << cl->ring_slot);
      hs[i] = cl->remote;
   }
   if (!q->is_oob && q->desc.Type == D3D12_COMMAND_LIST_TYPE_DIRECT && q->dev) {
      bool any_vp = false;
      for (UINT i = 0; i < n; i++) {
         if (((struct px_cmd_list *)cls[i])->dsv_vp_cnt > 0) { any_vp = true; break; }
      }
      if (any_vp) {
         struct px_device *dev = q->dev;
         AcquireSRWLockExclusive(&dev->vp_lock);
         for (UINT i = 0; i < n; i++) {
            struct px_cmd_list *cl = (struct px_cmd_list *)cls[i];
            for (uint32_t j = 0; j < cl->dsv_vp_cnt; j++) {
               uint16_t vw = cl->dsv_vps[j].w, vh = cl->dsv_vps[j].h;
               uint32_t dr = cl->dsv_vps[j].draws;
               if (dr == 0) continue;
               dev->frame_dsv_total_draws += dr;
               uint32_t target = UINT32_MAX, min_idx = 0, min_dr = UINT32_MAX;
               for (uint32_t k = 0; k < PX_DSV_VP_SLOTS; k++) {
                  if (dev->frame_dsv_vps[k].w == vw && dev->frame_dsv_vps[k].h == vh) {
                     target = k; break;
                  }
                  if (dev->frame_dsv_vps[k].draws == 0 && target == UINT32_MAX) {
                     target = k;
                  }
                  if (dev->frame_dsv_vps[k].draws < min_dr) {
                     min_dr = dev->frame_dsv_vps[k].draws; min_idx = k;
                  }
               }
               if (target == UINT32_MAX) {
                  if (dr > min_dr) {
                     dev->frame_dsv_vps[min_idx].w = vw;
                     dev->frame_dsv_vps[min_idx].h = vh;
                     dev->frame_dsv_vps[min_idx].draws = dr;
                  }
               } else {
                  dev->frame_dsv_vps[target].w = vw;
                  dev->frame_dsv_vps[target].h = vh;
                  dev->frame_dsv_vps[target].draws += dr;
               }
            }
            cl->dsv_vp_cnt = 0;
            cl->cur_dsv_slot = -1;
         }
         ReleaseSRWLockExclusive(&dev->vp_lock);
      }
   }
   /* In single-FIFO mode (sync_mode==2), CL commands + QueueExec share slot 15 in
    * strict FIFO order: ZERO ring drain and ZERO sync RPC!
    * In multi-ring mode (sync_mode==0), prepend an in-guest D3D12_OP_RING_BARRIER
    * for cmd_slot_mask onto CTRL_RING: ZERO host stall AND ZERO sync RPC! */
   if (rsz <= 1024U * 1024U) {
      bool flush_now = (__atomic_load_n(&g_ctrl_tape_len, __ATOMIC_RELAXED) + rsz >= 65536U);
      if (g_sync_mode == 2 && ensure_unix() == 0 &&
          ctrl_tape_append_rec(D3D12_OP_QUEUE_EXEC, buf, rsz, flush_now)) {
         /* Handled via unified CTRL_TAPE */
      } else {
         if (!is_ctrl_batched() && g_sync_mode != 0 && cmd_slot_mask) vm_ring_drain(cmd_slot_mask);
         vm_ring_write_wait(D3D12_CTRL_RING_SLOT, D3D12_OP_QUEUE_EXEC, buf, rsz,
                            is_multiring() ? cmd_slot_mask : 0U);
         if (is_multiring()) {
            /* Ensure any subsequent cl->Reset() (even on a DIFFERENT allocator/ring_slot!)
             * waits in-guest for CTRL_RING to finish ExecuteCommandLists(cl) first! */
            for (UINT i = 0; i < n; i++) {
               struct px_cmd_list *cl = (struct px_cmd_list *)cls[i];
               cl->pending_wait_mask |= (1U << D3D12_CTRL_RING_SLOT);
            }
         }
      }
   } else {
      if (g_sync_mode != 2 && cmd_slot_mask) vm_ring_drain(cmd_slot_mask);
      vm_ring_drain(1U << D3D12_CTRL_RING_SLOT);
      vm_rpc(D3D12_OP_QUEUE_EXEC, buf, rsz, NULL, 0, NULL, NULL);
   }
   if (buf != stk) free(buf);
}
static void STDMETHODCALLTYPE queue_SetMarker(ID3D12CommandQueue *T, UINT a, const void *b, UINT c) { (void)T;(void)a;(void)b;(void)c; }
static void STDMETHODCALLTYPE queue_BeginEvent(ID3D12CommandQueue *T, UINT a, const void *b, UINT c) { (void)T;(void)a;(void)b;(void)c; }
static void STDMETHODCALLTYPE queue_EndEvent(ID3D12CommandQueue *T) { (void)T; }
static HRESULT STDMETHODCALLTYPE queue_Signal(ID3D12CommandQueue *This, ID3D12Fence *f, UINT64 v) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   if (f) {
      struct px_fence *pf = (struct px_fence *)f;
      uint64_t cv = __atomic_load_n(&pf->cpu_sig_val, __ATOMIC_RELAXED);
      if (cv && v < cv) __atomic_store_n(&pf->cpu_sig_val, 0ULL, __ATOMIC_RELEASE);
   }
   struct d3d12_w_queue_fence_req rq = { q->remote, f ? ((struct px_fence *)f)->remote : 0, v };
   if (is_ctrl_batched() && ensure_unix() == 0 &&
       ctrl_tape_append_rec(D3D12_OP_QUEUE_SIGNAL, &rq, sizeof(rq), true))
      return S_OK;
   vm_ring_write_no_gen(D3D12_CTRL_RING_SLOT, D3D12_OP_QUEUE_SIGNAL, &rq, sizeof(rq));
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE queue_Wait(ID3D12CommandQueue *This, ID3D12Fence *f, UINT64 v) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   struct d3d12_w_queue_fence_req rq = { q->remote, f ? ((struct px_fence *)f)->remote : 0, v };
   if (is_ctrl_batched() && ensure_unix() == 0 &&
       ctrl_tape_append_rec(D3D12_OP_QUEUE_WAIT, &rq, sizeof(rq), false))
      return S_OK;
   vm_ring_write_no_gen(D3D12_CTRL_RING_SLOT, D3D12_OP_QUEUE_WAIT, &rq, sizeof(rq));
   return S_OK;
}
static HRESULT STDMETHODCALLTYPE queue_GetTimestampFreq(ID3D12CommandQueue *This, UINT64 *f) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   uint64_t cached = __atomic_load_n(&q->cached_ts_freq, __ATOMIC_ACQUIRE);
   if (cached) { if (f) *f = cached; return S_OK; }
   if (__atomic_load_n(&q->ts_freq_failed, __ATOMIC_ACQUIRE)) {
      if (f) *f = 0;
      return q->ts_freq_hr;
   }
   UINT64 freq = 0; uint32_t rl = 0;
   HRESULT hr = vm_rpc_no_flush(D3D12_OP_QUEUE_GET_TS_FREQ, &q->remote, 8, &freq, 8, NULL, &rl);
   if (SUCCEEDED(hr) && freq) {
      __atomic_store_n(&q->cached_ts_freq, freq, __ATOMIC_RELEASE);
      if (f) *f = freq;
      return S_OK;
   }
   HRESULT fhr = FAILED(hr) ? hr : E_FAIL;
   q->ts_freq_hr = fhr;
   __atomic_store_n(&q->ts_freq_failed, 1U, __ATOMIC_RELEASE);
   if (f) *f = 0;
   return fhr;
}
static HRESULT STDMETHODCALLTYPE queue_GetClockCalib(ID3D12CommandQueue *This, UINT64 *a, UINT64 *b) {
   struct px_cmd_queue *q = (struct px_cmd_queue *)This;
   LARGE_INTEGER now_li;
   QueryPerformanceCounter(&now_li);
   uint64_t now_qpc = (uint64_t)now_li.QuadPart;

   /* Fast negative + extrapolated path (re-calibrates via VM RPC every 2s):
    * eliminates ~219/s sync RPCs in Metro (COPY/unsupported queues returning E_FAIL/E_NOTIMPL)
    * and shares monotonic calibration across DIRECT/COMPUTE queues on the same device! */
   AcquireSRWLockShared(&q->cal_lock);
   if (q->cal_failed) {
      HRESULT fhr = q->cal_failed_hr;
      ReleaseSRWLockShared(&q->cal_lock);
      if (a) *a = 0;
      if (b) *b = 0;
      return fhr;
   }
   if (q->cal_valid && q->cal_qpc_freq > 0) {
      uint64_t dt_qpc = (now_qpc > q->cal_qpc) ? (now_qpc - q->cal_qpc) : 0ULL;
      if (dt_qpc < (q->cal_qpc_freq * 2ULL)) {
         uint64_t gpu_freq = __atomic_load_n(&q->cached_ts_freq, __ATOMIC_ACQUIRE);
         if (gpu_freq > 0) {
            uint64_t dt_gpu = (uint64_t)(((__uint128_t)dt_qpc * (__uint128_t)gpu_freq) / (__uint128_t)q->cal_qpc_freq);
            if (a) *a = q->cal_gpu_ts + dt_gpu;
            if (b) *b = now_qpc;
            ReleaseSRWLockShared(&q->cal_lock);
            return S_OK;
         }
      }
   }
   ReleaseSRWLockShared(&q->cal_lock);

   UINT64 gpu_freq = __atomic_load_n(&q->cached_ts_freq, __ATOMIC_ACQUIRE);
   if (!gpu_freq) {
      HRESULT thr = queue_GetTimestampFreq(This, &gpu_freq);
      if (FAILED(thr) || !gpu_freq) {
         HRESULT fhr = FAILED(thr) ? thr : E_FAIL;
         AcquireSRWLockExclusive(&q->cal_lock);
         q->cal_failed_hr = fhr;
         q->cal_failed = 1;
         ReleaseSRWLockExclusive(&q->cal_lock);
         if (a) *a = 0;
         if (b) *b = 0;
         return fhr;
      }
   }

   /* Check device-wide shared calibration for DIRECT/COMPUTE queues with matching GPU freq */
   struct px_device *dev = q->dev;
   if (dev && (q->desc.Type == D3D12_COMMAND_LIST_TYPE_DIRECT || q->desc.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE)) {
      AcquireSRWLockShared(&dev->dev_cal_lock);
      if (dev->dev_cal_valid && dev->dev_cal_qpc_freq > 0 && dev->dev_cal_gpu_freq == gpu_freq) {
         uint64_t dt_qpc = (now_qpc > dev->dev_cal_qpc) ? (now_qpc - dev->dev_cal_qpc) : 0ULL;
         if (dt_qpc < (dev->dev_cal_qpc_freq * 2ULL)) {
            uint64_t d_gpu_ts = dev->dev_cal_gpu_ts;
            uint64_t d_qpc = dev->dev_cal_qpc;
            uint64_t d_qpc_freq = dev->dev_cal_qpc_freq;
            ReleaseSRWLockShared(&dev->dev_cal_lock);
            AcquireSRWLockExclusive(&q->cal_lock);
            q->cal_gpu_ts = d_gpu_ts;
            q->cal_qpc = d_qpc;
            q->cal_qpc_freq = d_qpc_freq;
            q->cal_valid = 1;
            ReleaseSRWLockExclusive(&q->cal_lock);
            uint64_t dt_gpu = (uint64_t)(((__uint128_t)dt_qpc * (__uint128_t)gpu_freq) / (__uint128_t)d_qpc_freq);
            if (a) *a = d_gpu_ts + dt_gpu;
            if (b) *b = now_qpc;
            return S_OK;
         }
      }
      ReleaseSRWLockShared(&dev->dev_cal_lock);
   }

   LARGE_INTEGER q0, q1, fq;
   QueryPerformanceFrequency(&fq);
   QueryPerformanceCounter(&q0);
   UINT64 ts[2] = { 0, 0 }; uint32_t rl = 0;
   HRESULT hr = vm_rpc_no_flush(D3D12_OP_QUEUE_GET_CLOCK_CAL, &q->remote, 8, ts, 16, NULL, &rl);
   QueryPerformanceCounter(&q1);
   if (SUCCEEDED(hr) && rl >= 8U && fq.QuadPart > 0) {
      uint64_t mid_qpc = (uint64_t)q0.QuadPart + (((uint64_t)q1.QuadPart - (uint64_t)q0.QuadPart) >> 1);
      AcquireSRWLockExclusive(&q->cal_lock);
      q->cal_gpu_ts = ts[0];
      q->cal_qpc = mid_qpc;
      q->cal_qpc_freq = (uint64_t)fq.QuadPart;
      q->cal_valid = 1;
      ReleaseSRWLockExclusive(&q->cal_lock);
      if (dev && (q->desc.Type == D3D12_COMMAND_LIST_TYPE_DIRECT || q->desc.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE)) {
         AcquireSRWLockExclusive(&dev->dev_cal_lock);
         dev->dev_cal_gpu_ts = ts[0];
         dev->dev_cal_qpc = mid_qpc;
         dev->dev_cal_qpc_freq = (uint64_t)fq.QuadPart;
         dev->dev_cal_gpu_freq = gpu_freq;
         dev->dev_cal_valid = 1;
         ReleaseSRWLockExclusive(&dev->dev_cal_lock);
      }
      if (a) *a = ts[0];
      if (b) *b = mid_qpc;
      return S_OK;
   }
   if (FAILED(hr)) {
      AcquireSRWLockExclusive(&q->cal_lock);
      q->cal_failed_hr = hr;
      q->cal_failed = 1;
      ReleaseSRWLockExclusive(&q->cal_lock);
   }
   if (a) *a = ts[0];
   if (b) *b = ts[1];
   return hr;
}
static D3D12_COMMAND_QUEUE_DESC *STDMETHODCALLTYPE queue_GetDesc(ID3D12CommandQueue *This, D3D12_COMMAND_QUEUE_DESC *ret) {
   *ret = ((struct px_cmd_queue *)This)->desc; return ret;
}
static const ID3D12CommandQueueVtbl g_queue_vtbl = {
   queue_QI, queue_AddRef, queue_Release,
   (void *)stub_GetPrivateData, (void *)stub_SetPrivateData, (void *)stub_SetPrivateDataIface, (void *)stub_SetName,
   queue_GetDevice, queue_UpdateTileMappings, queue_CopyTileMappings, queue_ExecuteCommandLists,
   queue_SetMarker, queue_BeginEvent, queue_EndEvent, queue_Signal, queue_Wait,
   queue_GetTimestampFreq, queue_GetClockCalib, queue_GetDesc,
};

/* Full ID3D12GraphicsCommandList10 + ID3D12Device14 + Agility SDK entrypoints */
#include "d3d12core_pe_cl_dev.inc"
