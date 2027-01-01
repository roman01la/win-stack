/*
 * wine_hags_shim.c — Clean macOS DYLD_INSERT_LIBRARIES shim for Wine's
 * ntdll.so and win32u.so (plus wineserver P-core QoS promotion).
 *
 * Leaves Sikarugir's bundled Wine files untouched on disk. Hooks only writable
 * __DATA / __DATA_CONST function-pointer slots via a dyld-lock-safe Mach-O
 * LC_SYMTAB walker (zero inline code patching, zero dlopen/dlsym inside
 * _dyld_register_func_for_add_image).
 *
 * Features:
 *   0. HAGS / WDDM 3.0 D3DKMTQueryAdapterInfo spoof (for DLSS/Streamline caps).
 *   1. NtYieldExecution replacement (RTX5070_NO_YIELD_DEPRESS, default 1):
 *      Replaces sched_yield() / XNU swtch_pri(0) priority-zero depression with
 *      short user-space pause loops (and 10 us nanosleep on tight spin streaks)
 *      plus promotes unconfigured game worker threads to QOS_CLASS_USER_INITIATED.
 *   2. In-process NtSetInformationThread / NtQueryInformationThread
 *      (RTX5070_INPROC_PRIO, default 1):
 *      Eliminates single-threaded Rosetta wineserver RPC storms for
 *      ThreadPriority / ThreadBasePriority / ThreadPriorityBoost and maps
 *      Win32 priorities onto Apple Silicon P-core / E-core QoS classes
 *      (using QOS_CLASS_UTILITY rather than QOS_CLASS_BACKGROUND to avoid
 *      Darwin-BG I/O throttling).
 *   3. win32u.so user-space caches (RTX5070_WIN32U_CACHE, default 1):
 *      Caches NtUserWindowFromPoint (keyed by shared-memory foreground HWND,
 *      layout epoch, and 2-4 ms TTL) and elides redundant full-window
 *      NtUserValidateRect / NtUserRedrawWindow(RDW_VALIDATE) server calls.
 *   4. Process QoS placement:
 *      wineserver -> QOS_CLASS_USER_INTERACTIVE + setpriority(-5)
 *      Game main thread -> QOS_CLASS_USER_INTERACTIVE
 *      steamwebhelper.exe -> QOS_CLASS_UTILITY
 *
 * Master switch: RTX5070_RAW_CPU_OPT=0 disables features 1-4 (keeps HAGS).
 * Logging: RTX5070_HAGS_LOG=1, RTX5070_CPU_SHIM_LOG=1.
 */
#define _DARWIN_C_SOURCE

#include <crt_externs.h>
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

#ifndef MH_DYLIB_IN_CACHE
#define MH_DYLIB_IN_CACHE 0x80000000U
#endif

#ifndef STATUS_NO_YIELD_PERFORMED
#define STATUS_NO_YIELD_PERFORMED 0x40000024U
#endif

#ifndef STATUS_INVALID_PARAMETER
#define STATUS_INVALID_PARAMETER 0xC000000DU
#endif

#ifndef RDW_VALIDATE
#define RDW_VALIDATE 0x00000008U
#endif
#define RDW_DIRTY_MASK         (0x0001U | 0x0002U | 0x0004U | 0x0100U | 0x0200U | 0x0400U)
#define RDW_PURE_VALIDATE_MASK (0x0008U | 0x0010U | 0x0020U | 0x0040U | 0x0080U | 0x0800U)

#define DYLD_INTERPOSE(_replacement, _replacee) \
   __attribute__((used)) static struct { \
      const void *replacement; \
      const void *replacee; \
   } _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = { \
      (const void *)(uintptr_t)&_replacement, \
      (const void *)(uintptr_t)&_replacee \
   }

typedef struct {
   int32_t left, top, right, bottom;
} win32_rect_t;

typedef struct {
   uint32_t hAdapter;
   uint32_t Type;
   void    *pPrivateDriverData;
   uint32_t PrivateDriverDataSize;
} d3dkmt_query_adapter_info_t;

typedef struct {
   uint32_t PhysicalAdapterIndex;
   uint32_t VendorID;
   uint32_t DeviceID;
   uint32_t SubVendorID;
   uint32_t SubSystemID;
   uint32_t RevisionID;
   uint32_t BusType;
} d3dkmt_query_device_ids_t;

typedef uint32_t (*pfn_query_adapter_info_t)(const d3dkmt_query_adapter_info_t *);

static _Atomic(pfn_query_adapter_info_t) g_orig_qai = NULL;
static pthread_mutex_t g_patch_mtx = PTHREAD_MUTEX_INITIALIZER;
static bool g_win32u_hags_patched = false;
static bool g_raw_cpu_opt = true;
static bool g_opt_no_yield = true;
static bool g_opt_inproc_prio = true;
static bool g_opt_win32u_cache = true;
static bool g_hags_log = false;
static bool g_cpu_log = false;
static bool g_is_wineserver = false;
static long g_page_sz = 4096;

static bool env_enabled_default_on(const char *name) {
   const char *e = getenv(name);
   if (!e || !e[0]) return true;
   return !(e[0] == '0' && e[1] == '\0');
}

static bool env_enabled_default_off(const char *name) {
   const char *e = getenv(name);
   return (e && e[0] == '1') ? true : false;
}

static const char *path_basename_any(const char *p) {
   if (!p) return "";
   const char *last = p;
   for (const char *s = p; *s; s++) {
      if (*s == '/' || *s == '\\') last = s + 1;
   }
   return last;
}

/* =========================================================================
 * Feature 0: HAGS / WDDM 3.0 QueryAdapterInfo shim (x86_64 & arm64 safe)
 * ========================================================================= */
static uint32_t shim_NtGdiDdDDIQueryAdapterInfo(const d3dkmt_query_adapter_info_t *desc) {
   pfn_query_adapter_info_t orig = atomic_load_explicit(&g_orig_qai, memory_order_acquire);
   if (!desc || !desc->hAdapter || !desc->pPrivateDriverData) {
      return orig ? orig(desc) : STATUS_INVALID_PARAMETER;
   }

   switch (desc->Type) {
   case 11U: /* KMTQAITYPE_ADAPTERTYPE */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 0x00000003U; /* RenderSupported | DisplaySupported */
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (g_hags_log)
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(ADAPTERTYPE=11) -> 0x%x (OK)\n", v);
         return 0U;
      }
      break;

   case 13U: /* KMTQAITYPE_DRIVERVERSION */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 3000U; /* KMT_DRIVERVERSION_WDDM_3_0 */
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (g_hags_log)
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(DRIVERVERSION=13) -> %u (WDDM 3.0, OK)\n", v);
         return 0U;
      }
      break;

   case 28U: /* KMTQAITYPE_WDDM_2_0_CAPS */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 0x00000001U; /* Support64BitAtomics */
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (g_hags_log)
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(WDDM_2_0_CAPS=28) -> 0x%x (OK)\n", v);
         return 0U;
      }
      break;

   case 29U: /* KMTQAITYPE_PHYSICALADAPTERCOUNT */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 1U;
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (g_hags_log)
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(PHYSICALADAPTERCOUNT=29) -> %u (OK)\n", v);
         return 0U;
      }
      break;

   case 31U: /* KMTQAITYPE_PHYSICALADAPTERDEVICEIDS */
      if (desc->PrivateDriverDataSize >= sizeof(d3dkmt_query_device_ids_t)) {
         d3dkmt_query_device_ids_t ids;
         memset(&ids, 0, sizeof(ids));
         ids.VendorID    = 0x10DEU; /* NVIDIA */
         ids.DeviceID    = 0x2F04U; /* RTX 5070 */
         ids.SubVendorID = 0x10DEU;
         ids.SubSystemID = 0x2F04U;
         ids.RevisionID  = 0xA1U;
         ids.BusType     = 1U; /* PCIe */
         memcpy(desc->pPrivateDriverData, &ids, sizeof(ids));
         if (g_hags_log)
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(PHYSICALADAPTERDEVICEIDS=31) -> 10de:2f04 (OK)\n");
         return 0U;
      }
      break;

   case 70U: /* KMTQAITYPE_WDDM_2_7_CAPS */
      if (desc->PrivateDriverDataSize >= 4U) {
         /* bit0=HwSchSupported, bit1=HwSchEnabled, bit2=HwSchEnabledByDefault */
         uint32_t v = 0x00000007U;
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (g_hags_log)
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(WDDM_2_7_CAPS=70) -> 0x%x (HAGS ON, OK)\n", v);
         return 0U;
      }
      break;

   case 75U: /* KMTQAITYPE_WDDM_2_9_CAPS */
      if (desc->PrivateDriverDataSize >= 4U) {
         /* bits 0..1=HwSchSupportState(2=Supported), bit 2=HwSchEnabled(1) */
         uint32_t v = 0x00000006U;
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (g_hags_log)
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(WDDM_2_9_CAPS=75) -> 0x%x (OK)\n", v);
         return 0U;
      }
      break;

   default:
      break;
   }

   uint32_t st = orig ? orig(desc) : 0xC0000002U;
   if (g_hags_log) {
      fprintf(stderr, "[hags-shim] QueryAdapterInfo(Type=%u size=%u) -> passthrough 0x%08x\n",
              desc->Type, desc->PrivateDriverDataSize, st);
   }
   return st;
}

/* =========================================================================
 * dyld-lock-safe Mach-O LC_SYMTAB lookup & __DATA / __DATA_CONST swapper
 * ========================================================================= */
typedef struct {
   const struct nlist_64 *syms;
   uint32_t               nsyms;
   const char            *strs;
   uint32_t               strsize;
   intptr_t               slide;
} symtab_view_t;

static bool extract_symtab_view(const struct mach_header_64 *mh, intptr_t slide, symtab_view_t *out) {
   const struct segment_command_64 *linkedit = NULL;
   const struct symtab_command *symtab = NULL;

   const uint8_t *cmd_ptr = (const uint8_t *)(mh + 1);
   for (uint32_t i = 0; i < mh->ncmds; i++) {
      const struct load_command *lc = (const struct load_command *)cmd_ptr;
      if (lc->cmdsize < sizeof(struct load_command)) return false;
      if (lc->cmd == LC_SEGMENT_64) {
         const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
         if (strncmp(seg->segname, "__LINKEDIT", 16) == 0) {
            linkedit = seg;
         }
      } else if (lc->cmd == LC_SYMTAB) {
         symtab = (const struct symtab_command *)lc;
      }
      cmd_ptr += lc->cmdsize;
   }
   if (!linkedit || !symtab || symtab->nsyms == 0 || symtab->strsize == 0) return false;
   if (symtab->symoff < linkedit->fileoff || symtab->stroff < linkedit->fileoff) return false;
   uint64_t sym_rel = (uint64_t)(symtab->symoff - linkedit->fileoff);
   uint64_t str_rel = (uint64_t)(symtab->stroff - linkedit->fileoff);
   uint64_t sym_bytes = (uint64_t)symtab->nsyms * sizeof(struct nlist_64);
   if (sym_rel + sym_bytes > linkedit->vmsize) return false;
   if (str_rel + (uint64_t)symtab->strsize > linkedit->vmsize) return false;

   uintptr_t linkedit_base = (uintptr_t)linkedit->vmaddr + (uintptr_t)slide - (uintptr_t)linkedit->fileoff;
   out->syms    = (const struct nlist_64 *)(linkedit_base + symtab->symoff);
   out->nsyms   = symtab->nsyms;
   out->strs    = (const char *)(linkedit_base + symtab->stroff);
   out->strsize = symtab->strsize;
   out->slide   = slide;
   return true;
}

static void *find_defined_sym(const symtab_view_t *sv, const char *name) {
   for (uint32_t i = 0; i < sv->nsyms; i++) {
      const struct nlist_64 *nl = &sv->syms[i];
      if ((nl->n_type & N_TYPE) != N_SECT) continue;
      if (nl->n_value == 0) continue;
      uint32_t sidx = nl->n_un.n_strx;
      if (sidx == 0 || sidx >= sv->strsize) continue;
      if (strcmp(sv->strs + sidx, name) == 0) {
         return (void *)((uintptr_t)nl->n_value + (uintptr_t)sv->slide);
      }
   }
   return NULL;
}

static int swap_data_slot(const struct mach_header_64 *mh, intptr_t slide, void *orig_fn, void *new_fn) {
   if (!orig_fn || !new_fn) return 0;
   int replaced = 0;
   size_t page_sz = (size_t)(g_page_sz > 0 ? g_page_sz : 4096);

   const uint8_t *cmd_ptr = (const uint8_t *)(mh + 1);
   for (uint32_t i = 0; i < mh->ncmds; i++) {
      const struct load_command *lc = (const struct load_command *)cmd_ptr;
      if (lc->cmd == LC_SEGMENT_64) {
         const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
         bool is_data = (strncmp(seg->segname, "__DATA", 16) == 0);
         bool is_const = (strncmp(seg->segname, "__DATA_CONST", 16) == 0);
         if (is_data || is_const) {
            uintptr_t base = (uintptr_t)seg->vmaddr + (uintptr_t)slide;
            size_t len = (size_t)(seg->filesize > 0 && seg->filesize <= seg->vmsize ? seg->filesize : seg->vmsize);
            for (size_t off = 0; off + sizeof(void *) <= len; off += sizeof(void *)) {
               void **slot = (void **)(base + off);
               if (*slot == orig_fn) {
                  uintptr_t pg = (uintptr_t)slot & ~(uintptr_t)(page_sz - 1);
                  if (is_const) {
                     mprotect((void *)pg, page_sz, PROT_READ | PROT_WRITE);
                  }
                  *slot = new_fn;
                  if (is_const) {
                     mprotect((void *)pg, page_sz, PROT_READ);
                  }
                  replaced++;
               }
            }
         }
      }
      cmd_ptr += lc->cmdsize;
   }
   return replaced;
}

#if defined(__x86_64__)
/* =========================================================================
 * x86_64 Wine Client Hooks (Fixes 1, 2, 3 + Client Thread QoS)
 * ========================================================================= */
typedef struct {
   int32_t   ExitStatus;
   int32_t   _pad0;
   void     *TebBaseAddress;
   uintptr_t UniqueProcess;
   uintptr_t UniqueThread;
   uint64_t  AffinityMask;
   int32_t   Priority;
   int32_t   BasePriority;
} win64_tbi_t;

typedef void    *(*pfn_nt_current_teb_t)(void);
typedef uint32_t (*pfn_nt_yield_t)(void);
typedef uint32_t (*pfn_nt_set_info_thread_t)(void *handle, uint32_t info_class, const void *data, uint32_t len);
typedef uint32_t (*pfn_nt_query_info_thread_t)(void *handle, uint32_t info_class, void *data, uint32_t len, uint32_t *ret_len);
typedef uint32_t (*pfn_nt_wait_single_t)(void *handle, uint8_t alertable, const int64_t *timeout);
typedef uint32_t (*pfn_nt_wait_multi_t)(uint32_t count, void *const *handles, uint32_t wait_type, uint8_t alertable, const int64_t *timeout);
typedef uint32_t (*pfn_nt_wait_alert_tid_t)(void *address, const int64_t *timeout);

typedef void    *(*pfn_window_from_point_t)(int32_t x, int32_t y);
typedef void    *(*pfn_get_foreground_window_t)(void);
typedef int32_t  (*pfn_redraw_window_t)(void *hwnd, const void *rect, void *hrgn, uint32_t flags);
typedef int32_t  (*pfn_validate_rect_t)(void *hwnd, const void *rect);
typedef int32_t  (*pfn_invalidate_rect_t)(void *hwnd, const void *rect, int32_t erase);
typedef int32_t  (*pfn_destroy_window_t)(void *hwnd);
typedef int32_t  (*pfn_show_window_t)(void *hwnd, int32_t cmd);
typedef int32_t  (*pfn_move_window_t)(void *hwnd, int32_t x, int32_t y, int32_t w, int32_t h, int32_t repaint);

static _Atomic(pfn_nt_current_teb_t)       g_orig_nt_current_teb = NULL;
static _Atomic(pfn_nt_yield_t)             g_orig_nt_yield = NULL;
static _Atomic(pfn_nt_set_info_thread_t)   g_orig_nt_set_info_thread = NULL;
static _Atomic(pfn_nt_query_info_thread_t) g_orig_nt_query_info_thread = NULL;
static _Atomic(pfn_nt_wait_single_t)       g_orig_nt_wait_single = NULL;
static _Atomic(pfn_nt_wait_multi_t)        g_orig_nt_wait_multi = NULL;
static _Atomic(pfn_nt_wait_alert_tid_t)    g_orig_nt_wait_alert_tid = NULL;
static _Atomic uint32_t                    g_tid_prio_epoch = 1U;

static _Atomic(pfn_get_foreground_window_t) g_orig_get_foreground_window = NULL;
static _Atomic(pfn_window_from_point_t)     g_orig_window_from_point = NULL;
static _Atomic(pfn_redraw_window_t)         g_orig_redraw_window = NULL;
static _Atomic(pfn_validate_rect_t)         g_orig_validate_rect = NULL;
static _Atomic(pfn_invalidate_rect_t)       g_orig_invalidate_rect = NULL;
static _Atomic(pfn_destroy_window_t)        g_orig_destroy_window = NULL;
static _Atomic(pfn_show_window_t)           g_orig_show_window = NULL;
static _Atomic(pfn_move_window_t)           g_orig_move_window = NULL;

static bool g_ntdll_patched = false;
static bool g_win32u_cpu_patched = false;
static bool g_is_game_process = false;
static char g_exe_name[96] = "wine";
static mach_timebase_info_data_t g_tb = { 1, 1 };

/* Telemetry counters (updated only via relaxed atomics) */
static _Atomic uint64_t g_cnt_peek_yield_elided = 0;
static _Atomic uint64_t g_cnt_peek_yield_orig = 0;
static _Atomic uint64_t g_cnt_yield_fast = 0;
static _Atomic uint64_t g_cnt_yield_orig = 0;
static _Atomic uint64_t g_cnt_prio_inproc = 0;
static _Atomic uint64_t g_cnt_prio_noop = 0;
static _Atomic uint64_t g_cnt_prio_pass = 0;
static _Atomic uint64_t g_cnt_wfp_hit = 0;
static _Atomic uint64_t g_cnt_wfp_miss = 0;
static _Atomic uint64_t g_cnt_val_hit = 0;
static _Atomic uint64_t g_cnt_val_pass = 0;
static _Atomic uint64_t g_last_log_ns = 0;

/* Per-TID cached priority table (lock-free, 512 slots) */
#define TID_TABLE_SIZE 512U
typedef struct {
   _Atomic uint32_t tid;
   _Atomic int32_t  base_prio;
   _Atomic int32_t  nt_prio;
   _Atomic int32_t  disable_boost;
} tid_state_t;

static tid_state_t g_tid_state[TID_TABLE_SIZE];

/* Per-thread TLS cache */
typedef struct {
   uintptr_t   self_handle;
   uint32_t    self_tid;
   uintptr_t   other_handle;
   uint32_t    other_tid;
   qos_class_t cur_qos;
   int         cur_rel_prio;
   bool        has_qos;
   bool        explicit_prio_set;
   bool        default_qos_applied;
   bool        has_base_prio;
   int32_t     last_base_prio;
   bool        has_nt_prio;
   int32_t     last_nt_prio;
   bool        has_disable_boost;
   int32_t     disable_boost;
   bool        peek_qos_promoted;
   uint64_t    last_peek_ns;
   uint32_t    rapid_peek_streak;
   uint64_t    last_yield_ns;
   uint32_t    rapid_yield_streak;
   uint32_t    seen_prio_epoch;
} thread_tls_t;

static __thread thread_tls_t t_tls;

/* win32u.so layout/paint epochs and caches */
static _Atomic uint32_t g_wnd_layout_epoch = 1U;
static _Atomic uint32_t g_paint_dirty_epoch = 1U;

static os_unfair_lock g_wfp_lock = OS_UNFAIR_LOCK_INIT;
static struct {
   void    *hwnd;
   void    *fg;
   uint64_t ns;
   uint32_t epoch;
   int32_t  x;
   int32_t  y;
} g_wfp;

static os_unfair_lock g_val_lock = OS_UNFAIR_LOCK_INIT;
static struct {
   void        *hwnd;
   uint64_t     ns;
   uint32_t     dirty_epoch;
   bool         has_rect;
   win32_rect_t rect;
} g_val_slots[8];
static uint32_t g_val_rr = 0U;

static inline uint64_t shim_now_ns(void) {
   uint64_t t = mach_continuous_time();
   if (g_tb.numer == g_tb.denom) return t;
   return (uint64_t)(((__uint128_t)t * g_tb.numer) / g_tb.denom);
}

static void shim_log_counters(const char *reason) {
   if (!g_cpu_log) return;
   fprintf(stderr,
           "[cpu-shim] %s pid=%d exe=%s game=%d peek_elided=%llu peek_orig=%llu yield_fast=%llu yield_orig=%llu "
           "prio_inproc=%llu prio_noop=%llu prio_pass=%llu wfp_hit=%llu wfp_miss=%llu "
           "val_hit=%llu val_pass=%llu\n",
           reason, (int)getpid(), g_exe_name, (int)g_is_game_process,
           (unsigned long long)atomic_load_explicit(&g_cnt_peek_yield_elided, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_peek_yield_orig, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_yield_fast, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_yield_orig, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_prio_inproc, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_prio_noop, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_prio_pass, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_wfp_hit, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_wfp_miss, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_val_hit, memory_order_relaxed),
           (unsigned long long)atomic_load_explicit(&g_cnt_val_pass, memory_order_relaxed));
}

static inline void shim_log_tick_maybe(uint64_t now) {
   if (!g_cpu_log || !g_is_game_process) return;
   uint64_t last = atomic_load_explicit(&g_last_log_ns, memory_order_relaxed);
   if (now - last < 5000000000ULL) return;
   if (atomic_compare_exchange_weak_explicit(&g_last_log_ns, &last, now,
                                             memory_order_relaxed, memory_order_relaxed)) {
      shim_log_counters("stats");
   }
}

static tid_state_t *tid_slot_find(uint32_t tid, bool create) {
   if (tid == 0U) return NULL;
   uint32_t h = (tid * 2654435761U) >> 23;
   for (uint32_t i = 0; i < TID_TABLE_SIZE; i++) {
      uint32_t idx = (h + i) & (TID_TABLE_SIZE - 1U);
      uint32_t cur = atomic_load_explicit(&g_tid_state[idx].tid, memory_order_relaxed);
      if (cur == tid) return &g_tid_state[idx];
      if (cur == 0U) {
         if (!create) return NULL;
         uint32_t exp = 0U;
         if (atomic_compare_exchange_strong_explicit(&g_tid_state[idx].tid, &exp, tid,
                                                     memory_order_acq_rel, memory_order_relaxed)) {
            return &g_tid_state[idx];
         }
         if (exp == tid) return &g_tid_state[idx];
      }
   }
   return NULL;
}

static void apply_self_qos(qos_class_t qos, int rel_prio) {
   if (!t_tls.has_qos || t_tls.cur_qos != qos || t_tls.cur_rel_prio != rel_prio) {
      (void)pthread_set_qos_class_self_np(qos, rel_prio);
      t_tls.cur_qos = qos;
      t_tls.cur_rel_prio = rel_prio;
      t_tls.has_qos = true;
   }
}

static void map_win32_base_prio_to_qos(int32_t eff, qos_class_t *out_qos, int *out_rel) {
   /* Use QOS_CLASS_UTILITY for <= -1 so XNU places background workers on E-cores
    * without triggering Darwin-BG disk/I/O throttling. */
   if (eff >= 1) {
      *out_qos = QOS_CLASS_USER_INTERACTIVE;
      *out_rel = 0;
   } else if (eff == 0) {
      *out_qos = QOS_CLASS_USER_INITIATED;
      *out_rel = 0;
   } else if (eff == -1) {
      *out_qos = QOS_CLASS_UTILITY;
      *out_rel = 0;
   } else {
      *out_qos = QOS_CLASS_UTILITY;
      *out_rel = -12;
   }
}

static void map_nt_prio_to_qos(int32_t prio, qos_class_t *out_qos, int *out_rel) {
   if (prio >= 10) {
      *out_qos = QOS_CLASS_USER_INTERACTIVE;
      *out_rel = 0;
   } else if (prio >= 8) {
      *out_qos = QOS_CLASS_USER_INITIATED;
      *out_rel = 0;
   } else if (prio == 7) {
      *out_qos = QOS_CLASS_UTILITY;
      *out_rel = 0;
   } else {
      *out_qos = QOS_CLASS_UTILITY;
      *out_rel = -12;
   }
}

static inline uint32_t fast_current_win32_tid(void) {
   if (t_tls.self_tid != 0U) return t_tls.self_tid;
   pfn_nt_current_teb_t teb_fn = atomic_load_explicit(&g_orig_nt_current_teb, memory_order_relaxed);
   if (teb_fn) {
      const uint8_t *teb = (const uint8_t *)teb_fn();
      if (teb) {
         uintptr_t ut = 0;
         memcpy(&ut, teb + 0x48, sizeof(ut));
         if (ut != 0) {
            t_tls.self_tid = (uint32_t)ut;
            return t_tls.self_tid;
         }
      }
   }
   return 0U;
}

static bool is_bg_thread_name(const char *tname) {
   if (!tname || !tname[0]) return false;
   if (strncasecmp(tname, "wine_", 5) == 0) return true;
   return (strcasestr(tname, "background") != NULL ||
           strcasestr(tname, "precompile") != NULL ||
           strcasestr(tname, "telemetry") != NULL ||
           strcasestr(tname, "analytics") != NULL ||
           strcasestr(tname, "crash") != NULL);
}

static void maybe_apply_deferred_thread_qos(void) {
   if (!g_is_game_process || pthread_main_np() != 0)
      return;
   uint32_t cur_ep = atomic_load_explicit(&g_tid_prio_epoch, memory_order_relaxed);
   if (t_tls.explicit_prio_set && t_tls.seen_prio_epoch == cur_ep)
      return;
   if (t_tls.default_qos_applied && t_tls.seen_prio_epoch == cur_ep)
      return;
   t_tls.seen_prio_epoch = cur_ep;

   uint32_t tid = fast_current_win32_tid();
   if (tid != 0U) {
      tid_state_t *ts = tid_slot_find(tid, false);
      if (ts) {
         int32_t bp = atomic_load_explicit(&ts->base_prio, memory_order_relaxed);
         if (bp != INT32_MIN) {
            qos_class_t qos = QOS_CLASS_USER_INITIATED;
            int rel_p = 0;
            map_win32_base_prio_to_qos(bp, &qos, &rel_p);
            apply_self_qos(qos, rel_p);
            t_tls.last_base_prio = bp;
            t_tls.has_base_prio = true;
            t_tls.explicit_prio_set = true;
            t_tls.default_qos_applied = true;
            return;
         }
         int32_t np = atomic_load_explicit(&ts->nt_prio, memory_order_relaxed);
         if (np != INT32_MIN) {
            qos_class_t qos = QOS_CLASS_USER_INITIATED;
            int rel_p = 0;
            map_nt_prio_to_qos(np, &qos, &rel_p);
            apply_self_qos(qos, rel_p);
            t_tls.last_nt_prio = np;
            t_tls.has_nt_prio = true;
            t_tls.explicit_prio_set = true;
            t_tls.default_qos_applied = true;
            return;
         }
      }
   }
   if (t_tls.explicit_prio_set || t_tls.default_qos_applied)
      return;

   /* Engine-agnostic game thread QoS placement:
    * Keep explicitly named background/precompile/telemetry pools on E-cores (UTILITY),
    * and promote normal-priority active game workers from DEFAULT onto P-cores (USER_INITIATED). */
   char tname[64];
   tname[0] = '\0';
   if (pthread_getname_np(pthread_self(), tname, sizeof(tname)) == 0 && is_bg_thread_name(tname)) {
      apply_self_qos(QOS_CLASS_UTILITY, -12);
   } else {
      apply_self_qos(QOS_CLASS_USER_INITIATED, 0);
   }
   t_tls.default_qos_applied = true;
}

/* Fix #1A: win32u.so!NtUserPeekMessage -> _NtYieldExecution (__DATA_CONST,__got)
 * Elide the unconditional empty-queue swtch_pri(0) on single per-frame PeekMessage
 * polls (dt >= 250 us, e.g. UE5 GameThread), while immediately yielding when a
 * coordinator thread spins on PeekMessage waiting for worker threads (dt < 250 us,
 * e.g. REDengine GameThread waiting on redDispatcher1..9). */
static uint32_t shim_win32u_PeekMessage_Yield(void) {
   if (g_is_game_process && !t_tls.peek_qos_promoted && !t_tls.explicit_prio_set) {
      /* Match worker dispatcher P-core tier (USER_INITIATED) rather than
       * USER_INTERACTIVE so a PeekMessage wait loop cannot preempt workers. */
      apply_self_qos(QOS_CLASS_USER_INITIATED, 0);
      t_tls.peek_qos_promoted = true;
   }
   uint64_t now = shim_now_ns();
   uint64_t dt = now - t_tls.last_peek_ns;
   t_tls.last_peek_ns = now;
   if (dt < 250000ULL) {
      pfn_nt_yield_t orig = atomic_load_explicit(&g_orig_nt_yield, memory_order_relaxed);
      atomic_fetch_add_explicit(&g_cnt_peek_yield_orig, 1ULL, memory_order_relaxed);
      shim_log_tick_maybe(now);
      return orig ? orig() : 0U;
   }
   __builtin_ia32_pause();
   atomic_fetch_add_explicit(&g_cnt_peek_yield_elided, 1ULL, memory_order_relaxed);
   shim_log_tick_maybe(now);
   return 0U;
}

/* Fix #1B: PE SwitchToThread() -> ntdll.so!NtYieldExecution
 * Under Rosetta 2 on Apple Silicon, __builtin_ia32_pause() lowers to a 1-cycle ARM64
 * yield NOP (~0.25 ns), and XNU sched_yield() calls swtch_pri(0) which depresses the
 * thread to Mach priority 0 for up to 10 ms (~190k CSW/s on multi-worker engines).
 * Progressive user-space pause across streaks 1..31 followed by a clean 15 us nanosleep
 * on streak 32 yields the core cleanly without priority-0 depression! */
static uint32_t shim_NtYieldExecution(void) {
   maybe_apply_deferred_thread_qos();

   uint64_t now = shim_now_ns();
   uint64_t dt = now - t_tls.last_yield_ns;
   t_tls.last_yield_ns = now;
   if (dt < 50000ULL) {
      uint32_t streak = ++t_tls.rapid_yield_streak;
      if (streak >= 32U) {
         t_tls.rapid_yield_streak = 0U;
         struct timespec ts = { 0, 15000 };
         nanosleep(&ts, NULL);
         atomic_fetch_add_explicit(&g_cnt_yield_orig, 1ULL, memory_order_relaxed);
         shim_log_tick_maybe(now);
         return 0U;
      }
      uint32_t spins = (streak < 8U) ? 32U : ((streak < 16U) ? 64U : 128U);
      for (uint32_t i = 0; i < spins; i++) {
         __builtin_ia32_pause();
      }
      atomic_fetch_add_explicit(&g_cnt_yield_fast, 1ULL, memory_order_relaxed);
      shim_log_tick_maybe(now);
      return STATUS_NO_YIELD_PERFORMED;
   }

   t_tls.rapid_yield_streak = 0U;
   for (int i = 0; i < 16; i++) {
      __builtin_ia32_pause();
   }
   atomic_fetch_add_explicit(&g_cnt_yield_fast, 1ULL, memory_order_relaxed);
   shim_log_tick_maybe(now);
   return STATUS_NO_YIELD_PERFORMED;
}

static inline void fast_sync_check_thread_qos(void) {
   if (__builtin_expect(g_is_game_process, 1)) {
      uint32_t ep = atomic_load_explicit(&g_tid_prio_epoch, memory_order_relaxed);
      if (__builtin_expect(t_tls.seen_prio_epoch != ep || (!t_tls.default_qos_applied && !t_tls.explicit_prio_set), 0))
         maybe_apply_deferred_thread_qos();
   }
}

static uint32_t shim_NtWaitForSingleObject(void *handle, uint8_t alertable, const int64_t *timeout) {
   fast_sync_check_thread_qos();
   pfn_nt_wait_single_t orig = atomic_load_explicit(&g_orig_nt_wait_single, memory_order_relaxed);
   return orig ? orig(handle, alertable, timeout) : STATUS_INVALID_PARAMETER;
}

static uint32_t shim_NtWaitForMultipleObjects(uint32_t count, void *const *handles, uint32_t wait_type,
                                              uint8_t alertable, const int64_t *timeout) {
   fast_sync_check_thread_qos();
   pfn_nt_wait_multi_t orig = atomic_load_explicit(&g_orig_nt_wait_multi, memory_order_relaxed);
   return orig ? orig(count, handles, wait_type, alertable, timeout) : STATUS_INVALID_PARAMETER;
}

static uint32_t shim_NtWaitForAlertByThreadId(void *address, const int64_t *timeout) {
   fast_sync_check_thread_qos();
   pfn_nt_wait_alert_tid_t orig = atomic_load_explicit(&g_orig_nt_wait_alert_tid, memory_order_relaxed);
   return orig ? orig(address, timeout) : STATUS_INVALID_PARAMETER;
}

/* Fix #2: In-process NtSetInformationThread / NtQueryInformationThread */
static bool resolve_target_thread(void *handle, bool *out_is_self, uint32_t *out_tid, uint32_t *out_err) {
   *out_err = 0U;
   if ((intptr_t)handle == -2) {
      *out_is_self = true;
      *out_tid = fast_current_win32_tid();
      return true;
   }
   if (handle != NULL && (uintptr_t)handle == t_tls.self_handle) {
      *out_is_self = true;
      *out_tid = fast_current_win32_tid();
      return true;
   }
   if (handle != NULL && (uintptr_t)handle == t_tls.other_handle && t_tls.other_tid != 0U) {
      *out_is_self = false;
      *out_tid = t_tls.other_tid;
      return true;
   }

   pfn_nt_query_info_thread_t qfn = atomic_load_explicit(&g_orig_nt_query_info_thread, memory_order_acquire);
   if (!qfn) {
      *out_is_self = false;
      *out_tid = 0U;
      return false;
   }

   if (fast_current_win32_tid() == 0U) {
      win64_tbi_t self_tbi;
      memset(&self_tbi, 0, sizeof(self_tbi));
      if (qfn((void *)(intptr_t)-2, 0U, &self_tbi, (uint32_t)sizeof(self_tbi), NULL) == 0U) {
         t_tls.self_tid = (uint32_t)self_tbi.UniqueThread;
      }
   }

   win64_tbi_t tbi;
   memset(&tbi, 0, sizeof(tbi));
   uint32_t qst = qfn(handle, 0U, &tbi, (uint32_t)sizeof(tbi), NULL);
   if (qst != 0U) {
      *out_err = qst;
      return false;
   }

   uint32_t tid = (uint32_t)tbi.UniqueThread;
   if (t_tls.self_tid != 0U && tid == t_tls.self_tid) {
      t_tls.self_handle = (uintptr_t)handle;
      *out_is_self = true;
      *out_tid = tid;
   } else {
      t_tls.other_handle = (uintptr_t)handle;
      t_tls.other_tid = tid;
      *out_is_self = false;
      *out_tid = tid;
   }
   return true;
}

static uint32_t shim_NtSetInformationThread(void *handle, uint32_t info_class, const void *data, uint32_t len) {
   pfn_nt_set_info_thread_t orig = atomic_load_explicit(&g_orig_nt_set_info_thread, memory_order_acquire);
   if (!orig) return 0xC0000002U;

   if (info_class == 3U) { /* ThreadBasePriority */
      if (!data || len != 4U) return STATUS_INVALID_PARAMETER;
      int32_t val = 0;
      memcpy(&val, data, 4U);
      int32_t eff = val;
      if (val == 0x00010000) {
         eff = -2; /* THREAD_MODE_BACKGROUND_BEGIN */
      } else if (val == 0x00020000) {
         eff = 0;  /* THREAD_MODE_BACKGROUND_END */
      } else if (val < -15 || val > 15) {
         atomic_fetch_add_explicit(&g_cnt_prio_pass, 1ULL, memory_order_relaxed);
         return orig(handle, info_class, data, len);
      }

      bool is_self = false;
      uint32_t tid = 0U, err = 0U;
      if (!resolve_target_thread(handle, &is_self, &tid, &err)) {
         if (err != 0U) return err;
         atomic_fetch_add_explicit(&g_cnt_prio_pass, 1ULL, memory_order_relaxed);
         return orig(handle, info_class, data, len);
      }

      if (is_self) {
         if (t_tls.has_base_prio && t_tls.last_base_prio == eff) {
            atomic_fetch_add_explicit(&g_cnt_prio_noop, 1ULL, memory_order_relaxed);
            return 0U;
         }
         qos_class_t qos = QOS_CLASS_USER_INITIATED;
         int rel_p = 0;
         map_win32_base_prio_to_qos(eff, &qos, &rel_p);
         apply_self_qos(qos, rel_p);
         t_tls.explicit_prio_set = true;
         t_tls.last_base_prio = eff;
         t_tls.has_base_prio = true;
         if (tid != 0U) {
            tid_state_t *ts = tid_slot_find(tid, true);
            if (ts) atomic_store_explicit(&ts->base_prio, eff, memory_order_relaxed);
         }
         atomic_fetch_add_explicit(&g_cnt_prio_inproc, 1ULL, memory_order_relaxed);
         return 0U;
      }

      tid_state_t *ts = (tid != 0U) ? tid_slot_find(tid, true) : NULL;
      if (ts && atomic_load_explicit(&ts->base_prio, memory_order_relaxed) == eff) {
         atomic_fetch_add_explicit(&g_cnt_prio_noop, 1ULL, memory_order_relaxed);
         return 0U;
      }
      atomic_fetch_add_explicit(&g_cnt_prio_pass, 1ULL, memory_order_relaxed);
      uint32_t st = orig(handle, info_class, data, len);
      if (st == 0U && ts) {
         atomic_store_explicit(&ts->base_prio, eff, memory_order_relaxed);
         atomic_fetch_add_explicit(&g_tid_prio_epoch, 1U, memory_order_relaxed);
      }
      return st;
   }

   if (info_class == 2U) { /* ThreadPriority */
      if (!data || len != 4U) return STATUS_INVALID_PARAMETER;
      int32_t prio = 0;
      memcpy(&prio, data, 4U);
      if (prio < 1 || prio > 31) {
         atomic_fetch_add_explicit(&g_cnt_prio_pass, 1ULL, memory_order_relaxed);
         return orig(handle, info_class, data, len);
      }

      bool is_self = false;
      uint32_t tid = 0U, err = 0U;
      if (!resolve_target_thread(handle, &is_self, &tid, &err)) {
         if (err != 0U) return err;
         atomic_fetch_add_explicit(&g_cnt_prio_pass, 1ULL, memory_order_relaxed);
         return orig(handle, info_class, data, len);
      }

      if (is_self) {
         if (t_tls.has_nt_prio && t_tls.last_nt_prio == prio) {
            atomic_fetch_add_explicit(&g_cnt_prio_noop, 1ULL, memory_order_relaxed);
            return 0U;
         }
         qos_class_t qos = QOS_CLASS_USER_INITIATED;
         int rel_p = 0;
         map_nt_prio_to_qos(prio, &qos, &rel_p);
         apply_self_qos(qos, rel_p);
         t_tls.explicit_prio_set = true;
         t_tls.last_nt_prio = prio;
         t_tls.has_nt_prio = true;
         if (tid != 0U) {
            tid_state_t *ts = tid_slot_find(tid, true);
            if (ts) atomic_store_explicit(&ts->nt_prio, prio, memory_order_relaxed);
         }
         atomic_fetch_add_explicit(&g_cnt_prio_inproc, 1ULL, memory_order_relaxed);
         return 0U;
      }

      tid_state_t *ts = (tid != 0U) ? tid_slot_find(tid, true) : NULL;
      if (ts && atomic_load_explicit(&ts->nt_prio, memory_order_relaxed) == prio) {
         atomic_fetch_add_explicit(&g_cnt_prio_noop, 1ULL, memory_order_relaxed);
         return 0U;
      }
      atomic_fetch_add_explicit(&g_cnt_prio_pass, 1ULL, memory_order_relaxed);
      uint32_t st = orig(handle, info_class, data, len);
      if (st == 0U && ts) {
         atomic_store_explicit(&ts->nt_prio, prio, memory_order_relaxed);
         atomic_fetch_add_explicit(&g_tid_prio_epoch, 1U, memory_order_relaxed);
      }
      return st;
   }

   if (info_class == 14U) { /* ThreadPriorityBoost */
      if (!data || len != 4U) return STATUS_INVALID_PARAMETER;
      uint32_t raw = 0U;
      memcpy(&raw, data, 4U);
      int32_t dis = raw ? 1 : 0;

      bool is_self = false;
      uint32_t tid = 0U, err = 0U;
      if (!resolve_target_thread(handle, &is_self, &tid, &err)) {
         if (err != 0U) return err;
         atomic_fetch_add_explicit(&g_cnt_prio_pass, 1ULL, memory_order_relaxed);
         return orig(handle, info_class, data, len);
      }

      if (is_self) {
         t_tls.disable_boost = dis;
         t_tls.has_disable_boost = true;
      }
      if (tid != 0U) {
         tid_state_t *ts = tid_slot_find(tid, true);
         if (ts) atomic_store_explicit(&ts->disable_boost, dis, memory_order_relaxed);
      }
      atomic_fetch_add_explicit(&g_cnt_prio_inproc, 1ULL, memory_order_relaxed);
      return 0U;
   }

   if (info_class == 49U && data && len == 12U) { /* ThreadPowerThrottlingState (EcoQoS) */
      if ((intptr_t)handle == -2 || (handle != NULL && (uintptr_t)handle == t_tls.self_handle)) {
         uint32_t w[3];
         memcpy(w, data, sizeof(w));
         if (w[1] & 1U) {
            if (w[2] & 1U) {
               apply_self_qos(QOS_CLASS_UTILITY, -8);
            } else {
               apply_self_qos(QOS_CLASS_USER_INITIATED, 0);
            }
            t_tls.explicit_prio_set = true;
         }
      }
   }

   return orig(handle, info_class, data, len);
}

static uint32_t shim_NtQueryInformationThread(void *handle, uint32_t info_class, void *data, uint32_t len, uint32_t *ret_len) {
   pfn_nt_query_info_thread_t orig = atomic_load_explicit(&g_orig_nt_query_info_thread, memory_order_acquire);
   if (!orig) return 0xC0000002U;

   if (info_class == 14U && data && len == 4U) {
      bool is_self = ((intptr_t)handle == -2 || (handle != NULL && (uintptr_t)handle == t_tls.self_handle));
      if (is_self && t_tls.has_disable_boost) {
         uint32_t v = (uint32_t)t_tls.disable_boost;
         memcpy(data, &v, 4U);
         if (ret_len) *ret_len = 4U;
         return 0U;
      }
   }

   uint32_t st = orig(handle, info_class, data, len, ret_len);
   if (st == 0U && info_class == 0U && data && len >= sizeof(win64_tbi_t)) {
      win64_tbi_t *tbi = (win64_tbi_t *)data;
      bool is_self = ((intptr_t)handle == -2 || (handle != NULL && (uintptr_t)handle == t_tls.self_handle));
      if (is_self) {
         if (t_tls.has_base_prio) tbi->BasePriority = t_tls.last_base_prio;
         if (t_tls.has_nt_prio)   tbi->Priority     = t_tls.last_nt_prio;
      } else {
         tid_state_t *ts = tid_slot_find((uint32_t)tbi->UniqueThread, false);
         if (ts) {
            int32_t bp = atomic_load_explicit(&ts->base_prio, memory_order_relaxed);
            int32_t np = atomic_load_explicit(&ts->nt_prio, memory_order_relaxed);
            if (bp != INT32_MIN) tbi->BasePriority = bp;
            if (np != INT32_MIN) tbi->Priority     = np;
         }
      }
   }
   return st;
}

/* Fix #3: win32u.so NtUserWindowFromPoint & NtUserValidateRect/RedrawWindow caches */
static void *shim_NtUserWindowFromPoint(int32_t x, int32_t y) {
   pfn_window_from_point_t orig = atomic_load_explicit(&g_orig_window_from_point, memory_order_acquire);
   if (!orig) return NULL;

   pfn_get_foreground_window_t fg_fn = atomic_load_explicit(&g_orig_get_foreground_window, memory_order_acquire);
   void *fg = fg_fn ? fg_fn() : NULL;
   uint32_t ep = atomic_load_explicit(&g_wnd_layout_epoch, memory_order_relaxed);
   uint64_t now = shim_now_ns();

   os_unfair_lock_lock(&g_wfp_lock);
   if (g_wfp.hwnd != NULL && g_wfp.fg == fg && g_wfp.epoch == ep) {
      int64_t dx = (int64_t)x - (int64_t)g_wfp.x;
      int64_t dy = (int64_t)y - (int64_t)g_wfp.y;
      if (dx == 0 && dy == 0 && (now - g_wfp.ns) < 4000000ULL) {
         void *hit = g_wfp.hwnd;
         os_unfair_lock_unlock(&g_wfp_lock);
         atomic_fetch_add_explicit(&g_cnt_wfp_hit, 1ULL, memory_order_relaxed);
         shim_log_tick_maybe(now);
         return hit;
      }
      if (fg != NULL && g_wfp.hwnd == fg && x >= 32 && y >= 32 &&
          dx >= -48 && dx <= 48 && dy >= -48 && dy <= 48 &&
          (now - g_wfp.ns) < 2000000ULL) {
         void *hit = g_wfp.hwnd;
         os_unfair_lock_unlock(&g_wfp_lock);
         atomic_fetch_add_explicit(&g_cnt_wfp_hit, 1ULL, memory_order_relaxed);
         shim_log_tick_maybe(now);
         return hit;
      }
   }
   os_unfair_lock_unlock(&g_wfp_lock);

   void *h = orig(x, y);
   os_unfair_lock_lock(&g_wfp_lock);
   g_wfp.hwnd  = h;
   g_wfp.fg    = fg;
   g_wfp.ns    = now;
   g_wfp.epoch = ep;
   g_wfp.x     = x;
   g_wfp.y     = y;
   os_unfair_lock_unlock(&g_wfp_lock);
   atomic_fetch_add_explicit(&g_cnt_wfp_miss, 1ULL, memory_order_relaxed);
   shim_log_tick_maybe(now);
   return h;
}

static bool val_cache_hit(void *hwnd, const win32_rect_t *r, uint32_t dep, uint64_t now) {
   os_unfair_lock_lock(&g_val_lock);
   for (uint32_t i = 0; i < 8U; i++) {
      if (g_val_slots[i].hwnd == hwnd &&
          g_val_slots[i].dirty_epoch == dep &&
          (now - g_val_slots[i].ns) < 33000000ULL) {
         if (!g_val_slots[i].has_rect) {
            /* Full-window validation covers both NULL and any sub-rect */
            os_unfair_lock_unlock(&g_val_lock);
            return true;
         }
         if (r != NULL && memcmp(&g_val_slots[i].rect, r, sizeof(*r)) == 0) {
            os_unfair_lock_unlock(&g_val_lock);
            return true;
         }
      }
   }
   os_unfair_lock_unlock(&g_val_lock);
   return false;
}

static void val_cache_store(void *hwnd, const win32_rect_t *r, uint32_t dep, uint64_t now) {
   os_unfair_lock_lock(&g_val_lock);
   for (uint32_t i = 0; i < 8U; i++) {
      if (g_val_slots[i].hwnd == hwnd) {
         g_val_slots[i].dirty_epoch = dep;
         g_val_slots[i].ns = now;
         g_val_slots[i].has_rect = (r != NULL);
         if (r) g_val_slots[i].rect = *r;
         os_unfair_lock_unlock(&g_val_lock);
         return;
      }
   }
   uint32_t idx = g_val_rr & 7U;
   g_val_rr++;
   g_val_slots[idx].hwnd = hwnd;
   g_val_slots[idx].dirty_epoch = dep;
   g_val_slots[idx].ns = now;
   g_val_slots[idx].has_rect = (r != NULL);
   if (r) g_val_slots[idx].rect = *r;
   os_unfair_lock_unlock(&g_val_lock);
}

static int32_t shim_NtUserValidateRect(void *hwnd, const void *rect) {
   pfn_validate_rect_t orig = atomic_load_explicit(&g_orig_validate_rect, memory_order_acquire);
   if (!orig) return 0;

   if (hwnd != NULL) {
      win32_rect_t rcopy;
      const win32_rect_t *rp = NULL;
      if (rect != NULL) {
         memcpy(&rcopy, rect, sizeof(rcopy));
         rp = &rcopy;
      }
      uint32_t dep = atomic_load_explicit(&g_paint_dirty_epoch, memory_order_relaxed);
      uint64_t now = shim_now_ns();
      if (val_cache_hit(hwnd, rp, dep, now)) {
         atomic_fetch_add_explicit(&g_cnt_val_hit, 1ULL, memory_order_relaxed);
         shim_log_tick_maybe(now);
         return 1;
      }
      int32_t ret = orig(hwnd, rect);
      if (ret) val_cache_store(hwnd, rp, dep, now);
      atomic_fetch_add_explicit(&g_cnt_val_pass, 1ULL, memory_order_relaxed);
      shim_log_tick_maybe(now);
      return ret;
   }

   atomic_fetch_add_explicit(&g_cnt_val_pass, 1ULL, memory_order_relaxed);
   return orig(hwnd, rect);
}

static int32_t shim_NtUserRedrawWindow(void *hwnd, const void *rect, void *hrgn, uint32_t flags) {
   pfn_redraw_window_t orig = atomic_load_explicit(&g_orig_redraw_window, memory_order_acquire);
   if (!orig) return 0;

   if ((flags & RDW_DIRTY_MASK) != 0U) {
      atomic_fetch_add_explicit(&g_paint_dirty_epoch, 1U, memory_order_relaxed);
      atomic_fetch_add_explicit(&g_cnt_val_pass, 1ULL, memory_order_relaxed);
      return orig(hwnd, rect, hrgn, flags);
   }

   if (hwnd != NULL && hrgn == NULL && (flags & RDW_VALIDATE) != 0U &&
       (flags & ~RDW_PURE_VALIDATE_MASK) == 0U) {
      win32_rect_t rcopy;
      const win32_rect_t *rp = NULL;
      if (rect != NULL) {
         memcpy(&rcopy, rect, sizeof(rcopy));
         rp = &rcopy;
      }
      uint32_t dep = atomic_load_explicit(&g_paint_dirty_epoch, memory_order_relaxed);
      uint64_t now = shim_now_ns();
      if (val_cache_hit(hwnd, rp, dep, now)) {
         atomic_fetch_add_explicit(&g_cnt_val_hit, 1ULL, memory_order_relaxed);
         shim_log_tick_maybe(now);
         return 1;
      }
      int32_t ret = orig(hwnd, rect, hrgn, flags);
      if (ret) val_cache_store(hwnd, rp, dep, now);
      atomic_fetch_add_explicit(&g_cnt_val_pass, 1ULL, memory_order_relaxed);
      shim_log_tick_maybe(now);
      return ret;
   }

   atomic_fetch_add_explicit(&g_cnt_val_pass, 1ULL, memory_order_relaxed);
   return orig(hwnd, rect, hrgn, flags);
}

static int32_t shim_NtUserInvalidateRect(void *hwnd, const void *rect, int32_t erase) {
   pfn_invalidate_rect_t orig = atomic_load_explicit(&g_orig_invalidate_rect, memory_order_acquire);
   atomic_fetch_add_explicit(&g_paint_dirty_epoch, 1U, memory_order_relaxed);
   return orig ? orig(hwnd, rect, erase) : 0;
}

static int32_t shim_NtUserDestroyWindow(void *hwnd) {
   pfn_destroy_window_t orig = atomic_load_explicit(&g_orig_destroy_window, memory_order_acquire);
   atomic_fetch_add_explicit(&g_wnd_layout_epoch, 1U, memory_order_relaxed);
   atomic_fetch_add_explicit(&g_paint_dirty_epoch, 1U, memory_order_relaxed);
   return orig ? orig(hwnd) : 0;
}

static int32_t shim_NtUserShowWindow(void *hwnd, int32_t cmd) {
   pfn_show_window_t orig = atomic_load_explicit(&g_orig_show_window, memory_order_acquire);
   atomic_fetch_add_explicit(&g_wnd_layout_epoch, 1U, memory_order_relaxed);
   atomic_fetch_add_explicit(&g_paint_dirty_epoch, 1U, memory_order_relaxed);
   return orig ? orig(hwnd, cmd) : 0;
}

static int32_t shim_NtUserMoveWindow(void *hwnd, int32_t x, int32_t y, int32_t w, int32_t h, int32_t repaint) {
   pfn_move_window_t orig = atomic_load_explicit(&g_orig_move_window, memory_order_acquire);
   atomic_fetch_add_explicit(&g_wnd_layout_epoch, 1U, memory_order_relaxed);
   atomic_fetch_add_explicit(&g_paint_dirty_epoch, 1U, memory_order_relaxed);
   return orig ? orig(hwnd, x, y, w, h, repaint) : 0;
}

static bool is_helper_exe(const char *base) {
   static const char *const k_helpers[] = {
      "steam.exe", "steamwebhelper.exe", "steamservice.exe", "steamerrorreporter.exe",
      "steamsysinfo.exe", "gameoverlayui.exe", "gameoverlayui64.exe",
      "gldriverquery.exe", "gldriverquery64.exe", "vulkandriverquery.exe", "vulkandriverquery64.exe",
      "services.exe", "explorer.exe", "plugplay.exe", "svchost.exe", "rpcss.exe",
      "winedevice.exe", "conhost.exe", "rundll32.exe", "reg.exe", "cmd.exe", "taskkill.exe",
      "crashreporter.exe", "redengineerrorreporter.exe", "crs-handler.exe",
      "redprelauncher.exe", "ueprereqsetup_x64.exe", "vc_redist.x64.exe",
      "launcher.exe", "launcherpatcher.exe", "socialclubhelper.exe",
      "rockstarservice.exe", "rockstarerrorhandler.exe", "playrdr2.exe", "playgtav.exe", "gtavlauncher.exe",
      "wineboot.exe", "winemenubuilder.exe", "start.exe", "wine_input_ctrl.exe", NULL
   };
   for (int i = 0; k_helpers[i]; i++) {
      if (strcasecmp(base, k_helpers[i]) == 0) return true;
   }
   return false;
}

static bool is_utility_bg_exe(const char *base) {
   return (strcasecmp(base, "steamwebhelper.exe") == 0 ||
           strcasecmp(base, "gameoverlayui.exe") == 0 ||
           strcasecmp(base, "gameoverlayui64.exe") == 0 ||
           strcasecmp(base, "socialclubhelper.exe") == 0 ||
           strcasecmp(base, "launcher.exe") == 0 ||
           strcasecmp(base, "launcherpatcher.exe") == 0 ||
           strcasecmp(base, "rockstarservice.exe") == 0);
}

static void classify_wine_client(void) {
   int *argc_p = _NSGetArgc();
   char ***argv_p = _NSGetArgv();
   if (!argc_p || !argv_p || !*argv_p) return;
   int argc = *argc_p;
   char **argv = *argv_p;

   for (int i = 1; i < argc; i++) {
      const char *arg = argv[i];
      if (!arg || !arg[0]) continue;
      size_t len = strlen(arg);
      if (len >= 4 && strcasecmp(arg + len - 4, ".exe") == 0) {
         const char *base = path_basename_any(arg);
         snprintf(g_exe_name, sizeof(g_exe_name), "%s", base);
         if (is_utility_bg_exe(base)) {
            (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            if (g_cpu_log) {
               fprintf(stderr, "[cpu-shim] pid=%d exe=%s -> QOS_CLASS_UTILITY\n", (int)getpid(), g_exe_name);
            }
         } else if (!is_helper_exe(base)) {
            g_is_game_process = true;
            /* Note: on macOS Wine, pthread_main_np() becomes AppKit's CFRunLoopRun
             * thread; the real Win32 GameThread is promoted on its first PeekMessage! */
            if (g_cpu_log) {
               fprintf(stderr, "[cpu-shim] pid=%d exe=%s -> GAME\n", (int)getpid(), g_exe_name);
            }
         }
         break;
      }
   }
}

__attribute__((destructor))
static void wine_shim_fini(void) {
   if (!g_is_wineserver && g_cpu_log && g_is_game_process) {
      shim_log_counters("exit");
   }
}
#endif /* __x86_64__ */

static void on_dyld_image_added(const struct mach_header *mh_raw, intptr_t slide) {
   if (!mh_raw || mh_raw->magic != MH_MAGIC_64) return;
   const struct mach_header_64 *mh = (const struct mach_header_64 *)mh_raw;
   if (mh->flags & MH_DYLIB_IN_CACHE) return;
   if (mh->filetype != MH_BUNDLE && mh->filetype != MH_DYLIB) return;

   symtab_view_t sv;
   if (!extract_symtab_view(mh, slide, &sv)) return;

   void *sym_qai = find_defined_sym(&sv, "_NtGdiDdDDIQueryAdapterInfo");
#if defined(__x86_64__)
   void *sym_yield = (!sym_qai) ? find_defined_sym(&sv, "_NtYieldExecution") : NULL;
   if (!sym_qai && !sym_yield) return;
#else
   if (!sym_qai) return;
#endif

   pthread_mutex_lock(&g_patch_mtx);

   if (sym_qai && !g_win32u_hags_patched) {
      atomic_store_explicit(&g_orig_qai, (pfn_query_adapter_info_t)sym_qai, memory_order_release);
      int n = swap_data_slot(mh, slide, sym_qai, (void *)(uintptr_t)&shim_NtGdiDdDDIQueryAdapterInfo);
      if (n > 0) {
         g_win32u_hags_patched = true;
         if (g_hags_log || g_cpu_log) {
            fprintf(stderr, "[hags-shim] Patched %d win32u.so NtGdiDdDDIQueryAdapterInfo slot(s)\n", n);
         }
      }
   }

#if defined(__x86_64__)
   if (sym_qai && g_raw_cpu_opt && g_opt_win32u_cache && !g_win32u_cpu_patched) {
      void *sym_fg   = find_defined_sym(&sv, "_NtUserGetForegroundWindow");
      void *sym_wfp  = find_defined_sym(&sv, "_NtUserWindowFromPoint");
      void *sym_rdw  = find_defined_sym(&sv, "_NtUserRedrawWindow");
      void *sym_val  = find_defined_sym(&sv, "_NtUserValidateRect");
      void *sym_inv  = find_defined_sym(&sv, "_NtUserInvalidateRect");
      void *sym_dst  = find_defined_sym(&sv, "_NtUserDestroyWindow");
      void *sym_shw  = find_defined_sym(&sv, "_NtUserShowWindow");
      void *sym_mov  = find_defined_sym(&sv, "_NtUserMoveWindow");

      atomic_store_explicit(&g_orig_get_foreground_window, (pfn_get_foreground_window_t)sym_fg, memory_order_release);
      atomic_store_explicit(&g_orig_window_from_point,     (pfn_window_from_point_t)sym_wfp, memory_order_release);
      atomic_store_explicit(&g_orig_redraw_window,         (pfn_redraw_window_t)sym_rdw, memory_order_release);
      atomic_store_explicit(&g_orig_validate_rect,         (pfn_validate_rect_t)sym_val, memory_order_release);
      atomic_store_explicit(&g_orig_invalidate_rect,       (pfn_invalidate_rect_t)sym_inv, memory_order_release);
      atomic_store_explicit(&g_orig_destroy_window,        (pfn_destroy_window_t)sym_dst, memory_order_release);
      atomic_store_explicit(&g_orig_show_window,           (pfn_show_window_t)sym_shw, memory_order_release);
      atomic_store_explicit(&g_orig_move_window,           (pfn_move_window_t)sym_mov, memory_order_release);

      int n_wfp = swap_data_slot(mh, slide, sym_wfp, (void *)(uintptr_t)&shim_NtUserWindowFromPoint);
      int n_rdw = swap_data_slot(mh, slide, sym_rdw, (void *)(uintptr_t)&shim_NtUserRedrawWindow);
      int n_val = swap_data_slot(mh, slide, sym_val, (void *)(uintptr_t)&shim_NtUserValidateRect);
      int n_inv = swap_data_slot(mh, slide, sym_inv, (void *)(uintptr_t)&shim_NtUserInvalidateRect);
      int n_dst = swap_data_slot(mh, slide, sym_dst, (void *)(uintptr_t)&shim_NtUserDestroyWindow);
      int n_shw = swap_data_slot(mh, slide, sym_shw, (void *)(uintptr_t)&shim_NtUserShowWindow);
      int n_mov = swap_data_slot(mh, slide, sym_mov, (void *)(uintptr_t)&shim_NtUserMoveWindow);
      int n_got_y = 0;
      if (g_opt_no_yield) {
         void *orig_y = (void *)(uintptr_t)atomic_load_explicit(&g_orig_nt_yield, memory_order_acquire);
         if (orig_y) {
            /* Patch win32u.so's __DATA_CONST,__got bind to ntdll.so/_NtYieldExecution
             * (used directly by win32u.so!NtUserPeekMessage on GameThread!) */
            n_got_y = swap_data_slot(mh, slide, orig_y, (void *)(uintptr_t)&shim_win32u_PeekMessage_Yield);
         }
      }
      g_win32u_cpu_patched = true;
      if (g_cpu_log) {
         fprintf(stderr,
                 "[cpu-shim] pid=%d exe=%s win32u.so patched wfp=%d rdw=%d val=%d inv=%d dst=%d shw=%d mov=%d fg=%d got_yield=%d\n",
                 (int)getpid(), g_exe_name, n_wfp, n_rdw, n_val, n_inv, n_dst, n_shw, n_mov, sym_fg ? 1 : 0, n_got_y);
      }
   }

   if (sym_yield && g_raw_cpu_opt && !g_ntdll_patched) {
      void *sym_teb = find_defined_sym(&sv, "_NtCurrentTeb");
      void *sym_sit = find_defined_sym(&sv, "_NtSetInformationThread");
      void *sym_qit = find_defined_sym(&sv, "_NtQueryInformationThread");
      void *sym_ws1 = find_defined_sym(&sv, "_NtWaitForSingleObject");
      void *sym_wsm = find_defined_sym(&sv, "_NtWaitForMultipleObjects");
      void *sym_wat = find_defined_sym(&sv, "_NtWaitForAlertByThreadId");
      if (sym_teb) {
         atomic_store_explicit(&g_orig_nt_current_teb, (pfn_nt_current_teb_t)sym_teb, memory_order_release);
      }
      if (sym_sit) {
         int n_y = 0, n_s = 0, n_q = 0, n_w = 0;
         if (g_opt_no_yield) {
            atomic_store_explicit(&g_orig_nt_yield, (pfn_nt_yield_t)sym_yield, memory_order_release);
            n_y = swap_data_slot(mh, slide, sym_yield, (void *)(uintptr_t)&shim_NtYieldExecution);
         }
         if (g_opt_inproc_prio && sym_qit) {
            atomic_store_explicit(&g_orig_nt_query_info_thread, (pfn_nt_query_info_thread_t)sym_qit, memory_order_release);
            atomic_store_explicit(&g_orig_nt_set_info_thread,   (pfn_nt_set_info_thread_t)sym_sit, memory_order_release);
            n_q = swap_data_slot(mh, slide, sym_qit, (void *)(uintptr_t)&shim_NtQueryInformationThread);
            n_s = swap_data_slot(mh, slide, sym_sit, (void *)(uintptr_t)&shim_NtSetInformationThread);
            if (sym_ws1) {
               atomic_store_explicit(&g_orig_nt_wait_single, (pfn_nt_wait_single_t)sym_ws1, memory_order_release);
               n_w += swap_data_slot(mh, slide, sym_ws1, (void *)(uintptr_t)&shim_NtWaitForSingleObject);
            }
            if (sym_wsm) {
               atomic_store_explicit(&g_orig_nt_wait_multi, (pfn_nt_wait_multi_t)sym_wsm, memory_order_release);
               n_w += swap_data_slot(mh, slide, sym_wsm, (void *)(uintptr_t)&shim_NtWaitForMultipleObjects);
            }
            if (sym_wat) {
               atomic_store_explicit(&g_orig_nt_wait_alert_tid, (pfn_nt_wait_alert_tid_t)sym_wat, memory_order_release);
               n_w += swap_data_slot(mh, slide, sym_wat, (void *)(uintptr_t)&shim_NtWaitForAlertByThreadId);
            }
         }
         g_ntdll_patched = true;
         if (g_cpu_log) {
            fprintf(stderr,
                    "[cpu-shim] pid=%d exe=%s ntdll.so patched yield=%d set_info=%d query_info=%d waits=%d\n",
                    (int)getpid(), g_exe_name, n_y, n_s, n_q, n_w);
         }
      }
   }
#endif

   pthread_mutex_unlock(&g_patch_mtx);
}

__attribute__((constructor))
static void wine_shim_init(void) {
   g_hags_log         = env_enabled_default_off("RTX5070_HAGS_LOG");
   g_cpu_log          = env_enabled_default_off("RTX5070_CPU_SHIM_LOG");
   g_raw_cpu_opt      = env_enabled_default_on("RTX5070_RAW_CPU_OPT");
   g_opt_no_yield     = env_enabled_default_on("RTX5070_NO_YIELD_DEPRESS");
   g_opt_inproc_prio  = env_enabled_default_on("RTX5070_INPROC_PRIO");
   g_opt_win32u_cache = env_enabled_default_on("RTX5070_WIN32U_CACHE");

   long ps = sysconf(_SC_PAGESIZE);
   if (ps > 0) g_page_sz = ps;

   if (g_raw_cpu_opt) {
      char exe_buf[1024];
      uint32_t exe_sz = (uint32_t)sizeof(exe_buf);
      if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
         const char *base = path_basename_any(exe_buf);
         if (strcmp(base, "wineserver") == 0) {
            g_is_wineserver = true;
            int qrc = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            int prc = setpriority(PRIO_PROCESS, 0, -5);
            if (g_cpu_log) {
               fprintf(stderr, "[cpu-shim] pid=%d wineserver promoted to QOS_CLASS_USER_INTERACTIVE (qrc=%d) nice=-5 (prc=%d)\n",
                       (int)getpid(), qrc, prc);
            }
            return;
         }
      }
   }

#if defined(__x86_64__)
   mach_timebase_info(&g_tb);
   for (uint32_t i = 0; i < TID_TABLE_SIZE; i++) {
      atomic_init(&g_tid_state[i].tid, 0U);
      atomic_init(&g_tid_state[i].base_prio, INT32_MIN);
      atomic_init(&g_tid_state[i].nt_prio, INT32_MIN);
      atomic_init(&g_tid_state[i].disable_boost, -1);
   }
   if (g_raw_cpu_opt) {
      classify_wine_client();
   }
#endif

   _dyld_register_func_for_add_image(on_dyld_image_added);
}
