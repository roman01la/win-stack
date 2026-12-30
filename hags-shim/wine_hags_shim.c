/*
 * wine_hags_shim.c — Clean macOS DYLD_INTERPOSE shim for Wine's win32u.so
 * NtGdiDdDDIQueryAdapterInfo (D3DKMTQueryAdapterInfo).
 *
 * Unblocks NVIDIA Streamline / DLSS 4 Frame Generation (sl.dlss_g.dll /
 * nvngx_dlssg.dll) on stock Wine without modifying Sikarugir's Wine bundle:
 *   - KMTQAITYPE_ADAPTERTYPE (11)            -> RenderSupported | DisplaySupported
 *   - KMTQAITYPE_DRIVERVERSION (13)          -> WDDM 3.0 (3000)
 *   - KMTQAITYPE_WDDM_2_0_CAPS (28)          -> Support64BitAtomics (0x1)
 *   - KMTQAITYPE_PHYSICALADAPTERCOUNT (29)   -> 1
 *   - KMTQAITYPE_PHYSICALADAPTERDEVICEIDS(31)-> 0x10DE:0x2F04 (RTX 5070)
 *   - KMTQAITYPE_WDDM_2_7_CAPS (70)          -> HwSchSupported|HwSchEnabled|HwSchEnabledByDefault (0x7)
 *
 * Works purely by swapping the single writable function pointer in win32u.so's
 * __DATA syscall table upon dlopen(".../win32u.so") — zero code patching.
 */
#include <dlfcn.h>
#include <mach-o/loader.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define DYLD_INTERPOSE(_replacement, _replacee) \
   __attribute__((used)) static struct { \
      const void *replacement; \
      const void *replacee; \
   } _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = { \
      (const void *)(uintptr_t)&_replacement, \
      (const void *)(uintptr_t)&_replacee \
   }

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

static pfn_query_adapter_info_t g_orig_qai = NULL;
static pthread_mutex_t g_patch_mtx = PTHREAD_MUTEX_INITIALIZER;
static bool g_patched = false;
static int g_log_enabled = -1;

static bool hags_log_on(void) {
   if (g_log_enabled < 0) {
      const char *e = getenv("RTX5070_HAGS_LOG");
      g_log_enabled = (e && e[0] == '1') ? 1 : 0;
   }
   return g_log_enabled != 0;
}

static uint32_t shim_NtGdiDdDDIQueryAdapterInfo(const d3dkmt_query_adapter_info_t *desc) {
   if (!desc || !desc->hAdapter || !desc->pPrivateDriverData) {
      return g_orig_qai ? g_orig_qai(desc) : 0xC000000DU; /* STATUS_INVALID_PARAMETER */
   }

   switch (desc->Type) {
   case 11U: /* KMTQAITYPE_ADAPTERTYPE */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 0x00000003U; /* RenderSupported | DisplaySupported */
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (hags_log_on())
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(ADAPTERTYPE=11) -> 0x%x (OK)\n", v);
         return 0U;
      }
      break;

   case 13U: /* KMTQAITYPE_DRIVERVERSION */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 3000U; /* KMT_DRIVERVERSION_WDDM_3_0 */
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (hags_log_on())
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(DRIVERVERSION=13) -> %u (WDDM 3.0, OK)\n", v);
         return 0U;
      }
      break;

   case 28U: /* KMTQAITYPE_WDDM_2_0_CAPS */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 0x00000001U; /* Support64BitAtomics */
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (hags_log_on())
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(WDDM_2_0_CAPS=28) -> 0x%x (OK)\n", v);
         return 0U;
      }
      break;

   case 29U: /* KMTQAITYPE_PHYSICALADAPTERCOUNT */
      if (desc->PrivateDriverDataSize >= 4U) {
         uint32_t v = 1U;
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (hags_log_on())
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
         if (hags_log_on())
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(PHYSICALADAPTERDEVICEIDS=31) -> 10de:2f04 (OK)\n");
         return 0U;
      }
      break;

   case 70U: /* KMTQAITYPE_WDDM_2_7_CAPS */
      if (desc->PrivateDriverDataSize >= 4U) {
         /* bit0=HwSchSupported, bit1=HwSchEnabled, bit2=HwSchEnabledByDefault */
         uint32_t v = 0x00000007U;
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (hags_log_on())
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(WDDM_2_7_CAPS=70) -> 0x%x (HAGS ON, OK)\n", v);
         return 0U;
      }
      break;

   case 75U: /* KMTQAITYPE_WDDM_2_9_CAPS */
      if (desc->PrivateDriverDataSize >= 4U) {
         /* bits 0..1=HwSchSupportState(2=Supported), bit 2=HwSchEnabled(1) */
         uint32_t v = 0x00000006U;
         memcpy(desc->pPrivateDriverData, &v, 4U);
         if (hags_log_on())
            fprintf(stderr, "[hags-shim] QueryAdapterInfo(WDDM_2_9_CAPS=75) -> 0x%x (OK)\n", v);
         return 0U;
      }
      break;

   default:
      break;
   }

   uint32_t st = g_orig_qai ? g_orig_qai(desc) : 0xC0000002U;
   if (hags_log_on()) {
      fprintf(stderr, "[hags-shim] QueryAdapterInfo(Type=%u size=%u) -> passthrough 0x%08x\n",
              desc->Type, desc->PrivateDriverDataSize, st);
   }
   return st;
}

static bool path_is_win32u_so(const char *path) {
   if (!path) return false;
   const char *slash = strrchr(path, '/');
   const char *base = slash ? (slash + 1) : path;
   return strcmp(base, "win32u.so") == 0;
}

static void patch_win32u_syscall_table(void *handle) {
   pthread_mutex_lock(&g_patch_mtx);
   if (g_patched) {
      pthread_mutex_unlock(&g_patch_mtx);
      return;
   }
   void *orig = dlsym(handle, "NtGdiDdDDIQueryAdapterInfo");
   if (!orig) {
      pthread_mutex_unlock(&g_patch_mtx);
      return;
   }
   Dl_info info;
   if (!dladdr(orig, &info) || !info.dli_fbase) {
      pthread_mutex_unlock(&g_patch_mtx);
      return;
   }
   const struct mach_header_64 *mh = (const struct mach_header_64 *)info.dli_fbase;
   if (mh->magic != MH_MAGIC_64) {
      pthread_mutex_unlock(&g_patch_mtx);
      return;
   }

   /* Compute ASLR slide from __TEXT segment vmaddr */
   intptr_t slide = 0;
   const uint8_t *cmd_ptr = (const uint8_t *)(mh + 1);
   for (uint32_t i = 0; i < mh->ncmds; i++) {
      const struct load_command *lc = (const struct load_command *)cmd_ptr;
      if (lc->cmd == LC_SEGMENT_64) {
         const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
         if (strcmp(seg->segname, "__TEXT") == 0) {
            slide = (intptr_t)((uintptr_t)mh - (uintptr_t)seg->vmaddr);
            break;
         }
      }
      cmd_ptr += lc->cmdsize;
   }

   g_orig_qai = (pfn_query_adapter_info_t)orig;
   int replaced = 0;
   long page_sz = sysconf(_SC_PAGESIZE);
   if (page_sz <= 0) page_sz = 4096;

   cmd_ptr = (const uint8_t *)(mh + 1);
   for (uint32_t i = 0; i < mh->ncmds; i++) {
      const struct load_command *lc = (const struct load_command *)cmd_ptr;
      if (lc->cmd == LC_SEGMENT_64) {
         const struct segment_command_64 *seg = (const struct segment_command_64 *)lc;
         if (strcmp(seg->segname, "__DATA") == 0 || strcmp(seg->segname, "__DATA_CONST") == 0) {
            bool is_const = (strcmp(seg->segname, "__DATA_CONST") == 0);
            uintptr_t base = (uintptr_t)seg->vmaddr + (uintptr_t)slide;
            size_t len = (size_t)seg->vmsize;
            for (size_t off = 0; off + sizeof(void *) <= len; off += sizeof(void *)) {
               void **slot = (void **)(base + off);
               if (*slot == orig) {
                  uintptr_t pg = (uintptr_t)slot & ~(uintptr_t)(page_sz - 1);
                  if (is_const)
                     mprotect((void *)pg, (size_t)page_sz, PROT_READ | PROT_WRITE);
                  *slot = (void *)(uintptr_t)&shim_NtGdiDdDDIQueryAdapterInfo;
                  if (is_const)
                     mprotect((void *)pg, (size_t)page_sz, PROT_READ);
                  replaced++;
               }
            }
         }
      }
      cmd_ptr += lc->cmdsize;
   }

   if (replaced > 0) {
      g_patched = true;
      if (hags_log_on()) {
         fprintf(stderr, "[hags-shim] Patched %d win32u.so NtGdiDdDDIQueryAdapterInfo syscall slot(s) (orig=%p -> shim=%p)\n",
                 replaced, orig, (void *)(uintptr_t)&shim_NtGdiDdDDIQueryAdapterInfo);
      }
   }
   pthread_mutex_unlock(&g_patch_mtx);
}

static void *shim_dlopen(const char *path, int mode) {
   void *h = dlopen(path, mode);
   if (h && path_is_win32u_so(path)) {
      patch_win32u_syscall_table(h);
   }
   return h;
}

DYLD_INTERPOSE(shim_dlopen, dlopen);
