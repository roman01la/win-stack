/*
 * nvk_vkd.c
 *
 * Native Apple Silicon (arm64) Vulkan & VKD3D-Shader host daemon.
 * Loads real arm64 libvulkan_nouveau.dylib (with NVK_NO_SHADER_OFFLOAD=1) or a
 * mock Vulkan backend dylib (via NVK_VKD_BACKEND_LIB for offline tests), plus
 * optional libvkd3d_shader_arm64.dylib for DXBC/DXIL -> SPIR-V offload.
 */
#define VK_USE_PLATFORM_METAL_EXT 1
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>

#include "vk_thunk_proto.h"
#include "vk_thunk_ring.h"
#include "wsi_pack_ycocg422_spv.h"
#include "gen_vk_thunk_ops.h"
#include "gen_vk_thunk_structs.h"
#include "gen_vk_thunk_procs.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Dynamically loaded backend ICD + optional host bridge & vkd3d-shader libs
 * ============================================================================ */
typedef VkResult (*pfn_nvk_bridge_query_device)(VkDevice, struct nvk_thunk_dev_bridge_info *);
typedef int (*pfn_nvk_bridge_query_mem)(VkDevice, VkDeviceMemory, struct nvk_thunk_mem_bridge_info *, bool, int *);
typedef int (*pfn_nvk_bridge_query_iview)(VkDevice, VkImageView, struct nvk_thunk_iview_bridge_info *);
typedef int (*pfn_nvk_bridge_query_sampler)(VkDevice, VkSampler, struct nvk_thunk_sampler_bridge_info *);
typedef int (*pfn_nvk_bridge_query_sem)(VkDevice, VkSemaphore, uint32_t *);
typedef int (*pfn_nvk_bridge_dup_sem_pool)(VkDevice, uint64_t *);
typedef int (*pfn_nvk_bridge_register_promo_table)(VkDevice, void *, uint32_t);
typedef void (*pfn_nvk_bridge_record_bda_hint)(VkDevice, uint64_t, uint32_t);

typedef int (*pfn_vkd3d_compile_host)(const uint8_t *, uint32_t, uint8_t **, uint32_t *);

struct vkd_backend {
   void                        *vk_lib;
   PFN_vkGetInstanceProcAddr    gipa;
   PFN_vkCreateInstance         create_instance;
   PFN_vkDestroyInstance        destroy_instance;
   PFN_vkEnumeratePhysicalDevices enum_pdevs;
   PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts;

   bool                         has_bridge;
   pfn_nvk_bridge_query_device  b_query_dev;
   pfn_nvk_bridge_query_mem     b_query_mem;
   pfn_nvk_bridge_query_iview   b_query_iview;
   pfn_nvk_bridge_query_sampler b_query_sampler;
   pfn_nvk_bridge_query_sem     b_query_sem;
   pfn_nvk_bridge_dup_sem_pool  b_dup_sem_pool;
   pfn_nvk_bridge_register_promo_table b_reg_promo;
   pfn_nvk_bridge_record_bda_hint      b_bda_hint;

   void                        *vkd3d_lib;
   pfn_vkd3d_compile_host       vkd3d_compile_dxil;
   pfn_vkd3d_compile_host       vkd3d_compile_dxil_export;
};

static struct vkd_backend g_be;
static volatile sig_atomic_t g_stop = 0;

typedef int (*pfn_nvgpu_vk_open)(const char *, void **);
typedef int (*pfn_nvgpu_vk_shutdown_checked)(void);
static void *g_direct_ctx = NULL;
static pfn_nvgpu_vk_shutdown_checked g_direct_shutdown = NULL;

static pthread_mutex_t g_vkd_clients_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_vkd_clients_cond = PTHREAD_COND_INITIALIZER;
static int             g_vkd_active_clients = 0;
#define VKD_MAX_TRACKED_CLIENTS 128
static int             g_vkd_client_socks[VKD_MAX_TRACKED_CLIENTS];

static bool vkd_direct_gpu_requested(void) {
   const char *dm = getenv("NVGPU_DIRECT");
   if (dm && dm[0] != '\0' && dm[0] != '0') return true;
   const char *nb = getenv("NVGPU_NO_BROKER");
   if (nb && nb[0] != '\0' && nb[0] != '0') return true;
   return false;
}

static bool vkd_client_register(int sock) {
   pthread_mutex_lock(&g_vkd_clients_mtx);
   bool ok = !g_stop && g_vkd_active_clients < VKD_MAX_TRACKED_CLIENTS;
   if (ok) g_vkd_client_socks[g_vkd_active_clients++] = sock;
   pthread_mutex_unlock(&g_vkd_clients_mtx);
   return ok;
}

static void vkd_client_unregister(int sock) {
   pthread_mutex_lock(&g_vkd_clients_mtx);
   for (int i = 0; i < g_vkd_active_clients; i++) {
      if (g_vkd_client_socks[i] == sock) {
         g_vkd_client_socks[i] = g_vkd_client_socks[--g_vkd_active_clients];
         close(sock);
         break;
      }
   }
   if (g_vkd_active_clients == 0)
      pthread_cond_broadcast(&g_vkd_clients_cond);
   pthread_mutex_unlock(&g_vkd_clients_mtx);
}

static void drain_vkd_clients(void) {
   pthread_mutex_lock(&g_vkd_clients_mtx);
   if (g_vkd_active_clients > 0)
      fprintf(stderr, "[nvk-vkd] Draining %d client(s)...\n", g_vkd_active_clients);
   for (int i = 0; i < g_vkd_active_clients; i++)
      shutdown(g_vkd_client_socks[i], SHUT_RDWR);
   while (g_vkd_active_clients > 0) {
      struct timespec dl;
      clock_gettime(CLOCK_REALTIME, &dl);
      dl.tv_sec += 3;
      if (pthread_cond_timedwait(&g_vkd_clients_cond, &g_vkd_clients_mtx, &dl) == ETIMEDOUT)
         fprintf(stderr, "[nvk-vkd] Still waiting for %d client(s)\n", g_vkd_active_clients);
   }
   pthread_mutex_unlock(&g_vkd_clients_mtx);
}

static void on_sig(int sig) {
   (void)sig;
   g_stop = 1;
}

static uint32_t srv_is_translated(void) {
   int v = 0;
   size_t len = sizeof(v);
   if (sysctlbyname("sysctl.proc_translated", &v, &len, NULL, 0) == 0)
      return v ? 1U : 0U;
   return 0U;
}

static char *parse_icd_lib_path(const char *json_path) {
   FILE *f = fopen(json_path, "rb");
   if (!f) return NULL;
   char buf[4096];
   size_t n = fread(buf, 1, sizeof(buf) - 1, f);
   fclose(f);
   buf[n] = '\0';
   const char *k = strstr(buf, "\"library_path\"");
   if (!k) return NULL;
   k = strchr(k + 14, '"');
   if (!k) return NULL;
   k++;
   const char *end = strchr(k, '"');
   if (!end) return NULL;
   size_t len = (size_t)(end - k);
   char *out = malloc(len + 1);
   memcpy(out, k, len);
   out[len] = '\0';
   return out;
}

static bool load_backend(void) {
   /* Never recurse back into shader offload or thunk ICD! */
   setenv("NVK_NO_SHADER_OFFLOAD", "1", 1);
   /* Request POSIX shm_fd backing for cross-process VRAM_SHADOW mappings. */
   setenv("NVK_SHADOW_EXPORT_SHM", "1", 1);

   char exe_buf[PATH_MAX];
   char exe_real[PATH_MAX];
   char exe_dir[PATH_MAX];
   exe_dir[0] = '\0';
   uint32_t exe_sz = sizeof(exe_buf);
   if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0 && realpath(exe_buf, exe_real)) {
      const char *d = dirname(exe_real);
      if (d) strlcpy(exe_dir, d, sizeof(exe_dir));
   }

   char default_lib[PATH_MAX];
   char *parsed = NULL;
   const char *lib_path = getenv("NVK_VKD_BACKEND_LIB");
   if (!lib_path || !lib_path[0]) {
      const char *icd = getenv("NVK_REAL_ICD");
      if (icd && icd[0]) {
         parsed = parse_icd_lib_path(icd);
         lib_path = parsed;
      }
   }
   if (!lib_path || !lib_path[0]) {
      snprintf(default_lib, sizeof(default_lib),
               "%s/../../../mesa-nvk-macos/build-macos/src/nouveau/vulkan/libvulkan_nouveau.dylib",
               exe_dir[0] ? exe_dir : ".");
      lib_path = default_lib;
   }

   g_be.vk_lib = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
   free(parsed);
   if (!g_be.vk_lib) {
      fprintf(stderr, "[nvk-vkd] dlopen(%s) failed: %s\n", lib_path, dlerror());
      return false;
   }
   g_be.gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_be.vk_lib, "vk_icdGetInstanceProcAddr");
   if (!g_be.gipa)
      g_be.gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_be.vk_lib, "vkGetInstanceProcAddr");
   if (!g_be.gipa) {
      fprintf(stderr, "[nvk-vkd] missing vk_icdGetInstanceProcAddr in %s\n", lib_path);
      return false;
   }
   g_be.create_instance = (PFN_vkCreateInstance)g_be.gipa(NULL, "vkCreateInstance");
   g_be.b_query_dev     = (pfn_nvk_bridge_query_device)dlsym(g_be.vk_lib, "nvk_macos_bridge_query_device");
   g_be.b_query_mem     = (pfn_nvk_bridge_query_mem)dlsym(g_be.vk_lib, "nvk_macos_bridge_query_mem");
   g_be.b_query_iview   = (pfn_nvk_bridge_query_iview)dlsym(g_be.vk_lib, "nvk_macos_bridge_query_image_view");
   g_be.b_query_sampler = (pfn_nvk_bridge_query_sampler)dlsym(g_be.vk_lib, "nvk_macos_bridge_query_sampler");
   g_be.b_query_sem     = (pfn_nvk_bridge_query_sem)dlsym(g_be.vk_lib, "nvk_macos_bridge_query_semaphore");
   g_be.b_dup_sem_pool  = (pfn_nvk_bridge_dup_sem_pool)dlsym(g_be.vk_lib, "nvk_macos_bridge_dup_sem_pool");
   g_be.b_reg_promo     = (pfn_nvk_bridge_register_promo_table)dlsym(g_be.vk_lib, "nvk_macos_bridge_register_promo_table");
   g_be.b_bda_hint      = (pfn_nvk_bridge_record_bda_hint)dlsym(g_be.vk_lib, "nvk_macos_bridge_record_bda_hint");
   g_be.has_bridge = (g_be.b_query_dev && g_be.b_query_mem && g_be.b_query_iview && g_be.b_query_sampler);

   /* Optional VKD3D-Proton native arm64 shader compiler dylib (Step 4) */
   char default_vkd3d[PATH_MAX];
   const char *vkd3d_path = getenv("NVK_VKD_VKD3D_SHADER_LIB");
   if (!vkd3d_path || !vkd3d_path[0]) {
      snprintf(default_vkd3d, sizeof(default_vkd3d),
               "%s/../../vkd3d-arm64-offload/build/libvkd3d_shader_arm64.dylib",
               exe_dir[0] ? exe_dir : ".");
      vkd3d_path = default_vkd3d;
   }
   g_be.vkd3d_lib = dlopen(vkd3d_path, RTLD_NOW | RTLD_LOCAL);
   if (g_be.vkd3d_lib) {
      g_be.vkd3d_compile_dxil = (pfn_vkd3d_compile_host)dlsym(g_be.vkd3d_lib, "vkd3d_arm64_host_compile_dxil");
      g_be.vkd3d_compile_dxil_export = (pfn_vkd3d_compile_host)dlsym(g_be.vkd3d_lib, "vkd3d_arm64_host_compile_dxil_export");
   }
   fprintf(stderr, "[nvk-vkd] Ready: arch=%s translated=%u bridge=%u vkd3d_shader=%u\n",
#if defined(__aarch64__)
           "arm64",
#else
           "x86_64",
#endif
           srv_is_translated(), g_be.has_bridge ? 1U : 0U,
           g_be.vkd3d_compile_dxil ? 1U : 0U);
   fflush(stderr);
   return true;
}

/* ============================================================================
 * Per-client state, ring worker threads & WSI swapchain manager
 * ============================================================================ */
struct vkd_swapchain {
   uint64_t       id;
   VkDevice       dev;
   uint32_t       width, height, row_pitch, bpp, image_count;
   VkImage        images[NVK_VKD_WSI_MAX_IMAGES];
   VkDeviceMemory img_mems[NVK_VKD_WSI_MAX_IMAGES];
   VkBuffer       staging_bufs[NVK_VKD_WSI_MAX_IMAGES];
   VkDeviceMemory staging_mems[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t       staging_size;
   VkSemaphore    present_sem;
   uint32_t       present_sem_id;
   uint64_t       present_seq;
   VkCommandPool  cmd_pool;
   VkCommandBuffer cmd_bufs[NVK_VKD_WSI_MAX_IMAGES];
   bool           pack_422;
   bool           is_srgb;
   VkSemaphore    pack_sem;
   VkDescriptorSetLayout pack_ds_layout;
   VkPipelineLayout pack_pipe_layout;
   VkPipeline     pack_pipeline;
   VkDescriptorPool pack_desc_pool;
   VkCommandPool  pack_cmd_pool;
   VkCommandBuffer pack_cmd_bufs[NVK_VKD_WSI_MAX_IMAGES];
   VkImageView    pack_views[NVK_VKD_WSI_MAX_IMAGES];
   VkBuffer       pack_vram_bufs[NVK_VKD_WSI_MAX_IMAGES];
   VkDeviceMemory pack_vram_mems[NVK_VKD_WSI_MAX_IMAGES];
   VkDescriptorSet pack_desc_sets[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t       img_present_seq[NVK_VKD_WSI_MAX_IMAGES];
   uint32_t       next_idx;
   struct vkd_swapchain *next;
};

struct vkd_dev_state;
struct vkd_ring_worker {
   struct vkd_dev_state     *ds;
   uint32_t                  slot;
   struct nvk_vkd_ring_view  view;
   pthread_t                 thread;
   bool                      started;
};

struct vkd_client;
struct vkd_dev_state {
   struct vkd_client       *client;
   VkDevice                 dev;
   VkPhysicalDevice         pd;
   struct vkd_gen_procs     procs;
   int                      ring_fd;
   uint8_t                 *ring_slab;
   struct vkd_ring_worker   workers[NVK_VKD_TOTAL_RING_SLOTS];
   VkQueue                  copy_queue;
   uint32_t                 copy_qfi;
   VkQueue                  default_queue;
   uint32_t                 default_qfi;
   VkSemaphore              wsi_order_sem;
   uint64_t                 wsi_order_seq;
   struct vkd_swapchain    *swapchains;
   uint64_t                 next_sc_id;
   struct vkd_dev_state    *next;
};

struct vkd_client {
   uint64_t              session_id;
   int                   refs;
   VkInstance            inst;
   struct vkd_gen_procs  inst_procs;
   struct vkd_dev_state *devs;
   pthread_rwlock_t      devs_lock;
   pthread_mutex_t       lock;
};

#define VKD_MAX_SESSIONS 64
static pthread_mutex_t     g_sess_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint64_t            g_next_sess_id = 1;
static struct vkd_client  *g_sessions[VKD_MAX_SESSIONS];

static struct vkd_client *vkd_client_create(void) {
   struct vkd_client *c = calloc(1, sizeof(*c));
   if (!c) return NULL;
   c->refs = 1;
   pthread_rwlock_init(&c->devs_lock, NULL);
   pthread_mutex_init(&c->lock, NULL);
   pthread_mutex_lock(&g_sess_mtx);
   uint64_t sid = g_next_sess_id++;
   if (sid == 0) sid = g_next_sess_id++;
   c->session_id = sid;
   for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
      if (!g_sessions[i]) {
         g_sessions[i] = c;
         break;
      }
   }
   pthread_mutex_unlock(&g_sess_mtx);
   return c;
}

static struct vkd_client *vkd_client_join(uint64_t sid) {
   if (sid == 0) return NULL;
   struct vkd_client *found = NULL;
   pthread_mutex_lock(&g_sess_mtx);
   for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
      if (g_sessions[i] && g_sessions[i]->session_id == sid) {
         g_sessions[i]->refs++;
         found = g_sessions[i];
         break;
      }
   }
   pthread_mutex_unlock(&g_sess_mtx);
   return found;
}

static void destroy_dev_state(struct vkd_dev_state *ds);
static void vkd_client_release(struct vkd_client *c) {
   if (!c) return;
   bool last = false;
   pthread_mutex_lock(&g_sess_mtx);
   if (--c->refs <= 0) {
      last = true;
      for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
         if (g_sessions[i] == c) {
            g_sessions[i] = NULL;
            break;
         }
      }
   }
   pthread_mutex_unlock(&g_sess_mtx);
   if (!last) return;
   while (c->devs) {
      struct vkd_dev_state *d = c->devs;
      c->devs = d->next;
      destroy_dev_state(d);
   }
   if (c->inst && g_be.destroy_instance) g_be.destroy_instance(c->inst, NULL);
   pthread_rwlock_destroy(&c->devs_lock);
   pthread_mutex_destroy(&c->lock);
   free(c);
}

static struct vkd_client *ensure_client(struct vkd_client **cp) {
   if (!*cp) *cp = vkd_client_create();
   return *cp;
}

#include "gen_vk_thunk_server.inc"

static uint64_t g_ring_seq = 0;

static void *vkd_ring_worker_main(void *arg) {
   struct vkd_ring_worker *w = (struct vkd_ring_worker *)arg;
   pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
   uint32_t scratch_cap = 65536;
   uint8_t *scratch = malloc(scratch_cap);
   for (;;) {
      uint32_t rp_before = 0;
      const struct nvk_vkd_ring_rec *rec = nvk_vkd_ring_peek(w->view, &rp_before);
      if (!rec) break;
      if (rec->opcode != NVK_VKD_REC_SYNC_MARKER && rec->payload_len > 0) {
         if (rec->payload_len > scratch_cap) {
            scratch_cap = rec->payload_len;
            scratch = realloc(scratch, scratch_cap);
         }
         memcpy(scratch, rec + 1, rec->payload_len);
         if (rec->opcode == 0xFFFF000DU /* END_CMDBUF */) {
            if (rec->payload_len >= 8 && w->ds->procs.vkEndCommandBuffer) {
               VkCommandBuffer cb_h;
               memcpy(&cb_h, scratch, 8);
               w->ds->procs.vkEndCommandBuffer(cb_h);
            }
         } else if (rec->opcode == 0xFFFF000EU /* RESET_CMDBUF */) {
            struct { uint64_t cb; uint32_t flags, _p; } req2;
            if (rec->payload_len >= sizeof(req2) && w->ds->procs.vkResetCommandBuffer) {
               memcpy(&req2, scratch, sizeof(req2));
               w->ds->procs.vkResetCommandBuffer((VkCommandBuffer)req2.cb, req2.flags);
            }
         } else if (rec->opcode == 0xFFFF000AU /* RESET_CMD_POOL */) {
            struct { uint64_t dev, pool; uint32_t flags, _p; } req2;
            if (rec->payload_len >= sizeof(req2) && w->ds->procs.vkResetCommandPool) {
               memcpy(&req2, scratch, sizeof(req2));
               w->ds->procs.vkResetCommandPool(w->ds->dev, (VkCommandPool)req2.pool, req2.flags);
            }
         } else if (rec->opcode == NVK_VKD_REC_HINT_BDA_VA) {
            struct nvk_vkd_bda_hint_rec h;
            if (rec->payload_len >= sizeof(h) && g_be.b_bda_hint) {
               memcpy(&h, scratch, sizeof(h));
               g_be.b_bda_hint(w->ds->dev, h.va, h.weight);
            }
         } else {
            int64_t rv = 0;
            vkd_gen_dispatch(w->ds->client, &w->ds->procs, rec->opcode,
                             scratch, rec->payload_len, NULL, &rv);
         }
      }
      nvk_vkd_ring_consume(w->view, rp_before, rec->rec_size);
   }
   free(scratch);
   return NULL;
}

static struct vkd_dev_state *find_dev(struct vkd_client *c, uint64_t h) {
   struct vkd_dev_state *found = NULL;
   pthread_rwlock_rdlock(&c->devs_lock);
   for (struct vkd_dev_state *d = c->devs; d; d = d->next) {
      if ((uint64_t)d->dev == h) { found = d; break; }
   }
   pthread_rwlock_unlock(&c->devs_lock);
   return found;
}

static struct vkd_dev_state *first_dev(struct vkd_client *c) {
   pthread_rwlock_rdlock(&c->devs_lock);
   struct vkd_dev_state *d = c->devs;
   pthread_rwlock_unlock(&c->devs_lock);
   return d;
}

static void destroy_swapchain_pack_resources(struct vkd_dev_state *ds, struct vkd_swapchain *sc) {
   if (sc->pack_cmd_pool && ds->procs.vkDestroyCommandPool)
      ds->procs.vkDestroyCommandPool(ds->dev, sc->pack_cmd_pool, NULL);
   sc->pack_cmd_pool = VK_NULL_HANDLE;
   if (sc->pack_sem && ds->procs.vkDestroySemaphore)
      ds->procs.vkDestroySemaphore(ds->dev, sc->pack_sem, NULL);
   sc->pack_sem = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < sc->image_count; i++) {
      if (sc->pack_views[i] && ds->procs.vkDestroyImageView)
         ds->procs.vkDestroyImageView(ds->dev, sc->pack_views[i], NULL);
      sc->pack_views[i] = VK_NULL_HANDLE;
      if (sc->pack_vram_bufs[i] && ds->procs.vkDestroyBuffer)
         ds->procs.vkDestroyBuffer(ds->dev, sc->pack_vram_bufs[i], NULL);
      sc->pack_vram_bufs[i] = VK_NULL_HANDLE;
      if (sc->pack_vram_mems[i] && ds->procs.vkFreeMemory)
         ds->procs.vkFreeMemory(ds->dev, sc->pack_vram_mems[i], NULL);
      sc->pack_vram_mems[i] = VK_NULL_HANDLE;
      sc->pack_desc_sets[i] = VK_NULL_HANDLE;
      sc->pack_cmd_bufs[i] = VK_NULL_HANDLE;
   }
   if (sc->pack_desc_pool && ds->procs.vkDestroyDescriptorPool)
      ds->procs.vkDestroyDescriptorPool(ds->dev, sc->pack_desc_pool, NULL);
   sc->pack_desc_pool = VK_NULL_HANDLE;
   if (sc->pack_pipeline && ds->procs.vkDestroyPipeline)
      ds->procs.vkDestroyPipeline(ds->dev, sc->pack_pipeline, NULL);
   sc->pack_pipeline = VK_NULL_HANDLE;
   if (sc->pack_pipe_layout && ds->procs.vkDestroyPipelineLayout)
      ds->procs.vkDestroyPipelineLayout(ds->dev, sc->pack_pipe_layout, NULL);
   sc->pack_pipe_layout = VK_NULL_HANDLE;
   if (sc->pack_ds_layout && ds->procs.vkDestroyDescriptorSetLayout)
      ds->procs.vkDestroyDescriptorSetLayout(ds->dev, sc->pack_ds_layout, NULL);
   sc->pack_ds_layout = VK_NULL_HANDLE;
   sc->pack_422 = false;
}

static void destroy_dev_state(struct vkd_dev_state *ds) {
   if (ds->ring_slab) {
      for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
         __atomic_store_n(&ds->workers[i].view.hdr->closed, 1U, __ATOMIC_RELEASE);
         os_sync_wake_by_address_any(&ds->workers[i].view.hdr->write_pos, 4, OS_SYNC_WAKE_BY_ADDRESS_SHARED);
      }
      for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
         if (ds->workers[i].started) pthread_join(ds->workers[i].thread, NULL);
      }
      if (g_be.b_reg_promo)
         g_be.b_reg_promo(ds->dev, NULL, 0);
      munmap(ds->ring_slab, (size_t)NVK_VKD_RING_TOTAL_SHM_SIZE);
   }
   if (ds->ring_fd >= 0) close(ds->ring_fd);
   for (struct vkd_swapchain *sc = ds->swapchains; sc; ) {
      struct vkd_swapchain *nx = sc->next;
      destroy_swapchain_pack_resources(ds, sc);
      if (sc->cmd_pool && ds->procs.vkDestroyCommandPool)
         ds->procs.vkDestroyCommandPool(ds->dev, sc->cmd_pool, NULL);
      if (sc->present_sem && ds->procs.vkDestroySemaphore)
         ds->procs.vkDestroySemaphore(ds->dev, sc->present_sem, NULL);
      for (uint32_t i = 0; i < sc->image_count; i++) {
         if (sc->staging_bufs[i] && ds->procs.vkDestroyBuffer) ds->procs.vkDestroyBuffer(ds->dev, sc->staging_bufs[i], NULL);
         if (sc->staging_mems[i] && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->staging_mems[i], NULL);
         if (sc->images[i] && ds->procs.vkDestroyImage) ds->procs.vkDestroyImage(ds->dev, sc->images[i], NULL);
         if (sc->img_mems[i] && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->img_mems[i], NULL);
      }
      free(sc);
      sc = nx;
   }
   if (ds->wsi_order_sem && ds->procs.vkDestroySemaphore)
      ds->procs.vkDestroySemaphore(ds->dev, ds->wsi_order_sem, NULL);
   if (ds->procs.vkDestroyDevice) ds->procs.vkDestroyDevice(ds->dev, NULL);
   free(ds);
}

static uint32_t find_mem_type(struct vkd_dev_state *ds, uint32_t bits, VkMemoryPropertyFlags req) {
   VkPhysicalDeviceMemoryProperties mp;
   memset(&mp, 0, sizeof(mp));
   if (ds->client->inst_procs.vkGetPhysicalDeviceMemoryProperties)
      ds->client->inst_procs.vkGetPhysicalDeviceMemoryProperties(ds->pd, &mp);
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if ((bits & (1U << i)) && (mp.memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
      if (bits & (1U << i)) return i;
   }
   return 0;
}

static void handle_setup_ring(struct vkd_client *c, int reply_fd, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_SETUP_DEV_RING, 0, -EINVAL };
   if (rlen != sizeof(struct nvk_vkd_ring_setup_req)) { nvk_vkd_send_msg(reply_fd, &rh, NULL, -1); return; }
   const struct nvk_vkd_ring_setup_req *sr = (const struct nvk_vkd_ring_setup_req *)req;
   struct vkd_dev_state *ds = find_dev(c, sr->device);
   if (!ds) { rh.status = -ENOENT; nvk_vkd_send_msg(reply_fd, &rh, NULL, -1); return; }

   char name[32];
   uint64_t seq = __atomic_fetch_add(&g_ring_seq, 1ULL, __ATOMIC_RELAXED);
   snprintf(name, sizeof(name), "/nvkvkd%u_%llx", (unsigned)getpid(), (unsigned long long)seq);
   int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
   if (fd >= 0) shm_unlink(name);
   if (fd < 0 || ftruncate(fd, (off_t)NVK_VKD_RING_TOTAL_SHM_SIZE) != 0) {
      if (fd >= 0) close(fd);
      rh.status = -ENOMEM; nvk_vkd_send_msg(reply_fd, &rh, NULL, -1); return;
   }
   void *map = mmap(NULL, (size_t)NVK_VKD_RING_TOTAL_SHM_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
   if (map == MAP_FAILED) {
      close(fd); rh.status = -ENOMEM; nvk_vkd_send_msg(reply_fd, &rh, NULL, -1); return;
   }
   ds->ring_fd = fd;
   ds->ring_slab = (uint8_t *)map;
   if (g_be.b_reg_promo)
      g_be.b_reg_promo(ds->dev, ds->ring_slab + NVK_VKD_RING_SLAB_SIZE, NVK_VKD_PROMO_SHM_SIZE);
   for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
      ds->workers[i].ds = ds;
      ds->workers[i].slot = i;
      ds->workers[i].view = nvk_vkd_ring_slot_view(ds->ring_slab, i);
      nvk_vkd_ring_init(ds->workers[i].view);
      if (pthread_create(&ds->workers[i].thread, NULL, vkd_ring_worker_main, &ds->workers[i]) == 0)
         ds->workers[i].started = true;
   }
   struct nvk_vkd_ring_setup_resp resp = {
      .total_size = NVK_VKD_RING_TOTAL_SHM_SIZE,
      .slot_count = NVK_VKD_TOTAL_RING_SLOTS,
      .slot_size = NVK_VKD_RING_SLOT_SIZE,
      .hdr_size = NVK_VKD_RING_HDR_SIZE,
      .data_size = NVK_VKD_RING_DATA_SIZE,
   };
   rh.payload_len = sizeof(resp);
   rh.status = 0;
   nvk_vkd_send_msg(reply_fd, &rh, &resp, fd);
}

static void handle_vk_call(struct vkd_client *c, int reply_fd, uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_VK_CALL, 0, 0 };
   struct nvk_vk_resp_hdr vrh = { 0, 0 };
   if (rlen < sizeof(struct nvk_vk_call_hdr)) {
      rh.status = -EINVAL; nvk_vkd_send_msg(reply_fd, &rh, NULL, -1); return;
   }
   struct nvk_vk_call_hdr ch;
   memcpy(&ch, req, sizeof(ch));
   uint8_t *body = req + sizeof(ch);
   uint32_t blen = rlen - (uint32_t)sizeof(ch);

   uint8_t resp_stack[4096];
   struct thunk_buf resp;
   thunk_buf_init_stack(&resp, resp_stack, sizeof(resp_stack));

   switch (ch.opcode) {
   case 0xFFFF0001U: { /* CREATE_INSTANCE */
      if (blen < sizeof(VkInstanceCreateInfo) || !thunk_reloc_VkInstanceCreateInfo(body, blen, (VkInstanceCreateInfo *)body)) {
         vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED; break;
      }
      pthread_mutex_lock(&c->lock);
      VkInstance inst = VK_NULL_HANDLE;
      vrh.ret_val = (int64_t)g_be.create_instance((const VkInstanceCreateInfo *)body, NULL, &inst);
      if (vrh.ret_val == VK_SUCCESS) {
         c->inst = inst;
         vkd_gen_load_inst_procs(&c->inst_procs, g_be.gipa, inst);
         g_be.destroy_instance = (PFN_vkDestroyInstance)g_be.gipa(inst, "vkDestroyInstance");
         g_be.enum_pdevs = (PFN_vkEnumeratePhysicalDevices)g_be.gipa(inst, "vkEnumeratePhysicalDevices");
         g_be.enum_dev_exts = (PFN_vkEnumerateDeviceExtensionProperties)g_be.gipa(inst, "vkEnumerateDeviceExtensionProperties");
         uint64_t h = (uint64_t)inst;
         thunk_pack_bytes(&resp, &h, 8);
      }
      pthread_mutex_unlock(&c->lock);
      break;
   }
   case 0xFFFF0002U: /* DESTROY_INSTANCE */
      pthread_mutex_lock(&c->lock);
      if (c->inst && g_be.destroy_instance) g_be.destroy_instance(c->inst, NULL);
      c->inst = VK_NULL_HANDLE;
      pthread_mutex_unlock(&c->lock);
      break;
   case 0xFFFF0003U: { /* ENUM_PDEVS */
      uint32_t cnt = 0;
      vrh.ret_val = g_be.enum_pdevs ? (int64_t)g_be.enum_pdevs(c->inst, &cnt, NULL) : VK_ERROR_INITIALIZATION_FAILED;
      if (vrh.ret_val == VK_SUCCESS) {
         VkPhysicalDevice pds[16];
         if (cnt > 16) cnt = 16;
         vrh.ret_val = (int64_t)g_be.enum_pdevs(c->inst, &cnt, pds);
         struct { uint32_t cnt, pad; } ch = { cnt, 0 };
         thunk_pack_bytes(&resp, &ch, sizeof(ch));
         for (uint32_t i = 0; i < cnt; i++) {
            uint64_t h = (uint64_t)pds[i];
            thunk_pack_bytes(&resp, &h, 8);
         }
      }
      break;
   }
   case 0xFFFF0004U: { /* ENUM_DEV_EXTS */
      if (blen < 8) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      VkPhysicalDevice pd; memcpy(&pd, body, 8);
      uint32_t cnt = 0;
      vrh.ret_val = g_be.enum_dev_exts ? (int64_t)g_be.enum_dev_exts(pd, NULL, &cnt, NULL) : VK_ERROR_INITIALIZATION_FAILED;
      if (vrh.ret_val == VK_SUCCESS) {
         VkExtensionProperties *exts = calloc(cnt ? cnt : 1, sizeof(*exts));
         vrh.ret_val = (int64_t)g_be.enum_dev_exts(pd, NULL, &cnt, exts);
         struct { uint32_t cnt, pad; } ch = { cnt, 0 };
         thunk_pack_bytes(&resp, &ch, sizeof(ch));
         thunk_pack_bytes(&resp, exts, (size_t)cnt * sizeof(*exts));
         free(exts);
      }
      break;
   }
   case 0xFFFF0005U: { /* CREATE_DEVICE */
      if (blen < 8 + sizeof(VkDeviceCreateInfo)) { vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED; break; }
      VkPhysicalDevice pd; memcpy(&pd, body, 8);
      VkDeviceCreateInfo *ci = (VkDeviceCreateInfo *)(body + 8);
      if (!thunk_reloc_VkDeviceCreateInfo(body, blen, ci)) { vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED; break; }
      PFN_vkCreateDevice fn = (PFN_vkCreateDevice)g_be.gipa(c->inst, "vkCreateDevice");
      PFN_vkGetPhysicalDeviceQueueFamilyProperties gqfp =
         (PFN_vkGetPhysicalDeviceQueueFamilyProperties)g_be.gipa(
            c->inst, "vkGetPhysicalDeviceQueueFamilyProperties");
      uint32_t transfer_qfi = UINT32_MAX;
      uint32_t vkd_copy_qi = 0;
      bool have_copy_q = false;
      VkDeviceCreateInfo ci_mod = *ci;
      VkDeviceQueueCreateInfo *qinfos_mod = NULL;
      float *bumped_prios = NULL;
      static const float k_prio_one = 1.0f;

      VkQueueFamilyProperties qfps[64];
      uint32_t qfcnt = 0;
      if (gqfp) {
         gqfp(pd, &qfcnt, NULL);
         if (qfcnt > 0 && qfcnt <= 64) {
            gqfp(pd, &qfcnt, qfps);
            for (uint32_t i = 0; i < qfcnt; i++) {
               VkQueueFlags fl = qfps[i].queueFlags;
               if ((fl & VK_QUEUE_TRANSFER_BIT) &&
                   !(fl & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) &&
                   qfps[i].queueCount > 0) {
                  transfer_qfi = i;
                  break;
               }
            }
            if (transfer_qfi != UINT32_MAX) {
               uint32_t existing_idx = UINT32_MAX;
               for (uint32_t i = 0; i < ci->queueCreateInfoCount; i++) {
                  if (ci->pQueueCreateInfos &&
                      ci->pQueueCreateInfos[i].queueFamilyIndex == transfer_qfi) {
                     existing_idx = i;
                     break;
                  }
               }
               if (existing_idx == UINT32_MAX) {
                  qinfos_mod = calloc(ci->queueCreateInfoCount + 1, sizeof(*qinfos_mod));
                  if (qinfos_mod) {
                     if (ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos)
                        memcpy(qinfos_mod, ci->pQueueCreateInfos,
                               ci->queueCreateInfoCount * sizeof(*qinfos_mod));
                     qinfos_mod[ci->queueCreateInfoCount] = (VkDeviceQueueCreateInfo) {
                        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                        .queueFamilyIndex = transfer_qfi,
                        .queueCount = 1,
                        .pQueuePriorities = &k_prio_one,
                     };
                     ci_mod.queueCreateInfoCount = ci->queueCreateInfoCount + 1;
                     ci_mod.pQueueCreateInfos = qinfos_mod;
                     vkd_copy_qi = 0;
                     have_copy_q = true;
                  }
               } else {
                  const VkDeviceQueueCreateInfo *eq = &ci->pQueueCreateInfos[existing_idx];
                  uint32_t max_q = qfps[transfer_qfi].queueCount;
                  if (max_q > 8) max_q = 8;
                  if (eq->queueCount < max_q) {
                     qinfos_mod = calloc(ci->queueCreateInfoCount, sizeof(*qinfos_mod));
                     bumped_prios = calloc(eq->queueCount + 1, sizeof(float));
                     if (qinfos_mod && bumped_prios) {
                        memcpy(qinfos_mod, ci->pQueueCreateInfos,
                               ci->queueCreateInfoCount * sizeof(*qinfos_mod));
                        if (eq->queueCount > 0 && eq->pQueuePriorities)
                           memcpy(bumped_prios, eq->pQueuePriorities,
                                  eq->queueCount * sizeof(float));
                        bumped_prios[eq->queueCount] = 1.0f;
                        qinfos_mod[existing_idx].queueCount = eq->queueCount + 1;
                        qinfos_mod[existing_idx].pQueuePriorities = bumped_prios;
                        ci_mod.pQueueCreateInfos = qinfos_mod;
                        vkd_copy_qi = eq->queueCount;
                        have_copy_q = true;
                     }
                  } else {
                     vkd_copy_qi = 0;
                     have_copy_q = true;
                  }
               }
            }
         }
      }

      VkDevice dev = VK_NULL_HANDLE;
      if (fn) {
         if (qinfos_mod) {
            vrh.ret_val = (int64_t)fn(pd, &ci_mod, NULL, &dev);
            if (vrh.ret_val != VK_SUCCESS) {
               have_copy_q = false;
               dev = VK_NULL_HANDLE;
               vrh.ret_val = (int64_t)fn(pd, ci, NULL, &dev);
            }
         } else {
            vrh.ret_val = (int64_t)fn(pd, ci, NULL, &dev);
         }
      } else {
         vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED;
      }
      free(qinfos_mod);
      free(bumped_prios);

      if (vrh.ret_val == VK_SUCCESS && dev) {
         struct vkd_dev_state *ds = calloc(1, sizeof(*ds));
         ds->client = c;
         ds->dev = dev;
         ds->pd = pd;
         ds->ring_fd = -1;
         PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)g_be.gipa(c->inst, "vkGetDeviceProcAddr");
         ds->procs = c->inst_procs;
         vkd_gen_load_dev_procs(&ds->procs, gdpa, dev);
         PFN_vkGetDeviceQueue gdq = (PFN_vkGetDeviceQueue)g_be.gipa(c->inst, "vkGetDeviceQueue");
         if (gdq && ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos) {
            uint32_t dq_qfi = ci->pQueueCreateInfos[0].queueFamilyIndex;
            for (uint32_t k = 0; k < ci->queueCreateInfoCount; k++) {
               uint32_t qfi = ci->pQueueCreateInfos[k].queueFamilyIndex;
               if (qfi < qfcnt && (qfps[qfi].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                  dq_qfi = qfi;
                  break;
               }
            }
            VkQueue dq = VK_NULL_HANDLE;
            gdq(dev, dq_qfi, 0, &dq);
            ds->default_queue = dq;
            ds->default_qfi = dq_qfi;
         }
         if (have_copy_q && transfer_qfi != UINT32_MAX && gdq) {
            VkQueue cq = VK_NULL_HANDLE;
            gdq(dev, transfer_qfi, vkd_copy_qi, &cq);
            if (cq) {
               ds->copy_queue = cq;
               ds->copy_qfi = transfer_qfi;
            }
         }
         pthread_rwlock_wrlock(&c->devs_lock);
         ds->next = c->devs; c->devs = ds;
         pthread_rwlock_unlock(&c->devs_lock);
         uint64_t h = (uint64_t)dev;
         thunk_pack_bytes(&resp, &h, 8);
      }
      break;
   }
   case 0xFFFF0006U: { /* DESTROY_DEVICE */
      uint64_t h = 0; if (blen >= 8) memcpy(&h, body, 8);
      struct vkd_dev_state *doomed = NULL;
      pthread_rwlock_wrlock(&c->devs_lock);
      for (struct vkd_dev_state **pp = &c->devs; *pp; pp = &(*pp)->next) {
         if ((uint64_t)(*pp)->dev == h) { doomed = *pp; *pp = doomed->next; break; }
      }
      pthread_rwlock_unlock(&c->devs_lock);
      if (doomed) destroy_dev_state(doomed);
      break;
   }
   case 0xFFFF0007U: { /* GET_QUEUE */
      struct { uint64_t dev; uint32_t qfi, qi; } req2;
      if (blen < sizeof(req2)) break;
      memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkQueue q = VK_NULL_HANDLE;
      PFN_vkGetDeviceQueue fn = (PFN_vkGetDeviceQueue)g_be.gipa(c->inst, "vkGetDeviceQueue");
      if (ds && fn) fn(ds->dev, req2.qfi, req2.qi, &q);
      if (ds && !ds->copy_queue && q) { ds->copy_queue = q; ds->copy_qfi = req2.qfi; }
      uint64_t h = (uint64_t)q;
      thunk_pack_bytes(&resp, &h, 8);
      break;
   }
   case 0xFFFF0008U: { /* CREATE_CMD_POOL */
      struct { uint64_t dev; VkCommandPoolCreateInfo ci; } req2;
      if (blen < sizeof(req2)) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkCommandPool pool = VK_NULL_HANDLE;
      vrh.ret_val = (ds && ds->procs.vkCreateCommandPool) ? (int64_t)ds->procs.vkCreateCommandPool(ds->dev, &req2.ci, NULL, &pool) : VK_ERROR_DEVICE_LOST;
      uint64_t h = (uint64_t)pool;
      thunk_pack_bytes(&resp, &h, 8);
      break;
   }
   case 0xFFFF0009U: { /* DESTROY_CMD_POOL */
      struct { uint64_t dev, pool; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkDestroyCommandPool) ds->procs.vkDestroyCommandPool(ds->dev, (VkCommandPool)req2.pool, NULL);
      break;
   }
   case 0xFFFF000AU: { /* RESET_CMD_POOL */
      struct { uint64_t dev, pool; uint32_t flags, _p; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      vrh.ret_val = (ds && ds->procs.vkResetCommandPool) ? (int64_t)ds->procs.vkResetCommandPool(ds->dev, (VkCommandPool)req2.pool, req2.flags) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF000BU: { /* ALLOC_CMDBUFS */
      struct { uint64_t dev; VkCommandBufferAllocateInfo ai; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkAllocateCommandBuffers) {
         VkCommandBuffer *cbs = calloc(req2.ai.commandBufferCount ? req2.ai.commandBufferCount : 1, sizeof(*cbs));
         vrh.ret_val = (int64_t)ds->procs.vkAllocateCommandBuffers(ds->dev, &req2.ai, cbs);
         for (uint32_t i = 0; i < req2.ai.commandBufferCount; i++) {
            uint64_t h = (uint64_t)cbs[i];
            thunk_pack_bytes(&resp, &h, 8);
         }
         free(cbs);
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF000CU: { /* FREE_CMDBUFS */
      uint64_t d, p; uint32_t cnt;
      memcpy(&d, body, 8); memcpy(&p, body + 8, 8); memcpy(&cnt, body + 16, 4);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkFreeCommandBuffers && blen >= 24 + cnt * 8) {
         VkCommandBuffer *cbs = calloc(cnt ? cnt : 1, sizeof(*cbs));
         for (uint32_t i = 0; i < cnt; i++) { uint64_t h; memcpy(&h, body + 24 + i * 8, 8); cbs[i] = (VkCommandBuffer)h; }
         ds->procs.vkFreeCommandBuffers(ds->dev, (VkCommandPool)p, cnt, cbs);
         free(cbs);
      }
      break;
   }
   case 0xFFFF000DU: { /* END_CMDBUF */
      VkCommandBuffer cb; memcpy(&cb, body, 8);
      struct vkd_dev_state *ds0 = first_dev(c);
      PFN_vkEndCommandBuffer fn = ds0 ? ds0->procs.vkEndCommandBuffer : NULL;
      vrh.ret_val = fn ? (int64_t)fn(cb) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF000EU: { /* RESET_CMDBUF */
      struct { uint64_t cb; uint32_t flags, _p; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds0 = first_dev(c);
      PFN_vkResetCommandBuffer fn = ds0 ? ds0->procs.vkResetCommandBuffer : NULL;
      vrh.ret_val = fn ? (int64_t)fn((VkCommandBuffer)req2.cb, req2.flags) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0010U: { /* ALLOC_MEM */
      uint64_t d; memcpy(&d, body, 8);
      VkMemoryAllocateInfo *ai = (VkMemoryAllocateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkAllocateMemory && thunk_reloc_VkMemoryAllocateInfo(body, blen, ai)) {
         VkDeviceMemory mem = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkAllocateMemory(ds->dev, ai, NULL, &mem);
         uint64_t h = (uint64_t)mem;
         thunk_pack_bytes(&resp, &h, 8);
      } else vrh.ret_val = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      break;
   }
   case 0xFFFF0011U: { /* FREE_MEM */
      struct { uint64_t dev, mem; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, (VkDeviceMemory)req2.mem, NULL);
      break;
   }
   case 0xFFFF0020U: { /* QUEUE_SUBMIT */
      struct { uint64_t q; uint32_t cnt, _p; uint64_t fence; } hdr;
      memcpy(&hdr, body, sizeof(hdr));
      uint64_t arr_off = 0; memcpy(&arr_off, body + blen - 8, 8);
      VkSubmitInfo *sis = NULL;
      if (arr_off > 0 && hdr.cnt > 0) {
         void *vp = (void *)arr_off;
         if (thunk_reloc_ptr(body, blen, &vp, hdr.cnt * sizeof(VkSubmitInfo))) {
            sis = (VkSubmitInfo *)vp;
            for (uint32_t i = 0; i < hdr.cnt; i++) thunk_reloc_VkSubmitInfo(body, blen, &sis[i]);
         }
      }
      struct vkd_dev_state *ds0 = first_dev(c);
      PFN_vkQueueSubmit fn = ds0 ? ds0->procs.vkQueueSubmit : NULL;
      vrh.ret_val = fn ? (int64_t)fn((VkQueue)hdr.q, hdr.cnt, sis, (VkFence)hdr.fence) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0021U: { /* QUEUE_SUBMIT2 */
      struct { uint64_t q; uint32_t cnt, _p; uint64_t fence; } hdr;
      memcpy(&hdr, body, sizeof(hdr));
      uint64_t arr_off = 0; memcpy(&arr_off, body + blen - 8, 8);
      VkSubmitInfo2 *sis = NULL;
      if (arr_off > 0 && hdr.cnt > 0) {
         void *vp = (void *)arr_off;
         if (thunk_reloc_ptr(body, blen, &vp, hdr.cnt * sizeof(VkSubmitInfo2))) {
            sis = (VkSubmitInfo2 *)vp;
            for (uint32_t i = 0; i < hdr.cnt; i++) thunk_reloc_VkSubmitInfo2(body, blen, &sis[i]);
         }
      }
      struct vkd_dev_state *ds0 = first_dev(c);
      PFN_vkQueueSubmit2 fn = ds0 ? ds0->procs.vkQueueSubmit2 : NULL;
      vrh.ret_val = fn ? (int64_t)fn((VkQueue)hdr.q, hdr.cnt, sis, (VkFence)hdr.fence) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0022U: { /* QUEUE_WAIT_IDLE */
      VkQueue q; memcpy(&q, body, 8);
      struct vkd_dev_state *ds0 = first_dev(c);
      PFN_vkQueueWaitIdle fn = ds0 ? ds0->procs.vkQueueWaitIdle : NULL;
      vrh.ret_val = fn ? (int64_t)fn(q) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0023U: { /* DEVICE_WAIT_IDLE */
      uint64_t d; memcpy(&d, body, 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      vrh.ret_val = (ds && ds->procs.vkDeviceWaitIdle) ? (int64_t)ds->procs.vkDeviceWaitIdle(ds->dev) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0030U: { /* BIND_BUF_MEM */
      struct { uint64_t dev, buf, mem, off; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      vrh.ret_val = (ds && ds->procs.vkBindBufferMemory) ? (int64_t)ds->procs.vkBindBufferMemory(ds->dev, (VkBuffer)req2.buf, (VkDeviceMemory)req2.mem, req2.off) : VK_ERROR_DEVICE_LOST;
      uint64_t bda = 0;
      if (vrh.ret_val == VK_SUCCESS && ds->procs.vkGetBufferDeviceAddress) {
         VkBufferDeviceAddressInfo ai = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = (VkBuffer)req2.buf };
         bda = ds->procs.vkGetBufferDeviceAddress(ds->dev, &ai);
      }
      thunk_pack_bytes(&resp, &bda, 8);
      break;
   }
   case 0xFFFF0031U: { /* GET_BDA_BUF */
      struct { uint64_t dev, buf; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkBufferDeviceAddressInfo ai = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = (VkBuffer)req2.buf };
      vrh.ret_val = (ds && ds->procs.vkGetBufferDeviceAddress) ? (int64_t)ds->procs.vkGetBufferDeviceAddress(ds->dev, &ai) : 0;
      break;
   }
   case 0xFFFF0032U: { /* GET_BDA_AS */
      struct { uint64_t dev, as; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkAccelerationStructureDeviceAddressInfoKHR ai = { .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = (VkAccelerationStructureKHR)req2.as };
      vrh.ret_val = (ds && ds->procs.vkGetAccelerationStructureDeviceAddressKHR) ? (int64_t)ds->procs.vkGetAccelerationStructureDeviceAddressKHR(ds->dev, &ai) : 0;
      break;
   }
   case 0xFFFF0033U: { /* CREATE_IVIEW */
      uint64_t d; memcpy(&d, body, 8);
      VkImageViewCreateInfo *ci = (VkImageViewCreateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkCreateImageView && thunk_reloc_VkImageViewCreateInfo(body, blen, ci)) {
         VkImageView v = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkCreateImageView(ds->dev, ci, NULL, &v);
         uint64_t h = (uint64_t)v; thunk_pack_bytes(&resp, &h, 8);
         struct nvk_thunk_iview_bridge_info bi; memset(&bi, 0, sizeof(bi));
         if (vrh.ret_val == VK_SUCCESS && g_be.b_query_iview) g_be.b_query_iview(ds->dev, v, &bi);
         thunk_pack_bytes(&resp, &bi, sizeof(bi));
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0034U: { /* DESTROY_IVIEW */
      struct { uint64_t dev, v; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkDestroyImageView) ds->procs.vkDestroyImageView(ds->dev, (VkImageView)req2.v, NULL);
      break;
   }
   case 0xFFFF0035U: { /* CREATE_SAMPLER */
      uint64_t d; memcpy(&d, body, 8);
      VkSamplerCreateInfo *ci = (VkSamplerCreateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkCreateSampler && thunk_reloc_VkSamplerCreateInfo(body, blen, ci)) {
         VkSampler s = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkCreateSampler(ds->dev, ci, NULL, &s);
         uint64_t h = (uint64_t)s; thunk_pack_bytes(&resp, &h, 8);
         struct nvk_thunk_sampler_bridge_info bi; memset(&bi, 0, sizeof(bi));
         if (vrh.ret_val == VK_SUCCESS && g_be.b_query_sampler) g_be.b_query_sampler(ds->dev, s, &bi);
         thunk_pack_bytes(&resp, &bi, sizeof(bi));
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0036U: { /* DESTROY_SAMPLER */
      struct { uint64_t dev, s; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkDestroySampler) ds->procs.vkDestroySampler(ds->dev, (VkSampler)req2.s, NULL);
      break;
   }
   case 0xFFFF0037U: { /* GET_DESC_TEXEL */
      struct { uint64_t dev; uint32_t type, _p; VkDescriptorAddressInfoEXT ai; } req2;
      memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      uint8_t out[64] = { 0 };
      if (ds && ds->procs.vkGetDescriptorEXT) {
         VkDescriptorGetInfoEXT gi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = (VkDescriptorType)req2.type };
         if (req2.type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) gi.data.pUniformTexelBuffer = &req2.ai;
         else gi.data.pStorageTexelBuffer = &req2.ai;
         ds->procs.vkGetDescriptorEXT(ds->dev, &gi, 16, out);
      }
      thunk_pack_bytes(&resp, out, 16);
      break;
   }
   case 0xFFFF0038U: { /* CREATE_SEM */
      uint64_t d; memcpy(&d, body, 8);
      VkSemaphoreCreateInfo *ci = (VkSemaphoreCreateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkCreateSemaphore && thunk_reloc_VkSemaphoreCreateInfo(body, blen, ci)) {
         VkSemaphore sem = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkCreateSemaphore(ds->dev, ci, NULL, &sem);
         uint64_t h = (uint64_t)sem; thunk_pack_bytes(&resp, &h, 8);
         uint32_t sem_id = UINT32_MAX;
         if (vrh.ret_val == VK_SUCCESS && g_be.b_query_sem) g_be.b_query_sem(ds->dev, sem, &sem_id);
         thunk_pack_bytes(&resp, &sem_id, 4);
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0039U: { /* DESTROY_SEM */
      struct { uint64_t dev, s; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkDestroySemaphore) ds->procs.vkDestroySemaphore(ds->dev, (VkSemaphore)req2.s, NULL);
      break;
   }
   case 0xFFFF003AU: { /* GET_SEM_VAL */
      struct { uint64_t dev, s; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      uint64_t val = 0;
      vrh.ret_val = (ds && ds->procs.vkGetSemaphoreCounterValue) ? (int64_t)ds->procs.vkGetSemaphoreCounterValue(ds->dev, (VkSemaphore)req2.s, &val) : VK_ERROR_DEVICE_LOST;
      thunk_pack_bytes(&resp, &val, 8);
      break;
   }
   case 0xFFFF003BU: { /* WAIT_SEMS */
      uint64_t d, to; memcpy(&d, body, 8); memcpy(&to, body + 8, 8);
      VkSemaphoreWaitInfo *wi = (VkSemaphoreWaitInfo *)(body + 16);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkWaitSemaphores && thunk_reloc_VkSemaphoreWaitInfo(body, blen, wi))
         vrh.ret_val = (int64_t)ds->procs.vkWaitSemaphores(ds->dev, wi, to);
      else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF003CU: { /* WAIT_FENCES */
      struct { uint64_t dev; uint32_t cnt; uint32_t wait_all; uint64_t timeout; } hdr;
      if (blen < sizeof(hdr)) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      memcpy(&hdr, body, sizeof(hdr));
      if (hdr.cnt > (blen - sizeof(hdr)) / sizeof(uint64_t)) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      struct vkd_dev_state *ds = find_dev(c, hdr.dev);
      if (!ds || !ds->procs.vkWaitForFences) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      VkFence stack_f[16];
      VkFence *fences = (hdr.cnt <= 16) ? stack_f : malloc((size_t)hdr.cnt * sizeof(VkFence));
      if (!fences) { vrh.ret_val = VK_ERROR_OUT_OF_HOST_MEMORY; break; }
      for (uint32_t i = 0; i < hdr.cnt; i++) {
         uint64_t fh = 0;
         memcpy(&fh, body + sizeof(hdr) + (size_t)i * 8U, 8U);
         fences[i] = (VkFence)fh;
      }
      vrh.ret_val = (int64_t)ds->procs.vkWaitForFences(ds->dev, hdr.cnt, fences, hdr.wait_all ? VK_TRUE : VK_FALSE, hdr.timeout);
      if (fences != stack_f) free(fences);
      break;
   }
   default: {
      struct vkd_dev_state *ds = first_dev(c);
      int rc = vkd_gen_dispatch(c, ds ? &ds->procs : &c->inst_procs, ch.opcode, body, blen, &resp, &vrh.ret_val);
      if (rc == -ENOSYS || rc == -ENOTSUP)
         rc = vkd_gen_dispatch(c, &c->inst_procs, ch.opcode, body, blen, &resp, &vrh.ret_val);
      if (rc != 0) rh.status = rc;
      break;
   }
   }

   vrh.payload_len = (uint32_t)resp.len;
   rh.payload_len = (uint32_t)(sizeof(vrh) + resp.len);
   struct iovec iov[3] = {
      { &rh, sizeof(rh) },
      { &vrh, sizeof(vrh) },
      { resp.data, resp.len },
   };
   int iovcnt = resp.len > 0 ? 3 : 2;
   size_t total = sizeof(rh) + sizeof(vrh) + resp.len;
   size_t done = 0;
   while (done < total) {
      struct iovec rem[3]; int rcnt = 0; size_t skip = done;
      for (int i = 0; i < iovcnt; i++) {
         if (skip >= iov[i].iov_len) { skip -= iov[i].iov_len; continue; }
         rem[rcnt].iov_base = (uint8_t *)iov[i].iov_base + skip;
         rem[rcnt].iov_len = iov[i].iov_len - skip;
         skip = 0; rcnt++;
      }
      ssize_t n = writev(reply_fd, rem, rcnt);
      if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; }
      done += (size_t)n;
   }
   thunk_buf_fini(&resp);
}

static void handle_wsi_create(struct vkd_client *c, int reply_fd, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_WSI_CREATE_SWAPCHAIN, 0, 0 };
   struct nvk_vkd_wsi_create_resp resp;
   memset(&resp, 0, sizeof(resp));
   resp.vk_result = VK_ERROR_INITIALIZATION_FAILED;
   if (rlen != sizeof(struct nvk_vkd_wsi_create_req)) { rh.payload_len = sizeof(resp); nvk_vkd_send_msg(reply_fd, &rh, &resp, -1); return; }
   const struct nvk_vkd_wsi_create_req *wr = (const struct nvk_vkd_wsi_create_req *)req;
   struct vkd_dev_state *ds = find_dev(c, wr->device);
   if (!ds) { rh.payload_len = sizeof(resp); nvk_vkd_send_msg(reply_fd, &rh, &resp, -1); return; }

   uint32_t n = wr->min_image_count;
   if (n < 3) n = 3;
   if (n > NVK_VKD_WSI_MAX_IMAGES) n = NVK_VKD_WSI_MAX_IMAGES;
   uint32_t bpp = (wr->format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8U : 4U;

   const char *p422_env = getenv("NVK_VKD_WSI_PACK_422");
   if (!p422_env || !p422_env[0]) p422_env = getenv("NVK_WSI_PACK_422");
   const bool p422_fmt_ok = (wr->format == VK_FORMAT_B8G8R8A8_UNORM ||
                             wr->format == VK_FORMAT_B8G8R8A8_SRGB ||
                             wr->format == VK_FORMAT_R8G8B8A8_UNORM ||
                             wr->format == VK_FORMAT_R8G8B8A8_SRGB);
   const bool is_srgb = (wr->format == VK_FORMAT_B8G8R8A8_SRGB ||
                         wr->format == VK_FORMAT_R8G8B8A8_SRGB);
   bool want_pack_422 = (getenv("NVK_VKD_BACKEND_LIB") == NULL) &&
                        !(p422_env && p422_env[0] == '0') &&
                        p422_fmt_ok &&
                        (wr->width >= 64U) && ((wr->width & 1U) == 0U) &&
                        ds->default_queue != VK_NULL_HANDLE &&
                        ds->procs.vkCreateShaderModule &&
                        ds->procs.vkCreateDescriptorSetLayout &&
                        ds->procs.vkCreatePipelineLayout &&
                        ds->procs.vkCreateComputePipelines &&
                        ds->procs.vkCreateDescriptorPool &&
                        ds->procs.vkAllocateDescriptorSets &&
                        ds->procs.vkUpdateDescriptorSets &&
                        ds->procs.vkCreateImageView &&
                        ds->procs.vkCmdBindPipeline &&
                        ds->procs.vkCmdBindDescriptorSets &&
                        ds->procs.vkCmdPushConstants &&
                        ds->procs.vkCmdDispatch &&
                        ds->procs.vkCmdPipelineBarrier &&
                        ds->procs.vkCmdCopyBuffer2;

   uint32_t pitch = want_pack_422
                       ? (((wr->width / 2U) * 4U + 255U) & ~255U)
                       : ((wr->width * bpp + 255U) & ~255U);
   uint64_t staging_sz = ((uint64_t)pitch * wr->height + 16383ULL) & ~16383ULL;

   struct vkd_swapchain *sc = calloc(1, sizeof(*sc));
   sc->id = ++ds->next_sc_id;
   sc->dev = ds->dev;
   sc->width = wr->width;
   sc->height = wr->height;
   sc->row_pitch = pitch;
   sc->bpp = bpp;
   sc->image_count = n;
   sc->staging_size = staging_sz;
   sc->present_sem_id = UINT32_MAX;
   sc->is_srgb = is_srgb;

   VkSemaphoreTypeCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tci };
   if (ds->procs.vkCreateSemaphore) ds->procs.vkCreateSemaphore(ds->dev, &sci, NULL, &sc->present_sem);
   if (sc->present_sem && g_be.b_query_sem) g_be.b_query_sem(ds->dev, sc->present_sem, &sc->present_sem_id);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = ds->copy_qfi,
   };
   if (ds->procs.vkCreateCommandPool) ds->procs.vkCreateCommandPool(ds->dev, &cpci, NULL, &sc->cmd_pool);
   if (sc->cmd_pool && ds->procs.vkAllocateCommandBuffers) {
      VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = sc->cmd_pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = n,
      };
      ds->procs.vkAllocateCommandBuffers(ds->dev, &cbai, sc->cmd_bufs);
   }

   VkMemoryPropertyFlags staging_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   VkPhysicalDeviceMemoryProperties mp;
   memset(&mp, 0, sizeof(mp));
   if (ds->client->inst_procs.vkGetPhysicalDeviceMemoryProperties)
      ds->client->inst_procs.vkGetPhysicalDeviceMemoryProperties(ds->pd, &mp);
   for (uint32_t i = 0; i < n; i++) {
      VkFormat view_fmts[2] = { (VkFormat)wr->format, (VkFormat)wr->format };
      uint32_t vfmt_cnt = 0;
      if (wr->format == VK_FORMAT_B8G8R8A8_UNORM || wr->format == VK_FORMAT_B8G8R8A8_SRGB) {
         view_fmts[0] = VK_FORMAT_B8G8R8A8_UNORM;
         view_fmts[1] = VK_FORMAT_B8G8R8A8_SRGB;
         vfmt_cnt = 2;
      } else if (wr->format == VK_FORMAT_R8G8B8A8_UNORM || wr->format == VK_FORMAT_R8G8B8A8_SRGB) {
         view_fmts[0] = VK_FORMAT_R8G8B8A8_UNORM;
         view_fmts[1] = VK_FORMAT_R8G8B8A8_SRGB;
         vfmt_cnt = 2;
      }
      VkImageFormatListCreateInfo flci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = vfmt_cnt,
         .pViewFormats = view_fmts,
      };
      VkImageCreateFlags icf = 0;
      const void *ipnext = NULL;
      if ((wr->swapchain_flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) || vfmt_cnt > 0) {
         icf |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
         if (vfmt_cnt > 0) ipnext = &flci;
      }
      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = ipnext,
         .flags = icf,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = (VkFormat)wr->format,
         .extent = { wr->width, wr->height, 1 },
         .mipLevels = 1, .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = wr->image_usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  (want_pack_422 ? VK_IMAGE_USAGE_SAMPLED_BIT : 0U),
         .sharingMode = (wr->image_sharing_mode == VK_SHARING_MODE_CONCURRENT)
                           ? VK_SHARING_MODE_EXCLUSIVE
                           : (VkSharingMode)wr->image_sharing_mode,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      if (ds->procs.vkCreateImage) ds->procs.vkCreateImage(ds->dev, &ici, NULL, &sc->images[i]);
      if (sc->images[i] && ds->procs.vkGetImageMemoryRequirements && ds->procs.vkAllocateMemory && ds->procs.vkBindImageMemory) {
         VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
         ds->procs.vkGetImageMemoryRequirements(ds->dev, sc->images[i], &mr);
         VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = find_mem_type(ds, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
         ds->procs.vkAllocateMemory(ds->dev, &mai, NULL, &sc->img_mems[i]);
         if (sc->img_mems[i]) ds->procs.vkBindImageMemory(ds->dev, sc->images[i], sc->img_mems[i], 0);
      }

      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = staging_sz,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };
      if (ds->procs.vkCreateBuffer) ds->procs.vkCreateBuffer(ds->dev, &bci, NULL, &sc->staging_bufs[i]);
      if (sc->staging_bufs[i] && ds->procs.vkGetBufferMemoryRequirements && ds->procs.vkAllocateMemory && ds->procs.vkBindBufferMemory) {
         VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
         ds->procs.vkGetBufferMemoryRequirements(ds->dev, sc->staging_bufs[i], &mr);
         uint32_t staging_mt = find_mem_type(ds, mr.memoryTypeBits, staging_req);
         if ((mp.memoryTypes[staging_mt].propertyFlags & staging_req) != staging_req)
            staging_mt = find_mem_type(ds, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
         VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size > staging_sz ? mr.size : staging_sz,
            .memoryTypeIndex = staging_mt,
         };
         ds->procs.vkAllocateMemory(ds->dev, &mai, NULL, &sc->staging_mems[i]);
         if (sc->staging_mems[i]) ds->procs.vkBindBufferMemory(ds->dev, sc->staging_bufs[i], sc->staging_mems[i], 0);
      }
      resp.images[i] = (uint64_t)sc->images[i];
      resp.staging_bufs[i] = (uint64_t)sc->staging_bufs[i];
      resp.staging_mems[i] = (uint64_t)sc->staging_mems[i];
   }

   if (want_pack_422) {
      VkResult pres = VK_SUCCESS;
      VkShaderModule sm = VK_NULL_HANDLE;
      const VkDescriptorSetLayoutBinding bindings[2] = {
         { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
           .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
         { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
           .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      };
      const VkDescriptorSetLayoutCreateInfo dsl_ci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2, .pBindings = bindings,
      };
      pres = ds->procs.vkCreateDescriptorSetLayout(ds->dev, &dsl_ci, NULL, &sc->pack_ds_layout);
      if (pres == VK_SUCCESS) {
         const VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 16 };
         const VkPipelineLayoutCreateInfo pl_ci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &sc->pack_ds_layout,
            .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
         };
         pres = ds->procs.vkCreatePipelineLayout(ds->dev, &pl_ci, NULL, &sc->pack_pipe_layout);
      }
      if (pres == VK_SUCCESS) {
         const VkShaderModuleCreateInfo sm_ci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = sizeof(wsi_pack_ycocg422_spv),
            .pCode = wsi_pack_ycocg422_spv,
         };
         pres = ds->procs.vkCreateShaderModule(ds->dev, &sm_ci, NULL, &sm);
      }
      if (pres == VK_SUCCESS) {
         const VkComputePipelineCreateInfo cp_ci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                       .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
            .layout = sc->pack_pipe_layout,
         };
         pres = ds->procs.vkCreateComputePipelines(ds->dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &sc->pack_pipeline);
      }
      if (sm && ds->procs.vkDestroyShaderModule)
         ds->procs.vkDestroyShaderModule(ds->dev, sm, NULL);
      if (pres == VK_SUCCESS) {
         const uint32_t max_sets = (n * 2U > 16U) ? (n * 2U) : 16U;
         const VkDescriptorPoolSize psizes[2] = {
            { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, max_sets },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets },
         };
         const VkDescriptorPoolCreateInfo dp_ci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = max_sets, .poolSizeCount = 2, .pPoolSizes = psizes,
         };
         pres = ds->procs.vkCreateDescriptorPool(ds->dev, &dp_ci, NULL, &sc->pack_desc_pool);
      }
      if (pres == VK_SUCCESS && ds->procs.vkCreateSemaphore) {
         pres = ds->procs.vkCreateSemaphore(ds->dev, &sci, NULL, &sc->pack_sem);
      }
      if (pres == VK_SUCCESS && ds->procs.vkCreateCommandPool) {
         const VkCommandPoolCreateInfo pcp_ci = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            .queueFamilyIndex = ds->default_qfi,
         };
         pres = ds->procs.vkCreateCommandPool(ds->dev, &pcp_ci, NULL, &sc->pack_cmd_pool);
      }
      if (pres == VK_SUCCESS && ds->procs.vkAllocateCommandBuffers) {
         const VkCommandBufferAllocateInfo pcb_ai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = sc->pack_cmd_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = n,
         };
         pres = ds->procs.vkAllocateCommandBuffers(ds->dev, &pcb_ai, sc->pack_cmd_bufs);
      }
      const uint32_t pc[4] = { wr->width, wr->height, pitch / 4U, is_srgb ? 1U : 0U };
      const uint32_t gx = ((wr->width / 2U) + 15U) / 16U;
      const uint32_t gy = (wr->height + 7U) / 8U;
      for (uint32_t i = 0; i < n && pres == VK_SUCCESS; i++) {
         const VkBufferCreateInfo pb_ci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = staging_sz,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
         };
         pres = ds->procs.vkCreateBuffer(ds->dev, &pb_ci, NULL, &sc->pack_vram_bufs[i]);
         if (pres == VK_SUCCESS) {
            VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
            ds->procs.vkGetBufferMemoryRequirements(ds->dev, sc->pack_vram_bufs[i], &mr);
            VkMemoryAllocateInfo mai = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
               .allocationSize = mr.size > staging_sz ? mr.size : staging_sz,
               .memoryTypeIndex = find_mem_type(ds, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            };
            pres = ds->procs.vkAllocateMemory(ds->dev, &mai, NULL, &sc->pack_vram_mems[i]);
            if (pres == VK_SUCCESS)
               pres = ds->procs.vkBindBufferMemory(ds->dev, sc->pack_vram_bufs[i], sc->pack_vram_mems[i], 0);
         }
         if (pres == VK_SUCCESS) {
            const VkImageViewCreateInfo iv_ci = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
               .image = sc->images[i],
               .viewType = VK_IMAGE_VIEW_TYPE_2D,
               .format = (VkFormat)wr->format,
               .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            pres = ds->procs.vkCreateImageView(ds->dev, &iv_ci, NULL, &sc->pack_views[i]);
         }
         if (pres == VK_SUCCESS) {
            const VkDescriptorSetAllocateInfo dsa_ci = {
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
               .descriptorPool = sc->pack_desc_pool,
               .descriptorSetCount = 1,
               .pSetLayouts = &sc->pack_ds_layout,
            };
            pres = ds->procs.vkAllocateDescriptorSets(ds->dev, &dsa_ci, &sc->pack_desc_sets[i]);
         }
         if (pres == VK_SUCCESS) {
            const VkDescriptorImageInfo dii = { .imageView = sc->pack_views[i], .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            const VkDescriptorBufferInfo dbi = { .buffer = sc->pack_vram_bufs[i], .offset = 0, .range = staging_sz };
            const VkWriteDescriptorSet writes[2] = {
               { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sc->pack_desc_sets[i],
                 .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &dii },
               { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sc->pack_desc_sets[i],
                 .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi },
            };
            ds->procs.vkUpdateDescriptorSets(ds->dev, 2, writes, 0, NULL);

            VkCommandBuffer pcb = sc->pack_cmd_bufs[i];
            const VkCommandBufferBeginInfo bi = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
               .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
            };
            ds->procs.vkBeginCommandBuffer(pcb, &bi);
            VkImageMemoryBarrier img_bar = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
               .srcAccessMask = 0,
               .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
               .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
               .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .image = sc->images[i],
               .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            ds->procs.vkCmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &img_bar);
            ds->procs.vkCmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, sc->pack_pipeline);
            ds->procs.vkCmdBindDescriptorSets(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, sc->pack_pipe_layout,
                                              0, 1, &sc->pack_desc_sets[i], 0, NULL);
            ds->procs.vkCmdPushConstants(pcb, sc->pack_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            ds->procs.vkCmdDispatch(pcb, gx, gy, 1);
            img_bar.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            img_bar.dstAccessMask = 0;
            img_bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            img_bar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            const VkBufferMemoryBarrier buf_bar = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
               .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .buffer = sc->pack_vram_bufs[i], .offset = 0, .size = staging_sz,
            };
            ds->procs.vkCmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &buf_bar, 1, &img_bar);
            ds->procs.vkEndCommandBuffer(pcb);

            VkCommandBuffer ccb = sc->cmd_bufs[i];
            if (ccb) {
               ds->procs.vkBeginCommandBuffer(ccb, &bi);
               const VkBufferCopy2 creg = { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .size = staging_sz };
               const VkCopyBufferInfo2 cbi = {
                  .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
                  .srcBuffer = sc->pack_vram_bufs[i],
                  .dstBuffer = sc->staging_bufs[i],
                  .regionCount = 1, .pRegions = &creg,
               };
               ds->procs.vkCmdCopyBuffer2(ccb, &cbi);
               ds->procs.vkEndCommandBuffer(ccb);
            }
         }
      }
      if (pres == VK_SUCCESS) {
         sc->pack_422 = true;
         fprintf(stderr, "[nvk-vkd][wsi-pack] 2:1 YCoCg422 GPU compute pack enabled (%ux%u, stride=%u B, %.2f MB/frame)\n",
                 wr->width, wr->height, pitch, staging_sz / (1024.0 * 1024.0));
      } else {
         destroy_swapchain_pack_resources(ds, sc);
         pitch = (wr->width * bpp + 255U) & ~255U;
         staging_sz = ((uint64_t)pitch * wr->height + 16383ULL) & ~16383ULL;
         sc->row_pitch = pitch;
         sc->staging_size = staging_sz;
         for (uint32_t i = 0; i < n; i++) {
            if (sc->staging_bufs[i] && ds->procs.vkDestroyBuffer) ds->procs.vkDestroyBuffer(ds->dev, sc->staging_bufs[i], NULL);
            if (sc->staging_mems[i] && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->staging_mems[i], NULL);
            sc->staging_bufs[i] = VK_NULL_HANDLE;
            sc->staging_mems[i] = VK_NULL_HANDLE;
            VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = staging_sz, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT };
            if (ds->procs.vkCreateBuffer) ds->procs.vkCreateBuffer(ds->dev, &bci, NULL, &sc->staging_bufs[i]);
            if (sc->staging_bufs[i] && ds->procs.vkGetBufferMemoryRequirements && ds->procs.vkAllocateMemory && ds->procs.vkBindBufferMemory) {
               VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
               ds->procs.vkGetBufferMemoryRequirements(ds->dev, sc->staging_bufs[i], &mr);
               uint32_t staging_mt = find_mem_type(ds, mr.memoryTypeBits, staging_req);
               if ((mp.memoryTypes[staging_mt].propertyFlags & staging_req) != staging_req)
                  staging_mt = find_mem_type(ds, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
               VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size > staging_sz ? mr.size : staging_sz, .memoryTypeIndex = staging_mt };
               ds->procs.vkAllocateMemory(ds->dev, &mai, NULL, &sc->staging_mems[i]);
               if (sc->staging_mems[i]) ds->procs.vkBindBufferMemory(ds->dev, sc->staging_bufs[i], sc->staging_mems[i], 0);
            }
            resp.staging_bufs[i] = (uint64_t)sc->staging_bufs[i];
            resp.staging_mems[i] = (uint64_t)sc->staging_mems[i];
         }
      }
   }

   sc->next = ds->swapchains; ds->swapchains = sc;
   resp.vk_result = VK_SUCCESS;
   resp.image_count = n;
   resp.swapchain_id = sc->id;
   resp.present_sem = (uint64_t)sc->present_sem;
   resp.present_sem_id = sc->present_sem_id;
   resp.row_pitch = pitch;
   resp.staging_size = staging_sz;
   resp.wsi_flags = (sc->pack_422 ? NVK_VKD_WSI_FLAG_PACK_422 : 0U) |
                    (sc->is_srgb ? NVK_VKD_WSI_FLAG_SRGB : 0U);
   rh.payload_len = sizeof(resp);
   nvk_vkd_send_msg(reply_fd, &rh, &resp, -1);
}

static void handle_wsi_acquire(struct vkd_client *c, int reply_fd, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_WSI_ACQUIRE, sizeof(struct nvk_vkd_wsi_acquire_resp), 0 };
   struct nvk_vkd_wsi_acquire_resp resp = { VK_ERROR_SURFACE_LOST_KHR, 0 };
   if (rlen == sizeof(struct nvk_vkd_wsi_acquire_req)) {
      const struct nvk_vkd_wsi_acquire_req *ar = (const struct nvk_vkd_wsi_acquire_req *)req;
      struct vkd_dev_state *ds = find_dev(c, ar->device);
      for (struct vkd_swapchain *sc = ds ? ds->swapchains : NULL; sc; sc = sc->next) {
         if (sc->id == ar->swapchain_id) {
            uint32_t idx = sc->next_idx % sc->image_count;
            sc->next_idx = (idx + 1) % sc->image_count;
            resp.image_index = idx;
            resp.vk_result = VK_SUCCESS;
            uint64_t wait_seq = sc->img_present_seq[idx];
            if ((ar->semaphore != 0 || ar->fence != 0 || wait_seq > 0) && ds->procs.vkQueueSubmit2) {
               VkQueue sq = ds->copy_queue ? ds->copy_queue : ds->default_queue;
               if (sq) {
                  VkSemaphoreSubmitInfo wi = {
                     .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                     .semaphore = sc->present_sem,
                     .value = wait_seq,
                     .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  };
                  VkSemaphoreSubmitInfo si_sig = {
                     .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                     .semaphore = (VkSemaphore)ar->semaphore,
                     .value = 0,
                     .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  };
                  bool has_wait = (wait_seq > 0 && sc->present_sem != VK_NULL_HANDLE);
                  bool has_sig = (ar->semaphore != 0);
                  VkSubmitInfo2 sub = {
                     .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                     .waitSemaphoreInfoCount = has_wait ? 1U : 0U,
                     .pWaitSemaphoreInfos = has_wait ? &wi : NULL,
                     .signalSemaphoreInfoCount = has_sig ? 1U : 0U,
                     .pSignalSemaphoreInfos = has_sig ? &si_sig : NULL,
                  };
                  ds->procs.vkQueueSubmit2(sq, 1, &sub, (VkFence)ar->fence);
               }
            }
            break;
         }
      }
   }
   nvk_vkd_send_msg(reply_fd, &rh, &resp, -1);
}

static void handle_wsi_present(struct vkd_client *c, int reply_fd, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_WSI_PRESENT, sizeof(struct nvk_vkd_wsi_present_resp), 0 };
   struct nvk_vkd_wsi_present_resp resp = { VK_ERROR_SURFACE_LOST_KHR, 0, 0 };
   if (rlen >= sizeof(struct nvk_vkd_wsi_present_req)) {
      const struct nvk_vkd_wsi_present_req *pr = (const struct nvk_vkd_wsi_present_req *)req;
      struct vkd_dev_state *ds = find_dev(c, pr->device);
      for (struct vkd_swapchain *sc = ds ? ds->swapchains : NULL; sc; sc = sc->next) {
         if (sc->id == pr->swapchain_id && pr->image_index < sc->image_count) {
            uint64_t seq = ++sc->present_seq;
            VkCommandBuffer cb = sc->cmd_bufs[pr->image_index];
            if (sc->pack_422 && sc->pack_cmd_bufs[pr->image_index] && cb &&
                ds->procs.vkQueueSubmit2) {
               uint32_t wait_cnt = pr->wait_sem_count;
               const uint32_t avail_sems = (rlen - (uint32_t)sizeof(*pr)) / (uint32_t)sizeof(uint64_t);
               if (wait_cnt > avail_sems) wait_cnt = avail_sems;
               VkSemaphoreSubmitInfo stack_waits[16];
               VkSemaphoreSubmitInfo *waits = stack_waits;
               if (wait_cnt > 16) {
                  waits = calloc(wait_cnt, sizeof(*waits));
                  if (!waits) { waits = stack_waits; wait_cnt = 16; }
               }
               for (uint32_t wi = 0; wi < wait_cnt; wi++) {
                  uint64_t sem_h = 0;
                  memcpy(&sem_h, req + sizeof(*pr) + (size_t)wi * sizeof(uint64_t), sizeof(sem_h));
                  waits[wi] = (VkSemaphoreSubmitInfo) {
                     .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                     .semaphore = (VkSemaphore)sem_h,
                     .value = 0,
                     .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  };
               }
               VkQueue gfx_q = pr->queue ? (VkQueue)pr->queue : ds->default_queue;
               VkSemaphoreSubmitInfo psig = {
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                  .semaphore = sc->pack_sem,
                  .value = seq,
                  .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
               };
               VkCommandBufferSubmitInfo pcbsi = {
                  .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                  .commandBuffer = sc->pack_cmd_bufs[pr->image_index],
               };
               VkSubmitInfo2 psi = {
                  .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                  .waitSemaphoreInfoCount = wait_cnt,
                  .pWaitSemaphoreInfos = wait_cnt ? waits : NULL,
                  .commandBufferInfoCount = 1, .pCommandBufferInfos = &pcbsi,
                  .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &psig,
               };
               ds->procs.vkQueueSubmit2(gfx_q, 1, &psi, VK_NULL_HANDLE);
               if (waits != stack_waits) free(waits);

               VkSemaphoreSubmitInfo pwait = {
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                  .semaphore = sc->pack_sem,
                  .value = seq,
                  .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
               };
               VkSemaphoreSubmitInfo sig = {
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                  .semaphore = sc->present_sem,
                  .value = seq,
                  .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
               };
               VkCommandBufferSubmitInfo cbsi = {
                  .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                  .commandBuffer = cb,
               };
               VkSubmitInfo2 si = {
                  .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                  .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &pwait,
                  .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbsi,
                  .signalSemaphoreInfoCount = sc->present_sem ? 1 : 0, .pSignalSemaphoreInfos = &sig,
               };
               VkQueue copy_q = ds->copy_queue ? ds->copy_queue : gfx_q;
               ds->procs.vkQueueSubmit2(copy_q, 1, &si, (VkFence)pr->present_fence);
            } else if (cb && ds->procs.vkBeginCommandBuffer && ds->procs.vkCmdCopyImageToBuffer2 &&
                ds->procs.vkEndCommandBuffer && ds->procs.vkQueueSubmit2) {
               VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
               ds->procs.vkBeginCommandBuffer(cb, &bi);
               VkBufferImageCopy2 reg = {
                  .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                  .bufferRowLength = sc->row_pitch / (sc->bpp ? sc->bpp : 4U),
                  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                  .imageExtent = { sc->width, sc->height, 1 },
               };
               VkCopyImageToBufferInfo2 ci = {
                  .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
                  .srcImage = sc->images[pr->image_index],
                  .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  .dstBuffer = sc->staging_bufs[pr->image_index],
                  .regionCount = 1, .pRegions = &reg,
               };
               ds->procs.vkCmdCopyImageToBuffer2(cb, &ci);
               ds->procs.vkEndCommandBuffer(cb);
               VkSemaphoreSubmitInfo sig = {
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                  .semaphore = sc->present_sem,
                  .value = seq,
                  .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
               };
               VkQueue submit_q = ds->copy_queue ? ds->copy_queue : (VkQueue)pr->queue;
               uint32_t wait_cnt = pr->wait_sem_count;
               const uint32_t avail_sems = (rlen - (uint32_t)sizeof(*pr)) / (uint32_t)sizeof(uint64_t);
               if (wait_cnt > avail_sems) wait_cnt = avail_sems;

               VkSemaphoreSubmitInfo stack_waits[16];
               VkSemaphoreSubmitInfo *waits = stack_waits;
               if (wait_cnt > 16) {
                  waits = calloc(wait_cnt, sizeof(*waits));
                  if (!waits) { waits = stack_waits; wait_cnt = 16; }
               }
               for (uint32_t wi = 0; wi < wait_cnt; wi++) {
                  uint64_t sem_h = 0;
                  memcpy(&sem_h, req + sizeof(*pr) + (size_t)wi * sizeof(uint64_t), sizeof(sem_h));
                  waits[wi] = (VkSemaphoreSubmitInfo) {
                     .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                     .semaphore = (VkSemaphore)sem_h,
                     .value = 0,
                     .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                  };
               }

               /* If caller passed no wait semaphores and we submit the copy on
                * COPY5 (different from pr->queue / GR0), chain via an internal
                * timeline semaphore so prior GR0 rendering completes first. */
               if (wait_cnt == 0 && submit_q != (VkQueue)pr->queue && pr->queue != 0) {
                  if (!ds->wsi_order_sem && ds->procs.vkCreateSemaphore) {
                     VkSemaphoreTypeCreateInfo otci = {
                        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
                     };
                     VkSemaphoreCreateInfo osci = {
                        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                        .pNext = &otci,
                     };
                     ds->procs.vkCreateSemaphore(ds->dev, &osci, NULL, &ds->wsi_order_sem);
                  }
                  if (ds->wsi_order_sem) {
                     uint64_t oseq = ++ds->wsi_order_seq;
                     VkSemaphoreSubmitInfo osig = {
                        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                        .semaphore = ds->wsi_order_sem,
                        .value = oseq,
                        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                     };
                     VkSubmitInfo2 osi = {
                        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                        .signalSemaphoreInfoCount = 1,
                        .pSignalSemaphoreInfos = &osig,
                     };
                     if (ds->procs.vkQueueSubmit2((VkQueue)pr->queue, 1, &osi, VK_NULL_HANDLE) == VK_SUCCESS) {
                        waits[0] = (VkSemaphoreSubmitInfo) {
                           .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                           .semaphore = ds->wsi_order_sem,
                           .value = oseq,
                           .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        };
                        wait_cnt = 1;
                     }
                  }
               }

               VkCommandBufferSubmitInfo cbsi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb };
               VkSubmitInfo2 si = {
                  .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                  .waitSemaphoreInfoCount = wait_cnt,
                  .pWaitSemaphoreInfos = wait_cnt ? waits : NULL,
                  .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbsi,
                  .signalSemaphoreInfoCount = sc->present_sem ? 1 : 0, .pSignalSemaphoreInfos = &sig,
               };
               ds->procs.vkQueueSubmit2(submit_q, 1, &si, (VkFence)pr->present_fence);
               if (waits != stack_waits) free(waits);
            } else if (pr->present_fence != 0 && ds->procs.vkQueueSubmit2) {
               VkQueue sq = ds->copy_queue ? ds->copy_queue : ds->default_queue;
               if (sq) {
                  VkSubmitInfo2 fsi = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
                  ds->procs.vkQueueSubmit2(sq, 1, &fsi, (VkFence)pr->present_fence);
               }
            }
            resp.vk_result = VK_SUCCESS;
            resp.present_seq = seq;
            sc->img_present_seq[pr->image_index] = seq;
            break;
         }
      }
   }
   nvk_vkd_send_msg(reply_fd, &rh, &resp, -1);
}

static void handle_wsi_destroy(struct vkd_client *c, int reply_fd, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_WSI_DESTROY_SWAPCHAIN, 0, 0 };
   if (rlen == sizeof(struct nvk_vkd_wsi_destroy_req)) {
      const struct nvk_vkd_wsi_destroy_req *dr = (const struct nvk_vkd_wsi_destroy_req *)req;
      struct vkd_dev_state *ds = find_dev(c, dr->device);
      if (ds) {
         for (struct vkd_swapchain **pp = &ds->swapchains; *pp; pp = &(*pp)->next) {
            if ((*pp)->id == dr->swapchain_id) {
               struct vkd_swapchain *sc = *pp; *pp = sc->next;
               if (ds->copy_queue && ds->procs.vkQueueWaitIdle) ds->procs.vkQueueWaitIdle(ds->copy_queue);
               if (sc->pack_422 && ds->default_queue && ds->procs.vkQueueWaitIdle) ds->procs.vkQueueWaitIdle(ds->default_queue);
               destroy_swapchain_pack_resources(ds, sc);
               if (sc->cmd_pool && ds->procs.vkDestroyCommandPool) ds->procs.vkDestroyCommandPool(ds->dev, sc->cmd_pool, NULL);
               if (sc->present_sem && ds->procs.vkDestroySemaphore) ds->procs.vkDestroySemaphore(ds->dev, sc->present_sem, NULL);
               for (uint32_t i = 0; i < sc->image_count; i++) {
                  if (sc->staging_bufs[i] && ds->procs.vkDestroyBuffer) ds->procs.vkDestroyBuffer(ds->dev, sc->staging_bufs[i], NULL);
                  if (sc->staging_mems[i] && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->staging_mems[i], NULL);
                  if (sc->images[i] && ds->procs.vkDestroyImage) ds->procs.vkDestroyImage(ds->dev, sc->images[i], NULL);
                  if (sc->img_mems[i] && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->img_mems[i], NULL);
               }
               free(sc);
               break;
            }
         }
      }
   }
   nvk_vkd_send_msg(reply_fd, &rh, NULL, -1);
}

static void *vkd_client_thread(void *arg) {
   int fd = (int)(intptr_t)arg;
   nvk_vkd_tune_sock(fd);
   struct vkd_client *c = NULL;

   uint8_t *buf = NULL;
   uint32_t buf_cap = 0;
   for (;;) {
      struct nvk_vkd_hdr hdr;
      if (nvk_vkd_recv_hdr(fd, &hdr, NULL) != 0)
         break;
      if (hdr.payload_len > buf_cap) {
         buf_cap = hdr.payload_len;
         buf = realloc(buf, buf_cap);
         if (!buf) break;
      }
      if (hdr.payload_len > 0 && nvk_vkd_recv_exact(fd, buf, hdr.payload_len, NULL) != 0)
         break;

      switch (hdr.op) {
      case NVK_VKD_OP_PING: {
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_PING, 0, 0 };
         nvk_vkd_send_msg(fd, &rh, NULL, -1);
         break;
      }
      case NVK_VKD_OP_HELLO: {
         if (!ensure_client(&c)) {
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_HELLO, 0, -ENOMEM };
            nvk_vkd_send_msg(fd, &rh, NULL, -1);
            break;
         }
         struct nvk_vkd_hello_resp resp = {
            .version = NVK_VKD_PROTO_VER,
            .icd_version = 5,
#if defined(__aarch64__)
            .server_is_arm64 = 1U,
#else
            .server_is_arm64 = 0U,
#endif
            .server_translated = srv_is_translated(),
            .has_host_bridge = g_be.has_bridge ? 1U : 0U,
            .has_vkd3d_shader = g_be.vkd3d_compile_dxil ? 1U : 0U,
            .session_id = c->session_id,
         };
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_HELLO, sizeof(resp), 0 };
         nvk_vkd_send_msg(fd, &rh, &resp, -1);
         break;
      }
      case NVK_VKD_OP_JOIN_SESSION: {
         int st = -EINVAL;
         if (hdr.payload_len == sizeof(struct nvk_vkd_join_req)) {
            struct nvk_vkd_join_req jreq;
            memcpy(&jreq, buf, sizeof(jreq));
            struct vkd_client *joined = vkd_client_join(jreq.session_id);
            if (joined) {
               if (c) vkd_client_release(c);
               c = joined;
               st = 0;
            } else {
               st = -ENOENT;
            }
         }
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_JOIN_SESSION, 0, st };
         nvk_vkd_send_msg(fd, &rh, NULL, -1);
         break;
      }
      case NVK_VKD_OP_SETUP_DEV_RING:
         if (ensure_client(&c)) handle_setup_ring(c, fd, buf, hdr.payload_len);
         break;
      case NVK_VKD_OP_BIND_CMD_POOL_RING:
      case NVK_VKD_OP_UNBIND_CMD_POOL_RING:
      case NVK_VKD_OP_DRAIN_RING_SYNC: {
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, 0, 0 };
         nvk_vkd_send_msg(fd, &rh, NULL, -1);
         break;
      }
      case NVK_VKD_OP_BRIDGE_QUERY_DEVICE: {
         struct nvk_thunk_dev_bridge_info bi; memset(&bi, 0, sizeof(bi));
         int st = -ENOTSUP;
         if (hdr.payload_len == 8 && g_be.b_query_dev) {
            uint64_t dh; memcpy(&dh, buf, 8);
            st = (int)g_be.b_query_dev((VkDevice)dh, &bi);
         }
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, st == 0 ? sizeof(bi) : 0, st };
         nvk_vkd_send_msg(fd, &rh, st == 0 ? &bi : NULL, -1);
         break;
      }
      case NVK_VKD_OP_BRIDGE_QUERY_MEM: {
         struct nvk_thunk_mem_bridge_info bi; memset(&bi, 0, sizeof(bi));
         int send_fd = -1, st = -ENOTSUP;
         if (hdr.payload_len == sizeof(struct nvk_thunk_mem_bridge_req) && g_be.b_query_mem) {
            const struct nvk_thunk_mem_bridge_req *mr = (const struct nvk_thunk_mem_bridge_req *)buf;
            st = g_be.b_query_mem((VkDevice)mr->device, (VkDeviceMemory)mr->memory, &bi, mr->want_fd != 0, &send_fd);
         }
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, st == 0 ? sizeof(bi) : 0, st };
         nvk_vkd_send_msg(fd, &rh, st == 0 ? &bi : NULL, st == 0 ? send_fd : -1);
         if (send_fd >= 0) close(send_fd);
         break;
      }
      case NVK_VKD_OP_BRIDGE_DUP_SEM_POOL: {
         uint64_t sz = 0; int send_fd = -1, st = -ENOTSUP;
         if (hdr.payload_len == 8 && g_be.b_dup_sem_pool) {
            uint64_t dh; memcpy(&dh, buf, 8);
            send_fd = g_be.b_dup_sem_pool((VkDevice)dh, &sz);
            st = send_fd >= 0 ? 0 : send_fd;
         }
         struct nvk_thunk_sem_pool_resp sr = { sz };
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, st == 0 ? sizeof(sr) : 0, st };
         nvk_vkd_send_msg(fd, &rh, st == 0 ? &sr : NULL, st == 0 ? send_fd : -1);
         if (send_fd >= 0) close(send_fd);
         break;
      }
      case NVK_VKD_OP_VK_CALL:
         if (ensure_client(&c)) handle_vk_call(c, fd, buf, hdr.payload_len);
         break;
      case NVK_VKD_OP_WSI_CREATE_SWAPCHAIN:
         if (ensure_client(&c)) handle_wsi_create(c, fd, buf, hdr.payload_len);
         break;
      case NVK_VKD_OP_WSI_ACQUIRE:
         if (ensure_client(&c)) handle_wsi_acquire(c, fd, buf, hdr.payload_len);
         break;
      case NVK_VKD_OP_WSI_PRESENT:
         if (ensure_client(&c)) handle_wsi_present(c, fd, buf, hdr.payload_len);
         break;
      case NVK_VKD_OP_WSI_DESTROY_SWAPCHAIN:
         if (ensure_client(&c)) handle_wsi_destroy(c, fd, buf, hdr.payload_len);
         break;
      case NVK_VKD_OP_VKD3D_COMPILE_DXIL:
      case NVK_VKD_OP_VKD3D_COMPILE_DXIL_EXPORT: {
         pfn_vkd3d_compile_host fn = (hdr.op == NVK_VKD_OP_VKD3D_COMPILE_DXIL)
            ? g_be.vkd3d_compile_dxil : g_be.vkd3d_compile_dxil_export;
         uint8_t *out_buf = NULL; uint32_t out_len = 0;
         int st = fn ? fn(buf, hdr.payload_len, &out_buf, &out_len) : -ENOSYS;
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, st == 0 ? out_len : 0, st };
         nvk_vkd_send_msg(fd, &rh, st == 0 ? out_buf : NULL, -1);
         free(out_buf);
         break;
      }
      default: {
         struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, 0, -ENOSYS };
         nvk_vkd_send_msg(fd, &rh, NULL, -1);
         break;
      }
      }
   }

   free(buf);
   if (c) vkd_client_release(c);
   vkd_client_unregister(fd);
   return NULL;
}

int main(int argc, char **argv) {
   setvbuf(stdout, NULL, _IONBF, 0);
   setvbuf(stderr, NULL, _IONBF, 0);

   const char *sock_path = (argc > 1 && argv[1][0]) ? argv[1] : getenv("NVK_VKD_SOCK");
   if (!sock_path || !sock_path[0]) sock_path = NVK_VKD_DEFAULT_SOCK;

   struct sigaction sa;
   memset(&sa, 0, sizeof(sa));
   sa.sa_handler = on_sig;
   sigemptyset(&sa.sa_mask);
   sigaction(SIGINT, &sa, NULL);
   sigaction(SIGTERM, &sa, NULL);
   signal(SIGPIPE, SIG_IGN);

   const bool direct_mode = vkd_direct_gpu_requested();
   if (direct_mode) {
      setenv("NVGPU_DIRECT", "1", 1);
      setenv("NVGPU_NO_BROKER", "1", 1);
   }

   if (!load_backend()) return 1;

   if (direct_mode && !getenv("NVK_VKD_BACKEND_LIB")) {
      pfn_nvgpu_vk_open fn_open = (pfn_nvgpu_vk_open)dlsym(RTLD_DEFAULT, "nvgpu_vk_open");
      if (!fn_open) fn_open = (pfn_nvgpu_vk_open)dlsym(g_be.vk_lib, "nvgpu_vk_open");
      g_direct_shutdown = (pfn_nvgpu_vk_shutdown_checked)dlsym(RTLD_DEFAULT, "nvgpu_vk_shutdown_checked");
      if (!g_direct_shutdown) g_direct_shutdown = (pfn_nvgpu_vk_shutdown_checked)dlsym(g_be.vk_lib, "nvgpu_vk_shutdown_checked");
      if (!fn_open || !g_direct_shutdown) {
         fprintf(stderr, "[nvk-vkd] FATAL: direct GPU mode requires nvgpu_vk_open and nvgpu_vk_shutdown_checked\n");
         return 1;
      }
      sigset_t stops;
      sigemptyset(&stops);
      sigaddset(&stops, SIGINT);
      sigaddset(&stops, SIGTERM);
      pthread_sigmask(SIG_BLOCK, &stops, NULL);
      fprintf(stderr, "[nvk-vkd] Booting RTX 5070 in direct in-process GPU mode...\n");
      int brc = fn_open(NULL, &g_direct_ctx);
      sigaction(SIGINT, &sa, NULL);
      sigaction(SIGTERM, &sa, NULL);
      pthread_sigmask(SIG_UNBLOCK, &stops, NULL);
      if (brc != 0 || !g_direct_ctx) {
         fprintf(stderr, "[nvk-vkd] FATAL: direct nvgpu_vk_open() failed (%d)\n", brc);
         return 1;
      }
      fprintf(stderr, "[nvk-vkd] Direct GPU mode ACTIVE (in-process GSP-RM owner)\n");
   }

   unlink(sock_path);
   int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
   if (lfd < 0) {
      perror("socket");
      if (g_direct_ctx && g_direct_shutdown) g_direct_shutdown();
      return 1;
   }
   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   addr.sun_family = AF_UNIX;
   if (strlcpy(addr.sun_path, sock_path, sizeof(addr.sun_path)) >= sizeof(addr.sun_path)) {
      fprintf(stderr, "[nvk-vkd] socket path too long\n");
      close(lfd);
      if (g_direct_ctx && g_direct_shutdown) g_direct_shutdown();
      return 1;
   }
   if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 16) != 0) {
      perror("bind/listen");
      close(lfd);
      if (g_direct_ctx && g_direct_shutdown) g_direct_shutdown();
      return 1;
   }
   chmod(sock_path, 0600);
   fprintf(stderr, "[nvk-vkd] Listening on %s\n", sock_path);
   fflush(stderr);

   while (!g_stop) {
      fd_set fds; FD_ZERO(&fds); FD_SET(lfd, &fds);
      struct timeval tv = { 0, 200000 };
      int r = select(lfd + 1, &fds, NULL, NULL, &tv);
      if (r <= 0) continue;
      int cfd = accept(lfd, NULL, NULL);
      if (cfd < 0) continue;
      if (!vkd_client_register(cfd)) {
         close(cfd);
         continue;
      }
      pthread_t th;
      pthread_attr_t attr;
      pthread_attr_init(&attr);
      pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
      if (pthread_create(&th, &attr, vkd_client_thread, (void *)(intptr_t)cfd) != 0)
         vkd_client_unregister(cfd);
      pthread_attr_destroy(&attr);
   }

   close(lfd);
   unlink(sock_path);
   drain_vkd_clients();

   int exit_rc = 0;
   if (g_direct_ctx && g_direct_shutdown) {
      fprintf(stderr, "[nvk-vkd] All clients drained — performing DART-safe GSP halt...\n");
      if (g_direct_shutdown() != 0) {
         fprintf(stderr, "[nvk-vkd] Firmware halt or bus shutdown required recovery\n");
         exit_rc = 1;
      }
      g_direct_ctx = NULL;
   }
   if (exit_rc == 0)
      fprintf(stderr, "[nvk-vkd] Exited cleanly.\n");
   return exit_rc;
}
