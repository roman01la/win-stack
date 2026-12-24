/*
 * vk_thunk_client.c
 *
 * Thin x86_64 Vulkan ICD shim forwarding Mesa NVK calls over zero-copy
 * MAP_SHARED POSIX shm SPSC rings + AF_UNIX control RPC to native arm64 nvk-vkd.
 */
#define VK_USE_PLATFORM_METAL_EXT 1
#define VK_THUNK_CLIENT_TU 1
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>
#include <vulkan/vk_icd.h>

#include "vk_thunk_proto.h"
#include "vk_thunk_ring.h"
#include "vk_thunk_metal.h"
#include "vk_bar1_align_emu.h"
#include "gen_vk_thunk_ops.h"
static size_t thunk_lookup_dut_size(VkDescriptorUpdateTemplate dut);
static void thunk_sanitize_features2(VkPhysicalDeviceFeatures2 *f2);
#include "gen_vk_thunk_structs.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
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

#ifndef ICD_LOADER_MAGIC
#define ICD_LOADER_MAGIC 0x01CDC0DE
#endif

/* ============================================================================
 * Extensions intentionally omitted from thunk (kept 100% consistent with
 * vkGetDeviceProcAddr / vkEnumerateDeviceExtensionProperties).
 * ============================================================================ */
static bool is_filtered_device_ext(const char *name) {
   static const char *const k_filtered[] = {
      "VK_KHR_external_memory_fd",
      "VK_KHR_external_semaphore_fd",
      "VK_KHR_external_fence_fd",
      "VK_EXT_external_memory_dma_buf",
      "VK_EXT_external_semaphore_drm_syncobj",
      "VK_EXT_image_drm_format_modifier",
      "VK_KHR_video_queue",
      "VK_KHR_video_decode_queue",
      "VK_KHR_video_decode_h264",
      "VK_KHR_video_decode_h265",
      "VK_KHR_video_decode_av1",
      "VK_KHR_video_encode_queue",
      "VK_KHR_video_encode_h264",
      "VK_KHR_video_encode_h265",
      "VK_KHR_video_encode_av1",
      "VK_VALVE_descriptor_set_host_mapping",
      "VK_EXT_device_generated_commands",
      "VK_EXT_shader_object",
      "VK_KHR_pipeline_binary",
      "VK_KHR_optical_flow",
      "VK_NV_optical_flow",
      "VK_EXT_opacity_micromap",
      "VK_KHR_device_address_commands",
      "VK_EXT_host_image_copy",
      "VK_EXT_external_memory_host",
      "VK_EXT_present_timing",
      "VK_NV_low_latency2",
      "VK_NV_device_diagnostic_checkpoints",
      NULL
   };
   for (size_t i = 0; k_filtered[i]; i++) {
      if (strcmp(name, k_filtered[i]) == 0)
         return true;
   }
   return false;
}

/* ============================================================================
 * Forward declarations & handle wrapper structs
 * ============================================================================ */
struct thunk_disp_hdr {
   uintptr_t loader_magic;
   uint64_t  remote;
};

#define THUNK_AUX_SOCKS 8

struct thunk_conn {
   int             sock;
   pthread_mutex_t rpc_lock;
   uint64_t        session_id;
   int             aux_count;
   int             aux_socks[THUNK_AUX_SOCKS];
   pthread_mutex_t aux_locks[THUNK_AUX_SOCKS];
   uint32_t        aux_rr;
   uint32_t        has_host_bridge;
   uint32_t        server_is_arm64;
   uint32_t        server_translated;
};

struct thunk_instance {
   struct thunk_disp_hdr hdr;
   struct thunk_conn    *conn;
   uint32_t              pdev_count;
   struct thunk_physdev *pdevs;
};

struct thunk_physdev {
   struct thunk_disp_hdr  hdr;
   struct thunk_instance *inst;
};

struct thunk_slab_map {
   bool     mapped;
   int      fd;
   uint8_t *cpu;
   uint64_t size;
};

#define THUNK_HASH_CAP 4096U
struct thunk_u64_entry {
   uint64_t key;
   uint64_t val;
   uint32_t aux0;
   uint32_t aux1;
   uint8_t  used;
};

struct thunk_mem_rec {
   uint64_t                         handle;
   uint64_t                         alloc_size;
   bool                             info_valid;
   struct nvk_thunk_mem_bridge_info info;
   int                              shadow_fd;
   uint8_t                         *shadow_base;
   void                            *active_map;
   uint64_t                         active_map_size;
   bool                             active_is_placed;
   bool                             in_shd_list;
   struct nvk_thunk_shadow_ext_meta *promo_ext_meta;
   uint32_t                         promo_slot_idx;
   struct thunk_mem_rec            *shadow_next;
   struct thunk_mem_rec            *hash_next;
};

struct thunk_iview_rec {
   uint64_t                           handle;
   struct nvk_thunk_iview_bridge_info info;
   struct thunk_iview_rec            *next;
};

struct thunk_sampler_rec {
   uint64_t                             handle;
   struct nvk_thunk_sampler_bridge_info info;
   struct thunk_sampler_rec            *next;
};

struct thunk_sem_rec {
   uint64_t              handle;
   bool                  is_timeline;
   uint32_t              sem_id;
   struct thunk_sem_rec *next;
};

struct thunk_cmdpool_rec {
   uint64_t                  handle;
   uint32_t                  ring_slot;
   struct thunk_cmdpool_rec *next;
};

struct thunk_device {
   struct thunk_disp_hdr              hdr;
   struct thunk_physdev              *pd;
   struct thunk_conn                 *conn;
   struct nvk_thunk_dev_bridge_info   bridge;
   bool                               has_bridge;

   /* Shared 64 MB ring slab (15 cmd rings + 1 ctrl ring) */
   int                                ring_fd;
   uint8_t                           *ring_slab;
   uint64_t                           ring_slab_size;
   uint32_t                           promo_epoch_seen;
   struct thunk_device_ring_slot {
      struct nvk_vkd_ring_view view;
      pthread_mutex_t          lock;
      uint32_t                 pool_refs;
   } rings[NVK_VKD_TOTAL_RING_SLOTS];
   uint32_t                           next_pool_slot;

   /* Shared hardware timeline semaphore pool (optional, zero-IPC waits) */
   int                                sem_pool_fd;
   uint8_t                           *sem_pool_cpu;
   uint64_t                           sem_pool_size;

   /* Shared GART slabs */
   pthread_mutex_t                    mem_lock;
   struct thunk_slab_map              slabs[128];
   struct thunk_mem_rec              *mem_buckets[1024];

   /* Lazy BAR1 map-only client */
   bool                               bar1_tried;
   bool                               bar1_mapped;
   void                              *bar1_lib;
   _Alignas(16) uint8_t               bar1_client_buf[1024];
   uint8_t                           *bar1_cpu;
   size_t                             bar1_size;

   /* Descriptor & BDA fast-path caches */
   pthread_mutex_t                    cache_lock;
   struct thunk_u64_entry             bda_buf_cache[THUNK_HASH_CAP];
   struct thunk_u64_entry             bda_as_cache[THUNK_HASH_CAP];
   struct thunk_iview_rec            *iview_buckets[1024];
   struct thunk_sampler_rec          *sampler_buckets[256];
   struct thunk_sem_rec              *sem_buckets[512];
   struct thunk_cmdpool_rec          *pool_buckets[128];
   struct thunk_cmdbuf               *cmdbufs_head;
};

struct thunk_queue {
   struct thunk_disp_hdr hdr;
   struct thunk_device  *dev;
   uint32_t              family_index;
   uint32_t              queue_index;
};

struct thunk_cmdbuf {
   struct thunk_disp_hdr hdr;
   struct thunk_device  *dev;
   uint64_t              pool_handle;
   uint32_t              ring_slot;
   uint8_t              *tape_buf;
   uint32_t              tape_len;
   uint32_t              tape_cap;
   uint32_t              tape_last_rec_off;
   struct thunk_cmdbuf  *dev_prev;
   struct thunk_cmdbuf  *dev_next;
};

struct thunk_surface {
   uint64_t    magic;
   bool        is_display;
   uint64_t    remote_surface;
   const void *ca_metal_layer;
};
#define THUNK_SURFACE_MAGIC 0x5448534655524653ULL

struct thunk_swapchain {
   uint64_t                    magic;
   bool                        is_display;
   uint64_t                    remote_swapchain;
   struct thunk_surface       *surface;
   struct thunk_device        *dev;
   struct nvk_thunk_metal_ctx *mtl;
   uint32_t                    width;
   uint32_t                    height;
   uint32_t                    row_pitch;
   uint32_t                    image_count;
   uint64_t                    present_sem;
   uint32_t                    present_sem_id;
   uint64_t                    images[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t                    staging_mems[NVK_VKD_WSI_MAX_IMAGES];
   void                       *staging_cpus[NVK_VKD_WSI_MAX_IMAGES];
   void                       *mtl_bufs[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t                    staging_size;
   bool                        packed_422;
   bool                        is_srgb;
   uint32_t                    next_idx;
};
#define THUNK_SWAPCHAIN_MAGIC 0x5448535743484E31ULL

/* Helpers expected by generated code */
static void thunk_send_cmd_ring(struct thunk_cmdbuf *cb, uint32_t op, const void *data, uint32_t len);
static void thunk_drain_cmd_ring(struct thunk_cmdbuf *cb);
static void thunk_send_ctrl_ring(struct thunk_device *dev, uint32_t op, const void *data, uint32_t len);
static void thunk_drain_ctrl_ring(struct thunk_device *dev);
static void thunk_drain_all_cmd_rings(struct thunk_device *dev);
static int  thunk_rpc_vk_call(struct thunk_conn *conn, uint32_t op, const void *req, uint32_t req_len,
                              uint8_t **out_resp, uint32_t *out_resp_len, int64_t *out_ret_val);
static void thunk_cache_buffer_create(struct thunk_device *dev, VkBuffer buf, const VkBufferCreateInfo *ci);
static void thunk_cache_buffer_destroy(struct thunk_device *dev, VkBuffer buf);
static void thunk_cache_as_create(struct thunk_device *dev, VkAccelerationStructureKHR as);
static void thunk_cache_as_destroy(struct thunk_device *dev, VkAccelerationStructureKHR as);

static void thunk_cache_dut_create(VkDescriptorUpdateTemplate dut, const VkDescriptorUpdateTemplateCreateInfo *ci);
static void thunk_cache_dut_destroy(VkDescriptorUpdateTemplate dut);
static void thunk_forget_memory_rec(struct thunk_device *dev, uint64_t mh);
static struct thunk_mem_rec *mem_find(struct thunk_device *dev, uint64_t h);

#include "gen_vk_thunk_client.inc"

/* ============================================================================
 * DescriptorUpdateTemplate byte-size cache & Features2 sanitizer
 * ============================================================================ */
struct thunk_dut_entry {
   uint64_t handle;
   size_t   data_size;
   struct thunk_dut_entry *next;
};
static pthread_mutex_t g_dut_lock = PTHREAD_MUTEX_INITIALIZER;
static struct thunk_dut_entry *g_dut_buckets[256];

static void thunk_cache_dut_create(VkDescriptorUpdateTemplate dut, const VkDescriptorUpdateTemplateCreateInfo *ci) {
   if (!dut || !ci) return;
   size_t max_end = 0;
   for (uint32_t i = 0; i < ci->descriptorUpdateEntryCount; i++) {
      const VkDescriptorUpdateTemplateEntry *e = &ci->pDescriptorUpdateEntries[i];
      size_t elem_sz = 0;
      switch (e->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         elem_sz = sizeof(VkDescriptorImageInfo);
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         elem_sz = sizeof(VkDescriptorBufferInfo);
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         elem_sz = sizeof(VkBufferView);
         break;
      case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
         elem_sz = sizeof(VkAccelerationStructureKHR);
         break;
      case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
         elem_sz = 1;
         break;
      default:
         elem_sz = sizeof(VkDescriptorImageInfo);
         break;
      }
      if (e->descriptorCount > 0) {
         size_t stride = e->stride ? e->stride : elem_sz;
         size_t end = e->offset + (size_t)(e->descriptorCount - 1) * stride + elem_sz;
         if (end > max_end) max_end = end;
      }
   }
   uint64_t h = (uint64_t)dut;
   uint32_t bk = (uint32_t)((h ^ (h >> 12)) & 255U);
   pthread_mutex_lock(&g_dut_lock);
   struct thunk_dut_entry *ent = g_dut_buckets[bk];
   while (ent && ent->handle != h) ent = ent->next;
   if (!ent) {
      ent = calloc(1, sizeof(*ent));
      if (ent) { ent->handle = h; ent->next = g_dut_buckets[bk]; g_dut_buckets[bk] = ent; }
   }
   if (ent) ent->data_size = max_end;
   pthread_mutex_unlock(&g_dut_lock);
}

static void thunk_cache_dut_destroy(VkDescriptorUpdateTemplate dut) {
   if (!dut) return;
   uint64_t h = (uint64_t)dut;
   uint32_t bk = (uint32_t)((h ^ (h >> 12)) & 255U);
   pthread_mutex_lock(&g_dut_lock);
   for (struct thunk_dut_entry **pp = &g_dut_buckets[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->handle == h) { struct thunk_dut_entry *d = *pp; *pp = d->next; free(d); break; }
   }
   pthread_mutex_unlock(&g_dut_lock);
}

static size_t thunk_lookup_dut_size(VkDescriptorUpdateTemplate dut) {
   if (!dut) return 0;
   uint64_t h = (uint64_t)dut;
   uint32_t bk = (uint32_t)((h ^ (h >> 12)) & 255U);
   size_t sz = 0;
   pthread_mutex_lock(&g_dut_lock);
   for (struct thunk_dut_entry *e = g_dut_buckets[bk]; e; e = e->next) {
      if (e->handle == h) { sz = e->data_size; break; }
   }
   pthread_mutex_unlock(&g_dut_lock);
   return sz;
}

static void thunk_sanitize_features2(VkPhysicalDeviceFeatures2 *f2) {
   for (VkBaseOutStructure *n = f2 ? (VkBaseOutStructure *)f2->pNext : NULL; n; n = n->pNext) {
      if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES) {
         ((VkPhysicalDeviceVulkan14Features *)n)->hostImageCopy = VK_FALSE;
      } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES) {
         ((VkPhysicalDeviceHostImageCopyFeatures *)n)->hostImageCopy = VK_FALSE;
      }
   }
}

/* ============================================================================
 * Client-side VRAM_SHADOW Mach EXC_BAD_ACCESS handler (chains to Wine SEH)
 * ============================================================================ */
#pragma pack(push, 4)
typedef struct {
   mach_msg_header_t Head;
   mach_msg_body_t msgh_body;
   mach_msg_port_descriptor_t thread;
   mach_msg_port_descriptor_t task;
   NDR_record_t NDR;
   exception_type_t exception;
   mach_msg_type_number_t codeCnt;
   int64_t code[2];
} th_exc_raise64_t;
typedef struct {
   mach_msg_header_t Head;
   mach_msg_body_t msgh_body;
   mach_msg_port_descriptor_t thread;
   mach_msg_port_descriptor_t task;
   NDR_record_t NDR;
   exception_type_t exception;
   mach_msg_type_number_t codeCnt;
   int32_t code[2];
} th_exc_raise32_t;
typedef struct {
   mach_msg_header_t Head;
   NDR_record_t NDR;
   kern_return_t RetCode;
} th_exc_reply_t;
#pragma pack(pop)

static pthread_rwlock_t     g_shd_lock = PTHREAD_RWLOCK_INITIALIZER;
static struct thunk_mem_rec *g_shd_head = NULL;
static pthread_once_t       g_shd_once = PTHREAD_ONCE_INIT;
static bool                 g_shd_ready = false;
static mach_port_t          g_shd_port = MACH_PORT_NULL;
static mach_port_t          g_shd_prev_port = MACH_PORT_NULL;
static exception_behavior_t g_shd_prev_beh = 0;

struct thunk_bar1_range {
   uintptr_t base;
   uintptr_t end;
};
static struct thunk_bar1_range *g_bar1_ranges = NULL;
static size_t g_bar1_range_cnt = 0;
static size_t g_bar1_range_cap = 0;
static bool g_bar1_emu_logged_first = false;

static void th_bar1_register_range(uintptr_t base, size_t len) {
   if (!base || len == 0) return;
   pthread_rwlock_wrlock(&g_shd_lock);
   if (g_bar1_range_cnt == g_bar1_range_cap) {
      size_t ncap = g_bar1_range_cap ? g_bar1_range_cap * 2 : 64;
      struct thunk_bar1_range *np = (struct thunk_bar1_range *)realloc(g_bar1_ranges, ncap * sizeof(*np));
      if (np) { g_bar1_ranges = np; g_bar1_range_cap = ncap; }
   }
   if (g_bar1_range_cnt < g_bar1_range_cap) {
      g_bar1_ranges[g_bar1_range_cnt].base = base;
      g_bar1_ranges[g_bar1_range_cnt].end  = base + len;
      g_bar1_range_cnt++;
   }
   pthread_rwlock_unlock(&g_shd_lock);
}

static void th_bar1_unregister_range(uintptr_t base, size_t len) {
   if (!base || len == 0) return;
   uintptr_t end = base + len;
   pthread_rwlock_wrlock(&g_shd_lock);
   for (size_t i = 0; i < g_bar1_range_cnt; i++) {
      if (g_bar1_ranges[i].base == base && g_bar1_ranges[i].end == end) {
         g_bar1_ranges[i] = g_bar1_ranges[--g_bar1_range_cnt];
         break;
      }
   }
   pthread_rwlock_unlock(&g_shd_lock);
}

static bool th_bar1_find_range(uintptr_t addr, uintptr_t *out_base, uintptr_t *out_end) {
   bool found = false;
   pthread_rwlock_rdlock(&g_shd_lock);
   for (size_t i = 0; i < g_bar1_range_cnt; i++) {
      if (addr >= g_bar1_ranges[i].base && addr < g_bar1_ranges[i].end) {
         *out_base = g_bar1_ranges[i].base;
         *out_end  = g_bar1_ranges[i].end;
         found = true;
         break;
      }
   }
   pthread_rwlock_unlock(&g_shd_lock);
   return found;
}

static kern_return_t th_shd_forward(const th_exc_raise64_t *orig) {
   if (g_shd_prev_port == MACH_PORT_NULL)
      return KERN_FAILURE;
   mach_port_t reply = MACH_PORT_NULL;
   if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &reply) != KERN_SUCCESS)
      return KERN_FAILURE;
   kern_return_t kr = KERN_FAILURE;
   if (g_shd_prev_beh == (exception_behavior_t)(EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES)) {
      union { th_exc_raise64_t fwd; th_exc_reply_t rep; uint8_t raw[256]; } io;
      memset(&io, 0, sizeof(io));
      io.fwd.Head.msgh_bits = MACH_MSGH_BITS_COMPLEX |
                              MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND_ONCE);
      io.fwd.Head.msgh_size = sizeof(io.fwd);
      io.fwd.Head.msgh_remote_port = g_shd_prev_port;
      io.fwd.Head.msgh_local_port = reply;
      io.fwd.Head.msgh_id = 2405;
      io.fwd.msgh_body.msgh_descriptor_count = 2;
      io.fwd.thread.name = orig->thread.name;
      io.fwd.thread.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.thread.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.task.name = orig->task.name;
      io.fwd.task.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.task.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.NDR = NDR_record;
      io.fwd.exception = orig->exception;
      io.fwd.codeCnt = orig->codeCnt > 2 ? 2 : orig->codeCnt;
      io.fwd.code[0] = orig->code[0];
      io.fwd.code[1] = orig->code[1];
      if (mach_msg(&io.fwd.Head, MACH_SEND_MSG | MACH_RCV_MSG,
                   sizeof(io.fwd), sizeof(io), reply,
                   MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) == KERN_SUCCESS)
         kr = io.rep.RetCode;
   } else if (g_shd_prev_beh == EXCEPTION_DEFAULT) {
      union { th_exc_raise32_t fwd; th_exc_reply_t rep; uint8_t raw[256]; } io;
      memset(&io, 0, sizeof(io));
      io.fwd.Head.msgh_bits = MACH_MSGH_BITS_COMPLEX |
                              MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND_ONCE);
      io.fwd.Head.msgh_size = sizeof(io.fwd);
      io.fwd.Head.msgh_remote_port = g_shd_prev_port;
      io.fwd.Head.msgh_local_port = reply;
      io.fwd.Head.msgh_id = 2401;
      io.fwd.msgh_body.msgh_descriptor_count = 2;
      io.fwd.thread.name = orig->thread.name;
      io.fwd.thread.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.thread.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.task.name = orig->task.name;
      io.fwd.task.disposition = MACH_MSG_TYPE_COPY_SEND;
      io.fwd.task.type = MACH_MSG_PORT_DESCRIPTOR;
      io.fwd.NDR = NDR_record;
      io.fwd.exception = orig->exception;
      io.fwd.codeCnt = orig->codeCnt > 2 ? 2 : orig->codeCnt;
      io.fwd.code[0] = (int32_t)orig->code[0];
      io.fwd.code[1] = (int32_t)orig->code[1];
      if (mach_msg(&io.fwd.Head, MACH_SEND_MSG | MACH_RCV_MSG,
                   sizeof(io.fwd), sizeof(io), reply,
                   MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) == KERN_SUCCESS)
         kr = io.rep.RetCode;
   }
   mach_port_mod_refs(mach_task_self(), reply, MACH_PORT_RIGHT_RECEIVE, -1);
   return kr;
}

static inline struct nvk_thunk_shadow_ext_meta *th_shd_get_ext(struct thunk_mem_rec *m) {
   if (m->promo_ext_meta)
      return m->promo_ext_meta;
   if (m->shadow_base && m->info.shadow_ext_meta_off > 0)
      return (struct nvk_thunk_shadow_ext_meta *)(m->shadow_base + m->info.shadow_ext_meta_off);
   return NULL;
}

static bool th_shd_handle_write_fault(uint64_t addr) {
   bool handled = false;
   pthread_rwlock_rdlock(&g_shd_lock);
   for (struct thunk_mem_rec *m = g_shd_head; m; m = m->shadow_next) {
      uintptr_t base = (uintptr_t)m->active_map;
      if (!base || m->active_map_size == 0) continue;
      if (addr >= base && addr < base + m->active_map_size) {
         uint64_t off = addr - base;
         uint32_t chunk = (uint32_t)(off >> 16);
         uint64_t cstart = (uint64_t)chunk << 16;
         uint64_t cend = cstart + (1ULL << 16);
         if (cend > m->active_map_size) cend = m->active_map_size;
         if (mprotect((void *)(base + cstart), (size_t)(cend - cstart),
                      PROT_READ | PROT_WRITE) == 0) {
            struct nvk_thunk_shadow_ext_meta *ext = th_shd_get_ext(m);
            if (ext && ext->magic == NVK_THUNK_SHADOW_META_MAGIC && chunk < ext->num_chunks) {
               __atomic_fetch_or(&ext->dirty_bits[chunk >> 6],
                                 1ULL << (chunk & 63u), __ATOMIC_RELEASE);
               __atomic_store_n(&ext->has_dirty, 1U, __ATOMIC_RELEASE);
            }
            handled = true;
         }
         break;
      }
   }
   pthread_rwlock_unlock(&g_shd_lock);
   return handled;
}

static void *th_shd_exc_thread(void *arg) {
   (void)arg;
   for (;;) {
      union { th_exc_raise64_t msg; uint8_t raw[256]; } in;
      if (mach_msg(&in.msg.Head, MACH_RCV_MSG, 0, sizeof(in), g_shd_port,
                   MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) != KERN_SUCCESS)
         continue;
      kern_return_t rc = KERN_FAILURE;
      if (in.msg.exception == EXC_BAD_ACCESS && in.msg.codeCnt >= 2) {
         uint64_t faddr = (uint64_t)in.msg.code[1];
         if (th_shd_handle_write_fault(faddr)) {
            rc = KERN_SUCCESS;
         } else {
            uintptr_t b_base = 0, b_end = 0;
            if (th_bar1_find_range((uintptr_t)faddr, &b_base, &b_end) &&
                bar1_emu_handle_fault(in.msg.thread.name, (uintptr_t)faddr, b_base, b_end)) {
               if (!__atomic_exchange_n(&g_bar1_emu_logged_first, true, __ATOMIC_RELAXED)) {
                  fprintf(stderr, "[bar1-emu] Emulated unaligned BAR1 access at 0x%llx (range 0x%llx..0x%llx, code=0x%llx)\n",
                          (unsigned long long)faddr, (unsigned long long)b_base,
                          (unsigned long long)b_end, (unsigned long long)in.msg.code[0]);
               }
               bar1_emu_maybe_log_periodic("thunk");
               rc = KERN_SUCCESS;
            }
         }
      }
      if (rc != KERN_SUCCESS)
         rc = th_shd_forward(&in.msg);

      th_exc_reply_t rep;
      memset(&rep, 0, sizeof(rep));
      rep.Head.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_MOVE_SEND_ONCE, 0);
      rep.Head.msgh_size = sizeof(rep);
      rep.Head.msgh_remote_port = in.msg.Head.msgh_remote_port;
      rep.Head.msgh_id = in.msg.Head.msgh_id + 100;
      rep.NDR = in.msg.NDR;
      rep.RetCode = rc;
      mach_msg(&rep.Head, MACH_SEND_MSG, sizeof(rep), 0, MACH_PORT_NULL,
               MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
      if (in.msg.thread.name != MACH_PORT_NULL)
         mach_port_deallocate(mach_task_self(), in.msg.thread.name);
      if (in.msg.task.name != MACH_PORT_NULL)
         mach_port_deallocate(mach_task_self(), in.msg.task.name);
   }
   return NULL;
}

static void th_shd_init_once(void) {
   kern_return_t kr = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &g_shd_port);
   if (kr != KERN_SUCCESS) return;
   kr = mach_port_insert_right(mach_task_self(), g_shd_port, g_shd_port, MACH_MSG_TYPE_MAKE_SEND);
   if (kr != KERN_SUCCESS) return;
   pthread_t th;
   pthread_attr_t attr;
   pthread_attr_init(&attr);
   pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
   if (pthread_create(&th, &attr, th_shd_exc_thread, NULL) != 0) {
      pthread_attr_destroy(&attr);
      return;
   }
   pthread_attr_destroy(&attr);

   exception_mask_t old_masks[EXC_TYPES_COUNT];
   mach_msg_type_number_t old_cnt = EXC_TYPES_COUNT;
   mach_port_t old_ports[EXC_TYPES_COUNT];
   exception_behavior_t old_behs[EXC_TYPES_COUNT];
   thread_state_flavor_t old_flvs[EXC_TYPES_COUNT];
   kr = task_swap_exception_ports(mach_task_self(), EXC_MASK_BAD_ACCESS, g_shd_port,
                                  EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES, THREAD_STATE_NONE,
                                  old_masks, &old_cnt, old_ports, old_behs, old_flvs);
   if (kr != KERN_SUCCESS) return;
   for (mach_msg_type_number_t i = 0; i < old_cnt; i++) {
      if ((old_masks[i] & EXC_MASK_BAD_ACCESS) && old_ports[i] != MACH_PORT_NULL &&
          g_shd_prev_port == MACH_PORT_NULL) {
         g_shd_prev_port = old_ports[i];
         g_shd_prev_beh = old_behs[i];
      } else if (old_ports[i] != MACH_PORT_NULL) {
         mach_port_deallocate(mach_task_self(), old_ports[i]);
      }
   }
   g_shd_ready = true;
}

static void thunk_sync_promotions(struct thunk_device *dev) {
   if (!dev->ring_slab || dev->ring_slab_size < NVK_VKD_RING_TOTAL_SHM_SIZE)
      return;
   struct nvk_vkd_promo_table *tbl =
      (struct nvk_vkd_promo_table *)(dev->ring_slab + NVK_VKD_RING_SLAB_SIZE);
   if (__atomic_load_n(&tbl->magic, __ATOMIC_ACQUIRE) != NVK_VKD_PROMO_MAGIC)
      return;
   uint32_t ep = __atomic_load_n(&tbl->epoch, __ATOMIC_ACQUIRE);
   if (ep == dev->promo_epoch_seen)
      return;

   pthread_mutex_lock(&dev->mem_lock);
   dev->promo_epoch_seen = ep;
   pthread_rwlock_wrlock(&g_shd_lock);
   for (uint32_t i = 0; i < NVK_VKD_PROMO_MAX_SLOTS; i++) {
      struct nvk_vkd_promo_slot *s = &tbl->slots[i];
      uint32_t st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
      if (st == 1U && s->mem_handle != 0ULL) {
         struct thunk_mem_rec *m = mem_find(dev, s->mem_handle);
         if (m && m->info.kind == NVK_THUNK_MEM_GART && m->active_map &&
             !m->promo_ext_meta) {
            pthread_once(&g_shd_once, th_shd_init_once);
            if (g_shd_ready) {
               uint32_t nw = s->ext.dirty_words;
               if (nw > 64U) nw = 64U;
               for (uint32_t w = 0; w < nw; w++) {
                  uint64_t mask = ~0ULL;
                  if (w == nw - 1U && (s->ext.num_chunks & 63U) != 0U)
                     mask = (1ULL << (s->ext.num_chunks & 63U)) - 1ULL;
                  __atomic_fetch_or(&s->ext.dirty_bits[w], mask, __ATOMIC_RELEASE);
               }
               __atomic_store_n(&s->ext.has_dirty, 1U, __ATOMIC_RELEASE);
               m->promo_ext_meta = &s->ext;
               m->promo_slot_idx = i;
               if (!m->in_shd_list) {
                  m->shadow_next = g_shd_head;
                  g_shd_head = m;
                  m->in_shd_list = true;
               }
               mprotect(m->active_map, (size_t)m->active_map_size, PROT_READ);
            }
         }
      } else {
         for (struct thunk_mem_rec **pp = &g_shd_head; *pp; ) {
            struct thunk_mem_rec *m = *pp;
            if (m->promo_ext_meta == &s->ext) {
               if (m->active_map)
                  mprotect(m->active_map, (size_t)m->active_map_size, PROT_READ | PROT_WRITE);
               m->promo_ext_meta = NULL;
               m->promo_slot_idx = UINT32_MAX;
               m->in_shd_list = false;
               *pp = m->shadow_next;
               m->shadow_next = NULL;
            } else {
               pp = &(*pp)->shadow_next;
            }
         }
      }
   }
   pthread_rwlock_unlock(&g_shd_lock);
   pthread_mutex_unlock(&dev->mem_lock);
}

static void th_shd_rearm_all(void) {
   pthread_rwlock_rdlock(&g_shd_lock);
   for (struct thunk_mem_rec *m = g_shd_head; m; m = m->shadow_next) {
      if (!m->active_map)
         continue;
      struct nvk_thunk_shadow_ext_meta *ext = th_shd_get_ext(m);
      if (!ext || ext->magic != NVK_THUNK_SHADOW_META_MAGIC) continue;
      if (__atomic_load_n(&ext->has_dirty, __ATOMIC_ACQUIRE) == 0) continue;
      /* Re-arm entire active client alias so subsequent CPU writes fault again */
      mprotect(m->active_map, (size_t)m->active_map_size, PROT_READ);
   }
   pthread_rwlock_unlock(&g_shd_lock);
}

/* ============================================================================
 * Connection & RPC helpers
 * ============================================================================ */
static uint32_t th_is_translated(void) {
   int v = 0;
   size_t len = sizeof(v);
   if (sysctlbyname("sysctl.proc_translated", &v, &len, NULL, 0) == 0)
      return v ? 1U : 0U;
   return 0U;
}

static struct thunk_conn *thunk_connect(void) {
   const char *path = getenv("NVK_VKD_SOCK");
   if (!path || !path[0]) path = NVK_VKD_DEFAULT_SOCK;
   int s = socket(AF_UNIX, SOCK_STREAM, 0);
   if (s < 0) return NULL;
   fcntl(s, F_SETFD, FD_CLOEXEC);
   nvk_vkd_tune_sock(s);
   struct sockaddr_un addr;
   memset(&addr, 0, sizeof(addr));
   addr.sun_family = AF_UNIX;
   if (strlcpy(addr.sun_path, path, sizeof(addr.sun_path)) >= sizeof(addr.sun_path) ||
       connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
      close(s);
      return NULL;
   }
   struct thunk_conn *c = calloc(1, sizeof(*c));
   if (!c) { close(s); return NULL; }
   c->sock = s;
   for (int i = 0; i < THUNK_AUX_SOCKS; i++) c->aux_socks[i] = -1;
   pthread_mutex_init(&c->rpc_lock, NULL);

   struct nvk_vkd_hello_req hreq = {
      .version = NVK_VKD_PROTO_VER,
#if defined(__aarch64__)
      .client_is_arm64 = 1U,
#else
      .client_is_arm64 = 0U,
#endif
      .client_translated = th_is_translated(),
   };
   struct nvk_vkd_hdr sh = { NVK_VKD_MAGIC, NVK_VKD_OP_HELLO, sizeof(hreq), 0 };
   struct nvk_vkd_hdr rh;
   struct nvk_vkd_hello_resp hresp;
   pthread_mutex_lock(&c->rpc_lock);
   bool ok = nvk_vkd_send_msg(c->sock, &sh, &hreq, -1) == 0 &&
             nvk_vkd_recv_hdr(c->sock, &rh, NULL) == 0 &&
             rh.op == NVK_VKD_OP_HELLO && rh.status == 0 &&
             rh.payload_len == sizeof(hresp) &&
             nvk_vkd_recv_exact(c->sock, &hresp, sizeof(hresp), NULL) == 0;
   pthread_mutex_unlock(&c->rpc_lock);
   if (!ok || hresp.version != NVK_VKD_PROTO_VER) {
      pthread_mutex_destroy(&c->rpc_lock);
      close(c->sock);
      free(c);
      return NULL;
   }
   c->session_id = hresp.session_id;
   c->has_host_bridge = hresp.has_host_bridge;
   c->server_is_arm64 = hresp.server_is_arm64;
   c->server_translated = hresp.server_translated;

   if (c->session_id != 0) {
      for (int i = 0; i < THUNK_AUX_SOCKS; i++) {
         int as = socket(AF_UNIX, SOCK_STREAM, 0);
         if (as < 0) break;
         fcntl(as, F_SETFD, FD_CLOEXEC);
         nvk_vkd_tune_sock(as);
         if (connect(as, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
            close(as);
            break;
         }
         struct nvk_vkd_join_req jreq = { .session_id = c->session_id };
         struct nvk_vkd_hdr jsh = { NVK_VKD_MAGIC, NVK_VKD_OP_JOIN_SESSION, sizeof(jreq), 0 };
         struct nvk_vkd_hdr jrh;
         bool jok = nvk_vkd_send_msg(as, &jsh, &jreq, -1) == 0 &&
                    nvk_vkd_recv_hdr(as, &jrh, NULL) == 0 &&
                    jrh.op == NVK_VKD_OP_JOIN_SESSION && jrh.status == 0;
         if (!jok) {
            close(as);
            break;
         }
         int idx = c->aux_count++;
         c->aux_socks[idx] = as;
         pthread_mutex_init(&c->aux_locks[idx], NULL);
      }
   }
   return c;
}

static void thunk_disconnect(struct thunk_conn *c) {
   if (!c) return;
   for (int i = 0; i < c->aux_count; i++) {
      if (c->aux_socks[i] >= 0) close(c->aux_socks[i]);
      pthread_mutex_destroy(&c->aux_locks[i]);
   }
   pthread_mutex_destroy(&c->rpc_lock);
   if (c->sock >= 0) close(c->sock);
   free(c);
}

static int thunk_rpc_raw(struct thunk_conn *c, uint32_t op,
                         const void *req, uint32_t req_len,
                         void **out_resp, uint32_t *out_resp_len,
                         int *out_fd) {
   if (out_resp) *out_resp = NULL;
   if (out_resp_len) *out_resp_len = 0;
   if (out_fd) *out_fd = -1;
   if (!c) return -ENOTCONN;
   pthread_mutex_lock(&c->rpc_lock);
   struct nvk_vkd_hdr sh = { NVK_VKD_MAGIC, op, req_len, 0 };
   struct nvk_vkd_hdr rh;
   int rfd = -1;
   int rc = nvk_vkd_send_msg(c->sock, &sh, req, -1);
   if (rc == 0) rc = nvk_vkd_recv_hdr(c->sock, &rh, &rfd);
   if (rc != 0 || rh.op != op) {
      if (rfd >= 0) close(rfd);
      pthread_mutex_unlock(&c->rpc_lock);
      return rc ? rc : -EPROTO;
   }
   void *buf = NULL;
   if (rh.payload_len > 0) {
      buf = malloc(rh.payload_len);
      if (!buf || nvk_vkd_recv_exact(c->sock, buf, rh.payload_len, NULL) != 0) {
         free(buf);
         if (rfd >= 0) close(rfd);
         pthread_mutex_unlock(&c->rpc_lock);
         return -EIO;
      }
   }
   pthread_mutex_unlock(&c->rpc_lock);
   if (rh.status != 0) {
      free(buf);
      if (rfd >= 0) close(rfd);
      return rh.status;
   }
   if (out_resp) *out_resp = buf; else free(buf);
   if (out_resp_len) *out_resp_len = rh.payload_len;
   if (out_fd) *out_fd = rfd; else if (rfd >= 0) close(rfd);
   return 0;
}

static bool thunk_op_uses_aux_pool(uint32_t op) {
   switch (op) {
   case VK_THUNK_FN_vkCreateGraphicsPipelines:
   case VK_THUNK_FN_vkCreateComputePipelines:
   case VK_THUNK_FN_vkCreateRayTracingPipelinesKHR:
   case VK_THUNK_FN_vkCreateRayTracingPipelinesNV:
   case VK_THUNK_FN_vkCreateShaderModule:
   case VK_THUNK_FN_vkDestroyShaderModule:
   case VK_THUNK_FN_vkGetPipelineCacheData:
   case VK_THUNK_FN_vkMergePipelineCaches:
      return true;
   default:
      return false;
   }
}

static int thunk_rpc_vk_call(struct thunk_conn *c, uint32_t op,
                             const void *req, uint32_t req_len,
                             uint8_t **out_resp, uint32_t *out_resp_len,
                             int64_t *out_ret_val) {
   if (out_resp) *out_resp = NULL;
   if (out_resp_len) *out_resp_len = 0;
   if (out_ret_val) *out_ret_val = 0;
   if (!c) return -ENOTCONN;
   int fd = c->sock;
   pthread_mutex_t *lk = &c->rpc_lock;
   if (c->aux_count > 0 && thunk_op_uses_aux_pool(op)) {
      int n = c->aux_count;
      int start = (int)(__atomic_fetch_add(&c->aux_rr, 1U, __ATOMIC_RELAXED) % (uint32_t)n);
      int chosen = -1;
      for (int i = 0; i < n; i++) {
         int idx = (start + i) % n;
         if (pthread_mutex_trylock(&c->aux_locks[idx]) == 0) {
            chosen = idx;
            break;
         }
      }
      if (chosen < 0) {
         chosen = start;
         pthread_mutex_lock(&c->aux_locks[chosen]);
      }
      fd = c->aux_socks[chosen];
      lk = &c->aux_locks[chosen];
   } else {
      pthread_mutex_lock(lk);
   }
   struct nvk_vk_call_hdr ch = { .opcode = op, .payload_len = req_len };
   struct nvk_vkd_hdr sh = { NVK_VKD_MAGIC, NVK_VKD_OP_VK_CALL, (uint32_t)(sizeof(ch) + req_len), 0 };
   struct iovec iov[3] = {
      { &sh, sizeof(sh) },
      { &ch, sizeof(ch) },
      { (void *)req, req_len },
   };
   int iovcnt = req_len > 0 ? 3 : 2;
   size_t total = sizeof(sh) + sizeof(ch) + req_len;
   size_t done = 0;
   while (done < total) {
      struct iovec rem[3];
      int rcnt = 0;
      size_t skip = done;
      for (int i = 0; i < iovcnt; i++) {
         if (skip >= iov[i].iov_len) { skip -= iov[i].iov_len; continue; }
         rem[rcnt].iov_base = (uint8_t *)iov[i].iov_base + skip;
         rem[rcnt].iov_len = iov[i].iov_len - skip;
         skip = 0;
         rcnt++;
      }
      ssize_t n = writev(fd, rem, rcnt);
      if (n < 0) {
         if (errno == EINTR) continue;
         pthread_mutex_unlock(lk);
         return -errno;
      }
      if (n == 0) {
         pthread_mutex_unlock(lk);
         return -EPIPE;
      }
      done += (size_t)n;
   }

   struct nvk_vkd_hdr rh;
   int rc = nvk_vkd_recv_hdr(fd, &rh, NULL);
   if (rc != 0 || rh.op != NVK_VKD_OP_VK_CALL || rh.payload_len < sizeof(struct nvk_vk_resp_hdr)) {
      pthread_mutex_unlock(lk);
      return rc ? rc : -EPROTO;
   }
   struct nvk_vk_resp_hdr vrh;
   if (nvk_vkd_recv_exact(fd, &vrh, sizeof(vrh), NULL) != 0) {
      pthread_mutex_unlock(lk);
      return -EIO;
   }
   uint32_t body_len = rh.payload_len - (uint32_t)sizeof(vrh);
   uint8_t *body = NULL;
   if (body_len > 0) {
      body = malloc(body_len);
      if (!body || nvk_vkd_recv_exact(fd, body, body_len, NULL) != 0) {
         free(body);
         pthread_mutex_unlock(lk);
         return -EIO;
      }
   }
   pthread_mutex_unlock(lk);
   if (out_ret_val) *out_ret_val = vrh.ret_val;
   if (out_resp) *out_resp = body; else free(body);
   if (out_resp_len) *out_resp_len = body_len;
   return rh.status;
}

/* ============================================================================
 * Ring producers & drains
 * ============================================================================ */
static void thunk_send_ring_slot(struct thunk_device *dev, uint32_t slot,
                                 uint32_t op, const void *data, uint32_t len) {
   if (!dev->ring_slab || slot >= NVK_VKD_TOTAL_RING_SLOTS) {
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
      return;
   }
   struct thunk_device_ring_slot *sl = &dev->rings[slot];
   pthread_mutex_lock(&sl->lock);
   if (!nvk_vkd_ring_write(sl->view, op, data, len)) {
      /* Oversized record (>2 MB, e.g. huge vkCmdUpdateBuffer): drain & send RPC */
      nvk_vkd_ring_wait_empty(sl->view);
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
   }
   pthread_mutex_unlock(&sl->lock);
}

static bool thunk_cmd_tape_enabled(void) {
   static int s_en = -1;
   if (s_en < 0) {
      const char *e = getenv("NVK_THUNK_NO_CMD_TAPE");
      s_en = (e && e[0] == '1' && e[1] == '\0') ? 0 : 1;
   }
   return s_en != 0;
}

static void thunk_flush_cmd_tape(struct thunk_cmdbuf *cb) {
   if (!cb || cb->tape_len == 0U)
      return;
   struct thunk_device *dev = cb->dev;
   if (!dev->ring_slab || cb->ring_slot >= NVK_VKD_TOTAL_RING_SLOTS) {
      cb->tape_len = 0U;
      cb->tape_last_rec_off = 0U;
      return;
   }
   struct thunk_device_ring_slot *sl = &dev->rings[cb->ring_slot];
   pthread_mutex_lock(&sl->lock);
   if (!nvk_vkd_ring_write_batch(sl->view, cb->tape_buf, cb->tape_len,
                                 cb->tape_last_rec_off)) {
      /* Fallback: replay individual records safely via RPC/ring */
      uint32_t off = 0U;
      while (off + sizeof(struct nvk_vkd_ring_rec) <= cb->tape_len) {
         const struct nvk_vkd_ring_rec *rec =
            (const struct nvk_vkd_ring_rec *)(cb->tape_buf + off);
         if (rec->rec_size < sizeof(*rec) || off + rec->rec_size > cb->tape_len)
            break;
         if (!nvk_vkd_ring_write(sl->view, rec->opcode, rec + 1, rec->payload_len)) {
            nvk_vkd_ring_wait_empty(sl->view);
            uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
            thunk_rpc_vk_call(dev->conn, rec->opcode, rec + 1, rec->payload_len, &rp, &rl, &rv);
            free(rp);
         }
         off += rec->rec_size;
      }
   }
   pthread_mutex_unlock(&sl->lock);
   cb->tape_len = 0U;
   cb->tape_last_rec_off = 0U;
}

static void thunk_send_cmd_ring(struct thunk_cmdbuf *cb, uint32_t op, const void *data, uint32_t len) {
   if (thunk_cmd_tape_enabled() && cb->dev->ring_slab &&
       cb->ring_slot < NVK_VKD_TOTAL_RING_SLOTS) {
      uint32_t rec_size = (uint32_t)((sizeof(struct nvk_vkd_ring_rec) + len + 7U) & ~7U);
      if (rec_size > 262144U) {
         thunk_flush_cmd_tape(cb);
         thunk_send_ring_slot(cb->dev, cb->ring_slot, op, data, len);
         return;
      }
      if (cb->tape_len + rec_size > 262144U)
         thunk_flush_cmd_tape(cb);
      if (cb->tape_len + rec_size > cb->tape_cap) {
         uint32_t ncap = cb->tape_cap ? cb->tape_cap * 2U : 65536U;
         while (ncap < cb->tape_len + rec_size && ncap < 524288U)
            ncap *= 2U;
         if (ncap < cb->tape_len + rec_size)
            ncap = cb->tape_len + rec_size;
         uint8_t *nb = realloc(cb->tape_buf, ncap);
         if (nb) {
            cb->tape_buf = nb;
            cb->tape_cap = ncap;
         } else {
            thunk_flush_cmd_tape(cb);
            thunk_send_ring_slot(cb->dev, cb->ring_slot, op, data, len);
            return;
         }
      }
      struct nvk_vkd_ring_rec *rec =
         (struct nvk_vkd_ring_rec *)(cb->tape_buf + cb->tape_len);
      rec->opcode = op;
      rec->payload_len = len;
      rec->rec_size = rec_size;
      rec->_pad = 0U;
      if (len > 0 && data != NULL)
         memcpy(rec + 1, data, len);
      uint32_t pad = rec_size - (uint32_t)sizeof(*rec) - len;
      if (pad > 0)
         memset((uint8_t *)(rec + 1) + len, 0, pad);
      cb->tape_last_rec_off = cb->tape_len;
      cb->tape_len += rec_size;
      return;
   }
   thunk_send_ring_slot(cb->dev, cb->ring_slot, op, data, len);
}

static void thunk_drain_cmd_ring(struct thunk_cmdbuf *cb) {
   thunk_flush_cmd_tape(cb);
   struct thunk_device *dev = cb->dev;
   if (!dev->ring_slab || cb->ring_slot >= NVK_VKD_TOTAL_RING_SLOTS) return;
   struct thunk_device_ring_slot *sl = &dev->rings[cb->ring_slot];
   pthread_mutex_lock(&sl->lock);
   nvk_vkd_ring_wait_empty(sl->view);
   pthread_mutex_unlock(&sl->lock);
}

static void thunk_send_ctrl_ring(struct thunk_device *dev, uint32_t op, const void *data, uint32_t len) {
   if (!dev->ring_slab) {
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
      return;
   }
   struct thunk_device_ring_slot *sl = &dev->rings[NVK_VKD_CTRL_RING_SLOT];
   pthread_mutex_lock(&sl->lock);
   if (!nvk_vkd_ring_write(sl->view, op, data, len)) {
      nvk_vkd_ring_wait_empty(sl->view);
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
   }
   pthread_mutex_unlock(&sl->lock);
}

static void thunk_drain_ring_slot(struct thunk_device *dev, uint32_t slot) {
   if (!dev->ring_slab || slot >= NVK_VKD_TOTAL_RING_SLOTS) return;
   struct thunk_device_ring_slot *sl = &dev->rings[slot];
   pthread_mutex_lock(&sl->lock);
   nvk_vkd_ring_wait_empty(sl->view);
   pthread_mutex_unlock(&sl->lock);
}

static void thunk_drain_ctrl_ring(struct thunk_device *dev) {
   thunk_drain_ring_slot(dev, NVK_VKD_CTRL_RING_SLOT);
}

static void thunk_drain_all_cmd_rings(struct thunk_device *dev) {
   if (!dev->ring_slab) return;
   for (uint32_t i = 0; i < NVK_VKD_CMD_RING_SLOTS; i++) {
      if (__atomic_load_n(&dev->rings[i].pool_refs, __ATOMIC_ACQUIRE) > 0)
         thunk_drain_ring_slot(dev, i);
   }
}

/* ============================================================================
 * Fast-path hash caches (BDA, ImageView, Sampler, Semaphore, CmdPool, Memory)
 * ============================================================================ */
static inline uint32_t u64_hash(uint64_t k) {
   k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
   k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
   k ^= k >> 33; return (uint32_t)k;
}

static struct thunk_u64_entry *u64_find_or_ins(struct thunk_u64_entry *tab, uint64_t key, bool insert) {
   uint32_t idx = u64_hash(key) & (THUNK_HASH_CAP - 1U);
   for (uint32_t i = 0; i < THUNK_HASH_CAP; i++) {
      uint32_t p = (idx + i) & (THUNK_HASH_CAP - 1U);
      if (tab[p].used && tab[p].key == key) return &tab[p];
      if (!tab[p].used) {
         if (!insert) return NULL;
         tab[p].used = 1;
         tab[p].key = key;
         tab[p].val = 0;
         return &tab[p];
      }
   }
   return NULL;
}

static void thunk_cache_buffer_create(struct thunk_device *dev, VkBuffer buf, const VkBufferCreateInfo *ci) {
   if (!ci || !(ci->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) return;
   (void)dev; (void)buf;
}
static void thunk_cache_buffer_destroy(struct thunk_device *dev, VkBuffer buf) {
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_u64_entry *e = u64_find_or_ins(dev->bda_buf_cache, (uint64_t)(uintptr_t)buf, false);
   if (e) { e->used = 0; e->val = 0; }
   pthread_mutex_unlock(&dev->cache_lock);
}
static void thunk_cache_as_create(struct thunk_device *dev, VkAccelerationStructureKHR as) {
   (void)dev; (void)as;
}
static void thunk_cache_as_destroy(struct thunk_device *dev, VkAccelerationStructureKHR as) {
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_u64_entry *e = u64_find_or_ins(dev->bda_as_cache, (uint64_t)(uintptr_t)as, false);
   if (e) { e->used = 0; e->val = 0; }
   pthread_mutex_unlock(&dev->cache_lock);
}

static struct thunk_mem_rec *mem_find(struct thunk_device *dev, uint64_t h) {
   uint32_t b = u64_hash(h) & 1023U;
   for (struct thunk_mem_rec *m = dev->mem_buckets[b]; m; m = m->hash_next)
      if (m->handle == h) return m;
   return NULL;
}

static struct thunk_mem_rec *mem_insert(struct thunk_device *dev, uint64_t h, uint64_t sz) {
   struct thunk_mem_rec *m = calloc(1, sizeof(*m));
   if (!m) return NULL;
   m->handle = h;
   m->alloc_size = sz;
   m->shadow_fd = -1;
   uint32_t b = u64_hash(h) & 1023U;
   m->hash_next = dev->mem_buckets[b];
   dev->mem_buckets[b] = m;
   return m;
}

static struct thunk_iview_rec *iview_find(struct thunk_device *dev, uint64_t h) {
   uint32_t b = u64_hash(h) & 1023U;
   for (struct thunk_iview_rec *r = dev->iview_buckets[b]; r; r = r->next)
      if (r->handle == h) return r;
   return NULL;
}

static struct thunk_sampler_rec *sampler_find(struct thunk_device *dev, uint64_t h) {
   uint32_t b = u64_hash(h) & 255U;
   for (struct thunk_sampler_rec *r = dev->sampler_buckets[b]; r; r = r->next)
      if (r->handle == h) return r;
   return NULL;
}

static struct thunk_sem_rec *sem_find(struct thunk_device *dev, uint64_t h) {
   uint32_t b = u64_hash(h) & 511U;
   for (struct thunk_sem_rec *r = dev->sem_buckets[b]; r; r = r->next)
      if (r->handle == h) return r;
   return NULL;
}

/* ============================================================================
 * Handwritten Vulkan Entrypoints
 * ============================================================================ */
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEnumerateInstanceVersion(uint32_t *pApiVersion) {
   if (!pApiVersion) return VK_ERROR_INITIALIZATION_FAILED;
   *pApiVersion = VK_API_VERSION_1_4;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEnumerateInstanceLayerProperties(
   uint32_t *pPropertyCount, VkLayerProperties *pProperties) {
   (void)pProperties;
   if (pPropertyCount) *pPropertyCount = 0;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEnumerateInstanceExtensionProperties(
   const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties) {
   (void)pLayerName;
   static const VkExtensionProperties k_exts[] = {
      { VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_SURFACE_SPEC_VERSION },
      { VK_EXT_METAL_SURFACE_EXTENSION_NAME, VK_EXT_METAL_SURFACE_SPEC_VERSION },
      { VK_KHR_DISPLAY_EXTENSION_NAME, VK_KHR_DISPLAY_SPEC_VERSION },
      { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_SPEC_VERSION },
      { VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, VK_KHR_GET_SURFACE_CAPABILITIES_2_SPEC_VERSION },
      { VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME, VK_EXT_SURFACE_MAINTENANCE_1_SPEC_VERSION },
      { VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_EXT_DEBUG_UTILS_SPEC_VERSION },
      { VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME, VK_KHR_DEVICE_GROUP_CREATION_SPEC_VERSION },
      { VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_SPEC_VERSION },
      { VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_SPEC_VERSION },
      { VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME, VK_KHR_EXTERNAL_FENCE_CAPABILITIES_SPEC_VERSION },
   };
   const uint32_t n = (uint32_t)(sizeof(k_exts) / sizeof(k_exts[0]));
   if (!pProperties) { *pPropertyCount = n; return VK_SUCCESS; }
   uint32_t copy = *pPropertyCount < n ? *pPropertyCount : n;
   memcpy(pProperties, k_exts, copy * sizeof(VkExtensionProperties));
   *pPropertyCount = copy;
   return copy < n ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateInstance(
   const VkInstanceCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator,
   VkInstance *pInstance) {
   (void)pAllocator;
   struct thunk_conn *conn = thunk_connect();
   if (!conn) return VK_ERROR_INCOMPATIBLE_DRIVER;

   uint8_t stack[4096];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   /* Pass minimal VkInstanceCreateInfo (filter out unsupported extensions) */
   const char *filtered_exts[64];
   uint32_t fcnt = 0;
   for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount && fcnt < 64; i++) {
      const char *en = pCreateInfo->ppEnabledExtensionNames[i];
      if (!en) continue;
      /* Real NVK needs KHR_surface/EXT_metal_surface/KHR_display + props2 etc. */
      filtered_exts[fcnt++] = en;
   }
   VkInstanceCreateInfo ci = *pCreateInfo;
   ci.enabledLayerCount = 0;
   ci.ppEnabledLayerNames = NULL;
   ci.enabledExtensionCount = fcnt;
   ci.ppEnabledExtensionNames = fcnt ? filtered_exts : NULL;
   ci.pNext = NULL;
   thunk_pack_VkInstanceCreateInfo(&b, &ci, NULL);

   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(conn, 0xFFFF0001U /* CREATE_INSTANCE */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   thunk_buf_fini(&b);
   if (rc != 0 || rv != VK_SUCCESS || rl < sizeof(uint64_t)) {
      free(rp);
      thunk_disconnect(conn);
      return rv ? (VkResult)rv : VK_ERROR_INITIALIZATION_FAILED;
   }
   uint64_t remote_inst = 0;
   memcpy(&remote_inst, rp, sizeof(remote_inst));
   free(rp);

   struct thunk_instance *inst = calloc(1, sizeof(*inst));
   if (!inst) { thunk_disconnect(conn); return VK_ERROR_OUT_OF_HOST_MEMORY; }
   inst->hdr.loader_magic = ICD_LOADER_MAGIC;
   inst->hdr.remote = remote_inst;
   inst->conn = conn;
   *pInstance = (VkInstance)inst;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroyInstance(
   VkInstance instance, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!instance) return;
   struct thunk_instance *inst = (struct thunk_instance *)instance;
   uint64_t r = inst->hdr.remote;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(inst->conn, 0xFFFF0002U /* DESTROY_INSTANCE */, &r, sizeof(r), &rp, &rl, &rv);
   free(rp);
   thunk_disconnect(inst->conn);
   free(inst->pdevs);
   free(inst);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEnumeratePhysicalDevices(
   VkInstance instance, uint32_t *pPhysicalDeviceCount, VkPhysicalDevice *pPhysicalDevices) {
   struct thunk_instance *inst = (struct thunk_instance *)instance;
   if (!inst->pdevs) {
      uint64_t r = inst->hdr.remote;
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      int rc = thunk_rpc_vk_call(inst->conn, 0xFFFF0003U /* ENUM_PDEVS */, &r, sizeof(r), &rp, &rl, &rv);
      if (rc != 0 || rv != VK_SUCCESS || rl < 8) {
         free(rp);
         return rv ? (VkResult)rv : VK_ERROR_INITIALIZATION_FAILED;
      }
      uint32_t cnt = 0;
      memcpy(&cnt, rp, 4);
      if (rl < 8 + (uint32_t)cnt * 8) { free(rp); return VK_ERROR_INITIALIZATION_FAILED; }
      inst->pdevs = calloc(cnt ? cnt : 1, sizeof(*inst->pdevs));
      inst->pdev_count = cnt;
      for (uint32_t i = 0; i < cnt; i++) {
         uint64_t h = 0;
         memcpy(&h, rp + 8 + i * 8, 8);
         inst->pdevs[i].hdr.loader_magic = ICD_LOADER_MAGIC;
         inst->pdevs[i].hdr.remote = h;
         inst->pdevs[i].inst = inst;
      }
      free(rp);
   }
   if (!pPhysicalDevices) { *pPhysicalDeviceCount = inst->pdev_count; return VK_SUCCESS; }
   uint32_t n = *pPhysicalDeviceCount < inst->pdev_count ? *pPhysicalDeviceCount : inst->pdev_count;
   for (uint32_t i = 0; i < n; i++) pPhysicalDevices[i] = (VkPhysicalDevice)&inst->pdevs[i];
   *pPhysicalDeviceCount = n;
   return n < inst->pdev_count ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEnumeratePhysicalDeviceGroups(
   VkInstance instance, uint32_t *pPhysicalDeviceGroupCount, VkPhysicalDeviceGroupProperties *pProps) {
   uint32_t cnt = 0;
   VkResult res = thunk_vkEnumeratePhysicalDevices(instance, &cnt, NULL);
   if (res != VK_SUCCESS) return res;
   if (!pProps) { *pPhysicalDeviceGroupCount = cnt; return VK_SUCCESS; }
   VkPhysicalDevice pds[16];
   if (cnt > 16) cnt = 16;
   res = thunk_vkEnumeratePhysicalDevices(instance, &cnt, pds);
   if (res != VK_SUCCESS) return res;
   uint32_t n = *pPhysicalDeviceGroupCount < cnt ? *pPhysicalDeviceGroupCount : cnt;
   for (uint32_t i = 0; i < n; i++) {
      pProps[i].sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
      pProps[i].pNext = NULL;
      pProps[i].physicalDeviceCount = 1;
      pProps[i].physicalDevices[0] = pds[i];
      pProps[i].subsetAllocation = VK_FALSE;
   }
   *pPhysicalDeviceGroupCount = n;
   return n < cnt ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEnumerateDeviceExtensionProperties(
   VkPhysicalDevice physicalDevice, const char *pLayerName,
   uint32_t *pPropertyCount, VkExtensionProperties *pProperties) {
   (void)pLayerName;
   struct thunk_physdev *pd = (struct thunk_physdev *)physicalDevice;
   uint64_t r = pd->hdr.remote;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(pd->inst->conn, 0xFFFF0004U /* ENUM_DEV_EXTS */, &r, sizeof(r), &rp, &rl, &rv);
   if (rc != 0 || rv != VK_SUCCESS || rl < 8) { free(rp); return rv ? (VkResult)rv : VK_ERROR_DEVICE_LOST; }
   uint32_t raw_cnt = 0;
   memcpy(&raw_cnt, rp, 4);
   if (rl < 8 + (uint32_t)raw_cnt * (uint32_t)sizeof(VkExtensionProperties)) { free(rp); return VK_ERROR_DEVICE_LOST; }
   const VkExtensionProperties *raw = (const VkExtensionProperties *)(rp + 8);
   uint32_t kept = 0;
   for (uint32_t i = 0; i < raw_cnt; i++) {
      if (!is_filtered_device_ext(raw[i].extensionName)) {
         if (pProperties && kept < *pPropertyCount) pProperties[kept] = raw[i];
         kept++;
      }
   }
   free(rp);
   if (!pProperties) { *pPropertyCount = kept; return VK_SUCCESS; }
   uint32_t out = *pPropertyCount < kept ? *pPropertyCount : kept;
   *pPropertyCount = out;
   return out < kept ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEnumerateDeviceLayerProperties(
   VkPhysicalDevice pd, uint32_t *pPropertyCount, VkLayerProperties *pProperties) {
   (void)pd; (void)pProperties;
   if (pPropertyCount) *pPropertyCount = 0;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateDevice(
   VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkDevice *pDevice) {
   (void)pAllocator;
   struct thunk_physdev *pd = (struct thunk_physdev *)physicalDevice;
   struct thunk_conn *conn = pd->inst->conn;

   uint8_t stack[8192];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint64_t rpd = pd->hdr.remote;
   thunk_pack_bytes(&b, &rpd, sizeof(rpd));
   thunk_pack_VkDeviceCreateInfo(&b, pCreateInfo, NULL);

   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(conn, 0xFFFF0005U /* CREATE_DEVICE */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   thunk_buf_fini(&b);
   if (rc != 0 || rv != VK_SUCCESS || rl < sizeof(uint64_t)) {
      free(rp);
      return rv ? (VkResult)rv : VK_ERROR_INITIALIZATION_FAILED;
   }
   uint64_t remote_dev = 0;
   memcpy(&remote_dev, rp, 8);
   free(rp);

   struct thunk_device *dev = calloc(1, sizeof(*dev));
   if (!dev) return VK_ERROR_OUT_OF_HOST_MEMORY;
   dev->hdr.loader_magic = ICD_LOADER_MAGIC;
   dev->hdr.remote = remote_dev;
   dev->pd = pd;
   dev->conn = conn;
   dev->ring_fd = -1;
   dev->sem_pool_fd = -1;
   pthread_mutex_init(&dev->mem_lock, NULL);
   pthread_mutex_init(&dev->cache_lock, NULL);
   for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++)
      pthread_mutex_init(&dev->rings[i].lock, NULL);

   /* Setup 64 MB shared ring slab (15 cmd rings + 1 ctrl ring) */
   struct nvk_vkd_ring_setup_req rreq = { .device = remote_dev };
   void *rresp_ptr = NULL; uint32_t rresp_len = 0; int rfd = -1;
   if (thunk_rpc_raw(conn, NVK_VKD_OP_SETUP_DEV_RING, &rreq, sizeof(rreq),
                     &rresp_ptr, &rresp_len, &rfd) == 0 && rfd >= 0 &&
       rresp_len == sizeof(struct nvk_vkd_ring_setup_resp)) {
      struct nvk_vkd_ring_setup_resp *rs = (struct nvk_vkd_ring_setup_resp *)rresp_ptr;
      void *map = mmap(NULL, (size_t)rs->total_size, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
      if (map != MAP_FAILED) {
         dev->ring_fd = rfd;
         dev->ring_slab = (uint8_t *)map;
         dev->ring_slab_size = rs->total_size;
         for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++)
            dev->rings[i].view = nvk_vkd_ring_slot_view(dev->ring_slab, i);
      } else {
         close(rfd);
      }
   } else if (rfd >= 0) {
      close(rfd);
   }
   free(rresp_ptr);

   /* Query host bridge descriptor/alignment info once */
   if (conn->has_host_bridge) {
      void *bp = NULL; uint32_t bl = 0;
      if (thunk_rpc_raw(conn, NVK_VKD_OP_BRIDGE_QUERY_DEVICE, &remote_dev, sizeof(remote_dev),
                        &bp, &bl, NULL) == 0 && bl == sizeof(dev->bridge)) {
         memcpy(&dev->bridge, bp, sizeof(dev->bridge));
         dev->has_bridge = true;
      }
      free(bp);

      void *sp = NULL; uint32_t sl = 0; int sfd = -1;
      if (thunk_rpc_raw(conn, NVK_VKD_OP_BRIDGE_DUP_SEM_POOL, &remote_dev, sizeof(remote_dev),
                        &sp, &sl, &sfd) == 0 && sfd >= 0 && sl == sizeof(struct nvk_thunk_sem_pool_resp)) {
         struct nvk_thunk_sem_pool_resp *sr = (struct nvk_thunk_sem_pool_resp *)sp;
         void *smap = mmap(NULL, (size_t)sr->sem_size, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
         if (smap != MAP_FAILED) {
            dev->sem_pool_fd = sfd;
            dev->sem_pool_cpu = (uint8_t *)smap;
            dev->sem_pool_size = sr->sem_size;
         } else {
            close(sfd);
         }
      } else if (sfd >= 0) {
         close(sfd);
      }
      free(sp);
   }

   *pDevice = (VkDevice)dev;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroyDevice(
   VkDevice device, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!device) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   for (uint32_t i = 0; i < NVK_VKD_CMD_RING_SLOTS; i++) {
      if (dev->ring_slab && dev->rings[i].view.hdr)
         thunk_drain_ring_slot(dev, i);
   }
   thunk_drain_ctrl_ring(dev);
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_cmdbuf *cur_cb = dev->cmdbufs_head;
   dev->cmdbufs_head = NULL;
   pthread_mutex_unlock(&dev->cache_lock);
   while (cur_cb) {
      struct thunk_cmdbuf *nxt = cur_cb->dev_next;
      free(cur_cb->tape_buf);
      free(cur_cb);
      cur_cb = nxt;
   }
   uint64_t r = dev->hdr.remote;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0006U /* DESTROY_DEVICE */, &r, sizeof(r), &rp, &rl, &rv);
   free(rp);

   for (uint32_t i = 0; i < 128; i++) {
      if (dev->slabs[i].mapped) {
         munmap(dev->slabs[i].cpu, (size_t)dev->slabs[i].size);
         close(dev->slabs[i].fd);
      }
   }
   if (dev->bar1_mapped && dev->bar1_lib) {
      uint64_t ecnt = bar1_emu_get_count();
      if (ecnt > 0)
         fprintf(stderr, "[bar1-emu] total emulated unaligned BAR1 ops: %llu\n", (unsigned long long)ecnt);
      th_bar1_unregister_range((uintptr_t)dev->bar1_cpu, dev->bar1_size);
      typedef void (*pfn_unmap)(void *, uint32_t);
      typedef void (*pfn_close)(void *);
      pfn_unmap u = (pfn_unmap)dlsym(dev->bar1_lib, "nvgpu_unmap_bar");
      pfn_close c = (pfn_close)dlsym(dev->bar1_lib, "nvgpu_close");
      if (u) u(dev->bar1_client_buf, 1);
      if (c) c(dev->bar1_client_buf);
   }
   if (dev->sem_pool_cpu) munmap(dev->sem_pool_cpu, (size_t)dev->sem_pool_size);
   if (dev->sem_pool_fd >= 0) close(dev->sem_pool_fd);
   if (dev->ring_slab) munmap(dev->ring_slab, (size_t)dev->ring_slab_size);
   if (dev->ring_fd >= 0) close(dev->ring_fd);
   for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++)
      pthread_mutex_destroy(&dev->rings[i].lock);
   pthread_mutex_destroy(&dev->cache_lock);
   pthread_mutex_destroy(&dev->mem_lock);
   free(dev);
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkGetDeviceQueue(
   VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue *pQueue) {
   struct thunk_device *dev = (struct thunk_device *)device;
   struct { uint64_t dev; uint32_t qfi; uint32_t qi; } req = { dev->hdr.remote, queueFamilyIndex, queueIndex };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0007U /* GET_QUEUE */, &req, sizeof(req), &rp, &rl, &rv);
   uint64_t rq = 0;
   if (rp && rl >= 8) memcpy(&rq, rp, 8);
   free(rp);
   struct thunk_queue *q = calloc(1, sizeof(*q));
   q->hdr.loader_magic = ICD_LOADER_MAGIC;
   q->hdr.remote = rq;
   q->dev = dev;
   q->family_index = queueFamilyIndex;
   q->queue_index = queueIndex;
   *pQueue = (VkQueue)q;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkGetDeviceQueue2(
   VkDevice device, const VkDeviceQueueInfo2 *pQueueInfo, VkQueue *pQueue) {
   thunk_vkGetDeviceQueue(device, pQueueInfo->queueFamilyIndex, pQueueInfo->queueIndex, pQueue);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateCommandPool(
   VkDevice device, const VkCommandPoolCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkCommandPool *pCommandPool) {
   (void)pAllocator;
   struct thunk_device *dev = (struct thunk_device *)device;
   struct { uint64_t dev; VkCommandPoolCreateInfo ci; } req = { dev->hdr.remote, *pCreateInfo };
   req.ci.pNext = NULL;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF0008U /* CREATE_CMD_POOL */, &req, sizeof(req), &rp, &rl, &rv);
   if (rc != 0 || rv != VK_SUCCESS || rl < 8) { free(rp); return rv ? (VkResult)rv : VK_ERROR_DEVICE_LOST; }
   uint64_t pool_h = 0;
   memcpy(&pool_h, rp, 8);
   free(rp);

   uint32_t slot = __atomic_fetch_add(&dev->next_pool_slot, 1U, __ATOMIC_RELAXED) % NVK_VKD_CMD_RING_SLOTS;
   __atomic_fetch_add(&dev->rings[slot].pool_refs, 1U, __ATOMIC_RELEASE);
   if (dev->ring_slab) {
      struct nvk_vkd_bind_pool_req breq = { dev->hdr.remote, pool_h, slot, 0 };
      thunk_rpc_raw(dev->conn, NVK_VKD_OP_BIND_CMD_POOL_RING, &breq, sizeof(breq), NULL, NULL, NULL);
   }
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_cmdpool_rec *pr = calloc(1, sizeof(*pr));
   pr->handle = pool_h;
   pr->ring_slot = slot;
   uint32_t b = u64_hash(pool_h) & 127U;
   pr->next = dev->pool_buckets[b];
   dev->pool_buckets[b] = pr;
   pthread_mutex_unlock(&dev->cache_lock);
   *pCommandPool = (VkCommandPool)pool_h;
   return VK_SUCCESS;
}

static uint32_t thunk_lookup_pool_slot(struct thunk_device *dev, uint64_t pool_h) {
   uint32_t slot = 0;
   pthread_mutex_lock(&dev->cache_lock);
   uint32_t b = u64_hash(pool_h) & 127U;
   for (struct thunk_cmdpool_rec *r = dev->pool_buckets[b]; r; r = r->next) {
      if (r->handle == pool_h) { slot = r->ring_slot; break; }
   }
   pthread_mutex_unlock(&dev->cache_lock);
   return slot;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroyCommandPool(
   VkDevice device, VkCommandPool commandPool, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!commandPool) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   uint64_t pool_h = (uint64_t)commandPool;
   uint32_t slot = thunk_lookup_pool_slot(dev, pool_h);
   pthread_mutex_lock(&dev->cache_lock);
   for (struct thunk_cmdbuf *c = dev->cmdbufs_head; c; ) {
      struct thunk_cmdbuf *nxt = c->dev_next;
      if (c->pool_handle == pool_h) {
         if (c->dev_prev) c->dev_prev->dev_next = c->dev_next;
         else dev->cmdbufs_head = c->dev_next;
         if (c->dev_next) c->dev_next->dev_prev = c->dev_prev;
         free(c->tape_buf);
         free(c);
      }
      c = nxt;
   }
   pthread_mutex_unlock(&dev->cache_lock);
   if (dev->ring_slab) {
      thunk_drain_ring_slot(dev, slot);
      struct nvk_vkd_bind_pool_req breq = { dev->hdr.remote, pool_h, slot, 0 };
      thunk_rpc_raw(dev->conn, NVK_VKD_OP_UNBIND_CMD_POOL_RING, &breq, sizeof(breq), NULL, NULL, NULL);
   }
   struct { uint64_t dev; uint64_t pool; } req = { dev->hdr.remote, pool_h };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0009U /* DESTROY_CMD_POOL */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
   pthread_mutex_lock(&dev->cache_lock);
   uint32_t b = u64_hash(pool_h) & 127U;
   for (struct thunk_cmdpool_rec **pp = &dev->pool_buckets[b]; *pp; pp = &(*pp)->next) {
      if ((*pp)->handle == pool_h) {
         struct thunk_cmdpool_rec *del = *pp;
         *pp = del->next;
         free(del);
         __atomic_fetch_sub(&dev->rings[slot].pool_refs, 1U, __ATOMIC_RELEASE);
         break;
      }
   }
   pthread_mutex_unlock(&dev->cache_lock);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkResetCommandPool(
   VkDevice device, VkCommandPool commandPool, VkCommandPoolResetFlags flags) {
   struct thunk_device *dev = (struct thunk_device *)device;
   struct { uint64_t dev; uint64_t pool; uint32_t flags; uint32_t _p; } req = { dev->hdr.remote, (uint64_t)commandPool, flags, 0 };
   if (dev->ring_slab) {
      uint32_t slot = thunk_lookup_pool_slot(dev, (uint64_t)commandPool);
      pthread_mutex_lock(&dev->cache_lock);
      for (struct thunk_cmdbuf *c = dev->cmdbufs_head; c; c = c->dev_next) {
         if (c->pool_handle == (uint64_t)commandPool) {
            c->tape_len = 0U;
            c->tape_last_rec_off = 0U;
         }
      }
      pthread_mutex_unlock(&dev->cache_lock);
      thunk_send_ring_slot(dev, slot, 0xFFFF000AU /* RESET_CMD_POOL */, &req, sizeof(req));
      return VK_SUCCESS;
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF000AU /* RESET_CMD_POOL */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkAllocateCommandBuffers(
   VkDevice device, const VkCommandBufferAllocateInfo *pAllocateInfo, VkCommandBuffer *pCommandBuffers) {
   struct thunk_device *dev = (struct thunk_device *)device;
   uint32_t slot = thunk_lookup_pool_slot(dev, (uint64_t)pAllocateInfo->commandPool);
   if (dev->ring_slab) thunk_drain_ring_slot(dev, slot);
   struct { uint64_t dev; VkCommandBufferAllocateInfo ai; } req = { dev->hdr.remote, *pAllocateInfo };
   req.ai.pNext = NULL;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF000BU /* ALLOC_CMDBUFS */, &req, sizeof(req), &rp, &rl, &rv);
   if (rc != 0 || rv != VK_SUCCESS || rl < pAllocateInfo->commandBufferCount * 8) {
      free(rp);
      return rv ? (VkResult)rv : VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   for (uint32_t i = 0; i < pAllocateInfo->commandBufferCount; i++) {
      uint64_t rh = 0;
      memcpy(&rh, rp + i * 8, 8);
      struct thunk_cmdbuf *cb = calloc(1, sizeof(*cb));
      cb->hdr.loader_magic = ICD_LOADER_MAGIC;
      cb->hdr.remote = rh;
      cb->dev = dev;
      cb->pool_handle = (uint64_t)pAllocateInfo->commandPool;
      cb->ring_slot = slot;
      pthread_mutex_lock(&dev->cache_lock);
      cb->dev_prev = NULL;
      cb->dev_next = dev->cmdbufs_head;
      if (dev->cmdbufs_head) dev->cmdbufs_head->dev_prev = cb;
      dev->cmdbufs_head = cb;
      pthread_mutex_unlock(&dev->cache_lock);
      pCommandBuffers[i] = (VkCommandBuffer)cb;
   }
   free(rp);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkFreeCommandBuffers(
   VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount, const VkCommandBuffer *pCommandBuffers) {
   struct thunk_device *dev = (struct thunk_device *)device;
   uint32_t slot = thunk_lookup_pool_slot(dev, (uint64_t)commandPool);
   if (dev->ring_slab) thunk_drain_ring_slot(dev, slot);
   size_t req_sz = 24 + (size_t)commandBufferCount * 8;
   uint8_t *req = malloc(req_sz);
   uint64_t rdev = dev->hdr.remote, rpool = (uint64_t)commandPool;
   memcpy(req, &rdev, 8); memcpy(req + 8, &rpool, 8);
   memcpy(req + 16, &commandBufferCount, 4); memset(req + 20, 0, 4);
   for (uint32_t i = 0; i < commandBufferCount; i++) {
      struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)pCommandBuffers[i];
      uint64_t h = cb ? cb->hdr.remote : 0;
      memcpy(req + 24 + i * 8, &h, 8);
      if (cb) {
         pthread_mutex_lock(&dev->cache_lock);
         if (cb->dev_prev) cb->dev_prev->dev_next = cb->dev_next;
         else dev->cmdbufs_head = cb->dev_next;
         if (cb->dev_next) cb->dev_next->dev_prev = cb->dev_prev;
         pthread_mutex_unlock(&dev->cache_lock);
         free(cb->tape_buf);
         free(cb);
      }
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF000CU /* FREE_CMDBUFS */, req, (uint32_t)req_sz, &rp, &rl, &rv);
   free(rp); free(req);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkEndCommandBuffer(VkCommandBuffer commandBuffer) {
   struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)commandBuffer;
   uint64_t h = cb->hdr.remote;
   if (cb->dev->ring_slab) {
      thunk_send_cmd_ring(cb, 0xFFFF000DU /* END_CMDBUF */, &h, 8);
      thunk_flush_cmd_tape(cb);
      return VK_SUCCESS;
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(cb->dev->conn, 0xFFFF000DU /* END_CMDBUF */, &h, 8, &rp, &rl, &rv);
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkResetCommandBuffer(VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
   struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)commandBuffer;
   struct { uint64_t cb; uint32_t flags; uint32_t _p; } req = { cb->hdr.remote, flags, 0 };
   if (cb->dev->ring_slab) {
      thunk_send_cmd_ring(cb, 0xFFFF000EU /* RESET_CMDBUF */, &req, sizeof(req));
      thunk_flush_cmd_tape(cb);
      return VK_SUCCESS;
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(cb->dev->conn, 0xFFFF000EU /* RESET_CMDBUF */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

/* ============================================================================
 * Memory allocation & zero-copy GART / BAR1 / VRAM_SHADOW mapping
 * ============================================================================ */
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkAllocateMemory(
   VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory) {
   (void)pAllocator;
   struct thunk_device *dev = (struct thunk_device *)device;
   uint8_t stack[1024];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint64_t rdev = dev->hdr.remote;
   thunk_pack_bytes(&b, &rdev, 8);
   thunk_pack_VkMemoryAllocateInfo(&b, pAllocateInfo, NULL);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF0010U /* ALLOC_MEM */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   thunk_buf_fini(&b);
   if (rc != 0 || rv != VK_SUCCESS || rl < 8) { free(rp); return rv ? (VkResult)rv : VK_ERROR_OUT_OF_DEVICE_MEMORY; }
   uint64_t mh = 0; memcpy(&mh, rp, 8); free(rp);
   pthread_mutex_lock(&dev->mem_lock);
   mem_insert(dev, mh, pAllocateInfo->allocationSize);
   pthread_mutex_unlock(&dev->mem_lock);
   *pMemory = (VkDeviceMemory)mh;
   return VK_SUCCESS;
}

static void thunk_forget_memory_rec(struct thunk_device *dev, uint64_t mh) {
   pthread_mutex_lock(&dev->mem_lock);
   struct thunk_mem_rec *found = NULL;
   uint32_t b = u64_hash(mh) & 1023U;
   for (struct thunk_mem_rec **pp = &dev->mem_buckets[b]; *pp; pp = &(*pp)->hash_next) {
      if ((*pp)->handle == mh) { found = *pp; *pp = found->hash_next; break; }
   }
   pthread_mutex_unlock(&dev->mem_lock);
   if (found) {
      if (found->in_shd_list) {
         pthread_rwlock_wrlock(&g_shd_lock);
         for (struct thunk_mem_rec **pp = &g_shd_head; *pp; pp = &(*pp)->shadow_next) {
            if (*pp == found) { *pp = found->shadow_next; break; }
         }
         found->in_shd_list = false;
         found->promo_ext_meta = NULL;
         pthread_rwlock_unlock(&g_shd_lock);
      }
      if (found->active_map) {
         if (found->info.kind == NVK_THUNK_MEM_BAR1)
            th_bar1_unregister_range((uintptr_t)found->active_map, (size_t)found->active_map_size);
         if (found->active_is_placed)
            mmap(found->active_map, (size_t)found->active_map_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
         else
            munmap(found->active_map, (size_t)found->active_map_size);
      }
      if (found->shadow_base) munmap(found->shadow_base, (size_t)found->info.shadow_shm_total_B);
      if (found->shadow_fd >= 0) close(found->shadow_fd);
      free(found);
   }
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkFreeMemory(
   VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!memory) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   uint64_t mh = (uint64_t)memory;
   thunk_forget_memory_rec(dev, mh);
   struct { uint64_t dev; uint64_t mem; } req = { dev->hdr.remote, mh };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0011U /* FREE_MEM */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
}

static bool thunk_ensure_bar1(struct thunk_device *dev) {
   if (dev->bar1_tried) return dev->bar1_mapped;
   dev->bar1_tried = true;
   const char *nb = getenv("NVGPU_NO_BAR1");
   if (nb && nb[0] != '\0' && nb[0] != '0') return false;
   void *lib = dlopen("libnvgpu_compute.dylib", RTLD_LAZY | RTLD_LOCAL);
   if (!lib) return false;
   typedef int (*pfn_open)(void *, uint32_t);
   typedef int (*pfn_map)(void *, uint32_t, bool, void **, size_t *);
   typedef void (*pfn_close)(void *);
   pfn_open fn_open = (pfn_open)dlsym(lib, "nvgpu_open");
   pfn_map fn_map = (pfn_map)dlsym(lib, "nvgpu_map_bar");
   pfn_close fn_close = (pfn_close)dlsym(lib, "nvgpu_close");
   if (fn_open && fn_map && fn_open(dev->bar1_client_buf, 0) == 0) {
      void *ptr = NULL; size_t sz = 0;
      if (fn_map(dev->bar1_client_buf, 1, true, &ptr, &sz) == 0 && ptr && sz >= (256ULL << 20)) {
         dev->bar1_lib = lib;
         dev->bar1_cpu = (uint8_t *)ptr;
         dev->bar1_size = sz;
         dev->bar1_mapped = true;
         pthread_once(&g_shd_once, th_shd_init_once);
         th_bar1_register_range((uintptr_t)ptr, sz);
         return true;
      }
      if (fn_close) fn_close(dev->bar1_client_buf);
   }
   return false;
}

static VkResult thunk_map_memory_impl(struct thunk_device *dev, VkDeviceMemory memory,
                                      VkDeviceSize offset, VkDeviceSize size,
                                      void *placed_addr, void **ppData) {
   uint64_t mh = (uint64_t)memory;
   pthread_mutex_lock(&dev->mem_lock);
   struct thunk_mem_rec *m = mem_find(dev, mh);
   if (!m) m = mem_insert(dev, mh, 0);
   if (!m) { pthread_mutex_unlock(&dev->mem_lock); return VK_ERROR_OUT_OF_HOST_MEMORY; }

   if (!m->info_valid) {
      struct nvk_thunk_mem_bridge_req req = { dev->hdr.remote, mh, 1, 0 };
      void *resp = NULL; uint32_t rlen = 0; int rfd = -1;
      int rc = thunk_rpc_raw(dev->conn, NVK_VKD_OP_BRIDGE_QUERY_MEM, &req, sizeof(req),
                             &resp, &rlen, &rfd);
      if (rc != 0 || rlen != sizeof(m->info)) {
         free(resp); if (rfd >= 0) close(rfd);
         pthread_mutex_unlock(&dev->mem_lock);
         return VK_ERROR_MEMORY_MAP_FAILED;
      }
      memcpy(&m->info, resp, sizeof(m->info));
      free(resp);
      m->info_valid = true;

      if (m->info.kind == NVK_THUNK_MEM_GART) {
         uint32_t sid = m->info.slab_id;
         if (sid >= 128) { if (rfd >= 0) close(rfd); pthread_mutex_unlock(&dev->mem_lock); return VK_ERROR_MEMORY_MAP_FAILED; }
         if (rfd >= 0) {
            bool same_backing = false;
            if (dev->slabs[sid].mapped) {
               struct stat st_cur, st_new;
               if (fstat(dev->slabs[sid].fd, &st_cur) == 0 && fstat(rfd, &st_new) == 0 &&
                   st_cur.st_dev == st_new.st_dev && st_cur.st_ino == st_new.st_ino &&
                   dev->slabs[sid].size == m->info.slab_size) {
                  same_backing = true;
                  close(rfd);
                  rfd = -1;
               } else {
                  munmap(dev->slabs[sid].cpu, (size_t)dev->slabs[sid].size);
                  close(dev->slabs[sid].fd);
                  dev->slabs[sid].mapped = false;
               }
            }
            if (!same_backing) {
               void *p = mmap(NULL, (size_t)m->info.slab_size, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
               if (p == MAP_FAILED) { close(rfd); pthread_mutex_unlock(&dev->mem_lock); return VK_ERROR_MEMORY_MAP_FAILED; }
               dev->slabs[sid].mapped = true;
               dev->slabs[sid].fd = rfd;
               dev->slabs[sid].cpu = (uint8_t *)p;
               dev->slabs[sid].size = m->info.slab_size;
            }
         }
      } else if (m->info.kind == NVK_THUNK_MEM_VRAM_SHADOW) {
         if (rfd >= 0) {
            void *p = mmap(NULL, (size_t)m->info.shadow_shm_total_B, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
            if (p == MAP_FAILED) { close(rfd); pthread_mutex_unlock(&dev->mem_lock); return VK_ERROR_MEMORY_MAP_FAILED; }
            m->shadow_fd = rfd;
            m->shadow_base = (uint8_t *)p;
            pthread_once(&g_shd_once, th_shd_init_once);
            pthread_rwlock_wrlock(&g_shd_lock);
            m->shadow_next = g_shd_head;
            g_shd_head = m;
            m->in_shd_list = true;
            pthread_rwlock_unlock(&g_shd_lock);
         }
      } else if (rfd >= 0) {
         close(rfd);
      }
   }

   uint64_t map_sz = (size == VK_WHOLE_SIZE || size == 0) ? m->info.size_B : size;
   uint8_t *src_base = NULL;
   if (m->info.kind == NVK_THUNK_MEM_GART) {
      src_base = dev->slabs[m->info.slab_id].cpu + m->info.slab_off;
   } else if (m->info.kind == NVK_THUNK_MEM_BAR1) {
      if (!thunk_ensure_bar1(dev)) { pthread_mutex_unlock(&dev->mem_lock); return VK_ERROR_MEMORY_MAP_FAILED; }
      src_base = dev->bar1_cpu + m->info.bar1_off;
   } else if (m->info.kind == NVK_THUNK_MEM_VRAM_SHADOW) {
      src_base = m->shadow_base;
   } else {
      pthread_mutex_unlock(&dev->mem_lock);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }

   mach_vm_address_t dst = placed_addr ? (mach_vm_address_t)(uintptr_t)placed_addr : 0;
   int flags = placed_addr ? (VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) : VM_FLAGS_ANYWHERE;
   vm_prot_t cur = VM_PROT_NONE, max = VM_PROT_NONE;
   kern_return_t kr = mach_vm_remap(mach_task_self(), &dst, (mach_vm_size_t)m->info.size_B,
                                    0, flags, mach_task_self(),
                                    (mach_vm_address_t)(uintptr_t)src_base,
                                    FALSE, &cur, &max, VM_INHERIT_NONE);
   if (kr != KERN_SUCCESS) {
      pthread_mutex_unlock(&dev->mem_lock);
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   void *alias = (void *)(uintptr_t)dst;
   if (m->info.kind == NVK_THUNK_MEM_VRAM_SHADOW && g_shd_ready) {
      mprotect(alias, (size_t)m->info.size_B, PROT_READ);
   } else if (m->info.kind == NVK_THUNK_MEM_BAR1) {
      pthread_once(&g_shd_once, th_shd_init_once);
      th_bar1_register_range((uintptr_t)alias, (size_t)m->info.size_B);
   }
   m->active_map = alias;
   m->active_map_size = m->info.size_B;
   m->active_is_placed = placed_addr != NULL;
   if (m->info.kind == NVK_THUNK_MEM_GART)
      dev->promo_epoch_seen = 0U;
   (void)map_sz;
   *ppData = (uint8_t *)alias + offset;
   pthread_mutex_unlock(&dev->mem_lock);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkMapMemory(
   VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
   VkDeviceSize size, VkMemoryMapFlags flags, void **ppData) {
   (void)flags;
   return thunk_map_memory_impl((struct thunk_device *)device, memory, offset, size, NULL, ppData);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkMapMemory2(
   VkDevice device, const VkMemoryMapInfo *pMemoryMapInfo, void **ppData) {
   void *placed = NULL;
   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *pi = NULL;
      for (const VkBaseInStructure *n = pMemoryMapInfo->pNext; n; n = n->pNext) {
         if (n->sType == VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT) {
            pi = (const VkMemoryMapPlacedInfoEXT *)n;
            break;
         }
      }
      if (pi) placed = pi->pPlacedAddress;
   }
   return thunk_map_memory_impl((struct thunk_device *)device, pMemoryMapInfo->memory,
                                pMemoryMapInfo->offset, pMemoryMapInfo->size, placed, ppData);
}

static void thunk_unmap_memory_impl(struct thunk_device *dev, VkDeviceMemory memory, bool reserve) {
   pthread_mutex_lock(&dev->mem_lock);
   struct thunk_mem_rec *m = mem_find(dev, (uint64_t)memory);
   if (m && m->active_map) {
      if (m->info.kind == NVK_THUNK_MEM_BAR1)
         th_bar1_unregister_range((uintptr_t)m->active_map, (size_t)m->active_map_size);
      if (m->promo_ext_meta && m->in_shd_list) {
         pthread_rwlock_wrlock(&g_shd_lock);
         for (struct thunk_mem_rec **pp = &g_shd_head; *pp; pp = &(*pp)->shadow_next) {
            if (*pp == m) { *pp = m->shadow_next; break; }
         }
         m->in_shd_list = false;
         m->promo_ext_meta = NULL;
         pthread_rwlock_unlock(&g_shd_lock);
         dev->promo_epoch_seen = 0U;
      }
      if (reserve || m->active_is_placed)
         mmap(m->active_map, (size_t)m->active_map_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
      else
         munmap(m->active_map, (size_t)m->active_map_size);
      m->active_map = NULL;
      m->active_map_size = 0;
      m->active_is_placed = false;
   }
   pthread_mutex_unlock(&dev->mem_lock);
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkUnmapMemory(VkDevice device, VkDeviceMemory memory) {
   thunk_unmap_memory_impl((struct thunk_device *)device, memory, false);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkUnmapMemory2(
   VkDevice device, const VkMemoryUnmapInfo *pInfo) {
   thunk_unmap_memory_impl((struct thunk_device *)device, pInfo->memory,
                           (pInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) != 0);
   return VK_SUCCESS;
}

/* ============================================================================
 * Queue submits & waits (drain async-control ring + re-arm VRAM_SHADOW)
 * ============================================================================ */
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkQueueSubmit(
   VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence) {
   struct thunk_queue *q = (struct thunk_queue *)queue;
   if (q->dev->bar1_mapped) __sync_synchronize();
   thunk_drain_ctrl_ring(q->dev);
   thunk_sync_promotions(q->dev);
   th_shd_rearm_all();
   uint32_t slot_mask = 0;
   for (uint32_t i = 0; i < submitCount && pSubmits; i++) {
      for (uint32_t j = 0; j < pSubmits[i].commandBufferCount && pSubmits[i].pCommandBuffers; j++) {
         struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)pSubmits[i].pCommandBuffers[j];
         if (cb) {
            thunk_flush_cmd_tape(cb);
            if (cb->ring_slot < NVK_VKD_CMD_RING_SLOTS)
               slot_mask |= (1U << cb->ring_slot);
         }
      }
   }
   for (uint32_t i = 0; i < NVK_VKD_CMD_RING_SLOTS; i++) {
      if (slot_mask & (1U << i))
         thunk_drain_ring_slot(q->dev, i);
   }
   uint8_t stack[4096];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   struct { uint64_t q; uint32_t cnt; uint32_t _p; uint64_t fence; } hdr = { q->hdr.remote, submitCount, 0, (uint64_t)fence };
   thunk_buf_reserve(&b, sizeof(hdr), 8);
   uint64_t arr_off = 0;
   if (pSubmits && submitCount > 0) {
      size_t ao = thunk_buf_reserve(&b, (size_t)submitCount * sizeof(VkSubmitInfo), _Alignof(VkSubmitInfo));
      if (ao) {
         for (uint32_t i = 0; i < submitCount; i++) {
            VkSubmitInfo si = pSubmits[i];
            VkCommandBuffer cbs[64];
            if (si.pCommandBuffers && si.commandBufferCount > 0 && si.commandBufferCount <= 64) {
               for (uint32_t j = 0; j < si.commandBufferCount; j++)
                  cbs[j] = (VkCommandBuffer)((struct thunk_cmdbuf *)si.pCommandBuffers[j])->hdr.remote;
               si.pCommandBuffers = cbs;
            }
            thunk_pack_inline_VkSubmitInfo(&b, (ao - 1) + i * sizeof(VkSubmitInfo), &si, NULL);
         }
      }
      arr_off = ao;
   }
   memcpy(b.data, &hdr, sizeof(hdr));
   thunk_pack_bytes(&b, &arr_off, 8);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0020U /* QUEUE_SUBMIT */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   free(rp); thunk_buf_fini(&b);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkQueueSubmit2(
   VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence) {
   struct thunk_queue *q = (struct thunk_queue *)queue;
   if (q->dev->bar1_mapped) __sync_synchronize();
   thunk_drain_ctrl_ring(q->dev);
   thunk_sync_promotions(q->dev);
   th_shd_rearm_all();
   uint32_t slot_mask = 0;
   for (uint32_t i = 0; i < submitCount && pSubmits; i++) {
      for (uint32_t j = 0; j < pSubmits[i].commandBufferInfoCount && pSubmits[i].pCommandBufferInfos; j++) {
         struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)pSubmits[i].pCommandBufferInfos[j].commandBuffer;
         if (cb) {
            thunk_flush_cmd_tape(cb);
            if (cb->ring_slot < NVK_VKD_CMD_RING_SLOTS)
               slot_mask |= (1U << cb->ring_slot);
         }
      }
   }
   for (uint32_t i = 0; i < NVK_VKD_CMD_RING_SLOTS; i++) {
      if (slot_mask & (1U << i))
         thunk_drain_ring_slot(q->dev, i);
   }
   uint8_t stack[4096];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   struct { uint64_t q; uint32_t cnt; uint32_t _p; uint64_t fence; } hdr = { q->hdr.remote, submitCount, 0, (uint64_t)fence };
   thunk_buf_reserve(&b, sizeof(hdr), 8);
   uint64_t arr_off = 0;
   if (pSubmits && submitCount > 0) {
      size_t ao = thunk_buf_reserve(&b, (size_t)submitCount * sizeof(VkSubmitInfo2), _Alignof(VkSubmitInfo2));
      if (ao) {
         for (uint32_t i = 0; i < submitCount; i++) {
            VkSubmitInfo2 si = pSubmits[i];
            VkCommandBufferSubmitInfo cbs[64];
            if (si.pCommandBufferInfos && si.commandBufferInfoCount > 0 && si.commandBufferInfoCount <= 64) {
               for (uint32_t j = 0; j < si.commandBufferInfoCount; j++) {
                  cbs[j] = si.pCommandBufferInfos[j];
                  cbs[j].commandBuffer = (VkCommandBuffer)((struct thunk_cmdbuf *)cbs[j].commandBuffer)->hdr.remote;
               }
               si.pCommandBufferInfos = cbs;
            }
            thunk_pack_inline_VkSubmitInfo2(&b, (ao - 1) + i * sizeof(VkSubmitInfo2), &si, NULL);
         }
      }
      arr_off = ao;
   }
   memcpy(b.data, &hdr, sizeof(hdr));
   thunk_pack_bytes(&b, &arr_off, 8);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0021U /* QUEUE_SUBMIT2 */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   free(rp); thunk_buf_fini(&b);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkQueueWaitIdle(VkQueue queue) {
   struct thunk_queue *q = (struct thunk_queue *)queue;
   thunk_drain_ctrl_ring(q->dev);
   uint64_t rq = q->hdr.remote;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0022U /* QUEUE_WAIT_IDLE */, &rq, 8, &rp, &rl, &rv);
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkDeviceWaitIdle(VkDevice device) {
   struct thunk_device *dev = (struct thunk_device *)device;
   for (uint32_t i = 0; i < NVK_VKD_CMD_RING_SLOTS; i++) {
      if (dev->ring_slab && dev->rings[i].view.hdr)
         thunk_drain_ring_slot(dev, i);
   }
   thunk_drain_ctrl_ring(dev);
   uint64_t rd = dev->hdr.remote;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF0023U /* DEVICE_WAIT_IDLE */, &rd, 8, &rp, &rl, &rv);
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

/* ============================================================================
 * Descriptor / BDA / Timeline Semaphore zero-IPC fast paths
 * ============================================================================ */
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkBindBufferMemory(
   VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize memoryOffset) {
   struct thunk_device *dev = (struct thunk_device *)device;
   thunk_drain_ctrl_ring(dev);
   struct { uint64_t dev, buf, mem, off; } req = { dev->hdr.remote, (uint64_t)buffer, (uint64_t)memory, memoryOffset };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF0030U /* BIND_BUF_MEM */, &req, sizeof(req), &rp, &rl, &rv);
   if (rc == 0 && rv == VK_SUCCESS && rl >= 8) {
      uint64_t bda = 0; memcpy(&bda, rp, 8);
      if (bda) {
         pthread_mutex_lock(&dev->cache_lock);
         struct thunk_u64_entry *e = u64_find_or_ins(dev->bda_buf_cache, (uint64_t)buffer, true);
         if (e) e->val = bda;
         pthread_mutex_unlock(&dev->cache_lock);
      }
   }
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkBindBufferMemory2(
   VkDevice device, uint32_t bindInfoCount, const VkBindBufferMemoryInfo *pBindInfos) {
   VkResult res = VK_SUCCESS;
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      res = thunk_vkBindBufferMemory(device, pBindInfos[i].buffer, pBindInfos[i].memory, pBindInfos[i].memoryOffset);
      if (res != VK_SUCCESS) return res;
   }
   return res;
}

static VKAPI_ATTR VkDeviceAddress VKAPI_CALL thunk_vkGetBufferDeviceAddress(
   VkDevice device, const VkBufferDeviceAddressInfo *pInfo) {
   struct thunk_device *dev = (struct thunk_device *)device;
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_u64_entry *e = u64_find_or_ins(dev->bda_buf_cache, (uint64_t)pInfo->buffer, false);
   uint64_t cached = e ? e->val : 0;
   pthread_mutex_unlock(&dev->cache_lock);
   if (cached) return cached;
   struct { uint64_t dev, buf; } req = { dev->hdr.remote, (uint64_t)pInfo->buffer };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0031U /* GET_BDA_BUF */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
   if (rv) {
      pthread_mutex_lock(&dev->cache_lock);
      e = u64_find_or_ins(dev->bda_buf_cache, (uint64_t)pInfo->buffer, true);
      if (e) e->val = (uint64_t)rv;
      pthread_mutex_unlock(&dev->cache_lock);
   }
   return (VkDeviceAddress)rv;
}

static VKAPI_ATTR VkDeviceAddress VKAPI_CALL thunk_vkGetAccelerationStructureDeviceAddressKHR(
   VkDevice device, const VkAccelerationStructureDeviceAddressInfoKHR *pInfo) {
   struct thunk_device *dev = (struct thunk_device *)device;
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_u64_entry *e = u64_find_or_ins(dev->bda_as_cache, (uint64_t)pInfo->accelerationStructure, false);
   uint64_t cached = e ? e->val : 0;
   pthread_mutex_unlock(&dev->cache_lock);
   if (cached) return cached;
   struct { uint64_t dev, as; } req = { dev->hdr.remote, (uint64_t)pInfo->accelerationStructure };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0032U /* GET_BDA_AS */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
   if (rv) {
      pthread_mutex_lock(&dev->cache_lock);
      e = u64_find_or_ins(dev->bda_as_cache, (uint64_t)pInfo->accelerationStructure, true);
      if (e) e->val = (uint64_t)rv;
      pthread_mutex_unlock(&dev->cache_lock);
   }
   return (VkDeviceAddress)rv;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateImageView(
   VkDevice device, const VkImageViewCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkImageView *pView) {
   (void)pAllocator;
   struct thunk_device *dev = (struct thunk_device *)device;
   uint8_t stack[1024];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint64_t rdev = dev->hdr.remote;
   thunk_pack_bytes(&b, &rdev, 8);
   thunk_pack_VkImageViewCreateInfo(&b, pCreateInfo, NULL);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF0033U /* CREATE_IVIEW */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   thunk_buf_fini(&b);
   if (rc != 0 || rv != VK_SUCCESS || rl < 8) { free(rp); return rv ? (VkResult)rv : VK_ERROR_DEVICE_LOST; }
   uint64_t vh = 0; memcpy(&vh, rp, 8);
   if (rl >= 8 + sizeof(struct nvk_thunk_iview_bridge_info)) {
      struct thunk_iview_rec *ir = calloc(1, sizeof(*ir));
      ir->handle = vh;
      memcpy(&ir->info, rp + 8, sizeof(ir->info));
      pthread_mutex_lock(&dev->cache_lock);
      uint32_t bk = u64_hash(vh) & 1023U;
      ir->next = dev->iview_buckets[bk];
      dev->iview_buckets[bk] = ir;
      pthread_mutex_unlock(&dev->cache_lock);
   }
   free(rp);
   *pView = (VkImageView)vh;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroyImageView(
   VkDevice device, VkImageView imageView, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!imageView) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   pthread_mutex_lock(&dev->cache_lock);
   uint32_t bk = u64_hash((uint64_t)imageView) & 1023U;
   for (struct thunk_iview_rec **pp = &dev->iview_buckets[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->handle == (uint64_t)imageView) { struct thunk_iview_rec *d = *pp; *pp = d->next; free(d); break; }
   }
   pthread_mutex_unlock(&dev->cache_lock);
   struct { uint64_t dev, view; } req = { dev->hdr.remote, (uint64_t)imageView };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0034U /* DESTROY_IVIEW */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateSampler(
   VkDevice device, const VkSamplerCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkSampler *pSampler) {
   (void)pAllocator;
   struct thunk_device *dev = (struct thunk_device *)device;
   uint8_t stack[1024];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint64_t rdev = dev->hdr.remote;
   thunk_pack_bytes(&b, &rdev, 8);
   thunk_pack_VkSamplerCreateInfo(&b, pCreateInfo, NULL);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF0035U /* CREATE_SAMPLER */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   thunk_buf_fini(&b);
   if (rc != 0 || rv != VK_SUCCESS || rl < 8) { free(rp); return rv ? (VkResult)rv : VK_ERROR_DEVICE_LOST; }
   uint64_t sh = 0; memcpy(&sh, rp, 8);
   if (rl >= 8 + sizeof(struct nvk_thunk_sampler_bridge_info)) {
      struct thunk_sampler_rec *sr = calloc(1, sizeof(*sr));
      sr->handle = sh;
      memcpy(&sr->info, rp + 8, sizeof(sr->info));
      pthread_mutex_lock(&dev->cache_lock);
      uint32_t bk = u64_hash(sh) & 255U;
      sr->next = dev->sampler_buckets[bk];
      dev->sampler_buckets[bk] = sr;
      pthread_mutex_unlock(&dev->cache_lock);
   }
   free(rp);
   *pSampler = (VkSampler)sh;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroySampler(
   VkDevice device, VkSampler sampler, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!sampler) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   pthread_mutex_lock(&dev->cache_lock);
   uint32_t bk = u64_hash((uint64_t)sampler) & 255U;
   for (struct thunk_sampler_rec **pp = &dev->sampler_buckets[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->handle == (uint64_t)sampler) { struct thunk_sampler_rec *d = *pp; *pp = d->next; free(d); break; }
   }
   pthread_mutex_unlock(&dev->cache_lock);
   struct { uint64_t dev, smp; } req = { dev->hdr.remote, (uint64_t)sampler };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0036U /* DESTROY_SAMPLER */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
}

static void thunk_hint_bda_va(struct thunk_device *dev, uint64_t va, uint32_t weight) {
   if (!va || !dev->ring_slab)
      return;
   static _Thread_local uint64_t tl_last_mb;
   static _Thread_local uint32_t tl_cnt;
   uint64_t mb = va >> 20;
   if (mb == tl_last_mb && (++tl_cnt & 7U) != 0U)
      return;
   tl_last_mb = mb;
   struct thunk_device_ring_slot *sl = &dev->rings[NVK_VKD_CTRL_RING_SLOT];
   if (pthread_mutex_trylock(&sl->lock) != 0)
      return;
   struct nvk_vkd_bda_hint_rec h = { .va = va, .weight = weight, ._pad = 0 };
   (void)nvk_vkd_ring_write(sl->view, NVK_VKD_REC_HINT_BDA_VA, &h, sizeof(h));
   pthread_mutex_unlock(&sl->lock);
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkGetDescriptorEXT(
   VkDevice device, const VkDescriptorGetInfoEXT *pInfo, size_t dataSize, void *pDescriptor) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (!pInfo || !pDescriptor || !dev->has_bridge) {
      if (pDescriptor && dataSize) memset(pDescriptor, 0, dataSize);
      return;
   }
   switch (pInfo->type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER: {
      uint32_t word = 0;
      if (pInfo->data.pSampler && *pInfo->data.pSampler) {
         pthread_mutex_lock(&dev->cache_lock);
         struct thunk_sampler_rec *sr = sampler_find(dev, (uint64_t)*pInfo->data.pSampler);
         if (sr) word = (sr->info.desc_index[0] & 0xfffU) << 20;
         pthread_mutex_unlock(&dev->cache_lock);
      }
      if (dataSize >= 4) memcpy(pDescriptor, &word, 4);
      return;
   }
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
      uint32_t word = 0;
      const VkDescriptorImageInfo *ii = pInfo->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
         ? pInfo->data.pSampledImage : pInfo->data.pInputAttachmentImage;
      if (ii && ii->imageView) {
         pthread_mutex_lock(&dev->cache_lock);
         struct thunk_iview_rec *ir = iview_find(dev, (uint64_t)ii->imageView);
         if (ir) word = ir->info.sampled_desc_index[0] & 0xfffffU;
         pthread_mutex_unlock(&dev->cache_lock);
      }
      if (dataSize >= 4) memcpy(pDescriptor, &word, 4);
      return;
   }
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: {
      uint32_t words[3] = { 0, 0, 0 };
      uint8_t planes = 1;
      const VkDescriptorImageInfo *ii = pInfo->data.pCombinedImageSampler;
      if (ii) {
         pthread_mutex_lock(&dev->cache_lock);
         struct thunk_iview_rec *ir = ii->imageView ? iview_find(dev, (uint64_t)ii->imageView) : NULL;
         struct thunk_sampler_rec *sr = ii->sampler ? sampler_find(dev, (uint64_t)ii->sampler) : NULL;
         if (ir && ir->info.plane_count > planes) planes = ir->info.plane_count;
         if (sr && sr->info.plane_count > planes) planes = sr->info.plane_count;
         for (uint8_t p = 0; p < planes && p < 3; p++) {
            uint32_t iv = (ir && p < ir->info.plane_count) ? (ir->info.sampled_desc_index[p] & 0xfffffU) : 0U;
            uint32_t sv = 0U;
            if (sr && sr->info.plane_count > 0) {
               uint8_t sp = p < sr->info.plane_count ? p : (uint8_t)(sr->info.plane_count - 1);
               sv = sr->info.desc_index[sp] & 0xfffU;
            }
            words[p] = iv | (sv << 20);
         }
         pthread_mutex_unlock(&dev->cache_lock);
      }
      size_t copy = (size_t)planes * 4;
      if (copy > dataSize) copy = dataSize;
      memcpy(pDescriptor, words, copy);
      return;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
      uint32_t word = 0;
      if (pInfo->data.pStorageImage && pInfo->data.pStorageImage->imageView) {
         pthread_mutex_lock(&dev->cache_lock);
         struct thunk_iview_rec *ir = iview_find(dev, (uint64_t)pInfo->data.pStorageImage->imageView);
         if (ir) word = ir->info.storage_desc_index & 0xfffffU;
         pthread_mutex_unlock(&dev->cache_lock);
      }
      if (dataSize >= 4) memcpy(pDescriptor, &word, 4);
      return;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: {
      uint64_t addr = 0, range = 0;
      if (pInfo->data.pUniformBuffer && pInfo->data.pUniformBuffer->address) {
         addr = pInfo->data.pUniformBuffer->address;
         range = pInfo->data.pUniformBuffer->range;
         thunk_hint_bda_va(dev, addr, 1U);
      }
      uint64_t align_b = dev->bridge.min_cbuf_alignment ? dev->bridge.min_cbuf_alignment : 64;
      addr &= ~(align_b - 1ULL);
      range = (range + align_b - 1ULL) & ~(align_b - 1ULL);
      uint64_t out16[2] = { 0, 0 };
      if (dev->bridge.cbuf_mode == 2U) {
         out16[0] = ((addr >> 6) & ((1ULL << 51) - 1ULL)) | (((range >> 4) & ((1ULL << 13) - 1ULL)) << 51);
      } else if (dev->bridge.cbuf_mode == 1U) {
         out16[0] = ((addr >> 4) & ((1ULL << 45) - 1ULL)) | (((range >> 4) & ((1ULL << 19) - 1ULL)) << 45);
      } else {
         out16[0] = addr;
         out16[1] = range & 0xffffffffULL;
      }
      memcpy(pDescriptor, out16, dataSize < 16 ? dataSize : 16);
      return;
   }
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: {
      uint64_t addr = 0, range = 0;
      if (pInfo->data.pStorageBuffer && pInfo->data.pStorageBuffer->address) {
         addr = pInfo->data.pStorageBuffer->address;
         range = pInfo->data.pStorageBuffer->range;
         thunk_hint_bda_va(dev, addr, 2U);
      }
      uint64_t sa = dev->bridge.min_ssbo_alignment ? dev->bridge.min_ssbo_alignment : 16;
      uint64_t ba = dev->bridge.ssbo_bounds_check_alignment ? dev->bridge.ssbo_bounds_check_alignment : 4;
      addr &= ~(sa - 1ULL);
      range = (range + ba - 1ULL) & ~(ba - 1ULL);
      uint64_t out16[2] = { addr, range & 0xffffffffULL };
      memcpy(pDescriptor, out16, dataSize < 16 ? dataSize : 16);
      return;
   }
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
      uint64_t va = pInfo->data.accelerationStructure;
      if (va) thunk_hint_bda_va(dev, va, 16U);
      if (dataSize >= 8) memcpy(pDescriptor, &va, 8);
      return;
   }
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
      const VkDescriptorAddressInfoEXT *ai = (pInfo->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
         ? pInfo->data.pUniformTexelBuffer : pInfo->data.pStorageTexelBuffer;
      struct { uint64_t dev; uint32_t type; uint32_t _p; VkDescriptorAddressInfoEXT ai; } req;
      memset(&req, 0, sizeof(req));
      req.dev = dev->hdr.remote;
      req.type = (uint32_t)pInfo->type;
      if (ai) req.ai = *ai;
      req.ai.pNext = NULL;
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      if (thunk_rpc_vk_call(dev->conn, 0xFFFF0037U /* GET_DESC_TEXEL */, &req, sizeof(req), &rp, &rl, &rv) == 0 && rl >= dataSize)
         memcpy(pDescriptor, rp, dataSize);
      else
         memset(pDescriptor, 0, dataSize);
      free(rp);
      return;
   }
   default:
      memset(pDescriptor, 0, dataSize);
      return;
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateSemaphore(
   VkDevice device, const VkSemaphoreCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkSemaphore *pSemaphore) {
   (void)pAllocator;
   struct thunk_device *dev = (struct thunk_device *)device;
   uint8_t stack[512];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint64_t rdev = dev->hdr.remote;
   thunk_pack_bytes(&b, &rdev, 8);
   thunk_pack_VkSemaphoreCreateInfo(&b, pCreateInfo, NULL);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF0038U /* CREATE_SEM */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   thunk_buf_fini(&b);
   if (rc != 0 || rv != VK_SUCCESS || rl < 8) { free(rp); return rv ? (VkResult)rv : VK_ERROR_DEVICE_LOST; }
   uint64_t sh = 0; memcpy(&sh, rp, 8);
   uint32_t sem_id = UINT32_MAX;
   if (rl >= 12) memcpy(&sem_id, rp + 8, 4);
   free(rp);
   if (sem_id != UINT32_MAX) {
      struct thunk_sem_rec *sr = calloc(1, sizeof(*sr));
      sr->handle = sh; sr->is_timeline = true; sr->sem_id = sem_id;
      pthread_mutex_lock(&dev->cache_lock);
      uint32_t bk = u64_hash(sh) & 511U;
      sr->next = dev->sem_buckets[bk]; dev->sem_buckets[bk] = sr;
      pthread_mutex_unlock(&dev->cache_lock);
   }
   *pSemaphore = (VkSemaphore)sh;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroySemaphore(
   VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!semaphore) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   pthread_mutex_lock(&dev->cache_lock);
   uint32_t bk = u64_hash((uint64_t)semaphore) & 511U;
   for (struct thunk_sem_rec **pp = &dev->sem_buckets[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->handle == (uint64_t)semaphore) { struct thunk_sem_rec *d = *pp; *pp = d->next; free(d); break; }
   }
   pthread_mutex_unlock(&dev->cache_lock);
   struct { uint64_t dev, sem; } req = { dev->hdr.remote, (uint64_t)semaphore };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0039U /* DESTROY_SEM */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
}

static uint64_t sem_pool_read(struct thunk_device *dev, uint32_t sem_id) {
   return __atomic_load_n((uint64_t *)(dev->sem_pool_cpu + (size_t)sem_id * 16U), __ATOMIC_ACQUIRE);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetSemaphoreCounterValue(
   VkDevice device, VkSemaphore semaphore, uint64_t *pValue) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (dev->sem_pool_cpu) {
      pthread_mutex_lock(&dev->cache_lock);
      struct thunk_sem_rec *sr = sem_find(dev, (uint64_t)semaphore);
      uint32_t sid = sr ? sr->sem_id : UINT32_MAX;
      pthread_mutex_unlock(&dev->cache_lock);
      if (sid != UINT32_MAX && (size_t)sid * 16U + 8U <= dev->sem_pool_size) {
         *pValue = sem_pool_read(dev, sid);
         return VK_SUCCESS;
      }
   }
   struct { uint64_t dev, sem; } req = { dev->hdr.remote, (uint64_t)semaphore };
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF003AU /* GET_SEM_VAL */, &req, sizeof(req), &rp, &rl, &rv);
   if (rc == 0 && rv == VK_SUCCESS && rl >= 8) memcpy(pValue, rp, 8);
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static uint64_t thunk_now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkWaitSemaphores(
   VkDevice device, const VkSemaphoreWaitInfo *pWaitInfo, uint64_t timeout) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (pWaitInfo->semaphoreCount == 0) return VK_SUCCESS;
   if (dev->sem_pool_cpu && pWaitInfo->semaphoreCount <= 32) {
      uint32_t sids[32];
      bool all_mapped = true;
      pthread_mutex_lock(&dev->cache_lock);
      for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; i++) {
         struct thunk_sem_rec *sr = sem_find(dev, (uint64_t)pWaitInfo->pSemaphores[i]);
         if (!sr || (size_t)sr->sem_id * 16U + 8U > dev->sem_pool_size) { all_mapped = false; break; }
         sids[i] = sr->sem_id;
      }
      pthread_mutex_unlock(&dev->cache_lock);
      if (all_mapped) {
         bool any = (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT) != 0;
         uint64_t start = thunk_now_ns();
         uint64_t dl = (timeout > UINT64_MAX - start) ? UINT64_MAX : start + timeout;
         uint32_t *ep_ptr = (dev->has_bridge && dev->sem_pool_size >= dev->bridge.sem_irq_epoch_offset + 4U)
            ? (uint32_t *)(dev->sem_pool_cpu + dev->bridge.sem_irq_epoch_offset) : NULL;
         for (;;) {
            uint32_t ep = ep_ptr ? __atomic_load_n(ep_ptr, __ATOMIC_ACQUIRE) : 0U;
            bool ok = !any;
            for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; i++) {
               bool done = sem_pool_read(dev, sids[i]) >= pWaitInfo->pValues[i];
               if (any && done) return VK_SUCCESS;
               if (!any && !done) { ok = false; break; }
            }
            if (ok) return VK_SUCCESS;
            uint64_t now = thunk_now_ns();
            if (now >= dl) return VK_TIMEOUT;
            uint64_t rem = dl - now;
            if (ep_ptr) {
               uint64_t wns = rem < 2000000ULL ? rem : 2000000ULL;
               os_sync_wait_on_address_with_timeout(ep_ptr, ep, 4,
                  OS_SYNC_WAIT_ON_ADDRESS_SHARED, OS_CLOCK_MACH_ABSOLUTE_TIME, wns);
            } else {
               usleep(rem < 100000ULL ? (useconds_t)((rem + 999) / 1000) : 100);
            }
         }
      }
   }
   uint8_t stack[1024];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint64_t rdev = dev->hdr.remote;
   thunk_pack_bytes(&b, &rdev, 8);
   thunk_pack_bytes(&b, &timeout, 8);
   thunk_pack_VkSemaphoreWaitInfo(&b, pWaitInfo, NULL);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF003BU /* WAIT_SEMS */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   free(rp); thunk_buf_fini(&b);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkWaitForFences(
   VkDevice device, uint32_t fenceCount, const VkFence *pFences,
   VkBool32 waitAll, uint64_t timeout) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (fenceCount == 0) return VK_SUCCESS;
   if (!pFences) return VK_ERROR_DEVICE_LOST;
   thunk_drain_ctrl_ring(dev);

   struct { uint64_t dev; uint32_t cnt; uint32_t wait_all; uint64_t timeout; } hdr;
   uint8_t stack[512];
   size_t req_sz = sizeof(hdr) + (size_t)fenceCount * sizeof(uint64_t);
   uint8_t *req = (req_sz <= sizeof(stack)) ? stack : malloc(req_sz);
   if (!req) return VK_ERROR_OUT_OF_HOST_MEMORY;
   hdr.dev = dev->hdr.remote;
   hdr.cnt = fenceCount;
   hdr.wait_all = waitAll ? 1U : 0U;
   for (uint32_t i = 0; i < fenceCount; i++) {
      uint64_t fh = (uint64_t)pFences[i];
      memcpy(req + sizeof(hdr) + (size_t)i * 8U, &fh, 8U);
   }

   if (timeout == 0) {
      hdr.timeout = 0;
      memcpy(req, &hdr, sizeof(hdr));
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF003CU /* WAIT_FENCES */, req, (uint32_t)req_sz, &rp, &rl, &rv);
      free(rp);
      if (req != stack) free(req);
      return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
   }

   uint64_t start = thunk_now_ns();
   uint64_t deadline = (timeout > UINT64_MAX - start) ? UINT64_MAX : start + timeout;
   VkResult res = VK_TIMEOUT;
   for (;;) {
      uint64_t now = thunk_now_ns();
      uint64_t rem = (now < deadline) ? (deadline - now) : 0;
      hdr.timeout = rem < 500000ULL ? rem : 500000ULL;
      memcpy(req, &hdr, sizeof(hdr));
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF003CU /* WAIT_FENCES */, req, (uint32_t)req_sz, &rp, &rl, &rv);
      free(rp);
      if (rc != 0) { res = VK_ERROR_DEVICE_LOST; break; }
      res = (VkResult)rv;
      if (res != VK_TIMEOUT) break;
      if (thunk_now_ns() >= deadline) break;
      usleep(50);
   }
   if (req != stack) free(req);
   return res;
}

/* ============================================================================
 * Cross-Process Zero-Copy CAMetalLayer WSI (and VK_KHR_display passthrough)
 * ============================================================================ */
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateMetalSurfaceEXT(
   VkInstance instance, const VkMetalSurfaceCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkSurfaceKHR *pSurface) {
   (void)instance; (void)pAllocator;
   struct thunk_surface *sf = calloc(1, sizeof(*sf));
   if (!sf) return VK_ERROR_OUT_OF_HOST_MEMORY;
   sf->magic = THUNK_SURFACE_MAGIC;
   sf->is_display = false;
   sf->ca_metal_layer = pCreateInfo->pLayer;
   *pSurface = (VkSurfaceKHR)(uintptr_t)sf;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroySurfaceKHR(
   VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!surface) return;
   struct thunk_surface *sf = (struct thunk_surface *)(uintptr_t)surface;
   if (sf->magic == THUNK_SURFACE_MAGIC) {
      if (sf->is_display) {
         struct thunk_instance *in = (struct thunk_instance *)instance;
         struct { uint64_t inst, surf; } req = { in->hdr.remote, sf->remote_surface };
         uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
         thunk_rpc_vk_call(in->conn, 0xFFFF0040U /* DESTROY_DISPLAY_SURF */, &req, sizeof(req), &rp, &rl, &rv);
         free(rp);
      }
      sf->magic = 0;
      free(sf);
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetPhysicalDeviceSurfaceSupportKHR(
   VkPhysicalDevice pd, uint32_t qfi, VkSurfaceKHR surface, VkBool32 *pSupported) {
   (void)pd; (void)qfi; (void)surface;
   *pSupported = VK_TRUE;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
   VkPhysicalDevice pd, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR *pCaps) {
   (void)pd;
   struct thunk_surface *sf = (struct thunk_surface *)(uintptr_t)surface;
   memset(pCaps, 0, sizeof(*pCaps));
   uint32_t w = 1920, h = 1080;
   if (sf && sf->magic == THUNK_SURFACE_MAGIC && !sf->is_display)
      nvk_thunk_metal_layer_size(sf->ca_metal_layer, &w, &h);
   if (w == 0) w = UINT32_MAX;
   if (h == 0) h = UINT32_MAX;
   pCaps->minImageCount = 3;
   pCaps->maxImageCount = NVK_VKD_WSI_MAX_IMAGES;
   pCaps->currentExtent = (VkExtent2D){ w, h };
   pCaps->minImageExtent = (VkExtent2D){ 1, 1 };
   pCaps->maxImageExtent = (VkExtent2D){ 16384, 16384 };
   pCaps->maxImageArrayLayers = 1;
   pCaps->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   pCaps->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   pCaps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
   pCaps->supportedUsageFlags = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateDebugUtilsMessengerEXT(
   VkInstance instance, const VkDebugUtilsMessengerCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkDebugUtilsMessengerEXT *pMessenger) {
   (void)instance; (void)pCreateInfo; (void)pAllocator;
   if (pMessenger) *pMessenger = (VkDebugUtilsMessengerEXT)(uintptr_t)0xDEBC0001ULL;
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroyDebugUtilsMessengerEXT(
   VkInstance instance, VkDebugUtilsMessengerEXT messenger,
   const VkAllocationCallbacks *pAllocator) {
   (void)instance; (void)messenger; (void)pAllocator;
}
static VKAPI_ATTR void VKAPI_CALL thunk_vkSubmitDebugUtilsMessageEXT(
   VkInstance instance, VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
   VkDebugUtilsMessageTypeFlagsEXT messageTypes,
   const VkDebugUtilsMessengerCallbackDataEXT *pCallbackData) {
   (void)instance; (void)messageSeverity; (void)messageTypes; (void)pCallbackData;
}
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetBufferOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkBufferCaptureDescriptorDataInfoEXT *pInfo, void *pData) {
   if (!pInfo || !pData) return VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS;
   VkBufferDeviceAddressInfo ai = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = pInfo->buffer,
   };
   uint64_t addr = (uint64_t)thunk_vkGetBufferDeviceAddress(device, &ai);
   memcpy(pData, &addr, sizeof(addr));
   return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetImageOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkImageCaptureDescriptorDataInfoEXT *pInfo, void *pData) {
   (void)device; (void)pInfo; (void)pData;
   return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetImageViewOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkImageViewCaptureDescriptorDataInfoEXT *pInfo, void *pData) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (!pInfo || !pData) return VK_ERROR_INITIALIZATION_FAILED;
   struct { uint32_t w[3]; } cap = {{ 0, 0, 0 }};
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_iview_rec *ir = iview_find(dev, (uint64_t)pInfo->imageView);
   if (ir) {
      if (ir->info.plane_count <= 1) {
         cap.w[0] = ir->info.sampled_desc_index[0];
         cap.w[1] = ir->info.storage_desc_index;
      } else {
         for (uint8_t p = 0; p < ir->info.plane_count && p < 3; p++)
            cap.w[p] = ir->info.sampled_desc_index[p];
      }
   }
   pthread_mutex_unlock(&dev->cache_lock);
   memcpy(pData, &cap, sizeof(cap));
   return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetSamplerOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkSamplerCaptureDescriptorDataInfoEXT *pInfo, void *pData) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (!pInfo || !pData) return VK_ERROR_INITIALIZATION_FAILED;
   struct { uint32_t w[3]; } cap = {{ 0, 0, 0 }};
   pthread_mutex_lock(&dev->cache_lock);
   struct thunk_sampler_rec *sr = sampler_find(dev, (uint64_t)pInfo->sampler);
   if (sr) {
      for (uint8_t p = 0; p < sr->info.plane_count && p < 3; p++)
         cap.w[p] = sr->info.desc_index[p];
   }
   pthread_mutex_unlock(&dev->cache_lock);
   memcpy(pData, &cap, sizeof(cap));
   return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT(
   VkDevice device, const VkAccelerationStructureCaptureDescriptorDataInfoEXT *pInfo, void *pData) {
   (void)device; (void)pInfo; (void)pData;
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetPhysicalDeviceSurfaceCapabilities2KHR(
   VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR *pInfo, VkSurfaceCapabilities2KHR *pCaps) {
   VkResult res = thunk_vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, pInfo->surface, &pCaps->surfaceCapabilities);
   if (res != VK_SUCCESS) return res;
   VkPresentModeKHR req_mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
   for (const VkBaseInStructure *in = (const VkBaseInStructure *)pInfo->pNext; in; in = in->pNext) {
      if (in->sType == VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_EXT)
         req_mode = ((const VkSurfacePresentModeEXT *)in)->presentMode;
   }
   for (VkBaseOutStructure *out = (VkBaseOutStructure *)pCaps->pNext; out; out = out->pNext) {
      if (out->sType == VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_EXT) {
         VkSurfacePresentModeCompatibilityEXT *pmc = (VkSurfacePresentModeCompatibilityEXT *)out;
         static const VkPresentModeKHR k_compat[] = {
            VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR,
         };
         (void)req_mode;
         if (!pmc->pPresentModes) {
            pmc->presentModeCount = 3;
         } else {
            uint32_t c = pmc->presentModeCount < 3 ? pmc->presentModeCount : 3;
            memcpy(pmc->pPresentModes, k_compat, c * sizeof(VkPresentModeKHR));
            pmc->presentModeCount = c;
         }
      } else if (out->sType == VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_EXT) {
         VkSurfacePresentScalingCapabilitiesEXT *psc = (VkSurfacePresentScalingCapabilitiesEXT *)out;
         psc->supportedPresentScaling = 0;
         psc->supportedPresentGravityX = 0;
         psc->supportedPresentGravityY = 0;
         psc->minScaledImageExtent = pCaps->surfaceCapabilities.minImageExtent;
         psc->maxScaledImageExtent = pCaps->surfaceCapabilities.maxImageExtent;
      } else if (out->sType == VK_STRUCTURE_TYPE_SHARED_PRESENT_SURFACE_CAPABILITIES_KHR) {
         ((VkSharedPresentSurfaceCapabilitiesKHR *)out)->sharedPresentSupportedUsageFlags =
            pCaps->surfaceCapabilities.supportedUsageFlags;
      }
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetPhysicalDeviceSurfaceFormatsKHR(
   VkPhysicalDevice pd, VkSurfaceKHR surface, uint32_t *pCount, VkSurfaceFormatKHR *pFormats) {
   (void)pd; (void)surface;
   static const VkSurfaceFormatKHR k_fmts[] = {
      { VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
      { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
      { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT },
      { VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT },
   };
   const uint32_t n = (uint32_t)(sizeof(k_fmts) / sizeof(k_fmts[0]));
   if (!pFormats) { *pCount = n; return VK_SUCCESS; }
   uint32_t c = *pCount < n ? *pCount : n;
   memcpy(pFormats, k_fmts, c * sizeof(VkSurfaceFormatKHR));
   *pCount = c;
   return c < n ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetPhysicalDeviceSurfaceFormats2KHR(
   VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR *pInfo, uint32_t *pCount, VkSurfaceFormat2KHR *pFormats) {
   if (!pFormats) return thunk_vkGetPhysicalDeviceSurfaceFormatsKHR(pd, pInfo->surface, pCount, NULL);
   VkSurfaceFormatKHR tmp[16];
   uint32_t n = *pCount < 16 ? *pCount : 16;
   VkResult res = thunk_vkGetPhysicalDeviceSurfaceFormatsKHR(pd, pInfo->surface, &n, tmp);
   for (uint32_t i = 0; i < n; i++) pFormats[i].surfaceFormat = tmp[i];
   *pCount = n;
   return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetPhysicalDeviceSurfacePresentModesKHR(
   VkPhysicalDevice pd, VkSurfaceKHR surface, uint32_t *pCount, VkPresentModeKHR *pModes) {
   (void)pd; (void)surface;
   static const VkPresentModeKHR k_modes[] = {
      VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR,
   };
   const uint32_t n = 3;
   if (!pModes) { *pCount = n; return VK_SUCCESS; }
   uint32_t c = *pCount < n ? *pCount : n;
   memcpy(pModes, k_modes, c * sizeof(VkPresentModeKHR));
   *pCount = c;
   return c < n ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetPhysicalDeviceSurfacePresentModes2EXT(
   VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR *pSurfaceInfo,
   uint32_t *pPresentModeCount, VkPresentModeKHR *pPresentModes) {
   return thunk_vkGetPhysicalDeviceSurfacePresentModesKHR(
      pd, pSurfaceInfo ? pSurfaceInfo->surface : VK_NULL_HANDLE, pPresentModeCount, pPresentModes);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateSwapchainKHR(
   VkDevice device, const VkSwapchainCreateInfoKHR *pCI,
   const VkAllocationCallbacks *pAllocator, VkSwapchainKHR *pSwapchain) {
   (void)pAllocator;
   struct thunk_device *dev = (struct thunk_device *)device;
   struct thunk_surface *sf = (struct thunk_surface *)(uintptr_t)pCI->surface;
   if (!sf || sf->magic != THUNK_SURFACE_MAGIC) return VK_ERROR_SURFACE_LOST_KHR;

   if (!sf->is_display) {
      bool imm = pCI->presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR ||
                 pCI->presentMode == VK_PRESENT_MODE_MAILBOX_KHR;
      VkResult lr = nvk_thunk_metal_layer_configure(sf->ca_metal_layer,
         pCI->imageExtent.width, pCI->imageExtent.height, pCI->minImageCount,
         pCI->imageFormat, pCI->imageColorSpace,
         (pCI->compositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) != 0, imm);
      if (lr != VK_SUCCESS) return lr;
   }

   struct nvk_vkd_wsi_create_req req = {
      .device = dev->hdr.remote,
      .width = pCI->imageExtent.width,
      .height = pCI->imageExtent.height,
      .min_image_count = pCI->minImageCount < 3 ? 3 : pCI->minImageCount,
      .format = (uint32_t)pCI->imageFormat,
      .color_space = (uint32_t)pCI->imageColorSpace,
      .image_usage = (uint32_t)pCI->imageUsage,
      .present_mode = (uint32_t)pCI->presentMode,
      .composite_alpha = (uint32_t)pCI->compositeAlpha,
      .image_sharing_mode = (uint32_t)pCI->imageSharingMode,
      .swapchain_flags = (uint32_t)pCI->flags,
   };
   void *rp = NULL; uint32_t rl = 0;
   if (thunk_rpc_raw(dev->conn, NVK_VKD_OP_WSI_CREATE_SWAPCHAIN, &req, sizeof(req), &rp, &rl, NULL) != 0 ||
       rl != sizeof(struct nvk_vkd_wsi_create_resp)) {
      free(rp);
      return VK_ERROR_INITIALIZATION_FAILED;
   }
   struct nvk_vkd_wsi_create_resp *resp = (struct nvk_vkd_wsi_create_resp *)rp;
   if (resp->vk_result != VK_SUCCESS) {
      VkResult err = (VkResult)resp->vk_result;
      free(rp);
      return err;
   }

   struct thunk_swapchain *sc = calloc(1, sizeof(*sc));
   sc->magic = THUNK_SWAPCHAIN_MAGIC;
   sc->is_display = sf->is_display;
   sc->remote_swapchain = resp->swapchain_id;
   sc->surface = sf;
   sc->dev = dev;
   sc->width = pCI->imageExtent.width;
   sc->height = pCI->imageExtent.height;
   sc->row_pitch = resp->row_pitch;
   sc->image_count = resp->image_count;
   sc->present_sem = resp->present_sem;
   sc->present_sem_id = resp->present_sem_id;
   sc->staging_size = resp->staging_size;
   sc->packed_422 = (resp->wsi_flags & NVK_VKD_WSI_FLAG_PACK_422) != 0U;
   sc->is_srgb = (resp->wsi_flags & NVK_VKD_WSI_FLAG_SRGB) != 0U;
   if (!sf->is_display)
      sc->mtl = nvk_thunk_metal_ctx_create(sf->ca_metal_layer);
   for (uint32_t i = 0; i < resp->image_count && i < NVK_VKD_WSI_MAX_IMAGES; i++) {
      sc->images[i] = resp->images[i];
      sc->staging_mems[i] = resp->staging_mems[i];
      if (!sf->is_display && resp->staging_mems[i]) {
         void *cpu = NULL;
         if (thunk_map_memory_impl(dev, (VkDeviceMemory)resp->staging_mems[i], 0, resp->staging_size, NULL, &cpu) == VK_SUCCESS) {
            sc->staging_cpus[i] = cpu;
            if (sc->mtl)
               sc->mtl_bufs[i] = nvk_thunk_metal_create_buffer(sc->mtl, cpu, sc->height, sc->row_pitch);
         }
      }
   }
   free(rp);
   *pSwapchain = (VkSwapchainKHR)(uintptr_t)sc;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroySwapchainKHR(
   VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!swapchain) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   for (uint32_t i = 0; i < sc->image_count; i++) {
      if (sc->mtl_bufs[i]) nvk_thunk_metal_destroy_buffer(sc->mtl_bufs[i]);
      if (sc->staging_mems[i]) {
         thunk_unmap_memory_impl(dev, (VkDeviceMemory)sc->staging_mems[i], false);
         thunk_forget_memory_rec(dev, sc->staging_mems[i]);
      }
   }
   if (sc->mtl) nvk_thunk_metal_ctx_destroy(sc->mtl);
   struct nvk_vkd_wsi_destroy_req req = { dev->hdr.remote, sc->remote_swapchain };
   thunk_rpc_raw(dev->conn, NVK_VKD_OP_WSI_DESTROY_SWAPCHAIN, &req, sizeof(req), NULL, NULL, NULL);
   sc->magic = 0;
   free(sc);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetSwapchainImagesKHR(
   VkDevice device, VkSwapchainKHR swapchain, uint32_t *pCount, VkImage *pImages) {
   (void)device;
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   if (!pImages) { *pCount = sc->image_count; return VK_SUCCESS; }
   uint32_t n = *pCount < sc->image_count ? *pCount : sc->image_count;
   for (uint32_t i = 0; i < n; i++) pImages[i] = (VkImage)sc->images[i];
   *pCount = n;
   return n < sc->image_count ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkAcquireNextImageKHR(
   VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
   VkSemaphore semaphore, VkFence fence, uint32_t *pImageIndex) {
   struct thunk_device *dev = (struct thunk_device *)device;
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   struct nvk_vkd_wsi_acquire_req req = { dev->hdr.remote, sc->remote_swapchain, timeout, (uint64_t)semaphore, (uint64_t)fence };
   void *rp = NULL; uint32_t rl = 0;
   if (thunk_rpc_raw(dev->conn, NVK_VKD_OP_WSI_ACQUIRE, &req, sizeof(req), &rp, &rl, NULL) != 0 ||
       rl != sizeof(struct nvk_vkd_wsi_acquire_resp)) {
      free(rp);
      return VK_ERROR_DEVICE_LOST;
   }
   struct nvk_vkd_wsi_acquire_resp *resp = (struct nvk_vkd_wsi_acquire_resp *)rp;
   *pImageIndex = resp->image_index;
   VkResult vr = (VkResult)resp->vk_result;
   free(rp);
   return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkAcquireNextImage2KHR(
   VkDevice device, const VkAcquireNextImageInfoKHR *pInfo, uint32_t *pImageIndex) {
   return thunk_vkAcquireNextImageKHR(device, pInfo->swapchain, pInfo->timeout,
                                      pInfo->semaphore, pInfo->fence, pImageIndex);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkQueuePresentKHR(
   VkQueue queue, const VkPresentInfoKHR *pPresentInfo) {
   struct thunk_queue *q = (struct thunk_queue *)queue;
   thunk_drain_ctrl_ring(q->dev);
   const VkSwapchainPresentFenceInfoEXT *pfi = NULL;
   for (const VkBaseInStructure *in = (const VkBaseInStructure *)pPresentInfo->pNext; in; in = in->pNext) {
      if (in->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
         pfi = (const VkSwapchainPresentFenceInfoEXT *)in;
         break;
      }
   }
   VkResult overall = VK_SUCCESS;
   for (uint32_t i = 0; i < pPresentInfo->swapchainCount; i++) {
      struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)pPresentInfo->pSwapchains[i];
      uint32_t img_idx = pPresentInfo->pImageIndices[i];
      uint32_t wcnt = (i == 0) ? pPresentInfo->waitSemaphoreCount : 0;
      size_t req_sz = sizeof(struct nvk_vkd_wsi_present_req) + (size_t)wcnt * 8;
      uint8_t *req = malloc(req_sz);
      struct nvk_vkd_wsi_present_req *pr = (struct nvk_vkd_wsi_present_req *)req;
      pr->device = q->dev->hdr.remote;
      pr->queue = q->hdr.remote;
      pr->swapchain_id = sc->remote_swapchain;
      pr->image_index = img_idx;
      pr->wait_sem_count = wcnt;
      pr->present_fence = (pfi && pfi->pFences && i < pfi->swapchainCount) ? (uint64_t)pfi->pFences[i] : 0;
      for (uint32_t w = 0; w < wcnt; w++) {
         uint64_t sh = (uint64_t)pPresentInfo->pWaitSemaphores[w];
         memcpy(req + sizeof(*pr) + w * 8, &sh, 8);
      }
      void *rp = NULL; uint32_t rl = 0;
      int rc = thunk_rpc_raw(q->dev->conn, NVK_VKD_OP_WSI_PRESENT, req, (uint32_t)req_sz, &rp, &rl, NULL);
      free(req);
      VkResult res = VK_ERROR_DEVICE_LOST;
      uint64_t seq = 0;
      if (rc == 0 && rl == sizeof(struct nvk_vkd_wsi_present_resp)) {
         struct nvk_vkd_wsi_present_resp *resp = (struct nvk_vkd_wsi_present_resp *)rp;
         res = (VkResult)resp->vk_result;
         seq = resp->present_seq;
      }
      free(rp);
      if (res == VK_SUCCESS && !sc->is_display && sc->mtl && img_idx < sc->image_count && sc->staging_cpus[img_idx]) {
         /* Wait for GPU copy completion if timeline sem is mapped */
         if (seq > 0 && q->dev->sem_pool_cpu && sc->present_sem_id != UINT32_MAX &&
             (size_t)sc->present_sem_id * 16U + 8U <= q->dev->sem_pool_size) {
            uint64_t dl = thunk_now_ns() + 2000000000ULL;
            while (sem_pool_read(q->dev, sc->present_sem_id) < seq && thunk_now_ns() < dl)
               nvk_vkd_cpu_pause();
         }
         nvk_thunk_metal_blit_and_present_ex(sc->mtl, sc->staging_cpus[img_idx], sc->mtl_bufs[img_idx],
                                             sc->width, sc->height, sc->row_pitch,
                                             sc->packed_422, sc->is_srgb);
      }
      if (pPresentInfo->pResults) pPresentInfo->pResults[i] = res;
      if (res != VK_SUCCESS && overall == VK_SUCCESS) overall = res;
   }
   return overall;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkReleaseSwapchainImagesEXT(
   VkDevice d, const VkReleaseSwapchainImagesInfoEXT *p) { (void)d; (void)p; return VK_SUCCESS; }
static VKAPI_ATTR void VKAPI_CALL thunk_vkSetHdrMetadataEXT(
   VkDevice d, uint32_t cnt, const VkSwapchainKHR *scs, const VkHdrMetadataEXT *m) {
   (void)d;
   for (uint32_t i = 0; i < cnt; i++) {
      struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)scs[i];
      if (sc && sc->surface && !sc->is_display)
         nvk_thunk_metal_set_hdr_metadata(sc->surface->ca_metal_layer, &m[i]);
   }
}
static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkGetSwapchainStatusKHR(VkDevice d, VkSwapchainKHR sc) {
   (void)d; (void)sc; return VK_SUCCESS;
}

/* ============================================================================
 * ICD Lookup & Exports
 * ============================================================================ */
static PFN_vkVoidFunction thunk_lookup_proc(const char *name);

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL thunk_vkGetDeviceProcAddr(
   VkDevice device, const char *pName) {
   (void)device;
   return thunk_lookup_proc(pName);
}

static PFN_vkVoidFunction thunk_lookup_proc(const char *name) {
   if (!name) return NULL;
#define MAP(n) if (strcmp(name, #n) == 0) return (PFN_vkVoidFunction)thunk_##n
#define MAP_ALIAS(n, t) if (strcmp(name, #n) == 0) return (PFN_vkVoidFunction)thunk_##t
   MAP(vkEnumerateInstanceVersion);
   MAP(vkEnumerateInstanceLayerProperties);
   MAP(vkEnumerateInstanceExtensionProperties);
   MAP(vkCreateInstance);
   MAP(vkDestroyInstance);
   MAP(vkEnumeratePhysicalDevices);
   MAP(vkEnumeratePhysicalDeviceGroups);
   MAP_ALIAS(vkEnumeratePhysicalDeviceGroupsKHR, vkEnumeratePhysicalDeviceGroups);
   MAP(vkEnumerateDeviceExtensionProperties);
   MAP(vkEnumerateDeviceLayerProperties);
   MAP(vkCreateDevice);
   MAP(vkDestroyDevice);
   MAP(vkGetDeviceQueue);
   MAP(vkGetDeviceQueue2);
   MAP(vkCreateCommandPool);
   MAP(vkDestroyCommandPool);
   MAP(vkResetCommandPool);
   MAP(vkAllocateCommandBuffers);
   MAP(vkFreeCommandBuffers);
   MAP(vkEndCommandBuffer);
   MAP(vkResetCommandBuffer);
   MAP(vkAllocateMemory);
   MAP(vkFreeMemory);
   MAP(vkMapMemory);
   MAP(vkUnmapMemory);
   MAP(vkMapMemory2);
   MAP_ALIAS(vkMapMemory2KHR, vkMapMemory2);
   MAP(vkUnmapMemory2);
   MAP_ALIAS(vkUnmapMemory2KHR, vkUnmapMemory2);
   MAP(vkQueueSubmit);
   MAP(vkQueueSubmit2);
   MAP_ALIAS(vkQueueSubmit2KHR, vkQueueSubmit2);
   MAP(vkQueueWaitIdle);
   MAP(vkDeviceWaitIdle);
   MAP(vkBindBufferMemory);
   MAP(vkBindBufferMemory2);
   MAP_ALIAS(vkBindBufferMemory2KHR, vkBindBufferMemory2);
   MAP(vkGetBufferDeviceAddress);
   MAP_ALIAS(vkGetBufferDeviceAddressKHR, vkGetBufferDeviceAddress);
   MAP_ALIAS(vkGetBufferDeviceAddressEXT, vkGetBufferDeviceAddress);
   MAP(vkGetAccelerationStructureDeviceAddressKHR);
   MAP(vkCreateImageView);
   MAP(vkDestroyImageView);
   MAP(vkCreateSampler);
   MAP(vkDestroySampler);
   MAP(vkCreateSemaphore);
   MAP(vkDestroySemaphore);
   MAP(vkGetSemaphoreCounterValue);
   MAP_ALIAS(vkGetSemaphoreCounterValueKHR, vkGetSemaphoreCounterValue);
   MAP(vkWaitSemaphores);
   MAP_ALIAS(vkWaitSemaphoresKHR, vkWaitSemaphores);
   MAP(vkWaitForFences);
   MAP(vkGetDescriptorEXT);
   MAP(vkCreateDebugUtilsMessengerEXT);
   MAP(vkDestroyDebugUtilsMessengerEXT);
   MAP(vkSubmitDebugUtilsMessageEXT);
   MAP(vkGetBufferOpaqueCaptureDescriptorDataEXT);
   MAP(vkGetImageOpaqueCaptureDescriptorDataEXT);
   MAP(vkGetImageViewOpaqueCaptureDescriptorDataEXT);
   MAP(vkGetSamplerOpaqueCaptureDescriptorDataEXT);
   MAP(vkGetAccelerationStructureOpaqueCaptureDescriptorDataEXT);
   MAP(vkCreateMetalSurfaceEXT);
   MAP(vkDestroySurfaceKHR);
   MAP(vkGetPhysicalDeviceSurfaceSupportKHR);
   MAP(vkGetPhysicalDeviceSurfaceCapabilitiesKHR);
   MAP(vkGetPhysicalDeviceSurfaceCapabilities2KHR);
   MAP_ALIAS(vkGetPhysicalDeviceSurfaceCapabilities2EXT, vkGetPhysicalDeviceSurfaceCapabilities2KHR);
   MAP(vkGetPhysicalDeviceSurfaceFormatsKHR);
   MAP(vkGetPhysicalDeviceSurfaceFormats2KHR);
   MAP(vkGetPhysicalDeviceSurfacePresentModesKHR);
   MAP(vkGetPhysicalDeviceSurfacePresentModes2EXT);
   MAP(vkCreateSwapchainKHR);
   MAP(vkDestroySwapchainKHR);
   MAP(vkGetSwapchainImagesKHR);
   MAP(vkAcquireNextImageKHR);
   MAP(vkAcquireNextImage2KHR);
   MAP(vkQueuePresentKHR);
   MAP(vkReleaseSwapchainImagesEXT);
   MAP_ALIAS(vkReleaseSwapchainImagesKHR, vkReleaseSwapchainImagesEXT);
   MAP(vkSetHdrMetadataEXT);
   MAP(vkGetSwapchainStatusKHR);
#undef MAP
#undef MAP_ALIAS
   if (strcmp(name, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)vk_icdGetInstanceProcAddr;
   if (strcmp(name, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)thunk_vkGetDeviceProcAddr;
   return thunk_gen_lookup_proc(name);
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pSupportedVersion) {
   if (*pSupportedVersion > 5) *pSupportedVersion = 5;
   return VK_SUCCESS;
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName) {
   (void)instance;
   return thunk_lookup_proc(pName);
}

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetPhysicalDeviceProcAddr(VkInstance instance, const char *pName) {
   (void)instance;
   return thunk_lookup_proc(pName);
}
