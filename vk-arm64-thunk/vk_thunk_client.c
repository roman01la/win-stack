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
#include <os/lock.h>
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
      "VK_EXT_shader_object",
      "VK_KHR_pipeline_binary",
      "VK_KHR_optical_flow",
      "VK_NV_optical_flow",
      "VK_EXT_opacity_micromap",
      "VK_KHR_device_address_commands",
      "VK_EXT_host_image_copy",
      "VK_EXT_external_memory_host",
      "VK_EXT_present_timing",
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

   /* Optional direct shared-memory VM RPC bridge (bypasses AF_UNIX hop for nvidia-linux!) */
   uint8_t        *direct_ctrl;
   uint64_t        direct_ctrl_size;
   uint32_t        direct_num_chans;
   uint32_t        direct_chan_off;
   uint32_t        direct_chan_stride;
   uint32_t        direct_max_pay;
   int             wake_sock;
   os_unfair_lock  wake_lock;
   bool            is_helper_exe;
   uint32_t        helper_pres_cnt;
   uint32_t        helper_sub_cnt;
   uint64_t        helper_last_throttle_ns;
};

struct thunk_instance {
   struct thunk_disp_hdr hdr;
   struct thunk_conn    *conn;
   uint32_t              pdev_count;
   struct thunk_physdev *pdevs;
};

struct thunk_physdev {
   struct thunk_disp_hdr                     hdr;
   struct thunk_instance                    *inst;
   pthread_mutex_t                           mem_props_lock;
   bool                                      mem_props_valid;
   bool                                      mem_budget_valid;
   uint64_t                                  mem_budget_ts_ns;
   VkPhysicalDeviceMemoryProperties          mem_props_cached;
   VkPhysicalDeviceMemoryBudgetPropertiesEXT mem_budget_cached;
   int32_t                                   synth_bar1_type;
   int32_t                                   synth_bar1_backing_type;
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
   uint32_t                  last_q_idx;
   uint64_t                  last_q_seq;
   bool                      multi_q;
   struct thunk_cmdpool_rec *next;
};

struct thunk_img_req_rec {
   uint64_t                  handle;
   VkMemoryRequirements      reqs;
   struct thunk_img_req_rec *next;
};

struct thunk_device {
   struct thunk_disp_hdr              hdr;
   struct thunk_physdev              *pd;
   struct thunk_conn                 *conn;
   struct nvk_thunk_dev_bridge_info   bridge;
   bool                               has_bridge;

   /* Shared 64 MB ring slab: 7 cmd rings (0..6) + 1 one-way submit dispatch ring (7) + 8 ctrl rings (8..15) */
#define THUNK_CMD_RING_SLOTS    7U
#define THUNK_SUBMIT_RING_SLOT  7U
#define THUNK_CTRL_RING_FIRST   8U
#define THUNK_CTRL_RING_COUNT   8U
   int                                ring_fd;
   uint8_t                           *ring_slab;
   uint64_t                           ring_slab_size;
   uint32_t                           promo_epoch_seen;
   struct thunk_device_ring_slot {
      struct nvk_vkd_ring_view view;
      os_unfair_lock           lock;
      uint32_t                 pool_refs;
   } rings[NVK_VKD_TOTAL_RING_SLOTS];
   uint32_t                           next_pool_slot;
   uint32_t                           next_ctrl_slot;

   /* Shared hardware timeline semaphore pool (optional, zero-IPC waits) */
   int                                sem_pool_fd;
   uint8_t                           *sem_pool_cpu;
   uint64_t                           sem_pool_size;
   uint32_t                           sem_irq_epoch_off;
   bool                               sem_pool_is_direct;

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
   struct thunk_img_req_rec          *img_req_buckets[512];
   uint32_t                           pending_img_binds;
   struct thunk_cmdpool_rec          *pool_buckets[128];
   struct thunk_cmdbuf               *cmdbufs_head;
   uint32_t                           q_cnt;
   uint64_t                           q_handles[32];
   uint64_t                           q_enq_seq[32];
};

struct thunk_queue {
   struct thunk_disp_hdr hdr;
   struct thunk_device  *dev;
   uint32_t              family_index;
   uint32_t              queue_index;
   uint32_t              q_idx;
};

struct thunk_cmdbuf {
   struct thunk_disp_hdr hdr;
   struct thunk_device  *dev;
   uint64_t              pool_handle;
   uint32_t              ring_slot;
   uint32_t              last_q_idx;
   uint64_t              last_q_seq;
   bool                  multi_q;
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
   uint32_t                    packed_mode;
   bool                        is_srgb;
   uint32_t                    next_idx;
   pthread_mutex_t             present_lock;
   pthread_cond_t              present_cond;
   uint64_t                    completed_present_id;
   bool                        latency_enabled;
   VkLatencySleepModeInfoNV    sleep_mode;
   uint64_t                    last_sleep_ns;
   VkLatencyTimingsFrameReportNV latency_reports[64];
   uint32_t                    latency_count;
   uint64_t                    fg_sim_starts;
   uint64_t                    fg_oob_presents;
   uint64_t                    prev_fg_sim_starts;
   uint64_t                    prev_fg_oob_presents;
   uint64_t                    fg_base_seq;
   uint32_t                    fg_sim_hold;
   uint32_t                    fg_oob_hold;
};
#define THUNK_SWAPCHAIN_MAGIC 0x5448535743484E31ULL

/* Helpers expected by generated code */
static void thunk_flush_cmd_tape(struct thunk_cmdbuf *cb);
static inline void *thunk_tape_alloc_direct(struct thunk_cmdbuf *cb, uint32_t op, uint32_t len);
static void thunk_send_cmd_ring(struct thunk_cmdbuf *cb, uint32_t op, const void *data, uint32_t len);
static void thunk_drain_cmd_ring(struct thunk_cmdbuf *cb);
static void thunk_send_ctrl_ring(struct thunk_device *dev, uint32_t op, const void *data, uint32_t len);
static void thunk_drain_ctrl_ring(struct thunk_device *dev);
static void thunk_drain_all_cmd_rings(struct thunk_device *dev);
static inline void thunk_drain_submit_ring(struct thunk_device *dev);
static int  thunk_rpc_vk_call(struct thunk_conn *conn, uint32_t op, const void *req, uint32_t req_len,
                              uint8_t **out_resp, uint32_t *out_resp_len, int64_t *out_ret_val);
static void thunk_cache_buffer_create(struct thunk_device *dev, VkBuffer buf, const VkBufferCreateInfo *ci);
static void thunk_cache_buffer_destroy(struct thunk_device *dev, VkBuffer buf);
static void thunk_cache_image_destroy(struct thunk_device *dev, VkImage img);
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
      } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR) {
         ((VkPhysicalDevicePresentIdFeaturesKHR *)n)->presentId = VK_TRUE;
      } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR) {
         ((VkPhysicalDevicePresentWaitFeaturesKHR *)n)->presentWait = VK_TRUE;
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
   c->wake_sock = -1;
   c->wake_lock = OS_UNFAIR_LOCK_INIT;

   /* Notify daemon of game executable for automatic per-game shader cache selection */
   {
      int mib[3] = { CTL_KERN, KERN_PROCARGS2, getpid() };
      size_t sz = 0;
      if (sysctl(mib, 3, NULL, &sz, NULL, 0) == 0 && sz > 4 && sz <= 65536) {
         char *pbuf = malloc(sz);
         if (pbuf && sysctl(mib, 3, pbuf, &sz, NULL, 0) == 0) {
            int argc = 0;
            memcpy(&argc, pbuf, sizeof(argc));
            char *p = pbuf + sizeof(argc);
            char *end = pbuf + sz;
            while (p < end && *p) p++; /* skip exec_path */
            while (p < end && !*p) p++;
            for (int ai = 0; ai < argc && p < end; ai++) {
               size_t al = strnlen(p, (size_t)(end - p));
               if (al > 4 && strcasecmp(p + al - 4, ".exe") == 0 && al < 1024) {
                  const char *slash1 = strrchr(p, '/');
                  const char *slash2 = strrchr(p, '\\');
                  const char *base = slash1 > slash2 ? (slash1 + 1) : (slash2 ? (slash2 + 1) : p);
                  static const char *const k_helpers[] = {
                     "steam.exe", "steamwebhelper.exe", "steamservice.exe", "steamerrorreporter.exe",
                     "gameoverlayui.exe", "gameoverlayui64.exe", "steamsysinfo.exe",
                     "launcher.exe", "launcherpatcher.exe", "socialclubhelper.exe",
                     "rockstarservice.exe", "rockstarerrorhandler.exe", "playrdr2.exe",
                     "playgtav.exe", "gtavlauncher.exe",
                     "redprelauncher.exe", "explorer.exe", "services.exe", "winedevice.exe",
                     "crashreporter.exe", NULL
                  };
                  for (int hi = 0; k_helpers[hi]; hi++) {
                     if (strcasecmp(base, k_helpers[hi]) == 0) {
                        c->is_helper_exe = true;
                        break;
                     }
                  }
                  if (!c->is_helper_exe &&
                      (strcasestr(base, "helper") != NULL ||
                       strcasestr(base, "overlay") != NULL ||
                       strcasestr(base, "subprocess") != NULL)) {
                     c->is_helper_exe = true;
                  }
                  struct nvk_vkd_hdr ash = { NVK_VKD_MAGIC, NVK_VKD_OP_SET_APP_CACHE, (uint32_t)(al + 1), 0 };
                  struct nvk_vkd_hdr arh;
                  pthread_mutex_lock(&c->rpc_lock);
                  if (nvk_vkd_send_msg(c->sock, &ash, p, -1) == 0 &&
                      nvk_vkd_recv_hdr(c->sock, &arh, NULL) == 0 &&
                      arh.payload_len > 0) {
                     uint8_t *skip = malloc(arh.payload_len);
                     if (skip) { nvk_vkd_recv_exact(c->sock, skip, arh.payload_len, NULL); free(skip); }
                  }
                  pthread_mutex_unlock(&c->rpc_lock);
                  break;
               }
               p += al + 1;
            }
         }
         free(pbuf);
      }
   }

   /* Probe optional direct shared-memory VM RPC bridge (nvidia-linux backend) */
   {
      struct nvk_vkd_hdr dsh = { NVK_VKD_MAGIC, NVK_VKD_OP_SETUP_DIRECT_BRIDGE, 0, 0 };
      struct nvk_vkd_hdr drh;
      int dfd = -1;
      pthread_mutex_lock(&c->rpc_lock);
      bool dok = nvk_vkd_send_msg(c->sock, &dsh, NULL, -1) == 0 &&
                 nvk_vkd_recv_hdr(c->sock, &drh, &dfd) == 0;
      struct nvk_vkd_direct_bridge_resp dresp;
      if (dok && drh.status == 0 && drh.payload_len == sizeof(dresp) && dfd >= 0) {
         dok = (nvk_vkd_recv_exact(c->sock, &dresp, sizeof(dresp), NULL) == 0);
      } else {
         if (dok && drh.payload_len > 0) {
            uint8_t *skip = malloc(drh.payload_len);
            if (skip) { nvk_vkd_recv_exact(c->sock, skip, drh.payload_len, NULL); free(skip); }
         }
         dok = false;
      }
      pthread_mutex_unlock(&c->rpc_lock);
      if (dok && dfd >= 0 && dresp.ctrl_size >= 65536 && dresp.num_chans > 0 && dresp.num_chans <= 16) {
         void *mp = mmap(NULL, (size_t)dresp.ctrl_size, PROT_READ | PROT_WRITE, MAP_SHARED, dfd, 0);
         close(dfd);
         if (mp != MAP_FAILED) {
            c->direct_ctrl = (uint8_t *)mp;
            c->direct_ctrl_size = dresp.ctrl_size;
            c->direct_num_chans = dresp.num_chans;
            c->direct_chan_off = dresp.chan_off;
            c->direct_chan_stride = dresp.chan_stride;
            c->direct_max_pay = dresp.max_pay;
            int ws = socket(AF_UNIX, SOCK_STREAM, 0);
            if (ws >= 0) {
               fcntl(ws, F_SETFD, FD_CLOEXEC);
               nvk_vkd_tune_sock(ws);
               if (connect(ws, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
                  c->wake_sock = ws;
               } else {
                  close(ws);
               }
            }
         }
      } else if (dfd >= 0) {
         close(dfd);
      }
   }

   /* When direct shared-memory RPC channels (direct_ctrl) are active, all hot RPCs
    * bypass AF_UNIX; skip spawning 8 unused aux sockets/threads per VkInstance
    * so multi-process launchers (Steam + Rockstar Games Launcher + game) stay lean. */
   if (c->session_id != 0 && !c->direct_ctrl) {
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
   if (c->direct_ctrl) {
      munmap(c->direct_ctrl, (size_t)c->direct_ctrl_size);
      c->direct_ctrl = NULL;
   }
   if (c->wake_sock >= 0) close(c->wake_sock);
   for (int i = 0; i < c->aux_count; i++) {
      if (c->aux_socks[i] >= 0) close(c->aux_socks[i]);
      pthread_mutex_destroy(&c->aux_locks[i]);
   }
   pthread_mutex_destroy(&c->rpc_lock);
   if (c->sock >= 0) close(c->sock);
   free(c);
}

static void thunk_direct_wake_guest(struct thunk_conn *c) {
   if (c->wake_sock < 0) return;
   /* Fire-and-forget non-blocking wake (status=1 tells nv-vm not to send a reply).
    * If EAGAIN, a wake is already queued in the kernel socket buffer. */
   struct nvk_vkd_hdr sh = { NVK_VKD_MAGIC, NVK_VKD_OP_WAKE_GUEST, 0, 1 };
   os_unfair_lock_lock(&c->wake_lock);
   ssize_t n = send(c->wake_sock, &sh, sizeof(sh), MSG_DONTWAIT);
   if (n > 0 && (size_t)n < sizeof(sh)) {
      const uint8_t *p = (const uint8_t *)&sh + n;
      size_t rem = sizeof(sh) - (size_t)n;
      while (rem > 0) {
         ssize_t w = send(c->wake_sock, p, rem, 0);
         if (w <= 0) break;
         p += w;
         rem -= (size_t)w;
      }
   }
   os_unfair_lock_unlock(&c->wake_lock);
}

/* Zero-AF_UNIX direct shared-memory RPC straight into Linux guest nvidia-vkd!
 * When is_slow_compile=true (vkCreate*Pipelines), claims ONLY compiler channels 4..15 so
 * fast UI/submit/wait/shader-module calls always have 4 dedicated fast-lane channels (0..3)! */
static int thunk_direct_rpc(struct thunk_conn *c, uint32_t bridge_op, bool is_slow_compile,
                            const void *hdr_data, uint32_t hdr_len,
                            const void *body_data, uint32_t body_len,
                            uint8_t **out_resp, uint32_t *out_resp_len) {
   if (!c || !c->direct_ctrl) return -ENOTSUP;
   uint32_t total_req = hdr_len + body_len;
   if (total_req > c->direct_max_pay) return -E2BIG;

   struct nvk_vkd_direct_ctrl_hdr *ctrl = (struct nvk_vkd_direct_ctrl_hdr *)c->direct_ctrl;
   if (__atomic_load_n(&ctrl->host_stop, __ATOMIC_ACQUIRE) != 0) return -EPIPE;

   /* Lock-free atomic channel claim across Wine threads.
    * Channel 0 is reserved exclusively for host nv-vm daemon (CACHE_GET/PUT, CLIENT_CLOSE, SHUTDOWN)
    * so even SIGKILLing Wine mid-RPC can never block daemon cleanup.
    * Channels 1..3: fast-lane non-pipeline calls; Channels 4..15: 12 compiler lanes. */
   uint32_t cid = UINT32_MAX;
   const uint32_t wine_bits = ((1U << c->direct_num_chans) - 1U) & ~1U;
   const uint32_t valid_bits = (is_slow_compile && c->direct_num_chans > 4U)
                               ? (wine_bits & ~0xFU)
                               : wine_bits;
   for (int attempt = 0; attempt < 2000; attempt++) {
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
      if (attempt < 256) {
#if defined(__x86_64__)
         __asm__ volatile("pause" ::: "memory");
#else
         __asm__ volatile("yield" ::: "memory");
#endif
      } else {
         usleep(20);
      }
   }
   if (cid == UINT32_MAX) return -EAGAIN; /* All eligible channels saturated -> fall back to AF_UNIX */

   uint8_t *slot_base = c->direct_ctrl + c->direct_chan_off + (size_t)cid * c->direct_chan_stride;
   struct nvk_vkd_direct_chan_hdr *ch = (struct nvk_vkd_direct_chan_hdr *)slot_base;
   uint8_t *pay_buf = slot_base + 4096U;

   ch->op = bridge_op;
   ch->session_id = c->session_id;
   ch->req_len = total_req;
   ch->resp_len = 0;
   ch->status = 0;
   ch->use_big = 0;
   ch->resp_fd_kind = 0;
   if (hdr_len > 0 && hdr_data) memcpy(pay_buf, hdr_data, hdr_len);
   if (body_len > 0 && body_data) memcpy(pay_buf + hdr_len, body_data, body_len);

   __atomic_store_n(&ch->state, 1U /* NV_CHAN_REQ_READY */, __ATOMIC_SEQ_CST);
   if (__atomic_load_n(&ch->guest_sleeping, __ATOMIC_SEQ_CST)) {
      uint32_t prev = __atomic_fetch_or(&ctrl->guest_wake_mask, 1U << cid, __ATOMIC_SEQ_CST);
      if (prev == 0) {
         thunk_direct_wake_guest(c);
      }
   }

   /* Adaptive spin (100 us fast-lane / 30 us slow compile) then cross-process os_sync_wait_on_address */
   const uint64_t spin_ns = is_slow_compile ? 30000ULL : 100000ULL;
   uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
   while (__atomic_load_n(&ch->state, __ATOMIC_ACQUIRE) != 2U /* NV_CHAN_RESP_READY */) {
      if (__atomic_load_n(&ctrl->host_stop, __ATOMIC_ACQUIRE) != 0) break;
      if ((clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) < spin_ns) {
#if defined(__x86_64__)
         __asm__ volatile("pause" ::: "memory");
#else
         __asm__ volatile("yield" ::: "memory");
#endif
      } else {
         __atomic_store_n(&ch->host_sleeping, 1U, __ATOMIC_SEQ_CST);
         if (__atomic_load_n(&ch->state, __ATOMIC_SEQ_CST) != 2U) {
            os_sync_wait_on_address_with_timeout((void *)&ch->state, 1U, sizeof(uint32_t),
                                                 OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                                                 OS_CLOCK_MACH_ABSOLUTE_TIME, 5000000ULL);
         }
         __atomic_store_n(&ch->host_sleeping, 0U, __ATOMIC_RELEASE);
         t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      }
   }

   int st = -EIO;
   if (__atomic_load_n(&ch->state, __ATOMIC_ACQUIRE) == 2U) {
      st = ch->status;
      uint32_t rlen = ch->resp_len;
      if (st == 0 && rlen > 0 && !ch->use_big && rlen <= c->direct_max_pay && out_resp) {
         uint8_t *copy = malloc(rlen);
         if (copy) {
            memcpy(copy, pay_buf, rlen);
            *out_resp = copy;
            if (out_resp_len) *out_resp_len = rlen;
         } else {
            st = -ENOMEM;
         }
      } else if (st == 0 && ch->use_big) {
         /* Should not happen for direct-routed ops (GetPipelineCacheData stays on AF_UNIX) */
         st = -E2BIG;
      }
   }

   __atomic_store_n(&ch->state, 0U /* NV_CHAN_IDLE */, __ATOMIC_RELEASE);
   __atomic_fetch_and(&ctrl->chan_mask, ~(1U << cid), __ATOMIC_RELEASE);
   return st;
}

static int thunk_rpc_raw(struct thunk_conn *c, uint32_t op,
                         const void *req, uint32_t req_len,
                         void **out_resp, uint32_t *out_resp_len,
                         int *out_fd) {
   if (out_resp) *out_resp = NULL;
   if (out_resp_len) *out_resp_len = 0;
   if (out_fd) *out_fd = -1;
   if (!c) return -ENOTCONN;
   if (c->direct_ctrl && !out_fd &&
       (op == NVK_VKD_OP_WSI_ACQUIRE || op == NVK_VKD_OP_WSI_PRESENT ||
        op == NVK_VKD_OP_WSI_CREATE_SWAPCHAIN || op == NVK_VKD_OP_WSI_DESTROY_SWAPCHAIN)) {
      uint8_t *dresp = NULL;
      uint32_t drlen = 0;
      int drc = thunk_direct_rpc(c, op, false, NULL, 0, req, req_len, &dresp, &drlen);
      if (drc != -EAGAIN && drc != -E2BIG && drc != -ENOTSUP) {
         if (drc == 0) {
            if (out_resp) *out_resp = dresp; else free(dresp);
            if (out_resp_len) *out_resp_len = drlen;
         } else {
            free(dresp);
         }
         return drc;
      }
      free(dresp);
   }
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

   /* Direct shared-memory VM RPC fast path (zero AF_UNIX syscalls / zero relay hops!) */
   if (c->direct_ctrl && op != VK_THUNK_FN_vkGetPipelineCacheData &&
       sizeof(struct nvk_vk_call_hdr) + req_len <= c->direct_max_pay) {
      bool is_slow_compile = (op == VK_THUNK_FN_vkCreateGraphicsPipelines ||
                              op == VK_THUNK_FN_vkCreateComputePipelines ||
                              op == VK_THUNK_FN_vkCreateRayTracingPipelinesKHR ||
                              op == VK_THUNK_FN_vkCreateRayTracingPipelinesNV);
      struct nvk_vk_call_hdr ch = { .opcode = op, .payload_len = req_len };
      uint8_t *raw = NULL;
      uint32_t raw_len = 0;
      int drc = thunk_direct_rpc(c, NVK_VKD_OP_VK_CALL, is_slow_compile, &ch, sizeof(ch), req, req_len, &raw, &raw_len);
      if (drc == 0 && raw && raw_len >= sizeof(struct nvk_vk_resp_hdr)) {
         struct nvk_vk_resp_hdr vrh;
         memcpy(&vrh, raw, sizeof(vrh));
         uint32_t body_len = raw_len - (uint32_t)sizeof(vrh);
         if (out_ret_val) *out_ret_val = vrh.ret_val;
         if (out_resp && body_len > 0) {
            memmove(raw, raw + sizeof(vrh), body_len);
            *out_resp = raw;
            if (out_resp_len) *out_resp_len = body_len;
         } else {
            free(raw);
            if (out_resp_len) *out_resp_len = 0;
         }
         return 0;
      }
      free(raw);
      if (drc != -EAGAIN && drc != -E2BIG && drc != -ENOTSUP) {
         return drc ? drc : -EPROTO;
      }
   }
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
static inline void thunk_direct_wake_ring(struct thunk_conn *c, uint32_t slot,
                                          struct nvk_vkd_ring_view v) {
   if (!c || !c->direct_ctrl || slot >= 16U || !v.hdr) return;
   if (__builtin_expect(__atomic_load_n(&v.hdr->cons_waiting, __ATOMIC_SEQ_CST) != 0, 0)) {
      struct nvk_vkd_direct_ctrl_hdr *ctrl = (struct nvk_vkd_direct_ctrl_hdr *)c->direct_ctrl;
      uint32_t prev = __atomic_fetch_or(&ctrl->guest_wake_mask, 1U << (16U + slot), __ATOMIC_SEQ_CST);
      if (prev == 0) thunk_direct_wake_guest(c);
   }
}

static void thunk_send_ring_slot(struct thunk_device *dev, uint32_t slot,
                                 uint32_t op, const void *data, uint32_t len) {
   if (!dev->ring_slab || slot >= NVK_VKD_TOTAL_RING_SLOTS) {
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
      return;
   }
   struct thunk_device_ring_slot *sl = &dev->rings[slot];
   os_unfair_lock_lock(&sl->lock);
   if (!nvk_vkd_ring_write(sl->view, op, data, len)) {
      /* Oversized record (>2 MB, e.g. huge vkCmdUpdateBuffer): drain & send RPC */
      uint32_t wp = __atomic_load_n(&sl->view.hdr->write_pos, __ATOMIC_ACQUIRE);
      os_unfair_lock_unlock(&sl->lock);
      thunk_direct_wake_ring(dev->conn, slot, sl->view);
      nvk_vkd_ring_wait_pos(sl->view, wp);
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
      return;
   }
   os_unfair_lock_unlock(&sl->lock);
   thunk_direct_wake_ring(dev->conn, slot, sl->view);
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
   os_unfair_lock_lock(&sl->lock);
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
            uint32_t wp = __atomic_load_n(&sl->view.hdr->write_pos, __ATOMIC_ACQUIRE);
            os_unfair_lock_unlock(&sl->lock);
            thunk_direct_wake_ring(dev->conn, cb->ring_slot, sl->view);
            nvk_vkd_ring_wait_pos(sl->view, wp);
            uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
            thunk_rpc_vk_call(dev->conn, rec->opcode, rec + 1, rec->payload_len, &rp, &rl, &rv);
            free(rp);
            os_unfair_lock_lock(&sl->lock);
         } else {
            thunk_direct_wake_ring(dev->conn, cb->ring_slot, sl->view);
         }
         off += rec->rec_size;
      }
      os_unfair_lock_unlock(&sl->lock);
   } else {
      os_unfair_lock_unlock(&sl->lock);
      thunk_direct_wake_ring(dev->conn, cb->ring_slot, sl->view);
   }
   cb->tape_len = 0U;
   cb->tape_last_rec_off = 0U;
}

static inline void *thunk_tape_alloc_direct(struct thunk_cmdbuf *cb, uint32_t op, uint32_t len) {
   if (!cb->dev->ring_slab || cb->ring_slot >= NVK_VKD_TOTAL_RING_SLOTS || !thunk_cmd_tape_enabled())
      return NULL;
   const uint32_t tape_limit = (cb->dev->conn && cb->dev->conn->direct_ctrl) ? 16384U : 262144U;
   uint32_t rec_size = (uint32_t)((sizeof(struct nvk_vkd_ring_rec) + len + 7U) & ~7U);
   if (rec_size > tape_limit) return NULL;
   if (cb->tape_len > 0U && cb->tape_len + rec_size > tape_limit)
      thunk_flush_cmd_tape(cb);
   if (cb->tape_len + rec_size > cb->tape_cap) {
      uint32_t ncap = cb->tape_cap ? cb->tape_cap * 2U : 65536U;
      while (ncap < cb->tape_len + rec_size && ncap < 524288U) ncap *= 2U;
      if (ncap < cb->tape_len + rec_size) ncap = cb->tape_len + rec_size;
      uint8_t *nb = realloc(cb->tape_buf, ncap);
      if (!nb) return NULL;
      cb->tape_buf = nb;
      cb->tape_cap = ncap;
   }
   struct nvk_vkd_ring_rec *rec = (struct nvk_vkd_ring_rec *)(cb->tape_buf + cb->tape_len);
   rec->opcode = op;
   rec->payload_len = len;
   rec->rec_size = rec_size;
   rec->_pad = 0U;
   cb->tape_last_rec_off = cb->tape_len;
   cb->tape_len += rec_size;
   return (void *)(rec + 1);
}

static void thunk_send_cmd_ring(struct thunk_cmdbuf *cb, uint32_t op, const void *data, uint32_t len) {
   if (thunk_cmd_tape_enabled() && cb->dev->ring_slab &&
       cb->ring_slot < NVK_VKD_TOTAL_RING_SLOTS) {
      /* On nvidia-linux VM, stream 16 KiB chunks so guest ARM64 vCPUs decode vkCmd* in parallel
       * with Rosetta 2 recording (prevents ~1 ms barrier stalls at vkQueueSubmit2!). */
      const uint32_t tape_limit = (cb->dev->conn && cb->dev->conn->direct_ctrl) ? 16384U : 262144U;
      uint32_t rec_size = (uint32_t)((sizeof(struct nvk_vkd_ring_rec) + len + 7U) & ~7U);
      if (rec_size > 262144U) {
         thunk_flush_cmd_tape(cb);
         thunk_send_ring_slot(cb->dev, cb->ring_slot, op, data, len);
         return;
      }
      if (cb->tape_len > 0U && cb->tape_len + rec_size > tape_limit)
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

static void thunk_drain_ring_slot(struct thunk_device *dev, uint32_t slot) {
   if (!dev->ring_slab || slot >= NVK_VKD_TOTAL_RING_SLOTS) return;
   struct thunk_device_ring_slot *sl = &dev->rings[slot];
   if (!sl->view.hdr) return;
   /* Lock-free drain to current write_pos snapshot: NEVER blocks concurrent writers! */
   uint32_t target_wp = __atomic_load_n(&sl->view.hdr->write_pos, __ATOMIC_ACQUIRE);
   if ((int32_t)(__atomic_load_n(&sl->view.hdr->read_pos, __ATOMIC_ACQUIRE) - target_wp) >= 0)
      return;
   thunk_direct_wake_ring(dev->conn, slot, sl->view);
   nvk_vkd_ring_wait_pos(sl->view, target_wp);
}

static void thunk_drain_cmd_ring(struct thunk_cmdbuf *cb) {
   thunk_flush_cmd_tape(cb);
   thunk_drain_ring_slot(cb->dev, cb->ring_slot);
}

static bool thunk_single_ctrl_ring(void) {
   static int s_v = -1;
   if (s_v < 0) {
      /* Default to single-FIFO CTRL_RING so vkUpdateDescriptorSets preserves strict
       * global ordering and Vulkan external-sync on bindless VkDescriptorSets. */
      const char *e = getenv("NVK_THUNK_SHARD_CTRL_RING");
      s_v = (e && e[0] == '1' && e[1] == '\0') ? 0 : 1;
   }
   return s_v != 0;
}

static bool thunk_sync_submit_mode(void) {
   static int s_v = -1;
   if (s_v < 0) {
      const char *e = getenv("NVK_THUNK_SYNC_SUBMIT");
      s_v = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
   }
   return s_v != 0;
}

static void thunk_send_ctrl_ring(struct thunk_device *dev, uint32_t op, const void *data, uint32_t len) {
   if (!dev->ring_slab) {
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
      return;
   }
   uint32_t slot;
   if (thunk_single_ctrl_ring()) {
      slot = THUNK_CTRL_RING_FIRST;
   } else {
      /* Shard across 8 parallel ctrl rings (8..15) per thread */
      static _Thread_local uint32_t tl_ctrl_idx = UINT32_MAX;
      if (tl_ctrl_idx == UINT32_MAX) {
         tl_ctrl_idx = __atomic_fetch_add(&dev->next_ctrl_slot, 1U, __ATOMIC_RELAXED) % THUNK_CTRL_RING_COUNT;
      }
      slot = THUNK_CTRL_RING_FIRST + tl_ctrl_idx;
   }
   struct thunk_device_ring_slot *sl = &dev->rings[slot];
   os_unfair_lock_lock(&sl->lock);
   if (!nvk_vkd_ring_write(sl->view, op, data, len)) {
      uint32_t wp = __atomic_load_n(&sl->view.hdr->write_pos, __ATOMIC_ACQUIRE);
      os_unfair_lock_unlock(&sl->lock);
      thunk_direct_wake_ring(dev->conn, slot, sl->view);
      nvk_vkd_ring_wait_pos(sl->view, wp);
      uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
      thunk_rpc_vk_call(dev->conn, op, data, len, &rp, &rl, &rv);
      free(rp);
      return;
   }
   os_unfair_lock_unlock(&sl->lock);
   thunk_direct_wake_ring(dev->conn, slot, sl->view);
}

static void thunk_drain_ctrl_ring(struct thunk_device *dev) {
   if (!dev->ring_slab) return;
   /* Snapshot all 8 ctrl rings first so they wake & drain in parallel on guest vCPUs! */
   uint32_t wps[THUNK_CTRL_RING_COUNT];
   uint32_t dirty = 0;
   for (uint32_t i = 0; i < THUNK_CTRL_RING_COUNT; i++) {
      uint32_t slot = THUNK_CTRL_RING_FIRST + i;
      struct nvk_vkd_ring_view v = dev->rings[slot].view;
      if (!v.hdr) continue;
      uint32_t wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
      wps[i] = wp;
      if ((int32_t)(__atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE) - wp) < 0) {
         dirty |= (1U << i);
         thunk_direct_wake_ring(dev->conn, slot, v);
      }
   }
   while (dirty) {
      uint32_t i = (uint32_t)__builtin_ctz(dirty);
      dirty &= ~(1U << i);
      nvk_vkd_ring_wait_pos(dev->rings[THUNK_CTRL_RING_FIRST + i].view, wps[i]);
   }
}

static inline void thunk_drain_submit_ring(struct thunk_device *dev) {
   if (!dev || !dev->ring_slab || !dev->conn || !dev->conn->direct_ctrl || dev->has_bridge)
      return;
   thunk_drain_ring_slot(dev, THUNK_SUBMIT_RING_SLOT);
}

struct thunk_async_submit_barrier {
   uint32_t wait_mask;
   uint32_t _pad;
   uint32_t req_wp[NVK_VKD_TOTAL_RING_SLOTS];
};

static void thunk_build_submit_barrier(struct thunk_device *dev, uint32_t cmd_slot_mask,
                                       struct thunk_async_submit_barrier *bar) {
   memset(bar, 0, sizeof(*bar));
   uint32_t check_mask = (cmd_slot_mask & ((1U << THUNK_CMD_RING_SLOTS) - 1U)) |
                         (((1U << THUNK_CTRL_RING_COUNT) - 1U) << THUNK_CTRL_RING_FIRST);
   while (check_mask) {
      uint32_t s = (uint32_t)__builtin_ctz(check_mask);
      check_mask &= ~(1U << s);
      struct nvk_vkd_ring_view v = dev->rings[s].view;
      if (!v.hdr) continue;
      uint32_t wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
      if ((int32_t)(__atomic_load_n(&v.hdr->read_pos, __ATOMIC_ACQUIRE) - wp) < 0) {
         bar->wait_mask |= (1U << s);
         bar->req_wp[s] = wp;
         thunk_direct_wake_ring(dev->conn, s, v);
      }
   }
}

static void thunk_drain_all_cmd_rings(struct thunk_device *dev) {
   if (!dev->ring_slab) return;
   for (uint32_t i = 0; i < THUNK_CMD_RING_SLOTS; i++) {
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
static void thunk_cache_image_destroy(struct thunk_device *dev, VkImage img) {
   uint64_t ih = (uint64_t)(uintptr_t)img;
   pthread_mutex_lock(&dev->cache_lock);
   uint32_t bk = u64_hash(ih) & 511U;
   for (struct thunk_img_req_rec **pp = &dev->img_req_buckets[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->handle == ih) { struct thunk_img_req_rec *d = *pp; *pp = d->next; free(d); break; }
   }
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
   if (inst->pdevs) {
      for (uint32_t i = 0; i < inst->pdev_count; i++)
         pthread_mutex_destroy(&inst->pdevs[i].mem_props_lock);
      free(inst->pdevs);
   }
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
         inst->pdevs[i].synth_bar1_type = -1;
         inst->pdevs[i].synth_bar1_backing_type = -1;
         pthread_mutex_init(&inst->pdevs[i].mem_props_lock, NULL);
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
   bool has_pid = false, has_pwait = false, has_ll2 = false;
   for (uint32_t i = 0; i < raw_cnt; i++) {
      if (!is_filtered_device_ext(raw[i].extensionName)) {
         if (strcmp(raw[i].extensionName, VK_KHR_PRESENT_ID_EXTENSION_NAME) == 0) has_pid = true;
         else if (strcmp(raw[i].extensionName, VK_KHR_PRESENT_WAIT_EXTENSION_NAME) == 0) has_pwait = true;
         else if (strcmp(raw[i].extensionName, VK_NV_LOW_LATENCY_2_EXTENSION_NAME) == 0) has_ll2 = true;
         if (pProperties && kept < *pPropertyCount) pProperties[kept] = raw[i];
         kept++;
      }
   }
   free(rp);
   /* Inject client-emulated WSI present_id / present_wait / Reflex (low_latency2) on VM backend */
   if (pd->inst->conn->direct_ctrl != NULL) {
      static const struct { const char *name; uint32_t ver; } k_wsi_exts[3] = {
         { VK_KHR_PRESENT_ID_EXTENSION_NAME,   VK_KHR_PRESENT_ID_SPEC_VERSION },
         { VK_KHR_PRESENT_WAIT_EXTENSION_NAME, VK_KHR_PRESENT_WAIT_SPEC_VERSION },
         { VK_NV_LOW_LATENCY_2_EXTENSION_NAME, 2U },
      };
      const bool present[3] = { has_pid, has_pwait, has_ll2 };
      for (int k = 0; k < 3; k++) {
         if (!present[k]) {
            if (pProperties && kept < *pPropertyCount) {
               memset(&pProperties[kept], 0, sizeof(pProperties[kept]));
               strncpy(pProperties[kept].extensionName, k_wsi_exts[k].name, VK_MAX_EXTENSION_NAME_SIZE - 1);
               pProperties[kept].specVersion = k_wsi_exts[k].ver;
            }
            kept++;
         }
      }
   }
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
      dev->rings[i].lock = OS_UNFAIR_LOCK_INIT;

   /* Setup 64 MB shared ring slab (15 cmd rings + 1 ctrl ring) — reserved for 3D game exes */
   struct nvk_vkd_ring_setup_req rreq = { .device = remote_dev };
   void *rresp_ptr = NULL; uint32_t rresp_len = 0; int rfd = -1;
   if (!conn->is_helper_exe &&
       thunk_rpc_raw(conn, NVK_VKD_OP_SETUP_DEV_RING, &rreq, sizeof(rreq),
                     &rresp_ptr, &rresp_len, &rfd) == 0 && rfd >= 0 &&
       rresp_len == sizeof(struct nvk_vkd_ring_setup_resp)) {
      struct nvk_vkd_ring_setup_resp *rs = (struct nvk_vkd_ring_setup_resp *)rresp_ptr;
      void *map = mmap(NULL, (size_t)rs->total_size, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
      if (map != MAP_FAILED) {
         dev->ring_fd = rfd;
         dev->ring_slab = (uint8_t *)map;
         dev->ring_slab_size = rs->total_size;
         for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
            dev->rings[i].view = nvk_vkd_ring_slot_view(dev->ring_slab, i);
            dev->rings[i].view.is_vm = (conn->direct_ctrl != NULL) ? 1U : 0U;
         }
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

   /* Direct shared-memory VM zero-IPC timeline semaphore pool (nvidia-linux backend) */
   if (!dev->sem_pool_cpu && conn->direct_ctrl && conn->direct_ctrl_size >= 0x03830000ULL) {
      dev->sem_pool_cpu = conn->direct_ctrl + 0x03810000U;
      dev->sem_pool_size = 65536U + 4096U;
      dev->sem_irq_epoch_off = 65536U;
      dev->sem_pool_is_direct = true;
   }

   *pDevice = (VkDevice)dev;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkDestroyDevice(
   VkDevice device, const VkAllocationCallbacks *pAllocator) {
   (void)pAllocator;
   if (!device) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   thunk_drain_submit_ring(dev);
   for (uint32_t i = 0; i < THUNK_CMD_RING_SLOTS; i++) {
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
   if (dev->sem_pool_cpu && !dev->sem_pool_is_direct) munmap(dev->sem_pool_cpu, (size_t)dev->sem_pool_size);
   if (dev->sem_pool_fd >= 0) close(dev->sem_pool_fd);
   if (dev->ring_slab) munmap(dev->ring_slab, (size_t)dev->ring_slab_size);
   if (dev->ring_fd >= 0) close(dev->ring_fd);
   for (int i = 0; i < 512; i++) {
      for (struct thunk_img_req_rec *r = dev->img_req_buckets[i]; r; ) { struct thunk_img_req_rec *nx = r->next; free(r); r = nx; }
   }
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
   uint32_t q_idx = UINT32_MAX;
   pthread_mutex_lock(&dev->cache_lock);
   for (uint32_t i = 0; i < dev->q_cnt; i++) {
      if (dev->q_handles[i] == rq) { q_idx = i; break; }
   }
   if (q_idx == UINT32_MAX && dev->q_cnt < 32U) {
      q_idx = dev->q_cnt++;
      dev->q_handles[q_idx] = rq;
      dev->q_enq_seq[q_idx] = 0;
   }
   pthread_mutex_unlock(&dev->cache_lock);
   q->q_idx = q_idx;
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

   uint32_t slot = __atomic_fetch_add(&dev->next_pool_slot, 1U, __ATOMIC_RELAXED) % THUNK_CMD_RING_SLOTS;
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
   thunk_drain_submit_ring(dev);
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
      uint32_t slot = 0;
      bool async_safe = true;
      bool is_vm = (dev->conn && dev->conn->direct_ctrl && !dev->has_bridge);
      struct nvk_vkd_ring_hdr *s7_hdr = dev->rings[THUNK_SUBMIT_RING_SLOT].view.hdr;
      pthread_mutex_lock(&dev->cache_lock);
      uint32_t b = u64_hash((uint64_t)commandPool) & 127U;
      struct thunk_cmdpool_rec *pr = NULL;
      for (struct thunk_cmdpool_rec *r = dev->pool_buckets[b]; r; r = r->next) {
         if (r->handle == (uint64_t)commandPool) { pr = r; slot = r->ring_slot; break; }
      }
      if (is_vm && pr && pr->last_q_seq > 0) {
         if (pr->multi_q || pr->last_q_idx >= 32U || !s7_hdr ||
             __atomic_load_n(&s7_hdr->q_done[pr->last_q_idx], __ATOMIC_ACQUIRE) < pr->last_q_seq) {
            async_safe = false;
         }
      }
      if (pr) { pr->last_q_seq = 0; pr->multi_q = false; }
      for (struct thunk_cmdbuf *c = dev->cmdbufs_head; c; c = c->dev_next) {
         if (c->pool_handle == (uint64_t)commandPool) {
            c->tape_len = 0U;
            c->tape_last_rec_off = 0U;
            c->last_q_seq = 0;
            c->multi_q = false;
         }
      }
      pthread_mutex_unlock(&dev->cache_lock);
      if (!is_vm || async_safe) {
         thunk_send_ring_slot(dev, slot, 0xFFFF000AU /* RESET_CMD_POOL */, &req, sizeof(req));
         return VK_SUCCESS;
      }
      /* Rare fallback: a submit from this pool is still in-flight in a guest qworker. */
      thunk_drain_submit_ring(dev);
      thunk_drain_ring_slot(dev, slot);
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
   thunk_drain_submit_ring(dev);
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
   struct thunk_device *dev = cb->dev;
   struct { uint64_t cb; uint32_t flags; uint32_t _p; } req = { cb->hdr.remote, flags, 0 };
   if (dev->ring_slab) {
      bool is_vm = (dev->conn && dev->conn->direct_ctrl && !dev->has_bridge);
      bool async_safe = true;
      if (is_vm && cb->last_q_seq > 0) {
         struct nvk_vkd_ring_hdr *s7_hdr = dev->rings[THUNK_SUBMIT_RING_SLOT].view.hdr;
         if (cb->multi_q || cb->last_q_idx >= 32U || !s7_hdr ||
             __atomic_load_n(&s7_hdr->q_done[cb->last_q_idx], __ATOMIC_ACQUIRE) < cb->last_q_seq) {
            async_safe = false;
         }
      }
      cb->last_q_seq = 0;
      cb->multi_q = false;
      if (!is_vm || async_safe) {
         thunk_send_cmd_ring(cb, 0xFFFF000EU /* RESET_CMDBUF */, &req, sizeof(req));
         thunk_flush_cmd_tape(cb);
         return VK_SUCCESS;
      }
      thunk_drain_submit_ring(dev);
      thunk_drain_cmd_ring(cb);
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF000EU /* RESET_CMDBUF */, &req, sizeof(req), &rp, &rl, &rv);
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
   VkMemoryAllocateInfo ai_local = *pAllocateInfo;
   if (dev->pd && dev->pd->synth_bar1_type >= 0 &&
       ai_local.memoryTypeIndex == (uint32_t)dev->pd->synth_bar1_type) {
      ai_local.memoryTypeIndex = (uint32_t)dev->pd->synth_bar1_backing_type;
   }
   thunk_pack_VkMemoryAllocateInfo(&b, &ai_local, NULL);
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
   /* Drain async CTRL_RING (e.g. vkDestroyImage/vkDestroyBuffer) before freeing backing memory! */
   thunk_drain_ctrl_ring(dev);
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
static uint64_t thunk_now_ns(void);

static void thunk_maybe_throttle_bg_helper_submit(struct thunk_device *dev) {
   if (!dev || !dev->conn) return;
   struct thunk_conn *conn = dev->conn;
   const struct nvk_vkd_direct_ctrl_hdr *ctrl =
      (const struct nvk_vkd_direct_ctrl_hdr *)conn->direct_ctrl;
   if (!ctrl || __atomic_load_n(&ctrl->ring_active, __ATOMIC_RELAXED) == 0) return;
   /* Any secondary Vulkan device that does not own the active SPSC ring while
    * ring_active == 1 (or any known helper executable) is an offscreen launcher/CEF helper. */
   if (!conn->is_helper_exe && dev->ring_slab != NULL) return;
   uint32_t hsc = __atomic_add_fetch(&conn->helper_sub_cnt, 1U, __ATOMIC_RELAXED);
   /* Let the first 40 helper submits run unthrottled for startup handshakes, then
    * pace offscreen helper CEF/compositor submits (e.g. Rockstar Launcher.exe /
    * SocialClubHelper.exe) to ~0.5 Hz (allowing a 40ms multi-submit burst per frame,
    * then sleeping 2.0s) while the active 3D game holds ring_active, waking within 100ms
    * when the game exits. */
   if (hsc <= 40U) return;
   uint64_t now = thunk_now_ns();
   uint64_t prev = __atomic_load_n(&conn->helper_last_throttle_ns, __ATOMIC_RELAXED);
   if (prev != 0ULL && now >= prev && now - prev < 40000000ULL) return;
   for (int s = 0; s < 20; s++) {
      if (!__atomic_load_n(&ctrl->ring_active, __ATOMIC_RELAXED)) break;
      usleep(100000);
   }
   __atomic_store_n(&conn->helper_last_throttle_ns, thunk_now_ns(), __ATOMIC_RELAXED);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkQueueSubmit(
   VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence) {
   struct thunk_queue *q = (struct thunk_queue *)queue;
   if (q->dev->bar1_mapped) __sync_synchronize();
   bool fused_ok = (q->dev->ring_slab != NULL && q->dev->conn && q->dev->conn->direct_ctrl != NULL &&
                    !q->dev->has_bridge && !thunk_sync_submit_mode());
   uint32_t slot_mask = 0;
   for (uint32_t i = 0; i < submitCount && pSubmits; i++) {
      for (uint32_t j = 0; j < pSubmits[i].commandBufferCount && pSubmits[i].pCommandBuffers; j++) {
         struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)pSubmits[i].pCommandBuffers[j];
         if (cb) {
            thunk_flush_cmd_tape(cb);
            if (cb->ring_slot < THUNK_CMD_RING_SLOTS)
               slot_mask |= (1U << cb->ring_slot);
         }
      }
   }
   uint8_t stack[4096];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint32_t q_tag = (q->q_idx < 32U) ? (q->q_idx + 1U) : 0U;
   struct { uint64_t q; uint32_t cnt; uint32_t _p; uint64_t fence; } hdr = { q->hdr.remote, submitCount, q_tag, (uint64_t)fence };
   thunk_buf_reserve(&b, sizeof(hdr), 8);
   uint64_t arr_off = 0;
   if (pSubmits && submitCount > 0) {
      size_t ao = thunk_buf_reserve(&b, (size_t)submitCount * sizeof(VkSubmitInfo), _Alignof(VkSubmitInfo));
      if (ao) {
         for (uint32_t i = 0; i < submitCount; i++) {
            VkSubmitInfo si = pSubmits[i];
            VkCommandBuffer cbs_stack[64];
            VkCommandBuffer *cbs = NULL;
            if (si.pCommandBuffers && si.commandBufferCount > 0) {
               cbs = (si.commandBufferCount <= 64) ? cbs_stack : malloc(si.commandBufferCount * sizeof(*cbs));
               if (cbs) {
                  for (uint32_t j = 0; j < si.commandBufferCount; j++)
                     cbs[j] = (VkCommandBuffer)((struct thunk_cmdbuf *)si.pCommandBuffers[j])->hdr.remote;
                  si.pCommandBuffers = cbs;
               }
            }
            thunk_pack_inline_VkSubmitInfo(&b, (ao - 1) + i * sizeof(VkSubmitInfo), &si, NULL);
            if (cbs && cbs != cbs_stack) free(cbs);
         }
      }
      arr_off = ao;
   }
   memcpy(b.data, &hdr, sizeof(hdr));
   thunk_pack_bytes(&b, &arr_off, 8);
   if (fused_ok) {
      /* Fused in-guest ring drain + parallel direct-SHM submit (1 round-trip, zero cross-queue deadlock!) */
      uint8_t astack[4096];
      size_t total = sizeof(struct thunk_async_submit_barrier) + b.len;
      uint8_t *abuf = (total <= sizeof(astack)) ? astack : malloc(total);
      if (abuf) {
         bool has_bin_wait = false;
         for (uint32_t i = 0; i < submitCount && pSubmits && !has_bin_wait; i++) {
            if (pSubmits[i].waitSemaphoreCount > 0) has_bin_wait = true;
         }
         struct thunk_async_submit_barrier bar;
         thunk_build_submit_barrier(q->dev, slot_mask, &bar);
         memcpy(abuf, &bar, sizeof(bar));
         memcpy(abuf + sizeof(bar), b.data, b.len);
         if (fence == VK_NULL_HANDLE && total <= 262144U) {
            /* Zero-RPC one-way submit dispatch ring -> per-VkQueue guest thread (~0.5 us!). */
            uint64_t qseq = (q->q_idx < 32U) ? __atomic_add_fetch(&q->dev->q_enq_seq[q->q_idx], 1ULL, __ATOMIC_ACQ_REL) : 1ULL;
            if (submitCount > 0 && pSubmits) {
               pthread_mutex_lock(&q->dev->cache_lock);
               for (uint32_t i = 0; i < submitCount; i++) {
                  for (uint32_t j = 0; j < pSubmits[i].commandBufferCount && pSubmits[i].pCommandBuffers; j++) {
                     struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)pSubmits[i].pCommandBuffers[j];
                     if (!cb) continue;
                     if (cb->last_q_seq > 0 && cb->last_q_idx != q->q_idx) cb->multi_q = true;
                     cb->last_q_idx = q->q_idx; cb->last_q_seq = qseq;
                     uint32_t pb = u64_hash(cb->pool_handle) & 127U;
                     for (struct thunk_cmdpool_rec *pr = q->dev->pool_buckets[pb]; pr; pr = pr->next) {
                        if (pr->handle == cb->pool_handle) {
                           if (pr->last_q_seq > 0 && pr->last_q_idx != q->q_idx) pr->multi_q = true;
                           pr->last_q_idx = q->q_idx; pr->last_q_seq = qseq;
                           break;
                        }
                     }
                  }
               }
               pthread_mutex_unlock(&q->dev->cache_lock);
            }
            uint32_t sop = has_bin_wait ? 0xFFFF0028U /* ASYNC_QUEUE_SUBMIT_BARRIER */
                                        : 0xFFFF0026U /* ASYNC_QUEUE_SUBMIT */;
            thunk_send_ring_slot(q->dev, THUNK_SUBMIT_RING_SLOT, sop, abuf, (uint32_t)total);
            if (abuf != astack) free(abuf);
            thunk_buf_fini(&b);
            if (q->dev)
               thunk_maybe_throttle_bg_helper_submit(q->dev);
            return VK_SUCCESS;
         }
         thunk_drain_submit_ring(q->dev);
         uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
         int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0024U /* FUSED_QUEUE_SUBMIT */,
                                    abuf, (uint32_t)total, &rp, &rl, &rv);
         free(rp);
         if (abuf != astack) free(abuf);
         thunk_buf_fini(&b);
         if (rc == 0 && q->dev)
            thunk_maybe_throttle_bg_helper_submit(q->dev);
         return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
      }
   }
   thunk_drain_ctrl_ring(q->dev);
   if (q->dev->has_bridge) {
      thunk_sync_promotions(q->dev);
      th_shd_rearm_all();
   }
   for (uint32_t i = 0; i < THUNK_CMD_RING_SLOTS; i++) {
      if (slot_mask & (1U << i))
         thunk_drain_ring_slot(q->dev, i);
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0020U /* QUEUE_SUBMIT */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   free(rp); thunk_buf_fini(&b);
   if (rc == 0 && q->dev)
      thunk_maybe_throttle_bg_helper_submit(q->dev);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkQueueSubmit2(
   VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence) {
   struct thunk_queue *q = (struct thunk_queue *)queue;
   if (q->dev->bar1_mapped) __sync_synchronize();
   bool fused_ok = (q->dev->ring_slab != NULL && q->dev->conn && q->dev->conn->direct_ctrl != NULL &&
                    !q->dev->has_bridge && !thunk_sync_submit_mode());
   uint32_t slot_mask = 0;
   for (uint32_t i = 0; i < submitCount && pSubmits; i++) {
      for (uint32_t j = 0; j < pSubmits[i].commandBufferInfoCount && pSubmits[i].pCommandBufferInfos; j++) {
         struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)pSubmits[i].pCommandBufferInfos[j].commandBuffer;
         if (cb) {
            thunk_flush_cmd_tape(cb);
            if (cb->ring_slot < THUNK_CMD_RING_SLOTS)
               slot_mask |= (1U << cb->ring_slot);
         }
      }
   }
   uint8_t stack[4096];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint32_t q_tag = (q->q_idx < 32U) ? (q->q_idx + 1U) : 0U;
   struct { uint64_t q; uint32_t cnt; uint32_t _p; uint64_t fence; } hdr = { q->hdr.remote, submitCount, q_tag, (uint64_t)fence };
   thunk_buf_reserve(&b, sizeof(hdr), 8);
   uint64_t arr_off = 0;
   if (pSubmits && submitCount > 0) {
      size_t ao = thunk_buf_reserve(&b, (size_t)submitCount * sizeof(VkSubmitInfo2), _Alignof(VkSubmitInfo2));
      if (ao) {
         for (uint32_t i = 0; i < submitCount; i++) {
            VkSubmitInfo2 si = pSubmits[i];
            VkCommandBufferSubmitInfo cbs_stack[64];
            VkCommandBufferSubmitInfo *cbs = NULL;
            if (si.pCommandBufferInfos && si.commandBufferInfoCount > 0) {
               cbs = (si.commandBufferInfoCount <= 64) ? cbs_stack : malloc(si.commandBufferInfoCount * sizeof(*cbs));
               if (cbs) {
                  for (uint32_t j = 0; j < si.commandBufferInfoCount; j++) {
                     cbs[j] = si.pCommandBufferInfos[j];
                     cbs[j].commandBuffer = (VkCommandBuffer)((struct thunk_cmdbuf *)cbs[j].commandBuffer)->hdr.remote;
                  }
                  si.pCommandBufferInfos = cbs;
               }
            }
            thunk_pack_inline_VkSubmitInfo2(&b, (ao - 1) + i * sizeof(VkSubmitInfo2), &si, NULL);
            if (cbs && cbs != cbs_stack) free(cbs);
         }
      }
      arr_off = ao;
   }
   memcpy(b.data, &hdr, sizeof(hdr));
   thunk_pack_bytes(&b, &arr_off, 8);
   if (fused_ok) {
      /* Fused in-guest ring drain + parallel direct-SHM submit (1 round-trip, zero cross-queue deadlock!) */
      uint8_t astack[4096];
      size_t total = sizeof(struct thunk_async_submit_barrier) + b.len;
      uint8_t *abuf = (total <= sizeof(astack)) ? astack : malloc(total);
      if (abuf) {
         bool has_bin_wait = false;
         for (uint32_t i = 0; i < submitCount && pSubmits && !has_bin_wait; i++) {
            for (uint32_t w = 0; w < pSubmits[i].waitSemaphoreInfoCount && pSubmits[i].pWaitSemaphoreInfos; w++) {
               if (pSubmits[i].pWaitSemaphoreInfos[w].value == 0) {
                  uint64_t sh = (uint64_t)pSubmits[i].pWaitSemaphoreInfos[w].semaphore;
                  pthread_mutex_lock(&q->dev->cache_lock);
                  struct thunk_sem_rec *sr = sem_find(q->dev, sh);
                  bool is_tl = (sr != NULL && sr->is_timeline);
                  pthread_mutex_unlock(&q->dev->cache_lock);
                  if (!is_tl) { has_bin_wait = true; break; }
               }
            }
         }
         struct thunk_async_submit_barrier bar;
         thunk_build_submit_barrier(q->dev, slot_mask, &bar);
         memcpy(abuf, &bar, sizeof(bar));
         memcpy(abuf + sizeof(bar), b.data, b.len);
         if (fence == VK_NULL_HANDLE && total <= 262144U) {
            /* Zero-RPC one-way submit dispatch ring -> per-VkQueue guest thread (~0.5 us!). */
            uint64_t qseq = (q->q_idx < 32U) ? __atomic_add_fetch(&q->dev->q_enq_seq[q->q_idx], 1ULL, __ATOMIC_ACQ_REL) : 1ULL;
            if (submitCount > 0 && pSubmits) {
               pthread_mutex_lock(&q->dev->cache_lock);
               for (uint32_t i = 0; i < submitCount; i++) {
                  for (uint32_t j = 0; j < pSubmits[i].commandBufferInfoCount && pSubmits[i].pCommandBufferInfos; j++) {
                     struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)pSubmits[i].pCommandBufferInfos[j].commandBuffer;
                     if (!cb) continue;
                     if (cb->last_q_seq > 0 && cb->last_q_idx != q->q_idx) cb->multi_q = true;
                     cb->last_q_idx = q->q_idx; cb->last_q_seq = qseq;
                     uint32_t pb = u64_hash(cb->pool_handle) & 127U;
                     for (struct thunk_cmdpool_rec *pr = q->dev->pool_buckets[pb]; pr; pr = pr->next) {
                        if (pr->handle == cb->pool_handle) {
                           if (pr->last_q_seq > 0 && pr->last_q_idx != q->q_idx) pr->multi_q = true;
                           pr->last_q_idx = q->q_idx; pr->last_q_seq = qseq;
                           break;
                        }
                     }
                  }
               }
               pthread_mutex_unlock(&q->dev->cache_lock);
            }
            uint32_t sop = has_bin_wait ? 0xFFFF0029U /* ASYNC_QUEUE_SUBMIT2_BARRIER */
                                        : 0xFFFF0027U /* ASYNC_QUEUE_SUBMIT2 */;
            thunk_send_ring_slot(q->dev, THUNK_SUBMIT_RING_SLOT, sop, abuf, (uint32_t)total);
            if (abuf != astack) free(abuf);
            thunk_buf_fini(&b);
            if (q->dev)
               thunk_maybe_throttle_bg_helper_submit(q->dev);
            return VK_SUCCESS;
         }
         thunk_drain_submit_ring(q->dev);
         uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
         int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0025U /* FUSED_QUEUE_SUBMIT2 */,
                                    abuf, (uint32_t)total, &rp, &rl, &rv);
         free(rp);
         if (abuf != astack) free(abuf);
         thunk_buf_fini(&b);
         if (rc == 0 && q->dev)
            thunk_maybe_throttle_bg_helper_submit(q->dev);
         return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
      }
   }
   thunk_drain_ctrl_ring(q->dev);
   if (q->dev->has_bridge) {
      thunk_sync_promotions(q->dev);
      th_shd_rearm_all();
   }
   for (uint32_t i = 0; i < THUNK_CMD_RING_SLOTS; i++) {
      if (slot_mask & (1U << i))
         thunk_drain_ring_slot(q->dev, i);
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0021U /* QUEUE_SUBMIT2 */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   free(rp); thunk_buf_fini(&b);
   if (rc == 0 && q->dev)
      thunk_maybe_throttle_bg_helper_submit(q->dev);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkQueueWaitIdle(VkQueue queue) {
   struct thunk_queue *q = (struct thunk_queue *)queue;
   thunk_drain_submit_ring(q->dev);
   thunk_drain_ctrl_ring(q->dev);
   uint64_t rq = q->hdr.remote;
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(q->dev->conn, 0xFFFF0022U /* QUEUE_WAIT_IDLE */, &rq, 8, &rp, &rl, &rv);
   free(rp);
   return rc == 0 ? (VkResult)rv : VK_ERROR_DEVICE_LOST;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkDeviceWaitIdle(VkDevice device) {
   struct thunk_device *dev = (struct thunk_device *)device;
   thunk_drain_submit_ring(dev);
   for (uint32_t i = 0; i < THUNK_CMD_RING_SLOTS; i++) {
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
   if (dev->has_bridge) {
      pthread_mutex_lock(&dev->cache_lock);
      uint32_t bk = u64_hash((uint64_t)imageView) & 1023U;
      for (struct thunk_iview_rec **pp = &dev->iview_buckets[bk]; *pp; pp = &(*pp)->next) {
         if ((*pp)->handle == (uint64_t)imageView) { struct thunk_iview_rec *d = *pp; *pp = d->next; free(d); break; }
      }
      pthread_mutex_unlock(&dev->cache_lock);
   }
   struct { uint64_t dev, view; } req = { dev->hdr.remote, (uint64_t)imageView };
   if (dev->ring_slab && dev->conn && dev->conn->direct_ctrl) {
      thunk_send_ctrl_ring(dev, 0xFFFF0034U /* DESTROY_IVIEW */, &req, sizeof(req));
      return;
   }
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   thunk_rpc_vk_call(dev->conn, 0xFFFF0034U /* DESTROY_IVIEW */, &req, sizeof(req), &rp, &rl, &rv);
   free(rp);
}

static VKAPI_ATTR void VKAPI_CALL thunk_async_vkDestroyBufferView(
   VkDevice device, VkBufferView bufferView, const VkAllocationCallbacks *pAllocator) {
   if (!bufferView) return;
   struct thunk_device *dev = (struct thunk_device *)device;
   if (dev->ring_slab && dev->conn && dev->conn->direct_ctrl) {
      struct { VkDevice device; VkBufferView bufferView; uint64_t pAllocator; } a = {
         (VkDevice)dev->hdr.remote, bufferView, 0
      };
      thunk_send_ctrl_ring(dev, VK_THUNK_FN_vkDestroyBufferView, &a, sizeof(a));
      return;
   }
   thunk_vkDestroyBufferView(device, bufferView, pAllocator);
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
   if (!os_unfair_lock_trylock(&sl->lock))
      return;
   struct nvk_vkd_bda_hint_rec h = { .va = va, .weight = weight, ._pad = 0 };
   (void)nvk_vkd_ring_write(sl->view, NVK_VKD_REC_HINT_BDA_VA, &h, sizeof(h));
   os_unfair_lock_unlock(&sl->lock);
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
   bool is_tl = false;
   if (pCreateInfo) {
      for (const VkBaseInStructure *pn = (const VkBaseInStructure *)pCreateInfo->pNext; pn; pn = pn->pNext) {
         if (pn->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
            if (((const VkSemaphoreTypeCreateInfo *)pn)->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE)
               is_tl = true;
            break;
         }
      }
   }
   if (is_tl || sem_id != UINT32_MAX) {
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
         if (!sr || sr->sem_id == UINT32_MAX || (size_t)sr->sem_id * 16U + 8U > dev->sem_pool_size) { all_mapped = false; break; }
         sids[i] = sr->sem_id;
      }
      pthread_mutex_unlock(&dev->cache_lock);
      if (all_mapped) {
         bool any = (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT) != 0;
         uint64_t start = thunk_now_ns();
         uint64_t dl = (timeout > UINT64_MAX - start) ? UINT64_MAX : start + timeout;
         uint32_t ep_off = dev->has_bridge ? dev->bridge.sem_irq_epoch_offset : dev->sem_irq_epoch_off;
         uint32_t *ep_ptr = (ep_off && dev->sem_pool_size >= ep_off + 4U)
            ? (uint32_t *)(dev->sem_pool_cpu + ep_off) : NULL;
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
   thunk_drain_submit_ring(dev);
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
static const void *g_last_metal_layer = NULL;

__attribute__((visibility("default")))
const void *nvk_thunk_get_last_metal_layer(void) {
   return __atomic_load_n(&g_last_metal_layer, __ATOMIC_ACQUIRE);
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkCreateMetalSurfaceEXT(
   VkInstance instance, const VkMetalSurfaceCreateInfoEXT *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkSurfaceKHR *pSurface) {
   (void)instance; (void)pAllocator;
   struct thunk_surface *sf = calloc(1, sizeof(*sf));
   if (!sf) return VK_ERROR_OUT_OF_HOST_MEMORY;
   sf->magic = THUNK_SURFACE_MAGIC;
   sf->is_display = false;
   sf->ca_metal_layer = pCreateInfo->pLayer;
   __atomic_store_n(&g_last_metal_layer, pCreateInfo->pLayer, __ATOMIC_RELEASE);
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
static VKAPI_ATTR VkResult VKAPI_CALL thunk_fast_vkSetDebugUtilsObjectNameEXT(
   VkDevice device, const VkDebugUtilsObjectNameInfoEXT *pNameInfo) {
   (void)device; (void)pNameInfo;
   return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL thunk_fast_vkSetDebugUtilsObjectTagEXT(
   VkDevice device, const VkDebugUtilsObjectTagInfoEXT *pTagInfo) {
   (void)device; (void)pTagInfo;
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkQueueBeginDebugUtilsLabelEXT(
   VkQueue queue, const VkDebugUtilsLabelEXT *pLabelInfo) {
   (void)queue; (void)pLabelInfo;
}
static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkQueueEndDebugUtilsLabelEXT(VkQueue queue) {
   (void)queue;
}
static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkQueueInsertDebugUtilsLabelEXT(
   VkQueue queue, const VkDebugUtilsLabelEXT *pLabelInfo) {
   (void)queue; (void)pLabelInfo;
}
static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdBeginDebugUtilsLabelEXT(
   VkCommandBuffer commandBuffer, const VkDebugUtilsLabelEXT *pLabelInfo) {
   (void)commandBuffer; (void)pLabelInfo;
}
static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdEndDebugUtilsLabelEXT(VkCommandBuffer commandBuffer) {
   (void)commandBuffer;
}
static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdInsertDebugUtilsLabelEXT(
   VkCommandBuffer commandBuffer, const VkDebugUtilsLabelEXT *pLabelInfo) {
   (void)commandBuffer; (void)pLabelInfo;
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
   sc->packed_mode = (resp->wsi_flags & NVK_VKD_WSI_FLAG_PACK_4X4) ? 2U
                   : ((resp->wsi_flags & NVK_VKD_WSI_FLAG_PACK_422) ? 1U : 0U);
   sc->is_srgb = (resp->wsi_flags & NVK_VKD_WSI_FLAG_SRGB) != 0U;
   pthread_mutex_init(&sc->present_lock, NULL);
   pthread_cond_init(&sc->present_cond, NULL);
   for (const VkBaseInStructure *pn = (const VkBaseInStructure *)pCI->pNext; pn; pn = pn->pNext) {
      if (pn->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV) {
         sc->latency_enabled = (((const VkSwapchainLatencyCreateInfoNV *)pn)->latencyModeEnable != VK_FALSE);
      }
   }
   if (!sf->is_display) {
      sc->mtl = nvk_thunk_metal_ctx_create(sf->ca_metal_layer);
      if (sc->mtl) {
         volatile void *hud_shm = (dev->conn && dev->conn->direct_ctrl && dev->conn->direct_ctrl_size >= 0x2000ULL)
            ? (volatile void *)(dev->conn->direct_ctrl + 0x1000U) : NULL;
         nvk_thunk_metal_set_hud_source(sc->mtl, hud_shm, "VULKAN");
      }
   }
   for (uint32_t i = 0; i < resp->image_count && i < NVK_VKD_WSI_MAX_IMAGES; i++) {
      sc->images[i] = resp->images[i];
      sc->staging_mems[i] = resp->staging_mems[i];
      if (!sf->is_display && resp->staging_mems[i]) {
         void *cpu = NULL;
         if (thunk_map_memory_impl(dev, (VkDeviceMemory)resp->staging_mems[i], 0, resp->staging_size, NULL, &cpu) == VK_SUCCESS) {
            sc->staging_cpus[i] = cpu;
            if (sc->mtl) {
               uint32_t buf_rows = (sc->packed_mode == 2U) ? ((sc->height + 3U) / 4U) : sc->height;
               sc->mtl_bufs[i] = nvk_thunk_metal_create_buffer(sc->mtl, cpu, buf_rows, sc->row_pitch);
            }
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
   thunk_drain_submit_ring(dev);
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
   pthread_mutex_lock(&sc->present_lock);
   sc->completed_present_id = UINT64_MAX;
   pthread_cond_broadcast(&sc->present_cond);
   pthread_mutex_unlock(&sc->present_lock);
   pthread_cond_destroy(&sc->present_cond);
   pthread_mutex_destroy(&sc->present_lock);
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
   thunk_drain_submit_ring(dev);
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
   thunk_drain_submit_ring(q->dev);
   thunk_drain_ctrl_ring(q->dev);
   const VkSwapchainPresentFenceInfoEXT *pfi = NULL;
   const VkPresentIdKHR *pid_info = NULL;
   for (const VkBaseInStructure *in = (const VkBaseInStructure *)pPresentInfo->pNext; in; in = in->pNext) {
      if (in->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
         pfi = (const VkSwapchainPresentFenceInfoEXT *)in;
      } else if (in->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
         pid_info = (const VkPresentIdKHR *)in;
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
         uint32_t wsi_fl = (q->dev && q->dev->conn && q->dev->conn->is_helper_exe)
            ? NVK_WSI_FLAG_HELPER_APP : 0U;
         uint64_t base_seq = 0ULL;
         pthread_mutex_lock(&sc->present_lock);
         uint64_t d_sim = sc->fg_sim_starts - sc->prev_fg_sim_starts;
         uint64_t d_oob = sc->fg_oob_presents - sc->prev_fg_oob_presents;
         sc->prev_fg_sim_starts = sc->fg_sim_starts;
         sc->prev_fg_oob_presents = sc->fg_oob_presents;
         if (d_sim > 0ULL) sc->fg_sim_hold = 16U;
         else if (sc->fg_sim_hold > 0U) sc->fg_sim_hold--;
         if (d_oob > 0ULL) sc->fg_oob_hold = 30U;
         else if (sc->fg_oob_hold > 0U) sc->fg_oob_hold--;
         if (sc->fg_oob_hold > 0U) wsi_fl |= NVK_WSI_FLAG_GUEST_FG_ACTIVE;
         uint64_t d_base = (sc->fg_sim_hold > 0U) ? d_sim : ((d_oob > 0ULL) ? 0ULL : 1ULL);
         sc->fg_base_seq += d_base;
         base_seq = sc->fg_base_seq;
         pthread_mutex_unlock(&sc->present_lock);
         nvk_thunk_metal_blit_and_present_telemetry(sc->mtl, sc->staging_cpus[img_idx], sc->mtl_bufs[img_idx],
                                                    sc->width, sc->height, sc->row_pitch,
                                                    sc->packed_mode, sc->is_srgb, wsi_fl,
                                                    sc->width, sc->height, base_seq);
      }
      if (res == VK_SUCCESS && pid_info && pid_info->pPresentIds && i < pid_info->swapchainCount) {
         uint64_t pid = pid_info->pPresentIds[i];
         if (pid != 0) {
            pthread_mutex_lock(&sc->present_lock);
            if (pid > sc->completed_present_id) {
               sc->completed_present_id = pid;
               pthread_cond_broadcast(&sc->present_cond);
            }
            pthread_mutex_unlock(&sc->present_lock);
         }
      }
      if (pPresentInfo->pResults) pPresentInfo->pResults[i] = res;
      if (res != VK_SUCCESS && overall == VK_SUCCESS) overall = res;
   }
   if (q->dev && q->dev->conn && q->dev->conn->is_helper_exe) {
      const struct nvk_vkd_direct_ctrl_hdr *ctrl =
         (const struct nvk_vkd_direct_ctrl_hdr *)q->dev->conn->direct_ctrl;
      bool game_active = ctrl && __atomic_load_n(&ctrl->ring_active, __ATOMIC_RELAXED) != 0;
      if (game_active) {
         uint32_t hpc = __atomic_add_fetch(&q->dev->conn->helper_pres_cnt, 1U, __ATOMIC_RELAXED);
         /* Keep initial 15 helper frames at 1s for responsive Rockstar/Steam startup handshakes,
          * then back off hidden background swapchains to 5s (polling ring_active every 100ms for
          * instant <100ms wake on game exit) — cuts ~1,540/s background RPCs by >80%! */
         int ticks = (hpc > 15U) ? 50 : 10;
         for (int s = 0; s < ticks; s++) {
            if (!__atomic_load_n(&ctrl->ring_active, __ATOMIC_RELAXED)) break;
            usleep(100000);
         }
         __atomic_store_n(&q->dev->conn->helper_last_throttle_ns, thunk_now_ns(), __ATOMIC_RELAXED);
      } else {
         usleep(50000);
      }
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

static VKAPI_ATTR VkResult VKAPI_CALL thunk_client_vkWaitForPresentKHR(
   VkDevice device, VkSwapchainKHR swapchain, uint64_t presentId, uint64_t timeout) {
   (void)device;
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   if (!sc || sc->magic != THUNK_SWAPCHAIN_MAGIC) return VK_ERROR_SURFACE_LOST_KHR;
   if (presentId == 0) return VK_SUCCESS;
   pthread_mutex_lock(&sc->present_lock);
   if (sc->completed_present_id >= presentId) {
      pthread_mutex_unlock(&sc->present_lock);
      return VK_SUCCESS;
   }
   if (timeout == 0) {
      pthread_mutex_unlock(&sc->present_lock);
      return VK_TIMEOUT;
   }
   VkResult res = VK_SUCCESS;
   if (timeout == UINT64_MAX) {
      while (sc->completed_present_id < presentId)
         pthread_cond_wait(&sc->present_cond, &sc->present_lock);
   } else {
      struct timespec ts;
      clock_gettime(CLOCK_REALTIME, &ts);
      uint64_t ns = (uint64_t)ts.tv_nsec + (timeout % 1000000000ULL);
      uint64_t add_s = (timeout / 1000000000ULL) + (ns / 1000000000ULL);
      if (add_s > 3600ULL) add_s = 3600ULL;
      ts.tv_sec += (time_t)add_s;
      ts.tv_nsec = (long)(ns % 1000000000ULL);
      while (sc->completed_present_id < presentId) {
         if (pthread_cond_timedwait(&sc->present_cond, &sc->present_lock, &ts) == ETIMEDOUT) {
            if (sc->completed_present_id < presentId) res = VK_TIMEOUT;
            break;
         }
      }
   }
   pthread_mutex_unlock(&sc->present_lock);
   return res;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkSetLatencySleepModeNV(
   VkDevice device, VkSwapchainKHR swapchain, const VkLatencySleepModeInfoNV *pSleepModeInfo) {
   (void)device;
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   if (!sc || sc->magic != THUNK_SWAPCHAIN_MAGIC) return VK_ERROR_SURFACE_LOST_KHR;
   if (pSleepModeInfo) {
      pthread_mutex_lock(&sc->present_lock);
      sc->sleep_mode = *pSleepModeInfo;
      pthread_mutex_unlock(&sc->present_lock);
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL thunk_vkLatencySleepNV(
   VkDevice device, VkSwapchainKHR swapchain, const VkLatencySleepInfoNV *pSleepInfo) {
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   if (!sc || sc->magic != THUNK_SWAPCHAIN_MAGIC) return VK_ERROR_SURFACE_LOST_KHR;
   uint32_t min_us = 0;
   uint64_t last_ns = 0;
   pthread_mutex_lock(&sc->present_lock);
   min_us = sc->sleep_mode.minimumIntervalUs;
   last_ns = sc->last_sleep_ns;
   pthread_mutex_unlock(&sc->present_lock);
   if (min_us > 0 && last_ns > 0) {
      uint64_t target = last_ns + (uint64_t)min_us * 1000ULL;
      uint64_t now = thunk_now_ns();
      if (target > now) {
         uint64_t rem = target - now;
         if (rem > 250000000ULL) rem = 250000000ULL;
         struct timespec ts = { (time_t)(rem / 1000000000ULL), (long)(rem % 1000000000ULL) };
         nanosleep(&ts, NULL);
      }
   }
   uint64_t now = thunk_now_ns();
   pthread_mutex_lock(&sc->present_lock);
   sc->last_sleep_ns = now;
   pthread_mutex_unlock(&sc->present_lock);
   if (pSleepInfo && pSleepInfo->signalSemaphore != VK_NULL_HANDLE) {
      VkSemaphoreSignalInfo ssi = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
         .pNext = NULL,
         .semaphore = pSleepInfo->signalSemaphore,
         .value = pSleepInfo->value,
      };
      return thunk_vkSignalSemaphore(device, &ssi);
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkSetLatencyMarkerNV(
   VkDevice device, VkSwapchainKHR swapchain, const VkSetLatencyMarkerInfoNV *pLatencyMarkerInfo) {
   (void)device;
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   if (!sc || sc->magic != THUNK_SWAPCHAIN_MAGIC || !pLatencyMarkerInfo) return;
   uint64_t now_us = thunk_now_ns() / 1000ULL;
   uint64_t pid = pLatencyMarkerInfo->presentID;
   pthread_mutex_lock(&sc->present_lock);
   VkLatencyTimingsFrameReportNV *rep = &sc->latency_reports[pid & 63ULL];
   if (rep->presentID != pid) {
      memset(rep, 0, sizeof(*rep));
      rep->sType = VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV;
      rep->presentID = pid;
      if (sc->latency_count < 64U) sc->latency_count++;
   }
   switch (pLatencyMarkerInfo->marker) {
   case VK_LATENCY_MARKER_SIMULATION_START_NV:                rep->simStartTimeUs = now_us; sc->fg_sim_starts++; break;
   case VK_LATENCY_MARKER_SIMULATION_END_NV:                  rep->simEndTimeUs = now_us; break;
   case VK_LATENCY_MARKER_RENDERSUBMIT_START_NV:              rep->renderSubmitStartTimeUs = now_us; break;
   case VK_LATENCY_MARKER_RENDERSUBMIT_END_NV:                rep->renderSubmitEndTimeUs = now_us; break;
   case VK_LATENCY_MARKER_PRESENT_START_NV:                   rep->presentStartTimeUs = now_us; break;
   case VK_LATENCY_MARKER_PRESENT_END_NV:                     rep->presentEndTimeUs = now_us; break;
   case VK_LATENCY_MARKER_INPUT_SAMPLE_NV:                    rep->inputSampleTimeUs = now_us; break;
   case VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV:  rep->driverStartTimeUs = now_us; break;
   case VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV:    rep->driverEndTimeUs = now_us; break;
   case VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV:       rep->osRenderQueueStartTimeUs = now_us; sc->fg_oob_presents++; break;
   case VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV:         rep->osRenderQueueEndTimeUs = now_us; break;
   default: break;
   }
   pthread_mutex_unlock(&sc->present_lock);
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkGetLatencyTimingsNV(
   VkDevice device, VkSwapchainKHR swapchain, VkGetLatencyMarkerInfoNV *pLatencyMarkerInfo) {
   (void)device;
   struct thunk_swapchain *sc = (struct thunk_swapchain *)(uintptr_t)swapchain;
   if (!sc || sc->magic != THUNK_SWAPCHAIN_MAGIC || !pLatencyMarkerInfo) return;
   pthread_mutex_lock(&sc->present_lock);
   uint32_t avail = sc->latency_count;
   if (!pLatencyMarkerInfo->pTimings) {
      pLatencyMarkerInfo->timingCount = avail;
   } else {
      uint32_t n = pLatencyMarkerInfo->timingCount < avail ? pLatencyMarkerInfo->timingCount : avail;
      for (uint32_t i = 0; i < n; i++) {
         void *saved_pnext = pLatencyMarkerInfo->pTimings[i].pNext;
         pLatencyMarkerInfo->pTimings[i] = sc->latency_reports[i];
         pLatencyMarkerInfo->pTimings[i].pNext = saved_pnext;
      }
      pLatencyMarkerInfo->timingCount = n;
   }
   pthread_mutex_unlock(&sc->present_lock);
}

static VKAPI_ATTR void VKAPI_CALL thunk_vkQueueNotifyOutOfBandNV(
   VkQueue queue, const VkOutOfBandQueueTypeInfoNV *pQueueTypeInfo) {
   (void)queue; (void)pQueueTypeInfo;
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

/* Synthesize a 256 MiB BAR1 (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) memory type
 * backed by 1:1 DART CMA WC system memory when the ARM64 Linux guest ICD omits BAR1
 * (required by engines like RAGE / Red Dead Redemption 2 that mandate a 0x7 staging type). */
static void thunk_augment_mem_props(struct thunk_physdev *pd,
                                    VkPhysicalDeviceMemoryProperties *mp,
                                    VkPhysicalDeviceMemoryBudgetPropertiesEXT *mb) {
   if (!pd || !mp) return;
   /* All HOST_VISIBLE allocations in nvidia-vkd are backed by the 1280 MiB 1:1 DART CMA pool.
    * On ReBAR GPUs (4 GiB BAR1), the guest ICD exposes DEVICE_LOCAL | HOST_VISIBLE on a multi-GiB
    * DEVICE_LOCAL heap, causing VMA / Blender EEVEE / games to place multi-GiB vertex & storage
    * buffers in HOST_VISIBLE CMA instead of 12 GiB pure DEVICE_LOCAL VRAM.
    * Route DEVICE_LOCAL | HOST_VISIBLE types to a dedicated 256 MiB BAR1 heap and cap non-DEVICE_LOCAL
    * HOST_VISIBLE heaps to 896 MiB (256 + 896 = 1152 MiB <= 1280 MiB CMA). */
   const VkDeviceSize bar1_cap = 256ULL * 1024ULL * 1024ULL;
   const VkDeviceSize sys_hv_cap = 896ULL * 1024ULL * 1024ULL;
   const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

   uint32_t pure_dl_heap_mask = 0;
   uint32_t dl_hv_heap_mask = 0;
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
      VkMemoryPropertyFlags fl = mp->memoryTypes[i].propertyFlags;
      uint32_t hi = mp->memoryTypes[i].heapIndex;
      if (hi >= VK_MAX_MEMORY_HEAPS) continue;
      if ((fl & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(fl & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         pure_dl_heap_mask |= (1U << hi);
      else if ((fl & want) == want)
         dl_hv_heap_mask |= (1U << hi);
   }

   for (uint32_t h = 0; h < mp->memoryHeapCount; h++) {
      if (!(mp->memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
         if (mp->memoryHeaps[h].size > sys_hv_cap)
            mp->memoryHeaps[h].size = sys_hv_cap;
         if (mb && mb->heapBudget[h] > sys_hv_cap)
            mb->heapBudget[h] = sys_hv_cap;
      } else if ((dl_hv_heap_mask & (1U << h)) && !(pure_dl_heap_mask & (1U << h))) {
         if (mp->memoryHeaps[h].size > bar1_cap)
            mp->memoryHeaps[h].size = bar1_cap;
         if (mb && mb->heapBudget[h] > bar1_cap)
            mb->heapBudget[h] = bar1_cap;
      }
   }

   /* If DEVICE_LOCAL | HOST_VISIBLE shared the main 12 GiB pure DEVICE_LOCAL heap, split it onto its own 256 MiB BAR1 heap. */
   if ((dl_hv_heap_mask & pure_dl_heap_mask) && mp->memoryHeapCount < VK_MAX_MEMORY_HEAPS) {
      uint32_t bar1_h = mp->memoryHeapCount++;
      mp->memoryHeaps[bar1_h].size = bar1_cap;
      mp->memoryHeaps[bar1_h].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
      if (mb) {
         mb->heapBudget[bar1_h] = bar1_cap;
         mb->heapUsage[bar1_h] = 0ULL;
      }
      for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
         VkMemoryPropertyFlags fl = mp->memoryTypes[i].propertyFlags;
         uint32_t hi = mp->memoryTypes[i].heapIndex;
         if ((fl & want) == want && (pure_dl_heap_mask & (1U << hi)))
            mp->memoryTypes[i].heapIndex = bar1_h;
      }
   }

   for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
      if ((mp->memoryTypes[i].propertyFlags & want) == want) return;
   }
   int32_t backing = -1;
   const VkMemoryPropertyFlags hv_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
      VkMemoryPropertyFlags fl = mp->memoryTypes[i].propertyFlags;
      if ((fl & hv_coh) == hv_coh && !(fl & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
         backing = (int32_t)i;
         break;
      }
   }
   if (backing < 0) {
      for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
         if ((mp->memoryTypes[i].propertyFlags & hv_coh) == hv_coh) { backing = (int32_t)i; break; }
      }
   }
   if (backing < 0 || mp->memoryHeapCount >= VK_MAX_MEMORY_HEAPS || mp->memoryTypeCount >= VK_MAX_MEMORY_TYPES)
      return;
   const VkDeviceSize bar1_sz = 256ULL * 1024ULL * 1024ULL;
   uint32_t hidx = mp->memoryHeapCount++;
   mp->memoryHeaps[hidx].size = bar1_sz;
   mp->memoryHeaps[hidx].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
   if (mb) {
      mb->heapBudget[hidx] = bar1_sz;
      mb->heapUsage[hidx] = 0ULL;
   }
   uint32_t tidx = mp->memoryTypeCount++;
   mp->memoryTypes[tidx].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | hv_coh;
   mp->memoryTypes[tidx].heapIndex = hidx;
   pd->synth_bar1_type = (int32_t)tidx;
   pd->synth_bar1_backing_type = backing;
}

static inline void thunk_augment_mem_reqs(struct thunk_device *dev, VkMemoryRequirements *reqs) {
   if (!dev || !dev->pd || !reqs) return;
   int32_t st = dev->pd->synth_bar1_type;
   int32_t bt = dev->pd->synth_bar1_backing_type;
   if (st >= 0 && bt >= 0 && (reqs->memoryTypeBits & (1U << (uint32_t)bt)))
      reqs->memoryTypeBits |= (1U << (uint32_t)st);
}

static VKAPI_ATTR void VKAPI_CALL thunk_cached_vkGetPhysicalDeviceMemoryProperties(
   VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties *pMemoryProperties) {
   if (!physicalDevice || !pMemoryProperties) return;
   struct thunk_physdev *pd = (struct thunk_physdev *)physicalDevice;
   pthread_mutex_lock(&pd->mem_props_lock);
   if (pd->mem_props_valid) {
      *pMemoryProperties = pd->mem_props_cached;
      pthread_mutex_unlock(&pd->mem_props_lock);
      return;
   }
   pthread_mutex_unlock(&pd->mem_props_lock);
   thunk_vkGetPhysicalDeviceMemoryProperties(physicalDevice, pMemoryProperties);
   thunk_augment_mem_props(pd, pMemoryProperties, NULL);
   pthread_mutex_lock(&pd->mem_props_lock);
   pd->mem_props_cached = *pMemoryProperties;
   pd->mem_props_valid = true;
   pthread_mutex_unlock(&pd->mem_props_lock);
}

/* Cached wrapper for vkGetPhysicalDeviceMemoryProperties2 (UE5/VKD3D-Proton spams this ~5,000/s!) */
static VKAPI_ATTR void VKAPI_CALL thunk_cached_vkGetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties2 *pMemoryProperties) {
   if (!physicalDevice || !pMemoryProperties) return;
   struct thunk_physdev *pd = (struct thunk_physdev *)physicalDevice;
   VkBaseOutStructure *pn = (VkBaseOutStructure *)pMemoryProperties->pNext;
   VkPhysicalDeviceMemoryBudgetPropertiesEXT *req_budget = NULL;
   bool cacheable = true;
   if (pn != NULL) {
      if (pn->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT && pn->pNext == NULL) {
         req_budget = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)pn;
      } else {
         cacheable = false;
      }
   }
   if (cacheable) {
      uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      pthread_mutex_lock(&pd->mem_props_lock);
      if (pd->mem_props_valid &&
          (!req_budget || (pd->mem_budget_valid && (now - pd->mem_budget_ts_ns) < 250000000ULL))) {
         pMemoryProperties->memoryProperties = pd->mem_props_cached;
         if (req_budget) {
            void *orig_pnext = req_budget->pNext;
            *req_budget = pd->mem_budget_cached;
            req_budget->pNext = orig_pnext;
         }
         pthread_mutex_unlock(&pd->mem_props_lock);
         return;
      }
      pthread_mutex_unlock(&pd->mem_props_lock);
   }
   thunk_vkGetPhysicalDeviceMemoryProperties2(physicalDevice, pMemoryProperties);
   VkPhysicalDeviceMemoryBudgetPropertiesEXT *aug_mb = NULL;
   for (VkBaseOutStructure *cur = (VkBaseOutStructure *)pMemoryProperties->pNext; cur; cur = cur->pNext) {
      if (cur->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
         aug_mb = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)cur;
         break;
      }
   }
   thunk_augment_mem_props(pd, &pMemoryProperties->memoryProperties, aug_mb);
   if (cacheable) {
      uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
      pthread_mutex_lock(&pd->mem_props_lock);
      pd->mem_props_cached = pMemoryProperties->memoryProperties;
      pd->mem_props_valid = true;
      if (req_budget) {
         pd->mem_budget_cached = *req_budget;
         pd->mem_budget_valid = true;
         pd->mem_budget_ts_ns = now;
      }
      pthread_mutex_unlock(&pd->mem_props_lock);
   }
}

/* ============================================================================
 * Fused vkCreateImage + cached vkGetImageMemoryRequirements + async BindImageMemory2
 * (nvidia-linux only; default NVK_BACKEND=nvk delegates cleanly to generated thunks)
 * ============================================================================ */
static VKAPI_ATTR VkResult VKAPI_CALL thunk_fast_vkCreateImage(
   VkDevice device, const VkImageCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkImage *pImage) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (!dev->conn || !dev->conn->direct_ctrl || dev->has_bridge)
      return thunk_vkCreateImage(device, pCreateInfo, pAllocator, pImage);
   uint8_t stack[1024];
   struct thunk_buf b; thunk_buf_init_stack(&b, stack, sizeof(stack));
   uint64_t rdev = dev->hdr.remote;
   thunk_pack_bytes(&b, &rdev, 8);
   thunk_pack_VkImageCreateInfo(&b, pCreateInfo, NULL);
   uint8_t *rp = NULL; uint32_t rl = 0; int64_t rv = 0;
   int rc = thunk_rpc_vk_call(dev->conn, 0xFFFF003EU /* CREATE_IMAGE_EX */, b.data, (uint32_t)b.len, &rp, &rl, &rv);
   thunk_buf_fini(&b);
   if (rc != 0 || rv != VK_SUCCESS || rl < 8) { free(rp); return rv ? (VkResult)rv : VK_ERROR_DEVICE_LOST; }
   uint64_t ih = 0; memcpy(&ih, rp, 8);
   if (rl >= 8 + sizeof(VkMemoryRequirements)) {
      struct thunk_img_req_rec *ir = malloc(sizeof(*ir));
      if (ir) {
         ir->handle = ih;
         memcpy(&ir->reqs, rp + 8, sizeof(ir->reqs));
         thunk_augment_mem_reqs(dev, &ir->reqs);
         pthread_mutex_lock(&dev->cache_lock);
         uint32_t bk = u64_hash(ih) & 511U;
         ir->next = dev->img_req_buckets[bk];
         dev->img_req_buckets[bk] = ir;
         pthread_mutex_unlock(&dev->cache_lock);
      }
   }
   free(rp);
   *pImage = (VkImage)ih;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkGetImageMemoryRequirements(
   VkDevice device, VkImage image, VkMemoryRequirements *pMemoryRequirements) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (pMemoryRequirements && dev->conn && dev->conn->direct_ctrl && !dev->has_bridge) {
      uint64_t ih = (uint64_t)(uintptr_t)image;
      bool hit = false;
      pthread_mutex_lock(&dev->cache_lock);
      uint32_t bk = u64_hash(ih) & 511U;
      for (struct thunk_img_req_rec *r = dev->img_req_buckets[bk]; r; r = r->next) {
         if (r->handle == ih) { *pMemoryRequirements = r->reqs; hit = true; break; }
      }
      pthread_mutex_unlock(&dev->cache_lock);
      if (hit) return;
   }
   thunk_vkGetImageMemoryRequirements(device, image, pMemoryRequirements);
   thunk_augment_mem_reqs(dev, pMemoryRequirements);
}

static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkGetImageMemoryRequirements2(
   VkDevice device, const VkImageMemoryRequirementsInfo2 *pInfo, VkMemoryRequirements2 *pMemoryRequirements) {
   struct thunk_device *dev = (struct thunk_device *)device;
   if (pInfo && pMemoryRequirements && !pInfo->pNext && !pMemoryRequirements->pNext &&
       dev->conn && dev->conn->direct_ctrl && !dev->has_bridge) {
      uint64_t ih = (uint64_t)(uintptr_t)pInfo->image;
      bool hit = false;
      pthread_mutex_lock(&dev->cache_lock);
      uint32_t bk = u64_hash(ih) & 511U;
      for (struct thunk_img_req_rec *r = dev->img_req_buckets[bk]; r; r = r->next) {
         if (r->handle == ih) { pMemoryRequirements->memoryRequirements = r->reqs; hit = true; break; }
      }
      pthread_mutex_unlock(&dev->cache_lock);
      if (hit) return;
   }
   thunk_vkGetImageMemoryRequirements2(device, pInfo, pMemoryRequirements);
   if (pMemoryRequirements) thunk_augment_mem_reqs(dev, &pMemoryRequirements->memoryRequirements);
}

static VKAPI_ATTR void VKAPI_CALL thunk_wrap_vkGetBufferMemoryRequirements(
   VkDevice device, VkBuffer buffer, VkMemoryRequirements *pMemoryRequirements) {
   thunk_vkGetBufferMemoryRequirements(device, buffer, pMemoryRequirements);
   thunk_augment_mem_reqs((struct thunk_device *)device, pMemoryRequirements);
}

static VKAPI_ATTR void VKAPI_CALL thunk_wrap_vkGetBufferMemoryRequirements2(
   VkDevice device, const VkBufferMemoryRequirementsInfo2 *pInfo, VkMemoryRequirements2 *pMemoryRequirements) {
   thunk_vkGetBufferMemoryRequirements2(device, pInfo, pMemoryRequirements);
   if (pMemoryRequirements) thunk_augment_mem_reqs((struct thunk_device *)device, &pMemoryRequirements->memoryRequirements);
}

static VKAPI_ATTR void VKAPI_CALL thunk_wrap_vkGetDeviceBufferMemoryRequirements(
   VkDevice device, const VkDeviceBufferMemoryRequirements *pInfo, VkMemoryRequirements2 *pMemoryRequirements) {
   thunk_vkGetDeviceBufferMemoryRequirements(device, pInfo, pMemoryRequirements);
   if (pMemoryRequirements) thunk_augment_mem_reqs((struct thunk_device *)device, &pMemoryRequirements->memoryRequirements);
}

static VKAPI_ATTR void VKAPI_CALL thunk_wrap_vkGetDeviceImageMemoryRequirements(
   VkDevice device, const VkDeviceImageMemoryRequirements *pInfo, VkMemoryRequirements2 *pMemoryRequirements) {
   thunk_vkGetDeviceImageMemoryRequirements(device, pInfo, pMemoryRequirements);
   if (pMemoryRequirements) thunk_augment_mem_reqs((struct thunk_device *)device, &pMemoryRequirements->memoryRequirements);
}

/* ============================================================================
 * Direct-to-tape zero-copy fast paths for hottest pointer-bearing vkCmd* calls
 * (Exact wire layout match with gen_vk_thunk_server.inc — works on both backends!)
 * ============================================================================ */
static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdPushConstants(
   VkCommandBuffer commandBuffer, VkPipelineLayout layout, VkShaderStageFlags stageFlags,
   uint32_t offset, uint32_t size, const void *pValues) {
   typedef struct { VkCommandBuffer commandBuffer; VkPipelineLayout layout; VkShaderStageFlags stageFlags; uint32_t offset; uint32_t size; uint64_t pValues; } _a_t;
   struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)commandBuffer;
   size_t v_off = (sizeof(_a_t) + 7U) & ~7U;
   uint32_t tot = (uint32_t)(v_off + (pValues ? size : 0U));
   uint8_t *dst = (uint8_t *)thunk_tape_alloc_direct(cb, VK_THUNK_FN_vkCmdPushConstants, tot);
   if (dst) {
      _a_t *a = (_a_t *)dst;
      a->commandBuffer = (VkCommandBuffer)cb->hdr.remote;
      a->layout = layout;
      a->stageFlags = stageFlags;
      a->offset = offset;
      a->size = size;
      a->pValues = (pValues && size > 0U) ? (uint64_t)(v_off + 1U) : 0ULL;
      if (pValues && size > 0U) memcpy(dst + v_off, pValues, size);
      return;
   }
   thunk_vkCmdPushConstants(commandBuffer, layout, stageFlags, offset, size, pValues);
}

static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdBindDescriptorSets(
   VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
   uint32_t firstSet, uint32_t descriptorSetCount, const VkDescriptorSet *pDescriptorSets,
   uint32_t dynamicOffsetCount, const uint32_t *pDynamicOffsets) {
   typedef struct { VkCommandBuffer commandBuffer; VkPipelineBindPoint pipelineBindPoint; VkPipelineLayout layout; uint32_t firstSet; uint32_t descriptorSetCount; uint64_t pDescriptorSets; uint32_t dynamicOffsetCount; uint64_t pDynamicOffsets; } _a_t;
   struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)commandBuffer;
   size_t ds_off = (sizeof(_a_t) + 7U) & ~7U;
   size_t ds_sz = (pDescriptorSets && descriptorSetCount > 0U) ? (size_t)descriptorSetCount * sizeof(VkDescriptorSet) : 0U;
   size_t do_off = (ds_off + ds_sz + 7U) & ~7U;
   size_t do_sz = (pDynamicOffsets && dynamicOffsetCount > 0U) ? (size_t)dynamicOffsetCount * sizeof(uint32_t) : 0U;
   uint32_t tot = (uint32_t)(do_off + do_sz);
   uint8_t *dst = (uint8_t *)thunk_tape_alloc_direct(cb, VK_THUNK_FN_vkCmdBindDescriptorSets, tot);
   if (dst) {
      _a_t *a = (_a_t *)dst;
      a->commandBuffer = (VkCommandBuffer)cb->hdr.remote;
      a->pipelineBindPoint = pipelineBindPoint;
      a->layout = layout;
      a->firstSet = firstSet;
      a->descriptorSetCount = descriptorSetCount;
      a->pDescriptorSets = ds_sz ? (uint64_t)(ds_off + 1U) : 0ULL;
      a->dynamicOffsetCount = dynamicOffsetCount;
      a->pDynamicOffsets = do_sz ? (uint64_t)(do_off + 1U) : 0ULL;
      if (ds_sz) memcpy(dst + ds_off, pDescriptorSets, ds_sz);
      if (do_sz) memcpy(dst + do_off, pDynamicOffsets, do_sz);
      return;
   }
   thunk_vkCmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount, pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);
}

static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdBindVertexBuffers(
   VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount,
   const VkBuffer *pBuffers, const VkDeviceSize *pOffsets) {
   typedef struct { VkCommandBuffer commandBuffer; uint32_t firstBinding; uint32_t bindingCount; uint64_t pBuffers; uint64_t pOffsets; } _a_t;
   struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)commandBuffer;
   size_t b_off = (sizeof(_a_t) + 7U) & ~7U;
   size_t b_sz = (pBuffers && bindingCount > 0U) ? (size_t)bindingCount * sizeof(VkBuffer) : 0U;
   size_t o_off = (b_off + b_sz + 7U) & ~7U;
   size_t o_sz = (pOffsets && bindingCount > 0U) ? (size_t)bindingCount * sizeof(VkDeviceSize) : 0U;
   uint32_t tot = (uint32_t)(o_off + o_sz);
   uint8_t *dst = (uint8_t *)thunk_tape_alloc_direct(cb, VK_THUNK_FN_vkCmdBindVertexBuffers, tot);
   if (dst) {
      _a_t *a = (_a_t *)dst;
      a->commandBuffer = (VkCommandBuffer)cb->hdr.remote;
      a->firstBinding = firstBinding;
      a->bindingCount = bindingCount;
      a->pBuffers = b_sz ? (uint64_t)(b_off + 1U) : 0ULL;
      a->pOffsets = o_sz ? (uint64_t)(o_off + 1U) : 0ULL;
      if (b_sz) memcpy(dst + b_off, pBuffers, b_sz);
      if (o_sz) memcpy(dst + o_off, pOffsets, o_sz);
      return;
   }
   thunk_vkCmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
}

static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdSetViewport(
   VkCommandBuffer commandBuffer, uint32_t firstViewport, uint32_t viewportCount, const VkViewport *pViewports) {
   typedef struct { VkCommandBuffer commandBuffer; uint32_t firstViewport; uint32_t viewportCount; uint64_t pViewports; } _a_t;
   struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)commandBuffer;
   size_t v_off = (sizeof(_a_t) + 7U) & ~7U;
   size_t v_sz = (pViewports && viewportCount > 0U) ? (size_t)viewportCount * sizeof(VkViewport) : 0U;
   uint32_t tot = (uint32_t)(v_off + v_sz);
   uint8_t *dst = (uint8_t *)thunk_tape_alloc_direct(cb, VK_THUNK_FN_vkCmdSetViewport, tot);
   if (dst) {
      _a_t *a = (_a_t *)dst;
      a->commandBuffer = (VkCommandBuffer)cb->hdr.remote;
      a->firstViewport = firstViewport;
      a->viewportCount = viewportCount;
      a->pViewports = v_sz ? (uint64_t)(v_off + 1U) : 0ULL;
      if (v_sz) memcpy(dst + v_off, pViewports, v_sz);
      return;
   }
   thunk_vkCmdSetViewport(commandBuffer, firstViewport, viewportCount, pViewports);
}

static VKAPI_ATTR void VKAPI_CALL thunk_fast_vkCmdSetScissor(
   VkCommandBuffer commandBuffer, uint32_t firstScissor, uint32_t scissorCount, const VkRect2D *pScissors) {
   typedef struct { VkCommandBuffer commandBuffer; uint32_t firstScissor; uint32_t scissorCount; uint64_t pScissors; } _a_t;
   struct thunk_cmdbuf *cb = (struct thunk_cmdbuf *)commandBuffer;
   size_t s_off = (sizeof(_a_t) + 7U) & ~7U;
   size_t s_sz = (pScissors && scissorCount > 0U) ? (size_t)scissorCount * sizeof(VkRect2D) : 0U;
   uint32_t tot = (uint32_t)(s_off + s_sz);
   uint8_t *dst = (uint8_t *)thunk_tape_alloc_direct(cb, VK_THUNK_FN_vkCmdSetScissor, tot);
   if (dst) {
      _a_t *a = (_a_t *)dst;
      a->commandBuffer = (VkCommandBuffer)cb->hdr.remote;
      a->firstScissor = firstScissor;
      a->scissorCount = scissorCount;
      a->pScissors = s_sz ? (uint64_t)(s_off + 1U) : 0ULL;
      if (s_sz) memcpy(dst + s_off, pScissors, s_sz);
      return;
   }
   thunk_vkCmdSetScissor(commandBuffer, firstScissor, scissorCount, pScissors);
}

static PFN_vkVoidFunction thunk_lookup_proc(const char *name) {
   if (!name) return NULL;
#define MAP(n) if (strcmp(name, #n) == 0) return (PFN_vkVoidFunction)thunk_##n
#define MAP_ALIAS(n, t) if (strcmp(name, #n) == 0) return (PFN_vkVoidFunction)thunk_##t
   MAP_ALIAS(vkCreateImage, fast_vkCreateImage);
   MAP_ALIAS(vkGetImageMemoryRequirements, fast_vkGetImageMemoryRequirements);
   MAP_ALIAS(vkGetImageMemoryRequirements2, fast_vkGetImageMemoryRequirements2);
   MAP_ALIAS(vkGetImageMemoryRequirements2KHR, fast_vkGetImageMemoryRequirements2);
   MAP_ALIAS(vkGetBufferMemoryRequirements, wrap_vkGetBufferMemoryRequirements);
   MAP_ALIAS(vkGetBufferMemoryRequirements2, wrap_vkGetBufferMemoryRequirements2);
   MAP_ALIAS(vkGetBufferMemoryRequirements2KHR, wrap_vkGetBufferMemoryRequirements2);
   MAP_ALIAS(vkGetDeviceBufferMemoryRequirements, wrap_vkGetDeviceBufferMemoryRequirements);
   MAP_ALIAS(vkGetDeviceBufferMemoryRequirementsKHR, wrap_vkGetDeviceBufferMemoryRequirements);
   MAP_ALIAS(vkGetDeviceImageMemoryRequirements, wrap_vkGetDeviceImageMemoryRequirements);
   MAP_ALIAS(vkGetDeviceImageMemoryRequirementsKHR, wrap_vkGetDeviceImageMemoryRequirements);
   MAP_ALIAS(vkCmdPushConstants, fast_vkCmdPushConstants);
   MAP_ALIAS(vkCmdBindDescriptorSets, fast_vkCmdBindDescriptorSets);
   MAP_ALIAS(vkCmdBindVertexBuffers, fast_vkCmdBindVertexBuffers);
   MAP_ALIAS(vkCmdSetViewport, fast_vkCmdSetViewport);
   MAP_ALIAS(vkCmdSetScissor, fast_vkCmdSetScissor);
   MAP_ALIAS(vkGetPhysicalDeviceMemoryProperties, cached_vkGetPhysicalDeviceMemoryProperties);
   MAP_ALIAS(vkGetPhysicalDeviceMemoryProperties2, cached_vkGetPhysicalDeviceMemoryProperties2);
   MAP_ALIAS(vkGetPhysicalDeviceMemoryProperties2KHR, cached_vkGetPhysicalDeviceMemoryProperties2);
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
   MAP_ALIAS(vkDestroyBufferView, async_vkDestroyBufferView);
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
   MAP_ALIAS(vkSetDebugUtilsObjectNameEXT, fast_vkSetDebugUtilsObjectNameEXT);
   MAP_ALIAS(vkSetDebugUtilsObjectTagEXT, fast_vkSetDebugUtilsObjectTagEXT);
   MAP_ALIAS(vkQueueBeginDebugUtilsLabelEXT, fast_vkQueueBeginDebugUtilsLabelEXT);
   MAP_ALIAS(vkQueueEndDebugUtilsLabelEXT, fast_vkQueueEndDebugUtilsLabelEXT);
   MAP_ALIAS(vkQueueInsertDebugUtilsLabelEXT, fast_vkQueueInsertDebugUtilsLabelEXT);
   MAP_ALIAS(vkCmdBeginDebugUtilsLabelEXT, fast_vkCmdBeginDebugUtilsLabelEXT);
   MAP_ALIAS(vkCmdEndDebugUtilsLabelEXT, fast_vkCmdEndDebugUtilsLabelEXT);
   MAP_ALIAS(vkCmdInsertDebugUtilsLabelEXT, fast_vkCmdInsertDebugUtilsLabelEXT);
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
   MAP_ALIAS(vkWaitForPresentKHR, client_vkWaitForPresentKHR);
   MAP(vkSetLatencySleepModeNV);
   MAP(vkLatencySleepNV);
   MAP(vkSetLatencyMarkerNV);
   MAP(vkGetLatencyTimingsNV);
   MAP(vkQueueNotifyOutOfBandNV);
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
