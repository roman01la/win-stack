/*
 * mock_vulkan_icd.c
 *
 * Pure-CPU arm64 mock Vulkan ICD + nvk_macos_bridge_* provider for offline
 * testing of nvk-vkd and libvulkan_nouveau_thunk.dylib.
 *
 * ZERO access to NVGPUDirect.kext or any GPU hardware.
 */
#define _DARWIN_C_SOURCE
#define VK_USE_PLATFORM_METAL_EXT 1
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>
#include <vulkan/vk_icd.h>

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "vk_thunk_proto.h"

/* Must match mesa-nvk-macos/src/nouveau/vulkan/nvk_macos_host_bridge.h */
struct nvk_macos_device_bridge_info {
   uint32_t cls_eng3d;
   uint32_t min_cbuf_alignment;
   uint32_t min_ssbo_alignment;
   uint32_t ssbo_bounds_check_alignment;
   uint32_t max_cbuf_size;
   uint32_t cbuf_mode;
   uint32_t sampled_desc_size;
   uint32_t storage_desc_size;
   uint32_t buffer_desc_size;
   uint32_t as_desc_size;
   uint32_t sem_irq_epoch_offset;
   uint32_t shadow_chunk_shift;
};

struct nvk_macos_mem_bridge_info {
   uint32_t kind;
   uint32_t slab_id;
   uint64_t size_B;
   uint64_t slab_off;
   uint64_t slab_size;
   uint64_t bar1_off;
   uint64_t shadow_shm_total_B;
   uint64_t shadow_ext_meta_off;
   uint32_t shadow_num_chunks;
   uint32_t shadow_dirty_words;
};

struct nvk_macos_iview_bridge_info {
   uint8_t  plane_count;
   uint8_t  _pad[3];
   uint32_t sampled_desc_index[3];
   uint32_t storage_desc_index;
};

struct nvk_macos_sampler_bridge_info {
   uint8_t  plane_count;
   uint8_t  _pad[3];
   uint32_t desc_index[3];
};

static inline uint64_t fnv1a_init(void) { return 14695981039346656037ULL; }
static inline uint64_t fnv1a_mix(uint64_t h, const void *data, size_t len) {
   const uint8_t *p = (const uint8_t *)data;
   for (size_t i = 0; i < len; i++) {
      h ^= p[i];
      h *= 1099511628211ULL;
   }
   return h;
}
static inline uint64_t fnv1a_u32(uint64_t h, uint32_t v) { return fnv1a_mix(h, &v, 4); }
static inline uint64_t fnv1a_u64(uint64_t h, uint64_t v) { return fnv1a_mix(h, &v, 8); }

static uint64_t g_shm_seq = 0;

static int make_unlinked_shm(size_t size, void **out_ptr, const char *tag) {
   char name[64];
   uint64_t seq = __atomic_add_fetch(&g_shm_seq, 1, __ATOMIC_RELAXED);
   snprintf(name, sizeof(name), "/nvkm_%s_%d_%llu", tag, (int)getpid(), (unsigned long long)seq);
   int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
   if (fd < 0) return -1;
   shm_unlink(name);
   int fl = fcntl(fd, F_GETFD);
   if (fl >= 0) fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
   if (ftruncate(fd, (off_t)size) != 0) { close(fd); return -1; }
   void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
   if (p == MAP_FAILED) { close(fd); return -1; }
   memset(p, 0, size);
   *out_ptr = p;
   return fd;
}

static int dup_cloexec(int fd) {
   if (fd < 0) return -1;
   int d = fcntl(fd, F_DUPFD_CLOEXEC, 0);
   return d;
}

/* Mock objects */
struct mock_instance {
   VK_LOADER_DATA loader;
   uint32_t magic;
};

struct mock_pdev {
   VK_LOADER_DATA loader;
   struct mock_instance *inst;
};

struct mock_mem {
   uint32_t kind; /* 1=GART, 3=VRAM_SHADOW */
   uint64_t size;
   uint64_t slab_off;
   int      shadow_fd;
   uint8_t *shadow_base;
   uint64_t shadow_total;
   uint64_t shadow_meta_off;
   uint32_t shadow_num_chunks;
   uint32_t shadow_dirty_words;
   uint64_t last_verified_digest;
   uint32_t last_dirty_chunks;
   struct mock_mem *next;
};

struct mock_buf {
   uint64_t size;
   uint64_t bda;
   struct mock_mem *mem;
   uint64_t mem_off;
};

struct mock_iview {
   struct nvk_macos_iview_bridge_info info;
};

struct mock_sampler {
   struct nvk_macos_sampler_bridge_info info;
};

struct mock_sem {
   uint32_t sem_id;
   uint64_t value;
};

struct mock_cmdpool {
   uint32_t qfi;
};

struct mock_cmdbuf {
   VK_LOADER_DATA loader;
   struct mock_device *dev;
   uint64_t digest;
   uint32_t cmd_count;
   struct mock_qpool *bound_qp;
};

struct mock_qpool {
   uint64_t values[16];
};

struct mock_queue {
   VK_LOADER_DATA loader;
   struct mock_device *dev;
};

struct mock_device {
   VK_LOADER_DATA loader;
   struct mock_pdev *pd;
   pthread_mutex_t lock;

   int      gart_fd;
   uint8_t *gart_base;
   size_t   gart_size;
   size_t   gart_cursor;

   int      sem_fd;
   uint8_t *sem_base;
   size_t   sem_size;
   uint32_t next_sem_id;

   uint32_t next_iview_idx;
   uint32_t next_sampler_idx;
   uint64_t next_bda;
   uint64_t last_cmd_digest;
   uint32_t last_cmd_count;
   uint32_t shadow_dirty_seen;
   uint64_t shadow_data_digest;

   struct mock_mem *mems;
   struct mock_queue queue;
};

static const VkExtensionProperties k_dev_exts[] = {
   { VK_KHR_SWAPCHAIN_EXTENSION_NAME, 70 },
   { VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME, 1 },
   { VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME, 1 },
   { VK_KHR_MAP_MEMORY_2_EXTENSION_NAME, 1 },
   { VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, 13 },
   { VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, 1 },
   { VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME, 1 },
   { VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME, 1 },
   { VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME, 1 },
   { VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME, 2 },
   { VK_KHR_COPY_COMMANDS_2_EXTENSION_NAME, 1 },
};

static const VkExtensionProperties k_inst_exts[] = {
   { VK_KHR_SURFACE_EXTENSION_NAME, 25 },
   { VK_EXT_METAL_SURFACE_EXTENSION_NAME, 1 },
   { VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, 1 },
   { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 2 },
};

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkEnumerateInstanceExtensionProperties(
   const char *pLayerName, uint32_t *pCount, VkExtensionProperties *pProps) {
   (void)pLayerName;
   uint32_t n = (uint32_t)(sizeof(k_inst_exts) / sizeof(k_inst_exts[0]));
   if (!pProps) { *pCount = n; return VK_SUCCESS; }
   uint32_t c = *pCount < n ? *pCount : n;
   memcpy(pProps, k_inst_exts, c * sizeof(VkExtensionProperties));
   *pCount = c;
   return c < n ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkEnumerateDeviceExtensionProperties(
   VkPhysicalDevice pd, const char *pLayerName, uint32_t *pCount, VkExtensionProperties *pProps) {
   (void)pd; (void)pLayerName;
   uint32_t n = (uint32_t)(sizeof(k_dev_exts) / sizeof(k_dev_exts[0]));
   if (!pProps) { *pCount = n; return VK_SUCCESS; }
   uint32_t c = *pCount < n ? *pCount : n;
   memcpy(pProps, k_dev_exts, c * sizeof(VkExtensionProperties));
   *pCount = c;
   return c < n ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateInstance(
   const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *alloc, VkInstance *out) {
   (void)ci; (void)alloc;
   struct mock_instance *in = calloc(1, sizeof(*in));
   set_loader_magic_value(in);
   in->magic = 0x4D4F434BU;
   *out = (VkInstance)in;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkDestroyInstance(VkInstance inst, const VkAllocationCallbacks *alloc) {
   (void)alloc;
   free(inst);
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkEnumeratePhysicalDevices(
   VkInstance inst, uint32_t *pCount, VkPhysicalDevice *pDevices) {
   if (!pDevices) { *pCount = 1; return VK_SUCCESS; }
   if (*pCount == 0) return VK_INCOMPLETE;
   struct mock_pdev *pd = calloc(1, sizeof(*pd));
   set_loader_magic_value(pd);
   pd->inst = (struct mock_instance *)inst;
   pDevices[0] = (VkPhysicalDevice)pd;
   *pCount = 1;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceProperties(
   VkPhysicalDevice pd, VkPhysicalDeviceProperties *pProps) {
   (void)pd;
   memset(pProps, 0, sizeof(*pProps));
   pProps->apiVersion = VK_API_VERSION_1_3;
   pProps->driverVersion = 0x01020304U;
   pProps->vendorID = 0x10DE;
   pProps->deviceID = 0x2F04;
   pProps->deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
   snprintf(pProps->deviceName, sizeof(pProps->deviceName), "Mock RTX 5070 (arm64 nvk-vkd)");
   pProps->limits.maxMemoryAllocationCount = 4096;
   pProps->limits.maxPushConstantsSize = 256;
   pProps->limits.minUniformBufferOffsetAlignment = 64;
   pProps->limits.minStorageBufferOffsetAlignment = 16;
   pProps->limits.timestampPeriod = 1.0f;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceProperties2(
   VkPhysicalDevice pd, VkPhysicalDeviceProperties2 *pProps) {
   mock_vkGetPhysicalDeviceProperties(pd, &pProps->properties);
   for (VkBaseOutStructure *n = pProps->pNext; n; n = n->pNext) {
      if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT) {
         VkPhysicalDeviceDescriptorBufferPropertiesEXT *db = (VkPhysicalDeviceDescriptorBufferPropertiesEXT *)n;
         db->combinedImageSamplerDescriptorSize = 4;
         db->sampledImageDescriptorSize = 4;
         db->storageImageDescriptorSize = 4;
         db->inputAttachmentDescriptorSize = 4;
         db->uniformBufferDescriptorSize = 16;
         db->storageBufferDescriptorSize = 16;
         db->samplerDescriptorSize = 4;
         db->accelerationStructureDescriptorSize = 8;
         db->descriptorBufferOffsetAlignment = 64;
      } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT) {
         VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *mp = (VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *)n;
         mp->minPlacedMemoryMapAlignment = 16384;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceFeatures(
   VkPhysicalDevice pd, VkPhysicalDeviceFeatures *pFeatures) {
   (void)pd;
   memset(pFeatures, 0, sizeof(*pFeatures));
   pFeatures->shaderInt64 = VK_TRUE;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceFeatures2(
   VkPhysicalDevice pd, VkPhysicalDeviceFeatures2 *pFeatures) {
   mock_vkGetPhysicalDeviceFeatures(pd, &pFeatures->features);
   for (VkBaseOutStructure *n = pFeatures->pNext; n; n = n->pNext) {
      if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
         VkPhysicalDeviceVulkan12Features *f = (VkPhysicalDeviceVulkan12Features *)n;
         f->bufferDeviceAddress = VK_TRUE;
         f->timelineSemaphore = VK_TRUE;
         f->descriptorIndexing = VK_TRUE;
      } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT) {
         VkPhysicalDeviceDescriptorBufferFeaturesEXT *f = (VkPhysicalDeviceDescriptorBufferFeaturesEXT *)n;
         f->descriptorBuffer = VK_TRUE;
      } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT) {
         VkPhysicalDeviceMapMemoryPlacedFeaturesEXT *f = (VkPhysicalDeviceMapMemoryPlacedFeaturesEXT *)n;
         f->memoryMapPlaced = VK_TRUE;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceMemoryProperties(
   VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties *pMem) {
   (void)pd;
   memset(pMem, 0, sizeof(*pMem));
   pMem->memoryHeapCount = 2;
   pMem->memoryHeaps[0].size = 12ULL << 30;
   pMem->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
   pMem->memoryHeaps[1].size = 8ULL << 30;
   pMem->memoryHeaps[1].flags = 0;

   pMem->memoryTypeCount = 2;
   /* type 0: GART (host visible/coherent) */
   pMem->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pMem->memoryTypes[0].heapIndex = 1;
   /* type 1: VRAM_SHADOW (device local + host visible) */
   pMem->memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   pMem->memoryTypes[1].heapIndex = 0;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2 *pMem) {
   mock_vkGetPhysicalDeviceMemoryProperties(pd, &pMem->memoryProperties);
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceQueueFamilyProperties(
   VkPhysicalDevice pd, uint32_t *pCount, VkQueueFamilyProperties *pProps) {
   (void)pd;
   if (!pProps) { *pCount = 2; return; }
   uint32_t n = *pCount < 2 ? *pCount : 2;
   for (uint32_t i = 0; i < n; i++) {
      memset(&pProps[i], 0, sizeof(VkQueueFamilyProperties));
      pProps[i].queueFlags = (i == 0)
         ? (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)
         : VK_QUEUE_TRANSFER_BIT;
      pProps[i].queueCount = 1;
      pProps[i].timestampValidBits = 64;
      pProps[i].minImageTransferGranularity = (VkExtent3D){ 1, 1, 1 };
   }
   *pCount = n;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice pd, uint32_t *pCount, VkQueueFamilyProperties2 *pProps) {
   if (!pProps) { mock_vkGetPhysicalDeviceQueueFamilyProperties(pd, pCount, NULL); return; }
   VkQueueFamilyProperties tmp[4];
   uint32_t n = *pCount < 4 ? *pCount : 4;
   mock_vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, tmp);
   for (uint32_t i = 0; i < n; i++) pProps[i].queueFamilyProperties = tmp[i];
   *pCount = n;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateDevice(
   VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *alloc, VkDevice *out) {
   (void)ci; (void)alloc;
   struct mock_device *dev = calloc(1, sizeof(*dev));
   set_loader_magic_value(dev);
   dev->pd = (struct mock_pdev *)pd;
   pthread_mutex_init(&dev->lock, NULL);
   dev->gart_size = 16ULL << 20;
   dev->gart_fd = make_unlinked_shm(dev->gart_size, (void **)&dev->gart_base, "gart");
   dev->sem_size = 1ULL << 20;
   dev->sem_fd = make_unlinked_shm(dev->sem_size, (void **)&dev->sem_base, "sem");
   dev->next_sem_id = 1;
   dev->next_iview_idx = 17;
   dev->next_sampler_idx = 5;
   dev->next_bda = 0x100000000ULL;
   set_loader_magic_value(&dev->queue);
   dev->queue.dev = dev;
   *out = (VkDevice)dev;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks *alloc) {
   (void)alloc;
   if (!device) return;
   struct mock_device *dev = (struct mock_device *)device;
   for (struct mock_mem *m = dev->mems; m; ) {
      struct mock_mem *nx = m->next;
      if (m->shadow_base) munmap(m->shadow_base, (size_t)m->shadow_total);
      if (m->shadow_fd >= 0) close(m->shadow_fd);
      free(m);
      m = nx;
   }
   if (dev->gart_base) munmap(dev->gart_base, dev->gart_size);
   if (dev->gart_fd >= 0) close(dev->gart_fd);
   if (dev->sem_base) munmap(dev->sem_base, dev->sem_size);
   if (dev->sem_fd >= 0) close(dev->sem_fd);
   pthread_mutex_destroy(&dev->lock);
   free(dev);
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetDeviceQueue(
   VkDevice device, uint32_t qfi, uint32_t qi, VkQueue *out) {
   (void)qfi; (void)qi;
   *out = (VkQueue)&((struct mock_device *)device)->queue;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkDeviceWaitIdle(VkDevice d) { (void)d; return VK_SUCCESS; }
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkQueueWaitIdle(VkQueue q) { (void)q; return VK_SUCCESS; }

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkAllocateMemory(
   VkDevice device, const VkMemoryAllocateInfo *ai, const VkAllocationCallbacks *alloc, VkDeviceMemory *out) {
   (void)alloc;
   struct mock_device *dev = (struct mock_device *)device;
   struct mock_mem *m = calloc(1, sizeof(*m));
   m->shadow_fd = -1;
   uint64_t sz = (ai->allocationSize + 16383ULL) & ~16383ULL;
   if (sz == 0) sz = 16384;
   m->size = sz;

   pthread_mutex_lock(&dev->lock);
   if (ai->memoryTypeIndex == 1) {
      /* VRAM_SHADOW with unlinked POSIX shm + nvk_thunk_shadow_ext_meta */
      uint32_t num_chunks = (uint32_t)((sz + 65535ULL) >> 16);
      uint32_t dirty_words = (num_chunks + 63U) >> 6;
      size_t meta_sz = (16U + dirty_words * 8U + 16383U) & ~16383U;
      size_t total = (size_t)sz + meta_sz;
      m->kind = NVK_THUNK_MEM_VRAM_SHADOW;
      m->shadow_total = total;
      m->shadow_meta_off = sz;
      m->shadow_num_chunks = num_chunks;
      m->shadow_dirty_words = dirty_words;
      m->shadow_fd = make_unlinked_shm(total, (void **)&m->shadow_base, "shd");
      if (m->shadow_base) {
         struct nvk_thunk_shadow_ext_meta *ext = (struct nvk_thunk_shadow_ext_meta *)(m->shadow_base + sz);
         ext->magic = NVK_THUNK_SHADOW_META_MAGIC;
         ext->num_chunks = num_chunks;
         ext->dirty_words = dirty_words;
         ext->has_dirty = 0;
      }
   } else {
      m->kind = NVK_THUNK_MEM_GART;
      if (dev->gart_cursor + sz > dev->gart_size) {
         pthread_mutex_unlock(&dev->lock);
         free(m);
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      m->slab_off = dev->gart_cursor;
      dev->gart_cursor += sz;
   }
   m->next = dev->mems;
   dev->mems = m;
   pthread_mutex_unlock(&dev->lock);

   *out = (VkDeviceMemory)(uintptr_t)m;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkFreeMemory(
   VkDevice device, VkDeviceMemory mem, const VkAllocationCallbacks *alloc) {
   (void)device; (void)mem; (void)alloc;
   /* Freed on vkDestroyDevice for simplicity */
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkFlushMappedMemoryRanges(
   VkDevice device, uint32_t count, const VkMappedMemoryRange *ranges) {
   struct mock_device *dev = (struct mock_device *)device;
   pthread_mutex_lock(&dev->lock);
   for (uint32_t i = 0; i < count; i++) {
      struct mock_mem *m = (struct mock_mem *)(uintptr_t)ranges[i].memory;
      if (m && m->kind == NVK_THUNK_MEM_VRAM_SHADOW && m->shadow_base) {
         struct nvk_thunk_shadow_ext_meta *ext =
            (struct nvk_thunk_shadow_ext_meta *)(m->shadow_base + m->shadow_meta_off);
         if (ext->magic == NVK_THUNK_SHADOW_META_MAGIC && __atomic_load_n(&ext->has_dirty, __ATOMIC_ACQUIRE)) {
            uint32_t dirty_cnt = 0;
            for (uint32_t w = 0; w < ext->dirty_words; w++) {
               uint64_t bits = __atomic_exchange_n(&ext->dirty_bits[w], 0ULL, __ATOMIC_ACQ_REL);
               dirty_cnt += (uint32_t)__builtin_popcountll(bits);
            }
            __atomic_store_n(&ext->has_dirty, 0U, __ATOMIC_RELEASE);
            dev->shadow_dirty_seen += dirty_cnt;
            dev->shadow_data_digest = fnv1a_mix(fnv1a_init(), m->shadow_base, (size_t)m->size);
         }
      }
   }
   pthread_mutex_unlock(&dev->lock);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateBuffer(
   VkDevice d, const VkBufferCreateInfo *ci, const VkAllocationCallbacks *a, VkBuffer *out) {
   (void)d; (void)a;
   struct mock_buf *b = calloc(1, sizeof(*b));
   b->size = ci->size;
   *out = (VkBuffer)(uintptr_t)b;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkDestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks *a) {
   (void)d; (void)a; free((void *)(uintptr_t)b);
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetBufferMemoryRequirements(
   VkDevice d, VkBuffer b, VkMemoryRequirements *mr) {
   (void)d;
   struct mock_buf *mb = (struct mock_buf *)(uintptr_t)b;
   mr->size = (mb->size + 16383ULL) & ~16383ULL;
   mr->alignment = 16384;
   mr->memoryTypeBits = 0x3;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkBindBufferMemory(
   VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize off) {
   struct mock_device *dev = (struct mock_device *)d;
   struct mock_buf *mb = (struct mock_buf *)(uintptr_t)b;
   mb->mem = (struct mock_mem *)(uintptr_t)m;
   mb->mem_off = off;
   pthread_mutex_lock(&dev->lock);
   mb->bda = dev->next_bda;
   dev->next_bda += (mb->size + 4095ULL) & ~4095ULL;
   pthread_mutex_unlock(&dev->lock);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkDeviceAddress VKAPI_CALL mock_vkGetBufferDeviceAddress(
   VkDevice d, const VkBufferDeviceAddressInfo *info) {
   (void)d;
   struct mock_buf *mb = (struct mock_buf *)(uintptr_t)info->buffer;
   return mb ? mb->bda : 0;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateImage(
   VkDevice d, const VkImageCreateInfo *ci, const VkAllocationCallbacks *a, VkImage *out) {
   (void)d; (void)ci; (void)a;
   *out = (VkImage)(uintptr_t)calloc(1, 64);
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkDestroyImage(VkDevice d, VkImage im, const VkAllocationCallbacks *a) {
   (void)d; (void)a; free((void *)(uintptr_t)im);
}
static VKAPI_ATTR void VKAPI_CALL mock_vkGetImageMemoryRequirements(
   VkDevice d, VkImage im, VkMemoryRequirements *mr) {
   (void)d; (void)im;
   mr->size = 64 * 1024;
   mr->alignment = 16384;
   mr->memoryTypeBits = 0x3;
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkBindImageMemory(
   VkDevice d, VkImage im, VkDeviceMemory m, VkDeviceSize off) {
   (void)d; (void)im; (void)m; (void)off;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateImageView(
   VkDevice d, const VkImageViewCreateInfo *ci, const VkAllocationCallbacks *a, VkImageView *out) {
   (void)ci; (void)a;
   struct mock_device *dev = (struct mock_device *)d;
   struct mock_iview *v = calloc(1, sizeof(*v));
   pthread_mutex_lock(&dev->lock);
   uint32_t idx = dev->next_iview_idx++;
   pthread_mutex_unlock(&dev->lock);
   v->info.plane_count = 1;
   v->info.sampled_desc_index[0] = idx;
   v->info.storage_desc_index = idx + 1000;
   *out = (VkImageView)(uintptr_t)v;
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkDestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks *a) {
   (void)d; (void)a; free((void *)(uintptr_t)v);
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateSampler(
   VkDevice d, const VkSamplerCreateInfo *ci, const VkAllocationCallbacks *a, VkSampler *out) {
   (void)ci; (void)a;
   struct mock_device *dev = (struct mock_device *)d;
   struct mock_sampler *s = calloc(1, sizeof(*s));
   pthread_mutex_lock(&dev->lock);
   uint32_t idx = dev->next_sampler_idx++;
   pthread_mutex_unlock(&dev->lock);
   s->info.plane_count = 1;
   s->info.desc_index[0] = idx;
   *out = (VkSampler)(uintptr_t)s;
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkDestroySampler(VkDevice d, VkSampler s, const VkAllocationCallbacks *a) {
   (void)d; (void)a; free((void *)(uintptr_t)s);
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateSemaphore(
   VkDevice d, const VkSemaphoreCreateInfo *ci, const VkAllocationCallbacks *a, VkSemaphore *out) {
   (void)ci; (void)a;
   struct mock_device *dev = (struct mock_device *)d;
   struct mock_sem *s = calloc(1, sizeof(*s));
   pthread_mutex_lock(&dev->lock);
   s->sem_id = dev->next_sem_id++;
   pthread_mutex_unlock(&dev->lock);
   *out = (VkSemaphore)(uintptr_t)s;
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkDestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks *a) {
   (void)d; (void)a; free((void *)(uintptr_t)s);
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkGetSemaphoreCounterValue(
   VkDevice d, VkSemaphore sem, uint64_t *pVal) {
   struct mock_device *dev = (struct mock_device *)d;
   struct mock_sem *s = (struct mock_sem *)(uintptr_t)sem;
   *pVal = __atomic_load_n((uint64_t *)(dev->sem_base + (size_t)s->sem_id * 16U), __ATOMIC_ACQUIRE);
   return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkWaitSemaphores(
   VkDevice d, const VkSemaphoreWaitInfo *wi, uint64_t timeout) {
   (void)d; (void)wi; (void)timeout;
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateQueryPool(
   VkDevice d, const VkQueryPoolCreateInfo *ci, const VkAllocationCallbacks *a, VkQueryPool *out) {
   (void)d; (void)ci; (void)a;
   *out = (VkQueryPool)(uintptr_t)calloc(1, sizeof(struct mock_qpool));
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkDestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks *a) {
   (void)d; (void)a; free((void *)(uintptr_t)qp);
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkGetQueryPoolResults(
   VkDevice d, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount,
   size_t dataSize, void *pData, VkDeviceSize stride, VkQueryResultFlags flags) {
   (void)stride; (void)flags;
   struct mock_device *dev = (struct mock_device *)d;
   struct mock_qpool *mq = (struct mock_qpool *)(uintptr_t)qp;
   if (firstQuery == 0xF00DU && queryCount == 1 && dataSize >= 16) {
      uint64_t out[2] = { dev->shadow_dirty_seen, dev->shadow_data_digest };
      memcpy(pData, out, 16);
      return VK_SUCCESS;
   }
   for (uint32_t i = 0; i < queryCount && firstQuery + i < 16 && (i + 1) * 8 <= dataSize; i++)
      ((uint64_t *)pData)[i] = mq->values[firstQuery + i];
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL mock_vkCreateCommandPool(
   VkDevice d, const VkCommandPoolCreateInfo *ci, const VkAllocationCallbacks *a, VkCommandPool *out) {
   (void)d; (void)a;
   struct mock_cmdpool *cp = calloc(1, sizeof(*cp));
   cp->qfi = ci->queueFamilyIndex;
   *out = (VkCommandPool)(uintptr_t)cp;
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkDestroyCommandPool(VkDevice d, VkCommandPool cp, const VkAllocationCallbacks *a) {
   (void)d; (void)a; free((void *)(uintptr_t)cp);
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkAllocateCommandBuffers(
   VkDevice d, const VkCommandBufferAllocateInfo *ai, VkCommandBuffer *out) {
   struct mock_device *dev = (struct mock_device *)d;
   for (uint32_t i = 0; i < ai->commandBufferCount; i++) {
      struct mock_cmdbuf *cb = calloc(1, sizeof(*cb));
      set_loader_magic_value(cb);
      cb->dev = dev;
      cb->digest = fnv1a_init();
      out[i] = (VkCommandBuffer)cb;
   }
   return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkFreeCommandBuffers(
   VkDevice d, VkCommandPool cp, uint32_t count, const VkCommandBuffer *cbs) {
   (void)d; (void)cp;
   for (uint32_t i = 0; i < count; i++) free((void *)cbs[i]);
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkBeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *bi) {
   (void)bi;
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_init();
   m->cmd_count = 0;
   return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkEndCommandBuffer(VkCommandBuffer cb) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   if (m->bound_qp) {
      m->bound_qp->values[0] = m->digest;
      m->bound_qp->values[1] = m->cmd_count;
   }
   return VK_SUCCESS;
}

/* Command recording hooks updating exact FNV-1a digest matching test_vk_thunk.m */
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdBindPipeline(
   VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline pipe) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 1);
   m->digest = fnv1a_u32(m->digest, (uint32_t)bp);
   m->digest = fnv1a_u64(m->digest, (uint64_t)pipe);
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdBindDescriptorBuffersEXT(
   VkCommandBuffer cb, uint32_t count, const VkDescriptorBufferBindingInfoEXT *infos) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 2);
   m->digest = fnv1a_u32(m->digest, count);
   for (uint32_t i = 0; i < count; i++) {
      m->digest = fnv1a_u64(m->digest, infos[i].address);
      m->digest = fnv1a_u32(m->digest, infos[i].usage);
   }
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdSetDescriptorBufferOffsetsEXT(
   VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout,
   uint32_t firstSet, uint32_t setCount, const uint32_t *bufIndices, const VkDeviceSize *offsets) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 3);
   m->digest = fnv1a_u32(m->digest, (uint32_t)bp);
   m->digest = fnv1a_u64(m->digest, (uint64_t)layout);
   m->digest = fnv1a_u32(m->digest, firstSet);
   m->digest = fnv1a_u32(m->digest, setCount);
   for (uint32_t i = 0; i < setCount; i++) {
      m->digest = fnv1a_u32(m->digest, bufIndices[i]);
      m->digest = fnv1a_u64(m->digest, offsets[i]);
   }
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdPushConstants(
   VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages,
   uint32_t offset, uint32_t size, const void *pValues) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 4);
   m->digest = fnv1a_u64(m->digest, (uint64_t)layout);
   m->digest = fnv1a_u32(m->digest, stages);
   m->digest = fnv1a_u32(m->digest, offset);
   m->digest = fnv1a_u32(m->digest, size);
   m->digest = fnv1a_mix(m->digest, pValues, size);
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdBeginRendering(
   VkCommandBuffer cb, const VkRenderingInfo *ri) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 5);
   m->digest = fnv1a_u32(m->digest, ri->renderArea.extent.width);
   m->digest = fnv1a_u32(m->digest, ri->renderArea.extent.height);
   m->digest = fnv1a_u32(m->digest, ri->colorAttachmentCount);
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdPipelineBarrier2(
   VkCommandBuffer cb, const VkDependencyInfo *di) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 6);
   m->digest = fnv1a_u32(m->digest, di->memoryBarrierCount);
   for (uint32_t i = 0; i < di->memoryBarrierCount; i++) {
      m->digest = fnv1a_u64(m->digest, di->pMemoryBarriers[i].srcStageMask);
      m->digest = fnv1a_u64(m->digest, di->pMemoryBarriers[i].dstStageMask);
   }
   m->digest = fnv1a_u32(m->digest, di->pNext != NULL ? 1U : 0U);
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdDrawIndexed(
   VkCommandBuffer cb, uint32_t idxCount, uint32_t instCount, uint32_t firstIdx, int32_t vtxOff, uint32_t firstInst) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 7);
   m->digest = fnv1a_u32(m->digest, idxCount);
   m->digest = fnv1a_u32(m->digest, instCount);
   m->digest = fnv1a_u32(m->digest, firstIdx);
   m->digest = fnv1a_u32(m->digest, (uint32_t)vtxOff);
   m->digest = fnv1a_u32(m->digest, firstInst);
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdTraceRaysKHR(
   VkCommandBuffer cb,
   const VkStridedDeviceAddressRegionKHR *rgen,
   const VkStridedDeviceAddressRegionKHR *miss,
   const VkStridedDeviceAddressRegionKHR *hit,
   const VkStridedDeviceAddressRegionKHR *call,
   uint32_t w, uint32_t h, uint32_t d) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 8);
   m->digest = fnv1a_u64(m->digest, rgen->deviceAddress);
   m->digest = fnv1a_u64(m->digest, miss->deviceAddress);
   m->digest = fnv1a_u64(m->digest, hit->deviceAddress);
   m->digest = fnv1a_u64(m->digest, call->deviceAddress);
   m->digest = fnv1a_u32(m->digest, w);
   m->digest = fnv1a_u32(m->digest, h);
   m->digest = fnv1a_u32(m->digest, d);
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdBuildAccelerationStructuresKHR(
   VkCommandBuffer cb, uint32_t infoCount,
   const VkAccelerationStructureBuildGeometryInfoKHR *infos,
   const VkAccelerationStructureBuildRangeInfoKHR *const *ranges) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 9);
   m->digest = fnv1a_u32(m->digest, infoCount);
   for (uint32_t i = 0; i < infoCount; i++) {
      m->digest = fnv1a_u32(m->digest, (uint32_t)infos[i].type);
      m->digest = fnv1a_u32(m->digest, infos[i].geometryCount);
      for (uint32_t g = 0; g < infos[i].geometryCount; g++)
         m->digest = fnv1a_u32(m->digest, ranges[i][g].primitiveCount);
   }
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdEndRendering(VkCommandBuffer cb) {
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->digest = fnv1a_u32(m->digest, 10);
   m->cmd_count++;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdWriteTimestamp(
   VkCommandBuffer cb, VkPipelineStageFlagBits stage, VkQueryPool qp, uint32_t query) {
   (void)stage; (void)query;
   struct mock_cmdbuf *m = (struct mock_cmdbuf *)cb;
   m->bound_qp = (struct mock_qpool *)(uintptr_t)qp;
}
static VKAPI_ATTR void VKAPI_CALL mock_vkCmdCopyImageToBuffer2(
   VkCommandBuffer cb, const VkCopyImageToBufferInfo2 *ci) {
   (void)cb; (void)ci;
}
static VKAPI_ATTR VkResult VKAPI_CALL mock_vkQueueSubmit2(
   VkQueue queue, uint32_t count, const VkSubmitInfo2 *submits, VkFence fence) {
   (void)fence;
   struct mock_device *dev = ((struct mock_queue *)queue)->dev;
   for (uint32_t i = 0; i < count; i++) {
      for (uint32_t s = 0; s < submits[i].signalSemaphoreInfoCount; s++) {
         struct mock_sem *ms = (struct mock_sem *)(uintptr_t)submits[i].pSignalSemaphoreInfos[s].semaphore;
         uint64_t val = submits[i].pSignalSemaphoreInfos[s].value;
         if (ms && dev->sem_base && (size_t)ms->sem_id * 16U + 8U <= dev->sem_size)
            __atomic_store_n((uint64_t *)(dev->sem_base + (size_t)ms->sem_id * 16U), val, __ATOMIC_RELEASE);
      }
   }
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL mock_vkGetDescriptorEXT(
   VkDevice d, const VkDescriptorGetInfoEXT *info, size_t sz, void *out) {
   (void)d; (void)info;
   memset(out, 0xAB, sz);
}

/* Host bridge exports matching nvk_macos_host_bridge.h */
__attribute__((visibility("default")))
int nvk_macos_bridge_query_device(VkDevice device, struct nvk_macos_device_bridge_info *out) {
   (void)device;
   memset(out, 0, sizeof(*out));
   out->cls_eng3d = 0xCE97U;
   out->min_cbuf_alignment = 64;
   out->min_ssbo_alignment = 16;
   out->ssbo_bounds_check_alignment = 4;
   out->max_cbuf_size = 65536;
   out->cbuf_mode = 2; /* Blackwell cbuf2 */
   out->sampled_desc_size = 4;
   out->storage_desc_size = 4;
   out->buffer_desc_size = 16;
   out->as_desc_size = 8;
   out->sem_irq_epoch_offset = 1024;
   out->shadow_chunk_shift = 16;
   return 0;
}

__attribute__((visibility("default")))
int nvk_macos_bridge_query_mem(VkDevice device, VkDeviceMemory memory,
                               struct nvk_macos_mem_bridge_info *out,
                               bool want_fd, int *out_dup_fd) {
   struct mock_device *dev = (struct mock_device *)device;
   struct mock_mem *m = (struct mock_mem *)(uintptr_t)memory;
   memset(out, 0, sizeof(*out));
   if (out_dup_fd) *out_dup_fd = -1;
   out->kind = m->kind;
   out->size_B = m->size;
   if (m->kind == NVK_THUNK_MEM_GART) {
      out->slab_id = 0;
      out->slab_off = m->slab_off;
      out->slab_size = dev->gart_size;
      if (want_fd && out_dup_fd) *out_dup_fd = dup_cloexec(dev->gart_fd);
   } else if (m->kind == NVK_THUNK_MEM_VRAM_SHADOW) {
      out->shadow_shm_total_B = m->shadow_total;
      out->shadow_ext_meta_off = m->shadow_meta_off;
      out->shadow_num_chunks = m->shadow_num_chunks;
      out->shadow_dirty_words = m->shadow_dirty_words;
      if (want_fd && out_dup_fd) *out_dup_fd = dup_cloexec(m->shadow_fd);
   }
   return 0;
}

__attribute__((visibility("default")))
int nvk_macos_bridge_query_image_view(VkDevice d, VkImageView v, struct nvk_macos_iview_bridge_info *out) {
   (void)d;
   struct mock_iview *mv = (struct mock_iview *)(uintptr_t)v;
   *out = mv->info;
   return 0;
}

__attribute__((visibility("default")))
int nvk_macos_bridge_query_sampler(VkDevice d, VkSampler s, struct nvk_macos_sampler_bridge_info *out) {
   (void)d;
   struct mock_sampler *ms = (struct mock_sampler *)(uintptr_t)s;
   *out = ms->info;
   return 0;
}

__attribute__((visibility("default")))
int nvk_macos_bridge_query_semaphore(VkDevice d, VkSemaphore s, uint32_t *out_id) {
   (void)d;
   struct mock_sem *ms = (struct mock_sem *)(uintptr_t)s;
   *out_id = ms->sem_id;
   return 0;
}

__attribute__((visibility("default")))
int nvk_macos_bridge_dup_sem_pool(VkDevice d, uint64_t *out_size) {
   struct mock_device *dev = (struct mock_device *)d;
   *out_size = dev->sem_size;
   return dup_cloexec(dev->sem_fd);
}

__attribute__((visibility("default")))
int nvk_macos_bridge_pack_buffer_desc(VkDevice d, VkDescriptorType t, uint64_t a, uint64_t r, void *out, uint32_t *osz) {
   (void)d; (void)t; (void)a; (void)r; (void)out; (void)osz;
   return -ENOTSUP;
}

__attribute__((visibility("default")))
VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pVer) {
   if (*pVer > 7) *pVer = 7;
   return VK_SUCCESS;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_vkGetDeviceProcAddr(VkDevice d, const char *name);

__attribute__((visibility("default")))
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance inst, const char *name) {
   (void)inst;
   if (strcmp(name, "vkGetDeviceProcAddr") == 0) return (PFN_vkVoidFunction)mock_vkGetDeviceProcAddr;
   if (strcmp(name, "vkGetInstanceProcAddr") == 0) return (PFN_vkVoidFunction)vk_icdGetInstanceProcAddr;
#define M(fn) if (strcmp(name, #fn) == 0) return (PFN_vkVoidFunction)mock_##fn
   M(vkEnumerateInstanceExtensionProperties);
   M(vkEnumerateDeviceExtensionProperties);
   M(vkCreateInstance);
   M(vkDestroyInstance);
   M(vkEnumeratePhysicalDevices);
   M(vkGetPhysicalDeviceProperties);
   M(vkGetPhysicalDeviceProperties2);
   M(vkGetPhysicalDeviceFeatures);
   M(vkGetPhysicalDeviceFeatures2);
   M(vkGetPhysicalDeviceMemoryProperties);
   M(vkGetPhysicalDeviceMemoryProperties2);
   M(vkGetPhysicalDeviceQueueFamilyProperties);
   M(vkGetPhysicalDeviceQueueFamilyProperties2);
   M(vkCreateDevice);
   M(vkDestroyDevice);
   M(vkGetDeviceQueue);
   M(vkDeviceWaitIdle);
   M(vkQueueWaitIdle);
   M(vkAllocateMemory);
   M(vkFreeMemory);
   M(vkFlushMappedMemoryRanges);
   M(vkCreateBuffer);
   M(vkDestroyBuffer);
   M(vkGetBufferMemoryRequirements);
   M(vkBindBufferMemory);
   M(vkGetBufferDeviceAddress);
   M(vkCreateImage);
   M(vkDestroyImage);
   M(vkGetImageMemoryRequirements);
   M(vkBindImageMemory);
   M(vkCreateImageView);
   M(vkDestroyImageView);
   M(vkCreateSampler);
   M(vkDestroySampler);
   M(vkCreateSemaphore);
   M(vkDestroySemaphore);
   M(vkGetSemaphoreCounterValue);
   M(vkWaitSemaphores);
   M(vkCreateQueryPool);
   M(vkDestroyQueryPool);
   M(vkGetQueryPoolResults);
   M(vkCreateCommandPool);
   M(vkDestroyCommandPool);
   M(vkAllocateCommandBuffers);
   M(vkFreeCommandBuffers);
   M(vkBeginCommandBuffer);
   M(vkEndCommandBuffer);
   M(vkCmdBindPipeline);
   M(vkCmdBindDescriptorBuffersEXT);
   M(vkCmdSetDescriptorBufferOffsetsEXT);
   M(vkCmdPushConstants);
   M(vkCmdBeginRendering);
   M(vkCmdPipelineBarrier2);
   M(vkCmdDrawIndexed);
   M(vkCmdTraceRaysKHR);
   M(vkCmdBuildAccelerationStructuresKHR);
   M(vkCmdEndRendering);
   M(vkCmdWriteTimestamp);
   M(vkCmdCopyImageToBuffer2);
   M(vkQueueSubmit2);
   M(vkGetDescriptorEXT);
#undef M
   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL mock_vkGetDeviceProcAddr(VkDevice d, const char *name) {
   (void)d;
   return vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, name);
}
