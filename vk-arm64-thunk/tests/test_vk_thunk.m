/*
 * test_vk_thunk.m
 *
 * Offline x86_64 -> native arm64 verification test for libvulkan_nouveau_thunk.dylib
 * and nvk-vkd backed by libvulkan_mock_arm64.dylib (ZERO GPU hardware access).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#define VK_USE_PLATFORM_METAL_EXT 1
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>

static uint64_t now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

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

static void fail(const char *msg, int line) {
   fprintf(stderr, "FAIL [line %d]: %s\n", line, msg);
   exit(1);
}
#define CHECK(cond) do { if (!(cond)) fail(#cond, __LINE__); } while (0)

struct worker_args {
   VkDevice device;
   uint32_t tid;
   PFN_vkCmdBindDescriptorBuffersEXT pfnBindDescBuf;
   PFN_vkCmdSetDescriptorBufferOffsetsEXT pfnSetDescOff;
   PFN_vkCmdTraceRaysKHR pfnTraceRays;
   PFN_vkCmdBuildAccelerationStructuresKHR pfnBuildAS;
   uint64_t expected_digest;
   uint64_t got_digest;
   uint64_t got_count;
   double   rec_ms;
};

static void *worker_thread(void *arg) {
   struct worker_args *w = (struct worker_args *)arg;
   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = 0,
   };
   VkCommandPool cp = VK_NULL_HANDLE;
   CHECK(vkCreateCommandPool(w->device, &cpci, NULL, &cp) == VK_SUCCESS);

   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb = VK_NULL_HANDLE;
   CHECK(vkAllocateCommandBuffers(w->device, &cbai, &cb) == VK_SUCCESS);

   VkQueryPoolCreateInfo qpci = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = 4,
   };
   VkQueryPool qp = VK_NULL_HANDLE;
   CHECK(vkCreateQueryPool(w->device, &qpci, NULL, &qp) == VK_SUCCESS);

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS);
   vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);

   uint64_t h = fnv1a_init();
   uint64_t t0 = now_ns();
   const uint32_t kIters = 250; /* 250 * 10 = 2,500 vkCmd* calls per thread */
   for (uint32_t i = 0; i < kIters; i++) {
      VkPipeline pipe = (VkPipeline)(uintptr_t)(0x10000ULL + w->tid * 0x100 + i);
      VkPipelineLayout layout = (VkPipelineLayout)(uintptr_t)(0x20000ULL + w->tid);
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      h = fnv1a_u32(h, 1); h = fnv1a_u32(h, VK_PIPELINE_BIND_POINT_GRAPHICS); h = fnv1a_u64(h, (uint64_t)pipe);

      VkDescriptorBufferBindingInfoEXT dbi = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
         .address = 0x100000000ULL + (i << 12),
         .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
      };
      w->pfnBindDescBuf(cb, 1, &dbi);
      h = fnv1a_u32(h, 2); h = fnv1a_u32(h, 1); h = fnv1a_u64(h, dbi.address); h = fnv1a_u32(h, dbi.usage);

      uint32_t bidx = 0; VkDeviceSize boff = (VkDeviceSize)(i * 64);
      w->pfnSetDescOff(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &bidx, &boff);
      h = fnv1a_u32(h, 3); h = fnv1a_u32(h, VK_PIPELINE_BIND_POINT_GRAPHICS); h = fnv1a_u64(h, (uint64_t)layout);
      h = fnv1a_u32(h, 0); h = fnv1a_u32(h, 1); h = fnv1a_u32(h, bidx); h = fnv1a_u64(h, boff);

      uint32_t pc[4] = { w->tid, i, i * 3U, 0xCAFEBABEU };
      vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), pc);
      h = fnv1a_u32(h, 4); h = fnv1a_u64(h, (uint64_t)layout); h = fnv1a_u32(h, VK_SHADER_STAGE_VERTEX_BIT);
      h = fnv1a_u32(h, 0); h = fnv1a_u32(h, sizeof(pc)); h = fnv1a_mix(h, pc, sizeof(pc));

      VkRenderingInfo ri = {
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
         .renderArea = { { 0, 0 }, { 1920, 1200 } },
         .layerCount = 1,
      };
      vkCmdBeginRendering(cb, &ri);
      h = fnv1a_u32(h, 5); h = fnv1a_u32(h, 1920); h = fnv1a_u32(h, 1200); h = fnv1a_u32(h, 0);

      VkMemoryBarrier2 mb = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      };
      VkBaseInStructure pnext_node = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .pNext = NULL };
      VkDependencyInfo di = {
         .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
         .pNext = (i & 1) ? &pnext_node : NULL,
         .memoryBarrierCount = 1,
         .pMemoryBarriers = &mb,
      };
      vkCmdPipelineBarrier2(cb, &di);
      h = fnv1a_u32(h, 6); h = fnv1a_u32(h, 1); h = fnv1a_u64(h, mb.srcStageMask); h = fnv1a_u64(h, mb.dstStageMask);
      h = fnv1a_u32(h, di.pNext ? 1U : 0U);

      vkCmdDrawIndexed(cb, 36 + i, 1, 0, (int32_t)(i - 10), 0);
      h = fnv1a_u32(h, 7); h = fnv1a_u32(h, 36 + i); h = fnv1a_u32(h, 1);
      h = fnv1a_u32(h, 0); h = fnv1a_u32(h, (uint32_t)(int32_t)(i - 10)); h = fnv1a_u32(h, 0);

      VkStridedDeviceAddressRegionKHR rgen = { 0x200000000ULL + i, 32, 32 };
      VkStridedDeviceAddressRegionKHR miss = { 0x200001000ULL, 32, 64 };
      VkStridedDeviceAddressRegionKHR hit  = { 0x200002000ULL, 64, 64 };
      VkStridedDeviceAddressRegionKHR call = { 0, 0, 0 };
      w->pfnTraceRays(cb, &rgen, &miss, &hit, &call, 16, 16, 1);
      h = fnv1a_u32(h, 8);
      h = fnv1a_u64(h, rgen.deviceAddress); h = fnv1a_u64(h, miss.deviceAddress);
      h = fnv1a_u64(h, hit.deviceAddress); h = fnv1a_u64(h, call.deviceAddress);
      h = fnv1a_u32(h, 16); h = fnv1a_u32(h, 16); h = fnv1a_u32(h, 1);

      VkAccelerationStructureGeometryKHR geom = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      VkAccelerationStructureBuildGeometryInfoKHR asbi = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .geometryCount = 1,
         .pGeometries = &geom,
      };
      VkAccelerationStructureBuildRangeInfoKHR rng = { .primitiveCount = 100 + i };
      const VkAccelerationStructureBuildRangeInfoKHR *prng = &rng;
      w->pfnBuildAS(cb, 1, &asbi, &prng);
      h = fnv1a_u32(h, 9); h = fnv1a_u32(h, 1); h = fnv1a_u32(h, asbi.type); h = fnv1a_u32(h, 1);
      h = fnv1a_u32(h, rng.primitiveCount);

      vkCmdEndRendering(cb);
      h = fnv1a_u32(h, 10);
   }
   uint64_t t1 = now_ns();
   w->rec_ms = (double)(t1 - t0) / 1e6;
   w->expected_digest = h;

   CHECK(vkEndCommandBuffer(cb) == VK_SUCCESS);

   uint64_t qres[2] = { 0, 0 };
   CHECK(vkGetQueryPoolResults(w->device, qp, 0, 2, sizeof(qres), qres, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS);
   w->got_digest = qres[0];
   w->got_count = qres[1];

   vkDestroyQueryPool(w->device, qp, NULL);
   vkFreeCommandBuffers(w->device, cp, 1, &cb);
   vkDestroyCommandPool(w->device, cp, NULL);
   return NULL;
}

int main(void) {
   @autoreleasepool {
      /* 1. Verify architecture: x86_64 client (under Rosetta on Apple Silicon) */
#if !defined(__x86_64__)
      fail("client must be compiled as x86_64", __LINE__);
#endif
      int translated = 0;
      size_t tsz = sizeof(translated);
      sysctlbyname("sysctl.proc_translated", &translated, &tsz, NULL, 0);
      printf("[test] client arch=x86_64 proc_translated=%d\n", translated);

      const char *inst_exts[] = {
         VK_KHR_SURFACE_EXTENSION_NAME,
         VK_EXT_METAL_SURFACE_EXTENSION_NAME,
         VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME,
      };
      VkApplicationInfo ai = {
         .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
         .pApplicationName = "test_vk_thunk",
         .apiVersion = VK_API_VERSION_1_3,
      };
      VkInstanceCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
         .pApplicationInfo = &ai,
         .enabledExtensionCount = 3,
         .ppEnabledExtensionNames = inst_exts,
      };
      VkInstance inst = VK_NULL_HANDLE;
      CHECK(vkCreateInstance(&ici, NULL, &inst) == VK_SUCCESS);

      uint32_t pd_count = 0;
      CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, NULL) == VK_SUCCESS && pd_count == 1);
      VkPhysicalDevice pd = VK_NULL_HANDLE;
      CHECK(vkEnumeratePhysicalDevices(inst, &pd_count, &pd) == VK_SUCCESS);

      /* 2. Check two_call shrunk count clamp & output pNext pointer preservation */
      uint32_t ext_cnt = 0;
      CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, NULL) == VK_SUCCESS);
      CHECK(ext_cnt >= 8);
      VkExtensionProperties *all_exts = calloc(ext_cnt, sizeof(*all_exts));
      CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_cnt, all_exts) == VK_SUCCESS);
      for (uint32_t i = 0; i < ext_cnt; i++) printf("  dev_ext[%u]=%s\n", i, all_exts[i].extensionName);
      free(all_exts);
      uint32_t small_cnt = 2;
      VkExtensionProperties small_exts[2];
      VkResult er = vkEnumerateDeviceExtensionProperties(pd, NULL, &small_cnt, small_exts);
      CHECK(er == VK_INCOMPLETE && small_cnt == 2);

      VkPhysicalDeviceMapMemoryPlacedPropertiesEXT mp = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT,
      };
      VkPhysicalDeviceDescriptorBufferPropertiesEXT dbp = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT,
         .pNext = &mp,
      };
      VkPhysicalDeviceProperties2 p2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &dbp,
      };
      vkGetPhysicalDeviceProperties2(pd, &p2);
      CHECK(p2.pNext == &dbp && dbp.pNext == &mp && mp.pNext == NULL);
      CHECK(dbp.uniformBufferDescriptorSize == 16 && dbp.combinedImageSamplerDescriptorSize == 4);
      CHECK(mp.minPlacedMemoryMapAlignment == 16384);
      printf("[test] pNext preservation & two_call clamp OK (device=%s)\n", p2.properties.deviceName);

      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      };
      VkPhysicalDeviceDescriptorBufferFeaturesEXT dbf = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
         .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 f2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &dbf,
      };
      vkGetPhysicalDeviceFeatures2(pd, &f2);
      CHECK(f2.pNext == &dbf && dbf.pNext == &f12);
      CHECK(f12.bufferDeviceAddress == VK_TRUE && f12.timelineSemaphore == VK_TRUE && dbf.descriptorBuffer == VK_TRUE);

      /* Create device */
      float qprio = 1.0f;
      VkDeviceQueueCreateInfo qci = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = 0,
         .queueCount = 1,
         .pQueuePriorities = &qprio,
      };
      const char *dev_exts[] = {
         VK_KHR_SWAPCHAIN_EXTENSION_NAME,
         VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME,
         VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME,
         VK_KHR_MAP_MEMORY_2_EXTENSION_NAME,
      };
      VkDeviceCreateInfo dci = {
         .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
         .queueCreateInfoCount = 1,
         .pQueueCreateInfos = &qci,
         .enabledExtensionCount = 4,
         .ppEnabledExtensionNames = dev_exts,
      };
      VkDevice dev = VK_NULL_HANDLE;
      VkResult cd_res = vkCreateDevice(pd, &dci, NULL, &dev);
      if (cd_res != VK_SUCCESS) { fprintf(stderr, "vkCreateDevice returned %d\n", (int)cd_res); }
      CHECK(cd_res == VK_SUCCESS);

      VkQueue queue = VK_NULL_HANDLE;
      vkGetDeviceQueue(dev, 0, 0, &queue);
      CHECK(queue != VK_NULL_HANDLE);

      PFN_vkGetDescriptorEXT pfnGetDesc = (PFN_vkGetDescriptorEXT)vkGetDeviceProcAddr(dev, "vkGetDescriptorEXT");
      PFN_vkMapMemory2KHR pfnMapMem2 = (PFN_vkMapMemory2KHR)vkGetDeviceProcAddr(dev, "vkMapMemory2KHR");
      PFN_vkCmdBindDescriptorBuffersEXT pfnBindDescBuf = (PFN_vkCmdBindDescriptorBuffersEXT)vkGetDeviceProcAddr(dev, "vkCmdBindDescriptorBuffersEXT");
      PFN_vkCmdSetDescriptorBufferOffsetsEXT pfnSetDescOff = (PFN_vkCmdSetDescriptorBufferOffsetsEXT)vkGetDeviceProcAddr(dev, "vkCmdSetDescriptorBufferOffsetsEXT");
      PFN_vkCmdTraceRaysKHR pfnTraceRays = (PFN_vkCmdTraceRaysKHR)vkGetDeviceProcAddr(dev, "vkCmdTraceRaysKHR");
      PFN_vkCmdBuildAccelerationStructuresKHR pfnBuildAS = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");
      PFN_vkCreateMetalSurfaceEXT pfnCreateMetalSurface = (PFN_vkCreateMetalSurfaceEXT)vkGetInstanceProcAddr(inst, "vkCreateMetalSurfaceEXT");
      CHECK(pfnGetDesc && pfnMapMem2 && pfnBindDescBuf && pfnSetDescOff && pfnTraceRays && pfnBuildAS && pfnCreateMetalSurface);

      /* 3. 4 concurrent worker threads x 2,500 vkCmd* calls */
      pthread_t threads[4];
      struct worker_args args[4];
      memset(args, 0, sizeof(args));
      for (uint32_t t = 0; t < 4; t++) {
         args[t].device = dev;
         args[t].tid = t;
         args[t].pfnBindDescBuf = pfnBindDescBuf;
         args[t].pfnSetDescOff = pfnSetDescOff;
         args[t].pfnTraceRays = pfnTraceRays;
         args[t].pfnBuildAS = pfnBuildAS;
         CHECK(pthread_create(&threads[t], NULL, worker_thread, &args[t]) == 0);
      }
      double max_ms = 0.0;
      for (uint32_t t = 0; t < 4; t++) {
         pthread_join(threads[t], NULL);
         CHECK(args[t].got_count == 2500);
         CHECK(args[t].got_digest == args[t].expected_digest);
         if (args[t].rec_ms > max_ms) max_ms = args[t].rec_ms;
      }
      printf("[test] 4x2500 vkCmd* ring recording OK (max %.3f ms, digest match 4/4)\n", max_ms);

      /* 4. Zero-copy MAP_SHARED + VK_EXT_map_memory_placed + VRAM_SHADOW dirty-chunk bitmap */
      size_t shd_sz = 256 * 1024; /* 4 chunks of 64 KB */
      VkMemoryAllocateInfo shd_ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = shd_sz,
         .memoryTypeIndex = 1, /* VRAM_SHADOW */
      };
      VkDeviceMemory shd_mem = VK_NULL_HANDLE;
      CHECK(vkAllocateMemory(dev, &shd_ai, NULL, &shd_mem) == VK_SUCCESS);

      void *placed = mmap(NULL, shd_sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      CHECK(placed != MAP_FAILED);
      VkMemoryMapPlacedInfoEXT placed_info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT,
         .pPlacedAddress = placed,
      };
      VkMemoryMapInfoKHR map_info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
         .pNext = &placed_info,
         .flags = VK_MEMORY_MAP_PLACED_BIT_EXT,
         .memory = shd_mem,
         .offset = 0,
         .size = shd_sz,
      };
      void *mapped = NULL;
      CHECK(pfnMapMem2(dev, &map_info, &mapped) == VK_SUCCESS);
      CHECK(mapped == placed);

      /* Touch chunks 0 and 2 via write-trap */
      uint8_t *mp8 = (uint8_t *)mapped;
      mp8[0] = 0xDE;
      mp8[1] = 0xAD;
      mp8[128 * 1024 + 42] = 0xBE;
      mp8[128 * 1024 + 43] = 0xEF;

      uint8_t *expected_buf = calloc(1, shd_sz);
      expected_buf[0] = 0xDE; expected_buf[1] = 0xAD;
      expected_buf[128 * 1024 + 42] = 0xBE; expected_buf[128 * 1024 + 43] = 0xEF;
      uint64_t exp_shd_digest = fnv1a_mix(fnv1a_init(), expected_buf, shd_sz);
      free(expected_buf);

      VkMappedMemoryRange rng = {
         .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
         .memory = shd_mem,
         .offset = 0,
         .size = shd_sz,
      };
      CHECK(vkFlushMappedMemoryRanges(dev, 1, &rng) == VK_SUCCESS);

      VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
      VkQueryPool dqp = VK_NULL_HANDLE;
      CHECK(vkCreateQueryPool(dev, &qpci, NULL, &dqp) == VK_SUCCESS);
      uint64_t shd_report[2] = { 0, 0 };
      CHECK(vkGetQueryPoolResults(dev, dqp, 0xF00DU, 1, sizeof(shd_report), shd_report, 16, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS);
      CHECK(shd_report[0] == 2); /* exactly 2 dirty 64KB chunks trapped! */
      CHECK(shd_report[1] == exp_shd_digest);
      vkDestroyQueryPool(dev, dqp, NULL);
      vkUnmapMemory(dev, shd_mem);
      munmap(placed, shd_sz);
      vkFreeMemory(dev, shd_mem, NULL);
      printf("[test] VRAM_SHADOW placed map + write-trap dirty bitmap OK (dirty_chunks=%llu)\n",
             (unsigned long long)shd_report[0]);

      /* 4b. Multi-buffer same-slab GART mapping stability (same-inode guard) */
      size_t g_sz = 64 * 1024;
      VkMemoryAllocateInfo g_ai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = g_sz,
         .memoryTypeIndex = 0, /* GART */
      };
      VkDeviceMemory gm1 = VK_NULL_HANDLE, gm2 = VK_NULL_HANDLE;
      CHECK(vkAllocateMemory(dev, &g_ai, NULL, &gm1) == VK_SUCCESS);
      CHECK(vkAllocateMemory(dev, &g_ai, NULL, &gm2) == VK_SUCCESS);
      uint32_t *gp1 = NULL, *gp2 = NULL;
      CHECK(vkMapMemory(dev, gm1, 0, g_sz, 0, (void **)&gp1) == VK_SUCCESS && gp1 != NULL);
      gp1[0] = 0x11223344U;
      CHECK(vkMapMemory(dev, gm2, 0, g_sz, 0, (void **)&gp2) == VK_SUCCESS && gp2 != NULL);
      gp2[0] = 0x55667788U;
      /* gm1 mapping must NOT have been munmap'd when gm2 received a dup of the same slab inode */
      CHECK(gp1[0] == 0x11223344U && gp2[0] == 0x55667788U);
      vkUnmapMemory(dev, gm2);
      vkUnmapMemory(dev, gm1);
      vkFreeMemory(dev, gm2, NULL);
      vkFreeMemory(dev, gm1, NULL);
      printf("[test] Multi-buffer same-slab GART mapping stability OK\n");

      /* 5. Zero-IPC vkGetDescriptorEXT across all 8 local descriptor types */
      VkImageCreateInfo imci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D,
         .format = VK_FORMAT_R8G8B8A8_UNORM,
         .extent = { 64, 64, 1 }, .mipLevels = 1, .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
      };
      VkImage img = VK_NULL_HANDLE;
      CHECK(vkCreateImage(dev, &imci, NULL, &img) == VK_SUCCESS);
      VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      VkImageView iv = VK_NULL_HANDLE;
      CHECK(vkCreateImageView(dev, &ivci, NULL, &iv) == VK_SUCCESS);
      VkSamplerCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
      VkSampler smp = VK_NULL_HANDLE;
      CHECK(vkCreateSampler(dev, &sci, NULL, &smp) == VK_SUCCESS);

      /* First mock iview idx=17, storage=1017; first sampler idx=5 */
      uint32_t d32 = 0;
      uint64_t d128[2] = { 0, 0 };
      VkDescriptorImageInfo dii = { .sampler = smp, .imageView = iv, .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
      VkDescriptorAddressInfoEXT dai_cb = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, .address = 0x100004040ULL, .range = 128 };
      VkDescriptorAddressInfoEXT dai_sb = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, .address = 0x100008010ULL, .range = 256 };

      VkDescriptorGetInfoEXT gi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT };
      gi.type = VK_DESCRIPTOR_TYPE_SAMPLER; gi.data.pSampler = &smp;
      pfnGetDesc(dev, &gi, 4, &d32);
      CHECK(d32 == (5U << 20));

      gi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE; gi.data.pSampledImage = &dii;
      pfnGetDesc(dev, &gi, 4, &d32);
      CHECK(d32 == 17U);

      gi.type = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT; gi.data.pInputAttachmentImage = &dii;
      pfnGetDesc(dev, &gi, 4, &d32);
      CHECK(d32 == 17U);

      gi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; gi.data.pCombinedImageSampler = &dii;
      pfnGetDesc(dev, &gi, 4, &d32);
      CHECK(d32 == (17U | (5U << 20)));

      gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE; gi.data.pStorageImage = &dii;
      pfnGetDesc(dev, &gi, 4, &d32);
      CHECK(d32 == 1017U);

      gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; gi.data.pUniformBuffer = &dai_cb;
      memset(d128, 0, sizeof(d128));
      pfnGetDesc(dev, &gi, 16, d128);
      uint64_t exp_cb = ((0x100004040ULL & ~63ULL) >> 6) | ((128ULL >> 4) << 51);
      CHECK(d128[0] == exp_cb && d128[1] == 0);

      gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; gi.data.pStorageBuffer = &dai_sb;
      memset(d128, 0, sizeof(d128));
      pfnGetDesc(dev, &gi, 16, d128);
      CHECK(d128[0] == 0x100008010ULL && d128[1] == 256ULL);

      gi.type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR; gi.data.accelerationStructure = 0x300012340ULL;
      uint64_t d64 = 0;
      pfnGetDesc(dev, &gi, 8, &d64);
      CHECK(d64 == 0x300012340ULL);

      vkDestroySampler(dev, smp, NULL);
      vkDestroyImageView(dev, iv, NULL);
      vkDestroyImage(dev, img, NULL);
      printf("[test] vkGetDescriptorEXT all 8 local types byte-exact OK\n");

      /* 6. Cross-process offscreen CAMetalLayer swapchain present */
      CAMetalLayer *layer = [CAMetalLayer layer];
      layer.device = MTLCreateSystemDefaultDevice();
      layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
      layer.drawableSize = CGSizeMake(64, 64);
      VkMetalSurfaceCreateInfoEXT msci = {
         .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
         .pLayer = layer,
      };
      VkSurfaceKHR surf = VK_NULL_HANDLE;
      CHECK(pfnCreateMetalSurface(inst, &msci, NULL, &surf) == VK_SUCCESS);

      VkSwapchainCreateInfoKHR swci = {
         .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
         .surface = surf,
         .minImageCount = 3,
         .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
         .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
         .imageExtent = { 64, 64 },
         .imageArrayLayers = 1,
         .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
         .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
         .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
         .presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR,
      };
      VkSwapchainKHR sc = VK_NULL_HANDLE;
      VkResult scr = vkCreateSwapchainKHR(dev, &swci, NULL, &sc);
      CHECK(scr == VK_SUCCESS && sc != VK_NULL_HANDLE);
      uint32_t sc_cnt = 0;
      CHECK(vkGetSwapchainImagesKHR(dev, sc, &sc_cnt, NULL) == VK_SUCCESS && sc_cnt >= 3);
      uint32_t img_idx = 0;
      CHECK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, VK_NULL_HANDLE, VK_NULL_HANDLE, &img_idx) == VK_SUCCESS);
      VkPresentInfoKHR pi = {
         .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
         .swapchainCount = 1,
         .pSwapchains = &sc,
         .pImageIndices = &img_idx,
      };
      CHECK(vkQueuePresentKHR(queue, &pi) == VK_SUCCESS);
      vkDestroySwapchainKHR(dev, sc, NULL);
      vkDestroySurfaceKHR(inst, surf, NULL);
      printf("[test] Cross-process CAMetalLayer zero-copy WSI present OK\n");

      vkDestroyDevice(dev, NULL);
      vkDestroyInstance(inst, NULL);
      printf("[test] ALL vk-arm64-thunk CHECKS PASSED\n");
   }
   return 0;
}
