#ifndef VK_THUNK_METAL_H
#define VK_THUNK_METAL_H 1

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nvk_thunk_metal_ctx;

void nvk_thunk_metal_layer_size(const void *ca_metal_layer, uint32_t *w, uint32_t *h);
uint64_t nvk_thunk_metal_get_hwnd(const void *ca_metal_layer);
VkResult nvk_thunk_metal_layer_configure(const void *ca_metal_layer,
                                         uint32_t width, uint32_t height,
                                         uint32_t image_count,
                                         VkFormat format,
                                         VkColorSpaceKHR color_space,
                                         bool opaque, bool immediate);
void nvk_thunk_metal_set_hdr_metadata(const void *ca_metal_layer,
                                      const VkHdrMetadataEXT *meta);

struct nvk_thunk_metal_ctx *nvk_thunk_metal_ctx_create(const void *ca_metal_layer);
void nvk_thunk_metal_set_hud_source(struct nvk_thunk_metal_ctx *ctx,
                                    volatile void *gpu_shm_ptr,
                                    const char *api_name);
void nvk_thunk_metal_ctx_destroy(struct nvk_thunk_metal_ctx *ctx);
void *nvk_thunk_metal_create_buffer(struct nvk_thunk_metal_ctx *ctx,
                                    void *cpu_ptr, uint32_t height, uint32_t row_pitch);
void nvk_thunk_metal_destroy_buffer(void *mtl_buf);
void nvk_thunk_metal_blit_and_present(struct nvk_thunk_metal_ctx *ctx,
                                      void *cpu_ptr, void *cached_mtl_buf,
                                      uint32_t width, uint32_t height,
                                      uint32_t row_pitch);
void nvk_thunk_metal_blit_and_present_ex(struct nvk_thunk_metal_ctx *ctx,
                                         void *cpu_ptr, void *cached_mtl_buf,
                                         uint32_t width, uint32_t height,
                                         uint32_t row_pitch,
                                         bool packed_422, bool is_srgb);
#define NVK_WSI_FLAG_GUEST_FG_ACTIVE    (1U << 0)
#define NVK_WSI_FLAG_GUEST_FG_SUPPORTED (1U << 1)
#define NVK_WSI_FLAG_DLSS_SR_ACTIVE     (1U << 2)
#define NVK_WSI_FLAG_HELPER_APP         (1U << 3)
#define NVK_WSI_FLAG_OTHER_FG_ACTIVE    (1U << 4)

void nvk_thunk_metal_blit_and_present_mode(struct nvk_thunk_metal_ctx *ctx,
                                           void *cpu_ptr, void *cached_mtl_buf,
                                           uint32_t width, uint32_t height,
                                           uint32_t row_pitch,
                                           uint32_t packed_mode, bool is_srgb,
                                           bool guest_fg_active);
void nvk_thunk_metal_blit_and_present_flags(struct nvk_thunk_metal_ctx *ctx,
                                            void *cpu_ptr, void *cached_mtl_buf,
                                            uint32_t width, uint32_t height,
                                            uint32_t row_pitch,
                                            uint32_t packed_mode, bool is_srgb,
                                            uint32_t wsi_flags);
void nvk_thunk_metal_blit_and_present_telemetry(struct nvk_thunk_metal_ctx *ctx,
                                                void *cpu_ptr, void *cached_mtl_buf,
                                                uint32_t width, uint32_t height,
                                                uint32_t row_pitch,
                                                uint32_t packed_mode, bool is_srgb,
                                                uint32_t wsi_flags,
                                                uint32_t render_w, uint32_t render_h,
                                                uint64_t guest_base_seq);

#ifdef __cplusplus
}
#endif

#endif /* VK_THUNK_METAL_H */
