/*
 * vk_thunk_hud.h
 *
 * Optional zero-runtime-cost performance overlay for the Metal presenter
 * (shared by D3D12 VM proxy and Vulkan thunk).
 *
 * Enable via NV_HUD=1 (or top-left / top-right / bottom-left / bottom-right).
 * Optional scale via NV_HUD_SCALE (e.g. 0.85, 1.0, 1.25).
 * When NV_HUD is unset or 0, no threads, sensors, or Metal objects are created.
 */
#ifndef VK_THUNK_HUD_H
#define VK_THUNK_HUD_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Mirrors struct nv_hud_gpu_stats in nvidia-linux-icd/vm/nv_bridge_proto.h
 * at offset NV_HUD_SHM_OFF inside g_ctrl_shm. */
#define NV_HUD_SHM_OFF  0x00001000U
#define NV_HUD_MAGIC    0x4E564844U /* "NVHD" */

struct nv_hud_gpu_stats {
   volatile uint32_t magic;
   volatile uint32_t seq;
   volatile uint32_t hud_active;
   uint32_t          gpu_util_pct;
   uint32_t          mem_util_pct;
   uint32_t          temp_c;
   uint32_t          power_mw;
   uint32_t          gpc_mhz;
   uint32_t          mclk_mhz;
   uint32_t          vram_used_mb;
   uint32_t          vram_total_mb;
   uint32_t          gart_used_mb;
   uint32_t          pcie_tx_mbs;
   uint32_t          pcie_rx_mbs;
   uint32_t          pstate;
   uint32_t          _pad;
   char              gpu_name[64];
};

struct nvk_thunk_hud;

/* Returns NULL immediately when NV_HUD is unset or "0". */
struct nvk_thunk_hud *nvk_thunk_hud_create(void *mtl_device);
/* Create HUD with explicit mode string ("1", "tl", "tr", "bl", "br"). */
struct nvk_thunk_hud *nvk_thunk_hud_create_with_mode(void *mtl_device, const char *mode_str);
void                  nvk_thunk_hud_set_source(struct nvk_thunk_hud *hud,
                                               volatile void *gpu_shm_ptr,
                                               const char *api_name);
void                  nvk_thunk_hud_set_mode(struct nvk_thunk_hud *hud,
                                             bool enabled, const char *corner_str);
void                  nvk_thunk_hud_set_tags(struct nvk_thunk_hud *hud,
                                             const char *tags);
void                  nvk_thunk_hud_set_render_info(struct nvk_thunk_hud *hud,
                                                    uint32_t render_w, uint32_t render_h,
                                                    uint32_t output_w, uint32_t output_h,
                                                    bool fg_active);
void                  nvk_thunk_hud_destroy(struct nvk_thunk_hud *hud);

/* Lock-free ~15 ns per-frame timestamp capture on the present thread. */
void                  nvk_thunk_hud_record_frame(struct nvk_thunk_hud *hud);
/* Record pre-framegen native rendered frame count delta (0 on generated frames, >=1 on real frames). */
void                  nvk_thunk_hud_record_base_frame(struct nvk_thunk_hud *hud,
                                                      uint32_t frame_delta);

/* Composite cached HUD texture inside an already-open MTLRenderCommandEncoder
 * (zero extra render passes on packed YCoCg422 path). */
void                  nvk_thunk_hud_encode_in_pass(struct nvk_thunk_hud *hud,
                                                   void *mtl_render_encoder,
                                                   uint32_t mtl_pixel_format,
                                                   uint32_t dst_w, uint32_t dst_h);

/* Composite cached HUD texture onto a drawable texture via a tiny scissored
 * LoadActionLoad render pass (used on raw blit path). */
void                  nvk_thunk_hud_encode_standalone(struct nvk_thunk_hud *hud,
                                                      void *mtl_cmd_buf,
                                                      void *mtl_dst_tex);

#ifdef __cplusplus
}
#endif

#endif /* VK_THUNK_HUD_H */
