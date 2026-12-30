/*
 * vk_thunk_mac_fg.h
 *
 * Optional universal Mac-side bidirectional optical-flow 2x Frame Generation
 * running purely on Apple Silicon Metal (0 W RTX 5070 cost, 0 MB/s USB4 traffic).
 *
 * Enable via NVGPU_MAC_FG=1 (auto-bypassed when guest DLSS Frame Generation is active).
 * Disabled by default -> zero allocations, zero threads, zero runtime overhead.
 */
#ifndef VK_THUNK_MAC_FG_H
#define VK_THUNK_MAC_FG_H 1

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nvk_thunk_mac_fg;

/* Callback invoked on both immediate midpoint present (cb0) and async paced real
 * present (cb1) so MetalFX upscaling, CAS sharpening, and HUD compositing apply
 * identically to generated and real frames. */
typedef void (*nvk_thunk_mac_fg_out_fn)(void *user_ctx,
                                        void *mtl_cmd_buf,
                                        void *mtl_src_tex,
                                        void *mtl_dst_tex);

/* Returns NULL immediately when NVGPU_MAC_FG is unset or "0". */
struct nvk_thunk_mac_fg *nvk_thunk_mac_fg_create(void *mtl_device,
                                                 void *mtl_queue,
                                                 void *ca_metal_layer,
                                                 bool fps_log_enabled);
/* Creates Mac-FG unconditionally (large textures are allocated lazily on first active frame). */
struct nvk_thunk_mac_fg *nvk_thunk_mac_fg_create_always(void *mtl_device,
                                                        void *mtl_queue,
                                                        void *ca_metal_layer,
                                                        bool fps_log_enabled);
void nvk_thunk_mac_fg_idle(struct nvk_thunk_mac_fg *fg);
void nvk_thunk_mac_fg_destroy(struct nvk_thunk_mac_fg *fg);

/* Prepares history slot for frame T_n. Returns non-NULL MTLTexture* to unpack/blit
 * T_n into when Mac FG is active for this frame (including first warmup frame so
 * T_{n-1} is populated). Sets *out_emit_interp = true when a midpoint frame T_{n-0.5}
 * should be synthesized and dual-presented on finish.
 * auto_ceiling_hz: 0 when forced ON; display max refresh (e.g. 60/120) in AUTO mode
 * for 90%/80% hysteresis bypass when base FPS already saturates the panel. */
void *nvk_thunk_mac_fg_begin_frame(struct nvk_thunk_mac_fg *fg,
                                   uint32_t width, uint32_t height,
                                   uint32_t mtl_pixel_format,
                                   bool guest_fg_active,
                                   uint32_t auto_ceiling_hz,
                                   bool *out_emit_interp);

/* Finishes encoding cb0:
 * - Always populates luma pyramid for T_n.
 * - If emit_interp is true, runs 3-level coarse-to-fine bidirectional optical flow,
 *   synthesizes T_{n-0.5} with GPU-side scene-cut SAD + static-HUD preservation +
 *   occlusion blending, presents T_{n-0.5} immediately on cb0, and schedules real
 *   T_n at +0.48 * ema_dt on a QOS_CLASS_USER_INTERACTIVE serial pacing queue.
 * - If emit_interp is false, presents T_n directly on cb0.
 * Returns the drawable texture presented on cb0 (for optional single-frame GPU dump). */
void *nvk_thunk_mac_fg_finish_and_present(struct nvk_thunk_mac_fg *fg,
                                          void *mtl_cmd_buf,
                                          void *ca_drawable,
                                          bool emit_interp,
                                          bool want_dump_wait,
                                          nvk_thunk_mac_fg_out_fn out_fn,
                                          void *user_ctx);

#ifdef __cplusplus
}
#endif

#endif /* VK_THUNK_MAC_FG_H */
