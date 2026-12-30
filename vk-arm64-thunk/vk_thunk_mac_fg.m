/*
 * vk_thunk_mac_fg.m
 *
 * Pure Apple Silicon Metal bidirectional optical-flow 2x Frame Generation.
 *
 * Pipeline (all MTLStorageModePrivate, zero CPU readbacks / zero waitUntilCompleted):
 *   1. Luma downsample pyramid: T_n -> pyr[curr][0] (1/2) -> [1] (1/4) -> [2] (1/8)
 *      + atomic global scene-cut SAD accumulator in sadBuf (16 B private buffer).
 *   2. Coarse-to-fine 3x3-patch SAD bidirectional block matching:
 *      - Level 2 (1/8 res): search +/-3 px -> flow01[2], flow10[2]
 *      - Level 1 (1/4 res): refine 2x coarse +/-2 px -> flow01[1], flow10[1]
 *      - Level 0 (1/2 res): refine 2x coarse +/-1 px -> flow01[0], flow10[0]
 *   3. Occlusion-aware synthesis (fg_synth_cs -> interpTex):
 *      - GPU-side scene-cut check (sadBuf[0]) -> clean fallback to T_n
 *      - Static HUD/crosshair mask (|L_n - L_prev| < 0.008 && |V| < 0.30) -> unwarped T_n
 *      - Forward-backward consistency + color-diff occlusion blend
 *   4. Async paced dual-present (works with displaySyncEnabled = NO):
 *      - cb0 presents interpTex immediately
 *      - QOS_CLASS_USER_INTERACTIVE serial GCD queue waits +0.48 * ema_dt via mach_wait_until
 *        (auto-cancelling on newer pace_gen) and presents pacedRealTex[slot] via cb1
 */
#include "vk_thunk_mac_fg.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t mac_fg_now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t mac_fg_ns_to_mach(uint64_t ns, const mach_timebase_info_data_t *tb) {
   if (!tb->numer) return ns;
   return (uint64_t)(((__uint128_t)ns * tb->denom) / tb->numer);
}

static const char *k_mac_fg_msl =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "static inline float luma(float3 c) {\n"
   "   return dot(c, float3(0.2126f, 0.7152f, 0.0722f));\n"
   "}\n"
   "kernel void fg_pyr_luma0(texture2d<float, access::sample> src [[texture(0)]],\n"
   "                         texture2d<float, access::write> dst [[texture(1)]],\n"
   "                         uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = dst.get_width(), h = dst.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 uv = (float2(gid) + 0.5f) / float2(w, h);\n"
   "   dst.write(float4(luma(src.sample(s, uv).rgb), 0, 0, 1), gid);\n"
   "}\n"
   "kernel void fg_pyr_down(texture2d<float, access::sample> src [[texture(0)]],\n"
   "                        texture2d<float, access::write> dst [[texture(1)]],\n"
   "                        uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = dst.get_width(), h = dst.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 uv = (float2(gid) + 0.5f) / float2(w, h);\n"
   "   dst.write(float4(src.sample(s, uv).r, 0, 0, 1), gid);\n"
   "}\n"
   "kernel void fg_pyr_sad(texture2d<float, access::read> prev_l [[texture(0)]],\n"
   "                       texture2d<float, access::read> curr_l [[texture(1)]],\n"
   "                       device atomic_uint *sad_out [[buffer(0)]],\n"
   "                       uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = curr_l.get_width(), h = curr_l.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   float d = fabs(curr_l.read(gid).r - prev_l.read(gid).r);\n"
   "   atomic_fetch_add_explicit(sad_out, uint(clamp(d, 0.0f, 1.0f) * 256.0f), memory_order_relaxed);\n"
   "}\n"
   "static inline float patch_sad(texture2d<float, access::sample> a,\n"
   "                              texture2d<float, access::sample> b,\n"
   "                              int2 p, float2 cand, float2 inv_sz) {\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float err = 0.0f;\n"
   "   for (int dy = -1; dy <= 1; dy++) {\n"
   "      for (int dx = -1; dx <= 1; dx++) {\n"
   "         float2 uva = (float2(p + int2(dx, dy)) + 0.5f) * inv_sz;\n"
   "         float2 uvb = uva + cand * inv_sz;\n"
   "         err += fabs(a.sample(s, uva).r - b.sample(s, uvb).r);\n"
   "      }\n"
   "   }\n"
   "   return err;\n"
   "}\n"
   "kernel void fg_flow_coarse(texture2d<float, access::sample> srcA [[texture(0)]],\n"
   "                           texture2d<float, access::sample> srcB [[texture(1)]],\n"
   "                           texture2d<float, access::write> outFlow [[texture(2)]],\n"
   "                           uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = outFlow.get_width(), h = outFlow.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   float2 inv_sz = 1.0f / float2(w, h);\n"
   "   int2 p = int2(gid);\n"
   "   float best_err = patch_sad(srcA, srcB, p, float2(0.0f), inv_sz);\n"
   "   float2 best_v = float2(0.0f);\n"
   "   for (int sy = -3; sy <= 3; sy++) {\n"
   "      for (int sx = -3; sx <= 3; sx++) {\n"
   "         if (sx == 0 && sy == 0) continue;\n"
   "         float2 cand = float2(sx, sy);\n"
   "         float e = patch_sad(srcA, srcB, p, cand, inv_sz) + 0.002f * length(cand);\n"
   "         if (e < best_err) { best_err = e; best_v = cand; }\n"
   "      }\n"
   "   }\n"
   "   outFlow.write(float4(best_v, 0, 1), gid);\n"
   "}\n"
   "kernel void fg_flow_refine(texture2d<float, access::sample> srcA [[texture(0)]],\n"
   "                           texture2d<float, access::sample> srcB [[texture(1)]],\n"
   "                           texture2d<float, access::sample> prevFlow [[texture(2)]],\n"
   "                           texture2d<float, access::write> outFlow [[texture(3)]],\n"
   "                           constant uint &radius [[buffer(0)]],\n"
   "                           uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = outFlow.get_width(), h = outFlow.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 inv_sz = 1.0f / float2(w, h);\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv_sz;\n"
   "   float2 base_v = prevFlow.sample(s, uv).rg * 2.0f;\n"
   "   int2 p = int2(gid);\n"
   "   float best_err = patch_sad(srcA, srcB, p, base_v, inv_sz);\n"
   "   float2 best_v = base_v;\n"
   "   int r = int(radius);\n"
   "   for (int sy = -r; sy <= r; sy++) {\n"
   "      for (int sx = -r; sx <= r; sx++) {\n"
   "         if (sx == 0 && sy == 0) continue;\n"
   "         float2 cand = base_v + float2(sx, sy);\n"
   "         float e = patch_sad(srcA, srcB, p, cand, inv_sz) + 0.001f * float(abs(sx) + abs(sy));\n"
   "         if (e < best_err) { best_err = e; best_v = cand; }\n"
   "      }\n"
   "   }\n"
   "   /* Sub-pixel parabolic refinement along X and Y */\n"
   "   float ex0 = patch_sad(srcA, srcB, p, best_v + float2(-0.5f, 0.0f), inv_sz);\n"
   "   float ex1 = patch_sad(srcA, srcB, p, best_v + float2( 0.5f, 0.0f), inv_sz);\n"
   "   float ey0 = patch_sad(srcA, srcB, p, best_v + float2(0.0f, -0.5f), inv_sz);\n"
   "   float ey1 = patch_sad(srcA, srcB, p, best_v + float2(0.0f,  0.5f), inv_sz);\n"
   "   float dx = clamp((ex0 - ex1) * 0.25f / max(ex0 + ex1 - 2.0f * best_err, 0.05f), -0.5f, 0.5f);\n"
   "   float dy = clamp((ey0 - ey1) * 0.25f / max(ey0 + ey1 - 2.0f * best_err, 0.05f), -0.5f, 0.5f);\n"
   "   outFlow.write(float4(best_v + float2(dx, dy), 0, 1), gid);\n"
   "}\n"
   "kernel void fg_synth_cs(texture2d<float, access::sample> prevTex [[texture(0)]],\n"
   "                        texture2d<float, access::sample> currTex [[texture(1)]],\n"
   "                        texture2d<float, access::sample> flow01 [[texture(2)]],\n"
   "                        texture2d<float, access::sample> flow10 [[texture(3)]],\n"
   "                        texture2d<float, access::write> outTex [[texture(4)]],\n"
   "                        device const uint *sad_buf [[buffer(0)]],\n"
   "                        constant uint4 &params [[buffer(1)]],\n"
   "                        uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = params.x, h = params.y;\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 inv_sz = 1.0f / float2(w, h);\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv_sz;\n"
   "   float4 c_curr = currTex.sample(s, uv);\n"
   "   /* GPU-side scene-cut check: mean 1/8 luma SAD > 0.14 -> output clean T_n */\n"
   "   float n_sad = float(max(params.z, 1u));\n"
   "   float mean_sad = float(sad_buf[0]) / (n_sad * 256.0f);\n"
   "   if (mean_sad > 0.14f) {\n"
   "      outTex.write(c_curr, gid);\n"
   "      return;\n"
   "   }\n"
   "   float4 c_prev = prevTex.sample(s, uv);\n"
   "   /* flow01/flow10 are in 1/2-res pixels -> scale by 2.0 to full-res pixels */\n"
   "   float2 v01 = flow01.sample(s, uv).rg * 2.0f;\n"
   "   float2 v10 = flow10.sample(s, uv).rg * 2.0f;\n"
   "   float ldiff = fabs(luma(c_curr.rgb) - luma(c_prev.rgb));\n"
   "   /* Static HUD / crosshair / text preservation mask */\n"
   "   if (ldiff < 0.008f && max(length(v01), length(v10)) < 0.30f) {\n"
   "      outTex.write(c_curr, gid);\n"
   "      return;\n"
   "   }\n"
   "   float2 uv0 = clamp(uv - 0.5f * v01 * inv_sz, float2(0.0f), float2(1.0f));\n"
   "   float2 uv1 = clamp(uv - 0.5f * v10 * inv_sz, float2(0.0f), float2(1.0f));\n"
   "   float4 w0 = prevTex.sample(s, uv0);\n"
   "   float4 w1 = currTex.sample(s, uv1);\n"
   "   float fb_err = length(v01 + v10);\n"
   "   float cdiff = length(w0.rgb - w1.rgb);\n"
   "   float occ = clamp((fb_err - 1.5f) * 0.25f + (cdiff - 0.18f) * 1.8f, 0.0f, 1.0f);\n"
   "   float4 interp = mix(0.5f * (w0 + w1), c_curr, occ);\n"
   "   outTex.write(float4(interp.rgb, 1.0f), gid);\n"
   "}\n";

struct nvk_thunk_mac_fg {
   id<MTLDevice>               device;
   id<MTLCommandQueue>         queue;
   CAMetalLayer               *layer;
   id<MTLLibrary>              lib;
   id<MTLComputePipelineState> pso_luma0;
   id<MTLComputePipelineState> pso_down;
   id<MTLComputePipelineState> pso_sad;
   id<MTLComputePipelineState> pso_coarse;
   id<MTLComputePipelineState> pso_refine;
   id<MTLComputePipelineState> pso_synth;
   /* Private GPU resources */
   id<MTLTexture>              histTex[2];
   id<MTLTexture>              pacedRealTex[2];
   id<MTLTexture>              interpTex;
   id<MTLTexture>              pyrTex[2][3];
   id<MTLTexture>              flow01[3];
   id<MTLTexture>              flow10[3];
   id<MTLBuffer>               sadBuf;
   uint32_t                    width, height;
   MTLPixelFormat              fmt;
   uint32_t                    curr_idx;
   uint32_t                    valid_frames;
   bool                        ceiling_bypass;
   uint64_t                    last_frame_ns;
   uint64_t                    ema_dt_ns;
   /* Async dual-present pacing queue */
   dispatch_queue_t            pace_q;
   volatile uint64_t           pace_gen;
   uint64_t                    paced_slot;
   mach_timebase_info_data_t   tb;
   /* Logging */
   bool                        fps_log_enabled;
   uint64_t                    log_start_ns;
   uint32_t                    log_in_frames;
   uint32_t                    log_out_frames;
   uint32_t                    log_bypasses;
};

static id<MTLComputePipelineState> make_cpso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
   id<MTLFunction> fn = [lib newFunctionWithName:name];
   if (!fn) return nil;
   NSError *err = nil;
   id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
   [fn release];
   if (!pso && err)
      NSLog(@"[mac-fg] Failed to build compute PSO %@: %@", name, err);
   return pso;
}

static void mac_fg_release_tex(struct nvk_thunk_mac_fg *fg) {
   for (int i = 0; i < 2; i++) {
      if (fg->histTex[i]) { [fg->histTex[i] release]; fg->histTex[i] = nil; }
      if (fg->pacedRealTex[i]) { [fg->pacedRealTex[i] release]; fg->pacedRealTex[i] = nil; }
      for (int l = 0; l < 3; l++) {
         if (fg->pyrTex[i][l]) { [fg->pyrTex[i][l] release]; fg->pyrTex[i][l] = nil; }
      }
   }
   if (fg->interpTex) { [fg->interpTex release]; fg->interpTex = nil; }
   for (int l = 0; l < 3; l++) {
      if (fg->flow01[l]) { [fg->flow01[l] release]; fg->flow01[l] = nil; }
      if (fg->flow10[l]) { [fg->flow10[l] release]; fg->flow10[l] = nil; }
   }
   fg->width = fg->height = 0;
   fg->valid_frames = 0;
}

static bool mac_fg_ensure_tex(struct nvk_thunk_mac_fg *fg, uint32_t w, uint32_t h, MTLPixelFormat fmt) {
   if (fg->width == w && fg->height == h && fg->fmt == fmt && fg->histTex[0] != nil)
      return true;
   /* Drain any in-flight paced block before reallocating textures */
   __atomic_add_fetch(&fg->pace_gen, 1ULL, __ATOMIC_ACQ_REL);
   dispatch_sync(fg->pace_q, ^{});
   mac_fg_release_tex(fg);

   MTLTextureDescriptor *fd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
   fd.storageMode = MTLStorageModePrivate;
   fd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite;
   for (int i = 0; i < 2; i++) {
      fg->histTex[i] = [fg->device newTextureWithDescriptor:fd];
      fg->pacedRealTex[i] = [fg->device newTextureWithDescriptor:fd];
   }
   fg->interpTex = [fg->device newTextureWithDescriptor:fd];

   uint32_t lw[3] = { (w + 1U) / 2U, (w + 3U) / 4U, (w + 7U) / 8U };
   uint32_t lh[3] = { (h + 1U) / 2U, (h + 3U) / 4U, (h + 7U) / 8U };
   for (int l = 0; l < 3; l++) {
      if (lw[l] < 4U) lw[l] = 4U;
      if (lh[l] < 4U) lh[l] = 4U;
      MTLTextureDescriptor *pd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                    width:lw[l]
                                                                                   height:lh[l]
                                                                                mipmapped:NO];
      pd.storageMode = MTLStorageModePrivate;
      pd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      fg->pyrTex[0][l] = [fg->device newTextureWithDescriptor:pd];
      fg->pyrTex[1][l] = [fg->device newTextureWithDescriptor:pd];

      MTLTextureDescriptor *fl = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                                    width:lw[l]
                                                                                   height:lh[l]
                                                                                mipmapped:NO];
      fl.storageMode = MTLStorageModePrivate;
      fl.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      fg->flow01[l] = [fg->device newTextureWithDescriptor:fl];
      fg->flow10[l] = [fg->device newTextureWithDescriptor:fl];
   }
   if (!fg->histTex[0] || !fg->histTex[1] || !fg->pacedRealTex[0] || !fg->pacedRealTex[1] ||
       !fg->interpTex || !fg->pyrTex[0][2] || !fg->pyrTex[1][2] || !fg->flow01[0] || !fg->flow10[0]) {
      mac_fg_release_tex(fg);
      return false;
   }
   fg->width = w;
   fg->height = h;
   fg->fmt = fmt;
   fg->curr_idx = 0;
   fg->valid_frames = 0;
   fg->last_frame_ns = 0;
   fg->ema_dt_ns = 12000000ULL;
   return true;
}

static inline void dispatch_2d(id<MTLComputeCommandEncoder> enc,
                               id<MTLComputePipelineState> pso,
                               uint32_t w, uint32_t h) {
   [enc setComputePipelineState:pso];
   MTLSize tg = MTLSizeMake(16, 16, 1);
   MTLSize gr = MTLSizeMake((w + 15U) / 16U, (h + 15U) / 16U, 1);
   [enc dispatchThreadgroups:gr threadsPerThreadgroup:tg];
}

struct nvk_thunk_mac_fg *nvk_thunk_mac_fg_create_always(void *mtl_device,
                                                        void *mtl_queue,
                                                        void *ca_metal_layer,
                                                        bool fps_log_enabled) {
   if (!mtl_device || !mtl_queue || !ca_metal_layer)
      return NULL;
   @autoreleasepool {
      struct nvk_thunk_mac_fg *fg = calloc(1, sizeof(*fg));
      if (!fg) return NULL;
      fg->device = [(id<MTLDevice>)mtl_device retain];
      fg->queue = [(id<MTLCommandQueue>)mtl_queue retain];
      fg->layer = [(CAMetalLayer *)ca_metal_layer retain];
      fg->layer.maximumDrawableCount = 3;
      fg->fps_log_enabled = fps_log_enabled;
      fg->log_start_ns = mac_fg_now_ns();
      mach_timebase_info(&fg->tb);

      NSError *err = nil;
      NSString *src = [NSString stringWithUTF8String:k_mac_fg_msl];
      fg->lib = [fg->device newLibraryWithSource:src options:nil error:&err];
      if (!fg->lib) {
         NSLog(@"[mac-fg] Failed to compile optical-flow MSL library: %@", err);
         [fg->layer release]; [fg->queue release]; [fg->device release];
         free(fg);
         return NULL;
      }
      fg->pso_luma0  = make_cpso(fg->device, fg->lib, @"fg_pyr_luma0");
      fg->pso_down   = make_cpso(fg->device, fg->lib, @"fg_pyr_down");
      fg->pso_sad    = make_cpso(fg->device, fg->lib, @"fg_pyr_sad");
      fg->pso_coarse = make_cpso(fg->device, fg->lib, @"fg_flow_coarse");
      fg->pso_refine = make_cpso(fg->device, fg->lib, @"fg_flow_refine");
      fg->pso_synth  = make_cpso(fg->device, fg->lib, @"fg_synth_cs");
      fg->sadBuf = [fg->device newBufferWithLength:16 options:MTLResourceStorageModePrivate];

      if (!fg->pso_luma0 || !fg->pso_down || !fg->pso_sad ||
          !fg->pso_coarse || !fg->pso_refine || !fg->pso_synth || !fg->sadBuf) {
         [fg->sadBuf release];
         [fg->pso_synth release]; [fg->pso_refine release]; [fg->pso_coarse release];
         [fg->pso_sad release]; [fg->pso_down release]; [fg->pso_luma0 release];
         [fg->lib release]; [fg->layer release]; [fg->queue release]; [fg->device release];
         free(fg);
         return NULL;
      }

      dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
         DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
      fg->pace_q = dispatch_queue_create("com.nvgpu.mac_fg.pace", attr);
      fprintf(stderr, "[mac-fg] Universal Apple Silicon optical-flow 2x FG ENABLED (auto-bypass on DLSS FG)\n");
      fflush(stderr);
      return fg;
   }
}

struct nvk_thunk_mac_fg *nvk_thunk_mac_fg_create(void *mtl_device,
                                                 void *mtl_queue,
                                                 void *ca_metal_layer,
                                                 bool fps_log_enabled) {
   const char *e = getenv("NVGPU_MAC_FG");
   if (!e || e[0] == '\0' || strcmp(e, "0") == 0 || strcasecmp(e, "off") == 0)
      return NULL;
   return nvk_thunk_mac_fg_create_always(mtl_device, mtl_queue, ca_metal_layer, fps_log_enabled);
}

void nvk_thunk_mac_fg_idle(struct nvk_thunk_mac_fg *fg) {
   if (!fg) return;
   __atomic_add_fetch(&fg->pace_gen, 1ULL, __ATOMIC_ACQ_REL);
   fg->valid_frames = 0;
   fg->ceiling_bypass = false;
}

void nvk_thunk_mac_fg_destroy(struct nvk_thunk_mac_fg *fg) {
   if (!fg) return;
   __atomic_add_fetch(&fg->pace_gen, 1ULL, __ATOMIC_ACQ_REL);
   if (fg->pace_q) {
      dispatch_sync(fg->pace_q, ^{});
      dispatch_release(fg->pace_q);
      fg->pace_q = NULL;
   }
   @autoreleasepool {
      mac_fg_release_tex(fg);
      [fg->sadBuf release];
      [fg->pso_synth release];
      [fg->pso_refine release];
      [fg->pso_coarse release];
      [fg->pso_sad release];
      [fg->pso_down release];
      [fg->pso_luma0 release];
      [fg->lib release];
      [fg->layer release];
      [fg->queue release];
      [fg->device release];
      free(fg);
   }
}

void *nvk_thunk_mac_fg_begin_frame(struct nvk_thunk_mac_fg *fg,
                                   uint32_t width, uint32_t height,
                                   uint32_t mtl_pixel_format,
                                   bool guest_fg_active,
                                   uint32_t auto_ceiling_hz,
                                   bool *out_emit_interp) {
   *out_emit_interp = false;
   if (!fg) return NULL;
   /* Always cancel any stale sleeping pacer from the prior frame immediately */
   __atomic_add_fetch(&fg->pace_gen, 1ULL, __ATOMIC_ACQ_REL);

   uint64_t now = mac_fg_now_ns();
   if (guest_fg_active) {
      fg->valid_frames = 0;
      fg->ceiling_bypass = false;
      fg->last_frame_ns = now;
      fg->log_in_frames++;
      fg->log_out_frames++;
      fg->log_bypasses++;
      goto maybe_log;
   }

   uint64_t dt_ns = (fg->last_frame_ns > 0 && now > fg->last_frame_ns) ? (now - fg->last_frame_ns) : 0;
   fg->last_frame_ns = now;
   if (dt_ns >= 4000000ULL && dt_ns <= 50000000ULL) {
      if (fg->valid_frames == 0 && fg->ema_dt_ns == 0) fg->ema_dt_ns = dt_ns;
      else if (fg->ema_dt_ns == 0) fg->ema_dt_ns = dt_ns;
      else fg->ema_dt_ns = (fg->ema_dt_ns * 3ULL + dt_ns) / 4ULL;
   }
   if (auto_ceiling_hz >= 48U) {
      if (dt_ns > 42000000ULL) {
         fg->valid_frames = 0;
         fg->log_in_frames++;
         fg->log_out_frames++;
         fg->log_bypasses++;
         goto maybe_log;
      }
      if (fg->ema_dt_ns > 0) {
         double ema_fps = 1e9 / (double)fg->ema_dt_ns;
         if (!fg->ceiling_bypass && ema_fps >= (double)auto_ceiling_hz * 0.90)
            fg->ceiling_bypass = true;
         else if (fg->ceiling_bypass && ema_fps <= (double)auto_ceiling_hz * 0.80)
            fg->ceiling_bypass = false;
      }
      if (fg->ceiling_bypass) {
         fg->valid_frames = 0;
         fg->log_in_frames++;
         fg->log_out_frames++;
         fg->log_bypasses++;
         goto maybe_log;
      }
   } else {
      fg->ceiling_bypass = false;
   }

   if (!mac_fg_ensure_tex(fg, width, height, (MTLPixelFormat)mtl_pixel_format))
      return NULL;

   bool dt_ok = (dt_ns >= 4000000ULL && dt_ns <= 50000000ULL);
   fg->curr_idx ^= 1U;
   *out_emit_interp = (fg->valid_frames >= 1U && dt_ok);
   fg->valid_frames++;
   fg->log_in_frames++;
   fg->log_out_frames += (*out_emit_interp ? 2U : 1U);

maybe_log:
   if (fg->fps_log_enabled) {
      uint64_t el = now - fg->log_start_ns;
      if (el >= 2000000000ULL && fg->log_in_frames > 0) {
         double dt_s = (double)el * 1e-9;
         fprintf(stderr, "[mac-fg] %ux%u: %.2f in_FPS -> %.2f out_FPS (ema_dt=%.2f ms, guest_fg_bypass=%d, ceil=%u)\n",
                 width, height,
                 (double)fg->log_in_frames / dt_s,
                 (double)fg->log_out_frames / dt_s,
                 (double)fg->ema_dt_ns * 1e-6,
                 fg->log_bypasses > 0 ? 1 : 0,
                 auto_ceiling_hz);
         fflush(stderr);
         fg->log_start_ns = now;
         fg->log_in_frames = 0;
         fg->log_out_frames = 0;
         fg->log_bypasses = 0;
      }
   }
   if (guest_fg_active || fg->ceiling_bypass || (auto_ceiling_hz >= 48U && dt_ns > 42000000ULL))
      return NULL;
   return (void *)fg->histTex[fg->curr_idx];
}

void *nvk_thunk_mac_fg_finish_and_present(struct nvk_thunk_mac_fg *fg,
                                          void *mtl_cmd_buf,
                                          void *ca_drawable,
                                          bool emit_interp,
                                          bool want_dump_wait,
                                          nvk_thunk_mac_fg_out_fn out_fn,
                                          void *user_ctx) {
   id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)mtl_cmd_buf;
   id<CAMetalDrawable> drawable = (id<CAMetalDrawable>)ca_drawable;
   uint32_t ci = fg->curr_idx;
   uint32_t pi = ci ^ 1U;

   if (emit_interp) {
      id<MTLBlitCommandEncoder> zenc = [cb blitCommandEncoder];
      [zenc fillBuffer:fg->sadBuf range:NSMakeRange(0, 4) value:0];
      [zenc endEncoding];
   }

   id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
   /* Build 3-level luma pyramid for T_n */
   [cenc setTexture:fg->histTex[ci] atIndex:0];
   [cenc setTexture:fg->pyrTex[ci][0] atIndex:1];
   dispatch_2d(cenc, fg->pso_luma0, (uint32_t)fg->pyrTex[ci][0].width, (uint32_t)fg->pyrTex[ci][0].height);
   for (int l = 1; l < 3; l++) {
      [cenc setTexture:fg->pyrTex[ci][l - 1] atIndex:0];
      [cenc setTexture:fg->pyrTex[ci][l] atIndex:1];
      dispatch_2d(cenc, fg->pso_down, (uint32_t)fg->pyrTex[ci][l].width, (uint32_t)fg->pyrTex[ci][l].height);
   }

   if (emit_interp) {
      uint32_t lw2 = (uint32_t)fg->pyrTex[ci][2].width;
      uint32_t lh2 = (uint32_t)fg->pyrTex[ci][2].height;
      [cenc setTexture:fg->pyrTex[pi][2] atIndex:0];
      [cenc setTexture:fg->pyrTex[ci][2] atIndex:1];
      [cenc setBuffer:fg->sadBuf offset:0 atIndex:0];
      dispatch_2d(cenc, fg->pso_sad, lw2, lh2);

      /* Coarse flow (1/8 res, both directions) */
      [cenc setTexture:fg->pyrTex[pi][2] atIndex:0];
      [cenc setTexture:fg->pyrTex[ci][2] atIndex:1];
      [cenc setTexture:fg->flow01[2] atIndex:2];
      dispatch_2d(cenc, fg->pso_coarse, lw2, lh2);
      [cenc setTexture:fg->pyrTex[ci][2] atIndex:0];
      [cenc setTexture:fg->pyrTex[pi][2] atIndex:1];
      [cenc setTexture:fg->flow10[2] atIndex:2];
      dispatch_2d(cenc, fg->pso_coarse, lw2, lh2);

      /* Refine 1/4 (radius 2) then 1/2 (radius 1) */
      for (int l = 1; l >= 0; l--) {
         uint32_t rad = (l == 1) ? 2U : 1U;
         uint32_t wl = (uint32_t)fg->flow01[l].width;
         uint32_t hl = (uint32_t)fg->flow01[l].height;
         [cenc setTexture:fg->pyrTex[pi][l] atIndex:0];
         [cenc setTexture:fg->pyrTex[ci][l] atIndex:1];
         [cenc setTexture:fg->flow01[l + 1] atIndex:2];
         [cenc setTexture:fg->flow01[l] atIndex:3];
         [cenc setBytes:&rad length:sizeof(rad) atIndex:0];
         dispatch_2d(cenc, fg->pso_refine, wl, hl);

         [cenc setTexture:fg->pyrTex[ci][l] atIndex:0];
         [cenc setTexture:fg->pyrTex[pi][l] atIndex:1];
         [cenc setTexture:fg->flow10[l + 1] atIndex:2];
         [cenc setTexture:fg->flow10[l] atIndex:3];
         [cenc setBytes:&rad length:sizeof(rad) atIndex:0];
         dispatch_2d(cenc, fg->pso_refine, wl, hl);
      }

      /* Synthesize midpoint T_{n-0.5} */
      uint32_t params[4] = { fg->width, fg->height, lw2 * lh2, 0U };
      [cenc setTexture:fg->histTex[pi] atIndex:0];
      [cenc setTexture:fg->histTex[ci] atIndex:1];
      [cenc setTexture:fg->flow01[0] atIndex:2];
      [cenc setTexture:fg->flow10[0] atIndex:3];
      [cenc setTexture:fg->interpTex atIndex:4];
      [cenc setBuffer:fg->sadBuf offset:0 atIndex:0];
      [cenc setBytes:params length:sizeof(params) atIndex:1];
      dispatch_2d(cenc, fg->pso_synth, fg->width, fg->height);
   }
   [cenc endEncoding];

   if (!emit_interp) {
      out_fn(user_ctx, (void *)cb, (void *)fg->histTex[ci], (void *)drawable.texture);
      return (void *)drawable.texture;
   }

   /* Snapshot T_n into rotating 2-slot pacedRealTex so next frame cannot overwrite it */
   uint32_t pslot = (uint32_t)(fg->paced_slot++ & 1ULL);
   id<MTLTexture> real_snap = fg->pacedRealTex[pslot];
   id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
   [benc copyFromTexture:fg->histTex[ci]
             sourceSlice:0
             sourceLevel:0
            sourceOrigin:MTLOriginMake(0, 0, 0)
              sourceSize:MTLSizeMake(fg->width, fg->height, 1)
               toTexture:real_snap
        destinationSlice:0
        destinationLevel:0
       destinationOrigin:MTLOriginMake(0, 0, 0)];
   [benc endEncoding];

   /* Immediate midpoint present on cb0 */
   out_fn(user_ctx, (void *)cb, (void *)fg->interpTex, (void *)drawable.texture);

   if (!want_dump_wait) {
      uint64_t expected_gen = __atomic_load_n(&fg->pace_gen, __ATOMIC_ACQUIRE);
      uint64_t half_dt_ns = (uint64_t)((double)fg->ema_dt_ns * 0.48);
      if (half_dt_ns < 2000000ULL) half_dt_ns = 2000000ULL;
      if (half_dt_ns > 20000000ULL) half_dt_ns = 20000000ULL;
      uint64_t target_mach = mach_absolute_time() + mac_fg_ns_to_mach(half_dt_ns, &fg->tb);
      dispatch_async(fg->pace_q, ^{
         if (__atomic_load_n(&fg->pace_gen, __ATOMIC_ACQUIRE) != expected_gen)
            return;
         mach_wait_until(target_mach);
         if (__atomic_load_n(&fg->pace_gen, __ATOMIC_ACQUIRE) != expected_gen)
            return;
         @autoreleasepool {
            id<CAMetalDrawable> d1 = [fg->layer nextDrawable];
            if (!d1) return;
            id<MTLCommandBuffer> cb1 = [fg->queue commandBuffer];
            if (!cb1) return;
            out_fn(user_ctx, (void *)cb1, (void *)real_snap, (void *)d1.texture);
            [cb1 presentDrawable:d1];
            [cb1 commit];
         }
      });
   }
   return (void *)drawable.texture;
}
