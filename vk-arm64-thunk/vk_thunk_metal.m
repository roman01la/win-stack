/*
 * vk_thunk_metal.m
 *
 * Client-side CAMetalLayer zero-copy presentation helper for libvulkan_nouveau_thunk.dylib
 * and d3d12core.so.
 *
 * Phase C features:
 *   - 8-slot cached zero-copy MTLBuffer table (eliminates per-frame IOMemoryDescriptor churn)
 *   - Mode 0: raw 32 bpp blit
 *   - Mode 1: 2:1 (16 bpp) YCoCg-422 unpack
 *   - Mode 2: 4:1 (8 bpp) Adaptive 4x4 Tile YCoCg unpack (10-bit luma endpoints +
 *             edge-directed bilateral 2x2 chroma upsampling + triangular dither)
 *   - Optional zero-USB4-cost native Retina / 4K output via MetalFX SpatialScaler + CAS
 */
#include "vk_thunk_metal.h"
#include "vk_thunk_hud.h"
#include "vk_thunk_mac_fg.h"

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#include <math.h>
#include <objc/message.h>
#include <os/lock.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define THUNK_BUF_CACHE_N 16U

static uint64_t thunk_now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void thunk_maybe_dump_frame(const uint8_t *cpu_ptr, uint32_t width, uint32_t height,
                                   uint32_t row_pitch, MTLPixelFormat pfmt) {
   if (access("/tmp/nvgpu_dump_frame", F_OK) != 0)
      return;
   FILE *fp = fopen("/tmp/nvgpu_frame.ppm.tmp", "wb");
   if (!fp) {
      unlink("/tmp/nvgpu_dump_frame");
      return;
   }
   fprintf(fp, "P6\n%u %u\n255\n", width, height);
   uint8_t *row = (uint8_t *)malloc((size_t)width * 3U);
   if (row) {
      bool is_rgb10a2 = (pfmt == MTLPixelFormatRGB10A2Unorm);
      bool is_bgr10a2 = (pfmt == MTLPixelFormatBGR10A2Unorm);
      bool is_rgba8 = (pfmt == MTLPixelFormatRGBA8Unorm || pfmt == MTLPixelFormatRGBA8Unorm_sRGB);
      for (uint32_t y = 0; y < height; y++) {
         if (is_rgb10a2) {
            const uint32_t *src = (const uint32_t *)(cpu_ptr + (size_t)y * row_pitch);
            for (uint32_t x = 0; x < width; x++) {
               uint32_t w = src[x];
               row[x * 3 + 0] = (uint8_t)((w & 0x3FFU) >> 2);
               row[x * 3 + 1] = (uint8_t)(((w >> 10U) & 0x3FFU) >> 2);
               row[x * 3 + 2] = (uint8_t)(((w >> 20U) & 0x3FFU) >> 2);
            }
         } else if (is_bgr10a2) {
            const uint32_t *src = (const uint32_t *)(cpu_ptr + (size_t)y * row_pitch);
            for (uint32_t x = 0; x < width; x++) {
               uint32_t w = src[x];
               row[x * 3 + 2] = (uint8_t)((w & 0x3FFU) >> 2);
               row[x * 3 + 1] = (uint8_t)(((w >> 10U) & 0x3FFU) >> 2);
               row[x * 3 + 0] = (uint8_t)(((w >> 20U) & 0x3FFU) >> 2);
            }
         } else if (is_rgba8) {
            const uint8_t *src = cpu_ptr + (size_t)y * row_pitch;
            for (uint32_t x = 0; x < width; x++) {
               row[x * 3 + 0] = src[x * 4 + 0];
               row[x * 3 + 1] = src[x * 4 + 1];
               row[x * 3 + 2] = src[x * 4 + 2];
            }
         } else {
            const uint8_t *src = cpu_ptr + (size_t)y * row_pitch;
            for (uint32_t x = 0; x < width; x++) {
               row[x * 3 + 0] = src[x * 4 + 2];
               row[x * 3 + 1] = src[x * 4 + 1];
               row[x * 3 + 2] = src[x * 4 + 0];
            }
         }
         fwrite(row, 1, (size_t)width * 3U, fp);
      }
      free(row);
   }
   fclose(fp);
   rename("/tmp/nvgpu_frame.ppm.tmp", "/tmp/nvgpu_frame.ppm");
   unlink("/tmp/nvgpu_dump_frame");
}

struct thunk_buf_slot {
   void          *cpu_ptr;
   NSUInteger     length;
   id<MTLBuffer>  buf;
   uint64_t       last_use;
};

struct nvk_thunk_metal_ctx {
   CAMetalLayer              *layer;
   id<MTLDevice>              device;
   id<MTLCommandQueue>        queue;
   id<MTLLibrary>             unpackLib;
   id<MTLFunction>            unpackVS;
   id<MTLFunction>            unpack422FS;
   id<MTLFunction>            unpack4x4FS;
   id<MTLFunction>            casFS;
   id<MTLRenderPipelineState> unpack422PSO[4];
   MTLPixelFormat             unpack422Fmt[4];
   uint32_t                   unpack422Count;
   id<MTLRenderPipelineState> unpack4x4PSO[4];
   MTLPixelFormat             unpack4x4Fmt[4];
   uint32_t                   unpack4x4Count;
   id<MTLRenderPipelineState> casPSO[4];
   MTLPixelFormat             casFmt[4];
   uint32_t                   casCount;
   /* 16-slot zero-copy MTLBuffer cache (avoids IOMemoryDescriptor churn per frame) */
   struct thunk_buf_slot      bufCache[THUNK_BUF_CACHE_N];
   uint64_t                   bufCacheTick;
   /* WS4 decode options */
   bool                       bilateral_chroma;
   /* WS5 MetalFX SpatialScaler + CAS state */
   int                        mfx_mode;       /* 0=off, 1=auto Retina, 2=scale, 3=explicit WxH */
   float                      mfx_scale;
   uint32_t                   mfx_req_w;
   uint32_t                   mfx_req_h;
   float                      mfx_cas_strength;
   bool                       mfx_logged;
   id<MTLFXSpatialScaler>     mfx_scaler;
   id<MTLTexture>             mfx_src_tex;
   id<MTLTexture>             mfx_scaled_tex;
   uint32_t                   mfx_in_w, mfx_in_h;
   uint32_t                   mfx_out_w, mfx_out_h;
   MTLPixelFormat             mfx_fmt;
   bool                       mfx_use_hdr;
   /* FPS logging */
   bool                       fps_log_enabled;
   uint64_t                   fps_win_start_ns;
   uint64_t                   fps_blit_ns_sum;
   uint32_t                   fps_frames;
   struct nvk_thunk_hud      *hud;
   struct nvk_thunk_mac_fg   *mac_fg;
   os_unfair_lock             out_lock;
   /* Fullscreen Cocoa window/view sync state */
   uint32_t                   last_sync_w;
   uint32_t                   last_sync_h;
   uint32_t                   fs_sync_countdown;
   uint64_t                   present_seq;
};

static const char *k_wsi_unpack_msl =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "struct VSOut { float4 pos [[position]]; float2 uv; };\n"
   "vertex VSOut ycocg_vs(uint vid [[vertex_id]]) {\n"
   "   VSOut o;\n"
   "   float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);\n"
   "   o.pos = float4(p, 0.0f, 1.0f);\n"
   "   o.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);\n"
   "   return o;\n"
   "}\n"
   "static inline float srgb_to_linear(float c) {\n"
   "   return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);\n"
   "}\n"
   "static inline float hash12(float2 p) {\n"
   "   float3 p3 = fract(float3(p.xyx) * 0.1031f);\n"
   "   p3 += dot(p3, p3.yzx + 33.33f);\n"
   "   return fract((p3.x + p3.y) * p3.z);\n"
   "}\n"
   "fragment float4 ycocg_fs(VSOut in [[stage_in]],\n"
   "                         device const uint *packed [[buffer(0)]],\n"
   "                         constant uint4 &params [[buffer(1)]]) {\n"
   "   uint x = min(uint(in.pos.x), params.x - 1u);\n"
   "   uint y = min(uint(in.pos.y), params.y - 1u);\n"
   "   uint w = packed[y * params.z + (x >> 1u)];\n"
   "   int Y  = int((w >> ((x & 1u) != 0u ? 8u : 0u)) & 0xFFu);\n"
   "   int Co = (int((w >> 16u) & 0xFFu) - 128) << 1;\n"
   "   int Cg = (int((w >> 24u) & 0xFFu) - 128) << 1;\n"
   "   int t  = Y - (Cg >> 1);\n"
   "   int b  = t - (Co >> 1);\n"
   "   int r  = b + Co;\n"
   "   int g  = Cg + t;\n"
   "   float3 rgb = float3(clamp(r, 0, 255), clamp(g, 0, 255), clamp(b, 0, 255)) * (1.0f / 255.0f);\n"
   "   if ((params.w & 1u) != 0u)\n"
   "      rgb = float3(srgb_to_linear(rgb.r), srgb_to_linear(rgb.g), srgb_to_linear(rgb.b));\n"
   "   return float4(rgb, 1.0f);\n"
   "}\n"
   "static inline float tile_luma_at(uint4 t, uint pi) {\n"
   "   float y_lo = float(t.x & 0x3FFu) * (1.0f / 1023.0f);\n"
   "   float y_hi = float((t.x >> 10u) & 0x3FFu) * (1.0f / 1023.0f);\n"
   "   uint idx = (pi < 8u) ? ((t.z >> (pi * 4u)) & 0xFu) : ((t.w >> ((pi - 8u) * 4u)) & 0xFu);\n"
   "   return y_lo + (y_hi - y_lo) * (float(idx) * (1.0f / 15.0f));\n"
   "}\n"
   "static inline void decode_quad(device const uint4 *tiles, uint stride_tiles,\n"
   "                               uint qw, uint qh, int qx_i, int qy_i,\n"
   "                               thread float &co, thread float &cg, thread float &y_avg) {\n"
   "   uint qx = uint(clamp(qx_i, 0, int(qw) - 1));\n"
   "   uint qy = uint(clamp(qy_i, 0, int(qh) - 1));\n"
   "   uint4 t = tiles[(qy >> 1u) * stride_tiles + (qx >> 1u)];\n"
   "   uint q = ((qy & 1u) << 1u) | (qx & 1u);\n"
   "   uint cmode = (t.x >> 29u) & 3u;\n"
   "   int step = (cmode == 0u) ? 1 : ((cmode == 1u) ? 4 : ((cmode == 2u) ? 16 : 73));\n"
   "   int co_min = int((t.x >> 20u) & 0x1FFu);\n"
   "   int cg_min = int((t.y & 0xFFu) | (((t.x >> 31u) & 1u) << 8u));\n"
   "   int dco = int((t.y >> (8u + q * 3u)) & 7u);\n"
   "   int dcg = int((t.y >> (20u + q * 3u)) & 7u);\n"
   "   co = float((co_min + dco * step) - 255) * (1.0f / 510.0f);\n"
   "   cg = float((cg_min + dcg * step) - 255) * (1.0f / 510.0f);\n"
   "   uint lx0 = (qx & 1u) * 2u;\n"
   "   uint ly0 = (qy & 1u) * 2u;\n"
   "   float y0 = tile_luma_at(t, ly0 * 4u + lx0);\n"
   "   float y1 = tile_luma_at(t, ly0 * 4u + lx0 + 1u);\n"
   "   float y2 = tile_luma_at(t, (ly0 + 1u) * 4u + lx0);\n"
   "   float y3 = tile_luma_at(t, (ly0 + 1u) * 4u + lx0 + 1u);\n"
   "   y_avg = (y0 + y1 + y2 + y3) * 0.25f;\n"
   "}\n"
   "fragment float4 ycocg4x4_fs(VSOut in [[stage_in]],\n"
   "                            device const uint4 *tiles [[buffer(0)]],\n"
   "                            constant uint4 &params [[buffer(1)]]) {\n"
   "   uint x = min(uint(in.pos.x), params.x - 1u);\n"
   "   uint y = min(uint(in.pos.y), params.y - 1u);\n"
   "   uint tx = x >> 2u;\n"
   "   uint ty = y >> 2u;\n"
   "   uint stride_tiles = params.z;\n"
   "   uint4 ct = tiles[ty * stride_tiles + tx];\n"
   "   uint pi = (y & 3u) * 4u + (x & 3u);\n"
   "   float Y = tile_luma_at(ct, pi);\n"
   "   uint qw = ((params.x + 3u) >> 2u) * 2u;\n"
   "   uint qh = ((params.y + 3u) >> 2u) * 2u;\n"
   "   float Co = 0.0f, Cg = 0.0f;\n"
   "   if ((params.w & 2u) != 0u) {\n"
   "      float fx = (float(x) + 0.5f) * 0.5f - 0.5f;\n"
   "      float fy = (float(y) + 0.5f) * 0.5f - 0.5f;\n"
   "      int x0 = int(floor(fx));\n"
   "      int y0 = int(floor(fy));\n"
   "      float txf = fx - float(x0);\n"
   "      float tyf = fy - float(y0);\n"
   "      float co_sum = 0.0f, cg_sum = 0.0f, w_sum = 0.0f;\n"
   "      for (int dy = 0; dy < 2; dy++) {\n"
   "         float wy = (dy == 0) ? (1.0f - tyf) : tyf;\n"
   "         for (int dx = 0; dx < 2; dx++) {\n"
   "            float wx = (dx == 0) ? (1.0f - txf) : txf;\n"
   "            float cs, gs, ys;\n"
   "            decode_quad(tiles, stride_tiles, qw, qh, x0 + dx, y0 + dy, cs, gs, ys);\n"
   "            float wb = wx * wy * exp(-fabs(Y - ys) * 14.0f);\n"
   "            co_sum += cs * wb;\n"
   "            cg_sum += gs * wb;\n"
   "            w_sum += wb;\n"
   "         }\n"
   "      }\n"
   "      if (w_sum > 1e-4f) {\n"
   "         float inv = 1.0f / w_sum;\n"
   "         Co = co_sum * inv;\n"
   "         Cg = cg_sum * inv;\n"
   "      } else {\n"
   "         float dummy;\n"
   "         decode_quad(tiles, stride_tiles, qw, qh, int(x >> 1u), int(y >> 1u), Co, Cg, dummy);\n"
   "      }\n"
   "   } else {\n"
   "      float dummy;\n"
   "      decode_quad(tiles, stride_tiles, qw, qh, int(x >> 1u), int(y >> 1u), Co, Cg, dummy);\n"
   "   }\n"
   "   float t = Y - Cg;\n"
   "   float3 rgb = float3(t + Co, Y + Cg, t - Co);\n"
   "   float dither = (hash12(in.pos.xy) + hash12(in.pos.xy + float2(17.3f, 9.2f)) - 1.0f) * (0.5f / 255.0f);\n"
   "   rgb = clamp(rgb + dither, 0.0f, 1.0f);\n"
   "   if ((params.w & 1u) != 0u)\n"
   "      rgb = float3(srgb_to_linear(rgb.r), srgb_to_linear(rgb.g), srgb_to_linear(rgb.b));\n"
   "   return float4(rgb, 1.0f);\n"
   "}\n"
   "fragment float4 cas_fs(VSOut in [[stage_in]],\n"
   "                       texture2d<float> src [[texture(0)]],\n"
   "                       constant float4 &params [[buffer(0)]]) {\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 uv = in.uv;\n"
   "   float2 texel = params.xy;\n"
   "   float sharp = params.z;\n"
   "   float3 c = src.sample(s, uv).rgb;\n"
   "   if (sharp <= 0.001f) return float4(c, 1.0f);\n"
   "   float3 n = src.sample(s, uv + float2(0.0f, -texel.y)).rgb;\n"
   "   float3 so = src.sample(s, uv + float2(0.0f,  texel.y)).rgb;\n"
   "   float3 w = src.sample(s, uv + float2(-texel.x, 0.0f)).rgb;\n"
   "   float3 e = src.sample(s, uv + float2( texel.x, 0.0f)).rgb;\n"
   "   float3 mn = min(min(min(n, so), min(w, e)), c);\n"
   "   float3 mx = max(max(max(n, so), max(w, e)), c);\n"
   "   float3 amp = clamp(min(mn, max(float3(1.0f) - mx, float3(0.0f))) / max(mx, float3(1e-4f)), 0.0f, 1.0f);\n"
   "   amp = sqrt(amp);\n"
   "   float peak = -1.0f / mix(8.0f, 5.0f, clamp(sharp, 0.0f, 1.0f));\n"
   "   float3 wt = amp * peak;\n"
   "   float3 out_c = (c + (n + so + w + e) * wt) / max(float3(1.0f) + 4.0f * wt, float3(1e-4f));\n"
   "   return float4(max(out_c, float3(0.0f)), 1.0f);\n"
   "}\n";

static id<MTLRenderPipelineState>
thunk_metal_get_pso(struct nvk_thunk_metal_ctx *ctx,
                    id<MTLFunction> fs,
                    id<MTLRenderPipelineState> psos[4],
                    MTLPixelFormat fmts[4],
                    uint32_t *count,
                    MTLPixelFormat fmt,
                    const char *label) {
   for (uint32_t i = 0; i < *count; i++) {
      if (fmts[i] == fmt)
         return psos[i];
   }
   if (!ctx->unpackVS || !fs || *count >= 4)
      return nil;
   MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
   desc.vertexFunction = ctx->unpackVS;
   desc.fragmentFunction = fs;
   desc.colorAttachments[0].pixelFormat = fmt;
   NSError *err = nil;
   id<MTLRenderPipelineState> pso = [ctx->device newRenderPipelineStateWithDescriptor:desc error:&err];
   [desc release];
   if (!pso) {
      if (err)
         NSLog(@"[thunk-metal] Failed to build %s PSO (fmt=%lu): %@", label, (unsigned long)fmt, err);
      return nil;
   }
   uint32_t idx = (*count)++;
   fmts[idx] = fmt;
   psos[idx] = pso;
   return pso;
}

static id<MTLBuffer>
thunk_metal_get_cached_buf(struct nvk_thunk_metal_ctx *ctx, void *cpu_ptr, NSUInteger aligned) {
   uint32_t victim = 0;
   uint64_t oldest = UINT64_MAX;
   for (uint32_t i = 0; i < THUNK_BUF_CACHE_N; i++) {
      struct thunk_buf_slot *s = &ctx->bufCache[i];
      if (s->buf && s->cpu_ptr == cpu_ptr && s->length == aligned) {
         s->last_use = ++ctx->bufCacheTick;
         return s->buf;
      }
      if (!s->buf) {
         victim = i;
         oldest = 0;
         break;
      }
      if (s->last_use < oldest) {
         oldest = s->last_use;
         victim = i;
      }
   }
   struct thunk_buf_slot *vs = &ctx->bufCache[victim];
   if (vs->buf) {
      [vs->buf release];
      vs->buf = nil;
      vs->cpu_ptr = NULL;
      vs->length = 0;
   }
   id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:cpu_ptr
                                                      length:aligned
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
   if (buf) {
      vs->cpu_ptr = cpu_ptr;
      vs->length = aligned;
      vs->buf = buf;
      vs->last_use = ++ctx->bufCacheTick;
   }
   return buf;
}

static void thunk_metal_release_mfx(struct nvk_thunk_metal_ctx *ctx) {
   if (ctx->mfx_scaler) { [ctx->mfx_scaler release]; ctx->mfx_scaler = nil; }
   if (ctx->mfx_src_tex) { [ctx->mfx_src_tex release]; ctx->mfx_src_tex = nil; }
   if (ctx->mfx_scaled_tex) { [ctx->mfx_scaled_tex release]; ctx->mfx_scaled_tex = nil; }
   ctx->mfx_in_w = ctx->mfx_in_h = ctx->mfx_out_w = ctx->mfx_out_h = 0;
}

static float thunk_display_backing_scale(void) {
   CGDisplayModeRef dm = CGDisplayCopyDisplayMode(CGMainDisplayID());
   float scale = 1.0f;
   if (dm) {
      size_t pw = CGDisplayModeGetPixelWidth(dm);
      size_t lw = CGDisplayModeGetWidth(dm);
      if (lw > 0 && pw > lw) {
         scale = (float)pw / (float)lw;
      }
      CGDisplayModeRelease(dm);
   }
   if (scale < 1.0f) scale = 1.0f;
   if (scale > 2.0f) scale = 2.0f;
   return scale;
}

static bool thunk_metal_ensure_mfx(struct nvk_thunk_metal_ctx *ctx,
                                   uint32_t in_w, uint32_t in_h,
                                   MTLPixelFormat fmt, bool want_hdr,
                                   uint32_t *out_w, uint32_t *out_h) {
   if (ctx->mfx_mode == 0 || !ctx->device)
      return false;

   uint32_t tw = in_w, th = in_h;
   if (ctx->mfx_mode == 1) {
      float sc = thunk_display_backing_scale();
      if (sc <= 1.01f) sc = 2.0f;
      tw = (uint32_t)lrintf((float)in_w * sc);
      th = (uint32_t)lrintf((float)in_h * sc);
   } else if (ctx->mfx_mode == 2) {
      tw = (uint32_t)lrintf((float)in_w * ctx->mfx_scale);
      th = (uint32_t)lrintf((float)in_h * ctx->mfx_scale);
   } else if (ctx->mfx_mode == 3) {
      tw = ctx->mfx_req_w;
      th = ctx->mfx_req_h;
   }
   /* Clamp max Retina/4K target cleanly to avoid OOM on large displays */
   if (tw > 3840U) { th = (uint32_t)((uint64_t)th * 3840ULL / tw); tw = 3840U; }
   if (th > 2400U) { tw = (uint32_t)((uint64_t)tw * 2400ULL / th); th = 2400U; }
   tw &= ~1U;
   th &= ~1U;
   if (tw <= in_w && th <= in_h)
      return false;

   if (![MTLFXSpatialScalerDescriptor supportsDevice:ctx->device])
      return false;

   bool use_hdr = want_hdr || (fmt == MTLPixelFormatRGBA16Float);
   if (!ctx->mfx_scaler ||
       ctx->mfx_in_w != in_w || ctx->mfx_in_h != in_h ||
       ctx->mfx_out_w != tw || ctx->mfx_out_h != th ||
       ctx->mfx_fmt != fmt || ctx->mfx_use_hdr != use_hdr) {
      thunk_metal_release_mfx(ctx);
      MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:in_w
                                                                                   height:in_h
                                                                                mipmapped:NO];
      sd.storageMode = MTLStorageModePrivate;
      sd.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
      ctx->mfx_src_tex = [ctx->device newTextureWithDescriptor:sd];

      MTLTextureDescriptor *od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:tw
                                                                                   height:th
                                                                                mipmapped:NO];
      od.storageMode = MTLStorageModePrivate;
      od.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite;
      ctx->mfx_scaled_tex = [ctx->device newTextureWithDescriptor:od];

      MTLFXSpatialScalerDescriptor *mfd = [[MTLFXSpatialScalerDescriptor alloc] init];
      mfd.inputWidth = in_w;
      mfd.inputHeight = in_h;
      mfd.outputWidth = tw;
      mfd.outputHeight = th;
      mfd.colorTextureFormat = fmt;
      mfd.outputTextureFormat = fmt;
      mfd.colorProcessingMode = use_hdr
         ? MTLFXSpatialScalerColorProcessingModeHDR
         : MTLFXSpatialScalerColorProcessingModePerceptual;
      ctx->mfx_scaler = [mfd newSpatialScalerWithDevice:ctx->device];
      [mfd release];

      if (!ctx->mfx_src_tex || !ctx->mfx_scaled_tex || !ctx->mfx_scaler) {
         NSLog(@"[thunk-metal] MetalFX SpatialScaler init failed (%ux%u -> %ux%u fmt=%lu)",
               in_w, in_h, tw, th, (unsigned long)fmt);
         thunk_metal_release_mfx(ctx);
         ctx->mfx_mode = 0;
         return false;
      }
      ctx->mfx_in_w = in_w; ctx->mfx_in_h = in_h;
      ctx->mfx_out_w = tw;  ctx->mfx_out_h = th;
      ctx->mfx_fmt = fmt;   ctx->mfx_use_hdr = use_hdr;
      /* Update ONLY drawableSize (never contentsScale!) so Wine mouse coords stay exact! */
      ctx->layer.drawableSize = CGSizeMake(tw, th);
      if (!ctx->mfx_logged) {
         ctx->mfx_logged = true;
         fprintf(stderr, "[thunk-metal] MetalFX SpatialScaler ENABLED: %ux%u -> %ux%u (fmt=%lu hdr=%d cas=%.2f)\n",
                 in_w, in_h, tw, th, (unsigned long)fmt, use_hdr ? 1 : 0, ctx->mfx_cas_strength);
         fflush(stderr);
      }
   }
   *out_w = tw;
   *out_h = th;
   return true;
}

static bool thunk_mtl_format(VkFormat fmt, MTLPixelFormat *out) {
   switch (fmt) {
   case VK_FORMAT_B8G8R8A8_SRGB:           *out = MTLPixelFormatBGRA8Unorm_sRGB; return true;
   case VK_FORMAT_B8G8R8A8_UNORM:          *out = MTLPixelFormatBGRA8Unorm;      return true;
   case VK_FORMAT_R16G16B16A16_SFLOAT:     *out = MTLPixelFormatRGBA16Float;     return true;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:*out = MTLPixelFormatRGB10A2Unorm;     return true;
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:*out = MTLPixelFormatBGR10A2Unorm;     return true;
   default: return false;
   }
}

static bool thunk_cg_colorspace(VkColorSpaceKHR cs, CGColorSpaceRef *out, bool *wants_edr) {
   CFStringRef name = NULL;
   *wants_edr = false;
   switch (cs) {
   case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR:          name = kCGColorSpaceSRGB; break;
   case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT:    name = kCGColorSpaceDisplayP3; break;
   case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT:    name = kCGColorSpaceExtendedLinearSRGB; *wants_edr = true; break;
   case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT: name = kCGColorSpaceExtendedSRGB; *wants_edr = true; break;
   case VK_COLOR_SPACE_HDR10_ST2084_EXT:            name = kCGColorSpaceITUR_2100_PQ; *wants_edr = true; break;
   case VK_COLOR_SPACE_HDR10_HLG_EXT:               name = kCGColorSpaceITUR_2100_HLG; *wants_edr = true; break;
   case VK_COLOR_SPACE_BT709_NONLINEAR_EXT:         name = kCGColorSpaceITUR_709; break;
   case VK_COLOR_SPACE_BT2020_LINEAR_EXT:           name = kCGColorSpaceLinearITUR_2020; break;
   case VK_COLOR_SPACE_PASS_THROUGH_EXT:            name = NULL; break;
   default: name = kCGColorSpaceSRGB; break;
   }
   *out = name ? CGColorSpaceCreateWithName(name) : NULL;
   return true;
}

uint64_t nvk_thunk_metal_get_hwnd(const void *ca_metal_layer) {
   @autoreleasepool {
      const CAMetalLayer *layer = (const CAMetalLayer *)ca_metal_layer;
      if (!layer) return 0;
      id del = layer.delegate;
      if (!del || ![del isKindOfClass:[NSView class]]) return 0;
      NSWindow *win = [(NSView *)del window];
      if (!win) return 0;
      SEL sel = NSSelectorFromString(@"hwnd");
      if (![win respondsToSelector:sel]) return 0;
      void *hwnd = ((void *(*)(id, SEL))objc_msgSend)(win, sel);
      return (uint64_t)(uintptr_t)hwnd;
   }
}

static volatile uint32_t g_fs_sync_inflight = 0;

static void thunk_metal_schedule_fullscreen_sync(CAMetalLayer *layer,
                                                 uint32_t sc_w, uint32_t sc_h,
                                                 bool throttle) {
   if (!layer) return;
   if (throttle) {
      if (__atomic_exchange_n(&g_fs_sync_inflight, 1U, __ATOMIC_ACQ_REL) != 0U)
         return;
   }
   CAMetalLayer *retained = [layer retain];
   dispatch_async(dispatch_get_main_queue(), ^{
      @autoreleasepool {
         id del = retained.delegate;
         NSView *metalView = (del && [del isKindOfClass:[NSView class]]) ? (NSView *)del : nil;
         NSWindow *win = metalView ? [metalView window] : nil;
         NSScreen *scr = win ? ([win screen] ?: [NSScreen mainScreen]) : nil;
         if (win && scr &&
             ([win styleMask] & NSWindowStyleMaskTitled) == 0 &&
             [win parentWindow] == nil) {
            [win setMaxSize:NSMakeSize(16384.0, 16384.0)];
            [win setContentMaxSize:NSMakeSize(16384.0, 16384.0)];
            NSRect sf = [scr frame];
            uint32_t sf_w = (uint32_t)lrint(sf.size.width);
            uint32_t sf_h = (uint32_t)lrint(sf.size.height);
            NSRect wf = [win frame];
            BOOL wine_is_fs = NO;
            SEL fsSel = NSSelectorFromString(@"isFullscreen");
            if ([win respondsToSelector:fsSel])
               wine_is_fs = ((BOOL (*)(id, SEL))objc_msgSend)(win, fsSel);
            BOOL anchored_top_left = (fabs(wf.origin.x - sf.origin.x) <= 2.0 &&
                                      fabs((wf.origin.y + wf.size.height) - (sf.origin.y + sf.size.height)) <= 2.0 &&
                                      wf.size.width >= 640.0 && wf.size.height >= 480.0);
            if (wine_is_fs || (sc_w == sf_w && sc_h == sf_h) || anchored_top_left) {
               if (fabs(wf.origin.x - sf.origin.x) > 0.5 ||
                   fabs(wf.origin.y - sf.origin.y) > 0.5 ||
                   fabs(wf.size.width - sf.size.width) > 0.5 ||
                   fabs(wf.size.height - sf.size.height) > 0.5) {
                  [win setFrame:sf display:YES];
               }
               NSView *cv = [win contentView];
               if (cv) {
                  NSSize cs = cv.bounds.size;
                  if (cs.width + 0.5 < sf.size.width || cs.height + 0.5 < sf.size.height)
                     [cv setFrameSize:sf.size];
                  if (metalView && !NSEqualRects(metalView.frame, cv.bounds))
                     [metalView setFrame:cv.bounds];
                  if (metalView && !CGRectEqualToRect(retained.frame, metalView.bounds))
                     retained.frame = metalView.bounds;
               }
            }
         }
         [retained release];
      }
      if (throttle)
         __atomic_store_n(&g_fs_sync_inflight, 0U, __ATOMIC_RELEASE);
   });
}

void nvk_thunk_metal_layer_size(const void *ca_metal_layer, uint32_t *w, uint32_t *h) {
   @autoreleasepool {
      const CAMetalLayer *layer = (const CAMetalLayer *)ca_metal_layer;
      if (!layer) {
         if (w) *w = 0;
         if (h) *h = 0;
         return;
      }
      CGSize sz = layer.bounds.size;
      CGFloat sc = layer.contentsScale > 0.0 ? layer.contentsScale : 1.0;
      if (w) *w = (uint32_t)(sz.width * sc);
      if (h) *h = (uint32_t)(sz.height * sc);
   }
}

VkResult nvk_thunk_metal_layer_configure(const void *ca_metal_layer,
                                         uint32_t width, uint32_t height,
                                         uint32_t image_count,
                                         VkFormat format,
                                         VkColorSpaceKHR color_space,
                                         bool opaque, bool immediate) {
   @autoreleasepool {
      CAMetalLayer *layer = (CAMetalLayer *)ca_metal_layer;
      if (!layer)
         return VK_ERROR_SURFACE_LOST_KHR;
      MTLPixelFormat mfmt;
      if (!thunk_mtl_format(format, &mfmt))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      CGColorSpaceRef cgcs = NULL;
      bool wants_edr = false;
      thunk_cg_colorspace(color_space, &cgcs, &wants_edr);
      layer.drawableSize = CGSizeMake(width, height);
      layer.pixelFormat = mfmt;
      layer.colorspace = cgcs;
      if (cgcs) CGColorSpaceRelease(cgcs);
      layer.wantsExtendedDynamicRangeContent = wants_edr;
      layer.maximumDrawableCount = image_count >= 3 ? 3 : 2;
      layer.opaque = opaque;
      layer.displaySyncEnabled = !immediate;
      layer.framebufferOnly = NO;
      thunk_metal_schedule_fullscreen_sync(layer, width, height, false);
      return VK_SUCCESS;
   }
}

void nvk_thunk_metal_set_hdr_metadata(const void *ca_metal_layer,
                                      const VkHdrMetadataEXT *meta) {
   (void)ca_metal_layer;
   (void)meta;
}

struct nvk_thunk_metal_ctx *nvk_thunk_metal_ctx_create(const void *ca_metal_layer) {
   @autoreleasepool {
      struct nvk_thunk_metal_ctx *ctx = calloc(1, sizeof(*ctx));
      if (!ctx) return NULL;
      const char *fenv = getenv("NVGPU_WSI_FPS_LOG");
      ctx->fps_log_enabled = (fenv && fenv[0] != '0' && fenv[0] != '\0');
      const char *benv = getenv("NVGPU_WSI_BILATERAL");
      ctx->bilateral_chroma = !(benv && benv[0] == '0');
      const char *menv = getenv("NVGPU_METALFX_UPSCALE");
      if (menv && menv[0] != '\0' && strcmp(menv, "0") != 0) {
         uint32_t rw = 0, rh = 0;
         if (sscanf(menv, "%ux%u", &rw, &rh) == 2 && rw >= 640U && rh >= 360U) {
            ctx->mfx_mode = 3;
            ctx->mfx_req_w = rw;
            ctx->mfx_req_h = rh;
         } else {
            float sc = strtof(menv, NULL);
            if (sc > 1.05f && sc <= 4.0f) {
               ctx->mfx_mode = 2;
               ctx->mfx_scale = sc;
            } else {
               ctx->mfx_mode = 1;
            }
         }
      }
      const char *cenv = getenv("NVGPU_METALFX_CAS");
      if (!cenv || !cenv[0]) cenv = getenv("NVGPU_CAS_SHARPEN");
      if (cenv && cenv[0] != '\0') {
         ctx->mfx_cas_strength = fmaxf(0.0f, fminf(1.0f, strtof(cenv, NULL)));
      } else {
         ctx->mfx_cas_strength = 0.45f;
      }
      ctx->fps_win_start_ns = thunk_now_ns();
      ctx->layer = [(CAMetalLayer *)ca_metal_layer retain];
      ctx->device = MTLCreateSystemDefaultDevice();
      ctx->queue = ctx->device ? [ctx->device newCommandQueue] : nil;
      if (ctx->layer && ctx->device)
         ctx->layer.device = ctx->device;
      if (ctx->device) {
         NSError *err = nil;
         NSString *src = [NSString stringWithUTF8String:k_wsi_unpack_msl];
         ctx->unpackLib = [ctx->device newLibraryWithSource:src options:nil error:&err];
         if (ctx->unpackLib) {
            ctx->unpackVS    = [ctx->unpackLib newFunctionWithName:@"ycocg_vs"];
            ctx->unpack422FS = [ctx->unpackLib newFunctionWithName:@"ycocg_fs"];
            ctx->unpack4x4FS = [ctx->unpackLib newFunctionWithName:@"ycocg4x4_fs"];
            ctx->casFS       = [ctx->unpackLib newFunctionWithName:@"cas_fs"];
         } else if (err) {
            NSLog(@"[thunk-metal] Failed to compile WSI unpack MSL library: %@", err);
         }
         ctx->hud = nvk_thunk_hud_create((void *)ctx->device);
         ctx->out_lock = OS_UNFAIR_LOCK_INIT;
         ctx->mac_fg = nvk_thunk_mac_fg_create((void *)ctx->device,
                                               (void *)ctx->queue,
                                               (void *)ctx->layer,
                                               ctx->fps_log_enabled);
      }
      return ctx;
   }
}

void nvk_thunk_metal_set_hud_source(struct nvk_thunk_metal_ctx *ctx,
                                    volatile void *gpu_shm_ptr,
                                    const char *api_name) {
   if (ctx && ctx->hud)
      nvk_thunk_hud_set_source(ctx->hud, gpu_shm_ptr, api_name);
}

void nvk_thunk_metal_ctx_destroy(struct nvk_thunk_metal_ctx *ctx) {
   if (!ctx) return;
   if (ctx->mac_fg) {
      nvk_thunk_mac_fg_destroy(ctx->mac_fg);
      ctx->mac_fg = NULL;
   }
   if (ctx->hud) {
      nvk_thunk_hud_destroy(ctx->hud);
      ctx->hud = NULL;
   }
   @autoreleasepool {
      thunk_metal_release_mfx(ctx);
      for (uint32_t i = 0; i < THUNK_BUF_CACHE_N; i++) {
         if (ctx->bufCache[i].buf) {
            [ctx->bufCache[i].buf release];
            ctx->bufCache[i].buf = nil;
         }
      }
      for (uint32_t i = 0; i < ctx->unpack422Count; i++) [ctx->unpack422PSO[i] release];
      for (uint32_t i = 0; i < ctx->unpack4x4Count; i++) [ctx->unpack4x4PSO[i] release];
      for (uint32_t i = 0; i < ctx->casCount; i++) [ctx->casPSO[i] release];
      [ctx->casFS release];
      [ctx->unpack4x4FS release];
      [ctx->unpack422FS release];
      [ctx->unpackVS release];
      [ctx->unpackLib release];
      [ctx->queue release];
      [ctx->device release];
      [ctx->layer release];
      free(ctx);
   }
}

void *nvk_thunk_metal_create_buffer(struct nvk_thunk_metal_ctx *ctx,
                                    void *cpu_ptr, uint32_t height, uint32_t row_pitch) {
   if (!ctx || !ctx->device || !cpu_ptr || height == 0 || row_pitch == 0)
      return NULL;
   @autoreleasepool {
      NSUInteger page_size = (NSUInteger)getpagesize();
      NSUInteger image_size = (NSUInteger)height * (NSUInteger)row_pitch;
      NSUInteger aligned = (image_size + page_size - 1UL) & ~(page_size - 1UL);
      id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:cpu_ptr
                                                         length:aligned
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
      return (void *)buf;
   }
}

void nvk_thunk_metal_destroy_buffer(void *mtl_buf) {
   if (!mtl_buf) return;
   @autoreleasepool {
      [(id<MTLBuffer>)mtl_buf release];
   }
}

static void thunk_metal_mac_fg_out_cb(void *user_ctx,
                                      void *mtl_cmd_buf,
                                      void *mtl_src_tex,
                                      void *mtl_dst_tex) {
   struct nvk_thunk_metal_ctx *ctx = (struct nvk_thunk_metal_ctx *)user_ctx;
   id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)mtl_cmd_buf;
   id<MTLTexture> src = (id<MTLTexture>)mtl_src_tex;
   id<MTLTexture> dst = (id<MTLTexture>)mtl_dst_tex;
   if (!ctx || !cb || !src || !dst) return;

   os_unfair_lock_lock(&ctx->out_lock);
   if (ctx->hud)
      nvk_thunk_hud_record_frame(ctx->hud);
   bool hud_drawn = false;
   bool mfx_active = (ctx->mfx_scaler != nil && ctx->mfx_out_w > 0 && ctx->mfx_out_h > 0 &&
                      src.width == ctx->mfx_in_w && src.height == ctx->mfx_in_h &&
                      dst.width == ctx->mfx_out_w && dst.height == ctx->mfx_out_h);
   if (mfx_active) {
      bool use_cas = (ctx->mfx_cas_strength > 0.001f && ctx->casFS != nil);
      id<MTLTexture> mfx_out = use_cas ? ctx->mfx_scaled_tex : dst;
      [ctx->mfx_scaler setColorTexture:src];
      [ctx->mfx_scaler setOutputTexture:mfx_out];
      [ctx->mfx_scaler encodeToCommandBuffer:cb];
      if (use_cas) {
         id<MTLRenderPipelineState> cpso =
            thunk_metal_get_pso(ctx, ctx->casFS, ctx->casPSO, ctx->casFmt, &ctx->casCount,
                                dst.pixelFormat, "CAS");
         if (cpso) {
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = dst;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
            if (renc) {
               float cparams[4] = {
                  1.0f / (float)mfx_out.width,
                  1.0f / (float)mfx_out.height,
                  ctx->mfx_cas_strength, 0.0f
               };
               [renc setRenderPipelineState:cpso];
               [renc setFragmentTexture:mfx_out atIndex:0];
               [renc setFragmentBytes:cparams length:sizeof(cparams) atIndex:0];
               [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
               if (ctx->hud) {
                  nvk_thunk_hud_encode_in_pass(ctx->hud, (void *)renc,
                                               (uint32_t)dst.pixelFormat,
                                               (uint32_t)dst.width,
                                               (uint32_t)dst.height);
                  hud_drawn = true;
               }
               [renc endEncoding];
            }
         }
      }
   } else {
      uint32_t cw = (uint32_t)(src.width < dst.width ? src.width : dst.width);
      uint32_t ch = (uint32_t)(src.height < dst.height ? src.height : dst.height);
      id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
      [benc copyFromTexture:src
                sourceSlice:0
                sourceLevel:0
               sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(cw, ch, 1)
                  toTexture:dst
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
      [benc endEncoding];
   }
   if (!hud_drawn && ctx->hud)
      nvk_thunk_hud_encode_standalone(ctx->hud, (void *)cb, (void *)dst);
   os_unfair_lock_unlock(&ctx->out_lock);
}

void nvk_thunk_metal_blit_and_present_mode(struct nvk_thunk_metal_ctx *ctx,
                                           void *cpu_ptr, void *cached_mtl_buf,
                                           uint32_t width, uint32_t height,
                                           uint32_t row_pitch,
                                           uint32_t packed_mode, bool is_srgb,
                                           bool guest_fg_active) {
   if (!ctx || !ctx->layer || !ctx->queue || !cpu_ptr)
      return;
   bool want_dump = (access("/tmp/nvgpu_dump_frame", F_OK) == 0);
   uint64_t t0 = ctx->fps_log_enabled ? thunk_now_ns() : 0;
   if (width != ctx->last_sync_w || height != ctx->last_sync_h) {
      ctx->last_sync_w = width;
      ctx->last_sync_h = height;
      ctx->fs_sync_countdown = 20U;
   }
   uint64_t pseq = ctx->present_seq++;
   if (ctx->fs_sync_countdown > 0) {
      ctx->fs_sync_countdown--;
      thunk_metal_schedule_fullscreen_sync(ctx->layer, width, height, true);
   } else if ((pseq & 63ULL) == 0) {
      thunk_metal_schedule_fullscreen_sync(ctx->layer, width, height, true);
   }
   @autoreleasepool {
      uint32_t mfx_out_w = 0, mfx_out_h = 0;
      bool mfx_active = thunk_metal_ensure_mfx(ctx, width, height, ctx->layer.pixelFormat,
                                               ctx->layer.wantsExtendedDynamicRangeContent,
                                               &mfx_out_w, &mfx_out_h);
      bool fg_emit_interp = false;
      id<MTLTexture> fg_dst = ctx->mac_fg
         ? (id<MTLTexture>)nvk_thunk_mac_fg_begin_frame(ctx->mac_fg, width, height,
                                                        (uint32_t)ctx->layer.pixelFormat,
                                                        guest_fg_active, &fg_emit_interp)
         : nil;
      bool gpu_dump = want_dump && (ctx->hud != NULL || packed_mode != 0U || mfx_active || fg_dst != nil);
      if (want_dump && !gpu_dump)
         thunk_maybe_dump_frame((const uint8_t *)cpu_ptr, width, height, row_pitch, ctx->layer.pixelFormat);

      id<CAMetalDrawable> drawable = [ctx->layer nextDrawable];
      if (!drawable)
         return;
      id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
      if (!cb)
         return;

      uint32_t rows = (packed_mode == 2U) ? ((height + 3U) / 4U) : height;
      NSUInteger image_size = (NSUInteger)rows * (NSUInteger)row_pitch;
      id<MTLBuffer> src = (id<MTLBuffer>)cached_mtl_buf;
      if (!src) {
         NSUInteger page_size = (NSUInteger)getpagesize();
         NSUInteger aligned = (image_size + page_size - 1UL) & ~(page_size - 1UL);
         src = thunk_metal_get_cached_buf(ctx, cpu_ptr, aligned);
      }

      id<MTLTexture> unpack_dst = fg_dst ? fg_dst : (mfx_active ? ctx->mfx_src_tex : drawable.texture);
      bool hud_drawn = false;

      if (packed_mode != 0U && src) {
         id<MTLFunction> fs = (packed_mode == 2U) ? ctx->unpack4x4FS : ctx->unpack422FS;
         id<MTLRenderPipelineState> pso = (packed_mode == 2U)
            ? thunk_metal_get_pso(ctx, fs, ctx->unpack4x4PSO, ctx->unpack4x4Fmt, &ctx->unpack4x4Count,
                                  unpack_dst.pixelFormat, "YCoCg4x4")
            : thunk_metal_get_pso(ctx, fs, ctx->unpack422PSO, ctx->unpack422Fmt, &ctx->unpack422Count,
                                  unpack_dst.pixelFormat, "YCoCg422");
         if (pso) {
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = unpack_dst;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
            if (renc) {
               uint32_t flags = (is_srgb ? 1U : 0U) | (ctx->bilateral_chroma ? 2U : 0U);
               uint32_t stride_units = (packed_mode == 2U) ? (row_pitch / 16U) : (row_pitch / 4U);
               uint32_t params[4] = { width, height, stride_units, flags };
               [renc setRenderPipelineState:pso];
               [renc setFragmentBuffer:src offset:0 atIndex:0];
               [renc setFragmentBytes:params length:sizeof(params) atIndex:1];
               [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
               if (!fg_dst && !mfx_active && ctx->hud) {
                  nvk_thunk_hud_encode_in_pass(ctx->hud, (void *)renc,
                                               (uint32_t)drawable.texture.pixelFormat,
                                               (uint32_t)drawable.texture.width,
                                               (uint32_t)drawable.texture.height);
                  hud_drawn = true;
               }
               [renc endEncoding];
            }
         }
      } else {
         id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
         if (enc && src) {
            uint32_t copy_w = width;
            uint32_t copy_h = height;
            if (copy_w > (uint32_t)unpack_dst.width) copy_w = (uint32_t)unpack_dst.width;
            if (copy_h > (uint32_t)unpack_dst.height) copy_h = (uint32_t)unpack_dst.height;
            [enc copyFromBuffer:src
                   sourceOffset:0
              sourceBytesPerRow:row_pitch
            sourceBytesPerImage:image_size
                     sourceSize:MTLSizeMake(copy_w, copy_h, 1)
                      toTexture:unpack_dst
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
            [enc endEncoding];
         } else if (enc) {
            [enc endEncoding];
         }
      }

      if (fg_dst) {
         nvk_thunk_mac_fg_finish_and_present(ctx->mac_fg, (void *)cb, (void *)drawable,
                                             fg_emit_interp, gpu_dump,
                                             thunk_metal_mac_fg_out_cb, ctx);
         hud_drawn = true;
      } else if (mfx_active && ctx->mfx_scaler) {
         thunk_metal_mac_fg_out_cb(ctx, (void *)cb, (void *)ctx->mfx_src_tex, (void *)drawable.texture);
         hud_drawn = true;
      }

      if (!hud_drawn && ctx->hud)
         nvk_thunk_hud_encode_standalone(ctx->hud, (void *)cb, (void *)drawable.texture);

      /* Record 1:1 with each presented CAMetalDrawable. When fg_dst or mfx_active
       * runs, thunk_metal_mac_fg_out_cb records each output present (cb0 and cb1). */
      if (ctx->hud && !fg_dst && !(mfx_active && ctx->mfx_scaler))
         nvk_thunk_hud_record_frame(ctx->hud);

      if (gpu_dump) {
         uint32_t dw = (uint32_t)drawable.texture.width;
         uint32_t dh = (uint32_t)drawable.texture.height;
         MTLPixelFormat dump_fmt = drawable.texture.pixelFormat;
         uint32_t bpr = dw * 4U;
         id<MTLBuffer> rb = [ctx->device newBufferWithLength:(NSUInteger)bpr * dh
                                                     options:MTLResourceStorageModeShared];
         if (rb) {
            id<MTLBlitCommandEncoder> benc = [cb blitCommandEncoder];
            [benc copyFromTexture:drawable.texture
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(dw, dh, 1)
                         toBuffer:rb
                destinationOffset:0
           destinationBytesPerRow:bpr
         destinationBytesPerImage:(NSUInteger)bpr * dh];
            [benc endEncoding];
         }
         [cb presentDrawable:drawable];
         [cb commit];
         if (rb) {
            [cb waitUntilCompleted];
            thunk_maybe_dump_frame((const uint8_t *)[rb contents], dw, dh, bpr, dump_fmt);
            [rb release];
         }
      } else {
         [cb presentDrawable:drawable];
         [cb commit];
      }
   }
   if (ctx->fps_log_enabled) {
      uint64_t now = thunk_now_ns();
      ctx->fps_blit_ns_sum += (now - t0);
      ctx->fps_frames++;
      uint64_t dt_ns = now - ctx->fps_win_start_ns;
      if (dt_ns >= 2000000000ULL && ctx->fps_frames > 0) {
         double dt_s = (double)dt_ns * 1e-9;
         double fps = (double)ctx->fps_frames / dt_s;
         double frame_ms = (dt_s * 1000.0) / (double)ctx->fps_frames;
         double blit_ms = ((double)ctx->fps_blit_ns_sum * 1e-6) / (double)ctx->fps_frames;
         fprintf(stderr, "[wsi-fps] %ux%u: %.2f FPS (%.2f ms/frame, metal_blit=%.2f ms)\n",
                 width, height, fps, frame_ms, blit_ms);
         fflush(stderr);
         ctx->fps_win_start_ns = now;
         ctx->fps_blit_ns_sum = 0;
         ctx->fps_frames = 0;
      }
   }
}

void nvk_thunk_metal_blit_and_present_ex(struct nvk_thunk_metal_ctx *ctx,
                                         void *cpu_ptr, void *cached_mtl_buf,
                                         uint32_t width, uint32_t height,
                                         uint32_t row_pitch,
                                         bool packed_422, bool is_srgb) {
   nvk_thunk_metal_blit_and_present_mode(ctx, cpu_ptr, cached_mtl_buf,
                                         width, height, row_pitch,
                                         packed_422 ? 1U : 0U, is_srgb, false);
}

void nvk_thunk_metal_blit_and_present(struct nvk_thunk_metal_ctx *ctx,
                                      void *cpu_ptr, void *cached_mtl_buf,
                                      uint32_t width, uint32_t height,
                                      uint32_t row_pitch) {
   nvk_thunk_metal_blit_and_present_mode(ctx, cpu_ptr, cached_mtl_buf,
                                         width, height, row_pitch, 0U, false, false);
}
