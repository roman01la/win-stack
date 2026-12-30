/*
 * vk_thunk_metal.m
 *
 * Client-side CAMetalLayer zero-copy presentation helper for libvulkan_nouveau_thunk.dylib.
 * Wraps the shared-memory linear GART swapchain staging buffers returned by nvk-vkd
 * as zero-copy MTLBuffers (newBufferWithBytesNoCopy:) and blits to CAMetalDrawable.
 */
#include "vk_thunk_metal.h"
#include "vk_thunk_hud.h"

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static uint64_t thunk_now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void thunk_maybe_dump_frame(const uint8_t *cpu_ptr, uint32_t width, uint32_t height,
                                   uint32_t row_pitch, bool packed_422, MTLPixelFormat pfmt) {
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
      bool is_rgba8 = (pfmt == MTLPixelFormatRGBA8Unorm || pfmt == MTLPixelFormatRGBA8Unorm_sRGB);
      for (uint32_t y = 0; y < height; y++) {
         if (packed_422) {
            const uint32_t *src = (const uint32_t *)(cpu_ptr + (size_t)y * row_pitch);
            for (uint32_t x = 0; x < width; x++) {
               uint32_t w = src[x >> 1];
               int Y  = (int)((w >> ((x & 1U) ? 8U : 0U)) & 0xFFU);
               int Co = ((int)((w >> 16U) & 0xFFU) - 128) << 1;
               int Cg = ((int)((w >> 24U) & 0xFFU) - 128) << 1;
               int t  = Y - (Cg >> 1);
               int b  = t - (Co >> 1);
               int r  = b + Co;
               int g  = Cg + t;
               row[x * 3 + 0] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
               row[x * 3 + 1] = (uint8_t)(g < 0 ? 0 : (g > 255 ? 255 : g));
               row[x * 3 + 2] = (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b));
            }
         } else if (is_rgb10a2) {
            const uint32_t *src = (const uint32_t *)(cpu_ptr + (size_t)y * row_pitch);
            for (uint32_t x = 0; x < width; x++) {
               uint32_t w = src[x];
               row[x * 3 + 0] = (uint8_t)((w & 0x3FFU) >> 2);
               row[x * 3 + 1] = (uint8_t)(((w >> 10U) & 0x3FFU) >> 2);
               row[x * 3 + 2] = (uint8_t)(((w >> 20U) & 0x3FFU) >> 2);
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

struct nvk_thunk_metal_ctx {
   CAMetalLayer              *layer;
   id<MTLDevice>              device;
   id<MTLCommandQueue>        queue;
   id<MTLLibrary>             unpackLib;
   id<MTLFunction>            unpackVS;
   id<MTLFunction>            unpackFS;
   id<MTLRenderPipelineState> unpackPSO[4];
   MTLPixelFormat             unpackFmt[4];
   uint32_t                   unpackPSOCount;
   bool                       fps_log_enabled;
   uint64_t                   fps_win_start_ns;
   uint64_t                   fps_blit_ns_sum;
   uint32_t                   fps_frames;
   struct nvk_thunk_hud      *hud;
};

static const char *k_wsi_ycocg422_msl =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "struct VSOut { float4 pos [[position]]; };\n"
   "vertex VSOut ycocg_vs(uint vid [[vertex_id]]) {\n"
   "   VSOut o;\n"
   "   float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);\n"
   "   o.pos = float4(p, 0.0f, 1.0f);\n"
   "   return o;\n"
   "}\n"
   "static inline float srgb_to_linear(float c) {\n"
   "   return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);\n"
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
   "   if (params.w != 0u)\n"
   "      rgb = float3(srgb_to_linear(rgb.r), srgb_to_linear(rgb.g), srgb_to_linear(rgb.b));\n"
   "   return float4(rgb, 1.0f);\n"
   "}\n";

static id<MTLRenderPipelineState>
thunk_metal_get_unpack_pso(struct nvk_thunk_metal_ctx *ctx, MTLPixelFormat fmt) {
   for (uint32_t i = 0; i < ctx->unpackPSOCount; i++) {
      if (ctx->unpackFmt[i] == fmt)
         return ctx->unpackPSO[i];
   }
   if (!ctx->unpackVS || !ctx->unpackFS || ctx->unpackPSOCount >= 4)
      return nil;
   MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
   desc.vertexFunction = ctx->unpackVS;
   desc.fragmentFunction = ctx->unpackFS;
   desc.colorAttachments[0].pixelFormat = fmt;
   NSError *err = nil;
   id<MTLRenderPipelineState> pso = [ctx->device newRenderPipelineStateWithDescriptor:desc error:&err];
   [desc release];
   if (!pso) {
      if (err)
         NSLog(@"[thunk-metal] Failed to build YCoCg422 unpack PSO (fmt=%lu): %@", (unsigned long)fmt, err);
      return nil;
   }
   uint32_t idx = ctx->unpackPSOCount++;
   ctx->unpackFmt[idx] = fmt;
   ctx->unpackPSO[idx] = pso;
   return pso;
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
      ctx->fps_win_start_ns = thunk_now_ns();
      ctx->layer = [(CAMetalLayer *)ca_metal_layer retain];
      ctx->device = MTLCreateSystemDefaultDevice();
      ctx->queue = ctx->device ? [ctx->device newCommandQueue] : nil;
      if (ctx->layer && ctx->device)
         ctx->layer.device = ctx->device;
      if (ctx->device) {
         NSError *err = nil;
         NSString *src = [NSString stringWithUTF8String:k_wsi_ycocg422_msl];
         ctx->unpackLib = [ctx->device newLibraryWithSource:src options:nil error:&err];
         if (ctx->unpackLib) {
            ctx->unpackVS = [ctx->unpackLib newFunctionWithName:@"ycocg_vs"];
            ctx->unpackFS = [ctx->unpackLib newFunctionWithName:@"ycocg_fs"];
         } else if (err) {
            NSLog(@"[thunk-metal] Failed to compile YCoCg422 MSL library: %@", err);
         }
         ctx->hud = nvk_thunk_hud_create((void *)ctx->device);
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
   if (ctx->hud) {
      nvk_thunk_hud_destroy(ctx->hud);
      ctx->hud = NULL;
   }
   @autoreleasepool {
      for (uint32_t i = 0; i < ctx->unpackPSOCount; i++) {
         [ctx->unpackPSO[i] release];
         ctx->unpackPSO[i] = nil;
      }
      [ctx->unpackFS release];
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

void nvk_thunk_metal_blit_and_present_ex(struct nvk_thunk_metal_ctx *ctx,
                                         void *cpu_ptr, void *cached_mtl_buf,
                                         uint32_t width, uint32_t height,
                                         uint32_t row_pitch,
                                         bool packed_422, bool is_srgb) {
   if (!ctx || !ctx->layer || !ctx->queue || !cpu_ptr)
      return;
   bool want_dump = (access("/tmp/nvgpu_dump_frame", F_OK) == 0);
   if (want_dump && !ctx->hud)
      thunk_maybe_dump_frame((const uint8_t *)cpu_ptr, width, height, row_pitch, packed_422, ctx->layer.pixelFormat);
   if (ctx->hud)
      nvk_thunk_hud_record_frame(ctx->hud);
   uint64_t t0 = ctx->fps_log_enabled ? thunk_now_ns() : 0;
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [ctx->layer nextDrawable];
      if (!drawable)
         return;
      id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
      if (!cb)
         return;
      id<MTLBuffer> src = (id<MTLBuffer>)cached_mtl_buf;
      NSUInteger image_size = (NSUInteger)height * (NSUInteger)row_pitch;
      if (!src) {
         NSUInteger page_size = (NSUInteger)getpagesize();
         NSUInteger aligned = (image_size + page_size - 1UL) & ~(page_size - 1UL);
         src = [[ctx->device newBufferWithBytesNoCopy:cpu_ptr
                                               length:aligned
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil] autorelease];
      }
      if (packed_422 && src) {
         id<MTLRenderPipelineState> pso =
            thunk_metal_get_unpack_pso(ctx, drawable.texture.pixelFormat);
         if (pso) {
            MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.colorAttachments[0].texture = drawable.texture;
            rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
            if (renc) {
               uint32_t params[4] = { width, height, row_pitch / 4U, is_srgb ? 1U : 0U };
               [renc setRenderPipelineState:pso];
               [renc setFragmentBuffer:src offset:0 atIndex:0];
               [renc setFragmentBytes:params length:sizeof(params) atIndex:1];
               [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
               if (ctx->hud) {
                  nvk_thunk_hud_encode_in_pass(ctx->hud, (void *)renc,
                                               (uint32_t)drawable.texture.pixelFormat,
                                               (uint32_t)drawable.texture.width,
                                               (uint32_t)drawable.texture.height);
               }
               [renc endEncoding];
            }
         }
      } else {
         id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
         if (enc && src) {
            uint32_t copy_w = width;
            uint32_t copy_h = height;
            if (copy_w > (uint32_t)drawable.texture.width) copy_w = (uint32_t)drawable.texture.width;
            if (copy_h > (uint32_t)drawable.texture.height) copy_h = (uint32_t)drawable.texture.height;
            [enc copyFromBuffer:src
                   sourceOffset:0
              sourceBytesPerRow:row_pitch
            sourceBytesPerImage:image_size
                     sourceSize:MTLSizeMake(copy_w, copy_h, 1)
                      toTexture:drawable.texture
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
            [enc endEncoding];
         } else if (enc) {
            [enc endEncoding];
         }
         if (ctx->hud)
            nvk_thunk_hud_encode_standalone(ctx->hud, (void *)cb, (void *)drawable.texture);
      }
      if (want_dump && ctx->hud) {
         /* Single-frame readback of composited drawable (including HUD) */
         uint32_t dw = (uint32_t)drawable.texture.width;
         uint32_t dh = (uint32_t)drawable.texture.height;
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
            thunk_maybe_dump_frame((const uint8_t *)[rb contents], dw, dh, bpr, false, drawable.texture.pixelFormat);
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

void nvk_thunk_metal_blit_and_present(struct nvk_thunk_metal_ctx *ctx,
                                      void *cpu_ptr, void *cached_mtl_buf,
                                      uint32_t width, uint32_t height,
                                      uint32_t row_pitch) {
   nvk_thunk_metal_blit_and_present_ex(ctx, cpu_ptr, cached_mtl_buf,
                                       width, height, row_pitch, false, false);
}
