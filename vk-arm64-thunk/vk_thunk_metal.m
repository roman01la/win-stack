/*
 * vk_thunk_metal.m
 *
 * Client-side CAMetalLayer zero-copy presentation helper for libvulkan_nouveau_thunk.dylib.
 * Wraps the shared-memory linear GART swapchain staging buffers returned by nvk-vkd
 * as zero-copy MTLBuffers (newBufferWithBytesNoCopy:) and blits to CAMetalDrawable.
 */
#include "vk_thunk_metal.h"

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct nvk_thunk_metal_ctx {
   CAMetalLayer      *layer;
   id<MTLDevice>      device;
   id<MTLCommandQueue> queue;
};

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
      ctx->layer = [(CAMetalLayer *)ca_metal_layer retain];
      ctx->device = MTLCreateSystemDefaultDevice();
      ctx->queue = ctx->device ? [ctx->device newCommandQueue] : nil;
      if (ctx->layer && ctx->device)
         ctx->layer.device = ctx->device;
      return ctx;
   }
}

void nvk_thunk_metal_ctx_destroy(struct nvk_thunk_metal_ctx *ctx) {
   if (!ctx) return;
   @autoreleasepool {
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

void nvk_thunk_metal_blit_and_present(struct nvk_thunk_metal_ctx *ctx,
                                      void *cpu_ptr, void *cached_mtl_buf,
                                      uint32_t width, uint32_t height,
                                      uint32_t row_pitch) {
   if (!ctx || !ctx->layer || !ctx->queue || !cpu_ptr)
      return;
   @autoreleasepool {
      id<CAMetalDrawable> drawable = [ctx->layer nextDrawable];
      if (!drawable)
         return;
      id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
      if (!cb)
         return;
      id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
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
      [cb presentDrawable:drawable];
      [cb commit];
   }
}
