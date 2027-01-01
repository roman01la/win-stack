/*
 * vk_thunk_hud.m
 *
 * Optional zero-runtime-cost RTSS/MangoHud-style performance overlay composited
 * directly on Apple Silicon Metal during presentation.
 *
 * Design:
 * - Disabled by default (NV_HUD unset or 0) -> zero allocations, zero threads.
 * - Zero RTX 5070 GPU cost: composited as a single textured quad on Apple Silicon.
 * - Zero present-thread stalls: present thread only writes 1 monotonic timestamp
 *   to a lock-free ring buffer and draws the double-buffered MTLTexture.
 * - Background utility thread wakes every 250 ms to sample lock-free GPU SHM,
 *   unprivileged macOS CPU%/temp/power/clock/RAM (IOHID + IOReport + Mach),
 *   compute FPS / AVG / 1% low / frametime sparkline, and rasterize into the
 *   back MTLTexture via CoreGraphics + CoreText.
 */
#include "vk_thunk_hud.h"

#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <ctype.h>
#include <dlfcn.h>
#include <libproc.h>
#include <mach/mach.h>
#include <math.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/proc_info.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

/* ============================================================================
 * Unprivileged macOS IOHID + IOReport dynamic declarations
 * ============================================================================ */
typedef void *IOHIDEventSystemClientRef;
typedef void *IOHIDServiceClientRef;
typedef void *IOHIDEventRef;

extern IOHIDEventSystemClientRef IOHIDEventSystemClientCreate(CFAllocatorRef);
extern int IOHIDEventSystemClientSetMatching(IOHIDEventSystemClientRef, CFDictionaryRef);
extern CFArrayRef IOHIDEventSystemClientCopyServices(IOHIDEventSystemClientRef);
extern CFTypeRef IOHIDServiceClientCopyProperty(IOHIDServiceClientRef, CFStringRef);
extern IOHIDEventRef IOHIDServiceClientCopyEvent(IOHIDServiceClientRef, int64_t, int32_t, int64_t);
extern double IOHIDEventGetFloatValue(IOHIDEventRef, int32_t);

typedef CFDictionaryRef (*pfn_IOReportCopyChannelsInGroup)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef void (*pfn_IOReportMergeChannels)(CFMutableDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef void *(*pfn_IOReportCreateSubscription)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*pfn_IOReportCreateSamples)(void *, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*pfn_IOReportCreateSamplesDelta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef int (*pfn_IOReportIterate)(CFDictionaryRef, int (^)(CFDictionaryRef));
typedef CFStringRef (*pfn_IOReportChannelGetGroup)(CFDictionaryRef);
typedef CFStringRef (*pfn_IOReportChannelGetSubGroup)(CFDictionaryRef);
typedef CFStringRef (*pfn_IOReportChannelGetChannelName)(CFDictionaryRef);
typedef CFStringRef (*pfn_IOReportChannelGetUnitLabel)(CFDictionaryRef);
typedef int64_t (*pfn_IOReportSimpleGetIntegerValue)(CFDictionaryRef, int32_t);
typedef int32_t (*pfn_IOReportStateGetCount)(CFDictionaryRef);
typedef CFStringRef (*pfn_IOReportStateGetNameForIndex)(CFDictionaryRef, int32_t);
typedef int64_t (*pfn_IOReportStateGetResidency)(CFDictionaryRef, int32_t);

/* Logical dimensions (rendered at 2x Retina backing for razor-sharp typography) */
#define HUD_LOGICAL_W   248U
#define HUD_LOGICAL_H   514U
#define HUD_SCALE_BACK  2U
#define HUD_TEX_W       (HUD_LOGICAL_W * HUD_SCALE_BACK)
#define HUD_TEX_H       (HUD_LOGICAL_H * HUD_SCALE_BACK)

#define HUD_FT_RING_N   512U
#define HUD_FT_RING_M   (HUD_FT_RING_N - 1U)
#define HUD_GRAPH_N     120U
#define HUD_MAX_PSTATES 32U

enum hud_corner {
   HUD_CORNER_TL = 0,
   HUD_CORNER_TR = 1,
   HUD_CORNER_BL = 2,
   HUD_CORNER_BR = 3,
};

struct hud_ior_ctx {
   void *lib;
   pfn_IOReportCopyChannelsInGroup   copyCh;
   pfn_IOReportMergeChannels         mergeCh;
   pfn_IOReportCreateSubscription    createSub;
   pfn_IOReportCreateSamples         createSamp;
   pfn_IOReportCreateSamplesDelta    createDelta;
   pfn_IOReportIterate               iterate;
   pfn_IOReportChannelGetGroup       getGrp;
   pfn_IOReportChannelGetSubGroup    getSub;
   pfn_IOReportChannelGetChannelName getName;
   pfn_IOReportChannelGetUnitLabel   getUnit;
   pfn_IOReportSimpleGetIntegerValue getInt;
   pfn_IOReportStateGetCount         getSCnt;
   pfn_IOReportStateGetNameForIndex  getSName;
   pfn_IOReportStateGetResidency     getSRes;
   void                 *sub;
   CFMutableDictionaryRef sub_ch;
   CFDictionaryRef        prev_sample;
   uint64_t               prev_sample_ns;
   uint32_t               pcore_mhz[HUD_MAX_PSTATES];
   uint32_t               pcore_nstates;
};

struct nvk_thunk_hud {
   id<MTLDevice>              device;
   id<MTLLibrary>             lib;
   id<MTLFunction>            vs;
   id<MTLFunction>            fs;
   id<MTLRenderPipelineState> pso[6];
   MTLPixelFormat             pso_fmt[6];
   uint32_t                   pso_cnt;
   id<MTLSamplerState>        sampler;
   id<MTLTexture>             tex[2];
   volatile uint32_t          active_tex;   /* 0 or 1, swapped atomically by worker */
   volatile uint32_t          tex_ready;    /* 1 once first frame has been uploaded */

   volatile uint32_t          enabled;
   volatile uint32_t          corner;
   float                      user_scale;
   float                      bg_alpha;

   /* Optional GPU telemetry SHM (pointer into g_ctrl_shm + NV_HUD_SHM_OFF) */
   volatile struct nv_hud_gpu_stats *gpu_shm;
   bool                       gpu_shm_ref_taken;
   os_unfair_lock             meta_lock;
   char                       api_name[24];
   char                       tags[48];
   uint32_t                   render_w;
   uint32_t                   render_h;
   uint32_t                   output_w;
   uint32_t                   output_h;
   bool                       fg_active;

   /* Per-frame timing ring buffers (guarded by ft_lock so both cb0 and Mac-FG cb1 record safely) */
   os_unfair_lock             ft_lock;
   uint64_t                   last_frame_ns;
   uint32_t                   ft_ring_us[HUD_FT_RING_N];
   volatile uint32_t          ft_head;
   uint64_t                   last_base_frame_ns;
   uint32_t                   base_ft_ring_us[HUD_FT_RING_N];
   volatile uint32_t          base_ft_head;

   /* Background worker state */
   pthread_t                  worker;
   bool                       worker_started;
   volatile uint32_t          stop;
   pthread_mutex_t            mtx;
   pthread_cond_t             cv;

   /* Offscreen CoreGraphics backing buffer (BGRA8 premultiplied) */
   uint8_t                   *pixels;
   CGContextRef               cg_ctx;
   CTFontRef                  font_hdr;
   CTFontRef                  font_big;
   CTFontRef                  font_sup;
   CTFontRef                  font_row;
   CTFontRef                  font_val;
   CTFontRef                  font_unit;
   CTFontRef                  font_small;

   /* Host CPU/RAM sensor state */
   char                       cpu_hdr[48];
   char                       cpu_model[32];
   char                       cpu_suffix[16];
   uint64_t                   prev_cpu_ticks[4];
   bool                       have_prev_cpu;
   IOHIDEventSystemClientRef  hid_client;
   struct hud_ior_ctx         ior;

   /* Cached latest host readings (updated every 500 ms) */
   uint32_t                   cpu_util_pct;
   float                      cpu_temp_c;
   float                      cpu_power_w;
   uint32_t                   cpu_clock_mhz;
   uint32_t                   ram_used_mb;

   /* Frametime sparkline history (ms) */
   float                      graph_ms[HUD_GRAPH_N];
   uint32_t                   graph_head;
   uint32_t                   graph_cnt;
};

static inline uint64_t hud_now_ns(void) {
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

/* ============================================================================
 * Metal Shaders (single textured quad, premultiplied alpha, sRGB-aware)
 * ============================================================================ */
static const char *k_hud_msl =
   "#include <metal_stdlib>\n"
   "using namespace metal;\n"
   "struct HudParams {\n"
   "   float4 rect;       /* ndc_x0, ndc_y0, ndc_x1, ndc_y1 */\n"
   "   uint   linearize;  /* 1 for sRGB / linear-float targets */\n"
   "   uint3  _pad;\n"
   "};\n"
   "struct VSOut { float4 pos [[position]]; float2 uv; };\n"
   "vertex VSOut hud_vs(uint vid [[vertex_id]], constant HudParams &p [[buffer(0)]]) {\n"
   "   const float2 corners[6] = {\n"
   "      float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f),\n"
   "      float2(1.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)\n"
   "   };\n"
   "   float2 c = corners[vid];\n"
   "   VSOut o;\n"
   "   o.pos = float4(mix(p.rect.x, p.rect.z, c.x), mix(p.rect.y, p.rect.w, c.y), 0.0f, 1.0f);\n"
   "   o.uv = c;\n"
   "   return o;\n"
   "}\n"
   "static inline float srgb_to_lin(float c) {\n"
   "   return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);\n"
   "}\n"
   "fragment float4 hud_fs(VSOut in [[stage_in]],\n"
   "                       texture2d<float> tex [[texture(0)]],\n"
   "                       sampler smp [[sampler(0)]],\n"
   "                       constant HudParams &p [[buffer(0)]]) {\n"
   "   float4 col = tex.sample(smp, in.uv);\n"
   "   if (p.linearize != 0u && col.a > 1e-4f) {\n"
   "      float3 straight = clamp(col.rgb / col.a, 0.0f, 1.0f);\n"
   "      float3 lin = float3(srgb_to_lin(straight.r), srgb_to_lin(straight.g), srgb_to_lin(straight.b));\n"
   "      col.rgb = lin * col.a;\n"
   "   }\n"
   "   return col;\n"
   "}\n";

static id<MTLRenderPipelineState>
hud_get_pso(struct nvk_thunk_hud *hud, MTLPixelFormat fmt) {
   for (uint32_t i = 0; i < hud->pso_cnt; i++) {
      if (hud->pso_fmt[i] == fmt) return hud->pso[i];
   }
   if (!hud->vs || !hud->fs || hud->pso_cnt >= 6) return nil;
   MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
   d.vertexFunction = hud->vs;
   d.fragmentFunction = hud->fs;
   d.colorAttachments[0].pixelFormat = fmt;
   d.colorAttachments[0].blendingEnabled = YES;
   d.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
   d.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
   d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
   d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
   d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
   d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
   NSError *err = nil;
   id<MTLRenderPipelineState> pso = [hud->device newRenderPipelineStateWithDescriptor:d error:&err];
   [d release];
   if (!pso) return nil;
   uint32_t idx = hud->pso_cnt++;
   hud->pso_fmt[idx] = fmt;
   hud->pso[idx] = pso;
   return pso;
}

/* ============================================================================
 * Host Sensor Readers (100% unprivileged macOS Apple Silicon + fallback)
 * ============================================================================ */
static void hud_parse_cpu_brand(struct nvk_thunk_hud *hud) {
   char brand[128] = {0};
   size_t blen = sizeof(brand);
   if (sysctlbyname("machdep.cpu.brand_string", brand, &blen, NULL, 0) != 0 || !brand[0]) {
      strlcpy(hud->cpu_hdr, "HOST CPU", sizeof(hud->cpu_hdr));
      strlcpy(hud->cpu_model, "CPU", sizeof(hud->cpu_model));
      hud->cpu_suffix[0] = '\0';
      return;
   }
   /* Uppercase copy for clean RTSS styling */
   char up[128];
   size_t n = strlen(brand);
   if (n >= sizeof(up)) n = sizeof(up) - 1;
   for (size_t i = 0; i < n; i++) up[i] = (char)toupper((unsigned char)brand[i]);
   up[n] = '\0';

   /* Handle "APPLE M2 MAX", "APPLE M4 PRO", "APPLE M3", etc. */
   if (strncmp(up, "APPLE ", 6) == 0) {
      strlcpy(hud->cpu_hdr, "APPLE SILICON", sizeof(hud->cpu_hdr));
      const char *rest = up + 6;
      const char *sp = strchr(rest, ' ');
      if (sp) {
         size_t ml = (size_t)(sp - rest);
         if (ml >= sizeof(hud->cpu_model)) ml = sizeof(hud->cpu_model) - 1;
         memcpy(hud->cpu_model, rest, ml);
         hud->cpu_model[ml] = '\0';
         strlcpy(hud->cpu_suffix, sp + 1, sizeof(hud->cpu_suffix));
      } else {
         strlcpy(hud->cpu_model, rest, sizeof(hud->cpu_model));
         hud->cpu_suffix[0] = '\0';
      }
      return;
   }
   /* Generic fallback: split last token as model */
   char *last = strrchr(up, ' ');
   if (last && last != up) {
      *last = '\0';
      strlcpy(hud->cpu_hdr, up, sizeof(hud->cpu_hdr));
      strlcpy(hud->cpu_model, last + 1, sizeof(hud->cpu_model));
   } else {
      strlcpy(hud->cpu_hdr, "CPU", sizeof(hud->cpu_hdr));
      strlcpy(hud->cpu_model, up, sizeof(hud->cpu_model));
   }
   hud->cpu_suffix[0] = '\0';
}

static void hud_parse_gpu_name(const char *raw, char *hdr, size_t hsz,
                               char *model, size_t msz, char *suffix, size_t ssz) {
   if (!raw || !raw[0]) {
      strlcpy(hdr, "NVIDIA GEFORCE", hsz);
      strlcpy(model, "GPU", msz);
      suffix[0] = '\0';
      return;
   }
   char up[128];
   size_t n = strlen(raw);
   if (n >= sizeof(up)) n = sizeof(up) - 1;
   for (size_t i = 0; i < n; i++) up[i] = (char)toupper((unsigned char)raw[i]);
   up[n] = '\0';

   /* Find first numeric token (e.g. "5070" in "NVIDIA GEFORCE RTX 5070 TI") */
   char *p = up;
   char *num = NULL;
   while (*p) {
      if (isdigit((unsigned char)*p) && (p == up || p[-1] == ' ')) {
         num = p;
         break;
      }
      p++;
   }
   if (num && num > up) {
      size_t hl = (size_t)(num - up);
      while (hl > 0 && up[hl - 1] == ' ') hl--;
      if (hl >= hsz) hl = hsz - 1;
      memcpy(hdr, up, hl);
      hdr[hl] = '\0';
      char *sp = strchr(num, ' ');
      if (sp) {
         size_t ml = (size_t)(sp - num);
         if (ml >= msz) ml = msz - 1;
         memcpy(model, num, ml);
         model[ml] = '\0';
         strlcpy(suffix, sp + 1, ssz);
      } else {
         strlcpy(model, num, msz);
         suffix[0] = '\0';
      }
   } else {
      strlcpy(hdr, "GPU", hsz);
      strlcpy(model, up, msz);
      suffix[0] = '\0';
   }
}

static void hud_load_pmgr_pcore_freqs(struct hud_ior_ctx *ior) {
   ior->pcore_nstates = 0;
   CFMutableDictionaryRef match = IOServiceMatching("AppleARMIODevice");
   if (!match) return;
   io_iterator_t it = 0;
   if (IOServiceGetMatchingServices(kIOMainPortDefault, match, &it) != KERN_SUCCESS) return;
   io_registry_entry_t entry;
   while ((entry = IOIteratorNext(it)) != 0) {
      io_name_t name;
      if (IORegistryEntryGetName(entry, name) == KERN_SUCCESS && strcmp(name, "pmgr") == 0) {
         CFTypeRef prop = IORegistryEntryCreateCFProperty(entry, CFSTR("voltage-states5-sram"),
                                                          kCFAllocatorDefault, 0);
         if (prop && CFGetTypeID(prop) == CFDataGetTypeID()) {
            const uint8_t *bytes = CFDataGetBytePtr((CFDataRef)prop);
            CFIndex len = CFDataGetLength((CFDataRef)prop);
            for (CFIndex off = 0; off + 8 <= len && ior->pcore_nstates < HUD_MAX_PSTATES; off += 8) {
               uint32_t hz = 0;
               memcpy(&hz, bytes + off, 4);
               if (hz > 0) ior->pcore_mhz[ior->pcore_nstates++] = hz / 1000000U;
            }
         }
         if (prop) CFRelease(prop);
         IOObjectRelease(entry);
         break;
      }
      IOObjectRelease(entry);
   }
   IOObjectRelease(it);
}

static void hud_sensors_init(struct nvk_thunk_hud *hud) {
   hud_parse_cpu_brand(hud);

   /* IOHID die temperature client */
   hud->hid_client = IOHIDEventSystemClientCreate(kCFAllocatorDefault);
   if (hud->hid_client) {
      NSDictionary *match = @{ @"PrimaryUsagePage": @(0xff00), @"PrimaryUsage": @(5) };
      IOHIDEventSystemClientSetMatching(hud->hid_client, (__bridge CFDictionaryRef)match);
   }

   /* IOReport CPU Energy + P-core DVFS frequency */
   struct hud_ior_ctx *ior = &hud->ior;
   hud_load_pmgr_pcore_freqs(ior);
   ior->lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
   if (ior->lib) {
      ior->copyCh      = (pfn_IOReportCopyChannelsInGroup)dlsym(ior->lib, "IOReportCopyChannelsInGroup");
      ior->mergeCh     = (pfn_IOReportMergeChannels)dlsym(ior->lib, "IOReportMergeChannels");
      ior->createSub   = (pfn_IOReportCreateSubscription)dlsym(ior->lib, "IOReportCreateSubscription");
      ior->createSamp  = (pfn_IOReportCreateSamples)dlsym(ior->lib, "IOReportCreateSamples");
      ior->createDelta = (pfn_IOReportCreateSamplesDelta)dlsym(ior->lib, "IOReportCreateSamplesDelta");
      ior->iterate     = (pfn_IOReportIterate)dlsym(ior->lib, "IOReportIterate");
      ior->getGrp      = (pfn_IOReportChannelGetGroup)dlsym(ior->lib, "IOReportChannelGetGroup");
      ior->getSub      = (pfn_IOReportChannelGetSubGroup)dlsym(ior->lib, "IOReportChannelGetSubGroup");
      ior->getName     = (pfn_IOReportChannelGetChannelName)dlsym(ior->lib, "IOReportChannelGetChannelName");
      ior->getUnit     = (pfn_IOReportChannelGetUnitLabel)dlsym(ior->lib, "IOReportChannelGetUnitLabel");
      ior->getInt      = (pfn_IOReportSimpleGetIntegerValue)dlsym(ior->lib, "IOReportSimpleGetIntegerValue");
      ior->getSCnt     = (pfn_IOReportStateGetCount)dlsym(ior->lib, "IOReportStateGetCount");
      ior->getSName    = (pfn_IOReportStateGetNameForIndex)dlsym(ior->lib, "IOReportStateGetNameForIndex");
      ior->getSRes     = (pfn_IOReportStateGetResidency)dlsym(ior->lib, "IOReportStateGetResidency");
      if (ior->copyCh && ior->mergeCh && ior->createSub && ior->createSamp && ior->createDelta && ior->iterate) {
         CFDictionaryRef eCh = ior->copyCh(CFSTR("Energy Model"), NULL, 0, 0, 0);
         CFDictionaryRef cCh = ior->copyCh(CFSTR("CPU Stats"), CFSTR("CPU Core Performance States"), 0, 0, 0);
         if (eCh) {
            CFMutableDictionaryRef all = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, eCh);
            if (cCh) ior->mergeCh(all, cCh, NULL);
            ior->sub = ior->createSub(NULL, all, &ior->sub_ch, 0, NULL);
            if (ior->sub && ior->sub_ch) {
               ior->prev_sample = ior->createSamp(ior->sub, ior->sub_ch, NULL);
               ior->prev_sample_ns = hud_now_ns();
            }
            CFRelease(all);
            CFRelease(eCh);
         }
         if (cCh) CFRelease(cCh);
      }
   }
}

static void hud_sensors_destroy(struct nvk_thunk_hud *hud) {
   if (hud->hid_client) {
      CFRelease(hud->hid_client);
      hud->hid_client = NULL;
   }
   struct hud_ior_ctx *ior = &hud->ior;
   if (ior->prev_sample) { CFRelease(ior->prev_sample); ior->prev_sample = NULL; }
   if (ior->sub_ch)      { CFRelease(ior->sub_ch); ior->sub_ch = NULL; }
   if (ior->lib)         { dlclose(ior->lib); ior->lib = NULL; }
}

static void hud_sample_host_sensors(struct nvk_thunk_hud *hud) {
   @autoreleasepool {
      /* 1. CPU utilization (%) */
      natural_t ncpu = 0;
      processor_info_array_t cpu_info = NULL;
      mach_msg_type_number_t info_cnt = 0;
      if (host_processor_info(mach_host_self(), PROCESSOR_CPU_LOAD_INFO, &ncpu, &cpu_info, &info_cnt) == KERN_SUCCESS) {
         uint64_t ticks[4] = {0, 0, 0, 0};
         for (natural_t i = 0; i < ncpu; i++) {
            ticks[0] += (uint64_t)cpu_info[i * CPU_STATE_MAX + CPU_STATE_USER];
            ticks[1] += (uint64_t)cpu_info[i * CPU_STATE_MAX + CPU_STATE_SYSTEM];
            ticks[2] += (uint64_t)cpu_info[i * CPU_STATE_MAX + CPU_STATE_IDLE];
            ticks[3] += (uint64_t)cpu_info[i * CPU_STATE_MAX + CPU_STATE_NICE];
         }
         vm_deallocate(mach_task_self(), (vm_address_t)cpu_info, info_cnt * sizeof(integer_t));
         if (hud->have_prev_cpu) {
            uint64_t d_act = (ticks[0] - hud->prev_cpu_ticks[0]) +
                             (ticks[1] - hud->prev_cpu_ticks[1]) +
                             (ticks[3] - hud->prev_cpu_ticks[3]);
            uint64_t d_idl = ticks[2] - hud->prev_cpu_ticks[2];
            uint64_t d_tot = d_act + d_idl;
            if (d_tot > 0) {
               uint32_t pct = (uint32_t)((d_act * 100ULL + d_tot / 2ULL) / d_tot);
               if (pct > 100U) pct = 100U;
               hud->cpu_util_pct = pct;
            }
         }
         memcpy(hud->prev_cpu_ticks, ticks, sizeof(ticks));
         hud->have_prev_cpu = true;
      }

      /* 2. Game process + wineserver RAM (phys_footprint in MiB) */
      uint64_t game_bytes = 0;
      task_vm_info_data_t tvmi;
      mach_msg_type_number_t tcnt = TASK_VM_INFO_COUNT;
      if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&tvmi, &tcnt) == KERN_SUCCESS)
         game_bytes += tvmi.phys_footprint;
      pid_t my_pid = getpid();
      int pids[1024];
      int nbytes = proc_listpids(PROC_UID_ONLY, getuid(), pids, sizeof(pids));
      if (nbytes > 0) {
         int npids = nbytes / (int)sizeof(int);
         for (int i = 0; i < npids; i++) {
            pid_t p = pids[i];
            if (p <= 0 || p == my_pid) continue;
            char pname[64];
            if (proc_name(p, pname, sizeof(pname)) > 0 && strcmp(pname, "wineserver") == 0) {
               struct rusage_info_v4 ri;
               if (proc_pid_rusage(p, RUSAGE_INFO_V4, (rusage_info_t *)&ri) == 0)
                  game_bytes += ri.ri_phys_footprint;
            }
         }
      }
      hud->ram_used_mb = (uint32_t)(game_bytes >> 20);

      /* 3. CPU die temp via unprivileged IOHID */
      if (hud->hid_client) {
         CFArrayRef svcs = IOHIDEventSystemClientCopyServices(hud->hid_client);
         if (svcs) {
            double sum = 0.0; int cnt = 0;
            CFIndex n = CFArrayGetCount(svcs);
            for (CFIndex i = 0; i < n; i++) {
               IOHIDServiceClientRef s = (IOHIDServiceClientRef)CFArrayGetValueAtIndex(svcs, i);
               CFStringRef nm = IOHIDServiceClientCopyProperty(s, CFSTR("Product"));
               if (nm) {
                  NSString *ns = (__bridge NSString *)nm;
                  if ([ns hasPrefix:@"PMU tdie"] || [ns hasPrefix:@"pACC"] || [ns hasPrefix:@"eACC"]) {
                     IOHIDEventRef ev = IOHIDServiceClientCopyEvent(s, 15 /* temperature */, 0, 0);
                     if (ev) {
                        double v = IOHIDEventGetFloatValue(ev, 15 << 16);
                        if (v > 10.0 && v < 120.0) { sum += v; cnt++; }
                        CFRelease(ev);
                     }
                  }
                  CFRelease(nm);
               }
            }
            CFRelease(svcs);
            if (cnt > 0) hud->cpu_temp_c = (float)(sum / (double)cnt);
         }
      }

      /* 4. CPU power (W) + P-core effective clock (MHz) via IOReport */
      struct hud_ior_ctx *ior = &hud->ior;
      if (ior->sub && ior->sub_ch && ior->prev_sample) {
         uint64_t now_ns = hud_now_ns();
         CFDictionaryRef cur = ior->createSamp(ior->sub, ior->sub_ch, NULL);
         if (cur) {
            double dt_s = (double)(now_ns - ior->prev_sample_ns) * 1e-9;
            if (dt_s > 0.05) {
               CFDictionaryRef delta = ior->createDelta(ior->prev_sample, cur, NULL);
               if (delta) {
                  __block double cpu_j = -1.0;
                  __block double freq_num = 0.0;
                  __block double freq_den = 0.0;
                  ior->iterate(delta, ^int(CFDictionaryRef ch) {
                     CFStringRef g = ior->getGrp(ch);
                     CFStringRef n = ior->getName(ch);
                     if (!g || !n) return 0;
                     NSString *grp = (__bridge NSString *)g;
                     NSString *nm = (__bridge NSString *)n;
                     if ([grp isEqualToString:@"Energy Model"] && [nm isEqualToString:@"CPU Energy"]) {
                        int64_t val = ior->getInt(ch, 0);
                        CFStringRef u = ior->getUnit(ch);
                        NSString *us = u ? (__bridge NSString *)u : @"mJ";
                        if ([us isEqualToString:@"nJ"])      cpu_j = (double)val * 1e-9;
                        else if ([us isEqualToString:@"uJ"]) cpu_j = (double)val * 1e-6;
                        else                                 cpu_j = (double)val * 1e-3;
                     } else if ([grp isEqualToString:@"CPU Stats"] && [nm hasPrefix:@"PCPU"] && ior->pcore_nstates > 0) {
                        int32_t sc = ior->getSCnt(ch);
                        uint32_t active_idx = 0;
                        for (int32_t j = 0; j < sc; j++) {
                           CFStringRef sn = ior->getSName(ch, j);
                           if (!sn) continue;
                           NSString *sns = (__bridge NSString *)sn;
                           if ([sns isEqualToString:@"IDLE"] || [sns isEqualToString:@"DOWN"] || [sns isEqualToString:@"OFF"])
                              continue;
                           int64_t res = ior->getSRes(ch, j);
                           if (res > 0 && active_idx < ior->pcore_nstates) {
                              freq_num += (double)res * (double)ior->pcore_mhz[active_idx];
                              freq_den += (double)res;
                           }
                           active_idx++;
                        }
                     }
                     return 0;
                  });
                  if (cpu_j >= 0.0) hud->cpu_power_w = (float)(cpu_j / dt_s);
                  if (freq_den > 0.0) hud->cpu_clock_mhz = (uint32_t)(freq_num / freq_den + 0.5);
                  CFRelease(delta);
               }
            }
            CFRelease(ior->prev_sample);
            ior->prev_sample = cur;
            ior->prev_sample_ns = now_ns;
         }
      }
   }
}

static bool hud_read_gpu_shm(struct nvk_thunk_hud *hud, struct nv_hud_gpu_stats *out) {
   volatile struct nv_hud_gpu_stats *shm = hud->gpu_shm;
   if (!shm) return false;
   if (__atomic_load_n(&shm->magic, __ATOMIC_ACQUIRE) != NV_HUD_MAGIC) return false;
   for (int tries = 0; tries < 4; tries++) {
      uint32_t s1 = __atomic_load_n(&shm->seq, __ATOMIC_ACQUIRE);
      if (s1 & 1U) continue;
      memcpy(out, (const void *)shm, sizeof(*out));
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      uint32_t s2 = __atomic_load_n(&shm->seq, __ATOMIC_ACQUIRE);
      if (s1 == s2) return true;
   }
   return false;
}

/* ============================================================================
 * CoreGraphics + CoreText RTSS-Style Rasterizer
 * ============================================================================ */
static void hud_draw_text(CGContextRef cg, CTFontRef font, const char *str,
                          CGFloat x, CGFloat y, bool right_align,
                          CGFloat r, CGFloat g, CGFloat b, CGFloat a) {
   if (!str || !str[0]) return;
   NSString *ns = [NSString stringWithUTF8String:str];
   if (!ns) return;
   CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
   CGFloat comps[4] = { r, g, b, a };
   CGColorRef col = CGColorCreate(cs, comps);
   NSDictionary *attrs = @{
      (__bridge id)kCTFontAttributeName: (__bridge id)font,
      (__bridge id)kCTForegroundColorAttributeName: (__bridge id)col,
   };
   NSAttributedString *as = [[NSAttributedString alloc] initWithString:ns attributes:attrs];
   CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
   CGFloat draw_x = x;
   if (right_align) {
      double w = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
      draw_x = x - (CGFloat)w;
   }
   CGContextSetTextPosition(cg, draw_x, y);
   CTLineDraw(line, cg);
   CFRelease(line);
   [as release];
   CGColorRelease(col);
   CGColorSpaceRelease(cs);
}

static CGFloat hud_measure_text(CTFontRef font, const char *str) {
   if (!str || !str[0]) return 0.0;
   NSString *ns = [NSString stringWithUTF8String:str];
   if (!ns) return 0.0;
   NSDictionary *attrs = @{ (__bridge id)kCTFontAttributeName: (__bridge id)font };
   NSAttributedString *as = [[NSAttributedString alloc] initWithString:ns attributes:attrs];
   CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
   double w = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
   CFRelease(line);
   [as release];
   return (CGFloat)w;
}

static int cmp_u32(const void *a, const void *b) {
   uint32_t ua = *(const uint32_t *)a, ub = *(const uint32_t *)b;
   return (ua > ub) - (ua < ub);
}

static void hud_render_bitmap(struct nvk_thunk_hud *hud) {
   @autoreleasepool {
      /* 1. Compute FPS / AVG / 1% low / frametime from lock-free ring */
      uint32_t head = __atomic_load_n(&hud->ft_head, __ATOMIC_ACQUIRE);
      uint32_t avail = (head < HUD_FT_RING_N) ? head : HUD_FT_RING_N;
      uint32_t sorted[HUD_FT_RING_N];
      uint64_t sum_all = 0;
      uint64_t sum_recent = 0;
      uint32_t cnt_recent = 0;
      uint32_t last_ft_us = 0;

      for (uint32_t i = 0; i < avail; i++) {
         uint32_t idx = (head - 1U - i) & HUD_FT_RING_M;
         uint32_t dt = hud->ft_ring_us[idx];
         if (dt < 100U) dt = 100U;
         if (dt > 500000U) dt = 500000U;
         if (i == 0) last_ft_us = dt;
         sorted[i] = dt;
         sum_all += dt;
         if (sum_recent < 500000ULL) { /* ~0.5s instant window */
            sum_recent += dt;
            cnt_recent++;
         }
      }

      double cur_fps = (cnt_recent > 0 && sum_recent > 0) ? ((double)cnt_recent * 1e6 / (double)sum_recent) : 0.0;
      double avg_fps = (avail > 0 && sum_all > 0) ? ((double)avail * 1e6 / (double)sum_all) : 0.0;
      double low1_fps = 0.0;
      if (avail >= 10U) {
         qsort(sorted, avail, sizeof(uint32_t), cmp_u32);
         /* Average of worst 1% frames (standard RTSS/MangoHud 1% low) */
         uint32_t n1 = avail / 100U;
         if (n1 < 1U) n1 = 1U;
         uint64_t sum1 = 0;
         for (uint32_t i = 0; i < n1; i++) sum1 += sorted[avail - 1U - i];
         double avg1_us = (double)sum1 / (double)n1;
         if (avg1_us > 0.0) low1_fps = 1e6 / avg1_us;
      } else {
         low1_fps = cur_fps;
      }

      float ft_ms = (cnt_recent > 0) ? (float)((double)sum_recent / (double)cnt_recent * 0.001) : ((float)last_ft_us * 0.001f);
      if (avail > 0) {
         hud->graph_ms[hud->graph_head] = ft_ms;
         hud->graph_head = (hud->graph_head + 1U) % HUD_GRAPH_N;
         if (hud->graph_cnt < HUD_GRAPH_N) hud->graph_cnt++;
      }

      /* 1b. Compute pre-upscale / pre-framegen native rendered FPS & frametime */
      uint32_t b_head = __atomic_load_n(&hud->base_ft_head, __ATOMIC_ACQUIRE);
      uint32_t b_avail = (b_head < HUD_FT_RING_N) ? b_head : HUD_FT_RING_N;
      uint64_t b_sum_recent = 0;
      uint32_t b_cnt_recent = 0;
      uint32_t b_last_us = 0;
      for (uint32_t i = 0; i < b_avail; i++) {
         uint32_t idx = (b_head - 1U - i) & HUD_FT_RING_M;
         uint32_t dt = hud->base_ft_ring_us[idx];
         if (dt < 100U) dt = 100U;
         if (dt > 500000U) dt = 500000U;
         if (i == 0) b_last_us = dt;
         if (b_sum_recent < 500000ULL) {
            b_sum_recent += dt;
            b_cnt_recent++;
         } else {
            break;
         }
      }
      double base_fps = (b_cnt_recent > 0 && b_sum_recent > 0)
         ? ((double)b_cnt_recent * 1e6 / (double)b_sum_recent) : cur_fps;
      float base_ft_ms = (b_cnt_recent > 0)
         ? (float)((double)b_sum_recent / (double)b_cnt_recent * 0.001)
         : ((b_avail > 0) ? ((float)b_last_us * 0.001f) : ft_ms);

      /* 2. Read GPU SHM */
      struct nv_hud_gpu_stats gs;
      memset(&gs, 0, sizeof(gs));
      bool has_gpu = hud_read_gpu_shm(hud, &gs);

      /* 3. Clear & draw backdrop */
      CGContextRef cg = hud->cg_ctx;
      CGContextSaveGState(cg);
      CGContextClearRect(cg, CGRectMake(0, 0, HUD_LOGICAL_W, HUD_LOGICAL_H));

      if (hud->bg_alpha > 0.001f) {
         CGFloat pad = 2.0;
         CGRect r = CGRectMake(pad, pad, HUD_LOGICAL_W - pad * 2.0, HUD_LOGICAL_H - pad * 2.0);
         CGPathRef path = CGPathCreateWithRoundedRect(r, 8.0, 8.0, NULL);
         CGContextSetRGBFillColor(cg, 0.03, 0.04, 0.05, hud->bg_alpha);
         CGContextAddPath(cg, path);
         CGContextFillPath(cg);
         CGPathRelease(path);
      }

      /* Crisp black text shadow for universal readability */
      CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
      CGFloat sh_col[4] = { 0.0, 0.0, 0.0, 0.92 };
      CGColorRef shadow = CGColorCreate(cs, sh_col);
      CGContextSetShadowWithColor(cg, CGSizeMake(1.0, -1.0), 2.0, shadow);
      CGColorRelease(shadow);
      CGColorSpaceRelease(cs);

      /* Color constants matching RTSS reference */
      const CGFloat gr_r = 0.72, gr_g = 0.75, gr_b = 0.78; /* muted header grey */
      const CGFloat gn_r = 0.36, gn_g = 0.90, gn_b = 0.22; /* vibrant NVIDIA green */
      const CGFloat yl_r = 0.95, yl_g = 0.92, yl_b = 0.23; /* bright yellow values */
      const CGFloat or_r = 0.94, or_g = 0.36, or_b = 0.16; /* CPU orange-red */

      const CGFloat lx = 10.0;
      const CGFloat rx = HUD_LOGICAL_W - 10.0;
      const CGFloat val_rx = rx - 28.0;   /* fixed vertical right-edge for all values */
      const CGFloat unit_lx = val_rx + 3.0; /* fixed vertical left-edge for all units */
      char vbuf[64];

      /* CoreGraphics origin is bottom-left; walk top-down from y = HUD_LOGICAL_H */
      CGFloat y = HUD_LOGICAL_H - 18.0;

      /* ---- GPU SECTION ---- */
      char ghdr[48], gmod[32], gsuf[16];
      hud_parse_gpu_name(has_gpu ? gs.gpu_name : "NVIDIA GeForce RTX", ghdr, sizeof(ghdr), gmod, sizeof(gmod), gsuf, sizeof(gsuf));
      hud_draw_text(cg, hud->font_hdr, ghdr, lx, y, false, gr_r, gr_g, gr_b, 0.95);
      y -= 26.0;

      /* Model (big green) + optional suffix + GPU % (big yellow) */
      hud_draw_text(cg, hud->font_big, gmod, lx, y, false, gn_r, gn_g, gn_b, 1.0);
      if (gsuf[0]) {
         CGFloat mw = hud_measure_text(hud->font_big, gmod);
         hud_draw_text(cg, hud->font_sup, gsuf, lx + mw + 2.0, y + 10.0, false, gn_r, gn_g, gn_b, 1.0);
      }
      if (has_gpu) snprintf(vbuf, sizeof(vbuf), "%u", gs.gpu_util_pct);
      else         strlcpy(vbuf, "--", sizeof(vbuf));
      hud_draw_text(cg, hud->font_big, vbuf, val_rx, y, true, yl_r, yl_g, yl_b, 1.0);
      hud_draw_text(cg, hud->font_unit, "%", unit_lx, y + 10.0, false, yl_r, yl_g, yl_b, 1.0);
      y -= 22.0;

      /* GPU detail rows */
      const char *g_lbls[5] = { "temp", "power", "clock", "VRAM", "GART" };
      const char *g_units[5] = { "\xC2\xB0""C", "W", "MHz", "MB", "MB" };
      char g_vals[5][24];
      if (has_gpu) {
         snprintf(g_vals[0], sizeof(g_vals[0]), "%u", gs.temp_c);
         snprintf(g_vals[1], sizeof(g_vals[1]), "%.1f", (double)gs.power_mw / 1000.0);
         snprintf(g_vals[2], sizeof(g_vals[2]), "%u", gs.gpc_mhz);
         snprintf(g_vals[3], sizeof(g_vals[3]), "%u", gs.vram_used_mb);
         snprintf(g_vals[4], sizeof(g_vals[4]), "%u", gs.gart_used_mb);
      } else {
         for (int i = 0; i < 5; i++) strlcpy(g_vals[i], "--", sizeof(g_vals[i]));
      }
      for (int i = 0; i < 5; i++) {
         hud_draw_text(cg, hud->font_row, g_lbls[i], lx, y, false, gn_r, gn_g, gn_b, 1.0);
         hud_draw_text(cg, hud->font_val, g_vals[i], val_rx, y, true, yl_r, yl_g, yl_b, 1.0);
         hud_draw_text(cg, hud->font_unit, g_units[i], unit_lx, y + 5.0, false, yl_r, yl_g, yl_b, 1.0);
         y -= 21.0;
      }

      y -= 10.0;

      /* ---- CPU SECTION ---- */
      hud_draw_text(cg, hud->font_hdr, hud->cpu_hdr, lx, y, false, gr_r, gr_g, gr_b, 0.95);
      y -= 26.0;

      hud_draw_text(cg, hud->font_big, hud->cpu_model, lx, y, false, or_r, or_g, or_b, 1.0);
      if (hud->cpu_suffix[0]) {
         CGFloat mw = hud_measure_text(hud->font_big, hud->cpu_model);
         hud_draw_text(cg, hud->font_sup, hud->cpu_suffix, lx + mw + 2.0, y + 10.0, false, or_r, or_g, or_b, 1.0);
      }
      snprintf(vbuf, sizeof(vbuf), "%u", hud->cpu_util_pct);
      hud_draw_text(cg, hud->font_big, vbuf, val_rx, y, true, yl_r, yl_g, yl_b, 1.0);
      hud_draw_text(cg, hud->font_unit, "%", unit_lx, y + 10.0, false, yl_r, yl_g, yl_b, 1.0);
      y -= 22.0;

      const char *c_lbls[4] = { "temp", "power", "clock", "RAM" };
      const char *c_units[4] = { "\xC2\xB0""C", "W", "MHz", "MB" };
      char c_vals[4][24];
      if (hud->cpu_temp_c > 1.0f) snprintf(c_vals[0], sizeof(c_vals[0]), "%.0f", (double)hud->cpu_temp_c);
      else                        strlcpy(c_vals[0], "--", sizeof(c_vals[0]));
      if (hud->cpu_power_w > 0.05f) snprintf(c_vals[1], sizeof(c_vals[1]), "%.1f", (double)hud->cpu_power_w);
      else                          strlcpy(c_vals[1], "--", sizeof(c_vals[1]));
      if (hud->cpu_clock_mhz > 0) snprintf(c_vals[2], sizeof(c_vals[2]), "%u", hud->cpu_clock_mhz);
      else                        strlcpy(c_vals[2], "--", sizeof(c_vals[2]));
      snprintf(c_vals[3], sizeof(c_vals[3]), "%u", hud->ram_used_mb);

      for (int i = 0; i < 4; i++) {
         hud_draw_text(cg, hud->font_row, c_lbls[i], lx, y, false, or_r, or_g, or_b, 1.0);
         hud_draw_text(cg, hud->font_val, c_vals[i], val_rx, y, true, yl_r, yl_g, yl_b, 1.0);
         hud_draw_text(cg, hud->font_unit, c_units[i], unit_lx, y + 5.0, false, yl_r, yl_g, yl_b, 1.0);
         y -= 21.0;
      }

      y -= 10.0;

      /* ---- API / RESOLUTION / FPS / FRAMETIME SECTION ---- */
      char hdr_line[96];
      uint32_t rw = 0, rh = 0, ow = 0, oh = 0;
      bool fg_on = false;
      os_unfair_lock_lock(&hud->meta_lock);
      const char *api_s = hud->api_name[0] ? hud->api_name : "D3D12";
      if (hud->tags[0])
         snprintf(hdr_line, sizeof(hdr_line), "%s \xC2\xB7 %s", api_s, hud->tags);
      else
         strlcpy(hdr_line, api_s, sizeof(hdr_line));
      rw = hud->render_w;
      rh = hud->render_h;
      ow = hud->output_w;
      oh = hud->output_h;
      fg_on = hud->fg_active;
      os_unfair_lock_unlock(&hud->meta_lock);

      /* Keep base_fps locked 1:1 with cur_fps when no frame generation is active */
      bool show_fg_split = fg_on || (cur_fps > 1.0 && fabs(cur_fps - base_fps) >= 2.0);
      if (!show_fg_split || b_avail == 0) {
         base_fps = cur_fps;
         base_ft_ms = ft_ms;
      }

      hud_draw_text(cg, hud->font_hdr, hdr_line, lx, y, false, gr_r, gr_g, gr_b, 0.95);
      y -= 18.0;

      /* Native rendered resolution -> output resolution (or 1:1 native) */
      hud_draw_text(cg, hud->font_small, "RENDER", lx, y, false, gn_r, gn_g, gn_b, 1.0);
      if (rw > 0 && rh > 0 && ow > 0 && oh > 0) {
         if (rw != ow || rh != oh)
            snprintf(vbuf, sizeof(vbuf), "%u\xC3\x97%u \xE2\x86\x92 %u\xC3\x97%u", rw, rh, ow, oh);
         else
            snprintf(vbuf, sizeof(vbuf), "%u\xC3\x97%u (1:1)", rw, rh);
      } else {
         strlcpy(vbuf, "--", sizeof(vbuf));
      }
      CTFontRef res_font = (hud_measure_text(hud->font_small, vbuf) > (rx - lx - 58.0))
         ? hud->font_hdr : hud->font_small;
      hud_draw_text(cg, res_font, vbuf, rx, y, true, yl_r, yl_g, yl_b, 1.0);
      y -= 25.0;

      /* Final presented FPS (crisp white) */
      hud_draw_text(cg, hud->font_big, "FPS", lx, y, false, gn_r, gn_g, gn_b, 1.0);
      snprintf(vbuf, sizeof(vbuf), "%.0f", cur_fps);
      hud_draw_text(cg, hud->font_big, vbuf, val_rx, y, true, 1.0, 1.0, 1.0, 1.0);
      hud_draw_text(cg, hud->font_unit, "FPS", unit_lx, y + 10.0, false, gn_r, gn_g, gn_b, 1.0);
      y -= 23.0;

      /* Pre-upscale / pre-framegen native rendered FPS (bright yellow) */
      hud_draw_text(cg, hud->font_row, "NATIVE", lx, y, false, gn_r, gn_g, gn_b, 1.0);
      snprintf(vbuf, sizeof(vbuf), "%.0f", base_fps);
      hud_draw_text(cg, hud->font_val, vbuf, val_rx, y, true, yl_r, yl_g, yl_b, 1.0);
      hud_draw_text(cg, hud->font_unit, "FPS", unit_lx, y + 5.0, false, gn_r, gn_g, gn_b, 1.0);
      y -= 25.0;

      /* AVG (silver-grey) */
      hud_draw_text(cg, hud->font_big, "AVG", lx, y, false, gn_r, gn_g, gn_b, 1.0);
      snprintf(vbuf, sizeof(vbuf), "%.0f", avg_fps);
      hud_draw_text(cg, hud->font_big, vbuf, val_rx, y, true, 0.78, 0.81, 0.84, 1.0);
      hud_draw_text(cg, hud->font_unit, "FPS", unit_lx, y + 10.0, false, gn_r, gn_g, gn_b, 1.0);
      y -= 26.0;

      /* 1% low (silver-grey) */
      hud_draw_text(cg, hud->font_big, "1%", lx, y, false, gn_r, gn_g, gn_b, 1.0);
      snprintf(vbuf, sizeof(vbuf), "%.0f", low1_fps);
      hud_draw_text(cg, hud->font_big, vbuf, val_rx, y, true, 0.78, 0.81, 0.84, 1.0);
      hud_draw_text(cg, hud->font_unit, "FPS", unit_lx, y + 10.0, false, gn_r, gn_g, gn_b, 1.0);
      y -= 18.0;

      /* Frametime label + ms (shows native frametime in parens when FG is active) */
      hud_draw_text(cg, hud->font_small, "Frametime", lx, y, false, gn_r, gn_g, gn_b, 1.0);
      if (show_fg_split)
         snprintf(vbuf, sizeof(vbuf), "%.1f ms (%.1f ms)", (double)ft_ms, (double)base_ft_ms);
      else
         snprintf(vbuf, sizeof(vbuf), "%.1f ms", (double)ft_ms);
      hud_draw_text(cg, hud->font_small, vbuf, rx, y, true, gn_r, gn_g, gn_b, 1.0);

      /* Live frametime sparkline graph at the bottom */
      CGFloat gx = lx;
      CGFloat gy = 10.0;
      CGFloat gw = rx - lx;
      CGFloat gh = y - 16.0;
      if (gh > 12.0 && hud->graph_cnt >= 2U) {
         CGContextSetShadowWithColor(cg, CGSizeZero, 0.0, NULL);
         /* Subtle baseline grid */
         CGContextSetRGBStrokeColor(cg, 0.36, 0.90, 0.22, 0.22);
         CGContextSetLineWidth(cg, 0.75);
         CGContextMoveToPoint(cg, gx, gy);
         CGContextAddLineToPoint(cg, gx + gw, gy);
         CGContextMoveToPoint(cg, gx, gy + gh * 0.5);
         CGContextAddLineToPoint(cg, gx + gw, gy + gh * 0.5);
         CGContextStrokePath(cg);

         float max_ms = 33.3f;
         for (uint32_t i = 0; i < hud->graph_cnt; i++) {
            float v = hud->graph_ms[i];
            if (v > max_ms) max_ms = v;
         }
         if (max_ms > 100.0f) max_ms = 100.0f;

         uint32_t start = (hud->graph_head + HUD_GRAPH_N - hud->graph_cnt) % HUD_GRAPH_N;
         CGMutablePathRef linePath = CGPathCreateMutable();
         CGMutablePathRef fillPath = CGPathCreateMutable();
         for (uint32_t i = 0; i < hud->graph_cnt; i++) {
            float v = hud->graph_ms[(start + i) % HUD_GRAPH_N];
            float norm = v / max_ms;
            if (norm > 1.0f) norm = 1.0f;
            CGFloat px = gx + gw * ((CGFloat)i / (CGFloat)(HUD_GRAPH_N - 1U));
            CGFloat py = gy + 2.0 + (gh - 4.0) * (CGFloat)norm;
            if (i == 0) {
               CGPathMoveToPoint(linePath, NULL, px, py);
               CGPathMoveToPoint(fillPath, NULL, px, gy);
               CGPathAddLineToPoint(fillPath, NULL, px, py);
            } else {
               CGPathAddLineToPoint(linePath, NULL, px, py);
               CGPathAddLineToPoint(fillPath, NULL, px, py);
            }
            if (i == hud->graph_cnt - 1U) {
               CGPathAddLineToPoint(fillPath, NULL, px, gy);
               CGPathCloseSubpath(fillPath);
            }
         }
         CGContextSetRGBFillColor(cg, gn_r, gn_g, gn_b, 0.14);
         CGContextAddPath(cg, fillPath);
         CGContextFillPath(cg);

         CGContextSetRGBStrokeColor(cg, gn_r, gn_g, gn_b, 0.95);
         CGContextSetLineWidth(cg, 1.5);
         CGContextSetLineJoin(cg, kCGLineJoinRound);
         CGContextAddPath(cg, linePath);
         CGContextStrokePath(cg);

         CGPathRelease(linePath);
         CGPathRelease(fillPath);
      }

      CGContextRestoreGState(cg);

      /* Upload into inactive MTLTexture and atomically flip active_tex */
      uint32_t back = __atomic_load_n(&hud->active_tex, __ATOMIC_RELAXED) ^ 1U;
      if (hud->tex[back]) {
         MTLRegion reg = MTLRegionMake2D(0, 0, HUD_TEX_W, HUD_TEX_H);
         [hud->tex[back] replaceRegion:reg mipmapLevel:0 withBytes:hud->pixels bytesPerRow:HUD_TEX_W * 4U];
         __atomic_store_n(&hud->active_tex, back, __ATOMIC_RELEASE);
         __atomic_store_n(&hud->tex_ready, 1U, __ATOMIC_RELEASE);
      }
   }
}

static void *hud_worker_main(void *arg) {
   struct nvk_thunk_hud *hud = (struct nvk_thunk_hud *)arg;
   pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
   hud_sensors_init(hud);

   uint32_t tick = 0;
   while (!__atomic_load_n(&hud->stop, __ATOMIC_ACQUIRE)) {
      if (__atomic_load_n(&hud->enabled, __ATOMIC_ACQUIRE)) {
         if ((tick & 1U) == 0U) {
            hud_sample_host_sensors(hud);
         }
         hud_render_bitmap(hud);
         tick++;
      }

      /* Sleep 250 ms (interruptible on destroy / mode toggle) */
      struct timespec ts;
      clock_gettime(CLOCK_REALTIME, &ts);
      ts.tv_nsec += 250000000L;
      if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
      pthread_mutex_lock(&hud->mtx);
      if (!__atomic_load_n(&hud->stop, __ATOMIC_ACQUIRE))
         pthread_cond_timedwait(&hud->cv, &hud->mtx, &ts);
      pthread_mutex_unlock(&hud->mtx);
   }

   hud_sensors_destroy(hud);
   return NULL;
}

/* ============================================================================
 * Public API
 * ============================================================================ */
static uint32_t hud_parse_corner(const char *s) {
   if (!s || !s[0]) return HUD_CORNER_TL;
   if (strcasecmp(s, "tr") == 0 || strcasecmp(s, "top-right") == 0)         return HUD_CORNER_TR;
   if (strcasecmp(s, "bl") == 0 || strcasecmp(s, "bottom-left") == 0)       return HUD_CORNER_BL;
   if (strcasecmp(s, "br") == 0 || strcasecmp(s, "bottom-right") == 0)      return HUD_CORNER_BR;
   return HUD_CORNER_TL;
}

struct nvk_thunk_hud *nvk_thunk_hud_create_with_mode(void *mtl_device, const char *mode_str) {
   if (!mode_str || !mode_str[0] || strcmp(mode_str, "0") == 0 ||
       strcasecmp(mode_str, "off") == 0 || strcasecmp(mode_str, "false") == 0)
      return NULL;

   id<MTLDevice> dev = (id<MTLDevice>)mtl_device;
   if (!dev) return NULL;

   @autoreleasepool {
      struct nvk_thunk_hud *hud = (struct nvk_thunk_hud *)calloc(1, sizeof(*hud));
      if (!hud) return NULL;

      __atomic_store_n(&hud->enabled, 1U, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->corner, hud_parse_corner(mode_str), __ATOMIC_RELAXED);
      hud->meta_lock = OS_UNFAIR_LOCK_INIT;

      const char *sc_env = getenv("NV_HUD_SCALE");
      hud->user_scale = (sc_env && sc_env[0]) ? (float)atof(sc_env) : 1.0f;
      if (hud->user_scale < 0.5f) hud->user_scale = 0.5f;
      if (hud->user_scale > 2.5f) hud->user_scale = 2.5f;

      const char *bg_env = getenv("NV_HUD_BG");
      hud->bg_alpha = (bg_env && bg_env[0]) ? (float)atof(bg_env) : 0.36f;
      if (hud->bg_alpha < 0.0f) hud->bg_alpha = 0.0f;
      if (hud->bg_alpha > 0.9f) hud->bg_alpha = 0.9f;

      strlcpy(hud->api_name, "D3D12", sizeof(hud->api_name));
      hud->device = [dev retain];

      NSError *err = nil;
      NSString *src = [NSString stringWithUTF8String:k_hud_msl];
      hud->lib = [dev newLibraryWithSource:src options:nil error:&err];
      if (!hud->lib) {
         if (err) NSLog(@"[nv-hud] MSL compile failed: %@", err);
         nvk_thunk_hud_destroy(hud);
         return NULL;
      }
      hud->vs = [hud->lib newFunctionWithName:@"hud_vs"];
      hud->fs = [hud->lib newFunctionWithName:@"hud_fs"];

      MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
      sd.minFilter = MTLSamplerMinMagFilterLinear;
      sd.magFilter = MTLSamplerMinMagFilterLinear;
      sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
      sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
      hud->sampler = [dev newSamplerStateWithDescriptor:sd];
      [sd release];

      MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:HUD_TEX_W
                                                                                   height:HUD_TEX_H
                                                                                mipmapped:NO];
      td.usage = MTLTextureUsageShaderRead;
      td.storageMode = MTLStorageModeShared;
      hud->tex[0] = [dev newTextureWithDescriptor:td];
      hud->tex[1] = [dev newTextureWithDescriptor:td];

      hud->pixels = (uint8_t *)calloc(1, (size_t)HUD_TEX_W * (size_t)HUD_TEX_H * 4U);
      CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
      hud->cg_ctx = CGBitmapContextCreate(hud->pixels, HUD_TEX_W, HUD_TEX_H, 8, HUD_TEX_W * 4U, cs,
                                          (CGBitmapInfo)(kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst));
      CGColorSpaceRelease(cs);
      if (!hud->cg_ctx) {
         nvk_thunk_hud_destroy(hud);
         return NULL;
      }
      CGContextScaleCTM(hud->cg_ctx, HUD_SCALE_BACK, HUD_SCALE_BACK);
      CGContextSetAllowsAntialiasing(hud->cg_ctx, true);
      CGContextSetShouldAntialias(hud->cg_ctx, true);
      CGContextSetAllowsFontSmoothing(hud->cg_ctx, true);
      CGContextSetShouldSmoothFonts(hud->cg_ctx, true);

      /* Bold condensed/tabular sans fonts matching RTSS aesthetic */
      hud->font_hdr   = CTFontCreateWithName(CFSTR("HelveticaNeue-Medium"), 11.5, NULL);
      hud->font_big   = CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"), 24.0, NULL);
      hud->font_sup   = CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"), 12.0, NULL);
      hud->font_row   = CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"), 17.5, NULL);
      hud->font_val   = CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"), 18.0, NULL);
      hud->font_unit  = CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"), 11.5, NULL);
      hud->font_small = CTFontCreateWithName(CFSTR("HelveticaNeue-Bold"), 12.5, NULL);

      pthread_mutex_init(&hud->mtx, NULL);
      pthread_cond_init(&hud->cv, NULL);
      hud->ft_lock = OS_UNFAIR_LOCK_INIT;
      if (pthread_create(&hud->worker, NULL, hud_worker_main, hud) == 0) {
         hud->worker_started = true;
      }
      return hud;
   }
}

struct nvk_thunk_hud *nvk_thunk_hud_create(void *mtl_device) {
   return nvk_thunk_hud_create_with_mode(mtl_device, getenv("NV_HUD"));
}

void nvk_thunk_hud_set_mode(struct nvk_thunk_hud *hud, bool enabled, const char *corner_str) {
   if (!hud) return;
   if (corner_str && corner_str[0])
      __atomic_store_n(&hud->corner, hud_parse_corner(corner_str), __ATOMIC_RELEASE);
   uint32_t prev = __atomic_exchange_n(&hud->enabled, enabled ? 1U : 0U, __ATOMIC_ACQ_REL);
   if (enabled && !prev && hud->worker_started) {
      os_unfair_lock_lock(&hud->ft_lock);
      hud->last_frame_ns = 0;
      hud->last_base_frame_ns = 0;
      os_unfair_lock_unlock(&hud->ft_lock);
      pthread_mutex_lock(&hud->mtx);
      pthread_cond_broadcast(&hud->cv);
      pthread_mutex_unlock(&hud->mtx);
   }
}

void nvk_thunk_hud_set_tags(struct nvk_thunk_hud *hud, const char *tags) {
   if (!hud) return;
   os_unfair_lock_lock(&hud->meta_lock);
   strlcpy(hud->tags, tags ? tags : "", sizeof(hud->tags));
   os_unfair_lock_unlock(&hud->meta_lock);
}

void nvk_thunk_hud_set_render_info(struct nvk_thunk_hud *hud,
                                   uint32_t render_w, uint32_t render_h,
                                   uint32_t output_w, uint32_t output_h,
                                   bool fg_active) {
   if (!hud) return;
   os_unfair_lock_lock(&hud->meta_lock);
   hud->render_w = render_w;
   hud->render_h = render_h;
   hud->output_w = output_w;
   hud->output_h = output_h;
   hud->fg_active = fg_active;
   os_unfair_lock_unlock(&hud->meta_lock);
}

void nvk_thunk_hud_set_source(struct nvk_thunk_hud *hud,
                              volatile void *gpu_shm_ptr,
                              const char *api_name) {
   if (!hud) return;
   if (api_name && api_name[0]) {
      os_unfair_lock_lock(&hud->meta_lock);
      strlcpy(hud->api_name, api_name, sizeof(hud->api_name));
      os_unfair_lock_unlock(&hud->meta_lock);
   }
   if (gpu_shm_ptr && !hud->gpu_shm_ref_taken) {
      volatile struct nv_hud_gpu_stats *shm = (volatile struct nv_hud_gpu_stats *)gpu_shm_ptr;
      hud->gpu_shm = shm;
      __atomic_fetch_add(&shm->hud_active, 1U, __ATOMIC_ACQ_REL);
      hud->gpu_shm_ref_taken = true;
   }
}

void nvk_thunk_hud_destroy(struct nvk_thunk_hud *hud) {
   if (!hud) return;
   if (hud->worker_started) {
      __atomic_store_n(&hud->stop, 1U, __ATOMIC_RELEASE);
      pthread_mutex_lock(&hud->mtx);
      pthread_cond_broadcast(&hud->cv);
      pthread_mutex_unlock(&hud->mtx);
      pthread_join(hud->worker, NULL);
      hud->worker_started = false;
   }
   if (hud->gpu_shm_ref_taken && hud->gpu_shm) {
      __atomic_fetch_sub(&hud->gpu_shm->hud_active, 1U, __ATOMIC_ACQ_REL);
      hud->gpu_shm_ref_taken = false;
   }
   pthread_cond_destroy(&hud->cv);
   pthread_mutex_destroy(&hud->mtx);
   if (hud->font_hdr)   CFRelease(hud->font_hdr);
   if (hud->font_big)   CFRelease(hud->font_big);
   if (hud->font_sup)   CFRelease(hud->font_sup);
   if (hud->font_row)   CFRelease(hud->font_row);
   if (hud->font_val)   CFRelease(hud->font_val);
   if (hud->font_unit)  CFRelease(hud->font_unit);
   if (hud->font_small) CFRelease(hud->font_small);
   if (hud->cg_ctx)     CGContextRelease(hud->cg_ctx);
   free(hud->pixels);
   @autoreleasepool {
      for (uint32_t i = 0; i < hud->pso_cnt; i++) [hud->pso[i] release];
      [hud->tex[0] release];
      [hud->tex[1] release];
      [hud->sampler release];
      [hud->fs release];
      [hud->vs release];
      [hud->lib release];
      [hud->device release];
   }
   free(hud);
}

void nvk_thunk_hud_record_frame(struct nvk_thunk_hud *hud) {
   if (__builtin_expect(!hud || !__atomic_load_n(&hud->enabled, __ATOMIC_RELAXED), 1)) return;
   uint64_t now = hud_now_ns();
   os_unfair_lock_lock(&hud->ft_lock);
   if (hud->last_frame_ns != 0 && now > hud->last_frame_ns) {
      uint64_t dt_us = (now - hud->last_frame_ns) / 1000ULL;
      if (dt_us > 0 && dt_us < 2000000ULL) {
         uint32_t h = __atomic_load_n(&hud->ft_head, __ATOMIC_RELAXED);
         hud->ft_ring_us[h & HUD_FT_RING_M] = (uint32_t)dt_us;
         __atomic_store_n(&hud->ft_head, h + 1U, __ATOMIC_RELEASE);
      }
   }
   if (now > hud->last_frame_ns)
      hud->last_frame_ns = now;
   os_unfair_lock_unlock(&hud->ft_lock);
}

void nvk_thunk_hud_record_base_frame(struct nvk_thunk_hud *hud, uint32_t frame_delta) {
   if (__builtin_expect(!hud || frame_delta == 0U ||
                        !__atomic_load_n(&hud->enabled, __ATOMIC_RELAXED), 1))
      return;
   if (frame_delta > 8U) frame_delta = 8U;
   uint64_t now = hud_now_ns();
   os_unfair_lock_lock(&hud->ft_lock);
   if (hud->last_base_frame_ns != 0 && now > hud->last_base_frame_ns) {
      uint64_t dt_us = (now - hud->last_base_frame_ns) / 1000ULL;
      if (dt_us > 0 && dt_us < 2000000ULL) {
         uint32_t per_us = (uint32_t)(dt_us / (uint64_t)frame_delta);
         if (per_us < 100U) per_us = 100U;
         uint32_t h = __atomic_load_n(&hud->base_ft_head, __ATOMIC_RELAXED);
         for (uint32_t i = 0; i < frame_delta; i++) {
            hud->base_ft_ring_us[(h + i) & HUD_FT_RING_M] = per_us;
         }
         __atomic_store_n(&hud->base_ft_head, h + frame_delta, __ATOMIC_RELEASE);
      }
   }
   if (now > hud->last_base_frame_ns)
      hud->last_base_frame_ns = now;
   os_unfair_lock_unlock(&hud->ft_lock);
}

static bool hud_compute_rect(struct nvk_thunk_hud *hud, uint32_t dst_w, uint32_t dst_h,
                             float out_ndc[4], uint32_t out_px[4]) {
   if (dst_w < 64U || dst_h < 64U) return false;
   float auto_sc = (float)dst_h / 1080.0f;
   if (auto_sc < 0.65f) auto_sc = 0.65f;
   if (auto_sc > 1.60f) auto_sc = 1.60f;
   float sc = auto_sc * hud->user_scale;
   float w = (float)HUD_LOGICAL_W * sc;
   float h = (float)HUD_LOGICAL_H * sc;
   float margin = 12.0f * auto_sc;
   if (w > (float)dst_w - 2.0f * margin) w = (float)dst_w - 2.0f * margin;
   if (h > (float)dst_h - 2.0f * margin) h = (float)dst_h - 2.0f * margin;

   uint32_t corner = __atomic_load_n(&hud->corner, __ATOMIC_RELAXED);
   float x0 = margin, y0 = margin;
   if (corner == HUD_CORNER_TR || corner == HUD_CORNER_BR)
      x0 = (float)dst_w - margin - w;
   if (corner == HUD_CORNER_BL || corner == HUD_CORNER_BR)
      y0 = (float)dst_h - margin - h;
   float x1 = x0 + w;
   float y1 = y0 + h;

   /* Convert pixel top-left coords to Metal NDC (x: -1..+1, y: +1..-1) */
   out_ndc[0] = (x0 / (float)dst_w) * 2.0f - 1.0f;
   out_ndc[1] = 1.0f - (y0 / (float)dst_h) * 2.0f;
   out_ndc[2] = (x1 / (float)dst_w) * 2.0f - 1.0f;
   out_ndc[3] = 1.0f - (y1 / (float)dst_h) * 2.0f;

   if (out_px) {
      out_px[0] = (x0 > 0.0f) ? (uint32_t)x0 : 0U;
      out_px[1] = (y0 > 0.0f) ? (uint32_t)y0 : 0U;
      uint32_t pw = (uint32_t)ceilf(w) + 2U;
      uint32_t ph = (uint32_t)ceilf(h) + 2U;
      if (out_px[0] + pw > dst_w) pw = dst_w - out_px[0];
      if (out_px[1] + ph > dst_h) ph = dst_h - out_px[1];
      out_px[2] = pw;
      out_px[3] = ph;
   }
   return true;
}

static inline uint32_t hud_needs_linearize(MTLPixelFormat fmt) {
   return (fmt == MTLPixelFormatBGRA8Unorm_sRGB ||
           fmt == MTLPixelFormatRGBA8Unorm_sRGB ||
           fmt == MTLPixelFormatRGBA16Float) ? 1U : 0U;
}

void nvk_thunk_hud_encode_in_pass(struct nvk_thunk_hud *hud,
                                  void *mtl_render_encoder,
                                  uint32_t mtl_pixel_format,
                                  uint32_t dst_w, uint32_t dst_h) {
   if (__builtin_expect(!hud || !__atomic_load_n(&hud->enabled, __ATOMIC_RELAXED), 1)) return;
   if (__builtin_expect(!__atomic_load_n(&hud->tex_ready, __ATOMIC_ACQUIRE), 0)) return;
   id<MTLRenderCommandEncoder> renc = (id<MTLRenderCommandEncoder>)mtl_render_encoder;
   if (!renc) return;
   MTLPixelFormat fmt = (MTLPixelFormat)mtl_pixel_format;
   id<MTLRenderPipelineState> pso = hud_get_pso(hud, fmt);
   if (!pso) return;
   uint32_t tidx = __atomic_load_n(&hud->active_tex, __ATOMIC_ACQUIRE);
   id<MTLTexture> tex = hud->tex[tidx];
   if (!tex) return;

   struct {
      float    rect[4];
      uint32_t linearize;
      uint32_t _pad[3];
   } params;
   memset(&params, 0, sizeof(params));
   if (!hud_compute_rect(hud, dst_w, dst_h, params.rect, NULL)) return;
   params.linearize = hud_needs_linearize(fmt);

   [renc setRenderPipelineState:pso];
   [renc setVertexBytes:&params length:sizeof(params) atIndex:0];
   [renc setFragmentBytes:&params length:sizeof(params) atIndex:0];
   [renc setFragmentTexture:tex atIndex:0];
   [renc setFragmentSamplerState:hud->sampler atIndex:0];
   [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
}

void nvk_thunk_hud_encode_standalone(struct nvk_thunk_hud *hud,
                                     void *mtl_cmd_buf,
                                     void *mtl_dst_tex) {
   if (__builtin_expect(!hud || !__atomic_load_n(&hud->enabled, __ATOMIC_RELAXED), 1)) return;
   if (__builtin_expect(!__atomic_load_n(&hud->tex_ready, __ATOMIC_ACQUIRE), 0)) return;
   id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)mtl_cmd_buf;
   id<MTLTexture> dst = (id<MTLTexture>)mtl_dst_tex;
   if (!cb || !dst) return;
   uint32_t dst_w = (uint32_t)dst.width;
   uint32_t dst_h = (uint32_t)dst.height;
   float ndc[4]; uint32_t px[4];
   if (!hud_compute_rect(hud, dst_w, dst_h, ndc, px)) return;

   MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
   rpd.colorAttachments[0].texture = dst;
   rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
   rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
   id<MTLRenderCommandEncoder> renc = [cb renderCommandEncoderWithDescriptor:rpd];
   if (!renc) return;
   MTLScissorRect sr = { px[0], px[1], px[2], px[3] };
   [renc setScissorRect:sr];
   nvk_thunk_hud_encode_in_pass(hud, (void *)renc, (uint32_t)dst.pixelFormat, dst_w, dst_h);
   [renc endEncoding];
}
