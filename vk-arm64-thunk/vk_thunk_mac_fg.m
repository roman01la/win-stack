/*
 * vk_thunk_mac_fg.m
 *
 * Apple Silicon Metal 6-level FP16 bidirectional optical-flow 2x Frame Generation (v2).
 *
 * Pipeline (all MTLStorageModePrivate, zero CPU readbacks / zero waitUntilCompleted):
 *   1. 6-level FP16 perceptual feature pyramid (1/2 -> 1/4 -> 1/8 -> 1/16 -> 1/32 -> 1/64):
 *      - Stores (sqrt(Y), dL/dx, dL/dy, |grad|) in RGBA16Float for dark-scene SNR
 *        and illumination/muzzle-flash invariance.
 *   2. 6-level coarse-to-fine FP16 bidirectional correspondence (+/-320 px full-res range):
 *      - Level 5 (1/64): +/-5 px search + parabolic sub-pixel refinement.
 *      - Levels 4..1: 6-candidate spatial/zero predictor propagation + 3x3 patch refine.
 *      - Level 0 (1/2): fast 5-tap cross FP16 sub-pixel refinement + zero/neighbor lock.
 *      - Edge-guided joint bilateral & Winsorized neighbor-box flow regularization.
 *      - Motion-compensated + cycle-consistency scene-cut detector at Level 3 (1/16).
 *   3. Lock-free forward midpoint motion splatting (1/2 res, packed 32-bit atomic_max):
 *      - Projects flow01 (T_{n-1} -> T_{n-0.5}) and flow10 (T_n -> T_{n-0.5}) with
 *        confidence + foreground-motion priority ordering.
 *      - Fills 1-px sub-grid cracks while preserving multi-pixel disocclusion holes
 *        (valid == 0) so uncovered background reconstructs strictly from the visible frame
 *        without double-image ghosting.
 *   4. Multi-frame persistent UI/HUD confidence map + occlusion-aware synthesis.
 *   5. Async paced dual-present (cb0 immediate T_{n-0.5}, cb1 real T_n at +0.50 * ema_dt).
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

#define FG_PYR_LEVELS 6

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
   "\n"
   "static inline float perc_luma(float3 c) {\n"
   "   return sqrt(clamp(dot(c, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f, 1.0f));\n"
   "}\n"
   "\n"
   "/* Level 0 (1/2 res) perceptual feature extraction: (sqrt(Y), gx, gy, |g|) */\n"
   "kernel void fg_pyr_feat0(texture2d<float, access::sample> src [[texture(0)]],\n"
   "                         texture2d<half, access::write> dst [[texture(1)]],\n"
   "                         uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = dst.get_width(), h = dst.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 inv = 1.0f / float2(w, h);\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv;\n"
   "   float2 du = float2(inv.x, 0.0f);\n"
   "   float2 dv = float2(0.0f, inv.y);\n"
   "   float lc  = perc_luma(src.sample(s, uv).rgb);\n"
   "   float lx0 = perc_luma(src.sample(s, uv - du).rgb);\n"
   "   float lx1 = perc_luma(src.sample(s, uv + du).rgb);\n"
   "   float ly0 = perc_luma(src.sample(s, uv - dv).rgb);\n"
   "   float ly1 = perc_luma(src.sample(s, uv + dv).rgb);\n"
   "   float gx = 0.5f * (lx1 - lx0);\n"
   "   float gy = 0.5f * (ly1 - ly0);\n"
   "   dst.write(half4(half(lc), half(gx), half(gy), half(length(float2(gx, gy)))), gid);\n"
   "}\n"
   "\n"
   "/* Octave downsample for Levels 1..5 with scale-normalized gradients */\n"
   "kernel void fg_pyr_down(texture2d<half, access::sample> src [[texture(0)]],\n"
   "                        texture2d<half, access::write> dst [[texture(1)]],\n"
   "                        uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = dst.get_width(), h = dst.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 inv = 1.0f / float2(w, h);\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv;\n"
   "   float2 du = float2(inv.x, 0.0f);\n"
   "   float2 dv = float2(0.0f, inv.y);\n"
   "   half lc  = src.sample(s, uv).r;\n"
   "   half lx0 = src.sample(s, uv - du).r;\n"
   "   half lx1 = src.sample(s, uv + du).r;\n"
   "   half ly0 = src.sample(s, uv - dv).r;\n"
   "   half ly1 = src.sample(s, uv + dv).r;\n"
   "   half gx = half(0.5h) * (lx1 - lx0);\n"
   "   half gy = half(0.5h) * (ly1 - ly0);\n"
   "   dst.write(half4(lc, gx, gy, length(half2(gx, gy))), gid);\n"
   "}\n"
   "\n"
   "/* Illumination-robust 3x3 FP16 structure + gradient patch cost (Levels 5..1) */\n"
   "static inline float patch_cost3x3(texture2d<half, access::sample> a,\n"
   "                                  texture2d<half, access::sample> b,\n"
   "                                  int2 p, float2 cand, float2 inv_sz) {\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 uv0a = (float2(p) + 0.5f) * inv_sz;\n"
   "   float2 uv0b = uv0a + cand * inv_sz;\n"
   "   half oob = (uv0b.x < 0.0f || uv0b.x > 1.0f || uv0b.y < 0.0f || uv0b.y > 1.0f) ? half(0.35h) : half(0.0h);\n"
   "   half4 ca = a.sample(s, uv0a);\n"
   "   half4 cb = b.sample(s, uv0b);\n"
   "   half la0 = ca.r, lb0 = cb.r;\n"
   "   half err = oob + half(1.30h) * ( abs(ca.g - cb.g) + abs(ca.b - cb.b) ) + half(0.25h) * min(abs(la0 - lb0), half(0.12h));\n"
   "   for (int dy = -1; dy <= 1; dy++) {\n"
   "      for (int dx = -1; dx <= 1; dx++) {\n"
   "         if (dx == 0 && dy == 0) continue;\n"
   "         float2 uva = (float2(p + int2(dx, dy)) + 0.5f) * inv_sz;\n"
   "         float2 uvb = uva + cand * inv_sz;\n"
   "         half4 fa = a.sample(s, uva);\n"
   "         half4 fb = b.sample(s, uvb);\n"
   "         half struct_d = abs((fa.r - la0) - (fb.r - lb0));\n"
   "         half grad_d   = abs(fa.g - fb.g) + abs(fa.b - fb.b);\n"
   "         half luma_d   = min(abs(fa.r - fb.r), half(0.12h));\n"
   "         err += struct_d + half(1.30h) * grad_d + half(0.25h) * luma_d;\n"
   "      }\n"
   "   }\n"
   "   return float(err);\n"
   "}\n"
   "\n"
   "/* Fast 5-tap cross (+) FP16 structure + gradient cost for Level 0 (1/2 res) */\n"
   "static inline float patch_cost5(texture2d<half, access::sample> a,\n"
   "                                texture2d<half, access::sample> b,\n"
   "                                int2 p, float2 cand, float2 inv_sz) {\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 uv0a = (float2(p) + 0.5f) * inv_sz;\n"
   "   float2 uv0b = uv0a + cand * inv_sz;\n"
   "   half oob = (uv0b.x < 0.0f || uv0b.x > 1.0f || uv0b.y < 0.0f || uv0b.y > 1.0f) ? half(0.20h) : half(0.0h);\n"
   "   half4 ca = a.sample(s, uv0a);\n"
   "   half4 cb = b.sample(s, uv0b);\n"
   "   half la0 = ca.r, lb0 = cb.r;\n"
   "   half err = oob + half(1.30h) * (abs(ca.g - cb.g) + abs(ca.b - cb.b)) + half(0.25h) * min(abs(la0 - lb0), half(0.12h));\n"
   "   const int2 offs[4] = { int2(-1,0), int2(1,0), int2(0,-1), int2(0,1) };\n"
   "   for (int k = 0; k < 4; k++) {\n"
   "      float2 uva = uv0a + float2(offs[k]) * inv_sz;\n"
   "      float2 uvb = uv0b + float2(offs[k]) * inv_sz;\n"
   "      half4 fa = a.sample(s, uva);\n"
   "      half4 fb = b.sample(s, uvb);\n"
   "      err += abs((fa.r - la0) - (fb.r - lb0)) +\n"
   "             half(1.30h) * (abs(fa.g - fb.g) + abs(fa.b - fb.b)) +\n"
   "             half(0.25h) * min(abs(fa.r - fb.r), half(0.12h));\n"
   "   }\n"
   "   return float(err) * (9.0f / 5.0f);\n"
   "}\n"
   "\n"
   "/* Level 5 (1/64 res) coarse search: +/-5 px -> +/-320 full-res px range */\n"
   "kernel void fg_flow_coarse(texture2d<half, access::sample> srcA [[texture(0)]],\n"
   "                           texture2d<half, access::sample> srcB [[texture(1)]],\n"
   "                           texture2d<half, access::write> outFlow [[texture(2)]],\n"
   "                           uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = outFlow.get_width(), h = outFlow.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   float2 inv_sz = 1.0f / float2(w, h);\n"
   "   int2 p = int2(gid);\n"
   "   float best_raw = patch_cost3x3(srcA, srcB, p, float2(0.0f), inv_sz);\n"
   "   float best_err = best_raw;\n"
   "   float2 best_v = float2(0.0f);\n"
   "   for (int sy = -5; sy <= 5; sy++) {\n"
   "      for (int sx = -5; sx <= 5; sx++) {\n"
   "         if (sx == 0 && sy == 0) continue;\n"
   "         float2 cand = float2(sx, sy);\n"
   "         float raw = patch_cost3x3(srcA, srcB, p, cand, inv_sz);\n"
   "         float e = raw + 0.0015f * length(cand);\n"
   "         if (e < best_err) { best_err = e; best_raw = raw; best_v = cand; }\n"
   "      }\n"
   "   }\n"
   "   float ex0 = patch_cost3x3(srcA, srcB, p, best_v + float2(-0.5f, 0.0f), inv_sz);\n"
   "   float ex1 = patch_cost3x3(srcA, srcB, p, best_v + float2( 0.5f, 0.0f), inv_sz);\n"
   "   float ey0 = patch_cost3x3(srcA, srcB, p, best_v + float2(0.0f, -0.5f), inv_sz);\n"
   "   float ey1 = patch_cost3x3(srcA, srcB, p, best_v + float2(0.0f,  0.5f), inv_sz);\n"
   "   float dx = clamp((ex0 - ex1) * 0.25f / max(ex0 + ex1 - 2.0f * best_raw, 0.04f), -0.5f, 0.5f);\n"
   "   float dy = clamp((ey0 - ey1) * 0.25f / max(ey0 + ey1 - 2.0f * best_raw, 0.04f), -0.5f, 0.5f);\n"
   "   float mean_err = best_raw * (1.0f / 9.0f);\n"
   "   float conf = clamp(1.0f - mean_err * 3.0f, 0.02f, 1.0f);\n"
   "   outFlow.write(half4(half(best_v.x + dx), half(best_v.y + dy), half(conf), half(mean_err)), gid);\n"
   "}\n"
   "\n"
   "/* Levels 4..1 refinement with 6 spatial/zero predictors + 3x3 patch */\n"
   "kernel void fg_flow_refine(texture2d<half, access::sample> srcA [[texture(0)]],\n"
   "                           texture2d<half, access::sample> srcB [[texture(1)]],\n"
   "                           texture2d<half, access::sample> prevFlow [[texture(2)]],\n"
   "                           texture2d<half, access::write> outFlow [[texture(3)]],\n"
   "                           constant uint &radius [[buffer(0)]],\n"
   "                           uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = outFlow.get_width(), h = outFlow.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   constexpr sampler sn(filter::nearest, address::clamp_to_edge);\n"
   "   uint pw = prevFlow.get_width(), ph = prevFlow.get_height();\n"
   "   float2 scale = float2(w, h) / float2(max(pw, 1u), max(ph, 1u));\n"
   "   float2 inv_sz = 1.0f / float2(w, h);\n"
   "   float2 inv_psz = 1.0f / float2(max(pw, 1u), max(ph, 1u));\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv_sz;\n"
   "   int2 p = int2(gid);\n"
   "\n"
   "   float2 preds[6];\n"
   "   preds[0] = float2(prevFlow.sample(s, uv).rg) * scale;\n"
   "   preds[1] = float2(0.0f);\n"
   "   preds[2] = float2(prevFlow.sample(sn, uv + float2(-inv_psz.x, 0.0f)).rg) * scale;\n"
   "   preds[3] = float2(prevFlow.sample(sn, uv + float2( inv_psz.x, 0.0f)).rg) * scale;\n"
   "   preds[4] = float2(prevFlow.sample(sn, uv + float2(0.0f, -inv_psz.y)).rg) * scale;\n"
   "   preds[5] = float2(prevFlow.sample(sn, uv + float2(0.0f,  inv_psz.y)).rg) * scale;\n"
   "\n"
   "   float2 base_v = preds[0];\n"
   "   float best_raw = patch_cost3x3(srcA, srcB, p, base_v, inv_sz);\n"
   "   float best_err = best_raw + 0.0008f * length(base_v);\n"
   "   for (int i = 1; i < 6; i++) {\n"
   "      if (length(preds[i] - base_v) < 0.20f) continue;\n"
   "      float raw = patch_cost3x3(srcA, srcB, p, preds[i], inv_sz);\n"
   "      float e = raw + 0.0008f * length(preds[i]);\n"
   "      if (e < best_err) { best_err = e; best_raw = raw; base_v = preds[i]; }\n"
   "   }\n"
   "\n"
   "   float2 best_v = base_v;\n"
   "   int r = int(radius);\n"
   "   for (int sy = -r; sy <= r; sy++) {\n"
   "      for (int sx = -r; sx <= r; sx++) {\n"
   "         if (sx == 0 && sy == 0) continue;\n"
   "         float2 cand = base_v + float2(sx, sy);\n"
   "         float raw = patch_cost3x3(srcA, srcB, p, cand, inv_sz);\n"
   "         float e = raw + 0.0008f * length(cand) + 0.0006f * float(abs(sx) + abs(sy));\n"
   "         if (e < best_err) { best_err = e; best_raw = raw; best_v = cand; }\n"
   "      }\n"
   "   }\n"
   "\n"
   "   float ex0 = patch_cost3x3(srcA, srcB, p, best_v + float2(-0.5f, 0.0f), inv_sz);\n"
   "   float ex1 = patch_cost3x3(srcA, srcB, p, best_v + float2( 0.5f, 0.0f), inv_sz);\n"
   "   float ey0 = patch_cost3x3(srcA, srcB, p, best_v + float2(0.0f, -0.5f), inv_sz);\n"
   "   float ey1 = patch_cost3x3(srcA, srcB, p, best_v + float2(0.0f,  0.5f), inv_sz);\n"
   "   float dx = clamp((ex0 - ex1) * 0.25f / max(ex0 + ex1 - 2.0f * best_raw, 0.04f), -0.5f, 0.5f);\n"
   "   float dy = clamp((ey0 - ey1) * 0.25f / max(ey0 + ey1 - 2.0f * best_raw, 0.04f), -0.5f, 0.5f);\n"
   "   float2 out_v = best_v + float2(dx, dy);\n"
   "   float mean_err = min(best_raw, min(min(ex0, ex1), min(ey0, ey1))) * (1.0f / 9.0f);\n"
   "   float conf = clamp(1.0f - mean_err * 3.0f, 0.02f, 1.0f);\n"
   "   outFlow.write(half4(half(out_v.x), half(out_v.y), half(conf), half(mean_err)), gid);\n"
   "}\n"
   "\n"
   "/* Fast Level 0 (1/2 res) diamond + sub-pixel refinement using 5-tap cross patch */\n"
   "kernel void fg_flow_refine_l0(texture2d<half, access::sample> srcA [[texture(0)]],\n"
   "                              texture2d<half, access::sample> srcB [[texture(1)]],\n"
   "                              texture2d<half, access::sample> prevFlow [[texture(2)]],\n"
   "                              texture2d<half, access::write> outFlow [[texture(3)]],\n"
   "                              uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = outFlow.get_width(), h = outFlow.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   constexpr sampler sn(filter::nearest, address::clamp_to_edge);\n"
   "   uint pw = prevFlow.get_width(), ph = prevFlow.get_height();\n"
   "   float2 scale = float2(w, h) / float2(max(pw, 1u), max(ph, 1u));\n"
   "   float2 inv_sz = 1.0f / float2(w, h);\n"
   "   float2 inv_psz = 1.0f / float2(max(pw, 1u), max(ph, 1u));\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv_sz;\n"
   "   int2 p = int2(gid);\n"
   "\n"
   "   float2 preds[6];\n"
   "   preds[0] = float2(prevFlow.sample(s, uv).rg) * scale;\n"
   "   preds[1] = float2(0.0f);\n"
   "   preds[2] = float2(prevFlow.sample(sn, uv + float2(-inv_psz.x, 0.0f)).rg) * scale;\n"
   "   preds[3] = float2(prevFlow.sample(sn, uv + float2( inv_psz.x, 0.0f)).rg) * scale;\n"
   "   preds[4] = float2(prevFlow.sample(sn, uv + float2(0.0f, -inv_psz.y)).rg) * scale;\n"
   "   preds[5] = float2(prevFlow.sample(sn, uv + float2(0.0f,  inv_psz.y)).rg) * scale;\n"
   "\n"
   "   float2 base_v = preds[0];\n"
   "   float best_raw = patch_cost5(srcA, srcB, p, base_v, inv_sz);\n"
   "   float best_err = best_raw + 0.0008f * length(base_v);\n"
   "   for (int i = 1; i < 6; i++) {\n"
   "      if (length(preds[i] - base_v) < 0.25f) continue;\n"
   "      float raw = patch_cost5(srcA, srcB, p, preds[i], inv_sz);\n"
   "      float e = raw + 0.0008f * length(preds[i]);\n"
   "      if (e < best_err) { best_err = e; best_raw = raw; base_v = preds[i]; }\n"
   "   }\n"
   "\n"
   "   /* 4-tap cardinal (+/-1 px) diamond refinement + half-pixel parabolic fit */\n"
   "   float2 best_v = base_v;\n"
   "   const float2 d4[4] = { float2(-1,0), float2(1,0), float2(0,-1), float2(0,1) };\n"
   "   for (int k = 0; k < 4; k++) {\n"
   "      float2 cand = base_v + d4[k];\n"
   "      float raw = patch_cost5(srcA, srcB, p, cand, inv_sz);\n"
   "      float e = raw + 0.0008f * length(cand) + 0.0005f;\n"
   "      if (e < best_err) { best_err = e; best_raw = raw; best_v = cand; }\n"
   "   }\n"
   "\n"
   "   float ex0 = patch_cost5(srcA, srcB, p, best_v + float2(-0.5f, 0.0f), inv_sz);\n"
   "   float ex1 = patch_cost5(srcA, srcB, p, best_v + float2( 0.5f, 0.0f), inv_sz);\n"
   "   float ey0 = patch_cost5(srcA, srcB, p, best_v + float2(0.0f, -0.5f), inv_sz);\n"
   "   float ey1 = patch_cost5(srcA, srcB, p, best_v + float2(0.0f,  0.5f), inv_sz);\n"
   "   float dx = clamp((ex0 - ex1) * 0.25f / max(ex0 + ex1 - 2.0f * best_raw, 0.04f), -0.5f, 0.5f);\n"
   "   float dy = clamp((ey0 - ey1) * 0.25f / max(ey0 + ey1 - 2.0f * best_raw, 0.04f), -0.5f, 0.5f);\n"
   "   float2 out_v = best_v + float2(dx, dy);\n"
   "   float mean_err = min(best_raw, min(min(ex0, ex1), min(ey0, ey1))) * (1.0f / 9.0f);\n"
   "   float conf = clamp(1.0f - mean_err * 3.0f, 0.02f, 1.0f);\n"
   "   outFlow.write(half4(half(out_v.x), half(out_v.y), half(conf), half(mean_err)), gid);\n"
   "}\n"
   "\n"
   "/* Edge-guided 3x3 joint bilateral + Winsorized outlier flow regularization */\n"
   "kernel void fg_flow_smooth(texture2d<half, access::read> inFlow [[texture(0)]],\n"
   "                           texture2d<half, access::read> featTex [[texture(1)]],\n"
   "                           texture2d<half, access::write> outFlow [[texture(2)]],\n"
   "                           uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = outFlow.get_width(), h = outFlow.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   int2 p = int2(gid);\n"
   "   int2 maxp = int2(int(w) - 1, int(h) - 1);\n"
   "   float4 fc = float4(inFlow.read(gid));\n"
   "   float4 feat_c = float4(featTex.read(gid));\n"
   "   float2 vmin = float2(1e6f), vmax = float2(-1e6f);\n"
   "   float2 sum_v = float2(0.0f);\n"
   "   float sum_conf = 0.0f, sum_err = 0.0f, sum_w = 0.0f;\n"
   "   for (int dy = -1; dy <= 1; dy++) {\n"
   "      for (int dx = -1; dx <= 1; dx++) {\n"
   "         uint2 q = uint2(clamp(p + int2(dx, dy), int2(0), maxp));\n"
   "         float4 fn = float4(inFlow.read(q));\n"
   "         float4 feat_n = float4(featTex.read(q));\n"
   "         if (dx != 0 || dy != 0) {\n"
   "            vmin = min(vmin, fn.xy);\n"
   "            vmax = max(vmax, fn.xy);\n"
   "         }\n"
   "         float dl = fabs(feat_c.r - feat_n.r);\n"
   "         float dg = length(feat_c.gb - feat_n.gb);\n"
   "         float dist2 = float(dx * dx + dy * dy);\n"
   "         float wt = exp(-dl * 16.0f - dg * 10.0f - dist2 * 0.45f) * (0.20f + 0.80f * fn.z);\n"
   "         sum_v += fn.xy * wt;\n"
   "         sum_conf += fn.z * wt;\n"
   "         sum_err += fn.w * wt;\n"
   "         sum_w += wt;\n"
   "      }\n"
   "   }\n"
   "   float2 filt_v = (sum_w > 1e-5f) ? (sum_v / sum_w) : fc.xy;\n"
   "   if (vmin.x <= vmax.x) {\n"
   "      float2 pad = float2(feat_c.a < 0.08f ? 0.50f : 1.25f);\n"
   "      filt_v = clamp(filt_v, vmin - pad, vmax + pad);\n"
   "   }\n"
   "   float out_c = (sum_w > 1e-5f) ? (sum_conf / sum_w) : fc.z;\n"
   "   float out_e = (sum_w > 1e-5f) ? (sum_err / sum_w) : fc.w;\n"
   "   outFlow.write(half4(half(filt_v.x), half(filt_v.y), half(out_c), half(out_e)), gid);\n"
   "}\n"
   "\n"
   "/* Motion-compensated + cycle-consistency scene-cut detector at Level 3 (1/16 res) */\n"
   "kernel void fg_scene_cut(texture2d<half, access::sample> flow01_l3 [[texture(0)]],\n"
   "                         texture2d<half, access::read> flow10_l3 [[texture(1)]],\n"
   "                         texture2d<half, access::sample> prev_l3 [[texture(2)]],\n"
   "                         texture2d<half, access::read> curr_l3 [[texture(3)]],\n"
   "                         device atomic_uint *sad_out [[buffer(0)]],\n"
   "                         uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = curr_l3.get_width(), h = curr_l3.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 inv = 1.0f / float2(w, h);\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv;\n"
   "   float4 f01 = float4(flow01_l3.sample(s, uv));\n"
   "   float4 f10 = float4(flow10_l3.read(gid));\n"
   "   float4 fc  = float4(curr_l3.read(gid));\n"
   "   float2 uv_prev = uv + f10.xy * inv;\n"
   "   float4 fp_warped = float4(prev_l3.sample(s, uv_prev));\n"
   "   float2 f01_back = float2(flow01_l3.sample(s, uv_prev).rg);\n"
   "   float cycle_err = length(f10.xy + f01_back);\n"
   "   float mc_feat_diff = fabs(fc.r - fp_warped.r) + 1.2f * length(fc.gb - fp_warped.gb);\n"
   "   float mc_err = min(f01.w, f10.w) + 0.70f * mc_feat_diff + 0.10f * min(cycle_err, 5.0f);\n"
   "   atomic_fetch_add_explicit(sad_out, uint(clamp(mc_err, 0.0f, 2.0f) * 256.0f), memory_order_relaxed);\n"
   "}\n"
   "\n"
   "/* Forward midpoint motion splat (Level 0 = 1/2 res) via 32-bit atomic_max */\n"
   "kernel void fg_splat_midflow(texture2d<half, access::read> flowTex [[texture(0)]],\n"
   "                             device atomic_uint *splatBuf [[buffer(0)]],\n"
   "                             uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = flowTex.get_width(), h = flowTex.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   float4 fl = float4(flowTex.read(gid));\n"
   "   float2 v = fl.xy;\n"
   "   float conf = clamp(fl.z, 0.02f, 1.0f);\n"
   "   float2 p_mid = float2(gid) + 0.5f * v;\n"
   "   int2 b0 = int2(floor(p_mid));\n"
   "   float2 fr = p_mid - float2(b0);\n"
   "   uint qx = uint(clamp(int(rint(v.x * 4.0f)) + 1024, 0, 2047));\n"
   "   uint qy = uint(clamp(int(rint(v.y * 4.0f)) + 1024, 0, 2047));\n"
   "   float mot_bonus = min(length(v) * (1.0f / 24.0f), 1.0f) * 0.14f;\n"
   "   float base_score = clamp(conf * 0.86f + mot_bonus * conf, 0.01f, 0.99f);\n"
   "\n"
   "   for (int dy = 0; dy <= 1; dy++) {\n"
   "      for (int dx = 0; dx <= 1; dx++) {\n"
   "         int2 t = b0 + int2(dx, dy);\n"
   "         if (t.x < 0 || t.x >= int(w) || t.y < 0 || t.y >= int(h)) continue;\n"
   "         float wx = (dx == 0) ? (1.0f - fr.x) : fr.x;\n"
   "         float wy = (dy == 0) ? (1.0f - fr.y) : fr.y;\n"
   "         float tap_w = wx * wy;\n"
   "         if (tap_w < 0.08f) continue;\n"
   "         uint prio = uint(clamp(int(rint((base_score * (0.88f + 0.12f * tap_w)) * 1022.0f)), 1, 1023));\n"
   "         uint packed = (prio << 22) | (qx << 11) | qy;\n"
   "         uint idx = uint(t.y) * w + uint(t.x);\n"
   "         atomic_fetch_max_explicit(&splatBuf[idx], packed, memory_order_relaxed);\n"
   "      }\n"
   "   }\n"
   "}\n"
   "\n"
   "static inline float3 unpack_splat_word(uint word, float2 to_full) {\n"
   "   uint prio = word >> 22;\n"
   "   int qx = int((word >> 11) & 0x7FFu) - 1024;\n"
   "   int qy = int(word & 0x7FFu) - 1024;\n"
   "   float2 v_l0 = float2(qx, qy) * 0.25f;\n"
   "   float conf = float(prio) * (1.0f / 1023.0f);\n"
   "   return float3(v_l0 * to_full, conf);\n"
   "}\n"
   "\n"
   "/* Unpack midpoint splat buffer to RGBA16Float (vx_full, vy_full, conf, valid) */\n"
   "kernel void fg_unpack_midflow(device const uint *splatBuf [[buffer(0)]],\n"
   "                              texture2d<half, access::read> rawFlow [[texture(0)]],\n"
   "                              texture2d<half, access::write> outMid [[texture(1)]],\n"
   "                              constant uint2 &fullSz [[buffer(1)]],\n"
   "                              uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = outMid.get_width(), h = outMid.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   float2 to_full = float2(fullSz) / float2(w, h);\n"
   "   uint word = splatBuf[gid.y * w + gid.x];\n"
   "   if (word != 0u) {\n"
   "      float3 u = unpack_splat_word(word, to_full);\n"
   "      outMid.write(half4(half(u.x), half(u.y), half(u.z), half(1.0h)), gid);\n"
   "      return;\n"
   "   }\n"
   "   int2 p = int2(gid);\n"
   "   int2 maxp = int2(int(w) - 1, int(h) - 1);\n"
   "   uint valid_n = 0u;\n"
   "   float2 sum_v = float2(0.0f);\n"
   "   float sum_c = 0.0f;\n"
   "   for (int dy = -1; dy <= 1; dy++) {\n"
   "      for (int dx = -1; dx <= 1; dx++) {\n"
   "         if (dx == 0 && dy == 0) continue;\n"
   "         int2 q = clamp(p + int2(dx, dy), int2(0), maxp);\n"
   "         uint nw = splatBuf[uint(q.y) * w + uint(q.x)];\n"
   "         if (nw != 0u) {\n"
   "            float3 nu = unpack_splat_word(nw, to_full);\n"
   "            valid_n++;\n"
   "            sum_v += nu.xy * nu.z;\n"
   "            sum_c += nu.z;\n"
   "         }\n"
   "      }\n"
   "   }\n"
   "   if (valid_n >= 5u && sum_c > 1e-4f) {\n"
   "      float2 av = sum_v / sum_c;\n"
   "      outMid.write(half4(half(av.x), half(av.y), half(sum_c / float(valid_n)), half(0.85h)), gid);\n"
   "      return;\n"
   "   }\n"
   "   float4 fb = float4(rawFlow.read(gid));\n"
   "   float2 fv = fb.xy * to_full;\n"
   "   outMid.write(half4(half(fv.x), half(fv.y), half(fb.z * 0.08f), half(0.0h)), gid);\n"
   "}\n"
   "\n"
   "/* Multi-frame persistent UI / static-HUD confidence tracker (Level 0 = 1/2 res)\n"
   " * Evaluates full-resolution 2x2 subpixels directly so 1-2 px strokes stay locked */\n"
   "kernel void fg_update_ui(texture2d<float, access::read> prevFull [[texture(0)]],\n"
   "                         texture2d<float, access::read> currFull [[texture(1)]],\n"
   "                         texture2d<half, access::read> prevUI [[texture(2)]],\n"
   "                         texture2d<half, access::write> currUI [[texture(3)]],\n"
   "                         device const uint *sad_buf [[buffer(0)]],\n"
   "                         constant uint &l3_pixels [[buffer(1)]],\n"
   "                         uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = currUI.get_width(), h = currUI.get_height();\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   float mean_sad = float(sad_buf[0]) / (float(max(l3_pixels, 1u)) * 256.0f);\n"
   "   if (mean_sad > 0.34f) {\n"
   "      currUI.write(half4(0.0h, 0.0h, 0.0h, 1.0h), gid);\n"
   "      return;\n"
   "   }\n"
   "   uint fw = prevFull.get_width(), fh = prevFull.get_height();\n"
   "   uint2 base = gid * 2u;\n"
   "   uint match_sub = 0u;\n"
   "   float max_contrast = 0.0f;\n"
   "   int2 max_fp = int2(int(fw) - 1, int(fh) - 1);\n"
   "   for (uint dy = 0u; dy < 2u; dy++) {\n"
   "      for (uint dx = 0u; dx < 2u; dx++) {\n"
   "         int2 ip = clamp(int2(base + uint2(dx, dy)), int2(0), max_fp);\n"
   "         float3 p0 = prevFull.read(uint2(ip)).rgb;\n"
   "         float3 p1 = currFull.read(uint2(ip)).rgb;\n"
   "         float3 d = fabs(p1 - p0);\n"
   "         float md = max(d.r, max(d.g, d.b));\n"
   "         /* Measure local 3-px contrast against surrounding scene so moving smooth sky\n"
   "          * isn't mistaken for stationary UI! */\n"
   "         float3 nx = currFull.read(uint2(clamp(ip + int2(3, 0), int2(0), max_fp))).rgb;\n"
   "         float3 ny = currFull.read(uint2(clamp(ip + int2(0, 3), int2(0), max_fp))).rgb;\n"
   "         float3 cx = fabs(p1 - nx), cy = fabs(p1 - ny);\n"
   "         float lc = max(max(cx.r, max(cx.g, cx.b)), max(cy.r, max(cy.g, cy.b)));\n"
   "         max_contrast = max(max_contrast, lc);\n"
   "         if (md < 0.010f && lc > 0.065f) match_sub++;\n"
   "      }\n"
   "   }\n"
   "   float old_ui = float(prevUI.read(gid).r);\n"
   "   float ui = old_ui * 0.20f;\n"
   "   if (match_sub >= 1u) {\n"
   "      float boost = (match_sub >= 2u || max_contrast > 0.14f) ? 0.65f : 0.40f;\n"
   "      ui = clamp(old_ui * 0.75f + boost, 0.0f, 1.0f);\n"
   "   }\n"
   "   currUI.write(half4(half(ui), 0.0h, 0.0h, 1.0h), gid);\n"
   "}\n"
   "\n"
   "/* Clamped 5-tap Catmull-Rom sharp texture warp (prevents bilinear blur on generated frames,\n"
   " * clamped to the 4-neighbor [min,max] box so it never introduces ringing halos) */\n"
   "static inline float4 sample_catmull_clamped(texture2d<float, access::sample> tex,\n"
   "                                            float2 uv, float2 tex_sz, float2 inv_sz) {\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 pos = uv * tex_sz - 0.5f;\n"
   "   float2 f = fract(pos);\n"
   "   float2 base = (floor(pos) + 0.5f) * inv_sz;\n"
   "   float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));\n"
   "   float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);\n"
   "   float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));\n"
   "   float2 w3 = f * f * (-0.5f + 0.5f * f);\n"
   "   float2 w12 = w1 + w2;\n"
   "   float2 off12 = (w2 / max(w12, float2(1e-5f))) * inv_sz;\n"
   "   float2 tc12 = base + off12;\n"
   "   float2 tc0  = base - inv_sz;\n"
   "   float2 tc3  = base + 2.0f * inv_sz;\n"
   "   float4 c_center = tex.sample(s, tc12);\n"
   "   float4 c_l = tex.sample(s, float2(tc0.x,  tc12.y));\n"
   "   float4 c_r = tex.sample(s, float2(tc3.x,  tc12.y));\n"
   "   float4 c_u = tex.sample(s, float2(tc12.x, tc0.y));\n"
   "   float4 c_d = tex.sample(s, float2(tc12.x, tc3.y));\n"
   "   float sum_w = w12.x * w12.y + (w0.x + w3.x) * w12.y + (w0.y + w3.y) * w12.x;\n"
   "   float4 res = (c_center * (w12.x * w12.y) +\n"
   "                 (c_l * w0.x + c_r * w3.x) * w12.y +\n"
   "                 (c_u * w0.y + c_d * w3.y) * w12.x) / max(sum_w, 1e-5f);\n"
   "   float4 mn = min(c_center, min(min(c_l, c_r), min(c_u, c_d)));\n"
   "   float4 mx = max(c_center, max(max(c_l, c_r), max(c_u, c_d)));\n"
   "   return clamp(res, mn, mx);\n"
   "}\n"
   "\n"
   "/* Full-resolution midpoint synthesis with asymmetric disocclusion, sharp warp & HUD shield */\n"
   "kernel void fg_synth_cs(texture2d<float, access::sample> prevTex [[texture(0)]],\n"
   "                        texture2d<float, access::sample> currTex [[texture(1)]],\n"
   "                        texture2d<half, access::sample> midFlow0 [[texture(2)]],\n"
   "                        texture2d<half, access::sample> midFlow1 [[texture(3)]],\n"
   "                        texture2d<half, access::sample> uiConf [[texture(4)]],\n"
   "                        texture2d<float, access::write> outTex [[texture(5)]],\n"
   "                        device const uint *sad_buf [[buffer(0)]],\n"
   "                        constant uint4 &params [[buffer(1)]],\n"
   "                        uint2 gid [[thread_position_in_grid]]) {\n"
   "   uint w = params.x, h = params.y;\n"
   "   if (gid.x >= w || gid.y >= h) return;\n"
   "   constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
   "   float2 inv_sz = 1.0f / float2(w, h);\n"
   "   float2 uv = (float2(gid) + 0.5f) * inv_sz;\n"
   "   float4 c_curr = currTex.sample(s, uv);\n"
   "\n"
   "   /* Motion-compensated + cycle-inconsistent GPU scene-cut check -> clean T_n */\n"
   "   float n_sad = float(max(params.z, 1u));\n"
   "   float mean_mc_err = float(sad_buf[0]) / (n_sad * 256.0f);\n"
   "   if (mean_mc_err > 0.34f) {\n"
   "      outTex.write(c_curr, gid);\n"
   "      return;\n"
   "   }\n"
   "\n"
   "   float4 c_prev = prevTex.sample(s, uv);\n"
   "   float3 diff_rgb = fabs(c_curr.rgb - c_prev.rgb);\n"
   "   float max_ch_diff = max(diff_rgb.r, max(diff_rgb.g, diff_rgb.b));\n"
   "   float ui_c = float(uiConf.sample(s, uv).r);\n"
   "   float4 m0 = float4(midFlow0.sample(s, uv));\n"
   "   float4 m1 = float4(midFlow1.sample(s, uv));\n"
   "\n"
   "   /* Crisp full-res HUD / crosshair / text lock + solid static-HUD interior lock */\n"
   "   float mot_mag = max(length(m0.xy), length(m1.xy));\n"
   "   if (max_ch_diff < 0.010f) {\n"
   "      if (ui_c > 0.42f || mot_mag < 0.35f) {\n"
   "         outTex.write(c_curr, gid);\n"
   "         return;\n"
   "      }\n"
   "      /* High-contrast stationary HUD stroke check (ignores smooth uniform moving sky) */\n"
   "      float3 e_r = currTex.sample(s, uv + float2(3.0f * inv_sz.x, 0.0f)).rgb;\n"
   "      float3 e_d = currTex.sample(s, uv + float2(0.0f, 3.0f * inv_sz.y)).rgb;\n"
   "      float3 cr = fabs(c_curr.rgb - e_r), cd = fabs(c_curr.rgb - e_d);\n"
   "      float loc_c = max(max(cr.r, max(cr.g, cr.b)), max(cd.r, max(cd.g, cd.b)));\n"
   "      if (loc_c > 0.08f) {\n"
   "         outTex.write(c_curr, gid);\n"
   "         return;\n"
   "      }\n"
   "   }\n"
   "\n"
   "   float2 tex_sz = float2(w, h);\n"
   "   float2 uv0 = clamp(uv - 0.5f * m0.xy * inv_sz, float2(0.0f), float2(1.0f));\n"
   "   float2 uv1 = clamp(uv - 0.5f * m1.xy * inv_sz, float2(0.0f), float2(1.0f));\n"
   "   float4 w0 = sample_catmull_clamped(prevTex, uv0, tex_sz, inv_sz);\n"
   "   float4 w1 = sample_catmull_clamped(currTex, uv1, tex_sz, inv_sz);\n"
   "\n"
   "   float vld0 = m0.w;\n"
   "   float vld1 = m1.w;\n"
   "   /* Source-side HUD shield (ZeroFG / FSR-HUDless style): if a moving background warp\n"
   "    * sample lands on a stationary UI/HUD stroke in prevTex or currTex, invalidate that\n"
   "    * side so stationary crosshairs/compass ticks are never dragged across the sky! */\n"
   "   if (mot_mag > 1.25f) {\n"
   "      float2 udu = float2(2.0f * inv_sz.x, 0.0f);\n"
   "      float src_ui0 = max(float(uiConf.sample(s, uv0).r),\n"
   "                          max(float(uiConf.sample(s, uv0 - udu).r), float(uiConf.sample(s, uv0 + udu).r)));\n"
   "      float src_ui1 = max(float(uiConf.sample(s, uv1).r),\n"
   "                          max(float(uiConf.sample(s, uv1 - udu).r), float(uiConf.sample(s, uv1 + udu).r)));\n"
   "      if (src_ui0 > 0.42f && src_ui1 <= 0.42f) vld0 = 0.0f;\n"
   "      else if (src_ui1 > 0.42f && src_ui0 <= 0.42f) vld1 = 0.0f;\n"
   "   }\n"
   "   float c0 = m0.z * (0.12f + 0.88f * vld0);\n"
   "   float c1 = m1.z * (0.12f + 0.88f * vld1);\n"
   "\n"
   "   float4 interp;\n"
   "   if (vld0 < 0.25f && vld1 >= 0.50f) {\n"
   "      interp = w1;\n"
   "   } else if (vld1 < 0.25f && vld0 >= 0.50f) {\n"
   "      interp = w0;\n"
   "   } else if (vld0 < 0.25f && vld1 < 0.25f) {\n"
   "      interp = c_curr;\n"
   "   } else {\n"
   "      float p0 = c0 * c0;\n"
   "      float p1 = c1 * c1;\n"
   "      float t = p1 / max(p0 + p1, 1e-5f);\n"
   "      float4 bi = mix(w0, w1, t);\n"
   "      float fb_err = length(m0.xy + m1.xy);\n"
   "      float cdiff = length(w0.rgb - w1.rgb);\n"
   "      float speed = max(0.5f * (length(m0.xy) + length(m1.xy)), 4.0f);\n"
   "      float rel_fb = fb_err / speed;\n"
   "      float chaos = clamp((rel_fb - 0.35f) * 0.85f + (cdiff - 0.28f) * 1.4f, 0.0f, 1.0f);\n"
   "      float4 best_w = (c1 >= c0) ? w1 : w0;\n"
   "      float best_c = max(c0, c1);\n"
   "      float4 fallback = mix(c_curr, best_w, clamp((best_c - 0.45f) * 2.0f, 0.0f, 1.0f));\n"
   "      interp = mix(bi, fallback, chaos);\n"
   "   }\n"
   "\n"
   "   if (ui_c > 0.60f && max_ch_diff < 0.035f) {\n"
   "      float u_blend = clamp((ui_c - 0.60f) * 2.5f, 0.0f, 1.0f) * (1.0f - max_ch_diff * (1.0f / 0.035f));\n"
   "      interp = mix(interp, c_curr, u_blend);\n"
   "   }\n"
   "   outTex.write(float4(interp.rgb, 1.0f), gid);\n"
   "}\n";

struct nvk_thunk_mac_fg {
   id<MTLDevice>               device;
   id<MTLCommandQueue>         queue;
   CAMetalLayer               *layer;
   id<MTLLibrary>              lib;
   id<MTLComputePipelineState> pso_feat0;
   id<MTLComputePipelineState> pso_down;
   id<MTLComputePipelineState> pso_coarse;
   id<MTLComputePipelineState> pso_refine;
   id<MTLComputePipelineState> pso_refine_l0;
   id<MTLComputePipelineState> pso_smooth;
   id<MTLComputePipelineState> pso_scenecut;
   id<MTLComputePipelineState> pso_splat;
   id<MTLComputePipelineState> pso_unpack;
   id<MTLComputePipelineState> pso_ui;
   id<MTLComputePipelineState> pso_synth;
   /* Private GPU resources */
   id<MTLTexture>              histTex[2];
   id<MTLTexture>              pacedRealTex[2];
   id<MTLTexture>              interpTex;
   id<MTLTexture>              pyrTex[2][FG_PYR_LEVELS];
   id<MTLTexture>              flow01[FG_PYR_LEVELS];
   id<MTLTexture>              flow10[FG_PYR_LEVELS];
   id<MTLTexture>              flowTmp[FG_PYR_LEVELS];
   id<MTLTexture>              midFlow0Tex;
   id<MTLTexture>              midFlow1Tex;
   id<MTLTexture>              uiConfTex[2];
   id<MTLBuffer>               splat0Buf;
   id<MTLBuffer>               splat1Buf;
   NSUInteger                  splatBytes;
   id<MTLBuffer>               sadBuf;
   uint32_t                    width, height;
   uint32_t                    pyr_base_shift;
   MTLPixelFormat              fmt;
   uint32_t                    curr_idx;
   uint32_t                    valid_frames;
   bool                        need_ui_clear;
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
      if (fg->uiConfTex[i]) { [fg->uiConfTex[i] release]; fg->uiConfTex[i] = nil; }
      for (int l = 0; l < FG_PYR_LEVELS; l++) {
         if (fg->pyrTex[i][l]) { [fg->pyrTex[i][l] release]; fg->pyrTex[i][l] = nil; }
      }
   }
   if (fg->interpTex) { [fg->interpTex release]; fg->interpTex = nil; }
   if (fg->midFlow0Tex) { [fg->midFlow0Tex release]; fg->midFlow0Tex = nil; }
   if (fg->midFlow1Tex) { [fg->midFlow1Tex release]; fg->midFlow1Tex = nil; }
   if (fg->splat0Buf) { [fg->splat0Buf release]; fg->splat0Buf = nil; }
   if (fg->splat1Buf) { [fg->splat1Buf release]; fg->splat1Buf = nil; }
   fg->splatBytes = 0;
   for (int l = 0; l < FG_PYR_LEVELS; l++) {
      if (fg->flow01[l]) { [fg->flow01[l] release]; fg->flow01[l] = nil; }
      if (fg->flow10[l]) { [fg->flow10[l] release]; fg->flow10[l] = nil; }
      if (fg->flowTmp[l]) { [fg->flowTmp[l] release]; fg->flowTmp[l] = nil; }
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

   uint32_t bshift = (w > 2560U || h > 1600U) ? 2U : 1U;
   fg->pyr_base_shift = bshift;
   uint32_t lw[FG_PYR_LEVELS], lh[FG_PYR_LEVELS];
   for (int l = 0; l < FG_PYR_LEVELS; l++) {
      uint32_t div = (1U << bshift) << l; /* <=1440p: 2..64, >1440p: 4..128 */
      lw[l] = (w + div - 1U) / div;
      lh[l] = (h + div - 1U) / div;
      if (lw[l] < 4U) lw[l] = 4U;
      if (lh[l] < 4U) lh[l] = 4U;

      MTLTextureDescriptor *pd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                    width:lw[l]
                                                                                   height:lh[l]
                                                                                mipmapped:NO];
      pd.storageMode = MTLStorageModePrivate;
      pd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
      fg->pyrTex[0][l] = [fg->device newTextureWithDescriptor:pd];
      fg->pyrTex[1][l] = [fg->device newTextureWithDescriptor:pd];
      fg->flow01[l]    = [fg->device newTextureWithDescriptor:pd];
      fg->flow10[l]    = [fg->device newTextureWithDescriptor:pd];
      fg->flowTmp[l]   = [fg->device newTextureWithDescriptor:pd];
   }

   MTLTextureDescriptor *md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                 width:lw[0]
                                                                                height:lh[0]
                                                                             mipmapped:NO];
   md.storageMode = MTLStorageModePrivate;
   md.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
   fg->midFlow0Tex = [fg->device newTextureWithDescriptor:md];
   fg->midFlow1Tex = [fg->device newTextureWithDescriptor:md];

   /* Keep UI/HUD confidence map at 1/2 full res regardless of pyr_base_shift:
    * fg_update_ui samples exact 2x2 full-resolution subpixels per texel. */
   uint32_t uw = (w + 1U) / 2U;
   uint32_t uh = (h + 1U) / 2U;
   if (uw < 4U) uw = 4U;
   if (uh < 4U) uh = 4U;
   MTLTextureDescriptor *ud = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                 width:uw
                                                                                height:uh
                                                                             mipmapped:NO];
   ud.storageMode = MTLStorageModePrivate;
   ud.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
   fg->uiConfTex[0] = [fg->device newTextureWithDescriptor:ud];
   fg->uiConfTex[1] = [fg->device newTextureWithDescriptor:ud];

   fg->splatBytes = (NSUInteger)lw[0] * (NSUInteger)lh[0] * sizeof(uint32_t);
   fg->splat0Buf = [fg->device newBufferWithLength:fg->splatBytes options:MTLResourceStorageModePrivate];
   fg->splat1Buf = [fg->device newBufferWithLength:fg->splatBytes options:MTLResourceStorageModePrivate];

   if (!fg->histTex[0] || !fg->histTex[1] || !fg->pacedRealTex[0] || !fg->pacedRealTex[1] ||
       !fg->interpTex || !fg->pyrTex[0][FG_PYR_LEVELS - 1] || !fg->pyrTex[1][FG_PYR_LEVELS - 1] ||
       !fg->flow01[0] || !fg->flow10[0] || !fg->flowTmp[0] ||
       !fg->midFlow0Tex || !fg->midFlow1Tex || !fg->uiConfTex[0] || !fg->uiConfTex[1] ||
       !fg->splat0Buf || !fg->splat1Buf) {
      mac_fg_release_tex(fg);
      return false;
   }
   fg->width = w;
   fg->height = h;
   fg->fmt = fmt;
   fg->curr_idx = 0;
   fg->valid_frames = 0;
   fg->need_ui_clear = true;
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
      fg->pso_feat0     = make_cpso(fg->device, fg->lib, @"fg_pyr_feat0");
      fg->pso_down      = make_cpso(fg->device, fg->lib, @"fg_pyr_down");
      fg->pso_coarse    = make_cpso(fg->device, fg->lib, @"fg_flow_coarse");
      fg->pso_refine    = make_cpso(fg->device, fg->lib, @"fg_flow_refine");
      fg->pso_refine_l0 = make_cpso(fg->device, fg->lib, @"fg_flow_refine_l0");
      fg->pso_smooth    = make_cpso(fg->device, fg->lib, @"fg_flow_smooth");
      fg->pso_scenecut  = make_cpso(fg->device, fg->lib, @"fg_scene_cut");
      fg->pso_splat     = make_cpso(fg->device, fg->lib, @"fg_splat_midflow");
      fg->pso_unpack    = make_cpso(fg->device, fg->lib, @"fg_unpack_midflow");
      fg->pso_ui        = make_cpso(fg->device, fg->lib, @"fg_update_ui");
      fg->pso_synth     = make_cpso(fg->device, fg->lib, @"fg_synth_cs");
      fg->sadBuf = [fg->device newBufferWithLength:16 options:MTLResourceStorageModePrivate];

      if (!fg->pso_feat0 || !fg->pso_down || !fg->pso_coarse || !fg->pso_refine ||
          !fg->pso_refine_l0 || !fg->pso_smooth || !fg->pso_scenecut ||
          !fg->pso_splat || !fg->pso_unpack || !fg->pso_ui || !fg->pso_synth || !fg->sadBuf) {
         [fg->sadBuf release];
         [fg->pso_synth release]; [fg->pso_ui release]; [fg->pso_unpack release];
         [fg->pso_splat release]; [fg->pso_scenecut release]; [fg->pso_smooth release];
         [fg->pso_refine_l0 release]; [fg->pso_refine release];
         [fg->pso_coarse release]; [fg->pso_down release]; [fg->pso_feat0 release];
         [fg->lib release]; [fg->layer release]; [fg->queue release]; [fg->device release];
         free(fg);
         return NULL;
      }

      dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
         DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
      fg->pace_q = dispatch_queue_create("com.nvgpu.mac_fg.pace", attr);
      fprintf(stderr, "[mac-fg] Apple Silicon 6-level FP16 optical-flow + forward-splat 2x FG ENABLED (auto-bypass on DLSS FG)\n");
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
   fg->need_ui_clear = true;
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
      [fg->pso_ui release];
      [fg->pso_unpack release];
      [fg->pso_splat release];
      [fg->pso_scenecut release];
      [fg->pso_smooth release];
      [fg->pso_refine_l0 release];
      [fg->pso_refine release];
      [fg->pso_coarse release];
      [fg->pso_down release];
      [fg->pso_feat0 release];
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
      fg->need_ui_clear = true;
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
         fg->need_ui_clear = true;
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
         fg->need_ui_clear = true;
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
   id<MTLTexture> draw_tex = drawable.texture;
   if (!draw_tex) return NULL;
   uint32_t ci = fg->curr_idx;
   uint32_t pi = ci ^ 1U;

   if (emit_interp) {
      id<MTLBlitCommandEncoder> zenc = [cb blitCommandEncoder];
      [zenc fillBuffer:fg->sadBuf range:NSMakeRange(0, 4) value:0];
      [zenc fillBuffer:fg->splat0Buf range:NSMakeRange(0, fg->splatBytes) value:0];
      [zenc fillBuffer:fg->splat1Buf range:NSMakeRange(0, fg->splatBytes) value:0];
      [zenc endEncoding];
   }

   id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];

   /* 1. Build 6-level FP16 perceptual feature + gradient pyramid for T_n */
   [cenc setTexture:fg->histTex[ci] atIndex:0];
   [cenc setTexture:fg->pyrTex[ci][0] atIndex:1];
   dispatch_2d(cenc, fg->pso_feat0, (uint32_t)fg->pyrTex[ci][0].width, (uint32_t)fg->pyrTex[ci][0].height);
   for (int l = 1; l < FG_PYR_LEVELS; l++) {
      [cenc setTexture:fg->pyrTex[ci][l - 1] atIndex:0];
      [cenc setTexture:fg->pyrTex[ci][l] atIndex:1];
      dispatch_2d(cenc, fg->pso_down, (uint32_t)fg->pyrTex[ci][l].width, (uint32_t)fg->pyrTex[ci][l].height);
   }

   if (fg->need_ui_clear) {
      uint32_t fake_sad[4] = { 1024U * 256U, 0U, 0U, 0U };
      uint32_t one_px = 1U;
      uint32_t lw0 = (uint32_t)fg->uiConfTex[0].width;
      uint32_t lh0 = (uint32_t)fg->uiConfTex[0].height;
      for (int s = 0; s < 2; s++) {
         [cenc setTexture:fg->histTex[ci] atIndex:0];
         [cenc setTexture:fg->histTex[ci] atIndex:1];
         [cenc setTexture:fg->uiConfTex[s ^ 1] atIndex:2];
         [cenc setTexture:fg->uiConfTex[s] atIndex:3];
         [cenc setBytes:fake_sad length:sizeof(fake_sad) atIndex:0];
         [cenc setBytes:&one_px length:sizeof(one_px) atIndex:1];
         dispatch_2d(cenc, fg->pso_ui, lw0, lh0);
      }
      fg->need_ui_clear = false;
   }

   if (emit_interp) {
      const int top = FG_PYR_LEVELS - 1; /* Level 5 = 1/64 res */
      uint32_t w_top = (uint32_t)fg->pyrTex[ci][top].width;
      uint32_t h_top = (uint32_t)fg->pyrTex[ci][top].height;

      /* 2. Coarse bidirectional search at Level 5 (1/64 res, +/-5 px -> +/-320 px) */
      [cenc setTexture:fg->pyrTex[pi][top] atIndex:0];
      [cenc setTexture:fg->pyrTex[ci][top] atIndex:1];
      [cenc setTexture:fg->flowTmp[top] atIndex:2];
      dispatch_2d(cenc, fg->pso_coarse, w_top, h_top);

      [cenc setTexture:fg->flowTmp[top] atIndex:0];
      [cenc setTexture:fg->pyrTex[pi][top] atIndex:1];
      [cenc setTexture:fg->flow01[top] atIndex:2];
      dispatch_2d(cenc, fg->pso_smooth, w_top, h_top);

      [cenc setTexture:fg->pyrTex[ci][top] atIndex:0];
      [cenc setTexture:fg->pyrTex[pi][top] atIndex:1];
      [cenc setTexture:fg->flowTmp[top] atIndex:2];
      dispatch_2d(cenc, fg->pso_coarse, w_top, h_top);

      [cenc setTexture:fg->flowTmp[top] atIndex:0];
      [cenc setTexture:fg->pyrTex[ci][top] atIndex:1];
      [cenc setTexture:fg->flow10[top] atIndex:2];
      dispatch_2d(cenc, fg->pso_smooth, w_top, h_top);

      /* 3. Refine + edge-guided bilateral smooth from Level 4 (1/32) down to Level 0 (1/2) */
      for (int l = top - 1; l >= 0; l--) {
         uint32_t rad = (l >= 2) ? 2U : 1U;
         uint32_t wl = (uint32_t)fg->flow01[l].width;
         uint32_t hl = (uint32_t)fg->flow01[l].height;

         /* Forward: pi -> ci */
         [cenc setTexture:fg->pyrTex[pi][l] atIndex:0];
         [cenc setTexture:fg->pyrTex[ci][l] atIndex:1];
         [cenc setTexture:fg->flow01[l + 1] atIndex:2];
         [cenc setTexture:fg->flowTmp[l] atIndex:3];
         if (l > 0) {
            [cenc setBytes:&rad length:sizeof(rad) atIndex:0];
            dispatch_2d(cenc, fg->pso_refine, wl, hl);
         } else {
            dispatch_2d(cenc, fg->pso_refine_l0, wl, hl);
         }

         [cenc setTexture:fg->flowTmp[l] atIndex:0];
         [cenc setTexture:fg->pyrTex[pi][l] atIndex:1];
         [cenc setTexture:fg->flow01[l] atIndex:2];
         dispatch_2d(cenc, fg->pso_smooth, wl, hl);

         /* Backward: ci -> pi */
         [cenc setTexture:fg->pyrTex[ci][l] atIndex:0];
         [cenc setTexture:fg->pyrTex[pi][l] atIndex:1];
         [cenc setTexture:fg->flow10[l + 1] atIndex:2];
         [cenc setTexture:fg->flowTmp[l] atIndex:3];
         if (l > 0) {
            [cenc setBytes:&rad length:sizeof(rad) atIndex:0];
            dispatch_2d(cenc, fg->pso_refine, wl, hl);
         } else {
            dispatch_2d(cenc, fg->pso_refine_l0, wl, hl);
         }

         [cenc setTexture:fg->flowTmp[l] atIndex:0];
         [cenc setTexture:fg->pyrTex[ci][l] atIndex:1];
         [cenc setTexture:fg->flow10[l] atIndex:2];
         dispatch_2d(cenc, fg->pso_smooth, wl, hl);

         if (l == 3) {
            [cenc setTexture:fg->flow01[3] atIndex:0];
            [cenc setTexture:fg->flow10[3] atIndex:1];
            [cenc setTexture:fg->pyrTex[pi][3] atIndex:2];
            [cenc setTexture:fg->pyrTex[ci][3] atIndex:3];
            [cenc setBuffer:fg->sadBuf offset:0 atIndex:0];
            dispatch_2d(cenc, fg->pso_scenecut, wl, hl);
         }
      }

      uint32_t lw0 = (uint32_t)fg->flow01[0].width;
      uint32_t lh0 = (uint32_t)fg->flow01[0].height;
      uint32_t l3_pixels = (uint32_t)fg->pyrTex[ci][3].width * (uint32_t)fg->pyrTex[ci][3].height;
      uint32_t full_sz[2] = { fg->width, fg->height };

      /* 4. Forward-splat both Level-0 flow fields to midpoint T_{n-0.5} & unpack */
      [cenc setTexture:fg->flow01[0] atIndex:0];
      [cenc setBuffer:fg->splat0Buf offset:0 atIndex:0];
      dispatch_2d(cenc, fg->pso_splat, lw0, lh0);

      [cenc setTexture:fg->flow10[0] atIndex:0];
      [cenc setBuffer:fg->splat1Buf offset:0 atIndex:0];
      dispatch_2d(cenc, fg->pso_splat, lw0, lh0);

      [cenc setBuffer:fg->splat0Buf offset:0 atIndex:0];
      [cenc setBytes:full_sz length:sizeof(full_sz) atIndex:1];
      [cenc setTexture:fg->flow01[0] atIndex:0];
      [cenc setTexture:fg->midFlow0Tex atIndex:1];
      dispatch_2d(cenc, fg->pso_unpack, lw0, lh0);

      [cenc setBuffer:fg->splat1Buf offset:0 atIndex:0];
      [cenc setBytes:full_sz length:sizeof(full_sz) atIndex:1];
      [cenc setTexture:fg->flow10[0] atIndex:0];
      [cenc setTexture:fg->midFlow1Tex atIndex:1];
      dispatch_2d(cenc, fg->pso_unpack, lw0, lh0);

      /* 5. Update persistent multi-frame UI / static-HUD confidence map from full-res frames */
      [cenc setTexture:fg->histTex[pi] atIndex:0];
      [cenc setTexture:fg->histTex[ci] atIndex:1];
      [cenc setTexture:fg->uiConfTex[pi] atIndex:2];
      [cenc setTexture:fg->uiConfTex[ci] atIndex:3];
      [cenc setBuffer:fg->sadBuf offset:0 atIndex:0];
      [cenc setBytes:&l3_pixels length:sizeof(l3_pixels) atIndex:1];
      dispatch_2d(cenc, fg->pso_ui, (uint32_t)fg->uiConfTex[0].width, (uint32_t)fg->uiConfTex[0].height);

      /* 6. Synthesize full-resolution midpoint frame T_{n-0.5} */
      uint32_t params[4] = { fg->width, fg->height, l3_pixels, 0U };
      [cenc setTexture:fg->histTex[pi] atIndex:0];
      [cenc setTexture:fg->histTex[ci] atIndex:1];
      [cenc setTexture:fg->midFlow0Tex atIndex:2];
      [cenc setTexture:fg->midFlow1Tex atIndex:3];
      [cenc setTexture:fg->uiConfTex[ci] atIndex:4];
      [cenc setTexture:fg->interpTex atIndex:5];
      [cenc setBuffer:fg->sadBuf offset:0 atIndex:0];
      [cenc setBytes:params length:sizeof(params) atIndex:1];
      dispatch_2d(cenc, fg->pso_synth, fg->width, fg->height);
   }
   [cenc endEncoding];

   if (!emit_interp) {
      out_fn(user_ctx, (void *)cb, (void *)fg->histTex[ci], (void *)draw_tex);
      return (void *)draw_tex;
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
   out_fn(user_ctx, (void *)cb, (void *)fg->interpTex, (void *)draw_tex);

   if (!want_dump_wait) {
      uint64_t expected_gen = __atomic_load_n(&fg->pace_gen, __ATOMIC_ACQUIRE);
      uint64_t half_dt_ns = (uint64_t)((double)fg->ema_dt_ns * 0.50);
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
            id<MTLTexture> d1_tex = d1.texture;
            if (!d1_tex) return;
            id<MTLCommandBuffer> cb1 = [fg->queue commandBuffer];
            if (!cb1) return;
            out_fn(user_ctx, (void *)cb1, (void *)real_snap, (void *)d1_tex);
            [cb1 presentDrawable:d1];
            [cb1 commit];
         }
      });
   }
   return (void *)draw_tex;
}
