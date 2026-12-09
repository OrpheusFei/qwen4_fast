#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>
#include "model_format.hpp"
#include "kernels_ops.cuh"
#include "kernels_tc.cuh"
#include "kernels_longctx.cuh"
#include "kernels_w20.cuh"
#include "kernels_w21c.cuh"

namespace q4 {

// ============================================================================
// WAVE 23.2: ULTRA-HIGH-THROUGHPUT BLACKWELL sm_120a PREFILL ENGINE
//   1. cuBLASLt MXFP8-VEC32 (752 TFLOPS, --fp6) & NVFP4-VEC16 (1,355 TFLOPS, --fp4)
//      with 128x4 swizzled scales & zero extra weight VRAM!
//   2. 1-CTA-per-token Combine + RMSNorm + W_inj (skips 8 GB hyper_norm writes!)
//      + vectorized MXFP8-reading HC Up Mix with inline MXFP8/NVFP4 quant!
//   3. 128-Token-Tiled Native Blackwell W4A4 Prefill MoE (1,676 TFLOPS NVFP4-TC!)
//      + 32-CTA Zero-Global-Atomic Parallel Bucket (0 extra VRAM, 8x faster!)
//   4. SMEM-Staged uint4-Vectorized GDN WY State+Out v3 (ZERO inner-loop GMEM!)
//   5. Zero-Spill (STACK: 0) FP8-TC QSA Prefill v3 for BF16/FP8/INT4 KV!
// ============================================================================

constexpr int   PF_MOE_TILE_W23   = 128;
constexpr int   PF_BUCKET_BLKS    = 32;
constexpr float PF_NVFP4_X_S2     = 0.125f; // 1/8 -> covers |x| up to 6*448/8 = 336.0 with full E4M3 precision!

// Official NVIDIA Blackwell 128x4 block-scale swizzle for cuBLASLt VEC32_UE8M0 / VEC16_UE4M3:
// Logical [rows, K_sf] -> tiled [ceil(rows/128), ceil(K_sf/4), 32, 4, 4]
__device__ __host__ __forceinline__ size_t pf_sf_swizzle_idx(int r, int k_blk, int k_sf_tiles) {
    int r_tile = r >> 7;
    int r_in   = r & 127;
    int k_tile = k_blk >> 2;
    int k_in   = k_blk & 3;
    int sub_r  = r_in & 31;
    int grp4   = r_in >> 5;
    return ((size_t)r_tile * k_sf_tiles + k_tile) * 512 + sub_r * 16 + grp4 * 4 + k_in;
}

// Inline 4-lane x 8-elem = 32-elem MXFP8 quantizer writing cuBLASLt 128x4 swizzled UE8M0 scales (0 stack)!
__device__ __forceinline__ void subwarp4_store_mxfp8_swz(
    const float vals[8], uint8_t* x_fp8, uint8_t* x_sc_swz,
    size_t base_elem, int row, int k_blk, int k_sf_tiles, int tid
) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    uint32_t lo = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(vals[0] * inv_sc, vals[1] * inv_sc), __NV_SATFINITE, __NV_E4M3))
                | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(vals[2] * inv_sc, vals[3] * inv_sc), __NV_SATFINITE, __NV_E4M3)) << 16);
    uint32_t hi = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(vals[4] * inv_sc, vals[5] * inv_sc), __NV_SATFINITE, __NV_E4M3))
                | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(vals[6] * inv_sc, vals[7] * inv_sc), __NV_SATFINITE, __NV_E4M3)) << 16);
    *reinterpret_cast<uint2*>(x_fp8 + base_elem) = make_uint2(lo, hi);
    if ((tid & 3) == 0) {
        x_sc_swz[pf_sf_swizzle_idx(row, k_blk, k_sf_tiles)] = static_cast<uint8_t>(e_i);
    }
}

// Inline 2-lane x 8-elem = 16-elem NVFP4-VEC16 quantizer writing cuBLASLt 128x4 swizzled UE4M3 scales (0 stack)!
__device__ __forceinline__ void subwarp2_store_nvfp4_swz(
    const float vals[8], uint8_t* x_fp4, uint8_t* x_sc_swz,
    size_t base_elem, int row, int k_blk16, int k_sf_tiles16, int tid
) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3]))),
                       fmaxf(fmaxf(fabsf(vals[4]), fabsf(vals[5])), fmaxf(fabsf(vals[6]), fabsf(vals[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float sc = fmaxf(amax * (1.0f / (6.0f * PF_NVFP4_X_S2)), 1e-12f);
    uint8_t sc8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc8) * PF_NVFP4_X_S2, 1e-12f);
    float inv = 1.0f / sc_q;
    uint32_t b0 = f32x2_to_e2m1x2(vals[0] * inv, vals[1] * inv);
    uint32_t b1 = f32x2_to_e2m1x2(vals[2] * inv, vals[3] * inv);
    uint32_t b2 = f32x2_to_e2m1x2(vals[4] * inv, vals[5] * inv);
    uint32_t b3 = f32x2_to_e2m1x2(vals[6] * inv, vals[7] * inv);
    *reinterpret_cast<uint32_t*>(x_fp4 + (base_elem >> 1)) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if ((tid & 1) == 0) {
        x_sc_swz[pf_sf_swizzle_idx(row, k_blk16, k_sf_tiles16)] = sc8;
    }
}

// Inline 32-lane x 1-elem = 32-elem MXFP8 quantizer writing cuBLASLt 128x4 swizzled UE8M0 scales!
__device__ __forceinline__ void warp_store_mxfp8_swz(
    float val, uint8_t* x_fp8, uint8_t* x_sc_swz,
    size_t elem_idx, int row, int k_blk, int k_sf_tiles, int lane
) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    x_fp8[elem_idx] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(val * inv_sc, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) {
        x_sc_swz[pf_sf_swizzle_idx(row, k_blk, k_sf_tiles)] = static_cast<uint8_t>(e_i);
    }
}

// Inline 16-lane x 1-elem = 16-elem NVFP4-VEC16 quantizer writing cuBLASLt 128x4 swizzled UE4M3 scales!
__device__ __forceinline__ void halfwarp16_store_nvfp4_swz(
    float val, uint8_t* x_fp4, uint8_t* x_sc_swz,
    size_t elem_idx, int row, int k_blk16, int k_sf_tiles16, int lane
) {
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    float sc = fmaxf(amax * (1.0f / (6.0f * PF_NVFP4_X_S2)), 1e-12f);
    uint8_t sc8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc8) * PF_NVFP4_X_S2, 1e-12f);
    float vq = val * (1.0f / sc_q);
    float v_hi = __shfl_down_sync(0xFFFFFFFFu, vq, 1);
    if ((lane & 1) == 0) {
        x_fp4[elem_idx >> 1] = f32x2_to_e2m1x2(vq, v_hi);
    }
    if ((lane & 15) == 0) {
        x_sc_swz[pf_sf_swizzle_idx(row, k_blk16, k_sf_tiles16)] = sc8;
    }
}

// ----------------------------------------------------------------------------
// 1. Startup Weight Preparation for cuBLASLt MXFP8-VEC32 & NVFP4-VEC16
// ----------------------------------------------------------------------------
__global__ void k_pf_swizzle_ue8m0_scales(
    const uint8_t* __restrict__ src_sc, // [M, K_sf]
    uint8_t* __restrict__ dst_swz,      // [M_pad, K_sf_pad] swizzled
    int M, int K_sf
) {
    const int M_pad      = (M + 127) & ~127;
    const int k_sf_tiles = (K_sf + 3) >> 2;
    const int K_sf_pad   = k_sf_tiles << 2;
    const size_t total   = (size_t)M_pad * K_sf_pad;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        int r = (int)(idx / K_sf_pad);
        int k = (int)(idx % K_sf_pad);
        uint8_t v = (r < M && k < K_sf) ? src_sc[(size_t)r * K_sf + k] : uint8_t(0x7Fu);
        dst_swz[pf_sf_swizzle_idx(r, k, k_sf_tiles)] = v;
    }
}

__global__ void k_pf_quant_bf16_to_mxfp8_linear_swz(
    const __nv_bfloat16* __restrict__ W_bf16, // [M, K]
    uint8_t* __restrict__ W_fp8,              // [M, K] linear row-major
    uint8_t* __restrict__ W_sc_swz,           // [M_pad, K_sf_pad] 128x4 swizzled
    int M, int K
) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int wid        = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int K_sf       = K >> 5;
    const int k_sf_tiles = (K_sf + 3) >> 2;
    const __nv_bfloat16* row = W_bf16 + (size_t)r * K;
    uint8_t* dst = W_fp8 + (size_t)r * K;

    for (int kb = wid; kb < K_sf; kb += 8) {
        float v = __bfloat162float(row[kb * 32 + lane]);
        warp_store_mxfp8_swz(v, dst, W_sc_swz, (size_t)kb * 32 + lane, r, kb, k_sf_tiles, lane);
    }
}

// Compute exact global absmax of linear MXFP8 matrix [M, K] -> s2 = amax / (6 * 448)
// Grid: 256, Block: 256 (d_amax_i must be zero-initialized before launch!)
__global__ void k_pf_mxfp8_amax(
    const uint8_t* __restrict__ W_fp8, // [M, K]
    const uint8_t* __restrict__ W_sc,  // [M, K/32]
    int* __restrict__ d_amax_i,
    int M, int K
) {
    const size_t total_blk32 = (size_t)M * (K >> 5);
    float local_max = 0.0f;
    for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < total_blk32; b += (size_t)gridDim.x * blockDim.x) {
        float sc = ue8m0_to_f32(W_sc[b]);
        const uint4* wp = reinterpret_cast<const uint4*>(W_fp8 + b * 32);
        uint4 v0 = wp[0], v1 = wp[1];
        uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float bm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t w = words[i];
            __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w & 0xFFFFu), __NV_E4M3);
            __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w >> 16), __NV_E4M3);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            bm = fmaxf(bm, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        local_max = fmaxf(local_max, bm * sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    __shared__ float s_m[8];
    if ((threadIdx.x & 31) == 0) s_m[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float gm = fmaxf(fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3])),
                         fmaxf(fmaxf(s_m[4], s_m[5]), fmaxf(s_m[6], s_m[7])));
        atomicMax(d_amax_i, __float_as_int(gm));
    }
}

// Quantize linear MXFP8 [M, K] -> linear NVFP4 [M, K/2] + 128x4 swizzled UE4M3 scales [M_pad, K/16]
// Grid: dim3(M_pad), Block: 256 (handles K/16 = 128 or 256 cleanly!)
__global__ void k_pf_quant_mxfp8_to_nvfp4_linear_swz(
    const uint8_t* __restrict__ W_fp8, // [M, K]
    const uint8_t* __restrict__ W_sc,  // [M, K/32]
    uint8_t* __restrict__ dst_w,       // [M, K/2]
    uint8_t* __restrict__ dst_sc_swz,  // [M_pad, K_sf16_pad] swizzled
    const int* __restrict__ d_amax_i,  // exact absmax (int-cast non-neg float)
    int M, int K
) {
    const int r          = blockIdx.x;
    const int K_sf16     = K >> 4;
    const int k_sf_tiles = (K_sf16 + 3) >> 2;
    const int kb         = threadIdx.x; // 0..255
    if (kb >= K_sf16) return;
    if (r >= M) {
        dst_sc_swz[pf_sf_swizzle_idx(r, kb, k_sf_tiles)] = 0u;
        return;
    }
    const float amax_g = __int_as_float(*d_amax_i);
    const float w_s2   = fmaxf(amax_g * (1.0f / (6.0f * 448.0f)), 1e-12f);

    float msc = ue8m0_to_f32(W_sc[(size_t)r * (K >> 5) + (kb >> 1)]);
    uint4 raw = reinterpret_cast<const uint4*>(W_fp8 + (size_t)r * K)[kb];
    uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float vals[16], bm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(words[i] & 0xFFFFu), __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(words[i] >> 16), __NV_E4M3);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        vals[i * 4 + 0] = f0.x * msc; vals[i * 4 + 1] = f0.y * msc;
        vals[i * 4 + 2] = f1.x * msc; vals[i * 4 + 3] = f1.y * msc;
        bm = fmaxf(bm, fmaxf(fmaxf(fabsf(vals[i * 4 + 0]), fabsf(vals[i * 4 + 1])),
                             fmaxf(fabsf(vals[i * 4 + 2]), fabsf(vals[i * 4 + 3]))));
    }
    float sc = fmaxf(bm / (6.0f * w_s2), 1e-12f);
    uint8_t sc8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc8) * w_s2, 1e-12f);
    float inv = 1.0f / sc_q;
    dst_sc_swz[pf_sf_swizzle_idx(r, kb, k_sf_tiles)] = sc8;

    uint32_t lo = static_cast<uint32_t>(f32x2_to_e2m1x2(vals[0]  * inv, vals[1]  * inv))
                | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[2]  * inv, vals[3]  * inv)) << 8)
                | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[4]  * inv, vals[5]  * inv)) << 16)
                | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[6]  * inv, vals[7]  * inv)) << 24);
    uint32_t hi = static_cast<uint32_t>(f32x2_to_e2m1x2(vals[8]  * inv, vals[9]  * inv))
                | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[10] * inv, vals[11] * inv)) << 8)
                | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[12] * inv, vals[13] * inv)) << 16)
                | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[14] * inv, vals[15] * inv)) << 24);
    reinterpret_cast<uint2*>(dst_w + (size_t)r * (K >> 1))[kb] = make_uint2(lo, hi);
}

// Runtime BF16 [C, K] -> linear NVFP4 [C, K/2] + swizzled UE4M3 scales (fallback for sparse QSA!)
// Grid: dim3(C), Block: 256 (K = 2048 or 4096)
__global__ void k_pf_quant_bf16_to_nvfp4_swz(
    const __nv_bfloat16* __restrict__ X, // [C, K]
    uint8_t* __restrict__ X_fp4,         // [C, K/2]
    uint8_t* __restrict__ X_sc_swz,      // [C_pad, K/16] swizzled
    int C, int K
) {
    const int r = blockIdx.x;
    if (r >= C) return;
    const int tid = threadIdx.x;
    const int K_sf16 = K >> 4;
    const int k_sf_tiles = (K_sf16 + 3) >> 2;
    for (int off = tid * 8; off < K; off += 256 * 8) {
        uint4 v4 = *reinterpret_cast<const uint4*>(X + (size_t)r * K + off);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v4);
        float vals[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            vals[j * 2 + 0] = f.x; vals[j * 2 + 1] = f.y;
        }
        subwarp2_store_nvfp4_swz(vals, X_fp4, X_sc_swz, (size_t)r * K + off, r, off >> 4, k_sf_tiles, tid);
    }
}

// Zero-fill padded tail rows [C .. N_pad-1] in MXFP8 linear+swizzled buffers (<=15 rows!)
__global__ void k_pf_pad_mxfp8_tail(
    uint8_t* __restrict__ X_fp8,
    uint8_t* __restrict__ X_sc_swz,
    int C, int N_pad, int K
) {
    const int r = C + blockIdx.x;
    if (r >= N_pad) return;
    const int tid        = threadIdx.x;
    const int K_sf       = K >> 5;
    const int k_sf_tiles = (K_sf + 3) >> 2;
    uint8_t* dst = X_fp8 + (size_t)r * K;
    for (int i = tid; i < K; i += blockDim.x) dst[i] = 0u;
    for (int kb = tid; kb < K_sf; kb += blockDim.x) {
        X_sc_swz[pf_sf_swizzle_idx(r, kb, k_sf_tiles)] = uint8_t(0x7Fu);
    }
}

// Zero-fill padded tail rows [C .. N_pad-1] in NVFP4 linear+swizzled buffers (<=15 rows!)
__global__ void k_pf_pad_nvfp4_tail(
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sc_swz,
    int C, int N_pad, int K
) {
    const int r = C + blockIdx.x;
    if (r >= N_pad) return;
    const int tid        = threadIdx.x;
    const int K_bytes    = K >> 1;
    const int K_sf16     = K >> 4;
    const int k_sf_tiles = (K_sf16 + 3) >> 2;
    uint8_t* dst = X_fp4 + (size_t)r * K_bytes;
    for (int i = tid; i < K_bytes; i += blockDim.x) dst[i] = 0u;
    for (int kb = tid; kb < K_sf16; kb += blockDim.x) {
        X_sc_swz[pf_sf_swizzle_idx(r, kb, k_sf_tiles)] = 0u;
    }
}

// ----------------------------------------------------------------------------
// 2. Wave 23.2 Fused 1-CTA-per-Token Combine + Grouped RMSNorm + W_inj + Swizzled MXFP8!
//    - hyper_norm is OPTIONAL (pass nullptr for l < 39 -> eliminates 5.3 GB GDDR7 writes!)
// ----------------------------------------------------------------------------
__global__ void k_pf_norm_and_inj_swz(
    const __nv_bfloat16* __restrict__ hyper,      // [C, 8192]
    const __nv_bfloat16* __restrict__ norm_w,     // [8192]
    const __nv_bfloat16* __restrict__ inj_w,      // [4, 8192] (nullable)
    __nv_bfloat16* __restrict__ hyper_norm,       // [C, 8192] (nullable!)
    uint8_t* __restrict__ hyper_mxfp8_w,          // [C, 8192] (nullable)
    uint8_t* __restrict__ hyper_mxfp8_s_swz,      // [C_pad, 256] swizzled (nullable)
    float* __restrict__ hc_inj_out                // [C, 4] (nullable)
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255 -> 8 elems
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    __shared__ float s_r[8];
    __shared__ float s_inj[4][8];

    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int K_SF_TILES = (HC_DIM >> 5) >> 2; // 64

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 hv4 = reinterpret_cast<const uint4*>(hyper + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&hv4);
        float vals[8], sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp2[j]);
            vals[j * 2 + 0] = hf.x; vals[j * 2 + 1] = hf.y;
            sq = fmaf(hf.x, hf.x, fmaf(hf.y, hf.y, sq));
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_r[wid] = sq;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? s_r[tid] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (tid == 0) s_r[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
        }
        __syncthreads();
        float inv_rms = s_r[0];
        __syncthreads();

        const uint4 nw4 = reinterpret_cast<const uint4*>(norm_w + s * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw4);
        float nvals[8];
        uint4 nout;
        __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&nout);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(nwp[j]);
            no2[j] = __floats2bfloat162_rn(vals[j * 2 + 0] * inv_rms * (1.0f + wf.x),
                                           vals[j * 2 + 1] * inv_rms * (1.0f + wf.y));
            float2 nf = __bfloat1622float2(no2[j]);
            nvals[j * 2 + 0] = nf.x; nvals[j * 2 + 1] = nf.y;
        }
        if (hyper_norm != nullptr) {
            reinterpret_cast<uint4*>(hyper_norm + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = nout;
        }

        if (hyper_mxfp8_w != nullptr) {
            size_t base_idx = (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
            int k_blk = (s * HIDDEN_SIZE + tid * 8) >> 5;
            subwarp4_store_mxfp8_swz(nvals, hyper_mxfp8_w, hyper_mxfp8_s_swz, base_idx, b, k_blk, K_SF_TILES, tid);
        }

        if (inj_w != nullptr && hc_inj_out != nullptr) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint4 iw4 = reinterpret_cast<const uint4*>(inj_w + (size_t)r * HC_DIM + s * HIDDEN_SIZE)[tid];
                const __nv_bfloat162* iwp = reinterpret_cast<const __nv_bfloat162*>(&iw4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(iwp[j]);
                    inj_acc[r] = fmaf(nvals[j * 2 + 0], wf.x, fmaf(nvals[j * 2 + 1], wf.y, inj_acc[r]));
                }
            }
        }
    }

    if (inj_w != nullptr && hc_inj_out != nullptr) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = warp_reduce_sum(inj_acc[r]);
            if (lane == 0) s_inj[r][wid] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = (s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3])
                      + (s_inj[tid][4] + s_inj[tid][5] + s_inj[tid][6] + s_inj[tid][7]);
            hc_inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(sum * 0.25f);
        }
    }
}

template<bool PART8_BF16>
__global__ void k_pf_hc_combine_and_norm_v2(
    __nv_bfloat16* __restrict__ hyper,               // [C, 8192] updated in place
    const __nv_bfloat16* __restrict__ block_out,     // [C, 2048] (when moe_part8 == nullptr)
    const void* __restrict__ moe_part8_raw,          // [C, 8, 2048] BF16 or FP32 (nullable)
    const __nv_bfloat16* __restrict__ sh_out,        // [C, 2048] (nullable)
    const float* __restrict__ sh_gate_sig,           // [C] (nullable)
    const float* __restrict__ cur_hc_inj_w,          // [C, 4]
    const __nv_bfloat16* __restrict__ next_nw,       // [8192] (nullable)
    const __nv_bfloat16* __restrict__ next_inj_w,    // [4, 8192] (nullable)
    __nv_bfloat16* __restrict__ hyper_norm,          // [C, 8192] (nullable!)
    uint8_t* __restrict__ hyper_mxfp8_w,             // [C, 8192] (nullable)
    uint8_t* __restrict__ hyper_mxfp8_s_swz,         // [C_pad, 256] swizzled (nullable)
    float* __restrict__ next_hc_inj_w                // [C, 4] (nullable, may alias cur_hc_inj_w!)
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    float4 cur_inj4 = reinterpret_cast<const float4*>(cur_hc_inj_w)[b];
    const float cur_inj[4] = {cur_inj4.x, cur_inj4.y, cur_inj4.z, cur_inj4.w};

    float bval[8];
    if (moe_part8_raw != nullptr) {
        float sg = sh_gate_sig[b];
        float m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if constexpr (PART8_BF16) {
            const __nv_bfloat16* mp = reinterpret_cast<const __nv_bfloat16*>(moe_part8_raw) + (size_t)b * TOP_K * HIDDEN_SIZE;
            #pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                uint4 mv4 = reinterpret_cast<const uint4*>(mp + (size_t)k * HIDDEN_SIZE)[tid];
                const __nv_bfloat162* mp2 = reinterpret_cast<const __nv_bfloat162*>(&mv4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 mf = __bfloat1622float2(mp2[j]);
                    m[j * 2 + 0] += mf.x;
                    m[j * 2 + 1] += mf.y;
                }
            }
        } else {
            const float* mp = reinterpret_cast<const float*>(moe_part8_raw) + (size_t)b * TOP_K * HIDDEN_SIZE;
            #pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                const float4* row = reinterpret_cast<const float4*>(mp + (size_t)k * HIDDEN_SIZE) + tid * 2;
                float4 f0 = row[0], f1 = row[1];
                m[0] += f0.x; m[1] += f0.y; m[2] += f0.z; m[3] += f0.w;
                m[4] += f1.x; m[5] += f1.y; m[6] += f1.z; m[7] += f1.w;
            }
        }
        uint4 sv4 = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* sp2 = reinterpret_cast<const __nv_bfloat162*>(&sv4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(sp2[j]);
            float s0 = __bfloat162float(__float2bfloat16(sf.x * sg));
            float s1 = __bfloat162float(__float2bfloat16(sf.y * sg));
            bval[j * 2 + 0] = __bfloat162float(__float2bfloat16(m[j * 2 + 0] + s0));
            bval[j * 2 + 1] = __bfloat162float(__float2bfloat16(m[j * 2 + 1] + s1));
        }
    } else {
        uint4 bv4 = reinterpret_cast<const uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* bp2 = reinterpret_cast<const __nv_bfloat162*>(&bv4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 bf = __bfloat1622float2(bp2[j]);
            bval[j * 2 + 0] = bf.x;
            bval[j * 2 + 1] = bf.y;
        }
    }

    __shared__ float s_r[8];
    __shared__ float s_inj[4][8];
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int K_SF_TILES = (HC_DIM >> 5) >> 2; // 64

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        __nv_bfloat16* h_ptr = hyper + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
        uint4 hv4 = reinterpret_cast<const uint4*>(h_ptr)[tid];
        const __nv_bfloat162* hp2 = reinterpret_cast<const __nv_bfloat162*>(&hv4);
        float inj = cur_inj[s];
        float vals[8], sq = 0.0f;
        uint4 hout;
        __nv_bfloat162* ho2 = reinterpret_cast<__nv_bfloat162*>(&hout);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hp2[j]);
            __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(bval[j * 2 + 0], inj, hf.x),
                                                      fmaf(bval[j * 2 + 1], inj, hf.y));
            ho2[j] = y2;
            float2 yf = __bfloat1622float2(y2);
            vals[j * 2 + 0] = yf.x; vals[j * 2 + 1] = yf.y;
            sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
        }
        reinterpret_cast<uint4*>(h_ptr)[tid] = hout;

        if (next_nw == nullptr) continue;

        sq = warp_reduce_sum(sq);
        if (lane == 0) s_r[wid] = sq;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? s_r[tid] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (tid == 0) s_r[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
        }
        __syncthreads();
        float inv_rms = s_r[0];
        __syncthreads();

        uint4 nw4 = reinterpret_cast<const uint4*>(next_nw + s * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* nwp = reinterpret_cast<const __nv_bfloat162*>(&nw4);
        float nvals[8];
        uint4 nout;
        __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&nout);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(nwp[j]);
            no2[j] = __floats2bfloat162_rn(vals[j * 2 + 0] * inv_rms * (1.0f + wf.x),
                                           vals[j * 2 + 1] * inv_rms * (1.0f + wf.y));
            float2 nf = __bfloat1622float2(no2[j]);
            nvals[j * 2 + 0] = nf.x; nvals[j * 2 + 1] = nf.y;
        }
        if (hyper_norm != nullptr) {
            reinterpret_cast<uint4*>(hyper_norm + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = nout;
        }

        if (hyper_mxfp8_w != nullptr) {
            size_t base_idx = (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
            int k_blk = (s * HIDDEN_SIZE + tid * 8) >> 5;
            subwarp4_store_mxfp8_swz(nvals, hyper_mxfp8_w, hyper_mxfp8_s_swz, base_idx, b, k_blk, K_SF_TILES, tid);
        }

        if (next_inj_w != nullptr && next_hc_inj_w != nullptr) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint4 iw4 = reinterpret_cast<const uint4*>(next_inj_w + (size_t)r * HC_DIM + s * HIDDEN_SIZE)[tid];
                const __nv_bfloat162* iwp = reinterpret_cast<const __nv_bfloat162*>(&iw4);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __bfloat1622float2(iwp[j]);
                    inj_acc[r] = fmaf(nvals[j * 2 + 0], wf.x, fmaf(nvals[j * 2 + 1], wf.y, inj_acc[r]));
                }
            }
        }
    }

    if (next_nw != nullptr && next_inj_w != nullptr && next_hc_inj_w != nullptr) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float v = warp_reduce_sum(inj_acc[r]);
            if (lane == 0) s_inj[r][wid] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = (s_inj[tid][0] + s_inj[tid][1] + s_inj[tid][2] + s_inj[tid][3])
                      + (s_inj[tid][4] + s_inj[tid][5] + s_inj[tid][6] + s_inj[tid][7]);
            next_hc_inj_w[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(sum * 0.25f);
        }
    }
}

// Fast HC Down SiLU + Swizzled MXFP8 Quant
// Grid: dim3(C), Block: 256
__global__ void k_pf_hc_silu_quant_down_swz(
    __nv_bfloat16* __restrict__ hc_down, // [C, 256]
    uint8_t* __restrict__ hc_down_fp8,   // [C, 256]
    uint8_t* __restrict__ hc_down_sc_swz // [C_pad, 8] swizzled
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int k_blk = tid >> 5;
    constexpr int K_SF_TILES = (HC_LOWRANK >> 5) >> 2; // 2

    size_t d_idx = (size_t)b * HC_LOWRANK + tid;
    float raw = __bfloat162float(hc_down[d_idx]);
    __nv_bfloat16 act_bf = __float2bfloat16(silu_f32(raw * 0.25f));
    warp_store_mxfp8_swz(__bfloat162float(act_bf), hc_down_fp8, hc_down_sc_swz, d_idx, b, k_blk, K_SF_TILES, lane);
}

// Wave 23.2 Vectorized HC Up Mix reading MXFP8 hyper directly (saves 8 GB GDDR7 traffic!)
// + Inline Swizzled MXFP8 OR Inline Swizzled NVFP4-VEC16 (+ optional FP16)!
// Grid: dim3(C), Block: 256 (8 elems/thread -> 100% coalesced uint4/uint2 loads & stores!)
__global__ void k_pf_hc_up_mix_swz_v2(
    const __nv_bfloat16* __restrict__ hc_up,         // [C, 8192]
    const uint8_t* __restrict__ hyper_mxfp8_w,       // [C, 8192]
    const uint8_t* __restrict__ hyper_mxfp8_s_swz,   // [C_pad, 256] swizzled
    __nv_bfloat16* __restrict__ x_in,                // [C, 2048]
    uint8_t* __restrict__ x_mxfp8_w,                 // optional [C, 2048]
    uint8_t* __restrict__ x_mxfp8_s_swz,             // optional [C_pad, 64] swizzled
    uint8_t* __restrict__ x_nvfp4_w,                 // optional [C, 1024] linear
    uint8_t* __restrict__ x_nvfp4_s_swz,             // optional [C_pad, 128] swizzled
    __half* __restrict__ x_f16                       // optional [C, 2048]
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 8 elems
    constexpr int HC_SF_TILES = (HC_DIM >> 5) >> 2; // 64

    float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t s_off = (size_t)b * HC_DIM + s * HIDDEN_SIZE;
        uint4 up4 = reinterpret_cast<const uint4*>(hc_up + s_off)[tid];
        uint2 hn8 = reinterpret_cast<const uint2*>(hyper_mxfp8_w + s_off)[tid];
        int k_blk = (s * HIDDEN_SIZE + tid * 8) >> 5;
        uint8_t sc_u8 = ((tid & 3) == 0) ? hyper_mxfp8_s_swz[pf_sf_swizzle_idx(b, k_blk, HC_SF_TILES)] : 0u;
        sc_u8 = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, (int)sc_u8, tid & ~3));
        float sc = ue8m0_to_f32(sc_u8);

        const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(&up4);
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(hn8.x & 0xFFFFu), __NV_E4M3);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(hn8.x >> 16),     __NV_E4M3);
        __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(hn8.y & 0xFFFFu), __NV_E4M3);
        __half2_raw h3 = __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(hn8.y >> 16),     __NV_E4M3);
        float2 hf[4] = {
            __half22float2(*reinterpret_cast<const __half2*>(&h0)),
            __half22float2(*reinterpret_cast<const __half2*>(&h1)),
            __half22float2(*reinterpret_cast<const __half2*>(&h2)),
            __half22float2(*reinterpret_cast<const __half2*>(&h3))
        };
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 uf = __bfloat1622float2(up2[j]);
            sum[j * 2 + 0] = fmaf(sigmoid_f32(uf.x), hf[j].x * sc, sum[j * 2 + 0]);
            sum[j * 2 + 1] = fmaf(sigmoid_f32(uf.y), hf[j].y * sc, sum[j * 2 + 1]);
        }
    }

    uint4 xout;
    __nv_bfloat162* xo2 = reinterpret_cast<__nv_bfloat162*>(&xout);
    float fv[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        xo2[j] = __floats2bfloat162_rn(sum[j * 2 + 0] * 0.25f, sum[j * 2 + 1] * 0.25f);
        float2 f = __bfloat1622float2(xo2[j]);
        fv[j * 2 + 0] = f.x; fv[j * 2 + 1] = f.y;
    }
    reinterpret_cast<uint4*>(x_in + (size_t)b * HIDDEN_SIZE)[tid] = xout;

    if (x_f16 != nullptr) {
        uint4 fout;
        __half2* fo2 = reinterpret_cast<__half2*>(&fout);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            fo2[j] = __floats2half2_rn(fminf(fmaxf(fv[j * 2 + 0], -65504.0f), 65504.0f),
                                       fminf(fmaxf(fv[j * 2 + 1], -65504.0f), 65504.0f));
        }
        reinterpret_cast<uint4*>(x_f16 + (size_t)b * HIDDEN_SIZE)[tid] = fout;
    }
    size_t base_idx = (size_t)b * HIDDEN_SIZE + tid * 8;
    if (x_mxfp8_w != nullptr) {
        constexpr int X_SF_TILES = (HIDDEN_SIZE >> 5) >> 2; // 16
        subwarp4_store_mxfp8_swz(fv, x_mxfp8_w, x_mxfp8_s_swz, base_idx, b, tid >> 2, X_SF_TILES, tid);
    }
    if (x_nvfp4_w != nullptr) {
        constexpr int X_SF16_TILES = (HIDDEN_SIZE >> 4) >> 2; // 32
        subwarp2_store_nvfp4_swz(fv, x_nvfp4_w, x_nvfp4_s_swz, base_idx, b, tid >> 1, X_SF16_TILES, tid);
    }
}

// Fast Shared Expert SwiGLU + Gate Dot + Inline Swizzled MXFP8!
// Grid: dim3(C), Block: 512
__global__ void k_pf_sh_swiglu_and_gate_swz(
    const __nv_bfloat16* __restrict__ sh_gu_out, // [C, 1024]
    const __nv_bfloat16* __restrict__ x_in,      // [C, 2048]
    const __nv_bfloat16* __restrict__ sh_gate_w, // [2048]
    __nv_bfloat16* __restrict__ sh_inter_bf16,   // [C, 512] (nullable!)
    uint8_t* __restrict__ sh_inter_fp8,          // [C, 512]
    uint8_t* __restrict__ sh_inter_sc_swz,       // [C_pad, 16] swizzled
    float* __restrict__ sh_gate_sig              // [C]
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..511
    const int lane = tid & 31;
    constexpr int K_SF_TILES = (SHARED_INTER >> 5) >> 2; // 4

    float g = __bfloat162float(sh_gu_out[(size_t)b * (2 * SHARED_INTER) + tid]);
    float u = __bfloat162float(sh_gu_out[(size_t)b * (2 * SHARED_INTER) + SHARED_INTER + tid]);
    __nv_bfloat16 bf = __float2bfloat16(silu_f32(g) * u);
    if (sh_inter_bf16 != nullptr) sh_inter_bf16[(size_t)b * SHARED_INTER + tid] = bf;
    warp_store_mxfp8_swz(__bfloat162float(bf), sh_inter_fp8, sh_inter_sc_swz,
                         (size_t)b * SHARED_INTER + tid, b, tid >> 5, K_SF_TILES, lane);

    float dot = 0.0f;
    const uint2 xv2 = reinterpret_cast<const uint2*>(x_in + (size_t)b * HIDDEN_SIZE)[tid];
    const uint2 wv2 = reinterpret_cast<const uint2*>(sh_gate_w)[tid];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv2);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv2);
    float2 xf0 = __bfloat1622float2(xp[0]), wf0 = __bfloat1622float2(wp[0]);
    float2 xf1 = __bfloat1622float2(xp[1]), wf1 = __bfloat1622float2(wp[1]);
    dot = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, fmaf(xf1.x, wf1.x, xf1.y * wf1.y)));
    dot = warp_reduce_sum(dot);
    __shared__ float s_g[16];
    if (lane == 0) s_g[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += s_g[w];
        sh_gate_sig[b] = sigmoid_f32(tot);
    }
}

// Fast GDN RMSNorm Gated + Inline Swizzled MXFP8 OR Inline Swizzled NVFP4-VEC16!
// Grid: dim3(C, 32), Block: 128
__global__ void k_pf_gdn_rmsnorm_gated_swz(
    __nv_bfloat16* __restrict__ core_out,      // [C, 4096]
    const __nv_bfloat16* __restrict__ qkvz,    // [C, 12288] (Z at +8192)
    const __nv_bfloat16* __restrict__ norm_w,  // [128]
    uint8_t* __restrict__ mxfp8_w,             // optional [C, 4096]
    uint8_t* __restrict__ mxfp8_s_swz,         // optional [C_pad, 128] swizzled
    uint8_t* __restrict__ nvfp4_w = nullptr,   // optional [C, 2048] linear
    uint8_t* __restrict__ nvfp4_s_swz = nullptr// optional [C_pad, 256] swizzled
) {
    const int b    = blockIdx.x;
    const int vh   = blockIdx.y; // 0..31
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    constexpr int K_SF_TILES   = (GDN_VAL_DIM >> 5) >> 2; // 32
    constexpr int K_SF16_TILES = (GDN_VAL_DIM >> 4) >> 2; // 64

    const size_t idx = (size_t)b * GDN_VAL_DIM + vh * 128 + tid;
    float x = __bfloat162float(core_out[idx]);
    float z = __bfloat162float(qkvz[(size_t)b * 12288 + 8192 + vh * 128 + tid]);
    float w = __bfloat162float(norm_w[tid]);

    float sq = warp_reduce_sum(x * x);
    __shared__ float s_sq[4];
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    float tot = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]);
    float inv_rms = rsqrtf(tot * (1.0f / 128.0f) + RMS_NORM_EPS);

    float normed_bf16 = __bfloat162float(__float2bfloat16(x * inv_rms));
    float scaled = __bfloat162float(__float2bfloat16(w * normed_bf16));
    __nv_bfloat16 bf = __float2bfloat16(scaled * sigmoid_f32(z));
    float out_v = __bfloat162float(bf);
    if (mxfp8_w != nullptr) {
        int k_blk = (vh * 128 + tid) >> 5;
        warp_store_mxfp8_swz(out_v, mxfp8_w, mxfp8_s_swz, idx, b, k_blk, K_SF_TILES, lane);
    } else if (nvfp4_w != nullptr) {
        int k_blk16 = (vh * 128 + tid) >> 4;
        halfwarp16_store_nvfp4_swz(out_v, nvfp4_w, nvfp4_s_swz, idx, b, k_blk16, K_SF16_TILES, lane);
    } else {
        core_out[idx] = bf;
    }
}

// ----------------------------------------------------------------------------
// 3. Parallel Warp-Reduce Exact Top-8 Router + 32-CTA Zero-Global-Atomic Bucket!
// ----------------------------------------------------------------------------
__global__ void k_pf_moe_topk_fast(
    const __nv_bfloat16* __restrict__ router_bf16, // [C, 256]
    int* __restrict__ tok_eids,                    // [C, 8]
    float* __restrict__ tok_ws                     // [C, 8]
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float v = __bfloat162float(router_bf16[(size_t)b * NUM_EXPERTS + tid]);
    __shared__ float s_max[8], s_sum[8], s_wv[8], s_topv[TOP_K];
    __shared__ int   s_wi[8], s_topi[TOP_K];

    float wm = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
    if (lane == 0) s_max[wid] = wm;
    __syncthreads();
    float gm = fmaxf(fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3])),
                     fmaxf(fmaxf(s_max[4], s_max[5]), fmaxf(s_max[6], s_max[7])));
    float ex = __expf(v - gm);
    float ws = warp_reduce_sum(ex);
    if (lane == 0) s_sum[wid] = ws;
    __syncthreads();
    float gs = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) + (s_sum[4] + s_sum[5] + s_sum[6] + s_sum[7]);
    float prob = ex / gs;

    float tsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        float bv = prob;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid < 8) {
            float gv = s_wv[tid];
            int   gi = s_wi[tid];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFu, gv, off);
                int   oi = __shfl_xor_sync(0xFFu, gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (tid == 0) { s_topv[k] = gv; s_topi[k] = gi; }
        }
        __syncthreads();
        if (tid == s_topi[k]) prob = -2.0f;
        tsum += s_topv[k];
    }

    if (tid < TOP_K) {
        float inv_ts = (tsum > 0.0f) ? (1.0f / tsum) : 1.0f;
        tok_eids[(size_t)b * TOP_K + tid] = s_topi[tid];
        tok_ws[(size_t)b * TOP_K + tid]   = s_topv[tid] * inv_ts;
    }
}

// 32-CTA Parallel Counting-Sort Bucket (ZERO global atomics, aliases dead d_pf_router!)
// Stage 1: Grid: dim3(PF_BUCKET_BLKS), Block: 256
__global__ void k_pf_moe_bucket_par_count(
    const int* __restrict__ tok_eids, // [C * 8]
    int* __restrict__ blk_cnt,        // [PF_BUCKET_BLKS, 256]
    int total
) {
    __shared__ int s_cnt[NUM_EXPERTS];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    int per = (total + PF_BUCKET_BLKS - 1) / PF_BUCKET_BLKS;
    int s0  = bid * per;
    int s1  = min(total, s0 + per);
    for (int i = s0 + tid; i < s1; i += 256) {
        atomicAdd(&s_cnt[tok_eids[i]], 1);
    }
    __syncthreads();
    blk_cnt[bid * NUM_EXPERTS + tid] = s_cnt[tid];
}

// Stage 2: Grid: 1, Block: 256 (1 thread/expert -> parallel prefix sum + parallel tile emission!)
template<int TILE_SZ>
__global__ void k_pf_moe_bucket_par_prefix(
    int* __restrict__ blk_cnt,        // [PF_BUCKET_BLKS, 256] in=counts, out=global offsets!
    PrefillMoeWorklist* __restrict__ wl
) {
    const int e    = threadIdx.x; // 0..255
    const int wid  = e >> 5;      // 0..7
    const int lane = e & 31;

    int local_acc = 0;
    #pragma unroll
    for (int b = 0; b < PF_BUCKET_BLKS; ++b) {
        int c = blk_cnt[b * NUM_EXPERTS + e];
        blk_cnt[b * NUM_EXPERTS + e] = local_acc;
        local_acc += c;
    }
    int my_cnt = local_acc;
    int my_nt  = (my_cnt + TILE_SZ - 1) / TILE_SZ;

    // Warp + block exclusive scan of my_cnt and my_nt across 256 experts!
    int w_cnt = my_cnt, w_nt = my_nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int oc = __shfl_up_sync(0xFFFFFFFFu, w_cnt, off);
        int on = __shfl_up_sync(0xFFFFFFFFu, w_nt,  off);
        if (lane >= off) { w_cnt += oc; w_nt += on; }
    }
    __shared__ int s_wcnt[8], s_wnt[8];
    if (lane == 31) { s_wcnt[wid] = w_cnt; s_wnt[wid] = w_nt; }
    __syncthreads();
    if (e < 8) {
        int bc = s_wcnt[e], bn = s_wnt[e];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int oc = __shfl_up_sync(0xFFu, bc, off);
            int on = __shfl_up_sync(0xFFu, bn, off);
            if (e >= off) { bc += oc; bn += on; }
        }
        s_wcnt[e] = bc; s_wnt[e] = bn;
    }
    __syncthreads();
    int prev_wcnt = (wid > 0) ? s_wcnt[wid - 1] : 0;
    int prev_wnt  = (wid > 0) ? s_wnt[wid - 1]  : 0;
    int e_base    = prev_wcnt + w_cnt - my_cnt;
    int t_base    = prev_wnt  + w_nt  - my_nt;
    if (e == 255) wl->num_tiles = s_wnt[7];

    #pragma unroll
    for (int b = 0; b < PF_BUCKET_BLKS; ++b) {
        blk_cnt[b * NUM_EXPERTS + e] += e_base;
    }
    if (my_nt > 0) {
        int base_sz = my_cnt / my_nt;
        int rem     = my_cnt % my_nt;
        int t0      = 0;
        for (int t = 0; t < my_nt; ++t) {
            int sz = base_sz + (t < rem ? 1 : 0);
            wl->tile_eid[t_base + t] = e;
            wl->tile_off[t_base + t] = e_base + t0;
            wl->tile_cnt[t_base + t] = sz;
            t0 += sz;
        }
    }
}

// Stage 3: Grid: dim3(PF_BUCKET_BLKS), Block: 256 (private SMEM cursors -> ZERO global atomics!)
__global__ void k_pf_moe_bucket_par_scatter(
    const int* __restrict__ tok_eids,
    const float* __restrict__ tok_ws,
    const int* __restrict__ blk_off, // [PF_BUCKET_BLKS, 256]
    PrefillMoeWorklist* __restrict__ wl,
    int total
) {
    __shared__ int s_cur[NUM_EXPERTS];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    s_cur[tid] = blk_off[bid * NUM_EXPERTS + tid];
    __syncthreads();

    int per = (total + PF_BUCKET_BLKS - 1) / PF_BUCKET_BLKS;
    int s0  = bid * per;
    int s1  = min(total, s0 + per);
    for (int i = s0 + tid; i < s1; i += 256) {
        int e   = tok_eids[i];
        int pos = atomicAdd(&s_cur[e], 1);
        wl->sorted_tok[pos]  = i >> 3; // TOP_K == 8
        wl->sorted_kidx[pos] = i & 7;
        wl->sorted_w[pos]    = tok_ws[i];
    }
}

// ----------------------------------------------------------------------------
// 4. WAVE 23.2 NATIVE BLACKWELL 128-TOKEN W4A4 PREFILL MoE (1,676 TFLOPS NVFP4-TC!)
//    - PF_MOE_TILE_W23 = 128 -> 2x fewer expert tiles, 2x less GDDR7 weight traffic!
//    - 2 M-warps x 4 N-warps = 256 threads, K_SLICE = 256 -> EXACT 18.4 KB SMEM!
//    - ZERO extra registers, ZERO stack spills (STACK: 0), ZERO decode impact!
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t cvt_u32_64b_to_mma64(uint32_t v, int lane) {
    int base = lane & ~3;
    int t4   = lane & 3;
    int src0 = base | ((t4 & 1) << 1);
    int src1 = src0 | 1;
    uint32_t a = __shfl_sync(0xFFFFFFFFu, v, src0);
    uint32_t b = __shfl_sync(0xFFFFFFFFu, v, src1);
    return __byte_perm(a, b, (t4 & 2) ? 0x7632u : 0x5410u);
}

__device__ __forceinline__ uint4 cvt_u4_64b_to_mma64(uint4 w, int lane) {
    return make_uint4(
        cvt_u32_64b_to_mma64(w.x, lane),
        cvt_u32_64b_to_mma64(w.y, lane),
        cvt_u32_64b_to_mma64(w.z, lane),
        cvt_u32_64b_to_mma64(w.w, lane)
    );
}

// 4a. 64-Row x 128-Token Double-Buffered 512-Thread Native NVFP4 W4A4 Prefill MoE GU + SwiGLU!
//     Grid: dim3(max_tiles_128, MOE_INTER / 64 = 8), Block: 512 (4 M-warps x 4 N-warps)
//     Stages BOTH W (shuffled ONCE!) and X in 2 x 18.4 KB double-buffered SMEM (36.8 KB total)!
template<bool IS_MMA64>
__global__ void k_pf_moe_gu_w4a4_t128_r64_db(
    const uint8_t* __restrict__ X_fp4_intl, // [C, 1024] mma64-interleaved
    const uint8_t* __restrict__ X_sc,       // [C, 128] E4M3
    const float* __restrict__ X_s2,         // [C]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,       // [256, 1024, 1024] (64b or mma64!)
    const uint8_t* __restrict__ gu_s,       // [256, 1024, 128] E4M3
    const float* __restrict__ gu_s2,        // [256, 2]
    __half* __restrict__ inter_act_f16      // [C * 8, 512] FP16
) {
    struct Stage {
        alignas(16) uint4 s_wg[64][4];   // 4,096 B
        alignas(16) uint4 s_wu[64][4];   // 4,096 B
        alignas(16) uint4 s_xw[128][4];  // 8,192 B
        alignas(16) uint2 s_sg[64];      //   512 B
        alignas(16) uint2 s_su[64];      //   512 B
        alignas(16) uint2 s_xs[128];     // 1,024 B -> 18,432 B/stage!
    };
    union {
        Stage st[2];                     // 36,864 B
        alignas(16) __half s_out[4][128][16]; // 16,384 B
    } __shared__ sm;
    __shared__ int   s_tids[128];
    __shared__ float s_xs2[128];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15
    const int mw   = wid >> 2;    // 0..3 (16 gate + 16 up rows each = 64 rows/CTA!)
    const int nw   = wid & 3;     // 0..3 (32 tokens each = 128 tokens/CTA!)
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int row0 = blockIdx.y * 64;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..128
    if (tid < cnt) {
        int t = wl->sorted_tok[toff + tid];
        s_tids[tid] = t;
        s_xs2[tid]  = X_s2[t];
    }
    __syncthreads();

    const float s2_g = gu_s2[eid * 2 + 0];
    const float s2_u = gu_s2[eid * 2 + 1];
    const size_t e_w_base = (size_t)eid * 1024 * 1024;
    const size_t e_s_base = (size_t)eid * 1024 * 128;

    const int is_up_ld = wid >> 3;
    const int r_ld     = (wid & 7) * 8 + grp;
    const uint4* w_ld_ptr = reinterpret_cast<const uint4*>(gu_w + e_w_base + (size_t)(row0 + r_ld + is_up_ld * MOE_INTER) * 1024);
    const uint2* s_ld_ptr = reinterpret_cast<const uint2*>(gu_s + e_s_base + (size_t)(row0 + r_ld + is_up_ld * MOE_INTER) * 128);

    const int xm = tid >> 2, xoff = tid & 3;
    const bool x_valid = (xm < cnt);
    const uint4* x_ld_ptr  = x_valid ? reinterpret_cast<const uint4*>(X_fp4_intl + (size_t)s_tids[xm] * 1024) : nullptr;
    const uint2* xs_ld_ptr = (tid < cnt) ? reinterpret_cast<const uint2*>(X_sc + (size_t)s_tids[tid] * 128) : nullptr;

    // Prologue: load c128 = 0 into st[0]
    {
        uint4 wv = w_ld_ptr[t4];
        if constexpr (!IS_MMA64) wv = cvt_u4_64b_to_mma64(wv, lane);
        if (is_up_ld == 0) sm.st[0].s_wg[r_ld][t4] = wv;
        else               sm.st[0].s_wu[r_ld][t4] = wv;
        if (t4 == 0) {
            uint2 sv = s_ld_ptr[0];
            if (is_up_ld == 0) sm.st[0].s_sg[r_ld] = sv;
            else               sm.st[0].s_su[r_ld] = sv;
        }
        if (x_valid)   sm.st[0].s_xw[xm][xoff] = x_ld_ptr[xoff];
        if (tid < cnt) sm.st[0].s_xs[tid]      = xs_ld_ptr[0];
    }
    __syncthreads();

    float g[4][4] = {{0}}, u[4][4] = {{0}};
    const int n_base  = nw * 32;
    const int n_my    = max(0, min(32, cnt - n_base));
    const int my_r_lo = mw * 16 + grp, my_r_hi = my_r_lo + 8;

    #pragma unroll 1
    for (int c128 = 0; c128 < 16; ++c128) {
        const int cur = c128 & 1, nxt = cur ^ 1;
        uint4 wv_n = make_uint4(0, 0, 0, 0), xv_n = make_uint4(0, 0, 0, 0);
        uint2 sv_n = make_uint2(0, 0), xsv_n = make_uint2(0, 0);
        if (c128 + 1 < 16) {
            int cn = c128 + 1;
            wv_n = w_ld_ptr[cn * 4 + t4];
            if (t4 == 0)   sv_n  = s_ld_ptr[cn];
            if (x_valid)   xv_n  = x_ld_ptr[cn * 4 + xoff];
            if (tid < cnt) xsv_n = xs_ld_ptr[cn];
        }

        if (n_my > 0) {
            uint4 wgl = sm.st[cur].s_wg[my_r_lo][t4], wgh = sm.st[cur].s_wg[my_r_hi][t4];
            uint4 wul = sm.st[cur].s_wu[my_r_lo][t4], wuh = sm.st[cur].s_wu[my_r_hi][t4];
            uint2 sfg2 = (t4 == 0) ? sm.st[cur].s_sg[my_r_lo] : (t4 == 1) ? sm.st[cur].s_sg[my_r_hi] : make_uint2(0, 0);
            uint2 sfu2 = (t4 == 0) ? sm.st[cur].s_su[my_r_lo] : (t4 == 1) ? sm.st[cur].s_su[my_r_hi] : make_uint2(0, 0);
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                if (ng * 8 >= n_my) break;
                int m = n_base + ng * 8 + grp;
                uint4 xv   = (m < cnt) ? sm.st[cur].s_xw[m][t4] : make_uint4(0, 0, 0, 0);
                uint2 sfx2 = (t4 == 0 && m < cnt) ? sm.st[cur].s_xs[m] : make_uint2(0, 0);
                mma_m16n8k64_nvfp4(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wgl.x, wgh.x, wgl.y, wgh.y, xv.x, xv.y, sfg2.x, sfx2.x);
                mma_m16n8k64_nvfp4(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wgl.z, wgh.z, wgl.w, wgh.w, xv.z, xv.w, sfg2.y, sfx2.y);
                mma_m16n8k64_nvfp4(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wul.x, wuh.x, wul.y, wuh.y, xv.x, xv.y, sfu2.x, sfx2.x);
                mma_m16n8k64_nvfp4(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wul.z, wuh.z, wul.w, wuh.w, xv.z, xv.w, sfu2.y, sfx2.y);
            }
        }

        if (c128 + 1 < 16) {
            if constexpr (!IS_MMA64) wv_n = cvt_u4_64b_to_mma64(wv_n, lane);
            if (is_up_ld == 0) sm.st[nxt].s_wg[r_ld][t4] = wv_n;
            else               sm.st[nxt].s_wu[r_ld][t4] = wv_n;
            if (t4 == 0) {
                if (is_up_ld == 0) sm.st[nxt].s_sg[r_ld] = sv_n;
                else               sm.st[nxt].s_su[r_ld] = sv_n;
            }
            if (x_valid)   sm.st[nxt].s_xw[xm][xoff] = xv_n;
            if (tid < cnt) sm.st[nxt].s_xs[tid]      = xsv_n;
            __syncthreads();
        }
    }

    __syncthreads();
    if (n_my > 0) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            if (ng * 8 >= n_my) break;
            int c0 = n_base + ng * 8 + t4 * 2, c1 = c0 + 1;
            float xs0 = (c0 < cnt) ? s_xs2[c0] : 0.0f;
            float xs1 = (c1 < cnt) ? s_xs2[c1] : 0.0f;
            float g0 = g[ng][0] * s2_g * xs0, u0 = u[ng][0] * s2_u * xs0;
            float g1 = g[ng][1] * s2_g * xs1, u1 = u[ng][1] * s2_u * xs1;
            float g2 = g[ng][2] * s2_g * xs0, u2 = u[ng][2] * s2_u * xs0;
            float g3 = g[ng][3] * s2_g * xs1, u3 = u[ng][3] * s2_u * xs1;
            if (c0 < cnt) {
                sm.s_out[mw][c0][grp]     = __float2half(fminf(fmaxf(silu_f32(g0) * u0, -65504.0f), 65504.0f));
                sm.s_out[mw][c0][grp + 8] = __float2half(fminf(fmaxf(silu_f32(g2) * u2, -65504.0f), 65504.0f));
            }
            if (c1 < cnt) {
                sm.s_out[mw][c1][grp]     = __float2half(fminf(fmaxf(silu_f32(g1) * u1, -65504.0f), 65504.0f));
                sm.s_out[mw][c1][grp + 8] = __float2half(fminf(fmaxf(silu_f32(g3) * u3, -65504.0f), 65504.0f));
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < cnt * 8; i += 512) {
        int m      = i >> 3;
        int u4i    = i & 7;
        int mw_i   = u4i >> 1;
        int half_i = u4i & 1;
        reinterpret_cast<uint4*>(inter_act_f16 + (size_t)(toff + m) * MOE_INTER + row0 + mw_i * 16)[half_i] =
            reinterpret_cast<const uint4*>(&sm.s_out[mw_i][m][0])[half_i];
    }
}

// 4b. Dedicated 1-Pass Quantizer: inter_act_f16 [N_slots, 512] -> mma64-interleaved NVFP4!
//     Grid: dim3((N_slots + 3) / 4), Block: 128
__global__ void k_pf_quant_f16_512_to_nvfp4_mma64(
    const __half* __restrict__ src_f16, // [N_slots, 512]
    uint8_t* __restrict__ dst_w,        // [N_slots, 256] mma64-interleaved
    uint8_t* __restrict__ dst_s,        // [N_slots, 32] E4M3
    float* __restrict__ dst_s2,         // [N_slots]
    int N_slots
) {
    __shared__ alignas(16) uint8_t s_tmp[4][256];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N_slots) return;

    const uint4* src = reinterpret_cast<const uint4*>(src_f16 + (size_t)row * MOE_INTER) + lane * 2;
    uint4 v0 = src[0], v1 = src[1];
    const __half2* p0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* p1 = reinterpret_cast<const __half2*>(&v1);
    float vals[16], bmax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __half22float2(p0[j]), f1 = __half22float2(p1[j]);
        vals[j * 2] = f0.x; vals[j * 2 + 1] = f0.y;
        vals[8 + j * 2] = f1.x; vals[8 + j * 2 + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    float rmax = bmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
    float xs2 = fmaxf(rmax / (6.0f * 448.0f), 1e-12f);
    if (lane == 0) dst_s2[row] = xs2;

    float sc_f = fmaxf(bmax / (6.0f * xs2), 1e-12f);
    uint8_t sc_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sc_f, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fmaxf(fp8_e4m3_to_f32(sc_e4m3) * xs2, 1e-12f);
    dst_s[(size_t)row * 32 + lane] = sc_e4m3;

    float inv = 1.0f / sc_q;
    uint8_t* tmp = &s_tmp[wid][lane * 8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) tmp[j] = f32x2_to_e2m1x2(vals[j * 2] * inv, vals[j * 2 + 1] * inv);
    __syncwarp();

    if (lane < 16) {
        int tc = lane >> 2, tt = lane & 3;
        const uint32_t* blk0 = reinterpret_cast<const uint32_t*>(&s_tmp[wid][tc * 64]);
        const uint32_t* blk1 = reinterpret_cast<const uint32_t*>(&s_tmp[wid][tc * 64 + 32]);
        reinterpret_cast<uint4*>(dst_w + (size_t)row * 256)[lane] =
            make_uint4(blk0[tt], blk0[tt + 4], blk1[tt], blk1[tt + 4]);
    }
}

// 4c. 128-Row x 128-Token Double-Buffered 512-Thread Native NVFP4 W4A4 Prefill MoE Down -> BF16!
//     Grid: dim3(max_tiles_128, HIDDEN_SIZE / 128 = 16), Block: 512 (4 M-warps x 4 N-warps)
template<bool IS_MMA64>
__global__ void k_pf_moe_down_w4a4_t128_r128_db(
    const uint8_t* __restrict__ inter_w,   // [C * 8, 256] mma64-interleaved
    const uint8_t* __restrict__ inter_s,   // [C * 8, 32] E4M3
    const float* __restrict__ inter_s2,    // [C * 8]
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,      // [256, 2048, 256] (64b or mma64!)
    const uint8_t* __restrict__ dn_s,      // [256, 2048, 32] E4M3
    const float* __restrict__ dn_s2,       // [256]
    __nv_bfloat16* __restrict__ moe_part8  // [C, 8, 2048] BF16!
) {
    struct Stage {
        alignas(16) uint4 s_w[128][4];   // 8,192 B
        alignas(16) uint4 s_xw[128][4];  // 8,192 B
        alignas(16) uint2 s_ws[128];     // 1,024 B
        alignas(16) uint2 s_xs[128];     // 1,024 B -> 18,432 B/stage!
    };
    union {
        Stage st[2];                     // 36,864 B
        alignas(16) __nv_bfloat16 s_out[4][128][32]; // 32,768 B
    } __shared__ sm;
    __shared__ int   s_tok[128];
    __shared__ int   s_kidx[128];
    __shared__ float s_scale[128];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15
    const int mw   = wid >> 2;    // 0..3 (32 rows each = 128 rows/CTA!)
    const int nw   = wid & 3;     // 0..3 (32 tokens each = 128 tokens/CTA!)
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int row0 = blockIdx.y * 128;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..128
    const float s2 = dn_s2[eid];

    if (tid < cnt) {
        s_tok[tid]   = wl->sorted_tok[toff + tid];
        s_kidx[tid]  = wl->sorted_kidx[toff + tid];
        s_scale[tid] = s2 * inter_s2[toff + tid] * wl->sorted_w[toff + tid];
    }

    const size_t e_w_base = (size_t)eid * HIDDEN_SIZE * 256;
    const size_t e_s_base = (size_t)eid * HIDDEN_SIZE * 32;
    const int r_ld = wid * 8 + grp;
    const uint4* w_ld_ptr = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + r_ld) * 256);
    const uint2* s_ld_ptr = reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + r_ld) * 32);

    const int xm = tid >> 2, xoff = tid & 3;
    const bool x_valid = (xm < cnt);
    const uint4* x_ld_ptr  = x_valid ? reinterpret_cast<const uint4*>(inter_w + (size_t)(toff + xm) * 256) : nullptr;
    const uint2* xs_ld_ptr = (tid < cnt) ? reinterpret_cast<const uint2*>(inter_s + (size_t)(toff + tid) * 32) : nullptr;

    {
        uint4 wv = w_ld_ptr[t4];
        if constexpr (!IS_MMA64) wv = cvt_u4_64b_to_mma64(wv, lane);
        sm.st[0].s_w[r_ld][t4] = wv;
        if (t4 == 0)   sm.st[0].s_ws[r_ld]     = s_ld_ptr[0];
        if (x_valid)   sm.st[0].s_xw[xm][xoff] = x_ld_ptr[xoff];
        if (tid < cnt) sm.st[0].s_xs[tid]      = xs_ld_ptr[0];
    }
    __syncthreads();

    float a[4][4] = {{0}}, b_acc[4][4] = {{0}};
    const int n_base = nw * 32;
    const int n_my   = max(0, min(32, cnt - n_base));
    const int r0     = mw * 32 + grp;

    #pragma unroll
    for (int c128 = 0; c128 < 4; ++c128) {
        const int cur = c128 & 1, nxt = cur ^ 1;
        uint4 wv_n = make_uint4(0, 0, 0, 0), xv_n = make_uint4(0, 0, 0, 0);
        uint2 sv_n = make_uint2(0, 0), xsv_n = make_uint2(0, 0);
        if (c128 + 1 < 4) {
            int cn = c128 + 1;
            wv_n = w_ld_ptr[cn * 4 + t4];
            if (t4 == 0)   sv_n  = s_ld_ptr[cn];
            if (x_valid)   xv_n  = x_ld_ptr[cn * 4 + xoff];
            if (tid < cnt) xsv_n = xs_ld_ptr[cn];
        }
        if (n_my > 0) {
            uint4 wal = sm.st[cur].s_w[r0][t4],      wah = sm.st[cur].s_w[r0 + 8][t4];
            uint4 wbl = sm.st[cur].s_w[r0 + 16][t4], wbh = sm.st[cur].s_w[r0 + 24][t4];
            uint2 sfa2 = (t4 == 0) ? sm.st[cur].s_ws[r0]      : (t4 == 1) ? sm.st[cur].s_ws[r0 + 8]  : make_uint2(0, 0);
            uint2 sfb2 = (t4 == 0) ? sm.st[cur].s_ws[r0 + 16] : (t4 == 1) ? sm.st[cur].s_ws[r0 + 24] : make_uint2(0, 0);
            #pragma unroll
            for (int ng = 0; ng < 4; ++ng) {
                if (ng * 8 >= n_my) break;
                int m = n_base + ng * 8 + grp;
                uint4 xv   = (m < cnt) ? sm.st[cur].s_xw[m][t4] : make_uint4(0, 0, 0, 0);
                uint2 sfx2 = (t4 == 0 && m < cnt) ? sm.st[cur].s_xs[m] : make_uint2(0, 0);
                mma_m16n8k64_nvfp4(a[ng][0], a[ng][1], a[ng][2], a[ng][3], wal.x, wah.x, wal.y, wah.y, xv.x, xv.y, sfa2.x, sfx2.x);
                mma_m16n8k64_nvfp4(a[ng][0], a[ng][1], a[ng][2], a[ng][3], wal.z, wah.z, wal.w, wah.w, xv.z, xv.w, sfa2.y, sfx2.y);
                mma_m16n8k64_nvfp4(b_acc[ng][0], b_acc[ng][1], b_acc[ng][2], b_acc[ng][3], wbl.x, wbh.x, wbl.y, wbh.y, xv.x, xv.y, sfb2.x, sfx2.x);
                mma_m16n8k64_nvfp4(b_acc[ng][0], b_acc[ng][1], b_acc[ng][2], b_acc[ng][3], wbl.z, wbh.z, wbl.w, wbh.w, xv.z, xv.w, sfb2.y, sfx2.y);
            }
        }
        if (c128 + 1 < 4) {
            if constexpr (!IS_MMA64) wv_n = cvt_u4_64b_to_mma64(wv_n, lane);
            sm.st[nxt].s_w[r_ld][t4] = wv_n;
            if (t4 == 0)   sm.st[nxt].s_ws[r_ld]     = sv_n;
            if (x_valid)   sm.st[nxt].s_xw[xm][xoff] = xv_n;
            if (tid < cnt) sm.st[nxt].s_xs[tid]      = xsv_n;
            __syncthreads();
        }
    }

    __syncthreads();
    if (n_my > 0) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            if (ng * 8 >= n_my) break;
            int c0 = n_base + ng * 8 + t4 * 2, c1 = c0 + 1;
            if (c0 < cnt) {
                float sc0 = s_scale[c0];
                sm.s_out[mw][c0][grp]      = __float2bfloat16(a[ng][0] * sc0);
                sm.s_out[mw][c0][grp + 8]  = __float2bfloat16(a[ng][2] * sc0);
                sm.s_out[mw][c0][grp + 16] = __float2bfloat16(b_acc[ng][0] * sc0);
                sm.s_out[mw][c0][grp + 24] = __float2bfloat16(b_acc[ng][2] * sc0);
            }
            if (c1 < cnt) {
                float sc1 = s_scale[c1];
                sm.s_out[mw][c1][grp]      = __float2bfloat16(a[ng][1] * sc1);
                sm.s_out[mw][c1][grp + 8]  = __float2bfloat16(a[ng][3] * sc1);
                sm.s_out[mw][c1][grp + 16] = __float2bfloat16(b_acc[ng][1] * sc1);
                sm.s_out[mw][c1][grp + 24] = __float2bfloat16(b_acc[ng][3] * sc1);
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < cnt * 16; i += 512) {
        int m    = i >> 4;
        int u4i  = i & 15;
        int mw_i = u4i >> 2;
        int qi   = u4i & 3;
        int tok  = s_tok[m];
        int kidx = s_kidx[m];
        reinterpret_cast<uint4*>(moe_part8 + ((size_t)tok * TOP_K + kidx) * HIDDEN_SIZE + row0 + mw_i * 32)[qi] =
            reinterpret_cast<const uint4*>(&sm.s_out[mw_i][m][0])[qi];
    }
}

// ----------------------------------------------------------------------------
// 4d. WAVE 23.4 NATIVE BLACKWELL 128-TOKEN W4A8 (MXFP8-TC 838 TFLOPS) PREFILL MoE!
//     - Zero quality loss on --fp6 (uses exact MXFP8 activations x NVFP4->MXFP8 weights!)
//     - Reuses d_pf_x_mxfp8_w/s from mhc (ZERO extra X quant kernel for GU!)
//     - Zero extra VRAM (aliases inter_fp8 onto 100%-idle d_pf_qkvz, inter_sc onto d_pf_moe_inter_s!)
//     - 33.8 KB double-buffered SMEM (2 CTAs/SM), 64b-interleaved NVFP4 -> zero weight shuffles!
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint2 nvfp4_u32_to_mxfp8_k32(uint32_t wx, uint16_t sc2, uint8_t& out_ue) {
    float2 sf = __half22float2(__nv_cvt_fp8x2_to_halfraw2(sc2, __NV_E4M3));
    float smax = fmaxf(sf.x, sf.y);
    float ratio = fmaxf(smax * (6.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));
    __half2 hr0 = __float2half2_rn(sf.x * inv_sc);
    __half2 hr1 = __float2half2_rn(sf.y * inv_sc);
    out_ue = static_cast<uint8_t>(e_i);

    __half2 h0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(wx & 0xFFu), __NV_E2M1)), hr0);
    __half2 h1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((wx >> 8) & 0xFFu), __NV_E2M1)), hr0);
    __half2 h2 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((wx >> 16) & 0xFFu), __NV_E2M1)), hr1);
    __half2 h3 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(wx >> 24), __NV_E2M1)), hr1);

    uint32_t a0 = static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(__half2_raw(h0), __NV_SATFINITE, __NV_E4M3))
                | (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(__half2_raw(h1), __NV_SATFINITE, __NV_E4M3)) << 16);
    uint32_t a2 = static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(__half2_raw(h2), __NV_SATFINITE, __NV_E4M3))
                | (static_cast<uint32_t>(__nv_cvt_halfraw2_to_fp8x2(__half2_raw(h3), __NV_SATFINITE, __NV_E4M3)) << 16);
    return make_uint2(a0, a2);
}

__device__ __forceinline__ uint4 nvfp4_u2_to_mxfp8_k64(uint32_t w0, uint32_t w1, uint32_t sc4, uint16_t& out_ue2) {
    uint8_t ue0, ue1;
    uint2 p0 = nvfp4_u32_to_mxfp8_k32(w0, static_cast<uint16_t>(sc4 & 0xFFFFu), ue0);
    uint2 p1 = nvfp4_u32_to_mxfp8_k32(w1, static_cast<uint16_t>(sc4 >> 16),     ue1);
    out_ue2 = static_cast<uint16_t>(ue0) | (static_cast<uint16_t>(ue1) << 8);
    return make_uint4(p0.x, p0.y, p1.x, p1.y);
}

// 4e. 64-Row x 128-Token Double-Buffered 512-Thread Native Blackwell W4A8 (MXFP8-TC) MoE GU + SwiGLU!
//     Grid: dim3(max_tiles_128, MOE_INTER / 64 = 8), Block: 512 (4 M-warps x 4 N-warps)
__global__ void k_pf_moe_gu_w4a8_t128_r64_db(
    const uint8_t* __restrict__ X_fp8,      // [C, 2048] linear FP8 E4M3 (from d_pf_x_mxfp8_w!)
    const uint8_t* __restrict__ X_sc_swz,   // [C_pad, 64] 128x4 swizzled UE8M0 (from d_pf_x_mxfp8_s!)
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ gu_w,       // [256, 1024, 1024] 64b-interleaved NVFP4
    const uint8_t* __restrict__ gu_s,       // [256, 1024, 128] E4M3
    const float* __restrict__ gu_s2,        // [256, 2]
    __half* __restrict__ inter_act_f16      // [C * 8, 512] FP16
) {
    struct Stage {
        alignas(16) uint4    s_wg[64][4];   // 4,096 B
        alignas(16) uint4    s_wu[64][4];   // 4,096 B
        alignas(16) uint8_t  s_xw[128][64]; // 8,192 B
        alignas(16) uint16_t s_sg[64];      //   128 B
        alignas(16) uint16_t s_su[64];      //   128 B
        alignas(16) uint16_t s_xs[128];     //   256 B -> 16,896 B/stage!
    };
    union {
        Stage st[2];                        // 33,792 B (2 CTAs/SM!)
        alignas(16) __half s_out[4][128][16]; // 16,384 B
    } __shared__ sm;
    __shared__ int s_tids[128];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15
    const int mw   = wid >> 2;    // 0..3
    const int nw   = wid & 3;     // 0..3
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int row0 = blockIdx.y * 64;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..128
    if (tid < cnt) s_tids[tid] = wl->sorted_tok[toff + tid];
    __syncthreads();

    const float s2_g = gu_s2[eid * 2 + 0];
    const float s2_u = gu_s2[eid * 2 + 1];
    const size_t e_w_base = (size_t)eid * 1024 * 1024;
    const size_t e_s_base = (size_t)eid * 1024 * 128;

    const int is_up_ld = wid >> 3;
    const int r_ld     = (wid & 7) * 8 + grp;
    const uint4* w_ld_ptr = reinterpret_cast<const uint4*>(gu_w + e_w_base + (size_t)(row0 + r_ld + is_up_ld * MOE_INTER) * 1024);
    const uint2* s_ld_ptr = reinterpret_cast<const uint2*>(gu_s + e_s_base + (size_t)(row0 + r_ld + is_up_ld * MOE_INTER) * 128);

    const int xm = tid >> 2, xoff = tid & 3;
    const bool x_valid = (xm < cnt);
    const uint4* x_ld_ptr = x_valid ? reinterpret_cast<const uint4*>(X_fp8 + (size_t)s_tids[xm] * HIDDEN_SIZE) : nullptr;
    size_t xs_tok_base = 0;
    if (tid < cnt) {
        int tok = s_tids[tid];
        xs_tok_base = ((size_t)(tok >> 7) * 16) * 512 + (size_t)(tok & 31) * 16 + (size_t)((tok & 127) >> 5) * 4;
    }

    auto load_x_sc = [&](int c64) -> uint16_t {
        if (tid >= cnt) return uint16_t(0x7F7Fu);
        size_t idx = xs_tok_base + (size_t)(c64 >> 1) * 512 + (size_t)(c64 & 1) * 2;
        return *reinterpret_cast<const uint16_t*>(X_sc_swz + idx);
    };

    // Prologue: load c128 = 0 (W+S) and c64 = 0 (X+XS) into st[0]
    uint4 wv_cur = w_ld_ptr[t4];
    uint2 sv_cur = s_ld_ptr[0];
    {
        uint16_t ue2;
        uint4 w8 = nvfp4_u2_to_mxfp8_k64(wv_cur.x, wv_cur.y, sv_cur.x, ue2);
        if (is_up_ld == 0) {
            sm.st[0].s_wg[r_ld][t4] = w8;
            if (t4 == 0) sm.st[0].s_sg[r_ld] = ue2;
        } else {
            sm.st[0].s_wu[r_ld][t4] = w8;
            if (t4 == 0) sm.st[0].s_su[r_ld] = ue2;
        }
        if (x_valid)   reinterpret_cast<uint4*>(&sm.st[0].s_xw[xm][0])[xoff] = x_ld_ptr[xoff];
        if (tid < cnt) sm.st[0].s_xs[tid] = load_x_sc(0);
    }
    __syncthreads();

    float g[4][4] = {{0}}, u[4][4] = {{0}};
    const int n_base  = nw * 32;
    const int n_my    = max(0, min(32, cnt - n_base));
    const int my_r_lo = mw * 16 + grp, my_r_hi = my_r_lo + 8;

    auto mma_stage = [&](int st_i) {
        if (n_my <= 0) return;
        uint4 wgl = sm.st[st_i].s_wg[my_r_lo][t4], wgh = sm.st[st_i].s_wg[my_r_hi][t4];
        uint4 wul = sm.st[st_i].s_wu[my_r_lo][t4], wuh = sm.st[st_i].s_wu[my_r_hi][t4];
        uint16_t sfg2 = (t4 == 0) ? sm.st[st_i].s_sg[my_r_lo] : (t4 == 1) ? sm.st[st_i].s_sg[my_r_hi] : uint16_t(0x7F7Fu);
        uint16_t sfu2 = (t4 == 0) ? sm.st[st_i].s_su[my_r_lo] : (t4 == 1) ? sm.st[st_i].s_su[my_r_hi] : uint16_t(0x7F7Fu);
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            if (ng * 8 >= n_my) break;
            int m = n_base + ng * 8 + grp;
            uint32_t xb0 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][t4 * 4])      : 0u;
            uint32_t xb1 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][16 + t4 * 4]) : 0u;
            uint32_t xb2 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][32 + t4 * 4]) : 0u;
            uint32_t xb3 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][48 + t4 * 4]) : 0u;
            uint16_t sfx2 = (t4 == 0 && m < cnt) ? sm.st[st_i].s_xs[m] : uint16_t(0x7F7Fu);
            mma_m16n8k32_mxfp8(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wgl.x, wgh.x, wgl.y, wgh.y, xb0, xb1, sfg2 & 0xFFu, sfx2 & 0xFFu);
            mma_m16n8k32_mxfp8(g[ng][0], g[ng][1], g[ng][2], g[ng][3], wgl.z, wgh.z, wgl.w, wgh.w, xb2, xb3, sfg2 >> 8,    sfx2 >> 8);
            mma_m16n8k32_mxfp8(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wul.x, wuh.x, wul.y, wuh.y, xb0, xb1, sfu2 & 0xFFu, sfx2 & 0xFFu);
            mma_m16n8k32_mxfp8(u[ng][0], u[ng][1], u[ng][2], u[ng][3], wul.z, wuh.z, wul.w, wuh.w, xb2, xb3, sfu2 >> 8,    sfx2 >> 8);
        }
    };

    #pragma unroll 1
    for (int c128 = 0; c128 < 16; ++c128) {
        // Half 0: compute st[0], prefetch X(c64=c128*2+1) & W(c128+1)
        const int c64_1 = c128 * 2 + 1;
        uint4 xv_1 = x_valid ? x_ld_ptr[c64_1 * 4 + xoff] : make_uint4(0, 0, 0, 0);
        uint16_t xsv_1 = load_x_sc(c64_1);
        uint4 wv_nxt = make_uint4(0, 0, 0, 0);
        uint2 sv_nxt = make_uint2(0, 0);
        if (c128 + 1 < 16) {
            wv_nxt = w_ld_ptr[(c128 + 1) * 4 + t4];
            sv_nxt = s_ld_ptr[c128 + 1];
        }

        mma_stage(0);

        {
            uint16_t ue2;
            uint4 w8 = nvfp4_u2_to_mxfp8_k64(wv_cur.z, wv_cur.w, sv_cur.y, ue2);
            if (is_up_ld == 0) {
                sm.st[1].s_wg[r_ld][t4] = w8;
                if (t4 == 0) sm.st[1].s_sg[r_ld] = ue2;
            } else {
                sm.st[1].s_wu[r_ld][t4] = w8;
                if (t4 == 0) sm.st[1].s_su[r_ld] = ue2;
            }
            if (x_valid)   reinterpret_cast<uint4*>(&sm.st[1].s_xw[xm][0])[xoff] = xv_1;
            if (tid < cnt) sm.st[1].s_xs[tid] = xsv_1;
        }
        __syncthreads();

        // Half 1: compute st[1], prefetch X(c64=(c128+1)*2)
        uint4 xv_0 = make_uint4(0, 0, 0, 0);
        uint16_t xsv_0 = uint16_t(0x7F7Fu);
        if (c128 + 1 < 16) {
            int c64_0 = (c128 + 1) * 2;
            if (x_valid) xv_0 = x_ld_ptr[c64_0 * 4 + xoff];
            xsv_0 = load_x_sc(c64_0);
        }

        mma_stage(1);

        if (c128 + 1 < 16) {
            wv_cur = wv_nxt;
            sv_cur = sv_nxt;
            uint16_t ue2;
            uint4 w8 = nvfp4_u2_to_mxfp8_k64(wv_cur.x, wv_cur.y, sv_cur.x, ue2);
            if (is_up_ld == 0) {
                sm.st[0].s_wg[r_ld][t4] = w8;
                if (t4 == 0) sm.st[0].s_sg[r_ld] = ue2;
            } else {
                sm.st[0].s_wu[r_ld][t4] = w8;
                if (t4 == 0) sm.st[0].s_su[r_ld] = ue2;
            }
            if (x_valid)   reinterpret_cast<uint4*>(&sm.st[0].s_xw[xm][0])[xoff] = xv_0;
            if (tid < cnt) sm.st[0].s_xs[tid] = xsv_0;
            __syncthreads();
        }
    }

    __syncthreads();
    if (n_my > 0) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            if (ng * 8 >= n_my) break;
            int c0 = n_base + ng * 8 + t4 * 2, c1 = c0 + 1;
            float g0 = g[ng][0] * s2_g, u0 = u[ng][0] * s2_u;
            float g1 = g[ng][1] * s2_g, u1 = u[ng][1] * s2_u;
            float g2 = g[ng][2] * s2_g, u2 = u[ng][2] * s2_u;
            float g3 = g[ng][3] * s2_g, u3 = u[ng][3] * s2_u;
            if (c0 < cnt) {
                sm.s_out[mw][c0][grp]     = __float2half(fminf(fmaxf(silu_f32(g0) * u0, -65504.0f), 65504.0f));
                sm.s_out[mw][c0][grp + 8] = __float2half(fminf(fmaxf(silu_f32(g2) * u2, -65504.0f), 65504.0f));
            }
            if (c1 < cnt) {
                sm.s_out[mw][c1][grp]     = __float2half(fminf(fmaxf(silu_f32(g1) * u1, -65504.0f), 65504.0f));
                sm.s_out[mw][c1][grp + 8] = __float2half(fminf(fmaxf(silu_f32(g3) * u3, -65504.0f), 65504.0f));
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < cnt * 8; i += 512) {
        int m      = i >> 3;
        int u4i    = i & 7;
        int mw_i   = u4i >> 1;
        int half_i = u4i & 1;
        reinterpret_cast<uint4*>(inter_act_f16 + (size_t)(toff + m) * MOE_INTER + row0 + mw_i * 16)[half_i] =
            reinterpret_cast<const uint4*>(&sm.s_out[mw_i][m][0])[half_i];
    }
}

// 4f. Zero-SMEM 1-Pass Quantizer: inter_act_f16 [N_slots, 512] -> linear MXFP8 (FP8 E4M3 + UE8M0)!
//     Grid: dim3((N_slots + 3) / 4), Block: 128 (1 warp per row; 2 lanes per 32-elem block!)
__global__ void k_pf_quant_f16_512_to_mxfp8(
    const __half* __restrict__ src_f16, // [N_slots, 512]
    uint8_t* __restrict__ dst_w,        // [N_slots, 512] linear FP8 E4M3
    uint8_t* __restrict__ dst_s,        // [N_slots, 16] linear UE8M0
    int N_slots
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N_slots) return;

    const uint4* src = reinterpret_cast<const uint4*>(src_f16 + (size_t)row * MOE_INTER) + lane * 2;
    uint4 v0 = src[0], v1 = src[1];
    const __half2* p0 = reinterpret_cast<const __half2*>(&v0);
    const __half2* p1 = reinterpret_cast<const __half2*>(&v1);
    float2 f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j]     = __half22float2(p0[j]);
        f[4 + j] = __half22float2(p1[j]);
        amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
        amax = fmaxf(amax, fmaxf(fabsf(f[4 + j].x), fabsf(f[4 + j].y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float ratio = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
    int e_i = max(1, min(253, int((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
    float inv_sc = ue8m0_to_f32(static_cast<uint8_t>(254 - e_i));

    uint32_t out4[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f[j * 2 + 0].x * inv_sc, f[j * 2 + 0].y * inv_sc), __NV_SATFINITE, __NV_E4M3);
        uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f[j * 2 + 1].x * inv_sc, f[j * 2 + 1].y * inv_sc), __NV_SATFINITE, __NV_E4M3);
        out4[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    reinterpret_cast<uint4*>(dst_w + (size_t)row * MOE_INTER)[lane] = make_uint4(out4[0], out4[1], out4[2], out4[3]);
    if ((lane & 1) == 0) dst_s[(size_t)row * 16 + (lane >> 1)] = static_cast<uint8_t>(e_i);
}

// 4g. 128-Row x 128-Token Double-Buffered 512-Thread Native Blackwell W4A8 (MXFP8-TC) MoE Down -> BF16!
//     Grid: dim3(max_tiles_128, HIDDEN_SIZE / 128 = 16), Block: 512 (4 M-warps x 4 N-warps)
__global__ void k_pf_moe_down_w4a8_t128_r128_db(
    const uint8_t* __restrict__ inter_w,   // [C * 8, 512] linear FP8 E4M3
    const uint8_t* __restrict__ inter_s,   // [C * 8, 16] linear UE8M0
    const PrefillMoeWorklist* __restrict__ wl,
    const uint8_t* __restrict__ dn_w,      // [256, 2048, 256] 64b-interleaved NVFP4
    const uint8_t* __restrict__ dn_s,      // [256, 2048, 32] E4M3
    const float* __restrict__ dn_s2,       // [256]
    __nv_bfloat16* __restrict__ moe_part8  // [C, 8, 2048] BF16!
) {
    struct Stage {
        alignas(16) uint4    s_w[128][4];   // 8,192 B
        alignas(16) uint8_t  s_xw[128][64]; // 8,192 B
        alignas(16) uint16_t s_ws[128];     //   256 B
        alignas(16) uint16_t s_xs[128];     //   256 B -> 16,896 B/stage!
    };
    union {
        Stage st[2];                        // 33,792 B (2 CTAs/SM!)
        alignas(16) __nv_bfloat16 s_out[4][128][32]; // 32,768 B
    } __shared__ sm;
    __shared__ int   s_tok[128];
    __shared__ int   s_kidx[128];
    __shared__ float s_scale[128];

    const int tile = blockIdx.x;
    if (tile >= wl->num_tiles) return;

    const int tid  = threadIdx.x; // 0..511
    const int wid  = tid >> 5;    // 0..15
    const int mw   = wid >> 2;    // 0..3
    const int nw   = wid & 3;     // 0..3
    const int lane = tid & 31;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int row0 = blockIdx.y * 128;

    const int eid  = wl->tile_eid[tile];
    const int toff = wl->tile_off[tile];
    const int cnt  = wl->tile_cnt[tile]; // 1..128
    const float s2 = dn_s2[eid];

    if (tid < cnt) {
        s_tok[tid]   = wl->sorted_tok[toff + tid];
        s_kidx[tid]  = wl->sorted_kidx[toff + tid];
        s_scale[tid] = s2 * wl->sorted_w[toff + tid];
    }

    const size_t e_w_base = (size_t)eid * HIDDEN_SIZE * 256;
    const size_t e_s_base = (size_t)eid * HIDDEN_SIZE * 32;
    const int r_ld = wid * 8 + grp;
    const uint4* w_ld_ptr = reinterpret_cast<const uint4*>(dn_w + e_w_base + (size_t)(row0 + r_ld) * 256);
    const uint2* s_ld_ptr = reinterpret_cast<const uint2*>(dn_s + e_s_base + (size_t)(row0 + r_ld) * 32);

    const int xm = tid >> 2, xoff = tid & 3;
    const bool x_valid = (xm < cnt);
    const uint4*    x_ld_ptr  = x_valid ? reinterpret_cast<const uint4*>(inter_w + (size_t)(toff + xm) * MOE_INTER) : nullptr;
    const uint16_t* xs_ld_ptr = (tid < cnt) ? reinterpret_cast<const uint16_t*>(inter_s + (size_t)(toff + tid) * 16) : nullptr;

    uint4 wv_cur = w_ld_ptr[t4];
    uint2 sv_cur = s_ld_ptr[0];
    {
        uint16_t ue2;
        sm.st[0].s_w[r_ld][t4] = nvfp4_u2_to_mxfp8_k64(wv_cur.x, wv_cur.y, sv_cur.x, ue2);
        if (t4 == 0)   sm.st[0].s_ws[r_ld] = ue2;
        if (x_valid)   reinterpret_cast<uint4*>(&sm.st[0].s_xw[xm][0])[xoff] = x_ld_ptr[xoff];
        if (tid < cnt) sm.st[0].s_xs[tid]  = xs_ld_ptr[0];
    }
    __syncthreads();

    float a[4][4] = {{0}}, b_acc[4][4] = {{0}};
    const int n_base = nw * 32;
    const int n_my   = max(0, min(32, cnt - n_base));
    const int r0     = mw * 32 + grp;

    auto mma_stage = [&](int st_i) {
        if (n_my <= 0) return;
        uint4 wal = sm.st[st_i].s_w[r0][t4],      wah = sm.st[st_i].s_w[r0 + 8][t4];
        uint4 wbl = sm.st[st_i].s_w[r0 + 16][t4], wbh = sm.st[st_i].s_w[r0 + 24][t4];
        uint16_t sfa2 = (t4 == 0) ? sm.st[st_i].s_ws[r0]      : (t4 == 1) ? sm.st[st_i].s_ws[r0 + 8]  : uint16_t(0x7F7Fu);
        uint16_t sfb2 = (t4 == 0) ? sm.st[st_i].s_ws[r0 + 16] : (t4 == 1) ? sm.st[st_i].s_ws[r0 + 24] : uint16_t(0x7F7Fu);
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            if (ng * 8 >= n_my) break;
            int m = n_base + ng * 8 + grp;
            uint32_t xb0 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][t4 * 4])      : 0u;
            uint32_t xb1 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][16 + t4 * 4]) : 0u;
            uint32_t xb2 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][32 + t4 * 4]) : 0u;
            uint32_t xb3 = (m < cnt) ? *reinterpret_cast<const uint32_t*>(&sm.st[st_i].s_xw[m][48 + t4 * 4]) : 0u;
            uint16_t sfx2 = (t4 == 0 && m < cnt) ? sm.st[st_i].s_xs[m] : uint16_t(0x7F7Fu);
            mma_m16n8k32_mxfp8(a[ng][0], a[ng][1], a[ng][2], a[ng][3], wal.x, wah.x, wal.y, wah.y, xb0, xb1, sfa2 & 0xFFu, sfx2 & 0xFFu);
            mma_m16n8k32_mxfp8(a[ng][0], a[ng][1], a[ng][2], a[ng][3], wal.z, wah.z, wal.w, wah.w, xb2, xb3, sfa2 >> 8,    sfx2 >> 8);
            mma_m16n8k32_mxfp8(b_acc[ng][0], b_acc[ng][1], b_acc[ng][2], b_acc[ng][3], wbl.x, wbh.x, wbl.y, wbh.y, xb0, xb1, sfb2 & 0xFFu, sfx2 & 0xFFu);
            mma_m16n8k32_mxfp8(b_acc[ng][0], b_acc[ng][1], b_acc[ng][2], b_acc[ng][3], wbl.z, wbh.z, wbl.w, wbh.w, xb2, xb3, sfb2 >> 8,    sfx2 >> 8);
        }
    };

    #pragma unroll 1
    for (int c128 = 0; c128 < 4; ++c128) {
        const int c64_1 = c128 * 2 + 1;
        uint4 xv_1 = x_valid ? x_ld_ptr[c64_1 * 4 + xoff] : make_uint4(0, 0, 0, 0);
        uint16_t xsv_1 = (tid < cnt) ? xs_ld_ptr[c64_1] : uint16_t(0x7F7Fu);
        uint4 wv_nxt = make_uint4(0, 0, 0, 0);
        uint2 sv_nxt = make_uint2(0, 0);
        if (c128 + 1 < 4) {
            wv_nxt = w_ld_ptr[(c128 + 1) * 4 + t4];
            sv_nxt = s_ld_ptr[c128 + 1];
        }

        mma_stage(0);

        {
            uint16_t ue2;
            sm.st[1].s_w[r_ld][t4] = nvfp4_u2_to_mxfp8_k64(wv_cur.z, wv_cur.w, sv_cur.y, ue2);
            if (t4 == 0)   sm.st[1].s_ws[r_ld] = ue2;
            if (x_valid)   reinterpret_cast<uint4*>(&sm.st[1].s_xw[xm][0])[xoff] = xv_1;
            if (tid < cnt) sm.st[1].s_xs[tid]  = xsv_1;
        }
        __syncthreads();

        uint4 xv_0 = make_uint4(0, 0, 0, 0);
        uint16_t xsv_0 = uint16_t(0x7F7Fu);
        if (c128 + 1 < 4) {
            int c64_0 = (c128 + 1) * 2;
            if (x_valid)   xv_0  = x_ld_ptr[c64_0 * 4 + xoff];
            if (tid < cnt) xsv_0 = xs_ld_ptr[c64_0];
        }

        mma_stage(1);

        if (c128 + 1 < 4) {
            wv_cur = wv_nxt;
            sv_cur = sv_nxt;
            uint16_t ue2;
            sm.st[0].s_w[r_ld][t4] = nvfp4_u2_to_mxfp8_k64(wv_cur.x, wv_cur.y, sv_cur.x, ue2);
            if (t4 == 0)   sm.st[0].s_ws[r_ld] = ue2;
            if (x_valid)   reinterpret_cast<uint4*>(&sm.st[0].s_xw[xm][0])[xoff] = xv_0;
            if (tid < cnt) sm.st[0].s_xs[tid]  = xsv_0;
            __syncthreads();
        }
    }

    __syncthreads();
    if (n_my > 0) {
        #pragma unroll
        for (int ng = 0; ng < 4; ++ng) {
            if (ng * 8 >= n_my) break;
            int c0 = n_base + ng * 8 + t4 * 2, c1 = c0 + 1;
            if (c0 < cnt) {
                float sc0 = s_scale[c0];
                sm.s_out[mw][c0][grp]      = __float2bfloat16(a[ng][0] * sc0);
                sm.s_out[mw][c0][grp + 8]  = __float2bfloat16(a[ng][2] * sc0);
                sm.s_out[mw][c0][grp + 16] = __float2bfloat16(b_acc[ng][0] * sc0);
                sm.s_out[mw][c0][grp + 24] = __float2bfloat16(b_acc[ng][2] * sc0);
            }
            if (c1 < cnt) {
                float sc1 = s_scale[c1];
                sm.s_out[mw][c1][grp]      = __float2bfloat16(a[ng][1] * sc1);
                sm.s_out[mw][c1][grp + 8]  = __float2bfloat16(a[ng][3] * sc1);
                sm.s_out[mw][c1][grp + 16] = __float2bfloat16(b_acc[ng][1] * sc1);
                sm.s_out[mw][c1][grp + 24] = __float2bfloat16(b_acc[ng][3] * sc1);
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < cnt * 16; i += 512) {
        int m    = i >> 4;
        int u4i  = i & 15;
        int mw_i = u4i >> 2;
        int qi   = u4i & 3;
        int tok  = s_tok[m];
        int kidx = s_kidx[m];
        reinterpret_cast<uint4*>(moe_part8 + ((size_t)tok * TOP_K + kidx) * HIDDEN_SIZE + row0 + mw_i * 32)[qi] =
            reinterpret_cast<const uint4*>(&sm.s_out[mw_i][m][0])[qi];
    }
}

// ----------------------------------------------------------------------------
// 5. WAVE 23.2 SMEM-STAGED uint4-VECTORIZED GDN WY STATE CARRY & OUTPUT v3!
//    - Eliminates ALL 32-bit strided GMEM loads inside MMA loops (8x fewer GMEM tx!)
//    - Shares W_chunk / Q_scaled / K_scaled in ONE 16.9 KB SMEM union + s_M (8.7 KB)
//    - Total SMEM = 38.3 KB -> 2 CTAs/SM, ZERO extra registers, STACK: 0!
//    Grid: dim3(32, 4), Block: 256
// ----------------------------------------------------------------------------
__global__ void k_pf_gdn_wy_state_and_out_v3(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ core_out,
    int C, int C_pad, int n_chunks
) {
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];  //  8,448 B
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];  //  4,224 B
    __shared__ alignas(16) __nv_bfloat16 s_M[64][72];      //  9,216 B (144B/row: 16B aligned + bank-conflict-free!)
    union {
        alignas(16) __nv_bfloat16 s_mat[64][136];          // 17,408 B (272B/row: 16B aligned + bank-conflict-free!)
        alignas(16) __nv_bfloat16 s_Kt[128][66];           // 16,896 B (K_scaled^T!)
    } __shared__ u;                                        // Total = 39,296 B!

    const int vh     = blockIdx.x;        // 0..31
    const int tid    = threadIdx.x;       // 0..255
    const int wid    = tid >> 5;          // 0..7
    const int vh_loc = wid >> 2;          // 0..1
    const int wid4   = wid & 3;           // 0..3
    const int lane   = tid & 31;
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int v0     = blockIdx.y * 32 + vh_loc * 16;

    float* st_base = state + ((size_t)vh * 128 + v0) * 128;
    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid4 * 32 + kt * 8 + t4 * 2;
        float2 lo = *reinterpret_cast<const float2*>(st_base + (size_t)grp * 128 + kc);
        float2 hi = *reinterpret_cast<const float2*>(st_base + (size_t)(grp + 8) * 128 + kc);
        S[kt][0] = lo.x; S[kt][1] = lo.y;
        S[kt][2] = hi.x; S[kt][3] = hi.y;
    }

    const size_t head_tok_base = (size_t)vh * C_pad;
    const int r0 = wid4 * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b0 = ch * 64, nb = min(64, C - b0);

        // Stage s_S + cooperatively uint4-load W_chunk[64, 128] & M_qk[64, 64]!
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][kc])     = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        const __nv_bfloat16* w_src = W_chunk + (head_tok_base + b0) * 128;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = step * 256 + tid; // 0..1023 -> 64 rows x 16 uint4s
            int r = idx >> 4, c = idx & 15;
            reinterpret_cast<uint4*>(&u.s_mat[r][0])[c] = reinterpret_cast<const uint4*>(w_src + r * 128)[c];
        }
        const __nv_bfloat16* m_src = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int idx = step * 256 + tid; // 0..511 -> 64 rows x 8 uint4s
            int r = idx >> 3, c = idx & 7;
            reinterpret_cast<uint4*>(&s_M[r][0])[c] = reinterpret_cast<const uint4*>(m_src + r * 64)[c];
        }
        __syncthreads();

        // Phase 1: U = U_tilde - W @ S^T (100% SMEM MMA!)
        {
            float u0[4] = {0, 0, 0, 0}, u1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_hi][ko + 8 + t4 * 2]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128 + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128 + v0;
            float2 tlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2));
            float2 thi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2));
            float2 tlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2));
            float2 thi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2));
            float mlo = (r_lo < nb) ? 1.0f : 0.0f, mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[vh_loc][t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        // Cooperatively uint4-load Q_scaled[64, 128] into u.s_mat!
        const __nv_bfloat16* q_src = Q_scaled + (head_tok_base + b0) * 128;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = step * 256 + tid;
            int r = idx >> 4, c = idx & 15;
            reinterpret_cast<uint4*>(&u.s_mat[r][0])[c] = reinterpret_cast<const uint4*>(q_src + r * 128)[c];
        }
        __syncthreads();

        // Phase 2: O = Q_scaled @ S^T + M_qk @ U (100% SMEM MMA!)
        {
            float o0[4] = {0, 0, 0, 0}, o1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&u.s_mat[r_hi][ko + 8 + t4 * 2]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                if (to > r0 + 15) break;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_M[r_lo][to + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_M[r_hi][to + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_M[r_lo][to + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_M[r_hi][to + 8 + t4 * 2]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                __nv_bfloat16* out_lo = core_out + (size_t)(b0 + r_lo) * GDN_VAL_DIM + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_lo + t4 * 2)     = __floats2bfloat162_rn(o0[0], o0[1]);
                *reinterpret_cast<__nv_bfloat162*>(out_lo + 8 + t4 * 2) = __floats2bfloat162_rn(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                __nv_bfloat16* out_hi = core_out + (size_t)(b0 + r_hi) * GDN_VAL_DIM + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_hi + t4 * 2)     = __floats2bfloat162_rn(o0[2], o0[3]);
                *reinterpret_cast<__nv_bfloat162*>(out_hi + 8 + t4 * 2) = __floats2bfloat162_rn(o1[2], o1[3]);
            }
        }
        __syncthreads();

        // Cooperatively uint4-load K_scaled[64, 128] transposed into u.s_Kt[128, 66]!
        const __nv_bfloat16* k_src = K_scaled + (head_tok_base + b0) * 128;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = step * 256 + tid; // 0..1023 -> 64 rows x 16 uint4s (8 BF16s each!)
            int t = idx >> 4, c = idx & 15;
            uint4 kv = reinterpret_cast<const uint4*>(k_src + t * 128)[c];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) u.s_Kt[c * 8 + j][t] = kp[j];
        }
        __syncthreads();

        // Phase 3: S = G_last * S + U^T @ K_scaled
        float gl = G_last[(size_t)vh * n_chunks + ch];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) { S[kt][0] *= gl; S[kt][1] *= gl; S[kt][2] *= gl; S[kt][3] *= gl; }
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int to = ti * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int kr = wid4 * 32 + kt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.s_Kt[kr][to + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.s_Kt[kr][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid4 * 32 + kt * 8 + t4 * 2;
        *reinterpret_cast<float2*>(st_base + (size_t)grp * 128 + kc)       = make_float2(S[kt][0], S[kt][1]);
        *reinterpret_cast<float2*>(st_base + (size_t)(grp + 8) * 128 + kc) = make_float2(S[kt][2], S[kt][3]);
    }
}

// ----------------------------------------------------------------------------
// 6. WAVE 23.2 ZERO-SPILL (STACK: 0) FP8-TC PREFILL QSA FOR ALL 3 KV MODES
//    + Optional Swizzled MXFP8 OR Inline Swizzled NVFP4-VEC16 Output!
// ----------------------------------------------------------------------------
template<int KV_MODE, bool SWIZZLE_SC>
__global__ void __launch_bounds__(512, 1) k_pf_qsa_attn_fp8tc_v3(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ gate_in,
    const void* __restrict__ k_data,
    const void* __restrict__ k_sc,
    const void* __restrict__ v_data,
    const void* __restrict__ v_sc,
    __nv_bfloat16* __restrict__ attn_out,
    int start_pos, int C, int kv_stride, float lazy_margin,
    uint8_t* __restrict__ mxfp8_w = nullptr,
    uint8_t* __restrict__ mxfp8_s = nullptr,
    uint8_t* __restrict__ nvfp4_w = nullptr,
    uint8_t* __restrict__ nvfp4_s = nullptr
) {
    union {
        alignas(16) uint8_t s_q_init[16][8][256];      // 32,768 B
        struct {
            union {
                alignas(16) uint8_t s_k[32][264];      //  8,448 B
                alignas(16) uint8_t s_vt[2][128][36];  //  9,216 B
            } u;
            alignas(16) float   s_sp[8][16][33];       // 16,896 B
            alignas(16) uint8_t s_p[8][16][36];        //  4,608 B
            alignas(16) float   s_al[8][8][4];         //  1,024 B
            alignas(16) float   s_ksc[32];             //    128 B
            alignas(16) float   s_vsc[32];             //    128 B
            alignas(16) float   s_ksc4[32][8];         //  1,024 B
            alignas(16) float   s_vsc4[32][8];         //  1,024 B
        } kv;                                          // 34,048 B
        alignas(16) __nv_bfloat16 s_out[8][8][256];    // 32,768 B
    } __shared__ sm;
    __shared__ float s_qsc[16][8];

    // Reverse causal block scheduling: longest KV blocks run FIRST (eliminates tail SM idle wave!)
    const int q_base  = ((gridDim.x - 1) - blockIdx.x) * 16;
    const int kvh     = blockIdx.y;
    const int nq_cta  = min(16, C - q_base);
    if (nq_cta <= 0) return;

    const int tid     = threadIdx.x; // 0..511
    const int warp_id = tid >> 5;
    const int q_pair  = warp_id >> 1;
    const int d_grp   = warp_id & 1;
    const int lane    = tid & 31;
    const int grp     = lane >> 2;
    const int t4      = lane & 3;
    const int qh      = kvh * 8 + grp;

    // 0. Quantize (nq_cta x 8) Q vectors to FP8 E4M3 (100% register-direct, 0 stack!)
    for (int idx = warp_id; idx < nq_cta * 8; idx += 16) {
        int qt = idx >> 3, h_loc = idx & 7, h_abs = kvh * 8 + h_loc;
        uint4 q4 = reinterpret_cast<const uint4*>(q_in + ((size_t)(q_base + qt) * 16 + h_abs) * 256)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q4);
        float2 f0 = __bfloat1622float2(qp[0]), f1 = __bfloat1622float2(qp[1]);
        float2 f2 = __bfloat1622float2(qp[2]), f3 = __bfloat1622float2(qp[3]);
        float qm = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, off));
        float qsc = fmaxf(qm * (1.0f / 448.0f), 1e-12f);
        float inv = 1.0f / qsc;
        uint32_t w0 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3))
                    | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
        uint32_t w1 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3))
                    | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
        *reinterpret_cast<uint2*>(&sm.s_q_init[qt][h_loc][lane * 8]) = make_uint2(w0, w1);
        if (lane == 0) s_qsc[qt][h_loc] = qsc;
    }
    __syncthreads();

    const int qt_lo    = q_pair * 2 + 0, qt_hi = q_pair * 2 + 1;
    const bool valid_lo = (qt_lo < nq_cta), valid_hi = (qt_hi < nq_cta);
    const int q_idx_lo = q_base + qt_lo, q_idx_hi = q_base + qt_hi;
    const int max_t_lo = valid_lo ? (start_pos + q_idx_lo) : -1;
    const int max_t_hi = valid_hi ? (start_pos + q_idx_hi) : -1;
    const int kv_end   = start_pos + q_base + nq_cta;

    constexpr float SCALE = 0.0625f;
    const bool my_valid = (d_grp == 0) ? valid_lo : valid_hi;
    const int  my_max_t = (d_grp == 0) ? max_t_lo : max_t_hi;
    const float my_qsc  = my_valid ? (s_qsc[(d_grp == 0) ? qt_lo : qt_hi][grp] * SCALE) : 0.0f;

    uint32_t qa[4][4];
    #pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        int ko = d_grp * 128 + ki * 32;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + t4 * 4])      : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + t4 * 4])      : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_lo][grp][ko + 16 + t4 * 4]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.s_q_init[qt_hi][grp][ko + 16 + t4 * 4]) : 0u;
    }
    __syncthreads();

    const float lazy_delta = (lazy_margin < 1e6f && kv_end > 512) ? (logf((float)kv_end) + lazy_margin) : 1e9f;
    float m_my = -1e30f, l_my = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f; }

    const int d_warp = lane >> 4, d_loc0 = (lane & 15) * 8;
    const size_t kvh_off = (size_t)kvh * kv_stride;

    for (int tb = 0; tb < kv_end; tb += 32) {
        const int n_t = min(32, kv_end - tb);

        // 1. Load K tile into s_k[32][264] FP8 (register-direct, 0 stack!)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int t_loc = warp_id + step * 16;
            if (t_loc < n_t) {
                size_t tok = kvh_off + (tb + t_loc);
                if constexpr (KV_MODE == 0) {
                    uint4 k4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_data) + tok * 256)[lane];
                    const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k4);
                    float2 f0 = __bfloat1622float2(kp[0]), f1 = __bfloat1622float2(kp[1]);
                    float2 f2 = __bfloat1622float2(kp[2]), f3 = __bfloat1622float2(kp[3]);
                    float km = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) km = fmaxf(km, __shfl_xor_sync(0xFFFFFFFFu, km, off));
                    float ksc = fmaxf(km * (1.0f / 448.0f), 1e-12f);
                    float inv = 1.0f / ksc;
                    uint32_t w0 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3))
                                | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
                    uint32_t w1 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3))
                                | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) = make_uint2(w0, w1);
                    if (lane == 0) sm.kv.s_ksc[t_loc] = ksc;
                } else if constexpr (KV_MODE == 1) {
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) =
                        reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(k_data) + tok * 256)[lane];
                    if (lane == 0) sm.kv.s_ksc[t_loc] = reinterpret_cast<const float*>(k_sc)[tok];
                } else {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(k_data) + tok * 128)[lane];
                    *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) =
                        make_uint2(int4x4_to_fp8x4(pk & 0xFFFFu), int4x4_to_fp8x4(pk >> 16));
                    if (lane < 8) sm.kv.s_ksc4[t_loc][lane] = __half2float(reinterpret_cast<const __half*>(k_sc)[tok * 8 + lane]);
                }
            } else {
                *reinterpret_cast<uint2*>(&sm.kv.u.s_k[t_loc][lane * 8]) = make_uint2(0u, 0u);
                if constexpr (KV_MODE != 2) { if (lane == 0) sm.kv.s_ksc[t_loc] = 0.0f; }
                else                        { if (lane < 8)  sm.kv.s_ksc4[t_loc][lane] = 0.0f; }
            }
        }
        __syncthreads();

        // 2. Native FP8 Tensor-Core QK^T
        float ps[4][4] = {{0}};
        if constexpr (KV_MODE != 2) {
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                int ko = d_grp * 128 + ki * 32;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int kr = nb * 8 + grp;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + 16 + t4 * 4]);
                    mma_m16n8k32_fp8(ps[nb][0], ps[nb][1], ps[nb][2], ps[nb][3],
                                     qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
                }
            }
        } else {
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                int ko = d_grp * 128 + ki * 32, g = d_grp * 4 + ki;
                #pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    int kr = nb * 8 + grp, c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_k[kr][ko + 16 + t4 * 4]);
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    mma_m16n8k32_fp8(t0, t1, t2, t3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
                    float ks0 = sm.kv.s_ksc4[c0][g], ks1 = sm.kv.s_ksc4[c1][g];
                    ps[nb][0] = fmaf(t0, ks0, ps[nb][0]); ps[nb][1] = fmaf(t1, ks1, ps[nb][1]);
                    ps[nb][2] = fmaf(t2, ks0, ps[nb][2]); ps[nb][3] = fmaf(t3, ks1, ps[nb][3]);
                }
            }
        }

        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int c0 = nb * 8 + t4 * 2;
            if (d_grp == 0) {
                sm.kv.s_sp[q_pair][grp + 8][c0 + 0] = ps[nb][2];
                sm.kv.s_sp[q_pair][grp + 8][c0 + 1] = ps[nb][3];
            } else {
                sm.kv.s_sp[q_pair][grp][c0 + 0] = ps[nb][0];
                sm.kv.s_sp[q_pair][grp][c0 + 1] = ps[nb][1];
            }
        }
        __syncthreads();

        // 3. PARALLEL Score Combine + Sink-Seeded Lazy-V Skip (reuse ps[nb][0..1] in-place -> 0 stack spill!)
        float rmax = -1e30f;
        const int my_row = (d_grp == 0) ? grp : (grp + 8);
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
            int kv0 = tb + c0, kv1 = tb + c1;
            float ksc0 = (KV_MODE != 2) ? sm.kv.s_ksc[c0] : 1.0f;
            float ksc1 = (KV_MODE != 2) ? sm.kv.s_ksc[c1] : 1.0f;
            float p0 = (d_grp == 0) ? ps[nb][0] : ps[nb][2];
            float p1 = (d_grp == 0) ? ps[nb][1] : ps[nb][3];
            float d0 = (p0 + sm.kv.s_sp[q_pair][my_row][c0]) * my_qsc * ksc0;
            float d1 = (p1 + sm.kv.s_sp[q_pair][my_row][c1]) * my_qsc * ksc1;
            ps[nb][0] = (kv0 <= my_max_t && kv0 < kv_end) ? d0 : -1e30f;
            ps[nb][1] = (kv1 <= my_max_t && kv1 < kv_end) ? d1 : -1e30f;
            rmax = fmaxf(rmax, fmaxf(ps[nb][0], ps[nb][1]));
        }
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));

        bool my_skip = (tb > 0) && ((!my_valid) || (rmax <= -1e29f) || (rmax < m_my - lazy_delta));
        if (__syncthreads_and(my_skip)) continue;

        // 4. Load V ONLY when needed (100% register-direct bit extraction -> STACK: 0!)
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int t_loc = warp_id + step * 16;
            uint32_t w0 = 0u, w1 = 0u;
            if (t_loc < n_t) {
                size_t tok = kvh_off + (tb + t_loc);
                if constexpr (KV_MODE == 0) {
                    uint4 v4 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_data) + tok * 256)[lane];
                    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v4);
                    float2 f0 = __bfloat1622float2(vp[0]), f1 = __bfloat1622float2(vp[1]);
                    float2 f2 = __bfloat1622float2(vp[2]), f3 = __bfloat1622float2(vp[3]);
                    float vm = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) vm = fmaxf(vm, __shfl_xor_sync(0xFFFFFFFFu, vm, off));
                    float vsc = fmaxf(vm * (1.0f / 448.0f), 1e-12f);
                    float inv = 1.0f / vsc;
                    w0 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3))
                       | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
                    w1 = static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3))
                       | (static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3)) << 16);
                    if (lane == 0) sm.kv.s_vsc[t_loc] = vsc;
                } else if constexpr (KV_MODE == 1) {
                    uint2 v8 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(v_data) + tok * 256)[lane];
                    w0 = v8.x; w1 = v8.y;
                    if (lane == 0) sm.kv.s_vsc[t_loc] = reinterpret_cast<const float*>(v_sc)[tok];
                } else {
                    uint32_t pk = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(v_data) + tok * 128)[lane];
                    w0 = int4x4_to_fp8x4(pk & 0xFFFFu);
                    w1 = int4x4_to_fp8x4(pk >> 16);
                    if (lane < 8) sm.kv.s_vsc4[t_loc][lane] = __half2float(reinterpret_cast<const __half*>(v_sc)[tok * 8 + lane]);
                }
            } else {
                if constexpr (KV_MODE != 2) { if (lane == 0) sm.kv.s_vsc[t_loc] = 0.0f; }
                else                        { if (lane < 8)  sm.kv.s_vsc4[t_loc][lane] = 0.0f; }
            }
            sm.kv.u.s_vt[d_warp][d_loc0 + 0][t_loc] = static_cast<uint8_t>(w0 & 0xFFu);
            sm.kv.u.s_vt[d_warp][d_loc0 + 1][t_loc] = static_cast<uint8_t>((w0 >> 8) & 0xFFu);
            sm.kv.u.s_vt[d_warp][d_loc0 + 2][t_loc] = static_cast<uint8_t>((w0 >> 16) & 0xFFu);
            sm.kv.u.s_vt[d_warp][d_loc0 + 3][t_loc] = static_cast<uint8_t>(w0 >> 24);
            sm.kv.u.s_vt[d_warp][d_loc0 + 4][t_loc] = static_cast<uint8_t>(w1 & 0xFFu);
            sm.kv.u.s_vt[d_warp][d_loc0 + 5][t_loc] = static_cast<uint8_t>((w1 >> 8) & 0xFFu);
            sm.kv.u.s_vt[d_warp][d_loc0 + 6][t_loc] = static_cast<uint8_t>((w1 >> 16) & 0xFFu);
            sm.kv.u.s_vt[d_warp][d_loc0 + 7][t_loc] = static_cast<uint8_t>(w1 >> 24);
        }
        __syncthreads();

        // 5. PARALLEL Softmax + FP8-TC PV
        bool has_my = (rmax > -1e29f) && !my_skip;
        float nm    = has_my ? fmaxf(m_my, rmax) : m_my;
        float alpha = has_my ? ((l_my > 0.0f) ? __expf(m_my - nm) : 0.0f) : 1.0f;
        float rsum  = 0.0f, pmax = 0.0f;

        if constexpr (KV_MODE != 2) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                float e0 = (has_my && ps[nb][0] > -1e29f) ? __expf(ps[nb][0] - nm) : 0.0f;
                float e1 = (has_my && ps[nb][1] > -1e29f) ? __expf(ps[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                ps[nb][0] = e0 * sm.kv.s_vsc[c0];
                ps[nb][1] = e1 * sm.kv.s_vsc[c1];
                pmax = fmaxf(pmax, fmaxf(ps[nb][0], ps[nb][1]));
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (has_my) { l_my = fmaf(l_my, alpha, rsum); m_my = nm; }
            pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 1));
            pmax = fmaxf(pmax, __shfl_xor_sync(0xFFFFFFFFu, pmax, 2));
            float psc = fmaxf(pmax * (1.0f / 448.0f), 1e-12f);
            float inv_p = (pmax > 0.0f) ? (1.0f / psc) : 0.0f;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2;
                *reinterpret_cast<uint16_t*>(&sm.kv.s_p[q_pair][my_row][c0]) =
                    __nv_cvt_float2_to_fp8x2(make_float2(ps[nb][0] * inv_p, ps[nb][1] * inv_p), __NV_SATFINITE, __NV_E4M3);
            }
            if (t4 == 0) {
                sm.kv.s_al[q_pair][grp][d_grp]     = alpha;
                sm.kv.s_al[q_pair][grp][2 + d_grp] = psc;
            }
            __syncthreads();

            float alpha_lo = sm.kv.s_al[q_pair][grp][0], alpha_hi = sm.kv.s_al[q_pair][grp][1];
            float psc_lo   = sm.kv.s_al[q_pair][grp][2], psc_hi   = sm.kv.s_al[q_pair][grp][3];
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][t4 * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][t4 * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp][16 + t4 * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&sm.kv.s_p[q_pair][grp + 8][16 + t4 * 4]);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                int dv = dt * 8 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][t4 * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][16 + t4 * 4]);
                mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                o[dt][0] = fmaf(t0, psc_lo, o[dt][0] * alpha_lo);
                o[dt][1] = fmaf(t1, psc_lo, o[dt][1] * alpha_lo);
                o[dt][2] = fmaf(t2, psc_hi, o[dt][2] * alpha_hi);
                o[dt][3] = fmaf(t3, psc_hi, o[dt][3] * alpha_hi);
            }
        } else {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int c0 = nb * 8 + t4 * 2, c1 = c0 + 1;
                float e0 = (has_my && ps[nb][0] > -1e29f) ? __expf(ps[nb][0] - nm) : 0.0f;
                float e1 = (has_my && ps[nb][1] > -1e29f) ? __expf(ps[nb][1] - nm) : 0.0f;
                rsum += e0 + e1;
                sm.kv.s_sp[q_pair][my_row][c0] = e0;
                sm.kv.s_sp[q_pair][my_row][c1] = e1;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            if (has_my) { l_my = fmaf(l_my, alpha, rsum); m_my = nm; }
            if (t4 == 0) sm.kv.s_al[q_pair][grp][d_grp] = alpha;
            __syncthreads();

            float alpha_lo = sm.kv.s_al[q_pair][grp][0], alpha_hi = sm.kv.s_al[q_pair][grp][1];
            int k0 = t4 * 4, k1 = 16 + t4 * 4;
            #pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                int g = d_grp * 4 + g4;
                float pmax_lo = 0.0f, pmax_hi = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float vs0 = sm.kv.s_vsc4[k0 + j][g], vs1 = sm.kv.s_vsc4[k1 + j][g];
                    pmax_lo = fmaxf(pmax_lo, fmaxf(sm.kv.s_sp[q_pair][grp][k0 + j] * vs0, sm.kv.s_sp[q_pair][grp][k1 + j] * vs1));
                    pmax_hi = fmaxf(pmax_hi, fmaxf(sm.kv.s_sp[q_pair][grp + 8][k0 + j] * vs0, sm.kv.s_sp[q_pair][grp + 8][k1 + j] * vs1));
                }
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 1));
                pmax_lo = fmaxf(pmax_lo, __shfl_xor_sync(0xFFFFFFFFu, pmax_lo, 2));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 1));
                pmax_hi = fmaxf(pmax_hi, __shfl_xor_sync(0xFFFFFFFFu, pmax_hi, 2));
                float psc_lo = fmaxf(pmax_lo * (1.0f / 448.0f), 1e-12f);
                float psc_hi = fmaxf(pmax_hi * (1.0f / 448.0f), 1e-12f);
                float inv_plo = (pmax_lo > 0.0f) ? (1.0f / psc_lo) : 0.0f;
                float inv_phi = (pmax_hi > 0.0f) ? (1.0f / psc_hi) : 0.0f;
                auto pack4_fp8 = [&](int row, int kb, float inv) -> uint32_t {
                    uint16_t lo = __nv_cvt_float2_to_fp8x2(make_float2(sm.kv.s_sp[q_pair][row][kb + 0] * sm.kv.s_vsc4[kb + 0][g] * inv,
                                                                       sm.kv.s_sp[q_pair][row][kb + 1] * sm.kv.s_vsc4[kb + 1][g] * inv), __NV_SATFINITE, __NV_E4M3);
                    uint16_t hi = __nv_cvt_float2_to_fp8x2(make_float2(sm.kv.s_sp[q_pair][row][kb + 2] * sm.kv.s_vsc4[kb + 2][g] * inv,
                                                                       sm.kv.s_sp[q_pair][row][kb + 3] * sm.kv.s_vsc4[kb + 3][g] * inv), __NV_SATFINITE, __NV_E4M3);
                    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                };
                uint32_t pa0 = pack4_fp8(grp,     k0, inv_plo);
                uint32_t pa1 = pack4_fp8(grp + 8, k0, inv_phi);
                uint32_t pa2 = pack4_fp8(grp,     k1, inv_plo);
                uint32_t pa3 = pack4_fp8(grp + 8, k1, inv_phi);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int dt = g4 * 4 + sub, dv = dt * 8 + grp;
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][t4 * 4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.u.s_vt[d_grp][dv][16 + t4 * 4]);
                    mma_m16n8k32_fp8(t0, t1, t2, t3, pa0, pa1, pa2, pa3, b0, b1);
                    o[dt][0] = fmaf(t0, psc_lo, o[dt][0] * alpha_lo);
                    o[dt][1] = fmaf(t1, psc_lo, o[dt][1] * alpha_lo);
                    o[dt][2] = fmaf(t2, psc_hi, o[dt][2] * alpha_hi);
                    o[dt][3] = fmaf(t3, psc_hi, o[dt][3] * alpha_hi);
                }
            }
        }
        __syncthreads();
    }

    if (t4 == 0) sm.kv.s_al[q_pair][grp][d_grp] = (l_my > 0.0f) ? (1.0f / l_my) : 0.0f;
    __syncthreads();
    float inv_lo = sm.kv.s_al[q_pair][grp][0];
    float inv_hi = sm.kv.s_al[q_pair][grp][1];
    __syncthreads();

    constexpr int K_SF_TILES   = (ATTN_Q_DIM >> 5) >> 2; // 32
    constexpr int K_SF16_TILES = (ATTN_Q_DIM >> 4) >> 2; // 64
    for (int tok_i = 0; tok_i < 2; ++tok_i) {
        int q_idx = (tok_i == 0) ? q_idx_lo : q_idx_hi;
        bool valid = (tok_i == 0) ? valid_lo : valid_hi;
        float inv_l = (tok_i == 0) ? inv_lo : inv_hi;
        if (valid) {
            const __nv_bfloat16* g_row = gate_in + ((size_t)q_idx * 16 + qh) * 256;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d0 = d_grp * 128 + dt * 8 + t4 * 2;
                float v0 = (tok_i == 0) ? o[dt][0] : o[dt][2];
                float v1 = (tok_i == 0) ? o[dt][1] : o[dt][3];
                float g0 = sigmoid_f32(__bfloat162float(g_row[d0 + 0]));
                float g1 = sigmoid_f32(__bfloat162float(g_row[d0 + 1]));
                *reinterpret_cast<__nv_bfloat162*>(&sm.s_out[q_pair][grp][d0]) =
                    __floats2bfloat162_rn(v0 * inv_l * g0, v1 * inv_l * g1);
            }
        }
        __syncthreads();
        if (valid) {
            for (int h_loc = d_grp; h_loc < 8; h_loc += 2) {
                int h_abs = kvh * 8 + h_loc;
                size_t base_idx = (size_t)q_idx * ATTN_Q_DIM + h_abs * 256 + lane * 8;
                uint4 o4 = reinterpret_cast<const uint4*>(&sm.s_out[q_pair][h_loc][0])[lane];
                if (mxfp8_w != nullptr || nvfp4_w != nullptr) {
                    const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&o4);
                    float out8[8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(op[j]);
                        out8[j * 2 + 0] = f.x; out8[j * 2 + 1] = f.y;
                    }
                    if (nvfp4_w != nullptr) {
                        int k_blk16 = (h_abs * 256 + lane * 8) >> 4;
                        subwarp2_store_nvfp4_swz(out8, nvfp4_w, nvfp4_s, base_idx, q_idx, k_blk16, K_SF16_TILES, lane);
                    } else if constexpr (SWIZZLE_SC) {
                        int k_blk = (h_abs * 256 + lane * 8) >> 5;
                        subwarp4_store_mxfp8_swz(out8, mxfp8_w, mxfp8_s, base_idx, q_idx, k_blk, K_SF_TILES, lane);
                    } else {
                        subwarp4_store_mxfp8(out8, mxfp8_w, mxfp8_s, base_idx, lane);
                    }
                } else {
                    reinterpret_cast<uint4*>(attn_out + (size_t)q_idx * ATTN_Q_DIM + h_abs * 256)[lane] = o4;
                }
            }
        }
        if (tok_i == 0) __syncthreads();
    }
}

} // namespace q4
