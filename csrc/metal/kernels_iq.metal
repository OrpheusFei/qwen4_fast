#include <metal_stdlib>
using namespace metal;

#include "ggml_iq_tables_metal.h"

// ============================================================================
// Constants (matching csrc/model_format_iq.hpp)
// ============================================================================
constant uint GGML_TYPE_F32     = 0;
constant uint GGML_TYPE_F16     = 1;
constant uint GGML_TYPE_Q4_0    = 2;
constant uint GGML_TYPE_Q8_0    = 8;
constant uint GGML_TYPE_Q4_K    = 12;
constant uint GGML_TYPE_Q5_K    = 13;
constant uint GGML_TYPE_Q6_K    = 14;
constant uint GGML_TYPE_IQ2_XXS = 16;
constant uint GGML_TYPE_IQ2_XS  = 17;
constant uint GGML_TYPE_IQ3_XXS = 18;
constant uint GGML_TYPE_IQ4_NL  = 20;
constant uint GGML_TYPE_IQ3_S   = 21;
constant uint GGML_TYPE_IQ2_S   = 22;
constant uint GGML_TYPE_IQ4_XS  = 23;
constant uint GGML_TYPE_IQ1_M   = 29;
constant uint GGML_TYPE_BF16    = 30;

constant int HIDDEN_SIZE    = 2048;
constant int HC_DIM         = 8192;
constant int VOCAB_SIZE     = 248320;
constant int NUM_EXPERTS    = 256;
constant int TOP_K          = 8;
constant int MOE_INTER      = 512;
constant int GDN_QKV_DIM    = 8192;
constant int ATTN_ROPE_DIM  = 64;
constant int DF_SLIDING_WIN = 2048;
constant int DF_TOPK_BLOCKS = 256;
constant float RMS_NORM_EPS = 1e-6f;

struct ExpLoc {
    uint64_t offset;
    uint32_t slab;
    uint32_t pad;
};

// ============================================================================
// Low-level safe unaligned readers (2-byte aligned GGML blocks) & activations
// ============================================================================
inline float silu_f32(float x)    { return x / (1.0f + exp(-x)); }
inline float sigmoid_f32(float x) { return 1.0f / (1.0f + exp(-x)); }

inline uint16_t rd_u16(device const uchar* p) {
    return *(device const uint16_t*)p;
}
inline float rd_half(device const uchar* p) {
    return float(*(device const half*)p);
}
inline uint32_t rd_u32_b2(device const uchar* p) {
    device const uint16_t* p16 = (device const uint16_t*)p;
    return uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
}
inline void get_scale_min_k4(int j, device const uchar* q, thread uint8_t& d, thread uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

inline device const uchar* resolve_exp_ptr(
    ExpLoc loc,
    device const uchar* slab0,
    device const uchar* slab1,
    device const uchar* slab2,
    device const uchar* stage
) {
    if (loc.slab == 0) return slab0 + loc.offset;
    if (loc.slab == 1) return slab1 + loc.offset;
    if (loc.slab == 2) return slab2 + loc.offset;
    return stage + loc.offset;
}

// ============================================================================
// 1. Exact Direct-BF16 Multi-Token Dot Products over 32-elem sub-block `sub8`
//    Each lane `sub8` in [0..7] owns 32 elements of super-block `kbx`:
//    [kbx*256 + sub8*32 .. kbx*256 + sub8*32 + 31].
//    Weights are unpacked ONCE and dotted against all `BT` tokens in registers!
//    Guaranteed 100% bit-exact identical across BT=1 and BT=8!
// ============================================================================
template<uint GTYPE, uint BT>
inline void dot256_sub8_bf16(
    device const uchar* row_ptr,
    int kbx, int sub8,
    device const bfloat* X,
    int K, int active_B,
    thread float acc[BT]
) {
    const int k_base = kbx * 256 + sub8 * 32;

    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        device const uchar* b = row_ptr + (kbx * 8 + sub8) * 34;
        const float d = rd_half(b);
        device const int8_t* qs = (device const int8_t*)(b + 2);
        for (int j = 0; j < 32; j += 4) {
            float w0 = float(qs[j + 0]), w1 = float(qs[j + 1]);
            float w2 = float(qs[j + 2]), w3 = float(qs[j + 3]);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + j;
                    float s = fma(w0, float(xp[0]), fma(w1, float(xp[1]), fma(w2, float(xp[2]), w3 * float(xp[3]))));
                    acc[t] = fma(d, s, acc[t]);
                }
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        device const uchar* b = row_ptr + (kbx * 8 + sub8) * 18;
        const float d = rd_half(b);
        device const uchar* qs = b + 2;
        for (int j = 0; j < 16; j += 4) {
            uchar q0 = qs[j + 0], q1 = qs[j + 1], q2 = qs[j + 2], q3 = qs[j + 3];
            float l0 = float(int(q0 & 0xF) - 8), h0 = float(int(q0 >> 4) - 8);
            float l1 = float(int(q1 & 0xF) - 8), h1 = float(int(q1 >> 4) - 8);
            float l2 = float(int(q2 & 0xF) - 8), h2 = float(int(q2 >> 4) - 8);
            float l3 = float(int(q3 & 0xF) - 8), h3 = float(int(q3 >> 4) - 8);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xl = X + (size_t)t * K + k_base + j;
                    device const bfloat* xh = xl + 16;
                    float s = fma(l0, float(xl[0]), fma(l1, float(xl[1]), fma(l2, float(xl[2]), fma(l3, float(xl[3]),
                              fma(h0, float(xh[0]), fma(h1, float(xh[1]), fma(h2, float(xh[2]), h3 * float(xh[3]))))))));
                    acc[t] = fma(d, s, acc[t]);
                }
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_NL) {
        device const uchar* b = row_ptr + (kbx * 8 + sub8) * 18;
        const float d = rd_half(b);
        device const uchar* qs = b + 2;
        for (int j = 0; j < 16; j += 4) {
            uchar q0 = qs[j + 0], q1 = qs[j + 1], q2 = qs[j + 2], q3 = qs[j + 3];
            float l0 = float(kvalues_iq4nl[q0 & 0xF]), h0 = float(kvalues_iq4nl[q0 >> 4]);
            float l1 = float(kvalues_iq4nl[q1 & 0xF]), h1 = float(kvalues_iq4nl[q1 >> 4]);
            float l2 = float(kvalues_iq4nl[q2 & 0xF]), h2 = float(kvalues_iq4nl[q2 >> 4]);
            float l3 = float(kvalues_iq4nl[q3 & 0xF]), h3 = float(kvalues_iq4nl[q3 >> 4]);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xl = X + (size_t)t * K + k_base + j;
                    device const bfloat* xh = xl + 16;
                    float s = fma(l0, float(xl[0]), fma(l1, float(xl[1]), fma(l2, float(xl[2]), fma(l3, float(xl[3]),
                              fma(h0, float(xh[0]), fma(h1, float(xh[1]), fma(h2, float(xh[2]), h3 * float(xh[3]))))))));
                    acc[t] = fma(d, s, acc[t]);
                }
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        device const uchar* b = row_ptr + kbx * 136;
        const float d_base = rd_half(b);
        const uint16_t scales_h = rd_u16(b + 2);
        device const uchar* scales_l = b + 4;
        device const uchar* qs = b + 8 + sub8 * 16;
        const int ls = ((scales_l[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0xF)
                     | (((scales_h >> (2 * sub8)) & 3) << 4);
        const float d = d_base * float(ls - 32);
        for (int j = 0; j < 16; j += 4) {
            uchar q0 = qs[j + 0], q1 = qs[j + 1], q2 = qs[j + 2], q3 = qs[j + 3];
            float l0 = float(kvalues_iq4nl[q0 & 0xF]), h0 = float(kvalues_iq4nl[q0 >> 4]);
            float l1 = float(kvalues_iq4nl[q1 & 0xF]), h1 = float(kvalues_iq4nl[q1 >> 4]);
            float l2 = float(kvalues_iq4nl[q2 & 0xF]), h2 = float(kvalues_iq4nl[q2 >> 4]);
            float l3 = float(kvalues_iq4nl[q3 & 0xF]), h3 = float(kvalues_iq4nl[q3 >> 4]);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xl = X + (size_t)t * K + k_base + j;
                    device const bfloat* xh = xl + 16;
                    float s = fma(l0, float(xl[0]), fma(l1, float(xl[1]), fma(l2, float(xl[2]), fma(l3, float(xl[3]),
                              fma(h0, float(xh[0]), fma(h1, float(xh[1]), fma(h2, float(xh[2]), h3 * float(xh[3]))))))));
                    acc[t] = fma(d, s, acc[t]);
                }
            }
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        device const uchar* b = row_ptr + kbx * 144;
        const float dm_x = rd_half(b);
        const float dm_y = rd_half(b + 2);
        uint8_t sc, m;
        get_scale_min_k4(sub8, b + 4, sc, m);
        const float d_sc = dm_x * float(sc);
        const float d_m  = dm_y * float(m);
        const int chunk = sub8 >> 1;
        const int shift = (sub8 & 1) * 4;
        device const uchar* qs = b + 16 + chunk * 32;
        float sumq[BT], sumx[BT];
        for (uint t = 0; t < BT; ++t) { sumq[t] = 0.0f; sumx[t] = 0.0f; }
        for (int j = 0; j < 32; j += 4) {
            float w0 = float((qs[j + 0] >> shift) & 0xF);
            float w1 = float((qs[j + 1] >> shift) & 0xF);
            float w2 = float((qs[j + 2] >> shift) & 0xF);
            float w3 = float((qs[j + 3] >> shift) & 0xF);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + j;
                    float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
                    sumq[t] = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, sumq[t]))));
                    sumx[t] += (x0 + x1) + (x2 + x3);
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d_sc, sumq[t], fma(-d_m, sumx[t], acc[t]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        device const uchar* b = row_ptr + kbx * 176;
        const float dm_x = rd_half(b);
        const float dm_y = rd_half(b + 2);
        uint8_t sc, m;
        get_scale_min_k4(sub8, b + 4, sc, m);
        const float d_sc = dm_x * float(sc);
        const float d_m  = dm_y * float(m);
        const int chunk = sub8 >> 1;
        const int shift = (sub8 & 1) * 4;
        const uint8_t hm = uint8_t(1u << sub8);
        device const uchar* qh = b + 16;
        device const uchar* ql = b + 48 + chunk * 32;
        float sumq[BT], sumx[BT];
        for (uint t = 0; t < BT; ++t) { sumq[t] = 0.0f; sumx[t] = 0.0f; }
        for (int j = 0; j < 32; j += 4) {
            float w0 = float(((ql[j + 0] >> shift) & 0xF) + ((qh[j + 0] & hm) ? 16 : 0));
            float w1 = float(((ql[j + 1] >> shift) & 0xF) + ((qh[j + 1] & hm) ? 16 : 0));
            float w2 = float(((ql[j + 2] >> shift) & 0xF) + ((qh[j + 2] & hm) ? 16 : 0));
            float w3 = float(((ql[j + 3] >> shift) & 0xF) + ((qh[j + 3] & hm) ? 16 : 0));
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + j;
                    float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
                    sumq[t] = fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, sumq[t]))));
                    sumx[t] += (x0 + x1) + (x2 + x3);
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d_sc, sumq[t], fma(-d_m, sumx[t], acc[t]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        device const uchar* b = row_ptr + kbx * 210;
        const int ip = sub8 >> 2;
        const int qg = sub8 & 3;
        const int ql_off = 64 * ip + 32 * (qg & 1);
        const int ql_sh  = (qg >= 2) ? 4 : 0;
        const int qh_off = 32 * ip;
        const int qh_sh  = 2 * qg;
        device const uchar* ql = b + ql_off;
        device const uchar* qh = b + 128 + qh_off;
        device const int8_t* scales = (device const int8_t*)(b + 192);
        const float d6  = rd_half(b + 208);
        const float sc0 = d6 * float(scales[2 * sub8 + 0]);
        const float sc1 = d6 * float(scales[2 * sub8 + 1]);
        float s0[BT], s1[BT];
        for (uint t = 0; t < BT; ++t) { s0[t] = 0.0f; s1[t] = 0.0f; }
        for (int j = 0; j < 16; j += 4) {
            float w0 = float(int(((ql[j + 0] >> ql_sh) & 0xF) | (((qh[j + 0] >> qh_sh) & 3) << 4)) - 32);
            float w1 = float(int(((ql[j + 1] >> ql_sh) & 0xF) | (((qh[j + 1] >> qh_sh) & 3) << 4)) - 32);
            float w2 = float(int(((ql[j + 2] >> ql_sh) & 0xF) | (((qh[j + 2] >> qh_sh) & 3) << 4)) - 32);
            float w3 = float(int(((ql[j + 3] >> ql_sh) & 0xF) | (((qh[j + 3] >> qh_sh) & 3) << 4)) - 32);
            float u0 = float(int(((ql[j + 16] >> ql_sh) & 0xF) | (((qh[j + 16] >> qh_sh) & 3) << 4)) - 32);
            float u1 = float(int(((ql[j + 17] >> ql_sh) & 0xF) | (((qh[j + 17] >> qh_sh) & 3) << 4)) - 32);
            float u2 = float(int(((ql[j + 18] >> ql_sh) & 0xF) | (((qh[j + 18] >> qh_sh) & 3) << 4)) - 32);
            float u3 = float(int(((ql[j + 19] >> ql_sh) & 0xF) | (((qh[j + 19] >> qh_sh) & 3) << 4)) - 32);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* x0 = X + (size_t)t * K + k_base + j;
                    device const bfloat* x1 = x0 + 16;
                    s0[t] = fma(w0, float(x0[0]), fma(w1, float(x0[1]), fma(w2, float(x0[2]), fma(w3, float(x0[3]), s0[t]))));
                    s1[t] = fma(u0, float(x1[0]), fma(u1, float(x1[1]), fma(u2, float(x1[2]), fma(u3, float(x1[3]), s1[t]))));
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(sc0, s0[t], fma(sc1, s1[t], acc[t]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        device const uchar* b = row_ptr + kbx * 98;
        const float d_base = rd_half(b);
        device const uchar* qs = b + 2;
        device const uchar* q3 = qs + 8 * sub8;
        const uint32_t aux32 = rd_u32_b2(qs + 64 + 4 * sub8);
        const float d = d_base * (0.5f + float(aux32 >> 28)) * 0.5f;
        float sumf[BT];
        for (uint t = 0; t < BT; ++t) sumf[t] = 0.0f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = iq3xxs_grid[q3[2 * l + 0]];
            const uint32_t g1 = iq3xxs_grid[q3[2 * l + 1]];
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            float w0 = float((g0 >>  0) & 0xFFu) * ((signs & 0x01u) ? -1.0f : 1.0f);
            float w1 = float((g0 >>  8) & 0xFFu) * ((signs & 0x02u) ? -1.0f : 1.0f);
            float w2 = float((g0 >> 16) & 0xFFu) * ((signs & 0x04u) ? -1.0f : 1.0f);
            float w3 = float((g0 >> 24) & 0xFFu) * ((signs & 0x08u) ? -1.0f : 1.0f);
            float w4 = float((g1 >>  0) & 0xFFu) * ((signs & 0x10u) ? -1.0f : 1.0f);
            float w5 = float((g1 >>  8) & 0xFFu) * ((signs & 0x20u) ? -1.0f : 1.0f);
            float w6 = float((g1 >> 16) & 0xFFu) * ((signs & 0x40u) ? -1.0f : 1.0f);
            float w7 = float((g1 >> 24) & 0xFFu) * ((signs & 0x80u) ? -1.0f : 1.0f);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + 8 * l;
                    sumf[t] = fma(w0, float(xp[0]), fma(w1, float(xp[1]), fma(w2, float(xp[2]), fma(w3, float(xp[3]),
                              fma(w4, float(xp[4]), fma(w5, float(xp[5]), fma(w6, float(xp[6]), fma(w7, float(xp[7]), sumf[t]))))))));
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d, sumf[t], acc[t]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        device const uchar* b = row_ptr + kbx * 110;
        const float d_base = rd_half(b);
        device const uchar* qs = b + 2 + 8 * sub8;
        const uint qhv = uint(b[66 + sub8]);
        device const uchar* sgn = b + 74 + 4 * sub8;
        const float d = d_base * float(1 + 2 * ((b[106 + (sub8 >> 1)] >> ((sub8 & 1) << 2)) & 0xF));
        float sumf[BT];
        for (uint t = 0; t < BT; ++t) sumf[t] = 0.0f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = iq3s_grid[qs[2 * l + 0] | ((qhv << (8 - 2 * l)) & 256u)];
            const uint32_t g1 = iq3s_grid[qs[2 * l + 1] | ((qhv << (7 - 2 * l)) & 256u)];
            const uint8_t signs = sgn[l];
            float w0 = float((g0 >>  0) & 0xFFu) * ((signs & 0x01u) ? -1.0f : 1.0f);
            float w1 = float((g0 >>  8) & 0xFFu) * ((signs & 0x02u) ? -1.0f : 1.0f);
            float w2 = float((g0 >> 16) & 0xFFu) * ((signs & 0x04u) ? -1.0f : 1.0f);
            float w3 = float((g0 >> 24) & 0xFFu) * ((signs & 0x08u) ? -1.0f : 1.0f);
            float w4 = float((g1 >>  0) & 0xFFu) * ((signs & 0x10u) ? -1.0f : 1.0f);
            float w5 = float((g1 >>  8) & 0xFFu) * ((signs & 0x20u) ? -1.0f : 1.0f);
            float w6 = float((g1 >> 16) & 0xFFu) * ((signs & 0x40u) ? -1.0f : 1.0f);
            float w7 = float((g1 >> 24) & 0xFFu) * ((signs & 0x80u) ? -1.0f : 1.0f);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + 8 * l;
                    sumf[t] = fma(w0, float(xp[0]), fma(w1, float(xp[1]), fma(w2, float(xp[2]), fma(w3, float(xp[3]),
                              fma(w4, float(xp[4]), fma(w5, float(xp[5]), fma(w6, float(xp[6]), fma(w7, float(xp[7]), sumf[t]))))))));
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d, sumf[t], acc[t]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        device const uchar* b = row_ptr + kbx * 82;
        const float db = rd_half(b);
        device const uchar* qs = b + 2;
        const uint qhv = uint(b[66 + sub8]);
        const uint scb = uint(b[74 + sub8]);
        const float d0 = db * (0.5f + float(scb & 0xFu)) * 0.25f;
        const float d1 = db * (0.5f + float(scb >> 4))   * 0.25f;
        float s0[BT], s1[BT];
        for (uint t = 0; t < BT; ++t) { s0[t] = 0.0f; s1[t] = 0.0f; }
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2s_grid[qs[4 * sub8 + l] | ((qhv << (8 - 2 * l)) & 0x300u)];
            const uint8_t signs = qs[32 + 4 * sub8 + l];
            float w[8];
            for (int j = 0; j < 8; ++j) w[j] = float((g >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + 8 * l;
                    float dp = fma(w[0], float(xp[0]), fma(w[1], float(xp[1]), fma(w[2], float(xp[2]), fma(w[3], float(xp[3]),
                               fma(w[4], float(xp[4]), fma(w[5], float(xp[5]), fma(w[6], float(xp[6]), w[7] * float(xp[7]))))))));
                    if (l < 2) s0[t] += dp; else s1[t] += dp;
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d0, s0[t], fma(d1, s1[t], acc[t]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        device const uchar* b = row_ptr + kbx * 74;
        const float db = rd_half(b);
        device const uchar* qs = b + 2;
        const uint scb = uint(b[66 + sub8]);
        const float d0 = db * (0.5f + float(scb & 0xFu)) * 0.25f;
        const float d1 = db * (0.5f + float(scb >> 4))   * 0.25f;
        float s0[BT], s1[BT];
        for (uint t = 0; t < BT; ++t) { s0[t] = 0.0f; s1[t] = 0.0f; }
        for (int l = 0; l < 4; ++l) {
            const uint16_t q2 = rd_u16(qs + (4 * sub8 + l) * 2);
            const uint64_t g = iq2xs_grid[q2 & 511u];
            const uint8_t signs = ksigns_iq2xs[q2 >> 9];
            float w[8];
            for (int j = 0; j < 8; ++j) w[j] = float((g >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + 8 * l;
                    float dp = fma(w[0], float(xp[0]), fma(w[1], float(xp[1]), fma(w[2], float(xp[2]), fma(w[3], float(xp[3]),
                               fma(w[4], float(xp[4]), fma(w[5], float(xp[5]), fma(w[6], float(xp[6]), w[7] * float(xp[7]))))))));
                    if (l < 2) s0[t] += dp; else s1[t] += dp;
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d0, s0[t], fma(d1, s1[t], acc[t]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        device const uchar* b = row_ptr + kbx * 66;
        const float db = rd_half(b);
        device const uchar* aux8 = b + 2 + sub8 * 8;
        const uint32_t aux32 = rd_u32_b2(b + 2 + sub8 * 8 + 4);
        const float d = db * (0.5f + float(aux32 >> 28)) * 0.25f;
        float sumf[BT];
        for (uint t = 0; t < BT; ++t) sumf[t] = 0.0f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq2xxs_grid[aux8[l]];
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            float w[8];
            for (int j = 0; j < 8; ++j) w[j] = float((g >> (8 * j)) & 0xFFu) * ((signs & (1u << j)) ? -1.0f : 1.0f);
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + 8 * l;
                    sumf[t] = fma(w[0], float(xp[0]), fma(w[1], float(xp[1]), fma(w[2], float(xp[2]), fma(w[3], float(xp[3]),
                              fma(w[4], float(xp[4]), fma(w[5], float(xp[5]), fma(w[6], float(xp[6]), fma(w[7], float(xp[7]), sumf[t]))))))));
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d, sumf[t], acc[t]);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        device const uchar* b = row_ptr + kbx * 56;
        device const uchar* qs = b;
        device const uchar* qh = b + 32;
        device const uchar* sc = b + 48;
        const uint16_t sc0 = rd_u16(sc + 0), sc1 = rd_u16(sc + 2), sc2 = rd_u16(sc + 4), sc3 = rd_u16(sc + 6);
        const uint16_t su16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const float db = float(as_type<half>(su16));
        const uint tmp = rd_u16(sc + (sub8 >> 1) * 2) >> (6 * (sub8 & 1));
        const float d0 = db * float(2 * ((tmp >> 0) & 7u) + 1);
        const float d1 = db * float(2 * ((tmp >> 3) & 7u) + 1);
        float s0[BT], s1[BT];
        for (uint t = 0; t < BT; ++t) { s0[t] = 0.0f; s1[t] = 0.0f; }
        for (int l = 0; l < 4; ++l) {
            const uint qhl = uint(qh[2 * sub8 + (l >> 1)]) >> (4 * (l & 1));
            const uint32_t g32 = iq1s_grid_gpu[qs[4 * sub8 + l] | ((qhl & 7u) << 8)];
            const float delta = (qhl & 8u) ? (-1.0f - 0.125f) : (-1.0f + 0.125f);
            float w0 = float((g32 >>  0) & 0xFu) + delta;
            float w1 = float((g32 >>  8) & 0xFu) + delta;
            float w2 = float((g32 >> 16) & 0xFu) + delta;
            float w3 = float((g32 >> 24) & 0xFu) + delta;
            float w4 = float((g32 >>  4) & 0xFu) + delta;
            float w5 = float((g32 >> 12) & 0xFu) + delta;
            float w6 = float((g32 >> 20) & 0xFu) + delta;
            float w7 = float((g32 >> 28) & 0xFu) + delta;
            for (uint t = 0; t < BT; ++t) {
                if ((int)t < active_B) {
                    device const bfloat* xp = X + (size_t)t * K + k_base + 8 * l;
                    float dp = fma(w0, float(xp[0]), fma(w1, float(xp[1]), fma(w2, float(xp[2]), fma(w3, float(xp[3]),
                               fma(w4, float(xp[4]), fma(w5, float(xp[5]), fma(w6, float(xp[6]), w7 * float(xp[7]))))))));
                    if (l < 2) s0[t] += dp; else s1[t] += dp;
                }
            }
        }
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) acc[t] = fma(d0, s0[t], fma(d1, s1[t], acc[t]));
        }
    }
}

// ============================================================================
// 2. General Quantized / BF16 / F32 Multi-Token MatVec (BT = 1 or BT = 8)
//    4 SIMD groups (128 threads) per threadgroup = 4 output rows!
//    Grid: (ceil(N / 4), ceil(B / BT), 1), Threadgroup: (128, 1, 1)
// ============================================================================
struct MmvParams {
    int N;
    int K;
    uint32_t row_bytes;
    int B;
};

template<uint GTYPE, uint BT, bool OUT_F32>
kernel void k_ggml_mmv(
    device const uchar* W       [[buffer(0)]],
    device const bfloat* X      [[buffer(1)]],
    device uchar* Y             [[buffer(2)]],
    constant MmvParams& p       [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int row = int(tgid.x) * 4 + int(sgid);
    if (row >= p.N) return;
    int b0 = int(tgid.y) * int(BT);
    int active_B = min(int(BT), p.B - b0);
    if (active_B <= 0) return;

    device const uchar* rp = W + (size_t)row * p.row_bytes;
    device const bfloat* x_base = X + (size_t)b0 * p.K;
    int n_sb = p.K >> 8;
    int sub8 = int(lane) & 7;
    int sb0  = int(lane) >> 3; // 0..3

    float acc[BT];
    for (uint t = 0; t < BT; ++t) acc[t] = 0.0f;
    for (int kbx = sb0; kbx < n_sb; kbx += 4) {
        dot256_sub8_bf16<GTYPE, BT>(rp, kbx, sub8, x_base, p.K, active_B, acc);
    }
    for (uint t = 0; t < BT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0 && (int)t < active_B) {
            size_t idx = (size_t)(b0 + (int)t) * p.N + row;
            if constexpr (OUT_F32) ((device float*)Y)[idx] = s;
            else                   ((device bfloat*)Y)[idx] = bfloat(s);
        }
    }
}

template<uint BT, bool OUT_F32>
kernel void k_bf16_mmv(
    device const bfloat* W      [[buffer(0)]],
    device const bfloat* X      [[buffer(1)]],
    device uchar* Y             [[buffer(2)]],
    constant MmvParams& p       [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int row = int(tgid.x) * 4 + int(sgid);
    if (row >= p.N) return;
    int b0 = int(tgid.y) * int(BT);
    int active_B = min(int(BT), p.B - b0);
    if (active_B <= 0) return;

    device const bfloat* wp = W + (size_t)row * p.K;
    device const bfloat* xb = X + (size_t)b0 * p.K;
    float acc[BT];
    for (uint t = 0; t < BT; ++t) acc[t] = 0.0f;

    for (int k = int(lane) * 4; k < p.K; k += 128) {
        float w0 = float(wp[k + 0]), w1 = float(wp[k + 1]);
        float w2 = float(wp[k + 2]), w3 = float(wp[k + 3]);
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) {
                device const bfloat* xp = xb + (size_t)t * p.K + k;
                acc[t] = fma(w0, float(xp[0]), fma(w1, float(xp[1]), fma(w2, float(xp[2]), fma(w3, float(xp[3]), acc[t]))));
            }
        }
    }
    for (uint t = 0; t < BT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0 && (int)t < active_B) {
            size_t idx = (size_t)(b0 + (int)t) * p.N + row;
            if constexpr (OUT_F32) ((device float*)Y)[idx] = s;
            else                   ((device bfloat*)Y)[idx] = bfloat(s);
        }
    }
}

template<uint BT, bool OUT_F32>
kernel void k_f32_mmv(
    device const float* W       [[buffer(0)]],
    device const bfloat* X      [[buffer(1)]],
    device uchar* Y             [[buffer(2)]],
    constant MmvParams& p       [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int row = int(tgid.x) * 4 + int(sgid);
    if (row >= p.N) return;
    int b0 = int(tgid.y) * int(BT);
    int active_B = min(int(BT), p.B - b0);
    if (active_B <= 0) return;

    device const float* wp = W + (size_t)row * p.K;
    device const bfloat* xb = X + (size_t)b0 * p.K;
    float acc[BT];
    for (uint t = 0; t < BT; ++t) acc[t] = 0.0f;

    for (int k = int(lane) * 4; k < p.K; k += 128) {
        float4 wv = *(device const float4*)(wp + k);
        for (uint t = 0; t < BT; ++t) {
            if ((int)t < active_B) {
                device const bfloat* xp = xb + (size_t)t * p.K + k;
                acc[t] = fma(wv.x, float(xp[0]), fma(wv.y, float(xp[1]), fma(wv.z, float(xp[2]), fma(wv.w, float(xp[3]), acc[t]))));
            }
        }
    }
    for (uint t = 0; t < BT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0 && (int)t < active_B) {
            size_t idx = (size_t)(b0 + (int)t) * p.N + row;
            if constexpr (OUT_F32) ((device float*)Y)[idx] = s;
            else                   ((device bfloat*)Y)[idx] = bfloat(s);
        }
    }
}

// ============================================================================
// 3. Core Qwen4 Ops (Embed Widen, Hyper-Connections, PLE, Shared Expert)
// ============================================================================
kernel void k_embed_widen(
    device const bfloat* emb_in [[buffer(0)]], // [B, 2048]
    device bfloat* hyper_out    [[buffer(1)]], // [B, 8192]
    uint2 gid                   [[thread_position_in_grid]]
) {
    int d = int(gid.x);
    int b = int(gid.y);
    if (d >= HIDDEN_SIZE) return;
    bfloat v = emb_in[(size_t)b * HIDDEN_SIZE + d];
    device bfloat* dst = hyper_out + (size_t)b * HC_DIM;
    dst[0 * HIDDEN_SIZE + d] = v;
    dst[1 * HIDDEN_SIZE + d] = v;
    dst[2 * HIDDEN_SIZE + d] = v;
    dst[3 * HIDDEN_SIZE + d] = v;
}

// Direct Grouped RMSNorm (F32 weight [8192])
// Grid: (B, 4, 1), Threadgroup: (256, 1, 1) -> 8 dims/thread
kernel void k_grouped_rmsnorm_2048(
    device const bfloat* x      [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x);
    int s = int(tgid.y);
    device const bfloat* xp = x + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
    device const float*  wp = weight + s * HIDDEN_SIZE + tid * 8;

    float xf[8], sq = 0.0f;
    for (int j = 0; j < 8; ++j) {
        xf[j] = float(xp[j]);
        sq = fma(xf[j], xf[j], sq);
    }
    sq = simd_sum(sq);
    threadgroup float sm[8];
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = rsqrt(tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device bfloat* op = out + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
    for (int j = 0; j < 8; ++j) {
        op[j] = bfloat(xf[j] * inv * wp[j]);
    }
}

// HC Down-Inject: silu(in[0..255] * 0.25), inj[0..3] = 2 * sigmoid(in[256..259] * 0.25)
// Grid: (B, 1, 1), Threadgroup: (256, 1, 1)
kernel void k_hc_down_silu_inj(
    device const float* down_inj [[buffer(0)]],
    device bfloat* down_bf       [[buffer(1)]],
    device float* inj_out        [[buffer(2)]],
    constant int& in_stride      [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    device const float* src = down_inj + (size_t)b * in_stride;
    down_bf[(size_t)b * 256 + tid] = bfloat(silu_f32(src[tid] * 0.25f));
    if (tid < 4 && in_stride >= 260) {
        inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(src[256 + tid] * 0.25f);
    }
}

// HC Mix Finalize: mixed[d] = 0.25 * sum_{s=0..3} sigmoid(up[s, d]) * normed[s, d]
// Grid: (B, 1, 1), Threadgroup: (256, 1, 1)
kernel void k_hc_mix_finalize(
    device const bfloat* normed [[buffer(0)]],
    device const bfloat* up_out [[buffer(1)]],
    device bfloat* mixed_out    [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int s = 0; s < 4; ++s) {
        device const bfloat* np = normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
        device const bfloat* up = up_out + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
        for (int j = 0; j < 8; ++j) {
            acc[j] = fma(sigmoid_f32(float(up[j])), float(np[j]), acc[j]);
        }
    }
    device bfloat* op = mixed_out + (size_t)b * HIDDEN_SIZE + tid * 8;
    for (int j = 0; j < 8; ++j) op[j] = bfloat(acc[j] * 0.25f);
}

// Fused HC Combine (+ optional MoE[8]+Shared merge + optional cvec) + Next RMSNorm!
// Grid: (B, 4, 1), Threadgroup: (256, 1, 1)
struct HcCombineParams {
    int is_moe;
    int has_cvec;
    float cvec_scale;
    int has_next_norm;
};

kernel void k_hc_combine_cvec_norm(
    device bfloat* hyper_io       [[buffer(0)]],
    device const bfloat* blk_out  [[buffer(1)]],
    device const float* moe_part8 [[buffer(2)]],
    device const bfloat* sh_out   [[buffer(3)]],
    device const float* sh_gate   [[buffer(4)]],
    device const float* inj_w     [[buffer(5)]],
    device const float* cvec_dir  [[buffer(6)]],
    device const float* next_nw   [[buffer(7)]],
    device bfloat* next_normed    [[buffer(8)]],
    constant HcCombineParams& p   [[buffer(9)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x);
    int s = int(tgid.y);
    float iw = inj_w[(size_t)b * 4 + s];
    device bfloat* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;

    float bf[8];
    if (p.is_moe != 0) {
        float sg = sigmoid_f32(sh_gate[b]);
        device const bfloat* sp = sh_out + (size_t)b * HIDDEN_SIZE + tid * 8;
        float mf[8] = {0,0,0,0,0,0,0,0};
        for (int k = 0; k < TOP_K; ++k) {
            device const float* mp = moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE + tid * 8;
            for (int j = 0; j < 8; ++j) mf[j] += mp[j];
        }
        for (int j = 0; j < 8; ++j) {
            bf[j] = float(bfloat(mf[j] + float(sp[j]) * sg));
        }
    } else {
        device const bfloat* bp = blk_out + (size_t)b * HIDDEN_SIZE + tid * 8;
        for (int j = 0; j < 8; ++j) bf[j] = float(bp[j]);
    }

    float xf[8];
    for (int j = 0; j < 8; ++j) {
        xf[j] = float(bfloat(fma(bf[j], iw, float(hp[j]))));
    }

    threadgroup float sm[8];
    if (p.has_cvec != 0 && p.cvec_scale != 0.0f) {
        device const float* vp = cvec_dir + tid * 8;
        float dp = 0.0f;
        for (int j = 0; j < 8; ++j) dp = fma(xf[j], vp[j], dp);
        dp = simd_sum(dp);
        if (lane == 0) sm[sgid] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
            sm[0] = tot * p.cvec_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float proj = sm[0];
        for (int j = 0; j < 8; ++j) xf[j] -= proj * vp[j];
    }

    float sq = 0.0f;
    for (int j = 0; j < 8; ++j) {
        bfloat y = bfloat(xf[j]);
        hp[j] = y;
        float yf = float(y);
        xf[j] = yf;
        sq = fma(yf, yf, sq);
    }
    if (p.has_next_norm == 0) return;

    sq = simd_sum(sq);
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = rsqrt(tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device const float* wp = next_nw + s * HIDDEN_SIZE + tid * 8;
    device bfloat* op = next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
    for (int j = 0; j < 8; ++j) op[j] = bfloat(xf[j] * inv * wp[j]);
}

// PLE Gate + NormConv (Grid: (B, 4, 1), Threadgroup: (256, 1, 1))
kernel void k_ple_gate_streams(
    device const bfloat* key_normed   [[buffer(0)]],
    device const bfloat* query_normed [[buffer(1)]],
    device const bfloat* value        [[buffer(2)]],
    device const float* norm_conv_w   [[buffer(3)]],
    device bfloat* gated_val          [[buffer(4)]],
    device bfloat* gated_val_normed   [[buffer(5)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sgid                         [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x), s = int(tgid.y);
    device const bfloat* kp = key_normed   + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
    device const bfloat* qp = query_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
    device const bfloat* vp = value        + (size_t)b * HIDDEN_SIZE + tid * 8;
    float dot = 0.0f, vf[8];
    for (int j = 0; j < 8; ++j) {
        vf[j] = float(vp[j]);
        dot = fma(float(kp[j]), float(qp[j]), dot);
    }
    dot = simd_sum(dot);
    threadgroup float sm[8];
    if (lane == 0) sm[sgid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        float g = tot * 0.0220970869f; // 1 / sqrt(2048)
        float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrt(max(fabs(g), 1e-6f));
        sm[0] = sigmoid_f32(sg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gate_s = sm[0];

    device bfloat* gvp = gated_val + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
    float gf[8], sq = 0.0f;
    for (int j = 0; j < 8; ++j) {
        bfloat y = bfloat(vf[j] * gate_s);
        gvp[j] = y;
        float yr = float(y);
        gf[j] = yr;
        sq = fma(yr, yr, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = rsqrt(tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device const float* wp = norm_conv_w + s * HIDDEN_SIZE + tid * 8;
    device bfloat* gnp = gated_val_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE + tid * 8;
    for (int j = 0; j < 8; ++j) gnp[j] = bfloat(gf[j] * inv * wp[j]);
}

// PLE Dilated Causal Conv1D (k=4, d=3, state_len=9) + SiLU + add to hyper_io
struct PleConvParams {
    int B;
    int commit_n;
    int write_hyper;
};

kernel void k_ple_dilated_conv_add(
    device bfloat* hyper_io        [[buffer(0)]],
    device const bfloat* gated_val [[buffer(1)]],
    device const bfloat* gv_normed [[buffer(2)]],
    device const bfloat* conv_w    [[buffer(3)]],
    device bfloat* conv_state      [[buffer(4)]],
    constant PleConvParams& p      [[buffer(5)]],
    uint gid                       [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= HC_DIM) return;
    float w0 = float(conv_w[c * 4 + 0]);
    float w1 = float(conv_w[c * 4 + 1]);
    float w2 = float(conv_w[c * 4 + 2]);
    float w3 = float(conv_w[c * 4 + 3]);

    float ring[9], saved[9];
    for (int i = 0; i < 9; ++i) ring[i] = float(conv_state[(size_t)i * HC_DIM + c]);
    int head = 0;
    for (int b = 0; b < p.B; ++b) {
        float x = float(gv_normed[(size_t)b * HC_DIM + c]);
        if (p.write_hyper != 0) {
            float t9 = ring[head];
            float t6 = ring[(head + 3) % 9];
            float t3 = ring[(head + 6) % 9];
            float acc = fma(w0, t9, fma(w1, t6, fma(w2, t3, w3 * x)));
            float gv = float(gated_val[(size_t)b * HC_DIM + c]);
            float h  = float(hyper_io[(size_t)b * HC_DIM + c]);
            hyper_io[(size_t)b * HC_DIM + c] = bfloat(h + gv + silu_f32(acc));
        }
        ring[head] = x;
        head = (head + 1 == 9) ? 0 : (head + 1);
        if (b + 1 == p.commit_n) {
            for (int i = 0; i < 9; ++i) saved[i] = ring[(head + i) % 9];
        }
    }
    if (p.commit_n > 0) {
        for (int i = 0; i < 9; ++i) conv_state[(size_t)i * HC_DIM + c] = bfloat(saved[i]);
    }
}

// Shared expert gate dot (F32 weight [2048], x [B, 2048] -> out [B] F32)
kernel void k_sh_gate_dot_f32(
    device const float* w   [[buffer(0)]],
    device const bfloat* x  [[buffer(1)]],
    device float* out       [[buffer(2)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint sgid               [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    int b = int(tgid);
    device const bfloat* xp = x + (size_t)b * HIDDEN_SIZE + tid * 8;
    device const float*  wp = w + tid * 8;
    float dp = 0.0f;
    for (int j = 0; j < 8; ++j) dp = fma(wp[j], float(xp[j]), dp);
    dp = simd_sum(dp);
    threadgroup float sm[8];
    if (lane == 0) sm[sgid] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        out[b] = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
    }
}

kernel void k_swiglu_512(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    uint2 gid                 [[thread_position_in_grid]]
) {
    int d = int(gid.x), b = int(gid.y);
    if (d >= MOE_INTER) return;
    size_t idx = (size_t)b * MOE_INTER + d;
    out[idx] = bfloat(silu_f32(float(gate[idx])) * float(up[idx]));
}

// ============================================================================
// 4. Gated DeltaNet (GDN): Conv1D + Exact Recurrence + Per-Head Norm*Sigmoid(z)
// ============================================================================
struct GdnConvParams {
    int B;
    int commit_n;
    int save_preconv;
};

kernel void k_gdn_conv1d_silu(
    device bfloat* qkvz          [[buffer(0)]],
    device const float* conv_w   [[buffer(1)]],
    device float* conv_state     [[buffer(2)]],
    device float* preconv_save   [[buffer(3)]],
    constant GdnConvParams& p    [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];

    for (int b = 0; b < p.B; ++b) {
        float x = float(qkvz[(size_t)b * 12288 + c]);
        if (p.save_preconv != 0) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
        float y = fma(h0, w0, fma(h1, w1, fma(h2, w2, x * w3)));
        qkvz[(size_t)b * 12288 + c] = bfloat(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (p.commit_n > 0) {
        // When commit_n == B (prefill or T=1), h0/h1/h2 are already the exact final state!
        conv_state[0 * GDN_QKV_DIM + c] = h0;
        conv_state[1 * GDN_QKV_DIM + c] = h1;
        conv_state[2 * GDN_QKV_DIM + c] = h2;
    }
}

// Commit acc_len tokens into a single layer's GDN conv_state from preconv_save
kernel void k_gdn_conv_commit_one(
    device float* conv_state       [[buffer(0)]],
    device const float* preconv    [[buffer(1)]],
    constant int& acc_len          [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= GDN_QKV_DIM) return;
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];
    for (int b = 0; b < acc_len; ++b) {
        float x = preconv[(size_t)b * GDN_QKV_DIM + c];
        h0 = h1; h1 = h2; h2 = x;
    }
    conv_state[0 * GDN_QKV_DIM + c] = h0;
    conv_state[1 * GDN_QKV_DIM + c] = h1;
    conv_state[2 * GDN_QKV_DIM + c] = h2;
}

// Exact Transposed GDN Recurrence: Grid (32, 16, 1), Threadgroup (128, 1, 1)
struct GdnRecParams {
    int B;
    int write_state;
    int write_out;
};

kernel void k_gdn_recurrence(
    device const bfloat* qkvz   [[buffer(0)]],
    device const float* ba_raw  [[buffer(1)]],
    device const float* ssm_a   [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* state_io      [[buffer(4)]], // [32, 128, 128]
    device bfloat* out_bf16     [[buffer(5)]], // [B, 4096]
    constant GdnRecParams& p    [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const int vh      = int(tgid.x);
    const int vtile   = int(tgid.y);
    const int kh      = vh & 15;
    const int v_local = int(tid) >> 4; // 0..7
    const int k_lane  = int(tid) & 15; // 0..15 -> 8 k-elems each
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float S[8];
    for (int j = 0; j < 8; ++j) S[j] = state_io[s_off + j];

    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    const float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    threadgroup float s_q[128], s_k[128], s_v[8], sm_q[4], sm_k[4];

    for (int b = 0; b < p.B; ++b) {
        if (b > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        device const bfloat* row = qkvz + (size_t)b * 12288;
        float qv = float(row[kh * 128 + tid]);
        float kv = float(row[2048 + kh * 128 + tid]);
        s_q[tid] = qv;
        s_k[tid] = kv;
        if (tid < 8) s_v[tid] = float(row[4096 + vh * 128 + vtile * 8 + tid]);

        float qsq = simd_sum(qv * qv);
        float ksq = simd_sum(kv * kv);
        if (lane == 0) { sm_q[sgid] = qsq; sm_k[sgid] = ksq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_inv = rsqrt((sm_q[0] + sm_q[1]) + (sm_q[2] + sm_q[3]) + 1e-6f) * Q_SCALE;
        float k_inv = rsqrt((sm_k[0] + sm_k[1]) + (sm_k[2] + sm_k[3]) + 1e-6f);

        float kt[8], qt[8];
        for (int j = 0; j < 8; ++j) {
            kt[j] = s_k[k0 + j] * k_inv;
            qt[j] = s_q[k0 + j] * q_inv;
        }

        float beta_t = sigmoid_f32(ba_raw[(size_t)b * 64 + vh]);
        float a_in   = ba_raw[(size_t)b * 64 + 32 + vh] + dtb;
        float sp     = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
        float decay_t = exp(nA * sp);

        float kv_mem = 0.0f;
        for (int j = 0; j < 8; ++j) {
            S[j] *= decay_t;
            kv_mem = fma(S[j], kt[j], kv_mem);
        }
        // Reduce across 16 k_lanes inside the 32-wide SIMD group!
        kv_mem += simd_shuffle_xor(kv_mem, 8);
        kv_mem += simd_shuffle_xor(kv_mem, 4);
        kv_mem += simd_shuffle_xor(kv_mem, 2);
        kv_mem += simd_shuffle_xor(kv_mem, 1);

        float delta_v = (s_v[v_local] - kv_mem) * beta_t;
        float out_v = 0.0f;
        for (int j = 0; j < 8; ++j) {
            S[j] = fma(kt[j], delta_v, S[j]);
            out_v = fma(S[j], qt[j], out_v);
        }
        out_v += simd_shuffle_xor(out_v, 8);
        out_v += simd_shuffle_xor(out_v, 4);
        out_v += simd_shuffle_xor(out_v, 2);
        out_v += simd_shuffle_xor(out_v, 1);

        if (k_lane == 0 && p.write_out != 0) {
            out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = bfloat(out_v);
        }
    }
    if (p.write_state != 0) {
        for (int j = 0; j < 8; ++j) state_io[s_off + j] = S[j];
    }
}

// GDN Per-Head RMSNorm * sigmoid(z) (Grid: (B, 32, 1), Threadgroup: (128, 1, 1))
kernel void k_gdn_norm_gate(
    device bfloat* y_io         [[buffer(0)]],
    device const bfloat* qkvz   [[buffer(1)]],
    device const float* norm_w  [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x), hv = int(tgid.y), d = int(tid);
    float yv = float(y_io[(size_t)b * 4096 + hv * 128 + d]);
    float zv = float(qkvz[(size_t)b * 12288 + 8192 + hv * 128 + d]);
    float sq = simd_sum(yv * yv);
    threadgroup float sm[4];
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) sm[0] = rsqrt(((sm[0] + sm[1]) + (sm[2] + sm[3])) * (1.0f / 128.0f) + RMS_NORM_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float normed_bf = float(bfloat(yv * sm[0]));
    float scaled    = float(bfloat(norm_w[d] * normed_bf));
    y_io[(size_t)b * 4096 + hv * 128 + d] = bfloat(scaled * sigmoid_f32(zv));
}

// ============================================================================
// 5. QSA QKV Norm + Precomputed FP64 RoPE + KV Store + Group-4 Indexer
// ============================================================================
struct QsaStoreParams {
    int base_pos;
    int kv_mode;      // 0=BF16, 1=INT8, 2=INT4
    int save_idx_raw; // 1 on verify
};

kernel void k_qsa_qkv_rope_store_kv(
    device const bfloat* q_raw     [[buffer(0)]],
    device const bfloat* k_raw     [[buffer(1)]],
    device const bfloat* v_raw     [[buffer(2)]],
    device const bfloat* idx_qk    [[buffer(3)]],
    device const float* q_norm_w   [[buffer(4)]],
    device const float* k_norm_w   [[buffer(5)]],
    device const float* idx_qn_w   [[buffer(6)]],
    device const float* idx_kn_w   [[buffer(7)]],
    device const bfloat* idx_tail  [[buffer(8)]],
    device const float* rope_cos   [[buffer(9)]],  // [max_seq, 32]
    device const float* rope_sin   [[buffer(10)]], // [max_seq, 32]
    device bfloat* q_out           [[buffer(11)]],
    device bfloat* gate_out        [[buffer(12)]],
    device int8_t* idx_q_s8_out    [[buffer(13)]],
    device float* idx_q_sc_out     [[buffer(14)]],
    device uchar* k_cache          [[buffer(15)]],
    device uchar* v_cache          [[buffer(16)]],
    device half* k_scales          [[buffer(17)]],
    device half* v_scales          [[buffer(18)]],
    device int8_t* idx_k_grp       [[buffer(19)]],
    device float* idx_k_grp_sc     [[buffer(20)]],
    device bfloat* idx_k_raw_saved [[buffer(21)]],
    constant QsaStoreParams& p     [[buffer(22)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sgid                      [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x);
    int y = int(tgid.y); // 0..15=Q, 16..17=K, 18..19=V, 20..23=idx_q, 24=idx_k_grp4
    int d = int(tid);
    int pos = p.base_pos + b;

    threadgroup float sm[8];
    threadgroup float s_buf[256];

    if (y < 16) {
        device const bfloat* qp = q_raw + ((size_t)b * 16 + y) * 512;
        float qv = float(qp[d]);
        gate_out[((size_t)b * 16 + y) * 256 + d] = qp[256 + d];

        float sq = simd_sum(qv * qv);
        if (lane == 0) sm[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d == 0) {
            float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
            sm[0] = rsqrt(tot * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float x = float(bfloat(qv * sm[0] * q_norm_w[d]));
        s_buf[d] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs = rope_cos[(size_t)pos * 32 + pair];
            float sn = rope_sin[(size_t)pos * 32 + pair];
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        q_out[((size_t)b * 16 + y) * 256 + d] = bfloat(x);
    } else if (y < 18) {
        int kh = y - 16;
        float kv = float(k_raw[((size_t)b * 2 + kh) * 256 + d]);
        float sq = simd_sum(kv * kv);
        if (lane == 0) sm[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d == 0) {
            float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
            sm[0] = rsqrt(tot * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float x = float(bfloat(kv * sm[0] * k_norm_w[d]));
        s_buf[d] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs = rope_cos[(size_t)pos * 32 + pair];
            float sn = rope_sin[(size_t)pos * 32 + pair];
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        size_t base_k = (size_t)pos * 2 + kh;
        if (p.kv_mode == 0) {
            ((device bfloat*)k_cache)[base_k * 256 + d] = bfloat(x);
        } else if (p.kv_mode == 1) {
            float amax = simd_max(fabs(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? clamp(int(rint(x * (127.0f / amax))), -127, 127) : 0;
            ((device int8_t*)k_cache)[base_k * 256 + d] = int8_t(q);
            if (lane == 0) k_scales[base_k * 8 + (d >> 5)] = half(sc);
        } else {
            float amax = simd_max(fabs(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? clamp(int(rint(x * (7.0f / amax))), -7, 7) : 0;
            int q_hi = simd_shuffle_down(q, 1);
            if ((d & 1) == 0) {
                k_cache[base_k * 128 + (d >> 1)] = uchar(((q + 8) & 0xF) | (((q_hi + 8) & 0xF) << 4));
            }
            if (lane == 0) k_scales[base_k * 8 + (d >> 5)] = half(sc);
        }
    } else if (y < 20) {
        int vh = y - 18;
        float x = float(v_raw[((size_t)b * 2 + vh) * 256 + d]);
        size_t base_v = (size_t)pos * 2 + vh;
        if (p.kv_mode == 0) {
            ((device bfloat*)v_cache)[base_v * 256 + d] = bfloat(x);
        } else if (p.kv_mode == 1) {
            float amax = simd_max(fabs(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? clamp(int(rint(x * (127.0f / amax))), -127, 127) : 0;
            ((device int8_t*)v_cache)[base_v * 256 + d] = int8_t(q);
            if (lane == 0) v_scales[base_v * 8 + (d >> 5)] = half(sc);
        } else {
            float amax = simd_max(fabs(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? clamp(int(rint(x * (7.0f / amax))), -7, 7) : 0;
            int q_hi = simd_shuffle_down(q, 1);
            if ((d & 1) == 0) {
                v_cache[base_v * 128 + (d >> 1)] = uchar(((q + 8) & 0xF) | (((q_hi + 8) & 0xF) << 4));
            }
            if (lane == 0) v_scales[base_v * 8 + (d >> 5)] = half(sc);
        }
    } else if (y < 24) {
        int ih = y - 20;
        float v = (d < 128) ? float(idx_qk[(size_t)b * 640 + ih * 128 + d]) : 0.0f;
        float sq = simd_sum(v * v);
        if (d < 128 && lane == 0) sm[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d == 0) sm[0] = rsqrt(((sm[0] + sm[1]) + (sm[2] + sm[3])) * (1.0f / 128.0f) + RMS_NORM_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float x = (d < 128) ? float(bfloat(v * sm[0] * idx_qn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs = rope_cos[(size_t)pos * 32 + pair];
            float sn = rope_sin[(size_t)pos * 32 + pair];
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = simd_max(fabs(x));
        if (d < 128 && lane == 0) sm[sgid] = wm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < 128) {
            float amax = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
            float sc = max(amax * (1.0f / 127.0f), 1e-12f);
            int q = clamp(int(rint(x / sc)), -127, 127);
            idx_q_s8_out[((size_t)b * 4 + ih) * 128 + d] = int8_t(q);
            if (d == 0) idx_q_sc_out[(size_t)b * 4 + ih] = sc;
        }
    } else if (y == 24) {
        if (d < 128 && p.save_idx_raw != 0) {
            idx_k_raw_saved[(size_t)b * 128 + d] = idx_qk[(size_t)b * 640 + 512 + d];
        }
        if ((pos & 3) != 3) return;
        int g    = pos >> 2;
        int pos0 = g << 2;
        float km = 0.0f;
        if (d < 128) {
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                int pp = pos0 + j;
                bfloat kv = (pp < p.base_pos) ? idx_tail[(size_t)j * 128 + d]
                                              : idx_qk[(size_t)(pp - p.base_pos) * 640 + 512 + d];
                sum += float(kv);
            }
            km = float(bfloat(sum * 0.25f));
        }
        float sq = simd_sum(km * km);
        if (d < 128 && lane == 0) sm[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d == 0) sm[0] = rsqrt(((sm[0] + sm[1]) + (sm[2] + sm[3])) * (1.0f / 128.0f) + RMS_NORM_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float x = (d < 128) ? float(bfloat(km * sm[0] * idx_kn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs = rope_cos[(size_t)pos0 * 32 + pair];
            float sn = rope_sin[(size_t)pos0 * 32 + pair];
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = simd_max(fabs(x));
        if (d < 128 && lane == 0) sm[sgid] = wm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < 128) {
            float amax = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
            float sc = max(amax * (1.0f / 127.0f), 1e-12f);
            int q = clamp(int(rint(x / sc)), -127, 127);
            idx_k_grp[(size_t)g * 128 + d] = int8_t(q);
            if (d == 0) idx_k_grp_sc[g] = sc;
        }
    }
}

struct IdxTailParams {
    int raw_stride;
    int raw_off;
    int base_pos;
    int commit_n;
};

kernel void k_qsa_idx_tail_commit(
    device bfloat* idx_tail       [[buffer(0)]],
    device const bfloat* idx_raw  [[buffer(1)]],
    constant IdxTailParams& p     [[buffer(2)]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    int d = int(tid);
    int new_len = p.base_pos + p.commit_n;
    int tail_len = new_len & 3;
    int tail_start = new_len - tail_len;
    bfloat tmp[3];
    for (int j = 0; j < 3; ++j) {
        int pp = tail_start + j;
        if (j < tail_len) {
            if (pp < p.base_pos) tmp[j] = idx_tail[(size_t)j * 128 + d];
            else tmp[j] = idx_raw[(size_t)(pp - p.base_pos) * p.raw_stride + p.raw_off + d];
        } else {
            tmp[j] = bfloat(0.0f);
        }
    }
    for (int j = 0; j < 3; ++j) idx_tail[(size_t)j * 128 + d] = tmp[j];
}

// QSA Group-4 Indexer Scorer (exact ReLU dot product over 4 heads)
// Grid: (ceil(n_groups / 4), B, 1), Threadgroup: (128, 1, 1) -> 1 SIMD group per group g!
struct IdxScoreParams {
    int base_pos;
    int scores_stride;
    int n_groups;
};

kernel void k_qsa_idx_score(
    device const int8_t* idx_q_s8   [[buffer(0)]], // [B, 4, 128]
    device const float* idx_q_sc    [[buffer(1)]], // [B, 4]
    device const int8_t* idx_k_grp  [[buffer(2)]], // [max_groups, 128]
    device const float* idx_k_sc    [[buffer(3)]], // [max_groups]
    device float* scores_out        [[buffer(4)]], // [B, scores_stride]
    constant IdxScoreParams& p      [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgid                       [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    int g = int(tgid.x) * 4 + int(sgid);
    int b = int(tgid.y);
    if (g >= p.n_groups) return;
    int max_g = (p.base_pos + b + 1) >> 2;
    if (g >= max_g) {
        if (lane == 0) scores_out[(size_t)b * p.scores_stride + g] = -1e30f;
        return;
    }

    device const int8_t* kp = idx_k_grp + (size_t)g * 128 + lane * 4;
    int k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
    float ksc = idx_k_sc[g];

    float total = 0.0f;
    for (int h = 0; h < 4; ++h) {
        device const int8_t* qp = idx_q_s8 + ((size_t)b * 4 + h) * 128 + lane * 4;
        int dp = qp[0] * k0 + qp[1] * k1 + qp[2] * k2 + qp[3] * k3;
        int s = simd_sum(dp);
        total += max(0.0f, float(s) * idx_q_sc[(size_t)b * 4 + h] * ksc);
    }
    if (lane == 0) {
        scores_out[(size_t)b * p.scores_stride + g] = total;
    }
}

// Exact QSA Top-512 Groups Fast Histogram + Deterministic Bitonic Sort!
// Grid: (B, 1, 1), Threadgroup: (512, 1, 1)
kernel void k_qsa_topk_512grp(
    device const float* scores   [[buffer(0)]],
    device int* topk_grp         [[buffer(1)]],
    constant IdxScoreParams& p   [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    constexpr int GRP_BUDGET = 512;
    int b = int(tgid);
    int valid_g = (p.base_pos + b + 1) >> 2;
    device const float* sc = scores + (size_t)b * p.scores_stride;
    device int* dst = topk_grp + (size_t)b * GRP_BUDGET;

    if (valid_g <= GRP_BUDGET) {
        dst[tid] = (int(tid) < valid_g) ? int(tid) : -1;
        return;
    }

    threadgroup float s_max[16];
    threadgroup atomic_uint s_hist[256];
    threadgroup atomic_uint s_cnt;
    threadgroup int s_thresh_bin;
    threadgroup float s_scale;
    threadgroup int s_topk[GRP_BUDGET];

    float lmax = 0.0f;
    for (int i = int(tid); i < valid_g; i += 512) lmax = max(lmax, sc[i]);
    lmax = simd_max(lmax);
    if (lane == 0) s_max[sgid] = lmax;
    if (tid < 256) atomic_store_explicit(&s_hist[tid], 0u, memory_order_relaxed);
    s_topk[tid] = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float gm = 0.0f;
        for (int i = 0; i < 16; ++i) gm = max(gm, s_max[i]);
        s_scale = (gm > 1e-12f) ? (255.0f / gm) : 0.0f;
        atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = s_scale;
    for (int i = int(tid); i < valid_g; i += 512) {
        float v = sc[i];
        if (v > 0.0f) {
            int bin = clamp(int(v * scale), 1, 255);
            atomic_fetch_add_explicit(&s_hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0;
        int tb = 0;
        for (int bin = 255; bin >= 1; --bin) {
            acc += atomic_load_explicit(&s_hist[bin], memory_order_relaxed);
            if (acc >= uint(GRP_BUDGET)) { tb = bin; break; }
        }
        s_thresh_bin = tb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int tb = s_thresh_bin;
    for (int i = int(tid); i < valid_g; i += 512) {
        float v = sc[i];
        int bin = (v > 0.0f) ? clamp(int(v * scale), 1, 255) : 0;
        if (bin > tb) {
            uint pos = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
            if (pos < uint(GRP_BUDGET)) s_topk[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic fill for bin == tb in ascending index order!
    threadgroup uint s_wcnt[16], s_woff[16];
    for (int base = 0; base < valid_g && atomic_load_explicit(&s_cnt, memory_order_relaxed) < uint(GRP_BUDGET); base += 512) {
        int i = base + int(tid);
        bool hit = false;
        if (i < valid_g) {
            float v = sc[i];
            int bin = (v > 0.0f) ? clamp(int(v * scale), 1, 255) : 0;
            hit = (bin == tb);
        }
        uint64_t vote = uint64_t(simd_vote::vote_t(simd_ballot(hit)));
        if (lane == 0) s_wcnt[sgid] = uint(popcount(vote));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint cur = atomic_load_explicit(&s_cnt, memory_order_relaxed);
            for (int w = 0; w < 16; ++w) { s_woff[w] = cur; cur += s_wcnt[w]; }
            atomic_store_explicit(&s_cnt, cur, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hit) {
            uint64_t mask_below = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
            uint pos = s_woff[sgid] + uint(popcount(vote & mask_below));
            if (pos < uint(GRP_BUDGET)) s_topk[pos] = i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 9-stage bitonic sort -> 100% deterministic!
    for (int k = 2; k <= GRP_BUDGET; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = int(tid) ^ j;
            if (ixj > int(tid)) {
                int a = s_topk[tid], bval = s_topk[ixj];
                bool asc = ((int(tid) & k) == 0);
                if (asc ? (a > bval) : (a < bval)) {
                    s_topk[tid] = bval;
                    s_topk[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    int out_g = s_topk[tid];
    dst[tid] = (out_g == 0x7FFFFFFF) ? -1 : out_g;
}

// QSA Split-KV GQA-8 Attention (BF16/INT8/INT4 KV, Dense or Top-512 Sparse!)
// Grid: (B, 2, n_splits), Threadgroup: (256 = 8 SIMD groups = 8 Q heads)
struct QsaAttnParams {
    int base_pos;
    int n_splits;
    int use_sparse;
    int kv_mode;
};

kernel void k_qsa_splitkv_gqa8(
    device const bfloat* Q       [[buffer(0)]],
    device const uchar* K_cache  [[buffer(1)]],
    device const uchar* V_cache  [[buffer(2)]],
    device const half* K_scales  [[buffer(3)]],
    device const half* V_scales  [[buffer(4)]],
    device const int* topk_grp   [[buffer(5)]],
    device float* part_O         [[buffer(6)]],
    device float* part_m         [[buffer(7)]],
    device float* part_l         [[buffer(8)]],
    constant QsaAttnParams& p    [[buffer(9)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint sgid                    [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    int b  = int(tgid.x);
    int kh = int(tgid.y);
    int sp = int(tgid.z);
    int qh = kh * 8 + int(sgid);

    int valid_len   = p.base_pos + b + 1;
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (p.use_sparse != 0) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (p.use_sparse != 0) ? (n_grp_items * 4 + tail_len) : valid_len;

    int chunk = (n_items + p.n_splits - 1) / p.n_splits;
    int i0 = sp * chunk;
    int i1 = min(n_items, i0 + chunk);

    device const bfloat* qp = Q + ((size_t)b * 16 + qh) * 256 + lane * 8;
    float qf[8];
    for (int j = 0; j < 8; ++j) qf[j] = float(qp[j]) * 0.0625f; // 1 / sqrt(256)

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f, l_run = 0.0f;

    threadgroup float sK[8][256];
    threadgroup float sV[8][256];
    threadgroup uchar s_ok[8];

    device const int* grp_ptr = topk_grp + (size_t)b * 512;
    int blk32 = int(lane) >> 2;

    for (int ii = i0; ii < i1; ii += 8) {
        int idx = ii + int(sgid);
        int pos = -1;
        if (idx < i1) {
            if (p.use_sparse != 0) {
                if (idx < n_grp_items * 4) {
                    int g = grp_ptr[idx >> 2];
                    if (g >= 0) pos = (g << 2) + (idx & 3);
                } else {
                    pos = tail_start + (idx - n_grp_items * 4);
                }
            } else {
                pos = idx;
            }
        }
        bool ok = (pos >= 0 && pos < valid_len);
        if (lane == 0) s_ok[sgid] = ok ? 1 : 0;

        if (ok) {
            size_t kv_base = (size_t)pos * 2 + kh;
            if (p.kv_mode == 0) {
                device const bfloat* kp = (device const bfloat*)K_cache + kv_base * 256 + lane * 8;
                device const bfloat* vp = (device const bfloat*)V_cache + kv_base * 256 + lane * 8;
                for (int j = 0; j < 8; ++j) {
                    sK[sgid][lane * 8 + j] = float(kp[j]);
                    sV[sgid][lane * 8 + j] = float(vp[j]);
                }
            } else if (p.kv_mode == 1) {
                float ksc = float(K_scales[kv_base * 8 + blk32]);
                float vsc = float(V_scales[kv_base * 8 + blk32]);
                device const int8_t* kp = (device const int8_t*)K_cache + kv_base * 256 + lane * 8;
                device const int8_t* vp = (device const int8_t*)V_cache + kv_base * 256 + lane * 8;
                for (int j = 0; j < 8; ++j) {
                    sK[sgid][lane * 8 + j] = float(kp[j]) * ksc;
                    sV[sgid][lane * 8 + j] = float(vp[j]) * vsc;
                }
            } else {
                float ksc = float(K_scales[kv_base * 8 + blk32]);
                float vsc = float(V_scales[kv_base * 8 + blk32]);
                device const uchar* kp = K_cache + kv_base * 128 + lane * 4;
                device const uchar* vp = V_cache + kv_base * 128 + lane * 4;
                for (int j = 0; j < 4; ++j) {
                    sK[sgid][lane * 8 + 2*j + 0] = float(int(kp[j] & 0xF) - 8) * ksc;
                    sK[sgid][lane * 8 + 2*j + 1] = float(int(kp[j] >> 4)  - 8) * ksc;
                    sV[sgid][lane * 8 + 2*j + 0] = float(int(vp[j] & 0xF) - 8) * vsc;
                    sV[sgid][lane * 8 + 2*j + 1] = float(int(vp[j] >> 4)  - 8) * vsc;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < 8; ++j) {
            if (!s_ok[j]) continue;
            float dp = 0.0f;
            for (int r = 0; r < 8; ++r) dp = fma(qf[r], sK[j][lane * 8 + r], dp);
            float score = simd_sum(dp);

            float m_new = max(m_run, score);
            float alpha = exp(m_run - m_new);
            float pr    = exp(score - m_new);
            for (int r = 0; r < 8; ++r) acc[r] = fma(acc[r], alpha, pr * sV[j][lane * 8 + r]);
            l_run = fma(l_run, alpha, pr);
            m_run = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    size_t out_idx = ((size_t)b * 16 + qh) * p.n_splits + sp;
    device float* dst_o = part_O + out_idx * 256 + lane * 8;
    for (int r = 0; r < 8; ++r) dst_o[r] = acc[r];
    if (lane == 0) {
        part_m[out_idx] = m_run;
        part_l[out_idx] = l_run;
    }
}

kernel void k_qsa_splitkv_stage2_gate(
    device const float* part_O  [[buffer(0)]],
    device const float* part_m  [[buffer(1)]],
    device const float* part_l  [[buffer(2)]],
    device const bfloat* gate   [[buffer(3)]],
    device bfloat* out_bf16     [[buffer(4)]],
    constant int& n_splits      [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    int b = int(tgid.x), qh = int(tgid.y), d = int(tid);
    size_t base = ((size_t)b * 16 + qh) * n_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) m_max = max(m_max, part_m[base + sp]);
    float acc = 0.0f, l_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float lp = part_l[base + sp];
        if (lp > 0.0f) {
            float w = exp(part_m[base + sp] - m_max);
            acc   = fma(part_O[(base + sp) * 256 + d], w, acc);
            l_tot = fma(lp, w, l_tot);
        }
    }
    float gv = sigmoid_f32(float(gate[((size_t)b * 16 + qh) * 256 + d]));
    float val = (l_tot > 0.0f) ? ((acc / l_tot) * gv) : 0.0f;
    out_bf16[((size_t)b * 16 + qh) * 256 + d] = bfloat(val);
}

// ============================================================================
// 6. MoE Router + Bucket Sort + Routed Experts (4-Slab Unified Metal Addressing!)
// ============================================================================
kernel void k_router_topk8(
    device const float* logits [[buffer(0)]],
    device int* topk_ids       [[buffer(1)]],
    device float* topk_w       [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgid                  [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    int b = int(tgid);
    float v = logits[(size_t)b * NUM_EXPERTS + tid];
    threadgroup float s_val[256];
    threadgroup float s_max[8];

    float wm = simd_max(v);
    if (lane == 0) s_max[sgid] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_max[0];
    for (int i = 1; i < 8; ++i) gmax = max(gmax, s_max[i]);

    float ev = exp(v - gmax);
    float ws = simd_sum(ev);
    if (lane == 0) s_max[sgid] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsum = (s_max[0] + s_max[1] + s_max[2] + s_max[3]) + (s_max[4] + s_max[5] + s_max[6] + s_max[7]);
    s_val[tid] = ev / gsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int ids[8];
        float vals[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0; float best_v = -1.0f;
            for (int e = 0; e < 256; ++e) {
                float p = s_val[e];
                if (p > best_v) { best_v = p; best_i = e; }
            }
            ids[k] = best_i; vals[k] = best_v; wsum += best_v;
            s_val[best_i] = -2.0f;
        }
        float inv = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) {
            topk_ids[(size_t)b * 8 + k] = ids[k];
            topk_w[(size_t)b * 8 + k]   = vals[k] * inv;
        }
    }
}

// Single-threadgroup deterministic bucket sort for grouped MoE (B >= 2, zero atomics -> 100% deterministic!)
kernel void k_moe_group_tokens(
    device const int* topk_ids [[buffer(0)]],
    device int* exp_offsets    [[buffer(1)]], // [257]
    device int* active_exps    [[buffer(2)]], // [256]
    device int* n_active_out   [[buffer(3)]], // [1]
    device int* sorted_tok     [[buffer(4)]], // [B * 8]
    device int* sorted_slot    [[buffer(5)]], // [B * 8]
    constant int& B            [[buffer(6)]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    threadgroup int s_cnt[256];
    threadgroup int s_off[257];
    s_cnt[tid] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int total = B * TOP_K;
        for (int i = 0; i < total; ++i) {
            s_cnt[topk_ids[i]]++;
        }
        int cur = 0, n_act = 0;
        for (int e = 0; e < 256; ++e) {
            s_off[e] = cur;
            exp_offsets[e] = cur;
            if (s_cnt[e] > 0) active_exps[n_act++] = e;
            cur += s_cnt[e];
            s_cnt[e] = 0;
        }
        s_off[256] = cur;
        exp_offsets[256] = cur;
        n_active_out[0] = n_act;
        for (int i = 0; i < total; ++i) {
            int e = topk_ids[i];
            int pos = s_off[e] + s_cnt[e]++;
            sorted_tok[pos]  = i >> 3;
            sorted_slot[pos] = i & 7;
        }
    }
}

struct MoeParams {
    uint32_t gu_row_bytes;
    uint32_t dn_row_bytes;
    uint32_t up_off;
    uint32_t dn_off;
};

// Fast T=1 Fused MoE Gate + Up + SiLU: Grid (8, 128, 1), Threadgroup (128 = 4 rows/tg)
template<uint GU_TYPE>
kernel void k_moe_gu_silu_t1(
    device const ExpLoc* locs   [[buffer(0)]],
    device const uchar* slab0   [[buffer(1)]],
    device const uchar* slab1   [[buffer(2)]],
    device const uchar* slab2   [[buffer(3)]],
    device const uchar* stage   [[buffer(4)]],
    device const int* topk_ids  [[buffer(5)]],
    device const bfloat* x      [[buffer(6)]], // [1, 2048]
    device bfloat* inter        [[buffer(7)]], // [8, 512]
    constant MoeParams& p       [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int k   = int(tgid.x);
    int row = int(tgid.y) * 4 + int(sgid);
    if (row >= MOE_INTER) return;
    int exp_id = topk_ids[k];
    device const uchar* base = resolve_exp_ptr(locs[exp_id], slab0, slab1, slab2, stage);
    device const uchar* gp = base + (size_t)row * p.gu_row_bytes;
    device const uchar* up = base + p.up_off + (size_t)row * p.gu_row_bytes;

    int sub8 = int(lane) & 7;
    int sb0  = int(lane) >> 3;
    float ag[1] = {0.0f}, au[1] = {0.0f};
    for (int kbx = sb0; kbx < 8; kbx += 4) {
        dot256_sub8_bf16<GU_TYPE, 1>(gp, kbx, sub8, x, HIDDEN_SIZE, 1, ag);
        dot256_sub8_bf16<GU_TYPE, 1>(up, kbx, sub8, x, HIDDEN_SIZE, 1, au);
    }
    float g = simd_sum(ag[0]);
    float u = simd_sum(au[0]);
    if (lane == 0) {
        inter[(size_t)k * MOE_INTER + row] = bfloat(silu_f32(g) * u);
    }
}

// Fast T=1 MoE Down: K=512 (2 super-blocks = 16 lanes/row -> 8 rows/128-thread TG!)
// Grid (8, 256, 1), Threadgroup (128, 1, 1)
template<uint DN_TYPE>
kernel void k_moe_down_t1(
    device const ExpLoc* locs   [[buffer(0)]],
    device const uchar* slab0   [[buffer(1)]],
    device const uchar* slab1   [[buffer(2)]],
    device const uchar* slab2   [[buffer(3)]],
    device const uchar* stage   [[buffer(4)]],
    device const int* topk_ids  [[buffer(5)]],
    device const float* topk_w  [[buffer(6)]],
    device const bfloat* inter  [[buffer(7)]], // [8, 512]
    device float* moe_part8     [[buffer(8)]], // [1, 8, 2048]
    constant MoeParams& p       [[buffer(9)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    int k = int(tgid.x);
    int local_row = int(tid) >> 4; // 0..7
    int lane16    = int(tid) & 15; // 0..15
    int row = int(tgid.y) * 8 + local_row;
    if (row >= HIDDEN_SIZE) return;

    int exp_id = topk_ids[k];
    device const uchar* dp = resolve_exp_ptr(locs[exp_id], slab0, slab1, slab2, stage)
                           + p.dn_off + (size_t)row * p.dn_row_bytes;
    int sub8 = lane16 & 7;
    int kbx  = lane16 >> 3; // 0 or 1
    float acc[1] = {0.0f};
    dot256_sub8_bf16<DN_TYPE, 1>(dp, kbx, sub8, inter + (size_t)k * MOE_INTER, MOE_INTER, 1, acc);
    float s = acc[0];
    s += simd_shuffle_xor(s, 8);
    s += simd_shuffle_xor(s, 4);
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    if (lane16 == 0) {
        moe_part8[(size_t)k * HIDDEN_SIZE + row] = s * topk_w[k];
    }
}

// Grouped Multi-Token MoE Gate+Up+SiLU (B >= 2, reuses weights up to 4x per chunk, 100% 0-diff!)
// Grid: (max_exp_grid, 128, 1), Threadgroup: (128, 1, 1) -> 4 rows per TG
template<uint GU_TYPE>
kernel void k_moe_gu_silu_grouped(
    device const ExpLoc* locs      [[buffer(0)]],
    device const uchar* slab0      [[buffer(1)]],
    device const uchar* slab1      [[buffer(2)]],
    device const uchar* slab2      [[buffer(3)]],
    device const uchar* stage      [[buffer(4)]],
    device const int* active_exps  [[buffer(5)]],
    device const int* n_active_ptr [[buffer(6)]],
    device const int* exp_offsets  [[buffer(7)]],
    device const int* sorted_tok   [[buffer(8)]],
    device const bfloat* x         [[buffer(9)]],  // [B, 2048]
    device bfloat* inter           [[buffer(10)]], // [B*8, 512] indexed by sorted pos!
    constant MoeParams& p          [[buffer(11)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sgid                      [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    int act_idx = int(tgid.x);
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int row = int(tgid.y) * 4 + int(sgid);
    if (row >= MOE_INTER) return;

    device const uchar* base = resolve_exp_ptr(locs[exp_id], slab0, slab1, slab2, stage);
    device const uchar* gp = base + (size_t)row * p.gu_row_bytes;
    device const uchar* up = base + p.up_off + (size_t)row * p.gu_row_bytes;
    int sub8 = int(lane) & 7;
    int sb0  = int(lane) >> 3;

    // Process each token hitting this expert with the EXACT same K-order as T=1!
    for (int i = 0; i < cnt; ++i) {
        int tok = sorted_tok[start + i];
        device const bfloat* xp = x + (size_t)tok * HIDDEN_SIZE;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_bf16<GU_TYPE, 1>(gp, kbx, sub8, xp, HIDDEN_SIZE, 1, ag);
            dot256_sub8_bf16<GU_TYPE, 1>(up, kbx, sub8, xp, HIDDEN_SIZE, 1, au);
        }
        float g = simd_sum(ag[0]);
        float u = simd_sum(au[0]);
        if (lane == 0) {
            inter[(size_t)(start + i) * MOE_INTER + row] = bfloat(silu_f32(g) * u);
        }
    }
}

// Grouped Multi-Token MoE Down (B >= 2, reuses weights up to 8x per chunk, 100% 0-diff!)
// Grid: (max_exp_grid, 256, 1), Threadgroup: (128, 1, 1) -> 8 rows per TG
template<uint DN_TYPE>
kernel void k_moe_down_grouped(
    device const ExpLoc* locs      [[buffer(0)]],
    device const uchar* slab0      [[buffer(1)]],
    device const uchar* slab1      [[buffer(2)]],
    device const uchar* slab2      [[buffer(3)]],
    device const uchar* stage      [[buffer(4)]],
    device const int* active_exps  [[buffer(5)]],
    device const int* n_active_ptr [[buffer(6)]],
    device const int* exp_offsets  [[buffer(7)]],
    device const int* sorted_tok   [[buffer(8)]],
    device const int* sorted_slot  [[buffer(9)]],
    device const float* topk_w     [[buffer(10)]],
    device const bfloat* inter     [[buffer(11)]], // [B*8, 512]
    device float* moe_part8        [[buffer(12)]], // [B, 8, 2048]
    constant MoeParams& p          [[buffer(13)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    int act_idx = int(tgid.x);
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int local_row = int(tid) >> 4;
    int lane16    = int(tid) & 15;
    int row = int(tgid.y) * 8 + local_row;
    if (row >= HIDDEN_SIZE) return;

    device const uchar* dp = resolve_exp_ptr(locs[exp_id], slab0, slab1, slab2, stage)
                           + p.dn_off + (size_t)row * p.dn_row_bytes;
    int sub8 = lane16 & 7;
    int kbx  = lane16 >> 3;

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        device const bfloat* xp = inter + (size_t)(start + chunk) * MOE_INTER;
        if (m == 1) {
            float acc[1] = {0.0f};
            dot256_sub8_bf16<DN_TYPE, 1>(dp, kbx, sub8, xp, MOE_INTER, 1, acc);
            float s = acc[0];
            s += simd_shuffle_xor(s, 8); s += simd_shuffle_xor(s, 4);
            s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 1);
            if (lane16 == 0) {
                int pos = start + chunk;
                int tok = sorted_tok[pos], slot = sorted_slot[pos];
                moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
            }
        } else {
            float acc[8] = {0,0,0,0,0,0,0,0};
            dot256_sub8_bf16<DN_TYPE, 8>(dp, kbx, sub8, xp, MOE_INTER, m, acc);
            for (int t = 0; t < m; ++t) {
                float s = acc[t];
                s += simd_shuffle_xor(s, 8); s += simd_shuffle_xor(s, 4);
                s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 1);
                if (lane16 == 0) {
                    int pos = start + chunk + t;
                    int tok = sorted_tok[pos], slot = sorted_slot[pos];
                    moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
                }
            }
        }
    }
}

// ============================================================================
// 7. Output HC SiLU + Fused Zero-Logit-Buffer LM-Head Argmax (Stage 1 & 2)
// ============================================================================
kernel void k_out_hc_silu_256(
    device const float* in_f32 [[buffer(0)]],
    device bfloat* out_bf      [[buffer(1)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    out_bf[(size_t)b * 256 + tid] = bfloat(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

struct LmHeadParams {
    uint32_t row_bytes;
    int active_B;
    int vocab_limit;
    int n_parts;
};

template<uint GTYPE, uint BT>
kernel void k_lm_head_argmax_stage1(
    device const uchar* W      [[buffer(0)]],
    device const bfloat* X     [[buffer(1)]], // [B, 2048]
    device float* part_val     [[buffer(2)]], // [B, n_parts]
    device int* part_id        [[buffer(3)]], // [B, n_parts]
    constant LmHeadParams& p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgid                  [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    int sub8 = int(lane) & 7;
    int sb0  = int(lane) >> 3;
    int global_sg = int(tgid) * 4 + int(sgid);
    int total_sg  = p.n_parts * 4;

    float best_v[BT];
    int   best_i[BT];
    for (uint t = 0; t < BT; ++t) { best_v[t] = -1e30f; best_i[t] = 0; }

    for (int row = global_sg; row < VOCAB_SIZE; row += total_sg) {
        device const uchar* rp = W + (size_t)row * p.row_bytes;
        float acc[BT];
        for (uint t = 0; t < BT; ++t) acc[t] = 0.0f;
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_bf16<GTYPE, BT>(rp, kbx, sub8, X, HIDDEN_SIZE, p.active_B, acc);
        }
        for (uint t = 0; t < BT; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0 && (int)t < p.active_B && s > best_v[t]) {
                best_v[t] = s; best_i[t] = row;
            }
        }
    }

    threadgroup float sv[BT][4];
    threadgroup int   si[BT][4];
    if (lane == 0) {
        for (uint t = 0; t < BT; ++t) { sv[t][sgid] = best_v[t]; si[t][sgid] = best_i[t]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < p.active_B) {
        int t = int(tid);
        float bv = sv[t][0]; int bi = si[t][0];
        for (int w = 1; w < 4; ++w) {
            if (sv[t][w] > bv || (sv[t][w] == bv && si[t][w] < bi)) { bv = sv[t][w]; bi = si[t][w]; }
        }
        part_val[(size_t)t * p.n_parts + tgid] = bv;
        part_id [(size_t)t * p.n_parts + tgid] = bi;
    }
}

kernel void k_lm_head_argmax_stage2(
    device const float* part_val [[buffer(0)]],
    device const int* part_id    [[buffer(1)]],
    device int64_t* out_ids      [[buffer(2)]],
    constant int& n_parts        [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    float bv = -1e30f; int bi = 0;
    for (int i = int(tid); i < n_parts; i += 256) {
        float v = part_val[(size_t)b * n_parts + i];
        int id  = part_id [(size_t)b * n_parts + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    threadgroup float sv[256];
    threadgroup int   si[256];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 128; s > 0; s >>= 1) {
        if (int(tid) < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_ids[b] = int64_t(si[0]);
}

// ============================================================================
// 8. DFlash2 Drafter Kernels (Taps, Norms, Grouped Conv, SwiGLU, Attention, Top-16)
// ============================================================================
kernel void k_df_capture_tap(
    device const bfloat* mixed_in [[buffer(0)]],
    device bfloat* taps_cat       [[buffer(1)]],
    constant int& tap_slot        [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    int d = int(gid.x), b = int(gid.y);
    if (d < HIDDEN_SIZE) {
        taps_cat[(size_t)b * 10240 + tap_slot * HIDDEN_SIZE + d] = mixed_in[(size_t)b * HIDDEN_SIZE + d];
    }
}

kernel void k_df_plain_rmsnorm(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int b = int(tgid);
    device const bfloat* xp = x + (size_t)b * HIDDEN_SIZE + tid * 8;
    device const bfloat* wp = weight + tid * 8;
    float xf[8], sq = 0.0f;
    for (int j = 0; j < 8; ++j) { xf[j] = float(xp[j]); sq = fma(xf[j], xf[j], sq); }
    sq = simd_sum(sq);
    threadgroup float sm[8];
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = rsqrt(tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device bfloat* op = out + (size_t)b * HIDDEN_SIZE + tid * 8;
    for (int j = 0; j < 8; ++j) op[j] = bfloat(xf[j] * inv * float(wp[j]));
}

kernel void k_df_add_rmsnorm(
    device const bfloat* delta  [[buffer(0)]],
    device bfloat* residual     [[buffer(1)]],
    device const bfloat* weight [[buffer(2)]],
    device bfloat* out          [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sgid                   [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    int b = int(tgid);
    device const bfloat* dp = delta + (size_t)b * HIDDEN_SIZE + tid * 8;
    device bfloat* rp       = residual + (size_t)b * HIDDEN_SIZE + tid * 8;
    device const bfloat* wp = weight + tid * 8;
    float xf[8], sq = 0.0f;
    for (int j = 0; j < 8; ++j) {
        bfloat s = bfloat(float(rp[j]) + float(dp[j]));
        rp[j] = s;
        float fs = float(s);
        xf[j] = fs;
        sq = fma(fs, fs, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sm[8];
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = (sm[0] + sm[1] + sm[2] + sm[3]) + (sm[4] + sm[5] + sm[6] + sm[7]);
        sm[0] = rsqrt(tot * (1.0f / float(HIDDEN_SIZE)) + RMS_NORM_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    device bfloat* op = out + (size_t)b * HIDDEN_SIZE + tid * 8;
    for (int j = 0; j < 8; ++j) op[j] = bfloat(xf[j] * inv * float(wp[j]));
}

kernel void k_df_grouped_conv(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* coeffs [[buffer(1)]],
    device const bfloat* base   [[buffer(2)]],
    device bfloat* out          [[buffer(3)]],
    constant int& side          [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    int b = int(tgid);
    int d0 = int(tid) * 8;
    int g  = d0 >> 4;
    float c0_off = float(coeffs[(size_t)b * 512 + (side * 2 + 0) * 128 + g]);
    float c1_off = float(coeffs[(size_t)b * 512 + (side * 2 + 1) * 128 + g]);

    device const bfloat* x0 = x + (size_t)b * HIDDEN_SIZE + d0;
    device const bfloat* b0 = base + (side * 2 + 0) * HIDDEN_SIZE + d0;
    float yf[8];
    for (int j = 0; j < 8; ++j) yf[j] = (float(b0[j]) + c0_off) * float(x0[j]);
    if (b >= 1) {
        device const bfloat* x1 = x + (size_t)(b - 1) * HIDDEN_SIZE + d0;
        device const bfloat* b1 = base + (side * 2 + 1) * HIDDEN_SIZE + d0;
        for (int j = 0; j < 8; ++j) yf[j] = fma(float(b1[j]) + c1_off, float(x1[j]), yf[j]);
    }
    device bfloat* op = out + (size_t)b * HIDDEN_SIZE + d0;
    for (int j = 0; j < 8; ++j) op[j] = bfloat(yf[j]);
}

kernel void k_df_swiglu_6144(
    device const bfloat* gu [[buffer(0)]], // [8, 12288]
    device bfloat* out      [[buffer(1)]], // [8, 6144]
    uint2 gid               [[thread_position_in_grid]]
) {
    int d = int(gid.x), b = int(gid.y);
    if (d >= 6144) return;
    float g = float(gu[(size_t)b * 12288 + d]);
    float u = float(gu[(size_t)b * 12288 + 6144 + d]);
    out[(size_t)b * 6144 + d] = bfloat(silu_f32(g) * u);
}

kernel void k_df_store_ctx_kv(
    device const bfloat* kv_raw   [[buffer(0)]], // [B, 512]
    device const bfloat* kn_w     [[buffer(1)]], // [128]
    device const float* df_inv_f  [[buffer(2)]], // [64] precomputed FP64 inv_freq
    device bfloat* ctx_k          [[buffer(3)]], // [2048, 2, 128]
    device bfloat* ctx_v          [[buffer(4)]], // [2048, 2, 128]
    constant int& base_pos        [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x), kh = int(tgid.y), d = int(tid);
    int pos = base_pos + b;
    float kv = float(kv_raw[(size_t)b * 512 + kh * 128 + d]);
    float sq = simd_sum(kv * kv);
    threadgroup float sm[4];
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) sm[0] = rsqrt(((sm[0] + sm[1]) + (sm[2] + sm[3])) * (1.0f / 128.0f) + RMS_NORM_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kn = float(bfloat(kv * sm[0] * float(kn_w[d])));
    threadgroup float s_buf[128];
    s_buf[d] = kn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int pair = d & 63;
    float ang = float(pos) * df_inv_f[pair];
    float c = cos(ang), sn = sin(ang);
    float k_rot = (d < 64) ? (s_buf[d] * c - s_buf[d + 64] * sn)
                           : (s_buf[d] * c + s_buf[d - 64] * sn);
    int slot = pos & (DF_SLIDING_WIN - 1);
    ctx_k[((size_t)slot * 2 + kh) * 128 + d] = bfloat(k_rot);
    ctx_v[((size_t)slot * 2 + kh) * 128 + d] = kv_raw[(size_t)b * 512 + 256 + kh * 128 + d];
}

// DFlash2 Causal Sliding-Window GQA Attention: Grid (8, 16, 1), Threadgroup (128, 1, 1)
kernel void k_df_attn(
    device const bfloat* qkv      [[buffer(0)]],
    device const bfloat* qn_w     [[buffer(1)]],
    device const bfloat* kn_w     [[buffer(2)]],
    device const float* df_inv_f  [[buffer(3)]],
    device const bfloat* ctx_k    [[buffer(4)]],
    device const bfloat* ctx_v    [[buffer(5)]],
    device bfloat* out_bf16       [[buffer(6)]],
    constant int& ctx_len         [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sgid                     [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    int b  = int(tgid.x);
    int qh = int(tgid.y);
    int d  = int(tid);
    int kh = qh >> 3;
    int pos = ctx_len + b;
    const float SCALE = 0.08838834764831845f;

    threadgroup float sm[4];
    threadgroup float s_q[128];
    threadgroup float s_kblk[8][128];

    float qv = float(qkv[(size_t)b * 2560 + qh * 128 + d]);
    float sq = simd_sum(qv * qv);
    if (lane == 0) sm[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) sm[0] = rsqrt(((sm[0] + sm[1]) + (sm[2] + sm[3])) * (1.0f / 128.0f) + RMS_NORM_EPS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_q[d] = float(bfloat(qv * sm[0] * float(qn_w[d])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int pair = d & 63;
    float inv_f = df_inv_f[pair];
    float ang_q = float(pos) * inv_f;
    float cq = cos(ang_q), sqn = sin(ang_q);
    float q_rot_d = (d < 64) ? (s_q[d] * cq - s_q[d + 64] * sqn)
                             : (s_q[d] * cq + s_q[d - 64] * sqn);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_q[d] = float(bfloat(q_rot_d)) * SCALE;

    for (int tb = 0; tb <= b; ++tb) {
        float kv_raw = float(qkv[(size_t)tb * 2560 + 2048 + kh * 128 + d]);
        float sqk = simd_sum(kv_raw * kv_raw);
        if (lane == 0) sm[sgid] = sqk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d == 0) sm[0] = rsqrt(((sm[0] + sm[1]) + (sm[2] + sm[3])) * (1.0f / 128.0f) + RMS_NORM_EPS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_kblk[tb][d] = float(bfloat(kv_raw * sm[0] * float(kn_w[d])));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ang_k = float(ctx_len + tb) * inv_f;
        float ck = cos(ang_k), snk = sin(ang_k);
        float kr = (d < 64) ? (s_kblk[tb][d] * ck - s_kblk[tb][d + 64] * snk)
                            : (s_kblk[tb][d] * ck + s_kblk[tb][d - 64] * snk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_kblk[tb][d] = float(bfloat(kr));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q0 = s_q[lane * 4 + 0], q1 = s_q[lane * 4 + 1];
    float q2 = s_q[lane * 4 + 2], q3 = s_q[lane * 4 + 3];

    int win_start = max(0, (ctx_len + b) - DF_SLIDING_WIN + 1);
    int ctx_cnt   = max(0, ctx_len - win_start);
    int total_kv  = ctx_cnt + (b + 1);

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int idx = int(sgid); idx < total_kv; idx += 4) {
        float k0, k1, k2, k3;
        device const bfloat* v_ptr;
        if (idx < ctx_cnt) {
            int slot = (win_start + idx) & (DF_SLIDING_WIN - 1);
            size_t off = ((size_t)slot * 2 + kh) * 128;
            device const bfloat* kp = ctx_k + off + lane * 4;
            k0 = float(kp[0]); k1 = float(kp[1]); k2 = float(kp[2]); k3 = float(kp[3]);
            v_ptr = ctx_v + off + lane * 4;
        } else {
            int tb = idx - ctx_cnt;
            k0 = s_kblk[tb][lane * 4 + 0]; k1 = s_kblk[tb][lane * 4 + 1];
            k2 = s_kblk[tb][lane * 4 + 2]; k3 = s_kblk[tb][lane * 4 + 3];
            v_ptr = qkv + (size_t)tb * 2560 + 2304 + kh * 128 + lane * 4;
        }
        float dot = simd_sum(fma(q0, k0, fma(q1, k1, fma(q2, k2, q3 * k3))));
        float nm = max(m_max, dot);
        float al = (l_sum > 0.0f) ? exp(m_max - nm) : 0.0f;
        float pr = exp(dot - nm);
        a0 = fma(a0, al, pr * float(v_ptr[0]));
        a1 = fma(a1, al, pr * float(v_ptr[1]));
        a2 = fma(a2, al, pr * float(v_ptr[2]));
        a3 = fma(a3, al, pr * float(v_ptr[3]));
        l_sum = fma(l_sum, al, pr);
        m_max = nm;
    }

    threadgroup float s_m[4], s_l[4];
    threadgroup float s_o[4][128];
    if (lane == 0) { s_m[sgid] = m_max; s_l[sgid] = l_sum; }
    s_o[sgid][lane * 4 + 0] = a0; s_o[sgid][lane * 4 + 1] = a1;
    s_o[sgid][lane * 4 + 2] = a2; s_o[sgid][lane * 4 + 3] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = -1e30f;
    for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = max(gm, s_m[w]);
    float gl = 0.0f, go = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = exp(s_m[w] - gm);
            gl += s_l[w] * fac;
            go += s_o[w][d] * fac;
        }
    }
    out_bf16[((size_t)b * 16 + qh) * 128 + d] = bfloat((gl > 0.0f) ? (go / gl) : 0.0f);
}

// DFlash2 Top-16 LM-Head Stage 1 (directly on target's lm_head!)
template<uint GTYPE>
kernel void k_df_lmhead_topk16_stage1(
    device const uchar* W      [[buffer(0)]],
    device const bfloat* X     [[buffer(1)]], // [7, 2048] (slots 1..7!)
    device float* part_vals    [[buffer(2)]], // [7, DF_TOPK_BLOCKS, 16]
    device int* part_ids       [[buffer(3)]], // [7, DF_TOPK_BLOCKS, 16]
    constant LmHeadParams& p   [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sgid                  [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    int sub8 = int(lane) & 7;
    int sb0  = int(lane) >> 3;
    int global_sg = int(tgid) * 4 + int(sgid);
    int total_sg  = DF_TOPK_BLOCKS * 4;

    threadgroup float s_v[4][7][16];
    threadgroup int   s_i[4][7][16];
    threadgroup float s_min[4][7];
    threadgroup int   s_min_pos[4][7];

    if (lane < 16) {
        for (int s = 0; s < 7; ++s) { s_v[sgid][s][lane] = -1e30f; s_i[sgid][s][lane] = 0; }
    }
    if (lane < 7) { s_min[sgid][lane] = -1e30f; s_min_pos[sgid][lane] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int row = global_sg; row < p.vocab_limit; row += total_sg) {
        device const uchar* rp = W + (size_t)row * p.row_bytes;
        float acc[7] = {0,0,0,0,0,0,0};
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_bf16<GTYPE, 7>(rp, kbx, sub8, X, HIDDEN_SIZE, 7, acc);
        }
        for (int s = 0; s < 7; ++s) {
            float val = simd_sum(acc[s]);
            if (lane == 0 && val > s_min[sgid][s]) {
                int mp = s_min_pos[sgid][s];
                s_v[sgid][s][mp] = val;
                s_i[sgid][s][mp] = row;
                float mv = s_v[sgid][s][0]; int mi = 0;
                for (int k = 1; k < 16; ++k) {
                    if (s_v[sgid][s][k] < mv) { mv = s_v[sgid][s][k]; mi = k; }
                }
                s_min[sgid][s] = mv;
                s_min_pos[sgid][s] = mi;
            }
        }
    }
    if (p.vocab_limit < 248096 && global_sg < 64) {
        int row = 248032 + global_sg;
        device const uchar* rp = W + (size_t)row * p.row_bytes;
        float acc[7] = {0,0,0,0,0,0,0};
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_bf16<GTYPE, 7>(rp, kbx, sub8, X, HIDDEN_SIZE, 7, acc);
        }
        for (int s = 0; s < 7; ++s) {
            float val = simd_sum(acc[s]);
            if (lane == 0 && val > s_min[sgid][s]) {
                int mp = s_min_pos[sgid][s];
                s_v[sgid][s][mp] = val;
                s_i[sgid][s][mp] = row;
                float mv = s_v[sgid][s][0]; int mi = 0;
                for (int k = 1; k < 16; ++k) {
                    if (s_v[sgid][s][k] < mv) { mv = s_v[sgid][s][k]; mi = k; }
                }
                s_min[sgid][s] = mv;
                s_min_pos[sgid][s] = mi;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 7) {
        int s = int(tid);
        for (int ok = 0; ok < 16; ++ok) {
            int bw = 0, bk = 0; float bv = -1e30f;
            for (int w = 0; w < 4; ++w) {
                for (int k = 0; k < 16; ++k) {
                    float v = s_v[w][s][k];
                    if (v > bv) { bv = v; bw = w; bk = k; }
                }
            }
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS + tgid) * 16 + ok;
            part_vals[dst] = bv;
            part_ids[dst]  = s_i[bw][s][bk];
            s_v[bw][s][bk] = -1e30f;
        }
    }
}

kernel void k_df_lmhead_topk16_stage2(
    device const float* part_vals [[buffer(0)]],
    device const int* part_ids    [[buffer(1)]],
    device float* out_vals        [[buffer(2)]],
    device int64_t* out_ids       [[buffer(3)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    int s = int(tgid);
    constexpr int N_TOT = DF_TOPK_BLOCKS * 16;
    device const float* pv = part_vals + (size_t)s * N_TOT;
    device const int*   pi = part_ids  + (size_t)s * N_TOT;
    threadgroup int   picked[16];
    threadgroup float rv[128];
    threadgroup int   ri[128];
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int bp = -1;
        for (int i = int(tid); i < N_TOT; i += 128) {
            float v = pv[i];
            if (v > bv) {
                bool used = false;
                for (int pp = 0; pp < k; ++pp) if (picked[pp] == i) { used = true; break; }
                if (!used) { bv = v; bp = i; }
            }
        }
        rv[tid] = bv; ri[tid] = bp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int st = 64; st > 0; st >>= 1) {
            if (int(tid) < st && rv[tid + st] > rv[tid]) { rv[tid] = rv[tid + st]; ri[tid] = ri[tid + st]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            int win = ri[0];
            picked[k] = win;
            out_vals[s * 16 + k] = (win >= 0) ? pv[win] : -1e30f;
            out_ids[s * 16 + k]  = (win >= 0) ? int64_t(pi[win]) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 9. Explicit Kernel Instantiations (Zero runtime type branches in hot loops!)
// ============================================================================
#define INST_MMV_TYPE(GT, NAME) \
    template [[host_name("mmv_" #NAME "_b1_bf16")]] kernel void k_ggml_mmv<GT, 1, false>(device const uchar*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint, uint); \
    template [[host_name("mmv_" #NAME "_b1_f32")]]  kernel void k_ggml_mmv<GT, 1, true> (device const uchar*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint, uint); \
    template [[host_name("mmv_" #NAME "_b8_bf16")]] kernel void k_ggml_mmv<GT, 8, false>(device const uchar*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint, uint); \
    template [[host_name("mmv_" #NAME "_b8_f32")]]  kernel void k_ggml_mmv<GT, 8, true> (device const uchar*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint, uint); \
    template [[host_name("moe_gu_t1_" #NAME)]]      kernel void k_moe_gu_silu_t1<GT>(device const ExpLoc*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const int*, device const bfloat*, device bfloat*, constant MoeParams&, uint2, uint, uint); \
    template [[host_name("moe_dn_t1_" #NAME)]]      kernel void k_moe_down_t1<GT>(device const ExpLoc*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const int*, device const float*, device const bfloat*, device float*, constant MoeParams&, uint2, uint); \
    template [[host_name("moe_gu_grp_" #NAME)]]     kernel void k_moe_gu_silu_grouped<GT>(device const ExpLoc*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const int*, device const int*, device const int*, device const int*, device const bfloat*, device bfloat*, constant MoeParams&, uint2, uint, uint); \
    template [[host_name("moe_dn_grp_" #NAME)]]     kernel void k_moe_down_grouped<GT>(device const ExpLoc*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const int*, device const int*, device const int*, device const int*, device const int*, device const float*, device const bfloat*, device float*, constant MoeParams&, uint2, uint);

INST_MMV_TYPE(GGML_TYPE_Q8_0,    q8_0)
INST_MMV_TYPE(GGML_TYPE_Q4_0,    q4_0)
INST_MMV_TYPE(GGML_TYPE_IQ4_NL,  iq4_nl)
INST_MMV_TYPE(GGML_TYPE_IQ4_XS,  iq4_xs)
INST_MMV_TYPE(GGML_TYPE_Q4_K,    q4_k)
INST_MMV_TYPE(GGML_TYPE_Q5_K,    q5_k)
INST_MMV_TYPE(GGML_TYPE_Q6_K,    q6_k)
INST_MMV_TYPE(GGML_TYPE_IQ3_S,   iq3_s)
INST_MMV_TYPE(GGML_TYPE_IQ3_XXS, iq3_xxs)
INST_MMV_TYPE(GGML_TYPE_IQ2_S,   iq2_s)
INST_MMV_TYPE(GGML_TYPE_IQ2_XS,  iq2_xs)
INST_MMV_TYPE(GGML_TYPE_IQ2_XXS, iq2_xxs)
INST_MMV_TYPE(GGML_TYPE_IQ1_M,   iq1_m)

template [[host_name("mmv_bf16_b1_bf16")]] kernel void k_bf16_mmv<1, false>(device const bfloat*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);
template [[host_name("mmv_bf16_b1_f32")]]  kernel void k_bf16_mmv<1, true> (device const bfloat*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);
template [[host_name("mmv_bf16_b8_bf16")]] kernel void k_bf16_mmv<8, false>(device const bfloat*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);
template [[host_name("mmv_bf16_b8_f32")]]  kernel void k_bf16_mmv<8, true> (device const bfloat*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);

template [[host_name("mmv_f32_b1_bf16")]]  kernel void k_f32_mmv<1, false>(device const float*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);
template [[host_name("mmv_f32_b1_f32")]]   kernel void k_f32_mmv<1, true> (device const float*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);
template [[host_name("mmv_f32_b8_bf16")]]  kernel void k_f32_mmv<8, false>(device const float*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);
template [[host_name("mmv_f32_b8_f32")]]   kernel void k_f32_mmv<8, true> (device const float*, device const bfloat*, device uchar*, constant MmvParams&, uint3, uint, uint);

#define INST_LM_TYPE(GT, NAME) \
    template [[host_name("lm_arg1_" #NAME "_b1")]] kernel void k_lm_head_argmax_stage1<GT, 1>(device const uchar*, device const bfloat*, device float*, device int*, constant LmHeadParams&, uint, uint, uint, uint); \
    template [[host_name("lm_arg1_" #NAME "_b8")]] kernel void k_lm_head_argmax_stage1<GT, 8>(device const uchar*, device const bfloat*, device float*, device int*, constant LmHeadParams&, uint, uint, uint, uint); \
    template [[host_name("df_lm1_"  #NAME)]]       kernel void k_df_lmhead_topk16_stage1<GT>(device const uchar*, device const bfloat*, device float*, device int*, constant LmHeadParams&, uint, uint, uint, uint);

INST_LM_TYPE(GGML_TYPE_Q6_K,   q6_k)
INST_LM_TYPE(GGML_TYPE_Q8_0,   q8_0)
INST_LM_TYPE(GGML_TYPE_Q4_K,   q4_k)
INST_LM_TYPE(GGML_TYPE_Q5_K,   q5_k)
INST_LM_TYPE(GGML_TYPE_IQ4_XS, iq4_xs)

kernel void k_copy_u32(
    device const uint32_t* src [[buffer(0)]],
    device uint32_t* dst       [[buffer(1)]],
    constant uint32_t& count   [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid < count) dst[gid] = src[gid];
}

kernel void k_acc_exp_hist(
    device const int* topk_ids       [[buffer(0)]],
    device atomic_uint* layer_hist   [[buffer(1)]],
    constant uint32_t& count         [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]]
) {
    if (gid < count) {
        int e = topk_ids[gid];
        if (e >= 0 && e < NUM_EXPERTS) {
            atomic_fetch_add_explicit(&layer_hist[e], 1u, memory_order_relaxed);
        }
    }
}
