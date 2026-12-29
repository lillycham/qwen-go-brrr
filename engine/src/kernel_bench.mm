#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const char* kKernelBenchMSL = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemvParams {
    uint N;
    uint K;
    uint M;
};

// ============================================================================
// 1A. K=1 Q4_g64 GEMV (4 SIMD groups = 4 rows / TG)
// ============================================================================
kernel void q4_g64_gemv_k1(
    device const uint32_t* W_q   [[buffer(0)]],
    device const half2*    W_sb  [[buffer(1)]],
    device const half*     X     [[buffer(2)]],
    device float*          Y     [[buffer(3)]],
    constant GemvParams&   p     [[buffer(4)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint tgpig     [[threadgroup_position_in_grid]]
) {
    uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;

    uint n_u32 = p.K >> 3;
    uint n_grp = p.K >> 6;
    device const uint32_t* w_row = W_q + (ulong)row * n_u32;
    device const half2*   sb_row = W_sb + (ulong)row * n_grp;

    float acc = 0.0f;
    for (uint u = simd_lane; u < n_u32; u += 32) {
        uint32_t packed = w_row[u];
        half2 sb = sb_row[u >> 3];
        float s = float(sb.x);
        float b = float(sb.y);

        uint k0 = u << 3;
        half4 x0 = *(device const half4*)(X + k0);
        half4 x1 = *(device const half4*)(X + k0 + 4);

        float4 q0 = float4(
            float(packed & 0xFu),
            float((packed >> 4) & 0xFu),
            float((packed >> 8) & 0xFu),
            float((packed >> 12) & 0xFu)
        );
        float4 q1 = float4(
            float((packed >> 16) & 0xFu),
            float((packed >> 20) & 0xFu),
            float((packed >> 24) & 0xFu),
            float((packed >> 28) & 0xFu)
        );

        float4 fx0 = float4(x0);
        float4 fx1 = float4(x1);
        float dot_q = dot(q0, fx0) + dot(q1, fx1);
        float sum_x = (fx0.x + fx0.y + fx0.z + fx0.w) + (fx1.x + fx1.y + fx1.z + fx1.w);
        acc += s * dot_q + b * sum_x;
    }

    acc = simd_sum(acc);
    if (simd_lane == 0) {
        Y[row] = acc;
    }
}

// ============================================================================
// 1B. Register-Direct simdgroup_matrix Thin-GEMM for M in [2..8]!
//     ZERO threadgroup staging & ZERO barriers in the K-loop!
//     Uses Apple Silicon 8x8 lane mapping (fm, fn) + thread_elements() +
//     split-K across NSG=8 SIMD groups (1 reduction only at the very end!).
//     Layout: each 32-weight sub-block stores 16 bytes with byte j = (lo=w[j], hi=w[j+16]),
//     so 1 group of 64 weights = two 32-weight sub-blocks sharing half2 (scale, bias).
// ============================================================================
inline short lane_fm(ushort l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
inline short lane_fn(ushort l) { return (((l >> 2) & 2) << 1) + ((l & 1) << 1); }

kernel void q4_g64_reg_mma_m8(
    device const uint16_t* W_q   [[buffer(0)]], // [N, K/4] uint16 (8 ushorts = 16 bytes per 32-weight sub-block)
    device const half2*    W_sb  [[buffer(1)]], // [N, K/64] half2 (scale, bias)
    device const half*     X     [[buffer(2)]], // [8, K] half
    device float*          Y     [[buffer(3)]], // [M, N] float
    constant GemvParams&   p     [[buffer(4)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint tgpig     [[threadgroup_position_in_grid]]
) {
    // NSG = 8 SIMD groups (256 threads) split K; NT = 2 (16 output rows / TG)
    constexpr short NSG = 8;
    constexpr short NT  = 2;
    const short fm = lane_fm(simd_lane); // 0..7
    const short fn = lane_fn(simd_lane); // 0, 2, 4, 6

    const uint row0 = tgpig * (8 * NT);
    const uint n_blk32 = p.K >> 5; // K / 32 (number of 32-weight sub-blocks)
    const uint n_grp64 = p.K >> 6; // K / 64

    // Row pointers for NT=2 8-row tiles (clamped to N-1)
    device const uint16_t* w_ptr[NT];
    device const half2*   sb_ptr[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        uint r = min(row0 + 8 * t + (uint)fm, p.N - 1);
        w_ptr[t]  = W_q  + (ulong)r * (n_blk32 * 8) + fn; // fn in {0,2,4,6} -> ushort offset inside 8-ushort block!
        sb_ptr[t] = W_sb + (ulong)r * n_grp64;
    }

    // Input pointers for B columns fn and fn+1 (batch rows 0..7)
    device const half* x_ptr0 = X + (ulong)min((uint)fn,     p.M - 1) * p.K + 2 * fm;
    device const half* x_ptr1 = X + (ulong)min((uint)(fn+1), p.M - 1) * p.K + 2 * fm;
    const bool valid_col0 = ((uint)fn < p.M);
    const bool valid_col1 = ((uint)(fn + 1) < p.M);

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    constexpr ushort k1024 = 0x6400u;

    for (uint ib = simd_id; ib < n_blk32; ib += NSG) {
        uint g = ib >> 1; // group of 64

        // Load X sub-block (32 halfs): b0 = w[0..15] (2*fm, 2*fm+1), b1 = w[16..31] (2*fm+16, 2*fm+17)
        float2 b0_c0 = valid_col0 ? float2(*(device const half2*)(x_ptr0 + ib * 32))      : float2(0.0f);
        float2 b0_c1 = valid_col1 ? float2(*(device const half2*)(x_ptr1 + ib * 32))      : float2(0.0f);
        float2 b1_c0 = valid_col0 ? float2(*(device const half2*)(x_ptr0 + ib * 32 + 16)) : float2(0.0f);
        float2 b1_c1 = valid_col1 ? float2(*(device const half2*)(x_ptr1 + ib * 32 + 16)) : float2(0.0f);

        // Pre-scale b1 by 1/16 so high nibbles (0x00F0 = 16*q) need ZERO bit-shift!
        float2 b1s_c0 = b1_c0 * (1.0f / 16.0f);
        float2 b1s_c1 = b1_c1 * (1.0f / 16.0f);

        // Compute sum of X across the 32 weights for the affine bias term!
        // Wait: even cleaner — fold bias directly into half2(q) * s + b OR accumulate b * sum(x) via MMA!
        // Folding (q * s + b) into half2 ma takes only 1 fma and handles arbitrary group_size=64 bias!
        ushort2 q[NT];
        half2  sb[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            device const uint16_t* qs = w_ptr[t] + ib * 8;
            q[t]  = ushort2(qs[0], qs[1]);
            sb[t] = sb_ptr[t][g];
        }

        simdgroup_float8x8 mp[NT];
        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        // 4 MMA steps cover all 32 K-elements!
        // s=0: lo nibbles of low byte  (k = 2*fm + 0,  b0.x)
        // s=1: hi nibbles of low byte  (k = 2*fm + 16, b1.x / 16)
        // s=2: lo nibbles of high byte (k = 2*fm + 1,  b0.y)
        // s=3: hi nibbles of high byte (k = 2*fm + 17, b1.y / 16)
        // Note: For affine w = q*s + b, we can compute dot(q, x) * s + sum(x) * b, OR
        // write `h_lo = (1024 + q_lo) - 1024` and `h_hi = (1024 + 16*q_hi) - 1024`!
        // Even better: add `b / s`? No, s can be 0! Instead add `b` inside `ma`? Wait:
        // For s=0,2: `ma = fma(as_type<half2>((qq & 0x000F) | k1024), s, b - 1024*s)`!
        // For s=1,3: `ma = fma(as_type<half2>((qq & 0x00F0) | k1024), s, 16*b - 1024*s)` (since b1 is /16)!
        // ZERO extra MMA ops, ZERO bias sum overhead, exact affine Q4_g64!
        #pragma unroll
        for (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const bool is_b1 = (s & 1) != 0;
            const bool is_y  = (s >= 2);
            const float2 v0 = is_b1 ? b1s_c0 : b0_c0;
            const float2 v1 = is_b1 ? b1s_c1 : b0_c1;
            mb.thread_elements()[0] = is_y ? v0.y : v0.x;
            mb.thread_elements()[1] = is_y ? v1.y : v1.x;

            #pragma unroll
            for (short t = 0; t < NT; ++t) {
                const ushort2 qq = (s < 2) ? q[t] : (q[t] >> 8);
                const half2 s2 = half2(sb[t].x);
                const half2 b_adj = is_b1
                    ? fma(half2(-1024.0h), s2, half2(sb[t].y * 16.0h))
                    : fma(half2(-1024.0h), s2, half2(sb[t].y));
                const ushort mask = is_b1 ? 0x00F0u : 0x000Fu;
                const half2 h = fma(as_type<half2>((qq & mask) | k1024), s2, b_adj);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
            }
        }

        #pragma unroll
        for (short t = 0; t < NT; ++t) {
            acc[t][0] += mp[t].thread_elements()[0];
            acc[t][1] += mp[t].thread_elements()[1];
        }
    }

    // Single cross-SG reduction at the very end (NSG * NT * 64 floats = 4 KiB!)
    threadgroup float red[NSG][NT][64];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        red[simd_id][t][2 * simd_lane + 0] = acc[t][0];
        red[simd_id][t][2 * simd_lane + 1] = acc[t][1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = simd_id * 32 + simd_lane; idx < NT * 64; idx += NSG * 32) {
        float sum = 0.0f;
        uint t = idx >> 6;
        uint slot = idx & 63;
        #pragma unroll
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg][t][slot];
        }
        uint l = slot >> 1;
        uint e = slot & 1;
        uint r = row0 + 8 * t + lane_fm(l);
        uint m = lane_fn(l) + e;
        if (r < p.N && m < p.M) {
            Y[(ulong)m * p.N + r] = sum;
        }
    }
}

// ============================================================================
// 2. Gated DeltaNet Prefill:
//    (a) gdn_seq_f32:        Sequential FP32 baseline (llama.cpp style)
//    (b) gdn_wy_prep_mma:    Chunkwise C=32 WY prep using FP16 MMA
//    (c) gdn_wy_recur_h16:   Chunkwise C=32 recurrence using FP16 MMA + FP32 state
// ============================================================================
struct GdnParams {
    uint T;
    uint H_k;
    uint H_v;
};

kernel void gdn_seq_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device const float* B [[buffer(4)]],
    device float*       S [[buffer(5)]],
    device float*       O [[buffer(6)]],
    constant GdnParams& p [[buffer(7)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint lane = tpitg.x;
    uint sg   = tpitg.y;
    uint hv   = tgpig.y;
    uint hk   = hv >> 1;
    uint iv   = tgpig.x * 4 + sg;

    device float* s_row = S + ((ulong)hv * 128 + iv) * 128;
    float4 ls = *(device const float4*)(s_row + lane * 4);

    for (uint t = 0; t < p.T; ++t) {
        uint qk_off = (t * p.H_k + hk) * 128 + lane * 4;
        float4 qv = *(device const float4*)(Q + qk_off);
        float4 kv = *(device const float4*)(K + qk_off);
        float decay = exp(G[t * p.H_v + hv]);
        float beta  = B[t * p.H_v + hv];
        float v_val = V[(t * p.H_v + hv) * 128 + iv];

        ls *= decay;
        float sk = simd_sum(dot(ls, kv));
        float delta = (v_val - sk) * beta;
        ls += delta * kv;
        float out_v = simd_sum(dot(ls, qv));
        if (lane == 0) {
            O[(t * p.H_v + hv) * 128 + iv] = out_v;
        }
    }

    *(device float4*)(s_row + lane * 4) = ls;
}

kernel void gdn_wy_prep_mma_c32(
    device const float* Q      [[buffer(0)]],
    device const float* K      [[buffer(1)]],
    device const float* V      [[buffer(2)]],
    device const float* G      [[buffer(3)]],
    device const float* B      [[buffer(4)]],
    device half*        W_out  [[buffer(5)]],
    device half*        U_out  [[buffer(6)]],
    device half*        L_out  [[buffer(7)]],
    device float*       Gam_out[[buffer(8)]],
    constant GdnParams& p      [[buffer(9)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint chunk = tgpig.x;
    uint hv    = tgpig.y;
    uint hk    = hv >> 1;
    uint lane  = tpitg.x;
    uint sg    = tpitg.y;
    uint t0    = chunk * 32;

    // Total shmem: 8 + 8 + 4 + 4 + 2 + 0.256 = 26.25 KiB <= 32 KiB
    threadgroup half  sh_K[32][128];
    threadgroup half  sh_X[32][128];
    threadgroup float sh_T[32][32];
    threadgroup float sh_M[32][32];
    threadgroup half  sh_Th[32][32];
    threadgroup float sh_G[32];
    threadgroup float sh_B[32];

    if (sg == 0) {
        sh_B[lane] = B[(t0 + lane) * p.H_v + hv];
        float g_val = G[(t0 + lane) * p.H_v + hv];
        float cum = simd_prefix_inclusive_sum(g_val);
        sh_G[lane] = cum;
        Gam_out[((ulong)chunk * p.H_v + hv) * 32 + lane] = cum;
    }
    for (uint i = sg; i < 32; i += 4) {
        float4 kv = *(device const float4*)(K + ((t0 + i) * p.H_k + hk) * 128 + lane * 4);
        float4 qv = *(device const float4*)(Q + ((t0 + i) * p.H_k + hk) * 128 + lane * 4);
        *(threadgroup half4*)(&sh_K[i][lane * 4]) = half4(kv);
        *(threadgroup half4*)(&sh_X[i][lane * 4]) = half4(qv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. MMA: K @ K^T and Q @ K^T [32, 32]
    simdgroup_matrix<float, 8, 8> acc_kk[4], acc_qk[4];
    for (uint j = 0; j < 4; ++j) {
        acc_kk[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_qk[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint kk = 0; kk < 128; kk += 8) {
        simdgroup_matrix<half, 8, 8> mKi, mQi;
        simdgroup_load(mKi, &sh_K[sg * 8][kk], 128);
        simdgroup_load(mQi, &sh_X[sg * 8][kk], 128);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_matrix<half, 8, 8> mKjT;
            simdgroup_load(mKjT, &sh_K[j * 8][kk], 128, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_kk[j], mKi, mKjT, acc_kk[j]);
            simdgroup_multiply_accumulate(acc_qk[j], mQi, mKjT, acc_qk[j]);
        }
    }
    for (uint j = 0; j < 4; ++j) {
        simdgroup_store(acc_kk[j], &sh_T[sg * 8][j * 8], 32);
        simdgroup_store(acc_qk[j], &sh_M[sg * 8][j * 8], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* L_dst = L_out + ((ulong)chunk * p.H_v + hv) * 32 * 32;
    for (uint i = sg; i < 32; i += 4) {
        float gi = sh_G[i];
        float bi = sh_B[i];
        float eg = (lane <= i) ? exp(gi - sh_G[lane]) : 0.0f;
        L_dst[i * 32 + lane] = half((lane <= i) ? (sh_M[i][lane] * eg) : 0.0f);
        if (lane < i) {
            sh_T[i][lane] = -bi * eg * sh_T[i][lane];
        } else if (lane == i) {
            sh_T[i][lane] = 1.0f;
        } else {
            sh_T[i][lane] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        for (uint i = 1; i < 32; ++i) {
            float val = (lane < i) ? sh_T[i][lane] : 0.0f;
            for (uint m = lane + 1; m < i; ++m) {
                val += sh_T[i][m] * sh_T[m][lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) sh_T[i][lane] = val;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sg; i < 32; i += 4) {
        sh_Th[i][lane] = half(sh_T[i][lane]);
        float bi = sh_B[i];
        float be = bi * exp(sh_G[i]);
        half4 kv = *(threadgroup const half4*)(&sh_K[i][lane * 4]);
        *(threadgroup half4*)(&sh_K[i][lane * 4]) = kv * half(be);
        float4 vv = *(device const float4*)(V + ((t0 + i) * p.H_v + hv) * 128 + lane * 4);
        *(threadgroup half4*)(&sh_X[i][lane * 4]) = half4(vv * bi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* W_dst = W_out + ((ulong)chunk * p.H_v + hv) * 32 * 128;
    device half* U_dst = U_out + ((ulong)chunk * p.H_v + hv) * 32 * 128;
    for (uint db = 0; db < 128; db += 32) {
        simdgroup_matrix<float, 8, 8> acc_w[4], acc_u[4];
        for (uint j = 0; j < 4; ++j) {
            acc_w[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> mT;
            simdgroup_load(mT, &sh_Th[sg * 8][kk], 32);
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> mK, mV;
                simdgroup_load(mK, &sh_K[kk][db + j * 8], 128);
                simdgroup_load(mV, &sh_X[kk][db + j * 8], 128);
                simdgroup_multiply_accumulate(acc_w[j], mT, mK, acc_w[j]);
                simdgroup_multiply_accumulate(acc_u[j], mT, mV, acc_u[j]);
            }
        }
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc_w[j], &sh_T[sg * 8][j * 8], 32);
            simdgroup_store(acc_u[j], &sh_M[sg * 8][j * 8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < 32; r += 4) {
            W_dst[r * 128 + db + lane] = half(sh_T[r][lane]);
            U_dst[r * 128 + db + lane] = half(sh_M[r][lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// V_tile = 16 -> Grid = (8, H_v, 1) = 256 TGs, only 17.1 KiB SRAM -> 2x occupancy + single-pass sh_Sh[128][16]!
kernel void gdn_wy_recur_h16_c32(
    device const float* Q      [[buffer(0)]],
    device const float* K      [[buffer(1)]],
    device const half*  W_in   [[buffer(2)]],
    device const half*  U_in   [[buffer(3)]],
    device const half*  L_in   [[buffer(4)]],
    device const float* Gam_in [[buffer(5)]],
    device float*       S      [[buffer(6)]],
    device float*       O      [[buffer(7)]],
    constant GdnParams& p      [[buffer(8)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint v_tile = tgpig.x * 16; // 8 tiles of 16 cols -> 256 TGs!
    uint hv     = tgpig.y;
    uint hk     = hv >> 1;
    uint lane   = tpitg.x;
    uint sg     = tpitg.y;
    uint lid    = sg * 32 + lane;

    // Total shmem: 8 + 4 + 1 + 2 + 2 + 0.128 = 17.128 KiB (allows 2 concurrent TGs/core!)
    threadgroup float sh_S[128][16];  // 8 KiB (FP32 state)
    threadgroup half  sh_Sh[128][16]; // 4 KiB (FULL 128x16 FP16 mirror of S!)
    threadgroup half  sh_U[32][16];   // 1 KiB (U_hat)
    threadgroup half  sh_A[32][32];   // 2 KiB (staging tile)
    threadgroup float sh_O[32][16];   // 2 KiB (MMA store staging)
    threadgroup float sh_Gam[32];     // 128 B

    for (uint vl = 0; vl < 16; ++vl) {
        float val = S[((ulong)hv * 128 + (v_tile + vl)) * 128 + lid];
        sh_S[lid][vl]  = val;
        sh_Sh[lid][vl] = half(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_chunks = p.T >> 5;

    for (uint c = 0; c < n_chunks; ++c) {
        uint t0 = c * 32;
        ulong ch_hv = (ulong)c * p.H_v + hv;
        device const half* W_c = W_in + ch_hv * 32 * 128;
        device const half* U_c = U_in + ch_hv * 32 * 128;
        device const half* L_c = L_in + ch_hv * 32 * 32;

        if (sg == 0) {
            sh_Gam[lane] = Gam_in[ch_hv * 32 + lane];
        }
        // Load U_c[32, v_tile..v_tile+15]
        if (lane < 16) {
            for (uint r = sg; r < 32; r += 4) {
                sh_U[r][lane] = U_c[r * 128 + v_tile + lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- Step A & B1: W @ S and (Q*exp(Gam)) @ S directly from sh_Sh[128][16] ---
        simdgroup_matrix<float, 8, 8> acc_ws[2], acc_o[2];
        for (uint j = 0; j < 2; ++j) {
            acc_ws[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_o[j]  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // Load W_c directly via simdgroup_load from device memory (L2 cached across all 8 V-tiles of same head!)
        #pragma unroll
        for (uint kk = 0; kk < 128; kk += 8) {
            simdgroup_matrix<half, 8, 8> mW;
            simdgroup_load(mW, W_c + (sg * 8) * 128 + kk, 128);
            for (uint j = 0; j < 2; ++j) {
                simdgroup_matrix<half, 8, 8> mS;
                simdgroup_load(mS, &sh_Sh[kk][j * 8], 16);
                simdgroup_multiply_accumulate(acc_ws[j], mW, mS, acc_ws[j]);
            }
        }

        // Q_c * exp(Gam) @ S in 4 steps of 32 K
        for (uint kb = 0; kb < 128; kb += 32) {
            for (uint r = sg; r < 32; r += 4) {
                sh_A[r][lane] = half(Q[((t0 + r) * p.H_k + hk) * 128 + kb + lane] * exp(sh_Gam[r]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_matrix<half, 8, 8> mQ;
                simdgroup_load(mQ, &sh_A[sg * 8][kk], 32);
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_matrix<half, 8, 8> mS;
                    simdgroup_load(mS, &sh_Sh[kb + kk][j * 8], 16);
                    simdgroup_multiply_accumulate(acc_o[j], mQ, mS, acc_o[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // U_hat = U_c - W @ S
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc_ws[j], &sh_O[sg * 8][j * 8], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) {
            for (uint r = sg; r < 32; r += 4) {
                sh_U[r][lane] = half(float(sh_U[r][lane]) - sh_O[r][lane]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += L_c @ U_hat (L_c loaded directly via simdgroup_load from device memory — L2 cached across 8 V-tiles!)
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> mL;
            simdgroup_load(mL, L_c + (sg * 8) * 32 + kk, 32);
            for (uint j = 0; j < 2; ++j) {
                simdgroup_matrix<half, 8, 8> mU;
                simdgroup_load(mU, &sh_U[kk][j * 8], 16);
                simdgroup_multiply_accumulate(acc_o[j], mL, mU, acc_o[j]);
            }
        }
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc_o[j], &sh_O[sg * 8][j * 8], 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 16) {
            for (uint r = sg; r < 32; r += 4) {
                O[((t0 + r) * p.H_v + hv) * 128 + v_tile + lane] = sh_O[r][lane];
            }
        }

        // Step C: sh_S = exp(gam_end) * sh_S + (K_c * exp(gam_end - Gam))^T @ U_hat
        float gam_end = sh_Gam[31];
        float decay_end = exp(gam_end);
        for (uint kb = 0; kb < 128; kb += 32) {
            for (uint r = sg; r < 32; r += 4) {
                float d = exp(gam_end - sh_Gam[r]);
                sh_A[lane][r] = half(K[((t0 + r) * p.H_k + hk) * 128 + kb + lane] * d);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> acc_s[2];
            for (uint j = 0; j < 2; ++j) acc_s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_matrix<half, 8, 8> mK;
                simdgroup_load(mK, &sh_A[sg * 8][kk], 32);
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_matrix<half, 8, 8> mU;
                    simdgroup_load(mU, &sh_U[kk][j * 8], 16);
                    simdgroup_multiply_accumulate(acc_s[j], mK, mU, acc_s[j]);
                }
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_store(acc_s[j], &sh_O[sg * 8][j * 8], 16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < 16) {
                for (uint r = sg; r < 32; r += 4) {
                    float ns = sh_S[kb + r][lane] * decay_end + sh_O[r][lane];
                    sh_S[kb + r][lane]  = ns;
                    sh_Sh[kb + r][lane] = half(ns);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint vl = 0; vl < 16; ++vl) {
        S[((ulong)hv * 128 + (v_tile + vl)) * 128 + lid] = sh_S[lid][vl];
    }
}
)MSL";

static double gpu_ms(id<MTLCommandBuffer> cb, double fallback_ms) {
    if (cb.GPUStartTime > 0 && cb.GPUEndTime > cb.GPUStartTime) {
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
    return fallback_ms;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return 1;

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(kKernelBenchMSL) options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "MSL compile error:\n%s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
            NSError* e = nil;
            id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&e];
            if (!pso) {
                std::fprintf(stderr, "PSO error %s: %s\n", name, e.localizedDescription.UTF8String);
                std::exit(1);
            }
            return pso;
        };

        auto pso_k1        = make_pso("q4_g64_gemv_k1");
        auto pso_thin_mma  = make_pso("q4_g64_reg_mma_m8");
        auto pso_gdn_seq   = make_pso("gdn_seq_f32");
        auto pso_gdn_prep  = make_pso("gdn_wy_prep_mma_c32");
        auto pso_gdn_recur = make_pso("gdn_wy_recur_h16_c32");

        id<MTLCommandQueue> queue = [device newCommandQueue];

        // =====================================================================
        // PART 1: Q4_g64 GEMV (M=1) vs Hardware simdgroup_matrix Thin-GEMM (M=2,4,8)
        // =====================================================================
        struct ShapeSpec { const char* name; uint32_t N; uint32_t K; };
        ShapeSpec shapes[] = {
            {"in_proj_qkv",   8192,  2560},
            {"mlp_gate_up",  18432,  2560},
            {"mlp_down",      2560,  9216},
            {"lm_head_32k",  32768,  2560},
            {"lm_head_248k", 248320, 2560},
        };

        std::printf("=== Part 1: Q4_g64 GEMV (M=1) vs Hardware MMA Thin-GEMM (M=2,4,8) on %s ===\n",
                    device.name.UTF8String);
        std::printf("%-14s %7s %5s | %8s %7s | %8s %8s %8s | %7s | %10s\n",
                    "Shape", "N", "K", "M=1(ms)", "GB/s", "M=2(ms)", "M=4(ms)", "M=8(ms)", "M8/M1", "Parity");

        std::mt19937 rng(123);
        std::uniform_int_distribution<uint32_t> udist(0, 0xFFFFFFFFu);

        for (auto& sp : shapes) {
            size_t wq_bytes = (size_t)sp.N * (sp.K / 2);
            size_t sb_bytes = (size_t)sp.N * (sp.K / 64) * 4;
            size_t total_w_bytes = wq_bytes + sb_bytes;

            id<MTLBuffer> buf_wq = [device newBufferWithLength:wq_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_sb = [device newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_x  = [device newBufferWithLength:8 * sp.K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y1 = [device newBufferWithLength:sp.N * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_ym = [device newBufferWithLength:8 * sp.N * 4 options:MTLResourceStorageModeShared];

            // Realistic non-constant random nibbles + small scales
            uint32_t* wqp = (uint32_t*)buf_wq.contents;
            for (size_t i = 0; i < wq_bytes / 4; ++i) wqp[i] = udist(rng);
            uint16_t* sbp = (uint16_t*)buf_sb.contents;
            for (size_t i = 0; i < sb_bytes / 2; i += 2) {
                sbp[i]     = 0x2800; // ~0.03125h scale
                sbp[i + 1] = 0xB400; // -0.25h bias
            }
            uint16_t* xp = (uint16_t*)buf_x.contents;
            for (size_t i = 0; i < 8 * sp.K; ++i) xp[i] = (i & 1) ? 0x3800 : 0xB400; // 0.5h / -0.25h

            // Pack buf_wq_split in Q4_0 split-half nibble layout for q4_g64_reg_mma_m8 parity check!
            id<MTLBuffer> buf_wq_split = [device newBufferWithLength:wq_bytes options:MTLResourceStorageModeShared];
            const uint8_t* src_b = (const uint8_t*)buf_wq.contents;
            uint8_t* dst_b = (uint8_t*)buf_wq_split.contents;
            for (size_t blk = 0; blk < (size_t)sp.N * (sp.K / 32); ++blk) {
                const uint8_t* sb_in = src_b + blk * 16;
                uint8_t* db_out = dst_b + blk * 16;
                // src_b has w[2j] in lo, w[2j+1] in hi; dst_b wants byte j = (w[j], w[j+16])!
                uint8_t w32[32];
                for (int j = 0; j < 16; ++j) {
                    w32[2 * j]     = sb_in[j] & 0x0F;
                    w32[2 * j + 1] = sb_in[j] >> 4;
                }
                for (int j = 0; j < 16; ++j) {
                    db_out[j] = (w32[j] & 0x0F) | ((w32[j + 16] & 0x0F) << 4);
                }
            }

            auto run_k1 = [&]() -> double {
                struct { uint32_t N, K, M; } params{sp.N, sp.K, 1};
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_k1];
                [enc setBuffer:buf_wq offset:0 atIndex:0];
                [enc setBuffer:buf_sb offset:0 atIndex:1];
                [enc setBuffer:buf_x  offset:0 atIndex:2];
                [enc setBuffer:buf_y1 offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((sp.N + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                auto s = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                auto e = std::chrono::steady_clock::now();
                return gpu_ms(cb, std::chrono::duration<double, std::milli>(e - s).count());
            };

            auto run_mma = [&](uint32_t M) -> double {
                struct { uint32_t N, K, M; } params{sp.N, sp.K, M};
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_thin_mma];
                [enc setBuffer:buf_wq_split offset:0 atIndex:0];
                [enc setBuffer:buf_sb offset:0 atIndex:1];
                [enc setBuffer:buf_x  offset:0 atIndex:2];
                [enc setBuffer:buf_ym offset:0 atIndex:3];
                [enc setBytes:&params length:sizeof(params) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((sp.N + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                auto s = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                auto e = std::chrono::steady_clock::now();
                return gpu_ms(cb, std::chrono::duration<double, std::milli>(e - s).count());
            };

            // Verify row 0 parity between K=1 GEMV and M=8 MMA!
            for (int i = 0; i < 6; ++i) run_k1();
            for (int i = 0; i < 6; ++i) run_mma(8);
            float* y1 = (float*)buf_y1.contents;
            float* ym = (float*)buf_ym.contents;
            float max_err = 0.0f;
            for (uint32_t i = 0; i < sp.N; ++i) max_err = std::max(max_err, std::fabs(y1[i] - ym[i]));

            double t1 = 1e9, t2 = 1e9, t4 = 1e9, t8 = 1e9;
            for (int i = 0; i < 15; ++i) t1 = std::min(t1, run_k1());
            for (int i = 0; i < 15; ++i) t2 = std::min(t2, run_mma(2));
            for (int i = 0; i < 15; ++i) t4 = std::min(t4, run_mma(4));
            for (int i = 0; i < 15; ++i) t8 = std::min(t8, run_mma(8));

            double bw = (double(total_w_bytes) / 1e9) / (t1 * 1e-3);
            std::printf("%-14s %7u %5u | %8.3f %7.1f | %8.3f %8.3f %8.3f | %6.2fx | %.2e\n",
                        sp.name, sp.N, sp.K, t1, bw, t2, t4, t8, t8 / t1, max_err);
        }

        // =====================================================================
        // PART 2: Gated DeltaNet Prefill — Seq FP32 vs FP16-MMA Chunkwise WY (C=32)
        // =====================================================================
        std::printf("\n=== Part 2: Gated DeltaNet Prefill — Seq FP32 vs FP16-MMA Chunkwise WY (C=32) ===\n");
        std::printf("%6s | %9s %9s | %8s %8s %9s %9s | %7s | %12s\n",
                    "T", "Seq 1L", "Seq 24L", "Prep 1L", "Rec 1L", "WY 1L", "WY 24L", "Speedup", "MaxDiff");

        uint32_t seq_lens[] = {128, 512, 2048, 8192};
        std::normal_distribution<float> norm(0.0f, 0.25f);
        std::uniform_real_distribution<float> unif_g(-0.25f, -0.005f);
        std::uniform_real_distribution<float> unif_b(0.05f, 0.5f);

        for (uint32_t T : seq_lens) {
            constexpr uint32_t Hk = 16, Hv = 32, D = 128;
            uint32_t n_chunks = T / 32;

            id<MTLBuffer> bQ   = [device newBufferWithLength:(size_t)T * Hk * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bK   = [device newBufferWithLength:(size_t)T * Hk * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bV   = [device newBufferWithLength:(size_t)T * Hv * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bG   = [device newBufferWithLength:(size_t)T * Hv * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bB   = [device newBufferWithLength:(size_t)T * Hv * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS1  = [device newBufferWithLength:(size_t)Hv * D * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS2  = [device newBufferWithLength:(size_t)Hv * D * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO1  = [device newBufferWithLength:(size_t)T * Hv * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO2  = [device newBufferWithLength:(size_t)T * Hv * D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW   = [device newBufferWithLength:(size_t)n_chunks * Hv * 32 * D * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bU   = [device newBufferWithLength:(size_t)n_chunks * Hv * 32 * D * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bL   = [device newBufferWithLength:(size_t)n_chunks * Hv * 32 * 32 * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bGam = [device newBufferWithLength:(size_t)n_chunks * Hv * 32 * 4 options:MTLResourceStorageModeShared];

            float* pQ = (float*)bQ.contents;
            float* pK = (float*)bK.contents;
            float* pV = (float*)bV.contents;
            float* pG = (float*)bG.contents;
            float* pB = (float*)bB.contents;

            for (size_t th = 0; th < (size_t)T * Hk; ++th) {
                float nq = 0.0f, nk = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    float q = norm(rng), k = norm(rng);
                    pQ[th * D + d] = q;
                    pK[th * D + d] = k;
                    nq += q * q;
                    nk += k * k;
                }
                float inv_q = (1.0f / std::sqrt(nq + 1e-6f)) / std::sqrt(float(D));
                float inv_k = 1.0f / std::sqrt(nk + 1e-6f);
                for (uint32_t d = 0; d < D; ++d) {
                    pQ[th * D + d] *= inv_q;
                    pK[th * D + d] *= inv_k;
                }
            }
            for (size_t i = 0; i < (size_t)T * Hv * D; ++i) pV[i] = norm(rng);
            for (size_t i = 0; i < (size_t)T * Hv; ++i) {
                pG[i] = unif_g(rng);
                pB[i] = unif_b(rng);
            }

            struct { uint32_t T, H_k, H_v; } gp{T, Hk, Hv};

            auto run_seq = [&]() -> double {
                std::memset(bS1.contents, 0, (size_t)Hv * D * D * 4);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_gdn_seq];
                [enc setBuffer:bQ  offset:0 atIndex:0];
                [enc setBuffer:bK  offset:0 atIndex:1];
                [enc setBuffer:bV  offset:0 atIndex:2];
                [enc setBuffer:bG  offset:0 atIndex:3];
                [enc setBuffer:bB  offset:0 atIndex:4];
                [enc setBuffer:bS1 offset:0 atIndex:5];
                [enc setBuffer:bO1 offset:0 atIndex:6];
                [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(32, Hv, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding];
                auto s = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                auto e = std::chrono::steady_clock::now();
                return gpu_ms(cb, std::chrono::duration<double, std::milli>(e - s).count());
            };

            auto run_prep = [&]() -> double {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_gdn_prep];
                [enc setBuffer:bQ   offset:0 atIndex:0];
                [enc setBuffer:bK   offset:0 atIndex:1];
                [enc setBuffer:bV   offset:0 atIndex:2];
                [enc setBuffer:bG   offset:0 atIndex:3];
                [enc setBuffer:bB   offset:0 atIndex:4];
                [enc setBuffer:bW   offset:0 atIndex:5];
                [enc setBuffer:bU   offset:0 atIndex:6];
                [enc setBuffer:bL   offset:0 atIndex:7];
                [enc setBuffer:bGam offset:0 atIndex:8];
                [enc setBytes:&gp length:sizeof(gp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(n_chunks, Hv, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding];
                auto s = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                auto e = std::chrono::steady_clock::now();
                return gpu_ms(cb, std::chrono::duration<double, std::milli>(e - s).count());
            };

            auto run_recur = [&]() -> double {
                std::memset(bS2.contents, 0, (size_t)Hv * D * D * 4);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_gdn_recur];
                [enc setBuffer:bQ   offset:0 atIndex:0];
                [enc setBuffer:bK   offset:0 atIndex:1];
                [enc setBuffer:bW   offset:0 atIndex:2];
                [enc setBuffer:bU   offset:0 atIndex:3];
                [enc setBuffer:bL   offset:0 atIndex:4];
                [enc setBuffer:bGam offset:0 atIndex:5];
                [enc setBuffer:bS2  offset:0 atIndex:6];
                [enc setBuffer:bO2  offset:0 atIndex:7];
                [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(8, Hv, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding];
                auto s = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                auto e = std::chrono::steady_clock::now();
                return gpu_ms(cb, std::chrono::duration<double, std::milli>(e - s).count());
            };

            run_seq();
            run_prep();
            run_recur();

            float* o1 = (float*)bO1.contents;
            float* o2 = (float*)bO2.contents;
            float max_diff = 0.0f;
            for (size_t i = 0; i < (size_t)T * Hv * D; ++i) {
                max_diff = std::max(max_diff, std::fabs(o1[i] - o2[i]));
            }
            float* s1 = (float*)bS1.contents;
            float* s2 = (float*)bS2.contents;
            float max_s_diff = 0.0f;
            for (size_t i = 0; i < (size_t)Hv * D * D; ++i) {
                max_s_diff = std::max(max_s_diff, std::fabs(s1[i] - s2[i]));
            }

            double best_seq = 1e9, best_prep = 1e9, best_rec = 1e9;
            int reps = (T >= 8192) ? 4 : 8;
            for (int r = 0; r < reps; ++r) {
                best_seq  = std::min(best_seq,  run_seq());
                best_prep = std::min(best_prep, run_prep());
                best_rec  = std::min(best_rec,  run_recur());
            }
            double wy_1l = best_prep + best_rec;
            std::printf("%6u | %9.3f %9.1f | %8.3f %8.3f %9.3f %9.1f | %6.2fx | %.1e(S:%.1e)\n",
                        T, best_seq, best_seq * 24.0, best_prep, best_rec, wy_1l, wy_1l * 24.0,
                        best_seq / wy_1l, max_diff, max_s_diff);
        }
    }
    return 0;
}
