#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Common Parameter Structs (shared with qgb_engine.mm)
// ============================================================================
struct EmbedParams {
    uint T;
    uint D;
    uint n_blk32;
    uint n_grp64;
};

struct RmsNormParams {
    uint T;
    uint D;
    float eps;
    uint add_residual;
};

struct LinearParams {
    uint N;
    uint K;
    uint M;
    uint add_residual;
};

struct ConvReplayParams {
    uint T;
    uint conv_dim;      // 8192
    uint qkvzba_stride; // 12352
    uint n_rep;
    uint keep;
};

struct GdnGateParams {
    uint T;
    uint H_k;           // 16
    uint H_v;           // 32
    uint qkvzba_stride; // 12352
};

struct GdnParams {
    uint T;
    uint H_k;           // 16
    uint H_v;           // 32
};

struct GdnReplayParams {
    uint T;
    uint H_k;
    uint H_v;
    uint n_rep;
    uint keep;
};

struct GatedNormParams {
    uint T;
    uint H_v;           // 32
    uint qkvzba_stride; // 12352
    float eps;
};

struct AttnPrepParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint H_q;           // 16
    uint H_kv;          // 4
    uint D_head;        // 256
    uint D_rot;         // 64
    float eps;
    float rope_theta;   // 1e7
    uint projection_stride;
};

struct AttnGqaParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint H_q;           // 16
    uint H_kv;          // 4
    uint D_head;        // 256
    float scale;        // 1 / sqrt(256) = 0.0625
};

struct SplitKvParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint H_q;           // 16
    uint H_kv;          // 4
    uint D_head;        // 256
    uint n_splits;      // adaptive 1..32
    float scale;        // 0.0625
};

struct SwiGluParams {
    uint T;
    uint inter;         // 9216
};

struct MtpConcatParams {
    uint T;
    uint D;
    uint n_blk32;
    uint n_grp64;
    float eps;
};

struct ShortlistParams {
    uint n_short;       // 49152
    uint spec_start;    // 248044
    uint spec_count;    // 32
    uint K;             // 2560
};

inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

inline short lane_fm(ushort l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
inline short lane_fn(ushort l) { return (((l >> 2) & 2) << 1) + ((l & 1) << 1); }

// ============================================================================
// 1. Q4_G64_SPLIT Embedding Lookup (outputs FP32 hidden state [T, D])
// ============================================================================
kernel void embed_lookup_q4(
    device const uint8_t* W_q   [[buffer(0)]],
    device const half2*   W_sb  [[buffer(1)]],
    device const int32_t* ids   [[buffer(2)]],
    device float*         out   [[buffer(3)]],
    constant EmbedParams& p     [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;

    uint tok = uint(ids[t]);
    uint blk = d >> 5;
    uint sub = d & 31;
    uint byte_idx = (sub < 16) ? sub : (sub - 16);
    uint8_t packed = W_q[((ulong)tok * p.n_blk32 + blk) * 16 + byte_idx];
    uint q = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
    half2 sb = W_sb[(ulong)tok * p.n_grp64 + (d >> 6)];
    out[(ulong)t * p.D + d] = float(q) * float(sb.x) + float(sb.y);
}

// ============================================================================
// 2. RMSNorm (FP32 input -> FP16 output ready for Q4 GEMV/MMA)
// ============================================================================
kernel void rmsnorm_f32_to_f16(
    device float*           X     [[buffer(0)]],
    device const float*     R     [[buffer(1)]],
    device const float*     W     [[buffer(2)]],
    device half*            Y_h16 [[buffer(3)]],
    constant RmsNormParams& p     [[buffer(4)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpg   [[threads_per_threadgroup]]
) {
    uint t = tgpig;
    if (t >= p.T) return;

    device float* x_row = X + (ulong)t * p.D;
    device const float* r_row = R + (ulong)t * p.D;
    device half* y_row = Y_h16 + (ulong)t * p.D;

    float sum_sq = 0.0f;
    for (uint d = tid; d < p.D; d += tpg) {
        float v = x_row[d];
        if (p.add_residual) {
            v += r_row[d];
            x_row[d] = v;
        }
        sum_sq += v * v;
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float tg_sums[32];
    uint lane = tid & 31;
    uint sg = tid >> 5;
    if (lane == 0) tg_sums[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        uint n_sg = (tpg + 31) >> 5;
        float total = (lane < n_sg) ? tg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) tg_sums[0] = rsqrt(total / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sums[0];

    for (uint d = tid; d < p.D; d += tpg) {
        y_row[d] = half(x_row[d] * inv_rms * W[d]);
    }
}

// ============================================================================
// 3A. Q4_G64_SPLIT GEMV for M=1 Decode (~103 GB/s on M4, ~61.6 GB/s on M1)
// ============================================================================
kernel void q4_g64_split_gemv_k1(
    device const uint4*    W_q   [[buffer(0)]],
    device const half2*    W_sb  [[buffer(1)]],
    device const half*     X     [[buffer(2)]],
    device float*          Y     [[buffer(3)]],
    device const float*    Res   [[buffer(4)]],
    constant LinearParams& p     [[buffer(5)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint tgpig     [[threadgroup_position_in_grid]]
) {
    uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;

    uint n_blk32 = p.K >> 5;
    uint n_grp64 = p.K >> 6;
    device const uint4* w_row  = W_q  + (ulong)row * n_blk32;
    device const half2* sb_row = W_sb + (ulong)row * n_grp64;

    float acc = 0.0f;
    for (uint ib = simd_lane; ib < n_blk32; ib += 32) {
        uint4 packed = w_row[ib];
        half2 sb = sb_row[ib >> 1];
        float s = float(sb.x);
        float b = float(sb.y);

        uint k0 = ib << 5;
        device const half4* xl = (device const half4*)(X + k0);
        device const half4* xh = (device const half4*)(X + k0 + 16);

        float dot_q = 0.0f;
        float sum_x = 0.0f;
        uint32_t words[4] = { packed.x, packed.y, packed.z, packed.w };
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t u = words[w];
            float4 ql = float4(
                float(u & 0x0Fu),
                float((u >> 8) & 0x0Fu),
                float((u >> 16) & 0x0Fu),
                float((u >> 24) & 0x0Fu)
            );
            float4 qh = float4(
                float((u >> 4) & 0x0Fu),
                float((u >> 12) & 0x0Fu),
                float((u >> 20) & 0x0Fu),
                float((u >> 28) & 0x0Fu)
            );
            float4 fl = float4(xl[w]);
            float4 fh = float4(xh[w]);
            dot_q += dot(ql, fl) + dot(qh, fh);
            sum_x += (fl.x + fl.y + fl.z + fl.w) + (fh.x + fh.y + fh.z + fh.w);
        }
        acc += s * dot_q + b * sum_x;
    }

    acc = simd_sum(acc);
    if (simd_lane == 0) {
        Y[row] = p.add_residual ? (acc + Res[row]) : acc;
    }
}

// ============================================================================
// 3B. Q4_G64_SPLIT Register-Direct simdgroup_matrix Thin-GEMM (M = 2..16)
// ============================================================================
kernel void q4_g64_split_reg_mma_tiled(
    device const uint16_t* W_q   [[buffer(0)]],
    device const half2*    W_sb  [[buffer(1)]],
    device const half*     X     [[buffer(2)]],
    device float*          Y     [[buffer(3)]],
    device const float*    Res   [[buffer(4)]],
    constant LinearParams& p     [[buffer(5)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint2 tgpig    [[threadgroup_position_in_grid]]
) {
    constexpr short NSG = 8;
#ifndef QGB_HALF_INPUT
#define QGB_HALF_INPUT 0
#endif
#ifndef QGB_THIN_TILES
#define QGB_THIN_TILES 4
#endif
    constexpr short NT  = QGB_THIN_TILES;
    const short fm = lane_fm(simd_lane);
    const short fn = lane_fn(simd_lane);

    const uint row0 = tgpig.x * (8 * NT);
    const uint m0   = tgpig.y * 8;
    if (row0 >= p.N || m0 >= p.M) return;

    const uint n_blk32 = p.K >> 5;
    const uint n_grp64 = p.K >> 6;

    device const uint16_t* w_ptr[NT];
    device const half2*   sb_ptr[NT];
    #pragma unroll
    for (short t = 0; t < NT; ++t) {
        uint r = min(row0 + 8 * t + (uint)fm, p.N - 1);
        w_ptr[t]  = W_q  + (ulong)r * (n_blk32 * 8) + fn;
        sb_ptr[t] = W_sb + (ulong)r * n_grp64;
    }

    // Duplicate the last valid input for tail columns. Only valid columns reach Y.
    const uint m_c0 = m0 + (uint)fn;
    const uint m_c1 = m0 + (uint)fn + 1;
    device const half* x_ptr0 = X + (ulong)min(m_c0, p.M - 1) * p.K + 2 * fm;
    device const half* x_ptr1 = X + (ulong)min(m_c1, p.M - 1) * p.K + 2 * fm;

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    constexpr ushort k1024 = 0x6400u;

    for (uint ib = simd_id; ib < n_blk32; ib += NSG) {
        uint g = ib >> 1;

        float2 b0_c0 = float2(*(device const half2*)(x_ptr0 + ib * 32));
        float2 b0_c1 = float2(*(device const half2*)(x_ptr1 + ib * 32));
        float2 b1_c0 = float2(*(device const half2*)(x_ptr0 + ib * 32 + 16));
        float2 b1_c1 = float2(*(device const half2*)(x_ptr1 + ib * 32 + 16));

        // Keep the low bits of half inputs. Scale only the float path.
        constexpr float high_scale = QGB_HALF_INPUT ? 1.0f : 1.0f / 16.0f;
        float2 b1s_c0 = b1_c0 * high_scale;
        float2 b1s_c1 = b1_c1 * high_scale;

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

        #pragma unroll
        for (short s = 0; s < 4; ++s) {
#if QGB_HALF_INPUT
            simdgroup_half8x8 mb;
#else
            simdgroup_float8x8 mb;
#endif
            const bool is_b1 = (s & 1) != 0;
            const bool is_y  = (s >= 2);
            const float2 v0 = is_b1 ? b1s_c0 : b0_c0;
            const float2 v1 = is_b1 ? b1s_c1 : b0_c1;
            mb.thread_elements()[0] = is_y ? v0.y : v0.x;
            mb.thread_elements()[1] = is_y ? v1.y : v1.x;

            #pragma unroll
            for (short t = 0; t < NT; ++t) {
#if QGB_HALF_INPUT
                const ushort2 qq = (q[t] >> (4 * s)) & 0x000Fu;
                const half2 s2 = half2(sb[t].x);
                const half2 b2 = half2(sb[t].y);
                const half2 qh = as_type<half2>(qq | k1024) - half2(1024.0h);
#else
                const ushort2 qq = (s < 2) ? q[t] : (q[t] >> 8);
                const half2 s2 = half2(sb[t].x);
                const half2 b2 = is_b1 ? half2(sb[t].y * 16.0h) : half2(sb[t].y);
                const ushort mask = is_b1 ? 0x00F0u : 0x000Fu;
                const half2 qh = as_type<half2>((qq & mask) | k1024) - half2(1024.0h);
#endif
                const half2 h  = fma(qh, s2, b2);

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
        for (short sg = 0; sg < NSG; ++sg) sum += red[sg][t][slot];
        uint l = slot >> 1;
        uint e = slot & 1;
        uint r = row0 + 8 * t + lane_fm(l);
        uint m = m0 + lane_fn(l) + e;
        if (r < p.N && m < p.M) {
            ulong out_idx = (ulong)m * p.N + r;
            Y[out_idx] = p.add_residual ? (sum + Res[out_idx]) : sum;
        }
    }
}

// ============================================================================
// 3C. Tiled Prefill Q4_G64_SPLIT GEMM (BM=64, BN=64, BK=64, 4 SGs, uchar4 unpack,
//     16 KiB SRAM, direct register store -> zero sh_O!) for M > 16
// ============================================================================
kernel void q4_g64_split_gemm_prefill(
    device const uint8_t*  W_q   [[buffer(0)]],
    device const half2*    W_sb  [[buffer(1)]],
    device const half*     X     [[buffer(2)]],
    device float*          Y     [[buffer(3)]],
    device const float*    Res   [[buffer(4)]],
    constant LinearParams& p     [[buffer(5)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint lane = tpitg.x;
    uint sg   = tpitg.y;
    uint lid  = sg * 32 + lane; // 0..127

    uint n0 = tgpig.x * 64;
    uint m0 = tgpig.y * 64;
    if (n0 >= p.N || m0 >= p.M) return;

    uint n_grp64 = p.K >> 6;
    uint sg_m = sg >> 1; // 0..1 -> 32 rows
    uint sg_n = sg & 1;  // 0..1 -> 32 cols

    threadgroup half sh_X[64][64]; // 8 KiB
    threadgroup half sh_W[64][64]; // 8 KiB -> 16 KiB total, ZERO sh_O!

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xm_loc = lid >> 1;       // 0..63
    uint xk_loc = (lid & 1) << 5; // 0 or 32 (32 halfs/thread)
    uint wn_loc = lid >> 1;       // 0..63
    uint w_blk  = lid & 1;        // 0 or 1 (32-weight sub-block within 64-weight group)
    // Only valid output rows reach Y. Duplicate the boundary for partial tiles.
    uint grow = min(n0 + wn_loc, p.N - 1);
    uint gm = min(m0 + xm_loc, p.M - 1);

    for (uint g = 0; g < n_grp64; ++g) {
        uint kb = g << 6;

        threadgroup half4* dx = (threadgroup half4*)(&sh_X[xm_loc][xk_loc]);
        device const half4* xp = (device const half4*)(X + (ulong)gm * p.K + kb + xk_loc);
        #pragma unroll
        for (int c = 0; c < 8; ++c) dx[c] = xp[c];

        uint w_koff = w_blk * 32;
        device const uchar4* wp = (device const uchar4*)(W_q + ((ulong)grow * n_grp64 + g) * 32 + w_blk * 16);
        uchar4 c0 = wp[0], c1 = wp[1], c2 = wp[2], c3 = wp[3];
        half2 sb = W_sb[(ulong)grow * n_grp64 + g];
        half4 s4 = half4(sb.x);
        half4 b4 = half4(sb.y);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 0])  = fma(half4(c0 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 4])  = fma(half4(c1 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 8])  = fma(half4(c2 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 12]) = fma(half4(c3 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 16]) = fma(half4(c0 >> 4),    s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 20]) = fma(half4(c1 >> 4),    s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 24]) = fma(half4(c2 >> 4),    s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 28]) = fma(half4(c3 >> 4),    s4, b4);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_matrix<half, 8, 8> mX[4], mW[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(mX[i], &sh_X[sg_m * 32 + i * 8][kk], 64);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(mW[j], &sh_W[sg_n * 32 + j * 8][kk], 64, ulong2(0, 0), true);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mX[i], mW[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Direct register epilogue (ZERO sh_O SRAM, ZERO epilogue barrier!)
    uint fm = (uint)lane_fm(lane);
    uint fn = (uint)lane_fn(lane);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint gm_out = m0 + sg_m * 32 + i * 8 + fm;
        if (gm_out >= p.M) continue;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint gn_out = n0 + sg_n * 32 + j * 8 + fn;
            if (gn_out + 1 < p.N) {
                ulong idx = (ulong)gm_out * p.N + gn_out;
                float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                if (p.add_residual) v += *(device const float2*)(Res + idx);
                *(device float2*)(Y + idx) = v;
            } else if (gn_out < p.N) {
                ulong idx = (ulong)gm_out * p.N + gn_out;
                float v = acc[i][j].thread_elements()[0];
                Y[idx] = p.add_residual ? (v + Res[idx]) : v;
            }
        }
    }
}

// ============================================================================
// 3D. Short-prompt variant: BM=32, BN=64, BK=64, 4 SGs (2x2), acc[2][4],
//     12 KiB SRAM — preserves 2 TGs/core residency (vs 16 KiB baseline).
//     For M=17..32: eliminates padding waste (M=29: 9% vs 55% with BM=64).
//     Bit-exact: same per-output-element MMA accumulation order as BM=64.
// ============================================================================
kernel void q4_g64_split_gemm_prefill_bm32(
    device const uint8_t*  W_q   [[buffer(0)]],
    device const half2*    W_sb  [[buffer(1)]],
    device const half*     X     [[buffer(2)]],
    device float*          Y     [[buffer(3)]],
    device const float*    Res   [[buffer(4)]],
    constant LinearParams& p     [[buffer(5)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint lane = tpitg.x;
    uint sg   = tpitg.y;
    uint lid  = sg * 32 + lane; // 0..127

    uint n0 = tgpig.x * 64;
    uint m0 = tgpig.y * 32;
    if (n0 >= p.N || m0 >= p.M) return;

    uint n_grp64 = p.K >> 6;
    uint sg_m = sg >> 1; // 0..1 -> 16 rows each, 32 total
    uint sg_n = sg & 1;  // 0..1 -> 32 cols each, 64 total

    threadgroup half sh_X[32][64]; // 4 KiB
    threadgroup half sh_W[64][64]; // 8 KiB -> 12 KiB total, ZERO sh_O!

    // Each SG owns a 16x32 sub-tile: acc[2][4] = 8 matrices (half of BM=64's 16)
    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xm_loc = lid >> 2;       // 0..31
    uint xk_loc = (lid & 3) << 4; // 0,16,32,48 (16 halfs/thread)
    uint wn_loc = lid >> 1;       // 0..63
    uint w_blk  = lid & 1;        // 0 or 1 (32-weight sub-block within 64-weight group)
    uint grow = min(n0 + wn_loc, p.N - 1);
    uint gm = min(m0 + xm_loc, p.M - 1);

    for (uint g = 0; g < n_grp64; ++g) {
        uint kb = g << 6;

        threadgroup half4* dx = (threadgroup half4*)(&sh_X[xm_loc][xk_loc]);
        device const half4* xp = (device const half4*)(X + (ulong)gm * p.K + kb + xk_loc);
        #pragma unroll
        for (int c = 0; c < 4; ++c) dx[c] = xp[c];

        uint w_koff = w_blk * 32;
        device const uchar4* wp = (device const uchar4*)(W_q + ((ulong)grow * n_grp64 + g) * 32 + w_blk * 16);
        uchar4 c0 = wp[0], c1 = wp[1], c2 = wp[2], c3 = wp[3];
        half2 sb = W_sb[(ulong)grow * n_grp64 + g];
        half4 s4 = half4(sb.x);
        half4 b4 = half4(sb.y);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 0])  = fma(half4(c0 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 4])  = fma(half4(c1 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 8])  = fma(half4(c2 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 12]) = fma(half4(c3 & 0x0Fu), s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 16]) = fma(half4(c0 >> 4),    s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 20]) = fma(half4(c1 >> 4),    s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 24]) = fma(half4(c2 >> 4),    s4, b4);
        *(threadgroup half4*)(&sh_W[wn_loc][w_koff + 28]) = fma(half4(c3 >> 4),    s4, b4);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_matrix<half, 8, 8> mX[2], mW[4];
            #pragma unroll
            for (uint i = 0; i < 2; ++i)
                simdgroup_load(mX[i], &sh_X[sg_m * 16 + i * 8][kk], 64);
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(mW[j], &sh_W[sg_n * 32 + j * 8][kk], 64, ulong2(0, 0), true);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mX[i], mW[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Direct register epilogue
    uint fm = (uint)lane_fm(lane);
    uint fn = (uint)lane_fn(lane);
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        uint gm_out = m0 + sg_m * 16 + i * 8 + fm;
        if (gm_out >= p.M) continue;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint gn_out = n0 + sg_n * 32 + j * 8 + fn;
            if (gn_out + 1 < p.N) {
                ulong idx = (ulong)gm_out * p.N + gn_out;
                float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                if (p.add_residual) v += *(device const float2*)(Res + idx);
                *(device float2*)(Y + idx) = v;
            } else if (gn_out < p.N) {
                ulong idx = (ulong)gm_out * p.N + gn_out;
                float v = acc[i][j].thread_elements()[0];
                Y[idx] = p.add_residual ? (v + Res[idx]) : v;
            }
        }
    }
}

// ============================================================================
// 4. Gated DeltaNet Conv1d Replay, Q/K L2 Norm, Gates, Recurrence & Gated Norm
// ============================================================================
kernel void deltanet_conv1d_replay(
    device const float*        qkvzba    [[buffer(0)]],
    device const float*        conv_w    [[buffer(1)]],
    device float*              conv_hist [[buffer(2)]],
    device float*              Q_out     [[buffer(3)]],
    device float*              K_out     [[buffer(4)]],
    device float*              V_out     [[buffer(5)]],
    constant ConvReplayParams& p         [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    float s0 = conv_hist[(ulong)(p.n_rep + 0) * p.conv_dim + c];
    float s1 = conv_hist[(ulong)(p.n_rep + 1) * p.conv_dim + c];
    float s2 = conv_hist[(ulong)(p.n_rep + 2) * p.conv_dim + c];

    if (p.keep) {
        conv_hist[0 * p.conv_dim + c] = s0;
        conv_hist[1 * p.conv_dim + c] = s1;
        conv_hist[2 * p.conv_dim + c] = s2;
    }

    for (uint t = 0; t < p.T; ++t) {
        float x = qkvzba[(ulong)t * p.qkvzba_stride + c];
        if (p.keep) conv_hist[(ulong)(3 + t) * p.conv_dim + c] = x;
        float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        if (c < 2048)       Q_out[(ulong)t * 2048 + c] = y;
        else if (c < 4096)  K_out[(ulong)t * 2048 + (c - 2048)] = y;
        else                V_out[(ulong)t * 4096 + (c - 4096)] = y;
        s0 = s1; s1 = s2; s2 = x;
    }

    if (!p.keep) {
        conv_hist[0 * p.conv_dim + c] = s0;
        conv_hist[1 * p.conv_dim + c] = s1;
        conv_hist[2 * p.conv_dim + c] = s2;
    }
}

kernel void deltanet_qk_l2norm(
    device float*           Q [[buffer(0)]],
    device float*           K [[buffer(1)]],
    constant GdnGateParams& p [[buffer(2)]],
    uint lane   [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    uint hk = tgpig.x;
    uint t  = tgpig.y;
    if (hk >= p.H_k || t >= p.T) return;

    ulong off = ((ulong)t * p.H_k + hk) * 128 + lane * 4;
    float4 qv = *(device float4*)(Q + off);
    float4 kv = *(device float4*)(K + off);

    float q_sq = simd_sum(dot(qv, qv));
    float k_sq = simd_sum(dot(kv, kv));

    *(device float4*)(Q + off) = qv * (rsqrt(q_sq + 1e-6f) * 0.08838834764831845f);
    *(device float4*)(K + off) = kv * rsqrt(k_sq + 1e-6f);
}

kernel void deltanet_gates_f32(
    device const float*     qkvzba  [[buffer(0)]],
    device const float*     A_log   [[buffer(1)]],
    device const float*     dt_bias [[buffer(2)]],
    device float*           G_out   [[buffer(3)]],
    device float*           B_out   [[buffer(4)]],
    constant GdnGateParams& p       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint hv = gid.x;
    uint t  = gid.y;
    if (hv >= p.H_v || t >= p.T) return;

    ulong row_off = (ulong)t * p.qkvzba_stride;
    float a = qkvzba[row_off + 12288 + hv];
    float b = qkvzba[row_off + 12320 + hv];

    float x = a + dt_bias[hv];
    float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
    G_out[(ulong)t * p.H_v + hv] = -exp(A_log[hv]) * sp;
    B_out[(ulong)t * p.H_v + hv] = 1.0f / (1.0f + exp(-b));
}

kernel void gdn_step_replay_f32_pair(
    device const float*       Q      [[buffer(0)]],
    device const float*       K      [[buffer(1)]],
    device const float*       V      [[buffer(2)]],
    device const float*       G      [[buffer(3)]],
    device const float*       B      [[buffer(4)]],
    device float*             S      [[buffer(5)]],
    device float*             O      [[buffer(6)]],
    device const float*       pend_K [[buffer(7)]],
    device const float*       pend_V [[buffer(8)]],
    device const float*       pend_G [[buffer(9)]],
    device const float*       pend_B [[buffer(10)]],
    constant GdnReplayParams& p      [[buffer(11)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint lane = tpitg.x;
    uint sg   = tpitg.y;
    uint hv   = tgpig.y;
    uint hk   = hv >> 1;
    uint iv   = (tgpig.x * 4 + sg) * 2;

    device float* s_row = S + ((ulong)hv * 128 + iv) * 128;
    float4 ls = *(device const float4*)(s_row + lane * 4);

    float4 ls2 = *(device const float4*)(s_row + 128 + lane * 4);

    for (uint t = 0; t < p.n_rep; ++t) {
        uint k_off  = (t * p.H_k + hk) * 128 + lane * 4;
        float4 kv   = *(device const float4*)(pend_K + k_off);
        float decay = exp(pend_G[t * p.H_v + hv]);
        float beta  = pend_B[t * p.H_v + hv];
        float v_val = pend_V[(t * p.H_v + hv) * 128 + iv];
        float v2 = pend_V[(t * p.H_v + hv) * 128 + iv + 1];

        ls *= decay;
        ls2 *= decay;
        float sk = simd_sum(dot(ls, kv));
        float sk2 = simd_sum(dot(ls2, kv));
        ls += ((v_val - sk) * beta) * kv;
        ls2 += ((v2 - sk2) * beta) * kv;
    }

    if (p.keep) {
        *(device float4*)(s_row + lane * 4) = ls;
        *(device float4*)(s_row + 128 + lane * 4) = ls2;
    }

    for (uint t = 0; t < p.T; ++t) {
        uint qk_off = (t * p.H_k + hk) * 128 + lane * 4;
        float4 qv   = *(device const float4*)(Q + qk_off);
        float4 kv   = *(device const float4*)(K + qk_off);
        float decay = exp(G[t * p.H_v + hv]);
        float beta  = B[t * p.H_v + hv];
        float v_val = V[(t * p.H_v + hv) * 128 + iv];
        float v2 = V[(t * p.H_v + hv) * 128 + iv + 1];

        ls *= decay;
        ls2 *= decay;
        float sk = simd_sum(dot(ls, kv));
        float sk2 = simd_sum(dot(ls2, kv));
        ls += ((v_val - sk) * beta) * kv;
        ls2 += ((v2 - sk2) * beta) * kv;
        float out_v = simd_sum(dot(ls, qv));
        float out2 = simd_sum(dot(ls2, qv));
        if (lane == 0) O[(t * p.H_v + hv) * 128 + iv + 1] = out2;
        if (lane == 0) O[(t * p.H_v + hv) * 128 + iv] = out_v;
    }

    if (!p.keep) {
        *(device float4*)(s_row + lane * 4) = ls;
        *(device float4*)(s_row + 128 + lane * 4) = ls2;
    }
}

kernel void deltanet_gated_norm_f16(
    device const float*       O       [[buffer(0)]],
    device const float*       qkvzba  [[buffer(1)]],
    device const float*       norm_w  [[buffer(2)]],
    device half*              out_h16 [[buffer(3)]],
    constant GatedNormParams& p       [[buffer(4)]],
    uint lane   [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    uint hv = tgpig.x;
    uint t  = tgpig.y;
    if (hv >= p.H_v || t >= p.T) return;

    ulong o_off = ((ulong)t * p.H_v + hv) * 128 + lane * 4;
    ulong z_off = (ulong)t * p.qkvzba_stride + 8192 + hv * 128 + lane * 4;

    float4 ov = *(device const float4*)(O + o_off);
    float4 zv = *(device const float4*)(qkvzba + z_off);
    float4 wv = *(device const float4*)(norm_w + lane * 4);

    float inv_rms = rsqrt(simd_sum(dot(ov, ov)) / 128.0f + p.eps);
    float4 normed = ov * inv_rms * wv;
    float4 gated  = float4(
        normed.x * silu_f32(zv.x),
        normed.y * silu_f32(zv.y),
        normed.z * silu_f32(zv.z),
        normed.w * silu_f32(zv.w)
    );
    *(device half4*)(out_h16 + o_off) = half4(gated);
}

// ============================================================================
// 5. Full Gated Attention Prep + Per-Token Q4_g64 KV Quantization
//    RoPE uses precise::sincos & precise::exp/log (accurate up to 128K+!).
//    Q4_g64 KV layout per (hkv, pos):
//      K_q / V_q:   [H_kv, max_seq, 128] uint8 (4 groups of 32B: byte j = (q[j], q[j+32]))
//      K_sb / V_sb: [H_kv, max_seq, 4]   half2 (scale, bias per 64-elem group)
//    Zero shuffles needed during quantize (lane l owns j and j+32 directly)!
//    Total KV memory across 9 layers = 10.125 KiB/tok (648 MiB @ 64K, 1.27 GiB @ 128K)!
// ============================================================================
inline float rope_inv_freq(uint lane, uint d_rot, float theta) {
    return precise::exp((-2.0f * float(lane) / float(d_rot)) * precise::log(theta));
}

kernel void attn_prep_q_rope(
    device const float*      qkv      [[buffer(0)]],
    device const float*      q_norm_w [[buffer(1)]],
    device float*            Q_out    [[buffer(2)]],
    device half*             G_out    [[buffer(3)]],
    constant AttnPrepParams& p        [[buffer(4)]],
    uint lane   [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    uint hq = tgpig.x;
    uint t  = tgpig.y;
    if (hq >= p.H_q || t >= p.T) return;

    ulong base = (ulong)t * 10240 + hq * 512;
    float qv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        float v = qkv[base + d];
        qv[i] = v;
        sq += v * v;
        G_out[((ulong)t * p.H_q + hq) * 256 + d] = half(qkv[base + 256 + d]);
    }

    float inv_rms = rsqrt(simd_sum(sq) / 256.0f + p.eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qv[i] * inv_rms * q_norm_w[i * 32 + lane];

    float angle = float(p.past_len + t) * rope_inv_freq(lane, p.D_rot, p.rope_theta);
    float cs;
    float sn = precise::sincos(angle, cs);
    float q0 = qv[0], q1 = qv[1];
    qv[0] = q0 * cs - q1 * sn;
    qv[1] = q1 * cs + q0 * sn;

    ulong out_base = ((ulong)t * p.H_q + hq) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) Q_out[out_base + i * 32 + lane] = qv[i];
}

kernel void attn_prep_kv_rope_q4_strided(
    device const float*      qkv      [[buffer(0)]],
    device const float*      k_norm_w [[buffer(1)]],
    device uint8_t*          K_q      [[buffer(2)]], // [H_kv, max_seq, 128]
    device half2*            K_sb     [[buffer(3)]], // [H_kv, max_seq, 4]
    device uint8_t*          V_q      [[buffer(4)]], // [H_kv, max_seq, 128]
    device half2*            V_sb     [[buffer(5)]], // [H_kv, max_seq, 4]
    constant AttnPrepParams& p        [[buffer(6)]],
    uint lane   [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    uint hkv = tgpig.x;
    uint t   = tgpig.y;
    uint seq_pos = p.past_len + t;
    if (hkv >= p.H_kv || t >= p.T || seq_pos >= p.max_seq) return;

    ulong end = (ulong)(t + 1) * p.projection_stride;
    ulong k_in = end - 2048 + hkv * 256;
    ulong v_in = k_in + 1024;

    float kv[8], vv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        float k = qkv[k_in + d];
        kv[i] = k;
        sq += k * k;
        vv[i] = qkv[v_in + d];
    }

    float inv_rms = rsqrt(simd_sum(sq) / 256.0f + p.eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) kv[i] = kv[i] * inv_rms * k_norm_w[i * 32 + lane];

    float angle = float(seq_pos) * rope_inv_freq(lane, p.D_rot, p.rope_theta);
    float cs;
    float sn = precise::sincos(angle, cs);
    float k0 = kv[0], k1 = kv[1];
    kv[0] = k0 * cs - k1 * sn;
    kv[1] = k1 * cs + k0 * sn;

    ulong q_base  = ((ulong)hkv * p.max_seq + seq_pos) * 128;
    ulong sb_base = ((ulong)hkv * p.max_seq + seq_pos) * 4;

    // Quantize 4 groups of 64 elements per head (g=0..3):
    // Group g holds kv[2g] (dims 64g+0..31) and kv[2g+1] (dims 64g+32..63) in the SAME lane!
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        // K group g
        float klo = kv[2 * g], khi = kv[2 * g + 1];
        float kmin = simd_min(min(klo, khi));
        float kmax = simd_max(max(klo, khi));
        half ks_h = half((kmax - kmin) / 15.0f);
        half kb_h = half(kmin);
        float ks = float(ks_h);
        float kb = float(kb_h);
        float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        uint qkl = uint(clamp(rint((klo - kb) * kinv), 0.0f, 15.0f));
        uint qkh = uint(clamp(rint((khi - kb) * kinv), 0.0f, 15.0f));
        K_q[q_base + g * 32 + lane] = uint8_t(qkl | (qkh << 4));
        if (lane == 0) K_sb[sb_base + g] = half2(ks_h, kb_h);

        // V group g
        float vlo = vv[2 * g], vhi = vv[2 * g + 1];
        float vmin = simd_min(min(vlo, vhi));
        float vmax = simd_max(max(vlo, vhi));
        half vs_h = half((vmax - vmin) / 15.0f);
        half vb_h = half(vmin);
        float vs = float(vs_h);
        float vb = float(vb_h);
        float vinv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        uint qvl = uint(clamp(rint((vlo - vb) * vinv), 0.0f, 15.0f));
        uint qvh = uint(clamp(rint((vhi - vb) * vinv), 0.0f, 15.0f));
        V_q[q_base + g * 32 + lane] = uint8_t(qvl | (qvh << 4));
        if (lane == 0) V_sb[sb_base + g] = half2(vs_h, vb_h);
    }
}

// ============================================================================
// 6A. T-Shared Split-KV Q4_g64 FlashDecoding (for T = 1..8 decode/verify!)
//     FIXES Opus 5.5 P2 #11: Grid = (H_kv=4, n_splits, 1) — reads Q4 KV ONCE
//     per token in [s_beg..s_end) and shares it across ALL 4 GQA heads AND ALL
//     T verify tokens simultaneously (up to 32 queries per KV load!!)!
//     Total SRAM = 1 KiB (sh_K[256] + sh_V[256]) + 10 KiB (sh_Q[5][4][256] or BT=4 -> 8 KiB) = 9 KiB!
// ============================================================================
kernel void attn_gqa_splitkv_q4_stage1(
    device const float*     Q      [[buffer(0)]], // [T, 16, 256]
    device const uint8_t*   K_q    [[buffer(1)]], // [4, max_seq, 128]
    device const half2*     K_sb   [[buffer(2)]], // [4, max_seq, 4]
    device const uint8_t*   V_q    [[buffer(3)]], // [4, max_seq, 128]
    device const half2*     V_sb   [[buffer(4)]], // [4, max_seq, 4]
    device float*           part_m [[buffer(5)]], // [T, 16, n_splits]
    device float*           part_l [[buffer(6)]], // [T, 16, n_splits]
    device float*           part_o [[buffer(7)]], // [T, 16, n_splits, 256]
    constant SplitKvParams& p      [[buffer(8)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (H_kv=4, n_splits, ceil(T/4)), TG: (32, 4, 1) = 128 threads (1 SG per Q head!)
    // T=1..4 -> 1 pass (4x KV sharing); T=5..8 -> 2 passes (4x KV sharing), <= 9 KiB SRAM!
    uint lane  = tpitg.x;
    uint q_sub = tpitg.y;           // 0..3
    uint lid   = q_sub * 32 + lane; // 0..127
    uint hkv   = tgpig.x;
    uint split = tgpig.y;
    uint t0    = tgpig.z * 4;
    uint bt    = min(4u, p.T - t0); // 1..4 verify tokens in this TG!
    uint hq    = hkv * 4 + q_sub;

    uint max_end = p.past_len + t0 + bt;
    uint chunk   = (max_end + p.n_splits - 1) / p.n_splits;
    uint s_beg   = split * chunk;
    uint s_end   = min(s_beg + chunk, max_end);

    if (s_beg >= s_end) {
        if (lane == 0) {
            for (uint ti = 0; ti < bt; ++ti) {
                ulong ml_idx = ((ulong)(t0 + ti) * p.H_q + hq) * p.n_splits + split;
                part_m[ml_idx] = -INFINITY;
                part_l[ml_idx] = 0.0f;
            }
        }
        return;
    }

    threadgroup half sh_K[256];
    threadgroup half sh_V[256];
    threadgroup half sh_Q[4][4][256]; // 8 KiB

    device const uint8_t* kq_head = K_q  + (ulong)hkv * p.max_seq * 128;
    device const half2*   ks_head = K_sb + (ulong)hkv * p.max_seq * 4;
    device const uint8_t* vq_head = V_q  + (ulong)hkv * p.max_seq * 128;
    device const half2*   vs_head = V_sb + (ulong)hkv * p.max_seq * 4;

    uint dg = q_sub; // 0..3

    // Fast path for bt == 1 (M=1 decode or tail row of T=5): zero sh_Q reads, minimal registers!
    if (bt == 1) {
        float qv[8];
        float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float m0 = -INFINITY;
        float l0 = 0.0f;
        ulong q_off = ((ulong)t0 * p.H_q + hq) * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = Q[q_off + i * 32 + lane] * p.scale;

        for (uint s = s_beg; s < s_end; ++s) {
            uint8_t pk = kq_head[(ulong)s * 128 + lid];
            half2 ksb  = ks_head[(ulong)s * 4 + dg];
            sh_K[dg * 64 + lane]      = fma(half(pk & 0x0Fu), ksb.x, ksb.y);
            sh_K[dg * 64 + 32 + lane] = fma(half(pk >> 4),    ksb.x, ksb.y);

            uint8_t pv = vq_head[(ulong)s * 128 + lid];
            half2 vsb  = vs_head[(ulong)s * 4 + dg];
            sh_V[dg * 64 + lane]      = fma(half(pv & 0x0Fu), vsb.x, vsb.y);
            sh_V[dg * 64 + 32 + lane] = fma(half(pv >> 4),    vsb.x, vsb.y);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            float dot_qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot_qk += qv[i] * float(sh_K[i * 32 + lane]);
            float score = simd_sum(dot_qk);

            float m_new = max(m0, score);
            float alpha = (m0 > -1e30f) ? exp(m0 - m_new) : 0.0f;
            float w     = exp(score - m_new);
            l0 = l0 * alpha + w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc0[i] = acc0[i] * alpha + w * float(sh_V[i * 32 + lane]);
            m0 = m_new;

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        ulong ml_idx = ((ulong)t0 * p.H_q + hq) * p.n_splits + split;
        if (lane == 0) {
            part_m[ml_idx] = m0;
            part_l[ml_idx] = l0;
        }
        ulong o_base = ml_idx * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) part_o[o_base + i * 32 + lane] = acc0[i];
        return;
    }

    // Multi-token T-shared verify path (bt = 2..4): fully unrolled constant indexing (ZERO stack spill!)
    float acc[4][8];
    float m_max[4];
    float l_sum[4];
    #pragma unroll
    for (uint ti = 0; ti < 4; ++ti) {
        m_max[ti] = -INFINITY;
        l_sum[ti] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ti][i] = 0.0f;
        if (ti < bt) {
            ulong q_off = ((ulong)(t0 + ti) * p.H_q + hq) * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh_Q[ti][q_sub][i * 32 + lane] = half(Q[q_off + i * 32 + lane] * p.scale);
            }
        }
    }

    for (uint s = s_beg; s < s_end; ++s) {
        uint8_t pk = kq_head[(ulong)s * 128 + lid];
        half2 ksb  = ks_head[(ulong)s * 4 + dg];
        sh_K[dg * 64 + lane]      = fma(half(pk & 0x0Fu), ksb.x, ksb.y);
        sh_K[dg * 64 + 32 + lane] = fma(half(pk >> 4),    ksb.x, ksb.y);

        uint8_t pv = vq_head[(ulong)s * 128 + lid];
        half2 vsb  = vs_head[(ulong)s * 4 + dg];
        sh_V[dg * 64 + lane]      = fma(half(pv & 0x0Fu), vsb.x, vsb.y);
        sh_V[dg * 64 + 32 + lane] = fma(half(pv >> 4),    vsb.x, vsb.y);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv[8], vv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i] = float(sh_K[i * 32 + lane]);
            vv[i] = float(sh_V[i * 32 + lane]);
        }

        #pragma unroll
        for (uint ti = 0; ti < 4; ++ti) {
            if (ti < bt && s <= p.past_len + t0 + ti) {
                float dot_qk = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot_qk += float(sh_Q[ti][q_sub][i * 32 + lane]) * kv[i];
                }
                float score = simd_sum(dot_qk);

                float m_new = max(m_max[ti], score);
                float alpha = (m_max[ti] > -1e30f) ? exp(m_max[ti] - m_new) : 0.0f;
                float w     = exp(score - m_new);
                l_sum[ti]   = l_sum[ti] * alpha + w;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[ti][i] = acc[ti][i] * alpha + w * vv[i];
                }
                m_max[ti] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint ti = 0; ti < 4; ++ti) {
        if (ti < bt) {
            ulong ml_idx = ((ulong)(t0 + ti) * p.H_q + hq) * p.n_splits + split;
            if (lane == 0) {
                part_m[ml_idx] = m_max[ti];
                part_l[ml_idx] = l_sum[ti];
            }
            ulong o_base = ml_idx * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) part_o[o_base + i * 32 + lane] = acc[ti][i];
        }
    }
}

kernel void attn_gqa_splitkv_reduce(
    device const half*      Gate   [[buffer(0)]],
    device const float*     part_m [[buffer(1)]],
    device const float*     part_l [[buffer(2)]],
    device const float*     part_o [[buffer(3)]],
    device half*            O_out  [[buffer(4)]],
    constant SplitKvParams& p      [[buffer(5)]],
    uint lane   [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    uint hq = tgpig.x;
    uint t  = tgpig.y;
    if (hq >= p.H_q || t >= p.T) return;

    ulong ml_base = ((ulong)t * p.H_q + hq) * p.n_splits;
    float ms = (lane < p.n_splits) ? part_m[ml_base + lane] : -INFINITY;
    float ls = (lane < p.n_splits) ? part_l[ml_base + lane] : 0.0f;

    float m_global = simd_max(ms);
    float w_s = (lane < p.n_splits && ls > 0.0f) ? exp(ms - m_global) : 0.0f;
    float l_global = simd_sum(w_s * ls);
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint s = 0; s < p.n_splits; ++s) {
        float ws = simd_shuffle(w_s, s);
        if (ws > 0.0f) {
            ulong o_off = (ml_base + s) * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += ws * part_o[o_off + i * 32 + lane];
        }
    }

    ulong out_off = ((ulong)t * p.H_q + hq) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        float g = float(Gate[out_off + d]);
        O_out[out_off + d] = half((acc[i] * inv_l) / (1.0f + exp(-g)));
    }
}

// ============================================================================
// 6B. Tiled FlashAttention-2 Prefill Kernel for Q4_g64 KV (for ALL T >= 9!)
//     8 SGs (256 thr), acc_O[2][4] (16 float regs/thr -> ZERO register spill!),
//     vectorized 1-step uchar4 Q4 KV dequant, bank-conflict-free [264] stride,
//     direct register store -> 3.0x-4.1x faster on M4 and M1!
// ============================================================================
kernel void flash_attn_prefill_gqa_q4(
    device const float*     Q    [[buffer(0)]],
    device const half*      Gate [[buffer(1)]],
    device const uint8_t*   K_q  [[buffer(2)]], // [4, max_seq, 128]
    device const half2*     K_sb [[buffer(3)]], // [4, max_seq, 4]
    device const uint8_t*   V_q  [[buffer(4)]], // [4, max_seq, 128]
    device const half2*     V_sb [[buffer(5)]], // [4, max_seq, 4]
    device half*            O_out[[buffer(6)]], // [T, 4096]
    constant AttnGqaParams& p    [[buffer(7)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint lane = tpitg.x;
    uint sg   = tpitg.y;
    uint lid  = sg * 32 + lane; // 0..255

    uint q0  = tgpig.x * 16;
    uint hq  = tgpig.y;
    if (q0 >= p.T || hq >= p.H_q) return;
    uint hkv = hq >> 2;

    threadgroup half  sh_Q[16][264];
    threadgroup half  sh_KV[32][264];
    threadgroup float sh_S[16][32];
    threadgroup half  sh_P[16][32];
    threadgroup float sh_m[16];
    threadgroup float sh_l[16];
    threadgroup float sh_alpha[16];

    for (uint idx = lid; idx < 16 * 64; idx += 256) {
        uint ql = idx >> 6;
        uint d4 = (idx & 63) << 2;
        if (q0 + ql < p.T) {
            float4 qv = *(device const float4*)(Q + ((ulong)(q0 + ql) * p.H_q + hq) * 256 + d4);
            *(threadgroup half4*)(&sh_Q[ql][d4]) = half4(qv * p.scale);
        } else {
            *(threadgroup half4*)(&sh_Q[ql][d4]) = half4(0.0h);
        }
    }
    if (lid < 16) { sh_m[lid] = -INFINITY; sh_l[lid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc_O[2][4];
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi)
        #pragma unroll
        for (int dj = 0; dj < 4; ++dj)
            acc_O[qi][dj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint max_q_pos = p.past_len + min(q0 + 15, p.T - 1);
    uint kv_end = max_q_pos + 1;

    device const uint8_t* kq_head = K_q  + (ulong)hkv * p.max_seq * 128;
    device const half2*   ks_head = K_sb + (ulong)hkv * p.max_seq * 4;
    device const uint8_t* vq_head = V_q  + (ulong)hkv * p.max_seq * 128;
    device const half2*   vs_head = V_sb + (ulong)hkv * p.max_seq * 4;

    uint fm   = (uint)lane_fm(lane);
    uint fn   = (uint)lane_fn(lane);
    uint sg_q = sg >> 2; // 0..1 (8 Q rows)
    uint sg_k = sg & 3;  // 0..3 (8 K cols)

    // 256 threads load 32 KV rows x 128 B = 16 bytes (4 x uchar4) per thread in ONE shot!
    uint kl    = lid >> 3;       // 0..31
    uint dg    = (lid >> 1) & 3; // 0..3
    uint sub   = lid & 1;        // 0 or 1
    uint d_off = dg * 64 + sub * 16;

    for (uint kb = 0; kb < kv_end; kb += 32) {
        uint kpos = kb + kl;
        if (kpos < kv_end) {
            device const uchar4* kp = (device const uchar4*)(kq_head + (ulong)kpos * 128 + dg * 32 + sub * 16);
            half2 sb = ks_head[(ulong)kpos * 4 + dg];
            half4 s4 = half4(sb.x);
            half4 b4 = half4(sb.y);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uchar4 cc = kp[c];
                *(threadgroup half4*)(&sh_KV[kl][d_off + c * 4])      = fma(half4(cc & 0x0Fu), s4, b4);
                *(threadgroup half4*)(&sh_KV[kl][d_off + 32 + c * 4]) = fma(half4(cc >> 4),    s4, b4);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                *(threadgroup half4*)(&sh_KV[kl][d_off + c * 4])      = half4(0.0h);
                *(threadgroup half4*)(&sh_KV[kl][d_off + 32 + c * 4]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. MMA: S = Q @ K^T
        simdgroup_matrix<float, 8, 8> acc_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0; dd < 256; dd += 8) {
            simdgroup_matrix<half, 8, 8> mQ, mK;
            simdgroup_load(mQ, &sh_Q[sg_q * 8][dd], 264);
            simdgroup_load(mK, &sh_KV[sg_k * 8][dd], 264, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_s, mQ, mK, acc_s);
        }
        simdgroup_store(acc_s, &sh_S[sg_q * 8][sg_k * 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Causal online softmax (2 rows per SG)
        for (uint r = sg; r < 16; r += 8) {
            uint q_pos = p.past_len + q0 + r;
            uint k_pos = kb + lane;
            float s_val = (k_pos <= q_pos && k_pos < kv_end) ? sh_S[r][lane] : -INFINITY;

            float m_blk = simd_max(s_val);
            float m_old = sh_m[r];
            float m_new = max(m_old, m_blk);
            float alpha = (m_old > -1e30f) ? exp(m_old - m_new) : 0.0f;
            float p_val = (s_val > -1e30f) ? exp(s_val - m_new) : 0.0f;
            float l_blk = simd_sum(p_val);

            sh_P[r][lane] = half(p_val);
            if (lane == 0) {
                sh_alpha[r] = alpha;
                sh_m[r] = m_new;
                sh_l[r] = sh_l[r] * alpha + l_blk;
            }
        }

        // 4. Vectorized 1-step V dequantize into sh_KV[32][264]
        if (kpos < kv_end) {
            device const uchar4* vp = (device const uchar4*)(vq_head + (ulong)kpos * 128 + dg * 32 + sub * 16);
            half2 sb = vs_head[(ulong)kpos * 4 + dg];
            half4 s4 = half4(sb.x);
            half4 b4 = half4(sb.y);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uchar4 cc = vp[c];
                *(threadgroup half4*)(&sh_KV[kl][d_off + c * 4])      = fma(half4(cc & 0x0Fu), s4, b4);
                *(threadgroup half4*)(&sh_KV[kl][d_off + 32 + c * 4]) = fma(half4(cc >> 4),    s4, b4);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                *(threadgroup half4*)(&sh_KV[kl][d_off + c * 4])      = half4(0.0h);
                *(threadgroup half4*)(&sh_KV[kl][d_off + 32 + c * 4]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale acc_O & MMA P @ V (each SG owns 32 D dims -> acc_O[2][4])
        float a0 = sh_alpha[0 + fm];
        float a1 = sh_alpha[8 + fm];
        #pragma unroll
        for (int dj = 0; dj < 4; ++dj) {
            acc_O[0][dj].thread_elements()[0] *= a0;
            acc_O[0][dj].thread_elements()[1] *= a0;
            acc_O[1][dj].thread_elements()[0] *= a1;
            acc_O[1][dj].thread_elements()[1] *= a1;
        }

        uint d_base = sg * 32;
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> mP0, mP1;
            simdgroup_load(mP0, &sh_P[0][kk], 32);
            simdgroup_load(mP1, &sh_P[8][kk], 32);
            #pragma unroll
            for (int dj = 0; dj < 4; ++dj) {
                simdgroup_matrix<half, 8, 8> mV;
                simdgroup_load(mV, &sh_KV[kk][d_base + dj * 8], 264);
                simdgroup_multiply_accumulate(acc_O[0][dj], mP0, mV, acc_O[0][dj]);
                simdgroup_multiply_accumulate(acc_O[1][dj], mP1, mV, acc_O[1][dj]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Direct register epilogue with sigmoid gate (ZERO sh_O SRAM!)
    uint d_base = sg * 32;
    #pragma unroll
    for (uint qi = 0; qi < 2; ++qi) {
        uint ql = qi * 8 + fm;
        if (q0 + ql >= p.T) continue;
        float inv_l = (sh_l[ql] > 0.0f) ? (1.0f / sh_l[ql]) : 0.0f;
        ulong row_off = ((ulong)(q0 + ql) * p.H_q + hq) * 256;
        #pragma unroll
        for (uint dj = 0; dj < 4; ++dj) {
            uint d = d_base + dj * 8 + fn;
            float2 o = float2(acc_O[qi][dj].thread_elements()[0], acc_O[qi][dj].thread_elements()[1]) * inv_l;
            float2 g = float2(*(device const half2*)(Gate + row_off + d));
            *(device half2*)(O_out + row_off + d) = half2(o.x / (1.0f + exp(-g.x)), o.y / (1.0f + exp(-g.y)));
        }
    }
}

// ============================================================================
// 7. SwiGLU, MTP Pre-FC Concat, Zero-RAM Shortlist LM Head, Argmax & Top-K
// ============================================================================
kernel void swiglu_f32_to_f16(
    device const float*    gate_up [[buffer(0)]],
    device half*           out_h16 [[buffer(1)]],
    constant SwiGluParams& p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint t = gid.y;
    if (i >= p.inter || t >= p.T) return;

    ulong row = (ulong)t * (2 * p.inter);
    float g = gate_up[row + i];
    float u = gate_up[row + p.inter + i];
    out_h16[(ulong)t * p.inter + i] = half(silu_f32(g) * u);
}

kernel void mtp_pre_fc_concat_f16(
    device const uint8_t*     W_emb_q  [[buffer(0)]],
    device const half2*       W_emb_sb [[buffer(1)]],
    device const int32_t*     tok_ids  [[buffer(2)]],
    device const half*        h_trunk  [[buffer(3)]],
    device const float*       w_enorm  [[buffer(4)]],
    device const float*       w_hnorm  [[buffer(5)]],
    device half*              out_h16  [[buffer(6)]],
    constant MtpConcatParams& p        [[buffer(7)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpg   [[threads_per_threadgroup]]
) {
    uint t = tgpig;
    if (t >= p.T) return;

    uint tok = uint(tok_ids[t]);
    device const half* h_row = h_trunk + (ulong)t * p.D;
    device half* y_row = out_h16 + (ulong)t * (2 * p.D);

    float ev_r[16];
    half  hv_r[16];
    float e_sq = 0.0f, h_sq = 0.0f;
    uint idx = 0;
    for (uint d = tid; d < p.D; d += tpg, ++idx) {
        uint blk = d >> 5;
        uint sub = d & 31;
        uint byte_idx = (sub < 16) ? sub : (sub - 16);
        uint8_t packed = W_emb_q[((ulong)tok * p.n_blk32 + blk) * 16 + byte_idx];
        uint q = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
        half2 sb = W_emb_sb[(ulong)tok * p.n_grp64 + (d >> 6)];
        float ev = float(q) * float(sb.x) + float(sb.y);
        half hh = h_row[d];
        float hv = float(hh);
        if (idx < 16) { ev_r[idx] = ev; hv_r[idx] = hh; }
        e_sq += ev * ev;
        h_sq += hv * hv;
    }

    e_sq = simd_sum(e_sq);
    h_sq = simd_sum(h_sq);
    threadgroup float tg_e[32], tg_h[32];
    uint lane = tid & 31;
    uint sg = tid >> 5;
    if (lane == 0) { tg_e[sg] = e_sq; tg_h[sg] = h_sq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        uint n_sg = (tpg + 31) >> 5;
        float te = simd_sum((lane < n_sg) ? tg_e[lane] : 0.0f);
        float th = simd_sum((lane < n_sg) ? tg_h[lane] : 0.0f);
        if (lane == 0) {
            tg_e[0] = rsqrt(te / float(p.D) + p.eps);
            tg_h[0] = rsqrt(th / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_e = tg_e[0], inv_h = tg_h[0];

    idx = 0;
    for (uint d = tid; d < p.D; d += tpg, ++idx) {
        float ev, hv;
        if (idx < 16) {
            ev = ev_r[idx];
            hv = float(hv_r[idx]);
        } else {
            uint blk = d >> 5;
            uint sub = d & 31;
            uint byte_idx = (sub < 16) ? sub : (sub - 16);
            uint8_t packed = W_emb_q[((ulong)tok * p.n_blk32 + blk) * 16 + byte_idx];
            uint q = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
            half2 sb = W_emb_sb[(ulong)tok * p.n_grp64 + (d >> 6)];
            ev = float(q) * float(sb.x) + float(sb.y);
            hv = float(h_row[d]);
        }
        y_row[d]       = half(ev * inv_e * w_enorm[d]);
        y_row[p.D + d] = half(hv * inv_h * w_hnorm[d]);
    }
}

kernel void q4_g64_split_shortlist_k1(
    device const uint4*       W_q   [[buffer(0)]],
    device const half2*       W_sb  [[buffer(1)]],
    device const half*        X     [[buffer(2)]],
    device float*             Y     [[buffer(3)]],
    constant ShortlistParams& p     [[buffer(4)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint tgpig     [[threadgroup_position_in_grid]]
) {
    uint out_row = tgpig * 4 + simd_id;
    uint total_rows = p.n_short + p.spec_count;
    if (out_row >= total_rows) return;

    uint w_row_idx = (out_row < p.n_short) ? out_row : (p.spec_start + (out_row - p.n_short));
    uint n_blk32 = p.K >> 5;
    uint n_grp64 = p.K >> 6;
    device const uint4* w_row  = W_q  + (ulong)w_row_idx * n_blk32;
    device const half2* sb_row = W_sb + (ulong)w_row_idx * n_grp64;

    float acc = 0.0f;
    for (uint ib = simd_lane; ib < n_blk32; ib += 32) {
        uint4 packed = w_row[ib];
        half2 sb = sb_row[ib >> 1];
        float s = float(sb.x);
        float b = float(sb.y);

        uint k0 = ib << 5;
        device const half4* xl = (device const half4*)(X + k0);
        device const half4* xh = (device const half4*)(X + k0 + 16);

        float dot_q = 0.0f, sum_x = 0.0f;
        uint32_t words[4] = { packed.x, packed.y, packed.z, packed.w };
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t u = words[w];
            float4 ql = float4(float(u & 0x0Fu), float((u >> 8) & 0x0Fu), float((u >> 16) & 0x0Fu), float((u >> 24) & 0x0Fu));
            float4 qh = float4(float((u >> 4) & 0x0Fu), float((u >> 12) & 0x0Fu), float((u >> 20) & 0x0Fu), float((u >> 28) & 0x0Fu));
            float4 fl = float4(xl[w]);
            float4 fh = float4(xh[w]);
            dot_q += dot(ql, fl) + dot(qh, fh);
            sum_x += (fl.x + fl.y + fl.z + fl.w) + (fh.x + fh.y + fh.z + fh.w);
        }
        acc += s * dot_q + b * sum_x;
    }

    acc = simd_sum(acc);
    if (simd_lane == 0) Y[out_row] = acc;
}

// Fast multi-row GPU top-1 (for greedy) AND top-4-per-TG (64 TGs -> 256 candidates/row for exact top-k/top-p sampling!)
kernel void argmax_f32_rows_stage1(
    device const float* logits   [[buffer(0)]],
    device float*       part_val [[buffer(1)]],
    device uint*        part_idx [[buffer(2)]],
    constant uint&      V        [[buffer(3)]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpg2  [[threads_per_threadgroup]]
) {
    uint tid = tpitg.x;
    uint tpg = tpg2.x;
    uint m   = tgpig.y;
    device const float* row = logits + (ulong)m * V;

    float best_v = -INFINITY;
    uint  best_i = 0;
    uint global_tid = tgpig.x * tpg + tid;
    uint stride = 256 * tpg;
    for (uint i = global_tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }

    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float ov = sh_v[tid + s];
            uint  oi = sh_i[tid + s];
            if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                sh_v[tid] = ov;
                sh_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        part_val[m * 256 + tgpig.x] = sh_v[0];
        part_idx[m * 256 + tgpig.x] = sh_i[0];
    }
}

struct TopKParams {
    uint  V;
    float inv_temp;
};

// Extracts top-8 (val, idx) per TG across 32 TGs -> 256 candidates per row,
// PLUS exact online softmax (m_tg, l_tg) per TG at inv_temp for exact full-vocab Z!
// Grid: (32, M, 1), TG: (256, 1, 1) -> reads back only ~2.25 KiB per row!
kernel void topk8_softmax_f32_rows(
    device const float*  logits   [[buffer(0)]], // [M, V]
    device float*        out_val  [[buffer(1)]], // [M, 256] (32 TGs * 8)
    device uint*         out_idx  [[buffer(2)]], // [M, 256]
    device float2*       out_ml   [[buffer(3)]], // [M, 32]  (m_tg, l_tg)
    constant TopKParams& p        [[buffer(4)]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpg2  [[threads_per_threadgroup]]
) {
    uint tid = tpitg.x;
    uint tpg = tpg2.x;
    uint m   = tgpig.y;
    device const float* row = logits + (ulong)m * p.V;

    float tv[8] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    uint  ti[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float m_loc = -INFINITY;
    float l_loc = 0.0f;

    uint global_tid = tgpig.x * tpg + tid;
    uint stride = 32 * tpg;
    for (uint i = global_tid; i < p.V; i += stride) {
        float v = row[i];
        float vs = v * p.inv_temp;
        if (vs > m_loc) {
            l_loc = (m_loc > -1e30f) ? (l_loc * exp(m_loc - vs) + 1.0f) : 1.0f;
            m_loc = vs;
        } else if (vs > -1e30f) {
            l_loc += exp(vs - m_loc);
        }

        if (v > tv[7]) {
            tv[7] = v; ti[7] = i;
            #pragma unroll
            for (int k = 7; k > 0; --k) {
                if (tv[k] > tv[k - 1] || (tv[k] == tv[k - 1] && ti[k] < ti[k - 1])) {
                    float sv = tv[k - 1]; uint si = ti[k - 1];
                    tv[k - 1] = tv[k]; ti[k - 1] = ti[k];
                    tv[k] = sv; ti[k] = si;
                }
            }
        }
    }

    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    threadgroup float sh_l[256];

    // 1. Reduce exact online (m_tg, l_tg) across TG
    sh_v[tid] = m_loc;
    sh_l[tid] = l_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float ma = sh_v[tid], la = sh_l[tid];
            float mb = sh_v[tid + s], lb = sh_l[tid + s];
            float mn = max(ma, mb);
            float ln = ((ma > -1e30f) ? la * exp(ma - mn) : 0.0f)
                     + ((mb > -1e30f) ? lb * exp(mb - mn) : 0.0f);
            sh_v[tid] = mn;
            sh_l[tid] = ln;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_ml[m * 32 + tgpig.x] = float2(sh_v[0], sh_l[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. 8-round tournament in threadgroup SRAM to extract exact top-8 of this TG
    uint cur_pick = 0;
    for (int round = 0; round < 8; ++round) {
        sh_v[tid] = (cur_pick < 8) ? tv[cur_pick] : -INFINITY;
        sh_i[tid] = (cur_pick < 8) ? ti[cur_pick] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = tpg >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float ov = sh_v[tid + s];
                uint  oi = sh_i[tid + s];
                if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                    sh_v[tid] = ov;
                    sh_i[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float win_v = sh_v[0];
        uint  win_i = sh_i[0];
        if (tid == 0) {
            out_val[m * 256 + tgpig.x * 8 + round] = win_v;
            out_idx[m * 256 + tgpig.x * 8 + round] = win_i;
        }
        if (cur_pick < 8 && win_v > -INFINITY && ti[cur_pick] == win_i) {
            cur_pick++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Complete the 256 partial maxima with the CPU's lowest-index tie break.
// The next greedy MTP step consumes the normalized hidden vector in native FP16.
kernel void mtp_greedy_next(
    device const float* scores [[buffer(0)]],
    device const uint* indices [[buffer(1)]],
    device int* tokens [[buffer(2)]],
    device const half* hidden [[buffer(3)]],
    device half* next_hidden [[buffer(4)]],
    constant uint4& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    for (uint i = tid; i < p.x; i += 256) next_hidden[i] = hidden[i];
    threadgroup float values[8];
    threadgroup uint ids[8];
    float v = scores[tid];
    float best = simd_max(v);
    uint idx = simd_min(v == best ? indices[tid] : 0xffffffffu);
    if ((tid & 31) == 0) {
        values[tid >> 5] = best;
        ids[tid >> 5] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        v = tid < 8 ? values[tid] : -INFINITY;
        best = simd_max(v);
        idx = simd_min(tid < 8 && v == best ? ids[tid] : 0xffffffffu);
        if (!tid) tokens[p.w] = int(p.y && idx >= p.y ? p.z + idx - p.y : idx);
    }
}
