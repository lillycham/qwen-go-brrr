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
    uint add_residual; // if 1: x[i] += residual[i] in-place before norm
};

struct LinearParams {
    uint N;
    uint K;
    uint M;
    uint add_residual; // if 1: Y += residual
};

struct ConvPrepParams {
    uint T;
    uint conv_dim;     // 8192
    uint qkvzba_stride;// 12352
    uint write_state;  // 1 = commit last 3 raw cols into conv_state
};

struct GdnGateParams {
    uint T;
    uint H_k;          // 16
    uint H_v;          // 32
    uint qkvzba_stride;// 12352
};

struct GdnParams {
    uint T;
    uint H_k;          // 16
    uint H_v;          // 32
};

struct GatedNormParams {
    uint T;
    uint H_v;          // 32
    uint qkvzba_stride;// 12352
    float eps;
};

struct AttnPrepParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint H_q;          // 16
    uint H_kv;         // 4
    uint D_head;       // 256
    uint D_rot;        // 64
    float eps;
    float rope_theta;  // 1e7
};

struct AttnGqaParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint H_q;          // 16
    uint H_kv;         // 4
    uint D_head;       // 256
    float scale;       // 1 / sqrt(256) = 0.0625
};

struct SwiGluParams {
    uint T;
    uint inter;        // 9216
};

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
    uint blk = d >> 5;   // 32-weight block
    uint sub = d & 31;
    uint byte_idx = (sub < 16) ? sub : (sub - 16);
    uint8_t packed = W_q[((ulong)tok * p.n_blk32 + blk) * 16 + byte_idx];
    uint q = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
    half2 sb = W_sb[(ulong)tok * p.n_grp64 + (d >> 6)];
    out[(ulong)t * p.D + d] = float(q) * float(sb.x) + float(sb.y);
}

// ============================================================================
// 2. RMSNorm (FP32 input -> FP16 output ready for Q4 GEMV/MMA)
//    Optional fused residual add: X[t] += R[t] before norm.
// ============================================================================
kernel void rmsnorm_f32_to_f16(
    device float*          X     [[buffer(0)]],
    device const float*    R     [[buffer(1)]], // optional residual (can be same as X if unused)
    device const float*    W     [[buffer(2)]],
    device half*           Y_h16 [[buffer(3)]],
    constant RmsNormParams& p    [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]]
) {
    // Grid: (T, 1, 1), TG: (256, 1, 1)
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

    float total = 0.0f;
    if (sg == 0) {
        uint n_sg = (tpg + 31) >> 5;
        total = (lane < n_sg) ? tg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) tg_sums[0] = rsqrt(total / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sums[0];

    for (uint d = tid; d < p.D; d += tpg) {
        y_row[d] = half(x_row[d] * inv_rms * W[d]);
    }
}

// Standalone residual add (for end of layer 31 before final_norm, or FP32 norm)
kernel void add_f32_inplace(
    device float*       dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint&      n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] += src[gid];
}

// ============================================================================
// 3A. Q4_G64_SPLIT GEMV for M=1 Decode (100% coalesced uint4 loads, ~103 GB/s)
//     Supports optional fused residual add (Y[row] += R[row]).
// ============================================================================
kernel void q4_g64_split_gemv_k1(
    device const uint4*    W_q   [[buffer(0)]], // [N, K/32] uint4 (16 bytes = 32 weights per block)
    device const half2*    W_sb  [[buffer(1)]], // [N, K/64] half2 (scale, bias)
    device const half*     X     [[buffer(2)]], // [K]
    device float*          Y     [[buffer(3)]], // [N]
    device const float*    Res   [[buffer(4)]], // [N] optional residual
    constant LinearParams& p     [[buffer(5)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint tgpig     [[threadgroup_position_in_grid]]
) {
    // 4 SIMD groups per TG -> 4 output rows / TG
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

        uint k0 = ib << 5; // ib * 32
        device const half4* xl = (device const half4*)(X + k0);
        device const half4* xh = (device const half4*)(X + k0 + 16);

        float dot_q = 0.0f;
        float sum_x = 0.0f;

        // Unpack 4 uint32s = 16 bytes -> 16 low nibbles (k0..k0+15) & 16 high nibbles (k0+16..k0+31)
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
// 3B. Q4_G64_SPLIT Register-Direct simdgroup_matrix Thin-GEMM (M >= 2)
//     Grid: (ceil(N/16), ceil(M/8), 1), TG: (256, 1, 1) (NSG=8 split-K)
//     Handles M=2..8 in one tile (speculative verify) AND arbitrary M>8 (prefill)!
// ============================================================================
inline short lane_fm(ushort l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
inline short lane_fn(ushort l) { return (((l >> 2) & 2) << 1) + ((l & 1) << 1); }

kernel void q4_g64_split_reg_mma(
    device const uint16_t* W_q   [[buffer(0)]],
    device const half2*    W_sb  [[buffer(1)]],
    device const half*     X     [[buffer(2)]], // [M, K]
    device float*          Y     [[buffer(3)]], // [M, N]
    device const float*    Res   [[buffer(4)]], // [M, N] optional residual
    constant LinearParams& p     [[buffer(5)]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint2 tgpig    [[threadgroup_position_in_grid]]
) {
    constexpr short NSG = 8;
    constexpr short NT  = 2;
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

    const uint m_c0 = m0 + (uint)fn;
    const uint m_c1 = m0 + (uint)fn + 1;
    const bool valid_c0 = (m_c0 < p.M);
    const bool valid_c1 = (m_c1 < p.M);
    device const half* x_ptr0 = X + (ulong)min(m_c0, p.M - 1) * p.K + 2 * fm;
    device const half* x_ptr1 = X + (ulong)min(m_c1, p.M - 1) * p.K + 2 * fm;

    float acc[NT][2];
    #pragma unroll
    for (short t = 0; t < NT; ++t) { acc[t][0] = 0.0f; acc[t][1] = 0.0f; }

    constexpr ushort k1024 = 0x6400u;

    for (uint ib = simd_id; ib < n_blk32; ib += NSG) {
        uint g = ib >> 1;

        float2 b0_c0 = valid_c0 ? float2(*(device const half2*)(x_ptr0 + ib * 32))      : float2(0.0f);
        float2 b0_c1 = valid_c1 ? float2(*(device const half2*)(x_ptr1 + ib * 32))      : float2(0.0f);
        float2 b1_c0 = valid_c0 ? float2(*(device const half2*)(x_ptr0 + ib * 32 + 16)) : float2(0.0f);
        float2 b1_c1 = valid_c1 ? float2(*(device const half2*)(x_ptr1 + ib * 32 + 16)) : float2(0.0f);

        float2 b1s_c0 = b1_c0 * (1.0f / 16.0f);
        float2 b1s_c1 = b1_c1 * (1.0f / 16.0f);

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
                const half2 b2 = is_b1 ? half2(sb[t].y * 16.0h) : half2(sb[t].y);
                const ushort mask = is_b1 ? 0x00F0u : 0x000Fu;
                // Subtract 1024.0h FIRST (exact integer in FP16!) before fma(q, s, b) to avoid catastrophic cancellation!
                const half2 qh = as_type<half2>((qq & mask) | k1024) - half2(1024.0h);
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
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg][t][slot];
        }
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
// 4. Gated DeltaNet Prep: Causal Depthwise Conv1d (k=4) + SiLU + State Update
//    conv_state: [3, 8192] FP32 (row 0 = t-3, row 1 = t-2, row 2 = t-1)
//    conv_w:     [8192, 4] FP32
//    qkvzba:     [T, 12352] FP32 (channels 0..8191 = raw [Q(2048), K(2048), V(4096)])
//    Outputs:    Q[T, 2048], K[T, 2048], V[T, 4096] (post-conv+SiLU)
// ============================================================================
inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

kernel void deltanet_conv1d_silu(
    device const float* qkvzba     [[buffer(0)]],
    device const float* conv_w     [[buffer(1)]], // [8192, 4]
    device float*       conv_state [[buffer(2)]], // [3, 8192]
    device float*       Q_out      [[buffer(3)]], // [T, 2048]
    device float*       K_out      [[buffer(4)]], // [T, 2048]
    device float*       V_out      [[buffer(5)]], // [T, 4096]
    constant ConvPrepParams& p     [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    float s0 = conv_state[0 * p.conv_dim + c];
    float s1 = conv_state[1 * p.conv_dim + c];
    float s2 = conv_state[2 * p.conv_dim + c];

    for (uint t = 0; t < p.T; ++t) {
        float x = qkvzba[(ulong)t * p.qkvzba_stride + c];
        float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        if (c < 2048) {
            Q_out[(ulong)t * 2048 + c] = y;
        } else if (c < 4096) {
            K_out[(ulong)t * 2048 + (c - 2048)] = y;
        } else {
            V_out[(ulong)t * 4096 + (c - 4096)] = y;
        }
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    if (p.write_state) {
        conv_state[0 * p.conv_dim + c] = s0;
        conv_state[1 * p.conv_dim + c] = s1;
        conv_state[2 * p.conv_dim + c] = s2;
    }
}

// ============================================================================
// 5. Gated DeltaNet Q/K L2-Norm (FP32, eps=1e-6 on sum-of-squares, 1/sqrt(128) on Q)
//    + Gate computation: G[t, hv] = -exp(A_log) * softplus(a + dt_bias), B[t, hv] = sigmoid(b)
// ============================================================================
kernel void deltanet_qk_l2norm(
    device float*          Q [[buffer(0)]], // [T, 16, 128]
    device float*          K [[buffer(1)]], // [T, 16, 128]
    constant GdnGateParams& p [[buffer(2)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (H_k=16, T, 1), TG: (32, 1, 1) -> 1 SIMD group per (t, hk), 4 floats/lane
    uint hk = tgpig.x;
    uint t  = tgpig.y;
    if (hk >= p.H_k || t >= p.T) return;

    ulong off = ((ulong)t * p.H_k + hk) * 128 + lane * 4;
    float4 qv = *(device float4*)(Q + off);
    float4 kv = *(device float4*)(K + off);

    float q_sq = simd_sum(dot(qv, qv));
    float k_sq = simd_sum(dot(kv, kv));

    float q_scale = rsqrt(q_sq + 1e-6f) * 0.08838834764831845f; // 1 / sqrt(128)
    float k_scale = rsqrt(k_sq + 1e-6f);

    *(device float4*)(Q + off) = qv * q_scale;
    *(device float4*)(K + off) = kv * k_scale;
}

kernel void deltanet_gates_f32(
    device const float*    qkvzba  [[buffer(0)]],
    device const float*    A_log   [[buffer(1)]], // [32] FP32
    device const float*    dt_bias [[buffer(2)]], // [32] FP32
    device float*          G_out   [[buffer(3)]], // [T, 32]
    device float*          B_out   [[buffer(4)]], // [T, 32]
    constant GdnGateParams& p      [[buffer(5)]],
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

// ============================================================================
// 6A. Gated DeltaNet Step-Wise Kernel (FP32 state, register-striped)
//     Used for decode (T=1), speculative verify (T=2..8), and tails (T<64).
// ============================================================================
kernel void gdn_seq_f32(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* G [[buffer(3)]],
    device const float* B [[buffer(4)]],
    device float*       S [[buffer(5)]], // [32, 128(v), 128(k)] FP32
    device float*       O [[buffer(6)]], // [T, 32, 128]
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

// ============================================================================
// 6B. Chunkwise WY/MMA Gated DeltaNet Prefill (C=32, 2.40x faster at T=8192!)
// ============================================================================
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
    uint v_tile = tgpig.x * 16;
    uint hv     = tgpig.y;
    uint hk     = hv >> 1;
    uint lane   = tpitg.x;
    uint sg     = tpitg.y;
    uint lid    = sg * 32 + lane;

    threadgroup float sh_S[128][16];
    threadgroup half  sh_Sh[128][16];
    threadgroup half  sh_U[32][16];
    threadgroup half  sh_A[32][32];
    threadgroup float sh_O[32][16];
    threadgroup float sh_Gam[32];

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

        if (sg == 0) sh_Gam[lane] = Gam_in[ch_hv * 32 + lane];
        if (lane < 16) {
            for (uint r = sg; r < 32; r += 4) sh_U[r][lane] = U_c[r * 128 + v_tile + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc_ws[2], acc_o[2];
        for (uint j = 0; j < 2; ++j) {
            acc_ws[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_o[j]  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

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

        for (uint j = 0; j < 2; ++j) simdgroup_store(acc_ws[j], &sh_O[sg * 8][j * 8], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16) {
            for (uint r = sg; r < 32; r += 4) sh_U[r][lane] = half(float(sh_U[r][lane]) - sh_O[r][lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc_o[j], &sh_O[sg * 8][j * 8], 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < 16) {
            for (uint r = sg; r < 32; r += 4) O[((t0 + r) * p.H_v + hv) * 128 + v_tile + lane] = sh_O[r][lane];
        }

        float gam_end = sh_Gam[31];
        float decay_end = exp(gam_end);
        for (uint kb = 0; kb < 128; kb += 32) {
            for (uint r = sg; r < 32; r += 4) {
                sh_A[lane][r] = half(K[((t0 + r) * p.H_k + hk) * 128 + kb + lane] * exp(gam_end - sh_Gam[r]));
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
            for (uint j = 0; j < 2; ++j) simdgroup_store(acc_s[j], &sh_O[sg * 8][j * 8], 16);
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

// ============================================================================
// 7. Gated Standard RMSNorm (linear_attn.norm: norm-before-gate * SiLU(z))
//    Outputs FP16 [T, 4096] directly ready for linear_attn.out_proj!
// ============================================================================
kernel void deltanet_gated_norm_f16(
    device const float*     O        [[buffer(0)]], // [T, 32, 128]
    device const float*     qkvzba   [[buffer(1)]], // [T, 12352] (z at offset 8192..12287)
    device const float*     norm_w   [[buffer(2)]], // [128] (standard weight, NOT 1+w!)
    device half*            out_h16  [[buffer(3)]], // [T, 4096]
    constant GatedNormParams& p      [[buffer(4)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (H_v=32, T, 1), TG: (32, 1, 1) -> 1 SIMD group per (t, hv), 4 floats/lane
    uint hv = tgpig.x;
    uint t  = tgpig.y;
    if (hv >= p.H_v || t >= p.T) return;

    ulong o_off = ((ulong)t * p.H_v + hv) * 128 + lane * 4;
    ulong z_off = (ulong)t * p.qkvzba_stride + 8192 + hv * 128 + lane * 4;

    float4 ov = *(device const float4*)(O + o_off);
    float4 zv = *(device const float4*)(qkvzba + z_off);
    float4 wv = *(device const float4*)(norm_w + lane * 4);

    float mean_sq = simd_sum(dot(ov, ov)) / 128.0f;
    float inv_rms = rsqrt(mean_sq + p.eps);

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
// 8. Full Gated Attention Prep:
//    Splits interleaved qkv[T, 10240]:
//      [0..8191]   = 16 heads * (256 Q + 256 gate)
//      [8192..9215] = 4 KV heads * 256 K
//      [9216..10239]= 4 KV heads * 256 V
//    Applies per-head Q/K RMSNorm + Half-Split NeoX Partial RoPE (dims 0..63),
//    writes Q_out[T, 16, 256], Gate_out[T, 16, 256], and appends K, V to KV cache!
// ============================================================================
kernel void attn_prep_q_rope(
    device const float*     qkv      [[buffer(0)]], // [T, 10240]
    device const float*     q_norm_w [[buffer(1)]], // [256]
    device float*           Q_out    [[buffer(2)]], // [T, 16, 256]
    device half*            G_out    [[buffer(3)]], // [T, 16, 256]
    constant AttnPrepParams& p       [[buffer(4)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (H_q=16, T, 1), TG: (32, 1, 1) -> 8 floats/lane cover all 256 head dims!
    uint hq = tgpig.x;
    uint t  = tgpig.y;
    if (hq >= p.H_q || t >= p.T) return;

    ulong base = (ulong)t * 10240 + hq * 512;
    float qv[8];
    float sq = 0.0f;
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        float v = qkv[base + d];
        qv[i] = v;
        sq += v * v;
        // Copy gate [256..511] directly to G_out
        G_out[((ulong)t * p.H_q + hq) * 256 + d] = half(qkv[base + 256 + d]);
    }

    float inv_rms = rsqrt(simd_sum(sq) / 256.0f + p.eps);
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        qv[i] = qv[i] * inv_rms * q_norm_w[d];
    }

    // Half-split NeoX Partial RoPE on first 64 dims:
    // i=0 holds dims 0..31 (lane=0..31), i=1 holds dims 32..63 (lane=0..31)!
    // Pair (j, j+32) is LITERALLY (qv[0], qv[1]) inside the SAME lane j=lane!!
    float pos = float(p.past_len + t);
    float inv_freq = pow(p.rope_theta, -2.0f * float(lane) / float(p.D_rot));
    float angle = pos * inv_freq;
    float cs = cos(angle);
    float sn = sin(angle);
    float q0 = qv[0];
    float q1 = qv[1];
    qv[0] = q0 * cs - q1 * sn;
    qv[1] = q1 * cs + q0 * sn;

    ulong out_base = ((ulong)t * p.H_q + hq) * 256;
    for (int i = 0; i < 8; ++i) {
        Q_out[out_base + i * 32 + lane] = qv[i];
    }
}

kernel void attn_prep_kv_rope(
    device const float*     qkv      [[buffer(0)]], // [T, 10240]
    device const float*     k_norm_w [[buffer(1)]], // [256]
    device half*            K_cache  [[buffer(2)]], // [H_kv, max_seq, 256]
    device half*            V_cache  [[buffer(3)]], // [H_kv, max_seq, 256]
    constant AttnPrepParams& p       [[buffer(4)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (H_kv=4, T, 1), TG: (32, 1, 1)
    uint hkv = tgpig.x;
    uint t   = tgpig.y;
    if (hkv >= p.H_kv || t >= p.T) return;

    ulong k_in = (ulong)t * 10240 + 8192 + hkv * 256;
    ulong v_in = (ulong)t * 10240 + 9216 + hkv * 256;

    float kv[8];
    float sq = 0.0f;
    uint seq_pos = p.past_len + t;
    ulong kv_dst = ((ulong)hkv * p.max_seq + seq_pos) * 256;

    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        float v = qkv[k_in + d];
        kv[i] = v;
        sq += v * v;
        V_cache[kv_dst + d] = half(qkv[v_in + d]);
    }

    float inv_rms = rsqrt(simd_sum(sq) / 256.0f + p.eps);
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        kv[i] = kv[i] * inv_rms * k_norm_w[d];
    }

    float pos = float(seq_pos);
    float inv_freq = pow(p.rope_theta, -2.0f * float(lane) / float(p.D_rot));
    float angle = pos * inv_freq;
    float cs = cos(angle);
    float sn = sin(angle);
    float k0 = kv[0];
    float k1 = kv[1];
    kv[0] = k0 * cs - k1 * sn;
    kv[1] = k1 * cs + k0 * sn;

    for (int i = 0; i < 8; ++i) {
        K_cache[kv_dst + i * 32 + lane] = half(kv[i]);
    }
}

// ============================================================================
// 9. Causal GQA Attention (FP16 KV, FP32 online softmax, fused * sigmoid(gate))
//    1 SIMD group per (t, hq), 8 dims/lane (strided by 32 -> 256 dims in registers!)
//    Outputs FP16 [T, 4096] directly ready for o_proj!
// ============================================================================
kernel void attn_gqa_f16_gated(
    device const float*     Q       [[buffer(0)]], // [T, 16, 256]
    device const half*      Gate    [[buffer(1)]], // [T, 16, 256]
    device const half*      K_cache [[buffer(2)]], // [4, max_seq, 256]
    device const half*      V_cache [[buffer(3)]], // [4, max_seq, 256]
    device half*            O_out   [[buffer(4)]], // [T, 4096]
    constant AttnGqaParams& p       [[buffer(5)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (H_q=16, T, 1), TG: (32, 1, 1)
    uint hq  = tgpig.x;
    uint t   = tgpig.y;
    if (hq >= p.H_q || t >= p.T) return;

    uint hkv = hq >> 2; // 16 Q heads / 4 KV heads = 4:1 GQA
    uint end_pos = p.past_len + t + 1;

    ulong q_off = ((ulong)t * p.H_q + hq) * 256;
    float qv[8];
    float acc[8];
    for (int i = 0; i < 8; ++i) {
        qv[i] = Q[q_off + i * 32 + lane] * p.scale;
        acc[i] = 0.0f;
    }

    device const half* k_head = K_cache + (ulong)hkv * p.max_seq * 256;
    device const half* v_head = V_cache + (ulong)hkv * p.max_seq * 256;

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint s = 0; s < end_pos; ++s) {
        device const half* ks = k_head + (ulong)s * 256;
        device const half* vs = v_head + (ulong)s * 256;

        float dot_qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot_qk += qv[i] * float(ks[i * 32 + lane]);
        }
        float score = simd_sum(dot_qk);

        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + w * float(vs[i * 32 + lane]);
        }
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        float g = float(Gate[q_off + d]);
        float sig = 1.0f / (1.0f + exp(-g));
        O_out[q_off + d] = half((acc[i] * inv_l) * sig);
    }
}

// ============================================================================
// 10. SwiGLU: takes fused gate_up[T, 2*inter] FP32 -> out[T, inter] FP16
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

// ============================================================================
// 11. Fast GPU Argmax over [N] FP32 logits (eliminates 1 MB CPU scan on decode)
// ============================================================================
kernel void argmax_f32_stage1(
    device const float* logits   [[buffer(0)]],
    device float*       part_val [[buffer(1)]],
    device uint*        part_idx [[buffer(2)]],
    constant uint&      N        [[buffer(3)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpg   [[threads_per_threadgroup]],
    uint grid  [[threads_per_grid]]
) {
    float best_v = -INFINITY;
    uint  best_i = 0;
    uint global_tid = tgpig * tpg + tid;
    for (uint i = global_tid; i < N; i += grid) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (sh_v[tid + s] > sh_v[tid]) {
                sh_v[tid] = sh_v[tid + s];
                sh_i[tid] = sh_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        part_val[tgpig] = sh_v[0];
        part_idx[tgpig] = sh_i[0];
    }
}

// ============================================================================
// 12. Split-KV GQA FlashDecoding (4 Q heads share 1 KV head in SRAM, 32 splits!)
//     Eliminates 4x redundant KV DRAM reads & saturates M4/M1 cores at 4K-128K!
// ============================================================================
struct SplitKvParams {
    uint T;
    uint past_len;
    uint max_seq;
    uint H_q;       // 16
    uint H_kv;      // 4
    uint D_head;    // 256
    uint n_splits;  // 32
    float scale;    // 0.0625
};

// Stage 1: Grid = (H_kv=4, n_splits=32, T), TG = (32, 4, 1) = 4 SGs (1 SG per Q head in GQA group!)
kernel void attn_gqa_splitkv_stage1(
    device const float*    Q       [[buffer(0)]], // [T, 16, 256]
    device const half*     K_cache [[buffer(1)]], // [4, max_seq, 256]
    device const half*     V_cache [[buffer(2)]], // [4, max_seq, 256]
    device float*          part_m  [[buffer(3)]], // [T, 16, n_splits]
    device float*          part_l  [[buffer(4)]], // [T, 16, n_splits]
    device float*          part_o  [[buffer(5)]], // [T, 16, n_splits, 256]
    constant SplitKvParams& p      [[buffer(6)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    uint lane  = tpitg.x;   // 0..31
    uint q_sub = tpitg.y;   // 0..3 (4 Q heads sharing hkv!)
    uint lid   = q_sub * 32 + lane; // 0..127
    uint hkv   = tgpig.x;   // 0..3
    uint split = tgpig.y;   // 0..n_splits-1
    uint t     = tgpig.z;   // 0..T-1
    uint hq    = hkv * 4 + q_sub;

    uint end_pos = p.past_len + t + 1;
    uint chunk   = (end_pos + p.n_splits - 1) / p.n_splits;
    uint s_beg   = split * chunk;
    uint s_end   = min(s_beg + chunk, end_pos);

    ulong ml_idx = ((ulong)t * p.H_q + hq) * p.n_splits + split;
    ulong o_base = ml_idx * 256;

    if (s_beg >= s_end) {
        if (lane == 0) {
            part_m[ml_idx] = -INFINITY;
            part_l[ml_idx] = 0.0f;
        }
        return;
    }

    // Load Q[t, hq, 0..255] into registers (8 floats/lane)
    ulong q_off = ((ulong)t * p.H_q + hq) * 256;
    float qv[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = Q[q_off + i * 32 + lane] * p.scale;
        acc[i] = 0.0f;
    }

    device const half* k_head = K_cache + (ulong)hkv * p.max_seq * 256;
    device const half* v_head = V_cache + (ulong)hkv * p.max_seq * 256;

    // 128 threads cooperatively stage K[s] and V[s] (2 halfs/thread = 256 halfs = 512 B each!)
    // Total SRAM = 1 KiB! Shared across all 4 Q heads -> 4x less KV DRAM traffic!
    threadgroup half sh_K[256];
    threadgroup half sh_V[256];

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint s = s_beg; s < s_end; ++s) {
        *(threadgroup half2*)(&sh_K[lid * 2]) = *(device const half2*)(k_head + (ulong)s * 256 + lid * 2);
        *(threadgroup half2*)(&sh_V[lid * 2]) = *(device const half2*)(v_head + (ulong)s * 256 + lid * 2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dot_qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot_qk += qv[i] * float(sh_K[i * 32 + lane]);
        }
        float score = simd_sum(dot_qk);

        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + w * float(sh_V[i * 32 + lane]);
        }
        m_max = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        part_m[ml_idx] = m_max;
        part_l[ml_idx] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        part_o[o_base + i * 32 + lane] = acc[i];
    }
}

// Stage 2: Merge 32 splits + apply * sigmoid(Gate) -> O_out [T, 4096] half
kernel void attn_gqa_splitkv_reduce(
    device const half*     Gate    [[buffer(0)]], // [T, 16, 256]
    device const float*    part_m  [[buffer(1)]], // [T, 16, n_splits]
    device const float*    part_l  [[buffer(2)]], // [T, 16, n_splits]
    device const float*    part_o  [[buffer(3)]], // [T, 16, n_splits, 256]
    device half*           O_out   [[buffer(4)]], // [T, 4096]
    constant SplitKvParams& p      [[buffer(5)]],
    uint lane  [[thread_index_in_simdgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (H_q=16, T, 1), TG: (32, 1, 1)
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
            for (int i = 0; i < 8; ++i) {
                acc[i] += ws * part_o[o_off + i * 32 + lane];
            }
        }
    }

    ulong out_off = ((ulong)t * p.H_q + hq) * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint d = i * 32 + lane;
        float g = float(Gate[out_off + d]);
        float sig = 1.0f / (1.0f + exp(-g));
        O_out[out_off + d] = half((acc[i] * inv_l) * sig);
    }
}

// ============================================================================
// 13. Zero-Copy Deferred-Commit Replay Kernels (Conv1d + Gated DeltaNet)
//     Supports exact speculative verification with ZERO 48 MiB rollback copies!
// ============================================================================
struct ConvReplayParams {
    uint T;
    uint conv_dim;      // 8192
    uint qkvzba_stride; // 12352
    uint n_rep;         // accepted pending tokens from previous verify step
    uint keep;          // 1 = stash T new raw QKV cols at [3..3+T-1]; 0 = commit last 3 cols to [0..2]
};

kernel void deltanet_conv1d_replay(
    device const float*      qkvzba    [[buffer(0)]],
    device const float*      conv_w    [[buffer(1)]], // [8192, 4]
    device float*            conv_hist [[buffer(2)]], // [3 + MAX_PEND, 8192]
    device float*            Q_out     [[buffer(3)]], // [T, 2048]
    device float*            K_out     [[buffer(4)]], // [T, 2048]
    device float*            V_out     [[buffer(5)]], // [T, 4096]
    constant ConvReplayParams& p       [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= p.conv_dim) return;

    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];

    // Select the exact 3 raw pre-conv vectors immediately preceding this batch!
    float s0 = conv_hist[(ulong)(p.n_rep + 0) * p.conv_dim + c];
    float s1 = conv_hist[(ulong)(p.n_rep + 1) * p.conv_dim + c];
    float s2 = conv_hist[(ulong)(p.n_rep + 2) * p.conv_dim + c];

    // Commit post-replay window [0..2] if keep==1 (before overwriting pending slots [3..])
    if (p.keep) {
        conv_hist[0 * p.conv_dim + c] = s0;
        conv_hist[1 * p.conv_dim + c] = s1;
        conv_hist[2 * p.conv_dim + c] = s2;
    }

    for (uint t = 0; t < p.T; ++t) {
        float x = qkvzba[(ulong)t * p.qkvzba_stride + c];
        if (p.keep) {
            conv_hist[(ulong)(3 + t) * p.conv_dim + c] = x;
        }
        float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        if (c < 2048) {
            Q_out[(ulong)t * 2048 + c] = y;
        } else if (c < 4096) {
            K_out[(ulong)t * 2048 + (c - 2048)] = y;
        } else {
            V_out[(ulong)t * 4096 + (c - 4096)] = y;
        }
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    if (!p.keep) {
        conv_hist[0 * p.conv_dim + c] = s0;
        conv_hist[1 * p.conv_dim + c] = s1;
        conv_hist[2 * p.conv_dim + c] = s2;
    }
}

struct GdnReplayParams {
    uint T;
    uint H_k;   // 16
    uint H_v;   // 32
    uint n_rep; // accepted pending tokens to replay from pend_* before running T new tokens
    uint keep;  // 1 = write post-replay committed S, keep T new tokens in registers only!
};

kernel void gdn_step_replay_f32(
    device const float*     Q      [[buffer(0)]],
    device const float*     K      [[buffer(1)]],
    device const float*     V      [[buffer(2)]],
    device const float*     G      [[buffer(3)]],
    device const float*     B      [[buffer(4)]],
    device float*           S      [[buffer(5)]], // [32, 128, 128] FP32
    device float*           O      [[buffer(6)]], // [T, 32, 128]
    device const float*     pend_K [[buffer(7)]], // [MAX_PEND, 16, 128]
    device const float*     pend_V [[buffer(8)]], // [MAX_PEND, 32, 128]
    device const float*     pend_G [[buffer(9)]], // [MAX_PEND, 32]
    device const float*     pend_B [[buffer(10)]],// [MAX_PEND, 32]
    constant GdnReplayParams& p    [[buffer(11)]],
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

    // 1. Replay accepted pending tokens from previous speculative step (no Q readout!)
    for (uint t = 0; t < p.n_rep; ++t) {
        uint k_off  = (t * p.H_k + hk) * 128 + lane * 4;
        float4 kv   = *(device const float4*)(pend_K + k_off);
        float decay = exp(pend_G[t * p.H_v + hv]);
        float beta  = pend_B[t * p.H_v + hv];
        float v_val = pend_V[(t * p.H_v + hv) * 128 + iv];

        ls *= decay;
        float sk = simd_sum(dot(ls, kv));
        float delta = (v_val - sk) * beta;
        ls += delta * kv;
    }

    // If keep==1, flush the post-replay committed state to S BEFORE speculative tokens!
    if (p.keep) {
        *(device float4*)(s_row + lane * 4) = ls;
    }

    // 2. Run T new tokens in registers & emit attention outputs O[0..T-1]
    for (uint t = 0; t < p.T; ++t) {
        uint qk_off = (t * p.H_k + hk) * 128 + lane * 4;
        float4 qv   = *(device const float4*)(Q + qk_off);
        float4 kv   = *(device const float4*)(K + qk_off);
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

    if (!p.keep) {
        *(device float4*)(s_row + lane * 4) = ls;
    }
}

// ============================================================================
// 14. Native MTP Fusion & Zero-RAM Shortlist LM Head (49,152 + 32 specials!)
// ============================================================================
struct MtpConcatParams {
    uint T;
    uint D;
    uint n_blk32;
    uint n_grp64;
    float eps;
};

// Computes [RMSNorm(embed(tok)), RMSNorm(h_trunk)] -> out_h16 [T, 2*D] in 1 dispatch!
kernel void mtp_pre_fc_concat_f16(
    device const uint8_t*   W_emb_q  [[buffer(0)]],
    device const half2*     W_emb_sb [[buffer(1)]],
    device const int32_t*   tok_ids  [[buffer(2)]], // [T] next token IDs
    device const float*     h_trunk  [[buffer(3)]], // [T, D] post-final-norm trunk hidden states
    device const float*     w_enorm  [[buffer(4)]], // [D] (+1 folded)
    device const float*     w_hnorm  [[buffer(5)]], // [D] (+1 folded)
    device half*            out_h16  [[buffer(6)]], // [T, 2*D]
    constant MtpConcatParams& p      [[buffer(7)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpg   [[threads_per_threadgroup]]
) {
    // Grid: (T, 1, 1), TG: (256, 1, 1)
    uint t = tgpig;
    if (t >= p.T) return;

    uint tok = uint(tok_ids[t]);
    device const float* h_row = h_trunk + (ulong)t * p.D;
    device half* y_row = out_h16 + (ulong)t * (2 * p.D);

    float e_sq = 0.0f;
    float h_sq = 0.0f;
    for (uint d = tid; d < p.D; d += tpg) {
        uint blk = d >> 5;
        uint sub = d & 31;
        uint byte_idx = (sub < 16) ? sub : (sub - 16);
        uint8_t packed = W_emb_q[((ulong)tok * p.n_blk32 + blk) * 16 + byte_idx];
        uint q = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
        half2 sb = W_emb_sb[(ulong)tok * p.n_grp64 + (d >> 6)];
        float ev = float(q) * float(sb.x) + float(sb.y);
        float hv = h_row[d];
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
    float inv_e = tg_e[0];
    float inv_h = tg_h[0];

    for (uint d = tid; d < p.D; d += tpg) {
        uint blk = d >> 5;
        uint sub = d & 31;
        uint byte_idx = (sub < 16) ? sub : (sub - 16);
        uint8_t packed = W_emb_q[((ulong)tok * p.n_blk32 + blk) * 16 + byte_idx];
        uint q = (sub < 16) ? (packed & 0x0Fu) : (packed >> 4);
        half2 sb = W_emb_sb[(ulong)tok * p.n_grp64 + (d >> 6)];
        float ev = float(q) * float(sb.x) + float(sb.y);
        y_row[d]       = half(ev * inv_e * w_enorm[d]);
        y_row[p.D + d] = half(h_row[d] * inv_h * w_hnorm[d]);
    }
}

// Zero-RAM Shortlist LM Head for MTP drafting:
// Scans rows [0..n_short-1] PLUS [spec_start..spec_start+spec_count-1] straight out of
// embed_tokens with ZERO copy and ZERO scatter!
struct ShortlistParams {
    uint n_short;    // 49152
    uint spec_start; // 248044
    uint spec_count; // 32
    uint K;          // 2560
};

kernel void q4_g64_split_shortlist_k1(
    device const uint4*       W_q   [[buffer(0)]],
    device const half2*       W_sb  [[buffer(1)]],
    device const half*        X     [[buffer(2)]], // [K]
    device float*             Y     [[buffer(3)]], // [n_short + spec_count]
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

        float dot_q = 0.0f;
        float sum_x = 0.0f;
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
    if (simd_lane == 0) {
        Y[out_row] = acc;
    }
}

// Multi-token argmax for K=1..8 verified logits: writes argmax token ID for each row m in 0..M-1!
kernel void argmax_f32_rows_stage1(
    device const float* logits   [[buffer(0)]], // [M, V]
    device float*       part_val [[buffer(1)]], // [M, 256]
    device uint*        part_idx [[buffer(2)]], // [M, 256]
    constant uint&      V        [[buffer(3)]],
    uint2 tpitg [[thread_position_in_threadgroup]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tpg2  [[threads_per_threadgroup]]
) {
    // Grid: (256, M, 1), TG: (256, 1, 1)
    uint tid = tpitg.x;
    uint tpg = tpg2.x;
    uint m = tgpig.y;
    device const float* row = logits + (ulong)m * V;
    float best_v = -INFINITY;
    uint  best_i = 0;
    uint global_tid = tgpig.x * tpg + tid;
    uint stride = 256 * tpg;
    for (uint i = global_tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s && sh_v[tid + s] > sh_v[tid]) {
            sh_v[tid] = sh_v[tid + s];
            sh_i[tid] = sh_i[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        part_val[m * 256 + tgpig.x] = sh_v[0];
        part_idx[m * 256 + tgpig.x] = sh_i[0];
    }
}

// ============================================================================
// 15. Tiled Prefill Q4_G64_SPLIT GEMM (BM=32, BN=64, BK=32) for M >= 16!
//     4 SIMD groups in 2x2 grid (128 threads), 6 KiB SRAM -> high occupancy
//     on both Apple7 (M1) and Apple9 (M4). Cuts prefill weight traffic 4x-8x!
// ============================================================================
kernel void q4_g64_split_gemm_prefill(
    device const uint8_t*  W_q   [[buffer(0)]], // [N, K/2] split-half nibbles
    device const half2*    W_sb  [[buffer(1)]], // [N, K/64] half2 (scale, bias)
    device const half*     X     [[buffer(2)]], // [M, K]
    device float*          Y     [[buffer(3)]], // [M, N]
    device const float*    Res   [[buffer(4)]], // [M, N] optional residual
    constant LinearParams& p     [[buffer(5)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (ceil(N/64), ceil(M/32), 1), TG: (32, 4, 1) = 128 threads
    uint lane = tpitg.x;
    uint sg   = tpitg.y;
    uint lid  = sg * 32 + lane; // 0..127

    uint n0 = tgpig.x * 64;
    uint m0 = tgpig.y * 32;
    if (n0 >= p.N || m0 >= p.M) return;

    uint n_blk32 = p.K >> 5;
    uint n_grp64 = p.K >> 6;

    // 2x2 SG layout: sg_m in {0,1} owns 16 M rows; sg_n in {0,1} owns 32 N rows!
    uint sg_m = sg >> 1; // 0, 1
    uint sg_n = sg & 1;  // 0, 1

    threadgroup half  sh_X[32][32]; // 2 KiB
    threadgroup half  sh_W[64][32]; // 4 KiB
    threadgroup float sh_O[32][64]; // 8 KiB epilogue? Wait: 2+4+8 = 14 KiB (even better: union/reuse or 14 KiB <= 32 KiB!)

    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Thread mapping for cooperative loads:
    //   sh_X[32][32]: 128 threads * 8 halfs = 1024 halfs = 32 * 32!
    uint xm_loc = lid >> 2;         // 0..31 (row)
    uint xk_loc = (lid & 3) << 3;   // 0, 8, 16, 24 (8 halfs = 2 half4s)

    //   sh_W[64][32]: 64 rows x 16 bytes (1 split-half block of 32 weights) = 1024 bytes!
    //   128 threads -> 2 threads per row!
    //     wn_loc = lid >> 1 (0..63), w_half = lid & 1 (0 -> bytes 0..7, 1 -> bytes 8..15)
    //     Each thread loads 8 bytes (uint2) = 8 lo nibbles (k = w_half*8..+7) + 8 hi nibbles (k = 16 + w_half*8..+7)!
    uint wn_loc = lid >> 1;         // 0..63
    uint w_half = lid & 1;          // 0 or 1
    uint grow   = n0 + wn_loc;
    bool w_ok   = (grow < p.N);
    uint gm     = m0 + xm_loc;
    bool x_ok   = (gm < p.M);

    constexpr uint32_t k1024_2 = 0x64006400u;

    for (uint ib = 0; ib < n_blk32; ++ib) {
        uint kb = ib << 5; // ib * 32
        uint g  = ib >> 1; // group of 64

        // 1. Load sh_X[32][32]
        if (x_ok) {
            device const half* xp = X + (ulong)gm * p.K + kb + xk_loc;
            *(threadgroup half4*)(&sh_X[xm_loc][xk_loc + 0]) = *(device const half4*)(xp + 0);
            *(threadgroup half4*)(&sh_X[xm_loc][xk_loc + 4]) = *(device const half4*)(xp + 4);
        } else {
            *(threadgroup half4*)(&sh_X[xm_loc][xk_loc + 0]) = half4(0.0h);
            *(threadgroup half4*)(&sh_X[xm_loc][xk_loc + 4]) = half4(0.0h);
        }

        // 2. Load & dequant sh_W[64][32] (exact 1024-subtracted FP16 bit-OR dequant!)
        if (w_ok) {
            device const uint32_t* wp = (device const uint32_t*)(W_q + ((ulong)grow * n_blk32 + ib) * 16 + w_half * 8);
            uint32_t u0 = wp[0];
            uint32_t u1 = wp[1];
            half2 sb = W_sb[(ulong)grow * n_grp64 + g];
            half2 s2 = half2(sb.x);
            half2 b2 = half2(sb.y);

            // Low nibbles of bytes 0..3 (from u0) -> k = w_half*8 + 0..3
            // High nibbles of bytes 0..3 (from u0) -> k = 16 + w_half*8 + 0..3
            uint32_t l01 = ((u0 & 0x0000000Fu) | ((u0 & 0x00000F00u) << 8)) | k1024_2;
            uint32_t l23 = (((u0 >> 16) & 0x000Fu) | (((u0 >> 16) & 0x0F00u) << 8)) | k1024_2;
            uint32_t h01 = (((u0 >> 4) & 0x000Fu) | (((u0 >> 4) & 0x0F00u) << 8)) | k1024_2;
            uint32_t h23 = (((u0 >> 20) & 0x000Fu) | (((u0 >> 20) & 0x0F00u) << 8)) | k1024_2;

            half4 wl0 = half4(fma(as_type<half2>(l01) - 1024.0h, s2, b2), fma(as_type<half2>(l23) - 1024.0h, s2, b2));
            half4 wh0 = half4(fma(as_type<half2>(h01) - 1024.0h, s2, b2), fma(as_type<half2>(h23) - 1024.0h, s2, b2));

            uint32_t l45 = ((u1 & 0x0000000Fu) | ((u1 & 0x00000F00u) << 8)) | k1024_2;
            uint32_t l67 = (((u1 >> 16) & 0x000Fu) | (((u1 >> 16) & 0x0F00u) << 8)) | k1024_2;
            uint32_t h45 = (((u1 >> 4) & 0x000Fu) | (((u1 >> 4) & 0x0F00u) << 8)) | k1024_2;
            uint32_t h67 = (((u1 >> 20) & 0x000Fu) | (((u1 >> 20) & 0x0F00u) << 8)) | k1024_2;

            half4 wl1 = half4(fma(as_type<half2>(l45) - 1024.0h, s2, b2), fma(as_type<half2>(l67) - 1024.0h, s2, b2));
            half4 wh1 = half4(fma(as_type<half2>(h45) - 1024.0h, s2, b2), fma(as_type<half2>(h67) - 1024.0h, s2, b2));

            uint k_lo = w_half * 8;
            *(threadgroup half4*)(&sh_W[wn_loc][k_lo + 0])      = wl0;
            *(threadgroup half4*)(&sh_W[wn_loc][k_lo + 4])      = wl1;
            *(threadgroup half4*)(&sh_W[wn_loc][16 + k_lo + 0]) = wh0;
            *(threadgroup half4*)(&sh_W[wn_loc][16 + k_lo + 4]) = wh1;
        } else {
            uint k_lo = w_half * 8;
            *(threadgroup half4*)(&sh_W[wn_loc][k_lo + 0])      = half4(0.0h);
            *(threadgroup half4*)(&sh_W[wn_loc][k_lo + 4])      = half4(0.0h);
            *(threadgroup half4*)(&sh_W[wn_loc][16 + k_lo + 0]) = half4(0.0h);
            *(threadgroup half4*)(&sh_W[wn_loc][16 + k_lo + 4]) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8 MMA: 4 steps over BK=32, 2x4 outer product per SG!
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> mX[2];
            simdgroup_matrix<half, 8, 8> mW[4];
            simdgroup_load(mX[0], &sh_X[sg_m * 16 + 0][kk], 32);
            simdgroup_load(mX[1], &sh_X[sg_m * 16 + 8][kk], 32);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(mW[j], &sh_W[sg_n * 32 + j * 8][kk], 32, ulong2(0, 0), true);
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], mX[i], mW[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store acc into sh_O[32][64] and write out cleanly with bounds check + optional residual add
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], &sh_O[sg_m * 16 + i * 8][sg_n * 32 + j * 8], 64);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lid; idx < 32 * 64; idx += 128) {
        uint ml = idx >> 6; // 0..31
        uint nl = idx & 63; // 0..63
        uint m  = m0 + ml;
        uint n  = n0 + nl;
        if (m < p.M && n < p.N) {
            ulong out_idx = (ulong)m * p.N + n;
            float val = sh_O[ml][nl];
            Y[out_idx] = p.add_residual ? (val + Res[out_idx]) : val;
        }
    }
}

// ============================================================================
// 16. Tiled FlashAttention-2 Prefill Kernel for GQA (BQ=16, BKV=32, D=256)!
//     16x less KV DRAM reads + full hardware simdgroup_matrix<half,8,8> MMA
//     for both Q@K^T and P@V, fused with * sigmoid(Gate)!
//     Total SRAM = 27.1 KiB <= 32 KiB.
// ============================================================================
kernel void flash_attn_prefill_gqa_f16(
    device const float*     Q       [[buffer(0)]], // [T, 16, 256]
    device const half*      Gate    [[buffer(1)]], // [T, 16, 256]
    device const half*      K_cache [[buffer(2)]], // [4, max_seq, 256]
    device const half*      V_cache [[buffer(3)]], // [4, max_seq, 256]
    device half*            O_out   [[buffer(4)]], // [T, 4096]
    constant AttnGqaParams& p       [[buffer(5)]],
    uint3 tpitg [[thread_position_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]]
) {
    // Grid: (ceil(T/16), H_q=16, 1), TG: (32, 4, 1) = 128 threads
    uint lane = tpitg.x;
    uint sg   = tpitg.y; // 0..3
    uint lid  = sg * 32 + lane; // 0..127

    uint q0  = tgpig.x * 16;
    uint hq  = tgpig.y;
    if (q0 >= p.T || hq >= p.H_q) return;
    uint hkv = hq >> 2;

    // Total SRAM: 8 + 16 + 2 + 1 + 0.128 = 27.128 KiB <= 32 KiB!
    threadgroup half  sh_Q[16][256];   //  8 KiB (scaled Q tile)
    threadgroup half  sh_KV[32][256];  // 16 KiB (K tile, then V tile)
    threadgroup float sh_S[16][32];    //  2 KiB (scores S = Q@K^T)
    threadgroup half  sh_P[16][32];    //  1 KiB (exp(S - m_new) in half for MMA)
    threadgroup float sh_m[16];        // 64 B   (running row max)
    threadgroup float sh_l[16];        // 64 B   (running row sum)
    threadgroup float sh_alpha[16];    // 64 B   (rescale factor exp(m_old - m_new))

    // Load Q[q0..q0+15, 0..255] * scale into sh_Q (128 threads * 32 = 4096 halfs -> 16*256!)
    for (uint idx = lid; idx < 16 * 64; idx += 128) {
        uint ql = idx >> 6;        // 0..15
        uint d4 = (idx & 63) << 2; // 0, 4, ..., 252
        if (q0 + ql < p.T) {
            float4 qv = *(device const float4*)(Q + ((ulong)(q0 + ql) * p.H_q + hq) * 256 + d4);
            *(threadgroup half4*)(&sh_Q[ql][d4]) = half4(qv * p.scale);
        } else {
            *(threadgroup half4*)(&sh_Q[ql][d4]) = half4(0.0h);
        }
    }
    if (lid < 16) {
        sh_m[lid] = -INFINITY;
        sh_l[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Output accumulator in registers!
    // Each SG owns 64 D-columns (d_base = sg * 64 -> 8 tiles of 8 cols) x 16 Q-rows (2 tiles of 8 rows)!
    simdgroup_matrix<float, 8, 8> acc_O[2][8];
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi)
        #pragma unroll
        for (int dj = 0; dj < 8; ++dj)
            acc_O[qi][dj] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Causal upper bound for this 16-query block:
    uint max_q_pos = p.past_len + min(q0 + 15, p.T - 1);
    uint kv_end = max_q_pos + 1;

    device const half* k_head = K_cache + (ulong)hkv * p.max_seq * 256;
    device const half* v_head = V_cache + (ulong)hkv * p.max_seq * 256;

    // Precompute Apple Silicon 8x8 lane row index for in-register acc_O rescaling!
    uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3); // 0..7

    // For S = Q@K^T [16, 32]: 2x2 SG layout (sg_q = sg>>1 owns 8 Q-rows; sg_k = sg&1 owns 16 K-cols)
    uint sg_q = sg >> 1;
    uint sg_k = sg & 1;

    for (uint kb = 0; kb < kv_end; kb += 32) {
        // 1. Cooperative load K[kb..kb+31, 0..255] into sh_KV (128 threads * 64 = 8192 halfs = 32*256!)
        for (uint idx = lid; idx < 32 * 64; idx += 128) {
            uint kl = idx >> 6;        // 0..31
            uint d4 = (idx & 63) << 2; // 0, 4, ..., 252
            if (kb + kl < kv_end) {
                *(threadgroup half4*)(&sh_KV[kl][d4]) = *(device const half4*)(k_head + (ulong)(kb + kl) * 256 + d4);
            } else {
                *(threadgroup half4*)(&sh_KV[kl][d4]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. MMA: S[16, 32] = Q[16, 256] @ K[32, 256]^T
        simdgroup_matrix<float, 8, 8> acc_s[2];
        acc_s[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc_s[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint dd = 0; dd < 256; dd += 8) {
            simdgroup_matrix<half, 8, 8> mQ, mK0, mK1;
            simdgroup_load(mQ,  &sh_Q[sg_q * 8][dd], 256);
            simdgroup_load(mK0, &sh_KV[sg_k * 16 + 0][dd], 256, ulong2(0, 0), true);
            simdgroup_load(mK1, &sh_KV[sg_k * 16 + 8][dd], 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_s[0], mQ, mK0, acc_s[0]);
            simdgroup_multiply_accumulate(acc_s[1], mQ, mK1, acc_s[1]);
        }
        simdgroup_store(acc_s[0], &sh_S[sg_q * 8][sg_k * 16 + 0], 32);
        simdgroup_store(acc_s[1], &sh_S[sg_q * 8][sg_k * 16 + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online Causal Softmax over 16 rows (each of 4 SGs handles 4 rows; 32 lanes = 32 KV cols!)
        for (uint r = sg; r < 16; r += 4) {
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

        // 4. Load V[kb..kb+31, 0..255] into sh_KV (reusing sh_KV!)
        for (uint idx = lid; idx < 32 * 64; idx += 128) {
            uint kl = idx >> 6;
            uint d4 = (idx & 63) << 2;
            if (kb + kl < kv_end) {
                *(threadgroup half4*)(&sh_KV[kl][d4]) = *(device const half4*)(v_head + (ulong)(kb + kl) * 256 + d4);
            } else {
                *(threadgroup half4*)(&sh_KV[kl][d4]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale register-resident acc_O[2][8] in-place by sh_alpha[qi*8 + fm]!
        float a0 = sh_alpha[0 + fm];
        float a1 = sh_alpha[8 + fm];
        #pragma unroll
        for (int dj = 0; dj < 8; ++dj) {
            acc_O[0][dj].thread_elements()[0] *= a0;
            acc_O[0][dj].thread_elements()[1] *= a0;
            acc_O[1][dj].thread_elements()[0] *= a1;
            acc_O[1][dj].thread_elements()[1] *= a1;
        }

        // 6. MMA: acc_O[16, 64] += P[16, 32] @ V[32, 64] (each SG handles d_base = sg * 64)
        uint d_base = sg * 64;
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> mP0, mP1;
            simdgroup_load(mP0, &sh_P[0][kk], 32);
            simdgroup_load(mP1, &sh_P[8][kk], 32);
            #pragma unroll
            for (int dj = 0; dj < 8; ++dj) {
                simdgroup_matrix<half, 8, 8> mV;
                simdgroup_load(mV, &sh_KV[kk][d_base + dj * 8], 256);
                simdgroup_multiply_accumulate(acc_O[0][dj], mP0, mV, acc_O[0][dj]);
                simdgroup_multiply_accumulate(acc_O[1][dj], mP1, mV, acc_O[1][dj]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Normalize by 1/sh_l[r], multiply by sigmoid(Gate), and write O_out[q0..q0+15, hq, 0..255]!
    //    Stage acc_O into sh_KV (reused as float[16][256] = 16 KiB!)
    threadgroup float* sh_O = (threadgroup float*)(&sh_KV[0][0]);
    uint d_base = sg * 64;
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
        #pragma unroll
        for (int dj = 0; dj < 8; ++dj) {
            simdgroup_store(acc_O[qi][dj], sh_O + (qi * 8) * 256 + d_base + dj * 8, 256);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = lid; idx < 16 * 256; idx += 128) {
        uint ql = idx >> 8;  // 0..15
        uint d  = idx & 255; // 0..255
        if (q0 + ql < p.T) {
            ulong out_off = ((ulong)(q0 + ql) * p.H_q + hq) * 256 + d;
            float inv_l = (sh_l[ql] > 0.0f) ? (1.0f / sh_l[ql]) : 0.0f;
            float g = float(Gate[out_off]);
            float sig = 1.0f / (1.0f + exp(-g));
            O_out[out_off] = half((sh_O[ql * 256 + d] * inv_l) * sig);
        }
    }
}
