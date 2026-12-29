#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qgb_format.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace qgb;

// Mirror Metal parameter structs from engine/shaders/qwen35.metal
struct EmbedParams      { uint32_t T, D, n_blk32, n_grp64; };
struct RmsNormParams    { uint32_t T, D; float eps; uint32_t add_residual; };
struct LinearParams     { uint32_t N, K, M, add_residual; };
struct ConvReplayParams { uint32_t T, conv_dim, qkvzba_stride, n_rep, keep; };
struct GdnGateParams    { uint32_t T, H_k, H_v, qkvzba_stride; };
struct GdnReplayParams  { uint32_t T, H_k, H_v, n_rep, keep; };
struct GatedNormParams  { uint32_t T, H_v, qkvzba_stride; float eps; };
struct AttnPrepParams {
    uint32_t T, past_len, max_seq, H_q, H_kv, D_head, D_rot;
    float eps, rope_theta;
    uint32_t projection_stride;
};
struct AttnGqaParams {
    uint32_t T, past_len, max_seq, H_q, H_kv, D_head;
    float scale;
};
struct SplitKvParams {
    uint32_t T, past_len, max_seq, H_q, H_kv, D_head, n_splits;
    float scale;
};
struct SwiGluParams     { uint32_t T, inter; };
struct MtpConcatParams  { uint32_t T, D, n_blk32, n_grp64; float eps; };
struct ShortlistParams  { uint32_t n_short, spec_start, spec_count, K; };
struct TopKParams       { uint32_t V; float inv_temp; };

static constexpr uint32_t kMaxDraft = 7;
static constexpr uint32_t kMaxVerify = kMaxDraft + 1; // 8
static constexpr uint32_t kMaxPend = 16;
static constexpr uint32_t kMaxShortlist = 65536;
static constexpr uint32_t kSplitKvMaxSplits = 32;
static constexpr uint32_t kSpecStart = 248044;
static constexpr uint32_t kSpecCount = 32;
static_assert(kMaxVerify <= 8 && kMaxVerify <= kMaxPend, "verify buffer bounds");

inline bool is_eos_tok(int32_t tok) {
    return tok == 248046 || tok == 248044; // <|im_end|> or <|endoftext|>
}

struct SamplingParams {
    float    temp  = 0.0f;  // <= 0 => greedy
    float    top_p = 1.0f;  // (0, 1]
    uint32_t top_k = 0;     // 0 => disabled (uses exact full-vocab Z + top-256)
    uint64_t seed  = 42;
};

// Sparse normalized probability distribution over <= 256 candidate tokens
struct SparseDist {
    std::vector<std::pair<int32_t, float>> items; // sorted descending by prob
    bool is_point_mass = false;
    int32_t point_tok = -1;

    float prob_of(int32_t tok) const {
        if (is_point_mass) return (tok == point_tok) ? 1.0f : 0.0f;
        for (const auto& kv : items) {
            if (kv.first == tok) return kv.second;
        }
        return 0.0f;
    }

    int32_t sample(std::mt19937_64& rng) const {
        if (is_point_mass) return point_tok;
        if (items.empty()) return 0;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double u = u01(rng);
        double acc = 0.0;
        for (const auto& kv : items) {
            acc += (double)kv.second;
            if (u <= acc) return kv.first;
        }
        return items.back().first;
    }

    // Sample from exact Leviathan residual distribution: r(x) \propto max(0, p(x) - q(x))
    static int32_t sample_residual(const SparseDist& p, const SparseDist& q, std::mt19937_64& rng) {
        std::vector<std::pair<int32_t, double>> res;
        res.reserve(p.items.size());
        double total = 0.0;
        for (const auto& kv : p.items) {
            double diff = (double)kv.second - (double)q.prob_of(kv.first);
            if (diff > 0.0) {
                res.emplace_back(kv.first, diff);
                total += diff;
            }
        }
        if (total <= 1e-12) return p.sample(rng);
        std::uniform_real_distribution<double> u01(0.0, total);
        double u = u01(rng);
        double acc = 0.0;
        for (const auto& kv : res) {
            acc += kv.second;
            if (u <= acc) return kv.first;
        }
        return res.back().first;
    }
};

struct LayerWeights {
    bool is_full = false;
    QgbTensorEntry input_norm, post_norm;
    QgbTensorEntry qkv_proj, q_norm, k_norm, o_proj;
    QgbTensorEntry qkvzba_proj, conv1d, A_log, dt_bias, gdn_norm, out_proj;
    QgbTensorEntry gate_up_proj, down_proj;
};

struct MtpWeights {
    bool loaded = false;
    QgbTensorEntry pre_fc_norm_emb, pre_fc_norm_hid, fc;
    QgbTensorEntry input_norm, post_norm, q_norm, k_norm, final_norm;
    QgbTensorEntry qkv_proj, o_proj, gate_up_proj, down_proj;
};

// Per-token Q4_g64 KV cache for one full-attention layer (1,152 B/token/layer -> 10.125 KiB/tok across 9 layers!)
struct KvCacheQ4 {
    id<MTLBuffer> k_q  = nil; // [H_kv, max_seq, 128] uint8
    id<MTLBuffer> k_sb = nil; // [H_kv, max_seq, 4]   half2
    id<MTLBuffer> v_q  = nil; // [H_kv, max_seq, 128] uint8
    id<MTLBuffer> v_sb = nil; // [H_kv, max_seq, 4]   half2
};

struct QgbEngine {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    bool chain_greedy = false;
    uint32_t thin_tiles = 4;

    // Pipelines
    id<MTLComputePipelineState> pso_embed = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_gemv_k1 = nil;
    id<MTLComputePipelineState> pso_reg_mma = nil;
    id<MTLComputePipelineState> pso_gemm_prefill = nil;
    id<MTLComputePipelineState> pso_gemm_prefill_bm32 = nil;
    id<MTLComputePipelineState> pso_conv1d_rep = nil;
    id<MTLComputePipelineState> pso_qk_l2 = nil;
    id<MTLComputePipelineState> pso_gates = nil;
    id<MTLComputePipelineState> pso_gdn_rep = nil;
    id<MTLComputePipelineState> pso_gated_norm = nil;
    id<MTLComputePipelineState> pso_attn_prep_q = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv_q4 = nil;
    id<MTLComputePipelineState> pso_fa_prefill_q4 = nil;
    id<MTLComputePipelineState> pso_splitkv_q4_1 = nil;
    id<MTLComputePipelineState> pso_splitkv_2 = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_chain = nil;
    id<MTLComputePipelineState> pso_argmax_rows = nil;
    id<MTLComputePipelineState> pso_topk8_softmax = nil;
    id<MTLComputePipelineState> pso_mtp_concat = nil;
    id<MTLComputePipelineState> pso_shortlist_k1 = nil;

    // Zero-copy mmap weights
    int fd = -1;
    void* mapped = nullptr;
    size_t mapped_len = 0;
    id<MTLBuffer> wbuf = nil;
    id<MTLBuffer> weight_tail = nil;
    size_t tail_start = SIZE_MAX;
    size_t tail_base = 0;

    void bind_weight(id<MTLComputeCommandEncoder> enc, size_t offset, NSUInteger index) const {
        if (offset < tail_start)
            [enc setBuffer:wbuf offset:offset atIndex:index];
        else
            [enc setBuffer:weight_tail offset:offset - tail_base atIndex:index];
    }

    // A 9B file exceeds the M1's 4 GiB limit for one Metal buffer. Split
    // between tensors, with a separate mapping for the shared boundary page.
    bool map_weights(const QgbTensorEntry* entries, size_t count, size_t page_sz,
                     size_t file_size, size_t limit) {
        size_t first_len = mapped_len;
        if (mapped_len > limit) {
            for (size_t i = 0; i < count; ++i) {
                size_t off = entries[i].offset;
                if (off >= mapped_len - limit && off <= limit)
                    tail_start = std::min(tail_start, off);
            }
            if (tail_start == SIZE_MAX) return false;
            tail_base = tail_start & ~(page_sz - 1);
            first_len = (tail_start + page_sz - 1) & ~(page_sz - 1);
            if (first_len > limit || mapped_len - tail_base > limit) return false;
        }
        auto fits = [&](uint64_t offset, uint64_t length) {
            size_t end = offset < tail_start ? std::min(tail_start, file_size) : file_size;
            return offset <= end && length <= end - offset;
        };
        for (size_t i = 0; i < count; ++i) {
            const auto& e = entries[i];
            if (!fits(e.offset, e.nbytes) || !fits(e.sb_offset, e.sb_nbytes)) return false;
        }
        if (tail_start != SIZE_MAX) {
            size_t len = mapped_len - tail_base;
            void* tail = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, tail_base);
            if (tail == MAP_FAILED) return false;
            weight_tail = [device newBufferWithBytesNoCopy:tail length:len
                            options:MTLResourceStorageModeShared
                            deallocator:^(void* ptr, NSUInteger size) { munmap(ptr, size); }];
            if (!weight_tail) {
                munmap(tail, len);
                return false;
            }
        }
        wbuf = [device newBufferWithBytesNoCopy:mapped length:first_len
                                        options:MTLResourceStorageModeShared deallocator:nil];
        return wbuf != nil;
    }

    QgbConfig cfg{};
    QgbTensorEntry embed_tokens{};
    QgbTensorEntry lm_head{};
    QgbTensorEntry final_norm{};
    std::vector<LayerWeights> layers;
    MtpWeights mtp{};

    uint32_t max_seq = 8192;
    uint32_t max_batch = 512;
    uint32_t past_len = 0;
    uint32_t rs_pend = 0;
    uint32_t mtp_past_len = 0;

    // Recurrent & Q4_g64 KV state buffers (24 DeltaNet, 8 Full Attn, 1 MTP Full Attn)
    std::vector<id<MTLBuffer>> conv_hists;   // 24 x [3 + kMaxPend, 8192] F32
    std::vector<id<MTLBuffer>> ssm_states;   // 24 x [32, 128, 128] F32
    std::vector<id<MTLBuffer>> pend_K[2], pend_V[2], pend_G[2], pend_B[2];
    int pend_slot = 0;

    std::vector<KvCacheQ4> kv_caches;        // 8 layers
    KvCacheQ4 mtp_kv_cache{};                // 1 layer
    std::vector<int> layer_to_sub_idx;

    // Scratch buffers
    id<MTLBuffer> buf_ids = nil;
    id<MTLBuffer> buf_x = nil;
    id<MTLBuffer> buf_x_h16 = nil;
    id<MTLBuffer> buf_h_norm = nil;
    id<MTLBuffer> buf_mtp_in = nil;
    id<MTLBuffer> buf_mtp_x = nil;
    id<MTLBuffer> buf_last_h = nil;
    id<MTLBuffer> buf_proj = nil;
    id<MTLBuffer> buf_Q = nil;
    id<MTLBuffer> buf_K = nil;
    id<MTLBuffer> buf_V = nil;
    id<MTLBuffer> buf_G = nil;
    id<MTLBuffer> buf_B = nil;
    id<MTLBuffer> buf_O = nil;
    id<MTLBuffer> buf_mid_h16 = nil;
    id<MTLBuffer> buf_gate_h16 = nil;
    id<MTLBuffer> buf_logits = nil;          // [8, vocab_size] F32
    id<MTLBuffer> buf_short_logits = nil;    // [65568] F32
    id<MTLBuffer> buf_arg_val = nil;         // [8, 256] F32
    id<MTLBuffer> buf_arg_idx = nil;         // [8, 256] U32
    id<MTLBuffer> buf_arg_ml  = nil;         // [8, 32]  float2 (m_tg, l_tg)

    // Split-KV scratch (for T <= 8 decode/verify)
    id<MTLBuffer> buf_skv_m = nil;           // [8, 16, 32] F32
    id<MTLBuffer> buf_skv_l = nil;           // [8, 16, 32] F32
    id<MTLBuffer> buf_skv_o = nil;           // [8, 16, 32, 256] F32

    // Lightweight Pre-<think> Recurrent Prefix Checkpoints (~49.1 MiB each; strictly pruned vs live_tokens!)
    struct RecurrentCheckpoint {
        std::vector<int32_t> tokens;
        uint32_t past_len = 0;
        uint32_t mtp_past_len = 0;
        std::vector<uint16_t> last_h;
        int32_t next_tok = -1;
        std::vector<std::vector<float>> conv3; // 24 x (3 * 8192)
        std::vector<std::vector<float>> ssm;   // 24 x (32 * 128 * 128)
    };
    std::vector<int32_t> live_tokens;
    int32_t live_next_tok = -1;
    std::vector<RecurrentCheckpoint> checkpoints;
    static constexpr size_t kMaxCheckpoints = 2;

    ~QgbEngine() {
        wbuf = nil;
        if (mapped && mapped != MAP_FAILED) munmap(mapped, mapped_len);
        if (fd >= 0) close(fd);
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
        if (!fn) { std::fprintf(stderr, "error: missing kernel %s\n", name); std::exit(1); }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { std::fprintf(stderr, "error: PSO %s: %s\n", name, err.localizedDescription.UTF8String); std::exit(1); }
        return pso;
    }

    bool init(const std::string& qgb_path, const std::string& shader_path,
              uint32_t max_seq_in, uint32_t max_batch_in) {
        max_seq = std::max<uint32_t>(64, max_seq_in);
        max_batch = std::max<uint32_t>(16, max_batch_in);

        device = MTLCreateSystemDefaultDevice();
        if (!device) return false;
        // M1 benefits from a wider tile. Keep the smaller register footprint on M4.
        const bool is_apple7 = [device supportsFamily:MTLGPUFamilyApple7] &&
                               ![device supportsFamily:MTLGPUFamilyApple8];
        if (is_apple7) {
            thin_tiles = 6;
            chain_greedy = true;
        }
        queue = [device newCommandQueue];

        std::ifstream sf(shader_path);
        if (!sf) { std::fprintf(stderr, "error: cannot open %s\n", shader_path.c_str()); return false; }
        std::string msl_src((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.preprocessorMacros = @{@"QGB_THIN_TILES": @(thin_tiles), @"QGB_HALF_INPUT": @(chain_greedy ? 1 : 0)};
        // P1 #6 fix: Relaxed math mode preserves -INFINITY/NaN semantics in masked attention & argmax!
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeRelaxed;
        auto tc0 = std::chrono::steady_clock::now();
        lib = [device newLibraryWithSource:@(msl_src.c_str()) options:opts error:&err];
        auto tc1 = std::chrono::steady_clock::now();
        if (!lib) { std::fprintf(stderr, "MSL compile error:\n%s\n", err.localizedDescription.UTF8String); return false; }
        std::fprintf(stderr, "[qgb] Compiled qwen35.metal in %.1f ms\n",
                     std::chrono::duration<double, std::milli>(tc1 - tc0).count());

        pso_embed           = make_pso("embed_lookup_q4");
        pso_rmsnorm         = make_pso("rmsnorm_f32_to_f16");
        pso_gemv_k1         = make_pso("q4_g64_split_gemv_k1");
        pso_reg_mma         = make_pso("q4_g64_split_reg_mma_tiled");
        pso_gemm_prefill    = make_pso("q4_g64_split_gemm_prefill");
        pso_gemm_prefill_bm32 = make_pso("q4_g64_split_gemm_prefill_bm32");
        pso_conv1d_rep      = make_pso("deltanet_conv1d_replay");
        pso_qk_l2           = make_pso("deltanet_qk_l2norm");
        pso_gates           = make_pso("deltanet_gates_f32");
        pso_gdn_rep         = make_pso("gdn_step_replay_f32_pair");
        pso_gated_norm      = make_pso("deltanet_gated_norm_f16");
        pso_attn_prep_q     = make_pso("attn_prep_q_rope");
        pso_attn_prep_kv_q4 = make_pso("attn_prep_kv_rope_q4_strided");
        pso_fa_prefill_q4   = make_pso("flash_attn_prefill_gqa_q4");
        pso_splitkv_q4_1    = make_pso("attn_gqa_splitkv_q4_stage1");
        pso_splitkv_2       = make_pso("attn_gqa_splitkv_reduce");
        pso_swiglu          = make_pso("swiglu_f32_to_f16");
        pso_chain           = make_pso("mtp_greedy_next");
        pso_argmax_rows     = make_pso("argmax_f32_rows_stage1");
        pso_topk8_softmax   = make_pso("topk8_softmax_f32_rows");
        pso_mtp_concat      = make_pso("mtp_pre_fc_concat_f16");
        pso_shortlist_k1    = make_pso("q4_g64_split_shortlist_k1");

        auto tl0 = std::chrono::steady_clock::now();
        fd = open(qgb_path.c_str(), O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "error: cannot open %s\n", qgb_path.c_str()); return false; }
        struct stat st{};
        fstat(fd, &st);
        size_t page_sz = (size_t)getpagesize();
        mapped_len = ((size_t)st.st_size + page_sz - 1) & ~(page_sz - 1);
        mapped = mmap(nullptr, mapped_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) return false;
        // On the 8 GB M1 a >3 GiB WILLNEED readahead burst (9B) is the load-time
        // memory-pressure peak that can push macOS into swap; fault on demand
        // instead. Warmups absorb first touch; smaller mappings keep WILLNEED.
        if (is_apple7 && mapped_len > (3ULL << 30)) madvise(mapped, mapped_len, MADV_RANDOM);
        else madvise(mapped, mapped_len, MADV_WILLNEED);

        if (st.st_size < (off_t)sizeof(QgbHeader)) return false;

        const QgbHeader* hdr = reinterpret_cast<const QgbHeader*>(mapped);
        if (hdr->magic != kQgbMagic || hdr->version != kQgbVersion) return false;
        cfg = hdr->cfg;

        // P1 #9 fix: validate geometry assumptions wired into kernels
        if (cfg.num_attention_heads != 16 || cfg.num_key_value_heads != 4 ||
            cfg.head_dim != 256 || cfg.rotary_dim != 64 ||
            cfg.linear_num_key_heads != 16 || cfg.linear_num_value_heads != 32 ||
            cfg.linear_head_dim != 128 || cfg.linear_conv_kernel != 4 ||
            cfg.group_size != 64 || (cfg.hidden_size % 64) != 0 ||
            (cfg.intermediate_size % 64) != 0) {
            std::fprintf(stderr, "error: unsupported QGB model geometry (expected Qwen3.5 16Q/4KV d=256, GDN 16K/32V d=128, g=64)\n");
            return false;
        }

        const QgbTensorEntry* entries = reinterpret_cast<const QgbTensorEntry*>(
            reinterpret_cast<const uint8_t*>(mapped) + sizeof(QgbHeader));

        if (hdr->num_tensors > (st.st_size - sizeof(QgbHeader)) / sizeof(QgbTensorEntry) ||
            !map_weights(entries, hdr->num_tensors, page_sz, st.st_size, device.maxBufferLength)) {
            std::fprintf(stderr, "error: cannot map QGB tensors into Metal buffers\n");
            return false;
        }
        std::unordered_map<std::string, QgbTensorEntry> tmap;
        for (uint32_t i = 0; i < hdr->num_tensors; ++i) {
            if (entries[i].dtype == TensorDtype::Q4_G64_SPLIT && (entries[i].shape[1] % 64) != 0) {
                std::fprintf(stderr, "error: Q4 tensor %s K=%u not divisible by 64\n",
                             entries[i].name, entries[i].shape[1]);
                return false;
            }
            tmap[std::string(entries[i].name)] = entries[i];
        }

        auto must_get = [&](const std::string& k) -> QgbTensorEntry {
            auto it = tmap.find(k);
            if (it == tmap.end()) { std::fprintf(stderr, "missing tensor %s\n", k.c_str()); std::exit(1); }
            return it->second;
        };

        embed_tokens = must_get("embed_tokens");
        lm_head      = cfg.tie_word_embeddings ? embed_tokens : must_get("lm_head");
        final_norm   = must_get("final_norm");

        layers.resize(cfg.num_hidden_layers);
        layer_to_sub_idx.resize(cfg.num_hidden_layers);
        int gdn_idx = 0, fa_idx = 0;
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            auto& L = layers[i];
            std::string p = "L" + std::to_string(i) + ".";
            L.is_full      = ((i + 1) % cfg.full_attention_interval == 0);
            L.input_norm   = must_get(p + "input_norm");
            L.post_norm    = must_get(p + "post_norm");
            L.gate_up_proj = must_get(p + "gate_up_proj");
            L.down_proj    = must_get(p + "down_proj");
            if (L.is_full) {
                layer_to_sub_idx[i] = fa_idx++;
                L.qkv_proj = must_get(p + "qkv_proj");
                L.q_norm   = must_get(p + "q_norm");
                L.k_norm   = must_get(p + "k_norm");
                L.o_proj   = must_get(p + "o_proj");
            } else {
                layer_to_sub_idx[i] = gdn_idx++;
                L.qkvzba_proj = must_get(p + "qkvzba_proj");
                L.conv1d      = must_get(p + "conv1d");
                L.A_log       = must_get(p + "A_log");
                L.dt_bias     = must_get(p + "dt_bias");
                L.gdn_norm    = must_get(p + "gdn_norm");
                L.out_proj    = must_get(p + "out_proj");
            }
        }

        if (cfg.has_mtp && tmap.count("mtp.fc")) {
            mtp.loaded = true;
            mtp.pre_fc_norm_emb = must_get("mtp.pre_fc_norm_emb");
            mtp.pre_fc_norm_hid = must_get("mtp.pre_fc_norm_hid");
            mtp.fc              = must_get("mtp.fc");
            mtp.input_norm      = must_get("mtp.input_norm");
            mtp.post_norm       = must_get("mtp.post_norm");
            mtp.q_norm          = must_get("mtp.q_norm");
            mtp.k_norm          = must_get("mtp.k_norm");
            mtp.final_norm      = must_get("mtp.final_norm");
            mtp.qkv_proj        = must_get("mtp.qkv_proj");
            mtp.o_proj          = must_get("mtp.o_proj");
            mtp.gate_up_proj    = must_get("mtp.gate_up_proj");
            mtp.down_proj       = must_get("mtp.down_proj");
        }

        auto mkbuf = [&](size_t bytes) -> id<MTLBuffer> {
            id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 64)
                                                  options:MTLResourceStorageModeShared];
            if (!b) { std::fprintf(stderr, "OOM alloc %zu\n", bytes); std::exit(1); }
            return b;
        };

        conv_hists.resize(gdn_idx);
        ssm_states.resize(gdn_idx);
        for (int s = 0; s < 2; ++s) {
            pend_K[s].resize(gdn_idx);
            pend_V[s].resize(gdn_idx);
            pend_G[s].resize(gdn_idx);
            pend_B[s].resize(gdn_idx);
        }
        for (int i = 0; i < gdn_idx; ++i) {
            conv_hists[i] = mkbuf((size_t)(3 + kMaxPend) * 8192 * sizeof(float));
            ssm_states[i] = mkbuf(32ULL * 128 * 128 * sizeof(float));
            for (int s = 0; s < 2; ++s) {
                pend_K[s][i] = mkbuf((size_t)kMaxPend * 16 * 128 * sizeof(float));
                pend_V[s][i] = mkbuf((size_t)kMaxPend * 32 * 128 * sizeof(float));
                pend_G[s][i] = mkbuf((size_t)kMaxPend * 32 * sizeof(float));
                pend_B[s][i] = mkbuf((size_t)kMaxPend * 32 * sizeof(float));
            }
        }

        // Allocate Q4_g64 KV caches: 128B nibbles + 16B scale/bias per (head, pos) -> 3.56x smaller than FP16!
        auto alloc_kv_q4 = [&]() -> KvCacheQ4 {
            size_t q_bytes  = (size_t)cfg.num_key_value_heads * max_seq * 128;
            size_t sb_bytes = (size_t)cfg.num_key_value_heads * max_seq * 4 * 2 * sizeof(uint16_t);
            KvCacheQ4 kv;
            kv.k_q  = mkbuf(q_bytes);
            kv.k_sb = mkbuf(sb_bytes);
            kv.v_q  = mkbuf(q_bytes);
            kv.v_sb = mkbuf(sb_bytes);
            return kv;
        };
        kv_caches.resize(fa_idx);
        for (int i = 0; i < fa_idx; ++i) kv_caches[i] = alloc_kv_q4();
        if (mtp.loaded) mtp_kv_cache = alloc_kv_q4();

        uint32_t D = cfg.hidden_size;
        uint32_t max_proj = std::max<uint32_t>({2 * cfg.intermediate_size, 12352, 10240});
        buf_ids          = mkbuf((size_t)max_batch * sizeof(int32_t));
        buf_x            = mkbuf((size_t)max_batch * D * sizeof(float));
        buf_x_h16        = mkbuf((size_t)max_batch * D * sizeof(uint16_t));
        buf_h_norm       = mkbuf((size_t)max_batch * D * sizeof(uint16_t));
        buf_mtp_in       = mkbuf((size_t)max_batch * 2 * D * sizeof(uint16_t));
        buf_mtp_x        = mkbuf((size_t)max_batch * D * sizeof(float));
        buf_last_h       = mkbuf((size_t)D * sizeof(uint16_t));
        buf_proj         = mkbuf((size_t)max_batch * max_proj * sizeof(float));
        buf_Q            = mkbuf((size_t)max_batch * 4096 * sizeof(float));
        buf_K            = mkbuf((size_t)max_batch * 2048 * sizeof(float));
        buf_V            = mkbuf((size_t)max_batch * 4096 * sizeof(float));
        buf_G            = mkbuf((size_t)max_batch * 32 * sizeof(float));
        buf_B            = mkbuf((size_t)max_batch * 32 * sizeof(float));
        buf_O            = mkbuf((size_t)max_batch * 4096 * sizeof(float));
        buf_mid_h16      = mkbuf((size_t)max_batch * cfg.intermediate_size * sizeof(uint16_t));
        buf_gate_h16     = mkbuf((size_t)max_batch * 4096 * sizeof(uint16_t));
        buf_logits       = mkbuf((size_t)kMaxVerify * cfg.vocab_size * sizeof(float));
        buf_short_logits = mkbuf((size_t)(kMaxShortlist + kSpecCount) * sizeof(float));
        buf_arg_val      = mkbuf((size_t)kMaxVerify * 256 * sizeof(float));
        buf_arg_idx      = mkbuf((size_t)kMaxVerify * 256 * sizeof(uint32_t));
        buf_arg_ml       = mkbuf((size_t)kMaxVerify * 32 * 2 * sizeof(float));

        buf_skv_m = mkbuf((size_t)kMaxVerify * 16 * kSplitKvMaxSplits * sizeof(float));
        buf_skv_l = mkbuf((size_t)kMaxVerify * 16 * kSplitKvMaxSplits * sizeof(float));
        buf_skv_o = mkbuf((size_t)kMaxVerify * 16 * kSplitKvMaxSplits * 256 * sizeof(float));

        reset_state();
        auto tl1 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[qgb] Loaded %s (%.2f GiB, mtp=%s, kv=Q4_g64, max_seq=%u) in %.1f ms | GPU alloc: %.1f MiB\n",
                     qgb_path.c_str(), double(st.st_size) / (1024.0 * 1024.0 * 1024.0),
                     mtp.loaded ? "YES" : "no", max_seq,
                     std::chrono::duration<double, std::milli>(tl1 - tl0).count(),
                     double(device.currentAllocatedSize) / (1024.0 * 1024.0));
        return true;
    }

    // P0 #1 fix: reset_state ALWAYS clears checkpoints (KV is about to be overwritten from pos 0)
    void reset_state() {
        past_len = 0;
        rs_pend = 0;
        mtp_past_len = 0;
        pend_slot = 0;
        live_tokens.clear();
        live_next_tok = -1;
        checkpoints.clear();
        for (auto& b : conv_hists) std::memset(b.contents, 0, b.length);
        for (auto& b : ssm_states) std::memset(b.contents, 0, b.length);
    }

    // P0 #1 fix: keep ONLY checkpoints whose token sequence is a strict prefix of live_tokens!
    // Any checkpoint branching away or longer than live_tokens may point to overwritten KV slots.
    void prune_checkpoints() {
        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const RecurrentCheckpoint& ck) {
                if (ck.tokens.size() > live_tokens.size()) return true;
                return !std::equal(ck.tokens.begin(), ck.tokens.end(), live_tokens.begin());
            }),
            checkpoints.end());
    }

    void flush_pending() {
        if (rs_pend == 0) return;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            if (layers[i].is_full) continue;
            int sub = layer_to_sub_idx[i];
            ConvReplayParams cp{0, 8192, 12352, rs_pend, 0};
            [enc setComputePipelineState:pso_conv1d_rep];
            [enc setBuffer:buf_proj offset:0 atIndex:0];
            bind_weight(enc, layers[i].conv1d.offset, 1);
            [enc setBuffer:conv_hists[sub] offset:0 atIndex:2];
            [enc setBuffer:buf_Q offset:0 atIndex:3];
            [enc setBuffer:buf_K offset:0 atIndex:4];
            [enc setBuffer:buf_V offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            GdnReplayParams rp{0, cfg.linear_num_key_heads, cfg.linear_num_value_heads, rs_pend, 0};
            [enc setComputePipelineState:pso_gdn_rep];
            [enc setBuffer:buf_Q offset:0 atIndex:0];
            [enc setBuffer:buf_K offset:0 atIndex:1];
            [enc setBuffer:buf_V offset:0 atIndex:2];
            [enc setBuffer:buf_G offset:0 atIndex:3];
            [enc setBuffer:buf_B offset:0 atIndex:4];
            [enc setBuffer:ssm_states[sub] offset:0 atIndex:5];
            [enc setBuffer:buf_O offset:0 atIndex:6];
            [enc setBuffer:pend_K[pend_slot][sub] offset:0 atIndex:7];
            [enc setBuffer:pend_V[pend_slot][sub] offset:0 atIndex:8];
            [enc setBuffer:pend_G[pend_slot][sub] offset:0 atIndex:9];
            [enc setBuffer:pend_B[pend_slot][sub] offset:0 atIndex:10];
            [enc setBytes:&rp length:sizeof(rp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16, cfg.linear_num_value_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        rs_pend = 0;
    }

    void save_checkpoint() {
        flush_pending();
        RecurrentCheckpoint ck;
        ck.tokens = live_tokens;
        ck.past_len = past_len;
        ck.mtp_past_len = mtp_past_len;
        ck.next_tok = live_next_tok;
        ck.last_h.resize(cfg.hidden_size);
        std::memcpy(ck.last_h.data(), buf_last_h.contents, cfg.hidden_size * sizeof(uint16_t));
        ck.conv3.resize(conv_hists.size());
        ck.ssm.resize(ssm_states.size());
        for (size_t i = 0; i < conv_hists.size(); ++i) {
            ck.conv3[i].resize(3 * 8192);
            std::memcpy(ck.conv3[i].data(), conv_hists[i].contents, 3 * 8192 * sizeof(float));
            ck.ssm[i].resize(32 * 128 * 128);
            std::memcpy(ck.ssm[i].data(), ssm_states[i].contents, 32 * 128 * 128 * sizeof(float));
        }
        for (auto& old : checkpoints) {
            if (old.tokens == ck.tokens) { old = std::move(ck); return; }
        }
        if (checkpoints.size() >= kMaxCheckpoints) checkpoints.erase(checkpoints.begin());
        checkpoints.push_back(std::move(ck));
    }

    void restore_checkpoint(const RecurrentCheckpoint& ck) {
        live_tokens = ck.tokens;
        past_len = ck.past_len;
        mtp_past_len = ck.mtp_past_len;
        live_next_tok = ck.next_tok;
        rs_pend = 0;
        pend_slot = 0;
        std::memcpy(buf_last_h.contents, ck.last_h.data(), cfg.hidden_size * sizeof(uint16_t));
        for (size_t i = 0; i < conv_hists.size(); ++i) {
            std::memcpy(conv_hists[i].contents, ck.conv3[i].data(), 3 * 8192 * sizeof(float));
            std::memcpy(ssm_states[i].contents, ck.ssm[i].data(), 32 * 128 * 128 * sizeof(float));
        }
        // Immediately prune any checkpoints longer than the restored checkpoint (KV past ck.past_len will be overwritten!)
        prune_checkpoints();
    }

    static size_t lcp_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    // Build exact SparseDist from GPU topk8_softmax_f32_rows output for row `m`
    SparseDist build_sparse_dist(uint32_t m, const SamplingParams& sp, bool is_shortlist, uint32_t n_shortlist) const {
        const float* vals = static_cast<const float*>(buf_arg_val.contents) + (size_t)m * 256;
        const uint32_t* idxs = static_cast<const uint32_t*>(buf_arg_idx.contents) + (size_t)m * 256;
        const float* ml = static_cast<const float*>(buf_arg_ml.contents) + (size_t)m * 64;

        // 1. Exact full-vocab global (m_global, Z_global) across 32 TGs
        double m_glob = -INFINITY;
        for (int tg = 0; tg < 32; ++tg) {
            double mt = (double)ml[tg * 2 + 0];
            if (mt > m_glob) m_glob = mt;
        }
        double z_glob = 0.0;
        for (int tg = 0; tg < 32; ++tg) {
            double mt = (double)ml[tg * 2 + 0];
            double lt = (double)ml[tg * 2 + 1];
            if (mt > -1e30 && lt > 0.0) z_glob += lt * std::exp(mt - m_glob);
        }

        // 2. Gather and sort valid top-256 candidates descending
        struct Cand { int32_t id; float raw; };
        std::vector<Cand> cands;
        cands.reserve(256);
        for (int i = 0; i < 256; ++i) {
            if (vals[i] <= -1e30f) continue;
            uint32_t raw_idx = idxs[i];
            int32_t tok = (int32_t)raw_idx;
            if (is_shortlist && raw_idx >= n_shortlist) {
                tok = (int32_t)(kSpecStart + (raw_idx - n_shortlist));
            }
            cands.push_back({tok, vals[i]});
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return (a.raw != b.raw) ? (a.raw > b.raw) : (a.id < b.id);
        });

        // 3. Apply top_k (if > 0)
        size_t lim = cands.size();
        if (sp.top_k > 0 && sp.top_k < lim) lim = sp.top_k;

        // 4. Compute exact probabilities using full-vocab Z (or top-k Z when top_k > 0)
        double inv_t = 1.0 / std::max<double>(1e-6, (double)sp.temp);
        SparseDist d;
        d.items.reserve(lim);
        double sub_z = 0.0;
        if (sp.top_k > 0) {
            double m0 = cands.empty() ? 0.0 : (double)cands[0].raw * inv_t;
            for (size_t i = 0; i < lim; ++i) sub_z += std::exp((double)cands[i].raw * inv_t - m0);
            double inv_z = (sub_z > 0.0) ? (1.0 / sub_z) : 1.0;
            double cum = 0.0;
            for (size_t i = 0; i < lim; ++i) {
                double p = std::exp((double)cands[i].raw * inv_t - m0) * inv_z;
                d.items.emplace_back(cands[i].id, (float)p);
                cum += p;
                if (sp.top_p < 1.0f && cum >= (double)sp.top_p) break;
            }
        } else {
            double inv_z = (z_glob > 0.0) ? (1.0 / z_glob) : 1.0;
            double cum = 0.0;
            for (size_t i = 0; i < lim; ++i) {
                double p = std::exp((double)cands[i].raw * inv_t - m_glob) * inv_z;
                d.items.emplace_back(cands[i].id, (float)p);
                cum += p;
                if (sp.top_p < 1.0f && cum >= (double)sp.top_p) break;
            }
        }

        // 5. Renormalize truncated support to sum to 1.0
        double renorm = 0.0;
        for (const auto& kv : d.items) renorm += (double)kv.second;
        if (renorm > 0.0) {
            double inv_r = 1.0 / renorm;
            for (auto& kv : d.items) kv.second = (float)((double)kv.second * inv_r);
        }
        return d;
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc, const QgbTensorEntry& w,
                       id<MTLBuffer> x_h16, size_t x_off,
                       id<MTLBuffer> y_f32, size_t y_off,
                       id<MTLBuffer> res_f32, size_t res_off,
                       uint32_t M, bool add_res) {
        LinearParams lp{w.shape[0], w.shape[1], M, add_res ? 1u : 0u};
        if (M == 1) {
            [enc setComputePipelineState:pso_gemv_k1];
            bind_weight(enc, w.offset, 0);
            bind_weight(enc, w.sb_offset, 1);
            [enc setBuffer:x_h16 offset:x_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_off atIndex:3];
            [enc setBuffer:(res_f32 ? res_f32 : y_f32) offset:(res_f32 ? res_off : y_off) atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.shape[0] + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 16) {
            [enc setComputePipelineState:pso_reg_mma];
            bind_weight(enc, w.offset, 0);
            bind_weight(enc, w.sb_offset, 1);
            [enc setBuffer:x_h16 offset:x_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_off atIndex:3];
            [enc setBuffer:(res_f32 ? res_f32 : y_f32) offset:(res_f32 ? res_off : y_off) atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            const uint32_t rows = 8 * thin_tiles;
            [enc dispatchThreadgroups:MTLSizeMake((w.shape[0] + rows - 1) / rows, (M + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M <= 32) {
            // Short-prompt path: BM=32 eliminates padding waste (M=29: 9% vs 55%).
            // 12 KiB shmem preserves 2 TGs/core residency (same as 16 KiB baseline).
            [enc setComputePipelineState:pso_gemm_prefill_bm32];
            bind_weight(enc, w.offset, 0);
            bind_weight(enc, w.sb_offset, 1);
            [enc setBuffer:x_h16 offset:x_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_off atIndex:3];
            [enc setBuffer:(res_f32 ? res_f32 : y_f32) offset:(res_f32 ? res_off : y_off) atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.shape[0] + 63) / 64, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            [enc setComputePipelineState:pso_gemm_prefill];
            bind_weight(enc, w.offset, 0);
            bind_weight(enc, w.sb_offset, 1);
            [enc setBuffer:x_h16 offset:x_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_off atIndex:3];
            [enc setBuffer:(res_f32 ? res_f32 : y_f32) offset:(res_f32 ? res_off : y_off) atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.shape[0] + 63) / 64, (M + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
    }

    void encode_full_attn(id<MTLComputeCommandEncoder> enc,
                          const QgbTensorEntry& qkv_proj, const QgbTensorEntry& q_norm,
                          const QgbTensorEntry& k_norm, const QgbTensorEntry& o_proj,
                          const KvCacheQ4& kv,
                          id<MTLBuffer> x_f32, id<MTLBuffer> x_h16,
                          uint32_t T, uint32_t cur_past, bool kv_only = false,
                          bool last_only = false) {
        const bool slice_last = (!kv_only && last_only && T > 1);
        const bool split_q_last = (slice_last && (chain_greedy || cfg.hidden_size >= 4096));
        auto projection = qkv_proj;
        const size_t q_rows = 2 * cfg.num_attention_heads * cfg.head_dim;
        if (kv_only || split_q_last) {
            // Q and its gate precede K,V in the fused Q4 matrix.
            const size_t cols = projection.shape[1];
            projection.offset += q_rows * (cols / 2);
            projection.sb_offset += q_rows * (cols / 64) * sizeof(uint32_t);
            projection.shape[0] -= q_rows;
        }
        encode_linear(enc, projection, x_h16, 0, buf_proj, 0, nil, 0, T, false);

        AttnPrepParams ap{
            T, cur_past, max_seq,
            cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.head_dim, cfg.rotary_dim,
            cfg.rms_norm_eps, cfg.rope_theta, projection.shape[0]
        };
        [enc setComputePipelineState:pso_attn_prep_kv_q4];
        [enc setBuffer:buf_proj offset:0 atIndex:0];
        bind_weight(enc, k_norm.offset, 1);
        [enc setBuffer:kv.k_q offset:0 atIndex:2];
        [enc setBuffer:kv.k_sb offset:0 atIndex:3];
        [enc setBuffer:kv.v_q offset:0 atIndex:4];
        [enc setBuffer:kv.v_sb offset:0 atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_key_value_heads, T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // MTP refresh only needs the new keys and values for future steps.
        if (kv_only) return;

        uint32_t T_q = T;
        uint32_t past_q = cur_past;
        size_t q_buf_off = 0;
        size_t x_out_off = 0;
        if (slice_last) {
            if (split_q_last) {
                auto q_proj = qkv_proj;
                q_proj.shape[0] = (uint32_t)q_rows;
                size_t last_h16_off = (size_t)(T - 1) * cfg.hidden_size * sizeof(uint16_t);
                encode_linear(enc, q_proj, x_h16, last_h16_off, buf_proj, 0, nil, 0, 1, false);
                ap.projection_stride = (uint32_t)q_rows;
            } else {
                q_buf_off = (size_t)(T - 1) * projection.shape[0] * sizeof(float);
            }
            T_q = 1;
            past_q = cur_past + T - 1;
            x_out_off = (size_t)(T - 1) * cfg.hidden_size * sizeof(float);
            ap.T = 1;
            ap.past_len = past_q;
        }

        [enc setComputePipelineState:pso_attn_prep_q];
        [enc setBuffer:buf_proj offset:q_buf_off atIndex:0];
        bind_weight(enc, q_norm.offset, 1);
        [enc setBuffer:buf_Q offset:0 atIndex:2];
        [enc setBuffer:buf_gate_h16 offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, T_q, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        if (T_q <= kMaxVerify) {
            // T-shared Split-KV Q4 FlashDecoding (adaptive n_splits 1..32, shares KV across 4 GQA heads x up to 4 verify rows!)
            uint32_t end_pos = past_q + T_q;
            uint32_t n_splits = std::min<uint32_t>(kSplitKvMaxSplits, std::max<uint32_t>(1u, (end_pos + 63u) / 64u));
            SplitKvParams sp{
                T_q, past_q, max_seq,
                cfg.num_attention_heads, cfg.num_key_value_heads,
                cfg.head_dim, n_splits, 1.0f / std::sqrt(float(cfg.head_dim))
            };
            [enc setComputePipelineState:pso_splitkv_q4_1];
            [enc setBuffer:buf_Q offset:0 atIndex:0];
            [enc setBuffer:kv.k_q offset:0 atIndex:1];
            [enc setBuffer:kv.k_sb offset:0 atIndex:2];
            [enc setBuffer:kv.v_q offset:0 atIndex:3];
            [enc setBuffer:kv.v_sb offset:0 atIndex:4];
            [enc setBuffer:buf_skv_m offset:0 atIndex:5];
            [enc setBuffer:buf_skv_l offset:0 atIndex:6];
            [enc setBuffer:buf_skv_o offset:0 atIndex:7];
            [enc setBytes:&sp length:sizeof(sp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.num_key_value_heads, n_splits, (T_q + 3) / 4)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:pso_splitkv_2];
            [enc setBuffer:buf_gate_h16 offset:0 atIndex:0];
            [enc setBuffer:buf_skv_m offset:0 atIndex:1];
            [enc setBuffer:buf_skv_l offset:0 atIndex:2];
            [enc setBuffer:buf_skv_o offset:0 atIndex:3];
            [enc setBuffer:buf_mid_h16 offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, T_q, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            // Tiled FlashAttention-2 Prefill MMA for Q4_g64 KV (handles ALL T >= 9, eliminates T=9..15 slow path!)
            AttnGqaParams gp{
                T_q, past_q, max_seq,
                cfg.num_attention_heads, cfg.num_key_value_heads,
                cfg.head_dim, 1.0f / std::sqrt(float(cfg.head_dim))
            };
            [enc setComputePipelineState:pso_fa_prefill_q4];
            [enc setBuffer:buf_Q offset:0 atIndex:0];
            [enc setBuffer:buf_gate_h16 offset:0 atIndex:1];
            [enc setBuffer:kv.k_q offset:0 atIndex:2];
            [enc setBuffer:kv.k_sb offset:0 atIndex:3];
            [enc setBuffer:kv.v_q offset:0 atIndex:4];
            [enc setBuffer:kv.v_sb offset:0 atIndex:5];
            [enc setBuffer:buf_mid_h16 offset:0 atIndex:6];
            [enc setBytes:&gp length:sizeof(gp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((T_q + 15) / 16, cfg.num_attention_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }

        encode_linear(enc, o_proj, buf_mid_h16, 0, x_f32, x_out_off, x_f32, x_out_off, T_q, true);
    }

    // Core trunk forward pass:
    //   If samp && samp->temp > 0: fills out_dists (size n_logits) with exact SparseDist;
    //   otherwise fills out_argmax (size n_logits) with lowest-index argmax.
    bool forward_trunk(const int32_t* tokens, uint32_t T, bool keep, bool all_logits,
                       bool last_logit, std::vector<int32_t>& out_argmax,
                       const SamplingParams* samp = nullptr,
                       std::vector<SparseDist>* out_dists = nullptr,
                       double* out_gpu_ms = nullptr) {
        // P0 #2 & #3 bounds checks
        if (T == 0 || T > max_batch) return false;
        if (keep && T > kMaxVerify) return false;
        if (all_logits && T > kMaxVerify) return false;
        if (past_len + T > max_seq) {
            std::fprintf(stderr, "[qgb] context limit reached (past_len=%u + T=%u > max_seq=%u)\n",
                         past_len, T, max_seq);
            return false;
        }

        std::memcpy(buf_ids.contents, tokens, T * sizeof(int32_t));
        uint32_t D = cfg.hidden_size;
        uint32_t inter = cfg.intermediate_size;
        int prev_slot = pend_slot;
        int next_slot = keep ? (1 - pend_slot) : pend_slot;
        bool use_sampling = (samp != nullptr && samp->temp > 0.0f);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Embed lookup -> buf_x [T, D] F32
        {
            EmbedParams ep{T, D, D / 32, D / 64};
            [enc setComputePipelineState:pso_embed];
            bind_weight(enc, embed_tokens.offset, 0);
            bind_weight(enc, embed_tokens.sb_offset, 1);
            [enc setBuffer:buf_ids offset:0 atIndex:2];
            [enc setBuffer:buf_x offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        // 2. 32 Layers
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const auto& L = layers[i];
            int sub = layer_to_sub_idx[i];

            {
                RmsNormParams rp{T, D, cfg.rms_norm_eps, 0};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                bind_weight(enc, L.input_norm.offset, 2);
                [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (!L.is_full) {
                encode_linear(enc, L.qkvzba_proj, buf_x_h16, 0, buf_proj, 0, nil, 0, T, false);

                id<MTLBuffer> dst_K = keep ? pend_K[next_slot][sub] : buf_K;
                id<MTLBuffer> dst_V = keep ? pend_V[next_slot][sub] : buf_V;
                id<MTLBuffer> dst_G = keep ? pend_G[next_slot][sub] : buf_G;
                id<MTLBuffer> dst_B = keep ? pend_B[next_slot][sub] : buf_B;

                {
                    ConvReplayParams cp{T, 8192, 12352, rs_pend, keep ? 1u : 0u};
                    [enc setComputePipelineState:pso_conv1d_rep];
                    [enc setBuffer:buf_proj offset:0 atIndex:0];
                    bind_weight(enc, L.conv1d.offset, 1);
                    [enc setBuffer:conv_hists[sub] offset:0 atIndex:2];
                    [enc setBuffer:buf_Q offset:0 atIndex:3];
                    [enc setBuffer:dst_K offset:0 atIndex:4];
                    [enc setBuffer:dst_V offset:0 atIndex:5];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(8192, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                {
                    GdnGateParams gp{T, cfg.linear_num_key_heads, cfg.linear_num_value_heads, 12352};
                    [enc setComputePipelineState:pso_qk_l2];
                    [enc setBuffer:buf_Q offset:0 atIndex:0];
                    [enc setBuffer:dst_K offset:0 atIndex:1];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.linear_num_key_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    [enc setComputePipelineState:pso_gates];
                    [enc setBuffer:buf_proj offset:0 atIndex:0];
                    bind_weight(enc, L.A_log.offset, 1);
                    bind_weight(enc, L.dt_bias.offset, 2);
                    [enc setBuffer:dst_G offset:0 atIndex:3];
                    [enc setBuffer:dst_B offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(cfg.linear_num_value_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                {
                    GdnReplayParams rp{T, cfg.linear_num_key_heads, cfg.linear_num_value_heads, rs_pend, keep ? 1u : 0u};
                    [enc setComputePipelineState:pso_gdn_rep];
                    [enc setBuffer:buf_Q offset:0 atIndex:0];
                    [enc setBuffer:dst_K offset:0 atIndex:1];
                    [enc setBuffer:dst_V offset:0 atIndex:2];
                    [enc setBuffer:dst_G offset:0 atIndex:3];
                    [enc setBuffer:dst_B offset:0 atIndex:4];
                    [enc setBuffer:ssm_states[sub] offset:0 atIndex:5];
                    [enc setBuffer:buf_O offset:0 atIndex:6];
                    [enc setBuffer:pend_K[prev_slot][sub] offset:0 atIndex:7];
                    [enc setBuffer:pend_V[prev_slot][sub] offset:0 atIndex:8];
                    [enc setBuffer:pend_G[prev_slot][sub] offset:0 atIndex:9];
                    [enc setBuffer:pend_B[prev_slot][sub] offset:0 atIndex:10];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(16, cfg.linear_num_value_heads, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }

                {
                    GatedNormParams gn{T, cfg.linear_num_value_heads, 12352, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_gated_norm];
                    [enc setBuffer:buf_O offset:0 atIndex:0];
                    [enc setBuffer:buf_proj offset:0 atIndex:1];
                    bind_weight(enc, L.gdn_norm.offset, 2);
                    [enc setBuffer:buf_mid_h16 offset:0 atIndex:3];
                    [enc setBytes:&gn length:sizeof(gn) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.linear_num_value_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                encode_linear(enc, L.out_proj, buf_mid_h16, 0, buf_x, 0, buf_x, 0, T, true);
            } else {
                encode_full_attn(enc, L.qkv_proj, L.q_norm, L.k_norm, L.o_proj,
                                 kv_caches[sub], buf_x, buf_x_h16, T, past_len);
            }

            // Post-attention RMSNorm + SwiGLU MLP
            {
                RmsNormParams rp{T, D, cfg.rms_norm_eps, 0};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                bind_weight(enc, L.post_norm.offset, 2);
                [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_linear(enc, L.gate_up_proj, buf_x_h16, 0, buf_proj, 0, nil, 0, T, false);
            {
                SwiGluParams sp{T, inter};
                [enc setComputePipelineState:pso_swiglu];
                [enc setBuffer:buf_proj offset:0 atIndex:0];
                [enc setBuffer:buf_mid_h16 offset:0 atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(inter, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_linear(enc, L.down_proj, buf_mid_h16, 0, buf_x, 0, buf_x, 0, T, true);
        }

        // 3. Final RMSNorm + LM Head
        uint32_t n_logits = 0;
        if (all_logits || mtp.loaded) {
            RmsNormParams rp{T, D, cfg.rms_norm_eps, 0};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            bind_weight(enc, final_norm.offset, 2);
            [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (all_logits) {
                n_logits = T;
                encode_linear(enc, lm_head, buf_x_h16, 0, buf_logits, 0, nil, 0, T, false);
            } else if (last_logit) {
                n_logits = 1;
                encode_linear(enc, lm_head, buf_x_h16, (size_t)(T - 1) * D * 2,
                              buf_logits, 0, nil, 0, 1, false);
            }
        } else if (last_logit) {
            n_logits = 1;
            size_t last_off = (size_t)(T - 1) * D * sizeof(float);
            RmsNormParams rp{1, D, cfg.rms_norm_eps, 0};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:buf_x offset:last_off atIndex:0];
            [enc setBuffer:buf_x offset:last_off atIndex:1];
            bind_weight(enc, final_norm.offset, 2);
            [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_linear(enc, lm_head, buf_x_h16, 0, buf_logits, 0, nil, 0, 1, false);
        }

        if (n_logits > 0) {
            if (use_sampling) {
                TopKParams tp{cfg.vocab_size, 1.0f / std::max(1e-6f, samp->temp)};
                [enc setComputePipelineState:pso_topk8_softmax];
                [enc setBuffer:buf_logits offset:0 atIndex:0];
                [enc setBuffer:buf_arg_val offset:0 atIndex:1];
                [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
                [enc setBuffer:buf_arg_ml offset:0 atIndex:3];
                [enc setBytes:&tp length:sizeof(tp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32, n_logits, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t V = cfg.vocab_size;
                [enc setComputePipelineState:pso_argmax_rows];
                [enc setBuffer:buf_logits offset:0 atIndex:0];
                [enc setBuffer:buf_arg_val offset:0 atIndex:1];
                [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
                [enc setBytes:&V length:sizeof(V) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, n_logits, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        [enc endEncoding];
        auto s = std::chrono::steady_clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        auto e = std::chrono::steady_clock::now();

        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUStartTime > 0 && cb.GPUEndTime > cb.GPUStartTime)
                ? (cb.GPUEndTime - cb.GPUStartTime) * 1e3
                : std::chrono::duration<double, std::milli>(e - s).count();
        }

        if (keep) {
            pend_slot = next_slot;
        } else {
            past_len += T;
            rs_pend = 0;
        }

        out_argmax.clear();
        if (out_dists) out_dists->clear();
        if (n_logits > 0) {
            if (use_sampling && out_dists) {
                out_dists->reserve(n_logits);
                for (uint32_t m = 0; m < n_logits; ++m) {
                    out_dists->push_back(build_sparse_dist(m, *samp, false, 0));
                }
            } else {
                const float* pv = static_cast<const float*>(buf_arg_val.contents);
                const uint32_t* pi = static_cast<const uint32_t*>(buf_arg_idx.contents);
                out_argmax.resize(n_logits);
                for (uint32_t m = 0; m < n_logits; ++m) {
                    float best_v = -INFINITY;
                    uint32_t best_i = 0;
                    for (int k = 0; k < 256; ++k) {
                        float v = pv[m * 256 + k];
                        uint32_t idx = pi[m * 256 + k];
                        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
                    }
                    out_argmax[m] = (int32_t)best_i;
                }
            }
        }
        return true;
    }

    int32_t forward_mtp_step(const int32_t* next_toks, const uint16_t* h_inputs, uint32_t T,
                             bool emit_draft, uint32_t n_shortlist, uint16_t* h_out_last = nullptr,
                             const SamplingParams* samp = nullptr, SparseDist* out_dist = nullptr,
                             std::mt19937_64* rng = nullptr, double* out_gpu_ms = nullptr,
                             int32_t* chain = nullptr, uint32_t count = 1) {
        if (!mtp.loaded || T == 0 || T > max_batch) return -1;
        if (count == 0 || count > kMaxDraft || (count > 1 && !chain)) return -1;
        if (mtp_past_len + T + count - 1 > max_seq) return -1;

        n_shortlist = std::min<uint32_t>(n_shortlist, kMaxShortlist);
        uint32_t D = cfg.hidden_size;
        uint32_t inter = cfg.intermediate_size;
        std::memcpy(buf_ids.contents, next_toks, T * sizeof(int32_t));
        if (h_inputs && h_inputs != static_cast<const uint16_t*>(buf_h_norm.contents)) {
            std::memcpy(buf_h_norm.contents, h_inputs, (size_t)T * D * sizeof(uint16_t));
        }

        bool use_sampling = (samp != nullptr && samp->temp > 0.0f && out_dist != nullptr && rng != nullptr);

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        const bool use_short = n_shortlist > 0 && n_shortlist < cfg.vocab_size;
        for (uint32_t step = 0; step < count; ++step) {
            if (step) T = 1;
            // 1. Pre-FC zero-centered norms + concat [e_norm, h_norm] -> buf_mtp_in [T, 2*D] F16
            {
                MtpConcatParams mp{T, D, D / 32, D / 64, cfg.rms_norm_eps};
                id<MTLBuffer> h_src = (step == 0 && h_inputs == nullptr) ? buf_x_h16 : buf_h_norm;
                [enc setComputePipelineState:pso_mtp_concat];
                bind_weight(enc, embed_tokens.offset, 0);
                bind_weight(enc, embed_tokens.sb_offset, 1);
                [enc setBuffer:buf_ids offset:step ? (step - 1) * sizeof(int32_t) : 0 atIndex:2];
                [enc setBuffer:h_src offset:0 atIndex:3];
                bind_weight(enc, mtp.pre_fc_norm_emb.offset, 4);
                bind_weight(enc, mtp.pre_fc_norm_hid.offset, 5);
                [enc setBuffer:buf_mtp_in offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 2. mtp.fc [D, 2*D] -> buf_mtp_x [T, D] F32
            encode_linear(enc, mtp.fc, buf_mtp_in, 0, buf_mtp_x, 0, nil, 0, T, false);

            // 3. 1 x Full Gated Attention decoder block (mtp.layers.0.*)
            {
                RmsNormParams rp{T, D, cfg.rms_norm_eps, 0};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:buf_mtp_x offset:0 atIndex:0];
                [enc setBuffer:buf_mtp_x offset:0 atIndex:1];
                bind_weight(enc, mtp.input_norm.offset, 2);
                [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            encode_full_attn(enc, mtp.qkv_proj, mtp.q_norm, mtp.k_norm, mtp.o_proj,
                             mtp_kv_cache, buf_mtp_x, buf_x_h16, T, mtp_past_len, !emit_draft, emit_draft);
            if (!emit_draft) {
                mtp_past_len += T;
                break;
            }

            // Only the final token (T - 1) feeds mtp.final_norm and draft logits.
            size_t last_off = (size_t)(T - 1) * D * sizeof(float);
            {
                RmsNormParams rp{1, D, cfg.rms_norm_eps, 0};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:buf_mtp_x offset:last_off atIndex:0];
                [enc setBuffer:buf_mtp_x offset:last_off atIndex:1];
                bind_weight(enc, mtp.post_norm.offset, 2);
                [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            encode_linear(enc, mtp.gate_up_proj, buf_x_h16, 0, buf_proj, 0, nil, 0, 1, false);
            {
                SwiGluParams sp{1, inter};
                [enc setComputePipelineState:pso_swiglu];
                [enc setBuffer:buf_proj offset:0 atIndex:0];
                [enc setBuffer:buf_mid_h16 offset:0 atIndex:1];
                [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(inter, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_linear(enc, mtp.down_proj, buf_mid_h16, 0, buf_mtp_x, last_off, buf_mtp_x, last_off, 1, true);

            // 4. Final mtp.norm + Zero-RAM shortlist LM head + argmax or topk8_softmax
            uint32_t short_total = n_shortlist + kSpecCount;

            if (emit_draft) {
                RmsNormParams rp{1, D, cfg.rms_norm_eps, 0};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:buf_mtp_x offset:last_off atIndex:0];
                [enc setBuffer:buf_mtp_x offset:last_off atIndex:1];
                bind_weight(enc, mtp.final_norm.offset, 2);
                [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                id<MTLBuffer> lbuf = nil;
                uint32_t lV = 0;
                if (use_short) {
                    ShortlistParams slp{n_shortlist, kSpecStart, kSpecCount, D};
                    [enc setComputePipelineState:pso_shortlist_k1];
                    bind_weight(enc, lm_head.offset, 0);
                    bind_weight(enc, lm_head.sb_offset, 1);
                    [enc setBuffer:buf_x_h16 offset:0 atIndex:2];
                    [enc setBuffer:buf_short_logits offset:0 atIndex:3];
                    [enc setBytes:&slp length:sizeof(slp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((short_total + 3) / 4, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    lbuf = buf_short_logits;
                    lV = short_total;
                } else {
                    encode_linear(enc, lm_head, buf_x_h16, 0, buf_logits, 0, nil, 0, 1, false);
                    lbuf = buf_logits;
                    lV = cfg.vocab_size;
                }

                if (use_sampling) {
                    TopKParams tp{lV, 1.0f / std::max(1e-6f, samp->temp)};
                    [enc setComputePipelineState:pso_topk8_softmax];
                    [enc setBuffer:lbuf offset:0 atIndex:0];
                    [enc setBuffer:buf_arg_val offset:0 atIndex:1];
                    [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
                    [enc setBuffer:buf_arg_ml offset:0 atIndex:3];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_argmax_rows];
                    [enc setBuffer:lbuf offset:0 atIndex:0];
                    [enc setBuffer:buf_arg_val offset:0 atIndex:1];
                    [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
                    [enc setBytes:&lV length:sizeof(lV) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            if (chain) {
                // Reuse the input token buffer after the first concat. The next
                // decoder reads only the token at the preceding step.
                uint32_t params[] = {(step + 1 < count) ? D : 0u, use_short ? n_shortlist : 0, kSpecStart, step};
                [enc setComputePipelineState:pso_chain];
                [enc setBuffer:buf_arg_val offset:0 atIndex:0];
                [enc setBuffer:buf_arg_idx offset:0 atIndex:1];
                [enc setBuffer:buf_ids offset:0 atIndex:2];
                [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
                [enc setBuffer:buf_h_norm offset:0 atIndex:4];
                [enc setBytes:params length:sizeof(params) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            mtp_past_len += T;
        }

        [enc endEncoding];
        auto s = std::chrono::steady_clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "MTP command failed: %s\n", cb.error.localizedDescription.UTF8String);
            std::exit(1);
        }
        auto e = std::chrono::steady_clock::now();
        if (out_gpu_ms) {
            *out_gpu_ms = (cb.GPUStartTime > 0 && cb.GPUEndTime > cb.GPUStartTime)
                ? (cb.GPUEndTime - cb.GPUStartTime) * 1e3
                : std::chrono::duration<double, std::milli>(e - s).count();
        }
        if (chain) {
            std::memcpy(chain, buf_ids.contents, count * sizeof(int32_t));
            return chain[0];
        }

        if (!emit_draft) return -1;

        if (h_out_last) {
            std::memcpy(h_out_last, buf_x_h16.contents, (size_t)D * sizeof(uint16_t));
        }

        if (use_sampling) {
            *out_dist = build_sparse_dist(0, *samp, use_short, n_shortlist);
            return out_dist->sample(*rng);
        }

        const float* pv = static_cast<const float*>(buf_arg_val.contents);
        const uint32_t* pi = static_cast<const uint32_t*>(buf_arg_idx.contents);
        float best_v = -INFINITY;
        uint32_t best_i = 0;
        for (int k = 0; k < 256; ++k) {
            if (pv[k] > best_v || (pv[k] == best_v && pi[k] < best_i)) { best_v = pv[k]; best_i = pi[k]; }
        }
        if (use_short && best_i >= n_shortlist) {
            return (int32_t)(kSpecStart + (best_i - n_shortlist));
        }
        return (int32_t)best_i;
    }

    // Drain any pending MTP refresh queue in chunks of <= max_batch (P0 #4 fix!)
    void drain_mtp_refresh(std::vector<int32_t>& refresh_toks, std::vector<uint16_t>& refresh_h,
                           bool leave_last_chunk, double* acc_ms = nullptr) {
        if (!mtp.loaded || refresh_toks.empty()) return;
        uint32_t D = cfg.hidden_size;
        size_t total = refresh_toks.size();
        size_t limit = leave_last_chunk ? ((total > max_batch) ? (total - max_batch) : 0) : total;
        size_t rpos = 0;
        while (rpos < limit) {
            uint32_t rc = (uint32_t)std::min<size_t>(max_batch, limit - rpos);
            double mms = 0.0;
            forward_mtp_step(refresh_toks.data() + rpos, refresh_h.data() + rpos * D, rc,
                             false, 0, nullptr, nullptr, nullptr, nullptr, &mms);
            if (acc_ms) *acc_ms += mms;
            rpos += rc;
        }
        if (rpos > 0) {
            refresh_toks.erase(refresh_toks.begin(), refresh_toks.begin() + rpos);
            refresh_h.erase(refresh_h.begin(), refresh_h.begin() + rpos * D);
        }
    }

    // Smart prefix-preserving prefill (with P0 #1 & #2 fixes + sampling support for first token!)
    int32_t prefill_cached(const std::vector<int32_t>& prompt, bool enable_cache,
                           size_t* out_cache_hit, double* out_pp_ms,
                           const SamplingParams* samp = nullptr, std::mt19937_64* rng = nullptr) {
        flush_pending();
        if (prompt.empty() || prompt.size() >= max_seq) {
            std::fprintf(stderr, "[qgb] error: prompt length %zu invalid for max_seq=%u\n", prompt.size(), max_seq);
            return -1;
        }

        size_t hit = 0;
        if (enable_cache) {
            prune_checkpoints();
            size_t live_lcp = lcp_len(live_tokens, prompt);
            bool can_use_live = (live_lcp == live_tokens.size() && live_lcp > 0 && live_lcp < prompt.size());

            int best_ck = -1;
            size_t best_ck_len = can_use_live ? live_lcp : 0;
            for (int i = 0; i < (int)checkpoints.size(); ++i) {
                size_t cl = lcp_len(checkpoints[i].tokens, prompt);
                if (cl == checkpoints[i].tokens.size() && cl < prompt.size() && cl > best_ck_len) {
                    best_ck = i;
                    best_ck_len = cl;
                }
            }

            if (best_ck >= 0) {
                restore_checkpoint(checkpoints[best_ck]);
                hit = best_ck_len;
            } else if (can_use_live) {
                hit = live_lcp;
            } else {
                reset_state();
                hit = 0;
            }
        } else {
            reset_state();
            hit = 0;
        }

        if (out_cache_hit) *out_cache_hit = hit;

        // Detect trailing `<think>` (248068) within last 8 tokens so we checkpoint right BEFORE it!
        size_t split_at = prompt.size();
        if (enable_cache && prompt.size() > hit + 16) {
            size_t scan_lo = (prompt.size() > 8) ? (prompt.size() - 8) : hit;
            for (size_t j = prompt.size(); j > scan_lo; --j) {
                if (prompt[j - 1] == 248068) {
                    if (j - 1 > hit) split_at = j - 1;
                    break;
                }
            }
        }

        double total_ms = 0.0;
        int32_t next_tok = -1;
        bool use_samp = (samp != nullptr && samp->temp > 0.0f && rng != nullptr);

        auto feed_span = [&](size_t s_beg, size_t s_end, bool need_logit) {
            if (s_beg >= s_end) return;
            std::vector<int32_t> argmax;
            std::vector<SparseDist> dists;
            uint32_t D = cfg.hidden_size;
            std::vector<uint16_t> prev_h;
            if (mtp.loaded && past_len > 0) {
                prev_h.resize(D);
                std::memcpy(prev_h.data(), buf_last_h.contents, D * sizeof(uint16_t));
            }
            size_t pos = s_beg;
            while (pos < s_end) {
                uint32_t chunk = (uint32_t)std::min<size_t>(max_batch, s_end - pos);
                bool is_last = (pos + chunk == s_end);
                double ms = 0.0;
                bool ok = forward_trunk(prompt.data() + pos, chunk, false, false, need_logit && is_last,
                                        argmax, (need_logit && is_last && use_samp) ? samp : nullptr,
                                        (need_logit && is_last && use_samp) ? &dists : nullptr, &ms);
                if (!ok) return;
                total_ms += ms;
                if (mtp.loaded) {
                    const uint16_t* h_chunk = static_cast<const uint16_t*>(buf_x_h16.contents);
                    std::vector<uint16_t> next_prev_h(h_chunk + (size_t)(chunk - 1) * D,
                                                      h_chunk + (size_t)chunk * D);
                    if (!prev_h.empty()) {
                        uint16_t* dst = static_cast<uint16_t*>(buf_h_norm.contents);
                        std::memcpy(dst, prev_h.data(), (size_t)D * sizeof(uint16_t));
                        if (chunk > 1) {
                            std::memcpy(dst + D, h_chunk, (size_t)(chunk - 1) * D * sizeof(uint16_t));
                        }
                        double mms = 0.0;
                        forward_mtp_step(prompt.data() + pos, dst, chunk, false, 0,
                                         nullptr, nullptr, nullptr, nullptr, &mms);
                        total_ms += mms;
                    } else if (chunk > 1) {
                        double mms = 0.0;
                        forward_mtp_step(prompt.data() + pos + 1, nullptr, chunk - 1, false, 0,
                                         nullptr, nullptr, nullptr, nullptr, &mms);
                        total_ms += mms;
                    }
                    prev_h = std::move(next_prev_h);
                }
                pos += chunk;
            }
            if (mtp.loaded && !prev_h.empty()) {
                std::memcpy(buf_last_h.contents, prev_h.data(), D * sizeof(uint16_t));
            }
            live_tokens.insert(live_tokens.end(), prompt.begin() + s_beg, prompt.begin() + s_end);
            if (need_logit) {
                if (use_samp && !dists.empty()) {
                    next_tok = dists[0].sample(*rng);
                    live_next_tok = next_tok;
                } else if (!argmax.empty()) {
                    next_tok = argmax[0];
                    live_next_tok = next_tok;
                }
            }
        };

        if (split_at < prompt.size()) {
            feed_span(hit, split_at, false);
            save_checkpoint();
            feed_span(split_at, prompt.size(), true);
        } else {
            feed_span(hit, prompt.size(), true);
        }

        prune_checkpoints();
        if (out_pp_ms) *out_pp_ms = total_ms;
        return next_tok;
    }

    // Simple uncached prefill (P1 #10 fix: delegates to prefill_cached so live_tokens stays accurate!)
    int32_t prefill(const std::vector<int32_t>& tokens, double* total_ms = nullptr,
                    const SamplingParams* samp = nullptr, std::mt19937_64* rng = nullptr) {
        size_t hit = 0;
        return prefill_cached(tokens, false, &hit, total_ms, samp, rng);
    }

    // Bounded zero-RAM n-gram lookup (P2 #17 fix: continuation allows matching up to hist[n-1])
    static bool lookup_ngram_draft(const std::vector<int32_t>& hist, uint32_t max_k,
                                   std::vector<int32_t>& out_draft) {
        size_t n = hist.size();
        if (n < 8 || max_k < 2) return false;
        for (size_t mlen : {5ul, 4ul, 3ul}) {
            if (n <= mlen + 1) continue;
            int32_t last0 = hist[n - 1];
            int32_t last1 = hist[n - 2];
            size_t scan_end = n - mlen - 1;
            size_t scan_beg = (scan_end > 16384) ? (scan_end - 16384) : 0;
            for (size_t i = scan_end; i > scan_beg; --i) {
                size_t p = i - 1;
                if (hist[p + mlen - 1] != last0 || hist[p + mlen - 2] != last1) continue;
                bool ok = true;
                for (size_t j = 0; j + 2 < mlen; ++j) {
                    if (hist[p + j] != hist[n - mlen + j]) { ok = false; break; }
                }
                if (ok) {
                    size_t avail = std::min<size_t>(max_k, n - (p + mlen));
                    if (avail >= 2) {
                        out_draft.assign(hist.begin() + p + mlen, hist.begin() + p + mlen + avail);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    struct SpecStats {
        uint32_t generated = 0;
        uint32_t draft_total = 0;
        uint32_t draft_accepted = 0;
        uint32_t ngram_steps = 0;
        uint32_t verify_steps = 0;
        double draft_ms = 0.0;
        double verify_ms = 0.0;
        double wall_ms = 0.0;
    };

    using TokenCallback = std::function<void(const int32_t*, size_t)>;

    std::vector<int32_t> generate_spec_mtp(int32_t first_tok, uint32_t max_new,
                                           uint32_t n_draft, uint32_t n_shortlist,
                                           SpecStats& st, bool enable_ngram = true,
                                           const SamplingParams* samp = nullptr,
                                           std::mt19937_64* rng = nullptr,
                                           TokenCallback on_tokens = nullptr) {
        // P0 #3 fix: clamp n_draft & n_shortlist strictly
        n_draft = std::min<uint32_t>(n_draft, kMaxDraft);
        n_shortlist = std::min<uint32_t>(n_shortlist, kMaxShortlist);
        bool use_samp = (samp != nullptr && samp->temp > 0.0f && rng != nullptr);

        uint32_t D = cfg.hidden_size;
        std::vector<int32_t> out;
        out.reserve(max_new + 10);
        if (first_tok < 0 || max_new == 0) return out;
        out.push_back(first_tok);
        if (on_tokens) on_tokens(&first_tok, 1);
        if (max_new <= 1 || is_eos_tok(first_tok)) return out;

        std::vector<int32_t> full_hist = live_tokens;
        full_hist.push_back(first_tok);

        int32_t cur_tok = first_tok;
        std::vector<uint16_t> h_buf(D, 0);
        if (mtp.loaded) std::memcpy(h_buf.data(), buf_last_h.contents, D * sizeof(uint16_t));
        std::vector<uint16_t> h_chain(D, 0);

        std::vector<int32_t> refresh_toks;
        std::vector<uint16_t> refresh_h;

        auto tw0 = std::chrono::steady_clock::now();
        std::vector<int32_t> verify_in(kMaxVerify);
        std::vector<int32_t> verify_out;
        std::vector<SparseDist> verify_dists;
        std::vector<SparseDist> draft_dists;
        std::vector<int32_t> ngram_buf;
        std::vector<int32_t> step_emit;
        int ngram_cooldown = 0;

        while (out.size() < max_new) {
            // P0 #2 fix: stop cleanly before exceeding max_seq!
            if (past_len + 1 >= max_seq) break;
            uint32_t ctx_room = max_seq - past_len - 1;
            uint32_t rem = (uint32_t)(max_new - out.size());
            uint32_t max_k_allowed = std::min<uint32_t>({kMaxDraft, rem, ctx_room});

            uint32_t K = 0;
            std::vector<int32_t> drafts;
            draft_dists.clear();
            bool used_ngram = false;

            // 1A. Try zero-cost bounded n-gram draft first (exact under both greedy AND rejection sampling!)
            if (enable_ngram && ngram_cooldown == 0 && max_k_allowed >= 2 &&
                lookup_ngram_draft(full_hist, max_k_allowed, ngram_buf)) {
                drafts = ngram_buf;
                K = (uint32_t)drafts.size();
                used_ngram = true;
                st.ngram_steps++;
                if (use_samp) {
                    draft_dists.resize(K);
                    for (uint32_t k = 0; k < K; ++k) {
                        draft_dists[k].is_point_mass = true;
                        draft_dists[k].point_tok = drafts[k];
                    }
                }
            } else if (mtp.loaded && n_draft > 0 && max_k_allowed >= 1) {
                if (ngram_cooldown > 0) ngram_cooldown--;
                K = std::min<uint32_t>(n_draft, max_k_allowed);
                drafts.resize(K);
                if (use_samp) draft_dists.resize(K);

                // P0 #4 fix: chunk-drain refresh_toks before calling emit_draft=true if > max_batch!
                refresh_toks.push_back(cur_tok);
                refresh_h.insert(refresh_h.end(), h_buf.begin(), h_buf.end());
                if (refresh_toks.size() > max_batch) {
                    drain_mtp_refresh(refresh_toks, refresh_h, /*leave_last_chunk=*/true, &st.draft_ms);
                }
                uint32_t n_ref = (uint32_t)refresh_toks.size();
                uint32_t mtp_base_after_ref = mtp_past_len + n_ref;

                // Ensure MTP KV also has room for n_ref + K - 1
                if (mtp_past_len + n_ref + K > max_seq) {
                    K = 0;
                    drafts.clear();
                    draft_dists.clear();
                } else {
                    double dms = 0.0;
                    if (chain_greedy && !use_samp && K > 1) {
                        if (forward_mtp_step(refresh_toks.data(), refresh_h.data(), n_ref,
                                             true, n_shortlist, nullptr, nullptr, nullptr, nullptr,
                                             &dms, drafts.data(), K) < 0) {
                            std::fprintf(stderr, "Invalid MTP draft chain\n");
                            std::exit(1);
                        }
                        st.draft_ms += dms;
                    } else {
                        drafts[0] = forward_mtp_step(refresh_toks.data(), refresh_h.data(), n_ref,
                                                     true, n_shortlist, h_chain.data(),
                                                     use_samp ? samp : nullptr,
                                                     use_samp ? &draft_dists[0] : nullptr,
                                                     rng, &dms);
                        st.draft_ms += dms;

                        for (uint32_t k = 1; k < K; ++k) {
                            double kms = 0.0;
                            drafts[k] = forward_mtp_step(&drafts[k - 1], h_chain.data(), 1,
                                                         true, n_shortlist, h_chain.data(),
                                                         use_samp ? samp : nullptr,
                                                         use_samp ? &draft_dists[k] : nullptr,
                                                         rng, &kms);
                            st.draft_ms += kms;
                        }
                    }
                    refresh_toks.clear();
                    refresh_h.clear();
                    mtp_past_len = mtp_base_after_ref;
                }
            } else {
                // P1 #7 fix: !mtp.loaded or n_draft == 0 -> fall back cleanly to T=1 verify!
                if (ngram_cooldown > 0) ngram_cooldown--;
                K = 0;
            }

            // 2. Verify [cur_tok, drafts[0..K-1]] in ONE trunk pass with keep=true!
            verify_in[0] = cur_tok;
            for (uint32_t k = 0; k < K; ++k) verify_in[k + 1] = drafts[k];

            double vms = 0.0;
            bool ok = forward_trunk(verify_in.data(), K + 1, /*keep=*/true, /*all_logits=*/true,
                                    /*last_logit=*/false, verify_out,
                                    use_samp ? samp : nullptr,
                                    use_samp ? &verify_dists : nullptr, &vms);
            if (!ok) break;
            st.verify_ms += vms;
            st.verify_steps++;
            st.draft_total += K;

            // 3. Exact verification (greedy OR Leviathan et al. rejection sampling) + P1 #5 mid-draft EOS fix!
            uint32_t n_acc = 0;
            bool hit_eos = false;
            int32_t next_tok = -1;
            step_emit.clear();

            if (!use_samp) {
                while (n_acc < K && verify_out[n_acc] == drafts[n_acc]) {
                    int32_t tok = drafts[n_acc];
                    out.push_back(tok);
                    full_hist.push_back(tok);
                    step_emit.push_back(tok);
                    n_acc++;
                    if (is_eos_tok(tok)) { hit_eos = true; break; }
                }
                if (!hit_eos) {
                    next_tok = verify_out[n_acc];
                }
            } else {
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                bool rejected = false;
                for (uint32_t k = 0; k < K; ++k) {
                    int32_t d = drafts[k];
                    double p_d = (double)verify_dists[k].prob_of(d);
                    double q_d = (double)draft_dists[k].prob_of(d);
                    double accept_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
                    if (u01(*rng) < accept_prob) {
                        out.push_back(d);
                        full_hist.push_back(d);
                        step_emit.push_back(d);
                        n_acc++;
                        if (is_eos_tok(d)) { hit_eos = true; break; }
                    } else {
                        next_tok = SparseDist::sample_residual(verify_dists[k], draft_dists[k], *rng);
                        rejected = true;
                        break;
                    }
                }
                if (!hit_eos && !rejected) {
                    next_tok = verify_dists[K].sample(*rng);
                }
            }

            st.draft_accepted += n_acc;
            if (used_ngram && n_acc < 2) ngram_cooldown = 3;

            if (!hit_eos && out.size() < max_new && next_tok >= 0) {
                out.push_back(next_tok);
                full_hist.push_back(next_tok);
                step_emit.push_back(next_tok);
                if (is_eos_tok(next_tok)) hit_eos = true;
            }
            if (on_tokens && !step_emit.empty()) {
                on_tokens(step_emit.data(), step_emit.size());
            }

            // Commit EXACTLY (1 + n_acc) tokens: [cur_tok, drafts[0..n_acc-1]]
            past_len += (1 + n_acc);
            rs_pend = (1 + n_acc);
            live_tokens.push_back(cur_tok);
            for (uint32_t a = 0; a < n_acc; ++a) live_tokens.push_back(drafts[a]);

            if (mtp.loaded) {
                if (used_ngram || K == 0) {
                    refresh_toks.push_back(cur_tok);
                    refresh_h.insert(refresh_h.end(), h_buf.begin(), h_buf.end());
                }
                const uint16_t* trunk_h = static_cast<const uint16_t*>(buf_x_h16.contents);
                for (uint32_t a = 0; a < n_acc; ++a) {
                    refresh_toks.push_back(drafts[a]);
                    refresh_h.insert(refresh_h.end(), trunk_h + (size_t)a * D, trunk_h + (size_t)(a + 1) * D);
                }
                if (!hit_eos) {
                    std::memcpy(h_buf.data(), trunk_h + (size_t)n_acc * D, D * sizeof(uint16_t));
                }
            }
            if (!hit_eos) cur_tok = next_tok;

            if (hit_eos) break;
        }

        if (mtp.loaded) {
            std::memcpy(buf_last_h.contents, h_buf.data(), D * sizeof(uint16_t));
            drain_mtp_refresh(refresh_toks, refresh_h, /*leave_last_chunk=*/false);
        }
        flush_pending();
        prune_checkpoints();

        auto tw1 = std::chrono::steady_clock::now();
        st.wall_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
        st.generated = (uint32_t)out.size() - 1;
        return out;
    }
};

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_path = "models/qwen35-4b-q4g64-mtp.qgb";
        std::string shader_path = "engine/shaders/qwen35.metal";
        std::string mode = "spec-parity";
        std::string tokens_file = "";
        uint32_t bench_prefill = 512;
        uint32_t bench_decode = 128;
        uint32_t max_seq = 8192;
        uint32_t n_draft = 4;
        uint32_t n_shortlist = 49152;
        SamplingParams cli_samp{};

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--shader" && i + 1 < argc) shader_path = argv[++i];
            else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
            else if (a == "--tokens-file" && i + 1 < argc) tokens_file = argv[++i];
            else if (a == "--prefill" && i + 1 < argc) bench_prefill = std::stoul(argv[++i]);
            else if (a == "--decode" && i + 1 < argc) bench_decode = std::stoul(argv[++i]);
            else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoul(argv[++i]);
            else if (a == "--draft" && i + 1 < argc) n_draft = std::stoul(argv[++i]);
            else if (a == "--shortlist" && i + 1 < argc) n_shortlist = std::stoul(argv[++i]);
            else if (a == "--temp" && i + 1 < argc) cli_samp.temp = std::stof(argv[++i]);
            else if (a == "--top-p" && i + 1 < argc) cli_samp.top_p = std::stof(argv[++i]);
            else if (a == "--top-k" && i + 1 < argc) cli_samp.top_k = std::stoul(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) cli_samp.seed = std::stoull(argv[++i]);
        }

        QgbEngine eng;
        if (!eng.init(model_path, shader_path, max_seq, 512)) return 1;

        auto load_prompt_tokens = [&]() -> std::vector<int32_t> {
            if (!tokens_file.empty()) {
                std::ifstream tf(tokens_file);
                std::vector<int32_t> toks;
                int32_t x;
                while (tf >> x) toks.push_back(x);
                return toks;
            }
            return {7734, 264, 351, 992, 709, 310, 12204, 73111, 25};
        };

        if (mode == "profile") {
            // Replay the actual linear dispatches with independent, fixed inputs.
            // Report effective weight bytes per second, not DRAM counter readings.
            std::vector<const QgbTensorEntry*> matrices;
            for (const auto& l : eng.layers) {
                matrices.push_back(l.is_full ? &l.qkv_proj : &l.qkvzba_proj);
                matrices.push_back(l.is_full ? &l.o_proj : &l.out_proj);
                matrices.push_back(&l.gate_up_proj);
                matrices.push_back(&l.down_proj);
            }
            matrices.push_back(&eng.lm_head);
            uint64_t bytes = 0;
            for (auto w : matrices) bytes += w->nbytes + w->sb_nbytes;
            auto x = static_cast<__fp16*>(eng.buf_mid_h16.contents);
            for (size_t i = 0; i < 8 * eng.cfg.intermediate_size; ++i)
                x[i] = float(int(i % 127) - 63) / 64.0f;

            for (uint32_t rows : {0u, 1u, 5u, 8u}) {
                for (int trial = -2; trial < 7; ++trial) {
                    @autoreleasepool {
                        const auto start = std::chrono::steady_clock::now();
                        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        for (auto w : matrices) {
                            auto output = w == &eng.lm_head ? eng.buf_logits : eng.buf_proj;
                            // Zero denotes one output group per matrix to estimate dispatch costs.
                            QgbTensorEntry small = *w;
                            if (!rows) {
                                small.shape[0] = 4;
                                small.shape[1] = 64;
                            }
                            eng.encode_linear(enc, small, eng.buf_mid_h16, 0, output, 0, nil, 0,
                                              std::max(1u, rows), false);
                        }
                        [enc endEncoding];
                        auto encoded = std::chrono::steady_clock::now();
                        [cb commit];
                        [cb waitUntilCompleted];
                        auto end = std::chrono::steady_clock::now();
                        if (cb.status != MTLCommandBufferStatusCompleted) return 1;
                        if (trial < 0) continue;
                        double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                        std::printf("rows=%u dispatches=%zu gpu_ms=%.4f encode_ms=%.4f wall_ms=%.4f effective_GBps=%.2f\n",
                                    rows, matrices.size(), ms,
                                    std::chrono::duration<double, std::milli>(encoded-start).count(),
                                    std::chrono::duration<double, std::milli>(end-start).count(),
                                    rows && ms > 0 ? bytes / (1e6 * ms) : 0.0);
                    }
                }
            }
            return 0;
        }

        if (mode == "spec-parity") {
            auto prompt = load_prompt_tokens();
            uint32_t N = bench_decode;

            // 1. Serial M=1 reference decode
            eng.reset_state();
            double pp_ser = 0.0;
            int32_t tok0 = eng.prefill(prompt, &pp_ser);
            std::vector<int32_t> serial_out = {tok0};
            double ser_ms = 0.0;
            std::vector<int32_t> am;
            for (uint32_t i = 1; i < N; ++i) {
                double sms = 0.0;
                int32_t prev = serial_out.back();
                if (!eng.forward_trunk(&prev, 1, false, false, true, am, nullptr, nullptr, &sms)) break;
                ser_ms += sms;
                serial_out.push_back(am[0]);
                if (is_eos_tok(am[0])) break;
            }

            // 2. Speculative Native MTP + Q4_g64 KV + T-shared Split-KV
            eng.reset_state();
            double pp_spec = 0.0;
            int32_t stok0 = eng.prefill(prompt, &pp_spec);
            QgbEngine::SpecStats st{};
            auto spec_out = eng.generate_spec_mtp(stok0, (uint32_t)serial_out.size(), n_draft, n_shortlist, st);

            size_t cmp_len = std::min(serial_out.size(), spec_out.size());
            size_t exact = 0;
            int first_mismatch = -1;
            for (size_t i = 0; i < cmp_len; ++i) {
                if (serial_out[i] == spec_out[i]) exact++;
                else if (first_mismatch < 0) first_mismatch = (int)i;
            }
            std::printf("Serial[0..15]: ");
            for (size_t i = 0; i < std::min<size_t>(16, serial_out.size()); ++i) std::printf("%d ", serial_out[i]);
            std::printf("\nSpec  [0..15]: ");
            for (size_t i = 0; i < std::min<size_t>(16, spec_out.size()); ++i) std::printf("%d ", spec_out[i]);
            std::printf("\n");

            double ser_tps  = double(serial_out.size() - 1) / (ser_ms * 1e-3);
            double spec_tps = double(st.generated) / (st.wall_ms * 1e-3);
            double acc_rate = st.draft_total ? 100.0 * double(st.draft_accepted) / double(st.draft_total) : 0.0;

            std::printf("\n=== QGB Q4-KV + Speculative MTP Parity & Speedup (prompt=%zu, K=%u, shortlist=%u) ===\n",
                        prompt.size(), n_draft, n_shortlist);
            std::printf("Exact token match:  %zu / %zu (first_mismatch=%d)\n", exact, cmp_len, first_mismatch);
            std::printf("Serial M=1 decode:  %5.1f tok/s (%.2f ms/tok, pp=%.1f ms)\n",
                        ser_tps, ser_ms / std::max<size_t>(1, serial_out.size() - 1), pp_ser);
            std::printf("Spec MTP decode:    %5.1f tok/s (%.2f ms/tok, pp=%.1f ms) -> %.2fx speedup!\n",
                        spec_tps, st.wall_ms / std::max(1u, st.generated), pp_spec, spec_tps / ser_tps);
            std::printf("Draft acceptance:   %u / %u (%.1f%%) | mean_len=%.2f | draft_ms=%.1f verify_ms=%.1f\n",
                        st.draft_accepted, st.draft_total, acc_rate,
                        double(st.generated) / std::max(1u, st.verify_steps),
                        st.draft_ms, st.verify_ms);
            std::printf("GPU allocated:      %.1f MiB\n",
                        double(eng.device.currentAllocatedSize) / (1024.0 * 1024.0));
        } else if (mode == "samp-test") {
            auto prompt = load_prompt_tokens();
            if (cli_samp.temp <= 0.0f) { cli_samp.temp = 0.7f; cli_samp.top_p = 0.95f; cli_samp.top_k = 20; }
            std::mt19937_64 rng(cli_samp.seed);
            eng.reset_state();
            double pp_ms = 0.0;
            int32_t tok0 = eng.prefill(prompt, &pp_ms, &cli_samp, &rng);
            QgbEngine::SpecStats st{};
            auto out = eng.generate_spec_mtp(tok0, bench_decode, n_draft, n_shortlist, st, true, &cli_samp, &rng);
            double tps = double(st.generated) / (st.wall_ms * 1e-3);
            double acc = st.draft_total ? 100.0 * double(st.draft_accepted) / double(st.draft_total) : 0.0;
            std::printf("=== QGB Speculative Rejection Sampling (T=%.2f top_p=%.2f top_k=%u seed=%llu) ===\n",
                        cli_samp.temp, cli_samp.top_p, cli_samp.top_k, (unsigned long long)cli_samp.seed);
            std::printf("Generated %zu tokens in %.1f ms -> %.1f tok/s (pp=%.1f ms)\n",
                        out.size(), st.wall_ms, tps, pp_ms);
            std::printf("Acceptance: %u / %u (%.1f%%) | mean_len=%.2f | ngram_steps=%u | GPU=%.1f MiB\n",
                        st.draft_accepted, st.draft_total, acc,
                        double(st.generated) / std::max(1u, st.verify_steps),
                        st.ngram_steps, double(eng.device.currentAllocatedSize) / (1024.0 * 1024.0));
            std::printf("Tokens:");
            for (int32_t t : out) std::printf(" %d", t);
            std::printf("\n");
        } else if (mode == "serve-stdio") {
            // Line-based protocol for bench_qgb.py and server/qgb_server.py:
            //   RUN         <max_new> <cache> <K> <sl> <ntok> <t0...>
            //   RUN_SAMP    <max_new> <cache> <K> <sl> <temp> <top_p> <top_k> <seed> <ntok> <t0...>
            //   STREAM_SAMP <max_new> <cache> <K> <sl> <temp> <top_p> <top_k> <seed> <ntok> <t0...>
            //   RESET
            //   QUIT
            std::string cmd;
            while (std::cin >> cmd) {
                if (cmd == "QUIT") break;
                if (cmd == "RESET") {
                    eng.reset_state();
                    std::printf("RESET_OK\n");
                    std::fflush(stdout);
                    continue;
                }
                if (cmd == "RUN" || cmd == "RUN_SAMP" || cmd == "STREAM_SAMP") {
                    uint32_t max_new = 128, use_cache = 0, kd = 4, sl = 49152, ntok = 0;
                    SamplingParams sp{};
                    bool stream = (cmd == "STREAM_SAMP");
                    if (cmd == "RUN") {
                        std::cin >> max_new >> use_cache >> kd >> sl >> ntok;
                    } else {
                        std::cin >> max_new >> use_cache >> kd >> sl >> sp.temp >> sp.top_p >> sp.top_k >> sp.seed >> ntok;
                    }
                    std::vector<int32_t> prompt(ntok);
                    for (uint32_t i = 0; i < ntok; ++i) std::cin >> prompt[i];

                    std::mt19937_64 rng(sp.seed);
                    size_t cache_hit = 0;
                    double pp_ms = 0.0;
                    int32_t tok0 = eng.prefill_cached(prompt, use_cache != 0, &cache_hit, &pp_ms,
                                                      sp.temp > 0.0f ? &sp : nullptr, &rng);
                    QgbEngine::SpecStats st{};
                    QgbEngine::TokenCallback cb = nullptr;
                    if (stream) {
                        cb = [](const int32_t* toks, size_t n) {
                            std::printf("TOK");
                            for (size_t i = 0; i < n; ++i) std::printf(" %d", toks[i]);
                            std::printf("\n");
                            std::fflush(stdout);
                        };
                    }
                    auto out = eng.generate_spec_mtp(tok0, max_new, kd, sl, st, true,
                                                     sp.temp > 0.0f ? &sp : nullptr, &rng, cb);

                    double gpu_mb = double(eng.device.currentAllocatedSize) / (1024.0 * 1024.0);
                    if (stream) {
                        std::printf("DONE %zu %zu %.2f %zu %.2f %u %u %u %.1f\n",
                                    cache_hit, prompt.size() - cache_hit, pp_ms,
                                    out.size(), st.wall_ms, st.draft_accepted, st.draft_total,
                                    st.ngram_steps, gpu_mb);
                    } else {
                        std::printf("OK %zu %zu %.2f %zu %.2f %u %u %u %.1f",
                                    cache_hit, prompt.size() - cache_hit, pp_ms,
                                    out.size(), st.wall_ms, st.draft_accepted, st.draft_total,
                                    st.ngram_steps, gpu_mb);
                        for (int32_t t : out) std::printf(" %d", t);
                        std::printf("\n");
                    }
                    std::fflush(stdout);
                }
            }
        } else if (mode == "bench") {
            std::vector<int32_t> prompt(bench_prefill, 7734);
            std::vector<int32_t> w = {7734, 264};
            eng.prefill(w);
            eng.reset_state();

            double pp_ms = 0.0;
            int32_t tok = eng.prefill(prompt, &pp_ms);
            double dec_ms = 0.0;
            std::vector<int32_t> am;
            for (uint32_t i = 0; i < bench_decode; ++i) {
                double sms = 0.0;
                if (!eng.forward_trunk(&tok, 1, false, false, true, am, nullptr, nullptr, &sms)) break;
                tok = am[0];
                dec_ms += sms;
            }
            std::printf("=== QGB Q4-KV Bench (prefill=%u, decode=%u, max_seq=%u) ===\n",
                        bench_prefill, bench_decode, max_seq);
            std::printf("Prefill: %.1f ms (%.1f tok/s)\n", pp_ms, bench_prefill / (pp_ms * 1e-3));
            std::printf("Decode:  %.1f ms (%.2f ms/tok -> %.1f tok/s)\n",
                        dec_ms, dec_ms / bench_decode, bench_decode / (dec_ms * 1e-3));
            std::printf("GPU allocated: %.1f MiB\n",
                        double(eng.device.currentAllocatedSize) / (1024.0 * 1024.0));
        }
    }
    return 0;
}
