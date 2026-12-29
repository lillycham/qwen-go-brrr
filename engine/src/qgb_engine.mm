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
#include <iostream>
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
struct GdnParams        { uint32_t T, H_k, H_v; };
struct GdnReplayParams  { uint32_t T, H_k, H_v, n_rep, keep; };
struct GatedNormParams  { uint32_t T, H_v, qkvzba_stride; float eps; };
struct AttnPrepParams {
    uint32_t T, past_len, max_seq, H_q, H_kv, D_head, D_rot;
    float eps, rope_theta;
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

static constexpr uint32_t kMaxPend = 16;
static constexpr uint32_t kSplitKvSplits = 32;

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

struct QgbEngine {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Pipelines
    id<MTLComputePipelineState> pso_embed = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_gemv_k1 = nil;
    id<MTLComputePipelineState> pso_reg_mma = nil;
    id<MTLComputePipelineState> pso_gemm_prefill = nil;
    id<MTLComputePipelineState> pso_conv1d_rep = nil;
    id<MTLComputePipelineState> pso_qk_l2 = nil;
    id<MTLComputePipelineState> pso_gates = nil;
    id<MTLComputePipelineState> pso_gdn_seq = nil;
    id<MTLComputePipelineState> pso_gdn_rep = nil;
    id<MTLComputePipelineState> pso_gdn_wy_prep = nil;
    id<MTLComputePipelineState> pso_gdn_wy_rec = nil;
    id<MTLComputePipelineState> pso_gated_norm = nil;
    id<MTLComputePipelineState> pso_attn_prep_q = nil;
    id<MTLComputePipelineState> pso_attn_prep_kv = nil;
    id<MTLComputePipelineState> pso_attn_gqa = nil;
    id<MTLComputePipelineState> pso_fa_prefill = nil;
    id<MTLComputePipelineState> pso_splitkv_1 = nil;
    id<MTLComputePipelineState> pso_splitkv_2 = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_argmax1 = nil;
    id<MTLComputePipelineState> pso_argmax_rows = nil;
    id<MTLComputePipelineState> pso_mtp_concat = nil;
    id<MTLComputePipelineState> pso_shortlist_k1 = nil;

    // Zero-copy mmap weights
    int fd = -1;
    void* mapped = nullptr;
    size_t mapped_len = 0;
    id<MTLBuffer> wbuf = nil;

    QgbConfig cfg{};
    QgbTensorEntry embed_tokens{};
    QgbTensorEntry final_norm{};
    std::vector<LayerWeights> layers;
    MtpWeights mtp{};

    uint32_t max_seq = 8192;
    uint32_t max_batch = 256;
    uint32_t past_len = 0;
    uint32_t rs_pend = 0;       // uncommitted DeltaNet/conv tokens from last verify step
    uint32_t mtp_past_len = 0;

    // Recurrent & KV state buffers (24 DeltaNet, 8 Full Attn, 1 MTP Full Attn)
    std::vector<id<MTLBuffer>> conv_hists;   // 24 x [3 + kMaxPend, 8192] F32
    std::vector<id<MTLBuffer>> ssm_states;   // 24 x [32, 128, 128] F32
    // Double-buffered pending replay inputs (read from prev_idx, write new to cur_idx -> zero race!)
    std::vector<id<MTLBuffer>> pend_K[2], pend_V[2], pend_G[2], pend_B[2];
    int pend_slot = 0;

    std::vector<id<MTLBuffer>> k_caches;     // 8 x [4, max_seq, 256] F16
    std::vector<id<MTLBuffer>> v_caches;     // 8 x [4, max_seq, 256] F16
    id<MTLBuffer> mtp_k_cache = nil;         // [4, max_seq, 256] F16
    id<MTLBuffer> mtp_v_cache = nil;         // [4, max_seq, 256] F16
    std::vector<int> layer_to_sub_idx;

    // Scratch buffers
    id<MTLBuffer> buf_ids = nil;
    id<MTLBuffer> buf_x = nil;         // [max_batch, D] F32
    id<MTLBuffer> buf_x_h16 = nil;     // [max_batch, D] F16
    id<MTLBuffer> buf_h_norm = nil;    // [max_batch, D] F32 (post-final-norm trunk hidden states for MTP!)
    id<MTLBuffer> buf_mtp_in = nil;    // [max_batch, 2*D] F16 (concat [e_norm, h_norm])
    id<MTLBuffer> buf_mtp_x = nil;     // [max_batch, D] F32
    id<MTLBuffer> buf_mtp_h = nil;     // [2, D] F32 (ping-pong chained MTP hidden state)
    id<MTLBuffer> buf_proj = nil;      // [max_batch, 18432] F32
    id<MTLBuffer> buf_Q = nil;         // [max_batch, 4096] F32
    id<MTLBuffer> buf_K = nil;         // [max_batch, 2048] F32
    id<MTLBuffer> buf_V = nil;         // [max_batch, 4096] F32
    id<MTLBuffer> buf_G = nil;         // [max_batch, 32] F32
    id<MTLBuffer> buf_B = nil;         // [max_batch, 32] F32
    id<MTLBuffer> buf_O = nil;         // [max_batch, 4096] F32
    id<MTLBuffer> buf_mid_h16 = nil;   // [max_batch, 9216] F16
    id<MTLBuffer> buf_gate_h16 = nil;  // [max_batch, 4096] F16
    id<MTLBuffer> buf_logits = nil;    // [8, vocab_size] F32
    id<MTLBuffer> buf_short_logits = nil; // [65568] F32
    id<MTLBuffer> buf_arg_val = nil;   // [8, 256] F32
    id<MTLBuffer> buf_arg_idx = nil;   // [8, 256] U32

    // Split-KV scratch (for T <= 8 decode/verify)
    id<MTLBuffer> buf_skv_m = nil;     // [8, 16, 32] F32
    id<MTLBuffer> buf_skv_l = nil;     // [8, 16, 32] F32
    id<MTLBuffer> buf_skv_o = nil;     // [8, 16, 32, 256] F32

    // Chunkwise WY scratch
    id<MTLBuffer> buf_wy_W = nil;
    id<MTLBuffer> buf_wy_U = nil;
    id<MTLBuffer> buf_wy_L = nil;
    id<MTLBuffer> buf_wy_Gam = nil;

    // Last trunk post-final-norm hidden state [D] (for MTP step 0)
    id<MTLBuffer> buf_last_h = nil;

    // Lightweight Pre-<think> Recurrent Prefix Checkpoints (~49.1 MiB each; KV trims in O(1)!)
    struct RecurrentCheckpoint {
        std::vector<int32_t> tokens;
        uint32_t past_len = 0;
        uint32_t mtp_past_len = 0;
        std::vector<float> last_h;
        int32_t next_tok = -1;
        std::vector<std::vector<float>> conv3; // 24 x (3 * 8192)
        std::vector<std::vector<float>> ssm;   // 24 x (32 * 128 * 128)
    };
    std::vector<int32_t> live_tokens;
    int32_t live_next_tok = -1;
    std::vector<RecurrentCheckpoint> checkpoints;
    static constexpr size_t kMaxCheckpoints = 2;

    ~QgbEngine() {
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
        max_seq = max_seq_in;
        max_batch = max_batch_in;

        device = MTLCreateSystemDefaultDevice();
        if (!device) return false;
        queue = [device newCommandQueue];

        std::ifstream sf(shader_path);
        if (!sf) { std::fprintf(stderr, "error: cannot open %s\n", shader_path.c_str()); return false; }
        std::string msl_src((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
        auto tc0 = std::chrono::steady_clock::now();
        lib = [device newLibraryWithSource:@(msl_src.c_str()) options:opts error:&err];
        auto tc1 = std::chrono::steady_clock::now();
        if (!lib) { std::fprintf(stderr, "MSL compile error:\n%s\n", err.localizedDescription.UTF8String); return false; }
        std::printf("[qgb] Compiled qwen35.metal in %.1f ms\n",
                    std::chrono::duration<double, std::milli>(tc1 - tc0).count());

        pso_embed        = make_pso("embed_lookup_q4");
        pso_rmsnorm      = make_pso("rmsnorm_f32_to_f16");
        pso_gemv_k1      = make_pso("q4_g64_split_gemv_k1");
        pso_reg_mma      = make_pso("q4_g64_split_reg_mma");
        pso_gemm_prefill = make_pso("q4_g64_split_gemm_prefill");
        pso_conv1d_rep   = make_pso("deltanet_conv1d_replay");
        pso_qk_l2        = make_pso("deltanet_qk_l2norm");
        pso_gates        = make_pso("deltanet_gates_f32");
        pso_gdn_seq      = make_pso("gdn_seq_f32");
        pso_gdn_rep      = make_pso("gdn_step_replay_f32");
        pso_gdn_wy_prep  = make_pso("gdn_wy_prep_mma_c32");
        pso_gdn_wy_rec   = make_pso("gdn_wy_recur_h16_c32");
        pso_gated_norm   = make_pso("deltanet_gated_norm_f16");
        pso_attn_prep_q  = make_pso("attn_prep_q_rope");
        pso_attn_prep_kv = make_pso("attn_prep_kv_rope");
        pso_attn_gqa     = make_pso("attn_gqa_f16_gated");
        pso_fa_prefill   = make_pso("flash_attn_prefill_gqa_f16");
        pso_splitkv_1    = make_pso("attn_gqa_splitkv_stage1");
        pso_splitkv_2    = make_pso("attn_gqa_splitkv_reduce");
        pso_swiglu       = make_pso("swiglu_f32_to_f16");
        pso_argmax1      = make_pso("argmax_f32_stage1");
        pso_argmax_rows  = make_pso("argmax_f32_rows_stage1");
        pso_mtp_concat   = make_pso("mtp_pre_fc_concat_f16");
        pso_shortlist_k1 = make_pso("q4_g64_split_shortlist_k1");

        auto tl0 = std::chrono::steady_clock::now();
        fd = open(qgb_path.c_str(), O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "error: cannot open %s\n", qgb_path.c_str()); return false; }
        struct stat st{};
        fstat(fd, &st);
        size_t page_sz = (size_t)getpagesize();
        mapped_len = ((size_t)st.st_size + page_sz - 1) & ~(page_sz - 1);
        mapped = mmap(nullptr, mapped_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) return false;
        madvise(mapped, mapped_len, MADV_WILLNEED);

        wbuf = [device newBufferWithBytesNoCopy:mapped length:mapped_len
                                        options:MTLResourceStorageModeShared deallocator:nil];
        if (!wbuf) return false;

        const QgbHeader* hdr = reinterpret_cast<const QgbHeader*>(mapped);
        if (hdr->magic != kQgbMagic || hdr->version != kQgbVersion) return false;
        cfg = hdr->cfg;
        const QgbTensorEntry* entries = reinterpret_cast<const QgbTensorEntry*>(
            reinterpret_cast<const uint8_t*>(mapped) + sizeof(QgbHeader));

        std::unordered_map<std::string, QgbTensorEntry> tmap;
        for (uint32_t i = 0; i < hdr->num_tensors; ++i) tmap[std::string(entries[i].name)] = entries[i];

        auto must_get = [&](const std::string& k) -> QgbTensorEntry {
            auto it = tmap.find(k);
            if (it == tmap.end()) { std::fprintf(stderr, "missing tensor %s\n", k.c_str()); std::exit(1); }
            return it->second;
        };

        embed_tokens = must_get("embed_tokens");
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

        k_caches.resize(fa_idx);
        v_caches.resize(fa_idx);
        size_t kv_bytes = (size_t)cfg.num_key_value_heads * max_seq * cfg.head_dim * sizeof(uint16_t);
        for (int i = 0; i < fa_idx; ++i) {
            k_caches[i] = mkbuf(kv_bytes);
            v_caches[i] = mkbuf(kv_bytes);
        }
        if (mtp.loaded) {
            mtp_k_cache = mkbuf(kv_bytes);
            mtp_v_cache = mkbuf(kv_bytes);
        }

        uint32_t D = cfg.hidden_size;
        uint32_t max_proj = std::max<uint32_t>({2 * cfg.intermediate_size, 12352, 10240});
        buf_ids      = mkbuf((size_t)max_batch * sizeof(int32_t));
        buf_x        = mkbuf((size_t)max_batch * D * sizeof(float));
        buf_x_h16    = mkbuf((size_t)max_batch * D * sizeof(uint16_t));
        buf_h_norm   = mkbuf((size_t)max_batch * D * sizeof(float));
        buf_mtp_in   = mkbuf((size_t)max_batch * 2 * D * sizeof(uint16_t));
        buf_mtp_x    = mkbuf((size_t)max_batch * D * sizeof(float));
        buf_mtp_h    = mkbuf(2ULL * D * sizeof(float));
        buf_last_h   = mkbuf((size_t)D * sizeof(float));
        buf_proj     = mkbuf((size_t)max_batch * max_proj * sizeof(float));
        buf_Q        = mkbuf((size_t)max_batch * 4096 * sizeof(float));
        buf_K        = mkbuf((size_t)max_batch * 2048 * sizeof(float));
        buf_V        = mkbuf((size_t)max_batch * 4096 * sizeof(float));
        buf_G        = mkbuf((size_t)max_batch * 32 * sizeof(float));
        buf_B        = mkbuf((size_t)max_batch * 32 * sizeof(float));
        buf_O        = mkbuf((size_t)max_batch * 4096 * sizeof(float));
        buf_mid_h16  = mkbuf((size_t)max_batch * cfg.intermediate_size * sizeof(uint16_t));
        buf_gate_h16 = mkbuf((size_t)max_batch * 4096 * sizeof(uint16_t));
        buf_logits   = mkbuf(8ULL * cfg.vocab_size * sizeof(float));
        buf_short_logits = mkbuf(65568ULL * sizeof(float));
        buf_arg_val  = mkbuf(8ULL * 256 * sizeof(float));
        buf_arg_idx  = mkbuf(8ULL * 256 * sizeof(uint32_t));

        buf_skv_m = mkbuf(8ULL * 16 * kSplitKvSplits * sizeof(float));
        buf_skv_l = mkbuf(8ULL * 16 * kSplitKvSplits * sizeof(float));
        buf_skv_o = mkbuf(8ULL * 16 * kSplitKvSplits * 256 * sizeof(float));

        uint32_t max_chunks = std::max<uint32_t>(1, max_batch / 32);
        buf_wy_W   = mkbuf((size_t)max_chunks * 32 * 32 * 128 * sizeof(uint16_t));
        buf_wy_U   = mkbuf((size_t)max_chunks * 32 * 32 * 128 * sizeof(uint16_t));
        buf_wy_L   = mkbuf((size_t)max_chunks * 32 * 32 * 32  * sizeof(uint16_t));
        buf_wy_Gam = mkbuf((size_t)max_chunks * 32 * 32       * sizeof(float));

        reset_state();
        auto tl1 = std::chrono::steady_clock::now();
        std::printf("[qgb] Loaded %s (%.2f GiB, mtp=%s) in %.1f ms | GPU alloc: %.1f MiB\n",
                    qgb_path.c_str(), double(st.st_size) / (1024.0 * 1024.0 * 1024.0),
                    mtp.loaded ? "YES" : "no",
                    std::chrono::duration<double, std::milli>(tl1 - tl0).count(),
                    double(device.currentAllocatedSize) / (1024.0 * 1024.0));
        return true;
    }

    void reset_state() {
        past_len = 0;
        rs_pend = 0;
        mtp_past_len = 0;
        pend_slot = 0;
        live_tokens.clear();
        live_next_tok = -1;
        for (auto& b : conv_hists) std::memset(b.contents, 0, b.length);
        for (auto& b : ssm_states) std::memset(b.contents, 0, b.length);
    }

    // Flush any pending rs_pend tokens into committed S and conv_hist[0..2] (before checkpointing or ending a turn!)
    void flush_pending() {
        if (rs_pend == 0) return;
        // Run a tiny 0-token replay commit? Even cleaner: replay rs_pend into S and shift conv_hist[n_rep..n_rep+2] -> [0..2]
        // via a 1-dispatch Metal replay with T=0! Wait: our gdn_step_replay_f32 & deltanet_conv1d_replay both support T=0!
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            if (layers[i].is_full) continue;
            int sub = layer_to_sub_idx[i];
            ConvReplayParams cp{0, 8192, 12352, rs_pend, 0};
            [enc setComputePipelineState:pso_conv1d_rep];
            [enc setBuffer:buf_proj offset:0 atIndex:0];
            [enc setBuffer:wbuf offset:layers[i].conv1d.offset atIndex:1];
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
            [enc dispatchThreadgroups:MTLSizeMake(32, cfg.linear_num_value_heads, 1)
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
        std::memcpy(ck.last_h.data(), buf_last_h.contents, cfg.hidden_size * sizeof(float));
        ck.conv3.resize(conv_hists.size());
        ck.ssm.resize(ssm_states.size());
        for (size_t i = 0; i < conv_hists.size(); ++i) {
            ck.conv3[i].resize(3 * 8192);
            std::memcpy(ck.conv3[i].data(), conv_hists[i].contents, 3 * 8192 * sizeof(float));
            ck.ssm[i].resize(32 * 128 * 128);
            std::memcpy(ck.ssm[i].data(), ssm_states[i].contents, 32 * 128 * 128 * sizeof(float));
        }
        // Replace existing checkpoint of identical length or keep up to kMaxCheckpoints (preferring longest!)
        for (auto& old : checkpoints) {
            if (old.tokens == ck.tokens) { old = std::move(ck); return; }
        }
        if (checkpoints.size() >= kMaxCheckpoints) {
            checkpoints.erase(checkpoints.begin());
        }
        checkpoints.push_back(std::move(ck));
    }

    void restore_checkpoint(const RecurrentCheckpoint& ck) {
        live_tokens = ck.tokens;
        past_len = ck.past_len;
        mtp_past_len = ck.mtp_past_len;
        live_next_tok = ck.next_tok;
        rs_pend = 0;
        pend_slot = 0;
        std::memcpy(buf_last_h.contents, ck.last_h.data(), cfg.hidden_size * sizeof(float));
        for (size_t i = 0; i < conv_hists.size(); ++i) {
            std::memcpy(conv_hists[i].contents, ck.conv3[i].data(), 3 * 8192 * sizeof(float));
            std::memcpy(ssm_states[i].contents, ck.ssm[i].data(), 32 * 128 * 128 * sizeof(float));
        }
    }

    static size_t lcp_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        size_t n = std::min(a.size(), b.size());
        size_t i = 0;
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }

    // Smart prefix-preserving prefill:
    //   1. Checks live_tokens (zero-copy append if exact prefix!) and saved checkpoints (1 ms restore!).
    //   2. Automatically checkpoints right before trailing `<think>` (248068) so next user turn
    //      after Qwen3.5's chat_template thinking-strip gets an instant ~95%+ prefix hit!
    int32_t prefill_cached(const std::vector<int32_t>& prompt, bool enable_cache,
                           size_t* out_cache_hit, double* out_pp_ms) {
        flush_pending();
        size_t hit = 0;
        if (enable_cache) {
            // Check exact live append first (highest priority, 0 ms copy)
            size_t live_lcp = lcp_len(live_tokens, prompt);
            bool can_use_live = (live_lcp == live_tokens.size() && live_lcp > 0 && live_lcp < prompt.size());

            // Check checkpoints for best exact-prefix match (ckpt.tokens must be a prefix of prompt!)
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
            checkpoints.clear();
            hit = 0;
        }

        if (out_cache_hit) *out_cache_hit = hit;

        // Detect trailing `<think>` (248068) within last 8 tokens so we split & checkpoint right BEFORE it!
        size_t split_at = prompt.size();
        if (enable_cache && prompt.size() > hit + 16) {
            size_t scan_lo = (prompt.size() > 8) ? (prompt.size() - 8) : hit;
            for (size_t j = prompt.size(); j > scan_lo; --j) {
                if (prompt[j - 1] == 248068) { // <think>
                    if (j - 1 > hit) split_at = j - 1;
                    break;
                }
            }
        }

        double total_ms = 0.0;
        int32_t next_tok = -1;
        auto feed_span = [&](size_t s_beg, size_t s_end, bool need_logit) {
            if (s_beg >= s_end) return;
            std::vector<int32_t> argmax;
            uint32_t D = cfg.hidden_size;
            std::vector<float> prev_h;
            if (mtp.loaded && past_len > 0) {
                prev_h.resize(D);
                std::memcpy(prev_h.data(), buf_last_h.contents, D * sizeof(float));
            }
            size_t pos = s_beg;
            while (pos < s_end) {
                uint32_t chunk = (uint32_t)std::min<size_t>(max_batch, s_end - pos);
                bool is_last = (pos + chunk == s_end);
                double ms = 0.0;
                forward_trunk(prompt.data() + pos, chunk, false, false, need_logit && is_last, argmax, &ms);
                total_ms += ms;
                if (mtp.loaded) {
                    const float* h_chunk = static_cast<const float*>(buf_h_norm.contents);
                    if (!prev_h.empty()) {
                        double mms = 0.0;
                        forward_mtp_step(&prompt[pos], prev_h.data(), 1, false, 0, nullptr, &mms);
                        total_ms += mms;
                    }
                    if (chunk > 1) {
                        double mms = 0.0;
                        forward_mtp_step(prompt.data() + pos + 1, h_chunk, chunk - 1, false, 0, nullptr, &mms);
                        total_ms += mms;
                    }
                    prev_h.assign(h_chunk + (size_t)(chunk - 1) * D, h_chunk + (size_t)chunk * D);
                }
                pos += chunk;
            }
            if (mtp.loaded && !prev_h.empty()) {
                std::memcpy(buf_last_h.contents, prev_h.data(), D * sizeof(float));
            }
            live_tokens.insert(live_tokens.end(), prompt.begin() + s_beg, prompt.begin() + s_end);
            if (need_logit && !argmax.empty()) {
                next_tok = argmax[0];
                live_next_tok = next_tok;
            }
        };

        if (split_at < prompt.size()) {
            feed_span(hit, split_at, false);
            save_checkpoint(); // ~49 MiB pre-<think> checkpoint!
            feed_span(split_at, prompt.size(), true);
        } else {
            feed_span(hit, prompt.size(), true);
        }

        if (out_pp_ms) *out_pp_ms = total_ms;
        return next_tok;
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc, const QgbTensorEntry& w,
                       id<MTLBuffer> x_h16, size_t x_off,
                       id<MTLBuffer> y_f32, size_t y_off,
                       id<MTLBuffer> res_f32, size_t res_off,
                       uint32_t M, bool add_res) {
        LinearParams lp{w.shape[0], w.shape[1], M, add_res ? 1u : 0u};
        if (M == 1) {
            [enc setComputePipelineState:pso_gemv_k1];
            [enc setBuffer:wbuf offset:w.offset atIndex:0];
            [enc setBuffer:wbuf offset:w.sb_offset atIndex:1];
            [enc setBuffer:x_h16 offset:x_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_off atIndex:3];
            [enc setBuffer:(res_f32 ? res_f32 : y_f32) offset:(res_f32 ? res_off : y_off) atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.shape[0] + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (M <= 16) {
            [enc setComputePipelineState:pso_reg_mma];
            [enc setBuffer:wbuf offset:w.offset atIndex:0];
            [enc setBuffer:wbuf offset:w.sb_offset atIndex:1];
            [enc setBuffer:x_h16 offset:x_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_off atIndex:3];
            [enc setBuffer:(res_f32 ? res_f32 : y_f32) offset:(res_f32 ? res_off : y_off) atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.shape[0] + 15) / 16, (M + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Tiled 32x64x32 hardware MMA prefill GEMM (4x-8x less weight traffic!)
            [enc setComputePipelineState:pso_gemm_prefill];
            [enc setBuffer:wbuf offset:w.offset atIndex:0];
            [enc setBuffer:wbuf offset:w.sb_offset atIndex:1];
            [enc setBuffer:x_h16 offset:x_off atIndex:2];
            [enc setBuffer:y_f32 offset:y_off atIndex:3];
            [enc setBuffer:(res_f32 ? res_f32 : y_f32) offset:(res_f32 ? res_off : y_off) atIndex:4];
            [enc setBytes:&lp length:sizeof(lp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.shape[0] + 63) / 64, (M + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }
    }

    void encode_full_attn(id<MTLComputeCommandEncoder> enc,
                          const QgbTensorEntry& qkv_proj, const QgbTensorEntry& q_norm,
                          const QgbTensorEntry& k_norm, const QgbTensorEntry& o_proj,
                          id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                          id<MTLBuffer> x_f32, id<MTLBuffer> x_h16,
                          uint32_t T, uint32_t cur_past) {
        encode_linear(enc, qkv_proj, x_h16, 0, buf_proj, 0, nil, 0, T, false);

        AttnPrepParams ap{
            T, cur_past, max_seq,
            cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.head_dim, cfg.rotary_dim,
            cfg.rms_norm_eps, cfg.rope_theta
        };
        [enc setComputePipelineState:pso_attn_prep_q];
        [enc setBuffer:buf_proj offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:q_norm.offset atIndex:1];
        [enc setBuffer:buf_Q offset:0 atIndex:2];
        [enc setBuffer:buf_gate_h16 offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:pso_attn_prep_kv];
        [enc setBuffer:buf_proj offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:k_norm.offset atIndex:1];
        [enc setBuffer:k_cache offset:0 atIndex:2];
        [enc setBuffer:v_cache offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.num_key_value_heads, T, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        // Use Split-KV GQA FlashDecoding for decode/verify (T <= 8 && context >= 64)!
        if (T <= 8 && (cur_past + T) >= 64) {
            SplitKvParams sp{
                T, cur_past, max_seq,
                cfg.num_attention_heads, cfg.num_key_value_heads,
                cfg.head_dim, kSplitKvSplits, 1.0f / std::sqrt(float(cfg.head_dim))
            };
            [enc setComputePipelineState:pso_splitkv_1];
            [enc setBuffer:buf_Q offset:0 atIndex:0];
            [enc setBuffer:k_cache offset:0 atIndex:1];
            [enc setBuffer:v_cache offset:0 atIndex:2];
            [enc setBuffer:buf_skv_m offset:0 atIndex:3];
            [enc setBuffer:buf_skv_l offset:0 atIndex:4];
            [enc setBuffer:buf_skv_o offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.num_key_value_heads, kSplitKvSplits, T)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [enc setComputePipelineState:pso_splitkv_2];
            [enc setBuffer:buf_gate_h16 offset:0 atIndex:0];
            [enc setBuffer:buf_skv_m offset:0 atIndex:1];
            [enc setBuffer:buf_skv_l offset:0 atIndex:2];
            [enc setBuffer:buf_skv_o offset:0 atIndex:3];
            [enc setBuffer:buf_mid_h16 offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (T >= 16) {
            // Tiled FlashAttention-2 Prefill MMA (BQ=16, BKV=32, 16x less KV DRAM traffic!)
            AttnGqaParams gp{
                T, cur_past, max_seq,
                cfg.num_attention_heads, cfg.num_key_value_heads,
                cfg.head_dim, 1.0f / std::sqrt(float(cfg.head_dim))
            };
            [enc setComputePipelineState:pso_fa_prefill];
            [enc setBuffer:buf_Q offset:0 atIndex:0];
            [enc setBuffer:buf_gate_h16 offset:0 atIndex:1];
            [enc setBuffer:k_cache offset:0 atIndex:2];
            [enc setBuffer:v_cache offset:0 atIndex:3];
            [enc setBuffer:buf_mid_h16 offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((T + 15) / 16, cfg.num_attention_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        } else {
            AttnGqaParams gp{
                T, cur_past, max_seq,
                cfg.num_attention_heads, cfg.num_key_value_heads,
                cfg.head_dim, 1.0f / std::sqrt(float(cfg.head_dim))
            };
            [enc setComputePipelineState:pso_attn_gqa];
            [enc setBuffer:buf_Q offset:0 atIndex:0];
            [enc setBuffer:buf_gate_h16 offset:0 atIndex:1];
            [enc setBuffer:k_cache offset:0 atIndex:2];
            [enc setBuffer:v_cache offset:0 atIndex:3];
            [enc setBuffer:buf_mid_h16 offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cfg.num_attention_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        encode_linear(enc, o_proj, buf_mid_h16, 0, x_f32, 0, x_f32, 0, T, true);
    }

    // Core trunk forward pass:
    //   keep=false: commits all T tokens into S and conv_hist[0..2]; advances past_len += T, rs_pend = 0.
    //   keep=true (speculative verify, T <= 8): replays rs_pend from prev pend_slot, flushes committed S,
    //     stashes T new tokens in next pend_slot, computes logits for ALL T tokens!
    //     Caller inspects argmax[0..T-1], decides accepted count, and updates past_len & rs_pend!
    void forward_trunk(const int32_t* tokens, uint32_t T, bool keep, bool all_logits,
                       bool last_logit, std::vector<int32_t>& out_argmax,
                       double* out_gpu_ms = nullptr) {
        std::memcpy(buf_ids.contents, tokens, T * sizeof(int32_t));
        uint32_t D = cfg.hidden_size;
        uint32_t inter = cfg.intermediate_size;
        int prev_slot = pend_slot;
        int next_slot = keep ? (1 - pend_slot) : pend_slot;

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Embed lookup -> buf_x [T, D] F32
        {
            EmbedParams ep{T, D, D / 32, D / 64};
            [enc setComputePipelineState:pso_embed];
            [enc setBuffer:wbuf offset:embed_tokens.offset atIndex:0];
            [enc setBuffer:wbuf offset:embed_tokens.sb_offset atIndex:1];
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
                [enc setBuffer:wbuf offset:L.input_norm.offset atIndex:2];
                [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (!L.is_full) {
                encode_linear(enc, L.qkvzba_proj, buf_x_h16, 0, buf_proj, 0, nil, 0, T, false);

                // If keep==true, write post-conv K/V and G/B directly into pend_*[next_slot][sub] (zero extra copy!)
                id<MTLBuffer> dst_K = keep ? pend_K[next_slot][sub] : buf_K;
                id<MTLBuffer> dst_V = keep ? pend_V[next_slot][sub] : buf_V;
                id<MTLBuffer> dst_G = keep ? pend_G[next_slot][sub] : buf_G;
                id<MTLBuffer> dst_B = keep ? pend_B[next_slot][sub] : buf_B;

                {
                    ConvReplayParams cp{T, 8192, 12352, rs_pend, keep ? 1u : 0u};
                    [enc setComputePipelineState:pso_conv1d_rep];
                    [enc setBuffer:buf_proj offset:0 atIndex:0];
                    [enc setBuffer:wbuf offset:L.conv1d.offset atIndex:1];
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
                    [enc setBuffer:wbuf offset:L.A_log.offset atIndex:1];
                    [enc setBuffer:wbuf offset:L.dt_bias.offset atIndex:2];
                    [enc setBuffer:dst_G offset:0 atIndex:3];
                    [enc setBuffer:dst_B offset:0 atIndex:4];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(cfg.linear_num_value_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                // Recurrence
                if (!keep && rs_pend == 0 && T >= 64) {
                    uint32_t T_wy = T & ~31u;
                    uint32_t T_rem = T - T_wy;
                    GdnParams gdn_p{T_wy, cfg.linear_num_key_heads, cfg.linear_num_value_heads};
                    [enc setComputePipelineState:pso_gdn_wy_prep];
                    [enc setBuffer:buf_Q offset:0 atIndex:0];
                    [enc setBuffer:dst_K offset:0 atIndex:1];
                    [enc setBuffer:dst_V offset:0 atIndex:2];
                    [enc setBuffer:dst_G offset:0 atIndex:3];
                    [enc setBuffer:dst_B offset:0 atIndex:4];
                    [enc setBuffer:buf_wy_W offset:0 atIndex:5];
                    [enc setBuffer:buf_wy_U offset:0 atIndex:6];
                    [enc setBuffer:buf_wy_L offset:0 atIndex:7];
                    [enc setBuffer:buf_wy_Gam offset:0 atIndex:8];
                    [enc setBytes:&gdn_p length:sizeof(gdn_p) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(T_wy / 32, cfg.linear_num_value_heads, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                    [enc setComputePipelineState:pso_gdn_wy_rec];
                    [enc setBuffer:buf_Q offset:0 atIndex:0];
                    [enc setBuffer:dst_K offset:0 atIndex:1];
                    [enc setBuffer:buf_wy_W offset:0 atIndex:2];
                    [enc setBuffer:buf_wy_U offset:0 atIndex:3];
                    [enc setBuffer:buf_wy_L offset:0 atIndex:4];
                    [enc setBuffer:buf_wy_Gam offset:0 atIndex:5];
                    [enc setBuffer:ssm_states[sub] offset:0 atIndex:6];
                    [enc setBuffer:buf_O offset:0 atIndex:7];
                    [enc setBytes:&gdn_p length:sizeof(gdn_p) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(8, cfg.linear_num_value_heads, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                    if (T_rem > 0) {
                        GdnParams tp{T_rem, cfg.linear_num_key_heads, cfg.linear_num_value_heads};
                        [enc setComputePipelineState:pso_gdn_seq];
                        [enc setBuffer:buf_Q offset:(size_t)T_wy * 2048 * 4 atIndex:0];
                        [enc setBuffer:dst_K offset:(size_t)T_wy * 2048 * 4 atIndex:1];
                        [enc setBuffer:dst_V offset:(size_t)T_wy * 4096 * 4 atIndex:2];
                        [enc setBuffer:dst_G offset:(size_t)T_wy * 32 * 4 atIndex:3];
                        [enc setBuffer:dst_B offset:(size_t)T_wy * 32 * 4 atIndex:4];
                        [enc setBuffer:ssm_states[sub] offset:0 atIndex:5];
                        [enc setBuffer:buf_O offset:(size_t)T_wy * 4096 * 4 atIndex:6];
                        [enc setBytes:&tp length:sizeof(tp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(32, cfg.linear_num_value_heads, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                } else {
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
                    [enc dispatchThreadgroups:MTLSizeMake(32, cfg.linear_num_value_heads, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }

                {
                    GatedNormParams gn{T, cfg.linear_num_value_heads, 12352, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_gated_norm];
                    [enc setBuffer:buf_O offset:0 atIndex:0];
                    [enc setBuffer:buf_proj offset:0 atIndex:1];
                    [enc setBuffer:wbuf offset:L.gdn_norm.offset atIndex:2];
                    [enc setBuffer:buf_mid_h16 offset:0 atIndex:3];
                    [enc setBytes:&gn length:sizeof(gn) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg.linear_num_value_heads, T, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                encode_linear(enc, L.out_proj, buf_mid_h16, 0, buf_x, 0, buf_x, 0, T, true);
            } else {
                encode_full_attn(enc, L.qkv_proj, L.q_norm, L.k_norm, L.o_proj,
                                 k_caches[sub], v_caches[sub], buf_x, buf_x_h16, T, past_len);
            }

            // Post-attention RMSNorm + SwiGLU MLP
            {
                RmsNormParams rp{T, D, cfg.rms_norm_eps, 0};
                [enc setComputePipelineState:pso_rmsnorm];
                [enc setBuffer:buf_x offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                [enc setBuffer:wbuf offset:L.post_norm.offset atIndex:2];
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

        // 3. Final RMSNorm (compute for ALL T if mtp.loaded or all_logits, else only last token!)
        uint32_t n_logits = 0;
        if (all_logits || mtp.loaded) {
            RmsNormParams rp{T, D, cfg.rms_norm_eps, 0};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:wbuf offset:final_norm.offset atIndex:2];
            [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (all_logits) {
                n_logits = T;
                encode_linear(enc, embed_tokens, buf_x_h16, 0, buf_logits, 0, nil, 0, T, false);
            } else if (last_logit) {
                n_logits = 1;
                encode_linear(enc, embed_tokens, buf_x_h16, (size_t)(T - 1) * D * 2,
                              buf_logits, 0, nil, 0, 1, false);
            }
        } else if (last_logit) {
            n_logits = 1;
            size_t last_off = (size_t)(T - 1) * D * sizeof(float);
            RmsNormParams rp{1, D, cfg.rms_norm_eps, 0};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:buf_x offset:last_off atIndex:0];
            [enc setBuffer:buf_x offset:last_off atIndex:1];
            [enc setBuffer:wbuf offset:final_norm.offset atIndex:2];
            [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_linear(enc, embed_tokens, buf_x_h16, 0, buf_logits, 0, nil, 0, 1, false);
        }

        if (n_logits > 0) {
            uint32_t V = cfg.vocab_size;
            [enc setComputePipelineState:pso_argmax_rows];
            [enc setBuffer:buf_logits offset:0 atIndex:0];
            [enc setBuffer:buf_arg_val offset:0 atIndex:1];
            [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
            [enc setBytes:&V length:sizeof(V) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256, n_logits, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

        // Convert post-final-norm half -> float in buf_h_norm when MTP is active!
        if (mtp.loaded) {
            const __fp16* src_h = static_cast<const __fp16*>(buf_x_h16.contents);
            float* dst_h = static_cast<float*>(buf_h_norm.contents);
            for (size_t idx = 0; idx < (size_t)T * D; ++idx) dst_h[idx] = (float)src_h[idx];
        }

        out_argmax.clear();
        if (n_logits > 0) {
            const float* pv = static_cast<const float*>(buf_arg_val.contents);
            const uint32_t* pi = static_cast<const uint32_t*>(buf_arg_idx.contents);
            out_argmax.resize(n_logits);
            for (uint32_t m = 0; m < n_logits; ++m) {
                float best_v = -INFINITY;
                uint32_t best_i = 0;
                for (int k = 0; k < 256; ++k) {
                    if (pv[m * 256 + k] > best_v) { best_v = pv[m * 256 + k]; best_i = pi[m * 256 + k]; }
                }
                out_argmax[m] = (int32_t)best_i;
            }
        }
    }

    // Run 1-layer Native MTP on T pairs (next_toks[0..T-1], h_inputs[0..T-1]) starting at mtp_past_len!
    // If emit_draft=true, runs zero-RAM shortlist LM head (n_short + 32 specials) on position T-1,
    // updates h_out (post-mtp.norm FP32 [D]) for chaining, and returns the drafted token ID!
    int32_t forward_mtp_step(const int32_t* next_toks, const float* h_inputs, uint32_t T,
                             bool emit_draft, uint32_t n_shortlist, float* h_out_last = nullptr,
                             double* out_gpu_ms = nullptr) {
        uint32_t D = cfg.hidden_size;
        uint32_t inter = cfg.intermediate_size;
        std::memcpy(buf_ids.contents, next_toks, T * sizeof(int32_t));
        std::memcpy(buf_mtp_x.contents, h_inputs, (size_t)T * D * sizeof(float));

        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Pre-FC zero-centered norms + concat [e_norm, h_norm] -> buf_mtp_in [T, 2*D] F16
        {
            MtpConcatParams mp{T, D, D / 32, D / 64, cfg.rms_norm_eps};
            [enc setComputePipelineState:pso_mtp_concat];
            [enc setBuffer:wbuf offset:embed_tokens.offset atIndex:0];
            [enc setBuffer:wbuf offset:embed_tokens.sb_offset atIndex:1];
            [enc setBuffer:buf_ids offset:0 atIndex:2];
            [enc setBuffer:buf_mtp_x offset:0 atIndex:3];
            [enc setBuffer:wbuf offset:mtp.pre_fc_norm_emb.offset atIndex:4];
            [enc setBuffer:wbuf offset:mtp.pre_fc_norm_hid.offset atIndex:5];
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
            [enc setBuffer:wbuf offset:mtp.input_norm.offset atIndex:2];
            [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_full_attn(enc, mtp.qkv_proj, mtp.q_norm, mtp.k_norm, mtp.o_proj,
                         mtp_k_cache, mtp_v_cache, buf_mtp_x, buf_x_h16, T, mtp_past_len);

        {
            RmsNormParams rp{T, D, cfg.rms_norm_eps, 0};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:buf_mtp_x offset:0 atIndex:0];
            [enc setBuffer:buf_mtp_x offset:0 atIndex:1];
            [enc setBuffer:wbuf offset:mtp.post_norm.offset atIndex:2];
            [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_linear(enc, mtp.gate_up_proj, buf_x_h16, 0, buf_proj, 0, nil, 0, T, false);
        {
            SwiGluParams sp{T, inter};
            [enc setComputePipelineState:pso_swiglu];
            [enc setBuffer:buf_proj offset:0 atIndex:0];
            [enc setBuffer:buf_mid_h16 offset:0 atIndex:1];
            [enc setBytes:&sp length:sizeof(sp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(inter, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        encode_linear(enc, mtp.down_proj, buf_mid_h16, 0, buf_mtp_x, 0, buf_mtp_x, 0, T, true);

        // 4. Final mtp.norm on last token -> buf_x_h16 [D] + Zero-RAM shortlist LM head + argmax!
        uint32_t spec_start = 248044;
        uint32_t spec_count = 32;
        uint32_t short_total = n_shortlist + spec_count;

        if (emit_draft) {
            size_t last_off = (size_t)(T - 1) * D * sizeof(float);
            RmsNormParams rp{1, D, cfg.rms_norm_eps, 0};
            [enc setComputePipelineState:pso_rmsnorm];
            [enc setBuffer:buf_mtp_x offset:last_off atIndex:0];
            [enc setBuffer:buf_mtp_x offset:last_off atIndex:1];
            [enc setBuffer:wbuf offset:mtp.final_norm.offset atIndex:2];
            [enc setBuffer:buf_x_h16 offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (n_shortlist > 0 && n_shortlist < cfg.vocab_size) {
                ShortlistParams slp{n_shortlist, spec_start, spec_count, D};
                [enc setComputePipelineState:pso_shortlist_k1];
                [enc setBuffer:wbuf offset:embed_tokens.offset atIndex:0];
                [enc setBuffer:wbuf offset:embed_tokens.sb_offset atIndex:1];
                [enc setBuffer:buf_x_h16 offset:0 atIndex:2];
                [enc setBuffer:buf_short_logits offset:0 atIndex:3];
                [enc setBytes:&slp length:sizeof(slp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((short_total + 3) / 4, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:pso_argmax1];
                [enc setBuffer:buf_short_logits offset:0 atIndex:0];
                [enc setBuffer:buf_arg_val offset:0 atIndex:1];
                [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
                [enc setBytes:&short_total length:sizeof(short_total) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_linear(enc, embed_tokens, buf_x_h16, 0, buf_logits, 0, nil, 0, 1, false);
                uint32_t V = cfg.vocab_size;
                [enc setComputePipelineState:pso_argmax1];
                [enc setBuffer:buf_logits offset:0 atIndex:0];
                [enc setBuffer:buf_arg_val offset:0 atIndex:1];
                [enc setBuffer:buf_arg_idx offset:0 atIndex:2];
                [enc setBytes:&V length:sizeof(V) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
        mtp_past_len += T;

        if (!emit_draft) return -1;

        if (h_out_last) {
            const __fp16* src_h = static_cast<const __fp16*>(buf_x_h16.contents);
            for (uint32_t d = 0; d < D; ++d) h_out_last[d] = (float)src_h[d];
        }

        const float* pv = static_cast<const float*>(buf_arg_val.contents);
        const uint32_t* pi = static_cast<const uint32_t*>(buf_arg_idx.contents);
        float best_v = -INFINITY;
        uint32_t best_i = 0;
        for (int k = 0; k < 256; ++k) {
            if (pv[k] > best_v) { best_v = pv[k]; best_i = pi[k]; }
        }
        if (n_shortlist > 0 && n_shortlist < cfg.vocab_size && best_i >= n_shortlist) {
            return (int32_t)(spec_start + (best_i - n_shortlist));
        }
        return (int32_t)best_i;
    }

    // Full prefill of prompt tokens (both trunk AND MTP 1-layer KV if mtp.loaded!)
    int32_t prefill(const std::vector<int32_t>& tokens, double* total_ms = nullptr) {
        double sum_ms = 0.0;
        std::vector<int32_t> argmax;
        size_t pos = 0;
        uint32_t D = cfg.hidden_size;
        std::vector<float> prev_chunk_last_h;

        while (pos < tokens.size()) {
            uint32_t chunk = (uint32_t)std::min<size_t>(max_batch, tokens.size() - pos);
            bool is_last = (pos + chunk == tokens.size());
            double ms = 0.0;
            forward_trunk(tokens.data() + pos, chunk, /*keep=*/false, /*all_logits=*/false,
                          /*last_logit=*/is_last, argmax, &ms);
            sum_ms += ms;

            // Feed MTP KV for positions [pos .. pos+chunk-1] shifted by 1 token:
            // At MTP pos p, inputs are (tokens[p+1], h_trunk[p]).
            if (mtp.loaded) {
                const float* h_chunk = static_cast<const float*>(buf_h_norm.contents);
                // If we have a boundary token from the end of the previous chunk:
                if (!prev_chunk_last_h.empty()) {
                    double mms = 0.0;
                    forward_mtp_step(&tokens[pos], prev_chunk_last_h.data(), 1, false, 0, nullptr, &mms);
                    sum_ms += mms;
                }
                if (chunk > 1) {
                    double mms = 0.0;
                    forward_mtp_step(tokens.data() + pos + 1, h_chunk, chunk - 1, false, 0, nullptr, &mms);
                    sum_ms += mms;
                }
                prev_chunk_last_h.assign(h_chunk + (size_t)(chunk - 1) * D, h_chunk + (size_t)chunk * D);
            }
            pos += chunk;
        }

        if (mtp.loaded && !prev_chunk_last_h.empty()) {
            std::memcpy(buf_last_h.contents, prev_chunk_last_h.data(), D * sizeof(float));
        }
        if (total_ms) *total_ms = sum_ms;
        return argmax.empty() ? -1 : argmax[0];
    }

    // Bounded zero-RAM n-gram lookup (finds most recent suffix match of length >= 4 in context+output!)
    static bool lookup_ngram_draft(const std::vector<int32_t>& hist, uint32_t max_k,
                                   std::vector<int32_t>& out_draft) {
        size_t n = hist.size();
        if (n < 8) return false;
        // Try suffix lengths 5, 4, 3 (most specific match first, searching backwards)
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
                    size_t avail = std::min<size_t>(max_k, n - (p + mlen) - 1);
                    if (avail >= 2) {
                        out_draft.assign(hist.begin() + p + mlen, hist.begin() + p + mlen + avail);
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Generate N tokens using Hybrid Adaptive Speculation:
    //   - Zero-cost bounded n-gram lookup (up to K=7) when copying code/XML/tool schemas
    //   - Native MTP (K=n_draft, 49K zero-RAM shortlist) on novel code/reasoning
    //   - Both share the EXACT same zero-copy rs_replay verifier!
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

    std::vector<int32_t> generate_spec_mtp(int32_t first_tok, uint32_t max_new,
                                           uint32_t n_draft, uint32_t n_shortlist,
                                           SpecStats& st, bool enable_ngram = true) {
        uint32_t D = cfg.hidden_size;
        std::vector<int32_t> out;
        out.reserve(max_new + 10);
        out.push_back(first_tok);
        if (max_new <= 1 || first_tok == 248046 || first_tok == 248044) return out;

        // History buffer for zero-cost n-gram lookup (live prompt + generated tokens)
        std::vector<int32_t> full_hist = live_tokens;
        full_hist.push_back(first_tok);

        int32_t cur_tok = first_tok;
        std::vector<float> h_buf(D);
        std::memcpy(h_buf.data(), buf_last_h.contents, D * sizeof(float));
        std::vector<float> h_chain(D);

        std::vector<int32_t> refresh_toks;
        std::vector<float> refresh_h;

        auto tw0 = std::chrono::steady_clock::now();
        std::vector<int32_t> verify_in(8);
        std::vector<int32_t> verify_out;
        std::vector<int32_t> ngram_buf;
        int ngram_cooldown = 0;

        while (out.size() < max_new) {
            uint32_t rem = (uint32_t)(max_new - out.size());
            uint32_t K = 0;
            std::vector<int32_t> drafts;
            bool used_ngram = false;

            // 1A. Try zero-cost bounded n-gram draft first (up to K=7 -> M=8 verify in same ~41ms!)
            if (enable_ngram && ngram_cooldown == 0 && rem >= 3 &&
                lookup_ngram_draft(full_hist, std::min<uint32_t>(7, rem), ngram_buf)) {
                drafts = ngram_buf;
                K = (uint32_t)drafts.size();
                used_ngram = true;
                st.ngram_steps++;
            } else {
                if (ngram_cooldown > 0) ngram_cooldown--;
                K = std::min<uint32_t>(n_draft, rem);
                if (K == 0) break;
                drafts.resize(K);

                // 1B. Native MTP draft (batches any pending accepted-token KV refresh!)
                refresh_toks.push_back(cur_tok);
                refresh_h.insert(refresh_h.end(), h_buf.begin(), h_buf.end());
                uint32_t n_ref = (uint32_t)refresh_toks.size();
                uint32_t mtp_base_after_ref = mtp_past_len + n_ref;

                double dms = 0.0;
                drafts[0] = forward_mtp_step(refresh_toks.data(), refresh_h.data(), n_ref,
                                             true, n_shortlist, h_chain.data(), &dms);
                st.draft_ms += dms;
                refresh_toks.clear();
                refresh_h.clear();

                for (uint32_t k = 1; k < K; ++k) {
                    double kms = 0.0;
                    drafts[k] = forward_mtp_step(&drafts[k - 1], h_chain.data(), 1,
                                                 true, n_shortlist, h_chain.data(), &kms);
                    st.draft_ms += kms;
                }
                mtp_past_len = mtp_base_after_ref;
            }

            // 2. Verify [cur_tok, drafts[0..K-1]] in ONE trunk pass with keep=true (zero-copy rs_replay!)
            verify_in[0] = cur_tok;
            for (uint32_t k = 0; k < K; ++k) verify_in[k + 1] = drafts[k];

            double vms = 0.0;
            forward_trunk(verify_in.data(), K + 1, /*keep=*/true, /*all_logits=*/true,
                          /*last_logit=*/false, verify_out, &vms);
            st.verify_ms += vms;
            st.verify_steps++;
            st.draft_total += K;

            // 3. Exact greedy verification & off-by-one commit boundary!
            uint32_t n_acc = 0;
            while (n_acc < K && verify_out[n_acc] == drafts[n_acc]) {
                out.push_back(drafts[n_acc]);
                full_hist.push_back(drafts[n_acc]);
                n_acc++;
            }
            st.draft_accepted += n_acc;

            // Adaptive throttle: if an n-gram guess accepted < 2 tokens, cool down for 3 steps so MTP takes over!
            if (used_ngram && n_acc < 2) {
                ngram_cooldown = 3;
            }

            int32_t next_tok = verify_out[n_acc];
            bool hit_eos = false;
            for (uint32_t a = 0; a < n_acc; ++a) {
                if (drafts[a] == 248046 || drafts[a] == 248044) hit_eos = true;
            }
            if (!hit_eos && out.size() < max_new) {
                out.push_back(next_tok);
                full_hist.push_back(next_tok);
                if (next_tok == 248046 || next_tok == 248044) hit_eos = true;
            }

            // Commit EXACTLY (1 + n_acc) tokens: [cur_tok, drafts[0..n_acc-1]]!
            past_len += (1 + n_acc);
            rs_pend = (1 + n_acc);
            live_tokens.push_back(cur_tok);
            for (uint32_t a = 0; a < n_acc; ++a) live_tokens.push_back(drafts[a]);

            // Keep MTP KV refresh queue exact even across n-gram steps!
            if (used_ngram) {
                // We skipped feeding (cur_tok, h_buf) into MTP, so push it into refresh_toks!
                refresh_toks.push_back(cur_tok);
                refresh_h.insert(refresh_h.end(), h_buf.begin(), h_buf.end());
            }
            const float* trunk_h = static_cast<const float*>(buf_h_norm.contents);
            for (uint32_t a = 0; a < n_acc; ++a) {
                refresh_toks.push_back(drafts[a]);
                refresh_h.insert(refresh_h.end(), trunk_h + (size_t)a * D, trunk_h + (size_t)(a + 1) * D);
            }
            std::memcpy(h_buf.data(), trunk_h + (size_t)n_acc * D, D * sizeof(float));
            cur_tok = next_tok;

            if (hit_eos) break;
        }

        // Flush final pending tokens + keep MTP KV aligned for seamless next-turn append!
        std::memcpy(buf_last_h.contents, h_buf.data(), D * sizeof(float));
        if (!refresh_toks.empty() && mtp.loaded) {
            // Keep refresh_toks chunked <= max_batch if long n-gram streak happened
            size_t rpos = 0;
            while (rpos < refresh_toks.size()) {
                uint32_t rc = (uint32_t)std::min<size_t>(max_batch, refresh_toks.size() - rpos);
                forward_mtp_step(refresh_toks.data() + rpos, refresh_h.data() + rpos * D, rc, false, 0);
                rpos += rc;
            }
        }
        flush_pending();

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
        uint32_t n_draft = 3;
        uint32_t n_shortlist = 49152;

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
                eng.forward_trunk(&prev, 1, false, false, true, am, &sms);
                ser_ms += sms;
                serial_out.push_back(am[0]);
                if (am[0] == 248046 || am[0] == 248044) break;
            }

            // 2. Speculative Native MTP (K=n_draft, shortlist=n_shortlist) + rs_replay!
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

            std::printf("\n=== QGB Speculative MTP + rs_replay Parity & Speedup (prompt=%zu, K=%u, shortlist=%u) ===\n",
                        prompt.size(), n_draft, n_shortlist);
            std::printf("Exact token match:  %zu / %zu (first_mismatch=%d)\n", exact, cmp_len, first_mismatch);
            std::printf("Serial M=1 decode:  %5.1f tok/s (%.2f ms/tok, pp=%.1f ms)\n",
                        ser_tps, ser_ms / (serial_out.size() - 1), pp_ser);
            std::printf("Spec MTP decode:    %5.1f tok/s (%.2f ms/tok, pp=%.1f ms) -> %.2fx speedup!\n",
                        spec_tps, st.wall_ms / std::max(1u, st.generated), pp_spec, spec_tps / ser_tps);
            std::printf("Draft acceptance:   %u / %u (%.1f%%) | mean_len=%.2f | draft_ms=%.1f verify_ms=%.1f\n",
                        st.draft_accepted, st.draft_total, acc_rate,
                        double(st.generated) / std::max(1u, st.verify_steps),
                        st.draft_ms, st.verify_ms);
            std::printf("GPU allocated:      %.1f MiB\n",
                        double(eng.device.currentAllocatedSize) / (1024.0 * 1024.0));
        } else if (mode == "serve-stdio") {
            // Simple line-based protocol for bench_qgb.py:
            //   Input line:  RUN <max_new> <cache_0_or_1> <n_draft> <shortlist> <n_tokens> <t0> <t1> ...
            //   Output line: OK <cache_hit> <eval_toks> <pp_ms> <gen_toks> <gen_ms> <acc> <draft_tot> <ngram_steps> <gpu_mb> <g0> <g1> ...
            std::string cmd;
            while (std::cin >> cmd) {
                if (cmd == "QUIT") break;
                if (cmd == "RESET") {
                    eng.reset_state();
                    eng.checkpoints.clear();
                    std::printf("RESET_OK\n");
                    std::fflush(stdout);
                    continue;
                }
                if (cmd == "RUN") {
                    uint32_t max_new = 128, use_cache = 0, kd = 4, sl = 49152, ntok = 0;
                    std::cin >> max_new >> use_cache >> kd >> sl >> ntok;
                    std::vector<int32_t> prompt(ntok);
                    for (uint32_t i = 0; i < ntok; ++i) std::cin >> prompt[i];

                    size_t cache_hit = 0;
                    double pp_ms = 0.0;
                    int32_t tok0 = eng.prefill_cached(prompt, use_cache != 0, &cache_hit, &pp_ms);
                    QgbEngine::SpecStats st{};
                    auto out = eng.generate_spec_mtp(tok0, max_new, kd, sl, st, true);

                    double gpu_mb = double(eng.device.currentAllocatedSize) / (1024.0 * 1024.0);
                    std::printf("OK %zu %zu %.2f %zu %.2f %u %u %u %.1f",
                                cache_hit, prompt.size() - cache_hit, pp_ms,
                                out.size(), st.wall_ms, st.draft_accepted, st.draft_total,
                                st.ngram_steps, gpu_mb);
                    for (int32_t t : out) std::printf(" %d", t);
                    std::printf("\n");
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
                eng.forward_trunk(&tok, 1, false, false, true, am, &sms);
                tok = am[0];
                dec_ms += sms;
            }
            std::printf("=== QGB Bench Split-KV (prefill=%u, decode=%u) ===\n", bench_prefill, bench_decode);
            std::printf("Prefill: %.1f ms (%.1f tok/s)\n", pp_ms, bench_prefill / (pp_ms * 1e-3));
            std::printf("Decode:  %.1f ms (%.2f ms/tok -> %.1f tok/s)\n",
                        dec_ms, dec_ms / bench_decode, bench_decode / (dec_ms * 1e-3));
            std::printf("GPU allocated: %.1f MiB\n",
                        double(eng.device.currentAllocatedSize) / (1024.0 * 1024.0));
        }
    }
    return 0;
}
