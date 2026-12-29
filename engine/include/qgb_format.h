#pragma once

#include <cstdint>

namespace qgb {

static constexpr uint32_t kQgbMagic = 0x31424751u; // "QGB1"
static constexpr uint32_t kQgbVersion = 1;
static constexpr uint32_t kQgbAlign = 64;

enum class TensorDtype : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_G64_SPLIT = 2, // Packed nibbles: each 32-weight block = 16B with byte j = (w[j], w[j+16])
};

struct QgbConfig {
    uint32_t vocab_size;              // 248320
    uint32_t hidden_size;             // 2560 (4B) / 4096 (9B)
    uint32_t intermediate_size;       // 9216 (4B) / 12288 (9B)
    uint32_t num_hidden_layers;       // 32
    uint32_t full_attention_interval; // 4 (full attn at 3,7,11,15,19,23,27,31)
    uint32_t num_attention_heads;     // 16
    uint32_t num_key_value_heads;     // 4
    uint32_t head_dim;                // 256
    uint32_t rotary_dim;              // 64 (partial_rotary_factor = 0.25)
    uint32_t linear_num_key_heads;    // 16
    uint32_t linear_num_value_heads;  // 32
    uint32_t linear_head_dim;         // 128
    uint32_t linear_conv_kernel;      // 4
    uint32_t tie_word_embeddings;     // 1 (4B), 0 (9B)
    uint32_t has_mtp;                 // 0 or 1
    uint32_t group_size;              // 64
    float    rms_norm_eps;            // 1e-6f
    float    rope_theta;              // 1e7f
};

struct QgbHeader {
    uint32_t  magic;
    uint32_t  version;
    uint32_t  num_tensors;
    uint32_t  reserved;
    uint64_t  data_offset; // byte offset where 64B-aligned tensor payloads begin
    QgbConfig cfg;
};

struct QgbTensorEntry {
    char        name[96];
    TensorDtype dtype;
    uint32_t    ndim;
    uint32_t    shape[4];
    uint64_t    offset;     // byte offset relative to file start (64B-aligned)
    uint64_t    nbytes;
    uint64_t    sb_offset;  // for Q4_G64_SPLIT: byte offset of interleaved half2 [N, K/64] (scale, bias)
    uint64_t    sb_nbytes;
};

} // namespace qgb
