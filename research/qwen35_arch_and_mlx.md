# Qwen3.5-4B / 9B Architecture, Native MTP Layer, Chat Template, and MLX Metal Kernel Dissection

> **Sources inspected locally** (under `/Volumes/Storage/devel/qwen-go-brrr/research/refs/`):
> - HuggingFace `Qwen/Qwen3.5-4B` & `Qwen/Qwen3.5-9B`: `config.json`, `model.safetensors.index.json`, `tokenizer_config.json`, `chat_template.jinja`, and exact safetensors headers (`tensors.json`, extracted via HTTP Range requests on every shard).
> - `huggingface/transformers` (`main`): `src/transformers/models/qwen3_5/modeling_qwen3_5.py`, `configuration_qwen3_5.py`.
> - `ml-explore/mlx-lm` (`main`): `mlx_lm/models/qwen3_5/{config,checkpoint,layers,model}.py`, `mlx_lm/models/qwen3_next/layers.py`, `mlx_lm/layers/{recurrent,common,rope}.py`, `mlx_lm/kernels/gated_delta.py`, `mlx_lm/models/cache.py`, `mlx_lm/generate.py`, `mlx_lm/server.py`.
> - `ml-explore/mlx` (`main`): `mlx/backend/metal/quantized.cpp`, `mlx/backend/metal/kernels/quantized.h`.
> - MTP cross-verification: `vllm/model_executor/models/{qwen3_5_mtp,qwen3_5,qwen3_next}.py`, `sglang/srt/models/qwen3_5_mtp.py`, `sglang/srt/speculative/eagle_utils.py`, `llama.cpp/src/models/qwen35.cpp`.

---

## 1. Model Configurations, Tensor Layouts, and Memory Budgets

### 1.1 Exact `config.json` Comparison (`Qwen/Qwen3.5-4B` vs `Qwen/Qwen3.5-9B`)

Both models are published as multimodal checkpoints (`architectures: ["Qwen3_5ForConditionalGeneration"]`, `model_type: "qwen3_5"`) containing a Vision Transformer (`model.visual.*`), a 32-layer hybrid text backbone (`model.language_model.*`), and a 1-layer Multi-Token Prediction head (`mtp.*`).

Notably, **both 4B and 9B share identical attention and Gated DeltaNet head geometry** (`16Q/4KV × 256` full attention; `16K/32V × 128` DeltaNet; `conv_dim = 8192`). They differ only in `hidden_size`, `intermediate_size`, embedding tying, and vision tower width/depth.

| Parameter (`text_config` unless noted) | `Qwen/Qwen3.5-4B` | `Qwen/Qwen3.5-9B` | Notes |
|---|---:|---:|---|
| `model_type` (text) | `"qwen3_5_text"` | `"qwen3_5_text"` | Top-level: `"qwen3_5"` |
| `dtype` | `"bfloat16"` | `"bfloat16"` | `A_log` & `linear_attn.norm.weight` stored in `F32` |
| `vocab_size` | `248,320` | `248,320` | Shared by `embed_tokens`, `lm_head`, and `mtp` |
| `hidden_size` ($D$) | `2,560` | `4,096` | |
| `intermediate_size` ($D_{\text{ff}}$) | `9,216` | `12,288` | Dense SwiGLU MLP on all 32 layers (`mlp_only_layers: []`) |
| `num_hidden_layers` ($L$) | `32` | `32` | 24 `linear_attention` + 8 `full_attention` |
| `full_attention_interval` | `4` | `4` | Full attn at 0-based indices `{3, 7, 11, 15, 19, 23, 27, 31}` |
| `num_attention_heads` ($H_q$) | `16` | `16` | $H_q \cdot d_{\text{head}} = 4096$ (> $D$ on 4B!) |
| `num_key_value_heads` ($H_{kv}$) | `4` | `4` | GQA 4:1 ratio |
| `head_dim` ($d_{\text{head}}$) | `256` | `256` | |
| `attn_output_gate` | `true` | `true` | `q_proj` outputs $2 \times H_q d_{\text{head}} = 8192$ |
| `attention_bias` | `false` | `false` | Zero biases anywhere in text model or MTP |
| `linear_num_key_heads` ($H_k$) | `16` | `16` | `key_dim` $= 16 \times 128 = 2048$ |
| `linear_num_value_heads` ($H_v$) | `32` | `32` | `value_dim` $= 32 \times 128 = 4096$ ($H_v / H_k = 2$) |
| `linear_key_head_dim` ($d_k$) | `128` | `128` | |
| `linear_value_head_dim` ($d_v$) | `128` | `128` | |
| `linear_conv_kernel_dim` ($k_c$) | `4` | `4` | Depthwise causal conv over `conv_dim = 8192` |
| `mamba_ssm_dtype` | `"float32"` | `"float32"` | Recurrent state $S_t \in \mathbb{R}^{H_v \times d_k \times d_v}$ in FP32 |
| `hidden_act` | `"silu"` | `"silu"` | Used in MLP, conv1d, and `RMSNormGated` |
| `rms_norm_eps` | `1e-6` | `1e-6` | |
| `max_position_embeddings` | `262,144` | `262,144` | 256K native context |
| `rope_parameters.rope_type` | `"default"` | `"default"` | |
| `rope_parameters.rope_theta` | `10,000,000` | `10,000,000` | $10^7$ |
| `rope_parameters.partial_rotary_factor` | `0.25` | `0.25` | Rotates first $64$ of $256$ head dims |
| `rope_parameters.mrope_section` | `[11, 11, 10]` | `[11, 11, 10]` | $11+11+10 = 32 = d_{\text{rot}}/2$ frequency pairs |
| `rope_parameters.mrope_interleaved` | `true` | `true` | Collapses to standard 1D RoPE for text-only |
| `tie_word_embeddings` | **`true`** | **`false`** | Top-level (4B also sets inside `text_config`; 9B omits inside `text_config`, defaults `false`) |
| `mtp_num_hidden_layers` | `1` | `1` | 1 full-attention MTP decoder block |
| `mtp_use_dedicated_embeddings` | `false` | `false` | Reuses trunk `embed_tokens` and `lm_head` |
| `eos_token_id` | `248044` (`<|endoftext|>`) | `248044` | Tokenizer `eos_token` is `248046` (`<|im_end|>`) |
| `vision_config.depth / hidden_size / out` | `24 / 1024 / 2560` | `27 / 1152 / 4096` | Patch 16×16×2, spatial merge 2×2, `gelu_pytorch_tanh` |

### 1.2 Exact Safetensors Inventory, Shapes, and Dtypes

Verified directly from the safetensors headers of `Qwen/Qwen3.5-4B` (2 shards, **738 tensors**, **4,659,865,088 params**) and `Qwen/Qwen3.5-9B` (4 shards, **775 tensors**, **9,653,104,368 params**).

#### (a) Vision Tower — Strip for Text-Only Engine (`model.visual.*`)
Strip **every** key matching `^model\.visual\.`:
- **4B**: 297 tensors (`333,514,240` params, `667.03 MB` BF16): `patch_embed.proj.{weight,bias}` (`[1024, 3, 2, 16, 16]`), `pos_embed.weight` (`[2304, 1024]`), 24 × `blocks.{0..23}.{norm1,norm2,attn.qkv,attn.proj,mlp.linear_fc1,mlp.linear_fc2}.{weight,bias}`, and `merger.{norm,linear_fc1,linear_fc2}.{weight,bias}`.
- **9B**: 333 tensors (`456,010,480` params, `912.02 MB` BF16): same layout with `depth=27`, `hidden_size=1152`, `intermediate_size=4304`, `merger.linear_fc2.weight` `[4096, 4608]`.

#### (b) Embeddings & Final Norm (`model.language_model.*` & `lm_head.*`)

| Tensor Name | 4B Shape | 9B Shape | Dtype | Norm Type / Note |
|---|---|---|---|---|
| `model.language_model.embed_tokens.weight` | `[248320, 2560]` | `[248320, 4096]` | `BF16` | Shared with MTP; tied to `lm_head` on 4B only |
| `model.language_model.norm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + weight`) |
| `lm_head.weight` | *(absent — tied)* | `[248320, 4096]` | `BF16` | Present on 9B only (`tie_word_embeddings=false`) |

#### (c) Gated DeltaNet Block — 24 Layers (`i ∈ {0,1,2, 4,5,6, ..., 28,29,30}`, 14 tensors/layer)

Prefix: `model.language_model.layers.{i}.`

| Suffix | 4B Shape | 9B Shape | Dtype | Notes |
|---|---|---|---|---|
| `input_layernorm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `linear_attn.in_proj_qkv.weight` | `[8192, 2560]` | `[8192, 4096]` | `BF16` | Concatenated `[Q(2048), K(2048), V(4096)]` |
| `linear_attn.in_proj_z.weight` | `[4096, 2560]` | `[4096, 4096]` | `BF16` | Output gate $z \in \mathbb{R}^{32 \times 128}$ (separate from `qkv`) |
| `linear_attn.in_proj_a.weight` | `[32, 2560]` | `[32, 4096]` | `BF16` | Decay pre-activation $a_t$ per V-head |
| `linear_attn.in_proj_b.weight` | `[32, 2560]` | `[32, 4096]` | `BF16` | Update step-size logit $b_t$ per V-head |
| `linear_attn.conv1d.weight` | `[8192, 1, 4]` | `[8192, 1, 4]` | `BF16` | Depthwise causal conv (`groups=8192`, `k=4`, no bias) |
| `linear_attn.A_log` | `[32]` | `[32]` | **`F32`** | **Keep in FP32** (never cast to FP16/BF16!) |
| `linear_attn.dt_bias` | `[32]` | `[32]` | `BF16` | Added to `a.float()` before `softplus` |
| `linear_attn.norm.weight` | `[128]` | `[128]` | **`F32`** | **Standard (`w`, NOT `1 + w`!)** shared across all 32 V-heads |
| `linear_attn.out_proj.weight` | `[2560, 4096]` | `[4096, 4096]` | `BF16` | |
| `post_attention_layernorm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mlp.gate_proj.weight` | `[9216, 2560]` | `[12288, 4096]` | `BF16` | SwiGLU gate |
| `mlp.up_proj.weight` | `[9216, 2560]` | `[12288, 4096]` | `BF16` | SwiGLU up |
| `mlp.down_proj.weight` | `[2560, 9216]` | `[4096, 12288]` | `BF16` | SwiGLU down |

*(Note: unlike Qwen3-Next which fused `in_proj_qkvz` and `in_proj_ba`, Qwen3.5 stores four clean separate linear weights: `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` — though an engine may fuse `in_proj_qkv`+`in_proj_z`+`in_proj_a`+`in_proj_b` into one `[12352, D]` GEMV at load time!)*

#### (d) Gated Full Attention Block — 8 Layers (`i ∈ {3, 7, 11, 15, 19, 23, 27, 31}`, 11 tensors/layer)

Prefix: `model.language_model.layers.{i}.`

| Suffix | 4B Shape | 9B Shape | Dtype | Notes |
|---|---|---|---|---|
| `input_layernorm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `self_attn.q_proj.weight` | `[8192, 2560]` | `[8192, 4096]` | `BF16` | $16 \times (256_Q + 256_{\text{gate}})$ interleaved per head! |
| `self_attn.k_proj.weight` | `[1024, 2560]` | `[1024, 4096]` | `BF16` | $4 \times 256$ |
| `self_attn.v_proj.weight` | `[1024, 2560]` | `[1024, 4096]` | `BF16` | $4 \times 256$ |
| `self_attn.q_norm.weight` | `[256]` | `[256]` | `BF16` | **Zero-centered** (`1 + w`), per-head |
| `self_attn.k_norm.weight` | `[256]` | `[256]` | `BF16` | **Zero-centered** (`1 + w`), per-head |
| `self_attn.o_proj.weight` | `[2560, 4096]` | `[4096, 4096]` | `BF16` | |
| `post_attention_layernorm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mlp.{gate,up,down}_proj.weight` | `[9216,2560]`, `[2560,9216]` | `[12288,4096]`, `[4096,12288]` | `BF16` | Identical dense SwiGLU MLP |

#### (e) Native Multi-Token Prediction (MTP) Layer (`mtp.*`, 15 tensors)

| Tensor Name | 4B Shape | 9B Shape | Dtype | Notes |
|---|---|---|---|---|
| `mtp.pre_fc_norm_embedding.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mtp.pre_fc_norm_hidden.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mtp.fc.weight` | `[2560, 5120]` | `[4096, 8192]` | `BF16` | Projects `concat([e_norm, h_norm])` $\to \mathbb{R}^D$ |
| `mtp.layers.0.input_layernorm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mtp.layers.0.self_attn.q_proj.weight` | `[8192, 2560]` | `[8192, 4096]` | `BF16` | Full Gated Attention (16Q/4KV × 256, 2× gate) |
| `mtp.layers.0.self_attn.k_proj.weight` | `[1024, 2560]` | `[1024, 4096]` | `BF16` | |
| `mtp.layers.0.self_attn.v_proj.weight` | `[1024, 2560]` | `[1024, 4096]` | `BF16` | |
| `mtp.layers.0.self_attn.q_norm.weight` | `[256]` | `[256]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mtp.layers.0.self_attn.k_norm.weight` | `[256]` | `[256]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mtp.layers.0.self_attn.o_proj.weight` | `[2560, 4096]` | `[4096, 4096]` | `BF16` | |
| `mtp.layers.0.post_attention_layernorm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`) |
| `mtp.layers.0.mlp.gate_proj.weight` | `[9216, 2560]` | `[12288, 4096]` | `BF16` | Dense SwiGLU |
| `mtp.layers.0.mlp.up_proj.weight` | `[9216, 2560]` | `[12288, 4096]` | `BF16` | |
| `mtp.layers.0.mlp.down_proj.weight` | `[2560, 9216]` | `[4096, 12288]` | `BF16` | |
| `mtp.norm.weight` | `[2560]` | `[4096]` | `BF16` | **Zero-centered** (`1 + w`), final MTP norm |

### 1.3 Exact Parameter Counts, Q4 Memory Footprints, and Bandwidth Ceilings

Using MLX affine 4-bit quantization (`group_size=64` $\Rightarrow$ 4 bits + 16-bit scale + 16-bit bias per 64 weights = **4.50 bits/param = 0.5625 B/param**; `group_size=128` $\Rightarrow$ **4.25 bits/param = 0.53125 B/param**), keeping all 1D norms, `conv1d`, `A_log`, and `dt_bias` unquantized:

| Component | 4B Params | 4B BF16 | 4B Q4 (g64) | 9B Params | 9B BF16 | 9B Q4 (g64) |
|---|---:|---:|---:|---:|---:|---:|
| Vision (`model.visual.*`, stripped) | 333.51M | 667.0 MB | — | 456.01M | 912.0 MB | — |
| `embed_tokens` | 635.70M | 1,271.4 MB | 357.6 MB | 1,017.12M | 2,034.2 MB | 572.1 MB |
| 24 × Gated DeltaNet + MLP | 2,710.17M | 5,420.4 MB | 1,525.8 MB | 5,241.77M | 10,483.6 MB | 2,949.9 MB |
| 8 × Full Gated Attention + MLP | 859.88M | 1,719.8 MB | 483.8 MB | 1,677.79M | 3,355.6 MB | 943.9 MB |
| `lm_head` | *(tied)* | *(tied)* | *(tied)* | 1,017.12M | 2,034.2 MB | 572.1 MB |
| **Text-Only Trunk Total** | **4,205.75M** | **8.412 GB** | **2.367 GB** | **8,953.80M** | **17.908 GB** | **5.038 GB** |
| Native MTP Layer (`mtp.*`) | 120.60M | 241.2 MB | 67.9 MB | 243.29M | 486.6 MB | 136.9 MB |
| **Text + MTP Total** | **4,326.35M** | **8.653 GB** | **2.435 GB** | **9,197.09M** | **18.394 GB** | **5.175 GB** |

**Runtime state & decode bandwidth (identical state sizes for 4B and 9B!)**:
- **Fixed DeltaNet state (24 layers)**:
  - `conv_state`: $24 \times (3 \times 8192 \times 2\text{ B}) = \mathbf{1.125\text{ MiB}}$ (FP16/BF16).
  - `recurrent_state` $S$: $24 \times (32 \times 128 \times 128 \times 4\text{ B}) = \mathbf{48.0\text{ MiB}}$ (FP32).
  - Total constant recurrent state: **49.125 MiB** (independent of sequence length $L$).
- **Full Attention KV cache (8 layers, FP16/BF16)**:
  - $8 \times 2 \times 4 \times 256 \times 2\text{ B} = \mathbf{32\text{ KiB/token}}$ (**32 MiB** per 1K tokens; **1.0 GiB** at 32K tokens).
  - Optional MTP KV cache (1 full-attn layer): **4 KiB/token** (**4 MiB** per 1K tokens).
- **Single-token decode bandwidth (Q4 g64, incl. `lm_head`, excl. embed lookup)**:
  - **4B**: `2.367 GB` weights + `49.1 MiB` state R/W (`~2.46 GB/tok` at short ctx) $\Rightarrow$ ~**49 tok/s** theoretical ceiling at 120 GB/s (M4 Air).
  - **9B**: `4.466 GB` weights + `49.1 MiB` state R/W (`~4.56 GB/tok`) $\Rightarrow$ ~**26 tok/s** ceiling at 120 GB/s.
- **CRITICAL MTP `lm_head` BOTTLENECK**:
  - The MTP block itself is tiny (**67.9 MB** on 4B, **136.9 MB** on 9B in Q4 g64 — ~3% of trunk bytes).
  - However, `vocab_size = 248,320` makes `lm_head` huge: **357.6 MB** (4B) / **572.1 MB** (9B) in Q4 g64!
  - A naive MTP draft step scanning the full `lm_head` reads **425.4 MB** on 4B (**18.0%** of a full trunk pass — **84%** of MTP bandwidth is just `lm_head`!) and **709.0 MB** on 9B (**15.9%** of a trunk pass — **81%** is `lm_head`).
  - **Implication**: Even for $K=3$ draft tokens, scanning the full 248K `lm_head` 3 times costs `1.28 GB` on 4B (>50% of a trunk verification step!). Vocabulary shortlisting (`d2t`/top-frequency draft vocab, as supported in `llama.cpp/src/models/qwen35.cpp:41-46,708-728`) or a quantized/pruned draft head is a massive lever for MTP speedup.

### 1.4 Native MTP Exact Forward Pass

Cross-verified identically across `vllm/qwen3_5_mtp.py:123-168`, `sglang/qwen3_5_mtp.py:189-221,375-421`, and `llama.cpp/src/models/qwen35.cpp:241-244,611-715`:

Given trunk **post-final-RMSNorm** hidden state $h_t = \text{RMSNorm}_{\text{0c}}(x^{(32)}_t;\, w_{\text{norm}})$ (`vllm/qwen3_next.py:777`, `sglang/eagle_utils.py:564`, `qwen35_llamacpp.cpp:241-244`) and next-token ID $x_{t+1}$:

1. **Shared Embedding**: $e_{t+1} = \text{embed\_tokens}(x_{t+1}) \in \mathbb{R}^D$.
2. **Pre-FC Zero-Centered RMSNorms** (`1 + w` in FP32):
   $$\tilde{e} = \text{RMSNorm}_{\text{0c}}(e_{t+1};\, w_{\text{pre\_fc\_emb}}), \qquad \tilde{h} = \text{RMSNorm}_{\text{0c}}(h_t;\, w_{\text{pre\_fc\_hid}})$$
3. **Concatenation (exact order: `[embedding, hidden]`!) & Linear Fusion**:
   $$z_0 = W_{\text{fc}} \begin{bmatrix} \tilde{e} \\ \tilde{h} \end{bmatrix}, \qquad W_{\text{fc}} \in \mathbb{R}^{D \times 2D} \text{ (no bias)}$$
   *(First $D$ columns of `mtp.fc.weight` multiply $\tilde{e}$; last $D$ columns multiply $\tilde{h}$ — verified at `vllm/qwen3_5_mtp.py:148`, `sglang/qwen3_5_mtp.py:393`, `qwen35_llamacpp.cpp:617`.)*
4. **1 × Full Gated Attention Decoder Layer (`mtp.layers.0.*`)**:
   - Standard pre-norm residual block identical to trunk full-attention layers (`input_layernorm` $\to$ Gated Full Attention with 16Q/4KV heads, `head_dim=256`, `q_norm`/`k_norm`, partial RoPE `0.25`, sigmoid output gate, `o_proj` $\to$ `+ residual` $\to$ `post_attention_layernorm` $\to$ SwiGLU MLP $\to$ `+ residual`).
   - Maintains its **own 1-layer full-attention KV cache** (`qwen35_llamacpp.cpp:149-155`), which is $O(1)$-trimmable on draft rejection.
5. **Final MTP Zero-Centered RMSNorm**:
   $$h^{\text{mtp}}_{t+1} = \text{RMSNorm}_{\text{0c}}(z_{\text{out}};\, w_{\text{mtp.norm}})$$
6. **Shared LM Head**:
   $$\text{logits}_{t+2} = W_{\text{lm\_head}} \, h^{\text{mtp}}_{t+1}$$
   where $W_{\text{lm\_head}} = W_{\text{embed}}$ on 4B (`tie_word_embeddings=true`) and `lm_head.weight` on 9B.
7. **Chained Multi-Step Drafting ($k = 1, \dots, K$)**: Because `mtp_num_hidden_layers == 1` (`vllm/qwen3_5_mtp.py:152-153`), step $k=1$ takes $(x_{t+1}, h_t)$ from the trunk and drafts $\hat{x}_{t+2}$ plus $h^{\text{mtp}}_{t+1}$; step $k \ge 2$ feeds $(\hat{x}_{t+k}, h^{\text{mtp}}_{t+k-1})$ back into the **same** `mtp.layers.0` with its KV cache advancing by 1 per draft step (`qwen35_llamacpp.cpp:701`).

---

## 2. Exact Mathematical Specification (`transformers` `modeling_qwen3_5.py`)

### 2.1 Two Distinct RMSNorm Implementations (CRITICAL Pitfall!)

Qwen3.5 uses **two different RMSNorm classes** with **different weight conventions and dtypes**:

1. **Zero-Centered RMSNorm (`Qwen3_5RMSNorm`, `modeling_qwen3_5.py:911-928`)**
   Used for: `input_layernorm`, `post_attention_layernorm`, `model.language_model.norm`, `self_attn.q_norm`, `self_attn.k_norm`, and **all 7 norms inside `mtp.*`**.
   - Initialized to zeros (`torch.zeros`), stored in `BF16` as an offset from 1.
   - Exact FP32-promoted equation (`modeling_qwen3_5.py:919-925`):
     $$y = \text{cast}_{\text{in}}\!\left( \frac{x_{\text{f32}}}{\sqrt{\frac{1}{d}\sum_{j=1}^d x_{\text{f32},j}^2 + \epsilon}} \cdot \bigl(1.0 + w_{\text{f32}}\bigr) \right), \qquad \epsilon = 10^{-6}$$
   - Note the comment at line 922: unlike Llama (`x.to(f16) * w`), Qwen3.5 multiplies by `(1.0 + w.float())` in FP32 **before** casting back to `input_dtype`.
   - At load time, `mlx-lm` folds `+ 1.0` directly into these weights (`mlx_lm/models/qwen3_5/checkpoint.py:13-19,75-76`) so runtime can use standard `mx.fast.rms_norm(x, w_folded, eps)`.

2. **Gated Standard RMSNorm (`Qwen3_5RMSNormGated`, `modeling_qwen3_5.py:194-210`)**
   Used **exclusively** for `linear_attn.norm` inside Gated DeltaNet (`shape = [128]`, stored in **`F32`**).
   - Initialized to **ones** (`torch.ones`), **NOT zero-centered** (uses raw $w$, **do NOT add `1.0`**!).
   - **Norm-before-gate** (`modeling_qwen3_5.py:202-210`):
     $$\hat{x} = \text{cast}_{\text{in}}\!\left(\frac{x_{\text{f32}}}{\sqrt{\frac{1}{128}\sum_{j=1}^{128} x_{\text{f32},j}^2 + \epsilon}}\right) \cdot w_{\text{f32}}, \qquad y = \text{cast}_{\text{in}}\!\Bigl(\hat{x} \cdot \text{SiLU}(z_{\text{f32}})\Bigr)$$
   - Applied independently per V-head over $d_v = 128$, sharing the single `[128]` weight vector across all 32 V-heads (`modeling_qwen3_5.py:729-732`).
   - In `mlx-lm` (`qwen3_next/layers.py:37-50`, `layers/common.py:32-35`), `mx.fast.rms_norm(h, self.weight, self.eps)` is followed by `precise_swiglu`: `(nn.silu(gate.astype(float32)) * x.astype(float32)).astype(h.dtype)`.

### 2.2 Full Gated Attention (`Qwen3_5Attention`, `modeling_qwen3_5.py:818-891`)

For input $X \in \mathbb{R}^{B \times L \times D}$ (post-`input_layernorm`):

1. **Interleaved $2\times$ Query+Gate Projection (`lines 857-860`)**:
   - `q_proj(X)` produces $[B, L, H_q \cdot 2 d_{\text{head}}] = [B, L, 8192]$.
   - **CRITICAL LAYOUT**: It is reshaped to $[B, L, H_q, 2 d_{\text{head}}]$ (`[B, L, 16, 512]`) and **chunked in half along the last axis** (`dim=-1`), NOT split `[0:4096]` vs `[4096:8192]`!
   - Thus for each head $h \in \{0,\dots,15\}$, rows `[512h : 512h+256]` of `q_proj.weight` are $Q_h$ and rows `[512h+256 : 512h+512]` are the output gate $G_h$.
   - `gate` is flattened back to $[B, L, H_q d_{\text{head}}] = [B, L, 4096]$.
2. **Per-Head Q/K Zero-Centered RMSNorm (`lines 862-864`)**:
   - $Q = \text{RMSNorm}_{\text{0c}}(Q_{\text{raw}};\, w_{q\text{\_norm}}) \in \mathbb{R}^{B \times 16 \times L \times 256}$
   - $K = \text{RMSNorm}_{\text{0c}}(K_{\text{raw}};\, w_{k\text{\_norm}}) \in \mathbb{R}^{B \times 4 \times L \times 256}$
   - $V = V_{\text{raw}} \in \mathbb{R}^{B \times 4 \times L \times 256}$ (no V-norm).
3. **Partial RoPE (`partial_rotary_factor = 0.25`, Half-Split Layout — `lines 147-190, 738-778`)**:
   - $d_{\text{rot}} = \lfloor 256 \times 0.25 \rfloor = \mathbf{64}$; pass-through dims $= 192$.
   - Inverse frequencies (`line 164`): $\theta_k = (10^7)^{-2k / 64}$ for $k = 0, 1, \dots, 31$ (32 frequency pairs).
   - **MRoPE reduction for text-only (`lines 171-189, 1317-1326`)**: For text-only inputs, `position_ids` is broadcast identically across `(T, H, W)` (`position_ids.expand(3, -1, -1)`). Since `freq[0] == freq[1] == freq[2]`, the interleaved `mrope_section = [11, 11, 10]` overwrite (`slice(1, 33, 3)` and `slice(2, 30, 3)`) is a **no-op**! So for text-only inference, MRoPE collapses **identically** to standard 1D partial RoPE (`mlx-lm` confirms this at `qwen3_next/layers.py:219-225`: `nn.RoPE(dims=64, traditional=False, base=1e7)`).
   - **Layout — HALF-SPLIT (NeoX / `traditional=False`), NOT interleaved even/odd (`lines 738-778`)**:
     - Split $q = [q_{\text{rot}}, q_{\text{pass}}]$ where $q_{\text{rot}} = q[\dots, :64]$, $q_{\text{pass}} = q[\dots, 64:]$.
     - `rotate_half(u) = cat([-u[..., 32:64], u[..., 0:32]], dim=-1)`.
     - Pairs $(q_j, q_{j+32})$ for $j \in \{0,\dots,31\}$ are rotated by angle $p \cdot \theta_j$:
       $$q'_j = q_j \cos(p\theta_j) - q_{j+32} \sin(p\theta_j), \qquad q'_{j+32} = q_{j+32} \cos(p\theta_j) + q_j \sin(p\theta_j)$$
     - Dimensions `[64..255]` are passed through unmodified.
4. **Scaled Dot-Product GQA + Sigmoid Output Gate (`lines 876-890`)**:
   - Standard causal GQA (4 Q-heads per KV-head), scale $= d_{\text{head}}^{-1/2} = 256^{-1/2} = 0.0625$, softmax in FP32.
   - Reshape attention output $O_{\text{attn}}$ to $[B, L, 4096]$, then apply elementwise sigmoid gate **before** `o_proj`:
     $$Y = W_o \Bigl( O_{\text{attn}} \odot \sigma(G) \Bigr)$$

### 2.3 Gated DeltaNet (`Qwen3_5GatedDeltaNet`, `modeling_qwen3_5.py:326-735`)

For input $X \in \mathbb{R}^{B \times T \times D}$ (post-`input_layernorm`):

1. **Four Linear Projections (`lines 616-623`)**:
   - $U = W_{qkv} X \in \mathbb{R}^{B \times T \times 8192}$
   - $Z = W_z X \in \mathbb{R}^{B \times T \times 32 \times 128}$
   - $b = W_b X \in \mathbb{R}^{B \times T \times 32}$
   - $a = W_a X \in \mathbb{R}^{B \times T \times 32}$
2. **Causal Depthwise Conv1d (`k=4`, `groups=8192`, no bias) + SiLU (`lines 226-267, 625-632`)**:
   - Prepend previous `conv_state` $\in \mathbb{R}^{B \times (k_c-1) \times 8192} = \mathbb{R}^{B \times 3 \times 8192}$ (zeros at $t=0$).
   - Save last 3 time steps of `concat([conv_state, U])` as the new `conv_state` (**pre-conv, pre-SiLU** values of $U$!).
   - For each channel $c \in \{0,\dots,8191\}$ and time $t$:
     $$\tilde{U}_{t,c} = \text{SiLU}\!\left( \sum_{j=0}^{3} W^{\text{conv}}_{c, j} \cdot U_{t - 3 + j,\, c} \right)$$
   - Split $\tilde{U}$ along channel dim into `[2048, 2048, 4096]` (`lines 635-647`):
     - $Q \in \mathbb{R}^{B \times T \times 16 \times 128}$, $K \in \mathbb{R}^{B \times T \times 16 \times 128}$, $V \in \mathbb{R}^{B \times T \times 32 \times 128}$.
3. **Decay $g_t$ and Learning Rate $\beta_t$ (`lines 649-651`)**:
   - Computed in **FP32** (`A_log` is stored as FP32):
     $$\beta_t = \sigma(b_t) \in (0, 1)^{32}$$
     $$g_t = -\exp(A_{\log,\text{f32}}) \cdot \text{softplus}\!\left(a_{t,\text{f32}} + \text{dt\_bias}\right) \le 0 \quad \in \mathbb{R}^{32}$$
     $$\alpha_t = \exp(g_t) \in (0, 1]^{32}$$
   - *(Note: `mlx_lm/layers/recurrent.py:27-28` computes `g` directly in linear space as `exp(-exp(A_log.f32) * softplus(a + dt_bias))`, whereas `transformers` keeps `g` in log space and exponentiates per step/chunk.)*
4. **Head Repetition Order ($H_k = 16 \to H_v = 32$) (`lines 370-372, 495-497`)**:
   - `repeat_interleave(2)` along the head axis:
     $$\text{V-heads } \{2h,\, 2h+1\} \text{ share Q/K head } h \quad \Longleftrightarrow \quad h_k = \lfloor h_v / 2 \rfloor$$
   - Confirmed identically in `mlx_lm/kernels/gated_delta.py:45,257` (`hk_idx = hv_idx / (Hv / Hk)`).
5. **Q/K L2 Normalization + Query Scaling (`lines 326-329, 380-385, 505-510`)**:
   - Done in **FP32** with $\epsilon = 10^{-6}$ added to the **sum** of squares (NOT mean of squares!):
     $$\hat{k}_t = \frac{k_t}{\sqrt{\|k_t\|_2^2 + 10^{-6}}}, \qquad \hat{q}_t = \frac{1}{\sqrt{128}} \cdot \frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}}$$
   - **MLX optimization (`mlx_lm/layers/recurrent.py:41-52`)**: `mx.fast.rms_norm(x, None, rms_eps)` computes $x / \sqrt{\frac{1}{d}\sum x^2 + \text{rms\_eps}} = \sqrt{d} \cdot x / \sqrt{\sum x^2 + d\cdot \text{rms\_eps}}$. Setting $\text{rms\_eps} = 10^{-6} / 128$ yields $\hat{k} = d^{-1/2}\,\text{rms\_norm}(k)$ and $\hat{q} = d^{-1}\,\text{rms\_norm}(q)$ in a single fused Metal RMSNorm kernel!
6. **Exact Recurrent State Update Order (`lines 522-534`)**:
   - Maintain FP32 state matrix $S_t \in \mathbb{R}^{d_k \times d_v}$ per V-head (note layout difference: HF stores `[B, Hv, Dk, Dv]`, MLX stores transposed `[B, Hv, Dv, Dk]` so each $d_k=128$ row is contiguous for SIMD dot products!). Using MLX's `[Dv, Dk]` convention ($S_t \in \mathbb{R}^{128 \times 128}$):
     1. **Decay**: $S'_t = \alpha_t \cdot S_{t-1}$ where $\alpha_t = \exp(g_t) \in (0, 1]$
     2. **Memory readout (key retrieval)**: $m_t = S'_t \, \hat{k}_t \in \mathbb{R}^{128}$
     3. **Delta error**: $\delta_t = \beta_t \cdot (v_t - m_t) \in \mathbb{R}^{128}$
     4. **Rank-1 state write**: $S_t = S'_t + \delta_t \, \hat{k}_t^\top$
     5. **Query readout**: $o_t = S_t \, \hat{q}_t \in \mathbb{R}^{128}$
   - Notice the exact ordering: **decay first $\to$ retrieve with decayed state $\to$ rank-1 delta update $\to$ query the updated state** (so token $t$ attends to itself causally!).
7. **Chunkwise Prefill Equivalent (`torch_chunk_gated_delta_rule`, `lines 333-471`)**:
   - For long prefills ($T \gg 1$), HF/FLA chunks the sequence into blocks of $C=64$: computes cumulative log-decay $\Gamma_i = \sum_{s=0}^i g_s$, pairwise decay $P_{ij} = \exp(\Gamma_i - \Gamma_j)\mathbb{1}_{i \ge j}$, forms the unit lower-triangular WY/UT system $L = I + \text{strict\_tril}\bigl(((\beta K) K^\top) \odot P\bigr)$, solves $L U = \beta V$ and $L W = (\beta K) \odot \exp(\Gamma)$, then scans across chunks using GEMMs:
     $$V_{\text{new}} = U - W S_{\text{prev}}, \qquad O_{\text{chunk}} = (Q \odot e^\Gamma) S_{\text{prev}} + \bigl((QK^\top \odot P)\bigr) V_{\text{new}}$$
     $$S_{\text{next}} = e^{\Gamma_{C-1}} S_{\text{prev}} + \bigl(K \odot e^{\Gamma_{C-1} - \Gamma}\bigr)^\top V_{\text{new}}$$
   - **Important for speculative verification** (`lines 667-722`): HF's `Qwen3_5GatedDeltaNet` has explicit support for `num_intermediate_recurrent_states` (running the final $m$ tokens sequentially via `torch_recurrent_gated_delta_rule` and returning intermediate states $[S_{t+1}, \dots, S_{t+m}]$ so rejected speculative draft tokens can rewind to any intermediate state!).
8. **Gated Output Norm & Projection (`lines 729-735`)**:
   $$Y = W_{\text{out}} \Bigl(\text{reshape}_{[B,T,4096]}\bigl(\text{RMSNormGated}(O, Z)\bigr)\Bigr)$$

### 2.4 Dense SwiGLU MLP (`Qwen3_5MLP`, `modeling_qwen3_5.py:894-907`)

Identical across all 32 trunk layers and `mtp.layers.0`:
$$\text{MLP}(x) = W_{\text{down}} \Bigl(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\Bigr)$$
No biases; $D \to D_{\text{ff}} \to D$ (`2560 -> 9216 -> 2560` on 4B; `4096 -> 12288 -> 4096` on 9B).

---

## 3. Chat Template (`chat_template.jinja`) and Prefix Cache Invalidation

`Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` have **byte-identical** `chat_template.jinja` files (154 lines).

### 3.1 Special Token IDs (`tokenizer_config.json`)

| Token | ID | Special? | Role |
|---|---:|---|---|
| `<|endoftext|>` | `248044` | `True` | `pad_token`, `config.eos_token_id` |
| `<|im_start|>` | `248045` | `True` | Turn start delimiter |
| `<|im_end|>` | `248046` | `True` | Turn end / `tokenizer.eos_token` |
| `<tool_call>` / `</tool_call>` | `248058` / `248059` | `False` | Tool call wrapper |
| `<tool_response>` / `</tool_response>` | `248066` / `248067` | `False` | Tool response wrapper |
| `<think>` / `</think>` | `248068` / `248069` | `False` | Reasoning delimiters |

### 3.2 Exact Serialization Mechanics

1. **System + Tools Header (`lines 45-66`)**:
   - If `tools` is provided: emits `<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{tool|tojson}\n</tools>\n\n...XML format instructions...` followed by `\n\n{system_content}` if `messages[0].role == 'system'`, ending with `<|im_end|>\n`.
   - Tool calls use XML tag syntax (NOT JSON inside `<tool_call>`):
     ```xml
     <tool_call>
     <function=func_name>
     <parameter=arg_name>
     arg_value
     </parameter>
     </function>
     </tool_call>
     ```
2. **Tool Responses (`lines 131-142`)**:
   - Consecutive `role == "tool"` messages are **coalesced into a single `<|im_start|>user` turn**:
     - First tool message emits `<|im_start|>user` (if `previtem.role != "tool"`).
     - Each tool message emits `\n<tool_response>\n{content}\n</tool_response>`.
     - Last consecutive tool message emits `<|im_end|>\n`.
3. **Assistant Messages & Reasoning Extraction (`lines 89-130`)**:
   - Reasoning is taken from `message.reasoning_content` if it is a string; otherwise parsed from `content` if `'</think>' in content` via `content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')`, stripping `<think>...</think>` out of `content`. Both are `|trim`med.
   - Tool calls (if present) are appended after `content` (separated by `\n\n` if `content|trim` is non-empty, else immediately, and `\n` between multiple tool calls).
4. **Generation Prompt (`lines 147-154`)**:
   - Always emits `<|im_start|>assistant\n`.
   - If `enable_thinking is false`: emits `<think>\n\n</think>\n\n` (empty pre-closed thinking block).
   - Otherwise (default `enable_thinking=true` or unset): emits `<think>\n`.

### 3.3 Exact Condition for Stripping Reasoning & Prefix Cache Invalidation

Lines `67-77` scan `messages` **in reverse** to locate `ns.last_query_index`:

```jinja2
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content, false)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
```

And lines `100-104` decide whether each assistant message retains its `<think>` block:

```jinja2
{%- if loop.index0 > ns.last_query_index %}
    {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
{%- else %}
    {{- '<|im_start|>' + message.role + '\n' + content }}
{%- endif %}
```

**Exact consequences for prefix caching**:

1. **Inside a multi-step tool-calling loop (between two real user queries)**:
   - `role == "tool"` messages (and `role == "user"` messages wrapped in `<tool_response>...</tool_response>`) do **NOT** advance `ns.last_query_index`.
   - Therefore, every intermediate assistant turn after the last real user query has `loop.index0 > ns.last_query_index` and **keeps its `<think>\n...\n</think>\n\n` block intact**.
   - **Prefix cache impact**: Strictly append-only across tool calls! (Watch out for a subtle re-render hazard: `reasoning_content|trim` and `content|trim` normalize leading/trailing newlines around `<think>`/`</think>` and tool calls; if the client re-renders the prompt via Jinja after generation, a single whitespace mismatch can invalidate the cache from that assistant turn onward.)
2. **When a new real user message arrives (Turn $N \to N+1$)**:
   - `ns.last_query_index` jumps forward to the new `role == "user"` message at the end of `messages`.
   - **Every prior assistant message** from Turn $N$ (including all intermediate tool-calling assistant turns from Turn $N$!) now has `loop.index0 < ns.last_query_index`, so its entire `<think>\n...\n</think>\n\n` block is **retroactively deleted** from the serialized prompt!
   - **Prefix cache impact**: The token stream diverges at the **very first `<think>` token** of Turn $N$'s first assistant turn.
   - Because Qwen3.5's 24 Gated DeltaNet layers hold an **irreversible recurrent matrix $S_t$** (cannot be rolled back or trimmed like KV cache!), a naive engine that only saves the post-generation state suffers a **100% cache miss on every new user turn** and must re-prefill the entire conversation from token 0!
   - **Optimal mitigation (what `mlx-lm`'s server implements, see §4.3)**: Snapshot the hybrid DeltaNet+KV cache right **before** `<think>` (at the `...<|im_start|>assistant\n` boundary of the generation prompt). On Turn $N+1$, after Turn $N$'s `<think>...</think>\n\n` is stripped, the new prompt matches byte-for-byte up to `...<|im_start|>assistant\n`, hitting the pre-`<think>` checkpoint and only re-prefilling Turn $N$'s visible answer/tool calls + Turn $N+1$'s user prompt!

---

## 4. `mlx-lm` & `mlx` Metal Kernels, Caching, and Quantization

### 4.1 `mlx-lm` Qwen3.5 Checkpoint Loading (`mlx_lm/models/qwen3_5/`)

- **What `checkpoint.py:53-85` strips**:
  - Drops all keys starting with `"model.visual."` **and `"mtp."`** (`line 58`: `# mlx-lm does not run the vision encoder or the multi-token prediction head yet`).
  - Drops `"lm_head.weight"` if `tie_word_embeddings` is true (`lines 62-63`).
- **Load-time weight transforms (`lines 68-76`)**:
  - Detects HF format via `conv1d.weight.shape[-1] != 1` (HF is `[8192, 1, 4]`), transposes via `.moveaxis(2, 1)` to MLX channels-last `[8192, 4, 1]`.
  - Adds `+ 1.0` to `_OFFSET_NORMS` (`input_layernorm`, `post_attention_layernorm`, `language_model.norm`, `q_norm`, `k_norm`) so runtime uses plain `nn.RMSNorm`. Leaves `linear_attn.norm.weight` untouched!
- **Dtype casting guard (`model.py:157-164`)**: `cast_predicate` returns `False` for paths ending in `"A_log"`, preventing FP16/BF16 downcasting of `A_log` during model conversion/quantization.

### 4.2 MLX Metal Gated DeltaNet Kernels (`mlx_lm/kernels/gated_delta.py`)

**Key architectural finding**: `mlx-lm` does **NOT** implement chunkwise WY/UT matmul prefill for Gated DeltaNet! Both single-token decode ($T=1$) and multi-token prefill ($T>1$) dispatch to a **register-resident step-wise recurrent Metal kernel** (`for (int t = 0; t < T; ++t)`), loading the state once from DRAM before the loop and storing it once after the loop (`gated_delta_update`, `layers/recurrent.py:148-190`). For $T=1$ decode this is memory-bandwidth-optimal; for long prefill ($T \ge 64$), the step-wise kernel eliminates state DRAM traffic across tokens (`O(1)` state loads per prefill chunk instead of `O(T)`), though it remains serial in $T$ rather than using MMA tensor cores like chunkwise UT.

State memory layout is **`[B, Hv, Dv, Dk]`** (FP32) so that the $D_k = 128$ reduction dimension is contiguous in memory. Two Metal kernel variants exist:

| Property | Generic Kernel (`gated_delta_step`, `lines 24-126`) | Packed $D_k=128$ Kernel (`gated_delta_step_packed_btree`, `lines 224-348`) |
|---|---|---|
| Eligibility | Fallback (masked, vector gate, `Dk != 128`, or `MLX_GDN_PACKED=0`) | `mask is None`, scalar `g` (`ndim==3`, `f32`), `state.dtype==f32`, `Dk==128`, `Dv % 8 == 0` (**always active for Qwen3.5!**) |
| Mapping to SIMD-group (32 lanes) | **1 value row (`dv`) per SIMD-group** (32 lanes/row) | **8 independent value rows per SIMD-group** (`lanes_per_row = 4`, `rows_per_simdgroup = 8`) |
| State registers per lane | `n_per_t = 128 / 32 = 4` floats | `values_per_lane = 128 / 4 = 32` contiguous floats (8 partials × 4 elems) |
| Grid / Threadgroup | `grid = (32, Dv, B*Hv)`, `tg = (32, 4, 1)` (128 threads = 4 rows/TG) | `grid = (32, Dv//8, B*Hv)`, `tg = (32, 2, 1)` (64 threads = **16 rows/TG**) |
| Reductions per row per token | 2 × full-SIMD `simd_sum` (5 butterfly levels across 32 lanes) | Local 4-elem chains (`part[0..7]`) $\to$ in-lane pairwise tree (levels `xor 1,2,4`) $\to$ **only 2 `simd_shuffle_xor(..., 1)` & `(..., 2)`** across the 4-lane row group! |
| Bitwise determinism | Relies on compiler `simd_sum` lowering | **Bitwise-identical by construction** to ascending butterfly (`shuffle_xor 1,2,4,8,16`, comparator `gated_delta_step_xtree`, `lines 129-221`) |
| Head grouping (`Hk=16 -> Hv=32`) | Zero-copy index `hk_idx = hv_idx / (Hv / Hk)` (`line 45`) | Same (`line 257`), no Q/K materialization! |

Why the packed kernel wins on Apple Silicon (M4):
- Eliminates 3 of 5 cross-lane SIMD shuffles per reduction (6 shuffle instructions saved per token per row!).
- Increases register-level ILP and memory coalescing: each lane loads/stores 32 contiguous FP32 state elements (128 bytes = 1 full Apple GPU cache line!) and `q`/`k` slices of 32 elements, amortizing `g_t`, `beta_t`, and loop overhead across 8× more state per lane.
- On Qwen3.5 ($B=1, H_v=32, D_v=128, D_k=128$), total threadgroups $= (1) \times (128/8 / 2) \times 32 = \mathbf{256\text{ threadgroups}}$ (or `grid=(32, 16, 32)` with `tg=(32, 2, 1)` = $8 \times 32 = 256$ TGs = 16,384 threads), keeping all 10 M4 GPU cores saturated with zero threadgroup shared memory!

### 4.3 `mlx-lm` Hybrid DeltaNet + KV Caching and Speculative Decoding Status

- **Hybrid cache structure (`qwen3_5/model.py:307-308`)**:
  ```python
  def make_cache(self):
      return [ArraysCache(size=2) if l.is_linear else KVCache() for l in self.layers]
  ```
  - For each of the 24 linear layers: `ArraysCache(size=2)` stores `cache[0] = conv_state` (`[B, 3, 8192]`) and `cache[1] = recurrent_state` (`[B, 32, 128, 128]`, FP32).
  - For each of the 8 full-attention layers: standard `KVCache()` (grows in 256-token chunks, `cache.py:339-421`).
- **Non-trimmability (`cache.py:164-165, 596-725`)**:
  - `ArraysCache` inherits `_BaseCache.is_trimmable() -> False`.
  - Therefore `can_trim_prompt_cache(cache)` returns **`False`** for Qwen3.5!
- **Speculative decoding is currently BLOCKED in `mlx-lm` (`generate.py:553-557`)**:
  - `speculative_generate_step` explicitly checks `if not can_trim_prompt_cache(model_cache): raise ValueError(...)`.
  - Thus `mlx-lm` cannot run *any* speculative decoding (neither external draft model nor native MTP) on Qwen3.5 without adding checkpoint/rollback (or multi-state recording) to `ArraysCache`.
- **Cross-turn hybrid prompt caching in `mlx_lm/server.py` + `LRUPromptCache` (`cache.py:1508-1750`, `server.py:633-970`)**:
  - `LRUPromptCache` indexes caches in a token-level `PromptTrie` with 3-tier LRU eviction ordering `["assistant", "user", "system"]` (`cache.py:1615`).
  - On `insert_cache` (`cache.py:1708-1712`): for trimmable pure-KV models, shorter prefixes are popped to save RAM; for **non-trimmable hybrid models** (`can_trim_prompt_cache == False`), **all shorter prefix checkpoints are retained in the trie**!
  - In `server.py:_tokenize` (`lines 725-765`), every chat prompt ending in `role == "user"` is split into up to **3 segments** whose caches are extracted and inserted into `LRUPromptCache` right as each segment finishes prefill (`lines 953-969`):
    1. `system` segment: tokens up to the end of the system prompt (`lines 726-745`).
    2. `user` segment: tokens up to `tail_start` — specifically, if `tokenizer.has_thinking`, `rfind_think_start` searches the last 11 tokens and **splits right BEFORE `<think>`** (`lines 749-758`)!
    3. `assistant` segment: `<think>\n` tail + generated completion (`lines 759-761, 1012-1036`).
  - On `fetch_nearest_cache` (`cache.py:1658-1678`): for non-trimmable caches, it cannot trim `result.longer`, so it falls through to `result.shorter` — which hits the saved `user` checkpoint right before `<think>` (or `system` checkpoint if earlier history diverged), **deep-copying** the `ArraysCache` + `KVCache` state (`copy.deepcopy`, `line 1676`) and prefilling only the uncached suffix!

### 4.4 MLX Metal Q4 GEMV / Thin-GEMM / GEMM Dispatch (`mlx/backend/metal/quantized.cpp` & `quantized.h`)

All linear layers in inference use transposed quantized weights (`transpose_ = true`: $Y = X W^\top$ where $W$ is `[N, K]` stored as packed `uint32` `[N, K*bits/32]` plus FP16/BF16 `scales` and `biases` `[N, K/group_size]`).

`QuantizedMatmul::eval_gpu` (`quantized.cpp:2607-2662`) calls `dispatch_qmm_t` (`quantized.cpp:2482-2605`). On **Apple M4 (`arch_gen == 15`, non-Ultra, non-NAX)** vs **M5 (`arch_gen == 17`, NAX)**, for **affine Q4 (`bits=4, group_size=64`)** with non-batched $X \in \mathbb{R}^{M \times K}$, $W \in \mathbb{R}^{N \times K}$:

#### Exact Dispatch Ladder for Affine Q4 (`quantized.cpp:89-153, 639-709, 2423-2605`)

First, `vector_limit = get_qmv_batch_limit(K, N, d)` (`lines 89-147`):
- On **M4 (gen 15, non-Ultra)**: `vector_limit` = **13** (`K,N <= 2048`), **15** (`K,N <= 4096`), **13** (larger, e.g., `mlp.gate/up/down`, `q_proj`, `in_proj_qkv`, `lm_head`).
- On **M5 (gen 17, non-Ultra)**: `vector_limit` = **33 / 25 / 13**.

| Regime ($M$ = batch / spec tokens) | Dispatched Kernel (M4, gen 15, affine Q4 g64) | Threadgroup / Tile Geometry | Key Mechanism & Why It Wins |
|---|---|---|---|
| **$M = 1$** (decode) | **`affine_qmv_fast`** (`quantized.cpp:463-541`, `quantized.h:636-747`) when `K % 512 == 0` *(all Qwen3.5 dims are multiples of 512!)*; fallback `affine_qmv` | `tg = (32, 2, 1)` (2 SIMD groups = 64 threads), `bn = 8` rows/TG (`4` rows/SG), `grid = (1, N/8, 1)`. Each lane reads **2 `uint32` packs = 16 Q4 weights** $\Rightarrow$ `block_size = 512` K-elems/iter | **`load_vector` pre-scaling trick** (`quantized.h:77-85`): divides `x[4i+{0,1,2,3}]` by `{1, 16, 256, 4096}` once and accumulates `sum(x)`. Then `qdot` (`lines 180-189`) masks 4 nibbles out of a `uint16` with `& 0x000f, & 0x00f0, & 0x0f00, & 0xf000` **with ZERO bit-shifts!** Final `scale * accum + sum * bias`, reduced via `simd_sum`. |
| **$M = 1$, small $K \in \{64, 128\}$** | **`affine_qmv_quad`** (`quantized.cpp:405-461`, `quantized.h:579-633`) | `tg = (32, 1, 1)` (8 quadgroups), `64` rows/TG, `quad_sum` reduction | Avoids wasting 32 lanes when $K \le 128$. |
| **$M = 2..3$** (thin-GEMM / small spec verify on M4) | **`affine_qmv_wide`** (`quantized.cpp:544-637`, `quantized.h:909-1000`) *(enabled on gen 15+ for affine)* | `tg = (32, 2, 1)`, `k_lanes = 8` $\Rightarrow$ 4 rows/SG = `8` rows/TG, `vecs_per_tg <= 8` | Streams weights **once**, dequantizing each group in **8-value sub-chunks** (`U w_dq[8]`) and reusing across all `M` input vectors in registers! Reduces each vector across its `8` `k_lanes` via `simd_shuffle_down(4, 2, 1)`. Cuts weight bandwidth by **$M\times$** over running `qmv_fast` per row! |
| **$M = 4..16$** (speculative verification $K+1 \in [4,16]$ on M4!) | **`affine_qmv_mma`** (`quantized.cpp:639-809`, `quantized.h:1723-1920`) *(requires `K % 128 == 0`, `N % 16 == 0`, `N,K >= 512`, `N*K >= 2^20` on M4; `M >= 3` on M1-M3, `M >= 4` on M4/NAX)* | `tg = (32, 4, 1)` (`WK = 4` SIMD groups splitting K by `BK = 128`), `BN = 16` cols/TG (`TN = 2`), `TM = 1` ($M \le 8$) or `2` ($M \in [9,16]$), `grid = (N/16, 1, 1)` | Uses **hardware 8×8 `simdgroup_matrix` MMA** (`BaseMMAFrag<float, 8, 8>`) even for $M=4$! Loads packed Q4 weights via `uint4` (128-bit vectorized loads), dequantizes two nibbles at a time using the **FP16 exponent bit-hack** `as_type<half2>(p \| 0x64006400) - half2(1024.0h)` (zero int-to-float instructions!) $\to$ `fma(v, sc, bs)` $\to$ `Frag::mma`, then reduces the 4 `WK` SIMD groups via threadgroup memory. *(On M5 NAX: `affine_qmv_nax` with `WK=8, BN=32`.)* |
| **$M \ge 17$** (prefill, non-batched) | **`affine_qmm_t_splitk`** $\to$ **`affine_qmm_t`** (`quantized.cpp:1393-1530, 1728-1850`, `quantized.h:1121-1254`) | `tg = (32, 2, 2)` (128 threads, `WM=2, WN=2`), `BM=32` (or `64` if `M` even mult of 32 and `tgs >= 160`), `BN=32`, `BK=32`. `split_k` targets ~512 TGs when `M*N` tile count is small | Steel `BlockMMA` with threadgroup-staged `Xs` (`BlockLoader`) and on-the-fly dequantized `Ws` (`QuantizedBlockLoader`, `quantized.h:459-576`) into threadgroup memory (`BK_padded = BK + 16/sizeof(T)` for bank-conflict avoidance). *(On M5 NAX: `affine_qmm_t_nax` with `BM=64, BN=64, BK=64` or optional `MLX_ENABLE_INT8_QMM` int8 MMA path `qmm_int_nax`.)* |

**Key takeaway for our custom Metal engine on M4**:
- For $M = 1$ decode: `qmv_fast`'s **pre-scaled `x` + shiftless nibble masking** (`& 0x000f / 0x00f0 / 0x0f00 / 0xf000`) and 2-pack (`16` weights/lane, `block_size=512`) inner loop is the gold standard to match or beat.
- For **MTP speculative verification ($M = 2..8$)**, naive $M=1$ GEMV re-reads weights $M$ times and wastes the entire speedup! MLX's exact crossover on M4 is:
  - $M = 2..3$: **`qmv_wide`** (register-reused dequantized 8-weight sub-chunks across $M$ vectors, `k_lanes=8`).
  - $M = 4..16$: **`qmv_mma`** (hardware 8×8 `simdgroup_matrix` MMA with the `0x6400` FP16 bit-hack dequant + `WK=4` split-K reduction in threadgroup memory).
  - Note: for `in_proj_a` and `in_proj_b` ($N = 32$), $N \cdot K < 2^{20}$ so they bypass `qmv_mma` and hit `qmv_wide` — or even better, fusing `in_proj_qkv` + `in_proj_z` + `in_proj_a` + `in_proj_b` into a single `[12352, D]` projection eliminates 3 kernel launches per DeltaNet layer (72 launches/token)!
