# qwen-go-brrr — Phase 1 Architecture & Compatibility Spec

Grounded in:
- Source dissections: [`llamacpp_qwen35_metal.md`](./llamacpp_qwen35_metal.md) and [`qwen35_arch_and_mlx.md`](./qwen35_arch_and_mlx.md)
- Empirical M4 Metal silicon measurements (`metal_probe`: `105.8 GB/s` ceiling, `11.84 GiB` recommended working set; `kernel_bench`: `104.4 GB/s` Q4 GEMV, `2.58×` chunkwise WY/MMA DeltaNet prefill at `T=8192`).

---

## 1. Where Existing Engines Leave Real Performance on the Table

Both `llama.cpp` and `mlx-lm` are surprisingly strong baselines for Qwen3.5 on Apple Silicon, so beating them by $\ge 20\%$ end-to-end requires attacking four specific, source-verified gaps rather than rewriting solved primitives:

| Gap | `mlx-lm` (0.32.2) | `llama.cpp` (`4ce0974e`) | `qwen-go-brrr` Design |
| :--- | :--- | :--- | :--- |
| **1. MTP `lm_head` Bandwidth Trap (84% of MTP draft!)** | Strips `mtp.*` completely; crashes (`ValueError`) on any Qwen3.5 speculation | Supports `draft-mtp`, but scans full 248K `lm_head` (`358 MB` = 84% of draft cost) unless a `d2t` tensor is supplied | **Frequency-ranked 32K `d2t` shortlist** sliced directly from tied `embed_tokens` (0 retraining): cuts MTP `lm_head` from `3.47 ms` $\to$ **`0.45 ms` (7.7×)** |
| **2. Hybrid Adaptive Drafting + Zero-Copy Replay** | Blocked (`ArraysCache.is_trimmable() == False`) | `rs_replay` enabled **only** for `draft-mtp`; `ngram-*` falls back to ~50 MiB checkpoint copy/restore on rejection; no unified n-gram + MTP drafter | **Single `rs_replay` loop** combining zero-cost bounded n-gram (copied code/diffs/XML tool syntax) + `d2t`-shortlisted native MTP (novel code/reasoning), gated dynamically by acceptance rate |
| **3. Thin-GEMM Verification ($K = 2..8$)** | `qmv_wide` ($K=2..3$), `qmv_mma` ($K=4..16$) | `Q4_K` has a **$K=2$ cliff** (`rows_min=3` $\to$ reads weights twice on 1-token MTP verify!); `Q4_0` engages `mul_mv_mma_blk` at $K=2$ | **Unified Q4_g64 format** with register-direct `simdgroup_matrix` MMA for ALL $K \in [2..8]$ (no $K=2$ cliff!) + fused `in_proj_qkvzba` (`[12352, D]`, saving 72 launches/step) |
| **4. Long-Context Prefill (DeltaNet + Thinking Strip)** | Sequential step-wise DeltaNet loop even on prefill; server checkpoints pre-`<think>` via `deepcopy` | Sequential step-wise DeltaNet loop even on prefill; discrete `PARTIAL_ONLY` checkpoints at user boundaries | **Chunkwise WY/MMA DeltaNet prefill** (`2.58×` already measured at `T=8192`, FP32 state, `1.1e-5` max diff) + exact pre-`<think>` 49 MiB checkpointing |

---

## 2. Locked v1 Model & Tensor Contract (`Qwen/Qwen3.5-4B`, extensible to `9B`)

- **Weight format (v1):** Affine **Q4 group-64** (`4.50 bpw`: `W_q` `[N, K/8]` `uint32` + `W_sb` `[N, K/64]` `half2`), keeping all 1D norms, `conv1d` (`[8192, 4]` channels-last), `A_log` (**FP32**), and `dt_bias` unquantized.
- **Vision tower:** Strip all `model.visual.*` at conversion/load time (`-667 MB` BF16 / `~280 MB` Q4).
- **Tied embeddings (`4B`):** Single shared Q4 buffer for `embed_tokens` and `lm_head` (`357.6 MB`), plus a contiguous **32K `d2t` row-slice** (`46.0 MB`) for ultra-fast MTP drafting (either a compact cached slice or indexed rows).
- **Fused DeltaNet input projection:** Concatenate `in_proj_qkv` (`8192`), `in_proj_z` (`4096`), `in_proj_a` (`32`), `in_proj_b` (`32`) into one `[12352, D]` matrix at load time (1 launch instead of 4 across 24 layers = 72 fewer dispatches/step).
- **Two RMSNorm conventions (never mix!):**
  - **Zero-centered (`1 + w` folded at load time):** `input_layernorm`, `post_attention_layernorm`, `language_model.norm`, `q_norm`, `k_norm`, and all 7 `mtp.*` norms.
  - **Standard gated (`w` as-is, FP32, norm-before-gate):** `linear_attn.norm` (`[128]`), followed by `precise_swiglu(x, z)`.
- **Full Gated Attention (`layers {3,7,11,15,19,23,27,31}` + `mtp.layers.0`):**
  - `q_proj` (`[8192, D]`): reshaped `[16, 512]` and split per head into `[Q(256), gate(256)]`.
  - Per-head `q_norm` / `k_norm` before half-split (NeoX) partial RoPE (`dims = 64`, `theta = 1e7`).
  - Dense Q4_g64 KV cache (`576 MiB @ 64K` across 8 layers; `+72 MiB @ 64K` for MTP's 1 layer).

---

## 3. Compatibility Matrix (Verified Non-Colliding)

| Pair of Techniques | Interaction & Resolution |
| :--- | :--- |
| **Q4 weights + Native MTP + `d2t` shortlist** | Exact lossless target distribution: MTP drafts from top-32K shortlist (or falls back if needed); trunk verifies against the **full 248K `lm_head`** using exact rejection sampling / greedy match. Zero output distribution drift! |
| **Bounded n-gram + Native MTP + `rs_replay`** | Both drafters feed candidate tokens $d_1 \dots d_K$ into the **exact same** `rs_replay` verifier (`r_l` widened to `3 + K + 1` raw pre-conv QKV cols, single 48 MiB FP32 `s_l`, `spk/spv/spgb` pending buffers). When n-gram finds a match of length $\ge 2$ (copied code/XML tool tags), use n-gram (0 ms draft cost); otherwise chain $K=2..3$ steps of `d2t`-MTP. |
| **Speculative rejection + off-by-one commit** | Verifying known token $x$ + draft $a,b,c,d$: if $a,b$ accepted, $c$ rejected, replacement $r$ sampled $\Rightarrow$ commit **$x,a,b$** (`rs_pend = 3`), next step consumes $r$. If all 4 accepted + bonus $e$ $\Rightarrow$ commit **$x,a,b,c,d$** (`rs_pend = 5`), next step consumes $e$. MTP's own 1-layer KV cache trims cleanly to match! |
| **Chunkwise WY/MMA prefill + FP32 state** | Keep persistent state `S` in **FP32** (`1.1e-5` output diff vs sequential FP32 at `T=8192`), only use FP16 inside MMA tile staging. Switch to sequential packed-btree kernel for short tails ($T < 32$ and decode/verify $K=1..8$). |
| **Qwen3.5 `<think>` stripping + Prefix cache** | Match longest common token prefix of the actual serialized prompt. Keep **1 live state + up to 2 lightweight checkpoints** (`~49 MiB` each, skipping full-attn KV since KV is trivially trimmable by logical length!): place checkpoint right before `<|im_start|>assistant\n` (`rfind_think_start`). Normal append-only tool calls reuse live state with zero copy. |
| **Apple7 (M1 8 GB) vs Apple9 (M4 16 GB)** | Cap kernel threadgroup SRAM $\le 18\text{ KiB}$ (our `V_tile=16` WY kernel uses `17.1 KiB`; decode kernels use `0–6 KiB`) and keep register pressure low on Apple7 where there is no Dynamic Caching. Validate zero swap under `recommendedMaxWorkingSetSize` on both chips. |

---

## 4. Phase 0 Gate Before Phase 2 Coding

Before writing the full C++20 runtime (`engine/`), Phase 0 benchmarks (`bench_mlx.py` and `bench_llamacpp.py`) must record:
1. Exact `llama.cpp` vs `mlx-lm` `pp`/`tg` numbers across 4K / 16K / 32K and all 4 speculation regimes (`copied_diff`, `novel_code`, `json_tools`, `reasoning`).
2. Empirical confirmation of `llama.cpp`'s `Q4_K_M` $K=2$ (`mtp_k1`) vs $K=4$ (`mtp_k3`) vs `ngram-mod` behavior and draft acceptance rates.
3. Exact multi-turn wall-clock penalty of `<think>` stripping in `mlx-lm` vs `llama-server`.
