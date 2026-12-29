# `qwen-go-brrr` (`qgb_engine`) — Phase 2 Head-to-Head Benchmark Report

- **Target Model:** `Qwen/Qwen3.5-4B` (text-only Q4_g64, vision stripped, tied embeddings + native trained MTP layer packed into a single zero-copy `mmap` file `models/qwen35-4b-q4g64-mtp.qgb`, `2.27 GiB`).
- **Hardware:** Apple M4 MacBook Air (16 GB unified memory, `105.8 GB/s` empirical Metal ceiling).
- **Correctness Verified:**
  - **16 / 16** exact greedy token match vs `mlx-lm` on identical Q4 weights (`cos = 0.9951–0.999999` across embed, DeltaNet L0/L1, Full Attn L3/L7, L31, and top-5 logits).
  - **128 / 128** exact bit-for-bit greedy token match between serial `M=1` decode and speculative Hybrid N-gram + Native MTP (`K=3` and `K=4`, `49,152`-row zero-RAM shortlist) + zero-copy `rs_replay`.
  - **16K long-context needle retrieval:** `needle=True` (`0x6B2E8EBBu`).
- **Cold Load Time:** **`89.2 ms`** (zero-copy `mmap` + Metal binary archive cache) vs `23,091 ms` on `mlx-lm` (**259× faster startup**).

---

## 1. Four Agent Speculation Regimes (Identical Prompts & Greedy Sampling)

| Regime | `mlx-lm` (Q4 KV) | `llama.cpp` `base` (Q4 KV) | `llama.cpp` `mtp_k3` (Q4 KV) | **`qgb_engine`** (Hybrid N-gram + MTP K=4 + 49K Shortlist) | Speedup vs Fastest Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`copied_diff`** (256 gen) | `27.3 t/s` (`25.06s`) | `25.6 t/s` (`17.41s`*) | `35.6 t/s` | **`90.1 t/s`** (**`15.49s`**, `205/279`, 25 n-gram) | **`2.53×` decode**, **`-38.2%` wall** vs `mlx-lm` |
| **`novel_code`** (384 gen) | `31.0 t/s` (`15.46s`) | `22.2 t/s` (`20.31s`) | `25.1 t/s` (`18.35s`) | **`70.1 t/s`** (**`7.53s`**, `273/512`, 23 n-gram) | **`2.26×` decode**, **`-51.3%` wall (`2.05×` faster!)** |
| **`json_tools`** (59 gen) | `36.5 t/s` (`17.60s`) | `23.5 t/s` (`18.35s`) | `37.6 t/s` (`18.46s`) | **`69.0 t/s`** (**`13.54s`**, `43/72`, 4 n-gram) | **`1.84×` decode**, **`-23.1%` wall** |
| **`reasoning`** (275 gen) | `33.0 t/s` (`11.25s`) | `21.8 t/s` (`14.93s`) | `28.9 t/s` (`12.47s`) | **`69.3 t/s`** (**`6.03s`**, `194/359`, 13 n-gram) | **`2.10×` decode**, **`-46.4%` wall (`1.87×` faster!)** |

*\*`llama.cpp` emitted early EOS (34 tok) on `copied_diff`; both `mlx-lm` and `qgb_engine` generated the full 256-token edit.*

---

## 2. Multi-Turn 8K Agent Session (With Qwen3.5 `<think>` Stripping)

| Turn | `mlx-lm` (naive cache) | `llama.cpp` `base` | `llama.cpp` `mtp_k3` | **`qgb_engine`** (Pre-`<think>` 49 MiB Ckpt) | vs `llama.cpp` `mtp_k3` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `turn1_user_initial` (8,255 tok) | `44.04s` (`26.2 t/s`) | `49.11s` (`20.8 t/s`) | `50.25s` (`30.1 t/s`) | **`41.80s`** (**`50.4 t/s`**) | **`-16.8%` wall**, **`1.67×` decode** |
| `turn2_tool_append` (+453 tok) | `47.52s` (re-prefill) | `9.07s` (`20.8 t/s`) | `7.45s` (`29.0 t/s`) | **`5.56s`** (`cache=8253`, **`47.6 t/s`**) | **`-25.4%` wall**, **`1.64×` decode** |
| `turn3_new_user_after_think` | `52.80s` (re-prefill) | `9.13s` (`20.8 t/s`) | `7.91s` (`26.6 t/s`) | **`6.04s`** (`cache=8253`, **`44.5 t/s`**) | **`-23.6%` wall**, **`1.67×` decode** |
| `turn4_tool_append_2` (+130 tok) | `53.25s` (re-prefill) | `3.47s` (`21.4 t/s`) | `2.91s` (`27.6 t/s`) | **`2.11s`** (`cache=8729`, **`48.0 t/s`**) | **`-27.5%` wall**, **`1.74×` decode** |
| **Warm Agent Loop (Turns 2–4)** | `153.57s` | `21.67s` | `18.27s` | **`13.71s`** | **`-25.0%` wall** (**`11.2×` vs `mlx-lm`**) |
| **Total 4-Turn Session Wall** | `197.61s` | `70.78s` | `68.52s` | **`55.51s`** | **`-19.0%` total** (**`3.56×` vs `mlx-lm`**) |

---

## 3. Context Scaling & Memory Footprint (M4 16 GB & M1 8 GB `mirai`)

With per-token **`Q4_g64` KV cache** (`10.125 KiB/token` across all 8 trunk + 1 MTP full-attention layers, **3.56× smaller** than FP16) + **T-shared Split-KV Q4 FlashDecoding** + **Q4 FlashAttention-2 prefill**:

| Machine / Context | Max Seq Preallocated | GPU Allocated | Swap Used | Prefill | Decode (`M=1` / Spec `K=4`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **M4 16 GB** (`ctx_4096`, 4,175 tok) | `65,536` (64K) | `3,164.7 MiB` | `0.00M` | `230.6 t/s` | **`71.2 t/s`** (spec `K=4`) | Identifies `module_011.mm` via `<tool_call>` |
| **M4 16 GB** (`bench`, 8,192 tok) | `65,536` (64K) | `3,164.7 MiB` | `0.00M` | `201.4 t/s` | `29.0 t/s` (`M=1` serial) | `34.4 ms/tok` at 8K |
| **M4 16 GB** (`ctx_16384`, 16,463 tok) | `65,536` (64K) | `3,164.7 MiB` | `0.00M` | `155.7 t/s` | `24.7 t/s`* (spec `K=4`) | **`needle=True`** (`0x6B2E8EBBu`) |
| **M4 16 GB** (OpenAI HTTP tool-call, `T=0.6`) | `8,192` | `2,597.7 MiB` | `0.00M` | `250.8 t/s` | **`70.1 t/s`** (sampled spec) | Exact `<think>` + `<tool_call>` JSON |
| **M1 8 GB (`mirai`)** (`spec-parity`, 64K) | `65,536` (64K) | **`3,164.3 MiB`** | **`0.00M`** | — | `23.0 t/s` → **`36.5 t/s`** | **`128 / 128` exact match** |
| **M1 8 GB (`mirai`)** (sampled `T=0.7`, 64K) | `65,536` (64K) | **`3,164.3 MiB`** | **`0.00M`** | — | **`30.3 t/s`** (sampled spec) | Exact Leviathan rejection sampling |
| **M1 8 GB (`mirai`)** (4K inside 64K) | `65,536` (64K) | **`3,164.3 MiB`** | **`0.00M`** | **`169.2 t/s`** | `22.4 t/s` (`M=1` serial) | `1.38×` faster pp (`24.2s` vs `33.4s`), `0.00M` swap |
| **M1 8 GB (`mirai`)** (8K inside 64K) | `65,536` (64K) | **`3,164.3 MiB`** | **`0.00M`** | **`155.0 t/s`** | `21.0 t/s` (`M=1` serial) | `52.9s` cold 8K pp on 8 GB M1, `0.00M` swap |
| **M1 8 GB (`mirai`)** (128K fit test!) | **`131,072` (128K)** | **`3,812.3 MiB`** | **`0.00M`** | `142.7 t/s` | `22.6 t/s` (`M=1` serial) | Fits inside M1's `5.33 GiB` limit with `1.5 GiB` spare |

*\*Measured thermally hot immediately after 123s of back-to-back 4K + 16K prefill on fanless M4 Air; `attn_gqa_splitkv_q4_stage1` was subsequently unrolled to eliminate dynamic-index register spilling.*

---

## 4. What Made It Fast (Architecture Summary)

1. **Zero-copy `mmap` Q4_g64_split layout (`engine/include/qgb_format.h`):** Strips all 297 `visual.*` tensors, fuses `in_proj_qkv+z+a+b` (`[12352, 2560]`), `qkv_proj` (`[10240, 2560]`), and `gate_up_proj` (`[18432, 2560]`) (120 fewer Metal dispatches/step), and uses `Q4_0` split-half nibble packing so a single buffer drives all three matmul tiers:
   - `M=1`: coalesced `uint4` `q4_g64_split_gemv_k1` (`103.9 GB/s` = 98% of M4 ceiling).
   - `M=2..16`: zero-shmem register-direct `thread_elements()` `q4_g64_split_reg_mma` (`1.56×` M8/M1 on M4, `1.30×` on M1).
   - `M>16`: `64×64×64` hardware MMA `q4_g64_split_gemm_prefill` (`uchar4` unpack, 16 KiB SRAM, direct register store, zero `sh_O` — `2.58 TFLOPS` on M4 / `1.49 TFLOPS` on M1, `+12%` M4 / `+33%` M1 over `32×64×32`).
2. **Per-Token `Q4_g64` KV Cache + T-Shared Split-KV + 8-SG Q4 FlashAttention-2 (`attn_prep_kv_rope_q4`, `attn_gqa_splitkv_q4_stage1`, `flash_attn_prefill_gqa_q4`):** Quantizes K and V per-token into 4 groups of 64 with half-rounded scale/bias directly during RoPE (`precise::sincos`), shrinking KV from `36 KiB/tok` to **`10.125 KiB/tok`** (64K = `648 MiB`, 128K = `1.27 GiB`) so both 64K and 128K run with **zero swap on an 8 GB M1**. Prefill FA2 uses 8 SIMD groups (`acc_O[2][4]` = 16 float regs/thread, eliminating stack spilling), 1-step `uchar4` Q4 KV dequant, bank-conflict-free `[264]` SRAM stride, and direct register epilogue (`3.0×–3.5×` faster on M4, `2.9×–4.1×` faster on M1).
3. **Zero-RAM `49,152`-row BPE `d2t` MTP shortlist (`q4_g64_split_shortlist_k1`):** Slices rows `0..49151` + 32 special tokens (`248044..248075`) straight from tied `embed_tokens` (0 extra RAM, 97.5%–98.3% coding/English/JSON coverage, **5.1× less MTP `lm_head` bandwidth**).
4. **Hybrid Bounded N-gram + Native MTP with Exact Lossless Speculative Rejection Sampling (`topk8_softmax_f32_rows`):** Supports both deterministic greedy (`temp=0`) and exact Leviathan et al. speculative rejection sampling (`temp`, `top_p`, `top_k`, `seed`) via 32-TG GPU online `(m, l)` + top-256 extraction, sharing the same zero-copy `rs_replay` verifier (`deltanet_conv1d_replay` + `gdn_step_replay_f32`).
5. **Pre-`<think>` 49 MiB DeltaNet Checkpointing + OpenAI HTTP Server (`server/qgb_server.py`):** Automatically snapshots recurrent state right before `<think>` (`248068`), strictly prunes stale checkpoints whenever KV is overwritten, and exposes `/v1/chat/completions` (SSE streaming + `<think>` → `reasoning_content` + `<tool_call>` XML → OpenAI `tool_calls` JSON).
