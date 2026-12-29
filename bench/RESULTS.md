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

## 3. Context Scaling & Memory Footprint

| Context | `mlx-lm` (Q4 KV) | `llama.cpp` `mtp_k3` (Q4 KV) | **`qgb_engine`** (20K FP16 KV preallocated) |
| :--- | :---: | :---: | :---: |
| **`ctx_4096`** (4,175 tok) | `33.7 t/s`, peak `4,260 MiB` | `33.4 t/s` (`22.6s` pp), rss `3,778 MiB` | **`54.7 t/s`** (`19.7s` pp), **`3,246 MiB` GPU alloc** |
| **`ctx_16384`** (16,463 tok) | `27.4 t/s`, peak `4,776 MiB` | `25.1 t/s` (`100.4s` pp), rss `3,804 MiB` | **`37.8 t/s`** (`needle=True`), **`3,246 MiB` GPU alloc** |

---

## 4. What Made It Fast (Architecture Summary)

1. **Zero-copy `mmap` Q4_g64_split layout (`engine/include/qgb_format.h`):** Strips all 297 `visual.*` tensors, fuses `in_proj_qkv+z+a+b` (`[12352, 2560]`), `qkv_proj` (`[10240, 2560]`), and `gate_up_proj` (`[18432, 2560]`) (120 fewer Metal dispatches/step), and uses `Q4_0` split-half nibble packing so a single buffer drives all three matmul tiers:
   - `M=1`: coalesced `uint4` `q4_g64_split_gemv_k1` (`103.9 GB/s` = 98% of M4 ceiling).
   - `M=2..16`: zero-shmem register-direct `thread_elements()` `q4_g64_split_reg_mma` (`1.56×` M8/M1, zero `Q4_K` $K=2$ cliff).
   - `M>16`: `32×64×32` hardware MMA `q4_g64_split_gemm_prefill`.
2. **Zero-RAM `49,152`-row BPE `d2t` MTP shortlist (`q4_g64_split_shortlist_k1`):** Slices rows `0..49151` + 32 special tokens (`248044..248075`) straight from tied `embed_tokens` (0 extra RAM, 97.5%–98.3% coding/English/JSON coverage, **5.1× less MTP `lm_head` bandwidth**).
3. **Hybrid Bounded N-gram + Native MTP inside a single zero-copy `rs_replay` verifier (`deltanet_conv1d_replay` + `gdn_step_replay_f32`):** Zero-cost up-to-`K=7` n-gram drafts on copied code/XML tool tags with adaptive cooldown into `K=4` native MTP on novel code/reasoning, zero 48 MiB rollback copies.
4. **Chunkwise WY/MMA DeltaNet prefill (`gdn_wy_prep_mma_c32` + `gdn_wy_recur_h16_c32`) + Tiled FlashAttention-2 prefill (`flash_attn_prefill_gqa_f16`) + Split-KV GQA FlashDecoding (`attn_gqa_splitkv_*`):** 4 Q heads share each KV vector in 1 KiB SRAM (`4×` less KV decode reads, 32 splits saturating M4/M1 cores).
5. **Pre-`<think>` 49 MiB DeltaNet Checkpointing:** Automatically snapshots recurrent state right before `<think>` (`248068`), preserving `8,253 / 8,255` cached tokens across Qwen3.5's chat-template thinking strip on Turn 3.
