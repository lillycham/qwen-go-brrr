# Phase 0 Baseline Report — `Qwen/Qwen3.5-4B` on Apple M4 (16 GB)

- **Hardware**: Apple M4, 16 GB unified RAM (`11.84 GiB` recommended GPU working set), `105.8 GB/s` empirical read-only Metal ceiling (`metal_probe`).
- **Baselines**:
  - `mlx-lm 0.32.2` / `mlx 0.33.0` on `mlx-community/Qwen3.5-4B-MLX-4bit` (`32f3e8ec`), Q4 KV (`kv_bits=4, g64`).
  - `llama.cpp` (`4ce0974e`, Metal embedded) on `unsloth/Qwen3.5-4B-MTP-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf`, `86835bf9`), `-fa on -ctk q4_0 -ctv q4_0 --ctx-checkpoints 8 --checkpoint-min-step 0`.
- **Raw data**: `bench/results/baseline_mlx_q4kv.json`, `bench/results/baseline_llamacpp.json`.

---

## 1. Cold Context Scaling (4K / 16K / 32K)

| Prompt (Tokens) | `mlx-lm` (Q4 KV) | `llama.cpp` `base` (Q4 KV) | `llama.cpp` `mtp_k3` (Q4 KV) |
| :--- | :---: | :---: | :---: |
| **`ctx_4096`** (4,175) | pp `287.7` t/s (`14.5s`), tg **`33.7`** t/s, peak `4,260 MiB` | pp `208.0` t/s (`20.1s`), tg `24.5` t/s, rss `3,405 MiB` | pp `184.8` t/s (`22.6s`), tg `33.4` t/s (`24/27`), rss `3,778 MiB` |
| **`ctx_16384`** (16,463) | pp `259.0` t/s (`63.6s`), tg **`27.4`** t/s, peak `4,776 MiB` | pp `178.0` t/s (`92.5s`), tg `20.2` t/s, rss `3,431 MiB` | pp `163.9` t/s (`100.4s`), tg `25.1` t/s (`31/39`), rss `3,804 MiB` |
| **`ctx_32768`** (32,847) | pp `186.3` t/s (`176.3s`), tg **`13.0`** t/s, peak **`5,944 MiB`** (+641 MiB swap!) | pp `149.4` t/s (`219.8s`), tg `16.6` t/s, rss **`3,467 MiB`** | pp `134.7` t/s (`243.8s`), tg **`19.1`** t/s (`32/39`), rss `3,710 MiB` |

*(`ctx_4096` needle was `False` across all backends because the model emitted a `<tool_call> read_file` for `module_011.mm` instead of reading it from the inline prompt; `ctx_16384` and `ctx_32768` both returned the exact needle `0x6B2E8EBBu`.)*

---

## 2. Four Speculation Regimes

| Regime | `mlx-lm` (no spec) | `llama.cpp` `base` | `llama.cpp` `mtp_k1` ($K=2$) | `llama.cpp` `mtp_k3` ($K=4$) | `llama.cpp` `ngram-mod` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`copied_diff`** | `27.3` t/s | `25.6` t/s | `23.3` t/s (`17/17` = **100%**) | **`35.6`** t/s (`24/27` = **88.9%**) | `24.8` t/s (no hits) |
| **`novel_code`** | **`31.0`** t/s | `22.2` t/s | `21.3` t/s (`168/215` = 78.1%) | `25.1` t/s (`240/427` = 56.2%) | `21.3` t/s (no hits) |
| **`json_tools`** | `36.5` t/s | `23.5` t/s | `24.2` t/s (`29/29` = **100%**) | **`37.6`** t/s (`43/45` = **95.6%**) | `23.3` t/s (no hits) |
| **`reasoning`** | **`33.0`** t/s | `21.8` t/s | `22.1` t/s (`119/140` = 85.0%) | `28.9` t/s (`182/264` = 68.9%) | `22.2` t/s (no hits) |

---

## 3. Multi-Turn Agent Session (8K Context + `<think>` Stripping)

| Turn | `mlx-lm` (naive `make_prompt_cache`) | `llama.cpp` `base` (`--ctx-checkpoints 8`) | `llama.cpp` `mtp_k3` |
| :--- | :---: | :---: | :---: |
| `turn1_user_initial` (8,255 tok) | `44.0s` (`26.2` t/s, cold) | `49.1s` (`20.8` t/s, cold) | `50.2s` (`30.1` t/s, `92/103`) |
| `turn2_tool_append` (+451 tok) | `47.5s` (**FULL REPREFILL**) | `9.1s` (`cache=8251`, `20.8` t/s) | **`7.5s`** (`29.0` t/s, `91/105`) |
| `turn3_new_user_after_think` (lcp=8,253) | `52.8s` (**FULL REPREFILL**) | `9.1s` (`cache=8251`, `20.8` t/s) | **`7.9s`** (`26.6` t/s, `88/114`) |
| `turn4_tool_append_2` (+128 tok) | `53.3s` (**FULL REPREFILL**) | `3.5s` (`cache=8727`, `21.4` t/s) | **`2.9s`** (`27.6` t/s, `38/48`) |
| **Total 4-Turn Session Wall Time** | **`197.6s`** | **`70.8s`** | **`68.5s`** |

---

## 4. Key Empirical Findings & Verified Headroom for `qwen-go-brrr`

1. **Qwen3.5-4B's native MTP layer is extraordinarily accurate**: **88.9%–95.6%** draft acceptance on `copied_diff` and `json_tools`, **77%–89%** across all 4 multi-turn agent turns, and **56%–69%** even on fresh `novel_code` and `reasoning`.
2. **`llama.cpp`'s `Q4_K` $K=2$ cliff is empirically real**: `mtp_k1` achieved **100% acceptance** (`17/17` on `copied_diff`, `29/29` on `json_tools`) yet ran *slower* than `base` (`23.3` vs `25.6` t/s) because `mul_mv_mma` for `Q4_K` requires $K \ge 3$ and falls back to double-reading weights.
3. **`llama.cpp`'s `mtp_k3` is crippled by scanning the full 248K `lm_head` (`358 MB` × 3 = `1.07 GB`/step)**: our `scripts/build_d2t_shortlist.py` proved that the first `32,768` contiguous BPE rows (`0..32767` + 9 specials) cover **95.9%–97.1%** of all tokens across all 4 regimes (`49,152` covers **97.3%–98.3%**). Because `Qwen3.5-4B` has tied embeddings, slicing rows `0..32767` directly from offset 0 of `embed_tokens` costs **zero extra RAM** and cuts MTP `lm_head` time **7.6×** (`3.47 ms -> 0.45 ms`).
4. **Raw Metal kernel headroom is massive**:
   - `llama.cpp` `Q4_K_M` base decode only achieves `~65 GB/s` (`24.5` t/s) — **61%** of our M4 ceiling.
   - Our `q4_g64_gemv_k1` already hits **`103.1–103.9 GB/s` (98% of M4 ceiling)**, and our register-direct `thread_elements()` `q4_g64_reg_mma_m8` hits **`1.56×` M8/M1** with `0.00e+00` parity.
   - Our FP16-MMA Chunkwise WY DeltaNet (`C=32`, FP32 state) already beats sequential Metal DeltaNet by **`2.40×` at `T=8192`** (`3,880 ms -> 1,614 ms` across 24 layers, `1.1e-5` max diff).
5. **Memory discipline matters critically for 8 GB M1**: `mlx-lm` spiked to `5,944 MiB` + `641 MiB` swap at 32K, whereas `llama.cpp` held `3,467 MiB` RSS. Our Q4_g64 engine targets **~3.1–3.5 GiB** at 64K with zero swap.
