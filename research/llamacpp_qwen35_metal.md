# Upstream `llama.cpp` Qwen3.5 + Metal Implementation Analysis (Apple7 / M1 & Apple9 / M4)

- **Upstream commit inspected**: `4ce0974e706b419540b3b3e94d08210963761654` (`2026-12-28`, `ggml-org/llama.cpp`)
- **Local sparse checkout**: `/Volumes/Storage/devel/qwen-go-brrr/research/refs/llama.cpp`
- **Target hardware**: Apple7 (M1 family) and Apple9 (M4 family)

---

## 1. Gated DeltaNet Metal Kernel (`gated_delta_net.metal`)

**Primary files**:
- Kernel: `ggml/src/ggml-metal/kernels/gated_delta_net.metal` (lines 1–326; active implementation `#if 1` lines 8–215)
- Dispatch: `ggml/src/ggml-metal/ggml-metal-ops.cpp:2084-2207` (`ggml_metal_op_gated_delta_net`)
- Pipeline selection: `ggml/src/ggml-metal/ggml-metal-device.cpp:775-814` (`ggml_metal_library_get_pipeline_gated_delta_net`)
- Op capability check: `ggml/src/ggml-metal/ggml-metal-device.m:2054-2055`
- Kernel args struct: `ggml/src/ggml-metal/ggml-metal-impl.h:1030-1078` (`ggml_metal_kargs_gated_delta_net`)
- Fusion check: `ggml/src/ggml-metal/ggml-metal-fusion.cpp:251-315` (`ggml_metal_fusion_check_gdn_cache`)
- Public GGML op spec: `ggml/include/ggml.h:2485-2533` (`ggml_gated_delta_net_ext`)

### 1.1 Function Constants & Kernel Argument Layout

Compile-time specialization via Metal function constants (`gated_delta_net.metal:3-6`, `ggml-metal-impl.h:137`):

| Constant | Index | Type | Meaning |
| --- | --- | --- | --- |
| `FC_gated_delta_net_ne20` (`S_v`) | `1600` | `short` | Head state dimension $S_v = S_k$ (`op->src[2]->ne[0]`, e.g. `128` for Qwen3.5) |
| `FC_gated_delta_net_ne30` (`G`) | `1601` | `short` | Gate width (`op->src[3]->ne[0]`): `1` for scalar gate (Qwen3.5 GDN), `S_v` for vector gate (KDA) |
| `FC_gated_delta_net_K` (`K`) | `1602` | `short` | Snapshot count (`ggml_get_op_params_i32(op, 0)`): `1` for `ggml_gated_delta_net_ext` (including `rs_replay`); `>1` for deprecated multi-snapshot mode |
| `FC_gated_delta_net_rep` | `1603` | `bool` | Replay enabled (`op->src[6] != nullptr`) |

`ggml_metal_kargs_gated_delta_net` (`ggml-metal-impl.h:1030-1078`, 264 bytes) passes:
- Shapes & byte strides of `q` (`src[0]`: `ne00..ne03`, `nb00..nb03`), `k` (`src[1]`: `ne10..ne13`, `nb10..nb13`), `v` (`src[2]`: `ne20..ne23`, `nb20..nb23`), and `dst` (`ne0..ne3`, `nb0..nb3`).
- Element token-strides `ns02 = nb02/4`, `ns12 = nb12/4`, `ns22 = nb22/4`.
- Cache-fusion stride `nb_out` (`0` = unfused, snapshots appended after attention output; `>0` = `dst_cache->nb[2] / sizeof(float)` when fused with trailing `CPY`).
- Replay metadata: `n_pend` (`op_params[1]`), `keep` (`op_params[2]`), and byte strides `nb61..nb63` (`pend_k`), `nb71..nb73` (`pend_v`), `nb81..nb83` (`pend_gb`).

Buffer bindings (`ggml-metal-ops.cpp:2188-2200`): `0: args`, `1: q`, `2: k`, `3: v`, `4: g`, `5: b`, `6: s`, `7: dst`, `8: dst_fuse`, `9: pk`, `10: pv`, `11: pgb`, `12: n_rep`.

### 1.2 Threadgroup / SIMD Layout & Register Footprint

- **Pipeline selection** (`ggml-metal-device.cpp:788-795`): `nsg = S_v / 32` (asserted `S_v % 32 == 0`). Explicit host-name instantiations exist only for `NSG ∈ {1, 2, 4}` (`kernel_gated_delta_net_f32_{1,2,4}`, lines 212–214), covering `S_v ∈ {32, 64, 128}`.
- **Dispatch geometry** (`ggml-metal-ops.cpp:2204`):
  - Grid (threadgroups): `(S_v / NSG, H_v, n_seqs)`
  - Threadgroup size: `(32, NSG, 1)` → `32 * NSG` threads (`NSG` SIMD groups of 32 lanes).
- **Coordinate mapping** (`gated_delta_net.metal:31-39`):
  - `tx = tpitg.x` (`0..31`, lane within SIMD group)
  - `ty = tpitg.y` (`0..NSG-1`, SIMD group index)
  - `i23 = tgpig.z` (sequence `B`)
  - `i21 = tgpig.y` (value head `H_v`)
  - `i20 = tgpig.x * NSG + ty` (state row index within `0..S_v-1`)
  - `i01 = i21 % args.ne01`, `i11 = i21 % args.ne11` (**tiled modulo** GQA-style head broadcast of `Q`/`K` across `H_v`, not repeat-interleaved — see `[TAG_GGML_GDN_BCAST]` at `ggml.h:2485`).
- **Register usage (Qwen3.5: $S_v = 128 \implies \text{NSG} = 4$)**:
  - Threadgroup size = `32 × 4 = 128` threads; `32` threadgroups per `(head, seq)`.
  - Each thread holds `float ls[NSG]` = **4 FP32 registers** (`16 B`) representing 4 contiguous columns `is = tx * 4 + j` (`j = 0..3`) of row `i20` of the state matrix.
  - One SIMD group (32 lanes) owns **one entire 128-float row** of $S$ (`512 B` in registers); one threadgroup owns 4 rows (`2 KiB` in registers).
  - **Zero threadgroup (shared) memory** is allocated; all reductions are purely intra-SIMD-group `simd_sum()`.
  - Total live state registers per thread are very small (`ls[4]` + ~10–15 scalar/pointer registers), ensuring high occupancy on both Apple7 (M1) and Apple9 (M4, Dynamic Caching).

### 1.3 State Matrix Indexing & Precision

- **Transposed contiguous-row layout** (`gated_delta_net.metal:43-53`):
  - Logical tensor shape: `[S_v, S_v, H_v, n_seqs]` (`ne[0]` fastest).
  - Stored transposed as $M[i_{20}][i_s] = S[i_s][i_{20}]$, so row $i_{20}$ is contiguous in device memory:
    ```metal
    state_in_base = (i23 * args.ne21 + i21) * S_v * S_v + i20 * S_v;
    ls[j] = s_ptr[tx * NSG + j]; // j = 0..NSG-1
    ```
  - Note: lines 216–326 (`#else`) retain a commented-out non-transposed `float4` variant (`s_ptr[is * S_v]` strided by `S_v`); upstream notes *"no performance improvement, so keep the above version for now"*.
- **100% FP32 end-to-end on Metal**:
  - `ggml-metal-device.m:2055`: `op->src[0]->type == GGML_TYPE_F32` (Metal rejects BF16 GDN inputs even though `ggml.h:2495` permits BF16 on other backends).
  - `ggml-metal-device.cpp:790`: `GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32)`.
  - `src/llama-model.cpp:3197-3198`: recurrent cache tensors `r_l` (conv history) and `s_l` (state) are hardcoded to `GGML_TYPE_F32`.
  - `src/models/qwen35.cpp:416-417`: explicitly switches `ggml_set_compute_type(ctx0, GGML_TYPE_F32)` across the entire linear-attention sub-block (gates, conv, L2 norm, GDN, gated norm).
  - All state storage, `exp(g)`, dot products `simd_sum`, and rank-1 updates execute in FP32.

### 1.4 Exact Equations & Recurrent Replay Path

For each step $t$, with state row $\mathbf{m}_{i_{20}} \in \mathbb{R}^{S_v}$ held in registers across the 32 lanes of a SIMD group:

1. **Decay + state-key projection** (`lines 139-158`):
   - Qwen3.5 scalar gate ($G = 1$):
     $$\mathbf{m}_{i_{20}} \leftarrow e^{g_t} \, \mathbf{m}_{i_{20}}, \qquad s_k = \sum_{i_s=0}^{S_v-1} m_{i_{20}, i_s} \, k_{t, i_s} \quad (\text{via } \texttt{simd\_sum})$$
   - KDA vector gate ($G = S_v$): $m_{i_{20}, i_s} \leftarrow e^{g_{t, i_s}} m_{i_{20}, i_s}$ per element before dot product.
2. **Delta error & rank-1 state update** (`lines 160-169`):
   $$d_{i_{20}} = (v_{t, i_{20}} - s_k) \, \beta_t, \qquad \mathbf{m}_{i_{20}} \leftarrow \mathbf{m}_{i_{20}} + d_{i_{20}} \, \mathbf{k}_t$$
3. **Query readout** (`lines 168-175`, skipped during replay):
   $$y_{t, i_{20}} = \frac{1}{\sqrt{S_v}} \sum_{i_s=0}^{S_v-1} m_{i_{20}, i_s} \, q_{t, i_s}, \qquad \text{written by lane } \texttt{tx == 0} \text{ to } \texttt{dst\_attn}[t \cdot H_v \cdot S_v]$$

**Replay path (`FC_gated_delta_net_rep == true`, lines 81–134)**:
- Reads `n_r = ((const int32_t *) n_rep)[i23]`.
- Loops `for (int t = 0; t < n_r; t++)`, reading `k_t` from `pk`, `v_t` from `pv`, `g_t` from `pgb + t*nb82`, and `beta_t` from `pgb + (args.n_pend + t)*nb82`.
- Executes steps (1) and (2) only — **no query dot product, no attention write**.
- If `args.keep != 0` (`lines 127-133`), **immediately writes the post-replay committed state `ls` to `state_out`** before executing the new-token loop (`t = 0..args.ne22-1`). Thus the new tokens update `ls` purely in registers to emit logits while the durable cache keeps the pre-ubatch committed state.

### 1.5 Handling $K = 1$ vs $K > 1$, Prefill / Speculative Verify, and Cache Fusion

- **Snapshot count `K` (`FC_gated_delta_net_K`)**:
  - `K == 1` (standard decode/prefill and `rs_replay` via `ggml_gated_delta_net_ext`): writes final state once after the `t` loop (`lines 197-203`), unless `FC_gated_delta_net_rep && args.keep` already wrote the post-replay state.
  - `K > 1` (deprecated multi-snapshot path `ggml_gated_delta_net`): inside the token loop (`lines 184-193`), computes `target_slot = ne22 - 1 - t`; if `0 <= target_slot < K`, writes `ls` to slot `target_slot` (slot `0` = final state, slot `s` = `s` tokens back).
- **GDN + CPY fusion (`GGML_METAL_FUSION_GDN_CACHE`, `ggml-metal-ops.cpp:2110-2127`, `ggml-metal-fusion.cpp:256-315`)**:
  - When a `GATED_DELTA_NET` node is immediately followed by `GGML_OP_CPY` copying the state tail into the allocated recurrent cache (`s_l`), Metal elides the `CPY` kernel (`n_fuse = 2`), binds the cache view as `dst_fuse`, and sets `args.nb_out = dst_cache->nb[2] / sizeof(float)`. The kernel writes directly into `s_l`.
- **Prefill & speculative verify (`ne22 > 1`)**:
  - **There is NO chunked parallel WY / simdgroup-MMA prefill kernel for Gated DeltaNet on Metal** (contrast Mamba-2's `kernel_ssm_scan_ssd_mma_f32` in `ssm.metal:306-450`).
  - `kernel_gated_delta_net_impl` runs a **strictly sequential `for (short t = 0; t < args.ne22; t++)` loop** over the ubatch tokens in registers.
  - **Why this is great for speculative verify ($K = 2..8$) and still decent for short prefills**: the $S_v \times S_v$ state matrix (`128 × 128 × 4 B = 64 KiB/head`, e.g. `2 MiB/layer` for 32 heads) is loaded from DRAM **once** and written back **once** across all `n_r + ne22` tokens! For speculative verification of $K = 4..8$ tokens, state memory traffic is completely amortized — the state stays resident in registers for the entire verify pass. For long prefills (`ne22 = 512`), however, compute is bound by scalar FP32 FMA + `simd_sum` latency rather than matrix units.

---

## 2. Recurrent Memory, Conv1d History, Replay Rollback & Prefix Reuse

**Primary files**:
- `src/llama-memory-recurrent.h` & `src/llama-memory-recurrent.cpp`
- `src/llama-memory-hybrid.cpp` (pairs `llama_kv_cache` for full-attn layers with `llama_memory_recurrent` for GDN layers)
- `src/llama-context.cpp:201-216`
- `src/llama-graph.cpp:578-635, 4506-4709`
- `src/models/delta-net-base.cpp:53-334`
- `tools/server/server-context.cpp:3034-3110, 4295-4331, 4580-4695, 4765-4972, 5410-5470`

### 2.1 Enabling `rs_replay` vs Legacy Snapshots vs Checkpointing

In `src/llama-context.cpp:201-215`:
```cpp
cparams.n_rs_seq = params.n_rs_seq;
if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
    cparams.n_rs_seq = 0;
}
cparams.rs_replay = cparams.n_rs_seq > 0 && (
    model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || ...);
```
`llm_arch_supports_rs_rollback` (`src/llama-arch.cpp:1574-1599`) returns `true` for `LLM_ARCH_QWEN35` and `LLM_ARCH_QWEN35MOE`.

> **Critical upstream subtlety**: How is `params.n_rs_seq` populated by `llama-server` / `llama-cli`?
> In `common/common.cpp:2345`, `cparams.n_rs_seq = params.speculative.need_n_rs_seq()`.
> In `common/common.h:427-438`:
> ```cpp
> uint32_t need_n_rs_seq() const {
>     bool needs_rs_seq = std::any_of(types.begin(), types.end(), [&](auto t) {
>         return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP     ||
>                t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3  ||
>                t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
>                t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
>                t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
>                t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
>     });
>     return needs_rs_seq ? draft.n_max : 0u;
> }
> ```
> **Consequence**: `rs_replay` is automatically enabled for `draft-mtp` (and Eagle3/DFlash/etc.), with `n_rs_seq = draft.n_max`, **but stays `0` for `ngram-*` and `draft-simple`!** When `n_rs_seq == 0`, `common_context_can_seq_rm` (`common/common.cpp:2186-2215`) classifies Qwen3.5 as `COMMON_CONTEXT_SEQ_RM_TYPE_FULL`, forcing `llama-server` to fall back to **speculative checkpointing** (`slot.spec_ckpt.update_tgt` / `load_tgt` with `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`, copying the entire recurrent state on every verify step with partial rejection + re-running accepted tokens on replay — see `server-context.cpp:4306-4325, 5429-5460`)!

### 2.2 Tensor Layouts & Conv1d History Retention

For Qwen3.5 (`ssm_d_conv = 4`, so `d_conv - 1 = 3` raw pre-conv QKV vectors per recurrent layer):
- `hparams.n_embd_r()` (`src/llama-hparams.cpp:248`): `(d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state) = 3 * conv_channels`.
- `hparams.n_embd_s()` (`src/llama-hparams.cpp:285`): `ssm_d_state * ssm_d_inner = S_v * S_v * H_v`.

Buffer allocation in `llama_memory_recurrent::llama_memory_recurrent` (`llama-memory-recurrent.cpp:107-142`):

| Tensor | Standard (`rs_replay = false`, `n_rs_seq = 0`) | With `rs_replay = true` (`n_pend = n_rs_seq + 1`) |
| --- | --- | --- |
| `r_l[il]` (conv1d history) | `[3 * conv_channels, mem_size]` (F32); reshaped `[3, conv_channels, n_seqs]` (time-major per channel) | `[(3 + n_pend) * conv_channels, mem_size]` (F32); reshaped `[conv_channels, 3 + n_pend, n_seqs]` (**channels-first** `[window(3) \| pending(n_pend)]`) |
| `s_l[il]` (GDN state) | `[S_v^2 * H_v, mem_size]` (F32) | `[S_v^2 * H_v, mem_size]` (**1 state plane**, NOT `1 + n_rs_seq` planes!) |
| `spk_l[il]` | `nullptr` | `[S_k * H_k * n_pend, mem_size]` (F32) |
| `spv_l[il]` | `nullptr` | `[S_v * H_v * n_pend, mem_size]` (F32) |
| `spgb_l[il]` | `nullptr` | `[g0 * H_v * 2 * n_pend, mem_size]` (F32: `0..n_pend-1` gates, `n_pend..2*n_pend-1` betas) |

Memory savings of `rs_replay` vs multi-snapshot rollback (e.g. `n_rs_seq = 4`, `S_v = 128`, `H_v = 32`, 24 recurrent layers):
- Multi-snapshot would need `4` extra state planes: `4 × 24 × 32 × 128² × 4 B = 192 MiB` per sequence.
- `rs_replay` keeps **0 extra state planes**, adding only `n_pend = 5` columns of `r_l` + `spk/spv/spgb` ≈ `24 × 5 × (2 × 8192 + 64) × 4 B ≈ 7.9 MiB` per sequence (**24× smaller**!).

### 2.3 Exact Speculative Rollback & Deferred Commit Protocol (`[TAG_RECURRENT_REPLAY]`)

Per-cell metadata (`llama-memory-recurrent.h:93-106`):
- `cell.rs_max`: max rollback distance supported from the last ubatch (`n_seq_tokens - 1` if `n_seq_tokens <= n_rs_seq + 1`, else `0`).
- `cell.rs_pend`: number of uncommitted pending tokens currently stored in `r_l[3..]` and `spk/spv/spgb`.
- `cell.rs_rep`: number of pending tokens the *current* ubatch must replay before processing its own tokens.

Step-by-step trace for verifying `1` target token + `d` draft tokens (`n_seq_tokens = d + 1`, with `2 <= n_seq_tokens <= n_rs_seq + 1`):
1. **Batch splitting (`llama-memory-hybrid.cpp:98`)**: `balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0)` ensures the trailing `n_rs_seq + 1` tokens of each sequence stay in the same ubatch (`[TAG_RECURRENT_ROLLBACK_SPLITS]`).
2. **`find_slot` (`llama-memory-recurrent.cpp:730-735`)**:
   - `cell.rs_max = (n_seq_tokens <= n_rs_seq + 1) ? n_seq_tokens - 1 : 0;`
   - `cell.rs_rep = (cell.src >= 0) ? cell.rs_pend : 0;`
   - `cell.rs_pend = (cell.rs_max > 0) ? n_seq_tokens : 0;`
3. **`set_input_rep` (`llama-graph.cpp:594-618`)**:
   - Sets `rep_n[s] = cell.rs_rep` (number of kept pending tokens from the previous ubatch).
   - Sets `rep_cols[s][c] = n_rep + c` for `c = 0, 1, 2`. Because `r_l` holds `[old_win(0..2) | prev_pending(3..3+n_pend-1)]`, indexing `[n_rep, n_rep+1, n_rep+2]` selects the exact 3 raw pre-conv QKV vectors immediately preceding the new ubatch!
4. **Conv1d replay (`delta-net-base.cpp:142-208`, `build_conv_state_replay`)**:
   - Gathers `win = ggml_get_rows(hist, rep_cols_r)` (`[conv_channels, 3, n_seqs]`).
   - Concatenates `cols = ggml_concat(win, qkv_mixed, dim=1)` (`[conv_channels, 3 + n_seq_tokens, n_seqs]`), then `conv_input = ggml_cont(ggml_transpose(cols))` for `ggml_ssm_conv`.
   - Note the `rs_replay_keep(cparams, n_seq_tokens)` rule (`delta-net-base.cpp:138-140`): `keep = (n_seq_tokens >= 2 && n_seq_tokens <= n_rs_seq + 1)`.
   - Writes `n_dst = keep ? 3 + n_seq_tokens : 3` trailing columns of `cols` back into `r_l` at `kv_head`. When `keep == true`, `win(3)` is committed into columns `0..2` and the `n_seq_tokens` new raw QKV vectors are stashed in columns `3..2+n_seq_tokens`.
5. **GDN replay & deferred commit (`delta-net-base.cpp:210-300`, `build_recurrent_attn_replay`)**:
   - Gathers copies of `spk`, `spv`, `spgb` (with `gathered = true` so `store_inputs()` cannot race with the GDN kernel reading them).
   - Calls `ggml_gated_delta_net_ext(..., pk, pv, pgb, inp->rep_n, keep)`.
   - Inside `gated_delta_net.metal`, the kernel replays `0..n_rep-1` from `pk/pv/pgb`, writes the **post-replay committed state** back to `s_l` (if `keep == true`), then runs the `n_seq_tokens` new tokens in registers to produce attention outputs.
   - `store_inputs()` copies the new tokens' post-conv L2-normed `k`, post-conv `v`, `g`, `b` into `spk_l/spv_l/spgb_l`.
   - Because every ubatch builds the exact same graph nodes regardless of `n_rep`, the backend scheduler never re-allocates or re-plans (`delta-net-base.cpp:136-137`).
6. **Rollback on rejection (`llama-memory-recurrent.cpp:240-264`, `seq_rm`)**:
   - When `k` draft tokens are rejected (`rollback = cell.pos - (p0 - 1)` with `1 <= rollback <= cell.rs_max`):
     ```cpp
     cell.rs_pend -= rollback;
     cell.rs_max = 0;          // single-use rollback per ubatch
     cell.pos = p0 - 1;
     return true;
     ```
   - **Zero GPU copies, zero state restoration!** The rejected tokens simply sit unread past `cell.rs_pend`, and the next step replays only the accepted prefix.
   - Note: `seq_rm` rejects rollback if `cell.seq_id.size() > 1` (shared sequence cell) or if called twice without an intervening decode (`cell.rs_max == 0`).

### 2.4 Limitations & Overhead in Multi-Turn Prefix Reuse

Because `llama_memory_recurrent` compresses all prior history into a single fixed-size state per cell and `seq_rm` cannot roll back beyond `cell.rs_max` (at most `n_rs_seq` tokens from the last short ubatch):
1. **`--cache-reuse` (KV shifting) is unconditionally disabled** (`server-context.cpp:1567-1569`), because recurrent states are position-coupled via cumulative decays and cannot have interior token spans excised.
2. **Discrete Context Checkpoints (`server-context.cpp:3034-3110, 4638-4680, 4765-4972`)**:
   - For Qwen3.5, `llama-server` enables context checkpoints whenever `--ctx-checkpoints > 0` (default `32`, min spacing `--checkpoint-min-step = 8192` tokens, RAM budget `--cache-ram = 8192` MiB).
   - Checkpoints call `update_tgt(..., LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)`. Crucially, `llama_kv_cache::state_write` (`src/llama-kv-cache.cpp:2533`) **skips all non-SWA full-attention KV layers** under `PARTIAL_ONLY`, so a Qwen3.5 checkpoint serializes **only** the recurrent layers (`r_l`, `s_l`, and if `rs_replay`, `spk/spv/spgb`) — keeping checkpoint size constant with sequence length!
   - **Exact per-checkpoint RAM footprint** (FP32 `s_l` + `r_l`, `n_rs_seq = 0`):
     - Per recurrent layer: $S_v^2 H_v \cdot 4 + 3 (2 S_k H_k + S_v H_v) \cdot 4$ bytes.
     - Example Qwen3.5-4B (`24` recurrent layers, `H_k = 16`, `H_v = 32`, `S_v = 128`): `24 × (2.0 MiB + 96 KiB) ≈ 50.25 MiB` per checkpoint (32 checkpoints ≈ `1.6 GiB` host RAM).
     - Example Qwen3.5-9B (`24` recurrent layers, `H_k = 16`, `H_v = 32`, `S_v = 128`): `~50.25 MiB` per checkpoint.
     - Example Qwen3.5-27B (`48` recurrent layers, `H_k = 16`, `H_v = 48`, `S_v = 128`): `48 × (3.0 MiB + 120 KiB) ≈ 149.6 MiB` per checkpoint.
   - **Placement & re-prefill penalty**: `llama-server` splits prompt batches to place checkpoints at: (a) user-message start spans (the last user message, or spaced by `checkpoint_min_step`), and (b) offsets `4 + n_ubatch` and `4` tokens before prompt end (`server-context.cpp:4881-4909`).
   - **Limitation**: If a subsequent turn edits an earlier message or diverges at a position between checkpoints, `slot.prompt.get_reuse` rolls back to the latest checkpoint with `n_tokens <= n_past` and **must re-prefill every token between that checkpoint and the new prompt end**. If no checkpoint precedes the divergence point (e.g. system prompt edit or `--ctx-checkpoints 0`), it forces **full prompt re-processing** (`server-context.cpp:4660-4663`). Additionally, saving each checkpoint requires a synchronous device-to-host readback of all recurrent layers (~50–150 MiB).

---

## 3. Metal Q4_0 / Q4_K GEMV (`mul_mv`), Few-Row MMA (`mul_mv_mma`), and GEMM (`mul_mm` / `mul_mm_id`)

**Primary files**:
- Dispatch waterfall: `ggml/src/ggml-metal/ggml-metal-ops.cpp:2661-3260`
- Threshold predicates: `ggml/src/ggml-metal/ggml-metal-common.cpp:35-170`
- Pipeline & tiling selection: `ggml/src/ggml-metal/ggml-metal-device.cpp:846-1470`
- Hardware capabilities: `ggml/src/ggml-metal/ggml-metal-device.m:1117-1245`
- Kernels: `kernels/mul_mv.metal`, `kernels/mul_mv_mma.metal`, `kernels/mul_mm.metal`, `kernels/dequantize.h`
- Constants: `ggml/src/ggml-metal/ggml-metal-impl.h:8-119`

### 3.1 Exact Dispatch Waterfall for Batch Size $K = \text{ne11}$ (Speculative Verify $K = 2..8$)

In `ggml_metal_op_mul_mat_impl` (`ggml-metal-ops.cpp:2845-3020`), for dense `GGML_OP_MUL_MAT` with `src1->type == GGML_TYPE_F32`, non-transposed, 16-byte-aligned `src1` strides, and `has_simdgroup_mm == true` (both Apple7 M1 and Apple9 M4):

| Priority | Predicate | Q4_0 Active $K$ | Q4_K Active $K$ | Kernel Family |
| --- | --- | --- | --- | --- |
| 1 | `use_fwht` | Hadamard-hinted only | Hadamard-hinted only | `kernel_fwht_*` |
| **2** | **`has_simdgroup_mm && use_mma(op)`** (`ggml-metal-common.cpp:130-165`) | **$K \in [2, 16]$** (`ne00 % 32 == 0`) | **$K \in [3, 16]$** (`ne00 % 64 == 0`) | **`kernel_mul_mv_mma_*`** (supports fused `+ ADD` residual!) |
| 3 | Small-batch `mul_mv_ext` (`ggml-metal-ops.cpp:2878-2906`) | Fallback only if `use_mma` false, $K \in [2, 8]$, `ne00 % 128 == 0` | Fallback only if `use_mma` false, $K \in [4, 8]$, `ne00 % 128 == 0` | `kernel_mul_mv_ext_*` |
| **4** | **`use_mm(op, has_simdgroup_mm)`** (`ggml-metal-common.cpp:35-42`: `ne11 > 8 && ne00 >= 32`) | **$K \ge 17$** (or $K \ge 9$ if `use_mma` ineligible) | **$K \ge 17$** (or $K \ge 9$ if `use_mma` ineligible) | **`kernel_mul_mm_*`** (64×32 `simdgroup_matrix`) |
| **5** | Fallback `ggml_metal_op_mul_mat_mv` | **$K = 1$** | **$K = 1$ AND $K = 2$** (!) | **`kernel_mul_mv_*`** |

> **Key finding for speculative verification ($K = 2..8$)**:
> - `llama.cpp` does **NOT** switch directly from `mul_mv` to 64×32 `mul_mm` at $K = 2..8$! Instead, upstream introduced a dedicated **`mul_mv_mma`** ("few-row MMA") tier covering **$K \in [2, 16]$ for Q4_0** and **$K \in [3, 16]$ for Q4_K**, pushing the `mul_mm` handoff up to **$K \ge 17$** (`GGML_METAL_MMA_ROWS_MAX = 16`, `ggml-metal-common.cpp:53`).
> - **Watch out for Q4_K at $K = 2$**: `ggml_metal_mul_mv_mma_rows_min(Q4_K) == 3` (`ggml-metal-common.cpp:140, 147`) and `mul_mv_ext` for Q4_K requires `ne11 >= 4` (`ggml-metal-ops.cpp:2903`). Thus at **$K = 2$** (e.g. verifying 1 draft token with Q4_K weights), Metal falls all the way back to `kernel_mul_mv_q4_K_f32` dispatched with `tgpig.y = 0..1` (reading the weight matrix **twice** from DRAM!). At $K \ge 3$ (2+ draft tokens), Q4_K engages `kernel_mul_mv_mma_q4_K_f32`, reading each weight once across all $K$ tokens. For Q4_0, `mul_mv_mma` engages immediately at $K = 2$.

### 3.2 Kernel-by-Kernel Dissection: Tiling & Dequantization Strategy

#### A. Single-Token GEMV (`kernel_mul_mv`, $K = 1$)
- **Q4_0** (`mul_mv.metal:85-100, 218-304, 465-475`; `ggml-metal-impl.h:36-37`):
  - `N_R0_Q4_0 = 4`, `N_SG_Q4_0 = 2` → 64 threads/TG, **8 output rows/TG**, zero shmem.
  - Within each 32-lane SIMD group (`NQ = 16`), 16 lane pairs step through `ib += 16` (`512` weights/iter). Each lane owns half a Q4_0 block (`16` weights: `il = (tiisg % 2) * 8`).
  - **Shift-free dequantization (`mul_mv.metal:275-283, 92-99`)**: Pre-scales the 16 input floats `yl` by `1, 1/256, 1/16, 1/4096` and accumulates `sumy`, then multiplies raw masked `uint16_t` nibbles (`0x000F`, `0x0F00`, `0x00F0`, `0xF000`) directly into 4 accumulators `acc[0..3]` across `NR0 = 4` rows, factoring `-8.0f * sumy` and `d` out once per half-block! Final reduction via `simd_sum(sumf[row])`.
- **Q4_K** (`mul_mv.metal:1630-1749`; `ggml-metal-impl.h:66-67`):
  - `N_R0_Q4_K = 2`, `N_SG_Q4_K = 2` → 64 threads/TG, **4 output rows/TG**, zero shmem.
  - 32 lanes split as `ix = tiisg/8` (`0..3`, 4 super-blocks of 256 weights in parallel), `iq = (tiisg%8)/4` (`0..1`), `ir = tiisg%4` (`0..3`). Each lane loads 32 input floats (`yl[16]`, `yh[16]`), computes 4 sub-block `sumy[4]`, unpacks 6-bit scales/mins via `kmask1=0x3f3f, kmask2=0x0f0f, kmask3=0xc0c0`, uses the same shift-free `1/256` and `1/16` nibble trick across 2 rows (`NR0 = 2`), and finishes with `simd_sum`.

#### B. Few-Row MMA (`kernel_mul_mv_mma`, $K = 2..16$ Q4_0 / $K = 3..16$ Q4_K)
- **Tiling & K-split** (`ggml-metal-device.cpp:881-996`, `mul_mv_mma.metal:11-110`):
  - Output tile per threadgroup: **`(8 * NT) × (8 * RT)`**, where `RT = (ne11 > 8) ? 2 : 1` (`8` or `16` src1 rows) and `NT ∈ {1, 2, 4}` (`8, 16, 32` src0 rows).
  - **K-split across `NSG` simdgroups**: `ne01 <= 64 → NSG = 32`; `ne01 <= 6144 → NSG = 16`; `ne01 > 6144 → NSG = 8` (halved to fit `n_steps` and `maxTotalThreadsPerThreadgroup`). `NT` is halved from `4` until `smem <= 16 KiB` and `ne01 / (8*NT) >= 128` threadgroups.
  - Shared memory reduction buffer: `NSG * NT * RT * 64 * 4 B` (one `8×8` float tile per `(sg, nt, rt)`), summed across `NSG` in `mul_mv_mma_store`, with **compile-time fused `+ src2` residual add** (`FC_mul_mv_mma_add`, `GGML_METAL_FUSION_MUL_MAT_ADD`).
- **Q4_0 specialized kernel (`kernel_mul_mv_mma_blk<NT, RT, mul_mv_mma_q4_0>`, `mul_mv_mma.metal:116-302`)**:
  - Directly populates `simdgroup_half8x8 ma` and `simdgroup_float8x8 mb` **purely in registers (zero threadgroup staging!)** using the exact Apple Silicon 8×8 lane mapping: `fm = ((l/4)&4) + ((l/2)%4)`, `fn = ((l/4)&2)*2 + (l%2)*2`.
  - **Software-pipelined 1-block prefetch**: issues `load_mma_blk_a` + `load_mma_blk_b` for `ib + NSG` before executing the 4 MMA steps on block `ib`.
  - **Bit-OR FP16 dequantization (`mul_mv_mma_1024_plus`, lines 58–64, 136–144)**: constructs exact normal half values via `as_type<half2>((qq & mask) | 0x6400) - (1024.0h + zero)` (avoiding integer-to-float conversion and Metal subnormal FTZ), keeps high nibbles unshifted (`16*q`) while pre-scaling `b1` by `1/16`, runs 4 `simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t])` instructions per 32-weight block, then scales the FP32 accumulator by `dc[t]` once per block (`fma(dc[t], mp, acc)`).
- **Q4_K generic MMA kernel (`kernel_mul_mv_mma_gen<NT, RT, block_q4_K, QK_NL, dequantize_q4_K>`, `mul_mv_mma.metal:654-753`)**:
  - Steps K in 64-weight chunks (`nch = ne00 / 64`). Each lane dequantizes 16 weights via `dequantize_q4_K` into `float4x4 w`, then issues **8 `simdgroup_float8x8` MMA ops per `NT × RT`** directly from registers (no shmem staging for `A`/`B`).

#### C. Full Thin-GEMM / Prefill (`kernel_mul_mm`, $K \ge 17$, or $K \ge 9$ if `use_mma` ineligible)
- **Tiling** (`mul_mm.metal:40-267`, `ggml-metal-device.cpp:1023-1110`):
  - Threadgroup: **`4` simdgroups (`128` threads)** computing a **`64 × 32`** (`NR0 × NR1`) output tile, iterating K in **`NK = 32`** steps.
  - Simdgroups form a `2 × 2` grid (`sgitg % 2`, `sgitg / 2`), each owning a `32 × 16` sub-tile held in `simdgroup_float8x8 mc[8]` (`4 × 2` tiles), fed by `ma[4]` and `mb[2]` (`4` outer products per `NK = 32` step).
  - **Dequantization & shmem staging**: Each of the 128 threads dequantizes 16 weights (`NL0 = NK/16 = 2` threads per row across `64` rows) via `dequantize_q4_0` or `dequantize_q4_K` into `S0_4x4` (**`half4x4`** by default; `bfloat4x4` with `prec_bf16`, `float4x4` with `prec_f32`) and writes into swizzled `8×8` blocks in `sa` (`64×32×2 B = 4096 B`) while staging `src1` into `sb` (`32×32×2 B = 2048 B`). Total `smem = 6144 B` (`8192 B` when `bc_out = true` to stage output bounds check; `12288 B` for `prec_f32`).

#### D. MoE Expert Matmul (`mul_mm_id` vs `mul_mv_id`, e.g. Qwen3.5-35B-A3B)
- **Threshold** (`ggml-metal-common.cpp:44-50`): `ggml_metal_op_mul_mat_id_use_mm` switches from `mul_mv_id` to `mul_mm_id` at **`ne21 >= 32`** (`n_tokens >= 32`, `ne00 >= 64`, `ne02 <= 1024`).
- **Implication for speculative verify ($K = 2..8$) on Qwen3.5 MoE**: `MUL_MAT_ID` has **NO `mul_mv_mma` path**! At $K = 2..8$, MoE expert FFN projections run `kernel_mul_mv_id_q4_0_f32` / `kernel_mul_mv_id_q4_K_f32` (`N_R0_ID_Q4_K = 4` for short rows, `ggml-metal-impl.h:109`), dispatching `ne20 * ne21` independent mat-vec slices in `tgpig.z`.
- At `ne21 >= 32`, `ggml_metal_op_mul_mat_id_impl` (`ggml-metal-ops.cpp:3103-3201`) runs a 3-kernel pipeline: `kernel_mul_mm_id_map0` (buckets token-expert pairs into 32-row expert tiles) + `kernel_mul_mm_id_zero` → barrier → `kernel_mul_mm_id` (`64×32` tiles, 128 threads, skips simdgroups 2–3 when `nr1 <= 16` via `sg_active`).

### 3.3 Apple7 (M1) vs Apple9 (M4) Differences in `ggml-metal`

- **Feature flags (`ggml-metal-device.m:1117-1180`)**:
  - **Both M1 (Apple7) and M4 (Apple9)** set `has_simdgroup_reduction = true`, `has_simdgroup_mm = true`, `has_bfloat = true` (Apple6+), `has_unified_memory = true`.
  - **Metal 4 Tensor API (`mul_mm_tensor.metal` / `fa_tensor.metal`) is DISABLED on both M1 and M4**: `ggml_metal_has_tensor` (`ggml-metal-device.m:1130-1141`) enables `has_tensor` by default **only on `MTLGPUFamilyApple10` (M5 / A19+)** (comment explicitly notes *"M4, M4 Max: no significant difference"*), unless overridden with `GGML_METAL_TENSOR_ENABLE=1`.
- **Where Apple7 vs Apple9 differ in dispatch**:
  - **Flash Attention decode (`fa_vec`) tuning table** (`ggml-metal-tuning.cpp:16-685`, `ggml-metal-ops.cpp:4270`): `fa_vec_pick(gpu_family, dtype, dk, dv, ne11, ne01)` selects `(nsg, nwg)` per GPU family. For Qwen3.5 full-attention `dk = dv = 256`:
    - `Q4_0` KV: both Apple7 (`lines 57-58`) and Apple9 (`lines 498-499`) select `{nsg=1, nwg=4}`.
    - `Q8_0` KV: Apple7 (`lines 200-201`) uses `{1, 2}` (short) / `{2, 4}` (long), whereas Apple9 (`lines 674-675`) uses `{1, 4}` for both.
    - `F16` KV: Apple9 (`lines 462-466`) has explicit tuned entries (`{1, 2}`, `{2, 2}`, `{1, 1}`), while Apple7 falls back to baseline defaults.
  - **Microarchitecture**: M4's Dynamic Caching dynamically allocates register files vs threadgroup memory, which particularly benefits `mul_mv_mma` (high live register count `acc[RT][NT][2]` + `mp[RT][NT]` + prefetch buffers) and `mul_mm` (`6–8 KiB` shmem).

---

## 4. Qwen3.5 Model Graph (`src/models/qwen35.cpp` & `qwen35moe.cpp`)

**Primary files**: `src/models/qwen35.cpp` (lines 1–731), `src/models/qwen35moe.cpp` (lines 1–797), `src/models/delta-net-base.cpp`, `src/models/models.h:14-18`.

### 4.1 Model Family & Hybrid Layer Schedule

- **Dense (`qwen35.cpp:25-30`)**: 24L (`0.8B` @ `n_embd=1024`, `2B`), 32L (`4B` @ `n_embd=2560`, `9B`), 64L (`27B`).
- **MoE (`qwen35moe.cpp:28-33`)**: 40L (`35B-A3B`), 48L (`122B-A10B`), 60L (`397B-A17B`).
- **Layer types (`qwen35.cpp:17-23`)**: Reads `attention.recurrent_layers` if present; otherwise defaults to `full_attn_interval = 4` (3 Gated DeltaNet layers followed by 1 Gated Full Attention layer: `is_recr[i] = (i < n_layer) && ((i + 1) % 4 != 0)`). Any MTP layers (`i >= n_layer`) are strictly flagged non-recurrent.

### 4.2 Exact Op Sequence — Gated DeltaNet Layer (`build_layer_attn_linear`, `qwen35.cpp:392-533`)

1. Pre-norm: `cur = RMSNorm(inpL, attn_norm)` (fused `RMS_NORM + MUL` on Metal).
2. Projections (`build_qkvz`, lines 270–300):
   - Supports **fused `wqkv_z`** (`[n_embd, 2*key_dim + 2*value_dim]`, single GEMV/MMA, split via `ggml_view_3d`/`2d` into `qkv_mixed` and `z`) or legacy separate `wqkv` + `wqkv_gate`.
3. Switch compute type to **F32** (`lines 416-417`).
4. Gate & beta projections (`lines 419-449`):
   - Supports **fused `ssm_beta_alpha_cat`** (`[n_embd, 2*n_v_heads]`) or separate `ssm_beta` + `ssm_alpha`.
   - `beta = sigmoid(beta)` (`[1, H_v, n_seq_tokens, n_seqs]`).
   - `gate = mul(softplus(add(alpha, ssm_dt)), ssm_a)` where `ssm_a = -exp(A_log)`, reshaped `[1, H_v, n_seq_tokens, n_seqs]`.
5. Causal Conv1d + SiLU (`lines 458-470`):
   - `conv_input = build_conv_state(...)` (standard 3-col concat or `rs_replay` window gather + concat + history store).
   - `conv_qkv_mix = silu(ggml_ssm_conv(conv_input, ssm_conv1d))` — **fused into a single Metal kernel (`GGML_METAL_FUSION_SSM_CONV_SILU`, `FC_ssm_conv_silu = true`, `kernel_ssm_conv_f32_f32[_batched]_4` in `ssm.metal:38-161`)**!
6. Strided views for `q_conv` (`[S_k, H_k, T, B]`), `k_conv`, `v_conv` (`[S_v, H_v, T, B]`) (`lines 477-493`).
7. L2 normalization on Q and K (`lines 502-503`, `models.h:14-18`):
   - `build_gdn_l2_norm(ctx0, x, eps)` computes `ggml_scale(ggml_rms_norm(x, eps / S_k), 1 / sqrt(S_k))` — **fused on Metal via `GGML_METAL_FUSION_NORM_SCALE`**!
8. Gated DeltaNet recurrence (`line 513`, `build_recurrent_attn`):
   - Runs `ggml_gated_delta_net_ext` (with `rs_replay` if active) + fused state store (`GGML_METAL_FUSION_GDN_CACHE` when unfused view matches).
9. Gated RMSNorm (`build_norm_gated`, lines 302–311, 520):
   - `attn_out_norm = mul(RMSNorm(output, ssm_norm), silu(z_2d))`.
10. Restore compute type, output projection `cur = build_lora_mm(ssm_out, final_output)` (`line 529`), residual add (`build_add_act(cur, inpSA)`, fused into `mul_mv_mma` via `GGML_METAL_FUSION_MUL_MAT_ADD` when $K \in [2..16]$!), post-attention RMSNorm (`attn_post_norm`), dense SwiGLU FFN (`LLM_FFN_SILU`, `LLM_FFN_PAR`), residual add.

### 4.3 Exact Op Sequence — Gated Full Attention Layer (`build_layer_attn`, `qwen35.cpp:313-390`)

1. Pre-norm: `cur = RMSNorm(inpL, attn_norm)`.
2. `build_qkv`: `Qcur_full` has doubled width `n_embd_head * 2 * n_head` (interleaving per-head `[Q_h, gate_h]`), alongside GQA `Kcur`, `Vcur`.
3. Strided view split (`lines 334-352`): `Qcur` (offset `0`, stride `2 * n_embd_head`) and `gate` (offset `n_embd_head`, stride `2 * n_embd_head`).
4. Per-head Q/K RMSNorm (`attn_q_norm`, `attn_k_norm`, `lines 340, 345`).
5. MRoPE (`build_rope` with 4-section `rope_sections`, `lines 357-358`).
6. Standard or Flash Attention (`build_attn`, `kq_scale = 1 / sqrt(n_embd_head)`, `lines 365-369`).
7. Output gating (`lines 373-379`): `sigmoid(gate)` reads the strided gate view in-place, multiplies `cur = cur * sigmoid(gate)` per head, reshapes to 2D.
8. Optional last-layer token crop (`inp_out_ids`, `lines 382-384`), output projection `wo`, residual add, post-attn RMSNorm, SwiGLU FFN, residual add.

### 4.4 MTP Layer Support (`graph_mtp`, `qwen35.cpp:115-165, 550-731`)

**YES — Qwen3.5 has full first-class upstream MTP (Multi-Token Prediction) support** for both dense (`qwen35.cpp`) and MoE (`qwen35moe.cpp`):
- Supports `hparams.n_layer_nextn == 1` (`line 554`), stored at `model.layers[n_layer]`.
- Loaded when `ml.load_mtp == true` (automatically enabled by `--spec-type draft-mtp` in `common/common.cpp:2322`, either from tensors embedded in the same GGUF or a sidecar MTP GGUF auto-detected by `blk.<L-1>.nextn.eh_proj.weight` in `common/speculative.cpp:3067`).
- Runs in a dedicated **`LLAMA_CONTEXT_TYPE_MTP`** draft context (`qwen35.cpp:148-158`) with a **plain attention KV cache** covering only layer `il >= hparams.n_layer()` (no recurrent state overhead!).
- **Zero-copy GPU hidden-state handoff (`common/speculative.cpp:2110-2116`, `llama-context.cpp:2899-2915`)**: target context writes `res->t_h_nextn` (post-`output_norm` hidden states) into a GPU-resident device buffer (`llama_set_embeddings_nextn_dev`), synchronized with `ggml_backend_event` so the MTP context reads `h_embd` directly on Metal without CPU round-trips.
- **Exact MTP graph (`qwen35.cpp:611-730`)**:
  1. `e_norm = RMSNorm(tok_embd, nextn.enorm)`, `h_norm = RMSNorm(h_embd, nextn.hnorm)`
  2. `cur = nextn.eh_proj(concat(e_norm, h_norm, dim=0))` (`[2*n_embd, n_embd]`)
  3. One full **Gated Full Attention** block (exact same Q+gate, Q/K RMSNorm, MRoPE, `sigmoid(gate)`, `wo`) + residual + SwiGLU FFN + residual.
  4. Final norm (`nextn.shared_head_norm` fallback `model.output_norm`), saved to `res->t_h_nextn` (for multi-step autoregressive MTP chaining!), cropped to `inp_out_ids`.
  5. LM head (`nextn.shared_head_head` fallback `model.output`) forced to **F32**.
  6. **Optional `d2t` draft-vocabulary trimming (`lines 40-47, 708-728`)**: if a `d2t` index tensor exists, projects only to `n_draft_vocab` logits and scatters them via `ggml_set_rows` into a `-INFINITY`-filled `[n_vocab_full, n_outputs]` tensor!

### 4.5 Tied `lm_head` Handling

In `qwen35.cpp:53-60` (and `qwen35moe.cpp:56-61`):
```cpp
output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);
if (output == NULL) {
    output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
}
```
In `src/llama-model-loader.cpp:1270-1272, 1536-1550`:
- Remaps `tn_tensor` to `LLM_TENSOR_OUTPUT` so device placement / quantization overrides apply as an output head.
- **Zero-copy sharing when on the same buffer type**: `if (flags & TENSOR_DUPLICATED)` looks up `ggml_get_tensor(ctx, "token_embd.weight")` in the target buffer type's `ggml_context`. On Apple Silicon with full GPU offload (`-ngl all`), both `tok_embd` and `output` live in the Metal buffer type, so **`output` returns the exact same `ggml_tensor *` with zero memory duplication**.
- Only when `token_embd` and `output` are placed on *different* buffer types (e.g. `token_embd` on CPU, `output` on Metal) does `ggml_dup_tensor` allocate a second copy.

---

## 5. `llama-server` / `llama-cli` Flags & macOS Build Without Xcode `MetalToolchain`

### 5.1 Exact CLI Flags for Qwen3.5 (`common/arg.cpp`, `common/common.h`)

| Feature | Exact CLI Flags (Env Var) | Default | Notes for Qwen3.5 |
| --- | --- | --- | --- |
| **Flash Attention** | `-fa`, `--flash-attn [on\|off\|auto]` (`LLAMA_ARG_FLASH_ATTN`) | `auto` | Enables Metal `fa_f16` / `fa_q4_0` & `fa_vec_*` kernels; **mandatory for quantized V cache** |
| **Q4 KV Cache** | `-ctk q4_0 -ctv q4_0`, `--cache-type-k`, `--cache-type-v` (`LLAMA_ARG_CACHE_TYPE_K/V`) | `f16` / `f16` | Applies **only to the 25% full-attention layers**; GDN recurrent state `s_l`/`r_l` always stays F32 |
| **Prompt Cache** | `--cache-prompt` / `--no-cache-prompt` (`LLAMA_ARG_CACHE_PROMPT`) | enabled | Server-only (`llama-server`) |
| **Context Checkpoints** | `-ctxcp N` / `--ctx-checkpoints N`, `-cms N` / `--checkpoint-min-step N`, `-cram N` / `--cache-ram N` | `32`, `8192` tok, `8192` MiB | Essential for multi-turn prefix reuse on Qwen3.5; checkpoints store recurrent state only (`PARTIAL_ONLY`) |
| **KV-Shift Cache Reuse** | `--cache-reuse N` (`LLAMA_ARG_CACHE_REUSE`) | `0` | **Unsupported & auto-disabled** on Qwen3.5 hybrid memory (`server-context.cpp:1567-1569`) |
| **Recurrent Rollback / Replay** | *(No explicit CLI flag)* | `0` (`draft.n_max` if MTP/Eagle3/DFlash) | Auto-set via `params.speculative.need_n_rs_seq()`; **inactive (`0`) for `ngram-*` and `draft-simple`**! |
| **N-gram Speculation** | `--spec-type ngram-mod\|ngram-simple\|ngram-map-k\|ngram-map-k4v\|ngram-cache`, `--spec-ngram-mod-n-min` (`48`), `--spec-ngram-mod-n-max` (`64`), `--spec-ngram-mod-n-match` (`24`), `--spec-ngram-{simple,map-k,map-k4v}-{size-n,size-m,min-hits}` | `none` | Note: **`--draft`, `--draft-n`, `--draft-max`, `--spec-ngram-size-n/m` were REMOVED** (`common/arg.cpp:4678-4712`); use `--spec-draft-n-max` or `--spec-ngram-mod-n-max`. On Qwen3.5, `ngram-*` triggers checkpoint-based rollback (not `rs_replay`). |
| **MTP Speculation** | `--spec-type draft-mtp`, `--spec-draft-n-max N` (`3`), `--spec-draft-n-min N` (`0`), `--spec-draft-p-min P`, `--spec-draft-sampling {greedy,probabilistic}`, `--spec-draft-backend-sampling`, optional `-md` / `--spec-draft-model FNAME` | `none` | Auto-sets `mparams.load_mtp = true`, auto-enables `n_rs_seq = draft.n_max` and `rs_replay = true`, and uses GPU-resident `h_nextn` transfer |

Recommended `llama-server` baseline invocation for Qwen3.5 on Apple Silicon (M1 / M4):
```bash
# Baseline with Flash Attention + Q4_0 KV + prompt checkpoints
llama-server -m qwen35-4b-q4_k_m.gguf -fa on -ctk q4_0 -ctv q4_0 \
  --ctx-checkpoints 32 --checkpoint-min-step 4096 --cache-ram 4096

# With MTP speculative decoding (auto-enables rs_replay!)
llama-server -m qwen35-4b-mtp-q4_k_m.gguf -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 4
```

### 5.2 Building on macOS Without Xcode's Offline `MetalToolchain`

**YES — `llama.cpp` builds cleanly out of the box on macOS with only Command Line Tools (no Xcode app and no `MetalToolchain` / `xcrun metal` / `xcrun metallib`)!**

1. **Default enabled (`ggml/CMakeLists.txt:245`)**:
   ```cmake
   option(GGML_METAL_EMBED_LIBRARY "ggml: embed Metal library" ${GGML_METAL})
   ```
   When `GGML_METAL=ON` (default on macOS), `GGML_METAL_EMBED_LIBRARY` defaults to **`ON`**.
2. **Build-time embedding (`ggml/src/ggml-metal/CMakeLists.txt:79-146`)**:
   - Never invokes `xcrun metal` or `xcrun metallib`.
   - Uses POSIX `cat` + `sed` to concatenate each of the 39 kernel `.metal` files (`METALLIB_KERNEL_SOURCES`, lines 37–77) with only the headers it `#include`s (`common.h`, `dequantize.h`, `quantize.h`, `fa_*common.metal`, `ggml-common.h`, `ggml-metal-impl.h`).
   - Emits an `.s` assembly file per kernel using `.incbin` into `.section __DATA,__ggml_metallib` with global symbols `_ggml_metallib_<kind>_start` / `_end`, assembled by standard CLT `clang`.
   - Links only system `Foundation` and `Metal` frameworks (`lines 1-20`).
3. **Runtime JIT compilation (`ggml/src/ggml-metal/ggml-metal-device.m:323-412, 474-506`)**:
   - `ggml_metal_library_init` passes the embedded UTF-8 source slices to `ggml_metal_library_compile_all`, which fans out across GCD (`QOS_CLASS_USER_INITIATED`) calling `[device newLibraryWithSource:src options:options error:&error]` in parallel across all kernel libraries (using the OS-bundled Metal compiler framework).
   - Setting `-DGGML_METAL_EMBED_LIBRARY=OFF` is the *only* path that invokes `xcrun -sdk macosx metal` / `metallib` (`CMakeLists.txt:147-271`) to precompile `default.metallib` (and `ggml-tensor.metallib` on SDK >= 26.0).
