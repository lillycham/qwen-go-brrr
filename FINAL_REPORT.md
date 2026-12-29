# Qwen3.5 on mirai and omoide-mac

## Results on 29 December 2026

The last engine change is `b3db968`. All final runs passed their exact token checks.
Each cell gives median / p95 / sample variance. Rates use tokens/s. Variance uses (tokens/s)².
The last column compares medians. Each row has five timed trials per build.

| Model and device | Reference | Final | Gain |
|---|---:|---:|---:|
| 4B M4 decode | 55.856 / 56.041 / 0.017743 | 66.295 / 66.372 / 0.002869 | +18.69% |
| 4B M1 decode | 30.706 / 30.873 / 0.011379 | 38.941 / 38.947 / 0.000016 | +26.82% |
| 9B M4 decode | 31.075 / 31.204 / 0.813828 | 30.913 / 34.638 / 4.494508 | -0.52% |
| 9B M1 decode, loader fix | 17.798 / 17.800 / 0.000003 | 22.497 / 22.599 / 0.183435 | +26.40% |
| 4B M1 prefill, absent record | 169.795 / 169.817 / 0.000409 | 180.810 / 180.820 / 0.000087 | +6.49% |
| 4B M1 prefill, present record | 169.791 / 169.809 / 0.000233 | 180.816 / 180.820 / 0.000007 | +6.49% |

The table uses separate runs. It does not estimate sustained throughput under other workloads.
The M4 4B comparison uses nominal thermal samples throughout both runs.
The first M1 short test after two long runs fell from 38.75 to 36.59 tokens/s.
After an idle interval, all five trials fell between 38.938 and 38.948 tokens/s.
The log retains both results. The 9B M4 reference also slowed on its last trial.
The M4 9B final run ended at fair thermal state. Its high variance prevents a clear speedup claim.
An earlier launch used a stale binary during a rebuild. The gate rejected it. The table uses the matched pair.

The long tests use 3,698 input tokens. One asks for an absent record. The other retrieves a known record.
The positive reply contains the correct values but uses a C++ hexadecimal literal. It is invalid JSON.

## Test method

The reference commit is `19f5bd3`. All tests use the same Nix Clang build options.
The 4B model uses Q4 groups of 64, a native MTP layer, and the Q4 KV cache.
The 9B model uses a separate output head and its own native MTP layer.

Each trial sends three independent greedy requests to a warm engine.
The prompts ask for code, a story, and structured data.
Each reply contains 96 tokens. Prefill supplies the first token.
Throughput equals 285 divided by total generation time in seconds.
The wall time includes all three prefills, generation and stdio.
The settings use four draft tokens, 49,152 shortlist rows, and a 1,024-token context.
The harness discards two warmups. It reports median, nearest-rank p95, sample variance and all timed samples.

Each candidate must match every token of each baseline reply on its own GPU.
The original kernels can produce different continuations on different GPU generations.
The original speculative and serial paths also disagree on some prompts.
On M1, the first mismatch occurred at positions 54 and 37 for code and story, respectively.
The JSON prompt matched all 96 serial tokens on M1.
This gate detects changes to the original speculative output. It does not establish equivalence with serial decode.

The log stores percent gains under `delta_metric`. Paired runs use the median of the individual percent gains.
Other runs compare medians. Null means that the run had no comparable reference or failed before measurement.
Do not add isolated gains. They use different controls and thermal conditions.

## Profile

The initial M4 run coincided with a Rust build. Its 26.60 tokens/s median is unsuitable for a speedup claim.
M4 throughput also changed as the machine heated. A single control run fell from 61.70 to 38.68 tokens/s.
The macOS thermal state changed from nominal to fair. This observation alone cannot identify the cause of every slowdown.
The harness alternates candidate and control order. Later comparisons alternate after each prompt.

On the original M1, three requests spent 7.96 seconds in GPU verification and 1.03 seconds in GPU draft work.
The median request time outside generation and prefill was 12 ms per three prompts.
The engine uses Python only for the benchmark driver.
The first cold M4 load from external storage took 19.35 seconds. Tests used an internal copy after that.
Fault counts include model load and warmups.

The projection probe at `2f15f7d` used 129 dispatches per pass and seven timed trials.

| Median GPU time | M1 | M4 |
|---|---:|---:|
| Minimal work per dispatch | 0.70 ms | 0.72 ms |
| One row | 40.86 ms | 24.27 ms |
| Five rows | 56.41 ms | 32.73 ms |
| Eight rows | 56.59 ms | 32.77 ms |

Five-row host encoding took 0.20 ms on M1 and 0.05 ms on M4.
One-row effective weight bandwidth reached 57.89 and 97.44 GB/s respectively.
Five rows reached 41.93 and 72.26 GB/s. These estimates use tensor sizes and GPU time, without hardware DRAM counters.
The verification kernel processes eight columns even when the engine needs only five.

## Changes in commit order

The primary metric is warm 4B decode speed. Cache work targets long-prompt prefill separately.
A dash means that the test did not establish a gain on that device.

| Commit | Change and metric | M1 | M4 |
|---|---|---:|---:|
| 49495a5 | Reuse input tiles across 32 verification rows, decode | +6.38% | +6.60% |
| d6ae198 | Select 48 rows on Apple family 7, decode | +1.53% | — |
| 986feba | Remove redundant checks for padded columns, decode | +11.84% | +5.79% |
| 19b472e | Pack sharded 9B weights and the separate output head | Support | Support |
| 317bcb3 | Split large weight buffers at tensor boundaries | Enables 9B | — |
| 569da8d | Send the greedy draft chain in one GPU command buffer, decode | +1.52% | — |
| 36be08a | Preserve unscaled half inputs in verification, decode | +2.18% | — |
| 467d535 | End MTP refresh after the cache write, prefill | +2.98% | — |
| 5bc4efb | Compute only key and value projections for cache refresh, prefill | +0.50% | — |
| 31036dc | Reuse GDN inputs for two state rows, prefill | +1.11% | — |
| b3db968 | Clamp partial prefill tiles outside the inner loop, prefill | +1.75% | — |

The M1 could not map the 4.82 GiB 9B file into one Metal buffer. Its limit was 4 GiB.
The 9B M1 reference therefore adds only the loader fix to the original engine.
At the loader milestone, all prior kernel changes together gave 22.28% over this reference.
The loader itself has no isolated speedup.

The second long prompt gained 1.74% at b3db968. The initial log entries mark the decision as pending.
The pclampcool entry records acceptance after the idle repeat.
Commit 882f9f5 checks MTP command completion and draft errors. It also releases the first Metal buffer before unmap.
All ten regression cases passed. The test did not simulate a Metal failure.

## Rejected changes

- Eight verification tiles put more work in each group. M1 decode fell 4.47%.
- Early scaling of half inputs changed the code reply at token 54. Unscaled half inputs passed on M1.
- A 32,768-row shortlist changed a token. A 65,536-row shortlist cost 6.46%. Keep 49,152.
- Two and eight SIMD groups per GEMV changed the median by less than 0.1%. Keep four.
- Shorter attention splits changed the code reply at token 54. Register queries and double buffers slowed long decode.
- Padding prefill tiles to 72 columns cost 7.37%. Limiting loop unrolling cost 20.63%.
- A 1,024-token prefill batch gained 0.55% but required 99.6 MiB more memory. Decode did not improve.

## Reproduction

Use an Apple Silicon Mac with Nix. Place the packed native MTP files in `models/`.
Run the commands from the branch root. Run only one model at a time.
Use the same model files for both builds.

```sh
nix develop -c bash build.sh
# M4
nix develop -c python bench.py --gold bench/gold.json
nix develop -c python bench.py --model models/qwen35-9b-q4g64-mtp.qgb --gold bench/gold-9b.json
# M1
nix develop -c python bench.py --gold bench/gold-m1.json
nix develop -c python bench.py --model models/qwen35-9b-q4g64-mtp.qgb --gold bench/gold-9b-m1.json
nix develop -c python bench.py --context --gold bench/context-m1.json
nix develop -c python bench.py --needle --gold bench/needle-m1.json
```

To rebuild the reference, extract its engine into a separate directory.
For M1 9B only, apply the loader patch before compilation.

```sh
mkdir -p build/reference
git archive 19f5bd3 engine | tar -x -C build/reference
# Only for 9B on M1
nix develop -c patch -d build/reference -p1 < bench/m1-loader.patch
nix develop -c bash -c 'cd build/reference && bash ../../build.sh'
```

Add `--binary build/reference/build/qgb_engine --shader build/reference/engine/shaders/qwen35.metal` to the appropriate benchmark command.
