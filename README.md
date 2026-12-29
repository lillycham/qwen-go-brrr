# qwen-go-brrr

Purpose-built C++20 / Metal inference engine for **Qwen3.5** (`4B` and `9B` hybrid Gated DeltaNet + Gated Full Attention) targeting long-context (32K–128K) local coding and tool-calling agents on Apple Silicon (8 GB M1 and 16 GB M4).

## Layout

- `flake.nix` — Nix dev shell (`cmake`, `ninja`, `python3.12` + `mlx` / `mlx-lm` / `transformers` / `safetensors`, `HF_HOME` wired to `/Volumes/Storage/hf`).
- `engine/` — C++20 / Objective-C++ + Metal probes, kernels, and runtime.
- `bench/` — Multi-turn coding/tool-use trace benchmarks and baseline runners (`llama.cpp` and `mlx-lm`).
- `research/` — Source dissections of `llama.cpp`, `mlx-lm`, and `Qwen3.5` internals.
