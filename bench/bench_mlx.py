#!/usr/bin/env python3
"""Phase 0 MLX-LM baseline benchmark on Qwen3.5-4B-MLX-4bit.

Measures:
  - Cold context scaling (4K / 16K / 32K) with FP16 KV and Q4 KV
  - 4 speculation regimes (copied_diff, novel_code, json_tools, reasoning)
  - Multi-turn agent session with persistent prompt cache (measuring exact
    prefix reuse vs thinking-strip invalidation and full re-prefill cost!)
  - Peak MLX GPU memory, process RSS, and macOS swap delta.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import psutil
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import (
    can_trim_prompt_cache,
    make_prompt_cache,
    trim_prompt_cache,
)
from mlx_lm.sample_utils import make_sampler


MLX_MODEL_ID = "mlx-community/Qwen3.5-4B-MLX-4bit"
MLX_MODEL_REV = "32f3e8ecf65426fc3306969496342d504bfa13f3"


def get_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val


def run_generation(
    model: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    max_tokens: int,
    kv_bits: int | None = None,
    kv_group_size: int = 64,
    prompt_cache: Any = None,
) -> dict[str, Any]:
    mx.reset_peak_memory()
    proc = psutil.Process(os.getpid())
    swap_before = get_swap_used_mb()
    sampler = make_sampler(temp=0.0)

    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "sampler": sampler,
    }
    if kv_bits is not None:
        kwargs["kv_bits"] = kv_bits
        kwargs["kv_group_size"] = kv_group_size
    if prompt_cache is not None:
        kwargs["prompt_cache"] = prompt_cache

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_resp = None
    chunks: list[str] = []
    gen_token_ids: list[int] = []

    for resp in stream_generate(model, tokenizer, prompt_tokens, **kwargs):
        if first_tok_t is None:
            first_tok_t = time.perf_counter()
        chunks.append(resp.text)
        gen_token_ids.append(resp.token)
        last_resp = resp

    t1 = time.perf_counter()
    mx.synchronize()
    swap_after = get_swap_used_mb()

    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else (t1 - t0) * 1000.0
    total_ms = (t1 - t0) * 1000.0
    text = "".join(chunks)

    return {
        "prompt_tokens_passed": len(prompt_tokens),
        "prompt_tokens_eval": getattr(last_resp, "prompt_tokens", len(prompt_tokens)),
        "prompt_tps": getattr(last_resp, "prompt_tps", 0.0),
        "gen_tokens": getattr(last_resp, "generation_tokens", len(gen_token_ids)),
        "gen_tps": getattr(last_resp, "generation_tps", 0.0),
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "peak_mlx_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
        "active_mlx_mb": round(mx.get_active_memory() / (1024 * 1024), 1),
        "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "swap_delta_mb": round(swap_after - swap_before, 1),
        "output_preview": text[:240],
        "output_len_chars": len(text),
        "gen_token_ids": gen_token_ids,
    }


def longest_common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "trace_suite.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "baseline_mlx.json",
    )
    parser.add_argument("--kv-bits", type=int, default=4, choices=[0, 4, 8])
    parser.add_argument("--skip-32k", action="store_true")
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text())
    kv_bits = None if args.kv_bits == 0 else args.kv_bits

    print(f"Loading {MLX_MODEL_ID} (rev {MLX_MODEL_REV[:8]}) ...")
    t_load = time.perf_counter()
    model, tokenizer = load(MLX_MODEL_ID, revision=MLX_MODEL_REV)
    load_s = time.perf_counter() - t_load
    print(f"Loaded in {load_s:.2f}s | active_mlx={mx.get_active_memory() / (1024**2):.1f} MiB")

    # Warmup small call
    _ = run_generation(model, tokenizer, tokenizer.encode("Hello"), max_tokens=8, kv_bits=kv_bits)

    results: dict[str, Any] = {
        "backend": "mlx-lm",
        "mlx_version": mx.__version__,
        "model_id": MLX_MODEL_ID,
        "model_rev": MLX_MODEL_REV,
        "kv_bits": kv_bits,
        "load_s": round(load_s, 3),
        "context_scaling": {},
        "regimes": {},
        "multi_turn_session": [],
    }

    # 1. Context scaling (cold)
    print("\n=== MLX Context Scaling (cold) ===")
    for name, item in suite["context_prompts"].items():
        if args.skip_32k and item["target_tokens"] >= 32768:
            continue
        toks = tokenizer.encode(item["prompt"], add_special_tokens=False)
        res = run_generation(model, tokenizer, toks, max_tokens=item["max_new_tokens"], kv_bits=kv_bits)
        res["needle_hit"] = item["expected_salt"] in res["output_preview"]
        results["context_scaling"][name] = {k: v for k, v in res.items() if k != "gen_token_ids"}
        print(
            f"  {name:10s} ({len(toks):5d} tok): TTFT={res['ttft_ms']:8.1f}ms  "
            f"prefill={res['prompt_tps']:6.1f} t/s  decode={res['gen_tps']:5.1f} t/s  "
            f"peak_mlx={res['peak_mlx_mb']:6.1f} MiB  needle={res['needle_hit']}"
        )

    # 2. Four speculation regimes (cold baseline)
    print("\n=== MLX Regimes ===")
    for name, item in suite["regimes"].items():
        toks = tokenizer.encode(item["prompt"], add_special_tokens=False)
        res = run_generation(model, tokenizer, toks, max_tokens=item["max_new_tokens"], kv_bits=kv_bits)
        results["regimes"][name] = {k: v for k, v in res.items() if k != "gen_token_ids"}
        print(
            f"  {name:12s} ({len(toks):5d} tok -> {res['gen_tokens']:3d} gen): "
            f"TTFT={res['ttft_ms']:7.1f}ms  decode={res['gen_tps']:5.1f} t/s  "
            f"total={res['total_ms']:7.1f}ms"
        )

    # 3. Multi-turn persistent prompt cache probe (explicitly checking hybrid trim support!)
    print("\n=== MLX Multi-Turn Session (Persistent Cache Probe) ===")
    cache = make_prompt_cache(model)
    print(f"  can_trim_prompt_cache(hybrid_qwen35_cache) = {can_trim_prompt_cache(cache)}")
    results["can_trim_hybrid_cache"] = bool(can_trim_prompt_cache(cache))

    cached_tokens: list[int] = []
    for turn in suite["multi_turn_session"]:
        full_toks = tokenizer.encode(turn["prompt"], add_special_tokens=False)
        lcp = longest_common_prefix(cached_tokens, full_toks)
        cache_action = "cold"
        if cached_tokens:
            if lcp == len(cached_tokens):
                # Pure append!
                to_feed = full_toks[lcp:]
                cache_action = "append_reuse"
            elif can_trim_prompt_cache(cache):
                trim_prompt_cache(cache, len(cached_tokens) - lcp)
                to_feed = full_toks[lcp:]
                cache_action = "trimmed_reuse"
            else:
                # Hybrid DeltaNet cache cannot be trimmed backwards -> full cold re-prefill!
                cache = make_prompt_cache(model)
                to_feed = full_toks
                cache_action = "FULL_REPREFILL_INVALIDATED"
        else:
            to_feed = full_toks

        res = run_generation(
            model,
            tokenizer,
            to_feed,
            max_tokens=turn["max_new_tokens"],
            kv_bits=kv_bits,
            prompt_cache=cache,
        )
        # Update cached_tokens to reflect prompt + generated tokens currently in cache
        cached_tokens = full_toks + res["gen_token_ids"]
        entry = {
            "label": turn["label"],
            "cache_action": cache_action,
            "full_prompt_tokens": len(full_toks),
            "lcp_tokens": lcp,
            "fed_tokens": len(to_feed),
            **{k: v for k, v in res.items() if k != "gen_token_ids"},
        }
        results["multi_turn_session"].append(entry)
        print(
            f"  {turn['label']:28s} [{cache_action:26s}] fed={len(to_feed):5d}/{len(full_toks):5d}  "
            f"TTFT={res['ttft_ms']:7.1f}ms  decode={res['gen_tps']:5.1f} t/s  "
            f"total={res['total_ms']:7.1f}ms"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
