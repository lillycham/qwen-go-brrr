#!/usr/bin/env python3
"""Head-to-head Phase 2 benchmark of qgb_engine on the EXACT same trace_suite.json
used for mlx-lm and llama.cpp (context scaling, 4 speculation regimes, and
4-turn multi-turn agent session with pre-<think> checkpointing!).
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import psutil
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "engine" / "qgb_engine"
MODEL = ROOT / "models" / "qwen35-4b-q4g64-mtp.qgb"
SHADER = ROOT / "engine" / "shaders" / "qwen35.metal"
SUITE = json.loads((ROOT / "bench" / "results" / "trace_suite.json").read_text())

MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)

    proc = subprocess.Popen(
        [
            str(BIN),
            "--model", str(MODEL),
            "--shader", str(SHADER),
            "--mode", "serve-stdio",
            "--max-seq", "20480",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout
    ps_proc = psutil.Process(proc.pid)

    # Read startup lines from stdout? Startup logs go to stdout before serve-stdio loop
    def run_req(prompt_str: str, max_new: int, use_cache: bool, k_draft: int = 4, shortlist: int = 49152) -> dict:
        ids = tok.encode(prompt_str, add_special_tokens=False)
        line = f"RUN {max_new} {1 if use_cache else 0} {k_draft} {shortlist} {len(ids)} " + " ".join(map(str, ids)) + "\n"
        t0 = time.perf_counter()
        proc.stdin.write(line)
        proc.stdin.flush()
        while True:
            resp = proc.stdout.readline()
            if not resp:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"qgb_engine exited early: {err}")
            if resp.startswith("OK "):
                break
            else:
                print("  [engine]", resp.strip())
        wall_ms = (time.perf_counter() - t0) * 1000.0
        parts = resp.strip().split()
        cache_hit = int(parts[1])
        eval_toks = int(parts[2])
        pp_ms = float(parts[3])
        gen_toks = int(parts[4])
        gen_ms = float(parts[5])
        acc = int(parts[6])
        draft_tot = int(parts[7])
        ngram_steps = int(parts[8])
        gpu_mb = float(parts[9])
        gen_ids = [int(x) for x in parts[10:]]
        text = tok.decode(gen_ids, skip_special_tokens=False)
        pp_tps = (eval_toks / (pp_ms * 1e-3)) if pp_ms > 0 else 0.0
        gen_tps = ((gen_toks - 1) / (gen_ms * 1e-3)) if (gen_ms > 0 and gen_toks > 1) else 0.0
        rss_mb = ps_proc.memory_info().rss / (1024 * 1024)
        return {
            "prompt_tokens": len(ids),
            "cache_n": cache_hit,
            "prompt_n": eval_toks,
            "pp_ms": round(pp_ms, 1),
            "pp_tps": round(pp_tps, 1),
            "gen_tokens": gen_toks,
            "gen_ms": round(gen_ms, 1),
            "gen_tps": round(gen_tps, 1),
            "draft_acc": acc,
            "draft_tot": draft_tot,
            "ngram_steps": ngram_steps,
            "wall_ms": round(wall_ms, 1),
            "gpu_mb": round(gpu_mb, 1),
            "rss_mb": round(rss_mb, 1),
            "output_preview": text[:200],
        }

    def reset() -> None:
        proc.stdin.write("RESET\n")
        proc.stdin.flush()
        while True:
            r = proc.stdout.readline()
            if r.startswith("RESET_OK"):
                break

    # Warmup
    _ = run_req("Hello", 8, False)

    out = {"backend": "qgb_engine", "regimes": {}, "multi_turn_session": [], "context_scaling": {}}

    print("\n=== QGB Speculation Regimes (Hybrid N-gram + Native MTP K=4 + 49K Shortlist + rs_replay) ===")
    for rk, item in SUITE["regimes"].items():
        reset()
        r = run_req(item["prompt"], item["max_new_tokens"], False, k_draft=4, shortlist=49152)
        out["regimes"][rk] = r
        print(
            f"  {rk:12s}: gen={r['gen_tokens']:3d}  tg={r['gen_tps']:5.1f} t/s  "
            f"pp={r['pp_tps']:5.1f} t/s ({r['pp_ms']:7.1f}ms)  wall={r['wall_ms']:7.1f}ms  "
            f"draft={r['draft_acc']}/{r['draft_tot']} (ngram={r['ngram_steps']})  gpu={r['gpu_mb']:.0f}MiB"
        )

    print("\n=== QGB Multi-Turn Session (Pre-<think> 49 MiB Checkpointing + Hybrid Speculation) ===")
    reset()
    mt_total = 0.0
    for turn in SUITE["multi_turn_session"]:
        r = run_req(turn["prompt"], turn["max_new_tokens"], True, k_draft=4, shortlist=49152)
        r["label"] = turn["label"]
        out["multi_turn_session"].append(r)
        mt_total += r["wall_ms"]
        print(
            f"  {turn['label']:28s}: cache={r['cache_n']:5d} eval={r['prompt_n']:5d}  "
            f"pp_ms={r['pp_ms']:7.1f}ms  tg={r['gen_tps']:5.1f} t/s  "
            f"draft={r['draft_acc']}/{r['draft_tot']} (ngram={r['ngram_steps']})  wall={r['wall_ms']:7.1f}ms"
        )
    out["multi_turn_total_s"] = round(mt_total / 1000.0, 2)
    print(f"  -> QGB Multi-turn total wall: {mt_total / 1000.0:.2f}s")

    print("\n=== QGB Context Scaling (4K & 16K) ===")
    for ck in ("ctx_4096", "ctx_16384"):
        item = SUITE["context_prompts"][ck]
        reset()
        r = run_req(item["prompt"], item["max_new_tokens"], False, k_draft=4, shortlist=49152)
        r["needle_hit"] = item["expected_salt"] in r["output_preview"]
        out["context_scaling"][ck] = r
        print(
            f"  {ck:10s}: eval={r['prompt_n']:5d}  pp={r['pp_tps']:5.1f} t/s ({r['pp_ms']:7.1f}ms)  "
            f"tg={r['gen_tps']:5.1f} t/s  draft={r['draft_acc']}/{r['draft_tot']}  "
            f"gpu={r['gpu_mb']:.0f}MiB  needle={r['needle_hit']}"
        )

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=10)

    out_path = ROOT / "bench" / "results" / "bench_qgb.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
