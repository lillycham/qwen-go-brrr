#!/usr/bin/env python3
"""Phase 0 llama.cpp baseline benchmark on Qwen3.5-4B-MTP-GGUF (Q4_K_M).

Runs llama-server in controlled configurations against the exact same trace_suite.json
prompts used by bench_mlx.py:
  1. base_q4kv:  -fa on -ctk q4_0 -ctv q4_0 (no speculation)
  2. mtp_q4kv:   -fa on -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 1
  3. ngram_q4kv: -fa on -ctk q4_0 -ctv q4_0 --spec-type ngram-mod --spec-ngram-mod-n-max 16

Measures cold context scaling (4K/16K/32K), all 4 speculation regimes, and the
4-turn multi-turn agent session (warm prompt cache + thinking-strip behavior),
plus process RSS and macOS swap delta.
"""

from __future__ import annotations

import argparse
import json
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import psutil


ROOT = Path(__file__).resolve().parent.parent
LLAMA_SERVER = ROOT / "build" / "llama.cpp-build" / "bin" / "llama-server"
LLAMA_BENCH = ROOT / "build" / "llama.cpp-build" / "bin" / "llama-bench"


def get_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server_ready(port: int, proc: subprocess.Popen[str], timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            res = http_json(url, timeout=2.0)
            if res.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError("Timed out waiting for llama-server /health")


def call_completion(
    port: int,
    prompt: str,
    max_tokens: int,
    cache_prompt: bool,
    server_proc: psutil.Process,
) -> dict[str, Any]:
    swap_before = get_swap_used_mb()
    t0 = time.perf_counter()
    res = http_json(
        f"http://127.0.0.1:{port}/completion",
        {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": cache_prompt,
            "timings_per_token": False,
        },
        timeout=600.0,
    )
    t1 = time.perf_counter()
    swap_after = get_swap_used_mb()

    timings = res.get("timings", {})
    content = res.get("content", "")
    rss_mb = server_proc.memory_info().rss / (1024 * 1024)

    return {
        "prompt_n": timings.get("prompt_n", 0),
        "cache_n": timings.get("cache_n", 0),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
        "gen_tokens": timings.get("predicted_n", 0),
        "gen_ms": round(timings.get("predicted_ms", 0.0), 2),
        "gen_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "wall_ms": round((t1 - t0) * 1000.0, 2),
        "rss_mb": round(rss_mb, 1),
        "swap_delta_mb": round(swap_after - swap_before, 1),
        "output_preview": content[:240],
        "output_len_chars": len(content),
    }


def run_config(
    name: str,
    gguf_path: Path,
    suite: dict[str, Any],
    extra_args: list[str],
    port: int,
    ctx_size: int,
    run_context_scaling: bool,
    run_multi_turn: bool,
) -> dict[str, Any]:
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(ctx_size),
        "-np", "1",
        "-ngl", "99",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--ctx-checkpoints", "8",
        "--checkpoint-min-step", "0",
        "--no-webui",
        *extra_args,
    ]
    print(f"\n>>> Starting llama-server [{name}]: {' '.join(extra_args) or '(base)'}")
    log_path = ROOT / "bench" / "results" / f"llama_server_{name}.log"
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)

    try:
        wait_server_ready(port, proc)
        ps_proc = psutil.Process(proc.pid)
        # Warmup
        _ = call_completion(port, "Hello", 8, cache_prompt=False, server_proc=ps_proc)

        out: dict[str, Any] = {
            "config_name": name,
            "extra_args": extra_args,
            "ctx_size": ctx_size,
            "context_scaling": {},
            "regimes": {},
            "multi_turn_session": [],
        }

        if run_context_scaling:
            print(f"  === Context Scaling [{name}] (cold) ===")
            for k, item in suite["context_prompts"].items():
                if item["actual_tokens"] + item["max_new_tokens"] > ctx_size:
                    continue
                res = call_completion(port, item["prompt"], item["max_new_tokens"], False, ps_proc)
                res["needle_hit"] = item["expected_salt"] in res["output_preview"]
                out["context_scaling"][k] = res
                print(
                    f"    {k:10s}: eval={res['prompt_n']:5d} cache={res['cache_n']:5d}  "
                    f"pp={res['prompt_tps']:6.1f} t/s ({res['prompt_ms']:7.1f}ms)  "
                    f"tg={res['gen_tps']:5.1f} t/s  draft={res['draft_n_accepted']}/{res['draft_n']}  "
                    f"rss={res['rss_mb']:6.1f}MiB  needle={res['needle_hit']}"
                )

        print(f"  === Speculation Regimes [{name}] ===")
        for k, item in suite["regimes"].items():
            res = call_completion(port, item["prompt"], item["max_new_tokens"], False, ps_proc)
            out["regimes"][k] = res
            acc = f"{res['draft_n_accepted']}/{res['draft_n']}" if res["draft_n"] else "-"
            print(
                f"    {k:12s}: gen={res['gen_tokens']:3d}  tg={res['gen_tps']:5.1f} t/s  "
                f"pp_ms={res['prompt_ms']:6.1f}ms  wall={res['wall_ms']:7.1f}ms  draft={acc}"
            )

        if run_multi_turn:
            print(f"  === Multi-Turn Session [{name}] (cache_prompt=True) ===")
            for turn in suite["multi_turn_session"]:
                res = call_completion(port, turn["prompt"], turn["max_new_tokens"], True, ps_proc)
                res["label"] = turn["label"]
                out["multi_turn_session"].append(res)
                acc = f"{res['draft_n_accepted']}/{res['draft_n']}" if res["draft_n"] else "-"
                print(
                    f"    {turn['label']:28s}: cache={res['cache_n']:5d} eval={res['prompt_n']:5d}  "
                    f"pp_ms={res['prompt_ms']:7.1f}ms  tg={res['gen_tps']:5.1f} t/s  "
                    f"wall={res['wall_ms']:7.1f}ms  draft={acc}"
                )

        return out
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


def run_llama_bench(gguf_path: Path) -> list[dict[str, Any]]:
    cmd = [
        str(LLAMA_BENCH),
        "-m", str(gguf_path),
        "-fa", "1",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-p", "512,2048,8192",
        "-n", "128",
        "-d", "0,4096,16384,32768",
        "-r", "2",
        "-o", "json",
    ]
    print("\n>>> Running llama-bench raw pp/tg microbenchmarks ...")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument(
        "--suite",
        type=Path,
        default=ROOT / "bench" / "results" / "trace_suite.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "bench" / "results" / "baseline_llamacpp.json",
    )
    parser.add_argument("--ctx-size", type=int, default=40960)
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--skip-llama-bench", action="store_true")
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text())
    git_rev = subprocess.check_output(
        ["git", "-C", str(ROOT / "build" / "llama.cpp-src"), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    results: dict[str, Any] = {
        "backend": "llama.cpp",
        "git_rev": git_rev,
        "gguf": str(args.gguf),
        "configs": {},
        "llama_bench": [],
    }

    if not args.skip_llama_bench:
        try:
            results["llama_bench"] = run_llama_bench(args.gguf)
            for row in results["llama_bench"]:
                print(
                    f"  d={row.get('n_depth', 0):5d}  p={row.get('n_prompt', 0):5d}  "
                    f"n={row.get('n_gen', 0):3d} -> {row.get('avg_ts', 0.0):7.2f} ± {row.get('stddev_ts', 0.0):.2f} t/s"
                )
        except Exception as e:
            print(f"  llama-bench error: {e}")

    configs = [
        ("base_q4kv", [], True, True),
        ("mtp_k1_q4kv", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"], False, False),
        ("mtp_k3_q4kv", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], True, True),
        ("ngram_mod_q4kv", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "16"], False, True),
    ]

    for idx, (cname, extra, do_ctx, do_mt) in enumerate(configs):
        try:
            results["configs"][cname] = run_config(
                cname, args.gguf, suite, extra, args.port + idx, args.ctx_size, do_ctx, do_mt
            )
        except Exception as e:
            print(f"  ERROR in config {cname}: {e}")
            results["configs"][cname] = {"error": str(e)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
