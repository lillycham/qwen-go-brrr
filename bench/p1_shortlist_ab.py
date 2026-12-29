#!/usr/bin/env python3
"""Phase 1 A/B experiment: zero-RAM 32K BPE shortlist for Qwen3.5-4B MTP drafting."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "build" / "llama.cpp-build" / "bin" / "llama-server"
SUITE = json.loads((ROOT / "bench" / "results" / "trace_suite.json").read_text())


def http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"} if data else {}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


def test_variant(name: str, gguf: str, env_extra: dict[str, str], n_max: int, port: int) -> dict:
    env = os.environ.copy()
    env.update(env_extra)
    cmd = [
        str(SERVER),
        "-m", gguf,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "16384",
        "-np", "1",
        "-ngl", "99",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--ctx-checkpoints", "8",
        "--checkpoint-min-step", "0",
        "--no-webui",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(n_max),
    ]
    log_f = (ROOT / "bench" / "results" / f"p1_{name}.log").open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    out = {"name": name, "n_max": n_max, "env": env_extra, "regimes": {}, "multi_turn": []}
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            try:
                if http_json(f"http://127.0.0.1:{port}/health").get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.25)

        http_json(
            f"http://127.0.0.1:{port}/completion",
            {"prompt": "Hello", "n_predict": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": False},
        )
        print(f"\n=== [{name}] (n_max={n_max}, env={env_extra}) ===", flush=True)

        for rk, item in SUITE["regimes"].items():
            res = http_json(
                f"http://127.0.0.1:{port}/completion",
                {
                    "prompt": item["prompt"],
                    "n_predict": item["max_new_tokens"],
                    "temperature": 0.0,
                    "top_k": 1,
                    "cache_prompt": False,
                },
            )
            t = res["timings"]
            out["regimes"][rk] = {
                "gen": t["predicted_n"],
                "tg": round(t["predicted_per_second"], 2),
                "acc": t.get("draft_n_accepted", 0),
                "draft": t.get("draft_n", 0),
                "content_prefix": res.get("content", "")[:120],
            }
            print(
                f"  {rk:12s}: gen={t['predicted_n']:3d}  tg={t['predicted_per_second']:5.1f} t/s  "
                f"draft={t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}",
                flush=True,
            )

        tot_wall = 0.0
        for turn in SUITE["multi_turn_session"]:
            t0 = time.perf_counter()
            res = http_json(
                f"http://127.0.0.1:{port}/completion",
                {
                    "prompt": turn["prompt"],
                    "n_predict": turn["max_new_tokens"],
                    "temperature": 0.0,
                    "top_k": 1,
                    "cache_prompt": True,
                },
            )
            w = (time.perf_counter() - t0) * 1000.0
            tot_wall += w
            t = res["timings"]
            out["multi_turn"].append(
                {
                    "label": turn["label"],
                    "cache": t.get("cache_n", 0),
                    "eval": t["prompt_n"],
                    "tg": round(t["predicted_per_second"], 2),
                    "acc": t.get("draft_n_accepted", 0),
                    "draft": t.get("draft_n", 0),
                    "wall_ms": round(w, 1),
                }
            )
            print(
                f"  {turn['label']:28s}: cache={t.get('cache_n', 0):5d} eval={t['prompt_n']:5d}  "
                f"tg={t['predicted_per_second']:5.1f} t/s  "
                f"draft={t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}  wall={w:6.0f}ms",
                flush=True,
            )
        out["multi_turn_total_s"] = round(tot_wall / 1000.0, 2)
        print(f"  -> Multi-turn total wall: {tot_wall / 1000.0:.2f}s", flush=True)
        return out
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


def main() -> None:
    gguf = sys.argv[1]
    results = []
    for name, env_extra, n_max, port in [
        ("mtp_k3_full248k", {}, 3, 18091),
        ("mtp_k3_short32k", {"QWEN_MTP_SHORTLIST": "32768"}, 3, 18092),
        ("mtp_k5_short32k", {"QWEN_MTP_SHORTLIST": "32768"}, 5, 18093),
    ]:
        results.append(test_variant(name, gguf, env_extra, n_max, port))

    # Check exact greedy output parity between full248k and short32k!
    print("\n=== Exact Greedy Output Parity (full248k vs short32k) ===")
    for rk in SUITE["regimes"]:
        p0 = results[0]["regimes"][rk]["content_prefix"]
        p1 = results[1]["regimes"][rk]["content_prefix"]
        print(f"  {rk:12s}: match={p0 == p1}")

    out_path = ROOT / "bench" / "results" / "p1_shortlist_ab.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
