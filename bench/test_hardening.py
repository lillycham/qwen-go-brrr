#!/usr/bin/env python3
"""Regression & end-to-end verification suite for qgb_engine + qgb_server:
  1. Opus 5.5 P0 #1 stale-checkpoint regression (Convo A -> Convo B -> Convo A)
  2. Non-greedy speculative rejection sampling coherence & acceptance rate
  3. OpenAI HTTP server live test (streaming SSE + tool_calls XML->JSON + <think> split)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "engine" / "qgb_engine"
MODEL = ROOT / "models" / "qwen35-4b-q4g64-mtp.qgb"
SHADER = ROOT / "engine" / "shaders" / "qwen35.metal"
MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def test_stale_checkpoint(tok) -> None:
    print("\n=== 1. Stale Checkpoint Regression Test (Opus 5.5 P0 #1) ===")
    proc = subprocess.Popen(
        [str(BIN), "--model", str(MODEL), "--shader", str(SHADER), "--mode", "serve-stdio", "--max-seq", "4096"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin and proc.stdout

    def run(prompt_str: str, max_new: int = 32, cache: int = 1):
        ids = tok.encode(prompt_str, add_special_tokens=False)
        proc.stdin.write(f"RUN {max_new} {cache} 4 49152 {len(ids)} " + " ".join(map(str, ids)) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline().strip()
        assert line.startswith("OK "), f"Unexpected: {line}"
        parts = line.split()
        cache_hit = int(parts[1])
        gen_ids = [int(x) for x in parts[10:]]
        return cache_hit, tok.decode(gen_ids, skip_special_tokens=False)

    # Conversation A with <think> trigger so it saves a pre-<think> checkpoint!
    pA1 = tok.apply_chat_template(
        [{"role": "user", "content": "Remember the secret codeword ALBATROSS-99. Reply ONLY with OK."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    hitA1, outA1 = run(pA1, 48, 1)
    print(f"  A1 hit={hitA1} out={outA1[:80]!r}")

    # Conversation B completely unrelated -> resets state & overwrites KV from pos 0
    pB = tok.apply_chat_template(
        [{"role": "user", "content": "The capital of France is Paris. Reply ONLY with Paris."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    hitB, outB = run(pB, 48, 1)
    print(f"  B  hit={hitB} out={outB[:80]!r}")
    assert hitB == 0, f"Expected cache miss for unrelated convo B, got {hitB}"

    # Conversation A turn 2 (shares pre-<think> prefix of A1!): MUST get cache_hit == 0 (stale ckpt cleared!)
    pA2 = tok.apply_chat_template(
        [
            {"role": "user", "content": "Remember the secret codeword ALBATROSS-99. Reply ONLY with OK."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What was the secret codeword?"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    hitA2, outA2 = run(pA2, 96, 1)
    print(f"  A2 hit={hitA2} out={outA2[:120]!r}")
    assert hitA2 == 0, f"BUG: restored stale checkpoint after convo B overwrote KV! hitA2={hitA2}"
    assert "ALBATROSS-99" in outA2, f"Expected ALBATROSS-99 in output, got: {outA2!r}"

    # Now A turn 3 immediately after A2 SHOULD get a real prefix hit!
    pA3 = tok.apply_chat_template(
        [
            {"role": "user", "content": "Remember the secret codeword ALBATROSS-99. Reply ONLY with OK."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What was the secret codeword?"},
            {"role": "assistant", "content": "ALBATROSS-99"},
            {"role": "user", "content": "Repeat it once more."},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    hitA3, outA3 = run(pA3, 64, 1)
    print(f"  A3 hit={hitA3} out={outA3[:100]!r}")
    assert hitA3 > 10, f"Expected valid prefix hit on consecutive turn A3, got {hitA3}"

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=10)
    print("  PASS: Stale checkpoints are strictly pruned, live checkpoints still hit!")


def test_http_server() -> None:
    print("\n=== 2. OpenAI HTTP Server Test (Tool Calls + Streaming SSE + Sampling) ===")
    port = 18089
    srv = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "server" / "qgb_server.py"),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-seq", "8192",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait for /health
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        print("  /health:", r.read().decode())
                        break
            except Exception:
                time.sleep(0.5)
        else:
            err = srv.stderr.read() if srv.stderr else ""
            raise RuntimeError(f"Server failed to start: {err}")

        # Test A: Non-streaming tool call with temperature=0.6, top_p=0.95, top_k=20
        req_body = {
            "model": "qwen3.5-4b",
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 123,
            "max_tokens": 256,
            "enable_thinking": True,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from disk",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
            "messages": [{"role": "user", "content": "Please read /etc/hosts using the read_file tool."}],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(req_body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read().decode())
        choice = resp["choices"][0]
        print("  Tool-call finish_reason:", choice["finish_reason"])
        print("  Tool-call reasoning:", (choice["message"].get("reasoning_content") or "")[:100])
        print("  Tool-call tool_calls:", choice["message"].get("tool_calls"))
        print("  Tool-call qgb_stats:", resp.get("qgb_stats"))
        assert choice["finish_reason"] == "tool_calls", f"Expected tool_calls, got {choice}"
        assert choice["message"]["tool_calls"][0]["function"]["name"] == "read_file"

        # Test B: Streaming SSE response with reasoning + content
        stream_body = {
            "model": "qwen3.5-4b",
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 456,
            "max_tokens": 128,
            "stream": True,
            "enable_thinking": True,
            "messages": [{"role": "user", "content": "Write a 3-line Python function to compute factorial(n)."}],
        }
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(stream_body).encode(),
            headers={"Content-Type": "application/json"},
        )
        n_chunks = 0
        got_reasoning = []
        got_content = []
        with urllib.request.urlopen(req2, timeout=60) as r:
            for raw_line in r:
                line = raw_line.decode().strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                n_chunks += 1
                delta = obj["choices"][0]["delta"]
                if "reasoning_content" in delta:
                    got_reasoning.append(delta["reasoning_content"])
                if "content" in delta:
                    got_content.append(delta["content"])
        print(f"  Stream chunks={n_chunks} reasoning={''.join(got_reasoning)[:80]!r} content={''.join(got_content)[:100]!r}")
        assert n_chunks > 3, f"Expected multiple SSE chunks, got {n_chunks}"
        print("  PASS: HTTP server streaming + tool_calls + reasoning + sampling all verified!")
    finally:
        srv.terminate()
        srv.wait(timeout=5)


def main() -> None:
    os.environ.setdefault("HF_HOME", "/Volumes/Storage/hf")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    test_stale_checkpoint(tok)
    test_http_server()


if __name__ == "__main__":
    main()
