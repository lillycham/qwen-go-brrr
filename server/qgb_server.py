#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for qgb_engine (Qwen3.5 native Metal engine).

Supports:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions (streaming SSE & non-streaming)
  - Qwen3.5 chat_template.jinja with tools, thinking (<think> -> reasoning_content),
    and XML <tool_call> -> OpenAI tool_calls JSON conversion
  - Persistent pre-<think> prefix caching & hybrid N-gram + MTP speculative sampling
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "build" / "engine" / "qgb_engine"
DEFAULT_MODEL = ROOT / "models" / "qwen35-4b-q4g64-mtp.qgb"
DEFAULT_SHADER = ROOT / "engine" / "shaders" / "qwen35.metal"
DEFAULT_TOKENIZER = "Qwen/Qwen3.5-4B"
DEFAULT_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

EOS_IDS = {248046, 248044}  # <|im_end|>, <|endoftext|>

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _coerce_param_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s in ("true", "false", "null") or s[0] in '{["-0123456789':
        try:
            return json.loads(s)
        except Exception:
            pass
    return raw


def parse_qwen35_output(text: str, started_in_think: bool) -> tuple[str, str, list[dict[str, Any]]]:
    """Split Qwen3.5 output into (reasoning_content, visible_content, tool_calls)."""
    reasoning = ""
    rest = text

    if started_in_think:
        if "</think>" in rest:
            r_part, rest = rest.split("</think>", 1)
            reasoning = r_part.strip()
            rest = rest.lstrip("\n")
        else:
            # Truncated mid-think
            return rest.strip(), "", []
    elif "<think>" in rest and "</think>" in rest:
        pre, after_open = rest.split("<think>", 1)
        r_part, post = after_open.split("</think>", 1)
        reasoning = r_part.strip()
        rest = (pre + post).lstrip("\n")

    tool_calls: list[dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(rest):
        block = m.group(1)
        fm = _FUNC_RE.search(block)
        if not fm:
            continue
        fn_name = fm.group(1).strip()
        body = fm.group(2)
        args: dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(body):
            args[pm.group(1).strip()] = _coerce_param_value(pm.group(2))
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )

    visible = _TOOL_CALL_RE.sub("", rest).strip()
    return reasoning, visible, tool_calls


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepare OpenAI messages for Qwen3.5's chat_template.jinja."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            fixed_tcs = []
            for tc in m["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        if isinstance(parsed, dict):
                            fn["arguments"] = parsed
                    except Exception:
                        pass
                tc_copy["function"] = fn
                fixed_tcs.append(tc_copy)
            m["tool_calls"] = fixed_tcs
        out.append(m)
    return out


class QgbWorker:
    """Thread-safe wrapper around a persistent `qgb_engine --mode serve-stdio` process."""

    def __init__(
        self,
        bin_path: Path,
        model_path: Path,
        shader_path: Path,
        tokenizer_id: str,
        tokenizer_rev: str | None,
        max_seq: int,
        n_draft: int,
        shortlist: int,
    ) -> None:
        self.bin_path = bin_path
        self.model_path = model_path
        self.shader_path = shader_path
        self.max_seq = max_seq
        self.n_draft = n_draft
        self.shortlist = shortlist
        self.lock = threading.Lock()

        tok_kwargs: dict[str, Any] = {}
        if tokenizer_rev:
            tok_kwargs["revision"] = tokenizer_rev
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, **tok_kwargs)

        self.proc = subprocess.Popen(
            [
                str(bin_path),
                "--model", str(model_path),
                "--shader", str(shader_path),
                "--mode", "serve-stdio",
                "--max-seq", str(max_seq),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin and self.proc.stdout
        # Quick health check via RESET
        self.proc.stdin.write("RESET\n")
        self.proc.stdin.flush()
        r = self.proc.stdout.readline()
        if not r.startswith("RESET_OK"):
            raise RuntimeError(f"qgb_engine failed startup handshake: {r!r}")

    def close(self) -> None:
        with self.lock:
            if self.proc.poll() is None and self.proc.stdin:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                except Exception:
                    pass
                self.proc.wait(timeout=5)

    def stream_tokens(
        self,
        prompt_ids: list[int],
        max_new: int,
        temp: float,
        top_p: float,
        top_k: int,
        seed: int,
        use_cache: bool = True,
    ) -> Iterator[tuple[str, Any]]:
        """Yields ('tok', [ids...]) batches live, then ('done', stats_dict)."""
        assert self.proc.stdin and self.proc.stdout
        with self.lock:
            cmd = (
                f"STREAM_SAMP {max_new} {1 if use_cache else 0} {self.n_draft} {self.shortlist} "
                f"{temp:.6f} {top_p:.6f} {top_k} {seed} {len(prompt_ids)} "
                + " ".join(map(str, prompt_ids))
                + "\n"
            )
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()

            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("qgb_engine exited unexpectedly")
                line = line.strip()
                if line.startswith("TOK "):
                    toks = [int(x) for x in line[4:].split()]
                    yield ("tok", toks)
                elif line.startswith("DONE "):
                    parts = line.split()
                    stats = {
                        "cache_hit": int(parts[1]),
                        "eval_toks": int(parts[2]),
                        "pp_ms": float(parts[3]),
                        "gen_toks": int(parts[4]),
                        "gen_ms": float(parts[5]),
                        "draft_acc": int(parts[6]),
                        "draft_tot": int(parts[7]),
                        "ngram_steps": int(parts[8]),
                        "gpu_mb": float(parts[9]),
                    }
                    yield ("done", stats)
                    return


def make_handler(worker: QgbWorker, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[qgb-http] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {"status": "ok", "model": model_name, "max_seq": worker.max_seq},
                )
            elif self.path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": model_name, "object": "model", "created": now, "owned_by": "qwen-go-brrr"},
                            {"id": "Qwen/Qwen3.5-4B", "object": "model", "created": now, "owned_by": "qwen-go-brrr"},
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Unknown path {self.path}"}})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            messages = req.get("messages")
            if not messages or not isinstance(messages, list):
                self._send_json(400, {"error": {"message": "messages must be a non-empty list"}})
                return

            tools = req.get("tools")
            ctk = req.get("chat_template_kwargs") or {}
            enable_thinking = req.get("enable_thinking", ctk.get("enable_thinking", True))
            stream = bool(req.get("stream", False))
            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 2048)
            temp = float(req.get("temperature", 0.7))
            top_p = float(req.get("top_p", 0.95))
            top_k = int(req.get("top_k", 20 if temp > 0 else 0))
            seed = int(req.get("seed") if req.get("seed") is not None else (time.time_ns() & 0xFFFFFFFF))
            req_model = req.get("model") or model_name

            try:
                norm_msgs = normalize_messages(messages)
                prompt_str = worker.tokenizer.apply_chat_template(
                    norm_msgs,
                    tools=tools if tools else None,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(enable_thinking),
                )
            except Exception as e:
                self._send_json(400, {"error": {"message": f"chat_template error: {e}"}})
                return

            prompt_ids = worker.tokenizer.encode(prompt_str, add_special_tokens=False)
            if len(prompt_ids) >= worker.max_seq:
                self._send_json(
                    400,
                    {"error": {"message": f"Prompt length {len(prompt_ids)} exceeds max_seq={worker.max_seq}"}},
                )
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            started_in_think = bool(enable_thinking)

            if not stream:
                all_ids: list[int] = []
                stats: dict[str, Any] = {}
                for kind, payload in worker.stream_tokens(prompt_ids, max_tokens, temp, top_p, top_k, seed):
                    if kind == "tok":
                        all_ids.extend(payload)
                    elif kind == "done":
                        stats = payload

                hit_eos = bool(all_ids and all_ids[-1] in EOS_IDS)
                clean_ids = [t for t in all_ids if t not in EOS_IDS]
                raw_text = worker.tokenizer.decode(clean_ids, skip_special_tokens=False)
                reasoning, content, tool_calls = parse_qwen35_output(raw_text, started_in_think)

                msg: dict[str, Any] = {"role": "assistant", "content": content if content else None}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if tool_calls:
                    msg["tool_calls"] = tool_calls

                finish_reason = "tool_calls" if tool_calls else ("stop" if hit_eos else "length")
                gen_s = stats.get("gen_ms", 0.0) * 1e-3
                gen_tps = round((max(0, len(all_ids) - 1) / gen_s), 1) if gen_s > 0 else 0.0
                resp = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(all_ids),
                        "total_tokens": len(prompt_ids) + len(all_ids),
                    },
                    "qgb_stats": {**stats, "gen_tps": gen_tps},
                }
                self._send_json(200, resp)
                return

            # Streaming SSE mode
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def send_sse(obj: dict[str, Any]) -> None:
                data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            send_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )

            all_ids: list[int] = []
            stats: dict[str, Any] = {}
            in_think = started_in_think
            in_tool = False
            sent_text_len = 0
            pending_buf = ""
            full_clean_ids: list[int] = []

            for kind, payload in worker.stream_tokens(prompt_ids, max_tokens, temp, top_p, top_k, seed):
                if kind == "done":
                    stats = payload
                    break

                all_ids.extend(payload)
                for tid in payload:
                    if tid not in EOS_IDS:
                        full_clean_ids.append(tid)

                decoded = worker.tokenizer.decode(full_clean_ids, skip_special_tokens=False)
                # Avoid emitting incomplete replacement chars at UTF-8 boundaries
                if decoded.endswith("\ufffd"):
                    continue
                new_text = decoded[sent_text_len:]
                sent_text_len = len(decoded)
                if not new_text:
                    continue

                pending_buf += new_text

                while pending_buf:
                    if in_think:
                        end_idx = pending_buf.find("</think>")
                        if end_idx != -1:
                            chunk = pending_buf[:end_idx]
                            if chunk:
                                send_sse(
                                    {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": req_model,
                                        "choices": [
                                            {"index": 0, "delta": {"reasoning_content": chunk}, "finish_reason": None}
                                        ],
                                    }
                                )
                            pending_buf = pending_buf[end_idx + len("</think>") :].lstrip("\n")
                            in_think = False
                            continue
                        # Keep trailing up to 7 chars in case "</think>" is split across batches
                        if len(pending_buf) > 8:
                            emit = pending_buf[:-8]
                            pending_buf = pending_buf[-8:]
                            send_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req_model,
                                    "choices": [
                                        {"index": 0, "delta": {"reasoning_content": emit}, "finish_reason": None}
                                    ],
                                }
                            )
                        break
                    elif not in_tool:
                        tc_idx = pending_buf.find("<tool_call>")
                        if tc_idx != -1:
                            pre = pending_buf[:tc_idx]
                            if pre:
                                send_sse(
                                    {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": req_model,
                                        "choices": [{"index": 0, "delta": {"content": pre}, "finish_reason": None}],
                                    }
                                )
                            pending_buf = pending_buf[tc_idx:]
                            in_tool = True
                            break
                        if len(pending_buf) > 11:
                            emit = pending_buf[:-11]
                            pending_buf = pending_buf[-11:]
                            send_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req_model,
                                    "choices": [{"index": 0, "delta": {"content": emit}, "finish_reason": None}],
                                }
                            )
                        break
                    else:
                        # Buffering tool_call XML until completion
                        break

            # Flush any remaining buffered text or parsed tool calls
            tool_calls: list[dict[str, Any]] = []
            if in_tool:
                _, trailing_vis, tool_calls = parse_qwen35_output(pending_buf, False)
                if trailing_vis:
                    send_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": trailing_vis}, "finish_reason": None}],
                        }
                    )
                for idx, tc in enumerate(tool_calls):
                    send_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": tc["function"],
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
            elif pending_buf:
                key = "reasoning_content" if in_think else "content"
                send_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req_model,
                        "choices": [{"index": 0, "delta": {key: pending_buf}, "finish_reason": None}],
                    }
                )

            hit_eos = bool(all_ids and all_ids[-1] in EOS_IDS)
            finish_reason = "tool_calls" if tool_calls else ("stop" if hit_eos else "length")
            send_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(all_ids),
                        "total_tokens": len(prompt_ids) + len(all_ids),
                    },
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="OpenAI-compatible server for qgb_engine (Qwen3.5 Metal)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--shader", type=Path, default=DEFAULT_SHADER)
    p.add_argument("--model-name", default="qwen3.5-4b")
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--tokenizer-rev", default=DEFAULT_REV)
    p.add_argument("--max-seq", type=int, default=65536)
    p.add_argument("--draft", type=int, default=4)
    p.add_argument("--shortlist", type=int, default=49152)
    args = p.parse_args()

    os.environ.setdefault("HF_HOME", "/Volumes/Storage/hf")
    worker = QgbWorker(
        bin_path=args.bin,
        model_path=args.model,
        shader_path=args.shader,
        tokenizer_id=args.tokenizer,
        tokenizer_rev=args.tokenizer_rev if args.tokenizer == DEFAULT_TOKENIZER else None,
        max_seq=args.max_seq,
        n_draft=args.draft,
        shortlist=args.shortlist,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(worker, args.model_name))
    print(f"[qgb-http] Serving {args.model_name} (max_seq={args.max_seq}) on http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.close()


if __name__ == "__main__":
    main()
