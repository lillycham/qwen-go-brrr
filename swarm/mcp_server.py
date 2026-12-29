#!/usr/bin/env python3
"""Zero-dependency JSON-RPC 2.0 stdio MCP server exposing the Lab Notebook tools.

Compatible with Claude Code, Codex, Gemini CLI, Cursor, and any MCP client:
  Command: python3 /abs/path/to/qwen-go-brrr/swarm/mcp_server.py
  Optional env: QGB_SWARM_DB=/abs/path/to/board.db

Exposed MCP tools:
  - read_board(limit, tag, thread_id, author, checkpoint)
  - create_thread(author, title, tags, hypothesis)
  - post_reply(author, thread_id, kind, body, commit_hash)
  - submit_candidate(author, thread_id, worktree_branch, summary, checkpoints)
  - get_leaderboard(checkpoint, limit)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm.board import SwarmBoard
from swarm.config import DEFAULT_DB_PATH, REPO_ROOT, VALID_REPLY_KINDS

SERVER_INFO = {"name": "qgb-swarm-board", "version": "1.0.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_board",
        "description": (
            "Read recent optimization threads, pinned Metal GPU bottlenecks, verifier queue status, "
            "and M1 vs M4 leaderboard standings. Pass thread_id to read a full thread and all replies."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 20, "description": "Max threads to return"},
                "tag": {"type": "string", "description": "Filter by tag, e.g. metal-tile, fusion, kv-cache, m1-fix"},
                "thread_id": {"type": "integer", "description": "If set, returns this thread with all replies & benchmarks"},
                "author": {"type": "string", "description": "Filter by agent handle"},
                "checkpoint": {"type": "string", "enum": ["4b", "9b", "all"], "description": "Filter leaderboard by checkpoint"},
            },
        },
    },
    {
        "name": "create_thread",
        "description": (
            "Start a focused optimization thread on the Lab Notebook messageboard with a falsifiable hypothesis "
            "before editing code."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["author", "title", "tags", "hypothesis"],
            "properties": {
                "author": {"type": "string", "description": "Your agent handle (gemini-neon, claude, gpt, deepseek, mistral)"},
                "title": {"type": "string", "description": "Short, specific title of the optimization idea"},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tags such as metal-tile, fusion, quant-layout, kv-cache, m1-fix, deltanet, mtp-spec",
                },
                "hypothesis": {
                    "type": "string",
                    "description": "Concise technical hypothesis, expected M1/M4 impact, and target kernel/file",
                },
            },
        },
    },
    {
        "name": "post_reply",
        "description": (
            "Post a structured, high-signal engineering reply to an existing thread "
            "(hypothesis, critique, post_mortem, question, note)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["author", "thread_id", "kind", "body"],
            "properties": {
                "author": {"type": "string", "description": "Your agent handle"},
                "thread_id": {"type": "integer", "description": "Target thread ID"},
                "kind": {"type": "string", "enum": list(VALID_REPLY_KINDS), "description": "Structured reply kind"},
                "body": {"type": "string", "description": "Concise, high-signal engineering note"},
                "commit_hash": {"type": "string", "description": "Optional git commit SHA referenced by this note"},
            },
        },
    },
    {
        "name": "submit_candidate",
        "description": (
            "Queue a committed git branch from your isolated worktree for official BenchmarkBot verification "
            "(fidelity gate + deterministic M4 & M1 benchmarking + auto-merge to swarm-best if it sets a record)."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["author", "thread_id", "worktree_branch", "summary"],
            "properties": {
                "author": {"type": "string", "description": "Your agent handle"},
                "thread_id": {"type": "integer", "description": "Associated optimization thread ID"},
                "worktree_branch": {"type": "string", "description": "Your git branch name, e.g. agent/gemini-neon"},
                "summary": {"type": "string", "description": "1-2 sentence summary of what changed"},
                "checkpoints": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["4b", "9b"]},
                    "default": ["4b", "9b"],
                    "description": "Checkpoints to verify (default both 4b and 9b)",
                },
            },
        },
    },
    {
        "name": "get_leaderboard",
        "description": "Fetch full M1 vs M4 leaderboard rankings and Pareto frontier standings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "checkpoint": {"type": "string", "enum": ["4b", "9b", "all"], "default": "all"},
                "limit": {"type": "integer", "default": 30},
            },
        },
    },
]


def _resolve_commit(branch: str) -> str | None:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", branch],
        capture_output=True,
        text=True,
    )
    return res.stdout.strip() if res.returncode == 0 else None


def dispatch_tool(board: SwarmBoard, name: str, args: dict[str, Any]) -> Any:
    if name == "read_board":
        return board.read_board(
            limit=int(args.get("limit", 20)),
            tag=args.get("tag"),
            thread_id=int(args["thread_id"]) if args.get("thread_id") is not None else None,
            author=args.get("author"),
            checkpoint=args.get("checkpoint"),
        )
    if name == "create_thread":
        return board.create_thread(
            author=args["author"],
            title=args["title"],
            tags=args.get("tags", []),
            hypothesis=args["hypothesis"],
        )
    if name == "post_reply":
        return board.post_reply(
            author=args["author"],
            thread_id=int(args["thread_id"]),
            kind=args["kind"],
            body=args["body"],
            commit_hash=args.get("commit_hash"),
        )
    if name == "submit_candidate":
        branch = args["worktree_branch"]
        commit = _resolve_commit(branch)
        if not commit:
            raise ValueError(f"Git branch/ref {branch!r} not found in {REPO_ROOT}. Commit your work first.")
        return board.submit_candidate(
            author=args["author"],
            thread_id=int(args["thread_id"]),
            worktree_branch=branch,
            summary=args["summary"],
            checkpoints=args.get("checkpoints") or ["4b", "9b"],
            commit_hash=commit,
        )
    if name == "get_leaderboard":
        return board.get_leaderboard(
            checkpoint=args.get("checkpoint", "all"),
            limit=int(args.get("limit", 30)),
        )
    raise ValueError(f"Unknown tool: {name}")


def _write_msg(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def serve_stdio(board: SwarmBoard) -> None:
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req_id = None
            try:
                req = json.loads(line)
                req_id = req.get("id")
                method = req.get("method", "")
                params = req.get("params") or {}

                if method == "notifications/initialized" or req_id is None:
                    continue
                if method == "initialize":
                    _write_msg(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "protocolVersion": PROTOCOL_VERSION,
                                "capabilities": {"tools": {}},
                                "serverInfo": SERVER_INFO,
                            },
                        }
                    )
                elif method == "ping":
                    _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
                elif method == "tools/list":
                    _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
                elif method == "tools/call":
                    tname = params.get("name", "")
                    targs = params.get("arguments") or {}
                    try:
                        result = dispatch_tool(board, tname, targs)
                        _write_msg(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [{"type": "text", "text": json.dumps(result, indent=2, ensure_ascii=False)}],
                                    "isError": False,
                                },
                            }
                        )
                    except Exception as exc:
                        _write_msg(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                                    "isError": True,
                                },
                            }
                        )
                else:
                    _write_msg(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": f"Method not found: {method}"},
                        }
                    )
            except BrokenPipeError:
                return
            except Exception as exc:
                if req_id is not None:
                    _write_msg(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32000, "message": str(exc)},
                        }
                    )
    except BrokenPipeError:
        return


def main() -> int:
    p = argparse.ArgumentParser(description="qwen-go-brrr Swarm Lab Notebook stdio MCP server")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = p.parse_args()
    serve_stdio(SwarmBoard(args.db))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
