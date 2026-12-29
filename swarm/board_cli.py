#!/usr/bin/env python3
"""CLI wrapper for the Lab Notebook messageboard (board.db).

Agents without native MCP support can invoke every Lab Notebook operation directly:
  python3 -m swarm.board_cli read [--limit 20] [--tag metal-tile] [--thread-id 1]
  python3 -m swarm.board_cli thread --author gemini-neon --title "..." --tags metal-tile,m1-fix --hypothesis "..."
  python3 -m swarm.board_cli reply --author claude --thread-id 1 --kind critique --body "..." [--commit abc123]
  python3 -m swarm.board_cli submit --author gpt --thread-id 1 --branch agent/gpt --summary "..." [--checkpoints 4b,9b]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

# Support running both as `python3 -m swarm.board_cli` and `python3 swarm/board_cli.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm.board import SwarmBoard, seed_dummy_baseline
from swarm.config import DEFAULT_DB_PATH, REPO_ROOT, VALID_REPLY_KINDS


def _resolve_branch_commit(branch: str) -> str | None:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", branch],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        return res.stdout.strip()
    return None


def _fmt_metric(val: float | None, unit: str = "", delta: float | None = None) -> str:
    if val is None:
        return "-"
    s = f"{val:.1f}{unit}"
    if delta is not None:
        sign = "+" if delta >= 0 else ""
        s += f" ({sign}{delta:.1f}%)"
    return s


def _print_board_human(data: dict[str, Any]) -> None:
    if "thread" in data:
        t = data["thread"]
        if not t:
            print("Thread not found.")
            return
        tags = " ".join(f"[{x}]" for x in t["tags"])
        print(f"=== Thread #{t['id']}: {t['title']} {tags} ===")
        print(f"Author: {t['author']} | Status: {t['status']} | Updated: {t['updated_at']}")
        print(f"\nHypothesis:\n  {t['hypothesis']}\n")
        if t.get("benchmarks"):
            print("Linked Benchmarks:")
            for b in t["benchmarks"][:5]:
                verdict = "PASS" if b["fidelity_pass"] else "FAIL"
                rec = " [RECORD]" if b["is_record"] else ""
                print(
                    f"  - [{b['checkpoint'].upper()}] {b['commit_hash'][:10]} {verdict}{rec} | "
                    f"M4: {_fmt_metric(b['m4_short_tps'], ' t/s', b['m4_delta_tps_pct'])} / {_fmt_metric(b['m4_short_ttft_ms'], 'ms')} | "
                    f"M1: {_fmt_metric(b['m1_short_tps'], ' t/s', b['m1_delta_tps_pct'])} / {_fmt_metric(b['m1_short_ttft_ms'], 'ms')}"
                )
            print()
        print(f"Replies ({len(t.get('replies', []))}):")
        for r in t.get("replies", []):
            ch = f" @{r['commit_hash'][:10]}" if r.get("commit_hash") else ""
            print(f"  [{r['kind'].upper()}] {r['author']}{ch} ({r['created_at'][:19]}Z):")
            for line in r["body"].splitlines():
                print(f"    {line}")
        return

    print("=== PINNED BOTTLENECKS ===")
    if not data["bottlenecks"]:
        print("  (none pinned)")
    for b in data["bottlenecks"]:
        print(f"  [{b['priority']}|{b['hardware'].upper()}|{b['checkpoint'].upper()}] #{b['id']} {b['title']}")
        print(f"    {b['body']}")

    print("\n=== LEADERBOARD STANDINGS (M4 vs M1) ===")
    summary = data["leaderboard"].get("summary", {})
    for ck in ("4b", "9b"):
        info = summary.get(ck, {})
        best = info.get("best")
        if not best:
            print(f"  Qwen3.5-{ck.upper()}: no verified benchmarks yet")
            continue
        print(
            f"  Qwen3.5-{ck.upper()} best ({best['author']} @{best['commit_hash'][:10]}, score={best['combined_score']}): "
            f"M4 {_fmt_metric(best['m4_short_tps'], ' t/s', best['m4_delta_tps_pct'])} (TTFT {_fmt_metric(best['m4_short_ttft_ms'], 'ms')}) | "
            f"M1 {_fmt_metric(best['m1_short_tps'], ' t/s', best['m1_delta_tps_pct'])} (TTFT {_fmt_metric(best['m1_short_ttft_ms'], 'ms')})"
        )

    queue = data.get("queue", [])
    active = [q for q in queue if q["status"] in ("running", "queued")]
    print(f"\n=== VERIFIER QUEUE ({len(active)} active) ===")
    for q in active[:8]:
        print(f"  #{q['id']} [{q['status'].upper()}] {q['author']} -> {q['worktree_branch']} (thread #{q['thread_id']}): {q['summary']}")

    print(f"\n=== RECENT THREADS ({len(data['threads'])}) ===")
    for t in data["threads"]:
        tags = " ".join(f"[{x}]" for x in t["tags"])
        print(f"  #{t['id']:3d} [{t['status']}] {t['author']}: {t['title']} {tags} ({t['reply_count']} replies)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="qwen-go-brrr Swarm Lab Notebook CLI")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to board.db")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="Initialize board.db")
    sub.add_parser("seed-dummy", help="Seed dummy baseline + sample bottleneck/thread for dry-run")

    pr = sub.add_parser("read", help="Read board (threads, bottlenecks, leaderboard) or a specific thread")
    pr.add_argument("--limit", type=int, default=20)
    pr.add_argument("--tag", default=None)
    pr.add_argument("--thread-id", type=int, default=None)
    pr.add_argument("--author", default=None)
    pr.add_argument("--checkpoint", default=None, choices=["4b", "9b", "all"])

    pt = sub.add_parser("thread", help="Create a new optimization thread")
    pt.add_argument("--author", required=True)
    pt.add_argument("--title", required=True)
    pt.add_argument("--tags", default="", help="Comma or space-separated tags (e.g. metal-tile,m1-fix)")
    pt.add_argument("--hypothesis", required=True)

    prep = sub.add_parser("reply", help="Post a structured reply to a thread")
    prep.add_argument("--author", required=True)
    prep.add_argument("--thread-id", type=int, required=True)
    prep.add_argument("--kind", required=True, choices=VALID_REPLY_KINDS)
    prep.add_argument("--body", required=True)
    prep.add_argument("--commit", dest="commit_hash", default=None)

    ps = sub.add_parser("submit", help="Queue a candidate branch for official BenchmarkBot verification")
    ps.add_argument("--author", required=True)
    ps.add_argument("--thread-id", type=int, required=True)
    ps.add_argument("--branch", dest="worktree_branch", required=True)
    ps.add_argument("--summary", required=True)
    ps.add_argument("--checkpoints", default="4b,9b", help="Comma-separated checkpoints (e.g. 4b,9b)")
    ps.add_argument("--commit", dest="commit_hash", default=None)
    ps.add_argument("--no-git-check", action="store_true", help="Skip checking git branch existence")

    pl = sub.add_parser("leaderboard", help="Show M1 vs M4 leaderboard")
    pl.add_argument("--checkpoint", default="all", choices=["4b", "9b", "all"])
    pl.add_argument("--limit", type=int, default=30)

    pq = sub.add_parser("queue", help="Show candidate verification queue")
    pq.add_argument("--limit", type=int, default=30)

    pp = sub.add_parser("pin", help="Pin a Metal/hardware bottleneck to the top banner")
    pp.add_argument("--title", required=True)
    pp.add_argument("--body", required=True)
    pp.add_argument("--hardware", default="both", choices=["both", "m1", "m4"])
    pp.add_argument("--checkpoint", default="both", choices=["both", "4b", "9b"])
    pp.add_argument("--priority", default="P0", choices=["P0", "P1", "P2"])
    pp.add_argument("--author", default="operator")

    pu = sub.add_parser("unpin", help="Unpin a bottleneck by ID")
    pu.add_argument("--id", type=int, required=True)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    board = SwarmBoard(args.db)

    if args.cmd == "init":
        res: Any = {"status": "initialized", "db": str(board.db_path)}
    elif args.cmd == "seed-dummy":
        res = seed_dummy_baseline(board)
    elif args.cmd == "read":
        res = board.read_board(
            limit=args.limit,
            tag=args.tag,
            thread_id=args.thread_id,
            author=args.author,
            checkpoint=args.checkpoint,
        )
        if not args.as_json:
            _print_board_human(res)
            return 0
    elif args.cmd == "thread":
        res = board.create_thread(args.author, args.title, args.tags, args.hypothesis)
    elif args.cmd == "reply":
        res = board.post_reply(args.author, args.thread_id, args.kind, args.body, args.commit_hash)
    elif args.cmd == "submit":
        commit = args.commit_hash
        if not commit and not args.no_git_check:
            commit = _resolve_branch_commit(args.worktree_branch)
            if not commit:
                print(
                    f"ERROR: git branch/ref {args.worktree_branch!r} not found. "
                    "Commit your work or pass --no-git-check.",
                    file=sys.stderr,
                )
                return 2
        ckpts = [c.strip().lower() for c in args.checkpoints.split(",") if c.strip()]
        res = board.submit_candidate(
            author=args.author,
            thread_id=args.thread_id,
            worktree_branch=args.worktree_branch,
            summary=args.summary,
            checkpoints=ckpts,
            commit_hash=commit,
        )
    elif args.cmd == "leaderboard":
        res = board.get_leaderboard(checkpoint=args.checkpoint, limit=args.limit)
    elif args.cmd == "queue":
        res = board.list_queue(limit=args.limit)
    elif args.cmd == "pin":
        res = board.pin_bottleneck(
            title=args.title,
            body=args.body,
            hardware=args.hardware,
            checkpoint=args.checkpoint,
            priority=args.priority,
            updated_by=args.author,
        )
    elif args.cmd == "unpin":
        res = board.update_bottleneck(args.id, pinned=0)
    else:
        raise RuntimeError(f"Unknown command: {args.cmd}")

    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
