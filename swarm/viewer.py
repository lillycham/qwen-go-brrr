#!/usr/bin/env python3
"""Live lab notebook for the multi-model qwen-go-brrr swarm run.

Pure Python 3 stdlib (ThreadingHTTPServer and Server-Sent Events). The page is one
self-contained document with no external assets, so it works offline. It shows:
  - 4B and 9B bests on M4 and M1, and what BenchmarkBot is running now
  - Decode, TTFT and M1-vs-M4 Pareto charts drawn as inline SVG
  - Leaderboard and benchmark readouts with the thermal-invariant M4 paired gain
  - The dialogue as a chronological feed or as threads, with an operator reply form
  - Editable pinned bottlenecks and a tinted `git show` view

Usage:
  python3 -m swarm.viewer [--host 127.0.0.1] [--port 8765] [--db swarm/board.db]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm.board import SwarmBoard
from swarm.config import AGENT_PROFILES, DEFAULT_AGENTS, DEFAULT_DB_PATH, REPO_ROOT

SHA_RE = re.compile(r"^[0-9a-fA-F]{6,40}$")


MAX_DIFF_CHARS = 400_000


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=10,
    )


def _safe_git_show(sha: str) -> dict[str, Any]:
    if not SHA_RE.match(sha):
        return {"error": "invalid commit hash"}
    try:
        res = _git("show", "--stat", "--patch", "--unified=3", "-m", "--first-parent", sha)
        info = _git("show", "-s", "--format=%H%x00%an%x00%ad%x00%s%x00%b", "--date=format:%Y-%m-%d %H:%M", sha)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"error": f"git show failed: {exc}"}
    if res.returncode != 0:
        return {"error": res.stderr.strip() or "commit not found"}
    text = res.stdout
    truncated = len(text) > MAX_DIFF_CHARS
    if truncated:
        text = text[:MAX_DIFF_CHARS] + f"\n... [diff truncated at {MAX_DIFF_CHARS // 1000} KB]"
    out: dict[str, Any] = {"sha": sha, "diff": text, "truncated": truncated}
    fields = info.stdout.split("\0")
    if info.returncode == 0 and len(fields) == 5:
        out.update(zip(("full_sha", "author", "date", "subject", "body"), (f.strip() for f in fields)))
    return out


def _board_overview(board: SwarmBoard) -> dict[str, Any]:
    """Every thread with its participants, last reply and latest candidate, plus entry counts per author."""
    activity: dict[str, dict[str, Any]] = {
        a: {"threads": 0, "replies": 0, "candidates": 0, "last": None} for a in DEFAULT_AGENTS
    }

    def _count(author: str, field: str, n: int, last: str | None) -> None:
        row = activity.setdefault(author, {"threads": 0, "replies": 0, "candidates": 0, "last": None})
        row[field] += n
        row["last"] = max(filter(None, (row["last"], last)), default=None)

    conn = board._connect()
    try:
        threads = []
        for r in conn.execute("SELECT * FROM threads ORDER BY updated_at DESC, id DESC"):
            t = dict(r)
            t["tags"] = json.loads(t.pop("tags_json") or "[]")
            t.update(reply_count=0, participants={}, last_reply=None, candidate=None)
            threads.append(t)
            _count(t["author"], "threads", 1, t["created_at"])
        by_id = {t["id"]: t for t in threads}

        for r in conn.execute(
            "SELECT thread_id, author, COUNT(*) AS n, MAX(created_at) AS last FROM replies GROUP BY thread_id, author"
        ):
            _count(r["author"], "replies", r["n"], r["last"])
            if t := by_id.get(r["thread_id"]):
                t["participants"][r["author"]] = r["n"]
                t["reply_count"] += r["n"]
        for r in conn.execute(
            "SELECT thread_id, author, kind, substr(body, 1, 600) AS body, created_at FROM replies "
            "WHERE id IN (SELECT MAX(id) FROM replies GROUP BY thread_id)"
        ):
            if t := by_id.get(r["thread_id"]):
                t["last_reply"] = {k: r[k] for k in ("author", "kind", "body", "created_at")}
        for r in conn.execute("SELECT id, thread_id, author, status, queued_at FROM candidates ORDER BY id"):
            _count(r["author"], "candidates", 1, r["queued_at"])
            if t := by_id.get(r["thread_id"]):
                t["candidate"] = {"id": r["id"], "author": r["author"], "status": r["status"]}
    finally:
        conn.close()
    return {"threads": threads, "activity": activity, "agents": DEFAULT_AGENTS}


def _slim_leaderboard(lb: dict[str, Any]) -> dict[str, Any]:
    """Drop per-trial samples, and the ranked copy of history, from the payload the page polls."""

    def _slim(row: dict[str, Any] | None) -> dict[str, Any] | None:
        if row is None:
            return None
        raw: dict[str, Any] = {}
        for dev, res in (row.get("raw") or {}).items():
            if isinstance(res, dict):
                raw[dev] = {
                    "short_fidelity": res.get("short_fidelity"),
                    "short": {"paired_control": (res.get("short") or {}).get("paired_control")},
                }
        return {**row, "raw": raw}

    return {
        "history": [_slim(r) for r in lb["history"]],
        "summary": {ck: {k: _slim(r) for k, r in s.items()} for ck, s in lb["summary"].items()},
    }


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>qwen-go-brrr swarm</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='3' fill='%232a2722'/%3E%3Cpath d='M3 12 6.5 7l3 2.5L13 4' fill='none' stroke='%23d8bd6a' stroke-width='1.8'/%3E%3C/svg%3E" />
<script>try { document.documentElement.dataset.theme = localStorage.getItem('qgb.theme') || 'dark'; } catch (e) {}</script>
<style>
:root {
  color-scheme: dark;
  --bg: #1a1815;
  --surface: #211f1b;
  --raised: #2a2722;
  --line: #35312a;
  --line-2: #4d473d;
  --margin-rule: #5c3f38;
  --ink: #ece4d4;
  --ink-2: #b8ae9b;
  --ink-3: #968c7a;
  --accent: #d8bd6a;
  --selected: #3a3424;
  --m4: #4596d3;
  --m1: #d8703a;
  --good: #8dba72;
  --bad: #e57f75;
  --violet: #b9a2dc;
  --teal: #77bcb6;
  --orange: #e39a5c;
  --blue: #86b8e0;
  --scrim: rgba(12, 10, 8, .62);
  --agent-mix: 70%;
  --serif: Charter, "Bitstream Charter", "Iowan Old Style", Georgia, serif;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
  --mono: ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace;
  --topbar: 53px;
}
:root[data-theme="paper"] {
  color-scheme: light;
  --bg: #f2ebd3;
  --surface: #faf5e2;
  --raised: #eee5c8;
  --line: #dfd5b4;
  --line-2: #c0b48d;
  --margin-rule: #d9a79a;
  --ink: #2b2720;
  --ink-2: #5c5443;
  --ink-3: #6f654f;
  --accent: #735910;
  --selected: #e6d9a4;
  --m4: #2a72b5;
  --m1: #c0561b;
  --good: #3a6b23;
  --bad: #ab332b;
  --violet: #664a9b;
  --teal: #1f6964;
  --orange: #9a4a12;
  --blue: #235f98;
  --scrim: rgba(70, 58, 30, .38);
  --agent-mix: 68%;
}
* { box-sizing: border-box; }
html { scroll-padding-top: calc(var(--topbar) + 60px); }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 13.5px/1.5 var(--sans); -webkit-font-smoothing: antialiased;
}
h1, h2, h3, p { margin: 0; }
h2 { font: 700 18px/1.3 var(--serif); }
code, pre, .mono { font-family: var(--mono); }
.num { font-variant-numeric: tabular-nums; }
[hidden] { display: none !important; }

button, input, select, textarea { font: inherit; color: inherit; }
button { cursor: pointer; }
.btn {
  padding: 5px 11px; border-radius: 6px; background: var(--raised);
  border: 1px solid var(--line-2); color: var(--ink); white-space: nowrap;
}
.btn:hover { border-color: var(--ink-3); }
.btn.primary { background: var(--accent); border-color: var(--accent); color: var(--bg); font-weight: 600; }
.btn.primary:hover { filter: brightness(1.08); }
.btn[disabled] { opacity: .5; cursor: default; }
.link { background: none; border: 0; padding: 0; color: var(--ink-2); text-align: left; }
.link:hover, a:hover { color: var(--accent); text-decoration: underline; text-underline-offset: 3px; }
a { color: var(--blue); text-decoration: none; }
.sha { font: 12px var(--mono); color: var(--blue); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 4px; }
.field {
  background: var(--surface); border: 1px solid var(--line-2); border-radius: 6px; padding: 5px 9px;
}
.field::placeholder { color: var(--ink-3); }
textarea.field { width: 100%; resize: vertical; font: 15px/1.5 var(--serif); }
.seg { display: inline-flex; border: 1px solid var(--line-2); border-radius: 7px; padding: 2px; background: var(--surface); }
.seg button { border: 0; background: none; color: var(--ink-2); padding: 3px 11px; border-radius: 5px; }
.seg button:hover { color: var(--ink); }
.seg button[aria-pressed="true"] { background: var(--selected); color: var(--ink); font-weight: 600; }

/* Top bar */
.topbar {
  position: sticky; top: 0; z-index: 20; min-height: var(--topbar);
  background: var(--bg); border-bottom: 1px solid var(--line);
}
.topbar-in { max-width: 1640px; margin: 0 auto; padding: 9px 28px; display: flex; align-items: center; gap: 8px 22px; flex-wrap: wrap; }
.topbar h1 { font: 700 19px/1.3 var(--serif); }
.conn { display: inline-flex; align-items: center; gap: 7px; color: var(--ink-2); }
.conn i { width: 8px; height: 8px; border-radius: 50%; background: var(--good); }
.conn.off { color: var(--bad); }
.conn.off i { background: none; border: 2px solid var(--bad); }
.grow { flex: 1; }
.stat { color: var(--ink-3); white-space: nowrap; }
.stat b { color: var(--ink); font-weight: 500; font-variant-numeric: tabular-nums; }

.page { max-width: 1640px; margin: 0 auto; padding: 0 28px 80px; }
.section { padding-top: 30px; }
.section-head { display: flex; align-items: center; gap: 8px 18px; flex-wrap: wrap; margin-bottom: 14px; min-height: 33px; }

/* Bests */
.bests { display: grid; grid-template-columns: repeat(4, minmax(150px, 1fr)) minmax(270px, 1.5fr); padding-top: 24px; }
.best { padding: 0 20px; border-left: 1px solid var(--line); min-width: 0; }
.best:first-child { padding-left: 0; border-left: 0; }
.best-label { display: flex; align-items: center; gap: 7px; color: var(--ink-2); }
.best-value { font-size: 38px; line-height: 1.2; font-weight: 600; letter-spacing: -.02em; margin-top: 2px; }
.best-value small { font-size: 14px; font-weight: 400; letter-spacing: 0; color: var(--ink-3); margin-left: 5px; }
.best-sub { color: var(--ink-3); font-size: 12.5px; }
.best-sub + .best-sub { margin-top: 2px; }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 50%; flex: none; }
.key.m4 { background: var(--m4); } .key.m1 { background: var(--m1); }
.up { color: var(--good); font-weight: 600; } .down { color: var(--bad); font-weight: 600; } .flat { color: var(--ink-2); }
.bot-now { font: 700 15.5px/1.35 var(--serif); margin: 4px 0 3px; }
.bot-now .link { color: var(--ink); font: inherit; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }

/* Agents */
.agents { display: flex; flex-wrap: wrap; gap: 7px; padding-top: 24px; }
.agent-pill {
  display: inline-flex; align-items: center; gap: 7px; padding: 4px 11px; border-radius: 999px;
  border: 1px solid var(--line-2); background: none; color: var(--ink-2);
}
.agent-pill:hover { color: var(--ink); border-color: var(--ink-3); }
.agent-pill[aria-pressed="true"] { background: var(--selected); border-color: var(--accent); color: var(--ink); }
.agent-pill b { font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; }
.who { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; min-width: 0; }
.sw { width: 9px; height: 9px; border-radius: 2.5px; flex: none; background: color-mix(in oklab, var(--c) var(--agent-mix), var(--ink)); }

/* Bottlenecks */
.bns { display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 20px 32px; }
.bn-title { font: 700 15px/1.35 var(--serif); }
.bn-meta { display: flex; align-items: center; gap: 12px; color: var(--ink-3); font-size: 12.5px; margin-bottom: 3px; }
.bn-meta .p { font-weight: 700; color: var(--ink-2); } .bn-meta .p.P0 { color: var(--bad); } .bn-meta .p.P1 { color: var(--orange); }
.bn .prose { font-size: 14px; line-height: 1.5; color: var(--ink-2); margin-top: 4px; }

/* Charts */
.charts { display: grid; grid-template-columns: 1.25fr 1.25fr 1fr; gap: 16px; }
.chart { background: var(--surface); border: 1px solid var(--line); border-radius: 9px; padding: 13px 15px 9px; min-width: 0; }
.chart-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; min-height: 31px; }
.chart-head h3 { font-size: 13.5px; font-weight: 600; }
.chart-head h3 span { font-weight: 400; color: var(--ink-3); margin-left: 6px; }
.chart .seg button { padding: 1px 9px; font-size: 12.5px; }
.plot { height: 236px; position: relative; outline-offset: 0; cursor: crosshair; }
.plot svg { display: block; width: 100%; height: 100%; overflow: visible; }
.plot text { font: 11px var(--sans); fill: var(--ink-3); font-variant-numeric: tabular-nums; }
.plot text.val { fill: var(--ink); font-weight: 600; }
.plot text.val, .plot text.name { paint-order: stroke; stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }
.plot text.name { fill: var(--ink-2); }
.plot .grid { stroke: var(--line); }
.plot .ref { stroke: var(--ink-3); stroke-width: 1.5; stroke-dasharray: 6 4; }
.plot .cross { stroke: var(--ink-3); }
.plot .ring { stroke: var(--surface); stroke-width: 2; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; color: var(--ink-2); font-size: 12.5px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend svg { flex: none; }
.empty { color: var(--ink-3); padding: 20px 0; }

.tip {
  position: fixed; z-index: 30; width: max-content; max-width: 330px; pointer-events: none;
  background: var(--raised); border: 1px solid var(--line-2); border-radius: 8px;
  padding: 10px 13px; box-shadow: 0 6px 22px rgba(0, 0, 0, .28); font-size: 12.5px;
}
.tip.pinned { pointer-events: auto; }
.tip-head { display: flex; justify-content: space-between; gap: 18px; margin-bottom: 5px; }
.tip-head .stat { font-size: 12px; }
.tip table { border-collapse: collapse; }
.tip td { padding: 1px 12px 1px 0; color: var(--ink-2); white-space: nowrap; }
.tip td.v { color: var(--ink); font-weight: 600; font-size: 14px; }
.tip .t { font: 13.5px/1.35 var(--serif); color: var(--ink-2); margin-top: 6px; }
.tip .acts { display: flex; gap: 8px; margin-top: 9px; }

/* Split */
.split { display: grid; grid-template-columns: minmax(0, 1.22fr) minmax(0, 1fr); gap: 0 44px; align-items: start; }
.side { position: sticky; top: var(--topbar); max-height: calc(100vh - var(--topbar)); overflow-y: auto; padding-bottom: 30px; scrollbar-width: thin; }

/* Filters */
.filters {
  position: sticky; top: var(--topbar); z-index: 10; background: var(--bg);
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 9px 0; border-bottom: 1px solid var(--line);
}
.filters .field { max-width: 150px; } .filters input.field { flex: 1; min-width: 120px; max-width: none; }
.newbar { position: sticky; top: calc(var(--topbar) + 60px); z-index: 11; display: flex; justify-content: center; height: 0; }
.newbar .btn { height: 32px; margin-top: 8px; box-shadow: 0 4px 14px rgba(0, 0, 0, .28); }

/* Entries: a notebook page with a ruled margin */
.entry { display: grid; grid-template-columns: 138px minmax(0, 1fr); }
.entry-margin { padding: 17px 14px 17px 0; font-size: 12.5px; display: flex; flex-direction: column; gap: 3px; align-items: flex-start; }
.entry-margin time { color: var(--ink-3); font-variant-numeric: tabular-nums; }
.entry-margin .who { font-size: 13px; }
.entry-main { border-left: 1px solid var(--margin-rule); padding: 16px 0 19px 20px; min-width: 0; }
.entry + .entry .entry-main { box-shadow: 0 -1px 0 var(--line); }
.entry-ref { display: flex; gap: 12px; align-items: baseline; justify-content: space-between; margin-bottom: 5px; }
.entry-ref .link { font-weight: 500; font-size: 13px; }
.entry-ref .link .n, .thread .n { color: var(--ink-3); font-weight: 400; font-variant-numeric: tabular-nums; margin-right: 4px; }
.entry-title { font: 700 18px/1.32 var(--serif); margin-bottom: 7px; }
.entry-title .link { font: inherit; color: var(--ink); }
.kind { font-weight: 600; color: var(--k, var(--ink-3)); }
.k-hypothesis { --k: var(--accent); } .k-critique { --k: var(--orange); } .k-post_mortem { --k: var(--violet); }
.k-question { --k: var(--blue); } .k-benchmark { --k: var(--teal); } .k-record { --k: var(--good); } .k-note { --k: var(--ink-3); }
.entry.k-critique .entry-main, .entry.k-post_mortem .entry-main, .entry.k-question .entry-main, .entry.k-record .entry-main {
  background: color-mix(in oklab, var(--k) 7%, transparent); padding-right: 18px;
}

.prose { font: 15.5px/1.58 var(--serif); color: var(--ink); overflow-wrap: anywhere; }
.prose > * + * { margin-top: .65em; }
.prose > :first-child { margin-top: 0; }
.prose > p, .prose > ul, .prose > ol, .prose > blockquote { max-width: 74ch; }
.prose h3, .prose h4 { font: 700 1.05em/1.35 var(--serif); margin: 1em 0 0; }
.prose ul, .prose ol { margin-bottom: 0; padding-left: 1.35em; } .prose li + li { margin-top: .3em; }
.prose li > ul, .prose li > ol { margin-top: .3em; }
.prose code { font-size: .83em; background: var(--raised); border-radius: 4px; padding: .1em .32em; }
.prose code .link { font: inherit; color: var(--blue); }
.prose pre { background: var(--raised); border-radius: 7px; padding: 11px 13px; overflow-x: auto; font-size: 12.5px; line-height: 1.5; margin-bottom: 0; }
.prose pre code { background: none; padding: 0; font-size: inherit; overflow-wrap: normal; }
.prose blockquote { margin: .65em 0 0; padding-left: 14px; border-left: 2px solid var(--line-2); color: var(--ink-2); }
.prose hr { border: 0; border-top: 1px solid var(--line); }
.scroll-x { overflow-x: auto; }
.prose table { border-collapse: collapse; font: 12.5px/1.45 var(--sans); font-variant-numeric: tabular-nums; }
.prose th, .prose td { padding: 5px 14px 5px 0; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; overflow-wrap: normal; }
.prose th { color: var(--ink-3); font-weight: 500; }
.clamp { max-height: calc(1.58em * 10); overflow: hidden; }
.bn .clamp { max-height: calc(1.5em * 3); }
.more { margin-top: 6px; color: var(--accent); font-size: 13px; }

/* Benchmark readout */
.readout { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 12px 15px 11px; }
.readout-head { display: flex; align-items: baseline; gap: 6px 14px; flex-wrap: wrap; margin-bottom: 8px; }
.readout-note { color: var(--ink-2); margin-top: 9px; font-size: 13px; }
.verdict { font-weight: 600; font-size: 12.5px; border-radius: 4px; padding: 1px 7px; color: var(--v, var(--ink-2)); background: color-mix(in oklab, var(--v, var(--ink-3)) 15%, transparent); white-space: nowrap; }
.v-merged { --v: var(--good); } .v-passed, .v-verified { --v: var(--teal); } .v-rejected, .v-failed { --v: var(--bad); }
.v-running { --v: var(--accent); } .v-queued { --v: var(--blue); }
table.data { border-collapse: collapse; width: 100%; font-size: 12.5px; font-variant-numeric: tabular-nums; }
table.data th { text-align: right; font-weight: 500; color: var(--ink-3); padding: 0 0 5px 12px; vertical-align: bottom; line-height: 1.3; }
table.data td { text-align: right; padding: 4px 0 4px 12px; white-space: nowrap; vertical-align: top; }
table.data th:first-child, table.data td:first-child, table.data .l { text-align: left; padding-left: 0; }
table.data .l { padding-left: 10px; }
table.data tr.group td { border-top: 1px solid var(--line); padding-top: 7px; }
table.data tr.tail td { padding-bottom: 7px; }
table.data .strong { font-weight: 600; }
.dev { display: inline-flex; align-items: center; gap: 6px; }
.dim { color: var(--ink-3); }

/* Leaderboard */
.lb th button { white-space: nowrap; font: inherit; background: none; border: 0; padding: 0; color: inherit; }
.lb th button:hover { color: var(--ink); }
.lb th[aria-sort] button { color: var(--ink); font-weight: 600; }
.lb td { border-top: 1px solid var(--line); padding-top: 8px !important; padding-bottom: 9px !important; }
.lb .second { display: block; color: var(--ink-3); font-size: 12px; margin-top: 1px; }
.lb .run { white-space: normal; min-width: 0; }
.lb .thread-link { display: -webkit-box; -webkit-line-clamp: 1; -webkit-box-orient: vertical; overflow: hidden; font-size: 12.5px; color: var(--ink-3); }
.lb tr.fail td { opacity: .62; }
.flags { color: var(--accent); font-size: 12px; font-weight: 500; }

/* Queue */
.q { display: grid; grid-template-columns: 74px minmax(0, 1fr) auto; gap: 1px 12px; padding: 8px 0; border-top: 1px solid var(--line); align-items: baseline; }
.q:first-child { border-top: 0; }
.q .sum { grid-column: 2 / 4; font-size: 12.5px; color: var(--ink-3); display: -webkit-box; -webkit-line-clamp: 1; -webkit-box-orient: vertical; overflow: hidden; }
.q .err { color: var(--bad); font: 11.5px var(--mono); }

/* Threads */
.thread { padding: 17px 0 18px; border-bottom: 1px solid var(--line); display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 4px 18px; }
.thread h3 { font: 700 17px/1.32 var(--serif); }
.thread h3 .link { font: inherit; color: var(--ink); }
.thread .side-meta { text-align: right; color: var(--ink-3); font-size: 12.5px; }
.thread .meta { display: flex; flex-wrap: wrap; gap: 3px 16px; color: var(--ink-3); font-size: 12.5px; align-items: center; }
.thread .last { grid-column: 1 / 3; font: 14.5px/1.5 var(--serif); color: var(--ink-2); display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; margin-top: 3px; }
.tags { color: var(--ink-3); font: 12px var(--mono); display: inline-flex; flex-wrap: wrap; gap: 2px 10px; }

/* Dialogs */
dialog { border: 0; padding: 0; color: var(--ink); background: var(--bg); }
dialog::backdrop { background: var(--scrim); }
.dlg-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 18px; padding: 18px 26px 14px; border-bottom: 1px solid var(--line); }
.dlg-head h2 { font-size: 20px; }
.dlg-head .meta { display: flex; flex-wrap: wrap; gap: 4px 16px; align-items: center; margin-top: 6px; color: var(--ink-3); font-size: 12.5px; }
.drawer { margin: 0 0 0 auto; height: 100vh; height: 100dvh; max-height: none; width: min(820px, 96vw); max-width: none; border-left: 1px solid var(--line-2); }
.drawer[open] { display: grid; grid-template-rows: auto minmax(0, 1fr) auto; animation: slide .18s ease-out; }
@keyframes slide { from { transform: translateX(36px); opacity: 0; } }
.drawer-body { overflow-y: auto; padding: 0 26px 20px; overscroll-behavior: contain; }
.drawer-results { padding: 16px 0 14px; border-bottom: 1px solid var(--line); }
.reply { border-top: 1px solid var(--line-2); background: var(--surface); padding: 12px 26px 14px; display: grid; gap: 8px; }
.reply-row { display: flex; gap: 10px; align-items: center; }
.error { color: var(--bad); }
.sheet { width: min(1080px, 94vw); max-width: none; max-height: 90vh; border-radius: 11px; border: 1px solid var(--line-2); }
.sheet.small { width: min(580px, 94vw); }
.sheet[open] { display: grid; grid-template-rows: auto minmax(0, 1fr); }
.sheet-body { overflow: auto; padding: 18px 26px 24px; overscroll-behavior: contain; }
.form { display: grid; gap: 14px; }
.form label { display: grid; gap: 4px; color: var(--ink-2); }
.form .three { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.form .end { display: flex; justify-content: flex-end; gap: 8px; align-items: center; }
.commit-msg { white-space: pre-wrap; font: 14.5px/1.5 var(--serif); color: var(--ink-2); margin-bottom: 14px; }
.file { border: 1px solid var(--line); border-radius: 8px; margin-top: 12px; overflow: hidden; background: var(--surface); }
.file summary { padding: 8px 13px; cursor: pointer; display: flex; gap: 14px; font: 12.5px var(--mono); background: var(--raised); }
.file summary::before { content: "▸"; color: var(--ink-3); } .file[open] summary::before { content: "▾"; }
.file summary .path { flex: 1; overflow-wrap: anywhere; }
.diff { overflow-x: auto; font: 12px/1.55 var(--mono); padding: 6px 0; }
.diff div { white-space: pre; width: max-content; min-width: 100%; padding-right: 14px; }
.diff div::before { content: attr(data-n); display: inline-block; width: 52px; padding-right: 13px; text-align: right; color: var(--ink-3); user-select: none; }
.diff .add { background: color-mix(in oklab, var(--good) 15%, transparent); color: color-mix(in oklab, var(--good) 55%, var(--ink)); }
.diff .del { background: color-mix(in oklab, var(--bad) 14%, transparent); color: color-mix(in oklab, var(--bad) 55%, var(--ink)); }
.diff .hunk { color: var(--teal); background: color-mix(in oklab, var(--teal) 9%, transparent); margin: 4px 0; }

.toast { position: fixed; left: 50%; bottom: 24px; transform: translateX(-50%); z-index: 40; background: var(--raised); border: 1px solid var(--line-2); border-radius: 8px; padding: 9px 15px; display: flex; gap: 16px; box-shadow: 0 6px 22px rgba(0, 0, 0, .28); }
.toast .link { color: var(--accent); font-weight: 600; }

@media (max-width: 1400px) {
  .split { grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); column-gap: 30px; }
  .entry { grid-template-columns: 114px minmax(0, 1fr); } .entry-margin { padding-right: 8px; } .entry-main { padding-left: 16px; }
  .readout { padding-left: 12px; padding-right: 12px; } table.data th, table.data td { padding-left: 9px; }
}
@media (max-width: 1240px) {
  .bests { grid-template-columns: repeat(4, minmax(130px, 1fr)); row-gap: 20px; }
  .best.bot { grid-column: 1 / -1; padding-left: 0; border-left: 0; }
  .charts { grid-template-columns: 1fr 1fr; } .charts .chart:last-child { grid-column: 1 / -1; }
}
@media (max-width: 1080px) {
  .topbar-in .stat:has(#botStat) { display: none; }
  .split { grid-template-columns: minmax(0, 1fr); } .side { position: static; max-height: none; order: -1; }
}
@media (max-width: 720px) {
  .page, .topbar-in { padding-left: 16px; padding-right: 16px; }
  .bests { grid-template-columns: 1fr 1fr; } .best:nth-child(odd) { padding-left: 0; border-left: 0; }
  .charts { grid-template-columns: minmax(0, 1fr); }
  .entry { grid-template-columns: minmax(0, 1fr); } .entry-margin { flex-direction: row; gap: 12px; padding: 14px 0 0; } .entry-main { border-left: 0; padding: 6px 0 16px; }
  .entry + .entry { border-top: 1px solid var(--line); } .entry + .entry .entry-main { box-shadow: none; }
  .topbar, .filters { position: static; } .readout, .lb { overflow-x: auto; }
}
@media (prefers-reduced-motion: reduce) { .drawer[open] { animation: none; } }
</style>
</head>
<body>
<header class="topbar"><div class="topbar-in">
  <h1>qwen-go-brrr swarm</h1>
  <span id="conn" class="conn" role="status"><i></i><span>Connecting</span></span>
  <span class="grow"></span>
  <span class="stat">Elapsed <b id="elapsed">0:00:00</b></span>
  <span class="stat">BenchmarkBot <b id="botStat">idle</b></span>
  <span class="stat">swarm-best <span id="bestSha"></span></span>
  <span class="seg" data-seg="theme" role="group" aria-label="Theme"><button data-v="dark">Dark</button><button data-v="paper">Paper</button></span>
</div></header>

<main class="page">
  <section id="bests" class="bests" aria-label="Current bests"></section>
  <section id="agents" class="agents" aria-label="Filter by model"></section>

  <section class="section">
    <div class="section-head"><h2>Pinned bottlenecks</h2><button class="btn" data-act="bn-new">Pin bottleneck</button></div>
    <div id="bns" class="bns"></div>
  </section>

  <section class="section">
    <div class="section-head">
      <h2>Benchmark history</h2>
      <span class="seg" data-seg="ckpt" role="group" aria-label="Checkpoint"><button data-v="4b">4B</button><button data-v="9b">9B</button></span>
      <span class="grow"></span>
      <div class="legend">
        <span><i class="key m4"></i>M4</span>
        <span><i class="key m1"></i>M1</span>
        <span><svg width="14" height="14" viewBox="-7 -7 14 14"><use href="#star" fill="var(--accent)"/></svg>New best</span>
        <span><svg width="18" height="8"><path d="M0 4h18" stroke="var(--ink-3)" stroke-width="1.5" stroke-dasharray="6 4"/></svg>Baseline</span>
        <span title="swarm-best timed alternately with the candidate on the same warm M4. The gap between the two is the real gain."><svg width="12" height="12"><circle cx="6" cy="6" r="4" fill="none" stroke="var(--m4)" stroke-width="1.8"/></svg>M4 paired control</span>
      </div>
    </div>
    <div class="charts">
      <div class="chart"><div class="chart-head"><h3>Decode speed<span>tok/s, higher is better</span></h3></div><div id="plotTps" class="plot" tabindex="0" role="application" aria-label="Decode speed by run. Use the arrow keys to step through runs, Enter to pin."></div></div>
      <div class="chart"><div class="chart-head"><h3>Time to first token<span>lower is better</span></h3><span class="seg" data-seg="ctx" role="group" aria-label="Prompt length"><button data-v="short">Short</button><button data-v="long">Long</button></span></div><div id="plotTtft" class="plot" tabindex="0" role="application" aria-label="Time to first token by run. Use the arrow keys to step through runs, Enter to pin."></div></div>
      <div class="chart"><div class="chart-head"><h3>M1 and M4 Pareto frontier<span>tok/s</span></h3></div><div id="plotPareto" class="plot" tabindex="0" role="application" aria-label="M1 decode speed against M4 decode speed. Use the arrow keys to step through runs, Enter to pin."></div></div>
    </div>
  </section>

  <div class="split">
    <section class="section" id="dialogue">
      <div class="section-head" style="margin-bottom:4px"><h2>Dialogue</h2></div>
      <div class="filters">
        <span class="seg" data-seg="view" role="group" aria-label="View"><button data-v="feed">Feed</button><button data-v="threads">Threads</button></span>
        <select id="fKind" class="field" aria-label="Entry type"></select>
        <select id="fStatus" class="field" aria-label="Thread status"></select>
        <select id="fTag" class="field" aria-label="Tag"></select>
        <input id="fSearch" class="field" type="search" placeholder="Search" aria-label="Search" />
        <button id="fClear" class="link" data-act="clear">Clear filters</button>
      </div>
      <div id="newbar" class="newbar" hidden><button class="btn primary" data-act="show-new"></button></div>
      <div id="stream"></div>
    </section>

    <div class="side">
      <section class="section">
        <div class="section-head"><h2>Leaderboard</h2><span class="seg" data-seg="ckpt" role="group" aria-label="Checkpoint"><button data-v="4b">4B</button><button data-v="9b">9B</button></span></div>
        <div id="lb"></div>
      </section>
      <section class="section">
        <div class="section-head"><h2>Verifier queue</h2></div>
        <div id="queue"></div>
      </section>
    </div>
  </div>
</main>

<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><path id="star" d="M0.00,-6.80 1.70,-2.35 6.47,-2.10 2.76,0.90 4.00,5.50 0.00,2.90 -4.00,5.50 -2.76,0.90 -6.47,-2.10 -1.70,-2.35Z"/></defs></svg>
<div id="tip" class="tip" hidden></div>
<div id="toast" class="toast" role="status" hidden></div>

<dialog id="threadDlg" class="drawer" aria-labelledby="thTitle">
  <div class="dlg-head"><div><h2 id="thTitle"></h2><div id="thMeta" class="meta"></div></div><button class="btn" data-act="close">Close</button></div>
  <div id="thBody" class="drawer-body"></div>
  <form id="replyForm" class="reply">
    <textarea id="replyBody" class="field" rows="2" required aria-label="Reply as operator" placeholder="Reply as operator"></textarea>
    <div class="reply-row">
      <select id="replyKind" class="field" aria-label="Reply type"><option value="note">Note</option><option value="critique">Critique</option><option value="question">Question</option><option value="hypothesis">Hypothesis</option></select>
      <span id="replyErr" class="error grow" role="alert"></span>
      <button class="btn primary">Post reply</button>
    </div>
  </form>
</dialog>

<dialog id="commitDlg" class="sheet" aria-labelledby="cmTitle">
  <div class="dlg-head"><div><h2 id="cmTitle"></h2><div id="cmMeta" class="meta"></div></div><button class="btn" data-act="close">Close</button></div>
  <div id="cmBody" class="sheet-body"></div>
</dialog>

<dialog id="bnDlg" class="sheet small" aria-labelledby="bnHead">
  <div class="dlg-head"><h2 id="bnHead"></h2><button class="btn" data-act="close">Close</button></div>
  <form id="bnForm" class="sheet-body form">
    <label>Title<input name="title" class="field" required /></label>
    <div class="three">
      <label>Priority<select name="priority" class="field"><option>P0</option><option>P1</option><option>P2</option></select></label>
      <label>Hardware<select name="hardware" class="field"><option value="both">M1 and M4</option><option value="m1">M1</option><option value="m4">M4</option></select></label>
      <label>Checkpoint<select name="checkpoint" class="field"><option value="both">4B and 9B</option><option value="4b">4B</option><option value="9b">9B</option></select></label>
    </div>
    <label>Details<textarea name="body" class="field" rows="6" required></textarea></label>
    <div class="end"><span id="bnErr" class="error grow" role="alert"></span><button class="btn primary">Save bottleneck</button></div>
  </form>
</dialog>

<script>
'use strict';
const $ = id => document.getElementById(id);
const store = {
  get(k, d) { try { return localStorage.getItem('qgb.' + k) || d; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('qgb.' + k, v); } catch (e) {} },
};
const ui = {
  theme: store.get('theme', 'dark'), ckpt: store.get('ckpt', '4b'), view: store.get('view', 'feed'), ctx: store.get('ctx', 'short'),
  authors: new Set(), kind: '', status: '', tag: '', search: '',
  sort: { key: 'score', dir: -1 }, limit: 40, lbAll: false, queueAll: false,
  expanded: new Set(), known: null, thread: null,
};
let S = null, IX = null, lastText = '';

const KINDS = { hypothesis: 'Hypothesis', critique: 'Critique', post_mortem: 'Post-mortem', question: 'Question', benchmark: 'Benchmark', record: 'Record', note: 'Note' };
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : '';

/* ---------- Formatting ---------- */
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const has = v => v !== null && v !== undefined;
const n1 = v => has(v) ? Number(v).toFixed(1) : '–';
const ms = v => !has(v) ? '–' : v < 1000 ? `${Math.round(v)} ms` : `${(v / 1000).toFixed(v < 10000 ? 2 : 1)} s`;
const pct = (v, d = 1) => !has(v) ? '–' : `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(d)}%`;
const delta = (v, d) => `<span class="${v > .05 ? 'up' : v < -.05 ? 'down' : 'flat'}">${pct(v, d)}</span>`;
const two = n => String(n).padStart(2, '0');
const hhmm = iso => { const d = new Date(iso); return isNaN(d) ? '' : `${two(d.getHours())}:${two(d.getMinutes())}`; };
const timeEl = iso => `<time datetime="${esc(iso)}" title="${esc(iso)}">${hhmm(iso)}</time>`;
const dur = s => s < 60 ? `${Math.floor(s)}s` : s < 3600 ? `${Math.floor(s / 60)}m` : `${Math.floor(s / 3600)}h ${two(Math.floor(s % 3600 / 60))}m`;
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : w.endsWith('y') ? '' : 's'}`;
const replies = n => `${n} ${n === 1 ? 'reply' : 'replies'}`;

const profile = a => (S && S.profiles[a]) || { label: a, color: '#94a3b8' };
const colour = a => /^#[0-9a-f]{3,8}$/i.test(profile(a).color) ? profile(a).color : '#94a3b8';
const swatch = a => `<i class="sw" style="--c:${colour(a)}"></i>`;
const who = a => `<span class="who" title="${esc(profile(a).label)}">${swatch(a)}${esc(a)}</span>`;
const titled = t => esc(String(t || '').replace(/`/g, ''));
const sha = (h, n = 8) => h ? `<button class="link sha" data-act="commit" data-sha="${esc(h)}">${esc(h.slice(0, n))}</button>` : '';
const verdict = s => s ? `<span class="verdict v-${esc(s)}">${esc(cap(s))}</span>` : '';

/* paired control and serial agreement live in raw */
function paired(r) {
  const p = r.raw?.m4?.short?.paired_control, g = p?.tps_gain_pct?.median;
  return has(g) ? { gain: g, wins: p.wins, trials: p.trials, ctrl: p.ctrl_tps?.median, ttft: p.ttft_gain_pct?.median, ctrlTtft: p.ctrl_ttft_ms?.median } : null;
}
const pairedHTML = r => { const p = paired(r); return p ? `${delta(p.gain, 2)} <span class="dim">${p.wins}/${p.trials}</span>` : '<span class="dim">–</span>'; };
function serial(r, dev) {
  const f = r.raw?.[dev]?.short_fidelity;
  if (!Array.isArray(f?.cand_spec_vs_serial)) return '';
  const base = f.base_spec_vs_serial || [];
  return `<span title="Tokens matching serial decode before the first difference, per prompt. Reference: ${esc(base.join(' '))}">` +
    f.cand_spec_vs_serial.map((v, i) => `<span class="${has(base[i]) && v > base[i] ? 'up' : has(base[i]) && v < base[i] ? 'down' : ''}">${esc(v)}</span>`).join(' ') + '</span>';
}

/* ---------- Markdown ---------- */
function inline(raw) {
  const keep = [];
  const hold = h => `\u0001${keep.push(h) - 1}\u0002`;
  let t = String(raw).replace(/[\u0001\u0002]/g, '');
  t = t.replace(/(`+)([^\n]*?[^`])\1(?!`)/g, (_, q, c) => {
    c = c.trim();
    return hold(/^[0-9a-f]{7,40}$/.test(c) && /\d/.test(c) ? `<code><button class="link" data-act="commit" data-sha="${c}">${c.slice(0, 10)}</button></code>` : `<code>${esc(c)}</code>`);
  });
  t = t.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, a, u) => hold(`<a href="${esc(u)}" target="_blank" rel="noopener noreferrer">${esc(a)}</a>`));
  t = esc(t);
  t = t.replace(/\*\*(?=\S)([\s\S]+?\S|\S)\*\*/g, '<strong>$1</strong>')
       .replace(/(^|[^\w*])\*(?=[^\s*])([^*\n]*[^\s*])\*(?![\w*])/g, '$1<em>$2</em>')
       .replace(/~~(?=\S)([^~\n]+)~~/g, '<del>$1</del>')
       .replace(/\bthread #(\d+)\b/gi, (m, id) => IX && IX.threads.has(+id) ? `<button class="link" data-act="thread" data-id="${id}" style="font:inherit;color:var(--blue)">${m}</button>` : m);
  // Held spans can nest: a link label or bold run may contain code.
  for (let i = 0; i < 3 && t.includes('\u0001'); i++) t = t.replace(/\u0001(\d+)\u0002/g, (_, i) => keep[i]);
  return t;
}
function cells(line) {
  const out = ['']; let code = false;
  const s = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '\\' && s[i + 1] === '|') { out[out.length - 1] += '|'; i++; }
    else if (s[i] === '|' && !code) out.push('');
    else { if (s[i] === '`') code = !code; out[out.length - 1] += s[i]; }
  }
  return out.map(c => c.trim());
}
const LIST = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
function list(lines) {
  const base = lines[0].match(LIST)[1].length, items = [];
  for (const l of lines) {
    const m = l.match(LIST);
    if (m && m[1].length <= base + 1) items.push([m[3]]); else items[items.length - 1].push(l);
  }
  const first = lines[0].match(LIST)[2], num = /\d/.test(first), tag = num ? 'ol' : 'ul';
  return `<${tag}${num && parseInt(first) !== 1 ? ` start="${parseInt(first)}"` : ''}>${items.map(it => {
    const k = it.findIndex((l, i) => i && LIST.test(l));
    const text = k < 0 ? it : it.slice(0, k);
    return `<li>${inline(text.map(s => s.trim()).join(' '))}${k < 0 ? '' : list(it.slice(k))}</li>`;
  }).join('')}</${tag}>`;
}
function md(src) {
  const L = String(src || '').replace(/\r\n?/g, '\n').split('\n'), out = [];
  let i = 0;
  const isPipe = l => l !== undefined && /^\s*\|.*\|\s*$/.test(l);
  const special = l => /^\s*(```|~~~|>|#{1,6}\s)/.test(l) || LIST.test(l) || isPipe(l) || /^\s*([-*_])(\s*\1){2,}\s*$/.test(l);
  while (i < L.length) {
    const l = L[i];
    if (!l.trim()) { i++; continue; }
    const f = l.match(/^\s*(```+|~~~+)/);
    if (f) {
      const buf = []; i++;
      while (i < L.length && !L[i].trim().startsWith(f[1])) buf.push(L[i++]);
      i++; out.push(`<pre><code>${esc(buf.join('\n'))}</code></pre>`); continue;
    }
    const h = l.match(/^\s*(#{1,6})\s+(.*?)\s*#*$/);
    if (h) { out.push(`<h${h[1].length < 3 ? 3 : 4}>${inline(h[2])}</h${h[1].length < 3 ? 3 : 4}>`); i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) { out.push('<hr>'); i++; continue; }
    if (isPipe(l)) {
      const rows = [], notes = []; let head = null;
      if (L[i + 1] !== undefined && /^[\s|:-]+$/.test(L[i + 1]) && L[i + 1].includes('-')) { head = cells(l); i += 2; }
      // BenchmarkBot puts quoted gate details between table rows. Keep the table whole and list them after it.
      while (isPipe(L[i]) || (/^\s*>/.test(L[i] || '') && isPipe(L[i + 1]))) {
        if (isPipe(L[i])) rows.push(cells(L[i])); else notes.push(L[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      const tr = (c, t) => `<tr>${c.map(x => `<${t}>${inline(x)}</${t}>`).join('')}</tr>`;
      out.push(`<div class="scroll-x"><table>${head ? `<thead>${tr(head, 'th')}</thead>` : ''}<tbody>${rows.map(r => tr(r, 'td')).join('')}</tbody></table></div>`);
      notes.forEach(q => out.push(`<blockquote>${inline(q)}</blockquote>`));
      continue;
    }
    if (/^\s*>/.test(l)) {
      const buf = [];
      while (i < L.length && /^\s*>/.test(L[i])) buf.push(L[i++].replace(/^\s*>\s?/, ''));
      out.push(`<blockquote>${md(buf.join('\n'))}</blockquote>`); continue;
    }
    if (LIST.test(l)) {
      const buf = [];
      while (i < L.length && (LIST.test(L[i]) || (/^\s+\S/.test(L[i]) && buf.length))) buf.push(L[i++]);
      out.push(list(buf)); continue;
    }
    const buf = [];
    while (i < L.length && L[i].trim() && (!buf.length || !special(L[i]))) buf.push(L[i++]);
    out.push(`<p>${buf.map(inline).join('<br>')}</p>`);
  }
  return out.join('');
}
const plain = s => String(s || '').replace(/```[\s\S]*?```/g, ' ').replace(/^\s*[|>#].*$/gm, ' ').replace(/\*\*|`/g, '').replace(/\s+/g, ' ').trim();

/* ---------- Rendering helpers ---------- */
const cache = new Map();
function put(id, html) {
  if (cache.get(id) === html) return false;
  cache.set(id, html); $(id).innerHTML = html; clampAll($(id)); tick(); return true;
}
const clampable = (key, html) => `<div class="prose${ui.expanded.has(key) ? '' : ' clamp'}" data-key="${esc(key)}">${html}</div>`;
function clampAll(root) {
  root.querySelectorAll('.clamp').forEach(el => {
    if (el.scrollHeight <= el.clientHeight + 30) { if (el.clientHeight) el.classList.remove('clamp'); return; }
    if (el.nextElementSibling?.classList.contains('more')) return;
    el.insertAdjacentHTML('afterend', '<button class="link more" data-act="expand">Show all</button>');
  });
}
function tick() {
  const now = Date.now();
  document.querySelectorAll('[data-since]').forEach(el => { el.textContent = dur(Math.max(0, (now - Date.parse(el.dataset.since)) / 1000)); });
  const t0 = Date.parse(S?.meta?.started_at);
  if (!isNaN(t0)) { const s = Math.max(0, Math.floor((now - t0) / 1000)); $('elapsed').textContent = `${Math.floor(s / 3600)}:${two(Math.floor(s % 3600 / 60))}:${two(s % 60)}`; }
}
let toastTimer;
function toast(text, label, fn) {
  const t = $('toast'); t.textContent = text; t.hidden = false;
  if (label) { const b = document.createElement('button'); b.className = 'link'; b.textContent = label; b.onclick = () => { t.hidden = true; fn(); }; t.append(b); }
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 8000);
}
async function send(method, url, body) {
  const r = await fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || `Request failed (${r.status})`);
  return d;
}

/* ---------- Data ---------- */
let busy = false, again = false;
async function refresh() {
  // The page shares the M4 with the benchmarks, so a hidden tab does no work.
  if (document.hidden && S) { again = true; return; }
  if (busy) { again = true; return; }
  busy = true;
  try {
    const r = await fetch('/api/state?slim=1&limit=400');
    if (!r.ok) throw new Error(r.status);
    const text = await r.text();
    if (text !== lastText) { lastText = text; S = JSON.parse(text); index(); render(); if (ui.thread) loadThread(ui.thread); }
  } catch (e) { console.error(e); }
  busy = false;
  if (again) { again = false; refresh(); }
}
function index() {
  const bench = new Map(S.leaderboard.history.map(r => [r.id, r]));
  const threads = new Map(S.threads.map(t => [t.id, t]));
  IX = { bench, threads };
}
const runsOf = ck => S.leaderboard.history.filter(r => r.checkpoint === ck);
const baseOf = ck => S.leaderboard.summary[ck]?.baseline;
const best = (rows, f, low) => rows.reduce((b, r) => has(r[f]) && (!b || (low ? r[f] < b[f] : r[f] > b[f])) ? r : b, null);
const threadState = t => t.candidate?.status || t.status;

function render() {
  renderTop(); renderAgents(); renderBottlenecks(); renderFilters(); renderCharts(); renderBoard(); renderQueue(); renderStream(); tick();
}

function renderTop() {
  put('bestSha', sha(S.meta.swarm_best_sha, 8) || '<b>not set</b>');
  const html = [];
  for (const ck of ['4b', '9b']) {
    const ok = runsOf(ck).filter(r => r.fidelity_pass), base = baseOf(ck);
    for (const d of ['m4', 'm1']) {
      const f = `${d}_short_tps`, b = best(ok, f), b0 = base?.[f];
      let gain = '';
      if (d === 'm4') {
        const p = ok.filter(paired).sort((x, y) => paired(y).gain - paired(x).gain)[0];
        if (p) { const q = paired(p); gain = `<div class="best-sub">Best paired gain ${delta(q.gain, 2)} (${q.wins}/${q.trials}) ${sha(p.commit_hash)}</div>`; }
      }
      html.push(`<div class="best"><div class="best-label"><i class="key ${d}"></i>${ck.toUpperCase()} on ${d.toUpperCase()}</div>
        <div class="best-value">${b ? n1(b[f]) : '–'}<small>tok/s</small></div>
        ${b && b0 ? `<div class="best-sub">${delta(100 * (b[f] / b0 - 1))} from ${n1(b0)} baseline</div>` : ''}
        ${b ? `<div class="best-sub">${esc(b.author)} ${sha(b.commit_hash)}</div>` : ''}${gain}</div>`);
    }
  }
  const run = S.queue.find(q => q.status === 'running'), wait = S.queue.filter(q => q.status === 'queued').sort((a, b) => a.id - b.id);
  const done = S.queue.filter(q => q.finished_at).sort((a, b) => Date.parse(b.finished_at) - Date.parse(a.finished_at))[0];
  $('botStat').textContent = (run ? `running #${run.id}` : 'idle') + (wait.length ? `, ${wait.length} queued` : '');
  html.push(`<div class="best bot"><div class="best-label">BenchmarkBot ${verdict(run ? 'running' : wait.length ? 'queued' : 'idle')}</div>
    <div class="bot-now">${run ? `<button class="link" data-act="thread" data-id="${run.thread_id}">#${run.id} ${titled(run.thread_title)}</button>` : 'No candidate running'}</div>
    ${run ? `<div class="best-sub">${esc(run.author)}, <span data-since="${esc(run.started_at)}"></span> elapsed${typical() ? `, usually ${dur(typical())}` : ''}</div>` : ''}
    <div class="best-sub">${wait.length ? `Next: ${wait.slice(0, 3).map(q => `#${q.id} ${esc(q.author)}`).join(', ')}${wait.length > 3 ? ` and ${wait.length - 3} more` : ''}` : done ? `Last: #${done.id} ${esc(done.author)}, ${esc(done.status)} at ${hhmm(done.finished_at)}` : ''}</div></div>`);
  put('bests', html.join(''));
}
function typical() {
  const d = S.queue.filter(q => q.finished_at && q.started_at && q.status !== 'failed').map(q => (Date.parse(q.finished_at) - Date.parse(q.started_at)) / 1000).sort((a, b) => a - b);
  return d.length > 2 ? d[d.length >> 1] : 0;
}

function renderAgents() {
  const order = Object.keys(S.activity).sort((a, b) => {
    const k = x => { const i = S.agents.indexOf(x); return i >= 0 ? i : 50 + ['mistral', 'BenchmarkBot', 'hillclimb', 'operator'].indexOf(x); };
    return k(a) - k(b);
  });
  put('agents', order.map(a => {
    const c = S.activity[a];
    return `<button class="agent-pill" data-act="agent" data-agent="${esc(a)}" aria-pressed="${ui.authors.has(a)}" title="${esc(profile(a).label)}: ${plural(c.threads, 'thread')}, ${replies(c.replies)}, ${plural(c.candidates, 'candidate')}${c.last ? `, last at ${hhmm(c.last)}` : ''}">${swatch(a)}${esc(a)} <b>${c.threads + c.replies}</b></button>`;
  }).join(''));
}

function renderBottlenecks() {
  const hw = { both: 'M1 and M4', m1: 'M1', m4: 'M4' }, ck = { both: '4B and 9B', '4b': '4B', '9b': '9B' };
  put('bns', S.bottlenecks.map(b => `<article class="bn"><div class="bn-meta"><span class="p ${esc(b.priority)}">${esc(b.priority)}</span><span>${esc(ck[b.checkpoint] || b.checkpoint)}, ${esc(hw[b.hardware] || b.hardware)}</span><span class="grow"></span>
    <button class="link" data-act="bn-edit" data-id="${b.id}">Edit</button><button class="link" data-act="bn-unpin" data-id="${b.id}">Unpin</button></div>
    <div class="bn-title">${inline(b.title)}</div>${clampable('b' + b.id, md(b.body))}</article>`).join('') || '<div class="empty">Nothing pinned.</div>');
}

/* ---------- Charts ---------- */
const plots = {};
function niceTicks(lo, hi, n) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map(m => m * p).find(s => s >= raw);
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(6));
  return out;
}
const span = vals => { let lo = Math.min(...vals), hi = Math.max(...vals); const p = (hi - lo) * .1 || hi * .1 || 1; return [Math.max(0, lo - p), hi + p]; };
const dimmed = r => ui.authors.size && !ui.authors.has(r.author);

function lineChart(id, rows, fields, o) {
  const el = $(id), W = el.clientWidth, H = el.clientHeight, L = 40, R = 54, T = 18, B = 24;
  const data = rows.filter(r => has(r[fields.m4]) || has(r[fields.m1]));
  if (!W) return;
  if (!data.length) { el.innerHTML = '<div class="empty">No runs yet.</div>'; plots[id] = null; return; }
  const base = baseOf(ui.ckpt), vals = [];
  data.forEach(r => { for (const d of ['m4', 'm1']) if (has(r[fields[d]])) vals.push(r[fields[d]]); const c = o.ctrl(r); if (has(c)) vals.push(c); });
  for (const d of ['m4', 'm1']) if (has(base?.[fields[d]])) vals.push(base[fields[d]]);
  const [lo, hi] = span(vals);
  const X = i => data.length === 1 ? (L + W - R) / 2 : L + 6 + i / (data.length - 1) * (W - L - R - 12), Y = v => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  let s = '';
  for (const t of niceTicks(lo, hi, 4)) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${L - 7}" y="${Y(t) + 4}" text-anchor="end">${o.tick(t)}</text>`;
  // Imported hillclimb runs carry no candidate id. Mark where live runs begin.
  const live = data.findIndex(r => has(r.candidate_id));
  if (live > 0) { const x = (X(live) + X(live - 1)) / 2; s += `<line class="grid" x1="${x}" x2="${x}" y1="${T - 6}" y2="${H - B}"/><text x="${x + 5}" y="${T - 4}">swarm starts</text>`; }
  let lastX = -99;
  data.forEach((r, i) => { const x = X(i); if (x - lastX > 74 && x < W - 26 && (i === 0 || hhmm(r.created_at) !== hhmm(data[i - 1].created_at))) { lastX = x; s += `<text x="${x}" y="${H - 6}" text-anchor="${i ? 'middle' : 'start'}">${hhmm(r.created_at)}</text>`; } });
  let marks = '', labels = '';
  const tops = [], refs = [];
  for (const d of ['m4', 'm1']) {
    const f = fields[d], b = base?.[f];
    if (has(b)) s += `<line class="ref" x1="${L}" x2="${W - R}" y1="${Y(b)}" y2="${Y(b)}"/>`, refs.push([Y(b), `${d.toUpperCase()} ${o.short(b)}`]);
    const ok = data.map((r, i) => ({ r, i })).filter(p => p.r.fidelity_pass && has(p.r[f]));
    if (ok.length > 1) s += `<polyline fill="none" stroke="var(--${d})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${ok.map(p => `${X(p.i).toFixed(1)},${Y(p.r[f]).toFixed(1)}`).join(' ')}"/>`;
    let top = null, topAt = null;
    data.forEach((r, i) => {
      if (!has(r[f])) return;
      const x = X(i), y = Y(r[f]), op = dimmed(r) ? ' opacity=".25"' : '';
      if (!r.fidelity_pass) { marks += `<path d="M${x - 4} ${y - 4}l8 8m0-8l-8 8" stroke="var(--${d})" stroke-width="2"${op}/>`; return; }
      const better = top === null || (o.low ? r[f] < top : r[f] > top), c = d === 'm4' ? o.ctrl(r) : null;
      if (has(c)) marks += `<line x1="${x}" x2="${x}" y1="${y}" y2="${Y(c)}" stroke="var(--m4)" stroke-width="1.5"${op}/><circle cx="${x}" cy="${Y(c)}" r="4" fill="var(--surface)" stroke="var(--m4)" stroke-width="1.8"${op}/>`;
      if (better && top !== null) { marks += `<use href="#star" x="${x}" y="${y}" fill="var(--accent)" class="ring" paint-order="stroke"${op}/>`; topAt = { x, y, v: r[f] }; }
      else marks += `<circle class="ring" cx="${x}" cy="${y}" r="5" fill="var(--${d})"${op}/>`;
      if (better) top = r[f];
    });
    if (topAt) tops.push(topAt);
  }
  // The upper series is labelled above its best point and the lower series below, so the two never meet.
  tops.sort((p, q) => p.y - q.y).forEach((p, i) => { labels += `<text class="val" x="${Math.max(L + 18, p.x)}" y="${i || tops.length === 1 && o.low ? p.y + 20 : p.y - 11}" text-anchor="middle">${o.fmt(p.v)}</text>`; });
  refs.sort((p, q) => p[0] - q[0]);
  if (refs.length > 1 && refs[1][0] - refs[0][0] < 13) { const m = (refs[0][0] + refs[1][0]) / 2; refs[0][0] = m - 6.5; refs[1][0] = m + 6.5; }
  for (const [y, t] of refs) labels += `<text x="${W - R + 6}" y="${y + 4}">${t}</text>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}<line class="cross" y1="${T}" y2="${H - B}" visibility="hidden"/>${marks}${labels}</svg>`;
  plots[id] = { el, pts: data.map((r, i) => ({ r, x: X(i), y: Y(r[fields.m4] ?? r[fields.m1]) })), pick: (p, x) => near(p, q => Math.abs(q.x - x)), rows: r => o.tip(r) };
}
const near = (pts, f) => pts.reduce((b, p) => f(p) < f(b) ? p : b, pts[0]);

function paretoChart(rows) {
  const el = $('plotPareto'), W = el.clientWidth, H = el.clientHeight, L = 40, R = 14, T = 24, B = 38;
  const data = rows.filter(r => has(r.m1_short_tps) && has(r.m4_short_tps));
  if (!W) return;
  if (!data.length) { el.innerHTML = '<div class="empty">Needs a run on both devices.</div>'; plots.plotPareto = null; return; }
  const [x0, x1] = span(data.map(r => r.m1_short_tps)), [y0, y1] = span(data.map(r => r.m4_short_tps)), base = baseOf(ui.ckpt);
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  let s = '';
  for (const t of niceTicks(y0, y1, 4)) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(t)}" y2="${Y(t)}"/><text x="${L - 7}" y="${Y(t) + 4}" text-anchor="end">${t}</text>`;
  for (const t of niceTicks(x0, x1, 4)) s += `<line class="grid" x1="${X(t)}" x2="${X(t)}" y1="${T}" y2="${H - B}"/><text x="${X(t)}" y="${H - B + 15}" text-anchor="middle">${t}</text>`;
  s += `<text x="${W - R}" y="${H - 5}" text-anchor="end" class="name">M1 decode</text><text x="4" y="11" class="name">M4 decode</text>`;
  if (has(base?.m1_short_tps) && has(base?.m4_short_tps)) s += `<line class="ref" x1="${X(base.m1_short_tps)}" x2="${X(base.m1_short_tps)}" y1="${T}" y2="${H - B}"/><line class="ref" x1="${L}" x2="${W - R}" y1="${Y(base.m4_short_tps)}" y2="${Y(base.m4_short_tps)}"/>`;
  const front = data.filter(r => r.pareto_frontier).sort((a, b) => a.m1_short_tps - b.m1_short_tps);
  if (front.length > 1) {
    let p = `M${X(front[0].m1_short_tps)} ${Y(front[0].m4_short_tps)}`;
    for (let i = 1; i < front.length; i++) p += `V${Y(front[i].m4_short_tps)}H${X(front[i].m1_short_tps)}`;
    s += `<path d="${p}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round"/>`;
  }
  [...data].sort((a, b) => a.pareto_frontier - b.pareto_frontier).forEach(r => {
    const x = X(r.m1_short_tps), y = Y(r.m4_short_tps), op = dimmed(r) ? ' opacity=".25"' : '';
    s += r.fidelity_pass ? `<circle class="ring" cx="${x}" cy="${y}" r="${r.pareto_frontier ? 6 : 5}" fill="var(--${r.pareto_frontier ? 'accent' : 'ink-3'})"${op}/>` : `<path d="M${x - 4} ${y - 4}l8 8m0-8l-8 8" stroke="var(--ink-3)" stroke-width="2"${op}/>`;
  });
  const placed = [];
  [...front].reverse().sort((a, b) => b.m4_short_tps - a.m4_short_tps).forEach(r => {
    const x = X(r.m1_short_tps) - 11, y = Y(r.m4_short_tps) + 4;
    if (x < L + 78 || placed.some(p => Math.abs(p - y) < 14)) return;
    placed.push(y); s += `<text class="name" x="${x}" y="${y}" text-anchor="end">${esc(r.author)}</text>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${s}<circle class="cross" r="10" fill="none" stroke-width="1.5" visibility="hidden"/></svg>`;
  const tip = r => tipRow('m4', n1(r.m4_short_tps), delta(r.m4_delta_tps_pct)) + tipRow('m1', n1(r.m1_short_tps), delta(r.m1_delta_tps_pct));
  plots.plotPareto = { el, pts: data.map(r => ({ r, x: X(r.m1_short_tps), y: Y(r.m4_short_tps) })).sort((a, b) => a.x - b.x), pick: (p, x, y) => near(p, q => Math.hypot(q.x - x, q.y - y)), rows: tip };
}
const tipRow = (d, v, extra) => `<tr><td><span class="dev"><i class="key ${d}"></i>${d.toUpperCase()}</span></td><td class="v num">${v}</td><td>${extra || ''}</td></tr>`;

function renderCharts() {
  const rows = runsOf(ui.ckpt), c = ui.ctx, low = `_${c}_ttft_ms`;
  lineChart('plotTps', rows, { m4: 'm4_short_tps', m1: 'm1_short_tps' }, {
    fmt: n1, short: n1, tick: t => t, ctrl: r => paired(r)?.ctrl,
    tip: r => tipRow('m4', n1(r.m4_short_tps), `${delta(r.m4_delta_tps_pct)} from baseline`) + tipRow('m1', n1(r.m1_short_tps), `${delta(r.m1_delta_tps_pct)} from baseline`),
  });
  const sec = t => c === 'long' ? `${t / 1000} s` : t;
  const vs = (r, d) => { const b = baseOf(ui.ckpt)?.[d + low], v = r[d + low]; return has(b) && has(v) ? `${pct(100 * (v / b - 1))} from baseline` : ''; };
  lineChart('plotTtft', rows, { m4: 'm4' + low, m1: 'm1' + low }, {
    low: true, fmt: ms, short: v => c === 'long' ? `${(v / 1000).toFixed(1)} s` : Math.round(v), tick: sec, ctrl: r => c === 'short' ? paired(r)?.ctrlTtft : null,
    tip: r => tipRow('m4', ms(r['m4' + low]), vs(r, 'm4')) + tipRow('m1', ms(r['m1' + low]), vs(r, 'm1')),
  });
  paretoChart(rows);
  hideTip();
}

let tipAt = null;
function showTip(id, p, pin) {
  const pl = plots[id], t = $('tip'), r = p.r, q = paired(r);
  if (tipAt && tipAt.id !== id) cross(tipAt.id, null);
  tipAt = { id, p, pin }; cross(id, p);
  t.className = 'tip' + (pin ? ' pinned' : '');
  t.innerHTML = `<div class="tip-head">${who(r.author)}<span class="stat">${hhmm(r.created_at)} <span class="mono">${esc(r.commit_hash.slice(0, 8))}</span></span></div>
    <table>${pl.rows(r)}${q ? `<tr><td>Paired</td><td class="v num">${pct(q.gain, 2)}</td><td>vs swarm-best, ${q.wins}/${q.trials} wins</td></tr>` : ''}</table>
    ${r.fidelity_pass ? '' : '<div class="error">Fidelity check failed</div>'}${r.is_baseline ? '<div class="flat">Baseline</div>' : r.thread_title ? `<div class="t">${titled(r.thread_title)}</div>` : ''}
    ${pin ? `<div class="acts">${r.thread_id ? `<button class="btn" data-act="thread" data-id="${r.thread_id}">Open thread</button>` : ''}<button class="btn" data-act="commit" data-sha="${esc(r.commit_hash)}">Show diff</button></div>` : ''}`;
  t.hidden = false;
  const box = pl.el.getBoundingClientRect(), w = t.offsetWidth, h = t.offsetHeight;
  let x = box.left + p.x + 16; if (x + w > innerWidth - 10) x = box.left + p.x - w - 16;
  t.style.left = Math.max(10, x) + 'px';
  t.style.top = Math.max(10, Math.min(innerHeight - h - 10, box.top + p.y - h / 2)) + 'px';
}
function cross(id, p) {
  const c = plots[id]?.el.querySelector('.cross'); if (!c) return;
  c.setAttribute('visibility', p ? 'visible' : 'hidden');
  if (p && c.tagName === 'line') { c.setAttribute('x1', p.x); c.setAttribute('x2', p.x); } else if (p) { c.setAttribute('cx', p.x); c.setAttribute('cy', p.y); }
}
function hideTip() { if (tipAt) cross(tipAt.id, null); tipAt = null; $('tip').hidden = true; }
for (const id of ['plotTps', 'plotTtft', 'plotPareto']) {
  const el = $(id), at = e => { const b = el.getBoundingClientRect(); return plots[id].pick(plots[id].pts, e.clientX - b.left, e.clientY - b.top); };
  el.addEventListener('pointermove', e => { if (plots[id] && !tipAt?.pin) showTip(id, at(e)); });
  el.addEventListener('pointerleave', () => { if (!tipAt?.pin) hideTip(); });
  el.addEventListener('click', e => { if (plots[id]) { e.stopPropagation(); showTip(id, at(e), true); } });
  el.addEventListener('blur', () => { if (!tipAt?.pin) hideTip(); });
  el.addEventListener('keydown', e => {
    const pl = plots[id]; if (!pl) return;
    let i = tipAt?.id === id ? pl.pts.indexOf(tipAt.p) : pl.pts.length;
    if (e.key === 'ArrowLeft') i = Math.max(0, i - 1); else if (e.key === 'ArrowRight') i = Math.min(pl.pts.length - 1, i + 1);
    else if (e.key === 'Enter' && tipAt?.id === id) { showTip(id, tipAt.p, true); $('tip').querySelector('button')?.focus(); return; }
    else return;
    e.preventDefault(); showTip(id, pl.pts[i]);
  });
}
new ResizeObserver(() => { if (S) renderCharts(); }).observe(document.querySelector('.charts'));
addEventListener('scroll', hideTip, { passive: true });

/* ---------- Leaderboard and queue ---------- */
const SORTS = { score: r => r.combined_score, m4: r => r.m4_short_tps, paired: r => paired(r)?.gain, m1: r => r.m1_short_tps, time: r => Date.parse(r.created_at) };
function renderBoard() {
  let rows = runsOf(ui.ckpt).filter(r => !ui.authors.size || r.is_baseline || ui.authors.has(r.author));
  const f = SORTS[ui.sort.key], d = ui.sort.dir;
  rows.sort((a, b) => (b.fidelity_pass - a.fidelity_pass) || (has(f(b)) - has(f(a))) || d * ((f(a) ?? 0) - (f(b) ?? 0)) || a.id - b.id);
  const total = rows.length; if (!ui.lbAll) rows = rows.slice(0, 10);
  const th = (k, l, t) => `<th${ui.sort.key === k ? ` aria-sort="${d < 0 ? 'descending' : 'ascending'}"` : ''}${t ? ` title="${t}"` : ''}><button data-act="sort" data-key="${k}">${l}${ui.sort.key === k ? (d < 0 ? ' ↓' : ' ↑') : ''}</button></th>`;
  put('lb', !rows.length ? '<div class="empty">No runs yet.</div>' : `<table class="data lb"><thead><tr><th>${th('time', 'Run', 'Sort by time').replace(/^<th[^>]*>|<\/th>$/g, '')}</th>${th('m4', 'M4 tok/s', 'Absolute speed drifts as the M4 heats up. Compare candidates by their paired gain.')}${th('paired', 'M4 paired', 'Median gain over swarm-best, timed alternately on the same warm M4, and trials won')}${th('m1', 'M1 tok/s')}${th('score', 'Score', 'Weighted geometric mean of M1 and M4 decode speed and time to first token, relative to baseline')}</tr></thead><tbody>${rows.map(r => {
    const flags = [r.is_baseline ? 'Baseline' : '', r.is_record ? 'Record' : '', r.pareto_frontier ? 'Pareto' : ''].filter(Boolean).join(', ');
    return `<tr class="${r.fidelity_pass ? '' : 'fail'}"><td class="run">${who(r.author)} ${sha(r.commit_hash)} ${r.fidelity_pass ? `<span class="flags">${flags}</span>` : verdict('failed')}
      ${r.thread_id ? `<button class="link thread-link" data-act="thread" data-id="${r.thread_id}">#${r.thread_id} ${titled(r.thread_title)}</button>` : ''}</td>
      <td><span class="strong">${n1(r.m4_short_tps)}</span><span class="second">${pct(r.m4_delta_tps_pct)}</span></td>
      <td>${pairedHTML(r)}<span class="second">${serial(r, 'm4')}</span></td>
      <td><span class="strong">${n1(r.m1_short_tps)}</span><span class="second">${delta(r.m1_delta_tps_pct)}</span></td>
      <td class="strong">${has(r.combined_score) ? r.combined_score.toFixed(3) : '–'}</td></tr>`;
  }).join('')}</tbody></table>${total > 10 ? `<button class="link more" data-act="lb-all">${ui.lbAll ? 'Show top 10' : `Show all ${total}`}</button>` : ''}`);
}

function renderQueue() {
  let q = S.queue.filter(c => !ui.authors.size || ui.authors.has(c.author));
  const total = q.length; if (!ui.queueAll) q = q.filter((c, i) => !c.finished_at || i < 6);
  put('queue', (q.map(c => `<div class="q"><span>${verdict(c.status)}</span><span>${who(c.author)} <button class="link" data-act="thread" data-id="${c.thread_id}">#${c.id} on thread #${c.thread_id}</button> ${sha(c.commit_hash)}</span>
    <span class="dim num">${c.status === 'running' ? `<span data-since="${esc(c.started_at)}"></span>` : timeEl(c.finished_at || c.queued_at)}</span>
    <span class="sum${c.error_message ? ' err' : ''}" title="${esc(c.error_message || c.summary)}">${esc(c.error_message || c.summary)}</span></div>`).join('') || '<div class="empty">No candidates submitted.</div>')
    + (total > 6 ? `<button class="link more" data-act="queue-all">${ui.queueAll ? 'Show fewer' : `Show all ${total}`}</button>` : ''));
}

/* ---------- Dialogue ---------- */
function resultTable(rows) {
  const row = (r, d, first) => `<tr class="${first ? 'group' : 'tail'}"><td class="strong">${first ? esc(r.checkpoint.toUpperCase()) : ''}</td>
    <td class="l"><span class="dev"><i class="key ${d}"></i>${d.toUpperCase()}</span></td><td class="strong">${n1(r[d + '_short_tps'])}</td>
    <td>${d === 'm4' ? `<span class="flat">${pct(r.m4_delta_tps_pct)}</span>` : delta(r.m1_delta_tps_pct)}</td><td>${d === 'm4' ? pairedHTML(r) : ''}</td>
    <td>${ms(r[d + '_short_ttft_ms'])}</td><td>${ms(r[d + '_long_ttft_ms'])}</td><td>${serial(r, d) || '–'}</td><td>${!first ? '' : r.fidelity_pass ? `<span class="strong">${has(r.combined_score) ? r.combined_score.toFixed(3) : '–'}</span>` : '<span class="down">Failed</span>'}</td></tr>`;
  return `<div class="scroll-x"><table class="data"><thead><tr><th></th><th></th><th>tok/s</th><th title="Absolute speed drifts as the M4 heats up. Compare candidates by their paired gain.">vs baseline</th><th title="Median gain over swarm-best, timed alternately on the same warm M4, and trials won">M4 paired</th><th>TTFT short</th><th>TTFT long</th><th>Serial match</th><th>Score</th></tr></thead><tbody>${rows.map(r => row(r, 'm4', true) + row(r, 'm1', false)).join('')}</tbody></table></div>`;
}
function botBody(it) {
  const rows = (it.metadata?.benchmark_ids || []).map(i => IX.bench.get(i)).filter(Boolean).sort((a, b) => a.checkpoint < b.checkpoint ? -1 : 1);
  if (!rows.length) return null;
  const why = (it.body.match(/\*\*Promotion decision:\*\*\s*(.+)/) || [])[1], warn = rows[0].compiler_warnings_count, cand = it.metadata.candidate_id;
  return `<div class="readout"><div class="readout-head">${verdict(it.metadata.status)}<span class="strong">Candidate #${esc(cand)} by ${esc(rows[0].author)}</span>${sha(it.commit_hash)}</div>${resultTable(rows)}
    ${why ? `<div class="readout-note">Promotion: ${inline(why)}</div>` : ''}${warn ? `<div class="readout-note error">${plural(warn, 'compiler warning')}</div>` : ''}</div>`;
}
function entry(it, inThread) {
  const bot = it.author === 'BenchmarkBot' && botBody(it), opener = it.item_type === 'thread';
  const link = `<button class="link" data-act="thread" data-id="${it.thread_id}">${opener ? '' : `<span class="n">#${it.thread_id}</span>`}${titled(it.thread_title)}</button>`;
  const commit = !bot && it.commit_hash ? sha(it.commit_hash) : '';
  return `<article class="entry k-${esc(it.kind)}"><div class="entry-margin">${timeEl(it.created_at)}${who(it.author)}<span class="kind">${esc(KINDS[it.kind] || it.kind)}</span></div>
    <div class="entry-main">${inThread ? (commit ? `<div class="entry-ref">${commit}</div>` : '') : opener ? `<h3 class="entry-title">${link}</h3>` : `<div class="entry-ref">${link}${commit}</div>`}
    ${bot || (inThread ? `<div class="prose">${md(it.body)}</div>` : clampable(it.id, md(it.body)))}</div></article>`;
}
const matches = (q, ...xs) => !q || xs.some(x => String(x || '').toLowerCase().includes(q));

function renderFilters() {
  const opt = (sel, all, xs) => { const h = `<option value="">${all}</option>` + xs.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join(''); if (cache.get(sel.id) !== h) { const v = sel.value; cache.set(sel.id, h); sel.innerHTML = h; sel.value = v; } };
  opt($('fKind'), 'All types', Object.entries(KINDS));
  opt($('fStatus'), 'All statuses', [...new Set(S.threads.map(threadState))].sort().map(s => [s, cap(s)]));
  opt($('fTag'), 'All tags', [...new Set(S.threads.flatMap(t => t.tags))].sort().map(t => [t, t]));
  $('fKind').hidden = ui.view !== 'feed'; $('fStatus').hidden = ui.view === 'feed';
  $('fClear').hidden = !(ui.authors.size || ui.tag || ui.search || (ui.view === 'feed' ? ui.kind : ui.status));
}
function renderStream(resetNew) {
  const q = ui.search.toLowerCase(), more = n => n > ui.limit ? '<div style="padding:18px 0;text-align:center"><button class="btn" data-act="older">Show older</button></div>' : '';
  $('newbar').hidden = true;
  if (ui.view === 'threads') {
    const ts = S.threads.filter(t => (!ui.authors.size || [...ui.authors].some(a => t.author === a || t.participants[a])) && (!ui.tag || t.tags.includes(ui.tag)) && (!ui.status || threadState(t) === ui.status) && matches(q, t.title, t.hypothesis, t.author, '#' + t.id));
    put('stream', ts.slice(0, ui.limit).map(thread).join('') + more(ts.length) || '<div class="empty">No matching threads.</div>'); return;
  }
  const reading = $('stream').getBoundingClientRect().top < -80;
  if (!ui.known || !reading || resetNew) ui.known = new Set(S.feed.map(i => i.id));
  const items = S.feed.filter(i => (!ui.authors.size || ui.authors.has(i.author)) && (!ui.kind || i.kind === ui.kind) && (!ui.tag || i.tags.includes(ui.tag)) && matches(q, i.body, i.thread_title, i.author, '#' + i.thread_id));
  const seen = items.filter(i => ui.known.has(i.id)), fresh = items.length - seen.length;
  if (fresh) { $('newbar').hidden = false; $('newbar').firstChild.textContent = `Show ${fresh} new ${fresh === 1 ? 'entry' : 'entries'}`; }
  put('stream', seen.slice(0, ui.limit).map(i => entry(i)).join('') + more(seen.length) || '<div class="empty">No matching entries.</div>');
}
function thread(t) {
  const rows = S.leaderboard.history.filter(r => r.thread_id === t.id && r.checkpoint === ui.ckpt && has(r.candidate_id)), r = rows[rows.length - 1], p = r && paired(r), last = t.last_reply;
  const people = Object.keys(t.participants).filter(a => a !== t.author);
  return `<article class="thread"><h3><button class="link" data-act="thread" data-id="${t.id}"><span class="n">#${t.id}</span>${titled(t.title)}</button></h3><div class="side-meta">${verdict(threadState(t))}</div>
    <div class="meta">${who(t.author)}<span>${replies(t.reply_count)}</span>${people.length ? `<span style="display:inline-flex;gap:4px;align-items:center" title="${esc(people.join(', '))}">${people.map(swatch).join('')}</span>` : ''}
    ${r ? `<span>${ui.ckpt.toUpperCase()}: M4 ${n1(r.m4_short_tps)}${p ? ` (${delta(p.gain, 2)} paired ${p.wins}/${p.trials})` : ''}, M1 ${n1(r.m1_short_tps)}</span>` : ''}</div>
    <div class="side-meta num">${hhmm(t.updated_at)}</div>
    <div class="last">${last ? `<b>${esc(last.author)}</b> ${esc(plain(last.body) || KINDS[last.kind] || '')}` : esc(plain(t.hypothesis))}</div></article>`;
}

/* ---------- Thread drawer ---------- */
async function loadThread(id, opening) {
  let t;
  try { const r = await fetch(`/api/thread/${id}`); t = await r.json(); if (!r.ok) throw new Error(t.error); }
  catch (e) { if (opening) toast(`Could not load thread #${id}: ${e.message}`); return; }
  if (!opening && ui.thread !== id) return;
  if (opening) { if (ui.thread !== id) { $('replyForm').reset(); $('replyErr').textContent = ''; } ui.thread = id; }
  const known = IX.threads.get(id), cand = known?.candidate;
  $('thTitle').textContent = `#${t.id} ${t.title.replace(/`/g, '')}`;
  put('thMeta', `${verdict(cand?.status || t.status)}${who(t.author)}<span>${replies(t.reply_count)}</span><span class="tags">${t.tags.map(x => `<span>${esc(x)}</span>`).join('')}</span>${t.best_commit ? sha(t.best_commit) : ''}`);
  const latest = {}; [...t.benchmarks].reverse().forEach(b => { latest[b.checkpoint] = b; });
  const rows = Object.values(latest).filter(b => has(b.candidate_id)).sort((a, b) => a.checkpoint < b.checkpoint ? -1 : 1);
  put('thBody', (rows.length ? `<div class="drawer-results">${resultTable(rows)}</div>` : '')
    + entry({ item_type: 'reply', author: t.author, kind: 'hypothesis', body: t.hypothesis, created_at: t.created_at }, true)
    + t.replies.map(r => entry({ ...r, item_type: 'reply' }, true)).join(''));
  if (opening && !$('threadDlg').open) { $('threadDlg').showModal(); $('thBody').scrollTop = 0; historyHash(`#thread-${id}`); }
  else if (opening) $('thBody').scrollTop = 0;
}
const historyHash = h => window.history.replaceState(null, '', h || location.pathname);
$('threadDlg').addEventListener('close', () => { ui.thread = null; historyHash(''); });
$('replyForm').addEventListener('submit', async e => {
  e.preventDefault();
  const b = e.target.querySelector('.primary'), id = ui.thread; b.disabled = true; $('replyErr').textContent = '';
  try {
    await send('POST', `/api/threads/${id}/reply`, { author: 'operator', kind: $('replyKind').value, body: $('replyBody').value });
    $('replyBody').value = ''; await loadThread(id); $('thBody').scrollTop = $('thBody').scrollHeight; refresh();
  } catch (err) { $('replyErr').textContent = `Not posted: ${err.message}`; }
  b.disabled = false;
});

/* ---------- Commit diff ---------- */
let commitReq = 0;
async function openCommit(h) {
  const req = ++commitReq;
  $('cmTitle').textContent = `Commit ${h.slice(0, 10)}`; $('cmMeta').innerHTML = ''; $('cmBody').innerHTML = '<div class="empty">Loading diff</div>';
  if (!$('commitDlg').open) $('commitDlg').showModal();
  let d; try { d = await (await fetch(`/api/commit/${encodeURIComponent(h)}`)).json(); } catch (e) { d = { error: e.message }; }
  if (req !== commitReq) return;
  if (d.error) { $('cmBody').innerHTML = `<div class="error">${esc(d.error)}</div>`; return; }
  $('cmTitle').textContent = d.subject || `Commit ${h.slice(0, 10)}`;
  const files = parseDiff(d.diff), add = files.reduce((n, f) => n + f.add, 0), del = files.reduce((n, f) => n + f.del, 0);
  $('cmMeta').innerHTML = `<span class="mono">${esc((d.full_sha || h).slice(0, 12))}</span>${d.author ? `<span>${esc(d.author)}</span>` : ''}${d.date ? `<span>${esc(d.date)}</span>` : ''}<span>${plural(files.length, 'file')}</span><span class="up">+${add}</span><span class="down">−${del}</span>`;
  $('cmBody').innerHTML = (d.body ? `<div class="commit-msg">${esc(d.body)}</div>` : '') + (d.truncated ? '<div class="error">Diff truncated. The rest is in git show.</div>' : '')
    + (files.map(f => `<details class="file"${f.lines.length < 900 ? ' open' : ''}><summary><span class="path">${esc(f.path)}</span><span class="up">+${f.add}</span><span class="down">−${f.del}</span></summary><div class="diff">${f.lines.map(l => `<div class="${l[0]}" data-n="${l[1]}">${esc(l[2]) || ' '}</div>`).join('')}</div></details>`).join('') || '<div class="empty">No file changes.</div>');
  $('cmBody').scrollTop = 0;
}
function parseDiff(text) {
  const files = []; let f = null, a = 0, b = 0, hunk = false;
  for (const l of String(text || '').split('\n')) {
    let m;
    if (l.startsWith('diff --git ')) { m = l.match(/ b\/(.+)$/); f = { path: m ? m[1] : l.slice(11), add: 0, del: 0, lines: [] }; files.push(f); hunk = false; continue; }
    if (!f) continue;
    if ((m = l.match(/^@@+ -(\d+)(?:,\d+)? \+(\d+)/))) { a = +m[1]; b = +m[2]; hunk = true; f.lines.push(['hunk', '', l]); continue; }
    if (!hunk) { if (/^(new file|deleted file|rename |Binary )/.test(l)) f.lines.push(['', '', l]); continue; }
    if (l[0] === '+') { f.add++; f.lines.push(['add', b++, l]); } else if (l[0] === '-') { f.del++; f.lines.push(['del', a++, l]); }
    else if (l[0] === ' ') { f.lines.push(['', b++, l]); a++; } else if (l) f.lines.push(['', '', l]);
  }
  return files;
}

/* ---------- Bottleneck editor ---------- */
let bnId = null;
function editBn(b) {
  bnId = b ? b.id : null; $('bnErr').textContent = ''; $('bnHead').textContent = b ? 'Edit bottleneck' : 'Pin bottleneck';
  const f = $('bnForm'); f.reset(); if (b) for (const k of ['title', 'priority', 'hardware', 'checkpoint', 'body']) f.elements[k].value = b[k];
  $('bnDlg').showModal(); f.elements.title.focus();
}
$('bnForm').addEventListener('submit', async e => {
  e.preventDefault();
  try { await send(bnId ? 'PATCH' : 'POST', bnId ? `/api/bottlenecks/${bnId}` : '/api/bottlenecks', Object.fromEntries(new FormData(e.target))); $('bnDlg').close(); refresh(); }
  catch (err) { $('bnErr').textContent = `Not saved: ${err.message}`; }
});
async function pinState(id, pinned) {
  try { await send('PATCH', `/api/bottlenecks/${id}`, { pinned }); await refresh(); if (!pinned) toast('Bottleneck unpinned.', 'Undo', () => pinState(id, 1)); }
  catch (e) { toast(`Could not update the bottleneck: ${e.message}`); }
}

/* ---------- Events ---------- */
const refilter = () => { ui.limit = 40; renderFilters(); renderStream(true); };
const acts = {
  thread: d => { hideTip(); loadThread(+d.id, true); },
  commit: d => { hideTip(); openCommit(d.sha); },
  agent: d => { ui.authors.has(d.agent) ? ui.authors.delete(d.agent) : ui.authors.add(d.agent); ui.limit = 40; ui.known = null; render(); },
  clear: () => { ui.authors.clear(); ui.kind = ui.status = ui.tag = ui.search = ''; for (const id of ['fKind', 'fStatus', 'fTag', 'fSearch']) $(id).value = ''; ui.known = null; render(); },
  sort: d => { ui.sort = ui.sort.key === d.key ? { key: d.key, dir: -ui.sort.dir } : { key: d.key, dir: -1 }; renderBoard(); },
  'lb-all': () => { ui.lbAll = !ui.lbAll; renderBoard(); }, 'queue-all': () => { ui.queueAll = !ui.queueAll; renderQueue(); },
  older: () => { ui.limit += 40; renderStream(); },
  'show-new': () => { renderStream(true); $('dialogue').scrollIntoView(); },
  'bn-new': () => editBn(null), 'bn-edit': d => editBn(S.bottlenecks.find(b => b.id === +d.id)), 'bn-unpin': d => pinState(+d.id, 0),
  expand: (d, el) => { const p = el.previousElementSibling, k = p.dataset.key, open = p.classList.toggle('clamp'); open ? ui.expanded.delete(k) : ui.expanded.add(k); el.textContent = open ? 'Show all' : 'Show less'; if (open) p.scrollIntoView({ block: 'nearest' }); },
  close: (d, el) => el.closest('dialog').close(),
};
document.addEventListener('click', e => {
  if (e.target.tagName === 'DIALOG') { e.target.close(); return; }
  const seg = e.target.closest('[data-seg] button');
  if (seg) { const k = seg.parentElement.dataset.seg; ui[k] = seg.dataset.v; store.set(k, ui[k]); applySeg(k); return; }
  const a = e.target.closest('[data-act]');
  if (a) acts[a.dataset.act]?.(a.dataset, a);
  else if (!e.target.closest('#tip')) hideTip();
});
function applySeg(k) {
  document.querySelectorAll(`[data-seg="${k}"] button`).forEach(b => b.setAttribute('aria-pressed', b.dataset.v === ui[k]));
  if (k === 'theme') document.documentElement.dataset.theme = ui.theme;
  if (!S) return;
  if (k === 'ctx') renderCharts();
  if (k === 'ckpt') { renderCharts(); renderBoard(); if (ui.view === 'threads') renderStream(); }
  if (k === 'view') refilter();
}
document.addEventListener('keydown', e => { if (e.key === 'Escape' && tipAt) hideTip(); });
for (const [id, k] of [['fKind', 'kind'], ['fStatus', 'status'], ['fTag', 'tag'], ['fSearch', 'search']]) $(id).addEventListener('input', e => { ui[k] = e.target.value.trim(); refilter(); });

/* ---------- Live updates ---------- */
function conn(ok) { const c = $('conn'); c.classList.toggle('off', !ok); c.lastElementChild.textContent = ok ? 'Live' : 'Reconnecting'; }
let soon;
function connect() {
  const es = new EventSource('/events');
  es.onopen = () => { conn(true); refresh(); };
  es.onmessage = () => { clearTimeout(soon); soon = setTimeout(refresh, 300); };
  es.onerror = () => { conn(false); es.close(); setTimeout(connect, 3000); };
}
['theme', 'ckpt', 'view', 'ctx'].forEach(applySeg);
refresh().then(() => { const m = location.hash.match(/^#thread-(\d+)$/); if (m) loadThread(+m[1], true); });
connect();
setInterval(tick, 1000);
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
setInterval(refresh, 60000);
</script>
</body>
</html>
"""


def _filled(body: Any, *keys: str) -> bool:
    return isinstance(body, dict) and all(isinstance(body.get(k), str) and body[k].strip() for k in keys)


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Browsers drop SSE and keep-alive sockets on reload and tab close. That is not an error.
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def make_handler(board: SwarmBoard) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal logs clean during 5-hour run
            pass

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_str: str) -> None:
            body = html_str.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                self._send_html(DASHBOARD_HTML)
                return

            if path == "/health":
                self._send_json({"ok": True, "db": str(board.db_path)})
                return

            if path == "/api/state":
                ckpt = qs.get("checkpoint", ["all"])[0]
                author = qs.get("author", [""])[0] or None
                kind = qs.get("kind", [""])[0] or None
                tag = qs.get("tag", [""])[0] or None
                slim = qs.get("slim", [""])[0] == "1"
                try:
                    limit = max(1, min(1000, int(qs.get("limit", ["80"])[0])))
                except ValueError:
                    limit = 80
                leaderboard = board.get_leaderboard(checkpoint=ckpt, limit=40)
                payload = {
                    "meta": board.get_meta(),
                    "profiles": AGENT_PROFILES,
                    "bottlenecks": board.list_bottlenecks(pinned_only=True),
                    "leaderboard": _slim_leaderboard(leaderboard) if slim else leaderboard,
                    "queue": board.list_queue(limit=200 if slim else 20),
                    "feed": board.get_live_feed(limit=limit, author=author, tag=tag, kind=kind),
                    **_board_overview(board),
                }
                self._send_json(payload)
                return

            if path.startswith("/api/thread/"):
                try:
                    tid = int(path.split("/")[-1])
                except ValueError:
                    self._send_json({"error": "invalid thread id"}, 400)
                    return
                t = board.get_thread(tid)
                if not t:
                    self._send_json({"error": "not found"}, 404)
                    return
                self._send_json(t)
                return

            if path.startswith("/api/commit/"):
                sha = path.split("/")[-1]
                self._send_json(_safe_git_show(sha))
                return

            if path == "/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                last_id = board.latest_event_id()
                last_ping = time.time()
                try:
                    self.wfile.write(f": connected last_id={last_id}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        evts = board.get_events_since(last_id, limit=25)
                        if evts:
                            for e in evts:
                                last_id = e["id"]
                                data = json.dumps({"id": e["id"], "type": e["event_type"]})
                                self.wfile.write(f"id: {e['id']}\ndata: {data}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        elif time.time() - last_ping >= 15.0:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            last_ping = time.time()
                        time.sleep(0.8)
                except OSError:
                    return  # the browser closed the stream

            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"error": f"bad json: {exc}"}, 400)
                return

            if path == "/api/bottlenecks":
                if not _filled(body, "title", "body"):
                    self._send_json({"error": "title and body are required"}, 400)
                    return
                row = board.pin_bottleneck(
                    title=body["title"],
                    body=body["body"],
                    hardware=body.get("hardware", "both"),
                    checkpoint=body.get("checkpoint", "both"),
                    priority=body.get("priority", "P0"),
                    updated_by=body.get("updated_by", "operator"),
                )
                self._send_json(row, 201)
                return

            m = re.match(r"^/api/threads/(\d+)/reply$", path)
            if m:
                tid = int(m.group(1))
                if not _filled(body, "body"):
                    self._send_json({"error": "body is required"}, 400)
                    return
                try:
                    row = board.post_reply(
                        author=body.get("author", "operator"),
                        thread_id=tid,
                        kind=body.get("kind", "note"),
                        body=body["body"],
                        commit_hash=body.get("commit_hash"),
                    )
                except ValueError as exc:  # unknown thread or reply kind
                    self._send_json({"error": str(exc)}, 400)
                    return
                self._send_json(row, 201)
                return

            self._send_json({"error": "not found"}, 404)

        def do_PATCH(self) -> None:
            parsed = urlparse(self.path)
            m = re.match(r"^/api/bottlenecks/(\d+)$", parsed.path)
            if not m:
                self._send_json({"error": "not found"}, 404)
                return
            bid = int(m.group(1))
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"error": f"bad json: {exc}"}, 400)
                return
            row = board.update_bottleneck(
                bid,
                title=body.get("title"),
                body=body.get("body"),
                hardware=body.get("hardware"),
                checkpoint=body.get("checkpoint"),
                priority=body.get("priority"),
                pinned=body.get("pinned"),
                updated_by=body.get("updated_by", "operator"),
            )
            if not row:
                self._send_json({"error": "not found"}, 404)
                return
            self._send_json(row)

    return DashboardHandler


def main() -> int:
    p = argparse.ArgumentParser(description="qwen-go-brrr Live Swarm Spectator Dashboard")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    board = SwarmBoard(args.db)
    server = DashboardServer((args.host, args.port), make_handler(board))
    print(f"Swarm Spectator Dashboard running at http://{args.host}:{args.port} (db={board.db_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
