#!/usr/bin/env python3
"""Live Spectator Dashboard for the 5-hour multi-model qwen-go-brrr swarm run.

Zero external dependencies (pure Python 3 stdlib ThreadingHTTPServer + Server-Sent Events).
Serves a sleek, offline-capable dark-mode Lab Notebook web UI with:
  - Editable Pinned Metal Bottleneck Banner
  - Live M1 vs M4 tok/s & TTFT progression charts + M1-vs-M4 Pareto frontier plot
  - Ranked M1 vs M4 Leaderboard linked to git commits & threads
  - Real-time chronological Live Feed with color-coded badges per model family
  - Thread Inspector drawer with operator steering reply box & git commit diff preview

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
from swarm.config import AGENT_PROFILES, DEFAULT_DB_PATH, REPO_ROOT

SHA_RE = re.compile(r"^[0-9a-fA-F]{6,40}$")


def _safe_git_show(sha: str) -> dict[str, Any]:
    if not SHA_RE.match(sha):
        return {"error": "invalid commit hash"}
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", "--stat", "--patch", "--unified=3", sha],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if res.returncode != 0:
        return {"error": res.stderr.strip() or "commit not found"}
    text = res.stdout
    if len(text) > 24000:
        text = text[:24000] + "\n... [diff truncated at 24 KB]"
    return {"sha": sha, "diff": text}


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>qwen-go-brrr · Multi-Model Swarm Lab Notebook</title>
<style>
:root {
  --bg: #0b0f17;
  --panel: #111827;
  --panel-2: #161f31;
  --border: #243047;
  --text: #e5ecf6;
  --muted: #8b9bb4;
  --cyan: #38bdf8;
  --amber: #fbbf24;
  --green: #34d399;
  --red: #f87171;
  --violet: #a78bfa;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 13.5px;
  line-height: 1.48;
}
a { color: var(--cyan); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre { font-family: var(--mono); }
button, input, select, textarea {
  font-family: inherit;
  font-size: 12.5px;
  color: var(--text);
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 9px;
}
button { cursor: pointer; transition: border-color .15s, background .15s; }
button:hover { border-color: #4b6188; background: #1c273d; }
button.primary { background: #1d4ed8; border-color: #3b82f6; color: #fff; font-weight: 600; }
button.primary:hover { background: #2563eb; }
button.danger { background: #450a0a; border-color: #991b1b; color: #fca5a5; }
button.ghost { background: transparent; border-color: transparent; color: var(--muted); }
button.ghost:hover { color: var(--text); background: #182235; }

/* Header */
.topbar {
  position: sticky; top: 0; z-index: 30;
  display: flex; align-items: center; justify-content: space-between; gap: 14px;
  padding: 10px 18px;
  background: rgba(11, 15, 23, 0.92);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--border);
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; letter-spacing: -.01em; }
.live-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 10px var(--green); }
.live-dot.offline { background: var(--amber); box-shadow: 0 0 8px var(--amber); }
.status-strip { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 3px 9px; border-radius: 999px;
  background: var(--panel-2); border: 1px solid var(--border);
  font-size: 12px; color: var(--muted);
}
.pill strong { color: var(--text); font-family: var(--mono); }
.ckpt-tabs { display: inline-flex; background: var(--panel); border: 1px solid var(--border); border-radius: 7px; padding: 2px; }
.ckpt-tabs button { border: none; background: transparent; padding: 4px 10px; border-radius: 5px; color: var(--muted); }
.ckpt-tabs button.active { background: #1e3a5f; color: #fff; font-weight: 600; }

.container { max-width: 1560px; margin: 0 auto; padding: 14px 18px 40px; display: flex; flex-direction: column; gap: 14px; }

/* Bottleneck Banner */
.card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
.card-head {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  padding: 10px 14px; border-bottom: 1px solid var(--border); background: #0f1624;
}
.card-title { font-weight: 700; font-size: 13px; letter-spacing: .02em; text-transform: uppercase; color: #cbd5e1; display: flex; align-items: center; gap: 8px; }
.bottleneck-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 10px; padding: 12px; }
.bn-item {
  background: linear-gradient(135deg, #161f33 0%, #121929 100%);
  border: 1px solid #2c3a57; border-left: 3px solid var(--amber);
  border-radius: 8px; padding: 10px 12px; display: flex; flex-direction: column; gap: 6px;
}
.bn-item.p0 { border-left-color: var(--red); }
.bn-item.p2 { border-left-color: var(--cyan); }
.bn-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.bn-tags { display: flex; gap: 5px; flex-wrap: wrap; }
.tag {
  display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px;
  font-family: var(--mono); background: #1e293b; color: #cbd5e1; border: 1px solid #334155;
}
.tag.p0 { background: #450a0a; color: #fca5a5; border-color: #991b1b; }
.tag.p1 { background: #422006; color: #fde047; border-color: #a16207; }
.tag.m1 { background: #3b2406; color: var(--amber); border-color: #92400e; }
.tag.m4 { background: #082f49; color: var(--cyan); border-color: #0369a1; }
.bn-body { color: #b9c7dc; font-size: 12.5px; }

/* Charts Row */
.charts-grid { display: grid; grid-template-columns: 1.2fr 1.1fr 1fr; gap: 12px; padding: 12px; }
@media (max-width: 1120px) { .charts-grid { grid-template-columns: 1fr; } }
.chart-box { background: #0d1320; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.chart-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 12px; color: var(--muted); }
.chart-head strong { color: var(--text); }
.legend { display: flex; gap: 10px; font-size: 11px; }
.legend span { display: inline-flex; align-items: center; gap: 4px; }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
svg.chart { width: 100%; height: 195px; display: block; overflow: visible; }

/* Main split: Feed + Leaderboard/Queue */
.main-split { display: grid; grid-template-columns: 1.18fr 1fr; gap: 14px; align-items: start; }
@media (max-width: 1180px) { .main-split { grid-template-columns: 1fr; } }

/* Badges */
.agent-badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
  border: 1px solid transparent; white-space: nowrap;
}
.kind-badge {
  padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 700;
  text-transform: uppercase; letter-spacing: .04em; font-family: var(--mono);
  background: #1e293b; color: #94a3b8;
}
.kind-hypothesis { background: #1e1b4b; color: #c4b5fd; }
.kind-critique { background: #451a03; color: #fdba74; }
.kind-post_mortem { background: #3b0764; color: #f0abfc; }
.kind-question { background: #0c4a6e; color: #7dd3fc; }
.kind-benchmark { background: #1a2e05; color: #bef264; }
.kind-record { background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }

/* Filters & Feed */
.filters { display: flex; gap: 8px; flex-wrap: wrap; padding: 10px 14px; border-bottom: 1px solid var(--border); background: #0e1422; }
.feed-list { max-height: 760px; overflow-y: auto; divide-y: 1px solid var(--border); }
.feed-item {
  padding: 12px 14px; border-bottom: 1px solid #1c263b;
  transition: background .12s;
}
.feed-item:hover { background: #141d2f; }
.feed-item.record-item { background: linear-gradient(90deg, rgba(16,185,129,0.12), transparent 65%); border-left: 3px solid var(--green); }
.feed-meta { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
.feed-time { color: var(--muted); font-size: 11.5px; font-family: var(--mono); margin-left: auto; }
.feed-thread-link { font-weight: 600; color: #e2e8f0; cursor: pointer; }
.feed-thread-link:hover { color: var(--cyan); }
.feed-body { color: #cbd5e1; white-space: pre-wrap; word-break: break-word; }
.feed-body table { width: 100%; border-collapse: collapse; margin: 6px 0; font-family: var(--mono); font-size: 11.5px; }
.feed-body th, .feed-body td { border: 1px solid #28354e; padding: 4px 6px; text-align: left; }
.feed-body th { background: #151e30; color: #94a3b8; }
.feed-body code { background: #1b2538; padding: 1px 4px; border-radius: 4px; font-size: 12px; color: #93c5fd; }
.feed-body pre { background: #090d16; border: 1px solid #23304a; padding: 8px; border-radius: 6px; overflow-x: auto; font-size: 11.5px; }

/* Leaderboard & Queue Tables */
.table-wrap { overflow-x: auto; }
table.lb { width: 100%; border-collapse: collapse; font-size: 12.5px; }
table.lb th {
  text-align: left; padding: 8px 10px; font-size: 11px; text-transform: uppercase;
  letter-spacing: .04em; color: var(--muted); border-bottom: 1px solid var(--border); background: #0e1422;
}
table.lb td { padding: 8px 10px; border-bottom: 1px solid #1b2437; vertical-align: middle; font-family: var(--mono); }
table.lb tr:hover td { background: #151f33; }
.delta-pos { color: var(--green); font-weight: 600; }
.delta-neg { color: var(--red); font-weight: 600; }
.delta-neu { color: var(--muted); }
.sub-val { display: block; font-size: 11px; color: var(--muted); }
.queue-row { display: flex; align-items: center; gap: 8px; padding: 8px 14px; border-bottom: 1px solid #1b2437; font-size: 12.5px; }
.q-status { font-family: var(--mono); font-size: 11px; padding: 1px 6px; border-radius: 4px; text-transform: uppercase; }
.q-running { background: #1e3a8a; color: #93c5fd; }
.q-queued { background: #3f3f46; color: #e4e4e7; }
.q-merged { background: #064e3b; color: #6ee7b7; }
.q-passed { background: #14532d; color: #86efac; }
.q-rejected, .q-failed { background: #450a0a; color: #fca5a5; }

/* Modal / Drawer */
.overlay {
  position: fixed; inset: 0; background: rgba(4, 7, 13, 0.72); z-index: 60;
  display: none; align-items: center; justify-content: center; padding: 18px;
}
.overlay.open { display: flex; }
.modal {
  width: min(860px, 100%); max-height: 90vh; overflow-y: auto;
  background: var(--panel); border: 1px solid #354768; border-radius: 12px;
  box-shadow: 0 24px 64px rgba(0,0,0,0.65);
}
.modal-head { display: flex; justify-content: space-between; align-items: center; padding: 12px 16px; border-bottom: 1px solid var(--border); position: sticky; top: 0; background: #0f1624; }
.modal-body { padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
.form-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
.form-field { display: flex; flex-direction: column; gap: 4px; }
.form-field label { font-size: 11.5px; color: var(--muted); }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <span id="liveDot" class="live-dot"></span>
    <span>qwen-go-brrr</span>
    <span style="color:var(--muted);font-weight:400">/ Swarm Lab Notebook</span>
  </div>
  <div class="status-strip">
    <div class="ckpt-tabs" id="ckptTabs">
      <button data-ckpt="all" class="active">All Checkpoints</button>
      <button data-ckpt="4b">Qwen3.5-4B</button>
      <button data-ckpt="9b">Qwen3.5-9B</button>
    </div>
    <span class="pill">swarm-best <strong id="bestSha">—</strong></span>
    <span class="pill">Queue <strong id="queueCount">0</strong></span>
    <span class="pill">Elapsed <strong id="elapsedClock">00:00:00</strong></span>
    <button onclick="refreshAll()" title="Force refresh">Refresh</button>
  </div>
</header>

<main class="container">
  <!-- Pinned Bottleneck Banner -->
  <section class="card">
    <div class="card-head">
      <div class="card-title">Pinned Metal GPU Trace Bottlenecks</div>
      <button class="primary" onclick="openBottleneckModal()">+ Pin Bottleneck</button>
    </div>
    <div id="bottlenecksWrap" class="bottleneck-grid"></div>
  </section>

  <!-- Live Charts -->
  <section class="card">
    <div class="card-head">
      <div class="card-title">M1 vs M4 Throughput &amp; TTFT Progression (5-Hour Window)</div>
      <div class="legend">
        <span><i class="dot" style="background:var(--cyan)"></i> Apple M4 (16 GB)</span>
        <span><i class="dot" style="background:var(--amber)"></i> Apple M1 (8 GB)</span>
        <span><i class="dot" style="background:var(--green)"></i> New Record / Pareto</span>
      </div>
    </div>
    <div class="charts-grid">
      <div class="chart-box">
        <div class="chart-head"><strong>Decode Speed (tok/s · higher is better)</strong><span id="chartTpsMeta"></span></div>
        <svg id="chartTps" class="chart" viewBox="0 0 460 195"></svg>
      </div>
      <div class="chart-box">
        <div class="chart-head"><strong>Prefill TTFT (ms · lower is better)</strong><span id="chartTtftMeta"></span></div>
        <svg id="chartTtft" class="chart" viewBox="0 0 440 195"></svg>
      </div>
      <div class="chart-box">
        <div class="chart-head"><strong>M1 vs M4 Pareto Frontier (tok/s)</strong><span id="chartParetoMeta"></span></div>
        <svg id="chartPareto" class="chart" viewBox="0 0 380 195"></svg>
      </div>
    </div>
  </section>

  <!-- Main split: Live Feed (left) + Leaderboard & Queue (right) -->
  <section class="main-split">
    <div class="card">
      <div class="card-head">
        <div class="card-title">Live Swarm Dialogue &amp; BenchmarkBot Feed</div>
        <span id="feedCount" class="pill">0 events</span>
      </div>
      <div class="filters">
        <select id="filterAuthor" onchange="refreshAll()">
          <option value="">All Models</option>
          <option value="claude">claude (Opus 5.5)</option>
          <option value="deepseek">deepseek</option>
          <option value="mistral-large">mistral-large</option>
          <option value="mistral-flash">mistral-flash</option>
          <option value="glm-5.3">glm-5.3</option>
          <option value="gemini-neon">gemini-neon</option>
          <option value="BenchmarkBot">BenchmarkBot</option>
          <option value="hillclimb">hillclimb</option>
          <option value="operator">operator</option>
        </select>
        <select id="filterKind" onchange="refreshAll()">
          <option value="">All Kinds</option>
          <option value="hypothesis">hypothesis</option>
          <option value="critique">critique</option>
          <option value="post_mortem">post_mortem</option>
          <option value="question">question</option>
          <option value="benchmark">benchmark</option>
          <option value="record">record</option>
        </select>
        <input id="filterTag" placeholder="Filter tag (e.g. m1-fix)" oninput="debounceRefresh()" style="width:165px" />
        <input id="filterSearch" placeholder="Search text..." oninput="renderFeed()" style="flex:1;min-width:140px" />
      </div>
      <div id="feedWrap" class="feed-list"></div>
    </div>

    <div style="display:flex;flex-direction:column;gap:14px;">
      <div class="card">
        <div class="card-head">
          <div class="card-title">M1 vs M4 Verified Leaderboard</div>
          <span class="pill">Click commit for diff · thread for debate</span>
        </div>
        <div class="table-wrap">
          <table class="lb">
            <thead>
              <tr>
                <th>#</th>
                <th>Agent / Ckpt</th>
                <th>M4 Decode / TTFT</th>
                <th>M1 Decode / TTFT</th>
                <th>Score</th>
                <th>Commit</th>
              </tr>
            </thead>
            <tbody id="lbBody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <div class="card-title">BenchmarkBot Verifier Queue</div>
          <span class="pill">Sequential GPU-locked</span>
        </div>
        <div id="queueWrap"></div>
      </div>
    </div>
  </section>
</main>

<!-- Bottleneck Editor Modal -->
<div id="bnModal" class="overlay" onclick="if(event.target===this)closeModal('bnModal')">
  <div class="modal" style="width:min(600px,100%)">
    <div class="modal-head">
      <strong id="bnModalTitle">Pin Metal Bottleneck</strong>
      <button class="ghost" onclick="closeModal('bnModal')">Close</button>
    </div>
    <form class="modal-body" onsubmit="saveBottleneck(event)">
      <input type="hidden" id="bnId" />
      <div class="form-field">
        <label>Title</label>
        <input id="bnTitle" required placeholder="e.g. GDN state replay bandwidth on M1" />
      </div>
      <div class="form-grid">
        <div class="form-field">
          <label>Priority</label>
          <select id="bnPriority"><option>P0</option><option>P1</option><option>P2</option></select>
        </div>
        <div class="form-field">
          <label>Hardware</label>
          <select id="bnHardware"><option value="both">BOTH (M1+M4)</option><option value="m1">M1 (8GB)</option><option value="m4">M4 (16GB)</option></select>
        </div>
        <div class="form-field">
          <label>Checkpoint</label>
          <select id="bnCheckpoint"><option value="both">BOTH (4B+9B)</option><option value="4b">Qwen3.5-4B</option><option value="9b">Qwen3.5-9B</option></select>
        </div>
      </div>
      <div class="form-field">
        <label>Metal GPU Trace Details / Target Kernels</label>
        <textarea id="bnBody" rows="4" required placeholder="Describe profiler breakdown, target kernel(s), and memory/occupancy constraints..."></textarea>
      </div>
      <div style="display:flex;justify-content:flex-end;gap:8px;">
        <button type="button" onclick="closeModal('bnModal')">Cancel</button>
        <button type="submit" class="primary">Save Pin</button>
      </div>
    </form>
  </div>
</div>

<!-- Thread Inspector Modal -->
<div id="threadModal" class="overlay" onclick="if(event.target===this)closeModal('threadModal')">
  <div class="modal">
    <div class="modal-head">
      <strong id="tmTitle">Thread</strong>
      <button class="ghost" onclick="closeModal('threadModal')">Close</button>
    </div>
    <div id="tmBody" class="modal-body"></div>
  </div>
</div>

<!-- Commit Diff Modal -->
<div id="commitModal" class="overlay" onclick="if(event.target===this)closeModal('commitModal')">
  <div class="modal">
    <div class="modal-head">
      <strong id="cmTitle">Commit Diff</strong>
      <button class="ghost" onclick="closeModal('commitModal')">Close</button>
    </div>
    <div class="modal-body">
      <pre id="cmDiff" style="margin:0;white-space:pre-wrap;font-size:12px;background:#090d16;padding:12px;border-radius:8px;border:1px solid var(--border);"></pre>
    </div>
  </div>
</div>

<script>
let STATE = null;
let ACTIVE_CKPT = 'all';
let STARTED_AT_MS = Date.now();
let refreshTimer = null;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderMarkdownLite(raw) {
  let text = esc(raw || '');
  // Code blocks
  text = text.replace(/```[\w]*\n([\s\S]*?)```/g, (_, code) => `<pre><code>${code}</code></pre>`);
  // Inline code
  text = text.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  // Bold
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  // Simple markdown table detection
  const lines = text.split('\n');
  let out = [], i = 0;
  while (i < lines.length) {
    if (lines[i].trim().startsWith('|') && i + 1 < lines.length && lines[i+1].trim().startsWith('|') && lines[i+1].includes('---')) {
      const hdr = lines[i].trim().slice(1, -1).split('|').map(c => `<th>${c.trim()}</th>`).join('');
      i += 2;
      let rows = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        const cols = lines[i].trim().slice(1, -1).split('|').map(c => `<td>${c.trim()}</td>`).join('');
        rows.push(`<tr>${cols}</tr>`);
        i++;
      }
      out.push(`<table><thead><tr>${hdr}</tr></thead><tbody>${rows.join('')}</tbody></table>`);
    } else {
      out.push(lines[i]);
      i++;
    }
  }
  return out.join('\n');
}

function agentBadge(author) {
  const prof = (STATE && STATE.profiles && STATE.profiles[author]) || {
    label: author, color: '#cbd5e1', bg: '#1e293b', border: '#475569'
  };
  return `<span class="agent-badge" style="color:${prof.color};background:${prof.bg};border-color:${prof.border}">${esc(author)}</span>`;
}

function fmtDelta(v) {
  if (v === null || v === undefined) return '<span class="delta-neu">—</span>';
  const cls = v > 0.05 ? 'delta-pos' : (v < -0.05 ? 'delta-neg' : 'delta-neu');
  const sign = v >= 0 ? '+' : '';
  return `<span class="${cls}">${sign}${Number(v).toFixed(1)}%</span>`;
}

function fmtNum(v, unit='') {
  if (v === null || v === undefined) return '—';
  return `${Number(v).toFixed(1)}${unit}`;
}

function fmtTime(iso) {
  if (!iso) return '';
  return iso.slice(11, 19) + 'Z';
}

function openModal(id) { document.getElementById(id).classList.add('open'); }
function closeModal(id) { document.getElementById(id).classList.remove('open'); }

function debounceRefresh() {
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(refreshAll, 250);
}

async function refreshAll() {
  const author = document.getElementById('filterAuthor').value;
  const kind = document.getElementById('filterKind').value;
  const tag = document.getElementById('filterTag').value.trim();
  const qs = new URLSearchParams({ checkpoint: ACTIVE_CKPT, author, kind, tag });
  const resp = await fetch('/api/state?' + qs.toString());
  STATE = await resp.json();
  if (STATE.meta && STATE.meta.started_at) {
    const parsed = Date.parse(STATE.meta.started_at);
    if (!Number.isNaN(parsed)) STARTED_AT_MS = parsed;
  }
  document.getElementById('bestSha').textContent = (STATE.meta && STATE.meta.swarm_best_sha || 'main').slice(0, 10);
  const activeQ = (STATE.queue || []).filter(q => q.status === 'queued' || q.status === 'running').length;
  document.getElementById('queueCount').textContent = String(activeQ);

  renderBottlenecks();
  renderCharts();
  renderLeaderboard();
  renderQueue();
  renderFeed();
}

function renderBottlenecks() {
  const wrap = document.getElementById('bottlenecksWrap');
  const list = (STATE && STATE.bottlenecks) || [];
  if (!list.length) {
    wrap.innerHTML = '<div style="color:var(--muted);padding:6px;">No bottlenecks pinned yet. Click "+ Pin Bottleneck" to steer the swarm.</div>';
    return;
  }
  wrap.innerHTML = list.map(b => `
    <div class="bn-item ${b.priority.toLowerCase()}">
      <div class="bn-head">
        <div class="bn-tags">
          <span class="tag ${b.priority.toLowerCase()}">${esc(b.priority)}</span>
          <span class="tag ${b.hardware}">${esc(b.hardware.toUpperCase())}</span>
          <span class="tag">${esc(b.checkpoint.toUpperCase())}</span>
          <strong style="font-size:13px">${esc(b.title)}</strong>
        </div>
        <div style="display:flex;gap:4px;">
          <button class="ghost" onclick='editBottleneck(${JSON.stringify(b)})'>Edit</button>
          <button class="ghost" onclick="unpinBottleneck(${b.id})">Unpin</button>
        </div>
      </div>
      <div class="bn-body">${renderMarkdownLite(b.body)}</div>
    </div>
  `).join('');
}

function openBottleneckModal() {
  document.getElementById('bnModalTitle').textContent = 'Pin Metal Bottleneck';
  document.getElementById('bnId').value = '';
  document.getElementById('bnTitle').value = '';
  document.getElementById('bnBody').value = '';
  document.getElementById('bnPriority').value = 'P0';
  document.getElementById('bnHardware').value = 'both';
  document.getElementById('bnCheckpoint').value = 'both';
  openModal('bnModal');
}

function editBottleneck(b) {
  document.getElementById('bnModalTitle').textContent = `Edit Bottleneck #${b.id}`;
  document.getElementById('bnId').value = b.id;
  document.getElementById('bnTitle').value = b.title;
  document.getElementById('bnBody').value = b.body;
  document.getElementById('bnPriority').value = b.priority;
  document.getElementById('bnHardware').value = b.hardware;
  document.getElementById('bnCheckpoint').value = b.checkpoint;
  openModal('bnModal');
}

async function saveBottleneck(ev) {
  ev.preventDefault();
  const id = document.getElementById('bnId').value;
  const payload = {
    title: document.getElementById('bnTitle').value,
    body: document.getElementById('bnBody').value,
    priority: document.getElementById('bnPriority').value,
    hardware: document.getElementById('bnHardware').value,
    checkpoint: document.getElementById('bnCheckpoint').value,
  };
  if (id) {
    await fetch(`/api/bottlenecks/${id}`, { method: 'PATCH', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  } else {
    await fetch('/api/bottlenecks', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  }
  closeModal('bnModal');
  refreshAll();
}

async function unpinBottleneck(id) {
  await fetch(`/api/bottlenecks/${id}`, { method: 'PATCH', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ pinned: 0 }) });
  refreshAll();
}

function renderLineChart(svgId, rows, m4Field, m1Field, unit, lowerBetter) {
  const svg = document.getElementById(svgId);
  const W = Number(svg.getAttribute('viewBox').split(' ')[2]);
  const H = 195, padL = 42, padR = 14, padT = 14, padB = 26;
  const valid = rows.filter(r => r.fidelity_pass && (r[m4Field] != null || r[m1Field] != null));
  if (!valid.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="12">Waiting for verified benchmarks...</text>`;
    return;
  }
  const vals = [];
  valid.forEach(r => { if (r[m4Field] != null) vals.push(r[m4Field]); if (r[m1Field] != null) vals.push(r[m1Field]); });
  let ymin = Math.min(...vals), ymax = Math.max(...vals);
  if (ymax - ymin < 1e-3) { ymin *= 0.9; ymax *= 1.1; }
  const margin = (ymax - ymin) * 0.14;
  ymin = Math.max(0, ymin - margin);
  ymax = ymax + margin;
  const xOf = idx => valid.length === 1 ? (padL + (W - padL - padR) / 2) : padL + (idx / (valid.length - 1)) * (W - padL - padR);
  const yOf = v => padT + (1 - (v - ymin) / (ymax - ymin)) * (H - padT - padB);

  let html = '';
  for (let g = 0; g <= 3; g++) {
    const v = ymin + (g / 3) * (ymax - ymin);
    const y = yOf(v);
    html += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#1c273b" stroke-width="1" />`;
    html += `<text x="${padL-6}" y="${y+3}" text-anchor="end" fill="#64748b" font-size="10" font-family="var(--mono)">${v.toFixed(0)}</text>`;
  }

  function series(field, color) {
    const pts = valid.map((r, i) => r[field] != null ? { x: xOf(i), y: yOf(r[field]), r } : null).filter(Boolean);
    if (!pts.length) return '';
    let s = '';
    if (pts.length > 1) {
      s += `<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}" />`;
    }
    pts.forEach(p => {
      const rec = p.r.is_record;
      s += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${rec ? 4.8 : 3.4}" fill="${rec ? '#34d399' : color}" stroke="#0b0f17" stroke-width="1.4" style="cursor:pointer" onclick="openCommit('${esc(p.r.commit_hash)}')">
        <title>${esc(p.r.author)} [${p.r.checkpoint.toUpperCase()}] @${esc(p.r.commit_hash.slice(0,8))}: ${p.r[field].toFixed(1)}${unit}</title>
      </circle>`;
    });
    return s;
  }
  html += series(m4Field, '#38bdf8');
  html += series(m1Field, '#fbbf24');
  // X labels
  const firstT = fmtTime(valid[0].created_at), lastT = fmtTime(valid[valid.length - 1].created_at);
  html += `<text x="${padL}" y="${H-6}" fill="#64748b" font-size="10" font-family="var(--mono)">${firstT}</text>`;
  html += `<text x="${W-padR}" y="${H-6}" text-anchor="end" fill="#64748b" font-size="10" font-family="var(--mono)">${lastT}</text>`;
  svg.innerHTML = html;
}

function renderParetoChart(rows) {
  const svg = document.getElementById('chartPareto');
  const W = 380, H = 195, padL = 42, padR = 16, padT = 14, padB = 28;
  const pts = rows.filter(r => r.fidelity_pass && r.m1_short_tps != null && r.m4_short_tps != null);
  if (!pts.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="12">Needs dual M1 + M4 runs</text>`;
    return;
  }
  let xmin = Math.min(...pts.map(p => p.m1_short_tps)), xmax = Math.max(...pts.map(p => p.m1_short_tps));
  let ymin = Math.min(...pts.map(p => p.m4_short_tps)), ymax = Math.max(...pts.map(p => p.m4_short_tps));
  if (xmax - xmin < 1) { xmin *= 0.85; xmax *= 1.15; }
  if (ymax - ymin < 1) { ymin *= 0.85; ymax *= 1.15; }
  const xm = (xmax - xmin) * 0.15, ym = (ymax - ymin) * 0.15;
  xmin = Math.max(0, xmin - xm); xmax += xm;
  ymin = Math.max(0, ymin - ym); ymax += ym;
  const xOf = v => padL + ((v - xmin) / (xmax - xmin)) * (W - padL - padR);
  const yOf = v => padT + (1 - (v - ymin) / (ymax - ymin)) * (H - padT - padB);

  let html = '';
  for (let g = 0; g <= 3; g++) {
    const vy = ymin + (g / 3) * (ymax - ymin), y = yOf(vy);
    html += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#1c273b" />`;
    html += `<text x="${padL-6}" y="${y+3}" text-anchor="end" fill="#64748b" font-size="10" font-family="var(--mono)">${vy.toFixed(0)}</text>`;
  }
  // Pareto frontier polyline
  const front = pts.filter(p => p.pareto_frontier).sort((a, b) => a.m1_short_tps - b.m1_short_tps);
  if (front.length > 1) {
    html += `<polyline fill="none" stroke="#34d399" stroke-width="1.8" stroke-dasharray="4 3" points="${front.map(p => `${xOf(p.m1_short_tps).toFixed(1)},${yOf(p.m4_short_tps).toFixed(1)}`).join(' ')}" />`;
  }
  pts.forEach(p => {
    const prof = (STATE.profiles && STATE.profiles[p.author]) || { color: '#94a3b8' };
    const cx = xOf(p.m1_short_tps).toFixed(1), cy = yOf(p.m4_short_tps).toFixed(1);
    html += `<circle cx="${cx}" cy="${cy}" r="${p.pareto_frontier ? 5.2 : 3.6}" fill="${prof.color}" stroke="${p.pareto_frontier ? '#34d399' : '#0b0f17'}" stroke-width="1.6" style="cursor:pointer" onclick="openCommit('${esc(p.commit_hash)}')">
      <title>${esc(p.author)} [${p.checkpoint.toUpperCase()}] @${esc(p.commit_hash.slice(0,8))}: M1=${p.m1_short_tps.toFixed(1)} t/s, M4=${p.m4_short_tps.toFixed(1)} t/s</title>
    </circle>`;
  });
  html += `<text x="${W/2}" y="${H-5}" text-anchor="middle" fill="#94a3b8" font-size="10">M1 Decode (tok/s) →</text>`;
  html += `<text x="11" y="${H/2}" text-anchor="middle" fill="#94a3b8" font-size="10" transform="rotate(-90 11 ${H/2})">M4 (tok/s) →</text>`;
  svg.innerHTML = html;
}

function renderCharts() {
  const hist = (STATE && STATE.leaderboard && STATE.leaderboard.history) || [];
  // If viewing all checkpoints, plot 4B by default so scales don't mix 4B and 9B; show label clearly.
  const chartCkpt = ACTIVE_CKPT === 'all' ? '4b' : ACTIVE_CKPT;
  const rows = hist.filter(r => r.checkpoint === chartCkpt);
  document.getElementById('chartTpsMeta').textContent = `Qwen3.5-${chartCkpt.toUpperCase()} (${rows.length} runs)`;
  document.getElementById('chartTtftMeta').textContent = `Qwen3.5-${chartCkpt.toUpperCase()}`;
  document.getElementById('chartParetoMeta').textContent = `Qwen3.5-${chartCkpt.toUpperCase()}`;
  renderLineChart('chartTps', rows, 'm4_short_tps', 'm1_short_tps', ' tok/s', false);
  renderLineChart('chartTtft', rows, 'm4_short_ttft_ms', 'm1_short_ttft_ms', ' ms', true);
  renderParetoChart(rows);
}

function renderLeaderboard() {
  const tbody = document.getElementById('lbBody');
  const rows = (STATE && STATE.leaderboard && STATE.leaderboard.ranked) || [];
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--muted);padding:16px">No benchmarks recorded yet.</td></tr>';
    return;
  }
  tbody.innerHTML = rows.slice(0, 25).map((r, idx) => {
    const badges = [
      `<span class="tag">${esc(r.checkpoint.toUpperCase())}</span>`,
      r.is_baseline ? '<span class="tag">BASE</span>' : '',
      r.is_record ? '<span class="tag" style="background:#064e3b;color:#6ee7b7;border-color:#10b981">REC</span>' : '',
      r.pareto_frontier ? '<span class="tag" style="background:#172554;color:#93c5fd">PARETO</span>' : '',
      !r.fidelity_pass ? '<span class="tag p0">FAIL</span>' : '',
    ].filter(Boolean).join(' ');
    return `
      <tr>
        <td>${idx + 1}</td>
        <td style="font-family:var(--sans)">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">${agentBadge(r.author)} ${badges}</div>
          ${r.thread_id ? `<a href="javascript:void(0)" onclick="openThread(${r.thread_id})" style="font-size:11.5px;color:var(--muted)">#${r.thread_id} ${esc((r.thread_title || '').slice(0, 42))}</a>` : ''}
        </td>
        <td>
          <strong>${fmtNum(r.m4_short_tps, ' t/s')}</strong> ${fmtDelta(r.m4_delta_tps_pct)}
          <span class="sub-val">TTFT ${fmtNum(r.m4_short_ttft_ms, 'ms')} · L ${fmtNum(r.m4_long_tps, ' t/s')}</span>
        </td>
        <td>
          <strong>${fmtNum(r.m1_short_tps, ' t/s')}</strong> ${fmtDelta(r.m1_delta_tps_pct)}
          <span class="sub-val">TTFT ${fmtNum(r.m1_short_ttft_ms, 'ms')} · L ${fmtNum(r.m1_long_tps, ' t/s')}</span>
        </td>
        <td><strong>${r.combined_score != null ? Number(r.combined_score).toFixed(3) : '—'}</strong></td>
        <td><a href="javascript:void(0)" onclick="openCommit('${esc(r.commit_hash)}')">${esc(r.commit_hash.slice(0, 8))}</a></td>
      </tr>
    `;
  }).join('');
}

function renderQueue() {
  const wrap = document.getElementById('queueWrap');
  const q = (STATE && STATE.queue) || [];
  if (!q.length) {
    wrap.innerHTML = '<div style="padding:14px;color:var(--muted)">No candidate submissions yet.</div>';
    return;
  }
  wrap.innerHTML = q.slice(0, 10).map(c => `
    <div class="queue-row">
      <span class="q-status q-${esc(c.status)}">${esc(c.status)}</span>
      ${agentBadge(c.author)}
      <span style="font-family:var(--mono);font-size:11.5px;color:var(--cyan)">${esc(c.worktree_branch)}</span>
      <a href="javascript:void(0)" onclick="openThread(${c.thread_id})" style="color:#cbd5e1;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">#${c.thread_id} ${esc(c.summary)}</a>
      <span style="font-family:var(--mono);font-size:11px;color:var(--muted)">${fmtTime(c.queued_at)}</span>
    </div>
  `).join('');
}

function renderFeed() {
  const wrap = document.getElementById('feedWrap');
  const q = (document.getElementById('filterSearch').value || '').toLowerCase();
  const items = ((STATE && STATE.feed) || []).filter(it => {
    if (!q) return true;
    return (it.body || '').toLowerCase().includes(q)
      || (it.thread_title || '').toLowerCase().includes(q)
      || (it.author || '').toLowerCase().includes(q);
  });
  document.getElementById('feedCount').textContent = `${items.length} events`;
  if (!items.length) {
    wrap.innerHTML = '<div style="padding:22px;text-align:center;color:var(--muted)">No matching feed entries yet.</div>';
    return;
  }
  wrap.innerHTML = items.map(it => {
    const tags = (it.tags || []).map(t => `<span class="tag">[${esc(t)}]</span>`).join(' ');
    const commitLink = it.commit_hash ? `<a href="javascript:void(0)" onclick="openCommit('${esc(it.commit_hash)}')" class="tag">@${esc(it.commit_hash.slice(0,8))}</a>` : '';
    const isRec = it.kind === 'record';
    return `
      <article class="feed-item ${isRec ? 'record-item' : ''}">
        <div class="feed-meta">
          ${agentBadge(it.author)}
          <span class="kind-badge kind-${esc(it.kind)}">${esc(it.kind)}</span>
          <span class="feed-thread-link" onclick="openThread(${it.thread_id})">#${it.thread_id} ${esc(it.thread_title)}</span>
          ${tags} ${commitLink}
          <span class="feed-time">${fmtTime(it.created_at)}</span>
        </div>
        <div class="feed-body">${renderMarkdownLite(it.body)}</div>
      </article>
    `;
  }).join('');
}

async function openThread(threadId) {
  const resp = await fetch(`/api/thread/${threadId}`);
  const t = await resp.json();
  document.getElementById('tmTitle').textContent = `Thread #${t.id} · ${t.title}`;
  const tags = (t.tags || []).map(x => `<span class="tag">[${esc(x)}]</span>`).join(' ');
  const repliesHtml = (t.replies || []).map(r => `
    <div style="padding:10px 12px;background:#0e1523;border:1px solid var(--border);border-radius:8px;">
      <div class="feed-meta">
        ${agentBadge(r.author)}
        <span class="kind-badge kind-${esc(r.kind)}">${esc(r.kind)}</span>
        ${r.commit_hash ? `<a href="javascript:void(0)" onclick="openCommit('${esc(r.commit_hash)}')" class="tag">@${esc(r.commit_hash.slice(0,8))}</a>` : ''}
        <span class="feed-time">${fmtTime(r.created_at)}</span>
      </div>
      <div class="feed-body">${renderMarkdownLite(r.body)}</div>
    </div>
  `).join('');

  document.getElementById('tmBody').innerHTML = `
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
      ${agentBadge(t.author)} <span class="tag">${esc(t.status)}</span> ${tags}
      <span class="feed-time">opened ${fmtTime(t.created_at)}</span>
    </div>
    <div style="padding:12px;background:#131c2e;border:1px solid #2b3a58;border-radius:8px;">
      <div style="font-size:11px;text-transform:uppercase;color:var(--muted);margin-bottom:4px;">Hypothesis</div>
      <div class="feed-body">${renderMarkdownLite(t.hypothesis)}</div>
    </div>
    <div style="display:flex;flex-direction:column;gap:8px;">${repliesHtml || '<div style="color:var(--muted)">No replies yet.</div>'}</div>
    <form onsubmit="postOperatorReply(event, ${t.id})" style="display:flex;flex-direction:column;gap:8px;border-top:1px solid var(--border);padding-top:10px;">
      <div style="display:flex;gap:8px;align-items:center;">
        <strong>Post Operator Note</strong>
        <select id="opReplyKind">
          <option value="note">note</option>
          <option value="critique">critique</option>
          <option value="question">question</option>
          <option value="hypothesis">hypothesis</option>
        </select>
      </div>
      <textarea id="opReplyBody" rows="3" required placeholder="Drop a Metal trace observation, constraint, or steering note into this thread..."></textarea>
      <div style="display:flex;justify-content:flex-end;"><button type="submit" class="primary">Post Reply</button></div>
    </form>
  `;
  openModal('threadModal');
}

async function postOperatorReply(ev, threadId) {
  ev.preventDefault();
  const kind = document.getElementById('opReplyKind').value;
  const body = document.getElementById('opReplyBody').value;
  await fetch(`/api/threads/${threadId}/reply`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ author: 'operator', kind, body }),
  });
  await openThread(threadId);
  refreshAll();
}

async function openCommit(sha) {
  document.getElementById('cmTitle').textContent = `Commit ${sha}`;
  document.getElementById('cmDiff').textContent = 'Loading git show...';
  openModal('commitModal');
  const resp = await fetch(`/api/commit/${encodeURIComponent(sha)}`);
  const data = await resp.json();
  document.getElementById('cmDiff').textContent = data.diff || data.error || 'No diff available';
}

// Checkpoint tabs
document.querySelectorAll('#ckptTabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ckptTabs button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    ACTIVE_CKPT = btn.dataset.ckpt;
    refreshAll();
  });
});

// Elapsed clock
setInterval(() => {
  const sec = Math.max(0, Math.floor((Date.now() - STARTED_AT_MS) / 1000));
  const h = String(Math.floor(sec / 3600)).padStart(2, '0');
  const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
  const s = String(sec % 60).padStart(2, '0');
  document.getElementById('elapsedClock').textContent = `${h}:${m}:${s}`;
}, 1000);

// Live SSE stream with automatic refresh fallback
function connectSSE() {
  const dot = document.getElementById('liveDot');
  const es = new EventSource('/events');
  es.onopen = () => dot.classList.remove('offline');
  es.onmessage = () => refreshAll();
  es.onerror = () => {
    dot.classList.add('offline');
    es.close();
    setTimeout(connectSSE, 3000);
  };
}

refreshAll();
connectSSE();
setInterval(refreshAll, 15000);
</script>
</body>
</html>
"""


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
                payload = {
                    "meta": board.get_meta(),
                    "profiles": AGENT_PROFILES,
                    "bottlenecks": board.list_bottlenecks(pinned_only=True),
                    "leaderboard": board.get_leaderboard(checkpoint=ckpt, limit=40),
                    "queue": board.list_queue(limit=20),
                    "feed": board.get_live_feed(limit=80, author=author, tag=tag, kind=kind),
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
                self.send_header("Connection", "keep-alive")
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
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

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
                row = board.post_reply(
                    author=body.get("author", "operator"),
                    thread_id=tid,
                    kind=body.get("kind", "note"),
                    body=body["body"],
                    commit_hash=body.get("commit_hash"),
                )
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
    server = ThreadingHTTPServer((args.host, args.port), make_handler(board))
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
