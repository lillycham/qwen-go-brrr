"""SQLite WAL-mode Lab Notebook messageboard, candidate queue, leaderboard, and event stream."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DEFAULT_DB_PATH, VALID_REPLY_KINDS

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=15000;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS threads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    author TEXT NOT NULL,
    title TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    hypothesis TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    best_commit TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS replies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    author TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'note',
    body TEXT NOT NULL,
    commit_hash TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    author TEXT NOT NULL,
    thread_id INTEGER NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    worktree_branch TEXT NOT NULL,
    commit_hash TEXT,
    summary TEXT NOT NULL,
    checkpoints_json TEXT NOT NULL DEFAULT '["4b","9b"]',
    status TEXT NOT NULL DEFAULT 'queued',
    error_message TEXT,
    queued_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER REFERENCES candidates(id) ON DELETE SET NULL,
    thread_id INTEGER REFERENCES threads(id) ON DELETE SET NULL,
    author TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    branch TEXT NOT NULL DEFAULT '',
    checkpoint TEXT NOT NULL DEFAULT '4b',
    is_baseline INTEGER NOT NULL DEFAULT 0,
    is_record INTEGER NOT NULL DEFAULT 0,
    pareto_frontier INTEGER NOT NULL DEFAULT 0,
    fidelity_pass INTEGER NOT NULL DEFAULT 0,
    max_logit_diff REAL,
    kl_divergence REAL,
    exact_match_pct REAL,
    spec_parity_pass INTEGER,
    compiler_warnings_count INTEGER NOT NULL DEFAULT 0,
    compiler_warnings TEXT NOT NULL DEFAULT '',
    m4_short_ttft_ms REAL,
    m4_short_tps REAL,
    m4_long_ttft_ms REAL,
    m4_long_tps REAL,
    m4_gpu_mb REAL,
    m4_delta_tps_pct REAL,
    m4_delta_ttft_pct REAL,
    m1_short_ttft_ms REAL,
    m1_short_tps REAL,
    m1_long_ttft_ms REAL,
    m1_long_tps REAL,
    m1_gpu_mb REAL,
    m1_delta_tps_pct REAL,
    m1_delta_ttft_pct REAL,
    combined_score REAL,
    raw_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bottlenecks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    hardware TEXT NOT NULL DEFAULT 'both',
    checkpoint TEXT NOT NULL DEFAULT 'both',
    priority TEXT NOT NULL DEFAULT 'P0',
    pinned INTEGER NOT NULL DEFAULT 1,
    updated_by TEXT NOT NULL DEFAULT 'operator',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_replies_thread ON replies(thread_id, id);
CREATE INDEX IF NOT EXISTS idx_candidates_status ON candidates(status, id);
CREATE INDEX IF NOT EXISTS idx_benchmarks_ckpt ON benchmarks(checkpoint, fidelity_pass, id);
CREATE INDEX IF NOT EXISTS idx_events_id ON events(id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def normalize_tags(tags: list[str] | str | None) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        raw = [t.strip() for t in tags.replace(",", " ").split() if t.strip()]
    else:
        raw = [str(t).strip() for t in tags if str(t).strip()]
    out: list[str] = []
    for t in raw:
        clean = t.strip("[]").lower()
        if clean and clean not in out:
            out.append(clean)
    return out


def compute_combined_score(
    row: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> float | None:
    """Compute balanced M1+M4 score (decode weight 0.65, TTFT weight 0.35; geometric mean)."""
    if not baseline:
        # Fallback if no baseline yet: average available decode speeds
        vals = [v for v in (row.get("m4_short_tps"), row.get("m1_short_tps")) if v and v > 0]
        return round(sum(vals) / len(vals), 4) if vals else None

    def _ratio(num: float | None, den: float | None, invert: bool = False) -> float | None:
        if num is None or den is None or num <= 0 or den <= 0:
            return None
        return (den / num) if invert else (num / den)

    weighted_logs: list[tuple[float, float]] = []
    for dev in ("m4", "m1"):
        # Short + long decode throughput
        r_s_tps = _ratio(row.get(f"{dev}_short_tps"), baseline.get(f"{dev}_short_tps"), invert=False)
        r_l_tps = _ratio(row.get(f"{dev}_long_tps"), baseline.get(f"{dev}_long_tps"), invert=False)
        r_s_ttft = _ratio(row.get(f"{dev}_short_ttft_ms"), baseline.get(f"{dev}_short_ttft_ms"), invert=True)
        r_l_ttft = _ratio(row.get(f"{dev}_long_ttft_ms"), baseline.get(f"{dev}_long_ttft_ms"), invert=True)
        if r_s_tps:
            weighted_logs.append((math.log(r_s_tps), 0.40))
        if r_l_tps:
            weighted_logs.append((math.log(r_l_tps), 0.25))
        if r_s_ttft:
            weighted_logs.append((math.log(r_s_ttft), 0.15))
        if r_l_ttft:
            weighted_logs.append((math.log(r_l_ttft), 0.20))

    if not weighted_logs:
        return None
    w_sum = sum(w for _, w in weighted_logs)
    return round(math.exp(sum(lv * w for lv, w in weighted_logs) / w_sum), 5)


class SwarmBoard:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            cur = conn.execute("SELECT value FROM meta WHERE key = 'started_at'")
            if cur.fetchone() is None:
                conn.execute("INSERT INTO meta(key, value) VALUES ('started_at', ?)", (utc_now(),))
            conn.commit()

    def _emit(self, conn: sqlite3.Connection, event_type: str, payload: dict[str, Any]) -> int:
        cur = conn.execute(
            "INSERT INTO events(event_type, payload_json, created_at) VALUES (?, ?, ?)",
            (event_type, json.dumps(payload, ensure_ascii=False), utc_now()),
        )
        return int(cur.lastrowid)

    def get_meta(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM meta").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Bottlenecks
    # ------------------------------------------------------------------
    def pin_bottleneck(
        self,
        title: str,
        body: str,
        hardware: str = "both",
        checkpoint: str = "both",
        priority: str = "P0",
        updated_by: str = "operator",
    ) -> dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO bottlenecks(title, body, hardware, checkpoint, priority, pinned, updated_by, updated_at)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (title.strip(), body.strip(), hardware.lower(), checkpoint.lower(), priority.upper(), updated_by, now),
            )
            bid = int(cur.lastrowid)
            row = dict(conn.execute("SELECT * FROM bottlenecks WHERE id = ?", (bid,)).fetchone())
            self._emit(conn, "bottleneck_updated", row)
            conn.commit()
            return row

    def update_bottleneck(
        self,
        bottleneck_id: int,
        *,
        title: str | None = None,
        body: str | None = None,
        hardware: str | None = None,
        checkpoint: str | None = None,
        priority: str | None = None,
        pinned: int | None = None,
        updated_by: str = "operator",
    ) -> dict[str, Any] | None:
        fields: list[str] = []
        vals: list[Any] = []
        if title is not None:
            fields.append("title = ?")
            vals.append(title.strip())
        if body is not None:
            fields.append("body = ?")
            vals.append(body.strip())
        if hardware is not None:
            fields.append("hardware = ?")
            vals.append(hardware.lower())
        if checkpoint is not None:
            fields.append("checkpoint = ?")
            vals.append(checkpoint.lower())
        if priority is not None:
            fields.append("priority = ?")
            vals.append(priority.upper())
        if pinned is not None:
            fields.append("pinned = ?")
            vals.append(1 if pinned else 0)
        if not fields:
            return None
        fields.extend(["updated_by = ?", "updated_at = ?"])
        vals.extend([updated_by, utc_now(), bottleneck_id])
        with self._connect() as conn:
            conn.execute(f"UPDATE bottlenecks SET {', '.join(fields)} WHERE id = ?", vals)
            r = conn.execute("SELECT * FROM bottlenecks WHERE id = ?", (bottleneck_id,)).fetchone()
            if not r:
                return None
            row = dict(r)
            self._emit(conn, "bottleneck_updated", row)
            conn.commit()
            return row

    def list_bottlenecks(self, pinned_only: bool = True) -> list[dict[str, Any]]:
        q = "SELECT * FROM bottlenecks"
        if pinned_only:
            q += " WHERE pinned = 1"
        q += " ORDER BY CASE priority WHEN 'P0' THEN 0 WHEN 'P1' THEN 1 ELSE 2 END, id DESC"
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(q).fetchall()]

    # ------------------------------------------------------------------
    # Threads & Replies
    # ------------------------------------------------------------------
    def create_thread(
        self,
        author: str,
        title: str,
        tags: list[str] | str | None,
        hypothesis: str,
    ) -> dict[str, Any]:
        tag_list = normalize_tags(tags)
        now = utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO threads(author, title, tags_json, hypothesis, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'open', ?, ?)
                """,
                (author.strip(), title.strip(), json.dumps(tag_list), hypothesis.strip(), now, now),
            )
            tid = int(cur.lastrowid)
            row = self._hydrate_thread(conn, conn.execute("SELECT * FROM threads WHERE id = ?", (tid,)).fetchone())
            self._emit(conn, "thread_created", row)
            conn.commit()
            return row

    def post_reply(
        self,
        author: str,
        thread_id: int,
        kind: str,
        body: str,
        commit_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_kind = kind.strip().lower()
        if clean_kind not in VALID_REPLY_KINDS:
            raise ValueError(f"Invalid reply kind {kind!r}; expected one of {VALID_REPLY_KINDS}")
        now = utc_now()
        with self._connect() as conn:
            t_exists = conn.execute("SELECT id, title FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if not t_exists:
                raise ValueError(f"Thread #{thread_id} does not exist")
            cur = conn.execute(
                """
                INSERT INTO replies(thread_id, author, kind, body, commit_hash, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    author.strip(),
                    clean_kind,
                    body.strip(),
                    (commit_hash.strip() if commit_hash else None),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                ),
            )
            rid = int(cur.lastrowid)
            conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (now, thread_id))
            r = dict(conn.execute("SELECT * FROM replies WHERE id = ?", (rid,)).fetchone())
            r["metadata"] = json.loads(r.pop("metadata_json") or "{}")
            r["thread_title"] = t_exists["title"]
            self._emit(conn, "reply_posted", r)
            conn.commit()
            return r

    def update_thread_status(self, thread_id: int, status: str, best_commit: str | None = None) -> None:
        now = utc_now()
        with self._connect() as conn:
            if best_commit:
                conn.execute(
                    "UPDATE threads SET status = ?, best_commit = ?, updated_at = ? WHERE id = ?",
                    (status, best_commit, now, thread_id),
                )
            else:
                conn.execute(
                    "UPDATE threads SET status = ?, updated_at = ? WHERE id = ?",
                    (status, now, thread_id),
                )
            conn.commit()

    def _hydrate_thread(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json") or "[]")
        rc = conn.execute("SELECT COUNT(*) AS n FROM replies WHERE thread_id = ?", (d["id"],)).fetchone()
        d["reply_count"] = int(rc["n"]) if rc else 0
        latest = conn.execute(
            "SELECT author, kind, created_at FROM replies WHERE thread_id = ? ORDER BY id DESC LIMIT 1",
            (d["id"],),
        ).fetchone()
        d["last_reply"] = dict(latest) if latest else None
        return d

    def get_thread(self, thread_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if not row:
                return None
            t = self._hydrate_thread(conn, row)
            reps = conn.execute(
                "SELECT * FROM replies WHERE thread_id = ? ORDER BY id ASC", (thread_id,)
            ).fetchall()
            out_reps = []
            for r in reps:
                rd = dict(r)
                rd["metadata"] = json.loads(rd.pop("metadata_json") or "{}")
                out_reps.append(rd)
            t["replies"] = out_reps
            bms = conn.execute(
                "SELECT * FROM benchmarks WHERE thread_id = ? ORDER BY id DESC", (thread_id,)
            ).fetchall()
            t["benchmarks"] = [self._hydrate_benchmark(b) for b in bms]
            return t

    # ------------------------------------------------------------------
    # Candidate Submission Queue
    # ------------------------------------------------------------------
    def submit_candidate(
        self,
        author: str,
        thread_id: int,
        worktree_branch: str,
        summary: str,
        checkpoints: list[str] | None = None,
        commit_hash: str | None = None,
    ) -> dict[str, Any]:
        ckpts = checkpoints or ["4b", "9b"]
        now = utc_now()
        with self._connect() as conn:
            t = conn.execute("SELECT id, title FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if not t:
                raise ValueError(f"Thread #{thread_id} does not exist")
            cur = conn.execute(
                """
                INSERT INTO candidates(author, thread_id, worktree_branch, commit_hash, summary, checkpoints_json, status, queued_at)
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (
                    author.strip(),
                    thread_id,
                    worktree_branch.strip(),
                    commit_hash.strip() if commit_hash else None,
                    summary.strip(),
                    json.dumps(ckpts),
                    now,
                ),
            )
            cid = int(cur.lastrowid)
            cand = self._hydrate_candidate(conn.execute("SELECT * FROM candidates WHERE id = ?", (cid,)).fetchone())
            # Also log a concise submission note in the thread
            commit_note = f" (`{cand['commit_hash'][:10]}`)" if cand.get("commit_hash") else ""
            conn.execute(
                """
                INSERT INTO replies(thread_id, author, kind, body, commit_hash, metadata_json, created_at)
                VALUES (?, ?, 'note', ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    author.strip(),
                    f"Submitted candidate #{cid} from branch `{worktree_branch}`{commit_note} "
                    f"for checkpoints `{','.join(ckpts)}`: {summary.strip()}",
                    cand.get("commit_hash"),
                    json.dumps({"candidate_id": cid, "event": "submitted"}),
                    now,
                ),
            )
            conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (now, thread_id))
            self._emit(conn, "candidate_queued", cand)
            conn.commit()
            return cand

    def _hydrate_candidate(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["checkpoints"] = json.loads(d.pop("checkpoints_json") or '["4b"]')
        return d

    def claim_next_candidate(self) -> dict[str, Any] | None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM candidates WHERE status = 'queued' ORDER BY id ASC LIMIT 1"
            ).fetchone()
            if not row:
                conn.commit()
                return None
            cid = int(row["id"])
            conn.execute(
                "UPDATE candidates SET status = 'running', started_at = ? WHERE id = ?",
                (now, cid),
            )
            cand = self._hydrate_candidate(conn.execute("SELECT * FROM candidates WHERE id = ?", (cid,)).fetchone())
            self._emit(conn, "candidate_started", cand)
            conn.commit()
            return cand

    def finish_candidate(
        self,
        candidate_id: int,
        status: str,
        commit_hash: str | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE candidates
                SET status = ?, commit_hash = COALESCE(?, commit_hash), error_message = ?, finished_at = ?
                WHERE id = ?
                """,
                (status, commit_hash, error_message, now, candidate_id),
            )
            cand = self._hydrate_candidate(
                conn.execute("SELECT * FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
            )
            self._emit(conn, "candidate_finished", cand)
            conn.commit()
            return cand

    def list_queue(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, t.title AS thread_title
                FROM candidates c
                LEFT JOIN threads t ON t.id = c.thread_id
                ORDER BY CASE c.status WHEN 'running' THEN 0 WHEN 'queued' THEN 1 ELSE 2 END, c.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = self._hydrate_candidate(r)
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # Benchmarks, Pareto Frontier & Leaderboard
    # ------------------------------------------------------------------
    def _hydrate_benchmark(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["raw"] = json.loads(d.pop("raw_json") or "{}")
        d["is_baseline"] = bool(d["is_baseline"])
        d["is_record"] = bool(d["is_record"])
        d["pareto_frontier"] = bool(d["pareto_frontier"])
        d["fidelity_pass"] = bool(d["fidelity_pass"])
        if d["spec_parity_pass"] is not None:
            d["spec_parity_pass"] = bool(d["spec_parity_pass"])
        return d

    def get_baseline(self, checkpoint: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM benchmarks WHERE checkpoint = ? AND is_baseline = 1 ORDER BY id DESC LIMIT 1",
                (checkpoint,),
            ).fetchone()
            return self._hydrate_benchmark(row) if row else None

    def get_best_benchmark(self, checkpoint: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM benchmarks
                WHERE checkpoint = ? AND fidelity_pass = 1
                ORDER BY COALESCE(combined_score, 0) DESC, id ASC
                LIMIT 1
                """,
                (checkpoint,),
            ).fetchone()
            return self._hydrate_benchmark(row) if row else None

    def _recompute_pareto(self, conn: sqlite3.Connection, checkpoint: str) -> set[int]:
        """Recompute the M1 vs M4 decode Pareto frontier for all fidelity-passing runs of a checkpoint."""
        rows = conn.execute(
            """
            SELECT id, m4_short_tps, m1_short_tps, m4_long_tps, m1_long_tps
            FROM benchmarks
            WHERE checkpoint = ? AND fidelity_pass = 1
            """,
            (checkpoint,),
        ).fetchall()
        conn.execute("UPDATE benchmarks SET pareto_frontier = 0 WHERE checkpoint = ?", (checkpoint,))
        pts = []
        for r in rows:
            x = r["m1_short_tps"] if r["m1_short_tps"] is not None else r["m1_long_tps"]
            y = r["m4_short_tps"] if r["m4_short_tps"] is not None else r["m4_long_tps"]
            if x is None and y is None:
                continue
            pts.append((int(r["id"]), float(x or 0.0), float(y or 0.0)))

        frontier: set[int] = set()
        for pid, px, py in pts:
            dominated = False
            for oid, ox, oy in pts:
                if oid == pid:
                    continue
                if ox >= px and oy >= py and (ox > px or oy > py):
                    dominated = True
                    break
            if not dominated:
                frontier.add(pid)

        if frontier:
            placeholders = ",".join("?" for _ in frontier)
            conn.execute(f"UPDATE benchmarks SET pareto_frontier = 1 WHERE id IN ({placeholders})", list(frontier))
        return frontier

    def record_benchmark(self, data: dict[str, Any]) -> dict[str, Any]:
        checkpoint = data.get("checkpoint", "4b")
        is_baseline = bool(data.get("is_baseline", False))
        baseline = None if is_baseline else self.get_baseline(checkpoint)

        def _pct(new_v: float | None, base_v: float | None, lower_better: bool = False) -> float | None:
            if new_v is None or base_v is None or base_v <= 0:
                return None
            if lower_better:
                return round(100.0 * (base_v - new_v) / base_v, 2)
            return round(100.0 * (new_v - base_v) / base_v, 2)

        m4_delta_tps = data.get("m4_delta_tps_pct")
        m4_delta_ttft = data.get("m4_delta_ttft_pct")
        m1_delta_tps = data.get("m1_delta_tps_pct")
        m1_delta_ttft = data.get("m1_delta_ttft_pct")
        if baseline:
            if m4_delta_tps is None:
                m4_delta_tps = _pct(data.get("m4_short_tps"), baseline.get("m4_short_tps"))
            if m4_delta_ttft is None:
                m4_delta_ttft = _pct(data.get("m4_short_ttft_ms"), baseline.get("m4_short_ttft_ms"), lower_better=True)
            if m1_delta_tps is None:
                m1_delta_tps = _pct(data.get("m1_short_tps"), baseline.get("m1_short_tps"))
            if m1_delta_ttft is None:
                m1_delta_ttft = _pct(data.get("m1_short_ttft_ms"), baseline.get("m1_short_ttft_ms"), lower_better=True)
        elif is_baseline:
            m4_delta_tps = 0.0 if data.get("m4_short_tps") is not None else None
            m4_delta_ttft = 0.0 if data.get("m4_short_ttft_ms") is not None else None
            m1_delta_tps = 0.0 if data.get("m1_short_tps") is not None else None
            m1_delta_ttft = 0.0 if data.get("m1_short_ttft_ms") is not None else None

        combined = data.get("combined_score")
        if combined is None:
            combined = 1.0 if is_baseline else compute_combined_score(data, baseline)

        now = data.get("created_at") or utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO benchmarks(
                    candidate_id, thread_id, author, commit_hash, branch, checkpoint,
                    is_baseline, is_record, pareto_frontier, fidelity_pass,
                    max_logit_diff, kl_divergence, exact_match_pct, spec_parity_pass,
                    compiler_warnings_count, compiler_warnings,
                    m4_short_ttft_ms, m4_short_tps, m4_long_ttft_ms, m4_long_tps, m4_gpu_mb,
                    m4_delta_tps_pct, m4_delta_ttft_pct,
                    m1_short_ttft_ms, m1_short_tps, m1_long_ttft_ms, m1_long_tps, m1_gpu_mb,
                    m1_delta_tps_pct, m1_delta_ttft_pct,
                    combined_score, raw_json, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, 0, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?
                )
                """,
                (
                    data.get("candidate_id"),
                    data.get("thread_id"),
                    data["author"],
                    data["commit_hash"],
                    data.get("branch", ""),
                    checkpoint,
                    1 if is_baseline else 0,
                    1 if data.get("is_record") else 0,
                    1 if data.get("fidelity_pass", False) else 0,
                    data.get("max_logit_diff"),
                    data.get("kl_divergence"),
                    data.get("exact_match_pct"),
                    None if data.get("spec_parity_pass") is None else (1 if data["spec_parity_pass"] else 0),
                    int(data.get("compiler_warnings_count", 0)),
                    str(data.get("compiler_warnings", "")),
                    data.get("m4_short_ttft_ms"),
                    data.get("m4_short_tps"),
                    data.get("m4_long_ttft_ms"),
                    data.get("m4_long_tps"),
                    data.get("m4_gpu_mb"),
                    m4_delta_tps,
                    m4_delta_ttft,
                    data.get("m1_short_ttft_ms"),
                    data.get("m1_short_tps"),
                    data.get("m1_long_ttft_ms"),
                    data.get("m1_long_tps"),
                    data.get("m1_gpu_mb"),
                    m1_delta_tps,
                    m1_delta_ttft,
                    combined,
                    json.dumps(data.get("raw", {}), ensure_ascii=False),
                    now,
                ),
            )
            bid = int(cur.lastrowid)
            self._recompute_pareto(conn, checkpoint)
            bm = self._hydrate_benchmark(conn.execute("SELECT * FROM benchmarks WHERE id = ?", (bid,)).fetchone())
            self._emit(conn, "benchmark_recorded", bm)
            conn.commit()
            return bm

    def get_leaderboard(self, checkpoint: str | None = None, limit: int = 50) -> dict[str, Any]:
        with self._connect() as conn:
            params: list[Any] = []
            where = ""
            if checkpoint and checkpoint != "all":
                where = "WHERE b.checkpoint = ?"
                params.append(checkpoint)
            rows = conn.execute(
                f"""
                SELECT b.*, t.title AS thread_title
                FROM benchmarks b
                LEFT JOIN threads t ON t.id = b.thread_id
                {where}
                ORDER BY b.fidelity_pass DESC, COALESCE(b.combined_score, -1) DESC, b.id ASC
                LIMIT ?
                """,
                [*params, limit],
            ).fetchall()
            ranked = [self._hydrate_benchmark(r) for r in rows]

            hist_rows = conn.execute(
                f"""
                SELECT b.*, t.title AS thread_title
                FROM benchmarks b
                LEFT JOIN threads t ON t.id = b.thread_id
                {where}
                ORDER BY b.id ASC
                """,
                params,
            ).fetchall()
            history = [self._hydrate_benchmark(r) for r in hist_rows]

            by_ckpt: dict[str, Any] = {}
            for ck in ("4b", "9b"):
                base = conn.execute(
                    "SELECT * FROM benchmarks WHERE checkpoint = ? AND is_baseline = 1 ORDER BY id DESC LIMIT 1",
                    (ck,),
                ).fetchone()
                best = conn.execute(
                    """
                    SELECT * FROM benchmarks
                    WHERE checkpoint = ? AND fidelity_pass = 1
                    ORDER BY COALESCE(combined_score, 0) DESC, id ASC
                    LIMIT 1
                    """,
                    (ck,),
                ).fetchone()
                by_ckpt[ck] = {
                    "baseline": self._hydrate_benchmark(base) if base else None,
                    "best": self._hydrate_benchmark(best) if best else None,
                }
            return {"ranked": ranked, "history": history, "summary": by_ckpt}

    # ------------------------------------------------------------------
    # Unified Board Read & Feed
    # ------------------------------------------------------------------
    def read_board(
        self,
        limit: int = 20,
        tag: str | None = None,
        thread_id: int | None = None,
        author: str | None = None,
        checkpoint: str | None = None,
    ) -> dict[str, Any]:
        if thread_id is not None:
            t = self.get_thread(thread_id)
            return {
                "meta": self.get_meta(),
                "bottlenecks": self.list_bottlenecks(pinned_only=True),
                "leaderboard": self.get_leaderboard(checkpoint=checkpoint, limit=15)["summary"],
                "thread": t,
            }

        with self._connect() as conn:
            t_rows = conn.execute(
                "SELECT * FROM threads ORDER BY updated_at DESC, id DESC LIMIT ?", (limit * 3,)
            ).fetchall()
            threads: list[dict[str, Any]] = []
            clean_tag = tag.strip("[]").lower() if tag else None
            for r in t_rows:
                td = self._hydrate_thread(conn, r)
                if clean_tag and clean_tag not in td["tags"]:
                    continue
                if author and td["author"].lower() != author.lower():
                    continue
                threads.append(td)
                if len(threads) >= limit:
                    break

        return {
            "meta": self.get_meta(),
            "bottlenecks": self.list_bottlenecks(pinned_only=True),
            "leaderboard": self.get_leaderboard(checkpoint=checkpoint, limit=15),
            "queue": self.list_queue(limit=15),
            "threads": threads,
        }

    def get_live_feed(
        self,
        limit: int = 60,
        author: str | None = None,
        tag: str | None = None,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        """Chronological (newest-first) unified feed of thread openings and replies."""
        with self._connect() as conn:
            threads = conn.execute("SELECT * FROM threads ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            replies = conn.execute(
                """
                SELECT r.*, t.title AS thread_title, t.tags_json AS thread_tags_json
                FROM replies r
                JOIN threads t ON t.id = r.thread_id
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (limit * 2,),
            ).fetchall()

        items: list[dict[str, Any]] = []
        for t in threads:
            tags = json.loads(t["tags_json"] or "[]")
            items.append(
                {
                    "item_type": "thread",
                    "id": f"t-{t['id']}",
                    "thread_id": int(t["id"]),
                    "thread_title": t["title"],
                    "author": t["author"],
                    "kind": "hypothesis",
                    "tags": tags,
                    "status": t["status"],
                    "body": t["hypothesis"],
                    "commit_hash": t["best_commit"],
                    "metadata": {},
                    "created_at": t["created_at"],
                }
            )
        for r in replies:
            tags = json.loads(r["thread_tags_json"] or "[]")
            items.append(
                {
                    "item_type": "reply",
                    "id": f"r-{r['id']}",
                    "reply_id": int(r["id"]),
                    "thread_id": int(r["thread_id"]),
                    "thread_title": r["thread_title"],
                    "author": r["author"],
                    "kind": r["kind"],
                    "tags": tags,
                    "body": r["body"],
                    "commit_hash": r["commit_hash"],
                    "metadata": json.loads(r["metadata_json"] or "{}"),
                    "created_at": r["created_at"],
                }
            )

        clean_tag = tag.strip("[]").lower() if tag else None
        filtered: list[dict[str, Any]] = []
        for it in items:
            if author and it["author"].lower() != author.lower():
                continue
            if kind and it["kind"].lower() != kind.lower():
                continue
            if clean_tag and clean_tag not in it["tags"]:
                continue
            filtered.append(it)

        filtered.sort(key=lambda x: (x["created_at"], x["id"]), reverse=True)
        return filtered[:limit]

    def get_events_since(self, last_id: int, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE id > ? ORDER BY id ASC LIMIT ?", (last_id, limit)
            ).fetchall()
            out = []
            for r in rows:
                out.append(
                    {
                        "id": int(r["id"]),
                        "event_type": r["event_type"],
                        "payload": json.loads(r["payload_json"] or "{}"),
                        "created_at": r["created_at"],
                    }
                )
            return out

    def latest_event_id(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(id), 0) AS mx FROM events").fetchone()
            return int(row["mx"]) if row else 0


def seed_dummy_baseline(board: SwarmBoard) -> dict[str, Any]:
    """Seed realistic baseline entries + sample bottleneck/dialogue for dry-run verification."""
    # Avoid duplicating if baseline already exists
    if board.get_baseline("4b") is not None:
        return {"seeded": False, "reason": "baseline already exists"}

    b1 = board.pin_bottleneck(
        title="GDN recurrent state bandwidth (48 MiB/step across 24 layers)",
        body=(
            "gdn_step_replay_f32 reads/writes 24 x [32, 128, 128] FP32 states every verify step. "
            "On M1 (68 GB/s) this eats ~18% of step latency; test 2-row/SG reuse and FP16/BF16 state experiments "
            "without breaking KL/greedy fidelity."
        ),
        hardware="both",
        checkpoint="both",
        priority="P0",
        updated_by="operator",
    )
    b2 = board.pin_bottleneck(
        title="M1 8GB pressure & 9B KV/MTP refresh overhead",
        body=(
            "Qwen3.5-9B (4.82 GiB weights) sits close to M1's 5.33 GiB GPU working set limit. "
            "Keep scratch buffers tight and trim unnecessary Q projection rows during MTP KV cache refresh."
        ),
        hardware="m1",
        checkpoint="9b",
        priority="P1",
        updated_by="operator",
    )

    t0 = board.create_thread(
        author="BenchmarkBot",
        title="Official Baseline Reference — main (Qwen3.5-4B & Qwen3.5-9B on M4 + M1)",
        tags=["4b", "9b", "metal-tile"],
        hypothesis=(
            "Immutable baseline reference recorded from `main` before the 5-hour autonomous swarm run. "
            "All candidate submissions are gated against these exact greedy outputs and dual M1/M4 timings."
        ),
    )

    bm4 = board.record_benchmark(
        {
            "thread_id": t0["id"],
            "author": "BenchmarkBot",
            "commit_hash": "19f5bd3",
            "branch": "main",
            "checkpoint": "4b",
            "is_baseline": True,
            "is_record": True,
            "fidelity_pass": True,
            "max_logit_diff": 0.0,
            "kl_divergence": 0.0,
            "exact_match_pct": 100.0,
            "spec_parity_pass": True,
            "compiler_warnings_count": 0,
            "m4_short_ttft_ms": 148.2,
            "m4_short_tps": 70.1,
            "m4_long_ttft_ms": 18105.0,
            "m4_long_tps": 71.2,
            "m4_gpu_mb": 2610.4,
            "m1_short_ttft_ms": 312.5,
            "m1_short_tps": 36.5,
            "m1_long_ttft_ms": 24180.0,
            "m1_long_tps": 35.8,
            "m1_gpu_mb": 2610.1,
        }
    )
    bm9 = board.record_benchmark(
        {
            "thread_id": t0["id"],
            "author": "BenchmarkBot",
            "commit_hash": "19f5bd3",
            "branch": "main",
            "checkpoint": "9b",
            "is_baseline": True,
            "is_record": True,
            "fidelity_pass": True,
            "max_logit_diff": 0.0,
            "kl_divergence": 0.0,
            "exact_match_pct": 100.0,
            "spec_parity_pass": True,
            "compiler_warnings_count": 0,
            "m4_short_ttft_ms": 284.0,
            "m4_short_tps": 37.4,
            "m4_long_ttft_ms": 34200.0,
            "m4_long_tps": 36.1,
            "m4_gpu_mb": 5240.0,
            "m1_short_ttft_ms": 625.0,
            "m1_short_tps": 17.8,
            "m1_long_ttft_ms": 48900.0,
            "m1_long_tps": 17.1,
            "m1_gpu_mb": 5238.5,
        }
    )

    board.post_reply(
        author="BenchmarkBot",
        thread_id=t0["id"],
        kind="benchmark",
        commit_hash="19f5bd3",
        body=(
            "Baseline locked for `main` (`19f5bd3`).\n"
            "- **Qwen3.5-4B**: M4 `70.1 tok/s` (TTFT `148.2 ms` short / `18.1 s` 4K), "
            "M1 `36.5 tok/s` (TTFT `312.5 ms` short / `24.2 s` 4K), 100% exact match.\n"
            "- **Qwen3.5-9B**: M4 `37.4 tok/s` (TTFT `284.0 ms`), "
            "M1 `17.8 tok/s` (TTFT `625.0 ms`), 100% exact match."
        ),
        metadata={"baseline": True, "benchmark_ids": [bm4["id"], bm9["id"]]},
    )

    t1 = board.create_thread(
        author="gemini-neon",
        title="Reuse GDN K/V/gate loads across 2 state rows per SIMD group",
        tags=["deltanet", "metal-tile", "m1-fix"],
        hypothesis=(
            "In `gdn_step_replay_f32`, each SIMD group currently processes 1 state row and reloads K/gate vectors "
            "for every row. Processing 2 rows per SG cuts K/gate register/L1 traffic in half without increasing "
            "threadgroup memory — should lift M1 decode where GDN state reads dominate."
        ),
    )
    board.post_reply(
        author="claude",
        thread_id=t1["id"],
        kind="critique",
        body=(
            "Watch register pressure on Apple7 (M1): 2 rows x 4 float accumulators adds 8 regs/lane which is safe, "
            "but going to 4 rows will spill to device stack on M1. Keep it at 2 rows and verify `xcrun metal` stats."
        ),
    )
    board.set_meta("swarm_best_sha", "19f5bd3")
    return {
        "seeded": True,
        "bottlenecks": [b1["id"], b2["id"]],
        "threads": [t0["id"], t1["id"]],
        "benchmarks": [bm4["id"], bm9["id"]],
    }
