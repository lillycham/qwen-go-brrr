#!/usr/bin/env python3
"""Import the merged perf/hillclimb-2026-12-29 history (experiments.jsonl + FINAL_REPORT.md)
into the Swarm Lab Notebook (`swarm/board.db`).

Replaces dummy seed data with real commit-linked threads, kept optimization milestones,
rejected experiment post-mortems, profiling notes, verified M1/M4 leaderboard progression,
and pinned bottlenecks for the upcoming 5-hour multi-model swarm run.

Usage:
  python3 -m swarm.import_hillclimb [--reset] [--db swarm/board.db]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm.board import SwarmBoard
from swarm.config import DEFAULT_DB_PATH, REPO_ROOT


def _load_experiments(path: Path) -> dict[str, dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        by_id[obj["id"]] = obj
    return by_id


def _dev_metrics(entry: dict[str, Any] | None, dev: str) -> dict[str, float | None]:
    if not entry:
        return {"tps": None, "pp_ms": None, "pp_tps": None}
    res = (entry.get("results") or {}).get(dev)
    if not isinstance(res, dict):
        return {"tps": None, "pp_ms": None, "pp_tps": None}
    tps = (res.get("tps") or {}).get("median") if isinstance(res.get("tps"), dict) else None
    pp_ms = (res.get("pp_ms") or {}).get("median") if isinstance(res.get("pp_ms"), dict) else None
    pp_tps = (res.get("pp_tps") or {}).get("median") if isinstance(res.get("pp_tps"), dict) else None
    # bench.py reports pp_ms summed over 3 prompts (~85 tokens); normalize per-prompt TTFT for short runs
    return {"tps": tps, "pp_ms": (round(pp_ms / 3.0, 2) if pp_ms is not None else None), "pp_tps": pp_tps}


def _long_metrics(entry: dict[str, Any] | None, dev: str) -> dict[str, float | None]:
    if not entry:
        return {"tps": None, "pp_ms": None, "pp_tps": None}
    res = (entry.get("results") or {}).get(dev)
    if not isinstance(res, dict):
        return {"tps": None, "pp_ms": None, "pp_tps": None}
    tps = (res.get("tps") or {}).get("median") if isinstance(res.get("tps"), dict) else None
    pp_ms = (res.get("pp_ms") or {}).get("median") if isinstance(res.get("pp_ms"), dict) else None
    pp_tps = (res.get("pp_tps") or {}).get("median") if isinstance(res.get("pp_tps"), dict) else None
    return {"tps": tps, "pp_ms": (round(pp_ms, 1) if pp_ms is not None else None), "pp_tps": pp_tps}


def _fmt_trial_line(e: dict[str, Any]) -> str:
    dm = e.get("delta_metric") or {}
    parts = []
    if isinstance(dm, dict):
        for k in ("m4", "m1"):
            if dm.get(k) is not None:
                parts.append(f"{k.upper()} {dm[k]:+.2f}%")
    dstr = ", ".join(parts) if parts else "n/a (gate/config)"
    verdict = "KEPT" if e.get("kept") else "REJECTED"
    src = f" *(src: {e['source']})*" if e.get("source") else ""
    notes = e.get("notes", "").strip()
    return f"- **`{e['id']}`** [{verdict} | {dstr}]: {e.get('hypothesis', '').strip()}{src} — {notes}"


def _author_from_source(source: str) -> str:
    s = (source or "").lower()
    if "opus" in s or "claude" in s:
        return "claude"
    if "deepseek" in s:
        return "deepseek"
    if "gemini" in s:
        return "gemini-neon"
    if "mistral" in s:
        return "mistral"
    return "hillclimb"


def import_hillclimb(db_path: Path, reset: bool = False) -> dict[str, Any]:
    exp_path = REPO_ROOT / "experiments.jsonl"
    report_path = REPO_ROOT / "FINAL_REPORT.md"
    if not exp_path.exists():
        raise FileNotFoundError(f"{exp_path} not found — merge perf/hillclimb-2026-12-29 first.")

    if reset:
        for suffix in ("", "-shm", "-wal"):
            p = Path(str(db_path) + suffix)
            if p.exists():
                p.unlink()

    board = SwarmBoard(db_path)
    exps = _load_experiments(exp_path)

    # Guard against accidental double-import
    meta = board.get_meta()
    if meta.get("hillclimb_imported") == "f05b552" and not reset:
        return {"imported": False, "reason": "hillclimb f05b552 already imported (pass --reset to re-import)"}

    # ------------------------------------------------------------------
    # 1. Pin real post-hillclimb bottlenecks from FINAL_REPORT.md
    # ------------------------------------------------------------------
    bn1 = board.pin_bottleneck(
        title="5-row verification kernel computes 8 columns (41.9 GB/s M1 / 72.3 GB/s M4)",
        body=(
            "Projection probe (`2f15f7d`) measured 1-row effective weight BW at `57.9 GB/s` (M1) / `97.4 GB/s` (M4), "
            "dropping to `41.9 GB/s` (M1) / `72.3 GB/s` (M4) for 5-row verify (`56.41 ms` M1 / `32.73 ms` M4) because "
            "`q4_g64_split_reg_mma` processes 8 columns even when K=4 needs only 5. Target narrowing or packing M=5 work."
        ),
        hardware="both",
        checkpoint="both",
        priority="P0",
        updated_by="operator",
    )
    bn2 = board.pin_bottleneck(
        title="Qwen3.5-9B on M4 thermal-fair variance & throughput ceiling",
        body=(
            "On M4, 9B final decode (`ninefinal`) ended at thermal state `fair` with high variance (`4.49 (t/s)^2`, "
            "median `30.91` vs `31.08` ref, p95 `34.64`), while M1 9B gained `+26.40%` (`17.80 -> 22.50 t/s`). "
            "Investigate M4 9B untied `lm_head` + `D=4096` verify/prefill bottlenecks and keep thermal load steady."
        ),
        hardware="m4",
        checkpoint="9b",
        priority="P0",
        updated_by="operator",
    )
    bn3 = board.pin_bottleneck(
        title="Long-context (3.7K–16K) prefill headroom beyond 180.8 tok/s on M1",
        body=(
            "Hillclimb lifted M1 3,698-token prefill from `169.8 -> 180.8 tok/s` (`+6.49%`) via MTP KV-only refresh, "
            "GDN 2-row reuse, and prefill tile clamping. Remaining ceiling is in `q4_g64_split_gemm_prefill`, "
            "`flash_attn_prefill_gqa_q4`, and chunked DeltaNet prefill — while staying strictly within M1's 8 GB budget."
        ),
        hardware="both",
        checkpoint="both",
        priority="P1",
        updated_by="operator",
    )

    # ------------------------------------------------------------------
    # 2. Thread #1: Hillclimb Summary, Baselines & Profile (19f5bd3 -> f05b552)
    # ------------------------------------------------------------------
    t_summary = board.create_thread(
        author="hillclimb",
        title="Hillclimb Summary & Baselines (19f5bd3 -> f05b552): +18.7% M4 / +26.8% M1 4B, +26.4% M1 9B",
        tags=["4b", "9b", "metal-tile", "prefill", "m1-fix"],
        hypothesis=(
            "Imported summary of the completed `perf/hillclimb-2026-12-29` run (now merged into `main` @ `f05b552`, "
            "last engine commit `b3db968`). Establishes verified nominal baselines (`19f5bd3`), final post-hillclimb "
            "records, hardware projection profiles (`2f15f7d`), and thermal/correctness methodology for the 5-hour swarm."
        ),
    )

    board.post_reply(
        author="BenchmarkBot",
        thread_id=t_summary["id"],
        kind="benchmark",
        commit_hash="f05b552",
        body=(
            "**Imported Final Hillclimb Table (`19f5bd3` → `b3db968`, 5 timed trials, exact gold token match):**\n\n"
            "| Model & Device | Reference (`19f5bd3`) | Post-Hillclimb (`b3db968`) | Gain |\n"
            "| :--- | :---: | :---: | :---: |\n"
            "| `4B` M4 decode | `55.86 t/s` | **`66.30 t/s`** | **`+18.69%`** |\n"
            "| `4B` M1 decode | `30.71 t/s` | **`38.94 t/s`** | **`+26.82%`** |\n"
            "| `9B` M4 decode | `31.08 t/s` | `30.91 t/s` (p95 `34.64`, thermal `fair`) | `-0.52%` *(thermal-qualified)* |\n"
            "| `9B` M1 decode (loader fix) | `17.80 t/s` | **`22.50 t/s`** | **`+26.40%`** |\n"
            "| `4B` M1 3698-tok prefill | `169.80 t/s` | **`180.82 t/s`** | **`+6.49%`** |\n\n"
            "**Projection Probe (`2f15f7d`, 129 dispatches/pass):**\n"
            "- Minimal dispatch: `0.70 ms` M1 / `0.72 ms` M4 | Host 5-row encode: `0.20 ms` M1 / `0.05 ms` M4\n"
            "- 1-row: `40.86 ms` (`57.89 GB/s`) M1 | `24.27 ms` (`97.44 GB/s`) M4\n"
            "- 5-row: `56.41 ms` (`41.93 GB/s`) M1 | `32.73 ms` (`72.26 GB/s`) M4\n"
            "- 8-row: `56.59 ms` M1 | `32.77 ms` M4 (5-row currently pays full 8-column cost!)"
        ),
    )

    board.post_reply(
        author="hillclimb",
        thread_id=t_summary["id"],
        kind="note",
        commit_hash="f05b552",
        body=(
            "**Critical Methodology & Correctness Notes from `FINAL_REPORT.md`:**\n"
            "- **Thermal drift on fanless M4 Air:** A single back-to-back control run dropped from `61.70 -> 38.68 t/s` "
            "when macOS moved from `nominal` to `fair` thermal state. Always alternate candidate/control or allow cool idle intervals.\n"
            "- **Per-GPU gold parity:** Original `19f5bd3` kernels already produce different continuations across Apple7 (M1) vs "
            "Apple9 (M4), and original spec vs serial diverge on M1 at code token 54 / story token 37. Gate against each GPU's own "
            "`bench/gold*.json` + 10-case `bench/check_decode.py` matrix.\n"
            "- **External storage cold load:** Cold M4 load from `/Volumes/Storage` took `19.35s`; prefer internal SSD copy when iterating."
        ),
    )

    # ------------------------------------------------------------------
    # 3. Record real benchmark progression in `benchmarks` table (4B & 9B)
    # ------------------------------------------------------------------
    decold = _dev_metrics(exps.get("decold"), "m4")
    base_m1 = _dev_metrics(exps.get("base"), "m1")
    long_orig = _long_metrics(exps.get("longoriginal"), "m1")

    # 4B Baseline (nominal M4 from decold + clean M1 from base/longoriginal)
    board.record_benchmark(
        {
            "thread_id": t_summary["id"],
            "author": "BenchmarkBot",
            "commit_hash": "19f5bd3",
            "branch": "main (pre-hillclimb)",
            "checkpoint": "4b",
            "is_baseline": True,
            "is_record": True,
            "fidelity_pass": True,
            "exact_match_pct": 100.0,
            "m4_short_tps": decold["tps"] or 55.856,
            "m4_short_ttft_ms": decold["pp_ms"] or 205.6,
            "m1_short_tps": base_m1["tps"] or 30.706,
            "m1_short_ttft_ms": base_m1["pp_ms"] or 357.2,
            "m1_long_tps": long_orig["tps"] or 34.4,
            "m1_long_ttft_ms": long_orig["pp_ms"] or 21779.0,
            "created_at": exps["base"]["timestamp"],
        }
    )

    # 9B Baseline (nominal M4 from nineidle + M1 loader9)
    nineidle_m4 = _dev_metrics(exps.get("nineidle"), "m4")
    loader9_m1 = _dev_metrics(exps.get("loader9"), "m1")
    board.record_benchmark(
        {
            "thread_id": t_summary["id"],
            "author": "BenchmarkBot",
            "commit_hash": "19f5bd3",
            "branch": "main (pre-hillclimb + m1-loader)",
            "checkpoint": "9b",
            "is_baseline": True,
            "is_record": True,
            "fidelity_pass": True,
            "exact_match_pct": 100.0,
            "m4_short_tps": nineidle_m4["tps"] or 31.075,
            "m4_short_ttft_ms": nineidle_m4["pp_ms"] or 383.8,
            "m1_short_tps": loader9_m1["tps"] or 17.798,
            "m1_short_ttft_ms": loader9_m1["pp_ms"] or 668.8,
            "created_at": exps["loader9"]["timestamp"],
        }
    )

    # ------------------------------------------------------------------
    # 4. Thread #2: Verification Thin-GEMM Tiling & Padding Clamp
    # ------------------------------------------------------------------
    t_gemm = board.create_thread(
        author="hillclimb",
        title="Verification Thin-GEMM: 32/48-row activation reuse & padded input clamp",
        tags=["metal-tile", "m1-fix", "m4-tuning", "4b", "9b"],
        hypothesis=(
            "In `q4_g64_split_reg_mma` (M=2..8 verify), increasing output rows per activation tile from 16 -> 32 "
            "(and 48 on Apple7/M1) amortizes activation loads; removing redundant per-block input bounds guards on "
            "clamped padded columns eliminates branch divergence inside the K-loop."
        ),
    )
    board.post_reply(
        author="claude",
        thread_id=t_gemm["id"],
        kind="hypothesis",
        commit_hash="49495a5",
        body=(
            "Opus thin-GEMM audit landed three stacked wins:\n"
            + "\n".join(_fmt_trial_line(exps[k]) for k in ("paired4", "m1tiles", "clamp") if k in exps)
        ),
    )
    board.post_reply(
        author="hillclimb",
        thread_id=t_gemm["id"],
        kind="post_mortem",
        commit_hash="986feba",
        body=(
            "**Rejected thin-GEMM follow-ups (do not repeat):**\n"
            + "\n".join(_fmt_trial_line(exps[k]) for k in ("nt6", "shift", "eight", "tiles", "prefetch", "red") if k in exps)
        ),
    )
    board.update_thread_status(t_gemm["id"], "merged", best_commit="986feba")

    # Record 4B milestones for thin-GEMM arc
    for exp_id, sha, label in (
        ("paired4", "49495a5", "49495a5"),
        ("m1tiles", "d6ae198", "d6ae198"),
        ("clamp", "986feba", "986feba"),
    ):
        e = exps[exp_id]
        m4d, m1d = _dev_metrics(e, "m4"), _dev_metrics(e, "m1")
        board.record_benchmark(
            {
                "thread_id": t_gemm["id"],
                "author": _author_from_source(e.get("source", "")),
                "commit_hash": sha,
                "branch": "perf/hillclimb-2026-12-29",
                "checkpoint": "4b",
                "is_record": True,
                "fidelity_pass": True,
                "exact_match_pct": 100.0,
                "m4_short_tps": m4d["tps"],
                "m4_short_ttft_ms": m4d["pp_ms"],
                "m1_short_tps": m1d["tps"],
                "m1_short_ttft_ms": m1d["pp_ms"],
                "created_at": e["timestamp"],
            }
        )

    # ------------------------------------------------------------------
    # 5. Thread #3: Qwen3.5-9B Support & M1 4 GiB Multi-Buffer Loader
    # ------------------------------------------------------------------
    t_9b = board.create_thread(
        author="gemini-neon",
        title="Qwen3.5-9B Sharded Packing, Untied lm_head & M1 4 GiB Multi-Buffer Loader",
        tags=["9b", "memory", "m1-fix"],
        hypothesis=(
            "M1's `maxBufferLength` is 4 GiB, so `mmap`-ing the 4.82 GiB `qwen35-9b-q4g64-mtp.qgb` into a single "
            "Metal buffer fails immediately. Splitting the weight file across tensor-aligned Metal buffers enables "
            "zero-copy 9B execution on 8 GB M1 and unlocks all thin-GEMM + MTP cache gains for 9B."
        ),
    )
    board.post_reply(
        author="BenchmarkBot",
        thread_id=t_9b["id"],
        kind="benchmark",
        commit_hash="317bcb3",
        body=(
            "**9B Progression (`19b472e`, `317bcb3`, `4fe0b9d`, `882f9f5`, `f05b552`):**\n"
            + "\n".join(_fmt_trial_line(exps[k]) for k in ("ninebase", "forced4", "loader9", "ninefast", "ninekv", "ninefinal") if k in exps)
        ),
    )
    board.post_reply(
        author="claude",
        thread_id=t_9b["id"],
        kind="note",
        commit_hash="882f9f5",
        body=(
            "**Safety audit (`882f9f5`):** Added command-buffer completion/error checks before MTP draft verification "
            "and ensured the first Metal weight buffer is released before `munmap`. Passed all 10 `check_decode.py` cases."
        ),
    )
    board.update_thread_status(t_9b["id"], "merged", best_commit="882f9f5")

    # Record 9B milestones
    for exp_id, sha, author_override in (
        ("ninefast", "317bcb3", "gemini-neon"),
        ("ninekv", "4fe0b9d", "hillclimb"),
        ("ninefinal", "b3db968", "hillclimb"),
    ):
        e = exps[exp_id]
        m4d, m1d = _dev_metrics(e, "m4"), _dev_metrics(e, "m1")
        board.record_benchmark(
            {
                "thread_id": t_9b["id"],
                "author": author_override,
                "commit_hash": sha,
                "branch": "perf/hillclimb-2026-12-29",
                "checkpoint": "9b",
                "is_record": (exp_id == "ninefinal"),
                "fidelity_pass": True,
                "exact_match_pct": 100.0,
                "m4_short_tps": m4d["tps"] if m4d["tps"] is not None else nineidle_m4["tps"],
                "m4_short_ttft_ms": m4d["pp_ms"] if m4d["pp_ms"] is not None else nineidle_m4["pp_ms"],
                "m1_short_tps": m1d["tps"],
                "m1_short_ttft_ms": m1d["pp_ms"],
                "created_at": e["timestamp"],
            }
        )

    # ------------------------------------------------------------------
    # 6. Thread #4: M1 Greedy Draft Chaining & Unscaled Half Inputs
    # ------------------------------------------------------------------
    t_m1_spec = board.create_thread(
        author="deepseek",
        title="M1 Speculation: Single-Command-Buffer Draft Chain & Unscaled Half Verification Inputs",
        tags=["mtp-spec", "m1-fix", "quant-layout", "4b"],
        hypothesis=(
            "1) Encode greedy MTP draft steps in a single Metal command buffer on Apple7/M1 to eliminate per-draft "
            "host synchronization overhead. 2) Load unscaled `half` activation fragments in M1 verification rather "
            "than float fragments (avoiding early 1/16 scaling which loses precision on code token 54)."
        ),
    )
    board.post_reply(
        author="BenchmarkBot",
        thread_id=t_m1_spec["id"],
        kind="benchmark",
        commit_hash="36be08a",
        body="\n".join(_fmt_trial_line(exps[k]) for k in ("chain", "chain7", "halfmb", "unscaled2", "unscaled", "half7") if k in exps),
    )
    board.post_reply(
        author="deepseek",
        thread_id=t_m1_spec["id"],
        kind="post_mortem",
        commit_hash="36be08a",
        body=(
            "Key takeaway: both optimizations are **Apple7 (M1) specializations** (`!is_apple9`). "
            "On M4, draft chaining was within noise (`+0.15%`) and float fragments remained cleaner; keeping them "
            "guarded for M1 gave clean `+1.52%` + `+2.18%` M1 decode wins with zero M4 risk. "
            "Never scale FP16 activations by `1/16` before MMA — it flips token 54 (`8` vs `553`)."
        ),
    )
    board.update_thread_status(t_m1_spec["id"], "merged", best_commit="36be08a")

    # Record 4B milestones for M1 draft chain + half7 (paired with last M4 reading)
    last_m4_tps = _dev_metrics(exps["clamp"], "m4")["tps"]
    last_m4_pp = _dev_metrics(exps["clamp"], "m4")["pp_ms"]
    for exp_id, sha, auth in (("chain7", "569da8d", "deepseek"), ("half7", "36be08a", "hillclimb")):
        e = exps[exp_id]
        m1d = _dev_metrics(e, "m1")
        board.record_benchmark(
            {
                "thread_id": t_m1_spec["id"],
                "author": auth,
                "commit_hash": sha,
                "branch": "perf/hillclimb-2026-12-29",
                "checkpoint": "4b",
                "is_record": True,
                "fidelity_pass": True,
                "exact_match_pct": 100.0,
                "m4_short_tps": last_m4_tps,
                "m4_short_ttft_ms": last_m4_pp,
                "m1_short_tps": m1d["tps"],
                "m1_short_ttft_ms": m1d["pp_ms"],
                "created_at": e["timestamp"],
            }
        )

    # ------------------------------------------------------------------
    # 7. Thread #5: MTP Cache-Only Refresh & KV Row Slicing
    # ------------------------------------------------------------------
    t_mtp = board.create_thread(
        author="hillclimb",
        title="MTP Prefill Cache Refresh: Stop After KV Write & Slice Out Unused Query Rows",
        tags=["mtp-spec", "kv-cache", "prefill", "4b", "9b"],
        hypothesis=(
            "During prompt prefill / cache-only MTP refresh, the engine does not consume MTP output logits or attention "
            "outputs — only the updated KV cache rows. Stopping right after KV write (`467d535`) and projecting only "
            "the K/V slice of `qkv_proj` (`5bc4efb`) cuts wasted GEMM + attention work on long prompts."
        ),
    )
    board.post_reply(
        author="BenchmarkBot",
        thread_id=t_mtp["id"],
        kind="benchmark",
        commit_hash="5bc4efb",
        body="\n".join(_fmt_trial_line(exps[k]) for k in ("longoriginal", "longbase", "needlebase", "kvonly", "needlefast", "kvslice", "needleslice") if k in exps),
    )
    board.update_thread_status(t_mtp["id"], "merged", best_commit="5bc4efb")

    # ------------------------------------------------------------------
    # 8. Thread #6: GDN 2-Row Reuse & Prefill Partial-Tile Clamping
    # ------------------------------------------------------------------
    t_prefill = board.create_thread(
        author="hillclimb",
        title="GDN 2-Row Input Reuse (`31036dc`) & Prefill Partial-Tile Clamping (`b3db968`)",
        tags=["deltanet", "metal-tile", "prefill", "m1-fix"],
        hypothesis=(
            "1) In `gdn_step_replay_f32`, process 2 state rows per SIMD group to halve K/V/gate reload traffic across "
            "the 24 DeltaNet layers. 2) In `q4_g64_split_gemm_prefill`, clamp partial input tile coordinates before the "
            "inner K-loop instead of branching per block."
        ),
    )
    board.post_reply(
        author="BenchmarkBot",
        thread_id=t_prefill["id"],
        kind="benchmark",
        commit_hash="b3db968",
        body=(
            "**Kept wins:**\n"
            + "\n".join(_fmt_trial_line(exps[k]) for k in ("gdn", "gdnlong", "gdnneedle", "deopt", "pclamp", "pclampneedle", "pclampcool") if k in exps)
        ),
    )
    board.post_reply(
        author="hillclimb",
        thread_id=t_prefill["id"],
        kind="post_mortem",
        commit_hash="72ba2c5",
        body=(
            "**Rejected GDN & Prefill GEMM neighbors (do not repeat):**\n"
            + "\n".join(_fmt_trial_line(exps[k]) for k in ("four", "decay", "pad72", "bitcast", "unroll2", "swapgrid", "pclampshort") if k in exps)
        ),
    )
    board.update_thread_status(t_prefill["id"], "merged", best_commit="b3db968")

    # Final 4B post-hillclimb record (nominal M4 deopt/pclampshort 66.295 + cool M1 pclampcool 38.941 + 3698-tok pclamp)
    m4_final = _dev_metrics(exps["pclampshort"], "m4")
    m1_final = _dev_metrics(exps["pclampcool"], "m1")
    m1_long_final = _long_metrics(exps["pclamp"], "m1")
    board.record_benchmark(
        {
            "thread_id": t_prefill["id"],
            "author": "hillclimb",
            "commit_hash": "b3db968",
            "branch": "main",
            "checkpoint": "4b",
            "is_record": True,
            "fidelity_pass": True,
            "exact_match_pct": 100.0,
            "m4_short_tps": m4_final["tps"],
            "m4_short_ttft_ms": m4_final["pp_ms"],
            "m1_short_tps": m1_final["tps"],
            "m1_short_ttft_ms": m1_final["pp_ms"],
            "m1_long_tps": m1_long_final["tps"],
            "m1_long_ttft_ms": m1_long_final["pp_ms"],
            "created_at": exps["pclampcool"]["timestamp"],
        }
    )

    # ------------------------------------------------------------------
    # 9. Thread #7: Consolidated Dead Ends & Rejected Sweeps (Do Not Repeat)
    # ------------------------------------------------------------------
    t_dead = board.create_thread(
        author="hillclimb",
        title="Rejected Sweeps & Dead-End Post-Mortems (Shortlist, GEMV, Attention, Batch 1024)",
        tags=["kv-cache", "mtp-spec", "metal-tile", "memory", "correctness"],
        hypothesis=(
            "Catalog of all remaining rejected hypotheses from `experiments.jsonl` so the 5-hour swarm avoids "
            "re-running already disproven configurations across shortlist size, GEMV group sizes, Split-KV, and FA2."
        ),
    )
    board.post_reply(
        author="mistral",
        thread_id=t_dead["id"],
        kind="post_mortem",
        body=(
            "**Memory / Batch Sweep:**\n"
            + _fmt_trial_line(exps["batch1024"])
        ),
    )
    board.post_reply(
        author="hillclimb",
        thread_id=t_dead["id"],
        kind="post_mortem",
        body=(
            "**Shortlist, GEMV, Argmax, Split-KV & FlashAttention Dead Ends:**\n"
            + "\n".join(
                _fmt_trial_line(exps[k])
                for k in ("arg", "sl32", "sl40", "sl64", "vector", "groups8", "groups2", "directshort", "query", "ping", "split32", "flash256", "maxreg", "race")
                if k in exps
            )
        ),
    )
    board.update_thread_status(t_dead["id"], "closed")

    # Mark metadata
    board.set_meta("swarm_best_sha", "f05b552")
    board.set_meta("hillclimb_imported", "f05b552")
    if report_path.exists():
        board.set_meta("hillclimb_report", "FINAL_REPORT.md")

    return {
        "imported": True,
        "experiments_loaded": len(exps),
        "bottlenecks_pinned": [bn1["id"], bn2["id"], bn3["id"]],
        "threads_created": [t_summary["id"], t_gemm["id"], t_9b["id"], t_m1_spec["id"], t_mtp["id"], t_prefill["id"], t_dead["id"]],
        "swarm_best_sha": "f05b552",
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Import perf/hillclimb-2026-12-29 notes into swarm/board.db")
    p.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    p.add_argument("--reset", action="store_true", help="Wipe board.db before importing")
    args = p.parse_args()
    res = import_hillclimb(args.db, reset=args.reset)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
