#!/usr/bin/env python3
"""Deterministic Verifier & Dual M1/M4 Benchmark Runner (`BenchmarkBot`).

Single-writer daemon that:
  1. Claims `submit_candidate` jobs sequentially from `board.db` (strict GPU locking on M4 + M1).
  2. Checks out the candidate commit into an isolated verifier worktree (`worktrees/_verifier`).
  3. Compiles `qgb_engine` + validates Metal shader warnings cleanly.
  4. Runs fidelity gate (spec-parity, multi-regime matrix, baseline exact token match, optional KL/max_logit_diff).
  5. Runs warmup + steady-state short & long-context benchmarks on M4 (local) and M1 (SSH).
  6. Posts automated `BenchmarkBot` telemetry reply directly into the agent's thread.
  7. Fast-forwards / updates `swarm-best` and broadcasts `[NEW RECORD]` if candidate improves
     the Pareto frontier or combined M1+M4 score without regressing either device below baseline.

Usage:
  python3 -m swarm.runner --record-baseline [--devices m4,m1] [--checkpoints 4b,9b]
  python3 -m swarm.runner --daemon [--devices m4,m1] [--poll-interval 5]
  python3 -m swarm.runner --once [--devices m4,m1]
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm.board import SwarmBoard, compute_combined_score
from swarm.config import (
    DEFAULT_CONFIG_PATH,
    SWARM_DIR,
    CheckpointSpec,
    SwarmConfig,
    ensure_prompts_files,
    load_config,
)

STOP_REQUESTED = False


def _handle_signal(_signum: int, _frame: Any) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def _run(cmd: list[str], cwd: Path | None = None, timeout: int = 300, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True, timeout=timeout, check=check)


@contextlib.contextmanager
def file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as fp:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        try:
            fp.seek(0)
            fp.truncate()
            fp.write(f"{os.getpid()}\n")
            fp.flush()
            yield
        finally:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def remote_m1_gpu_lock(m1_host: str, lock_dir: str = "/tmp/qgb_swarm_m1_gpu.lock", wait_s: int = 300) -> Iterator[None]:
    """Acquire an atomic mkdir lock on the remote M1 host so concurrent M1 GPU runs cannot collide."""
    deadline = time.time() + wait_s
    acquired = False
    while time.time() < deadline:
        res = _run(
            [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=5",
                m1_host,
                f"if mkdir {lock_dir} 2>/dev/null; then echo $$ > {lock_dir}/pid; echo OK; else echo BUSY; fi",
            ],
            timeout=15,
        )
        if res.returncode == 0 and "OK" in res.stdout:
            acquired = True
            break
        if res.returncode != 0:
            raise RuntimeError(f"SSH connection to M1 host {m1_host} failed: {res.stderr.strip()}")
        time.sleep(2.0)
    if not acquired:
        raise TimeoutError(f"Timed out waiting for remote M1 GPU lock on {m1_host}")
    try:
        yield
    finally:
        _run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", m1_host, f"rm -rf {lock_dir}"],
            timeout=15,
        )


def ensure_verifier_worktree(cfg: SwarmConfig, commit_ref: str) -> Path:
    wt = cfg.worktrees_dir / "_verifier"
    cfg.worktrees_dir.mkdir(parents=True, exist_ok=True)
    if not wt.exists():
        res = _run(
            ["git", "-C", str(cfg.repo_root), "worktree", "add", "--detach", str(wt), commit_ref],
            timeout=60,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Failed creating verifier worktree: {res.stderr}")
    else:
        _run(["git", "-C", str(wt), "reset", "--hard"], timeout=30)
        _run(["git", "-C", str(wt), "clean", "-fd"], timeout=30)
        res = _run(["git", "-C", str(wt), "checkout", "--detach", commit_ref], timeout=30)
        if res.returncode != 0:
            raise RuntimeError(f"Failed checking out {commit_ref} in verifier worktree: {res.stderr}")
    return wt


def build_candidate(worktree: Path) -> tuple[bool, Path, list[str], str]:
    """Compile qgb_engine and check Metal shader warnings in isolated worktree."""
    out_dir = worktree / "build" / "verifier"
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = out_dir / "qgb_engine"

    sdk_res = _run(["xcrun", "--show-sdk-path"], timeout=15)
    sdkroot = sdk_res.stdout.strip() if sdk_res.returncode == 0 else ""

    cmd = [
        "/usr/bin/clang++",
        "-O3",
        "-std=c++20",
        "-fobjc-arc",
        "-Wall",
        "-Wextra",
        f"-I{worktree / 'engine' / 'include'}",
        str(worktree / "engine" / "src" / "qgb_engine.mm"),
        "-framework", "Metal",
        "-framework", "Foundation",
        "-o", str(binary),
    ]
    if sdkroot:
        cmd.insert(1, sdkroot)
        cmd.insert(1, "-isysroot")

    build_res = _run(cmd, cwd=worktree, timeout=180)
    warnings: list[str] = []
    for line in (build_res.stderr + "\n" + build_res.stdout).splitlines():
        if "warning:" in line:
            warnings.append(line.strip())

    if build_res.returncode != 0:
        return False, binary, warnings, (build_res.stderr or build_res.stdout)[-2000:]

    # Also compile-check Metal shader via xcrun metal (fast syntax + warning + register check)
    shader = worktree / "engine" / "shaders" / "qwen35.metal"
    air_out = out_dir / "qwen35.air"
    m_res = _run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", str(shader), "-o", str(air_out)],
        cwd=worktree,
        timeout=120,
    )
    for line in (m_res.stderr + "\n" + m_res.stdout).splitlines():
        if "warning:" in line:
            warnings.append("[metal] " + line.strip())
    if m_res.returncode != 0:
        # Only fail if metal tool itself exists and rejected the shader
        if "unable to find utility" not in m_res.stderr:
            return False, binary, warnings, "[metal compile error]\n" + (m_res.stderr or m_res.stdout)[-2000:]

    return True, binary, warnings, ""


def run_on_m4(
    cfg: SwarmConfig,
    binary: Path,
    shader: Path,
    ckpt: CheckpointSpec,
    short_prompts: Path,
    long_prompts: Path,
    record_gold: bool,
    skip_long: bool,
    logit_probe_cmd: str,
) -> dict[str, Any]:
    model_path = ckpt.resolve_local()
    if model_path is None:
        return {"skipped": True, "reason": f"Local {ckpt.key} checkpoint not found"}

    gold_path = cfg.gold_dir / f"{ckpt.key}_m4.json"
    worker = SWARM_DIR / "device_bench.py"
    cmd = [
        sys.executable,
        str(worker),
        "--binary", str(binary),
        "--shader", str(shader),
        "--model", str(model_path),
        "--short-prompts", str(short_prompts),
        "--long-prompts", str(long_prompts),
        "--gold", str(gold_path),
        "--warmups", str(cfg.warmups),
        "--trials", str(cfg.trials),
        "--draft", str(cfg.draft_k),
        "--shortlist", str(cfg.shortlist),
        "--short-gen", str(cfg.short_gen_tokens),
        "--long-gen", str(cfg.long_gen_tokens),
        "--max-seq-short", str(ckpt.max_seq_short),
        "--max-seq-long", str(ckpt.max_seq_long),
        "--gpu-budget-mb", str(ckpt.m4_gpu_budget_mb),
        "--max-logit-diff", str(cfg.max_logit_diff),
        "--max-kl-div", str(cfg.max_kl_div),
    ]
    if record_gold:
        cmd.append("--record-gold")
    if skip_long:
        cmd.append("--skip-long")
    if logit_probe_cmd:
        cmd.extend(["--logit-probe-cmd", logit_probe_cmd])

    with file_lock(cfg.locks_dir / "m4_gpu.lock"):
        res = _run(cmd, cwd=cfg.repo_root, timeout=900)
    if res.returncode != 0:
        return {"error": f"M4 worker failed (rc={res.returncode}): {(res.stderr or res.stdout)[-1000:]}"}
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


def run_on_m1(
    cfg: SwarmConfig,
    binary: Path,
    shader: Path,
    ckpt: CheckpointSpec,
    short_prompts: Path,
    long_prompts: Path,
    record_gold: bool,
    skip_long: bool,
) -> dict[str, Any]:
    if not cfg.m1_host or cfg.m1_host.lower() in ("none", "off", "disabled"):
        return {"skipped": True, "reason": "M1 disabled"}

    remote_dir = cfg.m1_remote_dir
    worker = SWARM_DIR / "device_bench.py"
    gold_local = cfg.gold_dir / f"{ckpt.key}_m1.json"

    with remote_m1_gpu_lock(cfg.m1_host):
        # Ensure remote dirs & verify model exists on M1
        prep = _run(
            [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", cfg.m1_host,
                f"mkdir -p ~/{remote_dir}/gold ~/{remote_dir}/prompts && "
                f"test -f {ckpt.remote_m1_path} && echo MODEL_OK || echo MODEL_MISSING",
            ],
            timeout=20,
        )
        if prep.returncode != 0:
            return {"error": f"SSH prep failed on M1: {prep.stderr.strip()}"}
        if "MODEL_MISSING" in prep.stdout:
            return {"skipped": True, "reason": f"Remote M1 model missing: {ckpt.remote_m1_path}"}

        # Copy candidate binary, shader, prompts, worker, and gold reference
        files_to_copy = [
            (binary, f"{cfg.m1_host}:~/{remote_dir}/qgb_engine"),
            (shader, f"{cfg.m1_host}:~/{remote_dir}/qwen35.metal"),
            (worker, f"{cfg.m1_host}:~/{remote_dir}/device_bench.py"),
            (short_prompts, f"{cfg.m1_host}:~/{remote_dir}/prompts/short_prompts.json"),
            (long_prompts, f"{cfg.m1_host}:~/{remote_dir}/prompts/long_prompt_4k.json"),
        ]
        if not record_gold and gold_local.exists():
            files_to_copy.append((gold_local, f"{cfg.m1_host}:~/{remote_dir}/gold/{ckpt.key}_m1.json"))

        for src, dst in files_to_copy:
            cp = _run(["scp", "-q", "-o", "BatchMode=yes", str(src), dst], timeout=60)
            if cp.returncode != 0:
                return {"error": f"scp {src.name} to M1 failed: {cp.stderr.strip()}"}

        remote_flags = [
            f"--binary ~/{remote_dir}/qgb_engine",
            f"--shader ~/{remote_dir}/qwen35.metal",
            f"--model {ckpt.remote_m1_path}",
            f"--short-prompts ~/{remote_dir}/prompts/short_prompts.json",
            f"--long-prompts ~/{remote_dir}/prompts/long_prompt_4k.json",
            f"--gold ~/{remote_dir}/gold/{ckpt.key}_m1.json",
            f"--warmups {cfg.warmups}",
            f"--trials {cfg.trials}",
            f"--draft {cfg.draft_k}",
            f"--shortlist {cfg.shortlist}",
            f"--short-gen {cfg.short_gen_tokens}",
            f"--long-gen {cfg.long_gen_tokens}",
            f"--max-seq-short {ckpt.max_seq_short}",
            f"--max-seq-long {ckpt.max_seq_long}",
            f"--gpu-budget-mb {ckpt.m1_gpu_budget_mb}",
        ]
        if record_gold:
            remote_flags.append("--record-gold")
        if skip_long:
            remote_flags.append("--skip-long")

        remote_cmd = f"chmod +x ~/{remote_dir}/qgb_engine && {cfg.m1_python_cmd} ~/{remote_dir}/device_bench.py " + " ".join(remote_flags)
        res = _run(["ssh", "-o", "BatchMode=yes", cfg.m1_host, remote_cmd], timeout=1200)
        if res.returncode != 0:
            return {"error": f"M1 worker failed (rc={res.returncode}): {(res.stderr or res.stdout)[-1000:]}"}

        if record_gold:
            gold_local.parent.mkdir(parents=True, exist_ok=True)
            _run(["scp", "-q", "-o", "BatchMode=yes", f"{cfg.m1_host}:~/{remote_dir}/gold/{ckpt.key}_m1.json", str(gold_local)], timeout=30)

        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        return json.loads(lines[-1])


def _extract_bm_fields(
    m4: dict[str, Any] | None,
    m1: dict[str, Any] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fid_checks: list[bool] = []
    spec_checks: list[bool] = []
    exact_vals: list[float] = []
    logit_diffs: list[float] = []
    kl_vals: list[float] = []

    for prefix, d in (("m4", m4), ("m1", m1)):
        if not d or d.get("skipped"):
            continue
        if d.get("error"):
            fid_checks.append(False)
            continue
        fid_checks.append(bool(d.get("fidelity_pass")))
        if d.get("spec_parity") is not None:
            spec_checks.append(bool(d["spec_parity"].get("pass")))
        if d.get("exact_match_pct") is not None:
            exact_vals.append(float(d["exact_match_pct"]))
        if d.get("max_logit_diff") is not None:
            logit_diffs.append(float(d["max_logit_diff"]))
        if d.get("kl_divergence") is not None:
            kl_vals.append(float(d["kl_divergence"]))

        short = d.get("short") or {}
        lng = d.get("long") or {}
        out[f"{prefix}_short_ttft_ms"] = (short.get("ttft_ms") or {}).get("median")
        out[f"{prefix}_short_tps"] = (short.get("gen_tps") or {}).get("median")
        out[f"{prefix}_long_ttft_ms"] = (lng.get("ttft_ms") or {}).get("median")
        out[f"{prefix}_long_tps"] = (lng.get("gen_tps") or {}).get("median")
        out[f"{prefix}_gpu_mb"] = d.get("gpu_mb")

    out["fidelity_pass"] = bool(fid_checks) and all(fid_checks)
    out["spec_parity_pass"] = (all(spec_checks) if spec_checks else None)
    out["exact_match_pct"] = min(exact_vals) if exact_vals else None
    out["max_logit_diff"] = max(logit_diffs) if logit_diffs else None
    out["kl_divergence"] = max(kl_vals) if kl_vals else None
    return out


def should_promote(
    board: SwarmBoard,
    cfg: SwarmConfig,
    bm_row: dict[str, Any],
) -> tuple[bool, str]:
    """Decide whether a verified benchmark earns a fast-forward/merge onto `swarm-best`."""
    if not bm_row.get("fidelity_pass"):
        return False, "fidelity gate failed"

    ckpt = bm_row["checkpoint"]
    baseline = board.get_baseline(ckpt)
    prev_best = board.get_best_benchmark(ckpt)
    tol = -abs(cfg.regression_tolerance_pct)

    # Guard: never regress either device below baseline beyond tolerance
    for dev in ("m4", "m1"):
        delta = bm_row.get(f"{dev}_delta_tps_pct")
        if delta is not None and delta < tol:
            return False, f"{dev.upper()} decode regressed {delta:+.2f}% vs baseline (limit {tol:+.2f}%)"

    if not prev_best:
        return True, "first verified record"

    new_score = bm_row.get("combined_score") or 0.0
    old_score = prev_best.get("combined_score") or 0.0
    beats_combined = new_score > old_score + 1e-4

    # Check if strictly advances Pareto frontier (beats all existing on M4 or M1 while staying pareto-optimal)
    advances_pareto = bool(bm_row.get("pareto_frontier")) and (
        (bm_row.get("m4_short_tps") or 0) > (prev_best.get("m4_short_tps") or 0) * 1.003
        or (bm_row.get("m1_short_tps") or 0) > (prev_best.get("m1_short_tps") or 0) * 1.003
    )

    if cfg.merge_policy == "combined":
        return (beats_combined, f"combined score {new_score:.4f} > {old_score:.4f}" if beats_combined else "did not beat combined best")
    if cfg.merge_policy == "pareto":
        return (advances_pareto, "advanced M1/M4 Pareto frontier" if advances_pareto else "not strictly on new Pareto frontier")
    if beats_combined:
        return True, f"new best combined M1+M4 score ({new_score:.4f} vs {old_score:.4f})"
    if advances_pareto:
        return True, "strictly advanced M1 vs M4 Pareto frontier"
    return False, f"combined score {new_score:.4f} <= current best {old_score:.4f}"


def promote_to_swarm_best(cfg: SwarmConfig, commit_hash: str) -> tuple[bool, str]:
    """Fast-forward (or clean merge) `swarm-best` to `commit_hash` without touching `main`."""
    branch = cfg.shared_branch
    # Ensure branch exists
    check_b = _run(["git", "-C", str(cfg.repo_root), "rev-parse", "--verify", branch], timeout=15)
    if check_b.returncode != 0:
        _run(["git", "-C", str(cfg.repo_root), "branch", branch, cfg.base_branch], timeout=15)

    # Check if fast-forwardable
    is_anc = _run(["git", "-C", str(cfg.repo_root), "merge-base", "--is-ancestor", branch, commit_hash], timeout=15)
    if is_anc.returncode == 0:
        upd = _run(["git", "-C", str(cfg.repo_root), "update-ref", f"refs/heads/{branch}", commit_hash], timeout=15)
        if upd.returncode == 0:
            return True, f"fast-forwarded `{branch}` to `{commit_hash[:10]}`"
        return False, f"update-ref failed: {upd.stderr.strip()}"

    # Otherwise attempt clean merge inside verifier worktree
    wt = ensure_verifier_worktree(cfg, branch)
    _run(["git", "-C", str(wt), "checkout", branch], timeout=20)
    m = _run(
        ["git", "-C", str(wt), "merge", "--no-edit", "-m", f"swarm: promote {commit_hash[:10]} to {branch}", commit_hash],
        timeout=30,
    )
    if m.returncode != 0:
        _run(["git", "-C", str(wt), "merge", "--abort"], timeout=15)
        return False, f"auto-merge conflict onto `{branch}` — agent must run `setup_worktrees.py sync` and resubmit"
    new_sha = _run(["git", "-C", str(wt), "rev-parse", "HEAD"], timeout=15).stdout.strip()
    _run(["git", "-C", str(wt), "checkout", "--detach", new_sha], timeout=15)
    return True, f"merged `{commit_hash[:10]}` into `{branch}` (`{new_sha[:10]}`)"


def format_bot_report(
    cand: dict[str, Any],
    commit_hash: str,
    bm_rows: list[dict[str, Any]],
    warnings: list[str],
    promoted: bool,
    promote_reason: str,
    merge_note: str,
) -> str:
    def _d(v: float | None) -> str:
        if v is None:
            return "n/a"
        return f"{v:+.2f}%"

    def _f(v: float | None, suffix: str = "") -> str:
        return "n/a" if v is None else f"{v:.1f}{suffix}"

    all_pass = bool(bm_rows) and all(r["fidelity_pass"] for r in bm_rows)
    badge = "PASS & MERGED" if promoted else ("PASS" if all_pass else "FAIL / REJECTED")
    lines = [
        f"**Verdict: `{badge}`** — candidate #{cand['id']} (`{cand['worktree_branch']}` @ `{commit_hash[:10]}`)",
        "",
        "| Checkpoint | Fidelity | M4 Decode (Δ) | M4 TTFT S/L | M1 Decode (Δ) | M1 TTFT S/L | Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in bm_rows:
        fid = "PASS" if r["fidelity_pass"] else "FAIL"
        if r.get("exact_match_pct") is not None:
            fid += f" ({r['exact_match_pct']:.1f}%)"
        m4_dec = f"{_f(r['m4_short_tps'], ' t/s')} ({_d(r['m4_delta_tps_pct'])})"
        m4_ttft = f"{_f(r['m4_short_ttft_ms'], 'ms')} / {_f(r['m4_long_ttft_ms'], 'ms')}"
        m1_dec = f"{_f(r['m1_short_tps'], ' t/s')} ({_d(r['m1_delta_tps_pct'])})"
        m1_ttft = f"{_f(r['m1_short_ttft_ms'], 'ms')} / {_f(r['m1_long_ttft_ms'], 'ms')}"
        score = f"{r['combined_score']:.4f}" if r.get("combined_score") is not None else "n/a"
        lines.append(f"| `{r['checkpoint'].upper()}` | {fid} | {m4_dec} | {m4_ttft} | {m1_dec} | {m1_ttft} | {score} |")

    lines.append("")
    if warnings:
        lines.append(f"**Compiler / Metal warnings ({len(warnings)}):**")
        for w in warnings[:6]:
            lines.append(f"- `{w}`")
        if len(warnings) > 6:
            lines.append(f"- ... (+{len(warnings) - 6} more)")
    else:
        lines.append("**Compiler / Metal warnings:** `0`")

    lines.append(f"**Promotion decision:** {promote_reason}" + (f" ({merge_note})" if merge_note else ""))
    return "\n".join(lines)


def process_candidate(
    board: SwarmBoard,
    cfg: SwarmConfig,
    cand: dict[str, Any],
    devices: set[str],
    skip_long: bool,
    logit_probe_cmd: str,
) -> None:
    branch = cand["worktree_branch"]
    rev = _run(["git", "-C", str(cfg.repo_root), "rev-parse", "--verify", cand.get("commit_hash") or branch], timeout=15)
    if rev.returncode != 0:
        msg = f"Cannot resolve git ref `{cand.get('commit_hash') or branch}`: {rev.stderr.strip()}"
        board.finish_candidate(cand["id"], "failed", error_message=msg)
        board.post_reply("BenchmarkBot", cand["thread_id"], "benchmark", f"**Verdict: `BUILD ERROR`** — {msg}")
        return
    commit_hash = rev.stdout.strip()

    try:
        wt = ensure_verifier_worktree(cfg, commit_hash)
        ok_build, binary, warnings, build_err = build_candidate(wt)
    except Exception as exc:
        board.finish_candidate(cand["id"], "failed", commit_hash=commit_hash, error_message=str(exc))
        board.post_reply("BenchmarkBot", cand["thread_id"], "benchmark", f"**Verdict: `BUILD ERROR`** — {exc}")
        return

    if not ok_build:
        board.finish_candidate(cand["id"], "failed", commit_hash=commit_hash, error_message=build_err)
        board.post_reply(
            "BenchmarkBot",
            cand["thread_id"],
            "benchmark",
            f"**Verdict: `BUILD FAILED`** (`{commit_hash[:10]}`)\n```\n{build_err[-1200:]}\n```",
            commit_hash=commit_hash,
        )
        return

    shader = wt / "engine" / "shaders" / "qwen35.metal"
    short_p, long_p = ensure_prompts_files(cfg.prompts_dir)
    target_ckpts = [c for c in cand.get("checkpoints", ["4b", "9b"]) if c in cfg.checkpoints]
    if not target_ckpts:
        target_ckpts = ["4b"]

    bm_rows: list[dict[str, Any]] = []
    promote_votes: list[tuple[bool, str]] = []

    for ck_key in target_ckpts:
        ckpt = cfg.checkpoints[ck_key]
        m4_res = (
            run_on_m4(cfg, binary, shader, ckpt, short_p, long_p, False, skip_long, logit_probe_cmd)
            if "m4" in devices
            else {"skipped": True}
        )
        m1_res = (
            run_on_m1(cfg, binary, shader, ckpt, short_p, long_p, False, skip_long)
            if "m1" in devices
            else {"skipped": True}
        )
        if m4_res.get("skipped") and m1_res.get("skipped"):
            continue

        extracted = _extract_bm_fields(m4_res, m1_res)
        # Pre-check promotion before recording so we know whether to flag is_record
        preview_baseline = board.get_baseline(ck_key)
        preview = {
            **extracted,
            "checkpoint": ck_key,
            "author": cand["author"],
            "commit_hash": commit_hash,
            "branch": branch,
            "candidate_id": cand["id"],
            "thread_id": cand["thread_id"],
            "compiler_warnings_count": len(warnings),
            "compiler_warnings": "\n".join(warnings[:20]),
            "raw": {"m4": m4_res, "m1": m1_res},
        }
        preview["combined_score"] = compute_combined_score(preview, preview_baseline)
        bm = board.record_benchmark(preview)
        bm_rows.append(bm)
        promote_votes.append(should_promote(board, cfg, bm))

    if not bm_rows:
        msg = "No target checkpoints were available on active devices."
        board.finish_candidate(cand["id"], "failed", commit_hash=commit_hash, error_message=msg)
        board.post_reply("BenchmarkBot", cand["thread_id"], "benchmark", f"**Verdict: `SKIPPED`** — {msg}", commit_hash=commit_hash)
        return

    all_pass = all(r["fidelity_pass"] for r in bm_rows)
    any_promote = all_pass and any(v[0] for v in promote_votes)
    # Also ensure no checkpoint regressed below baseline
    regressed = [r["checkpoint"] for r in bm_rows if (r.get("m4_delta_tps_pct") or 0) < -cfg.regression_tolerance_pct or (r.get("m1_delta_tps_pct") or 0) < -cfg.regression_tolerance_pct]
    if regressed:
        any_promote = False
        promote_reason = f"blocked by regression on checkpoints {regressed}"
    else:
        promote_reason = "; ".join(f"{r['checkpoint']}: {reason}" for r, (_, reason) in zip(bm_rows, promote_votes))

    merge_note = ""
    merged = False
    if any_promote:
        merged, merge_note = promote_to_swarm_best(cfg, commit_hash)
        if merged:
            best_sha = _run(["git", "-C", str(cfg.repo_root), "rev-parse", cfg.shared_branch], timeout=15).stdout.strip()
            board.set_meta("swarm_best_sha", best_sha)
            # Mark winning benchmark rows as records
            with board._connect() as conn:
                for r in bm_rows:
                    conn.execute("UPDATE benchmarks SET is_record = 1 WHERE id = ?", (r["id"],))
                conn.commit()
            board.update_thread_status(cand["thread_id"], "merged", best_commit=best_sha)
        else:
            board.update_thread_status(cand["thread_id"], "verified", best_commit=commit_hash)
    elif all_pass:
        board.update_thread_status(cand["thread_id"], "verified", best_commit=commit_hash)
    else:
        board.update_thread_status(cand["thread_id"], "rejected")

    final_status = "merged" if merged else ("passed" if all_pass else "rejected")
    board.finish_candidate(cand["id"], final_status, commit_hash=commit_hash)

    report = format_bot_report(cand, commit_hash, bm_rows, warnings, merged, promote_reason, merge_note)
    board.post_reply(
        author="BenchmarkBot",
        thread_id=cand["thread_id"],
        kind="benchmark",
        body=report,
        commit_hash=commit_hash,
        metadata={"candidate_id": cand["id"], "status": final_status, "benchmark_ids": [r["id"] for r in bm_rows]},
    )

    if merged:
        deltas = []
        for r in bm_rows:
            m4d = f"{r['m4_delta_tps_pct']:+.1f}% M4" if r.get("m4_delta_tps_pct") is not None else "M4 n/a"
            m1d = f"{r['m1_delta_tps_pct']:+.1f}% M1" if r.get("m1_delta_tps_pct") is not None else "M1 n/a"
            deltas.append(f"`{r['checkpoint'].upper()}`: {m4d}, {m1d}")
        board.post_reply(
            author="BenchmarkBot",
            thread_id=cand["thread_id"],
            kind="record",
            body=(
                f"[NEW RECORD] `{cand['author']}` advanced `{cfg.shared_branch}` ({merge_note}) — "
                + " | ".join(deltas)
                + ". All agents: run `python3 -m swarm.setup_worktrees sync --agent <you>` to rebase onto latest `swarm-best`."
            ),
            commit_hash=commit_hash,
            metadata={"new_record": True, "author": cand["author"]},
        )


def record_baseline(
    board: SwarmBoard,
    cfg: SwarmConfig,
    ref: str,
    devices: set[str],
    checkpoints: list[str],
    skip_long: bool,
    logit_probe_cmd: str,
) -> None:
    commit_hash = _run(["git", "-C", str(cfg.repo_root), "rev-parse", "--verify", ref], check=True).stdout.strip()
    wt = ensure_verifier_worktree(cfg, commit_hash)
    ok_build, binary, warnings, build_err = build_candidate(wt)
    if not ok_build:
        raise RuntimeError(f"Baseline build failed:\n{build_err}")

    shader = wt / "engine" / "shaders" / "qwen35.metal"
    short_p, long_p = ensure_prompts_files(cfg.prompts_dir)

    t = board.create_thread(
        author="BenchmarkBot",
        title=f"Official Baseline Reference — {ref} ({commit_hash[:10]})",
        tags=checkpoints,
        hypothesis=f"Immutable baseline gold tokens & dual M4/M1 reference timings recorded from `{ref}` (`{commit_hash[:10]}`).",
    )

    rows = []
    for ck_key in checkpoints:
        if ck_key not in cfg.checkpoints:
            continue
        ckpt = cfg.checkpoints[ck_key]
        m4_res = (
            run_on_m4(cfg, binary, shader, ckpt, short_p, long_p, True, skip_long, logit_probe_cmd)
            if "m4" in devices
            else {"skipped": True}
        )
        m1_res = (
            run_on_m1(cfg, binary, shader, ckpt, short_p, long_p, True, skip_long)
            if "m1" in devices
            else {"skipped": True}
        )
        if m4_res.get("skipped") and m1_res.get("skipped"):
            continue
        extracted = _extract_bm_fields(m4_res, m1_res)
        bm = board.record_benchmark(
            {
                **extracted,
                "thread_id": t["id"],
                "author": "BenchmarkBot",
                "commit_hash": commit_hash,
                "branch": ref,
                "checkpoint": ck_key,
                "is_baseline": True,
                "is_record": True,
                "compiler_warnings_count": len(warnings),
                "compiler_warnings": "\n".join(warnings[:20]),
                "raw": {"m4": m4_res, "m1": m1_res},
            }
        )
        rows.append(bm)

    board.set_meta("swarm_best_sha", commit_hash)
    summary = format_bot_report(
        {"id": 0, "worktree_branch": ref, "author": "BenchmarkBot"},
        commit_hash,
        rows,
        warnings,
        False,
        "immutable baseline locked",
        "",
    )
    board.post_reply("BenchmarkBot", t["id"], "benchmark", summary, commit_hash=commit_hash)
    print(f"Baseline recorded for {ref} ({commit_hash[:10]}) across {[r['checkpoint'] for r in rows]}.")


def main() -> int:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    p = argparse.ArgumentParser(description="qwen-go-brrr Deterministic Verifier & Dual M1/M4 Benchmark Runner")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--db", type=Path, default=None)
    p.add_argument("--devices", default="m4,m1", help="Comma-separated devices: m4,m1 or m4")
    p.add_argument("--checkpoints", default="4b,9b", help="Checkpoints for --record-baseline")
    p.add_argument("--m1-host", default=None, help="Override M1 SSH host (or 'none')")
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--skip-long", action="store_true", help="Skip 4K long-context benchmark (faster dry runs)")
    p.add_argument("--logit-probe-cmd", default="", help="Optional external logit probe command")
    p.add_argument("--record-baseline", action="store_true", help="Record baseline from --ref into board.db + gold/")
    p.add_argument("--ref", default="main", help="Git ref for --record-baseline (default: main)")
    p.add_argument("--once", action="store_true", help="Process at most one queued candidate and exit")
    p.add_argument("--daemon", action="store_true", help="Run continuously processing queued candidates")
    p.add_argument("--poll-interval", type=float, default=4.0)
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.db:
        cfg.db_path = args.db
    if args.m1_host is not None:
        cfg.m1_host = args.m1_host
    if args.trials is not None:
        cfg.trials = args.trials

    devices = {d.strip().lower() for d in args.devices.split(",") if d.strip()}
    board = SwarmBoard(cfg.db_path)

    with file_lock(cfg.locks_dir / "runner.lock"):
        if args.record_baseline:
            ckpts = [c.strip().lower() for c in args.checkpoints.split(",") if c.strip()]
            record_baseline(board, cfg, args.ref, devices, ckpts, args.skip_long, args.logit_probe_cmd)
            return 0

        if not args.once and not args.daemon:
            args.once = True

        print(f"[BenchmarkBot] Runner online | db={cfg.db_path} | devices={sorted(devices)} | shared_branch={cfg.shared_branch}")
        while not STOP_REQUESTED:
            cand = board.claim_next_candidate()
            if cand:
                print(f"[BenchmarkBot] Claimed candidate #{cand['id']} from {cand['author']} ({cand['worktree_branch']})")
                process_candidate(board, cfg, cand, devices, args.skip_long, args.logit_probe_cmd)
                if args.once:
                    break
            else:
                if args.once:
                    print("[BenchmarkBot] Queue empty.")
                    break
                time.sleep(args.poll_interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
