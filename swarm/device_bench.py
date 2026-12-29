#!/usr/bin/env python3
"""Zero-dependency single-device fidelity gate & benchmark worker (runs identically on M4 and M1).

Uses only Python 3 standard library so it works under `nix shell nixpkgs#python3` on M1
without needing transformers/numpy/venv.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _timeout_handler(_signum: int, _frame: Any) -> None:
    raise TimeoutError("qgb_engine request timed out")


def _stats(xs: list[float]) -> dict[str, Any]:
    if not xs:
        return {"median": None, "p95": None, "variance": None, "samples": []}
    s = sorted(xs)
    p95_idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return {
        "median": round(statistics.median(xs), 4),
        "p95": round(s[p95_idx], 4),
        "variance": round(statistics.variance(xs), 6) if len(xs) > 1 else 0.0,
        "samples": [round(x, 4) for x in xs],
    }


def compute_logit_drift(ref_logits: list[list[float]], cand_logits: list[list[float]]) -> dict[str, float]:
    """Compute exact max_logit_diff, mean KL(p_ref || p_cand), and perplexity drift."""
    if len(ref_logits) != len(cand_logits) or not ref_logits:
        return {"max_logit_diff": float("inf"), "kl_divergence": float("inf")}

    max_diff = 0.0
    kl_sum = 0.0
    n_rows = 0
    for r_row, c_row in zip(ref_logits, cand_logits):
        if len(r_row) != len(c_row) or not r_row:
            return {"max_logit_diff": float("inf"), "kl_divergence": float("inf")}
        r_max = max(r_row)
        c_max = max(c_row)
        r_exp = [math.exp(x - r_max) for x in r_row]
        c_exp = [math.exp(x - c_max) for x in c_row]
        r_z = sum(r_exp)
        c_z = sum(c_exp)
        r_log_z = r_max + math.log(r_z)
        c_log_z = c_max + math.log(c_z)
        kl = 0.0
        for rv, cv, re_v in zip(r_row, c_row, r_exp):
            d = abs(rv - cv)
            if d > max_diff:
                max_diff = d
            p = re_v / r_z
            if p > 1e-12:
                kl += p * ((rv - r_log_z) - (cv - c_log_z))
        kl_sum += max(0.0, kl)
        n_rows += 1
    return {
        "max_logit_diff": round(max_diff, 6),
        "kl_divergence": round(kl_sum / max(1, n_rows), 6),
    }


def run_spec_parity(binary: str, shader: str, model: str, draft_k: int, shortlist: int, max_seq: int = 1024) -> dict[str, Any]:
    cmd = [
        binary,
        "--model", model,
        "--shader", shader,
        "--mode", "spec-parity",
        "--max-seq", str(max_seq),
        "--decode", "128",
        "--draft", str(draft_k),
        "--shortlist", str(shortlist),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    out = res.stdout + "\n" + res.stderr
    m = re.search(r"Exact token match:\s*(\d+)\s*/\s*(\d+)", out)
    if res.returncode != 0 or not m:
        return {
            "pass": False,
            "matched": 0,
            "total": 0,
            "returncode": res.returncode,
            "tail": out[-800:],
        }
    matched, total = int(m.group(1)), int(m.group(2))
    return {
        "pass": (matched == total and total > 0),
        "matched": matched,
        "total": total,
        "returncode": res.returncode,
    }


def _stdio_request(
    proc: subprocess.Popen[str],
    cmd_prefix: str,
    ids: list[int],
    timeout_s: int = 120,
) -> dict[str, Any]:
    assert proc.stdin and proc.stdout
    t0 = time.perf_counter()
    signal.alarm(timeout_s)
    try:
        proc.stdin.write(f"{cmd_prefix} {len(ids)} {' '.join(map(str, ids))}\n")
        proc.stdin.flush()
        ok_line = None
        for line in proc.stdout:
            if line.startswith("OK "):
                ok_line = line.strip()
                break
        if ok_line is None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"qgb_engine exited unexpectedly: {err[-600:]}")
    finally:
        signal.alarm(0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    parts = ok_line.split()
    cache_hit = int(parts[1])
    eval_toks = int(parts[2])
    pp_ms = float(parts[3])
    gen_toks = int(parts[4])
    gen_ms = float(parts[5])
    acc = int(parts[6])
    draft_tot = int(parts[7])
    ngram_steps = int(parts[8])
    gpu_mb = float(parts[9])
    gen_ids = [int(x) for x in parts[10:]]
    return {
        "cache_hit": cache_hit,
        "eval_toks": eval_toks,
        "pp_ms": pp_ms,
        "gen_toks": gen_toks,
        "gen_ms": gen_ms,
        "acc": acc,
        "draft_tot": draft_tot,
        "ngram_steps": ngram_steps,
        "gpu_mb": gpu_mb,
        "wall_ms": wall_ms,
        "tokens": gen_ids,
    }


def _spawn_engine(binary: str, shader: str, model: str, max_seq: int) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            binary,
            "--model", model,
            "--shader", shader,
            "--mode", "serve-stdio",
            "--max-seq", str(max_seq),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _close_engine(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
        proc.wait(timeout=3)


def _first_mismatch(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for idx in range(n):
        if a[idx] != b[idx]:
            return idx
    return n if len(a) == len(b) else n


EOS_IDS = {248046, 248044}


def run_serial_short(
    binary: str,
    shader: str,
    model: str,
    short_prompts: list[list[int]],
    gen_tokens: int,
    max_seq: int,
) -> list[list[int]]:
    """Run 100% pure serial M=1 greedy (ZERO n-gram, ZERO reg_mma) on all short prompts.

    In qgb_engine's serve-stdio, RUN <max_new> ... enables n-gram whenever max_k_allowed >= 2
    (i.e. max_new - out.size() >= 2). Stepping RUN 2 0 0 0 (cold single-shot prefill + 1 M=1
    step) followed by RUN 2 1 0 0 (prefix-cached eval_toks=1 + 1 M=1 step) guarantees
    max_k_allowed == 1, ngram_steps == 0, draft_tot == 0 on every step without editing engine C++.
    """
    proc = _spawn_engine(binary, shader, model, max_seq=max_seq)
    try:
        outs: list[list[int]] = []
        for ids in short_prompts:
            out: list[int] = []
            # Call 0: cold single-shot prefill (identical to RUN 96 0 ...) + 1 pure M=1 token
            first_need = min(2, gen_tokens)
            r0 = _stdio_request(proc, f"RUN {first_need} 0 0 0", ids, timeout_s=120)
            if r0["ngram_steps"] != 0 or r0["draft_tot"] != 0:
                raise RuntimeError(f"Non-serial step in call 0: {r0}")
            out.extend(r0["tokens"])
            while len(out) < gen_tokens and out and out[-1] not in EOS_IDS:
                need = min(2, gen_tokens - len(out))
                seq = ids + out
                r = _stdio_request(proc, f"RUN {need} 1 0 0", seq, timeout_s=120)
                if r["ngram_steps"] != 0 or r["draft_tot"] != 0 or r["eval_toks"] != 1:
                    raise RuntimeError(
                        f"Non-serial step in cached M=1 decode: eval={r['eval_toks']} "
                        f"ngram={r['ngram_steps']} draft={r['draft_tot']}"
                    )
                out.extend(r["tokens"])
            outs.append(out[:gen_tokens])
        return outs
    finally:
        _close_engine(proc)


def evaluate_short_fidelity(
    cand_spec: list[list[int]],
    cand_serial: list[list[int]],
    gold_spec: list[list[int]] | None,
    gold_serial: list[list[int]] | None,
) -> dict[str, Any]:
    """Gate short speculative outputs against BOTH baseline spec gold and K=0 serial greedy truth.

    A prompt passes if:
      - K=0 serial trunk matches baseline serial_gold bit-for-bit (when recorded), AND
      - cand_spec matches gold_spec bit-for-bit, OR matches serial_gold bit-for-bit,
        OR has spec-vs-serial first-mismatch >= baseline spec-vs-serial first-mismatch.
    """
    serial_truth = gold_serial if gold_serial else cand_serial
    serial_pass = True
    if gold_serial:
        serial_pass = (cand_serial == gold_serial)

    cand_agree = [_first_mismatch(s, t) for s, t in zip(cand_spec, serial_truth)]
    base_agree = (
        [_first_mismatch(g, t) for g, t in zip(gold_spec, serial_truth)]
        if gold_spec
        else cand_agree
    )

    if not gold_spec:
        return {
            "pass": serial_pass,
            "serial_pass": serial_pass,
            "exact_match_pct": 100.0 if serial_pass else 0.0,
            "cand_spec_vs_serial": cand_agree,
            "base_spec_vs_serial": base_agree,
            "mode": "no_gold",
        }

    prompt_passes: list[bool] = []
    matched_toks = 0
    total_toks = 0
    modes: list[str] = []
    for cs, gs, st, ca, ba in zip(cand_spec, gold_spec, serial_truth, cand_agree, base_agree):
        n_cmp = max(len(cs), len(gs))
        total_toks += n_cmp
        if cs == gs:
            prompt_passes.append(True)
            matched_toks += n_cmp
            modes.append("exact_gold")
        elif cs == st:
            prompt_passes.append(True)
            matched_toks += n_cmp
            modes.append("exact_serial")
        elif len(cs) == len(gs) and ca >= ba:
            prompt_passes.append(True)
            matched_toks += n_cmp
            modes.append(f"serial_agree({ca}>={ba})")
        else:
            prompt_passes.append(False)
            matched_toks += sum(1 for x, y in zip(cs, gs) if x == y)
            modes.append(f"drift({ca}<{ba})")

    all_ok = serial_pass and all(prompt_passes)
    pct = 100.0 if total_toks == 0 else round(100.0 * matched_toks / total_toks, 4)
    return {
        "pass": all_ok,
        "serial_pass": serial_pass,
        "exact_match_pct": pct if serial_pass else 0.0,
        "cand_spec_vs_serial": cand_agree,
        "base_spec_vs_serial": base_agree,
        "modes": modes,
    }


def run_multi_regime_matrix(
    binary: str,
    shader: str,
    model: str,
    short_prompts: list[list[int]],
    draft_k: int,
    shortlist: int,
) -> list[list[int]]:
    """Run diverse K/cache/sampling matrix (mirrors check_decode.py) to catch subtle state bugs."""
    a = short_prompts[0]
    b = short_prompts[1 % len(short_prompts)]
    c = short_prompts[2 % len(short_prompts)]
    cases = [
        ("RUN 32 0 0 0", a),
        (f"RUN 32 0 1 {shortlist}", b),
        (f"RUN 48 1 {draft_k} {shortlist}", a),
        (f"RUN 32 1 {draft_k} {shortlist}", a + b),
        (f"RUN_SAMP 32 0 {draft_k} {shortlist} 0.7 0.95 20 1234", c),
    ]
    proc = _spawn_engine(binary, shader, model, max_seq=1024)
    try:
        outputs: list[list[int]] = []
        for prefix, ids in cases:
            r = _stdio_request(proc, prefix, ids, timeout_s=90)
            outputs.append(r["tokens"])
        return outputs
    finally:
        _close_engine(proc)


def bench_prompt_set(
    binary: str,
    shader: str,
    model: str,
    prompts: list[list[int]],
    gen_tokens: int,
    max_seq: int,
    draft_k: int,
    shortlist: int,
    warmups: int,
    trials: int,
    expected_gold: list[list[int]] | None,
    timeout_s: int,
    control_binary: str = "",
    control_shader: str = "",
) -> dict[str, Any]:
    cand_proc = _spawn_engine(binary, shader, model, max_seq=max_seq)
    ctrl_proc = (
        _spawn_engine(control_binary, control_shader or shader, model, max_seq=max_seq)
        if control_binary
        else None
    )
    try:
        ttft_samples: list[float] = []
        pp_tps_samples: list[float] = []
        gen_tps_samples: list[float] = []
        wall_samples: list[float] = []
        gpu_samples: list[float] = []
        ctrl_tps_samples: list[float] = []
        ctrl_ttft_samples: list[float] = []
        paired_tps_gains: list[float] = []
        paired_ttft_gains: list[float] = []
        acc_tot = 0
        draft_tot = 0
        captured_tokens: list[list[int]] | None = None
        mismatches = 0
        total_checked = 0

        for it in range(warmups + trials):
            batch_tokens: list[list[int]] = []
            pp_ms_sum = 0.0
            gen_ms_sum = 0.0
            wall_sum = 0.0
            eval_sum = 0
            gen_tok_sum = 0
            max_gpu = 0.0
            b_acc = 0
            b_draft = 0

            c_pp_ms_sum = 0.0
            c_gen_ms_sum = 0.0
            c_gen_tok_sum = 0

            cmd_str = f"RUN {gen_tokens} 0 {draft_k} {shortlist}"
            for p_idx, ids in enumerate(prompts):
                if ctrl_proc is None:
                    r = _stdio_request(cand_proc, cmd_str, ids, timeout_s=timeout_s)
                    cr = None
                elif (it + p_idx) % 2 == 0:
                    r = _stdio_request(cand_proc, cmd_str, ids, timeout_s=timeout_s)
                    cr = _stdio_request(ctrl_proc, cmd_str, ids, timeout_s=timeout_s)
                else:
                    cr = _stdio_request(ctrl_proc, cmd_str, ids, timeout_s=timeout_s)
                    r = _stdio_request(cand_proc, cmd_str, ids, timeout_s=timeout_s)

                batch_tokens.append(r["tokens"])
                pp_ms_sum += r["pp_ms"]
                gen_ms_sum += r["gen_ms"]
                wall_sum += r["wall_ms"]
                eval_sum += r["eval_toks"]
                gen_tok_sum += max(0, len(r["tokens"]) - 1)
                max_gpu = max(max_gpu, r["gpu_mb"])
                b_acc += r["acc"]
                b_draft += r["draft_tot"]

                if cr is not None:
                    c_pp_ms_sum += cr["pp_ms"]
                    c_gen_ms_sum += cr["gen_ms"]
                    c_gen_tok_sum += max(0, len(cr["tokens"]) - 1)

            if captured_tokens is None:
                captured_tokens = batch_tokens

            if expected_gold is not None:
                for cand_seq, gold_seq in zip(batch_tokens, expected_gold):
                    n_cmp = max(len(cand_seq), len(gold_seq))
                    total_checked += n_cmp
                    for idx in range(n_cmp):
                        cv = cand_seq[idx] if idx < len(cand_seq) else -999999
                        gv = gold_seq[idx] if idx < len(gold_seq) else -999998
                        if cv != gv:
                            mismatches += 1

            if it >= warmups:
                avg_ttft = pp_ms_sum / max(1, len(prompts))
                pp_tps = (1000.0 * eval_sum / pp_ms_sum) if pp_ms_sum > 0 else 0.0
                gen_tps = (1000.0 * gen_tok_sum / gen_ms_sum) if gen_ms_sum > 0 else 0.0
                ttft_samples.append(avg_ttft)
                pp_tps_samples.append(pp_tps)
                gen_tps_samples.append(gen_tps)
                wall_samples.append(wall_sum)
                gpu_samples.append(max_gpu)
                acc_tot = b_acc
                draft_tot = b_draft

                if ctrl_proc is not None and c_gen_ms_sum > 0 and c_pp_ms_sum > 0:
                    c_tps = 1000.0 * c_gen_tok_sum / c_gen_ms_sum
                    c_ttft = c_pp_ms_sum / max(1, len(prompts))
                    ctrl_tps_samples.append(c_tps)
                    ctrl_ttft_samples.append(c_ttft)
                    paired_tps_gains.append(100.0 * (gen_tps / c_tps - 1.0))
                    paired_ttft_gains.append(100.0 * (1.0 - avg_ttft / c_ttft))

        exact_pct = 100.0 if total_checked == 0 else round(100.0 * (total_checked - mismatches) / total_checked, 4)
        out: dict[str, Any] = {
            "tokens": captured_tokens or [],
            "exact_match_pct": exact_pct,
            "token_mismatches": mismatches,
            "ttft_ms": _stats(ttft_samples),
            "pp_tps": _stats(pp_tps_samples),
            "gen_tps": _stats(gen_tps_samples),
            "wall_ms": _stats(wall_samples),
            "gpu_mb": round(max(gpu_samples) if gpu_samples else 0.0, 1),
            "draft_accepted": acc_tot,
            "draft_total": draft_tot,
        }
        if paired_tps_gains:
            out["paired_control"] = {
                "ctrl_tps": _stats(ctrl_tps_samples),
                "ctrl_ttft_ms": _stats(ctrl_ttft_samples),
                "tps_gain_pct": _stats(paired_tps_gains),
                "ttft_gain_pct": _stats(paired_ttft_gains),
                "wins": sum(1 for g in paired_tps_gains if g > 0.0),
                "trials": len(paired_tps_gains),
            }
        return out
    finally:
        _close_engine(cand_proc)
        if ctrl_proc is not None:
            _close_engine(ctrl_proc)


def main() -> int:
    signal.signal(signal.SIGALRM, _timeout_handler)
    p = argparse.ArgumentParser(description="Single-device QGB fidelity & benchmark worker")
    p.add_argument("--binary", required=True)
    p.add_argument("--shader", required=True)
    p.add_argument("--control-binary", default="", help="Optional swarm-best control binary for interleaved paired timing")
    p.add_argument("--control-shader", default="", help="Optional swarm-best control shader")
    p.add_argument("--model", required=True)
    p.add_argument("--short-prompts", required=True, type=Path)
    p.add_argument("--long-prompts", required=True, type=Path)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--record-gold", action="store_true")
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--draft", type=int, default=4)
    p.add_argument("--shortlist", type=int, default=49152)
    p.add_argument("--short-gen", type=int, default=96)
    p.add_argument("--long-gen", type=int, default=64)
    p.add_argument("--max-seq-short", type=int, default=1024)
    p.add_argument("--max-seq-long", type=int, default=6144)
    p.add_argument("--gpu-budget-mb", type=float, default=11500.0)
    p.add_argument("--skip-long", action="store_true")
    p.add_argument("--strict-spec-parity", action="store_true", help="Fail gate if serial vs spec-parity differs")
    p.add_argument("--logit-probe-cmd", default="", help="Optional command printing JSON {'logits': [[...]]}")
    p.add_argument("--max-logit-diff", type=float, default=1e-2)
    p.add_argument("--max-kl-div", type=float, default=1e-3)
    args = p.parse_args()

    short_prompts = json.loads(args.short_prompts.read_text())
    long_prompts = json.loads(args.long_prompts.read_text())
    gold_data: dict[str, Any] | None = None
    if not args.record_gold and args.gold.exists():
        gold_data = json.loads(args.gold.read_text())

    # 1. Speculative vs Serial parity
    spec_res = run_spec_parity(args.binary, args.shader, args.model, args.draft, args.shortlist, args.max_seq_short)

    # 1b. Serial K=0 ground-truth on short prompts (gates M=1 trunk & allows spec->serial accuracy improvements)
    serial_short = run_serial_short(
        args.binary, args.shader, args.model, short_prompts, args.short_gen, args.max_seq_short
    )

    # 2. Multi-regime matrix parity (K=0,1,4, cache, RUN_SAMP)
    matrix_out = run_multi_regime_matrix(args.binary, args.shader, args.model, short_prompts, args.draft, args.shortlist)
    matrix_pass = True
    if gold_data and "matrix" in gold_data:
        matrix_pass = (matrix_out == gold_data["matrix"])

    # 3. Optional logit / KL-divergence probe
    max_logit_diff = None
    kl_div = None
    logit_pass = True
    captured_logits = None
    if args.logit_probe_cmd:
        lp = subprocess.run(args.logit_probe_cmd, shell=True, capture_output=True, text=True, timeout=180)
        if lp.returncode == 0:
            captured_logits = json.loads(lp.stdout).get("logits")
            if gold_data and gold_data.get("logits") and captured_logits:
                drift = compute_logit_drift(gold_data["logits"], captured_logits)
                max_logit_diff = drift["max_logit_diff"]
                kl_div = drift["kl_divergence"]
                logit_pass = (max_logit_diff <= args.max_logit_diff and kl_div <= args.max_kl_div)
        else:
            logit_pass = False

    # 4. Short-context warmup + timed trials (interleaved paired control when --control-binary is provided)
    short_res = bench_prompt_set(
        binary=args.binary,
        shader=args.shader,
        model=args.model,
        prompts=short_prompts,
        gen_tokens=args.short_gen,
        max_seq=args.max_seq_short,
        draft_k=args.draft,
        shortlist=args.shortlist,
        warmups=args.warmups,
        trials=args.trials,
        expected_gold=None,
        timeout_s=90,
        control_binary=args.control_binary,
        control_shader=args.control_shader,
    )
    short_fid = evaluate_short_fidelity(
        cand_spec=short_res["tokens"],
        cand_serial=serial_short,
        gold_spec=(gold_data.get("short_tokens") if gold_data else None),
        gold_serial=(gold_data.get("serial_short_tokens") if gold_data else None),
    )

    # 5. Long-context warmup + timed trials (1 warmup + max(2, trials//2) trials to keep 4K fast & thermally clean)
    long_res: dict[str, Any] | None = None
    if not args.skip_long:
        long_trials = max(2, min(args.trials, 3))
        long_res = bench_prompt_set(
            binary=args.binary,
            shader=args.shader,
            model=args.model,
            prompts=long_prompts,
            gen_tokens=args.long_gen,
            max_seq=args.max_seq_long,
            draft_k=args.draft,
            shortlist=args.shortlist,
            warmups=1,
            trials=long_trials,
            expected_gold=(gold_data.get("long_tokens") if gold_data else None),
            timeout_s=240,
        )

    if args.record_gold:
        args.gold.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "short_tokens": short_res["tokens"],
            "serial_short_tokens": serial_short,
            "long_tokens": long_res["tokens"] if long_res else [],
            "matrix": matrix_out,
        }
        if captured_logits is not None:
            payload["logits"] = captured_logits
        args.gold.write_text(json.dumps(payload))

    max_gpu = max(short_res["gpu_mb"], long_res["gpu_mb"] if long_res else 0.0)
    mem_pass = (max_gpu <= args.gpu_budget_mb) if args.gpu_budget_mb > 0 else True
    short_match_pass = bool(short_fid["pass"])
    long_match_pass = True if long_res is None else (long_res["token_mismatches"] == 0)
    spec_gate = spec_res["pass"] if args.strict_spec_parity else (spec_res["returncode"] == 0 and spec_res["total"] > 0)
    fidelity_pass = bool(spec_gate and matrix_pass and logit_pass and short_match_pass and long_match_pass and mem_pass)

    exact_pct = float(short_fid["exact_match_pct"])
    if long_res is not None:
        exact_pct = round(min(exact_pct, long_res["exact_match_pct"]), 4)

    result = {
        "fidelity_pass": fidelity_pass,
        "spec_parity": spec_res,
        "short_fidelity": short_fid,
        "matrix_pass": matrix_pass,
        "logit_pass": logit_pass,
        "mem_pass": mem_pass,
        "max_logit_diff": max_logit_diff,
        "kl_divergence": kl_div,
        "exact_match_pct": exact_pct,
        "gpu_mb": max_gpu,
        "short": {k: v for k, v in short_res.items() if k != "tokens"},
        "long": ({k: v for k, v in long_res.items() if k != "tokens"} if long_res else None),
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
