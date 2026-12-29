#!/usr/bin/env python3
"""Record exact K=0 serial greedy truth (`serial_short_tokens`) into swarm/gold/*.json
from the baseline engine on M4 and M1 in parallel (holding runner/GPU locks).
"""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm.config import SWARM_DIR, ensure_prompts_files, load_config
from swarm.device_bench import run_serial_short
from swarm.runner import build_candidate, ensure_verifier_worktree, file_lock, remote_m1_gpu_lock


def _record_m4(cfg, binary: Path, shader: Path, short_prompts: list[list[int]], force: bool = False) -> None:
    with file_lock(cfg.locks_dir / "m4_gpu.lock"):
        for ck in ("4b", "9b"):
            model = cfg.checkpoints[ck].resolve_local()
            if not model:
                continue
            gp = cfg.gold_dir / f"{ck}_m4.json"
            data = json.loads(gp.read_text()) if gp.exists() else {}
            if data.get("serial_short_tokens") and not force:
                continue
            data["serial_short_tokens"] = run_serial_short(
                str(binary), str(shader), str(model), short_prompts, cfg.short_gen_tokens, cfg.checkpoints[ck].max_seq_short
            )
            gp.write_text(json.dumps(data))
            print(f"[serial-gold] recorded {gp.name}", flush=True)


def _record_m1(cfg, binary: Path, shader: Path, short_p: Path, force: bool = False) -> None:
    if not cfg.m1_host or cfg.m1_host.lower() in ("none", "off", "disabled"):
        return
    rdir = cfg.m1_remote_dir
    with remote_m1_gpu_lock(cfg.m1_host):
        subprocess.run(["ssh", "-o", "BatchMode=yes", cfg.m1_host, f"mkdir -p ~/{rdir}/prompts"], check=True)
        for src, dst in (
            (binary, f"{cfg.m1_host}:~/{rdir}/qgb_engine"),
            (shader, f"{cfg.m1_host}:~/{rdir}/qwen35.metal"),
            (SWARM_DIR / "device_bench.py", f"{cfg.m1_host}:~/{rdir}/device_bench.py"),
            (short_p, f"{cfg.m1_host}:~/{rdir}/prompts/short_prompts.json"),
        ):
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(src), dst], check=True)

        for ck in ("4b", "9b"):
            gp = cfg.gold_dir / f"{ck}_m1.json"
            data = json.loads(gp.read_text()) if gp.exists() else {}
            if data.get("serial_short_tokens") and not force:
                continue
            model = cfg.checkpoints[ck].remote_m1_path
            py = (
                f"import json, sys; sys.path.insert(0, '/Users/lcham/{rdir}'); "
                f"import device_bench as db; "
                f"ps = json.loads(open('/Users/lcham/{rdir}/prompts/short_prompts.json').read()); "
                f"print(json.dumps(db.run_serial_short('/Users/lcham/{rdir}/qgb_engine', "
                f"'/Users/lcham/{rdir}/qwen35.metal', '{model}'.replace('~', '/Users/lcham'), ps, {cfg.short_gen_tokens}, {cfg.checkpoints[ck].max_seq_short})))"
            )
            res = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", cfg.m1_host, f"chmod +x ~/{rdir}/qgb_engine && {cfg.m1_python_cmd} -c {json.dumps(py)}"],
                capture_output=True, text=True, timeout=240, check=True,
            )
            lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
            data["serial_short_tokens"] = json.loads(lines[-1])
            gp.write_text(json.dumps(data))
            print(f"[serial-gold] recorded {gp.name}", flush=True)


def main() -> int:
    force = "--force" in sys.argv[1:]
    cfg = load_config()
    short_p, _ = ensure_prompts_files(cfg.prompts_dir)
    short_prompts = json.loads(short_p.read_text())
    with file_lock(cfg.locks_dir / "runner.lock"):
        wt = ensure_verifier_worktree(cfg, cfg.shared_branch)
        ok, binary, _, err = build_candidate(wt)
        if not ok:
            raise RuntimeError(f"Failed building {cfg.shared_branch}: {err}")
        shader = wt / "engine" / "shaders" / "qwen35.metal"
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f4 = pool.submit(_record_m4, cfg, binary, shader, short_prompts, force)
            f1 = pool.submit(_record_m1, cfg, binary, shader, short_p, force)
            f4.result()
            f1.result()
    print("[serial-gold] complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
