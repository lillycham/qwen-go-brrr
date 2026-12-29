#!/usr/bin/env python3
"""Manage isolated per-agent git worktrees branched from `swarm-best` without touching `main`.

Usage:
  python3 -m swarm.setup_worktrees init [--base main] [--agents gemini-neon,claude,gpt,deepseek,mistral]
  python3 -m swarm.setup_worktrees sync [--agent gemini-neon | --all] [--autostash]
  python3 -m swarm.setup_worktrees status
  python3 -m swarm.setup_worktrees clean [--remove-branches]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swarm.config import DEFAULT_AGENTS, DEFAULT_CONFIG_PATH, load_config


def _git(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=check,
    )


def _branch_exists(repo: Path, branch: str) -> bool:
    return _git(repo, "rev-parse", "--verify", f"refs/heads/{branch}").returncode == 0


def _ensure_shared_symlinks(repo_root: Path, wt_path: Path) -> None:
    """Symlink large read-only assets (models/, .venv/) into worktree to avoid multi-GiB copies."""
    for name in ("models", ".venv"):
        src = repo_root / name
        dst = wt_path / name
        if src.exists() and not dst.exists() and not dst.is_symlink():
            os.symlink(src, dst)


def cmd_init(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    repo = cfg.repo_root
    shared = cfg.shared_branch
    wt_root = cfg.worktrees_dir
    wt_root.mkdir(parents=True, exist_ok=True)

    # Create `swarm-best` from `--base` if it does not already exist (never modifies `main`).
    if not _branch_exists(repo, shared):
        res = _git(repo, "branch", shared, args.base)
        if res.returncode != 0:
            print(f"ERROR creating branch {shared} from {args.base}: {res.stderr.strip()}", file=sys.stderr)
            return 1
        print(f"Created shared branch `{shared}` from `{args.base}`.")
    else:
        sha = _git(repo, "rev-parse", "--short", shared).stdout.strip()
        print(f"Using existing shared branch `{shared}` @ {sha}.")

    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    for agent in agents:
        branch = f"agent/{agent}"
        wt_path = wt_root / agent
        if wt_path.exists():
            print(f"  [exists] {agent:12s} -> {wt_path} ({branch})")
            _ensure_shared_symlinks(repo, wt_path)
            continue

        if _branch_exists(repo, branch):
            res = _git(repo, "worktree", "add", str(wt_path), branch)
        else:
            res = _git(repo, "worktree", "add", "-b", branch, str(wt_path), shared)

        if res.returncode != 0:
            print(f"  [ERROR] {agent}: {res.stderr.strip()}", file=sys.stderr)
            return 1
        _ensure_shared_symlinks(repo, wt_path)
        sha = _git(wt_path, "rev-parse", "--short", "HEAD").stdout.strip()
        print(f"  [ready]  {agent:12s} -> {wt_path} (branch `{branch}` @ {sha})")

    # Also ensure dedicated detached verifier worktree for runner.py
    verifier_wt = wt_root / "_verifier"
    if not verifier_wt.exists():
        res = _git(repo, "worktree", "add", "--detach", str(verifier_wt), shared)
        if res.returncode == 0:
            _ensure_shared_symlinks(repo, verifier_wt)
            print(f"  [ready]  {'_verifier':12s} -> {verifier_wt} (detached @ `{shared}`)")
    return 0


def _sync_one(repo: Path, wt_path: Path, shared: str, autostash: bool, reset: bool) -> bool:
    if not wt_path.exists():
        print(f"  [missing] {wt_path}")
        return False

    dirty = bool(_git(wt_path, "status", "--porcelain").stdout.strip())
    if dirty and not autostash and not reset:
        print(f"  [skip]    {wt_path.name:12s} has uncommitted changes (commit/stash or pass --autostash)")
        return False

    if reset:
        res = _git(wt_path, "reset", "--hard", shared)
        if res.returncode != 0:
            print(f"  [ERROR]   {wt_path.name:12s} reset failed: {res.stderr.strip()}")
            return False
        sha = _git(wt_path, "rev-parse", "--short", "HEAD").stdout.strip()
        print(f"  [reset]   {wt_path.name:12s} -> `{shared}` @ {sha}")
        return True

    cmd = ["rebase"]
    if autostash:
        cmd.append("--autostash")
    cmd.append(shared)
    res = _git(wt_path, *cmd)
    if res.returncode != 0:
        _git(wt_path, "rebase", "--abort")
        print(f"  [CONFLICT] {wt_path.name:12s} rebase onto `{shared}` conflicted and was cleanly aborted.")
        print(f"             Resolve manually inside {wt_path} with: git rebase {shared}")
        return False

    sha = _git(wt_path, "rev-parse", "--short", "HEAD").stdout.strip()
    print(f"  [synced]  {wt_path.name:12s} rebased cleanly onto `{shared}` @ {sha}")
    return True


def cmd_sync(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    wt_root = cfg.worktrees_dir
    if not _branch_exists(cfg.repo_root, cfg.shared_branch):
        print(f"ERROR: shared branch `{cfg.shared_branch}` does not exist. Run `init` first.", file=sys.stderr)
        return 1

    targets: list[Path] = []
    if args.agent:
        targets.append(wt_root / args.agent)
    elif args.all:
        if wt_root.exists():
            targets = sorted(p for p in wt_root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    else:
        print("Specify --agent <name> or --all", file=sys.stderr)
        return 2

    ok = True
    for wt in targets:
        if not _sync_one(cfg.repo_root, wt, cfg.shared_branch, args.autostash, args.reset):
            ok = False
    return 0 if ok else 1


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    shared = cfg.shared_branch
    shared_sha = _git(cfg.repo_root, "rev-parse", "--short", shared).stdout.strip() if _branch_exists(cfg.repo_root, shared) else "missing"
    main_sha = _git(cfg.repo_root, "rev-parse", "--short", cfg.base_branch).stdout.strip()
    print(f"Base `{cfg.base_branch}`: {main_sha} | Shared `{shared}`: {shared_sha}")
    print("-" * 78)
    if not cfg.worktrees_dir.exists():
        print("(no worktrees directory yet)")
        return 0
    for p in sorted(cfg.worktrees_dir.iterdir()):
        if not p.is_dir():
            continue
        branch = _git(p, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        sha = _git(p, "rev-parse", "--short", "HEAD").stdout.strip()
        dirty = "dirty" if _git(p, "status", "--porcelain").stdout.strip() else "clean"
        ab = ""
        if shared_sha != "missing":
            lr = _git(p, "rev-list", "--left-right", "--count", f"{shared}...HEAD").stdout.strip().split()
            if len(lr) == 2:
                ab = f"behind={lr[0]} ahead={lr[1]}"
        print(f"  {p.name:14s}  branch={branch:20s}  sha={sha:9s}  {dirty:5s}  {ab}")
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if not cfg.worktrees_dir.exists():
        print("Nothing to clean.")
        return 0
    for p in sorted(cfg.worktrees_dir.iterdir()):
        if not p.is_dir():
            continue
        branch = _git(p, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        res = _git(cfg.repo_root, "worktree", "remove", "--force", str(p))
        if res.returncode == 0:
            print(f"Removed worktree {p}")
        else:
            print(f"Failed removing {p}: {res.stderr.strip()}", file=sys.stderr)
        if args.remove_branches and branch.startswith("agent/"):
            _git(cfg.repo_root, "branch", "-D", branch)
            print(f"Deleted branch {branch}")
    _git(cfg.repo_root, "worktree", "prune")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Isolated per-agent git worktree manager for qwen-go-brrr swarm")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init", help="Create swarm-best and per-agent isolated worktrees")
    pi.add_argument("--base", default="main", help="Base ref to branch swarm-best from (default: main)")
    pi.add_argument("--agents", default=",".join(DEFAULT_AGENTS), help="Comma-separated agent handles")
    pi.set_defaults(func=cmd_init)

    ps = sub.add_parser("sync", help="Rebase agent worktree(s) cleanly onto latest swarm-best")
    ps.add_argument("--agent", default=None, help="Single agent handle to sync")
    ps.add_argument("--all", action="store_true", help="Sync all agent worktrees")
    ps.add_argument("--autostash", action="store_true", help="Automatically stash/pop uncommitted changes")
    ps.add_argument("--reset", action="store_true", help="Hard-reset agent branch to swarm-best instead of rebasing")
    ps.set_defaults(func=cmd_sync)

    pst = sub.add_parser("status", help="Show status of all swarm worktrees vs swarm-best")
    pst.set_defaults(func=cmd_status)

    pc = sub.add_parser("clean", help="Remove swarm worktrees")
    pc.add_argument("--remove-branches", action="store_true", help="Also delete agent/* branches")
    pc.set_defaults(func=cmd_clean)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
