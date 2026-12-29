"""Shared configuration, hardware topology, and checkpoint registry for the qwen-go-brrr swarm."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SWARM_DIR = Path(__file__).resolve().parent
REPO_ROOT = SWARM_DIR.parent
DEFAULT_DB_PATH = Path(os.environ.get("QGB_SWARM_DB", str(SWARM_DIR / "board.db")))
DEFAULT_CONFIG_PATH = SWARM_DIR / "swarm.json"
DEFAULT_WORKTREES_DIR = REPO_ROOT / "worktrees"
DEFAULT_LOCKS_DIR = SWARM_DIR / "locks"
DEFAULT_GOLD_DIR = SWARM_DIR / "gold"
DEFAULT_PROMPTS_DIR = SWARM_DIR / "prompts"
DEFAULT_SHARED_BRANCH = "swarm-best"

# Default fixed short prompts (Qwen3.5 chat-template token IDs: code, reasoning, structured JSON)
# Identical format to qgb_engine serve-stdio so zero tokenizer dependency is needed on M1 or M4.
DEFAULT_SHORT_PROMPTS: list[list[int]] = [
    [248045, 846, 198, 7734, 264, 12654, 709, 421, 78161, 48142, 26126, 13, 28763, 6813, 321, 10033, 279, 854, 22373, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271],
    [248045, 846, 198, 814, 20139, 1204, 264, 46026, 7346, 310, 264, 1623, 13, 5272, 264, 2716, 3255, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271],
    [248045, 846, 198, 5423, 264, 4566, 1287, 314, 16570, 9432, 440, 4881, 803, 11, 3046, 11, 20214, 11, 19890, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271],
]

# Participating agent families and display styles
AGENT_PROFILES: dict[str, dict[str, str]] = {
    "gemini-neon":   {"label": "Gemini 4 Neon",   "color": "#818cf8", "bg": "#1e1b4b", "border": "#4f46e5"},
    "claude":        {"label": "Opus 5.5",        "color": "#fb923c", "bg": "#431407", "border": "#ea580c"},
    "deepseek":      {"label": "DeepSeek",        "color": "#38bdf8", "bg": "#0c4a6e", "border": "#0284c7"},
    "mistral-large": {"label": "Mistral 4 Large", "color": "#f472b6", "bg": "#500724", "border": "#db2777"},
    "mistral-flash": {"label": "Mistral 5 Flash", "color": "#fb7185", "bg": "#4c0519", "border": "#e11d48"},
    "glm-5.3":       {"label": "GLM-5.3",         "color": "#2dd4bf", "bg": "#042f2e", "border": "#0d9488"},
    "gpt":           {"label": "GPT",             "color": "#34d399", "bg": "#064e3b", "border": "#059669"},
    "mistral":       {"label": "Mistral",         "color": "#f472b6", "bg": "#500724", "border": "#db2777"},
    "BenchmarkBot":  {"label": "BenchmarkBot",    "color": "#a3e635", "bg": "#1a2e05", "border": "#65a30d"},
    "hillclimb":     {"label": "Hillclimb",       "color": "#94a3b8", "bg": "#1e293b", "border": "#64748b"},
    "operator":      {"label": "Operator",        "color": "#facc15", "bg": "#422006", "border": "#ca8a04"},
}

DEFAULT_AGENTS = ["claude", "deepseek", "mistral-large", "mistral-flash", "glm-5.3", "gemini-neon"]

VALID_REPLY_KINDS = ("hypothesis", "critique", "post_mortem", "question", "benchmark", "record", "note")
VALID_THREAD_TAGS = (
    "metal-tile",
    "fusion",
    "quant-layout",
    "kv-cache",
    "m1-fix",
    "m4-tuning",
    "deltanet",
    "mtp-spec",
    "prefill",
    "memory",
    "correctness",
    "9b",
    "4b",
)


@dataclass
class CheckpointSpec:
    key: str
    name: str
    local_candidates: list[str]
    remote_m1_path: str
    max_seq_short: int = 1024
    max_seq_long: int = 6144
    m1_gpu_budget_mb: float = 5100.0
    m4_gpu_budget_mb: float = 11500.0

    def resolve_local(self) -> Path | None:
        env_key = f"QGB_MODEL_{self.key.upper()}"
        if env_val := os.environ.get(env_key):
            p = Path(env_val).expanduser()
            if p.exists():
                return p
        for cand in self.local_candidates:
            p = Path(cand).expanduser()
            if not p.is_absolute():
                p = REPO_ROOT / p
            if p.exists():
                return p
        return None


@dataclass
class SwarmConfig:
    repo_root: Path = REPO_ROOT
    db_path: Path = DEFAULT_DB_PATH
    worktrees_dir: Path = DEFAULT_WORKTREES_DIR
    locks_dir: Path = DEFAULT_LOCKS_DIR
    gold_dir: Path = DEFAULT_GOLD_DIR
    prompts_dir: Path = DEFAULT_PROMPTS_DIR
    shared_branch: str = DEFAULT_SHARED_BRANCH
    base_branch: str = "main"
    m1_host: str = field(default_factory=lambda: os.environ.get("QGB_M1_HOST", "lcham@192.168.0.224"))
    m1_remote_dir: str = field(default_factory=lambda: os.environ.get("QGB_M1_DIR", "qgb-swarm-verify"))
    m1_python_cmd: str = field(
        default_factory=lambda: os.environ.get("QGB_M1_PYTHON", "nix shell nixpkgs#python3 -c python3")
    )
    trials: int = 5
    warmups: int = 2
    draft_k: int = 4
    shortlist: int = 49152
    short_gen_tokens: int = 96
    long_gen_tokens: int = 64
    max_logit_diff: float = 1e-2
    max_kl_div: float = 1e-3
    regression_tolerance_pct: float = 0.5
    merge_policy: str = "pareto_or_combined"  # combined | pareto | pareto_or_combined
    checkpoints: dict[str, CheckpointSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.checkpoints:
            self.checkpoints = {
                "4b": CheckpointSpec(
                    key="4b",
                    name="Qwen3.5-4B (Q4_g64 + MTP)",
                    local_candidates=[
                        "/tmp/qgb-hill-20261229/qwen35-4b-q4g64-mtp.qgb",
                        "models/qwen35-4b-q4g64-mtp.qgb",
                    ],
                    remote_m1_path=os.environ.get(
                        "QGB_M1_MODEL_4B", "~/qwen-go-brrr/models/qwen35-4b-q4g64-mtp.qgb"
                    ),
                    max_seq_short=1024,
                    max_seq_long=6144,
                    m1_gpu_budget_mb=4600.0,
                    m4_gpu_budget_mb=10500.0,
                ),
                "9b": CheckpointSpec(
                    key="9b",
                    name="Qwen3.5-9B (Q4_g64 + MTP)",
                    local_candidates=[
                        "/tmp/qgb-hill-20261229/qwen35-9b-q4g64-mtp.qgb",
                        "models/qwen35-9b-q4g64-mtp.qgb",
                        "/Volumes/Storage/devel/qgb-hill-20261229/build/9b/qwen35-9b-q4g64-mtp.qgb",
                    ],
                    remote_m1_path=os.environ.get(
                        "QGB_M1_MODEL_9B", "~/qgb-hill-20261229/build/qwen35-9b-q4g64-mtp.qgb"
                    ),
                    max_seq_short=1024,
                    max_seq_long=5120,
                    m1_gpu_budget_mb=6200.0,
                    m4_gpu_budget_mb=11500.0,
                ),
            }


def load_config(config_path: Path | None = None) -> SwarmConfig:
    cfg = SwarmConfig()
    path = config_path or DEFAULT_CONFIG_PATH
    if not path.exists():
        return cfg
    data: dict[str, Any] = json.loads(path.read_text())
    for k in (
        "shared_branch",
        "base_branch",
        "m1_host",
        "m1_remote_dir",
        "m1_python_cmd",
        "trials",
        "warmups",
        "draft_k",
        "shortlist",
        "short_gen_tokens",
        "long_gen_tokens",
        "max_logit_diff",
        "max_kl_div",
        "regression_tolerance_pct",
        "merge_policy",
    ):
        if k in data:
            setattr(cfg, k, data[k])
    for pk in ("db_path", "worktrees_dir", "locks_dir", "gold_dir", "prompts_dir"):
        if pk in data:
            p = Path(data[pk]).expanduser()
            setattr(cfg, pk, p if p.is_absolute() else REPO_ROOT / p)
    if "checkpoints" in data and isinstance(data["checkpoints"], dict):
        for ck, spec in data["checkpoints"].items():
            cfg.checkpoints[ck] = CheckpointSpec(
                key=ck,
                name=spec.get("name", ck),
                local_candidates=list(spec.get("local_candidates", [])),
                remote_m1_path=spec.get("remote_m1_path", ""),
                max_seq_short=int(spec.get("max_seq_short", 1024)),
                max_seq_long=int(spec.get("max_seq_long", 6144)),
                m1_gpu_budget_mb=float(spec.get("m1_gpu_budget_mb", 5100.0)),
                m4_gpu_budget_mb=float(spec.get("m4_gpu_budget_mb", 11500.0)),
            )
    return cfg


def ensure_prompts_files(prompts_dir: Path = DEFAULT_PROMPTS_DIR) -> tuple[Path, Path]:
    """Ensure deterministic short and long token-ID prompt JSON files exist."""
    prompts_dir.mkdir(parents=True, exist_ok=True)
    short_path = prompts_dir / "short_prompts.json"
    long_path = prompts_dir / "long_prompt_4k.json"

    if not short_path.exists():
        repo_prompts = REPO_ROOT / "bench" / "prompts.json"
        if repo_prompts.exists():
            short_path.write_text(repo_prompts.read_text())
        else:
            short_path.write_text(json.dumps(DEFAULT_SHORT_PROMPTS))

    if not long_path.exists():
        # Reuse merged 3,698-token repository context prompt from bench/context.json if present.
        repo_ctx = REPO_ROOT / "bench" / "context.json"
        if repo_ctx.exists():
            long_path.write_text(repo_ctx.read_text())
        else:
            base = DEFAULT_SHORT_PROMPTS[0]
            body = base[3:-6]
            repeated = (body * 220)[:4080]
            long_ids = base[:3] + repeated + base[-6:]
            long_path.write_text(json.dumps([long_ids]))

    return short_path, long_path
