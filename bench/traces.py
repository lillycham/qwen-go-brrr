#!/usr/bin/env python3
"""Deterministic multi-turn coding & tool-use agent traces for Qwen3.5-4B benchmarking.

Produces:
  1. Context-scaling prompts (4K, 16K, 32K, 64K tokens) built from realistic
     C++/Metal/Python repository files + tool schemas.
  2. Four distinct speculation-regime prompts:
     - copied_diff: high n-gram overlap (editing/refactoring provided code)
     - novel_code: low n-gram overlap (writing fresh Metal/C++ algorithms)
     - json_tools: structured JSON tool-call emission
     - reasoning: <think> chain-of-thought problem solving
  3. Multi-turn agent session trace that explicitly measures Longest Common
     Prefix (LCP) across turns under Qwen3.5's chat_template.jinja (including
     thinking-block stripping on new user turns vs append-only tool turns).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer


MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a file in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact target snippet with replacement code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Build and run a specific CTest or pytest target.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "filter": {"type": "string"},
                },
                "required": ["target"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a terse systems engineering coding agent working on a C++20/Metal "
    "LLM inference engine. Use the provided tools carefully, preserve numerical "
    "invariants, and produce exact code edits without filler."
)

# Realistic synthetic module templates tiled with unique symbol/module IDs so
# long-context prompts aren't trivial repeated strings (which would artificially
# inflate n-gram speculation and deflate KV entropy).
def _make_synthetic_module(idx: int) -> str:
    return f"""// File: engine/src/kernels/module_{idx:03d}.mm
#include <cstdint>
#include <cmath>
#include <array>

namespace qgb::mod_{idx:03d} {{

struct TileConfig_{idx:03d} {{
    uint32_t head_dim = 128;
    uint32_t group_size = 64;
    uint32_t simd_lanes = 32;
    uint32_t block_m = {16 + (idx % 4) * 8};
    uint32_t block_n = {32 + (idx % 3) * 16};
    float decay_floor = {1e-5 * (1 + (idx % 7)):.6e}f;
    uint32_t salt_tag = 0x{(0x9E3779B1 ^ (idx * 2654435761)) & 0xFFFFFFFF:08X}u;
}};

inline float apply_gated_decay_{idx:03d}(float prev_s, float g_val, float beta, float k_val, float v_val) {{
    const float decayed = prev_s * std::exp(g_val);
    const float pred = decayed * k_val;
    const float residual = beta * (v_val - pred);
    return decayed + k_val * residual;
}}

inline uint32_t verify_conv_window_{idx:03d}(const uint32_t* ring_offsets, uint32_t accepted, uint32_t capacity) {{
    uint32_t pos = ring_offsets[0] + accepted;
    if (pos >= capacity) {{
        pos -= capacity;
    }}
    return pos ^ {(idx * 17 + 3) & 0xFF}u;
}}

}} // namespace qgb::mod_{idx:03d}
"""


def build_context_block(tokenizer: Any, target_tokens: int, needle_module: int = 42) -> tuple[str, str]:
    """Build a realistic multi-file codebase context of ~target_tokens with an embedded needle."""
    chunks: list[str] = []
    idx = 0
    # Approximate token budget cleanly via binary-ish chunking
    while True:
        batch = "".join(_make_synthetic_module(idx + j) for j in range(8))
        chunks.append(batch)
        idx += 8
        if len(chunks) % 2 == 0:
            text = "\n".join(chunks)
            n_tok = len(tokenizer.encode(text, add_special_tokens=False))
            if n_tok >= target_tokens - 512:
                break
    full_text = "\n".join(chunks)
    # Trim cleanly by token count so we hit target_tokens tightly
    ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(ids) > target_tokens - 450:
        ids = ids[: target_tokens - 450]
    trimmed = tokenizer.decode(ids)
    expected_salt = f"0x{(0x9E3779B1 ^ (needle_module * 2654435761)) & 0xFFFFFFFF:08X}u"
    return trimmed, expected_salt


def longest_common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def build_suite(out_path: Path, context_sizes: tuple[int, ...] = (4096, 16384, 32768)) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)

    def render(messages: list[dict[str, Any]], enable_thinking: bool = False) -> tuple[str, list[int]]:
        text = tok.apply_chat_template(
            messages,
            tools=TOOL_DEFINITIONS,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        ids = tok.encode(text, add_special_tokens=False)
        return text, ids

    # 1. Context-scaling single-turn prompts (needle retrieval + edit)
    context_prompts: dict[str, Any] = {}
    for target in context_sizes:
        needle_idx = 11 if target <= 4096 else 42
        code_ctx, expected_salt = build_context_block(tok, target, needle_module=needle_idx)
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Repository snapshot:\n```cpp\n{code_ctx}\n```\n\n"
                    f"Locate `TileConfig_{needle_idx:03d}` and return ONLY a JSON object with "
                    f"keys `module`, `salt_tag`, and `block_m`."
                ),
            },
        ]
        prompt_text, ids = render(msgs, enable_thinking=False)
        context_prompts[f"ctx_{target}"] = {
            "target_tokens": target,
            "actual_tokens": len(ids),
            "expected_salt": expected_salt,
            "prompt": prompt_text,
            "max_new_tokens": 96,
        }

    # 2. Four speculation regimes (each ~2.5K-4K prompt)
    base_code, _ = build_context_block(tok, 3072, needle_module=7)
    regime_specs = {
        "copied_diff": (
            False,
            f"Source:\n```cpp\n{base_code}\n```\n\n"
            "Rewrite `module_007.mm` completely, renaming namespace `mod_007` to `mod_007_v2` "
            "and adding `bool use_fp32_state = true;` to `TileConfig_007` while keeping every "
            "other field and function signature verbatim.",
            256,
        ),
        "novel_code": (
            False,
            "Write a self-contained Metal Shading Language (MSL) compute kernel for a 32-lane "
            "SIMD-striped 128x128 FP32 Gated DeltaNet single-token update where each lane holds "
            "4 consecutive key elements per value row. Include L2 key normalization, softplus "
            "decay, residual computation, and state writeback. Output code only.",
            384,
        ),
        "json_tools": (
            False,
            f"Repository excerpt:\n```cpp\n{base_code}\n```\n\n"
            "You need to inspect `engine/src/kernels/module_003.mm` lines 1-40, then replace "
            "`decay_floor` in `module_003.mm` with `1.0e-6f`, and run CTest target `deltanet_parity`. "
            "Emit the first tool call now.",
            160,
        ),
        "reasoning": (
            True,
            "In a speculative Gated DeltaNet verifier processing known token x followed by "
            "draft tokens a, b, c, d: if a and b are accepted, c is rejected, and replacement "
            "token r is sampled, derive the exact conv1d window (k=4) and recurrent state commit "
            "boundary needed so the next step produces bit-identical output to serial decoding.",
            384,
        ),
    }

    regimes: dict[str, Any] = {}
    for name, (thinking, user_msg, max_tok) in regime_specs.items():
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt_text, ids = render(msgs, enable_thinking=thinking)
        regimes[name] = {
            "enable_thinking": thinking,
            "actual_tokens": len(ids),
            "prompt": prompt_text,
            "max_new_tokens": max_tok,
        }

    # 3. Multi-turn agent session measuring Qwen3.5 chat_template prefix invalidation
    session_ctx, _ = build_context_block(tok, 8192, needle_module=15)
    t1_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Repo context:\n```cpp\n{session_ctx}\n```\n\nCheck `module_015.mm` and fix any decay floor issues.",
        },
    ]
    # Assistant emits reasoning + tool call
    assistant_t1 = {
        "role": "assistant",
        "reasoning_content": (
            "The user wants me to check module_015.mm for decay floor issues. "
            "Let me read engine/src/kernels/module_015.mm lines 1 to 40 first."
        ),
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": {"path": "engine/src/kernels/module_015.mm", "start_line": 1, "end_line": 40},
                },
            }
        ],
    }
    tool_r1 = {
        "role": "tool",
        "name": "read_file",
        "content": _make_synthetic_module(15),
    }
    t2_msgs = t1_msgs + [assistant_t1, tool_r1]

    # Assistant responds with reasoning + final answer (completing user turn 1)
    assistant_t2 = {
        "role": "assistant",
        "reasoning_content": (
            "I inspected module_015.mm. The decay_floor is 2.0e-5f and apply_gated_decay_015 "
            "already uses std::exp(g_val) cleanly."
        ),
        "content": "Inspected `module_015.mm`; `decay_floor` is `2.0e-5f` and the decay update is valid.",
    }
    # New user turn arrives -> triggers Qwen3.5 chat_template.jinja thinking-block stripping!
    user_t3 = {
        "role": "user",
        "content": "Now update `block_m` in `TileConfig_015` from 40 to 32 using `edit_file`.",
    }
    t3_msgs = t2_msgs + [assistant_t2, user_t3]

    # Tool result after edit
    assistant_t3 = {
        "role": "assistant",
        "reasoning_content": "Calling edit_file on module_015.mm to change block_m to 32.",
        "content": "",
        "tool_calls": [
            {
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": {
                        "path": "engine/src/kernels/module_015.mm",
                        "target": "uint32_t block_m = 40;",
                        "replacement": "uint32_t block_m = 32;",
                    },
                },
            }
        ],
    }
    tool_r2 = {
        "role": "tool",
        "name": "edit_file",
        "content": json.dumps({"status": "ok", "lines_changed": 1}),
    }
    t4_msgs = t3_msgs + [assistant_t3, tool_r2]

    multi_turn: list[dict[str, Any]] = []
    prev_ids: list[int] | None = None
    for label, msgs in [
        ("turn1_user_initial", t1_msgs),
        ("turn2_tool_append", t2_msgs),
        ("turn3_new_user_after_think", t3_msgs),
        ("turn4_tool_append_2", t4_msgs),
    ]:
        p_text, ids = render(msgs, enable_thinking=True)
        lcp = longest_common_prefix_len(prev_ids, ids) if prev_ids is not None else 0
        invalidated = (len(prev_ids) - lcp) if prev_ids is not None else 0
        multi_turn.append(
            {
                "label": label,
                "actual_tokens": len(ids),
                "lcp_with_prev": lcp,
                "invalidated_prev_tokens": invalidated,
                "delta_new_tokens": len(ids) - lcp,
                "prompt": p_text,
                "max_new_tokens": 128,
            }
        )
        prev_ids = ids

    suite = {
        "model_id": MODEL_ID,
        "model_rev": MODEL_REV,
        "context_prompts": context_prompts,
        "regimes": regimes,
        "multi_turn_session": multi_turn,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(suite, indent=2))
    return suite


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results" / "trace_suite.json"
    suite = build_suite(out)
    print(f"Wrote {out}")
    print("\n=== Context Scaling Prompts ===")
    for k, v in suite["context_prompts"].items():
        print(f"  {k:12s}: {v['actual_tokens']:6d} tokens (needle={v['expected_salt']})")
    print("\n=== Speculation Regimes ===")
    for k, v in suite["regimes"].items():
        print(f"  {k:12s}: {v['actual_tokens']:6d} tokens (thinking={v['enable_thinking']})")
    print("\n=== Multi-Turn Prefix Invalidation Probe ===")
    for turn in suite["multi_turn_session"]:
        print(
            f"  {turn['label']:28s}: total={turn['actual_tokens']:5d}  "
            f"lcp={turn['lcp_with_prev']:5d}  invalidated={turn['invalidated_prev_tokens']:4d}  "
            f"to_prefill={turn['delta_new_tokens']:5d}"
        )
