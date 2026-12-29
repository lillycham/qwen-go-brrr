#!/usr/bin/env python3
"""Analyze Qwen3.5's 248,320-token vocabulary and build a 16K/32K d2t shortlist
for ultra-fast MTP drafting (cutting MTP lm_head DRAM traffic by ~7.7x-15x).

Pure CPU script (zero GPU load). Measures exact token coverage of BPE-rank +
ASCII/code-filtered shortlists across our coding/tool-use trace_suite.json
and this repository's actual C++/Metal/Python/Markdown files.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

# Special tokens required for Qwen3.5 chat/tool/thinking control flow
REQUIRED_SPECIAL_IDS = [
    248044,  # <|endoftext|>
    248045,  # <|im_start|>
    248046,  # <|im_end|>
    248058,  # <tool_call>
    248059,  # </tool_call>
    248066,  # <tool_response>
    248067,  # </tool_response>
    248068,  # <think>
    248069,  # </think>
]


def is_ascii_or_common_punct(s: str) -> bool:
    if not s:
        return False
    for ch in s:
        o = ord(ch)
        # Standard ASCII + common typographic punctuation (em-dash, curly quotes, ellipsis, arrow, etc.)
        if o < 128 or (0x2000 <= o <= 0x206F) or (0x2190 <= o <= 0x22FF):
            continue
        return False
    return True


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    vocab_size = len(tok)
    print(f"Loaded tokenizer: vocab_size={vocab_size} (model config padded to 248320)")

    # Classify ASCII/code/English vs non-ASCII directly from the fast BPE vocab dict
    # (GPT-2 byte-level BPE maps printable ASCII bytes directly or via Ġ/Ċ/ĉ).
    id_to_piece = {tid: piece for piece, tid in tok.get_vocab().items()}
    # Byte-level BPE printable-ASCII-compatible unicode chars (bytes 0x09, 0x0A, 0x0D, 0x20..0x7E)
    # In GPT-2 byte_to_unicode(): 0x21..0x7E map to themselves; 0x20->Ġ(0x0120), 0x0A->Ċ(0x010A), 0x09->ĉ(0x0109), 0x0D->č(0x010D)
    allowed_bpe_chars = set(chr(c) for c in range(0x21, 0x7F)) | {"\u0120", "\u010A", "\u0109", "\u010D"}
    ascii_ids: list[int] = []
    non_ascii_count = 0
    for tid in range(vocab_size):
        piece = id_to_piece.get(tid, "")
        if piece and all(ch in allowed_bpe_chars for ch in piece):
            ascii_ids.append(tid)
        else:
            non_ascii_count += 1

    print(f"ASCII/code/math tokens: {len(ascii_ids):6d} ({100.0 * len(ascii_ids) / vocab_size:.1f}%)")
    print(f"Non-ASCII/multilingual: {non_ascii_count:6d} ({100.0 * non_ascii_count / vocab_size:.1f}%)")

    # Build evaluation corpora:
    # 1. trace_suite.json prompts
    # 2. Real repository source files (C++/Obj-C++/Metal/Python/Markdown/Nix)
    suite = json.loads((ROOT / "bench" / "results" / "trace_suite.json").read_text())
    corpora: dict[str, list[int]] = {}
    for name, item in suite["regimes"].items():
        corpora[f"regime:{name}"] = tok.encode(item["prompt"], add_special_tokens=False)

    repo_texts = []
    for ext in ("*.mm", "*.py", "*.md", "*.nix"):
        for p in ROOT.rglob(ext):
            if ".venv" in p.parts or "build" in p.parts or "refs" in p.parts:
                continue
            repo_texts.append(p.read_text(errors="ignore"))
    corpora["repo_real_code_and_docs"] = tok.encode("\n".join(repo_texts), add_special_tokens=False)

    # Compare pure BPE-ID top-K vs ASCII-filtered BPE-ID top-K (plus required special IDs)
    for size in (8192, 16384, 32768, 49152, 65536):
        # Strategy A: Raw lowest BPE IDs + specials
        raw_set = set(range(size - len(REQUIRED_SPECIAL_IDS))) | set(REQUIRED_SPECIAL_IDS)
        # Strategy B: Lowest BPE IDs that are ASCII/code/common-punct + specials
        filt_list = sorted(set(ascii_ids[: size - len(REQUIRED_SPECIAL_IDS)]) | set(REQUIRED_SPECIAL_IDS))
        # Pad if fewer than size
        if len(filt_list) < size:
            rem = size - len(filt_list)
            s_filt = set(filt_list)
            for tid in range(vocab_size):
                if tid not in s_filt:
                    filt_list.append(tid)
                    s_filt.add(tid)
                    rem -= 1
                    if rem == 0:
                        break
        filt_set = set(filt_list[:size])

        lm_mb = size * 2560 * 4.5 / 8 / 1e6
        print(f"\n=== Shortlist K={size:5d} (Q4_g64 lm_head = {lm_mb:5.1f} MB vs 357.6 MB full -> {357.6/lm_mb:4.1f}x smaller) ===")
        for cname, ids in corpora.items():
            raw_cov = 100.0 * sum(1 for x in ids if x in raw_set) / max(1, len(ids))
            flt_cov = 100.0 * sum(1 for x in ids if x in filt_set) / max(1, len(ids))
            print(f"  {cname:25s} ({len(ids):6d} tok): raw_bpe={raw_cov:6.2f}%   ascii_bpe={flt_cov:6.2f}%")

        if size == 32768:
            out_path = ROOT / "research" / "d2t_shortlist_32k.json"
            out_path.write_text(json.dumps({"size": len(filt_list[:size]), "ids": sorted(filt_list[:size])}))
            print(f"  -> Saved 32K shortlist to {out_path}")


if __name__ == "__main__":
    main()
