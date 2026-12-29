#!/usr/bin/env python3
"""Fetch ONLY the 15 native mtp.* tensors (~241 MB BF16) from Qwen/Qwen3.5-4B
via HTTP Range requests (using the cached safetensors index + Range headers),
quantize them to Q4_G64_SPLIT with mlx, and build models/qwen35-4b-q4g64-mtp.qgb!
"""

from __future__ import annotations

import argparse
import mmap
import json
import struct
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np

from convert_qwen35 import (
    DTYPE_F32,
    DTYPE_Q4_G64_SPLIT,
    QGB_ALIGN,
    QGB_MAGIC,
    QGB_VERSION,
    align_up,
    pack_sb_half2,
    repack_u32_to_split_half,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_META = Path(
    "/Volumes/Storage/hf/hub/models--Qwen--Qwen3.5-4B/"
    "snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
)
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MTP_CACHE = ROOT / "models" / "qwen35-4b-mtp-bf16.npz"


MODEL = "Qwen/Qwen3.5-4B"


def hf_range_get(filename: str, start: int, end_inclusive: int) -> bytes:
    url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{filename}"
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end_inclusive}"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        if resp.status != 206:
            raise ValueError("Server did not honor the range request")
        data = resp.read()
    expected = end_inclusive - start + 1
    assert len(data) == expected, f"Range mismatch {len(data)} != {expected}"
    return data


def fetch_safetensors_header(filename: str) -> tuple[int, dict]:
    raw_len = hf_range_get(filename, 0, 7)
    hdr_len = struct.unpack("<Q", raw_len)[0]
    hdr_bytes = hf_range_get(filename, 8, 8 + hdr_len - 1)
    return 8 + hdr_len, json.loads(hdr_bytes.decode("utf-8"))


def fetch_mtp_bf16() -> dict[str, np.ndarray]:
    if MTP_CACHE.exists():
        print(f"Using cached {MTP_CACHE}")
        return dict(np.load(MTP_CACHE))

    idx = json.loads((RAW_META / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k.startswith("mtp."):
            by_shard.setdefault(shard, []).append(k)

    tensors: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    total_mb = 0.0
    for shard, keys in sorted(by_shard.items()):
        data_base, hdr = fetch_safetensors_header(shard)
        # Sort keys by offset and coalesce contiguous ranges to minimize HTTP round-trips!
        spans = []
        for k in keys:
            meta = hdr[k]
            s0, s1 = meta["data_offsets"]
            spans.append((s0, s1, k, meta["dtype"], meta["shape"]))
        spans.sort()

        # Fetch in coalesced chunks (gap <= 1 MB)
        groups: list[list] = []
        for sp in spans:
            if groups and sp[0] - groups[-1][-1][1] <= 1024 * 1024:
                groups[-1].append(sp)
            else:
                groups.append([sp])

        for grp in groups:
            g0 = grp[0][0]
            g1 = grp[-1][1]
            mb = (g1 - g0) / (1024 * 1024)
            total_mb += mb
            print(f"Fetching {shard} [{g0}:{g1}] ({mb:.1f} MiB, {len(grp)} tensors) ...", flush=True)
            blob = hf_range_get(shard, data_base + g0, data_base + g1 - 1)
            for s0, s1, k, dtype, shape in grp:
                raw = blob[s0 - g0 : s1 - g0]
                if dtype == "BF16":
                    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    tensors[k] = f32
                elif dtype == "F32":
                    tensors[k] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
                else:
                    raise ValueError(f"Unexpected dtype {dtype} for {k}")

    print(f"Fetched all {len(tensors)} MTP tensors ({total_mb:.1f} MiB) in {time.perf_counter() - t0:.1f}s")
    MTP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MTP_CACHE, **tensors)
    return tensors


def quantize_f32_to_q4(arr_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [N, K] float32 weight using MLX affine Q4 group_size=64."""
    w_mx = mx.array(arr_f32, dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(w_mx, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    return (
        np.array(wq, copy=False),
        np.array(sc.astype(mx.float32), copy=False),
        np.array(bi.astype(mx.float32), copy=False),
    )


def append_mtp_to_qgb(base_qgb: Path, out_qgb: Path, mtp: dict[str, np.ndarray]) -> None:
    """Read existing .qgb trunk and write a new .qgb with has_mtp=1 and all MTP tensors appended."""
    t0 = time.perf_counter()
    with base_qgb.open("rb") as src:
        raw = memoryview(mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ))
    header_fmt = "<4IQ16I2f"
    entry_fmt = "<96s2I4I4Q"
    header_size = struct.calcsize(header_fmt)
    entry_size = struct.calcsize(entry_fmt)

    hdr_vals = list(struct.unpack(header_fmt, raw[:header_size]))
    magic, ver, n_existing, resv, old_data_off = hdr_vals[:5]
    assert magic == QGB_MAGIC and ver == QGB_VERSION

    # Parse existing entries
    existing: list[tuple[str, int, tuple[int, int, int, int], bytes, bytes | None]] = []
    for i in range(n_existing):
        e_off = header_size + i * entry_size
        name_b, dtype, ndim, s0, s1, s2, s3, off, nbytes, sb_off, sb_nbytes = struct.unpack(
            entry_fmt, raw[e_off : e_off + entry_size]
        )
        name = name_b.split(b"\x00", 1)[0].decode("utf-8")
        payload = raw[off : off + nbytes]
        sb = raw[sb_off : sb_off + sb_nbytes] if sb_nbytes > 0 else None
        existing.append((name, dtype, (s0, s1, s2, s3), payload, sb))

    def add_f32_zero_centered(name: str, arr: np.ndarray) -> None:
        # ALL 7 norms in mtp.* are zero-centered (1.0 + weight)!
        folded = np.ascontiguousarray((arr + 1.0).astype(np.float32))
        print(f"  MTP norm {name:24s}: raw_mean={arr.mean():.4f} -> folded_mean={folded.mean():.4f}")
        sh = tuple(list(folded.shape) + [1] * (4 - folded.ndim))
        existing.append((name, DTYPE_F32, sh[:4], folded.tobytes(), None))

    def add_q4_mat(name: str, arr: np.ndarray) -> None:
        wq, sc, bi = quantize_f32_to_q4(arr)
        N, K = arr.shape
        packed = repack_u32_to_split_half(wq)
        sb = pack_sb_half2(sc, bi)
        existing.append((name, DTYPE_Q4_G64_SPLIT, (N, K, 1, 1), packed.tobytes(), sb.tobytes()))

    print("Packing 15 MTP tensors (folding +1.0 into all 7 zero-centered norms, fusing qkv & gate_up) ...")
    add_f32_zero_centered("mtp.pre_fc_norm_emb", mtp["mtp.pre_fc_norm_embedding.weight"])
    add_f32_zero_centered("mtp.pre_fc_norm_hid", mtp["mtp.pre_fc_norm_hidden.weight"])
    add_q4_mat("mtp.fc", mtp["mtp.fc.weight"])
    add_f32_zero_centered("mtp.input_norm", mtp["mtp.layers.0.input_layernorm.weight"])
    add_f32_zero_centered("mtp.post_norm", mtp["mtp.layers.0.post_attention_layernorm.weight"])
    add_f32_zero_centered("mtp.q_norm", mtp["mtp.layers.0.self_attn.q_norm.weight"])
    add_f32_zero_centered("mtp.k_norm", mtp["mtp.layers.0.self_attn.k_norm.weight"])
    add_f32_zero_centered("mtp.final_norm", mtp["mtp.norm.weight"])

    qkv = np.concatenate(
        [
            mtp["mtp.layers.0.self_attn.q_proj.weight"],
            mtp["mtp.layers.0.self_attn.k_proj.weight"],
            mtp["mtp.layers.0.self_attn.v_proj.weight"],
        ],
        axis=0,
    )
    add_q4_mat("mtp.qkv_proj", qkv)
    add_q4_mat("mtp.o_proj", mtp["mtp.layers.0.self_attn.o_proj.weight"])

    gate_up = np.concatenate(
        [
            mtp["mtp.layers.0.mlp.gate_proj.weight"],
            mtp["mtp.layers.0.mlp.up_proj.weight"],
        ],
        axis=0,
    )
    add_q4_mat("mtp.gate_up_proj", gate_up)
    add_q4_mat("mtp.down_proj", mtp["mtp.layers.0.mlp.down_proj.weight"])

    # Update header: num_tensors, data_offset, has_mtp=1 (index 5+14 = 19)
    n_total = len(existing)
    data_offset = align_up(header_size + n_total * entry_size)
    hdr_vals[2] = n_total
    hdr_vals[4] = data_offset
    hdr_vals[5 + 14] = 1  # cfg.has_mtp = 1

    cur_off = data_offset
    entry_bytes = bytearray()
    for name, dtype, shape, payload, sb in existing:
        off = align_up(cur_off)
        cur_off = off + len(payload)
        sb_off = 0
        sb_len = 0
        if sb is not None:
            sb_off = align_up(cur_off)
            sb_len = len(sb)
            cur_off = sb_off + sb_len
        name_b = name.encode("utf-8")
        name_padded = name_b + b"\x00" * (96 - len(name_b))
        ndim = 4 if shape[3] > 1 else (3 if shape[2] > 1 else (2 if shape[1] > 1 else 1))
        entry_bytes.extend(
            struct.pack(
                entry_fmt, name_padded, dtype, ndim,
                shape[0], shape[1], shape[2], shape[3],
                off, len(payload), sb_off, sb_len,
            )
        )

    new_hdr = struct.pack(header_fmt, *hdr_vals)
    with out_qgb.open("wb") as out_f:
        out_f.write(new_hdr)
        out_f.write(entry_bytes)
        pos = header_size + len(entry_bytes)
        for name, dtype, shape, payload, sb in existing:
            pad = align_up(pos) - pos
            if pad:
                out_f.write(b"\x00" * pad)
                pos += pad
            out_f.write(payload)
            pos += len(payload)
            if sb is not None:
                pad2 = align_up(pos) - pos
                if pad2:
                    out_f.write(b"\x00" * pad2)
                    pos += pad2
                out_f.write(sb)
                pos += len(sb)

    print(
        f"Wrote {out_qgb} ({pos / (1024**3):.3f} GiB, {n_total} tensors, has_mtp=1) "
        f"in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["4b", "9b"], default="4b")
    parser.add_argument("--raw-meta", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    if args.size == "9b":
        MODEL = "Qwen/Qwen3.5-9B"
        REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        if not args.raw_meta:
            parser.error("Provide --raw-meta with the 9B model.safetensors.index.json directory")
    RAW_META = args.raw_meta or RAW_META
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"qwen35-{args.size}"
    MTP_CACHE = args.output_dir / f"{stem}-mtp-bf16.npz"
    mtp = fetch_mtp_bf16()
    if not args.fetch_only:
        append_mtp_to_qgb(
            args.output_dir / f"{stem}-q4g64.qgb",
            args.output_dir / f"{stem}-q4g64-mtp.qgb",
            mtp,
        )
