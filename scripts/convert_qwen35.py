#!/usr/bin/env python3
"""Convert mlx-community/Qwen3.5-4B-MLX-4bit into a zero-copy mmap-able .qgb file
(vision stripped, Q4_0 split-half nibble packing for register-direct Metal MMA,
fused qkvzba / qkv / gate_up projections, interleaved half2 scale+bias) AND dump
an exact layer-by-layer numerical parity reference from mlx-lm on identical weights!
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
MLX_DIR = Path(
    "/Volumes/Storage/hf/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/"
    "snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3"
)

QGB_MAGIC = 0x31424751
QGB_VERSION = 1
QGB_ALIGN = 64

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q4_G64_SPLIT = 2


def align_up(x: int, a: int = QGB_ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


def bf16_bytes_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def read_tensor_f32(f, key: str) -> np.ndarray:
    t = f.get_tensor(key)
    if t.dtype == np.float32:
        return t
    if t.dtype == np.float16:
        return t.astype(np.float32)
    # safetensors numpy framework returns bfloat16? Wait: numpy has no native bf16!
    raise TypeError(f"Unexpected dtype {t.dtype} for {key}")


def repack_u32_to_split_half(w_u32: np.ndarray) -> np.ndarray:
    """Repack MLX packed uint32 [N, K/8] (consecutive nibbles w0..w7 in each u32)
    into Q4_0 split-half layout per 32-weight sub-block:
      byte j = (lo = w[j], hi = w[j+16]) for j = 0..15.
    Vectorized in pure NumPy (~2s for the entire 4B model!).
    """
    N, K8 = w_u32.shape
    K = K8 * 8
    assert K % 64 == 0
    # Unpack bytes: each u32 has 4 bytes -> [N, K/2] uint8, where byte b has (w[2b], w[2b+1])
    raw_bytes = np.ascontiguousarray(w_u32).view(np.uint8).reshape(N, K // 32, 16)
    lo = raw_bytes & 0x0F  # w[0, 2, 4, ..., 30]
    hi = raw_bytes >> 4    # w[1, 3, 5, ..., 31]
    # Interleave to w32: [N, K/32, 32]
    w32 = np.empty((N, K // 32, 32), dtype=np.uint8)
    w32[:, :, 0::2] = lo
    w32[:, :, 1::2] = hi
    # Repack split-half: byte j = (w[j] | (w[j+16] << 4)) for j=0..15
    packed = (w32[:, :, :16] | (w32[:, :, 16:] << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed).reshape(N, K // 2)


def pack_sb_half2(scales_f32: np.ndarray, biases_f32: np.ndarray) -> np.ndarray:
    """Interleave [N, K/64] scales & biases into contiguous [N, K/64, 2] float16 (half2)."""
    s16 = scales_f32.astype(np.float16)
    b16 = biases_f32.astype(np.float16)
    out = np.empty((*s16.shape, 2), dtype=np.float16)
    out[..., 0] = s16
    out[..., 1] = b16
    return np.ascontiguousarray(out)


def convert_mlx_to_qgb(out_path: Path) -> None:
    t0 = time.perf_counter()
    cfg_raw = json.loads((MLX_DIR / "config.json").read_text())
    tc = cfg_raw["text_config"]
    quant = cfg_raw.get("quantization", {})
    if (quant.get("bits"), quant.get("group_size"), quant.get("mode", "affine")) != (4, 64, "affine"):
        raise ValueError("Expected affine Q4 weights with groups of 64")
    index = MLX_DIR / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    weights = {}
    for shard in sorted(shards):
        weights.update(mx.load(str(MLX_DIR / shard)))

    def get_f32(k: str) -> np.ndarray:
        return np.array(weights[k].astype(mx.float32), copy=False)

    def get_u32(k: str) -> np.ndarray:
        return np.array(weights.pop(k), copy=False)

    # Sanity-check norm conventions in MLX-4bit checkpoint!
    norm0 = get_f32("language_model.model.layers.0.input_layernorm.weight")
    gnorm0 = get_f32("language_model.model.layers.0.linear_attn.norm.weight")
    qnorm3 = get_f32("language_model.model.layers.3.self_attn.q_norm.weight")
    print(
        f"Norm means check -> input_layernorm0={norm0.mean():.4f}, "
        f"linear_attn.norm0={gnorm0.mean():.4f}, q_norm3={qnorm3.mean():.4f}"
    )
    # In mlx-community/Qwen3.5-4B-MLX-4bit, +1.0 was already folded at conversion if mean ~ 1.0!
    assert norm0.mean() > 0.5, f"Expected pre-folded norm (mean~1), got {norm0.mean()}"

    # Collect output tensors: (name, dtype, shape4, payload_bytes, sb_bytes_or_None)
    entries: list[tuple[str, int, tuple[int, int, int, int], bytes | memoryview, memoryview | None]] = []

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr.astype(np.float32))
        sh = tuple(list(a.shape) + [1] * (4 - a.ndim))
        entries.append((name, DTYPE_F32, sh[:4], a.tobytes(), None))

    def add_q4(name: str, w_u32: np.ndarray, sc_f32: np.ndarray, bi_f32: np.ndarray) -> None:
        N = w_u32.shape[0]
        K = w_u32.shape[1] * 8
        # Bound scratch space for the 248k-row embedding and output matrices.
        packed = np.empty((N, K // 2), dtype=np.uint8)
        for start in range(0, N, 4096):
            rows = slice(start, start + 4096)
            packed[rows] = repack_u32_to_split_half(w_u32[rows])
        sb = pack_sb_half2(sc_f32, bi_f32)
        entries.append((name, DTYPE_Q4_G64_SPLIT, (N, K, 1, 1), memoryview(packed).cast("B"), memoryview(sb).cast("B")))

    def add_q4_key(out_name: str, prefix: str) -> None:
        add_q4(out_name, get_u32(f"{prefix}.weight"), get_f32(f"{prefix}.scales"), get_f32(f"{prefix}.biases"))

    def add_q4_fused(out_name: str, prefixes: list[str]) -> None:
        ws = np.concatenate([get_u32(f"{p}.weight") for p in prefixes], axis=0)
        ss = np.concatenate([get_f32(f"{p}.scales") for p in prefixes], axis=0)
        bs = np.concatenate([get_f32(f"{p}.biases") for p in prefixes], axis=0)
        add_q4(out_name, ws, ss, bs)

    # 1. Embeddings (tied to lm_head on 4B!) + final norm
    add_q4_key("embed_tokens", "language_model.model.embed_tokens")
    if not cfg_raw.get("tie_word_embeddings", True):
        add_q4_key("lm_head", "language_model.lm_head")
    add_f32("final_norm", get_f32("language_model.model.norm.weight"))

    # 2. All 32 layers
    n_layers = tc["num_hidden_layers"]
    interval = tc["full_attention_interval"]
    for i in range(n_layers):
        lp = f"language_model.model.layers.{i}"
        is_full = ((i + 1) % interval == 0)

        add_f32(f"L{i}.input_norm", get_f32(f"{lp}.input_layernorm.weight"))
        add_f32(f"L{i}.post_norm", get_f32(f"{lp}.post_attention_layernorm.weight"))

        if is_full:
            # Fuse q_proj (8192) + k_proj (1024) + v_proj (1024) -> [10240, D]
            add_q4_fused(
                f"L{i}.qkv_proj",
                [f"{lp}.self_attn.q_proj", f"{lp}.self_attn.k_proj", f"{lp}.self_attn.v_proj"],
            )
            add_f32(f"L{i}.q_norm", get_f32(f"{lp}.self_attn.q_norm.weight"))
            add_f32(f"L{i}.k_norm", get_f32(f"{lp}.self_attn.k_norm.weight"))
            add_q4_key(f"L{i}.o_proj", f"{lp}.self_attn.o_proj")
        else:
            # Fuse in_proj_qkv (8192) + in_proj_z (4096) + in_proj_a (32) + in_proj_b (32) -> [12352, D]
            add_q4_fused(
                f"L{i}.qkvzba_proj",
                [
                    f"{lp}.linear_attn.in_proj_qkv",
                    f"{lp}.linear_attn.in_proj_z",
                    f"{lp}.linear_attn.in_proj_a",
                    f"{lp}.linear_attn.in_proj_b",
                ],
            )
            # conv1d: [8192, 4, 1] -> [8192, 4] F32
            conv_w = get_f32(f"{lp}.linear_attn.conv1d.weight").reshape(8192, 4)
            add_f32(f"L{i}.conv1d", conv_w)
            add_f32(f"L{i}.A_log", get_f32(f"{lp}.linear_attn.A_log"))
            add_f32(f"L{i}.dt_bias", get_f32(f"{lp}.linear_attn.dt_bias"))
            add_f32(f"L{i}.gdn_norm", get_f32(f"{lp}.linear_attn.norm.weight"))
            add_q4_key(f"L{i}.out_proj", f"{lp}.linear_attn.out_proj")

        # Fuse mlp.gate_proj (9216) + mlp.up_proj (9216) -> [18432, D]
        add_q4_fused(f"L{i}.gate_up_proj", [f"{lp}.mlp.gate_proj", f"{lp}.mlp.up_proj"])
        add_q4_key(f"L{i}.down_proj", f"{lp}.mlp.down_proj")

    # Compute file layout (64-byte aligned payloads)
    header_fmt = "<4IQ16I2f"
    entry_fmt = "<96s2I4I4Q"
    header_size = struct.calcsize(header_fmt)
    entry_size = struct.calcsize(entry_fmt)
    assert header_size == 96, f"header_size={header_size}"
    assert entry_size == 152, f"entry_size={entry_size}"

    data_offset = align_up(header_size + len(entries) * entry_size)
    cur_off = data_offset
    entry_bytes = bytearray()

    for name, dtype, shape, payload, sb in entries:
        off = align_up(cur_off)
        cur_off = off + len(payload)
        sb_off = 0
        sb_len = 0
        if sb is not None:
            sb_off = align_up(cur_off)
            sb_len = len(sb)
            cur_off = sb_off + sb_len
        name_b = name.encode("utf-8")
        assert len(name_b) < 96
        name_padded = name_b + b"\x00" * (96 - len(name_b))
        entry_bytes.extend(
            struct.pack(
                entry_fmt,
                name_padded,
                dtype,
                4 if shape[3] > 1 else (3 if shape[2] > 1 else (2 if shape[1] > 1 else 1)),
                shape[0], shape[1], shape[2], shape[3],
                off, len(payload), sb_off, sb_len,
            )
        )

    rope_p = tc.get("rope_parameters", {})
    rotary_dim = int(tc["head_dim"] * rope_p.get("partial_rotary_factor", 0.25))
    header = struct.pack(
        header_fmt,
        QGB_MAGIC,
        QGB_VERSION,
        len(entries),
        0,
        data_offset,
        tc["vocab_size"],
        tc["hidden_size"],
        tc["intermediate_size"],
        n_layers,
        interval,
        tc["num_attention_heads"],
        tc["num_key_value_heads"],
        tc["head_dim"],
        rotary_dim,
        tc["linear_num_key_heads"],
        tc["linear_num_value_heads"],
        tc["linear_value_head_dim"],
        tc["linear_conv_kernel_dim"],
        1 if cfg_raw.get("tie_word_embeddings", True) else 0,
        0, # has_mtp (added in next step)
        64,
        float(tc.get("rms_norm_eps", 1e-6)),
        float(rope_p.get("rope_theta", 1e7)),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out_f:
        out_f.write(header)
        out_f.write(entry_bytes)
        pos = header_size + len(entry_bytes)
        for name, dtype, shape, payload, sb in entries:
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

    dt = time.perf_counter() - t0
    print(f"Wrote {out_path} ({pos / (1024**3):.3f} GiB, {len(entries)} tensors) in {dt:.2f}s")


def dump_mlx_parity_oracle(out_npz: Path) -> None:
    """Run mlx-lm on identical Q4 weights to capture exact layer-by-layer activations + greedy tokens."""
    print("\nGenerating exact MLX-LM layer-by-layer parity oracle ...")
    model, tok = load(str(MLX_DIR))
    lm = model.language_model.model

    prompt = "Write a C++ function to compute fibonacci:"
    ids = tok.encode(prompt)
    print(f"Parity prompt ({len(ids)} tokens): {ids}")

    # Capture intermediate hidden states on the prompt prefill!
    x_in = mx.array([ids], dtype=mx.int32)
    h = lm.embed_tokens(x_in)
    mx.eval(h)
    dumps: dict[str, np.ndarray] = {
        "prompt_ids": np.array(ids, dtype=np.int32),
        "embed_last": np.array(h[0, -1].astype(mx.float32)),
    }

    cache = model.make_cache()
    # Run layer-by-layer through lm.layers!
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    fa_mask = create_attention_mask(h, cache[lm.fa_idx])
    ssm_mask = create_ssm_mask(h, cache[lm.ssm_idx])

    for i, layer in enumerate(lm.layers):
        mask = ssm_mask if layer.is_linear else fa_mask
        h = layer(h, mask=mask, cache=cache[i])
        if i in (0, 1, 3, 7, 31):
            mx.eval(h)
            dumps[f"layer_{i}_last"] = np.array(h[0, -1].astype(mx.float32))

    h_norm = lm.norm(h)
    logits = lm.embed_tokens.as_linear(h_norm[:, -1:, :])
    mx.eval(h_norm, logits)
    logits_np = np.array(logits[0, 0].astype(mx.float32))
    dumps["final_norm_last"] = np.array(h_norm[0, -1].astype(mx.float32))
    dumps["logits_step0"] = logits_np

    # Continue 16 greedy decode steps to verify single-token decode + recurrent state parity!
    gen_ids = [int(np.argmax(logits_np))]
    step1_logits = None
    for step in range(15):
        xt = mx.array([[gen_ids[-1]]], dtype=mx.int32)
        ht = lm.embed_tokens(xt)
        for i, layer in enumerate(lm.layers):
            ht = layer(ht, mask=None, cache=cache[i])
        ht_n = lm.norm(ht)
        lt = lm.embed_tokens.as_linear(ht_n)
        mx.eval(lt)
        lt_np = np.array(lt[0, 0].astype(mx.float32))
        if step == 0:
            step1_logits = lt_np
        gen_ids.append(int(np.argmax(lt_np)))

    dumps["logits_step1"] = step1_logits
    dumps["gen_ids"] = np.array(gen_ids, dtype=np.int32)
    print("MLX greedy 16 tokens:", gen_ids)
    print("Decoded:", repr(tok.decode(gen_ids)))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **dumps)
    print(f"Saved parity oracle to {out_npz}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlx-dir", type=Path, default=MLX_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "qwen35-4b-q4g64.qgb")
    parser.add_argument("--skip-oracle", action="store_true")
    args = parser.parse_args()
    MLX_DIR = args.mlx_dir
    mx.set_cache_limit(64 * 1024 * 1024)
    convert_mlx_to_qgb(args.output)
    if not args.skip_oracle:
        dump_mlx_parity_oracle(ROOT / "bench" / "results" / "mlx_parity_ref.npz")
