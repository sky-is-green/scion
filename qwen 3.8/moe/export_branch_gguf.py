#!/usr/bin/env python3
"""Export a trained CorrectionBranch state dict as a GGUF LoRA adapter.

The scion-llama.cpp qwen4exp graph applies an optional low-rank branch on the
MoE block output:

    blk.N.ffn_moe_out.weight.lora_a  (ne0 = hidden, ne1 = rank)
    blk.N.ffn_moe_out.weight.lora_b  (ne0 = rank,   ne1 = hidden)

which is exactly `up(down(x))` from the Python CorrectionBranch.  Only the MoE
half has an engine hook today; pass --target moe (default).  Attention branches
are exported under a `blk.N.attn_out` name for a future hook but the current
engine ignores them.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scion-llama.cpp" / "gguf-py"))
import gguf  # noqa: E402


def _layer(key: str) -> str | None:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
    return m.group(1) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True, help="branches.pt from qwen4_loop_train.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", choices=["moe", "attn", "both"], default="moe")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--arch", default="qwen4exp")
    ap.add_argument("--name", default="qwen4-correction-branch")
    args = ap.parse_args()

    sd = torch.load(args.state, map_location="cpu")
    dtype = np.float16 if args.dtype == "f16" else np.float32
    tensors: dict[str, np.ndarray] = {}
    rank = 0

    for key, val in sd.items():
        if key.endswith(".mlp.branch.down.weight"):
            layer = _layer(key)
            name = f"blk.{layer}.ffn_moe_out.weight.lora_a"
        elif key.endswith(".mlp.branch.up.weight"):
            layer = _layer(key)
            name = f"blk.{layer}.ffn_moe_out.weight.lora_b"
        elif key.endswith(".self_attn.o_proj.branch.down.weight"):
            layer = _layer(key)
            name = f"blk.{layer}.attn_out.weight.lora_a"
        elif key.endswith(".self_attn.o_proj.branch.up.weight"):
            layer = _layer(key)
            name = f"blk.{layer}.attn_out.weight.lora_b"
        elif key.endswith(".linear_attn.out_proj.branch.down.weight"):
            layer = _layer(key)
            name = f"blk.{layer}.attn_out.weight.lora_a"
        elif key.endswith(".linear_attn.out_proj.branch.up.weight"):
            layer = _layer(key)
            name = f"blk.{layer}.attn_out.weight.lora_b"
        else:
            continue
        if layer is None:
            continue

        is_moe = "ffn_moe_out" in name
        if args.target == "moe" and not is_moe:
            continue
        if args.target == "attn" and is_moe:
            continue
        arr = val.detach().to(torch.float32).numpy().astype(dtype)
        if name in tensors:
            raise SystemExit(f"duplicate branch tensor {name} "
                             f"(both attention paths present?)")
        tensors[name] = arr
        rank = arr.shape[0] if name.endswith(".lora_a") else rank

    if not tensors:
        raise SystemExit(f"no branch tensors matched target {args.target}")
    if rank <= 0:
        raise SystemExit("could not infer rank from lora_a tensors")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out), arch=args.arch)
    w.add_type("adapter")
    w.add_name(args.name)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(rank))
    for name, arr in sorted(tensors.items()):
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    nbytes = sum(a.nbytes for a in tensors.values())
    print(f"wrote {out} ({nbytes/2**20:.1f} MiB, {len(tensors)} tensors, "
          f"rank {rank}, {args.dtype}, target {args.target})")


if __name__ == "__main__":
    main()
