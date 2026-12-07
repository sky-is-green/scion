#!/usr/bin/env python3
"""Export the trained router weights as a GGUF LoRA adapter.

The pod trains the full router (`...mlp.mlp.gate.weight`); this writes the
delta against the base GGUF router as `blk.N.ffn_gate_inp.weight.lora_a/b`.
The engine's `build_moe_ffn` calls `build_lora_mm` for the gate, so a generic
LoRA applies.  The delta is full-rank; rank 256 reconstructs it exactly, and
the file is ~47 MB for all 40 layers.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scion-llama.cpp-qwen4" / "gguf-py"))
import gguf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()

    sd = torch.load(args.state, map_location="cpu")
    reader = gguf.GGUFReader(args.gguf)
    base = {}
    for t in reader.tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_gate_inp\.weight", t.name)
        if m:
            base[int(m.group(1))] = torch.from_numpy(np.array(t.data)).float()

    dtype = np.float16 if args.dtype == "f16" else np.float32
    tensors: dict[str, np.ndarray] = {}
    errs = []
    for key, new in sd.items():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.mlp\.gate\.weight$", key)
        if not m:
            continue
        layer = int(m.group(1))
        if layer not in base:
            raise SystemExit(f"layer {layer}: no base router in {args.gguf}")
        delta = new.float() - base[layer]
        U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
        r = min(args.rank, S.numel())
        B = (U[:, :r] * S[:r])                     # [out, r]
        A = Vh[:r]                                 # [r, in]
        rec = B @ A
        errs.append(float((rec - delta).norm() / delta.norm()))
        tensors[f"blk.{layer}.ffn_gate_inp.weight.lora_a"] = A.numpy().astype(dtype)
        tensors[f"blk.{layer}.ffn_gate_inp.weight.lora_b"] = B.numpy().astype(dtype)

    if not tensors:
        raise SystemExit("no router weights matched")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out), arch="qwen4exp")
    w.add_type("adapter")
    w.add_name("qwen4-router-delta")
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(args.rank))
    for name, arr in sorted(tensors.items()):
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    nbytes = sum(a.nbytes for a in tensors.values())
    print(f"wrote {out} ({nbytes/2**20:.1f} MiB, {len(tensors)} tensors, "
          f"rank {args.rank}, mean rel err {sum(errs)/len(errs):.4f})")


if __name__ == "__main__":
    main()
