#!/usr/bin/env python3
"""PLE table quantization sweep: size + reconstruction error.

Samples the PLE n-gram table from the local slice, quantizes the same rows with
Q4_0, Q8_0, TQ1_0_g128 (Lloyd/absmean) and Q2_0_g128, and reports full-table
size plus MSE / relative Frobenius / cosine error vs the FP8 source.

Usage:
  python3 ple_quant_bench.py --model-dir /path/to/slice-4l-ple --rows 200000
"""

from __future__ import annotations

import argparse
import math
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import gguf
import ptq1_0
import qwen4exp_export as qx
from gguf.quants import dequantize, quantize
from qwen4exp_proxy import _encode_slice, decode_ternary


def make_exporter(model_dir: Path):
    return qx.Exporter(Namespace(
        model_dir=str(model_dir), layers=4, experts="ptq1_0", body="f16",
        branches="none", branch_dtype="f16", branch_quant="g128",
        deploy_quant="lloyd", routers="replace", adapter_recipe="",
        use_temp_file=False, out="/tmp/ple-bench.gguf",
        experts_device="cpu", ple="q4_0", ple_scale="lloyd",
        ple_device="auto", ple_shard_dir="", mtp=False,
    ))


def sample_rows(ex: qx.Exporter, target: int, dev: torch.device):
    pref = f"model.language_model.layers.{ex.ple_layer}.ple.ple_embedding."
    scale_key = pref + "ngram_embedding.weight_scale"
    scale = ex._ple_handle(ex.weight_map[scale_key]).get_tensor(scale_key).float().reshape(())
    parts = ex.ple_table_parts()
    per = max(1, target // len(parts))
    rows = []
    for _, key, shard in parts:
        t = ex._ple_handle(shard).get_tensor(key)
        step = max(1, t.shape[0] // per)
        idx = torch.arange(0, t.shape[0], step)[:per]
        rows.append(t[idx].float() * scale)
    r = torch.cat(rows, 0).to(dev)
    return r


def metrics(ref: torch.Tensor, deq: torch.Tensor):
    diff = (ref - deq).float()
    mse = diff.square().mean().item()
    rel = diff.norm().item() / max(ref.norm().item(), 1e-12)
    cos = torch.nn.functional.cosine_similarity(
        ref.reshape(-1), deq.reshape(-1), dim=0).item()
    return mse, rel, cos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--rows", type=int, default=200000)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ex = make_exporter(args.model_dir)
    t0 = time.time()
    ref = sample_rows(ex, args.rows, dev)
    print(f"sampled {tuple(ref.shape)} rows on {dev} in {time.time()-t0:.1f}s")
    total_rows = ex.ple_kv_values()["rows"]
    head_dim = ex.ple_kv_values()["head_dim"]

    variants = []

    def add(name, qtype, deq):
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        gb = total_rows * (head_dim // block) * size / 1e9
        mse, rel, cos = metrics(ref, deq)
        variants.append((name, gb, mse, rel, cos))

    for name, qtype in (("q4_0", gguf.GGMLQuantizationType.Q4_0),
                        ("q8_0", gguf.GGMLQuantizationType.Q8_0)):
        raw = quantize(ref.cpu().numpy(), qtype)
        deq = torch.from_numpy(dequantize(raw, qtype)).to(dev).float()
        add(name, qtype, deq)

    for scale_rule in ("lloyd", "absmean"):
        codes, scales = _encode_slice(ref, 128, scale_rule)
        # TQ1_0 and Q2_0 are lossless containers for the same trits/scales;
        # quality is identical, only the packed size differs.
        deq = decode_ternary(codes, scales).to(dev)
        add(f"tq1_{scale_rule}", gguf.GGMLQuantizationType.TQ1_0_G128, deq)
        add(f"q2_{scale_rule}", gguf.GGMLQuantizationType.Q2_0_G128, deq)

    print(f"{'variant':14s} {'GB':>8s} {'MSE':>12s} {'relF':>10s} {'cos':>10s}")
    for name, gb, mse, rel, cos in variants:
        print(f"{name:14s} {gb:8.3f} {mse:12.3e} {rel:10.5f} {cos:10.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
