#!/usr/bin/env python3
"""CPU/GPU equivalence + speed check for the expert ternary encode.

Reads the first N experts of one layer from the source checkpoint and runs the
exact export path on CPU and CUDA: FP8 dequant -> Lloyd scale -> ternary codes
-> PTQ1_0 repack. Reports wall time and byte differences. A small byte
difference is expected from float reduction order; this script quantifies it.

Usage:
  python3 bench_expert_encode.py --model-dir /path/to/model --experts 8
"""

from __future__ import annotations

import argparse
import time
from argparse import Namespace
from pathlib import Path

import torch

import qwen4exp_export as qx
import ptq1_0
from qwen4exp_proxy import dequant_fp8_block as _dq


def make_exporter(model_dir: Path, layers: int = 1):
    return qx.Exporter(Namespace(
        model_dir=str(model_dir), layers=layers, experts="ptq1_0",
        body="f16", branches="none", branch_dtype="f16", branch_quant="g128",
        deploy_quant="lloyd", routers="replace", adapter_recipe="",
        use_temp_file=False, out="/tmp/bench-expert.gguf",
        experts_device="cpu", ple="none", mtp=False,
    ))


def read_expert(ex: qx.Exporter, key: str) -> torch.Tensor:
    w = ex._handle(ex.weight_map[key]).get_tensor(key)
    si = ex._handle(ex.weight_map[key + "_scale_inv"]).get_tensor(key + "_scale_inv")
    return _dq(w, si)


def encode(mat: torch.Tensor) -> bytes:
    codes, scales = qx._encode_slice(mat, 128, "lloyd")
    q, hh, s = ptq1_0.repack_bank_ptq1_0(codes, scales)
    raw = ptq1_0.pack_block_bytes(q, hh, s)
    return raw.cpu().numpy().tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--layer", type=int, default=0)
    args = ap.parse_args()

    ex = make_exporter(args.model_dir)
    keys = [f"model.language_model.layers.{args.layer}.mlp.experts.{e}.{p}.weight"
            for e in range(args.experts)
            for p in ("gate_proj", "up_proj", "down_proj")]
    mats = [read_expert(ex, k) for k in keys]
    print(f"read {len(mats)} expert matrices from layer {args.layer}", flush=True)

    results = {}
    for dev_name in ("cpu", "cuda"):
        if dev_name == "cuda" and not torch.cuda.is_available():
            print("cuda: not available, skipped")
            continue
        dev = torch.device(dev_name)
        t0 = time.time()
        outs = [encode(m.to(dev)) for m in mats]
        if dev_name == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        results[dev_name] = outs
        print(f"{dev_name}: {dt:.2f}s for {len(mats)} matrices "
              f"({dt/len(mats)*1000:.1f} ms/matrix)", flush=True)

    if "cpu" in results and "cuda" in results:
        diff = 0
        total = 0
        for a, b in zip(results["cpu"], results["cuda"]):
            total += len(a)
            diff += sum(x != y for x, y in zip(a, b))
        print(f"byte differences: {diff}/{total} ({100.0*diff/total:.6f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
