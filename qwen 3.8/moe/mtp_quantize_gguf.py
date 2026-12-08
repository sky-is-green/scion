#!/usr/bin/env python3
"""Quantize a standalone MTP GGUF (no model metadata) with gguf-py blocks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scion-llama.cpp-qwen4" / "gguf-py"))
import gguf  # noqa: E402
import numpy as np  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--type", default="Q8_0")
    args = ap.parse_args()

    qtype = getattr(gguf.GGMLQuantizationType, args.type)
    block = gguf.GGML_QUANT_SIZES[qtype][0]
    r = gguf.GGUFReader(args.src)
    w = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=True)
    kept = 0
    quant = 0
    for t in r.tensors:
        a = np.array(t.data)
        if a.ndim >= 2 and a.shape[-1] % block == 0:
            q = gguf.quants.quantize(a.astype(np.float32), qtype)
            w.add_tensor(t.name, q, raw_dtype=qtype)
            quant += 1
        else:
            w.add_tensor(t.name, a.astype(np.float32))
            kept += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{args.out}: quantized {quant} tensors to {args.type}, kept {kept} F32, "
          f"{Path(args.out).stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
