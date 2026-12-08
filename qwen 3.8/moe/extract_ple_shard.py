#!/usr/bin/env python3
"""Extract the full Q4_G128 PLE table from our GGUF as a PLE-only shard.

The result is a GGUF with `per_layer_token_embd.weight` and the qwen4exp.ple.*
metadata, named as the second shard of an ISTA GSQ-RCO split so `-m shard1`
finds it automatically.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scion-llama.cpp-qwen4" / "gguf-py"))
import gguf  # noqa: E402

KEYS = (
    "qwen4exp.embedding_length_per_layer_input",
    "qwen4exp.ple.layers",
    "qwen4exp.ple.ngram_size",
    "qwen4exp.ple.heads_per_ngram",
    "qwen4exp.ple.conv_kernel",
    "qwen4exp.ple.eos_token_id",
    "qwen4exp.ple.image_token_id",
    "qwen4exp.ple.layer_multipliers",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    r = gguf.GGUFReader(args.src)
    w = gguf.GGUFWriter(args.out, "qwen4exp")
    w.add_key_value("split.no", 1, gguf.GGUFValueType.UINT16)
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT16)
    for key in KEYS:
        f = r.fields.get(key)
        if f is None:
            continue
        sub = f.types[1] if len(f.types) > 1 else None
        w.add_key_value(key, f.contents(), f.types[0], sub)
    t = next(x for x in r.tensors if x.name == "per_layer_token_embd.weight")
    w.add_tensor(t.name, t.data, raw_dtype=gguf.GGMLQuantizationType(t.tensor_type))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e9:.2f} GB, type {t.tensor_type})")


if __name__ == "__main__":
    main()
