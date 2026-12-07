#!/usr/bin/env python3
"""Write per-head fallback rows into every unselected slot of a PLE GGUF.

The source GGUF must already have the compact mask's unselected rows filled
with something (mean/zero); this overwrites them with the trained rows.
"""
from __future__ import annotations

import argparse
import mmap
import os

import numpy as np

from moe.qwen4exp_proxy import collect_ple_layout, _gguf_tensor_table
import q4_0_g128 as q4g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mask", default="")
    ap.add_argument("--compact", action="store_true",
                    help="compact table: the last n_heads rows are the fallbacks")
    ap.add_argument("--fallback", required=True)
    ap.add_argument("--type", choices=["q4_0_g128", "q4_0"], default="q4_0_g128")
    args = ap.parse_args()

    lay = collect_ple_layout(args.gguf)
    data_start, tensors = _gguf_tensor_table(args.gguf)
    info = tensors["per_layer_token_embd.weight"]
    rows = lay["n_rows"]
    row_bytes = 66 if args.type == "q4_0_g128" else 72
    table_bytes = rows * row_bytes
    table_off = data_start + info["offset"]
    assert table_off + table_bytes == os.path.getsize(args.gguf)
    mask = np.load(args.mask) if args.mask else None
    fb = np.load(args.fallback).astype(np.float32)
    if fb.shape != (len(lay["head_offsets"]), lay["head_dim"]):
        raise SystemExit(f"fallback shape {fb.shape} does not match the table")

    base = table_off - (table_off % 4096)
    delta = table_off - base
    fd = open(args.gguf, "r+b")
    mm = mmap.mmap(fd.fileno(), length=delta + table_bytes, offset=base,
                   access=mmap.ACCESS_WRITE)
    tab = np.frombuffer(mm, dtype=np.uint8, count=table_bytes,
                        offset=delta).reshape(rows, row_bytes)
    n_heads = len(lay["head_offsets"])
    if args.compact:
        n_sel = rows - n_heads
        for h in range(n_heads):
            row = np.asarray(q4g.encode_np(fb[h].reshape(1, 128))).reshape(-1)
            tab[n_sel + h] = row
        patched = n_heads
    else:
        if mask is None:
            raise SystemExit("--mask is required for a full table")
        for h, (off, size) in enumerate(zip(lay["head_offsets"],
                                            lay["head_vocab_sizes"])):
            m = mask[off:off + size]
            if m.all():
                continue
            row = np.asarray(q4g.encode_np(fb[h].reshape(1, 128))).reshape(-1)
            tab[off:off + size][~m] = row
        patched = int((~mask).sum())
    mm.flush()
    del tab
    mm.close()
    fd.close()
    print(f"patched {patched} fallback rows")


if __name__ == "__main__":
    main()
