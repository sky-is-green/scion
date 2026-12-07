#!/usr/bin/env python3
"""Extract the 16 per-head fallback rows from a mean-filled PLE GGUF."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from moe.qwen4exp_proxy import collect_ple_layout, load_ple_rows_gguf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lay = collect_ple_layout(args.gguf)
    mask = np.load(args.mask)
    ids = []
    for off, size in zip(lay["head_offsets"], lay["head_vocab_sizes"]):
        unsel = np.flatnonzero(~mask[off:off + size])
        ids.append(off + (int(unsel[0]) if unsel.size else 0))
    _, rows = load_ple_rows_gguf(torch.tensor(ids), args.gguf, dtype=torch.float32)
    arr = rows.numpy()
    np.save(args.out, arr)
    print(f"fallback rows {arr.shape}; norms "
          f"{np.linalg.norm(arr, axis=1).round(4).tolist()}")


if __name__ == "__main__":
    main()
