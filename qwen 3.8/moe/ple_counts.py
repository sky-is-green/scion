#!/usr/bin/env python3
"""Count PLE row hits over a text corpus (streaming), for frequency selection."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from moe.qwen4exp_proxy import collect_ple_layout

CHUNK_BYTES = 4 << 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokens", type=int, default=60_000_000)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lay = collect_ple_layout(args.gguf)
    ngram, per = lay["ngram_size"], lay["heads_per_ngram"]
    mult = lay["layer_multipliers"]
    offs = lay["head_offsets"]
    vocab = lay["head_vocab_sizes"]
    eos = lay["eos_token_id"]
    rows = lay["n_rows"]

    counts = np.zeros(rows, dtype=np.uint32)
    tok = Tokenizer.from_file(args.tokenizer)
    carry = np.zeros(2, dtype=np.int64)
    seen = 0
    next_print = 5_000_000
    text = Path(args.corpus).read_text()
    for start in range(0, len(text), CHUNK_BYTES):
        piece = text[start:start + CHUNK_BYTES]
        ids = np.asarray(tok.encode(piece).ids, dtype=np.int64)
        if ids.size == 0:
            continue
        if seen + ids.size > args.tokens:
            ids = ids[: args.tokens - seen]
        full = np.concatenate([carry, ids])
        ctx0, ctx1, ctx2 = full[2:], full[1:-1], full[:-2]
        ctx2 = np.where(ctx1 == eos, eos, ctx2)
        for order in range(2, ngram + 1):
            mixed = ctx0 * mult[0]
            mixed = mixed ^ (ctx1 * mult[1])
            if order >= 3:
                mixed = mixed ^ (ctx2 * mult[2])
            base = (order - 2) * per
            for g in range(per):
                h = base + g
                idx = ((mixed % vocab[h]) + offs[h]).astype(np.int64)
                c = np.bincount(idx - offs[h], minlength=vocab[h]).astype(np.uint32)
                counts[offs[h]:offs[h] + vocab[h]] += c
        carry = full[-2:].copy()
        seen += ids.size
        if seen >= next_print:
            print(f"  {seen/1e6:.0f}M tokens", flush=True)
            next_print += 5_000_000
        if seen >= args.tokens:
            break

    print(f"corpus tokens: {seen}; total hits {int(counts.sum())}; "
          f"nonzero {int((counts > 0).sum())}", flush=True)
    np.save(args.out, counts)


if __name__ == "__main__":
    main()
