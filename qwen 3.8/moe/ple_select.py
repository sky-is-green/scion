#!/usr/bin/env python3
"""Build a PLE row-selection mask from a text corpus (streaming).

Hashes the corpus through the exact Qwen4 PLE head layout and marks every row
that any token position hits.  The mask is used by the compact-table exporter
and the healing trainer.  Text is tokenised in chunks so host memory stays
small even for 100M+ token corpora.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from qwen4exp_proxy import collect_ple_layout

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

    tok = Tokenizer.from_file(args.tokenizer)
    sel = np.zeros(rows, dtype=bool)
    carry = np.zeros(2, dtype=np.int64)  # two previous tokens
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
        n = ids.size
        # prepend the last two tokens of the previous chunk for boundary n-grams
        full = np.concatenate([carry, ids])
        ctx0 = full[2:]
        ctx1 = full[1:-1]
        ctx2 = full[:-2]
        # reset at EOS exactly like the model: a shifted token is EOS when any
        # closer predecessor is EOS (ctx1/ctx2 already hold EOS at those spots)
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
                sel[idx] = True
        carry = full[-2:].copy()
        seen += n
        if seen >= next_print:
            print(f"  {seen/1e6:.0f}M tokens, {100*sel.sum()/rows:.2f}% selected",
                  flush=True)
            next_print += 5_000_000
        if seen >= args.tokens:
            break

    frac = 100.0 * sel.sum() / rows
    print(f"corpus tokens: {seen}; selected {int(sel.sum())} / {rows} = {frac:.3f}%",
          flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, sel)


if __name__ == "__main__":
    main()
