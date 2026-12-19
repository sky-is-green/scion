"""Evaluate an EOS-recovery adapter checkpoint (or none) on held-out seqs:
final EOS gap/rank, LM CE, and intermediate sentence-boundary EOS gaps
split by think vs final-answer segment (truncation check).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import FoldExpertsWithAdapters, load_sequences, EOS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

THINK_END = 248069


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--packed", default=str(WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"))
    ap.add_argument("--fold", type=lambda x: x.lower() != "false", default=True)
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    seqs = [s for s in load_sequences(tok) if s["split"] == args.split][:args.limit or None]

    model = build_model(args.packed, args.fold, dev, config)
    model.requires_grad_(False)
    if args.fold and args.adapter:
        d39 = torch.load(Path(args.packed) / "layer39.pack.pt", map_location="cpu")
        experts = FoldExpertsWithAdapters(d39, config, dev, rank=16)
        del d39
        experts.load_state_dict(torch.load(args.adapter, map_location="cpu"))
        experts.requires_grad_(False)
        model.layers[39].mlp.experts = experts
    model.eval()

    finals, think_b, final_b, lm_ces = [], [], [], []
    rows = []
    for s in seqs:
        ids_list = s["ids"]
        ids = torch.tensor([ids_list], device=dev)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    use_cache=False, ple_input_ids=ids)
        logits = model.lm_head(out.last_hidden_state[0]).float()
        T = len(ids_list)
        lm = float(F.cross_entropy(logits[:-1], ids[0, 1:]))
        lm_ces.append(lm)
        fin = logits[T - 2]
        think_end_pos = ids_list.index(THINK_END) if THINK_END in ids_list else T
        seg = {"think": [], "final": []}
        for p in range(1, T - 1):
            if p == T - 2:
                continue
            prev_txt = tok.decode([ids_list[p - 1]])
            if not prev_txt.rstrip().endswith("."):
                continue
            lg = logits[p - 1] if False else logits[p - 1]
            # prediction of token at position p is logits index p-1; boundary
            # decision after a '.' token at p-1 is logits index p-1... use
            # logits at index of '.' token itself:
            gap = float(lg.max()) - float(lg[EOS])
            rank1 = int(lg.argmax().item()) == EOS
            key = "think" if p <= think_end_pos else "final"
            seg[key].append((gap, rank1))
        think_b += seg["think"]; final_b += seg["final"]
        fin_gap = float(fin.max()) - float(fin[EOS])
        fin_rank = int((fin > fin[EOS]).sum().item()) + 1
        finals.append((fin_gap, fin_rank))
        rows.append({"i": s["i"], "q": s["q"], "lm_ce": lm, "final_gap": fin_gap,
                     "final_rank": fin_rank,
                     "think_bnd": seg["think"], "final_bnd": seg["final"]})
        print(f"{s['i']:03d} lm {lm:.3f} final gap {fin_gap:.2f} rank {fin_rank} | "
              f"think_bnd n={len(seg['think'])} final_bnd n={len(seg['final'])}", flush=True)
        del out, logits, ids

    def stats(name, pairs):
        if not pairs:
            print(f"{name}: none"); return {}
        gaps = [p[0] for p in pairs]
        r = {"n": len(pairs), "median_gap": statistics.median(gaps),
             "mean_gap": statistics.mean(gaps), "min_gap": min(gaps),
             "frac_eos_top": sum(p[1] for p in pairs) / len(pairs)}
        print(f"{name}: {r}", flush=True)
        return r

    print(f"adapter={args.adapter or 'none'} packed={args.packed} fold={args.fold} split={args.split}")
    summ = {
        "final": stats("FINAL", [(g, r == 1) for g, r in finals]),
        "think_boundary": stats("THINK_BND", think_b),
        "final_boundary": stats("FINAL_BND", final_b),
        "lm_ce_mean": statistics.mean(lm_ces) if lm_ces else None,
        "lm_ce_median": statistics.median(lm_ces) if lm_ces else None,
    }
    print(summ, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summ, "rows": rows,
                                              "adapter": args.adapter}, indent=2))


if __name__ == "__main__":
    main()
