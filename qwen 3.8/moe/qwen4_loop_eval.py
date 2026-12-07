#!/usr/bin/env python3
"""Held-out PPL for the compact model: base, branches, loop, branches+loop.

All four numbers come from one model load.  The branch arms are evaluated with
the adapter inactive via the saved original forward, so the comparison is
paired on exactly the same windows.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from moe.qwen4exp_compact import load_compact_qfn
from moe.qwen4exp_loop import LoopAdapter, LoopConfig
from moe.qwen4exp_proxy import attach_branches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ple-gguf", required=True)
    ap.add_argument("--compact-mask", required=True)
    ap.add_argument("--fallback-init", required=True)
    ap.add_argument("--eval-file", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--config", default="", help="loop_config.json (needed with --loop)")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--branch-state", default="")
    ap.add_argument("--branches", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--branch-rank", type=int, default=512)
    ap.add_argument("--branch-target", choices=["moe_out", "attn_out", "both"],
                    default="both")
    ap.add_argument("--branch-quant", choices=["fp32", "g128", "rank"],
                    default="fp32")
    ap.add_argument("--branch-subsets", default="all",
                    help="comma list of all,moe,attn to evaluate")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--dense-device", default="cuda:1")
    ap.add_argument("--expert-device", default="cuda:0")
    ap.add_argument("--gpu0-expert-count", type=int, default=24)
    ap.add_argument("--cache-dir", default="/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/qwen4-training/cache")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not args.loop and not args.branches:
        raise SystemExit("pass --loop and/or --branches")

    tok = Tokenizer.from_file(args.tokenizer)
    ids = np.asarray(tok.encode(Path(args.eval_file).read_text()).ids, dtype=np.int64)
    n_win = min(args.windows, ids.size // args.seq)
    windows = torch.from_numpy(ids[: n_win * args.seq].reshape(n_win, args.seq))
    print(f"eval {ids.size} tokens -> {n_win} windows of {args.seq}", flush=True)

    mask = np.load(args.compact_mask)
    fb = torch.from_numpy(np.load(args.fallback_init)).float()
    model = load_compact_qfn(
        args.model_dir, None, args.ple_gguf, windows,
        n_layers=40, dense_device=args.dense_device,
        expert_device=args.expert_device, expert_gpu_layers=set(range(40)),
        expert_gpu0_count=args.gpu0_expert_count,
        compact_mask=mask, fallback_rows=fb, bank_cache=args.cache_dir)
    device = torch.device(args.dense_device)
    model.eval()
    vocab = model.lm_head.weight.shape[0]

    def nll(forward) -> tuple[float, float]:
        total, ntok = 0.0, 0
        with torch.no_grad():
            for w in windows:
                x = w.unsqueeze(0).to(device)
                logits = forward(x)
                total += float(F.cross_entropy(
                    logits[:, :-1].float().reshape(-1, vocab),
                    x[:, 1:].reshape(-1), reduction="sum"))
                ntok += x.shape[1] - 1
        mean = total / ntok
        return mean, math.exp(mean)

    orig_forward = model.forward

    def t1(x):
        h = orig_forward(input_ids=x, use_cache=False).last_hidden_state
        return model.lm_head(h)

    results = {}
    base_nll, base_ppl = nll(t1)
    results["base"] = {"nll": base_nll, "ppl": base_ppl}
    print(f"T=1 base: NLL {base_nll:.4f} PPL {base_ppl:.4f}", flush=True)

    ad = None
    if args.loop:
        if not args.config:
            raise SystemExit("--loop needs --config")
        cfg = LoopConfig(**json.loads(Path(args.config).read_text()))
        ad = LoopAdapter(model, cfg)
        ad.attach()                       # before branches: router LoRA needs .gate
        ad.to(device)
        if args.adapter:
            ad.load_state_dict(torch.load(args.adapter, map_location="cpu"))
            print(f"adapter: {args.adapter}", flush=True)
        model.eval()
    if args.branches:
        ns = SimpleNamespace(rank=args.branch_rank, branch_quant=args.branch_quant,
                             branch_target=args.branch_target, quant="lloyd",
                             branch_gate="none", freeze_router=True)
        attach_branches(model, ns)
        if args.branch_state:
            sd = torch.load(args.branch_state, map_location="cpu")
            pref = "model.language_model."
            if sd and all(k.startswith(pref) for k in sd):
                sd = {k[len(pref):]: v for k, v in sd.items()}
            model.load_state_dict(sd, strict=False)
            print(f"branches: {args.branch_state} ({len(sd)} tensors)", flush=True)
        model.eval()

    branch_params = [(n, p) for n, p in model.named_parameters() if ".branch." in n]
    snapshot = {n: p.detach().clone() for n, p in branch_params}

    def zero_branches():
        with torch.no_grad():
            for _, p in branch_params:
                p.zero_()

    def restore_branches():
        with torch.no_grad():
            for n, p in branch_params:
                p.copy_(snapshot[n])

    if ad is not None:
        # loop-only arm: branches off
        zero_branches()
        loop_nll, loop_ppl = nll(lambda x: model.lm_head(
            model(input_ids=x, use_cache=False).last_hidden_state))
        results["loop"] = {"nll": loop_nll, "ppl": loop_ppl}
        print(f"T=2 loop: NLL {loop_nll:.4f} PPL {loop_ppl:.4f}", flush=True)

    if args.branches:
        subsets = [s.strip() for s in args.branch_subsets.split(",") if s.strip()]

        def keep(name: str, sub: str) -> bool:
            if sub == "all":
                return True
            is_moe = ".mlp.branch." in name
            return is_moe if sub == "moe" else not is_moe

        for sub in subsets:
            with torch.no_grad():
                for name, p in branch_params:
                    if keep(name, sub):
                        p.copy_(snapshot[name])
                    else:
                        p.zero_()
            br_nll, br_ppl = nll(t1)
            key = "branch" if sub == "all" else f"branch_{sub}"
            results[key] = {"nll": br_nll, "ppl": br_ppl}
            print(f"branches[{sub}] T=1: NLL {br_nll:.4f} PPL {br_ppl:.4f}",
                  flush=True)
        with torch.no_grad():
            for name, p in branch_params:
                p.copy_(snapshot[name])
        if ad is not None:
            both_nll, both_ppl = nll(lambda x: model.lm_head(
                model(input_ids=x, use_cache=False).last_hidden_state))
            results["branch_loop"] = {"nll": both_nll, "ppl": both_ppl}
            print(f"branches+loop: NLL {both_nll:.4f} PPL {both_ppl:.4f}", flush=True)

    report = {"windows": n_win, "tokens": n_win * (args.seq - 1),
              "branch_rank": args.branch_rank if args.branches else 0,
              "branch_target": args.branch_target if args.branches else "",
              "branch_quant": args.branch_quant if args.branches else "",
              "results": results}
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
