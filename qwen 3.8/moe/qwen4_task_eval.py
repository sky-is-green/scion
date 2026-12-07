#!/usr/bin/env python3
"""Held-out HellaSwag / Winogrande scorer for the compact proxy.

Teacher-forced mean log-prob per continuation token (the `acc_norm` rule).
One model load evaluates base, branches, loop, and branches+loop on the same
tasks, so the comparison is paired.  This is the local task gate for the
correction/loop stack; the GGUF engine remains the fast release gate.
"""
from __future__ import annotations

import argparse
import csv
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


def load_hellaswag(path: Path, limit: int) -> list[tuple[str, list[str], int]]:
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) % 6:
        raise SystemExit(f"{path}: {len(lines)} lines is not a multiple of 6")
    tasks = []
    for i in range(0, len(lines), 6):
        context, label, *endings = lines[i:i + 6]
        if len(endings) != 4:
            continue
        tasks.append((context, [context + " " + e for e in endings], int(label)))
        if len(tasks) >= limit:
            break
    return tasks


def load_winogrande(path: Path, limit: int) -> list[tuple[str, list[str], int]]:
    tasks = []
    with path.open(newline="", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            _, sentence, a, b, label = row[:5]
            prefix = sentence.split("_")[0]
            tasks.append((prefix, [sentence.replace("_", a), sentence.replace("_", b)],
                          int(label) - 1))
            if len(tasks) >= limit:
                break
    return tasks


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ple-gguf", required=True)
    ap.add_argument("--compact-mask", required=True)
    ap.add_argument("--fallback-init", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--hellaswag", default="")
    ap.add_argument("--winogrande", default="")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--config", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--branches", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--no-loop-only", action="store_true",
                    help="skip the branches-off loop arm (joint adapter)")
    ap.add_argument("--branch-state", default="")
    ap.add_argument("--branch-rank", type=int, default=512)
    ap.add_argument("--branch-target", choices=["moe_out", "attn_out", "both"],
                    default="both")
    ap.add_argument("--branch-quant", choices=["fp32", "g128", "rank"],
                    default="fp32")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--dense-device", default="cuda:1")
    ap.add_argument("--expert-device", default="cuda:0")
    ap.add_argument("--gpu0-expert-count", type=int, default=20)
    ap.add_argument("--cache-dir", default="/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/qwen4-training/cache")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if not args.hellaswag and not args.winogrande:
        raise SystemExit("pass --hellaswag and/or --winogrande")

    tok = Tokenizer.from_file(args.tokenizer)
    tasks = {}
    if args.hellaswag:
        tasks["hellaswag"] = load_hellaswag(Path(args.hellaswag), args.limit)
    if args.winogrande:
        tasks["winogrande"] = load_winogrande(Path(args.winogrande), args.limit)
    print({k: len(v) for k, v in tasks.items()}, flush=True)

    # every task sequence the run will look up, padded to one rectangle, so
    # the compact PLE gathers exactly the rows the forwards need
    seqs = [tok.encode(full).ids
            for items in tasks.values() for _, fulls, _ in items for full in fulls]
    width = max(len(s) for s in seqs)
    ple_ids = torch.zeros(len(seqs), width, dtype=torch.long)
    for i, s in enumerate(seqs):
        ple_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    mask = np.load(args.compact_mask)
    fb = torch.from_numpy(np.load(args.fallback_init)).float()
    model = load_compact_qfn(
        args.model_dir, None, args.ple_gguf, ple_ids,
        n_layers=40, dense_device=args.dense_device,
        expert_device=args.expert_device, expert_gpu_layers=set(range(40)),
        expert_gpu0_count=args.gpu0_expert_count,
        compact_mask=mask, fallback_rows=fb, bank_cache=args.cache_dir)
    device = torch.device(args.dense_device)
    model.eval()
    vocab = model.lm_head.weight.shape[0]
    orig_forward = model.forward
    use_loop = {"on": False}

    @torch.no_grad()
    def score(prefix: str, full: str) -> float:
        ids = tok.encode(full).ids
        pids = tok.encode(prefix).ids
        n = max(1, common_prefix(ids, pids))
        if n >= len(ids):
            return -math.inf
        x = torch.tensor([ids], device=device)
        if use_loop["on"]:
            h = model(input_ids=x, use_cache=False).last_hidden_state
        else:
            h = orig_forward(input_ids=x, use_cache=False).last_hidden_state
        logits = model.lm_head(h)[0, n - 1:len(ids) - 1].float()
        target = torch.tensor(ids[n:], device=device)
        lp = F.log_softmax(logits, dim=-1).gather(-1, target[:, None]).squeeze(-1)
        return float(lp.mean())

    def run_tasks() -> dict:
        report = {}
        for name, items in tasks.items():
            correct = 0
            total = 0
            golds, margins = [], []
            for prefix, options, gold in items:
                scores = [score(prefix, opt) for opt in options]
                pred = max(range(len(scores)), key=lambda i: scores[i])
                correct += int(pred == gold)
                total += 1
                golds.append(scores[gold])
                margins.append(scores[gold] - max(
                    s for i, s in enumerate(scores) if i != gold))
            acc = correct / max(total, 1)
            report[name] = {"acc": acc, "correct": correct, "total": total,
                            "gold": golds, "margin": margins}
            print(f"  {name}: {acc*100:.2f}% ({correct}/{total})", flush=True)
        return report

    ad = None
    if args.loop:
        if not args.config:
            raise SystemExit("--loop needs --config")
        cfg = LoopConfig(**json.loads(Path(args.config).read_text()))
        ad = LoopAdapter(model, cfg)
        ad.attach()
        ad.to(device)
        if args.adapter:
            ad.load_state_dict(torch.load(args.adapter, map_location="cpu"))
        model.eval()
    if args.branches:
        ns = SimpleNamespace(rank=args.branch_rank, branch_quant=args.branch_quant,
                             branch_target=args.branch_target, quant="lloyd",
                             branch_gate="none", freeze_router=True)
        attach_branches(model, ns)
        if args.branch_state:
            model.load_state_dict(torch.load(args.branch_state, map_location="cpu"),
                                  strict=False)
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

    results = {}
    if ad is not None:
        ad._active = False
    use_loop["on"] = False
    if args.branches:
        zero_branches()
    print("base", flush=True)
    results["base"] = run_tasks()

    if args.branches:
        restore_branches()
        use_loop["on"] = False
        print("branches", flush=True)
        results["branch"] = run_tasks()
        zero_branches()

    if ad is not None and not args.no_loop_only:
        ad._active = True
        use_loop["on"] = True
        zero_branches()
        print("loop", flush=True)
        results["loop"] = run_tasks()

    if ad is not None:
        ad._active = True
        use_loop["on"] = True
        if args.branches:
            restore_branches()
            print("branches+loop", flush=True)
            results["branch_loop"] = run_tasks()

    report = {"limit": args.limit, "results": results}
    # paired per-task margin deltas vs base: far more sensitive than accuracy
    for arm, res in results.items():
        if arm == "base":
            continue
        paired = {}
        for name in tasks:
            b = results["base"][name]["margin"]
            a = res[name]["margin"]
            d = [x - y for x, y in zip(a, b)]
            mean = sum(d) / len(d)
            var = sum((x - mean) ** 2 for x in d) / max(len(d) - 1, 1)
            paired[name] = {"delta_margin": mean,
                            "se": math.sqrt(var / max(len(d), 1))}
            print(f"  {arm}/{name} margin delta {mean:+.4f} "
                  f"(se {math.sqrt(var / max(len(d), 1)):.4f})", flush=True)
        res["paired_vs_base"] = paired
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
