#!/usr/bin/env python3
"""Local training on the compact Qwen4 proxy.

Two independent levers, both on the frozen compact base:
  * correction branches (Scion rank-512, MoE and/or attention output)
  * the T=2 gated-workspace loop adapter (core 12-28)

Both default off.  Training is next-token CE on a text shard, so this is the
free local probe; the pod runs the full 35B KD/corrections recipe.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from moe.qwen4exp_compact import load_compact_qfn
from moe.qwen4exp_loop import LoopAdapter, LoopConfig
from moe.qwen4exp_proxy import attach_branches, enable_grad_checkpointing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ple-gguf", required=True, help="full Q4_G128 table")
    ap.add_argument("--compact-mask", default="")
    ap.add_argument("--fallback-init", default="")
    ap.add_argument("--full-table", action="store_true",
                    help="gather the full PLE table instead of the compact mask")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=300_000)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    # loop adapter
    ap.add_argument("--loop", action="store_true", help="attach the T=2 loop adapter")
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--core-end", type=int, default=28)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--coda", type=int, default=8)
    ap.add_argument("--init-adapter", default="")
    # correction branches
    ap.add_argument("--branches", action="store_true", help="attach correction branches")
    ap.add_argument("--branch-rank", type=int, default=512)
    ap.add_argument("--branch-target", choices=["moe_out", "attn_out", "both"],
                    default="both")
    ap.add_argument("--branch-quant", choices=["fp32", "g128", "rank"],
                    default="fp32")
    ap.add_argument("--branch-init", default="")
    ap.add_argument("--freeze-branches", action="store_true",
                    help="train only the loop on top of loaded branch weights")
    ap.add_argument("--train-router", action="store_true")
    # placement / runtime
    ap.add_argument("--grad-checkpoint", choices=["none", "expert", "block"],
                    default="expert")
    ap.add_argument("--dense-device", default="cuda:0")
    ap.add_argument("--expert-device", default="cuda:1")
    ap.add_argument("--gpu0-expert-count", type=int, default=16)
    ap.add_argument("--cache-dir", default="/tmp/opencode/q2-qwen4-cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.loop and not args.branches:
        raise SystemExit("nothing to train: pass --loop and/or --branches")

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(args.tokenizer)
    n_bytes = max(1 << 20, args.max_tokens * 6)
    with open(args.corpus, "r", errors="replace") as f:
        text = f.read(n_bytes)
    ids = np.asarray(tok.encode(text).ids, dtype=np.int64)
    while ids.size < args.max_tokens:
        with open(args.corpus, "r", errors="replace") as f:
            f.seek(n_bytes)
            more = f.read(n_bytes)
        if not more:
            break
        n_bytes += n_bytes
        text += more
        ids = np.asarray(tok.encode(text).ids, dtype=np.int64)
    ids = ids[: args.max_tokens]
    n_win = ids.size // args.seq
    windows = torch.from_numpy(ids[: n_win * args.seq].reshape(n_win, args.seq))
    print(f"corpus {ids.size} tokens -> {n_win} windows of {args.seq}", flush=True)

    if args.full_table:
        mask, fb = None, None
    else:
        if not args.compact_mask or not args.fallback_init:
            raise SystemExit("--compact-mask/--fallback-init or --full-table")
        mask = np.load(args.compact_mask)
        fb = torch.from_numpy(np.load(args.fallback_init)).float()
    model = load_compact_qfn(
        args.model_dir, None, args.ple_gguf, windows,
        n_layers=40, dense_device=args.dense_device,
        expert_device=args.expert_device, expert_gpu_layers=set(range(40)),
        expert_gpu0_count=args.gpu0_expert_count,
        compact_mask=mask, fallback_rows=fb, bank_cache=args.cache_dir)
    if args.grad_checkpoint != "none":
        n = enable_grad_checkpointing(model, args.grad_checkpoint)
        print(f"grad checkpoint {args.grad_checkpoint} on {n} expert blocks", flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    device = torch.device(args.dense_device)
    ad = None
    if args.loop:
        cfg = LoopConfig(core_start=args.core_start, core_end=args.core_end,
                         num_passes=args.passes, coda_lora_layers=args.coda,
                         rank=16, alpha=32.0, mixer_rank=128, entry_rank=128)
        ad = LoopAdapter(model, cfg)
        ad.attach()
        ad.to(device)
    if args.branches:
        ns = SimpleNamespace(rank=args.branch_rank, branch_quant=args.branch_quant,
                             branch_target=args.branch_target, quant="lloyd",
                             branch_gate="none",
                             freeze_router=not args.train_router)
        n_br = attach_branches(model, ns)
        print(f"correction branches r{args.branch_rank} {args.branch_target} "
              f"{args.branch_quant}: {n_br/1e6:.2f}M trainable", flush=True)
    if ad is not None:
        # attach_branches freezes everything outside .branch./.gate.; restore
        for p in ad.parameters():
            p.requires_grad_(True)

    if args.branch_init:
        sd = torch.load(args.branch_init, map_location="cpu")
        pref = "model.language_model."
        if sd and all(k.startswith(pref) for k in sd):
            sd = {k[len(pref):]: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"branch init: {args.branch_init} ({len(sd)} tensors)", flush=True)
    if args.freeze_branches:
        for name, p in model.named_parameters():
            if ".branch." in name or ".gate." in name:
                p.requires_grad_(False)
        print("branch weights frozen", flush=True)
    if ad is not None and args.init_adapter:
        ad.load_state_dict(torch.load(args.init_adapter, map_location="cpu"))
        print(f"adapter init: {args.init_adapter}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    print(f"trainable total {n_train/1e6:.2f}M", flush=True)

    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95),
                                weight_decay=0.0)
    else:
        opt = torch.optim.Adafactor(params, lr=args.lr, weight_decay=0.0)
    model.train()
    vocab = model.lm_head.weight.shape[0]
    rec = {"config": vars(args), "trainable": n_train, "steps": []}
    order = torch.randperm(n_win)
    pos = 0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if pos >= n_win:
            order = torch.randperm(n_win)
            pos = 0
        w = windows[int(order[pos])]
        pos += 1
        input_ids = w.unsqueeze(0).to(device)
        ts = time.time()
        opt.zero_grad(set_to_none=True)
        hidden = model(input_ids=input_ids, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden)
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, vocab),
            input_ids[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        lv = float(loss.detach())
        rec["steps"].append({"step": step, "loss": lv, "s": round(time.time() - ts, 2)})
        if step % args.log_every == 0 or step == 1:
            print(f"step {step}/{args.steps} loss {lv:.4f} "
                  f"({time.time()-ts:.1f}s, {(time.time()-t0)/step:.1f}s/step)",
                  flush=True)
        if args.save_every and step % args.save_every == 0:
            save(model, ad, args, out_dir, rec)
    save(model, ad, args, out_dir, rec)
    print(f"done in {(time.time()-t0)/60:.1f} min; wrote {out_dir}", flush=True)


def save(model, ad, args, out_dir: Path, rec) -> None:
    if ad is not None:
        torch.save(ad.state_dict(), out_dir / "loop_adapter.pt")
        (out_dir / "loop_config.json").write_text(
            json.dumps(vars(ad.cfg), indent=1) + "\n")
    if args.branches:
        sd = {k: v.detach().cpu() for k, v in model.named_parameters()
              if ".branch." in k or (".gate." in k and v.requires_grad)}
        torch.save(sd, out_dir / "branches.pt")
    (out_dir / "train.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
