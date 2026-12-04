#!/usr/bin/env python3
"""One QFN compact training step: load dense+compact experts, attach the loop
adapter, run one forward/backward/optimizer step and print the real memory/time.

This is the Q-G2 one-step gate, not a training run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from moe.qwen4exp_compact import load_compact_qfn
from moe.qwen4exp_loop import LoopAdapter, LoopConfig


def rss_gib() -> float:
    try:
        return int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0]) / 1048576
    except Exception:
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/run/media/penis/9EAC1057AC102BF1/flashnext-export")
    ap.add_argument("--shard-dir", default="")
    ap.add_argument("--ple-gguf", default="/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/models-p310/flashnext/Scion-FlashNext-176B-A6B-Q6_K.gguf")
    ap.add_argument("--cache-dir", default="/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/q2-compact-cache")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--core-start", type=int, default=16)
    ap.add_argument("--core-end", type=int, default=32)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--coda", type=int, default=8)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dense-device", default="cuda:0")
    ap.add_argument("--expert-device", default="cuda:1")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results/qfn/q2-one-step.json"))
    args = ap.parse_args()

    shard_dir = args.shard_dir or str(Path(args.model_dir) / "shards")
    torch.manual_seed(0)
    ids = torch.randint(0, 248320, (1, args.seq))
    # core on GPU1; the rest of the experts on host RAM
    gpu_layers = set(range(0, 11)) | set(range(args.core_start, args.core_end))
    t0 = time.time()
    model = load_compact_qfn(args.model_dir, shard_dir, args.ple_gguf, ids,
                             n_layers=args.layers, dense_device=args.dense_device,
                             expert_device=args.expert_device,
                             expert_gpu_layers=gpu_layers,
                             bank_cache=args.cache_dir)
    load_s = time.time() - t0

    for p in model.parameters():
        p.requires_grad_(False)
    ad = LoopAdapter(model, LoopConfig(core_start=args.core_start, core_end=args.core_end,
                                       num_passes=args.passes,
                                       coda_lora_layers=args.coda,
                                       rank=16, alpha=32.0,
                                       mixer_rank=128, entry_rank=128))
    ad.attach()
    ad.to(args.dense_device)
    params = [p for p in ad.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    n_ad = sum(p.numel() for p in params)
    print(f"loaded in {load_s:.1f}s; adapter {n_ad/1e6:.2f}M trainable; "
          f"seq {args.seq}; steps {args.steps}", flush=True)

    ids = ids.to(args.dense_device)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    rec = {"layers": args.layers, "seq": args.seq, "steps": args.steps,
           "adapter_params": n_ad, "load_s": round(load_s, 1), "losses": [],
           "step_s": [], "vram_gib": {}, "rss_gib": None}
    for step in range(1, args.steps + 1):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.lm_head(out)
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                               ids[:, 1:].reshape(-1))
        t_fwd = time.time() - t0
        t0 = time.time()
        loss.backward()
        t_bwd = time.time() - t0
        t0 = time.time()
        opt.step()
        t_opt = time.time() - t0
        lv = float(loss.detach())
        rec["losses"].append(lv)
        rec["step_s"].append({"fwd": round(t_fwd, 2), "bwd": round(t_bwd, 2),
                              "opt": round(t_opt, 2), "total": round(t_fwd + t_bwd + t_opt, 2)})
        print(f"step {step}: loss {lv:.4f} fwd {t_fwd:.2f}s bwd {t_bwd:.2f}s "
              f"opt {t_opt:.2f}s", flush=True)
    for d in (0, 1):
        rec["vram_gib"][f"cuda:{d}"] = round(torch.cuda.max_memory_allocated(d) / 2**30, 2)
    rec["rss_gib"] = round(rss_gib(), 2)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == "__main__":
    main()
