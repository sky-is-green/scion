#!/usr/bin/env python3
"""Heal a compact Q4_G128 PLE table.

Trains the 16 per-head fallback rows (and optionally rank-16 LoRA on the PLE
key/value projections) with next-token CE on a text shard.  The dense body and
compact experts stay frozen; the loop adapter is a separate stage.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from moe.qwen4exp_compact import load_compact_qfn
from moe.qwen4exp_proxy import (enable_grad_checkpointing, load_ple_rows_gguf,
                               text_layers)


class LoRALinear(nn.Module):
    """Frozen Linear plus a float32 low-rank delta, zero at init."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / max(int(rank), 1)
        self.enabled = True
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(self.rank, base.in_features,
                                          dtype=torch.float32, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, self.rank,
                                          dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        h = x.float() @ self.A.T
        return out + (h @ self.B.T).to(out.dtype) * self.scale


def attach_ple_lora(model, rank: int, alpha: float) -> int:
    n = 0
    for layer in text_layers(model):
        ple = getattr(layer, "ple", None)
        if ple is None:
            continue
        ple.key_proj = LoRALinear(ple.key_proj, rank, alpha)
        ple.value_proj = LoRALinear(ple.value_proj, rank, alpha)
        n += 2
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ple-gguf", required=True, help="full Q4_G128 table")
    ap.add_argument("--compact-mask", required=True)
    ap.add_argument("--fallback-init", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=500_000)
    ap.add_argument("--char-offset", type=int, default=0,
                    help="start of the corpus slice; keep it disjoint from the "
                         "row-selection corpus so the fallback rows get gradient")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lora-rank", type=int, default=0,
                    help="0 = fallback rows only; 16 = also PLE key/value LoRA")
    ap.add_argument("--lora-lr", type=float, default=5e-4)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--kd", action="store_true",
                    help="distil to the same model with the window's full-table rows")
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=2.0)
    ap.add_argument("--grad-checkpoint", choices=["none", "expert", "block"],
                    default="expert")
    ap.add_argument("--dense-device", default="cuda:0")
    ap.add_argument("--expert-device", default="cuda:1")
    ap.add_argument("--gpu0-expert-count", type=int, default=16)
    ap.add_argument("--cache-dir", default="/tmp/opencode/q2-qwen4-cache")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(args.tokenizer)
    # English averages ~4 chars/token; read a prefix and extend if short
    start = args.char_offset
    n_bytes = max(1 << 20, args.max_tokens * 6)
    with open(args.corpus, "r", errors="replace") as f:
        f.seek(start)
        text = f.read(n_bytes)
    ids = np.asarray(tok.encode(text).ids, dtype=np.int64)
    while ids.size < args.max_tokens:
        with open(args.corpus, "r", errors="replace") as f:
            f.seek(start + n_bytes)
            more = f.read(n_bytes)
        if not more:
            break
        n_bytes += n_bytes
        text += more
        ids = np.asarray(tok.encode(text).ids, dtype=np.int64)
    ids = ids[: args.max_tokens]
    n_win = ids.size // args.seq
    if n_win < 2:
        raise SystemExit(f"corpus too small: {ids.size} tokens, seq {args.seq}")
    windows = torch.from_numpy(ids[: n_win * args.seq].reshape(n_win, args.seq))
    print(f"corpus {ids.size} tokens -> {n_win} windows of {args.seq}", flush=True)

    mask = np.load(args.compact_mask)
    fb = torch.from_numpy(np.load(args.fallback_init)).float()
    model = load_compact_qfn(
        args.model_dir, None, args.ple_gguf, windows,
        n_layers=40, dense_device=args.dense_device,
        expert_device=args.expert_device, expert_gpu_layers=set(range(40)),
        expert_gpu0_count=args.gpu0_expert_count,
        compact_mask=mask, fallback_rows=fb,
        bank_cache=args.cache_dir)

    tab = None
    ple_emb = None
    for layer in text_layers(model):
        ple = getattr(layer, "ple", None)
        if ple is not None:
            ple_emb = ple.ple_embedding
            tab = ple.ple_embedding.ngram_embedding
    if tab is None:
        raise SystemExit("no PLE table found")
    print(f"PLE table: {tab.n_rows()} selected rows, fallback "
          f"{tuple(tab.fallback.shape)}", flush=True)

    if args.grad_checkpoint != "none":
        n_ck = enable_grad_checkpointing(model, args.grad_checkpoint)
        print(f"grad checkpoint: {args.grad_checkpoint} on {n_ck} blocks", flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    tab.fallback.requires_grad_(True)
    groups = [{"params": [tab.fallback], "lr": args.lr}]
    if args.lora_rank > 0:
        n_lora = attach_ple_lora(model, args.lora_rank, args.lora_alpha)
        lora_params = [p for m in model.modules() if isinstance(m, LoRALinear)
                       for p in (m.A, m.B)]
        groups.append({"params": lora_params, "lr": args.lora_lr})
        print(f"PLE LoRA: {n_lora} projections, {args.lora_rank} rank, "
              f"{sum(p.numel() for p in lora_params)/1e6:.3f}M params", flush=True)

    trainable = [p for g in groups for p in g["params"]]
    n_train = sum(p.numel() for p in trainable)
    print(f"trainable {n_train/1e6:.4f}M params", flush=True)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)

    model.train()
    device = torch.device(args.dense_device)
    vocab = model.lm_head.weight.shape[0]
    rec = {"steps": [], "args": vars(args)}
    t_start = time.time()
    window_order = torch.randperm(n_win)
    pos = 0
    for step in range(1, args.steps + 1):
        if pos >= n_win:
            window_order = torch.randperm(n_win)
            pos = 0
        w = windows[int(window_order[pos])]
        pos += 1
        input_ids = w.unsqueeze(0).to(device)
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        teacher_logits = None
        if args.kd:
            tab.start_recording()
            with torch.no_grad():
                ple_emb(input_ids, None)
            ids_flat = tab.stop_recording(ordered=True)
            hd = 128  # ple_embed_dim / n_heads
            ids_flat = ids_flat.reshape(-1)
            uniq = torch.unique(ids_flat)
            _, full_rows = load_ple_rows_gguf(uniq, args.ple_gguf,
                                              dtype=torch.bfloat16)
            row_pos = torch.searchsorted(uniq, ids_flat)
            emb = full_rows[row_pos].reshape(1, input_ids.shape[1], -1, hd).to(device)
            for m in model.modules():
                if isinstance(m, LoRALinear):
                    m.enabled = False
            tab.set_override(emb)
            with torch.no_grad():
                t_out = model(input_ids=input_ids, use_cache=False).last_hidden_state
                teacher_logits = model.lm_head(t_out).float()
            tab.clear_override()
            for m in model.modules():
                if isinstance(m, LoRALinear):
                    m.enabled = True
        out = model(input_ids=input_ids, use_cache=False).last_hidden_state
        logits = model.lm_head(out)
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, vocab),
            input_ids[:, 1:].reshape(-1))
        if teacher_logits is not None:
            T = args.kd_temp
            log_p = F.log_softmax(logits[:, :-1].float() / T, dim=-1)
            log_q = F.log_softmax(teacher_logits[:, :-1] / T, dim=-1)
            kl = F.kl_div(log_p, log_q, log_target=True,
                          reduction="batchmean") * (T * T)
            kl = kl / (input_ids.shape[1] - 1)  # per-token mean
            loss = loss + args.kd_weight * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        lv = float(loss.detach())
        rec["steps"].append({"step": step, "loss": lv,
                             "s": round(time.time() - t0, 2)})
        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t_start
            print(f"step {step}/{args.steps} loss {lv:.4f} "
                  f"({time.time()-t0:.1f}s, {elapsed/step:.1f}s/step)", flush=True)
        if step % 100 == 0:
            save_state(out_dir, tab, model, args)
            (out_dir / "train.json").write_text(json.dumps(rec, indent=1) + "\n")

    save_state(out_dir, tab, model, args)
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out_dir / "train.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"done in {(time.time()-t_start)/60:.1f} min; wrote {out_dir}", flush=True)


def save_state(out_dir: Path, tab, model, args) -> None:
    np.save(out_dir / "fallback.npy", tab.fallback.detach().float().cpu().numpy())
    lora = {}
    for layer in text_layers(model):
        ple = getattr(layer, "ple", None)
        if ple is None or not isinstance(ple.key_proj, LoRALinear):
            continue
        lora["key_proj"] = {
            "A": ple.key_proj.A.detach().cpu(),
            "B": ple.key_proj.B.detach().cpu(),
            "scale": ple.key_proj.scale,
        }
        lora["value_proj"] = {
            "A": ple.value_proj.A.detach().cpu(),
            "B": ple.value_proj.B.detach().cpu(),
            "scale": ple.value_proj.scale,
        }
    if lora:
        torch.save(lora, out_dir / "ple_lora.pt")
    print(f"saved fallback {tuple(tab.fallback.shape)} to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
