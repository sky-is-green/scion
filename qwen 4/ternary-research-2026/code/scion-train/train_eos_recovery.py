"""Last-layer EOS recovery v2: train float rank-16 adapters on layer 39
(fold parameterization) of the 32k ternary student.

Loss (balanced discrimination, v1 global-EOS-bias lesson):
  loss = lm_weight * LM_CE(all positions)
       + eos_weight * CE(final position -> EOS 248046)
       + bnd_weight * mean CE(intermediate '.'-boundary positions -> true
                              continuation token)
Boundary positions teach "continue here, do not end" in think and
intermediate final sentences; final position teaches "end here".
All base weights frozen; only layer-39 gu/dn adapter factors train.
Zero-init adapters == unmodified fold model at start.
Eval/checkpoint every --eval-every-steps on held-out seqs: final EOS
gap/rank, boundary EOS-top fraction, LM CE. One spare card only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from pack_scion import unpack_trits  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

EOS = 248046
THINK_END = 248069
CORPUS = WORK / "scion-train-qwen4-2026-12/s1/facet-corpus.json"
PACKED_FOLD = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
LAYER = 39


class FoldExpertsWithAdapters(nn.Module):
    """Fold-mode TernaryExperts for one layer + trainable float adapters."""

    def __init__(self, d, config, dev, rank=16):
        super().__init__()
        self.num_experts = int(d["gu_pack"].shape[0])
        self.act_fn = ACT2FN[config.hidden_act]
        self.mu_x = d["mu_x"].to(dev, torch.float32)
        self.mu_h = d["mu_h"].to(dev, torch.float32)
        self.gu_fold_v = d["gu_fold_v"].to(dev, torch.float32)
        self.dn_fold_v = d["dn_fold_v"].to(dev, torch.float32)
        self.mu_x_sq = (self.mu_x ** 2).sum().clamp_min(1e-12)
        self.mu_h_sq = (self.mu_h ** 2).sum(-1).clamp_min(1e-12)
        for tag, key in (("gu", "gu"), ("dn", "dn")):
            setattr(self, f"{tag}_pack", d[f"{key}_pack"].to(dev))
            setattr(self, f"{tag}_n", int(d[f"{key}_n"]))
            setattr(self, f"{tag}_shape", tuple(d[f"{key}_shape"]))
            setattr(self, f"{tag}_row", d[f"{key}_row"].to(dev, torch.float32))
            setattr(self, f"{tag}_col", d[f"{key}_col"].to(dev, torch.float32))
        E = self.num_experts
        self.gu_A = nn.Parameter(torch.zeros(E, 1024, rank, device=dev))
        self.gu_B = nn.Parameter(torch.randn(E, rank, 2048, device=dev) * 0.02)
        self.dn_A = nn.Parameter(torch.zeros(E, 2048, rank, device=dev))
        self.dn_B = nn.Parameter(torch.randn(E, rank, 512, device=dev) * 0.02)
        self.rank = rank

    def _w(self, tag, e):
        return unpack_trits(getattr(self, f"{tag}_pack")[e:e + 1],
                            getattr(self, f"{tag}_n"),
                            getattr(self, f"{tag}_shape"))[0]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx].float()
            t = self._w("gu", e).to(cur.dtype)
            z = ((cur * self.gu_col[e]) @ t.T) * self.gu_row[e]
            z = z + ((cur @ self.mu_x) / self.mu_x_sq)[:, None] * self.gu_fold_v[e]
            z = z + ((cur @ self.gu_B[e].T) @ self.gu_A[e].T)
            gate, up = z.chunk(2, -1)
            h = self.act_fn(gate) * up
            t = self._w("dn", e).to(cur.dtype)
            y = ((h * self.dn_col[e]) @ t.T) * self.dn_row[e]
            y = y + ((h @ self.mu_h[e]) / self.mu_h_sq[e])[:, None] * self.dn_fold_v[e]
            y = y + ((h @ self.dn_B[e].T) @ self.dn_A[e].T)
            y = y * top_k_weights[token_idx, top_k_pos, None].float()
            final_hidden_states.index_add_(0, token_idx, y.to(final_hidden_states.dtype))
        return final_hidden_states


def load_sequences(tok):
    rows = json.load(open(CORPUS))
    seqs = []
    for r in rows:
        if r["finish_reason"] != "stop" or not r["content"].strip():
            continue
        prompt = tok.apply_chat_template([{"role": "user", "content": r["question"]}],
                                         tokenize=False, add_generation_prompt=True)
        full = prompt + r["reasoning"] + "</think>" + r["content"]
        ids = tok(full, add_special_tokens=False).input_ids + [EOS]
        texts = [tok.decode([t]) for t in ids]
        think_end = ids.index(THINK_END) if THINK_END in ids else len(ids)
        boundaries = []
        for p in range(1, len(ids) - 1):
            if p == len(ids) - 2:
                continue  # final EOS position
            if texts[p - 1].rstrip().endswith("."):
                boundaries.append({"logit_idx": p - 1, "label": ids[p],
                                   "segment": "think" if p <= think_end else "final"})
        seqs.append({"i": r["i"], "split": r["split"], "q": r["question"],
                     "ids": ids, "boundaries": boundaries})
    return seqs


@torch.no_grad()
def eval_eos(model, seqs, tok, dev, limit=None):
    rows = []
    bnd_top = {"think": [0, 0], "final": [0, 0]}  # [eos_top_count, n]
    lm_ces = []
    for s in seqs[:limit]:
        ids = torch.tensor([s["ids"]], device=dev)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    use_cache=False, ple_input_ids=ids)
        logits = model.lm_head(out.last_hidden_state[0]).float()
        lm_ces.append(float(F.cross_entropy(logits[:-1], ids[0, 1:])))
        for b in s["boundaries"]:
            lg = logits[b["logit_idx"]]
            bnd_top[b["segment"]][1] += 1
            if int(lg.argmax().item()) == EOS:
                bnd_top[b["segment"]][0] += 1
        fin = logits[-2]
        rows.append({"i": s["i"], "q": s["q"],
                     "eos_gap": float(fin.max()) - float(fin[EOS]),
                     "eos_rank": int((fin > fin[EOS]).sum().item()) + 1,
                     "top": tok.decode([int(fin.argmax().item())])})
        del out, logits, ids
    summ = {"n": len(rows)}
    if rows:
        gaps = [r["eos_gap"] for r in rows]
        summ.update({"median_gap": statistics.median(gaps),
                     "mean_gap": statistics.mean(gaps), "max_gap": max(gaps),
                     "rank1": sum(r["eos_rank"] == 1 for r in rows),
                     "rank_le3": sum(r["eos_rank"] <= 3 for r in rows),
                     "lm_ce_mean": statistics.mean(lm_ces)})
    for seg, (top, n) in bnd_top.items():
        summ[f"{seg}_bnd_n"] = n
        summ[f"{seg}_bnd_eos_top_frac"] = (top / n) if n else 0.0
    return rows, summ


def lm_loss_chunked(logits, labels):
    total, n = 0.0, labels.numel()
    for s0 in range(0, n, 64):
        total = total + F.cross_entropy(logits[s0:s0 + 64], labels[s0:s0 + 64], reduction="sum")
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eos-weight", type=float, default=1.0)
    ap.add_argument("--bnd-weight", type=float, default=1.0)
    ap.add_argument("--lm-weight", type=float, default=0.25)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--eval-every-steps", type=int, default=26)
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default=str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)

    seqs = load_sequences(tok)
    train = [s for s in seqs if s["split"] == "train"]
    held = [s for s in seqs if s["split"] == "heldout"]
    if args.max_train:
        train = train[:args.max_train]
    print(f"sequences train {len(train)} heldout {len(held)} "
          f"len mean {statistics.mean(len(s['ids']) for s in seqs):.0f} "
          f"max {max(len(s['ids']) for s in seqs)} "
          f"boundaries/seq {statistics.mean(len(s['boundaries']) for s in seqs):.1f}", flush=True)

    model = build_model(str(PACKED_FOLD), True, dev, config)
    model.requires_grad_(False)
    d39 = torch.load(PACKED_FOLD / f"layer{LAYER:02d}.pack.pt", map_location="cpu")
    experts = FoldExpertsWithAdapters(d39, config, dev, rank=args.rank)
    del d39
    if args.init_adapter:
        experts.load_state_dict(torch.load(args.init_adapter, map_location="cpu"))
        print(f"init adapters from {args.init_adapter}", flush=True)
    for p in experts.parameters():
        p.requires_grad_(True)
    model.layers[LAYER].mlp.experts = experts
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = {"args": vars(args), "evals": []}

    def run_eval(tag, step):
        rows, summ = eval_eos(model, held, tok, dev, limit=args.eval_limit or None)
        print(f"EVAL {tag} step{step}: {summ}", flush=True)
        ck = out_dir / f"layer{LAYER}-float-step{step}.pt"
        torch.save(experts.state_dict(), ck)
        history["evals"].append({"tag": tag, "step": step, "summary": summ,
                                 "checkpoint": str(ck), "rows": rows})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        return summ

    run_eval("initial", 0)
    params = [p for p in experts.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    rng = random.Random(args.seed)
    step = 0
    for ep in range(args.epochs):
        order = train[:]
        rng.shuffle(order)
        tot, n = 0.0, 0
        t0 = time.time()
        for s in order:
            ids = torch.tensor([s["ids"]], device=dev)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, ple_input_ids=ids)
            logits = model.lm_head(out.last_hidden_state[0]).float()
            lm = lm_loss_chunked(logits[:-1], ids[0, 1:])
            eos_ce = F.cross_entropy(logits[-2].unsqueeze(0), torch.tensor([EOS], device=dev))
            if s["boundaries"]:
                bidx = torch.tensor([b["logit_idx"] for b in s["boundaries"]], device=dev)
                blab = torch.tensor([b["label"] for b in s["boundaries"]], device=dev)
                bnd_ce = F.cross_entropy(logits[bidx], blab)
            else:
                bnd_ce = torch.zeros((), device=dev)
            loss = args.lm_weight * lm + args.eos_weight * eos_ce + args.bnd_weight * bnd_ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1; n += 1; tot += float(loss.detach())
            if n % 10 == 0:
                print(f"  ep{ep} step{step} loss {tot/n:.4f} lm {float(lm.detach()):.3f} "
                      f"eos {float(eos_ce.detach()):.3f} bnd {float(bnd_ce.detach()):.3f} "
                      f"{time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
            del out, logits, lm, eos_ce, bnd_ce, loss, ids
            if args.eval_every_steps and step % args.eval_every_steps == 0:
                run_eval(f"ep{ep}", step)
        print(f"epoch {ep} done steps {step} mean loss {tot/max(n,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        if not args.eval_every_steps or step % args.eval_every_steps != 0:
            run_eval(f"epoch{ep}", step)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
