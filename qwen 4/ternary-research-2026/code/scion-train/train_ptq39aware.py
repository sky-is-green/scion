"""PTQ-aware EOS recovery (stage 1): train layer-39 float adapters through
the deployment PTQ quantization (merged W+fold+adapter -> Lloyd3 group128
quantize/dequantize with straight-through estimator). Layers 0-38 exact
fold ternary (stage-1 approximation; ptqall transfer evaluated separately).
Loss/eval: balanced v2 objective (LM + final-EOS + boundary continuation).
Export note: trained float adapters must be merged+PTQ-encoded directly
(float-adapter exporter path), NOT ternarized first.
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
from eval_ptq_sim import ptq_dequant  # noqa: E402
from pack_scion import unpack_trits  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences, eval_eos, lm_loss_chunked, EOS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

PACKED_FOLD = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
LAYER = 39


class PtqAwareExperts39(nn.Module):
    """Layer-39 merged-weight experts with trainable adapters + STE PTQ."""

    def __init__(self, d, config, dev, rank=16):
        super().__init__()
        self.alpha = 1.0
        self.num_experts = int(d["gu_pack"].shape[0])
        self.act_fn = ACT2FN[config.hidden_act]
        self.mu_x = d["mu_x"].to(dev, torch.float32)
        self.mu_h = d["mu_h"].to(dev, torch.float32)
        self.gu_fold_v = d["gu_fold_v"].to(dev, torch.float32)
        self.dn_fold_v = d["dn_fold_v"].to(dev, torch.float32)
        self.mu_x_sq = (self.mu_x ** 2).sum().clamp_min(1e-12)
        self.mu_h_sq = (self.mu_h ** 2).sum(-1).clamp_min(1e-12)
        for tag in ("gu", "dn"):
            setattr(self, f"{tag}_pack", d[f"{tag}_pack"].to(dev))
            setattr(self, f"{tag}_n", int(d[f"{tag}_n"]))
            setattr(self, f"{tag}_shape", tuple(d[f"{tag}_shape"]))
            setattr(self, f"{tag}_row", d[f"{tag}_row"].to(dev, torch.float32))
            setattr(self, f"{tag}_col", d[f"{tag}_col"].to(dev, torch.float32))
        E = self.num_experts
        self.gu_A = nn.Parameter(torch.zeros(E, 1024, rank, device=dev))
        self.gu_B = nn.Parameter(torch.randn(E, rank, 2048, device=dev) * 0.02)
        self.dn_A = nn.Parameter(torch.zeros(E, 2048, rank, device=dev))
        self.dn_B = nn.Parameter(torch.randn(E, rank, 512, device=dev) * 0.02)

    def _w(self, tag, e):
        return unpack_trits(getattr(self, f"{tag}_pack")[e:e + 1],
                            getattr(self, f"{tag}_n"),
                            getattr(self, f"{tag}_shape"))[0]

    def _merged_q(self, tag, e):
        t = self._w(tag, e).float()
        w = getattr(self, f"{tag}_row")[e][:, None] * getattr(self, f"{tag}_col")[e][None, :] * t
        if tag == "gu":
            w = w + self.gu_A[e] @ self.gu_B[e]
            w = w + self.gu_fold_v[e][:, None] * self.mu_x[None, :] / self.mu_x_sq
        else:
            w = w + self.dn_A[e] @ self.dn_B[e]
            muh = self.mu_h[e]
            w = w + self.dn_fold_v[e][:, None] * muh[None, :] / (muh ** 2).sum().clamp_min(1e-12)
        wq = ptq_dequant(w)
        # STE + annealing: forward = W + alpha*(PTQ(W)-W); alpha=1 is deployment.
        return w + self.alpha * (wq - w).detach()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for ei in hit:
            e = ei[0]
            pos, tok_idx = torch.where(mask[e])
            cur = hidden_states[tok_idx].float()
            wg = self._merged_q("gu", e)
            z = cur @ wg.T
            gate, up = z.chunk(2, -1)
            h = self.act_fn(gate) * up
            wd = self._merged_q("dn", e)
            y = h @ wd.T
            y = y * top_k_weights[tok_idx, pos, None].float()
            final.index_add_(0, tok_idx, y.to(final.dtype))
        return final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eos-weight", type=float, default=1.0)
    ap.add_argument("--bnd-weight", type=float, default=1.0)
    ap.add_argument("--lm-weight", type=float, default=0.25)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval-every-steps", type=int, default=26)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--anneal-steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default=str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery-ptqaware"))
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
    print(f"train {len(train)} heldout {len(held)}", flush=True)

    model = build_model(str(PACKED_FOLD), True, dev, config)
    model.requires_grad_(False)
    d39 = torch.load(PACKED_FOLD / f"layer{LAYER:02d}.pack.pt", map_location="cpu")
    experts = PtqAwareExperts39(d39, config, dev, rank=args.rank)
    del d39
    for p in experts.parameters():
        p.requires_grad_(True)
    model.layers[LAYER].mlp.experts = experts
    model.eval()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = {"args": vars(args), "evals": []}

    def run_eval(tag, step):
        prev_alpha = experts.alpha
        experts.alpha = 1.0  # true deployment PTQ
        rows, summ = eval_eos(model, held, tok, dev, limit=args.eval_limit or None)
        experts.alpha = prev_alpha
        print(f"EVAL {tag} step{step}: {summ}", flush=True)
        ck = out_dir / f"layer{LAYER}-ptqaware-step{step}.pt"
        torch.save(experts.state_dict(), ck)
        history["evals"].append({"tag": tag, "step": step, "summary": summ, "checkpoint": str(ck)})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    run_eval("initial", 0)
    params = [p for p in experts.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    step = 0
    for ep in range(args.epochs):
        order = train[:]
        rng.shuffle(order)
        tot, n = 0.0, 0
        t0 = time.time()
        for s in order:
            experts.alpha = min(1.0, (step + 1) / max(args.anneal_steps, 1))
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
        print(f"epoch {ep} done loss {tot/max(n,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        if not args.eval_every_steps or step % args.eval_every_steps != 0:
            run_eval(f"epoch{ep}", step)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
