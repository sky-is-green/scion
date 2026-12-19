"""Stage-2 PTQ-aware EOS recovery: deployment-faithful training.
Layers 0-38: frozen PTQ-dequantized merged experts (precomputed Lloyd3
group128 codes+scales on GPU -- bit-identical to GGUF PTQ1_0 decode).
Layer 39: PtqAwareExperts39 (merged float + adapters, STE PTQ, annealed).
Eval (alpha=1) is therefore true deployment expert semantics (only body/
PLE/runtime numerics differ from Loom). --eval-only evaluates an init
checkpoint without training.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
from qwen4exp_proxy import _q4_text_config, patch_indexer, _encode_slice, unpack_ternary_codes  # noqa: E402
from eval_top12 import evaluate as corrected_evaluate  # noqa: E402
from train_eos_recovery import load_sequences, lm_loss_chunked, EOS  # noqa: E402
from train_ptq39aware import PtqAwareExperts39  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

PACKED_FOLD = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
LAYER = 39


def merged_bank(d, dev):
    """Merged float expert banks [E,rows,cols] for gu/dn from a fold pack."""
    out = {}
    mu_x = d["mu_x"].float()
    mu_x_sq = (mu_x ** 2).sum().clamp_min(1e-12)
    for tag in ("gu", "dn"):
        t = unpack_trits(d[f"{tag}_pack"], int(d[f"{tag}_n"]), tuple(d[f"{tag}_shape"]))
        w = (d[f"{tag}_row"].float()[:, :, None] * d[f"{tag}_col"].float()[:, None, :]
             * t.float())
        if tag == "gu":
            v = d["gu_fold_v"].float()
            w = w + v[:, :, None] * mu_x[None, None, :] / mu_x_sq
        else:
            muh = d["mu_h"].float()
            denom = (muh ** 2).sum(-1).clamp_min(1e-12)
            w = w + d["dn_fold_v"].float()[:, :, None] * muh[:, None, :] / denom[:, None, None]
        out[tag] = w.to(dev)
    return out


class FrozenPtqExperts(nn.Module):
    """Decodes precomputed PTQ codes per routed expert."""

    def __init__(self, gu_codes, gu_scales, dn_codes, dn_scales, config):
        super().__init__()
        self.gu_codes = gu_codes
        self.gu_scales = gu_scales
        self.dn_codes = dn_codes
        self.dn_scales = dn_scales
        self.num_experts = gu_codes.shape[0]
        self.act_fn = ACT2FN[config.hidden_act]

    @staticmethod
    def _dec(codes, scales, shape, dev=None):
        t = unpack_ternary_codes(codes).float()
        out = (t * scales.float().unsqueeze(-1)).reshape(shape)
        return out.to(dev) if (dev is not None and out.device != dev) else out

    use_ckpt = False

    def _expert_y(self, cur, e, w):
        wg = self._dec(self.gu_codes[e], self.gu_scales[e], (1024, 2048), dev=cur.device)
        z = cur @ wg.T
        gate, up = z.chunk(2, -1)
        h = self.act_fn(gate) * up
        wd = self._dec(self.dn_codes[e], self.dn_scales[e], (2048, 512), dev=cur.device)
        y = h @ wd.T
        return y * w

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for ei in hit:
            e = int(ei[0])
            pos, tok_idx = torch.where(mask[e])
            cur = hidden_states[tok_idx].float()
            w = top_k_weights[tok_idx, pos, None].float()
            if self.use_ckpt and torch.is_grad_enabled():
                y = torch.utils.checkpoint.checkpoint(self._expert_y, cur, e, w, use_reentrant=False)
            else:
                y = self._expert_y(cur, e, w)
            final.index_add_(0, tok_idx, y.to(final.dtype))
        return final


def _merged_chunk(d, tag, s0, s1, dev):
    t = unpack_trits(d[f"{tag}_pack"][s0:s1], int(d[f"{tag}_n"]),
                     tuple(d[f"{tag}_shape"])).to(dev).float()
    w = (d[f"{tag}_row"][s0:s1].float().to(dev)[:, :, None]
         * d[f"{tag}_col"][s0:s1].float().to(dev)[:, None, :] * t)
    del t
    if tag == "gu":
        mu = d["mu_x"].float().to(dev)
        sq = (mu ** 2).sum().clamp_min(1e-12)
        w = w + d["gu_fold_v"][s0:s1].float().to(dev)[:, :, None] * mu[None, None, :] / sq
    else:
        muh = d["mu_h"][s0:s1].float().to(dev)
        denom = (muh ** 2).sum(-1).clamp_min(1e-12)
        w = w + d["dn_fold_v"][s0:s1].float().to(dev)[:, :, None] * muh[:, None, :] / denom[:, None, None]
    return w


def build_ptq_base(model, config, dev, upto=39):
    """Replace layers [0,upto) standard experts with FrozenPtqExperts."""
    t0 = time.time()
    for li in range(upto):
        d = torch.load(PACKED_FOLD / f"layer{li:02d}.pack.pt", map_location="cpu")
        gu_codes = torch.empty(256, 1024, 16, 32, dtype=torch.uint8, device=dev)
        gu_scales = torch.empty(256, 1024, 16, dtype=torch.float16, device=dev)
        dn_codes = torch.empty(256, 2048, 4, 32, dtype=torch.uint8, device=dev)
        dn_scales = torch.empty(256, 2048, 4, dtype=torch.float16, device=dev)
        for s0 in range(0, 256, 32):
            wg = _merged_chunk(d, "gu", s0, s0 + 32, dev)
            c, s = _encode_slice(wg, 128, "lloyd")
            gu_codes[s0:s0 + 32] = c; gu_scales[s0:s0 + 32] = s
            del wg, c, s
            wd = _merged_chunk(d, "dn", s0, s0 + 32, dev)
            c, s = _encode_slice(wd, 128, "lloyd")
            dn_codes[s0:s0 + 32] = c; dn_scales[s0:s0 + 32] = s
            del wd, c, s
        del d
        model.layers[li].mlp.experts = FrozenPtqExperts(
            gu_codes, gu_scales, dn_codes, dn_scales, config)
        if li % 8 == 7 or li == 0:
            print(f"ptq base layer {li} done {time.time()-t0:.0f}s "
                  f"peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
        torch.cuda.empty_cache()
    print(f"ptq base built {time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eos-weight", type=float, default=1.0)
    ap.add_argument("--bnd-weight", type=float, default=1.0)
    ap.add_argument("--lm-weight", type=float, default=0.25)
    ap.add_argument("--anneal-steps", type=int, default=80)
    ap.add_argument("--eval-every-steps", type=int, default=26)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--concl-weight", type=float, default=3.0)
    ap.add_argument("--concl-hinge-weight", type=float, default=1.0)
    ap.add_argument("--init-adapter", default=str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery-ptqaware/layer39-ptqaware-step182.pt"))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-dir", default=str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery-ptqfull"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = args.topk
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = load_sequences(tok)
    train = [s for s in seqs if s["split"] == "train"]
    held = [s for s in seqs if s["split"] == "heldout"]
    if args.max_train:
        train = train[:args.max_train]

    model = build_model(str(PACKED_FOLD), True, dev, config)
    model.requires_grad_(False)
    build_ptq_base(model, config, dev, upto=39)
    d39 = torch.load(PACKED_FOLD / f"layer{LAYER:02d}.pack.pt", map_location="cpu")
    experts = PtqAwareExperts39(d39, config, dev, rank=16)
    del d39
    if args.init_adapter:
        experts.load_state_dict(torch.load(args.init_adapter, map_location="cpu"))
        print(f"init adapters {args.init_adapter}", flush=True)
    for p in experts.parameters():
        p.requires_grad_(True)
    model.layers[LAYER].mlp.experts = experts
    model.eval()
    experts.alpha = 1.0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = {"args": vars(args), "evals": []}

    def run_eval(tag, step):
        prev = experts.alpha
        experts.alpha = 1.0
        summ = corrected_evaluate(model, held[:args.eval_limit or None], tok, dev, open_id)
        experts.alpha = prev
        rows = []
        print(f"EVAL {tag} step{step}: {summ}", flush=True)
        ck = out_dir / f"layer{LAYER}-ptqfull-step{step}.pt"
        torch.save(experts.state_dict(), ck)
        history["evals"].append({"tag": tag, "step": step, "summary": summ, "checkpoint": str(ck)})
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        return summ

    run_eval("initial", 0)
    if args.eval_only:
        print("EVAL-ONLY done", flush=True)
        return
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
            concl = [b for b in s["boundaries"] if b["label"] == 248069]
            if concl:
                cidx = torch.tensor([b["logit_idx"] for b in concl], device=dev)
                clab = torch.full((len(concl),), 248069, device=dev, dtype=torch.long)
                concl_ce = F.cross_entropy(logits[cidx], clab)
                concl_hinge = F.relu(logits[cidx, EOS] - logits[cidx, 248069] + 2.0).mean()
            else:
                concl_ce = torch.zeros((), device=dev)
                concl_hinge = torch.zeros((), device=dev)
            loss = (args.lm_weight * lm + args.eos_weight * eos_ce + args.bnd_weight * bnd_ce
                    + args.concl_weight * concl_ce + args.concl_hinge_weight * concl_hinge)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1; n += 1; tot += float(loss.detach())
            if n % 10 == 0:
                print(f"  ep{ep} step{step} a={experts.alpha:.2f} loss {tot/n:.4f} "
                      f"lm {float(lm.detach()):.3f} eos {float(eos_ce.detach()):.3f} "
                      f"bnd {float(bnd_ce.detach()):.3f} concl {float(concl_ce.detach()):.3f}/"
                      f"{float(concl_hinge.detach()):.3f} {time.time()-t0:.0f}s "
                      f"peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
            del out, logits, lm, eos_ce, bnd_ce, concl_ce, concl_hinge, loss, ids
            if args.eval_every_steps and step % args.eval_every_steps == 0:
                run_eval(f"ep{ep}", step)
        print(f"epoch {ep} done loss {tot/max(n,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        if not args.eval_every_steps or step % args.eval_every_steps != 0:
            run_eval(f"epoch{ep}", step)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
