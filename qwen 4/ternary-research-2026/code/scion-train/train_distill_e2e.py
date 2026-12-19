"""End-to-end distillation pilot (T-Inkling v1.1 recipe adapted):
codes frozen; train expert row/col scales (all layers), RMSNorm gains,
rank-16 attention LoRA (full-attn q/k/v/o). Loss = CE + KL(teacher top64).
Data: mixed seqs + teacher topk cache. Gradient checkpointing, batch1.
Saves distill-ckpt.pt with scales/norms/lora states + init CE/KL evals.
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
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

EOS = 248046
PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
TOPKDIR = WORK / "scion-train-qwen4-2026-12/s1/teacher-topk"
SEQS = WORK / "scion-train-qwen4-2026-12/s1/reasoning-cache-seqs-mixed.json"


class TrainableFoldExperts(nn.Module):
    """Fold-mode experts with trainable row/col scales; packed adapters frozen."""

    def __init__(self, d, config, dev):
        super().__init__()
        self.num_experts = int(d["gu_pack"].shape[0])
        self.act_fn = ACT2FN[config.hidden_act]
        self.has_ad = bool(d.get("has_adapters", False))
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
            row = nn.Parameter(d[f"{tag}_row"].to(dev, torch.float32))
            col = nn.Parameter(d[f"{tag}_col"].to(dev, torch.float32))
            setattr(self, f"{tag}_row", row)
            setattr(self, f"{tag}_col", col)
        if self.has_ad:
            for suf in ("gu_ada", "gu_adb", "dn_ada", "dn_adb"):
                setattr(self, f"{suf}_pack", d[f"{suf}_pack"].to(dev))
                setattr(self, f"{suf}_n", int(d[f"{suf}_n"]))
                setattr(self, f"{suf}_shape", tuple(d[f"{suf}_shape"]))
                setattr(self, f"{suf}_row", d[f"{suf}_row"].to(dev, torch.float32))
                setattr(self, f"{suf}_col", d[f"{suf}_col"].to(dev, torch.float32))

    def _w(self, tag, e):
        return unpack_trits(getattr(self, f"{tag}_pack")[e:e + 1],
                            getattr(self, f"{tag}_n"),
                            getattr(self, f"{tag}_shape"))[0]

    def _delta(self, tag, e, vec):
        a_suf = f"{tag}_ada" if tag == "gu" else "dn_ada"
        b_suf = f"{tag}_adb" if tag == "gu" else "dn_adb"
        a = unpack_trits(getattr(self, f"{a_suf}_pack")[e:e + 1], getattr(self, f"{a_suf}_n"),
                         getattr(self, f"{a_suf}_shape"))[0].float()
        a = a * getattr(self, f"{a_suf}_row")[e][:, None] * getattr(self, f"{a_suf}_col")[e][None, :]
        b = unpack_trits(getattr(self, f"{b_suf}_pack")[e:e + 1], getattr(self, f"{b_suf}_n"),
                         getattr(self, f"{b_suf}_shape"))[0].float()
        b = b * getattr(self, f"{b_suf}_row")[e][:, None] * getattr(self, f"{b_suf}_col")[e][None, :]
        return (vec @ b.T) @ a.T

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for ei in hit:
            e = int(ei[0])
            pos, tok_idx = torch.where(mask[e])
            cur = hidden_states[tok_idx].float()
            t = self._w("gu", e).float()
            z = ((cur * self.gu_col[e]) @ t.T) * self.gu_row[e]
            z = z + ((cur @ self.mu_x) / self.mu_x_sq)[:, None] * self.gu_fold_v[e]
            if self.has_ad:
                z = z + self._delta("gu", e, cur)
            gate, up = z.chunk(2, -1)
            h = self.act_fn(gate) * up
            t2 = self._w("dn", e).float()
            y = ((h * self.dn_col[e]) @ t2.T) * self.dn_row[e]
            muh = self.mu_h[e]
            y = y + ((h @ muh) / (muh ** 2).sum().clamp_min(1e-12))[:, None] * self.dn_fold_v[e]
            if self.has_ad:
                y = y + self._delta("dn", e, h)
            y = y * top_k_weights[tok_idx, pos, None].float()
            final.index_add_(0, tok_idx, y.to(final.dtype))
        return final


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=16):
        super().__init__()
        self.base = base
        r = rank
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.lora_A.T) @ self.lora_B.T).to(x.dtype)


def seq_loss(model, ids_list, topk_ids, topk_lp, dev):
    ids = torch.tensor([ids_list], device=dev)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                use_cache=False, ple_input_ids=ids)
    logits = model.lm_head(out.last_hidden_state[0]).float()  # [T,V]
    T = logits.shape[0]
    losses = []
    for s0 in range(0, T - 1, 256):
        lg = logits[s0:s0 + 256]
        lab = ids[0, s0 + 1:s0 + 257]
        ce = F.cross_entropy(lg[:-0] if False else lg[:lab.shape[0]], lab, reduction="sum")
        tk_ids = topk_ids[s0:s0 + 256].to(dev)
        tk_lp = topk_lp[s0:s0 + 256].float().to(dev)
        # positions predicting ids[s0+1:]: teacher logits at same positions s0..
        lp_all = F.log_softmax(lg, dim=-1)
        lq = lp_all.gather(1, tk_ids.long())
        # renormalize teacher over top64
        lse = torch.logsumexp(tk_lp, dim=-1, keepdim=True)
        pt = torch.exp(tk_lp - lse)
        kl = (pt * ((tk_lp - lse) - lq)).sum(-1).sum()
        losses.append((ce, kl, lab.shape[0]))
        del lg, lp_all, lq, pt
    ce_tot = sum(x[0] for x in losses)
    kl_tot = sum(x[1] for x in losses)
    n = sum(x[2] for x in losses)
    return ce_tot / n, kl_tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr-scales", type=float, default=3e-4)
    ap.add_argument("--lr-norms", type=float, default=1e-4)
    ap.add_argument("--lr-lora", type=float, default=1e-3)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/s1/distill-ckpt.pt"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 8
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)

    seqs_all = json.load(open(SEQS))
    train_seqs = [s for s in seqs_all if s["split"] == "train"]
    held_seqs = [s for s in seqs_all if s["split"] == "heldout"]
    if args.max_seqs:
        train_seqs = train_seqs[:args.max_seqs]
    print(f"train seqs {len(train_seqs)} heldout {len(held_seqs)}", flush=True)

    model = build_model(str(PACKED), True, dev, config)
    model.requires_grad_(False)
    # replace experts with trainable-scale versions
    scale_params = []
    for li, layer in enumerate(model.layers):
        d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
        ex = TrainableFoldExperts(d, config, dev)
        del d
        layer.mlp.experts = ex
        scale_params += [ex.gu_row, ex.gu_col, ex.dn_row, ex.dn_col]
    # norms
    norm_params = []
    for name, mod in model.named_modules():
        if mod.__class__.__name__ in ("Qwen4ExpTextRMSNorm", "Qwen4ExpTextRMSNormGated"):
            for pn, prm in mod.named_parameters(recurse=False):
                prm.requires_grad_(True)
                norm_params.append(prm)
    # attention LoRA on full-attn layers
    lora_params = []
    lora_map = {}
    for li, layer in enumerate(model.layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            base = getattr(attn, proj, None)
            if base is None or not isinstance(base, nn.Linear):
                continue
            wrap = LoRALinear(base, rank=16)
            setattr(attn, proj, wrap)
            lora_params += [wrap.lora_A, wrap.lora_B]
            lora_map[f"layers.{li}.self_attn.{proj}"] = (wrap.lora_A.detach().cpu(), wrap.lora_B.detach().cpu())
    print(f"scale params {sum(p.numel() for p in scale_params)/1e6:.1f}M "
          f"norm params {sum(p.numel() for p in norm_params)/1e6:.2f}M "
          f"lora params {sum(p.numel() for p in lora_params)/1e6:.1f}M", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    def load_topk(si):
        d = torch.load(TOPKDIR / f"seq{si:03d}.pt", map_location="cpu")
        return d["topk_ids"], d["topk_lp"]

    def eval_held(tag, limit=6):
        model.eval()
        ces, kls = [], []
        with torch.no_grad():
            for s in held_seqs[:limit]:
                si = seqs_all.index(s)
                tk_ids, tk_lp = load_topk(si)
                ce, kl = seq_loss(model, s["ids"], tk_ids, tk_lp, dev)
                ces.append(float(ce)); kls.append(float(kl))
        model.train()
        print(f"EVAL {tag}: CE {sum(ces)/len(ces):.4f} KL {sum(kls)/len(kls):.4f}", flush=True)
        return sum(ces) / len(ces), sum(kls) / len(kls)

    eval_held("initial")
    opt = torch.optim.AdamW([
        {"params": scale_params, "lr": args.lr_scales},
        {"params": norm_params, "lr": args.lr_norms},
        {"params": lora_params, "lr": args.lr_lora},
    ], weight_decay=0.0)
    rng = random.Random(args.seed)
    step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        order = train_seqs[:]
        rng.shuffle(order)
        tot_ce, tot_kl, n = 0.0, 0.0, 0
        for s in order:
            si = seqs_all.index(s)
            tk_ids, tk_lp = load_topk(si)
            ids_list = s["ids"]
            # split >1024 into windows (teacher topk sliced aligned)
            for w0 in range(0, len(ids_list), 1024):
                seg = ids_list[w0:w0 + 1024]
                if len(seg) < 2:
                    continue
                ce, kl = seq_loss(model, seg, tk_ids[w0:w0 + 1024], tk_lp[w0:w0 + 1024], dev)
                loss = ce + args.kl_weight * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(scale_params + norm_params + lora_params, 1.0)
                opt.step()
                tot_ce += float(ce.detach()); tot_kl += float(kl.detach()); n += 1
                step += 1
                if step % 10 == 0:
                    print(f"ep{ep} step{step} ce {tot_ce/n:.4f} kl {tot_kl/n:.4f} "
                          f"{time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
                if args.eval_every and step % args.eval_every == 0:
                    eval_held(f"step{step}")
                    model.train()
        print(f"epoch {ep} done ce {tot_ce/max(n,1):.4f} kl {tot_kl/max(n,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        eval_held(f"epoch{ep}", limit=12)

    # save checkpoint
    ck = {"scales": {}, "norms": {}, "lora": {}}
    for li, layer in enumerate(model.layers):
        ex = layer.mlp.experts
        ck["scales"][li] = {"gu_row": ex.gu_row.detach().cpu(), "gu_col": ex.gu_col.detach().cpu(),
                            "dn_row": ex.dn_row.detach().cpu(), "dn_col": ex.dn_col.detach().cpu()}
    for name, mod in model.named_modules():
        if mod.__class__.__name__ in ("Qwen4ExpTextRMSNorm", "Qwen4ExpTextRMSNormGated"):
            for pn, prm in mod.named_parameters(recurse=False):
                ck["norms"][f"{name}.{pn}"] = prm.detach().cpu()
    for li, layer in enumerate(model.layers):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            wrap = getattr(attn, proj, None)
            if isinstance(wrap, LoRALinear):
                ck["lora"][f"layers.{li}.self_attn.{proj}"] = {
                    "A": wrap.lora_A.detach().cpu(), "B": wrap.lora_B.detach().cpu(),
                    "alpha_over_r": 1.0}
    torch.save(ck, args.out)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
