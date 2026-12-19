"""Decision-gradient ranking probe + allocation arm v2.
For layers0-38: per-expert score = Σ_tokens |<∂L/∂y_t,  Δy_e,t>| where
Δy_e = exact-fold expert output − PTQ expert output on PTQ-model inputs,
L = 0.25·LM + EOS(final) + boundary CE (training loss). Then eval an
allocated arm (top10% units by score → q9) vs known uniform/random arms.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F

WORK = Path("/home/penis/Desktop/work")
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from eval_ptq_sim import SimExperts  # noqa: E402
from eval_top12 import evaluate  # noqa: E402
from pack_scion import unpack_trits  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences, lm_loss_chunked, EOS  # noqa: E402
from train_ptq39aware import PtqAwareExperts39  # noqa: E402
from train_ptqaware_full import build_ptq_base, PACKED_FOLD  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

THINK_END = 248069
PACKED_EOS = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
CKPT = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/eos-recovery-ptqfull/layer39-ptqfull-step104.pt"
N_SEQS = 8


def make_config(topk=16):
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = topk
    return config


def exact_expert_y(mod, tag_e_list, x, act_fn):
    """Recompute exact fold expert outputs for routed (e, tok) pairs.
    mod: TernaryExperts (fold). Returns dict e -> [ntok, out] weighted."""
    out = {}
    mu_x_sq = mod.mu_x_sq if hasattr(mod, "mu_x_sq") else (mod.mu_x ** 2).sum().clamp_min(1e-12)
    for e, tok_idx, w in tag_e_list:
        cur = x[tok_idx].float()
        t = unpack_trits(mod.gu_pack[e:e + 1], int(mod.gu_n), tuple(mod.gu_shape))[0].float()
        z = ((cur * mod.gu_col[e]) @ t.T) * mod.gu_row[e]
        z = z + ((cur @ mod.mu_x) / mu_x_sq)[:, None] * mod.gu_fold_v[e]
        gate, up = z.chunk(2, -1)
        h = act_fn(gate) * up
        t2 = unpack_trits(mod.dn_pack[e:e + 1], int(mod.dn_n), tuple(mod.dn_shape))[0].float()
        muh = mod.mu_h[e]
        y = ((h * mod.dn_col[e]) @ t2.T) * mod.dn_row[e]
        y = y + ((h @ muh) / (muh ** 2).sum().clamp_min(1e-12))[:, None] * mod.dn_fold_v[e]
        out[e] = y * w.float()[:, None]
    return out


def ptq_expert_y(mod, tag_e_list, x, act_fn):
    """PTQ expert outputs from FrozenPtqExperts codes. mod: FrozenPtqExperts."""
    out = {}
    for e, tok_idx, w in tag_e_list:
        cur = x[tok_idx].float()
        wg = mod._dec(mod.gu_codes[e], mod.gu_scales[e], (1024, 2048), dev=x.device)
        z = cur @ wg.T
        gate, up = z.chunk(2, -1)
        h = act_fn(gate) * up
        wd = mod._dec(mod.dn_codes[e], mod.dn_scales[e], (2048, 512), dev=x.device)
        y = h @ wd.T
        out[e] = y * w.float()[:, None]
    return out


def main():
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:N_SEQS]
    act_fn = ACT2FN["silu"]

    # --- PTQ model with grad hooks ---
    config = make_config(16)
    ptq_model = build_model(str(PACKED_FOLD), True, dev, config)
    ptq_model.requires_grad_(False)
    build_ptq_base(ptq_model, config, dev, upto=39)
    for li in range(39):
        m = ptq_model.layers[li].mlp.experts
        m.gu_codes = m.gu_codes.cpu(); m.gu_scales = m.gu_scales.cpu()
        m.dn_codes = m.dn_codes.cpu(); m.dn_scales = m.dn_scales.cpu()
    torch.cuda.empty_cache()
    print(f"ptq codes moved to CPU peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    d39 = torch.load(PACKED_FOLD / "layer39.pack.pt", map_location="cpu")
    experts39 = PtqAwareExperts39(d39, config, dev, rank=16)
    del d39
    experts39.load_state_dict(torch.load(CKPT, map_location="cpu"))
    experts39.requires_grad_(True)
    experts39.alpha = 1.0
    ptq_model.layers[39].mlp.experts = experts39
    for li in range(39):
        ptq_model.layers[li].mlp.experts.use_ckpt = True
    ptq_model.eval()
    # exact modules per layer (for Δy computation), kept on CPU->GPU per layer offline
    exact_mods = {}
    def load_exact(li):
        if li not in exact_mods:
            from validate_layers import TernaryExperts
            d = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
            exact_mods[li] = TernaryExperts(d, config, dev, fold_center=True)
            del d
        return exact_mods[li]

    # embed leaf requires grad so backward populates expert-output grads
    ptq_model.embed_tokens.weight.requires_grad_(True)

    scores_gu = torch.zeros(39, 256)
    scores_dn = torch.zeros(39, 256)
    # NOTE: scores_gu/dn here both accumulate the same per-expert total
    # (gu+dn combined Δy); split by recomputing with dn-exact vs gu-exact is
    # expensive -- instead accumulate combined score per expert and also
    # track gu-only Δ (dn exact in both) via ptq_expert_y with exact dn?
    # Simpler: combined score per expert (unit = expert, both proj upgraded).
    scores = torch.zeros(39, 256)

    for si, s in enumerate(seqs):
        caps = {}
        handles = []
        def mk_hook(li):
            def hook(mod, inp, out):
                out.retain_grad()
                caps[li] = {"x": inp[0].detach(), "idx": inp[1].detach(),
                            "w": inp[2].detach(), "out": out}
            return hook
        for li in range(39):
            handles.append(ptq_model.layers[li].mlp.experts.register_forward_hook(mk_hook(li)))
        ids = torch.tensor([s["ids"]], device=dev)
        out = ptq_model(input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, ple_input_ids=ids)
        logits = ptq_model.lm_head(out.last_hidden_state[0]).float()
        lm = lm_loss_chunked(logits[:-1], ids[0, 1:])
        eos_ce = F.cross_entropy(logits[-2].unsqueeze(0), torch.tensor([EOS], device=dev))
        if s["boundaries"]:
            bidx = torch.tensor([b["logit_idx"] for b in s["boundaries"]], device=dev)
            blab = torch.tensor([b["label"] for b in s["boundaries"]], device=dev)
            bnd_ce = F.cross_entropy(logits[bidx], blab)
        else:
            bnd_ce = torch.zeros((), device=dev)
        loss = 0.25 * lm + eos_ce + bnd_ce
        loss.backward()
        for h in handles:
            h.remove()
        # offline per-layer/per-expert Δy dot grad
        with torch.no_grad():
            for li in range(39):
                cap = caps[li]
                grad = cap["out"].grad  # [T, 2048] (batch1 flattened? experts get [T,dim])
                x = cap["x"].float()    # [T, 2048]
                idx = cap["idx"]        # [T, topk]
                wts = cap["w"].float()
                ex_mod = load_exact(li)
                ptq_mod = ptq_model.layers[li].mlp.experts
                flat_idx = idx.reshape(-1)
                flat_w = wts.reshape(-1)
                tok_pos = torch.arange(idx.shape[0], device=dev).repeat_interleave(idx.shape[1])
                # group by expert
                order = torch.argsort(flat_idx)
                sorted_e = flat_idx[order]
                counts = torch.bincount(sorted_e, minlength=256)
                start = 0
                for e in range(256):
                    c = int(counts[e])
                    if c == 0:
                        continue
                    sel = order[start:start + c]
                    start += c
                    pairs = [(e, tok_pos[sel], flat_w[sel])]
                    ye = exact_expert_y(ex_mod, pairs, x, act_fn)[e]
                    yp = ptq_expert_y(ptq_mod, pairs, x, act_fn)[e]
                    g = grad[tok_pos[sel]].float()
                    scores[li, e] += float((g * (ye - yp)).sum(-1).abs().sum())
                if li in exact_mods:
                    del exact_mods[li]
                    torch.cuda.empty_cache()
        print(f"seq {si} loss {float(loss.detach()):.3f} scores_max={float(scores.max()):.2f}", flush=True)
        del out, logits, lm, eos_ce, bnd_ce, loss, ids, caps
        torch.cuda.empty_cache()
    del ptq_model
    torch.cuda.empty_cache()

    flat = [(float(scores[li, e]), li, e) for li in range(39) for e in range(256)]
    flat.sort(reverse=True)
    print("TOP decision experts:", [(round(v, 2), l, e) for v, l, e in flat[:20]], flush=True)
    torch.save(scores, WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/decision-scores.pt")
    n_top = 998  # 10% of experts (both proj) -- equal-byte vs random arm
    alloc_picks = {(li, e) for _, li, e in flat[:n_top]}
    rng = random.Random(7)
    all_units = [(li, e) for li in range(39) for e in range(256)]
    rand_picks = set(rng.sample(all_units, n_top))
    print(f"alloc picks: {len(alloc_picks)} experts both-proj (random control {len(rand_picks)})", flush=True)

    arms = [("alloc_eq998", alloc_picks, "ptq3"),
            ("random_eq998", rand_picks, "ptq3"),
            ("alloc_eq998_L39q9", alloc_picks, "q9")]
    results = {}
    for name, picks, l39kind in arms:
        config2 = make_config(16)
        model = build_model(PACKED_EOS, True, dev, config2)
        model.requires_grad_(False)
        for li in range(40):
            d = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
            if li == 39:
                model.layers[li].mlp.experts = SimExperts(d, config2, dev, quantizer=l39kind)
            else:
                ek = {}
                for e in range(256):
                    if (li, e) in picks:
                        ek[("gu", e)] = "q9"; ek[("dn", e)] = "q9"
                model.layers[li].mlp.experts = SimExperts(d, config2, dev, quantizer="ptq3", expert_kind=ek)
            del d
        torch.cuda.empty_cache()
        model.eval()
        r = evaluate(model, seqs, tok, dev, open_id)
        print(f"{name}: FINALfrac={r['FINAL']['frac_top']:.3f} med={r['FINAL']['median_gap']:.2f} "
              f"concl={r['think_concluding']['frac_top']:.3f} finalint={r['final_internal']['frac_top']:.3f} "
              f"lm={r['lm_ce']:.4f}", flush=True)
        results[name] = r
        del model
        torch.cuda.empty_cache()
    out = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/decision-ranking.json"
    out.write_text(json.dumps({"top": flat[:200], "arms": results}, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
