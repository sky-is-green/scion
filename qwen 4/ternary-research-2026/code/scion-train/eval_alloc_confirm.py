"""Out-of-sample confirmation of decision-ranked allocation (S1-047).
Decision scores computed on TRAIN split sequences (not held-out);
arms evaluated on all 24 held-out sequences with per-sequence LM CE,
FINAL / think-concluding / final-internal fractions.
Arms: alloc_q9 (top 998 experts both-proj q9, L39 ptq3),
      random_q9 (equal bytes, L39 ptq3),
      alloc_q9_L39q9, random_q9_L39q9,
      uniform_q9 (upper-bound bytes).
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

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from eval_ptq_sim import SimExperts  # noqa: E402
from eval_decision_ranking import (make_config, exact_expert_y, ptq_expert_y,  # noqa: E402
                                   PACKED_EOS, CKPT)
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences, lm_loss_chunked, EOS  # noqa: E402
from train_ptq39aware import PtqAwareExperts39  # noqa: E402
from train_ptqaware_full import build_ptq_base, PACKED_FOLD  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

THINK_END = 248069
N_SCORE_TRAIN = 16
N_TOP = 998
OUTDIR = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery"


@torch.no_grad()
def eval_per_seq(model, seqs, tok, dev, open_id):
    """Per-sequence LM CE + aggregate decision subgroups."""
    groups = {"think_internal": [], "think_concluding": [], "final_internal": [], "FINAL": []}
    per_seq = []
    for s in seqs:
        ids_list = s["ids"]
        ids = torch.tensor([ids_list], device=dev)
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                  use_cache=False, ple_input_ids=ids)
        logits = model.lm_head(o.last_hidden_state[0]).float()
        lm = float(F.cross_entropy(logits[:-1], ids[0, 1:]))
        per_seq.append({"i": s["i"], "q": s["q"], "lm_ce": lm})
        fin = logits[-2]
        groups["FINAL"].append((float(fin.max()) - float(fin[EOS]), int((fin > fin[EOS]).sum().item()) + 1))
        open_idx = ids_list.index(open_id)
        tend_idx = ids_list.index(THINK_END)
        for b in s["boundaries"]:
            p = b["logit_idx"] + 1
            if p <= open_idx:
                continue
            lg = logits[b["logit_idx"]]
            if b["label"] == THINK_END and p == tend_idx:
                groups["think_concluding"].append(
                    (float(lg.max()) - float(lg[THINK_END]), int(lg.argmax()) == THINK_END))
            elif p < tend_idx:
                groups["think_internal"].append(
                    (float(lg.max()) - float(lg[EOS]), int(lg.argmax()) == EOS))
            else:
                groups["final_internal"].append(
                    (float(lg.max()) - float(lg[EOS]), int(lg.argmax()) == EOS))
        del o, logits, ids
    import statistics
    out = {"lm_per_seq": per_seq,
           "lm_mean": statistics.mean(x["lm_ce"] for x in per_seq),
           "lm_median": statistics.median(x["lm_ce"] for x in per_seq)}
    for g, pairs in groups.items():
        out[g] = {"n": len(pairs),
                  "median_gap": statistics.median([x[0] for x in pairs]) if pairs else None,
                  "frac_top": (sum(x[1] for x in pairs) / len(pairs)) if pairs else None}
        if g == "FINAL":
            out[g]["rank1"] = sum(x[1] == 1 for x in pairs)
    return out


def score_train(seqs_train, config, dev, act_fn):
    ptq_model = build_model(str(PACKED_FOLD), True, dev, config)
    ptq_model.requires_grad_(False)
    build_ptq_base(ptq_model, config, dev, upto=39)
    for li in range(39):
        m = ptq_model.layers[li].mlp.experts
        m.gu_codes = m.gu_codes.cpu(); m.gu_scales = m.gu_scales.cpu()
        m.dn_codes = m.dn_codes.cpu(); m.dn_scales = m.dn_scales.cpu()
    torch.cuda.empty_cache()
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
    ptq_model.embed_tokens.weight.requires_grad_(True)
    exact_mods = {}

    def load_exact(li):
        if li not in exact_mods:
            from validate_layers import TernaryExperts
            d = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
            exact_mods[li] = TernaryExperts(d, config, dev, fold_center=True)
            del d
        return exact_mods[li]

    scores = torch.zeros(39, 256)
    for si, s in enumerate(seqs_train):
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
        with torch.no_grad():
            for li in range(39):
                cap = caps[li]
                grad = cap["out"].grad
                x = cap["x"].float()
                idx = cap["idx"]
                wts = cap["w"].float()
                ex_mod = load_exact(li)
                ptq_mod = ptq_model.layers[li].mlp.experts
                flat_idx = idx.reshape(-1)
                flat_w = wts.reshape(-1)
                tok_pos = torch.arange(idx.shape[0], device=dev).repeat_interleave(idx.shape[1])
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
        print(f"score seq {si} loss {float(loss.detach()):.3f} scores_max={float(scores.max()):.2f}", flush=True)
        del out, logits, lm, eos_ce, bnd_ce, loss, ids, caps
        torch.cuda.empty_cache()
    del ptq_model
    torch.cuda.empty_cache()
    return scores


def main():
    t_start = time.time()
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    all_seqs = load_sequences(tok)
    train_seqs = [s for s in all_seqs if s["split"] == "train"][:N_SCORE_TRAIN]
    held = [s for s in all_seqs if s["split"] == "heldout"]
    print(f"score train seqs {len(train_seqs)}; heldout eval seqs {len(held)}", flush=True)

    scores = score_train(train_seqs, make_config(16), dev, ACT2FN["silu"])
    torch.save(scores, OUTDIR / "decision-scores-train.pt")
    flat = sorted([(float(scores[li, e]), li, e) for li in range(39) for e in range(256)], reverse=True)
    print("TOP decision experts (train-scored):", [(round(v, 2), l, e) for v, l, e in flat[:20]], flush=True)
    alloc_picks = {(li, e) for _, li, e in flat[:N_TOP]}
    rng = random.Random(7)
    all_units = [(li, e) for li in range(39) for e in range(256)]
    rand_picks = set(rng.sample(all_units, N_TOP))
    print(f"alloc picks {len(alloc_picks)} experts both-proj (equal-byte random control {len(rand_picks)})", flush=True)

    # overlap with heldout-8-scored picks (from previous run, if present)
    prev = OUTDIR / "decision-scores.pt"
    if prev.exists():
        s8 = torch.load(prev)
        flat8 = sorted([(float(s8[li, e]), li, e) for li in range(39) for e in range(256)], reverse=True)
        picks8 = {(li, e) for _, li, e in flat8[:N_TOP]}
        print(f"overlap alloc(train-score) vs alloc(heldout8-score): {len(alloc_picks & picks8)}/{N_TOP}", flush=True)

    arms = [
        ("uniform_q9", None, "q9"),
        ("alloc_q9", alloc_picks, "ptq3"),
        ("alloc_q9_L39q9", alloc_picks, "q9"),
        ("random_q9", rand_picks, "ptq3"),
        ("random_q9_L39q9", rand_picks, "q9"),
    ]
    results = {}
    for name, picks, l39kind in arms:
        t0 = time.time()
        config2 = make_config(16)
        model = build_model(PACKED_EOS, True, dev, config2)
        model.requires_grad_(False)
        for li in range(40):
            d = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
            if li == 39:
                model.layers[li].mlp.experts = SimExperts(d, config2, dev, quantizer=l39kind)
            elif picks is None:
                model.layers[li].mlp.experts = SimExperts(d, config2, dev, quantizer="q9")
            else:
                ek = {}
                for e in range(256):
                    if (li, e) in picks:
                        ek[("gu", e)] = "q9"; ek[("dn", e)] = "q9"
                model.layers[li].mlp.experts = SimExperts(d, config2, dev, quantizer="ptq3", expert_kind=ek)
            del d
        torch.cuda.empty_cache()
        model.eval()
        r = eval_per_seq(model, held, tok, dev, open_id)
        results[name] = r
        print(f"{name}: LM mean={r['lm_mean']:.4f} med={r['lm_median']:.4f} "
              f"FINAL={r['FINAL']['rank1']}/{r['FINAL']['n']} (medgap {r['FINAL']['median_gap']:.2f}) "
              f"concl={r['think_concluding']['frac_top']:.3f} "
              f"finalint={r['final_internal']['frac_top']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        (OUTDIR / "alloc-confirm.json").write_text(json.dumps({
            "n_score_train": len(train_seqs), "n_top": N_TOP,
            "top": flat[:200], "results": results}, indent=2))
        del model
        torch.cuda.empty_cache()

    # paired per-sequence deltas
    def paired(a, b):
        la = {x["i"]: x["lm_ce"] for x in results[a]["lm_per_seq"]}
        lb = {x["i"]: x["lm_ce"] for x in results[b]["lm_per_seq"]}
        ks = sorted(set(la) & set(lb))
        d = [la[k] - lb[k] for k in ks]
        wins = sum(1 for x in d if x < 0)
        import statistics
        return {"n": len(ks), "mean_delta": statistics.mean(d), "median_delta": statistics.median(d),
                "a_better": wins, "b_better": sum(1 for x in d if x > 0), "ties": sum(1 for x in d if x == 0)}
    if "alloc_q9" in results and "random_q9" in results:
        print("PAIRED alloc_q9 vs random_q9 (negative = alloc better):", paired("alloc_q9", "random_q9"), flush=True)
    if "alloc_q9_L39q9" in results and "random_q9_L39q9" in results:
        print("PAIRED alloc_q9_L39q9 vs random_q9_L39q9:", paired("alloc_q9_L39q9", "random_q9_L39q9"), flush=True)
    results["paired"] = {
        "alloc_vs_random": paired("alloc_q9", "random_q9") if "alloc_q9" in results and "random_q9" in results else None,
        "allocL39_vs_randomL39": paired("alloc_q9_L39q9", "random_q9_L39q9") if "alloc_q9_L39q9" in results and "random_q9_L39q9" in results else None,
    }
    (OUTDIR / "alloc-confirm.json").write_text(json.dumps({
        "n_score_train": len(train_seqs), "n_top": N_TOP, "top": flat[:200],
        "results": {k: results[k] for k in results if k != "paired"}, "paired": results["paired"]}, indent=2))
    print(f"DONE total {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
