"""Allocation validation: does sensitivity ranking predict where q9 upgrades
help? Equal-byte arms (top16, 8 held-out seqs, layers0-38):
 uniform_ptq3 | allocated (top10% units by normalized PTQ rel. error) |
 random (same per-proj counts) | uniform_q9.
Units are (layer, proj, expert); layer39 fixed ptq3 (packed-eos adapters).
Byte accounting: ptq3 28B/128 vals; q9 0.5B/val + fp16 scale/(row,group128).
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

WORK = Path("/home/penis/Desktop/work")
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from eval_ptq_sim import SimExperts  # noqa: E402
from eval_top12 import evaluate  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer, _encode_slice, unpack_ternary_codes  # noqa: E402
from train_eos_recovery import load_sequences  # noqa: E402
from train_ptqaware_full import _merged_chunk, PACKED_FOLD  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PACKED_EOS = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
TERN32 = WORK / "scion-train-qwen4-2026-12/s1/ternary-32k"
PARAMS = {"gu": 1024 * 2048, "dn": 2048 * 512}
ROWS = {"gu": 1024, "dn": 2048}


def bytes_of(kind_map):
    total = 0.0
    for (tag, _li, _e), kind in kind_map.items():
        p = PARAMS[tag]
        if kind == "ptq3":
            total += p * 28 / 128
        elif kind == "q9":
            total += p * 0.5 + ROWS[tag] * (p // ROWS[tag] // 128) * 2
    return total


@torch.no_grad()
def compute_ranking(dev):
    scores = []  # (rel_err, tag, layer, expert)
    for li in range(39):
        d = torch.load(PACKED_FOLD / f"layer{li:02d}.pack.pt", map_location="cpu")
        hx = torch.load(TERN32 / f"layer{li:02d}.pt", map_location="cpu")["hx_diag"].to(dev).float()
        for tag in ("gu", "dn"):
            for s0 in range(0, 256, 32):
                w = _merged_chunk(d, tag, s0, s0 + 32, dev)
                codes, scales = _encode_slice(w, 128, "lloyd")
                t = unpack_ternary_codes(codes).float()
                wq = (t * scales.float().unsqueeze(-1)).reshape(w.shape)
                delta = w - wq
                if tag == "gu":
                    num = (delta ** 2 * hx[None, None, :]).sum(dim=(1, 2))
                    den = (w ** 2 * hx[None, None, :]).sum(dim=(1, 2)).clamp_min(1e-30)
                else:
                    num = (delta ** 2).sum(dim=(1, 2))
                    den = (w ** 2).sum(dim=(1, 2)).clamp_min(1e-30)
                rel = (num / den).cpu().tolist()
                scores += [(rel[i], tag, li, s0 + i) for i in range(32)]
                del w, wq, delta, t, codes, scales
        del d
        if li % 8 == 0:
            print(f"ranking layer {li} done", flush=True)
    return scores


def summ_str(name, r):
    return (f"{name}: FINALfrac={r['FINAL']['frac_top']:.3f} med={r['FINAL']['median_gap']:.2f} "
            f"concl={r['think_concluding']['frac_top']:.3f} "
            f"finalint={r['final_internal']['frac_top']:.3f} lm={r['lm_ce']:.4f}")


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 16
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:8]

    scores = compute_ranking(dev)
    scores.sort(reverse=True)
    n_top = int(0.10 * len(scores))
    alloc_picks = [(tag, li, e) for _, tag, li, e in scores[:n_top]]
    n_gu = sum(1 for t, _, _ in alloc_picks if t == "gu")
    n_dn = len(alloc_picks) - n_gu
    rng = random.Random(123)
    gu_units = [(t, li, e) for _, t, li, e in scores if t == "gu"]
    dn_units = [(t, li, e) for _, t, li, e in scores if t == "dn"]
    rand_picks = rng.sample(gu_units, n_gu) + rng.sample(dn_units, n_dn)
    print(f"units total {len(scores)} alloc top10% n={n_top} (gu {n_gu} dn {n_dn})", flush=True)

    def kind_map(picks):
        m = {}
        for tag, li, e in picks:
            m[(tag, li, e)] = "q9"
        return m

    arms = {
        "uniform_ptq3": {},
        "allocated": kind_map(alloc_picks),
        "random": kind_map(rand_picks),
        "uniform_q9": kind_map([(t, li, e) for _, t, li, e in scores]),
    }
    # bytes: base ptq3 all units (layers0-38) + delta for q9 units (layer39 excluded from units, ptq3 both)
    base_bytes = sum(PARAMS[t] * 28 / 128 for _, t, _, _ in scores)
    for name, m in arms.items():
        extra = 0.0
        for (tag, li, e) in m:
            p = PARAMS[tag]
            extra += (p * 0.5 + ROWS[tag] * (p // ROWS[tag] // 128) * 2) - p * 28 / 128
        print(f"{name}: expert bytes (L0-38) {base_bytes + extra:.3e} (+{extra:.3e})", flush=True)

    model = build_model(PACKED_EOS, True, dev, config)
    model.requires_grad_(False)
    results = {}
    for name, km in arms.items():
        t0 = time.time()
        by_layer = {}
        for (tag, li, e), kind in km.items():
            by_layer.setdefault(li, {})[(tag, e)] = kind
        for li in range(40):
            d = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
            model.layers[li].mlp.experts = SimExperts(d, config, dev, quantizer="ptq3",
                                                      expert_kind=by_layer.get(li, {}))
            del d
        torch.cuda.empty_cache()
        model.eval()
        r = evaluate(model, seqs, tok, dev, open_id)
        print(summ_str(name, r) + f" ({time.time()-t0:.0f}s)", flush=True)
        results[name] = r
    out = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/alloc-validation.json"
    out.write_text(json.dumps({"n_top": n_top, "n_gu": n_gu, "n_dn": n_dn,
                               "alloc_picks_sample": alloc_picks[:20], "results": results}, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
