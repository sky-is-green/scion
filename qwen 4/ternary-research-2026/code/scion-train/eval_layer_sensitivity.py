"""Layer sensitivity ablation: PTQ-all base (top16, step104 adapters);
restore exact experts for ONE layer at a time, measure recovery of
FINAL / think-concluding / LM on held-out seqs. Ranks layers for
mixed-precision allocation (value per extra byte)."""
from __future__ import annotations

import json
import os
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
from eval_top12 import evaluate  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences  # noqa: E402
from train_ptq39aware import PtqAwareExperts39  # noqa: E402
from train_ptqaware_full import build_ptq_base, PACKED_FOLD  # noqa: E402
from validate_layers import TernaryExperts  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CKPT = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/eos-recovery-ptqfull/layer39-ptqfull-step104.pt"
N_SEQS = 6


def summ_str(name, r):
    return (f"{name}: FINALfrac={r['FINAL']['frac_top']:.2f} med={r['FINAL']['median_gap']:.2f} "
            f"concl={r['think_concluding']['frac_top']:.2f} "
            f"finalint={r['final_internal']['frac_top']:.2f} lm={r['lm_ce']:.3f}")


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
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:N_SEQS]

    model = build_model(str(PACKED_FOLD), True, dev, config)
    model.requires_grad_(False)
    build_ptq_base(model, config, dev, upto=39)
    d39 = torch.load(PACKED_FOLD / "layer39.pack.pt", map_location="cpu")
    experts39 = PtqAwareExperts39(d39, config, dev, rank=16)
    del d39
    experts39.load_state_dict(torch.load(CKPT, map_location="cpu"))
    experts39.requires_grad_(False)
    experts39.alpha = 1.0
    model.layers[39].mlp.experts = experts39
    model.eval()

    orig = {li: model.layers[li].mlp.experts for li in range(39)}
    results = {}
    base = evaluate(model, seqs, tok, dev, open_id)
    print(summ_str("BASE ptqall", base), flush=True)
    results["base"] = base

    for li in range(39):
        d = torch.load(PACKED_FOLD / f"layer{li:02d}.pack.pt", map_location="cpu")
        model.layers[li].mlp.experts = TernaryExperts(d, config, dev, fold_center=True)
        del d
        torch.cuda.empty_cache()
        r = evaluate(model, seqs, tok, dev, open_id)
        print(summ_str(f"exact L{li}", r), flush=True)
        results[f"layer{li}"] = r
        model.layers[li].mlp.experts = orig[li]
        torch.cuda.empty_cache()

    experts39.alpha = 0.0
    r = evaluate(model, seqs, tok, dev, open_id)
    print(summ_str("exact L39(alpha0)", r), flush=True)
    results["layer39"] = r
    experts39.alpha = 1.0

    out = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/layer-sensitivity.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}", flush=True)
    # ranking by LM improvement and FINAL+concl improvement
    imp = []
    for li in range(40):
        r = results[f"layer{li}"]
        imp.append((li, base["lm_ce"] - r["lm_ce"],
                    (r["FINAL"]["frac_top"] + r["think_concluding"]["frac_top"])
                    - (base["FINAL"]["frac_top"] + base["think_concluding"]["frac_top"])))
    print("by LM gain:", sorted(imp, key=lambda x: -x[1])[:12], flush=True)
    print("by decision gain:", sorted(imp, key=lambda x: -x[2])[:12], flush=True)


if __name__ == "__main__":
    main()
