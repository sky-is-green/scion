"""Allocation sim v1 (from proj-sensitivity.json gu error ranking):
- V1: gu q9 on top-20 layers by gu_err_mean, gu ptq3 elsewhere, dn ptq3 all
- V2: gu q9 on top-32 layers, dn ptq3
- V3: gu exact on top-8 layers (F16 proxy), dn ptq3
Layer39 = PtqAware step104 (PTQ) in all. Top16, 6 held-out seqs.
"""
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
from eval_ptq_sim import SimExperts  # noqa: E402
from eval_top12 import evaluate  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences  # noqa: E402
from train_ptq39aware import PtqAwareExperts39  # noqa: E402
from train_ptqaware_full import PACKED_FOLD  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CKPT = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/eos-recovery-ptqfull/layer39-ptqfull-step104.pt"
SENS = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/proj-sensitivity.json"


def summ_str(name, r):
    return (f"{name}: FINALfrac={r['FINAL']['frac_top']:.2f} concl={r['think_concluding']['frac_top']:.2f} "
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
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:6]

    sens = json.load(open(SENS))
    ranked = sorted(sens["per_layer_err"], key=lambda x: -x["gu_err_mean"])
    top20 = {x["layer"] for x in ranked[:20]}
    top32 = {x["layer"] for x in ranked[:32]}
    top8 = {x["layer"] for x in ranked[:8]}
    print(f"top20 gu layers: {sorted(top20)}", flush=True)
    print(f"top8 gu layers: {sorted(top8)}", flush=True)

    variants = [
        ("V1_gu_q9_top20", {li: ("q9" if li in top20 else "ptq3") for li in range(39)}),
        ("V2_gu_q9_top32", {li: ("q9" if li in top32 else "ptq3") for li in range(39)}),
        ("V3_gu_exact_top8", {li: ("exact" if li in top8 else "ptq3") for li in range(39)}),
    ]

    model = build_model(str(PACKED_FOLD), True, dev, config)
    model.requires_grad_(False)
    d39 = torch.load(PACKED_FOLD / "layer39.pack.pt", map_location="cpu")
    experts39 = PtqAwareExperts39(d39, config, dev, rank=16)
    del d39
    experts39.load_state_dict(torch.load(CKPT, map_location="cpu"))
    experts39.requires_grad_(False)
    experts39.alpha = 1.0
    model.layers[39].mlp.experts = experts39
    model.eval()

    results = {}
    for name, layer_q in variants:
        t0 = time.time()
        for li in range(39):
            d = torch.load(PACKED_FOLD / f"layer{li:02d}.pack.pt", map_location="cpu")
            model.layers[li].mlp.experts = SimExperts(d, config, dev,
                                                      quantizer=layer_q[li], quantizer_dn="ptq3")
            del d
        torch.cuda.empty_cache()
        r = evaluate(model, seqs, tok, dev, open_id)
        print(summ_str(name, r) + f" ({time.time()-t0:.0f}s)", flush=True)
        results[name] = r

    out = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/alloc-sim.json"
    out.write_text(json.dumps({"top20": sorted(top20), "top32": sorted(top32),
                               "top8": sorted(top8), "results": results}, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
