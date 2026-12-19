"""Topk sweep (8/12/16/24/32): exact packed-eos and PTQ-all deployment sim
(step104 adapters), teacher-forced held-out corrected subgroups."""
from __future__ import annotations

import os
import sys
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
from transformers import AutoTokenizer  # noqa: E402

PACKED_EOS = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
CKPT = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/eos-recovery-ptqfull/layer39-ptqfull-step104.pt"
TOPKS = [12, 16, 24, 32]


def make_config(topk):
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = topk
    return config


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]

    for topk in TOPKS:
        config = make_config(topk)
        model = build_model(PACKED_EOS, True, dev, config)
        model.eval()
        r = evaluate(model, seqs, tok, dev, open_id)
        print(f"EXACT topk={topk}: FINAL frac={r['FINAL']['frac_top']:.3f} medgap={r['FINAL']['median_gap']:.2f} "
              f"concl frac={r['think_concluding']['frac_top']:.3f} "
              f"finalint frac={r['final_internal']['frac_top']:.3f} lm={r['lm_ce']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()

    for topk in TOPKS:
        config = make_config(topk)
        model = build_model(str(PACKED_FOLD), True, dev, config)
        model.requires_grad_(False)
        build_ptq_base(model, config, dev, upto=39)
        d39 = torch.load(PACKED_FOLD / "layer39.pack.pt", map_location="cpu")
        experts = PtqAwareExperts39(d39, config, dev, rank=16)
        del d39
        experts.load_state_dict(torch.load(CKPT, map_location="cpu"))
        experts.requires_grad_(False)
        experts.alpha = 1.0
        model.layers[39].mlp.experts = experts
        model.eval()
        r = evaluate(model, seqs, tok, dev, open_id)
        print(f"PTQALL topk={topk}: FINAL frac={r['FINAL']['frac_top']:.3f} medgap={r['FINAL']['median_gap']:.2f} "
              f"concl frac={r['think_concluding']['frac_top']:.3f} "
              f"finalint frac={r['final_internal']['frac_top']:.3f} lm={r['lm_ce']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
