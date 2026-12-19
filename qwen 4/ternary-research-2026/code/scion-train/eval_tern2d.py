"""Simulate native ternary2d merged format: quantize merged (base+fold+adapter)
weights per expert with 2D row/col ternary ALS (ternarize), all layers.
Compare decisions vs exact packed-eos / PTQ-all. 6 held-out seqs, top16."""
from __future__ import annotations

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
from transformers import AutoTokenizer  # noqa: E402

PACKED_EOS = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"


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
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:6]
    model = build_model(PACKED_EOS, True, dev, config)
    model.requires_grad_(False)
    print(summ_str("exact_packed_eos", evaluate(model, seqs, tok, dev, open_id)), flush=True)
    t0 = time.time()
    for li in range(40):
        d = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
        model.layers[li].mlp.experts = SimExperts(d, config, dev, quantizer="tern2d")
        del d
    torch.cuda.empty_cache()
    print(summ_str("tern2d_merged_all", evaluate(model, seqs, tok, dev, open_id)) + f" ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
