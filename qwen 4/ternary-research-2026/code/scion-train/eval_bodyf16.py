"""Isolate body F16 rounding + SDPA numerics under ptqall deployment sim
(top12, PTQ codes base, PtqAware39 step104 adapters)."""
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

CKPT = "/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/eos-recovery-ptqfull/layer39-ptqfull-step104.pt"


def build(dev, tok):
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 12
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
    return model


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]

    model = build(dev, tok)
    print("control bf16 eager:", evaluate(model, seqs, tok, dev, open_id), flush=True)
    # body F16 rounding: cast all non-expert39 params bf16->fp16->bf16
    n = 0
    for name, p in model.named_parameters():
        if "layers.39.mlp.experts" in name:
            continue
        if p.dtype == torch.bfloat16:
            p.data = p.data.half().bfloat16()
            n += 1
    print(f"rounded {n} body params to fp16", flush=True)
    print("bodyF16:", evaluate(model, seqs, tok, dev, open_id), flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
