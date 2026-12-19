"""Isolate Q4 PLE effect: packed-eos exact model, top12, BF16 PLE vs
Q4_0-simulated PLE rows (block32 quantize/dequantize on gathered rows)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from eval_top12 import evaluate  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"


class Q4SimPLE(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.weight = inner.weight

    def forward(self, ids):
        out = self.inner(ids).float()
        shape = out.shape
        gv = out.reshape(*shape[:-1], shape[-1] // 32, 32)
        scale = (gv.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-12).half().float()
        q = torch.clamp(torch.round(gv / scale.clamp_min(1e-12)), -8, 7)
        return (q * scale).reshape(shape).to(torch.bfloat16)


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 12
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]
    model = build_model(str(PACKED), True, dev, config)
    model.eval()
    print("BF16 PLE top12:", evaluate(model, seqs, tok, dev, open_id), flush=True)
    ple = model.layers[1].ple.ple_embedding.ngram_embedding
    model.layers[1].ple.ple_embedding.ngram_embedding = Q4SimPLE(ple)
    print("Q4 PLE top12:", evaluate(model, seqs, tok, dev, open_id), flush=True)


if __name__ == "__main__":
    main()
