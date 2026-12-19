"""Diagnostic: greedy chat on a looping arithmetic prompt, base fold vs
fold-eos (layer39 EOS adapters), top-8, cached decode, 192 tokens."""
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

from diag_freerun import build_model, gen_cached  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PROMPTS = ["What is 80 divided by 16?", "What is 13 * 9?"]
PACKS = {
    "base_fold": WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold",
    "fold_eos": WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos",
}


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    for name, packed in PACKS.items():
        cfg = _q4_text_config(BF16)
        cfg._attn_implementation = "eager"
        cfg._attn_implementation_internal = "eager"
        cfg.mtp_num_hidden_layers = 0
        cfg.num_experts_per_tok = 8
        model = build_model(str(packed), True, dev, cfg)
        model.eval()
        for q in PROMPTS:
            text = tok.apply_chat_template([{"role": "user", "content": q}],
                                           tokenize=False, add_generation_prompt=True)
            pids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
            g = gen_cached(model, tok, pids, 192, dev)
            print(f"[{name}] {q} stopped={g['stopped']} ntok={len(g['tokens'])}", flush=True)
            print(f"   {g['text'][:500]!r}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
