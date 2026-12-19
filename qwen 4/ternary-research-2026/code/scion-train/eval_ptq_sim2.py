"""PTQ sim variants: which layers must stay exact for FINAL/think-close?
Fresh model per mode; PTQ-sim experts installed for listed layers only."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from eval_ptq_sim import SimExperts, evaluate, PACKED  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

MODES = [
    ("ptq0-38_exact39", list(range(39))),
    ("ptq_except_last2", list(range(38))),
    ("ptq_except_last4", list(range(36))),
]


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"][:4]
    for name, layers in MODES:
        t0 = time.time()
        model = build_model(str(PACKED), True, dev, config)
        model.requires_grad_(False)
        for li in layers:
            d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
            model.layers[li].mlp.experts = SimExperts(d, config, dev)
            del d
        torch.cuda.empty_cache()
        model.eval()
        print(f"{name}: {evaluate(model, seqs, tok, dev, open_id)} ({time.time()-t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
