"""Loop-cause phase 2 remainder: L37/L39 single + cumulative restoration."""
from __future__ import annotations

import json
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
from diag_loop_cause import BF16Experts, gen_one, make_config, PACKS  # noqa: E402
from qwen4exp_proxy import patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    panel = [json.loads(l) for l in open(WORK / "scion/qwen 4/eval/qwen4-hard-v1/reasoning.jsonl")]
    prompts = {
        "arith80": "What is 80 divided by 16?",
        "math955": panel[80]["prompt"],
        "math1003": panel[76]["prompt"],
    }
    packed, fold = PACKS["fold_eos"]
    arms = [
        ("bf16L37", [37]),
        ("bf16L39", [39]),
        ("first4", [0, 1, 2, 3]),
        ("early5", [0, 2, 3, 4, 5]),
        ("mid12-15", [12, 13, 14, 15]),
        ("last4", [36, 37, 38, 39]),
    ]
    for name, layer_list in arms:
        model = build_model(str(packed), fold, dev, make_config())
        model.eval()
        for li in layer_list:
            model.layers[li].mlp.experts = BF16Experts(li, make_config(), dev)
        torch.cuda.empty_cache()
        for pk, prompt in prompts.items():
            g, u, tv, r8 = gen_one(model, tok, prompt, dev)
            print(f"{name:9s} {pk:9s} stopped={g['stopped']} ntok={len(g['tokens'])} "
                  f"uniq={u:.2f} top_x{tv} rep8={r8:.2f} head={g['text'][:100]!r}", flush=True)
        del model
        torch.cuda.empty_cache()
    print("DONE")


if __name__ == "__main__":
    main()
