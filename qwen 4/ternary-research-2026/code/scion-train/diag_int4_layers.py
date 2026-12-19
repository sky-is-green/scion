"""Simulate INT4-g64 (LSQ4) experts on selected layers over distill-b10 base.
Arms: base | int4 early0-5 | int4 mid12-15 | int4 both | bf16 both (upper bound).
Prompts: arith80, math955, math1003 @1024 tokens greedy top8. Metrics:
stopped/ntok/rep8/uniq. BF16 arm loads layers sequentially (memory)."""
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
from diag_loop_cause import BF16Experts, make_config, rep_stats  # noqa: E402
from eval_ptq_sim import SimExperts  # noqa: E402
from qwen4exp_proxy import patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
EARLY = [0, 1, 2, 3, 4, 5]
MID = [12, 13, 14, 15]
MAXTOK = 1024


@torch.no_grad()
def gen_one(model, tok, prompt, dev):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    pids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
    from diag_freerun import gen_cached
    g = gen_cached(model, tok, pids, MAXTOK, dev)
    u, tv, r8 = rep_stats(g["text"])
    return g, u, tv, r8


def run_arm(name, int4_layers, bf16_layers, prompts, tok, dev):
    model = build_model(str(PACKED), True, dev, make_config())
    model.eval()
    # distill scales are exported in GGUF; PyTorch base here is pre-distill.
    # (Simulates precision allocation effect on the fold-eos base.)
    for li in int4_layers:
        d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
        model.layers[li].mlp.experts = SimExperts(d, make_config(), dev, quantizer="lsq4")
        del d
    for li in bf16_layers:
        model.layers[li].mlp.experts = BF16Experts(li, make_config(), dev)
    torch.cuda.empty_cache()
    model.eval()
    for pk, prompt in prompts.items():
        g, u, tv, r8 = gen_one(model, tok, prompt, dev)
        print(f"{name:14s} {pk:9s} stopped={g['stopped']} ntok={len(g['tokens'])} "
              f"uniq={u:.2f} top_x{tv} rep8={r8:.2f} tail={g['text'][-140:]!r}", flush=True)
    del model
    torch.cuda.empty_cache()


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
    run_arm("base", [], [], prompts, tok, dev)
    run_arm("int4_early", EARLY, [], prompts, tok, dev)
    run_arm("int4_mid", MID, [], prompts, tok, dev)
    run_arm("int4_both", EARLY + MID, [], prompts, tok, dev)
    run_arm("bf16_both", [], EARLY + MID, prompts, tok, dev)
    print("DONE")


if __name__ == "__main__":
    main()
