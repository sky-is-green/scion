"""Concrete loop-cause diagnosis on looping prompts (greedy, top-8, 384 tok).

Phase 1: centered vs fold vs fold-eos packs.
Phase 2: single-layer BF16 expert substitution on fold-eos base
         (does restoring layer L break the loop?).
Phase 3: cumulative restoration first-k / last-k for k in {4, 8}.
Reports stopped / ntok / repetition (unique-line ratio, top-line count, rep8).
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model, gen_cached  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from s1_full import load_layer_state  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.activations import ACT2FN  # noqa: E402

S1 = WORK / "scion-train-qwen4-2026-12/s1"
PACKS = {
    "centered": (S1 / "packed-base-32k", False),
    "fold": (S1 / "packed-base-32k-fold", True),
    "fold_eos": (S1 / "packed-base-32k-fold-eos", True),
}
MAXTOK = 384
SINGLE_LAYERS = [0, 1, 2, 3, 4, 5, 9, 13, 17, 21, 25, 29, 33, 37, 39]


class BF16Experts(nn.Module):
    def __init__(self, li, config, dev):
        super().__init__()
        state = load_layer_state(li)
        self.gu = state["mlp.experts.gate_up_proj"].to(dev, torch.bfloat16)
        self.dn = state["mlp.experts.down_proj"].to(dev, torch.bfloat16)
        self.act_fn = ACT2FN[config.hidden_act]
        self.num_experts = self.gu.shape[0]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for ei in hit:
            e = int(ei[0])
            pos, tok_idx = torch.where(mask[e])
            cur = hidden_states[tok_idx].float()
            z = cur @ self.gu[e].float().T
            gate, up = z.chunk(2, -1)
            h = self.act_fn(gate) * up
            y = h @ self.dn[e].float().T
            y = y * top_k_weights[tok_idx, pos, None].float()
            final.index_add_(0, tok_idx, y.to(final.dtype))
        return final


def rep_stats(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return (0.0, 0, 0.0)
    c = Counter(lines)
    uniq = len(c) / len(lines)
    top_v = c.most_common(1)[0][1]
    words = text.split()
    grams = [tuple(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
    gc = Counter(grams)
    rep8 = sum(v - 1 for v in gc.values() if v > 1) / max(len(grams), 1)
    return uniq, top_v, rep8


@torch.no_grad()
def gen_one(model, tok, prompt, dev):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    pids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
    g = gen_cached(model, tok, pids, MAXTOK, dev)
    u, tv, r8 = rep_stats(g["text"])
    return g, u, tv, r8


def make_config():
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 8
    return config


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
    print("PROMPTS:", {k: v[:60] for k, v in prompts.items()}, flush=True)

    # Phase 1: pack variants
    for name, (packed, fold) in PACKS.items():
        model = build_model(str(packed), fold, dev, make_config())
        model.eval()
        for pk, prompt in prompts.items():
            g, u, tv, r8 = gen_one(model, tok, prompt, dev)
            print(f"P1 {name:9s} {pk:9s} stopped={g['stopped']} ntok={len(g['tokens'])} "
                  f"uniq={u:.2f} top_x{tv} rep8={r8:.2f} head={g['text'][:120]!r}", flush=True)
        del model
        torch.cuda.empty_cache()

    # Phase 2: single-layer BF16 substitution on fold_eos
    packed, fold = PACKS["fold_eos"]
    for li in SINGLE_LAYERS:
        model = build_model(str(packed), fold, dev, make_config())
        model.eval()
        model.layers[li].mlp.experts = BF16Experts(li, make_config(), dev)
        for pk in ("arith80", "math955"):
            g, u, tv, r8 = gen_one(model, tok, prompts[pk], dev)
            print(f"P2 bf16L{li:02d} {pk:9s} stopped={g['stopped']} ntok={len(g['tokens'])} "
                  f"uniq={u:.2f} top_x{tv} rep8={r8:.2f}", flush=True)
        del model
        torch.cuda.empty_cache()

    # Phase 3: cumulative first-k / last-k (k=4 only, memory-bound)
    for tag, layer_list in (("first4", [0, 1, 2, 3]), ("last4", [36, 37, 38, 39]),
                            ("mid12-15", [12, 13, 14, 15])):
        model = build_model(str(packed), fold, dev, make_config())
        model.eval()
        for li in layer_list:
            model.layers[li].mlp.experts = BF16Experts(li, make_config(), dev)
        for pk in ("arith80", "math955"):
            g, u, tv, r8 = gen_one(model, tok, prompts[pk], dev)
            print(f"P3 {tag:9s} {pk:9s} stopped={g['stopped']} ntok={len(g['tokens'])} "
                  f"uniq={u:.2f} top_x{tv} rep8={r8:.2f}", flush=True)
        del model
        torch.cuda.empty_cache()
    print("DONE")


if __name__ == "__main__":
    main()
