"""Isolate routing topk effect: packed-eos exact model at top8 vs top12,
teacher-forced held-out corrected subgroups."""
from __future__ import annotations

import os
import statistics
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences, EOS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

THINK_END = 248069
PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"


@torch.no_grad()
def evaluate(model, seqs, tok, dev, open_id):
    groups = {"think_internal": [], "think_concluding": [], "final_internal": [], "FINAL": []}
    lms = []
    for s in seqs:
        ids_list = s["ids"]
        ids = torch.tensor([ids_list], device=dev)
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                  use_cache=False, ple_input_ids=ids)
        logits = model.lm_head(o.last_hidden_state[0]).float()
        lms.append(float(F.cross_entropy(logits[:-1], ids[0, 1:])))
        fin = logits[-2]
        groups["FINAL"].append((float(fin.max()) - float(fin[EOS]), int(fin.argmax()) == EOS))
        open_idx = ids_list.index(open_id)
        tend_idx = ids_list.index(THINK_END)
        for b in s["boundaries"]:
            p = b["logit_idx"] + 1
            if p <= open_idx:
                continue
            lg = logits[b["logit_idx"]]
            if b["label"] == THINK_END and p == tend_idx:
                groups["think_concluding"].append(
                    (float(lg.max()) - float(lg[THINK_END]), int(lg.argmax()) == THINK_END))
            elif p < tend_idx:
                groups["think_internal"].append(
                    (float(lg.max()) - float(lg[EOS]), int(lg.argmax()) == EOS))
            else:
                groups["final_internal"].append(
                    (float(lg.max()) - float(lg[EOS]), int(lg.argmax()) == EOS))
        del o, logits, ids
    out = {"lm_ce": statistics.mean(lms)}
    for g, pairs in groups.items():
        out[g] = {"n": len(pairs), "median_gap": statistics.median([x[0] for x in pairs]),
                  "frac_top": sum(x[1] for x in pairs) / len(pairs)}
    return out


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]
    for topk in (8, 12):
        config = _q4_text_config(BF16)
        config._attn_implementation = "eager"
        config._attn_implementation_internal = "eager"
        config.mtp_num_hidden_layers = 0
        config.num_experts_per_tok = topk
        model = build_model(str(PACKED), True, dev, config)
        model.eval()
        print(f"topk={topk}: {evaluate(model, seqs, tok, dev, open_id)}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
