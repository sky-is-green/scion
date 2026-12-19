"""Corrected subgroup analysis: exclude prompt-template boundaries
(system/user turns before <think>). Groups: prompt, think_internal,
think_concluding, final_internal, FINAL."""
from __future__ import annotations

import json
import os
import statistics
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
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import FoldExpertsWithAdapters, load_sequences, EOS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

THINK_END = 248069
CKPTS = [
    ("baseline", ""),
    ("v3-step26", str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery-v3/layer39-float-step26.pt")),
    ("v3-step52", str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery-v3/layer39-float-step52.pt")),
    ("v3-step104", str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery-v3/layer39-float-step104.pt")),
    ("v2-step208", str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/layer39-float-step208.pt")),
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
    print(f"think open id={open_id} end id={THINK_END}", flush=True)
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]
    packed = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
    model = build_model(str(packed), True, dev, config)
    model.requires_grad_(False)
    d39 = torch.load(packed / "layer39.pack.pt", map_location="cpu")
    experts = FoldExpertsWithAdapters(d39, config, dev, rank=16)
    del d39
    zero_sd = {k: torch.zeros_like(v) if k.endswith("_A") else v.detach().clone()
               for k, v in experts.state_dict().items()}
    model.layers[39].mlp.experts = experts
    model.eval()

    out = {}
    for name, ck in CKPTS:
        experts.load_state_dict(zero_sd if not ck else torch.load(ck, map_location="cpu"))
        groups = {"prompt": [], "think_internal": [], "think_concluding": [], "final_internal": [], "FINAL": []}
        for s in seqs:
            ids_list = s["ids"]
            ids = torch.tensor([ids_list], device=dev)
            o = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                      use_cache=False, ple_input_ids=ids)
            logits = model.lm_head(o.last_hidden_state[0]).float()
            open_idx = ids_list.index(open_id) if open_id in ids_list else -1
            think_end_idx = ids_list.index(THINK_END) if THINK_END in ids_list else len(ids_list)
            fin = logits[-2]
            groups["FINAL"].append((float(fin.max()) - float(fin[EOS]), int(fin.argmax()) == EOS))
            for b in s["boundaries"]:
                p = b["logit_idx"] + 1  # label position
                lg = logits[b["logit_idx"]]
                gap = float(lg.max()) - float(lg[EOS])
                top = int(lg.argmax().item()) == EOS
                if p <= open_idx:
                    groups["prompt"].append((gap, top))
                elif b["label"] == THINK_END and p == think_end_idx:
                    groups["think_concluding"].append((gap, top))
                elif p < think_end_idx:
                    groups["think_internal"].append((gap, top))
                else:
                    groups["final_internal"].append((gap, top))
            del o, logits, ids
        print(f"== {name}", flush=True)
        out[name] = {}
        for gname, pairs in groups.items():
            if pairs:
                gaps = [x[0] for x in pairs]
                st = {"n": len(pairs), "median_gap": statistics.median(gaps),
                      "mean_gap": statistics.mean(gaps),
                      "frac_eos_top": sum(x[1] for x in pairs) / len(pairs)}
            else:
                st = {"n": 0}
            out[name][gname] = st
            print(f"  {gname}: {st}", flush=True)
    Path(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/boundaries-corrected.json").write_text(
        json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
