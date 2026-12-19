"""Print per-boundary details for held-out seqs under baseline vs v3-step104:
which intermediate boundaries flip to EOS-top, with context."""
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
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import FoldExpertsWithAdapters, load_sequences, EOS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

CK = str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery-v3/layer39-float-step104.pt")


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]
    packed = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
    model = build_model(str(packed), True, dev, config)
    model.requires_grad_(False)
    d39 = torch.load(packed / "layer39.pack.pt", map_location="cpu")
    experts = FoldExpertsWithAdapters(d39, config, dev, rank=16)
    del d39
    model.layers[39].mlp.experts = experts
    model.eval()

    for name, ck in [("baseline", ""), ("v3-104", CK)]:
        if not ck:
            experts.gu_A.data.zero_(); experts.dn_A.data.zero_()
        else:
            experts.load_state_dict(torch.load(ck, map_location="cpu"))
        print(f"===== {name} =====", flush=True)
        flips = 0
        for s in seqs:
            ids_list = s["ids"]
            ids = torch.tensor([ids_list], device=dev)
            o = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                      use_cache=False, ple_input_ids=ids)
            logits = model.lm_head(o.last_hidden_state[0]).float()
            for b in s["boundaries"]:
                if b["segment"] != "think" or b["label"] == 248069:
                    continue
                lg = logits[b["logit_idx"]]
                if int(lg.argmax().item()) == EOS:
                    flips += 1
                    p = b["logit_idx"]  # '.' token index
                    ctx = tok.decode(ids_list[max(0, p - 12):p + 1])
                    nxt = tok.decode(ids_list[p + 1:p + 8])
                    print(f" seq{s['i']} pos{p} label={tok.decode([b['label']])!r} "
                          f"eos_gap={float(lg.max())-float(lg[EOS]):.2f} ctx={ctx!r} next={nxt!r}", flush=True)
            del o, logits, ids
        print(f" {name}: think-internal EOS-top flips = {flips}")


if __name__ == "__main__":
    main()
