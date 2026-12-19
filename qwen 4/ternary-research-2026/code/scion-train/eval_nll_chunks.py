"""Chunked-wikitext NLL (native sim) to compare against llama-perplexity."""
from __future__ import annotations

import json
import math
import os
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
from eval_ptq_sim import SimExperts  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PACKED_EOS = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
PICKS = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/alloc-picks-mixedprec.json"


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 16
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    picks = json.loads(PICKS.read_text())["picks"]
    by_layer = {}
    for l, e in picks:
        by_layer.setdefault(l, set()).add(e)
    model = build_model(PACKED_EOS, True, dev, config)
    model.requires_grad_(False)
    for li in range(40):
        d = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
        if li == 39:
            model.layers[li].mlp.experts = SimExperts(d, config, dev, quantizer="q9")
        else:
            pk = by_layer.get(li, set())
            ek = {}
            for e in range(256):
                ek[("gu", e)] = "q9" if e in pk else "exact"
                ek[("dn", e)] = "q9" if e in pk else "exact"
            model.layers[li].mlp.experts = SimExperts(d, config, dev, quantizer="exact", expert_kind=ek)
        del d
    model.eval()
    text = Path("/tmp/opencode/wiki-small.txt").read_text(errors="ignore")
    ids_all = tok(text, add_special_tokens=False).input_ids
    print("tokens", len(ids_all), ids_all[:10])
    for chunk in (512, 1024):
        nlls, ntok = [], 0
        for s0 in range(0, min(len(ids_all) - 1, 2 * chunk), chunk):
            seg = ids_all[s0:s0 + chunk]
            if len(seg) < 2:
                continue
            ids = torch.tensor([seg], device=dev)
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, ple_input_ids=ids)
            lg = model.lm_head(out.last_hidden_state).float()
            # predict tokens 1..len-1
            nll = float(F.cross_entropy(lg[:, :-1].reshape(-1, config.vocab_size),
                                        ids[:, 1:].reshape(-1), reduction="sum"))
            nlls.append(nll); ntok += ids.shape[1] - 1
        mean = sum(nlls) / ntok
        print(f"chunk {chunk}: chunks {len(nlls)} tokens {ntok} nll {mean:.5f} ppl {math.exp(mean):.4f}")


if __name__ == "__main__":
    main()
