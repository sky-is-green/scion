"""Which q9 upgrade hurts? exact fold-eos vs l39q9-only vs picks-only vs both.
Chat heldout subgroups + wikitext 1024 NLL."""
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
from eval_top12 import evaluate  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PACKED_EOS = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
PICKS = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/alloc-picks-mixedprec.json"
EXPERT_CACHE = {}


def load_pack(li):
    if li not in EXPERT_CACHE:
        EXPERT_CACHE[li] = torch.load(Path(PACKED_EOS) / f"layer{li:02d}.pack.pt", map_location="cpu")
    return EXPERT_CACHE[li]


@torch.no_grad()
def run_arm(name, l39_q9, picks_q9, seqs, wids, tok, dev, open_id):
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 16
    picks = json.loads(PICKS.read_text())["picks"]
    by_layer = {}
    for l, e in picks:
        by_layer.setdefault(l, set()).add(e)
    model = build_model(PACKED_EOS, True, dev, config)
    model.requires_grad_(False)
    for li in range(40):
        d = load_pack(li)
        if li == 39:
            if l39_q9:
                model.layers[li].mlp.experts = SimExperts(d, config, dev, quantizer="q9")
            else:
                from validate_layers import TernaryExperts
                model.layers[li].mlp.experts = TernaryExperts(d, config, dev, fold_center=True)
        else:
            pk = by_layer.get(li, set()) if picks_q9 else set()
            ek = {}
            for e in range(256):
                ek[("gu", e)] = "q9" if e in pk else "exact"
                ek[("dn", e)] = "q9" if e in pk else "exact"
            model.layers[li].mlp.experts = SimExperts(d, config, dev, quantizer="exact", expert_kind=ek)
    model.eval()
    r = evaluate(model, seqs, tok, dev, open_id)
    out = model(input_ids=wids, attention_mask=torch.ones_like(wids), use_cache=False, ple_input_ids=wids)
    lg = model.lm_head(out.last_hidden_state).float()
    nll = float(F.cross_entropy(lg[:, :-1].reshape(-1, config.vocab_size), wids[:, 1:].reshape(-1)))
    print(f"{name}: lm_ce={r['lm_ce']:.4f} FINAL={r['FINAL']['frac_top']:.3f} "
          f"concl={r['think_concluding']['frac_top']:.3f} finalint={r['final_internal']['frac_top']:.3f} "
          f"wikitext_nll={nll:.4f} ppl={math.exp(nll):.4f}", flush=True)
    del model
    torch.cuda.empty_cache()


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]
    text = (WORK / "corpora/wikitext2-test.txt").read_text(errors="ignore")[:1000000]
    wids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :1024].to(dev)
    for name, l39, picks in (("exact_all", False, False), ("l39q9_only", True, False),
                             ("picks_only", False, True), ("both", True, True)):
        run_arm(name, l39, picks, seqs, wids, tok, dev, open_id)


if __name__ == "__main__":
    main()
