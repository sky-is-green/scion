"""Regression check for EOS adapter: wikitext2-test PPL (1024 tok, build_full
method) + 20-item raw arithmetic, baseline fold vs adapter."""
from __future__ import annotations

import json
import math
import os
import re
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
from train_eos_recovery import FoldExpertsWithAdapters  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ADAPTER = str(WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/layer39-float-step208.pt")
ARITH = [(5, "+", 7), (8, "-", 3), (6, "*", 9), (12, "/", 4), (9, "-", 4),
         (4, "+", 8), (2, "*", 7), (15, "-", 6), (3, "+", 9), (8, "+", 5),
         (7, "+", 8), (9, "+", 6), (14, "-", 5), (18, "/", 3), (11, "-", 7),
         (5, "*", 8), (13, "+", 9), (16, "-", 8), (6, "*", 7), (20, "/", 5)]


def expected(a, op, b):
    return {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    packed = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
    model = build_model(str(packed), True, dev, config)
    model.requires_grad_(False)
    d39 = torch.load(packed / "layer39.pack.pt", map_location="cpu")
    experts = FoldExpertsWithAdapters(d39, config, dev, rank=16)
    del d39
    experts.requires_grad_(False)
    model.layers[39].mlp.experts = experts
    model.eval()
    zero_sd = {k: torch.zeros_like(v) if k.endswith("_A") else v.detach().clone()
               for k, v in experts.state_dict().items()}
    adapter_sd = torch.load(ADAPTER, map_location="cpu")

    text = (WORK / "corpora/wikitext2-test.txt").read_text(errors="ignore")[:1000000]
    wiki_ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :1024].to(dev)

    results = {}
    for name, sd in [("baseline_fold", zero_sd), ("v2_step208", adapter_sd)]:
        experts.load_state_dict(sd)
        out = model(input_ids=wiki_ids, attention_mask=torch.ones_like(wiki_ids),
                    use_cache=False, ple_input_ids=wiki_ids)
        logits = model.lm_head(out.last_hidden_state).float()
        nll = float(F.cross_entropy(logits[:, :-1].reshape(-1, config.vocab_size),
                                    wiki_ids[:, 1:].reshape(-1)))
        del out, logits
        correct = 0
        details = []
        for a, op, b in ARITH:
            prompt = f"{a} {op} {b} ="
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            toks = []
            for _ in range(3):
                o = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                          use_cache=False, ple_input_ids=ids)
                nxt = int(model.lm_head(o.last_hidden_state[:, -1]).argmax(-1).item())
                toks.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
                del o
            txt = tok.decode(toks)
            m = re.search(r"-?\d+", txt)
            got = int(m.group()) if m else None
            ok = got == expected(a, op, b)
            correct += ok
            details.append({"prompt": prompt, "text": txt, "got": got,
                            "expected": expected(a, op, b), "ok": ok})
        print(f"{name}: wikitext nll {nll:.5f} ppl {math.exp(nll):.4f} arith {correct}/20", flush=True)
        for d in details:
            if not d["ok"]:
                print(f"  WRONG {d}", flush=True)
        results[name] = {"nll": nll, "ppl": math.exp(nll), "arith_correct": correct, "details": details}
    out_path = WORK / "scion-train-qwen4-2026-12/s1/eos-recovery/regression.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
