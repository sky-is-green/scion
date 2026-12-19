"""Free-run gate for an EOS-recovery adapter checkpoint on held-out prompts."""
from __future__ import annotations

import argparse
import json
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

from diag_freerun import build_model, gen_cached  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import FoldExpertsWithAdapters  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

THINK_END = 248069
EOS_ANY = (248046, 248044)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--n-prompts", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    corpus = json.load(open(WORK / "scion-train-qwen4-2026-12/s1/facet-corpus.json"))
    held = [r for r in corpus if r["split"] == "heldout"][:args.n_prompts]
    packed = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"
    model = build_model(str(packed), True, dev, config)
    model.requires_grad_(False)
    d39 = torch.load(packed / "layer39.pack.pt", map_location="cpu")
    experts = FoldExpertsWithAdapters(d39, config, dev, rank=16)
    del d39
    experts.load_state_dict(torch.load(args.adapter, map_location="cpu"))
    experts.requires_grad_(False)
    model.layers[39].mlp.experts = experts
    model.eval()

    results = []
    for r in held:
        text = tok.apply_chat_template([{"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True)
        pids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
        t0 = time.time()
        g = gen_cached(model, tok, pids, args.max_new_tokens, dev)
        dt = time.time() - t0
        think_at = next((s["step"] for s in g["steps"] if s["tok_id"] == THINK_END), None)
        facet_ctok = r["usage"].get("completion_tokens")
        print(f"i={r['i']} q={r['question']!r} stopped={g['stopped']} ntok={len(g['tokens'])} "
              f"think_end@{think_at} facet_ctok={facet_ctok} {dt:.0f}s", flush=True)
        print(f"  text={g['text'][:400]!r}", flush=True)
        results.append({"i": r["i"], "question": r["question"], "stopped": g["stopped"],
                        "ntok": len(g["tokens"]), "think_end_step": think_at,
                        "facet_completion_tokens": facet_ctok, "text": g["text"],
                        "tokens": g["tokens"]})
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"adapter": args.adapter, "results": results}, indent=2))
    print(f"stopped {sum(r['stopped'] for r in results)}/{len(results)}")


if __name__ == "__main__":
    main()
