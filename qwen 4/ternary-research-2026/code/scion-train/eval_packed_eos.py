"""Gate a packed fold (+adapter) dir through standard TernaryExperts:
held-out teacher-forced EOS subgroups + LM CE + free-run stop test."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model, gen_cached  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from train_eos_recovery import load_sequences, EOS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

THINK_END = 248069


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True)
    ap.add_argument("--n-freerun", type=int, default=8)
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
    open_id = tok.convert_tokens_to_ids("<think>")
    seqs = [s for s in load_sequences(tok) if s["split"] == "heldout"]
    model = build_model(args.packed, True, dev, config)
    model.eval()

    groups = {"prompt": [], "think_internal": [], "think_concluding": [], "final_internal": [], "FINAL": []}
    lm_ces = []
    for s in seqs:
        ids_list = s["ids"]
        ids = torch.tensor([ids_list], device=dev)
        o = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                  use_cache=False, ple_input_ids=ids)
        logits = model.lm_head(o.last_hidden_state[0]).float()
        lm_ces.append(float(F.cross_entropy(logits[:-1], ids[0, 1:])))
        open_idx = ids_list.index(open_id)
        think_end_idx = ids_list.index(THINK_END)
        fin = logits[-2]
        groups["FINAL"].append((float(fin.max()) - float(fin[EOS]), int(fin.argmax()) == EOS,
                                int((fin > fin[EOS]).sum().item()) + 1))
        for b in s["boundaries"]:
            p = b["logit_idx"] + 1
            lg = logits[b["logit_idx"]]
            item = (float(lg.max()) - float(lg[EOS]), int(lg.argmax().item()) == EOS, None)
            if p <= open_idx:
                groups["prompt"].append(item)
            elif b["label"] == THINK_END and p == think_end_idx:
                groups["think_concluding"].append(item)
            elif p < think_end_idx:
                groups["think_internal"].append(item)
            else:
                groups["final_internal"].append(item)
        del o, logits, ids
    summ = {"lm_ce_mean": statistics.mean(lm_ces)}
    for gname, pairs in groups.items():
        if pairs:
            gaps = [x[0] for x in pairs]
            st = {"n": len(pairs), "median_gap": statistics.median(gaps),
                  "frac_eos_top": sum(x[1] for x in pairs) / len(pairs)}
            if gname == "FINAL":
                st["rank1_count"] = sum(x[2] == 1 for x in pairs)
            summ[gname] = st
        print(f"{gname}: {summ.get(gname)}", flush=True)
    print(f"lm_ce_mean {summ['lm_ce_mean']:.4f}", flush=True)

    corpus = json.load(open(WORK / "scion-train-qwen4-2026-12/s1/facet-corpus.json"))
    held_prompts = [r for r in corpus if r["split"] == "heldout"][:args.n_freerun]
    freerun = []
    for r in held_prompts:
        text = tok.apply_chat_template([{"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True)
        pids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
        t0 = time.time()
        g = gen_cached(model, tok, pids, args.max_new_tokens, dev)
        think_at = next((x["step"] for x in g["steps"] if x["tok_id"] == THINK_END), None)
        print(f"freerun i={r['i']} stopped={g['stopped']} ntok={len(g['tokens'])} "
              f"think@{think_at} facet={r['usage'].get('completion_tokens')} {time.time()-t0:.0f}s "
              f"text={g['text'][:200]!r}", flush=True)
        freerun.append({"i": r["i"], "question": r["question"], "stopped": g["stopped"],
                        "ntok": len(g["tokens"]), "think_end_step": think_at, "text": g["text"]})
    summ["freerun_stopped"] = f"{sum(x['stopped'] for x in freerun)}/{len(freerun)}"
    print(f"freerun stopped {summ['freerun_stopped']}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"packed": args.packed, "summary": summ,
                                              "freerun": freerun}, indent=2))


if __name__ == "__main__":
    main()
