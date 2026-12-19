"""Free-running EOS probe: centered vs fold ternary student, chat mode.

Greedy generation with EOS break and per-step EOS gap/rank/top-5 logging.
First validates cached vs uncached decoding on one prompt (token-for-token);
uses cache only if they match exactly. Also records, per step, the pre-boost
EOS gap so small logit-boost counterfactuals (first step where gap <= B)
can be read off the unboosted trajectory without rerunning.
One spare card (HIP_VISIBLE_DEVICES=1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn as nn
from safetensors import safe_open
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextModel, Qwen4ExpTextRotaryEmbedding, _build_layer_multipliers)

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
REPO = WORK / "scion/qwen 3.8/moe"
CALIB = Path(__file__).parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CALIB))

from qwen4exp_proxy import (_q4_text_config, patch_indexer,
                            sparse_ple_construction)  # noqa: E402
from s1_full import GatheredBF16PLE  # noqa: E402
from validate_layers import TernaryExperts  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

EOS_MAIN = 248046
EOS_ANY = (248046, 248044)
PROMPTS = [
    "What is the capital of France?",
    "What is 2 + 2?",
    "What colour is the sky on a clear day?",
    "Name the largest planet in the solar system.",
    "What is the capital of Japan?",
    "What is the largest ocean on Earth?",
    "Name a mammal that lives in the ocean.",
    "What is the main ingredient in bread?",
]


@torch.no_grad()
def build_model(packed, fold_center, dev, config):
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"), sparse_ple_construction():
            model = Qwen4ExpTextModel(config)
            model.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    finally:
        torch.set_default_dtype(_prev)
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    state, handles = {}, {}
    for key, shard in idx.items():
        if key.startswith("model.language_model."):
            short = key[len("model.language_model."):]
            if ".mlp.experts." in short:
                continue
            if "ple.ple_embedding.ngram_embedding.shard_" in short:
                continue
            if short.startswith("layers."):
                li = int(short.split(".")[1])
                if li >= config.num_hidden_layers:
                    continue
        elif key == "lm_head.weight":
            short = "lm_head.weight"
        else:
            continue
        if shard not in handles:
            handles[shard] = safe_open(str(BF16 / shard), framework="pt", device="cpu")
        state[short] = handles[shard].get_tensor(key)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    del state
    n_ple = 0
    for layer in model.layers:
        ple = getattr(layer, "ple", None)
        if ple is not None:
            emb = ple.ple_embedding
            emb._buffers["layer_multipliers"] = _build_layer_multipliers(
                emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed)
            emb._buffers["ngram_heads_vocab_sizes"] = torch.tensor(
                emb.head_vocab_sizes, dtype=torch.long)
            emb._buffers["ngram_heads_offsets"] = torch.tensor(
                emb.head_offsets, dtype=torch.long)
            emb.ngram_embedding = GatheredBF16PLE(BF16)
            n_ple += 1
    for li, layer in enumerate(model.layers):
        d = torch.load(Path(packed) / f"layer{li:02d}.pack.pt", map_location="cpu")
        layer.mlp.experts = TernaryExperts(d, config, dev, fold_center=fold_center)
        del d
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model.rotary_emb = Qwen4ExpTextRotaryEmbedding(config)
    finally:
        torch.set_default_dtype(_prev)
    bad = [n for n, p in model.named_parameters() if p.is_meta]
    if bad:
        raise RuntimeError(f"meta params remain: {bad[:5]}")
    model.to(dev).eval()
    torch.cuda.empty_cache()
    print(f"built packed={packed} fold={fold_center} missing={len(missing)} "
          f"unexpected={len(unexpected)} ple_layers={n_ple} "
          f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
    return model


def step_info(logits, tok):
    top_vals, top_ids = logits.topk(5)
    eos_val = float(logits[EOS_MAIN])
    best_eos = max(float(logits[e]) for e in EOS_ANY)
    return {
        "eos_logit": eos_val,
        "eos_gap": float(top_vals[0]) - eos_val,
        "eos_gap_best_any": float(top_vals[0]) - best_eos,
        "eos_rank": int((logits > logits[EOS_MAIN]).sum().item()) + 1,
        "top_ids": [int(x) for x in top_ids],
        "top_tokens": [tok.decode([int(x)]) for x in top_ids],
        "top_logits": [float(x) for x in top_vals],
    }


@torch.no_grad()
def gen_uncached(model, tok, prompt_ids, max_new, dev):
    ids = prompt_ids.clone()
    steps, out_tokens = [], []
    stopped = False
    for s in range(max_new):
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    use_cache=False, ple_input_ids=ids)
        logits = model.lm_head(out.last_hidden_state[:, -1]).float()[0]
        info = step_info(logits, tok)
        nxt = int(logits.argmax().item())
        info.update({"step": s, "tok_id": nxt, "tok_text": tok.decode([nxt])})
        steps.append(info)
        out_tokens.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
        if nxt in EOS_ANY:
            stopped = True
            break
    return {"tokens": out_tokens, "text": tok.decode(out_tokens), "stopped": stopped, "steps": steps}


@torch.no_grad()
def gen_cached(model, tok, prompt_ids, max_new, dev):
    ids = prompt_ids.clone()
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                use_cache=True, ple_input_ids=ids)
    past = getattr(out, "past_key_values", None)
    if past is None:
        raise RuntimeError("no past_key_values returned")
    steps, out_tokens = [], []
    stopped = False
    cur_ids = ids
    cur_out = out
    for s in range(max_new):
        logits = model.lm_head(cur_out.last_hidden_state[:, -1]).float()[0]
        info = step_info(logits, tok)
        nxt = int(logits.argmax().item())
        info.update({"step": s, "tok_id": nxt, "tok_text": tok.decode([nxt])})
        steps.append(info)
        out_tokens.append(nxt)
        if nxt in EOS_ANY:
            stopped = True
            break
        if s == max_new - 1:
            break
        nxt_t = torch.tensor([[nxt]], device=dev)
        cur_out = model(input_ids=nxt_t, past_key_values=past,
                        use_cache=True, ple_input_ids=nxt_t)
        past = getattr(cur_out, "past_key_values", past)
    return {"tokens": out_tokens, "text": tok.decode(out_tokens), "stopped": stopped, "steps": steps}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--variants", default="centered,fold")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--validate-tokens", type=int, default=10)
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/s1/eos-freerun.json"))
    args = ap.parse_args()
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)

    def prompt_ids(q):
        text = tok.apply_chat_template([{"role": "user", "content": q}],
                                       tokenize=False, add_generation_prompt=True)
        return torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)

    variant_defs = {
        "centered": (str(WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k"), False),
        "fold": (str(WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"), True),
    }
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    results = {"prompts": PROMPTS[:args.n_prompts], "max_new_tokens": args.max_new_tokens,
               "cache_validated": None, "variants": {}}

    use_cached = False
    cache_decided = False
    for vi, vname in enumerate(variants):
        packed, fold = variant_defs[vname]
        t0 = time.time()
        model = build_model(packed, fold, dev, config)
        print(f"build {vname} {time.time()-t0:.0f}s", flush=True)

        if not cache_decided:
            pids = prompt_ids(PROMPTS[0])
            t0 = time.time()
            ru = gen_uncached(model, tok, pids, args.validate_tokens, dev)
            t_unc = time.time() - t0
            t0 = time.time()
            try:
                rc = gen_cached(model, tok, pids, args.validate_tokens, dev)
                match = (ru["tokens"] == rc["tokens"])
                t_cache = time.time() - t0
            except Exception as e:
                rc, match, t_cache = None, False, -1
                print(f"cached validation raised: {e!r}", flush=True)
            print(f"VALIDATION uncached {t_unc:.1f}s tokens={ru['tokens']} text={ru['text']!r}", flush=True)
            if rc is not None:
                print(f"VALIDATION cached   {t_cache:.1f}s tokens={rc['tokens']} text={rc['text']!r}", flush=True)
            print(f"VALIDATION match={match}", flush=True)
            results["cache_validated"] = bool(match)
            results["validation"] = {"uncached_tokens": ru["tokens"], "uncached_text": ru["text"],
                                     "cached_tokens": rc["tokens"] if rc else None,
                                     "cached_text": rc["text"] if rc else None,
                                     "match": bool(match), "t_uncached": t_unc, "t_cached": t_cache}
            use_cached = bool(match)
            cache_decided = True
            if args.validate_only:
                Path(args.out).write_text(json.dumps(results, indent=2))
                return
        gen_fn = gen_cached if use_cached else gen_uncached
        gens = []
        for qi, q in enumerate(PROMPTS[:args.n_prompts]):
            if vi == 0 and qi == 0 and results.get("cache_validated") is not None:
                # prompt 0 already generated for validation length only; regenerate full
                pass
            t0 = time.time()
            r = gen_fn(model, tok, prompt_ids(q), args.max_new_tokens, dev)
            dt = time.time() - t0
            r.update({"question": q, "seconds": dt, "mode": "cached" if use_cached else "uncached"})
            gens.append(r)
            print(f"[{vname}] {qi} '{q}' stopped={r['stopped']} ntok={len(r['tokens'])} "
                  f"{dt:.1f}s text={r['text']!r}", flush=True)
            results["variants"][vname] = {"packed": packed, "fold_center": fold, "generations": gens}
            Path(args.out).write_text(json.dumps(results, indent=2))
        del model
        torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
