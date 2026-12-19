"""Build and smoke-run the full 40-layer ternary Qwen4 body.

BF16 attention/mixer/router/shared/head/embedding, packed centered ternary
experts + rank-16 adapters, PLE rows gathered from the uncompressed BF16 table.
One spare card. This is a fidelity/engineering smoke, not a quality result.

Usage:
  HIP_VISIBLE_DEVICES=1 python build_full_ternary.py \
    --packed .../s1/packed --prompt "..." --max-new-tokens 8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn as nn
import torch.nn.functional as F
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


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", default=str(WORK / "scion-train-qwen4-2026-12/s1/packed"))
    ap.add_argument("--prompt", action="append",
                    help="repeatable; defaults to a small smoke set")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--max-prompt-tokens", type=int, default=512)
    ap.add_argument("--eos-boost", type=float, default=0.0,
                    help="add this logit to EOS/end-of-turn tokens")
    ap.add_argument("--eos-min-tokens", type=int, default=0,
                    help="apply the EOS boost only after this many new tokens")
    ap.add_argument("--nll-file", default="",
                    help="held-out text file; run one forward and report NLL/PPL")
    ap.add_argument("--nll-tokens", type=int, default=1024)
    ap.add_argument("--no-center", action="store_true",
                    help="drop per-expert centering biases (GGUF export approx)")
    ap.add_argument("--fold-center", action="store_true",
                    help="fold centering into a rank-1 weight correction (exportable)")
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/s1/full-smoke.txt"))
    args = ap.parse_args()
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tokenizer = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)

    t0 = time.time()
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"), sparse_ple_construction():
            model = Qwen4ExpTextModel(config)
            model.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    finally:
        torch.set_default_dtype(_prev)
    print(f"meta model {time.time()-t0:.1f}s", flush=True)

    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    state, handles = {}, {}
    skipped = 0
    for key, shard in idx.items():
        if key.startswith("model.language_model."):
            short = key[len("model.language_model."):]
            if ".mlp.experts." in short:
                skipped += 1
                continue
            if "ple.ple_embedding.ngram_embedding.shard_" in short:
                skipped += 1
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
    print(f"loaded {len(state)} body tensors, skipped {skipped} expert/PLE tensors", flush=True)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    del state
    print(f"body load missing {len(missing)} unexpected {len(unexpected)}", flush=True)

    # PLE rows come from the BF16 table on SSD, gathered on demand. The parent
    # PLE module has non-persistent hash buffers that were built on meta and are
    # not in the checkpoint; materialize them from the stored config fields.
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

    # Replace the meta expert parameters before .to(device): meta parameters
    # cannot be copied, and TernaryExperts holds no parameters.
    for li, layer in enumerate(model.layers):
        packed = torch.load(Path(args.packed) / f"layer{li:02d}.pack.pt",
                            map_location="cpu")
        layer.mlp.experts = TernaryExperts(packed, config, dev,
                                           no_center=args.no_center,
                                           fold_center=args.fold_center)
        del packed
        if li % 5 == 4:
            print(f"  experts {li+1}/40 peak "
                  f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    # The model's rotary module was built on meta; it has a non-persistent
    # inv_freq buffer that is not in the checkpoint. Rebuild it on CPU.
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model.rotary_emb = Qwen4ExpTextRotaryEmbedding(config)
    finally:
        torch.set_default_dtype(_prev)
    bad_p = [name for name, p in model.named_parameters() if p.is_meta]
    bad_b = [name for name, b in model.named_buffers() if b.is_meta]
    if bad_p or bad_b:
        raise RuntimeError(f"meta tensors remain: params={bad_p[:5]} buffers={bad_b[:5]}")
    model.to(dev).eval()
    torch.cuda.empty_cache()
    print(f"body on {dev}, PLE layers {n_ple}, "
          f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    if args.nll_file:
        text = Path(args.nll_file).read_text(errors="ignore")[:1000000]
        ids = tokenizer(text, return_tensors="pt",
                        add_special_tokens=False).input_ids[:, :args.nll_tokens].to(dev)
        t0 = time.time()
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                        use_cache=False, ple_input_ids=ids)
            logits = model.lm_head(out.last_hidden_state).float()
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, config.vocab_size),
                                   ids[:, 1:].reshape(-1))
        nll = float(loss)
        print(f"nll {nll:.5f} ppl {math.exp(nll):.4f} tokens {ids.shape[1]} "
              f"({time.time()-t0:.1f}s) peak "
              f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        Path(args.out).write_text(json.dumps({
            "nll": nll, "ppl": math.exp(nll), "tokens": int(ids.shape[1]),
            "file": args.nll_file, "packed": args.packed,
        }, indent=2))
        return

    prompts = args.prompt or [
        "The capital of France is",
        "2 + 2 =",
        "3 + 4 =",
        "7 * 6 =",
        "The quick brown fox jumps over the lazy",
        "Question: What is the capital of France?\nAnswer:",
    ]
    results = []
    for prompt in prompts:
        if args.chat:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True, tokenize=False)
            ids = tokenizer(text, return_tensors="pt",
                            add_special_tokens=False).input_ids
        else:
            ids = tokenizer(prompt, return_tensors="pt",
                            add_special_tokens=False).input_ids
        ids = ids[:, :args.max_prompt_tokens].to(dev)
        print(f"\nprompt tokens {ids.shape[1]}: {prompt!r}", flush=True)
        out_tokens = []
        for step in range(args.max_new_tokens):
            t0 = time.time()
            with torch.no_grad():
                out = model(input_ids=ids,
                            attention_mask=torch.ones_like(ids),
                            use_cache=False, ple_input_ids=ids)
                logits = model.lm_head(out.last_hidden_state[:, -1])
                eos_gap = float(logits.max() - logits[0, 248046])
                if args.eos_boost and step >= args.eos_min_tokens:
                    logits[:, 248046] += args.eos_boost
                    logits[:, 248044] += args.eos_boost
                nxt = logits.argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            out_tokens.append(int(nxt[0, 0]))
            print(f"step {step} {time.time()-t0:.1f}s tok {out_tokens[-1]} "
                  f"eos_gap {eos_gap:.2f} "
                  f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        text = tokenizer.decode(out_tokens)
        print("continuation:", repr(text), flush=True)
        results.append({"prompt": prompt, "tokens": out_tokens, "text": text})
    Path(args.out).write_text(json.dumps({
        "results": results, "max_new_tokens": args.max_new_tokens,
    }, indent=2))


if __name__ == "__main__":
    main()
