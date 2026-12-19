"""A2 self-consistent EOS diagnostic: teacher-forced Facet-quality endings.

Sequences are reconstructed generation-consistent prefixes:
chat prompt (thinking on) + Facet reasoning + </think> + Facet content.
Score the last position (predicts <|im_end|> 248046) for:
BF16 teacher (layer-by-layer), centered student, fold student.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn as nn
from safetensors import safe_open

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_eos import teacher_last_logits, top_info, EOS  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from s1_full import GatheredBF16PLE  # noqa: E402
from validate_layers import TernaryExperts  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    Qwen4ExpTextModel, Qwen4ExpTextRotaryEmbedding, _build_layer_multipliers)

FACET = WORK / "scion-train-qwen4-2026-12/s1/facet-endings.json"
OUT = WORK / "scion-train-qwen4-2026-12/s1/eos-diag-facet.json"
PACKED_CENTERED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k"
PACKED_FOLD = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold"


def make_sequences(tok):
    rows = json.load(open(FACET))
    seqs = []
    for r in rows:
        if r["finish_reason"] != "stop":
            print(f"skip {r['i']} finish={r['finish_reason']}", flush=True)
            continue
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": r["question"]}],
            tokenize=False, add_generation_prompt=True)
        full = prompt + r["reasoning"] + "</think>" + r["content"]
        ids = tok(full, add_special_tokens=False).input_ids
        seqs.append({"q": r["question"], "a": r["content"], "reasoning": r["reasoning"],
                     "ids": ids, "eos_pos": len(ids), "facet": r})
    return seqs


@torch.no_grad()
def student_logits(seqs, packed, fold_center, config, dev):
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Qwen4ExpTextModel(config)
            model.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    finally:
        torch.set_default_dtype(_prev)
    state, handles = {}, {}
    for key, shard in idx.items():
        if key.startswith("model.language_model."):
            short = key[len("model.language_model."):]
            if ".mlp.experts." in short:
                continue
            if "ple.ple_embedding.ngram_embedding.shard_" in short:
                continue
        elif key == "lm_head.weight":
            short = "lm_head.weight"
        else:
            continue
        if shard not in handles:
            handles[shard] = safe_open(str(BF16 / shard), framework="pt", device="cpu")
        state[short] = handles[shard].get_tensor(key)
    model.load_state_dict(state, strict=False, assign=True)
    del state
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
    model.to(dev).eval()
    out = []
    for s in seqs:
        ids = torch.tensor([s["ids"]], dtype=torch.long, device=dev)
        y = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                  use_cache=False, ple_input_ids=ids)
        out.append(model.lm_head(y.last_hidden_state[:, -1]).float()[0].cpu())
    del model
    torch.cuda.empty_cache()
    return out


def summarize(name, infos):
    import statistics
    gaps = [i["eos_gap"] for i in infos]
    ranks = [i["eos_rank"] for i in infos]
    print(f"{name}: median gap {statistics.median(gaps):.2f} mean {statistics.mean(gaps):.2f} "
          f"max {max(gaps):.2f} rank1 {sum(r == 1 for r in ranks)}/{len(ranks)} "
          f"rank<=3 {sum(r <= 3 for r in ranks)} top1 {Counter(i['top_tokens'][0] for i in infos).most_common(5)}",
          flush=True)


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    seqs = make_sequences(tok)
    lens = [len(s["ids"]) for s in seqs]
    print(f"sequences {len(seqs)} lengths min {min(lens)} max {max(lens)} mean {sum(lens)/len(lens):.0f}", flush=True)

    t0 = time.time()
    t_log = teacher_last_logits(seqs, tok, config, dev)
    print(f"teacher done {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    c_log = student_logits(seqs, PACKED_CENTERED, False, config, dev)
    print(f"student centered done {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    f_log = student_logits(seqs, PACKED_FOLD, True, config, dev)
    print(f"student fold done {time.time()-t0:.0f}s", flush=True)

    rows = []
    for i, s in enumerate(seqs):
        ti, ci, fi = top_info(t_log[i], tok), top_info(c_log[i], tok), top_info(f_log[i], tok)
        row = {"i": i, "q": s["q"], "n_tokens_pre_eos": len(s["ids"]),
               "content_tail": s["a"][-60:], "teacher": ti, "centered": ci, "fold": fi}
        rows.append(row)
        print(f"{i:02d} len {len(s['ids']):3d} "
              f"T gap {ti['eos_gap']:6.2f} r{ti['eos_rank']:3d} {ti['top_tokens'][0]!r} | "
              f"C gap {ci['eos_gap']:6.2f} r{ci['eos_rank']:3d} {ci['top_tokens'][0]!r} | "
              f"F gap {fi['eos_gap']:6.2f} r{fi['eos_rank']:3d} {fi['top_tokens'][0]!r}", flush=True)

    summarize("teacher", [r["teacher"] for r in rows])
    summarize("centered", [r["centered"] for r in rows])
    summarize("fold", [r["fold"] for r in rows])
    OUT.write_text(json.dumps({"n": len(rows), "rows": rows,
                                "packed_centered": str(PACKED_CENTERED),
                                "packed_fold": str(PACKED_FOLD)}, indent=2))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
