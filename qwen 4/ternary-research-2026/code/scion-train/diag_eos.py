"""Teacher-forced EOS diagnostic: BF16 teacher vs ternary student.

For 32 short chat/answer sequences ending in the real <|im_end|> token, compare
the logit gap between EOS (248046) and the top token at the position that
predicts <|im_end|>. Teacher is streamed one BF16 layer at a time so it fits on
the 20 GB spare card. Student is the packed centered 32k ternary model.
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
import torch.nn.functional as F
from safetensors import safe_open

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
REPO = WORK / "scion/qwen 3.8/moe"
CALIB = Path(__file__).parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CALIB))

from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from s1_full import load_layer_state, GatheredBF16PLE  # noqa: E402
from validate_layers import TernaryExperts  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.masking_utils import (create_causal_mask,  # noqa: E402
                                        create_recurrent_attention_mask)
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    Qwen4ExpTextModel, Qwen4ExpTextRotaryEmbedding, Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual, _build_layer_multipliers)

EOS = 248046
PAIRS = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is 2 + 2?", "2 + 2 = 4."),
    ("What is 7 * 6?", "7 * 6 = 42."),
    ("What colour is the sky on a clear day?", "On a clear day the sky is blue."),
    ("Name the largest planet in the solar system.", "The largest planet is Jupiter."),
    ("What is the boiling point of water at sea level?", "At sea level water boils at 100 degrees Celsius."),
    ("How many days are in a week?", "There are seven days in a week."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
    ("What is the square root of 81?", "The square root of 81 is 9."),
    ("What is the opposite of hot?", "The opposite of hot is cold."),
    ("How many sides does a hexagon have?", "A hexagon has six sides."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is 15 minus 8?", "15 minus 8 is 7."),
    ("Name one primary colour.", "One primary colour is red."),
    ("What is the largest ocean on Earth?", "The largest ocean on Earth is the Pacific Ocean."),
    ("What does CPU stand for?", "CPU stands for central processing unit."),
    ("How many minutes are in an hour?", "There are sixty minutes in an hour."),
    ("What is the freezing point of water in Celsius?", "Water freezes at 0 degrees Celsius."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ("What is 9 squared?", "9 squared is 81."),
    ("Name a mammal that lives in the ocean.", "A whale is a mammal that lives in the ocean."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is 100 divided by 4?", "100 divided by 4 is 25."),
    ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air."),
    ("How many hours are in a day?", "There are twenty-four hours in a day."),
    ("What is the plural of mouse?", "The plural of mouse is mice."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is 3 cubed?", "3 cubed is 27."),
    ("Name the closest star to Earth.", "The closest star to Earth is the Sun."),
    ("What is the main ingredient in bread?", "The main ingredient in bread is flour."),
    ("What is the capital of Spain?", "The capital of Spain is Madrid."),
]


def get_tensor(idx, key):
    shard = idx[key]
    with safe_open(str(BF16 / shard), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def make_sequences(tok):
    seqs = []
    for q, a in PAIRS:
        text = tok.apply_chat_template(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            tokenize=False, add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False).input_ids
        pos = [i for i, t in enumerate(ids) if t == EOS]
        if not pos:
            raise RuntimeError(f"no EOS in {q!r}")
        eos_pos = pos[-1]
        if eos_pos == 0:
            raise RuntimeError("EOS at position 0")
        seqs.append({"q": q, "a": a, "ids": ids[:eos_pos], "eos_pos": eos_pos})
    return seqs


def top_info(logits, tok):
    top_vals, top_ids = logits.topk(5)
    eos_val = logits[EOS]
    return {
        "eos_logit": float(eos_val),
        "top_logit": float(top_vals[0]),
        "eos_gap": float(top_vals[0] - eos_val),
        "eos_rank": int((logits > eos_val).sum().item()) + 1,
        "top_ids": [int(x) for x in top_ids],
        "top_tokens": [tok.decode([int(x)]) for x in top_ids],
        "top_logits": [float(x) for x in top_vals],
    }


@torch.no_grad()
def teacher_last_logits(seqs, tok, config, dev):
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    emb_w = get_tensor(idx, "model.language_model.embed_tokens.weight").to(dev)
    lm_w = get_tensor(idx, "lm_head.weight").to(dev)
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        rotary = Qwen4ExpTextRotaryEmbedding(config).to(dev)
        hyper = Qwen4ExpTextGatedResidual(config, use_combine=False)
    finally:
        torch.set_default_dtype(_prev)
    hstate = {k.split("hyper_connection_mixer.")[1]: get_tensor(idx, k)
              for k in idx if k.startswith("model.language_model.hyper_connection_mixer.")}
    hyper.load_state_dict(hstate, strict=True, assign=True)
    hyper = hyper.to(dev).eval()
    del hstate

    ids_list = [torch.tensor([s["ids"]], dtype=torch.long, device=dev) for s in seqs]
    hidden = [F.embedding(x, emb_w).repeat(1, 1, config.hc_count) for x in ids_list]
    pre = []
    for x in ids_list:
        T = x.shape[1]
        dummy = torch.zeros(1, T, config.hidden_size, device=dev, dtype=torch.bfloat16)
        pos = torch.arange(T, device=dev).view(1, 1, -1).expand(4, 1, -1)
        pe = rotary(dummy, pos[1:])
        mk = dict(config=config, inputs_embeds=dummy,
                  attention_mask=torch.ones(1, T, device=dev, dtype=torch.long),
                  past_key_values=None, position_ids=pos[0], allow_is_causal_skip=False)
        pre.append((pe, create_causal_mask(**mk), create_recurrent_attention_mask(**mk)))
    del emb_w

    for li in range(config.num_hidden_layers):
        t0 = time.time()
        state = load_layer_state(li)
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                layer = Qwen4ExpTextDecoderLayer(config, li)
            layer.load_state_dict(state, strict=False, assign=True)
            is_ple = getattr(layer, "ple", None) is not None
            if is_ple:
                emb = layer.ple.ple_embedding
                emb._buffers["layer_multipliers"] = _build_layer_multipliers(
                    emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed)
                emb._buffers["ngram_heads_vocab_sizes"] = torch.tensor(
                    emb.head_vocab_sizes, dtype=torch.long)
                emb._buffers["ngram_heads_offsets"] = torch.tensor(
                    emb.head_offsets, dtype=torch.long)
                emb.ngram_embedding = GatheredBF16PLE(BF16)
            layer = layer.to(dev).eval()
        finally:
            torch.set_default_dtype(_prev)
        new_hidden = []
        for i, x in enumerate(ids_list):
            pe, causal, conv = pre[i]
            y = layer(hidden[i], position_embeddings=pe,
                      attention_mask=causal, conv_mask=conv,
                      past_key_values=None,
                      ple_input_ids=x if is_ple else None)
            new_hidden.append(y)
        hidden = new_hidden
        del layer, state
        torch.cuda.empty_cache()
        if li % 4 == 3 or li == 0:
            print(f"teacher layer {li:02d} {time.time()-t0:.1f}s peak "
                  f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    out = []
    for h in hidden:
        h2 = hyper(h)
        logits = F.linear(h2, lm_w)[0, -1].float().cpu()
        out.append(logits)
    del hyper, lm_w, hidden, pre, ids_list
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def student_last_logits(seqs, packed, config, dev):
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
        layer.mlp.experts = TernaryExperts(d, config, dev)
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
        logits = model.lm_head(y.last_hidden_state[:, -1]).float()[0].cpu()
        out.append(logits)
    del model
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", default=str(WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k"))
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/s1/eos-diag-teacher.json"))
    args = ap.parse_args()
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    seqs = make_sequences(tok)
    print(f"sequences {len(seqs)} lengths {min(len(s['ids']) for s in seqs)}-"
          f"{max(len(s['ids']) for s in seqs)}", flush=True)

    t0 = time.time()
    t_log = teacher_last_logits(seqs, tok, config, dev)
    print(f"teacher done {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    s_log = student_last_logits(seqs, args.packed, config, dev)
    print(f"student done {time.time()-t0:.0f}s", flush=True)

    rows = []
    for i, (s, tl, sl) in enumerate(zip(seqs, t_log, s_log)):
        ti = top_info(tl, tok)
        si = top_info(sl, tok)
        row = {"q": s["q"], "a": s["a"], "prompt_tokens_pre_eos": len(s["ids"]),
               "teacher": ti, "student": si,
               "eos_gap_diff_student_minus_teacher": si["eos_gap"] - ti["eos_gap"]}
        rows.append(row)
        print(f"{i:02d} len {len(s['ids']):3d} "
              f"T gap {ti['eos_gap']:7.2f} rank {ti['eos_rank']:3d} "
              f"top {ti['top_tokens'][0]!r} | "
              f"S gap {si['eos_gap']:7.2f} rank {si['eos_rank']:3d} "
              f"top {si['top_tokens'][0]!r}", flush=True)

    n = len(rows)
    t_med = sorted(r["teacher"]["eos_gap"] for r in rows)[n // 2]
    s_med = sorted(r["student"]["eos_gap"] for r in rows)[n // 2]
    t_eos_top = sum(1 for r in rows if r["teacher"]["eos_rank"] == 1)
    s_eos_top = sum(1 for r in rows if r["student"]["eos_rank"] == 1)
    print(f"\nSUMMARY n={n} teacher median gap {t_med:.2f} rank1 {t_eos_top}/{n}; "
          f"student median gap {s_med:.2f} rank1 {s_eos_top}/{n}", flush=True)
    Path(args.out).write_text(json.dumps({
        "packed": args.packed, "n": n, "rows": rows,
        "teacher_median_gap": t_med, "student_median_gap": s_med,
        "teacher_eos_rank1": t_eos_top, "student_eos_rank1": s_eos_top,
    }, indent=2))


if __name__ == "__main__":
    main()
