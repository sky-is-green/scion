"""Cache BF16 teacher top-64 logprobs per token for distillation.

Streams the 106GB BF16 teacher layer-by-layer (safetensors) over the mixed
reasoning+wiki sequences, applies hyper_connection_mixer + lm_head, saves
top64 (ids int32, logprobs fp16) per sequence position.
Output: s1/teacher-topk/seqNNN.pt {topk_ids [T,64], topk_lp [T,64] fp16}
Spare card only.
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
import torch.nn.functional as F
from safetensors import safe_open

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from s1_full import load_layer_state, GatheredBF16PLE  # noqa: E402
from transformers.masking_utils import (create_causal_mask,  # noqa: E402
                                        create_recurrent_attention_mask)
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    Qwen4ExpTextDecoderLayer, Qwen4ExpTextRotaryEmbedding,
    Qwen4ExpTextGatedResidual, _build_layer_multipliers)

TOPK = 64


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=str(WORK / "scion-train-qwen4-2026-12/s1/reasoning-cache-seqs-mixed.json"))
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/s1/teacher-topk"))
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--max-seqs", type=int, default=0)
    args = ap.parse_args()
    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            a, b = part.split("-"); layers += list(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    dev = torch.device("cuda")
    patch_indexer()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    seqs_all = json.load(open(args.seqs))
    seqs = seqs_all[:args.max_seqs] if args.max_seqs else seqs_all
    (out / "seqs.json").write_text(json.dumps(
        [{k: s[k] for k in ("idx", "source", "split", "question")} for s in seqs], indent=2))
    print(f"seqs {len(seqs)} tokens {sum(len(s['ids']) for s in seqs)}", flush=True)

    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]

    def get_tensor(key):
        shard = idx[key]
        with safe_open(str(BF16 / shard), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    emb_w = get_tensor("model.language_model.embed_tokens.weight").to(dev)
    lm_w = get_tensor("lm_head.weight").to(dev)
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        rotary = Qwen4ExpTextRotaryEmbedding(config).to(dev)
        hyper = Qwen4ExpTextGatedResidual(config, use_combine=False)
    finally:
        torch.set_default_dtype(_prev)
    hstate = {k.split("hyper_connection_mixer.")[1]: get_tensor(k)
              for k in idx if k.startswith("model.language_model.hyper_connection_mixer.")}
    hyper.load_state_dict(hstate, strict=True, assign=True)
    hyper = hyper.to(dev).eval()
    del hstate

    ids_list = [torch.tensor([s["ids"]], dtype=torch.long, device=dev) for s in seqs]
    hidden = [F.embedding(x, emb_w).repeat(1, 1, config.hc_count) for x in ids_list]
    del emb_w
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

    for li in layers:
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
        del state
        new_hidden = []
        for si, x in enumerate(ids_list):
            pe, causal, conv = pre[si]
            y_i = layer(hidden[si], position_embeddings=pe, attention_mask=causal,
                        conv_mask=conv, past_key_values=None,
                        ple_input_ids=x if is_ple else None)
            new_hidden.append(y_i)
        hidden = new_hidden
        print(f"layer {li:02d} {time.time()-t0:.1f}s peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
        del layer
        torch.cuda.empty_cache()

    total = 0
    for si, h in enumerate(hidden):
        h2 = hyper(h)  # [1,T,H]
        T = h2.shape[1]
        ids_out = torch.empty(T, TOPK, dtype=torch.int32)
        lp_out = torch.empty(T, TOPK, dtype=torch.float16)
        for s0 in range(0, T, 256):
            seg = h2[0, s0:s0 + 256].float()
            logits = seg @ lm_w.float().T
            lp = F.log_softmax(logits, dim=-1)
            v, ix = torch.topk(lp, TOPK, dim=-1)
            ids_out[s0:s0 + seg.shape[0]] = ix.cpu().to(torch.int32)
            lp_out[s0:s0 + seg.shape[0]] = v.cpu().to(torch.float16)
            del seg, logits, lp, v, ix
        path = out / f"seq{si:03d}.pt"
        torch.save({"topk_ids": ids_out, "topk_lp": lp_out}, path)
        total += path.stat().st_size
        if si % 50 == 0:
            print(f"topk seq {si}/{len(hidden)} cache {total/1e9:.2f}GB", flush=True)
    print(f"done {total/1e9:.2f} GB in {args.out}")


if __name__ == "__main__":
    main()
