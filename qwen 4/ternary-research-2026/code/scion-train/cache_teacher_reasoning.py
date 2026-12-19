"""Cache BF16 teacher per-layer targets for reasoning sequences.

For each seq in reasoning-cache-seqs.json and each layer 0..39, save
layerXX/seqNNN.pt with x (MLP input), y (routed-expert output),
selected [T,8], weights [T,8]. Teacher streamed layer-by-layer.
Spare card only.
"""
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
    Qwen4ExpTextDecoderLayer, Qwen4ExpTextRotaryEmbedding, _build_layer_multipliers)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default=str(WORK / "scion-train-qwen4-2026-12/s1/reasoning-cache-seqs.json"))
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/teacher-reasoning-cache"))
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
    manifest = Path(args.seqs).read_text()
    seqs_all = json.loads(manifest)
    seqs = seqs_all[:args.max_seqs] if args.max_seqs else seqs_all
    print(f"seqs {len(seqs)} tokens {sum(len(s['ids']) for s in seqs)}", flush=True)
    (out / "seqs.json").write_text(json.dumps(
        [{k: s[k] for k in ("idx", "source", "split", "question")} for s in seqs], indent=2))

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
    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        rotary = Qwen4ExpTextRotaryEmbedding(config).to(dev)
    finally:
        torch.set_default_dtype(_prev)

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

    total_bytes = 0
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
        cap = {}

        def mlp_hook(module, arguments, kwargs):
            x = arguments[0] if arguments else kwargs.get("hidden_states")
            if x is not None:
                cap["x"] = x.detach()

        def gate_hook(module, arguments, output):
            cap["weights"] = output[1].detach()
            cap["selected"] = output[2].detach()

        def experts_hook(module, arguments, output):
            cap["y"] = output.detach()

        handles = [layer.mlp.register_forward_pre_hook(mlp_hook, with_kwargs=True),
                   layer.mlp.gate.register_forward_hook(gate_hook),
                   layer.mlp.experts.register_forward_hook(experts_hook)]
        layer_dir = out / f"layer{li:02d}"; layer_dir.mkdir(exist_ok=True)
        new_hidden = []
        for si, x in enumerate(ids_list):
            cap.clear()
            pe, causal, conv = pre[si]
            y_i = layer(hidden[si], position_embeddings=pe, attention_mask=causal,
                        conv_mask=conv, past_key_values=None,
                        ple_input_ids=x if is_ple else None)
            if "y" not in cap:
                raise RuntimeError(f"experts hook did not fire layer {li} seq {si}")
            rec = {"x": cap["x"].reshape(-1, cap["x"].shape[-1]).to(torch.bfloat16).cpu(),
                   "y": cap["y"].reshape(-1, cap["y"].shape[-1]).to(torch.bfloat16).cpu(),
                   "selected": cap["selected"].to(torch.int32).cpu().reshape(-1, cap["selected"].shape[-1]),
                   "weights": cap["weights"].to(torch.bfloat16).cpu().reshape(-1, cap["weights"].shape[-1])}
            path = layer_dir / f"seq{si:03d}.pt"
            torch.save(rec, path)
            total_bytes += path.stat().st_size
            new_hidden.append(y_i)
        for h in handles:
            h.remove()
        hidden = new_hidden
        print(f"layer {li:02d} {time.time()-t0:.1f}s cache {total_bytes/1e9:.1f}GB "
              f"peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
        del layer, cap
        torch.cuda.empty_cache()
    print(f"done {total_bytes/1e9:.1f} GB in {args.out}")


if __name__ == "__main__":
    main()
