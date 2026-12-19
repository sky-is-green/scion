"""Cache per-layer BF16 teacher targets for layer-major recovery.

For each decoder layer and each 8192-token window, save:
  x        [T, 2048]  MLP input (the calibration point)
  y        [T, 2048]  routed-expert output (BF16, before shared expert)
  selected [T, 8]     teacher router choices
  weights  [T, 8]     teacher router weights

The student is later trained layer by layer against these targets, so no
full-model backprop and no teacher residency are needed.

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
REPO = WORK / "scion/qwen 3.8/moe"
CALIB = Path(__file__).parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CALIB))

from qwen4exp_proxy import _q4_text_config  # noqa: E402
from s1_full import load_layer_state, GatheredBF16PLE  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.masking_utils import (create_causal_mask,
                                        create_recurrent_attention_mask)  # noqa: E402
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    Qwen4ExpTextDecoderLayer, Qwen4ExpTextRotaryEmbedding)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--windows", type=int, default=12)
    ap.add_argument("--corpus", default=str(WORK / "corpora/mixed-wikitext-code.txt"))
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/teacher-cache"))
    args = ap.parse_args()
    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            a, b = part.split("-"); layers += list(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    dev = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    tokenizer = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    text = Path(args.corpus).read_text(errors="ignore")[:4000000]
    text_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    need = args.tokens * args.windows
    if text_ids.shape[1] < need:
        raise SystemExit(f"corpus has {text_ids.shape[1]} tokens, need {need}")
    ids_list = [text_ids[:, i * args.tokens:(i + 1) * args.tokens].to(dev)
                for i in range(args.windows)]
    print("windows", len(ids_list), "tokens", args.tokens, flush=True)

    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(BF16 / idx["model.language_model.embed_tokens.weight"]),
                   framework="pt", device="cpu") as f:
        emb_w = f.get_tensor("model.language_model.embed_tokens.weight").to(dev)
    hidden_list = [F.embedding(ids_i, emb_w).repeat(1, 1, config.hc_count)
                   for ids_i in ids_list]

    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        rotary = Qwen4ExpTextRotaryEmbedding(config).to(dev)
    finally:
        torch.set_default_dtype(_prev)
    position_ids = torch.arange(args.tokens, device=dev).view(1, 1, -1).expand(4, 1, -1)
    dummy = torch.zeros(1, args.tokens, config.hidden_size, device=dev, dtype=torch.bfloat16)
    position_embeddings = rotary(dummy, position_ids[1:])
    mask_kwargs = dict(config=config, inputs_embeds=dummy,
                       attention_mask=torch.ones_like(ids_list[0]), past_key_values=None,
                       position_ids=position_ids[0], allow_is_causal_skip=False)
    causal = create_causal_mask(**mask_kwargs)
    conv = create_recurrent_attention_mask(**mask_kwargs)

    total_bytes = 0
    for li in layers:
        t_layer = time.time()
        state = load_layer_state(li)
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                layer = Qwen4ExpTextDecoderLayer(config, li)
            layer.load_state_dict(state, strict=False, assign=True)
            is_ple = getattr(layer, "ple", None) is not None
            if is_ple:
                layer.ple.ple_embedding.ngram_embedding = GatheredBF16PLE(BF16)
            layer = layer.to(dev).eval()
        finally:
            torch.set_default_dtype(_prev)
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

        h1 = layer.mlp.register_forward_pre_hook(mlp_hook, with_kwargs=True)
        h2 = layer.mlp.gate.register_forward_hook(gate_hook)
        h3 = layer.mlp.experts.register_forward_hook(experts_hook)
        layer_dir = out / f"layer{li:02d}"; layer_dir.mkdir(exist_ok=True)
        outs = []
        t0 = time.time()
        for wi, h_i in enumerate(hidden_list):
            cap.clear()
            y_i = layer(h_i, position_embeddings=position_embeddings,
                        attention_mask=causal, conv_mask=conv,
                        past_key_values=None,
                        ple_input_ids=ids_list[wi] if is_ple else None)
            if "y" not in cap:
                raise RuntimeError(f"experts hook did not fire on layer {li}")
            x = cap["x"].reshape(-1, cap["x"].shape[-1]).to(torch.bfloat16).cpu()
            rec = {"x": x, "y": cap["y"].reshape(-1, cap["y"].shape[-1]).to(torch.bfloat16).cpu(),
                   "selected": cap["selected"].to(torch.int32).cpu(),
                   "weights": cap["weights"].to(torch.bfloat16).cpu()}
            path = layer_dir / f"win{wi:02d}.pt"
            torch.save(rec, path)
            total_bytes += path.stat().st_size
            outs.append(y_i)
        h1.remove(); h2.remove(); h3.remove()
        hidden_list = outs
        print(f"layer {li:02d} {'ple' if is_ple else '   '} "
              f"{time.time()-t0:.1f}s cache {total_bytes/1e9:.1f} GB "
              f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        del layer, state, cap
        torch.cuda.empty_cache()
    print(f"done {total_bytes/1e9:.1f} GB in {args.out}")


if __name__ == "__main__":
    main()
