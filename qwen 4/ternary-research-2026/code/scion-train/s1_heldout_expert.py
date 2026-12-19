"""Held-out expert fidelity of one S1 layer: base ternary vs +adapters.

Adapters were fitted on wikitext2-train; this evaluates on wikitext2-test.
No fitting happens here, so the number is not self-graded.

Usage: HIP_VISIBLE_DEVICES=1 python s1_heldout_expert.py --layer 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F
from safetensors import safe_open

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
REPO = WORK / "scion/qwen 3.8/moe"
sys.path.insert(0, str(REPO))
from qwen4exp_proxy import load_prefix, text_layers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--tern", default=str(WORK / "scion-train-qwen4-2026-12/s1/ternary-adapters"))
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--corpus", default=str(WORK / "corpora/wikitext2-test.txt"))
    args = ap.parse_args()
    dev = torch.device("cuda")
    li = args.layer
    model, missing, _ = load_prefix(li + 1, device="cpu", model_dir=BF16)
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    state, handles = {}, {}
    for key in missing:
        full = f"model.language_model.{key}"
        sh = idx[full]
        if sh not in handles:
            handles[sh] = safe_open(str(BF16 / sh), framework="pt", device="cpu")
        state[key] = handles[sh].get_tensor(full)
    if state:
        model.load_state_dict(state, strict=False)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    ids = tok(Path(args.corpus).read_text(errors="ignore")[:200000],
              return_tensors="pt", add_special_tokens=False).input_ids[:, :args.tokens].to(dev)
    model.to(dev).eval()
    cap = {}

    def hook(module, arguments, kwargs):
        x = arguments[0] if arguments else kwargs.get("hidden_states")
        if x is not None:
            cap["x"] = x.detach()

    layer = text_layers(model)[li]
    h = layer.mlp.register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    h.remove()
    x = cap["x"].reshape(-1, cap["x"].shape[-1]).float()
    _, _, selected = layer.mlp.gate(x.to(torch.bfloat16))

    d = torch.load(Path(args.tern) / f"layer{li:02d}.pt", map_location="cpu")
    def get(name):
        with safe_open(f"{BF16}/{idx[name]}", framework="pt", device="cpu") as f:
            return f.get_tensor(name).float().to(dev)
    pref = f"model.language_model.layers.{li}.mlp.experts"
    gu_w = get(f"{pref}.gate_up_proj")
    dn_w = get(f"{pref}.down_proj")
    mu_x = d["mu_x"].to(dev)
    mu_h = d["mu_h"].to(dev)
    gu_bias = d["gate_up_bias"].to(dev)
    dn_bias = d["down_bias"].to(dev)
    base = lambda tag, e: (d[tag + "_a"][e].to(dev)[:, None]
                           * d[tag + "_c"][e].to(dev)[None, :]
                           * d[tag + "_t"][e].to(dev).float())
    adapt = lambda tag, e: (
        (d[f"{tag}_ad_a_a"][e].to(dev)[:, None]
         * d[f"{tag}_ad_a_c"][e].to(dev)[None, :]
         * d[f"{tag}_ad_a_t"][e].to(dev).float())
        @ (d[f"{tag}_ad_b_a"][e].to(dev)[:, None]
           * d[f"{tag}_ad_b_c"][e].to(dev)[None, :]
           * d[f"{tag}_ad_b_t"][e].to(dev).float()))

    rows = []
    for e in range(gu_w.shape[0]):
        tt = torch.nonzero((selected == e).any(-1), as_tuple=False).flatten()
        if tt.numel() < 16:
            continue
        xe = x[tt]
        zr = xe @ gu_w[e].T
        g, u = zr.chunk(2, -1)
        hr = F.silu(g) * u
        yr = hr @ dn_w[e].T
        wg = base("gate_up", e)
        wd = base("down", e)
        zb = (xe - mu_x) @ wg.T + gu_bias[e]
        gb, ub = zb.chunk(2, -1)
        hb = F.silu(gb) * ub
        yb = (hb - mu_h[e]) @ wd.T + dn_bias[e]
        za = (xe - mu_x) @ (wg + adapt("gu", e)).T + gu_bias[e]
        ga, ua = za.chunk(2, -1)
        ha = F.silu(ga) * ua
        ya = (ha - mu_h[e]) @ (wd + adapt("dn", e)).T + dn_bias[e]
        rb = float((yb - yr).norm() / yr.norm().clamp_min(1e-12))
        ra = float((ya - yr).norm() / yr.norm().clamp_min(1e-12))
        rows.append((e, tt.numel(), rb, ra))
    n = len(rows)
    mb = sum(r[2] for r in rows) / n
    ma = sum(r[3] for r in rows) / n
    print(f"layer {li} experts {n} mean base {mb:.4f} adapter {ma:.4f} "
          f"gain {(mb-ma)/mb*100:.1f}%")
    print("median base", sorted(r[2] for r in rows)[n // 2],
          "adapter", sorted(r[3] for r in rows)[n // 2])
    print("worst base", sorted(rows, key=lambda r: r[2])[-5:])
    print("best gain", sorted(rows, key=lambda r: (r[2]-r[3])/r[2])[-5:])


if __name__ == "__main__":
    main()
