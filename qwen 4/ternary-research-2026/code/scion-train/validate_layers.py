"""Layer-output fidelity: BF16 layer vs ternary experts + rank-16 adapters.

Runs the exact BF16 layer stream on held-out wikitext2-test tokens. At each
layer it compares the BF16 layer output with the same layer where only the
routed experts are replaced by the packed centered ternary representation plus
adapters. Attention, shared expert, router, norms, and residual are BF16.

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
from transformers.activations import ACT2FN
from transformers.masking_utils import (create_causal_mask,
                                        create_recurrent_attention_mask)
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer, Qwen4ExpTextRotaryEmbedding)

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
REPO = WORK / "scion/qwen 3.8/moe"
CALIB = Path(__file__).parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(CALIB))

from qwen4exp_proxy import _q4_text_config  # noqa: E402
from s1_full import load_layer_state, GatheredBF16PLE  # noqa: E402
from pack_scion import unpack_trits  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


class TernaryExperts(torch.nn.Module):
    """HF experts forward using packed centered ternary tensors + adapters."""

    def __init__(self, d, config, dev, no_center=False, fold_center=False):
        super().__init__()
        self.num_experts = int(d["gu_pack"].shape[0])
        self.act_fn = ACT2FN[config.hidden_act]
        self.has_adapters = bool(d.get("has_adapters", False))
        self.mu_x = d["mu_x"].to(dev, torch.float32)
        self.mu_h = d["mu_h"].to(dev, torch.float32)
        self.gu_bias = d["gate_up_bias"].to(dev, torch.float32)
        self.dn_bias = d["down_bias"].to(dev, torch.float32)
        self.fold_center = bool(fold_center and "gu_fold_v" in d)
        if self.fold_center:
            self.gu_fold_v = d["gu_fold_v"].to(dev, torch.float32)
            self.dn_fold_v = d["dn_fold_v"].to(dev, torch.float32)
            self.mu_x_sq = (self.mu_x ** 2).sum().clamp_min(1e-12)
            self.mu_h_sq = (self.mu_h ** 2).sum(-1).clamp_min(1e-12)
        if no_center and not self.fold_center:
            # Export approximation: GGUF expert matmuls have no per-expert
            # centering bias, so this measures W_hat alone.
            self.mu_x.zero_(); self.mu_h.zero_()
            self.gu_bias.zero_(); self.dn_bias.zero_()
        for tag, key in (("gu", "gu"), ("dn", "dn"),
                         ("gu_ada", "gu_ada"), ("gu_adb", "gu_adb"),
                         ("dn_ada", "dn_ada"), ("dn_adb", "dn_adb")):
            if f"{key}_pack" not in d:
                continue
            setattr(self, f"{tag}_pack", d[f"{key}_pack"].to(dev))
            setattr(self, f"{tag}_n", int(d[f"{key}_n"]))
            setattr(self, f"{tag}_shape", tuple(d[f"{key}_shape"]))
            setattr(self, f"{tag}_row", d[f"{key}_row"].to(dev, torch.float32))
            setattr(self, f"{tag}_col", d[f"{key}_col"].to(dev, torch.float32))

    def _w(self, tag, e):
        return unpack_trits(getattr(self, f"{tag}_pack")[e:e + 1],
                            getattr(self, f"{tag}_n"),
                            getattr(self, f"{tag}_shape"))[0]

    def _delta(self, tag, e, vec):
        a = self._w(f"{tag}_ada", e).to(vec.dtype)
        a = (a * getattr(self, f"{tag}_ada_row")[e][:, None]
             * getattr(self, f"{tag}_ada_col")[e][None, :])
        b = self._w(f"{tag}_adb", e).to(vec.dtype)
        b = (b * getattr(self, f"{tag}_adb_row")[e][:, None]
             * getattr(self, f"{tag}_adb_col")[e][None, :])
        return (vec @ b.T) @ a.T

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx].float()
            t = self._w("gu", e).to(cur.dtype)
            if self.fold_center:
                # x W_hat^T + (x·mu) v / ||mu||^2, v folds the bias.
                z = ((cur * self.gu_col[e]) @ t.T) * self.gu_row[e]
                z = z + ((cur @ self.mu_x) / self.mu_x_sq)[:, None] * self.gu_fold_v[e]
                if self.has_adapters:
                    z = z + self._delta("gu", e, cur)
            else:
                xc = cur - self.mu_x
                z = ((xc * self.gu_col[e]) @ t.T) * self.gu_row[e] + self.gu_bias[e]
                if self.has_adapters:
                    z = z + self._delta("gu", e, xc)
            gate, up = z.chunk(2, -1)
            h = self.act_fn(gate) * up
            t = self._w("dn", e).to(cur.dtype)
            if self.fold_center:
                y = ((h * self.dn_col[e]) @ t.T) * self.dn_row[e]
                y = y + ((h @ self.mu_h[e]) / self.mu_h_sq[e])[:, None] * self.dn_fold_v[e]
                if self.has_adapters:
                    y = y + self._delta("dn", e, h)
            else:
                hc = h - self.mu_h[e]
                y = ((hc * self.dn_col[e]) @ t.T) * self.dn_row[e] + self.dn_bias[e]
                if self.has_adapters:
                    y = y + self._delta("dn", e, hc)
            y = y * top_k_weights[token_idx, top_k_pos, None].float()
            final_hidden_states.index_add_(0, token_idx, y.to(final_hidden_states.dtype))
        return final_hidden_states


@torch.no_grad()
def run_layer(layer, hidden, is_ple, ids, position_embeddings, causal, conv):
    out = {}
    h1 = layer.mlp.register_forward_hook(
        lambda m, i, o: out.__setitem__("mlp", o.detach()))
    y = layer(hidden, position_embeddings=position_embeddings,
              attention_mask=causal, conv_mask=conv, past_key_values=None,
              ple_input_ids=ids if is_ple else None)
    h1.remove()
    return y, out["mlp"]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--packed", default=str(WORK / "scion-train-qwen4-2026-12/s1/packed"))
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--corpus", default=str(WORK / "corpora/wikitext2-test.txt"))
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/s1/validate-layers.json"))
    args = ap.parse_args()
    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            a, b = part.split("-"); layers += list(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    dev = torch.device("cuda")
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    tokenizer = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    text = Path(args.corpus).read_text(errors="ignore")[:400000]
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :args.tokens].to(dev)
    print("ids", tuple(ids.shape), flush=True)

    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(BF16 / idx["model.language_model.embed_tokens.weight"]),
                   framework="pt", device="cpu") as f:
        emb_w = f.get_tensor("model.language_model.embed_tokens.weight").to(dev)
    hidden = F.embedding(ids, emb_w).repeat(1, 1, config.hc_count)

    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        rotary = Qwen4ExpTextRotaryEmbedding(config).to(dev)
    finally:
        torch.set_default_dtype(_prev)
    position_ids = torch.arange(ids.shape[1], device=dev).view(1, 1, -1).expand(4, ids.shape[0], -1)
    dummy = torch.zeros(ids.shape[0], ids.shape[1], config.hidden_size, device=dev, dtype=torch.bfloat16)
    position_embeddings = rotary(dummy, position_ids[1:])
    mask_kwargs = dict(config=config, inputs_embeds=dummy,
                       attention_mask=torch.ones_like(ids), past_key_values=None,
                       position_ids=position_ids[0], allow_is_causal_skip=False)
    causal = create_causal_mask(**mask_kwargs)
    conv = create_recurrent_attention_mask(**mask_kwargs)

    rows = []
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
                layer.ple.ple_embedding.ngram_embedding = GatheredBF16PLE(BF16)
            layer = layer.to(dev).eval()
        finally:
            torch.set_default_dtype(_prev)
        y_ref, mlp_ref = run_layer(layer, hidden, is_ple, ids,
                                   position_embeddings, causal, conv)
        packed = torch.load(Path(args.packed) / f"layer{li:02d}.pack.pt",
                            map_location="cpu")
        layer.mlp.experts = TernaryExperts(packed, config, dev)
        y_ter, mlp_ter = run_layer(layer, hidden, is_ple, ids,
                                   position_embeddings, causal, conv)
        den = y_ref.float().norm().clamp_min(1e-12)
        mden = mlp_ref.float().norm().clamp_min(1e-12)
        layer_err = float((y_ter.float() - y_ref.float()).norm() / den)
        mlp_err = float((mlp_ter.float() - mlp_ref.float()).norm() / mden)
        rows.append({"layer": li, "layer_rel": layer_err, "mlp_rel": mlp_err})
        print(f"layer {li:02d} type {layer.layer_type:22s} "
              f"layer rel {layer_err:.5f}  mlp rel {mlp_err:.5f} "
              f"({time.time()-t0:.1f}s)", flush=True)
        hidden = y_ref
        del packed, layer, state, y_ref, y_ter, mlp_ref, mlp_ter
        torch.cuda.empty_cache()

    n = len(rows)
    mean_l = sum(r["layer_rel"] for r in rows) / n
    mean_m = sum(r["mlp_rel"] for r in rows) / n
    print(f"\nlayers {n} mean layer rel {mean_l:.5f} mean mlp rel {mean_m:.5f}")
    json.dump({"rows": rows, "mean_layer_rel": mean_l, "mean_mlp_rel": mean_m,
               "tokens": args.tokens, "corpus": str(args.corpus)},
              open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
