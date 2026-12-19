"""Probe rank-16 ternary adapters on layer 0 with real routed-token H.

Measures, per expert:
  - share of weighted rounding error captured by the rank-16 adapter
  - expert output error, base vs adapter
  - full-SVD vs randomized-SVD time

Spare card only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F
from safetensors import safe_open

WORK = "/home/penis/Desktop/work"
BF16 = f"{WORK}/models-qwen4/qwen4-35b-bf16"
TERN = f"{WORK}/scion-train-qwen4-2026-12/s1/ternary/layer00.pt"
sys.path.insert(0, f"{WORK}/scion/qwen 3.8/moe")
sys.path.insert(0, f"{WORK}/scion-train-qwen4-2026-12/calib")
from qwen4exp_proxy import load_prefix, text_layers  # noqa
from s1_layer0_bench import ternarize  # noqa

dev = torch.device("cuda")
rank = 16


def top_energy(m, r=rank):
    s = torch.linalg.svdvals(m)
    tot = (s * s).sum().clamp_min(1e-30)
    return float((s[:r] * s[:r]).sum() / tot)


def fit_adapter(w, w_hat, h, r=rank, damp=1e-4, mode="full"):
    e = w - w_hat
    hp = h + damp * h.diagonal().mean().clamp_min(1e-12) * torch.eye(h.shape[0], device=h.device)
    l = torch.linalg.cholesky(hp)
    m = e @ l
    if mode == "full":
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        a = u[:, :r] * s[:r]
        v = vh[:r, :].T
    else:
        u, s, v = torch.svd_lowrank(m, q=min(r + 32, min(m.shape)), niter=6)
        a = u[:, :r] * s[:r]
        v = v[:, :r]
    b = torch.linalg.solve_triangular(l.T, v, upper=True)
    return a, b


def ternarize_pair(a, b):
    ta, aa, ca = ternarize(a, iters=4)
    tb, ab, cb = ternarize(b.T, iters=4)
    a_hat = aa[:, None] * ca[None, :] * ta.float()
    b_hat = (ab[:, None] * cb[None, :] * tb.float()).T
    return a_hat, b_hat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", default="0-15")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--svd", default="full", choices=["full", "lowrank"])
    ap.add_argument("--no-adapt", action="store_true")
    args = ap.parse_args()
    lo, hi = [int(x) for x in args.experts.split("-")]
    hi = min(hi, 255)

    model, missing, _ = load_prefix(1, device="cpu", model_dir=BF16)
    idx = json.load(open(f"{BF16}/model.safetensors.index.json"))["weight_map"]
    state = {}
    handles = {}
    for key in missing:
        full = f"model.language_model.{key}"
        sh = idx[full]
        if sh not in handles:
            handles[sh] = safe_open(f"{BF16}/{sh}", framework="pt", device="cpu")
        state[key] = handles[sh].get_tensor(full)
    if state:
        model.load_state_dict(state, strict=False)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BF16, trust_remote_code=True)
    ids = tok(open(f"{WORK}/corpora/wikitext2-train.txt").read()[:200000],
              return_tensors="pt", add_special_tokens=False).input_ids[:, :args.tokens].to(dev)
    model.to(dev).eval()
    captured = {}

    def hook(module, arguments, kwargs):
        x = arguments[0] if arguments else kwargs.get("hidden_states")
        if x is not None:
            captured["x"] = x.detach()

    hh = text_layers(model)[0].mlp.register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    hh.remove()
    x = captured["x"].reshape(-1, captured["x"].shape[-1]).float()
    _, _, selected = text_layers(model)[0].mlp.gate(x.to(torch.bfloat16))

    d = {k: (v.to(dev) if torch.is_tensor(v) else v)
         for k, v in torch.load(TERN, map_location="cpu").items()}

    def get(name):
        with safe_open(f"{BF16}/{idx[name]}", framework="pt", device="cpu") as f:
            return f.get_tensor(name).float().to(dev)

    gu_w = get("model.language_model.layers.0.mlp.experts.gate_up_proj")
    dn_w = get("model.language_model.layers.0.mlp.experts.down_proj")
    mu_x = d["mu_x"]
    xc = x - mu_x

    t_fit = t_svd = t_tern = 0.0
    rows = []
    for e in range(lo, hi + 1):
        tt = torch.nonzero((selected == e).any(-1), as_tuple=False).flatten()
        if tt.numel() < 16:
            continue
        xe = xc[tt]
        xraw = x[tt]
        h_gu = xe.T @ xe
        w_gu = gu_w[e]
        wh_gu = d["gate_up_a"][e][:, None] * d["gate_up_c"][e][None, :] * d["gate_up_t"][e].float()

        t0 = time.time()
        a_gu, b_gu = fit_adapter(w_gu, wh_gu, h_gu, mode=args.svd)
        torch.cuda.synchronize()
        t_fit += time.time() - t0
        t0 = time.time()
        a_gu_h, b_gu_h = ternarize_pair(a_gu, b_gu)
        torch.cuda.synchronize()
        t_tern += time.time() - t0

        # Exact h and ternary h for the routed tokens.
        z_ref = xraw @ w_gu.T
        g_ref, u_ref = z_ref.chunk(2, -1)
        h_ref = F.silu(g_ref) * u_ref
        z_base = (xraw - mu_x) @ wh_gu.T + d["gate_up_bias"][e]
        g_b, u_b = z_base.chunk(2, -1)
        h_base = F.silu(g_b) * u_b
        z_ad = (xraw - mu_x) @ (wh_gu + a_gu_h @ b_gu_h.T).T + d["gate_up_bias"][e]
        g_a, u_a = z_ad.chunk(2, -1)
        h_ad = F.silu(g_a) * u_a

        # Down adapter on the exact h, per-expert centered metric.
        hc = h_ref - d["mu_h"][e]
        h_dn = hc.T @ hc
        w_dn = dn_w[e]
        wh_dn = d["down_a"][e][:, None] * d["down_c"][e][None, :] * d["down_t"][e].float()
        t0 = time.time()
        a_dn, b_dn = fit_adapter(w_dn, wh_dn, h_dn, mode=args.svd)
        torch.cuda.synchronize()
        t_fit += time.time() - t0
        t0 = time.time()
        a_dn_h, b_dn_h = ternarize_pair(a_dn, b_dn)
        torch.cuda.synchronize()
        t_tern += time.time() - t0

        y_ref = h_ref @ w_dn.T
        y_base = (h_base - d["mu_h"][e]) @ wh_dn.T + d["down_bias"][e]
        y_ad = (h_ad - d["mu_h"][e]) @ (wh_dn + a_dn_h @ b_dn_h.T).T + d["down_bias"][e]
        out_base = float((y_base - y_ref).norm() / y_ref.norm())
        out_ad = float((y_ad - y_ref).norm() / y_ref.norm())
        rows.append((e, tt.numel(), out_base, out_ad))
        print(f"e{e:3d} n{tt.numel():4d} out base {out_base:.4f} adapter {out_ad:.4f} "
              f"gain {(out_base-out_ad)/max(out_base,1e-9)*100:5.1f}%", flush=True)

    n = len(rows)
    mb = sum(r[2] for r in rows) / n
    ma = sum(r[3] for r in rows) / n
    print(f"\nexperts {n} mean out base {mb:.4f} adapter {ma:.4f} "
          f"rel gain {(mb-ma)/mb*100:.1f}%")
    print(f"fit {t_fit/n:.3f}s/expert pair  ternarize {t_tern/n:.3f}s/expert pair")
    print("median base", sorted(r[2] for r in rows)[n // 2],
          "median adapter", sorted(r[3] for r in rows)[n // 2])


if __name__ == "__main__":
    main()
