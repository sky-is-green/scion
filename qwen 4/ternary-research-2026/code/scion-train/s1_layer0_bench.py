"""S1 benchmark: one BF16 layer, real activations, 256-expert ternary GPTQ.

Spare card only. This measures the layer-major conversion cost before we build
the full 40-layer path. It is a benchmark, not a model build.

Usage:
  HIP_VISIBLE_DEVICES=1 python s1_layer0_bench.py --tokens 8192 --experts 64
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
sys.path.insert(0, str(REPO))

from qwen4exp_proxy import load_prefix, text_layers  # noqa: E402


# ---------------------------------------------------------------- ternary GPTQ
# Same method as E19, written for a GPU tensor. Apache-2.0 probe code.

@torch.no_grad()
def row_grid(w: torch.Tensor, iters: int = 1):
    grid = torch.linspace(0.3, 2.0, 35, device=w.device)
    m = w.abs().mean(1, keepdim=True).clamp_min(1e-12)
    best_err = torch.full((w.shape[0], 1), float("inf"), device=w.device)
    best_s = m.clone()
    for g in grid.tolist():
        t = (w / (g * m)).round().clamp_(-1, 1)
        nt = (t * t).sum(1, keepdim=True).clamp_min(1)
        a = (w * t).sum(1, keepdim=True) / nt
        err = (w * w).sum(1, keepdim=True) - a * a * nt
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, g * m, best_s)
    t = (w / best_s).round().clamp_(-1, 1)
    a = ((w * t).sum(1, keepdim=True) /
         (t * t).sum(1, keepdim=True).clamp_min(1)).clamp_min(1e-12)
    return a.squeeze(1), t


@torch.no_grad()
def ternarize(w: torch.Tensor, iters: int = 4):
    a, t = row_grid(w)
    c = torch.ones(w.shape[1], device=w.device)
    for _ in range(iters):
        num = (w * t * a[:, None]).sum(0)
        den = (t * t * (a * a)[:, None]).sum(0)
        c = torch.where(den > 0, num / den.clamp_min(1e-30), c).clamp_min(1e-3)
        c = c / c.mean().clamp_min(1e-12)
        a, t = row_grid(w / c[None, :])
    return t.to(torch.int8), a, c


@torch.no_grad()
def ternarize_gptq(w: torch.Tensor, h: torch.Tensor, a: torch.Tensor,
                   c: torch.Tensor, block: int = 128, damp: float = 0.01,
                   act_order: bool = True, refits: int = 2):
    n, k = w.shape
    wc = w / c[None, :]
    hc = h.to(w.device) * c[:, None] * c[None, :]
    dead = torch.diagonal(hc) <= 0
    hc[dead, dead] = 1.0
    wc[:, dead] = 0.0
    hc = hc + damp * torch.diagonal(hc).mean() * torch.eye(k, device=w.device)
    perm = (torch.argsort(torch.diagonal(hc), descending=True)
            if act_order else torch.arange(k, device=w.device))
    inv = torch.argsort(perm)
    wp, hp = wc[:, perm], hc[perm][:, perm]
    l = torch.linalg.cholesky(hp)
    hinv = torch.cholesky_inverse(l)
    u = torch.linalg.cholesky(hinv, upper=True)
    del l, hinv

    t = torch.zeros(n, k, device=w.device)
    for _ in range(refits):
        q = wp.clone()
        t.zero_()
        for i1 in range(0, k, block):
            i2 = min(i1 + block, k)
            wb = q[:, i1:i2].clone()
            ub = u[i1:i2, i1:i2]
            e = torch.zeros_like(wb)
            for j in range(i2 - i1):
                wij = wb[:, j]
                tj = (wij / a).round().clamp_(-1, 1)
                t[:, i1 + j] = tj
                ej = (wij - a * tj) / ub[j, j]
                wb[:, j:] -= ej[:, None] * ub[j, j:][None, :]
                e[:, j] = ej
            q[:, i2:] -= e @ u[i1:i2, i2:]
        th = t @ hp
        a = ((wp @ hp) * t).sum(1) / (th * t).sum(1).clamp_min(1e-30)
        a = torch.where(a > 0, a, torch.full_like(a, 1e-3))
    return t[:, inv].to(torch.int8), a, c


# ---------------------------------------------------------------- model loader

def add_missing_mixer(model, missing):
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    state = {}
    handles = {}
    for key in missing:
        full = f"model.language_model.{key}"
        if full not in idx:
            print("  missing still absent:", full)
            continue
        sh = idx[full]
        if sh not in handles:
            handles[sh] = safe_open(str(BF16 / sh), framework="pt", device="cpu")
        state[key] = handles[sh].get_tensor(full)
    if state:
        model.load_state_dict(state, strict=False)
        print("  patched mixer keys:", list(state))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--corpus", default=str(WORK / "corpora/wikitext2-train.txt"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = torch.device(args.device)
    print("device", dev, "spare only; tokens", args.tokens, "experts", args.experts, flush=True)

    t0 = time.time()
    model, missing, unexpected = load_prefix(1, device="cpu", model_dir=str(BF16))
    print(f"prefix load {time.time()-t0:.1f}s; missing {len(missing)} unexpected {len(unexpected)}")
    add_missing_mixer(model, missing)
    model.to(dev)
    model.eval()
    layers = text_layers(model)
    layer = layers[0]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    text = Path(args.corpus).read_text(errors="ignore")[:200000]
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :args.tokens].to(dev)
    print("ids", tuple(ids.shape), flush=True)

    captured = {}

    def hook(module, arguments, kwargs):
        x = arguments[0] if arguments else kwargs.get("hidden_states")
        if x is not None:
            captured["x"] = x.detach()

    handle = layer.mlp.register_forward_pre_hook(hook, with_kwargs=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    torch.cuda.synchronize()
    fwd_s = time.time() - t0
    handle.remove()
    x = captured["x"].reshape(-1, captured["x"].shape[-1]).float()
    print(f"forward {fwd_s:.1f}s; mlp input {tuple(x.shape)}; "
          f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

    t0 = time.time()
    hx = x.T @ x
    mu_x = x.mean(0)
    torch.cuda.synchronize()
    print(f"Hx {time.time()-t0:.1f}s", flush=True)

    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    key_gu = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    key_dn = "model.language_model.layers.0.mlp.experts.down_proj"
    with safe_open(str(BF16 / idx[key_gu]), framework="pt", device="cpu") as f:
        gu = f.get_tensor(key_gu)
    with safe_open(str(BF16 / idx[key_dn]), framework="pt", device="cpu") as f:
        dn = f.get_tensor(key_dn)
    print("experts", tuple(gu.shape), tuple(dn.shape), flush=True)

    # Gate/up: [256, 1024, 2048] -> chunks of experts.
    n_exp = args.experts
    gu_time = 0.0
    for start in range(0, n_exp, args.chunk):
        end = min(start + args.chunk, n_exp)
        w = gu[start:end].reshape(-1, gu.shape[-1]).to(dev, dtype=torch.float32)
        t0 = time.time()
        t, a, c = ternarize(w)
        t, a, c = ternarize_gptq(w, hx, a, c)
        torch.cuda.synchronize()
        gu_time += time.time() - t0
        print(f"  gate/up {start}:{end} {time.time()-t0:.1f}s; "
              f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        del w, t, a, c
        torch.cuda.empty_cache()

    # Down: [256, 2048, 512] -> chunks of experts.
    dn_time = 0.0
    hd = torch.eye(dn.shape[-1], device=dev)  # speed benchmark; real Hd later
    for start in range(0, n_exp, args.chunk):
        end = min(start + args.chunk, n_exp)
        w = dn[start:end].reshape(-1, dn.shape[-1]).to(dev, dtype=torch.float32)
        t0 = time.time()
        t, a, c = ternarize(w)
        t, a, c = ternarize_gptq(w, hd, a, c)
        torch.cuda.synchronize()
        dn_time += time.time() - t0
        print(f"  down {start}:{end} {time.time()-t0:.1f}s; "
              f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        del w, t, a, c
        torch.cuda.empty_cache()

    total = gu_time + dn_time
    print(f"\nSUMMARY experts={n_exp} gate_up={gu_time:.1f}s down={dn_time:.1f}s "
          f"total={total:.1f}s; extrapolate 256: {total*256/max(n_exp,1)/60:.1f} min/layer",
          flush=True)


if __name__ == "__main__":
    main()
