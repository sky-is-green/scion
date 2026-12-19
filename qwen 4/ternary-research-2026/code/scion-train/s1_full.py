"""S1 full layer-major calibration + ternary expert conversion.

One BF16 layer resident at a time. Layer 0 uses the token embedding; layer 1
uses the PLE layer with rows gathered from the uncompressed BF16 table; later
layers consume the previous layer's hidden state. Experts are converted with
centered per-layer H (gate/up) and per-expert H from the router's routed tokens
(down), with the centering biases stored so the layer reconstructs the original
function.

`--adapters-only` reuses the same BF16 stack and fits rank-16 ternary adapters
to the rounding error of each expert projection in its real-activation metric.
The base ternary tensors are read from `--in` and the adapted layer files are
written to `--out`.

Spare card only. Smoke: --layers 0,1. Full: --layers 0-39.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
PLE_Q4 = WORK / "models-qwen4/Facet-Qwen4-35B-A4B-table-PLE.gguf"
OUT = WORK / "scion-train-qwen4-2026-12/s1/ternary"
REPO = WORK / "scion/qwen 3.8/moe"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).parent))

from qwen4exp_proxy import _q4_text_config, load_ple_rows_gguf  # noqa: E402
from s1_layer0_bench import ternarize, ternarize_gptq  # noqa: E402
from transformers import AutoTokenizer, Qwen4ExpTextConfig  # noqa: E402
from transformers.masking_utils import (create_causal_mask,  # noqa: E402
                                        create_recurrent_attention_mask)
from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # noqa: E402
    Qwen4ExpTextDecoderLayer, Qwen4ExpTextRotaryEmbedding)


def _st_header(path: Path, key: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    info = hdr[key]
    data_start = 8 + n + int(info["data_offsets"][0])
    return data_start, tuple(info["shape"]), info["dtype"]


def load_bf16_ple_rows(ids: torch.Tensor, model_dir: Path):
    """Gather BF16 PLE rows from the sharded full-precision table on SSD."""
    idx = json.load(open(model_dir / "model.safetensors.index.json"))["weight_map"]

    def key(i: int):
        return (f"model.language_model.layers.1.ple.ple_embedding."
                f"ngram_embedding.shard_{i}.weight")

    first = model_dir / idx[key(0)]
    _, shape0, dtype0 = _st_header(first, key(0))
    if dtype0 != "BF16":
        raise ValueError(f"PLE shard dtype is {dtype0}, expected BF16")
    rows, width = int(shape0[0]), int(shape0[1])
    uniq = torch.unique(ids.long().cpu())
    if int(uniq.max()) >= rows * 128:
        raise IndexError(f"PLE id {int(uniq.max())} outside {rows * 128} rows")
    out = torch.empty((uniq.numel(), width), dtype=torch.bfloat16)
    shard_ids = torch.unique(uniq // rows)
    for s in shard_ids.tolist():
        sel = uniq[(uniq // rows) == s]
        row_idx = (sel - s * rows).numpy()
        path = model_dir / idx[key(s)]
        off, shape, dtype = _st_header(path, key(s))
        if dtype != "BF16":
            raise ValueError(f"{path.name}: {dtype}, expected BF16")
        mm = np.memmap(path, dtype=np.uint16, mode="r", offset=off,
                       shape=(int(shape[0]), int(shape[1])))
        vals = torch.from_numpy(np.asarray(mm[row_idx]).copy()).view(torch.bfloat16)
        pos = torch.searchsorted(uniq, sel)
        out[pos] = vals
        del mm, vals
    return uniq, out


class GatheredBF16PLE(torch.nn.Module):
    """Drop-in for the PLE ngram_embedding, gathering only needed BF16 rows."""

    def __init__(self, model_dir: Path):
        super().__init__()
        self.model_dir = Path(model_dir)
        self.uniq = None
        self.rows = None
        self.remap = None
        self._last_ids = None
        # The HF PLE forward reads .weight.device before calling us; this
        # zero-length buffer is moved by layer.to(device) and is never read.
        self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16))

    def forward(self, ids: torch.Tensor):
        flat = ids.reshape(-1)
        cpu_ids = flat.cpu()
        stale = (self.uniq is None or self._last_ids is None
                 or self._last_ids.shape != cpu_ids.shape
                 or not torch.equal(self._last_ids, cpu_ids))
        if stale:
            self._last_ids = cpu_ids.clone()
            self.uniq, self.rows = load_bf16_ple_rows(flat, self.model_dir)
            self.rows = self.rows.to(ids.device)
            self.remap = torch.searchsorted(self.uniq, cpu_ids).to(ids.device)
        return self.rows[self.remap].reshape(*ids.shape, self.rows.shape[-1]).to(ids.device)


def load_layer_state(layer_idx: int):
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    prefix = f"model.language_model.layers.{layer_idx}."
    state, handles = {}, {}
    for key, shard in idx.items():
        if not key.startswith(prefix):
            continue
        short = key[len(prefix):]
        if "ple.ple_embedding.ngram_embedding.shard_" in short:
            continue  # gathered separately
        if shard not in handles:
            handles[shard] = safe_open(str(BF16 / shard), framework="pt", device="cpu")
        state[short] = handles[shard].get_tensor(key)
    return state


@torch.no_grad()
def fit_rank_adapter(w: torch.Tensor, w_hat: torch.Tensor, h: torch.Tensor,
                     rank: int = 16, damp: float = 1e-4,
                     mode: str = "lowrank"):
    """Rank-R fit of the rounding error in the metric H = L L^T.

    Returns (A, B) with W ~ W_hat + A B^T, fitted as the truncated SVD of
    (W - W_hat) L, then mapped back: A = U S, B = L^-T V.
    """
    e = w - w_hat
    hp = h + damp * h.diagonal().clamp_min(0).mean().clamp_min(1e-12) * torch.eye(
        h.shape[0], device=h.device)
    tri = False
    try:
        l, info = torch.linalg.cholesky_ex(hp)
        tri = int(info) == 0
    except Exception:
        pass
    if not tri:
        lam, q = torch.linalg.eigh(hp)
        lam = lam.clamp_min(1e-6 * float(lam.max()))
        l = (q * lam.sqrt()) @ q.T
    m = e @ l
    if mode == "full":
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        a = u[:, :rank] * s[:rank]
        v = vh[:rank, :].T
    else:
        u, s, v = torch.svd_lowrank(m, q=min(rank + 32, min(m.shape)), niter=6)
        a = u[:, :rank] * s[:rank]
        v = v[:, :rank]
    b = (torch.linalg.solve_triangular(l.T, v, upper=True) if tri
         else torch.linalg.solve(l.T, v))
    return a, b


@torch.no_grad()
def ternarize_rank_pair(a: torch.Tensor, b: torch.Tensor, iters: int = 4):
    """Ternarize A [N,R] and B^T [R,K]; return tensors, scales, and approximants."""
    ta, aa, ca = ternarize(a, iters=iters)
    tb, ab, cb = ternarize(b.T, iters=iters)
    a_hat = aa[:, None] * ca[None, :] * ta.float()
    b_hat = (ab[:, None] * cb[None, :] * tb.float()).T
    return (ta, aa, ca, tb, ab, cb), a_hat, b_hat


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--windows", type=int, default=1,
                    help="independent windows of --tokens each, concatenated for H")
    ap.add_argument("--corpus", default=str(WORK / "corpora/wikitext2-train.txt"))
    ap.add_argument("--base-dir", default=str(OUT))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--adapters-only", action="store_true")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--adapter-svd", default="lowrank", choices=["lowrank", "full"])
    ap.add_argument("--adapter-damp", type=float, default=1e-4)
    args = ap.parse_args()
    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            a, b = part.split("-"); layers += list(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(args.base_dir)
    dev = torch.device("cuda")
    print("layers", layers, "tokens", args.tokens, "device", dev,
          "adapters_only", args.adapters_only, flush=True)

    config = _q4_text_config(BF16)
    # Standalone layers need an explicit attention implementation, otherwise
    # create_causal_mask returns None and the QSA indexer fails on layer 3.
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    tokenizer = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    text = Path(args.corpus).read_text(errors="ignore")[:2000000]
    text_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    need = args.tokens * args.windows
    if text_ids.shape[1] < need:
        raise SystemExit(f"corpus has {text_ids.shape[1]} tokens, need {need}")
    ids_list = [text_ids[:, i * args.tokens:(i + 1) * args.tokens].to(dev)
                for i in range(args.windows)]
    print("ids", tuple(ids_list[0].shape), "windows", len(ids_list), flush=True)

    # Embedding and shared masks/rotary.
    idx = json.load(open(BF16 / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(BF16 / idx["model.language_model.embed_tokens.weight"]),
                   framework="pt", device="cpu") as f:
        emb_w = f.get_tensor("model.language_model.embed_tokens.weight").to(dev)
    hidden_list = [F.embedding(ids_i, emb_w).repeat(1, 1, config.hc_count)
                   for ids_i in ids_list]
    print("hidden", tuple(hidden_list[0].shape), hidden_list[0].dtype, flush=True)

    _prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        rotary = Qwen4ExpTextRotaryEmbedding(config).to(dev)
    finally:
        torch.set_default_dtype(_prev)
    position_ids = torch.arange(args.tokens, device=dev).view(1, 1, -1).expand(4, 1, -1)
    text_pos = position_ids[0]
    dummy = torch.zeros(1, args.tokens, config.hidden_size, device=dev, dtype=torch.bfloat16)
    position_embeddings = rotary(dummy, position_ids[1:])
    mask_kwargs = dict(config=config, inputs_embeds=dummy,
                       attention_mask=torch.ones_like(ids_list[0]), past_key_values=None,
                       position_ids=text_pos, allow_is_causal_skip=False)
    causal = create_causal_mask(**mask_kwargs)
    conv = create_recurrent_attention_mask(**mask_kwargs)
    print("mask types", type(causal).__name__, type(conv).__name__, flush=True)

    totals = {}
    for li in layers:
        t_layer = time.time()
        state = load_layer_state(li)
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device("meta"):
                layer = Qwen4ExpTextDecoderLayer(config, li)
            missing, unexpected = layer.load_state_dict(state, strict=False, assign=True)
            is_ple = getattr(layer, "ple", None) is not None
            if is_ple:
                layer.ple.ple_embedding.ngram_embedding = GatheredBF16PLE(BF16)
            layer = layer.to(dev)
        finally:
            torch.set_default_dtype(_prev)
        print(f"layer {li} type {layer.layer_type} ple {is_ple} "
              f"missing {len(missing)} unexpected {len(unexpected)} load {time.time()-t_layer:.1f}s", flush=True)

        captured = {}
        def hook(module, arguments, kwargs):
            x = arguments[0] if arguments else kwargs.get("hidden_states")
            if x is not None:
                captured["x"] = x.detach()
        handle = layer.mlp.register_forward_pre_hook(hook, with_kwargs=True)
        t0 = time.time()
        x_chunks, out_list = [], []
        for i, h_i in enumerate(hidden_list):
            captured.clear()
            with torch.no_grad():
                y_i = layer(h_i, position_embeddings=position_embeddings,
                            attention_mask=causal, conv_mask=conv,
                            past_key_values=None,
                            ple_input_ids=ids_list[i] if is_ple else None)
            x_chunks.append(captured["x"].reshape(
                -1, captured["x"].shape[-1]).float())
            out_list.append(y_i)
        torch.cuda.synchronize()
        fwd = time.time() - t0
        handle.remove()
        x = torch.cat(x_chunks, 0)
        hidden_list = out_list
        t0 = time.time()
        mu = x.mean(0)
        xc = x - mu
        hx = xc.T @ xc                 # centered input covariance
        torch.cuda.synchronize()
        h_time = time.time() - t0
        print(f"  forward {fwd:.1f}s x={tuple(x.shape)} Hx {h_time:.1f}s "
              f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)

        gu = layer.mlp.experts.gate_up_proj
        dn = layer.mlp.experts.down_proj
        act = layer.mlp.experts.act_fn
        _, _, selected = layer.mlp.gate(x.to(torch.bfloat16))   # [tokens, top_k]

        if args.adapters_only:
            in_path = base_dir / f"layer{li:02d}.pt"
            d = torch.load(in_path, map_location="cpu")
            mu_x = d["mu_x"].to(dev)
            xc = x - mu_x
            gu_t = d["gate_up_t"].to(dev)
            gu_a = d["gate_up_a"].to(dev)
            gu_c = d["gate_up_c"].to(dev)
            dn_t = d["down_t"].to(dev)
            dn_a = d["down_a"].to(dev)
            dn_c = d["down_c"].to(dev)
            gu_bias = d["gate_up_bias"].to(dev)
            dn_bias = d["down_bias"].to(dev)
            mu_h = d["mu_h"].to(dev)
            E, n_gu, k_gu = gu.shape
            n_dn, k_dn = dn.shape[1], dn.shape[2]
            r = args.rank
            gu_ad_a_t = torch.empty((E, n_gu, r), dtype=torch.int8)
            gu_ad_a_a = torch.empty((E, n_gu), dtype=torch.float32)
            gu_ad_a_c = torch.empty((E, r), dtype=torch.float32)
            gu_ad_b_t = torch.empty((E, r, k_gu), dtype=torch.int8)
            gu_ad_b_a = torch.empty((E, r), dtype=torch.float32)
            gu_ad_b_c = torch.empty((E, k_gu), dtype=torch.float32)
            dn_ad_a_t = torch.empty((E, n_dn, r), dtype=torch.int8)
            dn_ad_a_a = torch.empty((E, n_dn), dtype=torch.float32)
            dn_ad_a_c = torch.empty((E, r), dtype=torch.float32)
            dn_ad_b_t = torch.empty((E, r, k_dn), dtype=torch.int8)
            dn_ad_b_a = torch.empty((E, r), dtype=torch.float32)
            dn_ad_b_c = torch.empty((E, k_dn), dtype=torch.float32)
            gains, low = [], 0
            t0 = time.time()
            for e in range(E):
                tok = torch.nonzero((selected == e).any(-1), as_tuple=False).flatten()
                ntok = tok.numel()
                if ntok >= 16:
                    xe = xc[tok]
                    h_gu = xe.T @ xe
                else:
                    xe = xc[tok]
                    h_gu = hx
                w_gu = gu[e].float()
                wh_gu = gu_a[e][:, None] * gu_c[e][None, :] * gu_t[e].float()
                a_gu, b_gu = fit_rank_adapter(
                    w_gu, wh_gu, h_gu, rank=r, damp=args.adapter_damp,
                    mode=args.adapter_svd)
                (ta, aa, ca, tb, ab, cb), a_gu_h, b_gu_h = ternarize_rank_pair(
                    a_gu, b_gu)
                gu_ad_a_t[e] = ta.cpu(); gu_ad_a_a[e] = aa.cpu(); gu_ad_a_c[e] = ca.cpu()
                gu_ad_b_t[e] = tb.cpu(); gu_ad_b_a[e] = ab.cpu(); gu_ad_b_c[e] = cb.cpu()

                if ntok >= 1:
                    cur = x[tok].to(torch.bfloat16)
                    gate, up = torch.chunk(F.linear(cur, gu[e]), 2, dim=-1)
                    h_all = act(gate.float()) * up.float()
                else:
                    h_all = None
                if ntok >= 4 and h_all is not None:
                    hc = h_all - mu_h[e]
                    h_dn = hc.T @ hc
                else:
                    h_dn = torch.eye(k_dn, device=dev)
                w_dn = dn[e].float()
                wh_dn = dn_a[e][:, None] * dn_c[e][None, :] * dn_t[e].float()
                a_dn, b_dn = fit_rank_adapter(
                    w_dn, wh_dn, h_dn, rank=r, damp=args.adapter_damp,
                    mode=args.adapter_svd)
                (ta, aa, ca, tb, ab, cb), a_dn_h, b_dn_h = ternarize_rank_pair(
                    a_dn, b_dn)
                dn_ad_a_t[e] = ta.cpu(); dn_ad_a_a[e] = aa.cpu(); dn_ad_a_c[e] = ca.cpu()
                dn_ad_b_t[e] = tb.cpu(); dn_ad_b_a[e] = ab.cpu(); dn_ad_b_c[e] = cb.cpu()

                if ntok < 16:
                    low += 1
                    continue
                z_base = xe @ wh_gu.T + gu_bias[e]
                gb, ub = z_base.chunk(2, -1)
                h_base = F.silu(gb) * ub
                z_ad = xe @ (wh_gu + a_gu_h @ b_gu_h.T).T + gu_bias[e]
                ga, ua = z_ad.chunk(2, -1)
                h_ad = F.silu(ga) * ua
                y_ref = h_all @ w_dn.T
                y_base = (h_base - mu_h[e]) @ wh_dn.T + dn_bias[e]
                y_ad = (h_ad - mu_h[e]) @ (wh_dn + a_dn_h @ b_dn_h.T).T + dn_bias[e]
                base_err = float((y_base - y_ref).norm() / y_ref.norm().clamp_min(1e-12))
                ad_err = float((y_ad - y_ref).norm() / y_ref.norm().clamp_min(1e-12))
                gains.append((e, ntok, base_err, ad_err))
                if e % 32 == 31:
                    print(f"  adapter e{e} base {base_err:.4f} -> {ad_err:.4f}",
                          flush=True)
            torch.cuda.synchronize()
            ad_s = time.time() - t0
            out_path = out_dir / f"layer{li:02d}.pt"
            d.update({
                "gu_ad_a_t": gu_ad_a_t, "gu_ad_a_a": gu_ad_a_a, "gu_ad_a_c": gu_ad_a_c,
                "gu_ad_b_t": gu_ad_b_t, "gu_ad_b_a": gu_ad_b_a, "gu_ad_b_c": gu_ad_b_c,
                "dn_ad_a_t": dn_ad_a_t, "dn_ad_a_a": dn_ad_a_a, "dn_ad_a_c": dn_ad_a_c,
                "dn_ad_b_t": dn_ad_b_t, "dn_ad_b_a": dn_ad_b_a, "dn_ad_b_c": dn_ad_b_c,
                "adapter_rank": r, "adapter_svd": args.adapter_svd,
            })
            torch.save(d, out_path)
            if gains:
                mb = sum(g[2] for g in gains) / len(gains)
                ma = sum(g[3] for g in gains) / len(gains)
                print(f"  adapters {ad_s:.1f}s low-token {low} "
                      f"out {mb:.4f} -> {ma:.4f} "
                      f"({(mb-ma)/mb*100:.1f}% gain) -> {out_path.name} "
                      f"{out_path.stat().st_size/1e9:.2f} GB", flush=True)
            totals[li] = {"adapter": ad_s, "low": low,
                          "n_eval": len(gains)}
            del d, gu_t, gu_a, gu_c, dn_t, dn_a, dn_c, gu_bias, dn_bias, mu_h
            del gu_ad_a_t, gu_ad_a_a, gu_ad_a_c, gu_ad_b_t, gu_ad_b_a, gu_ad_b_c
            del dn_ad_a_t, dn_ad_a_a, dn_ad_a_c, dn_ad_b_t, dn_ad_b_a, dn_ad_b_c
            del layer, state, gu, dn
            torch.cuda.empty_cache()
            continue

        t0 = time.time()
        gu_t = torch.empty(gu.shape, dtype=torch.int8)
        gu_a = torch.empty(gu.shape[0], gu.shape[1])
        gu_c = torch.empty(gu.shape[0], gu.shape[2])
        # Centering bias: mu_x @ W_gate_up^T, per expert.
        gu_bias = torch.einsum("k,njk->nj", mu.to(gu.device, dtype=gu.dtype), gu).float().cpu()
        for start in range(0, gu.shape[0], 64):
            end = min(start + 64, gu.shape[0])
            w = gu[start:end].reshape(-1, gu.shape[-1]).to(dtype=torch.float32)
            t, a, c = ternarize(w)
            t, a, c = ternarize_gptq(w, hx, a, c)
            gu_t[start:end] = t.reshape(end - start, gu.shape[1], gu.shape[2]).cpu()
            gu_a[start:end] = a.reshape(end - start, gu.shape[1]).cpu()
            gu_c[start:end] = c.cpu()
            del w, t, a, c
            torch.cuda.empty_cache()

        # Down: per-expert H from the tokens routed to that expert.
        dn_t = torch.empty(dn.shape, dtype=torch.int8)
        dn_a = torch.empty(dn.shape[0], dn.shape[1])
        dn_c = torch.empty(dn.shape[0], dn.shape[2])
        dn_bias = torch.empty(dn.shape[0], dn.shape[1])
        mu_h_all = torch.empty(dn.shape[0], dn.shape[2])
        for e in range(dn.shape[0]):
            tok = torch.nonzero((selected == e).any(-1), as_tuple=False).flatten()
            if tok.numel() >= 4:
                cur = x[tok].to(torch.bfloat16)
                gate, up = torch.chunk(F.linear(cur, gu[e]), 2, dim=-1)
                h = (act(gate.float()) * up.float())
                mu_h = h.mean(0)
                hc = h - mu_h
                hd_e = hc.T @ hc
                dn_bias[e] = (mu_h.to(dn.device) @ dn[e].float().T).cpu()
            else:
                mu_h = torch.zeros(dn.shape[2], device=dev)
                hd_e = torch.eye(dn.shape[2], device=dev)
                dn_bias[e].zero_()
            mu_h_all[e] = mu_h.cpu()
            w = dn[e].to(dtype=torch.float32)
            t, a, c = ternarize(w)
            t, a, c = ternarize_gptq(w, hd_e, a, c)
            dn_t[e] = t.cpu()
            dn_a[e] = a.cpu()
            dn_c[e] = c.cpu()
            del w, t, a, c
        torch.cuda.synchronize()
        conv_s = time.time() - t0
        path = out_dir / f"layer{li:02d}.pt"
        torch.save({"layer": li, "gate_up_t": gu_t, "gate_up_a": gu_a, "gate_up_c": gu_c,
                    "gate_up_bias": gu_bias,
                    "down_t": dn_t, "down_a": dn_a, "down_c": dn_c,
                    "down_bias": dn_bias, "mu_h": mu_h_all,
                    "mu_x": mu.cpu(), "hx_diag": torch.diagonal(hx).cpu()}, path)
        print(f"  convert {conv_s:.1f}s -> {path.name} {path.stat().st_size/1e9:.2f} GB", flush=True)
        totals[li] = {"forward": fwd, "convert": conv_s, "load": time.time() - t_layer - fwd - conv_s}
        del layer, state, gu, dn
        torch.cuda.empty_cache()

    print("\nSUMMARY", flush=True)
    for li, v in totals.items():
        print(li, v, flush=True)


if __name__ == "__main__":
    main()
