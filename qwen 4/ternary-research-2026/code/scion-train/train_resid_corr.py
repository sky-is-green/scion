"""Residual-stream corrections on the Qwen4 ternary fold model.

Ports the proven Scion Qwen3.8 / FlashNext correction recipe to Qwen4:
  - zero-init low-rank CorrectionBranches on the attention output projection
    (GDN linear_attn.out_proj and full-attention self_attn.o_proj) and on the
    MoE block output (layer.mlp) -- residual-stream placement, not inside
    the experts;
  - trainable additive router delta per MoE layer (fp32 master);
  - base = packed centered ternary + EOS adapters + distill-b10 checkpoint
    (scales, norms, attention LoRA merged), all frozen;
  - loss = CE + KL(top-64 teacher) over the mixed reasoning/wiki corpus and
    the hard2 reasoning traces (teacher top-64 caches).

Saves branch/router state to s1/resid-corr-*/ckpt.pt. One spare card only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn as nn
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
S1 = WORK / "scion-train-qwen4-2026-12/s1"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from torch.utils.checkpoint import checkpoint  # noqa: E402
from diag_freerun import build_model  # noqa: E402
from train_distill_e2e import (  # noqa: E402
    TrainableFoldExperts, seq_loss, PACKED, BF16, TOPKDIR)
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SEQS_MIXED = S1 / "reasoning-cache-seqs-mixed.json"
SEQS_HARD2 = S1 / "reasoning-cache-seqs-hard2.json"
TOPK_HARD2 = S1 / "teacher-topk-hard2"
CKPT_DISTILL = S1 / "distill-ckpt.pt"


# ---------------------------------------------------------------- modules

class CorrectionBranch(nn.Module):
    """Low-rank residual branch, zero-init on the output side (fp32 master)."""

    def __init__(self, in_dim: int, out_dim: int, rank: int):
        super().__init__()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(F.linear(x.float(), self.down.weight), self.up.weight)
        return y.to(x.dtype)


class ProjWithCorrection(nn.Module):
    """Wraps an attention out-projection with a residual branch."""

    def __init__(self, proj: nn.Linear, rank: int):
        super().__init__()
        self.proj = proj
        self.branch = CorrectionBranch(proj.in_features, proj.out_features, rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) + self.branch(x)


class MoEWithCorrection(nn.Module):
    """Wraps the MoE block with a residual branch on its input stream."""

    def __init__(self, mlp: nn.Module, hidden: int, rank: int):
        super().__init__()
        self.mlp = mlp
        self.branch = CorrectionBranch(hidden, hidden, rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x) + self.branch(x)


def _build_lut_f32() -> torch.Tensor:
    vals = []
    for v in range(256):
        x = v
        ds = []
        for _ in range(5):
            ds.append(x % 3 - 1)
            x //= 3
        vals.append(ds[::-1])
    return torch.tensor(vals, dtype=torch.float32)


_LUT_F32 = _build_lut_f32()
_LUT_BF16 = _LUT_F32.to(torch.bfloat16)


class FastFoldExperts(TrainableFoldExperts):
    """Batched fast path for the frozen packed ternary experts.

    Same math as TrainableFoldExperts (centered fold terms + row/col scales).
    Assignments are padded per expert and evaluated with bf16 torch.bmm in
    64-expert chunks; each chunk is wrapped in a non-reentrant checkpoint so
    only one chunk's unpacked weights live in memory at a time (forward and
    backward). Layers with packed adapters (layer 39) use the exact
    per-expert float32 path.
    """

    def __init__(self, d, config, dev):
        super().__init__(d, config, dev)
        self.register_buffer("_lut", _LUT_BF16.to(dev), persistent=False)

    @staticmethod
    def _unpack_chunk(lut, pack, n, shape):
        c = pack.shape[0]
        d = lut[pack.long()].reshape(c, -1)[:, :n]
        return d.reshape(c, *shape)

    def _chunk_math(self, x_c, lut, gu_pack, gu_n, gu_shape, gu_col, gu_row, gu_fold,
                    dn_pack, dn_n, dn_shape, dn_col, dn_row, dn_fold, mu_x, mu_x_sq,
                    mu_h, mu_h_sq):
        gu = self._unpack_chunk(lut, gu_pack, gu_n, gu_shape)     # [C, 1024, 2048] bf16
        z = torch.bmm(x_c * gu_col.to(torch.bfloat16)[:, None, :],
                      gu.transpose(1, 2)).float()
        z = z * gu_row[:, None, :]
        if gu_fold is not None:
            dot = (x_c.float() * mu_x).sum(-1, keepdim=True) / mu_x_sq
            z = z + dot * gu_fold[:, None, :]
        gate, up = z.chunk(2, -1)
        h = (self.act_fn(gate) * up).to(torch.bfloat16)
        dn = self._unpack_chunk(lut, dn_pack, dn_n, dn_shape)     # [C, 2048, 512] bf16
        y = torch.bmm(h * dn_col.to(torch.bfloat16)[:, None, :],
                      dn.transpose(1, 2)).float()
        y = y * dn_row[:, None, :]
        if dn_fold is not None:
            dd = (h.float() * mu_h[:, None, :]).sum(-1, keepdim=True) / mu_h_sq[:, None, None]
            y = y + dd * dn_fold[:, None, :]
        return y

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if self.has_ad:
            return super().forward(hidden_states, top_k_index, top_k_weights)
        T, H = hidden_states.shape
        dev = hidden_states.device
        K = top_k_index.shape[1]
        G = self.num_experts
        idx = top_k_index.reshape(-1)                       # [M]
        counts = torch.bincount(idx, minlength=G)
        max_n = int(counts.max().item())
        offs = torch.zeros(G + 1, dtype=torch.long, device=dev)
        offs[1:] = counts.cumsum(0)
        order = torch.argsort(idx, stable=True)
        e_sorted = idx[order]
        tok_rep = torch.arange(T, device=dev).repeat_interleave(K)
        tok_sorted = tok_rep[order]
        w_sorted = top_k_weights.reshape(-1)[order].float()
        starts = offs[:-1][e_sorted]
        rank = torch.arange(idx.numel(), device=dev) - starts
        slot = e_sorted * max_n + rank
        tok_pad = torch.full((G * max_n,), T, dtype=torch.long, device=dev)
        tok_pad[slot] = tok_sorted
        w_pad = torch.zeros((G * max_n,), dtype=torch.float32, device=dev)
        w_pad[slot] = w_sorted
        x_ext = torch.cat([hidden_states, torch.zeros(1, H, device=dev, dtype=hidden_states.dtype)], 0)

        gu_fold = self.gu_fold_v if hasattr(self, "gu_fold_v") else None
        dn_fold = self.dn_fold_v if hasattr(self, "dn_fold_v") else None
        final_ext = torch.zeros((T + 1, H), dtype=torch.float32, device=dev)
        C = 64
        for e0 in range(0, G, C):
            e1 = min(e0 + C, G)
            Cc = e1 - e0
            tp = tok_pad[e0 * max_n:e1 * max_n]
            x_c = x_ext[tp].view(Cc, max_n, H)
            y_c = checkpoint(
                self._chunk_math, x_c, self._lut,
                self.gu_pack[e0:e1], int(self.gu_n), tuple(self.gu_shape),
                self.gu_col[e0:e1], self.gu_row[e0:e1],
                None if gu_fold is None else gu_fold[e0:e1],
                self.dn_pack[e0:e1], int(self.dn_n), tuple(self.dn_shape),
                self.dn_col[e0:e1], self.dn_row[e0:e1],
                None if dn_fold is None else dn_fold[e0:e1],
                self.mu_x, self.mu_x_sq,
                self.mu_h[e0:e1], self.mu_h_sq[e0:e1],
                use_reentrant=False)
            wp = w_pad[e0 * max_n:e1 * max_n].view(Cc, max_n, 1)
            final_ext.index_add_(0, tp, (y_c * wp).reshape(-1, H))
        return final_ext[:T].to(hidden_states.dtype)


class DeltaRouter(nn.Module):
    """Top-k router with a trainable fp32 additive delta on its gate weight.

    At delta=0 the logits equal the base router logits (bf16 F.linear upcast),
    so the arm starts identical to the frozen base router.
    """

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.delta = nn.Parameter(torch.zeros_like(base.weight, dtype=torch.float32))
        self.top_k = base.top_k
        self.num_experts = base.num_experts
        self.norm_topk_prob = base.norm_topk_prob
        self.hidden_dim = base.hidden_dim

    def forward(self, hidden_states):
        h = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(h, self.base.weight).float()
        router_logits = router_logits + h.float() @ self.delta.t()
        router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)
        top_value, top_index = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_value = top_value / top_value.sum(dim=-1, keepdim=True)
        top_value = top_value.to(router_logits.dtype)
        return router_logits, top_value, top_index


# ---------------------------------------------------------------- setup

def apply_distill_ckpt(model, ck) -> None:
    """Apply distill-b10 (scales, norms, attention LoRA) to the packed model."""
    n_sc = 0
    for li, layer in enumerate(model.layers):
        ex = layer.mlp.experts
        sc = ck["scales"].get(li)
        if sc is None:
            continue
        with torch.no_grad():
            for tag, key in (("gu_row", "gu_row"), ("gu_col", "gu_col"),
                             ("dn_row", "dn_row"), ("dn_col", "dn_col")):
                getattr(ex, tag).copy_(sc[key].to(getattr(ex, tag).device, getattr(ex, tag).dtype))
        n_sc += 1
    n_norm = 0
    for name, mod in model.named_modules():
        if mod.__class__.__name__ in ("Qwen4ExpTextRMSNorm", "Qwen4ExpTextRMSNormGated"):
            for pn, prm in mod.named_parameters(recurse=False):
                key = f"{name}.{pn}"
                if key in ck["norms"]:
                    with torch.no_grad():
                        prm.copy_(ck["norms"][key].to(prm.device, prm.dtype))
                    n_norm += 1
    n_lora = 0
    for key, lora in ck["lora"].items():
        parts = key.split(".")          # layers.{li}.self_attn.{proj}
        li, proj = int(parts[1]), parts[3]
        mod = getattr(model.layers[li].self_attn, proj)
        with torch.no_grad():
            w = mod.weight.detach().float()
            ba = (lora["B"].to(w.device).float() @ lora["A"].to(w.device).float())
            merged = w + ba * float(lora.get("alpha_over_r", 1.0))
            mod.weight.copy_(merged.to(mod.weight.dtype))
        n_lora += 1
    print(f"distill ckpt: scales {n_sc}/40, norms {n_norm}/{len(ck['norms'])}, "
          f"lora {n_lora}/{len(ck['lora'])}", flush=True)


def attach_corrections(model, rank: int, use_router: bool) -> tuple[list, list]:
    branch_params, router_params = [], []
    for li, layer in enumerate(model.layers):
        if hasattr(layer, "linear_attn"):
            proj = layer.linear_attn.out_proj
            wrap = ProjWithCorrection(proj, rank).to(proj.weight.device)
            layer.linear_attn.out_proj = wrap
            branch_params += list(wrap.branch.parameters())
        else:
            proj = layer.self_attn.o_proj
            wrap = ProjWithCorrection(proj, rank).to(proj.weight.device)
            layer.self_attn.o_proj = wrap
            branch_params += list(wrap.branch.parameters())
        m = MoEWithCorrection(layer.mlp, model.config.hidden_size, rank).to(model.device)
        layer.mlp = m
        branch_params += list(m.branch.parameters())
        if use_router:
            inner = layer.mlp.mlp
            r = DeltaRouter(inner.gate).to(model.device)
            inner.gate = r
            router_params.append(r.delta)
    return branch_params, router_params


def save_branches(model, path: Path, meta: dict) -> None:
    ck = {"branches": {}, "routers": {}, "meta": meta}
    for li, layer in enumerate(model.layers):
        if hasattr(layer, "linear_attn"):
            b = layer.linear_attn.out_proj.branch
        else:
            b = layer.self_attn.o_proj.branch
        ck["branches"][f"layers.{li}.attn"] = {
            "down": b.down.weight.detach().cpu(), "up": b.up.weight.detach().cpu()}
        mb = layer.mlp.branch
        ck["branches"][f"layers.{li}.moe"] = {
            "down": mb.down.weight.detach().cpu(), "up": mb.up.weight.detach().cpu()}
        if isinstance(layer.mlp.mlp.gate, DeltaRouter):
            ck["routers"][f"layers.{li}"] = layer.mlp.mlp.gate.delta.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)
    print(f"saved {path}", flush=True)


def load_branches(model, path: Path) -> None:
    ck = torch.load(path, map_location="cpu")
    br = ck["branches"]
    for li, layer in enumerate(model.layers):
        if hasattr(layer, "linear_attn"):
            b = layer.linear_attn.out_proj.branch
        else:
            b = layer.self_attn.o_proj.branch
        for tag in ("attn", "moe"):
            src = br[f"layers.{li}.{tag}"]
            tgt = b if tag == "attn" else layer.mlp.branch
            with torch.no_grad():
                tgt.down.weight.copy_(src["down"].to(tgt.down.weight.device, tgt.down.weight.dtype))
                tgt.up.weight.copy_(src["up"].to(tgt.up.weight.device, tgt.up.weight.dtype))
        rk = f"layers.{li}"
        if rk in ck.get("routers", {}) and isinstance(layer.mlp.mlp.gate, DeltaRouter):
            with torch.no_grad():
                layer.mlp.mlp.gate.delta.copy_(ck["routers"][rk].to(layer.mlp.mlp.gate.delta.device))
    print(f"loaded branches from {path}", flush=True)


# ---------------------------------------------------------------- data

def prepare_windows(seqs, topk_dir, split, window):
    out = []
    for si, s in enumerate(seqs):
        if s["split"] != split:
            continue
        tk = torch.load(Path(topk_dir) / f"seq{si:03d}.pt", map_location="cpu")
        ids = s["ids"]
        for w0 in range(0, len(ids), window):
            seg = ids[w0:w0 + window]
            if len(seg) < 2:
                continue
            out.append({"seg": seg,
                        "tk_ids": tk["topk_ids"][w0:w0 + window],
                        "tk_lp": tk["topk_lp"][w0:w0 + window],
                        "seq": si})
    return out


def eval_corpus(model, seqs, topk_dir, split, limit, dev, window):
    sel = [(si, s) for si, s in enumerate(seqs) if s["split"] == split]
    if limit:
        sel = sel[:limit]
    model.eval()
    ces, kls = [], []
    with torch.no_grad():
        for si, s in sel:
            tk = torch.load(Path(topk_dir) / f"seq{si:03d}.pt", map_location="cpu")
            ids = s["ids"]
            ce_s = kl_s = 0.0
            n = 0
            for w0 in range(0, len(ids), window):
                seg = ids[w0:w0 + window]
                if len(seg) < 2:
                    continue
                ce, kl = seq_loss(model, seg, tk["topk_ids"][w0:w0 + window],
                                  tk["topk_lp"][w0:w0 + window], dev)
                w = len(seg) - 1
                ce_s += float(ce) * w
                kl_s += float(kl) * w
                n += w
            ces.append(ce_s / n)
            kls.append(kl_s / n)
    model.train()
    return sum(ces) / len(ces), sum(kls) / len(kls)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--lr-branch", type=float, default=1e-3)
    ap.add_argument("--lr-router", type=float, default=1e-4)
    ap.add_argument("--lr-half-at", type=int, default=0,
                    help="halve the LR once at this (local, resumed-run) step")
    ap.add_argument("--no-router", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="use FastFoldExperts (batched padded bmm + bf16) instead of the per-expert loop")
    ap.add_argument("--no-grad-ckpt", action="store_true",
                    help="disable gradient checkpointing (faster, more activation memory)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-n", type=int, default=8)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--out", default=str(S1 / "resid-corr-r64" / "ckpt.pt"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--init-ckpt", default=str(CKPT_DISTILL))
    ap.add_argument("--no-distill-init", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 8
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)

    model = build_model(str(PACKED), True, dev, config)
    ex_cls = FastFoldExperts if args.fast else TrainableFoldExperts
    for li, layer in enumerate(model.layers):
        d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
        ex = ex_cls(d, config, dev)
        del d
        layer.mlp.experts = ex
    model.requires_grad_(False)

    if args.init_ckpt and not args.no_distill_init:
        ck = torch.load(args.init_ckpt, map_location="cpu")
        apply_distill_ckpt(model, ck)
        del ck

    branch_params, router_params = attach_corrections(model, args.rank, not args.no_router)
    if args.resume:
        load_branches(model, Path(args.resume))
    n_br = sum(p.numel() for p in branch_params)
    n_rt = sum(p.numel() for p in router_params)
    print(f"rank {args.rank} branch params {n_br/1e6:.1f}M router params {n_rt/1e6:.1f}M "
          f"window {args.window}", flush=True)
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    mixed = json.load(open(SEQS_MIXED))
    hard2 = json.load(open(SEQS_HARD2))
    win_mixed = prepare_windows(mixed, TOPKDIR, "train", args.window)
    win_hard2 = prepare_windows(hard2, TOPK_HARD2, "train", args.window)
    windows = win_mixed + win_hard2
    if args.max_windows:
        windows = windows[:args.max_windows]
    print(f"train windows: mixed {len(win_mixed)} hard2 {len(win_hard2)} total {len(windows)}", flush=True)

    def full_eval(tag):
        em_ce, em_kl = eval_corpus(model, mixed, TOPKDIR, "heldout", args.eval_n, dev, args.window)
        eh_ce, eh_kl = eval_corpus(model, hard2, TOPK_HARD2, "heldout", args.eval_n, dev, args.window)
        print(f"EVAL {tag}: mixed CE {em_ce:.4f} KL {em_kl:.4f} | "
              f"hard2 CE {eh_ce:.4f} KL {eh_kl:.4f}", flush=True)
        return {"mixed_ce": em_ce, "mixed_kl": em_kl, "hard2_ce": eh_ce, "hard2_kl": eh_kl}

    param_groups = [{"params": branch_params, "lr": args.lr_branch}]
    if router_params:
        param_groups.append({"params": router_params, "lr": args.lr_router})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    all_params = branch_params + router_params

    history = []
    if not args.resume:
        h0 = full_eval("initial")
        history.append({"step": 0, **h0})

    out = Path(args.out)
    hist_path = out.parent / "history.json"
    rng = random.Random(args.seed)
    step = 0
    t0 = time.time()
    best = float("inf")
    for ep in range(args.epochs):
        order = windows[:]
        rng.shuffle(order)
        tot_ce = tot_kl = 0.0
        n = 0
        for w in order:
            ce, kl = seq_loss(model, w["seg"], w["tk_ids"], w["tk_lp"], dev)
            loss = ce + args.kl_weight * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            tot_ce += float(ce.detach())
            tot_kl += float(kl.detach())
            n += 1
            step += 1
            if args.lr_half_at and step == args.lr_half_at:
                for g in opt.param_groups:
                    g["lr"] *= 0.5
                print(f"LR halved at step {step}: {[g['lr'] for g in opt.param_groups]}", flush=True)
            if step % 10 == 0:
                print(f"ep{ep} step{step} ce {tot_ce/n:.4f} kl {tot_kl/n:.4f} "
                      f"{time.time()-t0:.0f}s peak {torch.cuda.max_memory_allocated()/1e9:.2f}GB",
                      flush=True)
            if args.eval_every and step % args.eval_every == 0:
                ev = full_eval(f"step{step}")
                history.append({"step": step, **ev})
                if ev["hard2_kl"] < best:
                    best = ev["hard2_kl"]
                    save_branches(model, out.parent / "ckpt-best.pt",
                                  {"rank": args.rank, "step": step, **ev})
        print(f"epoch {ep} done ce {tot_ce/max(n,1):.4f} kl {tot_kl/max(n,1):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        ev = full_eval(f"epoch{ep}")
        history.append({"step": step, "epoch": ep + 1, **ev})
        if ev["hard2_kl"] < best:
            best = ev["hard2_kl"]
            save_branches(model, out.parent / "ckpt-best.pt",
                          {"rank": args.rank, "step": step, **ev})
        save_branches(model, out, {"rank": args.rank, "step": step, "epochs": ep + 1,
                                   "window": args.window, "hards2": ev["hard2_kl"]})
        hist_path.write_text(json.dumps(history, indent=2))
    hist_path.write_text(json.dumps(history, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
