"""Layer-major recovery: train one layer's scales + rank-16 adapters against
cached BF16 teacher routed-expert outputs.

The base ternary trits are frozen in this stage. Input means, `μWᵀ` biases, and
the teacher router choices are fixed. Adapters start from the deployed ternary
factors and are trained as float rank-16 factors; after training they are
re-ternarized in the deployed format. Scales are trained directly.

Usage:
  python train_layerwise.py --layer 0 --cache .../teacher-cache \
    --base .../s1/ternary-adapters --out .../recovered --epochs 3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from s1_layer0_bench import ternarize
from s1_full import ternarize_rank_pair

DEV = torch.device("cuda")


def dequant_adapt(t, a, c):
    return a[:, :, None] * c[:, None, :] * t.float()


class LayerTrainer:
    def __init__(self, d, train_scales=True, train_adapters=True):
        self.mu_x = d["mu_x"].to(DEV, torch.float32)
        self.mu_h = d["mu_h"].to(DEV, torch.float32)
        self.gu_bias = d["gate_up_bias"].to(DEV, torch.float32)
        self.dn_bias = d["down_bias"].to(DEV, torch.float32)
        # Keep the frozen base in float on the GPU: one layer is ~3.2 GB and
        # avoids a per-expert int8->float allocation in every training step.
        self.gu_t = d["gate_up_t"].to(DEV).float()
        self.dn_t = d["down_t"].to(DEV).float()
        self.params = []
        self.scale_params = []
        self.adapter_params = []
        for tag, akey, ckey in (("gu", "gate_up_a", "gate_up_c"),
                                ("dn", "down_a", "down_c")):
            a = torch.nn.Parameter(d[akey].to(DEV, torch.float32), requires_grad=train_scales)
            c = torch.nn.Parameter(d[ckey].to(DEV, torch.float32), requires_grad=train_scales)
            setattr(self, f"{tag}_row", a)
            setattr(self, f"{tag}_col", c)
            self.params += [a, c]
            self.scale_params += [a, c]
        self.train_adapters = train_adapters and "gu_ad_a_t" in d
        if self.train_adapters:
            for tag, pre in (("gu", "gu_ad"), ("dn", "dn_ad")):
                A = dequant_adapt(d[f"{pre}_a_t"], d[f"{pre}_a_a"], d[f"{pre}_a_c"])
                B = dequant_adapt(d[f"{pre}_b_t"], d[f"{pre}_b_a"], d[f"{pre}_b_c"])
                pa = torch.nn.Parameter(A, requires_grad=True)
                pb = torch.nn.Parameter(B, requires_grad=True)
                setattr(self, f"{tag}_A", pa)
                setattr(self, f"{tag}_B", pb)
                self.params += [pa, pb]
                self.adapter_params += [pa, pb]

    def forward(self, x, selected, weights):
        out = torch.zeros_like(x)
        for e in range(self.gu_t.shape[0]):
            tok, pos = torch.where(selected == e)
            if tok.numel() == 0:
                continue
            cur = x[tok]
            xc = cur - self.mu_x
            z = ((xc * self.gu_col[e]) @ self.gu_t[e].T) * self.gu_row[e] + self.gu_bias[e]
            if self.train_adapters:
                z = z + (xc @ self.gu_B[e].T) @ self.gu_A[e].T
            gate, up = z.chunk(2, -1)
            h = F.silu(gate) * up
            hc = h - self.mu_h[e]
            y = ((hc * self.dn_col[e]) @ self.dn_t[e].T) * self.dn_row[e] + self.dn_bias[e]
            if self.train_adapters:
                y = y + (hc @ self.dn_B[e].T) @ self.dn_A[e].T
            y = y * weights[tok, pos, None].float()
            out.index_add_(0, tok, y)
        return out


@torch.no_grad()
def eval_loss(tr, files, chunk):
    ev, en = 0.0, 0
    for path in files:
        rec = torch.load(path, map_location="cpu")
        x = rec["x"].float().to(DEV); y = rec["y"].float().to(DEV)
        sel = rec["selected"].to(DEV); w = rec["weights"].to(DEV)
        for s in range(0, x.shape[0], chunk):
            xb = x[s:s + chunk]; yb = y[s:s + chunk]
            sb = sel[s:s + chunk]; wb = w[s:s + chunk]
            out = tr.forward(xb, sb, wb)
            ev += float(((out - yb) ** 2).sum() / (yb ** 2).sum().clamp_min(1e-12))
            en += 1
        del rec, x, y, sel, w
        torch.cuda.empty_cache()
    return ev / max(en, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--cache", default="/home/penis/Desktop/work/scion-train-qwen4-2026-12/teacher-cache")
    ap.add_argument("--base", default="/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/ternary-adapters")
    ap.add_argument("--out", default="/home/penis/Desktop/work/scion-train-qwen4-2026-12/s1/recovered")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--holdout", type=int, default=2,
                    help="last N windows held out for eval")
    ap.add_argument("--lr-adapters", type=float, default=1e-3)
    ap.add_argument("--lr-scales", type=float, default=1e-4)
    ap.add_argument("--no-adapters", action="store_true")
    ap.add_argument("--no-scales", action="store_true")
    args = ap.parse_args()
    li = args.layer
    d = torch.load(Path(args.base) / f"layer{li:02d}.pt", map_location="cpu")
    tr = LayerTrainer(d, train_scales=not args.no_scales,
                      train_adapters=not args.no_adapters)
    groups = []
    if tr.scale_params:
        groups.append({"params": tr.scale_params, "lr": args.lr_scales})
    if tr.adapter_params:
        groups.append({"params": tr.adapter_params, "lr": args.lr_adapters})
    if not groups:
        raise SystemExit("nothing to train")
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    files = sorted((Path(args.cache) / f"layer{li:02d}").glob("win*.pt"))
    if args.max_windows:
        files = files[:args.max_windows]
    hold = min(args.holdout, max(0, len(files) - 1))
    train_files, eval_files = files[:len(files) - hold], files[len(files) - hold:]
    print(f"layer {li}: {len(train_files)} train / {len(eval_files)} eval windows, "
          f"scales {len(tr.scale_params)} adapter tensors {len(tr.adapter_params)}",
          flush=True)

    t0 = time.time()
    for ep in range(args.epochs):
        tot, n = 0.0, 0
        for fi, path in enumerate(train_files):
            rec = torch.load(path, map_location="cpu")
            x = rec["x"].float().to(DEV)
            y = rec["y"].float().to(DEV)
            sel = rec["selected"].to(DEV)
            w = rec["weights"].to(DEV)
            for s in range(0, x.shape[0], args.chunk):
                xb = x[s:s + args.chunk]
                yb = y[s:s + args.chunk]
                sb = sel[s:s + args.chunk]
                wb = w[s:s + args.chunk]
                out = tr.forward(xb, sb, wb)
                loss = ((out - yb) ** 2).sum() / (yb ** 2).sum().clamp_min(1e-12)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tr.params, 1.0)
                opt.step()
                tot += float(loss)
                n += 1
                if n % 20 == 0:
                    print(f"  ep{ep} chunk {n} loss {tot/n:.5f} "
                          f"{time.time()-t0:.0f}s", flush=True)
            del rec, x, y, sel, w
            torch.cuda.empty_cache()
        print(f"epoch {ep} mean loss {tot/max(n,1):.5f} ({time.time()-t0:.0f}s)", flush=True)

    if eval_files:
        print(f"held-out loss (float) {eval_loss(tr, eval_files, args.chunk):.5f} "
              f"({len(eval_files)} windows)", flush=True)

    # Re-ternarize adapters in the deployed format.
    out = dict(d)
    if tr.adapter_params:
        for tag, pre in (("gu", "gu_ad"), ("dn", "dn_ad")):
            A = getattr(tr, f"{tag}_A").detach()
            B = getattr(tr, f"{tag}_B").detach()
            E = A.shape[0]
            at = torch.empty(A.shape, dtype=torch.int8)
            aa = torch.empty(A.shape[:2], dtype=torch.float32)
            ac = torch.empty((E, A.shape[2]), dtype=torch.float32)
            bt = torch.empty(B.shape, dtype=torch.int8)
            ba = torch.empty(B.shape[:2], dtype=torch.float32)
            bc = torch.empty((E, B.shape[2]), dtype=torch.float32)
            for e in range(E):
                (ta, a_a, a_c, tb, b_a, b_c), _, _ = ternarize_rank_pair(A[e], B[e])
                at[e] = ta.cpu(); aa[e] = a_a.cpu(); ac[e] = a_c.cpu()
                bt[e] = tb.cpu(); ba[e] = b_a.cpu(); bc[e] = b_c.cpu()
            out[f"{pre}_a_t"] = at; out[f"{pre}_a_a"] = aa; out[f"{pre}_a_c"] = ac
            out[f"{pre}_b_t"] = bt; out[f"{pre}_b_a"] = ba; out[f"{pre}_b_c"] = bc
            Aq = aa[:, :, None] * ac[:, None, :] * at.float()
            Bq = ba[:, :, None] * bc[:, None, :] * bt.float()
            getattr(tr, f"{tag}_A").data = Aq.to(DEV)
            getattr(tr, f"{tag}_B").data = Bq.to(DEV)
        if eval_files:
            print(f"held-out loss (ternary) {eval_loss(tr, eval_files, args.chunk):.5f}",
                  flush=True)
    out["gate_up_a"] = tr.gu_row.detach().cpu()
    out["gate_up_c"] = tr.gu_col.detach().cpu()
    out["down_a"] = tr.dn_row.detach().cpu()
    out["down_c"] = tr.dn_col.detach().cpu()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    path = Path(args.out) / f"layer{li:02d}.pt"
    torch.save(out, path)
    print(f"saved {path} ({path.stat().st_size/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
