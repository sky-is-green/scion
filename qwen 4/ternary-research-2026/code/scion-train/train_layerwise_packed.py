"""Layerwise adapter training on packed fold experts vs teacher targets.

Per layer: frozen merged fold weights (row*col*trit + rank-1 fold), trainable
zero-init rank-R float adapters on gate/up and down (deployment graph
semantics: gu adapter on raw x, dn adapter on h). Loss = relative MSE of
routed-expert output vs BF16 teacher y on cached reasoning sequences.
Saves layerXX-adapter.pt state dicts (gu_A/gu_B/dn_A/dn_B fp32).
"""
from __future__ import annotations

import argparse
import os
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))

from pack_scion import unpack_trits  # noqa: E402

DEV = torch.device("cuda")
PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"
CACHE = WORK / "scion-train-qwen4-2026-12/teacher-reasoning-cache"


def merged_weights(d):
    mu_x = d["mu_x"].float()
    mu_x_sq = (mu_x ** 2).sum().clamp_min(1e-12)
    tg = unpack_trits(d["gu_pack"], int(d["gu_n"]), tuple(d["gu_shape"]))
    wgu = (d["gu_row"].float()[:, :, None] * d["gu_col"].float()[:, None, :] * tg.float()
           + d["gu_fold_v"].float()[:, :, None] * mu_x[None, None, :] / mu_x_sq)
    del tg
    mu_h = d["mu_h"].float()
    denom = (mu_h ** 2).sum(-1).clamp_min(1e-12)
    td = unpack_trits(d["dn_pack"], int(d["dn_n"]), tuple(d["dn_shape"]))
    wdn = (d["dn_row"].float()[:, :, None] * d["dn_col"].float()[:, None, :] * td.float()
           + d["dn_fold_v"].float()[:, :, None] * mu_h[:, None, :] / denom[:, None, None])
    del td
    return wgu.to(DEV), wdn.to(DEV)


class LayerAdapters(torch.nn.Module):
    def __init__(self, wgu, wdn, rank=16):
        super().__init__()
        self.wgu = wgu
        self.wdn = wdn
        E, gu_out, gu_in = wgu.shape
        dn_out, dn_in = wdn.shape[1], wdn.shape[2]
        self.gu_A = torch.nn.Parameter(torch.zeros(E, gu_out, rank, device=DEV))
        self.gu_B = torch.nn.Parameter(torch.randn(E, rank, gu_in, device=DEV) * 0.02)
        self.dn_A = torch.nn.Parameter(torch.zeros(E, dn_out, rank, device=DEV))
        self.dn_B = torch.nn.Parameter(torch.randn(E, rank, dn_in, device=DEV) * 0.02)

    def forward(self, x, groups, weights):
        out = torch.zeros_like(x)
        for e, tok, pos in groups:
            cur = x[tok]
            z = cur @ self.wgu[e].T + (cur @ self.gu_B[e].T) @ self.gu_A[e].T
            gate, up = z.chunk(2, -1)
            h = F.silu(gate) * up
            y = h @ self.wdn[e].T + (h @ self.dn_B[e].T) @ self.dn_A[e].T
            y = y * weights[tok, pos, None].float()
            out.index_add_(0, tok, y)
        return out


def groups_of(selected):
    """selected [T,K] cpu long tensor -> list of (e, tok_gpu, pos_gpu)."""
    groups = []
    flat = selected.reshape(-1)
    tok_all = torch.arange(selected.shape[0]).repeat_interleave(selected.shape[1])
    pos_all = torch.arange(selected.shape[1]).repeat(selected.shape[0])
    for e in torch.unique(flat).tolist():
        m = flat == e
        groups.append((int(e), tok_all[m].to(DEV), pos_all[m].to(DEV)))
    return groups


@torch.no_grad()
def eval_loss(mod, files_groups, limit=0):
    tot, n = 0.0, 0
    mod.eval()
    for path, groups in files_groups[:limit or None]:
        rec = torch.load(path, map_location="cpu")
        x = rec["x"].float().to(DEV); y = rec["y"].float().to(DEV)
        w = rec["weights"].float().to(DEV)
        out = mod(x, groups, w)
        tot += float(((out - y) ** 2).sum() / (y ** 2).sum().clamp_min(1e-12))
        n += 1
        del rec, x, y, w, out
    mod.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0-38")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--packed", default=str(PACKED))
    ap.add_argument("--out", default=str(WORK / "scion-train-qwen4-2026-12/s1/reasoning-adapters"))
    ap.add_argument("--max-train-seqs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    layers = []
    for part in args.layers.split(","):
        if "-" in part:
            a, b = part.split("-"); layers += list(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    cache = Path(args.cache)
    manifest = json.load(open(cache / "seqs.json"))
    train_idx = [i for i, s in enumerate(manifest) if s["split"] == "train"]
    held_idx = [i for i, s in enumerate(manifest) if s["split"] == "heldout"]
    if args.max_train_seqs:
        train_idx = train_idx[:args.max_train_seqs]
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"train seqs {len(train_idx)} heldout {len(held_idx)} layers {layers[0]}-{layers[-1]}", flush=True)

    history = {}
    for li in layers:
        t_layer = time.time()
        d = torch.load(Path(args.packed) / f"layer{li:02d}.pack.pt", map_location="cpu")
        wgu, wdn = merged_weights(d)
        del d
        mod = LayerAdapters(wgu, wdn, rank=args.rank)
        files = []
        for si in train_idx:
            p = cache / f"layer{li:02d}" / f"seq{si:03d}.pt"
            rec = torch.load(p, map_location="cpu")
            files.append((p, groups_of(rec["selected"].long()), rec))
        held_files = []
        for si in held_idx:
            p = cache / f"layer{li:02d}" / f"seq{si:03d}.pt"
            rec = torch.load(p, map_location="cpu")
            held_files.append((p, groups_of(rec["selected"].long())))
            del rec
        base_loss = eval_loss(mod, held_files)
        params = [p for p in mod.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        rng = random.Random(args.seed * 1000 + li)
        epoch_losses = []
        for ep in range(args.epochs):
            order = files[:]
            rng.shuffle(order)
            tot, n = 0.0, 0
            for _p, groups, rec in order:
                x = rec["x"].float().to(DEV); y = rec["y"].float().to(DEV)
                w = rec["weights"].float().to(DEV)
                out = mod(x, groups, w)
                loss = ((out - y) ** 2).sum() / (y ** 2).sum().clamp_min(1e-12)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                tot += float(loss.detach()); n += 1
                del x, y, w, out, loss
            epoch_losses.append(tot / max(n, 1))
            hl = eval_loss(mod, held_files)
            print(f"L{li:02d} ep{ep} train {epoch_losses[-1]:.5f} heldout {hl:.5f} "
                  f"({time.time()-t_layer:.0f}s)", flush=True)
        final_loss = eval_loss(mod, held_files)
        sd = {k: v.detach().cpu() for k, v in mod.state_dict().items()
              if k in ("gu_A", "gu_B", "dn_A", "dn_B")}
        save_path = out_dir / f"layer{li:02d}-adapter.pt"
        torch.save(sd, save_path)
        history[f"layer{li:02d}"] = {"base_heldout": base_loss, "final_heldout": final_loss,
                                     "epochs": epoch_losses, "adapter": str(save_path)}
        print(f"L{li:02d} done base_heldout {base_loss:.5f} -> final {final_loss:.5f} "
              f"saved {save_path} ({time.time()-t_layer:.0f}s)", flush=True)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        del mod, wgu, wdn, files, held_files
        torch.cuda.empty_cache()
    print("DONE")


if __name__ == "__main__":
    main()
