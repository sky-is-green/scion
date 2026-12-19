import os
"""Measure per-layer expert load balance (padding cost for batched MoE bmm)."""
import json, os, sys
from pathlib import Path
os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
WORK = Path(os.environ.get("SCION_WORK", "work")); S1 = WORK / "scion-train-qwen4-2026-12/s1"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB)); sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))
from diag_freerun import build_model
from train_distill_e2e import TrainableFoldExperts, PACKED, BF16
from train_resid_corr import apply_distill_ckpt
from qwen4exp_proxy import _q4_text_config, patch_indexer

@torch.no_grad()
def main():
    dev = torch.device("cuda"); patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"; config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0; config.num_experts_per_tok = 8
    model = build_model(str(PACKED), True, dev, config)
    for li, layer in enumerate(model.layers):
        d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
        ex = TrainableFoldExperts(d, config, dev); del d
        layer.mlp.experts = ex
    model.requires_grad_(False)
    ck = torch.load(S1 / "distill-ckpt.pt", map_location="cpu")
    apply_distill_ckpt(model, ck); del ck
    model.eval()
    seqs = json.load(open(S1 / "reasoning-cache-seqs-mixed.json"))
    ids = seqs[0]["ids"]  # length ~109
    stats = {}
    hooks = []
    for li, layer in enumerate(model.layers):
        def mk(li):
            def h(mod, inp):
                idx = inp[1].reshape(-1)
                c = torch.bincount(idx, minlength=256)
                stats[li] = (int(c.min()), int(c.max()), float(c.float().mean()), int((c == 0).sum()))
            return h
        hooks.append(layer.mlp.experts.register_forward_pre_hook(mk(li)))
    inp = torch.tensor([ids], device=dev)
    for _ in range(2):
        model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, ple_input_ids=inp)
    for h in hooks: h.remove()
    T = len(ids)
    maxes = [stats[li][1] for li in sorted(stats)]
    print("seq tokens:", T, "assignments:", T * 8)
    print("counts min/mean/max per layer (first 5):", [stats[i] for i in range(5)])
    print("max-count across layers: min", min(maxes), "median", sorted(maxes)[20], "max", max(maxes))
    print("pad work ratio = 256*max/(T*8):", [round(256 * m / (T * 8), 2) for m in maxes[::8]])
    print("zero-count experts total across layers:", sum(stats[i][3] for i in stats))

if __name__ == "__main__":
    main()
