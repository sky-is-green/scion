"""Measure branch output magnitudes and logit effect in PyTorch (no router)."""
import os, sys
from pathlib import Path
os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work")); S1 = WORK / "scion-train-qwen4-2026-12/s1"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB)); sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))
from diag_freerun import build_model
from train_distill_e2e import TrainableFoldExperts, PACKED, BF16
from train_resid_corr import apply_distill_ckpt, attach_corrections, load_branches
from qwen4exp_proxy import _q4_text_config, patch_indexer
from transformers import AutoTokenizer


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"; config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0; config.num_experts_per_tok = 8
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    model = build_model(str(PACKED), True, dev, config)
    for li, layer in enumerate(model.layers):
        d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
        ex = TrainableFoldExperts(d, config, dev); del d
        layer.mlp.experts = ex
    model.requires_grad_(False)
    ck = torch.load(S1 / "distill-ckpt.pt", map_location="cpu")
    apply_distill_ckpt(model, ck); del ck
    ids = tok("The capital of France is", add_special_tokens=False).input_ids
    inp = torch.tensor([ids], device=dev)
    def logits():
        out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, ple_input_ids=inp)
        return model.lm_head(out.last_hidden_state[0, -1]).float()
    base = logits()
    attach_corrections(model, 64, False)
    load_branches(model, Path(S1 / "resid-corr-r64-lr1e4/ckpt-best.pt"))
    model.eval()
    stats = []
    hooks = []
    def mk(tag):
        def h(mod, i, o):
            x = i[0].float(); y = o.float()
            stats.append((tag, float(y.norm() / x.norm().clamp_min(1e-9)), float(y.abs().max())))
        return h
    for li, layer in enumerate(model.layers):
        if hasattr(layer, "linear_attn"):
            hooks.append(layer.linear_attn.out_proj.branch.register_forward_hook(mk(f"L{li}.attn")))
        else:
            hooks.append(layer.self_attn.o_proj.branch.register_forward_hook(mk(f"L{li}.attn")))
        hooks.append(layer.mlp.branch.register_forward_hook(mk(f"L{li}.moe")))
    with torch.no_grad():
        out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, ple_input_ids=inp)
        new = model.lm_head(out.last_hidden_state[0, -1]).float()
    for h in hooks: h.remove()
    print("logit diff: max", float((new - base).abs().max()), "L2", float((new - base).norm()), "base L2", float(base.norm()))
    print("kl:", float((F.softmax(base, -1) * (F.log_softmax(base, -1) - F.log_softmax(new, -1))).sum()))
    ratios = [s[1] for s in stats]
    print("branch/output ratio: min %.4f median %.4f max %.4f" % (min(ratios), sorted(ratios)[len(ratios)//2], max(ratios)))
    for s in stats[:4] + stats[-2:]:
        print("  ", s)
    # per-type medians
    for kind in ("attn", "moe"):
        r = [s[1] for s in stats if kind in s[0]]
        print(kind, "median ratio", sorted(r)[len(r)//2], "max", max(r))


if __name__ == "__main__":
    main()
