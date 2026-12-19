"""PyTorch logprob parity for the resid-corr checkpoint (base vs +branches)."""
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch
import torch.nn.functional as F

WORK = Path(os.environ.get("SCION_WORK", "work"))
S1 = WORK / "scion-train-qwen4-2026-12/s1"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model  # noqa: E402
from train_distill_e2e import TrainableFoldExperts, PACKED, BF16  # noqa: E402
from train_resid_corr import apply_distill_ckpt, attach_corrections, load_branches  # noqa: E402
from qwen4exp_proxy import _q4_text_config, patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(S1 / "resid-corr-r64-lr1e4/ckpt-best.pt")
    text = sys.argv[2] if len(sys.argv) > 2 else "The capital of France is"
    dev = torch.device("cuda")
    patch_indexer()
    config = _q4_text_config(BF16)
    config._attn_implementation = "eager"
    config._attn_implementation_internal = "eager"
    config.mtp_num_hidden_layers = 0
    config.num_experts_per_tok = 8
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    model = build_model(str(PACKED), True, dev, config)
    for li, layer in enumerate(model.layers):
        d = torch.load(PACKED / f"layer{li:02d}.pack.pt", map_location="cpu")
        ex = TrainableFoldExperts(d, config, dev)
        del d
        layer.mlp.experts = ex
    model.requires_grad_(False)
    ck = torch.load(S1 / "distill-ckpt.pt", map_location="cpu")
    apply_distill_ckpt(model, ck)
    del ck
    if os.environ.get("NO_BRANCHES") != "1":
        attach_corrections(model, 64, os.environ.get("NO_ROUTER") != "1")
        load_branches(model, Path(ckpt))
        if os.environ.get("ZERO_BRANCHES") == "1":
            with torch.no_grad():
                for layer in model.layers:
                    if hasattr(layer, "linear_attn"):
                        b = layer.linear_attn.out_proj.branch
                    else:
                        b = layer.self_attn.o_proj.branch
                    b.up.weight.zero_()
                    layer.mlp.branch.up.weight.zero_()
    model.eval()

    ids = tok(text, add_special_tokens=False).input_ids
    inp = torch.tensor([ids], device=dev)
    with torch.no_grad():
        out = model(input_ids=inp, attention_mask=torch.ones_like(inp),
                    use_cache=False, ple_input_ids=inp)
        logits = model.lm_head(out.last_hidden_state[0, -1]).float()
    lp = F.log_softmax(logits, dim=-1)
    vals, idx = lp.topk(5)
    print("text:", repr(text), "| n tokens:", len(ids))
    for v, i in zip(vals.tolist(), idx.tolist()):
        print(f"  {i:6d} {tok.decode([i])!r:16s} {v:.4f}")


if __name__ == "__main__":
    main()
