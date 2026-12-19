"""Logit margin of </think> at the prefix where PyTorch and Loom diverge."""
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

PREFIX = ('The user asks: "What is 3 cubed?" Simple: 3³ = 27.\n\n'
          'I could add a bit of context, but keep it brief.')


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
    no_br = os.environ.get("NO_BRANCHES") == "1"
    if not no_br:
        attach_corrections(model, 64, os.environ.get("NO_ROUTER") != "1")
        load_branches(model, Path(S1 / "resid-corr-r64-lr1e4/ckpt-best.pt"))
    model.eval()
    q = "What is 3 cubed?"
    base_prompt = tok.apply_chat_template([{"role": "user", "content": q}],
                                          tokenize=False, add_generation_prompt=True)
    full = base_prompt + PREFIX
    ids = tok(full, add_special_tokens=False).input_ids
    inp = torch.tensor([ids], device=dev)
    out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, ple_input_ids=inp)
    logits = model.lm_head(out.last_hidden_state[0, -1]).float()
    lp = F.log_softmax(logits, dim=-1)
    vals, idx = lp.topk(8)
    print("=== NO_BRANCHES=", no_br, "| prefix tokens:", len(ids), "===")
    print("</think> id 248069 logit:", float(logits[248069]), "rank:", int((logits > logits[248069]).sum()) + 1,
          "logprob:", float(lp[248069]))
    for v, i in zip(vals.tolist(), idx.tolist()):
        print(f"  {i:6d} {tok.decode([i])!r:18s} lp {v:.4f}")


if __name__ == "__main__":
    main()
