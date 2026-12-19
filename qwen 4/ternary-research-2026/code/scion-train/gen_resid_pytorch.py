"""PyTorch greedy generation check for a train_resid_corr checkpoint."""
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch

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


@torch.no_grad()
def main():
    ckpt = sys.argv[1]
    question = sys.argv[2] if len(sys.argv) > 2 else "What is 3 cubed?"
    max_new = int(sys.argv[3]) if len(sys.argv) > 3 else 80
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
        attach_corrections(model, 64, True)
        load_branches(model, Path(ckpt))
    model.eval()
    prompt = tok.apply_chat_template([{"role": "user", "content": question}],
                                     tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, add_special_tokens=False).input_ids
    print("prompt ends:", repr(prompt[-60:]), "| prompt tokens:", len(ids), flush=True)
    for s in range(max_new):
        inp = torch.tensor([ids], device=dev)
        out = model(input_ids=inp, attention_mask=torch.ones_like(inp),
                    use_cache=False, ple_input_ids=inp)
        nxt = int(model.lm_head(out.last_hidden_state[0, -1]).float().argmax())
        ids.append(nxt)
        if nxt in (248046, 248044):
            print(f"[EOS {nxt} at step {s}]", flush=True)
            break
        if s % 10 == 0:
            print(f"step {s} tok {nxt} {tok.decode([nxt])!r}", flush=True)
    print("GENERATED:", repr(tok.decode(ids[len(ids) - min(len(ids), max_new):])))


if __name__ == "__main__":
    main()
