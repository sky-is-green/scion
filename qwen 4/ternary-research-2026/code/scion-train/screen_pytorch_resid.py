"""PyTorch greedy screen (cached decode) for a resid-corr checkpoint.

Same prompts/indices as the Loom screens:
  math500 screen: indices 75..80 cap 4096 greedy
  hard screen:    indices 0,25,50 cap 8192 greedy
"""
import argparse
import json
import os
import sys
import time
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

ITEMS = WORK / "scion/qwen 4/eval/qwen4-hard-v1/reasoning.jsonl"


@torch.no_grad()
def gen_cached(model, tok, prompt_ids, max_new, dev):
    ids = prompt_ids
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                use_cache=True, ple_input_ids=ids)
    past = getattr(out, "past_key_values", None)
    if past is None:
        raise RuntimeError("no past_key_values returned")
    out_tokens = []
    for s in range(max_new):
        logits = model.lm_head(out.last_hidden_state[:, -1]).float()[0]
        nxt = int(logits.argmax().item())
        out_tokens.append(nxt)
        if nxt in (248046, 248044):
            return out_tokens, True
        if s == max_new - 1:
            break
        nxt_t = torch.tensor([[nxt]], device=dev)
        out = model(input_ids=nxt_t, past_key_values=past, use_cache=True, ple_input_ids=nxt_t)
        past = getattr(out, "past_key_values", past)
    return out_tokens, False


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(S1 / "resid-corr-r64-lr1e4/ckpt-best.pt"))
    ap.add_argument("--idx", default="75,76,77,78,79,80")
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--out", default="/tmp/opencode/pytorch-resid-math500.json")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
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
        load_branches(model, Path(args.ckpt))
        if os.environ.get("ZERO_BRANCHES") == "1":
            with torch.no_grad():
                for layer in model.layers:
                    b = (layer.linear_attn.out_proj.branch if hasattr(layer, "linear_attn")
                         else layer.self_attn.o_proj.branch)
                    b.up.weight.zero_()
                    layer.mlp.branch.up.weight.zero_()
    model.eval()

    def prompt_ids(q):
        text = tok.apply_chat_template([{"role": "user", "content": q}],
                                       tokenize=False, add_generation_prompt=True)
        return torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)

    if args.validate:
        q = "What is 3 cubed?"
        t0 = time.time(); toks, stopped = gen_cached(model, tok, prompt_ids(q), 25, dev)
        print(f"cached 25: {time.time()-t0:.1f}s stopped={stopped} text={tok.decode(toks)!r}", flush=True)
        return

    rows = [json.loads(l) for l in open(ITEMS)]
    out = []
    for i in [int(x) for x in args.idx.split(",")]:
        it = rows[i]
        t0 = time.time()
        toks, stopped = gen_cached(model, tok, prompt_ids(it["prompt"]), args.cap, dev)
        text = tok.decode(toks)
        rec = {"id": it["id"], "source": it["source"], "answer": it.get("answer"),
               "finish_reason": "stop" if stopped else "length", "n_tokens": len(toks),
               "text": text, "wall_s": time.time() - t0}
        out.append(rec)
        print(f"{it['id']} {'stop' if stopped else 'length'} tok={len(toks)} {rec['wall_s']:.0f}s "
              f"tail={text[-160:]!r}", flush=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
    print("stops", sum(r["finish_reason"] == "stop" for r in out), "/", len(out))


if __name__ == "__main__":
    main()
