"""BF16-direct INT8 (group128 symmetric round-trip) on early layers.
Arms: bf16_first4 (upper bound), int8_first4, int8_first2. 11 prompts @512.
Single model build per arm (fresh)."""
from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "1"
import torch

WORK = Path(os.environ.get("SCION_WORK", "work"))
BF16 = WORK / "models-qwen4/qwen4-35b-bf16"
CALIB = Path(__file__).parent
sys.path.insert(0, str(CALIB))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))

from diag_freerun import build_model, gen_cached  # noqa: E402
from diag_loop_cause import BF16Experts, make_config, rep_stats  # noqa: E402
from qwen4exp_proxy import patch_indexer  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

PACKED = WORK / "scion-train-qwen4-2026-12/s1/packed-base-32k-fold-eos"


def int8_roundtrip(w: torch.Tensor, group=128) -> torch.Tensor:
    out = torch.empty_like(w)
    for s0 in range(0, w.shape[0], 32):
        chunk = w[s0:s0 + 32].float()
        shape = chunk.shape
        gv = chunk.reshape(*shape[:-1], shape[-1] // group, group)
        scale = (gv.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12).half().float()
        q = torch.clamp(torch.round(gv / scale), -127, 127)
        out[s0:s0 + 32] = (q * scale).reshape(shape).to(torch.bfloat16)
        del chunk, gv, scale, q
    return out


class Int8DirectExperts(BF16Experts):
    def __init__(self, li, config, dev):
        super().__init__(li, config, dev)
        self.gu = int8_roundtrip(self.gu)
        self.dn = int8_roundtrip(self.dn)


@torch.no_grad()
def main():
    dev = torch.device("cuda")
    patch_indexer()
    tok = AutoTokenizer.from_pretrained(str(BF16), trust_remote_code=True)
    panel = [json.loads(l) for l in open(WORK / "scion/qwen 4/eval/qwen4-hard-v1/reasoning.jsonl")]
    prompts = {
        "arith80": "What is 80 divided by 16?",
        "arith126": "What is 126 divided by 14?",
        "arith13x9": "What is 13 * 9?",
        "m2193": panel[75]["prompt"],
        "m737": panel[77]["prompt"],
        "m1837": panel[79]["prompt"],
        "m955": panel[80]["prompt"],
        "m1003": panel[76]["prompt"],
        "m159": panel[78]["prompt"],
        "aime1": panel[0]["prompt"],
        "hmmt13": panel[50]["prompt"],
    }
    import sys as _sys
    _all = [("bf16_first4", [0, 1, 2, 3], BF16Experts),
            ("int8_first4", [0, 1, 2, 3], Int8DirectExperts),
            ("int8_first2", [0, 1], Int8DirectExperts)]
    arms = [_all[int(_sys.argv[1])]] if len(_sys.argv) > 1 else _all
    for name, layers, cls in arms:
        model = build_model(str(PACKED), True, dev, make_config())
        model.eval()
        for li in layers:
            model.layers[li].mlp.experts = cls(li, make_config(), dev)
        torch.cuda.empty_cache()
        for pk, prompt in prompts.items():
            text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=False, add_generation_prompt=True)
            pids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device=dev)
            g = gen_cached(model, tok, pids, 512, dev)
            u, tv, r8 = rep_stats(g["text"])
            print(f"{name:12s} {pk:9s} stopped={g['stopped']} ntok={len(g['tokens'])} "
                  f"uniq={u:.2f} top_x{tv} rep8={r8:.2f}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print("DONE")


if __name__ == "__main__":
    main()
