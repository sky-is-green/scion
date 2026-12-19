"""Convert a train_resid_corr checkpoint into the legacy branch+router format
expected by qwen4exp_export.py --branches.

Output keys:
  model.layers.N.{self_attn.o_proj|linear_attn.out_proj}.branch.{down,up}.weight
  model.layers.N.mlp.branch.{down,up}.weight
  model.layers.N.mlp.gate.weight   (= BF16 base router + trained delta)
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

BF16 = Path("work/models-qwen4/qwen4-35b-bf16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bf16-dir", default=str(BF16))
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu")
    model_dir = Path(args.bf16_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    layer_types = list(cfg["text_config"]["layer_types"])
    wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def base_router(li):
        key = f"model.language_model.layers.{li}.mlp.gate.weight"
        shard = wm[key]
        if shard not in handles:
            handles[shard] = safe_open(str(model_dir / shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(key).float()

    sd = {}
    n_br = n_rt = 0
    for li, lt in enumerate(layer_types):
        attn = "self_attn.o_proj" if lt == "full_attention" else "linear_attn.out_proj"
        b = ck["branches"][f"layers.{li}.attn"]
        sd[f"model.layers.{li}.{attn}.branch.down.weight"] = b["down"].float()
        sd[f"model.layers.{li}.{attn}.branch.up.weight"] = b["up"].float()
        m = ck["branches"][f"layers.{li}.moe"]
        sd[f"model.layers.{li}.mlp.branch.down.weight"] = m["down"].float()
        sd[f"model.layers.{li}.mlp.branch.up.weight"] = m["up"].float()
        n_br += 2
        d = ck.get("routers", {}).get(f"layers.{li}")
        if d is not None:
            sd[f"model.layers.{li}.mlp.gate.weight"] = base_router(li) + d.float()
            n_rt += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, out)
    meta = ck.get("meta", {})
    print(f"wrote {out}: {n_br} branch factors, {n_rt} routers | meta {meta}")


if __name__ == "__main__":
    main()
