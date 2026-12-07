#!/usr/bin/env python3
"""Convert the local qwen4exp loop-adapter .pt to Strata's .safetensors + JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def dots(name: str) -> str:
    return name.replace("__", ".")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--core-start", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    sd = torch.load(args.state, map_location="cpu")
    core_start = int(args.core_start)
    out: dict[str, torch.Tensor] = {}

    def put(name: str, t: torch.Tensor) -> None:
        out[name] = t.float().contiguous()

    for k, v in sd.items():
        t = v.float()
        if k.startswith("workspace.0."):
            name = "workspace_entry." + k[len("workspace.0."):]
            if name.endswith(("entry_a", "entry_b")):
                t = t.T
            put(name, t)
        elif k.startswith("mixers.0."):
            _, _, i, field = k.split(".", 3)
            field = {"gamma_base": "gamma", "dkappa_base": "delta_kappa"}.get(field, field)
            if field in ("mix_a", "mix_b"):
                t = t.T
            put(f"core_steps.{i}.mixer.{field}", t)
        elif k.startswith("core."):
            _, layer, rest = k.split(".", 2)
            i = int(layer) - core_start
            if rest.startswith("targets."):
                _, target, field = rest.split(".", 2)
                put(f"core_steps.{i}.layer.{dots(target)}.{field}", t)
            elif rest.startswith("router."):
                field = rest.split(".", 1)[1]
                put(f"core_steps.{i}.layer.mlp.gate.{field}", t)
        elif k.startswith("coda."):
            _, j, rest = k.split(".", 2)
            if rest.startswith("targets."):
                _, target, field = rest.split(".", 2)
                put(f"coda.{j}.{dots(target)}.{field}", t)
            elif rest.startswith("router."):
                field = rest.split(".", 1)[1]
                put(f"coda.{j}.mlp.gate.{field}", t)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(out, str(out_path))
    meta = {
        "core_start": core_start,
        "core_end": int(cfg["core_end"]),
        "coda_lora_layers": int(cfg["coda_lora_layers"]),
        "t_max": int(cfg["num_passes"]),
        "lora_alpha": float(cfg["alpha"]),
        "per_pass_conditioning": True,
        "mode": "gated_workspace",
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {out_path} ({len(out)} tensors, {out_path.stat().st_size/2**20:.1f} MiB)")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
