#!/usr/bin/env python3
"""Pack the filtered slice index into one safetensors file.

The converter scans all tensors physically present in model-*.safetensors and
rejects extra tensors. Symlinks to the full 5 shards therefore fail. This reads
only the tensors named by the filtered index and writes one shard.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slice_dir", type=Path)
    ap.add_argument("--name", default="model-00001-of-00001.safetensors")
    args = ap.parse_args()

    d = args.slice_dir
    meta = json.loads((d / ".slice_meta.json").read_text())
    src = Path(meta["src"])
    idx = json.loads((d / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]

    tensors = {}
    handles = {}
    for i, (name, shard) in enumerate(sorted(wm.items()), 1):
        h = handles.get(shard)
        if h is None:
            h = safe_open(src / shard, framework="pt", device="cpu")
            handles[shard] = h
        t = h.get_tensor(name)
        if not t.is_contiguous():
            t = t.contiguous()
        tensors[name] = t
        if i % 500 == 0:
            print(f"{i}/{len(wm)} tensors", flush=True)

    out_shard = d / "shards" / args.name
    out_shard.parent.mkdir(exist_ok=True)
    print(f"writing {out_shard} ({len(tensors)} tensors)", flush=True)
    save_file(tensors, str(out_shard), metadata={"format": "pt"})
    del tensors
    gc.collect()

    # Update the index to the single shard.
    idx["weight_map"] = {name: args.name for name in wm}
    (d / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")

    # Remove old symlinks and put one root symlink for the converter.
    for p in list((d / "shards").iterdir()):
        if p.name != args.name:
            p.unlink()
    for p in d.glob("model-*-of-*.safetensors"):
        if p.name != args.name:
            p.unlink()
    root_link = d / args.name
    if root_link.exists() or root_link.is_symlink():
        root_link.unlink()
    os.symlink(Path("shards") / args.name, root_link)

    meta["tensors"] = len(idx["weight_map"])
    meta["shards"] = [args.name]
    meta["packed_single_file"] = True
    (d / ".slice_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", out_shard.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
