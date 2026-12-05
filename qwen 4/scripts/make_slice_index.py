#!/usr/bin/env python3
"""Build a Qwen4 one-layer slice index from the 5-shard gate download.

The generic skills/slice-model script slices every numeric layer family,
including model.visual.blocks, and patches vision_config.depth. That truncates
the 27-block Qwen3-VL tower and breaks --mmproj. This script keeps all vision
and MTP tensors and only restricts the text decoder layers.

Input: the model dir produced by the 5-shard `hf download` in HANDOFF section 7.
Output: a slice dir with the exporter layout:

  <dst>/config.json
  <dst>/model.safetensors.index.json
  <dst>/shards/<original shard>  (symlinks)
  <dst>/<original shard>         (symlinks, for the converter's relative paths)
  <dst>/tokenizer files

No weights are copied. The index and config are the only new files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def keep_tensor(name: str, layers: int, keep_ple: bool = False) -> bool:
    if name.startswith("model.visual."):
        return True
    if name.startswith("mtp."):
        return True
    if name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
        return True
    if name.startswith("model.language_model.hyper_connection_mixer."):
        return True
    if name.startswith("model.language_model.layers."):
        if ".ple." in name:
            return keep_ple  # the default gate slice uses --ple none
        try:
            il = int(name.split(".")[3])
        except (IndexError, ValueError):
            return False
        return il < layers
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path,
                    help="dir with the 5 shards, config.json and full index")
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--ple", action="store_true",
                    help="keep the per-layer-embedding tensors (needs all PLE shards)")
    args = ap.parse_args()

    src, dst = args.src, args.dst
    index_path = src / "model.safetensors.index.json"
    config_path = src / "config.json"
    if not index_path.exists():
        print(f"missing {index_path}", file=sys.stderr)
        return 2
    if not config_path.exists():
        print(f"missing {config_path}", file=sys.stderr)
        return 2

    full = json.loads(index_path.read_text())
    weight_map = full["weight_map"]
    cfg = json.loads(config_path.read_text())
    text = cfg["text_config"]
    orig_layers = int(text["num_hidden_layers"])
    if args.layers < 1 or args.layers > orig_layers:
        print(f"--layers must be 1..{orig_layers}", file=sys.stderr)
        return 2

    kept = {name: shard for name, shard in weight_map.items()
            if keep_tensor(name, args.layers, args.ple)}
    if not kept:
        print("no tensors selected; check tensor names", file=sys.stderr)
        return 2

    # Every kept tensor must be in one of the downloaded shards.
    shards = sorted(set(kept.values()))
    missing = [s for s in shards if not (src / s).exists()]
    if missing:
        print("missing source shards:", ", ".join(missing), file=sys.stderr)
        return 2

    dst.mkdir(parents=True, exist_ok=True)
    (dst / "shards").mkdir(exist_ok=True)

    # Patch only the text decoder depth and layer list. Keep the vision depth
    # at 27 and the MTP block at 1. PLE is optional: only a --ple slice keeps
    # the table and the original PLE layer list.
    text["num_hidden_layers"] = args.layers
    text["layer_types"] = list(text["layer_types"])[:args.layers]
    text["ple_layer_ids"] = list(text.get("ple_layer_ids", [])) if args.ple else []
    cfg["text_config"] = text

    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (dst / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": full.get("metadata", {}),
        "weight_map": dict(sorted(kept.items())),
    }, indent=2) + "\n")

    # Symlink the shards at both paths: exporter reads dst/shards/<name>,
    # converter resolves weight_map names relative to dst/<name>.
    for shard in shards:
        target_shards = os.path.relpath(src / shard, dst / "shards")
        link_shards = dst / "shards" / shard
        if link_shards.exists() or link_shards.is_symlink():
            link_shards.unlink()
        os.symlink(target_shards, link_shards)

        target_root = os.path.relpath(src / shard, dst)
        link_root = dst / shard
        if link_root.exists() or link_root.is_symlink():
            link_root.unlink()
        os.symlink(target_root, link_root)

    # Copy small tokenizer/config files. Prefer tokenizer-compat if present;
    # the caller should still run the staging block from HANDOFF section 6.
    aux = [
        "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
        "tiktoken.model", "generation_config.json", "chat_template.jinja",
        "preprocessor_config.json", "video_preprocessor_config.json",
    ]
    copied = []
    for name in aux:
        p = src / name
        if p.exists():
            shutil.copy2(p, dst / name)
            copied.append(name)
    compat = src / "tokenizer-compat"
    if compat.is_dir():
        out_compat = dst / "tokenizer-compat"
        out_compat.mkdir(exist_ok=True)
        for p in compat.iterdir():
            if p.is_file():
                shutil.copy2(p, out_compat / p.name)
        copied.append("tokenizer-compat/")
        tpl = compat / "chat_template.jinja"
        if tpl.is_file() and not (dst / "chat_template.jinja").exists():
            shutil.copy2(tpl, dst / "chat_template.jinja")
            copied.append("chat_template.jinja")

    meta = {
        "src": str(src),
        "layers": args.layers,
        "source_layers": orig_layers,
        "vision_depth": cfg.get("vision_config", {}).get("depth"),
        "mtp_layers": text.get("mtp_num_hidden_layers"),
        "tensors": len(kept),
        "source_tensors": len(weight_map),
        "shards": shards,
        "copied": copied,
        "note": ("vision and MTP kept in full; PLE kept" if args.ple else
                 "vision and MTP kept in full; PLE layers cleared; --ple none"),
    }
    (dst / ".slice_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
