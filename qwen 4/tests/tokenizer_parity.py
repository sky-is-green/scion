#!/usr/bin/env python3
"""Compare Qwen4 reference and tokenizer-compat token IDs.

The reference `Qwen4Tokenizer` needs its custom code and `tiktoken`; the
`tokenizer-compat/` BPE is what GGUF conversion uses. This script checks that
they agree on a frozen prompt file before any score.

Usage:
  python tokenizer_parity.py --ref /path/to/ref --compat /path/to/compat \
      --prompts prompts.jsonl [--chat]

`prompts.jsonl` is one prompt per line, either a JSON object with a "text"
field or a plain line.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path


def _load_tokenizers(ref_dir: str, compat_dir: str):
    try:
        import xgrammar  # noqa: F401
    except ImportError:
        # The reference tokenizer imports xgrammar for grammar-constrained
        # decoding only; basic encode/chat-template does not use it.
        stub = types.ModuleType("xgrammar")
        stub.TokenizerInfo = object
        sys.modules["xgrammar"] = stub

    from transformers import AutoTokenizer

    ref = AutoTokenizer.from_pretrained(ref_dir, trust_remote_code=True)
    compat = AutoTokenizer.from_pretrained(compat_dir)
    return ref, compat


def _read_prompts(path: str) -> list[str]:
    prompts = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            prompts.append(line)
            continue
        prompts.append(obj["text"] if isinstance(obj, dict) else line)
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference tokenizer directory")
    ap.add_argument("--compat", required=True, help="tokenizer-compat directory")
    ap.add_argument("--prompts", required=True, help="JSONL or one prompt per line")
    ap.add_argument("--chat", action="store_true", help="also compare a chat-template prompt")
    args = ap.parse_args()

    ref, compat = _load_tokenizers(args.ref, args.compat)
    prompts = _read_prompts(args.prompts)
    bad = []
    for i, text in enumerate(prompts):
        a = ref.encode(text, add_special_tokens=False)
        b = compat.encode(text, add_special_tokens=False)
        if a != b:
            bad.append((i, text[:60], a[:12], b[:12]))
    print(f"prompts {len(prompts)} mismatches {len(bad)}")
    for row in bad[:10]:
        print("mismatch", row)

    if args.chat:
        messages = [{"role": "user", "content": "Hello"}]
        a = ref.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        b = compat.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if hasattr(b, "input_ids"):
            b = b["input_ids"]
        elif isinstance(b, dict):
            b = b["input_ids"]
        print("chat_template", "match" if a == b else "MISMATCH")
        if a != b:
            bad.append(("chat", a[:12], b[:12]))

    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
