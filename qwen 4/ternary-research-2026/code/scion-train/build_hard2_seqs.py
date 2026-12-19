import os
"""Tokenize the hard2 Facet trace corpus into cache-ready sequences.

Same format as build_reasoning_seqs.py: prompt = chat template (thinking on),
then reasoning + </think> + content + EOS. Correct traces only.
Writes s1/reasoning-cache-seqs-hard2.json.
"""
import json
import sys
from pathlib import Path

WORK = Path(os.environ.get("SCION_WORK", "work"))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))
from transformers import AutoTokenizer  # noqa: E402

OUT = WORK / "scion-train-qwen4-2026-12/s1/reasoning-cache-seqs-hard2.json"
IN = WORK / "scion-train-qwen4-2026-12/s1/facet-hard2-corpus.json"
EOS = 248046


def main():
    tok = AutoTokenizer.from_pretrained(str(WORK / "models-qwen4/qwen4-35b-bf16"), trust_remote_code=True)
    rows = json.load(open(IN))
    seqs = []
    for r in rows:
        if not r.get("correct"):
            continue
        content = r.get("content") or ""
        if not content.strip():
            continue
        question = r["question"]
        prompt = tok.apply_chat_template([{"role": "user", "content": question}],
                                         tokenize=False, add_generation_prompt=True)
        full = prompt + (r.get("reasoning") or "") + "</think>" + content
        ids = tok(full, add_special_tokens=False).input_ids + [EOS]
        seqs.append({"idx": len(seqs), "source": "hard2", "split": r["split"],
                     "question": question, "ids": ids})
    lens = [len(s["ids"]) for s in seqs]
    from collections import Counter
    print("seqs", len(seqs), "tokens", sum(lens),
          "len mean", sum(lens) / len(lens), "max", max(lens))
    print(Counter(s["split"] for s in seqs))
    print("train tokens", sum(len(s["ids"]) for s in seqs if s["split"] == "train"),
          "heldout tokens", sum(len(s["ids"]) for s in seqs if s["split"] == "heldout"))
    OUT.write_text(json.dumps(seqs))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
