"""Merge Facet trace corpora into cache-ready sequences (tokenized ids).

Sources: easy reasoning (correct only), hard reasoning (correct only),
short facet-corpus train split. Prompt = chat template (thinking on,
effort high) + reasoning + </think> + content + EOS.
Writes s1/reasoning-cache-seqs.json.
"""
import json
import os
import sys
from pathlib import Path

WORK = Path(os.environ.get("SCION_WORK", "work"))
sys.path.insert(0, str(WORK / "scion/qwen 3.8/moe"))
from transformers import AutoTokenizer  # noqa: E402

OUT = WORK / "scion-train-qwen4-2026-12/s1/reasoning-cache-seqs.json"
EOS = 248046


def main():
    tok = AutoTokenizer.from_pretrained(str(WORK / "models-qwen4/qwen4-35b-bf16"), trust_remote_code=True)
    seqs = []

    def add(source, split, question, reasoning, content):
        if not content or not content.strip():
            return
        prompt = tok.apply_chat_template([{"role": "user", "content": question}],
                                         tokenize=False, add_generation_prompt=True)
        full = prompt + (reasoning or "") + "</think>" + content
        ids = tok(full, add_special_tokens=False).input_ids + [EOS]
        seqs.append({"idx": len(seqs), "source": source, "split": split,
                     "question": question, "ids": ids})

    for path, src in ((WORK / "scion-train-qwen4-2026-12/s1/facet-reasoning-corpus.json", "easy"),
                      (WORK / "scion-train-qwen4-2026-12/s1/facet-hard-corpus.json", "hard")):
        rows = json.load(open(path))
        n0 = len(seqs)
        for r in rows:
            if r.get("correct"):
                add(src, r["split"], r["question"], r.get("reasoning", ""), r.get("content", ""))
        print(src, "added", len(seqs) - n0)

    rows = json.load(open(WORK / "scion-train-qwen4-2026-12/s1/facet-corpus.json"))
    n0 = len(seqs)
    for r in rows:
        if r["split"] == "train" and r["finish_reason"] == "stop":
            add("short", "train", r["question"], r.get("reasoning", ""), r.get("content", ""))
    print("short added", len(seqs) - n0)

    lens = [len(s["ids"]) for s in seqs]
    import statistics
    print(f"total seqs {len(seqs)} tokens {sum(lens)} len mean {statistics.mean(lens):.0f} "
          f"median {statistics.median(lens):.0f} max {max(lens)}")
    from collections import Counter
    print(Counter((s["source"], s["split"]) for s in seqs))
    OUT.write_text(json.dumps(seqs))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
