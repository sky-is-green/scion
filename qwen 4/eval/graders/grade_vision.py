#!/usr/bin/env python3
"""Frozen vision grader for qwen4-vision150.

DocVQA: ANLS (average normalized Levenshtein similarity), threshold 0.5.
ChartQA: relaxed numeric accuracy (5%) or normalized exact match.
MMMU: option-letter match.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9.]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, answers: list[str]) -> float:
    p = _norm(pred)
    best = 0.0
    for a in answers:
        g = _norm(a)
        if not p and not g:
            best = max(best, 1.0)
            continue
        best = max(best, 1.0 - _lev(p, g) / max(len(p), len(g), 1))
    return best


def _number(s: str):
    s = s.replace(",", "").replace("$", "").strip()
    m = re.fullmatch(r"-?\d+(?:\.\d+)?%?", s)
    if not m:
        return None
    return float(s.rstrip("%"))


def chart_correct(pred: str, gold: str) -> bool:
    pn, gn = _number(pred), _number(gold)
    if pn is not None and gn is not None:
        return abs(pn - gn) <= 0.05 * max(1.0, abs(gn))
    return _norm(pred) == _norm(gold)


def grade(item: dict, response: str) -> dict:
    subset = item["subset"]
    if subset == "docvqa":
        score = anls(response, item["answers"])
        ok = score >= 0.5
        return {"id": item["id"], "correct": ok, "score": round(score, 4)}
    if subset == "chartqa":
        ok = chart_correct(response, item["answer"])
        return {"id": item["id"], "correct": ok, "prediction": response.strip()}
    if subset == "mmmu":
        m = re.findall(r"\b([A-J])\b", response.upper())
        pred = m[-1] if m else ""
        ok = pred == item["answer"].upper()
        return {"id": item["id"], "correct": ok, "prediction": pred}
    raise KeyError(subset)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: grade_vision.py items.jsonl response.txt", file=sys.stderr)
        return 2
    items = [json.loads(l) for l in Path(sys.argv[1]).open()]
    response = Path(sys.argv[2]).read_text()
    import os
    iid = os.environ.get("QWEN4_ITEM_ID")
    item = next((it for it in items if it["id"] == iid), items[0])
    print(json.dumps(grade(item, response)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
