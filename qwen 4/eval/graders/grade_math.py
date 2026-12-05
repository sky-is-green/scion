#!/usr/bin/env python3
"""Frozen math grader for qwen4-hard-v1 reasoning items.

Dependencies: sympy, math-verify, antlr4-python3-runtime==4.11.
The grader is deliberately answer-only: the item prompt tells the model to put
the final answer in \\boxed{...}; the extractor also accepts a final line or
"answer is ...".
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _balanced_braces(text: str, start: int) -> str | None:
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    return None


def extract_prediction(text: str) -> str:
    text = text.strip()
    # last \boxed{...}
    idx = text.rfind("\\boxed")
    if idx >= 0:
        brace = text.find("{", idx)
        if brace >= 0:
            val = _balanced_braces(text, brace)
            if val is not None:
                return val.strip()
    # "answer is X" / "final answer: X"
    m = list(re.finditer(r"(?:final\s+answer|answer)\s*(?:is|:)\s*(.+)", text, re.I))
    if m:
        return m[-1].group(1).strip().strip(".$ ")
    # last non-empty line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip(".$ ") if lines else ""


def _normalize(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\s+", " ", s)
    return s


def grade_answer(gold: str, pred: str) -> bool:
    gold, pred = _normalize(gold), _normalize(pred)
    if not pred:
        return False
    # fast path: plain integers / decimals / simple fractions
    def as_float(x: str):
        try:
            return float(x)
        except ValueError:
            return None
    gf, pf = as_float(gold), as_float(pred)
    if gf is not None and pf is not None:
        return abs(gf - pf) < 1e-9
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold + "$"), parse("$" + pred + "$")))
    except Exception:
        return gold == pred


def grade(item: dict, response: str) -> dict:
    pred = extract_prediction(response)
    ok = grade_answer(str(item["answer"]), pred)
    return {"id": item["id"], "correct": ok, "prediction": pred,
            "gold": str(item["answer"])}


def main() -> int:
    import json
    if len(sys.argv) != 3:
        print("usage: grade_math.py items.jsonl response.txt", file=sys.stderr)
        return 2
    items = [json.loads(l) for l in Path(sys.argv[1]).open()]
    response = Path(sys.argv[2]).read_text()
    # single-item CLI: item id is taken from QWEN4_ITEM_ID when set
    import os
    iid = os.environ.get("QWEN4_ITEM_ID")
    item = next((it for it in items if it["id"] == iid), items[0])
    print(json.dumps(grade(item, response)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
