#!/usr/bin/env python3
"""Frozen stdin/stdout code grader for qwen4-hard-v1 coding items.

The item carries a list of deterministic tests. The candidate response is the
last Python code block (or the whole response if there is no fence). Each test
runs the program with the test input on stdin; stdout must match after trailing
whitespace normalization.

Dependencies: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_code(text: str) -> str:
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if fences:
        return fences[-1].strip() + "\n"
    return text.strip() + "\n"


def _norm(s: str) -> str:
    # trailing whitespace and final newlines are irrelevant for these tasks
    return "\n".join(line.rstrip() for line in s.replace("\r\n", "\n").split("\n")).strip()


def run_one(code: str, test: dict, timeout_s: float) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="q4code_") as td:
        src = Path(td) / "main.py"
        src.write_text(code)
        try:
            p = subprocess.run([sys.executable, "-I", str(src)],
                               input=test["input"].encode(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return False, "timeout"
    out = p.stdout.decode(errors="replace")
    exp = test["output"]
    if _norm(out) == _norm(exp):
        return True, "ok"
    return False, f"stdout mismatch: got {out[:200]!r} expected {exp[:200]!r}"


def grade(item: dict, response: str) -> dict:
    code = extract_code(response)
    timeout_s = float(item.get("time_limit_s", 10))
    failures = []
    for i, test in enumerate(item["tests"]):
        ok, why = run_one(code, test, timeout_s)
        if not ok:
            failures.append({"test": i, "why": why})
            break
    return {"id": item["id"], "correct": not failures,
            "tests": len(item["tests"]), "failure": failures[:1]}


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: run_code.py items.jsonl response.txt", file=sys.stderr)
        return 2
    op = gzip.open if sys.argv[1].endswith(".gz") else open
    items = [json.loads(l) for l in op(sys.argv[1], "rt")]
    response = Path(sys.argv[2]).read_text()
    import os
    iid = os.environ.get("QWEN4_ITEM_ID")
    item = next((it for it in items if it["id"] == iid), items[0])
    print(json.dumps(grade(item, response)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
