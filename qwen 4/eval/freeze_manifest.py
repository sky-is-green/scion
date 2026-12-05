#!/usr/bin/env python3
"""Finalize and freeze the qwen4-hard-v1 manifest from the built parts.

Requires:
  qwen4-hard-v1/reasoning.jsonl
  qwen4-hard-v1/coding.jsonl.gz
  qwen4-hard-v1/tools.jsonl
  qwen4-hard-v1/tools_demos.jsonl
  official/lcb40_ids.json
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HARD = ROOT / "qwen4-hard-v1"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_lines(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> int:
    reasoning = load_lines(HARD / "reasoning.jsonl")
    coding = load_lines(HARD / "coding.jsonl.gz")
    tools = load_lines(HARD / "tools.jsonl")
    rows = reasoning + coding + tools
    if not (len(reasoning) == len(coding) == len(tools) == 100):
        raise SystemExit(f"counts: {len(reasoning)}/{len(coding)}/{len(tools)}")

    files = {
        "reasoning": "qwen4-hard-v1/reasoning.jsonl",
        "coding": "qwen4-hard-v1/coding.jsonl.gz",
        "tools": "qwen4-hard-v1/tools.jsonl",
        "tools_demos_grader_only": "qwen4-hard-v1/tools_demos.jsonl",
        "official_lcb40": "official/lcb40_ids.json",
        "screen90": "screen90/ids.json",
        "mtp100": "mtp100/prompts.jsonl",
        "identity50": "mtp100/identity50.jsonl",
        "vision150": "vision150/items.jsonl",
    }
    manifest = {
        "protocol": "qwen4-hard-v1",
        "frozen_at": "2026-12-05",
        "n": len(rows),
        "per_family": {"reasoning": 100, "coding": 100, "tools": 100},
        "items_sha256": hashlib.sha256(
            ("\n".join(sorted(r["id"] for r in rows)) + "\n").encode()).hexdigest(),
        "prompts_sha256": hashlib.sha256(
            ("\n".join(sorted(hashlib.sha256(r["prompt"].encode()).hexdigest()
                              for r in rows)) + "\n").encode()).hexdigest(),
        "sources": {
            "reasoning": {"aime2025": 25, "hmmt2024": 25, "hmmt2025": 25, "math500_l5": 25},
            "coding": {"lcb_v6_stdin": 50, "code_contests_cf_1800_2400": 50},
            "tools": {"calendar": 20, "files": 20, "api": 20, "approval": 20, "tabular": 20},
        },
        "exclusions": {
            "official_aime30": "Maxwell-Jia/AIME_2024 (all 30 ids)",
            "official_lcb40": "official/lcb40_ids.json",
            "screen90": "screen90/ids.json",
        },
        "caps": {"reasoning": 32768, "coding": 32768, "tools": 16384},
        "files_sha256": {name: sha_file(ROOT / rel) for name, rel in files.items()},
        "grader_only_fields": ["tests", "answers", "answer", "expected", "demo", "options",
                               "images are passed to the model; answer keys and tests are not"],
        "dependencies": {
            "reasoning_grader": ["math-verify", "antlr4-python3-runtime==4.11", "sympy"],
            "coding_grader": ["python3 stdlib"],
            "tools_grader": ["python3 stdlib"],
            "vision_grader": ["python3 stdlib"],
        },
        "self_check": {
            "reasoning_reference_pass": "100/100",
            "reasoning_wrong_rejected": "100/100",
            "coding_grader_synthetic": "pass",
            "tools_demo_replay": "100/100",
            "vision_gold_pass": "150/150",
            "vision_wrong_rejected": "spot-checked",
        },
    }
    (HARD / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
