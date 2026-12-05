"""Freeze checks for the qwen4 eval sets (2026-12-05).

These tests only read the frozen files; they do not rebuild anything.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).resolve().parents[1] / "eval"
HARD = EVAL / "qwen4-hard-v1"

FILES = {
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


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_manifest_hashes_and_counts():
    m = json.loads((HARD / "manifest.json").read_text())
    assert m["n"] == 300
    assert m["per_family"] == {"reasoning": 100, "coding": 100, "tools": 100}
    assert set(m["files_sha256"]) == set(FILES)
    for name, rel in FILES.items():
        assert sha_file(EVAL / rel) == m["files_sha256"][name], name


def test_counts():
    assert len(load(HARD / "reasoning.jsonl")) == 100
    assert len(load(HARD / "coding.jsonl.gz")) == 100
    assert len(load(HARD / "tools.jsonl")) == 100
    assert len(load(HARD / "tools_demos.jsonl")) == 100
    assert len(json.loads((EVAL / "screen90/ids.json").read_text())["items"]) == 90
    assert len(load(EVAL / "mtp100/prompts.jsonl")) == 100
    assert len(load(EVAL / "mtp100/identity50.jsonl")) == 50
    assert len(load(EVAL / "vision150/items.jsonl")) == 150


def test_tool_demos_replay():
    sys.path.insert(0, str(EVAL / "graders"))
    from grade_tools import grade

    items = {it["id"]: it for it in load(HARD / "tools.jsonl")}
    demos = {d["id"]: d["demo"] for d in load(HARD / "tools_demos.jsonl")}
    assert set(items) == set(demos)
    for iid, item in items.items():
        assert grade(item, demos[iid])["correct"], iid


def test_math_reference_answers():
    pytest.importorskip("math_verify")
    sys.path.insert(0, str(EVAL / "graders"))
    from grade_math import grade

    for item in load(HARD / "reasoning.jsonl"):
        assert grade(item, "\\boxed{" + str(item["answer"]) + "}")["correct"], item["id"]


def test_vision_gold_answers():
    sys.path.insert(0, str(EVAL / "graders"))
    from grade_vision import grade

    for item in load(EVAL / "vision150/items.jsonl"):
        gold = item["answers"][0] if item["subset"] == "docvqa" else item["answer"]
        assert grade(item, gold)["correct"], item["id"]
