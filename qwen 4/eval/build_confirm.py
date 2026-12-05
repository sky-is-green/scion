#!/usr/bin/env python3
"""Build the fresh qwen4-hard-v1 confirm set and the official LCB-40 ids.

Sources (all public, downloaded into models-qwen4/eval-cache):
  reasoning  25 AIME 2025 + 25 HMMT 2024 + 25 HMMT 2025 + 25 MATH-500 level 5
  coding     50 LiveCodeBench v6 stdin problems + 50 Codeforces 1800-2400

AIME 2024 is the official AIME-30 and is excluded from confirm. The official
LCB-40 ids are frozen here and excluded from confirm. Selection is by
sha256(source:id) order within each quota, not by inspecting model outputs.

Usage:
  python3 "qwen 4/eval/build_confirm.py" --cache /path/to/eval-cache
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pickle
import zlib
from pathlib import Path

import pandas as pd

FAMILIES = ("reasoning", "coding", "tools")
CAP = 32768


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def take_sorted(rows, key, n):
    return sorted(rows, key=lambda r: h(key(r)))[:n]


def build_reasoning(cache: Path, out: Path):
    items = []

    aime = pd.read_parquet(cache / "aime2025_data.parquet")
    for _, r in aime.iterrows():
        items.append({
            "id": f"reasoning:aime2025:{int(r['id'])}",
            "source": "aime2025", "prompt": str(r["problem"]).strip(),
            "answer": str(r["answer"]).strip(), "answer_type": "numeric",
            "url": str(r.get("url", "")),
        })

    for name in ("hmmt2024", "hmmt2025"):
        df = pd.read_parquet(cache / f"{name}.parquet")
        for _, r in df.iterrows():
            items.append({
                "id": f"reasoning:{name}:{int(r['problem_idx'])}",
                "source": name, "prompt": str(r["problem"]).strip(),
                "answer": str(r["answer"]).strip(), "answer_type": "numeric",
            })

    math = [json.loads(line) for line in (cache / "math500.jsonl").open()]
    for r in math:
        if int(r["level"]) != 5:
            continue
        items.append({
            "id": f"reasoning:math500:{r['unique_id']}",
            "source": "math500_l5", "prompt": str(r["problem"]).strip(),
            "answer": str(r["answer"]).strip(), "answer_type": "latex",
            "subject": r["subject"],
        })

    quotas = {"aime2025": 25, "hmmt2024": 25, "hmmt2025": 25, "math500_l5": 25}
    chosen = []
    for src, n in quotas.items():
        pool = [it for it in items if it["source"] == src]
        if len(pool) < n:
            raise SystemExit(f"{src}: only {len(pool)} items, need {n}")
        chosen.extend(take_sorted(pool, lambda it: it["id"], n))

    for it in chosen:
        if it["source"] == "math500_l5":
            it["answer_type"] = "latex"
        it["family"] = "reasoning"
        it["grader"] = "graders/grade_math.py"
        it["cap"] = CAP
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "reasoning.jsonl", chosen)
    return chosen


def lcb_tests(row):
    tests = []
    pub = json.loads(row["public_test_cases"])
    for t in pub:
        if t.get("testtype") == "stdin":
            tests.append({"input": t["input"], "output": t["output"], "type": "stdin"})
    priv_raw = row.get("private_test_cases") or ""
    if priv_raw:
        try:
            raw = zlib.decompress(base64.b64decode(priv_raw + "=" * ((4 - len(priv_raw) % 4) % 4)))
            priv = pickle.loads(raw)
            if isinstance(priv, str):
                priv = json.loads(priv)
            for t in priv:
                if t.get("testtype") == "stdin":
                    tests.append({"input": t["input"], "output": t["output"], "type": "stdin"})
        except Exception:
            pass
    return tests


def build_coding(cache: Path, out: Path, official: Path):
    # ---- official LCB-40 (frozen here; excluded from confirm) -------------
    lcb = [json.loads(line) for line in (cache / "lcb_v6.jsonl").open()]
    lcb_by_id = {r["question_id"]: r for r in lcb}
    lcb40 = take_sorted(lcb, lambda r: r["question_id"], 40)
    official.mkdir(parents=True, exist_ok=True)
    (official / "lcb40_ids.json").write_text(json.dumps({
        "protocol": "qwen4-official-lcb40",
        "frozen_at": "2026-12-05",
        "source": "livecodebench/code_generation_lite test6.jsonl (v6 release)",
        "n": 40,
        "ids": [r["question_id"] for r in lcb40],
        "ids_sha256": h("\n".join(sorted(r["question_id"] for r in lcb40)) + "\n"),
    }, indent=2) + "\n")
    lcb40_ids = {r["question_id"] for r in lcb40}

    # ---- 50 LCB v6 stdin problems, excluding the official 40 --------------
    lcb_pool = []
    for r in lcb:
        if r["question_id"] in lcb40_ids or r["platform"] != "atcoder":
            continue
        tests = lcb_tests(r)
        if len(tests) < 3:
            continue
        prompt = r["question_content"].strip()
        if r["starter_code"].strip():
            prompt += "\n\nStarter code:\n```python\n" + r["starter_code"].strip() + "\n```"
        prompt += "\n\nRead from standard input and write to standard output."
        lcb_pool.append({
            "id": f"coding:lcb:{r['question_id']}",
            "source": "lcb_v6", "platform": r["platform"],
            "prompt": prompt,
            "tests": tests[:30],
            "entry": "stdin", "time_limit_s": 10,
            "family": "coding", "grader": "graders/run_code.py", "cap": CAP,
        })

    # ---- 50 Codeforces 1800-2400 from deepmind/code_contests --------------
    cc = pd.read_parquet(cache / "code_contests_test.parquet")
    cf_pool = []
    for _, r in cc.iterrows():
        rating = int(r["cf_rating"]) if pd.notna(r["cf_rating"]) else 0
        if not (1800 <= rating <= 2400):
            continue
        if str(r.get("input_file") or "").strip():
            continue
        tests = []
        for field in ("public_tests", "private_tests", "generated_tests"):
            d = r[field]
            if not isinstance(d, dict):
                continue
            for inp, outp in zip(d.get("input", []), d.get("output", [])):
                tests.append({"input": str(inp), "output": str(outp), "type": "stdin"})
                if len(tests) >= 30:
                    break
            if len(tests) >= 30:
                break
        if len(tests) < 3:
            continue
        tl = r.get("time_limit") or {}
        seconds = int(tl.get("seconds", 2)) if isinstance(tl, dict) else 2
        mem = r.get("memory_limit_bytes")
        cf_pool.append({
            "id": f"coding:cf:{r['name'].replace(' ', '_')}",
            "source": "code_contests", "platform": "codeforces",
            "rating": rating,
            "prompt": str(r["description"]).strip() + "\n\nRead from standard input and write to standard output.",
            "tests": tests,
            "entry": "stdin", "time_limit_s": max(2, min(seconds, 10)),
            "memory_limit_mb": int(mem) // (1024 * 1024) if pd.notna(mem) else 256,
            "family": "coding", "grader": "graders/run_code.py", "cap": CAP,
        })

    chosen = take_sorted(lcb_pool, lambda it: it["id"], 50) + take_sorted(cf_pool, lambda it: it["id"], 50)
    if len(chosen) != 100:
        raise SystemExit(f"coding selection produced {len(chosen)}, need 100")
    write_jsonl(out / "coding.jsonl", chosen)
    return chosen, lcb40


def write_jsonl(path: Path, rows):
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path,
                    default=Path("/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/models-qwen4/eval-cache"))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "qwen4-hard-v1")
    args = ap.parse_args()

    reason = build_reasoning(args.cache, args.out)
    code, lcb40 = build_coding(args.cache, args.out, Path(__file__).resolve().parent / "official")

    all_rows = reason + code
    manifest = {
        "protocol": "qwen4-hard-v1",
        "frozen_at": "2026-12-05",
        "n": len(all_rows),
        "per_family": {"reasoning": len(reason), "coding": len(code)},
        "items_sha256": h("\n".join(sorted(r["id"] for r in all_rows)) + "\n"),
        "prompts_sha256": h("\n".join(sorted(h(r["prompt"]) for r in all_rows)) + "\n"),
        "sources": {
            "reasoning": {"aime2025": 25, "hmmt2024": 25, "hmmt2025": 25, "math500_l5": 25},
            "coding": {"lcb_v6": 50, "code_contests_cf_1800_2400": 50},
        },
        "exclusions": {
            "official_aime30": "Maxwell-Jia/AIME_2024 (all 30 ids)",
            "official_lcb40": "official/lcb40_ids.json (frozen 2026-12-05)",
            "screen90": "screen90/ids.json",
        },
        "caps": {"reasoning": 32768, "coding": 32768},
        "note": "tools100 is built separately by build_tools.py",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
