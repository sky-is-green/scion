#!/usr/bin/env python3
"""Build the 150-item vision set: 50 DocVQA, 50 ChartQA, 50 MMMU.

Images are frozen as bytes under vision150/images/. Items carry the exact
prompt, gold answer(s), subset and grader reference. Selection is by
sha256(item id) within each source.

Usage:
  python3 "qwen 4/eval/build_vision.py" --cache /path/to/eval-cache
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent / "vision150"


def h(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def take(rows, key, n):
    return sorted(rows, key=lambda r: h(key(r)))[:n]


def save_image(blob: dict, path: Path) -> bool:
    data = blob.get("bytes") if isinstance(blob, dict) else None
    if not data:
        return False
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def build_docvqa(cache: Path):
    df = pd.read_parquet(cache / "docvqa_test.parquet")
    rows = []
    for i, r in df.iterrows():
        q = r["query"]
        if isinstance(q, dict):
            q = q.get("en") or next(iter(q.values()))
        answers = [str(a) for a in list(r["answers"])]
        if not answers:
            answers = [str(r["answer"]["text"])]
        rows.append({"key": str(r["id"]), "prompt": str(q), "answers": answers,
                     "image": r["image"], "idx": i})
    chosen = take(rows, lambda r: r["key"], 50)
    items = []
    for r in chosen:
        name = "docvqa_" + re.sub(r"[^A-Za-z0-9_.-]", "_", r["key"]) + ".jpg"
        if not save_image(r["image"], OUT / "images" / name):
            raise SystemExit(f"bad image {r['key']}")
        items.append({
            "id": f"vision:docvqa:{r['key']}", "family": "vision",
            "subset": "docvqa", "prompt": r["prompt"] + "\nAnswer with a short phrase.",
            "images": [f"images/{name}"], "answers": r["answers"],
            "answer_type": "short", "grader": "graders/grade_vision.py", "cap": 1024,
        })
    return items


def build_chartqa(cache: Path):
    df = pd.read_parquet(cache / "chartqa_test.parquet")
    rows = []
    for i, r in df.iterrows():
        label = r["label"]
        label = str(label[0]) if hasattr(label, "__len__") and not isinstance(label, str) else str(label)
        rows.append({"key": f"chartqa_{i:05d}", "prompt": str(r["query"]),
                     "answer": label, "image": r["image"]})
    chosen = take(rows, lambda r: r["key"], 50)
    items = []
    for r in chosen:
        name = r["key"] + ".png"
        if not save_image(r["image"], OUT / "images" / name):
            raise SystemExit(f"bad image {r['key']}")
        items.append({
            "id": f"vision:{r['key']}", "family": "vision", "subset": "chartqa",
            "prompt": r["prompt"] + "\nAnswer with a short phrase or number.",
            "images": [f"images/{name}"], "answer": r["answer"],
            "answer_type": "short", "grader": "graders/grade_vision.py", "cap": 1024,
        })
    return items


def build_mmmu(cache: Path):
    rows = []
    for f in sorted((cache / "mmmu").glob("*.parquet")):
        subject = f.stem
        df = pd.read_parquet(f)
        for _, r in df.iterrows():
            if r["question_type"] != "multiple-choice":
                continue
            if r["image_1"] is None or r["image_2"] is not None:
                continue
            try:
                options = ast.literal_eval(r["options"])
            except Exception:
                continue
            if not isinstance(options, list) or len(options) < 2:
                continue
            rows.append({"key": str(r["id"]), "subject": subject,
                         "question": str(r["question"]), "options": [str(o) for o in options],
                         "answer": str(r["answer"]).strip().upper(),
                         "image": r["image_1"]})
    chosen = take(rows, lambda r: r["key"], 50)
    items = []
    letters = "ABCDEFGHIJ"
    for r in chosen:
        q = re.sub(r"<image\s*1>", "the image", r["question"])
        opts = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(r["options"]))
        name = "mmmu_" + re.sub(r"[^A-Za-z0-9_.-]", "_", r["key"]) + ".png"
        if not save_image(r["image"], OUT / "images" / name):
            raise SystemExit(f"bad image {r['key']}")
        items.append({
            "id": f"vision:mmmu:{r['key']}", "family": "vision", "subset": "mmmu",
            "subject": r["subject"],
            "prompt": q + "\nOptions:\n" + opts + "\nAnswer with the option letter only.",
            "images": [f"images/{name}"], "options": r["options"],
            "answer": r["answer"], "answer_type": "mc",
            "grader": "graders/grade_vision.py", "cap": 64,
        })
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path,
                    default=Path("/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/models-qwen4/eval-cache"))
    args = ap.parse_args()
    items = build_docvqa(args.cache) + build_chartqa(args.cache) + build_mmmu(args.cache)
    if len(items) != 150:
        raise SystemExit(f"expected 150 items, got {len(items)}")
    (OUT / "items.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    manifest = {
        "protocol": "qwen4-vision150",
        "frozen_at": "2026-12-05",
        "n": len(items),
        "subsets": {"docvqa": 50, "chartqa": 50, "mmmu": 50},
        "items_sha256": h("\n".join(sorted(it["id"] for it in items)) + "\n"),
        "images_sha256": h("\n".join(sorted(h((OUT / p).read_bytes().hex())
                                             for it in items for p in it["images"])) + "\n"),
        "sources": ["nielsr/docvqa_1200_examples test", "HuggingFaceM4/ChartQA test", "MMMU/MMMU validation"],
        "cap": 1024,
        "note": "F16 mmproj only; primary baseline B0 vision if the reference runtime supports it",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
