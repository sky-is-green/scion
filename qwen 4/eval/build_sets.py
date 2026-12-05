#!/usr/bin/env python3
"""Build the deterministic Qwen4 eval subsets that do not need a download.

Produces:
  screen90/ids.json         30 items per family from items_r2, stable order
  mtp100/prompts.jsonl      100 fixed prompts, balanced across families
  identity50.jsonl          50 fixed prompts, disjoint from mtp100
  manifests + hashes

The public prompt pool is the local Held Out Lab Bonsai-2 test repo
(`bonsai2-27b-test`), rounds 1 and 2. Confirm-set scoring items come from the
separate fresh benchmark pull, so these prompts are disjoint from confirm.

Usage:
  python3 "qwen 4/eval/build_sets.py" --bonsai /path/to/bonsai2-27b-test
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

FAMILIES = ("reasoning", "coding", "tools")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_key(item_id: str) -> str:
    return sha256_text(item_id)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_pool(bonsai: Path):
    """Return (r2_test, r2_all, prompt_pool).

    r2_test: the 30 scored items per family (screen90 candidates).
    prompt_pool: every prompt from rounds 1 and 2, tagged with source/family.
    """
    r2 = {
        "reasoning": load_module(bonsai / "items_r2/reasoning_items.py", "q4_r2_reasoning"),
        "coding": load_module(bonsai / "items_r2/coding_items.py", "q4_r2_coding"),
        "tools": load_module(bonsai / "items_r2/tool_items.py", "q4_r2_tools"),
    }
    r1 = {
        "reasoning": load_module(bonsai / "items/reasoning_items.py", "q4_r1_reasoning"),
        "coding": load_module(bonsai / "items/coding_items.py", "q4_r1_coding"),
        "tools": load_module(bonsai / "items/tool_items.py", "q4_r1_tools"),
    }

    r2_test = {}
    for fam, mod in r2.items():
        items = getattr(mod, "ITEMS", None) or getattr(mod, "TASKS")
        # scored test ids are R01..R30 / C01..C30 / T01..T30; the *P* ids are
        # calibration items.
        test = [it for it in items if not str(it["id"]).startswith(("RP", "CP", "TP"))]
        if len(test) != 30:
            raise SystemExit(f"{fam}: expected 30 scored items, got {len(test)}")
        r2_test[fam] = test

    pool = []
    for round_name, mods in (("r2", r2), ("r1", r1)):
        for fam, mod in mods.items():
            items = getattr(mod, "ITEMS", None) or getattr(mod, "TASKS")
            for it in items:
                pool.append({
                    "id": f"{round_name}:{it['id']}",
                    "family": fam,
                    "prompt": it["prompt"],
                    "source": round_name,
                })
    return r2_test, pool


def build_screen90(r2_test, out: Path):
    items = []
    for fam in FAMILIES:
        for it in sorted(r2_test[fam], key=lambda x: stable_key(x["id"])):
            items.append({"id": it["id"], "family": fam})
    ids = [f'{it["family"]}:{it["id"]}' for it in items]
    manifest = {
        "protocol": "qwen4-screen90",
        "frozen_at": "2026-12-05",
        "source": "heldoutlab/bonsai2-27b-test items_r2 scored test items",
        "family": "reasoning/coding/tools",
        "n": len(items),
        "per_family": 30,
        "items_sha256": sha256_text("\n".join(sorted(ids)) + "\n"),
        "order": "sha256(id) within family",
        "cap": 16384,
        "exclusions": "items_r2 *P calibration ids",
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "ids.json").write_text(json.dumps({"manifest": manifest, "items": items}, indent=2) + "\n")
    return manifest


def build_mtp(pool, out: Path, n_mtp: int = 100, n_identity: int = 50):
    # Balanced deterministic order: stable hash within each family, then
    # interleave reasoning/coding/tools.
    by_family = {fam: sorted([p for p in pool if p["family"] == fam],
                             key=lambda p: stable_key(p["id"])) for fam in FAMILIES}
    ordered = []
    idx = {fam: 0 for fam in FAMILIES}
    while len(ordered) < len(pool):
        progressed = False
        for fam in FAMILIES:
            if idx[fam] < len(by_family[fam]):
                ordered.append(by_family[fam][idx[fam]])
                idx[fam] += 1
                progressed = True
        if not progressed:
            break
    if len(ordered) < n_mtp + n_identity:
        raise SystemExit(f"prompt pool too small: {len(ordered)} < {n_mtp + n_identity}")
    mtp, identity = ordered[:n_mtp], ordered[n_mtp:n_mtp + n_identity]

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("prompts.jsonl", mtp), ("identity50.jsonl", identity)):
        with (out / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "protocol": "qwen4-mtp-v1",
        "frozen_at": "2026-12-05",
        "source": "heldoutlab/bonsai2-27b-test items and items_r2 prompts",
        "n_mtp": len(mtp),
        "n_identity": len(identity),
        "prompts_sha256": sha256_text("\n".join(r["id"] for r in mtp) + "\n"),
        "identity_sha256": sha256_text("\n".join(r["id"] for r in identity) + "\n"),
        "disjoint_from": "qwen4-hard-v1 confirm scoring items (fresh benchmarks)",
        "acceptance_formula": "accepted_drafts / generated_drafts; identity at temperature 0",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonsai", type=Path,
                    default=Path("/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work/bonsai2-27b-test"))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()

    r2_test, pool = load_pool(args.bonsai)
    s = build_screen90(r2_test, args.out / "screen90")
    m = build_mtp(pool, args.out / "mtp100")
    print(json.dumps({"screen90": s, "mtp": m}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
