# Qwen4 eval sets — frozen 2026-12-05

`qwen4-hard-v1` is built, self-checked and frozen. The hashes in
`qwen4-hard-v1/manifest.json` are the freeze point; do not edit an item, a
grader or an image after this. A change is a new protocol version.

## Contents

| path | n | purpose |
|---|---|---|
| `qwen4-hard-v1/reasoning.jsonl` | 100 | AIME 2025, HMMT 2024/2025, MATH-500 level 5 |
| `qwen4-hard-v1/coding.jsonl.gz` | 100 | LCB v6 stdin + Codeforces 1800–2400 |
| `qwen4-hard-v1/tools.jsonl` | 100 | calendar/files/api/approval/tabular, 20 each |
| `qwen4-hard-v1/tools_demos.jsonl` | 100 | grader-only reference calls, never shown to a model |
| `official/lcb40_ids.json` | 40 | frozen LCB-40 official subset |
| `screen90/ids.json` | 90 | 30/family screen from `items_r2` |
| `mtp100/prompts.jsonl` | 100 | fixed acceptance prompts |
| `mtp100/identity50.jsonl` | 50 | greedy-identity prompts |
| `vision150/items.jsonl` + `images/` | 150 | 50 DocVQA, 50 ChartQA, 50 MMMU |

All selection is by `sha256(source:id)` order within fixed quotas. No model
outputs were inspected while selecting.

## Exclusions

- AIME 2024 is the official AIME-30; confirm uses AIME 2025 only.
- `official/lcb40_ids.json` is excluded from the confirm coding pool.
- `screen90` is `items_r2`; the confirm set uses fresh benchmark items.
- The MTP prompts are drawn from the public Bonsai-2 test repo and are
  disjoint from the confirm scoring items.

## What the harness may send

- reasoning/coding/tools: only `prompt` (plus `tools` schemas for tools).
- vision: `prompt` and `images`.
- Never send `tests`, `answers`, `answer`, `options`, `expected`, `demo` or
  any file under `qwen4-hard-v1/tools_demos.jsonl`.

## Graders and dependencies

| family | grader | dependency |
|---|---|---|
| reasoning | `graders/grade_math.py` | `math-verify`, `antlr4-python3-runtime==4.11`, `sympy` |
| coding | `graders/run_code.py` | Python 3.10+ stdlib |
| tools | `graders/grade_tools.py` + `graders/tool_envs.py` | stdlib |
| vision | `graders/grade_vision.py` | stdlib |

Coding runs each item's frozen stdin/stdout tests with a per-item timeout.
Tools replay the model's ordered tool calls against a fresh mock environment
and compare the canonical final state with `expected`. Vision uses ANLS for
DocVQA, 5% relaxed numeric accuracy or normalized exact for ChartQA, and
option-letter matching for MMMU.

## Caps

- reasoning: 32768 completion tokens
- coding: 32768
- tools: 16384
- vision: 1024 (MMMU 64)

## Self-check

- 100/100 reasoning reference answers accepted; 100/100 perturbed answers
  rejected.
- 100/100 tool demos replay to the expected state; truncating a demo fails.
- 150/150 vision gold answers accepted.
- Coding grader passes a synthetic correct program and rejects a wrong one.

## Rebuild

```bash
CACHE="$WORK/models-qwen4/eval-cache"
BONSAI="$WORK/bonsai2-27b-test"
python3 "qwen 4/eval/build_sets.py"     --bonsai "$BONSAI"
python3 "qwen 4/eval/build_confirm.py"  --cache "$CACHE"
python3 "qwen 4/eval/build_tools.py"
python3 "qwen 4/eval/build_vision.py"   --cache "$CACHE"
python3 "qwen 4/eval/freeze_manifest.py"
```

The raw downloads are in `models-qwen4/eval-cache` and are not committed.

## Known deviations from `EVAL-SETS.md`

- AIME 2025 stands in for the AIME half of the reasoning quota because AIME
  2024 is reserved for the official AIME-30.
- LCB v6 contributes 50 stdin problems; the Codeforces half comes from
  `deepmind/code_contests` filtered to rating 1800–2400 (LCB v6 itself has no
  Codeforces split).
- Tools are newly generated deterministic tasks in the five required domains,
  not a public benchmark; every reference demo is replay-checked.
