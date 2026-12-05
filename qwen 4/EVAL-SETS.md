# Qwen4-35B eval set freeze — `qwen4-hard-v1`

**Status (2026-12-05): built, self-checked and frozen.** The sets live under
`qwen 4/eval/`; `qwen 4/eval/qwen4-hard-v1/manifest.json` carries the freeze
hashes and counts. See `qwen 4/eval/README.md` for the exact sources,
exclusions, grader dependencies and rebuild commands. This section remains the
construction spec.

Built: confirm 300 (100 reasoning, 100 coding, 100 tools), screen 90,
vision 150, MTP 100 + identity 50, and the frozen official LCB-40 ids.
Deviations are recorded in the README (AIME 2025 in confirm because AIME 2024
is the official AIME-30; Codeforces 1800–2400 from `deepmind/code_contests`;
tools are generated deterministic tasks).

## Layout

```
$WORK/scion/qwen 4/eval/
  qwen4-hard-v1/
    manifest.json
    items.jsonl              # id, family, prompt, answer/grader ref
    graders/                 # frozen grader code or payloads
    ids.sha256               # sha256 of the sorted id list
    README.md                # provenance, date, protocol version
  screen90/
    ids.json
  vision150/
    manifest.json
    items.jsonl
    images/
  mtp100/
    prompts.jsonl
    identity50.jsonl
```

## Manifest fields

Every set manifest records:

- `protocol`: `qwen4-hard-v1`;
- `frozen_at`: UTC date/time;
- `source`: benchmark/repo and commit or snapshot;
- `family`: reasoning / coding / tools / vision / mtp;
- `n`: item count;
- `items_sha256`: hash of the sorted `id` list;
- `prompts_sha256`: hash of the normalized prompt file;
- `grader_sha256`: hash of the grader file(s);
- `seed`: sampling seed;
- `cap`: completion cap;
- `exclusions`: screen ids, official ids, training ids;
- `owner`: who froze it.

## Screen 90

- 30 per family from `heldoutlab/bonsai2-27b-test` `items_r2`, ordered by the
  harness `stable_order` (sha256 of item id).
- Store the ids in `screen90/ids.json`; do not edit the harness items.
- 16k completion cap.
- This set is a screen only. It is a superset of the old QFN 30-item subset;
  that is allowed because it is not the release gate.

## Confirm 300 (`qwen4-hard-v1`)

- 100 reasoning: AIME 2024/2025, HMMT 2024/2025, MATH-500 level 5. Exclude the
  official AIME-30 and the screen 90 ids.
- 100 coding: LiveCodeBench v6 held-out and Codeforces 1800–2400. Exclude
  LCB-40. Use deterministic tests; no LLM judge unless the judge is frozen.
- 100 tools: fresh multi-step tasks with deterministic graders, fixed seed.
  Cover at least calendar/file/API/approval/tabular cases. No overlap with the
  screen or training data.
- Freeze the prompt, answer key and grader together. A grader change makes
  `qwen4-hard-v1.1`, not a silent edit.
- 32k completion cap (16k only if the B0 fallback in `EVAL-PROTOCOL.md` is
  triggered; record it).

## Vision 150

- 50 OCR/DocVQA, 50 chart/ChartQA, 50 real-image/MMMU.
- Freeze the image bytes (or a content hash plus a stable download URL) and the
  question/answer/grader per item.
- F16 mmproj only; no tower quantization.
- Primary baseline is B0 vision if the reference runtime supports it; fallback
  is F16 body + the same mmproj in llama.cpp.

## MTP 100 + identity 50

- 100 fixed prompts, disjoint from the confirm scoring items, for acceptance.
- 50 fixed prompts for greedy output identity vs the F16 arm.
- Record the draft path, sampler, target model hash and acceptance formula.
- The gate is acceptance within 3 pp of the F16-body + same-draft arm, plus
  identity where the draft is disabled.

## Freeze checklist

1. Build the set and run every grader on a known-correct and a known-wrong
   answer.
2. Remove any item that leaks an answer in the prompt or is ambiguous.
3. Check the exclusions: screen 90, official ids, training data.
4. Write `manifest.json`, `ids.sha256`, `prompts_sha256`, `grader_sha256`.
5. Commit the set (or its manifest + download recipe) under `qwen 4/eval/`.
6. Do not inspect candidate outputs before step 5.
7. After the freeze, only a new protocol version may change a prompt, cap or
   grader.

## Power check

The confirm set is 300 paired items. It is powered for a ~3–4 pp difference at
95% confidence, not 2 pp; the exact CI depends on the discordant-pair rate. The
frozen gate is ≤3 pp observed drop with the upper 95% CI ≤5 pp. If the baseline
pass rate is very high or very low, the effective CI may be wider; record it
before the sweep and do not move the margin after seeing results.

## Artifacts to keep

- the frozen manifest, ids, prompts and graders;
- raw per-item JSONL for every arm;
- the summary JSON with the protocol version and hashes;
- truncation/server-error flags and peak VRAM/RSS.
