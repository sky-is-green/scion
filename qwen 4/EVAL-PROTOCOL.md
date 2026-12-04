# Qwen4-35B evaluation protocol (draft)

**Status: proposed, not run.** Freeze ids, prompts, sampling, caps and graders
before any candidate is scored. The QFN 30-item screen is a reference, not the
Qwen4 gate.

## 1. Baselines and arms

| arm | weights | purpose |
|---|---|---|
| B0 | `Qwen/Qwen4-35B-A3B-FP8` in a reference runtime (vLLM/SGLang) | primary baseline |
| B1 | BF16 dequant of the same source | fallback if B0 is unavailable |
| S-body | Scion ternary experts + F16 body + Q4_0 PLE | isolate expert loss |
| S-candidate | ternary experts + body/PLE sweep point | release candidate |
| S-ple2 | candidate with PLE Q2 | PLE size/quality trade |

Every arm uses the same prompts, seeds, caps and graders. B0/B1 and the Scion
arm must be run on the same day or on the same frozen prompt set.

## 2. Sets

- **Hard paired set:** a fresh Qwen4-compatible held-out set, at least 100
  items per family or a pre-registered size with a confidence interval. Do not
  reuse the QFN 30-item screen as the only gate; it cannot resolve 2 pp.
- **Official sets:** LiveCodeBench v6 40-problem subset, AIME 2025 (30),
  GPQA-Diamond (50), at 24k or 32k. Freeze the exact ids before scoring.
- **Long context:** a 32k and a 64k retrieval/long-CoT probe; report separately.
- **Vision:** a frozen image set with OCR/chart/real-image questions; compare
  F16 mmproj only. Do not ternarise the tower.
- **MTP:** draft acceptance and identical greedy output vs no-MTP on the same
  prompts.

The hard set must not overlap the training data or the official sets used for
the release claim.

## 3. Sampling

Use the Qwen4 model card defaults, not the QFN sampling:

- thinking mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`,
  `reasoning_effort=high` (xhigh for the hard set);
- non-thinking mode: `temperature=0.7`, `top_p=0.80`, `top_k=20`,
  `min_p=0.0`;
- context: 32k for the screen; 64k for the long-context check; 1M is native but
  not a release target;
- cap: 32k completion tokens, no early stop except the model's EOS.

Record the exact template/tokenizer version with each run.

## 4. Graders and metrics

- code: unit tests / exact output where available; otherwise the frozen grader
  from the set;
- AIME: integer answer extraction; GPQA: multiple-choice letter;
- vision: exact match or the set's frozen grader;
- MTP: acceptance rate, accepted tokens per step, output identity.

Per item record: correct, completion tokens, wall time, decode tok/s,
truncated, server error, grader payload. Report:

- pass@1 with a paired McNemar exact test and a bootstrap 95% CI;
- median/mean token delta and wall delta vs B0;
- truncation and server-error counts;
- peak VRAM and RSS.

PPL/KLD are retention checks, not the capability gate. Use the same windows and
the same teacher for every arm.

## 5. Freeze and order

1. Freeze the hard set, official ids, prompts, seeds, caps and graders.
2. Run B0/B1 and the no-change control.
3. Run the body sweep; score text only.
4. Add PLE Q2 only if Q4_0 is within tolerance.
5. Run vision and MTP separately.
6. Pick the Pareto point only after all gates pass.

No peeking at candidate outputs before the set file is frozen. Any change to a
prompt, cap or grader makes a new protocol version.

## 6. Tolerance and release gates

Pre-register the tolerance before the sweep. Suggested starting point:

| gate | criterion |
|---|---|
| text | no >2 pp drop on the hard set with a CI that excludes a larger loss |
| retention | no >5% relative PPL/KLD degradation |
| vision | within noise of the F16 mmproj baseline |
| MTP | acceptance within 3–5 points of the source MTP |
| serving | 32k text+vision+MTP without OOM on the chosen pod |

A candidate that misses a gate is recorded as a negative, not silently shipped.
Corrections are trained only if the sweep misses the text gate.

## 7. Artifacts

- raw per-item JSONL for every arm;
- summary JSON with the protocol version and hashes;
- grader payloads and truncation flags;
- serve logs with VRAM/RSS;
- a manifest with the source sha, GGUF hashes and runtime commit.

## 8. Open decisions

1. Which fresh hard set, and its size per family.
2. Whether B0 is available in a reference runtime on the pod, or B1 is the
   baseline.
3. Whether the official sets are scored on the pod or a separate eval box.
4. The exact vision set and grader.
5. The pre-registered sample size/CI for the 2 pp tolerance.
