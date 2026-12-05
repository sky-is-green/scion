# Qwen4-35B evaluation protocol (frozen v1)

**Status: sets frozen 2026-12-05; candidate gate run; B0 runtime blocked.**
Freeze ids, prompts, sampling, caps and graders before any candidate is
scored. The QFN 30-item screen is a reference, not the Qwen4 gate. See
`DECISIONS.md`, `EVAL-SETS.md` and `qwen 4/eval/README.md`.

## 1. Baselines and arms

| arm | weights | purpose |
|---|---|---|
| B0 | `Qwen/Qwen4-35B-A3B-FP8` in vLLM/SGLang on the same pod | primary baseline |
| B1 | BF16 dequant of the same source | fallback only if B0 is unavailable |
| S-body | Scion ternary experts + F16 body + Q4_0 PLE | isolate expert loss |
| S-candidate | ternary experts + body/PLE sweep point | release candidate |
| S-ple2 | candidate with PLE Q2 | optional PLE size trade |

B0 runs on the same pod as the candidate. Use 32k context if it fits; if it does
not, use **16k for both B0 and the candidate** and record the fallback before
scoring. In that case the confirm-set completion cap is also 16k; the screen
stays 16k. B1 is not a substitute for B0 unless B0 cannot load the Qwen4
architecture in any reference runtime; record that as a blocker.

**B0 status 2026-12-05:** blocked. vLLM 0.34 (latest) requires
`transformers<5.23`; SGLang 1.0 requires 5.19; `qwen4_moe` requires 5.26.
The 60.2 GB FP8 source also exceeds 48 GB VRAM without CPU offload. Do not
run the confirm sweep until a reference runtime is chosen.

Every arm uses the same prompts, seeds, caps and graders. B0 and the Scion
arm must be run on the same frozen prompt set, preferably on the same day.

## 2. Sets

### Screen 90

- 30 items per family (reasoning, coding, tools) from the existing
  `heldoutlab/bonsai2-27b-test` `items_r2` pool, ordered by its stable hash.
- This is a superset of the QFN 30-item screen. It is used **only to rank the
  body sweep and catch gross loss**, not as the release gate.
- 16k completion cap.

### Confirm 300 (`qwen4-hard-v1`)

- 100 items per family, fresh and frozen before any candidate output.
- **Reasoning:** AIME 2024/2025, HMMT 2024/2025 and MATH-500 level 5, excluding
  the official AIME-30 and the screen 90.
- **Coding:** LiveCodeBench v6 held-out problems and Codeforces 1800–2400,
  excluding LCB-40; deterministic tests.
- **Tools:** fresh multi-step tool-use tasks with deterministic graders, fixed
  seed, no overlap with training data.
- Manifest: id, prompt hash, grader hash, seed, cap, family. Any change makes a
  new protocol version.
- 32k completion cap.

The screen is allowed to reuse the `items_r2` pool; the confirm set must be
fresh and disjoint from the screen, the official sets and any training data.

### Official sets

- LiveCodeBench v6 40-problem subset, AIME 2025 (30), GPQA-Diamond (50), at
  24k. Freeze exact ids before scoring.
- Run only B0 and the final candidate, after the confirm gate, if budget and
  time remain. Otherwise defer to a separate approved eval window and mark the
  release claim as "hard-set confirmed; official sets pending".

### Long context

- A 32k and a 64k retrieval/long-CoT probe; report separately. This is a
  serving check, not a capability gate.

### Vision

- 150 frozen items: 50 OCR/DocVQA, 50 chart/ChartQA, 50 real-image/MMMU.
- F16 mmproj only; do not ternarise the tower.
- Primary baseline: B0 vision if vLLM/SGLang supports the Qwen4 vision path.
- Fallback baseline: F16 body + the same mmproj in llama.cpp. In that case the
  gate is "candidate within noise of the F16 arm"; because the mmproj is
  unchanged, this isolates body loss.

### MTP

- 100-prompt acceptance set and 50-prompt greedy-identity set.
- Primary baseline: B0 + source MTP if the reference runtime exposes
  speculative acceptance.
- Fallback baseline: F16 body + the same MTP draft in llama.cpp; gate is
  "candidate acceptance within 3 pp of the F16 arm" and greedy output identity.

## 3. Sampling

Use the Qwen4 model card defaults, not the QFN sampling:

- thinking mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`,
  `reasoning_effort=high` (xhigh for the confirm set if supported);
- non-thinking mode: `temperature=0.7`, `top_p=0.80`, `top_k=20`,
  `min_p=0.0`;
- context: 16k for the screen, 32k for the confirm, 64k for the long-context
  check; 1M is native but not a release target;
- completion cap: 16k screen, 32k confirm, 24k official; no early stop except
  the model's EOS `[248046, 248044]`.

Record the exact template/tokenizer version with each run. The PLE hash uses
`248044`.

## 4. Graders and metrics

- code: unit tests / exact output where available; otherwise the frozen grader
  from the set;
- AIME: integer answer extraction; GPQA: multiple-choice letter;
- vision: exact match/normalized match or the set's frozen grader;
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

1. Freeze the confirm set (`qwen4-hard-v1`), official ids, prompts, seeds, caps
   and graders.
2. Build/verify B0 on the pod; run B0 and the no-change control on the screen.
3. Run the body sweep on the screen; rank Q8_0 → Q6_K → Q5_K_M → Q4_K_M.
4. Run the confirm set on B0 and the smallest body that passed the screen.
5. If the confirm fails, fall back to the next larger body and confirm once
   more; at most two confirm runs.
6. Test PLE Q2 only after Q4_0 passes; it is an optional size trade, not a
   release requirement.
7. Run vision and MTP separately.
8. Run official sets only if budget remains; otherwise defer.
9. Pick the Pareto point only after all required gates pass.

No peeking at candidate outputs before the set file is frozen. Any change to a
prompt, cap or grader makes a new protocol version.

## 6. Tolerance and release gates

**Frozen for the 300-item confirm set.** The `≤2 pp` starting point is revised:
300 paired items resolve roughly 3–4 pp, not 2 pp. A 2 pp claim needs ~1,000
items and a separate eval budget.

| gate | criterion |
|---|---|
| text | observed drop ≤3 pp on the 300-item confirm set, and the upper 95% CI bound ≤5 pp |
| retention | ≤5% relative PPL/KLD degradation |
| vision | observed drop ≤3 pp, upper 95% CI ≤5 pp vs the F16 arm |
| MTP | acceptance within 3 pp of the F16-body + same-draft arm; greedy identity |
| serving | 32k text+vision+MTP without OOM on the chosen pod |

A candidate that misses a gate is recorded as a negative, not silently shipped.
Corrections are trained only if the confirm set misses the text gate and a
separate approval is given.

## 7. Artifacts

- raw per-item JSONL for every arm;
- summary JSON with the protocol version and hashes;
- grader payloads and truncation flags;
- serve logs with VRAM/RSS;
- a manifest with the source sha, GGUF hashes and runtime commit;
- the frozen `qwen4-hard-v1` manifest and all grader files.

## 8. Execution checks (not open planning questions)

1. ~~Which reference runtime build loads Qwen4 FP8~~ **Answered negatively
   2026-12-05:** vLLM 0.34 and SGLang 1.0 pin Transformers before
   `qwen4_moe`; needs a patched runtime, a Transformers 5.26 reference arm, or
   an 80 GB A100 B1 arm.
2. Whether B0 fits 32k on the L40S; if not, the pre-registered 16k fallback.
   On 48 GB the FP8 weights already need CPU offload.
3. Official sets on the pod or a separate eval box; default is "same pod if
   budget remains, otherwise separate".
4. The exact vision set/grader files; freeze before the vision gate.
5. The final confirm-set power check (300 items, 3 pp/5 pp CI).
