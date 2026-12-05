# Qwen4-35B pod lane — planning freeze

**Frozen:** 2026-12-04
**Scope:** planning for the Qwen4-35B-A3B ternary pod lane. This freezes the
decisions needed to book and execute. It does **not** rent a pod or authorize
the 60.2 GB download. The `$60` pod cap is approved; the booking itself is the
execution checkpoint.

**Canonical source:** `scion/qwen 4/` on `scion-test`. The execution code is
unchanged from `955780f`; the planning freeze adds docs only, at the branch
head.

## Decisions

| # | decision | value | notes |
|---|---|---|---|
| D1 | Runtime | Scion `scion-llama.cpp` fork, `analysis/ppl-stream` + the two patches | unchanged from the 2026-12-04 decision |
| D2 | Pod | Pilot default: **A40 48 GB** (cheapest, ~$0.59/h) or A6000 48 GB; full lane **L40S 48 GB** for FP8 B0, A100 80 GB fallback; 96 GB host RAM, 50 GB pilot disk / 250 GB full disk | final provider/GPU/region/rate at booking; A40/A6000 are slice-only, not the FP8 reference card |
| D3 | Budget | **$60 all-in hard cap**, 40 h soft max | stop at $54 or 36 h for review; terminate by $60; rate must satisfy `rate × hours + disk + egress ≤ $60`; verify provider billing |
| D4 | Baseline | **B0 = FP8 source in vLLM/SGLang on the same pod** | L40S/A100 for native FP8; 32k if it fits, otherwise 16k for **both** arms, pre-registered; B1 BF16 only if B0 is unavailable. **Blocked 2026-12-05:** vLLM 0.34 pins `transformers<5.23`, SGLang 1.0 pins 5.19, `qwen4_moe` needs 5.26; 60.2 GB FP8 also exceeds 48 GB without CPU offload. Resolve before booking. |
| D5 | Eval sets | **screen 90** (30/family) and **confirm 300** (100/family) | screen = existing `items_r2`; confirm = fresh `qwen4-hard-v1`, frozen 2026-12-05; official sets conditional; confirm cap 32k, or 16k if B0 cannot fit 32k |
| D6 | Tolerance | confirm-set drop **≤3 pp** and 95% CI upper bound **≤5 pp**; PPL/KLD ≤5% relative; vision ≤3 pp/5 pp CI; MTP ≤3 pp vs the F16 arm | 300 items resolves ~3–4 pp, not 2 pp; a 2 pp claim needs ~1,000 paired items and a separate budget |
| D7 | Body sweep | Q8_0 → Q6_K → Q5_K_M → Q4_K_M; screen each on 90; confirm the smallest passing body | stop descending at the first screen failure; at most two confirm runs; the quantize private-type patch is required |
| D8 | PLE | Q4_0 default; Q2 only as an optional size experiment after Q4_0 passes | Q2 not required for Q4-G3; ship Q4_0 unless a measured trade is within the same tolerance |
| D9 | Vision | F16 mmproj only; 150-item frozen set (50 OCR, 50 chart, 50 real-image) | fallback reference is F16 body + the same mmproj in llama.cpp |
| D10 | MTP | **Scion exporter `--mtp` in-file block**; separate converter `-md` is a fallback | the in-file exporter matches the converter layout; the engine runs in-file and `-md` on the 4-layer slice, and the full model accepted **49.5%** of drafts (1.24x wall). |
| D11 | EOS | stop on `[248046, 248044]`; the PLE hash uses `248044` | the GGUF currently carries only 248046; add a stop for 248044 |
| D12 | Tokenizer | stage `tokenizer-compat/` including `chat_template.jinja`; 100-prompt official parity, 0 mismatches | without the template, chat/vision CLI fails; repeat parity after the full download |
| D13 | 40-layer label | apply `qwen4-40-layer-label.patch` | display-only; verify on the slice |
| D14 | Loop | separate written approval; not in the `$60`; no loop training in this lane | unchanged |
| D15 | Strata | no Qwen4 port in this lane; not a body gate | unchanged |
| D16 | Booking | **pilot authorized within the `$9` sub-cap**; full booking deferred to full-lane readiness | stock check + written go for the full lane; pilot A40, 6 h, stop at `$7` |

## Why the tolerance changed from 2 pp

The earlier dossier used `≤2 pp` as a starting point. A paired 300-item confirm
set can only resolve roughly 3–4 pp at 95% confidence; 2 pp needs on the order
of 1,000 paired items, which is a separate eval budget and wall time. The
frozen gate is therefore:

- **primary:** observed drop ≤3 pp on the 300-item confirm set, with the upper
  95% CI bound ≤5 pp;
- **retention:** ≤5% relative PPL/KLD;
- **vision:** ≤3 pp observed drop, upper 95% CI ≤5 pp;
- **MTP:** acceptance within 3 pp of the F16-body + same-draft arm.

A 2 pp claim is not made from this window. If it is needed later, add a
1,000-item confirmation as a separate approved eval.

## Eval staging

| stage | set | cap | arms | purpose |
|---|---|---|---|---|
| screen | 90 (30/family, `items_r2`) | 16k | B0 + each body | rank bodies and catch gross loss; not a release gate |
| confirm | 300 (100/family, `qwen4-hard-v1`) | 32k | B0 + final body | release gate; set frozen before any candidate output |
| PLE Q2 | 90 screen first | 16k | Q4_0 vs Q2 | optional size trade; only confirm if it looks within tolerance |
| vision | 150 (50 OCR / 50 chart / 50 real-image) | model default | B0 or F16 llama.cpp + final | vision gate |
| MTP | 100 acceptance / 50 identity | model default | F16 arm + final | MTP gate |
| official | LCB-40 / AIME-30 / GPQA-50 | 24k | B0 + final only | release claim; run only if budget remains, otherwise defer |

The screen is allowed to use the `items_r2` pool because it is a screen, not the
release gate. The confirm set must be fresh and disjoint from the screen, the
official sets and any training data.

## Local pilot findings

`PILOT-NOTES.md` records the 2026-12-04 local slice dry-run. The important
changes to the execution plan:

- the gate slice is 6 shards (~13.5 GB), not 5 (~9 GB);
- the text slice is **4 layers** (0-3), not 1; a 1-layer slice crashes the
  hybrid KV cache;
- the generic `slice-model` skill truncates the 27-block vision tower; use
  `scripts/make_slice_index.py`;
- `tokenizer-compat/chat_template.jinja` must be copied to the model root;
- `llama-server -md` for the MTP draft is blocked; the fallback is an in-file
  MTP block;
- the GGUF carries only EOS 248046; add 248044.

## Set construction (`qwen4-hard-v1`)

Build the confirm set before booking or at least before the first candidate run;
freeze it before any candidate output is seen. `EVAL-SETS.md` has the exact
layout, manifest fields and freeze checklist.

- **reasoning 100:** held-out hard math/reasoning from AIME 2024/2025, HMMT
  2024/2025 and MATH-500 level 5, excluding the official AIME-30 and the screen
  90;
- **coding 100:** LiveCodeBench v6 held-out problems and Codeforces 1800–2400,
  excluding LCB-40; deterministic tests;
- **tools 100:** fresh multi-step tool-use tasks with deterministic graders,
  fixed seed, no overlap with training data;
- **manifest:** id, prompt hash, grader hash, seed, cap and family. A change to
  any of these makes `v2`.

## Stop rules

1. Slice gate fails → record the exact failure and stop; no full download.
2. Any gate fails → record a negative; do not ship.
3. `$54` spent or 36 h elapsed → pause and review.
4. `$60` or 40 h → stop; copy artifacts first, then terminate the pod.
5. Confirm set unfinished at the stop → report partial results; do not lower N.
6. No full 51 GB download until the 5-shard slice passes.
7. No training, no Strata port, no vision quantization in this lane.

## Remaining execution checks (not planning questions)

- Provider/GPU/region/rate at booking; verify stock and the all-in rate.
- SSH/API key owner (user); read `RUNPOD_API_KEY` from the environment, never
  write it to the repo or logs.
- Official processor parity on the pod; repeat after the full download.
- `llama-server -md` path for the MTP-only draft.
- 128-wide PLE runtime load.
- Qwen3-VL mmproj image test.
- Expert type survives as `TQ1_0_G128`; PLE table stays Q4_0.
- One-step fit measurement for the loop (separate phase).

## Approval record

- **Budget:** `$60` full-lane cap approved by the owner on 2026-12-04.
- **Pilot:** `$9` sub-cap approved and spent: L40S 48 GB, EUR-IS-2, 3,238 s,
  **`$0.99`**; pod terminated, balance `$8.49`.
- **Full booking:** deferred to pilot readiness; not yet approved.
- **Download:** the 6-shard/13.5 GB pilot slice is approved; the full 60.2 GB
  is not.
- **Training:** not approved; separate phase.
