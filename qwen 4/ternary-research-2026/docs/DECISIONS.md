# Qwen4 / Scion decisions

The authoritative program decision log is [`SCION-PLAN.md`](SCION-PLAN.md) §4
(PD-1 … PD-16). This file records session-level decisions and user approvals
that are not yet folded into the plan.

| date | id | decision | evidence / note |
|---|---|---|---|
| 2026-12-12 | SESS-001 | Consolidate all Qwen4/Scion planning into `SCION-PLAN.md`. | User request; old plan archived. |
| 2026-12-12 | SESS-002 | Close E2 (LSQ4-matched branch); no pod run for the record. | User: "LSQ4 was already considered not worth doing." |
| 2026-12-12 | SESS-003 | RunPod key already rotated. | User-confirmed. |
| 2026-12-12 | SESS-004 | Do **not** adopt the old GPU guard/run pair. The system-rules path is stale relative to the current engine; confirm the current launch method. | User: "We've advanced the engine since those docs were written." |
| 2026-12-12 | SESS-005 | E5 runs first; E14 is deferred until E5 gives a codec signal. | System rules §1.5/§8.5 and user questions on E14 scope. |
| 2026-12-12 | SESS-006 | E5's correction arm is the **MoE-only** adapter on unified Loom. The both-branch adapter's `attn_out` tensor is unsupported by the engine. | Load failure: `blk.0.attn_out.weight` has no base anchor; Loom has only the `ffn_moe_out` hook. |
| 2026-12-12 | SESS-007 | TTF is a P1 local lead: run E19 (centered GPTQ + ALS + ternary adapters) **before E14**; full Qwen4 TTF conversion (E20) only if E19 wins. | User lead; E19 is local and cheap; E20 is CUDA/Triton, weeks, and PolyForm Noncommercial. |
| 2026-12-12 | SESS-008 | E5 codec-only is the reasoning result: 19/30 AIME. The MoE branch is 16/30 (inside noise) and is a PPL/HS add-on, not an AIME rescue. | E5 paired 30-item run; branch vs codec-only. |
| 2026-12-13 | SESS-009 | E19 is closed negative: conversion-only TTF does not beat Q2_0; do not start E20 without a real-activation probe or a funded recovery plan. E14 is next. | 4-expert probe; GPTQ matches the TTF reference. |
| 2026-12-13 | SESS-010 | Scion training source is full-precision `Qwen/Qwen4-35B-A3B`; FP8 is deployment/eval/probe only. | User correction; FP8 already quantizes expert/dense linears. |
| 2026-12-14 | SESS-011 | Scion uses the uncompressed BF16 PLE table on SSD; gather rows only. Q4 remains Facet/compact deployment. | User: uncompressed PLE is fine on SSD; avoids Q4 error in layer-1 activations. |
| 2026-12-14 | SESS-012 | The S1 ternary representation is centered (`x-μ`) with stored `μWᵀ` gate/up and per-expert down biases; use output error, not weight error, as the fidelity metric. | Layer-0 routed-token error 0.256 centered vs 0.516 uncentered. |
| 2026-12-14 | SESS-013 | Adapter and conversion gains measured on calibration tokens are not the gate; held-out layer-output error is. | The 20.6% calibration-token adapter gain is optimistic; split evaluation is required. |
| 2026-12-14 | SESS-014 | Pack trits as base-3, 5 per byte (1.585 bpw), with fp16 row/column scales; store adapters in the same packed format. | Layer-0 pack is exact and 1.740 bpw including adapters/scales. |
| 2026-12-14 | SESS-015 | Conversion-only is coherent but not reasoning-complete; recovery training is mandatory before the 100-item panel. | Full body runs; 10-item arithmetic 5/10, with near-miss errors. |
| 2026-12-14 | SESS-016 | Calibration data is a first-order lever: use 32k real-activation tokens; 64k is worse, so 32k is the reference. | 8k base PPL 6.041; 32k base PPL 4.989; 64k 5.119; arithmetic 5/10 → 19/20. |
| 2026-12-14 | SESS-017 | Termination is a first-class gate. Conversion-only is coherent but does not emit EOS; recovery must train chat/answer-end logits, not only layer MSE. | Loom and PyTorch both loop to the cap; EOS gap 11–20 logits; panel stopped at 0/100. |
| 2026-12-14 | SESS-018 | The Facet-container splice is packaging-only, not a clean fidelity result. Use the PyTorch BF16-body model for diagnosis/recovery and re-export from the BF16 source after termination is fixed. | Facet body is Q6_K; experts calibrated on BF16 inputs; fold + PTQ1_0 add error. |
| 2026-12-15 | SESS-019 | Revise the EOS hypothesis: at a real answer end the centered student's EOS deficit is ~1–2 logits (median 1.88 vs teacher 1.12), not 11–20. Run free-run (centered vs fold) and self-consistent-ending diagnostics before any EOS training; recovery target is a ~2–3 logit margin, not a large boost. | S1-035 teacher-forced diagnostic (32 gold answers); 11–20 gap was mid-prose on a raw prompt. |
| 2026-12-15 | SESS-020 | A2 confirms a conversion-induced EOS deficit: on Facet-generated endings the BF16 teacher is EOS rank-1 16/16 (gap 0), centered student median gap 1.88 (rank-1 2/16), fold 3.06 (0/16); free-run stops 0/8 in both. Proceed to last-layer EOS recovery trained on true answer ends with intermediate-sentence negatives; a uniform logit boost is a probe only, not the fix. | S1-036 free-run probe; S1-037 Facet control + A2 diagnostic. |
| 2026-12-15 | SESS-021 | EOS recovery works in PyTorch packed form (ternarized v2 adapters: held-out FINAL 23/24, free-run 8/8 stop, PPL 5.008) but does **not** survive current GGUF PTQ export to Loom (0/6 stop, think loops). Do not run the panel on PTQ exports; deployment needs PTQ-quantified degradation measurement, PTQ-aware recovery, or a native ternary Loom runtime. | S1-038…040 training/pack/export experiments. |
| 2026-12-17 | SESS-022 | Adopt decision-gradient allocation as the Scion mixed-precision framework: rank experts by `\|⟨∂L/∂y, Δy⟩\|` on the EOS/concluding loss, allocate per-expert tiers {base-3 ternary + separate fold, merged 9-level, fp16}. Confirmed out-of-sample (24/24 paired wins vs equal-byte random); error-energy ranking rejected; merged 3-level ruled out. Deployment path: native ternary container in Loom, top-16 routing. | S1-044…047; `TERNARY-GSQ-DESIGN.md`. |
| 2026-12-17 | SESS-023 | Native Loom runtime validated; the deployment artifact is all-T0 exact ternary + fold epilogue (no q9 upgrades) + layer-39 rank-16 adapter epilogue, top-16 routing. Merged 9-level q9 upgrades are rejected for now (fold rank-1 outliers make them worse than exact T0). | S1-048/049 Loom smokes + PyTorch variant study. |

## Pending approvals

- E5 full F16 export (~70 GB, local).
- E14 download (~32 GB) and runtime route (local ROCm MoE port vs CUDA pod).
