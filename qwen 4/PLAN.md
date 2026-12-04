# 4 Qwen prep plan (planning frozen 2026-12-04)

**This lane prepares; the future Qwen4-35B project executes.** Planning is
frozen in `DECISIONS.md`: the `$60` pod cap is approved, the baseline and eval
staging are fixed, and the booking is deferred to pilot/dry-run readiness. No
pod, download, export, training or 35B eval runs from here without a new
written decision.

## Runtime decision (2026-12-04)

**llama.cpp-first.** The Qwen4 base model is served by the Scion
`scion-llama.cpp` fork. The fork's `qwen4exp.cpp` reads the geometry from the
GGUF; the only obvious QFN hardcode is the `case 48: LLM_TYPE_A3B` label, which
is display-only. Apply `patches/qwen4-40-layer-label.patch` and verify on a
slice.

**Strata is not a Qwen4 runtime today.** Static audit, not a measured run: its
kernels compile QFN geometry (2560 hidden, 48 layers, 48 GDN V-heads, 640
expert FF) and its PLE reader hardcodes 160-wide rows;
`compiled_geometry_mismatch` refuses Qwen4 at load. A Strata port is a separate
engine project and is **not** a gate for the body.

The loop runtime is also deferred: train/evaluate the loop in PyTorch first, and
decide the serving route only if the loop shows signal.

## Deliverables

| id | deliverable | owner | status |
|---|---|---|---|
| P0 | Architecture/tensor map + reference config/index | prep lane | **done** |
| P1 | Scion pipeline runbook (text/PLE/MTP/vision/repack/serve) | prep lane | **done (draft)** |
| P2 | Pod spec, cost, stages, approval gates | prep lane | **done (frozen $60 envelope; booking deferred)** |
| P3 | Loop-adapter scope based on QFN | prep lane | **draft** |
| P4 | Open questions + handoff | prep lane | **done** |
| P5 | Evaluation protocol (baseline, sets, tolerance) | prep lane | **done (frozen v1)** |
| P6 | Eval set freeze spec (`EVAL-SETS.md`) | prep lane | **done (spec; set not built)** |

## Prep gates

- **P-G0:** dossier complete; no contradictions; branches pushed. **Pass.**
- **P-G1:** a reader can start the 35B project from `HANDOFF.md` without asking
  where the source, exporter, converter, tokenizer or MTP/vision paths are.
- **P-G2:** the 35B project accepts the llama.cpp-first runtime and the
  MTP/vision requirements, and fills in the provider/budget fields in `POD.md`.
  **Pass with booking deferred:** the `$60` cap and the resource envelope are
  frozen; provider/GPU/region/rate are a booking checkpoint.

## Proposed 35B project plan (future owner, frozen)

0. **Q4-P0 — sets + booking + slice.** Build and freeze `qwen4-hard-v1`; verify
   stock/rate against the `$60` cap; book the pod; stage the `tokenizer-compat/`
   BPE; fetch the 5-shard smoke slice (layer 0, MTP, vision, embed, head); build
   `llama-quantize`, `llama-cli`, `llama-server` and `llama-mtmd-cli`; run the
   converter and a one-layer llama.cpp forward before downloading the remaining
   shards.
1. **Q4-P1 — text/PLE.** Ternary export with `qwen4exp_export.py`; verify 40
   blocks, 256 experts, PLE layer 1, 128-wide PLE rows and geometry.
2. **Q4-P2 — MTP + vision.** Export the MTP-only draft with the converter
   (`--mtp`); export the F16 mmproj; verify image and draft acceptance.
3. **Q4-P3 — body/PLE sweep.** Q8_0→Q4_K_M; screen on 90 at 16k; confirm the
   smallest passing body on 300 at 32k per `EVAL-PROTOCOL.md`; PLE Q2 optional
   after Q4_0 passes; pick the Pareto point.
4. **Q4-P4 — serve.** Scion llama.cpp text+vision+MTP; 32k→64k; memory.
5. **Q4-P5 — loop (separate approval).** PyTorch adapter port, one-step fit,
   short SFT, paired T=1/T=2 eval. Serving route decided after signal.

## Proposed 35B gates

| gate | criterion |
|---|---|
| Q4-G0 | source + pod + build + tokenizer parity + 5-shard slice; no local 60 GB |
| Q4-G1 | ternary text+PLE loads in llama.cpp; 40/256/PLE verified; finite forward |
| Q4-G2 | vision and MTP each work independently |
| Q4-G3 | body/PLE sweep picks a Pareto point within the frozen tolerance (300-item confirm: ≤3 pp, CI upper ≤5 pp) |
| Q4-G4 | **Scion llama.cpp** serves text+vision+MTP at 32k without OOM |
| Q4-G5 | loop one-step fits; T=1 exact; T=2 coherent (separate approval) |

Strata is not part of Q4-G4. A Qwen4 Strata port is a post-body decision, not a
release gate.

## Quality tolerance (frozen 2026-12-04)

The baseline is the FP8 source in vLLM/SGLang on the same pod, not a Scion
variant. Also report the F16-body + ternary-expert ablation to separate body
loss from expert loss. The frozen gate is:

- **text:** observed drop ≤3 pp on the 300-item confirm set, upper 95% CI bound
  ≤5 pp. The QFN 30-item screen cannot resolve this and is not the gate. A 2 pp
  claim needs ~1,000 paired items and a separate eval budget;
- **retention:** no >5% relative PPL/KLD degradation;
- **vision:** observed drop ≤3 pp, upper 95% CI ≤5 pp vs the F16 arm;
- **MTP:** acceptance within 3 pp of the F16-body + same-draft arm, greedy
  identity.

The 35B project must not change these after seeing the sweep results.

## Not in scope for this prep lane

- Renting a pod, downloading 60.2 GB, exporting, quantising, serving, training.
- Porting Strata to Qwen4 geometry; that is a separate engine project.
- Editing the 3.8 lane or the QFN results.
- Claiming a Qwen4-35B result.
