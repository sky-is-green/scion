# 4 Qwen prep plan (draft, not authorized for 35B execution)

**This lane prepares; the future Qwen4-35B project executes.** The prep is done
when the dossier is complete, the source/pipeline is unambiguous, and the loop
scope is written. No pod, download, export, training or 35B eval runs from here
without a new written decision.

## Deliverables

| id | deliverable | owner | status |
|---|---|---|---|
| P0 | Architecture/tensor map + reference config/index | prep lane | **done** |
| P1 | Scion pipeline runbook (text/PLE/MTP/vision/repack/pack) | prep lane | **done (draft)** |
| P2 | Pod spec, cost, stages, approval gates | prep lane | **done (draft)** |
| P3 | Loop-adapter scope based on QFN | prep lane | **draft** |
| P4 | Open questions + handoff | prep lane | **done** |

## Prep gates

- **P-G0:** dossier complete; no contradictions; branches pushed. **Pass.**
- **P-G1:** a reader can start the 35B project from `HANDOFF.md` without asking
  where the source, exporter, converter or MTP/vision paths are.
- **P-G2:** the 35B project accepts the pod spec/budget and the MTP/vision
  requirements.

## Proposed 35B project plan (future owner, draft)

1. **Q4-P0 — pod + source.** Rent the approved pod; download FP8; build
   `scion-llama.cpp`/`strata`; hash the source.
2. **Q4-P1 — text/PLE.** Ternary export with `qwen4exp_export.py`; verify 40
   blocks, 256 experts, PLE layer 1, geometry.
3. **Q4-P2 — MTP + vision.** Export/pack the 1-layer MTP; export F16 mmproj;
   verify image and draft acceptance.
4. **Q4-P3 — body/PLE sweep.** Q8_0→Q4_K_M; PLE Q4→Q2; score PPL/KLD, hard-90/
   subset-30, LCB/AIME/GPQA, vision, MTP; pick the Pareto point.
5. **Q4-P4 — serve.** Strata pack + config; text/vision/MTP; 32k→64k; memory.
6. **Q4-P5 — loop (separate approval).** Runtime audit, adapter port, one-step
   fit, short SFT, paired T=1/T=2 eval.

## Proposed 35B gates

| gate | criterion |
|---|---|
| Q4-G0 | source + pod + build; no local 60 GB |
| Q4-G1 | ternary text+PLE loads; 40/256/PLE verified; finite forward |
| Q4-G2 | vision and MTP each work independently |
| Q4-G3 | body/PLE sweep picks a Pareto point within the quality tolerance |
| Q4-G4 | Strata serves text+vision+MTP at 32k without OOM |
| Q4-G5 | loop one-step fits; T=1 exact; T=2 coherent (separate approval) |

## Quality tolerance (to be pre-registered by the 35B project)

Do not pick “smallest” without a fixed tolerance. Suggested starting point:

- no >2 pp drop on the hard paired set vs the F16 body;
- no >5% relative PPL/KLD degradation;
- vision accuracy within noise;
- MTP acceptance within 3–5 points of F16.

The 35B project must freeze these before seeing the sweep results.

## Not in scope for this prep lane

- Renting a pod, downloading 60.2 GB, exporting, quantising, serving, training.
- Editing the 3.8 lane or the QFN results.
- Claiming a Qwen4-35B result.
