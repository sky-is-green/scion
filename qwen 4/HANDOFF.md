# Handoff — Qwen4-35B prep

**One page. This is a prep dossier, not the 35B project.** The future project
owns the pod, source download, export, sweep, serving and training. Do not run
the 35B pipeline from this folder unless the lane is explicitly reopened.

## Read order

1. `README.md`
2. `ARCHITECTURE.md`
3. `PIPELINE.md`
4. `POD.md`
5. `LOOP-ADAPTER-SCOPE.md`
6. `OPEN-QUESTIONS.md`
7. `PLAN.md`

## What is ready

- Source identified: `Qwen/Qwen4-35B-A3B-FP8`, 60.2 GB, ungated, Apache-2.0.
- Reference config, model card and full FP8 tensor index in `reference/`.
- Scion exporter geometry fixed for Qwen4-35B:
  `ssm.inner=4096`, `state=128`, `time_rank=32`, `group=16`.
- `scion-llama.cpp` registers `Qwen4MoeForConditionalGeneration` for text,
  `--mtp` and `--mmproj`.
- Structure on `scion-test` at `395dbe3`: root `qwen 3.8/` + `qwen 4/`.
  Temporary branches/tag deleted; `main` untouched.
- Qwen4Moe converter patch at `qwen 4/patches/qwen4moe-converter.patch`;
  applies to `scion-llama.cpp` `analysis/ppl-stream`.
- Pipeline/pod/loop-scope docs drafted from the QFN work.

## What is not ready

- No pod/budget; no 60 GB download; no export run.
- MTP export route is unresolved (converter `--mtp` vs extending the exporter).
- Hidden-2048 embedding bridge/Strata pack details need verification.
- `repack_body_kquant.sh` alias (`PTQ1_0` vs `TQ1_0_G128`) needs a pod test.
- Strata `qwen4exp` runtime support for 40 layers/256 experts/PLE 20B needs an
  audit before promising serving.
- Loop adapter core/T/data and runtime route are a scope proposal, not a plan
  to execute.

## First five actions for the 35B project

1. Approve pod/provider/budget; record the rate and max hours.
2. Build `scion-llama.cpp` (`llama-quantize`) and `strata`/`strata-vision` on
   the pod; source `env.sh`.
3. Download the FP8 repo and hash it; do not copy it back locally.
4. Run the ternary text+PLE export; verify 40 blocks, 256 experts, PLE layer 1,
   geometry; then the F16 mmproj.
5. Resolve MTP export/pack and test vision+MTP independently before the body
   sweep.

## Boundaries

- Keep the vision tower F16; do not ternarise it.
- Do not use QFN public adapter results as a Qwen4-35B claim.
- Do not pick the smallest body without a pre-registered tolerance.
- No local 60 GB download; no training/pod without a written approval.
- No edits to the 3.8 lane from this package.

## Key paths

```
$WORK/scion/qwen 4/                 # this dossier
$WORK/scion/qwen 3.8/               # reference suite (inside the scion repo root)
$WORK/scion-llama.cpp/             # shared converter/quantizer (analysis/ppl-stream + patch)
$WORK/strata/                      # shared serving engine (qfn-loop)
$WORK/models-qwen4/                # future pod-side source/outputs
$WORK/scion/qwen 3.8/results/qfn/   # closed QFN loop results
$WORK/scion/qwen 3.8/docs/QFN-LOOP.md
```
