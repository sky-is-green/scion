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
6. `EVAL-PROTOCOL.md`
7. `OPEN-QUESTIONS.md`
8. `PLAN.md`

## Runtime decision (2026-12-04)

- **llama.cpp-first** for the base model: the Scion `scion-llama.cpp` fork's
  `qwen4exp.cpp` reads geometry from the GGUF. Apply
  `patches/qwen4-40-layer-label.patch` (display-only) and verify on a slice.
- **Strata is not a Qwen4 runtime.** Static audit: its kernels compile QFN
  geometry and the loader rejects 2048 hidden / 40 layers; its PLE reader is
  160-wide. A Qwen4 port is a separate engine project, not a body gate.
- **Loop first in PyTorch.** Decide the serving route only if the loop shows
  signal.

## What is ready

- Source identified: `Qwen/Qwen4-35B-A3B-FP8`, 60.2 GB, ungated, Apache-2.0.
- Reference config, model card and full FP8 tensor index in `reference/`.
- Local meta check: the saved config builds 55.01B text+PLE parameters
  (20.48B PLE), 40 layers, 256 experts, hidden 2048; no weights downloaded.
- Scion exporter geometry fixed for Qwen4-35B:
  `ssm.inner=4096`, `state=128`, `time_rank=32`, `group=16`.
- `scion-llama.cpp` registers `Qwen4MoeForConditionalGeneration` for text,
  `--mtp` and `--mmproj`; the patch is at
  `qwen 4/patches/qwen4moe-converter.patch`.
- MTP route resolved: converter `--mtp` draft; the Scion text export is the
  target. The `_MTP_EXTRA` mapping covers `mtp.fc_embedding`, `mtp.fc_hidden`
  and `mtp.hyper_connection_mixer`.
- Tokenizer: `tokenizer-compat/` is a standard BPE; a local 100-prompt check
  produced identical IDs to the reference `Qwen4Tokenizer`, including special
  tokens and a chat-template prompt.
- Slice shard set for the cheap gate: `00011`, `00012`, `00031`, `00032`,
  `00033` (~9 GB) covers layer 0, embed, head, MTP and vision.
- Local loop wiring test passes (`tests/test_qwen4_loop_tiny.py`): synthetic
  4-layer Qwen4 model, T=1 bit-exact, T=2 forward/backward, adapter-only grads.
  CPU/random weights, not a quality result.
- Pipeline/pod/loop-scope docs drafted from the QFN work.
- Structure on `scion-test`; `main` was not rebased.

## What is not ready

- No pod/budget; no 60 GB download; no export run.
- Tokenizer parity on the pod with the official processor is still unconfirmed.
- `qwen4exp.cpp` `case 40` label and the one-layer slice are untested.
- `llama-server -md` for the Qwen4 MTP draft is unconfirmed.
- `repack_body_kquant.sh` alias (`PTQ1_0` vs `TQ1_0_G128`) needs a pod test.
- Strata Qwen4 support is not started; it is a separate engine project.
- Loop adapter core/T/data and runtime route are a scope proposal, not a plan
  to execute.

## First five actions for the 35B project

1. Fill in the provider/GPU/rate/max hours in `POD.md`; approve the spend.
2. Create a pod venv with torch for the pod GPU; clone `scion-llama.cpp`
   `analysis/ppl-stream` and apply `qwen4moe-converter.patch` and
   `qwen4-40-layer-label.patch`; build `llama-quantize`, `llama-cli`,
   `llama-server`, `llama-mtmd-cli`; pin `transformers 5.26.0.dev0` for native
   `AutoModel` (the shared proxy has a config fallback).
3. Stage `tokenizer-compat/` and fetch the 5-shard slice; convert a one-layer
   text slice, MTP draft and mmproj; load them in llama.cpp.
4. Run the ternary text+PLE export; verify 40 blocks, 256 experts, PLE layer 1,
   128-wide rows and geometry; then the F16 mmproj.
5. Resolve the MTP `-md` path and test vision+MTP independently before the body
   sweep; then sweep body and PLE.

## Boundaries

- Keep the vision tower F16; do not ternarise it.
- Do not use QFN public adapter results as a Qwen4-35B claim.
- Do not make Strata a Q4 gate; it needs a port first.
- Do not pick the smallest body without a pre-registered tolerance.
- No local 60 GB download; no training/pod without a written approval.
- Do not change the 3.8 release results, cards or weights. Qwen4 compatibility
  fixes in the shared `moe/` modules are allowed and must keep QFN behavior
  unchanged.

## Key paths

```
$WORK/scion/qwen 4/                 # this dossier
$WORK/scion/qwen 3.8/               # reference suite (inside the scion repo root)
$WORK/scion-llama.cpp/             # shared converter/quantizer (analysis/ppl-stream + patch)
$WORK/strata/                      # QFN engine (qfn-loop); not Qwen4-compatible
$WORK/models-qwen4/                # future pod-side source/outputs
$WORK/scion/qwen 3.8/results/qfn/   # closed QFN loop results
$WORK/scion/qwen 3.8/docs/QFN-LOOP.md
```
