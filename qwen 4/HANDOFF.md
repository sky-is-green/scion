# Handoff — Qwen4-35B prep

**One page. This is a prep dossier, not the 35B project.** The future project
owns the pod, source download, export, sweep, serving and training. Do not run
the 35B pipeline from this folder unless the lane is explicitly reopened.

**Planning frozen 2026-12-04:** the `$60` pod cap is approved; baseline, eval
staging and tolerance are fixed in `DECISIONS.md`. Booking is deferred to
pilot/dry-run readiness. This is not a download or rent authorization.

## Read order

1. `README.md`
2. `DECISIONS.md`
3. `ARCHITECTURE.md`
4. `PIPELINE.md`
5. `POD.md`
6. `LOOP-ADAPTER-SCOPE.md`
7. `EVAL-PROTOCOL.md`
8. `EVAL-SETS.md`
9. `OPEN-QUESTIONS.md`
10. `PLAN.md`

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
- MTP route: the Scion exporter supports `--mtp` in-file MTP blocks, and the
  engine runs both in-file and `-md` on the 4-layer slice. Full-model
  acceptance/speedup is the remaining gate; engine branch
  `qwen4-pilot-local` (commit `9764170c0`) is pushed.
- Tokenizer: `tokenizer-compat/` is a standard BPE; a local 100-prompt check
  produced identical IDs to the reference `Qwen4Tokenizer`, including special
  tokens and a chat-template prompt.
- Eval sets frozen at `qwen 4/eval/` (confirm 300, screen 90, vision 150,
  MTP 100 + identity 50) with a self-check suite.
- PLE: the exporter streams the 20.48B Q4_0 table with the temp-file spool;
  a 4-layer + PLE slice (14.95 GB) loads and generates on CPU.
- Slice shard set for the cheap gate: `00011`, `00012`, `00013`, `00031`,
  `00032`, `00033` (~13.5 GB) covers a 4-layer text slice (0-3, includes
  layer 3 full attention), embed, head, MTP and vision. A 1-layer slice
  crashes the hybrid KV cache; see `PILOT-NOTES.md`.
- Local slice pilot passed text, vision, Q6_K repack and MTP decode (in-file
  and `-md`). The MTP exporter matches the converter layout.
- Local loop wiring test passed in the CPU-only env: synthetic 4-layer Qwen4
  model, T=1 bit-exact, T=2 forward/backward, adapter-only grads. The current
  ROCm torch env trips a Triton CPU-tensor bug; environment, not model code.
- Pipeline/pod/loop-scope docs drafted from the QFN work.
- Structure on `scion-test`; `main` was not rebased.

## What is not ready

- **Booking:** provider/GPU/region/rate deferred to pilot readiness; the `$60`
  cap is approved, the booking is not.
- No pod; no 60 GB download; no export run.
- Tokenizer parity on the pod with the official processor is still unconfirmed.
- `qwen4exp.cpp` `case 40` label and the 4-layer slice are untested on CUDA.
- Full-model PLE load and MTP acceptance/speedup are unmeasured; local MTP
  decode uses the gibberish 4-layer slice, so acceptance there is not
  meaningful. The 4-layer PLE slice does load and generate.
- Expert-type survival beyond the local Q6_K repack is unconfirmed at full
  size.
- Strata Qwen4 support is not started; it is a separate engine project.
- Loop adapter core/T/data and runtime route are a scope proposal, not a plan
  to execute.

## First five actions for the 35B project

1. Run the full-model gate session: export 40 layers with `--ple q4_0 --mtp`,
   load + PLE, MTP acceptance, vision and B0. Eval sets are frozen; see
   `PILOT-NOTES.md` and `POD.md`.
2. When pilot-ready, verify stock/rate against the `$60` formula, approve the
   booking in writing, create a pod venv with torch for the pod GPU; clone
   `scion-llama.cpp` `qwen4-pilot-local` (`9764170c0`) and `scion`
   `scion-test` (`c6dca1e`); build `llama-quantize`, `llama-cli`,
   `llama-server`, `llama-mtmd-cli`; pin `transformers==5.26.0` and
   `huggingface_hub>=2.4` for native `AutoModel`.
3. Download the full source and stage `tokenizer-compat/` (including
   `chat_template.jinja`); export the 40-layer ternary text+PLE+MTP GGUF and
   the F16 mmproj.
4. Run the ternary text+PLE export with `--mtp`; verify 41 blocks (40 + MTP),
   256 experts, PLE layer 1, 128-wide rows, `nextn_predict_layers=1` and the
   geometry; then the F16 mmproj.
5. Measure vision+MTP independently on the full model before the body sweep;
   then screen body/PLE on 90 and confirm the final body on 300.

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
