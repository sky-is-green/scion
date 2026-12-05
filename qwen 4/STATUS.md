# 4 Qwen status

Updated: 2026-12-04
Phase: **planning frozen; execution not started. Pod booking deferred to pilot
readiness; `$60` cap approved.**

## Ready

- `README.md`, `HANDOFF.md`, `DECISIONS.md`, `ARCHITECTURE.md`, `PIPELINE.md`,
  `POD.md`, `LOOP-ADAPTER-SCOPE.md`, `EVAL-PROTOCOL.md`, `EVAL-SETS.md`,
  `OPEN-QUESTIONS.md`, `PLAN.md`.
- `reference/qwen4-35b-fp8-config.json`, `reference/QWEN4-MODEL-CARD.md`,
  `reference/model.safetensors.index.json`, `reference/tensor-inventory.json`.
- Scion exporter geometry fixed for Qwen4-35B (inner 4096, state 128,
  time rank 32, group 16).
- `Qwen4MoeForConditionalGeneration` registered for text/MTP/mmproj.
- MTP route resolved: Scion exporter `--mtp` in-file block is primary; the
  engine runs in-file and `-md` on the slice.
- Tokenizer: local compat-vs-reference check passed on 100 prompts; stage
  `tokenizer-compat/` before export/conversion.
- Slice gate defined: shards `00011`, `00012`, `00013`, `00031`, `00032`,
  `00033` (~13.5 GB) for layers 0-3, embed, head, MTP, PLE and vision.
- Local geometry check: the saved config builds a meta `Qwen4ExpTextModel` at
  55.01B text+PLE parameters (20.48B PLE), 40 layers, 256 experts, hidden 2048.
  No weights downloaded.
- Local loop wiring test passed in the CPU-only env (T=1 bit-exact, T=2
  forward/backward, adapter-only grads, config fallback). The current ROCm
  torch env trips a Triton CPU-tensor bug; environment, not model code.
  CPU/random weights, not a quality result.
- Local converter mapping test passes:
  `qwen 4/tests/test_converter_mappings.py` (MTP and vision names).
- Shared `moe/qwen4exp_proxy.py` has a Qwen4 config fallback; the QFN
  `AutoConfig` path is unchanged.
- `repack_body_kquant.sh` uses `TQ1_0_G128`; `PTQ1_0` was only the legacy
  gguf-py enum name.
- Structure pushed to `scion-test`; `main` untouched.
- Qwen4Moe converter patch preserved at `qwen 4/patches/qwen4moe-converter.patch`;
  applies to `scion-llama.cpp` `analysis/ppl-stream`.
- **Planning freeze:** `DECISIONS.md` records the `$60` cap, L40S/A100
  envelope, B0 on the same pod, 90/300 eval staging, and the 3 pp/5 pp CI
  tolerance.

## Local and pod pilot (2026-12-04)

`PILOT-NOTES.md` records both dry-runs. Headlines:

- 6-shard slice (~13.5 GB), 4-layer text slice; 1-layer crashes the hybrid
  KV cache.
- Local: text 4l, Q6_K repack, and mmproj/vision CLI pass.
- Pod: L40S CUDA build passes; 4-layer text generates at 225 tok/s; vision
  encodes in 28 ms; spend `$0.99`, balance `$8.49`, pod terminated.
- MTP runs end-to-end on the 4-layer slice, both in-file (`--mtp`) and with
  `-md`; acceptance is 1/84 there because the slice itself is gibberish.
  Engine fixes are on pushed branch `qwen4-pilot-local` (`9764170c0`).
  Full-model MTP acceptance/speedup is the remaining Q4-G2 item.
- Chat template must be copied to the model root; EOS needs 248044 too.
- New patches: converter map, private-type validation; MTP engine fixes on
  `qwen4-pilot-local` (pushed); PLE export now auto-enables the temp-file
  spool.
- PLE local validation: 4-layer + full 20.48B PLE Q4_0 table exports to
  14.95 GB and loads/generates on CPU (145 tensors, 21.3 GB peak export RSS).
- Eval sets built and frozen (`qwen 4/eval/`): confirm 300, screen 90,
  vision 150, MTP 100 + identity 50; `test_eval_sets.py` passes 5/5.
- New scripts: `make_slice_index.py`, `local_slice_pilot.sh`,
  `pod_pilot.sh`.

## Runtime decision

- **llama.cpp-first.** The Scion fork's `qwen4exp.cpp` reads geometry from the
  GGUF; the only obvious QFN hardcode is the `case 48: LLM_TYPE_A3B` label
  (display-only). Apply `patches/qwen4-40-layer-label.patch` and test on the
  slice.
- **Strata is not a Qwen4 runtime.** Static audit, not a measured run: its
  kernels compile 2560 hidden / 48 layers / 640 expert FF / 160-wide PLE and
  the loader refuses Qwen4 geometry. A port is a separate engine project.
- **Loop first in PyTorch.** Serving route decided only if the loop shows
  signal.

## Not started / blocked

- **Full booking:** deferred to full-lane readiness; written go required. The
  `$60` cap is approved; the `$9` pilot is spent ($0.99).
- Pilot pod terminated; no 60.2 GB full source, no full export, no quant
  sweep, no serving.
- Tokenizer parity on the pod with the official processor.
- **MTP:** engine path works on the 4-layer slice (in-file and `-md`); the
  full-model acceptance/speedup measurement has not run.
- Full-model PLE load: the 4-layer PLE slice loads, but the 40-layer model
  with PLE has not run.
- Strata Qwen4 port (separate project).
- Loop core band/T/data and runtime route are a scope proposal only; separate
  approval.

## Next

1. Run the full-model gate session on the pod (export + PLE load + MTP
   acceptance + vision + B0) within the remaining `$8.49`; the local engine
   path and eval sets are ready.
2. If the gate passes, verify stock/rate against the `$60` formula, approve
   the full booking in writing, then run the body sweep.
3. Keep the confirm/vision/MTP sets frozen; any change is a new protocol
   version.
