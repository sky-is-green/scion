# 4 Qwen status

Updated: 2026-12-04
Phase: **prep dossier complete; llama.cpp-first runtime decided. No Qwen4-35B
execution started.**

## Ready

- `README.md`, `HANDOFF.md`, `ARCHITECTURE.md`, `PIPELINE.md`, `POD.md`,
  `LOOP-ADAPTER-SCOPE.md`, `EVAL-PROTOCOL.md`, `OPEN-QUESTIONS.md`, `PLAN.md`.
- `reference/qwen4-35b-fp8-config.json`, `reference/QWEN4-MODEL-CARD.md`,
  `reference/model.safetensors.index.json`, `reference/tensor-inventory.json`.
- Scion exporter geometry fixed for Qwen4-35B (inner 4096, state 128,
  time rank 32, group 16).
- `Qwen4MoeForConditionalGeneration` registered for text/MTP/mmproj.
- MTP route resolved: converter `--mtp` draft; the Scion text export is the
  target.
- Tokenizer: local compat-vs-reference check passed on 100 prompts; stage
  `tokenizer-compat/` before export/conversion.
- Slice gate defined: shards `00011`, `00012`, `00031`, `00032`, `00033`
  (~9 GB) for layer 0, embed, head, MTP and vision.
- Local geometry check: the saved config builds a meta `Qwen4ExpTextModel` at
  55.01B text+PLE parameters (20.48B PLE), 40 layers, 256 experts, hidden 2048.
  No weights downloaded.
- Local loop wiring test passes:
  `qwen 4/tests/test_qwen4_loop_tiny.py` (T=1 bit-exact, T=2
  forward/backward, adapter-only grads, config fallback). CPU/random weights,
  not a quality result.
- Local converter mapping test passes:
  `qwen 4/tests/test_converter_mappings.py` (MTP and vision names).
- Shared `moe/qwen4exp_proxy.py` has a Qwen4 config fallback; the QFN
  `AutoConfig` path is unchanged.
- `repack_body_kquant.sh` uses `TQ1_0_G128`; `PTQ1_0` was only the legacy
  gguf-py enum name.
- Structure pushed to `scion-test`; `main` untouched.
- Qwen4Moe converter patch preserved at `qwen 4/patches/qwen4moe-converter.patch`;
  applies to `scion-llama.cpp` `analysis/ppl-stream`.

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

- No pod, no 60.2 GB download, no export, no quant sweep, no serving.
- Tokenizer parity on the pod with the official processor.
- `case 40` label and one-layer slice; `llama-server -md` for the MTP draft.
- PLE Q2 threshold; verify the repacked expert type on the slice.
- Strata Qwen4 port (separate project).
- Loop core band/T/data and runtime route are a scope proposal only.

## Next

Review the updated `PLAN.md`, `PIPELINE.md`, `POD.md`, `OPEN-QUESTIONS.md` and
`LOOP-ADAPTER-SCOPE.md`. The future 35B project decides pod/provider/budget; this
prep lane does not execute the 35B run.
