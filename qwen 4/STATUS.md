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
- **Planning freeze:** `DECISIONS.md` records the `$60` cap, L40S/A100
  envelope, B0 on the same pod, 90/300 eval staging, and the 3 pp/5 pp CI
  tolerance.

## Local pilot (2026-12-04)

`PILOT-NOTES.md` records the free local dry-run. Headlines:

- 6-shard slice (~13.5 GB), 4-layer text slice; 1-layer crashes the hybrid
  KV cache.
- Text 4l, Q6_K repack, and mmproj/vision CLI pass locally.
- MTP `-md` is blocked: draft `n_embd_out` vs target `n_embd_nextn` assert,
  then a null `out_ids` buffer on first decode; fallback is in-file MTP.
- Chat template must be copied to the model root; EOS needs 248044 too.
- New patches: converter map, private-type validation; experimental MTP width.
- New scripts: `scripts/make_slice_index.py`, `scripts/local_slice_pilot.sh`.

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

- **Booking:** provider/GPU/region/rate deferred to pilot readiness; written go
  required. The `$60` cap is approved.
- No pod, no 60.2 GB full source, no full export, no quant sweep, no serving.
- `qwen4-hard-v1` confirm set not built/frozen yet; screen 90 reuses
  `items_r2`.
- Tokenizer parity on the pod with the official processor.
- CUDA build, 4-layer slice and `case 40` label on the pod; MTP `-md` blocked.
- 128-wide PLE runtime load; PLE table not in the 6-shard slice.
- Strata Qwen4 port (separate project).
- Loop core band/T/data and runtime route are a scope proposal only; separate
  approval.

## Next

1. Build and freeze `qwen4-hard-v1`; freeze the vision and MTP sets.
2. Run the pod pilot with the 6-shard 4-layer slice on the cheapest 48 GB card;
   validate the CUDA build, text, vision and the MTP fallback.
3. When the full lane is pilot-ready, verify stock/rate against the `$60`
   formula, approve the booking in writing, then run the full slice gate.
