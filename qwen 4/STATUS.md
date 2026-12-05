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
  `pod_pilot.sh`, `pod_full_gate.sh`.

## Full-model gate (2026-12-05)

Pod `j71jpe2kdc9dsz`, L40S 48 GB, US-TX-4, 16 vCPU, 188 GB RAM, 200 GB disk,
`$1.09/h`; 3h43m; spend **`$4.15`**, balance **`$4.33`**.

- Full export: 24.50 GB, 41 blocks, 1,054 tensors, 6 `nextn`, 7 PLE tensors,
  PLE table loads. The CPU export took 184 min (93% expert encode), `$3.34`.
- GPU expert encode fix (`c820489`): CPU 7.60 s vs CUDA 0.46 s for 24
  matrices, **16.5x**, **0/5,505,024 byte differences**; a 4-layer GPU
  export takes **28.6 s** and is byte-identical to the CPU full export on
  106 common tensors (3.1 GB).
- Text: 4k **83 tok/s**; 32k loads and generates at **77 tok/s**.
- MTP: **49.5% acceptance** (558/1128), wall 20.5 s vs 25.4 s -> **1.24x**.
- Vision: mmproj 858 MB, encode 589 ms, frozen DocVQA answers correctly at
  `-c 8192`.
- B0: **blocked**; vLLM 0.34 pins `transformers<5.23`, SGLang 1.0 pins 5.19,
  `qwen4_moe` needs 5.26; the 60.2 GB FP8 source also exceeds 48 GB VRAM
  without CPU offload.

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

- **Full booking:** deferred; written go required. The `$60` cap is
  approved; pilot + gate spent `$5.14` of the `$9` sub-cap (balance `$4.33`).
- **B0 runtime:** no current vLLM/SGLang build accepts the Transformers
  version that knows `qwen4_moe`; resolve (patched runtime, Transformers
  reference arm, or 80 GB A100 B1) before the full lane.
- All pods are terminated; the full gate artifacts are in
  `models-qwen4/gate-2026-12-05/`.
- Tokenizer parity on the pod with the official processor.
- Full body/PLE sweep, serving and training have not run.
- Strata Qwen4 port (separate project).
- Loop core band/T/data and runtime route are a scope proposal only; separate
  approval.

## Next

1. Resolve the B0 reference runtime (patched vLLM/SGLang, Transformers
   5.26 reference arm, or 80 GB A100 B1); record the decision before booking.
2. Verify stock/rate against the `$60` formula, approve the full booking in
   writing, then run the body sweep with the GPU export path.
3. Keep the confirm/vision/MTP sets frozen; any change is a new protocol
   version.
