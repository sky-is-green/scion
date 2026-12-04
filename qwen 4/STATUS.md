# 4 Qwen status

Updated: 2026-12-04
Phase: **prep dossier complete. No Qwen4-35B execution started.**

## Ready

- `README.md`, `HANDOFF.md`, `ARCHITECTURE.md`, `PIPELINE.md`, `POD.md`,
  `LOOP-ADAPTER-SCOPE.md`, `OPEN-QUESTIONS.md`, `PLAN.md`.
- `reference/qwen4-35b-fp8-config.json`, `reference/QWEN4-MODEL-CARD.md`,
  `reference/model.safetensors.index.json`, `reference/tensor-inventory.json`.
- Scion exporter geometry fixed for Qwen4-35B (inner 4096, state 128,
  time rank 32, group 16).
- `Qwen4MoeForConditionalGeneration` registered for text/MTP/mmproj.
- Pushed:
  - `scion` `qwen4-35b-scion` and `3.8-qwen` at `b4b4617`,
    tag `3.8-qwen-final`.
  - `scion-llama.cpp` `qwen4-35b-scion` at `994cfb650`.

## Not started / blocked

- No pod, no 60.2 GB download, no export, no quant sweep, no serving.
- MTP export route unresolved (converter `--mtp` vs exporter extension).
- Hidden-2048 embedding bridge / Strata pack details unverified.
- Strata `qwen4exp` 40-layer/256-expert/PLE-20B runtime support unverified.
- Loop core band/T/data and runtime route are a scope proposal only.

## Next

Review `PLAN.md` and `LOOP-ADAPTER-SCOPE.md`. The future 35B project decides
pod/provider/budget; this prep lane does not execute the 35B run.
