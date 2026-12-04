# Patches for the 35B project

- `qwen4moe-converter.patch` — registers `Qwen4MoeForConditionalGeneration` in
  `scion-llama.cpp/conversion/qwen4exp.py` for text, `--mtp` and `--mmproj`.
  Apply to the shared `scion-llama.cpp` checkout (or clone it) when the 35B
  project starts. The temporary branch this came from is deleted.
- `qwen4-40-layer-label.patch` — adds `case 40: LLM_TYPE_A3B` to
  `scion-llama.cpp/src/models/qwen4exp.cpp`. This is a display-only label, not a
  graph change. Applies to `analysis/ppl-stream`; verify on the slice.
