# Patches for the 35B project

- `qwen4moe-converter.patch` — registers `Qwen4MoeForConditionalGeneration` in
  `scion-llama.cpp/conversion/qwen4exp.py` for text, `--mtp` and `--mmproj`.
  Apply to the shared `scion-llama.cpp` checkout (or clone it) when the 35B
  project starts. The temporary branch this came from is deleted.
