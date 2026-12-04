# Patches for the 35B project

Apply to `scion-llama.cpp` `analysis/ppl-stream`. Check with
`git apply --check` first if the branch moved.

- `qwen4moe-converter.patch` - registers
  `Qwen4MoeForConditionalGeneration` in `conversion/qwen4exp.py` and adds it
  to the `TEXT_MODEL_MAP` / `MMPROJ_MODEL_MAP` in `conversion/__init__.py`.
  Without the map entries the converter reports "not supported" before it
  reaches the registered class.
- `qwen4-40-layer-label.patch` - adds `case 40: LLM_TYPE_A3B` to
  `src/models/qwen4exp.cpp`. Display-only; no graph change.
- `qwen4-quantize-private-types.patch` - teaches
  `ggml_validate_row_data()` about the Scion private types 142/143/146/147.
  Without it `llama-quantize` refuses to copy `TQ1_0_G128` experts during the
  body repack.
- `qwen4-mtp-width.patch` - **experimental, not sufficient.** Uses the
  draft's `n_embd_nextn` instead of `n_embd_out` in the MTP draft check. It
  gets past the width assert, but `llama-server -md` still crashes in
  `llm_graph_input_out_ids::set_input` on the first decode. Keep it only if
  the MTP path is being worked on; do not treat it as a fix.

The 4-layer slice and chat-template staging are in
`qwen 4/scripts/make_slice_index.py`, `qwen 4/scripts/local_slice_pilot.sh`
and `qwen 4/PILOT-NOTES.md`.
