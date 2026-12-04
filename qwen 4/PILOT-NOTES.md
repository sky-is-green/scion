# Local Qwen4 slice pilot - 2026-12-04

**Status: local dry-run executed; no pod spend.** This is the record the pod
pilot should start from. It supersedes the "one-layer slice" wording in the
handoff where noted.

## What was downloaded

The documented 5-shard gate is **11.9 GB**, not ~9 GB:

| shard | bytes | sha256 |
|---|---:|---|
| `model-00011` | 1,841,239,424 | `dcf8a4a0...` |
| `model-00012` | 1,880,020,064 | `0fe1c383...` |
| `model-00031` | 2,380,878,184 | `6385e365...` |
| `model-00032` | 3,983,573,400 | `7ad456cd...` |
| `model-00033` | 1,775,814,456 | `bce1b59b...` |

A 4-layer text slice also needs `model-00013` (1,611,445,048 bytes,
`1ccd75d5...`) for layer 3's expert tensors. The layer-1 PLE table lives in
shards 1-10 and is not in the 5-shard gate; drop `.ple.` tensors for a
`--ple none` slice.

## Slice construction

- One-layer (`slice-1l`) text export loads into `llama-cli`, but the first
  decode crashes in `llama_kv_cache::set_input_k_idxs`:
  `GGML_ASSERT(buffer) failed`. The model has only linear-attention layers and
  no full-attention layer, so the hybrid KV cache has no attention state.
- **Use four layers** (`0-3`; layer 3 is the first full-attention layer) plus
  the full MTP and vision tensors. `slice-4l` is 7.0 GB single-file,
  8,135 tensors.
- The generic `skills/slice-model` script truncates `model.visual.blocks` to 2
  of 27 and patches `vision_config.depth` to 2. It must be adapted to keep all
  vision blocks. `scripts/make_slice_index.py` does this and drops PLE.
- The converter scans tensors physically present in `model-*.safetensors`, so
  symlinks to the full shards fail with "Extra tensors". Pack the filtered
  slice into one `model-00001-of-00001.safetensors` before converting.

## Results

| item | result |
|---|---|
| 4-layer text GGUF | 3.10 GB; `llama-cli` and target-only `llama-server` load and generate |
| Q6_K body repack | 1.6 GB; experts stay `TQ1_0_G128`; loads and generates |
| MTP-only draft | 3.6 GB, 34 tensors, `block_count 5`, `nextn_predict_layers 1` |
| MTP `llama-server -md` | **blocked** (see below) |
| mmproj | 858 MB, 334 tensors, 27 vision blocks, projection 2048 |
| vision CLI | passes with `llama-mtmd-cli --jinja` after the chat template is embedded |
| tokenizer | 248320 tokens; EOS 248046; BOS/PAD 248044 |

Outputs are intentionally garbage (4-layer random-ish slice); the test is the
load/convert/serve path, not quality.

## Bugs found and fixes

1. **Exporter enum names.** `qwen4exp_export.py` used
   `MOSTLY_PTQ1_0`/`PTQ1_0` and `PQ2_0`; the current fork has
   `MOSTLY_TQ1_0`/`TQ1_0_G128` and `Q2_0_G128`. Fixed with legacy-name
   fallbacks in `qwen4exp_export.py`.
2. **Converter registration map.** `qwen4moe-converter.patch` registered the
   classes but did not add `Qwen4MoeForConditionalGeneration` to
   `conversion/__init__.py` `TEXT_MODEL_MAP` / `MMPROJ_MODEL_MAP`; conversion
   failed with "not supported". Add both map entries.
3. **Chat template.** The text GGUF had no `tokenizer.chat_template`, so
   `llama-mtmd-cli`/server chat mode failed. Copy
   `tokenizer-compat/chat_template.jinja` to the model root before export;
   `gguf.SpecialVocab` then embeds it.
4. **One-layer hybrid crash.** Use 4 layers including layer 3 (full
   attention), as above.
5. **Private-type validation.** `llama-quantize` rejected type 143
   (`ggml_validate_row_data: invalid type 143`). Add the Scion private types
   to the `ggml_validate_row_data` switch (copy path accepts them).
6. **MTP width assert.** `common/speculative.cpp` compared the draft's
   `n_embd_out` (8192 for hc_count 4) with the target's `n_embd_nextn` (2048).
   Changing the draft read to `llama_model_n_embd_nextn()` gets past the
   assert.
7. **MTP still blocked.** After the width fix, the server reaches the first
   decode and crashes in `llm_graph_input_out_ids::set_input` with a null
   buffer. The MTP-only file has `block_count 5` but only block 4 tensors.
   Treat `-md` as unverified; the fallback is an in-file MTP block in the
   Scion exporter, which is a code extension.
8. **EOS.** The GGUF carries only `tokenizer.ggml.eos_token_id = 248046`.
   `generation_config.json` lists `[248046, 248044]`; the server must also
   stop on 248044. This needs a GGUF `eos_token_ids` array or a server stop
   sequence.

## Reproduce

```bash
# local, free
LAYERS=4 bash "qwen 4/scripts/local_slice_pilot.sh" slice
LAYERS=4 bash "qwen 4/scripts/local_slice_pilot.sh" pack
LAYERS=4 bash "qwen 4/scripts/local_slice_pilot.sh" export
LAYERS=4 bash "qwen 4/scripts/local_slice_pilot.sh" mtp
LAYERS=4 bash "qwen 4/scripts/local_slice_pilot.sh" mmproj
LAYERS=4 bash "qwen 4/scripts/local_slice_pilot.sh" text
LAYERS=4 bash "qwen 4/scripts/local_slice_pilot.sh" vision
```

The script uses the CPU build in `scion-llama.cpp-qwen4/build-cpu-qwen4`.
`scion-llama.cpp-qwen4` is a local worktree with the converter, label,
`ggml_validate_row_data` and MTP-width patches applied. No commit or push.

## Consequences for the pod pilot

- Budget the **6-shard** slice (5 + `00013`), ~13.5 GB, not 9 GB.
- Use the 4-layer slice for text/MTP/vision; a 1-layer slice will crash.
- The MTP `-md` gate is blocked; either plan the in-file MTP extension or
  record MTP as a known blocker before the full run.
- The pod build must include the converter map patch, the private-type
  validation patch, and the chat-template staging.
- The local dry-run already covers the export/convert/load path; the pod
  pilot should focus on the CUDA build, the same 6-shard slice on CUDA, and
  the server/vision/MTP paths.
