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
7. **MTP (resolved 2026-12-05).** After the width fix, the server reached the
   first decode and crashed in `llm_graph_input_out_ids::set_input` with a
   null buffer. The MTP-only file has `block_count 5` but only block 4
   tensors. `-md` was unverified at that point; the in-file exporter fixed the
   route. See the "Engine MTP fixes" section below for the final fix list.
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

## Pod pilot - 2026-12-04

Pod `a2shzfc0lbsx44`, L40S 48 GB, Secure, EUR-IS-2, `$1.09/h`, 50 GB volume,
30 GB container. A40/A6000 showed no stock at create time; the L40S was the
cheapest available 48 GB card. Uptime 3,238 s; spend **`$0.99`**; balance after
delete **`$8.49`**. The pod and volume were terminated after the logs were
copied; no storage charge remains.

What passed on CUDA:

- Build with the three patches succeeded after setting
  `CUDACXX=/usr/local/cuda/bin/nvcc` and
  `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`. CMake did not find `nvcc`
  from the default PATH; this is the pod-build gotcha.
- 6-shard download 13.5 GB; the HF client stalled on shards 11/12, so they were
  fetched with parallel HTTP ranges. All six sha256 hashes match.
- 4-layer text GGUF loads and generates on CUDA: **225.6 tok/s** generation
  (4-layer slice, so speed is not a 40-layer number).
- mmproj/vision CLI encodes the test image on CUDA in **28 ms** and completes.
- Pod exporter path is very slow: the 4-layer export ran >10 min without
  finishing on the pod's EPYC 7452 / network volume, versus 36 s locally. The
  pilot used the local text/MTP/mmproj GGUFs for the runtime tests. Treat pod
  export throughput as a separate performance item; it is not a correctness
  failure.

What failed on CUDA:

- `llama-server -md` with the MTP-only draft hits the same
  `n_embd_out != n_embd_nextn` assert (8192 vs 2048).
- With the experimental `qwen4-mtp-width.patch`, the server loads, but the
  first decode crashes in `llm_graph_input_out_ids::set_input` with a null
  buffer. This is the same failure as CPU, so the MTP `-md` path is incomplete
  on both backends.
- The in-file MTP converter path on CPU also crashed in `out_ids`; it was not
  repeated on CUDA after the separate draft failed identically. The in-file MTP
  fallback therefore also needs engine work.

Pod logs are in `models-qwen4/pod-pilot/pod-pilot-logs.tgz` locally.

**Conclusion:** the CUDA build, text and vision paths are good. MTP is the sole
blocker; Q4-G2 cannot pass without an engine fix or a working in-file MTP
implementation.

## In-file MTP exporter (2026-12-05)

The Scion exporter now has `--mtp`. It appends the 1-layer MTP/QSA block as
`blk.L`, sets `nextn_predict_layers=1`, extends `attention.compress_ratios`,
and writes the MTP experts, attention, hyper-connections and the six
`blk.L.nextn.*` tensors (`enorm`, `hnorm`, `hc_head_norm/down/up`, `eh_proj`).

Validation on the 4-layer slice:

- `qwen4exp_export.py --layers 4 --mtp` produced a 3.39 GB GGUF with
  **138 tensors**, **6 `nextn` tensors** and **32 `blk.4` tensors**.
- The tensor set, names, shapes and dtypes match the converter's in-file MTP
  output (`slice-4l-conv.gguf`) exactly.
- The exporter still passes the 4-layer text and Q6_K tests.

The llama.cpp MTP path now works end-to-end. The fixes, in order:

- `build_inp_out_ids` returns null for zero-output ubatches, and
  `llm_graph_input_out_ids::set_input` tolerates an input the graph did not
  use (no backend buffer), matching the prism branch's earlier fix;
- the target `n_embd_nextn` is the hc-wide 8192 (`n_embd_out`), not 2048;
- the trunk `h_nextn` tap is the hc-wide pre-mixer residual (`nextn.hnorm`
  is 8192-wide), flattened to `[8192, n_tokens]` and explicitly expanded so
  the scheduler allocates it;
- embedding/hidden extraction copies use the actual tensor widths.

Local validation (4-layer slice, CPU):

- `llama-server --spec-type draft-mtp` (in-file): 32 tokens, 84 drafts,
  no crash; 1 draft accepted.
- `llama-server -md slice-4l-mtp.gguf --spec-type draft-mtp`: 16 tokens,
  39 drafts, no crash; 1 accepted.
- Plain text output is identical with and without the MTP path.

Acceptance is 1/84 because the 4-layer slice itself outputs gibberish; the
MTP head was trained on full-depth hidden states, so a 4-layer hidden state
is far off distribution. Draft acceptance and speedup can only be measured
on the full 40-layer model on the pod. Engine branch `qwen4-pilot-local`
(commit `9764170c0`) is pushed.

## PLE export and load - 2026-12-05

The 128-wide PLE path is now tested locally, not just in the exporter tests:

- downloaded shards 1-10 (~18 GB) so the full `ple_embedding` table is present;
- `make_slice_index.py --ple` keeps the PLE tensors and the original
  `ple_layer_ids`; the 4-layer slice has 8,273 tensors (138 PLE);
- `qwen4exp_export.py --layers 4 --experts ptq1_0 --body f16 --ple q4_0
  --mtp` produced a **14.95 GB** GGUF in 286 s with **145 tensors**, including
  `blk.1.ple_*` and the `per_layer_token_embd.weight` Q4_0 table
  (160,003,584 x 128, 11.52 GB). Peak RSS was 21.3 GB.
- the first PLE export failed in `gguf_writer.write_tensors_to_file`: the
  table is registered without a tensor object and is streamed after the
  regular tensors, so the writer must use its temp-file spool. The exporter
  now enables `use_temp_file` automatically whenever `--ple` is not `none`.
- `llama-cli` loads the 145 tensors (verbose log confirms `blk.1.ple_*`) and
  generates on CPU, 29.5 tok/s at 4 layers. Output is gibberish as expected
  for a 4-layer slice; the point is that the PLE graph and table load work.

This removes the PLE runtime-load risk for the slice. The full 40-layer
model with PLE still needs the pod gate.

## Full-model gate - 2026-12-05

Pod `j71jpe2kdc9dsz`, L40S 48 GB, Secure, US-TX-4, 16 vCPU, 188 GB RAM,
200 GB container disk, `$1.09/h`. Start 14:09 UTC, terminate 17:53 UTC
(3h43m). Final spend **`$4.15`**, balance **`$4.33`**.

What passed:

- 57 GB source download (33 shards) in ~2 min; CUDA setup in 8 min.
- Full export: **24.50 GB**, 41 blocks, 1,054 tensors, 6 `nextn`, 7 PLE
  tensors, 32 `blk.40` tensors. Peak RSS 58.8 GB.
- Full-model text at 4k: **83 tok/s**; the 32k context server loads and
  generates at **77 tok/s**.
- In-file MTP on 20 prompts: **558/1,128 drafts accepted = 49.5%**; wall
  20.5 s with spec vs 25.4 s without on the same prompts -> **1.24x**.
- Vision: mmproj 858 MB; image encode 589 ms; one frozen DocVQA item answers
  correctly at `-c 8192` ("Sustainability Updates").
- PLE: the full 11.52 GB Q4_0 table loads and the model generates.

What failed / what the pilot missed:

- The full export took **184 min** (11,043.9 s), of which **10,265 s (93%)**
  was the expert encode. The pilot had already seen the 4-layer pod export
  take >10 min versus 36 s local and logged it as "a separate performance
  item, not a correctness failure". That was the wrong call: it cost
  `$3.34` and dominated the gate. **New pilot rule:** a stage that is >5x
  the local time or >10% of the session budget is a gate; fix it before
  booking the full run.
- Vision at `-c 2048` failed with "failed to find a memory slot for batch of
  size 2048"; the image batch needs 2048 tokens. Use `-c 8192` for the
  vision gate.
- The MTP summary initially divided target-evaluated tokens by wall time,
  which understated speculative throughput (47 vs 50 tok/s). Count
  generated/completion tokens instead: 62.4 vs 50.3 tok/s -> 1.24x.

The export fix (committed `c820489`):

- expert dequant + Lloyd + `PTQ1_0` encode now runs on CUDA/ROCm by default
  (`--experts-device auto`), with CPU fallback;
- `_lloyd_scale` caches `g.abs()` across the 32 iterations;
- measured on the pod: CPU 7.60 s vs CUDA 0.46 s for 24 expert matrices,
  **16.5x**, and **0/5,505,024 byte differences**;
- a 4-layer GPU export took **28.6 s** (3.39 GB, peak RSS 10.9 GB); its 106
  common tensors (3.1 GB) are **byte-identical** to the CPU full export.

Projected full GPU export: per-layer 7.1 s -> 40 layers ~5 min plus shared
tensors/PLE/write, roughly 10-15 min instead of 184.

B0 blocker (new, full-lane):

- vLLM 0.34 (latest) pins `transformers<5.23`; SGLang 1.0 pins 5.19.
  `qwen4_moe` requires Transformers 5.26 (vLLM 0.34 fails config validation;
  transformers 5.22 does not know the type).
- The 60.2 GB FP8 source also exceeds 48 GB VRAM without CPU offload.
- The full lane needs one of: a runtime release that accepts Transformers
  5.26, a Transformers/accelerate reference arm, or an 80 GB A100 B1 arm.
  Do not book the full lane until B0 is resolved.

## Consequences for the pod pilot

- Budget the **6-shard** slice (5 + `00013`), ~13.5 GB, not 9 GB.
- Use the 4-layer slice for text/MTP/vision; a 1-layer slice will crash.
- The MTP engine gate is green locally (in-file and `-md`); measure draft
  acceptance and speedup on the full model on the pod.
- The pod build must include the converter map patch, the private-type
  validation patch, and the chat-template staging.
- The pod pilot did the CUDA build, the same 6-shard slice on CUDA, and the
  text/vision/MTP paths. The next work is the MTP engine fix; the full lane
  should not start until Q4-G2 can pass.
