# Scion ternary pipeline for Qwen4-35B-A3B

**Status: proposed runbook. None of these stages has been run for Qwen4-35B.**
All commands are for the future 35B pod, not this prep folder.

## 0. What “ternarised” means here

Keep the Scion/QFN recipe:

- routed experts: **TQ1_0_G128** (2-bit ternary, group 128, 1.75 bpw)
- body dense: a k-quant sweep, starting at F16 then Q8_0/Q6_K/Q5_K_M/Q4_K_M
- PLE table: **Q4_0** first; Q2 only as a measured quality/size trade
- MTP: separate 1-layer draft; quantise only after acceptance holds
- vision tower: **F16 mmproj**, unternarised
- PLE/MTP/vision are **not** dropped; the 35B requirement includes them

## 1. Pod setup

```bash
source "$WORK/scion/qwen 4/env.sh"
SUITE="$WORK/scion/qwen 3.8"
cd "$SUITE"

# Python: the GPU env is the unsloth Python (torch 2.11 + ROCm 7.2)
$SCION_GPU_PYTHON -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'

# gguf-py + converter/quantizer
export PYTHONPATH="$QWEN4EXP_GGUF_PY:$PYTHONPATH"
```

Build the fork on the pod:

```bash
cmake -S "$WORK/scion-llama.cpp" -B "$WORK/scion-llama.cpp/build-pod" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$WORK/scion-llama.cpp/build-pod" -j"$(nproc)" --target llama-quantize
export BIN="$WORK/scion-llama.cpp/build-pod/bin/llama-quantize"
```

Build Strata (and `strata-vision` if the target exists) on the pod; the 3.8
build is `$WORK/strata/build-hip`.

## 2. Download the source on the pod only

```bash
export Q4SRC="$WORK/models-qwen4/qwen4-35b-fp8"
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$Q4SRC"
```

Expected: 60.2 GB, 33 shards, config/tokenizer/preprocessor files. Do **not**
download this locally.

## 3. Ternary text body + PLE

```bash
$SCION_GPU_PYTHON moe/qwen4exp_export.py \
  --model-dir "$Q4SRC" \
  --layers 40 \
  --experts ptq1_0 \
  --body f16 \
  --ple q4_0 \
  --out "$WORK/models-qwen4/qwen4-35b-f16.gguf"
```

- The exporter streams one layer at a time; it needs ~? RAM and the 60 GB
  source; output ~25 GB.
- It writes ternary experts, F16 body, and the Q4_0 PLE table.
- The GDN geometry is config-driven (inner 4096, time rank 32, group 16).
- Verify: `gguf_dump`/`gguf_header.py` reports 40 blocks, 256 experts, 8 used,
  PLE layer 1, the correct hidden/head fields.

## 4. Vision mmproj (F16)

```bash
$SCION_GPU_PYTHON "$WORK/scion-llama.cpp/convert_hf_to_gguf.py" \
  "$Q4SRC" --mmproj --outtype f16 \
  --outfile "$WORK/models-qwen4/mmproj-qwen4-35b-f16.gguf"
```

- `Qwen4MoeForConditionalGeneration` is now registered for the vision class
  (patch `qwen 4/patches/qwen4moe-converter.patch`, applied to the shared
  `scion-llama.cpp` `analysis/ppl-stream` checkout).
- The tower is Qwen3-VL; keep F16. Do not ternarise.
- Test with `strata-vision` / `llama-mtmd-cli` on a real image before the body
  sweep.

## 5. MTP (1 layer, 2B)

The MTP is a full QSA block, not the small 35B sidecar MLP. Two candidate
routes; validate on the pod:

1. **Converter `--mtp`**: export a target GGUF carrying the MTP block, then
   extract/pack it. The converter supports `--mtp`/`--no-mtp`; a full-file run
   is disk-heavy because it includes the PLE table.
2. **Extend `qwen4exp_export.py`**: add the `mtp.*` tensors as an extra block
   using the converter’s `_MTP_EXTRA` mapping. This is the cleaner long-term
   path and avoids a 40 GB PLE intermediate.

Then pack for Strata:

```bash
# inspect the Strata MTP tools for the exact invocation
ls "$WORK/strata/tools" | grep -E 'mtp|draft'
# mtp_pack.py / mtp_rt.py produce dense.bin, experts.bin, draft_vocab.bin
```

`draft_vocab.bin` is a tokenizer subset; confirm the Qwen4 tokenizer works (same
248,320 vocab family) before reusing the 3.8 file.

**Gate:** a raw and a quantised MTP both load, draft, and keep acceptance
within a few points of the F16 MTP. If MTP cannot be exported, record it as a
blocker; do not silently ship without it.

## 6. Body sweep

Start with the ternary export, then repack the body only:

```bash
for T in Q8_0 Q6_K Q5_K_M Q4_K_M; do
  BIN="$BIN" bash moe/repack_body_kquant.sh \
    "$WORK/models-qwen4/qwen4-35b-f16.gguf" \
    "$WORK/models-qwen4/qwen4-35b-$T.gguf" "$T"
done
```

`repack_body_kquant.sh` bit-copies experts/PLE/adapters and only retypes the
body. Verify the expert type survives as `TQ1_0_G128`/`PTQ1_0` and the PLE table
stays Q4_0; if the fork’s quantizer rejects the alias, use `TQ1_0_G128` in the
`--tensor-type` pattern.

Expected rough sizes (measure, do not trust):

| piece | size |
|---|---:|
| dense body F16 | ~5.6 GB |
| body Q6_K | ~2.3 GB |
| body Q4_K_M | ~1.6 GB |
| experts TQ1_0_G128 | ~7 GB |
| PLE Q4_0 (20B) | ~10 GB |
| PLE Q2 | ~5 GB |
| MTP F16/Q8 | ~4/2 GB |
| vision F16 | ~1.6 GB |

The big shrink levers are **experts ternary** (already), **PLE Q4→Q2** (~5 GB),
then body Q8→Q4 (~1 GB). Sweep PLE precision separately from the body.

## 7. Strata pack and serve

```bash
$SCION_GPU_PYTHON "$WORK/strata/tools/iq_pack.py" \
  --gguf "$WORK/models-qwen4/qwen4-35b-Q6_K.gguf" \
  --out "$WORK/models-qwen4/pack-qwen4-Q6_K" \
  --chat-template "$Q4SRC/chat_template.jinja"
```

Serve config: start from the 3.8 `configs/qfn-q0-strata.json`, change:

- `--pack` → the Qwen4 pack
- `--native`/`--ple-gguf` → the Qwen4 GGUF
- `--embd-gguf` → **new** Qwen4 embedding bridge (hidden 2048); the 3.8 bridge
  is 2560-wide and will not fit. Generate one from `embed_tokens.weight` if the
  engine needs it.
- `--mtp` → the Qwen4 `rt/` pack
- `vision` → the F16 mmproj
- `--max-context` → use 32k/64k for local tests; 1M is native but memory-heavy.

Then verify text, image, and MTP separately before any score.

## 8. Validation order

1. Text-only short prompt + 4k prompt; finite logits, sane output.
2. Vision: one image + question; confirm the encoder path.
3. MTP: draft acceptance and identical greedy output vs no-MTP.
4. Long context: 32k, then 64k; watch VRAM/RSS.
5. Quality sweep: PPL/KLD, hard-90/subset-30, LCB/AIME/GPQA, vision tasks.
6. Only then pick the body/PLE/MTP quant Pareto point.

## 9. Known open items

- MTP export route (converter `--mtp` vs extending the Scion exporter).
- Embedding bridge for hidden 2048.
- Whether `iq_pack.py` needs `--compat-bf16` for the Qwen4 body.
- `repack_body_kquant.sh` alias `PTQ1_0` vs `TQ1_0_G128`.
- PLE Q2 quality threshold.
- Strata `qwen4exp` runtime support for 40 layers/256 experts/PLE 20B; audit
  before promising serving.
