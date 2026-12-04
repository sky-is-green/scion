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
- tokenizer: stage `tokenizer-compat/` for the GGUF; the root `Qwen4Tokenizer`
  is tiktoken + `trust_remote_code` and is not loadable by the converter's
  `AutoTokenizer` call

## 1. Pod setup

```bash
source "$WORK/scion/qwen 4/env.sh"
SUITE="$WORK/scion/qwen 3.8"
cd "$SUITE"

# Python: create a pod venv with torch for the pod GPU (CUDA on A6000/L40S,
# ROCm on a 7900 XT pod). The local unsloth path is not portable.
$SCION_GPU_PYTHON -c 'import torch, transformers; print(torch.__version__, transformers.__version__)'

# gguf-py + converter/quantizer
export PYTHONPATH="$QWEN4EXP_GGUF_PY:$PYTHONPATH"
```

If the fork is not already on the pod, clone the tested branch and apply the
Qwen4Moe registration patch:

```bash
git clone -b analysis/ppl-stream \
  https://github.com/sky-is-green/scion-llama.cpp "$WORK/scion-llama.cpp"
git -C "$WORK/scion-llama.cpp" apply \
  "$WORK/scion/qwen 4/patches/qwen4moe-converter.patch" \
  "$WORK/scion/qwen 4/patches/qwen4-40-layer-label.patch" \
  "$WORK/scion/qwen 4/patches/qwen4-quantize-private-types.patch"
# optional, experimental: qwen4-mtp-width.patch (gets past the width assert,
# but -md still crashes; see PILOT-NOTES.md)
```

The patches are not on `analysis/ppl-stream`; they must be applied. Check them
with `git apply --check` before building. `qwen4moe-converter.patch` now also
adds the Qwen4Moe entries to `conversion/__init__.py`; without those the
converter reports "not supported" before it reaches the registered class.

Build the fork on the pod:

```bash
cmake -S "$WORK/scion-llama.cpp" -B "$WORK/scion-llama.cpp/build-pod" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$WORK/scion-llama.cpp/build-pod" -j"$(nproc)" \
  --target llama-quantize llama-cli llama-server llama-mtmd-cli
export BIN="$WORK/scion-llama.cpp/build-pod/bin/llama-quantize"
export LLAMA="$WORK/scion-llama.cpp/build-pod/bin"
```

The checkpoint declares `transformers 5.26.0.dev0`; local 5.24/5.22 do not
recognize `qwen4_moe`. The Scion exporter reads `config.json` directly and is
fine; the PyTorch proxy/compact path now has a `config.json` fallback to
`Qwen4ExpTextConfig`. Native `AutoModel`/`from_pretrained` on the pod still
needs the pinned version.

Strata is not built for Qwen4. Its QFN kernels reject the 2048-wide body at
load; a Qwen4 Strata port is a separate engine project.

## 2. Download the source on the pod only

For a cheap early failure, fetch the smoke slice first. Shards
`00011`, `00012`, `00013`, `00031`, `00032`, `00033` (**~13.5 GB**, not
~9 GB) cover a 4-layer text slice (layers 0-3; layer 3 is the first full
attention layer), the embedding, the head, MTP and vision. A one-layer slice
crashes the hybrid KV cache because it has no full-attention layer; see
`PILOT-NOTES.md`.

```bash
export Q4SRC="$WORK/models-qwen4/qwen4-35b-fp8"
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$Q4SRC" \
  --include "*.json" "*.py" "tiktoken.model" "tokenizer-compat/*" \
            "model-00011-of-00033.safetensors" \
            "model-00012-of-00033.safetensors" \
            "model-00013-of-00033.safetensors" \
            "model-00031-of-00033.safetensors" \
            "model-00032-of-00033.safetensors" \
            "model-00033-of-00033.safetensors"
```

After the slice passes, fetch the remaining shards:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$Q4SRC"
```

Expected total: 60.2 GB, 33 shards. Do **not** download this locally.

Stage the compat tokenizer, keeping the reference config:

```bash
cp "$Q4SRC/tokenizer_config.json" "$Q4SRC/tokenizer_config.reference.json"
cp "$Q4SRC/tokenizer-compat/tokenizer.json"        "$Q4SRC/tokenizer.json"
cp "$Q4SRC/tokenizer-compat/tokenizer_config.json" "$Q4SRC/tokenizer_config.json"
cp "$Q4SRC/tokenizer-compat/vocab.json"            "$Q4SRC/vocab.json"
cp "$Q4SRC/tokenizer-compat/merges.txt"             "$Q4SRC/merges.txt"
cp "$Q4SRC/tokenizer-compat/chat_template.jinja"    "$Q4SRC/chat_template.jinja"
```

`tokenizer-compat/tokenizer.json` is LFS-backed; `hf download` fetches the real
13 MB file. A local 100-prompt check on 2026-12-04 (plain text, code, punctuation,
special tokens, the image token and a chat-template prompt) found the compat
BPE and the reference `Qwen4Tokenizer` produce identical IDs. The reference
tokenizer was loaded with the optional `xgrammar` import stubbed; only basic
encode/chat-template paths were used. Re-check on the pod with the official
processor before scoring.

The PLE test needs layer 1 plus shards `00001`–`00010` (~18 GB more). Add
them only after the tokenizer/converter/MTP/vision smoke passes.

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

The exporter reads `config.json` directly and does not use `AutoConfig` or the
PyTorch model class. It must see the staged compat tokenizer.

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
- Test with `llama-mtmd-cli` on a real image before the body sweep. Strata
  vision is deferred with the rest of the Strata port.

## 5. MTP (1 layer, 2B)

The MTP is a full QSA block, not the small 35B sidecar MLP. The converter route
is resolved in code: `conversion/qwen4exp.py` has `supports_mtp_export = True`
and `_MTP_EXTRA` mappings for `mtp.fc_embedding`, `mtp.fc_hidden` and
`mtp.hyper_connection_mixer`; the Qwen4Moe patch aliases the architecture. Do
not extend `qwen4exp_export.py` for the first run.

The Scion text export (`qwen4-35b-f16.gguf`) is the target; it carries the trunk
and PLE, no MTP block. Export only the draft:

```bash
$SCION_GPU_PYTHON "$WORK/scion-llama.cpp/convert_hf_to_gguf.py" "$Q4SRC" \
  --outtype f16 --mtp \
  --outfile "$WORK/models-qwen4/qwen4-35b-mtp-f16.gguf"
```

The MTP-only file carries no PLE table. Test `-md` with `llama-server`; if the
fork's MTP path is incomplete, record it. The local slice pilot found it is
**blocked**: the draft's `n_embd_out` (8192 for hc_count 4) does not match the
target's `n_embd_nextn` (2048), and after the experimental width fix the server
still crashes in `llm_graph_input_out_ids::set_input` on the first decode. The
fallback is to extend the Scion exporter with an in-file MTP block, not to ship
a non-ternary converter target. See `PILOT-NOTES.md`.

llama.cpp carries the draft tokenizer in the GGUF, so the 3.8 `draft_vocab.bin`
question does not apply. If Strata is ported later, build a fresh Qwen4 subset;
do not reuse the 3.8 file.

**Gate:** the draft loads, drafts, and keeps acceptance within a few points of
the source MTP. If MTP cannot be exported, record it as a blocker; do not
silently ship without it.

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
body. The script uses `TQ1_0_G128` (type 143); `PTQ1_0` is the legacy gguf-py
enum name, not a `llama-quantize` type name. Verify the expert type survives as
`TQ1_0_G128` and the PLE table stays Q4_0.

Screen each body on 90 items at 16k against B0; confirm the smallest body that
passes on the 300-item `qwen4-hard-v1` set at 32k. At most two confirm runs. PLE
Q2 is optional after Q4_0 passes; it is not a release requirement. See
`EVAL-PROTOCOL.md`.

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

## 7. Serve with Scion llama.cpp

```bash
$LLAMA/llama-server \
  -m "$WORK/models-qwen4/qwen4-35b-Q6_K.gguf" \
  -md "$WORK/models-qwen4/qwen4-35b-mtp-f16.gguf" \
  --mmproj "$WORK/models-qwen4/mmproj-qwen4-35b-f16.gguf" \
  -ngl 99 -c 32768 -fa on --host 0.0.0.0 --port 8080
```

Start with the 3.8 serving flags. The Qwen4 target with ternary experts, Q6_K
body, Q4_0 PLE, MTP and vision is roughly 25 GB, so a 48 GB card has room for
32k context. If the PLE table does not fit, use
`-ot per_layer_token_embd.weight=CPU` (the 3.8 path) instead of shrinking it.

Check `llama-server --help` on the pod: the Qwen4 MTP may use the in-file block
instead of `-md`. Validate text, image and MTP separately before any score.

### Strata (deferred)

Do not pack Qwen4 for Strata yet. Static audit, not a measured run: the engine
compiles QFN geometry and `compiled_geometry_mismatch` refuses 2048 hidden,
40 layers, 32 GDN V-heads, 4096 inner, 16 Q heads, 512 expert FF and 256 HC
low-rank. Its PLE reader also hardcodes 160-wide rows. A Qwen4 port is a
separate engine project; only revisit it if the loop shows signal and needs a
Strata serving path.

## 8. Validation order

1. Tokenizer parity: compat BPE vs the reference Qwen4 tokenizer on a frozen
   prompt set; IDs must match before any score. Also verify EOS: the
   generation config lists `[248046, 248044]`; the server must stop on both.
   The PLE hash uses 248044.
2. Four-layer slice (0-3, includes layer 3 full attention): converter +
   llama.cpp load + finite logits; MTP and vision load independently.
3. Text-only short prompt + 4k prompt; finite logits, sane output.
4. Vision: one image + question; confirm the encoder path.
5. MTP: draft acceptance and identical greedy output vs no-MTP.
6. Long context: 32k, then 64k; watch VRAM/RSS.
7. Quality: B0 on the same pod; screen 90 at 16k for the body sweep; confirm the
   smallest passing body on `qwen4-hard-v1` 300 at 32k; PPL/KLD retention;
   vision and MTP gates. Pick the Pareto point only after the confirm passes.
8. Official LCB-40 / AIME-30 / GPQA-50 at 24k are conditional: run B0 + the
   final candidate only if budget remains, otherwise defer to a separate eval
   window. Do not substitute published numbers for the paired baseline.

## 9. Known open items

Planning is frozen in `DECISIONS.md`. These are pod checks, not open decisions:

- The local slice pilot passed text, vision and Q6_K repack; see
  `PILOT-NOTES.md` for the exact results and the code fixes.
- The 4-layer slice is the smallest text slice that exercises the hybrid KV
  cache; a 1-layer slice crashes. The slice set is 6 shards (~13.5 GB).
- Chat template: copy `tokenizer-compat/chat_template.jinja` to the model root
  before export, or chat mode fails.
- `llama-server -md` for the MTP-only draft is **blocked** locally; fallback is
  the in-file MTP block. `qwen4-mtp-width.patch` is experimental and not enough.
- The GGUF carries only EOS 248046; add a stop for 248044 (generation_config
  lists both). The PLE hash uses 248044.
- 128-wide PLE runtime load, official processor parity, expert type survives
  as `TQ1_0_G128` (local slice passed).
- The FP8 B0 reference runtime build and whether it fits 32k; 16k fallback for
  both arms if not.
- Strata Qwen4 port (separate engine project, not a body gate).
