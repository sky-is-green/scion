# Qwen4-35B-A3B architecture and tensor layout

Source: `Qwen/Qwen4-35B-A3B-FP8` (repo sha in `reference/`; config saved as
`reference/qwen4-35b-fp8-config.json`). Apache-2.0, ungated.

## At a glance

| item | value |
|---|---|
| architecture | `Qwen4MoeForConditionalGeneration` (`qwen4_moe`) |
| text model | `Qwen4MoeTextModel`, same tensor family as Qwen3.8-Flash-Next |
| layers | **40** = 10 × (3 Gated DeltaNet + 1 Qwen Sparse Attention) |
| hidden | **2048** |
| experts | **256 routed, top-8**, +1 shared; `moe_intermediate_size` 512 |
| shared expert | 512 |
| hyper-connections | **4 streams**, low-rank **256** |
| GDN | 16 key heads, **32 value heads**, key/value dim 128 |
| QSA | 16 Q heads, 2 KV heads, head_dim 256 |
| indexer | 4 heads, key dim 128, budget 2048, compress 4 |
| PLE | layer **2** (HF index 1), ~20.5B params = 16 heads × ~10M rows × 128 |
| n-gram | size 3, 8 heads/ngram, `ple_embed_dim` 2048, 128 shards |
| MTP | **1 layer**, 2B; hybrid full-attention |
| vision | Qwen3-VL ViT, 333 tensors |
| context | 1,048,576 native |
| active params | ~3B |
| on-disk FP8 | 60.2 GB (35B text + 20B PLE + 2B MTP + vision) |

Local geometry check (2026-12-04): the saved config builds a meta
`Qwen4ExpTextModel` at **55.01B** text+PLE parameters, of which **20.48B** is
the PLE table; 40 layers, 256 experts, hidden 2048. No weights were downloaded.

## Why it is not just “a smaller Flash-Next”

The tensor layout is the same family, but these numbers change:

| field | Flash-Next (3.8) | Qwen4-35B | consequence |
|---|---:|---:|---|
| layers | 48 | **40** | export/quant loops, block index |
| hidden | 2560 | **2048** | all dense shapes, PLE row width |
| experts | 512 | **256** | bank shape, router |
| top-k | 10 | **8** | active compute |
| moe ff | 640 | **512** | expert bank shape |
| GDN inner | 6144 (48×128) | **4096 (32×128)** | `ssm.inner_size` |
| time-step rank | 48 | **32** | `ssm.time_step_rank` |
| hc low-rank | 320 | **256** | hyper-connection shapes |
| PLE table | 320M × 160 | **~160M × 128 (16 × ~10M)** | PLE export/Q4 sizing |
| MTP | 1 layer | **1 layer** | same shape family |
| vision | no | **Qwen3-VL** | separate mmproj |

## Tensor layout (confirmed from the FP8 index)

- `model.language_model.*` — 62,462 tensors; layers 0–39.
- `model.language_model.layers.N.mlp.experts.E.{gate,up,down}_proj.weight`
  plus `_scale_inv` — 256 experts per layer.
- `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`
  plus `weight_scale`, `layer_multipliers`, `ngram_heads_offsets`,
  `ngram_heads_vocab_sizes`.
- `mtp.*` — 1,565 tensors (1 layer + projections + hyper-connection mixer).
- `model.visual.*` — 333 tensors.
- `lm_head.weight` — top-level.

The FP8 index is saved at `reference/model.safetensors.index.json`; a compact
inventory is at `reference/tensor-inventory.json`.

## Export geometry already fixed

`qwen4exp_export.py` previously hardcoded Flash-Next’s `ssm.inner_size=6144`,
`time_step_rank=48`, `state_size=128`, `group_count=16`. It now derives:

```python
inner      = linear_num_value_heads * linear_value_head_dim   # 32*128 = 4096
state      = linear_key_head_dim                              # 128
time_rank  = linear_num_value_heads                           # 32
group      = linear_num_key_heads                             # 16
```

This is commit `41b7c4f` in the `scion-test` history.

## Conversion gotchas

- The HF architecture string is `Qwen4MoeForConditionalGeneration`, not
  `Qwen4ExpForConditionalGeneration`; the converter registration was added in
  the patch at `qwen 4/patches/qwen4moe-converter.patch` (applies to
  `scion-llama.cpp` `analysis/ppl-stream`). Without it `--mtp`/`--mmproj` refuse
  the model.
- `Qwen4Moe` text keys still use `model.language_model.`; the existing
  `qwen4exp` converter mapping applies.
- PLE layer is 1-based `[2]` in the config and index 1 in code.
- The vision tower is Qwen3-VL, not a new ViT; `--mmproj` uses the existing
  `Qwen3VLVisionModel` base.
- The gguf-py `TensorNameMap(QWEN4EXP, 40)` maps the Qwen4 `model.layers.*`
  names to `blk.*` for GDN/QSA/PLE; expert tensors merge and the PLE shards use
  the exporter's special path. A local name-map check passed; the pod slice
  tests the real files.
- The root tokenizer is `Qwen4Tokenizer` (tiktoken + `trust_remote_code`).
  Stage `tokenizer-compat/` for the converter/exporter; a local 100-prompt
  check produced identical IDs to the reference tokenizer.
- The MTP is a full QSA block, not the small 35B sidecar MLP; use the converter
  `--mtp` route, do not reuse `mtp_sidecar_export.py` blindly.
