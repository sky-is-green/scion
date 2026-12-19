# Native mixed-precision ternary runtime — implementation plan

**Status:** implemented (W1–W3, CPU fallback) 2026-12-17; W4 GPU kernels pending.
Companion to `TERNARY-GSQ-DESIGN.md`.
**Update:** W1–W3 done; T0 = PTQ1_0 blocks (row scale in block d) + graph
column pre-scale + fold epilogue; layer-39 adapters as rank-16 epilogue
(f16 side tensors); TQ9_0 type + CPU kernels added. Merged q9 upgrades
rejected for now (worse than exact T0). `scion-native-40l-t0.gguf` loads and
answers 6/6 short-chat smoke in Loom (CPU expert fallback; GPU kernels W4
still needed for speed).
**Target artifact:** `scion-native-qwen4-35b` GGUF (native expert tiers) that
runs in Loom (`loom-scion-absorb`, `build-hip-release`), top-16 routing,
layer-39 EOS adapters, decision-allocated 9-level experts
(`s1/eos-recovery/alloc-picks-mixedprec.json`, 998 experts + layer 39),
fold kept separate for base experts.

## 0. Key simplifications found in the fork

- **T0 (base ternary + fold) needs no new ggml type.** PTQ1_0 (type 143) is a
  28-byte/128-value block: `fp16 d + 26 B base-3 trits`, dequant `t*d`.
  Set `d = row_scale[i]` (constant across a row's blocks) and pre-scale the
  activation by the per-expert `col_scale` in the graph (a `get_rows` + `mul`
  on `x`). The fold rank-1 term is a graph epilogue. So T0 = PTQ1_0 storage +
  new graph semantics, and existing CPU vec_dot works immediately.
- **Only one new type is needed:** `TQ9_0` (144) = 9-level merged tier
  (`fp16 d + 26 B plane A + 26 B plane B` = 54 B / 128 = 3.375 bpw,
  value `d*(tA + 3*tB)`, `t∈{-1,0,1}` → `-4..4`). No fold epilogue; merged
  weights. Standard quantized-type handling (like Q4_K) in MUL_MAT_ID.
- **PTQ1_0 has no GPU path today** (ggml-cuda whitelist lacks 142/143;
  `tq.cu` GPU kernels cover TQ1_0/TQ2_0 dense MUL_MAT only; comment:
  "MUL_MAT_ID has no TQ path, its experts stay with the CPU backend").
  Existing PTQ1_0 smokes ran expert matmuls on CPU. New/ported HIP kernels
  needed for speed (correctness can be established on CPU first).

## 1. Format

Per layer N (0..38), per projection (gate/up/down):

- Base bank (all experts except the layer's q9 picks):
  `blk.N.ffn_{gate,up,down}_exps.weight` type PTQ1_0, shape
  `[in_dim, out_dim, n_base]`; block `d = fp16(row_scale[e,i])`.
- Q9 bank (picked experts, merged W+fold):
  `blk.N.ffn_{gate,up,down}_exps_q9.weight` type TQ9_0,
  shape `[in_dim, out_dim, n_q9]`.
- Maps per layer (int32, `[256]`): `blk.N.scion_base_map.weight`,
  `blk.N.scion_q9_map.weight` (global expert id → bank index, invalid → 0);
  validity masks as f16 `[256]` (`scion_base_valid`, `scion_q9_valid`) used to
  zero the weights of the inactive bank per slot.
- Epilogue side tensors (f16 unless noted):
  `blk.N.scion_gu_col.weight` `[in=2048, 256]`,
  `blk.N.scion_gu_fold.weight` `[out=1024, 256]`,
  `blk.N.scion_mu_x.weight` (f32 `[2048]`),
  `blk.N.scion_dn_col.weight` `[in=512, 256]`,
  `blk.N.scion_dn_fold.weight` `[out=2048, 256]`,
  `blk.N.scion_mu_h.weight` `[512, 256]`.
  (Row scale lives in the block `d`; fold vector `v` from pack; `mu_x`
  shared per layer; `mu_h` per expert.)
- Layer 39: `ffn_*_exps` directly of type TQ9_0, 256 experts, merged
  base+fold+v2-adapter weights (no maps/epilogue).
- Metadata: `qwen4exp.expert_used_count = 16`,
  `qwen4exp.scion_native = 1` (selects the native graph path).
- Estimated size: experts ≈ 7.5–7.6 GB (vs 7.05 base pack), total GGUF
  ≈ 13.5 GB + PLE sidecar; PLE/body/PLE KVs unchanged (F16 body verified
  within 0.01 LM of BF16 in S1-042 isolations).

Math (exact fold semantics):
```
gu:    z_i = row_i * Σ_k trit_ik * (col_k * x_k) + (x·mu_x)/||mu_x||² * v_gu_i
down:  y_j = dnr_j * Σ_k dtrit_jk * (dnc_k * h_k) + (h·mu_h[e])/||mu_h[e]||² * v_dn_j
q9:    W = TQ9_dequant(block) ; y = W @ x        (fold + adapters merged)
```
Routing: selected experts split by map; weights masked by valid mask;
`y = moe_base(masked ids, masked weights) + moe_q9(masked ids, masked weights)`.

## 2. Work items

### W1 — Exporter (`calib/export_scion_native.py`, extend exporter helpers)
- Load `packed-base-32k-fold-eos` + transforms + pick list.
- T0: repack trits from `pack_scion` base-3 layout into PTQ1_0 layout
  (120 trits in `qs[24]`, 8 in `qh[2]`; `ptq1_0.pack_trits_ptq1_0` exists);
  block `d = fp16(row_scale)`; emit side tensors.
- T1: merge `W = row*col*trit + fold_v` (and layer-39 v2 adapters), quantize
  per expert with q9 rule (group 128: `d = fp16(amax/4)`, `q = clamp(round(w/d),-4,4)`,
  balanced ternary planes `tB = round(q/3)`, `tA = q - 3*tB`), emit TQ9_0.
- Write new GGUF: copy F16 body + MTP + PLE tensors/KVs from the clean-export
  logic (reuse `qwen4exp_export.py` body path but bypass expert export).
- Python round-trip check: reading the GGUF back and dequantizing must match
  the PyTorch fold / q9 sim tensors exactly (up to fp16 scale rounding).

### W2 — ggml core + CPU backend
- `ggml/include/ggml.h`: `GGML_TYPE_TQ9_0 = 144`.
- `ggml/src/ggml-common.h`: `QK_TQ9_0 128`, `block_tq9_0 { ggml_half d;
  uint8_t tA[26]; uint8_t tB[26]; }` + static_assert (54 B).
- `ggml/src/ggml-quants.c/.h`: `quantize_row_tq9_0_ref`,
  `dequantize_row_tq9_0`.
- `ggml/src/ggml.c`: type traits entry + quantize dispatch.
- `ggml/src/ggml-cpu/ggml-cpu.c` type table, `quants.c/.h`
  `ggml_vec_dot_tq9_0_q8_0`; add type to the 7 `ops.cpp` switch lists
  where quantized types are enumerated; ensure PTQ1_0 vec_dot covers
  MUL_MAT_ID (it does via generic quantized path).
- Unit tests: dequant matches Python; vec_dot vs float reference.

### W3 — Model loader + native MoE graph (`src/`)
- `src/llama-arch.h/.cpp`: new tensor enum/name entries for the q9 bank,
  maps/valid masks, side tensors; metadata read for `qwen4exp.scion_native`.
- `src/llama-model.h` (`llama_layer` fields) + `src/models/qwen4exp.cpp`
  loader: create optional native tensors per layer when metadata set.
- `src/models/qwen4exp.cpp` / `src/llama-graph.cpp`: native MoE branch
  (new helper replacing the plain `build_moe_ffn` call for native layers):
  1. router → ids, weights (same as today, top-16).
  2. `ids_* = get_rows(map_*, ids)`, `w_* = weights * get_rows(valid_*, ids)`.
  3. Base bank: `x_col = x * get_rows(gu_col, ids_b)` (repeated x `[2048, n_used, n_tok]`);
     gate/up `mul_mat_id`; add fold epilogue
     `s_x = (x·mu_x)/||mu_x||²` (per token), add `s_x * get_rows(v_gu, ids_b)`;
     SiLU*up; down with `h_col = h * get_rows(dn_col, ids_b)`,
     `s_h = (h·mu_h[e])/||mu_h[e]||²`, add `s_h * get_rows(v_dn, ids_b)`;
     multiply by `w_b`.
  4. Q9 bank: same gate/up→SiLU→down with `ids_q`, `w_q`, no epilogue.
  5. Sum both banks; continue with existing shared-expert / residual path.
  (For layers without a q9 bank, skip step 4 and the masks; layer 39 plain
  TQ9 single bank.)
- Keep existing non-native path untouched behind the metadata flag.

### W4 — HIP/CUDA kernels (speed; after correctness on CPU)
- `ggml/src/ggml-cuda/ggml-cuda.cu`: add `PTQ1_0`, `TQ9_0` to the
  `MUL_MAT` / `MUL_MAT_ID` (and `GET_ROWS`) type whitelists; type size tables.
- `ggml/src/ggml-cuda/mmvq.cu`: vec kernels for PTQ1_0 (base-3 120+8 decode,
  same as CPU `ggml-cpu/quants.c`) and TQ9_0 (two base-3 planes ×3 + d),
  dispatch switch entries. MUL_MAT_ID already routes through `mul_mat_vec_q`.
- `ggml/src/ggml-cuda/convert.cu`: `dequantize_row_{ptq1_0,tq9_0}_cuda`
  entries for convert/get_rows ops.
- `ggml-cuda-try-fuse.cu` (optional): fused gate/up/SiLU fuse for the new types.
- Cross-check GPU vs CPU logits (bit/1e-3) on a fixed prompt.
- `gguf-py/gguf/constants.py`: add TQ9_0 enum if the loader/reader needs it.

### W5 — Gates (in order)
1. Python round-trip exact.
2. 2-layer native GGUF smoke in Loom (loads, logits match PyTorch fold sim).
3. Full native GGUF: `llama-perplexity` on the fixed 9 KB wikitext slice
   (compare to PyTorch PTQ sim numbers), then greedy chat smoke (6 prompts →
   expect 6/6 stop with think→final content), then 8×80 free-run, then
   24-sequence held-out subgroup eval via server logits if convenient.
4. GPU kernel parity + speed check.
5. S0 100-item panel with `serve-s0.sh` updated (new model,
   `expert_used_count=int:16`).

## 3. Sequencing / rough effort

| step | what | effort |
|---|---|---|
| M0 | W1 exporter + Python round-trip | ~1 day |
| M1 | W2 TQ9_0 type + CPU vec_dot + tests | ~1 day |
| M2 | W3 loader + native MoE graph (CPU fallback) — first full Loom smoke | 2–4 days |
| M3 | W4 HIP kernels for PTQ1_0/TQ9_0 + parity + speed | 2–4 days |
| M4 | W5 gates + S0 panel | 1 day + panel time |

Correctness signal (W5 steps 1–3) is achievable on CPU fallback before the
GPU kernel work; GPU kernels are needed for usable speed (existing Loom PTQ
smokes were CPU-expert, ~7.6 tok/s).

## 4. Risks
- `get_rows` on int32 maps + masking weights adds ~10 small graph ops/layer;
  acceptable but must keep shapes consistent (broadcast dims for MUL_MAT_ID
  3D tensors).
- PTQ1_0 `d` fp16 row scale: pack stores row scales as fp16 already, so exact.
  `mu_x`/fold vectors float32 in pack; store f16 (rounding negligible).
- Expert cache / host-resident path must handle the new tensors (start with
  `-ngl 99` VRAM-resident layers; check the expert-cache load path only if
  memory pressure forces host offload).
- The allocation ranking was measured with base experts at PTQ-3; native T0 is
  exact fold ternary, which is strictly better — re-checking the picks on the
  native base is a cheap follow-up (probe again with Δy = exact − native-T0).
