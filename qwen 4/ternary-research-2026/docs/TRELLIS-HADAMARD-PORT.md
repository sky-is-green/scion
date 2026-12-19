# Trellis / Hadamard port note — EXL3, QTIP, Prism, flash-hadamard

> **Appendix to [`SCION-PLAN.md`](SCION-PLAN.md).** The master plan is
> authoritative for whether and when E4 runs. This file keeps the format,
> parity, and cost reference.

**Status:** investigation, no model changes yet  
**Date:** 2026-12-10  
**Scope:** what of EXL3/QTIP can move into GGUF, the Loom engine (Scion branch), and Facet; what cannot; the first experiments.  
**Related:** [`SCION-PLAN.md`](SCION-PLAN.md), [`VRAM-LEVERS.md`](VRAM-LEVERS.md), `facet-repo/`, `strata/tools/trellis/`.

---

## 1. Bottom line

- **Hadamard folding is already possible in our GGUF stack.** The Loom release
  branch and the Loom Scion branch read `prism.hadamard.*` metadata and apply the activation
  rotation; the Strata packer (`tools/iq_pack.py`) understands folded expert
  packs. It supports **IQ2/IQ3 and TQ trellis** experts, but **not Q2_0**.
- **A full EXL3 GGUF type is possible but is a real port.** The format is a
  16×16 tile trellis with per-input/output FP16 scales, not a 1-D block quant.
  The decode kernels already exist in Strata (`src/dsv41/vendor/exl3.cu`, HIP)
  and upstream ExLlamaV3 has ROCm kernels. The missing work is the GGUF
  container/type, loader, CPU reference, and graph integration.
- **The local probe says the Hadamard is real but modest on weight MSE:**
  3.5% relative-L2 improvement at ternary, ~7.5% at a 9-level proxy. Two-sided
  rotation and per-channel RMS scaling add almost nothing. Block 128 is as good
  as 256/1024. **The trellis codebook is the bigger lever, not the Hadamard.**
- **First move:** build a Hadamard-folded **Facet IQ2/IQ3** body using the
  existing `prism.hadamard` path, and run the full-model gate. If it wins,
  keep it; if it does not, do not port the trellis container just for the
  rotation.

---

## 2. EXL3 format in one page

EXL3 is ExLlamaV3's trellis quantization (QTIP lineage). A weight `y = x W`
with `k` inputs and `n` outputs is stored as:

```
trellis  int16[k/16][n/16][16 K]   # 16x16 tiles, each a tail-biting ring
suh      fp16[k]                   # input channel scale (sign + magnitude)
svh      fp16[n]                   # output channel scale (sign + magnitude)
```

- A 16×16 tile is a ring of 256 positions; position `i` advances the bitstream
  by `D(i)` bits (`K` for integer K, alternating for half-integer K). Its
  16-bit "window" is the ring bits `[S(i)-16, S(i))`, read MSB-first, wrapping
  modulo the ring length. The low `D(i)` bits are new; the top bits are the
  previous window's low bits (tail-biting).
- Packed tile: the ring as 32-bit words, ring bit 0 at the MSB of word 0,
  stored little-endian as `16 K` uint16 words = `32 K` bytes per tile.
- Codebooks (16-bit window -> fp16 value):
  - `3inst` (cb 0): `x = state*89226354 + 64248484`;
    `x = (x & 0x8fff8fff) ^ 0x3b603b60`; value = fp16 sum of the two halves.
  - `mcg` (cb 1): same but `x = state*0xCBAC1FED`.
  - `mul1` (cb 2): `x = state*0x83DCD12D`;
    `value = fp16(1024 + bytesum(x)) * fp16(0x1EEE) + fp16(0xC931)`.
- Dense weight: `W = diag(suh) H W_hat H diag(svh)`, with `H` the 128-point
  normalized Sylvester Hadamard applied per 128-block on both axes.
- The quantizer is not RTN: it runs a **Hessian-weighted, tail-biting Viterbi**
  per tile, a global scale search, and a post-quantization refit of `suh`/`svh`
  (`exllamav3/modules/quant/exl3_lib/quantize.py`).

The `h3/h4/h5/h6` in the model names are bitrate profile labels; the code
fixes the Hadamard at 128.

**Reference:** `exllamav3/tests/testlib/trellis.py` is an independent NumPy /
Torch implementation of the codebook, packing, dequant, and linear. It is the
best parity target for any port.

---

## 3. QTIP / Hadamard math, and what our probe says

The rotation is a block-diagonal normalized Sylvester Hadamard with explicit
±1 signs:

```
R = blockdiag(H_b diag(s_k) / sqrt(b))
H_b[i,j] = (-1)^popcount(i & j) / sqrt(b)
```

For a linear `y = x W` (row-vector convention), folding the input side gives:

```
W' = W R^T          # store this
x' = R x            # apply at runtime
y  = x' W'          # = x W
```

`prism.hadamard` uses `W' = W diag(s) H` and runtime `H (s*x)`; with `H`
symmetric and orthonormal this is the same transform.

**Probe (real Qwen4 FP8 experts, 8 tensors, layers 0/20, experts 0/7):**

| quantizer | raw rel-L2 | H128 rel-L2 | relative gain |
|---|---:|---:|---:|
| Lloyd ternary (Q1_0/Q2_0 rule) | 0.437–0.463 | 0.4315–0.4326 | ~3.5% |
| 5-level uniform | 0.420–0.467 | 0.4087–0.4117 | ~6% |
| 9-level uniform | 0.211–0.239 | 0.2043–0.2059 | ~7.5% |

- Block 128, 256, and 1024 are within noise of each other. Use 128: it matches
  the g128 quantization group and the EXL3 kernel.
- Two-sided `H_out W H_in` and row/col RMS preconditioning add <0.1% over
  input-only H128 on weight MSE. The EXL3 gain is in the trellis + Hessian, not
  in the two-sided rotation.
- This is a **weight-MSE proxy**, not PPL. The full-model gate is still
  required.

Scripts:
`scion/qwen 3.8/moe/qwen4_hadamard_probe.py`,
`qwen4_hadamard_probe2.py`, results in `qwen4-hadamard-probe*.json`.

---

## 4. What we already have

| asset | what it gives us |
|---|---|
| `scion-llama.cpp-qwen4` / `loom-v1.0.1` | `prism.hadamard.*` metadata, `build_hadamard_input`, `llama_mul_mat_hadamard`, graph coverage verification. |
| `strata/tools/iq_pack.py` | reads `prism.hadamard.*`, writes `hadamard.txt` + native pack v5; refuses folded Q2_0; supports IQ2/IQ3 and TQ trellis. |
| `strata/src/kernels/cpu/native_hadamard_test.cpp` | end-to-end check of a folded trellis expert vs llama.cpp's graph; the exact runtime contract. |
| `strata/src/dsv41/vendor/exl3.cu` + `include/strata/dsv41/exl3.hpp` | EXL3 codebooks, tile decode, GEMV/GEMM, MoE, input/output H128; CUDA and HIP. |
| `strata/tools/trellis/tqenc.*` | tail-biting Viterbi encoder for TQ2_T/TQK6/TQK7 and experimental K5/K4; CPU, AVX2, AVX-512, HIP. |
| `scion/qwen 3.8/scion_moe/rotation.py` | normalized Sylvester H, SHA-256 ±1 signs, block sizes, absorb/unabsorb, norm folding. |
| `strata/src/kernels/cpu/hadamard.cpp`, `strata/build-hip/ggml-tq-overlay/fwht.cuh` | CPU and CUDA FWHT implementations. |
| `bonsai2-ternary-forensics/docs/HADAMARD-VERIFICATION.md` | verified block-1024 Prism/Bonsai spec: 401 forward-rotated + 1 inverse (embedding), zero share ~1/3. |

This is why the port is not from zero: the **Hadamard-folded GGUF path** and a
**HIP EXL3 decode kernel** already exist. The missing piece is the container
plumbing for a full EXL3 tensor, not the math.

---

## 5. GGUF port options

### A. Hadamard fold into existing IQ2/IQ3 (recommended first)

Use the existing `prism.hadamard` path; no new GGUF type.

Pipeline:

1. Take the F16 expert tensors (gate/up/down) from the FP8 source.
2. Choose block `b = 128`, explicit ±1 signs per width (`n_embd`, `n_ff`).
3. Fold each expert: `W' = W diag(s) H_b` per 128 input columns.
4. Quantize the folded weights with `llama-quantize` (IQ2_S/IQ2_XS/IQ3_XXS)
   using the existing imatrix.
5. Add `prism.hadamard.*` metadata to the GGUF:
   - `version=1`, `block_size=128`,
   - `transform=normalized-sylvester-walsh-hadamard`,
   - `axis=input-last-dimension`,
   - `sign_mode=explicit`,
   - `sign_widths=[n_embd, n_ff]`, `sign_values=[...]`,
   - `weight_names=[blk.N.ffn_{gate,up,down}_exps.weight, ...]`.
6. Run on the Scion/Loom engine, which applies `H(s*x)` to the folded expert
   inputs and verifies graph coverage.

Why first: the engine support is already there, the packer already refuses
unsupported Q2_0, and the experiment is a pipeline + full-model eval, not a
kernel project. If it gives a real PPL/HS/AIME gain, it is a Facet win with no
new format.

Effort: days. Risks: metadata/name mapping, imatrix on folded weights, the
Qwen4 MoE graph coverage check, and the PLE/MTP path (not folded).

### B. Full EXL3 tensor type in GGUF (big)

The Strata `exl3.hpp` already defines the target `Mat`:

```
trellis  const uint32_t*  // 16x16 tiles, 16 K uint16 per tile
suh, svh const uint16_t*  // FP16 input/output scales
k, n, K, cb, ld
```

Work items:

1. A new `ggml_type` (or a custom tensor class) for the 16×16 tile trellis.
   `blck_size` is 256 weights per tile, `type_size = 32*K` bytes; the layout is
   2-D tiled, not `ggml_row_size`-compatible.
2. GGUF loader mapping: `trellis`, `suh`, `svh` per matrix; separate 1-D
   tensors are the simplest carrier.
3. CPU reference decode + dot (use `tests/testlib/trellis.py` for parity).
4. GPU/HIP matmul: reuse the Strata `exl3.cu` kernels, or upstream's ROCm
   kernels. The Strata kernel already handles GEMV/GEMM/MoE/prompt and the
   128 Hadamard on both sides.
5. Graph integration: the kernel applies `suh`/`svh` and both Hadamards
   internally; the GGML graph needs a custom op, not separate FWHT nodes.
6. Quantizer: port `quantize.py` (Hessian, Viterbi, scale search) or reuse the
   `tqenc` search for a compatible layout.

Effort: weeks to months. Main risks: 2-D tiled layout in GGML, Qwen4 MoE/PLE/
MTP integration, and keeping CPU/GPU bit-identical. Do not start this until the
reference eval (2.17/3.17 bpw) shows the trellis is clearly worth it.

### C. TQ trellis bridge (existing types)

The llama.cpp fork already has TQ2_T/TQK6/TQK7 (ggml 144–146), the `tqenc`
encoder, and `prism.hadamard` folded expert support. This is a faster trellis
bridge than full EXL3, but the rates are lower (1.375–1.75 bpw) and the
codebook/search differ. Use it to validate the folded-trellis runtime and the
low-bit quality floor, not as an EXL3 replacement.

---

## 6. Facet plan

**Target:** IQ2_XS/IQ2_S or IQ3_XXS experts with a block-H128 fold, on the
existing engine path.

1. Build a folded **Facet small** (IQ2_XS/IQ2_S) and a folded **Facet quality**
   (IQ2_S/IQ3_XXS) from the FP8 source.
2. Compare against the released Facet bodies on PPL 200x512, HS1000, AIME-30,
   and held-out wikitext.
3. If the fold wins, keep it; if it ties, prefer the released body (no metadata
   complexity).
4. The expected gain from H128 alone is small (single-digit weight MSE); the
   trellis is the bigger lever. Do not over-invest in the fold if the full-model
   result is within noise.

The engine support and the packer already understand the metadata, so this is
the cheapest real test of the idea.

---

## 7. Scion plan

The `iq_pack.py` explicitly refuses a Hadamard-folded **Q2_0** expert: the
engine's Q2_0 rows cannot rotate. Options:

1. **Add Q2_0 rotation support** to the Loom Scion branch and the Q2_0 native path.
   The `native_quant_act`/`native_gu_rows` path already does the rotation for
   the TQ trellis types; adapting Q2_0 is medium work.
2. **Use a trellis type that already supports the fold** (TQ2_T/TQK6/TQK7),
   accepting the lower rate and the different codebook.
3. **Skip the fold for Q2_0** and put the effort into the trellis codec; the
   probe says the Hadamard-only gain at ternary is ~3.5% relative, unlikely to
   close the 10.4 → 8.7 gap.

The pure Scion line still needs a better codec (S1 LSQ4) first; the Hadamard is
a secondary lever, not the rescue.

---

## 8. flash-hadamard review

The library is `latrixlabs/flash-hadamard` (Apache-2.0): CUDA kernels that fuse
RMSNorm, SwiGLU, RoPE, Hadamard rotation, and FP8/MXFP4/NVFP4 quantization.
It is a **performance** library for online rotations, not a new quantization
algorithm. The transform is the same normalized Sylvester Hadamard (block 128
in the published benchmarks).

- Not directly usable on the 7900 XT (CUDA-only) and not aimed at ternary/Q2.
- The useful idea is the fusion pattern: rotate activations in the same kernel
  as the norm/quantization, never materialize the rotated tensor.
- For offline quantization, a PyTorch FWHT is enough (the probe uses one).
- For runtime, the Scion/Loom `prism.hadamard` path and the Strata HIP
  `exl3.cu`/`fwht` kernels are the AMD equivalents.
- Revisit only if we need an online H128 kernel on AMD; the math is already
  covered.

---

## 9. Recommended sequence

1. **Folded Facet IQ2/IQ3** (local, days): build and run the full-model gate.
2. **EXL3 reference eval** (local 7900 XT if the MoE path works, else a short
   CUDA pod): 2.17 and 3.17 bpw, same harness. This establishes the trellis
   ceiling.
3. **Decide:** if folded Facet captures most of the gain, stop at the fold.
   If EXL3 is far ahead, port the trellis type (option B) using the Strata HIP
   kernels and the `tests/testlib/trellis.py` parity.
4. **Scion:** S1 LSQ4 first; add Q2_0 rotation only if the folded Facet result
   is strong and the ternary fold is worth it.
5. **Do not** count any of this as a Scion checkpoint until it is a Scion base
   + Scion codec + Scion correction, evaluated as one file.

---

## 10. Risks / costs

- The 2-D tiled EXL3 layout is not a standard GGML block; the loader and
  `ggml_row_size`/`nbytes` assumptions need care.
- The EXL3 kernels are per-matrix and apply both Hadamards internally; a GGML
  custom op is needed rather than a simple `ggml_mul_mat`.
- Qwen4 is a custom MoE with PLE, MTP, and hyper-connections; only the routed
  experts should be folded first.
- The full EXL3 type is a multi-week project; the Hadamard fold is a multi-day
  experiment.
- CPU/GPU parity and the existing `prism.hadamard` coverage check are the
  safety nets; keep them as gates.
