# Scion codec design — beyond Q2_0

> **Appendix to [`SCION-PLAN.md`](SCION-PLAN.md).** The master plan is
> authoritative for the codec decision and queue. This file keeps the design
> rationale and the VQ2 probe detail.

**Status:** design + first fidelity probe, 2026-12-11  
**Scope:** the routed-expert codec for a pure 2-bit Scion checkpoint. Facet/Strata
serving is a separate track.

---

## 1. What failed

S0 (`Q2_0_G128`, Lloyd) and S1 (`Q2_0_G128`, LSQ4 + imatrix) both failed the
reasoning gate:

| build | PPL 200x512 | HS1000 | AIME-30 | short chat |
|---|---:|---:|---:|---|
| S0 + branch | 10.5326 | 70.9% | 0/30, 30 capped | no stop |
| S1 codec-only | 12.9521 | 70.9% | — | no stop, corrupt code |
| S1 + S0 branch | 9.5957 | 74.0% | 0/30, 30 capped | no stop |
| Facet small (IQ2) | 8.6939 | 80.7% | 20/30 | clean |
| Hybrid (IQ2 + Scion branch) | 7.2326 held-out | 81.1% | 14/30 | clean |

LSQ4 + imatrix is a real gain (uncorrected S0 15.90 → 12.95 at 200x512), but
AIME and termination do not move. The blocker is the **scalar 4-level codec**,
not the correction branch and not 2 bits per se: a 2-bit IQ codec with the same
branch reasons.

## 2. Requirements

- Routed experts at **2.0–2.2 bpw**, same order as `Q2_0_G128` (2.125) and
  `IQ2_XXS` (2.0625).
- GGUF tensor type + Loom CPU/HIP decode; Strata can follow once Loom is stable.
- A bank the branch trainer can decode from, so the branch is codec-matched.
- Self-contained checkpoint with its own eval and hash; no Facet body.
- Encode/decode fast enough for gfx1100; no FP8/FP4 hardware assumptions.

## 3. What we can reuse

- **IQ2_XXS block layout**: 66 bytes per 256 weights = 2.0625 bpw. It is
  32 sub-blocks of 8 weights; each sub-block has an 8-bit index into a
  256-entry 8-D grid and 8 sign bits; one fp16 scale per 256 weights:
  `w = d * grid[idx] * sign`.
- **IQ2_XS/IQ2_S** grids, sign codebooks and HIP kernels.
- **EXL3/QTIP trellis** (`strata/src/dsv41/vendor/exl3.cu`,
  `tests/testlib/trellis.py`) for a later, higher-upside step.
- **Hadamard/FWHT** (`scion_moe/rotation.py`, `prism.hadamard`) for an optional
  rotation before codebook assignment.
- **Q2_0-LSQ4 encoder** (`qwen4exp_proxy._encode_slice_lsq4`) as the scalar
  baseline and the branch-bank reference.

## 4. Candidate A — Scion-VQ2 (first)

Keep the IQ2_XXS block exactly, replace its fixed grid with a **learned
256×8 codebook**.

- **Rate:** 2.0625 bpw + one codebook. A global codebook is
  256×8×2 B = 4 KiB; a per-tensor codebook is ~0.5 MB over 120 expert tensors.
- **Encode:** per 256-weight block, solve the scale (absmax or LSQ); take
  magnitudes and sign bits; find the nearest 8-D codebook vector per sub-block.
- **Codebook train:** k-means (K=256, 8-D) on normalized magnitude vectors from
  real Qwen4 experts, optionally after H128 rotation. Start with one global
  codebook; add per-projection/per-layer codebooks only if the probe shows a
  clear gap.
- **Decode:** table lookup + sign + scale. This is the IQ2_XXS decode with a
  different table, so the HIP kernel can be adapted rather than written from
  scratch.
- **Why it should work:** Q2_0 has four scalar levels and no vector structure.
  VQ2 keeps 8-weight magnitude patterns and exact sign bits at the same rate,
  which is the property that separates IQ2 from Q2_0.

**Integration options, in order of effort:**

1. New GGUF type `SCION_VQ2`, same 66-byte block, plus a codebook tensor /
   metadata table; CPU and HIP decode share the block parser.
2. If a single global codebook is enough, load it once at model load and pass
   it to the kernel (constant/global memory).
3. Reuse the `IQ2_XXS` type only if the codebook is compiled in; do not
   overload IQ2 files.

## 5. Candidate B — ternary trellis (later)

- 2-bit trellis with a small state (4–16), Hadamard rotation, per-group scale.
- Better at capturing inter-weight correlation than an 8-D VQ, but a larger
  kernel/format port.
- Only start if VQ2 fails to beat IQ2_XXS by a useful margin.

## 6. First probe — fidelity, not PPL

Use real Qwen4 experts from the FP8 checkpoint (layers 0/20, experts 0/7,
gate/up/down). Compare:

| codec | rate | notes |
|---|---:|---|
| Q2_0-LSQ4 + imatrix | 2.125 | current S1 |
| IQ2 (Facet: XS gate/up, S down) | 2.31 / 2.56 | fixed-grid reference |
| VQ2 global codebook | 2.0625 + 4 KiB | learned grid |
| VQ2 + H128 | same | rotation before assignment |

Metrics:

1. Relative weight L2 error.
2. **Expert-output relative L2** on random unit-ish inputs:
   `down(silu(gate(x)) * up(x))` vs the FP8 expert.
3. Gate/up pre-activation error, since routing and SwiGLU amplify weight error.

### Rate-matched and per-tensor result

| codec | rate | w gate | w down | expert output |
|---|---:|---:|---:|---:|
| Q2_0-LSQ4 | 2.125 | 0.416 | 0.401 | 0.609 |
| IQ2 (XS gate/up, S down) | 2.396 | 0.322 | 0.264 | 0.484 |
| VQ2 per-projection | 2.208 | 0.324 | 0.308 | 0.484 |
| **VQ2 per-projection + H128** | **2.208** | **0.313** | **0.304** | **0.473** |
| VQ2 per-tensor + H128 | 2.208 | 0.312 | 0.304 | 0.475 |

- Per-tensor codebooks (4 KiB each) add **no** gain over one codebook per
  projection; the 8-D distribution is stable enough. Keep the metadata small.
- The best VQ2 beats IQ2’s expert-output error by ~2% at ~8% fewer bits. That
  is a real but modest win, not enough to justify a new GGUF type on its own.
- The down projection remains the weak spot: IQ2_S spends 2.5625 bpw and wins
  weight error; VQ2’s 2.5-bpw down is still behind.
- **Conclusion:** an 8-D VQ with signs is “IQ2-class at a lower rate.” To make
  Scion codec-differentiated, the next step is a trellis/residual stage across
  sub-blocks (captures the correlation the 8-D VQ misses), not a bigger
  codebook.

Gate: VQ2 must beat Q2_0 by a large margin **and** be at least as good as
IQ2_XXS. If it only ties IQ2, the codec is not differentiated enough to justify
a new GGUF type; use IQ2 as the reference or go to the trellis.

## 7. If the probe wins

1. Write the GGUF type and a bit-exact CPU decode; add a HIP decode/dot path.
2. Build `s1-vq2` with the existing body/MTP/PLE and the VQ2 experts.
3. Train the rank-512 both-branch on the VQ2 bank (the LSQ4 bank flag
   generalizes to a `vq2` bank).
4. Evaluate PPL/held-out/HS/AIME/short chat against Facet small and S1.
5. Only a clean reasoning win opens the 1-bit ladder.

## 8. Non-goals

- Do not compress the PLE table.
- Do not use the hybrid as a Scion checkpoint.
- Do not port the full EXL3 runtime before the fidelity probe says a codebook
  is worth it.
