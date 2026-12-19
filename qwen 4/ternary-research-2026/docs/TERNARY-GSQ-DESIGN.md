# Ternary GSQ — decision-aware mixed-precision allocation for Scion experts

**Status:** design draft, 2026-12-16. Builds on ISTA GSQ-RCO (learned scalar
grids + per-tensor bit allocation under an exact size budget;
`qwen4-compression-handoff.md` §GSQ-RCO) and the S1-038…043 EOS-recovery
experiments (`LOG.md`).

## 1. Why a ternary-specific allocation?

ISTA RCO spends bits per tensor (down-projections > gate/up, layers differ)
for IQ2/IQ3-style quantizers of BF16 weights. Scion's situation differs in
three ways, each measured in S1-041…043:

1. **The fold pollutes gate/up.** Scion experts are centered ternary
   (`W_hat` + per-expert bias folded rank-1 at export). Merging
   `W + fold + adapter` into a dense matrix and re-quantizing with
   group-128 Lloyd scales (PTQ1_0) destroys EOS/`</think>` decisions
   (PTQ-all sim: FINAL 0/4, LM 1.00→2.49), while the exact packed form
   passes every gate. Projection ablation: gate/up exactness recovers
   LM 1.84→1.35; down exactness recovers nothing — the *inverse* of
   ISTA's down-heavy allocation, because the fold rank-1 term (outlier
   input channels) lands in gate/up.
2. **Damage is diffuse, not localized.** Single-layer exact restoration
   recovers ≤0.09 LM of a ~0.9 total gap. Allocation must be broad
   (many experts slightly upgraded), not a few layers exact.
3. **Decisions are the sensitive quantity.** EOS vs `\n\n` and
   `</think>` vs EOS margins are 1–3 logits; generic PPL sensitivity
   underweights them. ISTA-style allocation by output error alone
   misallocates for chat termination.

## 2. Sensitivity measurement (per layer × projection × expert)

For each expert matrix `W` (gate/up or down) and candidate precision
`p`, the quantization error energy under real activations:

```
Err_e(p) = Σ_j h_j · Σ_i (W_ij − Wp_ij)²          (gate/up, hx_diag)
Err_e(p) = Σ_i Σ_j (W_ij − Wp_ij)² · var_h_j(e)   (down, per-expert)
```

normalized by output energy `Σ_j h_j Σ_i W_ij²` (relative error is the
comparable quantity across layers; absolute hx-weighted error merely
tracks activation scale growth with depth).

Measured (PTQ-3, S1-044): gate/up relative error median 0.42%,
p99 2.2% concentrated in **layer 1** (the PLE layer, all experts ~2.3%);
down relative error mean 0.16–0.40% with a scattered tail
(top experts 3–5%, layers 17–38).

**Decision weighting:** multiply by a decision-sensitivity factor
`D_e` measured by gradient probe — one backward pass per calibration
sequence on the EOS/concluding-boundary loss, accumulating
`|⟨∂L/∂y_e, Δy_e⟩|` over tokens routed to expert `e`. Experts whose
quantization error moves EOS/`</think>` logits get priority beyond
their LM weight. (Ablation evidence: single-layer decision gains are
≤0.17 — diffuse — so `D_e` is expected to be diffuse too, with
layer-1 gate/up and late-layer down tails as the spikes.)

**Validation (S1-046, S1-047):** error-energy ranking ≈ random
(LM 2.411 vs 2.373), while decision-gradient ranking gains 0.241 LM
vs random's 0.065 — the ranking signal is in the decision weighting,
not the raw error. Out-of-sample confirmation (scores from 16 train
sequences, evaluated on all 24 held-out sequences): decision-ranked
q9 (L39 q9) LM 1.757, FINAL 8/24, concl 0.870 vs equal-byte random
1.980, FINAL 2/24, concl 0.522; paired per-sequence **24/24 wins**
(mean ΔLM −0.224; −0.142 without L39 q9). Uniform q9 remains higher
absolute quality (LM 1.525, FINAL 19/24) at ~5× upgrade bytes — the
allocation is a quality-per-byte win, not free quality. Scores are
heavy-tailed and mid-layer concentrated (L12–18 = 41% of total
decision score). Per-expert granularity matters: top-998 experts
capture 54% of decision score mass vs ~19% for per-(layer,proj)
allocation at equal bytes. Export pick list:
`s1/eos-recovery/alloc-picks-mixedprec.json`.

## 3. Allocation (RCO analogue)

Tiers per expert matrix: `T0` base-3 ternary (1.585 bpw payload),
`T1` 2-plane 9-level ternary (3.17 bpw; values `a·t1 + b·t2`,
`t∈{−1,0,1}²`, giving `{-4..4}` at `a=1,b=3` scaled), `T2` fp16.
Greedy Lagrangian allocation under a byte budget `B`:

```
start all T0; repeatedly upgrade the (e,p→p+1) with max
  (Err_e(p)·D_e − Err_e(p+1)·D_e) / (bytes(p+1) − bytes(p))
until budget exhausted.
```

This mirrors GSQ-RCO's per-tensor allocation but at **per-expert**
granularity with a **decision-weighted** distortion metric and
**ternary-native tiers**. Expected first allocation from current
measurements: layer-1 gate/up → T1 (uniform 3× median relative error),
down-projection tail experts (rel. err >3%) → T1, late-layer gate/up
by absolute error — a few hundred MB total, vs F16-last-K at several GB.

## 4. Container / runtime

Per-expert precision requires a native format (GGUF tensor type is
uniform per tensor today). Proposed block layout per expert matrix,
grouped by input columns (128) within each row:

```
[precision class: u8 per expert-matrix]  (stored in a side tensor)
per row-group block: [base-3 codes 26B | fine plane 26B (T1 only) |
                      row scale fp16 | group scale fp16]
col_scales: fp16[in] per expert (side tensor, shared across rows)
```

Fold/adapter handling (the hard part): two options —
(a) **merged ternary2d**: quantize merged `W+fold+AB` with 2D
row/col scales into the block format above (single matmul at runtime,
no epilogue). **Ruled out by simulation (S1-045):** FINAL 0/6,
concl 1/6, LM 2.44 vs exact 1.33 — re-quantizing merged weights to
3 levels loses the decisions just like PTQ group-128 Lloyd.
(b) **separate fold epilogue**: runtime computes
`y = x@W^T + (x·μ)·v/||μ||² + x@(AB)^T` with small extra matmuls in
the MoE graph (exact packed semantics, more graph surgery in the
Loom fork). Note the fold scalar `(x·μ)/||μ||²` is per-token,
shared across experts in a layer — only the `v_e` broadcast differs.
Hybrid tiering follows: T0 = base-3 + separate fold (exact packed
semantics), T1 = merged 9-level (fold included; sim-proven:
FINAL 3/4, LM 1.31), T2 = fp16 merged.

Runtime work: new ggml type(s) (enum, block struct, quantize/dequantize
reference, CPU vec-dot, HIP vec-dot, ops dispatch, type traits) —
the PTQ1_0 implementation touches ~6 files and is the template.

## 5. Validation gates

1. PyTorch sim of the allocated mixed model (exact dequant semantics):
   FINAL/concluding/LM gates as in S1-039.
2. Exporter writes the native container; Loom loads and quantize/
   dequantize round-trips bit-exact vs sim.
3. Loom short-chat smoke (stop + content), then frozen S0 panel.
4. Allocation ablation: T-GSQ allocation vs uniform-tier baselines at
   equal bytes (the RCO claim must beat uniform q9 and uniform ternary).

## 6. Open questions

- Down-projection per-expert `H` diagonals: recompute from calibration
  activations (chat + wikitext) — `hx_diag` exists for gate/up only.
- Decision-gradient probe cost/benefit vs pure error-energy ranking.
- Whether T1 (9-level) suffices for layer-1 gate/up or T2 is needed.
- HIP vec-dot performance for base-3 unpacking (LUT-based unpack is
  already used in PyTorch pack code; GPU kernel must match).
