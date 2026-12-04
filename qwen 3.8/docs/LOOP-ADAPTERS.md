# Loop adapters — research memo (2026-12-04)

> **Historical memo, kept from the closed QFN lane.** It predates the Q0/Q1
> runs. Its 35B-first recommendation is superseded by the QFN-first plan and by
> the measured results in [QFN-LOOP.md](QFN-LOOP.md). Public numbers below are
> author-reported unless marked otherwise.

**Status at time of writing:** research only. No GPU run, no download, no
training, no Scion repo change.
**Scope:** the Dec-2026 wave of tiny recurrent-depth adapters on frozen models; how the
public examples are built; what the papers and independent measurements say; what it
changes for Scion v3.
**Rule:** public numbers below are author-reported unless marked otherwise. Sample sizes
are small (18–175 items) and most results are not independently replicated. Treat them as
signals to test, not as baselines.

**Update 2026-12-04 (post-research):** the lane adopted a **QFN-first** plan in `PLAN.md`.
The 35B-first recommendation in §7 is superseded. The local QFN serving path is proven
(Strata, 26–33 tok/s, PLE on SSD); the remaining work is the QFN loop graph and the GGUF
PLE row reader, not a pod.

---

## 0. TL;DR

1. **The wave is real.** At least four independent recipe families and a dozen public
   adapters now turn a frozen model into a depth-recurrent one with 26–268 MB of extra
   weights (0.006–0.23% of parameters; the 35B-A3B PEFT LoRA is 757 MB). The common
   shape: repeat the **middle 25–40% of layers** 2–4×, add a tiny trained
   entry/mixer/adapter, keep the prelude and coda once, and run T=1 bit-exactly like the
   base.
2. **The adapter is generic; the weights are not.** The wiring transfers between models;
   the trained adapter does not. The 35B-A3B Phai adapter (6.5 M params, same
   `qwen3_5_moe` architecture as Scion-35B-A3B) lowered held-out loss 15% and produced
   **no generation gain** (HumanEval 20→19, KodCode 7→5, IFEval 11→12). Its author warns
   it learned Phai's own activations and routing. Do not expect a public adapter to drop
   onto Scion zero-shot.
3. **Training is mandatory.** Naive training-free looping usually degrades. The good
   training-free variant (damped sub-steps) gives +1–8 pp on easy/mid benchmarks, not the
   +8–25 pp reasoning gains the trained adapters report. The adapter is small; the data,
   conditioning and controls are the moat.
4. **The loop is trained depth, not free depth.** Local Inkling forensics (same runtime
   family, 2-bit experts): loop 3 PPL 6.53; loop 2 10.33; loop 4 9.91; generation 6/6 vs
   3/6 vs 3/6. Off-schedule passes amplify quantization error; the trained schedule does
   not (Q2 gap +2.9% at loop 3, +6.4%/+7.6% at loops 2/4).
5. **Keep the loop path high precision; let the experts be ternary.** This is the single
   most important design update. P0 already preferred arm E (ternary outer, core BF16,
   43.53) over arm D (ternary core, 46.05). Every public adapter is BF16/FP32; the ternary
   Bonsai results show a BF16 adapter on a 1.76-bit body can preserve or recover some
   capability, but the gain is smaller and task-dependent than on the BF16 base.
6. **PPL is not the metric.** The QFN T=2 overlay *raised* WikiText NLL 12.5% in an
   independent NInfer measurement; the Qwen3.8-27B FP64 reference on IQ3_S rises slightly
   with depth (1.914→1.929 NLL at T=3), and its Q4/Q5 run is flat/slightly worse at T=3
   vs T=2. The gains are on hard coding/math at 24k–64k caps and in token efficiency
   (25–45% fewer thinking tokens), not on likelihood.
7. **The current P1 eval cannot see the loop.** GSM8K/IFEval at 256 tokens are already
   truncated on the 1.7B base; PPL is neutral/worse. Judging a loop adapter on that set
   would produce a false negative. A new long-CoT paired set plus token accounting is
   required (new eval version + new baseline, per house rules).
8. **A matched no-loop control is mandatory.** The Phai adapter is the cautionary tale:
   any low-rank adapter trained on the same data lowers loss; only a flat control with
   matched parameters and data isolates the extra passes. The PLAN's P1 control language
   is now externally validated.
9. **Scion is unusually well positioned locally.** The Scion-35B-A3B body is local
   (11.3 GB), and `scion/moe/qwen35_moe_proxy.py` already trains correction branches on the
   frozen ternary body with compact 2-bit banks, verbatim GGUF bank seeding, output-KD and
   memory options. Missing: a loop wrapper, a full non-expert GGUF→HF loader (only 3/21
   Empero shards are local), and runtime loop support for `qwen35moe`/`qwen4exp`.
10. **Recommended first move:** approve a bounded two-stage plan — (A) local
    inference-only T=1 identity + damped training-free loop screen on Scion-35B (baked
    2-pass GGUF, no training) to see whether the body tolerates any loop; (B) if A is not
    a clear negative, train a ~7–20 M gated-workspace adapter on the frozen ternary body
    with a matched no-loop control, evaluated on the existing hard-90/subset30 plus a new
    long-CoT set. Do not start with FlashNext.

---

## 1. What changed since `PRIOR-ART.md`

`PRIOR-ART.md` was frozen on 2026-12-01. Its closest work was
**Looped-Qwen3.8-27B** (62.85 M adapter, frozen 27B dense, layers 24–39, T=2–4). In the
following days the same recipe was applied to MoE, frontier models, 35B-A3B, and ternary
bodies:

| release | base | adapter | loop | reported headline |
|---|---|---|---|---|
| `sliderforthewin/Looped-Qwen3.8-27B` | Qwen3.8-27B dense (also 1.76-bit Bonsai) | 62.85 M / 240 MB BF16 | L24–39, T=2/3/4 | LCB +6.3 to +22.5 pp depending on cap; 50–90% fewer think tokens; ternary body +5.6 pp Hard-18; KL drift −26% |
| `sliderforthewin/Looped-DeepSeek-V4.1-Flash` | DeepSeek-V4.1-Flash 552B MoE | 35.4 M / 71 MB BF16 | L24–35, T=2 | LCB 75.8→84.8; 13 hardest 61.5→84.6; −27% tokens; 1.75-bit Mac 57.6→75.8 with LoopCD |
| `alesha-pro/Looped-Qwen3.8-Flash-Next` | Qwen3.8-Flash-Next 125B-A6B + PLE | 70.2 M / 268 MB FP32 | L16–31, T=2 (trained 2–4) | LCB 77.7→85.7 at 64k; 57.5→77.5 at 24k; −33.5% tokens; +200 GSPO RLVR steps |
| `sliderforthewin/Looped-Qwen3.8-Flash-Next` | same | merged 268 MB | L16–31, T=2 | merged with a Direct-code tune: AIME 63.3→86.7, GPQA 80→92, LCB 57.5→80 at 24k |
| `SV212/Qwen3.6-35B-A3B-Looped` | Qwen3.6-35B-A3B 35B-A3B | 757 MB PEFT (673 LoRA + 84 routers) | L12–27 ×3 | LCB 67.5→87.5, AIME 90→93.3, HMMT 78.8→84.8, HumanEval 94.5→93.9 |
| `UnfitRuler/Looped-Qwen3.6-35B-A3B-MLX` | same, 4-bit MLX | 68 MB / 17.8 M | L12–27, T=2/3 | own 40-task suite 45→92.5 (small, selected; anecdotal) |
| `ramachandrajoshi/LoopedPhai-A1-35B` | Qwen3.6-35B-A3B post-train, FP8 | 6.5 M / 26 MB | L16–27, T=2–4 | loss −15% at T=3, **no generation gain**; no-loop control pending |
| `junafinity/Ternary-Bonsai-2.5-27B-Uncensored-Looped` | 1.76-bit ternary Bonsai 2.5 | 62.8 M v3.1 adapter | L24–39, T=2 | thinking-on MMLU 70→80; no speed cost; loop adapter trained on BF16 |
| `Vnswz/Qwen3.8-9B-Loop6-Adapter` | Qwen3.8-9B Q4_K_S GGUF | 45 MB / 23.65 M | 24 of 32 layers, K=1–6 | direct-from-GGUF training on 8 GB; held-out NLL 0.426→0.178; small custom probe 70→90/90 |
| `vaultpls/LFM3-1.7B-Looped` | LFM3-1.7B | none (training-free) | L8–11 duplicated once, 0.5 damping | ARC-Easy 60.8→69.2, ARC-C 30.0→34.1, PPL −2.3%, ~11% slower |

The gap table in `PRIOR-ART.md` §7 is now partly obsolete: looped ternary bodies and
looped 35B MoE exist publicly. The remaining gap is narrower and sharper: **no published
work trains a loop on a ternary MoE body and measures it against the same body without a
loop**. That is still Scion's question, but the target must be re-scoped (see §5).

---

## 2. The four recipe families (how they did it)

### 2.1 Gated-workspace adapter (`loopedqwen` / Jason Titus)

The reference implementation: <https://github.com/jasontitus/loopedqwen> (MIT),
`looped_qwen38.py` + `train_loop.py`. Used by Qwen3.8-27B, DeepSeek-V4.1, QFN, Phai.

Forward pass, with prelude `L0..s-1`, core `Ls..e-1`, coda `Le..`:

```text
a   = prelude(x)                         # frozen, once
m0  = core(a)                            # pass 0, no adapter, bit-exact base
for p = 1 .. T-1:
    x = a + tanh(g_s(p,r)) * (rms_match(norm(m_{p-1}), a) - a)
          + g_m(p,r) * B(A [norm(m_{p-1}); norm(a)])          # WorkspaceEntry
    for each core layer i:
        x = CrossPassMixer_{p,i}(x, m_{p-1})                  # rank-128 message
        x = layer_i(x)                       # rank-16 LoRA inside its projections
    m_p = x
h = LoopCD-Hidden(m_{T-1}, m_ref, omega)                      # inference-only, 0 FLOPs
y = coda(h) + coda LoRA
```

Key details that make it work:

- **T=1 identity by construction.** Entry gates `g_s`, `g_m`, mixer `gamma`, and LoRA
  `B` are zero-init. At T=1 the adapter contributes nothing, so the model is bit-exact.
- **Pass conditioning.** Every gate is `base + pass_table[p-1] + rem_table[T-1-p]`; the
  adapter knows which pass it is and how many remain.
- **Per-pass KV/GDN state.** Each pass has its own KV cache and GatedDeltaNet state; the
  passes share weights but not context state. This is non-negotiable for hybrid models.
- **Deep supervision.** Loss on intermediate passes with quadratic weights (`p*p`), plus
  final-pass CE; top-128 sparse KL to the T=1 teacher; stop-token KL guard.
- **T sampling.** Train on T∈{2,3,4}; deploy any T; the pass/remaining tables clamp.
- **LoopCD-Hidden.** At inference, extrapolate the last hidden state along
  `m_{T-1} - m_{T-2}` (or `m_0`), RMS-matched. Zero extra FLOPs; typically +2–3 pp and
  lets you halve the loop count.
- **Optional RLVR.** QFN used 1,200 SFT + 200 GSPO RLVR steps; the RLVR stage is what
  compresses the thinking trace and recovers the Direct-code regression.

Sizes: 6.5–70 M params (0.006–0.23% of base), 26–268 MB. Training: 300–1,200 steps,
seq 768–4,096, frozen stem, LoRA + gates only. The 27B adapter trained on an 8-bit MLX
model; the DeepSeek adapter streamed MXFP4 experts from host RAM on one GPU (<$50);
QFN trained on H200-class hardware; Phai trained on a single 16 GB RTX 5060 Ti with FP8
experts streamed from CPU (11 h).

### 2.2 Layer duplication + LoRA + scalar gates (`SV212` / `UnfitRuler`)

The simplest PyTorch recipe, and the closest to the exact 35B-A3B architecture:

- Duplicate the core band `12..27` twice in the module list: 40 → 72 layers.
- Add two learned scalar gates (0.39023, 0.2784) at the band entries; the first copy is
  the base, later copies blend `h0 + g*(h - h0)`.
- PEFT LoRA: rank 256 on the band dense modules (attention, shared expert), rank 64 on
  the prelude/coda, rank 64 on the MoE router (`mlp.gate`), 600 steps, seq 8,192,
  lr 8e-6, gate lr 1e-3, BF16, gradient checkpointing, 3× V100 16 GB.
- Merge the adapter, bake the looped graph into a GGUF, serve with a patched llama.cpp
  (`QWEN_LOOP_NATIVE=1`, `QWEN_LOOP_GATES=...`).

This family does **not** use the full gated-workspace entry/mixer; it relies on the
duplicated layers + scalar blend + LoRA. It is cheaper to implement and already proven on
`qwen3_5_moe`. Its 757 MB adapter is much larger than the gated-workspace family, and the
MLX port (`UnfitRuler`, 68 MB / 17.8 M) shows the recipe can be shrunk substantially.
The MLX port adds pass-conditioned `WorkspaceEntry`, `CrossPassMixer`, sequence-mixer
LoRA, router LoRA and coda LoRA, i.e. it converges toward the gated-workspace design.

### 2.3 LoopBridge + per-iteration LoRA (`Vnswz` 9B, direct-from-GGUF)

The clearest public example that trains **directly from a quantized GGUF** on consumer
hardware, and therefore the most relevant to a ternary Scion body:

- Frozen base: Qwen3.8-9B `Q4_K_S` GGUF (5.2 GB). `FrozenInt4Linear` streams the 2D
  tensors in 4,096-row chunks into `uint8` nibbles + FP16 scales (~4.1 GB VRAM).
- Core blocks 4–27 (24 of 32) repeated up to K=6; prelude 0–3 and coda 28–31 once.
- Per-iteration **LoopBridge**: `core_in_k = h_prelude + RMSNorm(h_{k-1}) * s_k + e_k`;
  `h_k = h_{k-1} + tanh(g_k) * (Core_k(core_in_k) - core_in_k)`, with `g_k` near zero.
- Per-iteration **LoopLoRA**: rank-8, alpha 24, on `attn_output`, `ssm_out`, `ffn_down`
  for each k≥1; k=0 is frozen, so K=1 is exact.
- Separate per-loop KV/GDN cache (`per_loop`); `last_loop` corrupted long-context
  retrieval (10/10 → 0/10) and is not recommended.
- Training: native self-distillation (K=1 traces) + context distillation + top-64 KL
  anchor; the published recipe uses tens of steps on 200 examples (plus optional polish);
  6.3 GB peak on an 8 GB RTX 3070 Ti.
- Export: a GGUF adapter (`45 MB`) + a `llama.cpp-qwen-loop` fork with
  `qwen35.num_loops`, `LoopBridge`, per-loop LoRA, per-loop KV.

Caveat: the benchmark is a small custom probe (`/90`, 20-item injection set), not a
standard suite. The held-out NLL monotonicity (0.426→0.178 across K=1..6) is the more
credible signal, but it is still self-reported.

### 2.4 Training-free damped loop (`LFM3`, `Training-Free Looped Transformers`)

- Duplicate layers 8–11 once, renumber to 28 layers, scale the post-attention and
  post-FFN norms by 0.5 on both copies. This makes the loop the damped fixed point
  `h ← h + 0.5*(G(h) - h)` applied twice.
- No gradients, no new parameters, no data; stock llama.cpp; 1.84→2.10 GB Q8.
- Results: ARC-Easy 5-shot 60.8→69.2 (+8.4), ARC-C 30.0→34.1, HellaSwag +0.7,
  WinoGrande +2.7, wikitext PPL −2.3%, ~11% slower decode.
- Paper (arXiv 2605.23872): the same damped-substep idea, +2.64 pp MMLU-Pro on
  Qwen3-4B, +1.14 pp CommonsenseQA on Qwen3-30B-A3B, +1.20 pp OpenBookQA on
  Moonlight-16B-A3B. Naive reapplication degrades.

This is a useful **cheap screen**: it tells you whether the model tolerates a second pass
at all, without training. It is not a substitute for a trained adapter.

---

## 3. Research base

Grouped by what it changes. Dates are arXiv submission dates; most are 2026 preprints.

### 3.1 Retrofitting recurrence onto pretrained models

- **Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence**
  (2025-11, arXiv 2511.07384). Curriculum of recurrences; preserves performance at lower
  compute; beats post-training the non-recurrent model at matched compute. The
  foundational "retrofit" reference.
- **Training-Free Looped Transformers** (2026, arXiv 2605.23872). Inference-time wrapper;
  naive block reapplication degrades; damped sub-steps work across dense, MoE and
  MLA+MoE families. The LFM3 result above.
- **Language Models Can Manufacture and Scale Looped Transformers via Weight Rewriting**
  (2026-11, arXiv 2611.38273). "Altum": a frontier model edits the looped model's weights
  in a sandbox to fix hesitation past the trained depth; no training; +6% at 3 loops to
  +72% at 16 on math. Single preprint, not replicated; interesting because it attacks the
  trained-depth ceiling directly.
- **LoopFit** (2026-11, arXiv 2611.32175) — retrofits diffusion transformers, not LLMs.
  Included only as evidence that the retrofit pattern is spreading beyond language.

### 3.2 Stability, depth and training mechanics

- **How to build and train your recurrent-depth model: A fixed-point perspective**
  (2026-11, arXiv 2611.31513). Input injection = Halpern iteration; slowly vanishing
  step size converges with a polylog BPTT window; Lipschitz constraints for SwiGLU;
  Sparrow optimizer. The best current explanation of why truncated BPTT works and how to
  keep it stable.
- **Rectifying Latent Dynamics inside Looped Transformers** (2026-11, arXiv 2611.37814).
  Overthinking: first-loop update too large, late-stage drift; recurrent depth modulator,
  latent residual rectifier, update clipping; <5 M trainable params; preserves 95.2% at
  2× depth. Directly relevant to the "loop more, get worse" failure.
- **Rectified Looped Transformer** (2026-11, arXiv 2611.16265). Interpolated feedback
  between loops to stop hidden-state scale growth and perturbation amplification. The
  formal version of the same hazard.
- **SwiftLoop** (2026-11, arXiv 2611.31481). Position-wise freezing / adaptive depth;
  accuracy–compute trade-off. Serving optimization.
- **Late Entry in Looped Language Models** (2026-11, arXiv 2611.24576). Deep cached
  context substitutes for skipped token-local passes; 5.2–8.4× greedy-exact speedups.
  Serving optimization; not a training recipe.
- **Looping Deeper Without Growing the KV Cache** (2026-11, arXiv 2611.13378). Looped
  causal encoder-decoder; recurrence in the encoder; 36.8× less KV, 3.8× throughput on
  DeepSeek-V4.1 552B at 8 rounds. Relevant to FlashNext serving, not to the first 35B
  experiment.
- **Architectures and KV Replay for Depth-Recurrent LMs** (2026-11, arXiv 2611.19446).
  Recurrent KV replay; already in `PRIOR-ART.md`.
- **Prediction Dynamics in Depth-Recurrent LMs** (2026-09, arXiv 2609.21383),
  **Log-Depth Recurrent Language Modeling** (2026-09, arXiv 2609.28212),
  **Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning**
  (2026-05, arXiv 2605.26733). Supporting theory/diagnostics.

### 3.3 Depth scaling, iso-depth and RLVR

- **How Much Is One Recurrence Worth? Iso-Depth Scaling Laws** (NeurIPS 2026,
  arXiv 2604.21106). φ≈0.46; truncated BPTT drops it to 0.38; hyperconnections raise it
  to 0.65. Already in `PRIOR-ART.md`; still the best loop-health control.
- **Scaling Laws for Looped Mixture of Experts** (2026-09, arXiv 2609.40316). Recurrence
  × sparsity ≈2× total-param efficiency; looped MoE ≈2× larger non-looped MoE at matched
  compute. The quantitative premise.
- **Shallow Training, Deep Gains** (2026-12, arXiv 2612.03067). Reward fine-tuning at
  shallow depth outperforms full-depth training and transfers to deeper deployment;
  evaluated on Looped-DiT, Ouro, Dory, Huginn, SenseNova-Loop, LoopVL. Important for any
  RLVR stage: do not pay for full-depth rollouts.
- **Learning from Recurrence** (2026-11, arXiv 2611.33468) — depth-induced preferences;
  already in `PRIOR-ART.md`.
- **Loop Before You Leap** (BabyLM 2026, arXiv 2611.06206). A 12-layer stack repeated 4×
  beats a 48-layer Transformer by 5.4 BLiMP pp at matched inference compute; data-limited
  regime. Supports the premise but also shows the gains are modest on language modeling.

### 3.4 Decoding and serving

- **LoopCD — Decoding Looped Transformers Better for (Almost) Free** (2026-10,
  arXiv 2610.02185). Contrastive decoding over intermediate recurrent states; +3.2 pp
  pooled; halves loops while matching full-depth; 22.5–48.2% fewer FLOPs. Already in
  `PRIOR-ART.md`; now used by every public adapter.
- **LoopD: Diffusion Drafting for Looped Language Models** (2026-12, arXiv 2612.03418).
  Drafting for looped decoders; relevant to the P6 drafter.
- **Foresight-Guided Speculative Decoding for Looped Transformers** (2026-11,
  arXiv 2611.40037), **FlyingStart** (2026-11, arXiv 2611.34492), **Fold the Loop**
  (2026-11, arXiv 2611.25369). Serving optimizations; not first-move.

### 3.5 Quantization, ternary experts and MoE

- The Scion P0 record (`PLAN.md` §3): arm E (ternary outer, core BF16) 43.53 vs arm D
  (ternary core) 46.05; router agreement E 0.942, D 0.879. The core should stay high
  precision.
- **EAC-MoE** (ACL 2025, arXiv 2508.01625) and **ProQuant** (2026-10, arXiv 2610.30779):
  low-bit quantization biases expert selection; router calibration/KD and routing-
  consistent transforms fix it. Already in `PRIOR-ART.md`.
- **MoTE** (2025-06, arXiv 2506.14435), **ButterflyMoE** (2026-01, arXiv 2601.13563),
  **QMoE** (2023-10, arXiv 2310.16795), **MoQE**, **GEMQ**, **GSQ**. The protected
  full-precision path is a recurring requirement; our loop adapter is that path.
- **Bonsai / Ternary-Bonsai 2.5** (Prism ML) and the Jason Titus v3.1 adapter: the most
  detailed public measurement of a BF16 loop adapter on a 1.76-bit ternary body. Mixed
  results: Hard-18 +5.6 pp, thinking-on MMLU +10 pp, KL drift −26%; but the independent
  NInfer AIME run scored 20/30 at both T=1 and T=3 (no gain), while the official BF16
  base went 19/30 → 24/30. Treat "loop rescues ternary" as model- and task-dependent.

### 3.6 Local, directly relevant measurements

- **Inkling loop forensics** (`$WORK/inkling2-loop-forensics/docs/LOOP-STUDY.md`): trained
  depth matters; message gates are load-bearing; at the trained 3-pass point, Q2 experts
  are only +2.9% PPL vs IQ4, but off-schedule loops 2/4 are +6.4%/+7.6%. This is the
  cleanest local evidence that ternary experts + a trained loop can coexist without
  compounding at the trained schedule.
- **NInfer / `iamwavecut/ninfer-all`** `docs/looped-qwen.md`: independent FP64 reference
  for the Qwen3.8-27B loop; WikiText NLL and AIME tables; confirms the loop's math and
  shows the NLL can be slightly worse while pass@1 improves.
- **`ramachandrajoshi/LoopedPhai-A1-35B`** `docs/TRAINING.md`: the no-loop control is the
  decisive experiment; loss gains are not generation gains.

---

## 4. What the evidence actually supports

| # | claim | confidence | evidence |
|---|---|---|---|
| 1 | The adapter wiring is generic; the weights are base-specific | high | Phai warning; QFN/DeepSeek/27B each trained on their own base; public adapters do not claim cross-fine-tune transfer |
| 2 | Gains concentrate on hard, long-CoT coding/math and tight token budgets | high | LCB/AIME/HMMT tables; GPQA/MMLU weaker; token reductions 25–45% |
| 3 | PPL is neutral or worse; pass@1/token efficiency is the win | high | QFN overlay +12.5% WikiText NLL; Qwen3.8-27B FP64 reference 1.914→1.929 NLL at T=3; LCB +8–25 pp |
| 4 | Trained depth matters; off-schedule passes can collapse | high | Inkling forensics (6.53/10.33/9.91 PPL); Rectified/RLD overthinking papers; LoopCD's "halve the loops" |
| 5 | Keep the loop path high precision; ternary experts are compatible | medium-high | P0 arm E > D; every public adapter BF16/FP32; Bonsai +5.6 pp; Inkling Q2 +2.9% at trained depth |
| 6 | The ternary-body gain is smaller and task-dependent | medium | Bonsai Hard-18 +5.6; the same adapter on BF16 reports LCB +6.3 to +22.5 at different caps (tasks differ, not a controlled comparison); Bonsai AIME parity; NInfer NLL slightly worse |
| 7 | A matched no-loop control is mandatory | high | Phai: loss −15%, generation 0; `docs/TRAINING.md` |
| 8 | Router LoRA/conditioning matters for MoE | medium-high | LOOM per-loop routers; EAC/ProQuant router drift; every MoE adapter adds router LoRA |
| 9 | Training-free damping is a screen, not a substitute | medium | LFM3 +8.4 pp ARC-Easy but +0.7 HellaSwag; paper +1–2.6 pp on standard suites |
| 10 | Deployment needs runtime loop support or a baked/sidecar GGUF | high | Public adapters use vLLM/MLX/Strata/NInfer; Scion's ternary containers are not supported by those |

### The one-sentence version

**The public wave proves the wiring and the token-efficiency effect, not that a loop
adapter transfers to an arbitrary quantized fine-tune; for Scion the loop must be trained
on the Scion body, kept high precision, and judged on long-CoT capability against a
matched no-loop control.**

---

## 5. What this changes for Scion v3

### 5.1 Re-scope the hypothesis and the gate wording

The original mission: *does a shared looped core remain useful when its experts are
ternary, or does quantization error compound every time the core is applied?*

The evidence now says: **if the core itself is ternary, error compounds; if the core/loop
path is BF16 and only the experts are ternary, a trained loop can be useful.** P0 arm D
(ternary core) was worse than arm E (ternary outer, core BF16). Every public adapter is
BF16/FP32. The Bonsai and Inkling results show a BF16 loop on a 2-bit/ternary body is
viable at the trained depth, with a smaller and task-dependent gain.

Therefore:

- **Target architecture:** frozen ternary expert banks (PQ2_0 g128, as deployed) + BF16
  loop adapter/entry/mixer/LoRAs + BF16 attention/router/norms/state. The experts stay
  ternary; the loop path stays high precision.
- **V3-G3 wording:** from "ternary loop retains capability, beats ternary unlooped" to
  "BF16 loop adapter + ternary experts retains capability vs the same ternary body, and
  beats a matched no-loop adapter on the paired long-CoT set." This is a decision change;
  it needs a PLAN revision, not a silent edit.
- **Do not re-run P0.** P0 already answered the core-ternary question negatively. The new
  experiment is arm E + a trained loop, not arm D.

### 5.2 The experiment shape

| arm | body | adapter | passes | purpose |
|---|---|---|---|---|
| B0 | Scion-35B ternary | none | 1 | base control |
| B1 | Scion-35B ternary | flat adapter (matched params/data) | 1 | isolates ordinary fine-tuning |
| L2 | Scion-35B ternary | gated-workspace adapter | 2 | loop effect |
| L3 | Scion-35B ternary | same adapter | 3 | depth effect |
| L4 | Scion-35B ternary | same adapter | 4 | overthinking check |
| P1-control | Qwen3-1.7B | same recipe | 2/3 | recipe de-risk (optional, parallel) |

All arms use the same data and the same eval; the only difference is the loop/adapter.
The adapter is trained at T∈{2,3,4}, so L2/L3/L4 share weights. B1 is trained at T=1 with
the same parameter count and data. This is exactly the control the Phai card says is
missing.

### 5.3 Data and loss

- **Self-distillation from the frozen Scion body at T=1** is the safest teacher: it is
  the exact deployed distribution, no 70 GB BF16 teacher needed. The `Vnswz` 9B adapter
  used native self-distillation + context distillation + top-64 KL; the `LoopedPhai`
  recipe uses CE on verified traces + top-32 KL to T=1. Both are directly portable.
- **Verified reasoning/coding traces** from the existing Scion v2 corpus/rollouts
  (`scion/v2/rollouts`, `scion/v2/traces`, `scion/v2/corpus`) and the `AYOT` corpus
  mixing in `qwen35_moe_proxy.py`. Keep the hard-90/easy-30/coding frozen eval out of
  training.
- **Loss:** CE on the response at depth T∈{2,3,4}, deep supervision with quadratic pass
  weights, top-K KL to T=1, optional stop-token KL guard; router LoRA rank 16; coda
  LoRA on the first few coda layers. Start with the `LoopedPhai`/`loopedqwen` recipe, not
  a new invention.
- **RLVR later:** only if SFT shows a real loop-vs-flat gain. The QFN result suggests
  RLVR is what compresses thinking tokens and fixes the Direct-code regression; the
  Shallow Training paper says use shallow rollouts, not full-depth. This is a separate
  approval.

### 5.4 Evaluation must change

The current frozen P1 eval is not suitable for a loop:

- GSM8K/IFEval at 256 tokens are already truncated on the 1.7B base (96/100 and 36/40
  on 0.8B; 100/100 and 40/40 on 1.7B). The loop's main effect is fewer thinking tokens,
  which the cap hides.
- PPL is neutral/worse for looped models (QFN +12.5% NLL; the Qwen3.8-27B FP64
  reference rises 1.914→1.929 at T=3). A PPL gate would reject a model that is better on
  pass@1.
- The hard-90/subset30 are the right capability gates for the 35B, but they need a paired
  no-loop control and a token-budget report.

Proposed `p1-eval-v2` / `scion-loop-eval-v1`:

- **Retention (frozen, unchanged):** ARC-Easy, PIQA, HellaSwag, WinoGrande, mixed PPL,
  longctx repetition/needle. These catch regressions; they are not the loop gate.
- **Loop capability (new, paired):** a small hard set with generous caps, e.g. GSM8K-100
  at 4k, MATH-200 subset at 8k, HumanEval-164 at 4k, LCB-40 at 24k, AIME-30 at 24k,
  GPQA-50 at 24k. Report pass@1, mean completion tokens, cap hits, truncations, and the
  paired win/loss vs B0/B1.
- **Loop health:** per-pass top-k router agreement, hidden-state drift, iso-depth φ,
  T=1 bit-exact check, T=2/3/4 depth sweep.
- **Protocol:** freeze items/prompts/seeds/caps before scoring; new version + new
  baseline; no comparison to the 256-token numbers.

### 5.5 Router and MoE specifics

- Add **router LoRA** (rank 16) for p≥1 so later passes can select different experts;
  this is the LOOM "per-loop routers" fix in adapter form. Log top-k set agreement at
  every pass; a loop that routes identically every pass is adding FLOPs, not computation.
- Keep the router BF16; do not ternarize it. The Scion body already keeps routers F32.
- Expect the loop to change routing; a drop in agreement is not automatically bad (it can
  be the point), but collapse to a fixed set is.
- The hard-90 failure mode is long-horizon repetition at 5–10k tokens. The loop's token
  compression may reduce exposure; measure onset and coverage, not just accuracy.

### 5.6 Deployment options

| option | weight sharing | runtime change | file size | depth knob | verdict |
|---|---|---|---|---|---|
| Runtime loop in `scion-llama.cpp` (`qwen35moe`) | yes | C++ port (~hundreds of lines; Inkling loop + SV212/`QWEN_LOOP_NATIVE` are references) | base + adapter | yes | production target |
| Baked 2-pass GGUF (duplicate core layers, merge adapters) | no | none (standard `qwen35moe` graph) | +3.4–4.5 GB per extra pass for a 12–16-layer band | fixed at bake | fastest research path |
| Sidecar GGUF loop adapter (`--loop-sidecar`) | yes | runtime support (Prism PR #509 / `iamkrazee` fork is dense-only) | base + 45–300 MB | yes | best long-term, needs port |

The baked 2-pass GGUF is the recommended first end-to-end artifact: it avoids a C++
port, runs on the existing Scion fork, and gives a real capability number. If the signal
is positive, invest in the runtime loop for weight sharing and a depth knob.

**Caveat for the baked path:** a standard transformer block cannot represent the
zero-init learned gate `h + g*(G(h)-h)` without a runtime scalar; the training-free LFM3
trick bakes a fixed 0.5 damping into the post-norms. A trained per-pass adapter with a
fixed damping can be baked, but a learned gate needs either a runtime tensor or a
sidecar. Plan the export format before training.

### 5.7 FlashNext (later)

- The exact base has two public loop adapters (`alesha-pro`, `sliderforthewin`), 268 MB,
  core 16–31, T=2, 1,200 SFT + 200 RLVR. The QFN architecture is `qwen4_exp`; the Scion
  FlashNext is a ternary quant of the same base with a 51.2B PLE table and custom
  containers.
- The local `qwen4exp_proxy.py` (163 KB) already trains corrections on the frozen
  FlashNext ternary body with compact banks; the same loop wrapper could be added.
- Do not start here. The 176B is 57.6 GB, needs ≥64 GB host RAM, and the PLE/Q4X160 and
  custom ternary containers add risk. The 35B is the right scale for the first loop.

---

## 6. Feasibility on this machine

### 6.1 Assets (verified 2026-12-04)

| asset | path | note |
|---|---|---|
| Scion-35B-A3B body (release) | `$WORK/models-p310/scion-strata/Scion-35B-A3B-PQ2_0-corr.gguf` | 11.34 GB, PQ2_0 experts + Q8 rest + corrections |
| Scion-35B v2 bodies | `$WORK/scion/v2/{pilot,full,hotcold}/*.gguf` | 9.7–11.3 GB variants |
| Scion-FlashNext bodies | `$WORK/models-p310/flashnext/*.gguf` | 57.6/60.2 GB; also `scion-strata/Scion-FlashNext-...-Q2_0.gguf` 74.3 GB |
| Empero BF16 GGUF | `$WORK/models-p310/bf16/Qwen3.8-35B-A3B-Distill-BF16.gguf` | 69.4 GB; complete |
| Empero HF shards | `$WORK/models-p310/empero-prefix/empero-hf/` | **3 of 21 shards**, 11 GB; index present, most shards missing |
| Bonsai 2 27B ternary | `$WORK/models-p310/Bonsai2-27B-PQ2_0/` | 7.2 GB; useful for a ternary-loop control |
| LFM3 1.7B | `$WORK/models-p310/LFM3-1.7B/` | training-free loop reference |
| GPU | 2× RX 7900 XT 20 GB | spare = HIP 1; display = HIP 0 |
| RAM | 30 GB total, ~23 GB available | tight for 35B streaming; use CPU expert streaming carefully |
| Disk | 221 GB free on `$WORK` | enough for a 2-pass baked 35B (~14.7–15.9 GB) and adapters |

The full HF BF16 teacher is **not** local (only 3/21 shards). The complete BF16 GGUF is
local, but it is a GGUF, not the HF safetensors the QAD/correction pipeline expects. For
the loop adapter we do **not** need the BF16 teacher: self-distillation from the frozen
Scion body at T=1 is the teacher. That is the `Vnswz`/`LoopedPhai` recipe and it avoids a
70 GB download.

### 6.2 The local harness is already most of the way there

`$WORK/scion/moe/qwen35_moe_proxy.py` (94 KB) is a full PyTorch training harness for the
exact `qwen3_5_moe` architecture:

- `--bank-gguf` + `--compact-banks`: holds the frozen expert banks in their deployed
  2-bit form (PQ2_0/TQ1_0; bit-identical to the GGUF), decodes only the hit experts in
  the training forward. This is precisely what a Scion loop adapter needs.
- `--grad-checkpoint`, `--checkpoint-mode group`, `--expert-group-size`, `--chunked-ce`:
  the memory switches that let the 35B take 4k/8k windows and the 176B fit one H200.
- `--rank`, `--branch-target`, `--branch-quant`, `--freeze-router`: correction branch
  and router training.
- Teacher cache (`stage cache`), top-K KL, router metrics, export (`stage eval`, export
  path), `seed_banks_from_gguf.py` for verbatim deployed codes, `merge_adapter_into_body.py`
  for GGUF merging.
- `qwen4exp_proxy.py` (163 KB) is the FlashNext equivalent.

Missing pieces, in order of effort:

1. **Loop wrapper** (~300–600 lines): `WorkspaceEntry`, `CrossPassMixer`, per-pass LoRA,
   pass/remaining tables, looped forward over the core band, T=1 identity. The
   `LoopedPhai` `looped_qwen_moe/adapter/modules.py` (MIT) is a clean reference; the
   `loopedqwen` `looped_qwen38.py` is the dense reference.
2. **Full non-expert GGUF→HF loader** (~200–400 lines): the harness needs the attention,
   GDN, embeddings, norms, shared expert and LM head in PyTorch. `seed_banks_from_gguf.py`
   already reads expert banks/routers and F32 tensors; extend it to Q8_0/F16 tensors, or
   instantiate the HF model and fill all non-expert tensors from the GGUF. This avoids
   the 70 GB HF download and gives the exact deployed body. The partial 3-shard HF set is
   enough for prefix smoke tests but not a full 40-layer model.
3. **Export + runtime**: start with a baked 2-pass GGUF (duplicate the core band, merge
   per-pass adapters, update `num_hidden_layers`/`layer_types`), which needs GGUF surgery
   but no C++ change. Then port the runtime loop (`qwen35moe`) for weight sharing and a
   depth knob. The `Inkling` loop code (`scion-llama.cpp/src/models/inkling2-loop.cpp`)
   and the `SV212`/`CympUser` forks are the references.

### 6.3 Cost

- Adapter: 7–20 M params (26–80 MB), 400–1,000 steps, seq 2k–4k, frozen body.
- Local: one 20 GB card + CPU expert streaming; the Phai 16 GB dev mode is the proof it
  fits, but it is slow (tens of seconds/example). Expect days for a full run, not hours.
- Pod: one L40S 48 GB or A100 80 GB; `LoopedPhai` trained 401 steps on one 16 GB GPU in
  11 h with CPU streaming; an L40S all-GPU run is a few hours. At ~$1–2/h, a $10–40 run.
  The current budget is $9.50; a pod needs a written proposal and explicit approval.
- A baked 2-pass GGUF is ~14.7 GB (12-layer band) or ~15.9 GB (16-layer band); disk is
  fine.

---

## 7. Recommended path (for approval)

**Superseded 2026-12-04 — the adopted QFN-first ladder is in `PLAN.md` §4–§7. The 35B
stages below are historical.**

**Stage 0 — now (docs only).** This memo; update `STATUS.md`/`LOG.md`/`DECISIONS.md`;
decide the next step. No training, no download, no GPU.

**Stage 1 — inference-only screen (local, no training).** Build a 2-pass baked GGUF of
Scion-35B-A3B with the core band duplicated once and a fixed 0.5 damping (LFM3 style).
The base file is unchanged; the baked file is a separate 52/56-layer artifact. Verify the
copied tensors are byte-identical to the base and the damping is exactly 0.5, then compare
base vs 2-pass on a small paired set (30 hard items + the frozen MC/PPL retention subset).
This is **not** a T=1 identity test (the baked file always runs both copies); the T=1
identity test belongs to the trained adapter in Stage 2. This answers "does the body
tolerate a second pass at all?" with no training risk. Pass: no consistent regression and
any positive paired signal; fail: clear degradation. Cost: 1–2 days, no download.

**Stage 2 — train a gated-workspace adapter on the Scion ternary body (after approval).**
Use the `qwen35_moe_proxy.py` compact-bank path + the `LoopedPhai` adapter math. Core band
16–27 (12 layers) first, then 12–27 (16 layers) as an ablation. T∈{2,3,4}; 400–1,000
steps; self-distilled native traces + verified reasoning/coding; top-K KL to T=1; router
LoRA; deep supervision. Controls B0/B1/L2/L3/L4. Gate: L2 or L3 beats B1 on the paired
long-CoT set with a bootstrap CI above 0, and does not regress hard-90/subset30 beyond
noise. If local is too slow, a single-L40S pod proposal (cost, stop rules) comes first.

**Stage 3 — only if Stage 2 is positive.** Runtime loop port + full hard-90/subset30;
then QAD/ternary interaction at the new depth; then FlashNext. P1 1.7B can run in parallel
as a cheaper recipe/eval de-risk, but it is dense and does not answer the MoE/router
question; the 35B is the decisive experiment.

**Do not** start with a public adapter zero-shot on Scion. It is base-specific, trained
on a different quantization, and the Phai evidence says it can hurt. A zero-shot test is
only worth doing after a runtime port exists, as a free reference, not as the plan.

**Do not** start with FlashNext. It is 5× the size, has a custom PLE table and container,
and the 35B is the right scale for the first loop.

---

## 8. Decisions needed

**Resolved 2026-12-04:** QFN-first (`PLAN.md`); the 35B-stage options below are
historical.

1. **First experiment:** Scion-35B Stage 1 (most relevant, inference-only), P1 1.7B
   adapter (cheapest, dense recipe de-risk), or both in parallel?
2. **Eval v2:** approve a new long-CoT paired set + token accounting + no-loop control,
   with the frozen retention set unchanged. This creates a new eval version and baseline.
3. **Pod:** if local Stage 2 is too slow, approve a single-L40S proposal (cost/stop
   rules) or stay local-only.
4. **Hypothesis re-scope:** approve the PLAN §4/V3-G3 wording change from "ternary loop"
   to "BF16 loop adapter + ternary experts" at the next plan revision.
5. **Deployment:** baked 2-pass GGUF for the first artifact vs runtime loop port first.
   Recommendation: baked first, runtime if the signal is positive.
6. **35B gate exception:** PLAN §8 currently says "35B work ... not before V3-G5 + written
   proposal." Stage 1 is a 35B **inference-only** screen on the existing local 11.3 GB
   body (no training, no download, no pod). Approve an explicit exception/amendment, or
   defer Stage 1 until V3-G5. This is a plan-gate decision, not a technical one.

---

## 9. References

**HF models / cards**

- <https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B> — 62.85 M, L24–39, T=2–4, ternary Bonsai results.
- <https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash> — 35.4 M, L24–35, T=2, 1.75-bit rescue.
- <https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next> — 70.2 M, L16–31, T=2, 1,200 SFT + 200 RLVR.
- <https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next> — merged QFN adapter, Direct tune.
- <https://huggingface.co/SV212/Qwen3.6-35B-A3B-Looped> — 757 MB, L12–27 ×3, exact Scion-35B architecture family.
- <https://huggingface.co/UnfitRuler/Looped-Qwen3.6-35B-A3B-MLX> — 68 MB, L12–27, T=2/3, 4-bit MLX.
- <https://huggingface.co/ramachandrajoshi/LoopedPhai-A1-35B> — 6.5 M, L16–27, no-generation-gain caution.
- <https://huggingface.co/junafinity/Ternary-Bonsai-2.5-27B-Uncensored-Looped-vllm> — ternary body + v3.1 adapter.
- <https://huggingface.co/Vnswz/Qwen3.8-9B-Loop6-Adapter> — direct-from-GGUF, K=1–6, 8 GB trainer.
- <https://huggingface.co/vaultpls/LFM3-1.7B-Looped> — training-free damped loop.
- <https://huggingface.co/iamkrazee/Looped-Bonsai2.5-27b-sidecar> — GGUF loop sidecar, llama.cpp.
- <https://huggingface.co/WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3> — NInfer overlay + measurements.
- <https://huggingface.co/SkyIsNotGreen/Scion-35B-A3B> — our base body.
- <https://huggingface.co/SkyIsNotGreen/Scion-FlashNext-176B-A6B> — our 176B body.

**Code**

- <https://github.com/jasontitus/loopedqwen> — gated-workspace reference (MIT).
- <https://github.com/jasontitus/loopedqwen-next> — QFN plugin/merge.
- <https://github.com/jasontitus/mlx-stq-trainer> — DeepSeek STQ trainer + vLLM loop plugin.
- <https://github.com/saatvik-viniak/qwen36-loop-v3> — 35B-A3B layer-loop LoRA recipe.
- <https://github.com/CympUser/llama.cpp-qwen-loop> — qwen35 dense loop, per-loop LoRA/Bridge, direct-GGUF trainer.
- <https://github.com/iamwavecut/ninfer-all> — loop adapter runtime, FP64 reference, Qwen3.8 loop docs.
- <https://github.com/alesha-pro/Strata> — QFN loop engine (branch `feat/looped-qwen4exp`).
- <https://github.com/PrismML-Eng/llama.cpp/pull/509> — `--loop-sidecar` upstream PR (dense qwen35).
- <https://github.com/iamkrazee/llama.cpp/tree/feat/looped-qwen35> — loop sidecar fork.
- <https://github.com/sky-is-green/scion> — our build scripts / training harness.
- `$WORK/scion/moe/qwen35_moe_proxy.py` — our 35B ternary correction harness (compact banks, bank-GGUF, KD).
- `$WORK/scion-llama.cpp/src/models/inkling2-loop.cpp` — our existing loop implementation (Inkling).
- `$WORK/inkling2-loop-forensics/docs/LOOP-STUDY.md` — local trained-depth/quantization evidence.

**Papers** (arXiv IDs; see §3 for one-liners)

- 2511.07384 retrofitted recurrence · 2605.23872 training-free looped transformers ·
  2611.38273 weight-rewriting / Altum · 2611.31513 fixed-point training ·
  2611.37814 rectifying latent dynamics · 2611.16265 rectified looped transformer ·
  2611.31481 SwiftLoop · 2611.24576 late entry · 2611.13378 looped CED / KV ·
  2611.19446 KV replay · 2604.21106 iso-depth φ · 2609.40316 looped-MoE scaling ·
  2612.03067 shallow reward fine-tuning · 2611.33468 learning from recurrence ·
  2610.02185 LoopCD · 2612.03418 LoopD · 2611.40037 foresight drafting ·
  2611.34492 FlyingStart · 2611.25369 Fold the Loop · 2611.06206 Loop Before You Leap ·
  2508.01625 EAC-MoE · 2610.30779 ProQuant · 2506.14435 MoTE · 2601.13563 ButterflyMoE ·
  2310.16795 QMoE · 2510.25741 Ouro · 2507.10524 MoR · 2610.01153 LOOM ·
  2610.19975 LatentLoop · 2610.37903 Metis-1.6.

---

*Prepared 2026-12-04. This memo is not a plan; `PLAN.md` wins on anything about our own
work. The only proposed plan changes are in §5.1 and §7 and require explicit approval.*
