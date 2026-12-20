# Post-hoc ternarization of Qwen4-35B-A3B: what works, what doesn't, and what's next

> **You are here:** https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026
> Artifacts: [HF model repo](https://huggingface.co/SkyIsNotGreen/scion-qwen4-ternary-native) ·
> [HF dataset + checkpoints](https://huggingface.co/datasets/SkyIsNotGreen/scion-qwen4-ternary-data) ·
> [Loom runtime branch](https://github.com/sky-is-green/loom-llama.cpp/tree/scion-native-ternary)

**Single-author Scion research, done on a homelab (two RX 7900 XT cards,
one spare). Condensed public summary.**
Full logs: `docs/LOG.md` (S1-001…083). Companion docs in `docs/`.
Data: https://huggingface.co/datasets/SkyIsNotGreen/scion-qwen4-ternary-data
Model artifacts: https://huggingface.co/SkyIsNotGreen/scion-qwen4-ternary-native

## TL;DR

I ternarized Qwen4-35B-A3B (35B MoE, 3B active) post-hoc: centered
GPTQ ternary experts with real-activation calibration, rank-1 fold for
export, base-3 packing (1.585 bpw payload), and a native Loom runtime
that executes the exact ternary+fold semantics. The result is coherent,
fast (GPU kernels, 21 tok/s decode measured), and **perfect on chat
termination and arithmetic after EOS distillation** — but it does not
converge on hard reasoning (AIME/HMMT/MATH500 ≈ 0–2/100 panel-style).
Every post-hoc remedy I tried plateaus at the same ceiling. The
evidence points to one conclusion: **an MoE that was not trained
ternary cannot be made reasoning-capable by post-hoc ternarization plus
calibration-scale recovery.** The credible paths are (a) trit-unfreezing
STE recovery at 10–30M-token scale, or (b) ternary training from the
beginning. This repo contains the full evidence trail, the runtime, and
the scoped plan for both. Pod-scale work is paused (lab-level budgets,
out of reach on this homelab; see `docs/LAB-OUTREACH.md`). A final local
test ported the residual-stream correction recipe that worked on the
Qwen3.8/FlashNext releases (S1-075…082): it halved held-out KL on hard2
but left MATH500 at 1/6 correct and hard items at 0/3 — the post-hoc
recovery line is closed.

## Headline numbers

| artifact | wikitext PPL | arith (20) | chat stop | MATH500 screen | hard @8192 |
|---|---:|---:|---:|---:|---:|
| BF16 teacher (reference) | ~4.6* | — | 16/16 (Facet proxy) | — | stops, 6–16k tok |
| Ternary base 32k (centered) | 4.989 | 19/20 | 0/8 free-run | — | loops |
| + EOS recovery (fold, ternarized) | 5.008 | 11/20 raw | 8/8 free-run | 1/6 correct | 0/3 |
| + reasoning adapters α0.5 | ~5.3 | 10/12 | 24/24 | 2/6 correct | 0/3 |
| + end-to-end distill (b1.0) | (Loom 7.99†) | 12/12 | 24/24 | 0/6 correct | 0/3 |
| + residual-stream corrections + router deltas (r64, g3432) | — | — | 24/24 | 1/6 correct | 0/3 |

\* BF16 on the 200×512 harness; † Loom fixed-slice harness (Facet small
5.37, PTQ1_0 exports 9.4–9.6 on the same harness). Panel bars: Facet
small 50/100, Facet quality 55/100 (frozen 100-item reasoning panel).
My partial panel runs (0/56 on an older model) are not completed to
100: the screens above already establish the ceiling, and finishing
the panel on these artifacts would not change any decision.

## Negative results (all measured)

1. **EOS failure is a ~2-logit decision flip, not a chasm.** Teacher-forced
   diagnostics (S1-035…037): BF16 teacher EOS rank-1 16/16 on Facet endings;
   ternary student median gap 1.88 logits (fold 3.06). The widely-quoted
   11–20 logit gap was measured mid-prose, not at answer ends.
2. **PTQ1_0 GGUF export destroys the model** (Loom PPL 9.4 vs PyTorch 5.0;
   PTQ simulation in exact PyTorch flips FINAL 0/4). Merged-weight
   re-quantization at *any* precision (ternary2d, INT4, INT8, 9-level)
   is worse than exact separate fold — fold rank-1 outliers poison
   group scales. **Native runtime with separate fold epilogue required.**
3. **Layerwise adapter training** halves held-out expert MSE but regresses
   generative facts at full strength (3³→9). Independent corroboration:
   T-Inkling's layerwise QAT scored GPQA 58 vs 80+ for their base.
4. **End-to-end distillation** (scales+norms+attention-LoRA, codes frozen,
   KL to BF16 top-64) fixes chat/arithmetic completely (KL 2.07→0.27) and
   still cannot make hard items converge.
5. **Error-energy allocation (ISTA-RCO style) does not predict where bits
   help** (equal-byte: ranked ≈ random). **Decision-gradient ranking does**
   (24/24 paired wins out-of-sample, S1-047) — but the gains are
   quality-per-byte, not capability.
6. **Loop cause localized:** verbatim repetition loops start at 1–5% of the
   trace (setup restatement copied). Restoring single early layers
   (0,2,3,4,5) to BF16 breaks loops in PyTorch; fold amplifies them
   (rep8 0.57–0.73 vs centered 0.05–0.21). Damage is early/mid-concentrated
   but diffuse — no single-layer fix deploys within size.
7. **Routing:** top-8 (training config) ≫ top-12 ≫ top-16 in Loom
   (24/24 vs 20/24 vs 16/24 held-out stops). More experts ≠ averaging-out
   beyond the trained width.
8. **Decoding penalties** break verbatim loops but produce wandering, not
   answers. Sampling doesn't rescue termination either.
9. **Residual-stream corrections + router deltas — the recipe that worked
   on the earlier releases — also plateau on Qwen4.** Ported faithfully
   (rank-64 zero-init branches on attention out_proj and MoE block output,
   fp32 router deltas, output-KD on mixed + hard2) and trained to global
   step 3,432 (v1 plateau window): held-out hard2 KL 0.525→0.262 best /
   0.272 final, mixed KL 0.272→0.155; but MATH500 screen stayed at 1/6
   correct (2/6 stops) and AIME/HMMT at 0/3 @8192 (all capped). The
   corrections repaired calibration/routing, not the lost computation;
   recovering hard reasoning requires changing the expert weights (STE
   trit-unfreezing or ternary training from the beginning).

## What works (keep)

- Centered GPTQ ternary conversion + 32k real-activation calibration
  (PPL 4.989 vs 6.041 @8k; 64k worse — 32k is the sweet spot).
- Base-3 packing (5 trits/byte), exact round-trip; native container with
  row-scale-in-block + column pre-scale + fold epilogue (bit-parity with
  PyTorch verified; logprobs match to ~0.01–0.1).
- EOS recovery via last-layer adapters trained on true endings with
  intermediate-sentence negatives (free-run 8/8 stop after ternarization).
- End-to-end distillation for chat/termination quality.
- GPU kernels for the native types (decode 20.9 vs 5.7 tok/s CPU).

## Artifacts

- GGUFs (distill-b10, mixed-a05, residual-r64-g3432): HF model repo
  `SkyIsNotGreen/scion-qwen4-ternary-native` (with `SHA256SUMS.txt`). Run with the Loom
  `scion-native-ternary` branch, expert_used_count default (8) from file
  metadata. `scion-native-40l-resid-r64-g3432.gguf` is the residual-correction
  experiment model behind negative #9.
- Checkpoints (distill checkpoint, decision-score tensors):
  dataset repo `checkpoints/`.
- Residual-correction artifacts (screens e0/g3432, histories, checkpoints
  `ckpt-e0-g572.pt` / `ckpt-best-g2288.pt` / `ckpt-g3432.pt` /
  `legacy-ckpt-g3432.pt`, training logs, manifest): dataset repo
  `resid-corr/`.
- Runtime patch: `code/loom-patch/scion-native.patch`, also committed on
  `sky-is-green/loom-llama.cpp` branch `scion-native-ternary`.

## What I would run next, if funded (see `docs/SCION-R2-PLAN.md`)

- **R2a:** layer-major STE trit-unfreezing from BF16 latents over
  10–30M tokens (GSM8K/MATH-train/synthetic/wikitext/code; eval sets
  excluded), early/mid layers weighted. Local pilot (~100k tokens) first,
  gated on screen improvements; pod stage 10M tokens ≈ $40–60 cap.
- **R2b:** scaled distillation polish (the proven S1-057 recipe).
- **Or ground-up:** ternary-native student (3–8B) distilled from the BF16
  teacher — co-designed router/scales/activations; the TernaryNet
  evidence (8 GB ternary matching 17.8 GB Q4_K_M) shows trained-ternary
  works. Full 35B from scratch is lab-scale ($0.5–2M compute).

## Training a 35B MoE on one 20 GB card

The local residual-correction pilot (S1-075…080) trains Qwen4-35B-A3B on a
single 20 GB RX 7900 XT: the display card is untouched. It fits because the
base model is frozen and compressed, and only a thin set of corrections is
trained — not by fine-tuning 35B parameters.

| on the card | size |
|---|---:|
| Expert banks, base-3 packed ternary (32.2B params, ~1.7 bits/weight incl. scales/fold) | ~6.8 GB |
| Non-expert body (GDN + sparse attention, shared experts, routers, norms, embed/head), BF16 | ~5.6 GB |
| **Model as built** (measured: `built packed … peak 12.64 GB`) | **12.6 GB** |
| Trainable: rank-64 residual-stream branches (26.2M) + router deltas (21.0M), fp32 weights + grads + AdamW moments | ~0.8 GB |
| Activations (gradient-checkpointed, window 512) + transient unpack buffers | ~3.0 GB |
| **Peak measured** (fast path, `--fast`, S1-080) | **~16.4 GB** |

- **Experts stay packed.** They live in VRAM as uint8 base-3 codes + fp16
  scales; a dequantized BF16 copy would be ~64 GB, so it is never
  materialised as a whole. Only a 32-expert chunk is unpacked to bf16 per
  layer and freed immediately.
- **Only corrections get gradients.** Experts, attention, base routers,
  norms, embeddings and the head are `requires_grad=False`; the 47.2M
  branch/router parameters are the only ones with gradients and AdamW state.
  Backward still runs through the whole network to get gradients w.r.t. the
  residual stream, but no weight gradients or optimizer state exist for the
  frozen 35B base.
- **Gradient checkpointing trades compute for memory.** Only layer-boundary
  activations are kept; each layer's forward is recomputed during backward.
  (Dropping checkpointing OOMed at 19.3 GB, S1-078.)
- **The PLE n-gram table is not resident.** Rows are gathered from SSD on
  demand, so the multi-GB table never goes on the card.
- **Compute is 3B-active anyway.** Per token only 8 of 256 experts per layer
  run. The original bottleneck was the Python per-expert trit-unpack loop
  (GPU util 33%, ~15 tok/s); replacing it with batched LUT unpack + padded
  bf16 `torch.bmm` chunks gave 7.4× on the expert layer and 2.1× end-to-end
  (S1-078, S1-079).
- **The 106 GB BF16 source is read layer-by-layer at build time** and is
  never needed resident in VRAM.

The same trade explains the tight margins: the 12.6 GB base dominates, so
every extra stash on the card (for example holding all 256 unpacked experts
for backward, 1.6 GB) pushes it near OOM.

## Reproduce (essentials)

Hardware used: 2× RX 7900 XT 20 GB (one card only), 30 GB RAM.

> Scripts expect a `work/` tree rooted at `$SCION_WORK`
> (default: relative `work/`).

See `docs/SCION-TRAINING-PLAN.md` for the full pipeline and `code/` for
scripts. Key entry points:

- Calibration/conversion: `code/scion-train/s1_full.py`, `pack_scion.py`
- Full-body eval: `code/scion-train/build_full_ternary.py`, `diag_freerun.py`
- EOS diagnostic: `code/scion-train/diag_eos.py`, `diag_eos_facet.py`
- Recovery training: `code/scion-train/train_layerwise_packed.py`, `train_distill_e2e.py`
- Export: `qwen 3.8/moe/qwen4exp_export.py --scion-native [--fp16-layers …]` (in this repo)
- Runtime: `code/loom-patch/` (apply to the Loom fork, build HIP/CUDA), or
  the `scion-native-ternary` branch of `sky-is-green/loom-llama.cpp`

Data: https://huggingface.co/datasets/SkyIsNotGreen/scion-qwen4-ternary-data
(panel/screen JSONLs, allocation picks, synthetic corpora, checkpoints).
Eval sets themselves are not redistributed (AIME/HMMT/MATH500) — only
model outputs on them, with prompt fields stripped.

## Prior art this builds on

T-Inkling-2-Mini-Prime (TernaryNet base + distillation + LoopCD);
GSQ-RCO (IST-DASLab sparse-bit allocation); Qwen4-35B-A3B (Alibaba);
BitNet b1.58 ternary training; Facet IQ2/IQ3 (my released baselines).
