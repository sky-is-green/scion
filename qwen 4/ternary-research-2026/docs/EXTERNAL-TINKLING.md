# External reference: T-Inkling-2-Mini-Prime (km6slf)

**Date noted:** 2026-12-18 (during pause). Repo: github.com/km6slf/T-Inkling-2-Mini-Prime (Apache-2.0).
Ternary build of Inkling 2 Mini Prime: 8.0 GB GGUF, ~89 tok/s on RTX 5060 Ti,
matches Prime (Q4_K_M, 17.8 GB) within noise on 4/5 benchmarks (AIME 83.3 vs 86.7).

## Their recipe (docs/HOW-IT-WAS-BUILT.md, BENCHMARKS.md)

Base: TernaryNet's T-Inkling2-Mini — experts in a **rotated basis**, gate/up
T3_1 (ternary, 128-blocks, fp16 scale), down P5_1 (5 levels), attention Q5_0.
Then:

1. **Merge Prime's attention LoRA** (rank 32) into attention weights, store
   Q8_0 (so the small delta isn't rounded away). Expert LoRA **left out**:
   re-rounding merged experts to ternary kept only ~1% of the change;
   runtime expert LoRA gave +1–2 pts (noise) at 40% speed cost.
2. **LoopCD on** (logits mode, weight 0.3): biggest single gain
   (+5 GPQA, +5.3 MMLU-Pro, −15% decode speed). Inkling-specific (loop layers).
3. **Failed:** RTN re-quantization of Prime full weights (GPQA 61);
   **layer-wise QAT of experts against Prime (GPQA 58, MMLU-Pro 67.6)**.
4. **v1.1 distillation:** teacher = Prime Q4_K_M; ~1,870 prompts
   (UltraChat/GSM8K/MATH/Magicoder/Glaive), 2.2M generated tokens with
   **top-64 logprobs per token**. Trainable: expert block fp16 scales,
   per-row scales, RMSNorm gains, rank-16 attention LoRA. **Ternary codes
   frozen.** Loss = KL to teacher top-64. 1 epoch ≈ 6 h on 5060 Ti;
   held-out KL 0.088 → 0.068.
5. **WiSE blend:** full distillation shortened answers 22–52% and GPQA fell
   to 75 (but AIME rose to 93.3); **60% blend toward v1.0 scored best**
   (average 84.0). 30% blend worse; curve non-smooth at these sample sizes.
6. Ternary model reasons ~1.17× longer than teacher → 64K cap helped GPQA.

## Lessons for Scion/Qwen4

1. **Layerwise MSE/QAT underperforms end-to-end distillation** (their
   layerwise QAT: GPQA 58 vs 80+; our layerwise adapters: held-out MSE halved
   but generative regressions). Pivot quality work to **end-to-end KL/CE
   distillation with codes frozen**, training:
   - expert row/col scales (all layers, both projections),
   - RMSNorm gains (body norms),
   - rank-16 LoRA on attention (merged at export, Q8_0/F16-safe),
   - (our existing layer-39 EOS adapters stay as packed epilogue).
   Fold vectors frozen initially (recompute only if scales move far).
2. **Teacher targets:** BF16 Qwen4 is the honest teacher (Facet is a
   quantized placeholder). Compute top-64 logits layer-by-layer over a
   fixed corpus (streaming safetensors, like the cache scripts):
   corpus ≈ existing reasoning traces (310 seqs) + wikitext windows
   ≈ 100k tokens for the pilot; scale to ~1–2M tokens only if pilot works.
   Loss: KL(top-64) + CE(teacher tokens). Student forward = packed fold
   experts with trainable scales; gradient checkpointing per layer.
3. **WiSE blend sweep** after training (our α-scaling already does this for
   adapters; apply the same to scales/norms delta: `1.0 / 0.6 / 0.3`).
   Watch answer-length shortening (their full-distill failure mode) —
   gate on held-out stop + length stats, not KL alone.
4. **LoopCD is not transferable** (Qwen4 has no loop layers). Speculative
   analogs (early-exit contrastive decoding) are research-grade; skip for now.
5. **Do not merge LoRA/adapters into ternary experts and re-round**
   (~1% survived for them; our S1-045 sim agrees). Keep epilogues separate
   (our native format already does).
6. **Generation length:** ternary reasons longer; panel cap 16k may truncate
   valid chains — but our failures are loops, not slow convergence, so cap
   is not the lever until termination improves.

## Pilot spec (run on resume)

- Corpus: `reasoning-cache-seqs.json` (310 seqs) + 16 wikitext windows
  (97.5k tokens total, same as mixed cache) — reuse ids.
- Teacher pass: BF16 layer-streamed forward storing top-64 (id, logprob)
  per token (~100 MB). Est. 20–40 min on spare card.
- Student train: 1 epoch, packed 1024-token windows, grad checkpointing,
  AdamW (scales lr 3e-4, norms/LoRA lr 1e-4), codes+fold frozen.
  Memory check first on 4 sequences (model 12.6 GB bf16 + checkpointed
  activations + small optimizer ≈ fits 20 GB).
- Eval: PyTorch gen screens (smoke prompts, heldout-24 subset, MATH500 6,
  hard 4 @4096) vs r1a05-mixed baseline; then export (scales into block `d`
  / side tensors, norms+merged attn LoRA into body tensors) and Loom gate.
- Success criterion to proceed to panel/pod discussion: hard-screen stops
  ≥2/4 at 8192 or MATH500 correct ≥3/6, without smoke/heldout regression.
