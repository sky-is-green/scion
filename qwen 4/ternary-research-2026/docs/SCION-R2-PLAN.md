# Scion R2 — trit-unfreezing recovery plan (option B)

**Status:** scoped 2026-12-19; paused — pod-scale work is not currently
sustainable for me, and the local pilot has not been started.
**Parent:** `SCION-TRAINING-PLAN.md` (R2 stage), `TERNARY-GSQ-DESIGN.md`,
`EXTERNAL-TINKLING.md`. Evidence base: `LOG.md` S1-038…061.

## 1. Why R2 (evidence summary)

- Ternary conversion is sound: 32k centered PPL 4.989, arithmetic 19/20.
- Everything downstream of the experts is exact (BF16 body/PLE/head in
  PyTorch; native Loom runtime verified bit-parity). The failure is
  inside expert computation on hard reasoning.
- Loop cause (S1-059): early/mid-layer ternary error, amplified by the
  fold approximation; restoring single early layers to BF16 breaks loops
  in PyTorch. Scales/adapters/distillation around frozen trits plateau
  (chat perfect, MATH500 ≤2/6, AIME/HMMT 0/3 @8192 across all variants).
- Merged re-quantization at any level (q9/INT4/INT8/tern2d) is worse than
  exact separate fold — the fold must stay separate (native format does).
- External evidence (T-Inkling v1.1): layerwise QAT failed (GPQA 58);
  what worked was a *trained* ternary base + end-to-end distillation
  (codes frozen only in the distillation stage, scales/norms/LoRA trained,
  WiSE blend). Their base ternary was trained/distilled into the codes —
  mine was post-hoc GPTQ. R2 closes exactly that gap.
- Pod is a compute accelerator, not a memory requirement
  (`SCION-TRAINING-PLAN.md` §1). Layer-major training fits the spare
  20 GB card; the pod buys throughput for the 10–30M-token scale.

## 2. Method: layer-major STE (R2a) + end-to-end distill (R2b)

### R2a — unfreeze trits, layer-major (the R2 core)

Per layer, sequentially, one layer resident at a time:

- **Latent weights:** fp32 (local pilot) / bf16+fp32-master (pod) copies
  initialized from the **BF16 originals** (not from ternary codes).
- **Forward:** ternarize(latent) per step with trainable row/col scales
  (ALS init from the existing 32k pack), centered representation
  (`(x−μ)`, per-expert biases `μWᵀ` recomputed from latent at export;
  native runtime keeps fold separate and exact, so centered training
  maps 1:1 to deployment — no fold approximation loss).
- **STE:** straight-through gradients to latent weights; trits are
  `round(clamp(W/(row·col)))`-style ternary with learned scales
  (binary/ternary STE as in the trainer patterns used here).
- **Loss:** routed-expert output MSE vs BF16 teacher `y` on cached/
  streamed activations (teacher router choices, top-8 = deployment).
  Relative MSE per chunk, clip grads, AdamW.
- **Teacher activations:** streamed layer-by-layer from the 106 GB
  safetensors (existing `cache_teacher_layers.py` pattern): for each
  layer, run teacher over the corpus in 8192-token windows, train the
  student layer on the fly/chunk-wise, discard. Full corpus reads the
  teacher weights **once** (~106 GB read total, not per layer pass).
- **Early-layer weighting (from S1-059):** layers 0–5 and 12–15 get
  2 passes / higher LR — loop-causal layers first.
- **Router/body/PLE frozen** (BF16 exact in both teacher and student).
- **Checkpoint per layer:** latent bf16 safetensors + scales + μ/biases,
  resume-safe; repack to the standard pack format after each layer.

### R2b — end-to-end distillation (after R2a, codes frozen again)

Exactly the S1-057 pilot, scaled: train scales + RMSNorm gains +
attention LoRA (+ optionally the existing adapters) with CE + KL(top-64)
against BF16 teacher logits over the same corpus (topk cached during the
R2a streaming pass at marginal extra cost — one lm_head pass per layer
stream). WiSE blend sweep {1.0, 0.6} at export. This stage is proven
locally (KL 2.07→0.27, chat/arith perfect); its job post-R2a is polish
and termination calibration, not capability creation.

### Explicitly not doing

- Untrained inference-time layer looping (distribution shift; untested
  and prior-negative). Trained looping is a separate research variant,
  only if R2 fails.
- Merged-weight re-quantization at any precision (S1-045…061).
- Panel-protocol changes (sampling/top-k frozen for comparability).

## 3. Data (no eval contamination)

Eval sets (never trained on): AIME 2025/2026, HMMT Feb 2024/2025,
MATH500 (subset of MATH *test*), plus my held-out screens.

| slice | source | tokens (20M run) | notes |
|---|---|---:|---|
| reasoning traces | GSM8K train (7.5k, gold solutions reformatted w/ teacher traces), MATH **train** (7.5k, disjoint from MATH500 test), synthetic programmatic (my generators, scaled ×20 params ≈ 4k problems) | ~8M | teacher traces filtered correct; local + pod generation |
| general chat/instruct | UltraChat-200k sample, existing Facet traces (310 seqs) | ~5M | anchor, prevents factual drift (S1-051 lesson) |
| code | Magicoder-OSS-Instruct-75k sample, local `code-eval.txt` | ~3M | T-Inkling used Magicoder too |
| raw text | wikitext2-train, mixed-wikitext-code (local) | ~4M | LM anchor |

Pilot (local, R2a gate): existing mixed cache (97.5k tokens: reasoning
310 seqs + 16 wiki windows) — zero new data prep.

## 4. Local pilot (do this first, ~half a day)

1. Extend `train_layerwise_packed.py` → `train_r2a_ste.py` (latent +
   STE ternarize forward, centered mode, per-layer loop over existing
   mixed cache). Smoke: 1 layer, 24 seqs, verify loss ↓ and memory.
2. Full pilot: layers 0–39, 2 epochs over mixed cache (early/mid ×2
   passes), lr 1e-4 latent ( AdamW), scales lr 3e-4.
3. **Gate (all must hold vs mixed-a05/distill baselines):**
   - MATH500 screen ≥3/6 correct (any variant so far: ≤2/6)
   - hard screen: ≥1/3 stops with an answer @8192 greedy, rep8 < 0.2
   - no chat regression: smoke 6/6 stop, heldout arith ≥10/12
   - wikitext PPL (1024) ≤ 5.1
   Pilot pass → book pod. Pilot fail → iterate locally (lr/epochs/data)
   once; second fail → stop and reassess (pod unlikely to rescue a
   method that fails at pilot scale).

## 5. Pod run (only if pilot passes)

- **Instance:** 48 GB spot (L40S/A6000 class, ~$0.8–1.1/h) preferred;
  24 GB spot (~$0.3–0.5/h) acceptable (layer-major fits either).
  Budget cap $60 on top of $36.82 balance → small top-up likely needed.
- **Throughput estimate:** local layerwise ≈ 1.6k token-layer-passes/s
  (ROCm 7900XT); pod CUDA ≈ 3–5k. 20M tokens × 40 layers = 800M
  token-layers ≈ 45–75 h on 48 GB spot (checkpoint-resume safe).
  10M-token first pod stage ≈ 20–35 h, gate, then extend.
- **Data prep on pod:** download datasets (internet available on pods),
  generate teacher traces with Facet-quality GGUF via llama.cpp CUDA
  (~100 tok/s) or reuse local traces; BF16 teacher streaming from the
  uploaded 106 GB checkpoint (upload once, ~1–2 h) OR Facet-quality as
  activation teacher (weaker; BF16 preferred for R2a targets).
- **Checkpoints:** per layer safetensors + manifest uploaded/downloaded
  stage-wise; repack + screen after layers 0–9, 0–19, full (early
  signal, early stop).
- **R2b on pod or locally** after R2a (topk cache streamed during R2a).

## 6. Risks & mitigations

| risk | mitigation |
|---|---|
| Layerwise STE repeats T-Inkling layerwise-QAT failure | pilot gate before pod; R2b end-to-end stage; early-layer weighting |
| STE instability / latent drift | clamp latent, low lr (1e-4), grad clip, per-layer held-out MSE gate (abort layer if worse than base) |
| Pod cost overruns | hard budget cap, checkpoint-resume, 10M-token first stage with go/no-go |
| Contamination | train splits only (GSM8K/MATH train), synthetic generators, hash manifests |
| Format drift | repack into existing pack format each stage; native exporter unchanged |

## 7. Success criteria

- Pilot: §4 gates.
- Pod stage 1: screens improve monotonically vs pilot at equal tokens.
- Ship gate (unchanged): Loom native export passes smoke/heldout/MATH500
  screens, then frozen S0 panel ≥50/100 (2-bit bar) at ≤12.85 GB
  equivalent — noting current file is 12.95–14.75 GB; body Q6_K variant
  (−~2 GB) if size binds. 300-item confirm for release claims.
