# Scion Qwen4 full-training plan — draft

**Status:** draft for approval, 2026-12-13.
**Parent plan:** [`SCION-PLAN.md`](SCION-PLAN.md). This is the training appendix,
not a second program plan.
**Goal:** one correct ternary Qwen4-35B-A4B training run that avoids the first
35B Scion mistakes: scalar `Q2_0`, FP8-source compounding, post-hoc adapters,
tiny recovery budgets, proxy-only gates, and BF16-relative claims.

---

## 0. Source checkpoint

Use **`Qwen/Qwen4-35B-A3B` full precision** (33 shards, ~114 GB), not
`Qwen/Qwen4-35B-A3B-FP8`.

- The released `Qwen4-35B-A3B` is the post-trained model; there is no public
  pretrained-only “Base” that matches our Facet/Scion target. “Base” here means
  the full-precision release, not a pretrained-only checkpoint.
- `-FP8` is a deployment quant: the expert/dense linears are FP8 block 128×128;
  the body/router/shared/PLE/vision stay higher precision. Using it as the
  training or teacher source compounds quantization error on exactly the parts
  we are trying to compress. The first 35B Scion used FP8; avoid repeating that.
- FP8 remains the **deployment/eval reference** and a quick local probe source
  only. The final calibration, teacher cache, conversion, and pod recovery use
  full precision.
- Download is ~114 GB; requires approval. Work disk has ~458 GB free; layer-major
  streaming keeps one layer resident at a time, so 30 GB RAM / 20 GB VRAM is
  still workable for calibration and the pilot.
- **Observed full-precision layout:** the routed experts are stacked, not
  per-expert: `layers.N.mlp.experts.gate_up_proj` `[256, 1024, 2048]` and
  `down_proj` `[256, 2048, 512]` in BF16. Split gate/up at 512; verified on
  layer 0 expert 0: first half = gate, second half = up (cos 0.9996 vs the FP8
  source). Down matches `[2048, 512]`. The BF16→FP8 relative weight error is
  ~2.66%, which is exactly the compounding we avoid by not training from FP8.
  One layer is ~1.6 GB BF16, ideal for layer-major training. The FP8 source uses
  per-expert tensors; do not mix the two layouts.
- **PLE for Scion:** use the **uncompressed BF16 PLE table** on SSD
  (`layers.1.ple.ple_embedding.ngram_embedding.shard_*.weight`, 128 shards,
  ~40.96 GB). Gather only the rows the calibration/training batch needs; the
  table is never resident. The 10.56 GB Q4 table remains the compact
  deployment/Facet choice, not the Scion training target. The first layer-1
  smoke OOM was the layer constructor allocating the full PLE embedding; the
  runner now builds layers on `meta` and substitutes a row-gather module.

---

## 1. What the pod is actually for

A ternary Qwen4 is small. The expert bank is ~32.2B params at ~1.6 bpw ≈ 6.4 GB;
with a Q6 body, token/head, MTP, and overhead the model is ~9.5–11 GB. That fits
the spare 20 GB card. One layer's training state (trits, scales, adapters,
gradients, activations) is a few GB. **Model memory is not the pod problem.**

The pod is for:

| need | local capability | pod need |
|---|---|---|
| Ternary model residency | ~10 GB fits the spare 20 GB card | none |
| One-layer training state | ~3–5 GB, fits | none |
| Host RAM for layer-major state/activations | 30 GB total, tight | 64 GB+ is comfortable |
| **Compute throughput** | 7900 XT ROCm; a 1–2M-token pilot is days, 30M is weeks | a 24–48 GB CUDA spot turns weeks into 1–3 days |
| Fused ternary/int8 kernels | PyTorch/ROCm works; TTF's Triton/int8 kernels are CUDA-only | pod only if we use those kernels; our trainer can be ROCm |
| Teacher cache | Facet quality (15 GB) fits the spare card; 5M tokens is ~1–2 days | pod for a larger/faster cache |
| Isolation/checkpointing | desktop, display lane, 30 GB RAM | pod gives a clean resume/checkpoint envelope |

**Conclusion:** the pod is a **compute accelerator**, not a memory requirement.
A 24 GB spot (4090/3090-class) is enough for our layer-major trainer; we do not
need a 96 GB H100 or a 221 GB host like the TTF Q38 run.

---

## 2. Local / pod split

### Local (no pod)

1. **Capability baseline.** 100-item panel on Facet small, Facet quality, E5 IQ3,
   and the hybrid; same engine, top-k, cap policy. Freeze and hash.
2. **Real-activation calibration.** Layer-major pass over the FP8 source; save
   `H = X^T X` and `mu` per layer/projection. No random inputs.
3. **Ternary conversion.** Centered ternary GPTQ + ALS scales + rank-R ternary
   adapters, layer by layer; write the ternary body and adapter tensors.
4. **Teacher cache.** Use Facet quality (15 GB) on the spare card to generate
   top-32/64 logits for the pilot corpus (5M tokens ≈ 2–4 GB).
5. **Pilot recovery.** 1–2M tokens, layer-major, local; measure throughput,
   memory, and 100-item panel. This is the go/no-go for the pod.
6. **All evals.** Short chat, PPL/HS, 100-item panel, final 300-item confirm.

**S1 result (2026-12-14):** full 0–39 pass completed with the centered
representation: 40 layers, 31 GB int8, ~22–25 min, single spare card. Centered
H = (x−μ)ᵀ(x−μ), per-expert down H from the router's routed tokens, per-expert
column scales, and the `μWᵀ` centering biases. Layer-0 routed-token expert
error is **0.256** centered+bias vs **0.516** uncentered. The ternary
initialization is valid; rank-16 ternary adapters and the recovery/pilot are
next. No dual-card or pod for S1.

**Adapters + packing (2026-12-14):** rank-16 ternary adapters are fitted to the
rounding error in the real-activation metric, layer by layer, on the same BF16
stream. A layer-0 smoke reduced expert-output error 26.6% on **calibration**
tokens; this is optimistic and is not the gate. Held-out layer-output
validation is the gate. The base-3 packer stores 5 trits/byte with exact
round-trip and fp16 scales; layer 0 packs to **1.740 bpw** including adapters
and scales (~7 GB for 40 layers). The full body plus packed experts is **7.01
GB packed + 6.65 GB BF16 body**, and the assembled 40-layer model runs at
**12.98 GB** peak on the spare card. Held-out layer-output error is **0.103**
mean (0.040–0.261). The model is coherent: "The capital of France is" →
" Paris. Paris is located on the banks", the fox prompt → " dog", 3+4=7,
7*6=42; but 2+2=5 and a 10-item arithmetic spot check is **5/10**. Conversion
alone is coherent but reasoning-degraded; recovery is mandatory before any
panel claim.

**Calibration scaling (2026-12-14):** the 8k-token calibration was
under-sampled. On 1024 held-out wikitext2-test tokens:

| calibration | adapters | NLL | PPL | arithmetic |
|---|---|---:|---:|---:|
| 8k | none | 1.7985 | 6.041 | 5/10 |
| 8k | rank-16 | 1.7728 | 5.887 | — |
| **32k** | none | **1.6072** | **4.989** | **19/20** |
| 32k | fold (export) | 1.6091 | 4.998 | 14/20 |
| 32k | no center | 1.8453 | 6.330 | — |
| 64k | none | 1.6330 | 5.119 | — |

The 32k base-only model beats the 8k base+adapters. Calibration data is a
first-order lever; 32k is the sweet spot, 64k is worse. This does not replace
recovery, but it gives recovery a much better starting point.

**Export (2026-12-14):** the rank-1 centering fold gives PPL 4.998 vs 4.989
centered and 6.330 raw, so the centered model can be exported without
per-expert bias support. The Loom path uses the released Facet GGUF as the
container and replaces only its expert tensors with PTQ1_0 (type 143, 1.75
bpw), preserving the body/PLE/tokenizer. The fold loses arithmetic on the
20-item probe (14/20 vs 19/20 centered), so the panel is the real test; if it
fails, the next lever is runtime bias support or recovery, not more codec
sweeps.

**Termination (2026-12-14):** the exported 10.25 GB model loads in Loom and is
coherent, but it does not emit EOS: chat and raw generation loop to the cap.
The PyTorch centered model shows the EOS logit **11–20 below the top token**,
so a logit boost cannot fix it without truncating answers. The S0 panel was
stopped at 0/100 instead of spending ~20 h on 16k caps. The recovery target
must include chat/answer-end EOS logits, not only wikitext layer MSE;
termination is a first-class gate, not a formatting detail.

**Splice caveat:** the 10.25 GB Facet-container splice is a packaging test, not
a clean fidelity result. Its body is the released Q6_K Facet body, while the
experts were calibrated on BF16 layer inputs; the export also adds the rank-1
fold and PTQ1_0 re-quantization. The clean PyTorch model loops too, so the
splice is not the cause of the EOS failure, but it can compound quality loss.
Do not use the spliced model for a quality claim; fix termination and re-export
from the BF16 source with the same body the experts were calibrated against.

### Pod (conditional)

7. **Main recovery.** 10–30M tokens, layer-major, 24–48 GB CUDA spot;
   checkpoint every 100–250 steps; resume-safe.
8. **Optional teacher-cache expansion** if 5M local tokens are not enough.

---

## 3. Training design (our own, Apache-2.0)

### 3.1 Student

- Base: **Qwen4-35B-A3B full precision** (`Qwen/Qwen4-35B-A3B`), not FP8.
- Ternary experts: centered ternary GPTQ with real-activation `H`, ALS row/column
  scales, input-mean centering.
- Adapters: rank-16 ternary low-rank adapters, trained in the deployed format;
  optionally rank-512 residual branches if the pilot shows they help.
- Protected body: Q6_K/Q8_0 attention/dense, Q8_0 shared expert, F16 router,
  F16/Q8 MTP.
- PLE: uncompressed BF16 table on SSD for Scion; gather rows only. The Q4
  table is a compact deployment/Facet variant, not the training target.

### 3.1b Layer-major recovery design (2026-12-14)

The conversion-only full model is coherent but arithmetic-degraded, so recovery
is mandatory. The first local stage is **layer-major**, not full-model
backprop:

1. **Teacher targets.** Stream the BF16 teacher once over the pilot corpus and
   save, per layer and window: the MLP input `x`, the routed-expert output `y`,
   and the teacher router `selected`/`weights`. `cache_teacher_layers.py`.
2. **Stage R1.** Train each layer's row/column scales and rank-16 adapters
   against `y`; the base trits are frozen. Adapters start from the deployed
   ternary factors, train as float rank-16 factors, and are re-ternarized with
   the deployed 2D scales. `train_layerwise.py`.
3. **Stage R2 (pod).** Unfreeze the trits with STE for the 10–30M-token run;
   one layer resident, real activations, no full-model backprop.
4. **Gates.** Held-out teacher loss must fall on windows not used for training;
   then the arithmetic/factual smoke; then the 100-item panel through Loom.

This avoids the old failure mode of post-hoc adapters only: scales and adapters
are trained on real teacher outputs, and trits follow in R2.

**Termination recovery (added 2026-12-14).** Wikitext layer MSE does not teach
EOS. The conversion-only model is coherent but loops to the cap in both Loom
and PyTorch, so the recovery data and loss must include answer ends:

- Corpus: chat/instruction/answer pairs with the model's end-of-turn/EOS token,
  not wikitext alone.
- Targets: the BF16 teacher's final-position logits (especially EOS) in
  addition to the routed-expert hidden-state targets.
- Fit: adapters/scales on the last layer first, then all layers; a full-model
  KD on short sequences if the layer-wise EOS target is insufficient.
- Gate: greedy generation must stop at EOS on a held-out short-answer set
  before the 100-item panel; a capped run is not a quality result.

Use a small A/B in the pilot, not a sweep:

- **A. STE QAT** of the trits/scales + adapters, KD from the teacher. Simpler and
  Apache-2.0 clean.
- **B. TTF-style threshold flips** (reimplemented, not copied) if STE is unstable
  or the trits do not move.

The real teacher is the **full-precision Qwen4-35B-A3B**. For the local pilot,
Facet quality (15 GB, fits the spare card) is a placeholder teacher; it can
validate the training loop, not the final quality. Do not use `-FP8` as the
final teacher: it is a deployment quant and would cap the student. If the pilot
is teacher-limited, the full-precision teacher cache is the pod/first real run.

### 3.3 Data and KD

- 30–70M tokens total; local pilot 1–2M; pod 10–30M; extend only on signal.
- Mixed corpus: web, code, math, multilingual, agentic; hold out all eval sets.
- KD: top-32/64 logits; no tail-conditioned KD at full depth (closed negative),
  no router-KD (no-op).
- Real activations, not random; layer-major, not 4-layer prefix.

### 3.4 Engine

- Our own layer-major trainer in PyTorch/ROCm; no TTF code copied.
- Ternary STE and packed trits; one layer resident at a time.
- Checkpoint/resume; deterministic data order; hash the corpus and eval.
- Loom remains the inference/eval engine.

---

## 4. Stages and gates

| stage | what | gate | cost |
|---|---|---|---|
| **S0** | 100-item baseline panel | Facet small/quality vs E5 IQ3; noise floor established. Measured: E5 41/100, Facet small 50/100, Facet quality 55/100. | local, 1–2 days |
| **S1** | Real-activation calibration + ternary conversion | layer output error better than Q2_0; full-model short chat clean | local, ~1 h compute + loader engineering |
| **S2** | Teacher cache 5M tokens | cache complete, hashed, top-k sane | local, 1–2 days |
| **S3** | Pilot recovery 1–2M tokens | 100-item panel improves over conversion-only; throughput/memory measured | local, 2–7 days |
| **S4** | Pod recovery 10–30M tokens | 2-bit at ≤12.85 GB within noise of Facet small **50/100**; 3-bit at ~13–14 GB within noise of Facet quality **55/100** (E5 is 41/100) | pod, 1–3 days, ~$10–40 |
| **S5** | 300-item/32k confirm | release-grade claim only if S4 passes | local/pod |
| **S6** | Loom/productization | same engine, streaming, table, Hive | local |

**Stop rules:**
- S1 layer error not better than Q2_0, or full-model short chat fails → stop.
- S3 pilot no 100-item improvement → do not book the pod.
- S4 no win vs Facet small at ≤12.85 GB → stop the pure 2-bit line; keep Facet.
- No sweeps after S4; one extension only if the panel is close and the loss curve
  is still falling.

---

## 5. Pod budget (minimum viable)

- **24 GB spot** (4090/3090-class): ~$0.30–0.50/h. 10M tokens at 100–200 tok/s
  ≈ 14–28 h → **$5–14**. 30M ≈ 42–83 h → **$13–42**.
- **48 GB L40S/A6000**: ~$0.80–1.10/h. 10–30M ≈ 14–42 h → **$11–46**.
- Current RunPod balance: **$36.82**; a 24 GB spot 10–20M-token run fits without
  a top-up. A 48 GB run may need a small top-up.
- No 96 GB H100, no 221 GB host, no overnight queue without explicit approval.
- Checkpoint every 100–250 steps; resume after spot interruption.

---

## 6. What this avoids from the 35B Scion / FlashNext attempts

- No scalar `Q2_0`: use GPTQ ternary with real activations.
- No post-hoc-only adapters: train trits/scales and adapters together.
- No 2M-token recovery: 10–30M pod tokens after a local pilot.
- No random calibration: real layer inputs.
- No AIME-30 gate: 100-item panel + 300-item confirm.
- No BF16-relative claim: compare to Facet small/quality at the same package.
- No tail-KD/router-KD/post-hoc-adapter ternarisation reruns.
- No TTF code copied: our trainer is Apache-2.0; TTF is reference only.

---

## 7. Open decisions

1. **Teacher:** full-precision Qwen4-35B-A3B for the real run; Facet quality only
   as the local pilot placeholder. Do not use `-FP8` as the final teacher.
2. **Training algorithm:** STE QAT vs TTF-style flips; pilot A/B, not a sweep.
3. **Adapter scope:** rank-16 ternary adapters only vs rank-512 residual
   branches; start with adapters, add branches only if the panel shows a gap.
4. **Pod size:** 24 GB spot vs 48 GB; default 24 GB, upgrade only on measured
   throughput.
5. **Release path:** if the run wins, clean-room reimplementation is already the
   plan; no TTF code in the release.

---

## 8. Artifacts

- `work/scion-train-qwen4-2026-12/` — calibration, ternary body, adapters,
  teacher cache, checkpoints, logs.
- Frozen 100-item and 300-item eval sets with hashes.
- A run manifest per stage: command, commit, model hash, corpus hash, seed.
