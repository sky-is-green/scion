# Scoping note — what it would take to finish this properly

**Status:** published with the research bundle (Dec 2026). No ask attached.

## The honest summary

Post-hoc ternarization of Qwen4-35B-A3B can be made to chat, terminate,
and do arithmetic perfectly (receipts in the bundle). It cannot be
made to reason hard — I measured that nine different ways, including
the residual-stream correction recipe that worked on the earlier Scion
releases, and the failure localizes to the ternary experts themselves. The remaining
works are known and scoped below. They are also, plainly, **lab-level**:
the compute and data budgets required are out of reach for one person
testing theories and ideas on a homelab (two consumer GPUs, one spare
card). This note exists so that anyone reading the results can see both
what was established cheaply and what the next steps actually cost.

## Scoped budgets vs scoped results

| step | estimated cost | estimated result |
|---|---|---|
| Local STE pilot on existing cache (validates R2 code path) | $0 — existing hardware, ~1 day | Go/no-go on trit-unfreezing at small scale |
| Pod R2 stage-1: 10M tokens STE + distillation polish, screened checkpoints | ~$40–60 | First capability-relevant ternary checkpoint; screen-gated |
| Scaled distillation corpus (2M+ teacher tokens, top-64 KL) + joint training | ~$500–2k | Best post-hoc artifact; MATH500 movement expected, AIME uncertain |
| Ternary-native student (3–8B) distilled from BF16 teacher | ~$10–50k | Ternary-native quality at small scale (cf. T-Inkling: 8 GB ≈ 17.8 GB Q4) |
| Full reproducible programme across model families | grant-scale | The general result this project was probing for |

## What the homelab phase already paid for

- Native ternary runtime + GPU kernels with bit-parity verification
- Centered 32k GPTQ conversion (PPL 4.989) and base-3 packing (1.585 bpw)
- Termination recovery to perfect chat scores (24/24 held-out stops)
- Decision-gradient allocation method (validated out-of-sample)
- Nine measured negative results that save whoever comes next
  the same months (see README)
- A frozen panel protocol with baselines (Facet small 50/100,
  Facet quality 55/100) ready to grade any successor artifact
- Published artifacts: two best GGUFs (HF model repo), distillation
  checkpoint and decision scores (HF dataset `checkpoints/`)

## Who might care, and why

Groups whose published work this touches directly: IST-DASLab (GSQ-RCO —
my allocation results are the ternary analogue, with a negative result
for their error-energy signal), TernaryNet (the only working ternary
MoE at this class; my runtime/format work is complementary), and
university sparse-training/efficiency groups looking for scoped,
reproducible programmes with public negative results.

No ask is attached to this note. If the scoping above looks like a
programme a lab would want to run, the bundle contains everything
needed to pick it up: code, data, caches' regeneration recipes, and
the full decision log.
