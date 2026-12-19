# VRAM lever board — Qwen4-35B

> **Appendix to [`SCION-PLAN.md`](SCION-PLAN.md).** Lever board with prior
> evidence. The master plan is authoritative for what is scheduled; update this
> file only with measured results.

**Fixed asset:** the n-gram table stays **BF16 on SSD** (40.96 GB), uncompressed,
~0 VRAM. The frontier is the **11–14 GB that lives in VRAM**.

The Scion FlashNext record (35B v2 / 176B) gives the measured levers:

- **ternary `Q2_0_g128` experts + rank-512 corrections on MoE output and
  attention output + router bias + KD (top-512, tail, tail-conditional)**;
- **RCO/sensitivity allocations were tested and were not a strict win over
  all-ternary** (`SCION-RECIPE.md` §3);
- the GSQ-RCO comparison is ISTA's method (176B card), not a combined recipe.

## Tensor groups and levers

| group | VRAM share | levers | evidence / prior |
|---|---|---|---|
| routed experts (32.2B) | ~85–90% | `Q2_0_g128` ternary, `TQ1_0_g128`, IQ1/IQ2/IQ3 per-layer, `Q4_G128`, RCO/GSQ allocation, **expert tying g=2**, rank-512 corrections, router bias | Scion 35B: 11.34 GB, Q4-class tasks, PPL 8.35 vs BF16 7.16, KLD 0.269; ISTA IQ2_S 11.88 GB / 96.8%, IQ3_XXS 14.03 / 99.6% |
| dense/attention (2.3B) | ~10% | Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS; norm/SSM/indexer/sensitive tensors BF16/F32 | Scion Q6_K body; ISTA IQ4_XS/Q4_K/Q5_K per tensor |
| shared experts, router, indexer, norms | small | Q8_0/BF16/F32 (keep sensitive) | Scion/ISTA both keep these high |
| PLE projections (key/value/conv) | ~50 MB | BF16/F16 | keep exact; table is the big asset |
| n-gram table | 0 VRAM | **BF16 on SSD** (fixed) | user decision: uncompressed SSD |
| MTP / drafter | 0.49 GB | Q4_K, optional | ISTA ships Q4_K MTP; Scion sidecar |
| corrections | small (rank 512) | MoE + attention branches, `g128`, KD tail terms, router bias | Scion recipe; the task-level lever. **Local Q2_0 proxy: 36.58 → 19.43 PPL (−46.9%). Engine sidecar (MoE-only f16, 160 MiB) on the compact TQ1 GGUF: 20×512 14.34 → 10.00, code 2.264 → 2.078, HellaSwag 1000 65.4% → 70.6% (+5.2 pts, p<0.0001). Full Q4 table with the table on host: 14.23 → 9.65, HellaSwag 69.3% → 72.0% (+2.7 pts, p=0.0197)** |
| loop adapter | ~0.1 GB + activations | T=2 middle band, FP16 | Quantizing Looped Transformers; Inkling/SMELT |
| KV cache | context-dependent | q8_0 K/V | ISTA q8_0; Hive defaults |

## Recent advancements (Dec 2026) — new levers

| lever | what it changes | evidence | fit |
|---|---|---|---|
| **Loop adapter + LoopCD** | effective depth/reasoning, not weights; ~240–268 MB FP16 | Looped Qwen3.8-27B: +6.3 LCB v6, ~half thinking tokens; Looped Qwen3.8-Flash-Next (`qwen4_exp`, core 16–31, T=2): LCB 77.71→85.71 at -33.5% tokens; 1.76-bit Bonsai + loop beats 8-bit/BF16 non-looped on 18 hard questions; LoopCD (`m + W(m-ref)`) +3.2 pts, 0 extra FLOPs; **local Q2_0 proxy: T=1 36.61 → T=2 19.95 PPL (−46%) after 300 CE steps, zero-init control bit-identical; trained on top of frozen g128 corrections: 19.97 → 19.04 (−4.7%)** | **top quality-per-VRAM lever**; train with `qwen4_loop_train.py`; engine support via Strata `--loop-adapter` / port to our fork |
| **Q-Strata** | per-block Pareto + model-level bit allocation for MoE | EMNLP 2026; beats MxMoE/GEMQ on Mixtral/Qwen1.5-MoE/DeepSeek-V2-Lite; code `snu-mllab/Q-Strata` | better than a single RCO allocation; per-linear within block maps to GGUF tensor types |
| **GEMQ** | global expert bit allocation + **router fine-tuning** after quantization | ICML 2026; global LP + progressive | router fine-tuning applies even if per-expert bits don't map to GGUF |
| **TWLA** | 1.58-bit weight PTQ: learned asymmetric ternary quantizer + orthogonal rotation + activation mixed precision | ICML 2026; W1.58A4 | better ternary cells for the experts; rotation/kernel support is the open item |
| **NimbleMoE / Sub-MoE / DPMA / HOPE** | expert merging/tying with shared subspaces, Monarch residuals, prune/merge/absorb under a budget | EMNLP/ICLR/AAAI 2026; 20–25% parameter cuts with quality | if we need below ~11 GB after quantization; better than naive g=2 tying, but needs engine/kernel support |
| **SSD PLE direct I/O + row cache** | table reads/prefetch, page-cache footprint; not size | Strata `ple_reader` (4 KiB O_DIRECT, prefetch, row cache); vLLM Qwen4 disk_offload; ImportStatic: 189k tokens touched 4.4 GB of an 11.5 GB IQ4 table in 4 KiB pages (9.7 GB in 16 KiB) | measure our BF16 table's working set; direct reads + row cache make the SSD path predictable |
| **Low-bit n-gram tables** | 4-bit tables save 47–55% with <1.2% PPL | arXiv 2610.31646 / 2610.21810 | **lossy**; user wants uncompressed; revisit only if the BF16 page-cache/working set forces it |

The looped releases also validate the ternary+loop combination: a 1.76-bit
Bonsai with a loop adapter beat 8-bit and BF16 non-looped on a hard set.  That
is exactly our target shape: ternary experts + a high-precision loop adapter.

## Sweep plan (fast gate → full gate)

**Fast gate per point:** VRAM, 20-chunk wikitext PPL, 50-chunk KLD, HellaSwag
400 + Winogrande 400, a code/math subset, tokens/s. Full gate only for the
finalists.

1. **Scion baseline on Qwen4** — `Q2_0_g128` experts + Q6_K body + rank-512
   corrections (MoE+attention) + router bias + KD (top-512/tail/tailcond 3.0),
   **full BF16 table on SSD**. Target ~11.3 GB VRAM, Q4-class tasks. This is
   the model-agnostic recipe ported to `qwen4_exp`.
0. **Loop adapter + LoopCD** — train the `qwen4exp_loop.py` adapter on the
   frozen baseline (core 12–28 or 16–31, T=2, FP16, ~0.27 GB), then evaluate
   with and without LoopCD. This is the highest expected gain per VRAM byte;
   it can run before or after the quantization sweeps.
2. **Allocation sweep** — Q-Strata per-block/model-level allocation vs ISTA
   RCO vs all-ternary; GEMQ router fine-tuning; then the container types.
3. **Container sweep** — at the same corrections/KD:
   - all-ternary `Q2_0_g128` (Scion baseline);
   - all-ternary `TQ1_0_g128` (1.75 bpw, smaller);
   - IQ2_S / IQ3_XXS RCO allocation (ISTA);
   - hybrid: IQ1_M gate/up + IQ2/IQ3 down (the ISTA shape) + corrections;
   - GSQ grids on the sensitive experts if the tooling runs locally.
4. **Corrections sweep** — rank 128/256/512; target MoE / attention / both;
   `g128` vs FP16 branches; router bias on/off.
5. **Dense body sweep** — Q4_K vs Q5_K vs Q6_K vs Q8_0; sensitive tensors
   BF16/F32; measure VRAM/quality.
6. **Expert tying/merging** — halve the expert banks, add corrections, measure the
   quality cost; the biggest remaining VRAM lever.
7. **Loop adapter full sweep** — T=2/3, LoopCD on/off, adapter rank/targets;
   reasoning tasks; engine support is the open item.
8. **SSD PLE path** — measure the BF16 table's working set; direct I/O +
   row cache/prefetch (Strata `ple_reader` pattern) vs mmap.
9. **KV cache / MTP** — q8_0 KV, Q4_K MTP; measure speed/memory.
10. **Lossless/low-bit table** — only after the VRAM frontier is settled; exact
   row dedup or a reversible codec, no precision loss.

## Targets

| target | VRAM | quality |
|---|---:|---:|
| ISTA IQ2_S | 11.88 GB | 96.8% task recovery |
| ISTA IQ3_XXS | 14.03 GB | 99.6% |
| Scion 35B ternary+corr | 11.34 GB | Q4-class tasks, KLD 2-bit |
| **our goal** | **≤11.88 GB** | **≥96.8%, ideally ≥99%** |

The winning combination is likely **ternary/RCO/GSQ experts + Scion
corrections + KD tail terms + full BF16 table on SSD**: the ISTA quantization
for likelihood, the Scion corrections for task-level retention.

## Tooling / gaps

- Qwen4 correction/KD port: `qwen4exp_proxy.py` has the branch/KD flags; the
  hyper-connection residual topology is the risk (not a plain additive
  residual).
- Teacher/cache: official FP8; the cache stage needs the pod (2×H200-class);
  the trainer reads the cache, so the teacher is resident only for the cache.
- Exporter: Q6_K body missing in gguf-py; `llama-quantize` can produce Q6_K
  from F16, or use Q8_0. Per-tensor quant types need the `--tensor-type` path.
- Ternary containers: `Q2_0_g128` (type 142) and `TQ1_0_g128` (type 143) are
  in the fork; the exporter supports both.
- Corrections merge: the exporter's adapter path and the engine's correction
  runtime; verify the Qwen4 branches load/merge.
- Full BF16 table: 41 GB on SSD; the training/proxy gathers rows from it.

## Immediate next

1. Build the **Scion baseline** on Qwen4: ternary experts + Q6_K/Q8 body +
   corrections, full BF16 table on SSD.
2. Run the fast gate; compare to IQ2_S 11.88 / 96.8.
3. Then sweep containers, corrections, dense bits, tying, loop — one variable
   at a time, same gate.
