# Qwen4-35B compression program — private handoff

> **2026-12-09 update:** the IQ2_S/IQ3_XXS package described here shipped as
> **Facet-Qwen4-35B-A4B** — public repo `sky-is-green/Facet`, HF
> `SkyIsNotGreen/Facet-Qwen4-35B-A4B`. "Scion" now refers to the ternary
> family only. The final bodies are baked at top-12 (A4B). The old
> `SkyIsNotGreen/Scion-Qwen4-35B-A3B` staging repo was replaced and removed.
> This document remains the internal history of the compression program.

> **2026-12-10:** Facet is released; this is a historical reference. Current
> work is in [`SCION-PLAN.md`](SCION-PLAN.md) and
> [`SCION-EXPERIMENTS.md`](SCION-EXPERIMENTS.md).

> Lives in `~/Desktop/qwen4-35b/`. The showcase/movie plan is
> [`SHOWCASE-PLAN.md`](SHOWCASE-PLAN.md); the folder index is
> [`README.md`](README.md).

**Status:** internal history. The Facet IQ release is public; this doc and the
experimental GGUFs remain private.

**Goal:** make the smallest possible Qwen4-35B while retaining as much of the
official FP8 model's intelligence as possible. Bonsai 2/2.5 is the inspiration:
ternary can preserve easy-task quality but loses more on hard tasks, so the
frontier must be measured on the frozen hard sets, not just file size.

**Why Qwen4 is different:** the 20.48B PLE n-gram table is ~half the current
file. MoE ternarisation is harder than dense; the 3.8/QFN work is the
preparation, and the PLE/MTP/vision pieces are Qwen4-specific.

## Baseline (2026-12-05)

Full-model gate: 24.50 GB text GGUF, 41 blocks, 1,054 tensors, 6 `nextn`,
PLE Q4_0 11.52 GB, MTP in-file, vision mmproj 858 MB separate.

| component | current | approx size | share |
|---|---|---:|---:|
| PLE n-gram table | Q4_0 | 11.5 GB | 47% |
| routed experts | PTQ1_0 1.75 bpw | 7.0 GB | 29% |
| body/attention/embeddings/head/MTP | F16 | ~6.0 GB | 24% |

Candidate frontier targets: **~20 GB (safe), ~16 GB (aggressive), ~13 GB
(Bonsai-like)**. The first experiment is PLE, the largest block.

## QFN / FlashNext prior art (read before repeating experiments)

The Qwen3.8-Flash-Next 176B release already priced the PLE table
(`qwen 3.8/docs/PLE-TABLE-TYPES.md`, `PLE-HEALING-PLAN.md`,
`RELEASE-FLASHNEXT-176B-A6B-MODEL-CARD.md`):

- PLE precision A/B (2-layer): 8-bit KLD 6.3e-05; **4-bit 1.5e-03**;
  2-bit 5.7e-02; top1 0.975 / 0.869 / **0.388**.
- Container gate (48-layer, paired): **Q4X160 (4.1 bpw)** shipped:
  +0.41% PPL, -0.0001 KLD, tasks tied. **Q3X32 (3.5 bpw)** fallback:
  +1.30% PPL, +0.0108 KLD, -0.25 HS/WG. Q2X32 implemented, not gated.
- PLE healing via branch/correction QAT does **not** recover the damage
  (~0% at 3 bits, -1.6% at 2 bits); only table QAT would, and it was not
  funded. Do not count on corrections to rescue a 3/2-bit PLE table.
- Conclusion: **4-bit PLE is the quality floor; 3-bit is the aggressive
  fallback; 2-bit/ternary is not viable.** Our TQ1 PLE weight error (43%)
  is consistent with the 2-bit A/B, so the TQ1 full-model PPL is not worth
  a pod.

Other QFN/35B lessons:

- The 35B release is **11.34 GB at 2.61 bpw** (ternary experts + trained
  corrections + Q6_K/Q8_0 body), with task accuracy at Q4_K_M/BF16 level
  (79.0/76.25 vs 81.25/76.0) but PPL +16.7% vs BF16 and 2-bit-class KLD.
  Uncorrected ternary PPL was 11.60; corrections brought it to 8.35.
- **Expert pruning is closed**: 25% prune cost +0.186 KLD / +11.6% PPL /
  -2.75 HS for -6.64 GB; the PLE table swap is far more efficient.
- Body quantization is a real lever: Q6_K/Q8_0 body is in the 35B release;
  the Qwen4 candidate still uses F16 body.
- Lossless PTQ1_0 28 -> 25.4 B/128 is a future ~0.6 GB saving; Q4_0_G128
  (4.125 bpw) and Q4X160 already exist in the fork; Q3X32/Q2X32 live in
  the prism fork.
- On 48 GB cards the PLE table can stay host-side
  (`-ot per_layer_token_embd.weight=CPU`); that is a serving-memory lever,
  not a file-size one.

### Revised Qwen4 size reality

- Current: 24.5 GB (PLE Q4_0 11.52 + TQ1 experts 7.04 + F16 body ~5.94).
- Body Q6_K/Q8_0: ~-2.5 to -3.0 GB.
- PLE Q4_0_G128 / Q4X128: 10.56 GB (-0.96 GB) vs Q4_0.
- PLE Q3X32: 8.96 GB (-2.56 GB) at about +1.3% PPL by the QFN gate.
- PLE Q2X32: 6.40 GB (-5.12 GB), likely 2-bit-class damage.
- Corrections (if trained): +~0.7 GB, but the QFN 35B gain was large
  (PPL 11.60 -> 8.35).

**Credible frontier:** ~21-22 GB with Q4 PLE + Q6_K body + corrections;
~19-20 GB with Q3 PLE.  Row pruning changes this: a **15.17 GB** model is
measured (below), and a ~13.6 GB 28% variant exists at +6% wikitext.  The
old "13 GB is not reachable" line is superseded by mixed-domain row pruning.

## New target: ISTA GSQ-RCO (2026-12-06)

IST-DASLab released **GSQ-RCO** GGUFs of Qwen4-35B-A3B: learned scalar grids
(GSQ) + a per-tensor bit allocation under an exact size budget (RCO).  Four
builds, with the **full n-gram table as a separate file** (BF16 40.96 GB or
Q8_0 21.76 GB):

| build | bpw | GPU weights | + Q8 table | task avg | recovery |
|---|---:|---:|---:|---:|---:|
| base BF16 | 16 | 69.06 GB | - | 84.97 | 100% |
| IQ2_S | 2.75 | 11.88 GB | 35.15 GB total | 82.25 | 96.8% |
| Q2_K_XL | 3.00 | 12.96 | 36.23 | 83.05 | 97.7% |
| IQ3_XXS | 3.25 | 14.03 | 37.30 | **84.59** | **99.6%** |
| IQ3_S | 3.50 | 15.11 | 38.38 | 84.24 | 99.1% |

Sizes are bytes; "GPU weights" excludes the token embedding (1.02 GB, host)
and the n-gram table (host).  The table is never in VRAM.

**Why it beats our checkpoint:** RCO spends bits per tensor — down
projections get substantially more than gate/up, and layers differ — while our
experts are uniform TQ1 (ternary) and the body is uniform Q8_0.  The full
n-gram table is also kept at BF16/Q8, not pruned.

**Our edge remains total size:** ours is **15.17 GB including the PLE table**;
theirs is 35–38 GB total (GPU 11.9–15.1 + a 21.8 GB table).  On GPU alone,
theirs is 11.88 GB (IQ2_S) vs our 10.7 GB with the PLE offloaded, but their
task quality at IQ2_S is 96.8% of BF16.

### Reframing: the SSD table changes the comparison (2026-12-06, updated 12-07)

The table can live on host/SSD, so VRAM is the scarce resource, not table
precision.  The correction result sharpens this: with the sidecar, the **Q4,
Q8 and BF16 tables all land at 9.65–9.66 PPL** (20×512), and the BF16 table
buys only 0.09% over Q8 before correction.  Use the **Q4 (10.56 GB) or Q8
(21.76 GB) table on SSD**; the 41 GB BF16 table is not worth its footprint.

PLE pruning still costs something after correction — the compact mixed42 build
is 10.00 PPL and 70.6% HellaSwag vs 9.65 PPL and 72.0% for the full-table
build — so it remains a **small-download / low-VRAM variant**, not the main
quality build.  The main lever is the correction branch, not the table bits.

The main target is now:

- **beat IQ2_S (11.88 GB VRAM, 96.8%) or IQ3_XXS (14.03 GB, 99.6%) with the
  full table on SSD**, via better body/experts quantization and fine-tuning;
- the compact PLE survives as a tiny-download / no-SSD variant.

The hybrid "ISTA body + compact PLE" is a download-size option, not the
quality play, because the table can live on SSD for free.

### The target to beat

**Main target (full table on SSD):** IQ2_S 11.88 GB / 96.8% and IQ3_XXS
14.03 GB / 99.6%, with the full table on cheap SSD and fine-tuning on top.
Beat those VRAM/quality points with a better body/experts quantization and
corrections.

**Download-size variant (compact PLE):** IQ2_S body/experts + our 42% PLE on
SSD/host, ~16.3 GB total, for no-SSD or tiny-download deployments.  Not the
quality play.

### VRAM lever board (2026-12-06)

The Scion record says the FlashNext work used **ternary `Q2_0_g128` experts +
rank-512 corrections on MoE and attention + router bias + KD (top-512, tail,
tail-conditional)**; **RCO/sensitivity allocations were tested and were not a
strict win over all-ternary**.  The GSQ comparison was against ISTA, not a
combined recipe.

The lever board is [`VRAM-LEVERS.md`](../qwen4-35b/VRAM-LEVERS.md) in the
Desktop folder: tensor groups, candidates, evidence, sweep order.  The first
baseline is the Scion recipe on Qwen4 with the **full BF16 table on SSD**;
then the container/correction/dense/tying/loop sweeps.  Target: **≤11.88 GB
VRAM and ≥96.8% task recovery**, then IQ3_XXS's 14.03 / 99.6%.

### Next experiments

1. **Head-to-head first** — IQ3_XXS + Q8 table on SSD.  Measure **tokens/s
   with the table on SSD** (the decisive number), then our 20-chunk wikitext
   PPL, code-3, and the organic-10 cascade with `--judge task`.  Download in
   progress at `models-qwen4/ista-iq3xxs`.
2. **Hybrid assembly** — ISTA body/experts + our compact Q4_G128 PLE +
   bitmap/prefix map.  The engine needs the map from a sidecar (a small
   `--ple-compact`/`--ple-map` path) because the ISTA model file lacks our
   `qwen4exp.ple.row_bitmap` KVs; the alternative is a header repack.
3. **Fine-tune the PLE path** — train the 16 fallback rows + rank-16 PLE LoRA
   (+ loop adapter) on a broad corpus, with the **ISTA full-table IQ3_XXS as
   teacher** (KD), and gate on both wikitext and code/math.  The body/experts
   stay frozen.
4. **Hard screens** — run the ISTA eval subset (AIME25/GPQA-D/LCB v6) or a
   local equivalent on both models before any release claim.
5. **If the hybrid works**, publish a build whose GPU footprint matches
   IQ2_S but whose total download is ~16 GB, not 35 GB.

### Local lever results (2026-12-06)

The local box now trains the frozen compact proxy (11/5 GiB).  Paired
wikitext-2 held-out, 64 windows × 128 (8,128 scored tokens):

| arm | PPL | note |
|---|---:|---|
| compact mixed42 GGUF, c=128 | 24.97 | `TQ1_0_g128` container |
| compact proxy base, T=1 | 36.61 | `Q2_0` ternary-Lloyd testbed |
| proxy + zero-init loop, T=2 | 36.61 | bit-identical to base |
| proxy + trained loop, T=2 | **19.95** | −46%, 300 CE steps, 51.27M params, 31.8 min |
| proxy + rank-512 branches, T=1 | **19.43** | −46.9%, 209.72M params, MoE+attention, fp32, 300 CE steps, 30.8 min |
| proxy + rank-512 branches, `g128`, T=1 | **19.59** | deployable ternary branch keeps 99.2% of the fp32 gain |
| proxy + loop + branches (zero-shot stack) | 21.00 | worse than either alone: both cancel the same error |
| proxy + `g128` branches + joint loop, T=2 | **19.04** | loop trained on frozen corrections; −4.7% vs branches alone |

Run-to-run base PPL moves a few percent (36.5–37.8 across loads), so only
within-run pairs are compared; the 19.97 → 19.04 pair is one model load.

**Engine path (checked 2026-12-06):** the scion-llama.cpp qwen4exp graph already
applies an optional MoE-block correction branch from a LoRA sidecar
(`blk.N.ffn_moe_out.weight.lora_a/.lora_b`, virtual-anchored to
`ffn_gate_inp`).  The g128 master weights export to a **160 MiB f16 adapter**
for the MoE half (`export_branch_gguf.py`); attention-output branches have no
engine hook yet in this fork.  Paired engine results on the compact TQ1 GGUF with the 160 MiB sidecar:

| metric | compact base | compact + sidecar | full-table base | full-table + sidecar |
|---|---:|---:|---:|---:|
| PPL, 64 × 128 | 24.9743 | **14.9833** | — | — |
| PPL, 20 × 512 (Q4 table) | 14.3449 | **9.9971** | 14.2344 | **9.6533** |
| PPL, 20 × 512 (Q8 table shard) | — | — | 14.0315 | **9.6511** |
| PPL, 20 × 512 (BF16 table shard) | — | — | 14.0188 | **9.6623** |
| code PPL, 20 × 512 | 2.2638 | **2.0781** | — | — |
| HellaSwag, 1000 | 65.4% | **70.6%** | 69.3% | **72.0%** |

The Q8 and BF16 rows use separate PLE-only shards (`--shard ...`,
`--lazy-mode auto`, table forced to CPU): the Q8 base matches the published
14.0325, and all three tables collapse to **9.65–9.66 after the sidecar**.
That is the main-target serving path — backbone in VRAM, table read from
host/SSD on demand.  The BF16 table (41.0 GiB) buys **0.09% base PPL over Q8**
and **nothing after correction**; the release should use the Q4 (10.56 GB) or
Q8 (21.76 GB) table on SSD, not BF16.  This directly answers the last open
question in the original brief: the uncompressed BF16 table is not needed.

Paired HellaSwag:

| build | sidecar | delta | improved / regressed | exact McNemar |
|---|---|---:|---:|---:|
| compact | compact-trained, both | **+5.20 pts** | 96 / 44 | p < 0.0001 |
| full table | compact-trained, both | **+2.70 pts** | 76 / 49 | p = 0.0197 |
| full table | full-trained, MoE-only | **+2.90 pts** | 75 / 46 | p = 0.0106 |

Two independently trained sidecars reproduce the full-table task gain; the
training table/target choice barely matters.  The compact-trained sidecar is
kept because it is slightly better on PPL (9.65 vs 9.81) with equal HS.

At n=200 the same pairs read 64.5 → 72.0 (compact) and 69.0 → 70.0
(full); the 1000-task runs are the claim.

The full-table run keeps the 9.83 GiB n-gram table on the host
(`-ot per_layer_token_embd.weight=CPU`), so it is the main-target serving
shape: weights in VRAM, table on host/SSD.  The sidecar is the same 160 MiB
MoE-only f16 branch trained on the compact proxy; it transfers across both
PLE tables, which means it is correcting the expert/dense path, not the
table.  The PPL gain transfers strongly (−32% full table) and the HellaSwag
gain is significant on both builds, larger on the compact build (+5.2 vs
+2.7 pts), where it also recovers PLE-pruning damage.  Both sidecars are the
same MoE-only file; attention branches are not in the engine yet.

The c=512 pair rules out a short-context artifact; the HellaSwag pair is the
task-level confirmation, on the same 200 tasks.  The branch was trained on the
Q2_0 proxy, so this is a transfer result as well.  The proxy task gate
(HellaSwag 26.5%, Winogrande 47.5%) is at chance and therefore could not
discriminate; the GGUF is the release container and the right test bed.  The
fork's HellaSwag scorer shared the common prefix across the four sequences,
which the Qwen4 PLE hash rejects; the scorer now duplicates the prefix for
`qwen4exp` (CPU+HIP tool rebuilt).

The zero-init control proves the loop gain is learned, not free depth.  The
proxy base is 1.47× the GGUF at the same window because the proxy is the
`Q2_0` Scion testbed and the GGUF is the stronger `TQ1_0_g128` container;
absolute PPL is not comparable to the release model.  Corrections alone
reproduce the loop's gain, and the two are **redundant when trained
independently** (zero-shot stack 21.00 vs 19.40/19.84 each).  The deployable
`g128` branch run and a loop trained on top of those frozen branches are the
next test; the HellaSwag/Winogrande task gate follows.

## Pod KD branch (2026-12-07)

The full 35B KD run completed on a 1× H100 NVL 94GB ($3.19/hr, ~7.2 h, ~$23):
4096-window FineWeb teacher cache (10.02 GB), 4096 KD steps, rank-512 `g128`
branches on MoE + attention + router, checkpoints every 250.

| arm | full-table PPL 20×512 | HellaSwag 1000 |
|---|---:|---:|
| base | 14.2344 | 69.3% |
| old wikitext sidecar (MoE) | 9.6533 | 72.0% |
| pod KD both (MoE+attention) | 9.7485 | **74.6%** |
| pod KD both + router LoRA | **9.6436** | 74.3% |
| compact GGUF + pod both | — | 72.2% |

The pod branch is the **generalist**: +5.3 HS pts over base and +2.6 over the
old sidecar.  Attention correction is no longer neutral on the KD branch
(10.1207 → 9.7485, −3.7%).  The trained router adds a 1.1% PPL win at equal
task quality; the router delta needs rank 256 (full-rank; rank 128 loses 43%)
and exports as a 45 MiB adapter.  The balance-bias vector is the only trained
piece not yet deployable (the Qwen4 graph passes `nullptr` for `gate_inp_b`).

**Loop on the pod branch** (compact proxy, 64×128, branch frozen, fresh T=2
loop 300 CE steps): base 37.49, loop-only 28.05, pod branch 23.70, **pod
branch + loop 17.58 (−25.8% vs branch)**.  The pod branch transfers worse to
the compact proxy than the compact-trained branch (23.70 vs 19.59), so part of
the loop gain may be compensating for that mismatch.  The loop still adds
substantially; the full-model task test and engine port are the next gates.

Final generalist stack: **full Q4 GGUF + both-branch (400 MiB) + router (45 MiB)**.
Code companion: **mixed wikitext+code MoE branch (160 MiB)**, code PPL 1.889,
HellaSwag 68.5% at 400, wikitext 10.70.  Artifacts:
`qwen4-training/pod-run/` and `qwen4-training/branch-mixed-moe-adapter.gguf`.

## Achieved frontier (2026-12-06)

- Safe PLE: Q4_G128 full table **10.56 GB**, 5-chunk PPL 10.7469.
- Aggressive PLE: **42.2% mixed-domain rows + mean fallback**, table
  **4.46 GB**; honest 20-chunk wikitext **14.0325 (+1.32% vs full
  13.8493)**, code **5.3148 (+18.7% vs 4.4785)**.
- Compact GGUF **15.17 GB** vs 23.54 GB full Q4_G128: PLE 4.46 + bitmap
  0.04 + TQ1 experts 7.22 + Q8_0 body 3.05 + MTP/tokenizer.
- 28% mixed rows: 2.96 GB table, 20-chunk wikitext 14.6895 (+6.07%),
  ~13.6 GB total; quality cost too high as the default.
- **Domain bias is the key finding:** wikitext-only 42% selection costs
  +24.5% code PPL; a 50/50 wikitext+code frequency selection at the same
  row budget gives +18.7% code and actually improves wikitext
  (14.21 -> 14.03).  A broad code/multilingual selection corpus is required
  for the release.
- A wikitext-trained PLE LoRA reaches 11.76 wikitext (-15%) but +23% code:
  **do not ship domain-specific healing.**  Learned fallback rows alone:
  +1.23% wikitext-only, but domain-biased; the mean fallback is the neutral
  default.

### Private staging (2026-12-06)

- HF private repo: **SkyIsNotGreen/Scion-Qwen4-35B-A3B**
  (https://huggingface.co/SkyIsNotGreen/Scion-Qwen4-35B-A3B)
  verified private; commit `34efc81dfab248a24896a884bcf7a2f3ef6a9650`;
  GGUF LFS sha256 `353ec2e0...a85def1a` matches the local file.
- file: `Scion-Qwen4-35B-A3B-PLE42-Q8_0-TQ1.gguf` (15.17 GB)
- staging contents: README/model card, Apache-2.0 LICENSE, NOTICE, SHA256SUMS,
  eval logs (wikitext 20 / code 3, plus full-table references), and
  `patches/scion-qwen4-compact-ple.patch` (engine remap, 79 lines, applies to
  `9764170c0`).
- The repo is **private**; do not flip public until the broad-corpus selection
  and hard-task screens pass.

### Release candidate artifact (2026-12-06)

`models-qwen4/qwen4-35b-q4g128ple-mixed42.gguf` — **15.17 GB**
(14.13 GiB), 40 layers + MTP, Q8_0 body, TQ1 experts, 42.2% mixed-domain
PLE (4.46 GB) + 16 mean fallback rows, 40 MB bitmap/prefix remap.

- 20-chunk wikitext-2: **14.0325** (full Q4_G128 13.8493, +1.32%)
- 3-chunk held-out code: **5.3148** (full 4.4785, +18.7%)
- engine loads/remaps with the bitmap path; old row_map models still load
- export command: see `qwen4exp_export.py --ple-compact-mask
  ple_selected_mixed50.npy --body q8_0 --ple q4_0_g128 --mtp`

**Next (in order):**

1. **Broad selection corpus** — the current code gap is a local-corpus
   artifact.  Build the mask from a diverse corpus (web, code, math,
   multilingual, agentic), 100M+ tokens, frequency-ranked top 42%.  Target
   code/math within a few percent of full at the same 4.46 GB.
2. **Mixed fallback training** — train the 16 rows on held-out wikitext +
   fresh code (not the selection corpus); patch the compact table and gate on
   both domains.
3. **Q6_K body** — -0.7 GB; the gguf-py lacks the quantizer, so port
   `quantize_row_q6_K_ref` or protect the PLE type in `llama-quantize`.
4. **Expert tying g=2** — -3.6 GB, needs training/healing and an engine
   expert-index remap; the biggest remaining size lever.
5. **No domain-specific LoRA** — the wikitext LoRA gains 15% wikitext but
   loses 23% code; only ship a LoRA trained on the deployment mix.

## PLE deep dive (2026-12-05)

### What it does

At the PLE layer (layer 1), for every token, the model builds 2-gram and
3-gram contexts, hashes them into 16 heads (8 per order), fetches 16 rows of
128 floats from `per_layer_token_embd.weight`, concatenates them to 2048,
projects to key/value, gates them against the hidden state, runs a short
causal conv, and adds the result to the residual stream. It is a learned
n-gram memory, not the token embedding; it does not produce logits.

### Where it lives and when it is read

- It is a normal GGUF tensor; with `-ngl 99` it loads to VRAM. It can be kept
  host-side/SSD with `-ot per_layer_token_embd.weight=CPU` (the QFN 176B
  release does this on 48 GB cards). llama.cpp uses `ggml_get_rows` with
  `llama_prefetch_rows`; the QFN proxy can read only the needed rows from the
  GGUF.
- It is read **once per token per forward**, only at layer 1: 16 rows/token,
  about 1.2 KB/token at Q4_0. Prefill reads all prompt tokens; decode reads
  each new token. This is why host/SSD placement is viable, and why a hot-row
  cache could serve most accesses.

### How needed is it? Full-model answer: essential

Local full-model PPL, wikitext-2 test, c=512, 5 chunks, same tokenizer:

- **PLE-off: PPL 171.28 +/- 18.64**
- **Q4_0 PLE: PPL 10.72 +/- 0.88**

The PLE is not optional. Removing it costs ~16x PPL. The earlier 4-layer
PLE-off result (256k vs 314k) was a shallow-model artifact and is superseded.

QFN PLE precision A/B still stands: 8-bit nearly free, 4-bit 1.5e-03 KLD,
2-bit 5.7e-02 / top1 0.388; QFN shipped 4-bit and kept 3-bit as fallback.
So the table must stay, but it must be made smaller without losing the rows
that matter.

### Row usage (local, 2026-12-05)

Domain corpus: scion Qwen4/Qwen3.8 docs + eval prompts, 246,808 tokens,
3.95M lookups.

- **1,674,395 unique rows = 1.05% of the 160M table**
- 50% of lookups from 115,278 rows = **0.072%**
- 90% of lookups from 1,279,503 rows = **0.800%**
- 99% of lookups from 1,634,906 rows = **1.022%**

General corpus: wikitext-2 test+train, 2,000,000 tokens, 32M lookups.

- **13,337,830 unique rows = 8.336% of the 160M table**
- 50% of lookups from 814,273 rows = **0.509%**
- 90% of lookups from 10,137,830 rows = **6.336%**
- 99% of lookups from 13,017,830 rows = **8.136%**

Sparsity survives on natural text: a ~6-8% row set covers 90-99% of general
lookups. A row-pruned general table at Q4 would be roughly 0.7-1.0 GB plus a
remap, versus 11.5 GB; a domain table is much smaller. A larger corpus will
raise coverage, but the 10x-class reduction is not a docs-only artifact.

### Full-model row-pruning PPL (held-out test, 2026-12-05)

Selection from wikitext train, evaluation on wikitext test, 5 chunks, Q4
table; unused rows zeroed in a full-size file (so this measures the quality
of the selected row set, not yet the compact file):

| selected rows | share | compact Q4 size | PPL | vs full |
|---:|---:|---:|---:|---:|
| all 160M | 100% | 11.5 GB | **10.72** | - |
| 44.87M (10M train tokens) | 28.0% | ~3.23 GB | **14.28** | +33% |
| 13.60M (2M train tokens) | 8.5% | ~1.15 GB | **31.29** | +192% |
| PLE-off | 0% | - | **171.28** | +1497% |

All rows above use the 5-chunk wikitext-2 test prefix (the easy first 2560
tokens); they are internally consistent.  The honest 20-chunk numbers are:
full Q4_G128 **13.8493**, 42% mean **14.2118** (+2.62%), 42% + learned
fallback **14.0365** (+1.35%).  Use 20 chunks for any new comparison.
| Q4_G128, full table | 100% | 10.56 GB | **10.7469** | +0.26% |
| Q4_G128, 28% rows + per-head mean fallback | 28% | ~3.0 GB | **11.9887** | +11.6% |
| Q4_G128, 66.6% rows + per-head mean fallback | 66.6% | ~7.04 GB | **10.9076** | +1.50% |
| Q4_G128, 42% rows + per-head mean fallback | 42% | ~4.46 GB | **11.0681** | +3.0% |

Rare rows are not dispensable: 8.5% is far too aggressive, and 28% with a
zero fallback costs ~33% PPL. But a **per-head mean fallback** recovers most
of that. Current aggressive frontier, full-model held-out PPL:

- **42.2% rows + mean fallback: 11.0681 (+3.0%), compact Q4_G128 ~4.46 GB**
- 28.0% rows + mean fallback: 11.9887 (+11.6%), compact ~2.96 GB
- 28.0% rows + mode fallback: 12.5370 (+16.7%) — mean is better
- full table: 10.7469, 10.56 GB

The 42% point is the practical aggressive PLE: ~4.46 GB table (plus ~0.6 GB
remap) for +3.0% PPL. A learned per-head fallback + PLE LoRA/loop could close
most of that 3%. The 28% point needs the healing to recover ~11.6%, so it is
the research arm. The table is a broad long-tail memory; the fallback matters
almost as much as the selected rows.

### Could we rebuild it smaller?

1. **Sparse/row-pruned table**: keep only rows used by a target corpus/domain
   plus a fallback row; remap the hash indices. At 1-2M rows Q4, that is
   ~0.1 GB instead of 11.5 GB. Needs a remap table or a sparse runtime lookup,
   and a fallback policy for unseen n-grams.
2. **Retrain a smaller n-gram vocabulary**: select the frequent n-grams,
   assign compact rows, distill/heal the table and PLE projections. No remap
   at inference (new vocab sizes/offsets), but a training/healing run.
3. **Hot-row cache**: the 0.07% hottest rows serve 50% of accesses; a cache
   can keep them in VRAM while the rest stays on SSD. Serving optimization,
   not file size.
4. **Codec only**: Q4 4-bit is nearly free; Q3 saves 2.56 GB at ~+1.3% PPL;
   Q2/ternary is not viable. This is the fallback if sparsity does not
   generalize.
5. **PLE-off**: if the full model tolerates it, remove 11.5 GB entirely; test
   before assuming the table is mandatory.

### Full-model local exports (2026-12-05)

- Source: all 33 shards local (58 GB).
- PLE-off: **12.94 GB in 194 s**, peak RSS 13.9 GB.
- Q4 PLE: **24.50 GB in 464 s**, peak RSS 14.6 GB.
- PPL run on the CPU build: PLE-off 171.28; Q4 10.72 over 5 chunks.
- Local 2x20 GB + 30 GB RAM is sufficient for these exports and for CPU PPL
  of both; no pod was used.

### Local resource plan (2x20 GB + 30 GB RAM)

- Row-usage profiling: done locally; larger corpora are CPU/disk only.
- PLE codec/row-pruning prototype on the 4-layer slice: local; the full PLE
  table is already in the local slice.
- Full-model PLE-off vs Q4 PLE: needs the remaining 17 source shards
  (~31 GB). They are being downloaded locally; disk is ample (529 GB free).
  PLE-off export is ~13 GB and fits 30 GB RAM for CPU PPL; Q4 PLE export is
  ~24.5 GB and is tight on CPU, so use GPU expert/PLE encode during export and
  either CPU PPL with care or a ROCm 2x20 GB split for inference.
- If the full export exceeds 30 GB RSS, add swap/`TMPDIR` on disk; if it still
  fails, a ~15-minute cheap pod export (~$0.50) is the fallback, not a full
  lane booking.
- B0 FP8 reference is the one thing that is not local: the official Qwen4
  vLLM image needs Hopper/Blackwell, not the 7900 XTs.

### Safe PLE baseline: Q4_G128 (2026-12-05)

Full-model export 23.54 GB in 271 s, peak RSS 13.7 GB; PPL **10.7469**
vs Q4_0 10.7193 (+0.26%). The PLE table is 10.56 GB vs 11.52 GB. This is
the confirmed safe baseline for the release; codec gain is ~0.96 GB at
almost no quality cost.

### Local one-step training gate: PASS (2026-12-05)

**Split placement is required.** Putting all expert banks on the display card
OOMs (18.72 GiB allocated, 20 MiB request). The working split is 16 expert
layers on cuda:0 (dense/display card) and 24 on cuda:1; per-device reset
shows step peaks **cuda:0 10.97 GiB / cuda:1 13.21 GiB**, with ~9 / ~6.8 GiB
headroom. One step: load 51.4 s, fwd 4.01 s, bwd 0.71 s, opt 0.08 s
(4.79 s total). The earlier 18.12 GiB was the load/encoding peak, not the
step.

### Local one-step training gate: PASS (2026-12-05)

Qwen4-35B full model, compact TQ1 experts, PLE rows from the Q4_0 GGUF,
T=2 loop adapter over L12-28, local 2x20 GB ROCm + 30 GB RAM:

- load 120.5 s; adapter **51.27M** trainable parameters
- one step: fwd 4.39 s / bwd 0.65 s / opt 0.09 s (5.13 s)
- VRAM cuda:0 **6.3 GiB**, cuda:1 **18.12 GiB**; RSS 1.94 GiB
- loss 14.69 at random init (mechanism gate, not quality)

This means the loop-healing training is locally feasible at small sequence
lengths. cuda:1 is close to the 20 GB limit, so batch/sequence size and
gradient checkpointing need care; a 512-token step has not been tested yet.

### Bitmap remap: 640 MB -> 40 MB (2026-12-05)

The uint32 `qwen4exp.ple.row_map` is replaced by a 20 MB selected-row bitmap
plus a 20 MB per-word rank prefix (`qwen4exp.ple.row_bitmap` /
`qwen4exp.ple.row_prefix`).  The engine remaps on the host with one popcount
per PLE id; unselected ids go to `n_selected + head`.  The old row_map remains
supported so the first 15.12 GB export still loads.

### Compact PLE table: format + engine support (2026-12-05)

The row-pruned GGUFs so far still stored all 160M rows (only the values
changed), so pruning had **no file-size effect**.  The compact path is now
implemented:

- **Exporter** `--ple-compact-mask mask.npy`: writes only the selected rows
  plus 16 fallback rows at the end of `per_layer_token_embd.weight`, and a
  `qwen4exp.ple.row_map` metadata array (uint32, one entry per source row:
  selected rank, or `n_selected + head` for fallback).
- **Engine** loads the row map and remaps the host-side PLE ids before
  `ggml_get_rows` (`src/models/qwen4exp.cpp`); no graph change.
- Map cost is 640 MB uncompressed; a bitmap+prefix variant (40 MB) is the
  follow-up if the last 0.6 GB matters.
- The 2-layer compact export (7.08 GB) encodes and loads, but a 2-layer model
  crashes in the hybrid KV-cache setup (missing attention layer) -- unrelated
  to the PLE path. Full 40-layer export is the real test.

### First compact GGUF: 15.12 GB (2026-12-05)

Full 40-layer export with the 42.2% compact PLE, Q8_0 body, TQ1 experts and
MTP:

- **15.12 GB on disk** (vs 23.54 GB full Q4_G128, 22 GB Q4_0)
- export 265 s, peak RSS 16.6 GB
- CPU held-out PPL **11.1008** vs 11.0681 for the in-place mean patch
  (+0.03, from the exact selected-row mean and the Q8_0 body)
- the `qwen4exp.ple.row_map` remap works end to end in the engine

Breakdown: PLE 4.46 GB + row map 0.64 + experts 7.22 + body Q8_0 3.05 +
MTP/other ~0.1.  Q6_K body would save another ~0.7 GB but is not implemented
in this gguf-py (Q8_0 is the current body).

### Healing training path (2026-12-05)

- `SparseNGramTable.set_compact_rows`: selected rows frozen, unselected ids
  map to 16 trainable per-head fallback rows (float32); the forward uses
  `torch.where` so gradients reach only the fallback.
- `qwen4_heal.py`: loads the compact model on a text shard, trains fallback
  rows (optionally rank-16 PLE key/value LoRA) with next-token CE.
- Expert-level gradient checkpointing removes the seq-128 OOM: real-text
  step at seq 128 is **11.0 / 5.2 GiB** peak, ~6.8 s/step (fallback-only).
- The training shard must be **disjoint from the row-selection corpus**;
  otherwise the mask covers every hash and the fallback gets no gradient
  (200k-token prefix of the selection corpus: 0.6% fallback vs ~12% on
  held-out text).
- Smoke run: 30 steps, loss 3.02 -> 2.25 on a fully-covered shard (mechanics
  only; no fallback gradient).

### Domain bias of wikitext-only row selection (2026-12-06)

The 42% table selected on wikitext is a Wikipedia-specific model.  Same
42% row budget, 20-chunk wikitext / 3-chunk held-out code PPL:

| table | wikitext-2 | code | code fallback rate |
|---|---:|---:|---:|
| full Q4_G128 | **13.8493** | **4.4785** | 0% |
| 42% wikitext rows + mean | 14.2118 (+2.62%) | 5.5770 (+24.5%) | 52.8% |
| 42% wikitext + learned fallback | 14.0365 (+1.35%) | 5.6375 (+25.9%) | - |
| 42% wikitext + learned fallback + LoRA | **11.7620 (-15.1%)** | 5.5263 (+23.4%) | - |

The LoRA's wikitext gain is domain overfitting: it improves Wikipedia by 15%
while code is 23% worse.  **Do not ship a wikitext-trained LoRA.**

Fix: select rows on a **mixed corpus**.  A 50/50 wikitext(30M)+code(20M)
frequency score at the same 42% budget:

- wikitext hit coverage 96.45% (vs 87.7% for the 20M "seen" mask)
- code hit coverage 100% (selection corpus), eval-code fallback 17.7%
- wikitext PPL **13.9172 (+0.49% vs full)**, code **5.2995 (+18.3%)**

The mixed table dominates the wikitext-only table on *both* domains.  A
frequency-ranked 28% mixed table (44.8M rows, 2.96 GB) covers 90.9% of
wikitext hits but scores **14.6895 (+6.07%)** on 20-chunk wikitext: 42% is the
sweet spot, 28% still costs ~6%.

Release candidate: **mixed 42% + mean fallback**, ~4.46 GB PLE, wikitext
**13.9172 (+0.49%)**, code 5.2995 (+18.3%).  The remaining code gap is the
tiny held-out local code corpus (the eval files were excluded from selection);
a broad code/multilingual selection corpus is the release requirement.
Frequency ranking over a larger corpus matters more than the raw row budget.

### Learned fallback rows: +1.23% (2026-12-05)

Trained the 16 per-head fallback rows on a **disjoint** 1M-token wikitext-103
shard (23% fallback rate), 300 steps, CE only, expert checkpointing:

- full-table Q4_G128: 20-chunk held-out PPL **13.8493**
- compact mean fallback: **14.2118** (+2.62%)
- compact learned fallback: **14.0365** (+1.35% vs full, -1.23% vs mean)
- fallback norms grew 0.39 -> 0.51, cosine ~0.92 with the mean

The CE-optimal fallback is larger than the data mean: the model wants a bigger
constant than the selected-row average.  20-chunk values are the honest ones;
the earlier 5-chunk numbers (11.07/11.10) were an unusually easy prefix.

### KD teacher for the LoRA stage (2026-12-05)

`qwen4_heal.py --kd` implements a per-window exact teacher without a second
model: the same frozen body runs with the window's **full-table rows** injected
through `SparseNGramTable.set_override`, LoRA disabled, then the student runs
with the compact table.  Loss = CE + 0.5 * KL(student/T || teacher/T), T=2.
This gives the LoRA the full-table distribution while keeping the compact
fallback path in the student.  The exporter merges the trained LoRA with
`--ple-lora` before quantisation.

### Loop-healing design for the aggressive PLE

The PLE loss is at layer 1; a middle-band loop alone will not restore missing
n-gram knowledge. The healing design must touch the PLE path and the recurrent
state:

1. **Learned per-head fallback rows.** Compact table = selected rows + 16
   trainable fallback rows (one per head, 128 floats each). Unselected hashes
   map to the fallback. Initialise from the per-head mean of selected rows,
   then train the fallback with KD. This directly replaces zero/mean fallback.
2. **PLE projection LoRA.** Small rank-8/16 LoRAs on `ple_key`, `ple_value`
   and optionally the conv/projection path at layer 1. Trained with KD to the
   full-table teacher; kept FP16. This is the PLE-specific correction the QFN
   branch-only heal lacked.
3. **Loop adapter.** T=2 over a middle band (L12-28 first) or an early band
   that includes the PLE layer; 65M gated-workspace adapter (workspace entry,
   cross-pass mixer, per-pass LoRA, coda LoRA), FP16. Cross-loop message gate
   and attention residuals follow Inkling; loop-specific LoRA follows the Meta
   loop paper; keep the adapter high precision because the quantization paper
   shows it is the INT4-sensitive part.
4. **KD teacher.** Full-table Q4_G128 model (PPL 10.75) first, then the FP8 B0
   when available. Objective: CE on responses + top-K KL to teacher logits;
   frozen prompts, no eval leakage. PPL alone is not the gate; use paired hard
   screens and token efficiency, and report knowledge vs reasoning separately.
5. **Fallback order:** learned fallback rows -> PLE LoRA -> loop adapter ->
   table QAT (selected rows + fallback with STE) only if the first three are
   insufficient. Table QAT is the expensive last resort.

**Selection is saturated at 42%.**  A 30M-token frequency count (82.4M
nonzero rows) and a top-42.2% pick changes the test fallback rate only from
12.27% to 12.13%.  More selection data does not buy coverage at the same row
count; the remaining error is the long tail, and only healing can touch it.

**Why it might work:** Quantizing Looped Transformers shows the loop-entry
adapter is the low-bit failure point and a bf16 adapter recovered 7 of 9
GSM8K points; Meta's loop paper shows loop-specific low-rank adapters improve
quality with loop depth; Inkling uses learned cross-loop message gates. The
caveat remains: looping adds reasoning/long-context, not factual knowledge;
the PLE fallback/LoRA must carry the knowledge recovery.

### Next PLE experiments

1. **Q4_G128 PLE loader for training**: extend `load_ple_rows_gguf` to type
   147 (66-byte rows) and use the mean-filled Q4_G128 table; the one-step gate
   already passes on the Q4_0 table.
2. **PLE projection LoRA + loop adapter**: rank-8/16 LoRA on the PLE key/value
   path, plus the T=2 loop adapter; train with KD to the full-table teacher.
   Start at seq 32-64 with gradient checkpointing; test 512-token memory.
3. **Learned per-head fallback rows**: once the compact table/remap path is in
   the PyTorch proxy, train the 16 fallback rows with the same KD objective.
4. Then combine the compact Q4_G128 42% table + fallback/LoRA/loop and measure
   held-out PPL and the hard screen; target closing the +3.0%.
2. **More selection coverage** (wikitext-103 full train, 60M tokens; then a
   broad fineweb sample) to see the PPL curve at 30/50/70% rows.
3. **Q4_0_G128 / Q3X32 full-model PPL**: 4.125/3.5 bpw codecs, 1-2.5 GB
   savings; this is the safer release lever.
4. **Table-level healing/QAT** only if row pruning is the chosen path; the
   QFN branch-only heal did not work, so this means training the table or its
   projections, not a small adapter.
5. Combine the best PLE (codec or pruned+fallback) with Q6_K body and expert
   tying; target ~16-19 GB.
6. Do not pursue PLE-off or ternary; both are decisively worse.

## Looping and aggressive compression — web crawl 2026-12-05

**Hypothesis:** a trained, correction-specific layer loop can make aggressive
compression viable, because the loop adapter is small, stays high precision,
and corrects recurrent-state errors across passes. The literature supports the
pieces; the combination on Qwen4/ternary/PLE is not published.

### What the looped-model field is doing

- **GLM-5.4 (Z.ai, 2026-11-23):** 78 stored layers; the middle 28 (27-54) run
  twice -> 106 applications per token. Second pass reuses the first pass's
  sparse-attention indices; gated updates and shared attention state. This is
  depth-for-compute, not a parameter reduction
  (locsic.com/thinking/glm54-loop-transformer).
- **Inkling 2 Mini (Thinking Machines, 2026-11-20):** 24 layers; middle 12
  layers run 3x -> 48 applications. Trained with attention residuals: every
  pass starts from the prelude output, and passes 2/3 read the previous pass's
  "message" through a learned gate that starts closed and opens during
  training. 26.4B total / 3.4B active / 5.4B weight activations per token.
  Experts trained in NVFP4, last 4 layers MXFP8; two-thirds of experts pruned
  midtraining, then healed on 1T distilled tokens. Middle-loop position gave
  1.51-1.91x compute-equivalent gain vs 1.24-1.36x for looping the last
  layers. Looping improved reasoning/long-context/no-CoT horizon (16s -> 37s
  at 3 passes) but **not closed-book factual knowledge**
  (thinkingmachines.ai/news/inkling-2-mini).
- **SMELT (arXiv 2609.01343):** MoE, loop the middle 50% twice, residual
  updates scaled by 1/2, narrower hidden + more experts to match FLOPs,
  parameters and KV; 6.8-18% training-FLOP savings. Two loops beat three/four.
- **Foil (arXiv 2609.35751):** flatten experts (fewer expert layers, more
  experts/layer, more passes) and untie attention; at fixed expert parameters
  and compute, lower loss and healthier routing. Looping lets a token reach
  more distinct experts (16 -> 36 with 8 passes).
- **LOOM (arXiv 2610.01153):** plain deep looping destabilizes and routers
  collapse onto the same experts. Stabilize with residual scaling, re-inject
  the input embedding, per-loop routers and a looping residual; scales to
  9-12 loops (700M/1.7B).
- **MELT (arXiv 2605.07721):** shares one KV cache per layer across loops via
  a learned gate, decoupling reasoning depth from memory.
- **RYS (dnhkng):** post-hoc duplication of middle layers, no training; helped
  Qwen2-72B/Llama-3-70B but was mixed/negative on Devstral-24B. Loops are not
  a free win.

### Loop adapters and quantization

- **How to Loop Your Transformer (Meta, arXiv 2610.40325):** loop-specific
  low-rank adapters improve quality, with larger gains as loops increase;
  middle-block looping is better when training FLOPs are constrained; gains
  saturate/reverse with too many loops.
- **Quantizing Looped Transformers (arXiv 2609.30820):** per-channel INT4
  fails mainly at the **non-residual loop-entry adapter**, not the residual
  core. Keeping the adapter in bf16 raised GSM8K exact match 25% -> 32%,
  recovering 7 of the 9 points lost to quantization; accumulating the GPTQ
  Hessian across recurrence recovered bf16-level accuracy. This is direct
  evidence that the loop adapter is the quality-critical, precision-sensitive
  correction.
- **LoopQuant (arXiv 2610.16368):** loop-aware PTQ (cross-loop distribution
  canonicalization, loop-wise precision, task calibration); Ouro-2.6B W4A4
  beats W4A8 baselines, 65.3% memory reduction, 1.7x decode.
- **alesha-pro/Looped-Qwen3.8-Flash-Next:** 70.2M-param T=2 adapter over
  frozen 125B-A6B Qwen3.8-Flash-Next (0.056% of base), 268 MB; reports 85.7%
  LiveCodeBench. The local QFN test on the **ternary** body was neutral
  (T1 15/30 vs T2 16/30, p=1.0), so a public FP8 adapter is not a drop-in for
  a quantized body.

### Expert tying and healing

- **Tying the Loop (arXiv 2606.16825):** sharing expert FFN weights across
  consecutive layers, keeping routers/attention/norm per layer, reduces
  expert memory **almost 2x at virtually no PPL/downstream degradation** in
  OLMoE, Qwen3-MoE and DeepSeek-MoE pretraining. This is the biggest new
  compression lever for Qwen4's 7 GB expert banks (g=2 -> ~3.5 GB).
- **Inkling's pruning + healing:** prune two-thirds of experts, then distill
  from a larger model on 1T tokens; recovered pre-pruning performance. Post-
  hoc tying/pruning needs a healing run, not just a file rewrite.
- **QFN PLE lesson:** PLE is a knowledge/memory table, and branch-only healing
  did not recover 3-bit PLE damage; loops may recover reasoning, but not the
  PLE's n-gram knowledge.

### What this means for Qwen4

- Looping is proven at production scale for MoE (GLM-5.4, Inkling 2 Mini,
  SMELT) and the middle-band 2-3x pattern is consistent. Qwen4's natural arm
  is the middle band (L10-30), T=2 first, T=3 if stable.
- A **small FP16 loop adapter** is the right correction-specific loop: it is
  cheap (tens of MB), and the quantization paper says it is exactly the part
  that must stay high precision.
- The aggressive size path is not "ternary the PLE"; it is **tie experts
  (2x) + Q3/Q4 PLE + Q6 body + a trained loop adapter + healing**. Rough
  target: 3.5 GB experts + 9 GB Q3 PLE + 3 GB body + 0.2 GB adapter ~= 16 GB,
  with Q4 PLE ~18-19 GB. A 13-14 GB target needs Q2 PLE or layer tying and a
  successful healing run; it is research, not a known result.
- **Caveat:** looping adds reasoning/long-context capability, not factual
  knowledge. PLE compression will likely hurt knowledge-heavy tasks more than
  reasoning; evaluate both separately.

### Proposed experiment ladder

1. Local: Qwen4 loop adapter T=2 on the 4-layer slice (wiring only); expert
   tying weight-error simulation on the slice; Q3/Q4 PLE codec benchmark.
2. Cheap pod: full candidate + trained loop adapter T=2 (middle band), paired
   hard screen vs T=1 and flat-adapter controls; keep adapter FP16.
3. Expert tying g=2 on the full candidate + healing/loop adapter; measure
   size and paired quality.
4. Combine tied experts + Q3 PLE + Q6 body + loop adapter; compare to the
   Q4 PLE/untied arm.
5. Only then try Q2 PLE or layer tying; treat them as research arms.
6. Loop count >2 only after T=2 shows signal; use LOOM-style stabilization if
   the recurrence drifts.

## Routes

1. **PLE**: Q4_0 -> Q2_0_G128 / TQ1_0_G128 / 1-bit, row pruning, codebook,
   mixed precision per head. First priority.
2. **Experts**: group size, scale rule (Lloyd/absmean/learned), mixed
   precision by expert importance, expert pruning, low-rank + ternary.
3. **Body/embeddings**: Q8/Q6/Q5/Q4_K, mixed per-layer, embedding/head
   quant or tying.
4. **MTP/vision**: MTP quantize/share; vision stays F16 for now.
5. **Corrections**: branch/LoRA recovery; QAT/KD only with separate approval.
6. **Structured**: expert/layer/width pruning; high risk, later.

## Evaluation

- Fast local: 4-layer slice for codec/container and weight-error tests.
- Full model: PPL/KLD vs FP8 on a fixed corpus, screen 90, confirm 300,
  vision 150, MTP 100; frozen sets in `scion/qwen 4/eval/`.
- B0 anchor: official FP8 reference. Current vLLM/SGLang builds pin
  Transformers before `qwen4_moe`; resolve once (official Qwen4 image on a
  supported short-run card, or Transformers 5.26 on a cheap 48 GB card).
- Size is the GGUF bytes; quality is paired vs B0. Keep raw per-item outputs.

## Resources

- Local: 2x RX 7900 XT 20 GB, 30 GB RAM, 529 GB free disk. 4-layer slice and
  PLE shards 1-10 are local; full source is not.
- Full export/inference: cheapest 48 GB card (A6000/A40/L40) for short
  sessions (~$0.30-0.50 per GPU export); B0 anchor separately.
- Do not keep an idle pod/volume. Re-download the 60.2 GB source when needed
  (it took ~2 min on the gate pod); keep the resulting master/GGUF locally.

## Master artifacts

- **Final ternary GGUF** (24.5 GB): practical master for body/PLE/repack
  experiments; experts are ternary and can be bit-copied.
- **Ternary master** (trits + fp16 scales): enough for repacking/container
  experiments; write it only if repacking becomes frequent.
- **FP8 source**: needed for new ternarization algorithms; do not store
  locally unless full-model algorithm experiments justify the 60 GB.
- **B0 outputs**: keep the 300 raw responses and logs; the FP8 weights are
  reproducible from HF.

## Experiment log

| date | experiment | artifact | size | quality | decision |
|---|---|---|---|---|---|
| 2026-12-05 | baseline full gate | 24.5 GB GGUF | 24.50 GB | MTP 49.5%; text/vision/32k pass | starting point |
| 2026-12-05 | PLE Q4_0 baseline on slice | 14.95 GB GGUF | 11.52 GB table | relF 8.66%, cos 0.99625 | current baseline |
| 2026-12-05 | PLE Q8_0 on slice | sampled | 21.76 GB table | relF 0.55%, cos 0.999985 | quality ceiling, too big |
| 2026-12-05 | PLE TQ1_0_g128 Lloyd | 7.91 GB GGUF | 4.48 GB table | relF 43.31%, cos 0.90133 | likely too lossy; full PPL next |
| 2026-12-05 | PLE TQ1_0_g128 absmean | sampled | 4.48 GB table | relF 51.12%, cos 0.88777 | reject vs Lloyd |
| 2026-12-05 | 4-layer TQ1 PLE export/load | slice-4l-ple-tq1.gguf | 7.91 GB | loads CPU, 26 tok/s; GPU encode 95 s | integration works |

**Reading:** PLE is sensitive. Q4_0 is already 8.7% relative Frobenius
error; ternary is 43% and likely destructive, even though Q4->TQ1 saves
7.0 GB. The next size point should be a 3-bit g128 PLE type (about 8.1 GB) or
a mixed Q4/ternary per-head split, not ternary across the whole table.

**Privacy:** `sky-is-green/scion` and `scion-llama.cpp` are currently
public. Do not push the compression code, this doc, or experimental GGUFs
there. Keep the code local and upload a tarball to any experiment pod. The
existing gate docs are already on the public `scion-test`; decide whether to
make the repo private or clean history before release.

## Immediate next steps

1. **Skip TQ1 PLE** — QFN already priced 2-bit PLE as catastrophic.
2. Local: benchmark **Q4_0_G128** (already supported) and **Q3X32**
   (port from prism fork) on the Qwen4 PLE sample; choose the PLE point.
3. Body: quantize the full GGUF to Q6_K/Q8_0; measure size/PPL vs F16.
4. Full-model gate on a cheap A6000/L40: Q4 PLE + Q6_K body vs Q3 PLE +
   Q6_K body; add corrections only if training is funded.
5. Experts: keep TQ1; do not reopen pruning. Corrections are the quality
   lever, not lower expert bits.
6. Keep the FP8 B0 anchor as a separate decision.
7. Only after a usable GGUF exists, prepare the public release.

## Private-access notes

- Desktop doc is the source of truth for this program.
- Experimental GGUFs/scripts stay local or in the private fork; no public
  release, no public HF repo, no public docs until the frontier is measured.
- The `scion-test` code changes can continue for internal tooling, but the
  compression findings and GGUFs are not public.

## Engine loop port + head-to-head benchmark (2026-12-07)

**Strata is not the Qwen4 runtime.** The 2048-wide/40-layer/256-expert body is
rejected at pack load; Strata's kernels compile the 2560-wide 48-layer
geometry. The loop port therefore went into `scion-llama.cpp`, on
`loop/qwen4-35b` (`48e74e1c1`), with:
`--loop-file loop_adapter.gguf --loop 2` (GGUF built by
`moe/convert_loop_adapter_to_gguf.py`; `loop.info`, workspace/mixer, per-pass
and coda LoRAs). Base `T=1` is the stock graph.

| arm (Q4 full table + fixed 20x512 wikitext) | PPL | HellaSwag 1000 |
|---|---:|---:|
| base | 15.9437 | 69.3% |
| loop T=2 | **14.5263** | **70.3%** (+1.0, McNemar p=0.14) |
| pod branch + router | **10.8035** | **74.3%** |
| pod branch + router + loop T=2 | 10.8094 | 72.3% (**-2.0 vs branch, p=0.009**) |

**Reading:** the loop is real in the engine and helps the uncorrected model,
but it does **not** stack with the correction branch on the full model; it is
PPL-neutral and loses 2 HellaSwag points. Do not ship the loop in this
generalist. Keep the port for other models/work.

### Head-to-head at the same total size

| model | total file | GPU weights | PPL 20x512 | HellaSwag 1000 |
|---|---:|---:|---:|---:|
| ours, full Q4 + pod branch/router | 23.5 GB | 12.9 GB | 10.8035 | 74.3% |
| Unsloth UD-IQ2_XXS (Q4_0 table) | 23.4 GB | 11.88 GB | **8.2660** | **80.3%** |
| ISTA GSQ-RCO IQ3_XXS (Q8 table) | 37.3 GB | 14.03 GB | 8.5429 | **82.9%** |

**This is the real result: the current ternary-expert recipe is not
competitive.** At the same 23.4-23.5 GB total, Unsloth is 2.5 PPL / 6 HS
points ahead and needs 1 GB less VRAM; ISTA IQ3_XXS is 8.6 HS points ahead for
2.1 GB more VRAM and 14 GB more disk. The branch and loop cannot close an
expert-quant gap of this size.

**Unsloth arm choice:** use **UD-IQ2_XXS**. It is the exact total-size match
to ours (23.4 vs 23.5 GB), the GPU-size match to ISTA IQ2_S (11.88 GB), and it
already beats the current model. No need to spend on larger Unsloth quants
until the expert allocation changes. If a 14 GB-VRAM quality reference is
wanted later, UD-IQ2_S is the direct IQ3_XXS comparator.

**Next model work:** replace the uniform ternary experts with a size-matched
learned allocation (ISTA-style RCO or Unsloth dynamic IQ2/IQ3), keep the Q4
G128 PLE table and the correction sidecar, and re-run this exact table. The
current 12.9 GB GPU / 23.5 GB total point is dominated.

### Loop recovery test (negative, 2026-12-07)

A full-table loop fine-tune (800-step budget, evaluated at step 200) was trained
on the compact proxy with the pod branch frozen, initialized from the
compact-loop adapter. It did not recover the gap:

| arm (full Q4 + pod branch/router) | HellaSwag 1000 |
|---|---:|
| branch | 74.3% |
| branch + old compact-mask loop | 72.3% |
| branch + full-table loop (step 200) | 72.5% |
| full-table loop alone | 70.1% (base 69.3%) |

AIME-2025 16k screen: branch 1/16 answers, branch+loop 1/7 at the stop (same
one item), and the loop used 16.3k tokens on an item the branch solved in 2.7k.
No token-efficiency recovery on this set. The loop is real and helps the
uncorrected PPL/HS slightly, but it does not stack with the correction branch
and does not close the expert-quant gap.

## MTP closed: F16 head + n=2 (2026-12-08)

The MTP speed work is finished and the answer is packaging, not training.

The shipped head was the latest official 2026-12-08 head at ~2.5 bpw
(270 MB). Re-exporting the **same official head at F16** (1.72 GB) and
splicing it into the identical IQ2_S/IQ3_XXS Q6 package, fixed 36-token
compiler prompt, 512 completion tokens, greedy:

| head | n | acceptance | mean len | wall |
|---|---:|---:|---:|---:|
| official ~2.5 bpw (shipped) | 3 | 0.465 | 2.39 | 6.13 s |
| **official F16** | **2** | **0.686** | **2.37** | **5.40 s** |
| official F16 | 3 | 0.580 | 2.73 | 5.47 s |
| official Q8_0 | 2 | 0.585 | 2.17 | 5.81 s |

Q8_0 loses ~0.10 acceptance vs F16; the shipped 2.5 bpw loses ~0.22. The MTP
head is strongly quantization-sensitive, so keep it F16. Cost: +1.45 GB VRAM
(15.02 GB GPU, 25.58 GB total with the 10.56 GB table), still below ISTA
IQ3_XXS's 26.09 GB total. Body quality is unchanged (9.2739 PPL / 79.7 HS /
19/30 AIME).

Recursive TTT (FastMTP-style, 642k cached h_nextn rows, 100 steps, 3
teacher-forced rollouts, beta 0.6, 8-bit Adam) improved held-out cache
metrics (depth-1 acc 0.47->0.59, depth-2 0.34->0.54) but did **not** beat the
official head at equal precision: TTT-F16 0.571 (n=2) / 0.558 (n=3) vs
official-F16 0.686 / 0.580. The training branch is closed; the bottleneck was
low-precision packaging of an already strong head.

Draft depth is content-dependent: n=2 wins general text (5.40 vs 5.47 s) and
code (4.74 vs 6.04 s); n=3 is ~8% faster per token on formulaic math. Use n=2
as the default.

Release artifact:
`models-qwen4/qwen4-35b-own-iq2s-iq3xxs-q6-mtp-f16.gguf` (official head F16,
n=2). Head: `qwen4-training/mtp-official-f16.gguf`. 16k-context server
residency 15.3 GB of 20.5 GB.

Code pushed:
- `scion-llama.cpp-qwen4` branch `mtp/qwen4-35b` @ `41be8af16`:
  `llama-perplexity --dump-nextn` (h_nextn rows) plus the `crop_after_nextn`
  logits fix that keeps PPL correct when dumping.
- `scion` `scion-test` @ `6ce3fff`: `mtp_ttt_train.py`, `mtp_state_to_gguf.py`,
  `mtp_quantize_gguf.py`, and `qwen4exp_export.py --mtp-only`.

## Body sweep: expert codec, not body (2026-12-08)

PPL protocol: fixed 20x512 wikitext on `corpora/wikitext2-train.txt`; the
200x512 run of the same file is the low-noise comparison. Same binary/table.

| build | GPU | PPL 20x512 | PPL 200x512 |
|---|---:|---:|---:|
| own uniform IQ2_S/IQ3_XXS, Q6 body | 13.28 | 9.2745 | 8.9543 |
| ISTA IQ2_S main + our table | ~13.4 | 8.9334 | **8.5202** |
| own + 256-chunk imatrix | 13.28 | 9.2572 | not run |
| own + F16 token embd | 13.95 | 9.3265 | not run |
| own + ISTA per-layer pattern | 12.37 | not run | 9.1707 |

- 256-chunk imatrix: neutral (-0.017). Imatrix scale is not the gap.
- F16 token embedding: neutral/worse (+0.05). Token precision is not the gap.
- ISTA's per-layer IQ1/IQ3 pattern costs +0.216 PPL at -0.91 GB on our source;
  it is tuned for their imatrix/codec and does not transfer.
- ISTA uses 10.08 GB routed (2.44 bpw) vs our 10.99 (2.66) and is 0.43 PPL
  better at 200x512. The gap is the expert codec/calibration (GSQ-RCO).

Body is settled. Do not re-open body precision; the next quality lever is the
expert codec. Disk: 168 GB of superseded quant builds removed; F16 source
moved to the empty 256 GB Crucial SSD, work NVMe 192 GB free.

## HF staging upload (2026-12-08)

Uploaded the release candidate to **SkyIsNotGreen/Scion-Qwen4-35B-A3B** at
commit `9165a190b61a72352205c58d666b3361d1fcb06e`:

- `Scion-Qwen4-35B-A3B-IQ2S-IQ3XXS-Q6-MTP-F16.gguf` (15.00 GB)
- `Scion-Qwen4-35B-A3B-PLE-Q4G128.gguf` (10.56 GB)

Old ternary checkpoint removed. Model card, SHA256SUMS, and eval evidence
(wikitext 20/200x512, HS1000, AIME-30 screen, MTP n=2/n=3) are in the repo.
Final-package HS1000: 79.7% (95% CI 77.1-82.1), consistent with the earlier
80.9 within sampling noise.

## Active-expert top-k (2026-12-08)

Qwen4 is top-8/256; the engine can override `qwen4exp.expert_used_count` at
load, so top-k is free in VRAM (compute only):

| k | PPL 200x512 | HS1000 |
|---:|---:|---:|
| 8 | 8.9543 | 79.7 |
| **12** | **8.4371** | **81.3** |
| 16 | 8.4393 | — |
| 20 | — (20x512 9.0445) | — |
| 32 | — (20x512 10.4177) | — |

Top-12/16 is the optimum; beyond 16 the mixture dilutes. Mechanism: more active
experts with smaller router weights average the per-expert quantization noise.
This is the parallel of Inkling's 48 layer applications and the reason the
176B-A6B survives ternary better. Top-12 beats ISTA IQ2_S PPL (8.437 vs 8.520)
at no size cost; the 30-item AIME at top-12 is running. Recommend top-12 as the
quality default; top-8 for speed.
