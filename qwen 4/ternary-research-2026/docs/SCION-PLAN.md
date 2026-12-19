# Qwen4 / Scion master plan

**Status:** active; single authoritative plan. Consolidated 2026-12-12.
**Program:** Qwen4-35B-A4B compression, Loom engine, Strata port, Hive integration.
**Scope:** the released Facet IQ family, the active Scion ternary family, the
Loom runtime, the deferred Strata 35B port, and the separate Hive showcase lane.
**This revision:** replaces the 2026-12-11 plan and absorbs the plan and decision
content of `SCION-EXPERIMENTS.md`, `SCION-CODEC-DESIGN.md`,
`TRELLIS-HADAMARD-PORT.md`, `UPSTREAM-GAP.md`, `STRATA-FACET-PORT.md`,
`VRAM-LEVERS.md`, `COMPUTE-ADAPTIVE.md`, `SHOWCASE-PLAN.md`, and
`HEALTH-PASS.md`. Those files are now appendices: evidence, commands, hashes, and
reference material. They are not competing plans.

**Rule:** one plan. If a number or decision here conflicts with an appendix,
this file wins. When a run lands, update this file first, then the appendix.

---

## TL;DR

- **Facet is shipped and is the product anchor:** 12.85 GB small / 15.00 GB
  quality, 8.6939 / 8.4371 PPL 200x512, 80.7% / 81.3% HellaSwag, 20/30 / 19/30
  AIME-30. The 10.56 GB PLE table stays on host/SSD.
- **Scion S0 and S1 failed the reasoning gate.** S1 (Q2_0-LSQ4 + S0 branch) is
  9.5957 PPL / 8.1855 held-out / 74.0% HS but **0/30 AIME, all 30 capped**, and
  short chat does not stop. Codec-only is 12.9521 / 70.9%.
- **The blocker is the scalar `Q2_0_g128` expert codec, not the correction
  method.** The hybrid (Facet IQ2 body + the same Scion branch) is clean and
  reaches 14/30 AIME with 81.1% HS. A codebook codec preserves generation; the
  scalar Q2_0 codec does not.
- **E5 (done) confirms the codec hypothesis, but not a product:** IQ3_XXS
  codec-only is 19/30 AIME, but on the 100-item panel it is **41/100** vs Facet
  small **50/100** and Facet quality **55/100**. The AIME-30 tie was not a real
  tie. The codec restores reasoning vs Q2_0, but the IQ3 body is not competitive
  at 3-bit. +MoE branch is 16/30 AIME; the branch is a PPL/HS lever, not a
  reasoning lever. The both-branch adapter is unsupported on unified Loom
  (`attn_out` has no hook).
- **E19 is the next local probe:** TTF-style centered ternary GPTQ + ALS +
  ternary adapters on one Qwen4 expert layer. It is local and cheap; if it
  closes most of the Q2_0→IQ3 gap, a full ternary build is a better path than a
  trellis port.
- **E14 follows only if E19 does not settle the path:** EXL3 2.17/3.17 bpw
  reference. It answers "how much upside does a trellis actually buy?" before
  committing weeks to E4.
- **Decision gate:** trellis only if E5 restores termination/reasoning and E14
  shows a real 2-bit or 3-bit upside over Facet. Otherwise stop the pure 2-bit
  line and keep Facet.
- **TTF lead probed (E19, negative):** conversion-only centered ternary GPTQ +
  ALS + ternary adapters does **not** beat Q2_0 on four real Qwen4 experts
  (expert-out 0.649 ALS / 0.690 GPTQ+r16 ternary vs 0.609 Q2_0; IQ3 0.316).
  The released TTF numbers rely on recovery training, not the converter alone;
  E20 is not justified by this probe.
- **Do not** start the 1-bit ladder, productise VQ2 as a standalone type, rebuild
  a 3-bit **IQ3** Scion bridge to duplicate Facet, or block on Strata. A 3-bit
  **trellis** middle point at ~13–14 GB is allowed by E4. The 6 GB target is
  already met on Loom by host-expert streaming + PLE-on-SSD.
- **Loom v1.1.1 is the engine.** `loom-base` is the unified branch, CUDA builds,
  and the 6 GB arm measures 4.28 GB idle / 4.37 GB after decode. Hold the engine
  fixed during codec comparisons.
- **Hive is a separate lane.** The Hive lane reports its six health-pass gaps
  fixed, and the Delegate act already cascades 10/10 at $0. Re-run the health
  pass on the current checkout before shooting. Re-baseline the showcase on
  Facet small + Loom v1.1.1; the old 15.17 GB compact artifact is historical.

---

## 1. Program goal and constraints

**Goal:** make Qwen4-35B-A4B (12 experts/token) as small as possible while
retaining as much of the official FP8 model's intelligence as possible, and
make the result usable on consumer hardware.

**Base shape:** Qwen4-35B-A3B FP8; 40 trunk layers + 1 MTP block; 256 routed
experts; 2048 hidden; 16 attention heads / 2 KV heads; PLE layer 1 (n-gram 3,
8 heads per order, conv 4); 1,048,576 native context. Facet is the released
IQ family; Scion is the ternary + corrections family; Loom is the engine.

| target | meaning | status |
|---|---|---|
| **20 GB** | maximum card; 3-bit class fits comfortably | met by Facet quality 15.00 GB |
| **12 GB** | minimum practical target; 2-bit class | met by Facet small 12.85 GB |
| **6 GB** | desirable; streaming/offload result, not a 6 GB file | met by Loom streaming: 4.28 GB idle / 4.37 GB after |

The headline is **VRAM**, not package size. A 7–10 GB 1-bit-class body running on
a 6 GB card via streaming is the unique result; a "6 GB file" with acceptable
quality is not realistic with the current codecs.

**Constraints:**

- Local box: 2× RX 7900 XT 20 GB (gfx1100), 30 GB host RAM, ~458 GB free on the
  work NVMe. One large model at a time plus the table; two large models plus the
  table exceed RAM in practice.
- Full branch training and EXL3 reference runs may need a CUDA pod. Rotate the
  exposed RunPod key before any pod work. Treat every pod run as a separate
  approval.
- The PLE table is essential (PLE-off PPL 171.28 vs 10.72 with Q4 on 5 chunks)
  and lives on SSD. Do not compress it as a priority.
- Every model claim must run on Loom. Strata is optional and later.

---

## 2. Assets

### 2.1 Repositories and branches

| asset | location / ref | role |
|---|---|---|
| **Loom** (llama.cpp fork) | `sky-is-green/loom-llama.cpp`, `loom-base` (unified, default), `loom-v1.0.1-src` (release), tags `loom-v1.1.1`, `loom-v1.1.0`, `loom-v1.0.1`, `loom-v1.0.0` | The engine. `loom-base` = RDNA3 release engine + Scion containers/adapters/correction hook + PLE-on-SSD. Release `loom-v1.1.1` is published. |
| **Scion** | `sky-is-green/scion`, branch `scion-test` | Exporter, trainer, codec probes, eval sets, branch/loop tools. |
| **Strata** | local `work/strata`, branch `merge/loop-qwen4` pinned to the Scion Qwen4 engine; `main` at `ffa80d731` | Alternative engine; 35B geometry port is deferred. |
| **Hive** | local `work/hivebench`, branch `v0.3-serving-core` | Harness/showcase lane. Separate from model gates. |
| **Prism fork** | `sky-is-green/prism-ml-llama.cpp`, `moe-corr-runtime` (27 commits ahead of Prism `cefef7c`) | Source of tiered KV, `pq2_0m` KV, Hadamard fusions; rebase pending. |
| **QTIP** | local `work/qtip` | Trellis/QTIP reference for E4. |

### 2.2 Models and artifacts

| artifact | size | note |
|---|---:|---|
| `Facet-Qwen4-35B-A4B-small-IQ2_XS-IQ2_S.gguf` | 12.85 GB | released small body; Q6_K body, Q8 MTP |
| `Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_XXS.gguf` | 15.00 GB | released quality body; Q6_K body, F16 MTP |
| `Facet-Qwen4-35B-A4B-table-PLE.gguf` | 10.56 GB | full PLE table, `Q4_0_G128` type 147 |
| `Facet-Qwen4-35B-A4B-mmproj-F16.gguf` | 0.90 GB | full 27-block vision tower |
| `Scion-Qwen4-35B-A4B-PQ2_0-corr.gguf` | 11.55 GB | S0, rejected |
| S1 exports `s1-base.gguf`, `s1-diag.gguf` | 11.55 GB each | S1, rejected; build dir `scion-build-s1-2026-12-11/` |
| `qwen4-training/pod-run/final-branch.pt` | 841 MB | 4,096-step full-model branch |
| `pod-branch-both-adapter.gguf` / `pod-branch-moe-adapter.gguf` | 419 MB / 167 MB | both / MoE-only adapters |
| `pod-router-lora.gguf` | 45 MB | router LoRA |
| `qwen4-training/own-q2k-q3k.imatrix` | 378 MB | expert imatrix |
| `qwen4-training/own-q2k-q3k-exps.npz` | 189 MB | 120 expert `in_sum2` arrays |

Model paths are under `models-qwen4/`; training and branch artifacts under
`qwen4-training/`; build directories under `work/`. Facet package totals:
**24.31 GB small / 26.46 GB quality**, including the table and projector; the
table stays on host/SSD.

### 2.3 Evaluation assets

- `facet-repo/eval/` and `facet-repo/results/2026-12/` — frozen reasoning,
  coding, tools, vision sets and raw campaign cells.
- `work/scion/qwen 4/eval/` — `qwen4-hard-v1` confirm set, vision150, MTP sets.
- `facet-repo/docs/evals.md` — protocols and commands.
- `facet-repo/docs/benchmark-2026-12.md` — Tier A, context, NIAH, serving, MTP.
- `work/qwen4-training/` — imatrix, teacher cache, branch/loop checkpoints.

---

## 3. Measured state

### 3.1 Family anchors

| point | family | body | PPL 200×512 | HS1000 | AIME-30 | status |
|---|---|---|---:|---:|---:|---|
| **Facet quality** | Facet | IQ2_S / IQ3_XXS, 15.00 GB | **8.4371** | **81.3%** | 19/30 | released |
| **Facet small** | Facet | IQ2_XS / IQ2_S, 12.85 GB | **8.6939** (release) / 8.6627 (2026-12 rerun) | 80.7% / 80.3% | 20/30 (release) / 19/30 (32k ext.) | released |
| Hybrid | diagnostic | Facet small + pod both-branch, 0.5×, 13.27 GB | 7.2326 held-out (50ch 7.87) | 81.1% | 14/30 vs 17/30 same-engine | diagnostic only |
| Scion S0 | Scion | Q2_0-Lloyd + branch, 11.55 GB | 10.5326 | 70.9% | 0/30, 30 capped | failed |
| Scion S1 | Scion | Q2_0-LSQ4 + S0 branch, 11.55 GB | 9.5957 / 8.1855 held-out | 74.0% | 0/30, 30 capped | failed |
| S1 codec-only | Scion | Q2_0-LSQ4, no adapter | 12.9521 | 70.9% | — | failed |
| **E5 IQ3 codec-only** | diagnostic | IQ3_XXS, 15.33 GB | pending | pending | **19/30 AIME; 41/100 panel** | codec gate passed; not competitive at 3-bit |
| E5 IQ3 + MoE branch | diagnostic | IQ3_XXS, 15.33 GB | pending | pending | 16/30, 10 caps | branch adds no AIME; not a checkpoint |
| EXL3 2.17 bpw | reference | Qwen4-35B-A3B, 9.5 GiB | 1.798 (in-domain) | — | — | reference only |
| EXL3 3.17 bpw | reference | Qwen4-35B-A3B, 12.7 GiB | 1.533 (in-domain) | — | — | reference only |
| VQ2 probe | codec probe | learned 8-D codebook, 2.208 bpw | expert-output err 0.473 vs IQ2 0.484 | — | — | probe done |

Notes:

- The EXL3 PPL numbers are self-generated in-domain trace, not wikitext; do not
  compare them directly to the Facet/Scion rows. They are A3B (8 routed
  experts); our rows are A4B/top-12. Compare at top-8 or with an explicit
  top-k override.
- Facet small AIME has three runs: 20/30 (release screen), 15/30 (Loom v1.0.1
  re-measure), 17/30 (same-engine baseline). The 5-item spread is sampling noise
  at temp 1.0, n=30. AIME-30 is directional; a 1-item difference is not a win.
- The hybrid is **not** a Scion checkpoint. If it ever ships, it is
  "Facet + Scion correction."

### 3.1b S0 100-item panel (2026-12-13)

The full `qwen4-hard-v1` reasoning set (25 AIME 2025 + 25 HMMT 2024 + 25 HMMT
2025 + 25 MATH500-l5), 16k completion, top-12, Loom v1.1.1, spare card:

| arm | AIME25 | HMMT24 | HMMT25 | MATH500 | total | caps |
|---|---:|---:|---:|---:|---:|---:|
| E5 IQ3 codec-only | 17/25 | 5/25 | 6/25 | 13/25 | **41/100** | 32 |
| Facet small | 16/25 | 8/25 | 14/25 | 12/25 | **50/100** | 31 |
| Facet quality | 17/25 | 7/25 | 17/25 | 14/25 | **55/100** | 32 |

The AIME-30 tie (E5 19/30 vs Facet quality 19/30) did **not** survive the full
panel. E5 is 9 below Facet small and 14 below Facet quality; the gap is mostly
HMMT 2025 (6 vs 14 vs 17). The 2-bit/3-bit gap is only 5 items (50 vs 55), so the
2-bit bar is 50/100 and the 3-bit bar is 55/100. This is the real baseline for
the training run, and the reason AIME-30 is no longer a gate.

### 3.2 Engine and consumer results

| point | engine | result |
|---|---|---|
| Facet small, 6 GB streaming | Loom v1.1.1 | **4.28 GB idle / 4.37 GB after decode** with `-cmoe MOE_EXPERT_CACHE_MIB=0`; answer `4`, stop |
| Facet small, 2 GiB expert cache | Loom v1.1.1 | **8.84 GB**; faster arm |
| 20-chunk PPL, 6 GB config | Loom v1.1.1 | **9.1542**; identical to full-GPU run; quality-neutral |
| 20-chunk PPL | Scion engine | 9.2504 (kernel numerics, not a regression) |
| Facet small 1-chunk PPL | Loom CUDA L4 / 4090 / ROCm | 4.2562 / 4.1303 / 4.2490 |
| 4090 16k text | Loom CUDA | `2+2=4`; 256-token Python generation at 11.9 GiB |
| Facet 16k / 256k f16 / 1M q8 dual | Loom | 12.1 GB / 18.0 GB / 14.3+14.1 GB; 1M q8 prefill 2109 tok/s |
| MTP n=2, 16k | Loom | 147.2 tok/s vs 70.3 without; acceptance 0.667 |

The 6 GB target is a **streaming** result. Do not promise a 6 GB file.

### 3.3 Facet release evidence and open gaps

Facet small, top-12, 2026-12 campaign:

| area | result |
|---|---|
| Tier A | HellaSwag 80.3%, WinoGrande 74.3%, ARC-C 95.05%, ARC-E 96.97%, GSM8K 93.25% (400), IFEval 79.3% strict, HumanEval 75.61%, MBPP 50.5% (200) |
| Reasoning | AIME-30 15/30 strict 16k; 19/30 with capped items extended to 32k |
| Vision | Vision150 131/150 (DocVQA 50/50, ChartQA 48/50, MMMU 33/50) |
| Context | 256k f16 / 512k q8_0 single card; 1M q8_0 two cards (14.3 / 14.1 GB) |
| Serving | 16k single request: 72.9 decode tok/s; MTP n=2 147.2 tok/s at 16k |
| Open | full 300-item/32k confirm, RULER/LongBench, full GSM8K/MBPP, vision rerun, multi-turn retention |

The AIME numbers have the same 30-item noise caveat as §3.1. The full confirm
set is the remaining release-grade gap; do not claim it until it is run.

### 3.4 What the VQ2 probe says

The custom learned codebook (Scion-VQ2) was tested on real Qwen4 experts:

| codec | rate | w gate | w down | expert output |
|---|---:|---:|---:|---:|
| Q2_0-LSQ4 | 2.125 | 0.416 | 0.401 | 0.609 |
| IQ2 (XS gate/up, S down) | 2.396 | 0.322 | 0.264 | 0.484 |
| VQ2 per-projection | 2.208 | 0.324 | 0.308 | 0.484 |
| **VQ2 per-projection + H128** | **2.208** | **0.313** | **0.304** | **0.473** |
| VQ2 per-tensor + H128 | 2.208 | 0.312 | 0.304 | 0.475 |

Verdict: VQ2 is **IQ2-class at a lower rate**, not a decisive win. Per-tensor
codebooks add nothing. It is a useful fallback and a parity baseline, not a
reason by itself to add a new GGUF type.

---

## 4. Settled decisions

These are not open for re-litigation unless a new measurement contradicts them.

| id | decision | evidence |
|---|---|---|
| **PD-1** | **Facet is the released product.** Do not rebuild a 3-bit **IQ3** Scion bridge to duplicate Facet quality: at 15.5–16 GB it would not beat Facet quality at 15.0 GB. A 3-bit **trellis** point at ~13–14 GB is a different option and is allowed by E4. | Facet release; SCION-PLAN 2026-12-11; E14 reference |
| **PD-2** | **The `Q2_0_g128` scalar codec is rejected as the 2-bit base.** S0 (Lloyd) and S1 (LSQ4 + imatrix) both fail reasoning and termination. | S0 10.53/70.9/0/30; S1 9.60/74.0/0/30; codec-only 12.95/70.9 |
| **PD-3** | **The correction method is not rejected, but it is not a reasoning lever.** The same branch on an IQ2 body is clean and improves PPL/HS; E5 codec-only 19/30 vs +branch 16/30 shows the branch adds no AIME. The codec is the blocker. | Hybrid; E5 2026-12-12/13 |
| **PD-4** | **The hybrid is diagnostic only.** It is not a Scion checkpoint and must not be counted as one. If it ships, it ships as "Facet + Scion correction." | Hybrid policy, 2026-12-10 |
| **PD-5** | **The PLE table stays full, Q4, on host/SSD.** It is essential; table bits are not the main quality lever; do not compress it as a priority. | PLE-off 171.28 vs Q4 10.72; Q4/Q8/BF16 all 9.65–9.66 after correction |
| **PD-6** | **Top-12 is the quality default (A4B); top-8 is the A3B speed point.** Per-layer 8/16 is a free PPL/MTP efficiency option, not the quality default. | 8.4371 vs 8.9543; small 8.6939 vs 9.3012; k8-16 8.5844/8.3840, AIME 18/30 |
| **PD-7** | **The 6 GB target is met by Loom streaming, not by a 6 GB file.** Strata is not required for this result. | 4.28/4.37 GB; 20-chunk PPL identical |
| **PD-8** | **Loom is the engine.** `loom-base` is the unified default; `loom-v1.1.1` is the release. Scion and Facet are model families on one engine. | `loom-base`, release `loom-v1.1.1` |
| **PD-9** | **Strata's 35B geometry port is deferred.** 0.2.10 is compiled for 2560/640; Facet is 2048/512. The port is 2–4 weeks of kernel work and is not a gate for the model. | `STRATA-FACET-PORT.md` |
| **PD-10** | **Do not productise VQ2 as a standalone type now.** It is IQ2-class at a lower rate; use it as a parity/fallback baseline in E4. | VQ2 probe 0.473 vs 0.484 |
| **PD-11** | **Hadamard alone is modest; the trellis codebook is the bigger lever.** Folded Facet is a cheap experiment; do not port a full EXL3 container just for the rotation. | H128 3.5% at ternary, 7.5% at 9-level; EXL3 gap is trellis + Hessian |
| **PD-12** | **A full EXL3 GGUF type is a multi-week port.** Do not start it until the reference eval shows a clear win. | `TRELLIS-HADAMARD-PORT.md` |
| **PD-13** | **The 1-bit ladder is blocked until a pure 2-bit Scion codec holds.** Do not build TQ1/Q1 branches on the rejected Q2_0 base. | S1 verdict |
| **PD-14** | **AIME-30 is directional.** Confirm with the 100-item set or the 300-item/32k set before any checkpoint claim. | 20/15/17 spread at n=30 |
| **PD-15** | **Hive is a separate lane.** Its showcase gates do not block model work; the model lane supplies a frozen Facet GGUF + Loom server. | `SHOWCASE-PLAN.md`, `HEALTH-PASS.md` |
| **PD-16** | **E2 is closed by user decision.** No LSQ4-matched branch run for the record; it was already judged not worth the pod. | User decision, 2026-12-12 |
| **PD-17** | **The codec is the reasoning lever; corrections are a PPL/HS add-on.** E5 IQ3 codec-only is 19/30 AIME; the MoE branch is 16/30 (3 items, inside noise). Do not use corrections to rescue AIME. The 100-item panel shows E5 is 41/100 vs Facet quality 55/100; E5 is a diagnostic, not a product. | E5 2026-12-12/13; S0 2026-12-13 |
| **PD-19** | **The 100-item panel is the S0 gate, not AIME-30.** E5 ties Facet quality on AIME-30 (19/30) but loses 41–55 on the full panel; Facet small is 50 and Facet quality 55. The 2-bit bar is 50/100; the 3-bit bar is 55/100. | S0 2026-12-13 |
| **PD-20** | **Scion uses the uncompressed BF16 PLE table on SSD.** Facet's Q4 table remains the compact/release Facet choice. Scion gathers BF16 rows from the sharded table; the 40.96 GB table stays on SSD and is never resident. | User decision, 2026-12-14 |
| **PD-18** | **The Scion training source is the full-precision `Qwen/Qwen4-35B-A3B`, not `-FP8`.** FP8 is a deployment quant that already quantizes the expert/dense linears; it is for deployment/eval/quick probes only. | User decision, 2026-12-13; Qwen model card/config |

**Correction-method details that stay true:** rank-512 branches on the MoE and
attention residual streams, trained in the deployed `g128` format with top-512
KD and a frozen teacher. Router LoRA is deployed; the balance-bias vector is
still not applied by the Qwen4 graph. Do not move the correction inside the
experts (placement rule), do not post-hoc ternarise the branch, and do not use
router-KD as a lever. The v2 tail-conditioned KD terms are a closed negative at
full depth; do not re-open them as a lever. The Scion negative register
(`scion/docs/FAILURES.md`) records those closed negatives.

---

## 5. The open problem

The Scion 2-bit line has a single unanswered question:

> **Is there a pure-Scion 2-bit expert codec that preserves generation and
> reasoning, or is the 2-bit Scion class only viable with an IQ-style codebook
> (which is Facet, not Scion)?**

The measured facts:

- A scalar 4-level codec (`Q2_0_g128`) at 2.125 bpw destroys generation: no
  stop, repetition loops, AIME 0/30 all capped, even with a trained branch.
- A 2-bit IQ codebook (Facet small) generates cleanly and scores 20/30 AIME.
- The same Scion branch on the IQ2 body is clean and reaches 14/30 AIME
  (vs 17/30 same-engine baseline), with better PPL/HS.
- A learned 8-D VQ codebook at 2.208 bpw is IQ2-class on weight/expert-output
  error, not better.
- EXL3 at 2.17 bpw is a true 2-bit point but KLD 0.237, far from the 3-bit
  class; 3.17 bpw matches IQ3_XXS at ~12.7 GiB.

The likely answer is that **the codebook structure, not the bit count, is what
preserves reasoning**. The open question is whether a trellis codebook can be
both small and clean, and whether the gain over IQ2 is worth a new GGUF type.
There are two possible trellis products: a **2-bit point** at ≤12.85 GB that
must beat Facet small, and a **3-bit point** at ~13–14 GB that must beat Facet
small clearly and approach Facet quality at 15.0 GB. The 3-bit trellis point is
not the same as the dismissed 15.5–16 GB IQ3 bridge; it is a potential middle
product.

External evidence widened the option space: TTF converts Qwen3.8-27B and
Flash-Next to ternary and matches FP GSM8K (0.895 / 0.905) with a smaller
HumanEval gap (0.841 / 0.848 vs 0.933 / 0.927). That suggested the ternary
ceiling is not the bit count; conversion and training quality are. **E19 tested
the cheap, conversion-only part on four real Qwen4 experts and is negative:**
expert-out 0.649 (ALS) / 0.690 (GPTQ+r16 ternary) vs 0.609 for Q2_0 and 0.316
for IQ3. The TTF gain, if any, lives in recovery training (E20), not the
converter alone.

---

## 6. Options

| option | what it is | cost | what it answers | recommendation |
|---|---|---|---|---|
| **A. E5 3-bit bridge** | IQ3_XXS experts + existing S0 branch, same body/MTP/PLE; ~15–16 GB | local, 1–2 days | Does a better codec restore generation/reasoning? | **Done: codec-only 19/30 AIME, 41/100 panel; +branch 16/30. Not a product; Facet quality is 55/100 at the same size.** |
| **B. E14 EXL3 reference** | Run existing 2.17/3.17 bpw Qwen4-35B-A3B EXL3 quants on PPL/HS/AIME | local 7900 XT if MoE works, else short CUDA pod; 1–2 days | How much quality does a trellis actually buy? | **Run in parallel with A.** Reference only. |
| **C. E4 trellis codec** | One-layer parity, then a GGUF type + CPU/HIP decode + full model + matched branch; target a 2-bit and/or a 3-bit point | weeks (2–6) | Can a trellis Scion reason, and is the 2-bit or 3-bit point the better product? | **Only after A and B pass the gate.** |
| **D. VQ2 productisation** | New GGUF type for the learned 8-D codebook | weeks | Would an IQ2-class codec at 2.21 bpw be enough? | **Do not start now.** Keep as E4 fallback/parity. |
| **E. Stop the 2-bit line** | Keep Facet as the release; redirect to Facet fold, engine, Hive | zero | — | **Fallback if A or B fails the gate.** |
| **F. TTF-style ternary conversion** | Centered ternary GPTQ + ALS scales + ternary low-rank adapters + KD recovery (residual fold only if exact); Qwen3.8-27B/Flash-Next evidence | local layer probe days; full CUDA conversion weeks | Can a better ternary conversion preserve reasoning at ~1.6 bpw? | **E19 is negative: conversion-only does not beat Q2_0. E20 not justified without a real-activation probe or a funded recovery plan.** |

**Why this order:** E5 and E14 are days, E4 is weeks. E5 tells us whether the
problem is really the codec; E14 tells us whether the trellis ceiling is worth
the port. Running E4 first risks weeks of kernel work on a premise that the
cheap tests can falsify.

---

## 7. Critical path

### Stage 0 — consolidation and hygiene (done)

- This plan; old plan archived at `archive/SCION-PLAN-2026-12-11.md`.
- Freeze the Facet anchors and S0/S1 result logs.
- RunPod key rotated 2026-12-12 (user-confirmed).
- Keep Loom v1.1.1 fixed as the comparison engine.
- Do not run two large models plus the table on the 30 GB host.
- E5 exporter smoke passed: 1 layer F16 body in 5.5 s, 3.75 GB output, 5.8 GB
  peak RSS. The full 40-layer export is ~70 GB, roughly 10–20 min, local.

### Stage 1 — E5 3-bit bridge (P0, local, 1–2 days)

- Build a pure-Scion-body diagnostic with **IQ3_XXS** experts and the existing
  S0 branch as a cross-codec arm. Same Q6_K body, Q5_K token/head, Q8_0 shared,
  F16 MTP, Q4 PLE table.
- Evaluate two arms: **codec-only** (adapter disabled at load) and **+branch**.
- Metrics: PPL 200×512 top-12, held-out wikitext2-test, HS1000, AIME-30, short
  chat (2+2, Fibonacci), MTP acceptance.
- **Gate:** does the branch restore clean termination and AIME > 0? Compare with
  S1 (0/30 all capped) and Facet quality (19/30).
- **Label:** cross-codec diagnostic, **not** a Scion checkpoint. IQ3 is a
  Facet/reference codec, not a Scion codec.

**Result (2026-12-12/13):** codec-only and MoE-only branch both answer 2+2 and
write valid Fibonacci code with clean stops. AIME-30: **codec-only 19/30**
(12 caps, 18 stop); **+MoE branch 16/30** (10 caps, 20 stop); S1 was 0/30 all
capped. The 3-item branch difference is inside the 30-item noise band; the
branch does not add reasoning. **The 100-item panel is the correction:** E5
codec-only **41/100** vs Facet quality **55/100**; the AIME tie did not survive
and the gap is mostly HMMT 2025 (6 vs 17). E5 is a diagnostic, not a product.
The both-branch adapter fails to load on Loom (`blk.0.attn_out.weight` has no
base-tensor anchor); the MoE-only branch is the supported correction arm.
PPL/HS are pending and are the branch's proper axis.

### Stage 1b — E19 TTF-style ternary GPTQ probe (P1, local, days)

- Reimplement the borrowable TTF conversion pieces: centered ternary GPTQ with
  act-order, ALS row/column scales, input-mean centering, and rank-R ternary
  low-rank adapters. Do not copy the PolyForm Noncommercial code into a release;
  reimplement from the method/paper.
- Probe on real Qwen4 experts (layers 0/20, experts 0/7, gate/up/down) with the
  existing VQ2 probe harness. Compare `Q2_0-LSQ4`, IQ3_XXS, and TTF-GPTQ.
- Metrics: weight rel-L2, expert-output rel-L2, gate/up pre-activation error.
- **Gate:** TTF-GPTQ must beat `Q2_0` by a large margin and approach IQ3
  expert-output error at ≤2.2 bpw. If it only ties Q2_0, stop and go to E14.
- **If it wins:** build a full ternary body (`Q2_0`-GPTQ or `TQ1`-GPTQ), attach
  the Scion branch, and evaluate. This may replace E4 as the shortest path to a
  2-bit Scion. E20 (full TTF conversion) only if the probe and full build both
  need the TTF trainer.

**Result (2026-12-13): negative.** Four experts (layers 0/20, experts 0/7),
8k tokens, rank 16:

| codec | gate w | down w | expert out | approx bpw |
|---|---:|---:|---:|---:|
| Q2_0-LSQ4 | 0.405 | 0.393 | **0.609** | 2.125 |
| IQ2 | 0.318 | 0.261 | 0.485 | 2.31 / 2.56 |
| IQ3 | 0.199 | 0.198 | **0.316** | 3.06 |
| TTF ALS ternary | 0.444 | 0.442 | 0.649 | 1.62 |
| TTF GPTQ ternary | 0.511 | 0.460 | 0.709 | 1.62 |
| TTF GPTQ + r16 float | 0.487 | 0.439 | 0.681 | 4.12 |
| TTF GPTQ + r16 ternary | 0.495 | 0.446 | 0.690 | 1.83 |

GPTQ was cross-checked against the TTF reference (`ttf_gptq_ref.py`) and matches
it bit-for-bit on the trits, so this is not an implementation artifact. GPTQ is
worse than plain ALS on all four experts; the adapters do not close the gap.
Conversion-only TTF is not a shortcut to Q2_0, let alone IQ3. E20 is not
justified without a real-activation probe or a funded recovery run.

### Stage 2 — E14 EXL3 reference (conditional after E19; local or short pod, 1–2 days)

- Run the existing Qwen4-35B-A3B EXL3 quants at **2.17** and **3.17 bpw** on the
  same harness: PPL, HS1000, AIME-30.
- Match top-k: EXL3 is A3B (8 experts); our rows are A4B/top-12. Run at top-8 or
  with an explicit top-k override. Note the EXL3 table is 20.8 GB (8-bit-class)
  vs our 10.56 GB Q4; do not attribute all differences to the expert codec.
- **Gate:** 3.17 bpw should be at least Facet quality at matched top-k; 2.17 bpw
  should be within ~1 PPL of Facet small and clearly better than S1 codec-only
  12.95. If not, the trellis upside is weak.
- **Label:** reference only, not a Scion checkpoint.

### Stage 3 — codec decision gate G-Codec (same week)

E5 has already selected the **clean** branch: codec-only 19/30 AIME but
**41/100** on the full panel vs Facet quality **55/100**; +branch 16/30. The
100-item panel is the gate; E5 is a diagnostic, not a product. The remaining
inputs are E19 (closed negative) and E14. Use the following decision tree:

1. **E5 still 0/30 and no stop** → the codec hypothesis is weakened. Do **not**
   start E4. Investigate the correction/body/MTP path or stop the 2-bit line.
   (Not the measured case: E5 is clean.)
2. **E5 clean, E14 2.17 bpw viable** → start E4. The trellis has a real 2-bit
   point and the Scion branch can work with a codebook.
3. **E5 clean, E14 only 3.17 bpw viable** → do not dismiss the 3-bit trellis
   automatically. A 3.17 bpw trellis at ~13–14 GB could beat Facet small
   (12.85 GB) and approach Facet quality (15.00 GB), which is a real middle
   product. Scope E4 for the 3-bit point; keep the pure 2-bit line stopped.
   If the 3-bit point cannot beat Facet small clearly at ≤14 GB, stop.
4. **E5 clean, E14 ambiguous** → run one more cheap probe (VQ2+H128 on the full
   model, or a folded Facet IQ3) before committing to E4.

**E19 is the other input (closed negative).** Conversion-only TTF did not beat
Q2_0 on the four-expert probe, so the TTF shortcut is not on the critical path.
Ignore E20 unless a real-activation probe or a funded recovery plan is
separately approved. The remaining input is E14.

Record the decision in §4 (settled decisions) and in the experiment appendix.

### Stage 4 — E4 trellis (conditional, weeks)

Only if G-Codec selects it.

1. **One-layer parity.** Use the Strata HIP `exl3.cu` and
   `tests/testlib/trellis.py` as references. Match the 16×16 tile trellis,
   codebook, packing, dequant, and linear on one Qwen4 expert layer. Use
   VQ2+H128 as a cheaper baseline for the codec comparison.
2. **GGUF type + CPU decode.** 256 weights per tile, `type_size = 32*K` bytes;
   the layout is 2-D tiled, not `ggml_row_size`-compatible. Add a custom op for
   the per-matrix Hadamards (`suh`/`svh`) rather than separate FWHT nodes.
3. **HIP decode/dot.** Reuse the Strata kernels; keep CPU/GPU bit-identical.
4. **Full-model build.** Same body/MTP/PLE; trellis experts only. Evaluate
   codec-only first.
5. **Codec-matched branch.** Train rank-512 both-branch on the trellis bank
   (one pod run, same KD recipe).
6. **Gates by target:**
   - **2-bit point:** beat Facet small (8.6939 / 80.7% / 20/30) at ≤12.85 GB
     with clean generation. A **size-win** variant also counts: match Facet
     small within ~1% PPL / ~1 HS point at ≤11.8 GB.
   - **3-bit point:** at ~13–14 GB, beat Facet small clearly and be within
     ~0.5 PPL / ~1 HS point of Facet quality (8.4371 / 81.3% / 19/30). A
     13–14 GB point that only matches Facet small is not worth the extra size.
7. **Kill criteria:** no one-layer parity in ~2 weeks; full-model codec-only not
   clearly better than S1; AIME/termination still fails with a codebook; neither
   the 2-bit nor the 3-bit point beats its gate.

### Stage 5 — branch and ladder (conditional)

- **E2 (LSQ4-matched branch):** **closed by user decision (2026-12-12).** It was
  already judged not worth the pod; do not run it for the record.
- **E6 (1-bit ladder):** only after a pure 2-bit Scion checkpoint holds. Then
  TQ1/IQ1/Q1_0 with codec-matched branches, one variable at a time. If the
  winner is a 3-bit trellis, the next research step is the **same trellis at
  2-bit**, not the old TQ1/IQ1 ladder; E6 stays blocked until a 2-bit codec
  preserves reasoning.
- **E3 (H128 fold on Scion):** fold into E4; do not run separately.

### Stage 6 — productisation

- Pick the winning point (Facet small/quality, or a Scion point if it wins).
- Package on Loom v1.1.1: `--ple`, `--spec-type draft-mtp --spec-draft-n-max 2`,
  baked top-12, `-fa on`.
- 12 GB: smallest codec + body/MTP that holds the budget.
- 6 GB: Loom streaming + PLE-on-SSD; Strata optional.
- 20 GB: 3-bit class or a comfortable 2-bit point with long context.
- Re-run the Tier A / NIAH / serving gates on the final artifact.

---

## 8. Parallel workstreams

### 8.1 Facet H128 fold (E7/E8) — P1, local, days

- Build folded Facet small (IQ2_XS/IQ2_S) and quality (IQ2_S/IQ3_XXS) with
  block-128 explicit signs, using the existing `prism.hadamard` path and
  `iq_pack.py`.
- Gate: PPL/HS/AIME vs the released bodies; keep only on a real win. If it ties,
  keep the released body (no metadata complexity).
- Start experts-only; add attention/dense only if experts win.
- This is also a cheap test of the Hadamard path that E4 would use.
- Do not fold Q2_0: `iq_pack.py` refuses it; Q2_0 rows cannot rotate.

### 8.2 Loom engine — P1/P2

- **Hold `loom-v1.1.1` fixed** during the codec experiments. No rebase or
  feature port mid-comparison; bug fixes only.
- **Prism rebase + canary:** rebase `moe-corr-runtime` onto current `prism`
  (`cefef7c`), resolve the Lloyd rule in `ggml-quants.c/h`, run the OLMoE canary
  (13.7365 CPU / 14.4918 GPU, within the known 0.05% build delta). Tooling, not
  a Scion gate.
- **Tiered KV / `pq2_0m`:** evaluate `--kv-vram-cells` on the 7900 XT; it is a
  direct 20 GB long-context and 6 GB streaming lever. After the current model
  decision.
- **Upstream Qwen4/PLE/MTP/QSA fixes:** diff the specific functions; do not
  merge whole files (Scion/Loom/upstream have diverged). Pull only confirmed
  gaps.
- **CUDA/Windows hygiene:** `loom-v1.1.1` CUDA is validated on L4/4090; Windows
  CUDA/ROCm are CI-built, not GPU-tested. Keep that caveat in the release notes.

### 8.3 Strata 35B port — deferred

- Do not start until a winning model exists.
- Scope: new compiled geometry (2048/512), H/FF constants, HIP/CUDA kernels for
  `fused_gr`, `native_ple_postops`, `expert_source`, `native_mmvq`, GDN/QSA,
  shared expert. 13 direct `static_assert`s, 136 hard-coded dimension
  references, 125 files mentioning 2560.
- First build fails at `s2_expert_grouped` (`H == n_embd`), then `fused_gr`
  (`LR/8 - 32 == 8`, `UPC*HC*2 == THREADS`), then QSA head grouping. These are
  new tilings, not constant swaps.
- Estimate 2–4 weeks with logit parity against Loom. High risk. Do not swap the
  arch to `qwen35moe` (the hyper-connection graph would be silently wrong).
- The pack from `iq_pack.py` is reusable; the loader is correct.

### 8.4 Hive showcase — separate lane

- **Status:** the earlier health-pass matrix was green on install, Vulkan,
  Conductor 1.7B, compact Qwen4 direct HIP, and Hive serving. The Hive lane's
  `qwen4-showcase-readiness` branch reports the six gaps fixed (LFM3 KV pricing,
  role content, roster, encoder, Studio/cascade/browser smoke, `qwen4` backend)
  and `hive-py doctor` ready. The matrix itself was not updated; re-run it on
  the current checkout before any shoot. Delegate act: 10 organic tasks, local
  6/10, cascade 10/10, free escalation 4/4, $0.
- **Re-baseline:** the showcase plan still names the old 15.17 GB compact
  Scion artifact. Use **Facet small 12.85 GB + Loom v1.1.1** (or quality 15.00
  GB if the act needs it), same sha across acts. The old artifact is historical.
- **Milestones:** M0 health pass → M1 compact Qwen4 stack → M2 Make → M3 Operate
  → M4 Delegate → M5 Remember → M6 shoot/cut.
- **Honesty rules:** freeze weights/prompts for the shoot; 3 seeds per task;
  show a failure and a fix; same GGUF/sha/engine; held-out tasks.
- The Hive lane owns the roster/Studio/Splinter gaps; the model lane owns the
  `qwen4` backend entry, the compact stack, and the task/incident sandboxes.

### 8.5 Evaluation and data infrastructure

- Keep `qwen4-hard-v1` frozen. The full 300-item/32k confirm and RULER/LongBench
  remain open; do not claim them.
- Generate a mixed-domain imatrix from the F16 body if the existing
  `own-q2k-q3k.imatrix` does not cover the experts.
- Preserve raw per-item outputs for AIME/HS; a single 30-item run cannot gate a
  checkpoint.
- The pod recipe is in `SCION-EXPERIMENTS.md` appendix. The RunPod key was
  rotated 2026-12-12; do not keep an idle pod/volume.

### 8.6 Post-codec levers (reference; not scheduled)

These are measured or researched options that are **not** on the current
critical path. Revisit only after the codec decision, and only if the winning
point needs them.

| lever | evidence | why not now |
|---|---|---|
| **Loop adapter** (T=2, middle band) | Always-on loop is PPL-neutral vs top-12 (8.6708 vs 8.6939) at +25% compute; does not stack with the correction branch (branch 74.3% HS, +loop 72.3%, p=0.009). The uncorrected model improves (15.94 → 14.53). | Gated loop only; the loop is not in the unified Loom engine; no token-efficiency recovery on the hard screen. |
| **Decision head** | 164 KB ridge/Platt on the last prompt-token hidden: AUC 0.860, catches 8/10 errors with 0/20 false rejects; question-only k-controller AUC 0.705 (weak). | Useful for gating/help, not for routing top-8 vs top-12; no codec impact. |
| **Expert tying g=2** | Expert banks are ~85–90% of bytes; tying could save ~3.5 GB. Untested on Qwen4; Qwen3/OLMoE evidence says healing is required. | Needs a healing run and engine expert-index remap; a post-codec size lever. |
| **Q-Strata / GEMQ / TWLA** | Per-block/model-level bit allocation, router fine-tuning, learned asymmetric ternary cells. | Research allocation/quantizer changes; not on the 2-bit codec path. |
| **PLE row pruning / compact table** | 42% rows + mean fallback = ~4.46 GB at +3% PPL; 28% is +11.6%. | Compact-download variant, not the main quality play; the full Q4 table stays for the release. |
| **Tiered KV / `pq2_0m`** | Prism `--kv-vram-cells` (VRAM head + pinned-host tail) and 2-bit KV are direct context/VRAM levers. | Engine work; evaluate after the codec decision. |
| **Vision / MTP precision** | MTP is quantization-sensitive: F16 0.686 vs Q8 0.585; keep F16 for quality, Q8 for the small point. Vision stays F16. | Packaging choice, already settled for Facet. |

### 8.7 TTF-style ternary conversion — probed, negative (E19); E20 not justified

**Source:** `oguzeldereli/ttf-ternary` and `oguzeldereli/ttf-conversion`
(PolyForm Noncommercial 1.0.0). This is a training/conversion pipeline, not a
post-hoc GGUF codec.

**What it does:** trains ternary {-1,0,+1} models without full-precision master
weights; converts pretrained HF models with centered ternary GPTQ, ALS
row/column scales, input-mean centering, optional RMSNorm/residual folding (only
where the architecture has an exact fold), and ternary low-rank adapters; then
recovers with TTF training + KD. The Qwen4-family Flash-Next MoE conversion uses
the centered GPTQ + ALS + rank-16 adapter path, not the residual fold. Released:
Qwen3.8-27B ternary 8.2 GB, GSM8K 0.895 (FP 0.895), HumanEval 0.841 (0.933);
Flash-Next MoE 40.4 GB, GSM8K 0.905 (FP8 0.905), HumanEval 0.848 (0.927).

**Why it is relevant:** the Flash-Next path uses the `qwen4_exp` architecture
(512 experts, gated residual, PLE); Qwen4-35B is the smaller sibling (256
experts, 40 layers). The Q38 converter/trainer is the closest existing code to
Qwen4. The results are evidence that a well-converted ternary model can preserve
math at ~1.6 bpw, which is exactly the Scion thesis; the HumanEval gap is the
code-side caveat.

**What E19 tested (cheap, local):** centered ternary GPTQ, ALS row/column
scales, input-mean centering, and ternary low-rank adapters on four real Qwen4
experts (layers 0/20, experts 0/7), with a calibration/evaluation split. The
GPTQ path was cross-checked against `ttfconv/gptq.py`; our trits match it
bit-for-bit.

**E19 result (2026-12-13): negative.** Expert-out error: Q2_0 0.609, IQ2 0.485,
IQ3 0.316, TTF ALS 0.649, TTF GPTQ 0.709, TTF GPTQ + r16 ternary adapter 0.690
(~1.83 bpw). Conversion-only TTF is worse than Q2_0 at a lower rate and nowhere
near IQ3. GPTQ is worse than plain ALS on all four experts. The released TTF
gains, if any, come from recovery training and real activations, not the
converter alone.

**What not to do now:** a full Qwen4 TTF conversion/recovery (E20). It is
CUDA/Triton-only, needs a pod, Qwen4-35B support is not written, the runtime is
ttf-home rather than Loom, and the code is noncommercial. E19 did not win; do
not start E20 without a real-activation probe or a funded recovery plan.

**Licence:** PolyForm Noncommercial 1.0.0. Do not copy TTF code into an
Apache-2.0 release pipeline without permission; reimplement the method from the
paper or obtain a licence. Model weights keep the base model's licence.

### 8.8 Full Scion training run — draft

The training appendix is [`SCION-TRAINING-PLAN.md`](SCION-TRAINING-PLAN.md). It
proposes our own Apache-2.0 layer-major trainer, a local conversion/pilot/teacher
cache, and a **24–48 GB spot only for the 10–30M-token recovery**. The pod is a
compute accelerator, not a memory requirement: a ternary Qwen4 is ~9.5–11 GB and
fits the spare card; one layer's state is a few GB. The 96 GB H100 / 221 GB host
Q38 envelope is not required.

### 8.9 Quantization vectors (QV) — P2 reference

**Source:** arXiv 2604.03420, *Zero-Shot Quantization via Weight-Space
Arithmetic* (NeurIPS 2026; MIT-licensed code). QV = θ_QAT − θ_FT from a donor
task; patch a receiver with θ + λ·QV; no receiver QAT. Up to 60% relative 3-bit
Top-1 gain across vision/text classifiers; scale matters; the recoverable gain
is a cosine-squared alignment term.

**Why it does not change the plan:**

- QV helps **RTN** 3-bit, not AWQ/GPTQ. Zero-shot QV does not help on top of
  GPTQ; unit-scale patching hurts. Our ternary/codebook codecs are closer to
  GPTQ than to RTN.
- It needs a **donor QAT checkpoint with the same backbone**. Building one for
  Qwen4 is itself a training run, not a zero-cost patch.
- At **2 bits**, vanilla PTQ collapses and even QAT recovers little; a donor QV
  can at best transfer the robustness QAT achieved, so it inherits that
  weakness. It is not a 2-bit rescue.
- Their language results are text encoders/classifiers, not generative LLM
  reasoning; AIME transfer is unproven.

**Possible future:** if the full QAT/recovery run happens, extract QVs from it
and reuse them as a 3-bit robustness patch; E21 is conditional on having a donor
QAT checkpoint and is not queued.

---

## 9. Experiment queue

The queue is authoritative for **what runs next**. As-run commands, hashes, and
logs stay in `SCION-EXPERIMENTS.md`.

| id | experiment | question | gate | cost | status / order |
|---|---|---|---|---|---|
| **E5** | 3-bit bridge | Does a better codec restore reasoning? | clean stop + AIME > 0 | local, 1–2 d | **done; codec-only 19/30 AIME, 41/100 panel; +branch 16/30; not competitive at 3-bit** |
| **E19** | TTF-style ternary GPTQ probe | Can centered GPTQ + ALS scales + ternary adapters beat `Q2_0-LSQ4` on Qwen4 experts? | beat Q2_0 by a large margin; approach IQ3 expert-output error | local, days | **negative: conversion-only does not beat Q2_0; E20 not justified** |
| **E14** | EXL3 2.17/3.17 reference | How much does a trellis buy? | 3.17 ≥ Facet quality; 2.17 within ~1 PPL of Facet small | local/pod, 1–2 d | **next; download 2.17 only if needed** |
| **E7** | Folded Facet IQ2/IQ3 | Does H128 improve the released bodies? | PPL/HS/AIME win at same size | local, days | **next (P1, parallel)** |
| **E4** | Trellis codec for Scion | Can a trellis Scion reason; 2-bit or 3-bit product? | 2-bit: beat Facet small at ≤12.85 GB, or match it within budget at ≤11.8 GB. 3-bit: beat Facet small clearly at ~13–14 GB and approach Facet quality | weeks | conditional on G-Codec |
| **E2** | LSQ4-matched branch | PPL/HS ceiling, not reasoning rescue | beat Facet small at ≤12.85 GB | one pod run | **closed by user decision (not worth the pod)** |
| **E1** | S1 Q2_0-LSQ4 | Does LSQ4 close the codec gap? | below ~9.5 PPL before branch | local | **done; failed reasoning** |
| **E3** | H128 fold on S1 | Small lever on an LSQ4 base | full-model PPL/HS/AIME | local | parked; folded into E4 |
| **E6** | 1-bit ladder | Where is the cliff below 2 bits? | only after a 2-bit codec holds | pod | **blocked** |
| **E8** | Fold scope | Experts-only or attention too? | after E7 wins | local | after E7 |
| **E9** | 6 GB streaming | Does Loom put 12.85 GB on a 6 GB card? | VRAM + PPL/HS + tok/s | local | **done; 4.28/4.37 GB** |
| **E10** | Tiered KV / `pq2_0m` | Usable context on 20/6 GB? | no quality regression | local | after engine rebase |
| **E11** | Prism rebase + canary | Bring ternary/Hadamard/KV work into Prism fork | canary passes | local | tooling; P1 |
| **E12** | Loom rdna-boost port | Which blocks does Scion need? | build + Facet parity | local | **done; `loom-base`** |
| **E13** | Fused H128 + q8_1 | Is the HIP Hadamard path a bottleneck? | perf only | local | after model work |
| **E15** | Upstream Qwen4/PLE/MTP pull | Which upstream fixes are missing? | confirmed gaps only | local | reference; P2 |
| **E16** | 100-item AIME confirm | Is the hybrid AIME regression real? | paired hybrid vs Facet small | local | optional; hybrid side line |
| **E17** | VQ2 learned codebook | Can a learned 8-D codec beat Q2_0 / match IQ2? | beat Q2_0; ≥ IQ2 | local | **probe done; fallback/baseline** |
| **E18** | Facet on Strata | Can Facet use Strata streaming? | load + generation parity | 2–4 w | **blocked on 35B geometry** |
| **E20** | Full Qwen4 TTF conversion | Can a ternary Qwen4 match FP8 math/code? | GSM8K/IFEval within a few points of FP8; HumanEval gap stated | CUDA pod, weeks | **not justified by E19; only with a real-activation probe or funded recovery plan** |

### 9.1 Run card — E5 3-bit bridge

**Question:** with a 3-bit IQ codec, does the Scion correction path restore
generation and reasoning, or is the failure specific to the scalar Q2_0 codec?

**Build:**

1. F16 expert body from the FP8 source (`--experts f16 --body f16 --ple none
   --mtp`).
2. Quantize experts to `IQ3_XXS` with an expert-type map; keep the Q6_K body,
   Q5_K token/head, Q8_0 shared expert, F16 router, F16 MTP. Add the Q4 PLE
   table from the Facet package.
3. Attach the existing S0 branch as a cross-codec adapter. **Engine constraint:**
   the unified Loom engine has the `ffn_moe_out` hook only; the both-branch
   adapter also carries `attn_out`, which has no base-tensor anchor and fails to
   load. Use `pod-branch-moe-adapter.gguf` for E5. The both-branch remains
   available only on the older Scion engine and is not a Loom checkpoint arm.
   Run two arms: MoE-only branch and codec-only. If the branch is unstable, try
   the 0.5× scale before concluding the codec failed.

**Eval:** PPL 200×512 top-12; held-out wikitext2-test; HS1000; AIME-30; short
chat 2+2 and Fibonacci; MTP acceptance at n=2.

**Gate:** the +branch arm stops cleanly and scores AIME > 0. If it is still 0/30
with all 30 capped, the codec hypothesis is weakened; do not start E4.

**Label:** diagnostic, not a Scion checkpoint. IQ3_XXS is a Facet/reference
codec; a 3-bit bridge at ~15–16 GB does not beat Facet quality at 15.0 GB.

### 9.2 Run card — E14 EXL3 reference

**Question:** how much quality does the trellis codec actually buy on Qwen4, and
is the 2-bit point viable?

**Build:** run the existing Qwen4-35B-A3B EXL3 quants at 2.17 and 3.17 bpw on
the same harness. Match top-k (top-8, or an explicit top-12 override). Record
PPL, HS1000, AIME-30, and KLD if available.

**Gate:** 3.17 bpw should be at least Facet quality at matched top-k; 2.17 bpw
should be within ~1 PPL of Facet small and clearly better than S1 codec-only
12.95. If neither holds, the trellis upside is weak.

**Cost:** local 7900 XT if the ExLlamaV3 ROCm path handles MoE; otherwise a
short CUDA pod (one 48 GB card, a few hours). Reference only.

**Caveats:** A3B vs A4B/top-12; EXL3 table is 20.8 GB (8-bit-class) vs our
10.56 GB Q4; do not attribute all differences to the expert codec.

---

## 10. Protocols and budgets

### 10.1 Evaluation protocol

Hold body, token/head, shared expert, MTP, PLE table, sampler, and engine
constant when comparing expert codecs.

| metric | protocol | use |
|---|---|---|
| PPL | 200×512, top-12, plus held-out wikitext2-test | primary smooth metric |
| HellaSwag | 1000, 0-shot raw loglikelihood | task-level check |
| AIME-30 | 25 AIME 2025 + 5 HMMT 2024, thinking high, temp 1.0, 16k cap | directional only |
| AIME-100 / 300-item | 100-item reasoning set / 300-item 32k confirm | checkpoint claims |
| Short chat | 2+2 and Fibonacci, greedy, check stop and validity | generation health |
| MTP | n=2 acceptance and wall time | speed |
| VRAM | idle and after decode, per configuration | consumer target |

**Pre-declared parity budget:** ~1% relative PPL, ~1 HS point inside the 95% CI,
and AIME directional (100-item confirm for a claim). A size win must be at least
~1 GB smaller at that parity. Do not use PPL alone to find the cliff; hard tasks
first. Do not compare across different body/MTP/PLE/engine settings.

### 10.2 Checkpoint rules

- A Scion checkpoint is a self-contained Scion file: Scion base codec, Scion
  correction trained on that codec, its own eval, its own hash.
- A branch trained on one codec and applied to another is a **cross-codec
  diagnostic**, not a checkpoint.
- Facet checkpoints stay in the Facet family; do not relabel them as Scion.
- The hybrid is a diagnostic side line. If it ever ships, it ships as
  "Facet + Scion correction," not as Scion.
- EXL3 and other reference families are not Scion checkpoints.

### 10.3 Budget and stop rules

- Local first. Pod only for full branch training or the EXL3 reference if the
  local ROCm path fails. One pod run at a time; terminate after the run; rotate
  the key.
- Estimated pod costs: E14 a few hours on a 48 GB card (~$5–20); E4 branch
  training one run after the codec holds. E2 is closed.
- **Stop rules:** if E5 fails and E14 shows no upside, stop the pure 2-bit line
  and keep Facet. If E4 misses the one-layer parity or full-model gate, stop.
  Do not spend on a 3-bit IQ3 bridge that duplicates Facet; a 3-bit trellis
  middle point is allowed only if it beats Facet small clearly.

---

## 11. Open decisions

1. **Codec path after E5/E19/E14.** Recommended: if E19 wins, build a full
   ternary Scion; otherwise trellis only if E14 shows a real 2-bit or 3-bit
   upside; otherwise stop the 2-bit line.
2. **E2 for the record.** Closed: no. It is not worth a pod run.
3. **3-bit Scion product.** Recommended: no for the **IQ3 bridge** at 15.5–16
   GB; it does not beat Facet quality at 15.0 GB. A **3-bit trellis** middle
   point at ~13–14 GB is allowed by E4 and must beat Facet small clearly to
   justify the extra size.
4. **VQ2 standalone type.** Recommended: no; keep as E4 fallback/parity.
5. **Hadamard runtime kernel.** Fold Facet first; fund a HIP runtime kernel only
   if E7 wins and E4 needs it.
6. **Strata timing.** Recommended: after a winning model, not before.
7. **Hive showcase artifact.** Recommended: Facet small + Loom v1.1.1; quality
   only if an act needs it.
8. **Confirm-set funding.** The 100-item/300-item reasoning confirm is the
   remaining gate for any public Scion claim.
9. **Tiered KV.** Evaluate after the codec decision; it is a context/VRAM lever,
   not a codec lever.
10. **TTF route / licence.** E19 is negative for conversion-only; do not start
    E20 without a real-activation probe or a funded recovery plan. A full
    conversion still needs a CUDA pod and a PolyForm Noncommercial licence
    review. Do not copy TTF code into an Apache-2.0 release without permission.

---

## 12. Milestones

| id | milestone | exit | estimate |
|---|---|---|---|
| M0 | Consolidation | this plan; old plan archived; anchors frozen | done |
| M1 | E5 result | 3-bit bridge arms measured; reasoning/termination verdict | **done: codec-only 19/30 AIME, 41/100 panel; +branch 16/30; not competitive at 3-bit** |
| M1b | E19 result | TTF-style GPTQ probe vs Q2_0/IQ3 on real experts | **done: negative; conversion-only does not beat Q2_0** |
| M2 | E14 result | EXL3 2.17/3.17 reference measured | after E19, 1–2 days |
| M3 | G-Codec decision | ternary build vs trellis vs stop recorded | after M1b/M2 |
| M4 | E7 result | folded Facet gate | 2–3 days (parallel) |
| M5 | E4 one-layer parity | trellis decode matches reference | 1–2 weeks (conditional) |
| M6 | E4 full model + branch | codec-only and matched-branch gates | 2–4 weeks (conditional) |
| M7 | Productisation | final artifact on Loom; Tier A/context/serving | after M6 or stop |
| M8 | Strata port | 35B geometry + logit parity | 2–4 weeks (optional edge) |
| M9 | Hive shoot | Hive milestone ladder M0–M6 | separate lane |

The calendar is deliberately short for M1–M4; the expensive path is gated on
their results.

---

## 13. Risks and stop conditions

- **Trellis port risk:** 2-D tiled layout is not a standard GGML block; CPU/GPU
  parity and Qwen4 MoE/PLE/MTP integration are the hard parts. Mitigation:
  one-layer parity first; use `tests/testlib/trellis.py` and Strata `exl3.cu`;
  keep VQ2+H128 as a cheaper baseline.
- **E5 confound:** the branch is S0-trained on Q2_0, so the E5 arm is
  cross-codec. Use codec-only and +branch arms; do not call it a Scion
  checkpoint. The hybrid is the precedent that cross-codec transfer can work.
  E5 shows codec-only is the reasoning arm; do not treat the branch as the gate.
- **AIME noise:** 30 items cannot gate a checkpoint. A 1-item difference is not
  a win; use the 100-item confirm for claims.
- **Host RAM:** 30 GB cannot hold two large models plus the 10.56 GB table. Run
  one large model at a time; use the pod for parallel training.
- **Engine drift:** do not rebase Loom or port Strata during codec comparisons;
  hold `loom-v1.1.1`.
- **Doc drift:** update this plan, not a new file. If a result contradicts a
  settled decision, record the contradiction and the new evidence before
  changing the decision.
- **Security:** the RunPod key was rotated 2026-12-12. Do not commit private
  GGUFs, branch weights, or eval data to public repos.

---

## 14. Artifact registry and doc map

### 14.1 Repos and refs

| item | ref |
|---|---|
| Loom unified | `loom-base` @ `344566c32` (local); release `loom-v1.1.1` (tag `dfa4c3a4f`) |
| Loom release source | `loom-v1.0.1-src` @ `525dbc73f` |
| Loom CUDA fix | `e675c0387` (default MWR fusion off) |
| Scion | `scion-test` @ `de330f6` (local; plus LSQ4 trainer changes) |
| Strata | `merge/loop-qwen4` @ `8cac008d3`; `main` @ `ffa80d731` |
| Hive | `v0.3-serving-core` @ `f1a8f32` |
| Prism fork | `moe-corr-runtime` (27 commits ahead of `prism` `cefef7c`) |

### 14.2 Key artifacts

- Facet: `models-qwen4/Facet-Qwen4-35B-A4B-{small,quality,table-PLE,mmproj-F16}.gguf`.
- S0: `work/scion-build-2026-12-10/`.
- S1: `work/scion-build-s1-2026-12-11/`.
- Branch/loop: `work/qwen4-training/pod-run/`, `loop-on-pod-300/`,
  `loop-fulltable-800/`.
- Eval logs: `eval-branch-all.log`, `eval-aime-all.log`,
  `aime30-scion-branch.jsonl`, `control-*`, `heldout-ppl-*`, `gen-*`.
- E5: `work/e5-2026-12-12/e5-iq3-body-ple.gguf` (15.33 GB),
  `logs/aime30-codec.jsonl` (19/30), `logs/aime10-branchmoe-screen.jsonl`
  (16/30), `RUNBOOK.md`, `eval-freeze/`, hashes in `logs/*.sha256`.
- E19: `work/e19-2026-12-13/scion-ttf-probe-full.json` (4-expert means),
  `README.md`, `scion_ttf_probe.py`, `ttf_gptq_ref.py`.
- VQ2 probe: `work/scion/qwen 3.8/moe/scion_vq2_probe.py`,
  `scion-vq2-probe.json`.
- Hadamard probe: `qwen4_hadamard_probe.py`, `qwen4-hadamard-probe*.json`.
- Public package: `facet-repo/`; HF `SkyIsNotGreen/Facet-Qwen4-35B-A4B`.

### 14.3 Doc map

| doc | role | absorbed into (master-plan section) | status |
|---|---|---|---|
| `SCION-PLAN.md` | **this plan** | all | authoritative |
| `SCION-TRAINING-PLAN.md` | full-training appendix: local/pod split, stages, gates, budget | §8.8 | draft |
| `SCION-EXPERIMENTS.md` | run log appendix: builds, commands, hashes, as-run records | §9 queue, §10 protocols | appendix |
| `SCION-CODEC-DESIGN.md` | codec design appendix: Q2_0 failure, VQ2 probe, integration | §3.4, §5, §6, §9 E17 | appendix |
| `TRELLIS-HADAMARD-PORT.md` | EXL3/QTIP/Hadamard reference | §5, §7 Stage 4, §9 E14 | appendix |
| `UPSTREAM-GAP.md` | Loom/Prism/upstream gap reference | §8.2, §9 E11/E15 | appendix |
| `STRATA-FACET-PORT.md` | 35B geometry port scope | §8.3, §9 E18 | appendix |
| `VRAM-LEVERS.md` | lever board and prior evidence | §8.6 | reference |
| `COMPUTE-ADAPTIVE.md` | top-k/loop/decision-head reference | §8.6 | reference |
| `SHOWCASE-PLAN.md` | Hive demo/movie plan | §8.4 | separate lane |
| `HEALTH-PASS.md` | Hive × Qwen4 recon matrix | §8.4 | separate lane |
| `qwen4-compression-handoff.md` | program history through the Facet release | §2 context, §3 anchors | history |
| `facet-repo/README.md` | public Facet package | §2.3, §3.3 | public |
| external: `ttf-ternary` / `ttf-conversion` | ternary training/conversion reference (Qwen3.8 / Flash-Next; PolyForm Noncommercial) | §8.7, E19/E20 | external; E19 negative |
| external: arXiv 2604.03420 | QV / weight-space quantization-robustness transfer (MIT code) | §8.9 | external; P2 reference |
| `archive/SCION-PLAN-2026-12-11.md` | previous plan snapshot | history | archive |

### 14.4 How to update this plan

1. When a run finishes, update §3 (measured state), §9 (queue status), and §12
   (milestones) here first.
2. Put the exact command, hash, log path, and per-item result in
   `SCION-EXPERIMENTS.md`; do not duplicate it here.
3. If a decision changes, add the new evidence and date to §4 or §11. Do not
   silently overwrite a settled decision.
4. If the program direction changes, edit this file; do not create another plan
   document.

### 14.5 Known doc drift (fix when the owning file is next touched)

- ~~`scion/README.md` still says Qwen4 is "planning frozen; not executed".~~
  Fixed 2026-12-19 (S1-071): root README row now points here. The local
  `qwen 4/README.md` prep section below the results banner remains a
  2026-12-04 snapshot, kept as history.
- The public `facet-repo` README and HF card pin Loom v1.0.1. Loom v1.1.1 is
  the unified engine for new work. Do not change public release docs without a
  release decision; record the version in the plan.
- `SHOWCASE-PLAN.md` names the old 15.17 GB compact Scion artifact. The plan
  re-baselines the shoot on Facet small 12.85 GB + Loom v1.1.1.
- `HEALTH-PASS.md` still shows the pre-fix matrix. The Hive lane reports the
  six gaps fixed; re-run the matrix before shooting.
- The old `archive/SCION-PLAN-2026-12-11.md` is frozen. Do not edit it.
