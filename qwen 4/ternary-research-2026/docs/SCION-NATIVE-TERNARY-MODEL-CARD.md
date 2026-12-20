---
library_name: llama.cpp
model_name: Scion-Native-Ternary-Qwen4-35B-A3B
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
language:
- en
pipeline_tag: text-generation
tags:
- ternary
- 2-bit
- tq1_0_g128
- ptq1_0
- gguf
- llama-cpp
- moe
- qwen4
- quantized
- scion
- research
- 1.585bpw
---

> **Full research package:**
> https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026
> (write-up, logs, code, runtime patch; data/checkpoints in the dataset repo linked below).

> **Container names.** The expert container is **`TQ1_0_g128`** (legacy alias
> `PTQ1_0`): Scion's `TQ1_0` base-3 packing at group size 128, GGUF type 143,
> 28 bytes per 128 values. It is not upstream `TQ1_0` (type 34, g256, 54 bytes
> per 256 values). Filenames carry `TQ1_0-g128` so the Hub's filename-derived
> quant chip reads **`TQ1_0`**; the actual container is `TQ1_0_g128`.
> See [`CONTAINER-NAMES.md`](https://github.com/sky-is-green/scion/blob/scion-test/docs/CONTAINER-NAMES.md).

> **Research artifacts (2026-12), not releases.** The research artifacts of
> a post-hoc ternarization study on Qwen4-35B-A3B: the two best recovery
> endpoints (distill-b10, mixed-a05) plus the final residual-correction
> experiment model (r64, g3432). Chat and
> arithmetic screens are perfect; hard reasoning fails (MATH500 screen
> ≤2/6, AIME/HMMT 0/3). The study's conclusion is that post-hoc
> ternarization of a non-ternary MoE plateaus — see
> [Limitations](#limitations) and the
> [research write-up](https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026).
> They require the Loom
> [`scion-native-ternary`](https://github.com/sky-is-green/loom-llama.cpp/tree/scion-native-ternary)
> runtime and a separate Facet PLE table. Stock llama.cpp cannot load them.

<p align="center">
  <a href="https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026"><b>GitHub: full research package</b></a> &nbsp;|&nbsp;
  <a href="https://github.com/sky-is-green/loom-llama.cpp/tree/scion-native-ternary"><b>Loom runtime (scion-native-ternary branch)</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/datasets/SkyIsNotGreen/scion-qwen4-ternary-data"><b>Dataset: screens, corpora, checkpoints</b></a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/SkyIsNotGreen/scion-qwen4-ternary-native/discussions"><b>Discussions</b></a>
</p>

# Scion-Native-Ternary-Qwen4-35B-A3B: post-hoc ternary experts in a native Loom format

Native-format GGUFs from post-hoc ternarization of Qwen4-35B-A3B:
centered GPTQ ternary experts (base-3 packing, 1.585 bpw payload) with
the rank-1 fold kept separate and exact in the graph, plus two different
recovery trainings on top — end-to-end distillation (distill-b10) and
all-layer reasoning adapters at α=0.5 (mixed-a05).

> **12.96 / 14.76 GB** | **1.585 bpw expert payload** | **chat stop
> 24/24 (distill-b10)** | **arithmetic 12/12** | **MATH500 screen
> 0–2/6 correct** | **hard reasoning: fails**

The research question was whether calibration-scale recovery (adapters,
distillation, precision upgrades) around frozen ternary codes can restore
hard reasoning in an MoE that was not trained ternary. The measured
answer is no: every remedy plateaus, the failure localizes to early/mid
ternary expert error (verbatim loops from 1–5% into a trace), and the
credible path is ternary training from the beginning. These files exist
so the result can be checked without redoing the conversion.

## Contents

- [Highlights](#highlights)
- [Files](#files)
- [Quickstart](#quickstart)
- [Performance](#performance)
- [Model Overview](#model-overview)
- [Weight Representation](#weight-representation)
- [Best Practices](#best-practices)
- [Benchmarks](#benchmarks)
- [Limitations](#limitations)
- [Citation](#citation)
- [License and Attribution](#license-and-attribution)

## Highlights

- **Native format, exact fold.** Expert banks are `TQ1_0_g128` ternary blocks
  (row scale in block `d`) with graph-side column pre-scale and a
  separate rank-1 fold epilogue. Merged re-quantization of codes+fold
  (merged `PTQ1_0` export, INT4/INT8, 9-level) was measured and rejected: it
  destroys the model (Loom PPL 9.4–9.6 vs ~5.0 PyTorch).
- **Centered conversion at 32k calibration is the sweet spot.** Wikitext
  PPL 4.989 (vs 6.041 at 8k; 64k worse), base arithmetic 19/20.
- **Termination is solved; reasoning is not.** EOS recovery + distillation
  give perfect chat screens (24/24 held-out stops, 12/12 arithmetic) on
  distill-b10, while hard items still loop or wander to the token cap.
- **Two recovery endpoints included.** distill-b10 (scales/norms/attention
  LoRA distillation, codes frozen) is the chat/arithmetic endpoint;
  mixed-a05 (all-layer adapters, α=0.5, mixed reasoning+wikitext corpus)
  is the best MATH500 screen at 2/6.
- **Custom runtime required.** These files load only in Loom's
  `scion-native-ternary` branch (native MoE graph + TQ1_0_g128/TQ9_0 GPU
  vec-dot kernels; decode 20.9 vs 5.7 tok/s CPU measured) with the Facet
  PLE table attached via `--ple`.

## Files

| file | size | contents |
| :--- | ---: | :--- |
| `scion-native-40l-distill-b10-TQ1_0-g128.gguf` | 12.96 GB | ternary base + EOS adapters + end-to-end distillation (blend 1.0). Best chat/arithmetic screens. |
| `scion-native-40l-mixed-a05-TQ1_0-g128.gguf` | 14.76 GB | ternary base + all-layer reasoning adapters (α=0.5, mixed corpus). Best MATH500 screen (2/6). |
| `scion-native-40l-resid-r64-g3432.gguf` | 13.01 GB | ternary base + rank-64 residual-stream branches (attn out_proj + MoE block output, 80 f16 pairs) + 40 trained routers, output-KD to step 3,432. Documents the closed post-hoc line: held-out KL improves, behavior does not. |
| `SHA256SUMS.txt` | — | hashes for the three model files |

All files need the Facet PLE table (10.56 GB host shard, separate repo:
`SkyIsNotGreen/Facet-Qwen4-35B-A4B`, file
`Facet-Qwen4-35B-A4B-table-PLE.gguf`) loaded with `--ple`.

Download a model file and verify it:

```bash
hf download SkyIsNotGreen/scion-qwen4-ternary-native \
  --include 'scion-native-40l-distill-b10-TQ1_0-g128.gguf' \
  --include 'SHA256SUMS.txt' --local-dir .
sha256sum -c --ignore-missing SHA256SUMS.txt   # verifies whichever of the two you downloaded
```

Swap `distill-b10` for `mixed-a05` for the adapter variant, or for
`scion-native-40l-resid-r64-g3432.gguf` for the residual-correction
experiment model.

## Quickstart

### Step 1 - build the runtime

Clone [`loom-llama.cpp`](https://github.com/sky-is-green/loom-llama.cpp)
branch **`scion-native-ternary`** and build HIP (ROCm) or CUDA per that
repo. Stock llama.cpp and the HF GGUF viewer cannot load these files
(custom `qwen4exp` arch, TQ1_0_g128 expert banks, fold epilogue graph).

### Step 2 - get the weights and the PLE table

```bash
hf download SkyIsNotGreen/scion-qwen4-ternary-native \
  --include 'scion-native-40l-distill-b10-TQ1_0-g128.gguf' --local-dir .
hf download SkyIsNotGreen/Facet-Qwen4-35B-A4B \
  --include 'Facet-Qwen4-35B-A4B-table-PLE.gguf' --local-dir .
```

### Step 3 - run

```bash
HIP_VISIBLE_DEVICES=1 llama-server \
  -m scion-native-40l-distill-b10-TQ1_0-g128.gguf \
  --ple Facet-Qwen4-35B-A4B-table-PLE.gguf \
  -c 49152 -ngl 99 -fa on --jinja --host 127.0.0.1 --port 1241
```

`expert_used_count=8` is baked into the file metadata. Do not raise it:
held-out chat stops drop from 24/24 at top-8 to 20/24 at top-12 and
16/24 at top-16 (the experts were calibrated at top-8).

## Performance

One RX 7900 XT (20 GB), Loom `scion-native-ternary` build. Greedy screens
unless noted; full outputs are in the
[dataset repo](https://huggingface.co/datasets/SkyIsNotGreen/scion-qwen4-ternary-data).

| screen | distill-b10 | mixed-a05 | resid-r64-g3432 |
| :--- | ---: | ---: | ---: |
| smoke chat (6) | 6/6 stop | 5/6 stop | 6/6 stop |
| held-out chat stops (24) | 24/24 | 23/24 | 24/24 |
| held-out arithmetic (12) | 12/12 | 11/12 | — |
| MATH500 screen (6, greedy @4096) | 0/6 correct | 2/6 correct | 1/6 correct (2/6 stop) |
| hard AIME/HMMT (@8192, greedy) | 0/3 | 0/3 | 0/3 |

- **Residual-correction model (r64, g3432):** rank-64 zero-init
  branches on attention out_proj and MoE block output + fp32 router
  deltas, trained with CE + KL(top-64 teacher) on the mixed corpus
  (97.5k tokens) + hard2 traces (73k train tokens) to global step 3,432.
  Held-out: mixed CE 0.2450 / KL 0.1553; hard2 CE 0.3286 / KL 0.2715
  (best hard2 KL 0.2623 at step 2,288). The likelihood gain did not
  transfer to hard reasoning (negative #9 in the research write-up);
  the model is included so the negative can be re-run in Loom.
- **Decode speed:** 20.9 tok/s on GPU vs 5.7 tok/s CPU fallback (native
  TQ1_0_g128 vec-dot kernels), same top tokens as CPU.
- **Bit-parity:** Loom logprobs match the PyTorch reference to ~0.01–0.1;
  the packed format round-trips exactly.
- **Perplexity:** centered ternary base wikitext PPL 4.989 in PyTorch
  (32k calibration). On the Loom fixed-slice harness the distilled file
  measures 7.99 against Facet small's 5.37 on the same harness — the
  harnesses differ, so compare within a harness only.

## Model Overview

- **Base:** Qwen4-35B-A3B (35B MoE, 3B active, 40 layers), BF16 source.
- **Conversion:** per-expert centered GPTQ ternarization on real
  activations (32k calibration tokens), base-3 packing (5 trits/byte).
- **Recovery on top of the frozen codes:** (a) rank-16 EOS adapters
  trained on true answer endings; (b) either end-to-end distillation
  (scales + RMSNorm gains + attention LoRA, KL to BF16 top-64, WiSE
  blend 1.0) or all-layer reasoning adapters at α=0.5.
- **Research status:** paused. Post-hoc ternarization plateaued at chat
  quality; the scoped continuation is STE trit-unfreezing (10–30M tokens)
  or ternary training from scratch — lab-level budgets, see the GitHub
  write-up.

## Weight Representation

- **Architecture string:** `qwen4exp`; `qwen4exp.expert_used_count = 8`
  in metadata.
- **Expert banks:** `TQ1_0_g128` blocks (ggml type 143; legacy alias `PTQ1_0`) —
  TQ1_0 base-3 ternary codes at group size 128 with the row scale stored in the
  block (28 B per 128 values). Group payload is 1.585 bpw.
- **Fold:** the rank-1 centering fold is **not** merged into the codes.
  Column pre-scale and the fold epilogue run in the graph as separate
  F32 side tensors, exactly as trained. An I32 index map per projection
  selects the valid expert rows.
- **Non-expert tensors:** body/head/norms stored F16/F32 as exported from
  the BF16 source.
- **Adapters:** rank-16 epilogue tensors are embedded in the files
  (layer-39 EOS recovery in the distill lineage; all-layer in mixed-a05),
  not external LoRA files.
- **TQ9_0 (type 144)** 9-level merged ternary exists in the runtime but
  is not used in these files: measured upgrades from merged
  re-quantization were consistently worse than the exact TQ1_0_g128+fold form.

## Best Practices

- Use the baked-in top-8 routing. Wider routing degrades termination
  (see Quickstart).
- For evaluation, the frozen panel protocol is temperature 1.0, top-p
  0.95, top-k 20, thinking on, 16384-token cap. Repetition/presence
  penalties break verbatim loops but produce wandering text, not answers
  — they are not a fix.
- Expect reliable short chat and arithmetic (per the screens above) and
  failure on multi-step hard reasoning: early verbatim repetition loops
  starting 1–5% into the trace.

## Benchmarks

Screens are greedy and small by design (gates, not leaderboards); the
frozen 100-item panel bars are Facet small 50/100 and Facet quality
55/100. Partial panel runs on pre-release variants (0/56, MATH500 subset
0/7) were stopped at pause and are preserved in the dataset repo; the
screens above already establish the ceiling for these two files, so the
100-item panel was not completed on them.

| artifact | wikitext PPL | arithmetic | chat stop | MATH500 screen | hard @8192 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| centered ternary base (PyTorch) | 4.989 | 19/20 | 0/8 free-run | — | loops |
| + EOS recovery | 5.008 | 11/20 raw | 8/8 free-run | 1/6 | 0/3 |
| mixed-a05 (this repo) | ~5.3 | 11/12 | 23/24 | 2/6 | 0/3 |
| distill-b10 (this repo) | 7.99 (Loom harness) | 12/12 | 24/24 | 0/6 | 0/3 |

## Limitations

- **Hard reasoning fails.** AIME/HMMT 0/3 at 8192 tokens across every
  variant tried (adapters, distillation, blending, FP16-early layers,
  INT4/INT8/9-level upgrades). Failures are verbatim repetition loops
  with onset at 1–5% of the trace, traced to early/mid-layer ternary
  expert error amplified by the fold approximation.
- **Post-hoc ceiling.** Eight measured remedies around frozen ternary
  codes plateau at the same point. Restoring single early layers to BF16
  in PyTorch breaks the loops, but no deployable precision restoration
  reproduced correct hard answers in Loom.
- **Custom runtime + extra shard required:** Loom `scion-native-ternary`
  branch and the 10.56 GB Facet PLE table.
- **Size:** 12.96–14.76 GB, above the 12.85 GB Facet-small point these
  were compared against.
- Not evaluated: the frozen 100-item panel to completion on these exact
  files, general capability suites, or long-context behavior.

## Citation

```
Scion native ternary Qwen4-35B-A3B (research artifacts), SkyIsNotGreen, 2026.
Code, logs and write-up: https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026
Data and checkpoints: https://huggingface.co/datasets/SkyIsNotGreen/scion-qwen4-ternary-data
Runtime: https://github.com/sky-is-green/loom-llama.cpp/tree/scion-native-ternary
```

## License and Attribution

Apache-2.0. Base model Qwen4-35B-A3B is Apache-2.0 (Alibaba); these
files are derivative quantized artifacts of it. The PLE table loaded at
runtime belongs to the Facet project (Apache-2.0,
`SkyIsNotGreen/Facet-Qwen4-35B-A4B`) and is not redistributed here.
