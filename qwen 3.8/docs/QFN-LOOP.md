# QFN loop adapter — closed research record

**Status:** closed 2026-12-04. Research only. This is **not** part of the
Scion-FlashNext-176B-A6B release, and it is not a claim about the 35B.

**Result:** the public QFN loop adapter is **neutral** on the ternary body.
T=1 scored 15/30 and T=2 scored 16/30 on the frozen subset-30 screen
(McNemar exact p=1.0). T=2 used fewer tokens and removed truncations, but was
slower per token. No trained QFN loop adapter exists; no QFN training was run.

## What was tested

| | |
|---|---|
| body | `Scion-FlashNext-176B-A6B-Q6_K` — ternary `PTQ1_0` experts, corrections, Q6_K rest, compact PLE |
| runtime | Strata 0.1.56, branch [`qfn-loop`](https://github.com/sky-is-green/Strata/tree/qfn-loop), commit [`9b89d3d`](https://github.com/sky-is-green/Strata/commit/9b89d3d864b42abcaa4534ecf30d089be7396e58) |
| adapter | public [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), `ckpt_final.safetensors`, 280,990,961 bytes, sha256 `021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602` |
| box | 2× RX 7900 XT (20 GB each) + 30 GB host RAM; PLE on SSD; expert cache 8.29 GiB |
| context | 32k, 6,500 expert-cache slots |

The port is the three public `feat/looped-qwen4exp` commits
(`a264c208c`, `0ae912ba8`, `3c6d9b698`) rebased onto the Scion 0.2.10 tree,
keeping the Scion corrections, PLE and ternary paths. It adds the FP32
workspace entry, cross-pass mixer, pre-folded per-pass LoRAs, GDN a/b epilogue,
per-pass session state, the cyclic two-card itinerary, and
`--loop-adapter / --loop-passes / --loop-cd-omega`.

The adapter is activated at T=2 with core band `[16,32)`, 210 hooks and
`gated_workspace`, as published by its author.

## Q0 baseline

Q-G0 passed on 2026-12-04:

- decode **26.2 / 20.7 / 22.8 tok/s** on short / 95-token / 8.4k-prompt cases;
- 8.4k prompt read at **324 tok/s**;
- expert cache 8,281 slots (8.29 GiB), 91–96% hit;
- engine RSS ≤12.5 GiB; display card peak **18,422 MiB** under the 18,432 MiB guard;
- greedy short output reproduced exactly.

Record: [`q0-baseline.json`](../results/qfn/q0-baseline.json),
[`q0-smoke.json`](../results/qfn/q0-smoke.json).

## Q1 paired screen

Protocol frozen before scoring: [`q1-protocol.json`](../results/qfn/q1-protocol.json).
The T=1 control uses the same runtime, prompts and sampling, without the adapter.
Only T and the adapter differ. Sampling: temperature 0.6, seed 1001, top-p 0.95,
top-k 20, min-p 0.05, 32k budget.

| metric | T=1 control | T=2 + public adapter |
|---|---:|---:|
| correct | **15/30** (50.0%) | **16/30** (53.3%) |
| reasoning | 6/10 | 5/10 |
| coding | 1/10 | 3/10 |
| tools | 8/10 | 8/10 |
| truncated | 5 | **0** |
| median wall | 374.6 s | 409.0 s |
| mean decode | 58.57 tok/s | 27.51 tok/s |
| median completion tokens | — | **−1,517 vs T=1** (mean −5,538) |

Paired cells: both 12, T=1 only 3, T=2 only 4, neither 11.
McNemar exact **p=1.0**. Verdict: **neutral** — no evidence of capability
transfer, but a real token-efficiency and truncation effect.

T=1 is bit-exact against Q0 on both smoke prompts: short
`c1d2aa381e04…` and 8.4k `8f0841f85548…` match the Q0 hashes. T=2 is coherent;
warm decode was 25.1 / 28.0 / 27.6 tok/s.

The raw T=2 pass scored 14/30. Four first-start requests (R09, R21, R29, C09)
hit a GPU page fault; R21 and R09 passed after a fresh server and a longer
warmup, and R29/C09 answered after a restart. The final merged row set is
16/30. The raw and merged files are both in
[`results/qfn/hard-subset30-t2/`](../results/qfn/hard-subset30-t2/); the
reruns are in `hard-subset30-t2-rerun/` and `hard-subset30-t2-r09/`.

Final record: [`q1-paired-subset30.json`](../results/qfn/q1-paired-subset30.json),
[`q1-status.json`](../results/qfn/q1-status.json).

### Runtime fault

The first T=2 request on a fresh engine can page-fault. A fresh server with a
longer warmup recovered two of the four rows; the other two required a restart.
Warm the loop engine on a longer request before scored work, and rerun
server-error rows. This is a runtime defect, not a model result. The raw T=2
smoke also reported card1 at 18,486 MiB, above the 18,432 MiB guard, so VRAM
headroom is marginal even though the Q1 status records 17,949 MiB display.

## Q2 harness — built, no QFN step

The PyTorch side was built for a trained adapter but no QFN training step was
taken:

- [`moe/qwen4exp_loop.py`](../moe/qwen4exp_loop.py) — 65.0M gated-workspace
  adapter: workspace entry, cross-pass mixer, per-pass core LoRA, coda LoRA.
  T=1 is bit-identical to the base forward; T=2 forward/backward works; only
  adapter parameters get gradients.
- [`moe/qwen4exp_proxy.py`](../moe/qwen4exp_proxy.py) — `--ple-gguf` reads only
  the needed rows from the Scion GGUF's `per_layer_token_embd.weight` (Q4_0,
  320M × 160), replacing the missing FP8 PLE shards. Tested on a 2-layer QFN
  prefix (512 rows, finite forward).
- [`moe/qwen4exp_compact.py`](../moe/qwen4exp_compact.py) and
  [`moe/q2_qfn_step.py`](../moe/q2_qfn_step.py) — compact loader and one-step
  rig.
- The public adapter checkpoint loads 854/863 tensors into the 65M module; the
  9 missing tensors are unused DFlash bridges.
- Tiny-rig optimizer smoke: 12 steps, loss 6.93 → 6.16 in 0.37 s.

The 48-layer compact load was stopped at **44/48** on user direction before a
one-step number was produced. Memory was released. A 300-step QFN SFT was not
pursued, so there is no trained QFN adapter and no claim that training would
beat the flat control. The code and the compact/one-step rig are preserved for
the Qwen4-35B project.

## Negative results

These are the two that matter for anyone repeating this:

- **A public adapter is not a drop-in gain.** The published adapter was trained
  on the FP8 model's routing and activations; on the ternary Scion body it
  changed tokens and truncation but not capability (p=1.0). Treat public loop
  adapters as recipe references, and always run a matched no-loop control.
- **Do not judge a loop adapter by PPL alone.** External measurements of a
  public QFN loop overlay report +12.5% WikiText NLL while LiveCodeBench
  pass@1 rose. The gate here is paired long-CoT pass@1 plus token efficiency,
  with PPL as a retention check only.

## Reproduce

1. Check out Strata `qfn-loop` at `9b89d3d` and build it for the box.
2. Serve the Scion QFN Q6_K with the Q0 config
   ([`configs/qfn-q0-strata.json`](../results/qfn/configs/qfn-q0-strata.json)).
3. Verify T=1 against Q0 with
   [`configs/qfn-q1-eval-t1.json`](../results/qfn/configs/qfn-q1-eval-t1.json)
   and the two smoke hashes above.
4. Download the public adapter, point
   [`configs/qfn-q1-eval-t2.json`](../results/qfn/configs/qfn-q1-eval-t2.json)
   at it, and run the paired screen with
   [`scripts/qfn_q1_queue.sh`](../results/qfn/scripts/qfn_q1_queue.sh).
5. Warm the engine before scoring and rerun any server-error row.

The branch was re-authored to the `sky-is-green` identity before publication.
`q1-status.json` records the pre-publication hash `5c56f8156`; the tree is
unchanged and the public head is `9b89d3d`.

## What is not here

- No Scion-trained loop adapter and no adapter weights. The only adapter used
  is the public one linked above.
- No QFN SFT, no Q2 one-step number, no pod, no 35B run.
- No official benchmark claim. The 30-item subset is a screen; LiveCodeBench,
  AIME 2025 and GPQA-Diamond were not frozen or scored for T=2.
