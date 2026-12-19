<p align="center">
  <img src="brand/scion-logo-dark.svg" alt="Scion — ternary MoE, corrections, loops" width="760">
</p>

Scion is a model-compression and training project for sparse MoE language
models. It ternarises routed expert banks in place, keeps a protected
high-precision path for the rest of the body, and trains small corrections and
loop adapters on the frozen model. It is not tied to one model family; each
architecture gets its own top-level folder.

> **Most recent work — read this first.**
> [Post-hoc ternarization of Qwen4-35B-A3B](https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026):
> what works (native ternary runtime, perfect chat termination after
> distillation), eight measured negative results, and why hard reasoning
> still fails. Model files:
> [HF `scion-qwen4-ternary-native`](https://huggingface.co/SkyIsNotGreen/scion-qwen4-ternary-native);
> data and checkpoints:
> [HF dataset](https://huggingface.co/datasets/SkyIsNotGreen/scion-qwen4-ternary-data).

## Current families

| folder | model | state |
|---|---|---|
| [`qwen 3.8/`](qwen%203.8/README.md) | Scion Qwen3.8-Flash-Next 176B and Qwen3.8-35B-A3B releases, MTP drafters, corrections, QFN loop work | released / closed / superseded |
| [`qwen 4/`](qwen%204/README.md) | Qwen4-35B-A3B prep dossier, plus the executed post-hoc ternarization study in [`qwen 4/ternary-research-2026/`](qwen%204/ternary-research-2026/README.md) | **executed and paused (2026-12)** |

The shared method, runtime contract, negative register and platform notes live
at the repo root and in [`docs/`](docs). Model-specific plans, configs,
results and release cards stay inside their family folder.

## What Scion is

Scion is a research and release toolchain for making large sparse MoE
checkpoints smaller and locally runnable, and for measuring what survives the
compression. It is used to:

- produce deployable ternary GGUF bodies with trained corrections, PLE tables
  and MTP drafters;
- compare compression recipes against full-precision and flat controls;
- test optional recurrent-depth (loop) adapters on a frozen body;
- publish model cards, negative results and runtime contracts.

It is not a serving engine. Releases run on external runtimes; the boundary is
the contract linked below.

## How Scion works

- **Ternary experts.** Routed experts are quantised in place (`TQ1_0_g128` for
  the 176B, `Q2_0_g128` for the 35B) instead of keeping a full-precision
  master.
- **Protected body.** Attention/GDN, shared experts, routers and the token
  path stay in a higher-precision k-quant or BF16; only the routed banks are
  ternary.
- **Trained corrections.** Small residual-stream branches and router deltas
  recover the routing damage. The deployed quantiser is in the training loop.
- **PLE and MTP.** Large n-gram tables stay row-compact/Q4_0; native MTP
  drafters are packed as a sidecar or extra block.
- **Loop adapters.** Optional recurrent-depth adapters over a frozen core;
  T=1 is the identity, T>1 is evaluated against a flat control.
- **Runtime boundary.** Scion owns the model, training, codecs and export. The
  serving engine is external; the contract is in
  [`docs/RUNTIME-CONTRACT.md`](docs/RUNTIME-CONTRACT.md).

## Repository layout

```
README.md                 this file
LICENSE, NOTICE           Apache-2.0
docs/
  RUNTIME-CONTRACT.md     what an engine must implement
  FAILURES.md             cross-model negative register
  PLATFORM-SCOPE.md       backend support boundaries
  CONTAINER-NAMES.md      Scion GGUF types and block geometry
qwen 3.8/                 released Qwen3.8-Flash-Next work
qwen 4/                   Qwen4-35B-A3B prep dossier + ternary-research-2026/
```

## Start here

- **Qwen4 post-hoc ternarization study (most recent, most readable):**
  [`qwen 4/ternary-research-2026/README.md`](qwen%204/ternary-research-2026/README.md)
  — https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026
- **Released Qwen3.8 models, corrections, MTP, QFN loop:** [`qwen 3.8/README.md`](qwen%203.8/README.md)
- **Qwen4-35B-A3B prep (architecture, pipeline, pod plan, loop scope):**
  [`qwen 4/README.md`](qwen%204/README.md)
- **Runtime contract:** [`docs/RUNTIME-CONTRACT.md`](docs/RUNTIME-CONTRACT.md)
- **Negative results:** [`docs/FAILURES.md`](docs/FAILURES.md)
- **Platform/runtime scope:** [`docs/PLATFORM-SCOPE.md`](docs/PLATFORM-SCOPE.md)
- **Container types:** [`docs/CONTAINER-NAMES.md`](docs/CONTAINER-NAMES.md)

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Base-model and
dependency licenses are recorded in the individual family folders.
