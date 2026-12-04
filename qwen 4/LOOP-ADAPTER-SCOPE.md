# Looping adapter — Qwen4-35B scope proposal

**Draft for the future 35B project. This prep lane does not train or port it.**
The QFN work gives us the math, the PyTorch modules and the runtime lessons; the
35B project decides the core band, T and data.

## What the 3.8/QFN work already proved

- Strata can run a T=2 loop on the ternary QFN: T=1 bit-exact, T=2 coherent,
  cyclic two-card split, PLE on SSD, corrections intact (`strata qfn-loop`).
- The public FP8 QFN adapter is **neutral** on the ternary body
  (subset-30 T1 15/30, T2 16/30, McNemar p=1.0). It reduced tokens/truncations
  but did not transfer capability. Do not assume a public adapter transfers.
- The PyTorch side is built and tested:
  - `moe/qwen4exp_loop.py`: 65.0M gated-workspace adapter — workspace entry,
    cross-pass mixer, per-pass core LoRA, coda LoRA; T=1 bit-identical, T=2
    forward/backward, public checkpoint loader (854/863 tensors).
  - `moe/qwen4exp_proxy.py`: GGUF PLE row reader, compact banks, device map.
  - `moe/qwen4exp_compact.py` / `q2_qfn_step.py`: compact loader/one-step rig.
- Lessons:
  - public adapters are recipe references, not drop-ins;
  - PPL alone is not the gate; use paired long-CoT pass@1 + token efficiency;
  - the first T2 request on a fresh engine can page-fault; warm/retry;
  - 120B experts at 2-bit still cost ~1 h to encode and are uncomfortable on
    2×20 GB + 30 GB;
  - the Strata `qfn-loop` port is QFN-specific. It is not a Qwen4 runtime; the
    engine compiles QFN geometry and needs a separate port.

## Local Qwen4 validation (2026-12-04)

`qwen 4/tests/test_qwen4_loop_tiny.py` builds a 4-layer synthetic Qwen4 model
(hidden 64, 4 experts, GDN + QSA + PLE) from `Qwen4ExpTextConfig`, attaches the
preserved loop adapter, and checks:

- T=1 is bit-exact against the base forward (max diff 0.0);
- T=2 forward/backward is finite; only adapter parameters get gradients;
- the Qwen4 module names match the adapter targets (8 on a GDN layer, 7 on a QSA
  layer);
- `_q4_text_config` falls back to `config.json` + `Qwen4ExpTextConfig` when
  `AutoConfig` rejects `qwen4_moe`.

This is CPU/random-weight evidence for module wiring, not a quality or memory
result. The test passes locally; no weights are downloaded.

## Why Qwen4-35B is a better loop target

| | QFN 176B | Qwen4-35B |
|---|---:|---:|
| total | 176B | 35B |
| experts | 120.8B | ~32B |
| experts @2-bit | ~32 GB | ~7 GB |
| dense | 5.3B | ~2.8B |
| PLE | 51.2B | 20B |
| layers | 48 | 40 |
| local step | uncomfortable | plausible |

The 35B should fit a 2×20 GB + 30 GB box with compact banks and PLE on
SSD/CPU, which makes a short SFT realistic.

## Proposed adapter scope (to be confirmed)

- **Core band:** 16 layers. Candidates: L8–24 (middle), L12–28, L16–32.
  The QFN adapter used [16,32); Qwen4 has 40 layers and 10 blocks of 4, so a
  block-aligned band is preferable.
- **T:** 2 first, 3 only if T=2 is stable and the gain is real.
- **Math:** the same gated workspace + cross-pass mixer + per-pass LoRA +
  coda LoRA; T=1 identity mandatory.
- **Targets:** GDN qkv/z/a/b/out, QSA q/k/v/o, router gate, shared expert
  gate/up/down; coda 8 layers.
- **Size:** ~50–70M parameters.
- **Conditioning:** `(pass, remaining)` gates as in the QFN adapter.
- **Vision/MTP:** the loop is text-only; keep the F16 vision tower and the MTP
  sidecar untouched.

**Recommended first arm (proposed, not decided):** core L12–28, T=2, rank 16,
coda 8, 1–2k examples, 300–600 steps, controls B0 (T=1) and B1 (flat adapter).
L12–28 is four 4-layer blocks and the proportional match to the QFN [16,32)
band on 48 layers. T=3 only if T=2 is stable and positive.

**Local fit estimate (paper, not measured):** compact experts ~7 GB on GPU1,
dense body ~5.6 GB on GPU0, adapter ~0.3 GB + AdamW state ~1 GB, activations
~1–2 GB; PLE Q4_0 ~11.5 GB stays on SSD/CPU and is read row-wise. The QFN
one-step stopped at 44/48; Qwen4 is smaller, but this needs a measured one-step
before promising a training run. The local box is 2×20 GB + 30 GB. The compact
and one-step rigs default to the QFN 48-layer geometry; pass `--layers 40` and
the Qwen4 PLE layer for Qwen4.

## Runtime route (decided after signal)

1. **PyTorch proxy first** — train and evaluate with `qwen4exp_loop.py`; this is
   the only route that does not depend on a serving port. The shared proxy has
   the `qwen4_moe` config fallback; native `AutoModel` still needs
   `transformers 5.26.0.dev0`.
2. **llama.cpp** — the likely serving path because the base model is
   llama.cpp-first. The Scion fork has no Qwen4 loop adapter yet; the public
   `feat/looped-qwen4exp` work is the reference. A serving port is a post-SFT
   decision, not a prep task.
3. **Strata** — not a Qwen4 runtime today. Its kernels compile QFN geometry and
   reject the 2048-wide body at load. The QFN `qfn-loop` branch is a reference
   for a later port, not a drop-in.

Do not start a runtime merge until the 35B body/PLE/MTP/vision pipeline is
stable and the PyTorch loop shows signal; the loop needs a known-good base.

## Training data plan (draft, no runs)

- **Prompts:** 2–4k fresh reasoning/coding/tool tasks. Exclude the hard eval set,
  LCB/AIME/GPQA and any QFN prompt/cache. Deduplicate and record a manifest with
  ids and hashes.
- **Traces:** generate T=1 with the frozen Qwen4 candidate (not a QFN trace) at
  temperature 0.6–1.0, 32k cap; keep 1–2k traces that a symbolic checker or unit
  test marks correct. Length-bin to 512 and 1,024 tokens.
- **Objective:** CE on response tokens; optional top-K KL to the T=1
  distribution at temperature 2.0, weight 0.1–0.3. No PPL-only objective.
- **Steps:** 300–600, batch 1–2, gradient accumulation 8; measure one step
  before fixing the schedule.
- **Controls:** B0 T=1, B1 flat adapter with the same parameter count, L2/L3.
- **Hygiene:** no eval leakage; the 3.8 QFN cache/adapters are not a data
  source.

## Evaluation

- Paired T=1 vs T=2 on a frozen Qwen4 hard set of at least 50 items per arm
  (100 preferred), same prompts, seeds and caps. The QFN 30-item screen is a
  screen, not a gate.
- LCB-40 / AIME-30 / GPQA-50 at 24k; vision and MTP separate.
- Metrics: McNemar exact plus bootstrap CI, tokens, wall, truncation, VRAM/RSS.
- Positive signal -> larger set; neutral/negative -> record and stop.

## Gates (proposed)

| gate | criterion |
|---|---|
| L-G0 | T=1 identity on the base; loop modules load; no regression |
| L-G1 | one local training step fits; loss falls; T=2 coherent |
| L-G2 | paired T=2 beats T=1 on a 50-item hard set (95% CI > 0) or token efficiency with no correctness loss |
| L-G3 | 300–600-step SFT beats the flat control; retention within noise |

## Do not

- Assume the QFN public adapter transfers.
- Ternarise the vision tower.
- Use PPL-only as the loop gate.
- Assume Strata runs Qwen4; it needs a separate geometry port.
- Start a serving port before the PyTorch loop shows signal.
- Start the loop before the 35B text/PLE/MTP/vision pipeline is stable.
- Run any of this from the prep lane.
