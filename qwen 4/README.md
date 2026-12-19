> **This is the Qwen4-35B prep dossier.** The repository-wide introduction is
> [`../README.md`](../README.md).

# 4 Qwen — Qwen4-35B prep dossier

> **Start here for results:**
> [`ternary-research-2026/`](ternary-research-2026/README.md) —
> https://github.com/sky-is-green/scion/tree/scion-test/qwen%204/ternary-research-2026
> The executed post-hoc ternarization study (Dec 2026): headline numbers,
> eight measured negative results, native Loom runtime, artifacts on HF.
> The dossier below is the earlier preparation record it superseded.

**This folder is preparation only. It is not the Qwen4-35B project and does not
run the 35B model.** The future 35B lane owns the pod, the export, the quant
sweep, training and evals. This dossier gives it everything it needs to start
without rediscovering the architecture or the Scion pipeline.

## Read in this order

1. `HANDOFF.md` — one page: what is ready, what is blocked, what to do first.
2. `DECISIONS.md` — frozen planning record: pod envelope, `$60` cap, baseline,
   eval staging, tolerance and stop rules.
3. `PILOT-NOTES.md` — local slice dry-run results, bugs found and pod impact.
4. `ARCHITECTURE.md` — Qwen4-35B-A3B geometry and tensor layout.
5. `PIPELINE.md` — Scion ternary export, MTP, vision, repack, serve.
6. `POD.md` — pod spec, cost, stages and approval gates.
7. `LOOP-ADAPTER-SCOPE.md` — what the QFN loop work implies for Qwen4-35B.
8. `EVAL-PROTOCOL.md` — baselines, sets, sampling, tolerance and release gates.
9. `EVAL-SETS.md` — `qwen4-hard-v1` construction and freeze checklist.
10. `OPEN-QUESTIONS.md` — the decisions the 35B project must make.
11. `PLAN.md` — prep phases and the proposed 35B plan.

## Current state (2026-12-04 prep snapshot — historical; results in ternary-research-2026/)

- **Planning frozen.** `DECISIONS.md` records the `$60` all-in pod cap, the
  L40S 48 GB / A100 80 GB envelope, B0 on the same pod with FP8 vLLM/SGLang,
  the 90-item screen + 300-item confirm, and the 3 pp/5 pp CI tolerance.
  Booking is deferred to pilot/dry-run readiness; this is not a rent or
  download authorization.
- **Local slice pilot done; MTP engine path green; PLE validated
  (2026-12-05).** 6-shard/13.5 GB download, 4-layer text slice, Q6_K repack
  and vision CLI pass; in-file `--mtp` and `-md` both decode end-to-end on the
  slice. PLE shards 1-10 are downloaded; a 4-layer + Q4_0 PLE GGUF (14.95 GB)
  exports and loads on CPU. Pod pilot passed CUDA text/vision. Full-model PLE
  and MTP acceptance/speedup are the remaining gate. See `PILOT-NOTES.md`.
- **Eval sets frozen.** `qwen 4/eval/`: confirm 300, screen 90, vision 150,
  MTP 100 + identity 50, official LCB-40, with graders and a 5-test freeze
  check.
- **Full-model gate (2026-12-05).** 24.50 GB / 41 blocks / PLE loads; 4k
  83 tok/s, 32k 77 tok/s; MTP 49.5% acceptance, 1.24x wall; vision at 8192.
  GPU expert encode is 16.5x faster and byte-identical; 4-layer export 28.6 s.
  B0 is blocked: current vLLM/SGLang pin Transformers before `qwen4_moe`.
  Spend `$5.14` total, balance `$4.33`.
- Source chosen: `Qwen/Qwen4-35B-A3B-FP8`, 60.2 GB, ungated, Apache-2.0.
- **Nothing downloaded locally.** The pod downloads the source.
- Scion exporter patched for Qwen4-35B GDN geometry:
  inner 4096, state 128, time-step rank 32, group 16.
- `scion-llama.cpp` registers `Qwen4MoeForConditionalGeneration` for text,
  `--mtp` and `--mmproj`.
- **Runtime decision: llama.cpp-first.** The Scion fork's `qwen4exp.cpp` reads
  geometry from the GGUF; apply `patches/qwen4-40-layer-label.patch` (display
  label only) and test on a slice.
- **Strata is not a Qwen4 runtime.** Static audit: its kernels compile QFN
  geometry and the loader rejects 2048 hidden / 40 layers at load; its PLE
  reader is 160-wide. A port is a separate engine project, not a body gate.
- **MTP route resolved:** converter `--mtp` draft; the Scion text export is the
  target. The `_MTP_EXTRA` mapping covers the Qwen4 MTP tensors.
- **Tokenizer:** `tokenizer-compat/` is a standard BPE; a local 100-prompt
  check produced identical IDs to the reference `Qwen4Tokenizer`. Stage it
  before export/conversion.
- **Local loop wiring test passes:** `tests/test_qwen4_loop_tiny.py` builds a
  4-layer synthetic Qwen4 model and checks T=1 identity, T=2
  forward/backward and adapter-only gradients. CPU/random weights only.
- The repository structure is on `scion-test`; root `qwen 3.8/` + `qwen 4/`.
  The temporary branches/tag were deleted.
- The Qwen4Moe converter patch is preserved at
  `qwen 4/patches/qwen4moe-converter.patch`; it applies to the shared
  `scion-llama.cpp` `analysis/ppl-stream` checkout.
- `main` was not rebased.
- Reference config, model card and tensor index are under `reference/`.
- No pod, no training, no export run.

## Local checks

`tests/test_qwen4_loop_tiny.py` is a CPU/random-weight test. It builds a
4-layer synthetic Qwen4 model, attaches the preserved loop adapter, and checks
the T=1 identity, T=2 forward/backward and adapter-only gradients.
`tests/test_converter_mappings.py` checks the Qwen4 MTP and vision tensor name
maps; it skips when the sibling `scion-llama.cpp` checkout is absent.

```bash
PYTHONPATH="$WORK/vendor/py" "$SCION_GPU_PYTHON" -m pytest -q \
  "qwen 4/tests/test_qwen4_loop_tiny.py"
```

The tokenizer parity check was run locally against the reference
`Qwen4Tokenizer`; the reference tokenizer files are not stored in this repo.
`tests/tokenizer_parity.py` repeats it against the two tokenizer directories.
Re-run it on the pod with the official processor before scoring.

## Boundaries

- Do not download the 60 GB checkpoint into this checkout.
- Do not ternarise the vision tower; keep the mmproj F16.
- Do not run a 300-step loop SFT from this folder; that is the future project.
- Do not make Strata a Q4 serving gate; its Qwen4 port is a separate project.
- MTP and vision are first-class requirements, not optional extras.
- Stage `tokenizer-compat/` before conversion; the root tokenizer is
  tiktoken + `trust_remote_code` and will not autoload in the converter.
- The shared `moe/qwen4exp_proxy.py` has a backward-compatible Qwen4 config
  fallback; QFN `AutoConfig` still takes the original path.
