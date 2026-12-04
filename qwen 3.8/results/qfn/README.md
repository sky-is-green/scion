# QFN loop-adapter results

Frozen record of the closed QFN loop-adapter lane (2026-12-04). The narrative
is in [`../../docs/QFN-LOOP.md`](../../docs/QFN-LOOP.md). This directory is the
raw evidence, not a release.

**Body:** `Scion-FlashNext-176B-A6B-Q6_K` (ternary experts, corrections, PLE).
**Adapter:** public `alesha-pro/Looped-Qwen3.8-Flash-Next`
(`ckpt_final.safetensors`, 280,990,961 bytes, sha256 `021b46c8…`).
**Runtime:** Strata `qfn-loop`, public head `9b89d3d` (tree identical to the
pre-publication `5c56f8156`).

## Read this first

- The subset-30 screen is a **screen**, not a benchmark claim. It was frozen
  before scoring in `q1-protocol.json`.
- `hard-subset30-t2/summary.json` is the raw T=2 pass: **14/30**. Four
  first-start requests hit a GPU page fault. `summary-merged.json` is the final
  row set after reruns: **16/30**. Both are kept so the correction is visible.
- `q1-pilot-r09.jsonl` is a single-item endpoint/grader pilot (`arm:
  qfn-t2-smoke`). It is **not** part of the paired screen and must not be
  double-counted.
- Rows contain the model's turns (content, reasoning, tool calls, usage,
  timings) and the grader result. The benchmark prompt text is not stored in
  these files.

## Files

| file | what |
|---|---|
| `q0-baseline.json` | Q-G0 pass: runtime, hashes, VRAM, expert cache, speed |
| `q0-smoke.json` | raw Q0 smoke cases (short, 95-token, 8.4k prompt) |
| `q1-protocol.json` | frozen screen: IDs, families, sampling, gates, deferred official sets |
| `q1-paired-subset30.json` | final paired analysis (T1 15/30, T2 16/30, p=1.0) |
| `q1-status.json` | Q1 status, runtime/adapter metadata, runtime fault note |
| `q1-smoke-t1base.json` | T=1 control smoke; hashes match Q0 |
| `q1-smoke-t2.json` | T=2 smoke with the public adapter |
| `q1-pilot-r09.jsonl` | single R09 T=2 pilot (excluded from the screen) |
| `hard-subset30-t1/` | T=1 control: 30 raw rows + summary (15/30, 5 truncated) |
| `hard-subset30-t2/` | T=2 raw 30 rows + summary (14/30), merged 30 rows + summary (16/30) |
| `hard-subset30-t2-rerun/` | 4-row rerun after startup faults (1 correct) |
| `hard-subset30-t2-r09/` | 1-row R09 rerun (correct) |
| `configs/` | exact Q0/Q1 server configs |
| `scripts/` | Q0/Q1 smoke and queue runners from the lane |

## Configs

| config | use |
|---|---|
| `qfn-q0-strata.json` | Q0 serving baseline |
| `qfn-q1-strata.json` | Q1 serving baseline |
| `qfn-q1-loop-t1base.json` | T=1 control server |
| `qfn-q1-loop-t1.json` | T=1 loop-path server |
| `qfn-q1-loop-t2.json` | T=2 with the public adapter |
| `qfn-q1-eval-t1.json` | T=1 evaluation arm |
| `qfn-q1-eval-t2.json` | T=2 evaluation arm |

Local absolute paths in the JSON and scripts are rewritten to `$WORK`
(shared working directory) and `$LANE` (the old `scion-v3` lane root) for
publication; substitute your own directories. The values, hashes and sampling
fields are otherwise unchanged. Do not change the sampling or the
adapter/core-band fields when reproducing.

## Provenance

- Lane: `qwen 3.8/lane/results/qfn/` (the old `~/Desktop/scion-v3`), before the
  lane was deleted.
- Adapter: public, not Scion-trained. No adapter weights are in this repo.
- `q1-status.json` names the local port commit `5c56f8156`. That commit was
  re-authored to the `sky-is-green` identity before publication; its tree is
  unchanged and the public branch head is `9b89d3d`.
- No QFN training, no Q2 one-step number, no 35B run.
