# Pod plan — Qwen4-35B-A3B Scion ternary

**Status (2026-12-05): planning frozen; pilot and full-model gate done; B0
runtime is the remaining blocker.** The gate spent **`$4.15`** (balance
**`$4.33`**): full export, PLE, 4k/32k text, MTP and vision pass; the reference
FP8 baseline cannot load in the current vLLM/SGLang builds (see below). The
pilot spent `$0.99`; all pods are terminated. See `DECISIONS.md` and
`PILOT-NOTES.md`.

## Why a pod

- Source is 60.2 GB FP8; output is ~20–30 GB; the local box has 30 GB RAM and
  2×20 GB VRAM.
- The ternary export is CPU/disk-heavy (streams 33 shards, quantises 32.2B
  expert params); the GPU is needed for MTP/vision validation and serving.
- A pod keeps the 60 GB source off the local drives.

## Resource requirements

The provider, GPU model, region and rate are fixed at booking, not now. The
envelope below is the booking constraint.

| resource | minimum | target |
|---|---|---|
| GPU | 24 GB (PLE/vision offload) | **A40 48 GB** for the pilot; L40S 48 GB for the FP8 B0 lane |
| host RAM | 64 GB | **96 GB** |
| disk | 150 GB | **50 GB pilot**; 250 GB full |
| CPU | 16 vCPU | 32 vCPU |
| network | enough for 60 GB | same |

**Pilot default:** RunPod Secure Cloud, one **A40 48 GB** (~$0.59/h), 64-96 GB
RAM, 32 vCPU, 50 GB volume disk. The A40 is enough for the slice, CUDA build,
MTP/vision load and the text/vision server paths. A6000 48 GB (~$0.69/h) is the
fallback.

**Full lane:** L40S 48 GB for native FP8 B0; A100 80 GB fallback. A40/A6000
are not the FP8 baseline card. At ~$1.09/h L40S, 40 h is ~$45; at A100
~$1.64/h the window is ~34 h.

**A6000 48 GB:** slice-only fallback; not the default FP8 card.

**Region:** stock-driven at booking; prefer US-KS-2, US-WA-1 or US-MD-1. A
volume disk has no network-volume data-center constraint.

## Fill-in fields

| field | value |
|---|---|
| provider | **deferred to booking**; RunPod Secure is the default account/runbook |
| GPU / VRAM | **A40 48 GB pilot default**; A6000 fallback; L40S for the FP8 full lane; A100 80 GB fallback |
| region | stock-driven; prefer CA-MTL-1 / EU-SE-1 for A40, US-MO-1 for L40S |
| rate | target **≤$0.70/h** for the pilot; full lane ≤$1.25/h; hard all-in `$60` |
| max hours | **40 h soft max** full lane; **6 h max** for the $9 pilot |
| budget cap | `$60` full lane; **$9 pilot sub-cap** (approved 2026-12-04) |
| SSH/API key owner | user (account owner); `RUNPOD_API_KEY` from the environment, never written to the repo or logs |
| disk | 50 GB pilot; 250 GB full |
| host RAM | 96 GB comfortable / 64 GB minimum |

The actual booking is a separate written go. The `$60` cap is approved; the
provider/GPU/region/rate are not yet selected.

## Budget

**Approved cap: `$60` all-in** for the full lane, with a **`$9` pilot
sub-cap** (the existing Runpod balance). The pilot is A40 `$0.59/h`; 6 h plus
a 50 GB disk is about `$3.6`. The full lane is 20–40 h. The cap assumes no
separate egress charge; verify the provider's network/volume billing at
booking.

Use this booking rule:

```
rate_per_hour × planned_hours + disk_cost + egress ≤ $60
disk_cost ≈ 250 GB × $0.10/GB/month × (hours / 730)
```

At L40S `$1.09/h`, 40 h is about `$45` including disk, leaving ~`$15` buffer.
At `$1.25/h`, 40 h is about `$51`. At A100 `$1.64/h`, the window is ~34 h.

**Stop rules:**

- **Pilot:** stop at `$7` or 5 h; delete the pod by `$8`; copy artifacts first.
- Full lane: `$54` spent or 36 h elapsed → pause and review; do not auto-continue.
- `$60` or 40 h → stop, copy artifacts, terminate the pod.
- The confirm set may finish partially; report partial results rather than
  lowering N.
- Delete the volume after artifacts are copied back.

## Full-model gate session (`$8`)

The remaining pilot balance is approved for a single gate session before the
full lane. The goal is to test the pod-only unknowns, not to run the sweep.

**Gate checklist (stop after each item if it fails):**

1. Setup + CUDA build from `qwen4-pilot-local` (`~25 min`).
2. Full 60.2 GB download (`~15-30 min`; start it before the build finishes if
   the network allows).
3. Full export: 40 layers, `--experts ptq1_0 --body f16 --ple q4_0 --mtp`
   (`~2-3 h`). Verify 41 blocks, 6 `nextn` tensors, PLE KV and a finite
   quantize/load. The gate observed the exporter CPU-bound at ~13.5 cores:
   40 layers x 256 experts x 3 projections = 30,720 Lloyd + `PTQ1_0` encodes,
   ~1 MB/s of spool output. Plan ~3 h; parallelising the expert loop is the
   first speedup for a repeat run.
4. Load the full GGUF in `llama-server` at 4k; check text coherence and peak
   VRAM (`~15 min`).
5. MTP acceptance on `mtp100` (`~15 min`): draft acceptance, accepted tokens
   and tok/s with and without `--spec-type draft-mtp`.
6. Vision: mmproj export + one frozen image at `-c 8192` (`~15 min`); the
   image batch needs 2048 tokens, so 2048 context fails.
7. B0 FP8: install vLLM/SGLang in a separate venv and load
   `Qwen/Qwen4-35B-A3B-FP8`; one 16-token generation (`~45 min`). If it fails,
   record the exact error; do not spend more than 45 min. **Result 2026-12-05:
   blocked.** vLLM 0.34 pins `transformers<5.23`, SGLang 1.0 pins 5.19, and
   `qwen4_moe` needs 5.26; the 60.2 GB FP8 source also exceeds 48 GB without
   CPU offload. Resolve before the full booking.

**Budget:** at L40S `$1.09/h`, 5 h is `~$5.5` plus disk; stop at **`$7`** spent
or **6 h** elapsed. Copy artifacts before deleting the pod.

**Result 2026-12-05:** (a) pass: 24.50 GB, 41 blocks, full PLE, 4k and 32k
text; (b) pass: 49.5% acceptance (558/1128), 1.24x wall; (c) pass at 8192
context; (d) blocked: no current vLLM/SGLang build accepts the Transformers
version that knows `qwen4_moe`. The body sweep still requires the full booking
and a B0 decision.

**Performance gate (new):** before any booking, run a 4-layer export on the
target pod with the exact production path. Require <=5 min and <=10% of the
session budget. The GPU path does 4 layers in 28.6 s; the old CPU path took
>10 min and consumed 93% of the gate.

## Stages

0. **Booking** — verify stock, rate and all-in cost; approve the booking in
   writing. Nothing is rented before this.
1. **Setup** — create a pod venv with torch for the pod GPU (CUDA on
   L40S/A100; ROCm only if a 7900 XT pod is chosen). Clone `scion-llama.cpp`
   branch `qwen4-pilot-local` (`9764170c0`, which already carries the converter
   map, 40-layer label, private-quant validation and MTP engine fixes) and
   `scion` `scion-test` (`c6dca1e`); build `llama-quantize`, `llama-cli`,
   `llama-server`, `llama-mtmd-cli`; pin `transformers 5.26.0` for native
   `AutoModel` (the shared proxy/compact path has a config fallback); stage the
   compat tokenizer at the model root. No manual patch application.
2. **Slice (pilot/dry-run)** — download shards `00011`, `00012`, `00013`,
   `00031`, `00032`, `00033` (~13.5 GB) plus config/index/tokenizer. Build a
   **four-layer** text slice (0-3; layer 3 is the first full attention layer)
   and keep all MTP/vision tensors; a one-layer slice crashes the hybrid KV
   cache. Drop `.ple.` tensors for `--ple none`. Use the adapted
   `qwen 4/scripts/make_slice_index.py`; do not use the generic slice skill
   blindly (it truncates the 27-block vision tower). Convert the text slice,
   MTP draft and mmproj; load them in llama.cpp. This is the cheap gate before
   the remaining 51 GB and the pilot/dry-run that must pass before the full
   download.
3. **Download** — `hf download Qwen/Qwen4-35B-A3B-FP8` to
   `$WORK/models-qwen4/qwen4-35b-fp8` (60.2 GB). Stage the tokenizer again.
4. **Ternary text + PLE + MTP** — `qwen4exp_export.py --layers 40 --experts
   ptq1_0 --body f16 --ple q4_0 --mtp --experts-device auto`. Verify 41
   blocks (40 + MTP), 256 experts, PLE layer 1 and
   `nextn_predict_layers=1`. The GPU expert encode is the default; the CPU
   path took 184 min and is no longer acceptable.
5. **Vision** — `convert_hf_to_gguf.py --mmproj --outtype f16`.
6. **MTP** — the Scion text export carries the in-file MTP block (`--mtp`).
   Verify acceptance with `llama-server --spec-type draft-mtp` (no `-md`);
   the separate converter draft is a fallback only.
7. **Body sweep** — Q8_0, Q6_K, Q5_K_M, Q4_K_M; bit-copy experts/PLE/MTP.
   Screen each on 90 items at 16k; confirm the smallest passing body on 300
   items at 32k (see `EVAL-PROTOCOL.md`).
8. **Serve** — Scion llama.cpp text+vision+MTP; 32k then 64k.
9. **Validate** — tokenizer parity, text, image, MTP, 32k/64k context.
10. **Score** — per `EVAL-PROTOCOL.md` (text, PPL/KLD, vision, MTP); pick the
    Pareto point. Official LCB/AIME/GPQA are conditional on remaining budget.
11. **Tear down** — stop the pod, copy only the chosen artifacts back.

Strata is not in this sequence. Its QFN kernels need a separate Qwen4 port; do
not schedule it before the body is stable.

## Approval gates

- **Budget cap:** `$60` full lane approved; `$9` pilot sub-cap approved.
- **Pilot booking:** done; spent `$0.99`, pod terminated.
- **Full booking:** written go required; provider/GPU/region/rate deferred to
  full-lane readiness.
- **Pilot slice download:** part of the pilot approval (6 shards, ~13.5 GB).
- **Full 60.2 GB download:** second checkpoint after the pilot passes.
- **Full export/quant sweep:** follows a passing pilot, inside the `$60` cap.
- **Training corrections or a loop adapter:** separate approval, not in the
  `$60`.
- **Strata Qwen4 port:** separate engine decision.

## Artifacts to keep

Keep on the pod volume until the sweep is decided:

- `qwen4-35b-f16.gguf` (Scion ternary export; source for repacks)
- `qwen4-35b-Q8_0/Q6_K/Q5_K_M/Q4_K_M.gguf`
- `qwen4-35b-mtp-f16.gguf` (draft) + acceptance log
- `mmproj-qwen4-35b-f16.gguf`
- serve logs and eval JSON/JSONL + manifest with hashes

Copy back only the chosen body/PLE/MTP/vision set plus the eval record; the
60 GB source and intermediates can be discarded after hashes are recorded.
