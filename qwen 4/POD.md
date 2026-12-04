# Pod plan — Qwen4-35B-A3B Scion ternary

**Status (2026-12-04): planning frozen; booking deferred to pilot readiness.**
The `$60` cap is approved. This dossier does not rent or run a pod; the future
35B project owns the booking and execution. See `DECISIONS.md` for the frozen
decision record.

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
| GPU | 24 GB (PLE/vision offload) | **L40S 48 GB**; A100 80 GB fallback |
| host RAM | 64 GB | **96 GB** |
| disk | 150 GB | **250 GB** |
| CPU | 16 vCPU | 32 vCPU |
| network | enough for 60 GB | same |

**Default candidate:** RunPod Secure Cloud, one L40S 48 GB, 96 GB RAM, 32 vCPU,
250 GB volume disk. The L40S has native FP8, so B0 can run on the same pod.

**Fallback:** A100 80 GB if L40S stock is missing. At ~$1.64/h the 40 h soft
window does not fit `$60`; shorten the window to the rate formula below or
negotiate a lower rate.

**A6000 48 GB:** only if a weight-only FP8 vLLM/SGLang path is verified on the
pod. It is cheaper (~$0.59/h) but not the default because B0 is FP8.

**Region:** stock-driven at booking; prefer US-KS-2, US-WA-1 or US-MD-1. A
volume disk has no network-volume data-center constraint.

## Fill-in fields

| field | value |
|---|---|
| provider | **deferred to booking**; RunPod Secure is the default account/runbook |
| GPU / VRAM | **L40S 48 GB preferred**; A100 80 GB fallback; A6000 only with verified FP8 |
| region | stock-driven; prefer US-KS-2 / US-WA-1 / US-MD-1 |
| rate | target **≤$1.25/h**; hard all-in `$60` |
| max hours | **40 h soft max**; whichever of 40 h or `$60` comes first |
| budget cap | **$60 all-in, approved 2026-12-04** |
| SSH/API key owner | user (account owner); `RUNPOD_API_KEY` from the environment, never written to the repo or logs |
| disk | 250 GB comfortable / 150 GB minimum |
| host RAM | 96 GB comfortable / 64 GB minimum |

The actual booking is a separate written go. The `$60` cap is approved; the
provider/GPU/region/rate are not yet selected.

## Budget

**Approved cap: `$60` all-in.** The workload is roughly 20–40 h. The cap
assumes no separate egress charge; verify the provider's network/volume billing
at booking.

Use this booking rule:

```
rate_per_hour × planned_hours + disk_cost + egress ≤ $60
disk_cost ≈ 250 GB × $0.10/GB/month × (hours / 730)
```

At L40S `$1.09/h`, 40 h is about `$45` including disk, leaving ~`$15` buffer.
At `$1.25/h`, 40 h is about `$51`. At A100 `$1.64/h`, the window is ~34 h.

**Stop rules:**

- `$54` spent or 36 h elapsed → pause and review; do not auto-continue.
- `$60` or 40 h → stop, copy artifacts, terminate the pod.
- The confirm set may finish partially; report partial results rather than
  lowering N.
- Delete the volume after artifacts are copied back.

## Stages

0. **Booking** — verify stock, rate and all-in cost; approve the booking in
   writing. Nothing is rented before this.
1. **Setup** — create a pod venv with torch for the pod GPU (CUDA on
   L40S/A100; ROCm only if a 7900 XT pod is chosen). Clone `scion-llama.cpp`
   `analysis/ppl-stream`, apply `qwen4moe-converter.patch` and
   `qwen4-40-layer-label.patch`; build `llama-quantize`, `llama-cli`,
   `llama-server`, `llama-mtmd-cli`; pin `transformers 5.26.0.dev0` for native
   `AutoModel` (the shared proxy/compact path has a config fallback); stage the
   compat tokenizer at the model root.
2. **Slice (pilot/dry-run)** — download shards `00011`, `00012`, `00031`,
   `00032`, `00033` (~9 GB) plus config/index/tokenizer. Use the fork's
   `slice-model` skill to build a one-layer index, then convert the text slice,
   MTP draft and mmproj; load them in llama.cpp. This is the cheap gate before
   the remaining 51 GB and the pilot/dry-run that must pass before the full
   download.
3. **Download** — `hf download Qwen/Qwen4-35B-A3B-FP8` to
   `$WORK/models-qwen4/qwen4-35b-fp8` (60.2 GB). Stage the tokenizer again.
4. **Ternary text + PLE** — `qwen4exp_export.py --layers 40 --experts ptq1_0
   --body f16 --ple q4_0`.
5. **Vision** — `convert_hf_to_gguf.py --mmproj --outtype f16`.
6. **MTP** — converter `--mtp` draft; the Scion text export is the target.
   Verify acceptance with `llama-server -md` (fallback: in-file MTP).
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

- **Budget cap:** `$60` approved 2026-12-04.
- **Booking:** written go required; provider/GPU/region/rate are deferred to
  pilot readiness.
- **Slice download:** part of the booking approval.
- **Full 51 GB download:** second checkpoint after the slice passes.
- **Full export/quant sweep:** follows a passing slice, inside the `$60` cap.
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
