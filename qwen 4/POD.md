# Pod plan — Qwen4-35B-A3B Scion ternary

**This dossier does not rent or run a pod.** The future 35B project owns the
pod and the execution. This is the spec it should start from.

## Why a pod

- Source is 60.2 GB FP8; output is ~20–30 GB; the local box has 30 GB RAM and
  2×20 GB VRAM.
- The ternary export is CPU/disk-heavy (streams 33 shards, quantises 32.2B
  expert params); the GPU is needed for MTP/vision validation and serving.
- A pod keeps the 60 GB source off the local drives.

## Resource requirements (provider TBD)

The 35B project fills in the provider, GPU model, rate and budget cap. The table
below is the technical envelope, not a booking.

| resource | minimum | comfortable |
|---|---|---|
| GPU | 24 GB (PLE/vision offload) | **48 GB** |
| host RAM | 64 GB | **96–128 GB** |
| disk | 150 GB | **250 GB** |
| CPU | 16 vCPU | 32 vCPU |
| network | enough for 60 GB | same |

A 48 GB GPU + 64 GB RAM + 200 GB disk is the first target. A 24 GB card can
validate text if PLE and vision are offloaded, but it is slower and tighter; do
not pick it for the first full sweep unless the budget forces it.

### Fill-in fields

| field | value |
|---|---|
| provider | TBD |
| GPU / VRAM | TBD |
| region | TBD |
| rate | TBD |
| max hours | TBD |
| budget cap | TBD |
| SSH/API key owner | TBD |

## Budget (fill in)

Provider and rate are open. The workload is roughly **20–40 h**; at a
$0.8–1.2/h placeholder that is **$16–48**, but this is an estimate, not an
approval. A CPU export + short GPU eval split can be cheaper but adds a second
environment. Budget approval is required before renting; the current lane has
no pod budget.

## Stages

0. **Setup** — create a pod venv with torch for the pod GPU (CUDA on
   A6000/L40S, ROCm on a 7900 XT pod); do not use the local unsloth ROCm path.
   Clone `scion-llama.cpp` `analysis/ppl-stream`, apply
   `qwen4moe-converter.patch` and `qwen4-40-layer-label.patch`, build
   `llama-quantize`, `llama-cli`, `llama-server`, `llama-mtmd-cli`; pin
   `transformers 5.26.0.dev0` for native `AutoModel` (the shared
   proxy/compact path has a config fallback); stage the compat tokenizer at the
   model root.
1. **Slice** — download shards `00011`, `00012`, `00031`, `00032`, `00033`
   (~9 GB) plus config/index/tokenizer. Use the fork's `slice-model` skill to
   build a one-layer index, then convert the text slice, MTP draft and mmproj;
   load them in llama.cpp. This is the cheap gate before the remaining 51 GB.
2. **Download** — `hf download Qwen/Qwen4-35B-A3B-FP8` to
   `$WORK/models-qwen4/qwen4-35b-fp8` (60.2 GB).
3. **Ternary text + PLE** — `qwen4exp_export.py --layers 40 --experts ptq1_0
   --body f16 --ple q4_0`.
4. **Vision** — `convert_hf_to_gguf.py --mmproj --outtype f16`.
5. **MTP** — converter `--mtp` draft; the Scion text export is the target.
   Verify acceptance with `llama-server -md` (fallback: in-file MTP).
6. **Body sweep** — Q8_0, Q6_K, Q5_K_M, Q4_K_M; bit-copy experts/PLE/MTP.
7. **Serve** — Scion llama.cpp text+vision+MTP; 32k then 64k.
8. **Validate** — tokenizer parity, text, image, MTP, 32k/64k context.
9. **Score** — per `EVAL-PROTOCOL.md` (text, PPL/KLD, vision, MTP); pick the
   Pareto point.
10. **Tear down** — stop the pod, copy only the chosen artifacts back.

Strata is not in this sequence. Its QFN kernels need a separate Qwen4 port; do
not schedule it before the body is stable.

## Approval gates

- Rent the pod (cost, provider, SSH/API key).
- Download the source (size; the slice is part of the same approval).
- Run the full export/quant sweep.
- Train corrections or a loop adapter (separate approval).
- Start a Strata Qwen4 port (separate engine decision).

## Artifacts to keep

Keep on the pod volume until the sweep is decided:

- `qwen4-35b-f16.gguf` (Scion ternary export; source for repacks)
- `qwen4-35b-Q8_0/Q6_K/Q5_K_M/Q4_K_M.gguf`
- `qwen4-35b-mtp-f16.gguf` (draft) + acceptance log
- `mmproj-qwen4-35b-f16.gguf`
- serve logs and eval JSON/JSONL + manifest with hashes

Copy back only the chosen body/PLE/MTP/vision set plus the eval record; the
60 GB source and intermediates can be discarded after hashes are recorded.
