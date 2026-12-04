# Pod plan — Qwen4-35B-A3B Scion ternary

**This dossier does not rent or run a pod.** The future 35B project owns the
pod and the execution. This is the spec it should start from.

## Why a pod

- Source is 60.2 GB FP8; output is ~20–30 GB; the local box has 30 GB RAM and
  2×20 GB VRAM.
- The ternary export is CPU/disk-heavy (streams 33 shards, quantises 32.2B
  expert params); the GPU is needed for MTP/vision validation and serving.
- A pod keeps the 60 GB source off the local drives.

## Recommended pod

| resource | minimum | comfortable |
|---|---|---|
| GPU | 24 GB (PLE/vision offload) | **48 GB** (A6000/L40S/6000 Ada) |
| host RAM | 64 GB | **96–128 GB** |
| disk | 150 GB | **250 GB** |
| CPU | 16 vCPU | 32 vCPU |
| network | enough for 60 GB | same |

A 48 GB GPU + 64 GB RAM + 200 GB disk is the first target. A 24 GB card can
validate text if PLE and vision are offloaded, but it is slower and tighter; do
not pick it for the first full sweep unless budget forces it.

## Cost

Roughly **$0.8–1.2/h** for a 48 GB class GPU. The export + conversion + sweep +
validation is **20–40 h**, so **$16–48**. A CPU export + short GPU eval split can
be cheaper but adds a second environment. Budget approval is required before
renting; the current lane has no pod budget.

## Stages

0. **Setup** — build `scion-llama.cpp` (`llama-quantize`), `strata` /
   `strata-vision`; Python env with torch + transformers + gguf-py.
1. **Download** — `hf download Qwen/Qwen4-35B-A3B-FP8` to
   `$WORK/models-qwen4/qwen4-35b-fp8` (60.2 GB).
2. **Ternary text + PLE** — `qwen4exp_export.py --layers 40 --experts ptq1_0
   --body f16 --ple q4_0`.
3. **Vision** — `convert_hf_to_gguf.py --mmproj --outtype f16`.
4. **MTP** — export/pack the 1-layer MTP; verify acceptance.
5. **Body sweep** — Q8_0, Q6_K, Q5_K_M, Q4_K_M; bit-copy experts/PLE/MTP.
6. **Pack** — `iq_pack.py` per candidate; start with Q6_K.
7. **Validate** — text, image, MTP, 32k/64k context.
8. **Score** — PPL/KLD, hard-90/subset-30, LCB/AIME/GPQA, vision; pick Pareto.
9. **Tear down** — stop the pod, copy only the chosen artifacts back.

## Approval gates

- Rent the pod (cost, provider, SSH/API key).
- Download 60.2 GB (source/size).
- Run the full export/quant sweep.
- Train corrections or a loop adapter (separate approval).

## Artifacts to keep

Keep on the pod volume until the sweep is decided:

- `qwen4-35b-f16.gguf` (source for repacks)
- `qwen4-35b-Q8_0/Q6_K/Q5_K_M/Q4_K_M.gguf`
- `mmproj-qwen4-35b-f16.gguf`
- `mtp/` pack + acceptance log
- `pack-qwen4-*` and serve logs
- eval JSON/JSONL + manifest with hashes

Copy back only the chosen body/PLE/MTP/vision set plus the eval record; the
60 GB source and intermediates can be discarded after hashes are recorded.
