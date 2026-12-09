# Scion phase 1 pod runbook

Status: ready after approval. Local phase 0 is complete; this runbook is the
pod execution plan. The pod has not been launched.

## Pod

- 1x L40S 48 GB (previous Qwen4 pod: $1.09/h, 16 vCPU, 188 GB RAM, 200 GB
  disk) or 1x A100 80 GB if the full-model correction training is added.
- Cap: 8 h / $15. Stop and report at the cap.
- Disk: HF FP8 model ~58 GB + F16 body ~70 GB + table donor ~23 GB + Q2 body
  ~13 GB + spool ~15 GB. 200 GB is enough; keep the spool on disk, not tmpfs.
- The full 35B FP8 weights do not fit a 48 GB GPU for training. The correction
  transfer uses the local compact-proxy checkpoint (80 branch pairs); the
  exporter embeds it. Full-model correction training is an A100 80 GB job and
  is not part of this run.

## Recipe

- Experts: Q2_0_G128, 4-level LSQ scale, imatrix-weighted, g128 groups.
- Body: Q6_K; token/head: Q5_K; shared: Q8_0; router: F16; MTP: F16.
- PLE: full Q4_G128 table as a separate shard; small PLE tensors spliced from
  the full PLE donor.
- Corrections: `branch-g128-300/branches.pt` (80 pairs, all 40 layers; no
  router tensors), embedded with `--branch-quant g128 --deploy-quant lloyd
  --routers none`.
- Default active experts: 12 (`--override-kv qwen4exp.expert_used_count=int:12`).

## Preflight (local, done)

- 4-level LSQ: relative MSE 0.1700 vs 0.2100 (3-level Lloyd) on a real expert
  tensor; slice exports, loads, runs.
- Imatrix path: `--expert-imatrix` reads `.in_sum2`; synthetic slice
  validates (weighted 0.1700 vs 0.1703); the real imatrix is generated on the
  pod.
- Corrections: `load_branch_checkpoint` returns 80 pairs across all 40 layers
  (30 `ssm_out`, 10 `attn_output`, 40 `ffn_moe_out`), 0 routers.
- CUDA: `Q2_0_G128`, `TQ1_0_G128`, `Q4_0_G128` type traits, dequant, and
  convert paths exist in `ggml/src/ggml-cuda`; the CUDA build itself has not
  been compiled (the local build is HIP).
- Hadamard: tensor-level test is mixed-positive; the full residual-stream
  absorption is not implemented. Not part of this run; phase 2 only after a
  full-model parity check.

## Steps

```bash
set -euo pipefail
WORK=${WORK:-/workspace/scion}
MODEL=${MODEL:-$WORK/Qwen4-35B-A3B-FP8}
BRANCHES=${BRANCHES:-$WORK/branch-g128-300/branches.pt}
CORPUS=${CORPUS:-$WORK/corpora/wikitext2-train.txt}

# 0. environment
nvidia-smi
df -h "$WORK"
free -g

# 1. engine (CUDA)
git clone https://github.com/sky-is-green/scion-llama.cpp "$WORK/scion-llama.cpp"
cd "$WORK/scion-llama.cpp"
git checkout mtp/qwen4-35b
git apply "$WORK/Facet/patches/engine-facet.patch"
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda -j
BIN="$WORK/scion-llama.cpp/build-cuda/bin"

# 2. exporter + release scripts
git clone https://github.com/sky-is-green/scion "$WORK/scion"
git -C "$WORK/scion" checkout scion-test
git clone https://github.com/sky-is-green/Facet "$WORK/Facet"
export PYTHONPATH="$WORK/scion-llama.cpp/gguf-py:$WORK/scion/qwen 3.8:$WORK/scion/qwen 3.8/moe:$WORK/vendor/py"

# 3. F16 body with MTP (no PLE)
python "$WORK/scion/qwen 3.8/moe/qwen4exp_export.py" \
  --model-dir "$MODEL" --layers 40 --experts f16 --body f16 --ple none --mtp \
  --out "$WORK/f16-body-mtp.gguf"

# 4. full PLE donor (table + small PLE tensors)
python "$WORK/scion/qwen 3.8/moe/qwen4exp_export.py" \
  --model-dir "$MODEL" --layers 40 --experts f16 --body f16 --ple q4_0_g128 \
  --out "$WORK/f16-ple-full.gguf"

# 5. imatrix
"$BIN/llama-imatrix" -m "$WORK/f16-body-mtp.gguf" -f "$CORPUS" \
  -c 512 -b 512 --chunks 256 -o "$WORK/imatrix.gguf"

# 6. ternary body: LSQ + imatrix + corrections + MTP (no PLE)
python "$WORK/scion/qwen 3.8/moe/qwen4exp_export.py" \
  --model-dir "$MODEL" --layers 40 --experts pq2_0 --expert-quant lsq4 \
  --expert-imatrix "$WORK/imatrix.gguf" --body f16 --ple none --mtp \
  --branches "$BRANCHES" --routers none --branch-quant g128 --deploy-quant lloyd \
  --out "$WORK/scion-body.gguf"

# 7. small PLE tensors + table shard
python "$WORK/Facet/scripts/add_ple_small.py" \
  --base "$WORK/scion-body.gguf" --donor "$WORK/f16-ple-full.gguf" \
  --out "$WORK/scion-body-ple.gguf"
python "$WORK/Facet/scripts/extract_ple_shard.py" \
  --src "$WORK/f16-ple-full.gguf" --out "$WORK/scion-table-q4g128.gguf"

# 8. evals (A4B default)
"$BIN/llama-perplexity" -m "$WORK/scion-body-ple.gguf" \
  --ple "$WORK/scion-table-q4g128.gguf" -f "$CORPUS" \
  -c 512 -b 512 -ub 512 --chunks 200 \
  --override-kv qwen4exp.expert_used_count=int:12
"$BIN/llama-perplexity" -m "$WORK/scion-body-ple.gguf" \
  --ple "$WORK/scion-table-q4g128.gguf" -f "$WORK/corpora/hellaswag_val_full.txt" \
  --hellaswag --hellaswag-tasks 1000 -c 512 -b 512 -ub 512 \
  --override-kv qwen4exp.expert_used_count=int:12

# AIME server + runner
"$BIN/llama-server" -m "$WORK/scion-body-ple.gguf" \
  --ple "$WORK/scion-table-q4g128.gguf" -c 49152 -np 3 \
  --host 127.0.0.1 --port 1242 -ngl 99 -fa on \
  --override-kv qwen4exp.expert_used_count=int:12 &
python "$WORK/Facet/scripts/qwen4-hard-eval.py" \
  --url http://127.0.0.1:1242/v1/chat/completions --family reasoning \
  --max-tokens 16384 --concurrency 3 --temperature 1.0 --effort high \
  --thinking on --limit 30 --out "$WORK/aime30-scion-top12.jsonl"

# MTP
"$WORK/Facet/scripts/spec_bench.sh" "$WORK/scion-body-ple.gguf" scion 2 512
```

## Gate

- PPL 200x512 and HS1000 at top-12.
- AIME-30 at top-12 (the same 25 AIME 2025 + 5 HMMT 2024 screen).
- Gate: beat the Facet small default (8.6939 PPL / 80.7 HS / 20/30 AIME) at a
  body <= 12.85 GB with the same 10.56 GB table. If it does not, keep Facet and
  record the negative result.

## Stop conditions

- 8 h or $15, whichever comes first.
- Export or eval failure: keep the logs, stop, report.
- Disk below 20 GB or host RAM below 20 GB free: stop.
- Do not start the Hadamard or full-model correction training in this run.

## Open pod risks

- First CUDA build of the custom Q2_0_G128/TQ1_0_G128 paths (source present,
  not compiled on this box).
- Correction transfer from the compact proxy to the full body (quality, not
  format).
- Export time: F16 body ~40 min, full PLE donor ~40 min, ternary body ~40 min,
  imatrix ~20-30 min, evals ~1 h; the 8 h cap has headroom.
