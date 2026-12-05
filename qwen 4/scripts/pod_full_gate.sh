#!/bin/bash
# Qwen4 full-model gate on a 48 GB L40S pod.
#
# Stages:
#   setup     clone code, venv, CUDA build
#   download  full 60.2 GB FP8 source
#   export    40-layer ternary + PLE q4_0 + in-file MTP GGUF
#   verify    block/tensor/layer checks
#   mmproj    F16 vision projector
#   text      4k load + short generation
#   mtp       20-prompt in-file MTP acceptance + no-spec baseline
#   vision    one frozen DocVQA image through the mmproj
#   b0        optional vLLM FP8 smoke (CPU offload on 48 GB)
#
# Run from /workspace on the pod. Every stage is resumable.
set -euo pipefail

export WORK="${WORK:-/workspace}"
export SCION="$WORK/scion"
export FORK="$WORK/scion-llama.cpp"
export BIN="$FORK/build-pod/bin"
export VENV="$WORK/venv"
export PY="$VENV/bin/python"
export SRC="$WORK/models-qwen4/qwen4-35b-fp8"
export OUT="$WORK/models-qwen4/qwen4-35b-f16.gguf"
export MMPROJ="$WORK/models-qwen4/qwen4-35b-mmproj.gguf"
export LOG="$WORK/models-qwen4/gate-logs"
export HF_HOME="$WORK/.hf"
export SCION_REV="${SCION_REV:-scion-test}"
export FORK_REV="${FORK_REV:-9764170c0}"
export RATE="${RATE:-1.09}"
mkdir -p "$LOG" "$HF_HOME" "$WORK/models-qwen4"
cd "$WORK"

stage="${1:-all}"
t_start=$(date +%s)
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG/gate.log"; }
spend() {
    local mins=$(( ( $(date +%s) - t_start ) / 60 ))
    log "elapsed ${mins} min, est \$$(python3 -c "print(f'{$mins/60*$RATE:.2f}')") at \$$RATE/h"
}

stage_setup() {
    if [ ! -d "$SCION/.git" ]; then
        git clone -b "$SCION_REV" https://github.com/sky-is-green/scion.git "$SCION"
    fi
    if [ ! -d "$FORK/.git" ]; then
        git clone https://github.com/sky-is-green/scion-llama.cpp.git "$FORK"
    fi
    git -C "$FORK" fetch origin qwen4-pilot-local
    git -C "$FORK" checkout "$FORK_REV"
    log "scion $(git -C "$SCION" rev-parse --short HEAD), fork $(git -C "$FORK" rev-parse --short HEAD)"

    if [ ! -x "$PY" ]; then
        python3 -m venv --system-site-packages "$VENV"
    fi
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q "transformers==5.26.0" "huggingface_hub>=2.4" \
        safetensors numpy tiktoken hf_xet

    export CUDACXX=/usr/local/cuda/bin/nvcc
    export PATH=/usr/local/cuda/bin:$PATH
    cmake -S "$FORK" -B "$FORK/build-pod" \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=89
    cmake --build "$FORK/build-pod" -j"$(nproc)" \
        --target llama-quantize llama-cli llama-server llama-mtmd-cli
    ls -lh "$BIN/llama-cli" "$BIN/llama-server" "$BIN/llama-mtmd-cli"
    spend
}

stage_download() {
    "$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
allow = ["*.json", "*.safetensors", "*.py", "*.jinja", "tiktoken.model",
         "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json",
         "tokenizer-compat/*"]
p = snapshot_download("Qwen/Qwen4-35B-A3B-FP8",
                      local_dir=os.environ["SRC"],
                      allow_patterns=allow, max_workers=16,
                      token=os.environ.get("HF_TOKEN"))
print("downloaded", p)
PY
    # the exporter reads $SRC/shards/<name>; snapshot_download writes the
    # shards at the source root
    ( cd "$SRC" && mkdir -p shards && \
      for f in model-*.safetensors; do ln -sf "../$f" "shards/$f"; done )
    # the exporter expects vocab.json/merges.txt at the model root; the HF
    # repo keeps them under tokenizer-compat/
    ( cd "$SRC" && cp tokenizer-compat/vocab.json tokenizer-compat/merges.txt \
        tokenizer-compat/tokenizer.json tokenizer-compat/tokenizer_config.json \
        tokenizer-compat/chat_template.jinja . )
    ls "$SRC"/*.safetensors | wc -l
    du -sh "$SRC"
    spend
}

stage_bench() {
    export PYTHONPATH="$FORK/gguf-py:$SCION/qwen 3.8/moe:${PYTHONPATH:-}"
    "$PY" "$SCION/qwen 3.8/moe/bench_expert_encode.py" \
        --model-dir "$SRC" --experts 8 2>&1 | tee "$LOG/bench.log"
    spend
}

stage_export() {
    cd "$SCION/qwen 3.8"
    export QWEN4EXP_GGUF_PY="$FORK/gguf-py"
    export SCION_QWEN4EXP_BIN="$BIN"
    export LLAMA_BIN="$BIN"
    export PYTHONPATH="$FORK/gguf-py:${PYTHONPATH:-}"
    timeout 14400 "$PY" moe/qwen4exp_export.py \
        --model-dir "$SRC" --layers 40 --experts ptq1_0 \
        --body f16 --ple q4_0 --mtp --experts-device auto \
        --out "$OUT" 2>&1 | tee "$LOG/export.log"
    ls -lh "$OUT"
    spend
}

stage_verify() {
    export PYTHONPATH="$FORK/gguf-py:${PYTHONPATH:-}"
    "$PY" - "$OUT" <<'PY'
import sys
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
kv = r.fields
def val(k):
    return kv[k].contents() if k in kv else None
arch = "qwen4exp"
print("block_count", val(arch + ".block_count"))
print("nextn_predict_layers", val(arch + ".nextn_predict_layers"))
print("expert_count", val(arch + ".expert_count"))
print("ple_layers", val(arch + ".ple.layers"))
names = [t.name for t in r.tensors]
print("tensors", len(names))
print("nextn", len([n for n in names if ".nextn." in n]))
print("ple_tensors", len([n for n in names if ".ple" in n or "per_layer_token_embd" in n]))
print("blk40", len([n for n in names if n.startswith("blk.40.")]))
assert int(val(arch + ".block_count")) == 41, "expected 41 blocks (40 + MTP)"
assert int(val(arch + ".nextn_predict_layers")) == 1
assert int(val(arch + ".expert_count")) == 256
assert val(arch + ".ple.layers") == [1]
assert len([n for n in names if ".nextn." in n]) == 6
assert any("per_layer_token_embd" in n for n in names)
print("VERIFY OK")
PY
    spend
}

stage_mmproj() {
    cd "$FORK"
    export PYTHONPATH="$FORK/gguf-py:${PYTHONPATH:-}"
    "$PY" convert_hf_to_gguf.py "$SRC" --mmproj --outtype f16 --outfile "$MMPROJ" \
        2>&1 | tee "$LOG/mmproj.log"
    ls -lh "$MMPROJ"
    spend
}

stage_text() {
    "$BIN/llama-server" -m "$OUT" -c 4096 -ngl 99 -t 8 --jinja \
        --host 127.0.0.1 --port 8090 > "$LOG/text-server.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for _ in $(seq 1 180); do
        curl -sf -m 2 http://127.0.0.1:8090/health >/dev/null && break
        sleep 2
    done
    curl -s -m 120 http://127.0.0.1:8090/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"local","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":16,"temperature":0}' \
        | tee "$LOG/text-response.json"
    kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
    trap - EXIT
    spend
}

mtp_run() {
    local port="$1"; shift
    local tag="$1"; shift
    "$BIN/llama-server" -m "$OUT" -c 8192 -ngl 99 -t 8 --jinja "$@" \
        --host 127.0.0.1 --port "$port" > "$LOG/$tag-server.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for _ in $(seq 1 240); do
        curl -sf -m 2 "http://127.0.0.1:$port/health" >/dev/null && break
        sleep 2
    done
    "$PY" - "$SCION/qwen 4/eval/mtp100/prompts.jsonl" "$port" "$LOG/$tag.json" <<'PY'
import json, sys, urllib.request, time
path, port, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
prompts = [json.loads(l) for l in open(path)][:20]
rows = []
t0 = time.time()
for it in prompts:
    body = json.dumps({"model": "local",
                       "messages": [{"role": "user", "content": it["prompt"]}],
                       "max_tokens": 64, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    rows.append({"id": it["id"], "timings": d.get("timings", {}),
                 "usage": d.get("usage", {}),
                 "text": d["choices"][0]["message"].get("content", "")[:200]})
wall = time.time() - t0
gen = sum(r["timings"].get("predicted_n", 0) for r in rows)
gen_tokens = sum(r["usage"].get("completion_tokens", 0) for r in rows)
draft = sum(r["timings"].get("draft_n", 0) for r in rows)
accepted = sum(r["timings"].get("draft_n_accepted", 0) for r in rows)
summary = {"n_prompts": len(rows), "wall_s": wall,
           "completion_tokens": gen_tokens,
           "predicted_n": gen, "draft_n": draft, "accepted": accepted,
           "acceptance": accepted / draft if draft else None,
           "tok_s": gen_tokens / wall if wall else None}
json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
print(json.dumps(summary, indent=2))
PY
    kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
    trap - EXIT
}

stage_mtp() {
    mtp_run 8091 mtp-spec --spec-type draft-mtp
    mtp_run 8092 mtp-base
    spend
}

stage_vision() {
    local img prompt
    img=$("$PY" - <<'PY'
import json
import os
base=os.environ["SCION"]
items=[json.loads(l) for l in open(base+"/qwen 4/eval/vision150/items.jsonl")]
it=next(x for x in items if x["subset"]=="docvqa")
print(base+"/qwen 4/eval/vision150/"+it["images"][0])
PY
)
    prompt=$("$PY" - <<'PY'
import json
import os
base=os.environ["SCION"]
items=[json.loads(l) for l in open(base+"/qwen 4/eval/vision150/items.jsonl")]
it=next(x for x in items if x["subset"]=="docvqa")
print(it["prompt"].replace("\n"," "))
PY
)
    "$BIN/llama-mtmd-cli" -m "$OUT" -mm "$MMPROJ" --image "$img" \
        -p "$prompt" -n 32 -c 8192 -ngl 99 --jinja 2>&1 | tee "$LOG/vision.log"
    spend
}

stage_b0() {
    # 2026-12-05: expected to fail until a reference runtime supports qwen4_moe.
    # vLLM 0.34 pins transformers<5.23; SGLang 1.0 pins 5.19; qwen4_moe needs
    # 5.26. The 60.2 GB FP8 source also exceeds 48 GB VRAM without CPU offload.
    if [ ! -x "$WORK/b0venv/bin/python" ]; then
        python3 -m venv "$WORK/b0venv"
        "$WORK/b0venv/bin/pip" install -q --upgrade pip
        "$WORK/b0venv/bin/pip" install -q vllm
    fi
    "$WORK/b0venv/bin/python" -c "import vllm; print('vllm', vllm.__version__)"
    timeout 1800 "$WORK/b0venv/bin/vllm" serve "$SRC" --served-model-name b0 \
        --max-model-len 4096 --gpu-memory-utilization 0.92 --cpu-offload-gb 20 \
        --port 8093 > "$LOG/b0-server.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for _ in $(seq 1 600); do
        curl -sf -m 2 http://127.0.0.1:8093/health >/dev/null && break
        sleep 2
    done
    curl -s -m 180 http://127.0.0.1:8093/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"b0","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":16,"temperature":0}' \
        | tee "$LOG/b0-response.json"
    kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
    trap - EXIT
    spend
}

case "$stage" in
    setup) stage_setup ;;
    download) stage_download ;;
    bench) stage_bench ;;
    export) stage_export ;;
    verify) stage_verify ;;
    mmproj) stage_mmproj ;;
    text) stage_text ;;
    mtp) stage_mtp ;;
    vision) stage_vision ;;
    b0) stage_b0 ;;
    all)
        stage_setup
        stage_download
        stage_export
        stage_verify
        stage_mmproj
        stage_text
        stage_mtp
        stage_vision
        ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
log "stage '$stage' done"
