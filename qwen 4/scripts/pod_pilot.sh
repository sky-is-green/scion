#!/bin/bash
# Qwen4 pod pilot: setup, 6-shard/4-layer slice, text/vision/MTP checks.
# MTP defaults to the in-file --spec-type draft-mtp path; use mtp-server-md for
# the separate converter draft fallback.
# Run on the pod from /workspace with the code tarball and test image present.
set -euo pipefail

export WORK=/workspace
export SCION="$WORK/scion"
export FORK="$WORK/scion-llama.cpp"
export BIN="$FORK/build-pod/bin"
export VENV="$WORK/venv"
export PY="$VENV/bin/python"
export SRC="$WORK/models-qwen4/qwen4-35b-fp8"
export SLICE="$WORK/models-qwen4/slice-4l"
export OUT="$WORK/models-qwen4/slice-4l.gguf"
export MTP="$WORK/models-qwen4/slice-4l-mtp.gguf"
export MMPROJ="$WORK/models-qwen4/slice-4l-mmproj.gguf"
export LOG="$WORK/models-qwen4/logs"
export IMAGE="$WORK/qwen4-test.png"
export GGUF_PY="$FORK/gguf-py"

mkdir -p "$LOG" "$WORK/models-qwen4"
cd "$WORK"

stage="${1:-all}"

stage_setup() {
    if [ ! -d "$SCION/.git" ]; then
        git clone -b scion-test https://github.com/sky-is-green/scion.git "$SCION"
    fi
    git -C "$SCION" fetch origin scion-test
    git -C "$SCION" checkout c6dca1e
    if [ ! -d "$FORK/.git" ]; then
        git clone -b qwen4-pilot-local \
            https://github.com/sky-is-green/scion-llama.cpp.git "$FORK"
    fi
    git -C "$FORK" fetch origin qwen4-pilot-local
    git -C "$FORK" checkout 9764170c0
    # the branch already carries the converter map, 40-layer label, private-quant
    # validation and MTP engine fixes; no patch application is needed
    if [ -f "$WORK/qwen4-pilot-code.tar.gz" ]; then
        tar --no-same-owner -xzf "$WORK/qwen4-pilot-code.tar.gz" -C "$WORK"
    fi
    export CUDACXX=/usr/local/cuda/bin/nvcc
    export PATH=/usr/local/cuda/bin:$PATH
    python3 -m venv --system-site-packages "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install "transformers==5.26.0" "huggingface_hub>=2.4" \
        safetensors numpy tiktoken hf_xet
    "$PY" -c "import torch, transformers, huggingface_hub; print(torch.__version__, torch.version.cuda, transformers.__version__, huggingface_hub.__version__)"
    cmake -S "$FORK" -B "$FORK/build-pod" \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=89
    cmake --build "$FORK/build-pod" -j"$(nproc)" \
        --target llama-quantize llama-cli llama-server llama-mtmd-cli
    ls -lh "$BIN/llama-cli" "$BIN/llama-server" "$BIN/llama-mtmd-cli"
}

stage_download() {
    "$PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
allow = ["*.json", "*.py", "tiktoken.model", "tokenizer-compat/*",
         "model-00011-of-00033.safetensors", "model-00012-of-00033.safetensors",
         "model-00013-of-00033.safetensors", "model-00031-of-00033.safetensors",
         "model-00032-of-00033.safetensors", "model-00033-of-00033.safetensors"]
print(snapshot_download("Qwen/Qwen4-35B-A3B-FP8",
      local_dir="/workspace/models-qwen4/qwen4-35b-fp8",
      allow_patterns=allow, max_workers=16,
      token=os.environ.get("HF_TOKEN")))
PY
    ls -lh "$SRC"/*.safetensors
}

stage_slice() {
    "$PY" "$SCION/qwen 4/scripts/make_slice_index.py" \
        --src "$SRC" --dst "$SLICE" --layers 4 | tee "$LOG/slice-index.log"
    cp "$SLICE/tokenizer_config.json" "$SLICE/tokenizer_config.reference.json"
    cp "$SLICE/tokenizer-compat/tokenizer.json" "$SLICE/tokenizer.json"
    cp "$SLICE/tokenizer-compat/tokenizer_config.json" "$SLICE/tokenizer_config.json"
    cp "$SLICE/tokenizer-compat/vocab.json" "$SLICE/vocab.json"
    cp "$SLICE/tokenizer-compat/merges.txt" "$SLICE/merges.txt"
    cp "$SLICE/tokenizer-compat/chat_template.jinja" "$SLICE/chat_template.jinja"
    "$PY" "$SCION/qwen 4/scripts/pack_slice_single.py" "$SLICE" | tee "$LOG/pack.log"
}

stage_export() {
    cd "$SCION/qwen 3.8"
    export QWEN4EXP_GGUF_PY="$GGUF_PY"
    export SCION_QWEN4EXP_BIN="$BIN"
    export LLAMA_BIN="$BIN"
    export PYTHONPATH="$GGUF_PY:${PYTHONPATH:-}"
    extra=()
    if [ "${EXPORT_MTP:-0}" = "1" ]; then extra+=(--mtp); fi
    "$PY" moe/qwen4exp_export.py \
        --model-dir "$SLICE" --layers 4 --experts ptq1_0 \
        --body f16 --ple none "${extra[@]}" --out "$OUT" 2>&1 | tee "$LOG/export.log"
}

stage_mtp() {
    cd "$FORK"
    export PYTHONPATH="$GGUF_PY:${PYTHONPATH:-}"
    "$PY" convert_hf_to_gguf.py "$SLICE" \
        --outtype f16 --mtp --outfile "$MTP" 2>&1 | tee "$LOG/mtp.log"
}

stage_mmproj() {
    cd "$FORK"
    export PYTHONPATH="$GGUF_PY:${PYTHONPATH:-}"
    "$PY" convert_hf_to_gguf.py "$SLICE" \
        --mmproj --outtype f16 --outfile "$MMPROJ" 2>&1 | tee "$LOG/mmproj.log"
}

stage_text() {
    "$BIN/llama-cli" -m "$OUT" -p "The capital of France is" \
        -n 8 -c 512 -ngl 99 -t 8 --no-warmup 2>&1 | tee "$LOG/text.log"
}

stage_vision() {
    "$BIN/llama-mtmd-cli" -m "$OUT" -mm "$MMPROJ" \
        --image "$IMAGE" -p "Describe the image in one sentence." \
        -n 8 -c 512 -ngl 99 -t 8 --jinja 2>&1 | tee "$LOG/vision.log"
}

stage_server() {
    "$BIN/llama-server" -m "$OUT" -c 512 -ngl 99 -t 8 --jinja \
        --host 127.0.0.1 --port 8099 > "$LOG/server.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for i in $(seq 1 90); do
        curl -sf -m 2 http://127.0.0.1:8099/health >/dev/null && break
        sleep 1
    done
    curl -s -m 60 http://127.0.0.1:8099/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"local","messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}' \
        | tee "$LOG/server-response.json"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - EXIT
}

stage_mtp_server() {
    "$BIN/llama-server" -m "$OUT" --spec-type draft-mtp \
        -c 512 -ngl 99 -t 8 --jinja \
        --host 127.0.0.1 --port 8098 > "$LOG/mtp-server.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for i in $(seq 1 90); do
        curl -sf -m 2 http://127.0.0.1:8098/health >/dev/null && break
        sleep 1
    done
    curl -s -m 60 http://127.0.0.1:8098/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"local","messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}' \
        | tee "$LOG/mtp-server-response.json"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - EXIT
}

stage_mtp_server_md() {
    "$BIN/llama-server" -m "$OUT" -md "$MTP" --spec-type draft-mtp \
        -c 512 -ngl 99 -t 8 --jinja \
        --host 127.0.0.1 --port 8097 > "$LOG/mtp-server-md.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for i in $(seq 1 90); do
        curl -sf -m 2 http://127.0.0.1:8097/health >/dev/null && break
        sleep 1
    done
    curl -s -m 60 http://127.0.0.1:8097/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"local","messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}' \
        | tee "$LOG/mtp-server-md-response.json"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - EXIT
}

case "$stage" in
    setup) stage_setup ;;
    download) stage_download ;;
    slice) stage_slice ;;
    export) stage_export ;;
    mtp) stage_mtp ;;
    mmproj) stage_mmproj ;;
    text) stage_text ;;
    vision) stage_vision ;;
    server) stage_server ;;
    mtp-server) stage_mtp_server ;;
    mtp-server-md) stage_mtp_server_md ;;
    all)
        stage_setup
        stage_download
        stage_slice
        stage_export
        stage_mtp
        stage_mmproj
        stage_text
        stage_vision
        stage_server
        stage_mtp_server
        ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
