#!/usr/bin/env bash
# Local Qwen4 one-layer slice dry-run. Run on the 2x7900XT box, CPU only.
# Usage: bash "qwen 4/scripts/local_slice_pilot.sh" [slice|export|mtp|mmproj|text|vision|server|all]
set -euo pipefail

WORK="${WORK:-/run/media/penis/cbfa1404-241a-484e-9136-de07ee2fa8ad/work}"
SRC="${SRC:-$WORK/models-qwen4/qwen4-35b-fp8}"
LAYERS="${LAYERS:-4}"
SLICE="${SLICE:-$WORK/models-qwen4/slice-${LAYERS}l}"
OUT="${OUT:-$WORK/models-qwen4/slice-${LAYERS}l.gguf}"
MTP="${MTP:-$WORK/models-qwen4/slice-${LAYERS}l-mtp.gguf}"
MMPROJ="${MMPROJ:-$WORK/models-qwen4/slice-${LAYERS}l-mmproj.gguf}"
LOG="${LOG:-$WORK/models-qwen4/logs}"
FORK="${FORK:-$WORK/scion-llama.cpp-qwen4}"
BIN="${BIN:-$FORK/build-cpu-qwen4/bin}"
GGUF_PY="${GGUF_PY:-$FORK/gguf-py}"
PY="${PY:-$HOME/.unsloth/studio/unsloth_studio/bin/python}"
IMAGE="${IMAGE:-/tmp/opencode/qwen4-test.png}"
TF526="${TF526:-/tmp/opencode/tf526/site}"
SUITE="$WORK/scion/qwen 3.8"

mkdir -p "$LOG"
cd "$WORK"

stage="${1:-all}"

stage_slice() {
    "$PY" "scion/qwen 4/scripts/make_slice_index.py" \
        --src "$SRC" --dst "$SLICE" --layers "$LAYERS" | tee "$LOG/slice-index.log"
    cp "$SLICE/tokenizer_config.json" "$SLICE/tokenizer_config.reference.json"
    cp "$SLICE/tokenizer-compat/tokenizer.json" "$SLICE/tokenizer.json"
    cp "$SLICE/tokenizer-compat/tokenizer_config.json" "$SLICE/tokenizer_config.json"
    cp "$SLICE/tokenizer-compat/vocab.json" "$SLICE/vocab.json"
    cp "$SLICE/tokenizer-compat/merges.txt" "$SLICE/merges.txt"
    if [ -f "$SLICE/tokenizer-compat/chat_template.jinja" ]; then
        cp "$SLICE/tokenizer-compat/chat_template.jinja" "$SLICE/chat_template.jinja"
    fi
    echo "staged tokenizer in $SLICE"
}

stage_pack() {
    "$PY" /tmp/opencode/pack_slice_single.py "$SLICE" | tee "$LOG/pack.log"
}

stage_export() {
    (
        cd "$SUITE"
        export QWEN4EXP_GGUF_PY="$GGUF_PY"
        export SCION_QWEN4EXP_BIN="$BIN"
        export LLAMA_BIN="$BIN"
        export PYTHONPATH="$WORK/vendor/py:${PYTHONPATH:-}"
        export HIP_VISIBLE_DEVICES=""
        export CUDA_VISIBLE_DEVICES=""
        extra=()
        if [ "${EXPORT_MTP:-0}" = "1" ]; then extra+=(--mtp); fi
        "$PY" moe/qwen4exp_export.py \
            --model-dir "$SLICE" --layers "$LAYERS" --experts ptq1_0 \
            --body f16 --ple none "${extra[@]}" --out "$OUT"
    ) 2>&1 | tee "$LOG/export.log"
}

stage_mtp() {
    (
        cd "$FORK"
        export PYTHONPATH="$TF526:$GGUF_PY:$WORK/vendor/py:${PYTHONPATH:-}"
        export HIP_VISIBLE_DEVICES=""
        export CUDA_VISIBLE_DEVICES=""
        "$PY" convert_hf_to_gguf.py "$SLICE" \
            --outtype f16 --mtp --outfile "$MTP"
    ) 2>&1 | tee "$LOG/mtp.log"
}

stage_mmproj() {
    (
        cd "$FORK"
        export PYTHONPATH="$TF526:$GGUF_PY:$WORK/vendor/py:${PYTHONPATH:-}"
        export HIP_VISIBLE_DEVICES=""
        export CUDA_VISIBLE_DEVICES=""
        "$PY" convert_hf_to_gguf.py "$SLICE" \
            --mmproj --outtype f16 --outfile "$MMPROJ"
    ) 2>&1 | tee "$LOG/mmproj.log"
}

stage_text() {
    "$BIN/llama-cli" -m "$OUT" -p "The capital of France is" \
        -n 8 -c 512 -ngl 0 -t 8 --no-warmup 2>&1 | tee "$LOG/text.log"
}

stage_vision() {
    "$BIN/llama-mtmd-cli" -m "$OUT" -mm "$MMPROJ" \
        --image "$IMAGE" -p "Describe the image in one sentence." \
        -n 8 -c 512 -ngl 0 -t 8 --no-mmproj-offload --jinja 2>&1 | tee "$LOG/vision.log"
}

stage_server() {
    "$BIN/llama-server" -m "$OUT" -md "$MTP" \
        -c 512 -ngl 0 -t 8 --jinja --host 127.0.0.1 --port 8099 \
        > "$LOG/server.log" 2>&1 &
    local pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for i in $(seq 1 60); do
        if curl -sf -m 2 http://127.0.0.1:8099/health >/dev/null; then break; fi
        sleep 1
    done
    curl -s -m 30 http://127.0.0.1:8099/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"local","messages":[{"role":"user","content":"Say hello."}],"max_tokens":8,"temperature":0}' \
        | tee "$LOG/server-response.json"
    echo
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    trap - EXIT
}

case "$stage" in
    slice) stage_slice ;;
    pack) stage_pack ;;
    export) stage_export ;;
    mtp) stage_mtp ;;
    mmproj) stage_mmproj ;;
    text) stage_text ;;
    vision) stage_vision ;;
    server) stage_server ;;
    all)
        stage_slice
        stage_pack
        stage_export
        stage_mtp
        stage_mmproj
        stage_text
        stage_vision
        stage_server
        ;;
    *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
