#!/bin/bash
set -u
L=$LANE
W=$WORK
TAG=eval-t2-rerun
PORT=8081
CAP=18432
LOG="$L/logs/qfn-q1-rerun4.log"
say(){ echo "$(date -Is) $*" | tee -a "$LOG"; }
: > "$L/logs/qfn-q1-$TAG-server.log"; : > "$L/logs/qfn-q1-$TAG-cap.log"
cd "$W/strata"
setsid nohup .venv/bin/python serve/server.py --engine strata --config "$L/configs/qfn-q1-eval-t2.json" --port "$PORT" \
  > "$L/logs/qfn-q1-$TAG-server.log" 2>&1 < /dev/null &
SRV=$!
say "server $SRV"
setsid nohup bash -c '
  while kill -0 '"$SRV"' 2>/dev/null; do
    m=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 ))
    if [ "$m" -ge '"$CAP"' ]; then
      echo "$(date -Is) display ${m} MiB; killing" >> "'"$L"'/logs/qfn-q1-'"$TAG"'-cap.log"
      kill -TERM -'"$SRV"' 2>/dev/null; sleep 2; kill -KILL -'"$SRV"' 2>/dev/null; exit 3
    fi
    sleep 2
  done' >/dev/null 2>&1 < /dev/null &
MON=$!
for i in $(seq 1 120); do
  sleep 5
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  if [ "$code" = "200" ]; then break; fi
  kill -0 "$SRV" 2>/dev/null || { say "server died during load"; tail -20 "$L/logs/qfn-q1-$TAG-server.log" >> "$LOG"; exit 1; }
done
say "health $code"
# warm up: a short request triggers any startup graph fault before the scored items
for w in 1 2 3; do
  body='{"model":"local","messages":[{"role":"user","content":"Reply with the single word: ready."}],"max_tokens":8,"temperature":0,"stream":false,"reasoning_budget_tokens":2}'
  out=$(curl -s --max-time 120 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" 2>/dev/null || true)
  if echo "$out" | grep -q '"choices"'; then say "warmup $w ok"; break; fi
  say "warmup $w failed; waiting for restart"
  sleep 20
  for i in $(seq 1 60); do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
    [ "$code" = "200" ] && break
    sleep 5
  done
done
cd "$W/scion"
say "harness start"
python3.12 v2/scripts/hard_subset.py --port "$PORT" --label qfn-eval-t2-rerun \
  --out-dir "$L/results/qfn/hard-subset30-t2-rerun" --items-file /tmp/opencode/subset4.json \
  --max-tokens 32768 --thinking-budget 32768 >> "$L/logs/qfn-q1-$TAG-harness.log" 2>&1
RC=$?
say "harness rc=$RC"
kill -TERM "$SRV" 2>/dev/null; sleep 5; kill -TERM "$MON" 2>/dev/null; kill -KILL "$SRV" 2>/dev/null
exit $RC
