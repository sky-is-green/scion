#!/bin/bash
set -u
L=$LANE
W=$WORK
TAG=eval-t2-r09
PORT=8081
LOG="$L/logs/qfn-q1-r09-retry.log"
say(){ echo "$(date -Is) $*" | tee -a "$LOG"; }
: > "$L/logs/qfn-q1-$TAG-server.log"
cd "$W/strata"
setsid nohup .venv/bin/python serve/server.py --engine strata --config "$L/configs/qfn-q1-eval-t2.json" --port "$PORT" \
  > "$L/logs/qfn-q1-$TAG-server.log" 2>&1 < /dev/null &
SRV=$!
say "server $SRV"
for i in $(seq 1 120); do
  sleep 5
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
  [ "$code" = "200" ] && break
  kill -0 "$SRV" 2>/dev/null || { say "server died"; tail -20 "$L/logs/qfn-q1-$TAG-server.log" >> "$LOG"; exit 1; }
done
say "health $code"
# long warmup: exercises multi-token windows, not just the 8-token one
for w in 1 2; do
  body='{"model":"local","messages":[{"role":"user","content":"Write a haiku about autumn leaves and explain it."}],"max_tokens":300,"temperature":0,"stream":false,"reasoning_budget_tokens":16}'
  out=$(curl -s --max-time 300 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" 2>/dev/null || true)
  if echo "$out" | grep -q '"choices"'; then say "warmup $w ok"; break; fi
  say "warmup $w failed; waiting for restart"
  sleep 20
  for i in $(seq 1 60); do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
    [ "$code" = "200" ] && break
    sleep 5
  done
done
echo '{"ids":["R09"]}' > /tmp/opencode/subset-r09.json
cd "$W/scion"
say "harness start"
python3.12 v2/scripts/hard_subset.py --port "$PORT" --label qfn-eval-t2-r09 \
  --out-dir "$L/results/qfn/hard-subset30-t2-r09" --items-file /tmp/opencode/subset-r09.json \
  --max-tokens 32768 --thinking-budget 32768 >> "$L/logs/qfn-q1-$TAG-harness.log" 2>&1
RC=$?
say "harness rc=$RC"
kill -TERM "$SRV" 2>/dev/null; sleep 5; kill -KILL "$SRV" 2>/dev/null
exit $RC
