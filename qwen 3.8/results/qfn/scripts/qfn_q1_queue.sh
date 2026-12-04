#!/bin/bash
# Paired Q1 screen: subset-30, T=1 then T=2, same 32k / 6500-slot config.
set -u
L=$LANE
W=$WORK
PORT=8081
CAP=18432
LOG="$L/logs/qfn-q1-queue.log"
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }

wait_health() {
  local srv=$1
  for _ in $(seq 1 120); do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
    [ "$code" = "200" ] && return 0
    kill -0 "$srv" 2>/dev/null || return 1
    sleep 5
  done
  return 1
}

run_arm() {
  local tag=$1 cfg=$2 out=$3
  mkdir -p "$out"
  : > "$L/logs/qfn-q1-$tag-server.log"
  : > "$L/logs/qfn-q1-$tag-cap.log"
  cd "$W/strata"
  setsid nohup .venv/bin/python serve/server.py --engine strata --config "$cfg" --port "$PORT" \
      > "$L/logs/qfn-q1-$tag-server.log" 2>&1 < /dev/null &
  local srv=$!
  say "$tag: server pid $srv"
  if ! wait_health "$srv"; then
    say "$tag: server did not become healthy"
    tail -20 "$L/logs/qfn-q1-$tag-server.log" >> "$LOG"
    kill -TERM "$srv" 2>/dev/null
    return 1
  fi
  setsid nohup bash -c '
    while kill -0 '"$srv"' 2>/dev/null; do
      m=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used 2>/dev/null || echo 0) / 1048576 ))
      if [ "$m" -ge '"$CAP"' ]; then
        echo "$(date -Is) display ${m} MiB >= ${CAP} MiB; killing '"$srv"'" >> "'"$L"'/logs/qfn-q1-'"$tag"'-cap.log"
        kill -TERM -'"$srv"' 2>/dev/null; sleep 2; kill -KILL -'"$srv"' 2>/dev/null; exit 3
      fi
      sleep 2
    done' >/dev/null 2>&1 < /dev/null &
  local mon=$!
  cd "$W/scion"
  say "$tag: harness start ($out)"
  python3.12 v2/scripts/hard_subset.py --port "$PORT" --label "qfn-$tag" --out-dir "$out" \
      --max-tokens 32768 --thinking-budget 32768 >> "$L/logs/qfn-q1-$tag-harness.log" 2>&1
  local rc=$?
  say "$tag: harness rc=$rc"
  kill -TERM "$srv" 2>/dev/null
  sleep 5
  kill -TERM "$mon" 2>/dev/null
  kill -KILL "$srv" 2>/dev/null
  return $rc
}

cd "$L"
say "queue start"
pkill -f "[s]erve/server.py --engine strata" 2>/dev/null || true
sleep 3
run_arm eval-t1 "$L/configs/qfn-q1-eval-t1.json" "$L/results/qfn/hard-subset30-t1" || say "T1 arm failed"
run_arm eval-t2 "$L/configs/qfn-q1-eval-t2.json" "$L/results/qfn/hard-subset30-t2" || say "T2 arm failed"
say "queue done"
